//! CUDA device intrinsics and the handoff between outlined CIR and the
//! normal ABI-aware lowering. No CUDA-specific instruction packing here.
use super::*;
use crate::cuda_abi::*;
use gpucc_cir::{CudaOutlineConfig, cuda_outline::outline_cuda_with_externs};

/// Outline before applying either target ABI. `target` selects the host
/// calling convention; the device partition is always lowered for NVPTX.
pub fn lower_cir_cuda_module_to_mir<B: ComputeBackend>(
    types: &Types,
    arena: &CirArena,
    target: TargetArch,
    backend: &B,
    cfg: &CudaOutlineConfig,
) -> Result<MirPipeline> {
    lower_cir_cuda_with_symbols(types, arena, target, backend, cfg, &CirSymbols::default())
}

impl CirSymbols {
    fn partition(&self, src: &CirArena, originals: &[DeclId], host: bool) -> Result<Self> {
        let mut out = Self::default();
        // Use source spellings to carry attributes even when they occurred
        // on a forward declaration coalesced with its definition.
        let mut names = FxHashMap::default();
        for (i, &id) in originals.iter().enumerate() {
            names.insert(decl_name(src, id)?, DeclId(i as u32));
        }
        let remap = |id| -> Result<Option<DeclId>> { Ok(names.get(decl_name(src, id)?).copied()) };
        for (&id, &binding) in &self.linkages {
            if let Some(local) = remap(id)?
                && out
                    .linkages
                    .insert(local, binding)
                    .is_some_and(|old| old != binding)
            {
                return Err(format!("conflicting linkage for {}", decl_name(src, id)?));
            }
        }
        for (i, &id) in originals.iter().enumerate() {
            if let Some(&ext) = self.extern_globals.get(&id) {
                out.extern_globals.insert(DeclId(i as u32), ext);
            }
        }
        if host {
            out.top_level_asms = self.top_level_asms.clone();
            for (&id, &attrs) in &self.function_attrs {
                if let Some(local) = remap(id)? {
                    out.function_attrs.entry(local).or_default().merge(attrs);
                }
            }
            out.symbol_aliases = self.symbol_aliases.clone();
            for (&id, &vis) in &self.visibilities {
                if let Some(local) = remap(id)?
                    && out
                        .visibilities
                        .insert(local, vis)
                        .is_some_and(|old| old != vis)
                {
                    return Err(format!(
                        "conflicting visibility for {}",
                        decl_name(src, id)?
                    ));
                }
            }
            for (annotations, dst) in [
                (&self.sections, &mut out.sections),
                (&self.asm_symbol_renames, &mut out.asm_symbol_renames),
            ] {
                for (&id, value) in annotations {
                    if let Some(local) = remap(id)?
                        && dst
                            .insert(local, value.clone())
                            .is_some_and(|old| old != *value)
                    {
                        return Err(format!(
                            "conflicting section or asm label for {}",
                            decl_name(src, id)?
                        ));
                    }
                }
            }
            for (src, dst) in [(&self.ctors, &mut out.ctors), (&self.dtors, &mut out.dtors)] {
                for &(id, priority) in src {
                    if let Some(local) = remap(id)? {
                        dst.push((local, priority));
                    }
                }
            }
        } else {
            for (&id, &bounds) in &self.launch_bounds {
                if let Some(local) = remap(id)?
                    && (bounds.0 == 0
                        || bounds.1 == Some(0)
                        || out
                            .launch_bounds
                            .insert(local, bounds)
                            .is_some_and(|old| old != bounds))
                {
                    return Err(format!("invalid launch bounds for {}", decl_name(src, id)?));
                }
            }
        }
        Ok(out)
    }
}

/// As [`lower_cir_cuda_module_to_mir`], with annotations keyed by IDs in the
/// unsplit source. ELF asm labels do not rename PTX entry points.
pub fn lower_cir_cuda_with_symbols<B: ComputeBackend>(
    types: &Types,
    arena: &CirArena,
    target: TargetArch,
    backend: &B,
    cfg: &CudaOutlineConfig,
    symbols: &CirSymbols,
) -> Result<MirPipeline> {
    if target == TargetArch::Ptx {
        return Err("CUDA outlining requires a host target".into());
    }
    let mut cir = outline_cuda_with_externs(types, arena, cfg, &symbols.extern_globals)?;
    let mut host_attrs = symbols.partition(arena, &cir.host_origins, true)?;
    if !cfg.rdc && !cfg.export_constant_shadows {
        host_attrs.linkages.retain(|id, _| {
            // Only defined, privatized shadows lose their explicit binding.
            // An extern-only weak declaration must remain weak.
            !matches!(
                arena.decl(cir.host_origins[id.0 as usize]),
                CirDecl::GlobalVar {
                    addr_space: AddrSpace::Constant,
                    ..
                }
            ) || !matches!(
                cir.host.decl(*id),
                CirDecl::GlobalVar {
                    linkage: Linkage::Internal,
                    ..
                }
            )
        });
    }
    let mut device_attrs = symbols.partition(arena, &cir.device_origins, false)?;
    // Explicit symbol bindings may also make a kernel TU-local. Keep the
    // declaration/registration pairing by source identity, not host spelling.
    let mut entries = FxHashMap::default();
    for (i, &original) in cir.device_origins.iter().enumerate() {
        let id = DeclId(i as u32);
        if let CirDecl::Function {
            exec_space: Space::GlobalKernel,
            linkage,
            ..
        } = *cir.device.decl(id)
        {
            let name = decl_name(arena, original)?;
            let local = device_attrs
                .linkages
                .get(&id)
                .map_or(linkage == Linkage::Internal, |&l| l == SymLinkage::Local);
            let symbol = if local {
                cfg.static_kernel_name(name)
            } else {
                name.to_owned()
            };
            let previous = decl_name(&cir.device, id)?;
            if previous != symbol {
                device_attrs.asm_symbol_renames.insert(id, symbol.clone());
            }
            entries.insert(original, symbol);
        }
    }
    let all = |a: &CirArena| (0..a.decls.len() as u32).map(DeclId).collect::<Vec<_>>();
    let device_pipeline = lower_cir_with_symbols(
        &cir.types,
        &cir.device,
        &all(&cir.device),
        TargetArch::Ptx,
        backend,
        &device_attrs,
    )?;
    // NVPTX currently has dedicated .const and .shared storage only. Do
    // not silently drop a device global/literal in the generic MIR split.
    if let Some(g) = device_pipeline.mir.globals.first() {
        return Err(format!("unsupported PTX global storage for {}", g.name));
    }
    if !device_pipeline.mir.rodata_strings.is_empty() {
        return Err("unsupported PTX string literal storage".into());
    }
    let device = device_pipeline.split.device;
    drop(device_pipeline.mir);
    // The PTX emitter fingerprints *optimized* device MIR to uniquify static
    // kernels. Finalize just those registration literals, never user strings.
    let names: FxHashMap<_, _> = device
        .funcs
        .iter()
        .zip(device.device_symbols())
        .map(|(f, symbol)| (f.name.as_str(), symbol))
        .collect();
    for (stub, literal) in cir.registered_kernels {
        let name = entries
            .get(&cir.host_origins[stub.0 as usize])
            .ok_or("missing CUDA kernel origin")?;
        let symbol = names
            .get(name.as_str())
            .ok_or_else(|| format!("missing PTX kernel {name}"))?;
        if !matches!(cir.host.expr(literal).kind, E::StringLit(bytes)
            if cir.host.get_bytes(bytes).strip_suffix(&[0]) == Some(symbol.as_bytes()))
        {
            let mut bytes = symbol.as_bytes().to_vec();
            bytes.push(0);
            let ty = cir.types.intern_array(Types::I8, Some(bytes.len() as u64));
            let bytes = cir.host.push_bytes(bytes);
            cir.host.expr_mut(literal).kind = E::StringLit(bytes);
            cir.host.expr_mut(literal).ty = ty;
        }
    }
    let mut pipeline = lower_cir_with_symbols(
        &cir.types,
        &cir.host,
        &all(&cir.host),
        target,
        backend,
        &host_attrs,
    )?;
    for host in [&mut pipeline.mir, &mut pipeline.split.host] {
        host.has_cuda_launches = cir.has_launches;
        if let Some(id) = cir.init_array {
            host.init_array_funcs.push(decl_name(&cir.host, id)?.into());
        }
        attach_image(host, cfg);
    }
    pipeline.mir.funcs.extend(device.funcs.iter().cloned());
    pipeline.mir.externs.extend(device.externs.iter().cloned());
    pipeline.mir.const_vars.clone_from(&device.const_vars);
    pipeline.split.device = device;
    Ok(pipeline)
}

impl Builder<'_, '_> {
    pub(super) fn device_builtin(
        &mut self,
        b: BuiltinId,
        args: &[ExprId],
        ty: MirType,
    ) -> Result<Option<Reg>> {
        use BuiltinId::*;
        use MirType::{F32, I32, U32};
        let arg_types: Vec<_> = args.iter().map(|&id| self.a.expr(id).ty).collect();
        let Some(signature) = b
            .cuda_signature(self.cx.types, &arg_types)
            .map_err(|msg| format!("{b:?}: {msg}"))?
        else {
            return Ok(None);
        };
        if self.cx.reg(signature.ret_ty)? != ty {
            return Err(format!("invalid CUDA result for {b:?}"));
        }
        let sreg = match b {
            CudaThreadIdx(a) => Some(a as u16),
            CudaBlockIdx(a) => Some(3 + a as u16),
            CudaBlockDim(a) => Some(6 + a as u16),
            CudaGridDim(a) => Some(9 + a as u16),
            CudaWarpSize => return Ok(Some(self.int(I32, 32))),
            _ => None,
        };
        if let Some(reg) = sreg {
            return Ok(Some(self.value(MirOp::GpuReadReg, U32, 0, 0, reg)));
        }
        let mut values = Vec::with_capacity(args.len());
        for (&arg, param) in args.iter().zip(signature.params) {
            let value = self.expr(arg)?;
            values.push(self.cast(value, self.cx.reg(param)?)?);
        }
        let b = if let Some(sync) = b.synchronized_shuffle() {
            let desc = MirInlineAsm {
                template: "activemask.b32 %0;".into(),
                is_volatile: true,
                num_outputs: 1,
                output_via_ptrs: false,
                output_is_readwrite: vec![false],
                output_tys: vec![U32],
                output_constraints: vec!["=r".into()],
                input_constraints: vec![],
                clobbers: vec![],
            };
            values.insert(0, self.asm_call(desc, &[])?);
            sync
        } else {
            b
        };
        let name = match (b, ty) {
            (CudaSyncThreads, _) => PTX_INTRIN_SYNCTHREADS,
            (CudaThreadFence, _) => PTX_INTRIN_THREADFENCE,
            (CudaThreadFenceBlock, _) => PTX_INTRIN_THREADFENCE_BLOCK,
            (CudaSyncWarp, _) => {
                if values.is_empty() {
                    values.push(self.int(U32, i64::from(u32::MAX)));
                }
                PTX_INTRIN_SYNCWARP
            }
            (CudaWarpShfl, F32) => PTX_INTRIN_SHFL_IDX_F32,
            (CudaWarpShfl, _) => PTX_INTRIN_SHFL_IDX_B32,
            (CudaWarpShflDown, F32) => PTX_INTRIN_SHFL_DOWN_F32,
            (CudaWarpShflDown, _) => PTX_INTRIN_SHFL_DOWN_B32,
            (CudaWarpShflXor, F32) => PTX_INTRIN_SHFL_XOR_F32,
            (CudaWarpShflXor, _) => PTX_INTRIN_SHFL_XOR_B32,
            // PTX has no named MIR intrinsic for `up`. Its clamp is a lower
            // bound (zero), unlike idx/down/bfly's upper bound (31).
            (CudaWarpShflUp, _) => {
                let clamp = if let Some(&width) = values.get(3) {
                    let warp = self.int(U32, 32);
                    let mask = self.op(MirOp::Sub, U32, warp, width);
                    let shift = self.int(U32, 8);
                    self.op(MirOp::Shl, U32, mask, shift)
                } else {
                    self.zero(U32)
                };
                let val = if ty == F32 { "f" } else { "r" };
                let desc = MirInlineAsm {
                    template: "shfl.sync.up.b32 %0, %2, %3, %4, %1;".into(),
                    is_volatile: true,
                    num_outputs: 1,
                    output_via_ptrs: false,
                    output_is_readwrite: vec![false],
                    output_tys: vec![ty],
                    output_constraints: vec![format!("={val}")],
                    input_constraints: vec!["r".into(), val.into(), "r".into(), "r".into()],
                    clobbers: vec![],
                };
                return self
                    .asm_call(desc, &[values[0], values[1], values[2], clamp])
                    .map(Some);
            }
            (CudaAtomicAdd, F32) => PTX_INTRIN_ATOMIC_ADD_F32,
            (CudaAtomicAdd, I32) => PTX_INTRIN_ATOMIC_ADD_S32,
            (CudaAtomicAdd, U32) => PTX_INTRIN_ATOMIC_ADD_U32,
            (CudaAtomicMax, I32) => PTX_INTRIN_ATOMIC_MAX_S32,
            (CudaAtomicMax, U32) => PTX_INTRIN_ATOMIC_MAX_U32,
            (CudaAtomicMin, I32) => PTX_INTRIN_ATOMIC_MIN_S32,
            (CudaAtomicMin, U32) => PTX_INTRIN_ATOMIC_MIN_U32,
            (CudaAtomicExch, F32) => PTX_INTRIN_ATOMIC_EXCH_F32,
            (CudaAtomicExch, _) => PTX_INTRIN_ATOMIC_EXCH_B32,
            (CudaAtomicCas, _) => PTX_INTRIN_ATOMIC_CAS_B32,
            (Fabsf, _) => PTX_INTRIN_FABSF,
            (Sqrtf, _) => PTX_INTRIN_SQRTF,
            (Rsqrtf, _) => PTX_INTRIN_RSQRTF,
            (Fmaf, _) => PTX_INTRIN_FMAF,
            _ => return Err(format!("unsupported PTX intrinsic {b:?}")),
        };
        for (i, &v) in values.iter().enumerate() {
            self.emit(Self::argument(v, self.ty(v), i as u16, false));
        }
        let sym = self.symbol(name);
        Ok(Some(self.value(
            MirOp::Call,
            ty,
            sym,
            0,
            narrow_index(values.len())?,
        )))
    }
}
