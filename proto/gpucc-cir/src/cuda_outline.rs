//! Single-source CUDA outlining. The graph copier gives each partition its
//! own dense IDs. Kernel references in host code now point at ordinary host
//! functions; all cudart calls are typed CIR calls, including both `dim3`s.

use crate::dialect::{CirExprKind as E, CirStmtKind as S, *};
use crate::nanopass::extract_partition;
use crate::types::{CirTypeId as Ty, CirTypeTable as T, *};
use rustc_hash::FxHashMap;

pub const DEFAULT_FATBIN_WRAPPER_SYMBOL: &str = "__gpucc_fatbin_wrapper";
pub const RDC_REGISTER_CALLBACK_PREFIX: &str = "__gpucc_register_rdc";

/// The same per-TU suffix is used in RDC callbacks and device-link objects.
pub fn deterministic_cuda_module_id(seed_label: &str) -> String {
    let hash = seed_label.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    });
    format!("_{hash:016x}")
}

#[derive(Clone, Debug)]
pub struct CudaOutlineConfig {
    /// Deterministic per-TU suffix, normally from `deterministic_cuda_module_id`.
    /// Callers linking multiple TUs must supply distinct IDs; the default
    /// describes a single input TU only.
    pub module_id: String,
    pub fatbin_wrapper_symbol: String,
    /// Generate a global dlink callback instead of a private constructor.
    pub rdc: bool,
    pub embedded_fatbin_bytes: Option<Vec<u8>>,
    pub global_embedded_wrapper: bool,
    /// Retain source linkage even without RDC when whole-program linking.
    pub export_constant_shadows: bool,
}

impl Default for CudaOutlineConfig {
    fn default() -> Self {
        Self {
            module_id: "_tu0".into(),
            fatbin_wrapper_symbol: DEFAULT_FATBIN_WRAPPER_SYMBOL.into(),
            rdc: false,
            embedded_fatbin_bytes: None,
            global_embedded_wrapper: false,
            export_constant_shadows: false,
        }
    }
}

impl CudaOutlineConfig {
    /// TU-local name before the PTX emitter's final content fingerprint.
    /// Two TUs may contain byte-for-byte identical static kernel definitions.
    pub fn static_kernel_name(&self, name: &str) -> String {
        format!(
            "__gpucc_tu{}_{}_{name}",
            self.module_id.len(),
            self.module_id
        )
    }
}

#[derive(Debug)]
pub struct CudaOutline {
    pub types: T,
    pub host: CirArena,
    pub device: CirArena,
    /// Dense DeclId -> original DeclId for mapping source annotations.
    /// Runtime-only declarations form a suffix without source IDs.
    pub host_origins: Vec<DeclId>,
    pub device_origins: Vec<DeclId>,
    pub init_array: Option<DeclId>,
    pub has_launches: bool,
    /// (host stub, host string literal) pairs. Internal kernels receive
    /// their final module-unique PTX names only after device lowering.
    pub registered_kernels: Vec<(DeclId, ExprId)>,
}

impl CirArena {
    pub(crate) fn cuda_kernel(&self, mut callee: ExprId) -> Option<DeclId> {
        loop {
            match self.expr(callee).kind {
                E::GlobalRef(id)
                    if matches!(
                        self.decl(id),
                        CirDecl::Function {
                            exec_space: ExecSpace::GlobalKernel,
                            ..
                        }
                    ) =>
                {
                    return Some(id);
                }
                E::Cast {
                    kind: CastKind::FuncToPtrDecay,
                    src,
                    ..
                }
                | E::Unary {
                    op: UnaryOp::AddrOf,
                    operand: src,
                } => callee = src,
                _ => return None,
            }
        }
    }
}

pub(crate) fn is_dim3(types: &T, ty: Ty) -> bool {
    ty.is_known()
        && types.align_of(ty) == 4
        && !types.type_has_nontrivial_copy_or_dtor(ty)
        && types
            .as_record_id(ty)
            .and_then(|r| types.record_layout(r))
            .is_some_and(|l| {
                l.total_size == 12
                    && l.align == 4
                    && l.fields.len() == 3
                    && l.bitfields.is_empty()
                    && l.fields.iter().enumerate().all(|(i, f)| {
                        f.byte_offset == i as u64 * 4 && types.unqualified(f.ty) == T::U32
                    })
            })
}

impl BuiltinId {
    /// Source spellings for the CUDA device overload set.
    pub fn cuda(name: &str) -> Option<Self> {
        use BuiltinId::*;
        Some(match name {
            "__syncthreads" => CudaSyncThreads,
            "__syncwarp" => CudaSyncWarp,
            "__threadfence" => CudaThreadFence,
            "__threadfence_block" => CudaThreadFenceBlock,
            "__shfl" => CudaLegacyShfl,
            "__shfl_down" => CudaLegacyShflDown,
            "__shfl_up" => CudaLegacyShflUp,
            "__shfl_xor" => CudaLegacyShflXor,
            "__shfl_sync" => CudaWarpShfl,
            "__shfl_down_sync" => CudaWarpShflDown,
            "__shfl_up_sync" => CudaWarpShflUp,
            "__shfl_xor_sync" => CudaWarpShflXor,
            "atomicAdd" => CudaAtomicAdd,
            "atomicMax" => CudaAtomicMax,
            "atomicMin" => CudaAtomicMin,
            "atomicExch" => CudaAtomicExch,
            "atomicCAS" => CudaAtomicCas,
            "fmaf" => Fmaf,
            "sqrtf" => Sqrtf,
            "rsqrtf" => Rsqrtf,
            "fabsf" => Fabsf,
            "warpSize" => CudaWarpSize,
            _ => {
                let (reg, axis) = name.split_once('.')?;
                let axis = match axis {
                    "x" => CudaAxis::X,
                    "y" => CudaAxis::Y,
                    "z" => CudaAxis::Z,
                    _ => return None,
                };
                match reg {
                    "threadIdx" => CudaThreadIdx(axis),
                    "blockIdx" => CudaBlockIdx(axis),
                    "blockDim" => CudaBlockDim(axis),
                    "gridDim" => CudaGridDim(axis),
                    _ => return None,
                }
            }
        })
    }

    /// Legacy shuffles operate on the currently active lanes, without an
    /// explicit mask argument. Other builtins are already canonical.
    pub fn synchronized_shuffle(self) -> Option<Self> {
        use BuiltinId::*;
        Some(match self {
            CudaLegacyShfl => CudaWarpShfl,
            CudaLegacyShflDown => CudaWarpShflDown,
            CudaLegacyShflUp => CudaWarpShflUp,
            CudaLegacyShflXor => CudaWarpShflXor,
            _ => return None,
        })
    }

    /// Resolve the expected prototype of a device builtin; unrelated
    /// builtins return `Ok(None)`, not an overload diagnostic.
    pub fn cuda_signature(self, types: &T, args: &[Ty]) -> Result<Option<FuncSig>, &'static str> {
        use BuiltinId::*;
        if args.iter().any(|ty| !ty.is_known()) {
            return Err("untyped builtin argument");
        }
        if let Some(sync) = self.synchronized_shuffle() {
            let mut masked = vec![T::U32];
            masked.extend_from_slice(args);
            let mut sig = sync.cuda_signature(types, &masked)?.unwrap();
            sig.params.remove(0);
            return Ok(Some(sig));
        }
        let (ret, params) = match self {
            CudaThreadIdx(_) | CudaBlockIdx(_) | CudaBlockDim(_) | CudaGridDim(_) => {
                (T::U32, vec![])
            }
            CudaWarpSize => (T::I32, vec![]),
            CudaSyncThreads | CudaThreadFence | CudaThreadFenceBlock => (T::VOID, vec![]),
            CudaSyncWarp => (T::VOID, vec![T::U32; args.len().min(1)]),
            CudaWarpShfl | CudaWarpShflDown | CudaWarpShflUp | CudaWarpShflXor => {
                if !(3..=4).contains(&args.len()) {
                    return Err("invalid shuffle arity");
                }
                let value = types.non_ref_unqualified(args[1]);
                if !matches!(value, T::I32 | T::U32 | T::F32) {
                    return Err("invalid shuffle value type");
                }
                let mut params = vec![T::U32, value, T::U32];
                if args.len() == 4 {
                    params.push(T::I32);
                }
                (value, params)
            }
            CudaAtomicAdd | CudaAtomicMax | CudaAtomicMin | CudaAtomicExch | CudaAtomicCas => {
                let Some(&ptr) = args.first() else {
                    return Err("missing atomic pointer");
                };
                let CirType::Ptr {
                    pointee,
                    addr_space,
                    ..
                } = *types.get(types.non_ref_unqualified(ptr))
                else {
                    return Err("expected atomic pointer");
                };
                let ty = types.unqualified(pointee);
                let float = ty == T::F32 && matches!(self, CudaAtomicExch | CudaAtomicAdd);
                if matches!(addr_space, AddrSpace::Constant | AddrSpace::Param)
                    || types.top_quals(pointee).is_const()
                    || !(matches!(ty, T::I32 | T::U32) || float)
                {
                    return Err("unsupported or const atomic pointee");
                }
                let mut params = vec![ptr, ty];
                if self == CudaAtomicCas {
                    params.push(ty);
                }
                (ty, params)
            }
            Fmaf => (T::F32, vec![T::F32; 3]),
            Sqrtf | Rsqrtf | Fabsf => (T::F32, vec![T::F32]),
            _ => return Ok(None),
        };
        if args.len() != params.len() {
            return Err("invalid CUDA builtin arity");
        }
        Ok(Some(FuncSig {
            ret_ty: ret,
            params,
            is_variadic: false,
        }))
    }
}

// Array qualification belongs to the elements. Strip it (but not pointer
// pointee qualification) so a const-qualified array shadow is writable too.
fn shadow_type(types: &mut T, ty: Ty) -> Ty {
    let ty = types.unqualified(ty);
    match *types.get(ty) {
        CirType::Array { elem, len } => {
            let elem = shadow_type(types, elem);
            types.intern_array(elem, len)
        }
        CirType::Ptr {
            pointee,
            addr_space,
            ..
        } => types.intern_ptr_ext(pointee, addr_space, TypeQuals::NONE),
        _ => ty,
    }
}

/// Outline a checked single-source TU. As in ordinary CIR lowering, an
/// uninitialized `External` object is a declaration, `Common` a definition.
pub fn outline_cuda_module(
    types: &T,
    src: &CirArena,
    cfg: &CudaOutlineConfig,
) -> Result<CudaOutline, String> {
    outline_cuda_with_externs(types, src, cfg, &FxHashMap::default())
}

/// As [`outline_cuda_module`], allowing the frontend to distinguish external
/// declarations from externally linked, zero-initialized definitions.
pub fn outline_cuda_with_externs(
    types: &T,
    src: &CirArena,
    cfg: &CudaOutlineConfig,
    extern_globals: &FxHashMap<DeclId, bool>,
) -> Result<CudaOutline, String> {
    if cfg.module_id.is_empty()
        || !cfg
            .module_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err("invalid CUDA module identifier".into());
    }
    let mut types = types.clone();
    let is_extern = |id: DeclId, linkage: Linkage, init: Option<ExprId>| {
        extern_globals
            .get(&id)
            .copied()
            .unwrap_or(linkage == Linkage::External && init.is_none())
    };
    // A kernel can have multiple forward declarations and one definition.
    // A reference to any of them must select that definition in both images.
    let mut chosen = FxHashMap::default();
    let mut names = Vec::with_capacity(src.decls.len());
    for (i, decl) in src.decls.iter().enumerate() {
        let id = DeclId(i as u32);
        if matches!(decl, CirDecl::GlobalVar { init: Some(_), .. })
            && extern_globals.get(&id) == Some(&true)
        {
            return Err("extern-only object has an initializer".into());
        }
        let (name, rank) = match decl {
            CirDecl::Function { name, body, .. } => (*name, if body.is_some() { 2 } else { 0 }),
            CirDecl::GlobalVar {
                name,
                init,
                linkage,
                ..
            } => (
                *name,
                if init.is_some() {
                    2
                } else if is_extern(id, *linkage, *init) {
                    0
                } else {
                    1
                },
            ),
        };
        let prev = chosen.entry(src.get_str(name)).or_insert((id, rank));
        // Canonicalization redirects references in both partitions. It must
        // never turn a checked call into one with a different device ABI.
        if prev.0 != id {
            let compatible = match (src.decl(prev.0), decl) {
                (
                    CirDecl::Function {
                        sig: a,
                        exec_space: x,
                        ..
                    },
                    CirDecl::Function {
                        sig: b,
                        exec_space: y,
                        ..
                    },
                ) => x == y && a == b,
                (
                    CirDecl::GlobalVar {
                        addr_space: x,
                        ty: a,
                        ..
                    },
                    CirDecl::GlobalVar {
                        addr_space: y,
                        ty: b,
                        ..
                    },
                ) => {
                    let array_completion = matches!(
                        (types.get(types.unqualified(*a)), types.get(types.unqualified(*b))),
                        (CirType::Array { elem: i, len: n }, CirType::Array { elem: j, len: m })
                            if i == j && (n.is_none() || m.is_none())
                    );
                    x == y && (a == b || array_completion)
                }
                _ => false,
            };
            if !compatible {
                return Err(format!(
                    "conflicting redeclarations of {}",
                    src.get_str(name)
                ));
            }
        }
        if prev.1 == 2 && rank == 2 && prev.0 != id {
            return Err(format!("multiple definitions of {}", src.get_str(name)));
        }
        let completes_array = matches!((src.decl(prev.0),decl),
            (CirDecl::GlobalVar {ty: a, ..},CirDecl::GlobalVar {ty: b, ..})
                if types.is_flexible_array(*a) && types.is_complete(*b));
        if rank > prev.1 || (rank == prev.1 && completes_array) {
            *prev = (id, rank);
        }
        names.push(src.get_str(name));
    }
    let canonical: Vec<_> = names.iter().map(|name| chosen[name].0).collect();
    let mut host = Vec::new();
    let mut device = Vec::new();
    let mut kernels = Vec::new();
    let mut constants = Vec::new();
    for (i, &id) in canonical.iter().enumerate() {
        if id.0 as usize != i {
            continue;
        }
        let dst = DeclId(host.len() as u32);
        let mut decl = src.decl(id).clone();
        match &mut decl {
            CirDecl::Function {
                exec_space: ExecSpace::Device,
                ..
            }
            | CirDecl::GlobalVar {
                addr_space: AddrSpace::Shared | AddrSpace::Global,
                ..
            } => {
                device.push((id, decl));
                continue;
            }
            CirDecl::Function {
                exec_space: ExecSpace::GlobalKernel,
                body,
                sig,
                params,
                name,
                ..
            } => {
                let sig = types.func_sig(*sig);
                if src.get_str(*name).is_empty() || src.get_str(*name).contains('\0') {
                    return Err("invalid CUDA kernel name".into());
                }
                if sig.is_variadic
                    || sig.ret_ty != T::VOID
                    || sig.params.iter().any(|&ty| {
                        !matches!(
                            types.get(types.unqualified(ty)),
                            CirType::Array { .. } | CirType::Func(_)
                        ) && (!types.is_complete(ty) || types.type_has_nontrivial_copy_or_dtor(ty))
                    })
                    || body.is_some()
                        && (params.len() != sig.params.len()
                            || params
                                .iter()
                                .zip(&sig.params)
                                .any(|(&var, &ty)| src.var(var).ty != ty))
                {
                    return Err(format!(
                        "invalid CUDA kernel signature for {}",
                        src.get_str(*name)
                    ));
                }
                device.push((id, src.decl(id).clone()));
                if body.take().is_some() {
                    kernels.push(dst);
                }
            }
            CirDecl::Function { exec_space, .. } => *exec_space = ExecSpace::Host,
            CirDecl::GlobalVar {
                addr_space,
                ty,
                is_const,
                linkage,
                align_override,
                init,
                ..
            } if *addr_space == AddrSpace::Constant => {
                device.push((id, src.decl(id).clone()));
                *addr_space = AddrSpace::Default;
                // Strip const for the writable shadow, not a typedef's
                // stronger alignment (which also lives in Qualified).
                *align_override = Some(align_override.unwrap_or(1).max(8).max(types.align_of(*ty)));
                *ty = shadow_type(&mut types, *ty);
                *is_const = false;
                if !is_extern(id, *linkage, *init) {
                    constants.push(dst);
                    if !(cfg.rdc || cfg.export_constant_shadows) {
                        *linkage = Linkage::Internal;
                    }
                }
            }
            _ => {}
        }
        host.push((id, decl));
    }
    let (mut device, device_origins) = extract_partition(src, device, &canonical, true)?;
    for i in 0..device.decls.len() {
        let id = DeclId(i as u32);
        if let CirDecl::Function {
            exec_space: ExecSpace::GlobalKernel,
            linkage: Linkage::Internal,
            name,
            ..
        } = *device.decl(id)
        {
            let symbol = device.intern_str(&cfg.static_kernel_name(device.get_str(name)));
            if chosen.contains_key(device.get_str(symbol)) {
                return Err(format!("conflicting CUDA entry {}", device.get_str(symbol)));
            }
            if let CirDecl::Function { name, .. } = device.decl_mut(id) {
                *name = symbol;
            }
        }
        match device.decl_mut(id) {
            CirDecl::Function {
                exec_space: s @ ExecSpace::HostDevice,
                ..
            } => *s = ExecSpace::Device,
            CirDecl::Function {
                exec_space: ExecSpace::Host,
                ..
            }
            | CirDecl::GlobalVar {
                addr_space: AddrSpace::Default,
                ..
            } => return Err("device reference to host-only declaration".into()),
            _ => {}
        }
    }
    for expr in &device.exprs {
        match expr.kind {
            E::CudaLaunch { .. } => {
                return Err("device-side dynamic parallelism is not a host launch".into());
            }
            E::Call { callee, .. } if device.cuda_kernel(callee).is_some() => {
                return Err("CUDA kernel call requires launch configuration".into());
            }
            _ => {}
        }
    }
    let (mut host, host_origins) = extract_partition(src, host, &canonical, false)?;
    let mut b = Host::new(&mut host, &mut types)?;
    let mut has_launches = false;
    for i in 0..b.a.exprs.len() {
        let id = ExprId(i as u32);
        match b.a.expr(id).kind {
            E::CudaLaunch {
                callee,
                config,
                args,
            } => {
                b.launch(id, callee, config, args)?;
                has_launches = true;
            }
            E::Call { callee, .. } if b.a.cuda_kernel(callee).is_some() => {
                return Err("CUDA kernel call requires launch configuration".into());
            }
            _ => {}
        }
    }
    for d in &mut b.a.decls {
        if let CirDecl::Function { exec_space, .. } = d {
            *exec_space = ExecSpace::Host;
        }
    }
    for &id in &kernels {
        b.stub(id)?;
    }
    let mut registered_kernels = Vec::new();
    let init_array =
        if kernels.is_empty() && constants.is_empty() && cfg.embedded_fatbin_bytes.is_none() {
            None
        } else {
            b.register(cfg, &kernels, &constants, &mut registered_kernels)?
        };
    Ok(CudaOutline {
        types,
        host,
        device,
        host_origins,
        device_origins,
        init_array,
        has_launches,
        registered_kernels,
    })
}

const SP: Span = Span::DUMMY;

/// Typed CIR construction shared by launches, stubs and registration. The
/// only knowledge of the host ABI here is the public C prototype of each call.
struct Host<'a> {
    a: &'a mut CirArena,
    t: &'a mut T,
    dim: Ty,
    ptr: Ty,
    ptr2: Ty,
    runtime: FxHashMap<StrId, DeclId>,
}

impl<'a> Host<'a> {
    fn new(a: &'a mut CirArena, t: &'a mut T) -> Result<Self, String> {
        let dim = a.exprs.iter().find_map(|e| {
            let E::CudaLaunch { config, .. } = e.kind else {
                return None;
            };
            a.get_expr_slice(config)
                .iter()
                .take(2)
                .map(|&arg| a.expr(arg).ty)
                .find(|&ty| ty.is_known() && is_dim3(t, ty))
                .map(|ty| t.unqualified(ty))
        });
        let dim = match dim {
            Some(ty) => ty,
            None => {
                t.register_record(RecordSpec::c_struct(
                    Some("dim3"),
                    ["x", "y", "z"]
                        .map(|field| RecordMemberSpec::field(field, T::U32))
                        .into(),
                ))
                .map_err(|e| format!("dim3: {e:?}"))?
                .1
            }
        };
        let ptr = t.intern_ptr(T::VOID);
        let ptr2 = t.intern_ptr(ptr);
        let runtime = a
            .decls
            .iter()
            .enumerate()
            .map(|(i, d)| match d {
                CirDecl::Function { name, .. } | CirDecl::GlobalVar { name, .. } => {
                    (*name, DeclId(i as u32))
                }
            })
            .collect();
        Ok(Self {
            a,
            t,
            dim,
            ptr,
            ptr2,
            runtime,
        })
    }
    fn function(&mut self, name: &str, result: Ty, params: &[Ty], linkage: Linkage) -> DeclId {
        let name = self.a.intern_str(name);
        let (sig, func_ty) = self.t.intern_func(FuncSig {
            ret_ty: result,
            params: params.into(),
            is_variadic: false,
        });
        self.a.push_decl(CirDecl::Function {
            name,
            sig,
            func_ty,
            params: vec![],
            body: None,
            exec_space: ExecSpace::Host,
            linkage,
            span: SP,
        })
    }
    fn scope(&mut self, items: &[StmtId]) -> StmtId {
        let body = self.a.push_stmt_slice(items);
        self.a.push_stmt(
            S::Scope {
                body,
                cleanups: CleanupSlice::EMPTY,
            },
            SP,
        )
    }
    fn define(&mut self, id: DeclId, items: &[StmtId]) {
        let scope = self.scope(items);
        let CirDecl::Function { body, .. } = self.a.decl_mut(id) else {
            unreachable!()
        };
        *body = Some(scope);
    }
    fn global(&mut self, name: &str, ty: Ty, linkage: Linkage) -> DeclId {
        let name = self.a.intern_str(name);
        self.a.push_decl(CirDecl::GlobalVar {
            name,
            ty,
            addr_space: AddrSpace::Default,
            init: None,
            is_const: false,
            is_tls: false,
            linkage,
            align_override: None,
            span: SP,
        })
    }
    fn object(&mut self, d: DeclId) -> ExprId {
        let ty = match *self.a.decl(d) {
            CirDecl::Function { func_ty, .. } => func_ty,
            CirDecl::GlobalVar { ty, .. } => ty,
        };
        self.a.push_expr(CirExpr {
            kind: E::GlobalRef(d),
            ty,
            value_cat: ValueCat::LValue,
            span: SP,
        })
    }
    fn local(&mut self, var: VarId) -> ExprId {
        let mut ty = self.a.var(var).ty;
        if let CirType::Ref { referent, .. } = *self.t.get(ty) {
            ty = referent;
        }
        self.a.push_expr(CirExpr {
            kind: E::VarRef(var),
            ty,
            value_cat: ValueCat::LValue,
            span: SP,
        })
    }
    fn declare(
        &mut self,
        body: &mut Vec<StmtId>,
        prefix: &str,
        ty: Ty,
        init: Option<ExprId>,
    ) -> ExprId {
        let var = self.a.fresh_temp_var(prefix, ty, SP);
        body.push(self.a.push_stmt(S::VarDecl { var, init }, SP));
        self.local(var)
    }
    fn cast(&mut self, src: ExprId, kind: CastKind, target_ty: Ty) -> ExprId {
        self.a.prvalue(
            E::Cast {
                kind,
                src,
                target_ty,
            },
            target_ty,
            SP,
        )
    }
    fn addr(&mut self, operand: ExprId) -> ExprId {
        let ty = self.t.intern_ptr(self.a.expr(operand).ty);
        self.a.prvalue(
            E::Unary {
                op: UnaryOp::AddrOf,
                operand,
            },
            ty,
            SP,
        )
    }
    fn opaque_addr(&mut self, operand: ExprId) -> ExprId {
        let ptr = self.addr(operand);
        self.cast(ptr, CastKind::BitCast, self.ptr)
    }
    fn null(&mut self, ty: Ty) -> ExprId {
        let zero = self.a.int_lit(0, T::I32, SP);
        self.cast(zero, CastKind::NullToPointer, ty)
    }
    fn list(&mut self, ty: Ty, values: &[ExprId]) -> ExprId {
        let elems: Vec<_> = values
            .iter()
            .map(|&value| InitElem {
                designator: InitDesignator::Positional,
                value,
            })
            .collect();
        let elems = self.a.push_init_elems(&elems);
        self.a.prvalue(E::InitList { elems }, ty, SP)
    }
    fn call(
        &mut self,
        name: &str,
        ty: Ty,
        params: &[Ty],
        args: &[ExprId],
    ) -> Result<ExprId, String> {
        let sym = self.a.intern_str(name);
        let decl = if let Some(&d) = self.runtime.get(&sym) {
            let CirDecl::Function { sig, .. } = *self.a.decl(d) else {
                return Err(format!(
                    "runtime function {name} conflicts with an object declaration"
                ));
            };
            let sig = self.t.func_sig(sig);
            if (sig.ret_ty != ty
                && !(self.t.is_integral_or_unscoped_enum(sig.ret_ty)
                    && self.t.is_integer(ty)
                    && self.t.size_of(sig.ret_ty) == self.t.size_of(ty))
                && !(self.t.is_pointer(sig.ret_ty) && self.t.is_pointer(ty)))
                || sig.params.len() != params.len()
                || sig.is_variadic
                || sig.params.iter().zip(params).any(|(&a, &b)| {
                    a != b
                        && !(self.t.is_pointer(a) && self.t.is_pointer(b)
                            || is_dim3(self.t, a) && is_dim3(self.t, b))
                })
            {
                return Err(format!("incompatible runtime declaration for {name}"));
            }
            d
        } else {
            let d = self.function(name, ty, params, Linkage::External);
            self.runtime.insert(sym, d);
            d
        };
        let callee = self.object(decl);
        let args = self.a.push_expr_slice(args);
        Ok(self.a.prvalue(E::Call { callee, args }, ty, SP))
    }
    fn emit_call(
        &mut self,
        body: &mut Vec<StmtId>,
        name: &str,
        ty: Ty,
        params: &[Ty],
        args: &[ExprId],
    ) -> Result<(), String> {
        let e = self.call(name, ty, params, args)?;
        body.push(self.a.push_stmt(S::Expr(e), SP));
        Ok(())
    }
    fn success(&mut self, lhs: ExprId) -> ExprId {
        let rhs = self.a.int_lit(0, T::I32, SP);
        self.a.prvalue(
            E::Binary {
                op: BinOp::Eq,
                lhs,
                rhs,
            },
            T::BOOL,
            SP,
        )
    }
    fn dimension(&mut self, value: ExprId) -> Result<ExprId, String> {
        let ty = self.a.expr(value).ty;
        if is_dim3(self.t, ty) {
            return Ok(value);
        }
        if !ty.is_known() || !self.t.is_integral_or_unscoped_enum(ty) {
            return Err("expected dim3 or scalar grid/block".into());
        }
        let one = self.a.uint_lit(1, T::U32, SP);
        Ok(self.list(self.dim, &[value, one, one]))
    }
    fn launch(
        &mut self,
        id: ExprId,
        callee: ExprId,
        config: ExprSlice,
        args: ArgSlice,
    ) -> Result<(), String> {
        let kernel = self
            .a
            .cuda_kernel(callee)
            .ok_or("expected CUDA global kernel")?;
        let CirDecl::Function { sig, .. } = *self.a.decl(kernel) else {
            unreachable!()
        };
        if !(2..=4).contains(&config.len) || self.t.func_sig(sig).params.len() != args.len as usize
        {
            return Err("invalid CUDA kernel arguments or launch configuration".into());
        }
        let config = self.a.get_expr_slice(config).to_vec();
        let grid = self.dimension(config[0])?;
        let block = self.dimension(config[1])?;
        let smem = config
            .get(2)
            .copied()
            .unwrap_or_else(|| self.a.uint_lit(0, T::U64, SP));
        let stream = config
            .get(3)
            .copied()
            .unwrap_or_else(|| self.null(self.ptr));
        let shared_ty = self.a.expr(smem).ty;
        let stream_ty = self.a.expr(stream).ty;
        if !shared_ty.is_known()
            || !self.t.is_integral_or_unscoped_enum(shared_ty)
            || !stream_ty.is_known()
            || !(self.t.is_pointer(stream_ty)
                || matches!(self.a.expr(stream).kind, E::NullPtrLit | E::IntLit(0)))
        {
            return Err("expected integer shared memory size and pointer stream".into());
        }
        let push = self.call(
            "__cudaPushCallConfiguration",
            T::I32,
            &[self.dim, self.dim, T::U64, self.ptr],
            &[grid, block, smem, stream],
        )?;
        let cond = self.success(push);
        let then_expr = self
            .a
            .prvalue(E::Call { callee, args }, T::VOID, self.a.expr(id).span);
        let zero = self.a.int_lit(0, T::I32, SP);
        let else_expr = self.cast(zero, CastKind::BitCast, T::VOID);
        // Each config expression occurs once and arguments only occur in
        // the success arm: a failed push cannot evaluate a kernel argument.
        self.a.expr_mut(id).kind = E::Select {
            cond,
            then_expr,
            else_expr,
        };
        Ok(())
    }
    fn stub(&mut self, kernel: DeclId) -> Result<(), String> {
        let CirDecl::Function { params, .. } = self.a.decl(kernel) else {
            unreachable!()
        };
        let params = params.clone();
        let mut body = Vec::new();
        let grid = self.declare(&mut body, "grid", self.dim, None);
        let block = self.declare(&mut body, "block", self.dim, None);
        let smem = self.declare(&mut body, "smem", T::U64, None);
        let stream = self.declare(&mut body, "stream", self.ptr, None);
        let pop_args = [grid, block, smem, stream].map(|x| self.addr(x));
        let pop_types = pop_args.map(|e| self.a.expr(e).ty);
        let pop = self.call("__cudaPopCallConfiguration", T::I32, &pop_types, &pop_args)?;
        let cond = self.success(pop);
        let mut launch = vec![];
        // CIR function parameters already denote addressable private copies.
        // Taking their addresses keeps the spills before the call to Pop.
        let argv = if params.is_empty() {
            self.null(self.ptr2)
        } else {
            let mut values = Vec::with_capacity(params.len());
            for v in params {
                let mut p = self.local(v);
                let ty = self.t.unqualified(self.a.var(v).ty);
                // A reference expression denotes the referent; an adjusted
                // array/function denotes the incoming pointer. cudart needs
                // the address of a slot *containing* that pointer, not the
                // pointer itself. Capture these values before Pop as well.
                let adjusted = match *self.t.get(ty) {
                    // The NVPTX scalar .param ABI consumes at least four
                    // bytes for integers. Do not let cudart read beyond a
                    // narrow host slot (or copy poisoned upper bytes).
                    CirType::Bool | CirType::Int { .. } | CirType::Enum(_)
                        if self.t.size_of(ty) < 4 =>
                    {
                        Some(self.cast(p, CastKind::IntegralExtend, T::I32))
                    }
                    CirType::Ref { .. } => Some(self.addr(p)),
                    CirType::Array { elem, .. } => {
                        let ptr = self.t.intern_ptr(elem);
                        Some(self.cast(p, CastKind::ArrayToPtrDecay, ptr))
                    }
                    CirType::Func(_) => {
                        let ptr = self.t.intern_ptr(ty);
                        Some(self.cast(p, CastKind::FuncToPtrDecay, ptr))
                    }
                    _ => None,
                };
                if let Some(value) = adjusted {
                    p = self.declare(&mut body, "adjusted", self.a.expr(value).ty, Some(value));
                }
                values.push(self.opaque_addr(p));
            }
            let ty = self.t.intern_array(self.ptr, Some(values.len() as u64));
            let init = self.list(ty, &values);
            let array = self.declare(&mut launch, "args", ty, Some(init));
            self.cast(array, CastKind::ArrayToPtrDecay, self.ptr2)
        };
        let stub = self.object(kernel);
        let f = self.opaque_addr(stub);
        self.emit_call(
            &mut launch,
            "cudaLaunchKernel",
            T::I32,
            &[self.ptr, self.dim, self.dim, self.ptr2, T::U64, self.ptr],
            &[f, grid, block, argv, smem, stream],
        )?;
        let then_branch = self.scope(&launch);
        body.push(self.a.push_stmt(
            S::If {
                cond,
                then_branch,
                else_branch: None,
            },
            SP,
        ));
        self.define(kernel, &body);
        Ok(())
    }
    fn name_literal(&mut self, sym: StrId) -> ExprId {
        let mut name = self.a.get_str(sym).as_bytes().to_vec();
        name.push(0);
        let ty = self.t.intern_array(T::I8, Some(name.len() as u64));
        let bytes = self.a.push_bytes(name);
        self.a.push_expr(CirExpr {
            kind: E::StringLit(bytes),
            ty,
            value_cat: ValueCat::LValue,
            span: SP,
        })
    }
    fn register(
        &mut self,
        cfg: &CudaOutlineConfig,
        kernels: &[DeclId],
        constants: &[DeclId],
        names: &mut Vec<(DeclId, ExprId)>,
    ) -> Result<Option<DeclId>, String> {
        let suffix = if cfg.module_id.starts_with('_') {
            cfg.module_id.clone()
        } else {
            format!("_{}", cfg.module_id)
        };
        if !cfg.rdc
            && (cfg.fatbin_wrapper_symbol.is_empty() || cfg.fatbin_wrapper_symbol.contains('\0'))
        {
            return Err("invalid CUDA fatbin wrapper name".into());
        }
        let mut body = Vec::new();
        let mut dtor = None;
        let (entry, handle) = if cfg.rdc {
            let entry = self.function(
                &format!("{RDC_REGISTER_CALLBACK_PREFIX}{suffix}"),
                T::VOID,
                &[self.ptr2],
                Linkage::External,
            );
            let h = self.a.fresh_temp_var("handle", self.ptr2, SP);
            self.a.vars[h.0 as usize].is_param = true;
            if let CirDecl::Function { params, .. } = self.a.decl_mut(entry) {
                params.push(h);
            }
            (entry, self.local(h))
        } else {
            let entry = self.function(
                &format!("__cuda_module_ctor{suffix}"),
                T::VOID,
                &[],
                Linkage::Internal,
            );
            let destroy = self.function(
                &format!("__cuda_module_dtor{suffix}"),
                T::VOID,
                &[],
                Linkage::Internal,
            );
            let global = self.global(
                &format!("__cuda_gpubin_handle{suffix}"),
                self.ptr2,
                Linkage::Internal,
            );
            let h = self.object(global);
            let free = self.call("__cudaUnregisterFatBinary", T::VOID, &[self.ptr2], &[h])?;
            let stmt = self.a.push_stmt(S::Expr(free), SP);
            self.define(destroy, &[stmt]);
            dtor = Some(destroy);
            // The 24-byte wrapper itself is supplied by the object writer.
            let wrapper_ty = self.t.intern_array(T::U8, Some(24));
            let wrapper = self.global(&cfg.fatbin_wrapper_symbol, wrapper_ty, Linkage::External);
            let wrapper = self.object(wrapper);
            let addr = self.opaque_addr(wrapper);
            let rhs = self.call("__cudaRegisterFatBinary", self.ptr2, &[self.ptr], &[addr])?;
            let save = self.a.prvalue(
                E::Assign {
                    op: AssignOp::Assign,
                    lhs: h,
                    rhs,
                },
                self.ptr2,
                SP,
            );
            body.push(self.a.push_stmt(S::Expr(save), SP));
            (entry, h)
        };
        let p = self.ptr;
        let null = self.null(p);
        for &kernel in kernels {
            let CirDecl::Function { name, linkage, .. } = *self.a.decl(kernel) else {
                unreachable!()
            };
            let name = if linkage == Linkage::Internal {
                self.a
                    .intern_str(&cfg.static_kernel_name(self.a.get_str(name)))
            } else {
                name
            };
            let f = self.object(kernel);
            let addr = self.opaque_addr(f);
            let literal = self.name_literal(name);
            names.push((kernel, literal));
            let dev = self.cast(literal, CastKind::ArrayToPtrDecay, p);
            let limit = self.a.int_lit(-1, T::I32, SP);
            self.emit_call(
                &mut body,
                "__cudaRegisterFunction",
                T::VOID,
                &[self.ptr2, p, p, p, T::I32, p, p, p, p, p],
                &[handle, addr, dev, dev, limit, null, null, null, null, null],
            )?;
        }
        for &constant in constants {
            let CirDecl::GlobalVar { name, ty, .. } = *self.a.decl(constant) else {
                unreachable!()
            };
            let var = self.object(constant);
            let addr = self.opaque_addr(var);
            let literal = self.name_literal(name);
            let dev = self.cast(literal, CastKind::ArrayToPtrDecay, p);
            let zero = self.a.int_lit(0, T::I32, SP);
            let size = self
                .a
                .uint_lit(self.t.size_of(ty).max(1).into(), T::U64, SP);
            let one = self.a.int_lit(1, T::I32, SP);
            self.emit_call(
                &mut body,
                "__cudaRegisterVar",
                T::VOID,
                &[self.ptr2, p, p, p, T::I32, T::U64, T::I32, T::I32],
                &[handle, addr, dev, dev, zero, size, one, zero],
            )?;
        }
        if let Some(dtor) = dtor {
            self.emit_call(
                &mut body,
                "__cudaRegisterFatBinaryEnd",
                T::VOID,
                &[self.ptr2],
                &[handle],
            )?;
            let f = self.object(dtor);
            let addr = self.addr(f);
            self.emit_call(
                &mut body,
                "atexit",
                T::I32,
                &[self.a.expr(addr).ty],
                &[addr],
            )?;
        }
        self.define(entry, &body);
        Ok((!cfg.rdc).then_some(entry))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incompatible_record_cannot_change_cudart_abi() {
        let mut types = T::default();
        let mut spec = RecordSpec::cxx_class(
            Some("BadDim"),
            vec![],
            ["x", "y", "z"]
                .map(|name| RecordMemberSpec::field(name, T::U32))
                .into(),
        );
        spec.special_members = RecordSpecialMembers::nontrivial_copy_or_dtor();
        let (_, ty) = types.register_record(spec).unwrap();
        assert_eq!(types.size_of(ty), 12);
        assert!(!is_dim3(&types, ty));
    }
}
