//! SysV AMD64 long double is the one scalar returned outside the GPR and
//! SIMD banks. Keep the 80 significant bits in a 16-byte slot, never round
//! through double. Reuse the assembler's standard GP-pointer leaf stub ABI.
use super::*;
use gpucc_ir::{cuda_abi::PTX_INLINE_ASM_PREFIX, mir::*};

const PREFIX: &str = ".cir.x87.";

pub(super) fn operation(name: &str) -> String {
    format!("{PREFIX}{name}")
}

// psABI 3.2.3: a single-long-double record has the same MEMORY / ST(0)
// calling convention as its scalar. INTEGER/SSE unions can classify differently.
pub(super) fn wrapper(t: &Types, ty: Ty) -> bool {
    ty.is_known()
        && t.layout_config().long_double.1 == FloatFormat::X87Extended
        && t.as_record_id(ty).is_some_and(|r| {
            t.size_of(ty) == 16
                && SysvAmd64Abi::classify_aggregate_eightbytes(t, r)
                    == [EightbyteClass::X87, EightbyteClass::X87Up]
        })
}

fn adjust_params(
    types: &mut [MirType],
    layouts: &mut [Option<(u32, u32)>],
    params: &[usize],
) -> Result<()> {
    for &n in params {
        let param = types
            .get_mut(n)
            .filter(|p| **p == MirType::V128)
            .ok_or("invalid x87 parameter slot")?;
        *param = MirType::encode_struct_param_abi(None);
        *layouts.get_mut(n).ok_or("missing x87 parameter layout")? = Some((16, 16));
    }
    Ok(())
}

#[derive(Default)]
pub(super) struct X87 {
    signatures: FxHashMap<String, (bool, Vec<usize>)>,
}
impl X87 {
    pub fn collect(t: &Types, a: &CirArena, symbols: &CirSymbols) -> Self {
        let mut signatures = FxHashMap::default();
        for (i, decl) in a.decls.iter().enumerate() {
            if let CirDecl::Function { name, sig, .. } = *decl {
                let f = t.func_sig(sig);
                let ret = t.unqualified(f.ret_ty) == Types::F80_X87 || wrapper(t, f.ret_ty);
                if !ret
                    && !f
                        .params
                        .iter()
                        .any(|&ty| t.unqualified(ty) == Types::F80_X87 || wrapper(t, ty))
                {
                    continue;
                }
                // Use MIR slot indices: hidden sret consumes the first
                // integer slot; empty structs consume no slot at all.
                let plan = SysvAmd64Abi.classify_function(t, f);
                let mut slot = usize::from(matches!(plan.ret, AbiReturnPlan::IndirectSret { .. }));
                let mut params = vec![];
                for &ty in &f.params {
                    if t.unqualified(ty) == Types::F80_X87 || wrapper(t, ty) {
                        params.push(slot);
                    }
                    if !t.as_record_id(ty).is_some_and(|r| {
                        SysvAmd64Abi::classify_aggregate_eightbytes(t, r)
                            == [EightbyteClass::NoClass; 2]
                    }) {
                        slot += 1;
                    }
                }
                if ret || !params.is_empty() {
                    let name = symbols
                        .asm_symbol_renames
                        .get(&DeclId(i as u32))
                        .map_or_else(|| a.get_str(name), String::as_str);
                    signatures.insert(name.to_string(), (ret, params));
                }
            }
        }
        Self { signatures }
    }
    pub fn adjust(&self, module: &mut MirModule) -> Result<()> {
        for f in &mut module.externs {
            if let Some((ret, params)) = self.signatures.get(&f.name) {
                if *ret {
                    f.ret_ty = MirType::Void;
                }
                adjust_params(&mut f.param_tys, &mut f.param_struct_layouts, params)?;
            }
        }
        for f in &mut module.funcs {
            if !self.signatures.contains_key(&f.name)
                && !f
                    .call_symbols
                    .iter()
                    .any(|sym| sym.starts_with(PREFIX) || self.signatures.contains_key(sym))
            {
                continue;
            }
            let own = self.signatures.get(&f.name);
            if let Some((ret, params)) = own {
                if *ret {
                    f.ret_ty = MirType::Void;
                }
                adjust_params(&mut f.param_tys, &mut f.param_struct_layouts, params)?;
            }
            let mut arguments = FxHashMap::default();
            let original = std::mem::take(&mut f.insts);
            for bi in 0..f.blocks.len() {
                let start = f.blocks[bi].start_inst as usize;
                let end = start + f.blocks[bi].inst_len as usize;
                let next = f.insts.len();
                for &inst in &original[start..end] {
                    match inst.op {
                        MirOp::Param
                            if own
                                .is_some_and(|(_, args)| args.contains(&(inst.src0 as usize))) =>
                        {
                            let p = slot(f, None);
                            emit(
                                f,
                                MirOp::ParamStructCopy,
                                MirType::Ptr,
                                NO_VREG,
                                p,
                                16,
                                inst.src0 as u16,
                            );
                            emit(f, MirOp::Load, inst.ty, inst.dst, p, 0, 0);
                        }
                        MirOp::Ret if own.is_some_and(|(ret, _)| *ret) => {
                            let p = slot(f, Some((MirType::V128, inst.src0)));
                            stub(f, ".byte 0xdb,0x2f", &[p]); // fldt (%rdi)
                            emit(f, MirOp::Ret, MirType::Void, NO_VREG, NO_VREG, 0, 0);
                        }
                        MirOp::CallArg if arguments.contains_key(&inst.src0) => {
                            let p = arguments[&inst.src0];
                            f.insts.push(MirInst::call_arg_struct(p, inst.aux, 16, 16));
                        }
                        MirOp::Call if f.call_symbols[inst.src0 as usize].starts_with(PREFIX) => {
                            let args = unstage(f, inst)?;
                            let op = &f.call_symbols[inst.src0 as usize][PREFIX.len()..];
                            match (op, args.as_slice()) {
                                ("arg", [arg]) => {
                                    let p = slot(f, Some((MirType::V128, arg.src0)));
                                    arguments.insert(inst.dst, p);
                                }
                                ("result" | "record", [value]) => {
                                    let call = f
                                        .insts
                                        .last_mut()
                                        .filter(|i| {
                                            matches!(i.op, MirOp::Call | MirOp::CallIndirect)
                                                && i.dst == value.src0
                                                && i.ty == MirType::V128
                                        })
                                        .ok_or("missing x87 return call")?;
                                    call.ty = MirType::Void;
                                    call.dst = NO_VREG;
                                    let p = slot(f, None);
                                    stub(f, ".byte 0xdb,0x3f", &[p]); // fstpt (%rdi)
                                    if inst.ty == MirType::Ptr {
                                        emit(f, MirOp::Copy, inst.ty, inst.dst, p, 0, 0);
                                    } else {
                                        emit(f, MirOp::Load, inst.ty, inst.dst, p, 0, 0);
                                    }
                                }
                                _ => {
                                    let asm = template(op)?;
                                    let result = slot(f, None);
                                    let mut ptrs = vec![result];
                                    for v in args {
                                        ptrs.push(slot(f, Some((v.ty, v.src0))));
                                    }
                                    stub(f, asm, &ptrs);
                                    emit(f, MirOp::Load, inst.ty, inst.dst, result, 0, 0);
                                }
                            }
                        }
                        _ => f.insts.push(inst),
                    }
                }
                f.blocks[bi].start_inst = next as u32;
                f.blocks[bi].inst_len = (f.insts.len() - next) as u32;
            }
        }
        Ok(())
    }
}
fn unstage(f: &mut MirFunc, inst: MirInst) -> Result<Vec<MirInst>> {
    let start = f
        .insts
        .len()
        .checked_sub(inst.aux as usize)
        .ok_or("missing x87 arguments")?;
    if !f.insts[start..]
        .iter()
        .all(|i| matches!(i.op, MirOp::CallArg | MirOp::CallArgStruct))
    {
        return Err("non-contiguous x87 arguments".into());
    }
    Ok(f.insts.split_off(start))
}
fn emit(f: &mut MirFunc, op: MirOp, ty: MirType, dst: u32, src0: u32, src1: u32, aux: u16) {
    f.insts.push(MirInst {
        op,
        ty,
        dst,
        src0,
        src1,
        aux,
    });
}
fn slot(f: &mut MirFunc, init: Option<(MirType, u32)>) -> u32 {
    let ptr = f.vreg_types.len() as u32;
    f.vreg_types.push(MirType::Ptr);
    let idx = f.stack_slots.len() as u32;
    f.stack_slots.push(MirStackSlot {
        size: 16,
        align: 16,
    });
    emit(f, MirOp::StackAddr, MirType::Ptr, ptr, idx, 0, 0);
    // fstpt only writes 10 bytes. Define the ABI padding too.
    let (ty, value) = init.unwrap_or_else(|| {
        let r = f.vreg_types.len() as u32;
        f.vreg_types.push(MirType::V128);
        emit(f, MirOp::SimdZero, MirType::V128, r, 0, 0, 0);
        (MirType::V128, r)
    });
    emit(f, MirOp::Store, ty, NO_VREG, ptr, value, 0);
    ptr
}
fn stub(f: &mut MirFunc, template: &str, ptrs: &[u32]) {
    let id = f
        .inline_asms
        .iter()
        .position(|a| a.template == template)
        .unwrap_or_else(|| {
            f.inline_asms.push(MirInlineAsm {
                template: template.into(),
                is_volatile: true,
                num_outputs: 0,
                output_via_ptrs: false,
                output_is_readwrite: vec![],
                output_tys: vec![],
                output_constraints: vec![],
                input_constraints: vec!["r".into(); ptrs.len()],
                clobbers: vec!["memory".into()],
            });
            f.inline_asms.len() - 1
        });
    let name = format!("{PTX_INLINE_ASM_PREFIX}{id}");
    let sym = f
        .call_symbols
        .iter()
        .position(|s| s == &name)
        .unwrap_or_else(|| {
            f.call_symbols.push(name);
            f.call_symbols.len() - 1
        });
    for (i, &ptr) in ptrs.iter().enumerate() {
        emit(f, MirOp::CallArg, MirType::Ptr, NO_VREG, ptr, 0, i as u16);
    }
    emit(
        f,
        MirOp::Call,
        MirType::Void,
        NO_VREG,
        sym as u32,
        0,
        ptrs.len() as u16,
    );
}
/// gpucc-as doesn't have x87 mnemonics. `fldt (%rsi); fldt (%rdx); op;
/// fstpt (%rdi)` for binary operations, and the corresponding load/store
/// format for conversion. fucomip uses the reverse order and checks parity.
fn template(op: &str) -> Result<&'static str> {
    Ok(match op {
        "add" => ".byte 0xdb,0x2e,0xdb,0x2a,0xde,0xc1,0xdb,0x3f",
        "sub" => ".byte 0xdb,0x2e,0xdb,0x2a,0xde,0xe9,0xdb,0x3f",
        "mul" => ".byte 0xdb,0x2e,0xdb,0x2a,0xde,0xc9,0xdb,0x3f",
        "div" => ".byte 0xdb,0x2e,0xdb,0x2a,0xde,0xf9,0xdb,0x3f",
        "neg" => ".byte 0xdb,0x2e,0xd9,0xe0,0xdb,0x3f",
        "from_f32" => ".byte 0xd9,0x06,0xdb,0x3f",
        "from_f64" => ".byte 0xdd,0x06,0xdb,0x3f",
        "from_int" => ".byte 0xdf,0x2e,0xdb,0x3f",
        "from_u64" => ".byte 0xdf,0x2e,0xd8,0xc0,0xdf,0x2a,0xde,0xc1,0xdb,0x3f",
        "to_f32" => ".byte 0xdb,0x2e,0xd9,0x1f",
        "to_f64" => ".byte 0xdb,0x2e,0xdd,0x1f",
        "to_int" => ".byte 0xdb,0x2e,0xdd,0x0f",
        "eq" => {
            "xorl %%eax,%%eax\n.byte 0xdb,0x2a,0xdb,0x2e,0xdf,0xe9,0xdd,0xd8\nsete %%al\nsetnp %%cl\nandb %%cl,%%al\nmovl %%eax,(%%rdi)"
        }
        "ne" => {
            "xorl %%eax,%%eax\n.byte 0xdb,0x2a,0xdb,0x2e,0xdf,0xe9,0xdd,0xd8\nsetne %%al\nsetp %%cl\norb %%cl,%%al\nmovl %%eax,(%%rdi)"
        }
        "lt" => {
            "xorl %%eax,%%eax\n.byte 0xdb,0x2a,0xdb,0x2e,0xdf,0xe9,0xdd,0xd8\nsetb %%al\nsetnp %%cl\nandb %%cl,%%al\nmovl %%eax,(%%rdi)"
        }
        "le" => {
            "xorl %%eax,%%eax\n.byte 0xdb,0x2a,0xdb,0x2e,0xdf,0xe9,0xdd,0xd8\nsetbe %%al\nsetnp %%cl\nandb %%cl,%%al\nmovl %%eax,(%%rdi)"
        }
        "gt" => {
            "xorl %%eax,%%eax\n.byte 0xdb,0x2a,0xdb,0x2e,0xdf,0xe9,0xdd,0xd8\nseta %%al\nmovl %%eax,(%%rdi)"
        }
        "ge" => {
            "xorl %%eax,%%eax\n.byte 0xdb,0x2a,0xdb,0x2e,0xdf,0xe9,0xdd,0xd8\nsetae %%al\nmovl %%eax,(%%rdi)"
        }
        _ => return Err(format!("invalid x87 operation {op}")),
    })
}
