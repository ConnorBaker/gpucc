//! Host inline `asm(...)`, top-level `asm("...")`, and weak fallback CUDA runtime stub synthesis
//! powered directly in-process by `gpucc-as`.

use gpucc_as::inline::{InlineOperand, expand_inline_template};
use gpucc_as::{Arch as AsArch, assemble};
use gpucc_ir::TargetArch as IrTargetArch;
use gpucc_ir::cuda_abi::PTX_INLINE_ASM_PREFIX;
use gpucc_ir::mir::{MirFunc, MirInlineAsm, MirModule, MirOp, MirType};

pub fn map_as_arch(ir_arch: IrTargetArch) -> Result<AsArch, String> {
    match ir_arch {
        IrTargetArch::AArch64 => Ok(AsArch::Aarch64),
        IrTargetArch::X86_64 => Ok(AsArch::X86_64),
        IrTargetArch::Ptx => Err("`gpucc-as` requires host architecture `AArch64` or `X86_64`".to_string()),
    }
}

fn is_narrow_int(ty: MirType) -> bool {
    matches!(
        ty,
        MirType::I8 | MirType::U8 | MirType::I16 | MirType::U16 | MirType::I32 | MirType::U32
    )
}

/// Inspect `host_mir` for any function-level `MirInlineAsm` statements AND combine them with any
/// top-level `asm("...")` blocks from the same TU:
/// 1. Rewrites each `MirFunc`'s `__gpucc_inline_asm_<k>` call symbol to a TU- and function-unique
///    symbol `__gpucc_host_iasm_<tu_tag>_<fn_idx>_<k>` so multiple functions/TUs never collide.
/// 2. Expands each inline asm template via `gpucc_as::inline::expand_inline_template` under the
///    target's AAPCS64 or SysV AMD64 calling convention.
/// 3. Assembles all inline-asm stubs and top-level `asm("...")` blocks via `gpucc_as::assemble`
///    into an in-memory ELF64 `ET_REL` object ready to be staged into a `SealedMemfd`!
pub fn materialize_tu_host_asm_object(
    host_mir: &mut MirModule,
    top_level_asms: &[String],
    ir_arch: IrTargetArch,
    tu_tag: usize,
) -> Result<Option<Vec<u8>>, String> {
    let has_fn_asm = host_mir.funcs.iter().any(|f| !f.inline_asms.is_empty());
    if !has_fn_asm && top_level_asms.is_empty() {
        return Ok(None);
    }
    let as_arch = map_as_arch(ir_arch)?;
    let mut asm_src = String::new();

    for top in top_level_asms {
        asm_src.push_str(top);
        if !asm_src.ends_with('\n') {
            asm_src.push('\n');
        }
    }

    if has_fn_asm {
        asm_src.push_str(".text\n");
        for (fi, func) in host_mir.funcs.iter_mut().enumerate() {
            if func.inline_asms.is_empty() {
                continue;
            }
            for k in 0..func.inline_asms.len() {
                let old_sym = format!("{PTX_INLINE_ASM_PREFIX}{k}");
                let unique_sym = format!("__gpucc_host_iasm_{tu_tag}_{fi}_{k}");

                let arg_tys = find_call_arg_types(func, &old_sym);
                for cs in &mut func.call_symbols {
                    if *cs == old_sym {
                        *cs = unique_sym.clone();
                    }
                }
                for ext in &mut host_mir.externs {
                    if ext.name == old_sym {
                        ext.name = unique_sym.clone();
                    }
                }

                let stub = synthesize_inline_asm_stub(
                    &unique_sym,
                    &func.inline_asms[k],
                    &arg_tys,
                    as_arch,
                )?;
                asm_src.push_str(&stub);
            }
        }
    }

    let elf_bytes = assemble(&asm_src, as_arch)
        .map_err(|e| format!("host assembly error in TU #{tu_tag}: {e}"))?;
    Ok(Some(elf_bytes))
}

fn find_call_arg_types(func: &MirFunc, target_sym: &str) -> Vec<MirType> {
    let Some(sym_id) = func
        .call_symbols
        .iter()
        .position(|s| s == target_sym)
        .map(|i| i as u32)
    else {
        return Vec::new();
    };
    let mut pending_args: Vec<MirType> = Vec::new();
    for inst in &func.insts {
        if inst.op == MirOp::CallArg {
            let idx = inst.aux as usize;
            if idx >= pending_args.len() {
                pending_args.resize(idx + 1, MirType::I64);
            }
            pending_args[idx] = inst.ty;
        } else if inst.op == MirOp::Call {
            if inst.src0 == sym_id {
                pending_args.truncate(inst.aux as usize);
                return pending_args;
            }
            pending_args.clear();
        }
    }
    Vec::new()
}

fn synthesize_inline_asm_stub(
    sym_name: &str,
    iasm: &MirInlineAsm,
    staged_arg_tys: &[MirType],
    arch: AsArch,
) -> Result<String, String> {
    let num_out = iasm.num_outputs as usize;
    let mut prologue = String::new();
    let mut epilogue = String::new();
    let mut operands: Vec<InlineOperand> = Vec::new();

    match arch {
        AsArch::Aarch64 => {
            const ARG_X: [&str; 8] = ["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"];
            const ARG_W: [&str; 8] = ["w0", "w1", "w2", "w3", "w4", "w5", "w6", "w7"];
            const SCR_X: [&str; 4] = ["x9", "x10", "x11", "x12"];
            const SCR_W: [&str; 4] = ["w9", "w10", "w11", "w12"];
            const PTR_SAVE: [&str; 4] = ["x13", "x14", "x15", "x16"];

            let reg_for = |idx: usize, ty: MirType| -> &'static str {
                if is_narrow_int(ty) { ARG_W[idx] } else { ARG_X[idx] }
            };

            if num_out == 0 {
                if staged_arg_tys.len() > 8 {
                    return Err("inline asm supports up to 8 register arguments on AArch64".to_string());
                }
                for (ai, &aty) in staged_arg_tys.iter().enumerate() {
                    operands.push(InlineOperand::new(reg_for(ai, aty)));
                }
            } else if num_out == 1 {
                let oty = iasm.output_tys[0];
                let rw = iasm.output_is_readwrite.first().copied().unwrap_or(false);
                if rw {
                    // `staged_args[0]` is initial `%0` in `x0`/`w0`; `staged_args[1..]` are inputs in `x1..`.
                    if staged_arg_tys.len() > 8 {
                        return Err("inline asm supports up to 8 register arguments on AArch64".to_string());
                    }
                    operands.push(InlineOperand::new(reg_for(0, oty)));
                    for (ai, &aty) in staged_arg_tys.iter().enumerate().skip(1) {
                        operands.push(InlineOperand::new(reg_for(ai, aty)));
                    }
                } else {
                    // `staged_args[0..]` are inputs starting at `x0`. Move incoming `x0 -> x9` so `%0` can write `x0`!
                    if staged_arg_tys.len() > 7 {
                        return Err("inline asm supports up to 7 inputs with 1 output on AArch64".to_string());
                    }
                    operands.push(InlineOperand::new(reg_for(0, oty)));
                    if !staged_arg_tys.is_empty() {
                        prologue.push_str("  mov x9, x0\n");
                        let first_in_reg = if is_narrow_int(staged_arg_tys[0]) { "w9" } else { "x9" };
                        operands.push(InlineOperand::new(first_in_reg));
                        for (ai, &aty) in staged_arg_tys.iter().enumerate().skip(1) {
                            operands.push(InlineOperand::new(reg_for(ai, aty)));
                        }
                    }
                }
            } else {
                // `output_via_ptrs`: `staged_args[0..num_out]` are output pointers in `x0..`.
                if num_out > 4 || staged_arg_tys.len() > 8 {
                    return Err("inline asm supports up to 4 pointer outputs and 8 total args on AArch64".to_string());
                }
                for j in 0..num_out {
                    let oty = iasm.output_tys[j];
                    let ptr_in = ARG_X[j];
                    let ptr_saved = PTR_SAVE[j];
                    prologue.push_str(&format!("  mov {ptr_saved}, {ptr_in}\n"));
                    if iasm.output_is_readwrite.get(j).copied().unwrap_or(false) {
                        if is_narrow_int(oty) {
                            prologue.push_str(&format!("  ldr {}, [{ptr_saved}]\n", SCR_W[j]));
                        } else {
                            prologue.push_str(&format!("  ldr {}, [{ptr_saved}]\n", SCR_X[j]));
                        }
                    }
                    let op_reg = if is_narrow_int(oty) { SCR_W[j] } else { SCR_X[j] };
                    operands.push(InlineOperand::new(op_reg));
                    if is_narrow_int(oty) {
                        epilogue.push_str(&format!("  str {}, [{ptr_saved}]\n", SCR_W[j]));
                    } else {
                        epilogue.push_str(&format!("  str {}, [{ptr_saved}]\n", SCR_X[j]));
                    }
                }
                for (ai, &aty) in staged_arg_tys.iter().enumerate().skip(num_out) {
                    operands.push(InlineOperand::new(reg_for(ai, aty)));
                }
            }
        }
        AsArch::X86_64 => {
            const ARG_Q: [&str; 6] = ["%rdi", "%rsi", "%rdx", "%rcx", "%r8", "%r9"];
            const ARG_D: [&str; 6] = ["%edi", "%esi", "%edx", "%ecx", "%r8d", "%r9d"];
            const OUT_Q: [&str; 3] = ["%rax", "%r10", "%r11"];
            const OUT_D: [&str; 3] = ["%eax", "%r10d", "%r11d"];

            let reg_for = |idx: usize, ty: MirType| -> &'static str {
                if is_narrow_int(ty) { ARG_D[idx] } else { ARG_Q[idx] }
            };

            if num_out == 0 {
                if staged_arg_tys.len() > 6 {
                    return Err("inline asm supports up to 6 register arguments on x86_64".to_string());
                }
                for (ai, &aty) in staged_arg_tys.iter().enumerate() {
                    operands.push(InlineOperand::new(reg_for(ai, aty)));
                }
            } else if num_out == 1 {
                let oty = iasm.output_tys[0];
                let rw = iasm.output_is_readwrite.first().copied().unwrap_or(false);
                let out_reg = if is_narrow_int(oty) { "%eax" } else { "%rax" };
                operands.push(InlineOperand::new(out_reg));
                if rw {
                    if staged_arg_tys.len() > 6 {
                        return Err("inline asm supports up to 6 register arguments on x86_64".to_string());
                    }
                    prologue.push_str("  movq %rdi, %rax\n");
                    for (ai, &aty) in staged_arg_tys.iter().enumerate().skip(1) {
                        operands.push(InlineOperand::new(reg_for(ai, aty)));
                    }
                } else {
                    if staged_arg_tys.len() > 6 {
                        return Err("inline asm supports up to 6 inputs with 1 output on x86_64".to_string());
                    }
                    for (ai, &aty) in staged_arg_tys.iter().enumerate() {
                        operands.push(InlineOperand::new(reg_for(ai, aty)));
                    }
                }
            } else {
                if num_out > 3 || staged_arg_tys.len() > 6 {
                    return Err("inline asm supports up to 3 pointer outputs and 6 total args on x86_64".to_string());
                }
                for j in 0..num_out {
                    let oty = iasm.output_tys[j];
                    let ptr_reg = ARG_Q[j];
                    if iasm.output_is_readwrite.get(j).copied().unwrap_or(false) {
                        if is_narrow_int(oty) {
                            prologue.push_str(&format!("  movl ({ptr_reg}), {}\n", OUT_D[j]));
                        } else {
                            prologue.push_str(&format!("  movq ({ptr_reg}), {}\n", OUT_Q[j]));
                        }
                    }
                    prologue.push_str(&format!("  pushq {ptr_reg}\n"));
                    let op_reg = if is_narrow_int(oty) { OUT_D[j] } else { OUT_Q[j] };
                    operands.push(InlineOperand::new(op_reg));
                }
                for (ai, &aty) in staged_arg_tys.iter().enumerate().skip(num_out) {
                    operands.push(InlineOperand::new(reg_for(ai, aty)));
                }
                for j in (0..num_out).rev() {
                    let oty = iasm.output_tys[j];
                    epilogue.push_str("  popq %rcx\n");
                    if is_narrow_int(oty) {
                        epilogue.push_str(&format!("  movl {}, (%rcx)\n", OUT_D[j]));
                    } else {
                        epilogue.push_str(&format!("  movq {}, (%rcx)\n", OUT_Q[j]));
                    }
                }
            }
        }
    }

    let expanded = expand_inline_template(&iasm.template, arch, &operands)
        .map_err(|e| format!("inline asm template error in `{sym_name}`: {e}"))?;

    let mut out = String::new();
    out.push_str(&format!(".globl {sym_name}\n.type {sym_name}, @function\n{sym_name}:\n"));
    out.push_str(&prologue);
    out.push_str("  ");
    out.push_str(&expanded);
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(&epilogue);
    out.push_str("  ret\n");
    Ok(out)
}

/// Prune unreferenced `MirModule::externs` and `GlobalSectionKind::Extern` entries before ELF64
/// object emission so header-only `extern` declarations (e.g. unused `<stdio.h>` prototypes) do
/// not emit phantom `SHN_UNDEF` symbol-table entries.
pub fn prune_unreferenced_host_externs(host_mir: &mut MirModule) {
    use std::collections::HashSet;
    use gpucc_ir::hir::GlobalSectionKind;

    let mut referenced: HashSet<String> = HashSet::new();
    for f in &host_mir.funcs {
        for sym in &f.call_symbols {
            referenced.insert(sym.clone());
        }
        for inst in &f.insts {
            if inst.op == MirOp::GlobalAddr
                && let Some(g) = host_mir.globals.get(inst.src0 as usize)
            {
                referenced.insert(g.name.clone());
            }
        }
    }
    for g in &host_mir.globals {
        for r in &g.relocs {
            referenced.insert(r.symbol.clone());
        }
    }
    for ctor in &host_mir.init_array_funcs {
        referenced.insert(ctor.clone());
    }

    host_mir.externs.retain(|e| referenced.contains(&e.name));
    host_mir
        .globals
        .retain(|g| g.section != GlobalSectionKind::Extern || referenced.contains(&g.name));
}

/// Synthesize an in-memory ELF64 `ET_REL` object via `gpucc-as` providing `STB_WEAK` no-op
/// definitions of the 8 `libcudart` fatbin-registration & launch ABI entrypoints.
///
/// Used ONLY when linking a hosted single-source `.cu` executable where `libcudart` is neither
/// explicitly requested (`-lcudart`) nor present in `-L` (such as pure FOSS Nix sandbox builds
/// verifying `.nv_fatbin` + `.nvFatBinSegment` + host execution without unfree `cuda_cudart`).
pub fn synthesize_weak_cudart_fallback_object(ir_arch: IrTargetArch) -> Result<Vec<u8>, String> {
    let as_arch = map_as_arch(ir_arch)?;
    let hooks = [
        "__cudaRegisterFatBinary",
        "__cudaRegisterFatBinaryEnd",
        "__cudaRegisterFunction",
        "__cudaRegisterVar",
        "__cudaUnregisterFatBinary",
        "__cudaPushCallConfiguration",
        "__cudaPopCallConfiguration",
        "cudaLaunchKernel",
    ];

    let mut asm = String::from(".text\n");
    for sym in hooks {
        asm.push_str(&format!(".weak {sym}\n.type {sym}, @function\n{sym}:\n"));
        match as_arch {
            AsArch::Aarch64 => {
                if sym == "__cudaRegisterFatBinary" {
                    // Return non-null dummy handle (`1`).
                    asm.push_str("  mov x0, #1\n  ret\n");
                } else {
                    asm.push_str("  mov x0, #0\n  ret\n");
                }
            }
            AsArch::X86_64 => {
                if sym == "__cudaRegisterFatBinary" {
                    asm.push_str("  movq $1, %rax\n  ret\n");
                } else {
                    asm.push_str("  xorl %eax, %eax\n  ret\n");
                }
            }
        }
    }

    assemble(&asm, as_arch).map_err(|e| format!("failed assembling weak cudart stub: {e}"))
}
