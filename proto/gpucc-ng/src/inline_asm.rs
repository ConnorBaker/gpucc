//! Host inline `asm(...)`, top-level `asm("...")`, GNU `__asm__("sym")` linkage renames,
//! relocatable ELF64 `.o` merging for `-c`, and passive CUDA fatbin-registration weak stubs
//! powered directly in-process by `gpucc-as`.

use std::collections::{HashMap, HashSet};

use gpucc_as::inline::{InlineOperand, expand_inline_template};
use gpucc_as::{Arch as AsArch, assemble};
use gpucc_ir::TargetArch as IrTargetArch;
use gpucc_ir::cuda_abi::PTX_INLINE_ASM_PREFIX;
use gpucc_ir::hir::{GlobalSectionKind, HirInlineAsm, HirModule};
use gpucc_ir::mir::{MirFunc, MirInlineAsm, MirModule, MirOp, MirType};

pub fn map_as_arch(ir_arch: IrTargetArch) -> Result<AsArch, String> {
    match ir_arch {
        IrTargetArch::AArch64 => Ok(AsArch::Aarch64),
        IrTargetArch::X86_64 => Ok(AsArch::X86_64),
        IrTargetArch::Ptx => {
            Err("`gpucc-as` requires host architecture `AArch64` or `X86_64`".to_string())
        }
    }
}

fn is_narrow_int(ty: MirType) -> bool {
    matches!(
        ty,
        MirType::I8 | MirType::U8 | MirType::I16 | MirType::U16 | MirType::I32 | MirType::U32
    )
}

fn is_gp_int_or_ptr(ty: MirType) -> bool {
    matches!(
        ty,
        MirType::I8
            | MirType::U8
            | MirType::I16
            | MirType::U16
            | MirType::I32
            | MirType::U32
            | MirType::I64
            | MirType::U64
            | MirType::Ptr
    )
}

fn fnv1a_64(seed: &str, extra: u64) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in seed.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    for b in extra.to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Check if an Itanium-mangled symbol `_Z...` encodes unqualified function/variable name `unqual`.
fn itanium_symbol_matches_unqualified(sym: &str, unqual: &str) -> bool {
    if sym == unqual {
        return true;
    }
    let len_prefix = format!("{}{}", unqual.len(), unqual);
    if let Some(rest) = sym.strip_prefix("_Z") {
        if rest.starts_with(&len_prefix) {
            return true;
        }
        // Nested namespace/class `_ZN...<len><unqual>E...`
        if let Some(nested) = rest.strip_prefix('N')
            && nested.contains(&format!("{len_prefix}E"))
        {
            return true;
        }
    }
    false
}

/// Apply GNU `__asm__("target_sym")` declaration/definition symbol renames (including glibc
/// `__REDIRECT` / `__REDIRECT_NTH` such as `strtol -> __isoc23_strtol` and user custom symbols)
/// across all functions, call targets, externs, globals, relocations, and `.init_array` entries.
pub fn apply_asm_symbol_renames(
    host_mir: &mut MirModule,
    exact_renames: &HashMap<String, String>,
    cxx_unqual_renames: &[(String, String)],
) -> Result<(), String> {
    if exact_renames.is_empty() && cxx_unqual_renames.is_empty() {
        return Ok(());
    }

    let mut eff: HashMap<String, String> = exact_renames.clone();

    if !cxx_unqual_renames.is_empty() {
        let mut all_syms: HashSet<String> = HashSet::new();
        for f in &host_mir.funcs {
            all_syms.insert(f.name.clone());
            for cs in &f.call_symbols {
                all_syms.insert(cs.clone());
            }
        }
        for ext in &host_mir.externs {
            all_syms.insert(ext.name.clone());
        }
        for g in &host_mir.globals {
            all_syms.insert(g.name.clone());
            for r in &g.relocs {
                all_syms.insert(r.symbol.clone());
            }
        }
        for (unqual, target_sym) in cxx_unqual_renames {
            let matches: Vec<&String> = all_syms
                .iter()
                .filter(|s| itanium_symbol_matches_unqualified(s, unqual))
                .collect();
            if matches.len() > 1 {
                return Err(format!(
                    "ambiguous `__asm__(\"{target_sym}\")` label on overloaded C++ declaration `{unqual}`"
                ));
            }
            if let Some(m) = matches.first() {
                eff.insert((*m).clone(), target_sym.clone());
            }
        }
    }

    if eff.is_empty() {
        return Ok(());
    }

    for f in &mut host_mir.funcs {
        if let Some(new_name) = eff.get(&f.name) {
            f.name = new_name.clone();
        }
        for cs in &mut f.call_symbols {
            if let Some(new_cs) = eff.get(cs) {
                *cs = new_cs.clone();
            }
        }
    }

    for ext in &mut host_mir.externs {
        if let Some(new_ext) = eff.get(&ext.name) {
            ext.name = new_ext.clone();
        }
    }
    // Deduplicate externs in case a header declared both `foo __asm__("bar")` and `bar`.
    let mut seen_ext: HashSet<String> = HashSet::with_capacity(host_mir.externs.len());
    host_mir.externs.retain(|e| seen_ext.insert(e.name.clone()));

    for g in &mut host_mir.globals {
        if let Some(new_g) = eff.get(&g.name) {
            g.name = new_g.clone();
        }
        for r in &mut g.relocs {
            if let Some(new_r) = eff.get(&r.symbol) {
                r.symbol = new_r.clone();
            }
        }
    }

    for ctor in &mut host_mir.init_array_funcs {
        if let Some(new_c) = eff.get(ctor) {
            *ctor = new_c.clone();
        }
    }

    Ok(())
}

/// Inspect `host_mir` for any function-level `MirInlineAsm` statements AND combine them with any
/// top-level `asm("...")` blocks from the same TU:
/// 1. Strictly validates every host `HirInlineAsm`'s output constraints (`=r`, `=&r`, `+r`, `+&r`),
///    input constraints (`r`), integer/pointer operand types, and clobber list!
/// 2. Rewrites each `MirFunc`'s `__gpucc_inline_asm_<k>` call symbol to a globally unique symbol
///    `__gpucc_host_iasm_<tu_hash>_<fn_idx>_<k>` so separately `-c`-compiled `.o` files never collide.
/// 3. Saves and restores any clobbered callee-saved registers (`x19..x30` on AArch64;
///    `%rbx, %rbp, %r12..%r15` on x86_64) around the expanded template.
/// 4. Assembles all inline-asm stubs and top-level `asm("...")` blocks via `gpucc_as::assemble`
///    into an in-memory ELF64 `ET_REL` object.
pub fn materialize_tu_host_asm_object(
    hir_module: &HirModule,
    host_mir: &mut MirModule,
    top_level_asms: &[String],
    ir_arch: IrTargetArch,
    tu_seed: &str,
) -> Result<Option<Vec<u8>>, String> {
    let has_fn_asm = host_mir.funcs.iter().any(|f| !f.inline_asms.is_empty());
    if !has_fn_asm && top_level_asms.is_empty() {
        return Ok(None);
    }
    let as_arch = map_as_arch(ir_arch)?;
    let tu_hash = fnv1a_64(tu_seed, host_mir.content_fingerprint());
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
            let hir_fn = hir_module.funcs.iter().find(|hf| hf.name == func.name);

            for k in 0..func.inline_asms.len() {
                let old_sym = format!("{PTX_INLINE_ASM_PREFIX}{k}");
                let unique_sym = format!("__gpucc_host_iasm_{tu_hash:016x}_{fi}_{k}");

                let hir_iasm = hir_fn.and_then(|hf| hf.inline_asms.get(k));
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
                    &func.name,
                    &func.inline_asms[k],
                    hir_iasm,
                    &arg_tys,
                    as_arch,
                )?;
                asm_src.push_str(&stub);
            }
        }
    }

    let elf_bytes = assemble(&asm_src, as_arch)
        .map_err(|e| format!("host assembly error in `{tu_seed}`: {e}"))?;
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

fn validate_host_inline_asm_constraints(
    fn_name: &str,
    iasm: &MirInlineAsm,
    hir_iasm: Option<&HirInlineAsm>,
    staged_arg_tys: &[MirType],
) -> Result<(), String> {
    for &oty in &iasm.output_tys {
        if !is_gp_int_or_ptr(oty) {
            return Err(format!(
                "unsupported floating-point output operand in host inline `asm` in `{fn_name}` (only integer/pointer GP register operands are supported)"
            ));
        }
    }
    for &aty in staged_arg_tys {
        if !is_gp_int_or_ptr(aty) {
            return Err(format!(
                "unsupported floating-point input operand in host inline `asm` in `{fn_name}` (only integer/pointer GP register operands are supported)"
            ));
        }
    }

    if let Some(hasm) = hir_iasm {
        for (constr, _, _) in &hasm.outputs {
            let c = constr.trim();
            if !matches!(c, "=r" | "=&r" | "+r" | "+&r") {
                return Err(format!(
                    "unsupported host inline `asm` output constraint `{c}` in `{fn_name}` (supported: `=r`, `=&r`, `+r`, `+&r`)"
                ));
            }
        }
        for (constr, _) in &hasm.inputs {
            let c = constr.trim();
            if c != "r" {
                return Err(format!(
                    "unsupported host inline `asm` input constraint `{c}` in `{fn_name}` (supported: `r`)"
                ));
            }
        }
    }
    Ok(())
}

/// Canonicalize an AArch64 register token (`w0` -> `x0`, `fp` -> `x29`, `lr` -> `x30`, `ip0` -> `x16`)
/// and validate clobbers, returning any callee-saved `x19..x30` registers that must be saved/restored.
fn classify_aarch64_clobbers(
    fn_name: &str,
    clobbers: &[String],
    used_reg_families: &HashSet<&'static str>,
) -> Result<Vec<&'static str>, String> {
    const ALL_X: [&str; 31] = [
        "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13",
        "x14", "x15", "x16", "x17", "x18", "x19", "x20", "x21", "x22", "x23", "x24", "x25",
        "x26", "x27", "x28", "x29", "x30",
    ];
    let mut callee_saves: Vec<&'static str> = Vec::new();

    for raw in clobbers {
        let lower = raw.trim().trim_start_matches('%').to_ascii_lowercase();
        if matches!(lower.as_str(), "memory" | "cc") {
            continue;
        }
        if matches!(lower.as_str(), "sp" | "wsp" | "xzr" | "wzr") {
            return Err(format!(
                "unsupported stack/zero-register clobber `{raw}` in host inline `asm` in `{fn_name}`"
            ));
        }
        let reg_num: Option<usize> = match lower.as_str() {
            "fp" => Some(29),
            "lr" => Some(30),
            "ip0" => Some(16),
            "ip1" => Some(17),
            _ => lower
                .strip_prefix(['x', 'w'])
                .and_then(|d| d.parse::<usize>().ok())
                .filter(|&n| n <= 30),
        };
        if let Some(n) = reg_num {
            if n == 18 {
                return Err(format!(
                    "unsupported platform register clobber `x18` in `{fn_name}`"
                ));
            }
            let canon = ALL_X[n];
            if used_reg_families.contains(canon) {
                return Err(format!(
                    "inline `asm` clobber `{raw}` conflicts with allocated operand/scratch register `{canon}` in `{fn_name}`"
                ));
            }
            if n >= 19 && !callee_saves.contains(&canon) {
                callee_saves.push(canon);
            }
            continue;
        }

        // Caller-saved SIMD/FP `v0..v7` / `v16..v31` are already clobbered across `MirOp::Call`;
        // callee-saved `v8..v15` (`d8..d15`) are rejected cleanly unless preserved.
        if let Some(vn) = lower
            .strip_prefix(['v', 'q', 'd', 's', 'h', 'b'])
            .and_then(|d| d.parse::<usize>().ok())
            .filter(|&n| n <= 31)
        {
            if (8..=15).contains(&vn) {
                return Err(format!(
                    "callee-saved SIMD/FP register clobber `{raw}` is not supported in host inline `asm` in `{fn_name}`"
                ));
            }
            continue;
        }

        return Err(format!(
            "unknown or unsupported clobber `{raw}` in host inline `asm` in `{fn_name}`"
        ));
    }

    Ok(callee_saves)
}

/// Canonicalize an x86_64 register clobber and return any callee-saved GP registers
/// (`%rbx`, `%rbp`, `%r12`..`%r15`) that must be saved/restored.
fn classify_x86_64_clobbers(
    fn_name: &str,
    clobbers: &[String],
    used_reg_families: &HashSet<&'static str>,
) -> Result<Vec<&'static str>, String> {
    const FAMILIES: [(&str, &[&str], bool); 16] = [
        ("rax", &["rax", "eax", "ax", "al", "ah"], false),
        ("rcx", &["rcx", "ecx", "cx", "cl", "ch"], false),
        ("rdx", &["rdx", "edx", "dx", "dl", "dh"], false),
        ("rbx", &["rbx", "ebx", "bx", "bl", "bh"], true),
        ("rsp", &["rsp", "esp", "sp", "spl"], false),
        ("rbp", &["rbp", "ebp", "bp", "bpl"], true),
        ("rsi", &["rsi", "esi", "si", "sil"], false),
        ("rdi", &["rdi", "edi", "di", "dil"], false),
        ("r8", &["r8", "r8d", "r8w", "r8b"], false),
        ("r9", &["r9", "r9d", "r9w", "r9b"], false),
        ("r10", &["r10", "r10d", "r10w", "r10b"], false),
        ("r11", &["r11", "r11d", "r11w", "r11b"], false),
        ("r12", &["r12", "r12d", "r12w", "r12b"], true),
        ("r13", &["r13", "r13d", "r13w", "r13b"], true),
        ("r14", &["r14", "r14d", "r14w", "r14b"], true),
        ("r15", &["r15", "r15d", "r15w", "r15b"], true),
    ];

    let mut callee_saves: Vec<&'static str> = Vec::new();
    for raw in clobbers {
        let lower = raw.trim().trim_start_matches('%').to_ascii_lowercase();
        if matches!(lower.as_str(), "memory" | "cc" | "flags" | "dirflag" | "fpsr") {
            continue;
        }
        if let Some(&(canon, _, is_callee_saved)) =
            FAMILIES.iter().find(|(_, aliases, _)| aliases.contains(&lower.as_str()))
        {
            if canon == "rsp" {
                return Err(format!(
                    "unsupported stack-pointer clobber `{raw}` in host inline `asm` in `{fn_name}`"
                ));
            }
            if used_reg_families.contains(canon) {
                return Err(format!(
                    "inline `asm` clobber `{raw}` conflicts with allocated operand/scratch register `%{canon}` in `{fn_name}`"
                ));
            }
            if is_callee_saved && !callee_saves.contains(&canon) {
                callee_saves.push(canon);
            }
            continue;
        }
        // All `xmm0..xmm15` / `ymm0..ymm15` are caller-saved under SysV AMD64!
        if lower
            .strip_prefix("xmm")
            .or_else(|| lower.strip_prefix("ymm"))
            .or_else(|| lower.strip_prefix("zmm"))
            .and_then(|d| d.parse::<usize>().ok())
            .is_some_and(|n| n <= 31)
        {
            continue;
        }
        return Err(format!(
            "unknown or unsupported clobber `{raw}` in host inline `asm` in `{fn_name}`"
        ));
    }

    Ok(callee_saves)
}

fn synthesize_inline_asm_stub(
    sym_name: &str,
    fn_name: &str,
    iasm: &MirInlineAsm,
    hir_iasm: Option<&HirInlineAsm>,
    staged_arg_tys: &[MirType],
    arch: AsArch,
) -> Result<String, String> {
    validate_host_inline_asm_constraints(fn_name, iasm, hir_iasm, staged_arg_tys)?;
    let clobbers: &[String] = hir_iasm.map(|h| h.clobbers.as_slice()).unwrap_or(&[]);

    let num_out = iasm.num_outputs as usize;
    let mut save_prologue = String::new();
    let mut prologue = String::new();
    let mut epilogue = String::new();
    let mut restore_epilogue = String::new();
    let mut operands: Vec<InlineOperand> = Vec::new();

    match arch {
        AsArch::Aarch64 => {
            const ARG_X: [&str; 8] = ["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"];
            const ARG_W: [&str; 8] = ["w0", "w1", "w2", "w3", "w4", "w5", "w6", "w7"];
            const SCR_X: [&str; 4] = ["x9", "x10", "x11", "x12"];
            const SCR_W: [&str; 4] = ["w9", "w10", "w11", "w12"];
            const PTR_SAVE: [&str; 4] = ["x13", "x14", "x15", "x16"];

            let mut used_x: HashSet<&'static str> = HashSet::new();
            let reg_for = |idx: usize, ty: MirType| -> &'static str {
                if is_narrow_int(ty) {
                    ARG_W[idx]
                } else {
                    ARG_X[idx]
                }
            };

            if num_out == 0 {
                if staged_arg_tys.len() > 8 {
                    return Err(
                        "inline asm supports up to 8 register arguments on AArch64".to_string()
                    );
                }
                for (ai, &aty) in staged_arg_tys.iter().enumerate() {
                    used_x.insert(ARG_X[ai]);
                    operands.push(InlineOperand::new(reg_for(ai, aty)));
                }
            } else if num_out == 1 {
                let oty = iasm.output_tys[0];
                let rw = iasm.output_is_readwrite.first().copied().unwrap_or(false);
                used_x.insert("x0");
                if rw {
                    if staged_arg_tys.len() > 8 {
                        return Err(
                            "inline asm supports up to 8 register arguments on AArch64".to_string()
                        );
                    }
                    operands.push(InlineOperand::new(reg_for(0, oty)));
                    for (ai, &aty) in staged_arg_tys.iter().enumerate().skip(1) {
                        used_x.insert(ARG_X[ai]);
                        operands.push(InlineOperand::new(reg_for(ai, aty)));
                    }
                } else {
                    if staged_arg_tys.len() > 7 {
                        return Err(
                            "inline asm supports up to 7 inputs with 1 output on AArch64"
                                .to_string(),
                        );
                    }
                    operands.push(InlineOperand::new(reg_for(0, oty)));
                    if !staged_arg_tys.is_empty() {
                        used_x.insert("x9");
                        prologue.push_str("  mov x9, x0\n");
                        let first_in_reg = if is_narrow_int(staged_arg_tys[0]) {
                            "w9"
                        } else {
                            "x9"
                        };
                        operands.push(InlineOperand::new(first_in_reg));
                        for (ai, &aty) in staged_arg_tys.iter().enumerate().skip(1) {
                            used_x.insert(ARG_X[ai]);
                            operands.push(InlineOperand::new(reg_for(ai, aty)));
                        }
                    }
                }
            } else {
                if num_out > 4 || staged_arg_tys.len() > 8 {
                    return Err(
                        "inline asm supports up to 4 pointer outputs and 8 total args on AArch64"
                            .to_string(),
                    );
                }
                for j in 0..num_out {
                    let oty = iasm.output_tys[j];
                    let ptr_in = ARG_X[j];
                    let ptr_saved = PTR_SAVE[j];
                    used_x.insert(SCR_X[j]);
                    used_x.insert(PTR_SAVE[j]);
                    prologue.push_str(&format!("  mov {ptr_saved}, {ptr_in}\n"));
                    if iasm.output_is_readwrite.get(j).copied().unwrap_or(false) {
                        if is_narrow_int(oty) {
                            prologue.push_str(&format!("  ldr {}, [{ptr_saved}]\n", SCR_W[j]));
                        } else {
                            prologue.push_str(&format!("  ldr {}, [{ptr_saved}]\n", SCR_X[j]));
                        }
                    }
                    let op_reg = if is_narrow_int(oty) {
                        SCR_W[j]
                    } else {
                        SCR_X[j]
                    };
                    operands.push(InlineOperand::new(op_reg));
                    if is_narrow_int(oty) {
                        epilogue.push_str(&format!("  str {}, [{ptr_saved}]\n", SCR_W[j]));
                    } else {
                        epilogue.push_str(&format!("  str {}, [{ptr_saved}]\n", SCR_X[j]));
                    }
                }
                for (ai, &aty) in staged_arg_tys.iter().enumerate().skip(num_out) {
                    used_x.insert(ARG_X[ai]);
                    operands.push(InlineOperand::new(reg_for(ai, aty)));
                }
            }

            let callee_saves = classify_aarch64_clobbers(fn_name, clobbers, &used_x)?;
            let mut pairs: Vec<(&str, Option<&str>)> = Vec::new();
            let mut idx = 0usize;
            while idx < callee_saves.len() {
                let r0 = callee_saves[idx];
                let r1 = callee_saves.get(idx + 1).copied();
                pairs.push((r0, r1));
                idx += 2;
            }
            for &(r0, r1_opt) in &pairs {
                if let Some(r1) = r1_opt {
                    save_prologue.push_str(&format!("  stp {r0}, {r1}, [sp, #-16]!\n"));
                } else {
                    save_prologue.push_str(&format!("  str {r0}, [sp, #-16]!\n"));
                }
            }
            for &(r0, r1_opt) in pairs.iter().rev() {
                if let Some(r1) = r1_opt {
                    restore_epilogue.push_str(&format!("  ldp {r0}, {r1}, [sp], #16\n"));
                } else {
                    restore_epilogue.push_str(&format!("  ldr {r0}, [sp], #16\n"));
                }
            }
        }
        AsArch::X86_64 => {
            const ARG_FAM: [&str; 6] = ["rdi", "rsi", "rdx", "rcx", "r8", "r9"];
            const ARG_Q: [&str; 6] = ["%rdi", "%rsi", "%rdx", "%rcx", "%r8", "%r9"];
            const ARG_D: [&str; 6] = ["%edi", "%esi", "%edx", "%ecx", "%r8d", "%r9d"];
            const OUT_FAM: [&str; 3] = ["rax", "r10", "r11"];
            const OUT_Q: [&str; 3] = ["%rax", "%r10", "%r11"];
            const OUT_D: [&str; 3] = ["%eax", "%r10d", "%r11d"];

            let mut used_fam: HashSet<&'static str> = HashSet::new();
            let reg_for = |idx: usize, ty: MirType| -> &'static str {
                if is_narrow_int(ty) {
                    ARG_D[idx]
                } else {
                    ARG_Q[idx]
                }
            };

            if num_out == 0 {
                if staged_arg_tys.len() > 6 {
                    return Err(
                        "inline asm supports up to 6 register arguments on x86_64".to_string()
                    );
                }
                for (ai, &aty) in staged_arg_tys.iter().enumerate() {
                    used_fam.insert(ARG_FAM[ai]);
                    operands.push(InlineOperand::new(reg_for(ai, aty)));
                }
            } else if num_out == 1 {
                let oty = iasm.output_tys[0];
                let rw = iasm.output_is_readwrite.first().copied().unwrap_or(false);
                used_fam.insert("rax");
                let out_reg = if is_narrow_int(oty) { "%eax" } else { "%rax" };
                operands.push(InlineOperand::new(out_reg));
                if rw {
                    if staged_arg_tys.len() > 6 {
                        return Err(
                            "inline asm supports up to 6 register arguments on x86_64".to_string()
                        );
                    }
                    prologue.push_str("  movq %rdi, %rax\n");
                    for (ai, &aty) in staged_arg_tys.iter().enumerate().skip(1) {
                        used_fam.insert(ARG_FAM[ai]);
                        operands.push(InlineOperand::new(reg_for(ai, aty)));
                    }
                } else {
                    if staged_arg_tys.len() > 6 {
                        return Err(
                            "inline asm supports up to 6 inputs with 1 output on x86_64"
                                .to_string(),
                        );
                    }
                    for (ai, &aty) in staged_arg_tys.iter().enumerate() {
                        used_fam.insert(ARG_FAM[ai]);
                        operands.push(InlineOperand::new(reg_for(ai, aty)));
                    }
                }
            } else {
                if num_out > 3 || staged_arg_tys.len() > 6 {
                    return Err(
                        "inline asm supports up to 3 pointer outputs and 6 total args on x86_64"
                            .to_string(),
                    );
                }
                for j in 0..num_out {
                    let oty = iasm.output_tys[j];
                    let ptr_reg = ARG_Q[j];
                    used_fam.insert(OUT_FAM[j]);
                    if iasm.output_is_readwrite.get(j).copied().unwrap_or(false) {
                        if is_narrow_int(oty) {
                            prologue.push_str(&format!("  movl ({ptr_reg}), {}\n", OUT_D[j]));
                        } else {
                            prologue.push_str(&format!("  movq ({ptr_reg}), {}\n", OUT_Q[j]));
                        }
                    }
                    prologue.push_str(&format!("  pushq {ptr_reg}\n"));
                    let op_reg = if is_narrow_int(oty) {
                        OUT_D[j]
                    } else {
                        OUT_Q[j]
                    };
                    operands.push(InlineOperand::new(op_reg));
                }
                for (ai, &aty) in staged_arg_tys.iter().enumerate().skip(num_out) {
                    used_fam.insert(ARG_FAM[ai]);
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

            let callee_saves = classify_x86_64_clobbers(fn_name, clobbers, &used_fam)?;
            for &cs in &callee_saves {
                save_prologue.push_str(&format!("  pushq %{cs}\n"));
            }
            for &cs in callee_saves.iter().rev() {
                restore_epilogue.push_str(&format!("  popq %{cs}\n"));
            }
        }
    }

    let expanded = expand_inline_template(&iasm.template, arch, &operands)
        .map_err(|e| format!("inline asm template error in `{fn_name}`: {e}"))?;

    let mut out = String::new();
    out.push_str(&format!(
        ".globl {sym_name}\n.type {sym_name}, @function\n{sym_name}:\n"
    ));
    out.push_str(&save_prologue);
    out.push_str(&prologue);
    out.push_str("  ");
    out.push_str(&expanded);
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(&epilogue);
    out.push_str(&restore_epilogue);
    out.push_str("  ret\n");
    Ok(out)
}

/// Prune unreferenced `MirModule::externs` and `GlobalSectionKind::Extern` entries before ELF64
/// object emission so header-only `extern` declarations (e.g. unused `<stdio.h>` / `<stdlib.h>`
/// prototypes) do not emit phantom `SHN_UNDEF` symbol-table entries.
pub fn prune_unreferenced_host_externs(host_mir: &mut MirModule) {
    let mut referenced: HashSet<String> = HashSet::new();
    for f in &host_mir.funcs {
        // Note: both `MirOp::Call` and `MirOp::SymbolAddr` intern their target symbol in `call_symbols`.
        for sym in &f.call_symbols {
            referenced.insert(sym.clone());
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

/// Synthesize an in-memory ELF64 `ET_REL` object via `gpucc-as` providing:
/// 1. `STB_WEAK` passive no-op definitions for the 5 `.init_array` fatbin module-registration hooks
///    (`__cudaRegisterFatBinary`, `__cudaRegisterFatBinaryEnd`, `__cudaRegisterFunction`,
///    `__cudaRegisterVar`, `__cudaUnregisterFatBinary`), and
/// 2. `STB_WEAK` immediate-abort trap guards (`exit_group(127)` + `brk #1` / `ud2`) for the 3
///    kernel-launch ABI entrypoints (`__cudaPushCallConfiguration`, `__cudaPopCallConfiguration`,
///    `cudaLaunchKernel`), which are referenced by synthesized `__global__` host stubs whose
///    addresses are taken by `__cudaRegisterFunction`.
///
/// CRITICAL SAFETY CONTRACT:
/// - Direct compilation/linking of any TU with `has_cuda_launches == true` (`kernel<<<...>>>`)
///   without a real `libcudart` is rejected at link time in `build_link_plan`.
/// - Even if a precompiled `.o` or indirect call ever invokes a launch entrypoint at runtime
///   without a real `libcudart.so` overriding these `STB_WEAK` symbols, the process immediately
///   terminates with exit status `127` — NEVER returning `0` (`cudaSuccess`) as a silent no-op!
pub fn synthesize_weak_cudart_registration_stub(ir_arch: IrTargetArch) -> Result<Vec<u8>, String> {
    let as_arch = map_as_arch(ir_arch)?;
    let registration_hooks = [
        "__cudaRegisterFatBinary",
        "__cudaRegisterFatBinaryEnd",
        "__cudaRegisterFunction",
        "__cudaRegisterVar",
        "__cudaUnregisterFatBinary",
    ];
    let aborting_launch_hooks = [
        "__cudaPushCallConfiguration",
        "__cudaPopCallConfiguration",
        "cudaLaunchKernel",
    ];

    let mut asm = String::from(".text\n");
    for sym in registration_hooks {
        asm.push_str(&format!(".weak {sym}\n.type {sym}, @function\n{sym}:\n"));
        match as_arch {
            AsArch::Aarch64 => {
                if sym == "__cudaRegisterFatBinary" {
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

    for sym in aborting_launch_hooks {
        asm.push_str(&format!(".weak {sym}\n.type {sym}, @function\n{sym}:\n"));
        match as_arch {
            AsArch::Aarch64 => {
                // Linux AArch64 `SYS_exit_group` (94) with status 127 + hardware trap fallback.
                asm.push_str("  mov x0, #127\n  mov x8, #94\n  svc #0\n  brk #1\n");
            }
            AsArch::X86_64 => {
                // Linux x86_64 `SYS_exit_group` (231) with status 127 + `ud2` hardware trap fallback.
                asm.push_str("  movl $127, %edi\n  movl $231, %eax\n  syscall\n  ud2\n");
            }
        }
    }

    assemble(&asm, as_arch)
        .map_err(|e| format!("failed assembling weak cudart registration stub: {e}"))
}

// ============================================================================
// Pure-Rust ELF64 `ET_REL` Object Merger for `-c` Mode (Host IR + Inline/Top Asm)
// ============================================================================

const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_NOBITS: u32 = 8;
const SHT_GROUP: u32 = 17;
const SHN_LORESERVE: u16 = 0xff00;

#[derive(Clone)]
struct ParsedRelSec {
    name: String,
    sh_type: u32,
    sh_flags: u64,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u64,
    sh_entsize: u64,
    data: Vec<u8>,
    nobits_size: u64,
}

#[derive(Clone)]
struct ParsedRelSym {
    name: String,
    st_info: u8,
    st_other: u8,
    st_shndx: u16,
    st_value: u64,
    st_size: u64,
}

struct ParsedRelObj {
    e_machine: u16,
    e_flags: u32,
    shstrndx: usize,
    symtab_ndx: Option<usize>,
    symtab_strndx: Option<usize>,
    sections: Vec<ParsedRelSec>,
    symbols: Vec<ParsedRelSym>,
}

fn rd_u16(b: &[u8], off: usize) -> Result<u16, String> {
    let s = b
        .get(off..off + 2)
        .ok_or_else(|| "truncated ELF64 u16".to_string())?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn rd_u32(b: &[u8], off: usize) -> Result<u32, String> {
    let s = b
        .get(off..off + 4)
        .ok_or_else(|| "truncated ELF64 u32".to_string())?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn rd_u64(b: &[u8], off: usize) -> Result<u64, String> {
    let s = b
        .get(off..off + 8)
        .ok_or_else(|| "truncated ELF64 u64".to_string())?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn rd_cstr(strtab: &[u8], off: usize) -> String {
    if off >= strtab.len() {
        return String::new();
    }
    let tail = &strtab[off..];
    let end = tail.iter().position(|&c| c == 0).unwrap_or(tail.len());
    String::from_utf8_lossy(&tail[..end]).into_owned()
}

fn parse_elf64_rel(bytes: &[u8]) -> Result<ParsedRelObj, String> {
    if bytes.len() < 64 || &bytes[0..4] != b"\x7fELF" || bytes[4] != 2 || bytes[5] != 1 {
        return Err("invalid ELF64 little-endian header".to_string());
    }
    let e_type = rd_u16(bytes, 16)?;
    if e_type != 1 {
        return Err(format!("expected ET_REL (1), got {e_type}"));
    }
    let e_machine = rd_u16(bytes, 18)?;
    let e_flags = rd_u32(bytes, 48)?;
    let e_shoff = rd_u64(bytes, 40)? as usize;
    let e_shentsize = rd_u16(bytes, 58)? as usize;
    let e_shnum = rd_u16(bytes, 60)? as usize;
    let shstrndx = rd_u16(bytes, 62)? as usize;

    if e_shentsize < 64 || shstrndx >= e_shnum {
        return Err("malformed ELF64 section header table".to_string());
    }

    let mut raw_shdrs = Vec::with_capacity(e_shnum);
    for idx in 0..e_shnum {
        let base = e_shoff + idx * e_shentsize;
        let sh_name = rd_u32(bytes, base)? as usize;
        let sh_type = rd_u32(bytes, base + 4)?;
        let sh_flags = rd_u64(bytes, base + 8)?;
        let sh_offset = rd_u64(bytes, base + 24)? as usize;
        let sh_size = rd_u64(bytes, base + 32)? as usize;
        let sh_link = rd_u32(bytes, base + 40)?;
        let sh_info = rd_u32(bytes, base + 44)?;
        let sh_addralign = rd_u64(bytes, base + 48)?;
        let sh_entsize = rd_u64(bytes, base + 56)?;
        let data = if sh_type == 0 || sh_type == SHT_NOBITS || sh_size == 0 {
            Vec::new()
        } else {
            bytes
                .get(sh_offset..sh_offset + sh_size)
                .ok_or_else(|| "truncated ELF64 section payload".to_string())?
                .to_vec()
        };
        raw_shdrs.push((
            sh_name,
            ParsedRelSec {
                name: String::new(),
                sh_type,
                sh_flags,
                sh_link,
                sh_info,
                sh_addralign,
                sh_entsize,
                data,
                nobits_size: if sh_type == SHT_NOBITS {
                    sh_size as u64
                } else {
                    0
                },
            },
        ));
    }

    let shstrtab = raw_shdrs[shstrndx].1.data.clone();
    let mut sections = Vec::with_capacity(e_shnum);
    let mut symtab_ndx = None;
    let mut symtab_strndx = None;
    for (idx, (name_off, mut sec)) in raw_shdrs.into_iter().enumerate() {
        sec.name = rd_cstr(&shstrtab, name_off);
        if sec.sh_type == SHT_SYMTAB {
            symtab_ndx = Some(idx);
            symtab_strndx = Some(sec.sh_link as usize);
        }
        sections.push(sec);
    }

    let mut symbols = Vec::new();
    if let (Some(st_idx), Some(str_idx)) = (symtab_ndx, symtab_strndx) {
        let sym_bytes = &sections[st_idx].data;
        let str_bytes = sections
            .get(str_idx)
            .map(|s| s.data.as_slice())
            .unwrap_or(&[]);
        let count = sym_bytes.len() / 24;
        symbols.reserve(count);
        for k in 0..count {
            let b = k * 24;
            let st_name = rd_u32(sym_bytes, b)? as usize;
            let st_info = sym_bytes[b + 4];
            let st_other = sym_bytes[b + 5];
            let st_shndx = rd_u16(sym_bytes, b + 6)?;
            let st_value = rd_u64(sym_bytes, b + 8)?;
            let st_size = rd_u64(sym_bytes, b + 16)?;
            symbols.push(ParsedRelSym {
                name: rd_cstr(str_bytes, st_name),
                st_info,
                st_other,
                st_shndx,
                st_value,
                st_size,
            });
        }
    }

    Ok(ParsedRelObj {
        e_machine,
        e_flags,
        shstrndx,
        symtab_ndx,
        symtab_strndx,
        sections,
        symbols,
    })
}

/// Merge two same-architecture ELF64 `ET_REL` objects (`base` from `gpucc-ir` and `extra` from
/// `gpucc-as` containing synthesized inline-asm stubs and/or top-level `asm("...")` blocks) into
/// a single self-contained ELF64 `ET_REL` `.o` file for `-c` compilation!
pub fn merge_relocatable_elf64_objects(base: &[u8], extra: &[u8]) -> Result<Vec<u8>, String> {
    let obj_a = parse_elf64_rel(base)?;
    let obj_b = parse_elf64_rel(extra)?;
    if obj_a.e_machine != obj_b.e_machine {
        return Err(format!(
            "cannot merge ET_REL objects of mismatched e_machine ({} vs {})",
            obj_a.e_machine, obj_b.e_machine
        ));
    }

    let is_meta_sec = |obj: &ParsedRelObj, idx: usize| -> bool {
        idx == 0
            || idx == obj.shstrndx
            || obj.symtab_ndx == Some(idx)
            || obj.symtab_strndx == Some(idx)
    };

    let mut out_secs: Vec<ParsedRelSec> = Vec::new();
    out_secs.push(ParsedRelSec {
        name: String::new(),
        sh_type: 0,
        sh_flags: 0,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 0,
        sh_entsize: 0,
        data: Vec::new(),
        nobits_size: 0,
    });

    let mut map_sec_a = vec![0u16; obj_a.sections.len()];
    let mut saw_gnu_stack = false;
    for (idx, sec) in obj_a.sections.iter().enumerate() {
        if is_meta_sec(&obj_a, idx) {
            continue;
        }
        if sec.name == ".note.GNU-stack" {
            saw_gnu_stack = true;
        }
        let new_idx = out_secs.len() as u16;
        map_sec_a[idx] = new_idx;
        out_secs.push(sec.clone());
    }

    let base_content_count = out_secs.len();
    let mut map_sec_b = vec![0u16; obj_b.sections.len()];
    for (idx, sec) in obj_b.sections.iter().enumerate() {
        if is_meta_sec(&obj_b, idx) {
            continue;
        }
        if sec.name == ".note.GNU-stack" && saw_gnu_stack && sec.data.is_empty() {
            continue;
        }
        let new_idx = out_secs.len() as u16;
        map_sec_b[idx] = new_idx;
        out_secs.push(sec.clone());
    }

    let remap_shndx = |shndx: u16, sec_map: &[u16]| -> u16 {
        if shndx == 0 || shndx >= SHN_LORESERVE {
            shndx
        } else {
            sec_map.get(shndx as usize).copied().unwrap_or(0)
        }
    };

    // Build merged symbol table:
    // 1. Null symbol [0]
    // 2. Local symbols from A, local symbols from B, plus internalized `__gpucc_host_iasm_*` stubs!
    // 3. Global/weak symbols unified by name across A and B.
    let mut local_syms: Vec<ParsedRelSym> = Vec::new();
    let mut global_syms: Vec<ParsedRelSym> = Vec::new();
    let mut global_by_name: HashMap<String, usize> = HashMap::new();

    // First collect defined `__gpucc_host_iasm_*` symbols in B so we can internalize them as STB_LOCAL!
    let mut internalized_iasm: HashMap<String, usize> = HashMap::new();
    for sym in obj_b.symbols.iter().skip(1) {
        if (sym.st_info >> 4) != 0
            && sym.st_shndx != 0
            && sym.name.starts_with("__gpucc_host_iasm_")
        {
            let local_slot = 1 + local_syms.len();
            local_syms.push(ParsedRelSym {
                name: sym.name.clone(),
                st_info: sym.st_info & 0x0f, // STB_LOCAL (0) | type
                st_other: sym.st_other,
                st_shndx: remap_shndx(sym.st_shndx, &map_sec_b),
                st_value: sym.st_value,
                st_size: sym.st_size,
            });
            internalized_iasm.insert(sym.name.clone(), local_slot);
        }
    }

    let mut temp_map_a: Vec<Result<usize, usize>> = vec![Ok(0); obj_a.symbols.len()];
    let mut temp_map_b: Vec<Result<usize, usize>> = vec![Ok(0); obj_b.symbols.len()];

    for (idx, sym) in obj_a.symbols.iter().enumerate().skip(1) {
        let bind = sym.st_info >> 4;
        if bind == 0 {
            let slot = 1 + local_syms.len();
            local_syms.push(ParsedRelSym {
                name: sym.name.clone(),
                st_info: sym.st_info,
                st_other: sym.st_other,
                st_shndx: remap_shndx(sym.st_shndx, &map_sec_a),
                st_value: sym.st_value,
                st_size: sym.st_size,
            });
            temp_map_a[idx] = Ok(slot);
        } else if let Some(&iasm_local) = internalized_iasm.get(&sym.name) {
            temp_map_a[idx] = Ok(iasm_local);
        } else {
            let mapped = ParsedRelSym {
                name: sym.name.clone(),
                st_info: sym.st_info,
                st_other: sym.st_other,
                st_shndx: remap_shndx(sym.st_shndx, &map_sec_a),
                st_value: sym.st_value,
                st_size: sym.st_size,
            };
            if let Some(&gslot) = global_by_name.get(&sym.name) {
                if global_syms[gslot].st_shndx == 0 && mapped.st_shndx != 0 {
                    global_syms[gslot] = mapped;
                }
                temp_map_a[idx] = Err(gslot);
            } else {
                let gslot = global_syms.len();
                global_by_name.insert(sym.name.clone(), gslot);
                global_syms.push(mapped);
                temp_map_a[idx] = Err(gslot);
            }
        }
    }

    for (idx, sym) in obj_b.symbols.iter().enumerate().skip(1) {
        let bind = sym.st_info >> 4;
        if bind == 0 {
            let slot = 1 + local_syms.len();
            local_syms.push(ParsedRelSym {
                name: sym.name.clone(),
                st_info: sym.st_info,
                st_other: sym.st_other,
                st_shndx: remap_shndx(sym.st_shndx, &map_sec_b),
                st_value: sym.st_value,
                st_size: sym.st_size,
            });
            temp_map_b[idx] = Ok(slot);
        } else if let Some(&iasm_local) = internalized_iasm.get(&sym.name) {
            temp_map_b[idx] = Ok(iasm_local);
        } else {
            let mapped = ParsedRelSym {
                name: sym.name.clone(),
                st_info: sym.st_info,
                st_other: sym.st_other,
                st_shndx: remap_shndx(sym.st_shndx, &map_sec_b),
                st_value: sym.st_value,
                st_size: sym.st_size,
            };
            if let Some(&gslot) = global_by_name.get(&sym.name) {
                if global_syms[gslot].st_shndx == 0 && mapped.st_shndx != 0 {
                    global_syms[gslot] = mapped;
                }
                temp_map_b[idx] = Err(gslot);
            } else {
                let gslot = global_syms.len();
                global_by_name.insert(sym.name.clone(), gslot);
                global_syms.push(mapped);
                temp_map_b[idx] = Err(gslot);
            }
        }
    }

    let first_global = (1 + local_syms.len()) as u32;
    let finalize_sym_idx = |entry: Result<usize, usize>| -> u32 {
        match entry {
            Ok(local_idx) => local_idx as u32,
            Err(gslot) => first_global + gslot as u32,
        }
    };
    let sym_map_a: Vec<u32> = temp_map_a.into_iter().map(finalize_sym_idx).collect();
    let sym_map_b: Vec<u32> = temp_map_b.into_iter().map(finalize_sym_idx).collect();

    let symtab_sec_ndx = out_secs.len() as u32;
    let strtab_sec_ndx = symtab_sec_ndx + 1;

    // Remap `SHT_RELA` and `SHT_GROUP` sections in `out_secs[1..]`.
    for (out_idx, sec) in out_secs.iter_mut().enumerate().skip(1) {
        let from_a = out_idx < base_content_count;
        let sec_map = if from_a { &map_sec_a } else { &map_sec_b };
        let sym_map = if from_a { &sym_map_a } else { &sym_map_b };

        if sec.sh_type == SHT_RELA {
            sec.sh_link = symtab_sec_ndx;
            sec.sh_info = sec_map
                .get(sec.sh_info as usize)
                .copied()
                .unwrap_or(0) as u32;
            let count = sec.data.len() / 24;
            for k in 0..count {
                let off = k * 24 + 8;
                let r_info = rd_u64(&sec.data, off)?;
                let old_sym = (r_info >> 32) as usize;
                let r_type = r_info & 0xffff_ffff;
                let new_sym = sym_map.get(old_sym).copied().unwrap_or(0) as u64;
                let new_info = (new_sym << 32) | r_type;
                sec.data[off..off + 8].copy_from_slice(&new_info.to_le_bytes());
            }
        } else if sec.sh_type == SHT_GROUP {
            sec.sh_link = symtab_sec_ndx;
            sec.sh_info = sym_map.get(sec.sh_info as usize).copied().unwrap_or(0);
            let words = sec.data.len() / 4;
            for w in 1..words {
                let off = w * 4;
                let old_sec = rd_u32(&sec.data, off)? as usize;
                let new_sec = sec_map.get(old_sec).copied().unwrap_or(0) as u32;
                sec.data[off..off + 4].copy_from_slice(&new_sec.to_le_bytes());
            }
        }
    }

    // Serialize `.symtab` and `.strtab`.
    let mut strtab_bytes = vec![0u8];
    let mut str_seen: HashMap<String, u32> = HashMap::new();
    let mut intern_str = |s: &str| -> u32 {
        if s.is_empty() {
            return 0;
        }
        if let Some(&o) = str_seen.get(s) {
            return o;
        }
        let o = strtab_bytes.len() as u32;
        strtab_bytes.extend_from_slice(s.as_bytes());
        strtab_bytes.push(0);
        str_seen.insert(s.to_string(), o);
        o
    };

    let total_syms = 1 + local_syms.len() + global_syms.len();
    let mut symtab_bytes = Vec::with_capacity(total_syms * 24);
    symtab_bytes.extend_from_slice(&[0u8; 24]); // STN_UNDEF
    for sym in local_syms.iter().chain(global_syms.iter()) {
        let name_off = intern_str(&sym.name);
        symtab_bytes.extend_from_slice(&name_off.to_le_bytes());
        symtab_bytes.push(sym.st_info);
        symtab_bytes.push(sym.st_other);
        symtab_bytes.extend_from_slice(&sym.st_shndx.to_le_bytes());
        symtab_bytes.extend_from_slice(&sym.st_value.to_le_bytes());
        symtab_bytes.extend_from_slice(&sym.st_size.to_le_bytes());
    }

    out_secs.push(ParsedRelSec {
        name: ".symtab".to_string(),
        sh_type: SHT_SYMTAB,
        sh_flags: 0,
        sh_link: strtab_sec_ndx,
        sh_info: first_global,
        sh_addralign: 8,
        sh_entsize: 24,
        data: symtab_bytes,
        nobits_size: 0,
    });
    out_secs.push(ParsedRelSec {
        name: ".strtab".to_string(),
        sh_type: SHT_STRTAB,
        sh_flags: 0,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 1,
        sh_entsize: 0,
        data: strtab_bytes,
        nobits_size: 0,
    });

    let mut shstr_bytes = vec![0u8];
    let mut shstr_seen: HashMap<String, u32> = HashMap::new();
    let mut intern_shstr = |s: &str| -> u32 {
        if s.is_empty() {
            return 0;
        }
        if let Some(&o) = shstr_seen.get(s) {
            return o;
        }
        let o = shstr_bytes.len() as u32;
        shstr_bytes.extend_from_slice(s.as_bytes());
        shstr_bytes.push(0);
        shstr_seen.insert(s.to_string(), o);
        o
    };

    let mut sh_name_offs: Vec<u32> = out_secs.iter().map(|s| intern_shstr(&s.name)).collect();
    sh_name_offs.push(intern_shstr(".shstrtab"));
    out_secs.push(ParsedRelSec {
        name: ".shstrtab".to_string(),
        sh_type: SHT_STRTAB,
        sh_flags: 0,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 1,
        sh_entsize: 0,
        data: shstr_bytes,
        nobits_size: 0,
    });

    if out_secs.len() >= SHN_LORESERVE as usize {
        return Err("merged ET_REL exceeds standard 16-bit ELF section limit".to_string());
    }

    let mut out = vec![0u8; 64];
    let mut sec_offsets = Vec::with_capacity(out_secs.len());
    for sec in &out_secs {
        let align = sec.sh_addralign.max(1) as usize;
        if sec.sh_type != 0 {
            let pad = (align - (out.len() % align)) % align;
            out.resize(out.len() + pad, 0);
        }
        sec_offsets.push(if sec.sh_type == 0 {
            0
        } else {
            out.len() as u64
        });
        if sec.sh_type != 0 && sec.sh_type != SHT_NOBITS {
            out.extend_from_slice(&sec.data);
        }
    }
    let pad = (8 - (out.len() % 8)) % 8;
    out.resize(out.len() + pad, 0);
    let shoff = out.len() as u64;

    for (idx, sec) in out_secs.iter().enumerate() {
        let sz = if sec.sh_type == SHT_NOBITS {
            sec.nobits_size
        } else {
            sec.data.len() as u64
        };
        out.extend_from_slice(&sh_name_offs[idx].to_le_bytes());
        out.extend_from_slice(&sec.sh_type.to_le_bytes());
        out.extend_from_slice(&sec.sh_flags.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&sec_offsets[idx].to_le_bytes());
        out.extend_from_slice(&sz.to_le_bytes());
        out.extend_from_slice(&sec.sh_link.to_le_bytes());
        out.extend_from_slice(&sec.sh_info.to_le_bytes());
        out.extend_from_slice(&sec.sh_addralign.to_le_bytes());
        out.extend_from_slice(&sec.sh_entsize.to_le_bytes());
    }

    let shnum = out_secs.len() as u16;
    let shstr_idx = shnum - 1;
    out[0..4].copy_from_slice(b"\x7fELF");
    out[4] = 2;
    out[5] = 1;
    out[6] = 1;
    out[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
    out[18..20].copy_from_slice(&obj_a.e_machine.to_le_bytes());
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[40..48].copy_from_slice(&shoff.to_le_bytes());
    out[48..52].copy_from_slice(&(obj_a.e_flags | obj_b.e_flags).to_le_bytes());
    out[52..54].copy_from_slice(&64u16.to_le_bytes());
    out[58..60].copy_from_slice(&64u16.to_le_bytes());
    out[60..62].copy_from_slice(&shnum.to_le_bytes());
    out[62..64].copy_from_slice(&shstr_idx.to_le_bytes());

    Ok(out)
}
