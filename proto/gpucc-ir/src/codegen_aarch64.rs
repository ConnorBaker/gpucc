//! ARM64 (`EM_AARCH64`, AAPCS64) Native Machine-Code & ELF64 `.o` Backend.
//!
//! Lowers `MirModule` host functions in parallel into per-function `.text.<name>` sections
//! using Pass 5 `(Gen, Kill)` liveness register allocation (`x9..x15` caller-saved,
//! `x19..x28` callee-saved, `s18..s31` caller FP, `d8..d15` 64-bit callee-saved FP,
//! `x0..x7`/`s0..s7` + native stack args for `> 8` parameters, `x16`/`x17` scratch),
//! with `-O2` peepholes:
//! - Compare-and-branch fusion (`Cmp + BrCond` -> `cmp/cmn/fcmp + b.<cond>`)
//! - Fallthrough branch elimination (`b next_bb` elided; inverted conditional fallthrough)
//! - Immediate ALU/shift/compare operand folding (`add/sub/cmp/cmn #imm12`, `lsl/lsr/asr #imm`)
//! - Single-instruction `movn` negative integer constant materialization
//! - Frameless leaf-function prologue/epilogue elision

use crate::algebra::{ComputeBackend, SequentialBackend};
use crate::c99_ext::BitIntrinsicKind;
use crate::elf_obj::{
    Elf64ObjectBuilder, FuncSection, RelocTarget, TextReloc, EM_AARCH64,
    R_AARCH64_ADD_ABS_LO12_NC, R_AARCH64_ADR_GOT_PAGE, R_AARCH64_ADR_PREL_PG_HI21,
    R_AARCH64_CALL26, R_AARCH64_LD64_GOT_LO12_NC,
};
use crate::eh_tables::{emit_unwind_sections, resolve_call_sites, FuncUnwind};
use crate::hir::{AapcsSmallRet, SmallStructRetDesc, SymLinkage};
use gpucc_ehframe::{Arch as EhArch, FrameUnwindPlan, PrologueOffsets};
use crate::layout_euler::align_up;
use crate::liveness::{linear_scan_alloc, LivenessResult, PhysLoc, RegAllocPlan};
use crate::mir::{MirCond, MirFunc, MirInst, MirModule, MirOp, MirType, TlsModel, NO_VREG};
use crate::simd::{
    unpack_shuffle32, unpack_simd_bin, unpack_simd_lane_idx, unpack_simd_ternary,
    unpack_simd_unary, SimdBinOp, SimdLaneKind, SimdTernaryOp, SimdUnaryOp,
};

const CALLER_GPRS: &[u8] = &[9, 10, 11, 12, 13, 14, 15];
const CALLEE_GPRS: &[u8] = &[19, 20, 21, 22, 23, 24, 25, 26, 27, 28];
const CALLER_FPRS: &[u8] = &[18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31];
const CALLEE_FPRS: &[u8] = &[8, 9, 10, 11, 12, 13, 14, 15];

/// AAPCS64 indirect result location register `x8` (XR): never allocated, never an argument.
const INDIRECT_RESULT_REG: u8 = 8;
const SCRATCH0: u8 = 16; // x16 / w16
const SCRATCH1: u8 = 17; // x17 / w17
const FSCRATCH0: u8 = 16; // s16 / v16
const FSCRATCH1: u8 = 17; // s17 / v17
const VSCRATCH2: u8 = 0; // v0 (never allocated to live vregs; free inside non-call SIMD ops)
const VSCRATCH3: u8 = 1; // v1 (never allocated to live vregs; free inside non-call SIMD ops)

/// Emit a valid `EM_AARCH64` ELF64 `.o` object file from a host `MirModule`.
pub fn emit_aarch64_elf(module: &MirModule) -> Result<Vec<u8>, String> {
    emit_aarch64_elf_with_options(module, false)
}

/// Emit `EM_AARCH64` ELF64 `.o`, optionally appending a freestanding `_start` wrapper.
pub fn emit_aarch64_elf_with_options(
    module: &MirModule,
    emit_freestanding_start: bool,
) -> Result<Vec<u8>, String> {
    emit_aarch64_elf_parallel(module, emit_freestanding_start, &SequentialBackend)
}

/// Parallel multi-function `EM_AARCH64` ELF64 `.o` emitter.
pub fn emit_aarch64_elf_parallel<B: ComputeBackend>(
    module: &MirModule,
    emit_freestanding_start: bool,
    backend: &B,
) -> Result<Vec<u8>, String> {
    emit_aarch64_elf_full(module, emit_freestanding_start, false, backend)
}

/// Full `EM_AARCH64` ELF64 `.o` emitter with `-fPIC` GOT relocation & `.data`/`.bss`/`.rodata` support.
pub fn emit_aarch64_elf_full<B: ComputeBackend>(
    module: &MirModule,
    emit_freestanding_start: bool,
    pic: bool,
    backend: &B,
) -> Result<Vec<u8>, String> {
    emit_aarch64_elf_with_asm(module, emit_freestanding_start, pic, None, backend)
}

/// Full `EM_AARCH64` ELF64 `.o` emitter fusing an optional [`gpucc_as::Module`] directly into the
/// single-pass ELF64 `ET_REL` serialization.
pub fn emit_aarch64_elf_with_asm<B: ComputeBackend>(
    module: &MirModule,
    emit_freestanding_start: bool,
    pic: bool,
    asm_module: Option<&gpucc_as::Module>,
    backend: &B,
) -> Result<Vec<u8>, String> {
    let mut scratch = None;
    let (module, asm_module) = crate::host_inline_asm::ensure_mir_inline_asms_lowered(
        None,
        module,
        asm_module,
        crate::TargetArch::AArch64,
        "aarch64_mir",
        &mut scratch,
    )?;

    let mut obj = Elf64ObjectBuilder::new(EM_AARCH64);
    obj.data_sections = module.data_sections;
    let tls_models = module.tls_models(pic);
    for ext in &module.externs {
        if !ext.name.starts_with("__gpucc_") {
            obj.externs.push(ext.name.clone());
        }
    }
    for g in &module.globals {
        obj.push_global(g.clone());
    }

    let mut local_syms: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for f in &module.funcs {
        if f.linkage == SymLinkage::Local {
            local_syms.insert(f.name.as_str());
        }
    }
    for g in &module.globals {
        if !g.section.is_extern() && g.linkage == SymLinkage::Local {
            local_syms.insert(g.name.as_str());
        }
    }
    for al in &module.symbol_aliases {
        if !al.is_symver && al.linkage == Some(SymLinkage::Local) {
            local_syms.insert(al.alias_name.as_str());
        }
    }
    if let Some(asm_mod) = asm_module {
        for s in &asm_mod.symbols {
            if s.section != gpucc_as::SymbolSection::Undefined
                && (s.binding == gpucc_as::Binding::Local
                    || s.name
                        .starts_with(crate::host_inline_asm::HOST_INLINE_ASM_STUB_PREFIX))
            {
                local_syms.insert(s.name.as_str());
            }
        }
        obj.add_asm_module(asm_mod.clone());
    }
    if !emit_freestanding_start {
        obj.init_array_funcs = module.init_array_funcs.clone();
        obj.ctors = module.ctors.clone();
        obj.dtors = module.dtors.clone();
    }
    obj.symbol_aliases = module.symbol_aliases.clone();
    obj.sym_visibilities = module.sym_visibilities.clone();
    obj.weak_externs.extend(module.weak_externs.iter().cloned());
    obj.embedded_fatbin = module.embedded_fatbin.clone();

    let mut rodata_str_ids = Vec::with_capacity(module.rodata_strings.len());
    for s in &module.rodata_strings {
        rodata_str_ids.push(obj.add_rodata_cstr(s));
    }

    let sections: Vec<(FuncSection, FuncUnwind)> = backend
        .parallel_compile_items(&module.funcs, |_, func| {
            emit_aarch64_function(func, &rodata_str_ids, pic, &local_syms, &tls_models)
        })
        .into_iter()
        .collect::<Result<Vec<_>, String>>()?;

    let mut unwinds: Vec<FuncUnwind> = Vec::with_capacity(sections.len());
    for (fsec, unwind) in sections {
        obj.push_func(fsec);
        unwinds.push(unwind);
    }
    if module.unwind_tables {
        if emit_freestanding_start {
            // No runtime is linked: a cleanup pad's resume call or RTTI vtable reference must not
            // keep a freestanding link from succeeding (nothing can unwind into it either).
            for weak_sym in [
                "_Unwind_Resume",
                "_ZTVN10__cxxabiv117__class_type_infoE",
                "_ZTVN10__cxxabiv120__si_class_type_infoE",
                "_ZTVN10__cxxabiv121__vmi_class_type_infoE",
                "_ZTVN10__cxxabiv116__enum_type_infoE",
                "_ZTVN10__cxxabiv119__pointer_type_infoE",
                "_ZTVN10__cxxabiv120__function_type_infoE",
                "_ZTVN10__cxxabiv129__pointer_to_member_type_infoE",
            ] {
                obj.weak_externs.insert(weak_sym.to_string());
            }
        }
        emit_unwind_sections(EhArch::Aarch64, &unwinds, &mut obj)?;
    }

    if emit_freestanding_start
        && module.funcs.iter().any(|f| f.name == "main")
        && !module.funcs.iter().any(|f| f.name == "_start")
    {
        let mut code = Vec::with_capacity(12);
        let mut relocs = Vec::with_capacity(1);
        push_u32(&mut code, 0x9400_0000); // bl main
        relocs.push(TextReloc {
            offset: 0,
            r_type: R_AARCH64_CALL26,
            target: RelocTarget::Symbol("main".to_string()),
            addend: 0,
        });
        push_u32(&mut code, enc_movz(true, 8, 93, 0)); // movz x8, #93 (SYS_exit)
        push_u32(&mut code, 0xD400_0001); // svc #0
        obj.push_func(FuncSection {
            name: "_start".to_string(),
            linkage: SymLinkage::Global,
            code,
            relocs,
        });
    }

    Ok(obj.emit_bytes())
}

struct BranchFixup {
    code_byte_off: usize,
    target_bb: usize,
    kind: BranchKind,
}

enum BranchKind {
    UncondB,
    BCond(u8),
    Cbnz32(u8),
    Cbz32(u8),
}

#[derive(Clone, Copy)]
enum AArch64ParamLoc {
    Gpr(u8),
    Fpr(u8),
    Stack(u32),
    StructGprs { first_reg: u8, num_regs: u8 },
    StructHfaF32 { first_reg: u8, count: u8 },
    StructHfaF64 { first_reg: u8, count: u8 },
    StructIndirectGpr(u8),
    StructIndirectStack(u32),
}

struct FramePlan {
    reg_plan: RegAllocPlan,
    callee_fprs_saved: Vec<u8>,
    fp_lr_off: u32,
    callee_gpr_off: u32,
    callee_fpr_off: u32,
    spill_base_off: u32,
    slot_offsets: Vec<u32>,
    va_vr_save_off: u32,
    va_gr_save_off: u32,
    named_ngrn: u32,
    named_nsrn: u32,
    named_nsaa_slots: u32,
    is_variadic_fn: bool,
    total_frame_size: u32,
    is_frameless_leaf: bool,
}

struct ImmFoldingInfo {
    const_vals: Vec<Option<i64>>,
    skip_const_def: Vec<bool>,
}

fn analyze_aarch64_immediates(func: &MirFunc, liveness: &LivenessResult) -> ImmFoldingInfo {
    let nv = func.vreg_types.len();
    let mut def_counts = vec![0u32; nv];
    let mut use_counts = vec![0u32; nv];
    let mut const_vals = vec![None; nv];

    for inst in &func.insts {
        if inst.dst != NO_VREG {
            def_counts[inst.dst as usize] += 1;
            if inst.op == MirOp::ConstInt {
                const_vals[inst.dst as usize] = Some(inst.const_int_val());
            }
        }
        let (u_arr, u_len) = inst.inline_uses();
        for &u in &u_arr[..u_len] {
            use_counts[u as usize] += 1;
        }
    }
    for v in 0..nv {
        if def_counts[v] != 1 {
            const_vals[v] = None;
        }
    }

    // Determine which single-def `ConstInt` vregs have EVERY use folded into an immediate field!
    let mut non_foldable_uses = vec![0u32; nv];
    for inst in &func.insts {
        let (u_arr, u_len) = inst.inline_uses();
        for &u in &u_arr[..u_len] {
            let Some(imm) = const_vals[u as usize] else {
                continue;
            };
            let folded_here = can_fold_rhs_imm(func, inst, u, imm);
            if !folded_here {
                non_foldable_uses[u as usize] += 1;
            }
        }
    }

    let mut skip_const_def = vec![false; nv];
    for v in 0..nv {
        if const_vals[v].is_some() && use_counts[v] > 0 && non_foldable_uses[v] == 0 {
            skip_const_def[v] = true;
        }
    }

    // Also identify `Cmp` destination vregs that are fused into an immediately adjacent `BrCond`
    // and have zero other uses (`use_counts[cmp_dst] == 1` and dead after `BrCond`).
    let _ = liveness;

    ImmFoldingInfo {
        const_vals,
        skip_const_def,
    }
}

fn can_fold_rhs_imm(func: &MirFunc, inst: &MirInst, vreg: u32, imm: i64) -> bool {
    if inst.src1 != vreg || inst.src0 == vreg {
        return false;
    }
    match inst.op {
        MirOp::Add | MirOp::Sub if !inst.ty.is_fp_or_simd() => (-4095..=4095).contains(&imm),
        MirOp::PtrAdd => (-4095..=4095).contains(&imm),
        MirOp::Shl | MirOp::LShr | MirOp::AShr => {
            let width = if inst.ty.is_64bit() { 64 } else { 32 };
            (0..width).contains(&imm)
        }
        MirOp::Cmp => {
            let lhs_ty = func.vreg_types[inst.src0 as usize];
            if lhs_ty.is_float() {
                return false;
            }
            let cond = MirCond::from_u16(inst.aux);
            let is_unsigned = matches!(
                cond,
                MirCond::ULt | MirCond::ULe | MirCond::UGt | MirCond::UGe
            );
            (0..=4095).contains(&imm) || (!is_unsigned && (-4095..0).contains(&imm))
        }
        _ => false,
    }
}

fn can_fuse_cmp_brcond(
    func: &MirFunc,
    liveness: &LivenessResult,
    idx: usize,
    bb_end: usize,
) -> bool {
    if idx + 1 >= bb_end {
        return false;
    }
    let cmp = func.insts[idx];
    let br = func.insts[idx + 1];
    cmp.op == MirOp::Cmp
        && br.op == MirOp::BrCond
        && cmp.dst != NO_VREG
        && br.src0 == cmp.dst
        && !liveness.inst_live_out[idx + 1].contains(cmp.dst as usize)
}

fn count_max_outgoing_stack_args(func: &MirFunc) -> u32 {
    let mut max_stack = 0u32;
    let mut cur_ngrn = 0u32;
    let mut cur_nsrn = 0u32;
    let mut cur_stack = 0u32;
    for inst in &func.insts {
        match inst.op {
            MirOp::CallArg => {
                if inst.aux == 0 {
                    cur_ngrn = 0;
                    cur_nsrn = 0;
                    cur_stack = 0;
                }
                if inst.src1 == 1 {
                    // Indirect-result pointer: staged in `x8`, consumes no argument slot.
                    continue;
                }
                if inst.ty.is_fp_or_simd() {
                    if cur_nsrn < 8 {
                        cur_nsrn += 1;
                    } else if inst.ty == MirType::V128 {
                        if cur_stack % 2 != 0 {
                            cur_stack += 1;
                        }
                        cur_stack += 2;
                    } else {
                        cur_stack += 1;
                    }
                } else if cur_ngrn < 8 {
                    cur_ngrn += 1;
                } else {
                    cur_stack += 1;
                }
                max_stack = max_stack.max(cur_stack);
            }
            MirOp::CallArgStruct => {
                if inst.aux == 0 {
                    cur_ngrn = 0;
                    cur_nsrn = 0;
                    cur_stack = 0;
                }
                let (sz, _, abi) = inst.call_arg_struct_abi();
                match classify_aapcs64_struct_arg(sz, abi.aapcs, cur_ngrn as u8, cur_nsrn as u8) {
                    AArch64StructArg::Gprs(n) => cur_ngrn += u32::from(n),
                    AArch64StructArg::HfaF32(c) | AArch64StructArg::HfaF64(c) => {
                        cur_nsrn += u32::from(c);
                    }
                    AArch64StructArg::StackWordsGpr(n) => {
                        cur_ngrn = 8;
                        cur_stack += n;
                    }
                    AArch64StructArg::StackWordsFpr(n) => {
                        cur_nsrn = 8;
                        cur_stack += n;
                    }
                    AArch64StructArg::IndirectGpr => cur_ngrn += 1,
                    AArch64StructArg::IndirectStack => cur_stack += 1,
                }
                max_stack = max_stack.max(cur_stack);
            }
            MirOp::Call | MirOp::CallIndirect => {
                max_stack = max_stack.max(cur_stack);
                cur_ngrn = 0;
                cur_nsrn = 0;
                cur_stack = 0;
            }
            _ => {}
        }
    }
    max_stack
}

/// AAPCS64 §6.4.2 placement of one by-value composite (HFA in `v0..v7` or integer composite in
/// `x0..x7` / indirect pointer) given the next free GPR `ngrn` and FP/SIMD register `nsrn`.
/// Shared by the incoming (`ParamStructCopy`) and outgoing (`CallArgStruct`) sides so caller,
/// callee, and external C code (`gcc -O2`) agree in every direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AArch64StructArg {
    /// `<= 16`B non-HFA with enough GPRs left: `n` consecutive registers `x[ngrn..ngrn + n]`.
    Gprs(u8),
    /// HFA of `1..=4` `float`s with enough FP/SIMD registers left: `s[nsrn..nsrn + count]`.
    HfaF32(u8),
    /// HFA of `1..=2` `double`s with enough FP/SIMD registers left: `d[nsrn..nsrn + count]`.
    HfaF64(u8),
    /// `<= 16`B non-HFA without enough GPRs left: `n` stack words, and `NGRN` becomes 8.
    StackWordsGpr(u32),
    /// HFA without enough FP/SIMD registers left: `n` stack words, and `NSRN` becomes 8.
    StackWordsFpr(u32),
    /// `> 16` bytes: pointer to a caller-owned copy in `x[ngrn]`.
    IndirectGpr,
    /// `> 16` bytes with no GPR left: pointer to a caller-owned copy in one stack word.
    IndirectStack,
}

fn classify_aapcs64_struct_arg(
    byte_size: u32,
    aapcs: AapcsSmallRet,
    ngrn: u8,
    nsrn: u8,
) -> AArch64StructArg {
    if byte_size <= 16 {
        match aapcs {
            AapcsSmallRet::HfaF32(count) => {
                if nsrn + count <= 8 {
                    AArch64StructArg::HfaF32(count)
                } else {
                    AArch64StructArg::StackWordsFpr(byte_size.div_ceil(8).max(1))
                }
            }
            AapcsSmallRet::HfaF64(count) => {
                if nsrn + count <= 8 {
                    AArch64StructArg::HfaF64(count)
                } else {
                    AArch64StructArg::StackWordsFpr(byte_size.div_ceil(8).max(1))
                }
            }
            AapcsSmallRet::Gprs(_) => {
                let regs_needed = byte_size.div_ceil(8).max(1) as u8;
                if ngrn + regs_needed <= 8 {
                    AArch64StructArg::Gprs(regs_needed)
                } else {
                    AArch64StructArg::StackWordsGpr(u32::from(regs_needed))
                }
            }
        }
    } else if ngrn < 8 {
        AArch64StructArg::IndirectGpr
    } else {
        AArch64StructArg::IndirectStack
    }
}

fn emit_aarch64_small_struct_call_capture(
    code: &mut Vec<u8>,
    frame: &FramePlan,
    inst: MirInst,
) {
    let desc = SmallStructRetDesc::decode_u16(inst.src1 as u16);
    let slot = (inst.src1 >> 16) as usize;
    let off = frame.slot_offsets[slot];
    match desc.aapcs {
        AapcsSmallRet::Gprs(num_regs) => {
            for w in 0..num_regs {
                emit_sp_str_u64(code, w, off + u32::from(w) * 8, SCRATCH1);
            }
        }
        AapcsSmallRet::HfaF32(count) => {
            for k in 0..count {
                emit_sp_str_f32(code, k, off + u32::from(k) * 4, SCRATCH1);
            }
        }
        AapcsSmallRet::HfaF64(count) => {
            for k in 0..count {
                emit_sp_str_f64(code, k, off + u32::from(k) * 8, SCRATCH1);
            }
        }
    }
    if inst.dst != NO_VREG {
        let rd = dst_gpr(frame, inst.dst, SCRATCH0);
        emit_add_sp_offset(code, rd, off);
        store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
    }
}

/// TLSDESC has a special calling convention: the resolver preserves the
/// allocated registers. x0 (result), x1 (resolver) and x17 are not allocated.
fn emit_tls_addr(
    code: &mut Vec<u8>,
    relocs: &mut Vec<TextReloc>,
    sym: &str,
    model: TlsModel,
    rd: u8,
) {
    use object::elf::*;
    let mut emit = |code: &mut Vec<u8>, insn, r_type| {
        relocs.push(TextReloc {
            offset: code.len() as u64,
            r_type,
            target: RelocTarget::Symbol(sym.to_owned()),
            addend: 0,
        });
        push_u32(code, insn);
    };
    let mrs_tp = 0xD53B_D040 | u32::from(rd); // mrs xD, tpidr_el0
    let offset_reg = match model {
        TlsModel::LocalExec => {
            push_u32(code, mrs_tp);
            let add = enc_add_imm(true, rd, rd, 0);
            emit(code, add | (1 << 22), R_AARCH64_TLSLE_ADD_TPREL_HI12);
            emit(code, add, R_AARCH64_TLSLE_ADD_TPREL_LO12_NC);
            return;
        }
        TlsModel::InitialExec => {
            let off = SCRATCH1;
            emit(code, 0x9000_0000 | u32::from(off), R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21);
            emit(code, enc_ldr_u64(off, off, 0), R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC);
            off
        }
        TlsModel::Descriptor => {
            // Keep the canonical adrp/ldr/add/blr quartet contiguous for relaxation.
            emit(code, 0x9000_0000, R_AARCH64_TLSDESC_ADR_PAGE21);
            emit(code, enc_ldr_u64(1, 0, 0), R_AARCH64_TLSDESC_LD64_LO12);
            emit(code, enc_add_imm(true, 0, 0, 0), R_AARCH64_TLSDESC_ADD_LO12);
            emit(code, 0xD63F_0020, R_AARCH64_TLSDESC_CALL); // blr x1
            0
        }
    };
    push_u32(code, mrs_tp);
    // add xD, xD, xOffset
    push_u32(
        code,
        0x8B00_0000 | (u32::from(offset_reg) << 16) | (u32::from(rd) << 5) | u32::from(rd),
    );
}

fn emit_aarch64_function(
    func: &MirFunc,
    rodata_str_ids: &[u32],
    pic: bool,
    local_syms: &std::collections::HashSet<&str>,
    tls_models: &rustc_hash::FxHashMap<&str, TlsModel>,
) -> Result<(FuncSection, FuncUnwind), String> {
    let raw_liveness = func
        .liveness
        .as_ref()
        .ok_or_else(|| format!("missing Pass 5 liveness on `{}`", func.name))?;

    let imm_info = analyze_aarch64_immediates(func, raw_liveness);

    // Clone liveness intervals removing registers whose definitions are 100% folded into immediates
    // or fused `Cmp + BrCond` flag-only results so they consume zero physical registers!
    let mut pruned_liveness = raw_liveness.clone();
    let mut vreg_use_counts = vec![0u32; func.vreg_types.len()];
    for inst in &func.insts {
        let (u_arr, u_len) = inst.inline_uses();
        for &u in &u_arr[..u_len] {
            vreg_use_counts[u as usize] += 1;
        }
    }
    for (v, &skip) in imm_info.skip_const_def.iter().enumerate() {
        if skip {
            pruned_liveness.intervals[v] = None;
        }
    }
    for bb in &func.blocks {
        let s = bb.start_inst as usize;
        let e = s + bb.inst_len as usize;
        let mut idx = s;
        while idx < e {
            if can_fuse_cmp_brcond(func, raw_liveness, idx, e) {
                let cmp_dst = func.insts[idx].dst as usize;
                if vreg_use_counts[cmp_dst] == 1 {
                    pruned_liveness.intervals[cmp_dst] = None;
                }
                idx += 2;
            } else {
                idx += 1;
            }
        }
    }

    let reg_plan = linear_scan_alloc(
        &pruned_liveness,
        CALLER_GPRS,
        CALLEE_GPRS,
        CALLER_FPRS,
        CALLEE_FPRS,
    );

    let mut callee_fprs_saved: Vec<u8> = reg_plan
        .locs
        .iter()
        .filter_map(|loc| match *loc {
            PhysLoc::FloatReg(r) if CALLEE_FPRS.contains(&r) => Some(r),
            _ => None,
        })
        .collect();
    callee_fprs_saved.sort_unstable();
    callee_fprs_saved.dedup();

    // Precompute AAPCS64 incoming parameter locations.
    let mut param_locs: Vec<AArch64ParamLoc> = Vec::with_capacity(func.param_tys.len());
    let mut ngrn = 0u8;
    let mut nsrn = 0u8;
    let mut nsaa_slots = 0u32;

    for (i, &pty) in func.param_tys.iter().enumerate() {
        if func.has_sret && i == 0 {
            // AAPCS64 §6.9: the indirect-result buffer address arrives in `x8` (XR) and does
            // not consume `x0`; the explicit parameters still start at NGRN = 0.
            param_locs.push(AArch64ParamLoc::Gpr(INDIRECT_RESULT_REG));
            continue;
        }
        if let Some((sz, _al)) = func.param_struct_layouts.get(i).and_then(|x| *x) {
            let abi = pty.decode_struct_param_abi(sz);
            match classify_aapcs64_struct_arg(sz, abi.aapcs, ngrn, nsrn) {
                AArch64StructArg::Gprs(num_regs) => {
                    param_locs.push(AArch64ParamLoc::StructGprs {
                        first_reg: ngrn,
                        num_regs,
                    });
                    ngrn += num_regs;
                }
                AArch64StructArg::HfaF32(count) => {
                    param_locs.push(AArch64ParamLoc::StructHfaF32 {
                        first_reg: nsrn,
                        count,
                    });
                    nsrn += count;
                }
                AArch64StructArg::HfaF64(count) => {
                    param_locs.push(AArch64ParamLoc::StructHfaF64 {
                        first_reg: nsrn,
                        count,
                    });
                    nsrn += count;
                }
                AArch64StructArg::StackWordsGpr(words) => {
                    ngrn = 8;
                    param_locs.push(AArch64ParamLoc::Stack(nsaa_slots));
                    nsaa_slots += words;
                }
                AArch64StructArg::StackWordsFpr(words) => {
                    nsrn = 8;
                    param_locs.push(AArch64ParamLoc::Stack(nsaa_slots));
                    nsaa_slots += words;
                }
                AArch64StructArg::IndirectGpr => {
                    param_locs.push(AArch64ParamLoc::StructIndirectGpr(ngrn));
                    ngrn += 1;
                }
                AArch64StructArg::IndirectStack => {
                    param_locs.push(AArch64ParamLoc::StructIndirectStack(nsaa_slots));
                    nsaa_slots += 1;
                }
            }
        } else if pty.is_fp_or_simd() {
            if nsrn < 8 {
                param_locs.push(AArch64ParamLoc::Fpr(nsrn));
                nsrn += 1;
            } else if pty == MirType::V128 {
                if nsaa_slots % 2 != 0 {
                    nsaa_slots += 1;
                }
                param_locs.push(AArch64ParamLoc::Stack(nsaa_slots));
                nsaa_slots += 2;
            } else {
                param_locs.push(AArch64ParamLoc::Stack(nsaa_slots));
                nsaa_slots += 1;
            }
        } else if ngrn < 8 {
            param_locs.push(AArch64ParamLoc::Gpr(ngrn));
            ngrn += 1;
        } else {
            param_locs.push(AArch64ParamLoc::Stack(nsaa_slots));
            nsaa_slots += 1;
        }
    }

    let is_variadic_fn = func.call_symbols.iter().any(|s| s == "__gpucc_va_start");
    let needs_frame_record = is_variadic_fn
        || func.insts.iter().any(|i| {
            matches!(i.op, MirOp::Call | MirOp::CallIndirect)
                || (i.op == MirOp::StackAddr && i.aux != 0)
                // TLSDESC uses BLR. Even an otherwise frameless function must save x30.
                || (pic && i.op == MirOp::SymbolAddr
                    && tls_models.contains_key(func.call_symbols[i.src0 as usize].as_str()))
        });
    let is_frameless_leaf = !needs_frame_record
        && nsaa_slots == 0
        && func.stack_slots.is_empty()
        && reg_plan.spill_slots == 0
        && reg_plan.used_callee_saved.is_empty()
        && callee_fprs_saved.is_empty();

    let max_out_stack = count_max_outgoing_stack_args(func);
    let out_args_bytes = align_up(max_out_stack * 8, 16);

    let fp_lr_off = out_args_bytes;
    let callee_gpr_off = fp_lr_off + 16;
    let mut cursor = callee_gpr_off + (reg_plan.used_callee_saved.len() as u32) * 8;
    cursor = align_up(cursor, 8);
    let callee_fpr_off = cursor;
    cursor += (callee_fprs_saved.len() as u32) * 8;
    let has_v128_spills = func
        .vreg_types
        .iter()
        .enumerate()
        .any(|(vi, &vt)| vt == MirType::V128 && matches!(reg_plan.locs[vi], PhysLoc::Spill(_)));
    cursor = align_up(cursor, if has_v128_spills { 16 } else { 8 });
    let spill_base_off = cursor;
    cursor += reg_plan.spill_slots * 8;

    let mut slot_offsets = Vec::with_capacity(func.stack_slots.len());
    for slot in &func.stack_slots {
        cursor = align_up(cursor, slot.align.max(4));
        slot_offsets.push(cursor);
        cursor += slot.size.max(4);
    }

    let (va_vr_save_off, va_gr_save_off) = if is_variadic_fn {
        cursor = align_up(cursor, 16);
        let vr_off = cursor;
        cursor += 128; // q0..q7 (8 * 16B)
        let gr_off = cursor;
        cursor += 64; // x0..x7 (8 * 8B)
        (vr_off, gr_off)
    } else {
        (0, 0)
    };

    let total_frame_size = if is_frameless_leaf {
        0
    } else {
        align_up(cursor.max(16), 16)
    };

    let frame = FramePlan {
        reg_plan,
        callee_fprs_saved,
        fp_lr_off,
        callee_gpr_off,
        callee_fpr_off,
        spill_base_off,
        slot_offsets,
        va_vr_save_off,
        va_gr_save_off,
        named_ngrn: u32::from(ngrn.min(8)),
        named_nsrn: u32::from(nsrn.min(8)),
        named_nsaa_slots: nsaa_slots,
        is_variadic_fn,
        total_frame_size,
        is_frameless_leaf,
    };

    let mut code: Vec<u8> = Vec::with_capacity(func.insts.len() * 4 + 32);
    let mut relocs: Vec<TextReloc> = Vec::new();
    let mut bb_byte_offsets = vec![0usize; func.blocks.len()];
    let mut fixups: Vec<BranchFixup> = Vec::new();

    // --- Emit Prologue (elided completely for frameless leaf functions!) ---
    let mut frame_alloc_off = 0u32;
    let mut fp_save_off = 0u32;
    let mut fp_setup_off = 0u32;
    if !frame.is_frameless_leaf {
        emit_adjust_sp(&mut code, true, frame.total_frame_size);
        frame_alloc_off = code.len() as u32;
        if frame.fp_lr_off <= 504 {
            push_u32(&mut code, enc_stp_u64(29, 30, 31, frame.fp_lr_off));
        } else {
            emit_sp_str_u64(&mut code, 29, frame.fp_lr_off, SCRATCH0);
            emit_sp_str_u64(&mut code, 30, frame.fp_lr_off + 8, SCRATCH0);
        }
        fp_save_off = code.len() as u32;
        emit_add_sp_offset(&mut code, 29, frame.fp_lr_off);
        fp_setup_off = code.len() as u32;

        for (idx, &reg) in frame.reg_plan.used_callee_saved.iter().enumerate() {
            let off = frame.callee_gpr_off + (idx as u32) * 8;
            emit_sp_str_u64(&mut code, reg, off, SCRATCH0);
        }
        for (idx, &freg) in frame.callee_fprs_saved.iter().enumerate() {
            let off = frame.callee_fpr_off + (idx as u32) * 8;
            emit_sp_str_f64(&mut code, freg, off, SCRATCH0);
        }
        if frame.is_variadic_fn {
            for r in (frame.named_ngrn as u8)..8 {
                emit_sp_str_u64(
                    &mut code,
                    r,
                    frame.va_gr_save_off + u32::from(r) * 8,
                    SCRATCH0,
                );
            }
            for fr in (frame.named_nsrn as u8)..8 {
                emit_sp_str_q(
                    &mut code,
                    fr,
                    frame.va_vr_save_off + u32::from(fr) * 16,
                    SCRATCH0,
                );
            }
        }
    }

    let prologue_end = code.len() as u32;
    let mut eh_calls: Vec<(u32, u32, usize)> = Vec::new();

    let mut call_ngrn = 0u8;
    let mut call_nsrn = 0u8;
    let mut call_stack_idx = 0u32;

    for (bb_idx, bb) in func.blocks.iter().enumerate() {
        bb_byte_offsets[bb_idx] = code.len();
        let s = bb.start_inst as usize;
        let e = s + bb.inst_len as usize;
        let next_fallthrough_bb = bb_idx + 1;

        let mut idx = s;
        while idx < e {
            // Peephole: Fuse `Cmp + BrCond` directly into `cmp/cmn/fcmp + b.<cond>`!
            if can_fuse_cmp_brcond(func, raw_liveness, idx, e) {
                let cmp_inst = func.insts[idx];
                let br_inst = func.insts[idx + 1];
                let arm_cc = emit_aarch64_cmp_flags(func, cmp_inst, &frame, &imm_info, &mut code);
                let true_bb = br_inst.src1 as usize;
                let false_bb = br_inst.aux as usize;

                if true_bb == next_fallthrough_bb {
                    // Invert condition and jump to `false_bb`, falling straight through to `true_bb`!
                    let rel_off = code.len();
                    push_u32(&mut code, 0x5400_0000 | ((arm_cc ^ 1) as u32));
                    fixups.push(BranchFixup {
                        code_byte_off: rel_off,
                        target_bb: false_bb,
                        kind: BranchKind::BCond(arm_cc ^ 1),
                    });
                } else if false_bb == next_fallthrough_bb {
                    // Jump on `arm_cc` to `true_bb`, falling straight through to `false_bb`!
                    let rel_off = code.len();
                    push_u32(&mut code, 0x5400_0000 | (arm_cc as u32));
                    fixups.push(BranchFixup {
                        code_byte_off: rel_off,
                        target_bb: true_bb,
                        kind: BranchKind::BCond(arm_cc),
                    });
                } else {
                    let c_off = code.len();
                    push_u32(&mut code, 0x5400_0000 | (arm_cc as u32));
                    fixups.push(BranchFixup {
                        code_byte_off: c_off,
                        target_bb: true_bb,
                        kind: BranchKind::BCond(arm_cc),
                    });
                    let b_off = code.len();
                    push_u32(&mut code, 0x1400_0000);
                    fixups.push(BranchFixup {
                        code_byte_off: b_off,
                        target_bb: false_bb,
                        kind: BranchKind::UncondB,
                    });
                }
                idx += 2;
                continue;
            }

            let inst = func.insts[idx];
            if inst.op == MirOp::EhPad {
                // Landing pad entry: the unwinder passes the exception object in `x0` and the
                // selector in `x1`.
                push_u32(&mut code, enc_str_u64(0, 31, frame.slot_offsets[inst.src0 as usize]));
                push_u32(&mut code, enc_str_u64(1, 31, frame.slot_offsets[inst.src1 as usize]));
                idx += 1;
                continue;
            }
            let inst_start = code.len();
            emit_aarch64_inst(
                func,
                inst,
                next_fallthrough_bb,
                &frame,
                &imm_info,
                &param_locs,
                rodata_str_ids,
                pic,
                local_syms,
                tls_models,
                &mut call_ngrn,
                &mut call_nsrn,
                &mut call_stack_idx,
                &mut fixups,
                &mut code,
                &mut relocs,
            )?;
            if matches!(inst.op, MirOp::Call | MirOp::CallIndirect) {
                eh_calls.push((inst_start as u32, (code.len() - inst_start) as u32, bb_idx));
            }
            idx += 1;
        }
    }

    // Patch intra-function branch offsets.
    for fx in fixups {
        let target_off = bb_byte_offsets[fx.target_bb] as isize;
        let cur_off = fx.code_byte_off as isize;
        let delta_words = ((target_off - cur_off) / 4) as i32;
        let word = match fx.kind {
            BranchKind::UncondB => 0x1400_0000 | ((delta_words as u32) & 0x03FF_FFFF),
            BranchKind::BCond(cc) => {
                0x5400_0000 | (((delta_words as u32) & 0x7_FFFF) << 5) | ((cc & 0xF) as u32)
            }
            BranchKind::Cbnz32(rt) => {
                0x3500_0000 | (((delta_words as u32) & 0x7_FFFF) << 5) | (rt as u32)
            }
            BranchKind::Cbz32(rt) => {
                0x3400_0000 | (((delta_words as u32) & 0x7_FFFF) << 5) | (rt as u32)
            }
        };
        code[fx.code_byte_off..fx.code_byte_off + 4].copy_from_slice(&word.to_le_bytes());
    }

    // Unwind description: `sub sp, sp, #frame; stp x29, x30, [sp, #fp_lr]; add x29, sp, #fp_lr`,
    // then one `str` per callee-saved register. SP does not move after the prologue.
    let mut plan = FrameUnwindPlan::new(EhArch::Aarch64, func.name.clone(), code.len() as u32);
    if !frame.is_frameless_leaf {
        let total = frame.total_frame_size as i32;
        plan.frame_size = frame.total_frame_size;
        plan.fp_lr_offset = Some(frame.fp_lr_off as i32 - total);
        plan.saved_gprs = frame
            .reg_plan
            .used_callee_saved
            .iter()
            .enumerate()
            .map(|(i, &reg)| (u16::from(reg), (frame.callee_gpr_off + 8 * i as u32) as i32 - total))
            .collect();
        // `d8..d15` are DWARF registers 72..79.
        plan.saved_fprs = frame
            .callee_fprs_saved
            .iter()
            .enumerate()
            .map(|(i, &reg)| (64 + u16::from(reg), (frame.callee_fpr_off + 8 * i as u32) as i32 - total))
            .collect();
        plan.prologue = PrologueOffsets {
            frame_alloc: frame_alloc_off,
            fp_save: fp_save_off,
            fp_setup: fp_setup_off,
            callee_saves: prologue_end,
        };
    }
    let (call_sites, types) = resolve_call_sites(func, &eh_calls, &bb_byte_offsets);

    Ok((
        FuncSection {
            name: func.name.clone(),
            linkage: func.linkage,
            code,
            relocs,
        },
        FuncUnwind {
            plan,
            call_sites,
            types,
        },
    ))
}

fn emit_aarch64_cmp_flags(
    func: &MirFunc,
    inst: MirInst,
    frame: &FramePlan,
    imm_info: &ImmFoldingInfo,
    code: &mut Vec<u8>,
) -> u8 {
    let cond = MirCond::from_u16(inst.aux);
    let lhs_ty = func.vreg_types[inst.src0 as usize];
    if lhs_ty.is_float() {
        let fa = load_src_fpr(code, frame, func, inst.src0, FSCRATCH0);
        let fb = load_src_fpr(code, frame, func, inst.src1, FSCRATCH1);
        let ftype = if lhs_ty == MirType::F64 {
            0x0040_0000
        } else {
            0
        };
        push_u32(
            code,
            0x1E20_2000 | ftype | ((fb as u32) << 16) | ((fa as u32) << 5),
        );
        match cond {
            MirCond::Eq => 0x0,
            MirCond::Ne => 0x1,
            MirCond::SLt | MirCond::ULt => 0x4,
            MirCond::SLe | MirCond::ULe => 0x9,
            MirCond::SGt | MirCond::UGt => 0xC,
            MirCond::SGe | MirCond::UGe => 0xA,
        }
    } else {
        let ra = load_src_gpr(code, frame, inst.src0, SCRATCH0);
        let is64_cmp = lhs_ty.is_64bit();
        let sf = if is64_cmp { 1u32 << 31 } else { 0 };
        let is_unsigned = matches!(
            cond,
            MirCond::ULt | MirCond::ULe | MirCond::UGt | MirCond::UGe
        );

        let emitted_imm = if inst.src0 != inst.src1 {
            if let Some(imm) = imm_info.const_vals[inst.src1 as usize] {
                if (0..=4095).contains(&imm) {
                    // cmp Ra, #imm12 (`subs Rzr, Ra, #imm12`)
                    push_u32(
                        code,
                        sf | 0x7100_001F | (((imm as u32) & 0xFFF) << 10) | ((ra as u32) << 5),
                    );
                    true
                } else if !is_unsigned && (-4095..0).contains(&imm) {
                    // cmn Ra, #(-imm12) (`adds Rzr, Ra, #(-imm12)`)
                    let pos = (-imm) as u32;
                    push_u32(
                        code,
                        sf | 0x3100_001F | ((pos & 0xFFF) << 10) | ((ra as u32) << 5),
                    );
                    true
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        };

        if !emitted_imm {
            let rb = load_src_gpr(code, frame, inst.src1, SCRATCH1);
            push_u32(
                code,
                sf | 0x6B00_001F | ((rb as u32) << 16) | ((ra as u32) << 5),
            );
        }

        match cond {
            MirCond::Eq => 0x0,
            MirCond::Ne => 0x1,
            MirCond::SLt => 0xB,
            MirCond::SLe => 0xD,
            MirCond::SGt => 0xC,
            MirCond::SGe => 0xA,
            MirCond::ULt => 0x3,
            MirCond::ULe => 0x9,
            MirCond::UGt => 0x8,
            MirCond::UGe => 0x2,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_aarch64_inst(
    func: &MirFunc,
    inst: MirInst,
    next_fallthrough_bb: usize,
    frame: &FramePlan,
    imm_info: &ImmFoldingInfo,
    param_locs: &[AArch64ParamLoc],
    rodata_str_ids: &[u32],
    pic: bool,
    local_syms: &std::collections::HashSet<&str>,
    tls_models: &rustc_hash::FxHashMap<&str, TlsModel>,
    call_ngrn: &mut u8,
    call_nsrn: &mut u8,
    call_stack_idx: &mut u32,
    fixups: &mut Vec<BranchFixup>,
    code: &mut Vec<u8>,
    relocs: &mut Vec<TextReloc>,
) -> Result<(), String> {
    let is64 = inst.ty.is_64bit();

    match inst.op {
        MirOp::Nop => {}
        MirOp::ConstInt => {
            if imm_info.skip_const_def[inst.dst as usize] {
                return Ok(());
            }
            let val = inst.const_int_val() as u64;
            let rd = dst_gpr(frame, inst.dst, SCRATCH0);
            emit_load_imm64(code, rd, val, is64);
            store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::ConstF32 => {
            let bits = inst.src0;
            let fd = dst_fpr(frame, inst.dst, FSCRATCH0);
            if bits == 0 {
                push_u32(code, 0x1E27_03E0 | (fd as u32));
            } else {
                emit_load_imm64(code, SCRATCH0, bits as u64, false);
                push_u32(code, 0x1E27_0000 | ((SCRATCH0 as u32) << 5) | (fd as u32));
            }
            store_dst_fpr_if_spilled(code, frame, func, inst.dst, fd);
        }
        MirOp::ConstF64 => {
            let bits = inst.const_f64_bits();
            let fd = dst_fpr(frame, inst.dst, FSCRATCH0);
            if bits == 0 {
                push_u32(code, 0x9E67_03E0 | (fd as u32)); // fmov dD, xzr
            } else {
                emit_load_imm64(code, SCRATCH0, bits, true);
                push_u32(code, 0x9E67_0000 | ((SCRATCH0 as u32) << 5) | (fd as u32)); // fmov dD, x16
            }
            store_dst_fpr_if_spilled(code, frame, func, inst.dst, fd);
        }
        MirOp::GlobalAddr => {
            let rd = dst_gpr(frame, inst.dst, SCRATCH0);
            let str_id = rodata_str_ids[inst.src0 as usize];
            let adrp_off = code.len() as u64;
            push_u32(code, 0x9000_0000 | (rd as u32));
            relocs.push(TextReloc {
                offset: adrp_off,
                r_type: R_AARCH64_ADR_PREL_PG_HI21,
                target: RelocTarget::RodataString(str_id),
                addend: 0,
            });
            let add_off = code.len() as u64;
            push_u32(code, 0x9100_0000 | ((rd as u32) << 5) | (rd as u32));
            relocs.push(TextReloc {
                offset: add_off,
                r_type: R_AARCH64_ADD_ABS_LO12_NC,
                target: RelocTarget::RodataString(str_id),
                addend: 0,
            });
            store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::SymbolAddr => {
            let rd = dst_gpr(frame, inst.dst, SCRATCH0);
            let sym = &func.call_symbols[inst.src0 as usize];
            if let Some(&model) = tls_models.get(sym.as_str()) {
                emit_tls_addr(code, relocs, sym, model, rd);
            } else if pic && !local_syms.contains(sym.as_str()) {
                // `-fPIC` GOT load: `adrp xD, :got:sym` + `ldr xD, [xD, :got_lo12:sym]`
                let adrp_off = code.len() as u64;
                push_u32(code, 0x9000_0000 | (rd as u32));
                relocs.push(TextReloc {
                    offset: adrp_off,
                    r_type: R_AARCH64_ADR_GOT_PAGE,
                    target: RelocTarget::Symbol(sym.clone()),
                    addend: 0,
                });
                let ldr_off = code.len() as u64;
                push_u32(code, enc_ldr_u64(rd, rd, 0));
                relocs.push(TextReloc {
                    offset: ldr_off,
                    r_type: R_AARCH64_LD64_GOT_LO12_NC,
                    target: RelocTarget::Symbol(sym.clone()),
                    addend: 0,
                });
            } else {
                let adrp_off = code.len() as u64;
                push_u32(code, 0x9000_0000 | (rd as u32));
                relocs.push(TextReloc {
                    offset: adrp_off,
                    r_type: R_AARCH64_ADR_PREL_PG_HI21,
                    target: RelocTarget::Symbol(sym.clone()),
                    addend: 0,
                });
                let add_off = code.len() as u64;
                push_u32(code, 0x9100_0000 | ((rd as u32) << 5) | (rd as u32));
                relocs.push(TextReloc {
                    offset: add_off,
                    r_type: R_AARCH64_ADD_ABS_LO12_NC,
                    target: RelocTarget::Symbol(sym.clone()),
                    addend: 0,
                });
            }
            store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::Param => match param_locs[inst.src0 as usize] {
            AArch64ParamLoc::Fpr(abi_reg) => {
                let fd = dst_fpr(frame, inst.dst, FSCRATCH0);
                if fd != abi_reg {
                    if inst.ty == MirType::V128 {
                        push_u32(code, enc_orr_16b(fd, abi_reg, abi_reg));
                    } else {
                        push_u32(code, enc_fmov_fp(inst.ty, fd, abi_reg));
                    }
                }
                store_dst_fpr_if_spilled(code, frame, func, inst.dst, fd);
            }
            AArch64ParamLoc::Gpr(abi_reg) => {
                let rd = dst_gpr(frame, inst.dst, SCRATCH0);
                match inst.ty {
                    MirType::I8 => push_u32(code, 0x1300_1C00 | ((abi_reg as u32) << 5) | (rd as u32)),
                    MirType::U8 => push_u32(code, 0x5300_1C00 | ((abi_reg as u32) << 5) | (rd as u32)),
                    MirType::I16 => push_u32(code, 0x1300_3C00 | ((abi_reg as u32) << 5) | (rd as u32)),
                    MirType::U16 => push_u32(code, 0x5300_3C00 | ((abi_reg as u32) << 5) | (rd as u32)),
                    _ => {
                        if rd != abi_reg {
                            push_u32(code, enc_mov_reg(is64, rd, abi_reg));
                        }
                    }
                }
                store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
            }
            AArch64ParamLoc::Stack(slot_m) => {
                let byte_off = frame.total_frame_size + slot_m * 8;
                if inst.ty.is_fp_or_simd() {
                    let fd = dst_fpr(frame, inst.dst, FSCRATCH0);
                    if inst.ty == MirType::V128 {
                        emit_sp_ldr_q(code, fd, byte_off, SCRATCH1);
                    } else if inst.ty == MirType::F64 {
                        emit_sp_ldr_f64(code, fd, byte_off, SCRATCH1);
                    } else {
                        emit_sp_ldr_f32(code, fd, byte_off, SCRATCH1);
                    }
                    store_dst_fpr_if_spilled(code, frame, func, inst.dst, fd);
                } else {
                    let rd = dst_gpr(frame, inst.dst, SCRATCH0);
                    if is64 {
                        emit_sp_ldr_u64(code, rd, byte_off);
                    } else {
                        emit_sp_ldr_u32(code, rd, byte_off);
                        match inst.ty {
                            MirType::I8 => push_u32(code, 0x1300_1C00 | ((rd as u32) << 5) | (rd as u32)),
                            MirType::U8 => push_u32(code, 0x5300_1C00 | ((rd as u32) << 5) | (rd as u32)),
                            MirType::I16 => push_u32(code, 0x1300_3C00 | ((rd as u32) << 5) | (rd as u32)),
                            MirType::U16 => push_u32(code, 0x5300_3C00 | ((rd as u32) << 5) | (rd as u32)),
                            _ => {}
                        }
                    }
                    store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
                }
            }
            _ => return Err("unexpected struct location on scalar Param".to_string()),
        },
        MirOp::ParamStructCopy => {
            let dst_ptr = load_src_gpr(code, frame, inst.src0, SCRATCH0);
            let sz = inst.src1;
            match param_locs[inst.aux as usize] {
                AArch64ParamLoc::StructGprs {
                    first_reg,
                    num_regs,
                } => {
                    push_u32(code, enc_str_u64(first_reg, dst_ptr, 0));
                    if num_regs > 1 {
                        push_u32(code, enc_str_u64(first_reg + 1, dst_ptr, 8));
                    }
                }
                AArch64ParamLoc::StructHfaF32 { first_reg, count } => {
                    for k in 0..count {
                        push_u32(code, enc_str_f32(first_reg + k, dst_ptr, u32::from(k) * 4));
                    }
                }
                AArch64ParamLoc::StructHfaF64 { first_reg, count } => {
                    for k in 0..count {
                        push_u32(code, enc_str_f64(first_reg + k, dst_ptr, u32::from(k) * 8));
                    }
                }
                AArch64ParamLoc::Stack(slot_m) => {
                    let words = sz.div_ceil(8);
                    for w in 0..words {
                        let s_off = frame.total_frame_size + (slot_m + w) * 8;
                        emit_sp_ldr_u64(code, SCRATCH1, s_off);
                        emit_ptr_str_u64(code, SCRATCH1, dst_ptr, w * 8, 0);
                    }
                }
                AArch64ParamLoc::StructIndirectGpr(ptr_reg) => {
                    let words = sz.div_ceil(8);
                    for w in 0..words {
                        emit_ptr_ldr_u64(code, SCRATCH1, ptr_reg, w * 8);
                        emit_ptr_str_u64(code, SCRATCH1, dst_ptr, w * 8, 0);
                    }
                }
                AArch64ParamLoc::StructIndirectStack(slot_m) => {
                    let s_off = frame.total_frame_size + slot_m * 8;
                    emit_sp_ldr_u64(code, SCRATCH1, s_off);
                    let words = sz.div_ceil(8);
                    for w in 0..words {
                        emit_ptr_ldr_u64(code, 0, SCRATCH1, w * 8);
                        emit_ptr_str_u64(code, 0, dst_ptr, w * 8, SCRATCH0);
                    }
                }
                _ => return Err("invalid param location for ParamStructCopy".to_string()),
            }
        }
        MirOp::StackAddr => {
            let rd = dst_gpr(frame, inst.dst, SCRATCH0);
            match inst.aux {
                crate::mir::STACK_FRAME_ADDRESS => push_u32(code, enc_mov_reg(true, rd, 29)),
                crate::mir::STACK_RETURN_ADDRESS => push_u32(code, enc_ldr_u64(rd, 29, 8)),
                _ => emit_add_sp_offset(code, rd, frame.slot_offsets[inst.src0 as usize]),
            }
            store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::Copy => {
            if inst.ty.is_fp_or_simd() {
                let fs = load_src_fpr(code, frame, func, inst.src0, FSCRATCH0);
                let fd = dst_fpr(frame, inst.dst, FSCRATCH0);
                if fd != fs {
                    if inst.ty == MirType::V128 {
                        push_u32(code, enc_orr_16b(fd, fs, fs));
                    } else {
                        push_u32(code, enc_fmov_fp(inst.ty, fd, fs));
                    }
                }
                store_dst_fpr_if_spilled(code, frame, func, inst.dst, fd);
            } else {
                let rs = load_src_gpr(code, frame, inst.src0, SCRATCH0);
                let rd = dst_gpr(frame, inst.dst, SCRATCH0);
                if rd != rs {
                    push_u32(code, enc_mov_reg(is64, rd, rs));
                }
                store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
            }
        }
        MirOp::Add
        | MirOp::Sub
        | MirOp::Mul
        | MirOp::SDiv
        | MirOp::UDiv
        | MirOp::SRem
        | MirOp::URem
        | MirOp::And
        | MirOp::Or
        | MirOp::Xor
        | MirOp::Shl
        | MirOp::AShr
        | MirOp::LShr
        | MirOp::PtrAdd => {
            if inst.ty.is_float() {
                let fa = load_src_fpr(code, frame, func, inst.src0, FSCRATCH0);
                let fb = load_src_fpr(code, frame, func, inst.src1, FSCRATCH1);
                let fd = dst_fpr(frame, inst.dst, FSCRATCH0);
                let ftype = if inst.ty == MirType::F64 {
                    0x0040_0000
                } else {
                    0
                };
                let opc = match inst.op {
                    MirOp::Add => 0x1E20_2800 | ftype,
                    MirOp::Sub => 0x1E20_3800 | ftype,
                    MirOp::Mul => 0x1E20_0800 | ftype,
                    MirOp::SDiv | MirOp::UDiv => 0x1E20_1800 | ftype,
                    _ => return Err(format!("unsupported float op {:?}", inst.op)),
                };
                push_u32(
                    code,
                    opc | ((fb as u32) << 16) | ((fa as u32) << 5) | (fd as u32),
                );
                store_dst_fpr_if_spilled(code, frame, func, inst.dst, fd);
            } else {
                let w64 = is64 || inst.op == MirOp::PtrAdd;
                let ra = load_src_gpr(code, frame, inst.src0, SCRATCH0);
                let rd = dst_gpr(frame, inst.dst, SCRATCH0);

                // Try immediate encoding (`add/sub #imm12` or `lsl/lsr/asr #shift`)!
                if inst.src0 != inst.src1 {
                    if let Some(imm) = imm_info.const_vals[inst.src1 as usize] {
                        match inst.op {
                            MirOp::Add | MirOp::PtrAdd if (0..=4095).contains(&imm) => {
                                push_u32(code, enc_add_imm(w64, rd, ra, imm as u32));
                                store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
                                return Ok(());
                            }
                            MirOp::Add | MirOp::PtrAdd if (-4095..0).contains(&imm) => {
                                push_u32(code, enc_sub_imm(w64, rd, ra, (-imm) as u32));
                                store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
                                return Ok(());
                            }
                            MirOp::Sub if (0..=4095).contains(&imm) => {
                                push_u32(code, enc_sub_imm(w64, rd, ra, imm as u32));
                                store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
                                return Ok(());
                            }
                            MirOp::Sub if (-4095..0).contains(&imm) => {
                                push_u32(code, enc_add_imm(w64, rd, ra, (-imm) as u32));
                                store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
                                return Ok(());
                            }
                            MirOp::Shl | MirOp::LShr | MirOp::AShr => {
                                let width = if w64 { 64 } else { 32 };
                                if (0..width).contains(&imm) {
                                    emit_shift_imm(code, w64, inst.op, rd, ra, imm as u32);
                                    store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
                                    return Ok(());
                                }
                            }
                            _ => {}
                        }
                    }
                }

                let rb = load_src_gpr(code, frame, inst.src1, SCRATCH1);
                let sf = if w64 { 1u32 << 31 } else { 0 };
                match inst.op {
                    MirOp::SRem | MirOp::URem => {
                        if ra != SCRATCH0 {
                            push_u32(code, enc_mov_reg(w64, SCRATCH0, ra));
                        }
                        if rb != SCRATCH1 {
                            push_u32(code, enc_mov_reg(w64, SCRATCH1, rb));
                        }
                        let q_tmp: u8 = 0;
                        let div_base = if inst.op == MirOp::SRem {
                            0x1AC0_0C00
                        } else {
                            0x1AC0_0800
                        };
                        push_u32(
                            code,
                            sf | div_base
                                | ((SCRATCH1 as u32) << 16)
                                | ((SCRATCH0 as u32) << 5)
                                | (q_tmp as u32),
                        );
                        push_u32(
                            code,
                            sf | 0x1B00_8000
                                | ((SCRATCH1 as u32) << 16)
                                | ((SCRATCH0 as u32) << 10)
                                | ((q_tmp as u32) << 5)
                                | (rd as u32),
                        );
                    }
                    _ => {
                        let base = match inst.op {
                            MirOp::Add | MirOp::PtrAdd => 0x0B00_0000,
                            MirOp::Sub => 0x4B00_0000,
                            MirOp::Mul => 0x1B00_7C00,
                            MirOp::SDiv => 0x1AC0_0C00,
                            MirOp::UDiv => 0x1AC0_0800,
                            MirOp::And => 0x0A00_0000,
                            MirOp::Or => 0x2A00_0000,
                            MirOp::Xor => 0x4A00_0000,
                            MirOp::Shl => 0x1AC0_2000,
                            MirOp::LShr => 0x1AC0_2400,
                            MirOp::AShr => 0x1AC0_2800,
                            _ => unreachable!(),
                        };
                        push_u32(
                            code,
                            sf | base | ((rb as u32) << 16) | ((ra as u32) << 5) | (rd as u32),
                        );
                    }
                }
                store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
            }
        }
        MirOp::Neg => {
            if inst.ty.is_float() {
                let fs = load_src_fpr(code, frame, func, inst.src0, FSCRATCH0);
                let fd = dst_fpr(frame, inst.dst, FSCRATCH0);
                let ftype = if inst.ty == MirType::F64 {
                    0x0040_0000
                } else {
                    0
                };
                push_u32(code, 0x1E21_4000 | ftype | ((fs as u32) << 5) | (fd as u32));
                store_dst_fpr_if_spilled(code, frame, func, inst.dst, fd);
            } else {
                let rs = load_src_gpr(code, frame, inst.src0, SCRATCH0);
                let rd = dst_gpr(frame, inst.dst, SCRATCH0);
                let sf = if is64 { 1u32 << 31 } else { 0 };
                push_u32(
                    code,
                    sf | 0x4B00_0000 | ((rs as u32) << 16) | (31 << 5) | (rd as u32),
                );
                store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
            }
        }
        MirOp::BitNot => {
            let rs = load_src_gpr(code, frame, inst.src0, SCRATCH0);
            let rd = dst_gpr(frame, inst.dst, SCRATCH0);
            let sf = if is64 { 1u32 << 31 } else { 0 };
            push_u32(code, sf | 0x2A20_03E0 | ((rs as u32) << 16) | (rd as u32));
            store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::SExt8 => {
            let rs = load_src_gpr(code, frame, inst.src0, SCRATCH0);
            let rd = dst_gpr(frame, inst.dst, SCRATCH0);
            let base = if is64 { 0x9340_1C00 } else { 0x1300_1C00 };
            push_u32(code, base | ((rs as u32) << 5) | (rd as u32));
            store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::ZExt8 => {
            let rs = load_src_gpr(code, frame, inst.src0, SCRATCH0);
            let rd = dst_gpr(frame, inst.dst, SCRATCH0);
            push_u32(code, 0x5300_1C00 | ((rs as u32) << 5) | (rd as u32)); // uxtb wD, wS (zero-extends to 64b too)
            store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::SExt16 => {
            let rs = load_src_gpr(code, frame, inst.src0, SCRATCH0);
            let rd = dst_gpr(frame, inst.dst, SCRATCH0);
            let base = if is64 { 0x9340_3C00 } else { 0x1300_3C00 }; // sxth xD/wD, wS
            push_u32(code, base | ((rs as u32) << 5) | (rd as u32));
            store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::ZExt16 => {
            let rs = load_src_gpr(code, frame, inst.src0, SCRATCH0);
            let rd = dst_gpr(frame, inst.dst, SCRATCH0);
            push_u32(code, 0x5300_3C00 | ((rs as u32) << 5) | (rd as u32)); // uxth wD, wS
            store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::SExt32To64 => {
            let rs = load_src_gpr(code, frame, inst.src0, SCRATCH0);
            let rd = dst_gpr(frame, inst.dst, SCRATCH0);
            push_u32(code, 0x9340_7C00 | ((rs as u32) << 5) | (rd as u32));
            store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::ZExt32To64 | MirOp::Trunc64To32 => {
            let rs = load_src_gpr(code, frame, inst.src0, SCRATCH0);
            let rd = dst_gpr(frame, inst.dst, SCRATCH0);
            if rd != rs || inst.op == MirOp::ZExt32To64 {
                push_u32(code, enc_mov_reg(false, rd, rs));
            }
            store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::SIToF32 | MirOp::SIToF64 | MirOp::UIToF32 | MirOp::UIToF64 => {
            let src_ty = func.vreg_types[inst.src0 as usize];
            let rs = load_src_gpr(code, frame, inst.src0, SCRATCH0);
            let fd = dst_fpr(frame, inst.dst, FSCRATCH0);
            let sf = if src_ty.is_64bit() { 1u32 << 31 } else { 0 };
            let base = match inst.op {
                MirOp::SIToF32 => 0x1E22_0000,
                MirOp::SIToF64 => 0x1E62_0000,
                MirOp::UIToF32 => 0x1E23_0000,
                MirOp::UIToF64 => 0x1E63_0000,
                _ => unreachable!(),
            };
            push_u32(code, sf | base | ((rs as u32) << 5) | (fd as u32));
            store_dst_fpr_if_spilled(code, frame, func, inst.dst, fd);
        }
        MirOp::F32ToSI | MirOp::F64ToSI | MirOp::F32ToUI | MirOp::F64ToUI => {
            let fs = load_src_fpr(code, frame, func, inst.src0, FSCRATCH0);
            let rd = dst_gpr(frame, inst.dst, SCRATCH0);
            let sf = if is64 { 1u32 << 31 } else { 0 };
            let base = match inst.op {
                MirOp::F32ToSI => 0x1E38_0000,
                MirOp::F64ToSI => 0x1E78_0000,
                MirOp::F32ToUI => 0x1E39_0000,
                MirOp::F64ToUI => 0x1E79_0000,
                _ => unreachable!(),
            };
            push_u32(code, sf | base | ((fs as u32) << 5) | (rd as u32));
            store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::F32ToF64 => {
            let fs = load_src_fpr(code, frame, func, inst.src0, FSCRATCH0);
            let fd = dst_fpr(frame, inst.dst, FSCRATCH0);
            push_u32(code, 0x1E22_C000 | ((fs as u32) << 5) | (fd as u32)); // fcvt dD, sS
            store_dst_fpr_if_spilled(code, frame, func, inst.dst, fd);
        }
        MirOp::F64ToF32 => {
            let fs = load_src_fpr(code, frame, func, inst.src0, FSCRATCH0);
            let fd = dst_fpr(frame, inst.dst, FSCRATCH0);
            push_u32(code, 0x1E62_4000 | ((fs as u32) << 5) | (fd as u32)); // fcvt sD, dS
            store_dst_fpr_if_spilled(code, frame, func, inst.dst, fd);
        }
        MirOp::BitIntrinsic => {
            let rs = load_src_gpr(code, frame, inst.src0, SCRATCH0);
            let rd = dst_gpr(frame, inst.dst, SCRATCH0);
            match BitIntrinsicKind::from_u16(inst.aux) {
                BitIntrinsicKind::Clz32 => {
                    push_u32(code, 0x5AC0_1000 | ((rs as u32) << 5) | (rd as u32));
                }
                BitIntrinsicKind::Clz64 => {
                    push_u32(code, 0xDAC0_1000 | ((rs as u32) << 5) | (rd as u32));
                }
                BitIntrinsicKind::Ctz32 => {
                    push_u32(code, 0x5AC0_0000 | ((rs as u32) << 5) | (rd as u32)); // rbit wD, wS
                    push_u32(code, 0x5AC0_1000 | ((rd as u32) << 5) | (rd as u32)); // clz wD, wD
                }
                BitIntrinsicKind::Ctz64 => {
                    push_u32(code, 0xDAC0_0000 | ((rs as u32) << 5) | (rd as u32)); // rbit xD, xS
                    push_u32(code, 0xDAC0_1000 | ((rd as u32) << 5) | (rd as u32)); // clz xD, xD
                }
                BitIntrinsicKind::Popcnt32 => {
                    push_u32(code, enc_mov_reg(false, SCRATCH0, rs)); // zero-extend wS -> x16
                    push_u32(code, 0x9E67_0000 | ((SCRATCH0 as u32) << 5) | (FSCRATCH0 as u32)); // fmov d16, x16
                    push_u32(code, 0x0E20_5800 | ((FSCRATCH0 as u32) << 5) | (FSCRATCH0 as u32)); // cnt v16.8b, v16.8b
                    push_u32(code, 0x0E31_B800 | ((FSCRATCH0 as u32) << 5) | (FSCRATCH0 as u32)); // addv b16, v16.8b
                    push_u32(code, 0x1E26_0000 | ((FSCRATCH0 as u32) << 5) | (rd as u32)); // fmov wD, s16
                }
                BitIntrinsicKind::Popcnt64 => {
                    push_u32(code, 0x9E67_0000 | ((rs as u32) << 5) | (FSCRATCH0 as u32)); // fmov d16, xS
                    push_u32(code, 0x0E20_5800 | ((FSCRATCH0 as u32) << 5) | (FSCRATCH0 as u32)); // cnt v16.8b, v16.8b
                    push_u32(code, 0x0E31_B800 | ((FSCRATCH0 as u32) << 5) | (FSCRATCH0 as u32)); // addv b16, v16.8b
                    push_u32(code, 0x1E26_0000 | ((FSCRATCH0 as u32) << 5) | (rd as u32)); // fmov wD, s16
                }
                BitIntrinsicKind::Bswap32 => {
                    push_u32(code, 0x5AC0_0800 | ((rs as u32) << 5) | (rd as u32)); // rev wD, wS
                }
                BitIntrinsicKind::Bswap64 => {
                    push_u32(code, 0xDAC0_0C00 | ((rs as u32) << 5) | (rd as u32)); // rev xD, xS
                }
            }
            store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::Cmp => {
            let arm_cc = emit_aarch64_cmp_flags(func, inst, frame, imm_info, code);
            let rd = dst_gpr(frame, inst.dst, SCRATCH0);
            push_u32(
                code,
                0x1A9F_07E0 | (((arm_cc ^ 1) as u32) << 12) | (rd as u32),
            );
            store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::Load => {
            let rptr = load_src_gpr(code, frame, inst.src0, SCRATCH0);
            if inst.ty.is_fp_or_simd() {
                let fd = dst_fpr(frame, inst.dst, FSCRATCH0);
                if inst.ty == MirType::V128 {
                    push_u32(code, enc_ldr_q(fd, rptr, 0));
                } else if inst.ty == MirType::F64 {
                    push_u32(code, enc_ldr_f64(fd, rptr, 0));
                } else {
                    push_u32(code, enc_ldr_f32(fd, rptr, 0));
                }
                store_dst_fpr_if_spilled(code, frame, func, inst.dst, fd);
            } else {
                let rd = dst_gpr(frame, inst.dst, SCRATCH1);
                let word = match inst.ty {
                    MirType::I8 => 0x39C0_0000 | ((rptr as u32) << 5) | (rd as u32),  // ldrsb wD, [xPtr]
                    MirType::U8 => 0x3940_0000 | ((rptr as u32) << 5) | (rd as u32),  // ldrb wD, [xPtr]
                    MirType::I16 => 0x79C0_0000 | ((rptr as u32) << 5) | (rd as u32), // ldrsh wD, [xPtr]
                    MirType::U16 => 0x7940_0000 | ((rptr as u32) << 5) | (rd as u32), // ldrh wD, [xPtr]
                    MirType::I32 | MirType::U32 => enc_ldr_u32(rd, rptr, 0),
                    _ => enc_ldr_u64(rd, rptr, 0),
                };
                push_u32(code, word);
                store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
            }
        }
        MirOp::Store => {
            let rptr = load_src_gpr(code, frame, inst.src0, SCRATCH0);
            if inst.ty.is_fp_or_simd() {
                let fv = load_src_fpr(code, frame, func, inst.src1, FSCRATCH0);
                if inst.ty == MirType::V128 {
                    push_u32(code, enc_str_q(fv, rptr, 0));
                } else if inst.ty == MirType::F64 {
                    push_u32(code, enc_str_f64(fv, rptr, 0));
                } else {
                    push_u32(code, enc_str_f32(fv, rptr, 0));
                }
            } else {
                let rv = load_src_gpr(code, frame, inst.src1, SCRATCH1);
                let word = match inst.ty {
                    MirType::I8 | MirType::U8 => 0x3900_0000 | ((rptr as u32) << 5) | (rv as u32), // strb
                    MirType::I16 | MirType::U16 => 0x7900_0000 | ((rptr as u32) << 5) | (rv as u32), // strh
                    MirType::I32 | MirType::U32 => enc_str_u32(rv, rptr, 0),
                    _ => enc_str_u64(rv, rptr, 0),
                };
                push_u32(code, word);
            }
        }
        MirOp::AtomicLoad => {
            let rptr = load_src_gpr(code, frame, inst.src0, SCRATCH0);
            let rd = dst_gpr(frame, inst.dst, SCRATCH1);
            let size_bits: u32 = match inst.ty {
                MirType::I8 | MirType::U8 => 0,
                MirType::I16 | MirType::U16 => 1,
                MirType::I32 | MirType::U32 => 2,
                _ => 3,
            };
            push_u32(
                code,
                (size_bits << 30) | 0x08DF_FC00 | ((rptr as u32) << 5) | (rd as u32), // ldar{b,h,}
            );
            match inst.ty {
                MirType::I8 => push_u32(code, 0x1300_1C00 | ((rd as u32) << 5) | (rd as u32)),
                MirType::I16 => push_u32(code, 0x1300_3C00 | ((rd as u32) << 5) | (rd as u32)),
                _ => {}
            }
            store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::AtomicStore => {
            let rptr = load_src_gpr(code, frame, inst.src0, SCRATCH0);
            let rv = load_src_gpr(code, frame, inst.src1, SCRATCH1);
            let size_bits: u32 = match inst.ty {
                MirType::I8 | MirType::U8 => 0,
                MirType::I16 | MirType::U16 => 1,
                MirType::I32 | MirType::U32 => 2,
                _ => 3,
            };
            push_u32(
                code,
                (size_bits << 30) | 0x089F_FC00 | ((rptr as u32) << 5) | (rv as u32), // stlr{b,h,}
            );
        }
        MirOp::AtomicFetchAdd if inst.aux == crate::mir::ATOMIC_RMW_CAS => {
            let rptr = load_src_gpr(code, frame, inst.src0, SCRATCH0);
            let rdes = load_src_gpr(code, frame, inst.src1, SCRATCH1);
            if rptr != SCRATCH0 {
                push_u32(code, enc_mov_reg(true, SCRATCH0, rptr));
            }
            if rdes != SCRATCH1 {
                push_u32(code, enc_mov_reg(is64, SCRATCH1, rdes));
            }
            let rexp = load_src_gpr(code, frame, inst.dst, 2);
            if rexp != 2 {
                push_u32(code, enc_mov_reg(is64, 2, rexp));
            }
            match inst.ty {
                MirType::I8 | MirType::U8 => push_u32(code, 0x1200_1C42), // and w2, w2, #0xff
                MirType::I16 | MirType::U16 => push_u32(code, 0x1200_3C42), // and w2, w2, #0xffff
                _ => {}
            }
            let size_bits: u32 = match inst.ty {
                MirType::I8 | MirType::U8 => 0,
                MirType::I16 | MirType::U16 => 1,
                MirType::I32 | MirType::U32 => 2,
                _ => 3,
            };
            let sf = if is64 { 1u32 << 31 } else { 0 };
            // 1. `loop: ldaxr{b,h,} x8/w8, [x16]`
            push_u32(
                code,
                (size_bits << 30) | 0x085F_FC00 | ((SCRATCH0 as u32) << 5) | 8,
            );
            // 2. `cmp x8/w8, x2/w2`
            push_u32(code, sf | 0x6B00_001F | (2 << 16) | (8 << 5));
            // 3. `b.ne done` (+3 words)
            push_u32(code, 0x5400_0001 | (3 << 5));
            // 4. `stlxr{b,h,} w1, x17/w17, [x16]`
            push_u32(
                code,
                (size_bits << 30)
                    | 0x0800_FC00
                    | (1 << 16)
                    | ((SCRATCH0 as u32) << 5)
                    | (SCRATCH1 as u32),
            );
            // 5. `cbnz w1, loop` (-4 words)
            let back4 = (-4i32 as u32) & 0x7_FFFF;
            push_u32(code, 0x3500_0000 | (back4 << 5) | 1);
            // 6. `done:` sign-extend narrow signed loads.
            match inst.ty {
                MirType::I8 => push_u32(code, 0x1300_1C00 | (8 << 5) | 8),
                MirType::I16 => push_u32(code, 0x1300_3C00 | (8 << 5) | 8),
                _ => {}
            }
            let rd = dst_gpr(frame, inst.dst, SCRATCH0);
            push_u32(code, enc_mov_reg(is64, rd, 8));
            store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::AtomicFetchAdd if inst.aux == crate::mir::ATOMIC_RMW_XCHG => {
            let rptr = load_src_gpr(code, frame, inst.src0, SCRATCH0);
            let rv = load_src_gpr(code, frame, inst.src1, SCRATCH1);
            if rptr != SCRATCH0 {
                push_u32(code, enc_mov_reg(true, SCRATCH0, rptr));
            }
            if rv != SCRATCH1 {
                push_u32(code, enc_mov_reg(is64, SCRATCH1, rv));
            }
            let size_bits: u32 = match inst.ty {
                MirType::I8 | MirType::U8 => 0,
                MirType::I16 | MirType::U16 => 1,
                MirType::I32 | MirType::U32 => 2,
                _ => 3,
            };
            // 1. `loop: ldaxr{b,h,} x8/w8, [x16]`
            push_u32(
                code,
                (size_bits << 30) | 0x085F_FC00 | ((SCRATCH0 as u32) << 5) | 8,
            );
            // 2. `stlxr{b,h,} w1, x17/w17, [x16]`
            push_u32(
                code,
                (size_bits << 30)
                    | 0x0800_FC00
                    | (1 << 16)
                    | ((SCRATCH0 as u32) << 5)
                    | (SCRATCH1 as u32),
            );
            // 3. `cbnz w1, #-8` (-2 words)
            let back2 = (-2i32 as u32) & 0x7_FFFF;
            push_u32(code, 0x3500_0000 | (back2 << 5) | 1);
            // Exclusive byte / half loads zero-extend: sign-extend signed narrow results.
            match inst.ty {
                MirType::I8 => push_u32(code, 0x1300_1C00 | (8 << 5) | 8), // sxtb w8, w8
                MirType::I16 => push_u32(code, 0x1300_3C00 | (8 << 5) | 8), // sxth w8, w8
                _ => {}
            }
            let rd = dst_gpr(frame, inst.dst, SCRATCH0);
            push_u32(code, enc_mov_reg(is64, rd, 8));
            store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::AtomicFetchAdd => {
            let rptr = load_src_gpr(code, frame, inst.src0, SCRATCH0);
            let rv = load_src_gpr(code, frame, inst.src1, SCRATCH1);
            if rptr != SCRATCH0 {
                push_u32(code, enc_mov_reg(true, SCRATCH0, rptr));
            }
            if rv != SCRATCH1 {
                push_u32(code, enc_mov_reg(is64, SCRATCH1, rv));
            }
            let size_bits: u32 = match inst.ty {
                MirType::I8 | MirType::U8 => 0,
                MirType::I16 | MirType::U16 => 1,
                MirType::I32 | MirType::U32 => 2,
                _ => 3,
            };
            let sf = if is64 { 1u32 << 31 } else { 0 };
            // 1. `loop: ldaxr{b,h,} x8/w8, [x16]`
            push_u32(
                code,
                (size_bits << 30) | 0x085F_FC00 | ((SCRATCH0 as u32) << 5) | 8,
            );
            // 2. Compute new value into `x0/w0`:
            let mut loop_words = 3i32;
            match inst.aux {
                crate::mir::ATOMIC_RMW_SUB => {
                    push_u32(code, sf | 0x4B00_0000 | ((SCRATCH1 as u32) << 16) | (8 << 5));
                }
                crate::mir::ATOMIC_RMW_AND => {
                    push_u32(code, sf | 0x0A00_0000 | ((SCRATCH1 as u32) << 16) | (8 << 5));
                }
                crate::mir::ATOMIC_RMW_OR => {
                    push_u32(code, sf | 0x2A00_0000 | ((SCRATCH1 as u32) << 16) | (8 << 5));
                }
                crate::mir::ATOMIC_RMW_XOR => {
                    push_u32(code, sf | 0x4A00_0000 | ((SCRATCH1 as u32) << 16) | (8 << 5));
                }
                crate::mir::ATOMIC_RMW_NAND => {
                    push_u32(code, sf | 0x0A00_0000 | ((SCRATCH1 as u32) << 16) | (8 << 5));
                    push_u32(code, sf | 0x2A20_0000 | (31 << 5)); // mvn x0/w0, x0/w0
                    loop_words = 4;
                }
                _ => {
                    // `ATOMIC_RMW_ADD` (`0`)
                    push_u32(code, sf | 0x0B00_0000 | ((SCRATCH1 as u32) << 16) | (8 << 5));
                }
            }
            // 3. `stlxr{b,h,} w1, x0/w0, [x16]`
            push_u32(
                code,
                (size_bits << 30) | 0x0800_FC00 | (1 << 16) | ((SCRATCH0 as u32) << 5),
            );
            // 4. `cbnz w1, #-(loop_words * 4)`
            let back = ((-loop_words) as u32) & 0x7_FFFF;
            push_u32(code, 0x3500_0000 | (back << 5) | 1);
            match inst.ty {
                MirType::I8 => push_u32(code, 0x1300_1C00 | (8 << 5) | 8),
                MirType::I16 => push_u32(code, 0x1300_3C00 | (8 << 5) | 8),
                _ => {}
            }

            let rd = dst_gpr(frame, inst.dst, SCRATCH0);
            push_u32(code, enc_mov_reg(is64, rd, 8));
            store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::Fence => {
            push_u32(code, 0xD503_3BBF); // dmb ish
        }
        MirOp::CallArg => {
            if inst.aux == 0 {
                *call_ngrn = 0;
                *call_nsrn = 0;
                *call_stack_idx = 0;
            }
            if inst.src1 == 1 {
                // Hidden indirect-result pointer of an `sret` call: stage in `x8`, leaving
                // `x0..x7` for the explicit arguments that follow.
                let rs = load_src_gpr(code, frame, inst.src0, SCRATCH0);
                push_u32(code, enc_mov_reg(true, INDIRECT_RESULT_REG, rs));
                return Ok(());
            }
            if inst.ty.is_fp_or_simd() {
                let fs = load_src_fpr(code, frame, func, inst.src0, FSCRATCH0);
                if *call_nsrn < 8 {
                    let dst_s = *call_nsrn;
                    *call_nsrn += 1;
                    if fs != dst_s {
                        if inst.ty == MirType::V128 {
                            push_u32(code, enc_orr_16b(dst_s, fs, fs));
                        } else {
                            push_u32(code, enc_fmov_fp(inst.ty, dst_s, fs));
                        }
                    }
                } else if inst.ty == MirType::V128 {
                    if *call_stack_idx % 2 != 0 {
                        *call_stack_idx += 1;
                    }
                    let off = (*call_stack_idx) * 8;
                    *call_stack_idx += 2;
                    emit_sp_str_q(code, fs, off, SCRATCH1);
                } else {
                    let off = (*call_stack_idx) * 8;
                    *call_stack_idx += 1;
                    if inst.ty == MirType::F64 {
                        emit_sp_str_f64(code, fs, off, SCRATCH1);
                    } else {
                        emit_sp_str_f32(code, fs, off, SCRATCH1);
                    }
                }
            } else {
                let rs = load_src_gpr(code, frame, inst.src0, SCRATCH0);
                if *call_ngrn < 8 {
                    let dst_x = *call_ngrn;
                    *call_ngrn += 1;
                    if rs != dst_x {
                        push_u32(code, enc_mov_reg(inst.ty.is_64bit(), dst_x, rs));
                    }
                } else {
                    let off = (*call_stack_idx) * 8;
                    *call_stack_idx += 1;
                    if inst.ty.is_64bit() {
                        emit_sp_str_u64(code, rs, off, SCRATCH1);
                    } else {
                        emit_sp_str_u32(code, rs, off, SCRATCH1);
                    }
                }
            }
        }
        MirOp::CallArgStruct => {
            if inst.aux == 0 {
                *call_ngrn = 0;
                *call_nsrn = 0;
                *call_stack_idx = 0;
            }
            // `src0` addresses a caller-owned copy padded to whole zero-filled 8-byte words, so
            // full 64-bit loads below never read past the struct. Argument registers `x0..x7`
            // are never allocated to vregs, so loading them one by one cannot clobber `src_ptr`.
            let (sz, _al, abi) = inst.call_arg_struct_abi();
            let src_ptr = load_src_gpr(code, frame, inst.src0, SCRATCH0);
            match classify_aapcs64_struct_arg(sz, abi.aapcs, *call_ngrn, *call_nsrn) {
                AArch64StructArg::Gprs(num_regs) => {
                    for w in 0..num_regs {
                        push_u32(code, enc_ldr_u64(*call_ngrn + w, src_ptr, (w as u32) * 8));
                    }
                    *call_ngrn += num_regs;
                }
                AArch64StructArg::HfaF32(count) => {
                    for k in 0..count {
                        push_u32(code, enc_ldr_f32(*call_nsrn + k, src_ptr, u32::from(k) * 4));
                    }
                    *call_nsrn += count;
                }
                AArch64StructArg::HfaF64(count) => {
                    for k in 0..count {
                        push_u32(code, enc_ldr_f64(*call_nsrn + k, src_ptr, u32::from(k) * 8));
                    }
                    *call_nsrn += count;
                }
                AArch64StructArg::StackWordsGpr(words) => {
                    *call_ngrn = 8;
                    for w in 0..words {
                        if w > 0 && src_ptr == SCRATCH0 {
                            let _ = load_src_gpr(code, frame, inst.src0, SCRATCH0);
                        }
                        let off = (*call_stack_idx + w) * 8;
                        emit_ptr_ldr_u64(code, SCRATCH1, src_ptr, w * 8);
                        emit_sp_str_u64(code, SCRATCH1, off, SCRATCH0);
                    }
                    *call_stack_idx += words;
                }
                AArch64StructArg::StackWordsFpr(words) => {
                    *call_nsrn = 8;
                    for w in 0..words {
                        if w > 0 && src_ptr == SCRATCH0 {
                            let _ = load_src_gpr(code, frame, inst.src0, SCRATCH0);
                        }
                        let off = (*call_stack_idx + w) * 8;
                        emit_ptr_ldr_u64(code, SCRATCH1, src_ptr, w * 8);
                        emit_sp_str_u64(code, SCRATCH1, off, SCRATCH0);
                    }
                    *call_stack_idx += words;
                }
                AArch64StructArg::IndirectGpr => {
                    let dst_x = *call_ngrn;
                    *call_ngrn += 1;
                    push_u32(code, enc_mov_reg(true, dst_x, src_ptr));
                }
                AArch64StructArg::IndirectStack => {
                    let off = (*call_stack_idx) * 8;
                    *call_stack_idx += 1;
                    emit_sp_str_u64(code, src_ptr, off, SCRATCH1);
                }
            }
        }
        MirOp::Call => {
            *call_ngrn = 0;
            *call_nsrn = 0;
            *call_stack_idx = 0;
            let callee = &func.call_symbols[inst.src0 as usize];
            if callee == "__gpucc_va_start" {
                // `x0` holds `ap_ptr` (`struct __va_list *` 32B): initialize all 5 AAPCS64 fields inline!
                emit_add_sp_offset(
                    code,
                    SCRATCH0,
                    frame.total_frame_size + frame.named_nsaa_slots * 8,
                );
                push_u32(code, enc_str_u64(SCRATCH0, 0, 0)); // ap->__stack (+0)
                emit_add_sp_offset(code, SCRATCH0, frame.va_gr_save_off + 64);
                push_u32(code, enc_str_u64(SCRATCH0, 0, 8)); // ap->__gr_top (+8)
                emit_add_sp_offset(code, SCRATCH0, frame.va_vr_save_off + 128);
                push_u32(code, enc_str_u64(SCRATCH0, 0, 16)); // ap->__vr_top (+16)
                let gr_offs: i32 = -(((8 - frame.named_ngrn) as i32) * 8);
                emit_load_imm64(code, SCRATCH0, (gr_offs as u32) as u64, false);
                push_u32(code, enc_str_u32(SCRATCH0, 0, 24)); // ap->__gr_offs (+24)
                let vr_offs: i32 = -(((8 - frame.named_nsrn) as i32) * 16);
                emit_load_imm64(code, SCRATCH0, (vr_offs as u32) as u64, false);
                push_u32(code, enc_str_u32(SCRATCH0, 0, 28)); // ap->__vr_offs (+28)
                return Ok(());
            }
            let bl_off = code.len() as u64;
            push_u32(code, 0x9400_0000);
            relocs.push(TextReloc {
                offset: bl_off,
                r_type: R_AARCH64_CALL26,
                target: RelocTarget::Symbol(callee.clone()),
                addend: 0,
            });
            if inst.src1 != 0 {
                emit_aarch64_small_struct_call_capture(code, frame, inst);
            } else if inst.dst != NO_VREG {
                if inst.ty.is_fp_or_simd() {
                    let fd = dst_fpr(frame, inst.dst, FSCRATCH0);
                    if fd != 0 {
                        if inst.ty == MirType::V128 {
                            push_u32(code, enc_orr_16b(fd, 0, 0));
                        } else {
                            push_u32(code, enc_fmov_fp(inst.ty, fd, 0));
                        }
                    }
                    store_dst_fpr_if_spilled(code, frame, func, inst.dst, fd);
                } else {
                    let rd = dst_gpr(frame, inst.dst, SCRATCH0);
                    match inst.ty {
                        MirType::I8 => push_u32(code, 0x1300_1C00 | (rd as u32)),
                        MirType::U8 => push_u32(code, 0x5300_1C00 | (rd as u32)),
                        MirType::I16 => push_u32(code, 0x1300_3C00 | (rd as u32)),
                        MirType::U16 => push_u32(code, 0x5300_3C00 | (rd as u32)),
                        _ => {
                            if rd != 0 {
                                push_u32(code, enc_mov_reg(is64, rd, 0));
                            }
                        }
                    }
                    store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
                }
            }
        }
        MirOp::CallIndirect => {
            *call_ngrn = 0;
            *call_nsrn = 0;
            *call_stack_idx = 0;
            let rfn = load_src_gpr(code, frame, inst.src0, SCRATCH0);
            push_u32(code, 0xD63F_0000 | ((rfn as u32) << 5)); // blr xFn
            if inst.src1 != 0 {
                emit_aarch64_small_struct_call_capture(code, frame, inst);
            } else if inst.dst != NO_VREG {
                if inst.ty.is_fp_or_simd() {
                    let fd = dst_fpr(frame, inst.dst, FSCRATCH0);
                    if fd != 0 {
                        if inst.ty == MirType::V128 {
                            push_u32(code, enc_orr_16b(fd, 0, 0));
                        } else {
                            push_u32(code, enc_fmov_fp(inst.ty, fd, 0));
                        }
                    }
                    store_dst_fpr_if_spilled(code, frame, func, inst.dst, fd);
                } else {
                    let rd = dst_gpr(frame, inst.dst, SCRATCH0);
                    match inst.ty {
                        MirType::I8 => push_u32(code, 0x1300_1C00 | (rd as u32)),
                        MirType::U8 => push_u32(code, 0x5300_1C00 | (rd as u32)),
                        MirType::I16 => push_u32(code, 0x1300_3C00 | (rd as u32)),
                        MirType::U16 => push_u32(code, 0x5300_3C00 | (rd as u32)),
                        _ => {
                            if rd != 0 {
                                push_u32(code, enc_mov_reg(is64, rd, 0));
                            }
                        }
                    }
                    store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
                }
            }
        }
        MirOp::Br => {
            let target_bb = inst.src0 as usize;
            // Peephole: elide redundant unconditional jump to the immediately following block!
            if target_bb != next_fallthrough_bb {
                let rel_off = code.len();
                push_u32(code, 0x1400_0000);
                fixups.push(BranchFixup {
                    code_byte_off: rel_off,
                    target_bb,
                    kind: BranchKind::UncondB,
                });
            }
        }
        MirOp::BrCond => {
            let rc = load_src_gpr(code, frame, inst.src0, SCRATCH0);
            let true_bb = inst.src1 as usize;
            let false_bb = inst.aux as usize;
            if true_bb == next_fallthrough_bb {
                let cbz_off = code.len();
                push_u32(code, 0x3400_0000 | (rc as u32));
                fixups.push(BranchFixup {
                    code_byte_off: cbz_off,
                    target_bb: false_bb,
                    kind: BranchKind::Cbz32(rc),
                });
            } else if false_bb == next_fallthrough_bb {
                let cbnz_off = code.len();
                push_u32(code, 0x3500_0000 | (rc as u32));
                fixups.push(BranchFixup {
                    code_byte_off: cbnz_off,
                    target_bb: true_bb,
                    kind: BranchKind::Cbnz32(rc),
                });
            } else {
                let cbnz_off = code.len();
                push_u32(code, 0x3500_0000 | (rc as u32));
                fixups.push(BranchFixup {
                    code_byte_off: cbnz_off,
                    target_bb: true_bb,
                    kind: BranchKind::Cbnz32(rc),
                });
                let b_off = code.len();
                push_u32(code, 0x1400_0000);
                fixups.push(BranchFixup {
                    code_byte_off: b_off,
                    target_bb: false_bb,
                    kind: BranchKind::UncondB,
                });
            }
        }
        MirOp::Ret => {
            if inst.src1 != 0 {
                let desc = SmallStructRetDesc::decode_u16(inst.src1 as u16);
                let src_ptr = load_src_gpr(code, frame, inst.src0, SCRATCH0);
                match desc.aapcs {
                    AapcsSmallRet::Gprs(num_regs) => {
                        for w in 0..num_regs {
                            push_u32(code, enc_ldr_u64(w, src_ptr, u32::from(w) * 8));
                        }
                    }
                    AapcsSmallRet::HfaF32(count) => {
                        for k in 0..count {
                            push_u32(code, enc_ldr_f32(k, src_ptr, u32::from(k) * 4));
                        }
                    }
                    AapcsSmallRet::HfaF64(count) => {
                        for k in 0..count {
                            push_u32(code, enc_ldr_f64(k, src_ptr, u32::from(k) * 8));
                        }
                    }
                }
            } else if inst.src0 != NO_VREG {
                if inst.ty.is_fp_or_simd() {
                    let fs = load_src_fpr(code, frame, func, inst.src0, FSCRATCH0);
                    if fs != 0 {
                        if inst.ty == MirType::V128 {
                            push_u32(code, enc_orr_16b(0, fs, fs));
                        } else {
                            push_u32(code, enc_fmov_fp(inst.ty, 0, fs));
                        }
                    }
                } else {
                    let rs = load_src_gpr(code, frame, inst.src0, SCRATCH0);
                    if rs != 0 {
                        push_u32(code, enc_mov_reg(inst.ty.is_64bit(), 0, rs));
                    }
                }
            }
            if !frame.is_frameless_leaf {
                for (idx, &freg) in frame.callee_fprs_saved.iter().enumerate() {
                    let off = frame.callee_fpr_off + (idx as u32) * 8;
                    emit_sp_ldr_f64(code, freg, off, SCRATCH0);
                }
                for (idx, &reg) in frame.reg_plan.used_callee_saved.iter().enumerate() {
                    let off = frame.callee_gpr_off + (idx as u32) * 8;
                    emit_sp_ldr_u64(code, reg, off);
                }
                if frame.fp_lr_off <= 504 {
                    push_u32(code, enc_ldp_u64(29, 30, 31, frame.fp_lr_off));
                } else {
                    emit_sp_ldr_u64(code, 29, frame.fp_lr_off);
                    emit_sp_ldr_u64(code, 30, frame.fp_lr_off + 8);
                }
                emit_adjust_sp(code, false, frame.total_frame_size);
            }
            push_u32(code, 0xD65F_03C0); // ret
        }
        MirOp::SimdZero
        | MirOp::SimdSplat
        | MirOp::SimdExtractLane
        | MirOp::SimdUnary
        | MirOp::SimdInsertLane
        | MirOp::SimdBinary
        | MirOp::SimdShuffle32
        | MirOp::SimdTernaryAcc
        | MirOp::SimdExtBytes => {
            emit_aarch64_neon_inst(func, inst, frame, code)?;
        }
        MirOp::GpuReadReg | MirOp::SharedAddr | MirOp::ConstVarAddr => {
            return Err(
                "GPU special register / memory-space intrinsic encountered in AArch64 host codegen".to_string(),
            );
        }
        // Landing pad markers are emitted by `emit_aarch64_function` itself.
        MirOp::EhPad | MirOp::EhFilter => {}
    }

    Ok(())
}

// --- Register / Spill Accessors & ARMv8-A Instruction Word Encoders ---

fn load_src_gpr(code: &mut Vec<u8>, frame: &FramePlan, vreg: u32, scratch: u8) -> u8 {
    match frame.reg_plan.locs[vreg as usize] {
        PhysLoc::Reg(r) => r,
        PhysLoc::Spill(slot) => {
            let off = frame.spill_base_off + slot * 8;
            emit_sp_ldr_u64(code, scratch, off);
            scratch
        }
        PhysLoc::FloatReg(_) => unreachable!("expected GPR for integer/ptr vreg"),
    }
}

fn dst_gpr(frame: &FramePlan, vreg: u32, scratch: u8) -> u8 {
    match frame.reg_plan.locs[vreg as usize] {
        PhysLoc::Reg(r) => r,
        PhysLoc::Spill(_) => scratch,
        PhysLoc::FloatReg(_) => unreachable!("expected GPR for integer/ptr vreg"),
    }
}

fn store_dst_gpr_if_spilled(code: &mut Vec<u8>, frame: &FramePlan, vreg: u32, reg: u8) {
    if let PhysLoc::Spill(slot) = frame.reg_plan.locs[vreg as usize] {
        let off = frame.spill_base_off + slot * 8;
        let addr_scratch = if reg == SCRATCH0 { SCRATCH1 } else { SCRATCH0 };
        emit_sp_str_u64(code, reg, off, addr_scratch);
    }
}

fn load_src_fpr(
    code: &mut Vec<u8>,
    frame: &FramePlan,
    func: &MirFunc,
    vreg: u32,
    scratch: u8,
) -> u8 {
    match frame.reg_plan.locs[vreg as usize] {
        PhysLoc::FloatReg(r) => r,
        PhysLoc::Spill(slot) => {
            let off = frame.spill_base_off + slot * 8;
            match func.vreg_types[vreg as usize] {
                MirType::V128 => emit_sp_ldr_q(code, scratch, off, SCRATCH1),
                MirType::F64 => emit_sp_ldr_f64(code, scratch, off, SCRATCH1),
                _ => emit_sp_ldr_f32(code, scratch, off, SCRATCH1),
            }
            scratch
        }
        PhysLoc::Reg(_) => unreachable!("expected FPR/SIMD reg for float/v128 vreg"),
    }
}

fn dst_fpr(frame: &FramePlan, vreg: u32, scratch: u8) -> u8 {
    match frame.reg_plan.locs[vreg as usize] {
        PhysLoc::FloatReg(r) => r,
        PhysLoc::Spill(_) => scratch,
        PhysLoc::Reg(_) => unreachable!("expected FPR/SIMD reg for float/v128 vreg"),
    }
}

fn store_dst_fpr_if_spilled(
    code: &mut Vec<u8>,
    frame: &FramePlan,
    func: &MirFunc,
    vreg: u32,
    freg: u8,
) {
    if let PhysLoc::Spill(slot) = frame.reg_plan.locs[vreg as usize] {
        let off = frame.spill_base_off + slot * 8;
        match func.vreg_types[vreg as usize] {
            MirType::V128 => emit_sp_str_q(code, freg, off, SCRATCH1),
            MirType::F64 => emit_sp_str_f64(code, freg, off, SCRATCH1),
            _ => emit_sp_str_f32(code, freg, off, SCRATCH1),
        }
    }
}

/// Adjust `sp = sp -/+ bytes` for arbitrary frame sizes (`> 4095` B supported via `sh=1` `imm12 << 12`)
/// without touching any general-purpose scratch register!
fn emit_adjust_sp(code: &mut Vec<u8>, is_sub: bool, mut bytes: u32) {
    let sh1_opc = if is_sub { 0xD140_0000 } else { 0x9140_0000 };
    while bytes >= 4096 {
        let hi = (bytes >> 12).min(4095);
        push_u32(code, sh1_opc | ((hi & 0xFFF) << 10) | (31 << 5) | 31);
        bytes -= hi << 12;
    }
    if bytes > 0 {
        let word = if is_sub {
            enc_sub_imm(true, 31, 31, bytes)
        } else {
            enc_add_imm(true, 31, 31, bytes)
        };
        push_u32(code, word);
    }
}

/// Compute `xD = sp + byte_off` (`rd != 31`) for arbitrary frame offsets (`0 .. 2^32`).
fn emit_add_sp_offset(code: &mut Vec<u8>, rd: u8, byte_off: u32) {
    if byte_off <= 4095 {
        push_u32(code, enc_add_imm(true, rd, 31, byte_off));
    } else if (byte_off >> 12) <= 4095 {
        let hi = byte_off >> 12;
        let lo = byte_off & 0xFFF;
        push_u32(
            code,
            0x9140_0000 | ((hi & 0xFFF) << 10) | (31 << 5) | (rd as u32),
        );
        if lo != 0 {
            push_u32(code, enc_add_imm(true, rd, rd, lo));
        }
    } else {
        emit_load_imm64(code, rd, u64::from(byte_off), true);
        // `add xD, sp, xD, uxtx #0` (`0x8B20_63E0`)
        push_u32(
            code,
            0x8B20_63E0 | ((rd as u32) << 16) | (rd as u32),
        );
    }
}

fn emit_add_base_offset(code: &mut Vec<u8>, rd: u8, rn: u8, byte_off: u32) {
    if rn == 31 {
        emit_add_sp_offset(code, rd, byte_off);
    } else if byte_off <= 4095 {
        push_u32(code, enc_add_imm(true, rd, rn, byte_off));
    } else if (byte_off >> 12) <= 4095 {
        let hi = byte_off >> 12;
        let lo = byte_off & 0xFFF;
        push_u32(
            code,
            0x9140_0000 | ((hi & 0xFFF) << 10) | ((rn as u32) << 5) | (rd as u32),
        );
        if lo != 0 {
            push_u32(code, enc_add_imm(true, rd, rd, lo));
        }
    } else {
        emit_load_imm64(code, rd, u64::from(byte_off), true);
        push_u32(
            code,
            0x8B00_0000 | ((rd as u32) << 16) | ((rn as u32) << 5) | (rd as u32),
        );
    }
}

fn emit_sp_ldr_u64(code: &mut Vec<u8>, rt: u8, byte_off: u32) {
    if byte_off % 8 == 0 && (byte_off / 8) <= 4095 {
        push_u32(code, enc_ldr_u64(rt, 31, byte_off));
    } else {
        emit_add_sp_offset(code, rt, byte_off);
        push_u32(code, enc_ldr_u64(rt, rt, 0));
    }
}

fn emit_sp_str_u64(code: &mut Vec<u8>, rt: u8, byte_off: u32, addr_scratch: u8) {
    if byte_off % 8 == 0 && (byte_off / 8) <= 4095 {
        push_u32(code, enc_str_u64(rt, 31, byte_off));
    } else {
        debug_assert_ne!(rt, addr_scratch);
        emit_add_sp_offset(code, addr_scratch, byte_off);
        push_u32(code, enc_str_u64(rt, addr_scratch, 0));
    }
}

fn emit_ptr_ldr_u64(code: &mut Vec<u8>, rt: u8, rn: u8, byte_off: u32) {
    if byte_off % 8 == 0 && (byte_off / 8) <= 4095 {
        push_u32(code, enc_ldr_u64(rt, rn, byte_off));
    } else {
        debug_assert_ne!(rt, rn);
        emit_add_base_offset(code, rt, rn, byte_off);
        push_u32(code, enc_ldr_u64(rt, rt, 0));
    }
}

fn emit_ptr_str_u64(code: &mut Vec<u8>, rt: u8, rn: u8, byte_off: u32, addr_scratch: u8) {
    if byte_off % 8 == 0 && (byte_off / 8) <= 4095 {
        push_u32(code, enc_str_u64(rt, rn, byte_off));
    } else {
        debug_assert_ne!(rt, addr_scratch);
        debug_assert_ne!(rn, addr_scratch);
        emit_add_base_offset(code, addr_scratch, rn, byte_off);
        push_u32(code, enc_str_u64(rt, addr_scratch, 0));
    }
}

fn emit_sp_ldr_u32(code: &mut Vec<u8>, rt: u8, byte_off: u32) {
    if byte_off % 4 == 0 && (byte_off / 4) <= 4095 {
        push_u32(code, enc_ldr_u32(rt, 31, byte_off));
    } else {
        emit_add_sp_offset(code, rt, byte_off);
        push_u32(code, enc_ldr_u32(rt, rt, 0));
    }
}

fn emit_sp_str_u32(code: &mut Vec<u8>, rt: u8, byte_off: u32, addr_scratch: u8) {
    if byte_off % 4 == 0 && (byte_off / 4) <= 4095 {
        push_u32(code, enc_str_u32(rt, 31, byte_off));
    } else {
        debug_assert_ne!(rt, addr_scratch);
        emit_add_sp_offset(code, addr_scratch, byte_off);
        push_u32(code, enc_str_u32(rt, addr_scratch, 0));
    }
}

fn emit_sp_ldr_f32(code: &mut Vec<u8>, ft: u8, byte_off: u32, addr_scratch: u8) {
    if byte_off % 4 == 0 && (byte_off / 4) <= 4095 {
        push_u32(code, enc_ldr_f32(ft, 31, byte_off));
    } else {
        emit_add_sp_offset(code, addr_scratch, byte_off);
        push_u32(code, enc_ldr_f32(ft, addr_scratch, 0));
    }
}

fn emit_sp_str_f32(code: &mut Vec<u8>, ft: u8, byte_off: u32, addr_scratch: u8) {
    if byte_off % 4 == 0 && (byte_off / 4) <= 4095 {
        push_u32(code, enc_str_f32(ft, 31, byte_off));
    } else {
        emit_add_sp_offset(code, addr_scratch, byte_off);
        push_u32(code, enc_str_f32(ft, addr_scratch, 0));
    }
}

fn emit_sp_ldr_f64(code: &mut Vec<u8>, ft: u8, byte_off: u32, addr_scratch: u8) {
    if byte_off % 8 == 0 && (byte_off / 8) <= 4095 {
        push_u32(code, enc_ldr_f64(ft, 31, byte_off));
    } else {
        emit_add_sp_offset(code, addr_scratch, byte_off);
        push_u32(code, enc_ldr_f64(ft, addr_scratch, 0));
    }
}

fn emit_sp_str_f64(code: &mut Vec<u8>, ft: u8, byte_off: u32, addr_scratch: u8) {
    if byte_off % 8 == 0 && (byte_off / 8) <= 4095 {
        push_u32(code, enc_str_f64(ft, 31, byte_off));
    } else {
        emit_add_sp_offset(code, addr_scratch, byte_off);
        push_u32(code, enc_str_f64(ft, addr_scratch, 0));
    }
}

fn emit_sp_ldr_q(code: &mut Vec<u8>, qt: u8, byte_off: u32, addr_scratch: u8) {
    if byte_off % 16 == 0 && (byte_off / 16) <= 4095 {
        push_u32(code, enc_ldr_q(qt, 31, byte_off));
    } else {
        emit_add_sp_offset(code, addr_scratch, byte_off);
        push_u32(code, enc_ldr_q(qt, addr_scratch, 0));
    }
}

fn emit_sp_str_q(code: &mut Vec<u8>, qt: u8, byte_off: u32, addr_scratch: u8) {
    if byte_off % 16 == 0 && (byte_off / 16) <= 4095 {
        push_u32(code, enc_str_q(qt, 31, byte_off));
    } else {
        emit_add_sp_offset(code, addr_scratch, byte_off);
        push_u32(code, enc_str_q(qt, addr_scratch, 0));
    }
}

#[inline]
fn push_u32(code: &mut Vec<u8>, word: u32) {
    code.extend_from_slice(&word.to_le_bytes());
}

fn emit_load_imm64(code: &mut Vec<u8>, rd: u8, val: u64, is64: bool) {
    if !is64 {
        let v32 = val as u32;
        let inv32 = !v32;
        if (inv32 >> 16) == 0 && (v32 >> 16) != 0 {
            push_u32(code, enc_movn(false, rd, inv32 as u16, 0));
            return;
        }
    } else {
        let inv64 = !val;
        if (inv64 >> 16) == 0 && (val >> 16) != 0 {
            push_u32(code, enc_movn(true, rd, inv64 as u16, 0));
            return;
        }
    }

    let v = if is64 { val } else { val & 0xFFFF_FFFF };
    push_u32(code, enc_movz(is64, rd, (v & 0xFFFF) as u16, 0));
    let max_hw = if is64 { 4 } else { 2 };
    for hw in 1..max_hw {
        let chunk = ((v >> (hw * 16)) & 0xFFFF) as u16;
        if chunk != 0 {
            push_u32(code, enc_movk(is64, rd, chunk, hw as u8));
        }
    }
}

fn emit_shift_imm(code: &mut Vec<u8>, is64: bool, op: MirOp, rd: u8, rn: u8, shift: u32) {
    if shift == 0 {
        if rd != rn {
            push_u32(code, enc_mov_reg(is64, rd, rn));
        }
        return;
    }
    let width = if is64 { 64 } else { 32 };
    let word = match (op, is64) {
        (MirOp::Shl, false) => {
            let immr = (32 - shift) & 31;
            let imms = 31 - shift;
            0x5300_0000 | (immr << 16) | (imms << 10) | ((rn as u32) << 5) | (rd as u32)
        }
        (MirOp::Shl, true) => {
            let immr = (64 - shift) & 63;
            let imms = 63 - shift;
            0xD340_0000 | (immr << 16) | (imms << 10) | ((rn as u32) << 5) | (rd as u32)
        }
        (MirOp::LShr, false) => {
            0x5300_0000 | ((shift & 31) << 16) | (31 << 10) | ((rn as u32) << 5) | (rd as u32)
        }
        (MirOp::LShr, true) => {
            0xD340_0000 | ((shift & 63) << 16) | (63 << 10) | ((rn as u32) << 5) | (rd as u32)
        }
        (MirOp::AShr, false) => {
            0x1300_0000 | ((shift & 31) << 16) | (31 << 10) | ((rn as u32) << 5) | (rd as u32)
        }
        (MirOp::AShr, true) => {
            let _ = width;
            0x9340_0000 | ((shift & 63) << 16) | (63 << 10) | ((rn as u32) << 5) | (rd as u32)
        }
        _ => unreachable!(),
    };
    push_u32(code, word);
}

#[inline]
fn enc_movn(is64: bool, rd: u8, imm16: u16, hw: u8) -> u32 {
    let sf = if is64 { 1u32 << 31 } else { 0 };
    sf | 0x1280_0000 | ((hw as u32) << 21) | ((imm16 as u32) << 5) | (rd as u32)
}

#[inline]
fn enc_movz(is64: bool, rd: u8, imm16: u16, hw: u8) -> u32 {
    let sf = if is64 { 1u32 << 31 } else { 0 };
    sf | 0x5280_0000 | ((hw as u32) << 21) | ((imm16 as u32) << 5) | (rd as u32)
}

#[inline]
fn enc_movk(is64: bool, rd: u8, imm16: u16, hw: u8) -> u32 {
    let sf = if is64 { 1u32 << 31 } else { 0 };
    sf | 0x7280_0000 | ((hw as u32) << 21) | ((imm16 as u32) << 5) | (rd as u32)
}

#[inline]
fn enc_mov_reg(is64: bool, rd: u8, rm: u8) -> u32 {
    let sf = if is64 { 1u32 << 31 } else { 0 };
    sf | 0x2A00_03E0 | ((rm as u32) << 16) | (rd as u32)
}

#[inline]
fn enc_fmov_fp(ty: MirType, fd: u8, fn_reg: u8) -> u32 {
    let ftype = if ty == MirType::F64 { 0x0040_0000 } else { 0 };
    0x1E20_4000 | ftype | ((fn_reg as u32) << 5) | (fd as u32)
}

#[inline]
fn enc_add_imm(is64: bool, rd: u8, rn: u8, imm12: u32) -> u32 {
    let sf = if is64 { 1u32 << 31 } else { 0 };
    sf | 0x1100_0000 | ((imm12 & 0xFFF) << 10) | ((rn as u32) << 5) | (rd as u32)
}

#[inline]
fn enc_sub_imm(is64: bool, rd: u8, rn: u8, imm12: u32) -> u32 {
    let sf = if is64 { 1u32 << 31 } else { 0 };
    sf | 0x5100_0000 | ((imm12 & 0xFFF) << 10) | ((rn as u32) << 5) | (rd as u32)
}

#[inline]
fn enc_stp_u64(rt1: u8, rt2: u8, rn: u8, byte_off: u32) -> u32 {
    debug_assert_eq!(byte_off % 8, 0);
    let imm7 = ((byte_off / 8) as i32) & 0x7F;
    0xA900_0000 | ((imm7 as u32) << 15) | ((rt2 as u32) << 10) | ((rn as u32) << 5) | (rt1 as u32)
}

#[inline]
fn enc_ldp_u64(rt1: u8, rt2: u8, rn: u8, byte_off: u32) -> u32 {
    debug_assert_eq!(byte_off % 8, 0);
    let imm7 = ((byte_off / 8) as i32) & 0x7F;
    0xA940_0000 | ((imm7 as u32) << 15) | ((rt2 as u32) << 10) | ((rn as u32) << 5) | (rt1 as u32)
}

#[inline]
fn enc_ldr_u64(rt: u8, rn: u8, byte_off: u32) -> u32 {
    debug_assert_eq!(byte_off % 8, 0);
    0xF940_0000 | (((byte_off / 8) & 0xFFF) << 10) | ((rn as u32) << 5) | (rt as u32)
}

#[inline]
fn enc_str_u64(rt: u8, rn: u8, byte_off: u32) -> u32 {
    debug_assert_eq!(byte_off % 8, 0);
    0xF900_0000 | (((byte_off / 8) & 0xFFF) << 10) | ((rn as u32) << 5) | (rt as u32)
}

#[inline]
fn enc_ldr_u32(rt: u8, rn: u8, byte_off: u32) -> u32 {
    debug_assert_eq!(byte_off % 4, 0);
    0xB940_0000 | (((byte_off / 4) & 0xFFF) << 10) | ((rn as u32) << 5) | (rt as u32)
}

#[inline]
fn enc_str_u32(rt: u8, rn: u8, byte_off: u32) -> u32 {
    debug_assert_eq!(byte_off % 4, 0);
    0xB900_0000 | (((byte_off / 4) & 0xFFF) << 10) | ((rn as u32) << 5) | (rt as u32)
}

#[inline]
fn enc_ldr_f32(ft: u8, rn: u8, byte_off: u32) -> u32 {
    debug_assert_eq!(byte_off % 4, 0);
    0xBD40_0000 | (((byte_off / 4) & 0xFFF) << 10) | ((rn as u32) << 5) | (ft as u32)
}

#[inline]
fn enc_str_f32(ft: u8, rn: u8, byte_off: u32) -> u32 {
    debug_assert_eq!(byte_off % 4, 0);
    0xBD00_0000 | (((byte_off / 4) & 0xFFF) << 10) | ((rn as u32) << 5) | (ft as u32)
}

#[inline]
fn enc_ldr_f64(ft: u8, rn: u8, byte_off: u32) -> u32 {
    debug_assert_eq!(byte_off % 8, 0);
    0xFD40_0000 | (((byte_off / 8) & 0xFFF) << 10) | ((rn as u32) << 5) | (ft as u32)
}

#[inline]
fn enc_str_f64(ft: u8, rn: u8, byte_off: u32) -> u32 {
    debug_assert_eq!(byte_off % 8, 0);
    0xFD00_0000 | (((byte_off / 8) & 0xFFF) << 10) | ((rn as u32) << 5) | (ft as u32)
}

#[inline]
fn enc_ldr_q(qt: u8, rn: u8, byte_off: u32) -> u32 {
    debug_assert_eq!(byte_off % 16, 0);
    0x3DC0_0000 | (((byte_off / 16) & 0xFFF) << 10) | ((rn as u32) << 5) | (qt as u32)
}

#[inline]
fn enc_str_q(qt: u8, rn: u8, byte_off: u32) -> u32 {
    debug_assert_eq!(byte_off % 16, 0);
    0x3D80_0000 | (((byte_off / 16) & 0xFFF) << 10) | ((rn as u32) << 5) | (qt as u32)
}

#[inline]
fn enc_orr_16b(vd: u8, vn: u8, vm: u8) -> u32 {
    0x4EA0_1C00 | ((vm as u32) << 16) | ((vn as u32) << 5) | (vd as u32)
}

#[inline]
fn neon_imm5(kind: SimdLaneKind, lane: u8) -> u32 {
    match kind.lane_bytes() {
        1 => ((lane as u32) << 1) | 0b00001,
        2 => ((lane as u32) << 2) | 0b00010,
        4 => ((lane as u32) << 3) | 0b00100,
        _ => ((lane as u32) << 4) | 0b01000,
    }
}

#[inline]
fn neon_imm4_src(kind: SimdLaneKind, lane: u8) -> u32 {
    match kind.lane_bytes() {
        1 => lane as u32,
        2 => (lane as u32) << 1,
        4 => (lane as u32) << 2,
        _ => (lane as u32) << 3,
    }
}

#[inline]
fn enc_neon_ins_elem(kind: SimdLaneKind, vd: u8, dst_lane: u8, vn: u8, src_lane: u8) -> u32 {
    let imm5 = neon_imm5(kind, dst_lane);
    let imm4 = neon_imm4_src(kind, src_lane);
    0x6E00_0400 | (imm5 << 16) | (imm4 << 11) | ((vn as u32) << 5) | (vd as u32)
}

#[inline]
fn enc_neon_ins_gpr(kind: SimdLaneKind, vd: u8, dst_lane: u8, rn: u8) -> u32 {
    let imm5 = neon_imm5(kind, dst_lane);
    0x4E00_1C00 | (imm5 << 16) | ((rn as u32) << 5) | (vd as u32)
}

#[inline]
fn enc_neon_umov(kind: SimdLaneKind, rd: u8, vn: u8, lane: u8) -> u32 {
    let imm5 = neon_imm5(kind, lane);
    let q = if kind.lane_bytes() == 8 {
        1u32 << 30
    } else {
        0
    };
    q | 0x0E00_3C00 | (imm5 << 16) | ((vn as u32) << 5) | (rd as u32)
}

#[inline]
fn enc_neon_smov32(kind: SimdLaneKind, rd: u8, vn: u8, lane: u8) -> u32 {
    let imm5 = neon_imm5(kind, lane);
    0x0E00_2C00 | (imm5 << 16) | ((vn as u32) << 5) | (rd as u32)
}

fn emit_aarch64_neon_inst(
    func: &MirFunc,
    inst: MirInst,
    frame: &FramePlan,
    code: &mut Vec<u8>,
) -> Result<(), String> {
    match inst.op {
        MirOp::SimdZero => {
            let vd = dst_fpr(frame, inst.dst, FSCRATCH0);
            // `eor vD.16b, vD.16b, vD.16b`
            push_u32(
                code,
                0x6E20_1C00 | ((vd as u32) << 16) | ((vd as u32) << 5) | (vd as u32),
            );
            store_dst_fpr_if_spilled(code, frame, func, inst.dst, vd);
        }
        MirOp::SimdSplat => {
            let kind = SimdLaneKind::from_u16(inst.aux);
            let vd = dst_fpr(frame, inst.dst, FSCRATCH0);
            let imm5 = neon_imm5(kind, 0);
            if kind.is_float() {
                let fs = load_src_fpr(code, frame, func, inst.src0, FSCRATCH0);
                // `dup vD.<4s|2d>, vS.<s|d>[0]`
                push_u32(code, 0x4E00_0400 | (imm5 << 16) | ((fs as u32) << 5) | (vd as u32));
            } else {
                let rs = load_src_gpr(code, frame, inst.src0, SCRATCH0);
                // `dup vD.<16b|8h|4s|2d>, wS/xS`
                push_u32(code, 0x4E00_0C00 | (imm5 << 16) | ((rs as u32) << 5) | (vd as u32));
            }
            store_dst_fpr_if_spilled(code, frame, func, inst.dst, vd);
        }
        MirOp::SimdExtractLane => {
            let (lane, kind) = unpack_simd_lane_idx(inst.aux);
            let vs = load_src_fpr(code, frame, func, inst.src0, FSCRATCH0);
            if kind.is_float() {
                let fd = dst_fpr(frame, inst.dst, FSCRATCH0);
                if lane == 0 {
                    if fd != vs {
                        push_u32(code, enc_fmov_fp(inst.ty, fd, vs));
                    }
                } else {
                    let imm5 = neon_imm5(kind, lane);
                    // `dup sD/dD, vS.s/d[lane]`
                    push_u32(code, 0x5E00_0400 | (imm5 << 16) | ((vs as u32) << 5) | (fd as u32));
                }
                store_dst_fpr_if_spilled(code, frame, func, inst.dst, fd);
            } else {
                let rd = dst_gpr(frame, inst.dst, SCRATCH0);
                match kind {
                    SimdLaneKind::I8x16 | SimdLaneKind::I16x8 => {
                        push_u32(code, enc_neon_smov32(kind, rd, vs, lane));
                    }
                    _ => {
                        push_u32(code, enc_neon_umov(kind, rd, vs, lane));
                    }
                }
                store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
            }
        }
        MirOp::SimdInsertLane => {
            let (lane, kind) = unpack_simd_lane_idx(inst.aux);
            let vs = load_src_fpr(code, frame, func, inst.src0, FSCRATCH0);
            // Copy `vs` into `VSCRATCH2` first so inserting never clobbers a live `vs` or `scalar`.
            push_u32(code, enc_orr_16b(VSCRATCH2, vs, vs));
            if kind.is_float() {
                let fs = load_src_fpr(code, frame, func, inst.src1, FSCRATCH1);
                push_u32(code, enc_neon_ins_elem(kind, VSCRATCH2, lane, fs, 0));
            } else {
                let rs = load_src_gpr(code, frame, inst.src1, SCRATCH0);
                push_u32(code, enc_neon_ins_gpr(kind, VSCRATCH2, lane, rs));
            }
            let vd = dst_fpr(frame, inst.dst, FSCRATCH0);
            if vd != VSCRATCH2 {
                push_u32(code, enc_orr_16b(vd, VSCRATCH2, VSCRATCH2));
            }
            store_dst_fpr_if_spilled(code, frame, func, inst.dst, vd);
        }
        MirOp::SimdUnary => {
            let (uop, kind) = unpack_simd_unary(inst.aux);
            let vs = load_src_fpr(code, frame, func, inst.src0, FSCRATCH0);
            let sz_bits = kind.neon_size_bits() << 22;
            let fsz = if kind == SimdLaneKind::F64x2 {
                0x0040_0000
            } else {
                0
            };
            match uop {
                SimdUnaryOp::Neg => {
                    let vd = dst_fpr(frame, inst.dst, FSCRATCH0);
                    if kind.is_float() {
                        push_u32(code, 0x6EA0_F800 | fsz | ((vs as u32) << 5) | (vd as u32)); // fneg
                    } else {
                        push_u32(code, 0x6E20_B800 | sz_bits | ((vs as u32) << 5) | (vd as u32)); // neg
                    }
                    store_dst_fpr_if_spilled(code, frame, func, inst.dst, vd);
                }
                SimdUnaryOp::BitNot => {
                    let vd = dst_fpr(frame, inst.dst, FSCRATCH0);
                    push_u32(code, 0x6E20_5800 | ((vs as u32) << 5) | (vd as u32)); // mvn vD.16b, vS.16b
                    store_dst_fpr_if_spilled(code, frame, func, inst.dst, vd);
                }
                SimdUnaryOp::Abs => {
                    let vd = dst_fpr(frame, inst.dst, FSCRATCH0);
                    if kind.is_float() {
                        push_u32(code, 0x4EA0_F800 | fsz | ((vs as u32) << 5) | (vd as u32)); // fabs
                    } else {
                        push_u32(code, 0x4E20_B800 | sz_bits | ((vs as u32) << 5) | (vd as u32)); // abs
                    }
                    store_dst_fpr_if_spilled(code, frame, func, inst.dst, vd);
                }
                SimdUnaryOp::Sqrt => {
                    let vd = dst_fpr(frame, inst.dst, FSCRATCH0);
                    push_u32(code, 0x6EA1_F800 | fsz | ((vs as u32) << 5) | (vd as u32)); // fsqrt
                    store_dst_fpr_if_spilled(code, frame, func, inst.dst, vd);
                }
                SimdUnaryOp::CvtS32ToF32 => {
                    let vd = dst_fpr(frame, inst.dst, FSCRATCH0);
                    push_u32(code, 0x4E21_D800 | ((vs as u32) << 5) | (vd as u32)); // scvtf.4s
                    store_dst_fpr_if_spilled(code, frame, func, inst.dst, vd);
                }
                SimdUnaryOp::CvtU32ToF32 => {
                    let vd = dst_fpr(frame, inst.dst, FSCRATCH0);
                    push_u32(code, 0x6E21_D800 | ((vs as u32) << 5) | (vd as u32)); // ucvtf.4s
                    store_dst_fpr_if_spilled(code, frame, func, inst.dst, vd);
                }
                SimdUnaryOp::CvtF32ToS32 => {
                    let vd = dst_fpr(frame, inst.dst, FSCRATCH0);
                    push_u32(code, 0x4EA1_B800 | ((vs as u32) << 5) | (vd as u32)); // fcvtzs.4s
                    store_dst_fpr_if_spilled(code, frame, func, inst.dst, vd);
                }
                SimdUnaryOp::CvtF32ToU32 => {
                    let vd = dst_fpr(frame, inst.dst, FSCRATCH0);
                    push_u32(code, 0x6EA1_B800 | ((vs as u32) << 5) | (vd as u32)); // fcvtzu.4s
                    store_dst_fpr_if_spilled(code, frame, func, inst.dst, vd);
                }
                SimdUnaryOp::HAddAll => {
                    if kind == SimdLaneKind::F32x4 {
                        let fd = dst_fpr(frame, inst.dst, FSCRATCH0);
                        // `faddp v0.4s, vS.4s, vS.4s` then `faddp sD, v0.2s`
                        push_u32(
                            code,
                            0x6E20_D400
                                | ((vs as u32) << 16)
                                | ((vs as u32) << 5)
                                | (VSCRATCH2 as u32),
                        );
                        push_u32(
                            code,
                            0x7E30_D800 | ((VSCRATCH2 as u32) << 5) | (fd as u32),
                        );
                        store_dst_fpr_if_spilled(code, frame, func, inst.dst, fd);
                    } else if kind == SimdLaneKind::F64x2 {
                        let fd = dst_fpr(frame, inst.dst, FSCRATCH0);
                        // `faddp dD, vS.2d`
                        push_u32(code, 0x7E70_D800 | ((vs as u32) << 5) | (fd as u32));
                        store_dst_fpr_if_spilled(code, frame, func, inst.dst, fd);
                    } else {
                        let rd = dst_gpr(frame, inst.dst, SCRATCH0);
                        if kind.lane_bytes() == 8 {
                            // `addp d0, vS.2d` then `umov xD, v0.d[0]`
                            push_u32(
                                code,
                                0x5EF1_B800 | ((vs as u32) << 5) | (VSCRATCH2 as u32),
                            );
                            push_u32(code, enc_neon_umov(kind, rd, VSCRATCH2, 0));
                        } else {
                            // `addv <b|h|s>0, vS.<16b|8h|4s>` then extract to `wD`
                            push_u32(
                                code,
                                0x4E31_B800 | sz_bits | ((vs as u32) << 5) | (VSCRATCH2 as u32),
                            );
                            match kind {
                                SimdLaneKind::I8x16 | SimdLaneKind::I16x8 => {
                                    push_u32(code, enc_neon_smov32(kind, rd, VSCRATCH2, 0));
                                }
                                _ => {
                                    push_u32(code, enc_neon_umov(kind, rd, VSCRATCH2, 0));
                                }
                            }
                        }
                        store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
                    }
                }
                SimdUnaryOp::MoveMaskPs => {
                    let rd = dst_gpr(frame, inst.dst, SCRATCH0);
                    emit_load_imm64(code, rd, 0, false);
                    for lane in 0..4u8 {
                        push_u32(
                            code,
                            enc_neon_umov(SimdLaneKind::U32x4, SCRATCH1, vs, lane),
                        );
                        emit_shift_imm(code, false, MirOp::LShr, SCRATCH1, SCRATCH1, 31);
                        if lane > 0 {
                            emit_shift_imm(
                                code,
                                false,
                                MirOp::Shl,
                                SCRATCH1,
                                SCRATCH1,
                                lane as u32,
                            );
                        }
                        push_u32(
                            code,
                            0x2A00_0000
                                | ((SCRATCH1 as u32) << 16)
                                | ((rd as u32) << 5)
                                | (rd as u32),
                        );
                    }
                    store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
                }
                SimdUnaryOp::MoveMask8 => {
                    let rd = dst_gpr(frame, inst.dst, SCRATCH0);
                    emit_load_imm64(code, rd, 0, false);
                    for lane in 0..16u8 {
                        push_u32(
                            code,
                            enc_neon_umov(SimdLaneKind::U8x16, SCRATCH1, vs, lane),
                        );
                        emit_shift_imm(code, false, MirOp::LShr, SCRATCH1, SCRATCH1, 7);
                        if lane > 0 {
                            emit_shift_imm(
                                code,
                                false,
                                MirOp::Shl,
                                SCRATCH1,
                                SCRATCH1,
                                lane as u32,
                            );
                        }
                        push_u32(
                            code,
                            0x2A00_0000
                                | ((SCRATCH1 as u32) << 16)
                                | ((rd as u32) << 5)
                                | (rd as u32),
                        );
                    }
                    store_dst_gpr_if_spilled(code, frame, inst.dst, rd);
                }
            }
        }
        MirOp::SimdBinary => {
            let (bop, kind) = unpack_simd_bin(inst.aux);
            let va = load_src_fpr(code, frame, func, inst.src0, FSCRATCH0);
            let vd = dst_fpr(frame, inst.dst, FSCRATCH0);
            let sz_bits = kind.neon_size_bits() << 22;
            let fsz = if kind == SimdLaneKind::F64x2 {
                0x0040_0000
            } else {
                0
            };

            if matches!(bop, SimdBinOp::ShlScalar | SimdBinOp::ShrScalar) {
                let rcnt = load_src_gpr(code, frame, inst.src1, SCRATCH0);
                let imm5 = neon_imm5(kind, 0);
                // Clamp `(uint32_t)wCnt` to `64` so negative or `>= 128` counts never wrap
                // NEON `ushl`/`sshl`'s signed 8-bit lane shift count (`-128..127`), matching SSE2!
                push_u32(code, 0x7101_001F | ((rcnt as u32) << 5)); // cmp wCnt, #64
                push_u32(code, enc_movz(false, SCRATCH1, 64, 0)); // mov w17, #64
                push_u32(
                    code,
                    0x1A80_3000
                        | ((SCRATCH1 as u32) << 16)
                        | ((rcnt as u32) << 5)
                        | (SCRATCH1 as u32), // csel w17, wCnt, w17, lo
                );
                if bop == SimdBinOp::ShlScalar {
                    push_u32(
                        code,
                        0x4E00_0C00 | (imm5 << 16) | ((SCRATCH1 as u32) << 5) | (VSCRATCH2 as u32),
                    );
                    push_u32(
                        code,
                        0x6E20_4400
                            | sz_bits
                            | ((VSCRATCH2 as u32) << 16)
                            | ((va as u32) << 5)
                            | (vd as u32),
                    );
                } else {
                    // `neg w17, w17` -> `dup v0.<T>, w17` -> `sshl` / `ushl`
                    push_u32(
                        code,
                        0x4B00_0000
                            | ((SCRATCH1 as u32) << 16)
                            | (31 << 5)
                            | (SCRATCH1 as u32),
                    );
                    push_u32(
                        code,
                        0x4E00_0C00 | (imm5 << 16) | ((SCRATCH1 as u32) << 5) | (VSCRATCH2 as u32),
                    );
                    let sh_base = if kind.is_unsigned() {
                        0x6E20_4400 // ushl
                    } else {
                        0x4E20_4400 // sshl
                    };
                    push_u32(
                        code,
                        sh_base
                            | sz_bits
                            | ((VSCRATCH2 as u32) << 16)
                            | ((va as u32) << 5)
                            | (vd as u32),
                    );
                }
                store_dst_fpr_if_spilled(code, frame, func, inst.dst, vd);
                return Ok(());
            }

            let vb = load_src_fpr(code, frame, func, inst.src1, FSCRATCH1);
            match bop {
                SimdBinOp::Add => {
                    let base = if kind.is_float() {
                        0x4E20_D400 | fsz
                    } else {
                        0x4E20_8400 | sz_bits
                    };
                    push_u32(
                        code,
                        base | ((vb as u32) << 16) | ((va as u32) << 5) | (vd as u32),
                    );
                }
                SimdBinOp::Sub => {
                    let base = if kind.is_float() {
                        0x4EA0_D400 | fsz
                    } else {
                        0x6E20_8400 | sz_bits
                    };
                    push_u32(
                        code,
                        base | ((vb as u32) << 16) | ((va as u32) << 5) | (vd as u32),
                    );
                }
                SimdBinOp::Mul => {
                    if kind.is_float() {
                        push_u32(
                            code,
                            0x6E20_DC00
                                | fsz
                                | ((vb as u32) << 16)
                                | ((va as u32) << 5)
                                | (vd as u32),
                        );
                    } else if kind.lane_bytes() <= 4 {
                        push_u32(
                            code,
                            0x4E20_9C00
                                | sz_bits
                                | ((vb as u32) << 16)
                                | ((va as u32) << 5)
                                | (vd as u32),
                        );
                    } else {
                        // 64-bit integer `2d` multiply via GPR `mul x16, x16, x17`.
                        for lane in 0..2u8 {
                            push_u32(code, enc_neon_umov(kind, SCRATCH0, va, lane));
                            push_u32(code, enc_neon_umov(kind, SCRATCH1, vb, lane));
                            push_u32(
                                code,
                                0x9B00_7C00
                                    | ((SCRATCH1 as u32) << 16)
                                    | ((SCRATCH0 as u32) << 5)
                                    | (SCRATCH0 as u32),
                            );
                            push_u32(code, enc_neon_ins_gpr(kind, VSCRATCH2, lane, SCRATCH0));
                        }
                        if vd != VSCRATCH2 {
                            push_u32(code, enc_orr_16b(vd, VSCRATCH2, VSCRATCH2));
                        }
                    }
                }
                SimdBinOp::Div => {
                    if kind.is_float() {
                        push_u32(
                            code,
                            0x6E20_FC00
                                | fsz
                                | ((vb as u32) << 16)
                                | ((va as u32) << 5)
                                | (vd as u32),
                        );
                    } else {
                        // Integer vector division lane-by-lane via `sdiv`/`udiv`.
                        let is64_lane = kind.lane_bytes() == 8;
                        let sf = if is64_lane { 1u32 << 31 } else { 0 };
                        let div_opc = if kind.is_unsigned() {
                            0x1AC0_0800
                        } else {
                            0x1AC0_0C00
                        };
                        for lane in 0..kind.lanes() {
                            match kind {
                                SimdLaneKind::I8x16 | SimdLaneKind::I16x8 => {
                                    push_u32(code, enc_neon_smov32(kind, SCRATCH0, va, lane));
                                    push_u32(code, enc_neon_smov32(kind, SCRATCH1, vb, lane));
                                }
                                _ => {
                                    push_u32(code, enc_neon_umov(kind, SCRATCH0, va, lane));
                                    push_u32(code, enc_neon_umov(kind, SCRATCH1, vb, lane));
                                }
                            }
                            push_u32(
                                code,
                                sf | div_opc
                                    | ((SCRATCH1 as u32) << 16)
                                    | ((SCRATCH0 as u32) << 5)
                                    | (SCRATCH0 as u32),
                            );
                            push_u32(code, enc_neon_ins_gpr(kind, VSCRATCH2, lane, SCRATCH0));
                        }
                        if vd != VSCRATCH2 {
                            push_u32(code, enc_orr_16b(vd, VSCRATCH2, VSCRATCH2));
                        }
                    }
                }
                SimdBinOp::And => {
                    push_u32(
                        code,
                        0x4E20_1C00 | ((vb as u32) << 16) | ((va as u32) << 5) | (vd as u32),
                    );
                }
                SimdBinOp::Or => {
                    push_u32(code, enc_orr_16b(vd, va, vb));
                }
                SimdBinOp::Xor => {
                    push_u32(
                        code,
                        0x6E20_1C00 | ((vb as u32) << 16) | ((va as u32) << 5) | (vd as u32),
                    );
                }
                SimdBinOp::AndNot => {
                    // `bic vD.16b, vA.16b, vB.16b` (`vA & ~vB`)
                    push_u32(
                        code,
                        0x4E60_1C00 | ((vb as u32) << 16) | ((va as u32) << 5) | (vd as u32),
                    );
                }
                SimdBinOp::Shl => {
                    push_u32(
                        code,
                        0x6E20_4400
                            | sz_bits
                            | ((vb as u32) << 16)
                            | ((va as u32) << 5)
                            | (vd as u32),
                    );
                }
                SimdBinOp::Shr => {
                    // Negate `vb` into `v0`, then `sshl` (signed) or `ushl` (unsigned).
                    push_u32(
                        code,
                        0x6E20_B800 | sz_bits | ((vb as u32) << 5) | (VSCRATCH2 as u32),
                    );
                    let sh_base = if kind.is_unsigned() {
                        0x6E20_4400
                    } else {
                        0x4E20_4400
                    };
                    push_u32(
                        code,
                        sh_base
                            | sz_bits
                            | ((VSCRATCH2 as u32) << 16)
                            | ((va as u32) << 5)
                            | (vd as u32),
                    );
                }
                SimdBinOp::CmpEq => {
                    let base = if kind.is_float() {
                        0x4E20_E400 | fsz
                    } else {
                        0x6E20_8C00 | sz_bits
                    };
                    push_u32(
                        code,
                        base | ((vb as u32) << 16) | ((va as u32) << 5) | (vd as u32),
                    );
                }
                SimdBinOp::CmpNe => {
                    let base = if kind.is_float() {
                        0x4E20_E400 | fsz
                    } else {
                        0x6E20_8C00 | sz_bits
                    };
                    push_u32(
                        code,
                        base | ((vb as u32) << 16) | ((va as u32) << 5) | (vd as u32),
                    );
                    push_u32(code, 0x6E20_5800 | ((vd as u32) << 5) | (vd as u32)); // mvn vD.16b, vD.16b
                }
                SimdBinOp::CmpGt => {
                    let base = if kind.is_float() {
                        0x6EA0_E400 | fsz
                    } else if kind.is_unsigned() {
                        0x6E20_3400 | sz_bits // cmhi
                    } else {
                        0x4E20_3400 | sz_bits // cmgt
                    };
                    push_u32(
                        code,
                        base | ((vb as u32) << 16) | ((va as u32) << 5) | (vd as u32),
                    );
                }
                SimdBinOp::CmpGe => {
                    let base = if kind.is_float() {
                        0x6E20_E400 | fsz
                    } else if kind.is_unsigned() {
                        0x6E20_3C00 | sz_bits // cmhs
                    } else {
                        0x4E20_3C00 | sz_bits // cmge
                    };
                    push_u32(
                        code,
                        base | ((vb as u32) << 16) | ((va as u32) << 5) | (vd as u32),
                    );
                }
                SimdBinOp::Min | SimdBinOp::Max => {
                    let is_max = bop == SimdBinOp::Max;
                    if kind.is_float() {
                        let base = if is_max { 0x4E20_F400 } else { 0x4EA0_F400 };
                        push_u32(
                            code,
                            base | fsz | ((vb as u32) << 16) | ((va as u32) << 5) | (vd as u32),
                        );
                    } else if kind.lane_bytes() <= 4 {
                        let base = match (is_max, kind.is_unsigned()) {
                            (true, false) => 0x4E20_6400,  // smax
                            (true, true) => 0x6E20_6400,   // umax
                            (false, false) => 0x4E20_6C00, // smin
                            (false, true) => 0x6E20_6C00,  // umin
                        };
                        push_u32(
                            code,
                            base | sz_bits | ((vb as u32) << 16) | ((va as u32) << 5) | (vd as u32),
                        );
                    } else {
                        // 64-bit integer `2d` min/max via `cmgt`/`cmhi` + `bsl`!
                        let cmp_base = if kind.is_unsigned() {
                            0x6E20_3400 | sz_bits
                        } else {
                            0x4E20_3400 | sz_bits
                        };
                        push_u32(
                            code,
                            cmp_base
                                | ((vb as u32) << 16)
                                | ((va as u32) << 5)
                                | (VSCRATCH2 as u32),
                        );
                        let (t_reg, f_reg) = if is_max { (va, vb) } else { (vb, va) };
                        push_u32(
                            code,
                            0x6E60_1C00
                                | ((f_reg as u32) << 16)
                                | ((t_reg as u32) << 5)
                                | (VSCRATCH2 as u32),
                        );
                        if vd != VSCRATCH2 {
                            push_u32(code, enc_orr_16b(vd, VSCRATCH2, VSCRATCH2));
                        }
                    }
                }
                SimdBinOp::QAdd => {
                    let base = if kind.is_unsigned() {
                        0x6E20_0C00 // uqadd
                    } else {
                        0x4E20_0C00 // sqadd
                    };
                    push_u32(
                        code,
                        base | sz_bits | ((vb as u32) << 16) | ((va as u32) << 5) | (vd as u32),
                    );
                }
                SimdBinOp::QSub => {
                    let base = if kind.is_unsigned() {
                        0x6E20_2C00 // uqsub
                    } else {
                        0x4E20_2C00 // sqsub
                    };
                    push_u32(
                        code,
                        base | sz_bits | ((vb as u32) << 16) | ((va as u32) << 5) | (vd as u32),
                    );
                }
                SimdBinOp::PairwiseAdd => {
                    let base = if kind.is_float() {
                        0x6E20_D400 | fsz // faddp
                    } else {
                        0x4E20_BC00 | sz_bits // addp
                    };
                    push_u32(
                        code,
                        base | ((vb as u32) << 16) | ((va as u32) << 5) | (vd as u32),
                    );
                }
                SimdBinOp::ShlScalar | SimdBinOp::ShrScalar => unreachable!(),
            }
            store_dst_fpr_if_spilled(code, frame, func, inst.dst, vd);
        }
        MirOp::SimdShuffle32 => {
            let lanes = unpack_shuffle32(inst.aux);
            let va = load_src_fpr(code, frame, func, inst.src0, FSCRATCH0);
            let vb = load_src_fpr(code, frame, func, inst.src1, FSCRATCH1);
            let vd = dst_fpr(frame, inst.dst, FSCRATCH0);

            if lanes[0] == lanes[1] && lanes[1] == lanes[2] && lanes[2] == lanes[3] {
                let (src_v, l) = if lanes[0] < 4 {
                    (va, lanes[0])
                } else {
                    (vb, lanes[0] - 4)
                };
                let imm5 = neon_imm5(SimdLaneKind::U32x4, l);
                push_u32(
                    code,
                    0x4E00_0400 | (imm5 << 16) | ((src_v as u32) << 5) | (vd as u32),
                );
            } else if lanes == [0, 1, 2, 3] {
                if vd != va {
                    push_u32(code, enc_orr_16b(vd, va, va));
                }
            } else if lanes == [4, 5, 6, 7] {
                if vd != vb {
                    push_u32(code, enc_orr_16b(vd, vb, vb));
                }
            } else if lanes[0] <= 4
                && lanes[1] == lanes[0] + 1
                && lanes[2] == lanes[0] + 2
                && lanes[3] == lanes[0] + 3
            {
                let byte_idx = (lanes[0] * 4) as u32;
                push_u32(
                    code,
                    0x6E00_0000
                        | ((vb as u32) << 16)
                        | ((byte_idx & 0xF) << 11)
                        | ((va as u32) << 5)
                        | (vd as u32),
                );
            } else {
                for (dst_lane, &m) in lanes.iter().enumerate() {
                    let (src_v, src_lane) = if m < 4 { (va, m) } else { (vb, m - 4) };
                    push_u32(
                        code,
                        enc_neon_ins_elem(
                            SimdLaneKind::U32x4,
                            VSCRATCH2,
                            dst_lane as u8,
                            src_v,
                            src_lane,
                        ),
                    );
                }
                if vd != VSCRATCH2 {
                    push_u32(code, enc_orr_16b(vd, VSCRATCH2, VSCRATCH2));
                }
            }
            store_dst_fpr_if_spilled(code, frame, func, inst.dst, vd);
        }
        MirOp::SimdExtBytes => {
            let byte_off = (inst.aux & 0x1F) as u32;
            let va = load_src_fpr(code, frame, func, inst.src0, FSCRATCH0);
            let vb = load_src_fpr(code, frame, func, inst.src1, FSCRATCH1);
            let vd = dst_fpr(frame, inst.dst, FSCRATCH0);
            if byte_off == 0 {
                if vd != va {
                    push_u32(code, enc_orr_16b(vd, va, va));
                }
            } else if byte_off >= 16 {
                if vd != vb {
                    push_u32(code, enc_orr_16b(vd, vb, vb));
                }
            } else {
                push_u32(
                    code,
                    0x6E00_0000
                        | ((vb as u32) << 16)
                        | ((byte_off & 0xF) << 11)
                        | ((va as u32) << 5)
                        | (vd as u32),
                );
            }
            store_dst_fpr_if_spilled(code, frame, func, inst.dst, vd);
        }
        MirOp::SimdTernaryAcc => {
            let (top, kind) = unpack_simd_ternary(inst.aux);
            // `inst.dst` holds the pre-copied 3rd operand (`acc` or `mask`); load via `VSCRATCH2`
            // if spilled so it never collides with `FSCRATCH0`/`FSCRATCH1`!
            let vacc = load_src_fpr(code, frame, func, inst.dst, VSCRATCH2);
            let va = load_src_fpr(code, frame, func, inst.src0, FSCRATCH0);
            let vb = load_src_fpr(code, frame, func, inst.src1, FSCRATCH1);
            let fsz = if kind == SimdLaneKind::F64x2 {
                0x0040_0000
            } else {
                0
            };
            // Ensure accumulator/mask lives in a register that won't clobber `va`/`vb` if `vacc == va` or `vacc == vb`?
            // Note: ARM64 `fmla`, `fmls`, and `bsl` read all 3 source registers (`vD, vN, vM`) simultaneously
            // before writing `vD`, even when `vD == vN` or `vD == vM`!
            let work = if matches!(top, SimdTernaryOp::Blendv8 | SimdTernaryOp::Blendv32 | SimdTernaryOp::Blendv64)
                && (vacc == va || vacc == vb)
            {
                push_u32(code, enc_orr_16b(VSCRATCH3, vacc, vacc));
                VSCRATCH3
            } else {
                vacc
            };
            match top {
                SimdTernaryOp::Fma => {
                    push_u32(
                        code,
                        0x4E20_CC00 | fsz | ((vb as u32) << 16) | ((va as u32) << 5) | (work as u32),
                    );
                }
                SimdTernaryOp::Fms => {
                    push_u32(
                        code,
                        0x4EA0_CC00 | fsz | ((vb as u32) << 16) | ((va as u32) << 5) | (work as u32),
                    );
                }
                SimdTernaryOp::BitSelect => {
                    push_u32(
                        code,
                        0x6E60_1C00 | ((vb as u32) << 16) | ((va as u32) << 5) | (work as u32),
                    );
                }
                SimdTernaryOp::Blendv8 => {
                    // Broadcast byte sign bit across all 8 bits (`sshr vWork.16b, vWork.16b, #7`), then `bsl`!
                    push_u32(code, 0x4F09_0400 | ((work as u32) << 5) | (work as u32));
                    push_u32(
                        code,
                        0x6E60_1C00 | ((vb as u32) << 16) | ((va as u32) << 5) | (work as u32),
                    );
                }
                SimdTernaryOp::Blendv32 => {
                    // Broadcast 32-bit sign bit (`sshr vWork.4s, vWork.4s, #31`), then `bsl`!
                    push_u32(code, 0x4F21_0400 | ((work as u32) << 5) | (work as u32));
                    push_u32(
                        code,
                        0x6E60_1C00 | ((vb as u32) << 16) | ((va as u32) << 5) | (work as u32),
                    );
                }
                SimdTernaryOp::Blendv64 => {
                    // Broadcast 64-bit sign bit (`sshr vWork.2d, vWork.2d, #63`), then `bsl`!
                    push_u32(code, 0x4F41_0400 | ((work as u32) << 5) | (work as u32));
                    push_u32(
                        code,
                        0x6E60_1C00 | ((vb as u32) << 16) | ((va as u32) << 5) | (work as u32),
                    );
                }
            }
            let vd = dst_fpr(frame, inst.dst, VSCRATCH2);
            if vd != work {
                push_u32(code, enc_orr_16b(vd, work, work));
            }
            store_dst_fpr_if_spilled(code, frame, func, inst.dst, vd);
        }
        _ => unreachable!(),
    }
    Ok(())
}
