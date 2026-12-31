//! x86-64 (`EM_X86_64`, System V AMD64 ABI) Native Machine-Code & ELF64 `.o` Backend.
//!
//! Lowers `MirModule` host functions in parallel into per-function `.text.<name>` sections
//! using Pass 5 `(Gen, Kill)` liveness register allocation, SysV argument registers
//! (`rdi, rsi, rdx, rcx, r8, r9`, `xmm0..xmm7`) + native incoming/outgoing stack
//! arguments (`> 6` GPR / `> 8` XMM), `Cmp + BrCond` fusion (`cmp + j<cc>`),
//! fallthrough jump elimination, `call` with `R_X86_64_PLT32`, RIP-relative
//! `.rodata.str1.1` loads with `R_X86_64_PC32`, and optional freestanding `_start`.

use crate::algebra::{ComputeBackend, SequentialBackend};
use crate::c99_ext::BitIntrinsicKind;
use crate::elf_obj::{
    Elf64ObjectBuilder, FuncSection, RelocTarget, TextReloc, EM_X86_64, R_X86_64_GOTPCREL,
    R_X86_64_PC32, R_X86_64_PLT32,
};
use crate::hir::{GlobalSectionKind, SmallStructRetDesc, SymLinkage};
use crate::layout_euler::align_up;
use crate::liveness::{linear_scan_alloc, LivenessResult, PhysLoc, RegAllocPlan};
use crate::mir::{MirCond, MirFunc, MirInst, MirModule, MirOp, MirType, NO_VREG};

const RAX: u8 = 0;
const RCX: u8 = 1;
const RDX: u8 = 2;
const RBX: u8 = 3;
const RSP: u8 = 4;
const RBP: u8 = 5;
const RSI: u8 = 6;
const RDI: u8 = 7;
const R8: u8 = 8;
const R9: u8 = 9;
const R10: u8 = 10; // encoder scratch 0
const R11: u8 = 11; // encoder scratch 1
const R12: u8 = 12;
const R13: u8 = 13;
const R14: u8 = 14;
const R15: u8 = 15;

/// SysV AMD64 integer argument registers. A function returning a class in memory
/// (`MirFunc::has_sret`) receives the hidden result-buffer pointer as MIR parameter `0`, i.e.
/// in `%rdi` with the explicit parameters shifted to `%rsi`..., and returns that pointer through
/// its ordinary `Ret` in `%rax` (§3.2.3), so no special casing is needed in this backend.
const SYSV_INT_ARGS: &[u8] = &[RDI, RSI, RDX, RCX, R8, R9];

const CALLER_GPRS: &[u8] = &[];
const CALLEE_GPRS: &[u8] = &[RBX, R12, R13, R14, R15];
const CALLER_FPRS: &[u8] = &[8, 9, 10, 11, 12, 13];
const CALLEE_FPRS: &[u8] = &[];

const XMM_SCRATCH0: u8 = 14;
const XMM_SCRATCH1: u8 = 15;

/// Emit a valid `EM_X86_64` ELF64 `.o` object file from a host `MirModule`.
pub fn emit_x86_64_elf(module: &MirModule) -> Result<Vec<u8>, String> {
    emit_x86_64_elf_with_options(module, false)
}

/// Emit `EM_X86_64` ELF64 `.o`, optionally appending a freestanding `_start` wrapper.
pub fn emit_x86_64_elf_with_options(
    module: &MirModule,
    emit_freestanding_start: bool,
) -> Result<Vec<u8>, String> {
    emit_x86_64_elf_parallel(module, emit_freestanding_start, &SequentialBackend)
}

/// Parallel multi-function `EM_X86_64` ELF64 `.o` emitter.
pub fn emit_x86_64_elf_parallel<B: ComputeBackend>(
    module: &MirModule,
    emit_freestanding_start: bool,
    backend: &B,
) -> Result<Vec<u8>, String> {
    emit_x86_64_elf_full(module, emit_freestanding_start, false, backend)
}

/// Full `EM_X86_64` ELF64 `.o` emitter with `-fPIC` `R_X86_64_GOTPCREL` & `.data`/`.bss`/`.rodata` support.
pub fn emit_x86_64_elf_full<B: ComputeBackend>(
    module: &MirModule,
    emit_freestanding_start: bool,
    pic: bool,
    backend: &B,
) -> Result<Vec<u8>, String> {
    let mut obj = Elf64ObjectBuilder::new(EM_X86_64);
    for ext in &module.externs {
        obj.externs.push(ext.name.clone());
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
        if g.section != GlobalSectionKind::Extern && g.linkage == SymLinkage::Local {
            local_syms.insert(g.name.as_str());
        }
    }
    if !emit_freestanding_start {
        obj.init_array_funcs = module.init_array_funcs.clone();
    }
    obj.embedded_fatbin = module.embedded_fatbin.clone();

    let mut rodata_str_ids = Vec::with_capacity(module.rodata_strings.len());
    for s in &module.rodata_strings {
        rodata_str_ids.push(obj.add_rodata_cstr(s));
    }

    let sections: Vec<FuncSection> = backend
        .parallel_compile_items(&module.funcs, |_, func| {
            emit_x86_64_function(func, &rodata_str_ids, pic, &local_syms)
        })
        .into_iter()
        .collect::<Result<Vec<_>, String>>()?;

    for fsec in sections {
        obj.push_func(fsec);
    }

    if emit_freestanding_start
        && module.funcs.iter().any(|f| f.name == "main")
        && !module.funcs.iter().any(|f| f.name == "_start")
    {
        let mut code = Vec::with_capacity(24);
        let mut relocs = Vec::with_capacity(1);
        code.extend_from_slice(&[0x31, 0xED]); // xor ebp, ebp
        code.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
        code.push(0xE8); // call main
        let disp_off = code.len() as u64;
        code.extend_from_slice(&0i32.to_le_bytes());
        relocs.push(TextReloc {
            offset: disp_off,
            r_type: R_X86_64_PLT32,
            target: RelocTarget::Symbol("main".to_string()),
            addend: -4,
        });
        code.extend_from_slice(&[0x89, 0xC7]); // mov edi, eax
        code.extend_from_slice(&[0xB8, 60, 0, 0, 0]); // mov eax, 60 (SYS_exit)
        code.extend_from_slice(&[0x0F, 0x05]); // syscall
        obj.push_func(FuncSection {
            name: "_start".to_string(),
            linkage: SymLinkage::Global,
            code,
            relocs,
        });
    }

    Ok(obj.emit_bytes())
}

struct X86JumpFixup {
    disp32_off: usize,
    target_bb: usize,
}

#[derive(Clone, Copy)]
enum X86ParamLoc {
    Gpr(u8),
    Xmm(u8),
    Stack(u32),
    StructGprs { r0: u8, r1: Option<u8> },
}

struct X86Frame {
    reg_plan: RegAllocPlan,
    spill_rbp_base: i32,
    slot_rbp_offs: Vec<i32>,
    sub_rsp_bytes: u32,
}

fn can_fuse_cmp_brcond_x86(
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
    if cmp.op == MirOp::Cmp && func.vreg_types[cmp.src0 as usize].is_float() {
        let c = MirCond::from_u16(cmp.aux);
        if matches!(c, MirCond::Eq | MirCond::Ne) {
            // Preserve IEEE-754 parity-flag NaN handling in `MirOp::Cmp` for `==` / `!=`.
            return false;
        }
    }
    cmp.op == MirOp::Cmp
        && br.op == MirOp::BrCond
        && cmp.dst != NO_VREG
        && br.src0 == cmp.dst
        && !liveness.inst_live_out[idx + 1].contains(cmp.dst as usize)
}

fn count_max_outgoing_stack_args_x86(func: &MirFunc) -> u32 {
    let mut max_stack = 0u32;
    let mut cur_int = 0usize;
    let mut cur_xmm = 0u32;
    let mut cur_stack = 0u32;
    for inst in &func.insts {
        match inst.op {
            MirOp::CallArg => {
                if inst.aux == 0 {
                    cur_int = 0;
                    cur_xmm = 0;
                    cur_stack = 0;
                }
                if inst.ty.is_float() {
                    if cur_xmm < 8 {
                        cur_xmm += 1;
                    } else {
                        cur_stack += 1;
                    }
                } else if cur_int < SYSV_INT_ARGS.len() {
                    cur_int += 1;
                } else {
                    cur_stack += 1;
                }
                max_stack = max_stack.max(cur_stack);
            }
            MirOp::CallArgStruct => {
                if inst.aux == 0 {
                    cur_int = 0;
                    cur_xmm = 0;
                    cur_stack = 0;
                }
                let (sz, _) = inst.call_arg_struct_layout();
                match classify_sysv_struct_arg(sz, cur_int) {
                    SysVStructArg::Gprs(words) => cur_int += words,
                    SysVStructArg::StackWords(words) => cur_stack += words,
                }
                max_stack = max_stack.max(cur_stack);
            }
            MirOp::Call | MirOp::CallIndirect => {
                max_stack = max_stack.max(cur_stack);
                cur_int = 0;
                cur_xmm = 0;
                cur_stack = 0;
            }
            _ => {}
        }
    }
    max_stack
}

/// System V AMD64 placement of one by-value integer-class struct given the next free integer
/// argument register index `int_i`. Shared by the incoming (`ParamStructCopy`) and outgoing
/// (`CallArgStruct`) sides so caller and callee can never disagree.
///
/// NOTE: every struct is classified INTEGER. Structs whose eightbytes are all `float`
/// (class SSE) are therefore passed consistently between gpucc-compiled functions, but not as
/// external SysV C code expects them (`xmm` registers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SysVStructArg {
    /// `<= 16` bytes with enough registers left: `n` consecutive `SYSV_INT_ARGS[int_i..]`.
    Gprs(usize),
    /// `> 16` bytes (class MEMORY) or not enough registers left: `n` by-value stack words
    /// (remaining integer registers stay available to later arguments).
    StackWords(u32),
}

fn emit_x86_small_struct_call_capture(
    code: &mut Vec<u8>,
    frame: &X86Frame,
    inst: MirInst,
) {
    let desc = SmallStructRetDesc::decode_u16(inst.src1 as u16);
    let slot = (inst.src1 >> 16) as usize;
    let disp = frame.slot_rbp_offs[slot];
    let gprs = [RAX, RDX];
    let mut gpr_i = 0usize;
    let mut xmm_i = 0u8;
    if desc.sysv_eb0_sse {
        emit_mov_fp_store(code, true, xmm_i, RBP, disp);
        xmm_i += 1;
    } else {
        emit_mem_store(code, true, gprs[gpr_i], RBP, disp);
        gpr_i += 1;
    }
    if desc.byte_size > 8 {
        if desc.sysv_eb1_sse {
            emit_mov_fp_store(code, true, xmm_i, RBP, disp + 8);
        } else {
            emit_mem_store(code, true, gprs[gpr_i], RBP, disp + 8);
        }
    }
    if inst.dst != NO_VREG {
        let rd = x86_dst_gpr(frame, inst.dst, R10);
        emit_lea_rbp_disp(code, rd, disp);
        x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
    }
}

fn classify_sysv_struct_arg(byte_size: u32, int_i: usize) -> SysVStructArg {
    let words = byte_size.div_ceil(8).max(1) as usize;
    if words <= 2 && int_i + words <= SYSV_INT_ARGS.len() {
        SysVStructArg::Gprs(words)
    } else {
        SysVStructArg::StackWords(words as u32)
    }
}

fn emit_x86_64_function(
    func: &MirFunc,
    rodata_str_ids: &[u32],
    pic: bool,
    local_syms: &std::collections::HashSet<&str>,
) -> Result<FuncSection, String> {
    let raw_liveness = func
        .liveness
        .as_ref()
        .ok_or_else(|| format!("missing Pass 5 liveness on `{}`", func.name))?;

    let mut pruned_liveness = raw_liveness.clone();
    let mut vreg_use_counts = vec![0u32; func.vreg_types.len()];
    for inst in &func.insts {
        let (u_arr, u_len) = inst.inline_uses();
        for &u in &u_arr[..u_len] {
            vreg_use_counts[u as usize] += 1;
        }
    }
    for bb in &func.blocks {
        let s = bb.start_inst as usize;
        let e = s + bb.inst_len as usize;
        let mut idx = s;
        while idx < e {
            if can_fuse_cmp_brcond_x86(func, raw_liveness, idx, e) {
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

    let callee_bytes = (reg_plan.used_callee_saved.len() as u32) * 8;
    let mut cursor = callee_bytes;
    let spill_rbp_base = (cursor + 8) as i32;
    cursor += reg_plan.spill_slots * 8;

    let mut slot_rbp_offs = Vec::with_capacity(func.stack_slots.len());
    for slot in &func.stack_slots {
        cursor += slot.size.max(4);
        cursor = align_up(cursor, slot.align.max(4));
        slot_rbp_offs.push(-(cursor as i32));
    }

    let max_out_stack = count_max_outgoing_stack_args_x86(func);
    let out_args_bytes = align_up(max_out_stack * 8, 16);
    let total_below_rbp = align_up(cursor + out_args_bytes, 16);
    let sub_rsp_bytes = total_below_rbp - callee_bytes;

    let frame = X86Frame {
        reg_plan,
        spill_rbp_base,
        slot_rbp_offs,
        sub_rsp_bytes,
    };

    let mut param_locs: Vec<X86ParamLoc> = Vec::with_capacity(func.param_tys.len());
    let mut int_i = 0usize;
    let mut xmm_i = 0u8;
    let mut stack_m = 0u32;

    for (i, &pty) in func.param_tys.iter().enumerate() {
        if let Some((sz, _al)) = func.param_struct_layouts.get(i).and_then(|x| *x) {
            match classify_sysv_struct_arg(sz, int_i) {
                SysVStructArg::Gprs(words) => {
                    let r0 = SYSV_INT_ARGS[int_i];
                    let r1 = if words == 2 {
                        Some(SYSV_INT_ARGS[int_i + 1])
                    } else {
                        None
                    };
                    int_i += words;
                    param_locs.push(X86ParamLoc::StructGprs { r0, r1 });
                }
                SysVStructArg::StackWords(words) => {
                    param_locs.push(X86ParamLoc::Stack(stack_m));
                    stack_m += words;
                }
            }
        } else if pty.is_float() {
            if xmm_i < 8 {
                param_locs.push(X86ParamLoc::Xmm(xmm_i));
                xmm_i += 1;
            } else {
                param_locs.push(X86ParamLoc::Stack(stack_m));
                stack_m += 1;
            }
        } else if int_i < SYSV_INT_ARGS.len() {
            param_locs.push(X86ParamLoc::Gpr(SYSV_INT_ARGS[int_i]));
            int_i += 1;
        } else {
            param_locs.push(X86ParamLoc::Stack(stack_m));
            stack_m += 1;
        }
    }

    let mut code: Vec<u8> = Vec::with_capacity(func.insts.len() * 8 + 64);
    let mut relocs: Vec<TextReloc> = Vec::new();
    let mut bb_offs = vec![0usize; func.blocks.len()];
    let mut fixups: Vec<X86JumpFixup> = Vec::new();

    // --- Prologue ---
    code.push(0x55); // push rbp
    code.extend_from_slice(&[0x48, 0x89, 0xE5]); // mov rbp, rsp
    for &creg in &frame.reg_plan.used_callee_saved {
        emit_push_reg(&mut code, creg);
    }
    if frame.sub_rsp_bytes > 0 {
        emit_sub_rsp_imm32(&mut code, frame.sub_rsp_bytes);
    }

    let mut call_int_i = 0usize;
    let mut call_xmm_i = 0u8;
    let mut call_stack_m = 0u32;

    for (bb_idx, bb) in func.blocks.iter().enumerate() {
        bb_offs[bb_idx] = code.len();
        let s = bb.start_inst as usize;
        let e = s + bb.inst_len as usize;
        let next_fallthrough_bb = bb_idx + 1;

        let mut idx = s;
        while idx < e {
            // Peephole: Fuse `Cmp + BrCond` directly into `cmp/ucomiss + j<cc> rel32`!
            if can_fuse_cmp_brcond_x86(func, raw_liveness, idx, e) {
                let cmp_inst = func.insts[idx];
                let br_inst = func.insts[idx + 1];
                let setcc_opc = emit_x86_cmp_flags(func, cmp_inst, &frame, &mut code);
                let jcc_opc = setcc_opc - 0x10; // 0x9x SETcc -> 0x8x Jcc rel32!
                let true_bb = br_inst.src1 as usize;
                let false_bb = br_inst.aux as usize;

                if true_bb == next_fallthrough_bb {
                    code.extend_from_slice(&[0x0F, jcc_opc ^ 1]);
                    let disp = code.len();
                    code.extend_from_slice(&0i32.to_le_bytes());
                    fixups.push(X86JumpFixup {
                        disp32_off: disp,
                        target_bb: false_bb,
                    });
                } else if false_bb == next_fallthrough_bb {
                    code.extend_from_slice(&[0x0F, jcc_opc]);
                    let disp = code.len();
                    code.extend_from_slice(&0i32.to_le_bytes());
                    fixups.push(X86JumpFixup {
                        disp32_off: disp,
                        target_bb: true_bb,
                    });
                } else {
                    code.extend_from_slice(&[0x0F, jcc_opc]);
                    let disp_t = code.len();
                    code.extend_from_slice(&0i32.to_le_bytes());
                    fixups.push(X86JumpFixup {
                        disp32_off: disp_t,
                        target_bb: true_bb,
                    });
                    code.push(0xE9);
                    let disp_f = code.len();
                    code.extend_from_slice(&0i32.to_le_bytes());
                    fixups.push(X86JumpFixup {
                        disp32_off: disp_f,
                        target_bb: false_bb,
                    });
                }
                idx += 2;
                continue;
            }

            let inst = func.insts[idx];
            emit_x86_64_inst(
                func,
                inst,
                next_fallthrough_bb,
                &frame,
                &param_locs,
                rodata_str_ids,
                pic,
                local_syms,
                &mut call_int_i,
                &mut call_xmm_i,
                &mut call_stack_m,
                &mut fixups,
                &mut code,
                &mut relocs,
            )?;
            idx += 1;
        }
    }

    // Patch 32-bit relative jump displacements.
    for fx in fixups {
        let target = bb_offs[fx.target_bb] as isize;
        let next_ip = (fx.disp32_off + 4) as isize;
        let rel32 = (target - next_ip) as i32;
        code[fx.disp32_off..fx.disp32_off + 4].copy_from_slice(&rel32.to_le_bytes());
    }

    Ok(FuncSection {
        name: func.name.clone(),
        linkage: func.linkage,
        code,
        relocs,
    })
}

fn emit_x86_cmp_flags(
    func: &MirFunc,
    inst: MirInst,
    frame: &X86Frame,
    code: &mut Vec<u8>,
) -> u8 {
    let cond = MirCond::from_u16(inst.aux);
    let lhs_ty = func.vreg_types[inst.src0 as usize];
    if lhs_ty.is_float() {
        let is_f64 = lhs_ty == MirType::F64;
        let fa = x86_load_fpr(code, frame, func, inst.src0, XMM_SCRATCH0);
        let fb = x86_load_fpr(code, frame, func, inst.src1, XMM_SCRATCH1);
        let emit_ucomi = |c: &mut Vec<u8>, r1: u8, r2: u8| {
            if is_f64 {
                c.push(0x66); // ucomisd
            }
            emit_0f_rr(c, false, 0x2E, r1, r2);
        };
        match cond {
            MirCond::SLt | MirCond::ULt => {
                emit_ucomi(code, fb, fa);
                0x97
            }
            MirCond::SLe | MirCond::ULe => {
                emit_ucomi(code, fb, fa);
                0x93
            }
            MirCond::SGt | MirCond::UGt => {
                emit_ucomi(code, fa, fb);
                0x97
            }
            MirCond::SGe | MirCond::UGe => {
                emit_ucomi(code, fa, fb);
                0x93
            }
            MirCond::Eq => {
                emit_ucomi(code, fa, fb);
                0x94
            }
            MirCond::Ne => {
                emit_ucomi(code, fa, fb);
                0x95
            }
        }
    } else {
        let ra = x86_load_gpr(code, frame, inst.src0, R10);
        let rb = x86_load_gpr(code, frame, inst.src1, R11);
        emit_alu_rr(code, lhs_ty.is_64bit(), 0x39, ra, rb);
        match cond {
            MirCond::Eq => 0x94,
            MirCond::Ne => 0x95,
            MirCond::SLt => 0x9C,
            MirCond::SLe => 0x9E,
            MirCond::SGt => 0x9F,
            MirCond::SGe => 0x9D,
            MirCond::ULt => 0x92,
            MirCond::ULe => 0x96,
            MirCond::UGt => 0x97,
            MirCond::UGe => 0x93,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_x86_64_inst(
    func: &MirFunc,
    inst: MirInst,
    next_fallthrough_bb: usize,
    frame: &X86Frame,
    param_locs: &[X86ParamLoc],
    rodata_str_ids: &[u32],
    pic: bool,
    local_syms: &std::collections::HashSet<&str>,
    call_int_i: &mut usize,
    call_xmm_i: &mut u8,
    call_stack_m: &mut u32,
    fixups: &mut Vec<X86JumpFixup>,
    code: &mut Vec<u8>,
    relocs: &mut Vec<TextReloc>,
) -> Result<(), String> {
    let is64 = inst.ty.is_64bit();

    match inst.op {
        MirOp::Nop => {}
        MirOp::ConstInt => {
            let val = inst.const_int_val();
            let rd = x86_dst_gpr(frame, inst.dst, R10);
            emit_mov_imm(code, is64, rd, val);
            x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::ConstF32 => {
            emit_mov_imm(code, false, R10, inst.src0 as i32 as i64);
            let fd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
            emit_movd_gpr_to_xmm(code, false, fd, R10);
            x86_store_fpr_if_spilled(code, frame, func, inst.dst, fd);
        }
        MirOp::ConstF64 => {
            emit_mov_imm(code, true, R10, inst.const_f64_bits() as i64);
            let fd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
            emit_movd_gpr_to_xmm(code, true, fd, R10);
            x86_store_fpr_if_spilled(code, frame, func, inst.dst, fd);
        }
        MirOp::GlobalAddr => {
            let rd = x86_dst_gpr(frame, inst.dst, R10);
            let rex = 0x48 | (((rd >> 3) & 1) << 2);
            let modrm = ((rd & 7) << 3) | 0b101;
            let str_id = rodata_str_ids[inst.src0 as usize];
            code.extend_from_slice(&[rex, 0x8D, modrm]);
            let disp_off = code.len() as u64;
            code.extend_from_slice(&0i32.to_le_bytes());
            relocs.push(TextReloc {
                offset: disp_off,
                r_type: R_X86_64_PC32,
                target: RelocTarget::RodataString(str_id),
                addend: -4,
            });
            x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::SymbolAddr => {
            let sym = &func.call_symbols[inst.src0 as usize];
            let rd = x86_dst_gpr(frame, inst.dst, R10);
            let rex = 0x48 | (((rd >> 3) & 1) << 2);
            let modrm = ((rd & 7) << 3) | 0b101;
            if pic && !local_syms.contains(sym.as_str()) {
                // `-fPIC`: `movq sym@GOTPCREL(%rip), %rD`
                code.extend_from_slice(&[rex, 0x8B, modrm]);
                let disp_off = code.len() as u64;
                code.extend_from_slice(&0i32.to_le_bytes());
                relocs.push(TextReloc {
                    offset: disp_off,
                    r_type: R_X86_64_GOTPCREL,
                    target: RelocTarget::Symbol(sym.clone()),
                    addend: -4,
                });
            } else {
                code.extend_from_slice(&[rex, 0x8D, modrm]);
                let disp_off = code.len() as u64;
                code.extend_from_slice(&0i32.to_le_bytes());
                relocs.push(TextReloc {
                    offset: disp_off,
                    r_type: R_X86_64_PC32,
                    target: RelocTarget::Symbol(sym.clone()),
                    addend: -4,
                });
            }
            x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::Param => match param_locs[inst.src0 as usize] {
            X86ParamLoc::Xmm(reg) => {
                let fd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                if fd != reg {
                    emit_mov_fp_reg(code, inst.ty == MirType::F64, fd, reg);
                }
                x86_store_fpr_if_spilled(code, frame, func, inst.dst, fd);
            }
            X86ParamLoc::Gpr(reg) => {
                let rd = x86_dst_gpr(frame, inst.dst, R10);
                match inst.ty {
                    MirType::I8 => emit_ext_rr(code, false, 0xBE, rd, reg),
                    MirType::U8 => emit_ext_rr(code, false, 0xB6, rd, reg),
                    MirType::I16 => emit_ext_rr(code, false, 0xBF, rd, reg),
                    MirType::U16 => emit_ext_rr(code, false, 0xB7, rd, reg),
                    _ => {
                        if rd != reg {
                            emit_mov_reg(code, is64, rd, reg);
                        }
                    }
                }
                x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
            }
            X86ParamLoc::Stack(slot_m) => {
                let rbp_disp = 16 + (slot_m as i32) * 8;
                if inst.ty.is_float() {
                    let fd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                    emit_mov_fp_load(code, inst.ty == MirType::F64, fd, RBP, rbp_disp);
                    x86_store_fpr_if_spilled(code, frame, func, inst.dst, fd);
                } else {
                    let rd = x86_dst_gpr(frame, inst.dst, R10);
                    emit_mem_load(code, is64, rd, RBP, rbp_disp);
                    match inst.ty {
                        MirType::I8 => emit_ext_rr(code, false, 0xBE, rd, rd),
                        MirType::U8 => emit_ext_rr(code, false, 0xB6, rd, rd),
                        MirType::I16 => emit_ext_rr(code, false, 0xBF, rd, rd),
                        MirType::U16 => emit_ext_rr(code, false, 0xB7, rd, rd),
                        _ => {}
                    }
                    x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
                }
            }
            X86ParamLoc::StructGprs { .. } => {
                return Err("unexpected struct location on scalar Param".to_string());
            }
        },
        MirOp::ParamStructCopy => {
            let dst_ptr = x86_load_gpr(code, frame, inst.src0, R10);
            let sz = inst.src1;
            match param_locs[inst.aux as usize] {
                X86ParamLoc::StructGprs { r0, r1 } => {
                    emit_mem_store(code, true, r0, dst_ptr, 0);
                    if let Some(reg1) = r1 {
                        emit_mem_store(code, true, reg1, dst_ptr, 8);
                    }
                }
                X86ParamLoc::Stack(slot_m) => {
                    let words = sz.div_ceil(8);
                    for w in 0..words {
                        let rbp_disp = 16 + ((slot_m + w) as i32) * 8;
                        emit_mem_load(code, true, R11, RBP, rbp_disp);
                        emit_mem_store(code, true, R11, dst_ptr, (w as i32) * 8);
                    }
                }
                _ => return Err("invalid param location for ParamStructCopy".to_string()),
            }
        }
        MirOp::StackAddr => {
            let disp = frame.slot_rbp_offs[inst.src0 as usize];
            let rd = x86_dst_gpr(frame, inst.dst, R10);
            emit_lea_rbp_disp(code, rd, disp);
            x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::Copy => {
            if inst.ty.is_float() {
                let is_f64 = inst.ty == MirType::F64;
                let fs = x86_load_fpr(code, frame, func, inst.src0, XMM_SCRATCH0);
                let fd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                if fd != fs {
                    emit_mov_fp_reg(code, is_f64, fd, fs);
                }
                x86_store_fpr_if_spilled(code, frame, func, inst.dst, fd);
            } else {
                let rs = x86_load_gpr(code, frame, inst.src0, R10);
                let rd = x86_dst_gpr(frame, inst.dst, R10);
                if rd != rs {
                    emit_mov_reg(code, is64, rd, rs);
                }
                x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
            }
        }
        MirOp::Add
        | MirOp::Sub
        | MirOp::Mul
        | MirOp::And
        | MirOp::Or
        | MirOp::Xor
        | MirOp::PtrAdd => {
            if inst.ty.is_float() {
                let is_f64 = inst.ty == MirType::F64;
                let fa = x86_load_fpr(code, frame, func, inst.src0, XMM_SCRATCH0);
                let fb = x86_load_fpr(code, frame, func, inst.src1, XMM_SCRATCH1);
                emit_mov_fp_reg(code, is_f64, XMM_SCRATCH0, fa);
                let opc = match inst.op {
                    MirOp::Add => 0x58,
                    MirOp::Sub => 0x5C,
                    MirOp::Mul => 0x59,
                    _ => return Err(format!("unsupported x86_64 float op {:?}", inst.op)),
                };
                emit_sse_fp(code, is_f64, opc, XMM_SCRATCH0, fb);
                let fd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                if fd != XMM_SCRATCH0 {
                    emit_mov_fp_reg(code, is_f64, fd, XMM_SCRATCH0);
                }
                x86_store_fpr_if_spilled(code, frame, func, inst.dst, fd);
            } else {
                let w64 = is64 || inst.op == MirOp::PtrAdd;
                let ra = x86_load_gpr(code, frame, inst.src0, R10);
                let rb = x86_load_gpr(code, frame, inst.src1, R11);
                if ra != R10 {
                    emit_mov_reg(code, w64, R10, ra);
                }
                match inst.op {
                    MirOp::Add | MirOp::PtrAdd => emit_alu_rr(code, w64, 0x01, R10, rb),
                    MirOp::Sub => emit_alu_rr(code, w64, 0x29, R10, rb),
                    MirOp::And => emit_alu_rr(code, w64, 0x21, R10, rb),
                    MirOp::Or => emit_alu_rr(code, w64, 0x09, R10, rb),
                    MirOp::Xor => emit_alu_rr(code, w64, 0x31, R10, rb),
                    MirOp::Mul => emit_imul_rr(code, w64, R10, rb),
                    _ => unreachable!(),
                }
                let rd = x86_dst_gpr(frame, inst.dst, R10);
                if rd != R10 {
                    emit_mov_reg(code, w64, rd, R10);
                }
                x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
            }
        }
        MirOp::SDiv | MirOp::UDiv | MirOp::SRem | MirOp::URem => {
            if inst.ty.is_float() {
                let is_f64 = inst.ty == MirType::F64;
                let fa = x86_load_fpr(code, frame, func, inst.src0, XMM_SCRATCH0);
                let fb = x86_load_fpr(code, frame, func, inst.src1, XMM_SCRATCH1);
                emit_mov_fp_reg(code, is_f64, XMM_SCRATCH0, fa);
                emit_sse_fp(code, is_f64, 0x5E, XMM_SCRATCH0, fb);
                let fd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                if fd != XMM_SCRATCH0 {
                    emit_mov_fp_reg(code, is_f64, fd, XMM_SCRATCH0);
                }
                x86_store_fpr_if_spilled(code, frame, func, inst.dst, fd);
            } else {
                let ra = x86_load_gpr(code, frame, inst.src0, R10);
                let rb = x86_load_gpr(code, frame, inst.src1, R11);
                emit_mov_reg(code, is64, RAX, ra);
                if rb != R11 {
                    emit_mov_reg(code, is64, R11, rb);
                }
                let is_signed = matches!(inst.op, MirOp::SDiv | MirOp::SRem);
                if is_signed {
                    if is64 {
                        code.extend_from_slice(&[0x48, 0x99]);
                    } else {
                        code.push(0x99);
                    }
                    emit_unary_rm(code, is64, 0xF7, 7, R11);
                } else {
                    emit_alu_rr(code, false, 0x31, RDX, RDX);
                    emit_unary_rm(code, is64, 0xF7, 6, R11);
                }
                let res_reg = if matches!(inst.op, MirOp::SRem | MirOp::URem) {
                    RDX
                } else {
                    RAX
                };
                let rd = x86_dst_gpr(frame, inst.dst, R10);
                emit_mov_reg(code, is64, rd, res_reg);
                x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
            }
        }
        MirOp::Shl | MirOp::AShr | MirOp::LShr => {
            let ra = x86_load_gpr(code, frame, inst.src0, R10);
            let rb = x86_load_gpr(code, frame, inst.src1, R11);
            if ra != R10 {
                emit_mov_reg(code, is64, R10, ra);
            }
            emit_mov_reg(code, false, RCX, rb);
            let subop = match inst.op {
                MirOp::Shl => 4,
                MirOp::LShr => 5,
                MirOp::AShr => 7,
                _ => unreachable!(),
            };
            emit_unary_rm(code, is64, 0xD3, subop, R10);
            let rd = x86_dst_gpr(frame, inst.dst, R10);
            if rd != R10 {
                emit_mov_reg(code, is64, rd, R10);
            }
            x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::Neg | MirOp::BitNot => {
            if inst.ty.is_float() {
                let is_f64 = inst.ty == MirType::F64;
                let fs = x86_load_fpr(code, frame, func, inst.src0, XMM_SCRATCH0);
                if is_f64 {
                    emit_mov_imm(code, true, R10, 0x8000_0000_0000_0000u64 as i64);
                    emit_movd_gpr_to_xmm(code, true, XMM_SCRATCH1, R10);
                    emit_mov_fp_reg(code, true, XMM_SCRATCH0, fs);
                    code.push(0x66);
                    emit_0f_rr(code, false, 0x57, XMM_SCRATCH0, XMM_SCRATCH1); // xorpd
                } else {
                    emit_mov_imm(code, false, R10, 0x8000_0000u32 as i32 as i64);
                    emit_movd_gpr_to_xmm(code, false, XMM_SCRATCH1, R10);
                    emit_mov_fp_reg(code, false, XMM_SCRATCH0, fs);
                    emit_0f_rr(code, false, 0x57, XMM_SCRATCH0, XMM_SCRATCH1); // xorps
                }
                let fd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                if fd != XMM_SCRATCH0 {
                    emit_mov_fp_reg(code, is_f64, fd, XMM_SCRATCH0);
                }
                x86_store_fpr_if_spilled(code, frame, func, inst.dst, fd);
            } else {
                let rs = x86_load_gpr(code, frame, inst.src0, R10);
                if rs != R10 {
                    emit_mov_reg(code, is64, R10, rs);
                }
                let subop = if inst.op == MirOp::Neg { 3 } else { 2 };
                emit_unary_rm(code, is64, 0xF7, subop, R10);
                let rd = x86_dst_gpr(frame, inst.dst, R10);
                if rd != R10 {
                    emit_mov_reg(code, is64, rd, R10);
                }
                x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
            }
        }
        MirOp::SExt8 => {
            let rs = x86_load_gpr(code, frame, inst.src0, R10);
            let rd = x86_dst_gpr(frame, inst.dst, R10);
            emit_ext_rr(code, is64, 0xBE, rd, rs);
            x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::ZExt8 => {
            let rs = x86_load_gpr(code, frame, inst.src0, R10);
            let rd = x86_dst_gpr(frame, inst.dst, R10);
            emit_ext_rr(code, false, 0xB6, rd, rs); // movzbl zero-extends to 64 bits too
            x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::SExt16 => {
            let rs = x86_load_gpr(code, frame, inst.src0, R10);
            let rd = x86_dst_gpr(frame, inst.dst, R10);
            emit_ext_rr(code, is64, 0xBF, rd, rs); // movswl / movswq
            x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::ZExt16 => {
            let rs = x86_load_gpr(code, frame, inst.src0, R10);
            let rd = x86_dst_gpr(frame, inst.dst, R10);
            emit_ext_rr(code, false, 0xB7, rd, rs); // movzwl
            x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::SExt32To64 => {
            let rs = x86_load_gpr(code, frame, inst.src0, R10);
            let rd = x86_dst_gpr(frame, inst.dst, R10);
            let rex = 0x48 | (((rd >> 3) & 1) << 2) | ((rs >> 3) & 1);
            let modrm = 0xC0 | ((rd & 7) << 3) | (rs & 7);
            code.extend_from_slice(&[rex, 0x63, modrm]);
            x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::ZExt32To64 | MirOp::Trunc64To32 => {
            let rs = x86_load_gpr(code, frame, inst.src0, R10);
            let rd = x86_dst_gpr(frame, inst.dst, R10);
            if rd != rs || inst.op == MirOp::ZExt32To64 {
                emit_mov_reg(code, false, rd, rs);
            }
            x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::SIToF32 | MirOp::SIToF64 => {
            let is_f64 = inst.op == MirOp::SIToF64;
            let src_ty = func.vreg_types[inst.src0 as usize];
            let rs = x86_load_gpr(code, frame, inst.src0, R10);
            let fd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
            code.push(if is_f64 { 0xF2 } else { 0xF3 });
            emit_0f_rr(code, src_ty.is_64bit(), 0x2A, fd, rs);
            x86_store_fpr_if_spilled(code, frame, func, inst.dst, fd);
        }
        MirOp::UIToF32 | MirOp::UIToF64 => {
            let is_f64 = inst.op == MirOp::UIToF64;
            let src_ty = func.vreg_types[inst.src0 as usize];
            let rs = x86_load_gpr(code, frame, inst.src0, R10);
            let fd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
            if !src_ty.is_64bit() {
                // Zero-extend 32-bit unsigned into 64-bit R10, then signed 64-bit `cvtsi2s{s,d}q`!
                emit_mov_reg(code, false, R10, rs);
                code.push(if is_f64 { 0xF2 } else { 0xF3 });
                emit_0f_rr(code, true, 0x2A, fd, R10);
            } else {
                if rs != R10 {
                    emit_mov_reg(code, true, R10, rs);
                }
                emit_alu_rr(code, true, 0x85, R10, R10); // testq %r10, %r10
                code.push(0x78); // js high_bit
                let js_disp_idx = code.len();
                code.push(0);
                code.push(if is_f64 { 0xF2 } else { 0xF3 });
                emit_0f_rr(code, true, 0x2A, fd, R10);
                code.push(0xEB); // jmp done
                let jmp_disp_idx = code.len();
                code.push(0);
                let high_bit_off = code.len();
                code[js_disp_idx] = (high_bit_off - (js_disp_idx + 1)) as u8;
                // `(r >> 1) | (r & 1)` -> cvtsi2s{s,d}q -> double result!
                emit_mov_reg(code, true, R11, R10);
                code.extend_from_slice(&[0x49, 0xD1, 0xEB]); // shrq $1, %r11
                code.extend_from_slice(&[0x41, 0x83, 0xE2, 0x01]); // andl $1, %r10d
                emit_alu_rr(code, true, 0x09, R10, R11); // orq %r11, %r10
                code.push(if is_f64 { 0xF2 } else { 0xF3 });
                emit_0f_rr(code, true, 0x2A, fd, R10);
                emit_sse_fp(code, is_f64, 0x58, fd, fd); // addss/addsd fd, fd
                let done_off = code.len();
                code[jmp_disp_idx] = (done_off - (jmp_disp_idx + 1)) as u8;
            }
            x86_store_fpr_if_spilled(code, frame, func, inst.dst, fd);
        }
        MirOp::F32ToSI | MirOp::F64ToSI | MirOp::F32ToUI | MirOp::F64ToUI => {
            let is_f64 = matches!(inst.op, MirOp::F64ToSI | MirOp::F64ToUI);
            let is_u = matches!(inst.op, MirOp::F32ToUI | MirOp::F64ToUI);
            let fs = x86_load_fpr(code, frame, func, inst.src0, XMM_SCRATCH0);
            let rd = x86_dst_gpr(frame, inst.dst, R10);
            if is64 && is_u {
                // `(uint64_t)fp`: x86-64 has no unsigned conversion below AVX-512, and the signed
                // `cvtts{s,d}2siq` returns the "integer indefinite" 0x8000_0000_0000_0000 for every
                // input >= 2^63. Convert in two ranges, exactly like `gcc -O2`:
                //     r = cvtt(x);  if (r < 0) r = cvtt(x - 2^63) ^ (1 << 63);
                code.push(if is_f64 { 0xF2 } else { 0xF3 });
                emit_0f_rr(code, true, 0x2C, R10, fs); // cvtts{s,d}2siq fs, %r10
                emit_alu_rr(code, true, 0x85, R10, R10); // testq %r10, %r10
                code.push(0x79); // jns done   (0 <= x < 2^63: already exact)
                let jns_disp_idx = code.len();
                code.push(0);
                // xmm15 = -2^63 (exactly representable), then xmm15 += x  ==>  x - 2^63 (exact).
                if is_f64 {
                    emit_mov_imm(code, true, R11, 0xC3E0_0000_0000_0000_u64 as i64);
                    emit_movd_gpr_to_xmm(code, true, XMM_SCRATCH1, R11);
                } else {
                    emit_mov_imm(code, false, R11, 0xDF00_0000_u32 as i64);
                    emit_movd_gpr_to_xmm(code, false, XMM_SCRATCH1, R11);
                }
                emit_sse_fp(code, is_f64, 0x58, XMM_SCRATCH1, fs); // adds{s,d} fs, %xmm15
                code.push(if is_f64 { 0xF2 } else { 0xF3 });
                emit_0f_rr(code, true, 0x2C, R10, XMM_SCRATCH1); // cvtts{s,d}2siq %xmm15, %r10
                code.extend_from_slice(&[0x49, 0x0F, 0xBA, 0xFA, 0x3F]); // btcq $63, %r10
                let done_off = code.len();
                code[jns_disp_idx] = (done_off - (jns_disp_idx + 1)) as u8;
                if rd != R10 {
                    emit_mov_reg(code, true, rd, R10);
                }
            } else {
                // For 32-bit unsigned (`uint32_t`), use 64-bit `cvtts{s,d}2siq` so `2^31..2^32-1` doesn't overflow!
                let cvt64 = is64 || is_u;
                code.push(if is_f64 { 0xF2 } else { 0xF3 });
                emit_0f_rr(code, cvt64, 0x2C, rd, fs);
                if !is64 && is_u {
                    emit_mov_reg(code, false, rd, rd); // zero upper 32 bits
                }
            }
            x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::F32ToF64 => {
            let fs = x86_load_fpr(code, frame, func, inst.src0, XMM_SCRATCH0);
            let fd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
            code.push(0xF3);
            emit_0f_rr(code, false, 0x5A, fd, fs); // cvtss2sd
            x86_store_fpr_if_spilled(code, frame, func, inst.dst, fd);
        }
        MirOp::F64ToF32 => {
            let fs = x86_load_fpr(code, frame, func, inst.src0, XMM_SCRATCH0);
            let fd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
            code.push(0xF2);
            emit_0f_rr(code, false, 0x5A, fd, fs); // cvtsd2ss
            x86_store_fpr_if_spilled(code, frame, func, inst.dst, fd);
        }
        MirOp::BitIntrinsic => {
            let rs = x86_load_gpr(code, frame, inst.src0, R10);
            let rd = x86_dst_gpr(frame, inst.dst, R10);
            match BitIntrinsicKind::from_u16(inst.aux) {
                BitIntrinsicKind::Clz32 => {
                    emit_0f_rr(code, false, 0xBD, R10, rs); // bsrl rs, r10d
                    code.extend_from_slice(&[0x41, 0x83, 0xF2, 0x1F]); // xorl $31, %r10d
                    if rd != R10 {
                        emit_mov_reg(code, false, rd, R10);
                    }
                }
                BitIntrinsicKind::Clz64 => {
                    emit_0f_rr(code, true, 0xBD, R10, rs); // bsrq rs, r10
                    code.extend_from_slice(&[0x49, 0x83, 0xF2, 0x3F]); // xorq $63, %r10
                    if rd != R10 {
                        emit_mov_reg(code, false, rd, R10);
                    }
                }
                BitIntrinsicKind::Ctz32 => {
                    emit_0f_rr(code, false, 0xBC, rd, rs); // bsfl rs, rd
                }
                BitIntrinsicKind::Ctz64 => {
                    emit_0f_rr(code, true, 0xBC, R10, rs); // bsfq rs, r10
                    if rd != R10 {
                        emit_mov_reg(code, false, rd, R10);
                    }
                }
                BitIntrinsicKind::Popcnt32 => {
                    code.push(0xF3);
                    emit_0f_rr(code, false, 0xB8, rd, rs); // popcntl
                }
                BitIntrinsicKind::Popcnt64 => {
                    code.push(0xF3);
                    emit_0f_rr(code, true, 0xB8, R10, rs); // popcntq
                    if rd != R10 {
                        emit_mov_reg(code, false, rd, R10);
                    }
                }
                BitIntrinsicKind::Bswap32 => {
                    if rd != rs {
                        emit_mov_reg(code, false, rd, rs);
                    }
                    if rd >= 8 {
                        code.push(0x41);
                    }
                    code.extend_from_slice(&[0x0F, 0xC8 + (rd & 7)]);
                }
                BitIntrinsicKind::Bswap64 => {
                    if rd != rs {
                        emit_mov_reg(code, true, rd, rs);
                    }
                    code.extend_from_slice(&[0x48 | ((rd >> 3) & 1), 0x0F, 0xC8 + (rd & 7)]);
                }
            }
            x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::Cmp => {
            let lhs_is_fp = func.vreg_types[inst.src0 as usize].is_float();
            let cond = MirCond::from_u16(inst.aux);
            let setcc_opc = emit_x86_cmp_flags(func, inst, frame, code);
            code.extend_from_slice(&[0x0F, setcc_opc, 0xC0]); // setcc %al
            if lhs_is_fp && cond == MirCond::Eq {
                code.extend_from_slice(&[0x0F, 0x9B, 0xC1]); // setnp %cl
                code.extend_from_slice(&[0x20, 0xC8]); // andb %cl, %al
            } else if lhs_is_fp && cond == MirCond::Ne {
                code.extend_from_slice(&[0x0F, 0x9A, 0xC1]); // setp %cl
                code.extend_from_slice(&[0x08, 0xC8]); // orb %cl, %al
            }
            code.extend_from_slice(&[0x0F, 0xB6, 0xC0]); // movzbl %al, %eax
            let rd = x86_dst_gpr(frame, inst.dst, R10);
            emit_mov_reg(code, false, rd, RAX);
            x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::Load | MirOp::AtomicLoad => {
            let rptr = x86_load_gpr(code, frame, inst.src0, R10);
            if inst.ty.is_float() {
                let fd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                emit_mov_fp_load(code, inst.ty == MirType::F64, fd, rptr, 0);
                x86_store_fpr_if_spilled(code, frame, func, inst.dst, fd);
            } else {
                let rd = x86_dst_gpr(frame, inst.dst, R11);
                match inst.ty {
                    MirType::I8 => emit_ext_mem_load(code, 0xBE, rd, rptr),
                    MirType::U8 => emit_ext_mem_load(code, 0xB6, rd, rptr),
                    MirType::I16 => emit_ext_mem_load(code, 0xBF, rd, rptr),
                    MirType::U16 => emit_ext_mem_load(code, 0xB7, rd, rptr),
                    MirType::I32 | MirType::U32 => emit_mem_load(code, false, rd, rptr, 0),
                    _ => emit_mem_load(code, true, rd, rptr, 0),
                }
                x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
            }
        }
        MirOp::Store | MirOp::AtomicStore => {
            let rptr = x86_load_gpr(code, frame, inst.src0, R10);
            if inst.ty.is_float() {
                let fs = x86_load_fpr(code, frame, func, inst.src1, XMM_SCRATCH0);
                emit_mov_fp_store(code, inst.ty == MirType::F64, fs, rptr, 0);
            } else {
                let rv = x86_load_gpr(code, frame, inst.src1, R11);
                match inst.ty {
                    MirType::I8 | MirType::U8 => emit_mem_store_byte(code, rv, rptr),
                    MirType::I16 | MirType::U16 => emit_mem_store_half(code, rv, rptr),
                    MirType::I32 | MirType::U32 => emit_mem_store(code, false, rv, rptr, 0),
                    _ => emit_mem_store(code, true, rv, rptr, 0),
                }
                if inst.op == MirOp::AtomicStore {
                    code.extend_from_slice(&[0x0F, 0xAE, 0xF0]); // mfence
                }
            }
        }
        MirOp::AtomicFetchAdd => {
            let rptr = x86_load_gpr(code, frame, inst.src0, R10);
            let rv = x86_load_gpr(code, frame, inst.src1, R11);
            if rv != R11 {
                emit_mov_reg(code, is64, R11, rv);
            }
            code.push(0xF0); // lock prefix
            if matches!(inst.ty, MirType::I8 | MirType::U8) {
                let r = ((R11 >> 3) & 1) << 2;
                let b = (rptr >> 3) & 1;
                code.extend_from_slice(&[0x40 | r | b, 0x0F, 0xC0]);
                emit_mem_modrm(code, R11, rptr, 0);
            } else {
                if matches!(inst.ty, MirType::I16 | MirType::U16) {
                    code.push(0x66);
                }
                emit_rex(code, is64, R11, rptr);
                code.extend_from_slice(&[0x0F, 0xC1]); // xadd
                emit_mem_modrm(code, R11, rptr, 0);
            }
            let rd = x86_dst_gpr(frame, inst.dst, R10);
            if rd != R11 {
                emit_mov_reg(code, is64, rd, R11);
            }
            x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::Fence => {
            code.extend_from_slice(&[0x0F, 0xAE, 0xF0]); // mfence
        }
        MirOp::CallArg => {
            if inst.aux == 0 {
                *call_int_i = 0;
                *call_xmm_i = 0;
                *call_stack_m = 0;
            }
            if inst.ty.is_float() {
                let is_f64 = inst.ty == MirType::F64;
                let fs = x86_load_fpr(code, frame, func, inst.src0, XMM_SCRATCH0);
                if *call_xmm_i < 8 {
                    let dst_xmm = *call_xmm_i;
                    *call_xmm_i += 1;
                    if fs != dst_xmm {
                        emit_mov_fp_reg(code, is_f64, dst_xmm, fs);
                    }
                } else {
                    let sp_disp = (*call_stack_m as i32) * 8;
                    *call_stack_m += 1;
                    emit_mov_fp_store(code, is_f64, fs, RSP, sp_disp);
                }
            } else {
                let rs = x86_load_gpr(code, frame, inst.src0, R10);
                if *call_int_i < SYSV_INT_ARGS.len() {
                    let dst_reg = SYSV_INT_ARGS[*call_int_i];
                    *call_int_i += 1;
                    if rs != dst_reg {
                        emit_mov_reg(code, inst.ty.is_64bit(), dst_reg, rs);
                    }
                } else {
                    let sp_disp = (*call_stack_m as i32) * 8;
                    *call_stack_m += 1;
                    emit_mem_store(code, inst.ty.is_64bit(), rs, RSP, sp_disp);
                }
            }
        }
        MirOp::CallArgStruct => {
            if inst.aux == 0 {
                *call_int_i = 0;
                *call_xmm_i = 0;
                *call_stack_m = 0;
            }
            // `src0` addresses a caller-owned copy padded to whole zero-filled 8-byte words, so
            // full 64-bit loads below never read past the struct. SysV argument registers are
            // never allocated to vregs, so loading them one by one cannot clobber `src_ptr`.
            let (sz, _al) = inst.call_arg_struct_layout();
            let src_ptr = x86_load_gpr(code, frame, inst.src0, R10);
            match classify_sysv_struct_arg(sz, *call_int_i) {
                SysVStructArg::Gprs(words) => {
                    for w in 0..words {
                        let dst_reg = SYSV_INT_ARGS[*call_int_i + w];
                        emit_mem_load(code, true, dst_reg, src_ptr, (w as i32) * 8);
                    }
                    *call_int_i += words;
                }
                SysVStructArg::StackWords(words) => {
                    for w in 0..words {
                        let sp_disp = ((*call_stack_m + w) as i32) * 8;
                        emit_mem_load(code, true, R11, src_ptr, (w as i32) * 8);
                        emit_mem_store(code, true, R11, RSP, sp_disp);
                    }
                    *call_stack_m += words;
                }
            }
        }
        MirOp::Call => {
            let al_xmm = *call_xmm_i;
            *call_int_i = 0;
            *call_xmm_i = 0;
            *call_stack_m = 0;
            emit_mov_imm(code, false, RAX, al_xmm as i64);
            let callee = &func.call_symbols[inst.src0 as usize];
            code.push(0xE8);
            let disp_off = code.len() as u64;
            code.extend_from_slice(&0i32.to_le_bytes());
            relocs.push(TextReloc {
                offset: disp_off,
                r_type: R_X86_64_PLT32,
                target: RelocTarget::Symbol(callee.clone()),
                addend: -4,
            });
            if inst.src1 != 0 {
                emit_x86_small_struct_call_capture(code, frame, inst);
            } else if inst.dst != NO_VREG {
                if inst.ty.is_float() {
                    let fd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                    if fd != 0 {
                        emit_mov_fp_reg(code, inst.ty == MirType::F64, fd, 0);
                    }
                    x86_store_fpr_if_spilled(code, frame, func, inst.dst, fd);
                } else {
                    let rd = x86_dst_gpr(frame, inst.dst, R10);
                    if rd != RAX {
                        emit_mov_reg(code, is64, rd, RAX);
                    }
                    x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
                }
            }
        }
        MirOp::CallIndirect => {
            let al_xmm = *call_xmm_i;
            *call_int_i = 0;
            *call_xmm_i = 0;
            *call_stack_m = 0;
            let rfn = x86_load_gpr(code, frame, inst.src0, R10);
            emit_mov_imm(code, false, RAX, al_xmm as i64);
            if rfn >= 8 {
                code.push(0x41);
            }
            code.extend_from_slice(&[0xFF, 0xD0 | (rfn & 7)]); // call *%rFn
            if inst.src1 != 0 {
                emit_x86_small_struct_call_capture(code, frame, inst);
            } else if inst.dst != NO_VREG {
                if inst.ty.is_float() {
                    let fd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                    if fd != 0 {
                        emit_mov_fp_reg(code, inst.ty == MirType::F64, fd, 0);
                    }
                    x86_store_fpr_if_spilled(code, frame, func, inst.dst, fd);
                } else {
                    let rd = x86_dst_gpr(frame, inst.dst, R10);
                    if rd != RAX {
                        emit_mov_reg(code, is64, rd, RAX);
                    }
                    x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
                }
            }
        }
        MirOp::Br => {
            let target_bb = inst.src0 as usize;
            // Peephole: elide redundant jump to immediately following basic block!
            if target_bb != next_fallthrough_bb {
                code.push(0xE9);
                let disp_off = code.len();
                code.extend_from_slice(&0i32.to_le_bytes());
                fixups.push(X86JumpFixup {
                    disp32_off: disp_off,
                    target_bb,
                });
            }
        }
        MirOp::BrCond => {
            let rc = x86_load_gpr(code, frame, inst.src0, R10);
            emit_alu_rr(code, false, 0x85, rc, rc);
            let true_bb = inst.src1 as usize;
            let false_bb = inst.aux as usize;
            if true_bb == next_fallthrough_bb {
                code.extend_from_slice(&[0x0F, 0x84]); // jz false_bb
                let disp = code.len();
                code.extend_from_slice(&0i32.to_le_bytes());
                fixups.push(X86JumpFixup {
                    disp32_off: disp,
                    target_bb: false_bb,
                });
            } else if false_bb == next_fallthrough_bb {
                code.extend_from_slice(&[0x0F, 0x85]); // jnz true_bb
                let disp = code.len();
                code.extend_from_slice(&0i32.to_le_bytes());
                fixups.push(X86JumpFixup {
                    disp32_off: disp,
                    target_bb: true_bb,
                });
            } else {
                code.extend_from_slice(&[0x0F, 0x85]);
                let disp_true = code.len();
                code.extend_from_slice(&0i32.to_le_bytes());
                fixups.push(X86JumpFixup {
                    disp32_off: disp_true,
                    target_bb: true_bb,
                });
                code.push(0xE9);
                let disp_false = code.len();
                code.extend_from_slice(&0i32.to_le_bytes());
                fixups.push(X86JumpFixup {
                    disp32_off: disp_false,
                    target_bb: false_bb,
                });
            }
        }
        MirOp::Ret => {
            if inst.src1 != 0 {
                let desc = SmallStructRetDesc::decode_u16(inst.src1 as u16);
                let src_ptr = x86_load_gpr(code, frame, inst.src0, R10);
                let gprs = [RAX, RDX];
                let mut gpr_i = 0usize;
                let mut xmm_i = 0u8;
                if desc.sysv_eb0_sse {
                    emit_mov_fp_load(code, true, xmm_i, src_ptr, 0);
                    xmm_i += 1;
                } else {
                    emit_mem_load(code, true, gprs[gpr_i], src_ptr, 0);
                    gpr_i += 1;
                }
                if desc.byte_size > 8 {
                    if desc.sysv_eb1_sse {
                        emit_mov_fp_load(code, true, xmm_i, src_ptr, 8);
                    } else {
                        emit_mem_load(code, true, gprs[gpr_i], src_ptr, 8);
                    }
                }
            } else if inst.src0 != NO_VREG {
                if inst.ty.is_float() {
                    let fs = x86_load_fpr(code, frame, func, inst.src0, XMM_SCRATCH0);
                    if fs != 0 {
                        emit_mov_fp_reg(code, inst.ty == MirType::F64, 0, fs);
                    }
                } else {
                    let rs = x86_load_gpr(code, frame, inst.src0, R10);
                    if rs != RAX {
                        emit_mov_reg(code, inst.ty.is_64bit(), RAX, rs);
                    }
                }
            }
            if frame.sub_rsp_bytes > 0 {
                emit_add_rsp_imm32(code, frame.sub_rsp_bytes);
            }
            for &creg in frame.reg_plan.used_callee_saved.iter().rev() {
                emit_pop_reg(code, creg);
            }
            code.push(0x5D);
            code.push(0xC3);
        }
        MirOp::GpuReadReg | MirOp::SharedAddr | MirOp::ConstVarAddr => {
            return Err("GPU intrinsic encountered in x86_64 host codegen".to_string());
        }
    }
    Ok(())
}

// --- x86-64 Low-Level Encoders ---

fn spill_disp(frame: &X86Frame, slot: u32) -> i32 {
    -(frame.spill_rbp_base + (slot as i32) * 8)
}

fn x86_load_gpr(code: &mut Vec<u8>, frame: &X86Frame, vreg: u32, scratch: u8) -> u8 {
    match frame.reg_plan.locs[vreg as usize] {
        PhysLoc::Reg(r) => r,
        PhysLoc::Spill(slot) => {
            emit_mem_load(code, true, scratch, RBP, spill_disp(frame, slot));
            scratch
        }
        PhysLoc::FloatReg(_) => unreachable!(),
    }
}

fn x86_dst_gpr(frame: &X86Frame, vreg: u32, scratch: u8) -> u8 {
    match frame.reg_plan.locs[vreg as usize] {
        PhysLoc::Reg(r) => r,
        PhysLoc::Spill(_) => scratch,
        PhysLoc::FloatReg(_) => unreachable!(),
    }
}

fn x86_store_gpr_if_spilled(code: &mut Vec<u8>, frame: &X86Frame, vreg: u32, reg: u8) {
    if let PhysLoc::Spill(slot) = frame.reg_plan.locs[vreg as usize] {
        emit_mem_store(code, true, reg, RBP, spill_disp(frame, slot));
    }
}

fn x86_load_fpr(
    code: &mut Vec<u8>,
    frame: &X86Frame,
    func: &MirFunc,
    vreg: u32,
    scratch: u8,
) -> u8 {
    match frame.reg_plan.locs[vreg as usize] {
        PhysLoc::FloatReg(r) => r,
        PhysLoc::Spill(slot) => {
            emit_mov_fp_load(
                code,
                func.vreg_types[vreg as usize] == MirType::F64,
                scratch,
                RBP,
                spill_disp(frame, slot),
            );
            scratch
        }
        PhysLoc::Reg(_) => unreachable!(),
    }
}

fn x86_dst_fpr(frame: &X86Frame, vreg: u32, scratch: u8) -> u8 {
    match frame.reg_plan.locs[vreg as usize] {
        PhysLoc::FloatReg(r) => r,
        PhysLoc::Spill(_) => scratch,
        PhysLoc::Reg(_) => unreachable!(),
    }
}

fn x86_store_fpr_if_spilled(
    code: &mut Vec<u8>,
    frame: &X86Frame,
    func: &MirFunc,
    vreg: u32,
    freg: u8,
) {
    if let PhysLoc::Spill(slot) = frame.reg_plan.locs[vreg as usize] {
        emit_mov_fp_store(
            code,
            func.vreg_types[vreg as usize] == MirType::F64,
            freg,
            RBP,
            spill_disp(frame, slot),
        );
    }
}

fn emit_push_reg(code: &mut Vec<u8>, reg: u8) {
    if reg >= 8 {
        code.push(0x41);
    }
    code.push(0x50 + (reg & 7));
}

fn emit_pop_reg(code: &mut Vec<u8>, reg: u8) {
    if reg >= 8 {
        code.push(0x41);
    }
    code.push(0x58 + (reg & 7));
}

fn emit_sub_rsp_imm32(code: &mut Vec<u8>, imm: u32) {
    code.extend_from_slice(&[0x48, 0x81, 0xEC]);
    code.extend_from_slice(&imm.to_le_bytes());
}

fn emit_add_rsp_imm32(code: &mut Vec<u8>, imm: u32) {
    code.extend_from_slice(&[0x48, 0x81, 0xC4]);
    code.extend_from_slice(&imm.to_le_bytes());
}

fn emit_rex(code: &mut Vec<u8>, w64: bool, reg_field: u8, rm_field: u8) {
    let w = if w64 { 1u8 << 3 } else { 0 };
    let r = ((reg_field >> 3) & 1) << 2;
    let b = (rm_field >> 3) & 1;
    let rex = 0x40 | w | r | b;
    if w64 || r != 0 || b != 0 {
        code.push(rex);
    }
}

fn emit_mov_imm(code: &mut Vec<u8>, is64: bool, rd: u8, val: i64) {
    if is64 {
        let rex = 0x48 | ((rd >> 3) & 1);
        code.push(rex);
        code.push(0xB8 + (rd & 7));
        code.extend_from_slice(&(val as u64).to_le_bytes());
    } else {
        if rd >= 8 {
            code.push(0x41);
        }
        code.push(0xB8 + (rd & 7));
        code.extend_from_slice(&(val as i32).to_le_bytes());
    }
}

fn emit_mov_reg(code: &mut Vec<u8>, is64: bool, dst: u8, src: u8) {
    emit_alu_rr(code, is64, 0x89, dst, src);
}

fn emit_alu_rr(code: &mut Vec<u8>, is64: bool, opcode: u8, rm_dst: u8, reg_src: u8) {
    emit_rex(code, is64, reg_src, rm_dst);
    code.push(opcode);
    code.push(0xC0 | ((reg_src & 7) << 3) | (rm_dst & 7));
}

fn emit_imul_rr(code: &mut Vec<u8>, is64: bool, reg_dst: u8, rm_src: u8) {
    emit_rex(code, is64, reg_dst, rm_src);
    code.extend_from_slice(&[0x0F, 0xAF, 0xC0 | ((reg_dst & 7) << 3) | (rm_src & 7)]);
}

fn emit_0f_rr(code: &mut Vec<u8>, w64: bool, opc2: u8, reg_dst: u8, rm_src: u8) {
    emit_rex(code, w64, reg_dst, rm_src);
    code.extend_from_slice(&[0x0F, opc2, 0xC0 | ((reg_dst & 7) << 3) | (rm_src & 7)]);
}

fn emit_unary_rm(code: &mut Vec<u8>, is64: bool, opcode: u8, subop: u8, rm: u8) {
    emit_rex(code, is64, 0, rm);
    code.push(opcode);
    code.push(0xC0 | ((subop & 7) << 3) | (rm & 7));
}

fn emit_lea_rbp_disp(code: &mut Vec<u8>, rd: u8, disp32: i32) {
    emit_rex(code, true, rd, RBP);
    code.push(0x8D);
    code.push(0x80 | ((rd & 7) << 3) | (RBP & 7));
    code.extend_from_slice(&disp32.to_le_bytes());
}

fn emit_mem_modrm(code: &mut Vec<u8>, reg_field: u8, base: u8, disp: i32) {
    let b_low = base & 7;
    if disp == 0 && b_low != 5 {
        code.push(((reg_field & 7) << 3) | b_low);
        if b_low == 4 {
            code.push(0x24);
        }
    } else if (-128..=127).contains(&disp) {
        code.push(0x40 | ((reg_field & 7) << 3) | b_low);
        if b_low == 4 {
            code.push(0x24);
        }
        code.push(disp as i8 as u8);
    } else {
        code.push(0x80 | ((reg_field & 7) << 3) | b_low);
        if b_low == 4 {
            code.push(0x24);
        }
        code.extend_from_slice(&disp.to_le_bytes());
    }
}

fn emit_mem_load(code: &mut Vec<u8>, is64: bool, dst: u8, base: u8, disp: i32) {
    emit_rex(code, is64, dst, base);
    code.push(0x8B);
    emit_mem_modrm(code, dst, base, disp);
}

fn emit_mem_store(code: &mut Vec<u8>, is64: bool, src: u8, base: u8, disp: i32) {
    emit_rex(code, is64, src, base);
    code.push(0x89);
    emit_mem_modrm(code, src, base, disp);
}

fn emit_ext_rr(code: &mut Vec<u8>, w64: bool, opc2: u8, rd: u8, rs: u8) {
    let w = if w64 { 1u8 << 3 } else { 0 };
    let r = ((rd >> 3) & 1) << 2;
    let b = (rs >> 3) & 1;
    // Always emit REX (`0x40`) for byte-register extensions (`0F B6`/`0F BE`) so `rsi`/`rdi`/`rsp`/`rbp` map to `sil`/`dil`!
    code.extend_from_slice(&[
        0x40 | w | r | b,
        0x0F,
        opc2,
        0xC0 | ((rd & 7) << 3) | (rs & 7),
    ]);
}

fn emit_ext_mem_load(code: &mut Vec<u8>, opc2: u8, dst: u8, base: u8) {
    emit_rex(code, false, dst, base);
    code.extend_from_slice(&[0x0F, opc2]);
    emit_mem_modrm(code, dst, base, 0);
}

fn emit_mem_store_byte(code: &mut Vec<u8>, src: u8, base: u8) {
    let r = ((src >> 3) & 1) << 2;
    let b = (base >> 3) & 1;
    code.push(0x40 | r | b);
    code.push(0x88);
    emit_mem_modrm(code, src, base, 0);
}

fn emit_mem_store_half(code: &mut Vec<u8>, src: u8, base: u8) {
    code.push(0x66);
    emit_rex(code, false, src, base);
    code.push(0x89);
    emit_mem_modrm(code, src, base, 0);
}

fn emit_movd_gpr_to_xmm(code: &mut Vec<u8>, is64: bool, xmm: u8, gpr: u8) {
    code.push(0x66);
    emit_0f_rr(code, is64, 0x6E, xmm, gpr);
}

fn emit_mov_fp_reg(code: &mut Vec<u8>, is_f64: bool, dst_xmm: u8, src_xmm: u8) {
    emit_sse_fp(code, is_f64, 0x10, dst_xmm, src_xmm);
}

fn emit_sse_fp(code: &mut Vec<u8>, is_f64: bool, opc2: u8, dst_xmm: u8, src_xmm: u8) {
    code.push(if is_f64 { 0xF2 } else { 0xF3 });
    emit_0f_rr(code, false, opc2, dst_xmm, src_xmm);
}

fn emit_mov_fp_load(code: &mut Vec<u8>, is_f64: bool, dst_xmm: u8, base: u8, disp: i32) {
    code.push(if is_f64 { 0xF2 } else { 0xF3 });
    emit_rex(code, false, dst_xmm, base);
    code.extend_from_slice(&[0x0F, 0x10]);
    emit_mem_modrm(code, dst_xmm, base, disp);
}

fn emit_mov_fp_store(code: &mut Vec<u8>, is_f64: bool, src_xmm: u8, base: u8, disp: i32) {
    code.push(if is_f64 { 0xF2 } else { 0xF3 });
    emit_rex(code, false, src_xmm, base);
    code.extend_from_slice(&[0x0F, 0x11]);
    emit_mem_modrm(code, src_xmm, base, disp);
}
