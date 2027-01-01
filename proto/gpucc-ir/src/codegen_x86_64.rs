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
use crate::eh_tables::{emit_unwind_sections, resolve_call_sites, FuncUnwind};
use crate::elf_obj::{
    Elf64ObjectBuilder, FuncSection, RelocTarget, TextReloc, EM_X86_64, R_X86_64_GOTPCREL,
    R_X86_64_PC32, R_X86_64_PLT32,
};
use crate::hir::{SmallStructRetDesc, SymLinkage};
use gpucc_ehframe::{Arch as EhArch, FrameUnwindPlan, PrologueOffsets};
use crate::layout_euler::align_up;
use crate::liveness::{linear_scan_alloc, LivenessResult, PhysLoc, RegAllocPlan};
use crate::mir::{MirCond, MirFunc, MirInst, MirModule, MirOp, MirType, TlsModel, NO_VREG};
use crate::simd::{
    unpack_shuffle32, unpack_simd_bin, unpack_simd_lane_idx, unpack_simd_ternary,
    unpack_simd_unary, SimdBinOp, SimdLaneKind, SimdTernaryOp, SimdUnaryOp,
};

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
const XMM_MASK0: u8 = 0; // implicit mask register for SSE4.1 `blendvps`/`blendvpd`/`pblendvb`
const XMM_SCRATCH2: u8 = 1; // unallocated caller XMM scratch inside non-call SIMD instructions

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
    emit_x86_64_elf_with_asm(module, emit_freestanding_start, pic, None, backend)
}

/// Full `EM_X86_64` ELF64 `.o` emitter fusing an optional [`gpucc_as::Module`] directly into the
/// single-pass ELF64 `ET_REL` serialization.
pub fn emit_x86_64_elf_with_asm<B: ComputeBackend>(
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
        crate::TargetArch::X86_64,
        "x86_64_mir",
        &mut scratch,
    )?;

    let mut obj = Elf64ObjectBuilder::new(EM_X86_64);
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
            emit_x86_64_function(func, &rodata_str_ids, pic, &local_syms, &tls_models)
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
        emit_unwind_sections(EhArch::X86_64, &unwinds, &mut obj)?;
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SysVEightbyteReg {
    Gpr(u8),
    Xmm(u8),
}

#[derive(Clone, Copy)]
enum X86ParamLoc {
    Gpr(u8),
    Xmm(u8),
    Stack(u32),
    StructRegs {
        eb0: SysVEightbyteReg,
        eb1: Option<SysVEightbyteReg>,
    },
}

struct X86Frame {
    reg_plan: RegAllocPlan,
    spill_rbp_base: i32,
    slot_rbp_offs: Vec<i32>,
    va_reg_save_rbp_disp: i32,
    named_int_i: u32,
    named_xmm_i: u32,
    named_stack_m: u32,
    is_variadic_fn: bool,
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
    let mut cur_xmm = 0u8;
    let mut cur_stack = 0u32;
    for inst in &func.insts {
        match inst.op {
            MirOp::CallArg => {
                if inst.aux == 0 {
                    cur_int = 0;
                    cur_xmm = 0;
                    cur_stack = 0;
                }
                if inst.ty.is_fp_or_simd() {
                    if cur_xmm < 8 {
                        cur_xmm += 1;
                    } else if inst.ty == MirType::V128 {
                        if cur_stack % 2 != 0 {
                            cur_stack += 1;
                        }
                        cur_stack += 2;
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
                let (sz, al, abi) = inst.call_arg_struct_abi();
                if let SysVStructArg::StackWords(words) = classify_sysv_struct_arg(
                    sz,
                    abi.sysv_memory,
                    abi.sysv_eb0_sse,
                    abi.sysv_eb1_sse,
                    &mut cur_int,
                    &mut cur_xmm,
                ) {
                    cur_stack = align_up(cur_stack, al.max(8) / 8);
                    cur_stack += words;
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

/// System V AMD64 §3.2.3 placement of one by-value C/C++ struct given the next free integer
/// argument register index `int_i` and XMM index `xmm_i`. Shared by the incoming
/// (`ParamStructCopy`) and outgoing (`CallArgStruct`) sides so caller, callee, and external
/// `gcc -O2` agree on `INTEGER`, `SSE`, mixed `(INTEGER, SSE)` / `(SSE, INTEGER)`, and `MEMORY`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SysVStructArg {
    /// `1..=16` bytes with enough GPR + XMM registers left for all eightbytes of the struct.
    Regs {
        eb0: SysVEightbyteReg,
        eb1: Option<SysVEightbyteReg>,
    },
    /// `> 16` bytes (class `MEMORY`) or insufficient GPR/XMM registers left: `n` by-value stack
    /// words (remaining GPR and XMM registers stay available to subsequent arguments).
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

fn classify_sysv_struct_arg(
    byte_size: u32,
    sysv_memory: bool,
    eb0_sse: bool,
    eb1_sse: bool,
    int_i: &mut usize,
    xmm_i: &mut u8,
) -> SysVStructArg {
    let words = byte_size.div_ceil(8).max(1) as usize;
    if sysv_memory || words > 2 {
        return SysVStructArg::StackWords(words as u32);
    }
    let need_int = usize::from(!eb0_sse) + usize::from(words == 2 && !eb1_sse);
    let need_xmm = usize::from(eb0_sse) + usize::from(words == 2 && eb1_sse);
    if *int_i + need_int <= SYSV_INT_ARGS.len() && (*xmm_i as usize) + need_xmm <= 8 {
        let eb0 = if eb0_sse {
            let x = *xmm_i;
            *xmm_i += 1;
            SysVEightbyteReg::Xmm(x)
        } else {
            let r = SYSV_INT_ARGS[*int_i];
            *int_i += 1;
            SysVEightbyteReg::Gpr(r)
        };
        let eb1 = if words == 2 {
            Some(if eb1_sse {
                let x = *xmm_i;
                *xmm_i += 1;
                SysVEightbyteReg::Xmm(x)
            } else {
                let r = SYSV_INT_ARGS[*int_i];
                *int_i += 1;
                SysVEightbyteReg::Gpr(r)
            })
        } else {
            None
        };
        SysVStructArg::Regs { eb0, eb1 }
    } else {
        SysVStructArg::StackWords(words as u32)
    }
}

fn x86_64_dwarf_gpr(reg: u8) -> u16 {
    match reg {
        RAX => 0,
        RDX => 1,
        RCX => 2,
        RBX => gpucc_ehframe::cie_fde::x86_64::RBX,
        RSI => 4,
        RDI => 5,
        RBP => gpucc_ehframe::cie_fde::x86_64::RBP,
        RSP => gpucc_ehframe::cie_fde::x86_64::RSP,
        8..=15 => u16::from(reg),
        _ => unreachable!("unexpected x86-64 GPR encoding {reg}"),
    }
}

fn emit_tls_addr(
    code: &mut Vec<u8>,
    relocs: &mut Vec<TextReloc>,
    sym: &str,
    model: TlsModel,
    rd: u8,
) {
    use object::elf::*;
    let mut reloc = |offset, r_type, addend| {
        relocs.push(TextReloc {
            offset, r_type, addend,
            target: RelocTarget::Symbol(sym.to_owned()),
        });
    };
    match model {
        TlsModel::LocalExec => {
            // movq %fs:0, %rax; leaq sym@tpoff(%rax), %rd
            code.extend_from_slice(&[0x64, 0x48, 0x8B, 0x04, 0x25, 0, 0, 0, 0]);
            emit_rex(code, true, rd, RAX);
            code.extend_from_slice(&[0x8D, 0x80 | ((rd & 7) << 3)]);
            reloc(code.len() as u64, R_X86_64_TPOFF32, 0);
            code.extend_from_slice(&[0; 4]);
            return;
        }
        TlsModel::InitialExec => {
            // movq sym@gottpoff(%rip), %rax
            code.extend_from_slice(&[0x48, 0x8B, 0x05]);
            reloc(code.len() as u64, R_X86_64_GOTTPOFF, -4);
            code.extend_from_slice(&[0; 4]);
        }
        TlsModel::Descriptor => {
            // gnu2: leaq sym@tlsdesc(%rip), %rax; call *sym@tlscall(%rax).
            // Unlike __tls_get_addr, the resolver preserves all but %rax and flags.
            code.extend_from_slice(&[0x48, 0x8D, 0x05]);
            reloc(code.len() as u64, R_X86_64_GOTPC32_TLSDESC, -4);
            code.extend_from_slice(&[0; 4]);
            reloc(code.len() as u64, R_X86_64_TLSDESC_CALL, 0);
            code.extend_from_slice(&[0xFF, 0x10]);
        }
    }
    // addq %fs:0, %rax
    code.extend_from_slice(&[0x64, 0x48, 0x03, 0x04, 0x25, 0, 0, 0, 0]);
    emit_mov_reg(code, true, rd, RAX);
}

fn emit_x86_64_function(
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

    let is_variadic_fn = func.call_symbols.iter().any(|s| s == "__gpucc_va_start");

    let mut param_locs: Vec<X86ParamLoc> = Vec::with_capacity(func.param_tys.len());
    let mut int_i = 0usize;
    let mut xmm_i = 0u8;
    let mut stack_m = 0u32;

    for (i, &pty) in func.param_tys.iter().enumerate() {
        if let Some((sz, al)) = func.param_struct_layouts.get(i).and_then(|x| *x) {
            let abi = pty.decode_struct_param_abi(sz);
            match classify_sysv_struct_arg(
                sz,
                abi.sysv_memory,
                abi.sysv_eb0_sse,
                abi.sysv_eb1_sse,
                &mut int_i,
                &mut xmm_i,
            ) {
                SysVStructArg::Regs { eb0, eb1 } => {
                    param_locs.push(X86ParamLoc::StructRegs { eb0, eb1 });
                }
                SysVStructArg::StackWords(words) => {
                    stack_m = align_up(stack_m, al.max(8) / 8);
                    param_locs.push(X86ParamLoc::Stack(stack_m));
                    stack_m += words;
                }
            }
        } else if pty.is_fp_or_simd() {
            if xmm_i < 8 {
                param_locs.push(X86ParamLoc::Xmm(xmm_i));
                xmm_i += 1;
            } else if pty == MirType::V128 {
                if stack_m % 2 != 0 {
                    stack_m += 1;
                }
                param_locs.push(X86ParamLoc::Stack(stack_m));
                stack_m += 2;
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

    let va_reg_save_rbp_disp = if is_variadic_fn {
        cursor += 176; // 6 * 8B GPRs + 8 * 16B XMMs
        cursor = align_up(cursor, 16);
        -(cursor as i32)
    } else {
        0
    };

    let max_out_stack = count_max_outgoing_stack_args_x86(func);
    let out_args_bytes = align_up(max_out_stack * 8, 16);
    let total_below_rbp = align_up(cursor + out_args_bytes, 16);
    let sub_rsp_bytes = total_below_rbp - callee_bytes;

    let frame = X86Frame {
        reg_plan,
        spill_rbp_base,
        slot_rbp_offs,
        va_reg_save_rbp_disp,
        named_int_i: (int_i.min(SYSV_INT_ARGS.len())) as u32,
        named_xmm_i: u32::from(xmm_i.min(8)),
        named_stack_m: stack_m,
        is_variadic_fn,
        sub_rsp_bytes,
    };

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
    let callee_saves_end = code.len() as u32;
    if frame.sub_rsp_bytes > 0 {
        emit_sub_rsp_imm32(&mut code, frame.sub_rsp_bytes);
    }
    let prologue_end = code.len() as u32;
    let mut eh_calls: Vec<(u32, u32, usize)> = Vec::new();
    if frame.is_variadic_fn {
        for idx in (frame.named_int_i as usize)..SYSV_INT_ARGS.len() {
            emit_mem_store(
                &mut code,
                true,
                SYSV_INT_ARGS[idx],
                RBP,
                frame.va_reg_save_rbp_disp + (idx as i32) * 8,
            );
        }
        if frame.named_xmm_i < 8 {
            code.extend_from_slice(&[0x84, 0xC0]); // test %al, %al
            code.push(0x74); // jz +rel8
            let jz_rel8_pos = code.len();
            code.push(0);
            let xmm_save_start = code.len();
            for x in (frame.named_xmm_i as u8)..8 {
                emit_movdqu_store(
                    &mut code,
                    x,
                    RBP,
                    frame.va_reg_save_rbp_disp + 48 + i32::from(x) * 16,
                );
            }
            let skip_len = code.len() - xmm_save_start;
            debug_assert!(skip_len <= 127);
            code[jz_rel8_pos] = skip_len as u8;
        }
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
            if inst.op == MirOp::EhPad {
                // Landing pad entry: on SysV x86-64 the unwinder passes the exception object in
                // `%rax` (DWARF reg 0) and the selector in `%rdx` (DWARF reg 1).
                emit_mem_store(
                    &mut code,
                    true,
                    RAX,
                    RBP,
                    frame.slot_rbp_offs[inst.src0 as usize],
                );
                emit_mem_store(
                    &mut code,
                    true,
                    RDX,
                    RBP,
                    frame.slot_rbp_offs[inst.src1 as usize],
                );
                idx += 1;
                continue;
            }
            let inst_start = code.len();
            emit_x86_64_inst(
                func,
                inst,
                next_fallthrough_bb,
                &frame,
                &param_locs,
                rodata_str_ids,
                pic,
                local_syms,
                tls_models,
                &mut call_int_i,
                &mut call_xmm_i,
                &mut call_stack_m,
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

    // Patch 32-bit relative jump displacements.
    for fx in fixups {
        let target = bb_offs[fx.target_bb] as isize;
        let next_ip = (fx.disp32_off + 4) as isize;
        let rel32 = (target - next_ip) as i32;
        code[fx.disp32_off..fx.disp32_off + 4].copy_from_slice(&rel32.to_le_bytes());
    }

    // Unwind description: `push rbp; mov rbp, rsp`, then one `push` per callee-saved GPR, then
    // optional `sub rsp, #imm32` with `CFA = rbp + 16` (`cfa_on_fp = true`).
    let mut plan = FrameUnwindPlan::new(EhArch::X86_64, func.name.clone(), code.len() as u32);
    plan.frame_size = 16 + callee_bytes + frame.sub_rsp_bytes;
    plan.rbp_saved = true;
    plan.cfa_on_fp = true;
    plan.saved_gprs = frame
        .reg_plan
        .used_callee_saved
        .iter()
        .enumerate()
        .map(|(i, &reg)| (x86_64_dwarf_gpr(reg), -24 - 8 * (i as i32)))
        .collect();
    plan.prologue = PrologueOffsets {
        frame_alloc: prologue_end,
        fp_save: 1,
        fp_setup: 4,
        callee_saves: callee_saves_end,
    };
    let (call_sites, types) = resolve_call_sites(func, &eh_calls, &bb_offs);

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
    tls_models: &rustc_hash::FxHashMap<&str, TlsModel>,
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
            if let Some(&model) = tls_models.get(sym.as_str()) {
                emit_tls_addr(code, relocs, sym, model, rd);
            } else if pic && !local_syms.contains(sym.as_str()) {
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
                    if inst.ty == MirType::V128 {
                        emit_movups_rr(code, fd, reg);
                    } else {
                        emit_mov_fp_reg(code, inst.ty == MirType::F64, fd, reg);
                    }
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
                if inst.ty.is_fp_or_simd() {
                    let fd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                    if inst.ty == MirType::V128 {
                        emit_movdqu_load(code, fd, RBP, rbp_disp);
                    } else {
                        emit_mov_fp_load(code, inst.ty == MirType::F64, fd, RBP, rbp_disp);
                    }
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
            X86ParamLoc::StructRegs { .. } => {
                return Err("unexpected struct location on scalar Param".to_string());
            }
        },
        MirOp::ParamStructCopy => {
            let dst_ptr = x86_load_gpr(code, frame, inst.src0, R10);
            let sz = inst.src1;
            match param_locs[inst.aux as usize] {
                X86ParamLoc::StructRegs { eb0, eb1 } => {
                    match eb0 {
                        SysVEightbyteReg::Gpr(r0) => emit_mem_store(code, true, r0, dst_ptr, 0),
                        SysVEightbyteReg::Xmm(x0) => emit_mov_fp_store(code, true, x0, dst_ptr, 0),
                    }
                    if let Some(second) = eb1 {
                        match second {
                            SysVEightbyteReg::Gpr(r1) => emit_mem_store(code, true, r1, dst_ptr, 8),
                            SysVEightbyteReg::Xmm(x1) => {
                                emit_mov_fp_store(code, true, x1, dst_ptr, 8);
                            }
                        }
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
            let rd = x86_dst_gpr(frame, inst.dst, R10);
            // All host prologues establish rbp with the saved return PC just above it.
            match inst.aux {
                crate::mir::STACK_FRAME_ADDRESS => emit_mov_reg(code, true, rd, RBP),
                crate::mir::STACK_RETURN_ADDRESS => emit_mem_load(code, true, rd, RBP, 8),
                _ => emit_lea_rbp_disp(code, rd, frame.slot_rbp_offs[inst.src0 as usize]),
            }
            x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::Copy => {
            if inst.ty.is_fp_or_simd() {
                let fs = x86_load_fpr(code, frame, func, inst.src0, XMM_SCRATCH0);
                let fd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                if fd != fs {
                    if inst.ty == MirType::V128 {
                        emit_movups_rr(code, fd, fs);
                    } else {
                        emit_mov_fp_reg(code, inst.ty == MirType::F64, fd, fs);
                    }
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
            if inst.ty.is_fp_or_simd() {
                let fd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                if inst.ty == MirType::V128 {
                    emit_movdqu_load(code, fd, rptr, 0);
                } else {
                    emit_mov_fp_load(code, inst.ty == MirType::F64, fd, rptr, 0);
                }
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
            if inst.ty.is_fp_or_simd() {
                let fs = x86_load_fpr(code, frame, func, inst.src1, XMM_SCRATCH0);
                if inst.ty == MirType::V128 {
                    emit_movdqu_store(code, fs, rptr, 0);
                } else {
                    emit_mov_fp_store(code, inst.ty == MirType::F64, fs, rptr, 0);
                }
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
        MirOp::AtomicFetchAdd if inst.aux == crate::mir::ATOMIC_RMW_CAS => {
            let rptr = x86_load_gpr(code, frame, inst.src0, R10);
            let rdes = x86_load_gpr(code, frame, inst.src1, RCX);
            if rdes != RCX {
                emit_mov_reg(code, is64, RCX, rdes);
            }
            let rexp = x86_load_gpr(code, frame, inst.dst, RAX);
            if rexp != RAX {
                emit_mov_reg(code, is64, RAX, rexp);
            }
            code.push(0xF0); // lock
            if matches!(inst.ty, MirType::I8 | MirType::U8) {
                let b = (rptr >> 3) & 1;
                if b != 0 {
                    code.push(0x40 | b);
                }
                code.extend_from_slice(&[0x0F, 0xB0]); // cmpxchg %cl, (rptr)
                emit_mem_modrm(code, RCX, rptr, 0);
            } else {
                if matches!(inst.ty, MirType::I16 | MirType::U16) {
                    code.push(0x66);
                }
                emit_rex(code, is64, RCX, rptr);
                code.extend_from_slice(&[0x0F, 0xB1]); // cmpxchg %cx/%ecx/%rcx, (rptr)
                emit_mem_modrm(code, RCX, rptr, 0);
            }
            match inst.ty {
                MirType::I8 => emit_ext_rr(code, false, 0xBE, RAX, RAX),
                MirType::U8 => emit_ext_rr(code, false, 0xB6, RAX, RAX),
                MirType::I16 => emit_ext_rr(code, false, 0xBF, RAX, RAX),
                MirType::U16 => emit_ext_rr(code, false, 0xB7, RAX, RAX),
                _ => {}
            }
            let rd = x86_dst_gpr(frame, inst.dst, R10);
            if rd != RAX {
                emit_mov_reg(code, is64, rd, RAX);
            }
            x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::AtomicFetchAdd if inst.aux == crate::mir::ATOMIC_RMW_XCHG => {
            let rptr = x86_load_gpr(code, frame, inst.src0, R10);
            let rv = x86_load_gpr(code, frame, inst.src1, R11);
            if rv != R11 {
                emit_mov_reg(code, is64, R11, rv);
            }
            // `xchg %r11{b,w,d,}, (rptr)`: a memory-operand `xchg` is implicitly `lock`ed.
            if matches!(inst.ty, MirType::I8 | MirType::U8) {
                let r = ((R11 >> 3) & 1) << 2;
                let b = (rptr >> 3) & 1;
                code.extend_from_slice(&[0x40 | r | b, 0x86]);
                emit_mem_modrm(code, R11, rptr, 0);
            } else {
                if matches!(inst.ty, MirType::I16 | MirType::U16) {
                    code.push(0x66);
                }
                emit_rex(code, is64, R11, rptr);
                code.push(0x87);
                emit_mem_modrm(code, R11, rptr, 0);
            }
            // Narrow exchanges leave the value's upper bits in `%r11`: re-extend the old value.
            match inst.ty {
                MirType::I8 => emit_ext_rr(code, false, 0xBE, R11, R11), // movsbl
                MirType::U8 => emit_ext_rr(code, false, 0xB6, R11, R11), // movzbl
                MirType::I16 => emit_ext_rr(code, false, 0xBF, R11, R11), // movswl
                MirType::U16 => emit_ext_rr(code, false, 0xB7, R11, R11), // movzwl
                _ => {}
            }
            let rd = x86_dst_gpr(frame, inst.dst, R10);
            if rd != R11 {
                emit_mov_reg(code, is64, rd, R11);
            }
            x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::AtomicFetchAdd
            if matches!(
                inst.aux,
                crate::mir::ATOMIC_RMW_AND
                    | crate::mir::ATOMIC_RMW_OR
                    | crate::mir::ATOMIC_RMW_XOR
                    | crate::mir::ATOMIC_RMW_NAND
            ) =>
        {
            let rptr = x86_load_gpr(code, frame, inst.src0, R10);
            let rv = x86_load_gpr(code, frame, inst.src1, R11);
            if rv != R11 {
                emit_mov_reg(code, is64, R11, rv);
            }
            // Initial load of `*rptr` into `%rax`:
            match inst.ty {
                MirType::I8 | MirType::U8 => emit_ext_mem_load(code, 0xB6, RAX, rptr),
                MirType::I16 | MirType::U16 => emit_ext_mem_load(code, 0xB7, RAX, rptr),
                MirType::I32 | MirType::U32 => emit_mem_load(code, false, RAX, rptr, 0),
                _ => emit_mem_load(code, true, RAX, rptr, 0),
            }
            // `loop: mov %rax, %rcx; <op> %r11, %rcx; lock cmpxchg %rcx{b,w,d,}, (rptr); jne loop`
            let loop_off = code.len();
            emit_mov_reg(code, is64, RCX, RAX);
            match inst.aux {
                crate::mir::ATOMIC_RMW_AND => emit_alu_rr(code, is64, 0x21, RCX, R11),
                crate::mir::ATOMIC_RMW_OR => emit_alu_rr(code, is64, 0x09, RCX, R11),
                crate::mir::ATOMIC_RMW_XOR => emit_alu_rr(code, is64, 0x31, RCX, R11),
                crate::mir::ATOMIC_RMW_NAND => {
                    emit_alu_rr(code, is64, 0x21, RCX, R11);
                    if is64 {
                        code.push(0x48);
                    }
                    code.extend_from_slice(&[0xF7, 0xD1]); // not %rcx/%ecx
                }
                _ => unreachable!(),
            }
            code.push(0xF0); // lock
            if matches!(inst.ty, MirType::I8 | MirType::U8) {
                let b = (rptr >> 3) & 1;
                if b != 0 {
                    code.push(0x40 | b);
                }
                code.extend_from_slice(&[0x0F, 0xB0]); // cmpxchg r8, r/m8 (`%cl`)
                emit_mem_modrm(code, RCX, rptr, 0);
            } else {
                if matches!(inst.ty, MirType::I16 | MirType::U16) {
                    code.push(0x66);
                }
                emit_rex(code, is64, RCX, rptr);
                code.extend_from_slice(&[0x0F, 0xB1]); // cmpxchg r{16,32,64}, r/m
                emit_mem_modrm(code, RCX, rptr, 0);
            }
            let rel8 = (loop_off as isize - (code.len() as isize + 2)) as i8;
            code.extend_from_slice(&[0x75, rel8 as u8]); // jne loop

            match inst.ty {
                MirType::I8 => emit_ext_rr(code, false, 0xBE, RAX, RAX),
                MirType::U8 => emit_ext_rr(code, false, 0xB6, RAX, RAX),
                MirType::I16 => emit_ext_rr(code, false, 0xBF, RAX, RAX),
                MirType::U16 => emit_ext_rr(code, false, 0xB7, RAX, RAX),
                _ => {}
            }
            let rd = x86_dst_gpr(frame, inst.dst, R10);
            if rd != RAX {
                emit_mov_reg(code, is64, rd, RAX);
            }
            x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
        }
        MirOp::AtomicFetchAdd => {
            let rptr = x86_load_gpr(code, frame, inst.src0, R10);
            let rv = x86_load_gpr(code, frame, inst.src1, R11);
            if rv != R11 {
                emit_mov_reg(code, is64, R11, rv);
            }
            if inst.aux == crate::mir::ATOMIC_RMW_SUB {
                emit_rex(code, is64, 0, R11);
                code.extend_from_slice(&[0xF7, 0xD8 | (R11 & 7)]); // neg %r11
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
            match inst.ty {
                MirType::I8 => emit_ext_rr(code, false, 0xBE, R11, R11),
                MirType::U8 => emit_ext_rr(code, false, 0xB6, R11, R11),
                MirType::I16 => emit_ext_rr(code, false, 0xBF, R11, R11),
                MirType::U16 => emit_ext_rr(code, false, 0xB7, R11, R11),
                _ => {}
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
            if inst.ty.is_fp_or_simd() {
                let is_f64 = inst.ty == MirType::F64;
                let fs = x86_load_fpr(code, frame, func, inst.src0, XMM_SCRATCH0);
                if *call_xmm_i < 8 {
                    let dst_xmm = *call_xmm_i;
                    *call_xmm_i += 1;
                    if fs != dst_xmm {
                        if inst.ty == MirType::V128 {
                            emit_movups_rr(code, dst_xmm, fs);
                        } else {
                            emit_mov_fp_reg(code, is_f64, dst_xmm, fs);
                        }
                    }
                } else if inst.ty == MirType::V128 {
                    if *call_stack_m % 2 != 0 {
                        *call_stack_m += 1;
                    }
                    let sp_disp = (*call_stack_m as i32) * 8;
                    *call_stack_m += 2;
                    emit_movdqu_store(code, fs, RSP, sp_disp);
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
            let (sz, al, abi) = inst.call_arg_struct_abi();
            let src_ptr = x86_load_gpr(code, frame, inst.src0, R10);
            match classify_sysv_struct_arg(
                sz,
                abi.sysv_memory,
                abi.sysv_eb0_sse,
                abi.sysv_eb1_sse,
                call_int_i,
                call_xmm_i,
            ) {
                SysVStructArg::Regs { eb0, eb1 } => {
                    match eb0 {
                        SysVEightbyteReg::Gpr(r0) => emit_mem_load(code, true, r0, src_ptr, 0),
                        SysVEightbyteReg::Xmm(x0) => emit_mov_fp_load(code, true, x0, src_ptr, 0),
                    }
                    if let Some(second) = eb1 {
                        match second {
                            SysVEightbyteReg::Gpr(r1) => emit_mem_load(code, true, r1, src_ptr, 8),
                            SysVEightbyteReg::Xmm(x1) => {
                                emit_mov_fp_load(code, true, x1, src_ptr, 8);
                            }
                        }
                    }
                }
                SysVStructArg::StackWords(words) => {
                    *call_stack_m = align_up(*call_stack_m, al.max(8) / 8);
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
            let callee = &func.call_symbols[inst.src0 as usize];
            if callee == "__gpucc_va_start" {
                // `%rdi` holds `ap_ptr` (`__va_list_tag *` 24B): initialize all 4 SysV AMD64 fields inline!
                emit_mov_imm(code, false, R10, i64::from(frame.named_int_i * 8));
                emit_mem_store(code, false, R10, RDI, 0); // ap->gp_offset (+0)
                emit_mov_imm(code, false, R10, i64::from(48 + frame.named_xmm_i * 16));
                emit_mem_store(code, false, R10, RDI, 4); // ap->fp_offset (+4)
                emit_lea_rbp_disp(code, R10, 16 + (frame.named_stack_m as i32) * 8);
                emit_mem_store(code, true, R10, RDI, 8); // ap->overflow_arg_area (+8)
                emit_lea_rbp_disp(code, R10, frame.va_reg_save_rbp_disp);
                emit_mem_store(code, true, R10, RDI, 16); // ap->reg_save_area (+16)
                return Ok(());
            }
            emit_mov_imm(code, false, RAX, al_xmm as i64);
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
                if inst.ty.is_fp_or_simd() {
                    let fd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                    if fd != 0 {
                        if inst.ty == MirType::V128 {
                            emit_movups_rr(code, fd, 0);
                        } else {
                            emit_mov_fp_reg(code, inst.ty == MirType::F64, fd, 0);
                        }
                    }
                    x86_store_fpr_if_spilled(code, frame, func, inst.dst, fd);
                } else {
                    let rd = x86_dst_gpr(frame, inst.dst, R10);
                    match inst.ty {
                        MirType::I8 => emit_ext_rr(code, false, 0xBE, rd, RAX),
                        MirType::U8 => emit_ext_rr(code, false, 0xB6, rd, RAX),
                        MirType::I16 => emit_ext_rr(code, false, 0xBF, rd, RAX),
                        MirType::U16 => emit_ext_rr(code, false, 0xB7, rd, RAX),
                        _ => {
                            if rd != RAX {
                                emit_mov_reg(code, is64, rd, RAX);
                            }
                        }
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
                if inst.ty.is_fp_or_simd() {
                    let fd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                    if fd != 0 {
                        if inst.ty == MirType::V128 {
                            emit_movups_rr(code, fd, 0);
                        } else {
                            emit_mov_fp_reg(code, inst.ty == MirType::F64, fd, 0);
                        }
                    }
                    x86_store_fpr_if_spilled(code, frame, func, inst.dst, fd);
                } else {
                    let rd = x86_dst_gpr(frame, inst.dst, R10);
                    match inst.ty {
                        MirType::I8 => emit_ext_rr(code, false, 0xBE, rd, RAX),
                        MirType::U8 => emit_ext_rr(code, false, 0xB6, rd, RAX),
                        MirType::I16 => emit_ext_rr(code, false, 0xBF, rd, RAX),
                        MirType::U16 => emit_ext_rr(code, false, 0xB7, rd, RAX),
                        _ => {
                            if rd != RAX {
                                emit_mov_reg(code, is64, rd, RAX);
                            }
                        }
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
                if inst.ty.is_fp_or_simd() {
                    let fs = x86_load_fpr(code, frame, func, inst.src0, XMM_SCRATCH0);
                    if fs != 0 {
                        if inst.ty == MirType::V128 {
                            emit_movups_rr(code, 0, fs);
                        } else {
                            emit_mov_fp_reg(code, inst.ty == MirType::F64, 0, fs);
                        }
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
        MirOp::SimdZero
        | MirOp::SimdSplat
        | MirOp::SimdExtractLane
        | MirOp::SimdUnary
        | MirOp::SimdInsertLane
        | MirOp::SimdBinary
        | MirOp::SimdShuffle32
        | MirOp::SimdTernaryAcc
        | MirOp::SimdExtBytes => {
            emit_x86_64_simd_inst(func, inst, frame, code)?;
        }
        MirOp::GpuReadReg | MirOp::SharedAddr | MirOp::ConstVarAddr => {
            return Err("GPU intrinsic encountered in x86_64 host codegen".to_string());
        }
        // Landing pad markers are emitted by `emit_x86_64_function` itself.
        MirOp::EhPad | MirOp::EhFilter => {}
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
            match func.vreg_types[vreg as usize] {
                MirType::V128 => {
                    // 16-byte V128 occupies slots `(slot, slot + 1)`; downward from RBP its
                    // lower address is `spill_disp(frame, slot + 1)`.
                    emit_movdqu_load(code, scratch, RBP, spill_disp(frame, slot + 1));
                }
                ty => {
                    emit_mov_fp_load(code, ty == MirType::F64, scratch, RBP, spill_disp(frame, slot));
                }
            }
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
        match func.vreg_types[vreg as usize] {
            MirType::V128 => {
                emit_movdqu_store(code, freg, RBP, spill_disp(frame, slot + 1));
            }
            ty => {
                emit_mov_fp_store(code, ty == MirType::F64, freg, RBP, spill_disp(frame, slot));
            }
        }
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

// --- x86-64 SSE2 / SSSE3 / SSE4.1 128-Bit SIMD Encoders ---

fn emit_movups_rr(code: &mut Vec<u8>, dst_xmm: u8, src_xmm: u8) {
    if dst_xmm != src_xmm {
        emit_0f_rr(code, false, 0x10, dst_xmm, src_xmm);
    }
}

fn emit_movdqu_load(code: &mut Vec<u8>, dst_xmm: u8, base: u8, disp: i32) {
    code.push(0xF3);
    emit_rex(code, false, dst_xmm, base);
    code.extend_from_slice(&[0x0F, 0x6F]);
    emit_mem_modrm(code, dst_xmm, base, disp);
}

fn emit_movdqu_store(code: &mut Vec<u8>, src_xmm: u8, base: u8, disp: i32) {
    code.push(0xF3);
    emit_rex(code, false, src_xmm, base);
    code.extend_from_slice(&[0x0F, 0x7F]);
    emit_mem_modrm(code, src_xmm, base, disp);
}

fn emit_66_0f_rr(code: &mut Vec<u8>, w64: bool, opc2: u8, reg_dst: u8, rm_src: u8) {
    code.push(0x66);
    emit_0f_rr(code, w64, opc2, reg_dst, rm_src);
}

fn emit_66_0f_rr_imm8(code: &mut Vec<u8>, w64: bool, opc2: u8, reg_dst: u8, rm_src: u8, imm8: u8) {
    code.push(0x66);
    emit_0f_rr(code, w64, opc2, reg_dst, rm_src);
    code.push(imm8);
}

fn emit_66_0f38_rr(code: &mut Vec<u8>, w64: bool, opc3: u8, reg_dst: u8, rm_src: u8) {
    code.push(0x66);
    emit_rex(code, w64, reg_dst, rm_src);
    code.extend_from_slice(&[0x0F, 0x38, opc3, 0xC0 | ((reg_dst & 7) << 3) | (rm_src & 7)]);
}

fn emit_66_0f3a_rr_imm8(
    code: &mut Vec<u8>,
    w64: bool,
    opc3: u8,
    reg_field: u8,
    rm_field: u8,
    imm8: u8,
) {
    code.push(0x66);
    emit_rex(code, w64, reg_field, rm_field);
    code.extend_from_slice(&[
        0x0F,
        0x3A,
        opc3,
        0xC0 | ((reg_field & 7) << 3) | (rm_field & 7),
        imm8,
    ]);
}

fn emit_0f_rr_imm8(code: &mut Vec<u8>, opc2: u8, reg_dst: u8, rm_src: u8, imm8: u8) {
    emit_0f_rr(code, false, opc2, reg_dst, rm_src);
    code.push(imm8);
}

fn emit_movd_xmm_to_gpr(code: &mut Vec<u8>, is64: bool, gpr: u8, xmm: u8) {
    // `66 [REX.W] 0F 7E /r`: `reg` = `xmm`, `rm` = `gpr`
    emit_66_0f_rr(code, is64, 0x7E, xmm, gpr);
}

fn x86_extract_int_lane(code: &mut Vec<u8>, kind: SimdLaneKind, dst_gpr: u8, src_xmm: u8, lane: u8) {
    match kind {
        SimdLaneKind::I8x16 => {
            emit_66_0f3a_rr_imm8(code, false, 0x14, src_xmm, dst_gpr, lane); // pextrb
            emit_ext_rr(code, false, 0xBE, dst_gpr, dst_gpr); // movsbl
        }
        SimdLaneKind::U8x16 => {
            emit_66_0f3a_rr_imm8(code, false, 0x14, src_xmm, dst_gpr, lane); // pextrb (zero-extends!)
        }
        SimdLaneKind::I16x8 => {
            emit_66_0f_rr_imm8(code, false, 0xC5, dst_gpr, src_xmm, lane); // pextrw
            emit_ext_rr(code, false, 0xBF, dst_gpr, dst_gpr); // movswl
        }
        SimdLaneKind::U16x8 => {
            emit_66_0f_rr_imm8(code, false, 0xC5, dst_gpr, src_xmm, lane); // pextrw (zero-extends!)
        }
        SimdLaneKind::I32x4 | SimdLaneKind::U32x4 => {
            if lane == 0 {
                emit_movd_xmm_to_gpr(code, false, dst_gpr, src_xmm);
            } else {
                emit_66_0f3a_rr_imm8(code, false, 0x16, src_xmm, dst_gpr, lane); // pextrd
            }
        }
        SimdLaneKind::I64x2 | SimdLaneKind::U64x2 => {
            if lane == 0 {
                emit_movd_xmm_to_gpr(code, true, dst_gpr, src_xmm);
            } else {
                emit_66_0f3a_rr_imm8(code, true, 0x16, src_xmm, dst_gpr, lane); // pextrq
            }
        }
        SimdLaneKind::F32x4 | SimdLaneKind::F64x2 => unreachable!(),
    }
}

fn x86_insert_int_lane(code: &mut Vec<u8>, kind: SimdLaneKind, dst_xmm: u8, src_gpr: u8, lane: u8) {
    match kind {
        SimdLaneKind::I8x16 | SimdLaneKind::U8x16 => {
            emit_66_0f3a_rr_imm8(code, false, 0x20, dst_xmm, src_gpr, lane); // pinsrb
        }
        SimdLaneKind::I16x8 | SimdLaneKind::U16x8 => {
            emit_66_0f_rr_imm8(code, false, 0xC4, dst_xmm, src_gpr, lane); // pinsrw
        }
        SimdLaneKind::I32x4 | SimdLaneKind::U32x4 => {
            emit_66_0f3a_rr_imm8(code, false, 0x22, dst_xmm, src_gpr, lane); // pinsrd
        }
        SimdLaneKind::I64x2 | SimdLaneKind::U64x2 => {
            emit_66_0f3a_rr_imm8(code, true, 0x22, dst_xmm, src_gpr, lane); // pinsrq
        }
        SimdLaneKind::F32x4 | SimdLaneKind::F64x2 => unreachable!(),
    }
}

fn emit_x86_64_simd_inst(
    func: &MirFunc,
    inst: MirInst,
    frame: &X86Frame,
    code: &mut Vec<u8>,
) -> Result<(), String> {
    match inst.op {
        MirOp::SimdZero => {
            let xd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
            emit_66_0f_rr(code, false, 0xEF, xd, xd); // pxor xd, xd
            x86_store_fpr_if_spilled(code, frame, func, inst.dst, xd);
        }
        MirOp::SimdSplat => {
            let kind = SimdLaneKind::from_u16(inst.aux);
            let xd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
            match kind {
                SimdLaneKind::F32x4 => {
                    let xs = x86_load_fpr(code, frame, func, inst.src0, XMM_SCRATCH0);
                    emit_movups_rr(code, xd, xs);
                    emit_0f_rr_imm8(code, 0xC6, xd, xd, 0x00); // shufps xd, xd, 0
                }
                SimdLaneKind::F64x2 => {
                    let xs = x86_load_fpr(code, frame, func, inst.src0, XMM_SCRATCH0);
                    emit_movups_rr(code, xd, xs);
                    emit_66_0f_rr(code, false, 0x14, xd, xd); // unpcklpd xd, xd
                }
                SimdLaneKind::I32x4 | SimdLaneKind::U32x4 => {
                    let rs = x86_load_gpr(code, frame, inst.src0, R10);
                    emit_movd_gpr_to_xmm(code, false, xd, rs);
                    emit_66_0f_rr_imm8(code, false, 0x70, xd, xd, 0x00); // pshufd xd, xd, 0
                }
                SimdLaneKind::I64x2 | SimdLaneKind::U64x2 => {
                    let rs = x86_load_gpr(code, frame, inst.src0, R10);
                    emit_movd_gpr_to_xmm(code, true, xd, rs);
                    emit_66_0f_rr(code, false, 0x6C, xd, xd); // punpcklqdq xd, xd
                }
                SimdLaneKind::I16x8 | SimdLaneKind::U16x8 => {
                    let rs = x86_load_gpr(code, frame, inst.src0, R10);
                    emit_movd_gpr_to_xmm(code, false, xd, rs);
                    // `pshuflw xd, xd, 0` (`F2 [REX] 0F 70 /r 00`) then `pshufd xd, xd, 0`
                    code.push(0xF2);
                    emit_0f_rr(code, false, 0x70, xd, xd);
                    code.push(0x00);
                    emit_66_0f_rr_imm8(code, false, 0x70, xd, xd, 0x00);
                }
                SimdLaneKind::I8x16 | SimdLaneKind::U8x16 => {
                    let rs = x86_load_gpr(code, frame, inst.src0, R10);
                    emit_movd_gpr_to_xmm(code, false, xd, rs);
                    emit_66_0f_rr(code, false, 0x60, xd, xd); // punpcklbw xd, xd
                    code.push(0xF2);
                    emit_0f_rr(code, false, 0x70, xd, xd); // pshuflw xd, xd, 0
                    code.push(0x00);
                    emit_66_0f_rr_imm8(code, false, 0x70, xd, xd, 0x00); // pshufd xd, xd, 0
                }
            }
            x86_store_fpr_if_spilled(code, frame, func, inst.dst, xd);
        }
        MirOp::SimdExtractLane => {
            let (lane, kind) = unpack_simd_lane_idx(inst.aux);
            let xs = x86_load_fpr(code, frame, func, inst.src0, XMM_SCRATCH0);
            match kind {
                SimdLaneKind::F32x4 => {
                    let xd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                    if lane == 0 {
                        if xd != xs {
                            emit_mov_fp_reg(code, false, xd, xs);
                        }
                    } else {
                        let imm = lane & 3;
                        emit_66_0f_rr_imm8(code, false, 0x70, xd, xs, imm); // pshufd xd, xs, lane
                    }
                    x86_store_fpr_if_spilled(code, frame, func, inst.dst, xd);
                }
                SimdLaneKind::F64x2 => {
                    let xd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                    if lane == 0 {
                        if xd != xs {
                            emit_mov_fp_reg(code, true, xd, xs);
                        }
                    } else {
                        emit_66_0f_rr_imm8(code, false, 0x70, xd, xs, 0xEE); // pshufd high 64b -> low 64b
                    }
                    x86_store_fpr_if_spilled(code, frame, func, inst.dst, xd);
                }
                _ => {
                    let rd = x86_dst_gpr(frame, inst.dst, R10);
                    x86_extract_int_lane(code, kind, rd, xs, lane);
                    x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
                }
            }
        }
        MirOp::SimdInsertLane => {
            let (lane, kind) = unpack_simd_lane_idx(inst.aux);
            let xs = x86_load_fpr(code, frame, func, inst.src0, XMM_SCRATCH0);
            emit_movups_rr(code, XMM_SCRATCH2, xs);
            match kind {
                SimdLaneKind::F32x4 => {
                    let xval = x86_load_fpr(code, frame, func, inst.src1, XMM_SCRATCH1);
                    // `insertps xmmScratch2, xval, (lane << 4)`
                    emit_66_0f3a_rr_imm8(code, false, 0x21, XMM_SCRATCH2, xval, (lane & 3) << 4);
                }
                SimdLaneKind::F64x2 => {
                    let xval = x86_load_fpr(code, frame, func, inst.src1, XMM_SCRATCH1);
                    if lane == 0 {
                        // `movsd xmmScratch2, xval` preserves upper 64 bits of `xmmScratch2`!
                        emit_mov_fp_reg(code, true, XMM_SCRATCH2, xval);
                    } else {
                        // `unpcklpd xmmScratch2, xval` places `xval[63:0]` into `xmmScratch2[127:64]`!
                        emit_66_0f_rr(code, false, 0x14, XMM_SCRATCH2, xval);
                    }
                }
                _ => {
                    let rval = x86_load_gpr(code, frame, inst.src1, R10);
                    x86_insert_int_lane(code, kind, XMM_SCRATCH2, rval, lane);
                }
            }
            let xd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
            emit_movups_rr(code, xd, XMM_SCRATCH2);
            x86_store_fpr_if_spilled(code, frame, func, inst.dst, xd);
        }
        MirOp::SimdUnary => {
            let (uop, kind) = unpack_simd_unary(inst.aux);
            let xs = x86_load_fpr(code, frame, func, inst.src0, XMM_SCRATCH0);
            match uop {
                SimdUnaryOp::Neg => {
                    let xd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                    match kind {
                        SimdLaneKind::F32x4 => {
                            emit_mov_imm(code, false, R10, 0x8000_0000u32 as i32 as i64);
                            emit_movd_gpr_to_xmm(code, false, XMM_SCRATCH2, R10);
                            emit_0f_rr_imm8(code, 0xC6, XMM_SCRATCH2, XMM_SCRATCH2, 0x00);
                            emit_movups_rr(code, XMM_SCRATCH0, xs);
                            emit_0f_rr(code, false, 0x57, XMM_SCRATCH0, XMM_SCRATCH2); // xorps
                        }
                        SimdLaneKind::F64x2 => {
                            emit_mov_imm(code, true, R10, 0x8000_0000_0000_0000u64 as i64);
                            emit_movd_gpr_to_xmm(code, true, XMM_SCRATCH2, R10);
                            emit_66_0f_rr(code, false, 0x14, XMM_SCRATCH2, XMM_SCRATCH2);
                            emit_movups_rr(code, XMM_SCRATCH0, xs);
                            emit_66_0f_rr(code, false, 0x57, XMM_SCRATCH0, XMM_SCRATCH2); // xorpd
                        }
                        _ => {
                            emit_66_0f_rr(code, false, 0xEF, XMM_SCRATCH2, XMM_SCRATCH2); // zero
                            let sub_opc = match kind.lane_bytes() {
                                1 => 0xF8, // psubb
                                2 => 0xF9, // psubw
                                4 => 0xFA, // psubd
                                _ => 0xFB, // psubq
                            };
                            emit_66_0f_rr(code, false, sub_opc, XMM_SCRATCH2, xs);
                            emit_movups_rr(code, XMM_SCRATCH0, XMM_SCRATCH2);
                        }
                    }
                    emit_movups_rr(code, xd, XMM_SCRATCH0);
                    x86_store_fpr_if_spilled(code, frame, func, inst.dst, xd);
                }
                SimdUnaryOp::BitNot => {
                    let xd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                    emit_66_0f_rr(code, false, 0x76, XMM_SCRATCH2, XMM_SCRATCH2); // pcmpeqd all-ones
                    emit_66_0f_rr(code, false, 0xEF, XMM_SCRATCH2, xs); // pxor
                    emit_movups_rr(code, xd, XMM_SCRATCH2);
                    x86_store_fpr_if_spilled(code, frame, func, inst.dst, xd);
                }
                SimdUnaryOp::Abs => {
                    let xd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                    match kind {
                        SimdLaneKind::F32x4 => {
                            emit_mov_imm(code, false, R10, 0x7FFF_FFFF);
                            emit_movd_gpr_to_xmm(code, false, XMM_SCRATCH2, R10);
                            emit_0f_rr_imm8(code, 0xC6, XMM_SCRATCH2, XMM_SCRATCH2, 0x00);
                            emit_0f_rr(code, false, 0x54, XMM_SCRATCH2, xs); // andps
                        }
                        SimdLaneKind::F64x2 => {
                            emit_mov_imm(code, true, R10, 0x7FFF_FFFF_FFFF_FFFF);
                            emit_movd_gpr_to_xmm(code, true, XMM_SCRATCH2, R10);
                            emit_66_0f_rr(code, false, 0x14, XMM_SCRATCH2, XMM_SCRATCH2);
                            emit_66_0f_rr(code, false, 0x54, XMM_SCRATCH2, xs); // andpd
                        }
                        SimdLaneKind::I8x16 => {
                            emit_66_0f38_rr(code, false, 0x1C, XMM_SCRATCH2, xs); // pabsb (SSSE3)
                        }
                        SimdLaneKind::I16x8 => {
                            emit_66_0f38_rr(code, false, 0x1D, XMM_SCRATCH2, xs); // pabsw (SSSE3)
                        }
                        SimdLaneKind::I32x4 => {
                            emit_66_0f38_rr(code, false, 0x1E, XMM_SCRATCH2, xs); // pabsd (SSSE3)
                        }
                        SimdLaneKind::I64x2 => {
                            emit_66_0f_rr(code, false, 0xEF, XMM_SCRATCH2, XMM_SCRATCH2);
                            for lane in 0..2u8 {
                                x86_extract_int_lane(code, SimdLaneKind::I64x2, R10, xs, lane);
                                emit_mov_reg(code, true, R11, R10);
                                emit_unary_rm(code, true, 0xF7, 3, R11); // negq %r11
                                emit_alu_rr(code, true, 0x85, R10, R10); // testq %r10, %r10
                                emit_0f_rr(code, true, 0x48, R10, R11); // cmovsq %r11, %r10
                                x86_insert_int_lane(code, SimdLaneKind::I64x2, XMM_SCRATCH2, R10, lane);
                            }
                        }
                        _ => {
                            emit_movups_rr(code, XMM_SCRATCH2, xs);
                        }
                    }
                    emit_movups_rr(code, xd, XMM_SCRATCH2);
                    x86_store_fpr_if_spilled(code, frame, func, inst.dst, xd);
                }
                SimdUnaryOp::Sqrt => {
                    let xd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                    if kind == SimdLaneKind::F64x2 {
                        emit_66_0f_rr(code, false, 0x51, xd, xs); // sqrtpd
                    } else {
                        emit_0f_rr(code, false, 0x51, xd, xs); // sqrtps
                    }
                    x86_store_fpr_if_spilled(code, frame, func, inst.dst, xd);
                }
                SimdUnaryOp::CvtS32ToF32 => {
                    let xd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                    emit_0f_rr(code, false, 0x5B, xd, xs); // cvtdq2ps
                    x86_store_fpr_if_spilled(code, frame, func, inst.dst, xd);
                }
                SimdUnaryOp::CvtF32ToS32 => {
                    let xd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                    code.push(0xF3);
                    emit_0f_rr(code, false, 0x5B, xd, xs); // cvttps2dq
                    x86_store_fpr_if_spilled(code, frame, func, inst.dst, xd);
                }
                SimdUnaryOp::CvtU32ToF32 => {
                    // Exact IEEE-754 single-rounded `uint32_t -> float` across all 4 lanes via 64-bit `cvtsi2ssq`.
                    emit_66_0f_rr(code, false, 0xEF, XMM_SCRATCH2, XMM_SCRATCH2);
                    for lane in 0..4u8 {
                        x86_extract_int_lane(code, SimdLaneKind::U32x4, R10, xs, lane);
                        code.push(0xF3);
                        emit_0f_rr(code, true, 0x2A, XMM_SCRATCH1, R10); // cvtsi2ssq r10, xmm15
                        emit_66_0f3a_rr_imm8(
                            code,
                            false,
                            0x21,
                            XMM_SCRATCH2,
                            XMM_SCRATCH1,
                            lane << 4,
                        );
                    }
                    let xd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                    emit_movups_rr(code, xd, XMM_SCRATCH2);
                    x86_store_fpr_if_spilled(code, frame, func, inst.dst, xd);
                }
                SimdUnaryOp::CvtF32ToU32 => {
                    // Exact truncating `float -> uint32_t` across all 4 lanes via 64-bit `cvttss2siq`.
                    emit_66_0f_rr(code, false, 0xEF, XMM_SCRATCH2, XMM_SCRATCH2);
                    for lane in 0..4u8 {
                        emit_66_0f_rr_imm8(code, false, 0x70, XMM_SCRATCH1, xs, lane);
                        code.push(0xF3);
                        emit_0f_rr(code, true, 0x2C, R10, XMM_SCRATCH1); // cvttss2siq xmm15, r10
                        x86_insert_int_lane(code, SimdLaneKind::U32x4, XMM_SCRATCH2, R10, lane);
                    }
                    let xd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                    emit_movups_rr(code, xd, XMM_SCRATCH2);
                    x86_store_fpr_if_spilled(code, frame, func, inst.dst, xd);
                }
                SimdUnaryOp::HAddAll => match kind {
                    SimdLaneKind::F32x4 => {
                        emit_movups_rr(code, XMM_SCRATCH2, xs);
                        // Pair 1: add high 64b (`[2, 3]`) into low 64b (`[0, 1]`)
                        emit_66_0f_rr_imm8(code, false, 0x70, XMM_SCRATCH1, XMM_SCRATCH2, 0xEE);
                        emit_0f_rr(code, false, 0x58, XMM_SCRATCH2, XMM_SCRATCH1); // addps
                        // Pair 2: add lane 1 into lane 0
                        emit_66_0f_rr_imm8(code, false, 0x70, XMM_SCRATCH1, XMM_SCRATCH2, 0x55);
                        emit_sse_fp(code, false, 0x58, XMM_SCRATCH2, XMM_SCRATCH1); // addss
                        let xd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                        emit_mov_fp_reg(code, false, xd, XMM_SCRATCH2);
                        x86_store_fpr_if_spilled(code, frame, func, inst.dst, xd);
                    }
                    SimdLaneKind::F64x2 => {
                        emit_movups_rr(code, XMM_SCRATCH2, xs);
                        emit_66_0f_rr_imm8(code, false, 0x70, XMM_SCRATCH1, XMM_SCRATCH2, 0xEE);
                        emit_sse_fp(code, true, 0x58, XMM_SCRATCH2, XMM_SCRATCH1); // addsd
                        let xd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                        emit_mov_fp_reg(code, true, xd, XMM_SCRATCH2);
                        x86_store_fpr_if_spilled(code, frame, func, inst.dst, xd);
                    }
                    _ => {
                        let is64_lane = kind.lane_bytes() == 8;
                        emit_mov_imm(code, is64_lane, R11, 0);
                        for lane in 0..kind.lanes() {
                            x86_extract_int_lane(code, kind, R10, xs, lane);
                            emit_alu_rr(code, is64_lane, 0x01, R11, R10); // add
                        }
                        match kind {
                            SimdLaneKind::I8x16 => emit_ext_rr(code, false, 0xBE, R11, R11),
                            SimdLaneKind::U8x16 => emit_ext_rr(code, false, 0xB6, R11, R11),
                            SimdLaneKind::I16x8 => emit_ext_rr(code, false, 0xBF, R11, R11),
                            SimdLaneKind::U16x8 => emit_ext_rr(code, false, 0xB7, R11, R11),
                            _ => {}
                        }
                        let rd = x86_dst_gpr(frame, inst.dst, R10);
                        if rd != R11 {
                            emit_mov_reg(code, is64_lane, rd, R11);
                        }
                        x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
                    }
                },
                SimdUnaryOp::MoveMask8 => {
                    let rd = x86_dst_gpr(frame, inst.dst, R10);
                    emit_66_0f_rr(code, false, 0xD7, rd, xs); // pmovmskb
                    x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
                }
                SimdUnaryOp::MoveMaskPs => {
                    let rd = x86_dst_gpr(frame, inst.dst, R10);
                    emit_0f_rr(code, false, 0x50, rd, xs); // movmskps
                    x86_store_gpr_if_spilled(code, frame, inst.dst, rd);
                }
            }
        }
        MirOp::SimdBinary => {
            let (bop, kind) = unpack_simd_bin(inst.aux);
            let xa = x86_load_fpr(code, frame, func, inst.src0, XMM_SCRATCH0);

            if matches!(bop, SimdBinOp::ShlScalar | SimdBinOp::ShrScalar) {
                let rcnt = x86_load_gpr(code, frame, inst.src1, R10);
                let is_shl = bop == SimdBinOp::ShlScalar;
                if matches!(
                    (kind, is_shl),
                    (SimdLaneKind::I16x8 | SimdLaneKind::U16x8, _)
                        | (SimdLaneKind::I32x4 | SimdLaneKind::U32x4, _)
                        | (SimdLaneKind::I64x2 | SimdLaneKind::U64x2, true)
                        | (SimdLaneKind::U64x2, false)
                ) {
                    // `movd` from 32-bit GPR zero-extends to 128 bits so `xmm15[63:0] == (uint32_t)rcnt`!
                    emit_mov_reg(code, false, R10, rcnt);
                    emit_movd_gpr_to_xmm(code, false, XMM_SCRATCH1, R10);
                    emit_movups_rr(code, XMM_SCRATCH2, xa);
                    let sh_opc = match (kind, is_shl, kind.is_unsigned()) {
                        (SimdLaneKind::I16x8 | SimdLaneKind::U16x8, true, _) => 0xF1,  // psllw
                        (SimdLaneKind::I32x4 | SimdLaneKind::U32x4, true, _) => 0xF2,  // pslld
                        (SimdLaneKind::I64x2 | SimdLaneKind::U64x2, true, _) => 0xF3,  // psllq
                        (SimdLaneKind::U16x8, false, true) => 0xD1,                     // psrlw
                        (SimdLaneKind::I16x8, false, false) => 0xE1,                    // psraw
                        (SimdLaneKind::U32x4, false, true) => 0xD2,                     // psrld
                        (SimdLaneKind::I32x4, false, false) => 0xE2,                    // psrad
                        (SimdLaneKind::U64x2, false, true) => 0xD3,                     // psrlq
                        _ => unreachable!(),
                    };
                    emit_66_0f_rr(code, false, sh_opc, XMM_SCRATCH2, XMM_SCRATCH1);
                } else {
                    // `I8x16`/`U8x16` or signed `I64x2` arithmetic `>>` via GPR `%cl` shift.
                    // Clamp `(uint32_t)rcnt` to `min(rcnt, max_shift)` so counts `>= lane_bits`
                    // zero or sign-saturate instead of wrapping modulo 32/64 in `%cl`!
                    let is64_lane = kind.lane_bytes() == 8;
                    let max_cl: i32 = if is64_lane { 63 } else { 31 };
                    emit_mov_reg(code, false, RCX, rcnt);
                    emit_mov_imm(code, false, R10, max_cl as i64);
                    emit_alu_rr(code, false, 0x39, RCX, R10); // cmpl %r10d, %ecx
                    emit_0f_rr(code, false, 0x47, RCX, R10); // cmoval %r10d, %ecx
                    emit_66_0f_rr(code, false, 0xEF, XMM_SCRATCH2, XMM_SCRATCH2);
                    let subop = if is_shl {
                        4
                    } else if kind.is_unsigned() {
                        5
                    } else {
                        7
                    };
                    for lane in 0..kind.lanes() {
                        x86_extract_int_lane(code, kind, R11, xa, lane);
                        emit_unary_rm(code, is64_lane, 0xD3, subop, R11);
                        x86_insert_int_lane(code, kind, XMM_SCRATCH2, R11, lane);
                    }
                }
                let xd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
                emit_movups_rr(code, xd, XMM_SCRATCH2);
                x86_store_fpr_if_spilled(code, frame, func, inst.dst, xd);
                return Ok(());
            }

            let xb = x86_load_fpr(code, frame, func, inst.src1, XMM_SCRATCH1);
            emit_movups_rr(code, XMM_SCRATCH2, xa);

            match bop {
                SimdBinOp::Add => match kind {
                    SimdLaneKind::F32x4 => emit_0f_rr(code, false, 0x58, XMM_SCRATCH2, xb),
                    SimdLaneKind::F64x2 => emit_66_0f_rr(code, false, 0x58, XMM_SCRATCH2, xb),
                    _ => {
                        let opc = match kind.lane_bytes() {
                            1 => 0xFC,
                            2 => 0xFD,
                            4 => 0xFE,
                            _ => 0xD4,
                        };
                        emit_66_0f_rr(code, false, opc, XMM_SCRATCH2, xb);
                    }
                },
                SimdBinOp::Sub => match kind {
                    SimdLaneKind::F32x4 => emit_0f_rr(code, false, 0x5C, XMM_SCRATCH2, xb),
                    SimdLaneKind::F64x2 => emit_66_0f_rr(code, false, 0x5C, XMM_SCRATCH2, xb),
                    _ => {
                        let opc = match kind.lane_bytes() {
                            1 => 0xF8,
                            2 => 0xF9,
                            4 => 0xFA,
                            _ => 0xFB,
                        };
                        emit_66_0f_rr(code, false, opc, XMM_SCRATCH2, xb);
                    }
                },
                SimdBinOp::Mul => match kind {
                    SimdLaneKind::F32x4 => emit_0f_rr(code, false, 0x59, XMM_SCRATCH2, xb),
                    SimdLaneKind::F64x2 => emit_66_0f_rr(code, false, 0x59, XMM_SCRATCH2, xb),
                    SimdLaneKind::I16x8 | SimdLaneKind::U16x8 => {
                        emit_66_0f_rr(code, false, 0xD5, XMM_SCRATCH2, xb); // pmullw
                    }
                    SimdLaneKind::I32x4 | SimdLaneKind::U32x4 => {
                        emit_66_0f38_rr(code, false, 0x40, XMM_SCRATCH2, xb); // pmulld (SSE4.1)
                    }
                    _ => {
                        let is64_lane = kind.lane_bytes() == 8;
                        for lane in 0..kind.lanes() {
                            x86_extract_int_lane(code, kind, R10, xa, lane);
                            x86_extract_int_lane(code, kind, R11, xb, lane);
                            emit_imul_rr(code, is64_lane, R10, R11);
                            x86_insert_int_lane(code, kind, XMM_SCRATCH2, R10, lane);
                        }
                    }
                },
                SimdBinOp::Div => match kind {
                    SimdLaneKind::F32x4 => emit_0f_rr(code, false, 0x5E, XMM_SCRATCH2, xb),
                    SimdLaneKind::F64x2 => emit_66_0f_rr(code, false, 0x5E, XMM_SCRATCH2, xb),
                    _ => {
                        let is64_lane = kind.lane_bytes() == 8;
                        for lane in 0..kind.lanes() {
                            x86_extract_int_lane(code, kind, RAX, xa, lane);
                            x86_extract_int_lane(code, kind, R11, xb, lane);
                            if kind.is_unsigned() {
                                emit_alu_rr(code, false, 0x31, RDX, RDX);
                                emit_unary_rm(code, is64_lane, 0xF7, 6, R11);
                            } else {
                                if is64_lane {
                                    code.extend_from_slice(&[0x48, 0x99]);
                                } else {
                                    code.push(0x99);
                                }
                                emit_unary_rm(code, is64_lane, 0xF7, 7, R11);
                            }
                            x86_insert_int_lane(code, kind, XMM_SCRATCH2, RAX, lane);
                        }
                    }
                },
                SimdBinOp::And => emit_66_0f_rr(code, false, 0xDB, XMM_SCRATCH2, xb),
                SimdBinOp::Or => emit_66_0f_rr(code, false, 0xEB, XMM_SCRATCH2, xb),
                SimdBinOp::Xor => emit_66_0f_rr(code, false, 0xEF, XMM_SCRATCH2, xb),
                SimdBinOp::AndNot => {
                    // `SimdBinOp::AndNot` is `xa & ~xb`; SSE2 `pandn dst, src` computes `(~dst) & src`!
                    emit_movups_rr(code, XMM_SCRATCH2, xb);
                    emit_66_0f_rr(code, false, 0xDF, XMM_SCRATCH2, xa); // pandn
                }
                SimdBinOp::Shl | SimdBinOp::Shr => {
                    let is_shl = bop == SimdBinOp::Shl;
                    let is64_lane = kind.lane_bytes() == 8;
                    let subop = if is_shl {
                        4
                    } else if kind.is_unsigned() {
                        5
                    } else {
                        7
                    };
                    for lane in 0..kind.lanes() {
                        x86_extract_int_lane(code, kind, R11, xa, lane);
                        x86_extract_int_lane(code, kind, RCX, xb, lane);
                        emit_unary_rm(code, is64_lane, 0xD3, subop, R11);
                        x86_insert_int_lane(code, kind, XMM_SCRATCH2, R11, lane);
                    }
                }
                SimdBinOp::CmpEq | SimdBinOp::CmpNe => {
                    let is_ne = bop == SimdBinOp::CmpNe;
                    match kind {
                        SimdLaneKind::F32x4 => {
                            emit_0f_rr_imm8(
                                code,
                                0xC2,
                                XMM_SCRATCH2,
                                xb,
                                if is_ne { 4 } else { 0 },
                            );
                        }
                        SimdLaneKind::F64x2 => {
                            emit_66_0f_rr_imm8(
                                code,
                                false,
                                0xC2,
                                XMM_SCRATCH2,
                                xb,
                                if is_ne { 4 } else { 0 },
                            );
                        }
                        SimdLaneKind::I64x2 | SimdLaneKind::U64x2 => {
                            emit_66_0f38_rr(code, false, 0x29, XMM_SCRATCH2, xb); // pcmpeqq
                            if is_ne {
                                emit_66_0f_rr(code, false, 0x76, XMM_MASK0, XMM_MASK0);
                                emit_66_0f_rr(code, false, 0xEF, XMM_SCRATCH2, XMM_MASK0);
                            }
                        }
                        _ => {
                            let eq_opc = match kind.lane_bytes() {
                                1 => 0x74,
                                2 => 0x75,
                                _ => 0x76,
                            };
                            emit_66_0f_rr(code, false, eq_opc, XMM_SCRATCH2, xb);
                            if is_ne {
                                emit_66_0f_rr(code, false, 0x76, XMM_MASK0, XMM_MASK0);
                                emit_66_0f_rr(code, false, 0xEF, XMM_SCRATCH2, XMM_MASK0);
                            }
                        }
                    }
                }
                SimdBinOp::CmpGt | SimdBinOp::CmpGe => {
                    let is_ge = bop == SimdBinOp::CmpGe;
                    match kind {
                        SimdLaneKind::F32x4 => {
                            // `xa > xb` <=> `xb < xa` (`cmpps $1`), `xa >= xb` <=> `xb <= xa` (`cmpps $2`)!
                            emit_movups_rr(code, XMM_SCRATCH2, xb);
                            emit_0f_rr_imm8(
                                code,
                                0xC2,
                                XMM_SCRATCH2,
                                xa,
                                if is_ge { 2 } else { 1 },
                            );
                        }
                        SimdLaneKind::F64x2 => {
                            emit_movups_rr(code, XMM_SCRATCH2, xb);
                            emit_66_0f_rr_imm8(
                                code,
                                false,
                                0xC2,
                                XMM_SCRATCH2,
                                xa,
                                if is_ge { 2 } else { 1 },
                            );
                        }
                        SimdLaneKind::I8x16 | SimdLaneKind::I16x8 | SimdLaneKind::I32x4 => {
                            let gt_opc = match kind.lane_bytes() {
                                1 => 0x64,
                                2 => 0x65,
                                _ => 0x66,
                            };
                            if is_ge {
                                // `xa >= xb` <=> `~(xb > xa)`
                                emit_movups_rr(code, XMM_SCRATCH2, xb);
                                emit_66_0f_rr(code, false, gt_opc, XMM_SCRATCH2, xa);
                                emit_66_0f_rr(code, false, 0x76, XMM_MASK0, XMM_MASK0);
                                emit_66_0f_rr(code, false, 0xEF, XMM_SCRATCH2, XMM_MASK0);
                            } else {
                                emit_66_0f_rr(code, false, gt_opc, XMM_SCRATCH2, xb);
                            }
                        }
                        SimdLaneKind::U8x16 | SimdLaneKind::U16x8 | SimdLaneKind::U32x4 => {
                            // `xa >=_u xb` <=> `pminu(xa, xb) == xb`; `xa >_u xb` <=> `~(pminu(xa, xb) == xa)`!
                            match kind {
                                SimdLaneKind::U8x16 => {
                                    emit_66_0f_rr(code, false, 0xDA, XMM_SCRATCH2, xb); // pminub
                                }
                                SimdLaneKind::U16x8 => {
                                    emit_66_0f38_rr(code, false, 0x3A, XMM_SCRATCH2, xb); // pminuw
                                }
                                _ => {
                                    emit_66_0f38_rr(code, false, 0x3B, XMM_SCRATCH2, xb); // pminud
                                }
                            }
                            let eq_opc = match kind.lane_bytes() {
                                1 => 0x74,
                                2 => 0x75,
                                _ => 0x76,
                            };
                            if is_ge {
                                emit_66_0f_rr(code, false, eq_opc, XMM_SCRATCH2, xb);
                            } else {
                                emit_66_0f_rr(code, false, eq_opc, XMM_SCRATCH2, xa);
                                emit_66_0f_rr(code, false, 0x76, XMM_MASK0, XMM_MASK0);
                                emit_66_0f_rr(code, false, 0xEF, XMM_SCRATCH2, XMM_MASK0);
                            }
                        }
                        SimdLaneKind::I64x2 | SimdLaneKind::U64x2 => {
                            let setcc = match (kind.is_unsigned(), is_ge) {
                                (false, false) => 0x9F, // setg
                                (false, true) => 0x9D,  // setge
                                (true, false) => 0x97,  // seta
                                (true, true) => 0x93,   // setae
                            };
                            for lane in 0..2u8 {
                                x86_extract_int_lane(code, kind, R10, xa, lane);
                                x86_extract_int_lane(code, kind, R11, xb, lane);
                                emit_alu_rr(code, true, 0x39, R10, R11); // cmpq r11, r10
                                code.extend_from_slice(&[0x0F, setcc, 0xC0]); // setcc %al
                                code.extend_from_slice(&[0x48, 0x0F, 0xB6, 0xC0]); // movzbq %al, %rax
                                emit_unary_rm(code, true, 0xF7, 3, RAX); // negq %rax -> 0 or -1
                                x86_insert_int_lane(code, kind, XMM_SCRATCH2, RAX, lane);
                            }
                        }
                    }
                }
                SimdBinOp::Min | SimdBinOp::Max => {
                    let is_max = bop == SimdBinOp::Max;
                    match kind {
                        SimdLaneKind::F32x4 => {
                            emit_0f_rr(code, false, if is_max { 0x5F } else { 0x5D }, XMM_SCRATCH2, xb);
                        }
                        SimdLaneKind::F64x2 => {
                            emit_66_0f_rr(
                                code,
                                false,
                                if is_max { 0x5F } else { 0x5D },
                                XMM_SCRATCH2,
                                xb,
                            );
                        }
                        SimdLaneKind::U8x16 => {
                            emit_66_0f_rr(
                                code,
                                false,
                                if is_max { 0xDE } else { 0xDA },
                                XMM_SCRATCH2,
                                xb,
                            );
                        }
                        SimdLaneKind::I16x8 => {
                            emit_66_0f_rr(
                                code,
                                false,
                                if is_max { 0xEE } else { 0xEA },
                                XMM_SCRATCH2,
                                xb,
                            );
                        }
                        SimdLaneKind::I8x16 => {
                            emit_66_0f38_rr(
                                code,
                                false,
                                if is_max { 0x3C } else { 0x38 },
                                XMM_SCRATCH2,
                                xb,
                            );
                        }
                        SimdLaneKind::U16x8 => {
                            emit_66_0f38_rr(
                                code,
                                false,
                                if is_max { 0x3E } else { 0x3A },
                                XMM_SCRATCH2,
                                xb,
                            );
                        }
                        SimdLaneKind::I32x4 => {
                            emit_66_0f38_rr(
                                code,
                                false,
                                if is_max { 0x3D } else { 0x39 },
                                XMM_SCRATCH2,
                                xb,
                            );
                        }
                        SimdLaneKind::U32x4 => {
                            emit_66_0f38_rr(
                                code,
                                false,
                                if is_max { 0x3F } else { 0x3B },
                                XMM_SCRATCH2,
                                xb,
                            );
                        }
                        SimdLaneKind::I64x2 | SimdLaneKind::U64x2 => {
                            let cmov_opc = match (kind.is_unsigned(), is_max) {
                                (false, true) => 0x4C,  // cmovl (if r10 < r11, r10 = r11)
                                (false, false) => 0x4F, // cmovg
                                (true, true) => 0x42,   // cmovb
                                (true, false) => 0x47,  // cmova
                            };
                            for lane in 0..2u8 {
                                x86_extract_int_lane(code, kind, R10, xa, lane);
                                x86_extract_int_lane(code, kind, R11, xb, lane);
                                emit_alu_rr(code, true, 0x39, R10, R11);
                                emit_0f_rr(code, true, cmov_opc, R10, R11);
                                x86_insert_int_lane(code, kind, XMM_SCRATCH2, R10, lane);
                            }
                        }
                    }
                }
                SimdBinOp::QAdd | SimdBinOp::QSub => {
                    let is_add = bop == SimdBinOp::QAdd;
                    match kind {
                        SimdLaneKind::I8x16 => {
                            emit_66_0f_rr(code, false, if is_add { 0xEC } else { 0xE8 }, XMM_SCRATCH2, xb);
                        }
                        SimdLaneKind::U8x16 => {
                            emit_66_0f_rr(code, false, if is_add { 0xDC } else { 0xD8 }, XMM_SCRATCH2, xb);
                        }
                        SimdLaneKind::I16x8 => {
                            emit_66_0f_rr(code, false, if is_add { 0xED } else { 0xE9 }, XMM_SCRATCH2, xb);
                        }
                        SimdLaneKind::U16x8 => {
                            emit_66_0f_rr(code, false, if is_add { 0xDD } else { 0xD9 }, XMM_SCRATCH2, xb);
                        }
                        _ => {
                            return Err(format!("saturating add/sub unsupported for {kind:?}"));
                        }
                    }
                }
                SimdBinOp::PairwiseAdd => match kind {
                    SimdLaneKind::F32x4 => {
                        // SSE3 `haddps`: `F2 [REX] 0F 7C /r`
                        code.push(0xF2);
                        emit_0f_rr(code, false, 0x7C, XMM_SCRATCH2, xb);
                    }
                    SimdLaneKind::I32x4 | SimdLaneKind::U32x4 => {
                        // SSSE3 `phaddd`: `66 [REX] 0F 38 02 /r`
                        emit_66_0f38_rr(code, false, 0x02, XMM_SCRATCH2, xb);
                    }
                    SimdLaneKind::I16x8 | SimdLaneKind::U16x8 => {
                        emit_66_0f38_rr(code, false, 0x01, XMM_SCRATCH2, xb); // phaddw
                    }
                    SimdLaneKind::F64x2 => {
                        code.push(0x66);
                        emit_0f_rr(code, false, 0x7C, XMM_SCRATCH2, xb); // haddpd
                    }
                    _ => {
                        return Err(format!("pairwise add unsupported for {kind:?}"));
                    }
                },
                SimdBinOp::ShlScalar | SimdBinOp::ShrScalar => unreachable!(),
            }

            let xd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
            emit_movups_rr(code, xd, XMM_SCRATCH2);
            x86_store_fpr_if_spilled(code, frame, func, inst.dst, xd);
        }
        MirOp::SimdShuffle32 => {
            let lanes = unpack_shuffle32(inst.aux);
            let xa = x86_load_fpr(code, frame, func, inst.src0, XMM_SCRATCH0);
            let xb = x86_load_fpr(code, frame, func, inst.src1, XMM_SCRATCH1);
            let xd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);

            if lanes.iter().all(|&m| m < 4) {
                let imm8 = (lanes[0] & 3)
                    | ((lanes[1] & 3) << 2)
                    | ((lanes[2] & 3) << 4)
                    | ((lanes[3] & 3) << 6);
                emit_66_0f_rr_imm8(code, false, 0x70, xd, xa, imm8); // pshufd
            } else if lanes.iter().all(|&m| m >= 4) {
                let imm8 = ((lanes[0] - 4) & 3)
                    | (((lanes[1] - 4) & 3) << 2)
                    | (((lanes[2] - 4) & 3) << 4)
                    | (((lanes[3] - 4) & 3) << 6);
                emit_66_0f_rr_imm8(code, false, 0x70, xd, xb, imm8); // pshufd
            } else if lanes[0] < 4 && lanes[1] < 4 && lanes[2] >= 4 && lanes[3] >= 4 {
                let imm8 = (lanes[0] & 3)
                    | ((lanes[1] & 3) << 2)
                    | (((lanes[2] - 4) & 3) << 4)
                    | (((lanes[3] - 4) & 3) << 6);
                emit_movups_rr(code, XMM_SCRATCH2, xa);
                emit_0f_rr_imm8(code, 0xC6, XMM_SCRATCH2, xb, imm8); // shufps
                emit_movups_rr(code, xd, XMM_SCRATCH2);
            } else {
                emit_66_0f_rr(code, false, 0xEF, XMM_SCRATCH2, XMM_SCRATCH2);
                for (dst_lane, &m) in lanes.iter().enumerate() {
                    let (src_x, src_l) = if m < 4 { (xa, m) } else { (xb, m - 4) };
                    let ins_imm = ((src_l & 3) << 6) | ((dst_lane as u8 & 3) << 4);
                    emit_66_0f3a_rr_imm8(code, false, 0x21, XMM_SCRATCH2, src_x, ins_imm); // insertps
                }
                emit_movups_rr(code, xd, XMM_SCRATCH2);
            }
            x86_store_fpr_if_spilled(code, frame, func, inst.dst, xd);
        }
        MirOp::SimdExtBytes => {
            let byte_off = (inst.aux & 0x1F) as u8;
            let xa = x86_load_fpr(code, frame, func, inst.src0, XMM_SCRATCH0);
            let xb = x86_load_fpr(code, frame, func, inst.src1, XMM_SCRATCH1);
            let xd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
            if byte_off == 0 {
                emit_movups_rr(code, xd, xa);
            } else if byte_off >= 16 {
                emit_movups_rr(code, xd, xb);
            } else {
                // SSSE3 `palignr dst(high=xb), src(low=xa), byte_off`: `((xb << 128) | xa) >> (byte_off * 8)`!
                emit_movups_rr(code, XMM_SCRATCH2, xb);
                emit_66_0f3a_rr_imm8(code, false, 0x0F, XMM_SCRATCH2, xa, byte_off);
                emit_movups_rr(code, xd, XMM_SCRATCH2);
            }
            x86_store_fpr_if_spilled(code, frame, func, inst.dst, xd);
        }
        MirOp::SimdTernaryAcc => {
            let (top, kind) = unpack_simd_ternary(inst.aux);
            // Load pre-copied 3rd operand (`acc` or `mask`) into `XMM_SCRATCH2` (never colliding
            // with `XMM_SCRATCH0`, `XMM_SCRATCH1`, or `XMM_MASK0`).
            let xthird = x86_load_fpr(code, frame, func, inst.dst, XMM_SCRATCH2);
            if xthird != XMM_SCRATCH2 {
                emit_movups_rr(code, XMM_SCRATCH2, xthird);
            }
            let xa = x86_load_fpr(code, frame, func, inst.src0, XMM_SCRATCH0);
            let xb = x86_load_fpr(code, frame, func, inst.src1, XMM_SCRATCH1);

            match top {
                SimdTernaryOp::Fma | SimdTernaryOp::Fms => {
                    // `XMM_SCRATCH2` holds `acc`; compute `prod = xa * xb` in `XMM_MASK0`, then `acc +/- prod`!
                    emit_movups_rr(code, XMM_MASK0, xa);
                    if kind == SimdLaneKind::F64x2 {
                        emit_66_0f_rr(code, false, 0x59, XMM_MASK0, xb); // mulpd
                        let opc = if top == SimdTernaryOp::Fma { 0x58 } else { 0x5C };
                        emit_66_0f_rr(code, false, opc, XMM_SCRATCH2, XMM_MASK0);
                    } else {
                        emit_0f_rr(code, false, 0x59, XMM_MASK0, xb); // mulps
                        let opc = if top == SimdTernaryOp::Fma { 0x58 } else { 0x5C };
                        emit_0f_rr(code, false, opc, XMM_SCRATCH2, XMM_MASK0);
                    }
                }
                SimdTernaryOp::BitSelect => {
                    // `XMM_SCRATCH2` holds `mask`; result = `(xa & mask) | (xb & ~mask)`.
                    emit_movups_rr(code, XMM_MASK0, XMM_SCRATCH2);
                    emit_66_0f_rr(code, false, 0xDB, XMM_MASK0, xa); // pand(mask, xa)
                    emit_66_0f_rr(code, false, 0xDF, XMM_SCRATCH2, xb); // pandn(mask, xb) = (~mask) & xb
                    emit_66_0f_rr(code, false, 0xEB, XMM_SCRATCH2, XMM_MASK0); // por
                }
                SimdTernaryOp::Blendv8 | SimdTernaryOp::Blendv32 | SimdTernaryOp::Blendv64 => {
                    // `XMM_SCRATCH2` holds `mask`, `xa` = `if_true` (MSB=1), `xb` = `if_false` (MSB=0).
                    // SSE4.1 `pblendvb` / `blendvps` / `blendvpd dst(if_false), src(if_true), <xmm0>`!
                    emit_movups_rr(code, XMM_MASK0, XMM_SCRATCH2);
                    emit_movups_rr(code, XMM_SCRATCH2, xb);
                    let opc3 = match top {
                        SimdTernaryOp::Blendv8 => 0x10,  // pblendvb
                        SimdTernaryOp::Blendv32 => 0x14, // blendvps
                        _ => 0x15,                       // blendvpd
                    };
                    emit_66_0f38_rr(code, false, opc3, XMM_SCRATCH2, xa);
                }
            }
            let xd = x86_dst_fpr(frame, inst.dst, XMM_SCRATCH0);
            emit_movups_rr(code, xd, XMM_SCRATCH2);
            x86_store_fpr_if_spilled(code, frame, func, inst.dst, xd);
        }
        _ => unreachable!(),
    }
    Ok(())
}
