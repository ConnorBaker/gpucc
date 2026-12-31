//! Columnar Mid-Level SSA IR (`mir` Dialect), `-O2`-Style Optimizer, Pass 5 Liveness,
//! and Host / GPU Device (`gpu.module`) Module Splitter.
//!
//! Every `MirInst` is a fixed-width **16-byte `#[repr(C)]`** columnar record.

use std::collections::HashMap;

use crate::algebra::{ComputeBackend, SequentialBackend};
use crate::elf_obj::{DataObject, EmbeddedFatbin};
use crate::hir::{
    ExecSpace, HirBinOp, HirFunc, HirLValue, HirModule, HirOpId, HirOpKind, HirStmt, HirStmtId,
    HirSymId, HirType, HirTypeTable, HirUnaryOp, HirVarStorage, SymLinkage, TypeId,
};
use crate::layout_euler::align_up;
use crate::liveness::{analyze_liveness, LivenessBlock, LivenessResult, LivenessTransfer};

pub const NO_VREG: u32 = u32::MAX;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MirType {
    Void = 0,
    I8 = 1,
    I32 = 2,
    I64 = 3,
    U64 = 4,
    F32 = 5,
    Ptr = 6,
}

impl MirType {
    pub fn from_hir(ty: TypeId, types: &HirTypeTable) -> Self {
        match types.get(ty) {
            HirType::Void => Self::Void,
            HirType::I8 => Self::I8,
            HirType::I32 | HirType::U32 => Self::I32,
            HirType::I64 => Self::I64,
            HirType::U64 => Self::U64,
            HirType::F32 => Self::F32,
            HirType::Ptr(_) | HirType::Struct(_) => Self::Ptr,
        }
    }

    #[inline]
    pub fn is_float(self) -> bool {
        self == Self::F32
    }

    #[inline]
    pub fn is_64bit(self) -> bool {
        matches!(self, Self::I64 | Self::U64 | Self::Ptr)
    }

    #[inline]
    pub fn byte_size(self) -> u32 {
        match self {
            Self::Void => 0,
            Self::I8 => 1,
            Self::I32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::Ptr => 8,
        }
    }
}

#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MirCond {
    Eq = 0,
    Ne = 1,
    SLt = 2,
    SLe = 3,
    SGt = 4,
    SGe = 5,
    ULt = 6,
    ULe = 7,
    UGt = 8,
    UGe = 9,
}

impl MirCond {
    pub fn from_u16(v: u16) -> Self {
        match v {
            0 => Self::Eq,
            1 => Self::Ne,
            2 => Self::SLt,
            3 => Self::SLe,
            4 => Self::SGt,
            5 => Self::SGe,
            6 => Self::ULt,
            7 => Self::ULe,
            8 => Self::UGt,
            _ => Self::UGe,
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MirOp {
    Nop = 0,
    /// `dst = (src1 << 32) | src0` (inline 64-bit integer constant)
    ConstInt = 1,
    /// `dst = f32::from_bits(src0)`
    ConstF32 = 2,
    /// `dst = &rodata_strings[src0]`
    GlobalAddr = 3,
    /// `dst = incoming_param(src0)`
    Param = 4,
    /// `dst = stack_slot_addr(slot_id = src0)`
    StackAddr = 5,
    /// `dst = src0`
    Copy = 6,
    /// `dst (Ptr) = &func.call_symbols[src0]` (address of function or global/bss data symbol)
    SymbolAddr = 7,

    // Binary arithmetic & bitwise
    Add = 10,
    Sub = 11,
    Mul = 12,
    SDiv = 13,
    UDiv = 14,
    SRem = 15,
    URem = 16,
    And = 17,
    Or = 18,
    Xor = 19,
    Shl = 20,
    AShr = 21,
    LShr = 22,

    // Unary & casts
    Neg = 30,
    BitNot = 31,
    SExt32To64 = 32,
    ZExt32To64 = 33,
    Trunc64To32 = 34,
    SIToF32 = 35,
    F32ToSI = 36,
    /// Sign-extend low 8 bits (`char`) into 32-bit (`I8`/`I32`) or 64-bit (`I64`/`U64`/`Ptr`)!
    SExt8 = 37,
    /// Copy incoming by-value struct parameter (`src0 = param_idx`, `src1 = byte_size`, `aux = align`)
    /// into local stack slot address `dst` (`dst` is read, not defined, or `dst = NO_VREG` & `src0 = dst_ptr`, `src1 = byte_size`, `aux = param_idx`).
    ParamStructCopy = 38,

    // Comparison: `dst (I32) = (src0 <MirCond(aux)> src1) ? 1 : 0`
    Cmp = 40,

    // Memory
    /// `dst = *(src0 + imm_byte_offset(src1))`
    Load = 50,
    /// `*(src0 + imm_byte_offset(aux)) = src1` (`dst = NO_VREG`)
    Store = 51,
    /// `dst (Ptr) = src0 (Ptr) + src1 (I64 byte offset)`
    PtrAdd = 52,

    // GPU Special Register (`aux = GpuBuiltin as u16`) & CUDA Memory Spaces
    GpuReadReg = 60,
    /// `dst (Ptr) = generic_ptr(func.shared_vars[src0])` (`cvta.shared.u64`)
    SharedAddr = 61,
    /// `dst (Ptr) = generic_ptr(const_var = func.call_symbols[src0])` (`cvta.const.u64`)
    ConstVarAddr = 62,

    // Function calls
    /// Stage call argument `aux` from `src0` immediately prior to `Call`.
    CallArg = 70,
    /// Stage by-value C `struct` call argument `aux`: `src0 (Ptr)` addresses a caller-owned,
    /// zero-padded temporary copy whose stack slot is rounded up to a multiple of 8 bytes, and
    /// `src1` packs `(log2(align) << 24) | byte_size` (see `MirInst::call_arg_struct`).
    CallArgStruct = 72,
    /// `dst = call symbols[src0](num_args = aux)`
    Call = 71,

    // Control flow terminators
    /// Unconditional branch to `block[src0]`
    Br = 80,
    /// Conditional branch: if `src0 != 0` goto `block[src1]` else goto `block[aux]`
    BrCond = 81,
    /// Return `src0` (or `NO_VREG` for `void`)
    Ret = 82,
}

/// Compact 16-byte `#[repr(C)]` flat SSA/columnar MIR instruction!
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MirInst {
    pub op: MirOp,
    pub ty: MirType,
    pub aux: u16,
    pub dst: u32,
    pub src0: u32,
    pub src1: u32,
}

const _: () = assert!(std::mem::size_of::<MirInst>() == 16);

impl MirInst {
    #[inline]
    pub fn const_int(dst: u32, ty: MirType, val: i64) -> Self {
        let bits = val as u64;
        Self {
            op: MirOp::ConstInt,
            ty,
            aux: 0,
            dst,
            src0: bits as u32,
            src1: (bits >> 32) as u32,
        }
    }

    /// Largest by-value `struct` size representable in a `CallArgStruct` (`src1` low 24 bits).
    pub const MAX_CALL_ARG_STRUCT_BYTES: u32 = (1 << 24) - 1;

    /// Build a `CallArgStruct` passing the `byte_size`/`align` struct at `*src_ptr` as argument `arg_idx`.
    #[inline]
    pub fn call_arg_struct(src_ptr: u32, arg_idx: u16, byte_size: u32, align: u32) -> Self {
        assert!(
            byte_size <= Self::MAX_CALL_ARG_STRUCT_BYTES,
            "by-value struct argument of {byte_size} bytes exceeds the 16 MiB `CallArgStruct` limit"
        );
        let align_log2 = align.max(1).next_power_of_two().trailing_zeros();
        Self {
            op: MirOp::CallArgStruct,
            ty: MirType::Ptr,
            aux: arg_idx,
            dst: NO_VREG,
            src0: src_ptr,
            src1: (align_log2 << 24) | byte_size,
        }
    }

    /// `(byte_size, align)` of the by-value struct staged by a `CallArgStruct`.
    #[inline]
    pub fn call_arg_struct_layout(&self) -> (u32, u32) {
        debug_assert_eq!(self.op, MirOp::CallArgStruct);
        (
            self.src1 & Self::MAX_CALL_ARG_STRUCT_BYTES,
            1u32 << (self.src1 >> 24),
        )
    }

    #[inline]
    pub fn const_int_val(&self) -> i64 {
        (((self.src1 as u64) << 32) | (self.src0 as u64)) as i64
    }

    #[inline]
    pub fn is_terminator(&self) -> bool {
        matches!(self.op, MirOp::Br | MirOp::BrCond | MirOp::Ret)
    }

    #[inline]
    pub fn has_side_effects(&self) -> bool {
        matches!(
            self.op,
            MirOp::Store
                | MirOp::ParamStructCopy
                | MirOp::CallArg
                | MirOp::CallArgStruct
                | MirOp::Call
                | MirOp::Br
                | MirOp::BrCond
                | MirOp::Ret
        )
    }

    /// Zero-allocation stack-resident operand use extraction `(uses[0..len], len)`.
    #[inline]
    pub fn inline_uses(&self) -> ([u32; 2], usize) {
        match self.op {
            MirOp::Nop
            | MirOp::ConstInt
            | MirOp::ConstF32
            | MirOp::GlobalAddr
            | MirOp::SymbolAddr
            | MirOp::Param
            | MirOp::StackAddr
            | MirOp::GpuReadReg
            | MirOp::SharedAddr
            | MirOp::ConstVarAddr
            | MirOp::Br
            | MirOp::Call => ([0, 0], 0),
            MirOp::Copy
            | MirOp::Neg
            | MirOp::BitNot
            | MirOp::SExt32To64
            | MirOp::ZExt32To64
            | MirOp::Trunc64To32
            | MirOp::SIToF32
            | MirOp::F32ToSI
            | MirOp::SExt8
            | MirOp::ParamStructCopy
            | MirOp::Load
            | MirOp::CallArg
            | MirOp::CallArgStruct
            | MirOp::BrCond => ([self.src0, 0], 1),
            MirOp::Ret => {
                if self.src0 != NO_VREG {
                    ([self.src0, 0], 1)
                } else {
                    ([0, 0], 0)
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
            | MirOp::Cmp
            | MirOp::Store
            | MirOp::PtrAdd => ([self.src0, self.src1], 2),
        }
    }

    pub fn uses_and_defs(&self) -> (Vec<u32>, Vec<u32>, bool) {
        let (u_arr, u_len) = self.inline_uses();
        let uses = u_arr[..u_len].to_vec();
        let defs = if self.dst != NO_VREG {
            vec![self.dst]
        } else {
            Vec::new()
        };
        (uses, defs, self.op == MirOp::Call)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MirStackSlot {
    pub size: u32,
    pub align: u32,
}

#[derive(Clone, Debug)]
pub struct MirSharedVar {
    pub name: String,
    pub size: u32,
    pub align: u32,
    pub is_extern_dynamic: bool,
}

#[derive(Clone, Debug)]
pub struct MirInlineAsm {
    pub template: String,
    pub is_volatile: bool,
    pub num_outputs: u16,
    pub output_via_ptrs: bool,
    pub output_is_readwrite: Vec<bool>,
    pub output_tys: Vec<MirType>,
}

#[derive(Clone, Debug)]
pub struct MirConstVar {
    pub name: String,
    pub byte_size: u32,
    pub align: u32,
    pub linkage: SymLinkage,
    pub is_extern: bool,
    pub init_bytes: Option<Vec<u8>>,
}

#[derive(Clone, Debug)]
pub struct MirBlock {
    pub start_inst: u32,
    pub inst_len: u32,
    pub succs: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct MirFunc {
    pub name: String,
    pub exec_space: ExecSpace,
    pub linkage: SymLinkage,
    pub ret_ty: MirType,
    pub param_tys: Vec<MirType>,
    /// `Some((size, align))` when parameter `i` is a by-value C `struct` parameter!
    pub param_struct_layouts: Vec<Option<(u32, u32)>>,
    pub vreg_types: Vec<MirType>,
    pub stack_slots: Vec<MirStackSlot>,
    pub shared_vars: Vec<MirSharedVar>,
    pub inline_asms: Vec<MirInlineAsm>,
    pub insts: Vec<MirInst>,
    pub blocks: Vec<MirBlock>,
    pub call_symbols: Vec<String>,
    pub liveness: Option<LivenessResult>,
}

#[derive(Clone, Debug)]
pub struct MirExtern {
    pub name: String,
    pub exec_space: ExecSpace,
    pub ret_ty: MirType,
    pub param_tys: Vec<MirType>,
    /// `Some((size, align))` when parameter `i` is a by-value C `struct` parameter (may be shorter
    /// than `param_tys` for synthesized runtime externs, which take no struct parameters).
    pub param_struct_layouts: Vec<Option<(u32, u32)>>,
}

#[derive(Clone, Debug)]
pub struct MirModule {
    pub funcs: Vec<MirFunc>,
    pub externs: Vec<MirExtern>,
    pub rodata_strings: Vec<String>,
    pub const_vars: Vec<MirConstVar>,
    pub data_objects: Vec<DataObject>,
    pub init_array_funcs: Vec<String>,
    pub embedded_fatbin: Option<EmbeddedFatbin>,
}

impl MirModule {
    /// Deterministic 64-bit FNV-1a fingerprint of this module's code and `__constant__` data.
    ///
    /// Used to derive module-unique device symbols for `static __global__` kernels (see
    /// [`device_kernel_symbol`]). Two modules only share a fingerprint when their device code is
    /// identical, in which case their same-named static kernels are interchangeable.
    pub fn content_fingerprint(&self) -> u64 {
        fn mix(h: &mut u64, bytes: &[u8]) {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
            // Length/terminator byte so adjacent fields cannot alias each other.
            *h ^= 0xff;
            *h = h.wrapping_mul(0x0100_0000_01b3);
        }
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for f in &self.funcs {
            mix(&mut h, f.name.as_bytes());
            mix(&mut h, &[f.ret_ty as u8, f.linkage as u8, f.exec_space as u8]);
            for &pty in &f.param_tys {
                mix(&mut h, &[pty as u8]);
            }
            for slot in &f.stack_slots {
                mix(&mut h, &slot.size.to_le_bytes());
            }
            for inst in &f.insts {
                let mut raw = [0u8; 16];
                raw[0] = inst.op as u8;
                raw[1] = inst.ty as u8;
                raw[2..4].copy_from_slice(&inst.aux.to_le_bytes());
                raw[4..8].copy_from_slice(&inst.dst.to_le_bytes());
                raw[8..12].copy_from_slice(&inst.src0.to_le_bytes());
                raw[12..16].copy_from_slice(&inst.src1.to_le_bytes());
                mix(&mut h, &raw);
            }
            for sym in &f.call_symbols {
                mix(&mut h, sym.as_bytes());
            }
            for asm in &f.inline_asms {
                mix(&mut h, format!("{asm:?}").as_bytes());
            }
        }
        for cv in &self.const_vars {
            mix(&mut h, cv.name.as_bytes());
            mix(&mut h, &cv.byte_size.to_le_bytes());
            if let Some(init) = &cv.init_bytes {
                mix(&mut h, init);
            }
        }
        for s in &self.rodata_strings {
            mix(&mut h, s.as_bytes());
        }
        h
    }

    /// Device-side symbol names of this module's functions, index-aligned with `funcs`
    /// (see [`device_kernel_symbol`]).
    pub fn device_symbols(&self) -> Vec<String> {
        let has_static_kernel = self
            .funcs
            .iter()
            .any(|f| f.exec_space == ExecSpace::GlobalKernel && f.linkage == SymLinkage::Local);
        let fp = if has_static_kernel {
            self.content_fingerprint()
        } else {
            0
        };
        self.funcs.iter().map(|f| device_kernel_symbol(f, fp)).collect()
    }
}

/// Device-side (PTX / `__cudaRegisterFunction`) symbol of `func`.
///
/// `static __global__` kernels are module-local `.entry` symbols. After an `-fgpu-rdc` `nvlink`
/// several TUs' static kernels share ONE device image and the CUDA runtime looks kernels up by
/// name, so two `static __global__ void k(...)` in different TUs would both resolve to whichever
/// `k` comes first. They therefore get a module-unique name
/// `__gpucc_static_<module fingerprint>_<name>`; every other function keeps its source name.
pub fn device_kernel_symbol(func: &MirFunc, module_fingerprint: u64) -> String {
    if func.exec_space == ExecSpace::GlobalKernel && func.linkage == SymLinkage::Local {
        format!("__gpucc_static_{module_fingerprint:016x}_{}", func.name)
    } else {
        func.name.clone()
    }
}

/// Heterogeneous Host + GPU Device (`gpu.module`) split result.
#[derive(Clone, Debug)]
pub struct SplitMirModules {
    pub host: MirModule,
    pub device: MirModule,
}

/// Lower `HirModule` into optimized columnar `MirModule` with Pass 5 liveness intervals.
pub fn lower_hir_to_mir<B: ComputeBackend>(hir: &HirModule, backend: &B) -> MirModule {
    let externs: Vec<MirExtern> = hir
        .extern_funcs
        .iter()
        .map(|ef| MirExtern {
            name: ef.name.clone(),
            exec_space: ef.exec_space,
            ret_ty: MirType::from_hir(ef.ret_ty, &hir.types),
            param_tys: ef
                .param_tys
                .iter()
                .map(|&t| MirType::from_hir(t, &hir.types))
                .collect(),
            param_struct_layouts: ef
                .param_tys
                .iter()
                .map(|&t| match *hir.types.get(t) {
                    HirType::Struct(sid) => {
                        let layout = &hir.types.structs[sid.0 as usize].layout;
                        Some((layout.total_size, layout.align))
                    }
                    _ => None,
                })
                .collect(),
        })
        .collect();

    let const_vars: Vec<MirConstVar> = hir
        .constant_vars
        .iter()
        .map(|cv| MirConstVar {
            name: cv.name.clone(),
            byte_size: cv.byte_size,
            align: cv.align,
            linkage: cv.linkage,
            is_extern: cv.is_extern,
            init_bytes: cv.init_bytes.clone(),
        })
        .collect();

    let funcs: Vec<MirFunc> = backend.parallel_compile_items(&hir.funcs, |_, hf| {
        let mut mf = lower_hir_func(hf, &hir.types, &hir.constant_vars);
        if hir.funcs.len() > 1 {
            optimize_and_analyze_mir_func(&mut mf, &SequentialBackend);
        } else {
            optimize_and_analyze_mir_func(&mut mf, backend);
        }
        mf
    });

    MirModule {
        funcs,
        externs,
        rodata_strings: hir.rodata_strings.clone(),
        const_vars,
        data_objects: Vec::new(),
        init_array_funcs: Vec::new(),
        embedded_fatbin: None,
    }
}

/// Split a `MirModule` into its **Host Module** and **GPU Device Module (`gpu.module`)**.
pub fn split_host_device(module: &MirModule) -> SplitMirModules {
    let mut host_funcs: Vec<MirFunc> = module
        .funcs
        .iter()
        .filter(|f| matches!(f.exec_space, ExecSpace::Host | ExecSpace::HostDevice))
        .cloned()
        .collect();
    for hf in &mut host_funcs {
        for inst in &mut hf.insts {
            if inst.op == MirOp::ConstVarAddr {
                inst.op = MirOp::SymbolAddr;
            }
        }
    }

    let device_funcs: Vec<MirFunc> = module
        .funcs
        .iter()
        .filter(|f| {
            matches!(
                f.exec_space,
                ExecSpace::GlobalKernel | ExecSpace::Device | ExecSpace::HostDevice
            )
        })
        .cloned()
        .collect();

    let host_externs: Vec<MirExtern> = module
        .externs
        .iter()
        .filter(|e| {
            matches!(
                e.exec_space,
                ExecSpace::Host | ExecSpace::HostDevice | ExecSpace::GlobalKernel
            )
        })
        .cloned()
        .collect();

    let device_externs: Vec<MirExtern> = module
        .externs
        .iter()
        .filter(|e| matches!(e.exec_space, ExecSpace::Device | ExecSpace::HostDevice))
        .cloned()
        .collect();

    SplitMirModules {
        host: MirModule {
            funcs: host_funcs,
            externs: host_externs,
            rodata_strings: module.rodata_strings.clone(),
            const_vars: Vec::new(),
            data_objects: module.data_objects.clone(),
            init_array_funcs: module.init_array_funcs.clone(),
            embedded_fatbin: module.embedded_fatbin.clone(),
        },
        device: MirModule {
            funcs: device_funcs,
            externs: device_externs,
            rodata_strings: Vec::new(),
            const_vars: module.const_vars.clone(),
            data_objects: Vec::new(),
            init_array_funcs: Vec::new(),
            embedded_fatbin: None,
        },
    }
}

// --- HIR -> MIR Structured CFG Lowering ---

#[derive(Clone, Copy, Debug)]
enum MirSymLoc {
    Vreg(u32),
    StackSlot { slot: u32, is_array: bool },
    SharedSlot { idx: u32, is_array: bool },
}

struct MirBuilder<'a> {
    hf: &'a HirFunc,
    types: &'a HirTypeTable,
    constant_vars: &'a [ crate::hir::HirConstantVar ],
    vreg_types: Vec<MirType>,
    stack_slots: Vec<MirStackSlot>,
    shared_vars: Vec<MirSharedVar>,
    inline_asms: Vec<MirInlineAsm>,
    sym_storage: Vec<MirSymLoc>,
    blocks_insts: Vec<Vec<MirInst>>,
    cur_bb: usize,
    call_symbols: Vec<String>,
    call_sym_map: HashMap<String, u32>,
}

impl<'a> MirBuilder<'a> {
    fn new_vreg(&mut self, ty: MirType) -> u32 {
        let id = self.vreg_types.len() as u32;
        self.vreg_types.push(ty);
        id
    }

    fn new_block(&mut self) -> usize {
        let id = self.blocks_insts.len();
        self.blocks_insts.push(Vec::new());
        id
    }

    fn is_cur_terminated(&self) -> bool {
        self.blocks_insts[self.cur_bb]
            .last()
            .map(|i| i.is_terminator())
            .unwrap_or(false)
    }

    fn emit(&mut self, inst: MirInst) {
        if !self.is_cur_terminated() {
            self.blocks_insts[self.cur_bb].push(inst);
        }
    }

    fn intern_callee(&mut self, name: &str) -> u32 {
        if let Some(&id) = self.call_sym_map.get(name) {
            return id;
        }
        let id = self.call_symbols.len() as u32;
        self.call_symbols.push(name.to_string());
        self.call_sym_map.insert(name.to_string(), id);
        id
    }

    fn sym_addr(&mut self, sym: HirSymId) -> u32 {
        match self.sym_storage[sym.0 as usize] {
            MirSymLoc::StackSlot { slot, .. } => {
                let ptr = self.new_vreg(MirType::Ptr);
                self.emit(MirInst {
                    op: MirOp::StackAddr,
                    ty: MirType::Ptr,
                    aux: 0,
                    dst: ptr,
                    src0: slot,
                    src1: 0,
                });
                ptr
            }
            MirSymLoc::SharedSlot { idx, .. } => {
                let ptr = self.new_vreg(MirType::Ptr);
                self.emit(MirInst {
                    op: MirOp::SharedAddr,
                    ty: MirType::Ptr,
                    aux: 0,
                    dst: ptr,
                    src0: idx,
                    src1: 0,
                });
                ptr
            }
            MirSymLoc::Vreg(_) => panic!("expected memory-backed symbol for `sym_addr`"),
        }
    }

    fn const_var_addr(&mut self, cvar_idx: u32) -> u32 {
        let cname = &self.constant_vars[cvar_idx as usize].name;
        let sid = self.intern_callee(cname);
        let ptr = self.new_vreg(MirType::Ptr);
        let op = if self.hf.exec_space == ExecSpace::Host {
            MirOp::SymbolAddr
        } else {
            MirOp::ConstVarAddr
        };
        self.emit(MirInst {
            op,
            ty: MirType::Ptr,
            aux: 0,
            dst: ptr,
            src0: sid,
            src1: 0,
        });
        ptr
    }

    fn store_to_hir_lvalue(&mut self, target: &HirLValue, val: u32, val_ty: MirType) {
        match target {
            HirLValue::Var(sym) => match self.sym_storage[sym.0 as usize] {
                MirSymLoc::Vreg(vreg) => {
                    if vreg != val {
                        self.emit(MirInst {
                            op: MirOp::Copy,
                            ty: val_ty,
                            aux: 0,
                            dst: vreg,
                            src0: val,
                            src1: 0,
                        });
                    }
                }
                MirSymLoc::StackSlot { .. } | MirSymLoc::SharedSlot { .. } => {
                    let addr = self.sym_addr(*sym);
                    self.emit(MirInst {
                        op: MirOp::Store,
                        ty: val_ty,
                        aux: 0,
                        dst: NO_VREG,
                        src0: addr,
                        src1: val,
                    });
                }
            },
            HirLValue::Deref(ptr_op) => {
                let ptr = self.lower_op(*ptr_op);
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: val_ty,
                    aux: 0,
                    dst: NO_VREG,
                    src0: ptr,
                    src1: val,
                });
            }
            HirLValue::Index { base, index } => {
                let elem_ty = self.elem_hir_type(self.hf.ops[base.0 as usize].ty);
                let ptr = self.lower_element_ptr(*base, *index, elem_ty);
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: val_ty,
                    aux: 0,
                    dst: NO_VREG,
                    src0: ptr,
                    src1: val,
                });
            }
            HirLValue::Field {
                base,
                struct_id,
                field_idx,
                ..
            } => {
                let base_ptr = self.lower_op(*base);
                let offset =
                    self.types.structs[struct_id.0 as usize].layout.field_offsets[*field_idx as usize];
                let ptr = self.offset_ptr(base_ptr, offset);
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: val_ty,
                    aux: 0,
                    dst: NO_VREG,
                    src0: ptr,
                    src1: val,
                });
            }
        }
    }

    fn load_from_hir_lvalue(&mut self, target: &HirLValue, ty: MirType) -> u32 {
        match target {
            HirLValue::Var(sym) => match self.sym_storage[sym.0 as usize] {
                MirSymLoc::Vreg(v) => v,
                MirSymLoc::StackSlot { .. } | MirSymLoc::SharedSlot { .. } => {
                    let addr = self.sym_addr(*sym);
                    let d = self.new_vreg(ty);
                    self.emit(MirInst {
                        op: MirOp::Load,
                        ty,
                        aux: 0,
                        dst: d,
                        src0: addr,
                        src1: 0,
                    });
                    d
                }
            },
            HirLValue::Deref(ptr_op) => {
                let ptr = self.lower_op(*ptr_op);
                let d = self.new_vreg(ty);
                self.emit(MirInst {
                    op: MirOp::Load,
                    ty,
                    aux: 0,
                    dst: d,
                    src0: ptr,
                    src1: 0,
                });
                d
            }
            HirLValue::Index { base, index } => {
                let elem_ty = self.elem_hir_type(self.hf.ops[base.0 as usize].ty);
                let ptr = self.lower_element_ptr(*base, *index, elem_ty);
                let d = self.new_vreg(ty);
                self.emit(MirInst {
                    op: MirOp::Load,
                    ty,
                    aux: 0,
                    dst: d,
                    src0: ptr,
                    src1: 0,
                });
                d
            }
            HirLValue::Field {
                base,
                struct_id,
                field_idx,
                ..
            } => {
                let base_ptr = self.lower_op(*base);
                let offset =
                    self.types.structs[struct_id.0 as usize].layout.field_offsets[*field_idx as usize];
                let ptr = self.offset_ptr(base_ptr, offset);
                let d = self.new_vreg(ty);
                self.emit(MirInst {
                    op: MirOp::Load,
                    ty,
                    aux: 0,
                    dst: d,
                    src0: ptr,
                    src1: 0,
                });
                d
            }
        }
    }

    fn lower_stmt_slice(&mut self, slice: (u32, u32)) {
        let start = slice.0 as usize;
        let end = start + slice.1 as usize;
        for idx in start..end {
            if self.is_cur_terminated() {
                break;
            }
            let sid = self.hf.block_items[idx];
            self.lower_stmt(sid);
        }
    }

    fn lower_stmt(&mut self, sid: HirStmtId) {
        match &self.hf.stmts[sid.0 as usize] {
            HirStmt::VarDecl { sym, init } => {
                if let Some(init_op) = init {
                    let val = self.lower_op(*init_op);
                    let hir_ty = self.hf.symbols[sym.0 as usize].ty;
                    let sym_ty = MirType::from_hir(hir_ty, self.types);
                    if let HirType::Struct(struct_id) = *self.types.get(hir_ty) {
                        let dst_addr = self.sym_addr(*sym);
                        let layout = &self.types.structs[struct_id.0 as usize].layout;
                        self.emit_memcpy_fixed(dst_addr, val, layout.total_size, layout.align);
                    } else {
                        match self.sym_storage[sym.0 as usize] {
                            MirSymLoc::Vreg(vreg) => {
                                self.emit(MirInst {
                                    op: MirOp::Copy,
                                    ty: sym_ty,
                                    aux: 0,
                                    dst: vreg,
                                    src0: val,
                                    src1: 0,
                                });
                            }
                            MirSymLoc::StackSlot { .. } | MirSymLoc::SharedSlot { .. } => {
                                let addr = self.sym_addr(*sym);
                                self.emit(MirInst {
                                    op: MirOp::Store,
                                    ty: sym_ty,
                                    aux: 0,
                                    dst: NO_VREG,
                                    src0: addr,
                                    src1: val,
                                });
                            }
                        }
                    }
                }
            }
            HirStmt::Assign { target, value } => {
                let val = self.lower_op(*value);
                let val_hir_ty = self.hf.ops[value.0 as usize].ty;
                if let HirType::Struct(struct_id) = *self.types.get(val_hir_ty) {
                    let dst_ptr = match target {
                        HirLValue::Var(sym) => self.sym_addr(*sym),
                        HirLValue::Deref(ptr_op) => self.lower_op(*ptr_op),
                        HirLValue::Index { base, index } => {
                            let elem_ty = self.elem_hir_type(self.hf.ops[base.0 as usize].ty);
                            self.lower_element_ptr(*base, *index, elem_ty)
                        }
                        HirLValue::Field {
                            base,
                            struct_id: outer_sid,
                            field_idx,
                            ..
                        } => {
                            let base_ptr = self.lower_op(*base);
                            let offset = self.types.structs[outer_sid.0 as usize]
                                .layout
                                .field_offsets[*field_idx as usize];
                            self.offset_ptr(base_ptr, offset)
                        }
                    };
                    let layout = &self.types.structs[struct_id.0 as usize].layout;
                    self.emit_memcpy_fixed(dst_ptr, val, layout.total_size, layout.align);
                    return;
                }

                let val_ty = self.vreg_types[val as usize];
                self.store_to_hir_lvalue(target, val, val_ty);
            }
            HirStmt::Expr(op) => {
                let _ = self.lower_op(*op);
            }
            HirStmt::If {
                cond,
                then_slice,
                else_slice,
            } => {
                let raw_cond = self.lower_op(*cond);
                let cond_v = self.ensure_bool_i32(raw_cond);
                let then_bb = self.new_block();
                let has_else = else_slice.1 > 0;
                let else_bb = if has_else { self.new_block() } else { 0 };
                let merge_bb = self.new_block();
                let false_target = if has_else { else_bb } else { merge_bb };

                self.emit(MirInst {
                    op: MirOp::BrCond,
                    ty: MirType::Void,
                    aux: false_target as u16,
                    dst: NO_VREG,
                    src0: cond_v,
                    src1: then_bb as u32,
                });

                self.cur_bb = then_bb;
                self.lower_stmt_slice(*then_slice);
                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: merge_bb as u32,
                    src1: 0,
                });

                if has_else {
                    self.cur_bb = else_bb;
                    self.lower_stmt_slice(*else_slice);
                    self.emit(MirInst {
                        op: MirOp::Br,
                        ty: MirType::Void,
                        aux: 0,
                        dst: NO_VREG,
                        src0: merge_bb as u32,
                        src1: 0,
                    });
                }

                self.cur_bb = merge_bb;
            }
            HirStmt::While { cond, body_slice } => {
                let header_bb = self.new_block();
                let body_bb = self.new_block();
                let exit_bb = self.new_block();

                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: header_bb as u32,
                    src1: 0,
                });

                self.cur_bb = header_bb;
                let raw_cond = self.lower_op(*cond);
                let cond_v = self.ensure_bool_i32(raw_cond);
                self.emit(MirInst {
                    op: MirOp::BrCond,
                    ty: MirType::Void,
                    aux: exit_bb as u16,
                    dst: NO_VREG,
                    src0: cond_v,
                    src1: body_bb as u32,
                });

                self.cur_bb = body_bb;
                self.lower_stmt_slice(*body_slice);
                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: header_bb as u32,
                    src1: 0,
                });

                self.cur_bb = exit_bb;
            }
            HirStmt::Return(val) => {
                let rv = val.map(|op| self.lower_op(op)).unwrap_or(NO_VREG);
                self.emit(MirInst {
                    op: MirOp::Ret,
                    ty: MirType::from_hir(self.hf.ret_ty, self.types),
                    aux: 0,
                    dst: NO_VREG,
                    src0: rv,
                    src1: 0,
                });
            }
            HirStmt::InlineAsm(asm_idx) => {
                let hasm = &self.hf.inline_asms[*asm_idx as usize];
                let num_out = hasm.outputs.len();
                let mut out_tys = Vec::with_capacity(num_out);
                let mut out_rw = Vec::with_capacity(num_out);
                for (constr, _, o_hty) in &hasm.outputs {
                    out_tys.push(MirType::from_hir(*o_hty, self.types));
                    out_rw.push(constr.starts_with('+'));
                }
                let output_via_ptrs = num_out >= 2;

                let mut staged_args = Vec::new();
                let mut multi_out_slots = Vec::new();

                if num_out == 1 && out_rw[0] {
                    // Single `+` read-write output: pass initial value as `staged_args[0]`
                    let init_v = self.load_from_hir_lvalue(&hasm.outputs[0].1, out_tys[0]);
                    staged_args.push(init_v);
                } else if output_via_ptrs {
                    for j in 0..num_out {
                        let oty = out_tys[j];
                        let sz = oty.byte_size().max(4);
                        let slot = self.stack_slots.len() as u32;
                        self.stack_slots.push(MirStackSlot { size: sz, align: sz });
                        let s_ptr = self.new_vreg(MirType::Ptr);
                        self.emit(MirInst {
                            op: MirOp::StackAddr,
                            ty: MirType::Ptr,
                            aux: 0,
                            dst: s_ptr,
                            src0: slot,
                            src1: 0,
                        });
                        if out_rw[j] {
                            let iv = self.load_from_hir_lvalue(&hasm.outputs[j].1, oty);
                            self.emit(MirInst {
                                op: MirOp::Store,
                                ty: oty,
                                aux: 0,
                                dst: NO_VREG,
                                src0: s_ptr,
                                src1: iv,
                            });
                        }
                        multi_out_slots.push((s_ptr, oty));
                        staged_args.push(s_ptr);
                    }
                }

                for (_, in_op) in &hasm.inputs {
                    staged_args.push(self.lower_op(*in_op));
                }

                for (ai, &av) in staged_args.iter().enumerate() {
                    let aty = self.vreg_types[av as usize];
                    self.emit(MirInst {
                        op: MirOp::CallArg,
                        ty: aty,
                        aux: ai as u16,
                        dst: NO_VREG,
                        src0: av,
                        src1: 0,
                    });
                }

                let mir_asm_id = self.inline_asms.len();
                self.inline_asms.push(MirInlineAsm {
                    template: hasm.template.clone(),
                    is_volatile: hasm.is_volatile,
                    num_outputs: num_out as u16,
                    output_via_ptrs,
                    output_is_readwrite: out_rw,
                    output_tys: out_tys.clone(),
                });
                let sym_name = format!("{}{}", crate::cuda_abi::PTX_INLINE_ASM_PREFIX, mir_asm_id);
                let sym_id = self.intern_callee(&sym_name);

                if num_out == 1 {
                    let oty = out_tys[0];
                    let out_v = self.new_vreg(oty);
                    self.emit(MirInst {
                        op: MirOp::Call,
                        ty: oty,
                        aux: staged_args.len() as u16,
                        dst: out_v,
                        src0: sym_id,
                        src1: 0,
                    });
                    self.store_to_hir_lvalue(&hasm.outputs[0].1, out_v, oty);
                } else {
                    self.emit(MirInst {
                        op: MirOp::Call,
                        ty: MirType::Void,
                        aux: staged_args.len() as u16,
                        dst: NO_VREG,
                        src0: sym_id,
                        src1: 0,
                    });
                    for (j, (s_ptr, oty)) in multi_out_slots.into_iter().enumerate() {
                        let out_v = self.new_vreg(oty);
                        self.emit(MirInst {
                            op: MirOp::Load,
                            ty: oty,
                            aux: 0,
                            dst: out_v,
                            src0: s_ptr,
                            src1: 0,
                        });
                        self.store_to_hir_lvalue(&hasm.outputs[j].1, out_v, oty);
                    }
                }
            }
        }
    }

    fn elem_hir_type(&self, ptr_ty: TypeId) -> TypeId {
        match *self.types.get(ptr_ty) {
            HirType::Ptr(inner) => inner,
            _ => HirTypeTable::I8,
        }
    }

    /// Normalize any scalar/pointer/float value `val` to a 32-bit `0` or `1` (`val != 0`).
    fn emit_is_nonzero(&mut self, val: u32) -> u32 {
        let ty = self.vreg_types[val as usize];
        let zero = self.new_vreg(ty);
        if ty == MirType::F32 {
            self.emit(MirInst {
                op: MirOp::ConstF32,
                ty: MirType::F32,
                aux: 0,
                dst: zero,
                src0: 0.0f32.to_bits(),
                src1: 0,
            });
        } else {
            self.emit(MirInst::const_int(zero, ty, 0));
        }
        let dst = self.new_vreg(MirType::I32);
        self.emit(MirInst {
            op: MirOp::Cmp,
            ty: MirType::I32,
            aux: MirCond::Ne as u16,
            dst,
            src0: val,
            src1: zero,
        });
        dst
    }

    fn ensure_bool_i32(&mut self, val: u32) -> u32 {
        if self.vreg_types[val as usize] == MirType::I32 {
            val
        } else {
            self.emit_is_nonzero(val)
        }
    }

    /// Chunked struct value copy `[dst_ptr + 0..size] = [src_ptr + 0..size]`.
    fn emit_memcpy_fixed(&mut self, dst_ptr: u32, src_ptr: u32, size: u32, align: u32) {
        let mut off = 0u32;
        if align >= 8 {
            while off + 8 <= size {
                let s_p = self.offset_ptr(src_ptr, off);
                let d_p = self.offset_ptr(dst_ptr, off);
                let tmp = self.new_vreg(MirType::I64);
                self.emit(MirInst {
                    op: MirOp::Load,
                    ty: MirType::I64,
                    aux: 0,
                    dst: tmp,
                    src0: s_p,
                    src1: 0,
                });
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::I64,
                    aux: 0,
                    dst: NO_VREG,
                    src0: d_p,
                    src1: tmp,
                });
                off += 8;
            }
        }
        if align >= 4 {
            while off + 4 <= size {
                let s_p = self.offset_ptr(src_ptr, off);
                let d_p = self.offset_ptr(dst_ptr, off);
                let tmp = self.new_vreg(MirType::I32);
                self.emit(MirInst {
                    op: MirOp::Load,
                    ty: MirType::I32,
                    aux: 0,
                    dst: tmp,
                    src0: s_p,
                    src1: 0,
                });
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::I32,
                    aux: 0,
                    dst: NO_VREG,
                    src0: d_p,
                    src1: tmp,
                });
                off += 4;
            }
        }
        while off < size {
            let s_p = self.offset_ptr(src_ptr, off);
            let d_p = self.offset_ptr(dst_ptr, off);
            let tmp = self.new_vreg(MirType::I8);
            self.emit(MirInst {
                op: MirOp::Load,
                ty: MirType::I8,
                aux: 0,
                dst: tmp,
                src0: s_p,
                src1: 0,
            });
            self.emit(MirInst {
                op: MirOp::Store,
                ty: MirType::I8,
                aux: 0,
                dst: NO_VREG,
                src0: d_p,
                src1: tmp,
            });
            off += 1;
        }
    }

    /// Copy the `size`-byte struct at `*src_ptr` into a fresh caller-owned stack temporary and
    /// return its address. The temporary's slot is rounded up to a whole number of 8-byte words
    /// with the trailing partial word zeroed, so backends can load full 64-bit chunks from it
    /// (zero-padded tail) and may hand its address to the callee as an indirect by-value copy.
    fn materialize_struct_arg_copy(&mut self, src_ptr: u32, size: u32, align: u32) -> u32 {
        let padded = align_up(size.max(1), 8);
        let slot = self.stack_slots.len() as u32;
        self.stack_slots.push(MirStackSlot {
            size: padded,
            align: align.max(8),
        });
        let tmp = self.new_vreg(MirType::Ptr);
        self.emit(MirInst {
            op: MirOp::StackAddr,
            ty: MirType::Ptr,
            aux: 0,
            dst: tmp,
            src0: slot,
            src1: 0,
        });
        if size % 8 != 0 {
            let zero = self.new_vreg(MirType::I64);
            self.emit(MirInst::const_int(zero, MirType::I64, 0));
            let tail = self.offset_ptr(tmp, padded - 8);
            self.emit(MirInst {
                op: MirOp::Store,
                ty: MirType::I64,
                aux: 0,
                dst: NO_VREG,
                src0: tail,
                src1: zero,
            });
        }
        self.emit_memcpy_fixed(tmp, src_ptr, size, align);
        tmp
    }

    fn offset_ptr(&mut self, base_ptr: u32, byte_offset: u32) -> u32 {
        if byte_offset == 0 {
            return base_ptr;
        }
        let off_v = self.new_vreg(MirType::I64);
        self.emit(MirInst::const_int(off_v, MirType::I64, byte_offset as i64));
        let dst = self.new_vreg(MirType::Ptr);
        self.emit(MirInst {
            op: MirOp::PtrAdd,
            ty: MirType::Ptr,
            aux: 0,
            dst,
            src0: base_ptr,
            src1: off_v,
        });
        dst
    }

    fn lower_element_ptr(&mut self, base_op: HirOpId, idx_op: HirOpId, elem_ty: TypeId) -> u32 {
        let base_ptr = self.lower_op(base_op);
        let idx_raw = self.lower_op(idx_op);
        let idx_ty = self.vreg_types[idx_raw as usize];
        let idx64 = if idx_ty == MirType::I32 {
            let ext = self.new_vreg(MirType::I64);
            self.emit(MirInst {
                op: MirOp::SExt32To64,
                ty: MirType::I64,
                aux: 0,
                dst: ext,
                src0: idx_raw,
                src1: 0,
            });
            ext
        } else {
            idx_raw
        };
        let stride = self.types.size_of(elem_ty).max(1) as u64;
        let byte_off = if stride == 1 {
            idx64
        } else if stride.is_power_of_two() {
            // Strength-reduce power-of-two array element stride (`4 -> << 2`, `8 -> << 3`) directly!
            let shift = stride.trailing_zeros() as i64;
            let s_v = self.new_vreg(MirType::I64);
            self.emit(MirInst::const_int(s_v, MirType::I64, shift));
            let scaled = self.new_vreg(MirType::I64);
            self.emit(MirInst {
                op: MirOp::Shl,
                ty: MirType::I64,
                aux: 0,
                dst: scaled,
                src0: idx64,
                src1: s_v,
            });
            scaled
        } else {
            let s_v = self.new_vreg(MirType::I64);
            self.emit(MirInst::const_int(s_v, MirType::I64, stride as i64));
            let scaled = self.new_vreg(MirType::I64);
            self.emit(MirInst {
                op: MirOp::Mul,
                ty: MirType::I64,
                aux: 0,
                dst: scaled,
                src0: idx64,
                src1: s_v,
            });
            scaled
        };
        let dst = self.new_vreg(MirType::Ptr);
        self.emit(MirInst {
            op: MirOp::PtrAdd,
            ty: MirType::Ptr,
            aux: 0,
            dst,
            src0: base_ptr,
            src1: byte_off,
        });
        dst
    }

    fn lower_op(&mut self, op_id: HirOpId) -> u32 {
        let hop = &self.hf.ops[op_id.0 as usize];
        let mty = MirType::from_hir(hop.ty, self.types);
        match &hop.kind {
            HirOpKind::ConstInt(v) => {
                let dst = self.new_vreg(mty);
                self.emit(MirInst::const_int(dst, mty, *v));
                dst
            }
            HirOpKind::ConstFloat(v) => {
                let dst = self.new_vreg(MirType::F32);
                self.emit(MirInst {
                    op: MirOp::ConstF32,
                    ty: MirType::F32,
                    aux: 0,
                    dst,
                    src0: v.to_bits(),
                    src1: 0,
                });
                dst
            }
            HirOpKind::StringAddr(sidx) => {
                let dst = self.new_vreg(MirType::Ptr);
                self.emit(MirInst {
                    op: MirOp::GlobalAddr,
                    ty: MirType::Ptr,
                    aux: 0,
                    dst,
                    src0: *sidx,
                    src1: 0,
                });
                dst
            }
            HirOpKind::Var(sym) => match self.sym_storage[sym.0 as usize] {
                MirSymLoc::Vreg(vreg) => vreg,
                MirSymLoc::StackSlot { is_array, .. } | MirSymLoc::SharedSlot { is_array, .. } => {
                    let addr = self.sym_addr(*sym);
                    if is_array || matches!(self.types.get(hop.ty), HirType::Struct(_)) {
                        addr
                    } else {
                        let dst = self.new_vreg(mty);
                        self.emit(MirInst {
                            op: MirOp::Load,
                            ty: mty,
                            aux: 0,
                            dst,
                            src0: addr,
                            src1: 0,
                        });
                        dst
                    }
                }
            },
            HirOpKind::ConstantVar { idx, is_array } => {
                let addr = self.const_var_addr(*idx);
                if *is_array || matches!(self.types.get(hop.ty), HirType::Struct(_)) {
                    addr
                } else {
                    let dst = self.new_vreg(mty);
                    self.emit(MirInst {
                        op: MirOp::Load,
                        ty: mty,
                        aux: 0,
                        dst,
                        src0: addr,
                        src1: 0,
                    });
                    dst
                }
            }
            HirOpKind::FuncAddr(name) => {
                let sid = self.intern_callee(name);
                let dst = self.new_vreg(MirType::Ptr);
                self.emit(MirInst {
                    op: MirOp::SymbolAddr,
                    ty: MirType::Ptr,
                    aux: 0,
                    dst,
                    src0: sid,
                    src1: 0,
                });
                dst
            }
            HirOpKind::GpuBuiltin(b) => {
                let dst = self.new_vreg(MirType::I32);
                self.emit(MirInst {
                    op: MirOp::GpuReadReg,
                    ty: MirType::I32,
                    aux: *b as u16,
                    dst,
                    src0: 0,
                    src1: 0,
                });
                dst
            }
            HirOpKind::Unary { op, arg } => match op {
                HirUnaryOp::AddrOf => match &self.hf.ops[arg.0 as usize].kind {
                    HirOpKind::Var(sym) => self.sym_addr(*sym),
                    HirOpKind::ConstantVar { idx, .. } => self.const_var_addr(*idx),
                    HirOpKind::Index { base, index } => {
                        let elem_ty = self.hf.ops[arg.0 as usize].ty;
                        self.lower_element_ptr(*base, *index, elem_ty)
                    }
                    // `&s.field` / `&p->field`: the field's ADDRESS (`base + offset`), never a load!
                    HirOpKind::Field {
                        base,
                        struct_id,
                        field_idx,
                        ..
                    } => {
                        let base_ptr = self.lower_op(*base);
                        let offset = self.types.structs[struct_id.0 as usize]
                            .layout
                            .field_offsets[*field_idx as usize];
                        self.offset_ptr(base_ptr, offset)
                    }
                    // `&*p` is `p` itself.
                    HirOpKind::Unary {
                        op: HirUnaryOp::Deref,
                        arg: inner,
                    } => self.lower_op(*inner),
                    _ => self.lower_op(*arg),
                },
                HirUnaryOp::Deref => {
                    let ptr = self.lower_op(*arg);
                    if matches!(self.types.get(hop.ty), HirType::Struct(_)) {
                        return ptr;
                    }
                    let dst = self.new_vreg(mty);
                    self.emit(MirInst {
                        op: MirOp::Load,
                        ty: mty,
                        aux: 0,
                        dst,
                        src0: ptr,
                        src1: 0,
                    });
                    dst
                }
                HirUnaryOp::Neg => {
                    let src = self.lower_op(*arg);
                    let dst = self.new_vreg(mty);
                    self.emit(MirInst {
                        op: MirOp::Neg,
                        ty: mty,
                        aux: 0,
                        dst,
                        src0: src,
                        src1: 0,
                    });
                    dst
                }
                HirUnaryOp::BitNot => {
                    let src = self.lower_op(*arg);
                    let dst = self.new_vreg(mty);
                    self.emit(MirInst {
                        op: MirOp::BitNot,
                        ty: mty,
                        aux: 0,
                        dst,
                        src0: src,
                        src1: 0,
                    });
                    dst
                }
                HirUnaryOp::LogNot => {
                    let src = self.lower_op(*arg);
                    let src_ty = self.vreg_types[src as usize];
                    let zero = self.new_vreg(src_ty);
                    if src_ty == MirType::F32 {
                        self.emit(MirInst {
                            op: MirOp::ConstF32,
                            ty: MirType::F32,
                            aux: 0,
                            dst: zero,
                            src0: 0.0f32.to_bits(),
                            src1: 0,
                        });
                    } else {
                        self.emit(MirInst::const_int(zero, src_ty, 0));
                    }
                    let dst = self.new_vreg(MirType::I32);
                    self.emit(MirInst {
                        op: MirOp::Cmp,
                        ty: MirType::I32,
                        aux: MirCond::Eq as u16,
                        dst,
                        src0: src,
                        src1: zero,
                    });
                    dst
                }
            },
            HirOpKind::Cast { arg, target_ty } => {
                let src = self.lower_op(*arg);
                let src_hir_ty = self.hf.ops[arg.0 as usize].ty;
                let src_mty = self.vreg_types[src as usize];
                let dst_mty = MirType::from_hir(*target_ty, self.types);
                if src_mty == dst_mty && src_mty != MirType::I8 {
                    return src;
                }
                // Handle all `char` (`I8`) narrowing & sign-extending casts!
                if dst_mty == MirType::I8 {
                    let int_src = if src_mty == MirType::F32 {
                        let tmp = self.new_vreg(MirType::I32);
                        self.emit(MirInst {
                            op: MirOp::F32ToSI,
                            ty: MirType::I32,
                            aux: 0,
                            dst: tmp,
                            src0: src,
                            src1: 0,
                        });
                        tmp
                    } else {
                        src
                    };
                    let dst = self.new_vreg(MirType::I8);
                    self.emit(MirInst {
                        op: MirOp::SExt8,
                        ty: MirType::I8,
                        aux: 0,
                        dst,
                        src0: int_src,
                        src1: 0,
                    });
                    return dst;
                }
                if src_mty == MirType::I8 {
                    if dst_mty == MirType::F32 {
                        let s32 = self.new_vreg(MirType::I32);
                        self.emit(MirInst {
                            op: MirOp::SExt8,
                            ty: MirType::I32,
                            aux: 0,
                            dst: s32,
                            src0: src,
                            src1: 0,
                        });
                        let dst = self.new_vreg(MirType::F32);
                        self.emit(MirInst {
                            op: MirOp::SIToF32,
                            ty: MirType::F32,
                            aux: 0,
                            dst,
                            src0: s32,
                            src1: 0,
                        });
                        return dst;
                    }
                    let dst = self.new_vreg(dst_mty);
                    self.emit(MirInst {
                        op: MirOp::SExt8,
                        ty: dst_mty,
                        aux: 0,
                        dst,
                        src0: src,
                        src1: 0,
                    });
                    return dst;
                }

                // `unsigned int` is value-preserving when widened or converted to `float`:
                // zero-extend to 64 bits (`(long)0x80000000u == 2147483648L`), and convert
                // `U32 -> F32` through the zero-extended value with a 64-bit signed conversion
                // (`(float)0xffffffffu == 4294967296.0f`, never `-1.0f`).
                let src_is_u32 = src_mty == MirType::I32 && self.types.is_unsigned(src_hir_ty);
                if src_is_u32 && dst_mty == MirType::F32 {
                    let wide = self.new_vreg(MirType::I64);
                    self.emit(MirInst {
                        op: MirOp::ZExt32To64,
                        ty: MirType::I64,
                        aux: 0,
                        dst: wide,
                        src0: src,
                        src1: 0,
                    });
                    let dst = self.new_vreg(MirType::F32);
                    self.emit(MirInst {
                        op: MirOp::SIToF32,
                        ty: MirType::F32,
                        aux: 0,
                        dst,
                        src0: wide,
                        src1: 0,
                    });
                    return dst;
                }

                let cop = match (src_mty, dst_mty) {
                    (MirType::I32, MirType::I64 | MirType::U64 | MirType::Ptr) => {
                        if src_is_u32 || dst_mty == MirType::Ptr {
                            MirOp::ZExt32To64
                        } else {
                            MirOp::SExt32To64
                        }
                    }
                    (MirType::I64 | MirType::U64 | MirType::Ptr, MirType::I32) => {
                        MirOp::Trunc64To32
                    }
                    (MirType::I32 | MirType::I64, MirType::F32) => MirOp::SIToF32,
                    (MirType::F32, MirType::I32 | MirType::I64) => MirOp::F32ToSI,
                    _ => MirOp::Copy,
                };
                let dst = self.new_vreg(dst_mty);
                self.emit(MirInst {
                    op: cop,
                    ty: dst_mty,
                    aux: 0,
                    dst,
                    src0: src,
                    src1: 0,
                });
                dst
            }
            HirOpKind::Comma { lhs, rhs } => {
                let _ = self.lower_op(*lhs);
                self.lower_op(*rhs)
            }
            HirOpKind::Binary { op, lhs, rhs } => {
                // True short-circuiting C `&&` and `||` via dedicated RHS & Join basic blocks!
                if matches!(op, HirBinOp::LogAnd | HirBinOp::LogOr) {
                    let res = self.new_vreg(MirType::I32);
                    let short_val = if *op == HirBinOp::LogAnd { 0 } else { 1 };
                    self.emit(MirInst::const_int(res, MirType::I32, short_val));

                    let l_raw = self.lower_op(*lhs);
                    let l_bool = self.emit_is_nonzero(l_raw);
                    let rhs_bb = self.new_block();
                    let join_bb = self.new_block();
                    let (true_bb, false_bb) = if *op == HirBinOp::LogAnd {
                        (rhs_bb, join_bb)
                    } else {
                        (join_bb, rhs_bb)
                    };
                    self.emit(MirInst {
                        op: MirOp::BrCond,
                        ty: MirType::Void,
                        aux: false_bb as u16,
                        dst: NO_VREG,
                        src0: l_bool,
                        src1: true_bb as u32,
                    });

                    self.cur_bb = rhs_bb;
                    let r_raw = self.lower_op(*rhs);
                    let r_bool = self.emit_is_nonzero(r_raw);
                    self.emit(MirInst {
                        op: MirOp::Copy,
                        ty: MirType::I32,
                        aux: 0,
                        dst: res,
                        src0: r_bool,
                        src1: 0,
                    });
                    self.emit(MirInst {
                        op: MirOp::Br,
                        ty: MirType::Void,
                        aux: 0,
                        dst: NO_VREG,
                        src0: join_bb as u32,
                        src1: 0,
                    });

                    self.cur_bb = join_bb;
                    return res;
                }

                let l = self.lower_op(*lhs);
                let r = self.lower_op(*rhs);
                let operand_hir_ty = self.hf.ops[lhs.0 as usize].ty;
                let rhs_hir_ty = self.hf.ops[rhs.0 as usize].ty;
                let is_unsigned =
                    self.types.is_unsigned(operand_hir_ty) || self.types.is_unsigned(rhs_hir_ty);

                if let Some(cond) = match (op, is_unsigned) {
                    (HirBinOp::Eq, _) => Some(MirCond::Eq),
                    (HirBinOp::Ne, _) => Some(MirCond::Ne),
                    (HirBinOp::Lt, false) => Some(MirCond::SLt),
                    (HirBinOp::Le, false) => Some(MirCond::SLe),
                    (HirBinOp::Gt, false) => Some(MirCond::SGt),
                    (HirBinOp::Ge, false) => Some(MirCond::SGe),
                    (HirBinOp::Lt, true) => Some(MirCond::ULt),
                    (HirBinOp::Le, true) => Some(MirCond::ULe),
                    (HirBinOp::Gt, true) => Some(MirCond::UGt),
                    (HirBinOp::Ge, true) => Some(MirCond::UGe),
                    _ => None,
                } {
                    let dst = self.new_vreg(MirType::I32);
                    self.emit(MirInst {
                        op: MirOp::Cmp,
                        ty: MirType::I32,
                        aux: cond as u16,
                        dst,
                        src0: l,
                        src1: r,
                    });
                    return dst;
                }

                let mop = match (op, is_unsigned) {
                    (HirBinOp::Add, _) => MirOp::Add,
                    (HirBinOp::Sub, _) => MirOp::Sub,
                    (HirBinOp::Mul, _) => MirOp::Mul,
                    (HirBinOp::Div, false) => MirOp::SDiv,
                    (HirBinOp::Div, true) => MirOp::UDiv,
                    (HirBinOp::Rem, false) => MirOp::SRem,
                    (HirBinOp::Rem, true) => MirOp::URem,
                    (HirBinOp::BitAnd, _) => MirOp::And,
                    (HirBinOp::BitOr, _) => MirOp::Or,
                    (HirBinOp::BitXor, _) => MirOp::Xor,
                    (HirBinOp::Shl, _) => MirOp::Shl,
                    (HirBinOp::Shr, false) => MirOp::AShr,
                    (HirBinOp::Shr, true) => MirOp::LShr,
                    _ => unreachable!(),
                };
                let dst = self.new_vreg(mty);
                self.emit(MirInst {
                    op: mop,
                    ty: mty,
                    aux: 0,
                    dst,
                    src0: l,
                    src1: r,
                });
                dst
            }
            HirOpKind::Index { base, index } => {
                let ptr = self.lower_element_ptr(*base, *index, hop.ty);
                if matches!(self.types.get(hop.ty), HirType::Struct(_)) {
                    return ptr;
                }
                let dst = self.new_vreg(mty);
                self.emit(MirInst {
                    op: MirOp::Load,
                    ty: mty,
                    aux: 0,
                    dst,
                    src0: ptr,
                    src1: 0,
                });
                dst
            }
            HirOpKind::Field {
                base,
                struct_id,
                field_idx,
                ..
            } => {
                let base_ptr = self.lower_op(*base);
                let offset =
                    self.types.structs[struct_id.0 as usize].layout.field_offsets[*field_idx as usize];
                let ptr = self.offset_ptr(base_ptr, offset);
                if matches!(self.types.get(hop.ty), HirType::Struct(_)) {
                    return ptr;
                }
                let dst = self.new_vreg(mty);
                self.emit(MirInst {
                    op: MirOp::Load,
                    ty: mty,
                    aux: 0,
                    dst,
                    src0: ptr,
                    src1: 0,
                });
                dst
            }
            HirOpKind::Call {
                callee,
                args_start,
                args_len,
            } => {
                let s = *args_start as usize;
                let e = s + *args_len as usize;
                // Phase 1: evaluate EVERY argument (including the temporary copies of by-value
                // structs) before staging any of them, so no argument evaluation runs between two
                // `CallArg`s and clobbers already-loaded ABI argument registers.
                let mut staged: Vec<(u32, Option<(u32, u32)>)> =
                    Vec::with_capacity(*args_len as usize);
                for idx in s..e {
                    let arg_op = self.hf.call_args[idx];
                    let av = self.lower_op(arg_op);
                    if let HirType::Struct(sid) = *self.types.get(self.hf.ops[arg_op.0 as usize].ty)
                    {
                        let layout = &self.types.structs[sid.0 as usize].layout;
                        let (size, align) = (layout.total_size, layout.align);
                        let copy = self.materialize_struct_arg_copy(av, size, align);
                        staged.push((copy, Some((size, align))));
                    } else {
                        staged.push((av, None));
                    }
                }
                // Phase 2: stage arguments in order. A by-value `struct` is passed by the target
                // ABI (1..=2 GPRs / stack words / indirect copy on hosts, `.param .b8[]` in PTX),
                // NOT as a pointer scalar.
                for (arg_i, (av, struct_layout)) in staged.into_iter().enumerate() {
                    if let Some((size, align)) = struct_layout {
                        self.emit(MirInst::call_arg_struct(av, arg_i as u16, size, align));
                        continue;
                    }
                    let aty = self.vreg_types[av as usize];
                    self.emit(MirInst {
                        op: MirOp::CallArg,
                        ty: aty,
                        aux: arg_i as u16,
                        dst: NO_VREG,
                        src0: av,
                        src1: 0,
                    });
                }
                let sym_id = self.intern_callee(callee);
                let dst = if mty == MirType::Void {
                    NO_VREG
                } else {
                    self.new_vreg(mty)
                };
                self.emit(MirInst {
                    op: MirOp::Call,
                    ty: mty,
                    aux: *args_len,
                    dst,
                    src0: sym_id,
                    src1: 0,
                });
                dst
            }
        }
    }
}

fn lower_hir_func(
    hf: &HirFunc,
    types: &HirTypeTable,
    constant_vars: &[crate::hir::HirConstantVar],
) -> MirFunc {
    let mut builder = MirBuilder {
        hf,
        types,
        constant_vars,
        vreg_types: Vec::new(),
        stack_slots: Vec::new(),
        shared_vars: Vec::new(),
        inline_asms: Vec::new(),
        sym_storage: Vec::with_capacity(hf.symbols.len()),
        blocks_insts: vec![Vec::new()],
        cur_bb: 0,
        call_symbols: Vec::new(),
        call_sym_map: HashMap::new(),
    };

    // Allocate virtual registers, local stack slots, or CUDA `.shared` memory blocks for symbols.
    for sym in &hf.symbols {
        match sym.storage {
            HirVarStorage::LocalArray {
                byte_size,
                elem_align,
            } => {
                let slot = builder.stack_slots.len() as u32;
                builder.stack_slots.push(MirStackSlot {
                    size: byte_size.max(4),
                    align: elem_align.max(8),
                });
                builder
                    .sym_storage
                    .push(MirSymLoc::StackSlot { slot, is_array: true });
            }
            HirVarStorage::SharedStatic {
                byte_size,
                align,
                is_array,
            } => {
                let idx = builder.shared_vars.len() as u32;
                builder.shared_vars.push(MirSharedVar {
                    name: sym.name.clone(),
                    size: byte_size.max(4),
                    align: align.max(4),
                    is_extern_dynamic: false,
                });
                builder
                    .sym_storage
                    .push(MirSymLoc::SharedSlot { idx, is_array });
            }
            HirVarStorage::SharedExternDynamic { align } => {
                let idx = builder.shared_vars.len() as u32;
                builder.shared_vars.push(MirSharedVar {
                    name: sym.name.clone(),
                    size: 0,
                    align: align.max(16),
                    is_extern_dynamic: true,
                });
                builder
                    .sym_storage
                    .push(MirSymLoc::SharedSlot { idx, is_array: true });
            }
            HirVarStorage::Auto => {
                let is_struct = matches!(types.get(sym.ty), HirType::Struct(_));
                if is_struct || sym.address_taken {
                    let slot = builder.stack_slots.len() as u32;
                    let mut size = types.size_of(sym.ty).max(1);
                    if is_struct && sym.is_param {
                        // Host `ParamStructCopy` stores whole 64-bit ABI words: round the slot of
                        // a by-value struct parameter up so a 12-byte struct's second word cannot
                        // overwrite the neighbouring slot or the saved frame record.
                        size = align_up(size, 8);
                    }
                    builder.stack_slots.push(MirStackSlot {
                        size,
                        align: types.align_of(sym.ty).max(1),
                    });
                    builder
                        .sym_storage
                        .push(MirSymLoc::StackSlot { slot, is_array: false });
                } else {
                    let v = builder.new_vreg(MirType::from_hir(sym.ty, types));
                    builder.sym_storage.push(MirSymLoc::Vreg(v));
                }
            }
        }
    }

    let mut param_tys = Vec::with_capacity(hf.params.len());
    let mut param_struct_layouts = Vec::with_capacity(hf.params.len());
    for (p_idx, &psym) in hf.params.iter().enumerate() {
        let hir_pty = hf.symbols[psym.0 as usize].ty;
        let pty = MirType::from_hir(hir_pty, types);
        param_tys.push(pty);
        if let HirType::Struct(sid) = *types.get(hir_pty) {
            let layout = &types.structs[sid.0 as usize].layout;
            param_struct_layouts.push(Some((layout.total_size, layout.align)));
            let addr = builder.sym_addr(psym);
            builder.emit(MirInst {
                op: MirOp::ParamStructCopy,
                ty: MirType::Ptr,
                aux: p_idx as u16,
                dst: NO_VREG,
                src0: addr,
                src1: layout.total_size,
            });
        } else {
            param_struct_layouts.push(None);
            match builder.sym_storage[psym.0 as usize] {
                MirSymLoc::Vreg(vreg) => {
                    builder.emit(MirInst {
                        op: MirOp::Param,
                        ty: pty,
                        aux: 0,
                        dst: vreg,
                        src0: p_idx as u32,
                        src1: 0,
                    });
                }
                MirSymLoc::StackSlot { .. } | MirSymLoc::SharedSlot { .. } => {
                    let incoming = builder.new_vreg(pty);
                    builder.emit(MirInst {
                        op: MirOp::Param,
                        ty: pty,
                        aux: 0,
                        dst: incoming,
                        src0: p_idx as u32,
                        src1: 0,
                    });
                    let addr = builder.sym_addr(psym);
                    builder.emit(MirInst {
                        op: MirOp::Store,
                        ty: pty,
                        aux: 0,
                        dst: NO_VREG,
                        src0: addr,
                        src1: incoming,
                    });
                }
            }
        }
    }

    builder.lower_stmt_slice(hf.body_slice);

    let ret_ty = MirType::from_hir(hf.ret_ty, types);
    if !builder.is_cur_terminated() {
        let rv = if ret_ty == MirType::Void {
            NO_VREG
        } else {
            let z = builder.new_vreg(ret_ty);
            builder.emit(MirInst::const_int(z, ret_ty, 0));
            z
        };
        builder.emit(MirInst {
            op: MirOp::Ret,
            ty: ret_ty,
            aux: 0,
            dst: NO_VREG,
            src0: rv,
            src1: 0,
        });
    }

    flatten_blocks_into_mir_func(
        hf.name.clone(),
        hf.exec_space,
        hf.linkage,
        ret_ty,
        param_tys,
        param_struct_layouts,
        builder.vreg_types,
        builder.stack_slots,
        builder.shared_vars,
        builder.inline_asms,
        builder.blocks_insts,
        builder.call_symbols,
    )
}

#[allow(clippy::too_many_arguments)]
fn flatten_blocks_into_mir_func(
    name: String,
    exec_space: ExecSpace,
    linkage: SymLinkage,
    ret_ty: MirType,
    param_tys: Vec<MirType>,
    param_struct_layouts: Vec<Option<(u32, u32)>>,
    vreg_types: Vec<MirType>,
    stack_slots: Vec<MirStackSlot>,
    shared_vars: Vec<MirSharedVar>,
    inline_asms: Vec<MirInlineAsm>,
    blocks_insts: Vec<Vec<MirInst>>,
    call_symbols: Vec<String>,
) -> MirFunc {
    let mut insts = Vec::new();
    let mut blocks = Vec::with_capacity(blocks_insts.len());
    for b_insts in blocks_insts {
        let start = insts.len() as u32;
        let len = b_insts.len() as u32;
        let mut succs = Vec::new();
        if let Some(last) = b_insts.last() {
            match last.op {
                MirOp::Br => succs.push(last.src0),
                MirOp::BrCond => {
                    succs.push(last.src1);
                    if last.aux as u32 != last.src1 {
                        succs.push(last.aux as u32);
                    }
                }
                _ => {}
            }
        }
        insts.extend(b_insts);
        blocks.push(MirBlock {
            start_inst: start,
            inst_len: len,
            succs,
        });
    }
    MirFunc {
        name,
        exec_space,
        linkage,
        ret_ty,
        param_tys,
        param_struct_layouts,
        vreg_types,
        stack_slots,
        shared_vars,
        inline_asms,
        insts,
        blocks,
        call_symbols,
        liveness: None,
    }
}

// --- `-O2`-Style Algebraic Constant Folding, Strength Reduction & Pass 5 Dead-Code Pruning ---

#[derive(Clone, Copy)]
enum KnownVal {
    Int(i64),
    F32(f32),
}

pub fn optimize_and_analyze_mir_func<B: ComputeBackend>(func: &mut MirFunc, backend: &B) {
    // 1. Count definitions and uses per virtual register to identify pure single-assignment SSA vregs.
    let mut def_counts = vec![0u32; func.vreg_types.len()];
    let mut use_counts = vec![0u32; func.vreg_types.len()];
    let mut const_def_idx: Vec<Option<usize>> = vec![None; func.vreg_types.len()];
    for (idx, inst) in func.insts.iter().enumerate() {
        if inst.dst != NO_VREG {
            def_counts[inst.dst as usize] += 1;
            if inst.op == MirOp::ConstInt {
                const_def_idx[inst.dst as usize] = Some(idx);
            }
        }
        let (u_arr, u_len) = inst.inline_uses();
        for &u in &u_arr[..u_len] {
            if (u as usize) < use_counts.len() {
                use_counts[u as usize] += 1;
            }
        }
    }

    // 2. Algebraic constant folding, copy propagation, and power-of-two strength reduction.
    let mut global_consts: Vec<Option<KnownVal>> = vec![None; func.vreg_types.len()];
    let mut global_copies: Vec<Option<u32>> = vec![None; func.vreg_types.len()];

    for bb in &func.blocks {
        let start = bb.start_inst as usize;
        let end = start + bb.inst_len as usize;
        // Track local reaching constants even for multi-def variables inside a basic block!
        let mut local_consts: HashMap<u32, KnownVal> = HashMap::new();

        for idx in start..end {
            let mut inst = func.insts[idx];

            // Propagate single-def SSA copies on operands.
            let resolve_copy = |v: u32, copies: &[Option<u32>], defs: &[u32]| -> u32 {
                let mut cur = v;
                while (cur as usize) < copies.len() && defs[cur as usize] == 1 {
                    if let Some(src) = copies[cur as usize] {
                        if (src as usize) < defs.len() && defs[src as usize] == 1 {
                            cur = src;
                            continue;
                        }
                    }
                    break;
                }
                cur
            };

            let (_, u_len) = inst.inline_uses();
            if u_len > 0 {
                if !matches!(
                    inst.op,
                    MirOp::ConstInt
                        | MirOp::ConstF32
                        | MirOp::GlobalAddr
                        | MirOp::SymbolAddr
                        | MirOp::Param
                        | MirOp::StackAddr
                        | MirOp::GpuReadReg
                        | MirOp::SharedAddr
                        | MirOp::ConstVarAddr
                        | MirOp::Br
                        | MirOp::Call
                ) {
                    if inst.src0 != NO_VREG {
                        inst.src0 = resolve_copy(inst.src0, &global_copies, &def_counts);
                    }
                    if matches!(
                        inst.op,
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
                            | MirOp::Cmp
                            | MirOp::Store
                            | MirOp::PtrAdd
                    ) {
                        inst.src1 = resolve_copy(inst.src1, &global_copies, &def_counts);
                    }
                }
            }

            let lookup_const =
                |v: u32, g: &[Option<KnownVal>], l: &HashMap<u32, KnownVal>| -> Option<KnownVal> {
                    l.get(&v)
                        .copied()
                        .or_else(|| g.get(v as usize).and_then(|x| *x))
                };

            let c0 = lookup_const(inst.src0, &global_consts, &local_consts);
            let c1 = lookup_const(inst.src1, &global_consts, &local_consts);

            // Try algebraic folding / strength reduction.
            match inst.op {
                MirOp::Copy => {
                    if let Some(kv) = c0 {
                        inst = match kv {
                            KnownVal::Int(v) => MirInst::const_int(inst.dst, inst.ty, v),
                            KnownVal::F32(f) => MirInst {
                                op: MirOp::ConstF32,
                                ty: MirType::F32,
                                aux: 0,
                                dst: inst.dst,
                                src0: f.to_bits(),
                                src1: 0,
                            },
                        };
                    }
                }
                MirOp::Neg => {
                    if let Some(KnownVal::Int(v)) = c0 {
                        inst = MirInst::const_int(inst.dst, inst.ty, v.wrapping_neg());
                    } else if let Some(KnownVal::F32(f)) = c0 {
                        inst = MirInst {
                            op: MirOp::ConstF32,
                            ty: MirType::F32,
                            aux: 0,
                            dst: inst.dst,
                            src0: (-f).to_bits(),
                            src1: 0,
                        };
                    }
                }
                MirOp::SExt32To64 => {
                    if let Some(KnownVal::Int(v)) = c0 {
                        inst = MirInst::const_int(inst.dst, MirType::I64, (v as i32) as i64);
                    }
                }
                MirOp::ZExt32To64 => {
                    if let Some(KnownVal::Int(v)) = c0 {
                        inst = MirInst::const_int(inst.dst, MirType::U64, (v as u32) as i64);
                    }
                }
                MirOp::Trunc64To32 => {
                    if let Some(KnownVal::Int(v)) = c0 {
                        inst = MirInst::const_int(inst.dst, MirType::I32, (v as i32) as i64);
                    }
                }
                MirOp::SExt8 => {
                    if let Some(KnownVal::Int(v)) = c0 {
                        inst = MirInst::const_int(inst.dst, inst.ty, (v as i8) as i64);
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
                | MirOp::LShr => {
                    if let (Some(KnownVal::Int(a)), Some(KnownVal::Int(b))) = (c0, c1) {
                        let folded = fold_int_binop(inst.op, inst.ty, a, b);
                        if let Some(res) = folded {
                            inst = MirInst::const_int(inst.dst, inst.ty, res);
                        }
                    } else if let (Some(KnownVal::F32(a)), Some(KnownVal::F32(b))) = (c0, c1) {
                        let folded = match inst.op {
                            MirOp::Add => Some(a + b),
                            MirOp::Sub => Some(a - b),
                            MirOp::Mul => Some(a * b),
                            MirOp::SDiv | MirOp::UDiv => Some(a / b),
                            _ => None,
                        };
                        if let Some(res) = folded {
                            inst = MirInst {
                                op: MirOp::ConstF32,
                                ty: MirType::F32,
                                aux: 0,
                                dst: inst.dst,
                                src0: res.to_bits(),
                                src1: 0,
                            };
                        }
                    } else if !inst.ty.is_float() {
                        // Algebraic identities & power-of-two strength reduction (`Mul -> Shl`, `UDiv -> LShr`, `URem -> And`)!
                        match (inst.op, c0, c1) {
                            (MirOp::Add, _, Some(KnownVal::Int(0)))
                            | (MirOp::Sub, _, Some(KnownVal::Int(0)))
                            | (MirOp::Or, _, Some(KnownVal::Int(0)))
                            | (MirOp::Xor, _, Some(KnownVal::Int(0)))
                            | (MirOp::Shl, _, Some(KnownVal::Int(0)))
                            | (MirOp::AShr, _, Some(KnownVal::Int(0)))
                            | (MirOp::LShr, _, Some(KnownVal::Int(0)))
                            | (MirOp::Mul, _, Some(KnownVal::Int(1)))
                            | (MirOp::SDiv, _, Some(KnownVal::Int(1)))
                            | (MirOp::UDiv, _, Some(KnownVal::Int(1))) => {
                                inst = MirInst {
                                    op: MirOp::Copy,
                                    ty: inst.ty,
                                    aux: 0,
                                    dst: inst.dst,
                                    src0: inst.src0,
                                    src1: 0,
                                };
                            }
                            (MirOp::Add, Some(KnownVal::Int(0)), _)
                            | (MirOp::Or, Some(KnownVal::Int(0)), _)
                            | (MirOp::Xor, Some(KnownVal::Int(0)), _)
                            | (MirOp::Mul, Some(KnownVal::Int(1)), _) => {
                                inst = MirInst {
                                    op: MirOp::Copy,
                                    ty: inst.ty,
                                    aux: 0,
                                    dst: inst.dst,
                                    src0: inst.src1,
                                    src1: 0,
                                };
                            }
                            (MirOp::Mul, _, Some(KnownVal::Int(0)))
                            | (MirOp::Mul, Some(KnownVal::Int(0)), _)
                            | (MirOp::And, _, Some(KnownVal::Int(0)))
                            | (MirOp::And, Some(KnownVal::Int(0)), _)
                            | (MirOp::SRem, _, Some(KnownVal::Int(1)))
                            | (MirOp::URem, _, Some(KnownVal::Int(1))) => {
                                inst = MirInst::const_int(inst.dst, inst.ty, 0);
                            }
                            (MirOp::Sub, _, _) | (MirOp::Xor, _, _) if inst.src0 == inst.src1 => {
                                inst = MirInst::const_int(inst.dst, inst.ty, 0);
                            }
                            // Power-of-two `x * 2^k` -> `x << k`
                            (MirOp::Mul, _, Some(KnownVal::Int(p)))
                                if p > 1
                                    && (p as u64).is_power_of_two()
                                    && def_counts[inst.src1 as usize] == 1
                                    && use_counts[inst.src1 as usize] == 1 =>
                            {
                                if let Some(d_idx) = const_def_idx[inst.src1 as usize] {
                                    let shift = (p as u64).trailing_zeros() as i64;
                                    let cty = func.insts[d_idx].ty;
                                    func.insts[d_idx] = MirInst::const_int(inst.src1, cty, shift);
                                    global_consts[inst.src1 as usize] = Some(KnownVal::Int(shift));
                                    local_consts.insert(inst.src1, KnownVal::Int(shift));
                                    inst.op = MirOp::Shl;
                                }
                            }
                            // Power-of-two `2^k * x` -> `x << k`
                            (MirOp::Mul, Some(KnownVal::Int(p)), _)
                                if p > 1
                                    && (p as u64).is_power_of_two()
                                    && def_counts[inst.src0 as usize] == 1
                                    && use_counts[inst.src0 as usize] == 1 =>
                            {
                                if let Some(d_idx) = const_def_idx[inst.src0 as usize] {
                                    let shift = (p as u64).trailing_zeros() as i64;
                                    let c_vreg = inst.src0;
                                    let x_vreg = inst.src1;
                                    let cty = func.insts[d_idx].ty;
                                    func.insts[d_idx] = MirInst::const_int(c_vreg, cty, shift);
                                    global_consts[c_vreg as usize] = Some(KnownVal::Int(shift));
                                    local_consts.insert(c_vreg, KnownVal::Int(shift));
                                    inst.op = MirOp::Shl;
                                    inst.src0 = x_vreg;
                                    inst.src1 = c_vreg;
                                }
                            }
                            // Unsigned power-of-two `x / 2^k` -> `x >> k` (`LShr`)
                            (MirOp::UDiv, _, Some(KnownVal::Int(p)))
                                if p > 1
                                    && (p as u64).is_power_of_two()
                                    && def_counts[inst.src1 as usize] == 1
                                    && use_counts[inst.src1 as usize] == 1 =>
                            {
                                if let Some(d_idx) = const_def_idx[inst.src1 as usize] {
                                    let shift = (p as u64).trailing_zeros() as i64;
                                    let cty = func.insts[d_idx].ty;
                                    func.insts[d_idx] = MirInst::const_int(inst.src1, cty, shift);
                                    global_consts[inst.src1 as usize] = Some(KnownVal::Int(shift));
                                    local_consts.insert(inst.src1, KnownVal::Int(shift));
                                    inst.op = MirOp::LShr;
                                }
                            }
                            // Unsigned power-of-two `x % 2^k` -> `x & (2^k - 1)`
                            (MirOp::URem, _, Some(KnownVal::Int(p)))
                                if p > 1
                                    && (p as u64).is_power_of_two()
                                    && def_counts[inst.src1 as usize] == 1
                                    && use_counts[inst.src1 as usize] == 1 =>
                            {
                                if let Some(d_idx) = const_def_idx[inst.src1 as usize] {
                                    let mask = p - 1;
                                    let cty = func.insts[d_idx].ty;
                                    func.insts[d_idx] = MirInst::const_int(inst.src1, cty, mask);
                                    global_consts[inst.src1 as usize] = Some(KnownVal::Int(mask));
                                    local_consts.insert(inst.src1, KnownVal::Int(mask));
                                    inst.op = MirOp::And;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                MirOp::Cmp => {
                    if let (Some(KnownVal::Int(a)), Some(KnownVal::Int(b))) = (c0, c1) {
                        let cond = MirCond::from_u16(inst.aux);
                        let res = eval_int_cmp(cond, a, b);
                        inst = MirInst::const_int(inst.dst, MirType::I32, i64::from(res));
                    }
                }
                _ => {}
            }

            // Record known constants / SSA copy definitions.
            if inst.dst != NO_VREG {
                local_consts.remove(&inst.dst);
                match inst.op {
                    MirOp::ConstInt => {
                        let kv = KnownVal::Int(inst.const_int_val());
                        local_consts.insert(inst.dst, kv);
                        if def_counts[inst.dst as usize] == 1 {
                            global_consts[inst.dst as usize] = Some(kv);
                        }
                    }
                    MirOp::ConstF32 => {
                        let kv = KnownVal::F32(f32::from_bits(inst.src0));
                        local_consts.insert(inst.dst, kv);
                        if def_counts[inst.dst as usize] == 1 {
                            global_consts[inst.dst as usize] = Some(kv);
                        }
                    }
                    MirOp::Copy => {
                        if def_counts[inst.dst as usize] == 1 && def_counts[inst.src0 as usize] == 1
                        {
                            global_copies[inst.dst as usize] = Some(inst.src0);
                        }
                    }
                    _ => {}
                }
            }

            func.insts[idx] = inst;
        }
    }

    // 2b. Intra-block destination coalescing (`t = op(...); var = Copy(t)` -> `var = op(...)`)
    // when `t` is a single-def, single-use temporary of identical `MirType`!
    let mut coal_defs = vec![0u32; func.vreg_types.len()];
    let mut coal_uses = vec![0u32; func.vreg_types.len()];
    for inst in &func.insts {
        if inst.dst != NO_VREG {
            coal_defs[inst.dst as usize] += 1;
        }
        let (u_arr, u_len) = inst.inline_uses();
        for &u in &u_arr[..u_len] {
            coal_uses[u as usize] += 1;
        }
    }
    for bb in &func.blocks {
        let s = bb.start_inst as usize;
        let e = s + bb.inst_len as usize;
        let mut idx = s;
        while idx + 1 < e {
            let cur = func.insts[idx];
            let nxt = func.insts[idx + 1];
            if nxt.op == MirOp::Copy
                && cur.dst != NO_VREG
                && nxt.src0 == cur.dst
                && cur.ty == nxt.ty
                && func.vreg_types[cur.dst as usize] == func.vreg_types[nxt.dst as usize]
                && coal_defs[cur.dst as usize] == 1
                && coal_uses[cur.dst as usize] == 1
            {
                func.insts[idx].dst = nxt.dst;
                func.insts[idx + 1] = MirInst {
                    op: MirOp::Nop,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: 0,
                    src1: 0,
                };
                idx += 2;
                continue;
            }
            // Also prune trivial `v = Copy(v)` self-copies.
            if cur.op == MirOp::Copy && cur.dst == cur.src0 {
                func.insts[idx] = MirInst {
                    op: MirOp::Nop,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: 0,
                    src1: 0,
                };
            }
            idx += 1;
        }
    }

    // 3. Iterative Dead-Instruction Pruning driven by Pass 5 `(Gen, Kill)` Liveness Scan!
    for _round in 0..3 {
        let liveness = compute_mir_liveness(func, backend);
        let mut any_pruned = false;
        let mut new_blocks_insts: Vec<Vec<MirInst>> = Vec::with_capacity(func.blocks.len());

        for bb in &func.blocks {
            let s = bb.start_inst as usize;
            let e = s + bb.inst_len as usize;
            let mut kept = Vec::with_capacity(bb.inst_len as usize);
            for idx in s..e {
                let inst = func.insts[idx];
                if inst.op == MirOp::Nop {
                    any_pruned = true;
                    continue;
                }
                if !inst.has_side_effects() && inst.dst != NO_VREG {
                    let is_live_after = liveness.inst_live_out[idx].contains(inst.dst as usize);
                    if !is_live_after && inst.op != MirOp::Param {
                        any_pruned = true;
                        continue;
                    }
                }
                kept.push(inst);
            }
            new_blocks_insts.push(kept);
        }

        if !any_pruned {
            func.liveness = Some(liveness);
            return;
        }

        // Rebuild compact instruction stream after pruning dead instructions.
        let mut flat = Vec::new();
        for (bb_idx, b_insts) in new_blocks_insts.into_iter().enumerate() {
            func.blocks[bb_idx].start_inst = flat.len() as u32;
            func.blocks[bb_idx].inst_len = b_insts.len() as u32;
            flat.extend(b_insts);
        }
        func.insts = flat;
    }

    func.liveness = Some(compute_mir_liveness(func, backend));
}

pub fn compute_mir_liveness<B: ComputeBackend>(func: &MirFunc, backend: &B) -> LivenessResult {
    let uses_defs: Vec<(Vec<u32>, Vec<u32>, bool)> =
        func.insts.iter().map(|i| i.uses_and_defs()).collect();
    let transfers: Vec<LivenessTransfer> = backend.parallel_map(uses_defs.len(), |idx| {
        let (ref u, ref d, _) = uses_defs[idx];
        LivenessTransfer::from_uses_defs(u, d)
    });
    let blocks: Vec<LivenessBlock> = func
        .blocks
        .iter()
        .map(|b| LivenessBlock {
            start_inst: b.start_inst as usize,
            inst_len: b.inst_len as usize,
            succs: b.succs.iter().map(|&s| s as usize).collect(),
        })
        .collect();
    let vreg_is_float: Vec<bool> = func.vreg_types.iter().map(|t| t.is_float()).collect();
    analyze_liveness(
        &transfers,
        &blocks,
        func.vreg_types.len(),
        &vreg_is_float,
        &uses_defs,
        backend,
    )
}

fn fold_int_binop(op: MirOp, ty: MirType, a: i64, b: i64) -> Option<i64> {
    let wrap = |v: i64| -> i64 {
        if ty == MirType::I32 {
            (v as i32) as i64
        } else {
            v
        }
    };
    let res = match op {
        MirOp::Add => a.wrapping_add(b),
        MirOp::Sub => a.wrapping_sub(b),
        MirOp::Mul => a.wrapping_mul(b),
        MirOp::SDiv => {
            if b == 0 {
                return None;
            }
            if ty == MirType::I32 {
                ((a as i32).wrapping_div(b as i32)) as i64
            } else {
                a.wrapping_div(b)
            }
        }
        MirOp::UDiv => {
            if b == 0 {
                return None;
            }
            if ty == MirType::I32 {
                (((a as u32).wrapping_div(b as u32)) as i32) as i64
            } else {
                ((a as u64).wrapping_div(b as u64)) as i64
            }
        }
        MirOp::SRem => {
            if b == 0 {
                return None;
            }
            if ty == MirType::I32 {
                ((a as i32).wrapping_rem(b as i32)) as i64
            } else {
                a.wrapping_rem(b)
            }
        }
        MirOp::URem => {
            if b == 0 {
                return None;
            }
            if ty == MirType::I32 {
                (((a as u32).wrapping_rem(b as u32)) as i32) as i64
            } else {
                ((a as u64).wrapping_rem(b as u64)) as i64
            }
        }
        MirOp::And => a & b,
        MirOp::Or => a | b,
        MirOp::Xor => a ^ b,
        MirOp::Shl => a.wrapping_shl((b & 63) as u32),
        MirOp::AShr => {
            if ty == MirType::I32 {
                ((a as i32).wrapping_shr((b & 31) as u32)) as i64
            } else {
                a.wrapping_shr((b & 63) as u32)
            }
        }
        MirOp::LShr => {
            if ty == MirType::I32 {
                (((a as u32).wrapping_shr((b & 31) as u32)) as i32) as i64
            } else {
                ((a as u64).wrapping_shr((b & 63) as u32)) as i64
            }
        }
        _ => return None,
    };
    Some(wrap(res))
}

fn eval_int_cmp(cond: MirCond, a: i64, b: i64) -> bool {
    match cond {
        MirCond::Eq => a == b,
        MirCond::Ne => a != b,
        MirCond::SLt => a < b,
        MirCond::SLe => a <= b,
        MirCond::SGt => a > b,
        MirCond::SGe => a >= b,
        MirCond::ULt => (a as u64) < (b as u64),
        MirCond::ULe => (a as u64) <= (b as u64),
        MirCond::UGt => (a as u64) > (b as u64),
        MirCond::UGe => (a as u64) >= (b as u64),
    }
}
