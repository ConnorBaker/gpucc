//! Columnar Mid-Level SSA IR (`mir` Dialect), `-O2`-Style Optimizer, Pass 5 Liveness,
//! and Host / GPU Device (`gpu.module`) Module Splitter.
//!
//! Every `MirInst` is a fixed-width **16-byte `#[repr(C)]`** columnar record.

use std::collections::HashMap;

use crate::algebra::{ComputeBackend, SequentialBackend};
use crate::c99_ext::BitIntrinsicKind;
use crate::hir::{
    ExecSpace, HirBinOp, HirFunc, HirGlobalVar, HirLValue, HirModule, HirOpId, HirOpKind, HirStmt,
    HirStmtId, HirSymId, HirType, HirTypeTable, HirUnaryOp, SymLinkage, TypeId,
};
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
    U8 = 7,
    I16 = 8,
    U16 = 9,
    U32 = 10,
    F64 = 11,
}

impl MirType {
    pub fn from_hir(ty: TypeId, types: &HirTypeTable) -> Self {
        match types.get(ty) {
            HirType::Void => Self::Void,
            HirType::I8 => Self::I8,
            HirType::Bool | HirType::U8 => Self::U8,
            HirType::I16 => Self::I16,
            HirType::U16 => Self::U16,
            HirType::I32 => Self::I32,
            HirType::U32 => Self::U32,
            HirType::I64 => Self::I64,
            HirType::U64 => Self::U64,
            HirType::F32 => Self::F32,
            HirType::F64 => Self::F64,
            HirType::Ptr(_)
            | HirType::Struct(_)
            | HirType::Array { .. }
            | HirType::FnPtr(_) => Self::Ptr,
        }
    }

    #[inline]
    pub fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    #[inline]
    pub fn is_64bit(self) -> bool {
        matches!(self, Self::I64 | Self::U64 | Self::Ptr)
    }

    #[inline]
    pub fn is_32bit_int(self) -> bool {
        matches!(self, Self::I32 | Self::U32)
    }

    #[inline]
    pub fn byte_size(self) -> u32 {
        match self {
            Self::Void => 0,
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 | Self::Ptr => 8,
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
    /// `aux == 0`: `dst = &rodata_strings[src0]`; `aux == 1`: `dst = &call_symbols[src0]`
    GlobalAddr = 3,
    /// `dst = incoming_param(src0)`
    Param = 4,
    /// `dst = stack_slot_addr(slot_id = src0)`
    StackAddr = 5,
    /// `dst = src0`
    Copy = 6,
    /// `dst = f64::from_bits((src1 << 32) | src0)` (inline 64-bit IEEE-754 double constant)
    ConstF64 = 7,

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

    // Narrow & floating-point extensions / casts
    ZExt8 = 23,
    SExt16 = 24,
    ZExt16 = 25,
    SIToF64 = 26,
    UIToF32 = 27,
    UIToF64 = 28,
    F64ToSI = 29,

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
    /// Copy incoming by-value struct parameter (`dst = NO_VREG`, `src0 = dst_ptr`, `src1 = byte_size`, `aux = param_idx`).
    ParamStructCopy = 38,

    // Comparison: `dst (I32) = (src0 <MirCond(aux)> src1) ? 1 : 0`
    Cmp = 40,
    F32ToUI = 41,
    F64ToUI = 42,
    F32ToF64 = 43,
    F64ToF32 = 44,
    /// Bit manipulation intrinsic (`aux = BitIntrinsicKind as u16`, `src0 = operand`).
    BitIntrinsic = 45,

    // Memory & Atomics
    /// `dst = *(src0 + imm_byte_offset(src1))`
    Load = 50,
    /// `*(src0 + imm_byte_offset(aux)) = src1` (`dst = NO_VREG`)
    Store = 51,
    /// `dst (Ptr) = src0 (Ptr) + src1 (I64 byte offset)`
    PtrAdd = 52,
    /// `dst = atomic_load(src0)`
    AtomicLoad = 53,
    /// `atomic_store(src0, src1)` (`dst = NO_VREG`)
    AtomicStore = 54,
    /// `dst = atomic_fetch_add(src0, src1)`
    AtomicFetchAdd = 55,
    /// Full memory barrier (`__sync_synchronize`)
    Fence = 56,

    // GPU Special Register (`aux = GpuBuiltin as u16`)
    GpuReadReg = 60,

    // Function calls
    /// Stage call argument `aux` from `src0` immediately prior to `Call` / `CallIndirect`.
    CallArg = 70,
    /// `dst = call symbols[src0](num_args = aux)`
    Call = 71,
    /// `dst = call_indirect (*src0)(num_args = aux)`
    CallIndirect = 72,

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

    #[inline]
    pub fn const_int_val(&self) -> i64 {
        (((self.src1 as u64) << 32) | (self.src0 as u64)) as i64
    }

    #[inline]
    pub fn const_f64(dst: u32, val: f64) -> Self {
        let bits = val.to_bits();
        Self {
            op: MirOp::ConstF64,
            ty: MirType::F64,
            aux: 0,
            dst,
            src0: bits as u32,
            src1: (bits >> 32) as u32,
        }
    }

    #[inline]
    pub fn const_f64_bits(&self) -> u64 {
        ((self.src1 as u64) << 32) | (self.src0 as u64)
    }

    #[inline]
    pub fn const_f64_val(&self) -> f64 {
        f64::from_bits(self.const_f64_bits())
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
                | MirOp::AtomicLoad
                | MirOp::AtomicStore
                | MirOp::AtomicFetchAdd
                | MirOp::Fence
                | MirOp::ParamStructCopy
                | MirOp::CallArg
                | MirOp::Call
                | MirOp::CallIndirect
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
            | MirOp::ConstF64
            | MirOp::GlobalAddr
            | MirOp::Param
            | MirOp::StackAddr
            | MirOp::Fence
            | MirOp::GpuReadReg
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
            | MirOp::ZExt8
            | MirOp::SExt16
            | MirOp::ZExt16
            | MirOp::SIToF64
            | MirOp::UIToF32
            | MirOp::UIToF64
            | MirOp::F64ToSI
            | MirOp::F32ToUI
            | MirOp::F64ToUI
            | MirOp::F32ToF64
            | MirOp::F64ToF32
            | MirOp::BitIntrinsic
            | MirOp::ParamStructCopy
            | MirOp::Load
            | MirOp::AtomicLoad
            | MirOp::CallArg
            | MirOp::CallIndirect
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
            | MirOp::AtomicStore
            | MirOp::AtomicFetchAdd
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
        (
            uses,
            defs,
            matches!(self.op, MirOp::Call | MirOp::CallIndirect),
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MirStackSlot {
    pub size: u32,
    pub align: u32,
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
    pub insts: Vec<MirInst>,
    pub blocks: Vec<MirBlock>,
    pub call_symbols: Vec<String>,
    pub liveness: Option<LivenessResult>,
}

#[derive(Clone, Debug)]
pub struct MirExtern {
    pub name: String,
    pub ret_ty: MirType,
    pub param_tys: Vec<MirType>,
    pub variadic: bool,
}

#[derive(Clone, Debug)]
pub struct MirModule {
    pub funcs: Vec<MirFunc>,
    pub globals: Vec<HirGlobalVar>,
    pub externs: Vec<MirExtern>,
    pub rodata_strings: Vec<String>,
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
            ret_ty: MirType::from_hir(ef.ret_ty, &hir.types),
            param_tys: ef
                .param_tys
                .iter()
                .map(|&t| MirType::from_hir(t, &hir.types))
                .collect(),
            variadic: ef.variadic,
        })
        .collect();

    let funcs: Vec<MirFunc> = backend.parallel_compile_items(&hir.funcs, |_, hf| {
        let mut mf = lower_hir_func(hf, &hir.types);
        if hir.funcs.len() > 1 {
            optimize_and_analyze_mir_func(&mut mf, &SequentialBackend);
        } else {
            optimize_and_analyze_mir_func(&mut mf, backend);
        }
        mf
    });

    MirModule {
        funcs,
        globals: hir.globals.clone(),
        externs,
        rodata_strings: hir.rodata_strings.clone(),
    }
}

/// Split a `MirModule` into its **Host Module** and **GPU Device Module (`gpu.module`)**.
pub fn split_host_device(module: &MirModule) -> SplitMirModules {
    let host_funcs: Vec<MirFunc> = module
        .funcs
        .iter()
        .filter(|f| matches!(f.exec_space, ExecSpace::Host | ExecSpace::HostDevice))
        .cloned()
        .collect();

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

    SplitMirModules {
        host: MirModule {
            funcs: host_funcs,
            globals: module.globals.clone(),
            externs: module.externs.clone(),
            rodata_strings: module.rodata_strings.clone(),
        },
        device: MirModule {
            funcs: device_funcs,
            globals: Vec::new(),
            externs: Vec::new(),
            rodata_strings: Vec::new(),
        },
    }
}

// --- HIR -> MIR Structured CFG Lowering ---

struct MirBuilder<'a> {
    hf: &'a HirFunc,
    types: &'a HirTypeTable,
    vreg_types: Vec<MirType>,
    stack_slots: Vec<MirStackSlot>,
    /// Either `Ok(vreg)` for scalar variables or `Err(stack_slot_idx)` for structs / arrays / address-taken vars.
    sym_storage: Vec<Result<u32, u32>>,
    blocks_insts: Vec<Vec<MirInst>>,
    cur_bb: usize,
    call_symbols: Vec<String>,
    call_sym_map: HashMap<String, u32>,
    break_targets: Vec<usize>,
    continue_targets: Vec<usize>,
    /// `goto` label id -> basic block (created on first reference, forward or backward).
    label_blocks: HashMap<u32, usize>,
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
        let slot = self.sym_storage[sym.0 as usize].expect_err("expected stack-backed symbol");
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

    fn global_addr(&mut self, name: &str) -> u32 {
        let sym_id = self.intern_callee(name);
        let ptr = self.new_vreg(MirType::Ptr);
        self.emit(MirInst {
            op: MirOp::GlobalAddr,
            ty: MirType::Ptr,
            aux: 1,
            dst: ptr,
            src0: sym_id,
            src1: 0,
        });
        ptr
    }

    /// Resolve an lvalue ONCE into either `Ok((vreg, hir_ty))` for register-allocated locals
    /// or `Err((addr_vreg, hir_ty))` for memory-backed lvalues (preventing double evaluation of `arr[i++] += 1`!).
    fn eval_lvalue_place(&mut self, target: &HirLValue) -> Result<(u32, TypeId), (u32, TypeId)> {
        match target {
            HirLValue::Var(sym) => {
                let hty = self.hf.symbols[sym.0 as usize].ty;
                match self.sym_storage[sym.0 as usize] {
                    Ok(vreg) => Ok((vreg, hty)),
                    Err(_) => Err((self.sym_addr(*sym), hty)),
                }
            }
            HirLValue::GlobalVar(gname) => {
                // Type isn't stored on `HirLValue::GlobalVar`, caller supplies expected type if needed;
                // return VOID sentinel when caller uses its own `hop.ty`.
                Err((self.global_addr(gname), HirTypeTable::VOID))
            }
            HirLValue::Deref(ptr_op) => {
                let ptr = self.lower_op(*ptr_op);
                let hty = self.elem_hir_type(self.hf.ops[ptr_op.0 as usize].ty);
                Err((ptr, hty))
            }
            HirLValue::Index { base, index } => {
                let elem_ty = self.elem_hir_type(self.hf.ops[base.0 as usize].ty);
                let ptr = self.lower_element_ptr(*base, *index, elem_ty);
                Err((ptr, elem_ty))
            }
            HirLValue::Field {
                base,
                struct_id,
                field_idx,
                ..
            } => {
                let base_ptr = self.lower_op(*base);
                let sdef = &self.types.structs[struct_id.0 as usize];
                let offset = sdef.layout.field_offsets[*field_idx as usize];
                let fty = sdef.fields[*field_idx as usize].1;
                Err((self.offset_ptr(base_ptr, offset), fty))
            }
        }
    }

    fn emit_zero_bytes(&mut self, base_ptr: u32, mut off: u32, len: u32) {
        let end = off + len;
        let z64 = if off + 8 <= end && (off % 8 == 0) {
            let v = self.new_vreg(MirType::I64);
            self.emit(MirInst::const_int(v, MirType::I64, 0));
            Some(v)
        } else {
            None
        };
        if let Some(zv) = z64 {
            while off + 8 <= end {
                let p = self.offset_ptr(base_ptr, off);
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::I64,
                    aux: 0,
                    dst: NO_VREG,
                    src0: p,
                    src1: zv,
                });
                off += 8;
            }
        }
        if off + 4 <= end && (off % 4 == 0) {
            let zv = self.new_vreg(MirType::I32);
            self.emit(MirInst::const_int(zv, MirType::I32, 0));
            while off + 4 <= end {
                let p = self.offset_ptr(base_ptr, off);
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::I32,
                    aux: 0,
                    dst: NO_VREG,
                    src0: p,
                    src1: zv,
                });
                off += 4;
            }
        }
        if off < end {
            let zv = self.new_vreg(MirType::U8);
            self.emit(MirInst::const_int(zv, MirType::U8, 0));
            while off < end {
                let p = self.offset_ptr(base_ptr, off);
                self.emit(MirInst {
                    op: MirOp::Store,
                    ty: MirType::U8,
                    aux: 0,
                    dst: NO_VREG,
                    src0: p,
                    src1: zv,
                });
                off += 1;
            }
        }
    }

    fn lower_stmt_slice(&mut self, slice: (u32, u32)) {
        let start = slice.0 as usize;
        let end = start + slice.1 as usize;
        for idx in start..end {
            let sid = self.hf.block_items[idx];
            self.lower_stmt_reachable(sid);
        }
    }

    /// Lower `sid` unless it is dead code after `return` / `break` / `continue` / `goto`. Code after a
    /// terminator becomes reachable again at a `goto` label, so a statement that IS or CONTAINS a
    /// label is always lowered (into a fresh block when the current one is already closed).
    fn lower_stmt_reachable(&mut self, sid: HirStmtId) {
        if self.is_cur_terminated() {
            if !self.stmt_contains_label(sid) {
                return;
            }
            if !matches!(self.hf.stmts[sid.0 as usize], HirStmt::Label(_)) {
                // e.g. `return 0; if (c) { retry: ... }`: only the label is a live entry point; the
                // enclosing statement's own header lowers into an unreachable block.
                self.cur_bb = self.new_block();
            }
        }
        self.lower_stmt(sid);
    }

    fn stmt_contains_label(&self, sid: HirStmtId) -> bool {
        let slice_has = |this: &Self, slice: (u32, u32)| -> bool {
            let start = slice.0 as usize;
            (start..start + slice.1 as usize)
                .any(|idx| this.stmt_contains_label(this.hf.block_items[idx]))
        };
        match &self.hf.stmts[sid.0 as usize] {
            HirStmt::Label(_) => true,
            HirStmt::If {
                then_slice,
                else_slice,
                ..
            } => slice_has(self, *then_slice) || slice_has(self, *else_slice),
            HirStmt::While { body_slice, .. }
            | HirStmt::DoWhile { body_slice, .. }
            | HirStmt::Switch { body_slice, .. } => slice_has(self, *body_slice),
            HirStmt::For {
                body_slice,
                step_slice,
                ..
            } => slice_has(self, *body_slice) || slice_has(self, *step_slice),
            _ => false,
        }
    }

    fn label_block(&mut self, label: u32) -> usize {
        if let Some(&bb) = self.label_blocks.get(&label) {
            return bb;
        }
        let bb = self.new_block();
        self.label_blocks.insert(label, bb);
        bb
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
                            Ok(vreg) => {
                                self.emit(MirInst {
                                    op: MirOp::Copy,
                                    ty: sym_ty,
                                    aux: 0,
                                    dst: vreg,
                                    src0: val,
                                    src1: 0,
                                });
                            }
                            Err(_) => {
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
            HirStmt::ZeroBytes { sym, offset, len } => {
                if *len > 0 {
                    let base = self.sym_addr(*sym);
                    self.emit_zero_bytes(base, *offset, *len);
                }
            }
            HirStmt::Assign { target, value } => {
                let _ = self.emit_assign_lvalue(target, *value);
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

                self.break_targets.push(exit_bb);
                self.continue_targets.push(header_bb);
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
                self.break_targets.pop();
                self.continue_targets.pop();

                self.cur_bb = exit_bb;
            }
            HirStmt::For {
                cond,
                body_slice,
                step_slice,
            } => {
                let header_bb = self.new_block();
                let body_bb = self.new_block();
                let has_step = step_slice.1 > 0;
                let step_bb = if has_step { self.new_block() } else { header_bb };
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

                self.break_targets.push(exit_bb);
                self.continue_targets.push(step_bb);
                self.cur_bb = body_bb;
                self.lower_stmt_slice(*body_slice);
                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: step_bb as u32,
                    src1: 0,
                });
                self.break_targets.pop();
                self.continue_targets.pop();

                if has_step {
                    self.cur_bb = step_bb;
                    self.lower_stmt_slice(*step_slice);
                    self.emit(MirInst {
                        op: MirOp::Br,
                        ty: MirType::Void,
                        aux: 0,
                        dst: NO_VREG,
                        src0: header_bb as u32,
                        src1: 0,
                    });
                }

                self.cur_bb = exit_bb;
            }
            HirStmt::DoWhile { body_slice, cond } => {
                let body_bb = self.new_block();
                let cond_bb = self.new_block();
                let exit_bb = self.new_block();

                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: body_bb as u32,
                    src1: 0,
                });

                self.break_targets.push(exit_bb);
                self.continue_targets.push(cond_bb);
                self.cur_bb = body_bb;
                self.lower_stmt_slice(*body_slice);
                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: cond_bb as u32,
                    src1: 0,
                });
                self.break_targets.pop();
                self.continue_targets.pop();

                self.cur_bb = cond_bb;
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

                self.cur_bb = exit_bb;
            }
            HirStmt::Switch {
                cond,
                body_slice,
                cases,
                default_offset,
            } => {
                let disc_raw = self.lower_op(*cond);
                let disc_ty = self.vreg_types[disc_raw as usize];
                let cmp_ty = if disc_ty.is_64bit() {
                    disc_ty
                } else {
                    MirType::I32
                };
                let disc = if disc_ty == cmp_ty {
                    disc_raw
                } else {
                    self.emit_mir_cast(disc_raw, disc_ty, cmp_ty, false)
                };

                let total_stmts = body_slice.1;
                let exit_bb = self.new_block();

                // Map each unique statement offset referenced by `case` / `default` to a basic block.
                let mut offset_to_bb: HashMap<u32, usize> = HashMap::new();
                for &(_, off) in cases {
                    if off >= total_stmts {
                        offset_to_bb.insert(off, exit_bb);
                    } else {
                        offset_to_bb.entry(off).or_insert_with(|| self.new_block());
                    }
                }
                if let Some(doff) = *default_offset {
                    if doff >= total_stmts {
                        offset_to_bb.insert(doff, exit_bb);
                    } else {
                        offset_to_bb.entry(doff).or_insert_with(|| self.new_block());
                    }
                }
                let default_bb = default_offset
                    .and_then(|doff| offset_to_bb.get(&doff).copied())
                    .unwrap_or(exit_bb);

                // Emit sequential dispatch comparisons across `cases`.
                for &(cval, coff) in cases {
                    let target_bb = offset_to_bb[&coff];
                    let next_test_bb = self.new_block();
                    let k_vreg = self.new_vreg(cmp_ty);
                    self.emit(MirInst::const_int(k_vreg, cmp_ty, cval));
                    let eq_vreg = self.new_vreg(MirType::I32);
                    self.emit(MirInst {
                        op: MirOp::Cmp,
                        ty: MirType::I32,
                        aux: MirCond::Eq as u16,
                        dst: eq_vreg,
                        src0: disc,
                        src1: k_vreg,
                    });
                    self.emit(MirInst {
                        op: MirOp::BrCond,
                        ty: MirType::Void,
                        aux: next_test_bb as u16,
                        dst: NO_VREG,
                        src0: eq_vreg,
                        src1: target_bb as u32,
                    });
                    self.cur_bb = next_test_bb;
                }
                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: default_bb as u32,
                    src1: 0,
                });

                self.break_targets.push(exit_bb);
                let start = body_slice.0;
                for rel_idx in 0..total_stmts {
                    if let Some(&lbl_bb) = offset_to_bb.get(&rel_idx) {
                        if !self.is_cur_terminated() {
                            self.emit(MirInst {
                                op: MirOp::Br,
                                ty: MirType::Void,
                                aux: 0,
                                dst: NO_VREG,
                                src0: lbl_bb as u32,
                                src1: 0,
                            });
                        }
                        self.cur_bb = lbl_bb;
                    }
                    let sid = self.hf.block_items[(start + rel_idx) as usize];
                    self.lower_stmt_reachable(sid);
                }
                if !self.is_cur_terminated() {
                    self.emit(MirInst {
                        op: MirOp::Br,
                        ty: MirType::Void,
                        aux: 0,
                        dst: NO_VREG,
                        src0: exit_bb as u32,
                        src1: 0,
                    });
                }
                self.break_targets.pop();
                self.cur_bb = exit_bb;
            }
            HirStmt::Label(label) => {
                let bb = self.label_block(*label);
                // Fall through from the preceding statement into the labeled one.
                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: bb as u32,
                    src1: 0,
                });
                self.cur_bb = bb;
            }
            HirStmt::Goto(label) => {
                let bb = self.label_block(*label);
                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: bb as u32,
                    src1: 0,
                });
            }
            HirStmt::Break => {
                if let Some(&target_bb) = self.break_targets.last() {
                    self.emit(MirInst {
                        op: MirOp::Br,
                        ty: MirType::Void,
                        aux: 0,
                        dst: NO_VREG,
                        src0: target_bb as u32,
                        src1: 0,
                    });
                }
            }
            HirStmt::Continue => {
                if let Some(&target_bb) = self.continue_targets.last() {
                    self.emit(MirInst {
                        op: MirOp::Br,
                        ty: MirType::Void,
                        aux: 0,
                        dst: NO_VREG,
                        src0: target_bb as u32,
                        src1: 0,
                    });
                }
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
        }
    }

    fn emit_assign_lvalue(&mut self, target: &HirLValue, value: HirOpId) -> u32 {
        let val = self.lower_op(value);
        let val_hir_ty = self.hf.ops[value.0 as usize].ty;
        if let HirType::Struct(struct_id) = *self.types.get(val_hir_ty) {
            let dst_ptr = match target {
                HirLValue::Var(sym) => self.sym_addr(*sym),
                HirLValue::GlobalVar(gname) => self.global_addr(gname),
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
            return dst_ptr;
        }

        let val_ty = self.vreg_types[val as usize];
        match self.eval_lvalue_place(target) {
            Ok((vreg, _)) => {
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
            Err((ptr, _)) => {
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
        val
    }

    fn elem_hir_type(&self, ptr_ty: TypeId) -> TypeId {
        match *self.types.get(ptr_ty) {
            HirType::Ptr(inner) | HirType::Array { elem: inner, .. } => inner,
            _ => HirTypeTable::I8,
        }
    }

    /// Normalize any scalar/pointer/float/double value `val` to a 32-bit `0` or `1` (`val != 0`).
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
        } else if ty == MirType::F64 {
            self.emit(MirInst::const_f64(zero, 0.0));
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
        let idx64 = match idx_ty {
            MirType::I32 => {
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
            }
            MirType::U32 => {
                let ext = self.new_vreg(MirType::U64);
                self.emit(MirInst {
                    op: MirOp::ZExt32To64,
                    ty: MirType::U64,
                    aux: 0,
                    dst: ext,
                    src0: idx_raw,
                    src1: 0,
                });
                ext
            }
            MirType::I8 | MirType::I16 => self.emit_mir_cast(idx_raw, idx_ty, MirType::I64, false),
            MirType::U8 | MirType::U16 => self.emit_mir_cast(idx_raw, idx_ty, MirType::U64, true),
            _ => idx_raw,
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

    fn emit_mir_cast(
        &mut self,
        mut src: u32,
        mut src_mty: MirType,
        dst_mty: MirType,
        src_is_unsigned: bool,
    ) -> u32 {
        if src_mty == dst_mty
            && !matches!(
                dst_mty,
                MirType::I8 | MirType::U8 | MirType::I16 | MirType::U16
            )
        {
            return src;
        }

        // Step 1: If destination is narrow (`I8`/`U8`/`I16`/`U16`), convert float->int first if needed, then narrow-extend!
        if matches!(
            dst_mty,
            MirType::I8 | MirType::U8 | MirType::I16 | MirType::U16
        ) {
            if src_mty == MirType::F32 {
                let tmp = self.new_vreg(MirType::I32);
                self.emit(MirInst {
                    op: MirOp::F32ToSI,
                    ty: MirType::I32,
                    aux: 0,
                    dst: tmp,
                    src0: src,
                    src1: 0,
                });
                src = tmp;
            } else if src_mty == MirType::F64 {
                let tmp = self.new_vreg(MirType::I32);
                self.emit(MirInst {
                    op: MirOp::F64ToSI,
                    ty: MirType::I32,
                    aux: 0,
                    dst: tmp,
                    src0: src,
                    src1: 0,
                });
                src = tmp;
            }
            let nop = match dst_mty {
                MirType::I8 => MirOp::SExt8,
                MirType::U8 => MirOp::ZExt8,
                MirType::I16 => MirOp::SExt16,
                MirType::U16 => MirOp::ZExt16,
                _ => unreachable!(),
            };
            let dst = self.new_vreg(dst_mty);
            self.emit(MirInst {
                op: nop,
                ty: dst_mty,
                aux: 0,
                dst,
                src0: src,
                src1: 0,
            });
            return dst;
        }

        // Step 2: If source is narrow (`I8`/`U8`/`I16`/`U16`), widen to `I32` or `U32` (or direct to 64-bit int)!
        match src_mty {
            MirType::I8 => {
                let target_int = if dst_mty.is_64bit() {
                    dst_mty
                } else {
                    MirType::I32
                };
                let ext = self.new_vreg(target_int);
                self.emit(MirInst {
                    op: MirOp::SExt8,
                    ty: target_int,
                    aux: 0,
                    dst: ext,
                    src0: src,
                    src1: 0,
                });
                if target_int == dst_mty {
                    return ext;
                }
                src = ext;
                src_mty = target_int;
            }
            MirType::U8 => {
                let target_int = if dst_mty.is_64bit() {
                    dst_mty
                } else {
                    MirType::I32
                };
                let ext = self.new_vreg(target_int);
                self.emit(MirInst {
                    op: MirOp::ZExt8,
                    ty: target_int,
                    aux: 0,
                    dst: ext,
                    src0: src,
                    src1: 0,
                });
                if target_int == dst_mty {
                    return ext;
                }
                src = ext;
                src_mty = target_int;
            }
            MirType::I16 => {
                let target_int = if dst_mty.is_64bit() {
                    dst_mty
                } else {
                    MirType::I32
                };
                let ext = self.new_vreg(target_int);
                self.emit(MirInst {
                    op: MirOp::SExt16,
                    ty: target_int,
                    aux: 0,
                    dst: ext,
                    src0: src,
                    src1: 0,
                });
                if target_int == dst_mty {
                    return ext;
                }
                src = ext;
                src_mty = target_int;
            }
            MirType::U16 => {
                let target_int = if dst_mty.is_64bit() {
                    dst_mty
                } else {
                    MirType::I32
                };
                let ext = self.new_vreg(target_int);
                self.emit(MirInst {
                    op: MirOp::ZExt16,
                    ty: target_int,
                    aux: 0,
                    dst: ext,
                    src0: src,
                    src1: 0,
                });
                if target_int == dst_mty {
                    return ext;
                }
                src = ext;
                src_mty = target_int;
            }
            _ => {}
        }

        // Step 3: Full 32/64-bit integer <-> pointer <-> F32 <-> F64 cast matrix.
        let cop = match (src_mty, dst_mty) {
            (MirType::F32, MirType::F64) => MirOp::F32ToF64,
            (MirType::F64, MirType::F32) => MirOp::F64ToF32,
            (MirType::I32 | MirType::I64, MirType::F32) => MirOp::SIToF32,
            (MirType::U32 | MirType::U64 | MirType::Ptr, MirType::F32) => MirOp::UIToF32,
            (MirType::I32 | MirType::I64, MirType::F64) => MirOp::SIToF64,
            (MirType::U32 | MirType::U64 | MirType::Ptr, MirType::F64) => MirOp::UIToF64,
            (MirType::F32, MirType::I32 | MirType::I64) => MirOp::F32ToSI,
            (MirType::F32, MirType::U32 | MirType::U64 | MirType::Ptr) => MirOp::F32ToUI,
            (MirType::F64, MirType::I32 | MirType::I64) => MirOp::F64ToSI,
            (MirType::F64, MirType::U32 | MirType::U64 | MirType::Ptr) => MirOp::F64ToUI,
            (MirType::I32, MirType::I64 | MirType::U64 | MirType::Ptr) => {
                if src_is_unsigned {
                    MirOp::ZExt32To64
                } else {
                    MirOp::SExt32To64
                }
            }
            (MirType::U32, MirType::I64 | MirType::U64 | MirType::Ptr) => MirOp::ZExt32To64,
            (MirType::I64 | MirType::U64 | MirType::Ptr, MirType::I32 | MirType::U32) => {
                MirOp::Trunc64To32
            }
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
            HirOpKind::ConstDouble(v) => {
                let dst = self.new_vreg(MirType::F64);
                self.emit(MirInst::const_f64(dst, *v));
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
            HirOpKind::GlobalVar(gname) => {
                let addr = self.global_addr(gname);
                if matches!(
                    self.types.get(hop.ty),
                    HirType::Struct(_) | HirType::Array { .. }
                ) {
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
            HirOpKind::FuncAddr(fname) => self.global_addr(fname),
            HirOpKind::Var(sym) => match self.sym_storage[sym.0 as usize] {
                // Return scalar `vreg` directly without redundant temporary `MirOp::Copy` spam!
                Ok(vreg) => vreg,
                Err(_) => {
                    let addr = self.sym_addr(*sym);
                    if matches!(
                        self.types.get(hop.ty),
                        HirType::Struct(_) | HirType::Array { .. }
                    ) {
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
            HirOpKind::BitIntrinsic { kind, arg } => {
                let src = self.lower_op(*arg);
                let dst = self.new_vreg(mty);
                self.emit(MirInst {
                    op: MirOp::BitIntrinsic,
                    ty: mty,
                    aux: *kind as u16,
                    dst,
                    src0: src,
                    src1: 0,
                });
                dst
            }
            HirOpKind::AtomicLoad { ptr } => {
                let p = self.lower_op(*ptr);
                let dst = self.new_vreg(mty);
                self.emit(MirInst {
                    op: MirOp::AtomicLoad,
                    ty: mty,
                    aux: 0,
                    dst,
                    src0: p,
                    src1: 0,
                });
                dst
            }
            HirOpKind::AtomicStore { ptr, val } => {
                let p = self.lower_op(*ptr);
                let v = self.lower_op(*val);
                let vty = self.vreg_types[v as usize];
                self.emit(MirInst {
                    op: MirOp::AtomicStore,
                    ty: vty,
                    aux: 0,
                    dst: NO_VREG,
                    src0: p,
                    src1: v,
                });
                NO_VREG
            }
            HirOpKind::AtomicFetchAdd { ptr, val } => {
                let p = self.lower_op(*ptr);
                let v = self.lower_op(*val);
                let dst = self.new_vreg(mty);
                self.emit(MirInst {
                    op: MirOp::AtomicFetchAdd,
                    ty: mty,
                    aux: 0,
                    dst,
                    src0: p,
                    src1: v,
                });
                dst
            }
            HirOpKind::Fence => {
                self.emit(MirInst {
                    op: MirOp::Fence,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: 0,
                    src1: 0,
                });
                NO_VREG
            }
            HirOpKind::Unary { op, arg } => match op {
                HirUnaryOp::AddrOf => match &self.hf.ops[arg.0 as usize].kind {
                    HirOpKind::Var(sym) => self.sym_addr(*sym),
                    HirOpKind::GlobalVar(gname) => self.global_addr(gname),
                    HirOpKind::FuncAddr(fname) => self.global_addr(fname),
                    HirOpKind::Index { base, index } => {
                        let elem_ty = self.hf.ops[arg.0 as usize].ty;
                        self.lower_element_ptr(*base, *index, elem_ty)
                    }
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
                    _ => self.lower_op(*arg),
                },
                HirUnaryOp::Deref => {
                    let ptr = self.lower_op(*arg);
                    if matches!(
                        self.types.get(hop.ty),
                        HirType::Struct(_) | HirType::Array { .. }
                    ) {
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
                    } else if src_ty == MirType::F64 {
                        self.emit(MirInst::const_f64(zero, 0.0));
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
                // C99 6.3.1.2: converting ANY scalar/pointer/float to `_Bool` yields `(x != 0) ? 1 : 0`!
                if *target_ty == HirTypeTable::BOOL {
                    let nz = self.emit_is_nonzero(src);
                    return self.emit_mir_cast(nz, MirType::I32, MirType::U8, true);
                }
                let dst_mty = MirType::from_hir(*target_ty, self.types);
                let src_is_u = self.types.is_unsigned(src_hir_ty);
                self.emit_mir_cast(src, src_mty, dst_mty, src_is_u)
            }
            HirOpKind::Ternary {
                cond,
                then_op,
                else_op,
            } => {
                let raw_c = self.lower_op(*cond);
                let cond_v = self.ensure_bool_i32(raw_c);
                let then_bb = self.new_block();
                let else_bb = self.new_block();
                let join_bb = self.new_block();
                let res = if mty == MirType::Void {
                    NO_VREG
                } else {
                    self.new_vreg(mty)
                };

                self.emit(MirInst {
                    op: MirOp::BrCond,
                    ty: MirType::Void,
                    aux: else_bb as u16,
                    dst: NO_VREG,
                    src0: cond_v,
                    src1: then_bb as u32,
                });

                self.cur_bb = then_bb;
                let tv = self.lower_op(*then_op);
                if res != NO_VREG {
                    self.emit(MirInst {
                        op: MirOp::Copy,
                        ty: mty,
                        aux: 0,
                        dst: res,
                        src0: tv,
                        src1: 0,
                    });
                }
                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: join_bb as u32,
                    src1: 0,
                });

                self.cur_bb = else_bb;
                let ev = self.lower_op(*else_op);
                if res != NO_VREG {
                    self.emit(MirInst {
                        op: MirOp::Copy,
                        ty: mty,
                        aux: 0,
                        dst: res,
                        src0: ev,
                        src1: 0,
                    });
                }
                self.emit(MirInst {
                    op: MirOp::Br,
                    ty: MirType::Void,
                    aux: 0,
                    dst: NO_VREG,
                    src0: join_bb as u32,
                    src1: 0,
                });

                self.cur_bb = join_bb;
                res
            }
            HirOpKind::Assign { target, value } => self.emit_assign_lvalue(target, *value),
            HirOpKind::CompoundAssign {
                op,
                target,
                rhs,
                ptr_stride,
            } => {
                let place = self.eval_lvalue_place(target);
                let rhs_v = self.lower_op(*rhs);
                let rhs_hir_ty = self.hf.ops[rhs.0 as usize].ty;
                let old_val = match place {
                    Ok((vreg, _)) => vreg,
                    Err((ptr, _)) => {
                        let tmp = self.new_vreg(mty);
                        self.emit(MirInst {
                            op: MirOp::Load,
                            ty: mty,
                            aux: 0,
                            dst: tmp,
                            src0: ptr,
                            src1: 0,
                        });
                        tmp
                    }
                };

                let new_val = if let Some(stride) = *ptr_stride {
                    let scaled = if stride == 1 {
                        rhs_v
                    } else {
                        let sv = self.new_vreg(MirType::I64);
                        self.emit(MirInst::const_int(sv, MirType::I64, stride as i64));
                        let prod = self.new_vreg(MirType::I64);
                        self.emit(MirInst {
                            op: MirOp::Mul,
                            ty: MirType::I64,
                            aux: 0,
                            dst: prod,
                            src0: rhs_v,
                            src1: sv,
                        });
                        prod
                    };
                    let delta = if *op == HirBinOp::Sub {
                        let neg = self.new_vreg(MirType::I64);
                        self.emit(MirInst {
                            op: MirOp::Neg,
                            ty: MirType::I64,
                            aux: 0,
                            dst: neg,
                            src0: scaled,
                            src1: 0,
                        });
                        neg
                    } else {
                        scaled
                    };
                    let dst = self.new_vreg(MirType::Ptr);
                    self.emit(MirInst {
                        op: MirOp::PtrAdd,
                        ty: MirType::Ptr,
                        aux: 0,
                        dst,
                        src0: old_val,
                        src1: delta,
                    });
                    dst
                } else {
                    let common_hir = if matches!(op, HirBinOp::Shl | HirBinOp::Shr) {
                        crate::c99_ext::promote_c99_integer(hop.ty)
                    } else {
                        crate::c99_ext::usual_arithmetic_type(hop.ty, rhs_hir_ty)
                    };
                    let common_mty = MirType::from_hir(common_hir, self.types);
                    let lhs_c = self.emit_mir_cast(
                        old_val,
                        mty,
                        common_mty,
                        self.types.is_unsigned(hop.ty),
                    );
                    let rhs_c = self.emit_mir_cast(
                        rhs_v,
                        self.vreg_types[rhs_v as usize],
                        common_mty,
                        self.types.is_unsigned(rhs_hir_ty),
                    );
                    let is_u = self.types.is_unsigned(common_hir);
                    let mop = match (op, is_u) {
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
                    let res_c = self.new_vreg(common_mty);
                    self.emit(MirInst {
                        op: mop,
                        ty: common_mty,
                        aux: 0,
                        dst: res_c,
                        src0: lhs_c,
                        src1: rhs_c,
                    });
                    if hop.ty == HirTypeTable::BOOL {
                        let nz = self.emit_is_nonzero(res_c);
                        self.emit_mir_cast(nz, MirType::I32, MirType::U8, true)
                    } else {
                        self.emit_mir_cast(res_c, common_mty, mty, is_u)
                    }
                };

                match place {
                    Ok((vreg, _)) => {
                        self.emit(MirInst {
                            op: MirOp::Copy,
                            ty: mty,
                            aux: 0,
                            dst: vreg,
                            src0: new_val,
                            src1: 0,
                        });
                    }
                    Err((ptr, _)) => {
                        self.emit(MirInst {
                            op: MirOp::Store,
                            ty: mty,
                            aux: 0,
                            dst: NO_VREG,
                            src0: ptr,
                            src1: new_val,
                        });
                    }
                }
                new_val
            }
            HirOpKind::IncDec {
                target,
                is_inc,
                is_post,
                ptr_stride,
            } => {
                let place = self.eval_lvalue_place(target);
                let old_val = match place {
                    Ok((vreg, _)) => {
                        if *is_post {
                            let snap = self.new_vreg(mty);
                            self.emit(MirInst {
                                op: MirOp::Copy,
                                ty: mty,
                                aux: 0,
                                dst: snap,
                                src0: vreg,
                                src1: 0,
                            });
                            snap
                        } else {
                            vreg
                        }
                    }
                    Err((ptr, _)) => {
                        let tmp = self.new_vreg(mty);
                        self.emit(MirInst {
                            op: MirOp::Load,
                            ty: mty,
                            aux: 0,
                            dst: tmp,
                            src0: ptr,
                            src1: 0,
                        });
                        tmp
                    }
                };

                let new_val = if let Some(stride) = *ptr_stride {
                    let delta = if *is_inc {
                        stride as i64
                    } else {
                        -(stride as i64)
                    };
                    let dv = self.new_vreg(MirType::I64);
                    self.emit(MirInst::const_int(dv, MirType::I64, delta));
                    let dst = self.new_vreg(MirType::Ptr);
                    self.emit(MirInst {
                        op: MirOp::PtrAdd,
                        ty: MirType::Ptr,
                        aux: 0,
                        dst,
                        src0: old_val,
                        src1: dv,
                    });
                    dst
                } else if mty == MirType::F32 {
                    let one = self.new_vreg(MirType::F32);
                    self.emit(MirInst {
                        op: MirOp::ConstF32,
                        ty: MirType::F32,
                        aux: 0,
                        dst: one,
                        src0: 1.0f32.to_bits(),
                        src1: 0,
                    });
                    let dst = self.new_vreg(MirType::F32);
                    self.emit(MirInst {
                        op: if *is_inc { MirOp::Add } else { MirOp::Sub },
                        ty: MirType::F32,
                        aux: 0,
                        dst,
                        src0: old_val,
                        src1: one,
                    });
                    dst
                } else if mty == MirType::F64 {
                    let one = self.new_vreg(MirType::F64);
                    self.emit(MirInst::const_f64(one, 1.0));
                    let dst = self.new_vreg(MirType::F64);
                    self.emit(MirInst {
                        op: if *is_inc { MirOp::Add } else { MirOp::Sub },
                        ty: MirType::F64,
                        aux: 0,
                        dst,
                        src0: old_val,
                        src1: one,
                    });
                    dst
                } else {
                    let arith_ty = if mty.is_64bit() { mty } else { MirType::I32 };
                    let w_old = self.emit_mir_cast(
                        old_val,
                        mty,
                        arith_ty,
                        self.types.is_unsigned(hop.ty),
                    );
                    let one = self.new_vreg(arith_ty);
                    self.emit(MirInst::const_int(one, arith_ty, 1));
                    let sum = self.new_vreg(arith_ty);
                    self.emit(MirInst {
                        op: if *is_inc { MirOp::Add } else { MirOp::Sub },
                        ty: arith_ty,
                        aux: 0,
                        dst: sum,
                        src0: w_old,
                        src1: one,
                    });
                    if hop.ty == HirTypeTable::BOOL {
                        let nz = self.emit_is_nonzero(sum);
                        self.emit_mir_cast(nz, MirType::I32, MirType::U8, true)
                    } else {
                        self.emit_mir_cast(sum, arith_ty, mty, self.types.is_unsigned(hop.ty))
                    }
                };

                match place {
                    Ok((vreg, _)) => {
                        self.emit(MirInst {
                            op: MirOp::Copy,
                            ty: mty,
                            aux: 0,
                            dst: vreg,
                            src0: new_val,
                            src1: 0,
                        });
                    }
                    Err((ptr, _)) => {
                        self.emit(MirInst {
                            op: MirOp::Store,
                            ty: mty,
                            aux: 0,
                            dst: NO_VREG,
                            src0: ptr,
                            src1: new_val,
                        });
                    }
                }
                if *is_post { old_val } else { new_val }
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
                if matches!(
                    self.types.get(hop.ty),
                    HirType::Struct(_) | HirType::Array { .. }
                ) {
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
                if matches!(
                    self.types.get(hop.ty),
                    HirType::Struct(_) | HirType::Array { .. }
                ) {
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
                let mut arg_vregs = Vec::with_capacity(*args_len as usize);
                for idx in s..e {
                    arg_vregs.push(self.lower_op(self.hf.call_args[idx]));
                }
                for (arg_i, av) in arg_vregs.into_iter().enumerate() {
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
            HirOpKind::CallIndirect {
                callee,
                args_start,
                args_len,
            } => {
                let fn_ptr = self.lower_op(*callee);
                let s = *args_start as usize;
                let e = s + *args_len as usize;
                let mut arg_vregs = Vec::with_capacity(*args_len as usize);
                for idx in s..e {
                    arg_vregs.push(self.lower_op(self.hf.call_args[idx]));
                }
                for (arg_i, av) in arg_vregs.into_iter().enumerate() {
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
                let dst = if mty == MirType::Void {
                    NO_VREG
                } else {
                    self.new_vreg(mty)
                };
                self.emit(MirInst {
                    op: MirOp::CallIndirect,
                    ty: mty,
                    aux: *args_len,
                    dst,
                    src0: fn_ptr,
                    src1: 0,
                });
                dst
            }
        }
    }
}

fn lower_hir_func(hf: &HirFunc, types: &HirTypeTable) -> MirFunc {
    let mut builder = MirBuilder {
        hf,
        types,
        vreg_types: Vec::new(),
        stack_slots: Vec::new(),
        sym_storage: Vec::with_capacity(hf.symbols.len()),
        blocks_insts: vec![Vec::new()],
        cur_bb: 0,
        call_symbols: Vec::new(),
        call_sym_map: HashMap::new(),
        label_blocks: HashMap::new(),
        break_targets: Vec::new(),
        continue_targets: Vec::new(),
    };

    // Allocate virtual registers or stack slots for parameters and locals.
    for sym in &hf.symbols {
        let is_aggregate = matches!(types.get(sym.ty), HirType::Struct(_) | HirType::Array { .. });
        if is_aggregate || sym.address_taken {
            let slot = builder.stack_slots.len() as u32;
            builder.stack_slots.push(MirStackSlot {
                size: types.size_of(sym.ty).max(1),
                align: types.align_of(sym.ty).max(1),
            });
            builder.sym_storage.push(Err(slot));
        } else {
            let v = builder.new_vreg(MirType::from_hir(sym.ty, types));
            builder.sym_storage.push(Ok(v));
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
                Ok(vreg) => {
                    builder.emit(MirInst {
                        op: MirOp::Param,
                        ty: pty,
                        aux: 0,
                        dst: vreg,
                        src0: p_idx as u32,
                        src1: 0,
                    });
                }
                Err(_) => {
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
        } else if ret_ty == MirType::F32 {
            let z = builder.new_vreg(MirType::F32);
            builder.emit(MirInst {
                op: MirOp::ConstF32,
                ty: MirType::F32,
                aux: 0,
                dst: z,
                src0: 0.0f32.to_bits(),
                src1: 0,
            });
            z
        } else if ret_ty == MirType::F64 {
            let z = builder.new_vreg(MirType::F64);
            builder.emit(MirInst::const_f64(z, 0.0));
            z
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
    F64(f64),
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

            // Propagate single-def SSA copies on operands driven strictly by `inline_uses()`.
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
            if u_len >= 1 && inst.src0 != NO_VREG {
                inst.src0 = resolve_copy(inst.src0, &global_copies, &def_counts);
            }
            if u_len >= 2 && inst.src1 != NO_VREG {
                inst.src1 = resolve_copy(inst.src1, &global_copies, &def_counts);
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
                            KnownVal::F64(d) => MirInst::const_f64(inst.dst, d),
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
                    } else if let Some(KnownVal::F64(d)) = c0 {
                        inst = MirInst::const_f64(inst.dst, -d);
                    }
                }
                MirOp::SExt32To64 => {
                    if let Some(KnownVal::Int(v)) = c0 {
                        inst = MirInst::const_int(inst.dst, inst.ty, (v as i32) as i64);
                    }
                }
                MirOp::ZExt32To64 => {
                    if let Some(KnownVal::Int(v)) = c0 {
                        inst = MirInst::const_int(inst.dst, inst.ty, (v as u32) as i64);
                    }
                }
                MirOp::Trunc64To32 => {
                    if let Some(KnownVal::Int(v)) = c0 {
                        let out_v = if inst.ty == MirType::U32 {
                            (v as u32) as i64
                        } else {
                            (v as i32) as i64
                        };
                        inst = MirInst::const_int(inst.dst, inst.ty, out_v);
                    }
                }
                MirOp::SExt8 => {
                    if let Some(KnownVal::Int(v)) = c0 {
                        inst = MirInst::const_int(inst.dst, inst.ty, (v as i8) as i64);
                    }
                }
                MirOp::ZExt8 => {
                    if let Some(KnownVal::Int(v)) = c0 {
                        inst = MirInst::const_int(inst.dst, inst.ty, (v as u8) as i64);
                    }
                }
                MirOp::SExt16 => {
                    if let Some(KnownVal::Int(v)) = c0 {
                        inst = MirInst::const_int(inst.dst, inst.ty, (v as i16) as i64);
                    }
                }
                MirOp::ZExt16 => {
                    if let Some(KnownVal::Int(v)) = c0 {
                        inst = MirInst::const_int(inst.dst, inst.ty, (v as u16) as i64);
                    }
                }
                MirOp::F32ToF64 => {
                    if let Some(KnownVal::F32(f)) = c0 {
                        inst = MirInst::const_f64(inst.dst, f as f64);
                    }
                }
                MirOp::F64ToF32 => {
                    if let Some(KnownVal::F64(d)) = c0 {
                        inst = MirInst {
                            op: MirOp::ConstF32,
                            ty: MirType::F32,
                            aux: 0,
                            dst: inst.dst,
                            src0: (d as f32).to_bits(),
                            src1: 0,
                        };
                    }
                }
                MirOp::SIToF64 => {
                    if let Some(KnownVal::Int(v)) = c0 {
                        let d = if func.vreg_types[inst.src0 as usize].is_64bit() {
                            v as f64
                        } else {
                            (v as i32) as f64
                        };
                        inst = MirInst::const_f64(inst.dst, d);
                    }
                }
                MirOp::F64ToSI => {
                    if let Some(KnownVal::F64(d)) = c0 {
                        let v = if inst.ty.is_64bit() {
                            d as i64
                        } else {
                            (d as i32) as i64
                        };
                        inst = MirInst::const_int(inst.dst, inst.ty, v);
                    }
                }
                MirOp::BitIntrinsic => {
                    if let Some(KnownVal::Int(v)) = c0 {
                        let kind = BitIntrinsicKind::from_u16(inst.aux);
                        inst = MirInst::const_int(inst.dst, inst.ty, kind.eval_const(v));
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
                    } else if let (Some(KnownVal::F64(a)), Some(KnownVal::F64(b))) = (c0, c1) {
                        let folded = match inst.op {
                            MirOp::Add => Some(a + b),
                            MirOp::Sub => Some(a - b),
                            MirOp::Mul => Some(a * b),
                            MirOp::SDiv | MirOp::UDiv => Some(a / b),
                            _ => None,
                        };
                        if let Some(res) = folded {
                            inst = MirInst::const_f64(inst.dst, res);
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
                    let cond = MirCond::from_u16(inst.aux);
                    let lty = func.vreg_types[inst.src0 as usize];
                    if let (Some(KnownVal::Int(a)), Some(KnownVal::Int(b))) = (c0, c1) {
                        let res = eval_int_cmp(cond, lty.is_64bit(), a, b);
                        inst = MirInst::const_int(inst.dst, MirType::I32, i64::from(res));
                    } else if let (Some(KnownVal::F64(a)), Some(KnownVal::F64(b))) = (c0, c1) {
                        let res = match cond {
                            MirCond::Eq => a == b,
                            MirCond::Ne => a != b,
                            MirCond::SLt | MirCond::ULt => a < b,
                            MirCond::SLe | MirCond::ULe => a <= b,
                            MirCond::SGt | MirCond::UGt => a > b,
                            MirCond::SGe | MirCond::UGe => a >= b,
                        };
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
                    MirOp::ConstF64 => {
                        let kv = KnownVal::F64(inst.const_f64_val());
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
    let is32 = !ty.is_64bit();
    let wrap = |v: i64| -> i64 {
        if ty == MirType::U32 {
            (v as u32) as i64
        } else if is32 {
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
            if is32 {
                ((a as i32).wrapping_div(b as i32)) as i64
            } else {
                a.wrapping_div(b)
            }
        }
        MirOp::UDiv => {
            if b == 0 {
                return None;
            }
            if is32 {
                ((a as u32).wrapping_div(b as u32)) as i64
            } else {
                ((a as u64).wrapping_div(b as u64)) as i64
            }
        }
        MirOp::SRem => {
            if b == 0 {
                return None;
            }
            if is32 {
                ((a as i32).wrapping_rem(b as i32)) as i64
            } else {
                a.wrapping_rem(b)
            }
        }
        MirOp::URem => {
            if b == 0 {
                return None;
            }
            if is32 {
                ((a as u32).wrapping_rem(b as u32)) as i64
            } else {
                ((a as u64).wrapping_rem(b as u64)) as i64
            }
        }
        MirOp::And => a & b,
        MirOp::Or => a | b,
        MirOp::Xor => a ^ b,
        MirOp::Shl => {
            if is32 {
                a.wrapping_shl((b & 31) as u32)
            } else {
                a.wrapping_shl((b & 63) as u32)
            }
        }
        MirOp::AShr => {
            if is32 {
                ((a as i32).wrapping_shr((b & 31) as u32)) as i64
            } else {
                a.wrapping_shr((b & 63) as u32)
            }
        }
        MirOp::LShr => {
            if is32 {
                ((a as u32).wrapping_shr((b & 31) as u32)) as i64
            } else {
                ((a as u64).wrapping_shr((b & 63) as u32)) as i64
            }
        }
        _ => return None,
    };
    Some(wrap(res))
}

fn eval_int_cmp(cond: MirCond, is64: bool, a: i64, b: i64) -> bool {
    if is64 {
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
    } else {
        match cond {
            MirCond::Eq => (a as u32) == (b as u32),
            MirCond::Ne => (a as u32) != (b as u32),
            MirCond::SLt => (a as i32) < (b as i32),
            MirCond::SLe => (a as i32) <= (b as i32),
            MirCond::SGt => (a as i32) > (b as i32),
            MirCond::SGe => (a as i32) >= (b as i32),
            MirCond::ULt => (a as u32) < (b as u32),
            MirCond::ULe => (a as u32) <= (b as u32),
            MirCond::UGt => (a as u32) > (b as u32),
            MirCond::UGe => (a as u32) >= (b as u32),
        }
    }
}
