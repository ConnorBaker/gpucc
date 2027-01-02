//! Pure-Rust Direct Binary SPIR-V 1.6 Emitter for Vulkan 1.4 `PhysicalStorageBuffer64` Compute.
//!
//! Emits zero-descriptor `PushConstant` + `PhysicalStorageBuffer64` compute shaders directly as
//! `Vec<u32>` words without `glslc` or `shaderc` across algebraic monoids
//! (`3 stages` per monoid), and shares its `SpirvBuilder` infrastructure with
//! [`crate::spirv_fused_tile`]'s register-coarsened tile-summary frontend kernels:
//!   1. `MonoidKind::LexEndo16`      — 16-state C++20/CUDA Lexical DFA Endomorphism (`u64`, 8 B)
//!   2. `MonoidKind::AffineAlign`    — Closed-Form 3-Tuple Struct/Section Layout (`(u32, u32, u64)`, 16 B)
//!   3. `MonoidKind::BicyclicDyck`   — Delimiter & `#if..#endif` Nesting Monoid (`(u32, u32)`, 8 B)
//!   4. `MonoidKind::PolyHashEndo64` — Modular Polynomial Rolling Hash Endomorphism (`(u64, u64)`, 16 B)
//!   5. `MonoidKind::ProductBicyclic` — Three independent Dyck lanes (24 B)
//!   6. `MonoidKind::Euler` — Wrapping pairwise addition (`(i32, u32)`, 8 B)
//!   7. `MonoidKind::WordAdd` — Tile ranks and signed depth deltas (4 B)

use crate::monoid::{AffineAlign, BicyclicDyck, LexEndo16, PolyHashEndo64};
use rustc_hash::FxHashMap;
use std::sync::{Arc, Mutex, OnceLock};

pub const WORKGROUP_SIZE: u32 = 256;

/// Zero-descriptor `PushConstant` BDA argument table for general monoid scans (32 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct PushConstantsBda {
    pub in_ptr: u64,
    pub out_ptr: u64,
    pub n: u32,
    /// `0` = inclusive / `1` = exclusive for `ScanBlock`/`PropagateSpine`; `num_tiles G` for `ExtractSpine`.
    pub aux: u32,
    /// `groupCountX` stride used to linearize 2D workgroup grids: `flat_wgid = wgid.y * stride_x + wgid.x`.
    pub stride_x: u32,
    pub _pad: u32,
}

const _: () = assert!(std::mem::size_of::<PushConstantsBda>() == 32);

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum MonoidKind {
    LexEndo16 = 0,
    AffineAlign = 1,
    BicyclicDyck = 2,
    PolyHashEndo64 = 3,
    ProductBicyclic = 4,
    Euler = 5,
    WordAdd = 6,
}

impl MonoidKind {
    pub const ALL: [Self; 7] = [
        Self::LexEndo16,
        Self::AffineAlign,
        Self::BicyclicDyck,
        Self::PolyHashEndo64,
        Self::ProductBicyclic,
        Self::Euler,
        Self::WordAdd,
    ];
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum ScanKernelStage {
    /// Intra-workgroup 256-lane Hillis-Steele prefix scan (`aux = 0` inclusive, `aux = 1` exclusive).
    ScanBlock = 0,
    /// Multi-workgroup spine extractor: writes each tile's last valid inclusive sum to `out_ptr[tile_id]`.
    ExtractSpine = 1,
    /// Multi-workgroup spine downsweep: left-multiplies `in_ptr[flat_wgid]` onto each tile's prefix.
    PropagateSpine = 2,
}

impl ScanKernelStage {
    pub const ALL: [Self; 3] = [
        Self::ScanBlock,
        Self::ExtractSpine,
        Self::PropagateSpine,
    ];
}

// SPIR-V 1.6 Binary Constants (`spirv.h` & `GLSL.std.450.h` 1.4.363.0)
pub(crate) const SPV_MAGIC: u32 = 0x0723_0203;
pub(crate) const SPV_VERSION_1_6: u32 = 0x0001_0600;
pub(crate) const SPV_GENERATOR_GPUCC: u32 = 0x0000_0000;

const CAP_SHADER: u32 = 1;
const CAP_INT64: u32 = 11;
const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;

const ADDR_PHYSICAL_STORAGE_BUFFER_64: u32 = 5348;
const MEM_MODEL_GLSL450: u32 = 1;
const EXEC_MODEL_GLCOMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

const SC_INPUT: u32 = 1;
pub(crate) const SC_WORKGROUP: u32 = 4;
pub(crate) const SC_PRIVATE: u32 = 6;
const SC_PUSH_CONSTANT: u32 = 9;
pub(crate) const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_OFFSET: u32 = 35;

const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;

pub(crate) const SCOPE_DEVICE: u32 = 1;
pub(crate) const SCOPE_WORKGROUP: u32 = 2;
pub(crate) const SEM_RELAXED: u32 = 0;
const SEM_ACQ_REL_WORKGROUP: u32 = 0x0000_0008 | 0x0000_0100;
const MEM_ACCESS_ALIGNED: u32 = 0x0000_0002;
pub(crate) const GLSL_STD_450_UMIN: u32 = 38;
pub(crate) const GLSL_STD_450_UMAX: u32 = 41;

// Opcodes
const OP_NAME: u16 = 5;
const OP_EXTENSION: u16 = 10;
const OP_EXT_INST_IMPORT: u16 = 11;
pub(crate) const OP_EXT_INST: u16 = 12;
const OP_MEMORY_MODEL: u16 = 14;
const OP_ENTRY_POINT: u16 = 15;
const OP_EXECUTION_MODE: u16 = 16;
const OP_CAPABILITY: u16 = 17;
const OP_TYPE_VOID: u16 = 19;
const OP_TYPE_BOOL: u16 = 20;
const OP_TYPE_INT: u16 = 21;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_ARRAY: u16 = 28;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_TYPE_FUNCTION: u16 = 33;
const OP_CONSTANT_TRUE: u16 = 41;
const OP_CONSTANT_FALSE: u16 = 42;
const OP_CONSTANT: u16 = 43;
pub(crate) const OP_CONSTANT_COMPOSITE: u16 = 44;
const OP_FUNCTION: u16 = 54;
pub(crate) const OP_FUNCTION_END: u16 = 56;
pub(crate) const OP_VARIABLE: u16 = 59;
pub(crate) const OP_LOAD: u16 = 61;
pub(crate) const OP_STORE: u16 = 62;
pub(crate) const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
pub(crate) const OP_UCONVERT: u16 = 113;
pub(crate) const OP_CONVERT_U_TO_PTR: u16 = 120;
pub(crate) const OP_IADD: u16 = 128;
pub(crate) const OP_ISUB: u16 = 130;
pub(crate) const OP_IMUL: u16 = 132;
pub(crate) const OP_LOGICAL_OR: u16 = 166;
pub(crate) const OP_LOGICAL_AND: u16 = 167;
pub(crate) const OP_LOGICAL_NOT: u16 = 168;
pub(crate) const OP_SELECT: u16 = 169;
pub(crate) const OP_IEQUAL: u16 = 170;
pub(crate) const OP_INOT_EQUAL: u16 = 171;
pub(crate) const OP_UGREATER_THAN: u16 = 172;
pub(crate) const OP_UGREATER_THAN_EQUAL: u16 = 174;
pub(crate) const OP_ULESS_THAN: u16 = 176;
pub(crate) const OP_ULESS_THAN_EQUAL: u16 = 178;
pub(crate) const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
pub(crate) const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
pub(crate) const OP_BITWISE_OR: u16 = 197;
pub(crate) const OP_XOR: u16 = 198;
pub(crate) const OP_BITWISE_AND: u16 = 199;
pub(crate) const OP_NOT: u16 = 200;
const OP_CONTROL_BARRIER: u16 = 224;
pub(crate) const OP_ATOMIC_UMAX: u16 = 239;
pub(crate) const OP_PHI: u16 = 245;
pub(crate) const OP_LOOP_MERGE: u16 = 246;
pub(crate) const OP_SELECTION_MERGE: u16 = 247;
pub(crate) const OP_LABEL: u16 = 248;
pub(crate) const OP_BRANCH: u16 = 249;
pub(crate) const OP_BRANCH_CONDITIONAL: u16 = 250;
pub(crate) const OP_RETURN: u16 = 253;

pub(crate) fn push_inst(buf: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let wc = (1 + operands.len()) as u32;
    buf.push((wc << 16) | (opcode as u32));
    buf.extend_from_slice(operands);
}

fn encode_spv_str(s: &str) -> Vec<u32> {
    let bytes = s.as_bytes();
    let mut words = vec![0u32; (bytes.len() / 4) + 1];
    for (i, &b) in bytes.iter().enumerate() {
        words[i / 4] |= (b as u32) << ((i % 4) * 8);
    }
    words
}

/// Section-structured binary SPIR-V 1.6 module builder guaranteeing §2.4 layout ordering.
pub(crate) struct SpirvBuilder {
    pub(crate) next_id: u32,
    pub(crate) capabilities: Vec<u32>,
    pub(crate) extensions: Vec<u32>,
    pub(crate) ext_inst_imports: Vec<u32>,
    pub(crate) memory_model: Vec<u32>,
    pub(crate) entry_points: Vec<u32>,
    pub(crate) execution_modes: Vec<u32>,
    pub(crate) names: Vec<u32>,
    pub(crate) decorations: Vec<u32>,
    pub(crate) types_consts_globals: Vec<u32>,
    pub(crate) functions: Vec<u32>,

    pub(crate) glsl450_id: Option<u32>,
    pub(crate) ty_void: u32,
    pub(crate) ty_bool: u32,
    pub(crate) ty_u32: u32,
    pub(crate) ty_u64: u32,
    pub(crate) ty_uvec3: u32,
    pub(crate) ty_fn_void: u32,

    pub(crate) u32_consts: FxHashMap<u32, u32>,
    pub(crate) u64_consts: FxHashMap<u64, u32>,
    pub(crate) bool_consts: [Option<u32>; 2],
    /// Label of the basic block currently being emitted (tracked by [`Self::emit_op`]).
    pub(crate) cur_block: u32,
}

/// Generic multi-scalar SSA tuple representing a monoid value in registers (1..=6 scalar SSA IDs).
#[derive(Clone)]
pub(crate) struct SpvVal(pub(crate) Vec<u32>);

/// Unified memory & Structure-of-Arrays shared-memory layout for any `MonoidKind`.
pub(crate) struct MonoidLayout {
    pub(crate) kind: MonoidKind,
    pub(crate) field_tys: Vec<u32>,
    pub(crate) ty_elem_mem: u32,
    pub(crate) ty_ptr_psb_block: u32,
    pub(crate) ty_ptr_psb_elem: u32,
    pub(crate) align_bytes: u32,
    pub(crate) shared_vars: Vec<u32>,
    pub(crate) shared_elem_ptrs: Vec<u32>,
}

/// Shared Vulkan 1.4 zero-descriptor compute interface (`PushConstant` block + 2D workgroup builtins).
pub(crate) struct ComputeInterface {
    ty_ptr_push_u64: u32,
    ty_ptr_push_u32: u32,
    var_push: u32,
    var_wgid: u32,
    var_lid: u32,
    num_u64: u32,
    loaded_u32: u32,
}

/// Loaded `PushConstant` fields and linearized 2D workgroup / local invocation IDs at `main` entry.
pub(crate) struct ComputePrologue {
    pub(crate) fn_main: u32,
    pub(crate) interface_vars: Vec<u32>,
    pub(crate) pc_u64: Vec<u32>,
    pub(crate) pc_u32: Vec<u32>,
    pub(crate) flat_wgid: u32,
    pub(crate) lid: u32,
}

pub(crate) struct PsbU32Layout {
    pub(crate) ty_ptr_block: u32,
    pub(crate) ty_ptr_elem: u32,
}

impl SpirvBuilder {
    pub(crate) fn new() -> Self {
        let mut b = Self {
            next_id: 1,
            capabilities: Vec::new(),
            extensions: Vec::new(),
            ext_inst_imports: Vec::new(),
            memory_model: Vec::new(),
            entry_points: Vec::new(),
            execution_modes: Vec::new(),
            names: Vec::new(),
            decorations: Vec::new(),
            types_consts_globals: Vec::new(),
            functions: Vec::new(),
            glsl450_id: None,
            ty_void: 0,
            ty_bool: 0,
            ty_u32: 0,
            ty_u64: 0,
            ty_uvec3: 0,
            ty_fn_void: 0,
            u32_consts: FxHashMap::default(),
            u64_consts: FxHashMap::default(),
            bool_consts: [None, None],
            cur_block: 0,
        };

        for cap in [CAP_SHADER, CAP_INT64, CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES] {
            push_inst(&mut b.capabilities, OP_CAPABILITY, &[cap]);
        }
        push_inst(
            &mut b.extensions,
            OP_EXTENSION,
            &encode_spv_str("SPV_KHR_physical_storage_buffer"),
        );
        push_inst(
            &mut b.memory_model,
            OP_MEMORY_MODEL,
            &[ADDR_PHYSICAL_STORAGE_BUFFER_64, MEM_MODEL_GLSL450],
        );

        b.ty_void = b.alloc_id();
        push_inst(&mut b.types_consts_globals, OP_TYPE_VOID, &[b.ty_void]);
        b.ty_bool = b.alloc_id();
        push_inst(&mut b.types_consts_globals, OP_TYPE_BOOL, &[b.ty_bool]);
        b.ty_u32 = b.alloc_id();
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[b.ty_u32, 32, 0]);
        b.ty_u64 = b.alloc_id();
        push_inst(&mut b.types_consts_globals, OP_TYPE_INT, &[b.ty_u64, 64, 0]);
        b.ty_uvec3 = b.alloc_id();
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_VECTOR,
            &[b.ty_uvec3, b.ty_u32, 3],
        );
        b.ty_fn_void = b.alloc_id();
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_FUNCTION,
            &[b.ty_fn_void, b.ty_void],
        );
        b
    }

    /// Vulkan memory model, using QueueFamily scope (all wave dispatches share
    /// a queue). No optional device-scope capability or extension is needed.
    pub(crate) fn vulkan_atomics() -> Self {
        let mut b = Self::new();
        const CAP_INT64_ATOMICS: u32 = 12;
        const CAP_VULKAN_MEMORY_MODEL: u32 = 5345;
        const MEM_MODEL_VULKAN: u32 = 3;
        for cap in [CAP_INT64_ATOMICS, CAP_VULKAN_MEMORY_MODEL] {
            push_inst(&mut b.capabilities, OP_CAPABILITY, &[cap]);
        }
        b.memory_model.clear();
        push_inst(
            &mut b.memory_model,
            OP_MEMORY_MODEL,
            &[ADDR_PHYSICAL_STORAGE_BUFFER_64, MEM_MODEL_VULKAN],
        );
        b
    }

    #[inline]
    pub(crate) fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub(crate) fn glsl450(&mut self) -> u32 {
        if let Some(id) = self.glsl450_id {
            return id;
        }
        let id = self.alloc_id();
        let mut ops = vec![id];
        ops.extend(encode_spv_str("GLSL.std.450"));
        push_inst(&mut self.ext_inst_imports, OP_EXT_INST_IMPORT, &ops);
        self.glsl450_id = Some(id);
        id
    }

    pub(crate) fn name(&mut self, id: u32, label: &str) {
        let mut ops = vec![id];
        ops.extend(encode_spv_str(label));
        push_inst(&mut self.names, OP_NAME, &ops);
    }

    pub(crate) fn decorate(&mut self, target: u32, dec: u32, literals: &[u32]) {
        let mut ops = Vec::with_capacity(2 + literals.len());
        ops.extend_from_slice(&[target, dec]);
        ops.extend_from_slice(literals);
        push_inst(&mut self.decorations, OP_DECORATE, &ops);
    }

    pub(crate) fn member_decorate(
        &mut self,
        struct_ty: u32,
        member: u32,
        dec: u32,
        literals: &[u32],
    ) {
        let mut ops = Vec::with_capacity(3 + literals.len());
        ops.extend_from_slice(&[struct_ty, member, dec]);
        ops.extend_from_slice(literals);
        push_inst(&mut self.decorations, OP_MEMBER_DECORATE, &ops);
    }

    pub(crate) fn const_bool(&mut self, val: bool) -> u32 {
        let slot = usize::from(val);
        if let Some(id) = self.bool_consts[slot] {
            return id;
        }
        let id = self.alloc_id();
        let op = if val {
            OP_CONSTANT_TRUE
        } else {
            OP_CONSTANT_FALSE
        };
        push_inst(&mut self.types_consts_globals, op, &[self.ty_bool, id]);
        self.bool_consts[slot] = Some(id);
        id
    }

    pub(crate) fn const_u32(&mut self, val: u32) -> u32 {
        if let Some(&id) = self.u32_consts.get(&val) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_CONSTANT,
            &[self.ty_u32, id, val],
        );
        self.u32_consts.insert(val, id);
        id
    }

    pub(crate) fn const_u64(&mut self, val: u64) -> u32 {
        if let Some(&id) = self.u64_consts.get(&val) {
            return id;
        }
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_CONSTANT,
            &[self.ty_u64, id, val as u32, (val >> 32) as u32],
        );
        self.u64_consts.insert(val, id);
        id
    }

    pub(crate) fn type_pointer(&mut self, storage_class: u32, pointee: u32) -> u32 {
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_POINTER,
            &[id, storage_class, pointee],
        );
        id
    }

    pub(crate) fn type_struct(&mut self, members: &[u32]) -> u32 {
        let id = self.alloc_id();
        let mut ops = Vec::with_capacity(1 + members.len());
        ops.push(id);
        ops.extend_from_slice(members);
        push_inst(&mut self.types_consts_globals, OP_TYPE_STRUCT, &ops);
        id
    }

    pub(crate) fn type_array(&mut self, elem_ty: u32, len_const_id: u32) -> u32 {
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_ARRAY,
            &[id, elem_ty, len_const_id],
        );
        id
    }

    pub(crate) fn type_runtime_array(&mut self, elem_ty: u32) -> u32 {
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_RUNTIME_ARRAY,
            &[id, elem_ty],
        );
        id
    }

    pub(crate) fn global_var(&mut self, ptr_ty: u32, storage_class: u32) -> u32 {
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_VARIABLE,
            &[ptr_ty, id, storage_class],
        );
        id
    }

    pub(crate) fn emit_op(&mut self, opcode: u16, operands: &[u32]) {
        if opcode == OP_LABEL {
            self.cur_block = operands[0];
        }
        push_inst(&mut self.functions, opcode, operands);
    }

    pub(crate) fn emit_res(&mut self, opcode: u16, res_ty: u32, operands: &[u32]) -> u32 {
        let id = self.alloc_id();
        let mut all = Vec::with_capacity(2 + operands.len());
        all.extend_from_slice(&[res_ty, id]);
        all.extend_from_slice(operands);
        push_inst(&mut self.functions, opcode, &all);
        id
    }

    // Concise typed instruction helpers shared across general monoid & fused-tile emitters.
    #[inline]
    pub(crate) fn k(&mut self, v: u32) -> u32 {
        self.const_u32(v)
    }
    #[inline]
    pub(crate) fn k64(&mut self, v: u64) -> u32 {
        self.const_u64(v)
    }
    #[inline]
    pub(crate) fn u(&mut self, op: u16, a: u32, b: u32) -> u32 {
        self.emit_res(op, self.ty_u32, &[a, b])
    }
    #[inline]
    pub(crate) fn q(&mut self, op: u16, a: u32, b: u32) -> u32 {
        self.emit_res(op, self.ty_u64, &[a, b])
    }
    #[inline]
    pub(crate) fn t(&mut self, op: u16, a: u32, b: u32) -> u32 {
        self.emit_res(op, self.ty_bool, &[a, b])
    }
    #[inline]
    pub(crate) fn and(&mut self, a: u32, b: u32) -> u32 {
        self.t(OP_LOGICAL_AND, a, b)
    }
    #[inline]
    pub(crate) fn or(&mut self, a: u32, b: u32) -> u32 {
        self.t(OP_LOGICAL_OR, a, b)
    }
    #[inline]
    pub(crate) fn not(&mut self, a: u32) -> u32 {
        self.emit_res(OP_LOGICAL_NOT, self.ty_bool, &[a])
    }
    #[inline]
    pub(crate) fn sel(&mut self, c: u32, a: u32, b: u32) -> u32 {
        self.emit_res(OP_SELECT, self.ty_u32, &[c, a, b])
    }
    #[inline]
    pub(crate) fn sel64(&mut self, c: u32, a: u32, b: u32) -> u32 {
        self.emit_res(OP_SELECT, self.ty_u64, &[c, a, b])
    }
    #[inline]
    pub(crate) fn selb(&mut self, c: u32, a: u32, b: u32) -> u32 {
        self.emit_res(OP_SELECT, self.ty_bool, &[c, a, b])
    }
    #[inline]
    pub(crate) fn umin(&mut self, a: u32, b: u32) -> u32 {
        let glsl = self.glsl450();
        self.emit_res(OP_EXT_INST, self.ty_u32, &[glsl, GLSL_STD_450_UMIN, a, b])
    }
    #[inline]
    pub(crate) fn umax(&mut self, a: u32, b: u32) -> u32 {
        let glsl = self.glsl450();
        self.emit_res(OP_EXT_INST, self.ty_u32, &[glsl, GLSL_STD_450_UMAX, a, b])
    }
    #[inline]
    pub(crate) fn to64(&mut self, a: u32) -> u32 {
        self.emit_res(OP_UCONVERT, self.ty_u64, &[a])
    }
    #[inline]
    pub(crate) fn to32(&mut self, a: u32) -> u32 {
        self.emit_res(OP_UCONVERT, self.ty_u32, &[a])
    }
    pub(crate) fn atomic_umax(&mut self, ptr: u32, val: u32) {
        let scope = self.k(SCOPE_DEVICE);
        let sem = self.k(SEM_RELAXED);
        let _ = self.emit_res(OP_ATOMIC_UMAX, self.ty_u32, &[ptr, scope, sem, val]);
    }
    pub(crate) fn atomic_umax_wg(&mut self, ptr: u32, val: u32) {
        let scope = self.k(SCOPE_WORKGROUP);
        let sem = self.k(SEM_RELAXED);
        let _ = self.emit_res(OP_ATOMIC_UMAX, self.ty_u32, &[ptr, scope, sem, val]);
    }

    pub(crate) fn emit_barrier_workgroup(&mut self) {
        let scope_wg = self.const_u32(SCOPE_WORKGROUP);
        let sem = self.const_u32(SEM_ACQ_REL_WORKGROUP);
        self.emit_op(OP_CONTROL_BARRIER, &[scope_wg, scope_wg, sem]);
    }

    /// Declare a `PushConstant` block of `num_u64` 64-bit addresses followed by `num_u32` 32-bit
    /// words (the last two being `stride_x` and `_pad`), plus `gl_WorkGroupID` and
    /// `gl_LocalInvocationID` input builtins.
    pub(crate) fn declare_compute_interface(
        &mut self,
        pc_struct_name: &str,
        pc_var_name: &str,
        num_u64: u32,
        num_u32: u32,
    ) -> ComputeInterface {
        debug_assert!(num_u32 >= 2, "expected [..., stride_x, _pad] u32 tail");
        let mut members = vec![self.ty_u64; num_u64 as usize];
        members.resize((num_u64 + num_u32) as usize, self.ty_u32);
        let ty_push = self.type_struct(&members);
        self.name(ty_push, pc_struct_name);
        self.decorate(ty_push, DEC_BLOCK, &[]);
        for idx in 0..num_u64 {
            self.member_decorate(ty_push, idx, DEC_OFFSET, &[idx * 8]);
        }
        let u32_base_off = num_u64 * 8;
        for idx in 0..num_u32 {
            self.member_decorate(ty_push, num_u64 + idx, DEC_OFFSET, &[u32_base_off + idx * 4]);
        }

        let ty_ptr_push = self.type_pointer(SC_PUSH_CONSTANT, ty_push);
        let ty_ptr_push_u64 = self.type_pointer(SC_PUSH_CONSTANT, self.ty_u64);
        let ty_ptr_push_u32 = self.type_pointer(SC_PUSH_CONSTANT, self.ty_u32);
        let var_push = self.global_var(ty_ptr_push, SC_PUSH_CONSTANT);
        self.name(var_push, pc_var_name);

        let ty_ptr_input_uvec3 = self.type_pointer(SC_INPUT, self.ty_uvec3);
        let var_wgid = self.global_var(ty_ptr_input_uvec3, SC_INPUT);
        self.name(var_wgid, "gl_WorkGroupID");
        self.decorate(var_wgid, DEC_BUILTIN, &[BUILTIN_WORKGROUP_ID]);

        let var_lid = self.global_var(ty_ptr_input_uvec3, SC_INPUT);
        self.name(var_lid, "gl_LocalInvocationID");
        self.decorate(var_lid, DEC_BUILTIN, &[BUILTIN_LOCAL_INVOCATION_ID]);

        ComputeInterface {
            ty_ptr_push_u64,
            ty_ptr_push_u32,
            var_push,
            var_wgid,
            var_lid,
            num_u64,
            loaded_u32: num_u32 - 1,
        }
    }

    /// Emit `fn main()`, load all non-padding `PushConstant` fields, and linearize `flat_wgid` + `lid`.
    pub(crate) fn begin_compute_main(&mut self, iface: &ComputeInterface) -> ComputePrologue {
        let fn_main = self.alloc_id();
        self.name(fn_main, "main");
        self.emit_op(OP_FUNCTION, &[self.ty_void, fn_main, 0, self.ty_fn_void]);
        let lbl_entry = self.alloc_id();
        self.emit_op(OP_LABEL, &[lbl_entry]);

        let mut pc_u64 = Vec::with_capacity(iface.num_u64 as usize);
        for field in 0..iface.num_u64 {
            let c_field = self.const_u32(field);
            let ptr = self.emit_res(
                OP_ACCESS_CHAIN,
                iface.ty_ptr_push_u64,
                &[iface.var_push, c_field],
            );
            pc_u64.push(self.emit_res(OP_LOAD, self.ty_u64, &[ptr]));
        }

        let mut pc_u32 = Vec::with_capacity(iface.loaded_u32 as usize);
        for idx in 0..iface.loaded_u32 {
            let c_field = self.const_u32(iface.num_u64 + idx);
            let ptr = self.emit_res(
                OP_ACCESS_CHAIN,
                iface.ty_ptr_push_u32,
                &[iface.var_push, c_field],
            );
            pc_u32.push(self.emit_res(OP_LOAD, self.ty_u32, &[ptr]));
        }
        let stride_x = *pc_u32.last().expect("stride_x push constant");

        let wgid_vec = self.emit_res(OP_LOAD, self.ty_uvec3, &[iface.var_wgid]);
        let wgid_x = self.emit_res(OP_COMPOSITE_EXTRACT, self.ty_u32, &[wgid_vec, 0]);
        let wgid_y = self.emit_res(OP_COMPOSITE_EXTRACT, self.ty_u32, &[wgid_vec, 1]);
        let row_base_wg = self.u(OP_IMUL, wgid_y, stride_x);
        let flat_wgid = self.u(OP_IADD, row_base_wg, wgid_x);

        let lid_vec = self.emit_res(OP_LOAD, self.ty_uvec3, &[iface.var_lid]);
        let lid = self.emit_res(OP_COMPOSITE_EXTRACT, self.ty_u32, &[lid_vec, 0]);

        ComputePrologue {
            fn_main,
            interface_vars: vec![iface.var_push, iface.var_wgid, iface.var_lid],
            pc_u64,
            pc_u32,
            flat_wgid,
            lid,
        }
    }

    pub(crate) fn setup_monoid_layout(&mut self, kind: MonoidKind, need_shared: bool) -> MonoidLayout {
        let (field_tys, offsets, stride, align_bytes, struct_name): (
            Vec<u32>,
            &[u32],
            u32,
            u32,
            &str,
        ) = match kind {
            MonoidKind::LexEndo16 => (vec![self.ty_u64], &[0], 8, 8, "LexEndo16Mem"),
            MonoidKind::AffineAlign => (
                vec![self.ty_u32, self.ty_u32, self.ty_u64],
                &[0, 4, 8],
                16,
                16,
                "AffineAlignMem",
            ),
            MonoidKind::BicyclicDyck => (
                vec![self.ty_u32, self.ty_u32],
                &[0, 4],
                8,
                8,
                "BicyclicDyckMem",
            ),
            MonoidKind::WordAdd => (vec![self.ty_u32], &[0], 4, 4, "WordAdd"),
            MonoidKind::Euler => (vec![self.ty_u32; 2], &[0, 4], 8, 8, "EulerMem"),
            MonoidKind::ProductBicyclic => (
                vec![self.ty_u32; 6],
                &[0, 4, 8, 12, 16, 20],
                24,
                8,
                "ProductMem",
            ),
            MonoidKind::PolyHashEndo64 => (
                vec![self.ty_u64, self.ty_u64],
                &[0, 8],
                16,
                16,
                "PolyHashEndo64Mem",
            ),
        };

        let ty_elem_mem = if field_tys.len() == 1 {
            field_tys[0]
        } else {
            let s_ty = self.type_struct(&field_tys);
            self.name(s_ty, struct_name);
            for (m_idx, &off) in offsets.iter().enumerate() {
                self.member_decorate(s_ty, m_idx as u32, DEC_OFFSET, &[off]);
            }
            s_ty
        };

        let rt_arr = self.type_runtime_array(ty_elem_mem);
        self.decorate(rt_arr, DEC_ARRAY_STRIDE, &[stride]);

        let buf_block = self.type_struct(&[rt_arr]);
        self.name(buf_block, "PsbBufferBlock");
        self.decorate(buf_block, DEC_BLOCK, &[]);
        self.member_decorate(buf_block, 0, DEC_OFFSET, &[0]);

        let ty_ptr_psb_block = self.type_pointer(SC_PHYSICAL_STORAGE_BUFFER, buf_block);
        let ty_ptr_psb_elem = self.type_pointer(SC_PHYSICAL_STORAGE_BUFFER, ty_elem_mem);

        let mut shared_vars = Vec::new();
        let mut shared_elem_ptrs = Vec::new();
        if need_shared {
            let c_wg = self.const_u32(WORKGROUP_SIZE);
            for &fty in &field_tys {
                let arr_ty = self.type_array(fty, c_wg);
                let ptr_arr = self.type_pointer(SC_WORKGROUP, arr_ty);
                let ptr_elem = self.type_pointer(SC_WORKGROUP, fty);
                shared_vars.push(self.global_var(ptr_arr, SC_WORKGROUP));
                shared_elem_ptrs.push(ptr_elem);
            }
        }

        MonoidLayout {
            kind,
            field_tys,
            ty_elem_mem,
            ty_ptr_psb_block,
            ty_ptr_psb_elem,
            align_bytes,
            shared_vars,
            shared_elem_ptrs,
        }
    }

    pub(crate) fn identity_val(&mut self, kind: MonoidKind) -> SpvVal {
        SpvVal(match kind {
            MonoidKind::WordAdd => vec![self.k(0)],
            MonoidKind::Euler => vec![self.k(0); 2],
            MonoidKind::ProductBicyclic => vec![self.k(0); 6],
            MonoidKind::LexEndo16 => vec![self.const_u64(LexEndo16::IDENTITY.0)],
            MonoidKind::AffineAlign => {
                let id = AffineAlign::IDENTITY;
                vec![
                    self.const_u32(id.pre_pad()),
                    self.const_u32(id.align()),
                    self.const_u64(id.post_size()),
                ]
            }
            MonoidKind::BicyclicDyck => {
                let id = BicyclicDyck::IDENTITY;
                vec![self.const_u32(id.closes), self.const_u32(id.opens)]
            }
            MonoidKind::PolyHashEndo64 => {
                let id = PolyHashEndo64::IDENTITY;
                vec![self.const_u64(id.mul), self.const_u64(id.hash)]
            }
        })
    }

    pub(crate) fn emit_psb_load(&mut self, ml: &MonoidLayout, base_u64: u32, idx_u32: u32) -> SpvVal {
        let zero = self.const_u32(0);
        let blk_ptr = self.emit_res(OP_CONVERT_U_TO_PTR, ml.ty_ptr_psb_block, &[base_u64]);
        let elem_ptr = self.emit_res(
            OP_ACCESS_CHAIN,
            ml.ty_ptr_psb_elem,
            &[blk_ptr, zero, idx_u32],
        );
        let raw = self.emit_res(
            OP_LOAD,
            ml.ty_elem_mem,
            &[elem_ptr, MEM_ACCESS_ALIGNED, ml.align_bytes],
        );
        if ml.field_tys.len() == 1 {
            SpvVal(vec![raw])
        } else {
            let fields = ml
                .field_tys
                .iter()
                .enumerate()
                .map(|(i, &fty)| self.emit_res(OP_COMPOSITE_EXTRACT, fty, &[raw, i as u32]))
                .collect();
            SpvVal(fields)
        }
    }

    pub(crate) fn emit_psb_store(
        &mut self,
        ml: &MonoidLayout,
        base_u64: u32,
        idx_u32: u32,
        val: &SpvVal,
    ) {
        let zero = self.const_u32(0);
        let blk_ptr = self.emit_res(OP_CONVERT_U_TO_PTR, ml.ty_ptr_psb_block, &[base_u64]);
        let elem_ptr = self.emit_res(
            OP_ACCESS_CHAIN,
            ml.ty_ptr_psb_elem,
            &[blk_ptr, zero, idx_u32],
        );
        let obj = if val.0.len() == 1 {
            val.0[0]
        } else {
            self.emit_res(OP_COMPOSITE_CONSTRUCT, ml.ty_elem_mem, &val.0)
        };
        self.emit_op(
            OP_STORE,
            &[elem_ptr, obj, MEM_ACCESS_ALIGNED, ml.align_bytes],
        );
    }

    pub(crate) fn emit_shared_store(&mut self, ml: &MonoidLayout, idx_u32: u32, val: &SpvVal) {
        for ((&var, &ptr_ty), &v) in ml
            .shared_vars
            .iter()
            .zip(&ml.shared_elem_ptrs)
            .zip(&val.0)
        {
            let ptr = self.emit_res(OP_ACCESS_CHAIN, ptr_ty, &[var, idx_u32]);
            self.emit_op(OP_STORE, &[ptr, v]);
        }
    }

    pub(crate) fn emit_shared_load(&mut self, ml: &MonoidLayout, idx_u32: u32) -> SpvVal {
        let fields = ml
            .shared_vars
            .iter()
            .zip(&ml.shared_elem_ptrs)
            .zip(&ml.field_tys)
            .map(|((&var, &ptr_ty), &fty)| {
                let ptr = self.emit_res(OP_ACCESS_CHAIN, ptr_ty, &[var, idx_u32]);
                self.emit_res(OP_LOAD, fty, &[ptr])
            })
            .collect();
        SpvVal(fields)
    }

    pub(crate) fn emit_select_val(
        &mut self,
        ml: &MonoidLayout,
        cond: u32,
        t: &SpvVal,
        f: &SpvVal,
    ) -> SpvVal {
        let fields = ml
            .field_tys
            .iter()
            .zip(t.0.iter().zip(&f.0))
            .map(|(&fty, (&tv, &fv))| self.emit_res(OP_SELECT, fty, &[cond, tv, fv]))
            .collect();
        SpvVal(fields)
    }

    pub(crate) fn emit_phi_val(
        &mut self,
        ml: &MonoidLayout,
        va: &SpvVal,
        blk_a: u32,
        vb: &SpvVal,
        blk_b: u32,
    ) -> SpvVal {
        let fields = ml
            .field_tys
            .iter()
            .zip(va.0.iter().zip(&vb.0))
            .map(|(&fty, (&a, &b))| self.emit_res(OP_PHI, fty, &[a, blk_a, b, blk_b]))
            .collect();
        SpvVal(fields)
    }

    /// Diagram-order composition `(lhs ⊗ rhs)` specialized per algebraic monoid.
    pub(crate) fn emit_combine_val(
        &mut self,
        kind: MonoidKind,
        lhs: &SpvVal,
        rhs: &SpvVal,
    ) -> SpvVal {
        match kind {
            MonoidKind::WordAdd | MonoidKind::Euler => SpvVal(
                lhs.0
                    .iter()
                    .zip(&rhs.0)
                    .map(|(&a, &b)| self.u(OP_IADD, a, b))
                    .collect(),
            ),
            MonoidKind::ProductBicyclic => {
                let mut out = Vec::with_capacity(6);
                for (a, b) in lhs.0.chunks_exact(2).zip(rhs.0.chunks_exact(2)) {
                    out.extend(
                        self.emit_combine_val(
                            MonoidKind::BicyclicDyck,
                            &SpvVal(a.to_vec()),
                            &SpvVal(b.to_vec()),
                        )
                        .0,
                    );
                }
                SpvVal(out)
            }
            MonoidKind::LexEndo16 => {
                let (l, r) = (lhs.0[0], rhs.0[0]);
                let mask_f = self.k64(0xF);
                let c_two = self.k64(2);
                let mut acc = self.k64(0);
                for q in 0..16u64 {
                    let mid = if q == 0 {
                        self.q(OP_BITWISE_AND, l, mask_f)
                    } else {
                        let qs = self.k64(q * 4);
                        let sh = self.q(OP_SHIFT_RIGHT_LOGICAL, l, qs);
                        self.q(OP_BITWISE_AND, sh, mask_f)
                    };
                    let mid4 = self.q(OP_SHIFT_LEFT_LOGICAL, mid, c_two);
                    let r_sh = self.q(OP_SHIFT_RIGHT_LOGICAL, r, mid4);
                    let dst = self.q(OP_BITWISE_AND, r_sh, mask_f);
                    let placed = if q == 0 {
                        dst
                    } else {
                        let qs = self.k64(q * 4);
                        self.q(OP_SHIFT_LEFT_LOGICAL, dst, qs)
                    };
                    acc = if q == 0 {
                        placed
                    } else {
                        self.q(OP_BITWISE_OR, acc, placed)
                    };
                }
                SpvVal(vec![acc])
            }

            MonoidKind::AffineAlign => {
                let (p1, a1, s1) = (lhs.0[0], lhs.0[1], lhs.0[2]);
                let (p2, a2, s2) = (rhs.0[0], rhs.0[1], rhs.0[2]);
                let ty_u64 = self.ty_u64;
                let one_64 = self.k64(1);

                let p1_64 = self.to64(p1);
                let a1_64 = self.to64(a1);
                let p2_64 = self.to64(p2);
                let a2_64 = self.to64(a2);
                let m = self.q(OP_IADD, s1, p2_64);

                let a2_m1 = self.q(OP_ISUB, a2_64, one_64);
                let not_a2_m1 = self.emit_res(OP_NOT, ty_u64, &[a2_m1]);
                let a1_m1 = self.q(OP_ISUB, a1_64, one_64);
                let not_a1_m1 = self.emit_res(OP_NOT, ty_u64, &[a1_m1]);

                let m_plus_a2 = self.q(OP_IADD, m, a2_m1);
                let align_m_a2 = self.q(OP_BITWISE_AND, m_plus_a2, not_a2_m1);
                let s_case1 = self.q(OP_IADD, align_m_a2, s2);

                let m_plus_a1 = self.q(OP_IADD, m, a1_m1);
                let align_m_a1 = self.q(OP_BITWISE_AND, m_plus_a1, not_a1_m1);
                let big_p = self.q(OP_IADD, p1_64, align_m_a1);
                let p_case2_64 = self.q(OP_BITWISE_AND, big_p, a2_m1);
                let p_case2 = self.to32(p_case2_64);
                let q_case2 = self.q(OP_BITWISE_AND, big_p, not_a2_m1);
                let s_case2 = self.q(OP_IADD, q_case2, s2);

                let a1_ge_a2 = self.t(OP_UGREATER_THAN_EQUAL, a1, a2);
                let p_out = self.sel(a1_ge_a2, p1, p_case2);
                let a_out = self.sel(a1_ge_a2, a1, a2);
                let s_out = self.sel64(a1_ge_a2, s_case1, s_case2);
                SpvVal(vec![p_out, a_out, s_out])
            }

            MonoidKind::BicyclicDyck => {
                // `(a, b) * (c, d) = (a + c - min(b, c), d + b - min(b, c))` via GLSL.std.450 UMin
                let (a, b_open) = (lhs.0[0], lhs.0[1]);
                let (c_close, d) = (rhs.0[0], rhs.0[1]);
                let matched = self.umin(b_open, c_close);
                let a_plus_c = self.u(OP_IADD, a, c_close);
                let closes = self.u(OP_ISUB, a_plus_c, matched);
                let d_plus_b = self.u(OP_IADD, d, b_open);
                let opens = self.u(OP_ISUB, d_plus_b, matched);
                SpvVal(vec![closes, opens])
            }

            MonoidKind::PolyHashEndo64 => {
                // `(m1, h1) * (m2, h2) = (m1 * m2 mod 2^64, (h1 * m2 + h2) mod 2^64)`
                let (m1, h1) = (lhs.0[0], lhs.0[1]);
                let (m2, h2) = (rhs.0[0], rhs.0[1]);
                let mul_out = self.q(OP_IMUL, m1, m2);
                let h1_mul_m2 = self.q(OP_IMUL, h1, m2);
                let hash_out = self.q(OP_IADD, h1_mul_m2, h2);
                SpvVal(vec![mul_out, hash_out])
            }
        }
    }

    /// Emit overflow-free 2D workgroup bounds check `(in_bounds, gid_or_tile_id)`.
    pub(crate) fn emit_2d_bounds_check(
        &mut self,
        flat_wgid: u32,
        lid: u32,
        limit: u32,
    ) -> (u32, u32) {
        let c1 = self.k(1);
        let c8 = self.k(8);
        let lim_m1 = self.u(OP_ISUB, limit, c1);
        let max_wgid = self.u(OP_SHIFT_RIGHT_LOGICAL, lim_m1, c8);
        let wg_valid = self.t(OP_ULESS_THAN_EQUAL, flat_wgid, max_wgid);
        let tile_base = self.u(OP_SHIFT_LEFT_LOGICAL, flat_wgid, c8);
        let gid = self.u(OP_IADD, tile_base, lid);
        let gid_lt = self.t(OP_ULESS_THAN, gid, limit);
        let in_bounds = self.and(wg_valid, gid_lt);
        (in_bounds, gid)
    }

    pub(crate) fn setup_psb_u32_layout(&mut self) -> PsbU32Layout {
        let rt_arr = self.type_runtime_array(self.ty_u32);
        self.decorate(rt_arr, DEC_ARRAY_STRIDE, &[4]);
        let blk = self.type_struct(&[rt_arr]);
        self.name(blk, "PsbU32Block");
        self.decorate(blk, DEC_BLOCK, &[]);
        self.member_decorate(blk, 0, DEC_OFFSET, &[0]);
        let ty_ptr_block = self.type_pointer(SC_PHYSICAL_STORAGE_BUFFER, blk);
        let ty_ptr_elem = self.type_pointer(SC_PHYSICAL_STORAGE_BUFFER, self.ty_u32);
        PsbU32Layout {
            ty_ptr_block,
            ty_ptr_elem,
        }
    }

    pub(crate) fn emit_u32_psb_ptr(
        &mut self,
        layout: &PsbU32Layout,
        base_u64: u32,
        idx_u32: u32,
    ) -> u32 {
        let zero = self.const_u32(0);
        let blk_ptr = self.emit_res(OP_CONVERT_U_TO_PTR, layout.ty_ptr_block, &[base_u64]);
        self.emit_res(
            OP_ACCESS_CHAIN,
            layout.ty_ptr_elem,
            &[blk_ptr, zero, idx_u32],
        )
    }

    pub(crate) fn emit_u32_psb_load(
        &mut self,
        layout: &PsbU32Layout,
        base_u64: u32,
        idx_u32: u32,
    ) -> u32 {
        let ptr = self.emit_u32_psb_ptr(layout, base_u64, idx_u32);
        self.emit_res(OP_LOAD, self.ty_u32, &[ptr, MEM_ACCESS_ALIGNED, 4])
    }

    pub(crate) fn emit_u32_psb_store(
        &mut self,
        layout: &PsbU32Layout,
        base_u64: u32,
        idx_u32: u32,
        val_u32: u32,
    ) {
        let ptr = self.emit_u32_psb_ptr(layout, base_u64, idx_u32);
        self.emit_op(OP_STORE, &[ptr, val_u32, MEM_ACCESS_ALIGNED, 4]);
    }

    /// Load a single byte `0..=255` as `u32` from an aligned `PhysicalStorageBuffer64` byte slab
    /// using 32-bit little-endian word loads (requiring zero `Int8` / `StorageBuffer8BitAccess`).
    pub(crate) fn emit_raw_byte_load(
        &mut self,
        layout: &PsbU32Layout,
        raw_ptr_u64: u32,
        byte_idx_u32: u32,
    ) -> u32 {
        let c2 = self.k(2);
        let c3 = self.k(3);
        let c_ff = self.k(0xFF);
        let word_idx = self.u(OP_SHIFT_RIGHT_LOGICAL, byte_idx_u32, c2);
        let word = self.emit_u32_psb_load(layout, raw_ptr_u64, word_idx);
        let lane = self.u(OP_BITWISE_AND, byte_idx_u32, c3);
        let shift = self.u(OP_SHIFT_LEFT_LOGICAL, lane, c3);
        let shifted = self.u(OP_SHIFT_RIGHT_LOGICAL, word, shift);
        self.u(OP_BITWISE_AND, shifted, c_ff)
    }

    /// Binary search `meta[0..=tu_count]` for `tu_idx` with `meta[tu_idx] <= idx < meta[tu_idx + 1]`.
    /// Leaves the builder positioned in the loop exit block and returns
    /// `(lbl_exit, tu_idx, tu_start, tu_end, is_boundary)`.
    pub(crate) fn emit_bsearch_tu(
        &mut self,
        u32_layout: &PsbU32Layout,
        lbl_pre: u32,
        meta_ptr: u32,
        tu_count: u32,
        idx: u32,
    ) -> (u32, u32, u32, u32, u32) {
        let c0 = self.k(0);
        let c1 = self.k(1);
        let (lbl_hdr, lbl_body, lbl_cont, lbl_exit) = (
            self.alloc_id(),
            self.alloc_id(),
            self.alloc_id(),
            self.alloc_id(),
        );
        self.emit_op(OP_BRANCH, &[lbl_hdr]);

        self.emit_op(OP_LABEL, &[lbl_hdr]);
        let (lo_phi_id, hi_phi_id, lo_next_id, hi_next_id) = (
            self.alloc_id(),
            self.alloc_id(),
            self.alloc_id(),
            self.alloc_id(),
        );
        push_inst(
            &mut self.functions,
            OP_PHI,
            &[self.ty_u32, lo_phi_id, c0, lbl_pre, lo_next_id, lbl_cont],
        );
        push_inst(
            &mut self.functions,
            OP_PHI,
            &[
                self.ty_u32,
                hi_phi_id,
                tu_count,
                lbl_pre,
                hi_next_id,
                lbl_cont,
            ],
        );
        let lo_p1 = self.u(OP_IADD, lo_phi_id, c1);
        let keep = self.t(OP_ULESS_THAN, lo_p1, hi_phi_id);
        self.emit_op(OP_LOOP_MERGE, &[lbl_exit, lbl_cont, 0]);
        self.emit_op(OP_BRANCH_CONDITIONAL, &[keep, lbl_body, lbl_exit]);

        self.emit_op(OP_LABEL, &[lbl_body]);
        let diff = self.u(OP_ISUB, hi_phi_id, lo_phi_id);
        let half = self.u(OP_SHIFT_RIGHT_LOGICAL, diff, c1);
        let mid = self.u(OP_IADD, lo_phi_id, half);
        let mid_start = self.emit_u32_psb_load(u32_layout, meta_ptr, mid);
        let idx_lt = self.t(OP_ULESS_THAN, idx, mid_start);
        push_inst(
            &mut self.functions,
            OP_SELECT,
            &[self.ty_u32, lo_next_id, idx_lt, lo_phi_id, mid],
        );
        push_inst(
            &mut self.functions,
            OP_SELECT,
            &[self.ty_u32, hi_next_id, idx_lt, mid, hi_phi_id],
        );
        self.emit_op(OP_BRANCH, &[lbl_cont]);

        self.emit_op(OP_LABEL, &[lbl_cont]);
        self.emit_op(OP_BRANCH, &[lbl_hdr]);

        self.emit_op(OP_LABEL, &[lbl_exit]);
        let tu_idx = lo_phi_id;
        let tu_start = self.emit_u32_psb_load(u32_layout, meta_ptr, tu_idx);
        let tu_idx_p1 = self.u(OP_IADD, tu_idx, c1);
        let seg_end = self.emit_u32_psb_load(u32_layout, meta_ptr, tu_idx_p1);
        let has_bound = self.t(OP_ULESS_THAN, tu_idx_p1, tu_count);
        let seg_end_m1 = self.u(OP_ISUB, seg_end, c1);
        let tu_end = self.sel(has_bound, seg_end_m1, seg_end);
        let is_boundary = self.t(OP_IEQUAL, idx, tu_end);
        (lbl_exit, tu_idx, tu_start, tu_end, is_boundary)
    }

    pub(crate) fn finish(self, main_fn_id: u32, interface_vars: &[u32]) -> Vec<u32> {
        let mut ep_ops = vec![EXEC_MODEL_GLCOMPUTE, main_fn_id];
        ep_ops.extend(encode_spv_str("main"));
        ep_ops.extend_from_slice(interface_vars);
        let mut entry_points = self.entry_points;
        push_inst(&mut entry_points, OP_ENTRY_POINT, &ep_ops);

        let mut execution_modes = self.execution_modes;
        push_inst(
            &mut execution_modes,
            OP_EXECUTION_MODE,
            &[main_fn_id, EXEC_MODE_LOCAL_SIZE, WORKGROUP_SIZE, 1, 1],
        );

        let mut words = vec![
            SPV_MAGIC,
            SPV_VERSION_1_6,
            SPV_GENERATOR_GPUCC,
            self.next_id,
            0,
        ];
        for section in [
            &self.capabilities,
            &self.extensions,
            &self.ext_inst_imports,
            &self.memory_model,
            &entry_points,
            &execution_modes,
            &self.names,
            &self.decorations,
            &self.types_consts_globals,
            &self.functions,
        ] {
            words.extend_from_slice(section);
        }
        words
    }
}

/// Emit a complete, standalone SPIR-V 1.6 compute shader binary (`Vec<u32>`) for `(kind, stage)`.
pub fn emit_monoid_kernel_spirv(kind: MonoidKind, stage: ScanKernelStage) -> Vec<u32> {
    let mut b = SpirvBuilder::new();
    let iface = b.declare_compute_interface("PushConstantsBda", "push_constants", 2, 4);

    let need_shared = matches!(
        stage,
        ScanKernelStage::ScanBlock | ScanKernelStage::PropagateSpine
    );
    let ml = b.setup_monoid_layout(kind, need_shared);
    let ident = b.identity_val(kind);
    let (c0, c1, c8) = (b.k(0), b.k(1), b.k(8));

    let mut pro = b.begin_compute_main(&iface);
    pro.interface_vars.extend_from_slice(&ml.shared_vars);
    let (in_addr, out_addr) = (pro.pc_u64[0], pro.pc_u64[1]);
    let (n_val, aux_val) = (pro.pc_u32[0], pro.pc_u32[1]);
    let (flat_wgid, lid) = (pro.flat_wgid, pro.lid);

    match stage {
        ScanKernelStage::ScanBlock => {
            let (in_bounds, gid) = b.emit_2d_bounds_check(flat_wgid, lid, n_val);

            let (lbl_load, lbl_skip, lbl_scan) = (b.alloc_id(), b.alloc_id(), b.alloc_id());
            b.emit_op(OP_SELECTION_MERGE, &[lbl_scan, 0]);
            b.emit_op(OP_BRANCH_CONDITIONAL, &[in_bounds, lbl_load, lbl_skip]);

            b.emit_op(OP_LABEL, &[lbl_load]);
            let loaded_val = b.emit_psb_load(&ml, in_addr, gid);
            b.emit_op(OP_BRANCH, &[lbl_scan]);

            b.emit_op(OP_LABEL, &[lbl_skip]);
            b.emit_op(OP_BRANCH, &[lbl_scan]);

            b.emit_op(OP_LABEL, &[lbl_scan]);
            let init_val = b.emit_phi_val(&ml, &loaded_val, lbl_load, &ident, lbl_skip);
            b.emit_shared_store(&ml, lid, &init_val);
            b.emit_barrier_workgroup();

            for step in 0..8u32 {
                let c_stride = b.k(1u32 << step);
                let has_left = b.t(OP_UGREATER_THAN_EQUAL, lid, c_stride);
                let raw_diff = b.u(OP_ISUB, lid, c_stride);
                let safe_idx = b.sel(has_left, raw_diff, c0);

                let left_val = b.emit_shared_load(&ml, safe_idx);
                let cur_val = b.emit_shared_load(&ml, lid);
                let combined = b.emit_combine_val(ml.kind, &left_val, &cur_val);
                let next_val = b.emit_select_val(&ml, has_left, &combined, &cur_val);

                b.emit_barrier_workgroup();
                b.emit_shared_store(&ml, lid, &next_val);
                b.emit_barrier_workgroup();
            }

            let inc_val = b.emit_shared_load(&ml, lid);
            let lid_gt_0 = b.t(OP_UGREATER_THAN, lid, c0);
            let lid_m1 = b.u(OP_ISUB, lid, c1);
            let prev_idx = b.sel(lid_gt_0, lid_m1, c0);
            let prev_val = b.emit_shared_load(&ml, prev_idx);
            let exc_val = b.emit_select_val(&ml, lid_gt_0, &prev_val, &ident);

            let is_exc = b.t(OP_INOT_EQUAL, aux_val, c0);
            let out_val = b.emit_select_val(&ml, is_exc, &exc_val, &inc_val);

            let (lbl_store, lbl_done) = (b.alloc_id(), b.alloc_id());
            b.emit_op(OP_SELECTION_MERGE, &[lbl_done, 0]);
            b.emit_op(OP_BRANCH_CONDITIONAL, &[in_bounds, lbl_store, lbl_done]);

            b.emit_op(OP_LABEL, &[lbl_store]);
            b.emit_psb_store(&ml, out_addr, gid, &out_val);
            b.emit_op(OP_BRANCH, &[lbl_done]);

            b.emit_op(OP_LABEL, &[lbl_done]);
            b.emit_op(OP_RETURN, &[]);
        }

        ScanKernelStage::ExtractSpine => {
            let (in_bounds, tile_id) = b.emit_2d_bounds_check(flat_wgid, lid, aux_val);

            let (lbl_do, lbl_done) = (b.alloc_id(), b.alloc_id());
            b.emit_op(OP_SELECTION_MERGE, &[lbl_done, 0]);
            b.emit_op(OP_BRANCH_CONDITIONAL, &[in_bounds, lbl_do, lbl_done]);

            b.emit_op(OP_LABEL, &[lbl_do]);
            let c_wg = b.k(WORKGROUP_SIZE);
            let c_wg_m1 = b.k(WORKGROUP_SIZE - 1);
            let base = b.u(OP_SHIFT_LEFT_LOGICAL, tile_id, c8);
            let rem = b.u(OP_ISUB, n_val, base);
            let rem_gt_256 = b.t(OP_UGREATER_THAN, rem, c_wg);
            let base_plus_255 = b.u(OP_IADD, base, c_wg_m1);
            let n_minus_1 = b.u(OP_ISUB, n_val, c1);
            let last_idx = b.sel(rem_gt_256, base_plus_255, n_minus_1);

            let tile_sum = b.emit_psb_load(&ml, in_addr, last_idx);
            b.emit_psb_store(&ml, out_addr, tile_id, &tile_sum);
            b.emit_op(OP_BRANCH, &[lbl_done]);

            b.emit_op(OP_LABEL, &[lbl_done]);
            b.emit_op(OP_RETURN, &[]);
        }

        ScanKernelStage::PropagateSpine => {
            let (in_bounds, gid) = b.emit_2d_bounds_check(flat_wgid, lid, n_val);

            let (lbl_load, lbl_skip, lbl_sync) = (b.alloc_id(), b.alloc_id(), b.alloc_id());
            b.emit_op(OP_SELECTION_MERGE, &[lbl_sync, 0]);
            b.emit_op(OP_BRANCH_CONDITIONAL, &[in_bounds, lbl_load, lbl_skip]);

            b.emit_op(OP_LABEL, &[lbl_load]);
            let loaded_inc = b.emit_psb_load(&ml, out_addr, gid);
            b.emit_op(OP_BRANCH, &[lbl_sync]);

            b.emit_op(OP_LABEL, &[lbl_skip]);
            b.emit_op(OP_BRANCH, &[lbl_sync]);

            b.emit_op(OP_LABEL, &[lbl_sync]);
            let inc_val = b.emit_phi_val(&ml, &loaded_inc, lbl_load, &ident, lbl_skip);
            b.emit_shared_store(&ml, lid, &inc_val);
            b.emit_barrier_workgroup();

            let lid_gt_0 = b.t(OP_UGREATER_THAN, lid, c0);
            let lid_m1 = b.u(OP_ISUB, lid, c1);
            let prev_idx = b.sel(lid_gt_0, lid_m1, c0);
            let prev_val = b.emit_shared_load(&ml, prev_idx);
            let exc_val = b.emit_select_val(&ml, lid_gt_0, &prev_val, &ident);

            let is_exc = b.t(OP_INOT_EQUAL, aux_val, c0);
            let local_target = b.emit_select_val(&ml, is_exc, &exc_val, &inc_val);

            let (lbl_store, lbl_done) = (b.alloc_id(), b.alloc_id());
            b.emit_op(OP_SELECTION_MERGE, &[lbl_done, 0]);
            b.emit_op(OP_BRANCH_CONDITIONAL, &[in_bounds, lbl_store, lbl_done]);

            b.emit_op(OP_LABEL, &[lbl_store]);
            let tile_prefix = b.emit_psb_load(&ml, in_addr, flat_wgid);
            let final_val = b.emit_combine_val(ml.kind, &tile_prefix, &local_target);
            b.emit_psb_store(&ml, out_addr, gid, &final_val);
            b.emit_op(OP_BRANCH, &[lbl_done]);

            b.emit_op(OP_LABEL, &[lbl_done]);
            b.emit_op(OP_RETURN, &[]);
        }
    }

    b.emit_op(OP_FUNCTION_END, &[]);
    b.finish(pro.fn_main, &pro.interface_vars)
}

/// Process-wide `FxHashMap`-backed cache of emitted monoid scan SPIR-V 1.6 modules.
pub fn cached_monoid_kernel_spirv(kind: MonoidKind, stage: ScanKernelStage) -> Arc<[u32]> {
    static CACHE: OnceLock<Mutex<FxHashMap<(MonoidKind, ScanKernelStage), Arc<[u32]>>>> =
        OnceLock::new();
    let mutex = CACHE.get_or_init(|| Mutex::new(FxHashMap::default()));
    let mut guard = mutex.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(words) = guard.get(&(kind, stage)) {
        return Arc::clone(words);
    }
    let words: Arc<[u32]> = Arc::from(emit_monoid_kernel_spirv(kind, stage));
    guard.insert((kind, stage), Arc::clone(&words));
    words
}

/// Validate a SPIR-V 1.6 word buffer using `spirv-val --target-env vulkan1.4` (rejecting any stderr/stdout warnings).
pub fn validate_spirv_with_spirv_val(words: &[u32], target_env: &str) -> Result<String, String> {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut child = Command::new("spirv-val")
        .args(["--target-env", target_env, "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Failed to spawn spirv-val: {e}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(&bytes)
            .map_err(|e| format!("Failed writing SPIR-V bytes to spirv-val stdin: {e}"))?;
    }

    let output = child
        .wait_with_output()
        .map_err(|e| format!("Failed waiting on spirv-val: {e}"))?;

    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();

    if output.status.success() && stdout.is_empty() && stderr.is_empty() {
        Ok(format!(
            "spirv-val --target-env {target_env}: PASS ({} words / {} bytes)",
            words.len(),
            bytes.len()
        ))
    } else {
        Err(format!(
            "spirv-val --target-env {target_env} FAILED or emitted warnings (status={:?}):\nstdout: {stdout}\nstderr: {stderr}",
            output.status.code()
        ))
    }
}

/// Validate a SPIR-V 1.6 word buffer strictly against `vulkan1.4`.
#[inline]
pub fn validate_spirv_vulkan14(words: &[u32]) -> Result<String, String> {
    validate_spirv_with_spirv_val(words, "vulkan1.4")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spirv_val_accepts_all_21_monoid_spirv16_kernels() {
        let have_spirv_val = std::process::Command::new("spirv-val")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success());

        for kind in MonoidKind::ALL {
            for stage in ScanKernelStage::ALL {
                let words = emit_monoid_kernel_spirv(kind, stage);
                assert_eq!(words.as_slice(), &*cached_monoid_kernel_spirv(kind, stage));
                assert_eq!(words[0], SPV_MAGIC);
                assert_eq!(words[1], SPV_VERSION_1_6);
                if have_spirv_val {
                    validate_spirv_vulkan14(&words)
                        .unwrap_or_else(|e| panic!("{kind:?}::{stage:?} failed spirv-val: {e}"));
                }
            }
        }
    }
}
