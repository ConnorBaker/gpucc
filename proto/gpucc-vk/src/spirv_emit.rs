//! Pure-Rust Direct Binary SPIR-V 1.6 Emitter for Vulkan 1.4 `PhysicalStorageBuffer64` Compute.
//!
//! Emits zero-descriptor `PushConstant` + `PhysicalStorageBuffer64` compute shaders directly as
//! `Vec<u32>` words without `glslc`, `shaderc`, or external crates across all 4 algebraic monoids
//! (`12` kernels = `4 monoids x 3 stages`):
//!   1. `MonoidKind::LexEndo16`      — 16-state C++20/CUDA Lexical DFA Endomorphism (`u64`, 8 B)
//!   2. `MonoidKind::AffineAlign`    — Closed-Form 3-Tuple Struct/Section Layout (`(u32, u32, u64)`, 16 B)
//!   3. `MonoidKind::BicyclicDyck`   — Delimiter & `#if..#endif` Nesting Monoid (`(u32, u32)`, 8 B)
//!   4. `MonoidKind::PolyHashEndo64` — Modular Polynomial Rolling Hash Endomorphism (`(u64, u64)`, 16 B)

use crate::monoid::{AffineAlign, BicyclicDyck, LexEndo16, Monoid, PolyHashEndo64};
use std::collections::BTreeMap;

pub const WORKGROUP_SIZE: u32 = 256;

/// Zero-descriptor `PushConstant` BDA argument table (32 bytes).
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

/// Zero-descriptor `PushConstant` BDA argument table for fused multi-pass frontend waves (64 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct FusedPushConstantsBda {
    /// Raw source bytes (`UnifiedBuffer<u8>`, read via aligned 32-bit little-endian BDA loads).
    pub raw_ptr: u64,
    /// Metadata slab (`UnifiedBuffer<u32>`): `tu_starts[0..=K]`, `num_raw_spans`, `raw_spans[2 * M]`.
    pub meta_ptr: u64,
    /// `LexEndo16` scratch slab (`DeviceScratch`, `n_flat` elements).
    pub lex_ptr: u64,
    /// Output `u8` lexical states (`UnifiedBuffer<u8>`, written via packed 32-bit BDA stores).
    pub states_ptr: u64,
    /// 3-lane code-only `BicyclicDyck` scratch slab (`DeviceScratch`, `3 * n_flat + 2` elements).
    pub dyck_ptr: u64,
    /// `PolyHashEndo64` output slab (`total_bytes + 1` elements) for `BridgeStatesDyckHash`,
    /// or `u32` Dyck summary slab (`tu_count * 12` `u32`s) for `SummarizeDyck`.
    pub hash_or_sum_ptr: u64,
    /// Flat segmented length `N = total_bytes + (tu_count - 1)`.
    pub n_flat: u32,
    /// Number of translation units `K`.
    pub tu_count: u32,
    /// Total source bytes `sum(tus[i].len())`.
    pub total_bytes: u32,
    /// `groupCountX` stride used to linearize 2D workgroup grids.
    pub stride_x: u32,
}

const _: () = assert!(std::mem::size_of::<FusedPushConstantsBda>() == 64);

/// Generator / bridge / reduction stages for the single-submit zero-copy multi-TU frontend pipeline.
///
/// This is the original per-byte formulation (one monoid element per source byte in DRAM). It is
/// kept as the reference emitter; `VulkanComputeEngine` now runs the register-coarsened
/// tile-summary kernels of [`crate::spirv_fused_tile`], which produce bit-identical outputs.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum FusedFrontendStage {
    /// Maps raw source bytes + TU offsets + sparse raw-string intervals directly into `LexEndo16`
    /// endomorphisms on the GPU (handling C++20 line splices, `ud-suffix`es, and `tu_boundary_reset`).
    LexGenerate = 0,
    /// Fuses Pass 1 -> Pass 2 directly on the GPU: extracts compact `u8` lexical states, generates
    /// code-only (`state == CODE`) 3-lane `BicyclicDyck` elements (`{}`, `()`, `[]`) with TU & lane
    /// boundary drains, and generates `PolyHashEndo64` rolling-hash elements.
    BridgeStatesDyckHash = 1,
    /// Reduces the scanned 3-lane `BicyclicDyck` slab into per-TU `(unmatched_closes, unmatched_opens,
    /// max_depth)` summaries for `{}`, `()`, and `[]`.
    SummarizeDyck = 2,
}

impl FusedFrontendStage {
    pub const ALL: [Self; 3] = [
        Self::LexGenerate,
        Self::BridgeStatesDyckHash,
        Self::SummarizeDyck,
    ];
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum MonoidKind {
    LexEndo16 = 0,
    AffineAlign = 1,
    BicyclicDyck = 2,
    PolyHashEndo64 = 3,
}

impl MonoidKind {
    pub const ALL: [Self; 4] = [
        Self::LexEndo16,
        Self::AffineAlign,
        Self::BicyclicDyck,
        Self::PolyHashEndo64,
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

pub(crate) const CAP_SHADER: u32 = 1;
pub(crate) const CAP_INT64: u32 = 11;
pub(crate) const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;

pub(crate) const ADDR_PHYSICAL_STORAGE_BUFFER_64: u32 = 5348;
pub(crate) const MEM_MODEL_GLSL450: u32 = 1;
pub(crate) const EXEC_MODEL_GLCOMPUTE: u32 = 5;
pub(crate) const EXEC_MODE_LOCAL_SIZE: u32 = 17;

pub(crate) const SC_INPUT: u32 = 1;
pub(crate) const SC_WORKGROUP: u32 = 4;
pub(crate) const SC_PUSH_CONSTANT: u32 = 9;
pub(crate) const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

pub(crate) const DEC_BLOCK: u32 = 2;
pub(crate) const DEC_ARRAY_STRIDE: u32 = 6;
pub(crate) const DEC_BUILTIN: u32 = 11;
pub(crate) const DEC_OFFSET: u32 = 35;

pub(crate) const BUILTIN_WORKGROUP_ID: u32 = 26;
pub(crate) const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;

pub(crate) const SCOPE_DEVICE: u32 = 1;
pub(crate) const SCOPE_WORKGROUP: u32 = 2;
pub(crate) const SEM_RELAXED: u32 = 0;
pub(crate) const SEM_ACQ_REL_WORKGROUP: u32 = 0x0000_0008 | 0x0000_0100;
pub(crate) const MEM_ACCESS_ALIGNED: u32 = 0x0000_0002;
pub(crate) const GLSL_STD_450_UMIN: u32 = 38;

// Opcodes
pub(crate) const OP_NAME: u16 = 5;
pub(crate) const OP_EXTENSION: u16 = 10;
pub(crate) const OP_EXT_INST_IMPORT: u16 = 11;
pub(crate) const OP_EXT_INST: u16 = 12;
pub(crate) const OP_MEMORY_MODEL: u16 = 14;
pub(crate) const OP_ENTRY_POINT: u16 = 15;
pub(crate) const OP_EXECUTION_MODE: u16 = 16;
pub(crate) const OP_CAPABILITY: u16 = 17;
pub(crate) const OP_TYPE_VOID: u16 = 19;
pub(crate) const OP_TYPE_BOOL: u16 = 20;
pub(crate) const OP_TYPE_INT: u16 = 21;
pub(crate) const OP_TYPE_VECTOR: u16 = 23;
pub(crate) const OP_TYPE_ARRAY: u16 = 28;
pub(crate) const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
pub(crate) const OP_TYPE_STRUCT: u16 = 30;
pub(crate) const OP_TYPE_POINTER: u16 = 32;
pub(crate) const OP_TYPE_FUNCTION: u16 = 33;
pub(crate) const OP_CONSTANT_TRUE: u16 = 41;
pub(crate) const OP_CONSTANT_FALSE: u16 = 42;
pub(crate) const OP_CONSTANT: u16 = 43;
pub(crate) const OP_FUNCTION: u16 = 54;
pub(crate) const OP_FUNCTION_END: u16 = 56;
pub(crate) const OP_VARIABLE: u16 = 59;
pub(crate) const OP_LOAD: u16 = 61;
pub(crate) const OP_STORE: u16 = 62;
pub(crate) const OP_ACCESS_CHAIN: u16 = 65;
pub(crate) const OP_DECORATE: u16 = 71;
pub(crate) const OP_MEMBER_DECORATE: u16 = 72;
pub(crate) const OP_COMPOSITE_CONSTRUCT: u16 = 80;
pub(crate) const OP_COMPOSITE_EXTRACT: u16 = 81;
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
pub(crate) const OP_BITWISE_AND: u16 = 199;
pub(crate) const OP_NOT: u16 = 200;
pub(crate) const OP_CONTROL_BARRIER: u16 = 224;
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

    pub(crate) u32_consts: BTreeMap<u32, u32>,
    pub(crate) u64_consts: BTreeMap<u64, u32>,
    pub(crate) bool_consts: [Option<u32>; 2],
    /// Label of the basic block currently being emitted (tracked by [`Self::emit_op`]).
    pub(crate) cur_block: u32,
}

/// Generic multi-scalar SSA tuple representing a monoid value in registers (1..=3 scalar SSA IDs).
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
            u32_consts: BTreeMap::new(),
            u64_consts: BTreeMap::new(),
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

    pub(crate) fn member_decorate(&mut self, struct_ty: u32, member: u32, dec: u32, literals: &[u32]) {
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

    pub(crate) fn emit_barrier_workgroup(&mut self) {
        let scope_wg = self.const_u32(SCOPE_WORKGROUP);
        let sem = self.const_u32(SEM_ACQ_REL_WORKGROUP);
        self.emit_op(OP_CONTROL_BARRIER, &[scope_wg, scope_wg, sem]);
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

    pub(crate) fn emit_psb_store(&mut self, ml: &MonoidLayout, base_u64: u32, idx_u32: u32, val: &SpvVal) {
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

    pub(crate) fn emit_select_val(&mut self, ml: &MonoidLayout, cond: u32, t: &SpvVal, f: &SpvVal) -> SpvVal {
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
    pub(crate) fn emit_combine_val(&mut self, kind: MonoidKind, lhs: &SpvVal, rhs: &SpvVal) -> SpvVal {
        match kind {
            MonoidKind::LexEndo16 => {
                let (l, r) = (lhs.0[0], rhs.0[0]);
                let ty_u64 = self.ty_u64;
                let mask_f = self.const_u64(0xF);
                let c_two = self.const_u64(2);
                let mut acc = self.const_u64(0);
                for q in 0..16u64 {
                    let mid = if q == 0 {
                        self.emit_res(OP_BITWISE_AND, ty_u64, &[l, mask_f])
                    } else {
                        let qs = self.const_u64(q * 4);
                        let sh = self.emit_res(OP_SHIFT_RIGHT_LOGICAL, ty_u64, &[l, qs]);
                        self.emit_res(OP_BITWISE_AND, ty_u64, &[sh, mask_f])
                    };
                    let mid4 = self.emit_res(OP_SHIFT_LEFT_LOGICAL, ty_u64, &[mid, c_two]);
                    let r_sh = self.emit_res(OP_SHIFT_RIGHT_LOGICAL, ty_u64, &[r, mid4]);
                    let dst = self.emit_res(OP_BITWISE_AND, ty_u64, &[r_sh, mask_f]);
                    let placed = if q == 0 {
                        dst
                    } else {
                        let qs = self.const_u64(q * 4);
                        self.emit_res(OP_SHIFT_LEFT_LOGICAL, ty_u64, &[dst, qs])
                    };
                    acc = if q == 0 {
                        placed
                    } else {
                        self.emit_res(OP_BITWISE_OR, ty_u64, &[acc, placed])
                    };
                }
                SpvVal(vec![acc])
            }

            MonoidKind::AffineAlign => {
                let (p1, a1, s1) = (lhs.0[0], lhs.0[1], lhs.0[2]);
                let (p2, a2, s2) = (rhs.0[0], rhs.0[1], rhs.0[2]);
                let (ty_u32, ty_u64, ty_bool) = (self.ty_u32, self.ty_u64, self.ty_bool);
                let one_64 = self.const_u64(1);

                let p1_64 = self.emit_res(OP_UCONVERT, ty_u64, &[p1]);
                let a1_64 = self.emit_res(OP_UCONVERT, ty_u64, &[a1]);
                let p2_64 = self.emit_res(OP_UCONVERT, ty_u64, &[p2]);
                let a2_64 = self.emit_res(OP_UCONVERT, ty_u64, &[a2]);
                let m = self.emit_res(OP_IADD, ty_u64, &[s1, p2_64]);

                let a2_m1 = self.emit_res(OP_ISUB, ty_u64, &[a2_64, one_64]);
                let not_a2_m1 = self.emit_res(OP_NOT, ty_u64, &[a2_m1]);
                let a1_m1 = self.emit_res(OP_ISUB, ty_u64, &[a1_64, one_64]);
                let not_a1_m1 = self.emit_res(OP_NOT, ty_u64, &[a1_m1]);

                let m_plus_a2 = self.emit_res(OP_IADD, ty_u64, &[m, a2_m1]);
                let align_m_a2 = self.emit_res(OP_BITWISE_AND, ty_u64, &[m_plus_a2, not_a2_m1]);
                let s_case1 = self.emit_res(OP_IADD, ty_u64, &[align_m_a2, s2]);

                let m_plus_a1 = self.emit_res(OP_IADD, ty_u64, &[m, a1_m1]);
                let align_m_a1 = self.emit_res(OP_BITWISE_AND, ty_u64, &[m_plus_a1, not_a1_m1]);
                let big_p = self.emit_res(OP_IADD, ty_u64, &[p1_64, align_m_a1]);
                let p_case2_64 = self.emit_res(OP_BITWISE_AND, ty_u64, &[big_p, a2_m1]);
                let p_case2 = self.emit_res(OP_UCONVERT, ty_u32, &[p_case2_64]);
                let q_case2 = self.emit_res(OP_BITWISE_AND, ty_u64, &[big_p, not_a2_m1]);
                let s_case2 = self.emit_res(OP_IADD, ty_u64, &[q_case2, s2]);

                let a1_ge_a2 = self.emit_res(OP_UGREATER_THAN_EQUAL, ty_bool, &[a1, a2]);
                let p_out = self.emit_res(OP_SELECT, ty_u32, &[a1_ge_a2, p1, p_case2]);
                let a_out = self.emit_res(OP_SELECT, ty_u32, &[a1_ge_a2, a1, a2]);
                let s_out = self.emit_res(OP_SELECT, ty_u64, &[a1_ge_a2, s_case1, s_case2]);
                SpvVal(vec![p_out, a_out, s_out])
            }

            MonoidKind::BicyclicDyck => {
                // `(a, b) * (c, d) = (a + c - min(b, c), d + b - min(b, c))` via GLSL.std.450 UMin
                let (a, b_open) = (lhs.0[0], lhs.0[1]);
                let (c_close, d) = (rhs.0[0], rhs.0[1]);
                let ty_u32 = self.ty_u32;
                let glsl = self.glsl450();
                let matched =
                    self.emit_res(OP_EXT_INST, ty_u32, &[glsl, GLSL_STD_450_UMIN, b_open, c_close]);
                let a_plus_c = self.emit_res(OP_IADD, ty_u32, &[a, c_close]);
                let closes = self.emit_res(OP_ISUB, ty_u32, &[a_plus_c, matched]);
                let d_plus_b = self.emit_res(OP_IADD, ty_u32, &[d, b_open]);
                let opens = self.emit_res(OP_ISUB, ty_u32, &[d_plus_b, matched]);
                SpvVal(vec![closes, opens])
            }

            MonoidKind::PolyHashEndo64 => {
                // `(m1, h1) * (m2, h2) = (m1 * m2 mod 2^64, (h1 * m2 + h2) mod 2^64)`
                let (m1, h1) = (lhs.0[0], lhs.0[1]);
                let (m2, h2) = (rhs.0[0], rhs.0[1]);
                let ty_u64 = self.ty_u64;
                let mul_out = self.emit_res(OP_IMUL, ty_u64, &[m1, m2]);
                let h1_mul_m2 = self.emit_res(OP_IMUL, ty_u64, &[h1, m2]);
                let hash_out = self.emit_res(OP_IADD, ty_u64, &[h1_mul_m2, h2]);
                SpvVal(vec![mul_out, hash_out])
            }
        }
    }

    /// Emit overflow-free 2D workgroup bounds check `(in_bounds, gid_or_tile_id)`.
    pub(crate) fn emit_2d_bounds_check(&mut self, flat_wgid: u32, lid: u32, limit: u32) -> (u32, u32) {
        let c1 = self.const_u32(1);
        let c8 = self.const_u32(8);
        let lim_m1 = self.emit_res(OP_ISUB, self.ty_u32, &[limit, c1]);
        let max_wgid = self.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, &[lim_m1, c8]);
        let wg_valid = self.emit_res(OP_ULESS_THAN_EQUAL, self.ty_bool, &[flat_wgid, max_wgid]);
        let tile_base = self.emit_res(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, &[flat_wgid, c8]);
        let gid = self.emit_res(OP_IADD, self.ty_u32, &[tile_base, lid]);
        let gid_lt = self.emit_res(OP_ULESS_THAN, self.ty_bool, &[gid, limit]);
        let in_bounds = self.emit_res(OP_LOGICAL_AND, self.ty_bool, &[wg_valid, gid_lt]);
        (in_bounds, gid)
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

    let ty_push = b.type_struct(&[
        b.ty_u64, b.ty_u64, b.ty_u32, b.ty_u32, b.ty_u32, b.ty_u32,
    ]);
    b.name(ty_push, "PushConstantsBda");
    b.decorate(ty_push, DEC_BLOCK, &[]);
    for (idx, off) in [0u32, 8, 16, 20, 24, 28].into_iter().enumerate() {
        b.member_decorate(ty_push, idx as u32, DEC_OFFSET, &[off]);
    }

    let ty_ptr_push = b.type_pointer(SC_PUSH_CONSTANT, ty_push);
    let ty_ptr_push_u64 = b.type_pointer(SC_PUSH_CONSTANT, b.ty_u64);
    let ty_ptr_push_u32 = b.type_pointer(SC_PUSH_CONSTANT, b.ty_u32);
    let var_push = b.global_var(ty_ptr_push, SC_PUSH_CONSTANT);
    b.name(var_push, "push_constants");

    let ty_ptr_input_uvec3 = b.type_pointer(SC_INPUT, b.ty_uvec3);
    let var_wgid = b.global_var(ty_ptr_input_uvec3, SC_INPUT);
    b.name(var_wgid, "gl_WorkGroupID");
    b.decorate(var_wgid, DEC_BUILTIN, &[BUILTIN_WORKGROUP_ID]);

    let var_lid = b.global_var(ty_ptr_input_uvec3, SC_INPUT);
    b.name(var_lid, "gl_LocalInvocationID");
    b.decorate(var_lid, DEC_BUILTIN, &[BUILTIN_LOCAL_INVOCATION_ID]);

    let need_shared = matches!(
        stage,
        ScanKernelStage::ScanBlock | ScanKernelStage::PropagateSpine
    );
    let ml = b.setup_monoid_layout(kind, need_shared);
    let ident = b.identity_val(kind);

    let (c0, c1, c2, c3, c4, c8) = (
        b.const_u32(0),
        b.const_u32(1),
        b.const_u32(2),
        b.const_u32(3),
        b.const_u32(4),
        b.const_u32(8),
    );

    let fn_main = b.alloc_id();
    b.name(fn_main, "main");
    b.emit_op(OP_FUNCTION, &[b.ty_void, fn_main, 0, b.ty_fn_void]);
    let lbl_entry = b.alloc_id();
    b.emit_op(OP_LABEL, &[lbl_entry]);

    let ptr_in = b.emit_res(OP_ACCESS_CHAIN, ty_ptr_push_u64, &[var_push, c0]);
    let in_addr = b.emit_res(OP_LOAD, b.ty_u64, &[ptr_in]);
    let ptr_out = b.emit_res(OP_ACCESS_CHAIN, ty_ptr_push_u64, &[var_push, c1]);
    let out_addr = b.emit_res(OP_LOAD, b.ty_u64, &[ptr_out]);
    let ptr_n = b.emit_res(OP_ACCESS_CHAIN, ty_ptr_push_u32, &[var_push, c2]);
    let n_val = b.emit_res(OP_LOAD, b.ty_u32, &[ptr_n]);
    let ptr_aux = b.emit_res(OP_ACCESS_CHAIN, ty_ptr_push_u32, &[var_push, c3]);
    let aux_val = b.emit_res(OP_LOAD, b.ty_u32, &[ptr_aux]);
    let ptr_sx = b.emit_res(OP_ACCESS_CHAIN, ty_ptr_push_u32, &[var_push, c4]);
    let stride_x = b.emit_res(OP_LOAD, b.ty_u32, &[ptr_sx]);

    let wgid_vec = b.emit_res(OP_LOAD, b.ty_uvec3, &[var_wgid]);
    let wgid_x = b.emit_res(OP_COMPOSITE_EXTRACT, b.ty_u32, &[wgid_vec, 0]);
    let wgid_y = b.emit_res(OP_COMPOSITE_EXTRACT, b.ty_u32, &[wgid_vec, 1]);
    let row_base_wg = b.emit_res(OP_IMUL, b.ty_u32, &[wgid_y, stride_x]);
    let flat_wgid = b.emit_res(OP_IADD, b.ty_u32, &[row_base_wg, wgid_x]);

    let lid_vec = b.emit_res(OP_LOAD, b.ty_uvec3, &[var_lid]);
    let lid = b.emit_res(OP_COMPOSITE_EXTRACT, b.ty_u32, &[lid_vec, 0]);

    let mut interface_vars = vec![var_push, var_wgid, var_lid];
    interface_vars.extend_from_slice(&ml.shared_vars);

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
                let c_stride = b.const_u32(1u32 << step);
                let has_left = b.emit_res(OP_UGREATER_THAN_EQUAL, b.ty_bool, &[lid, c_stride]);
                let raw_diff = b.emit_res(OP_ISUB, b.ty_u32, &[lid, c_stride]);
                let safe_idx = b.emit_res(OP_SELECT, b.ty_u32, &[has_left, raw_diff, c0]);

                let left_val = b.emit_shared_load(&ml, safe_idx);
                let cur_val = b.emit_shared_load(&ml, lid);
                let combined = b.emit_combine_val(ml.kind, &left_val, &cur_val);
                let next_val = b.emit_select_val(&ml, has_left, &combined, &cur_val);

                b.emit_barrier_workgroup();
                b.emit_shared_store(&ml, lid, &next_val);
                b.emit_barrier_workgroup();
            }

            let inc_val = b.emit_shared_load(&ml, lid);
            let lid_gt_0 = b.emit_res(OP_UGREATER_THAN, b.ty_bool, &[lid, c0]);
            let lid_m1 = b.emit_res(OP_ISUB, b.ty_u32, &[lid, c1]);
            let prev_idx = b.emit_res(OP_SELECT, b.ty_u32, &[lid_gt_0, lid_m1, c0]);
            let prev_val = b.emit_shared_load(&ml, prev_idx);
            let exc_val = b.emit_select_val(&ml, lid_gt_0, &prev_val, &ident);

            let is_exc = b.emit_res(OP_INOT_EQUAL, b.ty_bool, &[aux_val, c0]);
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
            let c_wg = b.const_u32(WORKGROUP_SIZE);
            let c_wg_m1 = b.const_u32(WORKGROUP_SIZE - 1);
            let base = b.emit_res(OP_SHIFT_LEFT_LOGICAL, b.ty_u32, &[tile_id, c8]);
            let rem = b.emit_res(OP_ISUB, b.ty_u32, &[n_val, base]);
            let rem_gt_256 = b.emit_res(OP_UGREATER_THAN, b.ty_bool, &[rem, c_wg]);
            let base_plus_255 = b.emit_res(OP_IADD, b.ty_u32, &[base, c_wg_m1]);
            let n_minus_1 = b.emit_res(OP_ISUB, b.ty_u32, &[n_val, c1]);
            let last_idx =
                b.emit_res(OP_SELECT, b.ty_u32, &[rem_gt_256, base_plus_255, n_minus_1]);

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

            let lid_gt_0 = b.emit_res(OP_UGREATER_THAN, b.ty_bool, &[lid, c0]);
            let lid_m1 = b.emit_res(OP_ISUB, b.ty_u32, &[lid, c1]);
            let prev_idx = b.emit_res(OP_SELECT, b.ty_u32, &[lid_gt_0, lid_m1, c0]);
            let prev_val = b.emit_shared_load(&ml, prev_idx);
            let exc_val = b.emit_select_val(&ml, lid_gt_0, &prev_val, &ident);

            let is_exc = b.emit_res(OP_INOT_EQUAL, b.ty_bool, &[aux_val, c0]);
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
    b.finish(fn_main, &interface_vars)
}

pub(crate) struct PsbU32Layout {
    pub(crate) ty_ptr_block: u32,
    pub(crate) ty_ptr_elem: u32,
}

impl SpirvBuilder {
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

    pub(crate) fn emit_u32_psb_ptr(&mut self, layout: &PsbU32Layout, base_u64: u32, idx_u32: u32) -> u32 {
        let zero = self.const_u32(0);
        let blk_ptr = self.emit_res(OP_CONVERT_U_TO_PTR, layout.ty_ptr_block, &[base_u64]);
        self.emit_res(
            OP_ACCESS_CHAIN,
            layout.ty_ptr_elem,
            &[blk_ptr, zero, idx_u32],
        )
    }

    pub(crate) fn emit_u32_psb_load(&mut self, layout: &PsbU32Layout, base_u64: u32, idx_u32: u32) -> u32 {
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
        let c2 = self.const_u32(2);
        let c3 = self.const_u32(3);
        let c_ff = self.const_u32(0xFF);
        let word_idx = self.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, &[byte_idx_u32, c2]);
        let word = self.emit_u32_psb_load(layout, raw_ptr_u64, word_idx);
        let lane = self.emit_res(OP_BITWISE_AND, self.ty_u32, &[byte_idx_u32, c3]);
        let shift = self.emit_res(OP_SHIFT_LEFT_LOGICAL, self.ty_u32, &[lane, c3]);
        let shifted = self.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, &[word, shift]);
        self.emit_res(OP_BITWISE_AND, self.ty_u32, &[shifted, c_ff])
    }

    /// Binary search `meta[0..=tu_count]` for `tu_idx` with `meta[tu_idx] <= idx < meta[tu_idx + 1]`.
    /// Leaves the builder positioned in the loop exit block and returns
    /// `(tu_idx, tu_start, tu_end, is_boundary)`.
    pub(crate) fn emit_bsearch_tu(
        &mut self,
        u32_layout: &PsbU32Layout,
        lbl_pre: u32,
        meta_ptr: u64_or_id::Id,
        tu_count: u32,
        idx: u32,
    ) -> (u32, u32, u32, u32, u32) {
        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);
        let (lbl_hdr, lbl_body, lbl_cont, lbl_exit) = (
            self.alloc_id(),
            self.alloc_id(),
            self.alloc_id(),
            self.alloc_id(),
        );
        self.emit_op(OP_BRANCH, &[lbl_hdr]);

        self.emit_op(OP_LABEL, &[lbl_hdr]);
        let lo_phi_id = self.alloc_id();
        let hi_phi_id = self.alloc_id();
        let lo_next_id = self.alloc_id();
        let hi_next_id = self.alloc_id();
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
        let lo_p1 = self.emit_res(OP_IADD, self.ty_u32, &[lo_phi_id, c1]);
        let keep = self.emit_res(OP_ULESS_THAN, self.ty_bool, &[lo_p1, hi_phi_id]);
        self.emit_op(OP_LOOP_MERGE, &[lbl_exit, lbl_cont, 0]);
        self.emit_op(OP_BRANCH_CONDITIONAL, &[keep, lbl_body, lbl_exit]);

        self.emit_op(OP_LABEL, &[lbl_body]);
        let diff = self.emit_res(OP_ISUB, self.ty_u32, &[hi_phi_id, lo_phi_id]);
        let half = self.emit_res(OP_SHIFT_RIGHT_LOGICAL, self.ty_u32, &[diff, c1]);
        let mid = self.emit_res(OP_IADD, self.ty_u32, &[lo_phi_id, half]);
        let mid_start = self.emit_u32_psb_load(u32_layout, meta_ptr, mid);
        let idx_lt = self.emit_res(OP_ULESS_THAN, self.ty_bool, &[idx, mid_start]);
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
        let tu_idx_p1 = self.emit_res(OP_IADD, self.ty_u32, &[tu_idx, c1]);
        let seg_end = self.emit_u32_psb_load(u32_layout, meta_ptr, tu_idx_p1);
        let has_bound = self.emit_res(OP_ULESS_THAN, self.ty_bool, &[tu_idx_p1, tu_count]);
        let seg_end_m1 = self.emit_res(OP_ISUB, self.ty_u32, &[seg_end, c1]);
        let tu_end = self.emit_res(OP_SELECT, self.ty_u32, &[has_bound, seg_end_m1, seg_end]);
        let is_boundary = self.emit_res(OP_IEQUAL, self.ty_bool, &[idx, tu_end]);
        (lbl_exit, tu_idx, tu_start, tu_end, is_boundary)
    }

    /// Branchless register-only `LexEndo16::from_source_byte(b)` matching `monoid.rs` for all
    /// `b in 0..=255`. Returns `(endo_u64_id, is_ident_start_bool_id)`.
    pub(crate) fn emit_lex_endo16_from_byte(&mut self, b: u32) -> (u32, u32) {
        use crate::monoid::lex_state::*;
        let ty_u32 = self.ty_u32;
        let ty_u64 = self.ty_u64;
        let ty_bool = self.ty_bool;

        let s_code = self.const_u32(CODE as u32);
        let s_ident = self.const_u32(IDENT as u32);
        let s_pu = self.const_u32(PREFIX_U as u32);
        let s_pluu8 = self.const_u32(PREFIX_L_U_U8 as u32);
        let s_raw_r = self.const_u32(RAW_PREFIX_R as u32);
        let s_pp = self.const_u32(PP_NUM as u32);
        let s_pp_sep = self.const_u32(PP_NUM_SEP as u32);
        let s_pp_exp = self.const_u32(PP_NUM_EXP as u32);
        let s_slash = self.const_u32(SLASH as u32);
        let s_lcom = self.const_u32(LINE_COM as u32);
        let s_bcom = self.const_u32(BLOCK_COM as u32);
        let s_bstar = self.const_u32(BLOCK_STAR as u32);
        let s_str = self.const_u32(STR as u32);
        let s_sesc = self.const_u32(STR_ESC as u32);
        let s_chr = self.const_u32(CHR as u32);
        let s_cesc = self.const_u32(CHR_ESC as u32);

        let eq_c = |builder: &mut Self, ch: u8| -> u32 {
            let k = builder.const_u32(ch as u32);
            builder.emit_res(OP_IEQUAL, ty_bool, &[b, k])
        };
        let in_range = |builder: &mut Self, lo: u8, hi: u8| -> u32 {
            let klo = builder.const_u32(lo as u32);
            let khi = builder.const_u32(hi as u32);
            let ge = builder.emit_res(OP_UGREATER_THAN_EQUAL, ty_bool, &[b, klo]);
            let le = builder.emit_res(OP_ULESS_THAN_EQUAL, ty_bool, &[b, khi]);
            builder.emit_res(OP_LOGICAL_AND, ty_bool, &[ge, le])
        };

        let is_digit = in_range(self, b'0', b'9');
        let is_upper = in_range(self, b'A', b'Z');
        let is_lower = in_range(self, b'a', b'z');
        let eq_under = eq_c(self, b'_');
        let eq_dollar = eq_c(self, b'$');
        let alpha_1 = self.emit_res(OP_LOGICAL_OR, ty_bool, &[is_upper, is_lower]);
        let alpha_2 = self.emit_res(OP_LOGICAL_OR, ty_bool, &[eq_under, eq_dollar]);
        let is_alpha = self.emit_res(OP_LOGICAL_OR, ty_bool, &[alpha_1, alpha_2]);
        let is_alnum = self.emit_res(OP_LOGICAL_OR, ty_bool, &[is_alpha, is_digit]);

        let eq_u = eq_c(self, b'u');
        let eq_l_cap = eq_c(self, b'L');
        let eq_u_cap = eq_c(self, b'U');
        let eq_lu = self.emit_res(OP_LOGICAL_OR, ty_bool, &[eq_l_cap, eq_u_cap]);
        let eq_r_cap = eq_c(self, b'R');
        let eq_8 = eq_c(self, b'8');
        let eq_slash = eq_c(self, b'/');
        let eq_star = eq_c(self, b'*');
        let eq_dquote = eq_c(self, b'"');
        let eq_squote = eq_c(self, b'\'');
        let eq_bslash = eq_c(self, b'\\');
        let eq_lf = eq_c(self, b'\n');
        let eq_cr = eq_c(self, b'\r');
        let eq_dot = eq_c(self, b'.');
        let is_alnum_dot = self.emit_res(OP_LOGICAL_OR, ty_bool, &[is_alnum, eq_dot]);

        let eq_e = eq_c(self, b'e');
        let eq_e_cap = eq_c(self, b'E');
        let eq_p = eq_c(self, b'p');
        let eq_p_cap = eq_c(self, b'P');
        let exp_e = self.emit_res(OP_LOGICAL_OR, ty_bool, &[eq_e, eq_e_cap]);
        let exp_p = self.emit_res(OP_LOGICAL_OR, ty_bool, &[eq_p, eq_p_cap]);
        let is_exp = self.emit_res(OP_LOGICAL_OR, ty_bool, &[exp_e, exp_p]);

        let eq_plus = eq_c(self, b'+');
        let eq_minus = eq_c(self, b'-');
        let is_sign = self.emit_res(OP_LOGICAL_OR, ty_bool, &[eq_plus, eq_minus]);

        let sel_chain = |builder: &mut Self, arms: &[(u32, u32)], default: u32| -> u32 {
            let mut acc = default;
            for &(cond, val) in arms.iter().rev() {
                acc = builder.emit_res(OP_SELECT, ty_u32, &[cond, val, acc]);
            }
            acc
        };

        // q = 0 (CODE)
        let code_next = sel_chain(
            self,
            &[
                (eq_u, s_pu),
                (eq_lu, s_pluu8),
                (eq_r_cap, s_raw_r),
                (is_alpha, s_ident),
                (is_digit, s_pp),
                (eq_slash, s_slash),
                (eq_dquote, s_str),
                (eq_squote, s_chr),
            ],
            s_code,
        );

        // q = 1 (IDENT)
        let n1 = sel_chain(
            self,
            &[
                (is_alnum, s_ident),
                (eq_dquote, s_str),
                (eq_squote, s_chr),
                (eq_slash, s_slash),
            ],
            s_code,
        );

        // q = 2 (PREFIX_U)
        let n2 = sel_chain(
            self,
            &[
                (eq_8, s_pluu8),
                (eq_r_cap, s_raw_r),
                (eq_dquote, s_str),
                (eq_squote, s_chr),
                (eq_slash, s_slash),
                (is_alnum, s_ident),
            ],
            s_code,
        );

        // q = 3 (PREFIX_L_U_U8)
        let n3 = sel_chain(
            self,
            &[
                (eq_r_cap, s_raw_r),
                (eq_dquote, s_str),
                (eq_squote, s_chr),
                (eq_slash, s_slash),
                (is_alnum, s_ident),
            ],
            s_code,
        );

        // q = 4 (RAW_PREFIX_R)
        let n4 = sel_chain(
            self,
            &[
                (eq_dquote, s_str),
                (eq_squote, s_chr),
                (eq_slash, s_slash),
                (is_alnum, s_ident),
            ],
            s_code,
        );

        // q = 5 (PP_NUM)
        let n5 = sel_chain(
            self,
            &[
                (is_exp, s_pp_exp),
                (eq_squote, s_pp_sep),
                (is_alnum_dot, s_pp),
                (eq_dquote, s_str),
                (eq_slash, s_slash),
            ],
            s_code,
        );

        // q = 6 (PP_NUM_SEP)
        let n6 = sel_chain(
            self,
            &[
                (is_exp, s_pp_exp),
                (is_alnum, s_pp),
                (eq_dquote, s_str),
                (eq_squote, s_chr),
                (eq_slash, s_slash),
            ],
            s_code,
        );

        // q = 7 (PP_NUM_EXP)
        let n7 = sel_chain(
            self,
            &[
                (is_sign, s_pp),
                (eq_squote, s_pp_sep),
                (is_exp, s_pp_exp),
                (is_alnum_dot, s_pp),
                (eq_dquote, s_str),
                (eq_slash, s_slash),
            ],
            s_code,
        );

        // q = 8..15
        let n8 = sel_chain(
            self,
            &[(eq_slash, s_lcom), (eq_star, s_bcom)],
            code_next,
        );
        let n9 = self.emit_res(OP_SELECT, ty_u32, &[eq_lf, s_code, s_lcom]);
        let n10 = self.emit_res(OP_SELECT, ty_u32, &[eq_star, s_bstar, s_bcom]);
        let n11 = sel_chain(self, &[(eq_slash, s_code), (eq_star, s_bstar)], s_bcom);
        let dquote_or_lf = self.emit_res(OP_LOGICAL_OR, ty_bool, &[eq_dquote, eq_lf]);
        let n12 = sel_chain(self, &[(dquote_or_lf, s_code), (eq_bslash, s_sesc)], s_str);
        let n13 = self.emit_res(OP_SELECT, ty_u32, &[eq_cr, s_sesc, s_str]);
        let squote_or_lf = self.emit_res(OP_LOGICAL_OR, ty_bool, &[eq_squote, eq_lf]);
        let n14 = sel_chain(self, &[(squote_or_lf, s_code), (eq_bslash, s_cesc)], s_chr);
        let n15 = self.emit_res(OP_SELECT, ty_u32, &[eq_cr, s_cesc, s_chr]);

        let nibs = [
            code_next, n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12, n13, n14, n15,
        ];
        let mut lo32 = nibs[0];
        let mut hi32 = nibs[8];
        for i in 1..8u32 {
            let sh = self.const_u32(i * 4);
            let slo = self.emit_res(OP_SHIFT_LEFT_LOGICAL, ty_u32, &[nibs[i as usize], sh]);
            lo32 = self.emit_res(OP_BITWISE_OR, ty_u32, &[lo32, slo]);
            let shi = self.emit_res(OP_SHIFT_LEFT_LOGICAL, ty_u32, &[nibs[(8 + i) as usize], sh]);
            hi32 = self.emit_res(OP_BITWISE_OR, ty_u32, &[hi32, shi]);
        }
        let lo64 = self.emit_res(OP_UCONVERT, ty_u64, &[lo32]);
        let hi64 = self.emit_res(OP_UCONVERT, ty_u64, &[hi32]);
        let c32_64 = self.const_u64(32);
        let hi64_sh = self.emit_res(OP_SHIFT_LEFT_LOGICAL, ty_u64, &[hi64, c32_64]);
        let packed = self.emit_res(OP_BITWISE_OR, ty_u64, &[lo64, hi64_sh]);
        (packed, is_alpha)
    }
}

mod u64_or_id {
    pub type Id = u32;
}

/// Emit a standalone SPIR-V 1.6 compute shader binary (`Vec<u32>`) for a stage of the
/// single-submit zero-copy multi-TU frontend pipeline.
pub fn emit_fused_frontend_spirv(stage: FusedFrontendStage) -> Vec<u32> {
    use crate::monoid::lex_state;

    let mut b = SpirvBuilder::new();

    // FusedPushConstantsBda (64 bytes): 6 x u64 pointers + 4 x u32 dimensions
    let ty_push = b.type_struct(&[
        b.ty_u64, b.ty_u64, b.ty_u64, b.ty_u64, b.ty_u64, b.ty_u64, b.ty_u32, b.ty_u32, b.ty_u32,
        b.ty_u32,
    ]);
    b.name(ty_push, "FusedPushConstantsBda");
    b.decorate(ty_push, DEC_BLOCK, &[]);
    for (idx, off) in [0u32, 8, 16, 24, 32, 40, 48, 52, 56, 60].into_iter().enumerate() {
        b.member_decorate(ty_push, idx as u32, DEC_OFFSET, &[off]);
    }

    let ty_ptr_push = b.type_pointer(SC_PUSH_CONSTANT, ty_push);
    let ty_ptr_push_u64 = b.type_pointer(SC_PUSH_CONSTANT, b.ty_u64);
    let ty_ptr_push_u32 = b.type_pointer(SC_PUSH_CONSTANT, b.ty_u32);
    let var_push = b.global_var(ty_ptr_push, SC_PUSH_CONSTANT);
    b.name(var_push, "fused_push_constants");

    let ty_ptr_input_uvec3 = b.type_pointer(SC_INPUT, b.ty_uvec3);
    let var_wgid = b.global_var(ty_ptr_input_uvec3, SC_INPUT);
    b.name(var_wgid, "gl_WorkGroupID");
    b.decorate(var_wgid, DEC_BUILTIN, &[BUILTIN_WORKGROUP_ID]);

    let var_lid = b.global_var(ty_ptr_input_uvec3, SC_INPUT);
    b.name(var_lid, "gl_LocalInvocationID");
    b.decorate(var_lid, DEC_BUILTIN, &[BUILTIN_LOCAL_INVOCATION_ID]);

    let u32_psb = b.setup_psb_u32_layout();

    let mut interface_vars = vec![var_push, var_wgid, var_lid];

    let lex_ml = if matches!(
        stage,
        FusedFrontendStage::LexGenerate | FusedFrontendStage::BridgeStatesDyckHash
    ) {
        Some(b.setup_monoid_layout(MonoidKind::LexEndo16, false))
    } else {
        None
    };

    let dyck_ml = if matches!(
        stage,
        FusedFrontendStage::BridgeStatesDyckHash | FusedFrontendStage::SummarizeDyck
    ) {
        Some(b.setup_monoid_layout(MonoidKind::BicyclicDyck, false))
    } else {
        None
    };

    let hash_ml = if matches!(stage, FusedFrontendStage::BridgeStatesDyckHash) {
        Some(b.setup_monoid_layout(MonoidKind::PolyHashEndo64, false))
    } else {
        None
    };

    let shared_states = if matches!(stage, FusedFrontendStage::BridgeStatesDyckHash) {
        let c_wg = b.const_u32(WORKGROUP_SIZE);
        let arr_ty = b.type_array(b.ty_u32, c_wg);
        let ptr_arr = b.type_pointer(SC_WORKGROUP, arr_ty);
        let ptr_elem = b.type_pointer(SC_WORKGROUP, b.ty_u32);
        let var = b.global_var(ptr_arr, SC_WORKGROUP);
        interface_vars.push(var);
        Some((var, ptr_elem))
    } else {
        None
    };

    let (c0, c1, c2, c3, c4, c5, c6, c7, c8, c9) = (
        b.const_u32(0),
        b.const_u32(1),
        b.const_u32(2),
        b.const_u32(3),
        b.const_u32(4),
        b.const_u32(5),
        b.const_u32(6),
        b.const_u32(7),
        b.const_u32(8),
        b.const_u32(9),
    );

    let fn_main = b.alloc_id();
    b.name(fn_main, "main");
    b.emit_op(OP_FUNCTION, &[b.ty_void, fn_main, 0, b.ty_fn_void]);
    let lbl_entry = b.alloc_id();
    b.emit_op(OP_LABEL, &[lbl_entry]);

    let load_pc_u64 = |b: &mut SpirvBuilder, field: u32| -> u32 {
        let p = b.emit_res(OP_ACCESS_CHAIN, ty_ptr_push_u64, &[var_push, field]);
        b.emit_res(OP_LOAD, b.ty_u64, &[p])
    };
    let load_pc_u32 = |b: &mut SpirvBuilder, field: u32| -> u32 {
        let p = b.emit_res(OP_ACCESS_CHAIN, ty_ptr_push_u32, &[var_push, field]);
        b.emit_res(OP_LOAD, b.ty_u32, &[p])
    };

    let raw_ptr = load_pc_u64(&mut b, c0);
    let meta_ptr = load_pc_u64(&mut b, c1);
    let lex_ptr = load_pc_u64(&mut b, c2);
    let states_ptr = load_pc_u64(&mut b, c3);
    let dyck_ptr = load_pc_u64(&mut b, c4);
    let hash_or_sum_ptr = load_pc_u64(&mut b, c5);
    let n_flat = load_pc_u32(&mut b, c6);
    let tu_count = load_pc_u32(&mut b, c7);
    let total_bytes = load_pc_u32(&mut b, c8);
    let stride_x = load_pc_u32(&mut b, c9);

    let wgid_vec = b.emit_res(OP_LOAD, b.ty_uvec3, &[var_wgid]);
    let wgid_x = b.emit_res(OP_COMPOSITE_EXTRACT, b.ty_u32, &[wgid_vec, 0]);
    let wgid_y = b.emit_res(OP_COMPOSITE_EXTRACT, b.ty_u32, &[wgid_vec, 1]);
    let row_base_wg = b.emit_res(OP_IMUL, b.ty_u32, &[wgid_y, stride_x]);
    let flat_wgid = b.emit_res(OP_IADD, b.ty_u32, &[row_base_wg, wgid_x]);

    let lid_vec = b.emit_res(OP_LOAD, b.ty_uvec3, &[var_lid]);
    let lid = b.emit_res(OP_COMPOSITE_EXTRACT, b.ty_u32, &[lid_vec, 0]);

    match stage {
        FusedFrontendStage::LexGenerate => {
            let lex_ml = lex_ml.as_ref().unwrap();
            let (in_bounds, gid) = b.emit_2d_bounds_check(flat_wgid, lid, n_flat);
            let (lbl_active, lbl_done) = (b.alloc_id(), b.alloc_id());
            b.emit_op(OP_SELECTION_MERGE, &[lbl_done, 0]);
            b.emit_op(OP_BRANCH_CONDITIONAL, &[in_bounds, lbl_active, lbl_done]);

            b.emit_op(OP_LABEL, &[lbl_active]);
            let (_lbl_tu_exit, _tu_idx, tu_start, tu_end, is_boundary) =
                b.emit_bsearch_tu(&u32_psb, lbl_active, meta_ptr, tu_count, gid);

            let (lbl_is_bound, lbl_not_bound, lbl_store) =
                (b.alloc_id(), b.alloc_id(), b.alloc_id());
            b.emit_op(OP_SELECTION_MERGE, &[lbl_store, 0]);
            b.emit_op(
                OP_BRANCH_CONDITIONAL,
                &[is_boundary, lbl_is_bound, lbl_not_bound],
            );

            b.emit_op(OP_LABEL, &[lbl_is_bound]);
            let bound_endo = b.const_u64(LexEndo16::tu_boundary_reset().0);
            b.emit_op(OP_BRANCH, &[lbl_store]);

            b.emit_op(OP_LABEL, &[lbl_not_bound]);
            let num_raw_idx = b.emit_res(OP_IADD, b.ty_u32, &[tu_count, c1]);
            let num_raw_spans = b.emit_u32_psb_load(&u32_psb, meta_ptr, num_raw_idx);
            let has_raw_spans = b.emit_res(OP_UGREATER_THAN, b.ty_bool, &[num_raw_spans, c0]);

            let (lbl_raw_pre, lbl_no_raw, lbl_after_raw) =
                (b.alloc_id(), b.alloc_id(), b.alloc_id());
            b.emit_op(OP_SELECTION_MERGE, &[lbl_after_raw, 0]);
            b.emit_op(
                OP_BRANCH_CONDITIONAL,
                &[has_raw_spans, lbl_raw_pre, lbl_no_raw],
            );

            b.emit_op(OP_LABEL, &[lbl_no_raw]);
            let c_false = b.const_bool(false);
            let c_zero64 = b.const_u64(0);
            b.emit_op(OP_BRANCH, &[lbl_after_raw]);

            // Binary search raw_spans[0..num_raw_spans] for smallest m with close_m >= gid.
            b.emit_op(OP_LABEL, &[lbl_raw_pre]);
            let raw_base = b.emit_res(OP_IADD, b.ty_u32, &[tu_count, c2]);
            let (lbl_rhdr, lbl_rbody, lbl_rcont, lbl_rexit) =
                (b.alloc_id(), b.alloc_id(), b.alloc_id(), b.alloc_id());
            b.emit_op(OP_BRANCH, &[lbl_rhdr]);

            b.emit_op(OP_LABEL, &[lbl_rhdr]);
            let rlo_id = b.alloc_id();
            let rhi_id = b.alloc_id();
            let rlo_next = b.alloc_id();
            let rhi_next = b.alloc_id();
            push_inst(
                &mut b.functions,
                OP_PHI,
                &[b.ty_u32, rlo_id, c0, lbl_raw_pre, rlo_next, lbl_rcont],
            );
            push_inst(
                &mut b.functions,
                OP_PHI,
                &[
                    b.ty_u32,
                    rhi_id,
                    num_raw_spans,
                    lbl_raw_pre,
                    rhi_next,
                    lbl_rcont,
                ],
            );
            let rkeep = b.emit_res(OP_ULESS_THAN, b.ty_bool, &[rlo_id, rhi_id]);
            b.emit_op(OP_LOOP_MERGE, &[lbl_rexit, lbl_rcont, 0]);
            b.emit_op(OP_BRANCH_CONDITIONAL, &[rkeep, lbl_rbody, lbl_rexit]);

            b.emit_op(OP_LABEL, &[lbl_rbody]);
            let rdiff = b.emit_res(OP_ISUB, b.ty_u32, &[rhi_id, rlo_id]);
            let rhalf = b.emit_res(OP_SHIFT_RIGHT_LOGICAL, b.ty_u32, &[rdiff, c1]);
            let rmid = b.emit_res(OP_IADD, b.ty_u32, &[rlo_id, rhalf]);
            let rmid2 = b.emit_res(OP_SHIFT_LEFT_LOGICAL, b.ty_u32, &[rmid, c1]);
            let rmid_off = b.emit_res(OP_IADD, b.ty_u32, &[raw_base, rmid2]);
            let close_off = b.emit_res(OP_IADD, b.ty_u32, &[rmid_off, c1]);
            let close_mid = b.emit_u32_psb_load(&u32_psb, meta_ptr, close_off);
            let close_lt = b.emit_res(OP_ULESS_THAN, b.ty_bool, &[close_mid, gid]);
            let rmid_p1 = b.emit_res(OP_IADD, b.ty_u32, &[rmid, c1]);
            push_inst(
                &mut b.functions,
                OP_SELECT,
                &[b.ty_u32, rlo_next, close_lt, rmid_p1, rlo_id],
            );
            push_inst(
                &mut b.functions,
                OP_SELECT,
                &[b.ty_u32, rhi_next, close_lt, rhi_id, rmid],
            );
            b.emit_op(OP_BRANCH, &[lbl_rcont]);

            b.emit_op(OP_LABEL, &[lbl_rcont]);
            b.emit_op(OP_BRANCH, &[lbl_rhdr]);

            b.emit_op(OP_LABEL, &[lbl_rexit]);
            let lo_valid = b.emit_res(OP_ULESS_THAN, b.ty_bool, &[rlo_id, num_raw_spans]);
            let safe_rlo = b.emit_res(OP_SELECT, b.ty_u32, &[lo_valid, rlo_id, c0]);
            let sr2 = b.emit_res(OP_SHIFT_LEFT_LOGICAL, b.ty_u32, &[safe_rlo, c1]);
            let open_idx = b.emit_res(OP_IADD, b.ty_u32, &[raw_base, sr2]);
            let close_idx = b.emit_res(OP_IADD, b.ty_u32, &[open_idx, c1]);
            let open_lo = b.emit_u32_psb_load(&u32_psb, meta_ptr, open_idx);
            let close_lo = b.emit_u32_psb_load(&u32_psb, meta_ptr, close_idx);
            let ge_open = b.emit_res(OP_UGREATER_THAN_EQUAL, b.ty_bool, &[gid, open_lo]);
            let le_close = b.emit_res(OP_ULESS_THAN_EQUAL, b.ty_bool, &[gid, close_lo]);
            let in_bounds_span = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[ge_open, le_close]);
            let in_span = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[lo_valid, in_bounds_span]);
            let is_close = b.emit_res(OP_IEQUAL, b.ty_bool, &[gid, close_lo]);
            let c_const_code = b.const_u64(LexEndo16::constant(lex_state::CODE).0);
            let c_const_str = b.const_u64(LexEndo16::constant(lex_state::STR).0);
            let span_endo =
                b.emit_res(OP_SELECT, b.ty_u64, &[is_close, c_const_code, c_const_str]);
            b.emit_op(OP_BRANCH, &[lbl_after_raw]);

            b.emit_op(OP_LABEL, &[lbl_after_raw]);
            let in_raw_phi = b.emit_res(
                OP_PHI,
                b.ty_bool,
                &[c_false, lbl_no_raw, in_span, lbl_rexit],
            );
            let raw_endo_phi = b.emit_res(
                OP_PHI,
                b.ty_u64,
                &[c_zero64, lbl_no_raw, span_endo, lbl_rexit],
            );

            let (lbl_use_raw, lbl_normal_byte, lbl_not_bound_done) =
                (b.alloc_id(), b.alloc_id(), b.alloc_id());
            b.emit_op(OP_SELECTION_MERGE, &[lbl_not_bound_done, 0]);
            b.emit_op(
                OP_BRANCH_CONDITIONAL,
                &[in_raw_phi, lbl_use_raw, lbl_normal_byte],
            );

            b.emit_op(OP_LABEL, &[lbl_use_raw]);
            b.emit_op(OP_BRANCH, &[lbl_not_bound_done]);

            b.emit_op(OP_LABEL, &[lbl_normal_byte]);
            let cur_b = b.emit_raw_byte_load(&u32_psb, raw_ptr, gid);
            let c_bslash = b.const_u32(b'\\' as u32);
            let c_lf = b.const_u32(b'\n' as u32);
            let c_cr = b.const_u32(b'\r' as u32);

            let off_in_tu = b.emit_res(OP_ISUB, b.ty_u32, &[gid, tu_start]);
            let has_p1 = b.emit_res(OP_UGREATER_THAN_EQUAL, b.ty_bool, &[off_in_tu, c1]);
            let has_p2 = b.emit_res(OP_UGREATER_THAN_EQUAL, b.ty_bool, &[off_in_tu, c2]);
            let gid_m1_raw = b.emit_res(OP_ISUB, b.ty_u32, &[gid, c1]);
            let gid_m2_raw = b.emit_res(OP_ISUB, b.ty_u32, &[gid, c2]);
            let safe_m1 = b.emit_res(OP_SELECT, b.ty_u32, &[has_p1, gid_m1_raw, gid]);
            let safe_m2 = b.emit_res(OP_SELECT, b.ty_u32, &[has_p2, gid_m2_raw, gid]);
            let b_m1 = b.emit_raw_byte_load(&u32_psb, raw_ptr, safe_m1);
            let b_m2 = b.emit_raw_byte_load(&u32_psb, raw_ptr, safe_m2);

            let rem_in_tu = b.emit_res(OP_ISUB, b.ty_u32, &[tu_end, gid]);
            let has_n1 = b.emit_res(OP_UGREATER_THAN, b.ty_bool, &[rem_in_tu, c1]);
            let has_n2 = b.emit_res(OP_UGREATER_THAN, b.ty_bool, &[rem_in_tu, c2]);
            let gid_p1_raw = b.emit_res(OP_IADD, b.ty_u32, &[gid, c1]);
            let gid_p2_raw = b.emit_res(OP_IADD, b.ty_u32, &[gid, c2]);
            let safe_p1 = b.emit_res(OP_SELECT, b.ty_u32, &[has_n1, gid_p1_raw, gid]);
            let safe_p2 = b.emit_res(OP_SELECT, b.ty_u32, &[has_n2, gid_p2_raw, gid]);
            let b_p1 = b.emit_raw_byte_load(&u32_psb, raw_ptr, safe_p1);
            let b_p2 = b.emit_raw_byte_load(&u32_psb, raw_ptr, safe_p2);

            let cur_is_bs = b.emit_res(OP_IEQUAL, b.ty_bool, &[cur_b, c_bslash]);
            let cur_is_lf = b.emit_res(OP_IEQUAL, b.ty_bool, &[cur_b, c_lf]);
            let cur_is_cr = b.emit_res(OP_IEQUAL, b.ty_bool, &[cur_b, c_cr]);
            let p1_is_lf = b.emit_res(OP_IEQUAL, b.ty_bool, &[b_p1, c_lf]);
            let p1_is_cr = b.emit_res(OP_IEQUAL, b.ty_bool, &[b_p1, c_cr]);
            let p2_is_lf = b.emit_res(OP_IEQUAL, b.ty_bool, &[b_p2, c_lf]);
            let m1_is_bs = b.emit_res(OP_IEQUAL, b.ty_bool, &[b_m1, c_bslash]);
            let m1_is_cr = b.emit_res(OP_IEQUAL, b.ty_bool, &[b_m1, c_cr]);
            let m2_is_bs = b.emit_res(OP_IEQUAL, b.ty_bool, &[b_m2, c_bslash]);

            // sp0_lf = cur == '\\' && has_n1 && p1 == '\n'
            let t1 = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[cur_is_bs, has_n1]);
            let sp0_lf = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[t1, p1_is_lf]);
            // sp0_crlf = cur == '\\' && has_n2 && p1 == '\r' && p2 == '\n'
            let t2 = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[cur_is_bs, has_n2]);
            let t3 = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[p1_is_cr, p2_is_lf]);
            let sp0_crlf = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[t2, t3]);
            // sp1_lf = has_p1 && m1 == '\\' && cur == '\n'
            let t4 = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[has_p1, m1_is_bs]);
            let sp1_lf = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[t4, cur_is_lf]);
            // sp1_crlf = has_p1 && has_n1 && m1 == '\\' && cur == '\r' && p1 == '\n'
            let t5 = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[t4, has_n1]);
            let t6 = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[cur_is_cr, p1_is_lf]);
            let sp1_crlf = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[t5, t6]);
            // sp2_crlf = has_p2 && m2 == '\\' && m1 == '\r' && cur == '\n'
            let t7 = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[has_p2, m2_is_bs]);
            let t8 = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[m1_is_cr, cur_is_lf]);
            let sp2_crlf = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[t7, t8]);

            let o1 = b.emit_res(OP_LOGICAL_OR, b.ty_bool, &[sp0_lf, sp0_crlf]);
            let o2 = b.emit_res(OP_LOGICAL_OR, b.ty_bool, &[sp1_lf, sp1_crlf]);
            let o3 = b.emit_res(OP_LOGICAL_OR, b.ty_bool, &[o1, o2]);
            let is_spliced = b.emit_res(OP_LOGICAL_OR, b.ty_bool, &[o3, sp2_crlf]);

            let (lbl_spliced, lbl_unspliced, lbl_byte_done) =
                (b.alloc_id(), b.alloc_id(), b.alloc_id());
            b.emit_op(OP_SELECTION_MERGE, &[lbl_byte_done, 0]);
            b.emit_op(
                OP_BRANCH_CONDITIONAL,
                &[is_spliced, lbl_spliced, lbl_unspliced],
            );

            b.emit_op(OP_LABEL, &[lbl_spliced]);
            let id_endo = b.const_u64(LexEndo16::IDENTITY.0);
            b.emit_op(OP_BRANCH, &[lbl_byte_done]);

            b.emit_op(OP_LABEL, &[lbl_unspliced]);
            let (base_endo, is_alpha) = b.emit_lex_endo16_from_byte(cur_b);
            let need_ud = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[is_alpha, has_p1]);
            let (lbl_ud_pre, lbl_no_ud, lbl_ud_done) = (b.alloc_id(), b.alloc_id(), b.alloc_id());
            b.emit_op(OP_SELECTION_MERGE, &[lbl_ud_done, 0]);
            b.emit_op(OP_BRANCH_CONDITIONAL, &[need_ud, lbl_ud_pre, lbl_no_ud]);

            b.emit_op(OP_LABEL, &[lbl_no_ud]);
            b.emit_op(OP_BRANCH, &[lbl_ud_done]);

            b.emit_op(OP_LABEL, &[lbl_ud_pre]);
            let c_true = b.const_bool(true);
            let c_dquote = b.const_u32(b'"' as u32);
            let c_squote = b.const_u32(b'\'' as u32);
            let (lbl_uhdr, lbl_ubody, lbl_ucont, lbl_uexit) =
                (b.alloc_id(), b.alloc_id(), b.alloc_id(), b.alloc_id());
            b.emit_op(OP_BRANCH, &[lbl_uhdr]);

            b.emit_op(OP_LABEL, &[lbl_uhdr]);
            let ucur_id = b.alloc_id();
            let ukeep_id = b.alloc_id();
            let ufound_id = b.alloc_id();
            let ucur_next = b.alloc_id();
            let ukeep_next = b.alloc_id();
            let ufound_next = b.alloc_id();
            push_inst(
                &mut b.functions,
                OP_PHI,
                &[b.ty_u32, ucur_id, gid, lbl_ud_pre, ucur_next, lbl_ucont],
            );
            push_inst(
                &mut b.functions,
                OP_PHI,
                &[
                    b.ty_bool,
                    ukeep_id,
                    c_true,
                    lbl_ud_pre,
                    ukeep_next,
                    lbl_ucont,
                ],
            );
            push_inst(
                &mut b.functions,
                OP_PHI,
                &[
                    b.ty_bool,
                    ufound_id,
                    c_false,
                    lbl_ud_pre,
                    ufound_next,
                    lbl_ucont,
                ],
            );
            let still_gt = b.emit_res(OP_UGREATER_THAN, b.ty_bool, &[ucur_id, tu_start]);
            let ugo = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[ukeep_id, still_gt]);
            b.emit_op(OP_LOOP_MERGE, &[lbl_uexit, lbl_ucont, 0]);
            b.emit_op(OP_BRANCH_CONDITIONAL, &[ugo, lbl_ubody, lbl_uexit]);

            b.emit_op(OP_LABEL, &[lbl_ubody]);
            let u_m1 = b.emit_res(OP_ISUB, b.ty_u32, &[ucur_id, c1]);
            let ub1 = b.emit_raw_byte_load(&u32_psb, raw_ptr, u_m1);
            let urem = b.emit_res(OP_ISUB, b.ty_u32, &[ucur_id, tu_start]);
            let uge2 = b.emit_res(OP_UGREATER_THAN_EQUAL, b.ty_bool, &[urem, c2]);
            let uge3 = b.emit_res(OP_UGREATER_THAN_EQUAL, b.ty_bool, &[urem, c3]);
            let u_m2_raw = b.emit_res(OP_ISUB, b.ty_u32, &[ucur_id, c2]);
            let u_m3_raw = b.emit_res(OP_ISUB, b.ty_u32, &[ucur_id, c3]);
            let usafe_m2 = b.emit_res(OP_SELECT, b.ty_u32, &[uge2, u_m2_raw, u_m1]);
            let usafe_m3 = b.emit_res(OP_SELECT, b.ty_u32, &[uge3, u_m3_raw, u_m1]);
            let ub2 = b.emit_raw_byte_load(&u32_psb, raw_ptr, usafe_m2);
            let ub3 = b.emit_raw_byte_load(&u32_psb, raw_ptr, usafe_m3);

            let ub1_lf = b.emit_res(OP_IEQUAL, b.ty_bool, &[ub1, c_lf]);
            let ub2_bs = b.emit_res(OP_IEQUAL, b.ty_bool, &[ub2, c_bslash]);
            let ub2_cr = b.emit_res(OP_IEQUAL, b.ty_bool, &[ub2, c_cr]);
            let ub3_bs = b.emit_res(OP_IEQUAL, b.ty_bool, &[ub3, c_bslash]);

            let ulf_1 = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[ub1_lf, uge2]);
            let is_lf_sp = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[ulf_1, ub2_bs]);
            let ucrlf_1 = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[ub1_lf, uge3]);
            let ucrlf_2 = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[ub3_bs, ub2_cr]);
            let is_crlf_sp = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[ucrlf_1, ucrlf_2]);
            let any_sp = b.emit_res(OP_LOGICAL_OR, b.ty_bool, &[is_lf_sp, is_crlf_sp]);

            let step_lf = b.emit_res(OP_SELECT, b.ty_u32, &[is_lf_sp, c2, c0]);
            let ustep = b.emit_res(OP_SELECT, b.ty_u32, &[is_crlf_sp, c3, step_lf]);
            push_inst(
                &mut b.functions,
                OP_ISUB,
                &[b.ty_u32, ucur_next, ucur_id, ustep],
            );
            // Copy `any_sp` into `ukeep_next` via LogicalOr with false so ID matches pre-allocated phi operand.
            push_inst(
                &mut b.functions,
                OP_LOGICAL_OR,
                &[b.ty_bool, ukeep_next, any_sp, c_false],
            );

            let not_sp = b.emit_res(OP_LOGICAL_NOT, b.ty_bool, &[any_sp]);
            let is_dq = b.emit_res(OP_IEQUAL, b.ty_bool, &[ub1, c_dquote]);
            let is_sq = b.emit_res(OP_IEQUAL, b.ty_bool, &[ub1, c_squote]);
            let is_q = b.emit_res(OP_LOGICAL_OR, b.ty_bool, &[is_dq, is_sq]);
            push_inst(
                &mut b.functions,
                OP_LOGICAL_AND,
                &[b.ty_bool, ufound_next, not_sp, is_q],
            );
            b.emit_op(OP_BRANCH, &[lbl_ucont]);

            b.emit_op(OP_LABEL, &[lbl_ucont]);
            b.emit_op(OP_BRANCH, &[lbl_uhdr]);

            b.emit_op(OP_LABEL, &[lbl_uexit]);
            let c_clear_nib0 = b.const_u64(!0xFu64);
            let c_ident_nib0 = b.const_u64(lex_state::IDENT as u64);
            let cleared = b.emit_res(OP_BITWISE_AND, b.ty_u64, &[base_endo, c_clear_nib0]);
            let overridden = b.emit_res(OP_BITWISE_OR, b.ty_u64, &[cleared, c_ident_nib0]);
            let after_ud = b.emit_res(OP_SELECT, b.ty_u64, &[ufound_id, overridden, base_endo]);
            b.emit_op(OP_BRANCH, &[lbl_ud_done]);

            b.emit_op(OP_LABEL, &[lbl_ud_done]);
            let unspliced_endo = b.emit_res(
                OP_PHI,
                b.ty_u64,
                &[base_endo, lbl_no_ud, after_ud, lbl_uexit],
            );
            b.emit_op(OP_BRANCH, &[lbl_byte_done]);

            b.emit_op(OP_LABEL, &[lbl_byte_done]);
            let normal_endo = b.emit_res(
                OP_PHI,
                b.ty_u64,
                &[id_endo, lbl_spliced, unspliced_endo, lbl_ud_done],
            );
            b.emit_op(OP_BRANCH, &[lbl_not_bound_done]);

            b.emit_op(OP_LABEL, &[lbl_not_bound_done]);
            let nb_endo = b.emit_res(
                OP_PHI,
                b.ty_u64,
                &[raw_endo_phi, lbl_use_raw, normal_endo, lbl_byte_done],
            );
            b.emit_op(OP_BRANCH, &[lbl_store]);

            b.emit_op(OP_LABEL, &[lbl_store]);
            let final_endo = b.emit_res(
                OP_PHI,
                b.ty_u64,
                &[bound_endo, lbl_is_bound, nb_endo, lbl_not_bound_done],
            );
            b.emit_psb_store(lex_ml, lex_ptr, gid, &SpvVal(vec![final_endo]));
            b.emit_op(OP_BRANCH, &[lbl_done]);

            b.emit_op(OP_LABEL, &[lbl_done]);
            b.emit_op(OP_RETURN, &[]);
        }

        FusedFrontendStage::BridgeStatesDyckHash => {
            let lex_ml = lex_ml.as_ref().unwrap();
            let dyck_ml = dyck_ml.as_ref().unwrap();
            let hash_ml = hash_ml.as_ref().unwrap();
            let (sh_var, sh_ptr_elem) = shared_states.unwrap();

            let lim_m1 = b.emit_res(OP_ISUB, b.ty_u32, &[n_flat, c1]);
            let max_wgid = b.emit_res(OP_SHIFT_RIGHT_LOGICAL, b.ty_u32, &[lim_m1, c8]);
            let wg_valid = b.emit_res(OP_ULESS_THAN_EQUAL, b.ty_bool, &[flat_wgid, max_wgid]);
            let tile_base = b.emit_res(OP_SHIFT_LEFT_LOGICAL, b.ty_u32, &[flat_wgid, c8]);
            let gid = b.emit_res(OP_IADD, b.ty_u32, &[tile_base, lid]);
            let gid_lt = b.emit_res(OP_ULESS_THAN, b.ty_bool, &[gid, n_flat]);
            let in_bounds = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[wg_valid, gid_lt]);

            let lane_stride = b.emit_res(OP_IADD, b.ty_u32, &[n_flat, c1]);
            let lane2_base = b.emit_res(OP_SHIFT_LEFT_LOGICAL, b.ty_u32, &[lane_stride, c1]);

            let (lbl_active, lbl_inactive, lbl_pack_sync) =
                (b.alloc_id(), b.alloc_id(), b.alloc_id());
            b.emit_op(OP_SELECTION_MERGE, &[lbl_pack_sync, 0]);
            b.emit_op(
                OP_BRANCH_CONDITIONAL,
                &[in_bounds, lbl_active, lbl_inactive],
            );

            b.emit_op(OP_LABEL, &[lbl_inactive]);
            b.emit_op(OP_BRANCH, &[lbl_pack_sync]);

            b.emit_op(OP_LABEL, &[lbl_active]);
            let is_gid0 = b.emit_res(OP_IEQUAL, b.ty_bool, &[gid, c0]);
            let (lbl_gid0, lbl_after_gid0) = (b.alloc_id(), b.alloc_id());
            b.emit_op(OP_SELECTION_MERGE, &[lbl_after_gid0, 0]);
            b.emit_op(OP_BRANCH_CONDITIONAL, &[is_gid0, lbl_gid0, lbl_after_gid0]);

            b.emit_op(OP_LABEL, &[lbl_gid0]);
            let hash_id = b.identity_val(MonoidKind::PolyHashEndo64);
            b.emit_psb_store(hash_ml, hash_or_sum_ptr, c0, &hash_id);
            let lane_drain = SpvVal(vec![total_bytes, c0]);
            b.emit_psb_store(dyck_ml, dyck_ptr, n_flat, &lane_drain);
            let drain1_idx = b.emit_res(OP_ISUB, b.ty_u32, &[lane2_base, c1]);
            b.emit_psb_store(dyck_ml, dyck_ptr, drain1_idx, &lane_drain);
            b.emit_op(OP_BRANCH, &[lbl_after_gid0]);

            b.emit_op(OP_LABEL, &[lbl_after_gid0]);
            let (_lbl_tu_exit, tu_idx, tu_start, tu_end, is_boundary) =
                b.emit_bsearch_tu(&u32_psb, lbl_after_gid0, meta_ptr, tu_count, gid);

            let scanned_lex = b.emit_psb_load(lex_ml, lex_ptr, gid).0[0];
            let c_mask_f64 = b.const_u64(0xF);
            let st64 = b.emit_res(OP_BITWISE_AND, b.ty_u64, &[scanned_lex, c_mask_f64]);
            let st = b.emit_res(OP_UCONVERT, b.ty_u32, &[st64]);

            let lane1_idx = b.emit_res(OP_IADD, b.ty_u32, &[lane_stride, gid]);
            let lane2_idx = b.emit_res(OP_IADD, b.ty_u32, &[lane2_base, gid]);

            let (lbl_bound, lbl_phys, lbl_active_done) =
                (b.alloc_id(), b.alloc_id(), b.alloc_id());
            b.emit_op(OP_SELECTION_MERGE, &[lbl_active_done, 0]);
            b.emit_op(OP_BRANCH_CONDITIONAL, &[is_boundary, lbl_bound, lbl_phys]);

            b.emit_op(OP_LABEL, &[lbl_bound]);
            let tu_len = b.emit_res(OP_ISUB, b.ty_u32, &[tu_end, tu_start]);
            let tu_drain = SpvVal(vec![tu_len, c0]);
            b.emit_psb_store(dyck_ml, dyck_ptr, gid, &tu_drain);
            b.emit_psb_store(dyck_ml, dyck_ptr, lane1_idx, &tu_drain);
            b.emit_psb_store(dyck_ml, dyck_ptr, lane2_idx, &tu_drain);
            b.emit_op(OP_BRANCH, &[lbl_active_done]);

            b.emit_op(OP_LABEL, &[lbl_phys]);
            let raw_b = b.emit_raw_byte_load(&u32_psb, raw_ptr, gid);
            let concat_idx = b.emit_res(OP_ISUB, b.ty_u32, &[gid, tu_idx]);
            let hash_slot = b.emit_res(OP_IADD, b.ty_u32, &[concat_idx, c1]);
            let b64 = b.emit_res(OP_UCONVERT, b.ty_u64, &[raw_b]);
            let c1_64 = b.const_u64(1);
            let hash_val = b.emit_res(OP_IADD, b.ty_u64, &[b64, c1_64]);
            let c_base = b.const_u64(PolyHashEndo64::DEFAULT_BASE);
            b.emit_psb_store(
                hash_ml,
                hash_or_sum_ptr,
                hash_slot,
                &SpvVal(vec![c_base, hash_val]),
            );

            let is_code = b.emit_res(OP_IEQUAL, b.ty_bool, &[st, c0]);
            for (open_ch, close_ch, dst_idx) in [
                (b'{', b'}', gid),
                (b'(', b')', lane1_idx),
                (b'[', b']', lane2_idx),
            ] {
                let c_open = b.const_u32(open_ch as u32);
                let c_close = b.const_u32(close_ch as u32);
                let eq_o = b.emit_res(OP_IEQUAL, b.ty_bool, &[raw_b, c_open]);
                let eq_c = b.emit_res(OP_IEQUAL, b.ty_bool, &[raw_b, c_close]);
                let code_o = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[is_code, eq_o]);
                let code_c = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[is_code, eq_c]);
                let opens = b.emit_res(OP_SELECT, b.ty_u32, &[code_o, c1, c0]);
                let closes = b.emit_res(OP_SELECT, b.ty_u32, &[code_c, c1, c0]);
                b.emit_psb_store(dyck_ml, dyck_ptr, dst_idx, &SpvVal(vec![closes, opens]));
            }
            b.emit_op(OP_BRANCH, &[lbl_active_done]);

            b.emit_op(OP_LABEL, &[lbl_active_done]);
            let st_active = b.emit_res(OP_PHI, b.ty_u32, &[c0, lbl_bound, st, lbl_phys]);
            b.emit_op(OP_BRANCH, &[lbl_pack_sync]);

            // Uniform workgroup barrier + 4-byte -> u32 packed state write into `states_ptr`.
            b.emit_op(OP_LABEL, &[lbl_pack_sync]);
            let st_for_wg = b.emit_res(
                OP_PHI,
                b.ty_u32,
                &[c0, lbl_inactive, st_active, lbl_active_done],
            );
            let sh_lid_ptr = b.emit_res(OP_ACCESS_CHAIN, sh_ptr_elem, &[sh_var, lid]);
            b.emit_op(OP_STORE, &[sh_lid_ptr, st_for_wg]);
            b.emit_barrier_workgroup();

            let c64 = b.const_u32(64);
            let c16 = b.const_u32(16);
            let c24 = b.const_u32(24);
            let lid_lt_64 = b.emit_res(OP_ULESS_THAN, b.ty_bool, &[lid, c64]);
            let lid4 = b.emit_res(OP_SHIFT_LEFT_LOGICAL, b.ty_u32, &[lid, c2]);
            let byte_base = b.emit_res(OP_IADD, b.ty_u32, &[tile_base, lid4]);
            let word_in_bounds = b.emit_res(OP_ULESS_THAN, b.ty_bool, &[byte_base, n_flat]);
            let ok1 = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[wg_valid, lid_lt_64]);
            let do_pack = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[ok1, word_in_bounds]);

            let (lbl_pack_store, lbl_done) = (b.alloc_id(), b.alloc_id());
            b.emit_op(OP_SELECTION_MERGE, &[lbl_done, 0]);
            b.emit_op(OP_BRANCH_CONDITIONAL, &[do_pack, lbl_pack_store, lbl_done]);

            b.emit_op(OP_LABEL, &[lbl_pack_store]);
            let idx1 = b.emit_res(OP_IADD, b.ty_u32, &[lid4, c1]);
            let idx2 = b.emit_res(OP_IADD, b.ty_u32, &[lid4, c2]);
            let idx3 = b.emit_res(OP_IADD, b.ty_u32, &[lid4, c3]);
            let p0 = b.emit_res(OP_ACCESS_CHAIN, sh_ptr_elem, &[sh_var, lid4]);
            let p1 = b.emit_res(OP_ACCESS_CHAIN, sh_ptr_elem, &[sh_var, idx1]);
            let p2 = b.emit_res(OP_ACCESS_CHAIN, sh_ptr_elem, &[sh_var, idx2]);
            let p3 = b.emit_res(OP_ACCESS_CHAIN, sh_ptr_elem, &[sh_var, idx3]);
            let s0 = b.emit_res(OP_LOAD, b.ty_u32, &[p0]);
            let s1 = b.emit_res(OP_LOAD, b.ty_u32, &[p1]);
            let s2 = b.emit_res(OP_LOAD, b.ty_u32, &[p2]);
            let s3 = b.emit_res(OP_LOAD, b.ty_u32, &[p3]);
            let s1_sh = b.emit_res(OP_SHIFT_LEFT_LOGICAL, b.ty_u32, &[s1, c8]);
            let s2_sh = b.emit_res(OP_SHIFT_LEFT_LOGICAL, b.ty_u32, &[s2, c16]);
            let s3_sh = b.emit_res(OP_SHIFT_LEFT_LOGICAL, b.ty_u32, &[s3, c24]);
            let w01 = b.emit_res(OP_BITWISE_OR, b.ty_u32, &[s0, s1_sh]);
            let w23 = b.emit_res(OP_BITWISE_OR, b.ty_u32, &[s2_sh, s3_sh]);
            let packed = b.emit_res(OP_BITWISE_OR, b.ty_u32, &[w01, w23]);
            let word_idx = b.emit_res(OP_SHIFT_RIGHT_LOGICAL, b.ty_u32, &[byte_base, c2]);
            let rem_bytes = b.emit_res(OP_ISUB, b.ty_u32, &[n_flat, byte_base]);
            let is_partial = b.emit_res(OP_ULESS_THAN, b.ty_bool, &[rem_bytes, c4]);
            let (lbl_tail_rmw, lbl_word_write) = (b.alloc_id(), b.alloc_id());
            b.emit_op(OP_SELECTION_MERGE, &[lbl_word_write, 0]);
            b.emit_op(
                OP_BRANCH_CONDITIONAL,
                &[is_partial, lbl_tail_rmw, lbl_word_write],
            );

            b.emit_op(OP_LABEL, &[lbl_tail_rmw]);
            let rem_bits = b.emit_res(OP_SHIFT_LEFT_LOGICAL, b.ty_u32, &[rem_bytes, c3]);
            let one_sh = b.emit_res(OP_SHIFT_LEFT_LOGICAL, b.ty_u32, &[c1, rem_bits]);
            let low_mask = b.emit_res(OP_ISUB, b.ty_u32, &[one_sh, c1]);
            let high_mask = b.emit_res(OP_NOT, b.ty_u32, &[low_mask]);
            let prev_word = b.emit_u32_psb_load(&u32_psb, states_ptr, word_idx);
            let kept_hi = b.emit_res(OP_BITWISE_AND, b.ty_u32, &[prev_word, high_mask]);
            let masked_lo = b.emit_res(OP_BITWISE_AND, b.ty_u32, &[packed, low_mask]);
            let merged_word = b.emit_res(OP_BITWISE_OR, b.ty_u32, &[kept_hi, masked_lo]);
            b.emit_op(OP_BRANCH, &[lbl_word_write]);

            b.emit_op(OP_LABEL, &[lbl_word_write]);
            let to_store = b.emit_res(
                OP_PHI,
                b.ty_u32,
                &[packed, lbl_pack_store, merged_word, lbl_tail_rmw],
            );
            b.emit_u32_psb_store(&u32_psb, states_ptr, word_idx, to_store);
            b.emit_op(OP_BRANCH, &[lbl_done]);

            b.emit_op(OP_LABEL, &[lbl_done]);
            b.emit_op(OP_RETURN, &[]);
        }

        FusedFrontendStage::SummarizeDyck => {
            let dyck_ml = dyck_ml.as_ref().unwrap();
            let n3 = b.emit_res(OP_IMUL, b.ty_u32, &[n_flat, c3]);
            let (in_bounds, tid) = b.emit_2d_bounds_check(flat_wgid, lid, n3);

            let (lbl_active, lbl_done) = (b.alloc_id(), b.alloc_id());
            b.emit_op(OP_SELECTION_MERGE, &[lbl_done, 0]);
            b.emit_op(OP_BRANCH_CONDITIONAL, &[in_bounds, lbl_active, lbl_done]);

            b.emit_op(OP_LABEL, &[lbl_active]);
            let n2 = b.emit_res(OP_IADD, b.ty_u32, &[n_flat, n_flat]);
            let ge_n2 = b.emit_res(OP_UGREATER_THAN_EQUAL, b.ty_bool, &[tid, n2]);
            let ge_n1 = b.emit_res(OP_UGREATER_THAN_EQUAL, b.ty_bool, &[tid, n_flat]);
            let lane_01 = b.emit_res(OP_SELECT, b.ty_u32, &[ge_n1, c1, c0]);
            let lane = b.emit_res(OP_SELECT, b.ty_u32, &[ge_n2, c2, lane_01]);
            let sub_01 = b.emit_res(OP_SELECT, b.ty_u32, &[ge_n1, n_flat, c0]);
            let sub = b.emit_res(OP_SELECT, b.ty_u32, &[ge_n2, n2, sub_01]);
            let idx = b.emit_res(OP_ISUB, b.ty_u32, &[tid, sub]);

            let (_lbl_tu_exit, tu_idx, tu_start, tu_end, is_boundary) =
                b.emit_bsearch_tu(&u32_psb, lbl_active, meta_ptr, tu_count, idx);

            let not_bound = b.emit_res(OP_LOGICAL_NOT, b.ty_bool, &[is_boundary]);
            let (lbl_body, lbl_after_body) = (b.alloc_id(), b.alloc_id());
            b.emit_op(OP_SELECTION_MERGE, &[lbl_after_body, 0]);
            b.emit_op(OP_BRANCH_CONDITIONAL, &[not_bound, lbl_body, lbl_after_body]);

            b.emit_op(OP_LABEL, &[lbl_body]);
            let lane_stride = b.emit_res(OP_IADD, b.ty_u32, &[n_flat, c1]);
            let lane_base = b.emit_res(OP_IMUL, b.ty_u32, &[lane, lane_stride]);
            let dyck_idx = b.emit_res(OP_IADD, b.ty_u32, &[lane_base, idx]);
            let p_val = b.emit_psb_load(dyck_ml, dyck_ptr, dyck_idx);
            let (p_closes, p_opens) = (p_val.0[0], p_val.0[1]);

            let tu3 = b.emit_res(OP_IMUL, b.ty_u32, &[tu_idx, c3]);
            let tu_lane = b.emit_res(OP_IADD, b.ty_u32, &[tu3, lane]);
            let sum_base = b.emit_res(OP_SHIFT_LEFT_LOGICAL, b.ty_u32, &[tu_lane, c2]);

            let opens_gt_0 = b.emit_res(OP_UGREATER_THAN, b.ty_bool, &[p_opens, c0]);
            let (lbl_do_max, lbl_after_max) = (b.alloc_id(), b.alloc_id());
            b.emit_op(OP_SELECTION_MERGE, &[lbl_after_max, 0]);
            b.emit_op(
                OP_BRANCH_CONDITIONAL,
                &[opens_gt_0, lbl_do_max, lbl_after_max],
            );

            b.emit_op(OP_LABEL, &[lbl_do_max]);
            let max_idx = b.emit_res(OP_IADD, b.ty_u32, &[sum_base, c2]);
            let max_ptr = b.emit_u32_psb_ptr(&u32_psb, hash_or_sum_ptr, max_idx);
            let scope_dev = b.const_u32(SCOPE_DEVICE);
            let sem_rel = b.const_u32(SEM_RELAXED);
            let _ = b.emit_res(
                OP_ATOMIC_UMAX,
                b.ty_u32,
                &[max_ptr, scope_dev, sem_rel, p_opens],
            );
            b.emit_op(OP_BRANCH, &[lbl_after_max]);

            b.emit_op(OP_LABEL, &[lbl_after_max]);
            let idx_p1 = b.emit_res(OP_IADD, b.ty_u32, &[idx, c1]);
            let is_last = b.emit_res(OP_IEQUAL, b.ty_bool, &[idx_p1, tu_end]);
            let (lbl_do_tail, lbl_after_tail) = (b.alloc_id(), b.alloc_id());
            b.emit_op(OP_SELECTION_MERGE, &[lbl_after_tail, 0]);
            b.emit_op(OP_BRANCH_CONDITIONAL, &[is_last, lbl_do_tail, lbl_after_tail]);

            b.emit_op(OP_LABEL, &[lbl_do_tail]);
            let tu_flat_start = b.emit_res(OP_IADD, b.ty_u32, &[lane_base, tu_start]);
            let has_prev = b.emit_res(OP_UGREATER_THAN, b.ty_bool, &[tu_flat_start, c0]);
            let (lbl_load_base, lbl_zero_base, lbl_got_base) =
                (b.alloc_id(), b.alloc_id(), b.alloc_id());
            b.emit_op(OP_SELECTION_MERGE, &[lbl_got_base, 0]);
            b.emit_op(
                OP_BRANCH_CONDITIONAL,
                &[has_prev, lbl_load_base, lbl_zero_base],
            );

            b.emit_op(OP_LABEL, &[lbl_load_base]);
            let prev_slot = b.emit_res(OP_ISUB, b.ty_u32, &[tu_flat_start, c1]);
            let b_loaded = b.emit_psb_load(dyck_ml, dyck_ptr, prev_slot);
            b.emit_op(OP_BRANCH, &[lbl_got_base]);

            b.emit_op(OP_LABEL, &[lbl_zero_base]);
            b.emit_op(OP_BRANCH, &[lbl_got_base]);

            b.emit_op(OP_LABEL, &[lbl_got_base]);
            let base_closes = b.emit_res(
                OP_PHI,
                b.ty_u32,
                &[b_loaded.0[0], lbl_load_base, c0, lbl_zero_base],
            );
            let base_opens = b.emit_res(
                OP_PHI,
                b.ty_u32,
                &[b_loaded.0[1], lbl_load_base, c0, lbl_zero_base],
            );
            let unmatched_closes = b.emit_res(OP_ISUB, b.ty_u32, &[p_closes, base_closes]);
            let opens_slot = b.emit_res(OP_IADD, b.ty_u32, &[sum_base, c1]);
            let check_slot = b.emit_res(OP_IADD, b.ty_u32, &[sum_base, c3]);
            b.emit_u32_psb_store(&u32_psb, hash_or_sum_ptr, sum_base, unmatched_closes);
            b.emit_u32_psb_store(&u32_psb, hash_or_sum_ptr, opens_slot, p_opens);
            b.emit_u32_psb_store(&u32_psb, hash_or_sum_ptr, check_slot, base_opens);
            b.emit_op(OP_BRANCH, &[lbl_after_tail]);

            b.emit_op(OP_LABEL, &[lbl_after_tail]);
            b.emit_op(OP_BRANCH, &[lbl_after_body]);

            b.emit_op(OP_LABEL, &[lbl_after_body]);
            b.emit_op(OP_BRANCH, &[lbl_done]);

            b.emit_op(OP_LABEL, &[lbl_done]);
            b.emit_op(OP_RETURN, &[]);
        }
    }

    b.emit_op(OP_FUNCTION_END, &[]);
    b.finish(fn_main, &interface_vars)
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
    fn spirv_val_accepts_all_15_monoid_and_fused_frontend_spirv16_kernels() {
        let have_spirv_val = std::process::Command::new("spirv-val")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success());

        for kind in MonoidKind::ALL {
            for stage in ScanKernelStage::ALL {
                let words = emit_monoid_kernel_spirv(kind, stage);
                assert_eq!(words[0], SPV_MAGIC);
                assert_eq!(words[1], SPV_VERSION_1_6);
                if have_spirv_val {
                    validate_spirv_vulkan14(&words)
                        .unwrap_or_else(|e| panic!("{kind:?}::{stage:?} failed spirv-val: {e}"));
                }
            }
        }

        for stage in FusedFrontendStage::ALL {
            let words = emit_fused_frontend_spirv(stage);
            assert_eq!(words[0], SPV_MAGIC);
            assert_eq!(words[1], SPV_VERSION_1_6);
            if have_spirv_val {
                validate_spirv_vulkan14(&words)
                    .unwrap_or_else(|e| panic!("FusedFrontendStage::{stage:?} failed spirv-val: {e}"));
            }
        }
    }
}
