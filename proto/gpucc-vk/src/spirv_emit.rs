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
const SPV_MAGIC: u32 = 0x0723_0203;
const SPV_VERSION_1_6: u32 = 0x0001_0600;
const SPV_GENERATOR_GPUCC: u32 = 0x0000_0000;

const CAP_SHADER: u32 = 1;
const CAP_INT64: u32 = 11;
const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;

const ADDR_PHYSICAL_STORAGE_BUFFER_64: u32 = 5348;
const MEM_MODEL_GLSL450: u32 = 1;
const EXEC_MODEL_GLCOMPUTE: u32 = 5;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;

const SC_INPUT: u32 = 1;
const SC_WORKGROUP: u32 = 4;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILTIN: u32 = 11;
const DEC_OFFSET: u32 = 35;

const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;

const SCOPE_WORKGROUP: u32 = 2;
const SEM_ACQ_REL_WORKGROUP: u32 = 0x0000_0008 | 0x0000_0100;
const MEM_ACCESS_ALIGNED: u32 = 0x0000_0002;
const GLSL_STD_450_UMIN: u32 = 38;

// Opcodes
const OP_NAME: u16 = 5;
const OP_EXTENSION: u16 = 10;
const OP_EXT_INST_IMPORT: u16 = 11;
const OP_EXT_INST: u16 = 12;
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
const OP_CONSTANT: u16 = 43;
const OP_FUNCTION: u16 = 54;
const OP_FUNCTION_END: u16 = 56;
const OP_VARIABLE: u16 = 59;
const OP_LOAD: u16 = 61;
const OP_STORE: u16 = 62;
const OP_ACCESS_CHAIN: u16 = 65;
const OP_DECORATE: u16 = 71;
const OP_MEMBER_DECORATE: u16 = 72;
const OP_COMPOSITE_CONSTRUCT: u16 = 80;
const OP_COMPOSITE_EXTRACT: u16 = 81;
const OP_UCONVERT: u16 = 113;
const OP_CONVERT_U_TO_PTR: u16 = 120;
const OP_IADD: u16 = 128;
const OP_ISUB: u16 = 130;
const OP_IMUL: u16 = 132;
const OP_LOGICAL_AND: u16 = 167;
const OP_SELECT: u16 = 169;
const OP_INOT_EQUAL: u16 = 171;
const OP_UGREATER_THAN: u16 = 172;
const OP_UGREATER_THAN_EQUAL: u16 = 174;
const OP_ULESS_THAN: u16 = 176;
const OP_ULESS_THAN_EQUAL: u16 = 178;
const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
const OP_BITWISE_OR: u16 = 197;
const OP_BITWISE_AND: u16 = 199;
const OP_NOT: u16 = 200;
const OP_CONTROL_BARRIER: u16 = 224;
const OP_PHI: u16 = 245;
const OP_SELECTION_MERGE: u16 = 247;
const OP_LABEL: u16 = 248;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;

fn push_inst(buf: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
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
struct SpirvBuilder {
    next_id: u32,
    capabilities: Vec<u32>,
    extensions: Vec<u32>,
    ext_inst_imports: Vec<u32>,
    memory_model: Vec<u32>,
    entry_points: Vec<u32>,
    execution_modes: Vec<u32>,
    names: Vec<u32>,
    decorations: Vec<u32>,
    types_consts_globals: Vec<u32>,
    functions: Vec<u32>,

    glsl450_id: Option<u32>,
    ty_void: u32,
    ty_bool: u32,
    ty_u32: u32,
    ty_u64: u32,
    ty_uvec3: u32,
    ty_fn_void: u32,

    u32_consts: BTreeMap<u32, u32>,
    u64_consts: BTreeMap<u64, u32>,
}

/// Generic multi-scalar SSA tuple representing a monoid value in registers (1..=3 scalar SSA IDs).
#[derive(Clone)]
struct SpvVal(Vec<u32>);

/// Unified memory & Structure-of-Arrays shared-memory layout for any `MonoidKind`.
struct MonoidLayout {
    kind: MonoidKind,
    field_tys: Vec<u32>,
    ty_elem_mem: u32,
    ty_ptr_psb_block: u32,
    ty_ptr_psb_elem: u32,
    align_bytes: u32,
    shared_vars: Vec<u32>,
    shared_elem_ptrs: Vec<u32>,
}

impl SpirvBuilder {
    fn new() -> Self {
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
    fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn glsl450(&mut self) -> u32 {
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

    fn name(&mut self, id: u32, label: &str) {
        let mut ops = vec![id];
        ops.extend(encode_spv_str(label));
        push_inst(&mut self.names, OP_NAME, &ops);
    }

    fn decorate(&mut self, target: u32, dec: u32, literals: &[u32]) {
        let mut ops = Vec::with_capacity(2 + literals.len());
        ops.extend_from_slice(&[target, dec]);
        ops.extend_from_slice(literals);
        push_inst(&mut self.decorations, OP_DECORATE, &ops);
    }

    fn member_decorate(&mut self, struct_ty: u32, member: u32, dec: u32, literals: &[u32]) {
        let mut ops = Vec::with_capacity(3 + literals.len());
        ops.extend_from_slice(&[struct_ty, member, dec]);
        ops.extend_from_slice(literals);
        push_inst(&mut self.decorations, OP_MEMBER_DECORATE, &ops);
    }

    fn const_u32(&mut self, val: u32) -> u32 {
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

    fn const_u64(&mut self, val: u64) -> u32 {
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

    fn type_pointer(&mut self, storage_class: u32, pointee: u32) -> u32 {
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_POINTER,
            &[id, storage_class, pointee],
        );
        id
    }

    fn type_struct(&mut self, members: &[u32]) -> u32 {
        let id = self.alloc_id();
        let mut ops = Vec::with_capacity(1 + members.len());
        ops.push(id);
        ops.extend_from_slice(members);
        push_inst(&mut self.types_consts_globals, OP_TYPE_STRUCT, &ops);
        id
    }

    fn type_array(&mut self, elem_ty: u32, len_const_id: u32) -> u32 {
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_ARRAY,
            &[id, elem_ty, len_const_id],
        );
        id
    }

    fn type_runtime_array(&mut self, elem_ty: u32) -> u32 {
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_TYPE_RUNTIME_ARRAY,
            &[id, elem_ty],
        );
        id
    }

    fn global_var(&mut self, ptr_ty: u32, storage_class: u32) -> u32 {
        let id = self.alloc_id();
        push_inst(
            &mut self.types_consts_globals,
            OP_VARIABLE,
            &[ptr_ty, id, storage_class],
        );
        id
    }

    fn emit_op(&mut self, opcode: u16, operands: &[u32]) {
        push_inst(&mut self.functions, opcode, operands);
    }

    fn emit_res(&mut self, opcode: u16, res_ty: u32, operands: &[u32]) -> u32 {
        let id = self.alloc_id();
        let mut all = Vec::with_capacity(2 + operands.len());
        all.extend_from_slice(&[res_ty, id]);
        all.extend_from_slice(operands);
        push_inst(&mut self.functions, opcode, &all);
        id
    }

    fn emit_barrier_workgroup(&mut self) {
        let scope_wg = self.const_u32(SCOPE_WORKGROUP);
        let sem = self.const_u32(SEM_ACQ_REL_WORKGROUP);
        self.emit_op(OP_CONTROL_BARRIER, &[scope_wg, scope_wg, sem]);
    }

    fn setup_monoid_layout(&mut self, kind: MonoidKind, need_shared: bool) -> MonoidLayout {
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

    fn identity_val(&mut self, kind: MonoidKind) -> SpvVal {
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

    fn emit_psb_load(&mut self, ml: &MonoidLayout, base_u64: u32, idx_u32: u32) -> SpvVal {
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

    fn emit_psb_store(&mut self, ml: &MonoidLayout, base_u64: u32, idx_u32: u32, val: &SpvVal) {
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

    fn emit_shared_store(&mut self, ml: &MonoidLayout, idx_u32: u32, val: &SpvVal) {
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

    fn emit_shared_load(&mut self, ml: &MonoidLayout, idx_u32: u32) -> SpvVal {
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

    fn emit_select_val(&mut self, ml: &MonoidLayout, cond: u32, t: &SpvVal, f: &SpvVal) -> SpvVal {
        let fields = ml
            .field_tys
            .iter()
            .zip(t.0.iter().zip(&f.0))
            .map(|(&fty, (&tv, &fv))| self.emit_res(OP_SELECT, fty, &[cond, tv, fv]))
            .collect();
        SpvVal(fields)
    }

    fn emit_phi_val(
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
    fn emit_combine_val(&mut self, kind: MonoidKind, lhs: &SpvVal, rhs: &SpvVal) -> SpvVal {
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
    fn emit_2d_bounds_check(&mut self, flat_wgid: u32, lid: u32, limit: u32) -> (u32, u32) {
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

    fn finish(self, main_fn_id: u32, interface_vars: &[u32]) -> Vec<u32> {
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
