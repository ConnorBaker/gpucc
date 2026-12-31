//! Pure-Rust Direct Binary SPIR-V 1.6 Emitter for Vulkan 1.3/1.4 `PhysicalStorageBuffer64` Compute.
//!
//! Emits zero-descriptor `PushConstant` + `PhysicalStorageBuffer64` compute shaders directly as
//! `Vec<u32>` words without `glslc`, `shaderc`, or any external crates:
//!   - Kernel Family 1 (`MonoidKind::LexEndo16`): 16-state C++20/CUDA Lexical DFA Endomorphism Scan (`u64`)
//!   - Kernel Family 2 (`MonoidKind::AffineAlign`): 3-tuple Closed-Form Struct/Section Layout Scan (`(u32, u32, u64)`)
//!
//! Supports 2D workgroup tiling (`flat_wgid = gl_WorkGroupID.y * stride_x + gl_WorkGroupID.x`) for
//! arbitrarily large inputs (`N > 16.77M`, up to `u32::MAX`) without 1D `maxComputeWorkGroupCount[0]`
//! limits or 32-bit index multiplication overflow.

use crate::monoid::{AffineAlign, LexEndo16, Monoid};
use std::collections::BTreeMap;

pub const WORKGROUP_SIZE: u32 = 256;

/// `CubeCL`-style zero-descriptor `PushConstant` BDA argument table (32 bytes).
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

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MonoidKind {
    LexEndo16,
    AffineAlign,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ScanKernelStage {
    /// Intra-workgroup 256-lane Hillis-Steele prefix scan (`aux = 0` inclusive, `aux = 1` exclusive).
    ScanBlock,
    /// Multi-workgroup spine extractor: writes each tile's last valid inclusive sum to `out_ptr[tile_id]`.
    ExtractSpine,
    /// Multi-workgroup spine downsweep: left-multiplies `in_ptr[flat_wgid]` onto each tile's prefix.
    PropagateSpine,
}

// SPIR-V 1.6 Binary Constants (verified against `spirv.h` 1.4.363.0)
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

// Opcodes
const OP_NAME: u16 = 5;
const OP_EXTENSION: u16 = 10;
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

/// Section-structured binary SPIR-V 1.6 module builder guaranteeing §2.4 layout ordering.
pub struct SpirvBuilder {
    next_id: u32,
    capabilities: Vec<u32>,
    extensions: Vec<u32>,
    memory_model: Vec<u32>,
    entry_points: Vec<u32>,
    execution_modes: Vec<u32>,
    names: Vec<u32>,
    decorations: Vec<u32>,
    types_consts_globals: Vec<u32>,
    functions: Vec<u32>,

    ty_void: u32,
    ty_bool: u32,
    ty_u32: u32,
    ty_u64: u32,
    ty_uvec3: u32,
    ty_fn_void: u32,

    u32_consts: BTreeMap<u32, u32>,
    u64_consts: BTreeMap<u64, u32>,
}

fn push_inst(buf: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let wc = (1 + operands.len()) as u32;
    buf.push((wc << 16) | (opcode as u32));
    buf.extend_from_slice(operands);
}

fn encode_spv_str(s: &str) -> Vec<u32> {
    let bytes = s.as_bytes();
    let word_count = (bytes.len() / 4) + 1;
    let mut words = vec![0u32; word_count];
    for (i, &b) in bytes.iter().enumerate() {
        words[i / 4] |= (b as u32) << ((i % 4) * 8);
    }
    words
}

impl SpirvBuilder {
    fn new() -> Self {
        let mut b = Self {
            next_id: 1,
            capabilities: Vec::new(),
            extensions: Vec::new(),
            memory_model: Vec::new(),
            entry_points: Vec::new(),
            execution_modes: Vec::new(),
            names: Vec::new(),
            decorations: Vec::new(),
            types_consts_globals: Vec::new(),
            functions: Vec::new(),
            ty_void: 0,
            ty_bool: 0,
            ty_u32: 0,
            ty_u64: 0,
            ty_uvec3: 0,
            ty_fn_void: 0,
            u32_consts: BTreeMap::new(),
            u64_consts: BTreeMap::new(),
        };

        push_inst(&mut b.capabilities, OP_CAPABILITY, &[CAP_SHADER]);
        push_inst(&mut b.capabilities, OP_CAPABILITY, &[CAP_INT64]);
        push_inst(
            &mut b.capabilities,
            OP_CAPABILITY,
            &[CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES],
        );

        let ext_words = encode_spv_str("SPV_KHR_physical_storage_buffer");
        push_inst(&mut b.extensions, OP_EXTENSION, &ext_words);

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
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_INT,
            &[b.ty_u32, 32, 0],
        );

        b.ty_u64 = b.alloc_id();
        push_inst(
            &mut b.types_consts_globals,
            OP_TYPE_INT,
            &[b.ty_u64, 64, 0],
        );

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

    fn name(&mut self, id: u32, label: &str) {
        let mut ops = vec![id];
        ops.extend(encode_spv_str(label));
        push_inst(&mut self.names, OP_NAME, &ops);
    }

    fn decorate(&mut self, target: u32, dec: u32, literals: &[u32]) {
        let mut ops = Vec::with_capacity(2 + literals.len());
        ops.push(target);
        ops.push(dec);
        ops.extend_from_slice(literals);
        push_inst(&mut self.decorations, OP_DECORATE, &ops);
    }

    fn member_decorate(&mut self, struct_ty: u32, member: u32, dec: u32, literals: &[u32]) {
        let mut ops = Vec::with_capacity(3 + literals.len());
        ops.push(struct_ty);
        ops.push(member);
        ops.push(dec);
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
        let lo = (val & 0xFFFF_FFFF) as u32;
        let hi = (val >> 32) as u32;
        push_inst(
            &mut self.types_consts_globals,
            OP_CONSTANT,
            &[self.ty_u64, id, lo, hi],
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
        all.push(res_ty);
        all.push(id);
        all.extend_from_slice(operands);
        push_inst(&mut self.functions, opcode, &all);
        id
    }

    fn emit_barrier_workgroup(&mut self) {
        let scope_wg = self.const_u32(SCOPE_WORKGROUP);
        let sem = self.const_u32(SEM_ACQ_REL_WORKGROUP);
        self.emit_op(OP_CONTROL_BARRIER, &[scope_wg, scope_wg, sem]);
    }

    /// Emit 100% branchless diagram-order composition `(lhs ⊗ rhs)` for `LexEndo16(u64)`.
    fn emit_combine_lex_endo16(&mut self, lhs: u32, rhs: u32) -> u32 {
        let ty_u64 = self.ty_u64;
        let mask_f = self.const_u64(0xF);
        let c_two = self.const_u64(2);
        let mut acc = self.const_u64(0);

        for q in 0..16u64 {
            let mid = if q == 0 {
                self.emit_res(OP_BITWISE_AND, ty_u64, &[lhs, mask_f])
            } else {
                let q_shift = self.const_u64(q * 4);
                let shifted = self.emit_res(OP_SHIFT_RIGHT_LOGICAL, ty_u64, &[lhs, q_shift]);
                self.emit_res(OP_BITWISE_AND, ty_u64, &[shifted, mask_f])
            };
            let mid_times_4 = self.emit_res(OP_SHIFT_LEFT_LOGICAL, ty_u64, &[mid, c_two]);
            let rhs_shifted =
                self.emit_res(OP_SHIFT_RIGHT_LOGICAL, ty_u64, &[rhs, mid_times_4]);
            let dst = self.emit_res(OP_BITWISE_AND, ty_u64, &[rhs_shifted, mask_f]);
            let placed = if q == 0 {
                dst
            } else {
                let q_shift = self.const_u64(q * 4);
                self.emit_res(OP_SHIFT_LEFT_LOGICAL, ty_u64, &[dst, q_shift])
            };
            acc = if q == 0 {
                placed
            } else {
                self.emit_res(OP_BITWISE_OR, ty_u64, &[acc, placed])
            };
        }
        acc
    }

    /// Emit 100% branchless closed-form 3-tuple composition `(p1, a1, s1) ⊗ (p2, a2, s2)` for `AffineAlign`.
    fn emit_combine_affine_align(
        &mut self,
        lhs: (u32, u32, u32),
        rhs: (u32, u32, u32),
    ) -> (u32, u32, u32) {
        let (p1, a1, s1) = lhs;
        let (p2, a2, s2) = rhs;
        let ty_u32 = self.ty_u32;
        let ty_u64 = self.ty_u64;
        let ty_bool = self.ty_bool;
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

        // Case 1 (a1 >= a2): p = p1, a = a1, s = align_up(m, a2) + s2
        let m_plus_a2 = self.emit_res(OP_IADD, ty_u64, &[m, a2_m1]);
        let align_m_a2 = self.emit_res(OP_BITWISE_AND, ty_u64, &[m_plus_a2, not_a2_m1]);
        let s_case1 = self.emit_res(OP_IADD, ty_u64, &[align_m_a2, s2]);

        // Case 2 (a1 < a2): big_p = p1 + align_up(m, a1)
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
        (p_out, a_out, s_out)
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

        let total_words = 5
            + self.capabilities.len()
            + self.extensions.len()
            + self.memory_model.len()
            + entry_points.len()
            + execution_modes.len()
            + self.names.len()
            + self.decorations.len()
            + self.types_consts_globals.len()
            + self.functions.len();

        let mut words = Vec::with_capacity(total_words);
        words.extend_from_slice(&[
            SPV_MAGIC,
            SPV_VERSION_1_6,
            SPV_GENERATOR_GPUCC,
            self.next_id,
            0,
        ]);
        words.extend_from_slice(&self.capabilities);
        words.extend_from_slice(&self.extensions);
        words.extend_from_slice(&self.memory_model);
        words.extend_from_slice(&entry_points);
        words.extend_from_slice(&execution_modes);
        words.extend_from_slice(&self.names);
        words.extend_from_slice(&self.decorations);
        words.extend_from_slice(&self.types_consts_globals);
        words.extend_from_slice(&self.functions);
        words
    }
}

#[derive(Copy, Clone)]
enum SpvMonoidVal {
    Lex(u32),
    Affine(u32, u32, u32),
}

struct PsbLayout {
    kind: MonoidKind,
    ty_elem_mem: u32,
    ty_ptr_psb_block: u32,
    ty_ptr_psb_elem: u32,
    align_bytes: u32,
}

struct SharedLayout {
    kind: MonoidKind,
    vars: Vec<u32>,
    ptr_elem_tys: Vec<u32>,
}

impl SpirvBuilder {
    fn setup_psb_layout(&mut self, kind: MonoidKind) -> PsbLayout {
        let (ty_elem_mem, stride, align_bytes) = match kind {
            MonoidKind::LexEndo16 => (self.ty_u64, 8u32, 8u32),
            MonoidKind::AffineAlign => {
                let s_ty = self.type_struct(&[self.ty_u32, self.ty_u32, self.ty_u64]);
                self.name(s_ty, "AffineAlignMem");
                self.member_decorate(s_ty, 0, DEC_OFFSET, &[0]);
                self.member_decorate(s_ty, 1, DEC_OFFSET, &[4]);
                self.member_decorate(s_ty, 2, DEC_OFFSET, &[8]);
                (s_ty, 16u32, 16u32)
            }
        };
        let rt_arr = self.type_runtime_array(ty_elem_mem);
        self.decorate(rt_arr, DEC_ARRAY_STRIDE, &[stride]);

        let buf_block = self.type_struct(&[rt_arr]);
        self.name(buf_block, "PsbBufferBlock");
        self.decorate(buf_block, DEC_BLOCK, &[]);
        self.member_decorate(buf_block, 0, DEC_OFFSET, &[0]);

        let ty_ptr_psb_block = self.type_pointer(SC_PHYSICAL_STORAGE_BUFFER, buf_block);
        let ty_ptr_psb_elem = self.type_pointer(SC_PHYSICAL_STORAGE_BUFFER, ty_elem_mem);

        PsbLayout {
            kind,
            ty_elem_mem,
            ty_ptr_psb_block,
            ty_ptr_psb_elem,
            align_bytes,
        }
    }

    fn setup_shared_layout(&mut self, kind: MonoidKind) -> SharedLayout {
        let c_wg = self.const_u32(WORKGROUP_SIZE);
        match kind {
            MonoidKind::LexEndo16 => {
                let arr_u64 = self.type_array(self.ty_u64, c_wg);
                let ptr_arr = self.type_pointer(SC_WORKGROUP, arr_u64);
                let ptr_u64 = self.type_pointer(SC_WORKGROUP, self.ty_u64);
                let var = self.global_var(ptr_arr, SC_WORKGROUP);
                self.name(var, "wg_lex");
                SharedLayout {
                    kind,
                    vars: vec![var],
                    ptr_elem_tys: vec![ptr_u64],
                }
            }
            MonoidKind::AffineAlign => {
                let arr_u32 = self.type_array(self.ty_u32, c_wg);
                let arr_u64 = self.type_array(self.ty_u64, c_wg);
                let ptr_arr_u32 = self.type_pointer(SC_WORKGROUP, arr_u32);
                let ptr_arr_u64 = self.type_pointer(SC_WORKGROUP, arr_u64);
                let ptr_u32 = self.type_pointer(SC_WORKGROUP, self.ty_u32);
                let ptr_u64 = self.type_pointer(SC_WORKGROUP, self.ty_u64);

                let var_p = self.global_var(ptr_arr_u32, SC_WORKGROUP);
                let var_a = self.global_var(ptr_arr_u32, SC_WORKGROUP);
                let var_s = self.global_var(ptr_arr_u64, SC_WORKGROUP);
                self.name(var_p, "wg_affine_p");
                self.name(var_a, "wg_affine_a");
                self.name(var_s, "wg_affine_s");

                SharedLayout {
                    kind,
                    vars: vec![var_p, var_a, var_s],
                    ptr_elem_tys: vec![ptr_u32, ptr_u32, ptr_u64],
                }
            }
        }
    }

    fn identity_val(&mut self, kind: MonoidKind) -> SpvMonoidVal {
        match kind {
            MonoidKind::LexEndo16 => SpvMonoidVal::Lex(self.const_u64(LexEndo16::IDENTITY.0)),
            MonoidKind::AffineAlign => {
                let id_val = AffineAlign::IDENTITY;
                SpvMonoidVal::Affine(
                    self.const_u32(id_val.pre_pad()),
                    self.const_u32(id_val.align()),
                    self.const_u64(id_val.post_size()),
                )
            }
        }
    }

    fn emit_psb_load(&mut self, psb: &PsbLayout, base_u64: u32, idx_u32: u32) -> SpvMonoidVal {
        let zero = self.const_u32(0);
        let blk_ptr = self.emit_res(OP_CONVERT_U_TO_PTR, psb.ty_ptr_psb_block, &[base_u64]);
        let elem_ptr = self.emit_res(
            OP_ACCESS_CHAIN,
            psb.ty_ptr_psb_elem,
            &[blk_ptr, zero, idx_u32],
        );
        let raw = self.emit_res(
            OP_LOAD,
            psb.ty_elem_mem,
            &[elem_ptr, MEM_ACCESS_ALIGNED, psb.align_bytes],
        );
        match psb.kind {
            MonoidKind::LexEndo16 => SpvMonoidVal::Lex(raw),
            MonoidKind::AffineAlign => {
                let p = self.emit_res(OP_COMPOSITE_EXTRACT, self.ty_u32, &[raw, 0]);
                let a = self.emit_res(OP_COMPOSITE_EXTRACT, self.ty_u32, &[raw, 1]);
                let s = self.emit_res(OP_COMPOSITE_EXTRACT, self.ty_u64, &[raw, 2]);
                SpvMonoidVal::Affine(p, a, s)
            }
        }
    }

    fn emit_psb_store(&mut self, psb: &PsbLayout, base_u64: u32, idx_u32: u32, val: SpvMonoidVal) {
        let zero = self.const_u32(0);
        let blk_ptr = self.emit_res(OP_CONVERT_U_TO_PTR, psb.ty_ptr_psb_block, &[base_u64]);
        let elem_ptr = self.emit_res(
            OP_ACCESS_CHAIN,
            psb.ty_ptr_psb_elem,
            &[blk_ptr, zero, idx_u32],
        );
        let obj = match val {
            SpvMonoidVal::Lex(v) => v,
            SpvMonoidVal::Affine(p, a, s) => {
                self.emit_res(OP_COMPOSITE_CONSTRUCT, psb.ty_elem_mem, &[p, a, s])
            }
        };
        self.emit_op(
            OP_STORE,
            &[elem_ptr, obj, MEM_ACCESS_ALIGNED, psb.align_bytes],
        );
    }

    fn emit_shared_store(&mut self, sh: &SharedLayout, idx_u32: u32, val: SpvMonoidVal) {
        match val {
            SpvMonoidVal::Lex(v) => {
                let ptr = self.emit_res(OP_ACCESS_CHAIN, sh.ptr_elem_tys[0], &[sh.vars[0], idx_u32]);
                self.emit_op(OP_STORE, &[ptr, v]);
            }
            SpvMonoidVal::Affine(p, a, s) => {
                let ptr_p =
                    self.emit_res(OP_ACCESS_CHAIN, sh.ptr_elem_tys[0], &[sh.vars[0], idx_u32]);
                let ptr_a =
                    self.emit_res(OP_ACCESS_CHAIN, sh.ptr_elem_tys[1], &[sh.vars[1], idx_u32]);
                let ptr_s =
                    self.emit_res(OP_ACCESS_CHAIN, sh.ptr_elem_tys[2], &[sh.vars[2], idx_u32]);
                self.emit_op(OP_STORE, &[ptr_p, p]);
                self.emit_op(OP_STORE, &[ptr_a, a]);
                self.emit_op(OP_STORE, &[ptr_s, s]);
            }
        }
    }

    fn emit_shared_load(&mut self, sh: &SharedLayout, idx_u32: u32) -> SpvMonoidVal {
        match sh.kind {
            MonoidKind::LexEndo16 => {
                let ptr = self.emit_res(OP_ACCESS_CHAIN, sh.ptr_elem_tys[0], &[sh.vars[0], idx_u32]);
                let v = self.emit_res(OP_LOAD, self.ty_u64, &[ptr]);
                SpvMonoidVal::Lex(v)
            }
            MonoidKind::AffineAlign => {
                let ptr_p =
                    self.emit_res(OP_ACCESS_CHAIN, sh.ptr_elem_tys[0], &[sh.vars[0], idx_u32]);
                let ptr_a =
                    self.emit_res(OP_ACCESS_CHAIN, sh.ptr_elem_tys[1], &[sh.vars[1], idx_u32]);
                let ptr_s =
                    self.emit_res(OP_ACCESS_CHAIN, sh.ptr_elem_tys[2], &[sh.vars[2], idx_u32]);
                let p = self.emit_res(OP_LOAD, self.ty_u32, &[ptr_p]);
                let a = self.emit_res(OP_LOAD, self.ty_u32, &[ptr_a]);
                let s = self.emit_res(OP_LOAD, self.ty_u64, &[ptr_s]);
                SpvMonoidVal::Affine(p, a, s)
            }
        }
    }

    fn emit_combine_val(&mut self, lhs: SpvMonoidVal, rhs: SpvMonoidVal) -> SpvMonoidVal {
        match (lhs, rhs) {
            (SpvMonoidVal::Lex(l), SpvMonoidVal::Lex(r)) => {
                SpvMonoidVal::Lex(self.emit_combine_lex_endo16(l, r))
            }
            (SpvMonoidVal::Affine(p1, a1, s1), SpvMonoidVal::Affine(p2, a2, s2)) => {
                let (p, a, s) = self.emit_combine_affine_align((p1, a1, s1), (p2, a2, s2));
                SpvMonoidVal::Affine(p, a, s)
            }
            _ => unreachable!("mismatched SpvMonoidVal kinds"),
        }
    }

    fn emit_select_val(
        &mut self,
        cond_bool: u32,
        t_val: SpvMonoidVal,
        f_val: SpvMonoidVal,
    ) -> SpvMonoidVal {
        match (t_val, f_val) {
            (SpvMonoidVal::Lex(t), SpvMonoidVal::Lex(f)) => {
                SpvMonoidVal::Lex(self.emit_res(OP_SELECT, self.ty_u64, &[cond_bool, t, f]))
            }
            (SpvMonoidVal::Affine(pt, at, st), SpvMonoidVal::Affine(pf, af, sf)) => {
                let p = self.emit_res(OP_SELECT, self.ty_u32, &[cond_bool, pt, pf]);
                let a = self.emit_res(OP_SELECT, self.ty_u32, &[cond_bool, at, af]);
                let s = self.emit_res(OP_SELECT, self.ty_u64, &[cond_bool, st, sf]);
                SpvMonoidVal::Affine(p, a, s)
            }
            _ => unreachable!("mismatched SpvMonoidVal kinds"),
        }
    }

    fn emit_phi_val(
        &mut self,
        val_a: SpvMonoidVal,
        blk_a: u32,
        val_b: SpvMonoidVal,
        blk_b: u32,
    ) -> SpvMonoidVal {
        match (val_a, val_b) {
            (SpvMonoidVal::Lex(va), SpvMonoidVal::Lex(vb)) => SpvMonoidVal::Lex(self.emit_res(
                OP_PHI,
                self.ty_u64,
                &[va, blk_a, vb, blk_b],
            )),
            (SpvMonoidVal::Affine(pa, aa, sa), SpvMonoidVal::Affine(pb, ab, sb)) => {
                let p = self.emit_res(OP_PHI, self.ty_u32, &[pa, blk_a, pb, blk_b]);
                let a = self.emit_res(OP_PHI, self.ty_u32, &[aa, blk_a, ab, blk_b]);
                let s = self.emit_res(OP_PHI, self.ty_u64, &[sa, blk_a, sb, blk_b]);
                SpvMonoidVal::Affine(p, a, s)
            }
            _ => unreachable!("mismatched SpvMonoidVal kinds"),
        }
    }
}

/// Emit a complete, standalone SPIR-V 1.6 compute shader binary (`Vec<u32>`) for `(kind, stage)`.
pub fn emit_monoid_kernel_spirv(kind: MonoidKind, stage: ScanKernelStage) -> Vec<u32> {
    let mut b = SpirvBuilder::new();

    // Common 32-byte PushConstant BDA struct:
    // `{ u64 in_ptr; u64 out_ptr; u32 n; u32 aux; u32 stride_x; u32 _pad; }`
    let ty_push = b.type_struct(&[
        b.ty_u64, b.ty_u64, b.ty_u32, b.ty_u32, b.ty_u32, b.ty_u32,
    ]);
    b.name(ty_push, "PushConstantsBda");
    b.decorate(ty_push, DEC_BLOCK, &[]);
    b.member_decorate(ty_push, 0, DEC_OFFSET, &[0]);
    b.member_decorate(ty_push, 1, DEC_OFFSET, &[8]);
    b.member_decorate(ty_push, 2, DEC_OFFSET, &[16]);
    b.member_decorate(ty_push, 3, DEC_OFFSET, &[20]);
    b.member_decorate(ty_push, 4, DEC_OFFSET, &[24]);
    b.member_decorate(ty_push, 5, DEC_OFFSET, &[28]);

    let ty_ptr_push = b.type_pointer(SC_PUSH_CONSTANT, ty_push);
    let ty_ptr_push_u64 = b.type_pointer(SC_PUSH_CONSTANT, b.ty_u64);
    let ty_ptr_push_u32 = b.type_pointer(SC_PUSH_CONSTANT, b.ty_u32);
    let var_push = b.global_var(ty_ptr_push, SC_PUSH_CONSTANT);
    b.name(var_push, "push_constants");

    // 2D-capable BuiltIn Input variables (`gl_WorkGroupID` and `gl_LocalInvocationID`)
    let ty_ptr_input_uvec3 = b.type_pointer(SC_INPUT, b.ty_uvec3);
    let var_wgid = b.global_var(ty_ptr_input_uvec3, SC_INPUT);
    b.name(var_wgid, "gl_WorkGroupID");
    b.decorate(var_wgid, DEC_BUILTIN, &[BUILTIN_WORKGROUP_ID]);

    let var_lid = b.global_var(ty_ptr_input_uvec3, SC_INPUT);
    b.name(var_lid, "gl_LocalInvocationID");
    b.decorate(var_lid, DEC_BUILTIN, &[BUILTIN_LOCAL_INVOCATION_ID]);

    let psb = b.setup_psb_layout(kind);
    let shared = if matches!(stage, ScanKernelStage::ScanBlock | ScanKernelStage::PropagateSpine) {
        Some(b.setup_shared_layout(kind))
    } else {
        None
    };

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c4 = b.const_u32(4);
    let c8 = b.const_u32(8);
    let ident = b.identity_val(kind);

    let fn_main = b.alloc_id();
    b.name(fn_main, "main");
    b.emit_op(OP_FUNCTION, &[b.ty_void, fn_main, 0, b.ty_fn_void]);
    let lbl_entry = b.alloc_id();
    b.emit_op(OP_LABEL, &[lbl_entry]);

    // Load PushConstants `{ in_ptr, out_ptr, n, aux, stride_x }`
    let ptr_in_addr = b.emit_res(OP_ACCESS_CHAIN, ty_ptr_push_u64, &[var_push, c0]);
    let in_addr = b.emit_res(OP_LOAD, b.ty_u64, &[ptr_in_addr]);
    let ptr_out_addr = b.emit_res(OP_ACCESS_CHAIN, ty_ptr_push_u64, &[var_push, c1]);
    let out_addr = b.emit_res(OP_LOAD, b.ty_u64, &[ptr_out_addr]);
    let ptr_n = b.emit_res(OP_ACCESS_CHAIN, ty_ptr_push_u32, &[var_push, c2]);
    let n_val = b.emit_res(OP_LOAD, b.ty_u32, &[ptr_n]);
    let ptr_aux = b.emit_res(OP_ACCESS_CHAIN, ty_ptr_push_u32, &[var_push, c3]);
    let aux_val = b.emit_res(OP_LOAD, b.ty_u32, &[ptr_aux]);
    let ptr_stride_x = b.emit_res(OP_ACCESS_CHAIN, ty_ptr_push_u32, &[var_push, c4]);
    let stride_x = b.emit_res(OP_LOAD, b.ty_u32, &[ptr_stride_x]);

    // Flatten 2D workgroup coordinates: `flat_wgid = wgid.y * stride_x + wgid.x`
    let wgid_vec = b.emit_res(OP_LOAD, b.ty_uvec3, &[var_wgid]);
    let wgid_x = b.emit_res(OP_COMPOSITE_EXTRACT, b.ty_u32, &[wgid_vec, 0]);
    let wgid_y = b.emit_res(OP_COMPOSITE_EXTRACT, b.ty_u32, &[wgid_vec, 1]);
    let row_base_wg = b.emit_res(OP_IMUL, b.ty_u32, &[wgid_y, stride_x]);
    let flat_wgid = b.emit_res(OP_IADD, b.ty_u32, &[row_base_wg, wgid_x]);

    let lid_vec = b.emit_res(OP_LOAD, b.ty_uvec3, &[var_lid]);
    let lid = b.emit_res(OP_COMPOSITE_EXTRACT, b.ty_u32, &[lid_vec, 0]);

    let mut interface_vars = vec![var_push, var_wgid, var_lid];
    if let Some(ref sh) = shared {
        interface_vars.extend_from_slice(&sh.vars);
    }

    match stage {
        ScanKernelStage::ScanBlock => {
            let sh = shared.as_ref().unwrap();

            // Overflow-free 2D bounds check valid across all `1 <= n <= u32::MAX`
            let n_m1 = b.emit_res(OP_ISUB, b.ty_u32, &[n_val, c1]);
            let max_wgid = b.emit_res(OP_SHIFT_RIGHT_LOGICAL, b.ty_u32, &[n_m1, c8]);
            let wg_valid = b.emit_res(OP_ULESS_THAN_EQUAL, b.ty_bool, &[flat_wgid, max_wgid]);
            let tile_base = b.emit_res(OP_SHIFT_LEFT_LOGICAL, b.ty_u32, &[flat_wgid, c8]);
            let gid = b.emit_res(OP_IADD, b.ty_u32, &[tile_base, lid]);
            let gid_lt_n = b.emit_res(OP_ULESS_THAN, b.ty_bool, &[gid, n_val]);
            let in_bounds = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[wg_valid, gid_lt_n]);

            let lbl_load = b.alloc_id();
            let lbl_skip = b.alloc_id();
            let lbl_scan = b.alloc_id();
            b.emit_op(OP_SELECTION_MERGE, &[lbl_scan, 0]);
            b.emit_op(OP_BRANCH_CONDITIONAL, &[in_bounds, lbl_load, lbl_skip]);

            b.emit_op(OP_LABEL, &[lbl_load]);
            let loaded_val = b.emit_psb_load(&psb, in_addr, gid);
            b.emit_op(OP_BRANCH, &[lbl_scan]);

            b.emit_op(OP_LABEL, &[lbl_skip]);
            b.emit_op(OP_BRANCH, &[lbl_scan]);

            b.emit_op(OP_LABEL, &[lbl_scan]);
            let init_val = b.emit_phi_val(loaded_val, lbl_load, ident, lbl_skip);
            b.emit_shared_store(sh, lid, init_val);
            b.emit_barrier_workgroup();

            // 8-step branchless Hillis-Steele workgroup prefix scan (strides 1..=128)
            for step in 0..8u32 {
                let stride = 1u32 << step;
                let c_stride = b.const_u32(stride);
                let has_left = b.emit_res(OP_UGREATER_THAN_EQUAL, b.ty_bool, &[lid, c_stride]);
                let raw_diff = b.emit_res(OP_ISUB, b.ty_u32, &[lid, c_stride]);
                let safe_idx = b.emit_res(OP_SELECT, b.ty_u32, &[has_left, raw_diff, c0]);

                let left_val = b.emit_shared_load(sh, safe_idx);
                let cur_val = b.emit_shared_load(sh, lid);
                let combined = b.emit_combine_val(left_val, cur_val);
                let next_val = b.emit_select_val(has_left, combined, cur_val);

                b.emit_barrier_workgroup();
                b.emit_shared_store(sh, lid, next_val);
                b.emit_barrier_workgroup();
            }

            let inc_val = b.emit_shared_load(sh, lid);
            let lid_gt_0 = b.emit_res(OP_UGREATER_THAN, b.ty_bool, &[lid, c0]);
            let lid_m1 = b.emit_res(OP_ISUB, b.ty_u32, &[lid, c1]);
            let prev_idx = b.emit_res(OP_SELECT, b.ty_u32, &[lid_gt_0, lid_m1, c0]);
            let prev_val = b.emit_shared_load(sh, prev_idx);
            let exc_val = b.emit_select_val(lid_gt_0, prev_val, ident);

            let is_exc = b.emit_res(OP_INOT_EQUAL, b.ty_bool, &[aux_val, c0]);
            let out_val = b.emit_select_val(is_exc, exc_val, inc_val);

            let lbl_store = b.alloc_id();
            let lbl_done = b.alloc_id();
            b.emit_op(OP_SELECTION_MERGE, &[lbl_done, 0]);
            b.emit_op(OP_BRANCH_CONDITIONAL, &[in_bounds, lbl_store, lbl_done]);

            b.emit_op(OP_LABEL, &[lbl_store]);
            b.emit_psb_store(&psb, out_addr, gid, out_val);
            b.emit_op(OP_BRANCH, &[lbl_done]);

            b.emit_op(OP_LABEL, &[lbl_done]);
            b.emit_op(OP_RETURN, &[]);
        }

        ScanKernelStage::ExtractSpine => {
            // `aux_val` = num_tiles `G`; `n_val` = total elements `N`
            let g_m1 = b.emit_res(OP_ISUB, b.ty_u32, &[aux_val, c1]);
            let max_wgid = b.emit_res(OP_SHIFT_RIGHT_LOGICAL, b.ty_u32, &[g_m1, c8]);
            let wg_valid = b.emit_res(OP_ULESS_THAN_EQUAL, b.ty_bool, &[flat_wgid, max_wgid]);
            let wg_base = b.emit_res(OP_SHIFT_LEFT_LOGICAL, b.ty_u32, &[flat_wgid, c8]);
            let tile_id = b.emit_res(OP_IADD, b.ty_u32, &[wg_base, lid]);
            let tile_lt_g = b.emit_res(OP_ULESS_THAN, b.ty_bool, &[tile_id, aux_val]);
            let in_bounds = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[wg_valid, tile_lt_g]);

            let lbl_do = b.alloc_id();
            let lbl_done = b.alloc_id();
            b.emit_op(OP_SELECTION_MERGE, &[lbl_done, 0]);
            b.emit_op(OP_BRANCH_CONDITIONAL, &[in_bounds, lbl_do, lbl_done]);

            b.emit_op(OP_LABEL, &[lbl_do]);
            // Overflow-free last valid index in tile `tile_id`:
            // `base = tile_id << 8; last_idx = (n - base > 256) ? (base + 255) : (n - 1)`
            let c_wg = b.const_u32(WORKGROUP_SIZE);
            let c_wg_m1 = b.const_u32(WORKGROUP_SIZE - 1);
            let base = b.emit_res(OP_SHIFT_LEFT_LOGICAL, b.ty_u32, &[tile_id, c8]);
            let rem = b.emit_res(OP_ISUB, b.ty_u32, &[n_val, base]);
            let rem_gt_256 = b.emit_res(OP_UGREATER_THAN, b.ty_bool, &[rem, c_wg]);
            let base_plus_255 = b.emit_res(OP_IADD, b.ty_u32, &[base, c_wg_m1]);
            let n_minus_1 = b.emit_res(OP_ISUB, b.ty_u32, &[n_val, c1]);
            let last_idx = b.emit_res(OP_SELECT, b.ty_u32, &[rem_gt_256, base_plus_255, n_minus_1]);

            let tile_sum = b.emit_psb_load(&psb, in_addr, last_idx);
            b.emit_psb_store(&psb, out_addr, tile_id, tile_sum);
            b.emit_op(OP_BRANCH, &[lbl_done]);

            b.emit_op(OP_LABEL, &[lbl_done]);
            b.emit_op(OP_RETURN, &[]);
        }

        ScanKernelStage::PropagateSpine => {
            let sh = shared.as_ref().unwrap();

            let n_m1 = b.emit_res(OP_ISUB, b.ty_u32, &[n_val, c1]);
            let max_wgid = b.emit_res(OP_SHIFT_RIGHT_LOGICAL, b.ty_u32, &[n_m1, c8]);
            let wg_valid = b.emit_res(OP_ULESS_THAN_EQUAL, b.ty_bool, &[flat_wgid, max_wgid]);
            let tile_base = b.emit_res(OP_SHIFT_LEFT_LOGICAL, b.ty_u32, &[flat_wgid, c8]);
            let gid = b.emit_res(OP_IADD, b.ty_u32, &[tile_base, lid]);
            let gid_lt_n = b.emit_res(OP_ULESS_THAN, b.ty_bool, &[gid, n_val]);
            let in_bounds = b.emit_res(OP_LOGICAL_AND, b.ty_bool, &[wg_valid, gid_lt_n]);

            let lbl_load = b.alloc_id();
            let lbl_skip = b.alloc_id();
            let lbl_sync = b.alloc_id();
            b.emit_op(OP_SELECTION_MERGE, &[lbl_sync, 0]);
            b.emit_op(OP_BRANCH_CONDITIONAL, &[in_bounds, lbl_load, lbl_skip]);

            b.emit_op(OP_LABEL, &[lbl_load]);
            let loaded_inc = b.emit_psb_load(&psb, out_addr, gid);
            b.emit_op(OP_BRANCH, &[lbl_sync]);

            b.emit_op(OP_LABEL, &[lbl_skip]);
            b.emit_op(OP_BRANCH, &[lbl_sync]);

            b.emit_op(OP_LABEL, &[lbl_sync]);
            let inc_val = b.emit_phi_val(loaded_inc, lbl_load, ident, lbl_skip);
            b.emit_shared_store(sh, lid, inc_val);
            b.emit_barrier_workgroup();

            let lid_gt_0 = b.emit_res(OP_UGREATER_THAN, b.ty_bool, &[lid, c0]);
            let lid_m1 = b.emit_res(OP_ISUB, b.ty_u32, &[lid, c1]);
            let prev_idx = b.emit_res(OP_SELECT, b.ty_u32, &[lid_gt_0, lid_m1, c0]);
            let prev_val = b.emit_shared_load(sh, prev_idx);
            let exc_val = b.emit_select_val(lid_gt_0, prev_val, ident);

            let is_exc = b.emit_res(OP_INOT_EQUAL, b.ty_bool, &[aux_val, c0]);
            let local_target = b.emit_select_val(is_exc, exc_val, inc_val);

            // Guarded load of `in_addr[flat_wgid]` + left-multiply + store (protects 2D padding tiles!)
            let lbl_store = b.alloc_id();
            let lbl_done = b.alloc_id();
            b.emit_op(OP_SELECTION_MERGE, &[lbl_done, 0]);
            b.emit_op(OP_BRANCH_CONDITIONAL, &[in_bounds, lbl_store, lbl_done]);

            b.emit_op(OP_LABEL, &[lbl_store]);
            let tile_prefix = b.emit_psb_load(&psb, in_addr, flat_wgid);
            let final_val = b.emit_combine_val(tile_prefix, local_target);
            b.emit_psb_store(&psb, out_addr, gid, final_val);
            b.emit_op(OP_BRANCH, &[lbl_done]);

            b.emit_op(OP_LABEL, &[lbl_done]);
            b.emit_op(OP_RETURN, &[]);
        }
    }

    b.emit_op(OP_FUNCTION_END, &[]);
    b.finish(fn_main, &interface_vars)
}

/// Validate a SPIR-V word buffer using `spirv-val --target-env <target_env>`.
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

    if output.status.success() {
        Ok(format!(
            "spirv-val --target-env {target_env}: PASS ({} words / {} bytes){}",
            words.len(),
            bytes.len(),
            if stderr.is_empty() && stdout.is_empty() {
                String::new()
            } else {
                format!(" [{stdout}{stderr}]")
            }
        ))
    } else {
        Err(format!(
            "spirv-val --target-env {target_env} FAILED (status={:?}):\nstdout: {stdout}\nstderr: {stderr}",
            output.status.code()
        ))
    }
}
