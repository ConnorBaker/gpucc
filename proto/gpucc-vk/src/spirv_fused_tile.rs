//! Register-coarsened, tile-summary SPIR-V 1.6 kernels for the fused multi-TU frontend.
//!
//! The first fused pipeline materialised one `LexEndo16` (8 B), three `BicyclicDyck` (24 B) and one
//! `PolyHashEndo64` (16 B) element per source byte in DRAM and ran a three-pass tiled scan over each
//! slab. These kernels keep every per-byte monoid element in registers or workgroup shared memory
//! instead and only ever write **one summary per tile** to DRAM:
//!
//! 1. [`FusedTileStage::TileReduce`] — every thread coarsens `K = 4 * words_per_thread` raw bytes
//!    into one `LexEndo16` (and one `PolyHashEndo64`) in registers, the workgroup runs a
//!    work-efficient exclusive scan over its 256 thread elements in shared memory, writes the tile
//!    total to a tiny *spine* and each thread's in-tile exclusive prefix to a `1/K`-density side slab.
//! 2. The spines (one element per tile) are scanned with the ordinary monoid scan kernels.
//! 3. [`FusedTileStage::TilePropagate`] — recomputes the generators, evaluates the exact lexical
//!    state of every byte in registers from `spine[tile] ⊗ prefix[thread]`, writes `states_out`
//!    exactly once, writes every `PolyHashEndo64` prefix exactly once, and reduces code-only 3-lane
//!    `BicyclicDyck` tile summaries (plus running-depth maxima) in shared memory.
//! 4. The 3-lane `BicyclicDyck` spine is scanned, and [`FusedTileStage::Finalize`] turns the tile
//!    maxima and the per-TU end/base captures into the final per-TU summaries.
//!
//! All arithmetic is exact and position-independent, so the result is bit-identical to the
//! per-byte pipeline, to Mesa `lavapipe` and to the CPU reference.

use crate::monoid::{LexEndo16, Monoid, PolyHashEndo64, lex_state};
use crate::spirv_emit::*;

const OP_CONSTANT_COMPOSITE: u16 = 44;
const SC_PRIVATE: u32 = 6;
const GLSL_STD_450_UMAX: u32 = 41;

/// Bias that maps the signed running net depth `opens - closes` onto `u32` order.
const NET_DEPTH_BIAS: u32 = 0x8000_0000;

/// `u32` words of per-tile side data written by `TilePropagate` and read by `Finalize`:
/// `[first_tu_idx, 0, A_braces, B_braces, A_parens, B_parens, A_brackets, B_brackets]`.
pub const FUSED_TILE_SIDE_WORDS: u32 = 8;
/// `BicyclicDyck` elements of per-TU side data: `[end × 3 lanes, base × 3 lanes]`.
pub const FUSED_TU_SIDE_ELEMS: u32 = 6;

/// Shape of one fused tile kernel family.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct FusedTileConfig {
    /// Raw little-endian 32-bit source words each of the 256 workgroup threads coarsens into
    /// registers (`1`, `2` or `4`, i.e. `K = 4`, `8` or `16` bytes per thread).
    pub words_per_thread: u32,
    /// Also produce the per-byte `PolyHashEndo64` prefix table (16 B of DRAM per source byte).
    pub compute_hash_index: bool,
}

impl FusedTileConfig {
    #[inline]
    pub const fn new(words_per_thread: u32, compute_hash_index: bool) -> Self {
        Self {
            words_per_thread,
            compute_hash_index,
        }
    }

    #[inline]
    pub const fn is_valid(self) -> bool {
        matches!(self.words_per_thread, 1 | 2 | 4)
    }

    /// Source bytes coarsened per thread (`K`).
    #[inline]
    pub const fn bytes_per_thread(self) -> u32 {
        self.words_per_thread * 4
    }

    /// `log2` of [`Self::tile_bytes`].
    #[inline]
    pub const fn tile_shift(self) -> u32 {
        8 + self.bytes_per_thread().trailing_zeros()
    }

    /// Flat source bytes covered by one 256-thread workgroup.
    #[inline]
    pub const fn tile_bytes(self) -> u32 {
        1 << self.tile_shift()
    }
}

/// Stages of the tile-summary fused frontend pipeline.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum FusedTileStage {
    /// Pass A: per-tile `LexEndo16` (+ `PolyHashEndo64`) reduce and in-tile thread prefixes.
    TileReduce = 0,
    /// Pass B: exact per-byte states, per-byte hash prefixes, code-only Dyck tile summaries.
    TilePropagate = 1,
    /// Per-tile running-depth maxima and per-TU totals into the final summaries.
    Finalize = 2,
}

impl FusedTileStage {
    pub const ALL: [Self; 3] = [Self::TileReduce, Self::TilePropagate, Self::Finalize];
}

/// Zero-descriptor `PushConstant` BDA argument table of the tile kernels (120 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct FusedTilePushConstants {
    /// Raw source bytes, read as aligned little-endian `u32` words.
    pub raw_ptr: u64,
    /// `tu_starts[0..=K]`, `num_raw_spans`, `raw_spans[2 * M]`.
    pub meta_ptr: u64,
    /// Output `u8` lexical states, written as packed `u32` words.
    pub states_ptr: u64,
    /// Output `PolyHashEndo64` prefix table (`total_bytes + 1` elements; slot 0 is host-written).
    pub hash_out_ptr: u64,
    /// Output `u32` Dyck summaries (`tu_count * 12` words, host-zeroed).
    pub summaries_ptr: u64,
    /// `LexEndo16` tile spine (`n_tiles` elements; exclusive-scanned between the passes).
    pub lex_spine_ptr: u64,
    /// `LexEndo16` in-tile exclusive thread prefixes (`n_tiles * 256` elements).
    pub lex_pref_ptr: u64,
    /// `PolyHashEndo64` tile spine (`n_tiles` elements; exclusive-scanned between the passes).
    pub hash_spine_ptr: u64,
    /// `PolyHashEndo64` in-tile exclusive thread prefixes (`n_tiles * 256` elements).
    pub hash_pref_ptr: u64,
    /// 3-lane `BicyclicDyck` tile spine (`3 * n_tiles + 2` elements incl. two lane drains).
    pub dyck_spine_ptr: u64,
    /// Per-tile side words ([`FUSED_TILE_SIDE_WORDS`] `u32`s per tile).
    pub tile_side_ptr: u64,
    /// Per-TU side elements ([`FUSED_TU_SIDE_ELEMS`] `BicyclicDyck`s per TU).
    pub tu_side_ptr: u64,
    /// Flat segmented length `N = total_bytes + (tu_count - 1)`.
    pub n_flat: u32,
    pub tu_count: u32,
    pub total_bytes: u32,
    /// `ceil(n_flat / tile_bytes)`.
    pub n_tiles: u32,
    /// `groupCountX` stride used to linearize 2D workgroup grids.
    pub stride_x: u32,
    pub _pad: u32,
}

const _: () = assert!(std::mem::size_of::<FusedTilePushConstants>() == 120);

// ============================================================================
// Small typed instruction helpers
// ============================================================================

impl SpirvBuilder {
    #[inline]
    fn k(&mut self, v: u32) -> u32 {
        self.const_u32(v)
    }
    #[inline]
    fn k64(&mut self, v: u64) -> u32 {
        self.const_u64(v)
    }
    /// `u32`-typed binary instruction.
    #[inline]
    fn u(&mut self, op: u16, a: u32, b: u32) -> u32 {
        self.emit_res(op, self.ty_u32, &[a, b])
    }
    /// `u64`-typed binary instruction.
    #[inline]
    fn q(&mut self, op: u16, a: u32, b: u32) -> u32 {
        self.emit_res(op, self.ty_u64, &[a, b])
    }
    /// `bool`-typed binary instruction (comparison or logical connective).
    #[inline]
    fn t(&mut self, op: u16, a: u32, b: u32) -> u32 {
        self.emit_res(op, self.ty_bool, &[a, b])
    }
    #[inline]
    fn and(&mut self, a: u32, b: u32) -> u32 {
        self.t(OP_LOGICAL_AND, a, b)
    }
    #[inline]
    fn or(&mut self, a: u32, b: u32) -> u32 {
        self.t(OP_LOGICAL_OR, a, b)
    }
    #[inline]
    fn not(&mut self, a: u32) -> u32 {
        self.emit_res(OP_LOGICAL_NOT, self.ty_bool, &[a])
    }
    #[inline]
    fn sel(&mut self, c: u32, a: u32, b: u32) -> u32 {
        self.emit_res(OP_SELECT, self.ty_u32, &[c, a, b])
    }
    #[inline]
    fn sel64(&mut self, c: u32, a: u32, b: u32) -> u32 {
        self.emit_res(OP_SELECT, self.ty_u64, &[c, a, b])
    }
    #[inline]
    fn selb(&mut self, c: u32, a: u32, b: u32) -> u32 {
        self.emit_res(OP_SELECT, self.ty_bool, &[c, a, b])
    }
    #[inline]
    fn umin(&mut self, a: u32, b: u32) -> u32 {
        let glsl = self.glsl450();
        self.emit_res(OP_EXT_INST, self.ty_u32, &[glsl, GLSL_STD_450_UMIN, a, b])
    }
    #[inline]
    fn umax(&mut self, a: u32, b: u32) -> u32 {
        let glsl = self.glsl450();
        self.emit_res(OP_EXT_INST, self.ty_u32, &[glsl, GLSL_STD_450_UMAX, a, b])
    }
    #[inline]
    fn to64(&mut self, a: u32) -> u32 {
        self.emit_res(OP_UCONVERT, self.ty_u64, &[a])
    }
    #[inline]
    fn to32(&mut self, a: u32) -> u32 {
        self.emit_res(OP_UCONVERT, self.ty_u32, &[a])
    }
    /// Relaxed device-scope `OpAtomicUMax` on a `PhysicalStorageBuffer` `u32` pointer.
    fn atomic_umax(&mut self, ptr: u32, val: u32) {
        let scope = self.k(SCOPE_DEVICE);
        let sem = self.k(SEM_RELAXED);
        let _ = self.emit_res(OP_ATOMIC_UMAX, self.ty_u32, &[ptr, scope, sem, val]);
    }
    /// Relaxed workgroup-scope `OpAtomicUMax` on a `Workgroup` shared-memory `u32` pointer.
    fn atomic_umax_wg(&mut self, ptr: u32, val: u32) {
        let scope = self.k(SCOPE_WORKGROUP);
        let sem = self.k(SEM_RELAXED);
        let _ = self.emit_res(OP_ATOMIC_UMAX, self.ty_u32, &[ptr, scope, sem, val]);
    }
}

/// `if cond { body }` with one `OpPhi` per `(ty, else_val)` merging the values `body` returns.
fn if_then(
    b: &mut SpirvBuilder,
    cond: u32,
    tys: &[u32],
    else_vals: &[u32],
    body: impl FnOnce(&mut SpirvBuilder) -> Vec<u32>,
) -> Vec<u32> {
    let pre = b.cur_block;
    let (lbl_then, lbl_merge) = (b.alloc_id(), b.alloc_id());
    b.emit_op(OP_SELECTION_MERGE, &[lbl_merge, 0]);
    b.emit_op(OP_BRANCH_CONDITIONAL, &[cond, lbl_then, lbl_merge]);
    b.emit_op(OP_LABEL, &[lbl_then]);
    let then_vals = body(b);
    assert_eq!(then_vals.len(), tys.len());
    assert_eq!(else_vals.len(), tys.len());
    let then_end = b.cur_block;
    b.emit_op(OP_BRANCH, &[lbl_merge]);
    b.emit_op(OP_LABEL, &[lbl_merge]);
    tys.iter()
        .zip(then_vals.iter().zip(else_vals))
        .map(|(&ty, (&tv, &ev))| b.emit_res(OP_PHI, ty, &[tv, then_end, ev, pre]))
        .collect()
}

/// One workgroup shared-memory array of 256 scalars.
struct Smem {
    var: u32,
    ptr_elem: u32,
    elem_ty: u32,
}

fn smem_array(b: &mut SpirvBuilder, elem_ty: u32, len: u32, iface: &mut Vec<u32>) -> Smem {
    let c_len = b.k(len);
    let arr_ty = b.type_array(elem_ty, c_len);
    let ptr_arr = b.type_pointer(SC_WORKGROUP, arr_ty);
    let ptr_elem = b.type_pointer(SC_WORKGROUP, elem_ty);
    let var = b.global_var(ptr_arr, SC_WORKGROUP);
    iface.push(var);
    Smem {
        var,
        ptr_elem,
        elem_ty,
    }
}

fn smem_ptr(b: &mut SpirvBuilder, s: &Smem, idx: u32) -> u32 {
    b.emit_res(OP_ACCESS_CHAIN, s.ptr_elem, &[s.var, idx])
}

fn smem_load(b: &mut SpirvBuilder, s: &Smem, idx: u32) -> u32 {
    let ptr = smem_ptr(b, s, idx);
    b.emit_res(OP_LOAD, s.elem_ty, &[ptr])
}

fn smem_store(b: &mut SpirvBuilder, s: &Smem, idx: u32, val: u32) {
    let ptr = smem_ptr(b, s, idx);
    b.emit_op(OP_STORE, &[ptr, val]);
}

/// `LexEndo16::from_source_byte` as a 256-entry module-constant `u64` lookup table.
struct LexLut {
    var: u32,
    ptr_elem: u32,
}

fn setup_lex_lut(b: &mut SpirvBuilder, iface: &mut Vec<u32>) -> LexLut {
    let ty_u64 = b.ty_u64;
    let c256 = b.k(256);
    let arr_ty = b.type_array(ty_u64, c256);
    let mut ops = Vec::with_capacity(258);
    let init = b.alloc_id();
    ops.push(arr_ty);
    ops.push(init);
    for byte in 0u8..=255 {
        ops.push(b.k64(LexEndo16::from_source_byte(byte).0));
    }
    push_inst(&mut b.types_consts_globals, OP_CONSTANT_COMPOSITE, &ops);
    let ptr_arr = b.type_pointer(SC_PRIVATE, arr_ty);
    let ptr_elem = b.type_pointer(SC_PRIVATE, ty_u64);
    let var = b.alloc_id();
    push_inst(
        &mut b.types_consts_globals,
        OP_VARIABLE,
        &[ptr_arr, var, SC_PRIVATE, init],
    );
    b.name(var, "kLexEndo16FromByte");
    iface.push(var);
    LexLut { var, ptr_elem }
}

fn lex_lut_load(b: &mut SpirvBuilder, lut: &LexLut, byte: u32) -> u32 {
    let ptr = b.emit_res(OP_ACCESS_CHAIN, lut.ptr_elem, &[lut.var, byte]);
    b.emit_res(OP_LOAD, b.ty_u64, &[ptr])
}

fn lex_combine(b: &mut SpirvBuilder, lhs: u32, rhs: u32) -> u32 {
    b.emit_combine_val(
        MonoidKind::LexEndo16,
        &SpvVal(vec![lhs]),
        &SpvVal(vec![rhs]),
    )
    .0[0]
}

/// `(closes, opens)` bicyclic product.
fn dyck_combine(b: &mut SpirvBuilder, lhs: (u32, u32), rhs: (u32, u32)) -> (u32, u32) {
    let matched = b.umin(lhs.1, rhs.0);
    let closes_sum = b.u(OP_IADD, lhs.0, rhs.0);
    let closes = b.u(OP_ISUB, closes_sum, matched);
    let opens_sum = b.u(OP_IADD, rhs.1, lhs.1);
    let opens = b.u(OP_ISUB, opens_sum, matched);
    (closes, opens)
}

/// `(mul, hash)` rolling-hash product.
fn hash_combine(b: &mut SpirvBuilder, lhs: (u32, u32), rhs: (u32, u32)) -> (u32, u32) {
    let mul = b.q(OP_IMUL, lhs.0, rhs.0);
    let scaled = b.q(OP_IMUL, lhs.1, rhs.0);
    let hash = b.q(OP_IADD, scaled, rhs.1);
    (mul, hash)
}

/// Append one source byte to a running `(mul, hash)` prefix.
fn hash_push_byte(b: &mut SpirvBuilder, acc: (u32, u32), byte: u32) -> (u32, u32) {
    let c_base = b.k64(PolyHashEndo64::DEFAULT_BASE);
    let c1 = b.k64(1);
    let mul = b.q(OP_IMUL, acc.0, c_base);
    let scaled = b.q(OP_IMUL, acc.1, c_base);
    let b64 = b.to64(byte);
    let tok = b.q(OP_IADD, b64, c1);
    let hash = b.q(OP_IADD, scaled, tok);
    (mul, hash)
}

/// Work-efficient (Blelloch) exclusive scan over the 256 lanes of a workgroup.
///
/// `init` is this lane's element (one SSA id per array). After the up-sweep lane 255 holds the
/// workgroup total and `on_total` is emitted inside `if lid == 255`. Returns this lane's exclusive
/// prefix. Emits 16 workgroup barriers, all in uniform control flow.
fn emit_blelloch_exclusive(
    b: &mut SpirvBuilder,
    arrays: &[Smem],
    lid: u32,
    init: &[u32],
    identity: &[u32],
    combine: &dyn Fn(&mut SpirvBuilder, &[u32], &[u32]) -> Vec<u32>,
    on_total: &mut dyn FnMut(&mut SpirvBuilder, &[u32]),
) -> Vec<u32> {
    let tys: Vec<u32> = arrays.iter().map(|a| a.elem_ty).collect();
    for (a, &v) in arrays.iter().zip(init) {
        smem_store(b, a, lid, v);
    }
    b.emit_barrier_workgroup();

    let level_active = |b: &mut SpirvBuilder, stride: u32| -> u32 {
        let mask = b.k(2 * stride - 1);
        let low = b.u(OP_BITWISE_AND, lid, mask);
        b.t(OP_IEQUAL, low, mask)
    };

    // Up-sweep levels 0..=6: lane `lid` folds its left sibling subtree into its own slot.
    let mut own = init.to_vec();
    for d in 0..7u32 {
        let stride = 1u32 << d;
        let active = level_active(b, stride);
        let own_in = own.clone();
        own = if_then(b, active, &tys, &own_in, |b| {
            let c_stride = b.k(stride);
            let left_idx = b.u(OP_ISUB, lid, c_stride);
            let left: Vec<u32> = arrays.iter().map(|a| smem_load(b, a, left_idx)).collect();
            let combined = combine(b, &left, &own_in);
            for (a, &v) in arrays.iter().zip(&combined) {
                smem_store(b, a, lid, v);
            }
            combined
        });
        b.emit_barrier_workgroup();
    }

    // Root: lane 255 owns both the last up-sweep level and the first down-sweep level.
    let c255 = b.k(255);
    let c127 = b.k(127);
    let is_root = b.t(OP_IEQUAL, lid, c255);
    if_then(b, is_root, &[], &[], |b| {
        let left: Vec<u32> = arrays.iter().map(|a| smem_load(b, a, c127)).collect();
        let total = combine(b, &left, &own);
        on_total(b, &total);
        for ((a, &id), &lv) in arrays.iter().zip(identity).zip(&left) {
            smem_store(b, a, c127, id);
            smem_store(b, a, c255, lv);
        }
        Vec::new()
    });
    b.emit_barrier_workgroup();

    // Down-sweep levels 6..=0.
    for d in (0..7u32).rev() {
        let stride = 1u32 << d;
        let active = level_active(b, stride);
        if_then(b, active, &[], &[], |b| {
            let c_stride = b.k(stride);
            let left_idx = b.u(OP_ISUB, lid, c_stride);
            let left: Vec<u32> = arrays.iter().map(|a| smem_load(b, a, left_idx)).collect();
            let cur: Vec<u32> = arrays.iter().map(|a| smem_load(b, a, lid)).collect();
            let right = combine(b, &cur, &left);
            for ((a, &cv), &rv) in arrays.iter().zip(&cur).zip(&right) {
                smem_store(b, a, left_idx, cv);
                smem_store(b, a, lid, rv);
            }
            Vec::new()
        });
        b.emit_barrier_workgroup();
    }

    arrays.iter().map(|a| smem_load(b, a, lid)).collect()
}

// ============================================================================
// Shared preamble & per-thread slot generator
// ============================================================================

struct Pre {
    raw_ptr: u32,
    meta_ptr: u32,
    states_ptr: u32,
    hash_out_ptr: u32,
    summaries_ptr: u32,
    lex_spine_ptr: u32,
    lex_pref_ptr: u32,
    hash_spine_ptr: u32,
    hash_pref_ptr: u32,
    dyck_spine_ptr: u32,
    tile_side_ptr: u32,
    tu_side_ptr: u32,
    n_flat: u32,
    tu_count: u32,
    total_bytes: u32,
    n_tiles: u32,
    flat_wgid: u32,
    lid: u32,
}

/// One flat source slot (`K` per thread) with its exact position-only generator.
struct Slot {
    /// Flat index.
    g: u32,
    /// `bool`: the slot lies inside the wave (`g < n_flat` in a valid workgroup).
    act: u32,
    /// `bool`: the slot is a TU boundary sentinel.
    bnd: u32,
    /// Raw byte (`0..=255`) as `u32`.
    cur: u32,
    /// `LexEndo16` generator (`IDENTITY` when `!act`).
    endo: u32,
    /// TU whose segment contains the slot (the TU *ending* here for a boundary slot).
    tu_idx: u32,
    tu_start: u32,
    tu_end: u32,
}

struct ThreadCtx {
    /// `bool`: this workgroup covers a real tile.
    wg_valid: u32,
    tile_base: u32,
    g0: u32,
    /// `bool`: the thread's first slot lies inside the wave.
    tact: u32,
    tu_idx0: u32,
    tu_start0: u32,
    tu_end0: u32,
    slots: Vec<Slot>,
}

/// Backward `ud-suffix` walk over chained line splices, identical to `LexGenerate`.
/// Returns `bool`: the nearest unspliced byte before `g` inside the TU is `"` or `'`.
fn emit_ud_slow_loop(
    b: &mut SpirvBuilder,
    psb: &PsbU32Layout,
    raw_ptr: u32,
    g: u32,
    tu_start: u32,
) -> u32 {
    let (c0, c1, c2, c3) = (b.k(0), b.k(1), b.k(2), b.k(3));
    let c_true = b.const_bool(true);
    let c_false = b.const_bool(false);
    let c_lf = b.k(b'\n' as u32);
    let c_cr = b.k(b'\r' as u32);
    let c_bslash = b.k(b'\\' as u32);
    let c_dquote = b.k(b'"' as u32);
    let c_squote = b.k(b'\'' as u32);
    let (ty_u32, ty_bool) = (b.ty_u32, b.ty_bool);

    let pre = b.cur_block;
    let (lbl_hdr, lbl_body, lbl_cont, lbl_exit) =
        (b.alloc_id(), b.alloc_id(), b.alloc_id(), b.alloc_id());
    b.emit_op(OP_BRANCH, &[lbl_hdr]);

    b.emit_op(OP_LABEL, &[lbl_hdr]);
    let (cur_id, keep_id, found_id) = (b.alloc_id(), b.alloc_id(), b.alloc_id());
    let (cur_next, keep_next, found_next) = (b.alloc_id(), b.alloc_id(), b.alloc_id());
    push_inst(
        &mut b.functions,
        OP_PHI,
        &[ty_u32, cur_id, g, pre, cur_next, lbl_cont],
    );
    push_inst(
        &mut b.functions,
        OP_PHI,
        &[ty_bool, keep_id, c_true, pre, keep_next, lbl_cont],
    );
    push_inst(
        &mut b.functions,
        OP_PHI,
        &[ty_bool, found_id, c_false, pre, found_next, lbl_cont],
    );
    let still_gt = b.t(OP_UGREATER_THAN, cur_id, tu_start);
    let go = b.and(keep_id, still_gt);
    b.emit_op(OP_LOOP_MERGE, &[lbl_exit, lbl_cont, 0]);
    b.emit_op(OP_BRANCH_CONDITIONAL, &[go, lbl_body, lbl_exit]);

    b.emit_op(OP_LABEL, &[lbl_body]);
    let m1_idx = b.u(OP_ISUB, cur_id, c1);
    let b1 = b.emit_raw_byte_load(psb, raw_ptr, m1_idx);
    let rem = b.u(OP_ISUB, cur_id, tu_start);
    let ge2 = b.t(OP_UGREATER_THAN_EQUAL, rem, c2);
    let ge3 = b.t(OP_UGREATER_THAN_EQUAL, rem, c3);
    let m2_raw = b.u(OP_ISUB, cur_id, c2);
    let m3_raw = b.u(OP_ISUB, cur_id, c3);
    let m2_idx = b.sel(ge2, m2_raw, m1_idx);
    let m3_idx = b.sel(ge3, m3_raw, m1_idx);
    let b2 = b.emit_raw_byte_load(psb, raw_ptr, m2_idx);
    let b3 = b.emit_raw_byte_load(psb, raw_ptr, m3_idx);
    let b1_lf = b.t(OP_IEQUAL, b1, c_lf);
    let b2_bs = b.t(OP_IEQUAL, b2, c_bslash);
    let b2_cr = b.t(OP_IEQUAL, b2, c_cr);
    let b3_bs = b.t(OP_IEQUAL, b3, c_bslash);
    let lf_1 = b.and(b1_lf, ge2);
    let is_lf_sp = b.and(lf_1, b2_bs);
    let crlf_1 = b.and(b1_lf, ge3);
    let crlf_2 = b.and(b3_bs, b2_cr);
    let is_crlf_sp = b.and(crlf_1, crlf_2);
    let any_sp = b.or(is_lf_sp, is_crlf_sp);
    let step_lf = b.sel(is_lf_sp, c2, c0);
    let step = b.sel(is_crlf_sp, c3, step_lf);
    push_inst(&mut b.functions, OP_ISUB, &[ty_u32, cur_next, cur_id, step]);
    push_inst(
        &mut b.functions,
        OP_LOGICAL_OR,
        &[ty_bool, keep_next, any_sp, c_false],
    );
    let not_sp = b.not(any_sp);
    let is_dq = b.t(OP_IEQUAL, b1, c_dquote);
    let is_sq = b.t(OP_IEQUAL, b1, c_squote);
    let is_q = b.or(is_dq, is_sq);
    push_inst(
        &mut b.functions,
        OP_LOGICAL_AND,
        &[ty_bool, found_next, not_sp, is_q],
    );
    b.emit_op(OP_BRANCH, &[lbl_cont]);

    b.emit_op(OP_LABEL, &[lbl_cont]);
    b.emit_op(OP_BRANCH, &[lbl_hdr]);

    b.emit_op(OP_LABEL, &[lbl_exit]);
    found_id
}

/// Binary search `raw_spans[0..num)` for the smallest `m` with `close_m >= g`.
/// Returns `[m, valid(bool), open_m, close_m]` (`valid == false` when there is no such span).
fn emit_span_bsearch(
    b: &mut SpirvBuilder,
    psb: &PsbU32Layout,
    meta_ptr: u32,
    raw_base: u32,
    num: u32,
    g: u32,
) -> Vec<u32> {
    let (c0, c1) = (b.k(0), b.k(1));
    let c_false = b.const_bool(false);
    let (ty_u32, ty_bool) = (b.ty_u32, b.ty_bool);
    let has_spans = b.t(OP_UGREATER_THAN, num, c0);
    if_then(
        b,
        has_spans,
        &[ty_u32, ty_bool, ty_u32, ty_u32],
        &[c0, c_false, c0, c0],
        |b| {
            let pre = b.cur_block;
            let (lbl_hdr, lbl_body, lbl_cont, lbl_exit) =
                (b.alloc_id(), b.alloc_id(), b.alloc_id(), b.alloc_id());
            b.emit_op(OP_BRANCH, &[lbl_hdr]);

            b.emit_op(OP_LABEL, &[lbl_hdr]);
            let (lo_id, hi_id, lo_next, hi_next) =
                (b.alloc_id(), b.alloc_id(), b.alloc_id(), b.alloc_id());
            push_inst(
                &mut b.functions,
                OP_PHI,
                &[ty_u32, lo_id, c0, pre, lo_next, lbl_cont],
            );
            push_inst(
                &mut b.functions,
                OP_PHI,
                &[ty_u32, hi_id, num, pre, hi_next, lbl_cont],
            );
            let keep = b.t(OP_ULESS_THAN, lo_id, hi_id);
            b.emit_op(OP_LOOP_MERGE, &[lbl_exit, lbl_cont, 0]);
            b.emit_op(OP_BRANCH_CONDITIONAL, &[keep, lbl_body, lbl_exit]);

            b.emit_op(OP_LABEL, &[lbl_body]);
            let diff = b.u(OP_ISUB, hi_id, lo_id);
            let half = b.u(OP_SHIFT_RIGHT_LOGICAL, diff, c1);
            let mid = b.u(OP_IADD, lo_id, half);
            let mid2 = b.u(OP_SHIFT_LEFT_LOGICAL, mid, c1);
            let mid_off = b.u(OP_IADD, raw_base, mid2);
            let close_off = b.u(OP_IADD, mid_off, c1);
            let close_mid = b.emit_u32_psb_load(psb, meta_ptr, close_off);
            let close_lt = b.t(OP_ULESS_THAN, close_mid, g);
            let mid_p1 = b.u(OP_IADD, mid, c1);
            push_inst(
                &mut b.functions,
                OP_SELECT,
                &[ty_u32, lo_next, close_lt, mid_p1, lo_id],
            );
            push_inst(
                &mut b.functions,
                OP_SELECT,
                &[ty_u32, hi_next, close_lt, hi_id, mid],
            );
            b.emit_op(OP_BRANCH, &[lbl_cont]);

            b.emit_op(OP_LABEL, &[lbl_cont]);
            b.emit_op(OP_BRANCH, &[lbl_hdr]);

            b.emit_op(OP_LABEL, &[lbl_exit]);
            let valid = b.t(OP_ULESS_THAN, lo_id, num);
            let safe = b.sel(valid, lo_id, c0);
            let safe2 = b.u(OP_SHIFT_LEFT_LOGICAL, safe, c1);
            let open_idx = b.u(OP_IADD, raw_base, safe2);
            let close_idx = b.u(OP_IADD, open_idx, c1);
            let open = b.emit_u32_psb_load(psb, meta_ptr, open_idx);
            let close = b.emit_u32_psb_load(psb, meta_ptr, close_idx);
            vec![lo_id, valid, open, close]
        },
    )
}

/// Emit the `K` per-slot generators of this thread: TU / raw-span context, line splices,
/// `ud-suffix` guard and the `LexEndo16` element of every slot, exactly as `LexGenerate` defines
/// them per flat index.
fn emit_thread_slots(
    b: &mut SpirvBuilder,
    p: &Pre,
    cfg: FusedTileConfig,
    psb: &PsbU32Layout,
    lut: &LexLut,
) -> ThreadCtx {
    let k = cfg.bytes_per_thread();
    let w = cfg.words_per_thread;
    let (ty_u32, ty_bool) = (b.ty_u32, b.ty_bool);
    let (c0, c1, c2, c3) = (b.k(0), b.k(1), b.k(2), b.k(3));

    let wg_valid = b.t(OP_ULESS_THAN, p.flat_wgid, p.n_tiles);
    let c_tile_shift = b.k(cfg.tile_shift());
    let tile_base = b.u(OP_SHIFT_LEFT_LOGICAL, p.flat_wgid, c_tile_shift);
    let c_k_shift = b.k(k.trailing_zeros());
    let lid_k = b.u(OP_SHIFT_LEFT_LOGICAL, p.lid, c_k_shift);
    let g0 = b.u(OP_IADD, tile_base, lid_k);
    let g0_in = b.t(OP_ULESS_THAN, g0, p.n_flat);
    let tact = b.and(wg_valid, g0_in);

    // Window of `w + 2` raw words: one before, `w` own, one after (clamped into the wave).
    let n_m1 = b.u(OP_ISUB, p.n_flat, c1);
    let last_word = b.u(OP_SHIFT_RIGHT_LOGICAL, n_m1, c2);
    let w0 = b.u(OP_SHIFT_RIGHT_LOGICAL, g0, c2);
    let mut words = Vec::with_capacity((w + 2) as usize);
    for i in 0..(w + 2) {
        let idx_raw = match i {
            0 => b.u(OP_ISUB, w0, c1),
            1 => w0,
            _ => {
                let off = b.k(i - 1);
                b.u(OP_IADD, w0, off)
            }
        };
        let clamped = b.umin(idx_raw, last_word);
        let safe = b.sel(wg_valid, clamped, c0);
        words.push(b.emit_u32_psb_load(psb, p.raw_ptr, safe));
    }
    // Window byte `q` is flat byte `g0 - 4 + q`.
    let c_ff = b.k(0xFF);
    let mut bytes = Vec::with_capacity((k + 8) as usize);
    for q in 0..(k + 8) {
        let word = words[(q / 4) as usize];
        let shifted = if q % 4 == 0 {
            word
        } else {
            let sh = b.k(8 * (q % 4));
            b.u(OP_SHIFT_RIGHT_LOGICAL, word, sh)
        };
        bytes.push(b.u(OP_BITWISE_AND, shifted, c_ff));
    }
    let c_lf = b.k(b'\n' as u32);
    let c_cr = b.k(b'\r' as u32);
    let c_bslash = b.k(b'\\' as u32);
    let c_dquote = b.k(b'"' as u32);
    let c_squote = b.k(b'\'' as u32);
    let is_lf: Vec<u32> = bytes.iter().map(|&x| b.t(OP_IEQUAL, x, c_lf)).collect();
    let is_cr: Vec<u32> = bytes.iter().map(|&x| b.t(OP_IEQUAL, x, c_cr)).collect();
    let is_bs: Vec<u32> = bytes.iter().map(|&x| b.t(OP_IEQUAL, x, c_bslash)).collect();

    // TU segment of the first slot.
    let pre_blk = b.cur_block;
    let (_lbl, tu_idx0, tu_start0, tu_end0, _is_bnd) =
        b.emit_bsearch_tu(psb, pre_blk, p.meta_ptr, p.tu_count, g0);

    // Sparse raw-string span at or after the first slot.
    let num_idx = b.u(OP_IADD, p.tu_count, c1);
    let num_spans = b.emit_u32_psb_load(psb, p.meta_ptr, num_idx);
    let raw_base = b.u(OP_IADD, p.tu_count, c2);
    let span = emit_span_bsearch(b, psb, p.meta_ptr, raw_base, num_spans, g0);
    let (mut sp_m, mut sp_valid, mut sp_open, mut sp_close) = (span[0], span[1], span[2], span[3]);

    let c_identity = b.k64(LexEndo16::IDENTITY.0);
    let c_reset = b.k64(LexEndo16::tu_boundary_reset().0);
    let c_const_code = b.k64(LexEndo16::constant(lex_state::CODE).0);
    let c_const_str = b.k64(LexEndo16::constant(lex_state::STR).0);
    let c_clear_nib0 = b.k64(!0xFu64);
    let c_ident_nib0 = b.k64(lex_state::IDENT as u64);
    let c_f = b.k(0xF);
    let c4 = b.k(4);
    let c_false = b.const_bool(false);

    let (mut tu_idx, mut tu_start, mut tu_end) = (tu_idx0, tu_start0, tu_end0);
    let mut slots = Vec::with_capacity(k as usize);
    for j in 0..k {
        let g = if j == 0 {
            g0
        } else {
            let cj = b.k(j);
            b.u(OP_IADD, g0, cj)
        };
        let g_in = b.t(OP_ULESS_THAN, g, p.n_flat);
        let act = b.and(wg_valid, g_in);
        let at_end = b.t(OP_IEQUAL, g, tu_end);
        let bnd = b.and(act, at_end);

        let q = (4 + j) as usize;
        let cur = bytes[q];
        let off = b.u(OP_ISUB, g, tu_start);
        let has_p1 = b.t(OP_UGREATER_THAN_EQUAL, off, c1);
        let has_p2 = b.t(OP_UGREATER_THAN_EQUAL, off, c2);
        let has_p3 = b.t(OP_UGREATER_THAN_EQUAL, off, c3);
        let rem = b.u(OP_ISUB, tu_end, g);
        let has_n1 = b.t(OP_UGREATER_THAN, rem, c1);
        let has_n2 = b.t(OP_UGREATER_THAN, rem, c2);

        // Phase-2 line splice membership (`\` LF, `\` CR LF), bounded by the TU.
        let t1 = b.and(is_bs[q], has_n1);
        let sp0_lf = b.and(t1, is_lf[q + 1]);
        let t2 = b.and(is_bs[q], has_n2);
        let t3 = b.and(is_cr[q + 1], is_lf[q + 2]);
        let sp0_crlf = b.and(t2, t3);
        let t4 = b.and(has_p1, is_bs[q - 1]);
        let sp1_lf = b.and(t4, is_lf[q]);
        let t5 = b.and(t4, has_n1);
        let t6 = b.and(is_cr[q], is_lf[q + 1]);
        let sp1_crlf = b.and(t5, t6);
        let t7 = b.and(has_p2, is_bs[q - 2]);
        let t8 = b.and(is_cr[q - 1], is_lf[q]);
        let sp2_crlf = b.and(t7, t8);
        let o1 = b.or(sp0_lf, sp0_crlf);
        let o2 = b.or(sp1_lf, sp1_crlf);
        let o3 = b.or(o1, o2);
        let spliced = b.or(o3, sp2_crlf);

        // Base generator and post-literal `ud-suffix` guard.
        let base = lex_lut_load(b, lut, cur);
        let base32 = b.to32(base);
        let nib0 = b.u(OP_BITWISE_AND, base32, c_f);
        let nib0_m1 = b.u(OP_ISUB, nib0, c1);
        let is_alpha = b.t(OP_ULESS_THAN, nib0_m1, c4);
        let need_ud = b.and(is_alpha, has_p1);
        // The byte before is the end of a line splice: walk back over the whole splice chain.
        let prev_lf_sp = b.and(has_p2, is_bs[q - 2]);
        let prev_crlf_a = b.and(has_p3, is_bs[q - 3]);
        let prev_crlf_sp = b.and(prev_crlf_a, is_cr[q - 2]);
        let prev_any = b.or(prev_lf_sp, prev_crlf_sp);
        let prev_sp = b.and(is_lf[q - 1], prev_any);
        let m1_dq = b.t(OP_IEQUAL, bytes[q - 1], c_dquote);
        let m1_sq = b.t(OP_IEQUAL, bytes[q - 1], c_squote);
        let m1_quote = b.or(m1_dq, m1_sq);
        let trig_a = b.and(need_ud, prev_sp);
        let trigger = b.and(trig_a, act);
        let found_slow = if_then(b, trigger, &[ty_bool], &[c_false], |b| {
            vec![emit_ud_slow_loop(b, psb, p.raw_ptr, g, tu_start)]
        })[0];
        let found_sel = b.selb(prev_sp, found_slow, m1_quote);
        let found = b.and(found_sel, need_ud);
        let cleared = b.q(OP_BITWISE_AND, base, c_clear_nib0);
        let overridden = b.q(OP_BITWISE_OR, cleared, c_ident_nib0);
        let e_ud = b.sel64(found, overridden, base);
        let e_sp = b.sel64(spliced, c_identity, e_ud);

        // Sparse raw-string span override.
        let ge_open = b.t(OP_UGREATER_THAN_EQUAL, g, sp_open);
        let le_close = b.t(OP_ULESS_THAN_EQUAL, g, sp_close);
        let in_rng = b.and(ge_open, le_close);
        let in_span = b.and(sp_valid, in_rng);
        let is_close = b.t(OP_IEQUAL, g, sp_close);
        let span_endo = b.sel64(is_close, c_const_code, c_const_str);
        let e_span = b.sel64(in_span, span_endo, e_sp);
        let e_bnd = b.sel64(bnd, c_reset, e_span);
        let endo = b.sel64(act, e_bnd, c_identity);

        slots.push(Slot {
            g,
            act,
            bnd,
            cur,
            endo,
            tu_idx,
            tu_start,
            tu_end,
        });

        if j + 1 < k {
            // Rare: step the TU segment past a boundary and/or the raw span past its closer.
            let hit_a = b.and(sp_valid, is_close);
            let span_hit = b.and(hit_a, act);
            let rare = b.or(bnd, span_hit);
            let (tu_idx_in, tu_start_in, tu_end_in) = (tu_idx, tu_start, tu_end);
            let (sp_m_in, sp_valid_in, sp_open_in, sp_close_in) =
                (sp_m, sp_valid, sp_open, sp_close);
            let next = if_then(
                b,
                rare,
                &[ty_u32, ty_u32, ty_u32, ty_u32, ty_bool, ty_u32, ty_u32],
                &[
                    tu_idx_in,
                    tu_start_in,
                    tu_end_in,
                    sp_m_in,
                    sp_valid_in,
                    sp_open_in,
                    sp_close_in,
                ],
                |b| {
                    let n_idx = b.u(OP_IADD, tu_idx_in, c1);
                    let idx_p2 = b.u(OP_IADD, tu_idx_in, c2);
                    let seg_i = b.umin(idx_p2, p.tu_count);
                    let seg_end = b.emit_u32_psb_load(psb, p.meta_ptr, seg_i);
                    let has_bound = b.t(OP_ULESS_THAN, idx_p2, p.tu_count);
                    let seg_end_m1 = b.u(OP_ISUB, seg_end, c1);
                    let n_end = b.sel(has_bound, seg_end_m1, seg_end);
                    let g_p1 = b.u(OP_IADD, g, c1);
                    let o_idx = b.sel(bnd, n_idx, tu_idx_in);
                    let o_start = b.sel(bnd, g_p1, tu_start_in);
                    let o_end = b.sel(bnd, n_end, tu_end_in);

                    let n_m = b.u(OP_IADD, sp_m_in, c1);
                    let n_in = b.t(OP_ULESS_THAN, n_m, num_spans);
                    let n_valid = b.and(span_hit, n_in);
                    let n_m2 = b.u(OP_SHIFT_LEFT_LOGICAL, n_m, c1);
                    let n_off = b.u(OP_IADD, raw_base, n_m2);
                    let open_i = b.sel(n_valid, n_off, c0);
                    let n_off_p1 = b.u(OP_IADD, n_off, c1);
                    let close_i = b.sel(n_valid, n_off_p1, c0);
                    let n_open = b.emit_u32_psb_load(psb, p.meta_ptr, open_i);
                    let n_close = b.emit_u32_psb_load(psb, p.meta_ptr, close_i);
                    let o_m = b.sel(span_hit, n_m, sp_m_in);
                    let o_valid = b.selb(span_hit, n_valid, sp_valid_in);
                    let o_open = b.sel(span_hit, n_open, sp_open_in);
                    let o_close = b.sel(span_hit, n_close, sp_close_in);
                    vec![o_idx, o_start, o_end, o_m, o_valid, o_open, o_close]
                },
            );
            tu_idx = next[0];
            tu_start = next[1];
            tu_end = next[2];
            sp_m = next[3];
            sp_valid = next[4];
            sp_open = next[5];
            sp_close = next[6];
        }
    }

    ThreadCtx {
        wg_valid,
        tile_base,
        g0,
        tact,
        tu_idx0,
        tu_start0,
        tu_end0,
        slots,
    }
}

// ============================================================================
// Pass A: tile reduce
// ============================================================================

fn emit_tile_reduce(
    b: &mut SpirvBuilder,
    p: &Pre,
    cfg: FusedTileConfig,
    psb: &PsbU32Layout,
    iface: &mut Vec<u32>,
) {
    let with_hash = cfg.compute_hash_index;
    let ty_u64 = b.ty_u64;
    let lex_ml = b.setup_monoid_layout(MonoidKind::LexEndo16, false);
    let hash_ml = with_hash.then(|| b.setup_monoid_layout(MonoidKind::PolyHashEndo64, false));
    let lut = setup_lex_lut(b, iface);
    let ctx = emit_thread_slots(b, p, cfg, psb, &lut);

    // Thread element: the composition of its `K` byte generators, in registers.
    let mut acc = ctx.slots[0].endo;
    for slot in &ctx.slots[1..] {
        acc = lex_combine(b, acc, slot.endo);
    }
    let mut init = vec![acc];
    let mut identity = vec![b.k64(LexEndo16::IDENTITY.0)];
    let mut arrays = vec![smem_array(b, ty_u64, WORKGROUP_SIZE, iface)];
    if with_hash {
        let mut h = (b.k64(PolyHashEndo64::IDENTITY.mul), b.k64(PolyHashEndo64::IDENTITY.hash));
        identity.push(h.0);
        identity.push(h.1);
        for slot in &ctx.slots {
            let not_bnd = b.not(slot.bnd);
            let live = b.and(slot.act, not_bnd);
            let pushed = hash_push_byte(b, h, slot.cur);
            h = (b.sel64(live, pushed.0, h.0), b.sel64(live, pushed.1, h.1));
        }
        init.push(h.0);
        init.push(h.1);
        arrays.push(smem_array(b, ty_u64, WORKGROUP_SIZE, iface));
        arrays.push(smem_array(b, ty_u64, WORKGROUP_SIZE, iface));
    }

    let combine = move |b: &mut SpirvBuilder, l: &[u32], r: &[u32]| -> Vec<u32> {
        let mut out = vec![lex_combine(b, l[0], r[0])];
        if with_hash {
            let h = hash_combine(b, (l[1], l[2]), (r[1], r[2]));
            out.push(h.0);
            out.push(h.1);
        }
        out
    };
    let wg_valid = ctx.wg_valid;
    let mut on_total = |b: &mut SpirvBuilder, total: &[u32]| {
        if_then(b, wg_valid, &[], &[], |b| {
            b.emit_psb_store(&lex_ml, p.lex_spine_ptr, p.flat_wgid, &SpvVal(vec![total[0]]));
            if let Some(hml) = &hash_ml {
                b.emit_psb_store(
                    hml,
                    p.hash_spine_ptr,
                    p.flat_wgid,
                    &SpvVal(vec![total[1], total[2]]),
                );
            }
            Vec::new()
        });
    };
    let excl = emit_blelloch_exclusive(
        b,
        &arrays,
        p.lid,
        &init,
        &identity,
        &combine,
        &mut on_total,
    );

    if_then(b, ctx.tact, &[], &[], |b| {
        let c8 = b.k(8);
        let wg_base = b.u(OP_SHIFT_LEFT_LOGICAL, p.flat_wgid, c8);
        let idx = b.u(OP_IADD, wg_base, p.lid);
        b.emit_psb_store(&lex_ml, p.lex_pref_ptr, idx, &SpvVal(vec![excl[0]]));
        if let Some(hml) = &hash_ml {
            b.emit_psb_store(hml, p.hash_pref_ptr, idx, &SpvVal(vec![excl[1], excl[2]]));
        }
        Vec::new()
    });
    b.emit_op(OP_RETURN, &[]);
}

// ============================================================================
// Pass B: fused propagate
// ============================================================================

const DELIMS: [(u8, u8); 3] = [(b'{', b'}'), (b'(', b')'), (b'[', b']')];

fn emit_tile_propagate(
    b: &mut SpirvBuilder,
    p: &Pre,
    cfg: FusedTileConfig,
    psb: &PsbU32Layout,
    iface: &mut Vec<u32>,
) {
    let with_hash = cfg.compute_hash_index;
    let k = cfg.bytes_per_thread() as usize;
    let ty_u32 = b.ty_u32;
    let lex_ml = b.setup_monoid_layout(MonoidKind::LexEndo16, false);
    let dyck_ml = b.setup_monoid_layout(MonoidKind::BicyclicDyck, false);
    let hash_ml = with_hash.then(|| b.setup_monoid_layout(MonoidKind::PolyHashEndo64, false));
    let lut = setup_lex_lut(b, iface);
    let ctx = emit_thread_slots(b, p, cfg, psb, &lut);
    let (c0, c1, c2, c3, c8) = (b.k(0), b.k(1), b.k(2), b.k(3), b.k(8));
    let c_f = b.k(0xF);

    // Exact lexical state entering this thread: `spine[tile] ⊗ prefix[thread]` applied to CODE.
    let tile_i = b.sel(ctx.wg_valid, p.flat_wgid, c0);
    let wg_base = b.u(OP_SHIFT_LEFT_LOGICAL, p.flat_wgid, c8);
    let thread_raw = b.u(OP_IADD, wg_base, p.lid);
    let thread_i = b.sel(ctx.tact, thread_raw, c0);
    let tile_endo = b.emit_psb_load(&lex_ml, p.lex_spine_ptr, tile_i).0[0];
    let tile_endo32 = b.to32(tile_endo);
    let s_tile = b.u(OP_BITWISE_AND, tile_endo32, c_f);
    let pref_endo = b.emit_psb_load(&lex_ml, p.lex_pref_ptr, thread_i).0[0];
    let apply = |b: &mut SpirvBuilder, endo: u32, state: u32| -> u32 {
        let sh = b.u(OP_SHIFT_LEFT_LOGICAL, state, c2);
        let shifted = b.q(OP_SHIFT_RIGHT_LOGICAL, endo, sh);
        let lo = b.to32(shifted);
        b.u(OP_BITWISE_AND, lo, c_f)
    };
    let mut st_run = apply(b, pref_endo, s_tile);

    // Per-slot exact states (0 for boundary sentinels and padding) in registers.
    let mut states = Vec::with_capacity(k);
    for slot in &ctx.slots {
        let next = apply(b, slot.endo, st_run);
        states.push(b.sel(slot.act, next, c0));
        st_run = b.sel(slot.act, next, st_run);
    }

    // `states_out`: one packed little-endian word per 4 slots, written exactly once.
    let w0 = b.u(OP_SHIFT_RIGHT_LOGICAL, ctx.g0, c2);
    for wi in 0..cfg.words_per_thread {
        let base = (wi * 4) as usize;
        let mut packed = states[base];
        for lane in 1..4usize {
            let sh = b.k(8 * lane as u32);
            let shifted = b.u(OP_SHIFT_LEFT_LOGICAL, states[base + lane], sh);
            packed = b.u(OP_BITWISE_OR, packed, shifted);
        }
        let word_idx = if wi == 0 {
            w0
        } else {
            let cwi = b.k(wi);
            b.u(OP_IADD, w0, cwi)
        };
        let base_slot_g = ctx.slots[base].g;
        let full_word = ctx.slots[base + 3].act;
        if_then(b, ctx.slots[base].act, &[], &[], |b| {
            let partial = b.not(full_word);
            let to_store = if_then(b, partial, &[ty_u32], &[packed], |b| {
                // Partial tail word (1..=3 active bytes): preserve caller bytes at `>= n_flat`.
                let rem_bytes = b.u(OP_ISUB, p.n_flat, base_slot_g);
                let rem_bits = b.u(OP_SHIFT_LEFT_LOGICAL, rem_bytes, c3);
                let one_sh = b.u(OP_SHIFT_LEFT_LOGICAL, c1, rem_bits);
                let low_mask = b.u(OP_ISUB, one_sh, c1);
                let high_mask = b.emit_res(OP_NOT, ty_u32, &[low_mask]);
                let prev_word = b.emit_u32_psb_load(psb, p.states_ptr, word_idx);
                let kept_hi = b.u(OP_BITWISE_AND, prev_word, high_mask);
                let masked_lo = b.u(OP_BITWISE_AND, packed, low_mask);
                vec![b.u(OP_BITWISE_OR, kept_hi, masked_lo)]
            })[0];
            b.emit_u32_psb_store(psb, p.states_ptr, word_idx, to_store);
            Vec::new()
        });
    }

    // `hash_out`: every per-byte `PolyHashEndo64` prefix, written exactly once.
    if let Some(hml) = &hash_ml {
        let tile_h = b.emit_psb_load(hml, p.hash_spine_ptr, tile_i);
        let pref_h = b.emit_psb_load(hml, p.hash_pref_ptr, thread_i);
        let mut h = hash_combine(b, (tile_h.0[0], tile_h.0[1]), (pref_h.0[0], pref_h.0[1]));
        for slot in &ctx.slots {
            let not_bnd = b.not(slot.bnd);
            let live = b.and(slot.act, not_bnd);
            let pushed = hash_push_byte(b, h, slot.cur);
            if_then(b, live, &[], &[], |b| {
                // Concatenated byte index = flat index minus the boundaries before it.
                let concat = b.u(OP_ISUB, slot.g, slot.tu_idx);
                let out_idx = b.u(OP_IADD, concat, c1);
                b.emit_psb_store(hml, p.hash_out_ptr, out_idx, &SpvVal(vec![pushed.0, pushed.1]));
                Vec::new()
            });
            h = (b.sel64(live, pushed.0, h.0), b.sel64(live, pushed.1, h.1));
        }
    }

    // Code-only 3-lane `BicyclicDyck` slot elements; a boundary drains its TU (`closes = len`).
    let mut elems: Vec<[(u32, u32); 3]> = Vec::with_capacity(k);
    for (slot, &st) in ctx.slots.iter().zip(&states) {
        let is_code = b.t(OP_IEQUAL, st, c0);
        let not_bnd = b.not(slot.bnd);
        let live_a = b.and(slot.act, not_bnd);
        let live = b.and(live_a, is_code);
        let tu_len = b.u(OP_ISUB, slot.tu_end, slot.tu_start);
        let mut lanes = [(c0, c0); 3];
        for (lane, (open_ch, close_ch)) in DELIMS.into_iter().enumerate() {
            let c_open = b.k(open_ch as u32);
            let c_close = b.k(close_ch as u32);
            let eq_o = b.t(OP_IEQUAL, slot.cur, c_open);
            let eq_c = b.t(OP_IEQUAL, slot.cur, c_close);
            let is_o = b.and(live, eq_o);
            let is_c = b.and(live, eq_c);
            let opens = b.sel(is_o, c1, c0);
            let closes_live = b.sel(is_c, c1, c0);
            let closes = b.sel(slot.bnd, tu_len, closes_live);
            lanes[lane] = (closes, opens);
        }
        elems.push(lanes);
    }
    let mut delta = elems[0];
    for e in &elems[1..] {
        for lane in 0..3 {
            delta[lane] = dyck_combine(b, delta[lane], e[lane]);
        }
    }

    // Shared memory: 3-lane Dyck scan arrays + `[A; 3]`, `[B; 3]` running-depth maxima.
    let arrays: Vec<Smem> = (0..6)
        .map(|_| smem_array(b, ty_u32, WORKGROUP_SIZE, iface))
        .collect();
    let maxes = smem_array(b, ty_u32, 6, iface);
    let is_lid0 = b.t(OP_IEQUAL, p.lid, c0);
    if_then(b, is_lid0, &[], &[], |b| {
        for i in 0..6 {
            let ci = b.k(i);
            smem_store(b, &maxes, ci, c0);
        }
        Vec::new()
    });

    let init: Vec<u32> = delta.iter().flat_map(|&(c, o)| [c, o]).collect();
    let identity = vec![c0; 6];
    let combine = |b: &mut SpirvBuilder, l: &[u32], r: &[u32]| -> Vec<u32> {
        let mut out = Vec::with_capacity(6);
        for lane in 0..3 {
            let v = dyck_combine(b, (l[2 * lane], l[2 * lane + 1]), (r[2 * lane], r[2 * lane + 1]));
            out.push(v.0);
            out.push(v.1);
        }
        out
    };
    let wg_valid = ctx.wg_valid;
    let lane_stride = b.u(OP_IADD, p.n_tiles, c1);
    let mut on_total = |b: &mut SpirvBuilder, total: &[u32]| {
        if_then(b, wg_valid, &[], &[], |b| {
            for lane in 0..3u32 {
                let c_lane = b.k(lane);
                let lane_base = b.u(OP_IMUL, lane_stride, c_lane);
                let idx = b.u(OP_IADD, lane_base, p.flat_wgid);
                let l = lane as usize;
                b.emit_psb_store(
                    &dyck_ml,
                    p.dyck_spine_ptr,
                    idx,
                    &SpvVal(vec![total[2 * l], total[2 * l + 1]]),
                );
            }
            // Lane drains between the concatenated lanes: no lane can hold more opens than bytes.
            let is_tile0 = b.t(OP_IEQUAL, p.flat_wgid, c0);
            if_then(b, is_tile0, &[], &[], |b| {
                let drain = SpvVal(vec![p.total_bytes, c0]);
                b.emit_psb_store(&dyck_ml, p.dyck_spine_ptr, p.n_tiles, &drain);
                let two_strides = b.u(OP_SHIFT_LEFT_LOGICAL, lane_stride, c1);
                let drain1 = b.u(OP_ISUB, two_strides, c1);
                b.emit_psb_store(&dyck_ml, p.dyck_spine_ptr, drain1, &drain);
                Vec::new()
            });
            Vec::new()
        });
    };
    let excl = emit_blelloch_exclusive(
        b,
        &arrays,
        p.lid,
        &init,
        &identity,
        &combine,
        &mut on_total,
    );

    // Second register walk from the exact in-tile prefix. Slots before the tile's first TU
    // boundary ("pre") depend on the not-yet-scanned tile prefix, so they only reduce
    // `A = max opens` and `B = max (opens - closes)`; slots after it are exact already.
    let start_le = b.t(OP_ULESS_THAN_EQUAL, ctx.tu_start0, ctx.tile_base);
    let first_bnd = b.sel(start_le, ctx.tu_end0, ctx.g0);
    let c_bias = b.k(NET_DEPTH_BIAS);
    let c12 = b.k(12);
    let c6 = b.k(FUSED_TU_SIDE_ELEMS);
    let mut run = [(excl[0], excl[1]), (excl[2], excl[3]), (excl[4], excl[5])];
    let mut a_max = [c0; 3];
    let mut b_max = [c0; 3];
    let mut post_max = [c0; 3];
    let mut post_tu = c0;
    let sum_max_ptr = |b: &mut SpirvBuilder, tu: u32, lane: u32| -> u32 {
        // summaries[(tu * 3 + lane) * 4 + 2]
        let tu12 = b.u(OP_IMUL, tu, c12);
        let off = b.k(lane * 4 + 2);
        let idx = b.u(OP_IADD, tu12, off);
        b.emit_u32_psb_ptr(psb, p.summaries_ptr, idx)
    };
    for (slot, elem) in ctx.slots.iter().zip(&elems) {
        for lane in 0..3 {
            run[lane] = dyck_combine(b, run[lane], elem[lane]);
        }
        let before = b.t(OP_ULESS_THAN, slot.g, first_bnd);
        let pre = b.and(slot.act, before);
        let not_pre = b.not(pre);
        let not_bnd = b.not(slot.bnd);
        let post_a = b.and(slot.act, not_pre);
        let post = b.and(post_a, not_bnd);
        for lane in 0..3 {
            let (closes, opens) = run[lane];
            let a_new = b.umax(a_max[lane], opens);
            a_max[lane] = b.sel(pre, a_new, a_max[lane]);
            let net = b.u(OP_ISUB, opens, closes);
            let net_biased = b.u(OP_IADD, net, c_bias);
            let b_new = b.umax(b_max[lane], net_biased);
            b_max[lane] = b.sel(pre, b_new, b_max[lane]);
            let m_new = b.umax(post_max[lane], opens);
            post_max[lane] = b.sel(post, m_new, post_max[lane]);
        }
        post_tu = b.sel(post, slot.tu_idx, post_tu);

        // Rare: a TU ends at or right after this slot.
        let g_p1 = b.u(OP_IADD, slot.g, c1);
        let next_is_end = b.t(OP_IEQUAL, g_p1, slot.tu_end);
        let live = b.and(slot.act, not_bnd);
        let last = b.and(live, next_is_end);
        let rare = b.or(slot.bnd, last);
        let run_now = run;
        let post_now = post_max;
        if_then(b, rare, &[], &[], |b| {
            if_then(b, slot.bnd, &[], &[], |b| {
                // Flush the exact running-depth maximum of the TU that ends here, and capture the
                // in-tile prefix at the boundary as the base of the TU that starts after it.
                let next_tu = b.u(OP_IADD, slot.tu_idx, c1);
                let next_base = b.u(OP_IMUL, next_tu, c6);
                for lane in 0..3u32 {
                    let ptr = sum_max_ptr(b, slot.tu_idx, lane);
                    b.atomic_umax(ptr, post_now[lane as usize]);
                    let off = b.k(3 + lane);
                    let idx = b.u(OP_IADD, next_base, off);
                    let (c, o) = run_now[lane as usize];
                    b.emit_psb_store(&dyck_ml, p.tu_side_ptr, idx, &SpvVal(vec![c, o]));
                }
                Vec::new()
            });
            if_then(b, last, &[], &[], |b| {
                // Last byte of a TU: capture the in-tile prefix at the TU end.
                let tu_base = b.u(OP_IMUL, slot.tu_idx, c6);
                for lane in 0..3u32 {
                    let off = b.k(lane);
                    let idx = b.u(OP_IADD, tu_base, off);
                    let (c, o) = run_now[lane as usize];
                    b.emit_psb_store(&dyck_ml, p.tu_side_ptr, idx, &SpvVal(vec![c, o]));
                }
                Vec::new()
            });
            Vec::new()
        });
        for m in &mut post_max {
            *m = b.sel(slot.bnd, c0, *m);
        }
    }

    // Exact maxima still pending for a TU that started inside this tile.
    let any01 = b.u(OP_BITWISE_OR, post_max[0], post_max[1]);
    let any012 = b.u(OP_BITWISE_OR, any01, post_max[2]);
    let any_post = b.t(OP_INOT_EQUAL, any012, c0);
    if_then(b, any_post, &[], &[], |b| {
        for lane in 0..3u32 {
            let ptr = sum_max_ptr(b, post_tu, lane);
            b.atomic_umax(ptr, post_max[lane as usize]);
        }
        Vec::new()
    });

    // Workgroup reduce of the "pre" maxima: one side record per tile instead of per-byte atomics.
    let any_a01 = b.u(OP_BITWISE_OR, a_max[0], a_max[1]);
    let any_a = b.u(OP_BITWISE_OR, any_a01, a_max[2]);
    let any_b01 = b.u(OP_BITWISE_OR, b_max[0], b_max[1]);
    let any_b = b.u(OP_BITWISE_OR, any_b01, b_max[2]);
    let any_ab = b.u(OP_BITWISE_OR, any_a, any_b);
    let any_pre = b.t(OP_INOT_EQUAL, any_ab, c0);
    if_then(b, any_pre, &[], &[], |b| {
        for lane in 0..3u32 {
            let ca = b.k(lane);
            let pa = smem_ptr(b, &maxes, ca);
            b.atomic_umax_wg(pa, a_max[lane as usize]);
            let cb = b.k(3 + lane);
            let pb = smem_ptr(b, &maxes, cb);
            b.atomic_umax_wg(pb, b_max[lane as usize]);
        }
        Vec::new()
    });
    b.emit_barrier_workgroup();

    let write_side = b.and(is_lid0, ctx.wg_valid);
    if_then(b, write_side, &[], &[], |b| {
        let side_base = b.u(OP_SHIFT_LEFT_LOGICAL, p.flat_wgid, c3);
        b.emit_u32_psb_store(psb, p.tile_side_ptr, side_base, ctx.tu_idx0);
        let pad_idx = b.u(OP_IADD, side_base, c1);
        b.emit_u32_psb_store(psb, p.tile_side_ptr, pad_idx, c0);
        for lane in 0..3u32 {
            let ca = b.k(lane);
            let a = smem_load(b, &maxes, ca);
            let cb = b.k(3 + lane);
            let bv = smem_load(b, &maxes, cb);
            let off_a = b.k(2 + 2 * lane);
            let idx_a = b.u(OP_IADD, side_base, off_a);
            b.emit_u32_psb_store(psb, p.tile_side_ptr, idx_a, a);
            let off_b = b.k(3 + 2 * lane);
            let idx_b = b.u(OP_IADD, side_base, off_b);
            b.emit_u32_psb_store(psb, p.tile_side_ptr, idx_b, bv);
        }
        Vec::new()
    });
    b.emit_op(OP_RETURN, &[]);
}

// ============================================================================
// Finalize: per-tile maxima + per-TU totals
// ============================================================================

fn emit_finalize(b: &mut SpirvBuilder, p: &Pre, cfg: FusedTileConfig, psb: &PsbU32Layout) {
    let dyck_ml = b.setup_monoid_layout(MonoidKind::BicyclicDyck, false);
    let (c0, c1, c3) = (b.k(0), b.k(1), b.k(3));
    let limit = b.umax(p.n_tiles, p.tu_count);
    let (in_bounds, gid) = b.emit_2d_bounds_check(p.flat_wgid, p.lid, limit);
    let lane_stride = b.u(OP_IADD, p.n_tiles, c1);
    let c12 = b.k(12);
    let c6 = b.k(FUSED_TU_SIDE_ELEMS);
    let c31 = b.k(31);
    let c_bias = b.k(NET_DEPTH_BIAS);
    let c_tile_shift = b.k(cfg.tile_shift());

    // Tile job: exact running-depth maximum of the tile's slots before its first TU boundary.
    let is_tile_a = b.t(OP_ULESS_THAN, gid, p.n_tiles);
    let is_tile = b.and(in_bounds, is_tile_a);
    if_then(b, is_tile, &[], &[], |b| {
        let side_base = b.u(OP_SHIFT_LEFT_LOGICAL, gid, c3);
        let first_tu = b.emit_u32_psb_load(psb, p.tile_side_ptr, side_base);
        let tu12 = b.u(OP_IMUL, first_tu, c12);
        for lane in 0..3u32 {
            let c_lane = b.k(lane);
            let lane_base = b.u(OP_IMUL, lane_stride, c_lane);
            let spine_idx = b.u(OP_IADD, lane_base, gid);
            let prefix = b.emit_psb_load(&dyck_ml, p.dyck_spine_ptr, spine_idx);
            let off_a = b.k(2 + 2 * lane);
            let idx_a = b.u(OP_IADD, side_base, off_a);
            let a = b.emit_u32_psb_load(psb, p.tile_side_ptr, idx_a);
            let off_b = b.k(3 + 2 * lane);
            let idx_b = b.u(OP_IADD, side_base, off_b);
            let b_biased = b.emit_u32_psb_load(psb, p.tile_side_ptr, idx_b);
            // max over slots of opens(prefix ⊗ local) = max(A, prefix.opens + B), B signed.
            let sum = b.u(OP_IADD, prefix.0[1], b_biased);
            let cand = b.u(OP_ISUB, sum, c_bias);
            let sign = b.u(OP_SHIFT_RIGHT_LOGICAL, cand, c31);
            let is_neg = b.t(OP_INOT_EQUAL, sign, c0);
            let cand_pos = b.sel(is_neg, c0, cand);
            let depth = b.umax(a, cand_pos);
            let has_depth = b.t(OP_UGREATER_THAN, depth, c0);
            if_then(b, has_depth, &[], &[], |b| {
                let off = b.k(lane * 4 + 2);
                let idx = b.u(OP_IADD, tu12, off);
                let ptr = b.emit_u32_psb_ptr(psb, p.summaries_ptr, idx);
                b.atomic_umax(ptr, depth);
                Vec::new()
            });
        }
        Vec::new()
    });

    // TU job: unmatched closes / opens from the scanned prefixes at the TU's end and base.
    let is_tu_a = b.t(OP_ULESS_THAN, gid, p.tu_count);
    let is_tu = b.and(in_bounds, is_tu_a);
    if_then(b, is_tu, &[], &[], |b| {
        let start = b.emit_u32_psb_load(psb, p.meta_ptr, gid);
        let gid_p1 = b.u(OP_IADD, gid, c1);
        let seg_end = b.emit_u32_psb_load(psb, p.meta_ptr, gid_p1);
        let has_bound = b.t(OP_ULESS_THAN, gid_p1, p.tu_count);
        let seg_end_m1 = b.u(OP_ISUB, seg_end, c1);
        let end = b.sel(has_bound, seg_end_m1, seg_end);
        let non_empty = b.t(OP_UGREATER_THAN, end, start);
        if_then(b, non_empty, &[], &[], |b| {
            let end_m1 = b.u(OP_ISUB, end, c1);
            let tile_end = b.u(OP_SHIFT_RIGHT_LOGICAL, end_m1, c_tile_shift);
            let is_first = b.t(OP_IEQUAL, gid, c0);
            let not_first = b.not(is_first);
            let ty_u32 = b.ty_u32;
            let start_m1 = b.u(OP_ISUB, start, c1);
            let tile_base_raw = b.u(OP_SHIFT_RIGHT_LOGICAL, start_m1, c_tile_shift);
            let tile_base = b.sel(is_first, c0, tile_base_raw);
            let side_base = b.u(OP_IMUL, gid, c6);
            let sum_base = b.u(OP_IMUL, gid, c12);
            for lane in 0..3u32 {
                let c_lane = b.k(lane);
                let lane_base = b.u(OP_IMUL, lane_stride, c_lane);
                let end_spine_idx = b.u(OP_IADD, lane_base, tile_end);
                let end_prefix = b.emit_psb_load(&dyck_ml, p.dyck_spine_ptr, end_spine_idx);
                let end_side_idx = b.u(OP_IADD, side_base, c_lane);
                let end_local = b.emit_psb_load(&dyck_ml, p.tu_side_ptr, end_side_idx);
                let at_end = dyck_combine(
                    b,
                    (end_prefix.0[0], end_prefix.0[1]),
                    (end_local.0[0], end_local.0[1]),
                );

                let base_spine_idx = b.u(OP_IADD, lane_base, tile_base);
                let base_prefix = b.emit_psb_load(&dyck_ml, p.dyck_spine_ptr, base_spine_idx);
                // TU 0 has no boundary before it (`tu_side[0].base` is never written): its base is
                // the bare lane prefix.
                let base_local = if_then(b, not_first, &[ty_u32, ty_u32], &[c0, c0], |b| {
                    let off_base = b.k(3 + lane);
                    let base_side_idx = b.u(OP_IADD, side_base, off_base);
                    let loaded = b.emit_psb_load(&dyck_ml, p.tu_side_ptr, base_side_idx);
                    vec![loaded.0[0], loaded.0[1]]
                });
                let at_base = dyck_combine(
                    b,
                    (base_prefix.0[0], base_prefix.0[1]),
                    (base_local[0], base_local[1]),
                );

                let unmatched_closes = b.u(OP_ISUB, at_end.0, at_base.0);
                let off0 = b.k(lane * 4);
                let idx0 = b.u(OP_IADD, sum_base, off0);
                b.emit_u32_psb_store(psb, p.summaries_ptr, idx0, unmatched_closes);
                let off1 = b.k(lane * 4 + 1);
                let idx1 = b.u(OP_IADD, sum_base, off1);
                b.emit_u32_psb_store(psb, p.summaries_ptr, idx1, at_end.1);
                let off3 = b.k(lane * 4 + 3);
                let idx3 = b.u(OP_IADD, sum_base, off3);
                b.emit_u32_psb_store(psb, p.summaries_ptr, idx3, at_base.1);
            }
            Vec::new()
        });
        Vec::new()
    });
    b.emit_op(OP_RETURN, &[]);
}

/// Emit a standalone SPIR-V 1.6 compute shader binary for one tile-summary fused frontend stage.
///
/// # Panics
/// If `cfg.words_per_thread` is not `1`, `2` or `4`.
pub fn emit_fused_tile_spirv(stage: FusedTileStage, cfg: FusedTileConfig) -> Vec<u32> {
    assert!(
        cfg.is_valid(),
        "FusedTileConfig::words_per_thread must be 1, 2 or 4 (got {})",
        cfg.words_per_thread
    );
    let mut b = SpirvBuilder::new();

    // FusedTilePushConstants (120 bytes): 12 x u64 pointers + 6 x u32 dimensions.
    let mut members = vec![b.ty_u64; 12];
    members.extend_from_slice(&[b.ty_u32; 6]);
    let ty_push = b.type_struct(&members);
    b.name(ty_push, "FusedTilePushConstants");
    b.decorate(ty_push, DEC_BLOCK, &[]);
    for idx in 0..12u32 {
        b.member_decorate(ty_push, idx, DEC_OFFSET, &[idx * 8]);
    }
    for idx in 0..6u32 {
        b.member_decorate(ty_push, 12 + idx, DEC_OFFSET, &[96 + idx * 4]);
    }
    let ty_ptr_push = b.type_pointer(SC_PUSH_CONSTANT, ty_push);
    let ty_ptr_push_u64 = b.type_pointer(SC_PUSH_CONSTANT, b.ty_u64);
    let ty_ptr_push_u32 = b.type_pointer(SC_PUSH_CONSTANT, b.ty_u32);
    let var_push = b.global_var(ty_ptr_push, SC_PUSH_CONSTANT);
    b.name(var_push, "fused_tile_push_constants");

    let ty_ptr_input_uvec3 = b.type_pointer(SC_INPUT, b.ty_uvec3);
    let var_wgid = b.global_var(ty_ptr_input_uvec3, SC_INPUT);
    b.name(var_wgid, "gl_WorkGroupID");
    b.decorate(var_wgid, DEC_BUILTIN, &[BUILTIN_WORKGROUP_ID]);
    let var_lid = b.global_var(ty_ptr_input_uvec3, SC_INPUT);
    b.name(var_lid, "gl_LocalInvocationID");
    b.decorate(var_lid, DEC_BUILTIN, &[BUILTIN_LOCAL_INVOCATION_ID]);

    let psb = b.setup_psb_u32_layout();
    let mut iface = vec![var_push, var_wgid, var_lid];

    let fn_main = b.alloc_id();
    b.name(fn_main, "main");
    b.emit_op(OP_FUNCTION, &[b.ty_void, fn_main, 0, b.ty_fn_void]);
    let lbl_entry = b.alloc_id();
    b.emit_op(OP_LABEL, &[lbl_entry]);

    let load_u64 = |b: &mut SpirvBuilder, field: u32| -> u32 {
        let c_field = b.const_u32(field);
        let ptr = b.emit_res(OP_ACCESS_CHAIN, ty_ptr_push_u64, &[var_push, c_field]);
        b.emit_res(OP_LOAD, b.ty_u64, &[ptr])
    };
    let load_u32 = |b: &mut SpirvBuilder, field: u32| -> u32 {
        let c_field = b.const_u32(field);
        let ptr = b.emit_res(OP_ACCESS_CHAIN, ty_ptr_push_u32, &[var_push, c_field]);
        b.emit_res(OP_LOAD, b.ty_u32, &[ptr])
    };

    let raw_ptr = load_u64(&mut b, 0);
    let meta_ptr = load_u64(&mut b, 1);
    let states_ptr = load_u64(&mut b, 2);
    let hash_out_ptr = load_u64(&mut b, 3);
    let summaries_ptr = load_u64(&mut b, 4);
    let lex_spine_ptr = load_u64(&mut b, 5);
    let lex_pref_ptr = load_u64(&mut b, 6);
    let hash_spine_ptr = load_u64(&mut b, 7);
    let hash_pref_ptr = load_u64(&mut b, 8);
    let dyck_spine_ptr = load_u64(&mut b, 9);
    let tile_side_ptr = load_u64(&mut b, 10);
    let tu_side_ptr = load_u64(&mut b, 11);
    let n_flat = load_u32(&mut b, 12);
    let tu_count = load_u32(&mut b, 13);
    let total_bytes = load_u32(&mut b, 14);
    let n_tiles = load_u32(&mut b, 15);
    let stride_x = load_u32(&mut b, 16);

    let wgid_vec = b.emit_res(OP_LOAD, b.ty_uvec3, &[var_wgid]);
    let wgid_x = b.emit_res(OP_COMPOSITE_EXTRACT, b.ty_u32, &[wgid_vec, 0]);
    let wgid_y = b.emit_res(OP_COMPOSITE_EXTRACT, b.ty_u32, &[wgid_vec, 1]);
    let row_base = b.u(OP_IMUL, wgid_y, stride_x);
    let flat_wgid = b.u(OP_IADD, row_base, wgid_x);
    let lid_vec = b.emit_res(OP_LOAD, b.ty_uvec3, &[var_lid]);
    let lid = b.emit_res(OP_COMPOSITE_EXTRACT, b.ty_u32, &[lid_vec, 0]);

    let pre = Pre {
        raw_ptr,
        meta_ptr,
        states_ptr,
        hash_out_ptr,
        summaries_ptr,
        lex_spine_ptr,
        lex_pref_ptr,
        hash_spine_ptr,
        hash_pref_ptr,
        dyck_spine_ptr,
        tile_side_ptr,
        tu_side_ptr,
        n_flat,
        tu_count,
        total_bytes,
        n_tiles,
        flat_wgid,
        lid,
    };

    match stage {
        FusedTileStage::TileReduce => emit_tile_reduce(&mut b, &pre, cfg, &psb, &mut iface),
        FusedTileStage::TilePropagate => emit_tile_propagate(&mut b, &pre, cfg, &psb, &mut iface),
        FusedTileStage::Finalize => emit_finalize(&mut b, &pre, cfg, &psb),
    }

    b.emit_op(OP_FUNCTION_END, &[]);
    b.finish(fn_main, &iface)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spirv_val_accepts_every_fused_tile_kernel_variant() {
        let have_spirv_val = std::process::Command::new("spirv-val")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success());
        if !have_spirv_val {
            println!("[SKIP] spirv-val not on PATH: structural emission only");
        }
        let mut validated = 0usize;
        for words_per_thread in [1u32, 2, 4] {
            for compute_hash_index in [false, true] {
                let cfg = FusedTileConfig::new(words_per_thread, compute_hash_index);
                for stage in FusedTileStage::ALL {
                    let words = emit_fused_tile_spirv(stage, cfg);
                    assert_eq!(words[0], 0x0723_0203);
                    assert_eq!(words[1], 0x0001_0600);
                    if have_spirv_val {
                        validate_spirv_vulkan14(&words).unwrap_or_else(|e| {
                            panic!("{stage:?} {cfg:?} failed spirv-val: {e}")
                        });
                        validated += 1;
                    }
                }
            }
        }
        if have_spirv_val {
            println!("spirv-val --target-env vulkan1.4: {validated} fused tile kernels PASS");
        }
    }

    #[test]
    fn tile_geometry_matches_words_per_thread() {
        assert_eq!(FusedTileConfig::new(1, true).tile_bytes(), 1024);
        assert_eq!(FusedTileConfig::new(2, true).tile_bytes(), 2048);
        assert_eq!(FusedTileConfig::new(4, false).tile_bytes(), 4096);
        assert_eq!(FusedTileConfig::new(2, false).tile_shift(), 11);
        assert!(!FusedTileConfig::new(3, false).is_valid());
    }
}
