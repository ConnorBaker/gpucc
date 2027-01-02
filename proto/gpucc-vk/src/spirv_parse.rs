//! Direct binary SPIR-V 1.6 shaders for the resident frontend. All addresses
//! are physical, with a common 120-byte push ABI. There are no descriptors,
//! dynamic shader compilation dependencies, or device-side allocations.
//!
//! - `Map` and `States` bracket a `LexEndo16` inclusive scan. `Repair` is
//!   conditional on the GPU-detected presence of splices/raw candidates.
//! - `Mark` / `Count` / exclusive WordAdd spine / `Scatter` compact lexical
//!   atoms. `>` is intentionally still an atom at this point.
//! - `Delta` / exclusive WordAdd / `Keys` / `Reduce` / `Match` find structural
//!   groups. `Angles` jumps those groups when pairing template angles. `Fold`
//!   / `Count` / exclusive WordAdd / `Repack` coalesce shifts and CUDA closes.
//! - Repeat delimiter construction with the complete delimiter alphabet.
//!   `Keys` / `Reduce` / `Link` produce the expression forest in token space.
//!
//! The template rules are a syntactic classifier, not semantic C++ lookup;
//! in ambiguous expressions, consult the token spellings and ANGLE flag.
use crate::spirv_emit::*;
use crate::spirv_fused_tile::{Smem, smem_array, smem_load, smem_store};
use gpucc_algebra::frontend::{NONE, token_kind as k};
use std::cell::RefCell;

mod forest;
mod lex;

#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParseStage {
    Map,
    States,
    Repair,
    Mark,
    Count,
    Scatter,
    Delta,
    Keys,
    Reduce,
    Match,
    Angles,
    Fold,
    Repack,
    Link,
}
impl ParseStage {
    pub const ALL: [Self; 14] = [
        Self::Map,
        Self::States,
        Self::Repair,
        Self::Mark,
        Self::Count,
        Self::Scatter,
        Self::Delta,
        Self::Keys,
        Self::Reduce,
        Self::Match,
        Self::Angles,
        Self::Fold,
        Self::Repack,
        Self::Link,
    ];
}

// After Scatter, slots 0..=3 are rebound and the heap can overwrite the
// lexical columns. Slots 4..=6 keep their addresses for the second compaction.
pub(crate) const RAW: usize = 0;
pub(crate) const ENDO: usize = 1;
pub(crate) const UNIT: usize = 2;
pub(crate) const OFFSET: usize = 3;
pub(crate) const MARK: usize = 4;
pub(crate) const RANK: usize = 5;
pub(crate) const SPINE: usize = 6;
pub(crate) const COUNTS: usize = 7;
pub(crate) const TEMP: usize = 8;
pub(crate) const TOK: usize = 9;
pub(crate) const DEPTH: usize = 10;
pub(crate) const MATCH: usize = 11;
pub(crate) const HEAP: usize = 0;
pub(crate) const PARENT: usize = 1;
pub(crate) const NODE: usize = 2;
// Before repacking, the output's unoccupied tail holds a logical byte index
// (< 2^28), adjacency bit and leading-uppercase bit per provisional token.
pub(crate) const BACK: usize = TOK;
const LOGICAL_INDEX: u32 = (1 << 28) - 1;
const ADJACENT: u32 = 1 << 28;
const UPPER: u32 = 1 << 29;
const _: () = assert!(crate::VulkanComputeEngine::MAX_PARSE_TU_BYTES <= LOGICAL_INDEX as usize + 1);
pub(crate) const FINAL_DEPTH: usize = OFFSET;
// Per nonempty TU: provisional count, final count, repair flag, logical
// byte count and the exclusive prefix of final counts across the wave.
// Pad each record so subsequent push bases are also 16-byte aligned.
pub(crate) const COUNT_STRIDE: usize = 8;

pub(crate) use crate::spirv_shader::Push;
use crate::spirv_shader::{Id, Shader};

impl Shader {
    fn count(&self, i: u32) -> Id {
        self.load(COUNTS, self.c(i))
    }
    fn shared(&self, len: u32) -> Smem {
        let mut b = self.b.borrow_mut();
        let ty = b.ty_u32;
        smem_array(&mut b, ty, len, &mut self.vars.borrow_mut())
    }
    fn get(&self, m: &Smem, i: Id) -> Id {
        smem_load(&mut self.b.borrow_mut(), m, i)
    }
    fn put(&self, m: &Smem, i: Id, v: Id) {
        smem_store(&mut self.b.borrow_mut(), m, i, v)
    }
    fn sync(&self) {
        self.b.borrow_mut().emit_barrier_workgroup()
    }
}

pub fn emit_parse_spirv(stage: ParseStage) -> Vec<u32> {
    let mut b = SpirvBuilder::new();
    let iface = b.declare_compute_interface("ParsePush", "parse", 12, 6);
    let psb = b.setup_psb_u32_layout();
    let p = b.begin_compute_main(&iface);
    let (valid, i) = b.emit_2d_bounds_check(p.flat_wgid, p.lid, p.pc_u32[0]);
    // Shift only the output columns by the *device* prefix. Depth scans use
    // a fixed, reusable scratch address; Keys emits the dense depth column.
    // Zero-copy even across TUs: no post-pass gather or CPU readback of offsets.
    let mut ptr: [Id; 12] = p.pc_u64.try_into().unwrap();
    let mut word_bias = [None; 12];
    use ParseStage::*;
    if matches!(
        stage,
        Scatter | Delta | Keys | Match | Angles | Fold | Repack | Link
    ) {
        let prefix = b.k(4);
        let start = b.emit_u32_psb_load(&psb, ptr[COUNTS], prefix);
        let start64 = b.to64(start);
        let sixteen = b.k64(16);
        let record_off = b.q(OP_IMUL, start64, sixteen);
        ptr[TOK] = b.q(OP_IADD, ptr[TOK], record_off);
        if stage != Scatter {
            ptr[NODE] = b.q(OP_IADD, ptr[NODE], record_off);
            // Keep each OpConvertUToPtr block base 16-byte aligned even for
            // an odd number of preceding tokens. Only the low two bits enter
            // the signed OpAccessChain index; a full-wave prefix may exceed i32.
            let mask = b.k(3);
            let bias = b.u(OP_BITWISE_AND, start, mask);
            let aligned = b.u(OP_ISUB, start, bias);
            let aligned64 = b.to64(aligned);
            let four = b.k64(4);
            let word_off = b.q(OP_IMUL, aligned64, four);
            for slot in [MATCH, PARENT, FINAL_DEPTH] {
                word_bias[slot] = Some(bias);
                ptr[slot] = b.q(OP_IADD, ptr[slot], word_off);
            }
        }
    }
    let s = Shader {
        b: RefCell::new(b),
        psb,
        vars: RefCell::new(p.interface_vars),
        ptr,
        word_bias,
        n: p.pc_u32[0],
        base: p.pc_u32[1],
        mode: p.pc_u32[2],
        row: p.pc_u32[3],
        group: p.flat_wgid,
        lane: p.lid,
        i,
        valid,
    };
    match stage {
        Map => s.map(),
        States => s.states(),
        Repair => s.repair(),
        Mark => s.mark(),
        Count => s.tile_count(),
        Scatter => s.scatter(),
        Delta => s.delta(),
        Keys => s.keys(),
        Reduce => s.reduce(),
        Match => s.matches(),
        Angles => s.angles(),
        Fold => s.fold(),
        Repack => s.repack(),
        Link => s.link(),
    }
    s.op(OP_RETURN, &[]);
    s.op(OP_FUNCTION_END, &[]);
    s.b.into_inner().finish(p.fn_main, &s.vars.into_inner())
}

#[test]
fn parse_modules_validate() {
    for stage in ParseStage::ALL {
        let words = emit_parse_spirv(stage);
        assert_eq!(words[1], SPV_VERSION_1_6);
        if std::env::var_os("GPUCC_PURE_SANDBOX").is_none() {
            println!(
                "{stage:?}: {}",
                validate_spirv_vulkan14(&words).unwrap_or_else(|e| panic!("{stage:?}: {e}"))
            );
        }
    }
}
