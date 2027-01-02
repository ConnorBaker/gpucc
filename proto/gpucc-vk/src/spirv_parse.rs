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

// Scratch slots 0..=6 are reused once the lexer is done.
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
// Before repacking the output, its unoccupied tail holds one leading
// character per provisional token for the template classifier.
pub(crate) const BACK: usize = TOK;
pub(crate) const FINAL_DEPTH: usize = OFFSET;
// Per nonempty TU: provisional count, final count, repair flag, logical
// byte count and the exclusive prefix of final counts across the wave.
pub(crate) const COUNT_STRIDE: usize = 5;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Push {
    pub addr: [u64; 12],
    pub n: u32,
    pub base: u32,
    /// 0 = preliminary delimiters, 1 = final delimiters, 2 = expression keys.
    pub mode: u32,
    pub row: u32,
    pub stride_x: u32,
    pub pad: u32,
}
const _: () = assert!(size_of::<Push>() == 120);

type Id = u32;
/// Short SSA vocabulary. `&self` allows nesting expressions; a builder borrow
/// never crosses an emission callback. Loops carry explicit phi tuples.
struct Shader {
    b: RefCell<SpirvBuilder>,
    psb: PsbU32Layout,
    vars: RefCell<Vec<Id>>,
    ptr: [Id; 12],
    n: Id,
    base: Id,
    mode: Id,
    row: Id,
    group: Id,
    lane: Id,
    i: Id,
    valid: Id,
}

impl Shader {
    fn c(&self, x: u32) -> Id {
        self.b.borrow_mut().k(x)
    }
    fn add(&self, x: Id, y: Id) -> Id {
        self.b.borrow_mut().u(OP_IADD, x, y)
    }
    fn plus(&self, x: Id, y: u32) -> Id {
        self.add(x, self.c(y))
    }
    fn sub(&self, x: Id, y: Id) -> Id {
        self.b.borrow_mut().u(OP_ISUB, x, y)
    }
    fn minus(&self, x: Id, y: u32) -> Id {
        self.sub(x, self.c(y))
    }
    fn mul(&self, x: Id, y: Id) -> Id {
        self.b.borrow_mut().u(OP_IMUL, x, y)
    }
    fn mask(&self, x: Id, y: u32) -> Id {
        let y = self.c(y);
        self.b.borrow_mut().u(OP_BITWISE_AND, x, y)
    }
    fn bits(&self, x: Id, y: Id) -> Id {
        self.b.borrow_mut().u(OP_BITWISE_OR, x, y)
    }
    fn shr_by(&self, x: Id, y: Id) -> Id {
        self.b.borrow_mut().u(OP_SHIFT_RIGHT_LOGICAL, x, y)
    }
    fn shr(&self, x: Id, y: u32) -> Id {
        self.shr_by(x, self.c(y))
    }
    fn shl(&self, x: Id, y: u32) -> Id {
        let y = self.c(y);
        self.b.borrow_mut().u(OP_SHIFT_LEFT_LOGICAL, x, y)
    }
    fn min(&self, x: Id, y: Id) -> Id {
        self.b.borrow_mut().umin(x, y)
    }
    fn eq(&self, x: Id, y: Id) -> Id {
        self.b.borrow_mut().t(OP_IEQUAL, x, y)
    }
    fn is(&self, x: Id, y: u32) -> Id {
        self.eq(x, self.c(y))
    }
    fn lt(&self, x: Id, y: Id) -> Id {
        self.b.borrow_mut().t(OP_ULESS_THAN, x, y)
    }
    fn range(&self, x: Id, lo: u32, hi: u32) -> Id {
        self.lt(self.minus(x, lo), self.c(hi - lo + 1))
    }
    fn not(&self, x: Id) -> Id {
        self.b.borrow_mut().not(x)
    }
    fn and(&self, x: Id, y: Id) -> Id {
        self.b.borrow_mut().and(x, y)
    }
    fn or(&self, x: Id, y: Id) -> Id {
        self.b.borrow_mut().or(x, y)
    }
    fn any(&self, tests: &[Id]) -> Id {
        tests.iter().copied().reduce(|a, b| self.or(a, b)).unwrap()
    }
    fn one_of(&self, x: Id, values: &[u16]) -> Id {
        values
            .iter()
            .map(|&v| self.is(x, v as u32))
            .reduce(|a, b| self.or(a, b))
            .unwrap()
    }
    fn sel(&self, cond: Id, t: Id, f: Id) -> Id {
        self.b.borrow_mut().sel(cond, t, f)
    }
    fn flag(&self, cond: Id) -> Id {
        self.sel(cond, self.c(1), self.c(0))
    }
    fn load(&self, slot: usize, i: Id) -> Id {
        self.b
            .borrow_mut()
            .emit_u32_psb_load(&self.psb, self.ptr[slot], i)
    }
    fn store(&self, slot: usize, i: Id, v: Id) {
        self.b
            .borrow_mut()
            .emit_u32_psb_store(&self.psb, self.ptr[slot], i, v)
    }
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
    fn id(&self) -> Id {
        self.b.borrow_mut().alloc_id()
    }
    fn op(&self, op: u16, args: &[Id]) {
        self.b.borrow_mut().emit_op(op, args)
    }
    fn when(&self, cond: Id, f: impl FnOnce()) {
        self.choose(cond, [], || {
            f();
            []
        });
    }
    fn choose<const N: usize>(
        &self,
        cond: Id,
        otherwise: [Id; N],
        f: impl FnOnce() -> [Id; N],
    ) -> [Id; N] {
        let pre = self.b.borrow().cur_block;
        let (body, end) = (self.id(), self.id());
        self.op(OP_SELECTION_MERGE, &[end, 0]);
        self.op(OP_BRANCH_CONDITIONAL, &[cond, body, end]);
        self.op(OP_LABEL, &[body]);
        let out = f();
        let last = self.b.borrow().cur_block;
        self.op(OP_BRANCH, &[end]);
        self.op(OP_LABEL, &[end]);
        let ty = self.b.borrow().ty_u32;
        std::array::from_fn(|j| {
            self.b
                .borrow_mut()
                .emit_res(OP_PHI, ty, &[out[j], last, otherwise[j], pre])
        })
    }
    fn repeat<const N: usize>(
        &self,
        init: [Id; N],
        test: impl FnOnce([Id; N]) -> Id,
        step: impl FnOnce([Id; N]) -> [Id; N],
    ) -> [Id; N] {
        let (head, check, body, cont, end) =
            (self.id(), self.id(), self.id(), self.id(), self.id());
        let pre = self.b.borrow().cur_block;
        self.op(OP_BRANCH, &[head]);
        self.op(OP_LABEL, &[head]);
        let ty = self.b.borrow().ty_u32;
        let back: [Id; N] = std::array::from_fn(|_| self.id());
        let vars = std::array::from_fn(|j| {
            self.b
                .borrow_mut()
                .emit_res(OP_PHI, ty, &[init[j], pre, back[j], cont])
        });
        self.op(OP_LOOP_MERGE, &[end, cont, 0]);
        self.op(OP_BRANCH, &[check]);
        self.op(OP_LABEL, &[check]);
        let go = test(vars);
        self.op(OP_BRANCH_CONDITIONAL, &[go, body, end]);
        self.op(OP_LABEL, &[body]);
        let next = step(vars);
        self.op(OP_BRANCH, &[cont]);
        self.op(OP_LABEL, &[cont]);
        for j in 0..N {
            self.op(83, &[ty, back[j], next[j]]);
        } // OpCopyObject
        self.op(OP_BRANCH, &[head]);
        self.op(OP_LABEL, &[end]);
        vars
    }
    fn read4(&self, slot: usize, i: Id) -> [Id; 4] {
        let off = self.shl(i, 2);
        std::array::from_fn(|j| self.load(slot, self.plus(off, j as u32)))
    }
    fn write4(&self, slot: usize, i: Id, v: [Id; 4]) {
        let off = self.shl(i, 2);
        for (j, x) in v.into_iter().enumerate() {
            self.store(slot, self.plus(off, j as u32), x)
        }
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
    use ParseStage::*;
    if matches!(
        stage,
        Scatter | Delta | Keys | Match | Angles | Fold | Repack | Link
    ) {
        let prefix = b.k(4);
        let start = b.emit_u32_psb_load(&psb, ptr[COUNTS], prefix);
        let start64 = b.to64(start);
        let four = b.k64(4);
        let sixteen = b.k64(16);
        let word_off = b.q(OP_IMUL, start64, four);
        let record_off = b.q(OP_IMUL, start64, sixteen);
        for slot in [TOK, MATCH, PARENT, NODE, FINAL_DEPTH] {
            if !matches!(stage, Scatter) || slot == TOK {
                let delta = if slot == TOK || slot == NODE {
                    record_off
                } else {
                    word_off
                };
                ptr[slot] = b.q(OP_IADD, ptr[slot], delta);
            }
        }
    }
    let s = Shader {
        b: RefCell::new(b),
        psb,
        vars: RefCell::new(p.interface_vars),
        ptr,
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
