//! Shared SSA vocabulary and 120-byte BDA push ABI for resident waves.
use crate::spirv_emit::*;
use std::cell::RefCell;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Push {
    pub addr: [u64; 12],
    pub n: u32,
    pub base: u32,
    pub mode: u32,
    pub row: u32,
    pub stride_x: u32,
    pub pad: u32,
}
const _: () = assert!(size_of::<Push>() == 120);

pub(crate) type Id = u32;
/// Short SSA vocabulary. `&self` allows nesting expressions; a builder borrow
/// never crosses an emission callback. Loops carry explicit phi tuples.
pub(crate) struct Shader {
    pub(crate) b: RefCell<SpirvBuilder>,
    pub(crate) psb: PsbU32Layout,
    pub(crate) vars: RefCell<Vec<Id>>,
    pub(crate) ptr: [Id; 12],
    pub(crate) word_bias: [Option<Id>; 12],
    pub(crate) n: Id,
    pub(crate) base: Id,
    pub(crate) mode: Id,
    pub(crate) row: Id,
    pub(crate) group: Id,
    pub(crate) lane: Id,
    pub(crate) i: Id,
    pub(crate) valid: Id,
}

impl Shader {
    pub(crate) fn begin(mut b: SpirvBuilder, block: &str, name: &str) -> (Self, Id) {
        let iface = b.declare_compute_interface(block, name, 12, 6);
        let psb = b.setup_psb_u32_layout();
        let p = b.begin_compute_main(&iface);
        let (valid, i) = b.emit_2d_bounds_check(p.flat_wgid, p.lid, p.pc_u32[0]);
        let s = Shader {
            b: RefCell::new(b),
            psb,
            vars: RefCell::new(p.interface_vars),
            ptr: p.pc_u64.try_into().unwrap(),
            word_bias: [None; 12],
            n: p.pc_u32[0],
            base: p.pc_u32[1],
            mode: p.pc_u32[2],
            row: p.pc_u32[3],
            group: p.flat_wgid,
            lane: p.lid,
            i,
            valid,
        };
        (s, p.fn_main)
    }
    pub(crate) fn finish(self, main: Id) -> Vec<u32> {
        self.op(OP_RETURN, &[]);
        self.op(OP_FUNCTION_END, &[]);
        self.b.into_inner().finish(main, &self.vars.into_inner())
    }
    pub(crate) fn wide(&self, x: Id) -> Id {
        self.b.borrow_mut().to64(x)
    }
    pub(crate) fn low(&self, x: Id) -> Id {
        self.b.borrow_mut().to32(x)
    }
    pub(crate) fn high(&self, x: Id) -> Id {
        self.low(self.q(OP_SHIFT_RIGHT_LOGICAL, x, self.c(32)))
    }
    pub(crate) fn q(&self, op: u16, x: Id, y: Id) -> Id {
        self.b.borrow_mut().q(op, x, y)
    }
    pub(crate) fn k64(&self, x: u64) -> Id {
        self.b.borrow_mut().k64(x)
    }
    pub(crate) fn add64(&self, x: Id, y: Id) -> Id {
        self.q(OP_IADD, x, y)
    }
    pub(crate) fn sub64(&self, x: Id, y: Id) -> Id {
        self.q(OP_ISUB, x, y)
    }
    pub(crate) fn sel64(&self, c: Id, x: Id, y: Id) -> Id {
        self.b.borrow_mut().sel64(c, x, y)
    }
    pub(crate) fn pair(&self, lo: Id, hi: Id) -> Id {
        self.q(
            OP_BITWISE_OR,
            self.wide(lo),
            self.q(OP_SHIFT_LEFT_LOGICAL, self.wide(hi), self.c(32)),
        )
    }
    pub(crate) fn load64(&self, slot: usize, word: Id) -> Id {
        self.pair(self.load(slot, word), self.load(slot, self.plus(word, 1)))
    }

    pub(crate) fn c(&self, x: u32) -> Id {
        self.b.borrow_mut().k(x)
    }
    pub(crate) fn add(&self, x: Id, y: Id) -> Id {
        self.b.borrow_mut().u(OP_IADD, x, y)
    }
    pub(crate) fn plus(&self, x: Id, y: u32) -> Id {
        self.add(x, self.c(y))
    }
    pub(crate) fn sub(&self, x: Id, y: Id) -> Id {
        self.b.borrow_mut().u(OP_ISUB, x, y)
    }
    pub(crate) fn minus(&self, x: Id, y: u32) -> Id {
        self.sub(x, self.c(y))
    }
    pub(crate) fn mul(&self, x: Id, y: Id) -> Id {
        self.b.borrow_mut().u(OP_IMUL, x, y)
    }
    pub(crate) fn mask(&self, x: Id, y: u32) -> Id {
        let y = self.c(y);
        self.b.borrow_mut().u(OP_BITWISE_AND, x, y)
    }
    pub(crate) fn bits(&self, x: Id, y: Id) -> Id {
        self.b.borrow_mut().u(OP_BITWISE_OR, x, y)
    }
    pub(crate) fn shr_by(&self, x: Id, y: Id) -> Id {
        self.b.borrow_mut().u(OP_SHIFT_RIGHT_LOGICAL, x, y)
    }
    pub(crate) fn shr(&self, x: Id, y: u32) -> Id {
        self.shr_by(x, self.c(y))
    }
    pub(crate) fn shl(&self, x: Id, y: u32) -> Id {
        let y = self.c(y);
        self.b.borrow_mut().u(OP_SHIFT_LEFT_LOGICAL, x, y)
    }
    pub(crate) fn min(&self, x: Id, y: Id) -> Id {
        self.b.borrow_mut().umin(x, y)
    }
    pub(crate) fn eq(&self, x: Id, y: Id) -> Id {
        self.b.borrow_mut().t(OP_IEQUAL, x, y)
    }
    pub(crate) fn is(&self, x: Id, y: u32) -> Id {
        self.eq(x, self.c(y))
    }
    pub(crate) fn lt(&self, x: Id, y: Id) -> Id {
        self.b.borrow_mut().t(OP_ULESS_THAN, x, y)
    }
    pub(crate) fn range(&self, x: Id, lo: u32, hi: u32) -> Id {
        self.lt(self.minus(x, lo), self.c(hi - lo + 1))
    }
    pub(crate) fn not(&self, x: Id) -> Id {
        self.b.borrow_mut().not(x)
    }
    pub(crate) fn and(&self, x: Id, y: Id) -> Id {
        self.b.borrow_mut().and(x, y)
    }
    pub(crate) fn or(&self, x: Id, y: Id) -> Id {
        self.b.borrow_mut().or(x, y)
    }
    pub(crate) fn any(&self, tests: &[Id]) -> Id {
        tests.iter().copied().reduce(|a, b| self.or(a, b)).unwrap()
    }
    pub(crate) fn one_of(&self, x: Id, values: &[u16]) -> Id {
        values
            .iter()
            .map(|&v| self.is(x, v as u32))
            .reduce(|a, b| self.or(a, b))
            .unwrap()
    }
    pub(crate) fn sel(&self, cond: Id, t: Id, f: Id) -> Id {
        self.b.borrow_mut().sel(cond, t, f)
    }
    pub(crate) fn flag(&self, cond: Id) -> Id {
        self.sel(cond, self.c(1), self.c(0))
    }
    pub(crate) fn word_index(&self, slot: usize, i: Id) -> Id {
        self.word_bias[slot].map_or(i, |bias| self.add(i, bias))
    }
    pub(crate) fn load(&self, slot: usize, i: Id) -> Id {
        let i = self.word_index(slot, i);
        self.b
            .borrow_mut()
            .emit_u32_psb_load(&self.psb, self.ptr[slot], i)
    }
    pub(crate) fn store(&self, slot: usize, i: Id, v: Id) {
        let i = self.word_index(slot, i);
        self.b
            .borrow_mut()
            .emit_u32_psb_store(&self.psb, self.ptr[slot], i, v)
    }
    pub(crate) fn id(&self) -> Id {
        self.b.borrow_mut().alloc_id()
    }
    pub(crate) fn op(&self, op: u16, args: &[Id]) {
        self.b.borrow_mut().emit_op(op, args)
    }
    pub(crate) fn when(&self, cond: Id, f: impl FnOnce()) {
        self.choose(cond, [], || {
            f();
            []
        });
    }
    pub(crate) fn choose<const N: usize>(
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
    pub(crate) fn repeat<const N: usize>(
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
    pub(crate) fn read4(&self, slot: usize, i: Id) -> [Id; 4] {
        let off = self.shl(i, 2);
        std::array::from_fn(|j| self.load(slot, self.plus(off, j as u32)))
    }
    pub(crate) fn write4(&self, slot: usize, i: Id, v: [Id; 4]) {
        let off = self.shl(i, 2);
        for (j, x) in v.into_iter().enumerate() {
            self.store(slot, self.plus(off, j as u32), x)
        }
    }
}
