//! C's current-subobject rule, including designator restarts and brace
//! elision. The cursor is just a path of (container type, member ordinal);
//! the only stored values are ExprIds in CIR. Missing slots are zero-filled
//! by the CIR static initializer evaluator and automatic-object lowerer.
use super::*;
use InitDesignator as D;

type Path = Vec<(Ty, u64)>;

impl<B: ComputeBackend> Parser<'_, B> {
    fn aggregate(&self, ty: Ty) -> bool {
        matches!(
            self.kind(ty),
            T::Record(_) | T::Array { .. } | T::Vector { .. } | T::Complex { .. }
        )
    }
    fn child(&self, ty: Ty, idx: u64) -> Option<(D, Ty)> {
        Some(match self.kind(ty) {
            T::Record(r) => {
                let l = self.t.record_layout(r)?;
                let d = match *l.member_order.get(idx as usize)? {
                    Member::Field(i) => D::Field(i),
                    Member::Bitfield(i) => D::Bitfield(i),
                };
                (d, l.member_type(idx as usize)?)
            }
            T::Array { elem, len } if len.is_none_or(|n| idx < n) => (D::ArrayIndex(idx), elem),
            T::Vector { elem, lanes } if idx < u64::from(lanes) => (D::ArrayIndex(idx), elem),
            T::Complex { .. } if idx < 2 => (D::ArrayIndex(idx), self.t.complex_element_ty(ty)?),
            _ => return None,
        })
    }
    fn next_child(&self, path: &mut Path, ty: Ty, mut idx: u64) -> bool {
        if let T::Record(r) = self.kind(ty) {
            if self.t.record_def(r).kind.is_union() && idx != 0 {
                return false;
            }
            let Some(l) = self.t.record_layout(r) else {
                return false;
            };
            while matches!(l.member_order.get(idx as usize), Some(Member::Bitfield(b)) if l.bitfields[*b as usize].name.is_none())
            {
                idx += 1;
            }
        }
        if self.child(ty, idx).is_none() {
            return false;
        }
        path.push((ty, idx));
        true
    }
    fn designated(&mut self, path: &mut Path, mut ty: Ty, i: &mut usize, hi: usize) -> Result<()> {
        path.clear();
        while *i < hi {
            match self.word(*i) {
                "." => {
                    for (r, m) in self.member_path(ty, *i + 1)? {
                        let l = self.t.record_layout(r).unwrap();
                        let n = l.member_order.iter().position(|&k| k == m).unwrap();
                        path.push((ty, n as u64));
                        ty = l.member_type(n).unwrap();
                    }
                    *i += 2;
                }
                "[" => {
                    let close = self.close(*i, hi)?;
                    if !matches!(self.kind(ty), T::Array { .. } | T::Vector { .. }) {
                        return Err(self.err(*i, "index designator on non-array"));
                    }
                    let n = u64::try_from(self.constant(*i + 1, close)?)
                        .map_err(|_| self.err(*i, "invalid designator index"))?;
                    path.push((ty, n));
                    ty = self
                        .child(ty, n)
                        .ok_or_else(|| self.err(*i, "index designator out of range"))?
                        .1;
                    *i = close + 1;
                }
                _ => break,
            }
        }
        self.expect(*i, "=")?;
        *i += 1;
        Ok(())
    }
    fn list(&mut self, ty: Ty, items: &[InitElem], at: usize) -> ExprId {
        let elems = self.a.push_init_elems(items);
        self.value(E::InitList { elems }, ty, at)
    }
    /// Coalesce `.a.x = ...` and `.a.y = ...` into a single nested list
    /// (two separate lists would cause the latter to re-zero `.a.x`).
    fn insert(
        &mut self,
        items: &mut Vec<InitElem>,
        path: &[(Ty, u64)],
        mut value: ExprId,
        at: usize,
        fresh: bool,
    ) -> Result<()> {
        let (ty, idx) = path[0];
        let (designator, child) = self
            .child(ty, idx)
            .ok_or_else(|| self.err(at, "excess initializer"))?;
        let union = matches!(self.kind(ty),T::Record(r) if self.t.record_def(r).kind.is_union());
        // An append in a dense, positional initializer needs no search.
        // Sparse designators may revisit a previous index in any order.
        let old = if fresh && matches!(designator, D::ArrayIndex(_)) {
            None
        } else {
            items.iter().rposition(|elem| elem.designator == designator)
        };
        if path.len() > 1 {
            let mut nested = if let Some(n) = old
                && let E::InitList { elems } = self.a.expr(items[n].value).kind
            {
                self.a.get_init_elems(elems).to_vec()
            } else {
                vec![]
            };
            self.insert(&mut nested, &path[1..], value, at, false)?;
            value = self.list(child, &nested, at);
        }
        let elem = InitElem { designator, value };
        if let Some(n) = old {
            items[n] = elem;
        } else {
            if union {
                items.clear();
            }
            items.push(elem);
        }
        Ok(())
    }
    /// Nested string initializers need array values, not pointer decay,
    /// when rechecked through a compound literal or statement expression.
    fn string_elements(&mut self, mut ty: Ty, lo: usize, hi: usize) -> Result<ExprId> {
        let mut pos = lo;
        let e = self.string_literal(&mut pos, hi, true)?;
        if pos != hi || !self.string_init(&mut ty, e, lo)? {
            return Err(self.err(lo, "invalid string initializer"));
        }
        let E::StringLit(bytes) = self.a.expr(e).kind else {
            return Err(self.err(lo, "expected string"));
        };
        let T::Array { elem, len: Some(n) } = self.kind(ty) else {
            return Err(self.err(lo, "expected character array"));
        };
        let width = self.t.size_of(elem) as usize;
        let mut items = vec![];
        let count = (self.a.get_bytes(bytes).len() / width).min(n as usize);
        for i in 0..count {
            let mut buf = [0; 4];
            buf[..width].copy_from_slice(&self.a.get_bytes(bytes)[i * width..(i + 1) * width]);
            let raw = u32::from_le_bytes(buf);
            if raw != 0 {
                let value = self.a.uint_lit(raw.into(), elem, self.span(lo));
                items.push(InitElem {
                    designator: D::ArrayIndex(i as u64),
                    value,
                });
            }
        }
        Ok(self.list(ty, &items, lo))
    }
    fn string_init(&mut self, ty: &mut Ty, expr: ExprId, at: usize) -> Result<bool> {
        if let (T::Array { elem, len }, E::StringLit(id)) = (self.kind(*ty), self.a.expr(expr).kind)
        {
            let width = self.t.size_of(elem);
            if !self.t.is_integer(elem) || !matches!(width, 1 | 2 | 4) {
                return Err(self.err(at, "invalid string initializer element"));
            }
            if let T::Array { elem: src, .. } = self.kind(self.a.expr(expr).ty)
                && self.t.size_of(src) != width
            {
                return Err(self.err(at, "string literal has incompatible element width"));
            }
            let n = self.a.get_bytes(id).len() as u64 / width;
            if len.is_some_and(|l| l < n.saturating_sub(1)) {
                return Err(self.err(at, "string too long"));
            }
            if len.is_none() {
                *ty = self.t.intern_array(elem, Some(n));
            }
            return Ok(true);
        }
        Ok(false)
    }
    fn init_convert(&mut self, id: ExprId, ty: Ty, lo: usize) -> Result<ExprId> {
        if matches!(self.kind(ty), T::Enum(_)) {
            return self.cast(id, ty, lo);
        }
        self.check(id, ty)
    }
    pub(super) fn initializer(&mut self, ty: &mut Ty, lo: usize, hi: usize) -> Result<ExprId> {
        if lo >= hi {
            return Err(self.err(lo, "expected initializer"));
        }
        if self.word(lo) != "{" {
            if self.v.tokens[lo].kind == k::STRING && matches!(self.kind(*ty), T::Array { .. }) {
                let mut pos = lo;
                let e = self.string_literal(&mut pos, hi, true)?;
                if pos != hi || !self.string_init(ty, e, lo)? {
                    return Err(self.err(pos, "invalid string initializer"));
                }
                return Ok(e);
            }
            let e = self.expr(lo, hi)?;
            if self.string_init(ty, e, lo)? {
                return Ok(e);
            }
            return self.init_convert(e, *ty, lo);
        }
        self.enter(lo)?;
        let close = self.close(lo, hi)?;
        if close + 1 != hi {
            return Err(self.err(close + 1, "unexpected token following initializer"));
        }
        let parts = self.parts(lo + 1, close);
        if parts.len() == 1
            && matches!(self.kind(*ty),T::Array{elem,..} if self.t.is_integer(elem))
            && self.v.tokens[parts[0].0].kind == k::STRING
        {
            self.nesting -= 1;
            return self.initializer(ty, parts[0].0, parts[0].1);
        }
        if !self.aggregate(*ty) {
            let e = match parts.as_slice() {
                [] => {
                    let zero = self.int(0, lo);
                    self.init_convert(zero, *ty, lo)?
                }
                &[(start, end)] => self.initializer(ty, start, end)?,
                _ => return Err(self.err(lo, "excess scalar initializer")),
            };
            self.nesting -= 1;
            return Ok(e);
        }
        let mut items = vec![];
        let mut path = vec![];
        self.next_child(&mut path, *ty, 0);
        let mut size = 0;
        for (mut pos, last) in parts {
            if matches!(self.word(pos), "." | "[") {
                self.designated(&mut path, *ty, &mut pos, last)?;
            }
            let &(parent, n) = path
                .last()
                .ok_or_else(|| self.err(pos, "excess initializer"))?;
            let fresh = path[0].1 >= size;
            size = size.max(
                path[0]
                    .1
                    .checked_add(1)
                    .ok_or_else(|| self.err(pos, "array size overflow"))?,
            );
            let mut sub = self
                .child(parent, n)
                .ok_or_else(|| self.err(pos, "invalid initializer"))?
                .1;
            let value = if pos < last
                && self.v.tokens[pos].kind == k::STRING
                && matches!(self.kind(sub),T::Array{elem,..} if self.t.is_integer(elem))
            {
                self.string_elements(sub, pos, last)?
            } else if self.word(pos) == "{" {
                self.initializer(&mut sub, pos, last)?
            } else {
                let e = self.expr(pos, last)?;
                let src = self.a.expr(e).ty;
                loop {
                    if self.string_init(&mut sub, e, pos)? {
                        break e;
                    }
                    if !self.aggregate(sub)
                        || self.t.unqualified(sub) == self.t.unqualified(src)
                        || self.t.is_complex(sub)
                    {
                        break self.init_convert(e, sub, pos)?;
                    }
                    if !self.next_child(&mut path, sub, 0) {
                        return Err(self.err(pos, "empty aggregate initializer"));
                    }
                    sub = self.child(sub, path.last().unwrap().1).unwrap().1;
                }
            };
            self.insert(&mut items, &path, value, pos, fresh)?;
            while let Some((parent, n)) = path.pop() {
                if self.next_child(&mut path, parent, n + 1) {
                    break;
                }
            }
        }
        if let T::Array { elem, len: None } = self.kind(*ty) {
            if self
                .t
                .size_of(elem)
                .checked_mul(size)
                .is_none_or(|n| n > isize::MAX as u64)
            {
                return Err(self.err(lo, "array too large"));
            }
            *ty = self.t.intern_array(elem, Some(size));
        }
        self.nesting -= 1;
        Ok(self.list(*ty, &items, lo))
    }
}
