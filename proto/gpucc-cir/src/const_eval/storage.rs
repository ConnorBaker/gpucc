//! Automatic objects have unique keys (not VarIds, which recur in calls).
//! A place is a base address + byte offset, or a bitfield within the record
//! at that address. Never re-evaluate a base or index for a compound store.
use super::*;

#[derive(Clone)]
pub(super) struct Place {
    addr: V,
    bit: Option<(RecordId, u32)>,
}
impl Place {
    pub(super) fn new(addr: V) -> Self {
        Self { addr, bit: None }
    }
}

// Byte offsets alone do not distinguish a one-past pointer from a
// pointer to the next field, or overlapping members of the same union.
// Retain that distinction through copies, calls, and stores of pointers.
#[derive(Clone, Debug, PartialEq)]
pub struct Subobject {
    base: V,
    start: i64,
    size: u64,
    unions: Vec<(RecordId, u32)>,
}

#[derive(Clone, Copy)]
struct Access<'a> {
    target: Ty,
    bit: Option<(RecordId, u32)>,
    unions: &'a [(RecordId, u32)],
}

impl V {
    pub(super) fn base_address(&self) -> &V {
        match self {
            V::Subobject(s) => &s.base,
            _ => self,
        }
    }
    fn unions(&self) -> &[(RecordId, u32)] {
        match self {
            V::Subobject(s) => &s.unions,
            _ => &[],
        }
    }
    pub(super) fn address(&self) -> Option<i64> {
        match self.base_address() {
            V::Local(_, off) | V::Global(_, off) | V::StringLit(_, off) => Some(*off),
            _ => None,
        }
    }
    pub(super) fn is_pointer(&self) -> bool {
        self.address().is_some() || *self == V::NullPtr
    }
    fn set_offset(&mut self, off: i64) -> Result<()> {
        let base = match self {
            V::Subobject(s) => &mut s.base,
            _ => self,
        };
        match base {
            V::Local(_, o) | V::Global(_, o) | V::StringLit(_, o) => *o = off,
            _ => return Err(Error::NotConstant("invalid pointer arithmetic")),
        }
        Ok(())
    }
    pub(super) fn integer_offset(mut self, delta: i128, signed: bool) -> Result<Self> {
        let off = self
            .address()
            .ok_or(Error::NotConstant("expected symbol"))?;
        self.set_offset(if signed {
            i128::from(off)
                .checked_add(delta)
                .and_then(|x| x.try_into().ok())
                .ok_or(Error::SignedOverflow)?
        } else {
            off.wrapping_add(delta as i64)
        })?;
        Ok(self)
    }
    pub(super) fn pointer_difference(&self, b: &Self) -> Result<i128> {
        let bounds = |v: &V| match v {
            V::Subobject(s) => Some((s.start, s.size)),
            _ => None,
        };
        if bounds(self) != bounds(b) || self.unions() != b.unions() {
            return Err(Error::NotConstant("pointers to different subobjects"));
        }
        self.distance(b)
    }
    pub(super) fn distance(&self, b: &Self) -> Result<i128> {
        match (self.base_address(), b.base_address()) {
            (V::Local(a, x), V::Local(b, y)) if a == b => Ok(i128::from(*x) - i128::from(*y)),
            (V::Global(a, x), V::Global(b, y)) if a == b => Ok(i128::from(*x) - i128::from(*y)),
            (V::StringLit(a, x), V::StringLit(b, y)) if a == b => {
                Ok(i128::from(*x) - i128::from(*y))
            }
            _ => Err(Error::NotConstant("pointers to different objects")),
        }
    }
}

impl<'a> CirConstEval<'a> {
    pub(super) fn check_access(&self, ty: Ty) -> Result<()> {
        let q = self.types.top_quals(ty);
        if q.is_volatile() || q.is_atomic() {
            return Err(Error::NotConstant(
                "volatile or atomic access in constant expression",
            ));
        }
        Ok(())
    }
    fn member_index(&self, r: RecordId, m: Member) -> Result<usize> {
        self.layout(r)?
            .member_order
            .iter()
            .position(|&x| x == m)
            .ok_or(Error::OutOfBounds)
    }
    fn truncate_field(&self, b: &BitfieldLayout, value: V) -> Result<V> {
        let width = b
            .bit_width
            .min((self.types.size_of(b.storage_ty) * 8) as u16);
        if width == 0 {
            return Err(Error::OutOfBounds);
        }
        if b.is_bool {
            return Ok(V::Bool(value.truth()?));
        }
        let raw = value
            .raw_bits()
            .ok_or(Error::NotConstant("non-integral bitfield value"))?
            & V::mask_for_bits(width);
        let sign = b.is_signed && raw & (1 << (width - 1)) != 0;
        self.integer(
            b.storage_ty,
            if sign {
                raw | !V::mask_for_bits(width)
            } else {
                raw
            },
        )
    }
    pub(super) fn set_member(&self, record: &mut V, n: usize, value: V) -> Result<()> {
        let V::Record { record_id, fields } = record else {
            return Err(Error::NotConstant("expected record"));
        };
        let layout = self.layout(*record_id)?;
        let ty = layout.member_type(n).ok_or(Error::OutOfBounds)?;
        let mut value = self.convert(value, ty)?;
        if let Member::Bitfield(i) = layout.member_order[n] {
            value = self.truncate_field(&layout.bitfields[i as usize], value)?;
        }
        if self.types.record_def(*record_id).kind.is_union() {
            fields.fill(V::Uninit);
        }
        *fields.get_mut(n).ok_or(Error::OutOfBounds)? = value;
        Ok(())
    }
    // Locate only actual typed subobjects; never accept padding or a
    // reinterpretation of arbitrary bytes as another object.
    fn locate<'b>(
        &self,
        v: &'b mut V,
        ty: Ty,
        offset: u64,
        mut access: Access<'_>,
        mut write: Option<&mut Budget>,
    ) -> Result<&'b mut V> {
        self.check_access(ty)?;
        if write.is_some() && self.types.top_quals(ty).is_const() {
            return Err(Error::NotConstant("write to const object"));
        }
        if offset == 0
            && self.types.non_ref_unqualified(ty) == self.types.non_ref_unqualified(access.target)
            && access.bit.is_none()
            && access.unions.is_empty()
        {
            return Ok(v);
        }
        match (self.kind(ty), v) {
            (CirType::Array { elem, .. } | CirType::Vector { elem, .. }, V::Array(items)) => {
                let size = self.types.size_of(elem);
                let idx = offset.checked_div(size).ok_or(Error::OutOfBounds)?;
                self.locate(
                    items.get_mut(idx as usize).ok_or(Error::OutOfBounds)?,
                    elem,
                    offset % size,
                    access,
                    write,
                )
            }
            (CirType::Record(r), V::Record { fields, .. }) => {
                let layout = self.layout(r)?;
                let union = self.types.record_def(r).kind.is_union();
                if let Some((owner, n)) = access.bit
                    && owner == r
                    && offset == 0
                {
                    let idx = self.member_index(r, Member::Bitfield(n))?;
                    if union && write.is_some() {
                        fields.fill(V::Uninit);
                    }
                    return fields.get_mut(idx).ok_or(Error::OutOfBounds);
                }
                if union && let Some((&(owner, i), path)) = access.unions.split_first() {
                    if owner != r {
                        return Err(Error::OutOfBounds);
                    }
                    let idx = self.member_index(r, Member::Field(i))?;
                    let member_ty = layout.fields[i as usize].ty;
                    if fields.get(idx) == Some(&V::Uninit) {
                        // An assignment through an inactive union member
                        // can start the lifetime of its nested subobjects.
                        let budget = write.as_deref_mut().ok_or(Error::Uninitialized)?;
                        let member = self.empty(member_ty, false, budget)?;
                        fields.fill(V::Uninit);
                        fields[idx] = member;
                    }
                    access.unions = path;
                    return self.locate(
                        fields.get_mut(idx).ok_or(Error::OutOfBounds)?,
                        member_ty,
                        offset,
                        access,
                        write,
                    );
                }
                for (&m, value) in layout.member_order.iter().zip(fields.iter_mut()) {
                    let Member::Field(i) = m else {
                        continue;
                    };
                    let f = &layout.fields[i as usize];
                    if offset >= f.byte_offset
                        && offset - f.byte_offset < f.size
                        && !(union && *value == V::Uninit)
                    {
                        return self.locate(value, f.ty, offset - f.byte_offset, access, write);
                    }
                }
                Err(Error::OutOfBounds)
            }
            (CirType::Complex { .. }, V::Complex { real, imag }) => {
                let elem = self.types.complex_element_ty(ty).unwrap();
                let size = self.types.size_of(elem);
                if offset >= size * 2 {
                    return Err(Error::OutOfBounds);
                }
                let part = if offset < size { real } else { imag };
                self.locate(part, elem, offset % size, access, write)
            }
            _ => Err(Error::OutOfBounds),
        }
    }
}

impl Machine<'_> {
    pub(super) fn bind(&mut self, var: Option<VarId>, ty: Ty, value: V) -> V {
        let key = self.next_key;
        self.next_key += 1;
        self.storage.push(Object {
            key,
            var,
            ty,
            value,
        });
        V::Local(key, 0)
    }
    pub(super) fn local_place(&self, var: VarId) -> Eval<Place> {
        let obj = self.storage[self.frame..]
            .iter()
            .rev()
            .find(|o| o.var == Some(var))
            .ok_or(Error::Uninitialized)?;
        if matches!(
            self.types.get(self.types.unqualified(obj.ty)),
            CirType::Ref { .. }
        ) {
            return Ok(Place::new(obj.value.clone()));
        }
        Ok(Place::new(V::Local(obj.key, 0)))
    }
    pub(super) fn global_address(&self, d: DeclId) -> Eval<V> {
        if self.local_only || matches!(self.arena.decl(d), CirDecl::GlobalVar { is_tls: true, .. })
        {
            return reject("non-static address in constant expression");
        }
        Ok(V::Global(d, 0))
    }
    pub(super) fn global(&mut self, d: DeclId) -> Eval<V> {
        let CirDecl::GlobalVar {
            ty,
            init: Some(init),
            is_const,
            is_tls: false,
            ..
        } = *self.arena.decl(d)
        else {
            return reject("global has no constant initializer");
        };
        if self.local_only || !(is_const || self.types.top_quals(ty).is_const()) {
            return reject("read of nonconstant global");
        }
        self.check_access(ty)?;
        let mark = self.storage.len();
        let caller = std::mem::replace(&mut self.frame, mark);
        let v = self.initializer(ty, init);
        self.frame = caller;
        self.storage.truncate(mark);
        v
    }
    // An extent of zero permits address formation at the end. A read,
    // write, array decay or member selection must fit its complete extent.
    fn checked_offset(&self, ptr: &V, delta: i128, extent: u64) -> Eval<i64> {
        // Even a bounded subobject ceases to exist with its parent.
        let root_size = match ptr.base_address() {
            V::Local(id, _) => {
                let obj = self
                    .storage
                    .iter()
                    .rev()
                    .find(|obj| obj.key == *id)
                    .ok_or(Error::OutOfBounds)?;
                Some(self.types.size_of(obj.ty))
            }
            V::Global(id, _) => match *self.arena.decl(*id) {
                CirDecl::GlobalVar { ty, .. } if self.types.is_complete(ty) => {
                    Some(self.types.size_of(ty))
                }
                _ => None,
            },
            V::StringLit(id, _) => Some(self.arena.get_bytes(*id).len() as u64),
            _ => return reject("invalid pointer arithmetic"),
        };
        let (start, size) = match ptr {
            V::Subobject(s) => (s.start, Some(s.size)),
            _ => (0, root_size),
        };
        let off = ptr.address().ok_or(Error::OutOfBounds)?;
        let result = delta.checked_add(off.into()).ok_or(Error::OutOfBounds)?;
        if result < start.into()
            || size.is_some_and(|n| result > i128::from(start) + i128::from(n) - i128::from(extent))
        {
            return Err(Error::OutOfBounds.into());
        }
        Ok(result.try_into().map_err(|_| Error::OutOfBounds)?)
    }
    pub(super) fn offset(&self, mut ptr: V, index: i128, stride: u64) -> Eval<V> {
        let delta = index.checked_mul(stride.into()).ok_or(Error::OutOfBounds)?;
        ptr.set_offset(self.checked_offset(&ptr, delta, 0)?)?;
        Ok(ptr)
    }
    fn subobject(
        &self,
        mut addr: V,
        off: u64,
        size: u64,
        union: Option<(RecordId, u32)>,
    ) -> Eval<V> {
        let start = self.checked_offset(&addr, off.into(), size)?;
        if union.is_none() && matches!(&addr, V::Subobject(s) if s.start == start && s.size == size)
        {
            return Ok(addr);
        }
        addr.set_offset(start)?;
        let (base, mut unions) = match addr {
            V::Subobject(s) => (s.base, s.unions),
            base => (base, Vec::new()),
        };
        unions.extend(union);
        Ok(V::Subobject(Box::new(Subobject {
            base,
            start,
            size,
            unions,
        })))
    }
    pub(super) fn array_start(&mut self, id: ExprId) -> Eval<V> {
        let addr = self.address(id)?;
        let e = self.arena.expr(id);
        // Top-level objects already carry the array's bound. Narrow an
        // enclosing array only when decaying an array-valued subobject.
        if matches!(self.kind(e.ty), CirType::Array { len: Some(_), .. })
            && !matches!(
                e.kind,
                E::GlobalRef(_) | E::StringLit(_) | E::CompoundLiteral { .. }
            )
        {
            // In particular m[i] in a matrix decays to a pointer bounded
            // by this row, not by the complete enclosing array.
            self.subobject(addr, 0, self.types.size_of(e.ty), None)
        } else {
            Ok(addr)
        }
    }
    pub(super) fn address(&mut self, id: ExprId) -> Eval<V> {
        let p = self.place_mode(id, true)?;
        if p.bit.is_some() {
            return reject("cannot take address of bitfield");
        }
        Ok(p.addr)
    }
    pub(super) fn place(&mut self, id: ExprId) -> Eval<Place> {
        self.place_mode(id, false)
    }
    fn place_mode(&mut self, id: ExprId, allow_end: bool) -> Eval<Place> {
        self.budget.enter()?;
        let p = self.place_inner(self.arena.expr(id), allow_end);
        self.budget.depth -= 1;
        p
    }
    // Preserve the array bound across the explicit decay inserted by
    // typechecking. An index at the end can form &a[N], never a load/store.
    pub(super) fn check_index(&self, base: ExprId, n: i128, allow_end: bool) -> Result<()> {
        let e = self.arena.expr(base);
        let ty = match e.kind {
            E::Cast {
                kind: CastKind::ArrayToPtrDecay,
                src,
                ..
            } => self.arena.expr(src).ty,
            _ => e.ty,
        };
        let len = match self.kind(ty) {
            CirType::Array { len: Some(len), .. } => len,
            CirType::Vector { lanes, .. } => lanes.into(),
            _ => return Ok(()),
        };
        if n < 0 || n > len.into() || (n == len.into() && !allow_end) {
            return Err(Error::OutOfBounds);
        }
        Ok(())
    }
    fn place_inner(&mut self, e: CirExpr, allow_end: bool) -> Eval<Place> {
        let addr = match e.kind {
            E::VarRef(v) => return self.local_place(v),
            E::GlobalRef(d) => self.global_address(d)?,
            E::StringLit(id) => V::StringLit(id, 0),
            E::Unary {
                op: UnaryOp::Deref,
                operand,
            } => self.expr(operand)?,
            E::Unary {
                op: op @ (UnaryOp::ComplexReal | UnaryOp::ComplexImag),
                operand,
            } => {
                let base = self.address(operand)?;
                self.offset(
                    base,
                    i128::from(op == UnaryOp::ComplexImag),
                    self.types.size_of(e.ty),
                )?
            }
            E::MemberAccess {
                base,
                record,
                field_idx,
                is_arrow,
            } => {
                let addr = if is_arrow {
                    self.expr(base)?
                } else {
                    self.address(base)?
                };
                self.checked_offset(&addr, 0, self.layout(record)?.total_size)?;
                let field = self
                    .layout(record)?
                    .fields
                    .get(field_idx as usize)
                    .ok_or(Error::OutOfBounds)?;
                let union = self
                    .types
                    .record_def(record)
                    .kind
                    .is_union()
                    .then_some((record, field_idx));
                self.subobject(addr, field.byte_offset, field.size, union)?
            }
            E::BitfieldAccess {
                base,
                record,
                bitfield_idx,
                is_arrow,
            } => {
                let addr = if is_arrow {
                    self.expr(base)?
                } else {
                    self.address(base)?
                };
                return Ok(Place {
                    addr,
                    bit: Some((record, bitfield_idx)),
                });
            }
            E::Subscript { base, index }
            | E::VectorSubscript {
                vec_expr: base,
                lane_index: index,
            } => {
                let base_ty = self.arena.expr(base).ty;
                let addr = if self.types.is_pointer(base_ty) {
                    self.expr(base)?
                } else {
                    self.array_start(base)?
                };
                let n = self.expr(index)?.as_i128().ok_or(Error::OutOfBounds)?;
                self.check_index(base, n, allow_end)?;
                self.offset(addr, n, self.types.size_of(e.ty))?
            }
            E::Select {
                cond,
                then_expr,
                else_expr,
            } => {
                let c = self.expr(cond)?.truth()?;
                return self.place_mode(if c { then_expr } else { else_expr }, allow_end);
            }
            E::Binary {
                op: BinOp::Comma,
                lhs,
                rhs,
            } => {
                self.expr(lhs)?;
                return self.place_mode(rhs, allow_end);
            }
            E::CompoundLiteral { ty, init } => {
                let v = self.initializer(ty, init)?;
                self.bind(None, ty, v)
            }
            E::Cast { src, target_ty, .. }
                if matches!(self.types.get(target_ty), CirType::Ref { .. }) =>
            {
                self.address(src)?
            }
            _ => return reject("not a constant lvalue"),
        };
        Ok(Place::new(addr))
    }
    fn access<'p>(&self, p: &'p Place, target: Ty) -> Eval<Access<'p>> {
        let extent = match p.bit {
            Some((r, _)) => self.layout(r)?.total_size,
            None => self.types.size_of(self.types.non_ref_unqualified(target)),
        };
        self.checked_offset(&p.addr, 0, extent)?;
        Ok(Access {
            target,
            bit: p.bit,
            unions: p.addr.unions(),
        })
    }
    pub(super) fn read(&mut self, p: Place, ty: Ty) -> Eval<V> {
        self.check_access(ty)?;
        let access = self.access(&p, ty)?;
        let v = match *p.addr.base_address() {
            V::Local(key, off) => {
                let obj = self
                    .storage
                    .iter_mut()
                    .rev()
                    .find(|o| o.key == key)
                    .ok_or(Error::OutOfBounds)?;
                self.cx
                    .locate(&mut obj.value, obj.ty, off as u64, access, None)?
                    .clone()
            }
            V::Global(d, off) => {
                let CirDecl::GlobalVar { ty: root, .. } = *self.arena.decl(d) else {
                    return reject("function is not an object");
                };
                let mut v = self.global(d)?;
                self.locate(&mut v, root, off as u64, access, None)?.clone()
            }
            V::StringLit(id, off) if self.types.size_of(ty) == 1 => self.integer(
                ty,
                (*self
                    .arena
                    .get_bytes(id)
                    .get(off as usize)
                    .ok_or(Error::OutOfBounds)?)
                .into(),
            )?,
            _ => return reject("invalid pointer dereference"),
        };
        Ok(v.initialized()?)
    }
    pub(super) fn write(&mut self, p: Place, ty: Ty, mut v: V) -> Eval<V> {
        self.check_access(ty)?;
        let access = self.access(&p, ty)?;
        let V::Local(key, off) = *p.addr.base_address() else {
            return reject("write to non-local object");
        };
        if let Some((r, n)) = p.bit {
            v = self.truncate_field(
                self.layout(r)?
                    .bitfields
                    .get(n as usize)
                    .ok_or(Error::OutOfBounds)?,
                v,
            )?;
        }
        let obj = self
            .storage
            .iter_mut()
            .rev()
            .find(|o| o.key == key)
            .ok_or(Error::OutOfBounds)?;
        if self.cx.types.top_quals(ty).is_const() {
            return reject("write to const object");
        }
        *self.cx.locate(
            &mut obj.value,
            obj.ty,
            off as u64,
            access,
            Some(&mut self.budget),
        )? = v.clone();
        Ok(v)
    }
    pub(super) fn member(
        &mut self,
        base: ExprId,
        r: RecordId,
        m: Member,
        arrow: bool,
        ty: Ty,
    ) -> Eval<V> {
        self.check_access(ty)?;
        let base = self.expr(base)?;
        let value = if arrow {
            self.read(Place::new(base), self.types.record_type_id(r))?
        } else {
            base
        };
        let V::Record { record_id, fields } = value else {
            return reject("expected record value");
        };
        if record_id != r {
            return reject("wrong record type");
        }
        Ok(fields
            .get(self.member_index(r, m)?)
            .ok_or(Error::OutOfBounds)?
            .clone()
            .initialized()?)
    }
}

impl CirConstEval<'_> {
    // Both declarations and activation of a nested union member use the
    // same bounded creation of uninitialized aggregate storage.
    fn empty(&self, ty: Ty, zero: bool, budget: &mut Budget) -> Result<V> {
        budget.enter()?;
        let result = self.empty_inner(ty, zero, budget);
        budget.depth -= 1;
        result
    }
    fn empty_inner(&self, ty: Ty, zero: bool, budget: &mut Budget) -> Result<V> {
        Ok(match self.kind(ty) {
            CirType::Array { elem, len: Some(_) } | CirType::Vector { elem, .. } => {
                let n = match self.kind(ty) {
                    CirType::Array { len: Some(n), .. } => n,
                    CirType::Vector { lanes, .. } => lanes.into(),
                    _ => unreachable!(),
                };
                if n > budget.remaining {
                    return Err(Error::StepLimit);
                }
                V::Array(
                    (0..n)
                        .map(|_| self.empty(elem, zero, budget))
                        .collect::<Result<_>>()?,
                )
            }
            CirType::Record(record_id) => {
                let layout = self.layout(record_id)?;
                let mut fields = Vec::new();
                let union = self.types.record_def(record_id).kind.is_union();
                let mut active = false;
                for (n, &member) in layout.member_order.iter().enumerate() {
                    let skip = matches!(member, Member::Bitfield(i) if layout.bitfields[i as usize].name.is_none());
                    fields.push(if skip || (union && active) {
                        V::Uninit
                    } else {
                        active = true;
                        self.empty(layout.member_type(n).unwrap(), zero, budget)?
                    });
                }
                V::Record { record_id, fields }
            }
            CirType::Complex { .. } => {
                let elem = self.types.complex_element_ty(ty).unwrap();
                let v = self.empty(elem, zero, budget)?;
                V::complex(v.clone(), v)
            }
            _ if !zero => V::Uninit,
            CirType::Ptr { .. }
            | CirType::NullPtr
            | CirType::MemberDataPtr { .. }
            | CirType::MemberFuncPtr { .. } => V::NullPtr,
            CirType::Float { .. } => self.float(ty, 0)?,
            CirType::Array { len: None, .. } => V::Array(vec![]),
            _ => self.integer(ty, 0)?,
        })
    }
}

impl Machine<'_> {
    pub(super) fn empty_value(&mut self, ty: Ty, zero: bool) -> Eval<V> {
        Ok(self.cx.empty(ty, zero, &mut self.budget)?)
    }
    pub(super) fn reference(&mut self, e: ExprId, ty: Ty) -> Eval<V> {
        if self.arena.expr(e).value_cat.is_glvalue() {
            return self.address(e);
        }
        let CirType::Ref { referent, .. } = *self.types.get(self.types.unqualified(ty)) else {
            return reject("expected reference");
        };
        let v = self.expr(e)?;
        Ok(self.bind(None, referent, self.convert(v, referent)?))
    }
    pub(super) fn initializer(&mut self, ty: Ty, e: ExprId) -> Eval<V> {
        if self.is_reference(ty) {
            return self.reference(e, ty);
        }
        if let (CirType::Array { elem, len: Some(n) }, E::StringLit(id)) =
            (self.kind(ty), self.arena.expr(e).kind)
        {
            self.budget.charge(n)?;
            let bytes = self.arena.get_bytes(id);
            let width = self.types.size_of(elem) as usize;
            if !matches!(width, 1 | 2 | 4) {
                return reject("unsupported wide string initializer");
            }
            return Ok(V::Array(
                (0..n)
                    .map(|i| {
                        let mut word = [0u8; 4];
                        for (j, byte) in word[..width].iter_mut().enumerate() {
                            *byte = bytes.get(i as usize * width + j).copied().unwrap_or(0);
                        }
                        self.integer(elem, u32::from_le_bytes(word).into())
                    })
                    .collect::<Result<_>>()?,
            ));
        }
        let v = self.expr(e)?;
        Ok(self.convert(v, ty)?)
    }
    pub(super) fn init_list(&mut self, ty: Ty, elems: InitElemSlice) -> Eval<V> {
        use InitDesignator::*;
        let mut v = self.empty_value(ty, true)?;
        let mut n = 0;
        for item in self.cx.arena.get_init_elems(elems) {
            match &mut v {
                V::Record { record_id, .. } => {
                    let r = *record_id;
                    let layout = self.cx.layout(r)?;
                    match item.designator {
                        Field(i) => n = self.member_index(r, Member::Field(i))?,
                        Bitfield(i) => n = self.member_index(r, Member::Bitfield(i))?,
                        Positional => {
                            if self.types.record_def(r).kind.is_union() && n != 0 {
                                return reject("excess union initializer");
                            }
                            while matches!(layout.member_order.get(n), Some(Member::Bitfield(i)) if layout.bitfields[*i as usize].name.is_none())
                            {
                                n += 1;
                            }
                        }
                        _ => return reject("invalid record designator"),
                    }
                    let value = self.initializer(
                        layout.member_type(n).ok_or(Error::OutOfBounds)?,
                        item.value,
                    )?;
                    self.set_member(&mut v, n, value)?;
                }
                V::Array(values) => {
                    match item.designator {
                        ArrayIndex(i) => n = i as usize,
                        Positional => {}
                        _ => return reject("invalid array designator"),
                    }
                    let elem = match self.kind(ty) {
                        CirType::Array { elem, .. } | CirType::Vector { elem, .. } => elem,
                        _ => unreachable!(),
                    };
                    *values.get_mut(n).ok_or(Error::OutOfBounds)? =
                        self.initializer(elem, item.value)?;
                }
                V::Complex { real, imag } => {
                    let slot = match n {
                        0 => real,
                        1 => imag,
                        _ => return Err(Error::OutOfBounds.into()),
                    };
                    **slot =
                        self.initializer(self.types.complex_element_ty(ty).unwrap(), item.value)?;
                }
                _ if n == 0 => v = self.initializer(ty, item.value)?,
                _ => return Err(Error::OutOfBounds.into()),
            }
            n += 1;
        }
        Ok(v)
    }
}

impl CirConstEval<'_> {
    /// Write target-layout little-endian bytes. Padding and pointer slots
    /// start zeroed; emit relocations only for the final active subobjects.
    pub fn serialize(&self, ty: Ty, value: &V) -> Result<CirStaticInit> {
        let size = usize::try_from(self.types.size_of(ty)).map_err(|_| Error::OutOfBounds)?;
        let mut result = CirStaticInit::default();
        result
            .bytes
            .try_reserve_exact(size)
            .map_err(|_| Error::OutOfBounds)?;
        result.bytes.resize(size, 0);
        self.emit(&mut result, 0, ty, value)?;
        Ok(result)
    }
    fn emit(&self, out: &mut CirStaticInit, base: u64, ty: Ty, value: &V) -> Result<()> {
        let size = self.types.size_of(ty);
        let end = base.checked_add(size).ok_or(Error::OutOfBounds)?;
        if end > out.bytes.len() as u64 {
            return Err(Error::OutOfBounds);
        }
        let value = value.base_address();
        match (self.kind(ty), value) {
            (
                CirType::Ptr { .. } | CirType::Int { .. } | CirType::Func(_),
                V::Global(..) | V::StringLit(..),
            ) => {
                let (target, addend) = match *value {
                    V::Global(d, off) => (CirRelocTarget::Global(d), off),
                    V::StringLit(id, off) => (CirRelocTarget::StringLit(id), off),
                    _ => unreachable!(),
                };
                if size != u64::from(self.types.layout_config().pointer_bytes) {
                    return Err(Error::NotConstant("relocation width mismatch"));
                }
                out.relocs.push(CirConstReloc {
                    offset: base,
                    target,
                    addend,
                });
            }
            (CirType::Array { elem, .. } | CirType::Vector { elem, .. }, V::Array(values)) => {
                let len = match self.kind(ty) {
                    CirType::Array { len, .. } => len.unwrap_or(0),
                    CirType::Vector { lanes, .. } => lanes.into(),
                    _ => unreachable!(),
                };
                if len != values.len() as u64 {
                    return Err(Error::OutOfBounds);
                }
                for (n, v) in values.iter().enumerate() {
                    self.emit(out, base + n as u64 * self.types.size_of(elem), elem, v)?;
                }
            }
            (CirType::Complex { .. }, V::Complex { real, imag }) => {
                let elem = self.types.complex_element_ty(ty).unwrap();
                self.emit(out, base, elem, real)?;
                self.emit(out, base + self.types.size_of(elem), elem, imag)?;
            }
            (CirType::Record(r), V::Record { record_id, fields }) if *record_id == r => {
                let l = self.layout(r)?;
                if fields.len() != l.member_order.len() {
                    return Err(Error::OutOfBounds);
                }
                let union = self.types.record_def(r).kind.is_union();
                if union && fields.iter().filter(|v| **v != V::Uninit).count() > 1 {
                    return Err(Error::NotConstant("multiple active union members"));
                }
                for (&m, value) in l.member_order.iter().zip(fields) {
                    if union && *value == V::Uninit {
                        continue;
                    }
                    match m {
                        Member::Field(i) => {
                            let f = &l.fields[i as usize];
                            self.emit(out, base + f.byte_offset, f.ty, value)?;
                        }
                        Member::Bitfield(i) => {
                            let b = &l.bitfields[i as usize];
                            if b.name.is_none() {
                                continue;
                            }
                            let v = self
                                .truncate_field(b, value.clone())?
                                .raw_bits()
                                .ok_or(Error::Uninitialized)?;
                            let bits = b.bit_width.min(if b.is_bool {
                                1
                            } else {
                                (self.types.size_of(b.storage_ty) * 8) as u16
                            });
                            // Scatter from the actual lsb; a packed 128-bit
                            // field may touch seventeen bytes.
                            for bit in 0..bits {
                                let pos = bit + u16::from(b.bit_offset_in_byte);
                                let byte = base + b.lsb_byte_offset + u64::from(pos / 8);
                                *out.bytes.get_mut(byte as usize).ok_or(Error::OutOfBounds)? |=
                                    (((v >> bit) & 1) as u8) << (pos % 8);
                            }
                        }
                    }
                }
            }
            (CirType::MemberDataPtr { .. }, V::NullPtr) => {
                out.bytes[base as usize..end as usize].fill(0xff)
            }
            (_, V::Local(..)) => {
                return Err(Error::NotConstant(
                    "address of automatic storage is not static",
                ));
            }
            (_, V::Uninit) => return Err(Error::Uninitialized),
            _ => {
                let raw = self
                    .convert(value.clone(), ty)?
                    .raw_bits()
                    .ok_or(Error::NotConstant("invalid static initializer"))?;
                let data = raw.to_le_bytes();
                out.bytes[base as usize..end as usize]
                    .copy_from_slice(data.get(..size as usize).ok_or(Error::OutOfBounds)?);
            }
        }
        Ok(())
    }
}
