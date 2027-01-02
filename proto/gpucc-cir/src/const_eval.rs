//! Constant evaluation of **typed CIR**. Control and operands stay in the
//! caller's arena. Only values, automatic storage and call frames are private
//! to an evaluation; no expression tree or interpreter bytecode is built.
//!
//! CIR represents functions by `CirDecl::Function`, with no constexpr flag.
//! The caller selects candidates; calls require a definition and a constant
//! path (no volatile access, mutable globals, impure builtins, etc.). The
//! opportunistic nanopass uses the more restrictive, local-only mode.

use crate::bidir::{common_arithmetic_type, promoted_expr_type};
use crate::dialect::{CirExprKind as E, CirStmtKind as S, *};
use crate::types::{CirTypeId as Ty, CirTypeTable as Types, RecordMemberIndex as Member, *};
use CirConstError as Error;
use CirConstVal as V;

mod quad;
mod scalar;
mod storage;
use storage::Place;

/// Integers store the low `bits` of the two's-complement representation.
/// Records use `RecordLayout::member_order`, including bitfield slots.
#[derive(Clone, Debug, PartialEq)]
pub enum CirConstVal {
    Void,
    Bool(bool),
    Int {
        raw: u128,
        bits: u16,
        signed: bool,
    },
    F32(f32),
    F64(f64),
    F128(u128),
    /// Bit-preserving storage for other CIR floating formats (no arithmetic).
    FloatBits(u128),
    Complex {
        real: Box<Self>,
        imag: Box<Self>,
    },
    NullPtr,
    Global(DeclId, i64),
    StringLit(BytesId, i64),
    Array(Vec<Self>),
    Record {
        record_id: RecordId,
        fields: Vec<Self>,
    },
    /// Internal provenance token. Automatic-storage addresses cannot escape.
    #[doc(hidden)]
    Local(u64, i64),
    /// Internal bounds and union selection for an address into an aggregate.
    #[doc(hidden)]
    Subobject(Box<storage::Subobject>),
    /// Uninitialized subobject or inactive union member.
    #[doc(hidden)]
    Uninit,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CirConstError {
    DivisionByZero,
    SignedOverflow,
    InvalidShift,
    OutOfBounds,
    Uninitialized,
    StepLimit,
    RecursionLimit,
    NotConstant(&'static str),
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::DivisionByZero => "division by zero in constant expression",
            Self::SignedOverflow => "signed overflow in constant expression",
            Self::InvalidShift => "invalid shift in constant expression",
            Self::OutOfBounds => "out-of-bounds subobject access in constant expression",
            Self::Uninitialized => "read of uninitialized or inactive subobject",
            Self::StepLimit => "constant evaluation step budget exhausted",
            Self::RecursionLimit => "constant evaluation recursion limit exceeded",
            Self::NotConstant(msg) => msg,
        })
    }
}
impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CirRelocTarget {
    Global(DeclId),
    StringLit(BytesId),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CirConstReloc {
    pub offset: u64,
    pub target: CirRelocTarget,
    pub addend: i64,
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CirStaticInit {
    pub bytes: Vec<u8>,
    pub relocs: Vec<CirConstReloc>,
}

type Result<T> = std::result::Result<T, Error>;

/// A reusable read-only view. Each public evaluation gets a fresh budget and
/// storage, including after a diagnostic. Nested calls share both.
#[derive(Clone, Copy)]
pub struct CirConstEval<'a> {
    types: &'a Types,
    arena: &'a CirArena,
    pub step_budget: u64,
    local_only: bool,
}

impl crate::CirModule {
    pub fn const_eval(&self) -> CirConstEval<'_> {
        CirConstEval::new(&self.types, &self.arena)
    }
}

impl<'a> CirConstEval<'a> {
    pub fn new(types: &'a Types, arena: &'a CirArena) -> Self {
        Self {
            types,
            arena,
            step_budget: 1_000_000,
            local_only: false,
        }
    }
    pub fn with_step_budget(mut self, steps: u64) -> Self {
        self.step_budget = steps;
        self
    }
    pub(crate) fn local(mut self) -> Self {
        self.local_only = true;
        self
    }
    /// Evaluate an expression, rejecting escaped automatic addresses.
    pub fn eval_expr(&self, id: ExprId) -> Result<V> {
        Machine::new(*self)
            .expr(id)
            .and_then(|v| v.finish(self.types))
            .map_err(Exit::diagnostic)
    }
    /// Invoke `CirDecl::Function` with arguments in declaration order.
    pub fn eval_call(&self, func: DeclId, args: &[V]) -> Result<V> {
        Machine::new(*self)
            .call(func, args)
            .and_then(|v| v.finish(self.types))
            .map_err(Exit::diagnostic)
    }
    /// Evaluate and serialize in one operation, using the destination's
    /// declared type for conversion, layout and string initialization.
    pub fn eval_initializer(&self, ty: Ty, init: ExprId) -> Result<CirStaticInit> {
        let value = Machine::new(*self)
            .initializer(ty, init)
            .map_err(Exit::diagnostic)?;
        self.serialize(ty, &value)
    }
    fn is_reference(&self, ty: Ty) -> bool {
        matches!(
            self.types.get(self.types.unqualified(ty)),
            CirType::Ref { .. }
        )
    }
    fn kind(&self, ty: Ty) -> CirType {
        *self.types.get(self.types.non_ref_unqualified(ty))
    }
    fn layout(&self, r: RecordId) -> Result<&'a RecordLayout> {
        self.types
            .record_layout(r)
            .ok_or(Error::NotConstant("incomplete record"))
    }
}

// Control transfers propagate even through nested GNU statement-expressions.
#[derive(Debug)]
enum Exit {
    Break,
    Continue,
    Return(V),
    Fault(Error),
}
impl From<Error> for Exit {
    fn from(e: Error) -> Self {
        Self::Fault(e)
    }
}
impl Exit {
    fn diagnostic(self) -> Error {
        match self {
            Self::Fault(e) => e,
            _ => Error::NotConstant("control transfer outside its enclosing construct"),
        }
    }
}
type Eval<T> = std::result::Result<T, Exit>;
fn reject<T>(msg: &'static str) -> Eval<T> {
    Err(Error::NotConstant(msg).into())
}

#[derive(Clone)]
struct Object {
    key: u64,
    var: Option<VarId>,
    ty: Ty,
    value: V,
}
struct Machine<'a> {
    cx: CirConstEval<'a>,
    storage: Vec<Object>,
    next_key: u64,
    frame: usize,
    budget: Budget,
}
struct Budget {
    remaining: u64,
    depth: u32,
}
impl<'a> std::ops::Deref for Machine<'a> {
    type Target = CirConstEval<'a>;
    fn deref(&self) -> &Self::Target {
        &self.cx
    }
}
impl<'a> Machine<'a> {
    fn new(cx: CirConstEval<'a>) -> Self {
        Self {
            cx,
            storage: vec![],
            next_key: 0,
            frame: 0,
            budget: Budget {
                remaining: cx.step_budget,
                depth: 0,
            },
        }
    }
}
impl Budget {
    fn charge(&mut self, n: u64) -> Result<()> {
        self.remaining = self.remaining.checked_sub(n).ok_or(Error::StepLimit)?;
        Ok(())
    }
    fn enter(&mut self) -> Result<()> {
        self.charge(1)?;
        // Also bound native stack use for cyclic/malformed nodes and
        // nonterminating recursion with a very large step budget.
        if self.depth >= 96 {
            return Err(Error::RecursionLimit);
        }
        self.depth += 1;
        Ok(())
    }
}
impl Machine<'_> {
    fn expr(&mut self, id: ExprId) -> Eval<V> {
        self.budget.enter()?;
        let result = self.expression(self.arena.expr(id));
        self.budget.depth -= 1;
        result
    }
    fn expression(&mut self, e: CirExpr) -> Eval<V> {
        let ty = e.ty;
        if !ty.is_known() {
            return reject("untyped CIR expression");
        }
        match e.kind {
            E::IntLit(n) => Ok(self.integer(ty, n)?),
            E::FloatLit(raw) => Ok(self.float(ty, raw)?),
            E::BoolLit(b) => Ok(V::Bool(b)),
            E::NullPtrLit => Ok(V::NullPtr),
            E::StringLit(id) => Ok(V::StringLit(id, 0)),
            E::ComplexMake { real, imag } => Ok(V::complex(self.expr(real)?, self.expr(imag)?)),
            E::VarRef(v) => {
                let p = self.local_place(v)?;
                self.read(p, ty)
            }
            E::GlobalRef(d) => match self.kind(ty) {
                CirType::Func(_) | CirType::Array { .. } => self.global_address(d),
                _ => self.global(d),
            },
            E::Unary { op, operand } => self.unary(op, operand, ty),
            E::Binary { op, lhs, rhs } => {
                let a = self.expr(lhs)?;
                match op {
                    BinOp::LogicalAnd => {
                        let b = a.truth()? && self.expr(rhs)?.truth()?;
                        Ok(self.integer(ty, b as u128)?)
                    }
                    BinOp::LogicalOr => {
                        let b = a.truth()? || self.expr(rhs)?.truth()?;
                        Ok(self.integer(ty, b as u128)?)
                    }
                    BinOp::Comma => self.expr(rhs),
                    _ => {
                        let b = self.expr(rhs)?;
                        self.binary(op, a, b, ty)
                    }
                }
            }
            E::PtrDiff { lhs, rhs, stride } => {
                let a = self.expr(lhs)?;
                let b = self.expr(rhs)?;
                let delta = a.pointer_difference(&b)?;
                if stride == 0 || delta % i128::from(stride) != 0 {
                    return reject("invalid pointer difference");
                }
                Ok(self.integer(ty, (delta / i128::from(stride)) as u128)?)
            }
            E::Assign { op, lhs, rhs } => {
                let value = self.expr(rhs)?;
                self.update(lhs, op.compound_bin_op(), value, Some(rhs), false)
            }
            E::Select {
                cond,
                then_expr,
                else_expr,
            } => {
                if self.expr(cond)?.truth()? {
                    self.expr(then_expr)
                } else {
                    self.expr(else_expr)
                }
            }
            E::Cast {
                kind,
                src,
                target_ty,
            } => self.cast(kind, src, target_ty),
            E::CudaLaunch { .. } => reject("CUDA launch in constant expression"),
            E::Call { callee, args } => {
                let V::Global(f, 0) = self.expr(callee)? else {
                    return reject("not a function address");
                };
                let mut values = Vec::with_capacity(args.len as usize);
                let CirDecl::Function { sig, .. } = *self.arena.decl(f) else {
                    return reject("not a function address");
                };
                let params = &self.cx.types.func_sig(sig).params;
                for (i, &arg) in self.cx.arena.get_expr_slice(args).iter().enumerate() {
                    values.push(
                        if let Some(&ty) = params.get(i)
                            && self.is_reference(ty)
                        {
                            self.reference(arg, ty)?
                        } else {
                            self.expr(arg)?
                        },
                    );
                }
                self.call(f, &values)
            }
            E::MemberAccess {
                base,
                record,
                field_idx,
                is_arrow,
            } => self.member(base, record, Member::Field(field_idx), is_arrow, ty),
            E::BitfieldAccess {
                base,
                record,
                bitfield_idx,
                is_arrow,
            } => self.member(base, record, Member::Bitfield(bitfield_idx), is_arrow, ty),
            E::Subscript { base, index }
            | E::VectorSubscript {
                vec_expr: base,
                lane_index: index,
            } => {
                let v = self.expr(base)?;
                let n = self.expr(index)?;
                match v {
                    V::Array(values) => Ok(values
                        .get(n.index()?)
                        .ok_or(Error::OutOfBounds)?
                        .clone()
                        .initialized()?),
                    addr => {
                        let n = n.as_i128().ok_or(Error::OutOfBounds)?;
                        self.check_index(base, n, false)?;
                        let ptr = self.offset(addr, n, self.types.size_of(ty))?;
                        self.read(Place::new(ptr), ty)
                    }
                }
            }
            E::VectorInsertLane {
                vec_expr,
                lane_index,
                value,
            } => {
                let V::Array(mut v) = self.expr(vec_expr)? else {
                    return reject("expected vector");
                };
                let n = self.expr(lane_index)?.index()?;
                *v.get_mut(n).ok_or(Error::OutOfBounds)? = self.expr(value)?;
                Ok(V::Array(v))
            }
            E::VectorShuffle { lhs, rhs, mask } => {
                let (V::Array(mut a), V::Array(b)) = (self.expr(lhs)?, self.expr(rhs)?) else {
                    return reject("expected vectors");
                };
                a.extend(b);
                Ok(V::Array(
                    self.arena
                        .get_shuffle_mask(mask)
                        .iter()
                        .map(|&n| a.get(n as usize).cloned().ok_or(Error::OutOfBounds))
                        .collect::<Result<_>>()?,
                ))
            }
            E::InitList { elems } => self.init_list(ty, elems),
            E::CompoundLiteral { ty, init } => self.initializer(ty, init),
            E::StmtExpr { body, result } => {
                let mark = self.storage.len();
                let value = if let S::Scope { body, cleanups } = self.arena.stmt(body).kind {
                    self.scope(body, cleanups, result)
                } else {
                    self.stmt(body)?;
                    self.optional(result)
                };
                self.storage.truncate(mark);
                value
            }
            E::LetTmp {
                tmp_var,
                init,
                body,
            } => {
                let value = self.expr(init)?;
                let mark = self.storage.len();
                self.bind(Some(tmp_var), self.arena.var(tmp_var).ty, value);
                let result = self.expr(body);
                self.storage.truncate(mark);
                result
            }
            E::SizeOfExpr(x) | E::AlignOfExpr(x) => self.query(e.kind, self.arena.expr(x).ty, ty),
            E::SizeOfType(t) | E::AlignOfType(t) => self.query(e.kind, t, ty),
            E::OffsetOf { record, field_idx } => Ok(self.integer(
                ty,
                self.types
                    .field_offset(record, field_idx)
                    .ok_or(Error::OutOfBounds)?
                    .into(),
            )?),
            E::Builtin(b, args) => self.builtin(b, args, ty),
            E::VaArg { .. } => reject("va_arg in constant expression"),
        }
    }
    fn optional(&mut self, result: Option<ExprId>) -> Eval<V> {
        match result {
            Some(e) => self.expr(e),
            None => Ok(V::Void),
        }
    }
    fn query(&self, op: E, t: Ty, ty: Ty) -> Eval<V> {
        if !t.is_known() || !self.types.is_complete(t) {
            return reject("incomplete type in size or alignment query");
        }
        let n = if matches!(op, E::SizeOfExpr(_) | E::SizeOfType(_)) {
            self.types.size_of(t)
        } else {
            u64::from(self.types.align_of(t))
        };
        Ok(self.integer(ty, n.into())?)
    }
    fn unary(&mut self, op: UnaryOp, operand: ExprId, ty: Ty) -> Eval<V> {
        use UnaryOp::*;
        match op {
            AddrOf => return self.address(operand),
            Deref => {
                let addr = self.expr(operand)?;
                return self.read(Place::new(addr), ty);
            }
            PreInc | PreDec | PostInc | PostDec => {
                let bin = if matches!(op, PreInc | PostInc) {
                    BinOp::Add
                } else {
                    BinOp::Sub
                };
                return self.update(
                    operand,
                    Some(bin),
                    V::i32(1),
                    None,
                    matches!(op, PostInc | PostDec),
                );
            }
            _ => {}
        }
        let v = self.expr(operand)?;
        Ok(self.unary_value(op, v, ty)?)
    }
    fn update(
        &mut self,
        lhs: ExprId,
        op: Option<BinOp>,
        rhs: V,
        rhs_expr: Option<ExprId>,
        post: bool,
    ) -> Eval<V> {
        let ty = self.arena.expr(lhs).ty;
        let place = self.place(lhs)?;
        let mut old = None;
        let computed = if let Some(op) = op {
            let a = self.read(place.clone(), ty)?;
            if post {
                old = Some(a.clone());
            }
            let lp = promoted_expr_type(self.types, self.arena, lhs, ty);
            let rp = rhs_expr.map_or(Types::I32, |e| {
                promoted_expr_type(self.types, self.arena, e, self.arena.expr(e).ty)
            });
            // Reuse the checker's promotion rules (especially for narrow
            // bitfields). A typed arena has already interned the common type.
            let common = if self.types.is_pointer(lp) {
                lp
            } else {
                common_arithmetic_type(&mut self.types.clone(), lp, rp, op)
                    .filter(|t| (t.0 as usize) < self.types.len())
                    .ok_or(Error::NotConstant("invalid compound assignment operands"))?
            };
            let x = self.convert(a, common)?;
            let y = if self.types.is_pointer(common) || matches!(op, BinOp::Shl | BinOp::Shr) {
                rhs
            } else {
                self.convert(rhs, common)?
            };
            self.binary(op, x, y, common)?
        } else {
            rhs
        };
        let value = self.convert(computed, ty)?;
        let stored = self.write(place, ty, value)?;
        Ok(old.unwrap_or(stored))
    }
    fn binary(&mut self, op: BinOp, a: V, b: V, ty: Ty) -> Eval<V> {
        if matches!(op, BinOp::Add | BinOp::Sub)
            && (self.types.is_pointer(ty) || a.address().is_some() || b.address().is_some())
        {
            let (base, index) = if b.address().is_some() && op == BinOp::Add {
                (b, a)
            } else {
                (a, b)
            };
            let n = index.as_i128().ok_or(Error::OutOfBounds)?;
            let n = if op == BinOp::Sub {
                n.checked_neg().ok_or(Error::OutOfBounds)?
            } else {
                n
            };
            return match self.kind(ty) {
                CirType::Ptr { pointee, .. } => {
                    self.offset(base, n, self.types.size_of(pointee).max(1))
                }
                // A pointer-sized integer can carry a symbolic address. Its
                // displacement is in bytes, not elements, and may be negative.
                CirType::Int { signed, .. }
                    if self.types.size_of(ty)
                        == u64::from(self.types.layout_config().pointer_bytes) =>
                {
                    Ok(base.integer_offset(n, signed)?)
                }
                _ => reject("invalid address arithmetic"),
            };
        }
        Ok(self.binary_value(op, a, b, ty)?)
    }
    fn cast(&mut self, kind: CastKind, src: ExprId, ty: Ty) -> Eval<V> {
        use CastKind::*;
        if kind == ArrayToPtrDecay {
            return self.array_start(src);
        }
        if kind == FuncToPtrDecay {
            return self.address(src);
        }
        let v = self.expr(src)?;
        match kind {
            NullToPointer | NullToMemberPointer => Ok(V::NullPtr),
            VectorSplat => {
                let CirType::Vector { lanes, .. } = self.kind(ty) else {
                    return reject("invalid vector splat");
                };
                Ok(V::Array(vec![v; lanes as usize]))
            }
            TransparentUnionWrap { member_index } => {
                let mut record = self.empty_value(ty, false)?;
                self.set_member(&mut record, member_index as usize, v)?;
                Ok(record)
            }
            DerivedToBase if v != V::NullPtr => {
                let rid = |t| {
                    match self.kind(t) {
                        CirType::Ptr { pointee, .. } => self.types.as_record_id(pointee),
                        _ => None,
                    }
                    .ok_or(Error::NotConstant("expected class pointer"))
                };
                let off = self
                    .types
                    .derived_to_base_offset(rid(self.arena.expr(src).ty)?, rid(ty)?)
                    .ok_or(Error::OutOfBounds)?;
                self.offset(v, off.into(), 1)
            }
            BitCast
                if !self.types.is_complex(ty)
                    && !self.types.is_complex(self.arena.expr(src).ty)
                    && let Some(bits) = v.raw_bits()
                    && self.types.size_of(self.arena.expr(src).ty) == self.types.size_of(ty) =>
            {
                if self.types.is_float(ty) {
                    Ok(self.float(ty, bits)?)
                } else if self.types.is_integer(ty) {
                    Ok(self.integer(ty, bits)?)
                } else {
                    Ok(self.convert(v, ty)?)
                }
            }
            _ => Ok(self.convert(v, ty)?),
        }
    }

    fn builtin(&mut self, id: BuiltinId, args: ExprSlice, ty: Ty) -> Eval<V> {
        use BuiltinId::*;
        let args = self.cx.arena.get_expr_slice(args);
        if !id.is_pure() {
            return reject("impure builtin in constant expression");
        }
        if id == ConstantP {
            let &[arg] = args else {
                return reject("expected one argument");
            };
            // A probe must neither perform a write nor leak local state.
            let known = if crate::expr_has_side_effects(self.arena, self.types, arg) {
                false
            } else {
                let saved = self.storage.clone();
                let r = self.expr(arg);
                self.storage = saved;
                match r {
                    Err(e @ Exit::Fault(Error::StepLimit | Error::RecursionLimit)) => {
                        return Err(e);
                    }
                    _ => r.is_ok(),
                }
            };
            return Ok(self.integer(ty, known as u128)?);
        }
        let values = args
            .iter()
            .map(|&e| self.expr(e))
            .collect::<Eval<Vec<_>>>()?;
        let args = values.as_slice();
        match (id, args) {
            (FpTest { op, bits }, [v]) => Ok(V::i32(
                v.raw_bits()
                    .and_then(|raw| op.eval(bits, raw))
                    .ok_or(Error::NotConstant("invalid floating test"))?,
            )),
            (CudaWarpSize, []) => Ok(self.integer(ty, 32)?),
            (Expect, [v, _]) => Ok(v.clone()),
            (Fabs, [V::F64(x)]) => Ok(V::F64(x.abs())),
            (Fabsf, [V::F32(x)]) => Ok(V::F32(x.abs())),
            (Sqrt, [V::F64(x)]) if *x >= 0.0 => Ok(V::F64(x.sqrt())),
            (Sqrtf, [V::F32(x)]) if *x >= 0.0 => Ok(V::F32(x.sqrt())),
            (Fma, [V::F64(a), V::F64(b), V::F64(c)]) => Ok(V::F64(a.mul_add(*b, *c))),
            (Fmaf, [V::F32(a), V::F32(b), V::F32(c)]) => Ok(V::F32(a.mul_add(*b, *c))),
            (Inf, []) => Ok(V::F64(f64::INFINITY)),
            (Inff, []) => Ok(V::F32(f32::INFINITY)),
            (Nan, []) | (Nan, [_]) => Ok(V::F64(f64::NAN)),
            (Nanf, []) | (Nanf, [_]) => Ok(V::F32(f32::NAN)),
            (_, [arg]) => {
                let x = arg
                    .raw_bits()
                    .ok_or(Error::NotConstant("integer builtin operand"))?
                    as u64;
                let w = x as u32;
                let n = match id {
                    Clz if w != 0 => w.leading_zeros(),
                    Clzll if x != 0 => x.leading_zeros(),
                    Ctz if w != 0 => w.trailing_zeros(),
                    Ctzll if x != 0 => x.trailing_zeros(),
                    Clz | Clzll | Ctz | Ctzll => return reject("undefined clz/ctz of zero"),
                    Popcount => w.count_ones(),
                    Popcountll => x.count_ones(),
                    Ffs => {
                        if w == 0 {
                            0
                        } else {
                            w.trailing_zeros() + 1
                        }
                    }
                    Bswap16 => u32::from((w as u16).swap_bytes()),
                    Bswap32 => w.swap_bytes(),
                    Bswap64 => return Ok(self.integer(ty, x.swap_bytes().into())?),
                    _ => return reject("invalid builtin operand"),
                };
                Ok(self.integer(ty, n.into())?)
            }
            _ => reject("invalid builtin arguments"),
        }
    }
    fn call(&mut self, id: DeclId, args: &[V]) -> Eval<V> {
        if self.local_only {
            return reject("call in local constant fold");
        }
        let CirDecl::Function {
            params,
            body: Some(body),
            sig,
            ..
        } = self.cx.arena.decl(id)
        else {
            return reject("constant evaluation requires a function body");
        };
        if params.len() != args.len() {
            return reject("argument count mismatch");
        }
        let ret = self.types.func_sig(*sig).ret_ty;
        self.budget.enter()?;
        let mark = self.storage.len();
        let caller = std::mem::replace(&mut self.frame, mark);
        let result = (|| {
            for (&v, arg) in params.iter().zip(args) {
                let ty = self.arena.var(v).ty;
                let value = if self.is_reference(ty) {
                    if arg.address().is_none() {
                        return reject("expected address for reference argument");
                    }
                    arg.clone()
                } else {
                    self.convert(arg.clone(), ty)?
                };
                self.bind(Some(v), ty, value);
            }
            match self.stmt(*body) {
                Err(Exit::Return(v)) => Ok(self.convert(v, ret)?),
                Ok(()) if self.types.is_void(ret) => Ok(V::Void),
                Ok(()) => reject("control reaches end of non-void constexpr function"),
                Err(Exit::Break | Exit::Continue) => {
                    reject("invalid control transfer out of function")
                }
                Err(e) => Err(e),
            }
        })();
        self.storage.truncate(mark);
        self.frame = caller;
        self.budget.depth -= 1;
        result
    }
    fn stmt(&mut self, id: StmtId) -> Eval<()> {
        self.budget.enter()?;
        let result = self.statement(self.arena.stmt(id).kind);
        self.budget.depth -= 1;
        result
    }
    fn statements(&mut self, body: StmtSlice) -> Eval<()> {
        for &s in self.cx.arena.get_stmt_slice(body) {
            self.stmt(s)?;
        }
        Ok(())
    }
    fn scope(
        &mut self,
        body: StmtSlice,
        cleanups: CleanupSlice,
        result: Option<ExprId>,
    ) -> Eval<V> {
        let mark = self.storage.len();
        let outcome = self.statements(body).and_then(|()| self.optional(result));
        if self.local_only && !cleanups.is_empty() {
            return reject("cleanup in local constant fold");
        }
        if !matches!(outcome, Err(Exit::Fault(_))) {
            for &c in self.cx.arena.get_cleanup_slice(cleanups).iter().rev() {
                let (v, d) = match c {
                    CleanupAction::RaiiDtor { var, dtor } => (var, dtor),
                    CleanupAction::AttrCleanup { var, cleanup_fn } => (var, cleanup_fn),
                    CleanupAction::UnwindLandingPad { .. } => continue,
                };
                if let Some(obj) = self.storage[mark..].iter().rev().find(|s| s.var == Some(v)) {
                    self.call(d, &[V::Local(obj.key, 0)])?;
                }
            }
        }
        self.storage.truncate(mark);
        outcome
    }
    fn statement(&mut self, s: S) -> Eval<()> {
        match s {
            S::Scope { body, cleanups } => {
                self.scope(body, cleanups, None)?;
            }
            S::VarDecl { var, init } => {
                let ty = self.arena.var(var).ty;
                self.check_access(ty)?;
                let v = if let Some(e) = init {
                    self.initializer(ty, e)?
                } else {
                    self.empty_value(ty, false)?
                };
                self.bind(Some(var), ty, v);
            }
            S::Expr(e) => {
                self.expr(e)?;
            }
            S::If {
                cond,
                then_branch,
                else_branch,
            } => {
                if self.expr(cond)?.truth()? {
                    self.stmt(then_branch)?;
                } else if let Some(s) = else_branch {
                    self.stmt(s)?;
                }
            }
            S::While {
                cond,
                body,
                is_do_while,
            } => self.loop_body(Some(cond), body, None, is_do_while)?,
            S::For {
                init,
                cond,
                step,
                body,
            } => {
                let mark = self.storage.len();
                if let Some(i) = init {
                    self.stmt(i)?;
                }
                let r = self.loop_body(cond, body, step, false);
                self.storage.truncate(mark);
                r?;
            }
            S::Switch { cond, cases } => {
                let value = self.expr(cond)?;
                let cases = self.cx.arena.get_switch_cases(cases);
                let ty = self.arena.expr(cond).ty;
                let start = cases
                    .iter()
                    .position(|c| {
                        c.value
                            .is_some_and(|x| self.integer(ty, x as u128).as_ref() == Ok(&value))
                    })
                    .or_else(|| cases.iter().position(|c| c.value.is_none()));
                let mark = self.storage.len();
                if let Some(n) = start {
                    for case in &cases[n..] {
                        match self.statements(case.body) {
                            Err(Exit::Break) => break,
                            r => r?,
                        }
                    }
                }
                self.storage.truncate(mark);
            }
            S::Label { .. } if self.local_only => return reject("label in local constant fold"),
            S::Label { body, .. } => self.stmt(body)?,
            S::Goto { .. } => return reject("goto in constant expression"),
            S::InlineAsm { .. } => return reject("inline asm in constant expression"),
            S::Break => return Err(Exit::Break),
            S::Continue => return Err(Exit::Continue),
            S::Return(v) => return Err(Exit::Return(self.optional(v)?)),
            S::TryCatch { try_body, .. } => self.stmt(try_body)?,
            S::Throw(_) => return reject("throw in constant expression"),
        }
        Ok(())
    }
    fn loop_body(
        &mut self,
        cond: Option<ExprId>,
        body: StmtId,
        step: Option<ExprId>,
        mut skip_test: bool,
    ) -> Eval<()> {
        loop {
            if !skip_test
                && let Some(c) = cond
                && !self.expr(c)?.truth()?
            {
                break;
            }
            skip_test = false;
            let mark = self.storage.len();
            let r = self.stmt(body);
            self.storage.truncate(mark);
            match r {
                Err(Exit::Break) => break,
                Err(Exit::Continue) | Ok(()) => {}
                e => return e,
            }
            if let Some(e) = step {
                self.expr(e)?;
            }
        }
        Ok(())
    }
}
