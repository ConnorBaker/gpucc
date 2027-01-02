//! Pure Bidirectional Type Synthesis & Checking ([`TypeChecker::synth`], [`TypeChecker::check`]).
//!
//! Follows **Dunfield & Krishnaswami (*ICFP 2013*, "Complete and Easy Bidirectional Typechecking
//! for Higher-Rank Polymorphism" & *ACM Computing Surveys 2021*, "Bidirectional Typing")**:
//! - **Synthesis** ($\Gamma \vdash e \Rightarrow A$, [`TypeChecker::synth`]): infers principal
//!   types bottom-up for literals, variable/global references, arithmetic/bitwise/relational
//!   operators (with C11/C23 & C++17/20 integer promotions, usual arithmetic conversions,
//!   vector-scalar broadcast `v + 2.0f -> VectorSplat(2.0f)`, and pointer arithmetic scaling),
//!   member/bitfield accesses, calls, and conditional `cond ? a : b` common-type synthesis.
//! - **Checking** ($\Gamma \vdash e \Leftarrow A$, [`TypeChecker::check`]): checks expressions
//!   against a known expected type top-down (essential for [`CirExprKind::InitList`], null-pointer
//!   constants, implicit derived-to-base upcasts, and arithmetic/boolean conversions), inserting
//!   explicit [`CastKind`] nodes into [`CirArena`].
//! - **Unevaluated Contexts** ([`EvalMode::Unevaluated`]): `sizeof`, `alignof`, `__typeof__`, and
//!   `decltype` run purely side-effect-free — **never** allocating runtime nodes in [`CirArena`]
//!   and **never** marking undefined `extern` declarations as ODR-used!

use rustc_hash::FxHashSet;

use crate::dialect::{
    BinOp, BuiltinId, CastKind, CirArena, CirDecl, CirExpr, CirExprKind, CirStmtKind,
    CleanupAction, DeclId, ExprId, InitDesignator, Span, StmtId, UnaryOp, ValueCat, VarId,
};
use crate::types::{AddrSpace, CirType, CirTypeId, CirTypeTable, RecordId, TypeQuals};

/// Evaluation mode distinguishing potentially-evaluated runtime code from unevaluated type queries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EvalMode {
    #[default]
    PotentiallyEvaluated,
    /// `sizeof`, `alignof`, `__typeof__`, `decltype`: zero arena code emission & zero ODR-use!
    Unevaluated,
}

/// Semantic typing error diagnosed by [`TypeChecker`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TypeError {
    CannotSynthesizeUntypedInitList {
        span: Span,
    },
    InvalidComplexComponent {
        ty: CirTypeId,
        span: Span,
    },
    InvalidConversion {
        from: CirTypeId,
        to: CirTypeId,
        span: Span,
    },
    NotAnLValue {
        expr: ExprId,
        span: Span,
    },
    AssignToConstLValue {
        expr: ExprId,
        span: Span,
    },
    CannotTakeAddressOfBitfield {
        expr: ExprId,
        span: Span,
    },
    InvalidBitfieldQuery {
        expr: ExprId,
        span: Span,
    },
    CannotTakeAddressOfVectorLane {
        expr: ExprId,
        span: Span,
    },
    InvalidBinaryOperands {
        op: BinOp,
        lhs: CirTypeId,
        rhs: CirTypeId,
        span: Span,
    },
    InvalidUnaryOperand {
        op: UnaryOp,
        operand: CirTypeId,
        span: Span,
    },
    PointerArithmeticOnIncompleteType {
        pointee: CirTypeId,
        span: Span,
    },
    PointerArithmeticOnZeroSizeType {
        pointee: CirTypeId,
        span: Span,
    },
    InvalidCudaLaunch {
        span: Span,
    },
    InvalidCudaBuiltin {
        builtin: BuiltinId,
        span: Span,
    },
    NotCallable {
        callee_ty: CirTypeId,
        span: Span,
    },
    ArityMismatch {
        expected: usize,
        actual: usize,
        is_variadic: bool,
        span: Span,
    },
    FieldOutOfBounds {
        record: RecordId,
        field_idx: u32,
        span: Span,
    },
    BitfieldOutOfBounds {
        record: RecordId,
        bitfield_idx: u32,
        span: Span,
    },
    InvalidSubscriptBase {
        base_ty: CirTypeId,
        span: Span,
    },
    IncompatibleConditionalBranches {
        then_ty: CirTypeId,
        else_ty: CirTypeId,
        span: Span,
    },
    TooManyInitializerElements {
        target_ty: CirTypeId,
        max_elems: usize,
        actual: usize,
        span: Span,
    },
    VoidReturnValueInNonVoidFunction {
        expected_ret: CirTypeId,
        span: Span,
    },
    SizeOfIncompleteOrFunctionType {
        ty: CirTypeId,
        span: Span,
    },
    BindNonConstLValueRefToRValue {
        ref_ty: CirTypeId,
        src_ty: CirTypeId,
        span: Span,
    },
}

impl core::fmt::Display for TypeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for TypeError {}

/// Type of an object's address, shared by checking and update lowering.
pub(crate) fn object_pointer_type(
    types: &mut CirTypeTable,
    arena: &CirArena,
    id: ExprId,
) -> CirTypeId {
    let object = arena.expr(id);
    let space = match object.kind {
        CirExprKind::VarRef(var) => arena.var(var).addr_space,
        CirExprKind::GlobalRef(d) => match *arena.decl(d) {
            CirDecl::GlobalVar { addr_space, .. } => addr_space,
            CirDecl::Function { .. } => AddrSpace::Default,
        },
        _ => AddrSpace::Default,
    };
    types.intern_ptr_ext(object.ty, space, TypeQuals::NONE)
}

/// Shared with update lowering: compute the promotions before an lvalue is
/// hidden behind a temporary or a bitfield-width normalization expression.
pub(crate) fn promoted_expr_type(
    types: &CirTypeTable,
    arena: &CirArena,
    expr_id: ExprId,
    ty: CirTypeId,
) -> CirTypeId {
    let mut cur = expr_id;
    if let CirExprKind::Cast {
        kind: CastKind::LValueToRValue,
        src,
        ..
    } = arena.expr(cur).kind
    {
        cur = src;
    }
    if let CirExprKind::BitfieldAccess {
        record,
        bitfield_idx,
        ..
    } = arena.expr(cur).kind
        && let Some(bf) = types
            .record_layout(record)
            .and_then(|l| l.bitfields.get(bitfield_idx as usize))
    {
        if bf.is_bool || bf.bit_width < 32 || (bf.bit_width == 32 && bf.is_signed) {
            return CirTypeTable::I32;
        }
        if bf.bit_width == 32 && !bf.is_signed {
            return CirTypeTable::U32;
        }
    }
    types.integer_promotion(ty)
}

/// Usual scalar arithmetic conversions after integer promotion. Shifts take
/// the promoted left operand type independently of the count type.
pub(crate) fn common_arithmetic_type(
    types: &mut CirTypeTable,
    lp: CirTypeId,
    rp: CirTypeId,
    op: BinOp,
) -> Option<CirTypeId> {
    // §6.3.1.8: find the common *real* type first, then the domain. In
    // particular, an integer does not force float _Complex to double.
    if types.is_complex(lp) || types.is_complex(rp) {
        if !matches!(
            op,
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Eq | BinOp::Ne
        ) {
            return None;
        }
        let l = types.complex_element_ty(lp).unwrap_or(lp);
        let r = types.complex_element_ty(rp).unwrap_or(rp);
        let common = common_arithmetic_type(types, l, r, op)?;
        let CirType::Float { bits, format } = *types.get(common) else {
            return None;
        };
        return types.try_intern_complex(bits, format).ok();
    }
    if matches!(op, BinOp::Shl | BinOp::Shr) {
        return Some(lp);
    }
    if lp == rp {
        return Some(lp);
    }

    match (*types.get(lp), *types.get(rp)) {
        (
            CirType::Float {
                bits: lb,
                format: lf,
            },
            CirType::Float {
                bits: rb,
                format: rf,
            },
        ) => {
            if lb == 16 && rb == 16 && lf != rf {
                Some(CirTypeTable::F32)
            } else if lb >= rb {
                Some(lp)
            } else {
                Some(rp)
            }
        }
        (CirType::Float { .. }, _) => Some(lp),
        (_, CirType::Float { .. }) => Some(rp),
        (
            CirType::Int {
                bits: lb,
                signed: ls,
            },
            CirType::Int {
                bits: rb,
                signed: rs,
            },
        ) => {
            // Rank is width for the supported fixed-width integers. A wider
            // signed operand represents every value of the narrower unsigned
            // operand. For equal widths, the unsigned type wins.
            Some(if (lb, !ls) >= (rb, !rs) { lp } else { rp })
        }
        _ => None,
    }
}

/// Arithmetic conversion on an already loaded value. Shared with compound
/// assignment lowering so the computation and the final store use exactly
/// the same conversions as an ordinary expression. No reinterpretation of
/// complex objects as equally wide scalars (C11 §6.3.1.2, §6.3.1.6–7).
pub(crate) fn convert_arithmetic(
    types: &CirTypeTable,
    arena: &mut CirArena,
    src: ExprId,
    dst: CirTypeId,
    span: Span,
) -> Option<ExprId> {
    let from = types.non_ref_unqualified(arena.expr(src).ty);
    if from == dst {
        return Some(src);
    }
    let dest_elem = types.complex_element_ty(dst);
    if let Some(elem) = types.complex_element_ty(from) {
        // Converting to a non-bool real discards the imaginary part, but
        // the entire operand (including the imaginary initializer) is evaluated.
        if dest_elem.is_none() && !types.is_bool(dst) {
            let real = arena.prvalue(
                CirExprKind::Unary {
                    op: UnaryOp::ComplexReal,
                    operand: src,
                },
                elem,
                span,
            );
            return convert_arithmetic(types, arena, real, dst, span);
        }
        // Two projections require one snapshot even for a volatile lvalue.
        let tmp = arena.fresh_temp_var("complex_cast", from, span);
        let operand = arena.temp_value(tmp, span);
        let mut component = |op| {
            let part = arena.prvalue(CirExprKind::Unary { op, operand }, elem, span);
            convert_arithmetic(types, arena, part, dest_elem.unwrap_or(dst), span)
        };
        let real = component(UnaryOp::ComplexReal)?;
        let imag = component(UnaryOp::ComplexImag)?;
        let body = if dest_elem.is_some() {
            arena.prvalue(CirExprKind::ComplexMake { real, imag }, dst, span)
        } else {
            // Both scalar ToBool conversions compare against zero. Unlike
            // conversion to another real type, a nonzero imaginary part counts.
            let either = arena.prvalue(
                CirExprKind::Binary {
                    op: BinOp::LogicalOr,
                    lhs: real,
                    rhs: imag,
                },
                CirTypeTable::I32,
                span,
            );
            convert_arithmetic(types, arena, either, dst, span)?
        };
        return Some(arena.let_tmp(tmp, src, body, span));
    }
    if let Some(elem) = dest_elem {
        let real = convert_arithmetic(types, arena, src, elem, span)?;
        // Positive zero in every supported floating-point format, including x87.
        let imag = arena.prvalue(CirExprKind::FloatLit(0), elem, span);
        return Some(arena.prvalue(CirExprKind::ComplexMake { real, imag }, dst, span));
    }
    let underlying = |ty| match *types.get(ty) {
        CirType::Enum(eid) => types.unqualified(types.enum_def(eid).underlying_ty),
        _ => ty,
    };
    let kind = match (*types.get(underlying(from)), *types.get(underlying(dst))) {
        (_, CirType::Bool) => CastKind::ToBool,
        (CirType::Bool, CirType::Int { .. }) => CastKind::IntegralExtend,
        (CirType::Int { bits: sb, .. }, CirType::Int { bits: db, .. }) => match sb.cmp(&db) {
            std::cmp::Ordering::Less => CastKind::IntegralExtend,
            std::cmp::Ordering::Greater => CastKind::IntegralTrunc,
            std::cmp::Ordering::Equal => CastKind::BitCast,
        },
        (CirType::Float { bits: sb, .. }, CirType::Float { bits: db, .. }) => match sb.cmp(&db) {
            std::cmp::Ordering::Less => CastKind::FloatExtend,
            std::cmp::Ordering::Greater => CastKind::FloatTrunc,
            std::cmp::Ordering::Equal => CastKind::BitCast,
        },
        (CirType::Bool | CirType::Int { .. }, CirType::Float { .. }) => CastKind::IntToFloat,
        (CirType::Float { .. }, CirType::Int { .. }) => CastKind::FloatToInt,
        _ => return None,
    };
    Some(arena.prvalue(
        CirExprKind::Cast {
            kind,
            src,
            target_ty: dst,
        },
        dst,
        span,
    ))
}

/// Pure bidirectional typechecker over `(&mut CirTypeTable, &mut CirArena)`.
pub struct TypeChecker<'a> {
    pub types: &'a mut CirTypeTable,
    /// True when enforcing C++17/20 rules (e.g. conditional lvalue preservation, strict `void*`, `decltype`).
    pub cxx_mode: bool,
    /// Opt in to GNU `void*` arithmetic with a one-byte stride (off in ISO mode).
    pub gnu_void_pointer_arithmetic: bool,
    mode: EvalMode,
    current_return_ty: Option<CirTypeId>,
    odr_used_decls: FxHashSet<DeclId>,
    odr_used_vars: FxHashSet<VarId>,
}

impl<'a> TypeChecker<'a> {
    pub fn new(types: &'a mut CirTypeTable, cxx_mode: bool) -> Self {
        Self {
            types,
            cxx_mode,
            gnu_void_pointer_arithmetic: false,
            mode: EvalMode::PotentiallyEvaluated,
            current_return_ty: None,
            odr_used_decls: FxHashSet::default(),
            odr_used_vars: FxHashSet::default(),
        }
    }

    #[inline]
    pub fn eval_mode(&self) -> EvalMode {
        self.mode
    }

    #[inline]
    pub fn is_decl_odr_used(&self, decl: DeclId) -> bool {
        self.odr_used_decls.contains(&decl)
    }

    #[inline]
    pub fn is_var_odr_used(&self, var: VarId) -> bool {
        self.odr_used_vars.contains(&var)
    }

    #[inline]
    pub fn odr_used_decls(&self) -> &FxHashSet<DeclId> {
        &self.odr_used_decls
    }

    /// Synthesize `(CirTypeId, ValueCat)` in [`EvalMode::Unevaluated`] without mutating `arena`
    /// or marking any variable/global symbol as ODR-used!
    pub fn synth_unevaluated(
        &mut self,
        arena: &CirArena,
        expr_id: ExprId,
    ) -> Result<(CirTypeId, ValueCat), TypeError> {
        let saved_mode = self.mode;
        self.mode = EvalMode::Unevaluated;
        let res = self.synth_pure_inner(arena, expr_id);
        self.mode = saved_mode;
        res
    }

    /// GNU `__typeof__(expr)` / C23 `typeof(expr)`: unevaluated type query stripping references.
    pub fn typeof_expr(
        &mut self,
        arena: &CirArena,
        expr_id: ExprId,
    ) -> Result<CirTypeId, TypeError> {
        // GNU C++ allows a bitfield here; GNU C and C23 do not.
        self.query_type(arena, expr_id, arena.expr(expr_id).span, self.cxx_mode)
    }

    /// Check the operand, not its subexpressions: e.g. `sizeof(+s.flag)` is valid
    /// even though `sizeof(s.flag)` violates C11 6.5.3.4p1.
    fn query_type(
        &mut self,
        arena: &CirArena,
        expr: ExprId,
        span: Span,
        allow_bitfield: bool,
    ) -> Result<CirTypeId, TypeError> {
        if !allow_bitfield && matches!(arena.expr(expr).kind, CirExprKind::BitfieldAccess { .. }) {
            return Err(TypeError::InvalidBitfieldQuery { expr, span });
        }
        let (ty, _) = self.synth_unevaluated(arena, expr)?;
        Ok(match *self.types.get(ty) {
            CirType::Ref { referent, .. } => referent,
            _ => ty,
        })
    }

    fn size_align_operand(
        &mut self,
        arena: &CirArena,
        query: CirExpr,
        inner: ExprId,
    ) -> Result<CirTypeId, TypeError> {
        let ty = self.query_type(arena, inner, query.span, false)?;
        if matches!(query.kind, CirExprKind::SizeOfExpr(_)) && !self.types.is_complete(ty) {
            return Err(TypeError::SizeOfIncompleteOrFunctionType {
                ty,
                span: query.span,
            });
        }
        Ok(ty)
    }

    /// C++11/17/20 `decltype(expr)` (`[dcl.type.simple]/4`) — unevaluated, zero ODR-use:
    /// - Unparenthesized entity (`!is_parenthesized` on `VarRef`/`GlobalRef`/`MemberAccess`/`BitfieldAccess`):
    ///   yields the exact declared type `T`.
    /// - Parenthesized or general expression:
    ///   - `XValue` -> `T&&`
    ///   - `LValue` -> `T&`
    ///   - `PRValue` -> `T`
    pub fn decltype_expr(
        &mut self,
        arena: &CirArena,
        expr_id: ExprId,
        is_parenthesized: bool,
    ) -> Result<CirTypeId, TypeError> {
        if !is_parenthesized {
            match arena.expr(expr_id).kind {
                CirExprKind::VarRef(v) => return Ok(arena.var(v).ty),
                CirExprKind::GlobalRef(d) => {
                    return Ok(match arena.decl(d) {
                        CirDecl::Function { func_ty, .. } => *func_ty,
                        CirDecl::GlobalVar { ty, .. } => *ty,
                    });
                }
                _ => {}
            }
        }
        let (ty, cat) = self.synth_unevaluated(arena, expr_id)?;
        let base_ty = match *self.types.get(ty) {
            CirType::Ref { referent, .. } => referent,
            _ => ty,
        };
        Ok(match cat {
            ValueCat::XValue => self.types.intern_ref(base_ty, true),
            ValueCat::LValue => self.types.intern_ref(base_ty, false),
            ValueCat::PRValue => base_ty,
        })
    }

    /// C11 §6.3.1.1 / C++20 `[conv.prom]` integer promotion (`bool`, `i8`, `u8`, `i16`, `u16`, and
    /// small enums promote to `I32`).
    pub fn integer_promote_type(&self, ty: CirTypeId) -> CirTypeId {
        self.types.integer_promotion(ty)
    }

    /// Expression-sensitive C11 §6.3.1.1p2 / C++20 `[conv.prom]/3` integer promotion, promoting
    /// narrow bitfields (`bit_width < 32`, even with `uint32_t` or `uint64_t` storage!) to `I32`.
    pub fn integer_promote_expr_type(
        &self,
        arena: &CirArena,
        expr_id: ExprId,
        ty: CirTypeId,
    ) -> CirTypeId {
        promoted_expr_type(self.types, arena, expr_id, ty)
    }

    /// Pure C11 §6.3.1.8 / C++20 `[expr.arith.conv]` + GNU SIMD vector-scalar broadcast type computation.
    pub fn usual_arithmetic_type(
        &mut self,
        lhs_ty: CirTypeId,
        rhs_ty: CirTypeId,
        span: Span,
        op: BinOp,
    ) -> Result<CirTypeId, TypeError> {
        let lu = self.types.non_ref_unqualified(lhs_ty);
        let ru = self.types.non_ref_unqualified(rhs_ty);

        // Vector-vector & vector-scalar broadcast (`v + 2.0f -> VectorSplat(2.0f)`).
        match (*self.types.get(lu), *self.types.get(ru)) {
            (
                CirType::Vector {
                    elem: le,
                    lanes: ll,
                },
                CirType::Vector {
                    elem: re,
                    lanes: rl,
                },
            ) => {
                if le == re && ll == rl {
                    return Ok(lu);
                }
                return Err(TypeError::InvalidBinaryOperands {
                    op,
                    lhs: lhs_ty,
                    rhs: rhs_ty,
                    span,
                });
            }
            (CirType::Vector { elem, .. }, _) if self.types.is_real(ru) => {
                if op.is_bitwise_or_shift() && !self.types.is_integer(elem) {
                    return Err(TypeError::InvalidBinaryOperands {
                        op,
                        lhs: lhs_ty,
                        rhs: rhs_ty,
                        span,
                    });
                }
                return Ok(lu);
            }
            (_, CirType::Vector { elem, .. }) if self.types.is_real(lu) => {
                if op.is_bitwise_or_shift() && !self.types.is_integer(elem) {
                    return Err(TypeError::InvalidBinaryOperands {
                        op,
                        lhs: lhs_ty,
                        rhs: rhs_ty,
                        span,
                    });
                }
                return Ok(ru);
            }
            _ => {}
        }

        if !self.types.is_arithmetic(lu) || !self.types.is_arithmetic(ru) {
            return Err(TypeError::InvalidBinaryOperands {
                op,
                lhs: lhs_ty,
                rhs: rhs_ty,
                span,
            });
        }

        let lp = self.integer_promote_type(lu);
        let rp = self.integer_promote_type(ru);
        if op.is_bitwise_or_shift() && (!self.types.is_integer(lp) || !self.types.is_integer(rp)) {
            return Err(TypeError::InvalidBinaryOperands {
                op,
                lhs: lhs_ty,
                rhs: rhs_ty,
                span,
            });
        }
        if matches!(op, BinOp::Rem) && (!self.types.is_integer(lp) || !self.types.is_integer(rp)) {
            return Err(TypeError::InvalidBinaryOperands {
                op,
                lhs: lhs_ty,
                rhs: rhs_ty,
                span,
            });
        }
        common_arithmetic_type(self.types, lp, rp, op).ok_or(TypeError::InvalidBinaryOperands {
            op,
            lhs: lhs_ty,
            rhs: rhs_ty,
            span,
        })
    }

    /// These constraints also apply in unevaluated contexts. In particular,
    /// `__real__` / `__imag__` may project a const lvalue or a prvalue.
    fn modifiable_lvalue_type(
        &self,
        expr: ExprId,
        ty: CirTypeId,
        cat: ValueCat,
        span: Span,
    ) -> Result<CirTypeId, TypeError> {
        if cat != ValueCat::LValue {
            return Err(TypeError::NotAnLValue { expr, span });
        }
        if self.types.top_quals(ty).is_const() {
            return Err(TypeError::AssignToConstLValue { expr, span });
        }
        Ok(self.types.non_ref_unqualified(ty))
    }

    /// Reserve types used by the address snapshot in compound lowering.
    /// For bitfields the address is that of the enclosing object instead,
    /// reserved when synthesizing the member access itself.
    fn reserve_update_pointer(&mut self, arena: &CirArena, lhs: ExprId) {
        match arena.expr(lhs).kind {
            CirExprKind::BitfieldAccess { .. } => {}
            CirExprKind::VectorSubscript { vec_expr, .. } => {
                let vec_ty = self.types.non_ref_unqualified(arena.expr(vec_expr).ty);
                self.types.intern_ptr(vec_ty);
            }
            _ => {
                object_pointer_type(self.types, arena, lhs);
            }
        }
    }

    /// Validate `lhs op= rhs` without prematurely converting `rhs` to `lhs`.
    /// The desugaring pass performs the usual arithmetic conversions on the
    /// saved load and RHS, then converts the result for the store (§6.5.16.2).
    fn compound_rhs_type(
        &mut self,
        op: BinOp,
        lhs: CirTypeId,
        rhs: CirTypeId,
        span: Span,
    ) -> Result<CirTypeId, TypeError> {
        if matches!(op, BinOp::Add | BinOp::Sub) && self.types.is_pointer(lhs) {
            if !self.types.is_integral_or_unscoped_enum(rhs) {
                return Err(TypeError::InvalidBinaryOperands { op, lhs, rhs, span });
            }
            self.pointer_elem_stride(lhs, span)?;
            return Ok(CirTypeTable::I64);
        }
        self.usual_arithmetic_type(lhs, rhs, span, op)?;
        Ok(rhs)
    }

    fn vector_comparison_mask_type(&mut self, vec_ty: CirTypeId) -> CirTypeId {
        let u = self.types.non_ref_unqualified(vec_ty);
        if let CirType::Vector { elem, lanes } = *self.types.get(u) {
            let elem_bits = (self.types.size_of(elem) * 8) as u16;
            let mask_elem = self.types.intern_int(elem_bits, true);
            self.types.intern_vector(mask_elem, lanes)
        } else {
            CirTypeTable::BOOL
        }
    }

    /// Pointer element stride in bytes (`sizeof(*ptr)`), rejecting pointer arithmetic on
    /// incomplete or zero-size objects. Only the explicit GNU extension permits `void*`.
    pub fn pointer_elem_stride(&self, ptr_ty: CirTypeId, span: Span) -> Result<u64, TypeError> {
        let u = self.types.non_ref_unqualified(ptr_ty);
        let CirType::Ptr { pointee, .. } = *self.types.get(u) else {
            return Err(TypeError::InvalidSubscriptBase {
                base_ty: ptr_ty,
                span,
            });
        };
        if self.gnu_void_pointer_arithmetic && self.types.is_void(pointee) {
            return Ok(1);
        }
        if !self.types.is_complete(pointee) {
            return Err(TypeError::PointerArithmeticOnIncompleteType { pointee, span });
        }
        let stride = self.types.size_of(pointee);
        if stride == 0 {
            return Err(TypeError::PointerArithmeticOnZeroSizeType { pointee, span });
        }
        Ok(stride)
    }

    fn pointer_difference_stride(
        &self,
        lhs: CirTypeId,
        rhs: CirTypeId,
        span: Span,
    ) -> Result<u64, TypeError> {
        if let (
            CirType::Ptr {
                pointee: l,
                addr_space: ls,
                ..
            },
            CirType::Ptr {
                pointee: r,
                addr_space: rs,
                ..
            },
        ) = (*self.types.get(lhs), *self.types.get(rhs))
            && ls == rs
            && (self.types.unqualified(l) == self.types.unqualified(r)
                || !self.cxx_mode && self.types.compatible_c_arrays(l, r))
        {
            return self.pointer_elem_stride(lhs, span);
        }
        Err(TypeError::InvalidBinaryOperands {
            op: BinOp::Sub,
            lhs,
            rhs,
            span,
        })
    }

    fn is_pointer_like(&self, ty: CirTypeId) -> bool {
        matches!(
            *self.types.get(ty),
            CirType::Ptr { .. }
                | CirType::NullPtr
                | CirType::MemberDataPtr { .. }
                | CirType::MemberFuncPtr { .. }
        )
    }

    fn check_pointer_comparison(
        &self,
        op: BinOp,
        lhs: CirTypeId,
        rhs: CirTypeId,
        span: Span,
    ) -> Result<(), TypeError> {
        if !matches!(op, BinOp::Eq | BinOp::Ne)
            && !(self.types.is_pointer(lhs) && self.types.is_pointer(rhs))
        {
            return Err(TypeError::InvalidBinaryOperands { op, lhs, rhs, span });
        }
        Ok(())
    }

    fn decay_type(&mut self, ty: CirTypeId) -> CirTypeId {
        let u = self.types.non_ref_unqualified(ty);
        match *self.types.get(u) {
            CirType::Array { elem, .. } => self.types.intern_ptr(elem),
            CirType::Func(_) => self.types.intern_ptr(u),
            _ => u,
        }
    }

    fn is_null_pointer_constant(&self, arena: &CirArena, expr_id: ExprId, ty: CirTypeId) -> bool {
        self.types.non_ref_unqualified(ty) == CirTypeTable::NULLPTR
            || (matches!(arena.expr(expr_id).kind, CirExprKind::IntLit(0))
                && self.types.is_integer(ty))
    }

    fn emit_cast(&self, arena: &mut CirArena, kind: CastKind, src: ExprId, target_ty: CirTypeId, span: Span) -> ExprId {
        arena.push_expr(CirExpr {
            kind: CirExprKind::Cast {
                kind,
                src,
                target_ty,
            },
            ty: target_ty,
            value_cat: ValueCat::PRValue,
            span,
        })
    }

    fn ensure_rvalue_mut(&mut self, arena: &mut CirArena, expr_id: ExprId) -> ExprId {
        let e = arena.expr(expr_id);
        let stripped_ty = match *self.types.get(e.ty) {
            CirType::Ref { referent, .. } => referent,
            _ => e.ty,
        };
        let u = self.types.unqualified(stripped_ty);
        match *self.types.get(u) {
            CirType::Array { elem, .. } => {
                let ptr_ty = self.types.intern_ptr(elem);
                return self.emit_cast(arena, CastKind::ArrayToPtrDecay, expr_id, ptr_ty, e.span);
            }
            CirType::Func(_) => {
                let ptr_ty = self.types.intern_ptr(u);
                return self.emit_cast(arena, CastKind::FuncToPtrDecay, expr_id, ptr_ty, e.span);
            }
            _ => {}
        }
        if e.value_cat.is_glvalue() {
            self.emit_cast(arena, CastKind::LValueToRValue, expr_id, u, e.span)
        } else {
            expr_id
        }
    }

    /// Insert explicit [`CastKind`] nodes coercing `expr_id` (of synthesized type `actual_ty`)
    /// to `expected_ty`.
    fn coerce(
        &mut self,
        arena: &mut CirArena,
        expr_id: ExprId,
        actual_ty: CirTypeId,
        expected_ty: CirTypeId,
    ) -> Result<ExprId, TypeError> {
        let e = arena.expr(expr_id);
        let span = e.span;

        // 1. Reference binding (`T&` or `T&&`).
        if let CirType::Ref {
            referent,
            is_rvalue: expect_rv,
        } = *self.types.get(self.types.unqualified(expected_ty))
        {
            let target_quals = self.types.top_quals(referent);
            let src_nonref = match *self.types.get(actual_ty) {
                CirType::Ref { referent: r, .. } => r,
                _ => actual_ty,
            };
            let src_quals = self.types.top_quals(src_nonref);

            if !expect_rv && !e.value_cat.is_glvalue() && !target_quals.is_const() {
                return Err(TypeError::BindNonConstLValueRefToRValue {
                    ref_ty: expected_ty,
                    src_ty: actual_ty,
                    span,
                });
            }
            if !target_quals.contains(src_quals) {
                return Err(TypeError::InvalidConversion {
                    from: actual_ty,
                    to: expected_ty,
                    span,
                });
            }

            let dst_base = self.types.unqualified(referent);
            let src_base = self.types.unqualified(src_nonref);
            if dst_base == src_base {
                return Ok(expr_id);
            }
            if let (Some(derived_rid), Some(base_rid)) = (
                self.types.as_record_id(src_base),
                self.types.as_record_id(dst_base),
            ) && self
                .types
                .derived_to_base_offset(derived_rid, base_rid)
                .is_some()
            {
                return Ok(arena.push_expr(CirExpr {
                    kind: CirExprKind::Cast {
                        kind: CastKind::DerivedToBase,
                        src: expr_id,
                        target_ty: expected_ty,
                    },
                    ty: expected_ty,
                    value_cat: if expect_rv {
                        ValueCat::XValue
                    } else {
                        ValueCat::LValue
                    },
                    span,
                }));
            }
            return Err(TypeError::InvalidConversion {
                from: actual_ty,
                to: expected_ty,
                span,
            });
        }

        // 2. Null-pointer constant to pointer / member-pointer / `nullptr_t` conversion.
        let dst_u = self.types.non_ref_unqualified(expected_ty);
        if self.is_null_pointer_constant(arena, expr_id, actual_ty) && self.is_pointer_like(dst_u) {
            let rval = self.ensure_rvalue_mut(arena, expr_id);
            let src_u = self.types.non_ref_unqualified(arena.expr(rval).ty);
            if src_u == dst_u {
                return Ok(rval);
            }
            let kind = match *self.types.get(dst_u) {
                CirType::MemberDataPtr { .. } | CirType::MemberFuncPtr { .. } => {
                    CastKind::NullToMemberPointer
                }
                CirType::Ptr { .. } if self.types.is_integer(src_u) => CastKind::IntToPtr,
                _ => CastKind::NullToPointer,
            };
            return Ok(self.emit_cast(arena, kind, rval, dst_u, span));
        }

        // 3. Decay / lvalue-to-rvalue conversion.
        let rval_id = self.ensure_rvalue_mut(arena, expr_id);
        let src_u = self.types.non_ref_unqualified(arena.expr(rval_id).ty);
        if src_u == dst_u {
            return Ok(rval_id);
        }

        // 4. Boolean conversion (`ToBool`).
        if self.types.is_bool(dst_u) && self.types.is_scalar(src_u) && !self.types.is_complex(src_u)
        {
            return Ok(self.emit_cast(arena, CastKind::ToBool, rval_id, dst_u, span));
        }

        // 5. Vector-scalar broadcast (`scalar -> Vector { elem, lanes }`).
        if let CirType::Vector { elem, .. } = *self.types.get(dst_u)
            && self.types.is_real(src_u)
        {
            let elem_casted = self.coerce(arena, rval_id, src_u, elem)?;
            return Ok(self.emit_cast(arena, CastKind::VectorSplat, elem_casted, dst_u, span));
        }

        // 6. Real and complex arithmetic conversions.
        if self.types.is_arithmetic(src_u)
            && self.types.is_arithmetic(dst_u)
            && !matches!(self.types.get(dst_u), CirType::Enum(_))
        {
            return convert_arithmetic(self.types, arena, rval_id, dst_u, span).ok_or(
                TypeError::InvalidConversion {
                    from: actual_ty,
                    to: expected_ty,
                    span,
                },
            );
        }

        // 7. Pointer conversions (`Derived* -> Base*`, `T* -> cv void*`, `void* -> T*` in C,
        //    qualification conversions `T* -> const T*`, and CUDA address-space casts).
        if let (
            CirType::Ptr {
                pointee: sp,
                addr_space: sas,
                ..
            },
            CirType::Ptr {
                pointee: dp,
                addr_space: das,
                ..
            },
        ) = (*self.types.get(src_u), *self.types.get(dst_u))
        {
            let sp_quals = self.types.top_quals(sp);
            let dp_quals = self.types.top_quals(dp);
            let sp_base = self.types.unqualified(sp);
            let dp_base = self.types.unqualified(dp);

            if !dp_quals.contains(sp_quals) {
                return Err(TypeError::InvalidConversion {
                    from: actual_ty,
                    to: expected_ty,
                    span,
                });
            }

            if sp_base == dp_base
                || !self.cxx_mode && self.types.compatible_c_arrays(sp_base, dp_base)
            {
                let kind = if sas != das {
                    CastKind::AddrSpaceCast
                } else {
                    CastKind::BitCast
                };
                return Ok(self.emit_cast(arena, kind, rval_id, dst_u, span));
            }
            if self.types.is_void(dp_base) || (!self.cxx_mode && self.types.is_void(sp_base)) {
                let kind = if sas != das {
                    CastKind::AddrSpaceCast
                } else {
                    CastKind::BitCast
                };
                return Ok(self.emit_cast(arena, kind, rval_id, dst_u, span));
            }
            if let (Some(derived_rid), Some(base_rid)) = (
                self.types.as_record_id(sp_base),
                self.types.as_record_id(dp_base),
            ) && self
                .types
                .derived_to_base_offset(derived_rid, base_rid)
                .is_some()
            {
                return Ok(self.emit_cast(arena, CastKind::DerivedToBase, rval_id, dst_u, span));
            }
        }

        Err(TypeError::InvalidConversion {
            from: actual_ty,
            to: expected_ty,
            span,
        })
    }

    /// Only *arguments* have the GNU member-to-union conversion. Ordinary
    /// assignments, return statements, etc. still require the union itself.
    pub(crate) fn check_argument(
        &mut self,
        arena: &mut CirArena,
        arg: ExprId,
        param: CirTypeId,
    ) -> Result<ExprId, TypeError> {
        if self.types.transparent_union_layout(param).is_none()
            || matches!(arena.expr(arg).kind, CirExprKind::InitList { .. })
        {
            return self.check(arena, arg, param);
        }
        self.synth(arena, arg)?;
        self.convert_transparent_argument(arena, arg, param)
    }

    /// Shared by checking and lowering typed but not yet converted call operands.
    /// Do not re-synthesize a typed operand: that could change its subtree in place.
    pub(crate) fn convert_transparent_argument(
        &mut self,
        arena: &mut CirArena,
        arg: ExprId,
        param: CirTypeId,
    ) -> Result<ExprId, TypeError> {
        let rv = self.ensure_rvalue_mut(arena, arg);
        let ty = self.types.non_ref_unqualified(arena.expr(rv).ty);
        let union = self.types.unqualified(param);
        if ty == union {
            return Ok(rv);
        }
        let span = arena.expr(arg).span;
        let layout = self.types.transparent_union_layout(union).unwrap();
        let member_count = layout.member_order.len();
        // A null argument denotes the first pointer, even if an integer or
        // void* elsewhere in the union would otherwise be an exact match.
        let void_zero = matches!(arena.expr(rv).kind,
            CirExprKind::Cast { src, .. }
                if matches!(*self.types.get(ty), CirType::Ptr { pointee, .. }
                    if self.types.is_void(pointee))
                && matches!(arena.expr(src).kind, CirExprKind::IntLit(0) | CirExprKind::NullPtrLit));
        let null_member = if self.is_null_pointer_constant(arena, rv, ty) || void_zero {
            (0..member_count).find(|&i| self.types.is_pointer(layout.member_type(i).unwrap()))
        } else {
            None
        };
        // Otherwise prefer an exact match to an earlier lossy conversion
        // (e.g. float -> int), then try ordinary conversions in source order.
        for exact in [true, false] {
            for i in 0..member_count {
                let member = self
                    .types
                    .transparent_union_layout(union)
                    .unwrap()
                    .member_type(i)
                    .unwrap();
                let preferred = null_member
                    .map_or_else(|| self.types.unqualified(member) == ty, |idx| i == idx);
                if preferred != exact {
                    continue;
                }
                let converted = if void_zero && null_member == Some(i) && self.cxx_mode {
                    let dst = self.types.unqualified(member);
                    Ok(self.emit_cast(arena, CastKind::NullToPointer, rv, dst, span))
                } else {
                    self.coerce(arena, rv, ty, member)
                };
                if let Ok(src) = converted {
                    let kind = CastKind::TransparentUnionWrap {
                        member_index: i as u32,
                    };
                    return Ok(self.emit_cast(arena, kind, src, union, span));
                }
            }
        }
        Err(TypeError::InvalidConversion {
            from: ty,
            to: param,
            span,
        })
    }

    /// Infer a constructor's component precision, or honor an explicitly
    /// annotated complex type. Components must be real arithmetic expressions.
    fn complex_make_type(
        &mut self,
        annotated: CirTypeId,
        real: CirTypeId,
        imag: CirTypeId,
        span: Span,
    ) -> Result<(CirTypeId, CirTypeId), TypeError> {
        for from in [real, imag] {
            if !self.types.is_real(from) {
                return Err(TypeError::InvalidComplexComponent { ty: from, span });
            }
        }
        if annotated.is_known() {
            let ty = self.types.unqualified(annotated);
            let elem = self
                .types
                .complex_element_ty(ty)
                .ok_or(TypeError::InvalidConversion {
                    from: real,
                    to: ty,
                    span,
                })?;
            return Ok((ty, elem));
        }
        let common = self.usual_arithmetic_type(real, imag, span, BinOp::Add)?;
        let elem = if self.types.is_float(common) {
            common
        } else {
            CirTypeTable::F64
        };
        let CirType::Float { bits, format } = *self.types.get(elem) else {
            unreachable!()
        };
        let ty = self
            .types
            .try_intern_complex(bits, format)
            .map_err(|_| TypeError::InvalidComplexComponent { ty: elem, span })?;
        Ok((ty, elem))
    }

    fn complex_unary_type(
        &mut self,
        op: UnaryOp,
        operand: CirTypeId,
        cat: ValueCat,
        span: Span,
    ) -> Result<(CirTypeId, ValueCat), TypeError> {
        let elem = self
            .types
            .complex_element_ty(operand)
            .ok_or(TypeError::InvalidUnaryOperand { op, operand, span })?;
        if matches!(op, UnaryOp::ComplexReal | UnaryOp::ComplexImag) {
            let ty = if cat.is_glvalue() {
                self.types
                    .intern_qualified(elem, self.types.top_quals(operand))
            } else {
                elem
            };
            Ok((ty, cat))
        } else {
            Ok((self.types.non_ref_unqualified(operand), ValueCat::PRValue))
        }
    }

    /// Top-down bidirectional **checking** judgment ($\Gamma \vdash e \Leftarrow A$):
    /// checks `expr_id` against `expected_ty` and returns the (possibly `Cast`-wrapped) [`ExprId`].
    pub fn check(
        &mut self,
        arena: &mut CirArena,
        expr_id: ExprId,
        expected_ty: CirTypeId,
    ) -> Result<ExprId, TypeError> {
        let e = arena.expr(expr_id);
        let dst_u = self.types.non_ref_unqualified(expected_ty);

        // Bidirectional checking shines on untyped brace initializer lists `{ ... }`!
        if let CirExprKind::InitList { elems } = e.kind {
            let items = arena.get_init_elems(elems).to_vec();
            match *self.types.get(dst_u) {
                CirType::Array { elem, len } => {
                    if let Some(max_len) = len
                        && items.len() > max_len as usize
                    {
                        return Err(TypeError::TooManyInitializerElements {
                            target_ty: expected_ty,
                            max_elems: max_len as usize,
                            actual: items.len(),
                            span: e.span,
                        });
                    }
                    let mut checked_items = Vec::with_capacity(items.len());
                    let mut changed = false;
                    for mut item in items {
                        let checked_val = self.check(arena, item.value, elem)?;
                        changed |= checked_val != item.value;
                        item.value = checked_val;
                        checked_items.push(item);
                    }
                    let resolved_ty = if len.is_none() {
                        self.types.intern_array(elem, Some(checked_items.len() as u64))
                    } else {
                        dst_u
                    };
                    let new_slice = if changed {
                        arena.push_init_elems(&checked_items)
                    } else {
                        elems
                    };
                    let slot = arena.expr_mut(expr_id);
                    slot.kind = CirExprKind::InitList { elems: new_slice };
                    slot.ty = resolved_ty;
                    slot.value_cat = ValueCat::PRValue;
                    return Ok(expr_id);
                }
                CirType::Vector { elem, lanes } => {
                    if items.len() > usize::from(lanes) {
                        return Err(TypeError::TooManyInitializerElements {
                            target_ty: expected_ty,
                            max_elems: usize::from(lanes),
                            actual: items.len(),
                            span: e.span,
                        });
                    }
                    let mut checked_items = Vec::with_capacity(items.len());
                    let mut changed = false;
                    for mut item in items {
                        let checked_val = self.check(arena, item.value, elem)?;
                        changed |= checked_val != item.value;
                        item.value = checked_val;
                        checked_items.push(item);
                    }
                    let new_slice = if changed {
                        arena.push_init_elems(&checked_items)
                    } else {
                        elems
                    };
                    let slot = arena.expr_mut(expr_id);
                    slot.kind = CirExprKind::InitList { elems: new_slice };
                    slot.ty = dst_u;
                    slot.value_cat = ValueCat::PRValue;
                    return Ok(expr_id);
                }
                CirType::Record(rid) => {
                    let (field_tys, bf_tys): (Vec<CirTypeId>, Vec<CirTypeId>) = {
                        let lay = self
                            .types
                            .record_layout(rid)
                            .ok_or(TypeError::SizeOfIncompleteOrFunctionType {
                                ty: dst_u,
                                span: e.span,
                            })?;
                        (
                            lay.fields.iter().map(|f| f.ty).collect(),
                            lay.bitfields.iter().map(|b| b.storage_ty).collect(),
                        )
                    };
                    let mut pos_cursor = 0usize;
                    let mut checked_items = Vec::with_capacity(items.len());
                    let mut changed = false;
                    for mut item in items {
                        let member_ty = match item.designator {
                            InitDesignator::Field(fi) => {
                                pos_cursor = fi as usize + 1;
                                *field_tys.get(fi as usize).ok_or(TypeError::FieldOutOfBounds {
                                    record: rid,
                                    field_idx: fi,
                                    span: e.span,
                                })?
                            }
                            InitDesignator::Bitfield(bi) => {
                                *bf_tys.get(bi as usize).ok_or(TypeError::BitfieldOutOfBounds {
                                    record: rid,
                                    bitfield_idx: bi,
                                    span: e.span,
                                })?
                            }
                            InitDesignator::Positional | InitDesignator::ArrayIndex(_) => {
                                if pos_cursor >= field_tys.len() {
                                    return Err(TypeError::TooManyInitializerElements {
                                        target_ty: expected_ty,
                                        max_elems: field_tys.len(),
                                        actual: pos_cursor + 1,
                                        span: e.span,
                                    });
                                }
                                let t = field_tys[pos_cursor];
                                pos_cursor += 1;
                                t
                            }
                        };
                        let checked_val = self.check(arena, item.value, member_ty)?;
                        changed |= checked_val != item.value;
                        item.value = checked_val;
                        checked_items.push(item);
                    }
                    let new_slice = if changed {
                        arena.push_init_elems(&checked_items)
                    } else {
                        elems
                    };
                    let slot = arena.expr_mut(expr_id);
                    slot.kind = CirExprKind::InitList { elems: new_slice };
                    slot.ty = dst_u;
                    slot.value_cat = ValueCat::PRValue;
                    return Ok(expr_id);
                }
                _ if items.len() <= 1 => {
                    if let Some(only) = items.first() {
                        return self.check(arena, only.value, expected_ty);
                    }
                }
                _ => {}
            }
        }

        // Subsumption rule: synthesize principal type, then coerce to `expected_ty`.
        let actual_ty = self.synth(arena, expr_id)?;
        self.coerce(arena, expr_id, actual_ty, expected_ty)
    }

    /// Bottom-up bidirectional **synthesis** judgment ($\Gamma \vdash e \Rightarrow A$):
    /// infers `expr_id`'s canonical [`CirTypeId`], populates `CirExpr::ty` and `CirExpr::value_cat`,
    /// and inserts required operand promotion / conversion [`CastKind`] nodes into `arena`.
    pub fn synth(
        &mut self,
        arena: &mut CirArena,
        expr_id: ExprId,
    ) -> Result<CirTypeId, TypeError> {
        let e = arena.expr(expr_id);
        let span = e.span;

        let (res_ty, res_cat) = match e.kind {
            CirExprKind::IntLit(_) => {
                let ty = if e.ty.is_known() {
                    e.ty
                } else {
                    CirTypeTable::I32
                };
                (ty, ValueCat::PRValue)
            }
            CirExprKind::FloatLit(_) => {
                let ty = if e.ty.is_known() {
                    e.ty
                } else {
                    CirTypeTable::F64
                };
                (ty, ValueCat::PRValue)
            }
            CirExprKind::ComplexMake { real, imag } => {
                let rt = self.synth(arena, real)?;
                let it = self.synth(arena, imag)?;
                let (ty, elem) = self.complex_make_type(e.ty, rt, it, span)?;
                let real = self.coerce(arena, real, rt, elem)?;
                let imag = self.coerce(arena, imag, it, elem)?;
                arena.expr_mut(expr_id).kind = CirExprKind::ComplexMake { real, imag };
                (ty, ValueCat::PRValue)
            }
            CirExprKind::BoolLit(_) => (CirTypeTable::BOOL, ValueCat::PRValue),
            CirExprKind::NullPtrLit => (CirTypeTable::NULLPTR, ValueCat::PRValue),
            CirExprKind::StringLit(bid) => {
                let len = arena.get_bytes(bid).len() as u64;
                let char_ty = if self.cxx_mode {
                    self.types
                        .intern_qualified(self.types.plain_char_ty(), TypeQuals::CONST)
                } else {
                    self.types.plain_char_ty()
                };
                let arr_ty = self.types.intern_array(char_ty, Some(len));
                (arr_ty, ValueCat::LValue)
            }
            CirExprKind::VarRef(v) => {
                if self.mode == EvalMode::PotentiallyEvaluated {
                    self.odr_used_vars.insert(v);
                }
                let vty = arena.var(v).ty;
                let unwrapped = match *self.types.get(vty) {
                    CirType::Ref { referent, .. } => referent,
                    _ => vty,
                };
                (unwrapped, ValueCat::LValue)
            }
            CirExprKind::GlobalRef(d) => {
                if self.mode == EvalMode::PotentiallyEvaluated {
                    self.odr_used_decls.insert(d);
                }
                let dty = match arena.decl(d) {
                    CirDecl::Function { func_ty, .. } => *func_ty,
                    CirDecl::GlobalVar { ty, .. } => *ty,
                };
                (dty, ValueCat::LValue)
            }
            CirExprKind::Cast {
                kind,
                src,
                target_ty,
            } => {
                let src_ty = self.synth(arena, src)?;
                // An explicit C cast involving a complex type uses the same
                // numeric conversions as assignment, not a storage bitcast.
                if !matches!(
                    kind,
                    CastKind::LValueToRValue | CastKind::TransparentUnionWrap { .. }
                ) && (self.types.is_complex(src_ty) || self.types.is_complex(target_ty))
                    && !self.types.is_void(target_ty)
                    && !matches!(self.types.get(target_ty), CirType::Ref { .. })
                {
                    let converted = self.coerce(arena, src, src_ty, target_ty)?;
                    *arena.expr_mut(expr_id) = CirExpr {
                        span,
                        ..arena.expr(converted)
                    };
                    return Ok(arena.expr(expr_id).ty);
                }
                let cat = match *self.types.get(target_ty) {
                    CirType::Ref {
                        referent,
                        is_rvalue: false,
                    } => {
                        arena.expr_mut(expr_id).ty = referent;
                        arena.expr_mut(expr_id).value_cat = ValueCat::LValue;
                        return Ok(referent);
                    }
                    CirType::Ref {
                        referent,
                        is_rvalue: true,
                    } => {
                        arena.expr_mut(expr_id).ty = referent;
                        arena.expr_mut(expr_id).value_cat = ValueCat::XValue;
                        return Ok(referent);
                    }
                    _ => ValueCat::PRValue,
                };
                (target_ty, cat)
            }
            CirExprKind::SizeOfType(ty) => {
                if !self.types.is_complete(ty) {
                    return Err(TypeError::SizeOfIncompleteOrFunctionType { ty, span });
                }
                (CirTypeTable::U64, ValueCat::PRValue)
            }
            CirExprKind::AlignOfType(_) => (CirTypeTable::U64, ValueCat::PRValue),
            CirExprKind::SizeOfExpr(inner) | CirExprKind::AlignOfExpr(inner) => {
                let inner_ty = self.size_align_operand(arena, e, inner)?;
                // Record inferred type on `inner` without emitting casts or marking ODR-use!
                if !arena.expr(inner).ty.is_known() {
                    arena.expr_mut(inner).ty = inner_ty;
                }
                (CirTypeTable::U64, ValueCat::PRValue)
            }
            CirExprKind::OffsetOf { record, field_idx } => {
                if self.types.field_offset(record, field_idx).is_none() {
                    return Err(TypeError::FieldOutOfBounds {
                        record,
                        field_idx,
                        span,
                    });
                }
                (CirTypeTable::U64, ValueCat::PRValue)
            }
            CirExprKind::Unary { op, operand } => {
                let op_ty = self.synth(arena, operand)?;
                match op {
                    UnaryOp::AddrOf => {
                        let op_expr = arena.expr(operand);
                        if matches!(op_expr.kind, CirExprKind::BitfieldAccess { .. }) {
                            return Err(TypeError::CannotTakeAddressOfBitfield {
                                expr: operand,
                                span,
                            });
                        }
                        if matches!(op_expr.kind, CirExprKind::VectorSubscript { .. }) {
                            return Err(TypeError::CannotTakeAddressOfVectorLane {
                                expr: operand,
                                span,
                            });
                        }
                        if !op_expr.value_cat.is_glvalue() {
                            return Err(TypeError::NotAnLValue {
                                expr: operand,
                                span,
                            });
                        }
                        let ptr_ty = object_pointer_type(self.types, arena, operand);
                        (ptr_ty, ValueCat::PRValue)
                    }
                    UnaryOp::Deref => {
                        let rv = self.ensure_rvalue_mut(arena, operand);
                        let rv_ty = self.types.non_ref_unqualified(arena.expr(rv).ty);
                        let CirType::Ptr { pointee, .. } = *self.types.get(rv_ty) else {
                            return Err(TypeError::InvalidUnaryOperand {
                                op,
                                operand: op_ty,
                                span,
                            });
                        };
                        if rv != operand {
                            arena.expr_mut(expr_id).kind = CirExprKind::Unary { op, operand: rv };
                        }
                        (pointee, ValueCat::LValue)
                    }
                    UnaryOp::ComplexReal | UnaryOp::ComplexImag => {
                        self.complex_unary_type(op, op_ty, arena.expr(operand).value_cat, span)?
                    }
                    UnaryOp::ComplexConj | UnaryOp::BitNot if self.types.is_complex(op_ty) => {
                        let rv = self.ensure_rvalue_mut(arena, operand);
                        arena.expr_mut(expr_id).kind = CirExprKind::Unary {
                            op: UnaryOp::ComplexConj,
                            operand: rv,
                        };
                        (self.types.non_ref_unqualified(op_ty), ValueCat::PRValue)
                    }
                    UnaryOp::ComplexConj => {
                        return Err(TypeError::InvalidUnaryOperand {
                            op,
                            operand: op_ty,
                            span,
                        });
                    }
                    UnaryOp::Plus | UnaryOp::Neg => {
                        let rv = self.ensure_rvalue_mut(arena, operand);
                        let rv_ty = self.types.non_ref_unqualified(arena.expr(rv).ty);
                        if self.types.is_vector(rv_ty) {
                            if rv != operand {
                                arena.expr_mut(expr_id).kind =
                                    CirExprKind::Unary { op, operand: rv };
                            }
                            (rv_ty, ValueCat::PRValue)
                        } else if self.types.is_arithmetic(rv_ty) {
                            let prom = self.integer_promote_expr_type(arena, rv, rv_ty);
                            let casted = self.coerce(arena, rv, rv_ty, prom)?;
                            if casted != operand {
                                arena.expr_mut(expr_id).kind = CirExprKind::Unary {
                                    op,
                                    operand: casted,
                                };
                            }
                            (prom, ValueCat::PRValue)
                        } else {
                            return Err(TypeError::InvalidUnaryOperand {
                                op,
                                operand: op_ty,
                                span,
                            });
                        }
                    }
                    UnaryOp::BitNot => {
                        let rv = self.ensure_rvalue_mut(arena, operand);
                        let rv_ty = self.types.non_ref_unqualified(arena.expr(rv).ty);
                        let is_int_vec = matches!(
                            *self.types.get(rv_ty),
                            CirType::Vector { elem, .. } if self.types.is_integer(elem)
                        );
                        if is_int_vec {
                            if rv != operand {
                                arena.expr_mut(expr_id).kind =
                                    CirExprKind::Unary { op, operand: rv };
                            }
                            (rv_ty, ValueCat::PRValue)
                        } else if self.types.is_integral_or_unscoped_enum(rv_ty) {
                            let prom = self.integer_promote_expr_type(arena, rv, rv_ty);
                            let casted = self.coerce(arena, rv, rv_ty, prom)?;
                            if casted != operand {
                                arena.expr_mut(expr_id).kind = CirExprKind::Unary {
                                    op,
                                    operand: casted,
                                };
                            }
                            (prom, ValueCat::PRValue)
                        } else {
                            return Err(TypeError::InvalidUnaryOperand {
                                op,
                                operand: op_ty,
                                span,
                            });
                        }
                    }
                    UnaryOp::LogicalNot => {
                        let bool_op = self.check(arena, operand, CirTypeTable::BOOL)?;
                        if bool_op != operand {
                            arena.expr_mut(expr_id).kind = CirExprKind::Unary {
                                op,
                                operand: bool_op,
                            };
                        }
                        let out_ty = if self.cxx_mode {
                            CirTypeTable::BOOL
                        } else {
                            CirTypeTable::I32
                        };
                        (out_ty, ValueCat::PRValue)
                    }
                    UnaryOp::PreInc | UnaryOp::PreDec | UnaryOp::PostInc | UnaryOp::PostDec => {
                        let u = self.modifiable_lvalue_type(
                            operand,
                            op_ty,
                            arena.expr(operand).value_cat,
                            span,
                        )?;
                        if self.types.is_pointer(u) {
                            let _ = self.pointer_elem_stride(u, span)?;
                        } else if (self.cxx_mode && self.types.is_bool(u))
                            || (!self.types.is_real(u) && !self.types.is_vector(u))
                        {
                            return Err(TypeError::InvalidUnaryOperand {
                                op,
                                operand: op_ty,
                                span,
                            });
                        }
                        self.reserve_update_pointer(arena, operand);
                        let cat =
                            if self.cxx_mode && matches!(op, UnaryOp::PreInc | UnaryOp::PreDec) {
                                ValueCat::LValue
                            } else {
                                ValueCat::PRValue
                            };
                        (if cat == ValueCat::LValue { op_ty } else { u }, cat)
                    }
                }
            }
            CirExprKind::PtrDiff { lhs, rhs, .. } => {
                let lt = self.synth(arena, lhs)?;
                let rt = self.synth(arena, rhs)?;
                let stride = self.pointer_difference_stride(lt, rt, span)?;
                arena.expr_mut(expr_id).kind = CirExprKind::PtrDiff { lhs, rhs, stride };
                (CirTypeTable::I64, ValueCat::PRValue)
            }
            CirExprKind::Binary { op, lhs, rhs } => {
                let _raw_lt = self.synth(arena, lhs)?;
                let raw_rt = self.synth(arena, rhs)?;

                if op == BinOp::Comma {
                    let rt_cat = if self.cxx_mode {
                        arena.expr(rhs).value_cat
                    } else {
                        ValueCat::PRValue
                    };
                    let out_ty = if rt_cat == ValueCat::PRValue {
                        self.decay_type(raw_rt)
                    } else {
                        raw_rt
                    };
                    let new_rhs = if rt_cat == ValueCat::PRValue {
                        self.ensure_rvalue_mut(arena, rhs)
                    } else {
                        rhs
                    };
                    if new_rhs != rhs {
                        arena.expr_mut(expr_id).kind = CirExprKind::Binary {
                            op,
                            lhs,
                            rhs: new_rhs,
                        };
                    }
                    (out_ty, rt_cat)
                } else if matches!(op, BinOp::LogicalAnd | BinOp::LogicalOr) {
                    let l_bool = self.check(arena, lhs, CirTypeTable::BOOL)?;
                    let r_bool = self.check(arena, rhs, CirTypeTable::BOOL)?;
                    if l_bool != lhs || r_bool != rhs {
                        arena.expr_mut(expr_id).kind = CirExprKind::Binary {
                            op,
                            lhs: l_bool,
                            rhs: r_bool,
                        };
                    }
                    let out_ty = if self.cxx_mode {
                        CirTypeTable::BOOL
                    } else {
                        CirTypeTable::I32
                    };
                    (out_ty, ValueCat::PRValue)
                } else {
                    let l_rv = self.ensure_rvalue_mut(arena, lhs);
                    let r_rv = self.ensure_rvalue_mut(arena, rhs);
                    let lt = self.types.non_ref_unqualified(arena.expr(l_rv).ty);
                    let rt = self.types.non_ref_unqualified(arena.expr(r_rv).ty);

                    // Pointer arithmetic scaling (`ptr + idx`, `idx + ptr`, `ptr - idx`) & `ptr1 - ptr2`!
                    if op == BinOp::Add && self.types.is_pointer(lt) && self.types.is_integral_or_unscoped_enum(rt) {
                        let _ = self.pointer_elem_stride(lt, span)?;
                        let idx64 = self.coerce(arena, r_rv, rt, CirTypeTable::I64)?;
                        arena.expr_mut(expr_id).kind = CirExprKind::Binary {
                            op,
                            lhs: l_rv,
                            rhs: idx64,
                        };
                        (lt, ValueCat::PRValue)
                    } else if op == BinOp::Add
                        && self.types.is_integral_or_unscoped_enum(lt)
                        && self.types.is_pointer(rt)
                    {
                        let _ = self.pointer_elem_stride(rt, span)?;
                        let idx64 = self.coerce(arena, l_rv, lt, CirTypeTable::I64)?;
                        arena.expr_mut(expr_id).kind = CirExprKind::Binary {
                            op,
                            lhs: idx64,
                            rhs: r_rv,
                        };
                        (rt, ValueCat::PRValue)
                    } else if op == BinOp::Sub
                        && self.types.is_pointer(lt)
                        && self.types.is_integral_or_unscoped_enum(rt)
                    {
                        let _ = self.pointer_elem_stride(lt, span)?;
                        let idx64 = self.coerce(arena, r_rv, rt, CirTypeTable::I64)?;
                        arena.expr_mut(expr_id).kind = CirExprKind::Binary {
                            op,
                            lhs: l_rv,
                            rhs: idx64,
                        };
                        (lt, ValueCat::PRValue)
                    } else if op == BinOp::Sub
                        && self.types.is_pointer(lt)
                        && self.types.is_pointer(rt)
                    {
                        let stride = self.pointer_difference_stride(lt, rt, span)?;
                        arena.expr_mut(expr_id).kind = CirExprKind::PtrDiff {
                            lhs: l_rv,
                            rhs: r_rv,
                            stride,
                        };
                        (CirTypeTable::I64, ValueCat::PRValue)
                    } else if op.is_comparison()
                        && (self.is_pointer_like(lt) || self.is_pointer_like(rt))
                    {
                        self.check_pointer_comparison(op, lt, rt, span)?;
                        let common_ptr =
                            self.common_pointer_type(arena, l_rv, lt, r_rv, rt, span)?;
                        let cl = self.coerce(arena, l_rv, lt, common_ptr)?;
                        let cr = self.coerce(arena, r_rv, rt, common_ptr)?;
                        arena.expr_mut(expr_id).kind = CirExprKind::Binary {
                            op,
                            lhs: cl,
                            rhs: cr,
                        };
                        let out_ty = if self.cxx_mode {
                            CirTypeTable::BOOL
                        } else {
                            CirTypeTable::I32
                        };
                        (out_ty, ValueCat::PRValue)
                    } else {
                        let l_eff = if self.types.is_integral_or_unscoped_enum(lt) {
                            self.integer_promote_expr_type(arena, l_rv, lt)
                        } else {
                            lt
                        };
                        let r_eff = if self.types.is_integral_or_unscoped_enum(rt) {
                            self.integer_promote_expr_type(arena, r_rv, rt)
                        } else {
                            rt
                        };
                        let common = self.usual_arithmetic_type(l_eff, r_eff, span, op)?;
                        let cl = self.coerce(arena, l_rv, lt, common)?;
                        let cr = if matches!(op, BinOp::Shl | BinOp::Shr)
                            && !self.types.is_vector(common)
                        {
                            self.coerce(arena, r_rv, rt, r_eff)?
                        } else {
                            self.coerce(arena, r_rv, rt, common)?
                        };
                        arena.expr_mut(expr_id).kind = CirExprKind::Binary {
                            op,
                            lhs: cl,
                            rhs: cr,
                        };
                        let out_ty = if op.is_comparison() {
                            if self.types.is_vector(common) {
                                self.vector_comparison_mask_type(common)
                            } else if self.cxx_mode {
                                CirTypeTable::BOOL
                            } else {
                                CirTypeTable::I32
                            }
                        } else {
                            common
                        };
                        (out_ty, ValueCat::PRValue)
                    }
                }
            }
            CirExprKind::Assign { op, lhs, rhs } => {
                let lt = self.synth(arena, lhs)?;
                let lhs_u =
                    self.modifiable_lvalue_type(lhs, lt, arena.expr(lhs).value_cat, span)?;
                let checked_rhs = if let Some(bin_op) = op.compound_bin_op() {
                    self.synth(arena, rhs)?;
                    let r_rv = self.ensure_rvalue_mut(arena, rhs);
                    let rt_u = self.types.non_ref_unqualified(arena.expr(r_rv).ty);
                    let target = self.compound_rhs_type(bin_op, lhs_u, rt_u, span)?;
                    self.reserve_update_pointer(arena, lhs);
                    self.coerce(arena, r_rv, rt_u, target)?
                } else {
                    self.check(arena, rhs, lhs_u)?
                };
                if checked_rhs != rhs {
                    arena.expr_mut(expr_id).kind = CirExprKind::Assign {
                        op,
                        lhs,
                        rhs: checked_rhs,
                    };
                }
                let cat = if self.cxx_mode {
                    ValueCat::LValue
                } else {
                    ValueCat::PRValue
                };
                (if cat == ValueCat::LValue { lt } else { lhs_u }, cat)
            }
            CirExprKind::Call { callee, args } | CirExprKind::CudaLaunch { callee, args, .. } => {
                let raw_callee_ty = self.synth(arena, callee)?;
                let callee_u = self.types.non_ref_unqualified(raw_callee_ty);
                let (sig_id, norm_callee) = match *self.types.get(callee_u) {
                    CirType::Func(sid) => {
                        let ptr_ty = self.types.intern_ptr(callee_u);
                        let decayed =
                            self.emit_cast(arena, CastKind::FuncToPtrDecay, callee, ptr_ty, span);
                        (sid, decayed)
                    }
                    CirType::Ptr { pointee, .. } => {
                        let p_u = self.types.unqualified(pointee);
                        if let CirType::Func(sid) = *self.types.get(p_u) {
                            let rv = self.ensure_rvalue_mut(arena, callee);
                            (sid, rv)
                        } else {
                            return Err(TypeError::NotCallable {
                                callee_ty: raw_callee_ty,
                                span,
                            });
                        }
                    }
                    _ => {
                        return Err(TypeError::NotCallable {
                            callee_ty: raw_callee_ty,
                            span,
                        });
                    }
                };

                let sig = self.types.func_sig(sig_id).clone();
                let arg_ids = arena.get_expr_slice(args).to_vec();
                if (!sig.is_variadic && arg_ids.len() != sig.params.len())
                    || (sig.is_variadic && arg_ids.len() < sig.params.len())
                {
                    return Err(TypeError::ArityMismatch {
                        expected: sig.params.len(),
                        actual: arg_ids.len(),
                        is_variadic: sig.is_variadic,
                        span,
                    });
                }

                let mut checked_args = Vec::with_capacity(arg_ids.len());
                let mut args_changed = false;
                for (i, &aid) in arg_ids.iter().enumerate() {
                    let new_aid = if i < sig.params.len() {
                        // Source signatures can retain the array/function
                        // spelling; both host and PTX ABIs take a pointer.
                        let param = sig.params[i];
                        let param = if matches!(
                            self.types.get(self.types.unqualified(param)),
                            CirType::Array { .. } | CirType::Func(_)
                        ) {
                            self.decay_type(param)
                        } else {
                            param
                        };
                        self.check_argument(arena, aid, param)?
                    } else {
                        // Default promotions apply only after the last named parameter.
                        self.synth(arena, aid)?;
                        let rv = self.ensure_rvalue_mut(arena, aid);
                        let ty = self.types.non_ref_unqualified(arena.expr(rv).ty);
                        let promoted = if ty == CirTypeTable::NULLPTR {
                            self.types.intern_ptr(CirTypeTable::VOID)
                        } else if self.types.is_integral_or_unscoped_enum(ty) {
                            self.integer_promote_expr_type(arena, rv, ty)
                        } else {
                            self.types.default_argument_promotion(ty)
                        };
                        self.coerce(arena, rv, ty, promoted)?
                    };
                    args_changed |= new_aid != aid;
                    checked_args.push(new_aid);
                }

                let new_slice = if args_changed {
                    arena.push_expr_slice(&checked_args)
                } else {
                    args
                };
                if let CirExprKind::CudaLaunch { config, .. } = e.kind {
                    if !(2..=4).contains(&config.len)
                        || sig.is_variadic
                        || !self.types.is_void(sig.ret_ty)
                        || arena.cuda_kernel(callee).is_none()
                    {
                        return Err(TypeError::InvalidCudaLaunch { span });
                    }
                    let mut values = arena.get_expr_slice(config).to_vec();
                    for (i, arg) in values.iter_mut().enumerate() {
                        let ty = self.synth(arena, *arg)?;
                        if i < 2 && crate::cuda_outline::is_dim3(self.types, ty) {
                            continue;
                        }
                        let dest = match i {
                            0 | 1 => CirTypeTable::U32,
                            2 => CirTypeTable::U64,
                            _ => self.types.intern_ptr(CirTypeTable::VOID),
                        };
                        *arg = self.coerce(arena, *arg, ty, dest)?;
                    }
                    let config = if values == arena.get_expr_slice(config) {
                        config
                    } else {
                        arena.push_expr_slice(&values)
                    };
                    arena.expr_mut(expr_id).kind = CirExprKind::CudaLaunch {
                        callee: norm_callee,
                        config,
                        args: new_slice,
                    };
                } else if arena.cuda_kernel(callee).is_some() {
                    return Err(TypeError::InvalidCudaLaunch { span });
                } else if norm_callee != callee || new_slice != args {
                    arena.expr_mut(expr_id).kind = CirExprKind::Call {
                        callee: norm_callee,
                        args: new_slice,
                    };
                }

                match *self.types.get(sig.ret_ty) {
                    CirType::Ref {
                        referent,
                        is_rvalue: false,
                    } => (referent, ValueCat::LValue),
                    CirType::Ref {
                        referent,
                        is_rvalue: true,
                    } => (referent, ValueCat::XValue),
                    _ => (self.types.unqualified(sig.ret_ty), ValueCat::PRValue),
                }
            }
            CirExprKind::MemberAccess {
                base,
                record,
                field_idx,
                is_arrow,
            } => {
                let raw_bt = self.synth(arena, base)?;
                let (norm_base, base_cat, base_quals) = if is_arrow {
                    let rv = self.ensure_rvalue_mut(arena, base);
                    let bt = self.types.non_ref_unqualified(arena.expr(rv).ty);
                    let CirType::Ptr { pointee, .. } = *self.types.get(bt) else {
                        return Err(TypeError::InvalidSubscriptBase {
                            base_ty: raw_bt,
                            span,
                        });
                    };
                    (rv, ValueCat::LValue, self.types.top_quals(pointee))
                } else {
                    (base, arena.expr(base).value_cat, self.types.top_quals(raw_bt))
                };
                let raw_fty = self
                    .types
                    .record_layout(record)
                    .and_then(|l| l.fields.get(field_idx as usize))
                    .map(|f| f.ty)
                    .ok_or(TypeError::FieldOutOfBounds {
                        record,
                        field_idx,
                        span,
                    })?;
                let qual_fty = self.types.intern_qualified(raw_fty, base_quals);
                if norm_base != base {
                    arena.expr_mut(expr_id).kind = CirExprKind::MemberAccess {
                        base: norm_base,
                        record,
                        field_idx,
                        is_arrow,
                    };
                }
                (qual_fty, base_cat)
            }
            CirExprKind::BitfieldAccess {
                base,
                record,
                bitfield_idx,
                is_arrow,
            } => {
                let raw_bt = self.synth(arena, base)?;
                let (norm_base, base_cat, base_quals) = if is_arrow {
                    let rv = self.ensure_rvalue_mut(arena, base);
                    let bt = self.types.non_ref_unqualified(arena.expr(rv).ty);
                    let CirType::Ptr { pointee, .. } = *self.types.get(bt) else {
                        return Err(TypeError::InvalidSubscriptBase {
                            base_ty: raw_bt,
                            span,
                        });
                    };
                    (rv, ValueCat::LValue, self.types.top_quals(pointee))
                } else {
                    (base, arena.expr(base).value_cat, self.types.top_quals(raw_bt))
                };
                let raw_bty = self
                    .types
                    .record_layout(record)
                    .and_then(|l| l.bitfields.get(bitfield_idx as usize))
                    .map(|b| b.storage_ty)
                    .ok_or(TypeError::BitfieldOutOfBounds {
                        record,
                        bitfield_idx,
                        span,
                    })?;
                let qual_bty = self.types.intern_qualified(raw_bty, base_quals);
                let base_ptr = if is_arrow {
                    arena.expr(norm_base).ty
                } else {
                    object_pointer_type(self.types, arena, base)
                };
                self.types
                    .bitfield_storage_pointer(record, bitfield_idx, base_ptr);
                if norm_base != base {
                    arena.expr_mut(expr_id).kind = CirExprKind::BitfieldAccess {
                        base: norm_base,
                        record,
                        bitfield_idx,
                        is_arrow,
                    };
                }
                (qual_bty, base_cat)
            }
            CirExprKind::Subscript { base, index } => {
                let _ = self.synth(arena, base)?;
                let _ = self.synth(arena, index)?;
                let b_rv = self.ensure_rvalue_mut(arena, base);
                let i_rv = self.ensure_rvalue_mut(arena, index);
                let bt = self.types.non_ref_unqualified(arena.expr(b_rv).ty);
                let it = self.types.non_ref_unqualified(arena.expr(i_rv).ty);

                let (ptr_expr, ptr_ty, idx_expr, idx_ty) =
                    if self.types.is_pointer(bt) && self.types.is_integral_or_unscoped_enum(it) {
                        (b_rv, bt, i_rv, it)
                    } else if self.types.is_pointer(it)
                        && self.types.is_integral_or_unscoped_enum(bt)
                    {
                        // C array subscript commutativity `idx[ptr]`.
                        (i_rv, it, b_rv, bt)
                    } else {
                        return Err(TypeError::InvalidSubscriptBase { base_ty: bt, span });
                    };
                let _ = self.pointer_elem_stride(ptr_ty, span)?;
                let CirType::Ptr { pointee, .. } = *self.types.get(ptr_ty) else {
                    unreachable!()
                };
                let idx64 = self.coerce(arena, idx_expr, idx_ty, CirTypeTable::I64)?;
                arena.expr_mut(expr_id).kind = CirExprKind::Subscript {
                    base: ptr_expr,
                    index: idx64,
                };
                (pointee, ValueCat::LValue)
            }
            CirExprKind::VectorSubscript {
                vec_expr,
                lane_index,
            } => {
                let vt = self.synth(arena, vec_expr)?;
                let it = self.synth(arena, lane_index)?;
                let vu = self.types.non_ref_unqualified(vt);
                let CirType::Vector { elem, .. } = *self.types.get(vu) else {
                    return Err(TypeError::InvalidSubscriptBase { base_ty: vt, span });
                };
                let i_rv = self.ensure_rvalue_mut(arena, lane_index);
                let iu = self.types.non_ref_unqualified(arena.expr(i_rv).ty);
                if !self.types.is_integral_or_unscoped_enum(iu) {
                    return Err(TypeError::InvalidSubscriptBase { base_ty: it, span });
                }
                let idx_i32 = self.coerce(arena, i_rv, iu, CirTypeTable::I32)?;
                if idx_i32 != lane_index {
                    arena.expr_mut(expr_id).kind = CirExprKind::VectorSubscript {
                        vec_expr,
                        lane_index: idx_i32,
                    };
                }
                let vcat = arena.expr(vec_expr).value_cat;
                (elem, vcat)
            }
            CirExprKind::VectorInsertLane {
                vec_expr,
                lane_index,
                value,
            } => {
                let _ = self.synth(arena, vec_expr)?;
                let v_rv = self.ensure_rvalue_mut(arena, vec_expr);
                let vu = self.types.non_ref_unqualified(arena.expr(v_rv).ty);
                let CirType::Vector { elem, .. } = *self.types.get(vu) else {
                    return Err(TypeError::InvalidSubscriptBase { base_ty: vu, span });
                };
                let idx_checked = self.check(arena, lane_index, CirTypeTable::I32)?;
                let val_checked = self.check(arena, value, elem)?;
                arena.expr_mut(expr_id).kind = CirExprKind::VectorInsertLane {
                    vec_expr: v_rv,
                    lane_index: idx_checked,
                    value: val_checked,
                };
                (vu, ValueCat::PRValue)
            }
            CirExprKind::VectorShuffle { lhs, rhs, mask } => {
                let _ = self.synth(arena, lhs)?;
                let _ = self.synth(arena, rhs)?;
                let l_rv = self.ensure_rvalue_mut(arena, lhs);
                let r_rv = self.ensure_rvalue_mut(arena, rhs);
                let lu = self.types.non_ref_unqualified(arena.expr(l_rv).ty);
                let ru = self.types.non_ref_unqualified(arena.expr(r_rv).ty);
                let (
                    CirType::Vector {
                        elem: le,
                        lanes: ll,
                    },
                    CirType::Vector {
                        elem: re,
                        lanes: rl,
                    },
                ) = (*self.types.get(lu), *self.types.get(ru))
                else {
                    return Err(TypeError::InvalidSubscriptBase { base_ty: lu, span });
                };
                if le != re || ll != rl {
                    return Err(TypeError::InvalidConversion {
                        from: ru,
                        to: lu,
                        span,
                    });
                }
                let out_lanes = mask.len as u16;
                let out_ty = self.types.intern_vector(le, out_lanes);
                arena.expr_mut(expr_id).kind = CirExprKind::VectorShuffle {
                    lhs: l_rv,
                    rhs: r_rv,
                    mask,
                };
                (out_ty, ValueCat::PRValue)
            }
            CirExprKind::Select {
                cond,
                then_expr,
                else_expr,
            } => {
                let c_bool = self.check(arena, cond, CirTypeTable::BOOL)?;
                let raw_t1 = self.synth(arena, then_expr)?;
                let raw_t2 = self.synth(arena, else_expr)?;

                // C++ conditional lvalue preservation when both arms are lvalues of identical type!
                if self.cxx_mode
                    && arena.expr(then_expr).value_cat == ValueCat::LValue
                    && arena.expr(else_expr).value_cat == ValueCat::LValue
                    && raw_t1 == raw_t2
                {
                    if c_bool != cond {
                        arena.expr_mut(expr_id).kind = CirExprKind::Select {
                            cond: c_bool,
                            then_expr,
                            else_expr,
                        };
                    }
                    (raw_t1, ValueCat::LValue)
                } else if self.types.is_void(raw_t1) && self.types.is_void(raw_t2) {
                    if c_bool != cond {
                        arena.expr_mut(expr_id).kind = CirExprKind::Select {
                            cond: c_bool,
                            then_expr,
                            else_expr,
                        };
                    }
                    (CirTypeTable::VOID, ValueCat::PRValue)
                } else {
                    let t_rv = self.ensure_rvalue_mut(arena, then_expr);
                    let e_rv = self.ensure_rvalue_mut(arena, else_expr);
                    let u1 = self.types.non_ref_unqualified(arena.expr(t_rv).ty);
                    let u2 = self.types.non_ref_unqualified(arena.expr(e_rv).ty);

                    let common = if u1 == u2 {
                        u1
                    } else if (self.types.is_arithmetic(u1) || self.types.is_vector(u1))
                        && (self.types.is_arithmetic(u2) || self.types.is_vector(u2))
                    {
                        self.usual_arithmetic_type(u1, u2, span, BinOp::Add)?
                    } else if self.is_pointer_like(u1) || self.is_pointer_like(u2) {
                        self.common_pointer_type(arena, t_rv, u1, e_rv, u2, span)?
                    } else {
                        return Err(TypeError::IncompatibleConditionalBranches {
                            then_ty: raw_t1,
                            else_ty: raw_t2,
                            span,
                        });
                    };

                    let ct = self.coerce(arena, t_rv, u1, common)?;
                    let ce = self.coerce(arena, e_rv, u2, common)?;
                    arena.expr_mut(expr_id).kind = CirExprKind::Select {
                        cond: c_bool,
                        then_expr: ct,
                        else_expr: ce,
                    };
                    (common, ValueCat::PRValue)
                }
            }
            CirExprKind::InitList { .. } => {
                if e.ty.is_known() {
                    let _ = self.check(arena, expr_id, e.ty)?;
                    return Ok(arena.expr(expr_id).ty);
                }
                return Err(TypeError::CannotSynthesizeUntypedInitList { span });
            }
            CirExprKind::CompoundLiteral { ty, init } => {
                let checked_init = self.check(arena, init, ty)?;
                let final_ty = if self.types.is_flexible_array(ty) {
                    arena.expr(checked_init).ty
                } else {
                    ty
                };
                arena.expr_mut(expr_id).kind = CirExprKind::CompoundLiteral {
                    ty: final_ty,
                    init: checked_init,
                };
                // C99 §6.5.2.5: compound literals are lvalues in C!
                let cat = if self.cxx_mode {
                    ValueCat::PRValue
                } else {
                    ValueCat::LValue
                };
                (final_ty, cat)
            }
            CirExprKind::StmtExpr { body, result } => {
                self.check_stmt(arena, body)?;
                let ty = match result {
                    Some(r) => {
                        let _ = self.synth(arena, r)?;
                        let rv = self.ensure_rvalue_mut(arena, r);
                        if rv != r {
                            arena.expr_mut(expr_id).kind = CirExprKind::StmtExpr {
                                body,
                                result: Some(rv),
                            };
                        }
                        self.types.non_ref_unqualified(arena.expr(rv).ty)
                    }
                    None => CirTypeTable::VOID,
                };
                (ty, ValueCat::PRValue)
            }
            CirExprKind::LetTmp {
                tmp_var,
                init,
                body,
            } => {
                let var_ty = arena.var(tmp_var).ty;
                let checked_init = self.check(arena, init, var_ty)?;
                let body_ty = self.synth(arena, body)?;
                let body_cat = arena.expr(body).value_cat;
                if checked_init != init {
                    arena.expr_mut(expr_id).kind = CirExprKind::LetTmp {
                        tmp_var,
                        init: checked_init,
                        body,
                    };
                }
                (body_ty, body_cat)
            }
            CirExprKind::VaArg { list, arg_ty } => {
                let _ = self.synth(arena, list)?;
                (arg_ty, ValueCat::PRValue)
            }
            CirExprKind::Builtin(bid, args) => {
                let arg_ids = arena.get_expr_slice(args).to_vec();
                let arg_types = arg_ids
                    .iter()
                    .map(|&a| self.synth(arena, a))
                    .collect::<Result<Vec<_>, _>>()?;
                let signature = bid
                    .cuda_signature(self.types, &arg_types)
                    .map_err(|_| TypeError::InvalidCudaBuiltin { builtin: bid, span })?;
                let ty = if let Some(sig) = signature {
                    let mut checked = Vec::with_capacity(arg_ids.len());
                    for (&arg, param) in arg_ids.iter().zip(sig.params) {
                        checked.push(self.coerce(arena, arg, arena.expr(arg).ty, param)?);
                    }
                    if checked != arg_ids {
                        let args = arena.push_expr_slice(&checked);
                        arena.expr_mut(expr_id).kind = CirExprKind::Builtin(bid, args);
                    }
                    sig.ret_ty
                } else if e.ty.is_known() {
                    e.ty
                } else {
                    match bid {
                        BuiltinId::Clz
                        | BuiltinId::Clzll
                        | BuiltinId::Ctz
                        | BuiltinId::Ctzll
                        | BuiltinId::Popcount
                        | BuiltinId::Popcountll
                        | BuiltinId::Ffs
                        | BuiltinId::ConstantP => CirTypeTable::I32,
                        BuiltinId::Bswap16 => CirTypeTable::U16,
                        BuiltinId::Bswap32 => CirTypeTable::U32,
                        BuiltinId::Bswap64 => CirTypeTable::U64,
                        BuiltinId::Expect => arg_ids
                            .first()
                            .map_or(CirTypeTable::I64, |&a| arena.expr(a).ty),
                        BuiltinId::Fabs | BuiltinId::Sqrt | BuiltinId::Fma | BuiltinId::Inf | BuiltinId::Nan => {
                            CirTypeTable::F64
                        }
                        BuiltinId::Fabsf | BuiltinId::Sqrtf | BuiltinId::Fmaf | BuiltinId::Inff | BuiltinId::Nanf => {
                            CirTypeTable::F32
                        }
                        BuiltinId::Memcpy | BuiltinId::Memmove | BuiltinId::Memset => {
                            self.types.intern_ptr(CirTypeTable::VOID)
                        }
                        _ => CirTypeTable::VOID,
                    }
                };
                (ty, ValueCat::PRValue)
            }
        };

        let slot = arena.expr_mut(expr_id);
        slot.ty = res_ty;
        slot.value_cat = res_cat;
        Ok(res_ty)
    }

    fn common_pointer_type(
        &mut self,
        arena: &CirArena,
        e1: ExprId,
        t1: CirTypeId,
        e2: ExprId,
        t2: CirTypeId,
        span: Span,
    ) -> Result<CirTypeId, TypeError> {
        let n1 = self.is_null_pointer_constant(arena, e1, t1);
        let n2 = self.is_null_pointer_constant(arena, e2, t2);
        if n1 && n2 {
            return Ok(CirTypeTable::NULLPTR);
        }
        if (n1 || t1 == t2) && self.is_pointer_like(t2) {
            return Ok(t2);
        }
        if n2 && self.is_pointer_like(t1) {
            return Ok(t1);
        }
        let (
            CirType::Ptr {
                pointee: p1,
                addr_space: as1,
                ..
            },
            CirType::Ptr {
                pointee: p2,
                addr_space: as2,
                ..
            },
        ) = (*self.types.get(t1), *self.types.get(t2))
        else {
            return Err(TypeError::IncompatibleConditionalBranches {
                then_ty: t1,
                else_ty: t2,
                span,
            });
        };

        let merged_quals = self.types.top_quals(p1).union(self.types.top_quals(p2));
        let b1 = self.types.unqualified(p1);
        let b2 = self.types.unqualified(p2);
        let aspace = if as1 == as2 { as1 } else { AddrSpace::Default };

        if b1 == b2 || !self.cxx_mode && self.types.compatible_c_arrays(b1, b2) {
            let qp = self.types.intern_qualified(b1, merged_quals);
            return Ok(self.types.intern_ptr_ext(qp, aspace, TypeQuals::NONE));
        }
        if self.types.is_void(b1) || self.types.is_void(b2) {
            let qp = self.types.intern_qualified(CirTypeTable::VOID, merged_quals);
            return Ok(self.types.intern_ptr_ext(qp, aspace, TypeQuals::NONE));
        }
        if let (Some(r1), Some(r2)) = (self.types.as_record_id(b1), self.types.as_record_id(b2)) {
            if self.types.derived_to_base_offset(r1, r2).is_some() {
                let qp = self.types.intern_qualified(b2, merged_quals);
                return Ok(self.types.intern_ptr_ext(qp, aspace, TypeQuals::NONE));
            }
            if self.types.derived_to_base_offset(r2, r1).is_some() {
                let qp = self.types.intern_qualified(b1, merged_quals);
                return Ok(self.types.intern_ptr_ext(qp, aspace, TypeQuals::NONE));
            }
        }
        Err(TypeError::IncompatibleConditionalBranches {
            then_ty: t1,
            else_ty: t2,
            span,
        })
    }

    /// Pure read-only type & value-category synthesis for unevaluated contexts (`&CirArena` —
    /// compile-time guaranteed never to mutate `arena` or emit `Cast` nodes!).
    fn synth_pure_inner(
        &mut self,
        arena: &CirArena,
        expr_id: ExprId,
    ) -> Result<(CirTypeId, ValueCat), TypeError> {
        let e = arena.expr(expr_id);
        let span = e.span;
        match e.kind {
            CirExprKind::IntLit(_) => Ok((
                if e.ty.is_known() {
                    e.ty
                } else {
                    CirTypeTable::I32
                },
                ValueCat::PRValue,
            )),
            CirExprKind::FloatLit(_) => Ok((
                if e.ty.is_known() {
                    e.ty
                } else {
                    CirTypeTable::F64
                },
                ValueCat::PRValue,
            )),
            CirExprKind::ComplexMake { real, imag } => {
                let (rt, _) = self.synth_pure_inner(arena, real)?;
                let (it, _) = self.synth_pure_inner(arena, imag)?;
                let (ty, _) = self.complex_make_type(e.ty, rt, it, span)?;
                Ok((ty, ValueCat::PRValue))
            }
            CirExprKind::BoolLit(_) => Ok((CirTypeTable::BOOL, ValueCat::PRValue)),
            CirExprKind::NullPtrLit => Ok((CirTypeTable::NULLPTR, ValueCat::PRValue)),
            CirExprKind::StringLit(bid) => {
                let len = arena.get_bytes(bid).len() as u64;
                let char_ty = if self.cxx_mode {
                    self.types
                        .intern_qualified(self.types.plain_char_ty(), TypeQuals::CONST)
                } else {
                    self.types.plain_char_ty()
                };
                Ok((self.types.intern_array(char_ty, Some(len)), ValueCat::LValue))
            }
            CirExprKind::VarRef(v) => {
                let vty = arena.var(v).ty;
                let unwrapped = match *self.types.get(vty) {
                    CirType::Ref { referent, .. } => referent,
                    _ => vty,
                };
                Ok((unwrapped, ValueCat::LValue))
            }
            CirExprKind::GlobalRef(d) => {
                let dty = match arena.decl(d) {
                    CirDecl::Function { func_ty, .. } => *func_ty,
                    CirDecl::GlobalVar { ty, .. } => *ty,
                };
                Ok((dty, ValueCat::LValue))
            }
            CirExprKind::Cast { target_ty, .. } => match *self.types.get(target_ty) {
                CirType::Ref {
                    referent,
                    is_rvalue: false,
                } => Ok((referent, ValueCat::LValue)),
                CirType::Ref {
                    referent,
                    is_rvalue: true,
                } => Ok((referent, ValueCat::XValue)),
                _ => Ok((target_ty, ValueCat::PRValue)),
            },
            CirExprKind::SizeOfExpr(inner) | CirExprKind::AlignOfExpr(inner) => {
                self.size_align_operand(arena, e, inner)?;
                Ok((CirTypeTable::U64, ValueCat::PRValue))
            }
            CirExprKind::SizeOfType(_)
            | CirExprKind::AlignOfType(_)
            | CirExprKind::OffsetOf { .. } => Ok((CirTypeTable::U64, ValueCat::PRValue)),
            CirExprKind::Unary { op, operand } => {
                let (ot, ocat) = self.synth_pure_inner(arena, operand)?;
                match op {
                    UnaryOp::AddrOf => {
                        if matches!(arena.expr(operand).kind, CirExprKind::BitfieldAccess { .. }) {
                            return Err(TypeError::CannotTakeAddressOfBitfield {
                                expr: operand,
                                span,
                            });
                        }
                        if !ocat.is_glvalue() {
                            return Err(TypeError::NotAnLValue {
                                expr: operand,
                                span,
                            });
                        }
                        Ok((self.types.intern_ptr(ot), ValueCat::PRValue))
                    }
                    UnaryOp::Deref => {
                        let dt = self.decay_type(ot);
                        let CirType::Ptr { pointee, .. } = *self.types.get(dt) else {
                            return Err(TypeError::InvalidUnaryOperand {
                                op,
                                operand: ot,
                                span,
                            });
                        };
                        Ok((pointee, ValueCat::LValue))
                    }
                    UnaryOp::ComplexReal | UnaryOp::ComplexImag | UnaryOp::ComplexConj => {
                        self.complex_unary_type(op, ot, ocat, span)
                    }
                    UnaryOp::Plus | UnaryOp::Neg | UnaryOp::BitNot => {
                        let dt = self.decay_type(ot);
                        let res = if self.types.is_vector(dt) {
                            dt
                        } else {
                            self.integer_promote_expr_type(arena, operand, dt)
                        };
                        Ok((res, ValueCat::PRValue))
                    }
                    UnaryOp::LogicalNot => Ok((
                        if self.cxx_mode {
                            CirTypeTable::BOOL
                        } else {
                            CirTypeTable::I32
                        },
                        ValueCat::PRValue,
                    )),
                    UnaryOp::PreInc | UnaryOp::PreDec | UnaryOp::PostInc | UnaryOp::PostDec => {
                        let u = self.modifiable_lvalue_type(operand, ot, ocat, span)?;
                        if self.types.is_pointer(u) {
                            self.pointer_elem_stride(u, span)?;
                        } else if (self.cxx_mode && self.types.is_bool(u))
                            || (!self.types.is_real(u) && !self.types.is_vector(u))
                        {
                            return Err(TypeError::InvalidUnaryOperand {
                                op,
                                operand: ot,
                                span,
                            });
                        }
                        if self.cxx_mode && matches!(op, UnaryOp::PreInc | UnaryOp::PreDec) {
                            Ok((ot, ValueCat::LValue))
                        } else {
                            Ok((u, ValueCat::PRValue))
                        }
                    }
                }
            }
            CirExprKind::PtrDiff { lhs, rhs, .. } => {
                let (lt, _) = self.synth_pure_inner(arena, lhs)?;
                let (rt, _) = self.synth_pure_inner(arena, rhs)?;
                self.pointer_difference_stride(lt, rt, span)?;
                Ok((CirTypeTable::I64, ValueCat::PRValue))
            }
            CirExprKind::Binary { op, lhs, rhs } => {
                let (lt_raw, _) = self.synth_pure_inner(arena, lhs)?;
                let (rt_raw, rcat) = self.synth_pure_inner(arena, rhs)?;
                if op == BinOp::Comma {
                    let cat = if self.cxx_mode { rcat } else { ValueCat::PRValue };
                    let t = if cat == ValueCat::PRValue {
                        self.decay_type(rt_raw)
                    } else {
                        rt_raw
                    };
                    return Ok((t, cat));
                }
                if matches!(op, BinOp::LogicalAnd | BinOp::LogicalOr) {
                    return Ok((
                        if self.cxx_mode {
                            CirTypeTable::BOOL
                        } else {
                            CirTypeTable::I32
                        },
                        ValueCat::PRValue,
                    ));
                }
                let lt = self.decay_type(lt_raw);
                let rt = self.decay_type(rt_raw);
                if op == BinOp::Sub && self.types.is_pointer(lt) && self.types.is_pointer(rt) {
                    self.pointer_difference_stride(lt, rt, span)?;
                    return Ok((CirTypeTable::I64, ValueCat::PRValue));
                }
                if matches!(op, BinOp::Add | BinOp::Sub)
                    && self.types.is_pointer(lt)
                    && self.types.is_integral_or_unscoped_enum(rt)
                {
                    self.pointer_elem_stride(lt, span)?;
                    return Ok((lt, ValueCat::PRValue));
                }
                if op == BinOp::Add
                    && self.types.is_pointer(rt)
                    && self.types.is_integral_or_unscoped_enum(lt)
                {
                    self.pointer_elem_stride(rt, span)?;
                    return Ok((rt, ValueCat::PRValue));
                }
                if op.is_comparison() && (self.is_pointer_like(lt) || self.is_pointer_like(rt)) {
                    self.check_pointer_comparison(op, lt, rt, span)?;
                    self.common_pointer_type(arena, lhs, lt, rhs, rt, span)?;
                    return Ok((
                        if self.cxx_mode {
                            CirTypeTable::BOOL
                        } else {
                            CirTypeTable::I32
                        },
                        ValueCat::PRValue,
                    ));
                }
                let lp = self.integer_promote_expr_type(arena, lhs, lt);
                let rp = self.integer_promote_expr_type(arena, rhs, rt);
                let common = self.usual_arithmetic_type(lp, rp, span, op)?;
                if op.is_comparison() {
                    if self.types.is_vector(common) {
                        Ok((self.vector_comparison_mask_type(common), ValueCat::PRValue))
                    } else {
                        Ok((
                            if self.cxx_mode {
                                CirTypeTable::BOOL
                            } else {
                                CirTypeTable::I32
                            },
                            ValueCat::PRValue,
                        ))
                    }
                } else {
                    Ok((common, ValueCat::PRValue))
                }
            }
            CirExprKind::Assign { op, lhs, rhs } => {
                let (lt, cat) = self.synth_pure_inner(arena, lhs)?;
                let lhs_u = self.modifiable_lvalue_type(lhs, lt, cat, span)?;
                if let Some(bin_op) = op.compound_bin_op() {
                    let (rt, _) = self.synth_pure_inner(arena, rhs)?;
                    let rt_u = self.decay_type(rt);
                    self.compound_rhs_type(bin_op, lhs_u, rt_u, span)?;
                }
                Ok(if self.cxx_mode {
                    (lt, ValueCat::LValue)
                } else {
                    (lhs_u, ValueCat::PRValue)
                })
            }
            CirExprKind::CudaLaunch {
                callee,
                config,
                args,
            } => {
                let invalid = TypeError::InvalidCudaLaunch { span };
                let Some(kernel) = arena.cuda_kernel(callee) else {
                    return Err(invalid);
                };
                let CirDecl::Function { sig, .. } = *arena.decl(kernel) else {
                    unreachable!()
                };
                let sig = self.types.func_sig(sig);
                if !(2..=4).contains(&config.len)
                    || sig.is_variadic
                    || !self.types.is_void(sig.ret_ty)
                {
                    return Err(invalid);
                }
                if sig.params.len() != args.len as usize {
                    return Err(TypeError::ArityMismatch {
                        expected: sig.params.len(),
                        actual: args.len as usize,
                        is_variadic: false,
                        span,
                    });
                }
                for (i, &id) in arena.get_expr_slice(config).iter().enumerate() {
                    let (ty, _) = self.synth_pure_inner(arena, id)?;
                    let valid = match i {
                        0 | 1 if crate::cuda_outline::is_dim3(self.types, ty) => true,
                        0..=2 => self.types.is_arithmetic(ty),
                        _ => {
                            self.types.is_pointer(ty)
                                || self.is_null_pointer_constant(arena, id, ty)
                        }
                    };
                    if !valid {
                        return Err(invalid);
                    }
                }
                Ok((CirTypeTable::VOID, ValueCat::PRValue))
            }
            CirExprKind::Call { callee, .. } => {
                if arena.cuda_kernel(callee).is_some() {
                    return Err(TypeError::InvalidCudaLaunch { span });
                }
                let (ct, _) = self.synth_pure_inner(arena, callee)?;
                let cu = self.types.non_ref_unqualified(ct);
                let sid = match *self.types.get(cu) {
                    CirType::Func(sid) => sid,
                    CirType::Ptr { pointee, .. } => {
                        if let CirType::Func(sid) = *self.types.get(self.types.unqualified(pointee))
                        {
                            sid
                        } else {
                            return Err(TypeError::NotCallable {
                                callee_ty: ct,
                                span,
                            });
                        }
                    }
                    _ => {
                        return Err(TypeError::NotCallable {
                            callee_ty: ct,
                            span,
                        });
                    }
                };
                let ret = self.types.func_sig(sid).ret_ty;
                Ok(match *self.types.get(ret) {
                    CirType::Ref {
                        referent,
                        is_rvalue: false,
                    } => (referent, ValueCat::LValue),
                    CirType::Ref {
                        referent,
                        is_rvalue: true,
                    } => (referent, ValueCat::XValue),
                    _ => (self.types.unqualified(ret), ValueCat::PRValue),
                })
            }
            CirExprKind::MemberAccess {
                base,
                record,
                field_idx: index,
                is_arrow,
            }
            | CirExprKind::BitfieldAccess {
                base,
                record,
                bitfield_idx: index,
                is_arrow,
            } => {
                let (bt, bcat) = self.synth_pure_inner(arena, base)?;
                let (object, cat) = if is_arrow {
                    let decayed = self.decay_type(bt);
                    let CirType::Ptr { pointee, .. } = *self.types.get(decayed) else {
                        return Err(TypeError::InvalidSubscriptBase { base_ty: bt, span });
                    };
                    (pointee, ValueCat::LValue)
                } else {
                    (bt, bcat)
                };
                let layout = self.types.record_layout(record);
                let ty = if matches!(e.kind, CirExprKind::BitfieldAccess { .. }) {
                    layout
                        .and_then(|l| l.bitfields.get(index as usize))
                        .map(|b| b.storage_ty)
                        .ok_or(TypeError::BitfieldOutOfBounds {
                            record,
                            bitfield_idx: index,
                            span,
                        })?
                } else {
                    layout
                        .and_then(|l| l.fields.get(index as usize))
                        .map(|f| f.ty)
                        .ok_or(TypeError::FieldOutOfBounds {
                            record,
                            field_idx: index,
                            span,
                        })?
                };
                let quals = self.types.top_quals(object);
                Ok((self.types.intern_qualified(ty, quals), cat))
            }
            CirExprKind::Subscript { base, index } => {
                let (bt_raw, _) = self.synth_pure_inner(arena, base)?;
                let (it_raw, _) = self.synth_pure_inner(arena, index)?;
                let bt = self.decay_type(bt_raw);
                let it = self.decay_type(it_raw);
                let ptr_ty = if self.types.is_pointer(bt)
                    && self.types.is_integral_or_unscoped_enum(it)
                {
                    bt
                } else if self.types.is_pointer(it) && self.types.is_integral_or_unscoped_enum(bt) {
                    it
                } else {
                    return Err(TypeError::InvalidSubscriptBase { base_ty: bt, span });
                };
                self.pointer_elem_stride(ptr_ty, span)?;
                let CirType::Ptr { pointee, .. } = *self.types.get(ptr_ty) else {
                    return Err(TypeError::InvalidSubscriptBase { base_ty: bt, span });
                };
                Ok((pointee, ValueCat::LValue))
            }
            CirExprKind::VectorSubscript { vec_expr, .. } => {
                let (vt, vcat) = self.synth_pure_inner(arena, vec_expr)?;
                let CirType::Vector { elem, .. } =
                    *self.types.get(self.types.non_ref_unqualified(vt))
                else {
                    return Err(TypeError::InvalidSubscriptBase { base_ty: vt, span });
                };
                Ok((elem, vcat))
            }
            CirExprKind::VectorInsertLane { vec_expr, .. } => {
                let (vt, _) = self.synth_pure_inner(arena, vec_expr)?;
                Ok((self.types.non_ref_unqualified(vt), ValueCat::PRValue))
            }
            CirExprKind::VectorShuffle { lhs, mask, .. } => {
                let (lt, _) = self.synth_pure_inner(arena, lhs)?;
                let CirType::Vector { elem, .. } =
                    *self.types.get(self.types.non_ref_unqualified(lt))
                else {
                    return Err(TypeError::InvalidSubscriptBase { base_ty: lt, span });
                };
                Ok((
                    self.types.intern_vector(elem, mask.len as u16),
                    ValueCat::PRValue,
                ))
            }
            CirExprKind::Select {
                then_expr,
                else_expr,
                ..
            } => {
                let (t1, c1) = self.synth_pure_inner(arena, then_expr)?;
                let (t2, c2) = self.synth_pure_inner(arena, else_expr)?;
                if self.cxx_mode && c1 == ValueCat::LValue && c2 == ValueCat::LValue && t1 == t2 {
                    return Ok((t1, ValueCat::LValue));
                }
                let d1 = self.decay_type(t1);
                let d2 = self.decay_type(t2);
                if d1 == d2 {
                    Ok((d1, ValueCat::PRValue))
                } else if (self.types.is_arithmetic(d1) || self.types.is_vector(d1))
                    && (self.types.is_arithmetic(d2) || self.types.is_vector(d2))
                {
                    Ok((
                        self.usual_arithmetic_type(d1, d2, span, BinOp::Add)?,
                        ValueCat::PRValue,
                    ))
                } else {
                    Ok((
                        self.common_pointer_type(arena, then_expr, d1, else_expr, d2, span)?,
                        ValueCat::PRValue,
                    ))
                }
            }
            CirExprKind::CompoundLiteral { ty, .. } => Ok((
                ty,
                if self.cxx_mode {
                    ValueCat::PRValue
                } else {
                    ValueCat::LValue
                },
            )),
            CirExprKind::StmtExpr { result, .. } => match result {
                Some(r) => {
                    let (rt, _) = self.synth_pure_inner(arena, r)?;
                    Ok((self.decay_type(rt), ValueCat::PRValue))
                }
                None => Ok((CirTypeTable::VOID, ValueCat::PRValue)),
            },
            CirExprKind::LetTmp { body, .. } => self.synth_pure_inner(arena, body),
            CirExprKind::VaArg { arg_ty, .. } => Ok((arg_ty, ValueCat::PRValue)),
            CirExprKind::Builtin(bid, args) => {
                let arg_types = arena
                    .get_expr_slice(args)
                    .iter()
                    .map(|&arg| self.synth_pure_inner(arena, arg).map(|v| v.0))
                    .collect::<Result<Vec<_>, _>>()?;
                let ty = match bid
                    .cuda_signature(self.types, &arg_types)
                    .map_err(|_| TypeError::InvalidCudaBuiltin { builtin: bid, span })?
                {
                    Some(sig) => sig.ret_ty,
                    None if e.ty.is_known() => e.ty,
                    _ => CirTypeTable::I32,
                };
                Ok((ty, ValueCat::PRValue))
            }
            CirExprKind::InitList { .. } => {
                if e.ty.is_known() {
                    Ok((e.ty, ValueCat::PRValue))
                } else {
                    Err(TypeError::CannotSynthesizeUntypedInitList { span })
                }
            }
        }
    }

    /// Typecheck a structured statement (and record ODR-use on any scope RAII/cleanup callbacks).
    pub fn check_stmt(&mut self, arena: &mut CirArena, stmt_id: StmtId) -> Result<(), TypeError> {
        let stmt = arena.stmt(stmt_id);
        match stmt.kind {
            CirStmtKind::Break | CirStmtKind::Continue | CirStmtKind::Goto { .. } => Ok(()),
            CirStmtKind::Label { body, .. } => self.check_stmt(arena, body),
            CirStmtKind::InlineAsm {
                outputs, inputs, ..
            } => {
                for (group, output) in [(outputs, true), (inputs, false)] {
                    for i in 0..arena.get_asm_operands(group).len() {
                        let expr = arena.get_asm_operands(group)[i].expr;
                        let ty = self.synth(arena, expr)?;
                        if output {
                            self.modifiable_lvalue_type(
                                expr,
                                ty,
                                arena.expr(expr).value_cat,
                                stmt.span,
                            )?;
                            if matches!(arena.expr(expr).kind, CirExprKind::BitfieldAccess { .. }) {
                                return Err(TypeError::CannotTakeAddressOfBitfield {
                                    expr,
                                    span: stmt.span,
                                });
                            }
                        }
                    }
                }
                Ok(())
            }
            CirStmtKind::Scope { body, cleanups } => {
                let stmts = arena.get_stmt_slice(body).to_vec();
                for s in stmts {
                    self.check_stmt(arena, s)?;
                }
                let cl_items = arena.get_cleanup_slice(cleanups).to_vec();
                for c in cl_items {
                    match c {
                        CleanupAction::RaiiDtor { var, dtor } => {
                            if self.mode == EvalMode::PotentiallyEvaluated {
                                self.odr_used_vars.insert(var);
                                self.odr_used_decls.insert(dtor);
                            }
                        }
                        CleanupAction::AttrCleanup { var, cleanup_fn } => {
                            if self.mode == EvalMode::PotentiallyEvaluated {
                                self.odr_used_vars.insert(var);
                                self.odr_used_decls.insert(cleanup_fn);
                            }
                        }
                        CleanupAction::UnwindLandingPad { handler } => {
                            self.check_stmt(arena, handler)?;
                        }
                    }
                }
                Ok(())
            }
            CirStmtKind::VarDecl { var, init } => {
                if let Some(init_e) = init {
                    let vty = arena.var(var).ty;
                    let checked = self.check(arena, init_e, vty)?;
                    if self.types.is_flexible_array(vty) {
                        arena.vars[var.0 as usize].ty = arena.expr(checked).ty;
                    }
                    if checked != init_e {
                        arena.stmt_mut(stmt_id).kind = CirStmtKind::VarDecl {
                            var,
                            init: Some(checked),
                        };
                    }
                }
                Ok(())
            }
            CirStmtKind::Expr(e) => {
                let _ = self.synth(arena, e)?;
                Ok(())
            }
            CirStmtKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let c_bool = self.check(arena, cond, CirTypeTable::BOOL)?;
                self.check_stmt(arena, then_branch)?;
                if let Some(eb) = else_branch {
                    self.check_stmt(arena, eb)?;
                }
                if c_bool != cond {
                    arena.stmt_mut(stmt_id).kind = CirStmtKind::If {
                        cond: c_bool,
                        then_branch,
                        else_branch,
                    };
                }
                Ok(())
            }
            CirStmtKind::While {
                cond,
                body,
                is_do_while,
            } => {
                let c_bool = self.check(arena, cond, CirTypeTable::BOOL)?;
                self.check_stmt(arena, body)?;
                if c_bool != cond {
                    arena.stmt_mut(stmt_id).kind = CirStmtKind::While {
                        cond: c_bool,
                        body,
                        is_do_while,
                    };
                }
                Ok(())
            }
            CirStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    self.check_stmt(arena, i)?;
                }
                let new_cond = match cond {
                    Some(c) => Some(self.check(arena, c, CirTypeTable::BOOL)?),
                    None => None,
                };
                if let Some(st) = step {
                    let _ = self.synth(arena, st)?;
                }
                self.check_stmt(arena, body)?;
                if new_cond != cond {
                    arena.stmt_mut(stmt_id).kind = CirStmtKind::For {
                        init,
                        cond: new_cond,
                        step,
                        body,
                    };
                }
                Ok(())
            }
            CirStmtKind::Switch { cond, cases } => {
                let raw_ct = self.synth(arena, cond)?;
                let c_rv = self.ensure_rvalue_mut(arena, cond);
                let prom = self.integer_promote_expr_type(arena, c_rv, raw_ct);
                let c_prom = self.coerce(arena, c_rv, arena.expr(c_rv).ty, prom)?;
                if c_prom != cond {
                    arena.stmt_mut(stmt_id).kind = CirStmtKind::Switch {
                        cond: c_prom,
                        cases,
                    };
                }
                let case_vec = arena.get_switch_cases(cases).to_vec();
                for c in case_vec {
                    let body_stmts = arena.get_stmt_slice(c.body).to_vec();
                    for s in body_stmts {
                        self.check_stmt(arena, s)?;
                    }
                }
                Ok(())
            }
            CirStmtKind::Return(opt_e) => {
                let expected_ret = self.current_return_ty.unwrap_or(CirTypeTable::VOID);
                match (opt_e, self.types.is_void(expected_ret)) {
                    (None, true) => Ok(()),
                    (None, false) => Err(TypeError::VoidReturnValueInNonVoidFunction {
                        expected_ret,
                        span: stmt.span,
                    }),
                    (Some(e), true) => {
                        let et = self.synth(arena, e)?;
                        if !self.types.is_void(et) {
                            return Err(TypeError::InvalidConversion {
                                from: et,
                                to: CirTypeTable::VOID,
                                span: stmt.span,
                            });
                        }
                        Ok(())
                    }
                    (Some(e), false) => {
                        let checked = self.check(arena, e, expected_ret)?;
                        if checked != e {
                            arena.stmt_mut(stmt_id).kind = CirStmtKind::Return(Some(checked));
                        }
                        Ok(())
                    }
                }
            }
            CirStmtKind::TryCatch { try_body, catches } => {
                self.check_stmt(arena, try_body)?;
                let catch_vec = arena.get_catch_clauses(catches).to_vec();
                for c in catch_vec {
                    self.check_stmt(arena, c.body)?;
                }
                Ok(())
            }
            CirStmtKind::Throw(opt_e) => {
                if let Some(e) = opt_e {
                    let _ = self.synth(arena, e)?;
                }
                Ok(())
            }
        }
    }

    /// Typecheck an entire module (all function bodies and global variable initializers).
    pub fn check_module(&mut self, arena: &mut CirArena) -> Result<(), TypeError> {
        let num_decls = arena.decls.len();
        for i in 0..num_decls {
            match arena.decls[i].clone() {
                CirDecl::Function {
                    sig,
                    body: Some(body_id),
                    ..
                } => {
                    let ret_ty = self.types.func_sig(sig).ret_ty;
                    let prev_ret = self.current_return_ty.replace(ret_ty);
                    let res = self.check_stmt(arena, body_id);
                    self.current_return_ty = prev_ret;
                    res?;
                }
                CirDecl::GlobalVar {
                    ty,
                    init: Some(init_id),
                    ..
                } => {
                    let checked = self.check(arena, init_id, ty)?;
                    let resolved_ty = if self.types.is_flexible_array(ty) {
                        arena.expr(checked).ty
                    } else {
                        ty
                    };
                    if let CirDecl::GlobalVar {
                        ty: d_ty,
                        init: d_init,
                        ..
                    } = &mut arena.decls[i]
                    {
                        *d_ty = resolved_ty;
                        *d_init = Some(checked);
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialect::{CirVar, ExecSpace, InitElem, Linkage};
    use crate::types::{BaseSpec, FuncSig, RecordMemberSpec, RecordSpec};

    #[test]
    fn promotions_usual_arith_vector_splat_and_explicit_casts() {
        let mut types = CirTypeTable::default();
        let f32x4 = types.intern_vector(CirTypeTable::F32, 4);
        let mut arena = CirArena::new();
        let span = Span::DUMMY;

        // 1. `u8 + i16` -> integer promotion inserts `IntegralExtend` to `I32` on both!
        let u8_v = arena.uint_lit(200, CirTypeTable::U8, span);
        let i16_v = arena.int_lit(-10, CirTypeTable::I16, span);
        let sum_small = arena.push_untyped_expr(
            CirExprKind::Binary {
                op: BinOp::Add,
                lhs: u8_v,
                rhs: i16_v,
            },
            span,
        );

        let mut tc = TypeChecker::new(&mut types, true);
        let sum_ty = tc.synth(&mut arena, sum_small).unwrap();
        assert_eq!(sum_ty, CirTypeTable::I32);
        let CirExprKind::Binary { lhs, rhs, .. } = arena.expr(sum_small).kind else {
            panic!("expected Binary");
        };
        assert_eq!(
            arena.expr(lhs).kind,
            CirExprKind::Cast {
                kind: CastKind::IntegralExtend,
                src: u8_v,
                target_ty: CirTypeTable::I32,
            }
        );
        assert_eq!(
            arena.expr(rhs).kind,
            CirExprKind::Cast {
                kind: CastKind::IntegralExtend,
                src: i16_v,
                target_ty: CirTypeTable::I32,
            }
        );

        // 2. Vector-scalar broadcast: `v + 2.0f` -> inserts `Cast(VectorSplat, 2.0f, float4)`!
        let v_nm = arena.intern_str("v");
        let v_var = arena.push_var(CirVar {
            name: v_nm,
            ty: f32x4,
            addr_space: AddrSpace::Default,
            is_param: true,
            is_temporary: false,
            align_override: None,
            span,
        });
        let v_ref = arena.push_untyped_expr(CirExprKind::VarRef(v_var), span);
        let two_f = arena.f32_lit(2.0, span);
        let vec_add = arena.push_untyped_expr(
            CirExprKind::Binary {
                op: BinOp::Add,
                lhs: v_ref,
                rhs: two_f,
            },
            span,
        );
        let vec_add_ty = tc.synth(&mut arena, vec_add).unwrap();
        assert_eq!(vec_add_ty, f32x4);
        let CirExprKind::Binary {
            lhs: vl,
            rhs: vr,
            ..
        } = arena.expr(vec_add).kind
        else {
            panic!("expected Binary");
        };
        assert!(matches!(
            arena.expr(vl).kind,
            CirExprKind::Cast {
                kind: CastKind::LValueToRValue,
                ..
            }
        ));
        assert_eq!(
            arena.expr(vr).kind,
            CirExprKind::Cast {
                kind: CastKind::VectorSplat,
                src: two_f,
                target_ty: f32x4,
            }
        );

        // 3. Vector relational comparison `v < 2.0f` -> signed mask vector `i32x4`!
        let v_ref2 = arena.push_untyped_expr(CirExprKind::VarRef(v_var), span);
        let two_f2 = arena.f32_lit(2.0, span);
        let vec_lt = arena.push_untyped_expr(
            CirExprKind::Binary {
                op: BinOp::Lt,
                lhs: v_ref2,
                rhs: two_f2,
            },
            span,
        );
        let mask_ty = tc.synth(&mut arena, vec_lt).unwrap();
        assert_eq!(mask_ty, tc.types.intern_vector(CirTypeTable::I32, 4));
    }

    #[test]
    fn pointer_scaling_ternary_derived_to_base_and_init_list_checking() {
        let mut types = CirTypeTable::default();
        let (base_rid, base_ty) = types
            .register_record(RecordSpec::cxx_class(
                Some("Base"),
                vec![],
                vec![RecordMemberSpec::field("x", CirTypeTable::I32)],
            ))
            .unwrap();
        let (_, derived_ty) = types
            .register_record(RecordSpec::cxx_class(
                Some("Derived"),
                vec![BaseSpec {
                    record: base_rid,
                    is_virtual: false,
                }],
                vec![RecordMemberSpec::field("y", CirTypeTable::F64)],
            ))
            .unwrap();

        let const_base = types.intern_qualified(base_ty, TypeQuals::CONST);
        let const_base_ptr = types.intern_ptr(const_base);
        let derived_ptr = types.intern_ptr(derived_ty);

        let mut arena = CirArena::new();
        let span = Span::DUMMY;

        let bp_nm = arena.intern_str("bp");
        let bp_var = arena.push_var(CirVar {
            name: bp_nm,
            ty: const_base_ptr,
            addr_space: AddrSpace::Default,
            is_param: true,
            is_temporary: false,
            align_override: None,
            span,
        });
        let dp_nm = arena.intern_str("dp");
        let dp_var = arena.push_var(CirVar {
            name: dp_nm,
            ty: derived_ptr,
            addr_space: AddrSpace::Default,
            is_param: true,
            is_temporary: false,
            align_override: None,
            span,
        });

        // Conditional `flag ? dp : bp` -> common type `const Base*` with `DerivedToBase` cast on `dp`!
        let flag = arena.int_lit(1, CirTypeTable::I32, span);
        let dp_ref1 = arena.push_untyped_expr(CirExprKind::VarRef(dp_var), span);
        let bp_ref1 = arena.push_untyped_expr(CirExprKind::VarRef(bp_var), span);
        let sel = arena.push_untyped_expr(
            CirExprKind::Select {
                cond: flag,
                then_expr: dp_ref1,
                else_expr: bp_ref1,
            },
            span,
        );

        let mut tc = TypeChecker::new(&mut types, true);
        let sel_ty = tc.synth(&mut arena, sel).unwrap();
        assert_eq!(sel_ty, const_base_ptr);
        let CirExprKind::Select {
            cond: c_id,
            then_expr: t_id,
            ..
        } = arena.expr(sel).kind
        else {
            panic!("expected Select");
        };
        assert!(matches!(
            arena.expr(c_id).kind,
            CirExprKind::Cast {
                kind: CastKind::ToBool,
                ..
            }
        ));
        assert!(matches!(
            arena.expr(t_id).kind,
            CirExprKind::Cast {
                kind: CastKind::DerivedToBase,
                ..
            }
        ));

        // Pointer difference `dp - dp` -> `I64` (`ptrdiff_t`) with element stride 16.
        assert_eq!(tc.pointer_elem_stride(derived_ptr, span).unwrap(), 16);
        let dp_lhs = arena.push_untyped_expr(CirExprKind::VarRef(dp_var), span);
        let dp_rhs = arena.push_untyped_expr(CirExprKind::VarRef(dp_var), span);
        let ptr_diff = arena.push_untyped_expr(
            CirExprKind::Binary {
                op: BinOp::Sub,
                lhs: dp_lhs,
                rhs: dp_rhs,
            },
            span,
        );
        assert_eq!(tc.synth(&mut arena, ptr_diff).unwrap(), CirTypeTable::I64);

        // Top-down `check` of untyped `{ 1, 2 }` against `double[2]` inserts `IntToFloat` on each element!
        let arr_f64 = tc.types.intern_array(CirTypeTable::F64, Some(2));
        let e0 = arena.int_lit(1, CirTypeTable::I32, span);
        let e1 = arena.int_lit(2, CirTypeTable::I32, span);
        let init_slice = arena.push_init_elems(&[
            InitElem {
                designator: InitDesignator::Positional,
                value: e0,
            },
            InitElem {
                designator: InitDesignator::Positional,
                value: e1,
            },
        ]);
        let init_list = arena.push_untyped_expr(CirExprKind::InitList { elems: init_slice }, span);
        assert!(matches!(
            tc.synth(&mut arena, init_list),
            Err(TypeError::CannotSynthesizeUntypedInitList { .. })
        ));
        let checked_list = tc.check(&mut arena, init_list, arr_f64).unwrap();
        assert_eq!(arena.expr(checked_list).ty, arr_f64);
        let CirExprKind::InitList { elems: new_elems } = arena.expr(checked_list).kind else {
            panic!("expected InitList");
        };
        for item in arena.get_init_elems(new_elems) {
            assert!(matches!(
                arena.expr(item.value).kind,
                CirExprKind::Cast {
                    kind: CastKind::IntToFloat,
                    target_ty: CirTypeTable::F64,
                    ..
                }
            ));
        }
    }

    #[test]
    fn unevaluated_sizeof_alignof_typeof_decltype_never_odr_use_or_emit_nodes() {
        let mut types = CirTypeTable::default();
        let mut arena = CirArena::new();
        let span = Span::DUMMY;

        // Undefined `extern double& undefined_probe(int);`
        let f64_lref = types.intern_ref(CirTypeTable::F64, false);
        let sig = types.intern_func_sig(FuncSig {
            ret_ty: f64_lref,
            params: vec![CirTypeTable::I32],
            is_variadic: false,
        });
        let fn_ty = types.intern(CirType::Func(sig));
        let undef_nm = arena.intern_str("undefined_probe");
        let undef_decl = arena.push_decl(CirDecl::Function {
            name: undef_nm,
            sig,
            func_ty: fn_ty,
            params: vec![],
            body: None,
            exec_space: ExecSpace::Host,
            linkage: Linkage::External,
            span,
        });

        let x_nm = arena.intern_str("x");
        let x_var = arena.push_var(CirVar {
            name: x_nm,
            ty: CirTypeTable::I32,
            addr_space: AddrSpace::Default,
            is_param: false,
            is_temporary: false,
            align_override: None,
            span,
        });

        let callee = arena.push_untyped_expr(CirExprKind::GlobalRef(undef_decl), span);
        let arg = arena.int_lit(7, CirTypeTable::I16, span);
        let args = arena.push_expr_slice(&[arg]);
        let call = arena.push_untyped_expr(CirExprKind::Call { callee, args }, span);

        let x_ref = arena.push_untyped_expr(CirExprKind::VarRef(x_var), span);
        let sizeof_call = arena.push_untyped_expr(CirExprKind::SizeOfExpr(call), span);
        let alignof_call = arena.push_untyped_expr(CirExprKind::AlignOfExpr(call), span);

        let mut tc = TypeChecker::new(&mut types, true);

        // 1. `__typeof__(undefined_probe(7))` == `double` (`F64`) & `decltype(undefined_probe(7))` == `double&`!
        let expr_count_before = arena.exprs.len();
        assert_eq!(tc.typeof_expr(&arena, call).unwrap(), CirTypeTable::F64);
        assert_eq!(tc.decltype_expr(&arena, call, false).unwrap(), f64_lref);
        // `decltype(x)` == `int`, whereas `decltype((x))` == `int&`!
        assert_eq!(
            tc.decltype_expr(&arena, x_ref, false).unwrap(),
            CirTypeTable::I32
        );
        let i32_lref = tc.types.intern_ref(CirTypeTable::I32, false);
        assert_eq!(tc.decltype_expr(&arena, x_ref, true).unwrap(), i32_lref);
        assert_eq!(arena.exprs.len(), expr_count_before);

        // 2. `sizeof(undefined_probe(7))` and `alignof(undefined_probe(7))` synthesize `U64`
        //    with ZERO nodes emitted and ZERO ODR-use on `undef_decl` or `x_var`!
        assert_eq!(tc.synth(&mut arena, sizeof_call).unwrap(), CirTypeTable::U64);
        assert_eq!(tc.synth(&mut arena, alignof_call).unwrap(), CirTypeTable::U64);
        assert_eq!(arena.exprs.len(), expr_count_before);
        assert!(!tc.is_decl_odr_used(undef_decl));
        assert!(!tc.is_var_odr_used(x_var));
    }
}
