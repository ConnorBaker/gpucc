//! Dissolve wide scalars at the typed CIR boundary, not in the source
//! parser. The native MIR has scalar registers up to 64 bits, V128, and
//! aggregate transport. Use two INTEGER eightbytes for TImode, and one
//! vector register for the AAPCS64 TFmode soft-float calling convention.
//! Static data retains the original C type and exact CirConstEval bits.
use super::*;

fn wide(t: &Types, ty: Ty) -> bool {
    ty.is_known()
        && matches!(
            t.unqualified(ty),
            Types::I128 | Types::U128 | Types::F128 | Types::F80_X87
        )
}

pub(super) fn needed(t: &Types, a: &CirArena) -> bool {
    a.vars.iter().any(|v| wide(t, v.ty))
        || a.exprs.iter().any(|e| wide(t, e.ty))
        || a.decls
            .iter()
            .any(|d| matches!(d,CirDecl::Function{sig,..} if wide(t,t.func_sig(*sig).ret_ty)))
}

pub(super) fn lower(types: &mut Types, arena: &mut CirArena) -> Result<()> {
    let mut word_pair = RecordSpec::c_struct(
        None,
        vec![
            RecordMemberSpec::field("lo", Types::U64),
            RecordMemberSpec::field("hi", Types::U64),
        ],
    );
    word_pair.align = Some(AlignSpec::GnuAligned(16));
    let (record, pair) = types
        .register_record(word_pair)
        .map_err(|e| e.to_string())?;
    let bits = types.intern_vector(Types::U64, 2);
    let mut pass = Wide {
        types,
        record,
        pair,
        bits,
        error: None,
    };
    // Normalize updates first so the single-evaluation guarantee is shared
    // with all other scalar and bitfield operations.
    for i in 0..arena.decls.len() {
        if let CirDecl::Function {
            body: Some(body), ..
        } = *arena.decl(DeclId(i as u32))
        {
            let body = DesugarCompoundOpPass::new(pass.types).run_stmt(arena, body);
            let body = ConstFoldPass::new(pass.types).fold_stmt(arena, body);
            let body = pass.fold_stmt(arena, body);
            if let CirDecl::Function { body: slot, .. } = &mut arena.decls[i] {
                *slot = Some(body);
            }
        }
    }
    if let Some(error) = pass.error {
        return Err(error);
    }
    for var in &mut arena.vars {
        var.ty = pass.storage(var.ty);
    }
    for d in &mut arena.decls {
        if let CirDecl::Function { sig, func_ty, .. } = d {
            let mut f = pass.types.func_sig(*sig).clone();
            f.ret_ty = pass.storage(f.ret_ty);
            for ty in &mut f.params {
                *ty = pass.storage(*ty);
            }
            (*sig, *func_ty) = pass.types.intern_func(f);
        }
    }
    Ok(())
}

struct Wide<'a> {
    types: &'a mut Types,
    record: RecordId,
    pair: Ty,
    bits: Ty,
    error: Option<String>,
}
struct Emit<'a> {
    a: &'a mut CirArena,
    span: Span,
    record: RecordId,
    pair: Ty,
}
impl Emit<'_> {
    fn node(&mut self, kind: E, ty: Ty) -> ExprId {
        self.a.push_expr(CirExpr {
            kind,
            ty,
            span: self.span,
            value_cat: ValueCat::PRValue,
        })
    }
    fn lit(&mut self, x: u64) -> ExprId {
        self.a.uint_lit(x.into(), Types::U64, self.span)
    }
    fn cast(&mut self, src: ExprId, target_ty: Ty) -> ExprId {
        let from = self.a.expr(src).ty;
        if from == target_ty {
            return src;
        }
        let kind = if target_ty == Types::BOOL {
            CastKind::ToBool
        } else if matches!(from, Types::U64 | Types::I64) {
            CastKind::IntegralTrunc
        } else {
            CastKind::IntegralExtend
        };
        self.node(
            E::Cast {
                kind,
                src,
                target_ty,
            },
            target_ty,
        )
    }
    fn op(&mut self, op: Op, lhs: ExprId, rhs: ExprId) -> ExprId {
        let ty = if op.is_comparison() {
            Types::I32
        } else {
            self.a.expr(lhs).ty
        };
        self.node(E::Binary { op, lhs, rhs }, ty)
    }
    fn make(&mut self, lo: ExprId, hi: ExprId, ty: Ty) -> ExprId {
        let elems = self.a.push_init_elems(&[lo, hi].map(|value| InitElem {
            designator: InitDesignator::Positional,
            value,
        }));
        self.node(E::InitList { elems }, ty)
    }
    fn temp(&mut self, ty: Ty) -> (VarId, ExprId) {
        let tmp = self.a.fresh_temp_var("wide", ty, self.span);
        let read = self.a.push_expr(CirExpr {
            kind: E::VarRef(tmp),
            ty,
            span: self.span,
            value_cat: ValueCat::LValue,
        });
        (tmp, read)
    }
    fn save(&mut self, tmp_var: VarId, init: ExprId, body: ExprId) -> ExprId {
        self.node(
            E::LetTmp {
                tmp_var,
                init,
                body,
            },
            self.a.expr(body).ty,
        )
    }
    fn parts(&mut self, base: ExprId) -> [ExprId; 2] {
        [0, 1].map(|field_idx| {
            self.node(
                E::MemberAccess {
                    base,
                    record: self.record,
                    field_idx,
                    is_arrow: false,
                },
                Types::U64,
            )
        })
    }
    fn helper(&mut self, name: &str, args: &[ExprId], ty: Ty) -> ExprId {
        let args = self.a.push_expr_slice(args);
        let name = self.a.intern_str(name);
        self.node(E::Builtin(BuiltinId::Custom(name), args), ty)
    }
    fn select(&mut self, cond: ExprId, then_expr: ExprId, else_expr: ExprId) -> ExprId {
        self.node(
            E::Select {
                cond,
                then_expr,
                else_expr,
            },
            self.a.expr(then_expr).ty,
        )
    }
    fn widen(&mut self, id: ExprId, signed: bool) -> ExprId {
        let (tmp, v) = self.temp(Types::U64);
        let x = self.cast(id, Types::U64);
        let hi = if signed {
            let s = self.cast(v, Types::I64);
            let n = self.lit(63);
            let r = self.op(Op::Shr, s, n);
            self.cast(r, Types::U64)
        } else {
            self.lit(0)
        };
        let body = self.make(v, hi, self.pair);
        self.save(tmp, x, body)
    }
    fn narrow(&mut self, id: ExprId, ty: Ty) -> ExprId {
        let (tmp, v) = self.temp(self.pair);
        let [lo, hi] = self.parts(v);
        let bits = if ty == Types::BOOL {
            self.op(Op::BitOr, lo, hi)
        } else {
            lo
        };
        let body = self.cast(bits, ty);
        self.save(tmp, id, body)
    }
    fn integer(
        &mut self,
        op: Op,
        lhs: ExprId,
        rhs: ExprId,
        signed: bool,
        ret: Ty,
    ) -> Result<ExprId> {
        use Op::*;
        let (l, x) = self.temp(self.pair);
        let shift = matches!(op, Shl | Shr);
        let (r, y) = self.temp(if shift { Types::U64 } else { self.pair });
        let [a, b] = self.parts(x);
        let [c, d] = if shift { [y, y] } else { self.parts(y) };
        let body = match op {
            Add | Sub => {
                let lo = self.op(op, a, c);
                let carry = if op == Add {
                    self.op(Lt, lo, a)
                } else {
                    self.op(Lt, a, c)
                };
                let carry = self.cast(carry, Types::U64);
                let high = self.op(op, b, d);
                let hi = self.op(op, high, carry);
                self.make(lo, hi, self.pair)
            }
            BitAnd | BitOr | BitXor => {
                let lo = self.op(op, a, c);
                let hi = self.op(op, b, d);
                self.make(lo, hi, self.pair)
            }
            Eq | Ne | Lt | Le | Gt | Ge => {
                let equal = self.op(Eq, b, d);
                let low = self.op(op, a, c);
                let b = if signed { self.cast(b, Types::I64) } else { b };
                let d = if signed { self.cast(d, Types::I64) } else { d };
                let high = self.op(op, b, d);
                self.select(equal, low, high)
            }
            Shl | Shr => {
                let zero = self.lit(0);
                let bits = self.lit(64);
                let small = self.op(Lt, c, bits);
                let k = self.op(Sub, c, bits);
                let rest = self.op(Sub, bits, c);
                let nonzero = self.op(Ne, c, zero);
                let upper = if signed && op == Shr {
                    self.cast(b, Types::I64)
                } else {
                    b
                };
                let bottom = self.op(op, a, c);
                let top = self.op(op, upper, c);
                let (lo, hi) = if op == Shl {
                    let bridge = self.op(Shr, a, rest);
                    let bridge = self.select(nonzero, bridge, zero);
                    let high = self.op(BitOr, top, bridge);
                    let large = self.op(Shl, a, k);
                    (
                        self.select(small, bottom, zero),
                        self.select(small, high, large),
                    )
                } else {
                    let bridge = self.op(Shl, b, rest);
                    let bridge = self.select(nonzero, bridge, zero);
                    let low = self.op(BitOr, bottom, bridge);
                    let large = self.op(Shr, upper, k);
                    let large = self.cast(large, Types::U64);
                    let last = self.lit(63);
                    let sign = self.op(Shr, upper, last);
                    (
                        self.select(small, low, large),
                        self.select(small, top, sign),
                    )
                };
                let hi = self.cast(hi, Types::U64);
                self.make(lo, hi, self.pair)
            }
            Mul => {
                // 32x32 partial products, with the carry formed before the
                // middle limbs are shifted out of the low word.
                let mask = self.lit(u32::MAX.into());
                let n = self.lit(32);
                let a0 = self.op(BitAnd, a, mask);
                let a1 = self.op(Shr, a, n);
                let c0 = self.op(BitAnd, c, mask);
                let c1 = self.op(Shr, c, n);
                let p = self.op(Mul, a0, c0);
                let carry = self.op(Shr, p, n);
                let q = self.op(Mul, a1, c0);
                let q = self.op(Add, q, carry);
                let mid = self.op(BitAnd, q, mask);
                let qhi = self.op(Shr, q, n);
                let u = self.op(Mul, a0, c1);
                let u = self.op(Add, u, mid);
                let uhi = self.op(Shr, u, n);
                let top = self.op(Mul, a1, c1);
                let top = self.op(Add, top, qhi);
                let top = self.op(Add, top, uhi);
                let ad = self.op(Mul, a, d);
                let bc = self.op(Mul, b, c);
                let cross = self.op(Add, ad, bc);
                let hi = self.op(Add, top, cross);
                let lo = self.op(Mul, a, c);
                self.make(lo, hi, self.pair)
            }
            Div | Rem => {
                let sym = match (op == Div, signed) {
                    (true, true) => "__divti3",
                    (true, false) => "__udivti3",
                    (false, true) => "__modti3",
                    (false, false) => "__umodti3",
                };
                let name = self.a.intern_str(sym);
                // Use a typed function call for the pair ABI (not scalar Builtin).
                let d = self
                    .a
                    .decls
                    .iter()
                    .position(|d| matches!(d,CirDecl::Function{name:n,..} if *n==name))
                    .ok_or("missing TI runtime declaration")?;
                let func = DeclId(d as u32);
                let CirDecl::Function { func_ty, .. } = *self.a.decl(func) else {
                    unreachable!()
                };
                let callee = self.node(E::GlobalRef(func), func_ty);
                let args = self.a.push_expr_slice(&[x, y]);
                self.node(E::Call { callee, args }, self.pair)
            }
            _ => return Err(format!("invalid TI operator {op:?}")),
        };
        let body = self.save(r, rhs, body);
        let body = self.save(l, lhs, body);
        Ok(self.cast(body, ret))
    }
}

impl Wide<'_> {
    fn storage(&self, ty: Ty) -> Ty {
        match self.types.unqualified(ty) {
            Types::I128 | Types::U128 => self.pair,
            Types::F128 | Types::F80_X87 => self.bits,
            _ => ty,
        }
    }
    fn lower_expr(&mut self, a: &mut CirArena, id: ExprId) -> Result<ExprId> {
        let e = a.expr(id);
        let ty = self.types.unqualified(e.ty);
        let src = match e.kind {
            E::Cast { src, .. } | E::Unary { operand: src, .. } | E::Binary { lhs: src, .. } => {
                Some(a.expr(src).ty)
            }
            _ => None,
        };
        let wide_in = src.is_some_and(|t| wide(self.types, t));
        if !wide_in && !wide(self.types, ty) {
            return Ok(walk_fold_expr(self, a, id));
        }
        let rebuilt = walk_fold_expr(self, a, id);
        let kind = a.expr(rebuilt).kind;
        let storage = self.storage(ty);
        let mut out = Emit {
            a,
            span: e.span,
            record: self.record,
            pair: self.pair,
        };
        let from = src.map(|t| self.types.unqualified(t)).unwrap_or(ty);
        let signed = from == Types::I128;
        let ret = match kind {
            E::IntLit(raw) | E::FloatLit(raw) => {
                let lo = out.lit(raw as u64);
                let hi = out.lit((raw >> 64) as u64);
                out.make(lo, hi, storage)
            }
            E::Cast { src, .. } if self.storage(from) == storage => src,
            E::Cast { src, .. } if storage == Types::VOID => out.cast(src, storage),
            E::Cast { src, .. }
                if storage == self.pair && self.types.is_integral_or_unscoped_enum(from) =>
            {
                out.widen(
                    src,
                    matches!(self.types.get(from), T::Int { signed: true, .. }),
                )
            }
            E::Cast { src, .. }
                if self.storage(from) == self.pair
                    && self.types.is_integral_or_unscoped_enum(ty) =>
            {
                out.narrow(src, ty)
            }
            E::Binary { op, lhs, rhs } if self.storage(from) == self.pair && op != Op::Comma => {
                if matches!(op, Op::Div | Op::Rem) {
                    let sym = match (op == Op::Div, signed) {
                        (true, true) => "__divti3",
                        (true, false) => "__udivti3",
                        (false, true) => "__modti3",
                        (false, false) => "__umodti3",
                    };
                    let name = out.a.intern_str(sym);
                    if !out
                        .a
                        .decls
                        .iter()
                        .any(|d| matches!(d,CirDecl::Function{name:n,..}if *n==name))
                    {
                        let (sig, func_ty) = self.types.intern_func(FuncSig {
                            ret_ty: self.pair,
                            params: vec![self.pair; 2],
                            is_variadic: false,
                        });
                        out.a.push_decl(CirDecl::Function {
                            name,
                            sig,
                            func_ty,
                            params: vec![],
                            body: None,
                            exec_space: ExecSpace::Host,
                            linkage: Linkage::External,
                            span: e.span,
                        });
                    }
                }
                let rhs = if matches!(op, Op::Shl | Op::Shr) {
                    if out.a.expr(rhs).ty == self.pair {
                        out.narrow(rhs, Types::U64)
                    } else {
                        out.cast(rhs, Types::U64)
                    }
                } else {
                    rhs
                };
                out.integer(op, lhs, rhs, signed, storage)?
            }
            E::Unary {
                op: op @ (U::Neg | U::BitNot),
                operand,
            } if storage == self.pair => {
                let x = out.lit(if op == U::Neg { 0 } else { u64::MAX });
                let pair = out.make(x, x, self.pair);
                out.integer(
                    if op == U::Neg { Op::Sub } else { Op::BitXor },
                    pair,
                    operand,
                    signed,
                    storage,
                )?
            }
            E::Unary {
                op: U::Plus,
                operand,
            } => operand,
            E::Binary { op, lhs, rhs } if from == Types::F80_X87 && op != Op::Comma => {
                let name = match op {
                    Op::Add => "add",
                    Op::Sub => "sub",
                    Op::Mul => "mul",
                    Op::Div => "div",
                    Op::Eq => "eq",
                    Op::Ne => "ne",
                    Op::Gt => "gt",
                    Op::Lt => "lt",
                    Op::Ge => "ge",
                    Op::Le => "le",
                    _ => return Err("invalid x87 operation".into()),
                };
                out.helper(&x87::operation(name), &[lhs, rhs], storage)
            }
            E::Unary {
                op: U::Neg,
                operand,
            } if ty == Types::F80_X87 => out.helper(&x87::operation("neg"), &[operand], storage),
            E::Cast { src, .. } if ty == Types::F80_X87 => match from {
                Types::F32 => out.helper(&x87::operation("from_f32"), &[src], storage),
                Types::F64 => out.helper(&x87::operation("from_f64"), &[src], storage),
                Types::U64 => {
                    let (tmp, v) = out.temp(from);
                    let one = out.lit(1);
                    let high = out.op(Op::Shr, v, one);
                    let low = out.op(Op::BitAnd, v, one);
                    let body = out.helper(&x87::operation("from_u64"), &[high, low], storage);
                    out.save(tmp, src, body)
                }
                _ if self.types.is_integer(from) => {
                    let v = out.cast(src, Types::I64);
                    out.helper(&x87::operation("from_int"), &[v], storage)
                }
                _ => return Err("unsupported x87 cast".into()),
            },
            E::Cast { src, .. } if from == Types::F80_X87 => match ty {
                Types::F32 => out.helper(&x87::operation("to_f32"), &[src], ty),
                Types::F64 => out.helper(&x87::operation("to_f64"), &[src], ty),
                Types::BOOL => {
                    let z = out.lit(0);
                    let zero = out.make(z, z, self.bits);
                    let test = out.helper(&x87::operation("ne"), &[src, zero], Types::I32);
                    out.cast(test, ty)
                }
                _ if self.types.is_integer(ty) => {
                    let val = out.helper(&x87::operation("to_int"), &[src], Types::I64);
                    out.cast(val, ty)
                }
                _ => return Err("unsupported x87 destination".into()),
            },
            E::Binary { op, lhs, rhs } if from == Types::F128 && op != Op::Comma => {
                let name = match op {
                    Op::Add => "__addtf3",
                    Op::Sub => "__subtf3",
                    Op::Mul => "__multf3",
                    Op::Div => "__divtf3",
                    Op::Eq => "__eqtf2",
                    Op::Ne => "__netf2",
                    Op::Gt => "__gttf2",
                    Op::Lt => "__lttf2",
                    Op::Ge => "__getf2",
                    Op::Le => "__letf2",
                    _ => return Err("invalid binary128 operation".into()),
                };
                let r = out.helper(name, &[lhs, rhs], storage);
                if op.is_comparison() {
                    let zero = out.a.int_lit(0, Types::I32, e.span);
                    out.op(op, r, zero)
                } else {
                    r
                }
            }
            E::Unary {
                op: U::Neg,
                operand,
            } if ty == Types::F128 => out.helper("__negtf2", &[operand], storage),
            E::Cast { src, .. } if ty == Types::F128 => {
                let (sym, via) = match from {
                    Types::F32 => ("__extendsftf2", from),
                    Types::F64 => ("__extenddftf2", from),
                    Types::U64 => ("__floatunditf", from),
                    Types::I64 => ("__floatditf", from),
                    Types::U32 => ("__floatunsitf", from),
                    _ if self.types.is_integer(from) => ("__floatsitf", Types::I32),
                    _ => return Err("invalid binary128 source".into()),
                };
                let v = out.cast(src, via);
                out.helper(sym, &[v], storage)
            }
            E::Cast { src, .. } if from == Types::F128 => {
                if ty == Types::BOOL {
                    let z = out.lit(0);
                    let zero = out.make(z, z, self.bits);
                    let test = out.helper("__netf2", &[src, zero], Types::I32);
                    out.cast(test, ty)
                } else {
                    let (sym, via) = match ty {
                        Types::F32 => ("__trunctfsf2", ty),
                        Types::F64 => ("__trunctfdf2", ty),
                        Types::U64 => ("__fixunstfdi", ty),
                        Types::I64 => ("__fixtfdi", ty),
                        Types::U32 => ("__fixunstfsi", ty),
                        _ if self.types.is_integer(ty) => ("__fixtfsi", Types::I32),
                        _ => return Err("invalid binary128 destination".into()),
                    };
                    let v = out.helper(sym, &[src], via);
                    out.cast(v, ty)
                }
            }
            E::Cast { .. }
            | E::Binary {
                op:
                    Op::Add
                    | Op::Mul
                    | Op::Div
                    | Op::Sub
                    | Op::Eq
                    | Op::Ne
                    | Op::Lt
                    | Op::Gt
                    | Op::Le
                    | Op::Ge,
                ..
            }
            | E::Unary { op: U::Neg, .. } => {
                return Err("unsupported extended-precision operation".into());
            }
            _ => out.a.push_expr(CirExpr {
                kind,
                ty: storage,
                ..e
            }),
        };
        Ok(ret)
    }
}
impl CirFolder for Wide<'_> {
    fn fold_expr(&mut self, a: &mut CirArena, id: ExprId) -> ExprId {
        match self.lower_expr(a, id) {
            Ok(e) => e,
            Err(err) => {
                self.error.get_or_insert(err);
                id
            }
        }
    }
}
