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
    a.vars.iter().any(|v| wide(t, v.ty) || x87::wrapper(t, v.ty))
        || a.exprs.iter().any(|e| wide(t, e.ty) || x87::wrapper(t, e.ty))
        || a.decls
            .iter()
            .any(|d| matches!(d,CirDecl::Function{sig,..} if wide(t,t.func_sig(*sig).ret_ty) || x87::wrapper(t,t.func_sig(*sig).ret_ty)))
}

pub(super) fn lower(types: &mut Types, arena: &mut CirArena) -> Result<()> {
    let mut word_pair = RecordSpec::c_struct(
        None,
        vec![
            RecordMemberSpec::field("lo", Types::U64),
            RecordMemberSpec::field("hi", Types::U64),
        ],
    );
    // AAPCS64 B.6 drops record-wide over-alignment for argument copies.
    // TImode, unlike {u64,u64} aligned(16), *always* starts at an even GPR.
    if let RecordMemberSpec::Field { align, .. } = &mut word_pair.members[0] {
        *align = Some(AlignSpec::GnuAligned(16));
    }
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
            f.ret_ty = pass.abi_type(f.ret_ty);
            for ty in &mut f.params {
                *ty = pass.abi_type(*ty);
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
                // Mask each limb count, even in an unselected branch. A
                // 64-bit shift by 64 must not enter a folded/speculated op.
                let mask = self.lit(63);
                let k = self.op(BitAnd, c, mask);
                let rest = self.op(Sub, bits, k);
                let rest = self.op(BitAnd, rest, mask);
                let nonzero = self.op(Ne, c, zero);
                let upper = if signed && op == Shr {
                    self.cast(b, Types::I64)
                } else {
                    b
                };
                let bottom = self.op(op, a, k);
                let top = self.op(op, upper, k);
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
                    let sign = if signed {
                        self.op(Shr, upper, last)
                    } else {
                        zero
                    };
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
    fn abi_type(&self, ty: Ty) -> Ty {
        if x87::wrapper(self.types, ty) {
            self.bits
        } else {
            self.storage(ty)
        }
    }
    // Only dissolve X87/X87UP records at a call boundary. Their original
    // storage, field offsets and object identity survive inside the function.
    fn record_bits(&mut self, a: &mut CirArena, value: ExprId, span: Span) -> ExprId {
        let ty = a.expr(value).ty;
        let mut out = Emit {
            a,
            span,
            record: self.record,
            pair: self.pair,
        };
        let (tmp, operand) = out.temp(ty);
        let ptr = out.node(
            E::Unary {
                op: U::AddrOf,
                operand,
            },
            self.types.intern_ptr(self.bits),
        );
        let bits = out.node(
            E::Unary {
                op: U::Deref,
                operand: ptr,
            },
            self.bits,
        );
        out.save(tmp, value, bits)
    }
    // TI helpers return or consume two INTEGER eightbytes. A scalar Custom
    // builtin would pass the address of that pair instead of its contents.
    fn runtime(
        &mut self,
        a: &mut CirArena,
        sym: &str,
        args: &[ExprId],
        ret_ty: Ty,
        span: Span,
    ) -> ExprId {
        let name = a.intern_str(sym);
        let (sig, func_ty) = self.types.intern_func(FuncSig {
            ret_ty,
            params: args.iter().map(|&id| a.expr(id).ty).collect(),
            is_variadic: false,
        });
        let decl = a
            .decls
            .iter()
            .position(
                |d| matches!(d, CirDecl::Function {name:n, sig:s,..} if *n == name && *s == sig),
            )
            .map(|i| DeclId(i as u32))
            .unwrap_or_else(|| {
                a.push_decl(CirDecl::Function {
                    name,
                    sig,
                    func_ty,
                    params: vec![],
                    body: None,
                    exec_space: ExecSpace::Host,
                    linkage: Linkage::External,
                    span,
                })
            });
        let mut out = Emit {
            a,
            span,
            record: self.record,
            pair: self.pair,
        };
        let callee = out.node(E::GlobalRef(decl), func_ty);
        let args = out.a.push_expr_slice(args);
        out.node(E::Call { callee, args }, ret_ty)
    }
    // Static data uses its source type. For a *local* aggregate keep exactly
    // the original record layout (including padding/bitfields), initializing
    // wide members via their lowered places rather than feeding a two-limb
    // InitList to a scalar initializer. Nested lists are handled bottom-up.
    fn aggregate_init(&mut self, a: &mut CirArena, e: CirExpr, elems: InitElemSlice) -> ExprId {
        let mut rest = vec![];
        let mut stores = vec![];
        let mut out = Emit {
            a,
            span: e.span,
            record: self.record,
            pair: self.pair,
        };
        let mut tmp = None;
        for n in elems.start..elems.start + elems.len {
            let item = out.a.init_elems[n as usize];
            let ty = match (
                *self.types.get(self.types.unqualified(e.ty)),
                item.designator,
            ) {
                (T::Record(r), InitDesignator::Field(i)) => {
                    self.types.record_layout(r).unwrap().fields[i as usize].ty
                }
                (T::Array { elem, .. }, InitDesignator::ArrayIndex(_)) => elem,
                _ => {
                    rest.push(item);
                    continue;
                }
            };
            if !wide(self.types, ty) {
                rest.push(item);
                continue;
            }
            let (_, base) = *tmp.get_or_insert_with(|| out.temp(e.ty));
            let kind = match item.designator {
                InitDesignator::Field(field_idx) => E::MemberAccess {
                    base,
                    record: self.types.as_record_id(e.ty).unwrap(),
                    field_idx,
                    is_arrow: false,
                },
                InitDesignator::ArrayIndex(i) => E::Subscript {
                    base,
                    index: out.lit(i),
                },
                _ => unreachable!(),
            };
            let ty = self.storage(ty);
            let lhs = out.a.push_expr(CirExpr {
                kind,
                ty,
                span: e.span,
                value_cat: ValueCat::LValue,
            });
            let store = out.node(
                E::Assign {
                    op: AssignOp::Assign,
                    lhs,
                    rhs: item.value,
                },
                ty,
            );
            stores.push(out.a.push_stmt(S::Expr(store), e.span));
        }
        let Some((tmp_var, result)) = tmp else {
            return out.a.push_expr(e);
        };
        let elems = out.a.push_init_elems(&rest);
        let init = out.node(E::InitList { elems }, e.ty);
        let body = out.a.push_stmt_slice(&stores);
        let body = out.a.push_stmt(
            S::Scope {
                body,
                cleanups: CleanupSlice::EMPTY,
            },
            e.span,
        );
        let body = out.node(
            E::StmtExpr {
                body,
                result: Some(result),
            },
            e.ty,
        );
        out.save(tmp_var, init, body)
    }
    // Preserve x87 call-site information through MIR, including indirect
    // calls and unnamed arguments. A V128 alone cannot distinguish an
    // 80-bit memory argument from a real vector occupying an XMM register.
    fn call_arguments(&mut self, a: &mut CirArena, args: ExprSlice, span: Span) -> ExprSlice {
        let mut values = a.get_expr_slice(args).to_vec();
        for arg in &mut values {
            let ty = self.types.unqualified(a.expr(*arg).ty);
            *arg = self.fold_expr(a, *arg);
            let wrapper = x87::wrapper(self.types, ty);
            if wrapper {
                *arg = self.record_bits(a, *arg, span);
            }
            if ty == Types::F80_X87 || wrapper {
                *arg = self.x87_marker(a, "arg", *arg, span);
            }
        }
        a.push_expr_slice(&values)
    }
    fn call_result(&self, a: &mut CirArena, id: ExprId, ty: Ty, span: Span) -> ExprId {
        if x87::wrapper(self.types, ty) {
            Emit {
                a,
                span,
                record: self.record,
                pair: self.pair,
            }
            .helper(&x87::operation("record"), &[id], ty)
        } else if ty == Types::F80_X87 {
            self.x87_marker(a, "result", id, span)
        } else {
            id
        }
    }
    fn x87_marker(&self, a: &mut CirArena, op: &str, id: ExprId, span: Span) -> ExprId {
        Emit {
            a,
            span,
            record: self.record,
            pair: self.pair,
        }
        .helper(&x87::operation(op), &[id], self.bits)
    }
    fn lower_expr(&mut self, a: &mut CirArena, id: ExprId) -> Result<ExprId> {
        let e = a.expr(id);
        let ty = self.types.unqualified(e.ty);
        if let E::InitList { .. } = e.kind
            && !wide(self.types, ty)
        {
            let id = walk_fold_expr(self, a, id);
            let e = a.expr(id);
            if let E::InitList { elems } = e.kind
                && a.get_init_elems(elems).iter().any(
                    |elem| matches!(a.expr(elem.value).ty, t if t == self.pair || t == self.bits),
                )
            {
                return Ok(self.aggregate_init(a, e, elems));
            }
            return Ok(id);
        }
        // A function pointer carries its own ABI signature. Rewriting just
        // declarations covers direct calls but not indirect ones.
        if let E::Call { callee, args } = e.kind {
            let rewritten = self.fold_expr(a, callee);
            let mut callee = a.expr(rewritten);
            if let T::Ptr {
                pointee,
                quals,
                addr_space,
            } = *self.types.get(self.types.unqualified(callee.ty))
                && let T::Func(sig) = *self.types.get(self.types.unqualified(pointee))
            {
                let mut sig = self.types.func_sig(sig).clone();
                sig.ret_ty = self.abi_type(sig.ret_ty);
                for p in &mut sig.params {
                    *p = self.abi_type(*p);
                }
                let pointee = self.types.intern_func(sig).1;
                callee.ty = self.types.intern_ptr_ext(pointee, addr_space, quals);
            }
            let callee = a.push_expr(callee);
            let args = self.call_arguments(a, args, e.span);
            let expr = a.push_expr(CirExpr {
                kind: E::Call { callee, args },
                ty: self.abi_type(ty),
                ..e
            });
            return Ok(self.call_result(a, expr, ty, e.span));
        }
        // These library builtins also use the platform long double ABI.
        if let E::Builtin(BuiltinId::Custom(name), args) = e.kind
            && ty == Types::F80_X87
        {
            let args = self.call_arguments(a, args, e.span);
            let expr = a.push_expr(CirExpr {
                kind: E::Builtin(BuiltinId::Custom(name), args),
                ty: self.bits,
                ..e
            });
            return Ok(self.call_result(a, expr, ty, e.span));
        }
        // Integer promotions do not convert the RHS of a shift to the
        // type of its LHS. A TI count must never reach MIR as an address.
        if let E::Binary {
            op: op @ (Op::Shl | Op::Shr),
            lhs,
            rhs,
        } = e.kind
            && !wide(self.types, ty)
            && self.storage(a.expr(rhs).ty) == self.pair
        {
            let lhs = self.fold_expr(a, lhs);
            let rhs = self.fold_expr(a, rhs);
            let mut out = Emit {
                a,
                span: e.span,
                record: self.record,
                pair: self.pair,
            };
            let rhs = out.narrow(rhs, Types::U64);
            return Ok(out.node(E::Binary { op, lhs, rhs }, ty));
        }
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
            E::CompoundLiteral { init, .. } => out.a.push_expr(CirExpr {
                kind: E::CompoundLiteral { ty: storage, init },
                ty: storage,
                ..e
            }),
            E::IntLit(raw) | E::FloatLit(raw) => {
                let lo = out.lit(raw as u64);
                let hi = out.lit((raw >> 64) as u64);
                out.make(lo, hi, storage)
            }
            E::Cast { src, .. } if from == ty => src,
            E::Cast { src, .. } if self.storage(from) == self.pair && storage == self.pair => src,
            E::Cast { src, .. }
                if self.types.is_float(ty) && self.storage(from) == self.pair
                    || self.types.is_float(from) && storage == self.pair
                    || matches!(
                        (from, ty),
                        (Types::F80_X87, Types::F128) | (Types::F128, Types::F80_X87)
                    ) =>
            {
                let name = match (from, ty) {
                    (Types::F80_X87, Types::F128) => "__extendxftf2",
                    (Types::F128, Types::F80_X87) => "__trunctfxf2",
                    (Types::I128, Types::F32) => "__floattisf",
                    (Types::I128, Types::F64) => "__floattidf",
                    (Types::I128, Types::F80_X87) => "__floattixf",
                    (Types::I128, Types::F128) => "__floattitf",
                    (Types::U128, Types::F32) => "__floatuntisf",
                    (Types::U128, Types::F64) => "__floatuntidf",
                    (Types::U128, Types::F80_X87) => "__floatuntixf",
                    (Types::U128, Types::F128) => "__floatuntitf",
                    (Types::F32, Types::I128) => "__fixsfti",
                    (Types::F64, Types::I128) => "__fixdfti",
                    (Types::F80_X87, Types::I128) => "__fixxfti",
                    (Types::F128, Types::I128) => "__fixtfti",
                    (Types::F32, Types::U128) => "__fixunssfti",
                    (Types::F64, Types::U128) => "__fixunsdfti",
                    (Types::F80_X87, Types::U128) => "__fixunsxfti",
                    (Types::F128, Types::U128) => "__fixunstfti",
                    _ => return Err("unsupported wide scalar conversion".into()),
                };
                let arg = if from == Types::F80_X87 {
                    self.x87_marker(out.a, "arg", src, e.span)
                } else {
                    src
                };
                let call = self.runtime(out.a, name, &[arg], storage, e.span);
                self.call_result(out.a, call, ty, e.span)
            }
            E::Cast { src, .. } if storage == Types::VOID => out.cast(src, storage),
            E::Cast { src, .. } if self.types.is_pointer(from) && storage == self.pair => {
                out.widen(src, false)
            }
            E::Cast { src, .. } if self.types.is_pointer(ty) && self.storage(from) == self.pair => {
                out.narrow(src, ty)
            }
            E::Cast { src, .. }
                if storage == self.pair && self.types.is_integral_or_unscoped_enum(from) =>
            {
                out.widen(
                    src,
                    matches!(
                        self.types.get(match *self.types.get(from) {
                            T::Enum(e) => self.types.enum_def(e).underlying_ty,
                            _ => from,
                        }),
                        T::Int { signed: true, .. }
                    ),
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
                    let name = match (op == Op::Div, signed) {
                        (true, true) => "__divti3",
                        (true, false) => "__udivti3",
                        (false, true) => "__modti3",
                        (false, false) => "__umodti3",
                    };
                    return Ok(self.runtime(out.a, name, &[lhs, rhs], storage, e.span));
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
            } if matches!(ty, Types::F80_X87 | Types::F128) => {
                // Negation changes only the sign bit. Do not load signaling
                // NaNs or unsupported x87 encodings into the FPU.
                let lo = out.lit(0);
                let hi = out.lit(if ty == Types::F80_X87 {
                    1 << 15
                } else {
                    1 << 63
                });
                let sign = out.make(lo, hi, storage);
                out.op(Op::BitXor, operand, sign)
            }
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
                _ if self.types.is_integer(from) && self.types.size_of(from) <= 8 => {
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
                Types::U64 => {
                    // fisttpq is signed. Subtract 2^63 exactly before the
                    // conversion of the upper half, then restore its high bit.
                    let (tmp, x) = out.temp(self.bits);
                    let high = out.lit(1 << 63);
                    let exp = out.lit(0x403e);
                    let bias = out.make(high, exp, self.bits);
                    let ge = out.helper(&x87::operation("ge"), &[x, bias], Types::I32);
                    let reduced = out.helper(&x87::operation("sub"), &[x, bias], self.bits);
                    let top = out.helper(&x87::operation("to_int"), &[reduced], Types::U64);
                    let top = out.op(Op::BitOr, top, high);
                    let bottom = out.helper(&x87::operation("to_int"), &[x], Types::U64);
                    let body = out.select(ge, top, bottom);
                    out.save(tmp, src, body)
                }
                _ if self.types.is_integer(ty) && self.types.size_of(ty) <= 8 => {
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
            E::Cast { src, .. } if ty == Types::F128 => {
                let (sym, via) = match from {
                    Types::F32 => ("__extendsftf2", from),
                    Types::F64 => ("__extenddftf2", from),
                    Types::U64 => ("__floatunditf", from),
                    Types::I64 => ("__floatditf", from),
                    Types::U32 => ("__floatunsitf", from),
                    _ if self.types.is_integer(from) && self.types.size_of(from) <= 4 => {
                        ("__floatsitf", Types::I32)
                    }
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
                        _ if self.types.is_integer(ty) && self.types.size_of(ty) <= 4 => {
                            ("__fixtfsi", Types::I32)
                        }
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
    fn fold_stmt(&mut self, a: &mut CirArena, id: StmtId) -> StmtId {
        let id = walk_fold_stmt(self, a, id);
        let stmt = a.stmt(id);
        if let S::Return(Some(value)) = stmt.kind
            && x87::wrapper(self.types, a.expr(value).ty)
        {
            let bits = self.record_bits(a, value, stmt.span);
            return a.push_stmt(S::Return(Some(bits)), stmt.span);
        }
        id
    }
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
