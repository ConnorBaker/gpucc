use super::*;

fn assign(w: &str) -> Option<AssignOp> {
    use AssignOp::*;
    Some(match w {
        "=" => Assign,
        "+=" => AddAssign,
        "-=" => SubAssign,
        "*=" => MulAssign,
        "/=" => DivAssign,
        "%=" => RemAssign,
        "&=" => BitAndAssign,
        "|=" => BitOrAssign,
        "^=" => BitXorAssign,
        "<<=" => ShlAssign,
        ">>=" => ShrAssign,
        _ => return None,
    })
}
fn binary(w: &str) -> Option<Op> {
    use Op::*;
    Some(match w {
        "+" => Add,
        "-" => Sub,
        "*" => Mul,
        "/" => Div,
        "%" => Rem,
        "&" => BitAnd,
        "|" => BitOr,
        "^" => BitXor,
        "<<" => Shl,
        ">>" => Shr,
        "==" => Eq,
        "!=" => Ne,
        "<" => Lt,
        "<=" => Le,
        ">" => Gt,
        ">=" => Ge,
        "&&" => LogicalAnd,
        "||" => LogicalOr,
        "," => Comma,
        _ => return None,
    })
}
fn prefix(w: &str) -> Option<U> {
    Some(match w {
        "+" => U::Plus,
        "-" => U::Neg,
        "!" => U::LogicalNot,
        "~" => U::BitNot,
        "*" => U::Deref,
        "&" => U::AddrOf,
        "++" => U::PreInc,
        "--" => U::PreDec,
        "__real" | "__real__" => U::ComplexReal,
        "__imag" | "__imag__" => U::ComplexImag,
        _ => return None,
    })
}

struct Chain {
    value: ExprId,
    before: Vec<StmtId>,
    height: usize,
}
impl Chain {
    fn new(value: ExprId) -> Self {
        Self {
            value,
            before: vec![],
            height: 0,
        }
    }
}

impl<B: ComputeBackend> Parser<'_, B> {
    pub(super) fn expr(&mut self, lo: usize, hi: usize) -> Result<ExprId> {
        let id = self.build(lo, hi)?;
        self.synth(id)
    }

    /// Walk the GPU Cartesian forest restricted to [lo, hi). Skip grouping
    /// delimiters (no active key); all links are local to the wave's TU.
    /// A subtree may contain adjacent declaration tokens outside the interval.
    fn root(&self, lo: usize, hi: usize, hint: u32) -> Option<usize> {
        let inside = |j: u32| (lo..hi).contains(&(j as usize));
        let mut root = if inside(hint) {
            hint as usize
        } else {
            let mut p = lo;
            while p < hi && self.v.nodes[p].aux == NONE {
                p += 1;
            }
            if p == hi {
                return None;
            }
            p
        };
        for _ in lo..hi {
            let parent = self.v.nodes[root].parent;
            if !inside(parent) {
                return Some(root);
            }
            root = parent as usize;
        }
        None
    }

    /// When no C semantic reclassification is needed, reduce the actual ANSV
    /// subtrees, not just their binding powers. Use a flat post-order worklist
    /// so left spines require no parser recursion.
    pub(super) fn build(&mut self, mut lo: usize, mut hi: usize) -> Result<ExprId> {
        // A run of redundant grouping parentheses has no CIR node and needs
        // no recursion, even for machine-generated expressions.
        while lo < hi
            && self.word(lo) == "("
            && self.v.match_idx[lo] as usize == hi - 1
            && self.word(lo + 1) != "{"
        {
            lo += 1;
            hi -= 1;
        }
        if lo >= hi {
            return Err(self.err(lo, "expected expression"));
        }
        if hi == lo + 1 {
            let mut pos = lo;
            return self.operand(&mut pos, hi);
        }
        self.enter(lo)?;
        let first = self.contextual.partition_point(|&i| i < lo);
        let contextual = self.contextual.get(first).is_some_and(|&i| i < hi);
        let mut work = vec![(lo, hi, NONE)];
        let mut values: Vec<Chain> = vec![];
        while let Some((l, h, hint)) = work.pop() {
            if l == h {
                let right = values.pop().unwrap();
                let left = values.pop().unwrap();
                let combined = if assign(self.word(l)).is_some() {
                    let lhs = self.finish_chain(left, l);
                    let mut chain = self.shorten(right, l)?;
                    chain.value = self.infix(lhs, chain.value, l)?;
                    chain.height += 1;
                    chain
                } else {
                    let rhs = self.finish_chain(right, l);
                    let mut chain = self.shorten(left, l)?;
                    chain.value = self.infix(chain.value, rhs, l)?;
                    chain.height += 1;
                    chain
                };
                values.push(combined);
                continue;
            }
            if !contextual
                && let Some(r) = self.root(l, h, hint)
                && r > l
                && r + 1 < h
            {
                let node = self.v.nodes[r];
                if self.v.parent_open[r] == self.v.parent_open[l]
                    && self.v.depth[r] == self.v.depth[l]
                    && (1..=14).contains(&node.aux)
                    && node.aux != 3
                    && (binary(self.word(r)).is_some() || assign(self.word(r)).is_some())
                {
                    work.push((r, r, NONE));
                    work.push((r + 1, h, node.right_child));
                    work.push((l, r, node.left_child));
                    continue;
                }
            }
            let mut i = l;
            let id = if h == l + 1 {
                self.operand(&mut i, h)?
            } else {
                self.bind(&mut i, h, 1)?
            };
            if i != h {
                return Err(self.err(i, format!("unexpected `{}` in expression", self.word(i))));
            }
            values.push(Chain::new(id));
        }
        self.nesting -= 1;
        Ok(self.finish_chain(values.pop().unwrap(), lo))
    }
    /// The GPU parser itself handles unbounded spines; the current public
    /// CIR checker and nanopasses are recursive. Seal long evaluated spines
    /// into a *flat* statement list, leaving lazy rhs operands inside their
    /// own branches. Never reassociate floating point, overflow or effects.
    fn shorten(&mut self, mut chain: Chain, at: usize) -> Result<Chain> {
        if chain.height < 16 {
            return Ok(chain);
        }
        let init = self.synth(chain.value)?;
        let span = self.span(at);
        let ty = self.t.unqualified(self.a.expr(init).ty);
        if !expr_has_side_effects(&self.a, &self.t, init)
            && let Ok(v) = CirConstEval::new(&self.t, &self.a).eval_expr(init)
            && let Some(raw) = v.raw_bits()
            && (self.t.is_arithmetic(ty) || self.t.is_bool(ty))
        {
            chain.value = self.value(
                if self.t.is_float(ty) {
                    E::FloatLit(raw)
                } else {
                    E::IntLit(raw)
                },
                ty,
                at,
            );
        } else if !self.t.is_void(ty) {
            let var = self.a.fresh_temp_var("spine", ty, span);
            chain.before.push(self.a.push_stmt(
                S::VarDecl {
                    var,
                    init: Some(init),
                },
                span,
            ));
            chain.value = self.raw(E::VarRef(var), at);
        } else {
            chain.before.push(self.a.push_stmt(S::Expr(init), span));
            chain.value = self.int(0, at);
        }
        chain.height = 0;
        Ok(chain)
    }
    fn finish_chain(&mut self, chain: Chain, at: usize) -> ExprId {
        if chain.before.is_empty() {
            return chain.value;
        }
        let body = self.a.push_stmt_slice(&chain.before);
        let body = self.a.push_stmt(
            S::Scope {
                body,
                cleanups: CleanupSlice::EMPTY,
            },
            self.span(at),
        );
        self.raw(
            E::StmtExpr {
                body,
                result: Some(chain.value),
            },
            at,
        )
    }
    fn infix(&mut self, lhs: ExprId, mut rhs: ExprId, at: usize) -> Result<ExprId> {
        let kind = if let Some(op) = assign(self.word(at)) {
            if op == AssignOp::Assign {
                let ty = self.ty(lhs)?;
                if matches!(self.kind(ty), T::Enum(_)) {
                    rhs = self.cast(rhs, self.t.unqualified(ty), at)?;
                }
            }
            if let Some(bin) = op.compound_bin_op()
                && let Some(rmw) = self.update(lhs, bin, Some(rhs), false, at)?
            {
                return Ok(rmw);
            }
            E::Assign { op, lhs, rhs }
        } else {
            let op = binary(self.word(at)).ok_or_else(|| self.err(at, "expected operator"))?;
            if matches!(op, Op::Add | Op::Sub) && !self.vla_sizes.is_empty() {
                if let Some(shape) = self.vla_stride(lhs) {
                    return self.vla_offset(lhs, rhs, op, shape, at);
                }
                if op == Op::Add
                    && let Some(shape) = self.vla_stride(rhs)
                {
                    return self.vla_offset(rhs, lhs, op, shape, at);
                }
            }
            E::Binary { op, lhs, rhs }
        };
        let id = self.raw(kind, at);
        let base = match kind {
            E::Assign { .. } => lhs,
            E::Binary { op: Op::Comma, .. } => rhs,
            _ => return Ok(id),
        };
        if let Some(shape) = self.vla_stride(base) {
            self.vla_subarrays.insert(id, shape);
        }
        Ok(id)
    }
    /// Resolve context-sensitive keys locally, e.g. `(T)*p` vs `(x)*y`,
    /// the full-expression middle arm of `?:`, or C `<` marked as an angle.
    fn bind(&mut self, i: &mut usize, end: usize, min: u32) -> Result<ExprId> {
        self.enter(*i)?;
        let operand = self.operand(i, end)?;
        let mut chain = Chain::new(operand);
        while *i < end {
            let at = *i;
            let tok = self.v.tokens[at];
            let node = self.v.nodes[at];
            // In C the template heuristic can split `>>` in e.g. a<b && c>>2.
            // Recover only physically adjacent atoms (including phase-2 splices),
            // without modifying the shared parse columns or their indices.
            let split_shift = tok.kind == k::GT
                && self.opts.language == Language::C
                && at + 1 < end
                && self.v.tokens[at + 1].kind == k::GT
                && self.v.source
                    [(tok.offset + tok.len) as usize..self.v.tokens[at + 1].offset as usize]
                    .split_inclusive(|&b| b == b'\n')
                    .all(|gap| matches!(gap, b"\\\n" | b"\\\r\n"));
            let prec = if split_shift {
                precedence(k::SHR)
            } else if node.aux == 16 || node.aux == NONE || tok.flags & GpuToken::ANGLE != 0 {
                precedence(tok.kind)
            } else {
                node.aux
            };
            if prec < min {
                break;
            }
            if self.word(at) == "?" {
                // ?: is right associative. Reduce a run of alternate arms
                // iteratively, including large constant ilog2 macros in UCX.
                // Type each completed suffix before attaching its parent.
                chain = self.shorten(chain, at)?;
                let mut lhs = chain.value;
                let mut pending = Vec::new();
                while *i < end && self.word(*i) == "?" {
                    let op = *i;
                    let colon = self.until(op + 1, end, &[":"]);
                    if colon == end {
                        return Err(self.err(op, "missing `:` in conditional"));
                    }
                    let mut tmp = None;
                    let yes = if colon == op + 1 && self.opts.gnu_extensions {
                        let ty = self.ty(lhs)?;
                        let var = self.a.fresh_temp_var("cond", ty, self.span(op));
                        tmp = Some((var, lhs));
                        lhs = self.raw(E::VarRef(var), op);
                        lhs
                    } else {
                        self.build(op + 1, colon)?
                    };
                    // Upper-bound the depth handed off to the recursive
                    // checker on nonconstant chains (notably macro input).
                    if pending.len() >= 128 {
                        return Err(self.err(op, "excessive conditional nesting"));
                    }
                    pending.push((op, lhs, yes, tmp));
                    *i = colon + 1;
                    lhs = self.bind(i, end, 4)?;
                }
                let len = pending.len();
                for (op, cond, then_expr, tmp) in pending.into_iter().rev() {
                    let shape = self
                        .vla_stride(tmp.map_or(then_expr, |(_, init)| init))
                        .or_else(|| self.vla_stride(lhs));
                    lhs = self.raw(
                        E::Select {
                            cond,
                            then_expr,
                            else_expr: lhs,
                        },
                        op,
                    );
                    if let Some((tmp_var, init)) = tmp {
                        lhs = self.raw(
                            E::LetTmp {
                                tmp_var,
                                init,
                                body: lhs,
                            },
                            op,
                        );
                    }
                    if len > 16 {
                        self.synth(lhs)?;
                        lhs = ConstFoldPass::new(&self.t).fold_expr(&mut self.a, lhs);
                    }
                    if let Some(shape) = shape {
                        self.vla_subarrays.insert(lhs, shape);
                    }
                }
                chain.value = lhs;
                chain.height += 1;
                continue;
            }
            if binary(self.word(at)).is_none() && assign(self.word(at)).is_none() {
                break;
            }
            *i += 1 + usize::from(split_shift);
            let rhs = self.bind(i, end, if prec == 2 { prec } else { prec + 1 })?;
            if prec != 2 {
                chain = self.shorten(chain, at)?;
            }
            chain.value = if split_shift {
                self.bin(Op::Shr, chain.value, rhs, at)
            } else {
                self.infix(chain.value, rhs, at)?
            };
            chain.height += 1;
        }
        self.nesting -= 1;
        Ok(self.finish_chain(chain, *i - 1))
    }
    fn operand(&mut self, i: &mut usize, end: usize) -> Result<ExprId> {
        if *i >= end {
            return Err(self.err(*i, "expected operand"));
        }
        let at = *i;
        if let Some(op) = prefix(self.word(at)) {
            *i += 1;
            let operand = self.bind(i, end, 16)?;
            if matches!(op, U::PreInc | U::PreDec)
                && let Some(rmw) = self.update(
                    operand,
                    if op == U::PreInc { Op::Add } else { Op::Sub },
                    None,
                    false,
                    at,
                )?
            {
                return Ok(rmw);
            }
            let id = self.raw(E::Unary { op, operand }, at);
            if let Some((v, level)) = self.vla_designator(operand) {
                match op {
                    U::Deref if level < self.vla_sizes[&v].len() => {
                        self.vla_subarrays.insert(id, (v, level + 1));
                    }
                    U::AddrOf if level > 0 => {
                        let ty = self.ty(operand)?;
                        if matches!(self.kind(ty), T::Array { .. }) {
                            self.vla_subarrays.insert(id, (v, level - 1));
                        }
                    }
                    _ => (),
                }
            }
            return Ok(id);
        }
        if self.word(at) == "__extension__" {
            *i += 1;
            return self.bind(i, end, 16);
        }
        if matches!(
            self.word(at),
            "sizeof" | "alignof" | "_Alignof" | "__alignof" | "__alignof__"
        ) {
            let size = self.word(at) == "sizeof";
            *i += 1;
            let ty = if *i < end
                && self.word(*i) == "("
                && self.type_start(*i + 1)
                && self.word(self.close(*i, end)? + 1) != "{"
            {
                let close = self.close(*i, end)?;
                let (ty, bytes) = self.type_name_with_size(*i + 1, close)?;
                *i = close + 1;
                if size && let Some(bytes) = bytes {
                    return Ok(bytes);
                }
                ty
            } else {
                let e = self.bind(i, end, 16)?;
                if matches!(self.a.expr(e).kind, E::BitfieldAccess { .. }) {
                    return Err(self.err(at, "invalid query on a bitfield"));
                }
                self.synth(e)?;
                if size
                    && matches!(self.kind(self.a.expr(e).ty), T::Array { .. })
                    && let Some((v, level)) = self.vla_designator(e)
                    && level > 0
                    && let Some(&size) = self.vla_sizes[&v].get(level - 1)
                {
                    let bytes = self.raw(E::VarRef(size), at);
                    // sizeof of a VLA evaluates a subarray designator, but
                    // never re-evaluates the bound at the declaration site.
                    return Ok(if matches!(self.a.expr(e).kind, E::VarRef(_)) {
                        bytes
                    } else {
                        self.bin(Op::Comma, e, bytes, at)
                    });
                }
                if !size && let Some(align) = self.object_alignment(e) {
                    return Ok(self.a.uint_lit(align.into(), Types::U64, self.span(at)));
                }
                self.a.expr(e).ty
            };
            if self.opts.gnu_extensions && matches!(self.kind(ty), T::Void | T::Func(_)) {
                return Ok(self.a.int_lit(1, Types::U64, self.span(at)));
            }
            if !self.t.is_complete(ty) {
                return Err(self.err(at, "layout of incomplete type"));
            }
            return Ok(self.raw(
                if size {
                    E::SizeOfType(ty)
                } else {
                    E::AlignOfType(ty)
                },
                at,
            ));
        }
        let mut lhs = if self.word(at) == "(" {
            let close = self.close(at, end)?;
            *i = close + 1;
            if self.word(at + 1) == "{" {
                let mut pos = at + 1;
                let (body, result) = self.block(&mut pos, close, true)?;
                if pos != close {
                    return Err(self.err(pos, "expected end of statement expression"));
                }
                self.raw(E::StmtExpr { body, result }, at)
            } else if self.type_start(at + 1) {
                let (mut ty, shape) = self.cast_type(at + 1, close)?;
                if *i < end && self.word(*i) == "{" {
                    let after = self.close(*i, end)? + 1;
                    let init = self.initializer(&mut ty, *i, after)?;
                    *i = after;
                    if self.current.is_none()
                        && (at > 0 && self.word(at - 1) == "&"
                            || matches!(self.kind(ty), T::Array { .. })
                            || matches!(self.word(*i), "." | "["))
                    {
                        // File-scope compound literals have static storage. Keep
                        // the object identity so `&(T){...}` and array decay
                        // yield real relocations instead of automatic addresses.
                        let name = self
                            .a
                            .intern_str(&format!(".Lcompound.{}", self.a.decls.len()));
                        let d = self.a.push_decl(CirDecl::GlobalVar {
                            name,
                            ty,
                            addr_space: AddrSpace::Default,
                            init: Some(init),
                            is_const: self.t.top_quals(ty).is_const(),
                            is_tls: false,
                            linkage: Linkage::Internal,
                            align_override: None,
                            span: self.span(at),
                        });
                        self.raw(E::GlobalRef(d), at)
                    } else {
                        self.raw(E::CompoundLiteral { ty, init }, at)
                    }
                } else {
                    let src = self.bind(i, end, 16)?;
                    let value = self.cast(src, ty, at)?;
                    if let Some((v, bounds)) = shape {
                        let id = self.bin(Op::Comma, bounds, value, at);
                        self.vla_subarrays.insert(id, (v, 0));
                        return Ok(id);
                    }
                    return Ok(value);
                }
            } else {
                self.build(at + 1, close)?
            }
        } else if matches!(self.v.tokens[at].kind, k::STRING | k::NUMBER | k::CHARACTER) {
            self.literal(i, end)?
        } else if at + 1 < end
            && self.word(at + 1) == "("
            && let Some(e) = self.builtin(at, self.close(at + 1, end)?)?
        {
            *i = self.close(at + 1, end)? + 1;
            e
        } else {
            *i += 1;
            match self.lookup(self.word(at)) {
                Some(Binding::Local(var)) => self.raw(E::VarRef(var), at),
                Some(Binding::Global(d)) => self.raw(E::GlobalRef(d), at),
                Some(Binding::Constant(n, ty)) => self.a.int_lit(n, ty, self.span(at)),
                Some(Binding::Typedef(..)) => return Err(self.err(at, "type where value expected")),
                None => match self.word(at) {
                    "true" | "false" if self.opts.c23() => {
                        self.a.bool_lit(self.word(at) == "true", self.span(at))
                    }
                    "nullptr" if self.opts.c23() => self.raw(E::NullPtrLit, at),
                    "__func__" | "__FUNCTION__" | "__PRETTY_FUNCTION__" => {
                        let (name, _) = self
                            .current
                            .ok_or_else(|| self.err(at, "not in a function"))?;
                        let mut bytes = self.a.get_str(name).as_bytes().to_vec();
                        bytes.push(0);
                        let id = self.a.push_bytes(bytes);
                        self.raw(E::StringLit(id), at)
                    }
                    _ if self.ident(at)
                        && self.word(*i) == "("
                        && matches!(
                            self.opts.standard,
                            Standard::C89 | Standard::Gnu89 | Standard::C95
                        ) =>
                    {
                        let ident = self.word(at).to_owned();
                        let name = self.a.intern_str(&ident);
                        let (sig, func_ty) = self.t.intern_func(FuncSig {
                            ret_ty: Types::I32,
                            params: vec![],
                            is_variadic: true,
                        });
                        let d = self.a.push_decl(CirDecl::Function {
                            name,
                            sig,
                            func_ty,
                            params: vec![],
                            body: None,
                            exec_space: if self.opts.target == TargetArch::Ptx {
                                ExecSpace::Device
                            } else {
                                ExecSpace::Host
                            },
                            linkage: Linkage::External,
                            span: self.span(at),
                        });
                        self.scopes[0].names.insert(ident, Binding::Global(d));
                        self.raw(E::GlobalRef(d), at)
                    }
                    w => return Err(self.err(at, format!("undefined identifier `{w}`"))),
                },
            }
        };
        let mut suffix_count = 0;
        while *i < end {
            let at = *i;
            suffix_count += 1;
            if suffix_count > 64 {
                return Err(self.err(at, "excessive postfix nesting"));
            }
            match self.word(at) {
                "(" => {
                    let close = self.close(at, end)?;
                    let mut args = vec![];
                    for (lo, hi) in self.parts(at + 1, close) {
                        args.push(self.build(lo, hi)?);
                    }
                    // The common checker intentionally doesn't convert an
                    // integer to an enum implicitly in C++ mode. C permits
                    // this assignment conversion, including enumerator args.
                    if self.opts.language == Language::C && !args.is_empty() {
                        let ty = self.ty(lhs)?;
                        if let T::Func(sig) = self.kind(self.pointee(ty).unwrap_or(ty)) {
                            for (n, arg) in args.iter_mut().enumerate() {
                                let Some(&param) = self.t.func_sig(sig).params.get(n) else {
                                    break;
                                };
                                if matches!(self.kind(param), T::Enum(_)) {
                                    *arg = self.cast(*arg, param, at)?;
                                }
                            }
                        }
                    }
                    let args = self.a.push_expr_slice(&args);
                    lhs = self.raw(E::Call { callee: lhs, args }, at);
                    *i = close + 1;
                }
                "[" => {
                    let close = self.close(at, end)?;
                    let index = self.build(at + 1, close)?;
                    let ty = self.ty(lhs)?;
                    // C defines both p[i] and i[p] as *(p + i).
                    if let Some((base, index, shape)) = self
                        .vla_stride(lhs)
                        .map(|shape| (lhs, index, shape))
                        .or_else(|| self.vla_stride(index).map(|shape| (index, lhs, shape)))
                    {
                        let operand = self.vla_offset(base, index, Op::Add, shape, at)?;
                        lhs = self.raw(
                            E::Unary {
                                op: U::Deref,
                                operand,
                            },
                            at,
                        );
                        self.vla_subarrays.insert(lhs, (shape.0, shape.1 + 1));
                        *i = close + 1;
                        continue;
                    }
                    let kind = if self.t.is_vector(ty) {
                        E::VectorSubscript {
                            vec_expr: lhs,
                            lane_index: index,
                        }
                    } else {
                        E::Subscript { base: lhs, index }
                    };
                    lhs = self.raw(kind, at);
                    *i = close + 1;
                }
                "." | "->" => {
                    let arrow = self.word(at) == "->";
                    let ty = self.ty(lhs)?;
                    let ty = if arrow {
                        self.pointee(ty)
                            .ok_or_else(|| self.err(at, "expected pointer to record"))?
                    } else {
                        ty
                    };
                    let path = self.member_path(ty, at + 1)?;
                    for (n, (record, member)) in path.into_iter().enumerate() {
                        lhs = self.access(lhs, record, member, arrow && n == 0, at);
                    }
                    *i += 2;
                }
                "++" | "--" => {
                    let op = if self.word(at) == "++" {
                        U::PostInc
                    } else {
                        U::PostDec
                    };
                    let bin = if op == U::PostInc { Op::Add } else { Op::Sub };
                    lhs = if let Some(rmw) = self.update(lhs, bin, None, true, at)? {
                        rmw
                    } else {
                        self.raw(E::Unary { op, operand: lhs }, at)
                    };
                    *i += 1;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }
    pub(super) fn vla_designator(&self, e: ExprId) -> Option<(VarId, usize)> {
        if self.vla_sizes.is_empty() {
            return None;
        }
        match self.a.expr(e).kind {
            E::VarRef(v) if self.vla_sizes.contains_key(&v) => match self.kind(self.a.var(v).ty) {
                T::Array { .. } => Some((v, 1)),
                T::Ptr { .. } => Some((v, 0)),
                // A typedef or cast keys its shape by a saved size variable.
                // A use of the size itself is never an array designator.
                _ => None,
            },
            _ => self.vla_subarrays.get(&e).copied(),
        }
    }
    pub(super) fn vla_stride(&self, e: ExprId) -> Option<(VarId, usize)> {
        let (v, level) = self.vla_designator(e)?;
        (level < self.vla_sizes[&v].len()).then_some((v, level))
    }
    /// A VLA's array type alone cannot identify its saved extent. Express
    /// dynamic scaling in ordinary typed CIR, before the common checker and
    /// nanopasses assume a fixed sizeof(*p). Preserve the shape of p +/- i.
    fn vla_offset(
        &mut self,
        base: ExprId,
        index: ExprId,
        op: Op,
        shape: (VarId, usize),
        at: usize,
    ) -> Result<ExprId> {
        let row_ty = self.ty(base)?;
        let row = self
            .pointee(row_ty)
            .ok_or_else(|| self.err(at, "expected VLA base"))?;
        let bytes = self.t.intern_ptr(Types::U8);
        let lhs = self.cast(base, bytes, at)?;
        let stride = self.raw(E::VarRef(self.vla_sizes[&shape.0][shape.1]), at);
        let stride = self.cast(stride, Types::I64, at)?;
        let index_ty = self.ty(index)?;
        if op == Op::Sub
            && self
                .pointee(index_ty)
                .is_some_and(|t| t == row || self.t.compatible_c_arrays(t, row))
        {
            let rhs = self.cast(index, bytes, at)?;
            let delta = self.bin(Op::Sub, lhs, rhs, at);
            return Ok(self.bin(Op::Div, delta, stride, at));
        }
        if !self.t.is_integral_or_unscoped_enum(index_ty) {
            return Err(self.err(at, "expected integer VLA offset"));
        }
        let index = self.check(index, Types::I64)?;
        let offset = self.bin(Op::Mul, index, stride, at);
        let addr = self.bin(op, lhs, offset, at);
        let ptr = self.t.intern_ptr(row);
        let result = self.cast(addr, ptr, at)?;
        self.vla_subarrays.insert(result, shape);
        Ok(result)
    }
    fn update(
        &mut self,
        lhs: ExprId,
        op: Op,
        rhs: Option<ExprId>,
        post: bool,
        at: usize,
    ) -> Result<Option<ExprId>> {
        let Some(shape) = self.vla_stride(lhs) else {
            return self.atomic_update(lhs, op, rhs, post, at);
        };
        let ty = self.ty(lhs)?;
        if !matches!(op, Op::Add | Op::Sub) || !self.t.is_pointer(ty) {
            return Err(self.err(at, "invalid VLA pointer update"));
        }
        let amount = rhs.unwrap_or_else(|| self.int(1, at));
        let amount_ty = self.ty(amount)?;
        if !self.t.is_integral_or_unscoped_enum(amount_ty) {
            return Err(self.err(at, "expected integer VLA offset"));
        }
        if let Some(rmw) = self.atomic_update(lhs, op, Some(amount), post, at)? {
            self.vla_subarrays.insert(rmw, shape);
            return Ok(Some(rmw));
        }
        // Capture both address and old value once, including volatile reads.
        let addr = self.raw(
            E::Unary {
                op: U::AddrOf,
                operand: lhs,
            },
            at,
        );
        let ptr_ty = self.t.intern_ptr(ty);
        let ptr = self.a.fresh_temp_var("vla_ptr", ptr_ty, self.span(at));
        let operand = self.raw(E::VarRef(ptr), at);
        let place = self.raw(
            E::Unary {
                op: U::Deref,
                operand,
            },
            at,
        );
        let old = self
            .a
            .fresh_temp_var("vla_old", self.t.unqualified(ty), self.span(at));
        let saved = self.raw(E::VarRef(old), at);
        let next = self.vla_offset(saved, amount, op, shape, at)?;
        let store = self.raw(
            E::Assign {
                op: AssignOp::Assign,
                lhs: place,
                rhs: next,
            },
            at,
        );
        let body = if post {
            self.bin(Op::Comma, store, saved, at)
        } else {
            store
        };
        let body = self.raw(
            E::LetTmp {
                tmp_var: old,
                init: place,
                body,
            },
            at,
        );
        let id = self.raw(
            E::LetTmp {
                tmp_var: ptr,
                init: addr,
                body,
            },
            at,
        );
        self.vla_subarrays.insert(id, shape);
        Ok(Some(id))
    }
    // GNU expression alignment includes declaration and packed-field attributes,
    // unlike a query on the unadorned type. Never lower the operand itself.
    pub(super) fn object_alignment(&self, e: ExprId) -> Option<u32> {
        let expr = self.a.expr(e);
        let requested = match expr.kind {
            E::VarRef(v) => self.a.var(v).align_override,
            E::GlobalRef(d) => match *self.a.decl(d) {
                CirDecl::GlobalVar { align_override, .. } => align_override,
                _ => None,
            },
            E::MemberAccess {
                record, field_idx, ..
            } => {
                return Some(
                    self.t.record_layout(record)?.fields[field_idx as usize].effective_align,
                );
            }
            _ => None,
        };
        requested.map(|align| self.t.align_of(expr.ty).max(align))
    }
    pub(super) fn access(
        &mut self,
        base: ExprId,
        record: RecordId,
        m: Member,
        is_arrow: bool,
        at: usize,
    ) -> ExprId {
        self.raw(
            match m {
                Member::Field(field_idx) => E::MemberAccess {
                    base,
                    record,
                    field_idx,
                    is_arrow,
                },
                Member::Bitfield(bitfield_idx) => E::BitfieldAccess {
                    base,
                    record,
                    bitfield_idx,
                    is_arrow,
                },
            },
            at,
        )
    }
    pub(super) fn member_path(&self, ty: Ty, i: usize) -> Result<Vec<(RecordId, Member)>> {
        let r = self
            .t
            .as_record_id(ty)
            .ok_or_else(|| self.err(i, "expected record"))?;
        let mut path = vec![];
        if !self.find_member(r, self.word(i), &mut path) {
            return Err(self.err(i, format!("unknown member `{}`", self.word(i))));
        }
        Ok(path)
    }
    fn find_member(&self, r: RecordId, name: &str, path: &mut Vec<(RecordId, Member)>) -> bool {
        let Some(layout) = self.t.record_layout(r) else {
            return false;
        };
        for &m in &layout.member_order {
            path.push((r, m));
            let found = match m {
                Member::Field(f) => {
                    let field = &layout.fields[f as usize];
                    match &field.name {
                        Some(n) => n == name,
                        None => self
                            .t
                            .as_record_id(field.ty)
                            .is_some_and(|rid| self.find_member(rid, name, path)),
                    }
                }
                Member::Bitfield(b) => layout.bitfields[b as usize].name.as_deref() == Some(name),
            };
            if found {
                return true;
            }
            path.pop();
        }
        false
    }
    /// GNU offsetof idiom `(size_t)&((T *)0)->field` is a layout query,
    /// not a dereference of a null pointer. Only fold a constant designator.
    fn null_member_offset(&self, mut e: ExprId) -> Option<u64> {
        let mut offset = 0u64;
        loop {
            match self.a.expr(e).kind {
                E::MemberAccess {
                    base,
                    record,
                    field_idx,
                    is_arrow,
                } => {
                    offset = offset.checked_add(
                        self.t.record_layout(record)?.fields[field_idx as usize].byte_offset,
                    )?;
                    e = base;
                    if is_arrow {
                        return matches!(self.a.expr(e).kind,E::Cast{src,..} if matches!(self.a.expr(src).kind,E::IntLit(0))).then_some(offset);
                    }
                }
                E::Subscript { base, index } if self.a.expr(e).ty.is_known() => {
                    let i = CirConstEval::new(&self.t, &self.a)
                        .eval_expr(index)
                        .ok()?
                        .as_i128()?;
                    offset = offset.checked_add(
                        self.t
                            .size_of(self.a.expr(e).ty)
                            .checked_mul(i.try_into().ok()?)?,
                    )?;
                    e = base;
                }
                E::Cast {
                    kind: CastKind::ArrayToPtrDecay,
                    src,
                    ..
                } => e = src,
                _ => return None,
            }
        }
    }
    pub(super) fn cast(&mut self, src: ExprId, target_ty: Ty, at: usize) -> Result<ExprId> {
        let from = self.ty(src)?;
        if self.t.is_integer(target_ty)
            && let E::Unary {
                op: U::AddrOf,
                operand,
            } = self.a.expr(src).kind
            && let Some(offset) = self.null_member_offset(operand)
        {
            return Ok(self.a.uint_lit(offset.into(), target_ty, self.span(at)));
        }
        let kind = if self.t.is_void(target_ty) {
            CastKind::BitCast
        } else if self.t.is_bool(target_ty) {
            CastKind::ToBool
        } else if self.t.is_arithmetic(from) && self.t.is_arithmetic(target_ty) {
            let widening = self.t.size_of(target_ty) >= self.t.size_of(from);
            match (self.t.is_float(from), self.t.is_float(target_ty)) {
                (true, false) => CastKind::FloatToInt,
                (false, true) => CastKind::IntToFloat,
                (true, true) if widening => CastKind::FloatExtend,
                (true, true) => CastKind::FloatTrunc,
                (false, false) if widening => CastKind::IntegralExtend,
                (false, false) => CastKind::IntegralTrunc,
            }
        } else if self.t.is_pointer(target_ty) && self.t.is_integer(from) {
            CastKind::IntToPtr
        } else if self.t.is_integer(target_ty)
            && (self.t.is_pointer(from) || matches!(self.kind(from), T::Array { .. } | T::Func(_)))
        {
            CastKind::PtrToInt
        } else if self.t.is_pointer(target_ty)
            && matches!(
                self.kind(from),
                T::Array { .. } | T::Func(_) | T::Ptr { .. } | T::NullPtr
            )
            || from == target_ty
            || self.t.is_vector(from)
                && self.t.is_vector(target_ty)
                && self.t.size_of(from) == self.t.size_of(target_ty)
        {
            CastKind::BitCast
        } else {
            return Err(self.err(at, "invalid cast"));
        };
        Ok(self.value(
            E::Cast {
                kind,
                src,
                target_ty,
            },
            target_ty,
            at,
        ))
    }
}
