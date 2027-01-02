//! Inline direct calls to single-expression GNU always_inline wrappers in
//! typed CIR. Preserve argument conversions and single evaluation, including
//! arguments used more than once (or not at all) by the callee. Do not move
//! labels or cleanup scopes from a callee into another function.
use super::*;

struct Wrapper {
    params: Vec<VarId>,
    result: ExprId,
}

struct Substitute<'a>(&'a [(VarId, VarId)]);
impl CirMapper for Substitute<'_> {
    fn map_expr(&mut self, a: &mut CirArena, id: ExprId) -> ExprId {
        let e = a.expr(id);
        if let E::VarRef(v) = e.kind
            && let Some(&(_, local)) = self.0.iter().find(|&&(param, _)| param == v)
        {
            return a.push_expr(CirExpr {
                kind: E::VarRef(local),
                ..e
            });
        }
        id
    }
}
impl CirMapper for WrapperSet {
    fn map_expr(&mut self, a: &mut CirArena, id: ExprId) -> ExprId {
        let e = a.expr(id);
        let E::Call { callee, args } = e.kind else {
            return id;
        };
        let E::Cast {
            kind: CastKind::FuncToPtrDecay,
            src,
            ..
        } = a.expr(callee).kind
        else {
            return id;
        };
        let E::GlobalRef(d) = a.expr(src).kind else {
            return id;
        };
        let CirDecl::Function { name, .. } = *a.decl(d) else {
            return id;
        };
        let Some(w) = self.0.get(&name) else {
            return id;
        };
        if w.params.len() != args.len as usize || a.expr(w.result).ty != e.ty {
            return id;
        }
        let bindings: Vec<_> = w
            .params
            .iter()
            .map(|&p| (p, a.fresh_temp_var("inline", a.var(p).ty, e.span)))
            .collect();
        let mut body = run_mapper_expr(&mut Substitute(&bindings), a, w.result);
        for (i, &(_, tmp_var)) in bindings.iter().enumerate().rev() {
            let init = a.get_expr_slice(args)[i];
            body = a.push_expr(CirExpr {
                kind: E::LetTmp {
                    tmp_var,
                    init,
                    body,
                },
                ..e
            });
        }
        body
    }
}

// Statement expressions and nested temporaries have private
// bindings, which this small wrapper substitution must not share.
struct Eligible(bool);
impl CirFolder for Eligible {
    fn fold_expr(&mut self, a: &mut CirArena, id: ExprId) -> ExprId {
        if matches!(
            a.expr(id).kind,
            E::StmtExpr { .. }
                | E::LetTmp { .. }
                | E::Builtin(
                    BuiltinId::StackAlloc { .. }
                        | BuiltinId::FrameAddress
                        | BuiltinId::ReturnAddress,
                    _
                )
        ) {
            self.0 = false;
            id
        } else {
            walk_fold_expr(self, a, id)
        }
    }
}

struct WrapperSet(FxHashMap<StrId, Wrapper>);
impl<B: ComputeBackend> Parser<'_, B> {
    pub(super) fn inline_wrappers(&mut self) {
        let mut wrappers = WrapperSet(FxHashMap::default());
        for (&id, hint) in &self.symbols.function_attrs {
            if !hint.always_inline || hint.noinline {
                continue;
            }
            let CirDecl::Function {
                name,
                sig,
                params,
                body: Some(body),
                ..
            } = self.a.decl(id)
            else {
                continue;
            };
            if self.t.func_sig(*sig).is_variadic || params.len() > 16 {
                continue;
            }
            let S::Scope { body, cleanups } = self.a.stmt(*body).kind else {
                continue;
            };
            let &[ret] = self.a.get_stmt_slice(body) else {
                continue;
            };
            let S::Return(Some(result)) = self.a.stmt(ret).kind else {
                continue;
            };
            if !cleanups.is_empty() {
                continue;
            }
            let (name, params) = (*name, params.clone());
            let mut eligible = Eligible(true);
            eligible.fold_expr(&mut self.a, result);
            if eligible.0 {
                wrappers.0.insert(name, Wrapper { params, result });
            }
        }
        if wrappers.0.is_empty() {
            return;
        }
        // One pass over the original call sites, never recurse into a new
        // substitution (recursive wrappers must not cause unbounded growth).
        for i in 0..self.a.decls.len() {
            let CirDecl::Function {
                body: Some(body), ..
            } = self.a.decls[i]
            else {
                continue;
            };
            let new = run_mapper_stmt(&mut wrappers, &mut self.a, body);
            if let CirDecl::Function { body, .. } = &mut self.a.decls[i] {
                *body = Some(new);
            }
        }
    }
}
