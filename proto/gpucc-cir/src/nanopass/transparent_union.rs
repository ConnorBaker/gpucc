use super::{CirMapper, Nanopass, run_mapper_expr, run_mapper_module, run_mapper_stmt};
use crate::bidir::TypeChecker;
use crate::dialect::{
    CastKind, CirArena, CirDecl, CirExpr, CirExprKind, ExprId, InitDesignator, InitElem, StmtId,
};
use crate::types::{CirType, CirTypeTable, FuncSigId, RecordMemberIndex};

/// Lower a GNU transparent-union call argument to a typed, designated
/// initializer. Checked calls already carry the exact member and conversion
/// in a [`CastKind::TransparentUnionWrap`]. For calls constructed directly in
/// CIR, use the same C argument conversion as the bidirectional checker.
pub struct DesugarTransparentUnionPass<'a> {
    pub types: &'a mut CirTypeTable,
}

impl<'a> DesugarTransparentUnionPass<'a> {
    pub fn new(types: &'a mut CirTypeTable) -> Self {
        Self { types }
    }

    pub fn run_expr(&mut self, arena: &mut CirArena, id: ExprId) -> ExprId {
        run_mapper_expr(self, arena, id)
    }

    pub fn run_stmt(&mut self, arena: &mut CirArena, id: StmtId) -> StmtId {
        run_mapper_stmt(self, arena, id)
    }

    pub fn run_module(&mut self, arena: &mut CirArena) {
        run_mapper_module(self, arena);
    }

    fn signature(&self, arena: &CirArena, callee: ExprId) -> Option<FuncSigId> {
        let expr = arena.expr(callee);
        let ty = match expr.kind {
            CirExprKind::GlobalRef(id) => match arena.decl(id) {
                CirDecl::Function { sig, .. } => return Some(*sig),
                CirDecl::GlobalVar { ty, .. } => *ty,
            },
            CirExprKind::VarRef(var) => arena.var(var).ty,
            CirExprKind::Cast { target_ty, .. } => target_ty,
            _ => expr.ty,
        };
        if !ty.is_known() {
            return None;
        }
        let mut ty = self.types.non_ref_unqualified(ty);
        if let CirType::Ptr { pointee, .. } = *self.types.get(ty) {
            ty = self.types.unqualified(pointee);
        }
        match *self.types.get(ty) {
            CirType::Func(sig) => Some(sig),
            _ => None,
        }
    }

    fn lower_wrap(&self, arena: &mut CirArena, id: ExprId) -> ExprId {
        let expr = arena.expr(id);
        let CirExprKind::Cast {
            kind: CastKind::TransparentUnionWrap { member_index },
            src,
            target_ty,
        } = expr.kind
        else {
            return id;
        };
        let Some(member) = self
            .types
            .transparent_union_layout(target_ty)
            .and_then(|l| l.member_order.get(member_index as usize))
        else {
            return id;
        };
        // `member_index` is a source-order index, *not* a field index.
        let designator = match *member {
            RecordMemberIndex::Field(i) => InitDesignator::Field(i),
            RecordMemberIndex::Bitfield(i) => InitDesignator::Bitfield(i),
        };
        let elems = arena.push_init_elems(&[InitElem {
            designator,
            value: src,
        }]);
        arena.prvalue(CirExprKind::InitList { elems }, target_ty, expr.span)
    }
}

impl CirMapper for DesugarTransparentUnionPass<'_> {
    fn map_expr(&mut self, arena: &mut CirArena, id: ExprId) -> ExprId {
        let expr = arena.expr(id);
        let CirExprKind::Call { callee, args } = expr.kind else {
            return self.lower_wrap(arena, id);
        };
        let Some(sig) = self.signature(arena, callee) else {
            return id;
        };
        let mut replacements = None;
        let n = self.types.func_sig(sig).params.len().min(args.len as usize);
        for i in 0..n {
            let param = self.types.func_sig(sig).params[i];
            if self.types.transparent_union_layout(param).is_none() {
                continue;
            }
            let arg = arena.get_expr_slice(args)[i];
            let ty = arena.expr(arg).ty;
            if ty.is_known() && self.types.non_ref_unqualified(ty) == self.types.unqualified(param)
            {
                continue;
            }
            let mut checker = TypeChecker::new(self.types, false);
            let wrapped = if ty.is_known() {
                checker.convert_transparent_argument(arena, arg, param)
            } else {
                checker.check_argument(arena, arg, param)
            };
            // Diagnostics for ill-formed arguments belong to the checker.
            if let Ok(wrapped) = wrapped {
                let init = self.lower_wrap(arena, wrapped);
                if init != arg {
                    replacements.get_or_insert_with(|| arena.get_expr_slice(args).to_vec())[i] =
                        init;
                }
            }
        }
        let Some(values) = replacements else {
            return id;
        };
        let args = arena.push_expr_slice(&values);
        arena.push_expr(CirExpr {
            kind: CirExprKind::Call { callee, args },
            ..expr
        })
    }
}

/// Owned [`Nanopass`] wrapper around [`DesugarTransparentUnionPass`].
#[derive(Clone, Copy, Default)]
pub struct OwnedDesugarTransparentUnionPass;

impl Nanopass for OwnedDesugarTransparentUnionPass {
    fn isolated_runner(&self) -> Option<crate::nanopass::IsolatedRunner<'_>> {
        Some(Box::new(|arena, types| Self.run_module(arena, types)))
    }

    fn name(&self) -> &'static str {
        "cir-desugar-transparent-union"
    }

    fn run_module(&mut self, arena: &mut CirArena, types: &mut CirTypeTable) {
        DesugarTransparentUnionPass::new(types).run_module(arena);
    }
}
