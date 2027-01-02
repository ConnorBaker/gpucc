//! HIR Function Body Entry, Constructor/Destructor Chaining, Vptr Init & NRVO Analysis.

use crate::hir::{
    HirBinOp, HirFunc, HirLValue, HirOpId, HirOpKind, HirScopeId, HirStmt, HirStmtId, HirSymId,
    HirType, HirTypeTable, HirUnaryOp, TypeId,
};
use crate::layout_euler::build_euler_tour;
use gpucc_algebra::ComputeBackend;
use gpucc_ir::constexpr_eval::ConstVal;
use gpucc_ir::mir::ExecSpace;
use rustc_hash::FxHashSet;

use super::ast::*;
use super::lower_stmt::{FuncLowerer, LocalVar, LoweredVal};
use super::types::*;

impl<'a, B: ComputeBackend + Clone> FuncLowerer<'a, B> {
    pub(super) fn construct_struct_in_place(
        &mut self,
        sym: HirSymId,
        cid: ClassId,
        raw_args: &[CxxCallArg],
        is_brace: bool,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<(), String> {
        let dest_ptr = self.addr_of_sym(sym);
        self.construct_class_at(dest_ptr, cid, raw_args, is_brace, scope, out)
    }

    pub(super) fn construct_class_at(
        &mut self,
        dest_ptr: HirOpId,
        cid: ClassId,
        raw_args: &[CxxCallArg],
        is_brace: bool,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<(), String> {
        let exp_args = self.compiler.expand_call_args(raw_args, &self.subst_env)?;

        // Compiler-backed `std::initializer_list<E>` construction (`{ e1, e2, ... }` -> temporary
        // backing array `const E[N]` + `{ _M_array, _M_len }`)!
        if let Some(elem_ty) = self.compiler.is_std_initializer_list_class(cid) {
            let backing_scope = self.var_decl_backing_scope.take().unwrap_or(scope);
            if exp_args.len() == 1 && !is_brace {
                let only_val = self.lower_expr(&exp_args[0], scope, out)?;
                if only_val.cxx_ty.decay() == CxxType::Class(cid) {
                    return self.copy_construct_class_at(dest_ptr, cid, &only_val, scope, out);
                }
            }
            let mut flat_exprs = Vec::with_capacity(exp_args.len());
            for e in &exp_args {
                if let CxxExpr::PackExpand(pat) = e {
                    flat_exprs.extend(
                        self.compiler
                            .expand_pack_pattern_expr(pat, &self.subst_env)?,
                    );
                } else {
                    flat_exprs.push(e.clone());
                }
            }
            if flat_exprs.len() == 1 {
                let local_tys = self.collect_local_var_types(scope);
                let copies_existing_il = self
                    .compiler
                    .infer_expr_unevaluated_ext(
                        &flat_exprs[0],
                        &local_tys,
                        &self.ns_path,
                        self.enclosing_class,
                        &self.subst_env,
                    )
                    .is_ok_and(|(t, _, _)| t.decay() == CxxType::Class(cid));
                if copies_existing_il {
                    let v0 = self.lower_expr(&flat_exprs[0], scope, out)?;
                    return self.copy_construct_class_at(dest_ptr, cid, &v0, scope, out);
                }
            }
            return self.populate_std_initializer_list_from_exprs_at(
                dest_ptr,
                cid,
                &elem_ty,
                &flat_exprs,
                scope,
                backing_scope,
                out,
            );
        }

        if !self.compiler.class_has_user_ctors(cid) {
            return self.aggregate_init_class_at(dest_ptr, cid, &exp_args, is_brace, scope, out);
        }

        // List-initialization prefers an `initializer_list` constructor over every other one.
        if is_brace && !exp_args.is_empty() {
            let local_tys = self.collect_local_var_types(scope);
            let mut elem_tys = Vec::with_capacity(exp_args.len());
            for e in &exp_args {
                match self.compiler.infer_expr_unevaluated_ext(
                    e,
                    &local_tys,
                    &self.ns_path,
                    self.enclosing_class,
                    &self.subst_env,
                ) {
                    Ok((t, cat, _)) => {
                        elem_tys.push((t.decay(), matches!(cat, super::overload::ValueCat::LValue)))
                    }
                    Err(_) => {
                        elem_tys.clear();
                        break;
                    }
                }
            }
            let copies_self = elem_tys.len() == 1 && elem_tys[0].0 == CxxType::Class(cid);
            if elem_tys.len() == exp_args.len()
                && !copies_self
                && let Some((il_cid, elem_ty)) =
                    self.compiler.find_initializer_list_ctor(cid, &elem_tys)
            {
                let il_hir = self.compiler.classes[il_cid.0 as usize].hir_ty;
                let il_name = self.fresh_tmp_name("list_init");
                let il_sym = self.declare_raw_sym(il_name, il_hir, scope, false);
                self.symbols[il_sym.0 as usize].address_taken = true;
                out.push(self.push_stmt(
                    HirStmt::VarDecl {
                        sym: il_sym,
                        init: None,
                    },
                    scope,
                ));
                let il_ptr = self.addr_of_sym(il_sym);
                self.populate_std_initializer_list_from_exprs_at(
                    il_ptr,
                    il_cid,
                    &elem_ty,
                    &exp_args,
                    scope,
                    scope,
                    out,
                )?;
                let il_val = LoweredVal {
                    op: self.push_op(HirOpKind::Var(il_sym), il_hir),
                    cxx_ty: CxxType::Class(il_cid),
                    is_lval: false,
                    lval: Some(HirLValue::Var(il_sym)),
                };
                let ctor_fid = self
                    .compiler
                    .resolve_constructor_call(
                        cid,
                        &[CxxType::Class(il_cid)],
                        &[false],
                        &self.ns_path,
                        self.enclosing_class,
                        &self.subst_env,
                    )?
                    .ok_or_else(|| "initializer_list constructor was not found".to_string())?;
                let _ = self.emit_call_to_func_instance(
                    ctor_fid,
                    Some(dest_ptr),
                    &[il_val],
                    scope,
                    out,
                )?;
                return Ok(());
            }
        }

        let mut lowered_args = Vec::with_capacity(exp_args.len());
        if let [only] = exp_args.as_slice() {
            let sty = self.compiler.classes[cid.0 as usize].hir_ty;
            let (val, used) = self.lower_expr_into_slots(only, &[(dest_ptr, sty)], scope, out)?;
            if used.is_some() {
                return Ok(());
            }
            if val.cxx_ty.decay() == CxxType::Class(cid) {
                return self.copy_construct_class_at(dest_ptr, cid, &val, scope, out);
            }
            lowered_args.push(val);
        } else {
            for ae in &exp_args {
                lowered_args.push(self.lower_expr(ae, scope, out)?);
            }
        }
        let arg_tys: Vec<CxxType> = lowered_args.iter().map(|v| v.cxx_ty.clone()).collect();
        let arg_lvals: Vec<bool> = lowered_args.iter().map(|v| v.is_lval).collect();
        let selected = self.compiler.resolve_constructor_call(
            cid, &arg_tys, &arg_lvals, &self.ns_path, self.enclosing_class, &self.subst_env,
        );
        // A wrapper with `using Base::Base` and no other subobjects can
        // directly initialize its sole base with the inherited constructor.
        let cls = &self.compiler.classes[cid.0 as usize];
        if matches!(&selected, Err(e) if e.starts_with("no matching"))
            && cls.fields.is_empty() && cls.secondary_bases.is_empty() && !cls.is_polymorphic
            && let Some(base) = cls.base_class
            && cls.using_members.contains(&self.compiler.classes[base.0 as usize].name)
            && let Some(inherited) = self.compiler.resolve_constructor_call(
                base, &arg_tys, &arg_lvals, &self.ns_path, self.enclosing_class, &self.subst_env,
            )?
        {
            let ptr = self.base_subobject_ptr(dest_ptr, cid, base);
            self.emit_call_to_func_instance(inherited, Some(ptr), &lowered_args, scope, out)?;
            return Ok(());
        }
        let ctor_fid = selected?.ok_or_else(|| "class declares constructors but none was found".to_string())?;
        let _ =
            self.emit_call_to_func_instance(ctor_fid, Some(dest_ptr), &lowered_args, scope, out)?;
        Ok(())
    }

    pub(super) fn aggregate_init_class_at(
        &mut self,
        dest_ptr: HirOpId,
        cid: ClassId,
        exp_args: &[CxxExpr],
        is_brace: bool,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<(), String> {
        let sub_eh_scope = self.push_scope(Some(scope));
        self.aggregate_init_class_at_inner(
            dest_ptr,
            cid,
            exp_args,
            is_brace,
            scope,
            sub_eh_scope,
            out,
        )?;
        self.close_scope_raii(sub_eh_scope, out, false);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn aggregate_init_class_at_inner(
        &mut self,
        dest_ptr: HirOpId,
        cid: ClassId,
        exp_args: &[CxxExpr],
        is_brace: bool,
        scope: HirScopeId,
        sub_eh_scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<(), String> {
        let own = CxxType::Class(cid);
        let sty = self.compiler.classes[cid.0 as usize].hir_ty;
        let sid = self.compiler.classes[cid.0 as usize].struct_id;
        let base_cid_opt = self.compiler.classes[cid.0 as usize].base_class;
        let is_poly = self.compiler.classes[cid.0 as usize].is_polymorphic;
        let cls_field_indices = self.compiler.classes[cid.0 as usize].field_hir_indices.clone();
        let cls_fields = self.compiler.classes[cid.0 as usize].fields.clone();
        let single = exp_args.len() == 1;

        // Single whole-object copy/move/elision (`Derived d2(d1);` or `Derived d2{make_derived()};`)
        // when `cid` has no fields or `exp_args[0]` is a class of `cid`!
        if cls_fields.is_empty() && base_cid_opt.is_none() {
            if single {
                let (val, used) =
                    self.lower_expr_into_slots(&exp_args[0], &[(dest_ptr, sty)], scope, out)?;
                if used.is_some() {
                    return Ok(());
                }
                if val.cxx_ty.decay() == own {
                    return self.copy_construct_class_at(dest_ptr, cid, &val, scope, out);
                }
            }
            if !exp_args.is_empty() && !is_brace {
                return Err(format!(
                    "no matching constructor for `{}` with {} arguments",
                    self.compiler.classes[cid.0 as usize].canonical_key,
                    exp_args.len()
                ));
            }
            if is_poly {
                self.emit_store_vptr(dest_ptr, cid, scope, out);
            }
            // The dummy HIR byte gives complete empty objects a distinct
            // address; it must never be written through an overlapping base.
            return Ok(());
        }

        // If `single` and `base_cid_opt.is_some()`, check whole-object copy/move first before splitting base init!
        if single && base_cid_opt.is_some() && !matches!(exp_args[0], CxxExpr::InitList(_)) {
            let (val, used) =
                self.lower_expr_into_slots(&exp_args[0], &[(dest_ptr, sty)], scope, out)?;
            if used.is_some() {
                return Ok(());
            }
            if val.cxx_ty.decay() == own {
                return self.copy_construct_class_at(dest_ptr, cid, &val, scope, out);
            }
            // Otherwise if `base_cid` is empty and `cls_fields.len() >= 1`, `val` initializes `cls_fields[0]`!
            let bcid = base_cid_opt.unwrap();
            let base_ptr = self.base_subobject_ptr(dest_ptr, cid, bcid);
            self.construct_class_at(base_ptr, bcid, &[], is_brace, scope, out)?;
            if let Some(base_dtor) = self.compiler.classes[bcid.0 as usize]
                .dtor_mangled_d2
                .clone()
                .or_else(|| self.compiler.classes[bcid.0 as usize].dtor_mangled_d1.clone())
            {
                self.push_subobject_unwind_dtor(sub_eh_scope, base_ptr, base_dtor, out);
            }
            if is_poly {
                self.emit_store_vptr(dest_ptr, cid, scope, out);
            }
            if let Some((_, fty0, _)) = cls_fields.first() {
                let f_hir0 = fty0.to_hir_type(
                    &mut self.compiler.types,
                    &self.compiler.classes,
                    &self.compiler.enums,
                );
                let field_lv0 = HirLValue::Field {
                    base: dest_ptr,
                    struct_id: sid,
                    field_idx: cls_field_indices[0],
                    is_arrow: true,
                };
                if let CxxType::Class(fcid0) = *fty0.unqualified()
                    && !fty0.is_ref()
                {
                    let f_addr0 = self.address_of_lvalue(&field_lv0, f_hir0);
                    self.convert_construct_class_at(f_addr0, fcid0, &val, scope, out)?;
                    if let Some(fdtor) =
                        self.compiler.classes[fcid0.0 as usize].dtor_mangled_d1.clone()
                    {
                        self.push_subobject_unwind_dtor(sub_eh_scope, f_addr0, fdtor, out);
                    }
                } else {
                    let coerced = self.coerce_nonclass_val(&val, fty0, scope, out)?;
                    out.push(self.push_stmt(
                        HirStmt::Assign {
                            target: field_lv0,
                            value: coerced,
                        },
                        scope,
                    ));
                }
                for (fidx, (_, fty, def_init)) in cls_fields.iter().enumerate().skip(1) {
                    let hir_fidx = cls_field_indices[fidx];
                    self.init_aggregate_trailing_field(
                        dest_ptr, sid, hir_fidx, fty, def_init.as_ref(), is_brace, scope, out,
                    )?;
                    if !fty.is_ref()
                        && let CxxType::Class(fcid) = *fty.unqualified()
                        && let Some(fdtor) =
                            self.compiler.classes[fcid.0 as usize].dtor_mangled_d1.clone()
                    {
                        let fh = self.compiler.classes[fcid.0 as usize].hir_ty;
                        let fa = self.address_of_lvalue(
                            &HirLValue::Field {
                                base: dest_ptr,
                                struct_id: sid,
                                field_idx: hir_fidx,
                                is_arrow: true,
                            },
                            fh,
                        );
                        self.push_subobject_unwind_dtor(sub_eh_scope, fa, fdtor, out);
                    }
                }
                return Ok(());
            }
        }

        // 1. Initialize base subobject first (if any)!
        let mut field_args = exp_args;
        let bases: Vec<_> = self.compiler.classes[cid.0 as usize].direct_bases().collect();
        for bcid in bases {
            let base_ptr = self.base_subobject_ptr(dest_ptr, cid, bcid);
            if is_brace && !field_args.is_empty() && matches!(field_args[0], CxxExpr::InitList(_)) {
                let CxxExpr::InitList(ref sub_elems) = field_args[0] else {
                    unreachable!()
                };
                let cargs: Vec<CxxCallArg> =
                    sub_elems.iter().cloned().map(CxxCallArg::Single).collect();
                self.construct_class_at(base_ptr, bcid, &cargs, true, scope, out)?;
                field_args = &field_args[1..];
            } else if is_brace && !field_args.is_empty() && {
                let local_tys = self.collect_local_var_types(scope);
                let arg0_is_base = self
                    .compiler
                    .infer_expr_unevaluated_ext(
                        &field_args[0],
                        &local_tys,
                        &self.ns_path,
                        self.enclosing_class,
                        &self.subst_env,
                    )
                    .ok()
                    .is_some_and(|(t, _, _)| match t.decay() {
                        CxxType::Class(acid) => self.compiler.is_same_or_base_of(bcid, acid),
                        _ => false,
                    });
                arg0_is_base || field_args.len() > cls_fields.len()
            } {
                self.init_class_at(base_ptr, bcid, &field_args[0], scope, out)?;
                field_args = &field_args[1..];
            } else {
                self.construct_class_at(base_ptr, bcid, &[], is_brace, scope, out)?;
            }
            if let Some(base_dtor) = self.compiler.classes[bcid.0 as usize]
                .dtor_mangled_d2
                .clone()
                .or_else(|| self.compiler.classes[bcid.0 as usize].dtor_mangled_d1.clone())
            {
                self.push_subobject_unwind_dtor(sub_eh_scope, base_ptr, base_dtor, out);
            }
        }

        // 2. Initialize primary `vptr` to `&_ZTV<cid> + 16`!
        if is_poly {
            self.emit_store_vptr(dest_ptr, cid, scope, out);
        }

        if !is_brace && field_args.len() > cls_fields.len() {
            return Err(format!(
                "no matching constructor for `{}` with {} arguments",
                self.compiler.classes[cid.0 as usize].canonical_key,
                field_args.len()
            ));
        }

        // 3. Initialize own fields!
        let single_field_arg = field_args.len() == 1 && base_cid_opt.is_none();
        let is_union = self.compiler.classes[cid.0 as usize].is_union;
        let active = if is_union && field_args.is_empty() {
            cls_fields.iter().position(|(_, _, def)| def.is_some()).unwrap_or(0)
        } else {
            0
        };
        for (fidx, (_fname, fty, def_init)) in cls_fields.iter().enumerate() {
            // [dcl.init.aggr] Do not zero-initialize a second variant over
            // the member selected by the initializer.
            if is_union && fidx != active {
                continue;
            }
            let f_hir = fty.to_hir_type(
                &mut self.compiler.types,
                &self.compiler.classes,
                &self.compiler.enums,
            );
            let field_lv = HirLValue::Field {
                base: dest_ptr,
                struct_id: sid,
                field_idx: cls_field_indices[fidx],
                is_arrow: true,
            };
            let f_class = match fty.unqualified() {
                CxxType::Class(fcid) if !fty.is_ref() => Some(*fcid),
                _ => None,
            };
            let from_arg = fidx < field_args.len();
            let whole_object_candidate = single_field_arg && from_arg;
            let init_expr = field_args.get(fidx).or(def_init.as_ref());

            match (f_class, init_expr) {
                (Some(fcid), Some(e)) => {
                    let f_addr = self.address_of_lvalue(&field_lv, f_hir);
                    if matches!(e, CxxExpr::InitList(_)) {
                        self.init_class_at(f_addr, fcid, e, scope, out)?;
                        if let Some(fdtor) =
                            self.compiler.classes[fcid.0 as usize].dtor_mangled_d1.clone()
                        {
                            self.push_subobject_unwind_dtor(sub_eh_scope, f_addr, fdtor, out);
                        }
                        continue;
                    }
                    let f_sty = self.compiler.classes[fcid.0 as usize].hir_ty;
                    let mut slots = vec![(f_addr, f_sty)];
                    if whole_object_candidate {
                        slots.push((dest_ptr, sty));
                    }
                    let (val, used) = self.lower_expr_into_slots(e, &slots, scope, out)?;
                    match used {
                        Some(0) => {}
                        Some(_) => return Ok(()),
                        None => {
                            if whole_object_candidate && val.cxx_ty.decay() == own {
                                return self.copy_construct_class_at(dest_ptr, cid, &val, scope, out);
                            }
                            self.convert_construct_class_at(f_addr, fcid, &val, scope, out)?;
                        }
                    }
                    if let Some(fdtor) =
                        self.compiler.classes[fcid.0 as usize].dtor_mangled_d1.clone()
                    {
                        self.push_subobject_unwind_dtor(sub_eh_scope, f_addr, fdtor, out);
                    }
                }
                (Some(fcid), None) => {
                    let f_addr = self.address_of_lvalue(&field_lv, f_hir);
                    self.construct_class_at(f_addr, fcid, &[], is_brace, scope, out)?;
                    if let Some(fdtor) =
                        self.compiler.classes[fcid.0 as usize].dtor_mangled_d1.clone()
                    {
                        self.push_subobject_unwind_dtor(sub_eh_scope, f_addr, fdtor, out);
                    }
                }
                (None, Some(CxxExpr::InitList(raw_elems))) if matches!(fty.unqualified(), CxxType::Array(..)) => {
                    let f_addr = self.address_of_lvalue(&field_lv, f_hir);
                    self.init_array_at(f_addr, fty, raw_elems, scope, out)?;
                }
                (None, None) if is_brace && matches!(fty.unqualified(), CxxType::Array(..)) => {
                    let f_addr = self.address_of_lvalue(&field_lv, f_hir);
                    self.init_array_at(f_addr, fty, &[], scope, out)?;
                }
                (None, Some(e)) => {
                    let value = if whole_object_candidate {
                        let (val, used) =
                            self.lower_expr_into_slots(e, &[(dest_ptr, sty)], scope, out)?;
                        if used.is_some() {
                            return Ok(());
                        }
                        if val.cxx_ty.decay() == own {
                            return self.copy_construct_class_at(dest_ptr, cid, &val, scope, out);
                        }
                        self.coerce_nonclass_val(&val, fty, scope, out)?
                    } else {
                        self.lower_and_coerce_nonclass_init(e, fty, scope, out)?
                    };
                    out.push(self.push_stmt(
                        HirStmt::Assign {
                            target: field_lv,
                            value,
                        },
                        scope,
                    ));
                }
                (None, None) => {
                    if is_brace {
                        let value = self.value_init_nonclass_op(fty, f_hir, scope, out);
                        out.push(self.push_stmt(
                            HirStmt::Assign {
                                target: field_lv,
                                value,
                            },
                            scope,
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Aggregate-initialize the array object at `arr_addr` (a pointer to the array) from a braced
    /// list: leading elements from `raw_elems`, the remainder zero-initialized.
    pub(super) fn init_array_at(
        &mut self,
        arr_addr: HirOpId,
        arr_ty: &CxxType,
        raw_elems: &[CxxExpr],
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<(), String> {
        let CxxType::Array(elem_ty, len) = arr_ty.unqualified().clone() else {
            return Err("braced array initializer for a non-array type".to_string());
        };
        let elems = self.expand_init_list_elems(raw_elems)?;
        if elems.len() > len as usize {
            return Err(format!(
                "too many initializers ({}) for an array of {len} elements",
                elems.len()
            ));
        }
        let arr_hir = arr_ty.to_hir_type(
            &mut self.compiler.types,
            &self.compiler.classes,
            &self.compiler.enums,
        );
        let elem_hir = elem_ty.to_hir_type(
            &mut self.compiler.types,
            &self.compiler.classes,
            &self.compiler.enums,
        );
        let elem_ptr_hir = self.compiler.types.intern_ptr(elem_hir);
        let void_ptr = self.compiler.types.intern_ptr(HirTypeTable::VOID);
        let pname = self.fresh_tmp_name("arr_init");
        let psym = self.declare_raw_sym(pname, elem_ptr_hir, scope, false);
        let first = self.coerce_hir_op(arr_addr, elem_ptr_hir);
        out.push(self.push_stmt(
            HirStmt::VarDecl {
                sym: psym,
                init: Some(first),
            },
            scope,
        ));
        let elem_is_class_or_array = matches!(elem_ty.unqualified(), CxxType::Class(_) | CxxType::Array(..));
        if elems.len() < len as usize || elem_is_class_or_array {
            let dest_v = self.push_op(HirOpKind::Var(psym), elem_ptr_hir);
            let dest_v = self.coerce_hir_op(dest_v, void_ptr);
            let zero = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I32);
            let size = i64::from(self.compiler.types.size_of(arr_hir));
            let size_op = self.push_op(HirOpKind::ConstInt(size), HirTypeTable::U64);
            let ms = self.emit_runtime_call(
                "memset",
                void_ptr,
                &[void_ptr, HirTypeTable::I32, HirTypeTable::U64],
                &[dest_v, zero, size_op],
            );
            out.push(self.push_stmt(HirStmt::Expr(ms), scope));
        }
        let sub_eh_scope = self.push_scope(Some(scope));
        let n_explicit = elems.len();
        for idx in 0..len as usize {
            let base = self.push_op(HirOpKind::Var(psym), elem_ptr_hir);
            let index = self.push_op(HirOpKind::ConstInt(idx as i64), HirTypeTable::I64);
            let elem_lv = HirLValue::Index { base, index };
            match (elem_ty.unqualified(), elems.get(idx)) {
                (CxxType::Class(ecid), Some(e)) if !elem_ty.is_ref() => {
                    let ecid = *ecid;
                    let e_addr = self.address_of_lvalue(&elem_lv, elem_hir);
                    self.init_class_at(e_addr, ecid, e, scope, out)?;
                    if let Some(edtor) =
                        self.compiler.classes[ecid.0 as usize].dtor_mangled_d1.clone()
                    {
                        self.push_subobject_unwind_dtor(sub_eh_scope, e_addr, edtor, out);
                    }
                }
                (CxxType::Class(ecid), None) if !elem_ty.is_ref() => {
                    let ecid = *ecid;
                    let e_addr = self.address_of_lvalue(&elem_lv, elem_hir);
                    self.construct_class_at(e_addr, ecid, &[], true, scope, out)?;
                    if let Some(edtor) =
                        self.compiler.classes[ecid.0 as usize].dtor_mangled_d1.clone()
                    {
                        self.push_subobject_unwind_dtor(sub_eh_scope, e_addr, edtor, out);
                    }
                }
                (CxxType::Array(..), Some(CxxExpr::InitList(sub))) => {
                    let e_addr = self.address_of_lvalue(&elem_lv, elem_hir);
                    self.init_array_at(e_addr, &elem_ty, sub, scope, out)?;
                }
                (CxxType::Array(..), Some(_)) => {
                    return Err("nested array elements need a braced initializer".to_string());
                }
                (_, Some(e)) => {
                    let value = self.lower_and_coerce_nonclass_init(e, &elem_ty, scope, out)?;
                    out.push(self.push_stmt(
                        HirStmt::Assign {
                            target: elem_lv,
                            value,
                        },
                        scope,
                    ));
                }
                // Trailing value-initialized elements: `-1` for `T C::*` data-member pointers,
                // otherwise already zeroed by the `memset` above.
                (_, None) => {
                    if elem_ty.is_member_data_ptr() {
                        let neg_one = self.push_op(HirOpKind::ConstInt(-1), HirTypeTable::I64);
                        out.push(self.push_stmt(
                            HirStmt::Assign {
                                target: elem_lv,
                                value: neg_one,
                            },
                            scope,
                        ));
                    } else if idx >= n_explicit {
                        break;
                    }
                }
            }
        }
        self.close_scope_raii(sub_eh_scope, out, false);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn init_aggregate_trailing_field(
        &mut self,
        dest_ptr: HirOpId,
        sid: crate::hir::StructId,
        hir_field_idx: u16,
        fty: &CxxType,
        def_init: Option<&CxxExpr>,
        is_brace: bool,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<(), String> {
        let f_hir = fty.to_hir_type(
            &mut self.compiler.types,
            &self.compiler.classes,
            &self.compiler.enums,
        );
        let field_lv = HirLValue::Field {
            base: dest_ptr,
            struct_id: sid,
            field_idx: hir_field_idx,
            is_arrow: true,
        };
        if let CxxType::Class(fcid) = *fty.unqualified()
            && !fty.is_ref()
        {
            let f_addr = self.address_of_lvalue(&field_lv, f_hir);
            if let Some(de) = def_init {
                self.init_class_at(f_addr, fcid, de, scope, out)?;
            } else {
                self.construct_class_at(f_addr, fcid, &[], is_brace, scope, out)?;
            }
        } else if let Some(de) = def_init {
            let coerced = self.lower_and_coerce_nonclass_init(de, fty, scope, out)?;
            out.push(self.push_stmt(
                HirStmt::Assign {
                    target: field_lv,
                    value: coerced,
                },
                scope,
            ));
        } else if is_brace {
            let value = self.value_init_nonclass_op(fty, f_hir, scope, out);
            out.push(self.push_stmt(
                HirStmt::Assign {
                    target: field_lv,
                    value,
                },
                scope,
            ));
        }
        Ok(())
    }

    /// A mem-initializer can name an injected member directly. Select the
    /// active union variant before recursively initializing anonymous structs
    /// in declaration order, not mem-initializer-list order.
    fn init_anonymous_members(
        &mut self,
        ptr: HirOpId,
        cid: ClassId,
        inits: &[MemberInit],
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<(), String> {
        let cls = &self.compiler.classes[cid.0 as usize];
        let fields = cls.fields.clone();
        let indices = cls.field_hir_indices.clone();
        let sid = cls.struct_id;
        let mut active = None;
        if cls.is_union {
            for (i, (name, ty, _)) in fields.iter().enumerate() {
                let selected = inits.iter().any(|init| {
                    let Some(n) = init.target.as_single_ident() else { return false };
                    name == n || (name.is_empty() && matches!(ty.unqualified(), CxxType::Class(inner)
                        if self.compiler.find_field_in_hierarchy(*inner, n).is_some()))
                });
                if selected && active.replace(i).is_some() {
                    return Err("multiple initializers for anonymous union".into());
                }
            }
            active = active.or_else(|| fields.iter().position(|(_, _, def)| def.is_some()));
            if active.is_none() { return Ok(()); }
        }
        for (i, (name, ty, def)) in fields.iter().enumerate() {
            if active.is_some_and(|idx| idx != i) { continue; }
            let init = inits.iter().find(|mi| mi.target.as_single_ident() == Some(name.as_str()));
            let init_scope = self.push_scope(Some(scope));
            if let CxxType::Class(child) = *ty.unqualified() {
                let lv = HirLValue::Field { base: ptr, struct_id: sid, field_idx: indices[i], is_arrow: true };
                let addr = self.address_of_lvalue(&lv, self.compiler.classes[child.0 as usize].hir_ty);
                if name.is_empty() {
                    self.init_anonymous_members(addr, child, inits, init_scope, out)?;
                } else if let Some(mi) = init {
                    self.construct_class_at(addr, child, &mi.args, mi.is_brace, init_scope, out)?;
                } else if let Some(e) = def {
                    self.init_class_at(addr, child, e, init_scope, out)?;
                } else {
                    self.construct_class_at(addr, child, &[], false, init_scope, out)?;
                }
            } else {
                let args = init.map(|mi| self.compiler.expand_call_args(&mi.args, &self.subst_env)).transpose()?;
                let expr = args.as_ref().map(|a| CxxExpr::InitList(a.clone()));
                self.init_aggregate_trailing_field(
                    ptr, sid, indices[i], ty, expr.as_ref().or(def.as_ref()), false, init_scope, out,
                )?;
            }
            self.emit_scope_exit_raii(init_scope, out);
        }
        Ok(())
    }

    /// Coerce a lowered non-class initializer value to `target_ty` (handling 16-byte `__cxx_pmf16`
    /// member-function pointers — including `nullptr` `{0, 0}` and `Base -> Derived` `this` adjustment —
    /// as well as `-1` `nullptr` data-member pointers and scalars).
    pub(super) fn coerce_nonclass_val(
        &mut self,
        val: &LoweredVal,
        target_ty: &CxxType,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<HirOpId, String> {
        if target_ty.is_member_fn_ptr() {
            return Ok(self
                .coerce_or_materialize_pmf(val, target_ty, scope, out)?
                .op);
        }
        Ok(self.coerce_cxx_scalar(val, target_ty))
    }

    /// Lower expression `e` as an initializer for non-class `target_ty` (resolving overloaded
    /// `&Class::method` against expected PMF signature when applicable) and coerce to `target_ty`.
    pub(super) fn lower_and_coerce_nonclass_init(
        &mut self,
        e: &CxxExpr,
        target_ty: &CxxType,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<HirOpId, String> {
        if let CxxType::MemberPtr { member_ty, .. } = target_ty.unqualified()
            && let CxxType::Function(exp_ft) = member_ty.as_ref()
            && let CxxExpr::Unary {
                op: UnaryOp::AddrOf,
                expr: inner,
            } = e
            && let CxxExpr::Name(qn) = inner.as_ref()
            && let Some(mp_v) =
                self.try_lower_member_ptr_literal(qn, Some(exp_ft), scope, out)?
        {
            return Ok(self
                .coerce_or_materialize_pmf(&mp_v, target_ty, scope, out)?
                .op);
        }
        if target_ty.vector_info().is_some()
            && let CxxExpr::InitList(raw_elems) = e
        {
            let elems = self.expand_init_list_elems(raw_elems)?;
            return self.build_cxx_vector_init_op(target_ty, &elems, true, scope, out);
        }
        if let CxxExpr::InitList(items) = e {
            return match items.as_slice() {
                [] => {
                    let hir = target_ty.to_hir_type(
                        &mut self.compiler.types, &self.compiler.classes, &self.compiler.enums,
                    );
                    Ok(self.value_init_nonclass_op(target_ty, hir, scope, out))
                }
                [single] => self.lower_and_coerce_nonclass_init(single, target_ty, scope, out),
                _ => Err("too many initializers for a scalar".into()),
            };
        }
        let val = self.lower_expr(e, scope, out)?;
        self.coerce_nonclass_val(&val, target_ty, scope, out)
    }

    /// Value-initialize a non-class subobject (`-1` for `T C::*`, `{0, 0}` for `R (C::*)(Args...)`,
    /// `0` / `0.0` for arithmetic and object/function pointers).
    pub(super) fn value_init_nonclass_op(
        &mut self,
        ty: &CxxType,
        hir_ty: TypeId,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> HirOpId {
        if ty.is_member_data_ptr() {
            return self.push_op(HirOpKind::ConstInt(-1), HirTypeTable::I64);
        }
        if ty.is_member_fn_ptr() {
            let z0 = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I64);
            let z1 = self.push_op(HirOpKind::ConstInt(0), HirTypeTable::I64);
            return self.materialize_pmf_pair(z0, z1, ty.decay(), scope, out).op;
        }
        self.zero_op_for_hir(hir_ty)
    }

    pub(super) fn zero_op_for_hir(&mut self, hir_ty: TypeId) -> HirOpId {
        if matches!(self.compiler.types.get(hir_ty), HirType::Vector { .. }) {
            self.push_op(HirOpKind::Simd(crate::simd::HirSimdOp::Zero), hir_ty)
        } else if hir_ty == HirTypeTable::F32 {
            self.push_op(HirOpKind::ConstFloat(0.0), HirTypeTable::F32)
        } else if hir_ty == HirTypeTable::F64 {
            self.push_op(HirOpKind::ConstDouble(0.0), HirTypeTable::F64)
        } else {
            self.push_op(HirOpKind::ConstInt(0), hir_ty)
        }
    }

    pub(super) fn const_val_to_hir_op(&mut self, val: &ConstVal, hir_ty: TypeId) -> HirOpId {
        match val {
            ConstVal::Float(f) => {
                if hir_ty == HirTypeTable::F64 {
                    self.push_op(HirOpKind::ConstDouble(f64::from(*f)), HirTypeTable::F64)
                } else {
                    let op = self.push_op(HirOpKind::ConstFloat(*f), HirTypeTable::F32);
                    self.coerce_hir_op(op, hir_ty)
                }
            }
            ConstVal::Bool(b) => self.push_op(HirOpKind::ConstInt(i64::from(*b)), hir_ty),
            ConstVal::Int { val: v, .. } => self.push_op(HirOpKind::ConstInt(*v as i64), hir_ty),
            _ => self.zero_op_for_hir(hir_ty),
        }
    }

    pub(super) fn to_cond_op_in_scope(
        &mut self,
        val: &LoweredVal,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<HirOpId, String> {
        if matches!(val.cxx_ty.non_ref().unqualified(), CxxType::Class(_))
            && let Some(conv) =
                self.try_apply_user_conversion_op(val, &CxxType::bool_ty(), scope, out)?
        {
            return Ok(self.to_cond_op(&conv));
        }
        if val.cxx_ty.is_member_fn_ptr() {
            let (p_ptr, p_adj) = self.extract_pmf_fields(val, scope, out);
            return Ok(self.pmf_nonnull_cond_from_fields(p_ptr, p_adj));
        }
        Ok(self.to_cond_op(val))
    }

    pub(super) fn to_cond_op(&mut self, val: &LoweredVal) -> HirOpId {
        if val.cxx_ty.is_member_data_ptr() {
            let l = self.coerce_hir_op(val.op, HirTypeTable::I64);
            let neg_one = self.push_op(HirOpKind::ConstInt(-1), HirTypeTable::I64);
            return self.push_op(
                HirOpKind::Binary {
                    op: HirBinOp::Ne,
                    lhs: l,
                    rhs: neg_one,
                },
                HirTypeTable::I32,
            );
        }
        if val.cxx_ty.is_member_fn_ptr() {
            let mut discard = Vec::new();
            let (p_ptr, p_adj) = self.extract_pmf_fields(val, HirScopeId(0), &mut discard);
            return self.pmf_nonnull_cond_from_fields(p_ptr, p_adj);
        }
        let ty = self.ops[val.op.0 as usize].ty;
        if ty == HirTypeTable::I32 {
            return val.op;
        }
        if ty == HirTypeTable::I8 || ty == HirTypeTable::U8 {
            return self.coerce_hir_op(val.op, HirTypeTable::I32);
        }
        let zero = self.zero_op_for_hir(ty);
        let cmp_ty = if matches!(self.compiler.types.get(ty), HirType::Ptr(_)) {
            HirTypeTable::U64
        } else {
            ty
        };
        let l = self.coerce_hir_op(val.op, cmp_ty);
        let r = self.coerce_hir_op(zero, cmp_ty);
        self.push_op(
            HirOpKind::Binary {
                op: HirBinOp::Ne,
                lhs: l,
                rhs: r,
            },
            HirTypeTable::I32,
        )
    }

    /// Obtain a hidden `HirType::Ptr` to `val` for binding to `ref_ty` (`T&`, `const T&`, `T&&`),
    /// adjusting `Derived -> Base&` offsets and lifetime-extending prvalue temporaries to `scope`!
    pub(super) fn take_address_for_reference(
        &mut self,
        val: &LoweredVal,
        ref_ty: &CxxType,
        scope: HirScopeId,
        out: &mut Vec<HirStmtId>,
    ) -> Result<HirOpId, String> {
        let target_base = ref_ty.decay();
        let target_hir = target_base.to_hir_type(
            &mut self.compiler.types,
            &self.compiler.classes,
            &self.compiler.enums,
        );
        let ptr_hir = self.compiler.types.intern_ptr(target_hir);

        let is_derived_to_base = match (val.cxx_ty.decay(), &target_base) {
            (CxxType::Class(fcid), CxxType::Class(tcid)) if fcid != *tcid => self
                .compiler
                .is_same_or_base_of(*tcid, fcid)
                .then_some((fcid, *tcid)),
            _ => None,
        };

        let is_bitfield_lval = matches!(
            val.lval,
            Some(HirLValue::Field { field_idx, .. })
                if (field_idx & crate::hir::BITFIELD_MEMBER_FLAG) != 0
        );
        if is_bitfield_lval && ref_ty.is_lvalue_nonconst_ref() {
            return Err("cannot bind non-const lvalue reference to bit-field".to_string());
        }

        if val.is_lval && !is_bitfield_lval {
            if val.cxx_ty.decay() == target_base
                && let Some(ref lv) = val.lval
            {
                return Ok(self.address_of_lvalue(lv, target_hir));
            }
            if let Some((fcid, tcid)) = is_derived_to_base {
                let d_ptr = self.struct_addr_op(val)?;
                return Ok(self.base_subobject_ptr(d_ptr, fcid, tcid));
            }
        }
        if ref_ty.is_lvalue_nonconst_ref() {
            return Err("cannot bind non-const lvalue reference `T&` to an rvalue".to_string());
        }

        // Scalar xvalue (`static_cast<T&&>(x)`, a call returning `T&&`, a member or element of
        // a class/array rvalue): it designates an existing object, so the reference binds to THAT object, never to a copy (a copy made
        // here would dangle once returned, and writes through the reference would be lost).
        if !is_bitfield_lval
            && !matches!(target_base, CxxType::Class(_))
            && val.cxx_ty.decay() == target_base
            && let Some(
                ref lv @ (HirLValue::Deref(_) | HirLValue::Field { .. } | HirLValue::Index { .. }),
            ) = val.lval
        {
            return Ok(self.address_of_lvalue(lv, target_hir));
        }

        // Class rvalue already living in storage (`Temp(42)` or `make_temp()`): bind directly
        // and hoist its destructor lifetime to `scope` if it was a fresh prvalue temporary!
        if matches!(target_base, CxxType::Class(_)) {
            if val.cxx_ty.decay() == target_base
                && let Some(ref lv) = val.lval
            {
                if let Some(tmp_sym) = self.adopt_prvalue_temp(val) {
                    self.hoist_raii_sym_to_scope(tmp_sym, scope);
                }
                return Ok(self.address_of_lvalue(lv, target_hir));
            }
            if let Some((fcid, tcid)) = is_derived_to_base
                && val.lval.is_some()
            {
                if let Some(tmp_sym) = self.adopt_prvalue_temp(val) {
                    self.hoist_raii_sym_to_scope(tmp_sym, scope);
                }
                let d_ptr = self.struct_addr_op(val)?;
                return Ok(self.base_subobject_ptr(d_ptr, fcid, tcid));
            }
        }

        // Materialize scalar rvalue temporary in `scope` for `const T&` / `T&&`!
        let tmp_name = self.fresh_tmp_name("ref_tmp");
        let tmp_sym = self.declare_raw_sym(tmp_name, target_hir, scope, false);
        self.symbols[tmp_sym.0 as usize].address_taken = true;
        if let CxxType::Class(tcid) = *target_base.unqualified()
            && val.cxx_ty.decay() != target_base
        {
            // `const T&` / `T&&` bound to a temporary `T` converted from another type
            // (converting constructor, conversion function or derived-to-base slice).
            out.push(self.push_stmt(
                HirStmt::VarDecl {
                    sym: tmp_sym,
                    init: None,
                },
                scope,
            ));
            let dest = self.addr_of_sym(tmp_sym);
            self.convert_construct_class_at(dest, tcid, val, scope, out)?;
            self.register_raii_if_needed(scope, tmp_sym, &target_base);
            return Ok(self.addr_of_sym(tmp_sym));
        }
        let init_op = if matches!(target_base.unqualified(), CxxType::Class(_)) {
            val.op
        } else {
            self.coerce_cxx_scalar(val, &target_base)
        };
        out.push(self.push_stmt(
            HirStmt::VarDecl {
                sym: tmp_sym,
                init: Some(init_op),
            },
            scope,
        ));
        self.register_raii_if_needed(scope, tmp_sym, &target_base);
        let vop = self.push_op(HirOpKind::Var(tmp_sym), target_hir);
        Ok(self.push_op(
            HirOpKind::Unary {
                op: HirUnaryOp::AddrOf,
                arg: vop,
            },
            ptr_hir,
        ))
    }

    pub(super) fn address_of_lvalue(&mut self, lv: &HirLValue, elem_hir_ty: TypeId) -> HirOpId {
        let ptr_ty = self.compiler.types.intern_ptr(elem_hir_ty);
        match lv {
            HirLValue::Var(sym) => {
                self.symbols[sym.0 as usize].address_taken = true;
                let vop = self.push_op(HirOpKind::Var(*sym), elem_hir_ty);
                self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::AddrOf,
                        arg: vop,
                    },
                    ptr_ty,
                )
            }
            HirLValue::GlobalVar(name) => {
                let gop = self.push_op(HirOpKind::GlobalVar(name.clone()), elem_hir_ty);
                self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::AddrOf,
                        arg: gop,
                    },
                    ptr_ty,
                )
            }
            HirLValue::Deref(ptr_op) => *ptr_op,
            HirLValue::Index { base, index } => {
                let elem = self.push_op(
                    HirOpKind::Index {
                        base: *base,
                        index: *index,
                    },
                    elem_hir_ty,
                );
                self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::AddrOf,
                        arg: elem,
                    },
                    ptr_ty,
                )
            }
            HirLValue::Field {
                base,
                struct_id,
                field_idx,
                ..
            } => {
                debug_assert_eq!(
                    *field_idx & crate::hir::BITFIELD_MEMBER_FLAG,
                    0,
                    "cannot take byte address of bit-field"
                );
                let byte_off = self.compiler.types.structs[struct_id.0 as usize]
                    .layout
                    .field_offsets[*field_idx as usize];
                let i8_ptr = self.compiler.types.intern_ptr(HirTypeTable::I8);
                let base_i8 = self.coerce_hir_op(*base, i8_ptr);
                let idx =
                    self.push_op(HirOpKind::ConstInt(i64::from(byte_off)), HirTypeTable::I64);
                let byte_elem = self.push_op(
                    HirOpKind::Index {
                        base: base_i8,
                        index: idx,
                    },
                    HirTypeTable::I8,
                );
                let raw_addr = self.push_op(
                    HirOpKind::Unary {
                        op: HirUnaryOp::AddrOf,
                        arg: byte_elem,
                    },
                    i8_ptr,
                );
                self.coerce_hir_op(raw_addr, ptr_ty)
            }
        }
    }
}

pub(super) fn inspect_auto_qualifiers(
    mut ty: &CxxTypeExpr,
) -> (bool, bool, bool, bool, Option<CxxQualName>) {
    let mut is_lref = false;
    let mut is_rref = false;
    let mut is_const = false;
    loop {
        match ty {
            CxxTypeExpr::LValueRef(i) => {
                is_lref = true;
                ty = i;
            }
            CxxTypeExpr::RValueRef(i) => {
                is_rref = true;
                ty = i;
            }
            CxxTypeExpr::Const(i) => {
                is_const = true;
                ty = i;
            }
            CxxTypeExpr::Volatile(i) => {
                ty = i;
            }
            CxxTypeExpr::Auto => return (true, is_lref, is_rref, is_const, None),
            CxxTypeExpr::AutoConstrained(qn) => {
                return (true, is_lref, is_rref, is_const, Some(qn.clone()));
            }
            _ => return (false, false, false, false, None),
        }
    }
}

impl<B: ComputeBackend + Clone> CxxCompiler<B> {
    /// Detect whether a top-level local variable in `body_stmts` is eligible for Named Return
    /// Value Optimization (NRVO) directly into `*__sret`:
    /// - Function returns `RetAbi::SretPtr` of class `ret_cid`
    /// - Exactly one top-level non-ref, non-array `VarDecl` of `ret_cid` named `V`
    /// - No parameter or inner `VarDecl` shadows `V`
    /// - At least one `return` statement exists, and EVERY `return` in `body_stmts` returns `V`!
    fn detect_nrvo_candidate(
        &mut self,
        body_stmts: &[CxxStmt],
        ret_cxx_ty: &CxxType,
        param_names: &[String],
        ns: &[String],
        enclosing_class: Option<ClassId>,
        env: &TemplateSubstEnv,
    ) -> Option<String> {
        let CxxType::Class(ret_cid) = *ret_cxx_ty.unqualified() else {
            return None;
        };
        if ret_cxx_ty.is_ref() {
            return None;
        }
        let mut return_ident: Option<String> = None;
        let mut saw_return = false;
        if !collect_uniform_return_ident(body_stmts, &mut return_ident, &mut saw_return)
            || !saw_return
        {
            return None;
        }
        let cand = return_ident?;
        if param_names.iter().any(|p| p == &cand) {
            return None;
        }

        // Must be declared once at top level of `body_stmts` with type `Class(ret_cid)`, never
        // shadowed, and no `return` may precede `cand`'s declaration (which would refer to a
        // member or outer entity named `cand`, NOT this local!).
        let mut top_matches = 0usize;
        let mut declared = false;
        for st in body_stmts {
            match st {
                CxxStmt::VarDecl {
                    is_constexpr: false,
                    storage: CxxVarStorage::Auto,
                    ty,
                    name,
                    array_dims,
                    align_specs,
                    ..
                } if name == &cand && array_dims.is_empty() => {
                    if !align_specs.is_empty() {
                        return None;
                    }
                    let (resolved, eff_align) = self
                        .resolve_type_with_effective_align(ty, ns, enclosing_class, env)
                        .ok()?;
                    let nat_align = self
                        .types
                        .align_of(self.classes[ret_cid.0 as usize].hir_ty)
                        .max(1);
                    if eff_align > nat_align
                        || resolved.is_ref()
                        || resolved.decay() != CxxType::Class(ret_cid)
                    {
                        return None;
                    }
                    top_matches += 1;
                    declared = true;
                }
                CxxStmt::VarDecl { name, .. } if name == &cand => return None,
                other => {
                    if stmt_declares_var_named(other, &cand) {
                        return None;
                    }
                    if !declared && stmt_contains_return(other) {
                        return None;
                    }
                }
            }
        }
        (top_matches == 1).then_some(cand)
    }

    pub(super) fn lower_single_func_instance(&mut self, fid: FuncInstanceId) -> Result<(), String> {
        let fi = self.func_instances[fid.0 as usize].clone();
        let ast = self.func_asts[fi.ast_idx].clone();
        let Some(ref body_stmts) = ast.body else {
            return Ok(());
        };

        let hir_ret_ty = match fi.ret_abi {
            RetAbi::Void => HirTypeTable::VOID,
            RetAbi::SretPtr { struct_ty } => self.types.intern_ptr(struct_ty),
            RetAbi::RegStruct { struct_ty } => struct_ty,
            RetAbi::Scalar(t) => t,
        };

        let nrvo_candidate = if matches!(fi.ret_abi, RetAbi::SretPtr { .. })
            && matches!(ast.special, FuncSpecialKind::Normal | FuncSpecialKind::Operator(_))
        {
            self.detect_nrvo_candidate(
                body_stmts,
                &fi.ret_cxx_ty,
                &fi.expanded_param_names,
                &ast.ns_path,
                fi.enclosing_class,
                &fi.subst_env,
            )
        } else {
            None
        };

        let is_destructor_fn = matches!(ast.special, FuncSpecialKind::Destructor);

        let lexical_class = fi.enclosing_class.or_else(|| self.func_friend_class.get(&fi.ast_idx).copied());
        let mut lowerer = FuncLowerer {
            compiler: self,
            inst_id: fid,
            ns_path: ast.ns_path.clone(),
            enclosing_class: lexical_class,
            func_exec_space: fi.exec_space,
            is_destructor_fn,
            subst_env: fi.subst_env.clone(),
            ret_cxx_ty: fi.ret_cxx_ty.clone(),
            ret_abi: fi.ret_abi,
            hir_ret_ty,
            sret_sym: None,
            this_sym: None,
            in_default_argument: false,
            body_root_scope: None,
            nrvo_candidate,
            nrvo_active: false,
            symbols: Vec::new(),
            ops: Vec::new(),
            call_args: Vec::new(),
            stmts: Vec::new(),
            block_items: Vec::new(),
            inline_asms: Vec::new(),
            ast_parents: Vec::new(),
            ast_is_scope: Vec::new(),
            scope_vars: Vec::new(),
            block_globals: Default::default(),
            scope_consts: Vec::new(),
            scope_aliases: Vec::new(),
            scope_alias_alignments: Vec::new(),
            scope_raii: Vec::new(),
            loop_stack: Vec::new(),
            jumps: body_stmts
                .iter()
                .any(CxxStmt::has_label_or_goto)
                .then(Default::default),
            prvalue_temps: FxHashSet::default(),
            expr_depth: 0,
            result_slots: Vec::new(),
            next_slot_offer: 0,
            tmp_counter: 0,
            var_decl_backing_scope: None,
            eh_slots: None,
            eh_type_filters: Vec::new(),
        };

        let root_scope = lowerer.push_scope(None);
        let mut hir_params: Vec<HirSymId> = Vec::new();
        let mut prologue_stmts: Vec<HirStmtId> = Vec::new();

        // 1. Hidden `__sret` parameter 0 if `RetAbi::SretPtr`!
        if let RetAbi::SretPtr { struct_ty } = fi.ret_abi {
            let pty = lowerer.compiler.types.intern_ptr(struct_ty);
            let sret = lowerer.declare_raw_sym("__sret".to_string(), pty, root_scope, true);
            hir_params.push(sret);
            lowerer.sret_sym = Some(sret);
        }

        // 2. Implicit `this` pointer parameter!
        if let Some(this_pty) = fi.this_hir_ty {
            let tsym = lowerer.declare_raw_sym("this".to_string(), this_pty, root_scope, true);
            hir_params.push(tsym);
            lowerer.this_sym = Some(tsym);
        }

        // 3. Marshal incoming parameters according to `ParamAbi`!
        for ((pname, p_cxx_ty), p_abi) in fi
            .expanded_param_names
            .iter()
            .zip(fi.param_cxx_tys.iter())
            .zip(fi.param_abis.iter())
        {
            match *p_abi {
                ParamAbi::Scalar(hty) | ParamAbi::TrivialByValStruct(hty) => {
                    let psym = lowerer.declare_raw_sym(pname.clone(), hty, root_scope, true);
                    hir_params.push(psym);
                    lowerer.register_local_var(
                        root_scope,
                        pname.clone(),
                        LocalVar {
                            sym: psym,
                            cxx_ty: p_cxx_ty.clone(),
                            is_ref_storage: p_cxx_ty.is_ref(),
                            is_indirect_val_param: false,
                            is_nrvo_sret: false,
                            is_array_ptr: false,
                        },
                    );
                }
                ParamAbi::IndirectStruct { struct_ty } => {
                    let pty = lowerer.compiler.types.intern_ptr(struct_ty);
                    let ptr_sym = lowerer.declare_raw_sym(pname.clone(), pty, root_scope, true);
                    hir_params.push(ptr_sym);
                    lowerer.register_local_var(
                        root_scope,
                        pname.clone(),
                        LocalVar {
                            sym: ptr_sym,
                            cxx_ty: CxxType::LValueRef(Box::new(p_cxx_ty.decay())),
                            is_ref_storage: true,
                            is_indirect_val_param: true,
                            is_nrvo_sret: false,
                            is_array_ptr: false,
                        },
                    );
                }
            }
        }

        // 4a. For Destructors (`~Class()`), set `this->__vptr = &_ZTV<Class> + 16` on entry!
        if is_destructor_fn
            && let (Some(cid), Some(tsym)) = (fi.enclosing_class, lowerer.this_sym)
            && lowerer.compiler.classes[cid.0 as usize].is_polymorphic
        {
            let this_pty = lowerer.symbols[tsym.0 as usize].ty;
            let this_ptr = lowerer.push_op(HirOpKind::Var(tsym), this_pty);
            lowerer.emit_store_vptr(this_ptr, cid, root_scope, &mut prologue_stmts);
        }

        // 4b. For Constructors (`FuncSpecialKind::Constructor { inits }`):
        //     (1) Chain `Base` constructor first,
        //     (2) Store `this->__vptr = &_ZTV<Class> + 16` if polymorphic,
        //     (3) Initialize own fields in declaration order (cleaning up any init-expr temporaries!).
        if let FuncSpecialKind::Constructor { ref inits } = ast.special
            && let (Some(cid), Some(tsym)) = (fi.enclosing_class, lowerer.this_sym)
        {
            let sid = lowerer.compiler.classes[cid.0 as usize].struct_id;
            let bases: Vec<_> = lowerer.compiler.classes[cid.0 as usize].direct_bases().collect();
            let cls_field_indices =
                lowerer.compiler.classes[cid.0 as usize].field_hir_indices.clone();
            let cls_fields = lowerer.compiler.classes[cid.0 as usize].fields.clone();
            let this_pty = lowerer.symbols[tsym.0 as usize].ty;

            // (1) Base subobject constructor chaining!
            for base_cid in bases {
                let base_name = lowerer.compiler.classes[base_cid.0 as usize].name.clone();
                let base_init = inits.iter().find(|mi| {
                    let is_own_field = mi
                        .target
                        .as_single_ident()
                        .is_some_and(|s| cls_fields.iter().any(|(fnm, _, _)| fnm == s));
                    if is_own_field {
                        return false;
                    }
                    if mi.target.as_single_ident() == Some(base_name.as_str())
                    {
                        return true;
                    }
                    lowerer
                        .resolve_local_or_global_type(
                            &CxxTypeExpr::Named(mi.target.clone()),
                            root_scope,
                        )
                        .ok()
                        .is_some_and(|t| t.unqualified() == &CxxType::Class(base_cid))
                });
                let init_scope = lowerer.push_scope(Some(root_scope));
                let this_ptr = lowerer.push_op(HirOpKind::Var(tsym), this_pty);
                let base_ptr = lowerer.base_subobject_ptr(this_ptr, cid, base_cid);
                let (b_args, b_brace): (&[CxxCallArg], bool) = match base_init {
                    Some(mi) => (&mi.args, mi.is_brace),
                    None => (&[], false),
                };
                lowerer.construct_class_at(
                    base_ptr,
                    base_cid,
                    b_args,
                    b_brace,
                    init_scope,
                    &mut prologue_stmts,
                )?;
                lowerer.emit_scope_exit_raii(init_scope, &mut prologue_stmts);
                if let Some(base_dtor) = lowerer.compiler.classes[base_cid.0 as usize]
                    .dtor_mangled_d2
                    .clone()
                    .or_else(|| {
                        lowerer.compiler.classes[base_cid.0 as usize]
                            .dtor_mangled_d1
                            .clone()
                    })
                {
                    lowerer.push_raii_action(
                        root_scope,
                        super::lower_stmt::RaiiAction::UnwindOnlyThisBase {
                            cid,
                            base_cid,
                            dtor: base_dtor,
                        },
                    );
                }
            }

            // (2) Primary `vptr` initialization (overwriting `Base`'s `vptr` with `Derived`'s `_ZTV`)!
            if lowerer.compiler.classes[cid.0 as usize].is_polymorphic {
                let this_ptr = lowerer.push_op(HirOpKind::Var(tsym), this_pty);
                lowerer.emit_store_vptr(this_ptr, cid, root_scope, &mut prologue_stmts);
            }

            // (3) Own data members in declaration order!
            for (fidx, (fname, fty, def_e)) in cls_fields.iter().enumerate() {
                let hir_fidx = cls_field_indices[fidx];
                let mem_init = inits
                    .iter()
                    .find(|mi| mi.target.as_single_ident() == Some(fname.as_str()));
                let init_scope = lowerer.push_scope(Some(root_scope));
                let this_ptr = lowerer.push_op(HirOpKind::Var(tsym), this_pty);

                if !fty.is_ref()
                    && let CxxType::Class(sub_cid) = *fty.unqualified()
                {
                    let sub_hir = lowerer.compiler.classes[sub_cid.0 as usize].hir_ty;
                    let sub_addr = lowerer.address_of_lvalue(
                        &HirLValue::Field {
                            base: this_ptr,
                            struct_id: sid,
                            field_idx: hir_fidx,
                            is_arrow: true,
                        },
                        sub_hir,
                    );
                    if fname.is_empty() {
                        lowerer.init_anonymous_members(sub_addr, sub_cid, inits, init_scope, &mut prologue_stmts)?;
                        lowerer.emit_scope_exit_raii(init_scope, &mut prologue_stmts);
                        continue;
                    }
                    match (mem_init, def_e) {
                        (None, Some(de)) => lowerer.init_class_at(
                            sub_addr,
                            sub_cid,
                            de,
                            init_scope,
                            &mut prologue_stmts,
                        )?,
                        _ => {
                            let (raw_sub_args, is_br): (&[CxxCallArg], bool) =
                                mem_init.map_or((&[], false), |mi| (mi.args.as_slice(), mi.is_brace));
                            lowerer.construct_class_at(
                                sub_addr,
                                sub_cid,
                                raw_sub_args,
                                is_br,
                                init_scope,
                                &mut prologue_stmts,
                            )?;
                        }
                    }
                    lowerer.emit_scope_exit_raii(init_scope, &mut prologue_stmts);
                    if let Some(sub_dtor) = lowerer.compiler.classes[sub_cid.0 as usize]
                        .dtor_mangled_d1
                        .clone()
                    {
                        lowerer.push_raii_action(
                            root_scope,
                            super::lower_stmt::RaiiAction::UnwindOnlyThisField {
                                struct_id: sid,
                                field_idx: hir_fidx,
                                sub_hir_ty: sub_hir,
                                dtor: sub_dtor,
                            },
                        );
                    }
                    continue;
                }

                if let Some(minit) = mem_init {
                    let exp = lowerer
                        .compiler
                        .expand_call_args(&minit.args, &lowerer.subst_env)?;
                    let rhs_op = if let Some(first_e) = exp.first() {
                        if fty.is_ref() {
                            let val =
                                lowerer.lower_expr(first_e, init_scope, &mut prologue_stmts)?;
                            lowerer.take_address_for_reference(
                                &val,
                                fty,
                                root_scope,
                                &mut prologue_stmts,
                            )?
                        } else {
                            lowerer.lower_and_coerce_nonclass_init(
                                first_e,
                                fty,
                                init_scope,
                                &mut prologue_stmts,
                            )?
                        }
                    } else {
                        let f_hir = fty.to_hir_type(
                            &mut lowerer.compiler.types,
                            &lowerer.compiler.classes,
                            &lowerer.compiler.enums,
                        );
                        lowerer.value_init_nonclass_op(fty, f_hir, init_scope, &mut prologue_stmts)
                    };
                    prologue_stmts.push(lowerer.push_stmt(
                        HirStmt::Assign {
                            target: HirLValue::Field {
                                base: this_ptr,
                                struct_id: sid,
                                field_idx: hir_fidx,
                                is_arrow: true,
                            },
                            value: rhs_op,
                        },
                        root_scope,
                    ));
                } else if let Some(de) = def_e {
                    let rhs_op = lowerer.lower_and_coerce_nonclass_init(
                        de,
                        fty,
                        init_scope,
                        &mut prologue_stmts,
                    )?;
                    prologue_stmts.push(lowerer.push_stmt(
                        HirStmt::Assign {
                            target: HirLValue::Field {
                                base: this_ptr,
                                struct_id: sid,
                                field_idx: hir_fidx,
                                is_arrow: true,
                            },
                            value: rhs_op,
                        },
                        root_scope,
                    ));
                }
                lowerer.emit_scope_exit_raii(init_scope, &mut prologue_stmts);
            }
        }

        // 5. Lower function body in a dedicated body child scope under `root_scope`!
        let body_scope = lowerer.push_scope(Some(root_scope));
        lowerer.body_root_scope = Some(body_scope);
        let mut all_stmts = prologue_stmts;
        let body_ids = lowerer.lower_block_in_scope(body_stmts, body_scope)?;
        let ended_ret = lowerer.stmt_ends_with_unconditional_return(&body_ids);
        all_stmts.extend(body_ids);
        lowerer.close_scope_raii(root_scope, &mut all_stmts, !ended_ret);
        if !ended_ret && is_destructor_fn {
            lowerer.emit_destructor_member_and_base_cleanup(root_scope, &mut all_stmts);
        }

        let mut body_slice = lowerer.pack_slice(&all_stmts);
        lowerer.resolve_gotos(&mut body_slice)?;
        let scope_euler = build_euler_tour(
            &lowerer.ast_parents,
            &lowerer.ast_is_scope,
            &lowerer.compiler.backend,
        );

        let hir_func = HirFunc {
            name: fi.mangled_name.clone(),
            exec_space: fi.exec_space,
            linkage: fi.linkage,
            ret_ty: lowerer.hir_ret_ty,
            params: hir_params,
            symbols: lowerer.symbols,
            ops: lowerer.ops,
            call_args: lowerer.call_args,
            stmts: lowerer.stmts,
            block_items: lowerer.block_items,
            body_slice,
            inline_asms: lowerer.inline_asms,
            scope_euler,
            has_sret: lowerer.sret_sym.is_some(),
            launch_bounds: fi.launch_bounds,
        };

        if let Some(ref alias_sym) = fi.secondary_alias_name
            && matches!(fi.exec_space, ExecSpace::Host | ExecSpace::HostDevice)
        {
            let mut alias_fn = hir_func.clone();
            alias_fn.name = alias_sym.clone();
            alias_fn.exec_space = ExecSpace::Host;
            self.lowered_funcs.push(alias_fn);
        }

        self.lowered_funcs.push(hir_func);
        Ok(())
    }
}

fn collect_uniform_return_ident(
    stmts: &[CxxStmt],
    ident: &mut Option<String>,
    saw_return: &mut bool,
) -> bool {
    for st in stmts {
        match st {
            CxxStmt::Return(Some(CxxExpr::Name(qn))) => {
                let Some(s) = qn.as_single_ident() else {
                    return false;
                };
                *saw_return = true;
                match ident {
                    None => *ident = Some(s.to_string()),
                    Some(prev) if prev == s => {}
                    Some(_) => return false,
                }
            }
            CxxStmt::Return(_) => return false,
            CxxStmt::Block(inner) | CxxStmt::DeclGroup(inner) => {
                if !collect_uniform_return_ident(inner, ident, saw_return) {
                    return false;
                }
            }
            CxxStmt::If {
                then_branch,
                else_branch,
                ..
            } => {
                if !collect_uniform_return_ident(
                    std::slice::from_ref(then_branch.as_ref()),
                    ident,
                    saw_return,
                ) {
                    return false;
                }
                if let Some(eb) = else_branch
                    && !collect_uniform_return_ident(
                        std::slice::from_ref(eb.as_ref()),
                        ident,
                        saw_return,
                    )
                {
                    return false;
                }
            }
            CxxStmt::While { body, .. }
            | CxxStmt::DoWhile { body, .. }
            | CxxStmt::For { body, .. } => {
                if !collect_uniform_return_ident(
                    std::slice::from_ref(body.as_ref()),
                    ident,
                    saw_return,
                ) {
                    return false;
                }
            }
            CxxStmt::Switch { body, .. } => {
                if !collect_uniform_return_ident(body, ident, saw_return) {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

fn stmt_declares_var_named(stmt: &CxxStmt, target: &str) -> bool {
    match stmt {
        CxxStmt::VarDecl { name, .. } => name == target,
        CxxStmt::Block(inner) | CxxStmt::DeclGroup(inner) => {
            inner.iter().any(|s| stmt_declares_var_named(s, target))
        }
        CxxStmt::If {
            then_branch,
            else_branch,
            ..
        } => {
            stmt_declares_var_named(then_branch, target)
                || else_branch
                    .as_ref()
                    .is_some_and(|e| stmt_declares_var_named(e, target))
        }
        CxxStmt::While { body, .. } | CxxStmt::DoWhile { body, .. } => {
            stmt_declares_var_named(body, target)
        }
        CxxStmt::Switch { body, .. } => body.iter().any(|s| stmt_declares_var_named(s, target)),
        CxxStmt::For { init, body, .. } => {
            init.as_ref()
                .is_some_and(|i| stmt_declares_var_named(i, target))
                || stmt_declares_var_named(body, target)
        }
        _ => false,
    }
}

fn stmt_contains_return(stmt: &CxxStmt) -> bool {
    match stmt {
        CxxStmt::Return(_) => true,
        CxxStmt::Block(inner) | CxxStmt::DeclGroup(inner) => inner.iter().any(stmt_contains_return),
        CxxStmt::If {
            then_branch,
            else_branch,
            ..
        } => {
            stmt_contains_return(then_branch)
                || else_branch
                    .as_ref()
                    .is_some_and(|e| stmt_contains_return(e))
        }
        CxxStmt::While { body, .. }
        | CxxStmt::DoWhile { body, .. }
        | CxxStmt::For { body, .. } => stmt_contains_return(body),
        CxxStmt::Switch { body, .. } => body.iter().any(stmt_contains_return),
        _ => false,
    }
}
