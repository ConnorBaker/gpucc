use super::*;
use crate::cxx_frontend::ast::CxxParsedUnit;
use crate::cxx_frontend::cursor::{TokCursor, lex_cxx_source};
use crate::cxx_frontend::parser_decl::CxxParser;
use crate::dyck::analyze_delimiters;
use gpucc_algebra::SequentialBackend;
use gpucc_ir::mir::SymLinkage;

fn parse(src: &str) -> CxxParsedUnit {
    let tokens = lex_cxx_source(src, &SequentialBackend);
    let dyck = analyze_delimiters(&tokens, &SequentialBackend).unwrap();
    let mut cursor = TokCursor::new(src, &tokens, &dyck, 0, tokens.len());
    let mut unit = CxxParsedUnit::default();
    CxxParser::new(0)
        .parse_unit(&mut cursor, &mut unit)
        .unwrap();
    unit
}

#[test]
fn nested_cache_only_probes_replay_in_reverse() {
    let mut c = CxxCompiler::new_with_target(SequentialBackend, false);
    let key = ("value".to_string(), Vec::new());
    c.set_const("k".into(), ConstVal::i32(1));
    c.push_func_decl("f".into(), 0);
    c.push_class_decl("C".into(), 0);
    c.push_var_decl("v".into(), 0);
    let global = ("g".into(), CxxType::bool_ty(), HirTypeTable::I8);
    c.cxx_global_vars.push(global.clone());
    c.push_base_layout(ClassId(0), (ClassId(1), Vec::new()));
    assert!(c.mark_rtti("old"));
    assert!(c.undo.is_empty());
    c.probe_only(|outer| {
        outer.set_const("k".into(), ConstVal::i32(2));
        outer.cache_alias("A".into(), CxxType::bool_ty());
        outer.push_func_decl("f".into(), 1);
        outer.push_class_decl("C".into(), 1);
        outer.push_var_decl("v".into(), 1);
        outer.replace_global(0, ("g".into(), CxxType::i32_ty(), HirTypeTable::I32));
        outer.push_base_layout(ClassId(0), (ClassId(2), Vec::new()));
        outer
            .try_substitution(|inner| {
                inner.set_const("k".into(), ConstVal::i32(3));
                inner.cache_alias("A".into(), CxxType::void());
                inner.set_alignment("A".into(), (16, false));
                inner.cache_variable(key.clone(), (CxxType::bool_ty(), ConstVal::Bool(true)));
                inner.push_func_decl("f".into(), 2);
                inner.push_class_decl("C".into(), 2);
                inner.push_var_decl("v".into(), 2);
                inner.replace_global(0, ("g2".into(), CxxType::bool_ty(), HirTypeTable::I8));
                assert_eq!(inner.take_base_layouts(ClassId(0)).unwrap().len(), 2);
                inner.push_base_layout(ClassId(0), (ClassId(3), Vec::new()));
                assert!(!inner.mark_rtti("old"));
                assert!(inner.mark_rtti("new"));
                inner.total_template_calls += 1;
                Some(())
            })
            .unwrap();
        outer.probe_only(|probe| {
            probe.set_const("k".into(), ConstVal::i32(4));
            probe.push_func_decl("f".into(), 3);
        });
        assert_eq!(outer.const_env.get_const("k"), Some(&ConstVal::i32(3)));
        assert_eq!(outer.func_by_short_name["f"], [0, 1, 2]);
        assert_eq!(outer.class_groups["C"], [0, 1, 2]);
        assert_eq!(outer.var_template_groups["v"], [0, 1, 2]);
        assert_eq!(outer.cxx_global_vars[0].0, "g2");
        assert_eq!(outer.resolved_aliases["A"], CxxType::void());
        assert!(outer.substitutions.last().unwrap().types.is_none());
    });
    assert_eq!(c.const_env.get_const("k"), Some(&ConstVal::i32(1)));
    assert_eq!(c.func_by_short_name["f"], [0]);
    assert_eq!(c.class_groups["C"], [0]);
    assert_eq!(c.var_template_groups["v"], [0]);
    assert_eq!(c.cxx_global_vars, [global]);
    assert_eq!(c.pending_base_layouts[&ClassId(0)].len(), 1);
    assert_eq!(c.pending_base_layouts[&ClassId(0)][0].0, ClassId(1));
    assert!(c.resolved_aliases.is_empty());
    assert!(c.alias_alignments.is_empty());
    assert!(c.var_template_cache.is_empty());
    assert!(c.emitted_rtti.contains("old") && !c.emitted_rtti.contains("new"));
    assert_eq!(c.total_template_calls, 0);
    assert!(c.undo.is_empty());
}

#[test]
fn failed_parent_undoes_committed_child_declarations() {
    let src = r#"
        template<class T> struct Impl {
            enum Kind { kind = 9 };
            static constexpr int value = 5;
            struct Child {};
            template<class U> static constexpr int marker = 11;
            friend int hidden(Impl) { return 1; }
            virtual int read() { return 2; }
        };
        struct Owner {
            using Delayed = Impl<int>;
            using Another = Impl<int>;
        };
        int work(int);
        inline int work(int n) { return n; }
        constexpr int next(int n) { return n + 1; }
        extern int imported;
    "#;
    let mut unit = parse(src);
    let mut c = CxxCompiler::new_with_target(SequentialBackend, false);
    for ast in unit.classes {
        c.push_class_decl(ast.name.clone(), c.class_asts.len());
        c.class_asts.push(ast);
    }
    c.func_asts = unit.funcs;
    c.defer_extern("imported".into(), unit.global_vars.pop().unwrap());
    let env = TemplateSubstEnv::default();
    let owner = c
        .instantiate_or_get_class("Owner", None, &[], None, &env)
        .unwrap();
    let fid = c.get_or_queue_func_instance(0, None, &[]).unwrap();
    let initial_type_count = c.types.types.len();
    let resolve = |cx: &mut CxxCompiler<_>, name: &str| {
        cx.lookup_class_member_type(owner, name, None, &[], None, &env)
            .unwrap()
            .unwrap()
    };
    c.try_substitution(|outer| {
        // Modify both existing records *before* the first HIR mutation. The
        // child then takes two full snapshots of the same class, on top of
        // the parent's narrower copy-info entry.
        outer.class_copy_info(owner);
        assert_eq!(outer.get_or_queue_func_instance(1, None, &[]).unwrap(), fid);
        assert_eq!(
            outer.func_instances[fid.0 as usize].linkage,
            SymLinkage::Weak
        );
        assert!(outer.substitutions.last().unwrap().types.is_none());
        outer
            .try_substitution(|inner| {
                let ty = resolve(inner, "Delayed");
                assert!(matches!(ty, CxxType::Class(_)));
                assert_eq!(resolve(inner, "Another"), ty);
                inner.function_mut(fid).linkage = SymLinkage::Local;
                let next = inner.get_or_queue_func_instance(2, None, &[]).unwrap();
                inner.ensure_constexpr_func_registered(next).unwrap();
                assert!(
                    inner
                        .resolve_cxx_global_var_fq(&[], "imported", true)
                        .unwrap()
                        .is_some()
                );
                Some(())
            })
            .unwrap();
        let saved = outer.substitutions.last().unwrap().types.as_ref().unwrap();
        assert_eq!(saved.types.len(), initial_type_count);
        assert!(outer.types.types.len() > initial_type_count);
        assert_eq!(
            outer.func_instances[fid.0 as usize].linkage,
            SymLinkage::Local
        );
        assert!(outer.func_instances[fid.0 as usize].has_body);
        assert!(outer.classes[owner.0 as usize].copy_info.is_some());
        assert!(!outer.const_env.funcs.is_empty());
        assert!(!outer.emitted_vtables.is_empty());
        assert!(!outer.emitted_rtti.is_empty());
        assert!(!outer.func_friend_class.is_empty());
        assert!(!outer.var_template_groups.is_empty());
        assert!(!outer.const_decl_tys.is_empty());
        None::<()>
    });
    let cls = &c.classes[owner.0 as usize];
    assert!(cls.copy_info.is_none());
    for name in ["Delayed", "Another"] {
        assert!(cls.deferred_aliases.contains_key(name));
        assert!(!cls.type_aliases.contains_key(name));
    }
    assert_eq!(c.classes.len(), 1);
    assert_eq!(c.class_asts.len(), 2);
    assert_eq!(c.class_groups.len(), 2);
    assert_eq!(c.class_cache.len(), 1);
    assert!(c.class_template_owners.is_empty());
    assert!(c.var_template_groups.is_empty() && c.var_template_asts.is_empty());
    assert_eq!(c.func_asts.len(), 3);
    assert!(c.func_by_short_name.is_empty() && c.func_friend_class.is_empty());
    assert_eq!(c.func_instances.len(), 1);
    assert_eq!(c.func_inst_by_key.len(), 1);
    let f = &c.func_instances[fid.0 as usize];
    assert!(!f.has_body && f.ast_idx == 0 && f.linkage == SymLinkage::Global);
    assert!(c.pending_func_queue.is_empty() && c.unique_template_insts.is_empty());
    assert!(c.emitted_vtables.is_empty() && c.emitted_rtti.is_empty());
    assert!(c.enums.is_empty() && c.enum_by_fq.is_empty());
    assert!(c.const_decl_tys.is_empty() && c.const_env.constants.is_empty());
    assert!(c.const_env.funcs.is_empty());
    assert!(c.pending_extern_vars.contains_key("imported"));
    assert!(
        c.globals.is_empty() && c.cxx_global_vars.is_empty() && c.cxx_global_var_by_fq.is_empty()
    );
    assert_eq!(c.types.types.len(), initial_type_count);
    assert!(c.undo.is_empty());
    // Re-intern the same HIR names/IDs, this time committing all the way out.
    c.try_substitution(|cx| Some(resolve(cx, "Delayed")))
        .unwrap();
    assert_eq!(c.emitted_vtables.len(), 1);
    assert!(
        c.classes[owner.0 as usize]
            .type_aliases
            .contains_key("Delayed")
    );
    assert!(c.undo.is_empty());
}

#[test]
fn a_type_query_can_intern_without_declaring_anything() {
    let mut c = CxxCompiler::new_with_target(SequentialBackend, false);
    let initial = c.types.types.len();
    let array = CxxType::Array(Box::new(CxxType::bool_ty()), 41);
    let ptr = CxxType::Ptr(Box::new(array.clone()));
    c.probe_only(|outer| {
        outer.query_hir_type(&array);
        outer
            .try_substitution(|inner| Some(inner.query_hir_type(&ptr)))
            .unwrap();
        assert_eq!(outer.types.types.len(), initial + 2);
    });
    assert_eq!(c.types.types.len(), initial);
    // A stale private ptr_cache or array_cache would hand back an invalid ID.
    let id = c.query_hir_type(&ptr);
    assert_eq!(id.0 as usize, initial + 1);
    assert_eq!(c.types.types.len(), initial + 2);
}

#[test]
fn standalone_abi_queries_rollback_interned_types() {
    let mut c = CxxCompiler::new_with_target(SequentialBackend, false);
    let unit = parse("struct Big { int a[8]; }; Big make() { return {}; }");
    c.class_asts = unit.classes;
    c.push_class_decl("Big".into(), 0);
    c.func_asts = unit.funcs;
    let fid = c.get_or_queue_func_instance(0, None, &[]).unwrap();
    let initial = c.types.types.len();
    let ptr = CxxType::Ptr(Box::new(
        c.func_instances[fid.0 as usize].ret_cxx_ty.clone(),
    ));
    // All three paths intern Big* without declaring another class or function.
    // Each probe must see a fresh interner, including its private pointer cache.
    let expected = TypeId(initial as u32);
    c.probe_only(|cx| {
        assert_eq!(
            cx.compute_param_abi(&ptr, false),
            ParamAbi::Scalar(expected)
        );
    });
    assert_eq!(c.types.types.len(), initial);
    c.probe_only(|cx| {
        assert_eq!(cx.compute_ret_abi(&ptr), RetAbi::Scalar(expected));
    });
    assert_eq!(c.types.types.len(), initial);
    c.probe_only(|cx| {
        assert_eq!(
            cx.build_hir_signature_types(fid),
            (expected, vec![expected])
        );
    });
    assert_eq!(c.types.types.len(), initial);
    assert_eq!(c.query_hir_type(&ptr), expected);
    assert_eq!(c.types.types.len(), initial + 1);
}

#[test]
fn standalone_rtti_and_dw_ref_probes_rollback_hir_too() {
    let mut c = CxxCompiler::new_with_target(SequentialBackend, false);
    c.ensure_builtin_dim3_class();
    let initial = c.types.types.len();
    c.probe_only(|cx| {
        cx.ensure_rtti_type_info(&CxxType::Class(ClassId(0)));
        assert!(!cx.globals.is_empty() && cx.types.types.len() > initial);
    });
    assert!(c.globals.is_empty() && c.emitted_rtti.is_empty());
    assert_eq!(c.types.types.len(), initial);
    c.probe_only(|cx| {
        cx.ensure_dw_ref_slot("_ZTI4dim3");
        assert_eq!(cx.types.types.len(), initial + 1);
    });
    assert!(c.globals.is_empty());
    assert_eq!(c.types.types.len(), initial);
}

#[test]
fn failed_and_unevaluated_children_preserve_a_committing_parent() {
    let mut c = CxxCompiler::new_with_target(SequentialBackend, false);
    c.func_asts = parse(
        r#"
        int prior() { return 0; }
        int keep() { return 1; }
        int discard() { return 2; }
        int imported(int *);
    "#,
    )
    .funcs;
    let initial = c.types.types.len();
    let prior = c.get_or_queue_func_instance(0, None, &[]).unwrap();
    let child = |cx: &mut CxxCompiler<_>| {
        cx.set_const("k".into(), ConstVal::i32(2));
        cx.get_or_queue_func_instance(2, None, &[]).unwrap();
        cx.get_or_queue_func_instance(3, None, &[]).unwrap();
        assert_eq!(cx.pending_func_queue.len(), 3);
        assert_eq!(cx.seen_externs.len(), 1);
        assert!(cx.substitutions.last().unwrap().types.is_some());
    };
    let keep = c
        .try_substitution(|outer| {
            outer.set_const("k".into(), ConstVal::i32(1));
            let keep = outer.get_or_queue_func_instance(1, None, &[]).unwrap();
            let trail = outer.undo.len();
            let check = |cx: &CxxCompiler<_>| {
                assert_eq!(cx.undo.len(), trail);
                assert_eq!(cx.pending_func_queue, [prior, keep]);
                assert_eq!(cx.func_instances.len(), 2);
                assert_eq!(cx.func_inst_by_key.len(), 2);
                assert!(cx.seen_externs.is_empty() && cx.extern_funcs.is_empty());
                assert_eq!(cx.const_env.get_const("k"), Some(&ConstVal::i32(1)));
            };
            outer.probe_only(child);
            check(outer);
            // The unevaluated child must not have armed the parent's snapshot.
            assert!(outer.substitutions.last().unwrap().types.is_none());
            assert_eq!(outer.types.types.len(), initial);
            let array = CxxType::Array(Box::new(CxxType::i32_ty()), 17);
            let id = outer.query_hir_type(&array);
            assert_eq!(id.0 as usize, initial);
            outer.try_substitution(|inner| {
                child(inner);
                assert_eq!(inner.types.types.len(), initial + 2);
                None::<()>
            });
            check(outer);
            let saved = outer.substitutions.last().unwrap().types.as_ref().unwrap();
            assert_eq!(saved.types.len(), initial);
            assert_eq!(outer.types.types.len(), initial + 1);
            assert_eq!(outer.query_hir_type(&array), id);
            Some(keep)
        })
        .unwrap();
    assert_eq!(c.pending_func_queue, [prior, keep]);
    assert_eq!(c.const_env.get_const("k"), Some(&ConstVal::i32(1)));
    assert!(c.substitutions.is_empty() && c.undo.is_empty());
    c.get_or_queue_func_instance(3, None, &[]).unwrap();
    assert_eq!(c.types.types.len(), initial + 2);
    assert_eq!(c.extern_funcs.len(), 1);
}
