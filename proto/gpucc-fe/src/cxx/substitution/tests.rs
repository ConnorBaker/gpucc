use super::*;
use crate::cxx_frontend::ast::CxxParsedUnit;
use crate::cxx_frontend::cursor::{TokCursor, lex_cxx_source};
use crate::cxx_frontend::parser_decl::CxxParser;
use crate::dyck::analyze_delimiters;
use gpucc_algebra::SequentialBackend;
use gpucc_ir::mir::SymLinkage;

#[test]
fn nested_cache_only_probes_replay_in_reverse() {
    let mut c = CxxCompiler::new_with_target(SequentialBackend, false);
    let key = ("value".to_string(), Vec::new());
    c.set_const("k".into(), ConstVal::i32(1));
    c.push_func_decl("f".into(), 0);
    c.push_base_layout(ClassId(0), (ClassId(1), Vec::new()));
    assert!(c.mark_rtti("old"));
    assert!(c.undo.is_empty());
    c.probe_only(|outer| {
        outer.set_const("k".into(), ConstVal::i32(2));
        outer.cache_alias("A".into(), CxxType::bool_ty());
        outer.push_func_decl("f".into(), 1);
        outer.push_base_layout(ClassId(0), (ClassId(2), Vec::new()));
        outer
            .try_substitution(|inner| {
                inner.set_const("k".into(), ConstVal::i32(3));
                inner.cache_alias("A".into(), CxxType::void());
                inner.set_alignment("A".into(), (16, false));
                inner.cache_variable(key.clone(), (CxxType::bool_ty(), ConstVal::Bool(true)));
                inner.push_func_decl("f".into(), 2);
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
        assert_eq!(outer.resolved_aliases["A"], CxxType::void());
        assert!(outer.substitutions.last().unwrap().types.is_none());
    });
    assert_eq!(c.const_env.get_const("k"), Some(&ConstVal::i32(1)));
    assert_eq!(c.func_by_short_name["f"], [0]);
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
        struct Owner { using Delayed = Impl<int>; };
        int work(int);
        inline int work(int n) { return n; }
        constexpr int next(int n) { return n + 1; }
        extern int imported;
    "#;
    let tokens = lex_cxx_source(src, &SequentialBackend);
    let dyck = analyze_delimiters(&tokens, &SequentialBackend).unwrap();
    let mut cursor = TokCursor::new(src, &tokens, &dyck, 0, tokens.len());
    let mut unit = CxxParsedUnit::default();
    CxxParser::new(0)
        .parse_unit(&mut cursor, &mut unit)
        .unwrap();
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
    let resolve = |cx: &mut CxxCompiler<_>| {
        cx.lookup_class_member_type(owner, "Delayed", None, &[], None, &env)
            .unwrap()
            .unwrap()
    };
    c.try_substitution(|outer| {
        outer
            .try_substitution(|inner| {
                assert!(matches!(resolve(inner), CxxType::Class(_)));
                inner.class_copy_info(owner);
                assert_eq!(inner.get_or_queue_func_instance(1, None, &[]).unwrap(), fid);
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
    assert!(cls.deferred_aliases.contains_key("Delayed"));
    assert!(!cls.type_aliases.contains_key("Delayed"));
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
    c.try_substitution(|cx| Some(resolve(cx))).unwrap();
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
