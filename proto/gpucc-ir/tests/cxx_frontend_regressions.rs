//! C++ frontend behaviors fixed while bringing up member pointers and libstdc++, each pinned by a
//! differential run against `g++ -O2` (host, plus x86-64 under `qemu-x86_64` when available).
//! Every fixture is compiled by `gpucc-ir` for both targets even when no live toolchain exists.

mod common;
mod cxx_support;

use cxx_support::{
    BOTH_ARCHES, Std, arch_tag, assert_same_run, differential, gpucc_compile, link_objects_and_run,
    live_toolchain, reference_run_srcs, scratch_dir,
};

const STB_LOCAL: u8 = 0;
const STB_GLOBAL: u8 = 1;
const STB_WEAK: u8 = 2;

/// `(*fp)(x)`, `&Class::static_fn`, calls through local function-pointer variables.
#[test]
fn function_pointers_match_gxx() {
    let src = include_str!("cxx_fixtures/function_pointers.cpp");
    differential("function_pointers_match_gxx", "function_pointers", src, Std::Cxx17);
}

/// Implicit conversions through non-explicit converting constructors, including binding the
/// converted temporary to `const T&`, and `explicit` constructors staying out of overload sets.
#[test]
fn converting_constructors_match_gxx() {
    let src = include_str!("cxx_fixtures/converting_constructors.cpp");
    differential("converting_constructors_match_gxx", "converting_constructors", src, Std::Cxx17);
}

/// `T&&` / `const T&` bound to a scalar xvalue must alias the original object: a copy would
/// dangle when returned (`std::move`-style helpers) and lose writes made through the reference.
#[test]
fn references_bind_to_scalar_xvalues_without_copying() {
    let src = include_str!("cxx_fixtures/xvalue_reference_binding.cpp");
    differential(
        "references_bind_to_scalar_xvalues_without_copying",
        "xvalue_reference_binding",
        src,
        Std::Cxx17,
    );
}

/// `int a = 1, *p = &a, arr[2] = {3, 4};` declares every name in the enclosing scope.
#[test]
fn multi_declarator_declarations_share_the_enclosing_scope() {
    let src = include_str!("cxx_fixtures/multi_declarators.cpp");
    differential(
        "multi_declarator_declarations_share_the_enclosing_scope",
        "multi_declarators",
        src,
        Std::Cxx17,
    );
}

/// `switch`: fallthrough, `default` in the middle, labels on enums / scoped enums / `char` /
/// 64-bit and unsigned values, `break` vs `continue` inside loops, destructors on every exit.
#[test]
fn switch_statements_match_gxx() {
    let src = include_str!("cxx_fixtures/switch_statements.cpp");
    differential("switch_statements_match_gxx", "switch_statements", src, Std::Cxx17);
    differential("switch_statements_match_gxx", "switch_statements", src, Std::Cxx20);
}

/// An unscoped enumerator is a prvalue of its enumeration: `f(Red)` selects `f(Color)`.
#[test]
fn unscoped_enumerators_keep_their_enumeration_type() {
    let src = include_str!("cxx_fixtures/unscoped_enums.cpp");
    differential(
        "unscoped_enumerators_keep_their_enumeration_type",
        "unscoped_enums",
        src,
        Std::Cxx17,
    );
}

fn odr_tu(body: &str) -> String {
    body.replace("@SHARED@", include_str!("cxx_fixtures/odr_shared.h"))
}

/// Two translation units sharing one "header": inline functions must be mergeable (weak), an
/// out-of-class member definition must stay a strong definition, and anything instantiated over
/// a lambda must be TU-local (each TU has a different closure type under the same internal
/// name; merging them silently calls the wrong lambda).
#[test]
fn inline_functions_and_lambda_instantiations_link_across_translation_units() {
    let test = "inline_functions_and_lambda_instantiations_link_across_translation_units";
    let tu_a = odr_tu(include_str!("cxx_fixtures/odr_tu_a.cpp"));
    let tu_b = odr_tu(include_str!("cxx_fixtures/odr_tu_b.cpp"));
    for arch in BOTH_ARCHES {
        let obj_a = gpucc_compile("odr_tu_a.cpp", &tu_a, arch);
        let obj_b = gpucc_compile("odr_tu_b.cpp", &tu_b, arch);

        // Pure symbol-binding checks (no external tools).
        let elf_a = common::parse_elf64(&obj_a);
        let elf_b = common::parse_elf64(&obj_b);
        let bind = |elf: &common::ElfInfo, name: &str| {
            elf.defined_symbol(name)
                .unwrap_or_else(|| panic!("{}: `{name}` is not defined", arch_tag(arch)))
                .bind
        };
        for elf in [&elf_a, &elf_b] {
            for inline_fn in ["_Z6helperi", "_ZNK1K3getEv", "_ZN1K5twiceEi", "_ZNK1K12later_inlineEv"] {
                assert_eq!(bind(elf, inline_fn), STB_WEAK, "{inline_fn} must be weak");
            }
            assert_eq!(bind(elf, "_Z8tu_locali"), STB_LOCAL, "static function must be local");
            let lambda_inst = elf
                .symbols
                .iter()
                .find(|s| s.shndx != 0 && s.name.starts_with("_Z5applyI"))
                .expect("apply<lambda> instance");
            assert_eq!(
                lambda_inst.bind, STB_LOCAL,
                "`{}` is instantiated over a closure type and must be TU-local",
                lambda_inst.name
            );
        }
        assert_eq!(bind(&elf_a, "_ZN1K7outsideEi"), STB_GLOBAL, "out-of-class definition");
        assert_eq!(bind(&elf_a, "_ZNK1K5laterEv"), STB_GLOBAL, "out-of-class definition");
        assert!(elf_b.defined_symbol("_ZN1K7outsideEi").is_none());

        let Some(tc) = live_toolchain(test, arch) else {
            continue;
        };
        let tag = format!("odr-{}", arch_tag(arch));
        let dir = scratch_dir(&tag);
        let srcs = [("tu_a.cpp", tu_a.as_str()), ("tu_b.cpp", tu_b.as_str())];
        let reference = reference_run_srcs(tc, Std::Cxx17, &dir, "odr", &srcs);
        // gpucc + gpucc, then each mixed pairing with a g++-compiled TU.
        let both = link_objects_and_run(tc, Std::Cxx17, &dir, "both", &[&obj_a, &obj_b], &[]);
        assert_same_run(&format!("{tag} gpucc+gpucc"), &reference, &both);
        let mix_a = link_objects_and_run(tc, Std::Cxx17, &dir, "mix_a", &[&obj_a], &srcs[1..]);
        assert_same_run(&format!("{tag} gpucc a + g++ b"), &reference, &mix_a);
        let mix_b = link_objects_and_run(tc, Std::Cxx17, &dir, "mix_b", &[&obj_b], &srcs[..1]);
        assert_same_run(&format!("{tag} g++ a + gpucc b"), &reference, &mix_b);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
