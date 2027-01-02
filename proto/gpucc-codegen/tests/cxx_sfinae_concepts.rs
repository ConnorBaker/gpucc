//! SFINAE, `decltype` / `decltype(auto)` / `declval`, ADL, `std::initializer_list`, C++20
//! concepts, and `new` / `delete`, each pinned by a differential run against `g++ -O2` (host, plus
//! x86-64 under `qemu-x86_64` when available). Every fixture is compiled by `gpucc-ir` for both
//! targets even when no live toolchain exists.

mod common;
mod cxx_support;

use cxx_support::{Std, differential, differential_with_headers};

/// `void_t` / `enable_if` SFINAE in partial specializations and function template candidates,
/// trailing `decltype` return types naming parameters, `decltype(auto)`, unevaluated `declval`,
/// argument-dependent lookup, and list-initialization through `initializer_list` constructors.
#[test]
fn sfinae_decltype_adl_and_initializer_lists_match_gxx() {
    let src = include_str!("cxx_fixtures/sfinae_decltype_adl.cpp");
    let test = "sfinae_decltype_adl_and_initializer_lists_match_gxx";
    differential(test, "sfinae_decltype_adl", src, Std::Cxx17);
    differential(test, "sfinae_decltype_adl", src, Std::Cxx20);
}

/// `concept` definitions, `requires` clauses and expressions (simple, type, compound and nested
/// requirements), abbreviated function templates, constrained partial specializations and
/// members, and overload ranking by constraint satisfaction.
#[test]
fn concepts_and_requires_match_gxx() {
    let src = include_str!("cxx_fixtures/concepts_requires.cpp");
    differential("concepts_and_requires_match_gxx", "concepts_requires", src, Std::Cxx20);
}

/// `new T`, `new T(args)`, `new T{args}`, `new T()`, `new T[n]`, placement new, `delete` through
/// a virtual destructor (dynamic type's destructor runs), `delete` of null, and `delete[]`.
#[test]
fn new_and_delete_match_gxx() {
    let src = include_str!("cxx_fixtures/new_delete.cpp");
    differential("new_and_delete_match_gxx", "new_delete", src, Std::Cxx17);
    differential("new_and_delete_match_gxx", "new_delete", src, Std::Cxx20);
}

/// Replaced global `operator new` / `operator delete` (declared by the real `<new>` header) are
/// the functions `new` / `delete` expressions call, and `T()` value-initialization zeroes.
#[test]
fn replaced_global_operator_new_with_real_new_header() {
    let src = include_str!("cxx_fixtures/new_delete_replaced.cpp");
    differential_with_headers(
        "replaced_global_operator_new_with_real_new_header",
        "new_delete_replaced",
        src,
    );
}

/// Aggregate initialization of array members (nested braces, partial lists, nested aggregates)
/// and value-initialization (`T()`, `T{}`, `= {}`) zeroing every member.
#[test]
fn aggregate_array_members_and_value_initialization_match_gxx() {
    let src = include_str!("cxx_fixtures/aggregate_array_members.cpp");
    differential(
        "aggregate_array_members_and_value_initialization_match_gxx",
        "aggregate_array_members",
        src,
        Std::Cxx17,
    );
}
