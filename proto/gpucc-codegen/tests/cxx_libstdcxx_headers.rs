//! Real, unmodified GCC libstdc++ headers (`<type_traits>`, `<utility>`, `<initializer_list>`,
//! `<limits>`) preprocessed by `gpucc-preproc`, compiled by `gpucc-ir`, executed, and compared
//! with `g++ -O2` in C++17 and C++20, for every live toolchain:
//! the host's own libstdc++, and the x86-64 cross toolchain's libstdc++ under `qemu-x86_64`
//! (normally a different libstdc++ release than the host's).
//!
//! The headers only exist outside the pure sandbox, so under `GPUCC_PURE_SANDBOX=1` (or without
//! a `g++`) every test here prints `[SKIP]` and returns.

mod common;
mod cxx_support;

use cxx_support::differential_with_headers;

const TRAITS: &str = include_str!("cxx_fixtures/libstdcxx_traits.cpp");
const RUNTIME: &str = include_str!("cxx_fixtures/libstdcxx_runtime.cpp");
const PAIR: &str = include_str!("cxx_fixtures/libstdcxx_pair.cpp");

/// 49 `static_assert`s over `is_same_v`, `conditional_t`, `decay_t`, `enable_if_t`, `void_t`,
/// `is_convertible_v`, member-pointer traits, `integer_sequence`, `numeric_limits`, and the
/// `__and_` / `__or_` helpers they are built on.
#[test]
fn real_libstdcxx_type_traits_static_assertions_hold() {
    let test = "real_libstdcxx_type_traits_static_assertions_hold";
    differential_with_headers(test, "libstdcxx_traits", TRAITS);
}

/// SFINAE overload sets on `enable_if_t`, a `void_t` detection idiom, `move` / `forward`
/// (observing which constructor ran), `index_sequence` folds, `initializer_list<int>`
/// (explicit and range-for), `numeric_limits`, `pair` / `make_pair` / `swap` / `exchange`.
#[test]
fn real_libstdcxx_utility_initializer_list_and_limits_execute_like_gxx() {
    let test = "real_libstdcxx_utility_initializer_list_and_limits_execute_like_gxx";
    differential_with_headers(test, "libstdcxx_runtime", RUNTIME);
}

/// `std::pair` construction from lvalues, xvalues and prvalues plus converting `make_pair`.
#[test]
fn real_libstdcxx_pair_forwarding_constructors_execute_like_gxx() {
    let test = "real_libstdcxx_pair_forwarding_constructors_execute_like_gxx";
    differential_with_headers(test, "libstdcxx_pair", PAIR);
}
