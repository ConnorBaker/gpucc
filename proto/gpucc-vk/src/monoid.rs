//! Shared `#[repr(C)]` Algebraic Compiler/Linker Monoids, C++20 Splice + Raw-String Pipeline,
//! & Pure-Rust CPU Reference Scans (re-exported from the zero-dependency [`gpucc_algebra`] crate).

pub use gpucc_algebra::{
    AffineAlign, AffineLayoutMonoid, Bicyclic, BicyclicDyck, CondDirectiveOp, CondLevelState,
    CondMaskMonoid, CopyMonoid, DfaEndo, EulerMonoid, LexEndo16, LivenessGenKill, Monoid,
    PolyHashEndo64, ProductBicyclic, align_up, align_up_u64, cpu_exclusive_scan,
    cpu_inclusive_scan, cpu_lex_cpp20_source_states, extract_cpp20_raw_string_spans,
    has_cpp20_raw_string_candidate, invert_odd_u64, lex_cpp20_source_states_with, lex_state,
};
