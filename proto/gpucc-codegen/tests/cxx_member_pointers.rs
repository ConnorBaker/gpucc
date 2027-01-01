//! Itanium C++ ABI pointers-to-members, differentially verified against `g++ -O2` on the host
//! and (when a cross toolchain is available) on x86-64 under `qemu-x86_64`.
//!
//! - `T C::*`: 8 bytes, null is `-1`, base-to-derived conversion with non-zero offsets.
//! - `R (C::*)(Args...) cv ref noexcept`: 16-byte `{ptr, adj}`; the virtual/non-virtual
//!   discriminator lives in `adj & 1` on AArch64 and in `ptr & 1` on x86-64, and each fixture
//!   prints the raw words so the encoding itself is compared with `g++`.
//! - `.*` / `->*`, comparisons, `?:`, template deduction, partial specialization, mangling.
//!
//! Every fixture is compiled by `gpucc-ir` for BOTH targets unconditionally; only the link/run
//! comparison needs external tools and prints `[SKIP]` without them.

mod common;
mod cxx_support;

use cxx_support::{
    BOTH_ARCHES, Std, arch_tag, assert_same_run, differential, gpucc_compile, gxx_object,
    link_and_run, live_toolchain, reference_run_srcs, scratch_dir,
};

const DATA: &str = include_str!("cxx_fixtures/member_data_pointers.cpp");
const FUNCS: &str = include_str!("cxx_fixtures/member_function_pointers.cpp");
const TEMPLATES: &str = include_str!("cxx_fixtures/member_pointer_templates_and_mangling.cpp");
const ABI_CALLEE: &str = include_str!("cxx_fixtures/member_pointer_abi_callee.cpp");
const ABI_CALLER: &str = include_str!("cxx_fixtures/member_pointer_abi_caller.cpp");

/// Mangled names `g++` gives the `member_pointer_abi_callee.cpp` functions (`M <class> <type>`,
/// function types with cv / ref-qualifiers / `Do` noexcept, and substitutions across them).
const ABI_CALLEE_SYMBOLS: [&str; 13] = [
    "_Z12mangled_dataMN2ns1WEiPS0_",
    "_Z10mangled_fnMN2ns1WEFiiEPS0_",
    "_Z11mangled_cfnMN2ns1WEKFivERKS0_",
    "_Z10mangled_nxMN2ns1WEDoFvvERS0_",
    "_Z11mangled_refMN2ns1WEFivREMS0_FivOERS0_",
    "_Z11mangled_twoMN2ns1WEiS1_MS0_f",
    "_Z11mangled_repMN2ns1WEFiiES2_PFiS2_E",
    "_Z9give_datai",
    "_Z10give_floatv",
    "_Z7give_fni",
    "_Z7same_fnMN2ns1WEFiiES2_",
    "_Z10is_null_fnMN2ns1WEFiiE",
    "_Z12is_null_dataMN2ns1WEi",
];

#[test]
fn member_data_pointers_match_gxx() {
    let test = "member_data_pointers_match_gxx";
    differential(test, "member_data_pointers", DATA, Std::Cxx17);
}

#[test]
fn member_function_pointers_match_gxx() {
    let test = "member_function_pointers_match_gxx";
    differential(test, "member_function_pointers", FUNCS, Std::Cxx17);
}

#[test]
fn member_pointer_deduction_partial_specialization_and_traits_match_gxx() {
    let test = "member_pointer_deduction_partial_specialization_and_traits_match_gxx";
    differential(test, "member_pointer_templates", TEMPLATES, Std::Cxx17);
    differential(test, "member_pointer_templates", TEMPLATES, Std::Cxx20);
}

#[test]
fn member_pointer_mangling_matches_the_itanium_abi() {
    let test = "member_pointer_mangling_matches_the_itanium_abi";
    for arch in BOTH_ARCHES {
        let obj = gpucc_compile("member_pointer_abi_callee.cpp", ABI_CALLEE, arch);
        let elf = common::parse_elf64(&obj);
        for sym in ABI_CALLEE_SYMBOLS {
            assert!(
                elf.defined_symbol(sym).is_some(),
                "{}: gpucc-ir object does not define `{sym}`",
                arch_tag(arch)
            );
        }
        // Live cross-check: the pinned names above are exactly what this toolchain's g++ emits.
        let Some(tc) = live_toolchain(test, arch) else {
            continue;
        };
        let dir = scratch_dir(&format!("mp-mangle-{}", arch_tag(arch)));
        let gxx_elf = common::parse_elf64(&gxx_object(tc, Std::Cxx17, &dir, "callee", ABI_CALLEE));
        let gxx_fns: Vec<&str> = gxx_elf
            .symbols
            .iter()
            .filter(|s| s.shndx != 0 && s.name.starts_with("_Z") && !s.name.starts_with("_ZN"))
            .map(|s| s.name.as_str())
            .collect();
        assert_eq!(gxx_fns.len(), ABI_CALLEE_SYMBOLS.len(), "{gxx_fns:?}");
        for sym in gxx_fns {
            assert!(
                elf.defined_symbol(sym).is_some(),
                "{}: g++ defines `{sym}` but the gpucc-ir object does not",
                arch_tag(arch)
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn member_pointers_cross_the_abi_boundary_with_gxx_in_both_directions() {
    let test = "member_pointers_cross_the_abi_boundary_with_gxx_in_both_directions";
    for arch in BOTH_ARCHES {
        let obj = gpucc_compile("member_pointer_abi_callee.cpp", ABI_CALLEE, arch);
        let Some(tc) = live_toolchain(test, arch) else {
            continue;
        };
        let tag = format!("mp-abi-{}", arch_tag(arch));
        let dir = scratch_dir(&tag);
        let reference = reference_run_srcs(
            tc,
            Std::Cxx17,
            &dir,
            "abi",
            &[("caller.cpp", ABI_CALLER), ("callee.cpp", ABI_CALLEE)],
        );
        let ours = link_and_run(tc, Std::Cxx17, &dir, "abi", &obj, &[("caller.cpp", ABI_CALLER)]);
        assert_same_run(&tag, &reference, &ours);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
