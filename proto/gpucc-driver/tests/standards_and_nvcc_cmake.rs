//! Wave-3 Track A: the C / C++ / CUDA `-std=` matrix and the `nvcc` persona CMake identifies as
//! `CMAKE_CUDA_COMPILER_ID="NVIDIA"`.
//!
//! The CMake checks are hand translations of the regexes in `CMakeDetermineCUDACompiler.cmake`,
//! `Internal/CMakeCUDAFindToolkit.cmake` and `Internal/CMakeNVCCParseImplicitInfo.cmake`; each
//! helper quotes the regex it stands for. `real_cmake_modules_parse_the_nvcc_persona_output`
//! runs the real modules and is ignored by default because it needs `cmake` on `PATH`.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use gpucc_driver::cli::{
    CliError, IncludeTier, MacroDirective, ParsedCommand, expand_response_args, parse_argv,
    parse_cli, parse_cli_as, parse_cli_with_response_files, tokenize_libiberty_buildargv,
};
use gpucc_driver::nvcc_persona::{
    ARCH_ACCELERATED_SM_TARGETS, AcceleratedGeneration, DriverPersona, NVCC_PERSONA_DEFAULT_SM,
    NVCC_PERSONA_VERSION, NvccPhase, NvccToolkitLayout, NvccVerboseJob, NvccVersion,
    accelerated_generation, format_nvcc_verbose_preamble, format_nvcc_verbose_trace,
    format_nvcc_version_banner, format_nvcc_version_banner_for,
};
use gpucc_driver::standards::{LanguageFamily, LanguageStandard};

use LanguageStandard::{
    C11, C17, C23, C89, C95, C99, Cxx11, Cxx14, Cxx17, Cxx20, Cxx23, Cxx26, Cxx98, Gnu11, Gnu17,
    Gnu23, Gnu89, Gnu99, GnuCxx11, GnuCxx14, GnuCxx17, GnuCxx20, GnuCxx23, GnuCxx26, GnuCxx98,
};

fn sv(args: &[&str]) -> Vec<String> {
    args.iter().map(|arg| arg.to_string()).collect()
}

fn parse(args: &[&str]) -> ParsedCommand {
    parse_cli(&sv(args)).unwrap_or_else(|e| panic!("parse {args:?}: {e}"))
}

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "gpucc-driver-stds-nvcc-{tag}-{}-{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn file(&self, name: &str, content: &str) -> String {
        let path = self.0.join(name);
        fs::write(&path, content).expect("write temp file");
        path.display().to_string()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// ============================================================
// 1. Language-standard matrix
// ============================================================

/// Every `-std=` value in the track brief, with the dialect it selects.
const REQUIRED_SPELLINGS: [(&str, LanguageStandard); 56] = [
    ("c89", C89),
    ("c90", C89),
    ("iso9899:1990", C89),
    ("iso9899:199409", C95),
    ("gnu89", Gnu89),
    ("gnu90", Gnu89),
    ("c99", C99),
    ("iso9899:1999", C99),
    ("gnu99", Gnu99),
    ("c11", C11),
    ("iso9899:2011", C11),
    ("gnu11", Gnu11),
    ("c17", C17),
    ("c18", C17),
    ("iso9899:2017", C17),
    ("iso9899:2018", C17),
    ("gnu17", Gnu17),
    ("gnu18", Gnu17),
    ("c23", C23),
    ("c2x", C23),
    ("iso9899:2024", C23),
    ("gnu23", Gnu23),
    ("gnu2x", Gnu23),
    ("c++98", Cxx98),
    ("c++03", Cxx98),
    ("gnu++98", GnuCxx98),
    ("gnu++03", GnuCxx98),
    ("c++11", Cxx11),
    ("c++0x", Cxx11),
    ("gnu++11", GnuCxx11),
    ("gnu++0x", GnuCxx11),
    ("c++14", Cxx14),
    ("c++1y", Cxx14),
    ("gnu++14", GnuCxx14),
    ("gnu++1y", GnuCxx14),
    ("c++17", Cxx17),
    ("c++1z", Cxx17),
    ("gnu++17", GnuCxx17),
    ("gnu++1z", GnuCxx17),
    ("c++20", Cxx20),
    ("c++2a", Cxx20),
    ("gnu++20", GnuCxx20),
    ("gnu++2a", GnuCxx20),
    ("c++23", Cxx23),
    ("c++2b", Cxx23),
    ("gnu++23", GnuCxx23),
    ("gnu++2b", GnuCxx23),
    ("c++26", Cxx26),
    ("c++2c", Cxx26),
    ("gnu++26", GnuCxx26),
    ("gnu++2c", GnuCxx26),
    // Deprecated GCC aliases, beyond the brief.
    ("c9x", C99),
    ("iso9899:199x", C99),
    ("gnu9x", Gnu99),
    ("c1x", C11),
    ("gnu1x", Gnu11),
];

#[test]
fn every_std_spelling_selects_its_dialect_in_all_four_flag_forms() {
    for (spelling, expected) in REQUIRED_SPELLINGS {
        assert_eq!(
            LanguageStandard::parse(spelling),
            Some(expected),
            "{spelling}"
        );
        let forms: [Vec<String>; 4] = [
            vec![format!("-std={spelling}")],
            vec![format!("--std={spelling}")],
            sv(&["-std", spelling]),
            sv(&["--std", spelling]),
        ];
        for form in forms {
            let cmd = parse_cli(&form).unwrap_or_else(|e| panic!("{form:?}: {e}"));
            assert_eq!(cmd.language_standard, Some(expected), "{form:?}");
            assert!(cmd.inputs.is_empty(), "{form:?} left inputs {:?}", cmd.inputs);
            // The ABI flag list carries the canonical spelling, whichever alias was written.
            assert_eq!(
                cmd.codegen_abi_flags,
                vec![format!("-std={}", expected.canonical_name())],
                "{form:?}"
            );
        }
    }

    // Every dialect is reachable, and every spelling it lists parses back to it.
    for standard in LanguageStandard::ALL {
        assert!(
            REQUIRED_SPELLINGS.iter().any(|(_, s)| *s == standard),
            "{standard:?} has no spelling in the table"
        );
        for spelling in standard.accepted_spellings() {
            assert_eq!(LanguageStandard::parse(spelling), Some(standard));
            assert!(
                REQUIRED_SPELLINGS.iter().any(|(s, _)| s == spelling),
                "{spelling} is accepted but missing from the table"
            );
        }
        assert_eq!(standard.to_string(), standard.canonical_name());
        assert_eq!(
            standard.canonical_flag(),
            format!("-std={}", standard.canonical_name())
        );
    }
    let spelling_count: usize = LanguageStandard::ALL
        .iter()
        .map(|s| s.accepted_spellings().len())
        .sum();
    assert_eq!(spelling_count, 56);
}

#[test]
fn std_flag_edge_cases_last_wins_ansi_and_rejections() {
    // The last `-std=` wins.
    let cmd = parse(&["-std=c11", "-std=gnu23", "a.c"]);
    assert_eq!(cmd.language_standard, Some(Gnu23));

    // `-ansi` and `-std=` replace each other in command-line order.
    let ansi_last = parse(&["-std=c11", "-ansi", "a.c", "b.cpp"]);
    assert!(ansi_last.ansi);
    assert_eq!(ansi_last.language_standard, None);
    assert_eq!(
        ansi_last.effective_language_standard(Path::new("a.c")),
        Some(C89)
    );
    assert_eq!(
        ansi_last.effective_language_standard(Path::new("b.cpp")),
        Some(Cxx98)
    );
    let std_last = parse(&["-ansi", "-std=c11", "a.c"]);
    assert!(!std_last.ansi);
    assert_eq!(std_last.language_standard, Some(C11));

    // Unknown values are errors; matching is case-sensitive; a missing value is reported.
    for bad in ["c++27", "C11", "gnu95", "c2y", "", "f2018"] {
        assert_eq!(
            parse_cli(&[format!("-std={bad}")]),
            Err(CliError::UnsupportedLanguageStandard {
                value: bad.to_string()
            }),
            "-std={bad}"
        );
    }
    assert_eq!(
        parse_cli(&sv(&["-std"])),
        Err(CliError::MissingFlagValue {
            flag: "-std".to_string()
        })
    );

    // `-stdlib=` is a different flag.
    let stdlib = parse(&["-stdlib=libc++", "a.cpp"]);
    assert_eq!(stdlib.language_standard, None);
    assert_eq!(stdlib.inputs, vec![PathBuf::from("a.cpp")]);
}

#[test]
fn stdc_version_cplusplus_and_strict_ansi_for_every_dialect() {
    // (dialect, family, __STDC_VERSION__, __cplusplus, __STRICT_ANSI__ defined)
    // GCC 13.3 prints these same values for every row up to C17 and C++20; the C23, C++23 and
    // C++26 values are the ones GCC 14 and later use.
    let expected: [(LanguageStandard, LanguageFamily, Option<&str>, Option<&str>, bool); 25] = [
        (C89, LanguageFamily::C, None, None, true),
        (Gnu89, LanguageFamily::C, None, None, false),
        (C95, LanguageFamily::C, Some("199409L"), None, true),
        (C99, LanguageFamily::C, Some("199901L"), None, true),
        (Gnu99, LanguageFamily::C, Some("199901L"), None, false),
        (C11, LanguageFamily::C, Some("201112L"), None, true),
        (Gnu11, LanguageFamily::C, Some("201112L"), None, false),
        (C17, LanguageFamily::C, Some("201710L"), None, true),
        (Gnu17, LanguageFamily::C, Some("201710L"), None, false),
        (C23, LanguageFamily::C, Some("202311L"), None, true),
        (Gnu23, LanguageFamily::C, Some("202311L"), None, false),
        (Cxx98, LanguageFamily::Cxx, None, Some("199711L"), true),
        (GnuCxx98, LanguageFamily::Cxx, None, Some("199711L"), false),
        (Cxx11, LanguageFamily::Cxx, None, Some("201103L"), true),
        (GnuCxx11, LanguageFamily::Cxx, None, Some("201103L"), false),
        (Cxx14, LanguageFamily::Cxx, None, Some("201402L"), true),
        (GnuCxx14, LanguageFamily::Cxx, None, Some("201402L"), false),
        (Cxx17, LanguageFamily::Cxx, None, Some("201703L"), true),
        (GnuCxx17, LanguageFamily::Cxx, None, Some("201703L"), false),
        (Cxx20, LanguageFamily::Cxx, None, Some("202002L"), true),
        (GnuCxx20, LanguageFamily::Cxx, None, Some("202002L"), false),
        (Cxx23, LanguageFamily::Cxx, None, Some("202302L"), true),
        (GnuCxx23, LanguageFamily::Cxx, None, Some("202302L"), false),
        (Cxx26, LanguageFamily::Cxx, None, Some("202400L"), true),
        (GnuCxx26, LanguageFamily::Cxx, None, Some("202400L"), false),
    ];
    assert_eq!(
        expected.map(|row| row.0),
        LanguageStandard::ALL,
        "the table covers every dialect, in order"
    );
    for (standard, family, stdc, cplusplus, strict) in expected {
        assert_eq!(standard.family(), family, "{standard}");
        assert_eq!(standard.is_c(), family == LanguageFamily::C, "{standard}");
        assert_eq!(standard.is_cxx(), family == LanguageFamily::Cxx, "{standard}");
        assert_eq!(standard.stdc_version_macro(), stdc, "{standard}");
        assert_eq!(standard.cplusplus_macro(), cplusplus, "{standard}");
        assert_eq!(standard.strict_ansi(), strict, "{standard}");
        assert_eq!(standard.has_gnu_extensions(), !strict, "{standard}");
        assert_eq!(
            standard.canonical_name().starts_with("gnu"),
            !strict,
            "{standard}"
        );
    }
}

#[test]
fn standard_features_for_every_dialect() {
    let c23 = [C23, Gnu23];
    let all_cxx = [
        Cxx98, GnuCxx98, Cxx11, GnuCxx11, Cxx14, GnuCxx14, Cxx17, GnuCxx17, Cxx20, GnuCxx20, Cxx23,
        GnuCxx23, Cxx26, GnuCxx26,
    ];
    let cxx17_up = [
        Cxx17, GnuCxx17, Cxx20, GnuCxx20, Cxx23, GnuCxx23, Cxx26, GnuCxx26,
    ];
    let cxx20_up = [Cxx20, GnuCxx20, Cxx23, GnuCxx23, Cxx26, GnuCxx26];
    let cxx23_up = [Cxx23, GnuCxx23, Cxx26, GnuCxx26];
    let gnu = [
        Gnu89, Gnu99, Gnu11, Gnu17, Gnu23, GnuCxx98, GnuCxx11, GnuCxx14, GnuCxx17, GnuCxx20,
        GnuCxx23, GnuCxx26,
    ];

    for standard in LanguageStandard::ALL {
        let features = standard.features();
        let is_c23 = c23.contains(&standard);
        assert_eq!(
            features.c23_keywords_bool_nullptr_constexpr_typeof, is_c23,
            "{standard}: C23 keywords"
        );
        assert_eq!(
            features.empty_parens_is_void,
            is_c23 || all_cxx.contains(&standard),
            "{standard}: `()` means `(void)`"
        );
        assert_eq!(
            features.has_va_opt,
            is_c23 || cxx20_up.contains(&standard),
            "{standard}: __VA_OPT__"
        );
        assert_eq!(
            features.has_elifdef,
            is_c23 || cxx23_up.contains(&standard),
            "{standard}: #elifdef"
        );
        assert_eq!(
            features.has_char8_t,
            is_c23 || cxx20_up.contains(&standard),
            "{standard}: char8_t"
        );
        assert_eq!(
            features.has_gnu_extensions,
            gnu.contains(&standard),
            "{standard}: GNU extensions"
        );
        assert_eq!(
            features.has_concepts_and_coroutines,
            cxx20_up.contains(&standard),
            "{standard}: concepts and coroutines"
        );
        assert_eq!(
            features.has_if_constexpr_and_fold_exprs,
            cxx17_up.contains(&standard),
            "{standard}: if constexpr and fold expressions"
        );
        assert_eq!(
            features.has_deducing_this_and_if_consteval,
            cxx23_up.contains(&standard),
            "{standard}: deducing this and if consteval"
        );
        // A GNU dialect differs from its ISO base in nothing but the extension flag.
        if features.has_gnu_extensions {
            let iso_name = standard.canonical_name().replacen("gnu", "c", 1);
            let iso = LanguageStandard::parse(&iso_name).expect("ISO counterpart");
            let mut iso_features = iso.features();
            assert!(!iso_features.has_gnu_extensions);
            iso_features.has_gnu_extensions = true;
            assert_eq!(features, iso_features, "{standard} vs {iso}");
        }
    }

    // Spot checks written out in full.
    let c11 = C11.features();
    assert!(!c11.c23_keywords_bool_nullptr_constexpr_typeof && !c11.empty_parens_is_void);
    assert!(!c11.has_va_opt && !c11.has_elifdef && !c11.has_char8_t && !c11.has_gnu_extensions);
    let gnu23 = Gnu23.features();
    assert!(gnu23.c23_keywords_bool_nullptr_constexpr_typeof && gnu23.empty_parens_is_void);
    assert!(gnu23.has_va_opt && gnu23.has_elifdef && gnu23.has_char8_t);
    assert!(gnu23.has_gnu_extensions && !gnu23.has_concepts_and_coroutines);
    let cxx17 = Cxx17.features();
    assert!(cxx17.has_if_constexpr_and_fold_exprs && cxx17.empty_parens_is_void);
    assert!(!cxx17.has_concepts_and_coroutines && !cxx17.has_va_opt && !cxx17.has_char8_t);
    let cxx20 = Cxx20.features();
    assert!(cxx20.has_concepts_and_coroutines && cxx20.has_va_opt && cxx20.has_char8_t);
    assert!(!cxx20.has_elifdef && !cxx20.has_deducing_this_and_if_consteval);
    let gnucxx26 = GnuCxx26.features();
    assert!(gnucxx26.has_deducing_this_and_if_consteval && gnucxx26.has_elifdef);
    assert!(!gnucxx26.c23_keywords_bool_nullptr_constexpr_typeof);
}

#[test]
fn default_standard_for_extensions_and_x_languages() {
    let cases: [(&[&str], Option<LanguageStandard>); 4] = [
        (&["c", ".c", "i", "h", "c-header", "cpp-output"], Some(Gnu23)),
        (
            &[
                "cc", ".cc", "cpp", ".cpp", "cxx", ".cxx", "cp", "CPP", "c++", "C", "ii", "hh",
                "hpp", "hxx", "H", "tcc", "cppm", "ixx", "c++-header", "c++-cpp-output",
                "c++-module",
            ],
            Some(GnuCxx17),
        ),
        (&["cu", ".cu", "cuh", "cuda", "cuda-cpp-output"], Some(Cxx17)),
        (&["o", "a", "so", "s", "S", "ptx", "cubin", "", "none", "CU", "Cc"], None),
    ];
    for (keys, expected) in cases {
        for key in keys {
            assert_eq!(
                LanguageStandard::default_for_extension(key),
                expected,
                "{key:?}"
            );
        }
    }
    assert_eq!(
        LanguageStandard::default_for_path(Path::new("src/kernels/attn.v2.cu")),
        Some(Cxx17)
    );
    assert_eq!(
        LanguageStandard::default_for_path(Path::new("build/a.o")),
        None
    );
    assert_eq!(LanguageStandard::default_for_path(Path::new("Makefile")), None);

    // The defaults have the macros of GCC 15 and 16: C23 and C++17, both with GNU extensions.
    assert_eq!(Gnu23.stdc_version_macro(), Some("202311L"));
    assert_eq!(GnuCxx17.cplusplus_macro(), Some("201703L"));
    assert!(!Gnu23.strict_ansi() && !GnuCxx17.strict_ansi() && Cxx17.strict_ansi());
}

#[test]
fn effective_standard_follows_extension_persona_x_language_and_family() {
    let std_of = |cmd: &ParsedCommand, file: &str| cmd.effective_language_standard(Path::new(file));

    // No flags: the default for each extension. Non-sources have no dialect.
    let plain = parse(&["a.c", "b.cpp", "k.cu", "x.o"]);
    assert_eq!(std_of(&plain, "a.c"), Some(Gnu23));
    assert_eq!(std_of(&plain, "b.cpp"), Some(GnuCxx17));
    assert_eq!(std_of(&plain, "k.cu"), Some(Cxx17));
    assert_eq!(std_of(&plain, "x.o"), None);
    assert_eq!(std_of(&plain, "noext"), None);
    assert_eq!(
        plain.effective_language_standards(),
        vec![Gnu23, Cxx17, GnuCxx17]
    );

    // A `-std=` applies to inputs of its own language and is ignored for the other one.
    let cxx20 = parse(&["-std=c++20", "a.c", "b.cpp", "k.cu"]);
    assert_eq!(std_of(&cxx20, "a.c"), Some(Gnu23));
    assert_eq!(std_of(&cxx20, "b.cpp"), Some(Cxx20));
    assert_eq!(std_of(&cxx20, "k.cu"), Some(Cxx20));
    let c11 = parse(&["-std=c11", "a.c", "b.cpp"]);
    assert_eq!(std_of(&c11, "a.c"), Some(C11));
    assert_eq!(std_of(&c11, "b.cpp"), Some(GnuCxx17));

    // `g++` and `clang++` compile `.c` as C++; `gcc`, `clang` and `nvcc` do not.
    for persona in [DriverPersona::Gxx, DriverPersona::Clangxx] {
        let cmd = parse_cli_as(persona, &sv(&["a.c"])).unwrap();
        assert_eq!(std_of(&cmd, "a.c"), Some(GnuCxx17), "{persona}");
        let cmd = parse_cli_as(persona, &sv(&["-std=c++23", "a.c"])).unwrap();
        assert_eq!(std_of(&cmd, "a.c"), Some(Cxx23), "{persona}");
    }
    for persona in [
        DriverPersona::Gcc,
        DriverPersona::Clang,
        DriverPersona::Nvcc,
        DriverPersona::GpuccNg,
    ] {
        let cmd = parse_cli_as(persona, &sv(&["a.c", "k.cu"])).unwrap();
        assert_eq!(std_of(&cmd, "a.c"), Some(Gnu23), "{persona}");
        assert_eq!(std_of(&cmd, "k.cu"), Some(Cxx17), "{persona}");
    }

    // `-x <language>` overrides the extension, and the driver's reading of it.
    for form in [&["-x", "c++", "a.c"][..], &["-xc++", "a.c"][..]] {
        let cmd = parse(form);
        assert_eq!(cmd.explicit_language.as_deref(), Some("c++"), "{form:?}");
        assert_eq!(cmd.inputs, vec![PathBuf::from("a.c")], "{form:?}");
        assert_eq!(std_of(&cmd, "a.c"), Some(GnuCxx17), "{form:?}");
    }
    let x_c_under_gxx = parse_cli_as(DriverPersona::Gxx, &sv(&["-x", "c", "a.c"])).unwrap();
    assert_eq!(std_of(&x_c_under_gxx, "a.c"), Some(Gnu23));
    let x_cu = parse_cli_as(DriverPersona::Nvcc, &sv(&["-x", "cu", "a.cpp"])).unwrap();
    assert_eq!(std_of(&x_cu, "a.cpp"), Some(Cxx17));
    let x_none = parse(&["-x", "c++", "-x", "none", "a.c"]);
    assert_eq!(x_none.explicit_language, None);
    assert_eq!(std_of(&x_none, "a.c"), Some(Gnu23));
    let x_asm = parse(&["-x", "assembler", "a.c"]);
    assert_eq!(std_of(&x_asm, "a.c"), None);
    assert_eq!(
        parse_cli(&sv(&["-x"])),
        Err(CliError::MissingFlagValue {
            flag: "-x".to_string()
        })
    );
}

#[test]
fn abi_digest_isolates_language_standards() {
    let digest = |args: &[&str]| parse(args).abi_flags_digest();

    // The four modes named in the brief never share a wave.
    let c11 = digest(&["-std=c11", "-c", "a.c"]);
    let c23 = digest(&["-std=c23", "-c", "a.c"]);
    let cxx17 = digest(&["-std=c++17", "-c", "a.cpp"]);
    let cxx20 = digest(&["-std=c++20", "-c", "a.cpp"]);
    let modes = [c11, c23, cxx17, cxx20];
    for (i, a) in modes.iter().enumerate() {
        for b in &modes[i + 1..] {
            assert_ne!(a, b);
        }
    }

    // All 25 dialects give 25 digests, both with the same input file and with no input at all.
    for inputs in [&["-c", "tu.cu"][..], &[][..]] {
        let mut digests: Vec<_> = LanguageStandard::ALL
            .iter()
            .map(|standard| {
                let mut args = vec![standard.canonical_flag()];
                args.extend(inputs.iter().map(|s| s.to_string()));
                parse_cli(&args).unwrap().abi_flags_digest()
            })
            .collect();
        digests.push(digest(inputs));
        let count = digests.len();
        digests.sort_unstable_by_key(|d| d.0);
        digests.dedup();
        assert_eq!(digests.len(), count, "inputs {inputs:?}");
    }

    // Aliases and flag forms of one dialect share a digest.
    let c17 = digest(&["-std=c17", "-c", "a.c"]);
    for alias in [
        &["-std=c18", "-c", "a.c"][..],
        &["-std=iso9899:2017", "-c", "a.c"][..],
        &["-std=iso9899:2018", "-c", "a.c"][..],
        &["--std=c17", "-c", "a.c"][..],
        &["-std", "c18", "-c", "a.c"][..],
        &["-c", "a.c", "--std", "c17"][..],
    ] {
        assert_eq!(digest(alias), c17, "{alias:?}");
    }
    assert_eq!(
        digest(&["-std=c++2a", "a.cpp"]),
        digest(&["-std=c++20", "a.cpp"])
    );
    assert_ne!(
        digest(&["-std=gnu++20", "a.cpp"]),
        digest(&["-std=c++20", "a.cpp"])
    );

    // With no `-std=`, the language of the input still separates the waves.
    let c_tu = digest(&["-O2", "-c", "tu.c"]);
    assert_ne!(c_tu, digest(&["-O2", "-c", "tu.cpp"]));
    assert_ne!(c_tu, digest(&["-O2", "-c", "tu.cu"]));
    assert_ne!(digest(&["-O2", "-c", "tu.cpp"]), digest(&["-O2", "-c", "tu.cu"]));
    // Two inputs of the same language share one.
    assert_eq!(c_tu, digest(&["-O2", "-c", "other_name.c"]));
    assert_eq!(
        digest(&["-c", "a.cc"]),
        digest(&["-c", "b.cxx"]),
        "both are gnu++17"
    );

    // `-ansi`, `-x` and the driver's reading of `.c` all change the digest.
    assert_ne!(digest(&["-ansi", "-c", "tu.c"]), digest(&["-c", "tu.c"]));
    assert_ne!(digest(&["-x", "c++", "-c", "tu.c"]), digest(&["-c", "tu.c"]));
    let as_gcc = parse_cli_as(DriverPersona::Gcc, &sv(&["-c", "tu.c"])).unwrap();
    let as_gxx = parse_cli_as(DriverPersona::Gxx, &sv(&["-c", "tu.c"])).unwrap();
    assert_ne!(as_gcc.abi_flags_digest(), as_gxx.abi_flags_digest());
    // The persona alone does not: `gcc` and `clang` read `tu.c` the same way.
    let as_clang = parse_cli_as(DriverPersona::Clang, &sv(&["-c", "tu.c"])).unwrap();
    assert_eq!(as_gcc.abi_flags_digest(), as_clang.abi_flags_digest());
}

// ============================================================
// 2. Driver persona
// ============================================================

#[test]
fn persona_from_argv0_basename() {
    use DriverPersona::{Clang, Clangxx, Gcc, GpuccNg, Gxx, Nvcc};
    let cases = [
        ("nvcc", Nvcc),
        ("/usr/local/cuda/bin/nvcc", Nvcc),
        ("aarch64-linux-gnu-nvcc", Nvcc),
        ("/nix/store/abc-cuda_nvcc-13.5.37/bin/.nvcc-wrapped", Nvcc),
        ("g++", Gxx),
        ("c++", Gxx),
        ("g++-15", Gxx),
        ("g++-13.3.0", Gxx),
        ("/usr/bin/x86_64-unknown-linux-gnu-g++", Gxx),
        ("x86_64-linux-gnu-c++", Gxx),
        ("clang++", Clangxx),
        ("clang++-23", Clangxx),
        ("aarch64-unknown-linux-gnu-clang++", Clangxx),
        ("gcc", Gcc),
        ("cc", Gcc),
        ("gcc-16", Gcc),
        ("/nix/store/abc-gcc-wrapper-15.2.0/bin/gcc", Gcc),
        ("x86_64-linux-gnu-gcc-13", Gcc),
        ("aarch64-unknown-linux-gnu-cc", Gcc),
        ("clang", Clang),
        ("clang-23", Clang),
        ("x86_64-pc-linux-gnu-clang", Clang),
        ("gpucc-ng", GpuccNg),
        ("./target/release/gpucc-ng", GpuccNg),
        ("gpucc", GpuccNg),
        // Names that only resemble a compiler.
        ("gpucc-ld", GpuccNg),
        ("notgcc", GpuccNg),
        ("mynvcc", GpuccNg),
        ("gcc-ar", GpuccNg),
        ("clang-format", GpuccNg),
        ("", GpuccNg),
    ];
    for (argv0, expected) in cases {
        assert_eq!(DriverPersona::from_argv0(argv0), expected, "{argv0:?}");
    }

    for persona in DriverPersona::ALL {
        assert_eq!(
            DriverPersona::from_driver_mode(persona.canonical_name()),
            Some(persona)
        );
        assert_eq!(DriverPersona::from_argv0(persona.canonical_name()), persona);
    }
    assert_eq!(DriverPersona::from_driver_mode("cl"), None);
    assert_eq!(Nvcc.cmake_compiler_id(), Some("NVIDIA"));
    assert_eq!(Gxx.cmake_compiler_id(), Some("GNU"));
    assert_eq!(Clang.cmake_compiler_id(), Some("Clang"));
    assert_eq!(GpuccNg.cmake_compiler_id(), None);
    assert!(Nvcc.is_nvcc() && !Gcc.is_nvcc());
    assert!(Gxx.is_cxx_driver() && Clangxx.is_cxx_driver() && !Nvcc.is_cxx_driver());
}

#[test]
fn persona_from_driver_mode_and_parse_argv() {
    use DriverPersona::{Gcc, GpuccNg, Gxx, Nvcc};

    assert_eq!(DriverPersona::detect("gpucc-ng", &sv(&["-c", "a.cu"])), GpuccNg);
    assert_eq!(DriverPersona::detect("nvcc", &sv(&["-c", "a.cu"])), Nvcc);
    for (mode, expected) in [("g++", Gxx), ("gcc", Gcc), ("nvcc", Nvcc)] {
        let args = vec![format!("--driver-mode={mode}"), "a.c".to_string()];
        assert_eq!(DriverPersona::detect("gpucc-ng", &args), expected);
        let mut argv = vec!["gpucc-ng".to_string()];
        argv.extend(args);
        assert_eq!(parse_argv(&argv).unwrap().persona, expected);
    }
    // The last valid mode wins, and it beats the program name.
    let args = sv(&["--driver-mode=gcc", "--driver-mode=nvcc"]);
    assert_eq!(DriverPersona::detect("g++", &args), Nvcc);
    assert_eq!(parse_cli_as(Gxx, &args).unwrap().persona, Nvcc);

    assert_eq!(
        parse_cli(&sv(&["--driver-mode=cl"])),
        Err(CliError::UnsupportedDriverMode {
            value: "cl".to_string()
        })
    );

    assert_eq!(parse_argv(&sv(&["nvcc", "-c", "a.cu"])).unwrap().persona, Nvcc);
    assert_eq!(parse_argv(&sv(&["/usr/bin/c++", "a.c"])).unwrap().persona, Gxx);
    assert_eq!(parse_argv(&[]).unwrap(), ParsedCommand::default());
    assert_eq!(parse_cli(&[]).unwrap().persona, GpuccNg);

    // `-V` is nvcc's `--version`; `-v` is verbose everywhere.
    let nvcc_v = parse_argv(&sv(&["nvcc", "-V"])).unwrap();
    assert!(nvcc_v.print_version && !nvcc_v.verbose);
    assert!(parse_argv(&sv(&["gpucc-ng", "-V", "--driver-mode=nvcc"])).unwrap().print_version);
    assert!(!parse_argv(&sv(&["gcc", "-V"])).unwrap().print_version);
    for persona in DriverPersona::ALL {
        let cmd = parse_cli_as(persona, &sv(&["--version"])).unwrap();
        assert!(cmd.print_version, "{persona}");
        let cmd = parse_cli_as(persona, &sv(&["-v"])).unwrap();
        assert!(cmd.verbose && !cmd.print_version, "{persona}");
    }
}

// ============================================================
// 3. `nvcc --version` and `nvcc -v` as CMake reads them
// ============================================================

/// `CMakeDetermineCUDACompiler.cmake`:
/// `set(CMAKE_CUDA_COMPILER_ID_VENDOR_REGEX_NVIDIA "nvcc: NVIDIA \\(R\\) Cuda compiler driver")`.
fn cmake_vendor_is_nvidia(version_output: &str) -> bool {
    version_output.contains("nvcc: NVIDIA (R) Cuda compiler driver")
}

/// `Internal/CMakeCUDAFindToolkit.cmake`: `MATCHES [=[V([0-9]+\.[0-9]+\.[0-9]+)]=]`.
/// Returns capture group 1 of the first match.
fn cmake_toolkit_version(version_output: &str) -> Option<&str> {
    let bytes = version_output.as_bytes();
    let digits = |mut at: usize| {
        let start = at;
        while at < bytes.len() && bytes[at].is_ascii_digit() {
            at += 1;
        }
        (at > start).then_some(at)
    };
    for (v_at, _) in version_output.match_indices('V') {
        let start = v_at + 1;
        let Some(major_end) = digits(start) else {
            continue;
        };
        if bytes.get(major_end) != Some(&b'.') {
            continue;
        }
        let Some(minor_end) = digits(major_end + 1) else {
            continue;
        };
        if bytes.get(minor_end) != Some(&b'.') {
            continue;
        }
        let Some(build_end) = digits(minor_end + 1) else {
            continue;
        };
        return Some(&version_output[start..build_end]);
    }
    None
}

/// `Internal/CMakeNVCCParseImplicitInfo.cmake`: `MATCHES "#\\\$ +NAME= *([^\n]*)\n"`.
/// Returns capture group 1 of every match, in order. CMake 3.28 uses the first; CMake 4 uses the
/// second when there are two.
fn cmake_nvcc_variable(output: &str, name: &str) -> Vec<String> {
    let mut values = Vec::new();
    for (at, _) in output.match_indices("#$") {
        let rest = &output[at + 2..];
        let after_spaces = rest.trim_start_matches(' ');
        if after_spaces.len() == rest.len() {
            continue; // ` +` needs at least one space.
        }
        let Some(value) = after_spaces
            .strip_prefix(name)
            .and_then(|r| r.strip_prefix('='))
        else {
            continue;
        };
        let value = value.trim_start_matches(' ');
        if let Some(newline) = value.find('\n') {
            values.push(value[..newline].to_string());
        }
    }
    values
}

/// `Internal/CMakeCUDAFindToolkit.cmake`: `MATCHES "\\#\\$ NAME=([^\r\n]*)"`, exactly one space.
fn cmake_find_toolkit_variable(output: &str, name: &str) -> Option<String> {
    let marker = format!("#$ {name}=");
    let rest = &output[output.find(&marker)? + marker.len()..];
    let end = rest.find(['\r', '\n']).unwrap_or(rest.len());
    Some(rest[..end].to_string())
}

/// `string(REGEX MATCHALL "-arch compute_([0-9]+)" ...)`: capture group 1 of every match.
fn cmake_default_architectures(output: &str) -> Vec<String> {
    output
        .match_indices("-arch compute_")
        .filter_map(|(at, marker)| {
            let digits: String = output[at + marker.len()..]
                .chars()
                .take_while(char::is_ascii_digit)
                .collect();
            (!digits.is_empty()).then_some(digits)
        })
        .collect()
}

/// `string(REGEX REPLACE "#\\\$ *[^= ]+=[^\n]*\n" "" ...)`: drop the variable assignments.
/// `[^= ]` also matches a newline, which this keeps.
fn cmake_remove_variable_assignments(output: &str) -> String {
    let mut kept = String::new();
    let mut rest = output;
    while let Some(at) = rest.find("#$") {
        let after = rest[at + 2..].trim_start_matches(' ');
        let name_len = after.find(['=', ' ']).unwrap_or(after.len());
        let is_assignment = name_len > 0 && after[name_len..].starts_with('=');
        let line_end = after[name_len..].find('\n');
        match (is_assignment, line_end) {
            (true, Some(newline)) => {
                kept.push_str(&rest[..at]);
                rest = &after[name_len + newline + 1..];
            }
            _ => {
                kept.push_str(&rest[..at + 2]);
                rest = &rest[at + 2..];
            }
        }
    }
    kept.push_str(rest);
    kept
}

/// What `cmake_nvcc_parse_implicit_info` extracts from `nvcc -v` output.
#[derive(Debug)]
struct CmakeImplicitInfo {
    path: Vec<String>,
    toolkit_include_directories: Vec<String>,
    architectures_default: Vec<String>,
    link_line: String,
    host_link_launcher: String,
    host_implicit_link_directories: Vec<String>,
    host_implicit_link_libraries: Vec<String>,
    runtime_library_default: &'static str,
}

/// A translation of `cmake_nvcc_parse_implicit_info`, in the same order as the macro.
fn cmake_nvcc_parse_implicit_info(output: &str) -> Result<CmakeImplicitInfo, String> {
    let single = |name: &str| -> Result<String, String> {
        let values = cmake_nvcc_variable(output, name);
        match values.as_slice() {
            [value] => Ok(value.clone()),
            // CMake 3.28 reads the first of two and CMake 4 the second, so require one.
            _ => Err(format!("expected one '{name}=' line, found {}", values.len())),
        }
    };
    let path = single("PATH")?;
    let libraries = single("LIBRARIES")?;
    let includes = single("INCLUDES")?;
    let system_includes = single("SYSTEM_INCLUDES")?;
    if libraries.is_empty() {
        return Err("empty LIBRARIES: CMake would not look for a link line".to_string());
    }

    // `string(REGEX REPLACE "\n+(#\\\$ )?" ";" ...)`, then pick the link line.
    let mut link_line = String::new();
    for line in cmake_remove_variable_assignments(output).split('\n') {
        let line = line.strip_prefix("#$ ").unwrap_or(line);
        if line.trim_start_matches(' ').starts_with("nvlink") {
            continue; // `MATCHES "^ *nvlink"`
        }
        if line.contains(&libraries) {
            link_line = line.to_string(); // `string(FIND ...)`; the last match stays.
        }
    }
    if link_line.is_empty() {
        return Err("Failed to extract nvcc implicit link line.".to_string());
    }

    // `separate_arguments(... UNIX_COMMAND ...)`, then CMAKE_PARSE_IMPLICIT_LINK_INFO.
    let words = tokenize_libiberty_buildargv(&link_line, usize::MAX).map_err(|e| e.to_string())?;
    let host_link_launcher = words.first().cloned().unwrap_or_default();
    let mut directories = Vec::new();
    let mut link_libraries = Vec::new();
    for word in &words[1..] {
        if let Some(dir) = word.strip_prefix("-L") {
            directories.push(dir.to_string());
        } else if let Some(lib) = word.strip_prefix("-l") {
            link_libraries.push(lib.to_string());
        }
    }
    let runtime_library_default = if link_libraries.iter().any(|lib| lib == "cudart_static") {
        "STATIC"
    } else if link_libraries.iter().any(|lib| lib == "cudart") {
        "SHARED"
    } else {
        "NONE"
    };

    // INCLUDES entries lose `-I`; SYSTEM_INCLUDES entries lose `-isystem`, and empty ones go.
    let mut toolkit_include_directories = Vec::new();
    for word in tokenize_libiberty_buildargv(&includes, usize::MAX).map_err(|e| e.to_string())? {
        toolkit_include_directories.push(word.strip_prefix("-I").unwrap_or(&word).to_string());
    }
    for word in
        tokenize_libiberty_buildargv(&system_includes, usize::MAX).map_err(|e| e.to_string())?
    {
        let dir = word.strip_prefix("-isystem").unwrap_or(&word);
        if !dir.is_empty() {
            toolkit_include_directories.push(dir.to_string());
        }
    }

    Ok(CmakeImplicitInfo {
        path: path.split(':').map(String::from).collect(),
        toolkit_include_directories,
        architectures_default: cmake_default_architectures(output),
        link_line,
        host_link_launcher,
        host_implicit_link_directories: directories,
        host_implicit_link_libraries: link_libraries,
        runtime_library_default,
    })
}

/// A classic single-prefix install.
fn usr_local_cuda_layout() -> NvccToolkitLayout {
    NvccToolkitLayout::monolithic(Path::new("/usr/local/cuda"), "targets/x86_64-linux")
}

/// A toolkit spread over separate store paths, as Nixpkgs packages it.
fn split_nixpkgs_layout() -> NvccToolkitLayout {
    let store = |name: &str| PathBuf::from(format!("/nix/store/{name}"));
    NvccToolkitLayout {
        bin_dir: store("1nvcc-cuda_nvcc-13.5.37/bin"),
        top: store("1nvcc-cuda_nvcc-13.5.37"),
        target_dir: "targets/x86_64-linux".to_string(),
        cicc_dir: store("2nvvm-libnvvm-13.5.37/nvvm/bin"),
        nvvmir_library_dir: store("2nvvm-libnvvm-13.5.37/nvvm/libdevice"),
        ld_library_path: vec![store("2nvvm-libnvvm-13.5.37/nvvm/lib64")],
        path: vec![
            store("2nvvm-libnvvm-13.5.37/nvvm/bin"),
            store("1nvcc-cuda_nvcc-13.5.37/bin"),
            store("5gcc-gcc-wrapper-15.2.0/bin"),
        ],
        include_dirs: vec![store("1nvcc-cuda_nvcc-13.5.37/include")],
        system_include_dirs: vec![
            store("3crt-cuda_cudart-13.5.37-dev/include"),
            store("4cccl-cuda_cccl-13.5.37-dev/include"),
        ],
        library_dirs: vec![
            store("3crt-cuda_cudart-13.5.37-stubs/lib/stubs"),
            store("3crt-cuda_cudart-13.5.37-lib/lib"),
            store("3crt-cuda_cudart-13.5.37-static/lib"),
        ],
        host_compiler: "/nix/store/5gcc-gcc-wrapper-15.2.0/bin/gcc".to_string(),
        host_link_launcher: "/nix/store/5gcc-gcc-wrapper-15.2.0/bin/g++".to_string(),
    }
}

#[test]
fn nvcc_version_banner_matches_cmake_vendor_and_version_regexes() {
    let banner = format_nvcc_version_banner();
    assert_eq!(
        banner,
        "nvcc: NVIDIA (R) Cuda compiler driver\n\
         Copyright (c) 2005-2026 NVIDIA Corporation\n\
         Built on Thu_Jan__1_00:00:01_UTC_1970\n\
         Cuda compilation tools, release 13.5, V13.5.37\n\
         Build cuda_13.5.r13.5/compiler.0_0\n"
    );
    assert_eq!(banner.lines().count(), 5);
    assert!(banner.lines().nth(2).unwrap().starts_with("Built on "));

    assert!(cmake_vendor_is_nvidia(&banner));
    assert!(!cmake_vendor_is_nvidia("clang version 23.0.0"));
    assert!(!banner.contains("clang version"), "the Clang vendor regex must not match");
    // The `V` in `NVIDIA` is not followed by a version, so the first match is the real one.
    assert_eq!(cmake_toolkit_version(&banner), Some("13.5.37"));
    assert_eq!(cmake_toolkit_version("NVIDIA V1.2 x"), None);

    assert_eq!(NVCC_PERSONA_VERSION.to_string(), "13.5.37");
    assert_eq!(NVCC_PERSONA_VERSION.release(), "13.5");
    assert_eq!(NVCC_PERSONA_VERSION.full(), "13.5.37");
    // CMake reads CMAKE_CUDA_COMPILER_VERSION from these macros and the ID from `__NVCC__`.
    assert_eq!(
        NVCC_PERSONA_VERSION.predefined_macros(),
        vec![
            ("__CUDACC__", "1".to_string()),
            ("__NVCC__", "1".to_string()),
            ("__CUDACC_VER_MAJOR__", "13".to_string()),
            ("__CUDACC_VER_MINOR__", "5".to_string()),
            ("__CUDACC_VER_BUILD__", "37".to_string()),
        ]
    );

    // Another version in the shape of a real CUDA 12.4 banner.
    let v12 = NvccVersion {
        major: 12,
        minor: 4,
        build: 131,
    };
    let banner12 = format_nvcc_version_banner_for(&v12, "Thu_Mar_28_02:18:24_PDT_2024");
    assert!(banner12.contains("Built on Thu_Mar_28_02:18:24_PDT_2024\n"));
    assert!(banner12.contains("Cuda compilation tools, release 12.4, V12.4.131\n"));
    assert!(banner12.contains("Build cuda_12.4.r12.4/compiler."));
    assert_eq!(cmake_toolkit_version(&banner12), Some("12.4.131"));
}

#[test]
fn nvcc_verbose_preamble_is_exact_for_a_monolithic_toolkit() {
    let layout = usr_local_cuda_layout();
    let preamble = format_nvcc_verbose_preamble(&layout);
    let expected = [
        "#$ _NVVM_BRANCH_=nvvm",
        "#$ _SPACE_= ",
        "#$ _CUDART_=cudart",
        "#$ _HERE_=/usr/local/cuda/bin",
        "#$ _THERE_=/usr/local/cuda/bin",
        "#$ _TARGET_SIZE_=",
        "#$ _TARGET_DIR_=",
        "#$ _TARGET_DIR_=targets/x86_64-linux",
        "#$ TOP=/usr/local/cuda/bin/..",
        "#$ CICC_PATH=/usr/local/cuda/bin/../nvvm/bin",
        "#$ NVVMIR_LIBRARY_DIR=/usr/local/cuda/bin/../nvvm/libdevice",
        "#$ LD_LIBRARY_PATH=/usr/local/cuda/bin/../lib",
        "#$ PATH=/usr/local/cuda/bin/../nvvm/bin:/usr/local/cuda/bin",
        "#$ INCLUDES=\"-I/usr/local/cuda/bin/../targets/x86_64-linux/include\"  ",
        "#$ SYSTEM_INCLUDES=",
        "#$ LIBRARIES=  \"-L/usr/local/cuda/bin/../targets/x86_64-linux/lib/stubs\" \
         \"-L/usr/local/cuda/bin/../targets/x86_64-linux/lib\"",
        "#$ CUDAFE_FLAGS=",
        "#$ PTXAS_FLAGS=",
    ];
    assert_eq!(preamble, expected.join("\n") + "\n");

    // `nvcc -v __cmake_determine_cuda`: the toolkit root and the device library root.
    assert_eq!(
        cmake_find_toolkit_variable(&preamble, "TOP").as_deref(),
        Some("/usr/local/cuda/bin/..")
    );
    let nvvmir = cmake_find_toolkit_variable(&preamble, "NVVMIR_LIBRARY_DIR").unwrap();
    assert!(
        nvvmir.ends_with("nvvm/libdevice"),
        "CMake only accepts a path ending in nvvm/libdevice: {nvvmir}"
    );

    // Every line is a variable assignment, so nothing is left once CMake removes them.
    assert_eq!(cmake_remove_variable_assignments(&preamble), "");
    assert_eq!(cmake_nvcc_variable(&preamble, "_SPACE_"), vec![""]);
    assert_eq!(cmake_nvcc_variable(&preamble, "SYSTEM_INCLUDES"), vec![""]);
    assert_eq!(
        cmake_nvcc_variable(&preamble, "_TARGET_DIR_"),
        vec!["", "targets/x86_64-linux"]
    );
    // `LD_LIBRARY_PATH=` must not be read as `PATH=`, nor `SYSTEM_INCLUDES=` as `INCLUDES=`.
    assert_eq!(
        cmake_nvcc_variable(&preamble, "PATH"),
        vec!["/usr/local/cuda/bin/../nvvm/bin:/usr/local/cuda/bin"]
    );
    assert_eq!(
        cmake_nvcc_variable(&preamble, "INCLUDES"),
        vec!["\"-I/usr/local/cuda/bin/../targets/x86_64-linux/include\"  "]
    );
}

#[test]
fn nvcc_verbose_trace_gives_cmake_its_implicit_link_information() {
    let layout = usr_local_cuda_layout();
    let job = NvccVerboseJob::cmake_compiler_id();
    assert_eq!(job.source, "CMakeCUDACompilerId.cu");
    assert_eq!(job.keep_dir.as_deref(), Some("tmp"));
    assert_eq!(job.sm_number, NVCC_PERSONA_DEFAULT_SM);
    let trace = format_nvcc_verbose_trace(&layout, &job);

    assert!(trace.starts_with(&format_nvcc_verbose_preamble(&layout)));
    assert!(trace.ends_with('\n'));
    assert!(trace.lines().all(|line| line.starts_with("#$ ")));
    let tools: Vec<&str> = trace
        .lines()
        .skip(format_nvcc_verbose_preamble(&layout).lines().count())
        .map(|line| line["#$ ".len()..].split(' ').next().unwrap())
        .collect();
    assert_eq!(
        tools,
        [
            "gcc", "cudafe++", "cicc", "ptxas", "fatbinary", "gcc", "nvlink", "fatbinary", "gcc",
            "g++"
        ]
    );

    let info = cmake_nvcc_parse_implicit_info(&trace).expect("CMake parses the trace");
    assert_eq!(
        info.path,
        ["/usr/local/cuda/bin/../nvvm/bin", "/usr/local/cuda/bin"]
    );
    assert_eq!(
        info.toolkit_include_directories,
        ["/usr/local/cuda/bin/../targets/x86_64-linux/include"]
    );
    assert_eq!(info.architectures_default, ["75"]);
    assert_eq!(info.host_link_launcher, "g++");
    assert!(info.link_line.starts_with("g++ "), "{}", info.link_line);
    assert!(info.link_line.ends_with("-o \"a.out\""), "{}", info.link_line);
    assert_eq!(
        info.host_implicit_link_directories,
        [
            "/usr/local/cuda/bin/../targets/x86_64-linux/lib/stubs",
            "/usr/local/cuda/bin/../targets/x86_64-linux/lib"
        ]
    );
    assert_eq!(
        info.host_implicit_link_libraries,
        ["cudadevrt", "cudart_static", "rt", "pthread", "dl"]
    );
    assert_eq!(info.runtime_library_default, "STATIC");

    // The identification compile defines the macros CMake's `CMakeCUDACompilerId.cu` tests.
    let first_command = trace.lines().find(|l| l.starts_with("#$ gcc ")).unwrap();
    for define in [
        "-D__CUDACC__",
        "-D__NVCC__",
        "-D__CUDACC_VER_MAJOR__=13",
        "-D__CUDACC_VER_MINOR__=5",
        "-D__CUDACC_VER_BUILD__=37",
        "\"CMakeCUDACompilerId.cu\"",
        "-o \"tmp/CMakeCUDACompilerId.cpp1.ii\"",
    ] {
        assert!(first_command.contains(define), "{define} in {first_command}");
    }
    assert!(trace.contains("#$ ptxas -arch=sm_75 -m64 \"tmp/CMakeCUDACompilerId.ptx\""));
    assert!(trace.contains(" -cpu-arch=X86_64 "));

    // The architecture and file names follow the job.
    let hopper = NvccVerboseJob {
        source: "src/kernels/attn.cu".to_string(),
        keep_dir: None,
        output: "attn".to_string(),
        sm_number: 90,
        version: NVCC_PERSONA_VERSION,
    };
    let aarch64 = NvccToolkitLayout::monolithic(Path::new("/opt/cuda"), "targets/sbsa-linux");
    let hopper_trace = format_nvcc_verbose_trace(&aarch64, &hopper);
    let hopper_info = cmake_nvcc_parse_implicit_info(&hopper_trace).unwrap();
    assert_eq!(hopper_info.architectures_default, ["90"]);
    assert!(hopper_info.link_line.ends_with("-o \"attn\""));
    assert!(hopper_trace.contains("\"src/kernels/attn.cu\" -o \"attn.cpp1.ii\""));
    assert!(hopper_trace.contains("-D__CUDA_ARCH_LIST__=900 "));
    assert!(hopper_trace.contains(" -cpu-arch=AARCH64 "));
}

#[test]
fn nvcc_verbose_trace_describes_a_split_nixpkgs_toolkit() {
    let layout = split_nixpkgs_layout();
    let preamble = format_nvcc_verbose_preamble(&layout);
    assert!(preamble.contains(
        "#$ INCLUDES=\"-I/nix/store/1nvcc-cuda_nvcc-13.5.37/include\"  \n\
         #$ SYSTEM_INCLUDES=-isystem \"/nix/store/3crt-cuda_cudart-13.5.37-dev/include\" \
         -isystem \"/nix/store/4cccl-cuda_cccl-13.5.37-dev/include\"\n\
         #$ LIBRARIES=  \"-L/nix/store/3crt-cuda_cudart-13.5.37-stubs/lib/stubs\" \
         \"-L/nix/store/3crt-cuda_cudart-13.5.37-lib/lib\" \
         \"-L/nix/store/3crt-cuda_cudart-13.5.37-static/lib\"\n"
    ));

    // The toolkit root and the device library root are in different store paths.
    assert_eq!(
        cmake_find_toolkit_variable(&preamble, "TOP").as_deref(),
        Some("/nix/store/1nvcc-cuda_nvcc-13.5.37")
    );
    assert_eq!(
        cmake_find_toolkit_variable(&preamble, "NVVMIR_LIBRARY_DIR").as_deref(),
        Some("/nix/store/2nvvm-libnvvm-13.5.37/nvvm/libdevice")
    );

    let trace = format_nvcc_verbose_trace(&layout, &NvccVerboseJob::cmake_compiler_id());
    let info = cmake_nvcc_parse_implicit_info(&trace).expect("CMake parses the trace");
    assert_eq!(
        info.toolkit_include_directories,
        [
            "/nix/store/1nvcc-cuda_nvcc-13.5.37/include",
            "/nix/store/3crt-cuda_cudart-13.5.37-dev/include",
            "/nix/store/4cccl-cuda_cccl-13.5.37-dev/include"
        ]
    );
    assert_eq!(
        info.host_implicit_link_directories,
        [
            "/nix/store/3crt-cuda_cudart-13.5.37-stubs/lib/stubs",
            "/nix/store/3crt-cuda_cudart-13.5.37-lib/lib",
            "/nix/store/3crt-cuda_cudart-13.5.37-static/lib"
        ]
    );
    // An absolute launcher is used as it is, with no search through PATH.
    assert_eq!(
        info.host_link_launcher,
        "/nix/store/5gcc-gcc-wrapper-15.2.0/bin/g++"
    );
    assert_eq!(info.path.len(), 3);
    assert_eq!(info.architectures_default, ["75"]);
    assert_eq!(info.runtime_library_default, "STATIC");
    assert!(trace.contains("\"/nix/store/1nvcc-cuda_nvcc-13.5.37/bin/crt/link.stub\""));

    // The nvlink line also carries the LIBRARIES text. CMake must skip it, not take it.
    let libraries = layout.libraries_value();
    let with_libraries: Vec<&str> = trace
        .lines()
        .filter(|line| !line.contains("LIBRARIES=") && line.contains(&libraries))
        .collect();
    assert_eq!(with_libraries.len(), 2);
    assert!(with_libraries[0].starts_with("#$ nvlink "));
    assert_eq!(with_libraries[1], format!("#$ {}", info.link_line));
}

#[test]
fn cmake_translation_rejects_output_that_real_cmake_rejects() {
    // Without the host link line CMake stops with "Failed to extract nvcc implicit link line."
    let layout = usr_local_cuda_layout();
    let preamble_only = format_nvcc_verbose_preamble(&layout);
    assert_eq!(
        cmake_nvcc_parse_implicit_info(&preamble_only).unwrap_err(),
        "Failed to extract nvcc implicit link line."
    );
    // A trace whose only LIBRARIES-bearing command is nvlink fails the same way.
    let trace = format_nvcc_verbose_trace(&layout, &NvccVerboseJob::cmake_compiler_id());
    let without_host_link: String = trace
        .lines()
        .filter(|line| !line.starts_with("#$ g++ "))
        .map(|line| format!("{line}\n"))
        .collect();
    assert_eq!(
        cmake_nvcc_parse_implicit_info(&without_host_link).unwrap_err(),
        "Failed to extract nvcc implicit link line."
    );
    // Command lines survive the removal of variable assignments, `-DNAME=value` included.
    let commands = cmake_remove_variable_assignments(&trace);
    assert_eq!(commands.lines().count(), 10);
    assert!(commands.starts_with("#$ gcc -D__CUDA_ARCH_LIST__=750 "));
}

/// Runs the real CMake modules over the persona's output. It needs `cmake` on `PATH`:
/// `cargo test -p gpucc-driver --test standards_and_nvcc_cmake -- --ignored`.
#[test]
#[ignore = "needs cmake on PATH"]
fn real_cmake_modules_parse_the_nvcc_persona_output() {
    const SCRIPT: &str = r##"
cmake_minimum_required(VERSION 3.28)
file(READ "${BANNER}" banner)
file(READ "${PREAMBLE}" preamble)
file(READ "${TRACE}" CMAKE_CUDA_COMPILER_PRODUCED_OUTPUT)

# CMakeDetermineCUDACompiler.cmake
if(NOT banner MATCHES "nvcc: NVIDIA \\(R\\) Cuda compiler driver")
  message(FATAL_ERROR "vendor regex did not match")
endif()
if(banner MATCHES "(clang version)")
  message(FATAL_ERROR "Clang vendor regex matched")
endif()
# Internal/CMakeCUDAFindToolkit.cmake
if(NOT banner MATCHES [=[V([0-9]+\.[0-9]+\.[0-9]+)]=])
  message(FATAL_ERROR "version regex did not match")
endif()
message("RESULT VERSION=${CMAKE_MATCH_1}")
if(NOT preamble MATCHES "\\#\\$ TOP=([^\r\n]*)")
  message(FATAL_ERROR "TOP regex did not match")
endif()
message("RESULT TOP=${CMAKE_MATCH_1}")
if(NOT preamble MATCHES "\\#\\$ NVVMIR_LIBRARY_DIR=([^\r\n]*)")
  message(FATAL_ERROR "NVVMIR_LIBRARY_DIR regex did not match")
endif()
set(nvvmir "${CMAKE_MATCH_1}")
if(NOT nvvmir MATCHES "nvvm/libdevice$")
  message(FATAL_ERROR "NVVMIR_LIBRARY_DIR does not end in nvvm/libdevice")
endif()
message("RESULT NVVMIR=${nvvmir}")

# Internal/CMakeNVCCParseImplicitInfo.cmake
include(CMakeParseImplicitLinkInfo)
include(Internal/CMakeNVCCParseImplicitInfo)
cmake_nvcc_parse_implicit_info(CUDA CMAKE_CUDA_)
message("RESULT ARCHS=${CMAKE_CUDA_ARCHITECTURES_DEFAULT}")
message("RESULT LAUNCHER=${CMAKE_CUDA_HOST_LINK_LAUNCHER}")
message("RESULT LIBS=${CMAKE_CUDA_HOST_IMPLICIT_LINK_LIBRARIES}")
message("RESULT DIRS=${CMAKE_CUDA_HOST_IMPLICIT_LINK_DIRECTORIES}")
message("RESULT RUNTIME=${CMAKE_CUDA_RUNTIME_LIBRARY_DEFAULT}")
message("RESULT INCLUDES=${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}")
"##;

    // CMake drops implicit link directories that do not exist, so the toolkit is made on disk.
    let tmp = TempDir::new("cmake");
    let root = tmp.0.join("cuda");
    for dir in [
        "bin",
        "nvvm/libdevice",
        "targets/x86_64-linux/include",
        "targets/x86_64-linux/lib/stubs",
        "sys/include",
    ] {
        fs::create_dir_all(root.join(dir)).unwrap();
    }
    let root = root.canonicalize().unwrap();
    let mut layout = NvccToolkitLayout::monolithic(&root, "targets/x86_64-linux");
    layout.system_include_dirs = vec![root.join("sys/include")];
    layout.host_link_launcher = "/usr/bin/g++".to_string();

    let banner = tmp.file("banner.txt", &format_nvcc_version_banner());
    let preamble = tmp.file("preamble.txt", &format_nvcc_verbose_preamble(&layout));
    let trace = tmp.file(
        "trace.txt",
        &format_nvcc_verbose_trace(&layout, &NvccVerboseJob::cmake_compiler_id()),
    );
    let script = tmp.file("check.cmake", SCRIPT);

    let output = std::process::Command::new("cmake")
        .arg(format!("-DBANNER={banner}"))
        .arg(format!("-DPREAMBLE={preamble}"))
        .arg(format!("-DTRACE={trace}"))
        .arg("-P")
        .arg(&script)
        .output()
        .expect("run cmake");
    let log = String::from_utf8_lossy(&output.stderr).into_owned()
        + &String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "cmake failed:\n{log}");
    let result = |name: &str| -> String {
        let marker = format!("RESULT {name}=");
        log.lines()
            .find_map(|line| line.strip_prefix(marker.as_str()))
            .unwrap_or_else(|| panic!("no {marker} in:\n{log}"))
            .to_string()
    };
    let root = root.display().to_string();

    assert_eq!(result("VERSION"), "13.5.37");
    assert_eq!(result("TOP"), format!("{root}/bin/.."));
    assert_eq!(result("NVVMIR"), format!("{root}/bin/../nvvm/libdevice"));
    assert_eq!(result("ARCHS"), "75");
    assert_eq!(result("LAUNCHER"), "/usr/bin/g++");
    assert_eq!(result("RUNTIME"), "STATIC");
    let libs = result("LIBS");
    assert!(libs.contains("cudadevrt;cudart_static;rt;pthread;dl"), "{libs}");
    let dirs = result("DIRS");
    assert!(dirs.contains(&format!("{root}/targets/x86_64-linux/lib/stubs")), "{dirs}");
    assert!(dirs.contains(&format!("{root}/targets/x86_64-linux/lib")), "{dirs}");
    let includes = result("INCLUDES");
    assert!(includes.contains(&format!("{root}/targets/x86_64-linux/include")), "{includes}");

    // The translation in this file agrees with the real module on the same input.
    let translated =
        cmake_nvcc_parse_implicit_info(&fs::read_to_string(&trace).unwrap()).unwrap();
    assert_eq!(translated.architectures_default.join(";"), result("ARCHS"));
    assert_eq!(translated.host_link_launcher, result("LAUNCHER"));
    assert_eq!(translated.runtime_library_default, result("RUNTIME"));
    assert_eq!(translated.host_implicit_link_libraries.join(";"), libs);
}

/// Has real CMake configure a `LANGUAGES CUDA` project against a stand-in `nvcc` that prints the
/// persona's text and compiles with `g++` under the persona's predefined macros. It needs
/// `cmake`, `make`, `g++`, `ar` and `bash` on `PATH`:
/// `cargo test -p gpucc-driver --test standards_and_nvcc_cmake -- --ignored`.
#[test]
#[ignore = "needs cmake, make, g++, ar and bash on PATH"]
fn real_cmake_identifies_the_persona_as_nvidia() {
    use std::os::unix::fs::PermissionsExt;
    use std::process::Command;

    const NVCC_SCRIPT: &str = r##"#!/usr/bin/env bash
# Stand-in nvcc: the text comes from gpucc-driver's nvcc persona, the compile from g++.
here="$(cd "$(dirname "$0")" && pwd)"
args=()
verbose=0
while [ $# -gt 0 ]; do
  case "$1" in
    --version) cat "$here/banner.txt"; exit 0 ;;
    __cmake_determine_cuda) cat "$here/preamble.txt" >&2; exit 1 ;;
    -v) verbose=1 ;;
    --keep) ;;
    --keep-dir) shift ;;
    -x) shift; args+=(-x c++) ;;
    -forward-unknown-to-host-compiler | --generate-code=*) ;;
    *.cu) args+=(-x c++ "$1" -x none) ;;
    *) args+=("$1") ;;
  esac
  shift
done
if [ "$verbose" = 1 ]; then cat "$here/trace.txt" >&2; fi
exec g++ @MACROS@ "${args[@]}"
"##;
    const CMAKE_LISTS: &str = r##"cmake_minimum_required(VERSION 3.28)
project(persona LANGUAGES CUDA)
foreach(var
    CMAKE_CUDA_COMPILER_ID CMAKE_CUDA_COMPILER_VERSION CMAKE_CUDA_COMPILER_TOOLKIT_VERSION
    CMAKE_CUDA_COMPILER_TOOLKIT_ROOT CMAKE_CUDA_COMPILER_LIBRARY_ROOT
    CMAKE_CUDA_ARCHITECTURES CMAKE_CUDA_HOST_LINK_LAUNCHER
    CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES CMAKE_CUDA_HOST_IMPLICIT_LINK_LIBRARIES
    CMAKE_CUDA_HOST_IMPLICIT_LINK_DIRECTORIES
    CMAKE_CUDA_RUNTIME_LIBRARY_DEFAULT CMAKE_CUDA_STANDARD_COMPUTED_DEFAULT
    CMAKE_CUDA_SIMULATE_ID CMAKE_CUDA_COMPILER_WORKS)
  message("RESULT ${var}=${${var}}")
endforeach()
"##;

    let tmp = TempDir::new("cmake-e2e");
    let root = tmp.0.join("cuda");
    for dir in [
        "bin",
        "nvvm/libdevice",
        "targets/x86_64-linux/include",
        "targets/x86_64-linux/lib/stubs",
    ] {
        fs::create_dir_all(root.join(dir)).unwrap();
    }
    let root = root.canonicalize().unwrap();
    for lib in ["libcudadevrt.a", "libcudart_static.a"] {
        let status = Command::new("ar")
            .arg("rcs")
            .arg(root.join("targets/x86_64-linux/lib").join(lib))
            .status()
            .expect("run ar");
        assert!(status.success());
    }

    let layout = NvccToolkitLayout::monolithic(&root, "targets/x86_64-linux");
    let bin = root.join("bin");
    fs::write(bin.join("banner.txt"), format_nvcc_version_banner()).unwrap();
    fs::write(bin.join("preamble.txt"), format_nvcc_verbose_preamble(&layout)).unwrap();
    fs::write(
        bin.join("trace.txt"),
        format_nvcc_verbose_trace(&layout, &NvccVerboseJob::cmake_compiler_id()),
    )
    .unwrap();
    let macros: Vec<String> = NVCC_PERSONA_VERSION
        .predefined_macros()
        .into_iter()
        .map(|(name, value)| format!("-D{name}={value}"))
        .collect();
    let nvcc = bin.join("nvcc");
    fs::write(&nvcc, NVCC_SCRIPT.replace("@MACROS@", &macros.join(" "))).unwrap();
    fs::set_permissions(&nvcc, fs::Permissions::from_mode(0o755)).unwrap();
    assert_eq!(
        DriverPersona::from_argv0(nvcc.to_str().unwrap()),
        DriverPersona::Nvcc
    );

    let project = tmp.0.join("project");
    fs::create_dir_all(&project).unwrap();
    fs::write(project.join("CMakeLists.txt"), CMAKE_LISTS).unwrap();
    let output = Command::new("cmake")
        .arg("-S")
        .arg(&project)
        .arg("-B")
        .arg(tmp.0.join("build"))
        .arg("-G")
        .arg("Unix Makefiles")
        .arg(format!("-DCMAKE_CUDA_COMPILER={}", nvcc.display()))
        .env_remove("CUDAFLAGS")
        .env_remove("CUDAHOSTCXX")
        .output()
        .expect("run cmake");
    let log = String::from_utf8_lossy(&output.stderr).into_owned()
        + &String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "cmake failed:\n{log}");
    let result = |name: &str| -> String {
        let marker = format!("RESULT {name}=");
        log.lines()
            .find_map(|line| line.strip_prefix(marker.as_str()))
            .unwrap_or_else(|| panic!("no {marker} in:\n{log}"))
            .to_string()
    };
    let root = root.display().to_string();

    assert_eq!(result("CMAKE_CUDA_COMPILER_ID"), "NVIDIA");
    assert_eq!(result("CMAKE_CUDA_COMPILER_VERSION"), "13.5.37");
    assert_eq!(result("CMAKE_CUDA_COMPILER_TOOLKIT_VERSION"), "13.5.37");
    assert_eq!(result("CMAKE_CUDA_COMPILER_TOOLKIT_ROOT"), root);
    assert_eq!(result("CMAKE_CUDA_COMPILER_LIBRARY_ROOT"), root);
    assert_eq!(result("CMAKE_CUDA_ARCHITECTURES"), "75");
    // `g++` is not an absolute path, so CMake looks it up; where it finds it depends on the host.
    let launcher = result("CMAKE_CUDA_HOST_LINK_LAUNCHER");
    assert!(launcher.ends_with("/g++"), "{launcher}");
    assert_eq!(
        result("CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES"),
        format!("{root}/targets/x86_64-linux/include")
    );
    assert_eq!(result("CMAKE_CUDA_RUNTIME_LIBRARY_DEFAULT"), "STATIC");
    assert_eq!(result("CMAKE_CUDA_SIMULATE_ID"), "GNU");
    assert_eq!(result("CMAKE_CUDA_COMPILER_WORKS"), "TRUE");
    // `cmake_cuda_filter_implicit_libs` removes cudadevrt, cudart_static, rt, pthread and dl,
    // which CMake adds back through CMAKE_CUDA_RUNTIME_LIBRARY. Nothing else was on the line.
    assert_eq!(result("CMAKE_CUDA_HOST_IMPLICIT_LINK_LIBRARIES"), "");
    let dirs = result("CMAKE_CUDA_HOST_IMPLICIT_LINK_DIRECTORIES");
    assert!(
        dirs.split(';').any(|dir| dir == format!("{root}/targets/x86_64-linux/lib")),
        "{dirs}"
    );
}

// ============================================================
// 4. NVCC command-line flags
// ============================================================

#[test]
fn options_file_expands_recursively_with_response_files() {
    let tmp = TempDir::new("optf");
    let leaf_rsp = tmp.file("leaf.rsp", "-DFROM_RSP=1 -I 'inc dir'\n");
    let inner = tmp.file(
        "inner.optf",
        &format!("--expt-relaxed-constexpr @{leaf_rsp}\n-Xptxas -O3\n"),
    );
    let second = tmp.file("second.optf", "-DSECOND\n");
    let outer = tmp.file(
        "outer.optf",
        &format!(
            "-std=c++20 -rdc=true\n--options-file {inner}\n\
             -gencode arch=compute_90a,code=sm_90a\n"
        ),
    );
    // A response file may itself name an options file.
    let top_rsp = tmp.file("top.rsp", &format!("-O2 -optf={second}\n"));

    let expanded = expand_response_args(&sv(&["-c", "-optf", &outer, "k.cu"])).unwrap();
    assert_eq!(
        expanded,
        [
            "-c",
            "-std=c++20",
            "-rdc=true",
            "--expt-relaxed-constexpr",
            "-DFROM_RSP=1",
            "-I",
            "inc dir",
            "-Xptxas",
            "-O3",
            "-gencode",
            "arch=compute_90a,code=sm_90a",
            "k.cu"
        ]
    );

    // All four spellings, a comma-separated list, and an options file reached through `@file`.
    for form in [
        sv(&["-optf", &outer]),
        sv(&["--options-file", &outer]),
        vec![format!("-optf={outer}")],
        vec![format!("--options-file={outer}")],
    ] {
        let mut args = form.clone();
        args.extend(sv(&["-c", "k.cu", "-o", "k.o"]));
        let cmd = parse_cli_with_response_files(&args).unwrap_or_else(|e| panic!("{form:?}: {e}"));
        assert_eq!(cmd.language_standard, Some(Cxx20), "{form:?}");
        assert!(cmd.gpu_rdc && cmd.expt_relaxed_constexpr && cmd.compile_only, "{form:?}");
        assert_eq!(cmd.ptxas_args, ["-O3"], "{form:?}");
        assert_eq!(cmd.gencode_specs.len(), 1, "{form:?}");
        assert!(cmd.gencode_specs[0].arch_accelerated, "{form:?}");
        assert_eq!(cmd.include_dirs[0].path, PathBuf::from("inc dir"), "{form:?}");
        assert_eq!(cmd.inputs, vec![PathBuf::from("k.cu")], "{form:?}");
        // `-optf` must not be read as `-o ptf`.
        assert_eq!(cmd.output, Some(PathBuf::from("k.o")), "{form:?}");
        assert!(cmd.options_files.is_empty(), "{form:?}");
    }
    let list = parse_cli_with_response_files(&sv(&["-optf", &format!("{second},{inner}"), "k.cu"]))
        .unwrap();
    assert_eq!(
        list.macros,
        vec![
            MacroDirective::Define {
                name: "SECOND".to_string(),
                value: "1".to_string()
            },
            MacroDirective::Define {
                name: "FROM_RSP".to_string(),
                value: "1".to_string()
            },
        ]
    );
    let via_rsp = parse_argv(&sv(&["nvcc", &format!("@{top_rsp}"), "k.cu"])).unwrap();
    assert_eq!(via_rsp.persona, DriverPersona::Nvcc);
    assert_eq!(via_rsp.macros.len(), 1);
    assert_eq!(via_rsp.codegen_abi_flags, ["-O2", "-DSECOND=1"]);

    // The same options file twice is fine; a cycle is not, through `-optf` or through `@file`.
    let twice = expand_response_args(&sv(&["-optf", &second, "-optf", &second])).unwrap();
    assert_eq!(twice, ["-DSECOND", "-DSECOND"]);
    let loop_a = tmp.0.join("loop_a.optf").display().to_string();
    let loop_b = tmp.file("loop_b.optf", &format!("-optf {loop_a}\n"));
    tmp.file("loop_a.optf", &format!("@{loop_b}\n"));
    for start in [sv(&["-optf", &loop_a]), vec![format!("@{loop_b}")]] {
        assert!(
            matches!(
                expand_response_args(&start),
                Err(CliError::ResponseFileCycle { .. })
            ),
            "{start:?}"
        );
    }
    let self_loop = tmp.0.join("self.optf").display().to_string();
    tmp.file("self.optf", &format!("--options-file={self_loop}\n"));
    assert!(matches!(
        expand_response_args(&sv(&["--options-file", &self_loop])),
        Err(CliError::ResponseFileCycle { .. })
    ));

    // A missing options file is an error, unlike a missing `@file`, which stays as written.
    let missing = tmp.0.join("missing.optf").display().to_string();
    assert!(matches!(
        expand_response_args(&sv(&["-optf", &missing])),
        Err(CliError::ResponseFileIo { .. })
    ));
    let not_a_file = tmp.0.display().to_string();
    assert!(matches!(
        expand_response_args(&sv(&["-optf", &not_a_file])),
        Err(CliError::ResponseFileIo { .. })
    ));
    assert_eq!(
        expand_response_args(&[format!("@{missing}")]).unwrap(),
        [format!("@{missing}")]
    );

    // Without expansion the parser records the file names and still reports a missing value.
    let raw = parse(&["-optf", "a.optf,b.optf", "--options-file=c.optf", "k.cu"]);
    assert_eq!(
        raw.options_files,
        [
            PathBuf::from("a.optf"),
            PathBuf::from("b.optf"),
            PathBuf::from("c.optf")
        ]
    );
    assert_eq!(raw.inputs, vec![PathBuf::from("k.cu")]);
    assert_eq!(raw.output, None);
    assert_eq!(
        parse_cli_with_response_files(&sv(&["k.cu", "-optf"])),
        Err(CliError::MissingFlagValue {
            flag: "-optf".to_string()
        })
    );
}

#[test]
fn device_compile_and_link_phases() {
    // `-dc` is `-rdc=true -c`; `-dw` is `-rdc=false -c`.
    for flag in ["-dc", "--device-c"] {
        let cmd = parse(&[flag, "k.cu", "-o", "k.o"]);
        assert!(cmd.compile_only && cmd.gpu_rdc, "{flag}");
        assert_eq!(cmd.nvcc_phase, NvccPhase::Default, "{flag}");
        assert_eq!(
            cmd.abi_flags_digest(),
            parse(&["-rdc=true", "-c", "k.cu", "-o", "k.o"]).abi_flags_digest(),
            "{flag}"
        );
    }
    for flag in ["-dw", "--device-w"] {
        let cmd = parse(&["-rdc=true", flag, "k.cu"]);
        assert!(cmd.compile_only && !cmd.gpu_rdc, "{flag}");
        assert_eq!(
            cmd.abi_flags_digest(),
            parse(&["-rdc=true", "-rdc=false", "-c", "k.cu"]).abi_flags_digest(),
            "{flag}"
        );
    }
    assert_ne!(
        parse(&["-dc", "k.cu"]).abi_flags_digest(),
        parse(&["-dw", "k.cu"]).abi_flags_digest()
    );
    // `-dc` and `-dw` are not `-D` macro definitions.
    assert!(parse(&["-dc", "-dw", "k.cu"]).macros.is_empty());

    let phases = [
        ("-dlink", "--device-link", NvccPhase::DeviceLink),
        ("-fatbin", "--fatbin", NvccPhase::Fatbin),
        ("-ptx", "--ptx", NvccPhase::Ptx),
        ("-cubin", "--cubin", NvccPhase::Cubin),
    ];
    let default_digest = parse(&["k.cu"]).abi_flags_digest();
    let mut digests = vec![default_digest];
    for (short, long, phase) in phases {
        for flag in [short, long] {
            let cmd = parse(&[flag, "k.cu", "-o", "out"]);
            assert_eq!(cmd.nvcc_phase, phase, "{flag}");
            assert!(!cmd.compile_only, "{flag}");
            assert_eq!(cmd.inputs, vec![PathBuf::from("k.cu")], "{flag}");
            assert_eq!(cmd.output, Some(PathBuf::from("out")), "{flag}");
        }
        digests.push(parse(&[short, "k.cu"]).abi_flags_digest());
    }
    digests.sort_unstable_by_key(|d| d.0);
    digests.dedup();
    assert_eq!(digests.len(), 5, "each phase has its own digest");
    assert_eq!(NvccPhase::default(), NvccPhase::Default);

    // The device link CMake runs for a shared library with relocatable device code.
    let dlink = parse_argv(&sv(&[
        "nvcc",
        "-forward-unknown-to-host-compiler",
        "-Xcompiler=-fPIC",
        "-Wno-deprecated-gpu-targets",
        "-shared",
        "-dlink",
        "a.o",
        "b.o",
        "-o",
        "cmake_device_link.o",
        "-L/cuda/lib64",
        "-lcudadevrt",
        "-lcudart_static",
    ]))
    .unwrap();
    assert_eq!(dlink.nvcc_phase, NvccPhase::DeviceLink);
    assert_eq!(dlink.inputs, [PathBuf::from("a.o"), PathBuf::from("b.o")]);
    assert_eq!(dlink.output, Some(PathBuf::from("cmake_device_link.o")));
    assert!(dlink.effective_language_standards().is_empty());
}

#[test]
fn nvcc_tool_option_lists_and_host_compiler_selection() {
    let cmd = parse(&[
        "-ccbin",
        "/nix/store/gcc/bin/g++",
        "-Xcompiler",
        "-fPIC,-mavx2",
        "-Xlinker",
        "-rpath,/opt/lib",
        "-Xptxas",
        "-O3,-v",
        "-Xfatbin",
        "-compress-all",
        "-Xcudafe",
        "--diag_suppress=declared_but_not_referenced",
        "-Xcicc",
        "-O2",
        "-Xnvlink",
        "--suppress-stack-size-warning",
        "k.cu",
    ]);
    assert_eq!(
        cmd.host_compiler_bindir,
        Some(PathBuf::from("/nix/store/gcc/bin/g++"))
    );
    assert_eq!(cmd.host_compiler_args, ["-fPIC", "-mavx2"]);
    assert_eq!(cmd.host_linker_args, ["-rpath", "/opt/lib"]);
    assert_eq!(cmd.ptxas_args, ["-O3", "-v"]);
    assert_eq!(cmd.fatbin_args, ["-compress-all"]);
    assert_eq!(cmd.cudafe_args, ["--diag_suppress=declared_but_not_referenced"]);
    assert_eq!(cmd.cicc_args, ["-O2"]);
    assert_eq!(cmd.nvlink_args, ["--suppress-stack-size-warning"]);
    assert_eq!(cmd.inputs, vec![PathBuf::from("k.cu")]);
    // `-v` inside `-Xptxas` is for ptxas, not this driver.
    assert!(!cmd.verbose);

    // Long names, `=` forms, and repeated options, which accumulate.
    let long = parse(&[
        "--compiler-bindir=/usr/bin",
        "--compiler-options",
        "-fPIC",
        "--compiler-options=-mavx2",
        "--linker-options=-rpath,/opt/lib",
        "--ptxas-options=-O3",
        "--ptxas-options",
        "-v",
        "--fatbin-options",
        "-compress-all",
        "-Xcudafe=--diag_suppress=declared_but_not_referenced",
        "-Xcicc=-O2",
        "--nvlink-options=--suppress-stack-size-warning",
        "k.cu",
    ]);
    assert_eq!(long.host_compiler_bindir, Some(PathBuf::from("/usr/bin")));
    assert_eq!(long.host_compiler_args, cmd.host_compiler_args);
    assert_eq!(long.host_linker_args, cmd.host_linker_args);
    assert_eq!(long.ptxas_args, cmd.ptxas_args);
    assert_eq!(long.fatbin_args, cmd.fatbin_args);
    assert_eq!(long.cudafe_args, cmd.cudafe_args);
    assert_eq!(long.cicc_args, cmd.cicc_args);
    assert_eq!(long.nvlink_args, cmd.nvlink_args);
    assert_eq!(long.abi_flags_digest(), cmd.abi_flags_digest());
    assert_eq!(
        parse(&["-ccbin=/usr/bin/gcc-15"]).host_compiler_bindir,
        Some(PathBuf::from("/usr/bin/gcc-15"))
    );

    // Device-tool options change the object file, so they change the digest. The host linker's
    // do not.
    let base = parse(&["-c", "k.cu"]).abi_flags_digest();
    for tool_flag in ["-Xptxas", "-Xfatbin", "-Xcudafe", "-Xcicc", "-Xnvlink"] {
        let o0 = parse(&[tool_flag, "-O0", "-c", "k.cu"]).abi_flags_digest();
        let o3 = parse(&[tool_flag, "-O3", "-c", "k.cu"]).abi_flags_digest();
        assert_ne!(o0, base, "{tool_flag}");
        assert_ne!(o0, o3, "{tool_flag}");
    }
    assert_ne!(
        parse(&["-Xptxas", "-O0", "-c", "k.cu"]).abi_flags_digest(),
        parse(&["-Xcicc", "-O0", "-c", "k.cu"]).abi_flags_digest()
    );
    assert_eq!(
        parse(&["-Xlinker", "-rpath,/a", "-c", "k.cu"]).abi_flags_digest(),
        base
    );

    for flag in ["-ccbin", "-Xlinker", "-Xptxas", "--fatbin-options", "-Xcudafe"] {
        assert_eq!(
            parse_cli(&sv(&["k.cu", flag])),
            Err(CliError::MissingFlagValue {
                flag: flag.to_string()
            })
        );
    }
}

#[test]
fn nvcc_experimental_rdc_and_forwarding_flags() {
    for flag in ["--expt-extended-lambda", "--extended-lambda"] {
        let cmd = parse(&[flag, "k.cu"]);
        assert!(cmd.expt_extended_lambda && !cmd.expt_relaxed_constexpr, "{flag}");
    }
    let relaxed = parse(&["--expt-relaxed-constexpr", "k.cu"]);
    assert!(relaxed.expt_relaxed_constexpr && !relaxed.expt_extended_lambda);

    for (flag, expected) in [
        ("-rdc=true", true),
        ("-rdc=false", false),
        ("--relocatable-device-code=true", true),
        ("--relocatable-device-code=false", false),
    ] {
        assert_eq!(parse(&[flag, "k.cu"]).gpu_rdc, expected, "{flag}");
    }
    assert!(parse(&["-rdc", "true", "k.cu"]).gpu_rdc);
    assert!(matches!(
        parse_cli(&sv(&["-rdc=maybe"])),
        Err(CliError::InvalidBooleanFlag { .. })
    ));

    // Unknown `-flags` are forwarded wherever the forwarding flag stands; known ones are not.
    let args = [
        "-O3",
        "-Xcompiler=-fPIC",
        "--forward-unknown-to-host-compiler",
        "-DNDEBUG",
        "-Wall",
        "-fvisibility=hidden",
        "-std=c++17",
        "-c",
        "k.cu",
        "-o",
        "k.o",
    ];
    let forwarded = parse(&args);
    assert!(forwarded.forward_unknown_to_host_compiler);
    assert!(!forwarded.forward_unknown_to_host_linker);
    assert_eq!(
        forwarded.host_compiler_args,
        ["-fPIC", "-O3", "-Wall", "-fvisibility=hidden"]
    );
    assert!(forwarded.host_linker_args.is_empty());
    let not_forwarded = parse(&args.map(|a| {
        if a == "--forward-unknown-to-host-compiler" {
            "-c"
        } else {
            a
        }
    }));
    assert_eq!(not_forwarded.host_compiler_args, ["-fPIC"]);

    // CMake 3.28 writes the flag with one dash.
    let single_dash = parse(&["-forward-unknown-to-host-compiler", "-O3", "-c", "k.cu"]);
    assert!(single_dash.forward_unknown_to_host_compiler);
    assert_eq!(single_dash.host_compiler_args, ["-O3"]);
    assert_eq!(single_dash.inputs, vec![PathBuf::from("k.cu")]);

    for flag in ["--forward-unknown-to-host-linker", "-forward-unknown-to-host-linker"] {
        let to_linker = parse(&[flag, "-Wl,--as-needed", "a.o"]);
        assert_eq!(to_linker.host_linker_args, ["-Wl,--as-needed"], "{flag}");
        assert!(to_linker.host_compiler_args.is_empty(), "{flag}");
    }
    for flag in ["--forward-unknown-opts", "-forward-unknown-opts"] {
        let both = parse(&[flag, "-pthread", "a.o"]);
        assert_eq!(both.host_compiler_args, ["-pthread"], "{flag}");
        assert_eq!(both.host_linker_args, ["-pthread"], "{flag}");
    }
}

#[test]
fn arch_accelerated_hopper_and_blackwell_gencode_targets() {
    assert_eq!(ARCH_ACCELERATED_SM_TARGETS, [90, 100, 103, 120, 121]);
    for sm in ARCH_ACCELERATED_SM_TARGETS {
        let generation = accelerated_generation(sm).expect("known accelerated target");
        assert_eq!(
            generation,
            if sm == 90 {
                AcceleratedGeneration::Hopper
            } else {
                AcceleratedGeneration::Blackwell
            },
            "sm_{sm}a"
        );

        // `-gencode arch=compute_NNa,code=sm_NNa`, separate and `=` forms.
        let clause = format!("arch=compute_{sm}a,code=sm_{sm}a");
        for form in [
            sv(&["-gencode", &clause]),
            vec![format!("-gencode={clause}")],
            sv(&["--generate-code", &clause]),
            vec![format!("--generate-code={clause}")],
        ] {
            let cmd = parse_cli(&form).unwrap_or_else(|e| panic!("{form:?}: {e}"));
            assert_eq!(cmd.gencode_specs.len(), 1, "{form:?}");
            let spec = &cmd.gencode_specs[0];
            assert_eq!(spec.virtual_arch, format!("compute_{sm}a"), "{form:?}");
            assert_eq!(spec.real_code, format!("sm_{sm}a"), "{form:?}");
            assert_eq!(spec.sm_number, sm, "{form:?}");
            assert!(spec.arch_accelerated, "{form:?}");
            assert!(spec.emit_cubin && !spec.emit_ptx, "{form:?}");
        }

        // A bracketed code list gives one cubin target and one PTX target, both accelerated.
        let list = format!("arch=compute_{sm}a,code=[sm_{sm}a,compute_{sm}a]");
        let cmd = parse(&["-gencode", &list]);
        assert_eq!(cmd.gencode_specs.len(), 2);
        assert!(cmd.gencode_specs.iter().all(|s| s.arch_accelerated && s.sm_number == sm));
        assert!(cmd.gencode_specs[0].emit_cubin && cmd.gencode_specs[1].emit_ptx);

        // The `-arch` shorthand.
        for form in [
            vec![format!("-arch=sm_{sm}a")],
            sv(&["-arch", &format!("sm_{sm}a")]),
            vec![format!("--gpu-architecture=sm_{sm}a")],
        ] {
            let cmd = parse_cli(&form).unwrap_or_else(|e| panic!("{form:?}: {e}"));
            let spec = &cmd.gencode_specs[0];
            assert!(spec.arch_accelerated && spec.sm_number == sm, "{form:?}");
            assert_eq!(spec.virtual_arch, format!("compute_{sm}a"), "{form:?}");
        }

        // The plain target of the same number is not accelerated, and has its own digest.
        let plain = parse(&["-gencode", &format!("arch=compute_{sm},code=sm_{sm}"), "k.cu"]);
        assert!(!plain.gencode_specs[0].arch_accelerated);
        let accelerated = parse(&["-gencode", &clause, "k.cu"]);
        assert_ne!(plain.abi_flags_digest(), accelerated.abi_flags_digest());
    }

    // All five in one command line, as a multi-target build passes them.
    let all = parse(&[
        "-gencode=arch=compute_90a,code=sm_90a",
        "-gencode=arch=compute_100a,code=sm_100a",
        "-gencode=arch=compute_103a,code=sm_103a",
        "-gencode=arch=compute_120a,code=sm_120a",
        "-gencode=arch=compute_121a,code=sm_121a",
        "-c",
        "k.cu",
    ]);
    assert_eq!(
        all.gencode_specs.iter().map(|s| s.sm_number).collect::<Vec<_>>(),
        ARCH_ACCELERATED_SM_TARGETS
    );
    assert!(all.gencode_specs.iter().all(|s| s.arch_accelerated));

    for sm in [50, 75, 80, 89, 110] {
        assert_eq!(accelerated_generation(sm), None, "sm_{sm}");
    }
    // The virtual architecture may not be newer than the real one, accelerated or not.
    assert!(matches!(
        parse_cli(&sv(&["-gencode", "arch=compute_121a,code=sm_90a"])),
        Err(CliError::InvalidGencodeSpec { .. })
    ));
}

#[test]
fn cmake_nvidia_cuda_command_lines_parse_as_nvcc() {
    // Compiler identification: `nvcc --keep --keep-dir tmp -v CMakeCUDACompilerId.cu`.
    let id = parse_argv(&sv(&[
        "/usr/local/cuda/bin/nvcc",
        "--keep",
        "--keep-dir",
        "tmp",
        "-ccbin=/usr/bin/g++",
        "-v",
        "CMakeCUDACompilerId.cu",
    ]))
    .unwrap();
    assert_eq!(id.persona, DriverPersona::Nvcc);
    assert!(id.verbose && id.keep_intermediates && !id.print_version);
    assert_eq!(id.keep_dir, Some(PathBuf::from("tmp")));
    assert_eq!(id.host_compiler_bindir, Some(PathBuf::from("/usr/bin/g++")));
    assert_eq!(id.inputs, vec![PathBuf::from("CMakeCUDACompilerId.cu")]);
    assert_eq!(
        id.effective_language_standard(Path::new("CMakeCUDACompilerId.cu")),
        Some(Cxx17)
    );

    // Toolkit discovery: `nvcc -v __cmake_determine_cuda` and `nvcc --version`.
    let probe = parse_argv(&sv(&["nvcc", "-v", "__cmake_determine_cuda"])).unwrap();
    assert!(probe.verbose);
    assert_eq!(probe.inputs, vec![PathBuf::from("__cmake_determine_cuda")]);
    assert!(parse_argv(&sv(&["nvcc", "--version"])).unwrap().print_version);

    // An object compile in the shape of `CMAKE_CUDA_COMPILE_OBJECT` with the NVIDIA flags from
    // `Compiler/NVIDIA.cmake` and `Compiler/NVIDIA-CUDA.cmake`.
    let compile = parse_argv(&sv(&[
        "nvcc",
        "-forward-unknown-to-host-compiler",
        "-DUSE_CUDA",
        "-I/src/include",
        "-isystem",
        "/cuda/include",
        "-O3",
        "-DNDEBUG",
        "-std=c++20",
        "--generate-code=arch=compute_90,code=[compute_90,sm_90]",
        "-Xcompiler=-fPIC",
        "-rdc=true",
        "-MD",
        "-MT",
        "CMakeFiles/k.dir/k.cu.o",
        "-MF",
        "CMakeFiles/k.dir/k.cu.o.d",
        "-x",
        "cu",
        "-c",
        "/src/k.cpp",
        "-o",
        "CMakeFiles/k.dir/k.cu.o",
    ]))
    .unwrap();
    assert!(compile.compile_only && compile.gpu_rdc && compile.depfile.enabled);
    assert_eq!(compile.inputs, vec![PathBuf::from("/src/k.cpp")]);
    assert_eq!(compile.output, Some(PathBuf::from("CMakeFiles/k.dir/k.cu.o")));
    assert_eq!(compile.explicit_language.as_deref(), Some("cu"));
    assert_eq!(compile.language_standard, Some(Cxx20));
    assert_eq!(compile.effective_language_standards(), vec![Cxx20]);
    assert_eq!(compile.host_compiler_args, ["-fPIC", "-O3"]);
    assert_eq!(compile.gencode_specs.len(), 2);
    assert_eq!(compile.include_dirs.len(), 2);
    assert_eq!(compile.include_dirs[1].tier, IncludeTier::Isystem);
    assert_eq!(compile.macros.len(), 2);

    // The nvcc long names for the common short flags, and this repository's own nvcc flags.
    let long = parse_argv(&sv(&[
        "nvcc",
        "--threads",
        "4",
        "--compile",
        "--output-file",
        "k.o",
        "--include-path",
        "inc/a,inc/b",
        "--system-include=/sys/inc",
        "--define-macro",
        "A=1,B",
        "--undefine-macro=C",
        "--std",
        "c++17",
        "--dryrun",
        "k.cu",
    ]))
    .unwrap();
    assert_eq!(long.threads, Some(4));
    assert!(long.compile_only && long.dry_run);
    assert_eq!(long.output, Some(PathBuf::from("k.o")));
    assert_eq!(
        long.include_dirs
            .iter()
            .map(|d| (d.tier, d.path.to_str().unwrap()))
            .collect::<Vec<_>>(),
        [
            (IncludeTier::Include, "inc/a"),
            (IncludeTier::Include, "inc/b"),
            (IncludeTier::Isystem, "/sys/inc")
        ]
    );
    assert_eq!(long.macros.len(), 3);
    assert_eq!(long.language_standard, Some(Cxx17));
    assert_eq!(long.inputs, vec![PathBuf::from("k.cu")]);

    let threads = parse(&["-t", "0", "--threads=8", "k.cu"]);
    assert_eq!(threads.threads, Some(8));
    assert_eq!(threads.inputs, vec![PathBuf::from("k.cu")]);
    assert_eq!(parse(&["-t", "k.cu"]).threads, None);
    assert!(matches!(
        parse_cli(&sv(&["--threads", "many"])),
        Err(CliError::InvalidNumericFlag { .. })
    ));
    let preprocess = parse(&["--preprocess", "-MMD", "k.cu"]);
    assert!(preprocess.preprocess_only);
}
