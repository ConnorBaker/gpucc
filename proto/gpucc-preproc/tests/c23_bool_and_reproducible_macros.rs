// SPDX-License-Identifier: MIT OR Apache-2.0
//! Verification & GCC differential tests for:
//! 1. C23 (`__STDC_VERSION__ >= 202311L` / `LangMode::C23`) and C++ `#if true` / `#if false`
//!    keyword evaluation, `__has_c_attribute`, and `<stdbool.h>` compatibility (Autoconf `AC_PROG_CC`).
//! 2. Reproducible `SOURCE_DATE_EPOCH` pure-Rust UTC civil-calendar formatting (`__DATE__`,
//!    `__TIME__`, `__TIMESTAMP__`), `__BASE_FILE__` across nested `#include`s / `-include` /
//!    `#line`, and `__COUNTER__` monotonic expansion.

#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use gpucc_preproc::{
    HeaderCache, LangMode, PpToken, PreprocConfig, PreprocError, PreprocTarget, Preprocessor,
    UtcCivilTimestamp, build_predefined_macros, has_c_attribute_value,
};

fn hermetic_preproc(cfg: PreprocConfig) -> Preprocessor {
    Preprocessor::with_new_cache(cfg.with_nostdlibinc())
}

fn spell(tokens: &[PpToken]) -> String {
    tokens
        .iter()
        .map(PpToken::spelling)
        .collect::<Vec<_>>()
        .join(" ")
}

fn host_gcc_available() -> bool {
    if std::env::var_os("GPUCC_PURE_SANDBOX").is_some() {
        return false;
    }
    Command::new("gcc")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

/// Return `-std=gnu23` if supported by host GCC (GCC 14+), else `-std=gnu2x` (GCC 13).
fn host_gcc_c23_flag() -> Option<&'static str> {
    if !host_gcc_available() {
        return None;
    }
    for flag in ["-std=gnu23", "-std=gnu2x"] {
        let ok = Command::new("gcc")
            .args([flag, "-x", "c", "-E", "-P", "/dev/null"])
            .output()
            .is_ok_and(|o| o.status.success());
        if ok {
            return Some(flag);
        }
    }
    None
}

// ============================================================================
// 1. C23 & C++ `#if true` / `#if false` + `<stdbool.h>` (`AC_PROG_CC`)
// ============================================================================

#[test]
fn c23_has_c_attribute_values_and_autoconf_probe() {
    let probe = r#"
#if !defined(__has_c_attribute)
#error "__has_c_attribute not defined"
#endif
#ifdef __has_c_attribute
#define ATTR nodiscard
#define NS __gnu__
#define C_PROBE(x) __has_c_attribute(x)
#if __has_c_attribute(ATTR) == 202311L && C_PROBE(NS::__unused__) == 1
probe_ok
#endif
#endif
__has_c_attribute(__nodiscard__) __has_c_attribute(ATTR) C_PROBE(ATTR)
__has_cpp_attribute(ATTR) __has_attribute(ATTR)
"#;
    // GNU C also allows these probes in ordinary text and older C dialects.
    for lang in [LangMode::C11, LangMode::C23] {
        let pp = hermetic_preproc(PreprocConfig::new(PreprocTarget::AArch64Linux, lang));
        let out = pp.preprocess_str(probe, Path::new("conftest.c")).unwrap();
        assert_eq!(
            spell(&out.tokens),
            "probe_ok 202311L 202311L 202311L 201907L 1",
            "{lang:?}"
        );
    }

    let pp = hermetic_preproc(PreprocConfig::new(
        PreprocTarget::X86_64Linux,
        LangMode::C23,
    ));
    for (attr, expected) in [
        ("deprecated", "202311L"),
        ("fallthrough", "202311L"),
        ("maybe_unused", "202311L"),
        ("nodiscard", "202311L"),
        ("noreturn", "202311L"),
        ("_Noreturn", "202311L"),
        ("unsequenced", "202311L"),
        ("__reproducible__", "202311L"),
        (" __nodiscard__ ", "202311L"),
        ("gnu :: aligned", "1"),
        ("__gnu__ :: __packed__", "1"),
        ("gnu::noinline", "1"),
        ("__gnu__::__deprecated__", "1"),
        ("noinline", "0"),
        ("likely", "0"),
        ("unknown", "0"),
        ("gnu::unknown", "0"),
        ("gnu::nodiscard", "0"),
        ("gnu::diagnose_if", "0"),
        ("gnu::init_priority", "0"),
        ("gnu::abi_tag", "0"),
        ("vendor::unknown", "0"),
        ("vendor::nodiscard", "0"),
    ] {
        let out = pp
            .preprocess_str(&format!("__has_c_attribute({attr})\n"), Path::new("attr.c"))
            .unwrap();
        assert_eq!(spell(&out.tokens), expected, "{attr}");
    }
    assert_eq!(has_c_attribute_value(None, "__nodiscard__"), 202311);
    assert_eq!(has_c_attribute_value(Some("__gnu__"), "__cold__"), 1);
}

#[test]
fn strict_c23_has_c_attribute_conditional_inclusion() {
    let src = r#"
#ifndef __has_c_attribute
#define __has_c_attribute(x) 0
#endif
#ifdef __has_c_attribute
ifdef_ok
#endif
#if defined __has_c_attribute && defined(__has_c_attribute)
defined_ok
#endif
#if 0
#elifndef __has_c_attribute
#error unexpected fallback
#elifdef __has_c_attribute
elif_ok
#endif
#define PACK __gnu__ :: __packed__
#define CHECK(x) __has_c_attribute(x)
#if CHECK( __nodiscard__ ) == 202311L && CHECK(PACK) && __has_c_attribute(gnu :: aligned)
attribute_ok
#endif
#if __has_c_attribute(vendor::unknown) || __has_c_attribute(vendor::defined)
#error unknown attribute
#endif
"#;
    let path = Path::new("strict.c");
    for cfg in [
        PreprocConfig::new(PreprocTarget::AArch64Linux, LangMode::C23),
        PreprocConfig::new(PreprocTarget::AArch64Linux, LangMode::C11)
            .define_kv("__STDC_VERSION__", "202311L"),
    ] {
        let pp = hermetic_preproc(cfg.with_gnu_extensions(false));
        let out = pp.preprocess_str(src, path).unwrap();
        assert_eq!(
            spell(&out.tokens),
            "ifdef_ok defined_ok elif_ok attribute_ok"
        );
        for bad in [
            "__has_c_attribute(nodiscard)",
            "#define __has_c_attribute(x) 0",
            "#undef __has_c_attribute",
        ] {
            let err = pp.preprocess_str(bad, path).unwrap_err();
            assert!(err.to_string().contains("__has_c_attribute"), "{err}");
        }
    }
}

#[test]
fn has_c_attribute_cpp_and_cuda_use_cpp_revisions() {
    // GCC exposes both operators, even in C++. libstdc++ <tuple> and CCCL
    // <cuda/std/__cccl/attributes.h> independently probe __has_cpp_attribute.
    let src = r#"
#if !defined __has_c_attribute || !defined(__has_cpp_attribute)
#error missing attribute operator
#endif
#if __has_cpp_attribute(__no_unique_address__)
tuple_ok
#endif
#define CPP_ATTR(x) __has_cpp_attribute(x)
#if CPP_ATTR(nodiscard) == 201907L && CPP_ATTR(maybe_unused) == 201603L
cccl_ok
#endif
__has_c_attribute( __nodiscard__ ) __has_c_attribute(likely) __has_c_attribute(noreturn)
__has_c_attribute(_Noreturn) __has_c_attribute(unsequenced) __has_c_attribute(reproducible)
__has_c_attribute(noinline) __has_c_attribute(gnu :: noinline) __has_c_attribute(gnu::abi_tag)
"#;
    for lang in [
        LangMode::Cxx17,
        LangMode::Cxx20,
        LangMode::CudaHost { sm_arch: 90 },
        LangMode::CudaDevice { sm_arch: 90 },
    ] {
        let pp = hermetic_preproc(PreprocConfig::new(PreprocTarget::AArch64Linux, lang));
        let out = pp.preprocess_str(src, Path::new("attr.cpp")).unwrap();
        assert_eq!(
            spell(&out.tokens),
            "tuple_ok cccl_ok 201907L 201803L 200809L 0 0 0 0 1 1",
            "{lang:?}"
        );
    }
}

#[test]
fn has_c_attribute_diagnoses_malformed_operands() {
    let pp = hermetic_preproc(PreprocConfig::new(
        PreprocTarget::AArch64Linux,
        LangMode::C23,
    ));
    for operand in [
        "",
        "(",
        "()",
        "(1)",
        "(1::name)",
        "(gnu::)",
        "(gnu : : aligned)",
        "(gnu::a::b)",
        "(nodiscard, likely)",
        "(unused",
        "((nodiscard)",
    ] {
        let src = format!("#if __has_c_attribute{operand}\n#endif\n");
        let err = pp.preprocess_str(&src, Path::new("bad.c")).unwrap_err();
        assert!(
            matches!(err, PreprocError::InvalidDirective { line: 1, .. }),
            "{err}"
        );
        assert!(err.to_string().contains("__has_c_attribute"), "{err}");
    }
    // The outer conditional can itself be unfinished at EOF.
    assert!(
        pp.preprocess_str("#if __has_c_attribute(", Path::new("eof.c"))
            .is_err()
    );
}

#[test]
fn c23_autoconf_ac_prog_cc_stdbool_and_if_true_false_keywords() {
    // Exact Autoconf `AC_PROG_CC` probe (`xz-5.8.4`, `bzip2`, `numactl`, `ucx`, `ucc`),
    // extended with `defined(true)` / `defined(false)` / `defined(bool)` checks.
    let probe = r##"
#if !true || false
#error "C23 true/false must evaluate to 1/0 before <stdbool.h>"
#endif
#if defined(true) || defined(false) || defined(bool)
#error "C23 true/false/bool are keywords, not predefined macros"
#endif
#ifdef true
#error "#ifdef true must be false in C23"
#endif

#include <stdbool.h>

#if !true
#error "true does not work in #if"
#endif
#if !(true && !false)
#error "true && !false must hold after <stdbool.h>"
#endif
#if defined(true) || defined(false) || defined(bool)
#error "C23 <stdbool.h> must not #define bool, true, or false"
#endif
#if !defined(__bool_true_false_are_defined) || (__bool_true_false_are_defined != 1)
#error "C23 <stdbool.h> must define __bool_true_false_are_defined to 1"
#endif
#if (true - 2) >= 0 || (true + true) != 2 || (false ? (1 / 0) : 42) != 42 || (true ? 7 : (1 / 0)) != 7
#error "C23 true must be signed intmax_t 1 with full short-circuit arithmetic"
#endif
#if (u8'a' - 98) <= 0 || u8'\xff' != 255
#error "C23 u8 character constants must be unsigned"
#endif
bool ok = true;
"##;

    // Mode A: Direct `LangMode::C23`.
    let c23_defs = build_predefined_macros(PreprocTarget::X86_64Linux, LangMode::C23);
    assert!(
        c23_defs
            .iter()
            .any(|(k, v)| k == "__STDC_VERSION__" && v == "202311L"),
        "LangMode::C23 must predefine __STDC_VERSION__=202311L"
    );
    assert!(!LangMode::C23.is_cxx());
    assert!(LangMode::C23.has_bool_keywords());

    let pp_c23 = hermetic_preproc(PreprocConfig::new(
        PreprocTarget::X86_64Linux,
        LangMode::C23,
    ));
    let out_c23 = pp_c23.preprocess_str(probe, Path::new("conftest.c")).unwrap();
    assert_eq!(out_c23.text.trim(), "bool ok = true;");

    // Mode B: `LangMode::C11` + `-D__STDC_VERSION__=202311L` (exact `gpucc-ng` `toolchain.rs` wiring!).
    let pp_driver_gnu23 = hermetic_preproc(
        PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C11)
            .define_kv("__STDC_VERSION__", "202311L"),
    );
    let out_gnu23 = pp_driver_gnu23
        .preprocess_str(probe, Path::new("conftest.c"))
        .unwrap();
    assert_eq!(out_gnu23.text.trim(), "bool ok = true;");

    // Explicit `#define true 0` macro override must still be honored by macro replacement & `defined(true)`.
    let override_src = r#"
#define true 0
#if defined(true) && !true
OVERRIDE_OK
#else
OVERRIDE_BAD
#endif
"#;
    assert_eq!(
        pp_c23
            .preprocess_str(override_src, Path::new("override.c"))
            .unwrap()
            .text
            .trim(),
        "OVERRIDE_OK"
    );
    assert_eq!(
        pp_driver_gnu23
            .preprocess_str(override_src, Path::new("override.c"))
            .unwrap()
            .text
            .trim(),
        "OVERRIDE_OK"
    );
}

#[test]
fn c11_c17_c89_vs_cxx17_stdbool_and_if_true_semantics() {
    // 1. Pre-C23 C modes: C11 (`201112L`), C17 (`201710L`), and C89 (`-U__STDC_VERSION__`).
    for cfg in [
        PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C11),
        PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C11)
            .define_kv("__STDC_VERSION__", "201710L"),
        PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C11).undef("__STDC_VERSION__"),
    ] {
        let pp = hermetic_preproc(cfg);
        let src = r#"
#if true
#error "unexpanded true must evaluate to 0 in pre-C23 C without <stdbool.h>"
#endif
#if !true && !false && !defined(true)
BEFORE_STDBOOL_OK
#endif

#include <stdbool.h>

#if !true || false
#error "true must expand to 1 after <stdbool.h> in pre-C23 C"
#endif
#if !defined(true) || !defined(false) || !defined(bool) || !defined(__bool_true_false_are_defined)
#error "pre-C23 <stdbool.h> must define bool, true, false, and __bool_true_false_are_defined"
#endif
bool flag = true;
"#;
        let out = pp.preprocess_str(src, Path::new("c11_bool.c")).unwrap();
        assert_eq!(out.text.trim(), "BEFORE_STDBOOL_OK\n_Bool flag = 1;");
    }

    // 2. C++17 & C++20: `true` is 1, `defined(true)` is 0 both before and after `<stdbool.h>`.
    for lang in [LangMode::Cxx17, LangMode::Cxx20] {
        let pp = hermetic_preproc(PreprocConfig::new(PreprocTarget::X86_64Linux, lang));
        let src = r#"
#if !(true && !false && !defined(true) && !defined(false))
#error "C++ true && !defined(true) must hold before <stdbool.h>"
#endif
#include <stdbool.h>
#if !(true && !false && !defined(true) && !defined(false) && !defined(bool) && defined(__bool_true_false_are_defined))
#error "C++ true && !defined(true) must hold after <stdbool.h>"
#endif
bool cxx_ok = true;
"#;
        let out = pp.preprocess_str(src, Path::new("cxx_bool.cpp")).unwrap();
        assert_eq!(out.text.trim(), "bool cxx_ok = true;");
    }

    // 3. Shared `Arc<HeaderCache>` across C11, C23, and C++17 TUs must never cross-contaminate `<stdbool.h>`.
    let shared_cache = Arc::new(HeaderCache::new());
    let src_probe = r#"
#include <stdbool.h>
#if true
T1
#else
T0
#endif
#if defined(true)
D1
#else
D0
#endif
"#;
    let pp_c11 = Preprocessor::new(
        PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C11).with_nostdlibinc(),
        Arc::clone(&shared_cache),
    );
    let pp_c23 = Preprocessor::new(
        PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C11)
            .with_nostdlibinc()
            .define_kv("__STDC_VERSION__", "202311L"),
        Arc::clone(&shared_cache),
    );
    let pp_cxx17 = Preprocessor::new(
        PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::Cxx17).with_nostdlibinc(),
        Arc::clone(&shared_cache),
    );
    assert_eq!(
        pp_c11.preprocess_str(src_probe, Path::new("a.c")).unwrap().text.trim(),
        "T1\nD1"
    );
    assert_eq!(
        pp_c23.preprocess_str(src_probe, Path::new("b.c")).unwrap().text.trim(),
        "T1\nD0"
    );
    assert_eq!(
        pp_cxx17
            .preprocess_str(src_probe, Path::new("c.cpp"))
            .unwrap()
            .text
            .trim(),
        "T1\nD0"
    );
}

#[test]
fn differential_gcc_c23_c11_cxx17_if_true_and_stdbool() {
    let Some(c23_flag) = host_gcc_c23_flag() else {
        eprintln!("SKIP differential_gcc_c23_c11_cxx17_if_true_and_stdbool: host gcc unavailable or GPUCC_PURE_SANDBOX");
        return;
    };

    let matrix_probe = r#"
#if true
BEFORE_TRUE_1
#else
BEFORE_TRUE_0
#endif
#if !false
BEFORE_NOT_FALSE_1
#else
BEFORE_NOT_FALSE_0
#endif
#if defined(true)
BEFORE_DEF_1
#else
BEFORE_DEF_0
#endif
#include <stdbool.h>
#if true && !false
AFTER_TRUE_1
#else
AFTER_TRUE_0
#endif
#if defined(true)
AFTER_DEF_1
#else
AFTER_DEF_0
#endif
#if defined(__bool_true_false_are_defined)
HAVE_MARKER_1
#else
HAVE_MARKER_0
#endif
"#;

    let cases: [(&str, &[&str], PreprocConfig); 3] = [
        (
            "c23",
            &[c23_flag, "-x", "c", "-E", "-P", "-"],
            PreprocConfig::new(PreprocTarget::host_linux(), LangMode::C11)
                .with_nostdlibinc()
                .define_kv("__STDC_VERSION__", "202311L"),
        ),
        (
            "c11",
            &["-std=c11", "-x", "c", "-E", "-P", "-"],
            PreprocConfig::new(PreprocTarget::host_linux(), LangMode::C11).with_nostdlibinc(),
        ),
        (
            "cxx17",
            &["-std=c++17", "-x", "c++", "-E", "-P", "-"],
            PreprocConfig::new(PreprocTarget::host_linux(), LangMode::Cxx17).with_nostdlibinc(),
        ),
    ];

    for (label, gcc_args, cfg) in cases {
        let mut child = Command::new("gcc")
            .args(gcc_args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn gcc");
        {
            use std::io::Write;
            child
                .stdin
                .as_mut()
                .unwrap()
                .write_all(matrix_probe.as_bytes())
                .unwrap();
        }
        let gcc_out = child.wait_with_output().unwrap();
        assert!(
            gcc_out.status.success(),
            "gcc failed on {label}: {}",
            String::from_utf8_lossy(&gcc_out.stderr)
        );
        let gcc_tokens: Vec<&str> = std::str::from_utf8(&gcc_out.stdout)
            .unwrap()
            .split_whitespace()
            .collect();

        let pp = Preprocessor::with_new_cache(cfg);
        let our_out = pp
            .preprocess_str(matrix_probe, Path::new("matrix.c"))
            .unwrap();
        let our_tokens: Vec<&str> = our_out.text.split_whitespace().collect();
        assert_eq!(our_tokens, gcc_tokens, "mismatch vs gcc -E on {label}");
    }
}

// ============================================================================
// 2. Reproducible `SOURCE_DATE_EPOCH` (`__DATE__`, `__TIME__`, `__TIMESTAMP__`)
// ============================================================================

#[test]
fn utc_civil_timestamp_exact_iso_formatting_and_leap_boundaries() {
    let cases: &[(u64, &str, &str, &str)] = &[
        // Unix epoch 0 & 1
        (
            0,
            "\"Jan  1 1970\"",
            "\"00:00:00\"",
            "\"Thu Jan  1 00:00:00 1970\"",
        ),
        (
            1,
            "\"Jan  1 1970\"",
            "\"00:00:01\"",
            "\"Thu Jan  1 00:00:01 1970\"",
        ),
        // Standard Nix `SOURCE_DATE_EPOCH=315532800` (1980-01-01 00:00:00 UTC)
        (
            315_532_800,
            "\"Jan  1 1980\"",
            "\"00:00:00\"",
            "\"Tue Jan  1 00:00:00 1980\"",
        ),
        // Year 2000 400-year leap day (2000-02-29 23:59:59 UTC)
        (
            951_868_799,
            "\"Feb 29 2000\"",
            "\"23:59:59\"",
            "\"Tue Feb 29 23:59:59 2000\"",
        ),
        // Single-digit day 2025-01-01 00:00:00 UTC (`1735689600`)
        (
            1_735_689_600,
            "\"Jan  1 2025\"",
            "\"00:00:00\"",
            "\"Wed Jan  1 00:00:00 2025\"",
        ),
        // Double-digit day 2025-01-15 12:05:05 UTC (`1736942705`)
        (
            1_736_942_705,
            "\"Jan 15 2025\"",
            "\"12:05:05\"",
            "\"Wed Jan 15 12:05:05 2025\"",
        ),
        // End of year 2024 leap year (2024-12-31 18:30:45 UTC = 1735669845)
        (
            1_735_669_845,
            "\"Dec 31 2024\"",
            "\"18:30:45\"",
            "\"Tue Dec 31 18:30:45 2024\"",
        ),
    ];

    for &(epoch, exp_date, exp_time, exp_ts) in cases {
        let ts = UtcCivilTimestamp::from_unix_seconds(epoch);
        assert_eq!(ts.date_literal(), exp_date, "epoch={epoch}");
        assert_eq!(ts.time_literal(), exp_time, "epoch={epoch}");
        assert_eq!(ts.timestamp_literal(), exp_ts, "epoch={epoch}");

        let pp = hermetic_preproc(
            PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C23)
                .with_source_date_epoch(epoch),
        );
        let src = r#"
#if !defined(__DATE__) || !defined(__TIME__) || !defined(__TIMESTAMP__)
#error "date/time/timestamp builtins must report as defined"
#endif
const char *d = __DATE__;
const char *t = __TIME__;
const char *ts = __TIMESTAMP__;
"#;
        let out = pp.preprocess_str(src, Path::new("numastat.c")).unwrap();
        let expected = format!(
            "const char *d = {exp_date};\nconst char *t = {exp_time};\nconst char *ts = {exp_ts};"
        );
        assert_eq!(out.text.trim(), expected, "epoch={epoch}");
    }
}

/// Subprocess child entry + parent test verifying live `std::env::var("SOURCE_DATE_EPOCH")`
/// reading (and fallback on invalid/unset `SOURCE_DATE_EPOCH`) with zero `unsafe` env mutation.
#[test]
fn env_source_date_epoch_subprocess_and_gcc_byte_for_byte_differential() {
    if let Ok(mode) = std::env::var("GPUCC_TEST_SDE_CHILD_MODE") {
        let pp = hermetic_preproc(PreprocConfig::new(
            PreprocTarget::host_linux(),
            LangMode::C23,
        ));
        let out = pp
            .preprocess_str("__DATE__\n__TIME__\n__TIMESTAMP__\n", Path::new("sde.c"))
            .unwrap();
        let lines: Vec<&str> = out.text.lines().collect();
        assert_eq!(lines.len(), 3, "unexpected output: {:?}", out.text);
        match mode.as_str() {
            "315532800" => {
                assert_eq!(lines[0], "\"Jan  1 1980\"");
                assert_eq!(lines[1], "\"00:00:00\"");
                assert_eq!(lines[2], "\"Tue Jan  1 00:00:00 1980\"");
            }
            "1735689600" => {
                assert_eq!(lines[0], "\"Jan  1 2025\"");
                assert_eq!(lines[1], "\"00:00:00\"");
                assert_eq!(lines[2], "\"Wed Jan  1 00:00:00 2025\"");
            }
            "1736942705" => {
                assert_eq!(lines[0], "\"Jan 15 2025\"");
                assert_eq!(lines[1], "\"12:05:05\"");
                assert_eq!(lines[2], "\"Wed Jan 15 12:05:05 2025\"");
            }
            "fallback" => {
                // Invalid or unset `SOURCE_DATE_EPOCH` falls back to `SystemTime::now()`.
                assert!(
                    lines[0].starts_with('"') && lines[0].ends_with('"') && lines[0].len() == 13,
                    "invalid __DATE__ fallback format: {}",
                    lines[0]
                );
                assert!(
                    lines[1].starts_with('"') && lines[1].ends_with('"') && lines[1].len() == 10,
                    "invalid __TIME__ fallback format: {}",
                    lines[1]
                );
            }
            other => panic!("unknown child mode: {other}"),
        }
        return;
    }

    let exe = std::env::current_exe().expect("test binary path");
    for (mode, sde_opt) in [
        ("315532800", Some("315532800")),
        ("1735689600", Some("1735689600")),
        ("1736942705", Some("1736942705")),
        ("fallback", Some("not-an-integer")),
        ("fallback", None),
    ] {
        let mut cmd = Command::new(&exe);
        cmd.args([
            "--exact",
            "env_source_date_epoch_subprocess_and_gcc_byte_for_byte_differential",
            "--nocapture",
        ])
        .env("GPUCC_TEST_SDE_CHILD_MODE", mode);
        match sde_opt {
            Some(v) => {
                cmd.env("SOURCE_DATE_EPOCH", v);
            }
            None => {
                cmd.env_remove("SOURCE_DATE_EPOCH");
            }
        }
        let out = cmd.output().expect("spawn test child");
        assert!(
            out.status.success(),
            "child mode={mode} sde={sde_opt:?} failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // Byte-for-byte differential check against `SOURCE_DATE_EPOCH=... gcc -E -P`!
    if !host_gcc_available() {
        eprintln!("SKIP gcc SOURCE_DATE_EPOCH differential: host gcc unavailable or GPUCC_PURE_SANDBOX");
        return;
    }

    let probe = "const char *build_date = __DATE__;\nconst char *build_time = __TIME__;\n";
    for epoch in [315_532_800u64, 1_735_689_600, 1_736_942_705, 1] {
        let mut child = Command::new("gcc")
            .args(["-x", "c", "-E", "-P", "-"])
            .env("SOURCE_DATE_EPOCH", epoch.to_string())
            .env("TZ", "UTC")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn gcc");
        {
            use std::io::Write;
            child
                .stdin
                .as_mut()
                .unwrap()
                .write_all(probe.as_bytes())
                .unwrap();
        }
        let gcc_out = child.wait_with_output().unwrap();
        assert!(gcc_out.status.success());
        let gcc_text = std::str::from_utf8(&gcc_out.stdout).unwrap();

        let pp = hermetic_preproc(
            PreprocConfig::new(PreprocTarget::host_linux(), LangMode::C11)
                .with_source_date_epoch(epoch),
        );
        let our_out = pp.preprocess_str(probe, Path::new("probe.c")).unwrap();
        assert_eq!(
            our_out.text, gcc_text,
            "byte-for-byte mismatch vs gcc -E for SOURCE_DATE_EPOCH={epoch}"
        );
    }
}

// ============================================================================
// 3. `__BASE_FILE__` vs `__FILE__` & `__COUNTER__` Monotonic Increments
// ============================================================================

#[test]
fn base_file_vs_file_across_preinclude_nested_includes_and_line_directives() {
    let cache = Arc::new(HeaderCache::new());
    cache.insert_virtual_file(
        "/proj/include/pre.h",
        b"const char *pre_f = __FILE__;\nconst char *pre_b = __BASE_FILE__;\n",
    );
    cache.insert_virtual_file(
        "/proj/include/leaf.h",
        b"const char *leaf_f = __FILE__;\nconst char *leaf_b = __BASE_FILE__;\n\
          #line 77 \"synthetic_leaf.h\"\n\
          const char *leaf2_f = __FILE__;\nconst char *leaf2_b = __BASE_FILE__;\n",
    );
    cache.insert_virtual_file(
        "/proj/include/mid.h",
        b"#include \"leaf.h\"\nconst char *mid_f = __FILE__;\nconst char *mid_b = __BASE_FILE__;\n",
    );
    cache.insert_virtual_file(
        "/proj/src/main_tu.c",
        b"#if !defined(__BASE_FILE__)\n#error \"__BASE_FILE__ must be defined\"\n#endif\n\
          #include \"mid.h\"\n\
          const char *root_f = __FILE__;\nconst char *root_b = __BASE_FILE__;\n\
          #line 500 \"synthetic_root.c\"\n\
          const char *root2_f = __FILE__;\nconst char *root2_b = __BASE_FILE__;\n",
    );

    let cfg = PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C23)
        .with_nostdinc(true)
        .add_include_dir("/proj/include")
        .add_pre_include("/proj/include/pre.h");
    let pp = Preprocessor::new(cfg, cache);
    let out = pp.preprocess_file(Path::new("/proj/src/main_tu.c")).unwrap();

    let expected = "\
const char *pre_f = \"/proj/include/pre.h\";
const char *pre_b = \"/proj/src/main_tu.c\";
const char *leaf_f = \"/proj/include/leaf.h\";
const char *leaf_b = \"/proj/src/main_tu.c\";
const char *leaf2_f = \"synthetic_leaf.h\";
const char *leaf2_b = \"/proj/src/main_tu.c\";
const char *mid_f = \"/proj/include/mid.h\";
const char *mid_b = \"/proj/src/main_tu.c\";
const char *root_f = \"/proj/src/main_tu.c\";
const char *root_b = \"/proj/src/main_tu.c\";
const char *root2_f = \"synthetic_root.c\";
const char *root2_b = \"/proj/src/main_tu.c\";";
    assert_eq!(out.text.trim(), expected);
}

#[test]
fn counter_monotonic_increments_paste_idioms_and_gcc_differential() {
    let cache = Arc::new(HeaderCache::new());
    cache.insert_virtual_file(
        "/proj/inc.h",
        b"int hdr_a = __COUNTER__;\nint hdr_b = __COUNTER__;\n",
    );

    let src = r#"
#if !defined(__COUNTER__)
#error "__COUNTER__ must be defined"
#endif
#define CAT_RAW(a, b) a ## b
#define CAT_EXP(a, b) CAT_RAW(a, b)
#define UNIQUE_SYM(prefix) CAT_EXP(prefix, __COUNTER__)
#define PAIR(x) x, __COUNTER__

int c0 = __COUNTER__;
#include "inc.h"
int UNIQUE_SYM(sym_) = 10;
int UNIQUE_SYM(sym_) = 20;
int raw_unexpanded = CAT_RAW(keep_, __COUNTER__);
int p0, p1 = PAIR(__COUNTER__);
#if __COUNTER__ == 7
int cond_ok = __COUNTER__;
#endif
"#;

    let cfg = PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C23)
        .with_nostdinc(true)
        .add_include_dir("/proj");
    let pp = Preprocessor::new(cfg, cache);
    let out = pp.preprocess_str(src, Path::new("/proj/tu.c")).unwrap();

    assert_eq!(
        spell(&out.tokens),
        "int c0 = 0 ; \
         int hdr_a = 1 ; \
         int hdr_b = 2 ; \
         int sym_3 = 10 ; \
         int sym_4 = 20 ; \
         int raw_unexpanded = keep___COUNTER__ ; \
         int p0 , p1 = 5 , 6 ; \
         int cond_ok = 8 ;"
    );

    // Differential check on real temporary files against `gcc -E -P` when available.
    if !host_gcc_available() {
        return;
    }
    let tmp_dir = std::env::temp_dir().join(format!("gpucc_preproc_diff_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).unwrap();
    let hdr_path = tmp_dir.join("sub_hdr.h");
    let tu_path = tmp_dir.join("root_tu.c");
    fs::write(
        &hdr_path,
        "const char *hf = __FILE__;\nconst char *hb = __BASE_FILE__;\nint hc = __COUNTER__;\n",
    )
    .unwrap();
    fs::write(
        &tu_path,
        "#define CAT2(a, b) a ## b\n\
         #define XCAT2(a, b) CAT2(a, b)\n\
         int c_first = __COUNTER__;\n\
         #include \"sub_hdr.h\"\n\
         const char *rf = __FILE__;\n\
         const char *rb = __BASE_FILE__;\n\
         int XCAT2(u_, __COUNTER__) = __COUNTER__;\n",
    )
    .unwrap();

    let gcc_out = Command::new("gcc")
        .args(["-E", "-P"])
        .arg(&tu_path)
        .output()
        .unwrap();
    assert!(gcc_out.status.success());
    let gcc_toks: Vec<&str> = std::str::from_utf8(&gcc_out.stdout)
        .unwrap()
        .split_whitespace()
        .collect();

    let pp_disk = Preprocessor::with_new_cache(
        PreprocConfig::new(PreprocTarget::host_linux(), LangMode::C11).with_nostdinc(true),
    );
    let our_disk = pp_disk.preprocess_file(&tu_path).unwrap();
    let our_toks: Vec<&str> = our_disk.text.split_whitespace().collect();
    let _ = fs::remove_dir_all(&tmp_dir);

    assert_eq!(our_toks, gcc_toks, "mismatch vs gcc -E on __BASE_FILE__/__COUNTER__");
}

#[test]
fn redteam_edge_cases_stringify_overrides_self_reference_and_chained_stdc_version() {
    // 1. `#x` vs `XSTR(x)` stringification of `__DATE__`, `__TIME__`, `__TIMESTAMP__`, `__BASE_FILE__`,
    //    CLI `-D__DATE__` override, and self-referential `#define __DATE__ __DATE__` termination.
    let pp = hermetic_preproc(
        PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C23)
            .with_source_date_epoch(315_532_800),
    );
    let src = r#"
#define STR(x) #x
#define XSTR(x) STR(x)
const char *raw_d = STR(__DATE__);
const char *exp_d = XSTR(__DATE__);
const char *exp_t = XSTR(__TIME__);
const char *exp_ts = XSTR(__TIMESTAMP__);
const char *exp_bf = XSTR(__BASE_FILE__);
"#;
    let out = pp
        .preprocess_str(src, Path::new("dir/with\\slash/tu.c"))
        .unwrap();
    let expected = "\
const char *raw_d = \"__DATE__\";
const char *exp_d = \"\\\"Jan  1 1980\\\"\";
const char *exp_t = \"\\\"00:00:00\\\"\";
const char *exp_ts = \"\\\"Tue Jan  1 00:00:00 1980\\\"\";
const char *exp_bf = \"\\\"dir/with\\\\\\\\slash/tu.c\\\"\";";
    assert_eq!(out.text.trim(), expected);

    // Explicit `-D__DATE__` override wins cleanly, and `#define __TIME__ __TIME__` terminates via blue paint.
    let pp_override = hermetic_preproc(
        PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C11)
            .with_source_date_epoch(315_532_800)
            .define_kv("__DATE__", "\"CustomDate\""),
    );
    let self_ref_src = "#define __TIME__ __TIME__\n__DATE__\n__TIME__\n";
    let out_ov = pp_override
        .preprocess_str(self_ref_src, Path::new("ov.c"))
        .unwrap();
    assert_eq!(out_ov.text.trim(), "\"CustomDate\"\n__TIME__");

    // 2. `#elif true` / `#elif false` and parenthesized/chained `__STDC_VERSION__`.
    let pp_chained = hermetic_preproc(
        PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C11)
            .define_kv("MY_C23_VER", "202311L")
            .define_kv("__STDC_VERSION__", "(MY_C23_VER)"),
    );
    let elif_src = r#"
#if false
WRONG_1
#elif false
WRONG_2
#elif true
TAKEN_ELIF_TRUE
#else
WRONG_3
#endif
"#;
    assert_eq!(
        pp_chained
            .preprocess_str(elif_src, Path::new("elif.c"))
            .unwrap()
            .text
            .trim(),
        "TAKEN_ELIF_TRUE"
    );
}

