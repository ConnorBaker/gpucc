//! Comprehensive Algebraic Property, C11/C++20/GNU/CUDA Torture, Concurrency, & Adversarial Suite
//! for `gpucc-preproc`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};
use std::thread;

use gpucc_driver::{DepfileOptions, format_depfile, parse_cli};
use gpucc_preproc::{
    CondDirective, CondDirectiveKind, CondError, CondMaskMonoid, ExprError, HeaderCache, LangMode,
    MAX_EXPANSION_TOKENS, MAX_INCLUDE_DEPTH, PreprocConfig, PreprocError, PreprocTarget,
    Preprocessor, WarningKind, parallel_cond_prefix_scan, parallel_cond_reduce,
    sequential_cond_prefix_scan,
};

/// Simple deterministic SplitMix64 PRNG (zero external crates).
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper_exclusive: usize) -> usize {
        (self.next_u64() as usize) % upper_exclusive
    }
}

fn random_monoid_element(rng: &mut SplitMix64, base_line: &mut u32) -> CondMaskMonoid {
    const KINDS: [CondDirectiveKind; 8] = [
        CondDirectiveKind::If,
        CondDirectiveKind::Ifdef,
        CondDirectiveKind::Ifndef,
        CondDirectiveKind::Elif,
        CondDirectiveKind::Elifdef,
        CondDirectiveKind::Elifndef,
        CondDirectiveKind::Else,
        CondDirectiveKind::Endif,
    ];

    let len = rng.gen_range(6); // 0..=5 directives (0 = identity!)
    let mut acc = CondMaskMonoid::identity();
    for _ in 0..len {
        *base_line += 1;
        // Mix neutral non-directive lines with all 8 conditional directive kinds.
        let choice = rng.gen_range(10);
        let elem = if choice < 2 {
            CondMaskMonoid::identity()
        } else {
            let kind = KINDS[choice - 2];
            CondMaskMonoid::from_directive(CondDirective {
                kind,
                line: *base_line,
            })
        };
        acc = acc * elem;
    }
    acc
}

// ============================================================================
// 1. Algebraic Conditional Directive Monoid & Parallel Prefix Scan Tests
// ============================================================================

#[test]
fn prop_cond_mask_monoid_strict_associativity_and_identity() {
    let mut rng = SplitMix64::new(0xC0DE_CAFE_2026_1234);

    // Test 3,000 random triples (a, b, c) including malformed/error-producing sequences!
    for iter in 0..3_000 {
        let mut line_counter = (iter as u32) * 32;
        let a = random_monoid_element(&mut rng, &mut line_counter);
        let b = random_monoid_element(&mut rng, &mut line_counter);
        let c = random_monoid_element(&mut rng, &mut line_counter);
        let e = CondMaskMonoid::identity();

        assert_eq!(&e * &a, a, "left identity failed at iter {iter}");
        assert_eq!(&a * &e, a, "right identity failed at iter {iter}");

        let lhs = (&a * &b) * c.clone();
        let rhs = a.clone() * (&b * &c);
        assert_eq!(
            lhs, rhs,
            "monoid associativity (a * b) * c == a * (b * c) violated at iter {iter}:\na={a:?}\nb={b:?}\nc={c:?}"
        );
        assert_eq!(lhs.finalize(), rhs.finalize());
    }
}

#[test]
fn prop_parallel_cond_prefix_scan_matches_sequential_across_worker_counts() {
    let mut rng = SplitMix64::new(0x7777_8888_9999_AAAA);
    const KINDS: [CondDirectiveKind; 8] = [
        CondDirectiveKind::If,
        CondDirectiveKind::Ifdef,
        CondDirectiveKind::Ifndef,
        CondDirectiveKind::Elif,
        CondDirectiveKind::Elifdef,
        CondDirectiveKind::Elifndef,
        CondDirectiveKind::Else,
        CondDirectiveKind::Endif,
    ];

    // 1. Test on 64 random chaotic streams (both valid and invalid).
    for trial in 0..64 {
        let n = 1 + rng.gen_range(250);
        let mut stream = Vec::with_capacity(n);
        for i in 0..n {
            let choice = rng.gen_range(11);
            if choice < 3 {
                stream.push(CondMaskMonoid::identity());
            } else {
                stream.push(CondMaskMonoid::from_directive(CondDirective {
                    kind: KINDS[choice - 3],
                    line: (i + 1) as u32,
                }));
            }
        }

        let expected = sequential_cond_prefix_scan(&stream);
        for workers in [1, 2, 3, 4, 7, 8, 16] {
            let par = parallel_cond_prefix_scan(&stream, workers);
            assert_eq!(
                par, expected,
                "parallel_cond_prefix_scan mismatch on trial {trial} with workers={workers}"
            );
            let reduced = parallel_cond_reduce(&stream, workers);
            assert_eq!(Some(&reduced), expected.last());
        }
    }

    // 2. Test a deep valid balanced Dyck stream and verify active_depth() at every prefix.
    let balanced = vec![
        CondMaskMonoid::from_directive(CondDirective {
            kind: CondDirectiveKind::If,
            line: 1,
        }),
        CondMaskMonoid::from_directive(CondDirective {
            kind: CondDirectiveKind::Ifdef,
            line: 2,
        }),
        CondMaskMonoid::from_directive(CondDirective {
            kind: CondDirectiveKind::Else,
            line: 3,
        }),
        CondMaskMonoid::from_directive(CondDirective {
            kind: CondDirectiveKind::Endif,
            line: 4,
        }),
        CondMaskMonoid::from_directive(CondDirective {
            kind: CondDirectiveKind::Elif,
            line: 5,
        }),
        CondMaskMonoid::from_directive(CondDirective {
            kind: CondDirectiveKind::Else,
            line: 6,
        }),
        CondMaskMonoid::from_directive(CondDirective {
            kind: CondDirectiveKind::Endif,
            line: 7,
        }),
    ];
    let prefixes = parallel_cond_prefix_scan(&balanced, 4);
    let depths: Vec<Option<usize>> = prefixes.iter().map(CondMaskMonoid::active_depth).collect();
    assert_eq!(
        depths,
        vec![
            Some(1),
            Some(2),
            Some(2),
            Some(1),
            Some(1),
            Some(1),
            Some(0)
        ]
    );
    assert_eq!(prefixes.last().unwrap().finalize(), Ok(()));
}

#[test]
fn test_conditional_nesting_error_diagnostics() {
    let pp = Preprocessor::with_new_cache(PreprocConfig::default().with_nostdinc(true));

    // Unclosed #if
    let err = pp
        .preprocess_str("#if 1\nint x = 1;\n", Path::new("unclosed.c"))
        .unwrap_err();
    assert_eq!(
        err,
        PreprocError::ConditionalNesting {
            file: "unclosed.c".to_string(),
            error: CondError::UnclosedConditional { line: 1 },
        }
    );

    // Stray #endif
    let err = pp
        .preprocess_str("int x = 1;\n#endif\n", Path::new("stray_endif.c"))
        .unwrap_err();
    assert_eq!(
        err,
        PreprocError::ConditionalNesting {
            file: "stray_endif.c".to_string(),
            error: CondError::StrayEndif { line: 2 },
        }
    );

    // Duplicate #else after #else
    let err = pp
        .preprocess_str(
            "#ifdef FOO\nint a;\n#else\nint b;\n#else\nint c;\n#endif\n",
            Path::new("dup_else.c"),
        )
        .unwrap_err();
    assert_eq!(
        err,
        PreprocError::ConditionalNesting {
            file: "dup_else.c".to_string(),
            error: CondError::ElseAfterElse {
                first_else_line: 3,
                second_else_line: 5,
            },
        }
    );

    // #elif after #else (even inside an outer #if 0!)
    let err = pp
        .preprocess_str(
            "#if 0\n#if 1\n#else\n#elif 1\n#endif\n#endif\n",
            Path::new("elif_after_else.c"),
        )
        .unwrap_err();
    assert_eq!(
        err,
        PreprocError::ConditionalNesting {
            file: "elif_after_else.c".to_string(),
            error: CondError::ElifAfterElse {
                else_line: 3,
                elif_line: 4,
            },
        }
    );
}

// ============================================================================
// 2. `#if` / `#elif` Constant-Expression Evaluator & Short-Circuit Tests
// ============================================================================

#[test]
fn test_if_expr_short_circuit_signed_unsigned_literals_and_builtins() {
    let cache = Arc::new(HeaderCache::new());
    cache.insert_virtual_file("/virt/inc/present.h", b"int present_hdr;\n");

    let cfg = PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::Cxx20)
        .with_nostdinc(true)
        .add_include_dir("/virt/inc")
        .define("VAL_HEX=0x1'0000ULL")
        .define("VAL_BIN=0b1010'0101")
        .define("VAL_OCT=0'77")
        .define("VAL_DEC=1'000'000")
        .define("ALIAS_TARGET=99");

    let pp = Preprocessor::new(cfg, Arc::clone(&cache));
    let src = r#"
#if (0 && (1 / 0))
int bad_and = 1;
#elif (1 || (1 % 0)) && (1 ? 10 : (1 / 0)) == 10 && (0 ? (1 / 0) : 20) == 20
int short_circuit_ok = 1;
#elif 1 / 0
int dead_elif_never_evaluated = 1;
#endif

// C11 §6.10.1 signed vs unsigned conversions: `-1 < 0U` is FALSE (`-1` promotes to UINT64_MAX),
// whereas `-1 < 0` is TRUE, and `(1 ? -1 : (1 / 0U)) > 0` is TRUE!
#if (-1 < 0) && !(-1 < 0U) && ((1 ? -1 : (1 / 0U)) > 0)
int signedness_ok = 1;
#endif

// Literals: hex, binary, octal, digit separators, char escapes, C++ `true`, unknown ident -> 0.
#if VAL_HEX == 65536ULL && VAL_BIN == 165 && VAL_OCT == 63 && VAL_DEC == 1000000 \
    && 'A' == 0x41 && '\x41' == 65 && '\n' == 10 && '\101' == 65 \
    && UNKNOWN_IDENT_XYZ == 0 && true && !false \
    && ((~0ULL >> 60) == 0xFULL) && ((-16 >> 2) == -4)
int literals_and_ops_ok = 1;
#endif

// `defined` MUST NOT expand its operand (`ALIAS_TARGET` stays identifier `ALIAS_TARGET`, not `99`!).
#if defined(ALIAS_TARGET) && defined ALIAS_TARGET && !defined(NO_SUCH_MACRO)
int defined_ok = 1;
#endif

// `__has_include` and `__has_builtin` (including `#ifdef __has_include`).
#ifdef __has_include
#  if __has_include(<present.h>) && !__has_include(<missing.h>) \
      && __has_builtin(__builtin_expect) && !__has_builtin(__builtin_totally_fake_xyz)
int feature_probes_ok = 1;
#  endif
#endif

// C23 / C++23 `#elifdef` and `#elifndef`.
#ifdef NO_SUCH_MACRO
int branch = 0;
#elifndef ALIAS_TARGET
int branch = 1;
#elifdef ALIAS_TARGET
int elifdef_ok = 1;
#else
int branch = 3;
#endif
"#;

    let out = pp.preprocess_str(src, Path::new("/virt/test.cpp")).unwrap();
    assert!(out.text.contains("int short_circuit_ok = 1;"), "{}", out.text);
    assert!(!out.text.contains("bad_and"));
    assert!(!out.text.contains("dead_elif_never_evaluated"));
    assert!(out.text.contains("int signedness_ok = 1;"), "{}", out.text);
    assert!(out.text.contains("int literals_and_ops_ok = 1;"), "{}", out.text);
    assert!(out.text.contains("int defined_ok = 1;"), "{}", out.text);
    assert!(out.text.contains("int feature_probes_ok = 1;"), "{}", out.text);
    assert!(out.text.contains("int elifdef_ok = 1;"), "{}", out.text);

    // Live division by zero MUST fail with DivisionByZero!
    let div_err = pp
        .preprocess_str("#if 1 && (1 / 0)\nint x;\n#endif\n", Path::new("div0.c"))
        .unwrap_err();
    assert_eq!(
        div_err,
        PreprocError::InvalidExpr {
            file: "div0.c".to_string(),
            line: 1,
            error: ExprError::DivisionByZero,
        }
    );
}

// ============================================================================
// 3. C11 §6.10.3.4 Blue-Paint Recursion, Variadics, `__VA_OPT__`, `, ## __VA_ARGS__`,
//    Stringification, Placemarker Pasting, Raw Strings, & Comment Splicing
// ============================================================================

#[test]
fn test_blue_paint_self_mutual_and_iso_c11_6_10_3_5_example_3() {
    let pp = Preprocessor::with_new_cache(PreprocConfig::default().with_nostdinc(true));

    // 1. Direct self-recursion & mutual object/function recursion MUST terminate cleanly!
    let rec_src = r#"
#define SELF(x) SELF(x + 1)
#define MUT_A MUT_B
#define MUT_B MUT_A
#define FN_A(v) FN_B(v + 1)
#define FN_B(v) FN_A(v * 2)

int r1 = SELF(10);
int r2 = MUT_A;
int r3 = FN_A(5);
"#;
    let rec_out = pp.preprocess_str(rec_src, Path::new("rec.c")).unwrap();
    assert!(rec_out.text.contains("int r1 = SELF(10 + 1);"), "{}", rec_out.text);
    assert!(rec_out.text.contains("int r2 = MUT_A;"), "{}", rec_out.text);
    assert!(rec_out.text.contains("int r3 = FN_A((5 + 1) * 2);") || rec_out.text.contains("int r3 = FN_A(5 + 1 * 2);"), "{}", rec_out.text);

    // 2. ISO/IEC 9899:2011 (C11) §6.10.3.5 Example 3 verbatim!
    let iso_c11_ex3 = r#"
#define x    3
#define f(a) f(x * (a))
#undef  x
#define x    2
#define g    f
#define z    z[0]
#define h    g(~
#define m(a) a(w)
#define w    0,1
#define t(a) a
#define p()  int
#define q(x) x
#define r(x,y) x ## y
#define str(x) # x

f(y+1) + f(f(z)) % t(t(g)(0) + t)(1);
g(x+(3,4)-w) | h 5) & m
    (f)^m(m);
p() i[q()] = { q(1), r(2,3), r(4,), r(,5), r(,) };
char c[2][6] = { str(hello), str() };
"#;
    let ex3_out = pp.preprocess_str(iso_c11_ex3, Path::new("c11_ex3.c")).unwrap();
    let squashed: String = ex3_out.text.chars().filter(|c| !c.is_whitespace()).collect();

    // Expected from ISO C11 §6.10.3.5p5:
    // f(2 * (y+1)) + f(2 * (f(2 * (z[0])))) % f(2 * (0)) + t(1);
    // f(2 * (2+(3,4)-0,1)) | f(2 * (~ 5)) & f(2 * (0,1))^m(0,1);
    // int i[] = { 1, 23, 4, 5, };
    // char c[2][6] = { "hello", "" };
    assert!(
        squashed.contains("f(2*(y+1))+f(2*(f(2*(z[0]))))%f(2*(0))+t(1);"),
        "C11 Ex3 line 1 mismatch: {}",
        ex3_out.text
    );
    assert!(
        squashed.contains("f(2*(2+(3,4)-0,1))|f(2*(~5))&f(2*(0,1))^m(0,1);"),
        "C11 Ex3 line 2 mismatch: {}",
        ex3_out.text
    );
    assert!(
        squashed.contains("inti[]={1,23,4,5,};"),
        "C11 Ex3 placemarker paste mismatch: {}",
        ex3_out.text
    );
    assert!(
        squashed.contains("charc[2][6]={\"hello\",\"\"};"),
        "C11 Ex3 stringify mismatch: {}",
        ex3_out.text
    );
}

#[test]
fn test_variadics_va_opt_gnu_comma_elision_stringify_comments_splicing_and_raw_strings() {
    let cfg = PreprocConfig::new(PreprocTarget::AArch64Linux, LangMode::Cxx20).with_nostdinc(true);
    let pp = Preprocessor::with_new_cache(cfg);

    let src = concat!(
        "// Object-like with leading space before `(` vs function-like with adjacent `(`:\n",
        "#define OBJ_PAREN (100 + 23)\n",
        "#define FN_ADD(a, b) ((a) + (b))\n",
        "int p0 = OBJ_PAREN;\n",
        "int p1 = FN_ADD\n   ( 40 ,\n     2 );\n",
        "\n",
        "// GNU comma elision `, ## __VA_ARGS__` and GNU named variadics `args...`:\n",
        "#define LOG_STD(fmt, ...) printf(fmt, ## __VA_ARGS__)\n",
        "#define LOG_GNU(fmt, args...) fprintf(stderr, fmt, ## args)\n",
        "LOG_STD(\"hello\");\n",
        "LOG_STD(\"val=%d\", 7);\n",
        "LOG_GNU(\"only_fmt\");\n",
        "LOG_GNU(\"x=%d,y=%d\", 1, 2);\n",
        "\n",
        "// C++20 `__VA_OPT__` (including argument that expands to empty!):\n",
        "#define EMPTY_MAC\n",
        "#define CALL_OPT(fn, ...) fn(__VA_OPT__(__VA_ARGS__, ) 99)\n",
        "CALL_OPT(run);\n",
        "CALL_OPT(run, EMPTY_MAC);\n",
        "CALL_OPT(run, 1, 2);\n",
        "\n",
        "// Stringification escaping quotes, backslashes, and collapsing internal whitespace/comments:\n",
        "#define STR(x) #x\n",
        "const char *s1 = STR(  a   /* comment */  +  \"hi\\n\"  '\\''  );\n",
        "\n",
        "// Comment stripping must NEVER glue adjacent tokens (`int/*c*/x` -> `int x`),\n",
        "// and backslash-newline splicing (`\\<LF>` and `\\<CRLF>`) must work across tokens & directives:\n",
        "#\\\n",
        "def\\\r\n",
        "ine SPLICED_VAL 777\n",
        "in\\\n",
        "t/*block*/glued_not = SPLICED_VAL;\n",
        "\n",
        "// Literals & C++ raw strings MUST NOT expand macros or strip inner comments/#endif:\n",
        "#define INSIDE_LIT 999999\n",
        "const char *lit1 = \"INSIDE_LIT /* keep */\";\n",
        "const char *raw1 = R\"delim(INSIDE_LIT /* keep */ #endif \"quoted\" \\n)delim\";\n",
        "\n",
        "// `#line`, `__FILE__`, `__LINE__`, `__COUNTER__`, `_Pragma`, `#warning`:\n",
        "int c0 = __COUNTER__;\n",
        "int c1 = __COUNTER__;\n",
        "_Pragma(\"unroll 4\")\n",
        "#warning custom test warning!\n",
        "#line 500 \"virtual_kernel.cu\"\n",
        "const char *vf = __FILE__;\n",
        "int vl = __LINE__;\n",
    );

    let out = pp.preprocess_str(src, Path::new("features.cu")).unwrap();

    assert!(out.text.contains("int p0 = (100 + 23);"), "{}", out.text);
    assert!(out.text.contains("int p1 = ((40) + (2));"), "{}", out.text);

    assert!(out.text.contains("printf(\"hello\");"), "{}", out.text);
    assert!(out.text.contains("printf(\"val=%d\", 7);"), "{}", out.text);
    assert!(out.text.contains("fprintf(stderr, \"only_fmt\");"), "{}", out.text);
    assert!(out.text.contains("fprintf(stderr, \"x=%d,y=%d\", 1, 2);"), "{}", out.text);

    assert!(out.text.contains("run( 99);"), "{}", out.text);
    assert!(out.text.contains("run(1, 2, 99);"), "{}", out.text);
    // Verify `CALL_OPT(run, EMPTY_MAC)` ALSO elided `__VA_OPT__` -> two `run( 99);` occurrences!
    assert_eq!(out.text.matches("run( 99);").count(), 2, "{}", out.text);

    assert!(
        out.text
            .contains("const char *s1 = \"a + \\\"hi\\\\n\\\" '\\\\''\";"),
        "Stringification mismatch:\n{}",
        out.text
    );
    assert!(
        out.text.contains("int glued_not = 777;"),
        "Comment/splice mismatch:\n{}",
        out.text
    );
    assert!(
        out.text.contains("const char *lit1 = \"INSIDE_LIT /* keep */\";"),
        "{}",
        out.text
    );
    assert!(
        out.text.contains(
            "const char *raw1 = R\"delim(INSIDE_LIT /* keep */ #endif \"quoted\" \\n)delim\";"
        ),
        "{}",
        out.text
    );
    assert!(out.text.contains("int c0 = 0;"), "{}", out.text);
    assert!(out.text.contains("int c1 = 1;"), "{}", out.text);
    assert!(out.text.contains("#pragma unroll 4"), "{}", out.text);
    assert!(
        out.text.contains("const char *vf = \"virtual_kernel.cu\";"),
        "{}",
        out.text
    );
    assert!(out.text.contains("int vl = 501;"), "{}", out.text);

    assert_eq!(out.warnings.len(), 1);
    assert_eq!(out.warnings[0].kind, WarningKind::WarningDirective);
    assert_eq!(out.warnings[0].message, "custom test warning!");

    // Active `#error` must return `Err(PreprocError::ErrorDirective)` with exact file & line,
    // while `#if 0 \n #error ... \n #endif` must succeed!
    let ok_dead_err = pp
        .preprocess_str("#if 0\n#error Don't fail in dead branch\n#endif\nint ok = 1;\n", Path::new("ok.c"))
        .unwrap();
    assert!(ok_dead_err.text.contains("int ok = 1;"));

    let live_err = pp
        .preprocess_str("#line 88 \"boom.h\"\n#error GPU arch unsupported!\n", Path::new("err.c"))
        .unwrap_err();
    assert_eq!(
        live_err,
        PreprocError::ErrorDirective {
            file: "boom.h".to_string(),
            line: 88,
            message: "GPU arch unsupported!".to_string(),
        }
    );
}

// ============================================================================
// 4. Include Search Tiers, `#include_next`, `-MD`/`-MMD`, Real Nix Glibc/GCC
//    `<stdint.h>` & `<limits.h>`, Adversarial Bombs, & 32-Thread `HeaderCache`
// ============================================================================

#[test]
fn test_include_5_tier_search_order_include_next_preinclude_and_md_vs_mmd() {
    let cache = Arc::new(HeaderCache::new());

    // Populate virtual directories for every search tier:
    // 1. Current file's directory (`/proj/src`)
    // 2. `-iquote /proj/iquote`
    // 3. `-I /proj/inc`
    // 4. `-isystem /sys/gcc_wrap`  (uses `#include_next <stdint.h>`)
    // 5. `-isystem /sys/libc`      (uses `#include_next <stdint.h>` -> `-idirafter`)
    // 6. `-idirafter /sys/after`
    cache.insert_virtual_file("/proj/pre/forced.h", b"#define FORCED_PRE 10\n");
    cache.insert_virtual_file("/proj/src/local_win.h", b"int from_parent_dir = 1;\n");
    cache.insert_virtual_file("/proj/iquote/local_win.h", b"int from_iquote_shadowed = 0;\n");
    cache.insert_virtual_file("/proj/iquote/quote_only.h", b"int from_iquote = 2;\n");
    cache.insert_virtual_file("/proj/inc/quote_only.h", b"int quote_only_from_I = 99;\n");

    // 3-hop `#include_next <stdint.h>` wrapper chain across `-isystem` and `-idirafter`:
    cache.insert_virtual_file(
        "/sys/gcc_wrap/stdint.h",
        b"#ifndef GCC_WRAP_STDINT\n#define GCC_WRAP_STDINT\nint tier_gcc_wrap = 1;\n#include_next <stdint.h>\n#endif\n",
    );
    cache.insert_virtual_file(
        "/sys/libc/stdint.h",
        b"#ifndef LIBC_STDINT\n#define LIBC_STDINT\nint tier_libc = 2;\n#include_next <stdint.h>\n#endif\n",
    );
    cache.insert_virtual_file(
        "/sys/after/stdint.h",
        b"#pragma once\ntypedef unsigned long uint64_t_synth;\n",
    );

    let cfg = PreprocConfig::new(PreprocTarget::AArch64Linux, LangMode::C11)
        .with_nostdinc(true)
        .add_iquote("/proj/iquote")
        .add_include_dir("/proj/inc")
        .add_isystem("/sys/gcc_wrap")
        .add_isystem("/sys/libc")
        .add_idirafter("/sys/after")
        .add_pre_include("/proj/pre/forced.h")
        .define("CLI_FLAG")
        .define("OVERRIDDEN=1")
        .undef("OVERRIDDEN")
        .define("OVERRIDDEN=42");

    let pp = Preprocessor::new(cfg, Arc::clone(&cache));
    let main_src = r#"
// `#include "local_win.h"` finds `/proj/src/local_win.h` (parent dir beats `-iquote`!).
#include "local_win.h"
// `#include "quote_only.h"` finds `/proj/iquote/quote_only.h` (`-iquote` beats `-I`!).
#include "quote_only.h"
// `#include <quote_only.h>` skips `-iquote` and finds `/proj/inc/quote_only.h`!
#include <quote_only.h>
// `#include <stdint.h>` traverses all 3 `#include_next` tiers!
#include <stdint.h>

int total = FORCED_PRE + CLI_FLAG + OVERRIDDEN;
"#;

    let out = pp
        .preprocess_str(main_src, Path::new("/proj/src/main.c"))
        .unwrap();

    assert!(out.text.contains("int from_parent_dir = 1;"), "{}", out.text);
    assert!(out.text.contains("int from_iquote = 2;"), "{}", out.text);
    assert!(out.text.contains("int quote_only_from_I = 99;"), "{}", out.text);
    assert!(out.text.contains("int tier_gcc_wrap = 1;"), "{}", out.text);
    assert!(out.text.contains("int tier_libc = 2;"), "{}", out.text);
    assert!(
        out.text.contains("typedef unsigned long uint64_t_synth;"),
        "{}",
        out.text
    );
    assert!(out.text.contains("int total = 10 + 1 + 42;"), "{}", out.text);

    // Check `-MD` (all 7 headers) vs `-MMD` (4 non-system headers only, excluding `-isystem` and `-idirafter`)!
    let md = out.md_dependencies();
    let mmd = out.mmd_dependencies();
    assert_eq!(md.len(), 7, "MD deps: {md:?}");
    assert_eq!(
        mmd,
        vec![
            PathBuf::from("/proj/pre/forced.h"),
            PathBuf::from("/proj/src/local_win.h"),
            PathBuf::from("/proj/iquote/quote_only.h"),
            PathBuf::from("/proj/inc/quote_only.h"),
        ]
    );

    // Verify seamless integration with `gpucc_driver::format_depfile`.
    let dep_opts = DepfileOptions {
        enabled: true,
        preprocess_only: false,
        exclude_system: true,
        phony_targets: true,
        output_file: None,
        targets: Vec::new(),
    };
    let depfile_txt = format_depfile(
        &dep_opts,
        Path::new("/proj/src/main.c"),
        Some(Path::new("main.o")),
        &out.to_driver_dep_includes(),
    );
    assert!(depfile_txt.contains("main.o:"));
    assert!(depfile_txt.contains("/proj/iquote/quote_only.h"));
    assert!(!depfile_txt.contains("/sys/libc/stdint.h"));
}

#[test]
fn test_real_nix_store_gcc_and_glibc_stdint_limits_stddef_headers_if_present() {
    // Discover matching native GCC resource include dir + glibc `-dev/include` in `/nix/store` (or `/usr/include`).
    let Ok(entries) = fs::read_dir("/nix/store") else {
        return;
    };

    let host_arch = if cfg!(target_arch = "aarch64") {
        "aarch64-unknown-linux-gnu"
    } else {
        "x86_64-unknown-linux-gnu"
    };

    let mut gcc_inc: Option<PathBuf> = None;
    let mut glibc_inc: Option<PathBuf> = None;

    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if gcc_inc.is_none() && name_str.contains("-gcc-") && !name_str.contains("musl") {
            let lib_gcc = entry.path().join("lib/gcc").join(host_arch);
            if let Ok(vers) = fs::read_dir(&lib_gcc) {
                for v in vers.flatten() {
                    let cand = v.path().join("include");
                    if cand.join("stdint.h").is_file() && cand.join("limits.h").is_file() {
                        gcc_inc = Some(cand);
                        break;
                    }
                }
            }
        }
        if glibc_inc.is_none()
            && name_str.contains("-glibc-")
            && name_str.ends_with("-dev")
            && !name_str.contains("riscv")
            && !name_str.contains("i686")
            && !name_str.contains("arm-")
        {
            // Ensure native arch glibc (`gnu/stubs-lp64.h` on aarch64 or `gnu/stubs-64.h` on x86_64).
            let cand = entry.path().join("include");
            let arch_stub = if cfg!(target_arch = "aarch64") {
                cand.join("gnu/stubs-lp64.h")
            } else {
                cand.join("gnu/stubs-64.h")
            };
            if cand.join("stdint.h").is_file() && arch_stub.is_file() {
                glibc_inc = Some(cand);
            }
        }
        if gcc_inc.is_some() && glibc_inc.is_some() {
            break;
        }
    }

    let (Some(gcc_dir), Some(glibc_dir)) = (gcc_inc, glibc_inc) else {
        return;
    };

    let cfg = PreprocConfig::new(PreprocTarget::host_linux(), LangMode::C11)
        .with_nostdinc(true)
        .add_isystem(&gcc_dir)
        .add_isystem(&glibc_dir);

    let pp = Preprocessor::with_new_cache(cfg);
    let real_c_src = r#"
#include <stddef.h>
#include <stdint.h>
#include <limits.h>

// Re-include all three to trigger $O(1)$ MIOPT include-guard skips on real `/nix/store` headers!
#include <stddef.h>
#include <stdint.h>
#include <limits.h>

uint64_t max_u64 = UINT64_MAX;
int bits_in_byte = CHAR_BIT;
int max_int = INT_MAX;
size_t sz = sizeof(intptr_t);
"#;

    let out = pp
        .preprocess_str(real_c_src, Path::new("nix_real_headers.c"))
        .expect("Failed to preprocess real /nix/store GCC + glibc <stddef.h>, <stdint.h>, <limits.h>!");

    assert!(out.text.contains("uint64_t max_u64 ="), "{}", out.text);
    assert!(out.text.contains("int bits_in_byte = 8;"), "{}", out.text);
    assert!(out.text.contains("int max_int = 0x7fffffff;"), "{}", out.text);
    assert!(out.mmd_dependencies().is_empty(), "-MMD must omit all -isystem headers!");
    assert!(out.md_dependencies().len() >= 5);
    assert!(
        pp.cache().stats().include_guard_skips >= 2,
        "Expected MIOPT include-guard skips on re-included real system headers: {:?}",
        pp.cache().stats()
    );
}

#[test]
fn test_adversarial_include_cycle_and_billion_laughs_macro_bomb_rejected() {
    // 1. Direct & mutual `#include` cycle capped at `MAX_INCLUDE_DEPTH = 200`.
    let cache = Arc::new(HeaderCache::new());
    cache.insert_virtual_file("/cycle/a.h", b"#include \"b.h\"\n");
    cache.insert_virtual_file("/cycle/b.h", b"#include \"a.h\"\n");

    let pp = Preprocessor::new(
        PreprocConfig::default().with_nostdinc(true),
        Arc::clone(&cache),
    );
    let cycle_err = pp
        .preprocess_str("#include \"a.h\"\n", Path::new("/cycle/root.c"))
        .unwrap_err();
    match cycle_err {
        PreprocError::IncludeDepthExceeded { max, .. } => {
            assert_eq!(max, MAX_INCLUDE_DEPTH);
        }
        other => panic!("expected IncludeDepthExceeded, got {other:?}"),
    }

    // 2. Billion-laughs exponential macro expansion bomb (`2^26 = 67,108,864 > MAX_EXPANSION_TOKENS`).
    let mut bomb = String::from("#define B0 x x\n");
    for level in 1..=26 {
        let prev = level - 1;
        bomb.push_str(&format!("#define B{level} B{prev} B{prev}\n"));
    }
    bomb.push_str("B26\n");

    let bomb_err = pp
        .preprocess_str(&bomb, Path::new("billion_laughs.c"))
        .unwrap_err();
    assert_eq!(
        bomb_err,
        PreprocError::ExpansionLimitExceeded {
            file: "billion_laughs.c".to_string(),
            line: 28,
            max: MAX_EXPANSION_TOKENS,
        }
    );
}

#[test]
fn test_32_thread_concurrent_shared_header_cache_and_o1_guard_skips() {
    let shared_cache = Arc::new(HeaderCache::new());

    // Register shared headers exercising `#pragma once`, `#ifndef GUARD_H`, and `#if !defined(GUARD2_H)`.
    shared_cache.insert_virtual_file(
        "/wave/inc/once_hdr.h",
        b"#pragma once\n#define ONCE_CONST 111\ntypedef int once_int_t;\n",
    );
    shared_cache.insert_virtual_file(
        "/wave/inc/classic_guard.h",
        b"#ifndef CLASSIC_GUARD_H\n#define CLASSIC_GUARD_H\n#define CLASSIC_CONST 222\ntypedef long classic_long_t;\n#endif\n",
    );
    shared_cache.insert_virtual_file(
        "/wave/inc/if_not_def_guard.h",
        b"#if !defined(IF_NOT_DEF_GUARD_H)\n#define IF_NOT_DEF_GUARD_H 1\n#define IFNOT_CONST 333\n#endif\n",
    );

    let barrier = Arc::new(Barrier::new(32));
    let mut handles = Vec::with_capacity(32);

    for tid in 0..32usize {
        let cache_clone = Arc::clone(&shared_cache);
        let barrier_clone = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let cfg = PreprocConfig::new(
                PreprocTarget::Nvptx64 { sm_arch: 90 },
                LangMode::CudaDevice { sm_arch: 90 },
            )
            .with_nostdinc(true)
            .add_include_dir("/wave/inc")
            .define(format!("THREAD_ID={tid}"));

            let pp = Preprocessor::new(cfg, cache_clone);
            let tu_src = r#"
#include "once_hdr.h"
#include "once_hdr.h"
#include "once_hdr.h"
#include "classic_guard.h"
#include "classic_guard.h"
#include "classic_guard.h"
#include "if_not_def_guard.h"
#include "if_not_def_guard.h"

int kernel_val = ONCE_CONST + CLASSIC_CONST + IFNOT_CONST + THREAD_ID + __CUDA_ARCH__;
"#;
            barrier_clone.wait();
            let vpath = PathBuf::from(format!("/wave/src/tu_{tid}.cu"));
            pp.preprocess_str(tu_src, &vpath).unwrap()
        }));
    }

    for (tid, h) in handles.into_iter().enumerate() {
        let out = h.join().expect("worker thread panicked");
        let expected_line = format!("int kernel_val = 111 + 222 + 333 + {tid} + 900;");
        assert!(
            out.text.contains(&expected_line),
            "Thread {tid} output mismatch:\n{}",
            out.text
        );
        // Only 3 unique headers recorded per TU despite 8 `#include` lines.
        assert_eq!(out.includes.len(), 3);
    }

    let stats = shared_cache.stats();
    // 32 TUs * 2 redundant `#pragma once` re-includes = 64 pragma_once_skips!
    assert_eq!(stats.pragma_once_skips, 32 * 2);
    // 32 TUs * (2 redundant `classic_guard.h` + 1 redundant `if_not_def_guard.h`) = 96 include_guard_skips!
    assert_eq!(stats.include_guard_skips, 32 * 3);
    // Across 32 threads, the 3 shared header units + 1 identical TU template body = only 4 unique digests parsed!
    assert_eq!(stats.cached_units, 4);
    assert!(
        stats.unit_cache_hits >= 32 * 4 - 4,
        "Expected massive cross-thread cache hits, got {stats:?}"
    );

    // Also verify content-hash immunity when a virtual header is overwritten in-place at the SAME path!
    shared_cache.insert_virtual_file(
        "/wave/inc/once_hdr.h",
        b"#pragma once\n#define ONCE_CONST 999\n",
    );
    let pp_after = Preprocessor::new(
        PreprocConfig::default()
            .with_nostdinc(true)
            .add_include_dir("/wave/inc"),
        Arc::clone(&shared_cache),
    );
    let updated_out = pp_after
        .preprocess_str("#include \"once_hdr.h\"\nint v = ONCE_CONST;\n", Path::new("/wave/src/check.c"))
        .unwrap();
    assert!(
        updated_out.text.contains("int v = 999;"),
        "Stale cache hit after same-path content mutation: {}",
        updated_out.text
    );
}

// ============================================================================
// 5. Target & Language Mode Predefined Macros Tests (`predefs.rs`)
// ============================================================================

#[test]
fn test_target_and_lang_mode_predefined_macros() {
    let probe = r#"
#ifdef __CUDA_ARCH__
int arch = __CUDA_ARCH__;
#else
int arch = 0;
#endif
#ifdef __CUDACC__
int cudacc = __CUDACC__;
#else
int cudacc = 0;
#endif
#ifdef __cplusplus
long cxx = __cplusplus;
#else
long cxx = 0;
#endif
int ptr_sz = __SIZEOF_POINTER__;
int int_sz = __SIZEOF_INT__;
int long_sz = __SIZEOF_LONG__;
int char_bits = __CHAR_BIT__;
int endian_ok = (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
int lp64 = __LP64__;
"#;

    // 1. AArch64Linux + C11
    let pp_arm_c11 = Preprocessor::with_new_cache(
        PreprocConfig::new(PreprocTarget::AArch64Linux, LangMode::C11).with_nostdinc(true),
    );
    let out = pp_arm_c11
        .preprocess_str(
            &format!("{probe}\n#ifdef __aarch64__\nint is_arm = 1;\n#endif\n"),
            Path::new("arm.c"),
        )
        .unwrap();
    assert!(out.text.contains("int arch = 0;"));
    assert!(out.text.contains("int cudacc = 0;"));
    assert!(out.text.contains("long cxx = 0;"));
    assert!(out.text.contains("int ptr_sz = 8;"));
    assert!(out.text.contains("int int_sz = 4;"));
    assert!(out.text.contains("int long_sz = 8;"));
    assert!(out.text.contains("int char_bits = 8;"));
    assert!(out.text.contains("int endian_ok = (1234 == 1234);"));
    assert!(out.text.contains("int lp64 = 1;"));
    assert!(out.text.contains("int is_arm = 1;"));

    // 2. X86_64Linux + Cxx17 vs CudaHost (CudaHost defines __CUDACC__, NOT __CUDA_ARCH__!)
    let pp_x64_cxx17 = Preprocessor::with_new_cache(
        PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::Cxx17).with_nostdinc(true),
    );
    let out_x64 = pp_x64_cxx17
        .preprocess_str(
            &format!("{probe}\n#ifdef __x86_64__\nint is_x64 = 1;\n#endif\n"),
            Path::new("x64.cpp"),
        )
        .unwrap();
    assert!(out_x64.text.contains("long cxx = 201703L;"));
    assert!(out_x64.text.contains("int is_x64 = 1;"));

    let pp_cuda_host = Preprocessor::with_new_cache(
        PreprocConfig::new(
            PreprocTarget::X86_64Linux,
            LangMode::CudaHost { sm_arch: 90 },
        )
        .with_nostdinc(true),
    );
    let out_host = pp_cuda_host
        .preprocess_str(probe, Path::new("host.cu"))
        .unwrap();
    assert!(out_host.text.contains("int cudacc = 1;"));
    assert!(out_host.text.contains("int arch = 0;"));
    assert!(out_host.text.contains("long cxx = 202002L;"));

    // 3. Nvptx64 + CudaDevice (defines BOTH __CUDACC__=1 and __CUDA_ARCH__=900)
    let pp_cuda_dev = Preprocessor::with_new_cache(
        PreprocConfig::new(
            PreprocTarget::Nvptx64 { sm_arch: 90 },
            LangMode::CudaDevice { sm_arch: 90 },
        )
        .with_nostdinc(true),
    );
    let out_dev = pp_cuda_dev
        .preprocess_str(probe, Path::new("dev.cu"))
        .unwrap();
    assert!(out_dev.text.contains("int cudacc = 1;"));
    assert!(out_dev.text.contains("int arch = 900;"));
    assert!(out_dev.text.contains("long cxx = 202002L;"));
}

#[test]
fn test_miopt_never_falsely_skips_non_guard_headers() {
    let cache = Arc::new(HeaderCache::new());

    // 1. Outer `#ifndef` HAS an `#else` branch -> NOT an include guard!
    cache.insert_virtual_file(
        "/miopt/has_else.h",
        b"#ifndef HAS_ELSE_H\n#define HAS_ELSE_H\nint first_pass = 1;\n#else\nint second_pass = 2;\n#endif\n",
    );
    // 2. X-macro header `#undef`s its macro before `#endif` -> NOT an include guard!
    cache.insert_virtual_file(
        "/miopt/xmacro.h",
        b"#ifndef XMAC_H\n#define XMAC_H\nX_ENTRY,\n#undef XMAC_H\n#endif\n",
    );
    // 3. Header has trailing tokens after `#endif` -> NOT an include guard!
    cache.insert_virtual_file(
        "/miopt/trailing.h",
        b"#ifndef TRAIL_H\n#define TRAIL_H\nint guarded_once = 10;\n#endif\nint unguarded_tail;\n",
    );

    let pp = Preprocessor::new(
        PreprocConfig::default()
            .with_nostdinc(true)
            .add_include_dir("/miopt"),
        Arc::clone(&cache),
    );

    let src = r#"
#include "has_else.h"
#include "has_else.h"

int xs[] = {
#define X_ENTRY 10
#include "xmacro.h"
#undef X_ENTRY
#define X_ENTRY 20
#include "xmacro.h"
};

#include "trailing.h"
#include "trailing.h"
"#;

    let out = pp.preprocess_str(src, Path::new("/miopt/main.c")).unwrap();
    assert!(out.text.contains("int first_pass = 1;"), "{}", out.text);
    assert!(out.text.contains("int second_pass = 2;"), "{}", out.text);
    assert!(out.text.contains("10,"), "{}", out.text);
    assert!(out.text.contains("20,"), "{}", out.text);
    assert_eq!(out.text.matches("int guarded_once = 10;").count(), 1);
    assert_eq!(out.text.matches("int unguarded_tail;").count(), 2);
    assert_eq!(cache.stats().include_guard_skips, 0);
}

#[test]
fn test_computed_include_linux_macro_immunity_and_ifdef_inside_macro_args() {
    let cache = Arc::new(HeaderCache::new());
    cache.insert_virtual_file("/sys/linux/types.h", b"typedef unsigned int kernel_u32_t;\n");
    cache.insert_virtual_file("/usr_inc/computed_target.h", b"int from_computed_include = 55;\n");

    let cfg = PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C11)
        .with_nostdinc(true)
        .add_include_dir("/usr_inc")
        .add_isystem("/sys")
        .define("linux=1")
        .define("COMP_HDR=<computed_target.h>")
        .define("USE_FAST_PATH=1");

    let pp = Preprocessor::new(cfg, cache);
    let src = r#"
// Even with `-Dlinux=1`, direct `#include <linux/types.h>` and `__has_include(<linux/types.h>)`
// must NEVER expand `linux` to `1` inside `<...>`!
#if __has_include(<linux/types.h>)
#include <linux/types.h>
#endif

// Computed `#include MACRO` per C11 §6.10.2p4:
#include COMP_HDR

// `#ifdef` nested inside multi-line function-like macro arguments:
#define ADD3(a, b, c) ((a) + (b) + (c))
int sum = ADD3(
    100,
#ifdef USE_FAST_PATH
    20,
#else
    900,
#endif
    3
);
"#;

    let out = pp.preprocess_str(src, Path::new("computed.c")).unwrap();
    assert!(
        out.text.contains("typedef unsigned int kernel_u32_t;"),
        "{}",
        out.text
    );
    assert!(
        out.text.contains("int from_computed_include = 55;"),
        "{}",
        out.text
    );
    assert!(
        out.text.contains("int sum = ((100) + (20) + (3));"),
        "{}",
        out.text
    );
}

#[test]
fn test_real_disk_preprocess_file_same_size_overwrite_and_driver_cli_bridge() {
    let tmp_dir = std::env::temp_dir().join(format!(
        "gpucc_preproc_disk_test_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    let inc_dir = tmp_dir.join("inc");
    let src_dir = tmp_dir.join("src");
    fs::create_dir_all(&inc_dir).unwrap();
    fs::create_dir_all(&src_dir).unwrap();

    let hdr_path = inc_dir.join("cfg.h");
    let tu_path = src_dir.join("app.c");
    // Write initial header (`"100"` -> 3 bytes).
    fs::write(&hdr_path, b"#pragma once\n#define DISK_VAL 100\n").unwrap();
    fs::write(&tu_path, b"#include <cfg.h>\nint ans = DISK_VAL + FROM_CLI;\n").unwrap();

    let args = vec![
        "-I".to_string(),
        inc_dir.to_string_lossy().into_owned(),
        "-DFROM_CLI=7".to_string(),
        "-c".to_string(),
        tu_path.to_string_lossy().into_owned(),
    ];
    let parsed_cmd = parse_cli(&args).unwrap();
    let cfg = PreprocConfig::from_driver_command(
        &parsed_cmd,
        PreprocTarget::X86_64Linux,
        LangMode::C11,
    )
    .with_nostdinc(true);

    let shared_cache = Arc::new(HeaderCache::new());
    let pp = Preprocessor::new(cfg, Arc::clone(&shared_cache));

    let out1 = pp.preprocess_file(&tu_path).unwrap();
    assert!(out1.text.contains("int ans = 100 + 7;"), "{}", out1.text);

    // Overwrite `cfg.h` in-place within the same millisecond with IDENTICAL byte size (`"200"` -> 3 bytes)!
    fs::write(&hdr_path, b"#pragma once\n#define DISK_VAL 200\n").unwrap();
    let out2 = pp.preprocess_file(&tu_path).unwrap();
    assert!(
        out2.text.contains("int ans = 200 + 7;"),
        "Content-hashed HeaderCache returned stale mtime result: {}",
        out2.text
    );

    let _ = fs::remove_dir_all(&tmp_dir);
}
