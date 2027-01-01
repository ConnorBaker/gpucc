//! Regression tests for the eight Red-Team findings against `gpucc-preproc`.
//!
//! 1. `_Pragma(...)` must macro-expand its operand and emit `#pragma` on its own line.
//! 2. C11 §6.10.3.4 rescanning must follow GCC / Clang active-expansion semantics
//!    (deferred self-recursion: Boost.PP / Cloak / CUTLASS `DEFER` + `EXPAND`).
//! 3. `__has_cpp_attribute` / `__has_attribute`.
//! 4. `#if` character constants: target `char` signedness, unsigned `u'..'` / `U'..'` / `u8'..'`.
//! 5. `#pragma once` identity is (file, contents), not contents alone.
//! 6. CUDA 13.5 version predefs and host system include discovery.
//! 7. Digraph `%:` / `%:%:` spelling and `__STRICT_ANSI__`.
//! 8. `UnclosedConditional` reports the opening `#if` line; the monoid stays associative.
//!
//! Expected values for bugs 1, 2, 3 and 4 were cross-checked against `gcc -E` (GCC 13).

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gpucc_preproc::{
    CondDirective, CondDirectiveKind, CondError, CondMaskMonoid, DEFAULT_CUDA_VERSION, HeaderCache,
    IfEvalEnv, IntVal, LangMode, PpToken, PredefOptions, PreprocConfig, PreprocError,
    PreprocTarget, Preprocessor, SearchDirKind, build_predefined_macros,
    build_predefined_macros_with, default_builtin_system_dirs, eval_if_tokens,
    has_cpp_attribute_value, has_gnu_attribute_value, lex_tokens_from_str, parse_char_literal,
};

// ============================================================================
// Shared helpers
// ============================================================================

/// Token spellings joined by single spaces (whitespace-insensitive comparison with `gcc -E -P`).
fn spell(tokens: &[PpToken]) -> String {
    tokens
        .iter()
        .map(PpToken::spelling)
        .collect::<Vec<_>>()
        .join(" ")
}

fn bare(target: PreprocTarget, lang: LangMode) -> Preprocessor {
    Preprocessor::with_new_cache(PreprocConfig::new(target, lang).with_nostdinc(true))
}

fn bare_c11() -> Preprocessor {
    bare(PreprocTarget::X86_64Linux, LangMode::C11)
}

/// Preprocess `defs` followed by `expr` and return the spelled tokens of the result.
fn expand_with(pp: &Preprocessor, defs: &str, expr: &str) -> String {
    let out = pp
        .preprocess_str(&format!("{defs}\n{expr}\n"), Path::new("expand.c"))
        .unwrap_or_else(|e| panic!("preprocessing `{expr}` failed: {e}"));
    spell(&out.tokens)
}

/// Simple deterministic SplitMix64 PRNG (zero external crates).
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, upper_exclusive: usize) -> usize {
        (self.next_u64() % upper_exclusive as u64) as usize
    }
}

// ============================================================================
// Bug #1: `_Pragma(...)` operand expansion and own-line `#pragma` emission
// ============================================================================

#[test]
fn bug1_pragma_operand_is_macro_expanded_like_cccl() {
    let pp = bare(PreprocTarget::X86_64Linux, LangMode::Cxx17);
    // Verbatim shape of CUDA 13.5 CCCL `cuda/std/__cccl/{preprocessor,compiler,diagnostic}.h`.
    let src = r##"
#define _CCCL_TO_STRING2(_STR) #_STR
#define _CCCL_TO_STRING(_STR)  _CCCL_TO_STRING2(_STR)
#define _CCCL_PRAGMA(_ARG) _Pragma(_CCCL_TO_STRING(_ARG))
#define _CCCL_DIAG_PUSH _CCCL_PRAGMA(GCC diagnostic push)
#define _CCCL_DIAG_POP  _CCCL_PRAGMA(GCC diagnostic pop)
#define _CCCL_DIAG_SUPPRESS_GCC(_WARNING) _CCCL_PRAGMA(GCC diagnostic ignored _WARNING)
_CCCL_DIAG_PUSH
_CCCL_DIAG_SUPPRESS_GCC("-Wattributes")
int guarded;
_CCCL_DIAG_POP
"##;
    let out = pp.preprocess_str(src, Path::new("cccl_pragma.cpp")).unwrap();
    assert_eq!(
        out.text,
        "#pragma GCC diagnostic push\n\
         #pragma GCC diagnostic ignored \"-Wattributes\"\n\
         int guarded;\n\
         #pragma GCC diagnostic pop\n"
    );
}

#[test]
fn bug1_pragma_inside_function_like_macro_argument_gets_its_own_line() {
    let pp = bare_c11();
    let defs = "#define ID(x) x";

    // Leading pragma in the argument (the Red-Team case).
    let out = pp
        .preprocess_str(
            &format!("{defs}\nint a = ID(_Pragma(\"GCC diagnostic push\") 42);\n"),
            Path::new("arg_pragma.c"),
        )
        .unwrap();
    assert_eq!(out.text, "int a =\n#pragma GCC diagnostic push\n42;\n");

    let hash_idx = out
        .tokens
        .iter()
        .position(|t| t.is_punct("#"))
        .expect("`#` token of the pragma line");
    assert!(out.tokens[hash_idx].starts_line, "`#` must start a line");
    assert!(out.tokens[hash_idx].pragma_line);
    let pragma_len = out.tokens[hash_idx..]
        .iter()
        .take_while(|t| t.pragma_line)
        .count();
    assert_eq!(
        spell(&out.tokens[hash_idx..hash_idx + pragma_len]),
        "# pragma GCC diagnostic push"
    );
    let follower = &out.tokens[hash_idx + pragma_len];
    assert_eq!(follower.spelling(), "42");
    assert!(
        follower.starts_line,
        "the token after the pragma line must start a new line"
    );
    assert!(!follower.pragma_line);

    // Trailing pragma: the follower only arrives after substitution, from outside the call.
    let out = pp
        .preprocess_str(
            &format!("{defs}\nint b = ID(42 _Pragma(\"GCC diagnostic pop\"));\n"),
            Path::new("arg_pragma_tail.c"),
        )
        .unwrap();
    assert_eq!(out.text, "int b = 42\n#pragma GCC diagnostic pop\n;\n");

    // The pragma line survives being passed on through a second macro call.
    let out = pp
        .preprocess_str(
            &format!(
                "{defs}\n#define APPLY(f, x) f(x)\n\
                 int c = APPLY(ID, _Pragma(\"omp simd\") _Pragma(\"omp critical\") 7);\n"
            ),
            Path::new("arg_pragma_nested.c"),
        )
        .unwrap();
    assert_eq!(
        out.text,
        "int c =\n#pragma omp simd\n#pragma omp critical\n7;\n"
    );
}

#[test]
fn bug1_pragma_destringizes_prefixes_escapes_and_adjacent_literals() {
    let pp = bare_c11();
    let src = r##"
#define push SHOULD_NOT_BE_EXPANDED
_Pragma(L"omp parallel")
_Pragma(u8"omp" " for")
_Pragma("message(\"hi\\there\")")
_Pragma("GCC diagnostic push")
int after;
"##;
    let out = pp.preprocess_str(src, Path::new("destr.c")).unwrap();
    assert_eq!(
        out.text,
        "#pragma omp parallel\n\
         #pragma omp for\n\
         #pragma message(\"hi\\there\")\n\
         #pragma GCC diagnostic push\n\
         int after;\n"
    );

    // A non-string operand is still an error, after expansion.
    let err = pp
        .preprocess_str("#define N 42\n_Pragma(N)\n", Path::new("bad_pragma.c"))
        .unwrap_err();
    match err {
        PreprocError::MacroInvocationError {
            macro_name,
            message,
            ..
        } => {
            assert_eq!(macro_name, "_Pragma");
            assert!(message.contains("found `42`"), "{message}");
        }
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn bug1_pragma_once_through_macro_still_marks_the_header() {
    let cache = Arc::new(HeaderCache::new());
    cache.insert_virtual_file(
        "/p1/once_via_macro.h",
        b"#define STR(x) #x\n#define ONCE _Pragma(STR(once))\nONCE\nint once_body;\n",
    );
    let pp = Preprocessor::new(
        PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C11)
            .with_nostdinc(true)
            .add_include_dir("/p1"),
        cache,
    );
    let out = pp
        .preprocess_str(
            "#include <once_via_macro.h>\n#include <once_via_macro.h>\n",
            Path::new("/p1/main.c"),
        )
        .unwrap();
    assert_eq!(out.text.matches("int once_body;").count(), 1, "{}", out.text);
    assert!(!out.text.contains("#pragma"), "{}", out.text);
}

// ============================================================================
// Bug #2: deferred self-recursion / active-expansion rescanning
// ============================================================================

const DEFER_DEFS: &str = "\
#define EMPTY()
#define DEFER(id) id EMPTY()
#define EXPAND(...) __VA_ARGS__
#define LOOP_I() LOOP
#define LOOP(x) x DEFER(LOOP_I)()(x)";

#[test]
fn bug2_deferred_self_recursion_matches_gcc() {
    let pp = bare_c11();
    assert_eq!(expand_with(&pp, DEFER_DEFS, "LOOP(a)"), "a LOOP_I ( ) ( a )");
    assert_eq!(
        expand_with(&pp, DEFER_DEFS, "EXPAND(LOOP(a))"),
        "a a LOOP_I ( ) ( a )"
    );
    assert_eq!(
        expand_with(&pp, DEFER_DEFS, "EXPAND(EXPAND(LOOP(a)))"),
        "a a a LOOP_I ( ) ( a )"
    );

    // Cloak-style EVAL tower: 3^2 = 9 extra scans, and expansion still terminates.
    let eval_defs = format!(
        "{DEFER_DEFS}\n\
         #define EVAL0(...) __VA_ARGS__\n\
         #define EVAL1(...) EVAL0(EVAL0(EVAL0(__VA_ARGS__)))\n\
         #define EVAL2(...) EVAL1(EVAL1(EVAL1(__VA_ARGS__)))"
    );
    let towered = expand_with(&pp, &eval_defs, "EVAL2(LOOP(z))");
    let zs = "z ".repeat(14);
    assert_eq!(towered, format!("{zs}LOOP_I ( ) ( z )"));
}

#[test]
fn bug2_rescan_edge_cases_match_gcc() {
    let pp = bare_c11();

    // C11 §6.10.3.4p4's deliberately unspecified case; GCC and Clang both give `2*9*g`.
    assert_eq!(
        expand_with(&pp, "#define f(a) a*g\n#define g(a) f(a)", "f(2)(9)"),
        "2 * 9 * g"
    );
    // An argument read while its macro is still being rescanned stays painted for good.
    assert_eq!(
        expand_with(&pp, "#define M G(M\n#define G(x) [x]", "M )"),
        "[ M ]"
    );
    assert_eq!(
        expand_with(&pp, "#define OBJ OBJ2 OBJ\n#define OBJ2 OBJ", "OBJ"),
        "OBJ OBJ"
    );
    assert_eq!(
        expand_with(&pp, "#define AA(x) BB(x) AA\n#define BB(x) AA(x)", "AA(1)(2)(3)"),
        "AA ( 1 ) AA ( 2 ) ( 3 )"
    );
    // A macro name produced as an argument may be invoked after its producer finished.
    assert_eq!(
        expand_with(
            &pp,
            "#define NIL(xxx) xxx\n#define G_0(arg) NIL(G_1)(arg)\n#define G_1(arg) NIL(arg)",
            "G_0(42)"
        ),
        "42"
    );
    // Nested self-calls in arguments expand; the rescanned self-reference does not.
    assert_eq!(
        expand_with(&pp, "#define F(x) (x)", "F(F(F(1)))"),
        "( ( ( 1 ) ) )"
    );
}

#[test]
fn bug2_direct_and_mutual_recursion_still_terminate() {
    let pp = bare_c11();
    let defs = "\
#define SELF(x) SELF(x + 1)
#define MUT_A MUT_B
#define MUT_B MUT_A
#define FN_A(v) FN_B(v + 1)
#define FN_B(v) FN_A(v * 2)";
    assert_eq!(expand_with(&pp, defs, "SELF(10)"), "SELF ( 10 + 1 )");
    assert_eq!(
        expand_with(&pp, defs, "SELF(SELF(1))"),
        "SELF ( SELF ( 1 + 1 ) + 1 )"
    );
    assert_eq!(expand_with(&pp, defs, "MUT_A"), "MUT_A");
    assert_eq!(expand_with(&pp, defs, "MUT_B"), "MUT_B");
    assert_eq!(expand_with(&pp, defs, "FN_A(5)"), "FN_A ( 5 + 1 * 2 )");
}

#[test]
fn bug2_iso_c11_6_10_3_5_example_3_still_holds() {
    let pp = bare_c11();
    let defs = "\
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
#define str(x) # x";
    assert_eq!(
        expand_with(&pp, defs, "f(y+1) + f(f(z)) % t(t(g)(0) + t)(1);"),
        "f ( 2 * ( y + 1 ) ) + f ( 2 * ( f ( 2 * ( z [ 0 ] ) ) ) ) % f ( 2 * ( 0 ) ) + t ( 1 ) ;"
    );
    assert_eq!(
        expand_with(&pp, defs, "g(x+(3,4)-w) | h 5) & m\n    (f)^m(m);"),
        "f ( 2 * ( 2 + ( 3 , 4 ) - 0 , 1 ) ) | f ( 2 * ( ~ 5 ) ) & f ( 2 * ( 0 , 1 ) ) ^ m ( 0 , 1 ) ;"
    );
    assert_eq!(
        expand_with(&pp, defs, "p() i[q()] = { q(1), r(2,3), r(4,), r(,5), r(,) };"),
        "int i [ ] = { 1 , 23 , 4 , 5 , } ;"
    );
    assert_eq!(
        expand_with(&pp, defs, "char c[2][6] = { str(hello), str() };"),
        "char c [ 2 ] [ 6 ] = { \"hello\" , \"\" } ;"
    );
}

// ============================================================================
// Bug #3: `__has_cpp_attribute` / `__has_attribute`
// ============================================================================

#[test]
fn bug3_has_cpp_attribute_values() {
    let pp = bare(PreprocTarget::X86_64Linux, LangMode::Cxx20);
    let cases = [
        ("nodiscard", "201907L"),
        ("maybe_unused", "201603L"),
        ("fallthrough", "201603L"),
        ("deprecated", "201309L"),
        ("no_unique_address", "201803L"),
        ("likely", "201803L"),
        ("unlikely", "201803L"),
        ("carries_dependency", "200809L"),
        ("noreturn", "200809L"),
        ("__nodiscard__", "201907L"),
        ("totally_unknown_attr", "0"),
        ("gnu::always_inline", "1"),
        ("__gnu__::__unused__", "1"),
        ("gnu::totally_unknown_attr", "0"),
        ("clang::always_inline", "0"),
    ];
    for (attr, expected) in cases {
        assert_eq!(
            expand_with(&pp, "", &format!("__has_cpp_attribute({attr})")),
            expected,
            "__has_cpp_attribute({attr})"
        );
    }

    // The operand is macro-expanded before it is looked up.
    assert_eq!(
        expand_with(
            &pp,
            "#define MY_ATTR nodiscard\n#define MY_NS gnu\n#define PROBE(a) __has_cpp_attribute(a)",
            "__has_cpp_attribute(MY_ATTR) PROBE(MY_ATTR) __has_cpp_attribute(MY_NS::cold)"
        ),
        "201907L 201907L 1"
    );

    assert_eq!(has_cpp_attribute_value(None, "nodiscard"), 201907);
    assert_eq!(has_cpp_attribute_value(None, "likely"), 201803);
    assert_eq!(has_cpp_attribute_value(Some("gnu"), "noinline"), 1);
    assert_eq!(has_cpp_attribute_value(Some("msvc"), "noinline"), 0);
    assert_eq!(has_cpp_attribute_value(None, "no_such_attribute"), 0);
}

#[test]
fn bug3_has_attribute_values_and_if_usage() {
    let pp = bare(PreprocTarget::X86_64Linux, LangMode::Cxx17);
    for attr in [
        "always_inline",
        "noinline",
        "unused",
        "used",
        "aligned",
        "packed",
        "visibility",
        "weak",
        "noreturn",
        "format",
        "fallthrough",
        "cold",
        "hot",
        "pure",
        "const",
        "warn_unused_result",
        "deprecated",
        "diagnose_if",
        "__always_inline__",
        "__visibility__",
    ] {
        assert_eq!(
            expand_with(&pp, "", &format!("__has_attribute({attr})")),
            "1",
            "__has_attribute({attr})"
        );
        assert_eq!(has_gnu_attribute_value(None, attr), 1, "{attr}");
    }
    assert_eq!(expand_with(&pp, "", "__has_attribute(bogus_attr_xyz)"), "0");
    assert_eq!(has_gnu_attribute_value(None, "bogus_attr_xyz"), 0);

    // Typical feature-detection shapes from libstdc++ / CCCL / Abseil.
    let src = r#"
#if defined(__has_cpp_attribute) && defined(__has_attribute)
int probes_defined;
#endif
#ifdef __has_cpp_attribute
#  if __has_cpp_attribute(nodiscard) >= 201603L
#    define NODISCARD [[nodiscard]]
#  endif
#endif
#define HAS_ATTR(x) __has_attribute(x)
#if HAS_ATTR(always_inline) && !HAS_ATTR(not_a_real_attribute) && !__has_cpp_attribute(not_real)
#  define FORCE_INLINE __attribute__((always_inline))
#endif
#if __has_cpp_attribute(gnu::visibility) && __has_cpp_attribute(maybe_unused) == 201603
int scoped_ok;
#endif
NODISCARD FORCE_INLINE int f();
"#;
    let out = pp.preprocess_str(src, Path::new("attrs.cpp")).unwrap();
    assert!(out.text.contains("int probes_defined;"), "{}", out.text);
    assert!(out.text.contains("int scoped_ok;"), "{}", out.text);
    assert!(
        out.text
            .contains("[[nodiscard]] __attribute__((always_inline)) int f();"),
        "{}",
        out.text
    );

    // Malformed operands are diagnosed rather than silently evaluating to 0.
    let err = pp
        .preprocess_str("#if __has_cpp_attribute(1 + 2)\n#endif\n", Path::new("bad.cpp"))
        .unwrap_err();
    assert!(
        matches!(err, PreprocError::InvalidDirective { line: 1, .. }),
        "{err:?}"
    );
}

// ============================================================================
// Bug #4: `#if` character constants
// ============================================================================

/// Evaluate `#if <cond>` under `(target, lang)`.
fn if_true(target: PreprocTarget, lang: LangMode, cond: &str) -> bool {
    let pp = bare(target, lang);
    let src = format!("#if {cond}\nYES\n#else\nNO\n#endif\n");
    let out = pp
        .preprocess_str(&src, Path::new("charlit.c"))
        .unwrap_or_else(|e| panic!("`#if {cond}` failed: {e}"));
    match out.text.trim() {
        "YES" => true,
        "NO" => false,
        other => panic!("unexpected output {other:?}"),
    }
}

#[test]
fn bug4_plain_char_constant_follows_target_char_signedness() {
    let x86 = PreprocTarget::X86_64Linux;
    let arm = PreprocTarget::AArch64Linux;
    let ptx = PreprocTarget::Nvptx64 { sm_arch: 90 };
    assert!(!x86.char_is_unsigned());
    assert!(arm.char_is_unsigned());
    assert!(!ptx.char_is_unsigned());

    for lang in [LangMode::C11, LangMode::Cxx17, LangMode::Cxx20] {
        // Signed `char` (x86-64, NVPTX): `'\xff'` / `'\377'` sign-extend to -1.
        for target in [x86, ptx] {
            assert!(if_true(target, lang, r"'\xff' < 0"), "{target:?} {lang:?}");
            assert!(if_true(target, lang, r"'\377' == -1"), "{target:?} {lang:?}");
            assert!(if_true(target, lang, r"'\x80' == -128"), "{target:?} {lang:?}");
        }
        // Unsigned `char` (AArch64): 255, never negative.
        assert!(!if_true(arm, lang, r"'\xff' < 0"), "{lang:?}");
        assert!(if_true(arm, lang, r"'\xff' == 255"), "{lang:?}");
        assert!(if_true(arm, lang, r"'\377' == 255"), "{lang:?}");

        // ASCII is unaffected everywhere.
        for target in [x86, arm, ptx] {
            assert!(if_true(target, lang, r"'A' == 65 && '\n' == 10 && '\0' == 0"));
            // Multi-character constants have type `int` (signed) on every target.
            assert!(if_true(target, lang, r"'ab' == 0x6162 && ('ab' - 0x7fff) < 0"));
            assert!(if_true(target, lang, r"'\xff\xff\xff\xff' < 0"));
        }
    }
}

#[test]
fn bug4_char16_char32_and_char8_constants_are_unsigned() {
    let x86 = PreprocTarget::X86_64Linux;
    let arm = PreprocTarget::AArch64Linux;

    for target in [x86, arm] {
        for lang in [
            LangMode::Cxx17,
            LangMode::Cxx20,
            LangMode::CudaHost { sm_arch: 90 },
        ] {
            // `char32_t` / `char16_t` promote to `uintmax_t`: 1 - 2 wraps to a huge positive.
            assert!(
                if_true(target, lang, r"(U'\x00000001' - 2) > 0"),
                "{target:?} {lang:?}"
            );
            assert!(if_true(target, lang, r"(u'\x0001' - 2) > 0"), "{target:?} {lang:?}");
            assert!(if_true(target, lang, r"U'\U0001F600' == 0x1F600"));
            assert!(if_true(target, lang, r"u'\uFFFF' == 0xFFFF && u'\uFFFF' > 0"));
        }
        // Plain `char` arithmetic stays signed where `char` is signed.
        assert_eq!(
            if_true(target, LangMode::Cxx20, r"('a' - 98) > 0"),
            target.char_is_unsigned()
        );
    }

    // `u8'x'` is `char8_t` (unsigned) in C++20, plain `char` before that.
    assert!(if_true(x86, LangMode::Cxx20, r"(u8'a' - 98) > 0"));
    assert!(if_true(x86, LangMode::Cxx20, r"u8'\xff' == 255"));
    assert!(!if_true(x86, LangMode::Cxx17, r"(u8'a' - 98) > 0"));
    assert!(if_true(x86, LangMode::Cxx17, r"u8'\xff' < 0"));
    assert!(if_true(arm, LangMode::Cxx17, r"(u8'a' - 98) > 0"));

    // `L'x'` follows `wchar_t`: `int` on x86-64, `unsigned int` on AArch64.
    assert!(if_true(x86, LangMode::Cxx17, r"L'\xffffffff' < 0"));
    assert!(!if_true(arm, LangMode::Cxx17, r"L'\xffffffff' < 0"));
}

#[test]
fn bug4_parse_char_literal_and_eval_if_tokens_take_char_signedness() {
    let signed_env = IfEvalEnv::new(PreprocTarget::X86_64Linux, LangMode::C11);
    let unsigned_env = IfEvalEnv::new(PreprocTarget::AArch64Linux, LangMode::C11);
    assert!(!signed_env.char_is_unsigned);
    assert!(unsigned_env.char_is_unsigned);
    assert!(!IfEvalEnv::new(PreprocTarget::Nvptx64 { sm_arch: 90 }, LangMode::C11).char_is_unsigned);

    assert_eq!(parse_char_literal(r"'\xff'", signed_env), Ok(IntVal::signed(-1)));
    assert_eq!(parse_char_literal(r"'\377'", signed_env), Ok(IntVal::signed(-1)));
    assert_eq!(parse_char_literal(r"'\xff'", unsigned_env), Ok(IntVal::unsigned(255)));
    assert_eq!(parse_char_literal(r"'\377'", unsigned_env), Ok(IntVal::unsigned(255)));
    assert_eq!(parse_char_literal("'a'", signed_env), Ok(IntVal::signed(97)));
    assert_eq!(parse_char_literal(r"U'\x1'", signed_env), Ok(IntVal::unsigned(1)));
    assert_eq!(parse_char_literal("u'A'", signed_env), Ok(IntVal::unsigned(65)));
    assert!(parse_char_literal("''", signed_env).is_err());
    assert!(parse_char_literal("'a", signed_env).is_err());

    let toks = lex_tokens_from_str(r"'\xff' < 0", "<test>").unwrap();
    assert!(eval_if_tokens(&toks, signed_env).unwrap().is_truthy());
    assert!(!eval_if_tokens(&toks, unsigned_env).unwrap().is_truthy());

    let explicit = IfEvalEnv {
        is_cxx: true,
        bool_keywords: true,
        char_is_unsigned: false,
        wchar_is_unsigned: false,
        char8_is_unsigned: true,
    };
    let toks = lex_tokens_from_str(r"(U'\x00000001' - 2) > 0 && true", "<test>").unwrap();
    assert!(eval_if_tokens(&toks, explicit).unwrap().is_truthy());
}

// ============================================================================
// Bug #5: `#pragma once` identity
// ============================================================================

const TWIN_INIT_H: &[u8] = b"#pragma once\n#include \"local_defs.h\"\n";

#[test]
fn bug5_identical_pragma_once_headers_in_different_dirs_are_both_included() {
    let cache = Arc::new(HeaderCache::new());
    let digest_a = cache.insert_virtual_file("/proj/mod_a/init.h", TWIN_INIT_H);
    let digest_b = cache.insert_virtual_file("/proj/mod_b/init.h", TWIN_INIT_H);
    assert_eq!(digest_a, digest_b, "the two headers are byte-identical");
    cache.insert_virtual_file("/proj/mod_a/local_defs.h", b"int from_mod_a;\n");
    cache.insert_virtual_file("/proj/mod_b/local_defs.h", b"int from_mod_b;\n");

    let pp = Preprocessor::new(
        PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C11).with_nostdinc(true),
        Arc::clone(&cache),
    );
    let src = "\
#include \"mod_a/init.h\"
#include \"mod_b/init.h\"
#include \"mod_a/init.h\"
#include \"mod_b/init.h\"
int tail;
";
    let out = pp.preprocess_str(src, Path::new("/proj/main.c")).unwrap();
    assert_eq!(
        out.text,
        "int from_mod_a;\nint from_mod_b;\nint tail;\n",
        "both twins must be included exactly once each"
    );
    // The two repeats were `#pragma once` skips.
    assert_eq!(cache.stats().pragma_once_skips, 2);
    let dep_paths: Vec<PathBuf> = out.md_dependencies();
    assert!(dep_paths.contains(&PathBuf::from("/proj/mod_a/local_defs.h")));
    assert!(dep_paths.contains(&PathBuf::from("/proj/mod_b/local_defs.h")));
}

#[test]
fn bug5_pragma_once_identity_on_real_files_and_symlinks() {
    let root = std::env::temp_dir().join(format!(
        "gpucc_preproc_redteam_once_{}_{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = fs::remove_dir_all(&root);
    for module in ["mod_a", "mod_b"] {
        fs::create_dir_all(root.join(module)).unwrap();
        fs::write(root.join(module).join("init.h"), TWIN_INIT_H).unwrap();
        fs::write(
            root.join(module).join("local_defs.h"),
            format!("int disk_{module};\n"),
        )
        .unwrap();
    }
    // A second name for mod_a/init.h: the same file must still be included only once.
    let alias_ok = std::os::unix::fs::symlink(root.join("mod_a"), root.join("alias_a")).is_ok();

    // The last include respells mod_a/init.h through `..`: same file, so still skipped.
    let mut src = String::from(
        "#include \"mod_a/init.h\"\n#include \"mod_b/init.h\"\n#include \"mod_a/init.h\"\n\
         #include \"mod_b/../mod_a/./init.h\"\n",
    );
    if alias_ok {
        src.push_str("#include \"alias_a/init.h\"\n");
    }
    src.push_str("int disk_tail;\n");
    fs::write(root.join("main.c"), &src).unwrap();

    let pp = Preprocessor::with_new_cache(
        PreprocConfig::new(PreprocTarget::host_linux(), LangMode::C11).with_nostdinc(true),
    );
    let result = pp.preprocess_file(&root.join("main.c"));
    let _ = fs::remove_dir_all(&root);
    let out = result.unwrap();
    assert_eq!(out.text, "int disk_mod_a;\nint disk_mod_b;\nint disk_tail;\n");
    let expected_skips = if alias_ok { 3 } else { 2 };
    assert_eq!(pp.cache().stats().pragma_once_skips, expected_skips);
}

// ============================================================================
// Bug #6: CUDA version predefs and system include discovery
// ============================================================================

/// Shape of CCCL 13.5 `cuda/std/__cccl/cuda_toolkit.h`'s compiler/toolkit compatibility check.
const TOOLKIT_CHECK: &str = "\
#define CUDART_VERSION 13050
#if !(__CUDACC_VER_MAJOR__ == (CUDART_VERSION / 1000) \\
      && __CUDACC_VER_MINOR__ == ((CUDART_VERSION % 1000) / 10))
#  error \"CUDA compiler and CUDA toolkit headers are incompatible, please check your include paths\"
#endif
int cudacc_ver[3] = { __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__, __CUDACC_VER_BUILD__ };
";

#[test]
fn bug6_cuda_version_defaults_to_13_5_and_is_configurable() {
    assert_eq!(DEFAULT_CUDA_VERSION, (13, 5, 0));
    assert_eq!(PredefOptions::default().cuda_version, (13, 5, 0));

    let host = PreprocTarget::X86_64Linux;
    let device = PreprocTarget::Nvptx64 { sm_arch: 90 };
    for (target, lang) in [
        (host, LangMode::CudaHost { sm_arch: 90 }),
        (device, LangMode::CudaDevice { sm_arch: 90 }),
    ] {
        let cfg = PreprocConfig::new(target, lang).with_nostdinc(true);
        assert_eq!(cfg.cuda_version, (13, 5, 0));
        let out = Preprocessor::with_new_cache(cfg)
            .preprocess_str(TOOLKIT_CHECK, Path::new("toolkit.cu"))
            .unwrap_or_else(|e| panic!("{lang:?}: {e}"));
        assert_eq!(out.text, "int cudacc_ver[3] = { 13, 5, 0 };\n");

        // An older compiler version against 13.5 toolkit headers trips the check.
        let old = PreprocConfig::new(target, lang)
            .with_nostdinc(true)
            .with_cuda_version(12, 8, 0);
        let err = Preprocessor::with_new_cache(old)
            .preprocess_str(TOOLKIT_CHECK, Path::new("toolkit.cu"))
            .unwrap_err();
        assert!(
            matches!(&err, PreprocError::ErrorDirective { message, .. } if message.contains("incompatible")),
            "{err:?}"
        );

        let custom = PreprocConfig::new(target, lang)
            .with_nostdinc(true)
            .with_cuda_version(14, 1, 7);
        let out = Preprocessor::with_new_cache(custom)
            .preprocess_str(
                "int v[3] = { __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__, __CUDACC_VER_BUILD__ };\n",
                Path::new("custom.cu"),
            )
            .unwrap();
        assert_eq!(out.text, "int v[3] = { 14, 1, 7 };\n");
    }

    let lookup = |defs: &[(String, String)], name: &str| -> Option<String> {
        defs.iter()
            .find(|(sig, _)| sig == name)
            .map(|(_, val)| val.clone())
    };
    let defs = build_predefined_macros(host, LangMode::CudaHost { sm_arch: 90 });
    assert_eq!(lookup(&defs, "__CUDACC_VER_MAJOR__").as_deref(), Some("13"));
    assert_eq!(lookup(&defs, "__CUDACC_VER_MINOR__").as_deref(), Some("5"));
    assert_eq!(lookup(&defs, "__CUDACC_VER_BUILD__").as_deref(), Some("0"));
    // Non-CUDA modes never define the CUDA compiler version.
    let cxx = build_predefined_macros(host, LangMode::Cxx20);
    assert_eq!(lookup(&cxx, "__CUDACC_VER_MAJOR__"), None);
}

/// Component-wise numeric GCC version key (`13`, `13.2.0`), independent of the crate's own.
fn version_key(name: &str) -> Option<Vec<u32>> {
    let parts: Option<Vec<u32>> = name.split('.').map(|p| p.parse().ok()).collect();
    parts.filter(|v| !v.is_empty())
}

#[test]
fn bug6_default_system_include_probing_finds_multiarch_and_newest_gcc_dirs() {
    for (target, arch) in [
        (PreprocTarget::AArch64Linux, "aarch64"),
        (PreprocTarget::X86_64Linux, "x86_64"),
    ] {
        let dirs = default_builtin_system_dirs(target, LangMode::C11);
        let pos = |p: &Path| dirs.iter().position(|d| d == p);
        let usr_local = pos(Path::new("/usr/local/include")).expect("/usr/local/include");
        let usr = pos(Path::new("/usr/include")).expect("/usr/include");
        assert!(usr_local < usr);
        assert_eq!(usr, dirs.len() - 1, "/usr/include is searched last: {dirs:?}");

        // Multiarch `/usr/include/<arch>-linux-gnu`, between /usr/local/include and /usr/include.
        let multiarch = PathBuf::from(format!("/usr/include/{arch}-linux-gnu"));
        match pos(&multiarch) {
            Some(idx) => {
                assert!(multiarch.is_dir());
                assert!(usr_local < idx && idx < usr, "{dirs:?}");
            }
            None => assert!(!multiarch.is_dir(), "existing {multiarch:?} missing from {dirs:?}"),
        }

        // Newest `/usr/lib/gcc/<arch>-linux-gnu/<ver>/include`, ahead of /usr/local/include.
        let gcc_root = PathBuf::from(format!("/usr/lib/gcc/{arch}-linux-gnu"));
        let newest = fs::read_dir(&gcc_root)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.path().join("include").is_dir())
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                version_key(&name).map(|key| (key, e.path().join("include")))
            })
            .max();
        let probed_gcc: Vec<&PathBuf> = dirs.iter().filter(|d| d.starts_with(&gcc_root)).collect();
        match newest {
            Some((_, newest_inc)) => {
                assert_eq!(probed_gcc, vec![&newest_inc], "{dirs:?}");
                assert!(pos(&newest_inc).unwrap() < usr_local, "{dirs:?}");
            }
            None => assert!(probed_gcc.is_empty(), "{dirs:?}"),
        }

        // The config uses the probed list, and `-nostdinc` drops all of it.
        let cfg = PreprocConfig::new(target, LangMode::C11);
        assert_eq!(cfg.builtin_system_dirs, dirs);
        let table = cfg.build_search_table();
        let builtin: Vec<&PathBuf> = table
            .iter()
            .filter(|e| e.kind == SearchDirKind::BuiltinSystem)
            .map(|e| &e.dir)
            .collect();
        assert_eq!(builtin, dirs.iter().collect::<Vec<_>>());
        assert!(
            cfg.with_nostdinc(true)
                .build_search_table()
                .iter()
                .all(|e| e.kind != SearchDirKind::BuiltinSystem)
        );
    }
}

#[test]
fn bug6_default_config_preprocesses_host_libc_headers_when_installed() {
    // Debian/Ubuntu-style hosts keep `bits/*.h` under the multiarch directory, so `<stdint.h>`
    // only works once that directory is probed. Skipped on hosts without such a toolchain.
    let arch = PreprocTarget::host_linux().linux_multiarch_cpu();
    let multiarch = PathBuf::from(format!("/usr/include/{arch}-linux-gnu"));
    let has_gcc_headers = default_builtin_system_dirs(PreprocTarget::host_linux(), LangMode::C11)
        .iter()
        .any(|d| d.starts_with("/usr/lib/gcc") && d.join("stddef.h").is_file());
    if !Path::new("/usr/include/stdint.h").is_file()
        || !multiarch.join("bits/libc-header-start.h").is_file()
        || !has_gcc_headers
    {
        eprintln!("skipping: no multiarch glibc + GCC headers under /usr on this host");
        return;
    }

    let pp = Preprocessor::with_new_cache(PreprocConfig::new(
        PreprocTarget::host_linux(),
        LangMode::C11,
    ));
    let out = pp
        .preprocess_str(
            "#include <stddef.h>\n#include <stdint.h>\n#include <limits.h>\n\
             uint64_t max_u64 = UINT64_MAX;\nint max_int = INT_MAX;\nsize_t sz;\n",
            Path::new("host_libc.c"),
        )
        .expect("default system include dirs must resolve the host's <stdint.h>");
    assert!(out.text.contains("int max_int = 0x7fffffff;"), "{}", out.text);
    assert!(
        out.includes.iter().any(|i| i.path.starts_with(&multiarch)),
        "expected a header from {multiarch:?}"
    );
    assert!(out.includes.iter().all(|i| i.is_system));
}

// ============================================================================
// Bug #7: digraph spelling and `__STRICT_ANSI__`
// ============================================================================

#[test]
fn bug7_digraphs_keep_their_spelling_but_act_as_hash_and_paste() {
    let pp = bare_c11();
    let src = r##"
%:define STR(x) #x
#define DSTR(x) %:x
#define CAT(a, b) a %:%: b
#define XSTR(x) STR(x)
%:define DIGRAPH_DEFINED 7
%: if DIGRAPH_DEFINED == 7
int via_digraph_directive = CAT(DIGRAPH_, DEFINED);
%: endif
const char *s1 = STR(%:);
const char *s2 = STR(%:%:);
const char *s3 = STR(a %: b %:%: c # d ## e);
const char *s4 = DSTR(%:%:);
const char *s5 = XSTR(CAT(x, y));
"##;
    let out = pp.preprocess_str(src, Path::new("digraph.c")).unwrap();
    assert_eq!(
        out.text,
        "int via_digraph_directive = 7;\n\
         const char *s1 = \"%:\";\n\
         const char *s2 = \"%:%:\";\n\
         const char *s3 = \"a %: b %:%: c # d ## e\";\n\
         const char *s4 = \"%:%:\";\n\
         const char *s5 = \"xy\";\n"
    );

    // Lexer level: spelling preserved, operator role recognized.
    let toks = lex_tokens_from_str("%: %:%: # ##", "<test>").unwrap();
    assert_eq!(spell(&toks), "%: %:%: # ##");
    assert!(toks[0].is_punct("#") && toks[2].is_punct("#"));
    assert!(toks[1].is_punct("##") && toks[3].is_punct("##"));
    assert!(!toks[0].is_punct("##") && !toks[1].is_punct("#"));

    // Two adjacent `%:` tokens must not be rendered as the single token `%:%:`.
    let out = pp
        .preprocess_str("#define TWO(a, b) a b\nTWO(%:,%:)\n", Path::new("fuse.c"))
        .unwrap();
    assert_eq!(out.text, "%: %:\n");
}

#[test]
fn bug7_strict_ansi_follows_gnu_extensions() {
    let probe = "#ifdef __STRICT_ANSI__\nint strict = __STRICT_ANSI__;\n#else\nint gnu;\n#endif\n";

    for lang in [LangMode::C11, LangMode::Cxx17, LangMode::Cxx20] {
        let default_cfg = PreprocConfig::new(PreprocTarget::X86_64Linux, lang).with_nostdinc(true);
        assert!(default_cfg.gnu_extensions, "GNU dialect is the default");
        let out = Preprocessor::with_new_cache(default_cfg)
            .preprocess_str(probe, Path::new("ansi.c"))
            .unwrap();
        assert_eq!(out.text, "int gnu;\n");
        assert!(!out.macros.contains_key("__STRICT_ANSI__"));

        let strict_cfg = PreprocConfig::new(PreprocTarget::X86_64Linux, lang)
            .with_nostdinc(true)
            .with_gnu_extensions(false);
        let out = Preprocessor::with_new_cache(strict_cfg)
            .preprocess_str(probe, Path::new("ansi.c"))
            .unwrap();
        assert_eq!(out.text, "int strict = 1;\n");
    }

    let strict = build_predefined_macros_with(
        PreprocTarget::AArch64Linux,
        LangMode::C11,
        PredefOptions {
            gnu_extensions: false,
            ..PredefOptions::default()
        },
    );
    assert!(strict.contains(&("__STRICT_ANSI__".to_string(), "1".to_string())));
    let gnu = build_predefined_macros(PreprocTarget::AArch64Linux, LangMode::C11);
    assert!(gnu.iter().all(|(sig, _)| sig != "__STRICT_ANSI__"));
}

// ============================================================================
// Bug #8: `UnclosedConditional` line and monoid associativity
// ============================================================================

const ALL_KINDS: [CondDirectiveKind; 8] = [
    CondDirectiveKind::If,
    CondDirectiveKind::Ifdef,
    CondDirectiveKind::Ifndef,
    CondDirectiveKind::Elif,
    CondDirectiveKind::Elifdef,
    CondDirectiveKind::Elifndef,
    CondDirectiveKind::Else,
    CondDirectiveKind::Endif,
];

fn generator(kind: CondDirectiveKind, line: u32) -> CondMaskMonoid {
    CondMaskMonoid::from_directive(CondDirective { kind, line })
}

fn reduce(dirs: &[(CondDirectiveKind, u32)]) -> CondMaskMonoid {
    dirs.iter().fold(CondMaskMonoid::identity(), |acc, &(k, l)| {
        acc.combine(&generator(k, l))
    })
}

/// Straightforward sequential reference: an explicit stack of `(if_line, else_line)` frames.
fn reference_validate(dirs: &[(CondDirectiveKind, u32)]) -> Result<(), CondError> {
    let mut stack: Vec<(u32, Option<u32>)> = Vec::new();
    for &(kind, line) in dirs {
        if kind.is_opener() {
            stack.push((line, None));
        } else if kind.is_elif_family() {
            match stack.last() {
                None => return Err(CondError::StrayElif { line }),
                Some(&(_, Some(else_line))) => {
                    return Err(CondError::ElifAfterElse {
                        else_line,
                        elif_line: line,
                    });
                }
                Some(_) => {}
            }
        } else if kind == CondDirectiveKind::Else {
            match stack.last_mut() {
                None => return Err(CondError::StrayElse { line }),
                Some(&mut (_, Some(first_else_line))) => {
                    return Err(CondError::ElseAfterElse {
                        first_else_line,
                        second_else_line: line,
                    });
                }
                Some(frame) => frame.1 = Some(line),
            }
        } else if stack.pop().is_none() {
            return Err(CondError::StrayEndif { line });
        }
    }
    match stack.first() {
        Some(&(if_line, _)) => Err(CondError::UnclosedConditional { line: if_line }),
        None => Ok(()),
    }
}

/// Every distinct product obtainable by fully parenthesizing `elems` in some way (all
/// Catalan-many binary bracketings, computed by interval DP). Associativity <=> exactly one.
fn all_parenthesized_products(elems: &[CondMaskMonoid]) -> Vec<CondMaskMonoid> {
    let n = elems.len();
    let mut table: Vec<Vec<Vec<CondMaskMonoid>>> = vec![vec![Vec::new(); n]; n];
    for (i, elem) in elems.iter().enumerate() {
        table[i][i] = vec![elem.clone()];
    }
    for span in 2..=n {
        for lo in 0..=n - span {
            let hi = lo + span - 1;
            let mut products: Vec<CondMaskMonoid> = Vec::new();
            for split in lo..hi {
                for left in &table[lo][split] {
                    for right in &table[split + 1][hi] {
                        let prod = left.combine(right);
                        if !products.contains(&prod) {
                            products.push(prod);
                        }
                    }
                }
            }
            table[lo][hi] = products;
        }
    }
    table[0][n - 1].clone()
}

#[test]
fn bug8_unclosed_conditional_reports_the_opening_if_line() {
    let pp = bare_c11();
    let unclosed_line = |src: &str| -> u32 {
        match pp.preprocess_str(src, Path::new("unclosed.c")).unwrap_err() {
            PreprocError::ConditionalNesting {
                error: CondError::UnclosedConditional { line },
                ..
            } => line,
            other => panic!("expected UnclosedConditional, got {other:?}"),
        }
    };

    // The opening line survives `#elif` and `#else` transitions (was 5: the `#else` line).
    assert_eq!(unclosed_line("\n#if 1\nint a;\n#elif 0\nint b;\n#else\nint c;\n"), 2);
    assert_eq!(unclosed_line("#ifdef X\n#elifdef Y\n#elifndef Z\n#elif 1\n"), 1);
    assert_eq!(unclosed_line("#ifndef X\n#else\n"), 1);
    // A closed inner group does not disturb the outer one's opening line.
    assert_eq!(
        unclosed_line("int x;\n\n#if 1\n#  if 0\n#  else\n#  endif\n#else\nint y;\n"),
        3
    );
    // Two unclosed groups: the outermost opening `#if` is reported.
    assert_eq!(unclosed_line("#if 1\n#else\n#ifdef Q\n#elif 1\n#else\n"), 1);
    // An earlier, properly closed group is irrelevant.
    assert_eq!(unclosed_line("#if 1\n#else\n#endif\n\n#if 0\n#elif 1\n#else\n"), 5);

    // Monoid level: transitions arriving from the right keep the left frame's opening line,
    // however the stream is split.
    use CondDirectiveKind::{Elif, Else, Endif, If};
    let stream = [(If, 10), (Elif, 20), (Elif, 30), (Else, 40)];
    for split in 0..=stream.len() {
        let product = reduce(&stream[..split]).combine(&reduce(&stream[split..]));
        assert_eq!(
            product.finalize(),
            Err(CondError::UnclosedConditional { line: 10 }),
            "split at {split}"
        );
        match &product {
            CondMaskMonoid::Valid { pops, pushes } => {
                assert!(pops.is_empty());
                assert_eq!(pushes.len(), 1);
                assert_eq!(pushes[0].if_line, Some(10), "opening line must not be overwritten");
                assert_eq!(pushes[0].else_line, Some(40));
            }
            other => panic!("unexpected {other:?}"),
        }
    }
    // A slice that only continues a group opened elsewhere inherits the line when combined.
    let continuation = reduce(&[(Elif, 7), (Else, 9)]);
    match &continuation {
        CondMaskMonoid::Valid { pops, pushes } => {
            assert_eq!(pops.len(), 1);
            assert_eq!(pushes[0].if_line, None);
        }
        other => panic!("unexpected {other:?}"),
    }
    assert_eq!(
        generator(If, 3).combine(&continuation).finalize(),
        Err(CondError::UnclosedConditional { line: 3 })
    );
    assert_eq!(
        reduce(&[(If, 3), (Elif, 7), (Else, 9), (Endif, 11)]).finalize(),
        Ok(())
    );
}

#[test]
fn bug8_monoid_associativity_3000_random_triples_and_reference_agreement() {
    let mut rng = SplitMix64(0x8BAD_F00D_2026_1231);
    let identity = CondMaskMonoid::identity();

    for trial in 0..3_000u32 {
        let mut line = trial * 64;
        let mut chunks: Vec<Vec<(CondDirectiveKind, u32)>> = Vec::with_capacity(3);
        for _ in 0..3 {
            let len = rng.below(7); // 0..=6 directives; 0 yields the identity
            let mut chunk = Vec::with_capacity(len);
            for _ in 0..len {
                line += 1 + rng.below(3) as u32;
                chunk.push((ALL_KINDS[rng.below(ALL_KINDS.len())], line));
            }
            chunks.push(chunk);
        }
        let (a, b, c) = (reduce(&chunks[0]), reduce(&chunks[1]), reduce(&chunks[2]));

        assert_eq!(identity.combine(&a), a, "left identity, trial {trial}");
        assert_eq!(a.combine(&identity), a, "right identity, trial {trial}");

        let left_assoc = a.combine(&b).combine(&c);
        let right_assoc = a.combine(&b.combine(&c));
        assert_eq!(
            left_assoc, right_assoc,
            "(a * b) * c != a * (b * c) at trial {trial}:\na={a:?}\nb={b:?}\nc={c:?}"
        );

        // The product means what a plain sequential stack machine says it means, including
        // which line an unclosed conditional is blamed on.
        let whole: Vec<(CondDirectiveKind, u32)> = chunks.concat();
        assert_eq!(
            left_assoc.finalize(),
            reference_validate(&whole),
            "trial {trial}: {whole:?}"
        );
        assert_eq!(reduce(&whole), left_assoc, "trial {trial}");
    }
}

#[test]
fn bug8_monoid_catalan_parenthesization_sweep() {
    use CondDirectiveKind::{Elif, Else, Endif, If};
    let alphabet = [If, Elif, Else, Endif];

    // Exhaustive: every directive string of length 1..=6 over {#if, #elif, #else, #endif}
    // (5,460 strings), every one of its Catalan-many bracketings.
    let mut checked_strings = 0usize;
    let mut distinct_outcomes: BTreeSet<String> = BTreeSet::new();
    for len in 1..=6usize {
        for code in 0..alphabet.len().pow(len as u32) {
            let mut digits = code;
            let mut dirs = Vec::with_capacity(len);
            for pos in 0..len {
                dirs.push((alphabet[digits % alphabet.len()], (pos as u32 + 1) * 10));
                digits /= alphabet.len();
            }
            let elems: Vec<CondMaskMonoid> = dirs.iter().map(|&(k, l)| generator(k, l)).collect();
            let products = all_parenthesized_products(&elems);
            assert_eq!(
                products.len(),
                1,
                "bracketings of {dirs:?} disagree: {products:?}"
            );
            assert_eq!(products[0], reduce(&dirs), "{dirs:?}");
            assert_eq!(products[0].finalize(), reference_validate(&dirs), "{dirs:?}");
            distinct_outcomes.insert(format!("{:?}", products[0].finalize()));
            checked_strings += 1;
        }
    }
    assert_eq!(checked_strings, 4 + 16 + 64 + 256 + 1024 + 4096);
    // Sanity: the sweep really exercised success and every error family.
    for needle in [
        "Ok(())",
        "StrayElif",
        "StrayElse",
        "StrayEndif",
        "ElifAfterElse",
        "ElseAfterElse",
        "UnclosedConditional",
    ] {
        assert!(
            distinct_outcomes.iter().any(|o| o.contains(needle)),
            "sweep never produced {needle}"
        );
    }

    // Random longer strings (up to 10 generators => up to C_9 = 4,862 bracketings each) over
    // all eight directive kinds, with multi-directive elements mixed in.
    let mut rng = SplitMix64(0xCA7A_1A17_0000_0008);
    for trial in 0..300u32 {
        let n = 2 + rng.below(9);
        let mut line = trial * 1000;
        let mut flat: Vec<(CondDirectiveKind, u32)> = Vec::new();
        let mut elems: Vec<CondMaskMonoid> = Vec::with_capacity(n);
        for _ in 0..n {
            let width = rng.below(3); // 0 => identity element
            let mut piece = Vec::with_capacity(width);
            for _ in 0..width {
                line += 1;
                piece.push((ALL_KINDS[rng.below(ALL_KINDS.len())], line));
            }
            elems.push(reduce(&piece));
            flat.extend(piece);
        }
        let products = all_parenthesized_products(&elems);
        assert_eq!(products.len(), 1, "trial {trial}: {flat:?} => {products:?}");
        assert_eq!(products[0].finalize(), reference_validate(&flat), "trial {trial}");
    }
}

// ============================================================================
// Real NVIDIA CUDA 13.5 CCCL headers (bugs #1, #2, #3, #6 end to end)
// ============================================================================

/// CUDA 13.5 runtime headers recorded for this project.
const CUDART_13_5_STORE_PATH: &str =
    "/nix/store/apv40pd7j1dzs1m7yzfs2zhhkm35sd6l-cuda13.5-cuda_cudart-13.5.76";

struct CudaHeaderDirs {
    cudart: PathBuf,
    cccl: PathBuf,
    crt: PathBuf,
}

/// Locate the CUDA 13.5 `cuda_cudart`, `cccl` and `cuda_crt` include directories.
///
/// The CCCL and CRT store paths are read from the cudart package's own
/// `nix-support/propagated-build-inputs` (they are its propagated inputs), so nothing here
/// scans `/nix/store`. Each directory can be overridden with `GPUCC_TEST_CUDA_CUDART_INCLUDE`,
/// `GPUCC_TEST_CUDA_CCCL_INCLUDE`, `GPUCC_TEST_CUDA_CRT_INCLUDE`. Returns `None` (the caller
/// skips) when the headers are not on this host, e.g. inside a pure Nix build sandbox.
fn locate_cuda_13_5_headers() -> Option<CudaHeaderDirs> {
    let env_dir = |var: &str| std::env::var_os(var).map(PathBuf::from);
    let store_root = Path::new(CUDART_13_5_STORE_PATH);

    let cudart = env_dir("GPUCC_TEST_CUDA_CUDART_INCLUDE").unwrap_or_else(|| store_root.join("include"));
    let propagated = fs::read_to_string(store_root.join("nix-support/propagated-build-inputs"))
        .unwrap_or_default();
    let propagated_include = |needle: &str| -> Option<PathBuf> {
        propagated
            .split_whitespace()
            .filter(|p| {
                Path::new(p)
                    .file_name()
                    .is_some_and(|n| n.to_string_lossy().contains(needle))
            })
            .map(|p| Path::new(p).join("include"))
            .find(|inc| inc.is_dir())
    };
    let cccl = env_dir("GPUCC_TEST_CUDA_CCCL_INCLUDE").or_else(|| propagated_include("cccl"))?;
    let crt = env_dir("GPUCC_TEST_CUDA_CRT_INCLUDE").or_else(|| propagated_include("cuda_crt"))?;

    let complete = cudart.join("cuda_runtime.h").is_file()
        && cccl.join("cuda/std/cstdint").is_file()
        && cccl.join("cuda/std/type_traits").is_file()
        && cccl.join("cuda/std/__cccl/cuda_toolkit.h").is_file()
        && crt.join("crt/host_defines.h").is_file();
    complete.then_some(CudaHeaderDirs { cudart, cccl, crt })
}

#[test]
fn real_cuda_13_5_cccl_cstdint_and_type_traits_preprocess() {
    let Some(cuda) = locate_cuda_13_5_headers() else {
        eprintln!("skipping: CUDA 13.5 cudart/cccl/cuda_crt headers are not present on this host");
        return;
    };
    // CCCL sits on top of the host C++ standard library; without one (pure Nix sandbox, or a
    // host with no system toolchain) there is nothing to resolve `<cstddef>` against.
    let host = PreprocTarget::host_linux();
    let has_host_stdlib = default_builtin_system_dirs(host, LangMode::Cxx17)
        .iter()
        .any(|d| d.join("cstddef").is_file());
    if !has_host_stdlib {
        eprintln!("skipping: no host libstdc++ under /usr/include/c++ for CCCL to build on");
        return;
    }

    let with_cuda_dirs = |cfg: PreprocConfig| {
        cfg.add_isystem(&cuda.cccl)
            .add_isystem(&cuda.crt)
            .add_isystem(&cuda.cudart)
    };
    let src = "\
#include <cuda/std/cstdint>
#include <cuda/std/type_traits>
cuda::std::uint64_t probe_u64 = UINT64_MAX;
static_assert(cuda::std::is_same<int, cuda::std::remove_reference_t<int&>>::value, \"probe\");
";

    // --- Host C++17 pass --------------------------------------------------------------
    let pp = Preprocessor::with_new_cache(with_cuda_dirs(PreprocConfig::new(host, LangMode::Cxx17)));
    let out = pp
        .preprocess_str(src, Path::new("cccl_host.cpp"))
        .expect("CUDA 13.5 CCCL <cuda/std/cstdint> + <cuda/std/type_traits> must preprocess (C++17)");
    assert!(
        out.text
            .contains("cuda::std::uint64_t probe_u64 = (18446744073709551615UL);"),
        "UINT64_MAX did not expand through CCCL + host <cstdint>"
    );
    assert!(out.text.contains("static_assert(cuda::std::is_same<int"));
    // `_CCCL_DIAG_PUSH` & friends are `_Pragma(_CCCL_TO_STRING(...))` (bug #1): each must have
    // become a whole `#pragma` line, never a stray `_Pragma` or a pragma glued to code.
    assert!(out.text.contains("\n#pragma GCC diagnostic push\n"), "no _CCCL_DIAG_PUSH pragma line");
    assert!(out.text.contains("\n#pragma GCC diagnostic pop\n"), "no _CCCL_DIAG_POP pragma line");
    assert!(!out.tokens.iter().any(|t| t.as_ident() == Some("_Pragma")));
    for (idx, tok) in out.tokens.iter().enumerate() {
        if tok.pragma_line && (idx == 0 || !out.tokens[idx - 1].pragma_line || tok.starts_line) {
            assert!(tok.is_punct("#") && tok.starts_line, "pragma line must open with `#`");
        }
        if idx > 0 && out.tokens[idx - 1].pragma_line && !tok.pragma_line {
            assert!(tok.starts_line, "token after a pragma line must start a line");
        }
    }
    let from = |dir: &Path| out.includes.iter().filter(|i| i.path.starts_with(dir)).count();
    assert!(from(&cuda.cccl) > 50, "expected many CCCL headers, got {}", from(&cuda.cccl));
    assert!(out.includes.iter().all(|i| i.is_system));
    assert!(
        out.includes
            .iter()
            .any(|i| i.path.ends_with("cuda/std/__cccl/cuda_toolkit.h"))
    );

    // --- CUDA host pass (nvcc pre-includes cuda_runtime.h) --------------------------------
    let cuda_cfg = |version: (u32, u32, u32)| {
        with_cuda_dirs(PreprocConfig::new(host, LangMode::CudaHost { sm_arch: 90 }))
            .add_pre_include("cuda_runtime.h")
            .with_cuda_version(version.0, version.1, version.2)
    };
    let cuda_src = format!(
        "{src}int cudacc = __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__;\nint cudart = CUDART_VERSION;\n"
    );
    let pp = Preprocessor::with_new_cache(cuda_cfg(DEFAULT_CUDA_VERSION));
    let out = pp
        .preprocess_str(&cuda_src, Path::new("cccl_cuda.cu"))
        .expect("CUDA 13.5 CCCL headers must accept the default __CUDACC_VER_* (bug #6)");
    assert!(out.text.contains("int cudacc = 13 * 100 + 5;"));
    assert!(out.text.contains("int cudart = 13050;"));
    assert!(
        out.text
            .contains("cuda::std::uint64_t probe_u64 = (18446744073709551615UL);")
    );
    assert!(from_dir_count(&out.includes, &cuda.cudart) > 10);
    assert!(from_dir_count(&out.includes, &cuda.crt) > 0);

    // The same headers reject a compiler claiming CUDA 12.8 (the old default).
    let err = Preprocessor::with_new_cache(cuda_cfg((12, 8, 0)))
        .preprocess_str(&cuda_src, Path::new("cccl_cuda_old.cu"))
        .unwrap_err();
    match err {
        PreprocError::ErrorDirective { file, message, .. } => {
            assert!(file.ends_with("cuda/std/__cccl/cuda_toolkit.h"), "{file}");
            assert!(
                message.contains("CUDA compiler and CUDA toolkit headers are incompatible"),
                "{message}"
            );
        }
        other => panic!("expected the CCCL toolkit compatibility #error, got {other:?}"),
    }
}

fn from_dir_count(includes: &[gpucc_preproc::IncludedHeader], dir: &Path) -> usize {
    includes.iter().filter(|i| i.path.starts_with(dir)).count()
}
