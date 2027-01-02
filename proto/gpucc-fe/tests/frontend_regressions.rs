//! Target-independent layout, lexical and expression diagnostics.

use gpucc_algebra::{AffineAlign, ParallelCpuBackend, SequentialBackend};
use gpucc_fe::lexer::{LexState, TokKind, lex_endo_from_bytes, lex_source};
use gpucc_fe::{compile_pipeline, compile_pipeline_for_target};
use gpucc_ir::TargetArch;

const TARGETS: [TargetArch; 2] = [TargetArch::AArch64, TargetArch::X86_64];

#[test]
#[should_panic(expected = "overflow")]
fn low1_affine_align_near_u32_max_panics_cleanly_in_all_profiles() {
    let near_max = AffineAlign::field(16, 4);
    let _ = near_max.apply(u32::MAX - 5);
}

#[test]
fn medium1_lexer_preproc_apostrophe_and_backslash_newline_splicing() {
    let backend = ParallelCpuBackend::with_threads_and_grain(7, 1);

    // 1. `#warning Don't ...` must NOT enter CharLit and swallow following C functions!
    let preproc_src = "#warning Don't use old API\nint alive(void) { return 42; }\n";
    let t_par = lex_source(preproc_src, &backend);
    let t_seq = lex_source(preproc_src, &SequentialBackend);
    assert_eq!(t_par.kinds, t_seq.kinds);
    assert_eq!(t_par.len(), 10);
    assert_eq!(t_par.text(preproc_src, 1), "alive");

    // 2. `// comment \` + `\n` and `// comment \` + `\r\n` must splice the next line into LineComment!
    let line = LexState::LineComment as u8;
    let escaped = LexState::LineCommentEsc as u8;
    let backslash = lex_endo_from_bytes(b'\\', Some(b'\r'), Some(b'\n'));
    let cr = lex_endo_from_bytes(b'\r', Some(b'\n'), None);
    let lf = lex_endo_from_bytes(b'\n', None, None);
    assert_eq!(backslash.eval(line), escaped);
    assert_eq!(cr.eval(escaped), escaped);
    assert_eq!(lf.eval(escaped), line);
    assert_eq!(lf.eval(line), LexState::NormalCode as u8);
    let spliced_src = "// comment with backslash \\\nTHIS_MUST_STAY_COMMENTED\n// crlf splice \\\r\nALSO_COMMENTED\nint ok = 1;\n";
    let ts = lex_source(spliced_src, &backend);
    assert_eq!(ts.kinds[0], TokKind::KwInt);
    assert_eq!(ts.text(spliced_src, 1), "ok");
}

#[test]
fn high3_parenthesized_comma_arity_error_vs_valid_comma_expr() {
    let backend = ParallelCpuBackend::with_threads(4);

    // Passing ONE parenthesized comma-expression `(10, 20)` to a 2-parameter function MUST fail arity check!
    let bad_comma = r#"
        int add2(int a, int b) { return a + b; }
        int caller(void) { return add2((10, 20)); }
    "#;
    let err = compile_pipeline(&[("bad_comma.c", bad_comma)], &backend).unwrap_err();
    assert!(
        err.contains("expects 2 args, got 1"),
        "unexpected error on `add2((10, 20))`: {err}"
    );
}

#[test]
fn reject_invalid_storage_and_runtime_initializers() {
    for bad in [
        "int f(void) { __thread int x; return x; }",
        "int f(void) { int _Thread_local x = 4; return x; }",
        "int f(void) { thread_local struct { int n; } x; return x.n; }",
        "int f(void) { extern _Thread_local int x = 1; return x; }",
        "static __thread extern int x;",
        "__thread int f(void);",
        "__thread int x; extern int x;",
        "__thread int x; int f(void) { extern int x; return x; }",
        "__thread int x = 0; thread_local int x = 1;",
        "int f(_Thread_local int x);",
        "void f(__thread int x);",
        "void f(int _Thread_local x) {}",
        "void f(int _Thread_local);",
        "void f(int __thread[static 3]);",
        "void f(int (*cb)(int _Thread_local));",
        "typedef __thread int X;",
        "__thread typedef int T;",
        "typedef int _Thread_local;",
        "struct S { int __thread; };",
        "struct Bad { __thread int x; };",
        "union Bad { _Thread_local int x; };",
        "extern int x; int f(void) { extern __thread int x; return x; }",
        "__thread int x; thread_local int *p = &x;",
        "int f(void); _Thread_local int x = f();",
        "int f(void) { static __thread void *p = &p; return p != 0; }",
        "int f(void) { for (static __thread int x = 0; x < 2; ++x) {} return 0; }",
        "static static _Thread_local int x;",
        "__thread int * __thread p;",
        "int x, __thread y;",
        "__thread int x, __thread y;",
        "int x __thread;",
        "int f(void) { extern __thread int x[]; return sizeof(x); }",
    ] {
        assert!(
            compile_pipeline_for_target(&[("bad.c", bad)], TARGETS[0], &SequentialBackend).is_err(),
            "{bad}"
        );
    }
}

#[test]
fn reject_invalid_transparent_unions() {
    for src in [
        "struct __attribute__((transparent_union)) S { int i; };",
        "typedef struct { int i; } S __attribute__((__transparent_union__));",
        "union __attribute__((transparent_union)) Empty {};",
        "typedef union {} U __attribute__((__transparent_union__));",
        "union __attribute__((transparent_union)) { int a; long b; };",
        "typedef union { int *i; int j; } A __attribute__((transparent_union));",
        "typedef union { int *i; } A __attribute__((transparent_union)); int f(A); int g(int n) { return f(!n); }",
    ] {
        for arch in TARGETS {
            let err = compile_pipeline_for_target(&[("bad.c", src)], arch, &SequentialBackend)
                .err()
                .unwrap_or_else(|| panic!("{arch:?}: accepted {src}"));
            assert!(err.contains("transparent_union"), "{err}");
        }
    }
}

#[test]
fn reject_dynamic_frame_levels() {
    for builtin in ["__builtin_return_address", "__builtin_frame_address"] {
        for level in ["n", "!n", "n ? 0 : 1", "(n, 0)", "1.5", "(void*)0"] {
            let src = format!("void *f(int n) {{ return {builtin}({level}); }}");
            for arch in TARGETS {
                let err = compile_pipeline_for_target(&[("bad.c", &src)], arch, &SequentialBackend)
                    .err()
                    .unwrap_or_else(|| panic!("{arch:?}: accepted {src}"));
                assert!(
                    err.contains(&format!("{builtin} requires a constant integer level")),
                    "{err}"
                );
            }
        }
    }
}

#[test]
fn keep_invalid_programs_invalid() {
    for src in [
        "typedef union { int *i; } A; int f(A); int g(int *p) { return f(p); }",
        "union U { int *i; }; typedef union U T __attribute__((transparent_union)); int f(union U); int g(int *p) { return f(p); }",
        "typedef union { int *i; } A __attribute__((transparent_union)); int f(A); int g(char *p) { return f(p); }",
        "typedef union { int *i; } A __attribute__((transparent_union)); int f(A); int g(void) { return f(1); }",
        "typedef union { int *i; } A __attribute__((transparent_union)); void g(int *p) { A a = p; }",
        "void *f(void) { return __builtin_return_address(); }",
        "struct S { unsigned capacity:3; }; int n = __builtin_offsetof(struct S, capacity);",
        "struct S { unsigned capacity:3; }; int n = sizeof(((struct S*)0)->capacity);",
        "struct S { int i; }; int f(void); struct S s = (struct S){ f() };",
        "struct S { int i; }; struct S *s; int *p = &s->i;",
        "_Static_assert(__builtin_types_compatible_p(int, float), \"no\");",
        "int n = __builtin_types_compatible_p(1, 1);",
        "int *p = (int[]){ 1, 2, unknown() };",
        "void f(void) { static int *p = (int[]){ 1 }; }",
        "struct S { int x; }; void f(void) { static int *p = &(struct S){ 1 }.x; }",
        "struct S { unsigned x:3; }; unsigned *p = &(struct S){ 1 }.x;",
        "int *p = &(int[]){ 1 }[4294967296UL];",
        "int x[1]; int y[2]; _Static_assert(__builtin_types_compatible_p(typeof(x),typeof(y)), \"mismatch\");",
    ] {
        for arch in TARGETS {
            assert!(
                compile_pipeline_for_target(&[("bad.c", src)], arch, &SequentialBackend).is_err(),
                "{arch:?}: accepted {src}"
            );
        }
    }
}

#[test]
fn redteam_frontend_literal_typing_hex_floats_and_plain_char_abi() {
    use gpucc_fe::expr_ansv::{parse_hex_float, parse_int_literal};
    use gpucc_ir::mir::string_literal_bytes;

    // C99 6.4.4.1 (LP64): (text, is_unsigned, is_long)
    for (text, want_unsigned, want_long) in [
        ("2147483647", false, false),
        ("2147483648", false, true),
        ("4294967295", false, true),
        ("0x7FFFFFFF", false, false),
        ("0x80000000", true, false),
        ("0xFFFFFFFF", true, false),
        ("0x100000000", false, true),
        ("0x7FFFFFFFFFFFFFFF", false, true),
        ("0xFFFFFFFFFFFFFFFF", true, true),
        ("037777777777", true, false),
        ("1u", true, false),
        ("4294967296u", true, true),
        ("1l", false, true),
        ("1ul", true, true),
        ("1LLU", true, true),
        ("0x8000000000000000L", true, true),
    ] {
        let lit = parse_int_literal(text).unwrap();
        assert_eq!(
            (lit.is_unsigned, lit.is_long),
            (want_unsigned, want_long),
            "wrong C type for integer constant `{text}`"
        );
    }

    // C99 6.4.4.2 hexadecimal floating constants, including correct rounding at 53 bits and in the
    // subnormal range.
    for (text, want) in [
        ("0x1p-1022", f64::MIN_POSITIVE),
        ("0x1.8p3", 12.0),
        ("0x.8p1", 1.0),
        ("0x1p-1074", f64::from_bits(1)),
        ("0x1.fffffffffffffp1023", f64::MAX),
        ("0x1.00000000000008p0", 1.0), // tie -> even (down)
        ("0x1.00000000000018p0", 1.0 + 2.0 * f64::EPSILON), // tie -> even (up)
        ("0x1.0000000000000800001p0", 1.0 + f64::EPSILON), // sticky bit breaks the tie
        ("0x1p-1075", 0.0),            // tie below the smallest subnormal
        ("0x1.8p-1075", f64::from_bits(1)),
        ("0x1p1024", f64::INFINITY),
        ("0x0p0", 0.0),
    ] {
        let got = parse_hex_float(text).unwrap();
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "hex float `{text}` parsed as {got:e}"
        );
    }

    // String literals keep arbitrary bytes (no UTF-8 re-encoding of `\xff`).
    assert_eq!(
        string_literal_bytes("A\u{ff}\u{0}z"),
        vec![0x41, 0xFF, 0x00, 0x7A]
    );

    // Plain `char` signedness is a target ABI property: unsigned on AArch64, signed on x86-64.
    assert!(TargetArch::AArch64.plain_char_is_unsigned());
    assert!(!TargetArch::X86_64.plain_char_is_unsigned());
    let src = "int ext(char c) { return c; }";
    let seq = SequentialBackend;
    let arm = compile_pipeline_for_target(&[("c.c", src)], TargetArch::AArch64, &seq).unwrap();
    let x86 = compile_pipeline_for_target(&[("c.c", src)], TargetArch::X86_64, &seq).unwrap();
    assert!(arm.hir.types.char_is_unsigned);
    assert!(!x86.hir.types.char_is_unsigned);
    let param_ty = |p: &gpucc_fe::CompiledPipeline| {
        let f = &p.hir.funcs[0];
        f.symbols[f.params[0].0 as usize].ty
    };
    assert_eq!(param_ty(&arm), gpucc_fe::hir::HirTypeTable::U8);
    assert_eq!(param_ty(&x86), gpucc_fe::hir::HirTypeTable::I8);

    // Global initializers: the VALUE of another object is not a constant expression (it used to be
    // silently emitted as that object's ADDRESS).
    let err = compile_pipeline_for_target(
        &[("g.c", "long g1 = 5; long g2 = g1;")],
        TargetArch::AArch64,
        &seq,
    )
    .unwrap_err();
    assert!(
        err.contains("not a constant expression"),
        "unexpected error: {err}"
    );
}

#[test]
fn inline_assembly_decoded_from_original_token_spans() {
    let src = r#"
        int f(void) {
            asm volatile("quoted \"x\"" /* adjacent */ "\n" "\x41" "B");
            asm("octal \101");
            return 0;
        }
    "#;
    let pipeline = compile_pipeline(&[("templates.c", src)], &SequentialBackend).unwrap();
    let templates = &pipeline.hir.funcs[0].inline_asms;
    assert_eq!(templates.len(), 2);
    assert_eq!(templates[0].template, "quoted \"x\"\nAB");
    assert_eq!(templates[1].template, "octal A");
    assert_eq!(
        pipeline.split.host.funcs[0].inline_asms[0].template,
        templates[0].template
    );
}
