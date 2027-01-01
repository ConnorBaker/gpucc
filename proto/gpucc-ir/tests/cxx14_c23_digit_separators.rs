//! C++14 [lex.ppnumber] / C23 §6.4.8: preserve pp-number boundaries through
//! the parallel scan, then validate separators against each literal's radix.

use std::borrow::Cow;

use gpucc_ir::algebra::{Monoid, ParallelCpuBackend, SequentialBackend};
use gpucc_ir::dyck::analyze_delimiters;
use gpucc_ir::expr_ansv::{
    ExprNodeKind, f128_bits_from_literal, parse_expr_ansv, parse_hex_float, parse_int_literal,
    strip_float_digit_separators, x87_const_from_literal,
};
use gpucc_ir::lexer::{DfaEndo, LexState, N_STATES, TokKind, lex_source, scan_lexical_states};
use gpucc_ir::{TargetArch, compile_pipeline, compile_to_target};

const MIXED: &str = r#"#warning 1'000 don't }
#define COUNT(x) ((x) + 1'000) \
    /* don't } */ + 0xA'B
{1'000,0x0000'FFFF,0b1010'0101,0'755,1'000'000.0,.1'25f,0x1.8'0p+1'0}
/* 1'000 don't */u8'a' u8'\'' L'x' u'x' U'x' 'x' // 1'000 don't }
R"(1'000 })" u8R"(1'000 " })" "1'000" ident8'{' 1'0+'1'
{1'000/* don't } */+10'000// 1'000'
+100'000}
"#;

#[test]
fn dfa_laws_across_random_and_adversarial_streams() {
    let par = ParallelCpuBackend::with_threads(4);
    let mut seed = 0xfedc_ba98_7654_3210u64;
    let random: Vec<u8> = (0..32_771)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u8
        })
        .collect();
    // Cross real default-grain chunk boundaries, including inside literals.
    let mixed = MIXED.repeat(101);
    let mut generators = Vec::new();
    for src in [mixed.as_bytes(), &random] {
        let seq = scan_lexical_states(src, &SequentialBackend);
        assert_eq!(seq, scan_lexical_states(src, &par));
        let mut state = LexState::NormalCode;
        for (i, &entering) in seq.iter().enumerate() {
            assert_eq!(entering, state);
            let f = DfaEndo::from_window(src, i);
            state = f.apply(state);
            if !generators.contains(&f) {
                generators.push(f);
            }
        }
    }
    // Every triple of distinct byte actions present, not just a prefix sample.
    let id = DfaEndo::identity();
    assert_eq!(N_STATES, 16);
    let states = (0..N_STATES as u8).map(LexState::from_u8);
    for (q, state) in states.clone().enumerate() {
        assert_eq!(state as usize, q);
        assert_eq!(id.apply(state), state);
    }
    for a in &generators {
        assert_eq!(id.combine(a), *a);
        assert_eq!(a.combine(&id), *a);
        for b in &generators {
            let ab = a.combine(b);
            for q in states.clone() {
                assert_eq!(ab.apply(q), b.apply(a.apply(q)));
            }
            for c in &generators {
                assert_eq!(ab.combine(c), a.combine(&b.combine(c)));
            }
        }
    }
    let seq = lex_source(&mixed, &SequentialBackend);
    let parallel = lex_source(&mixed, &par);
    assert_eq!(seq.kinds, parallel.kinds);
    assert_eq!(seq.offsets, parallel.offsets);
    assert_eq!(seq.lengths, parallel.lengths);
    assert_eq!(seq.flags, parallel.flags);
    analyze_delimiters(&parallel, &par).unwrap();
}

#[test]
fn dfa_distinguishes_identifiers_from_pp_numbers() {
    for s in [
        "'x'",
        "u'x'",
        "U'x'",
        "L'x'",
        "u8'x'",
        r"u8'\''",
        "id8'x'",
        "$8'x'",
        "value+'2'",
        "1+'2'",
    ] {
        let states = scan_lexical_states(s.as_bytes(), &SequentialBackend);
        let quote = s.find('\'').unwrap();
        assert_eq!(states[quote + 1], LexState::CharLit, "{s}");
    }
    for s in [
        "1'0",
        "0Xf'E",
        ".2'3",
        "1a'Z",
        "1'_",
        "1e+'5",
        "0x1.8'0p+1'0",
    ] {
        let states = scan_lexical_states(s.as_bytes(), &SequentialBackend);
        for (quote, _) in s.match_indices('\'') {
            assert_eq!(states[quote], LexState::InPpNumber, "{s}");
            assert_eq!(states[quote + 1], LexState::InPpNumber, "{s}");
        }
    }
}

#[test]
fn pp_number_signs_and_character_literal_boundaries_agree_in_both_passes() {
    use TokKind::{CharLit, Ellipsis, FloatLit, Ident, IntLit, Minus, Plus};
    // A sign after e/E/p/P belongs to the pp-number before radix validation.
    for (s, kind) in [
        ("1.5e+1'0", FloatLit),
        ("0x1.f'fp-1'0f", FloatLit),
        ("1e+'5", FloatLit),
        ("0x1'ee+1", IntLit),
        ("1p-1", IntLit),
        ("1'000_u8_value", IntLit),
        ("1'000u8_var", IntLit),
    ] {
        let states = scan_lexical_states(s.as_bytes(), &SequentialBackend);
        assert!(
            states[1..].iter().all(|&q| q == LexState::InPpNumber),
            "{s}: {states:?}"
        );
        let tokens = lex_source(s, &SequentialBackend);
        assert_eq!(tokens.kinds, [kind], "{s}");
        assert_eq!(tokens.text(s, 0), s);
    }

    // But the `'e` in `0x1'e` is a single `'` nondigit production: a following
    // sign is an operator, not part of the number. Keep the next quote intact.
    for (lead, kind, op, op_kind, ch) in [
        ("0x1'e", IntLit, "+", Plus, "'5'"),
        ("0x1'E", IntLit, "-", Minus, "u8'0'"),
        ("1'000", IntLit, "...", Ellipsis, "'5'"),
        ("1'000", IntLit, "...", Ellipsis, "u8'0'"),
        ("u8", Ident, "+", Plus, "'0'"),
        ("u8_var", Ident, "-", Minus, "U'0'"),
        ("u8_value", Ident, "+", Plus, "'0'"),
    ] {
        let s = format!("{lead}{op}{ch}");
        let states = scan_lexical_states(s.as_bytes(), &SequentialBackend);
        let inner = s.len() - ch.len() + ch.find('\'').unwrap() + 1;
        assert_eq!(states[inner], LexState::CharLit, "{s}");
        let t = lex_source(&s, &SequentialBackend);
        assert_eq!(t.kinds, [kind, op_kind, CharLit], "{s}");
        assert_eq!(
            [t.text(&s, 0), t.text(&s, 1), t.text(&s, 2)],
            [lead, op, ch]
        );
    }
}

#[test]
fn encoded_character_constants_are_not_numbers() {
    for (s, value) in [
        ("u8'x'", b'x'),
        (r"u8'\''", b'\''),
        (r"u8'\\'", b'\\'),
        ("u8'0'", b'0'),
        ("u'0'", b'0'),
        ("U'0'", b'0'),
        ("L'0'", b'0'),
        ("'0'", b'0'),
    ] {
        let ExprNodeKind::IntLit(v) = literal(s, TokKind::CharLit) else {
            panic!("expected character constant value for {s}");
        };
        assert_eq!(v.bits, u64::from(value), "{s}");
    }
}

#[test]
fn pp_numbers_do_not_swallow_delimiters_or_change_character_literals() {
    use TokKind::{CharLit, FloatLit, IntLit, StringLit};
    let t = lex_source(MIXED, &SequentialBackend);
    analyze_delimiters(&t, &SequentialBackend).unwrap();
    let literals: Vec<_> = (0..t.len())
        .filter(|&i| matches!(t.kinds[i], IntLit | FloatLit | CharLit | StringLit))
        .map(|i| (t.kinds[i], t.text(MIXED, i)))
        .collect();
    assert_eq!(
        literals,
        [
            (IntLit, "1'000"),
            (IntLit, "0x0000'FFFF"),
            (IntLit, "0b1010'0101"),
            (IntLit, "0'755"),
            (FloatLit, "1'000'000.0"),
            (FloatLit, ".1'25f"),
            (FloatLit, "0x1.8'0p+1'0"),
            (CharLit, "u8'a'"),
            (CharLit, r"u8'\''"),
            (CharLit, "L'x'"),
            (CharLit, "u'x'"),
            (CharLit, "U'x'"),
            (CharLit, "'x'"),
            (StringLit, r#"R"(1'000 })""#),
            (StringLit, r#"u8R"(1'000 " })""#),
            (StringLit, r#""1'000""#),
            (CharLit, "'{'"),
            (IntLit, "1'0"),
            (CharLit, "'1'"),
            (IntLit, "1'000"),
            (IntLit, "10'000"),
            (IntLit, "100'000"),
        ]
    );
}

fn literal(s: &str, expected: TokKind) -> ExprNodeKind {
    let t = lex_source(s, &SequentialBackend);
    assert_eq!(t.kinds, [expected], "{s}");
    assert_eq!(t.text(s, 0), s);
    let dyck = analyze_delimiters(&t, &SequentialBackend).unwrap();
    let tree = parse_expr_ansv(s, &t, &dyck, 0, 1, &[], &[], &SequentialBackend).unwrap();
    tree.kinds.into_iter().next().unwrap()
}

#[test]
fn integers_preserve_radix_suffix_and_lp64_type() {
    for (s, bits) in [
        ("1'000", 1000),
        ("1'000ULL", 1000),
        ("1'000llU", 1000),
        ("0xA'BLLU", 0xab),
        ("0'7'7", 0o77),
        ("0b1'0'1'0", 10),
        ("0xdead'beef", 0xdeadbeef),
        ("0xA'B'C'D", 0xabcd),
        ("0x1'a2'b3", 0x1a2b3),
        ("0xFFFF'FFFF'FFFF'FFFFULL", u64::MAX),
        ("0'755", 0o755),
        ("07'7u", 0o77),
        ("0b1010'0101", 0xa5),
        ("0B1'0'1LL", 5),
        ("0x0000'FFFF", 65535),
        ("0XCA'FE'BA'BE", 0xcafebabe),
        ("2'147'483'648", 2147483648),
        ("0xFFFF'FFFF'FFFF'FFFFull", u64::MAX),
        ("18'446'744'073'709'551'615ULL", u64::MAX),
    ] {
        let direct = parse_int_literal(s).unwrap();
        assert_eq!(direct.bits, bits, "{s}");
        assert_eq!(
            direct,
            parse_int_literal(&s.replace('\'', "")).unwrap(),
            "{s}"
        );
        assert_eq!(literal(s, TokKind::IntLit), ExprNodeKind::IntLit(direct));
    }
    assert!(parse_int_literal("18'446'744'073'709'551'616ULL").is_err());
}

#[test]
fn float_digit_sequences_and_rounding_in_all_formats() {
    use ExprNodeKind::{DoubleLit, FloatLit};
    assert!(matches!(
        strip_float_digit_separators("1.5"),
        Ok(Cow::Borrowed("1.5"))
    ));
    assert_eq!(
        strip_float_digit_separators("1'000.5f16").unwrap(),
        "1000.5f16"
    );
    for (s, expected) in [
        (".1'25f", FloatLit(0.125)),
        ("1'000.000'1", DoubleLit(1000.0001)),
        (".123'456", DoubleLit(0.123456)),
        ("1e1'0", DoubleLit(1e10)),
        ("1.5e+1'0", DoubleLit(1.5e10)),
        ("0x1.f'fp-1'0f", FloatLit(511.0 / 262144.0)),
        ("1'000'000.0", DoubleLit(1_000_000.0)),
        ("0'9.8'75", DoubleLit(9.875)),
        ("1'0E-0'1F", FloatLit(1.0)),
        ("0x1.8'0p+1'0", DoubleLit(1536.0)),
        ("0X.F'FP-0'4F", FloatLit(255.0 / 4096.0)),
        ("0xE'Ep0", DoubleLit(238.0)),
        ("0x1p-1'074", DoubleLit(f64::from_bits(1))),
    ] {
        assert_eq!(
            strip_float_digit_separators(s).unwrap(),
            s.replace('\'', "")
        );
        assert_eq!(literal(s, TokKind::FloatLit), expected, "{s}");
    }
    for s in [
        "1'000.5",
        "0x1.0000'0000'0000'0800'001p+0'0",
        "1'000.000'000'000'000'000'01e-0'3",
    ] {
        let plain = s.replace('\'', "");
        if s.starts_with("0x") {
            assert_eq!(parse_hex_float(s).unwrap(), 1.0 + f64::EPSILON);
        }
        let binary128 = f128_bits_from_literal(&plain).unwrap();
        let x87 = x87_const_from_literal(&plain).unwrap();
        assert_eq!(f128_bits_from_literal(s).unwrap(), binary128);
        assert_eq!(x87_const_from_literal(s).unwrap(), x87);
        let ExprNodeKind::LongDoubleLit(ld) = literal(&format!("{s}L"), TokKind::FloatLit) else {
            panic!("expected long double for {s}L");
        };
        assert_eq!(ld.binary128, binary128);
        assert_eq!(ld.x87, x87);
    }
}

#[test]
fn macro_expansion_preserves_pp_numbers_and_adjacent_characters() {
    use gpucc_preproc::{LangMode, PreprocConfig, PreprocTarget, Preprocessor};
    use std::path::Path;
    let src = r#"
        #define COUNT 1'000
        #define ADD(x, y) ((x) + (y))
        #define MASK 0xDEAD'BEEFu
        #if COUNT != 1000
        #error wrong separated integer value
        #endif
        unsigned f() { return ADD(COUNT, u8'0') & MASK; } // 1'000 don't }
        double g() { return ADD(1.5e+1'0, /* 1'000 don't } */ 0x1.f'fp-1'0f); }
    "#;
    let cfg = PreprocConfig::new(PreprocTarget::host_linux(), LangMode::Cxx17).with_nostdinc(true);
    let pp = Preprocessor::with_new_cache(cfg);
    let file = "expanded.cpp";
    let text = pp.preprocess_str(src, Path::new(file)).unwrap().text;
    let t = lex_source(&text, &SequentialBackend);
    let literals: Vec<_> = (0..t.len())
        .filter(|&i| {
            matches!(
                t.kinds[i],
                TokKind::IntLit | TokKind::FloatLit | TokKind::CharLit
            )
        })
        .map(|i| t.text(&text, i))
        .collect();
    assert_eq!(
        literals,
        [
            "1'000",
            "u8'0'",
            "0xDEAD'BEEFu",
            "1.5e+1'0",
            "0x1.f'fp-1'0f"
        ]
    );
    let plain = "unsigned f() { return ((1000) + (u8'0')) & 0xDEADBEEFu; }
                 double g() { return ((1.5e+10) + (0x1.ffp-10f)); }";
    let compile =
        |s: &str| compile_to_target(&[(file, s)], TargetArch::X86_64, &SequentialBackend).unwrap();
    assert_eq!(compile(&text), compile(plain));
}

#[test]
fn c23_and_cuda_cxx17_emit_identical_artifacts_to_plain_digits() {
    let c = r#"
        unsigned mask(unsigned x) { return x & (0x0000'FFFFu + 0b1010'0101 + 0'755); }
        double ns(double ms) { return ms * 1'000'000.0 + .1'25 + 0x1.8'0p+1'0; }
    "#;
    // CUDA 13.5 cuda/__cmath/ilog.h and cuda/__event/timed_event.h;
    // CUTLASS 4.8.1 cutlass/detail/sm100_tmem_helper.hpp.
    let cxx = r#"
        using uint32_t = unsigned int;
        constexpr uint32_t TmemColMask = 0x0000'FFFF;
        static_assert(TmemColMask == 65535, "mask");
        unsigned ilog(unsigned x) {
            unsigned powers[] = {1'000, 10'000, 100'000};
            return powers[x] & TmemColMask;
        }
        double ns(double ms) { return ms * 1'000'000.0; }
    "#;
    let cuda = r#"
        using uint32_t = unsigned int;
        constexpr uint32_t TmemColMask = 0x0000'FFFF;
        extern "C" __global__ void convert(uint32_t *out, double *ns, double ms) {
            out[0] = (1'000 + 10'000 + 100'000) & TmemColMask;
            ns[0] = ms * 1'000'000.0;
        }
    "#;
    for (file, src, target) in [
        ("literals.c", c, TargetArch::AArch64),
        ("ilog.cpp", cxx, TargetArch::X86_64),
        ("timed_event.cu", cuda, TargetArch::Ptx),
    ] {
        let plain = src.replace('\'', "");
        let expected = compile_to_target(&[(file, &plain)], target, &SequentialBackend).unwrap();
        let actual =
            compile_to_target(&[(file, src)], target, &ParallelCpuBackend::with_threads(4))
                .unwrap_or_else(|e| panic!("{file}: {e}"));
        if target == TargetArch::Ptx {
            assert!(
                std::str::from_utf8(&actual)
                    .unwrap()
                    .contains(".entry convert")
            );
        } else {
            assert!(actual.starts_with(b"\x7fELF"));
        }
        assert_eq!(actual, expected, "{file}");
    }
}

#[test]
fn leading_apostrophes_are_not_numeric_separators_or_valid_characters() {
    // A leading quote is not part of a pp-number. Neither the expression
    // parser nor the full compiler may accept an unterminated character token.
    for bad in [". '5", "'1.5", "u8'0", r"u8'\'"] {
        let t = lex_source(bad, &SequentialBackend);
        let dyck = analyze_delimiters(&t, &SequentialBackend).unwrap();
        assert!(
            parse_expr_ansv(bad, &t, &dyck, 0, t.len(), &[], &[], &SequentialBackend).is_err(),
            "{bad}"
        );
        for file in ["bad.c", "bad.cpp"] {
            let src = format!("double f() {{ return {bad}; }}");
            assert!(
                compile_pipeline(&[(file, &src)], &SequentialBackend).is_err(),
                "{file}: {bad}"
            );
        }
    }
}

#[test]
fn separators_do_not_mask_invalid_suffixes_or_adjacent_operands() {
    for bad in [
        "1'000UU", "1'000Ll", "1'000LUL", "0xA'BUU", "0'8f", "1'000f",
    ] {
        assert!(parse_int_literal(bad).is_err(), "{bad}");
        for file in ["bad.c", "bad.cpp"] {
            let src = format!("double f() {{ return {bad}; }}");
            assert!(
                compile_pipeline(&[(file, &src)], &SequentialBackend).is_err(),
                "{file}: {bad}"
            );
        }
    }
    for bad in ["1'000.FF", "1e1'0LF", "1'.'5", "1' '5", "''"] {
        let src = format!("double f() {{ return {bad}; }}");
        assert!(
            compile_pipeline(&[("bad.c", &src)], &SequentialBackend).is_err(),
            "{bad}"
        );
    }
}

#[test]
fn malformed_separators_are_diagnosed_before_codegen() {
    let bad_ints = [
        "1''000", "1'''000", "0x'FF", "0'xFF", "0b'10", "0'B11", "100'u", "100U'1", "0b10'2",
        "07'8", "0'8", "0b1'2", "12'a", "12'A", "1'_", "123'", "0xAA'ul",
    ];
    let bad_floats = [
        "1.'5",
        "1'.5",
        "1'e5",
        "1e'5",
        "1e+'5",
        "1.0'f",
        ".1''5",
        "1.0'",
        "1.0f'2",
        "0x1.'Fp0",
        "1.5'",
        "1.5'f",
        "0x'1.0p0",
        "0x1.0'p0",
        "0x1.0p'0",
        "0x1'P0",
        "0xA.p-'1",
        "0x1p1'A",
        "0x1p1'F",
        "1.5f1'6",
        "0xA'Bp0f1'28",
    ];
    for bad in bad_ints {
        assert!(parse_int_literal(bad).is_err(), "{bad}");
    }
    for bad in bad_floats {
        assert!(strip_float_digit_separators(bad).is_err(), "{bad}");
        assert!(f128_bits_from_literal(bad).is_err(), "{bad}");
        assert!(x87_const_from_literal(bad).is_err(), "{bad}");
        if bad.starts_with("0x") {
            assert!(parse_hex_float(bad).is_err(), "{bad}");
        }
    }
    for (file, bad) in bad_ints
        .into_iter()
        .chain(bad_floats)
        .map(|bad| ("bad.c", bad))
        .chain([("bad.cpp", "1''000"), ("bad.cpp", "0x'FF")])
    {
        let src = format!("double f() {{ return {bad}; }}");
        let Err(err) = compile_pipeline(&[(file, &src)], &SequentialBackend) else {
            panic!("accepted malformed literal {bad}");
        };
        assert!(
            err.contains("digit separator") && err.contains(bad),
            "{bad}: {err}"
        );
    }
}
