//! Differential tests for the direct frontend and the already-preprocessed text fallback.

use std::path::Path;

use gpucc_algebra::SequentialBackend;
use gpucc_fe::gnu_norm::{NormalizedIrSource, normalize_gnu_c_source};
use gpucc_fe::{Language, NormalizeOptions, compile_pipeline_for_target, normalize_token_stream};
use gpucc_ir::TargetArch;
use gpucc_preproc::{LangMode, PpTokenKind, PreprocConfig, PreprocTarget, Preprocessor};

fn preprocess(opts: NormalizeOptions) -> Preprocessor {
    let target = match opts.target {
        TargetArch::AArch64 => PreprocTarget::AArch64Linux,
        TargetArch::X86_64 => PreprocTarget::X86_64Linux,
        TargetArch::Ptx => PreprocTarget::Nvptx64 { sm_arch: 90 },
    };
    let lang = match opts.language {
        Language::C => LangMode::C11,
        Language::Cxx => LangMode::Cxx17,
        Language::Cuda => LangMode::CudaDevice { sm_arch: 90 },
    };
    Preprocessor::with_new_cache(PreprocConfig::new(target, lang).with_nostdlibinc())
}

#[test]
fn unsupported_pragmas_layout_and_asm_have_identical_diagnostics() {
    let opts = NormalizeOptions {
        language: Language::C,
        target: TargetArch::X86_64,
    };
    let pp = preprocess(opts);
    for (source, expected) in [
        (
            "#pragma pack(push, 2)\nstruct P { char x; int y; };\n#pragma pack(pop)",
            "#pragma pack",
        ),
        (
            "#define PACK _Pragma(\"pack(1)\")\nint x; PACK int y;",
            "#pragma pack",
        ),
        ("int x __attribute__((aligned()));", "`aligned`"),
        ("int f(int x) { asm goto(\"\"); return x; }", "asm goto"),
        ("int f(void) __asm__(\"\");", "empty"),
        ("asm(7);", "top-level"),
    ] {
        let stream = pp
            .preprocess_tokens_str(source, Path::new("bad.c"))
            .unwrap();
        let err = normalize_token_stream(&stream, opts).unwrap_err();
        assert!(err.contains(expected), "{err}");
        assert_eq!(
            err,
            normalize_gnu_c_source(&stream.render_text()).unwrap_err()
        );
    }
}

#[test]
fn cuda_text_does_not_turn_operator_templates_into_kernel_launches() {
    let opts = NormalizeOptions {
        language: Language::Cuda,
        target: TargetArch::Ptx,
    };
    let pp = preprocess(opts);
    let stream = pp
        .preprocess_tokens_str(
            "void f() { obj.operator<< <int>(x); obj.operator<< <A<B<int>> >(x); }",
            Path::new("operators.cu"),
        )
        .unwrap();
    let direct = normalize_token_stream(&stream, opts).unwrap();
    assert!(!direct.source.contains("<<<"));
    assert_eq!(
        direct,
        opts.normalize_text(&stream.render_text(), "operators.cui")
            .unwrap()
    );
}

#[test]
fn consumes_token_kinds_not_a_relexed_spelling_and_preserves_provenance() {
    let opts = NormalizeOptions {
        language: Language::C,
        target: TargetArch::AArch64,
    };
    let pp = preprocess(opts);
    let mut stream = pp
        .preprocess_tokens_str(
            "#include <stdint.h>\n#line 73 \"mapped.h\"\nint sentinel;\n",
            Path::new("source.c"),
        )
        .unwrap();
    assert!(
        stream
            .tokens
            .iter()
            .any(|t| t.is_system_header && stream.token_file(t).is_system_header)
    );
    let token = stream
        .tokens
        .iter_mut()
        .find(|t| t.spelling() == "sentinel")
        .unwrap();
    assert_eq!((token.line, token.col), (73, 5));
    assert_eq!(stream.files.logical_name(token.file_id), "mapped.h");
    // Re-lexing this opaque token would turn it into an identifier that the pass strips.
    token.kind = PpTokenKind::Other("__extension__".into());
    let before = stream.tokens.clone();
    let direct = normalize_token_stream(&stream, opts).unwrap();
    assert!(direct.source.contains("int __extension__;"));
    assert!(
        !opts
            .normalize_text(&stream.render_text(), "bad.i")
            .unwrap()
            .source
            .contains("int __extension__;")
    );
    assert_eq!(stream.tokens, before);
}

fn compare_normalization(source: &str, language: Language) -> NormalizedIrSource {
    let opts = NormalizeOptions {
        language,
        target: TargetArch::AArch64,
    };
    let pp = preprocess(opts);
    let path = Path::new("input");
    let stream = pp.preprocess_tokens_str(source, path).unwrap();
    let direct = normalize_token_stream(&stream, opts).unwrap();
    let text = opts.normalize_text(&stream.render_text(), "out.i").unwrap();
    assert_eq!(direct, text, "{language:?}: {source}");
    direct
}

#[test]
fn preprocessing_punctuators_and_opaque_tokens_keep_their_boundaries() {
    let text = "a...b p->*m a<=>b x<<=1; x>>=2; a##b ns::f @";
    let norm = compare_normalization(text, Language::Cxx);
    let kinds = |src: &str| {
        gpucc_preproc::lex_tokens_from_str(src, "in.cc")
            .unwrap()
            .into_iter()
            .map(|t| t.kind)
            .collect::<Vec<_>>()
    };
    let tokens = kinds(&norm.source);
    assert_eq!(tokens, kinds(text));
    for punct in ["...", "->*", "<=>", "<<=", ">>=", "##", "::"] {
        assert!(tokens.contains(&PpTokenKind::Punct(punct.into())));
    }
    assert!(tokens.contains(&PpTokenKind::Other("@".into())));
}

#[test]
fn expansion_boundaries_cannot_create_operators_comments_digraphs_or_numbers() {
    let norm = compare_normalization(
        r#"
#define KEEP(x) x
KEEP(-)- KEEP(+)+ KEEP(/)* KEEP(/)/ KEEP(0x1e)+2 KEEP(0x1p)-3
KEEP(<)::T KEEP(<)% KEEP(:)> KEEP(%)> KEEP(->)* KEEP(<=)> KEEP(L)"s"
+
+
Foo<Bar<T>> nested;
"#,
        Language::Cxx,
    );
    for expected in [
        "- -",
        "+ +",
        "/ *",
        "/ /",
        "0x1e +2",
        "0x1p -3",
        "< ::T",
        "< %",
        ": >",
        "% >",
        "-> *",
        "<= >",
        "L \"s\"",
        "+\n+",
        "Foo<Bar<T>>",
    ] {
        assert!(
            norm.source.contains(expected),
            "missing {expected:?} in {:?}",
            norm.source
        );
    }
}

#[test]
fn raw_and_utf8_literals_in_asm_metadata_are_decoded_without_relexing() {
    let norm = compare_normalization(
        r#"asm(R"body(.data
.long 1)body");
extern "C" int f() __asm__(R"(raw_)" "sym");
extern "C" int g() __asm__("\é");"#,
        Language::Cxx,
    );
    assert_eq!(norm.top_level_asms, [".data\n.long 1"]);
    assert_eq!(norm.asm_symbol_renames["f"], "raw_sym");
    assert_eq!(norm.asm_symbol_renames["g"], "é");
}

#[test]
fn launch_recovery_does_not_join_operators_or_unrelated_angles() {
    let operators = "obj.operator<<<int>(x); obj.operator<< <X<Y<int>> >(x); a<<\n<g,b>>\n>(x);";
    for lang in [Language::Cxx, Language::Cuda] {
        let norm = compare_normalization(operators, lang);
        assert!(!norm.source.contains("<<<"), "{}", norm.source);
        assert!(!norm.source.contains(">>>"), "{}", norm.source);
    }
    let launch = compare_normalization("k<T><<<g, b>>>(x); A<B<C<D>>> nested;", Language::Cuda);
    assert!(launch.source.contains("k<T><<<g, b>>>(x)"));
    assert!(launch.source.contains("A<B<C<D>> >"));
}

#[test]
fn pragma_operator_and_directive_spellings_check_pack_before_dropping_it() {
    for spelling in [
        "#pragma pack(push, 1)",
        "%:pragma pack(1)",
        "_Pragma(\"pack(1)\")",
    ] {
        let err = normalize_gnu_c_source(spelling).unwrap_err();
        assert!(err.contains("#pragma pack"), "{err}");
    }
    assert_eq!(
        normalize_gnu_c_source("_Pragma(\"pack(pop)\") int x;")
            .unwrap()
            .source,
        "int x;\n"
    );
}

#[test]
fn directives_inside_rewritten_operands_are_not_skipped_or_used_as_strings() {
    let norm = compare_normalization(
        "extern int f(void) __asm__(\"fu\"\n#pragma pack(pop)\n \"nc\");",
        Language::C,
    );
    assert_eq!(norm.asm_symbol_renames["f"], "func");
    let asm =
        normalize_gnu_c_source("asm(\".text\\n\"\n# 42 \"generated.h\"\n\".data\");").unwrap();
    assert_eq!(asm.top_level_asms, [".text\n.data"]);
    let opts = NormalizeOptions {
        language: Language::C,
        target: TargetArch::X86_64,
    };
    let stream = preprocess(opts)
        .preprocess_tokens_str(
            "struct __attribute__((\n#pragma pack(1)\npacked)) S { char c; int i; };",
            Path::new("pack.c"),
        )
        .unwrap();
    let error = normalize_token_stream(&stream, opts).unwrap_err();
    assert!(error.contains("#pragma pack"));
    assert_eq!(
        error,
        opts.normalize_text(&stream.render_text(), "pack.i")
            .unwrap_err()
    );
}

#[test]
fn source_map_tracks_rewrites_system_headers_and_line_markers() {
    let opts = NormalizeOptions {
        language: Language::C,
        target: TargetArch::AArch64,
    };
    let pp = Preprocessor::with_new_cache(
        PreprocConfig::default()
            .with_nostdlibinc()
            .add_isystem("/sys"),
    );
    let header = "#line 73 \"mapped.h\"\n__extension__ _Float32    declared;\n\nint f(void) { return missing; }\n";
    pp.cache()
        .insert_virtual_file("/sys/test.h", header.as_bytes());
    let stream = pp
        .preprocess_tokens_str("#include <test.h>\nint root;", Path::new("source.c"))
        .unwrap();
    let (direct, stream_map) = opts.normalize_stream_with_map(&stream).unwrap();
    assert_eq!(direct, normalize_token_stream(&stream, opts).unwrap());
    let text = format!("# 1 \"/sys/test.h\" 1 3\n{header}# 2 \"source.c\" 2\nint root;");
    let (fallback, text_map) = opts.normalize_text_with_map(&text, "source.i").unwrap();
    assert_eq!(direct, fallback);
    for map in [stream_map, text_map] {
        assert_eq!(map.location_at(direct.source.len() + 1), None);
        for (word, name, line, col, system) in [
            ("float", "mapped.h", 73, 15, true),
            ("declared", "mapped.h", 73, 27, true),
            ("missing", "mapped.h", 75, 22, true),
            ("root", "source.c", 2, 5, false),
        ] {
            let loc = map.location_at(direct.source.find(word).unwrap()).unwrap();
            assert_eq!(map.logical_name(loc.file_id), name);
            assert_eq!(
                (loc.line, loc.col, loc.is_system_header),
                (line, col, system),
                "{word}"
            );
        }
        let error = compile_pipeline_for_target(
            &[("source.c", &direct.source)],
            opts.target,
            &SequentialBackend,
        )
        .unwrap_err();
        assert_eq!(
            map.annotate_ir_error(&direct.source, error),
            "mapped.h:75:22: undefined identifier `missing`"
        );
    }
}

#[test]
fn ambiguous_errors_do_not_guess_a_header() {
    let opts = NormalizeOptions {
        language: Language::C,
        target: TargetArch::AArch64,
    };
    let (norm, map) = opts
        .normalize_text_with_map(
            "#line 9 \"a.h\"\nint a(){return missing;}\n#line 5 \"b.h\"\nint b(){return missing;}",
            "main.i",
        )
        .unwrap();
    let error =
        compile_pipeline_for_target(&[("main.c", &norm.source)], opts.target, &SequentialBackend)
            .unwrap_err();
    assert_eq!(map.annotate_ir_error(&norm.source, error.clone()), error);
}
