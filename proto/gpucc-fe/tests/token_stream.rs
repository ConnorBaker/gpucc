//! Differential tests for the direct frontend and the already-preprocessed text fallback.

use std::path::Path;

use gpucc_codegen::host_inline_asm::{
    apply_asm_symbol_renames, lower_tu_host_asm_module, prune_unreferenced_host_externs,
};
use gpucc_codegen::{EmitOptions, emit_target_artifact_with_asm_and_backend};
use gpucc_fe::{
    Language, NormalizeOptions, NormalizedIrSource, normalize_gnu_c_source, normalize_token_stream,
};
use gpucc_ir::algebra::SequentialBackend;
use gpucc_ir::{TargetArch, compile_pipeline_for_target};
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

fn emit(norm: &NormalizedIrSource, label: &str, target: TargetArch) -> Result<Vec<u8>, String> {
    let mut pipe =
        compile_pipeline_for_target(&[(label, &norm.source)], target, &SequentialBackend)?;
    let host = &mut pipe.split.host;
    let asm = lower_tu_host_asm_module(Some(&pipe.hir), host, &norm.top_level_asms, target, label)?;
    apply_asm_symbol_renames(host, &norm.asm_symbol_renames, &norm.cxx_asm_symbol_renames)?;
    prune_unreferenced_host_externs(host);
    emit_target_artifact_with_asm_and_backend(
        &pipe,
        target,
        &EmitOptions::default(),
        asm.as_ref(),
        &SequentialBackend,
    )
}

/// Keep the same logical TU name and asm seed on both sides so the whole ELF is comparable.
fn compare_objects(source: &str, language: Language) -> NormalizedIrSource {
    let mut result = None;
    for target in [TargetArch::AArch64, TargetArch::X86_64] {
        let opts = NormalizeOptions { language, target };
        let pp = preprocess(opts);
        let label = opts.ir_filename(Path::new("test.i"));
        let path = Path::new(&label);
        pp.cache().insert_virtual_file(path, source.as_bytes());
        let stream = pp.preprocess_tokens_file(path).unwrap();
        let direct = normalize_token_stream(&stream, opts).unwrap();
        let rendered = pp.preprocess_file(path).unwrap();
        let text = opts.normalize_text(&rendered.text, &label).unwrap();
        assert_eq!(direct, text, "{label} {target:?}");
        let elf = emit(&direct, &label, target).unwrap();
        assert!(elf.starts_with(b"\x7fELF\x02"));
        assert_eq!(elf, emit(&text, &label, target).unwrap());
        result = Some(direct);
    }
    result.unwrap()
}

#[test]
fn gnu_c_macros_layout_redirect_and_top_level_assembly() {
    let norm = compare_objects(
        r#"
#define REDIRECT(fn, dest) extern int fn(int) __asm__(#dest)
#define CAT(a, b) a ## b
__extension__ typedef unsigned int half __attribute__((__mode__(HI)));
struct __attribute__((packed)) Record { char code; int value; };
struct __attribute__((aligned(64))) Line { long count; };
REDIRECT(original, destination);
asm(".data\n.globl exported\n" "exported: .long 42");
__asm__(".text");
int CAT(get_, value)(half x) {
    _Alignas(64) int data[2] = { 3, 4 };
    return original(x + sizeof(struct Record) + _Alignof(struct Line) + data[1] + 'a');
}
"#,
        Language::C,
    );
    assert_eq!(norm.asm_symbol_renames["original"], "destination");
    assert_eq!(
        norm.top_level_asms,
        [".data\n.globl exported\nexported: .long 42", ".text"]
    );
    assert!(norm.source.contains("get_value"));
    assert!(!norm.source.contains("__extension__"));
}

#[test]
fn glibc_transparent_union_reaches_both_host_abis() {
    let source = r#"
struct sockaddr { int family; };
struct sockaddr_in { int family; int port; };
typedef union {
    struct sockaddr *__restrict __sockaddr__;
    struct sockaddr_in *__restrict __sockaddr_in__;
} __SOCKADDR_ARG __attribute__ ((__transparent_union__));
typedef union __attribute__((transparent_union)) {
    const struct sockaddr *sa;
    const struct sockaddr_in *in;
} ConstArg;
typedef union __attribute__((__transparent_union__, __aligned__(8))) {
    struct sockaddr *sa;
    struct sockaddr_in *in;
} AlignedArg;
typedef union { struct sockaddr_in *in; } Alias
    __attribute__((transparent_union, aligned(8)));
extern int bind(int fd, __SOCKADDR_ARG addr, unsigned len);
int family(ConstArg addr) { return addr.in->family; }
int port(AlignedArg addr) { return addr.in->port; }
extern int peer(Alias);
int test(int fd) {
    struct sockaddr_in sin = { 2, 123 };
    return bind(fd, &sin, sizeof(sin)) + bind(fd, 0, 0) + bind(fd, (void*)0, 0)
        + bind(fd, (__SOCKADDR_ARG){ .__sockaddr_in__ = &sin }, sizeof(sin))
        + family(&sin) + port(&sin) + peer(&sin);
}
"#;
    for (target, machine) in [(TargetArch::AArch64, 183), (TargetArch::X86_64, 62)] {
        let opts = NormalizeOptions {
            language: Language::C,
            target,
        };
        let pp = preprocess(opts);
        let stream = pp
            .preprocess_tokens_str(source, Path::new("socket.c"))
            .unwrap();
        let direct = normalize_token_stream(&stream, opts).unwrap();
        let text = normalize_gnu_c_source(&stream.render_text()).unwrap();
        assert_eq!(direct, text);
        assert_eq!(direct.source.matches("__transparent_union__").count(), 4);
        assert_eq!(direct.source.matches("__aligned__(8)").count(), 2);
        let elf = gpucc_codegen::compile_to_target(
            &[("socket.c", &direct.source)],
            target,
            &SequentialBackend,
        )
        .unwrap();
        assert!(elf.starts_with(b"\x7fELF\x02\x01"));
        assert_eq!(u16::from_le_bytes([elf[16], elf[17]]), 1); // ET_REL
        assert_eq!(u16::from_le_bytes([elf[18], elf[19]]), machine);
    }
}

#[test]
fn cxx17_templates_simd_and_both_linkage_kinds() {
    let norm = compare_objects(
        r#"
#include <arm_neon.h>
#include <immintrin.h>
extern "C" int c_api(int) __asm__("c_destination");
int cpp_api(int) __asm__("cpp_destination");
struct alignas(64) Cache { int value; };
struct __attribute__((packed)) Wire { char tag; int size; };
template<typename T> T twice(T x) { return x + x; }
int invoke() {
    auto v = vdupq_n_f32(4.0f);
    __m128 x = _mm_add_ps(_mm_set1_ps(1.0f), _mm_set1_ps(2.0f));
    alignas(16) float out[4];
    _mm_store_ps(out, x);
    return cpp_api(twice<int>((int)out[0])) + c_api((int)vgetq_lane_f32(v, 1))
           + sizeof(Wire) + alignof(Cache);
}
"#,
        Language::Cxx,
    );
    assert_eq!(norm.asm_symbol_renames["c_api"], "c_destination");
    assert_eq!(
        norm.cxx_asm_symbol_renames,
        [("cpp_api".into(), "cpp_destination".into())]
    );
}

#[test]
fn pragma_resets_and_strings_are_benign() {
    let norm = compare_objects(
        r##"
#pragma pack()
#pragma pack(pop)
_Pragma("GCC diagnostic push")
const char *msg = "#pragma pack(1)";
int answer(void) { return 42; }
"##,
        Language::C,
    );
    assert_eq!(norm.source.matches("#pragma").count(), 1);
    assert!(norm.source.contains("\"#pragma pack(1)\""));
    assert_eq!(
        normalize_gnu_c_source("#pragma pack(pop)\nint x;")
            .unwrap()
            .source,
        "int x;\n"
    );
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
fn cuda_launch_and_macro_expansion() {
    let opts = NormalizeOptions {
        language: Language::Cuda,
        target: TargetArch::Ptx,
    };
    let pp = preprocess(opts);
    let source = r#"
#define BLOCK 32
__global__ void kernel(int *p) { p[threadIdx.x] = BLOCK; }
void launch(int *p) { kernel<<<1, BLOCK>>>(p); }
"#;
    let stream = pp
        .preprocess_tokens_str(source, Path::new("launch.cu"))
        .unwrap();
    let direct = normalize_token_stream(&stream, opts).unwrap();
    assert!(
        direct.source.contains("kernel<<<1, 32>>>(p)"),
        "{}",
        direct.source
    );
    let text = opts
        .normalize_text(&stream.render_text(), "launch.cui")
        .unwrap();
    assert_eq!(direct, text);
    let ptx = emit(&direct, "launch.cu", TargetArch::Ptx).unwrap();
    assert!(String::from_utf8_lossy(&ptx).contains(".entry"));
    assert_eq!(ptx, emit(&text, "launch.cu", TargetArch::Ptx).unwrap());
    let obj = emit(&direct, "launch.cu", TargetArch::AArch64).unwrap();
    assert!(obj.starts_with(b"\x7fELF\x02"));
    assert_eq!(obj, emit(&text, "launch.cu", TargetArch::AArch64).unwrap());
    assert_eq!(opts.ir_filename(Path::new("launch.cui")), "launch.cu");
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
fn prefixed_literals_multiline_concatenation_statement_expressions_and_attributes() {
    let norm = compare_objects(
        r#"
struct [[gnu::packed]] Packet { char tag; int value; };
int named(int) __asm__("new_"
                       "name");
asm(".data\n"
    ".long 100");
const char s[] = u8"one"
                 "two";
int f(int x) {
    return named(({ int n = x; n + sizeof(struct Packet); }))
           + sizeof(s) + sizeof(L"L"
                                 "a") + sizeof(u"b") + sizeof(U"c") + L'z' + u'a' + U'c';
}
"#,
        Language::C,
    );
    assert_eq!(norm.asm_symbol_renames["named"], "new_name");
    assert_eq!(norm.top_level_asms, [".data\n.long 100"]);
    for expected in [
        "__packed__",
        "u8\"one\"\n\"two\"",
        "L\"L\"\n\"a\"",
        "u\"b\"",
        "U\"c\"",
        "L'z'",
        "u'a'",
        "U'c'",
        "({",
    ] {
        assert!(
            norm.source.contains(expected),
            "{expected}: {}",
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
fn cuda_config_templates_and_macro_launch_delimiters_are_distinct() {
    let norm = compare_objects(
        r#"
template<typename T> struct Box { T t; };
template<typename T> constexpr int size_of() { return sizeof(T); }
__global__ void k(int *p) { p[threadIdx.x] = 42; }
#define LAUNCH(a,b) <<<a,b>>>
void launch(int *x, int grid) { k LAUNCH(grid, size_of<Box<Box<int>>>())(x); }
"#,
        Language::Cuda,
    );
    assert!(
        norm.source
            .contains("<<<grid,size_of<Box<Box<int>> >()>>>(x)"),
        "{}",
        norm.source
    );
    let ptx = emit(&norm, "test.cu", TargetArch::Ptx).unwrap();
    assert!(String::from_utf8_lossy(&ptx).contains(".entry"));
    // Only preprocessed text needs to undo the preprocessor's spacing guards. An actual
    // space on a direct-stream token must not be treated as part of a launch delimiter.
    let opts = NormalizeOptions {
        language: Language::Cuda,
        target: TargetArch::Ptx,
    };
    let stream = preprocess(opts)
        .preprocess_tokens_str("k<< <grid,block>> >(x);", Path::new("x.cu"))
        .unwrap();
    let direct = normalize_token_stream(&stream, opts).unwrap();
    assert_eq!(direct.source, "k<< <grid,block>> >(x);\n");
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
        let error = emit(&direct, "source.c", opts.target).unwrap_err();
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
    let error = emit(&norm, "main.c", opts.target).unwrap_err();
    assert_eq!(map.annotate_ir_error(&norm.source, error.clone()), error);
}
