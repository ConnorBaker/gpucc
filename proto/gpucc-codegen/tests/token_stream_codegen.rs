//! End-to-end equivalence of direct tokens and normalized text, including asm and CUDA.

mod common;

use std::path::Path;

use gpucc_algebra::SequentialBackend;
use gpucc_codegen::host_inline_asm::{
    apply_asm_symbol_renames, lower_tu_host_asm_module, prune_unreferenced_host_externs,
};
use gpucc_codegen::{EmitOptions, emit_target_artifact_with_asm_and_backend};
use gpucc_driver::{DriverPersona, SourceInputKind, classify_input_path};
use gpucc_fe::{Language, compile_pipeline_for_target};
use gpucc_ir::TargetArch;
use gpucc_preproc::norm::{NormalizedSourceBuffer, normalize_preprocessed_text, normalize_token_stream};
use gpucc_preproc::{LangMode, PreprocConfig, PreprocTarget, Preprocessor};

fn preprocess(language: Language, arch: TargetArch) -> Preprocessor {
    let target = match arch {
        TargetArch::AArch64 => PreprocTarget::AArch64Linux,
        TargetArch::X86_64 => PreprocTarget::X86_64Linux,
        TargetArch::Ptx => PreprocTarget::Nvptx64 { sm_arch: 90 },
    };
    let lang = match language {
        Language::C => LangMode::C11,
        Language::Cxx => LangMode::Cxx17,
        Language::Cuda => LangMode::CudaDevice { sm_arch: 90 },
    };
    Preprocessor::with_new_cache(PreprocConfig::new(target, lang).with_nostdlibinc())
}

fn text(buf: &NormalizedSourceBuffer) -> &str {
    std::str::from_utf8(buf.as_bytes()).unwrap()
}

fn assert_same_normalized(direct: &NormalizedSourceBuffer, rendered: &NormalizedSourceBuffer) {
    // Source maps intentionally differ (original expansion vs re-lexed positions).
    assert_eq!(text(direct), text(rendered));
    assert_eq!(direct.asm_symbol_renames, rendered.asm_symbol_renames);
    assert_eq!(
        direct.cxx_asm_symbol_renames,
        rendered.cxx_asm_symbol_renames
    );
    assert_eq!(direct.top_level_asms, rendered.top_level_asms);
}

fn emit(norm: &NormalizedSourceBuffer, label: &str, target: TargetArch) -> Result<Vec<u8>, String> {
    let mut pipe = compile_pipeline_for_target(&[(label, text(norm))], target, &SequentialBackend)?
        .into_mir_pipeline();
    let host = &mut pipe.split.host;
    let asm = lower_tu_host_asm_module(host, &norm.top_level_asms, target, label)?;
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
fn compare_objects(source: &str, language: Language) -> NormalizedSourceBuffer {
    let mut result = None;
    for target in [TargetArch::AArch64, TargetArch::X86_64] {
        let pp = preprocess(language, target);
        let label = match language {
            Language::C => "test.c",
            Language::Cxx => "test.cpp",
            Language::Cuda => "test.cu",
        };
        let path = Path::new(label);
        pp.cache().insert_virtual_file(path, source.as_bytes());
        let stream = pp.preprocess_tokens_file(path).unwrap();
        let direct = normalize_token_stream(&stream, pp.config().lang, pp.config().target).unwrap();
        let rendered = pp.preprocess_file(path).unwrap();
        let rendered = normalize_preprocessed_text(
            &rendered.text,
            label,
            pp.config().lang,
            pp.config().target,
        )
        .unwrap();
        assert_same_normalized(&direct, &rendered);
        let elf = emit(&direct, label, target).unwrap();
        assert!(elf.starts_with(b"\x7fELF\x02"));
        assert_eq!(elf, emit(&rendered, label, target).unwrap());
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
    assert!(text(&norm).contains("get_value"));
    assert!(!text(&norm).contains("__extension__"));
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
        let pp = preprocess(Language::C, target);
        let stream = pp
            .preprocess_tokens_str(source, Path::new("socket.c"))
            .unwrap();
        let direct = normalize_token_stream(&stream, pp.config().lang, pp.config().target).unwrap();
        let rendered = normalize_preprocessed_text(
            &stream.render_text(),
            "socket.c",
            pp.config().lang,
            pp.config().target,
        )
        .unwrap();
        assert_same_normalized(&direct, &rendered);
        assert_eq!(text(&direct).matches("__transparent_union__").count(), 4);
        assert_eq!(text(&direct).matches("__aligned__(8)").count(), 2);
        let elf =
            common::compile_to_target(&[("socket.c", text(&direct))], target, &SequentialBackend)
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
    assert_eq!(text(&norm).matches("#pragma").count(), 1);
    assert!(text(&norm).contains("\"#pragma pack(1)\""));
    assert_eq!(
        text(
            &normalize_preprocessed_text(
                "#pragma pack(pop)\nint x;",
                "pragma.c",
                LangMode::C11,
                PreprocTarget::host_linux()
            )
            .unwrap()
        ),
        "int x;\n"
    );
}

#[test]
fn cuda_launch_and_macro_expansion() {
    let pp = preprocess(Language::Cuda, TargetArch::Ptx);
    let source = r#"
#define BLOCK 32
__global__ void kernel(int *p) { p[threadIdx.x] = BLOCK; }
void launch(int *p) { kernel<<<1, BLOCK>>>(p); }
"#;
    let stream = pp
        .preprocess_tokens_str(source, Path::new("launch.cu"))
        .unwrap();
    let direct = normalize_token_stream(&stream, pp.config().lang, pp.config().target).unwrap();
    assert!(
        text(&direct).contains("kernel<<<1, 32>>>(p)"),
        "{}",
        text(&direct)
    );
    let rendered = normalize_preprocessed_text(
        &stream.render_text(),
        "launch.cui",
        pp.config().lang,
        pp.config().target,
    )
    .unwrap();
    assert_same_normalized(&direct, &rendered);
    let ptx = emit(&direct, "launch.cu", TargetArch::Ptx).unwrap();
    assert!(String::from_utf8_lossy(&ptx).contains(".entry"));
    assert_eq!(ptx, emit(&rendered, "launch.cu", TargetArch::Ptx).unwrap());
    assert_eq!(ptx, emit(&rendered, "launch.cui", TargetArch::Ptx).unwrap());
    let obj = emit(&direct, "launch.cu", TargetArch::AArch64).unwrap();
    assert!(obj.starts_with(b"\x7fELF\x02"));
    assert_eq!(
        obj,
        emit(&rendered, "launch.cu", TargetArch::AArch64).unwrap()
    );
    assert_eq!(
        obj,
        emit(&rendered, "launch.cui", TargetArch::AArch64).unwrap()
    );
    for (name, kind) in [
        ("launch.cui", SourceInputKind::PreprocessedCuda),
        ("launch.cu", SourceInputKind::Cuda),
    ] {
        assert_eq!(
            classify_input_path(Path::new(name), None, DriverPersona::Nvcc),
            Some(kind)
        );
        assert!(kind.is_cuda());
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
            text(&norm).contains(expected),
            "{expected}: {}",
            text(&norm)
        );
    }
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
        text(&norm).contains("<<<grid,size_of<Box<Box<int>> >()>>>(x)"),
        "{}",
        text(&norm)
    );
    let ptx = emit(&norm, "test.cu", TargetArch::Ptx).unwrap();
    assert!(String::from_utf8_lossy(&ptx).contains(".entry"));
    // Only preprocessed text needs to undo the preprocessor's spacing guards. An actual
    // space on a direct-stream token must not be treated as part of a launch delimiter.
    let pp = preprocess(Language::Cuda, TargetArch::Ptx);
    let stream = pp
        .preprocess_tokens_str("k<< <grid,block>> >(x);", Path::new("x.cu"))
        .unwrap();
    let direct = normalize_token_stream(&stream, pp.config().lang, pp.config().target).unwrap();
    assert_eq!(text(&direct), "k<< <grid,block>> >(x);\n");
}
