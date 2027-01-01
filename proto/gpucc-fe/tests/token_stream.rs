//! Differential tests for the direct frontend and the already-preprocessed text fallback.

use std::path::Path;

use gpucc_fe::{
    Language, NormalizeOptions, NormalizedIrSource, normalize_gnu_c_source, normalize_token_stream,
};
use gpucc_ir::algebra::SequentialBackend;
use gpucc_ir::host_inline_asm::{
    apply_asm_symbol_renames, lower_tu_host_asm_module, prune_unreferenced_host_externs,
};
use gpucc_ir::{
    EmitOptions, TargetArch, compile_pipeline_for_target, emit_target_artifact_with_asm_and_backend,
};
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
