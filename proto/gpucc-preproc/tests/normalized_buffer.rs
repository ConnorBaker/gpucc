use gpucc_preproc::*;
use std::path::Path;

const TARGET: PreprocTarget = PreprocTarget::AArch64Linux;

fn preprocessed(raw: &str, lang: LangMode) -> PreprocTokenStream {
    Preprocessor::with_new_cache(PreprocConfig::new(TARGET, lang).with_nostdlibinc())
        .preprocess_tokens_str(raw, Path::new("input"))
        .unwrap()
}

fn text(n: &NormalizedSourceBuffer) -> &str {
    assert_eq!(n.padded_bytes().len(), n.as_bytes().len() + 16);
    assert_eq!(&n.padded_bytes()[n.as_bytes().len()..], &[0; 16]);
    assert_eq!(n.as_bytes().as_ptr(), n.bytes.as_ptr());
    std::str::from_utf8(n.as_bytes()).unwrap()
}

fn norm(raw: &str, lang: LangMode) -> NormalizedSourceBuffer {
    let stream = preprocessed(raw, lang);
    let n = normalize_token_stream(&stream, lang, TARGET).unwrap();
    let from_text =
        normalize_preprocessed_text(&stream.render_text(), "fallback.i", lang, TARGET).unwrap();
    assert_eq!(text(&n), text(&from_text));
    assert_eq!(n.asm_symbol_renames, from_text.asm_symbol_renames);
    assert_eq!(n.cxx_asm_symbol_renames, from_text.cxx_asm_symbol_renames);
    assert_eq!(n.top_level_asms, from_text.top_level_asms);
    n
}

#[test]
fn glibc_redirect_nth_and_linkage_scopes() {
    let n = norm(
        r#"
#define __ASMNAME(cname) "" #cname
#define __REDIRECT(name, proto, alias) name proto __asm__(__ASMNAME(alias))
#define __REDIRECT_NTH(name, proto, alias) name proto noexcept(true) __asm__(__ASMNAME(alias))
extern "C" {
extern int __REDIRECT(scanf, (const char *__restrict s, ...), __isoc23_scanf);
extern long __REDIRECT_NTH(strtol, (const char*, char**, int), __isoc23_strtol);
}
extern "C" int g() __asm__(R"(prefix_)" "g");
namespace ns { int func() __asm__("mangled"); }
int a[4] __asm__("array");
void f() { extern int v __asm__("\001new_v"); }
"#,
        LangMode::Cxx20,
    );
    assert_eq!(n.asm_symbol_renames["scanf"], "__isoc23_scanf");
    assert_eq!(n.asm_symbol_renames["strtol"], "__isoc23_strtol");
    assert_eq!(n.asm_symbol_renames["g"], "prefix_g");
    assert_eq!(n.asm_symbol_renames["v"], "new_v");
    assert_eq!(
        n.cxx_asm_symbol_renames,
        [
            ("func".into(), "mangled".into()),
            ("a".into(), "array".into())
        ]
    );
    assert!(!text(&n).contains("__asm"));
    assert!(text(&n).contains("restrict s"));
}

#[test]
fn modes_affect_only_declaration_width_and_keep_sign() {
    for (mode, width) in [
        ("QI", "char"),
        ("HI", "short"),
        ("SI", "int"),
        ("DI", "long"),
        ("TI", "__int128"),
        ("word", "long"),
        ("pointer", "long"),
        ("byte", "char"),
    ] {
        let n = norm(
            &format!(
                "typedef unsigned long long T __attribute__((__mode__(__{mode}__))); int next;"
            ),
            LangMode::C11,
        );
        assert_eq!(text(&n), format!("typedef unsigned {width} T; int next;\n"));
    }
    let n = norm(
        "typedef int small __attribute__((mode(QI))); typedef __attribute__((mode(HI))) unsigned int half;",
        LangMode::C11,
    );
    assert_eq!(
        text(&n),
        "typedef signed char small; typedef unsigned short half;\n"
    );
}

#[test]
fn operators_qualifiers_and_forwarded_attributes() {
    let n = norm(
        r#"
__extension__ __inline__ __signed__ int f(__const char *__restrict__ x) {
 __volatile__ __typeof__(x) y; return __alignof(y) + __builtin_offsetof(struct S, x) + __real__ z + __imag z;
}
void g() __attribute__((nothrow, weak, constructor(103), destructor, visibility("protected"), section(".hot")));
void h() { int x __attribute__((cleanup(release))); }
"#,
        LangMode::C11,
    );
    let s = text(&n);
    for expected in [
        "inline signed int f(const char *restrict x)",
        "volatile typeof(x) y",
        "_Alignof(y)",
        "__builtin_offsetof(struct S, x)",
        "__real__ z",
        "__imag__ z",
        "__weak__",
        "__constructor__(103)",
        "__destructor__",
        "__visibility__(\"protected\")",
        "__section__(\".hot\")",
        "__cleanup__(release)",
    ] {
        assert!(s.contains(expected), "{expected} in {s}");
    }
    assert!(!s.contains("nothrow"));
    assert!(!s.contains("__extension__"));
}

#[test]
fn spacing_hazards_and_cuda_launch_delimiters() {
    let n = norm(
        r#"
#define ID(x) x
ID(-)- ID(+)+ ID(/)* ID(/)/ ID(0x1e)+2 ID(0x1p)-3 ID(<)::T ID(<)% ID(:)> ID(%)> ID(->)* ID(<=)> ID(L)"s"
k<T><<<g, b>>>(x); obj.operator<< <int>(x); A<B<C<D>>> nested;
"#,
        LangMode::CudaHost { sm_arch: 90 },
    );
    let s = text(&n);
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
        "k<T><<<g, b>>>(x)",
        "operator<< <int>",
        "A<B<C<D>> >",
    ] {
        assert!(s.contains(expected), "{expected} in {s}");
    }
    assert_eq!(text(&norm("", LangMode::C11)), "");
}

#[test]
fn source_map_uses_physical_byte_columns_after_replacements() {
    let n = normalize_preprocessed_text("# 72 \"foo.h\" 1 3\n__extension__ __inline int foo;\n#line 5 \"mapped.c\"\n\"é\";  int x;\n# 101 \"main.c\" 2\nint last;", "x.i", LangMode::C11, TARGET).unwrap();
    let s = text(&n);
    for (word, file, line, col, system) in [
        ("inline", "foo.h", 72, 15, true),
        ("foo", "foo.h", 72, 28, true),
        ("x", "mapped.c", 5, 12, true),
        ("last", "main.c", 101, 5, false),
    ] {
        let off = s.find(word).unwrap() as u32;
        let (fid, name, l, c) = n.source_map.lookup(off, word.len() as u32).unwrap();
        assert_eq!((name, l, c), (file, line, col), "{word}: {s}");
        let loc = n.source_map.location_at(off).unwrap();
        assert_eq!((fid, system), (loc.file_id, loc.is_system_header));
    }
    assert_eq!(n.source_map.lookup(s.len() as u32, 1), None);
    assert_eq!(n.source_map.lookup(10, u32::MAX), None);
    let stream = preprocessed("#line 80 \"mapped.h\"\n__const__ int   var;", LangMode::C11);
    let before = stream.tokens.clone();
    let n = normalize_token_stream(&stream, LangMode::C11, TARGET).unwrap();
    assert_eq!(stream.tokens, before);
    let off = text(&n).find("var").unwrap() as u32;
    let id = stream
        .tokens
        .iter()
        .find(|t| t.spelling() == "var")
        .unwrap()
        .file_id;
    assert_eq!(n.source_map.lookup(off, 3), Some((id, "mapped.h", 80, 17)));
}

#[test]
fn asm_statements_and_directive_operands() {
    let n = norm(
        r#"__asm__(".text\n" ".globl foo\nfoo:\n\tret");
int f(int v) { __asm__ __volatile__("add %w[a], %w[b]" : [a] "+r"(v) : [b] "r"(1) : "memory"); return v; }
"#,
        LangMode::C11,
    );
    assert_eq!(n.top_level_asms, [".text\n.globl foo\nfoo:\n\tret"]);
    assert!(text(&n).contains("asm volatile(\"add %w0, %w1\""));
    assert!(!text(&n).contains("[a]"));
    let n = normalize_preprocessed_text(
        "asm(\".text\\n\"\n# 1 \"a.h\" 1\n\".data\");",
        "input.i",
        LangMode::C11,
        TARGET,
    )
    .unwrap();
    assert_eq!(n.top_level_asms, [".text\n.data"]);
    for bad in [
        "void f(){ asm goto(\"\"); }",
        "#pragma pack(1)",
        "int f() asm(\"\");",
        "void f(){ register int r asm(\"x0\"); }",
        "int x __attribute__((constructor(65536)));",
    ] {
        assert!(
            normalize_preprocessed_text(bad, "e.i", LangMode::C11, TARGET).is_err(),
            "{bad}"
        );
    }
}

#[test]
fn c_prototypes_and_std_using() {
    let c = norm(
        "typedef int Fn(int); extern char *tmpnam(char[20]); Fn *fp; typedef __SVFoo_t __v; __v unused(__v);",
        LangMode::C11,
    );
    assert_eq!(
        text(&c),
        "typedef int (*Fn)(int); extern char *tmpnam(char __gpucc_arr_p0[20]); Fn fp;\n"
    );
    let cxx = norm(
        "namespace std { using ::uint32_t; using ::func; }",
        LangMode::Cxx17,
    );
    assert!(text(&cxx).contains("using uint32_t = ::uint32_t; using ::func;"));
}

#[test]
fn includes_keep_source_file_table_and_macro_redirects() {
    let pp = Preprocessor::with_new_cache(
        PreprocConfig::new(TARGET, LangMode::C11)
            .with_nostdlibinc()
            .add_isystem("/headers"),
    );
    pp.cache().insert_virtual_file("/headers/redirect.h",br#"
#define __REDIRECT_NTH(name, proto, alias) name proto __asm__("" #alias) __attribute__((__nothrow__, __leaf__))
#line 208 "sys/cdefs.h"
extern int __REDIRECT_NTH(scanf, (const char * __restrict, ...), __isoc23_scanf);
"#);
    let stream = pp
        .preprocess_tokens_str(
            "#include <redirect.h>\n#include <stdint.h>\n#include <stddef.h>\nuint32_t y;\n",
            Path::new("input.c"),
        )
        .unwrap();
    let n = stream
        .into_normalized_buffer(LangMode::C11, TARGET)
        .unwrap();
    let s = text(&n);
    let token = s.find("scanf").unwrap() as u32;
    let loc = n.source_map.location_at(token).unwrap();
    assert_eq!(loc.line, 208);
    assert!(loc.is_system_header);
    assert_eq!(n.source_map.logical_name(loc.file_id), "sys/cdefs.h");
    assert_eq!(n.asm_symbol_renames["scanf"], "__isoc23_scanf");
    assert!(s.ends_with("uint32_t y;\n"));
}

#[test]
fn all_buffer_paths_keep_sixteen_physical_zero_bytes() {
    for size in [0, 1, 14, 15, 16, 17, 31, 32] {
        let raw = "x".repeat(size);
        let stream = preprocessed(&raw, LangMode::C11);
        for n in [
            normalize_token_stream(&stream, LangMode::C11, TARGET).unwrap(),
            normalize_tokens(&stream.tokens, &stream.files, LangMode::C11, TARGET).unwrap(),
            normalize_preprocessed_text(&raw, "f.i", LangMode::C11, TARGET).unwrap(),
            stream
                .into_normalized_buffer(LangMode::C11, TARGET)
                .unwrap(),
        ] {
            let logical = n.as_bytes().len();
            assert_eq!(text(&n).trim_end(), raw);
            assert_eq!(logical, size + usize::from(size != 0));
            for width in [4, 16] {
                let start = logical / width * width;
                let word = &n.padded_bytes()[start..start + width];
                assert!(word[logical - start..].iter().all(|&b| b == 0));
            }
            assert!(n.source_map.location_at(logical as u32).is_none());
        }
    }
}

#[test]
fn multiline_source_runs_and_mode_origins() {
    let raw = "# 123 \"file.h\" 1 3\n__extension__ __typeof__(x) __restrict__ p;\nR\"(first\nsecond é\n  third)\"; __alignof__(p);\n#line 17 \"next.c\"\ntypedef unsigned int DATA __attribute__((__mode__(__DI__)));";
    let out = normalize_preprocessed_text(raw, "a.ii", LangMode::Cxx20, TARGET).unwrap();
    let s = text(&out);
    for (word, file, line, col) in [
        ("typeof", "file.h", 123, 15),
        ("restrict", "file.h", 123, 29),
        ("second", "file.h", 125, 1),
        ("third", "file.h", 126, 3),
        ("alignof", "file.h", 126, 12),
        ("long", "next.c", 17, 18),
        ("DATA", "next.c", 17, 22),
    ] {
        let off = s.find(word).unwrap() as u32;
        let (_, name, l, c) = out.source_map.lookup(off, word.len() as u32).unwrap();
        assert_eq!((name, l, c), (file, line, col), "{word}: {s}");
        assert!(out.source_map.location_at(off).unwrap().is_system_header);
    }
}

#[test]
fn mode_in_parameter_never_changes_return_type_or_other_arguments() {
    let raw =
        "int f(unsigned int x __attribute__((mode(DI))), int y, __attribute__((mode(QI))) int z);";
    assert_eq!(
        text(&norm(raw, LangMode::C11)),
        "int f(unsigned long x, int y, signed char z);\n"
    );
}

#[test]
fn spacing_survives_fusion_boundaries_before_and_after_macro_rendering() {
    let raw = "#define ID(x) x\nID(-)- ID(+)+ ID(<)::T ID(.)5 ID(L)\"a\" ID(U)\"b\" ID(u8)\"c\" ID(>)> >>";
    for lang in [LangMode::C11, LangMode::Cxx17, LangMode::Cxx20] {
        let n = norm(raw, lang);
        assert_eq!(
            text(&n),
            "- - + + < ::T . 5 L \"a\" U \"b\" u8 \"c\" > > >>\n"
        );
    }
    for (left, right) in [("<", "::"), ("<", "%"), (":", ">"), ("%", ">"), (">", ">")] {
        let pair = lex_tokens_from_str(&format!("{left} {right}"), "test").unwrap();
        assert!(tokens_would_fuse(&pair[0], &pair[1]), "{left} + {right}");
    }
}

#[test]
fn declaration_and_statement_asm_with_attributes_and_named_constraints() {
    let raw = r#"extern int foo(int) __attribute__((nothrow, weak)) __asm__("foo_real");
void f(int n) {
  __attribute__((weak)) extern int obj __asm__("obj_real");
  asm volatile ("mov %w[dst], %w[src]" : [dst] "=r"(n) : [src] "[dst]"(n));
}"#;
    let out = norm(raw, LangMode::C11);
    assert_eq!(out.asm_symbol_renames["foo"], "foo_real");
    assert_eq!(out.asm_symbol_renames["obj"], "obj_real");
    assert!(text(&out).contains("asm volatile (\"mov %w0, %w1\""));
    assert!(text(&out).contains("\"0\"(n)"));
    for bad in [
        "asm(\"%[missing]\" :: \"r\"(n));",
        "asm(\"\" : [out] \"=r\"(n) : \"[bad]\"(n));",
    ] {
        let e = normalize_preprocessed_text(
            &format!("void f(int n){{{bad}}}"),
            "a.i",
            LangMode::C11,
            TARGET,
        )
        .unwrap_err();
        assert!(e.contains("undefined symbolic"), "{e}");
    }
}

#[test]
fn direct_and_text_linemarkers_and_physical_literal_lines_agree() {
    let raw = "# 123 \"file.h\" 1 3\nR\"(first\nsecond)\";\n#line 20 \"mapped.h\"\n\"joined\\\nword\";\n# 7 \"main.cu\" 2\nint user;";
    let direct = preprocessed(raw, LangMode::Cxx20)
        .into_normalized_buffer(LangMode::Cxx20, TARGET)
        .unwrap();
    let fallback = normalize_preprocessed_text(raw, "input", LangMode::Cxx20, TARGET).unwrap();
    assert_eq!(text(&direct), text(&fallback));
    for n in [&direct, &fallback] {
        for (token, name, line, col, system) in [
            ("first", "file.h", 123, 4, true),
            ("second", "file.h", 124, 1, true),
            ("joined", "mapped.h", 20, 2, true),
            ("word", "mapped.h", 21, 1, true),
            ("user", "main.cu", 7, 5, false),
        ] {
            let offset = text(n).find(token).unwrap() as u32;
            let loc = n.source_map.location_at(offset).unwrap();
            assert_eq!(
                (
                    n.source_map.logical_name(loc.file_id),
                    loc.line,
                    loc.col,
                    loc.is_system_header
                ),
                (name, line, col, system),
                "{token}"
            );
        }
    }
    for bad in ["#line abc", "#line 1 x", "# 33 \"foo.h\" 9"] {
        assert!(
            normalize_preprocessed_text(bad, "bad.ii", LangMode::Cxx20, TARGET)
                .unwrap_err()
                .contains("bad.ii:1:1:")
        );
    }
}

#[test]
fn mode_sign_pointers_and_extended_scalar_abi() {
    let out = norm(
        "typedef char Byte __attribute__((mode(QI))); typedef char Word __attribute__((mode(word))); typedef int *P __attribute__((mode(pointer)));",
        LangMode::C11,
    );
    assert_eq!(
        text(&out),
        "typedef unsigned char Byte; typedef unsigned long Word; typedef int *P;\n"
    );
    for bad in [
        "int *p __attribute__((mode(HI)));",
        "float f __attribute__((mode(DI)));",
        "int x __attribute__((mode(SF)));",
        "int x __attribute__((mode(SI),mode(DI)));",
    ] {
        assert!(
            normalize_preprocessed_text(bad, "bad.c", LangMode::C11, TARGET).is_err(),
            "{bad}"
        );
    }
    let out = norm(
        "__typeof__(nullptr) p; __builtin_va_list ap; _Float16 a; _Float128 q;",
        LangMode::Cxx17,
    );
    assert_eq!(
        text(&out),
        "typeof(nullptr) p; __gpucc_aarch64_va_list ap; _Float16 a; _Float128 q;\n"
    );
}

#[test]
fn original_literal_suffixes_survive_but_macro_boundaries_do_not_fuse() {
    let n = norm(
        "#define ID(x) x\n\"ok\"_tag ID(\"x\")suffix ID(\"x\")u8\"y\" ID(\"x\")L\"z\"",
        LangMode::Cxx20,
    );
    assert_eq!(
        text(&n),
        "\"ok\"_tag \"x\" suffix \"x\" u8\"y\" \"x\" L\"z\"\n"
    );
    let n = norm(
        "void f(){ __asm__ __inline__ __volatile__ (\"\" ::: \"memory\"); }",
        LangMode::C11,
    );
    assert!(text(&n).contains("asm volatile (\"\" : : : \"memory\")"));
    assert!(
        normalize_preprocessed_text(
            "int a __attribute__((mode(QI))), b;",
            "mixed.i",
            LangMode::C11,
            TARGET
        )
        .unwrap_err()
        .contains("multiple declarators")
    );
}

#[test]
fn module_asm_does_not_extract_symver_inside_a_quoted_string() {
    let n = norm(
        r#"asm(".ascii \"x; .symver not_a_symbol,alias@VER; y\"\n.symver foo,foo@V1\n");"#,
        LangMode::C11,
    );
    assert_eq!(
        n.top_level_asms,
        [".ascii \"x; .symver not_a_symbol,alias@VER; y\"\n"]
    );
    assert!(text(&n).contains("foo@V1"));
    assert!(!text(&n).contains("not_a_symbol"));
}

#[test]
fn iso_trigraphs_precede_splices_without_changing_physical_header_identity() {
    let mut cfg = PreprocConfig::new(TARGET, LangMode::C11)
        .with_nostdlibinc()
        .add_isystem("/headers");
    cfg.gnu_extensions = false;
    let pp = Preprocessor::with_new_cache(cfg);
    pp.cache()
        .insert_virtual_file("/headers/once.h", b"??=pragma once\nint joined??/\nName;\n");
    let input = "??=include <once.h>\n??=include <once.h>\nint a??(4??);\n";
    let stream = pp
        .preprocess_tokens_str(input, Path::new("input.c"))
        .unwrap();
    assert_eq!(stream.includes.len(), 1);
    assert_eq!(pp.cache().stats().pragma_once_skips, 1);
    let n = stream
        .into_normalized_buffer(LangMode::C11, TARGET)
        .unwrap();
    assert_eq!(text(&n), "int joinedName;\nint a[4];\n");
    assert_eq!(n.source_map.lookup(4, 10).unwrap().1, "/headers/once.h");
    for (lang, gnu) in [(LangMode::C23, false), (LangMode::C11, true)] {
        let mut cfg = PreprocConfig::new(TARGET, lang).with_nostdlibinc();
        cfg.gnu_extensions = gnu;
        let pp = Preprocessor::with_new_cache(cfg);
        assert_eq!(
            pp.preprocess_str("\"??!\"", Path::new("mode.c"))
                .unwrap()
                .text,
            "\"??!\"\n"
        );
    }
}

#[test]
fn translated_units_keep_physical_columns_even_on_a_header_cache_hit() {
    let mut cfg = PreprocConfig::new(TARGET, LangMode::C11).with_nostdlibinc();
    cfg.gnu_extensions = false;
    let pp = Preprocessor::with_new_cache(cfg);
    for braces in ["{", "??<", "{"] {
        let src = format!("#line 77 \"virtual.h\"\nint f(void){braces}return missing;}}\n");
        let col = src.lines().nth(1).unwrap().find("missing").unwrap() as u32 + 1;
        let stream = pp.preprocess_tokens_str(&src, Path::new("root.c")).unwrap();
        for n in [
            stream
                .into_normalized_buffer(LangMode::C11, TARGET)
                .unwrap(),
            norm::normalize_preprocessed_text_with_trigraphs(
                &src,
                "root.i",
                LangMode::C11,
                TARGET,
                true,
            )
            .unwrap(),
        ] {
            let off = text(&n).find("missing").unwrap();
            let (_, name, line, column) = n.source_map.lookup(off as u32, 7).unwrap();
            assert_eq!((name, line, column), ("virtual.h", 77, col));
        }
    }
    assert_eq!(pp.cache().stats().unit_cache_hits, 2);
}
