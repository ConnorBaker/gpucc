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
