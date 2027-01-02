// SPDX-License-Identifier: MIT OR Apache-2.0
//! Short vectors, homogeneous aggregates and clean-room ACLE end to end.
mod common;

use gpucc_algebra::SequentialBackend;
use gpucc_codegen::{EmitOptions, emit_target_artifact_with_options};
use gpucc_fe::cir_fe::{FrontendLangOpts, Standard, parse_tu};
use gpucc_fe::compile_pipeline_for_target;
use gpucc_ir::mir::{AapcsSmallRet, MirType};
use gpucc_ir::{MirPipeline, TargetArch};
use gpucc_preproc::{BUILTIN_RESOURCE_DIR, LangMode, PreprocConfig, PreprocTarget, Preprocessor};
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::{fs, process::Command};

const ARM: TargetArch = TargetArch::AArch64;
const X86: TargetArch = TargetArch::X86_64;

fn compile(arch: TargetArch, src: &str) -> MirPipeline {
    compile_pipeline_for_target(&[("neon.c", src)], arch, &SequentialBackend)
        .unwrap_or_else(|e| panic!("{arch:?}: {e}"))
        .into_mir_pipeline()
}

fn header(arch: TargetArch, src: &str) -> String {
    let cfg = PreprocConfig::new(
        if arch == ARM {
            PreprocTarget::AArch64Linux
        } else {
            PreprocTarget::X86_64Linux
        },
        LangMode::C11,
    )
    .with_nostdinc(true)
    .add_isystem(BUILTIN_RESOURCE_DIR);
    let pp = Preprocessor::with_new_cache(cfg);
    let norm = pp
        .preprocess_tokens_str(src, Path::new("neon.c"))
        .unwrap()
        .into_normalized_buffer(pp.config().lang, pp.config().target)
        .unwrap();
    std::str::from_utf8(norm.as_bytes()).unwrap().to_owned()
}

fn object(arch: TargetArch, p: &MirPipeline) -> Vec<u8> {
    emit_target_artifact_with_options(
        p,
        arch,
        &EmitOptions {
            pic: true,
            ..Default::default()
        },
    )
    .unwrap()
}

fn tools(arch: TargetArch) -> Option<(PathBuf, Option<PathBuf>)> {
    if arch == ARM {
        return Some((common::native_aarch64_gcc()?, None));
    }
    if cfg!(target_arch = "x86_64") {
        return Some((common::host_tool("gcc")?, None));
    }
    let gcc = common::try_resolve_tool("x86_64-unknown-linux-gnu-gcc", "/nix/store/cmkz5gp9m4980iml79w9r7ny0bkgz2yr-x86_64-unknown-linux-gnu-gcc-wrapper-16.2.0/bin/x86_64-unknown-linux-gnu-gcc")
        .or_else(|| common::host_tool("x86_64-linux-gnu-gcc"))?;
    let qemu = common::try_resolve_tool(
        "qemu-x86_64",
        "/nix/store/hr97iapfja70q1pfyla353zbg9wli46l-qemu-user-11.1.2/bin/qemu-x86_64",
    )?;
    Some((gcc, Some(qemu)))
}

fn run(arch: TargetArch, tag: &str, obj: &[u8], driver: &str) -> Vec<u8> {
    let Some((gcc, emulator)) = tools(arch) else {
        common::skip_note(
            tag,
            "no native GCC or cross GCC + QEMU; verified MIR and ELF only",
        );
        return Vec::new();
    };
    let dir = common::scratch_dir(&format!("{tag}-{arch:?}"));
    fs::write(dir.join("neon.o"), obj).unwrap();
    fs::write(dir.join("gcc.c"), driver).unwrap();
    let result = Command::new(&gcc)
        .current_dir(&dir)
        .args(["-std=gnu11", "-O2", "gcc.c", "neon.o", "-lm", "-o", "check"])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{dir:?}: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let exe = dir.join("check");
    let result = match emulator {
        Some(qemu) => Command::new(qemu).arg(&exe).output(),
        None => Command::new(&exe).output(),
    }
    .unwrap();
    assert!(
        result.status.success(),
        "{exe:?}: {}: {}",
        result.status,
        String::from_utf8_lossy(&result.stderr)
    );
    fs::remove_dir_all(dir).unwrap();
    result.stdout
}

const VECTORS: &str = r#"
typedef unsigned char uint8x16_t __attribute__((vector_size(16)));
typedef int int32x4_t __attribute__((vector_size(16)));
typedef float float32x4_t __attribute__((vector_size(16)));
typedef unsigned char uint8x8_t __attribute__((__vector_size__(8)));
typedef short int16x4_t __attribute__((vector_size(8)));
typedef float float32x2_t __attribute__((vector_size(8)));
typedef struct { uint8x16_t val[2]; } uint8x16x2_t;
typedef struct { int32x4_t val[3]; } int32x4x3_t;
typedef struct { float32x4_t val[4]; } float32x4x4_t;
typedef struct { uint8x8_t val[2]; } uint8x8x2_t;
typedef struct { int16x4_t val[3]; } int16x4x3_t;
typedef struct { float32x2_t val[4]; } float32x2x4_t;
"#;

const WRAPPERS: &str = r#"
typedef struct { uint8x16_t val[1]; } Single;
typedef struct { Single inner; } Nested;
typedef struct { float32x4_t a, b, c; } Triple;
typedef struct { uint8x8_t val[1]; } SingleD;
// Short vectors of equal width have one ABI base type even if their lane types differ.
typedef struct { Single a; int32x4_t b[2]; float32x4_t c; } MixedQ;
typedef struct { SingleD a; float32x2_t b; int16x4_t c; } MixedD;
typedef union { uint8x16x2_t a; float32x4_t b; } Overlay;
// Record alignment can exceed the vector width without adding tail padding.
typedef struct __attribute__((aligned(16))) { uint8x8_t a, b; } AlignedD;
typedef struct __attribute__((aligned(32))) { uint8x16_t a, b; } AlignedQ;
"#;

// The two directions use separate entry points and compare every byte against
// a scalar oracle. Leading doubles force both exact fits and partial NSRN
// exhaustion. A ninth double leaves an 8-byte stack hole before Q tuples.
fn interop(arch: TargetArch) {
    let mut src = format!("{VECTORS}{WRAPPERS}");
    let mut gcc = if arch == ARM {
        String::from("#include <arm_neon.h>\n")
    } else {
        VECTORS.to_owned()
    };
    gcc.push_str(WRAPPERS);
    // C callers can ignore the return register of a memory result. Name
    // the same machine entry points with their lowered signatures to check
    // the required SysV %rdi -> %rax copy for both a Q pair and a D triple.
    if arch == X86 {
        gcc.push_str(
            r#"
            extern uint8x16x2_t *sret_q(uint8x16x2_t *, uint8x16x2_t, double, int) __asm__("gpu4");
            extern int16x4x3_t *sret_d(int16x4x3_t *, int16x4x3_t, double, int) __asm__("gpu11");
        "#,
        );
    }
    let mut main = String::from("int main(void) {\n");
    if arch == X86 {
        main.push_str(
            r#"
            uint8x16x2_t q, q0 = {0};
            int16x4x3_t d, d0 = {0};
            if (sret_q(&q, q0, 81.25, 41) != &q || q.val[1][15] != 72) return 200;
            if (sret_d(&d, d0, 81.25, 41) != &d || ((unsigned char *)&d)[23] != 64) return 201;
        "#,
        );
    }
    let mut cases = vec![
        ("Single", 0),
        ("Nested", 0),
        ("Triple", 0),
        ("SingleD", 0),
        ("uint8x16x2_t", 0),
        ("int32x4x3_t", 0),
        ("float32x4x4_t", 0),
        ("uint8x8_t", 0),
        ("int16x4_t", 0),
        ("float32x2_t", 0),
        ("uint8x8x2_t", 0),
        ("int16x4x3_t", 0),
        ("float32x2x4_t", 0),
        ("uint8x16x2_t", 7),
        ("int32x4x3_t", 6),
        ("float32x4x4_t", 5),
        ("uint8x8x2_t", 7),
        ("int16x4x3_t", 6),
        ("float32x2x4_t", 5),
        ("uint8x16x2_t", 6),
        ("int32x4x3_t", 5),
        ("float32x4x4_t", 4),
        ("uint8x8_t", 8),
        ("int16x4_t", 8),
        ("float32x2_t", 8),
        ("uint8x16x2_t", 9),
        ("int32x4x3_t", 9),
        ("float32x4x4_t", 9),
        ("float32x2x4_t", 6),
        ("float32x4x4_t", 6),
        ("Nested", 9),
        ("SingleD", 9),
        ("uint8x8x2_t", 6),
        ("int16x4x3_t", 5),
        ("float32x2x4_t", 4),
        ("MixedQ", 0),
        ("MixedQ", 7),
        ("MixedD", 0),
        ("MixedD", 7),
        ("MixedD", 9),
        ("Overlay", 0),
        ("Overlay", 9),
        ("AlignedD", 0),
        ("AlignedD", 9),
    ];
    if arch == ARM {
        cases.extend([("AlignedQ", 0), ("AlignedQ", 7), ("AlignedQ", 9)]);
    }
    for (i, &(ty, fp)) in cases.iter().enumerate() {
        let mut params = String::new();
        let mut args = String::new();
        let mut checks = String::new();
        for j in 0..fp {
            write!(params, "double p{j}, ").unwrap();
            write!(args, "{j}.5, ").unwrap();
            write!(checks, "p{j} != {j}.5 || ").unwrap();
        }
        let body = format!(
            r#"({params}{ty} a, double tail, int k) {{
            unsigned char *p = (unsigned char *)&a;
            if ({checks}tail != 81.25 || k != 41) k = 99;
            for (unsigned j = 0; j < sizeof(a); ++j) p[j] ^= k + j;
            return a;
        }}"#
        );
        let sig = format!("({params}{ty} a, double tail, int k)");
        writeln!(src, r#"
            {ty} gpu{i}{body}
            extern {ty} gcc{i}{sig};
            typedef {ty} (*Fn{i}){sig};
            void direct{i}({ty} *out, const {ty} *in) {{ *out = gcc{i}({args}*in, 81.25, 41); }}
            void indirect{i}({ty} *out, const {ty} *in, Fn{i} fn) {{ *out = fn({args}*in, 81.25, 41); }}
        "#).unwrap();
        writeln!(
            gcc,
            r#"
            {ty} gcc{i}{body}
            extern {ty} gpu{i}{sig};
            typedef {ty} (*Fn{i}){sig};
            extern void direct{i}({ty} *, const {ty} *);
            extern void indirect{i}({ty} *, const {ty} *, Fn{i});
        "#
        )
        .unwrap();
        writeln!(
            main,
            r#"{{
            {ty} a, b, c, d;
            unsigned char *p = (unsigned char *)&a;
            for (unsigned j = 0; j < sizeof(a); ++j) p[j] = (unsigned char)(j * 79 + {i});
            b = gpu{i}({args}a, 81.25, 41);
            direct{i}(&c, &a);
            indirect{i}(&d, &a, gcc{i});
            for (unsigned j = 0; j < sizeof(a); ++j) {{
                unsigned char want = (unsigned char)(j * 79 + {i}) ^ (41 + j);
                if (((unsigned char *)&b)[j] != want) return {i}*3 + 1;
                if (((unsigned char *)&c)[j] != want) return {i}*3 + 2;
                if (((unsigned char *)&d)[j] != want) return {i}*3 + 3;
            }}
        }}"#
        )
        .unwrap();
    }
    gcc.push_str(&main);
    gcc.push_str("return 0; }\n");
    let p = compile(arch, &src);
    let find = |name: &str| p.mir.funcs.iter().find(|f| f.name == name).unwrap();
    assert_eq!(find("gpu1").ret_ty, MirType::V128);
    assert_eq!(find("gpu7").ret_ty, MirType::F64);
    let desc = find("gpu10").ret_struct_desc.unwrap();
    assert_eq!(desc.aapcs, AapcsSmallRet::HfaF64(2));
    assert!(desc.sysv_eb0_sse && desc.sysv_eb1_sse);
    for (i, (ty, _)) in cases.iter().enumerate() {
        let name = format!("gpu{i}");
        let func = find(&name);
        let memory = arch == X86
            && matches!(
                *ty,
                "Triple"
                    | "uint8x16x2_t"
                    | "int32x4x3_t"
                    | "float32x4x4_t"
                    | "int16x4x3_t"
                    | "float32x2x4_t"
                    | "MixedQ"
                    | "MixedD"
                    | "Overlay"
            );
        assert_eq!(func.has_sret, memory, "{name}: {ty}");
        if memory {
            assert_eq!(func.param_tys[0], MirType::Ptr);
            assert_eq!(func.ret_ty, MirType::Ptr);
        }
    }
    if arch == ARM {
        assert_eq!(find("gpu14").param_tys[6..11], [MirType::V128; 5]);
        assert_eq!(find("gpu18").param_tys[5..8], [MirType::V128; 3]);
        assert_eq!(find("gpu18").param_tys[8..12], [MirType::F64; 4]);
        assert_eq!(find("gpu6").ret_ty, MirType::Void);
    } else {
        assert_eq!(find("gpu6").param_struct_layouts[1], Some((64, 16)));
    }
    run(arch, "hva", &object(arch, &p), &gcc);
}

#[test]
fn aapcs64_gcc_both_directions() {
    interop(ARM);
}

#[test]
fn sysv_gcc_both_directions() {
    interop(X86);
}

#[test]
fn odd_stack_word_before_q_tuple() {
    // Don't return an aggregate: a hidden SysV %rdi would put *two* ints on
    // the stack, obscuring the alignment hole after stack_word. On AAPCS64
    // leave only v7 available for a two-register HVA followed by a double.
    for arch in [ARM, X86] {
        let (extra, values, check) = if arch == ARM {
            (
                "int g, int h, double p0, double p1, double p2, double p3, double p4, double p5, double p6, ",
                "7,8,0.5,1.5,2.5,3.5,4.5,5.5,6.5,",
                "if (g+h != 15 || p0+p1+p2+p3+p4+p5+p6 != 24.5) return 4;",
            )
        } else {
            ("", "", "")
        };
        let sig = format!(
            "(int a, int b, int c, int d, int e, int f, {extra}int stack_word, uint8x16x2_t tup, double tail, int end)"
        );
        let args = format!("(1,2,3,4,5,6,{values}101,*x,7.25,202)");
        let body = format!(
            r#"{sig} {{
            {check}
            if (a+b+c+d+e+f != 21 || stack_word != 101) return 1;
            if (tail != 7.25 || end != 202) return 2;
            const unsigned char *p = (const unsigned char *)&tup;
            for (int i=0; i<32; ++i) if (p[i] != 3*i+1) return 3;
            return 0;
        }}"#
        );
        let shared = format!("{VECTORS} typedef int (*Fn){sig};");
        let src = format!(
            r#"{shared}
            int receive{body}
            extern int other{sig};
            int send(uint8x16x2_t *x, Fn fn) {{ return other{args} + 8*fn{args}; }}
        "#
        );
        let driver = format!(
            r#"{shared}
            int other{body}
            extern int receive{sig};
            extern int send(uint8x16x2_t *, Fn);
            int main(void) {{
                uint8x16x2_t t, *x = &t;
                for (int i=0; i<32; ++i) ((unsigned char *)x)[i] = 3*i+1;
                int error = receive{args};
                return error ? 64+error : send(x,other);
            }}
        "#
        );
        let p = compile(arch, &src);
        let receive = p.mir.funcs.iter().find(|f| f.name == "receive").unwrap();
        assert!(!receive.has_sret);
        if arch == X86 {
            assert_eq!(receive.param_struct_layouts[7], Some((32, 16)));
        } else {
            assert_eq!(receive.param_tys[16..19], [MirType::V128; 3]);
        }
        run(arch, "odd-stack-q", &object(arch, &p), &driver);
    }
}

#[test]
fn layout_and_arithmetic() {
    let src = r#"
        #include <arm_neon.h>
        typedef struct { char prefix; uint8x8_t arr[2]; char suffix; } Guard;
        typedef struct { uint8x8_t a, b; } Pair;
        static const uint8x8_t bytes = {1,2,3,4,5,6,7,8};
        uint8x8_t globals[2] = { {1,2,3,4,5,6,7,8}, {99,88,77,66,55,44,33,22} };
        static int reads;
        static uint8x8_t read_vec(uint8x8_t x) { ++reads; return x; }
        uint8x8x3_t zero_tuple = {0};
        float32x2_t coeff = (float32x2_t){1.25f, -0.5f};
        int check(void) {
            Guard g;
            if (sizeof(uint8x8_t) != 8 || sizeof(uint8x8_t[3]) != 24) return 14;
            if (sizeof(Pair) != 16 || __builtin_offsetof(Pair, b) != 8) return 15;
            uint8x8_t *p = globals;
            if ((char *)(p+1) - (char *)p != 8 || (*(p+1))[7] != 22) return 16;
            if (bytes[0] != 1 || bytes[7] != 8) return 17;
            if (sizeof(Guard) != 32 || sizeof(g.arr) != 16 || _Alignof(uint8x8_t) != 8) return 1;
            if (__builtin_offsetof(Guard, arr) != 8 || __builtin_offsetof(Guard, suffix) != 24) return 8;
            g.prefix = 37; g.suffix = 19;
            g.arr[1] = (uint8x8_t){4,3,2,1,9,8,7,6};
            g.arr[0] = globals[0];
            uint8x8_t a = g.arr[0];
            uint8x8_t b = g.arr[1];
            uint8x8_t q = a / b;
            uint8x8_t r = read_vec(a) % read_vec(b);
            if (reads != 2 || zero_tuple.val[2][7] != 0) return 12;
            uint8x8_t m = (uint8x8_t)(a < b);
            for (int i=0; i<8; ++i) {
                if (q[i] != a[i]/b[i] || r[i] != a[i]%b[i]) return 2;
                if (m[i] != (a[i] < b[i] ? 255 : 0)) return 3;
            }
            if (b[0] != 4 || b[7] != 6 || g.suffix != 19 || g.prefix != 37) return 4;
            if (globals[1][0] != 99 || globals[1][7] != 22) return 5;
            int16x4_t h = {-9, 300, -30, 0};
            int16x4_t v = -((h + 2) * 3) >> 1;
            if (v[0] != 10 || v[1] != -453 || v[2] != 42 || v[3] != -3) return 6;
            float32x2_t f = coeff;
            f = f * f + 2.0f;
            if (f[0] != 3.5625f || f[1] != 2.25f) return 7;
            if (vaddv_u8(a) != 36 || vmaxv_u8(a) != 8 || vminv_u8(a) != 1) return 9;
            uint8_t lane = 0;
            vst1_lane_u8(&lane, a, 5);
            if (lane != 6) return 10;
            uint8x8_t t = vext_u8(a,b,5);
            if (t[0] != 6 || t[3] != 4 || t[7] != 9) return 11;
            int16x4_t divisors = {-3, -5, 7, 5};
            int16x4_t mod = h % divisors;
            if (mod[0] || mod[1] || mod[2] != -2 || mod[3]) return 13;
            return 0;
        }
    "#;
    for arch in [ARM, X86] {
        let p = compile(arch, &header(arch, src));
        let obj = object(arch, &p);
        let elf = common::parse_elf64(&obj);
        let sym = elf.symbols.iter().find(|s| s.name == "bytes").unwrap();
        assert_eq!(sym.size, 8);
        let start = elf.sections[sym.shndx as usize].offset + sym.value as usize;
        assert_eq!(obj[start..start + 8], [1, 2, 3, 4, 5, 6, 7, 8]);
        run(
            arch,
            "dvec",
            &obj,
            "extern int check(void); int main(void) { return check(); }",
        );
    }
}

#[test]
fn d_integer_division_and_remainder() {
    // Both backends divide all physical Q lanes. Loading the denominator
    // from an eight-byte D leaves no valid denominators in the high half.
    let mut src = String::new();
    let mut gcc = String::new();
    let mut main = String::from("int main(void) {\n");
    for (index, elem) in [
        "signed char",
        "unsigned char",
        "short",
        "unsigned short",
        "int",
        "unsigned",
        "long",
        "unsigned long",
    ]
    .into_iter()
    .enumerate()
    {
        let ty = format!("D{index}");
        let decl = format!("typedef {elem} {ty} __attribute__((__vector_size__(8)));\n");
        let signature = format!("void divmod{index}({ty} *out, {ty} a, const {ty} *b)");
        writeln!(
            src,
            "{decl}{signature} {{ out[0] = a / *b; out[1] = a % *b; }}"
        )
        .unwrap();
        writeln!(gcc, "{decl}extern {signature};").unwrap();
        writeln!(
            main,
            r#"
            for (int seed = 0; seed < 128; ++seed) {{
                {ty} a, b, out[2];
                for (int i = 0; i < 8; ++i) {{
                    ((unsigned char *)&a)[i] = 73*seed + 29*i;
                    ((unsigned char *)&b)[i] = 17*seed - 53*i;
                }}
                for (int j = 0; j < 8/sizeof({elem}); ++j) {{
                    // Exclude zero and signed MIN/-1 overflow in the *real* lanes.
                    if (b[j] == 0 || b[j] == ({elem})-1) b[j] = 3;
                }}
                divmod{index}(out, a, &b);
                for (int j = 0; j < 8/sizeof({elem}); ++j) {{
                    if (out[0][j] != a[j]/b[j]) return {index}*2 + 1;
                    if (out[1][j] != a[j]%b[j]) return {index}*2 + 2;
                }}
            }}"#
        )
        .unwrap();
    }
    gcc.push_str(&main);
    gcc.push_str("return 0; }\n");
    for arch in [ARM, X86] {
        let p = compile(arch, &src);
        run(arch, "d-divmod", &object(arch, &p), &gcc);
    }
}

#[test]
fn unsupported_aggregates_and_widths() {
    for arch in [ARM, X86] {
        // Distinguish rejection at an ABI boundary from a failed parse or
        // a wrong memory layout. Both record types remain usable in memory.
        let src = format!(
            r#"{VECTORS}
            typedef struct __attribute__((aligned(32))) {{ float32x4_t a; }} Padded;
            typedef struct __attribute__((packed)) {{ uint8x16_t a; }} Packed;
            int size(void) {{return sizeof(Padded) + sizeof(Packed);}}
        "#
        );
        let layout = format!("{src} Padded padded; Packed packed;");
        let parsed = gpucc_algebra::cpu_parse_tu(layout.as_bytes());
        let cir = parse_tu(
            parsed.as_view(layout.as_bytes()),
            FrontendLangOpts::c(arch, Standard::Gnu11),
        )
        .unwrap();
        let mir = cir.lower(&SequentialBackend).unwrap().mir;
        for (name, size, align) in [("Padded", 32, 32), ("Packed", 16, 1)] {
            let global = mir
                .globals
                .iter()
                .find(|v| v.name == name.to_lowercase())
                .unwrap();
            assert_eq!((global.size, global.align), (size, align));
            let boundary = format!("{src} {name} pass({name} value) {{ return value; }}");
            assert!(
                compile_pipeline_for_target(&[("pass.c", &boundary)], arch, &SequentialBackend)
                    .is_err()
            );
        }
        for bad in [
            "typedef struct { int a; uint8x16_t v; } T; T f(T x) {return x;}",
            "typedef struct { uint8x16_t val[5]; } T; T f(T x) {return x;}",
            "typedef struct { uint8x8_t d; double f; } T; T f(T x) {return x;}",
            "typedef struct { long double ld; } T; T f(T x) {return x;}",
            "typedef struct { long double ld; int32x4_t a; } T; T f(T x) {return x;}",
            "typedef struct { uint8x8_t val[5]; } T; T f(T x) {return x;}",
            "typedef struct __attribute__((packed)) { uint8x16_t a; } T; T f(T x) {return x;}",
            "typedef struct __attribute__((aligned(32))) { float32x4_t a; } T; T f(T x) {return x;}",
            "typedef struct __attribute__((aligned(16))) { uint8x8_t a; } T; T f(T x) {return x;}",
            "uint8x16_t f(uint8x8_t d) {return (uint8x16_t)d;}",
            "int f(uint8x8_t d) {return d[8];}",
            "uint8x8_t f(uint8x8_t d) {return vreinterpret_u8_u8(d);}",
            "typedef struct { uint8x16_t val[5]; } T; extern T make(void); void f(void) { make(); }",
            "uint8x8_t a = {1,2,3,4,5,6,7,8,9};",
            "typedef struct __attribute__((packed)) { uint8x8_t a; } T; T f(T a) {return a;}",
            "typedef struct { uint8x8_t a; uint8x16_t b; } T; T f(T a) {return a;}",
            "typedef struct { uint8x8_t a; } S; typedef struct { S a; char b; } T; T f(T a) {return a;}",
            "uint8x8_t f(uint8x8_t d) {return __gpucc_v128_set_lane(d, 5, 8);}",
        ] {
            let src = format!("{VECTORS}{bad}");
            assert!(
                compile_pipeline_for_target(&[("bad.c", &src)], arch, &SequentialBackend).is_err(),
                "{arch:?}: {bad}"
            );
        }
    }
}

#[test]
fn d_immediates_use_logical_lane_count() {
    for arch in [ARM, X86] {
        let src = header(
            arch,
            "#include <arm_neon.h>\nint f(uint8x8_t a, int n) { return vget_lane_u8(vext_u8(a,a,ext_idx),get_idx); }",
        );
        for (ext, get, valid) in [
            ("7", "7", true),
            ("7", "8", false),
            ("8", "7", false),
            ("-1", "7", false),
            ("n", "7", false),
        ] {
            let candidate = src.replace("ext_idx", ext).replace("get_idx", get);
            let result =
                compile_pipeline_for_target(&[("imm.c", &candidate)], arch, &SequentialBackend);
            assert_eq!(
                result.is_ok(),
                valid,
                "{arch:?}: ext={ext}, get={get}: {:?}",
                result.err()
            );
        }
    }
}

#[test]
fn carotene_resize_edge_pipeline() {
    // Fixed-point interpolation of adjacent samples followed by a signed
    // high-pass residual, clamping, two-channel interleave and a byte LUT.
    let kernel = r#"
#include <arm_neon.h>
static inline uint8x8_t residual(uint8x8_t a, uint8x8_t b, uint8x8_t c) {
    int16x8_t x = vreinterpretq_s16_u16(vmovl_u8(a));
    int16x8_t y = vreinterpretq_s16_u16(vmovl_u8(b));
    int16x8_t z = vreinterpretq_s16_u16(vmovl_u8(c));
    int32x4_t lo = vmlal_s16(vdupq_n_s32(514), vget_low_s16(x), vdup_n_s16(3));
    int32x4_t hi = vmlal_s16(vdupq_n_s32(514), vget_high_s16(x), vdup_n_s16(3));
    int16x8_t t = vcombine_s16(vmovn_s32(lo), vmovn_s32(hi));
    t = vsubq_s16(vaddq_s16(t, y), vshlq_n_s16(z, 2));
    return vqshrun_n_s16(t, 2);
}
void resize_edge(unsigned char *dst, const unsigned char *src, const unsigned char *prev,
                 const unsigned char *map) {
    uint8x16x2_t rows = vld2q_u8(src);
    uint8x8_t lo = residual(vget_low_u8(rows.val[0]), vget_low_u8(rows.val[1]), vld1_u8(prev));
    uint8x8_t hi = residual(vget_high_u8(rows.val[0]), vget_high_u8(rows.val[1]), vld1_u8(prev + 8));
    uint8x16x2_t pair = vzipq_u8(vcombine_u8(lo, hi), rows.val[1]);
    for (int i = 0; i < 2; ++i) {
        uint8x8x2_t table;
        table.val[0] = vget_low_u8(pair.val[i]);
        table.val[1] = vget_high_u8(pair.val[i]);
        vst1_u8(dst + 16*i, vtbl2_u8(table, vld1_u8(map)));
        vst1_u8(dst + 16*i + 8, vtbl2_u8(table, vld1_u8(map + 8)));
    }
}
"#;
    let driver = r#"
extern void resize_edge(unsigned char *, const unsigned char *, const unsigned char *, const unsigned char *);
int main(void) {
    unsigned char src[32], prev[16], out[34], ref[32];
    const unsigned char map[16] = {15, 0, 13, 4, 10, 7, 8, 3, 2, 12, 1, 6, 14, 11, 9, 5};
    for (int seed = 0; seed < 67; ++seed) {
        for (int j = 0; j < 32; ++j) src[j] = j*17 + seed*31;
        for (int j = 0; j < 16; ++j) {
            prev[j] = j*71 + seed*5;
            int t = (514 + 3*src[2*j] + src[2*j+1] - 4*prev[j]) >> 2;
            ref[2*j] = t < 0 ? 0 : t > 255 ? 255 : t;
            ref[2*j+1] = src[2*j+1];
        }
        out[0] = 0x5a; out[33] = 0xa5;
        resize_edge(out+1, src, prev, map);
        if (out[0] != 0x5a || out[33] != 0xa5) return 90;
        for (int j = 0; j < 32; ++j)
            if (out[1+j] != ref[(j&16) + map[j&15]]) return j+1;
    }
    return 0;
}
"#;
    for arch in [ARM, X86] {
        let p = compile(arch, &header(arch, kernel));
        run(arch, "carotene", &object(arch, &p), driver);
    }
}

/// Compare every byte, rather than reducing each result to a checksum. The
/// same expressions go through gcc's own arm_neon.h in a separate TU.
#[test]
fn d_intrinsics_vs_native_acle() {
    let mut body = String::new();
    let mut cases = Vec::new();
    let mut emit = |expr: String| {
        let offset = cases.len() * 16;
        writeln!(
            body,
            "{{ __typeof__({expr}) r = {expr}; __builtin_memcpy(out + {offset}, &r, sizeof(r)); }}"
        )
        .unwrap();
        cases.push(expr);
    };
    for bits in [8, 16, 32, 64] {
        for sign in ["s", "u"] {
            let s = format!("{sign}{bits}");
            let t = if sign == "s" { "int" } else { "uint" };
            let load = |n| format!("vld1_{s}((const {t}{bits}_t *)(src + {n}))");
            let (a, b, c) = (load(0), load(8), load(16));
            let cnt = format!("vld1_s{bits}((const int{bits}_t *)(src + 24))");
            for op in [
                "vadd", "vsub", "vqadd", "vqsub", "vand", "vorr", "veor", "vbic", "vorn", "vceq",
                "vcgt", "vcge", "vclt", "vcle", "vtst",
            ] {
                emit(format!("{op}_{s}({a},{b})"));
            }
            emit(format!("vshl_{s}({a},{cnt})"));
            emit(format!("vshl_n_{s}({a},3)"));
            emit(format!("vqshl_n_{s}({a},5)"));
            emit(format!("vshr_n_{s}({a},{bits})"));
            emit(format!("vrshr_n_{s}({b},{bits})"));
            emit(format!("vsra_n_{s}({c},{a},4)"));
            emit(format!("vext_{s}({a},{b},{})", 64 / bits - 1));
            emit(format!("vcombine_{s}({a},{b})"));
            for half in ["low", "high"] {
                emit(format!(
                    "vget_{half}_{s}(vld1q_{s}((const {t}{bits}_t *)src))"
                ));
            }
            emit(format!("vdup_lane_{s}({a},{})", 64 / bits - 1));
            emit(format!("vdupq_lane_{s}({b},0)"));
            emit(format!(
                "vset_lane_{s}(vget_lane_{s}({b},0),{a},{})",
                64 / bits - 1
            ));
            emit(format!(
                "vld1_lane_{s}((const {t}{bits}_t *)src,{b},{})",
                64 / bits - 1
            ));
            emit(format!("vcreate_{s}(0x8090abcdef123456UL)"));
            if sign == "s" {
                emit(format!("vqshlu_n_{s}({a},1)"));
                emit(format!("vabs_{s}({a})"));
                emit(format!("vneg_{s}({a})"));
            }
            if bits < 64 {
                for op in [
                    "vhadd", "vrhadd", "vabd", "vmin", "vmax", "vmul", "vpadd", "vpmin", "vpmax",
                    "vaddl", "vsubl", "vmull", "vabdl",
                ] {
                    emit(format!("{op}_{s}({a},{b})"));
                }
                for op in ["vaba", "vmla", "vmls"] {
                    emit(format!("{op}_{s}({c},{a},{b})"));
                }
                for op in ["vzip", "vuzp", "vtrn"] {
                    // Store both tuple members.
                    emit(format!("{op}_{s}({a},{b})"));
                }
                for op in ["vaddv", "vminv", "vmaxv"] {
                    emit(format!("{op}_{s}({a})"));
                }
                emit(format!("vrev64_{s}({a})"));
                emit(format!("vpaddl_{s}({a})"));
                emit(format!("vmovl_{s}({a})"));
                emit(format!("vshll_n_{s}({a},5)"));
                let wide = bits * 2;
                let w = format!("vld1q_{sign}{wide}((const {t}{wide}_t *)(src + 32))");
                for op in ["vmlal", "vmlsl", "vabal"] {
                    emit(format!("{op}_{s}({w},{a},{b})"));
                }
                for op in ["vaddw", "vsubw"] {
                    emit(format!("{op}_{s}({w},{a})"));
                }
                for op in ["vmovn", "vqmovn"] {
                    emit(format!("{op}_{sign}{wide}({w})"));
                }
                for op in ["vshrn_n", "vrshrn_n", "vqshrn_n", "vqrshrn_n"] {
                    emit(format!("{op}_{sign}{wide}({w},{bits})"));
                }
                // A full narrowing-width shift alone would not force saturation.
                emit(format!("vqshrn_n_{sign}{wide}({w},1)"));
                if sign == "s" {
                    emit(format!("vqmovun_s{wide}({w})"));
                    emit(format!("vqshrun_n_s{wide}({w},1)"));
                    emit(format!("vqrshrun_n_s{wide}({w},{bits})"));
                }
            }
        }
    }
    for (s, t, last) in [
        ("p8", "poly8_t", 7),
        ("p16", "poly16_t", 3),
        ("f32", "float", 1),
        ("f64", "double", 0),
    ] {
        let a = format!("vld1_{s}((const {t} *)src)");
        let b = format!("vld1_{s}((const {t} *)(src+8))");
        let q = match s {
            "p8" => "(poly8x16_t)vld1q_u8(src)".to_string(),
            "p16" => "(poly16x8_t)vld1q_u8(src)".to_string(),
            _ => format!("vld1q_{s}((const {t} *)src)"),
        };
        emit(format!("vext_{s}({a},{b},{last})"));
        emit(format!("vcombine_{s}({a},{b})"));
        emit(format!("vget_low_{s}({q})"));
        emit(format!("vget_high_{s}({q})"));
    }
    for k in 1..=4 {
        emit(format!(
            "vtbl{k}_p8(vld{k}_p8((const poly8_t *)src),vld1_u8(src+24))"
        ));
        emit(format!(
            "vtbx{k}_p8(vld1_p8((const poly8_t *)src),vld{k}_p8((const poly8_t *)src),vld1_u8(src+24))"
        ));
        emit(format!("vtbl{k}_u8(vld{k}_u8(src),vld1_u8(src+24))"));
        emit(format!(
            "vtbx{k}_u8(vld1_u8(src+16),vld{k}_u8(src),vld1_u8(src+24))"
        ));
        emit(format!(
            "vtbl{k}_s8(vld{k}_s8((const int8_t *)src),vld1_s8((const int8_t *)(src+24)))"
        ));
        emit(format!(
            "vtbx{k}_s8(vld1_s8((const int8_t *)src),vld{k}_s8((const int8_t *)src),vld1_s8((const int8_t *)(src+24)))"
        ));
    }
    for expr in [
        "vreinterpret_u8_f64(vreinterpret_f64_u8(vld1_u8(src)))",
        "vrev16_p8(vld1_p8((const poly8_t *)src))",
        "vrev64_p8(vld1_p8((const poly8_t *)src))",
        "vrev64_p16(vld1_p16((const poly16_t *)src))",
        "vrev32_p16(vld1_p16((const poly16_t *)src))",
        "vrev64_f32(vld1_f32((const float *)src))",
        "vdiv_f32(vdup_n_f32(5.25f),vdup_n_f32(1.5f))",
        "vcombine_f64(vdup_n_f64(-3.5),vdup_n_f64(4.75))",
        "vdup_lane_f32(vld1_f32((const float *)src),1)",
        "vpadd_f32(vdup_n_f32(1.25f),vdup_n_f32(-2.5f))",
        "vfma_f32(vdup_n_f32(1.0f),vdup_n_f32(2.0f),vdup_n_f32(3.0f))",
        "vfms_f32(vdup_n_f32(1.0f),vdup_n_f32(2.0f),vdup_n_f32(3.0f))",
        "vcvt_s32_f32(vld1_f32((const float *)src))",
        "vcvt_u32_f32(vld1_f32((const float *)src))",
        "vcvt_f32_s32(vld1_s32((const int32_t *)src))",
        "vcvt_f32_u32(vld1_u32((const uint32_t *)src))",
        "vbsl_u8(vld1_u8(src+16),vld1_u8(src),vld1_u8(src+8))",
        "vpadal_s16(vld1_s32((const int32_t *)src),vld1_s16((const int16_t *)(src+8)))",
        "vmlal_n_s16(vld1q_s32((const int32_t *)src),vld1_s16((const int16_t *)(src+8)),-17)",
        "vmlsl_n_u32(vld1q_u64((const uint64_t *)src),vld1_u32((const uint32_t *)(src+8)),173u)",
        "vmull_n_u16(vld1_u16((const uint16_t *)src),65531)",
        "vmul_n_s16(vld1_s16((const int16_t *)src),-117)",
        "vmov_n_u64(0x123456789abcdef0UL)",
        "vld1_dup_u16((const uint16_t *)src)",
        "vrev32_u8(vld1_u8(src))",
        "vmvn_s8(vld1_s8((const int8_t *)src))",
    ] {
        emit(expr.to_owned());
    }
    assert_eq!(cases.len(), 555);
    // Preserve the 100 original seeds and add table-index and saturation boundaries.
    let seeds = 156;
    let signature = "(unsigned char *out, const unsigned char *src)";
    let candidate = format!("#include <arm_neon.h>\nvoid check{signature} {{\n{body}}}\n");
    let p = compile(ARM, &header(ARM, &candidate));
    // Exercise the portable MIR path as well as the native implementation.
    let x86 = compile(X86, &header(X86, &candidate));
    let names = cases
        .iter()
        .map(|expr| format!("\"{expr}\""))
        .collect::<Vec<_>>()
        .join(",");
    let gcc = format!(
        r#"
#include <stdio.h>
extern void check{signature};
#ifdef __aarch64__
#include <arm_neon.h>
static void reference{signature} {{ {body} }}
#endif
int main(void) {{
    static const char *names[] = {{ {names} }};
    _Alignas(16) unsigned char src[48];
    _Alignas(16) unsigned char actual[{n}*16] = {{0}}, expected[{n}*16] = {{0}};
    for (int seed = 0; seed < {seeds}; ++seed) {{
        for (int i = 0; i < 48; ++i) {{
            src[i] = seed < 4 ? (unsigned char[]){{0,255,127,128}}[seed] : (i*37 + seed*83) ^ (i*seed);
        }}
        if (seed == 4) {{
            for (int i = 0; i < 48; ++i) src[i] = (i&1) ? 0x80 : 0;
        }}
        if (seed == 100 || seed == 101) {{
            for (int i = 0; i < 8; ++i) src[24+i] = seed == 100 ?
                (unsigned char[]){{0,7,8,15,16,23,24,31}}[i] :
                (unsigned char[]){{32,33,127,128,254,255,1,2}}[i];
        }}
        // Probe both sides of each narrowing limit, including the unsigned
        // limit of signed-to-unsigned saturation, before and after a shift.
        if (seed >= 102) {{
            int bits = 8 << ((seed-102)/18);
            int shift = ((seed-102)/9) % 2;
            long s = 1L << (bits-1), u = 2*s;
            for (int lane = 0; lane < 64/bits; ++lane) {{
                long value = (long[]){{-s-1,-s,-s+1,s-2,s-1,s,u-2,u-1,u}}[(seed-102+lane)%9];
                unsigned long raw = (unsigned long)value << shift;
                __builtin_memcpy(src+32+lane*(bits/4), &raw, bits/4);
            }}
        }}
        check(actual, src);
        fwrite(actual, 1, sizeof(actual), stdout);
#ifdef __aarch64__
        reference(expected, src);
        int errors = 0;
        for (int i = 0; i < {n}*16; ++i) if (actual[i] != expected[i]) {{
            fprintf(stderr, "seed %d: %s byte %d: %02x != %02x\n", seed,names[i/16],i%16,actual[i],expected[i]);
            i |= 15;
            if (++errors == 12) break;
        }}
        if (errors) return 1;
#endif
    }}
    return 0;
}}
"#,
        n = cases.len()
    );
    let arm = run(ARM, "d-acle", &object(ARM, &p), &gcc);
    let sysv = run(X86, "d-acle", &object(X86, &x86), &gcc);
    if !arm.is_empty() && !sysv.is_empty() {
        assert_eq!(arm.len(), cases.len() * 16 * seeds);
        assert_eq!(arm.len(), sysv.len());
        let mut failed = std::collections::BTreeSet::new();
        for (idx, (a, b)) in arm.iter().zip(&sysv).enumerate() {
            if a != b {
                failed.insert(&cases[idx / 16 % cases.len()]);
            }
        }
        assert!(failed.is_empty(), "different x86 results: {failed:#?}");
    }
}

#[test]
fn variadic_vector_aggregates() {
    // AAPCS64: 1 + 2 + 3 = 6 NSRN slots, then d[3] and all remaining
    // arguments on the stack (including a 16-byte-aligned Q tuple).
    // SysV: the large tuples go directly to the overflow area. After d,
    // an odd number of stack words precedes AlignedD: the AAPCS64 copy
    // uses 8-byte member alignment, not its 16-byte object alignment.
    let shared = format!("{VECTORS}{WRAPPERS}");
    let body = r#"(int marker, ...) {
        __builtin_va_list ap;
        __builtin_va_start(ap, marker);
        Nested a = __builtin_va_arg(ap, Nested);
        uint8x8x2_t b = __builtin_va_arg(ap, uint8x8x2_t);
        int32x4x3_t c = __builtin_va_arg(ap, int32x4x3_t);
        int16x4x3_t d = __builtin_va_arg(ap, int16x4x3_t);
        AlignedD pair = __builtin_va_arg(ap, AlignedD);
        uint8x16x2_t e = __builtin_va_arg(ap, uint8x16x2_t);
        uint8x8_t f = __builtin_va_arg(ap, uint8x8_t);
        double last = __builtin_va_arg(ap, double);
        __builtin_va_end(ap);
        if (a.inner.val[0][15] != 11 || b.val[1][7] != 22) return 1;
        if (c.val[2][3] != 33 || d.val[2][3] != 44 || pair.b[7] != 77) return 2;
        if (e.val[1][15] != 55 || f[7] != 66 || last != 7.25) return 3;
        return 0;
    }"#;
    let call = r#"(void) {
        Nested a = {0}; uint8x8x2_t b = {0}; int32x4x3_t c = {0};
        int16x4x3_t d = {0}; AlignedD pair = {0}; uint8x16x2_t e = {0};
        uint8x8_t f = {0,0,0,0,0,0,0,66};
        a.inner.val[0][15] = 11; b.val[1][7] = 22;
        c.val[2][3] = 33; d.val[2][3] = 44; e.val[1][15] = 55;
        pair.b[7] = 77;
        return other(1,a,b,c,d,pair,e,f,7.25);
    }"#;
    let src = format!("{shared} int receive{body} extern int other(int, ...); int send{call}");
    // GCC 16.2 at -O2 on AArch64 otherwise folds the incoming HVA
    // comparison to false (even in GCC-only code). Require the extracted
    // aggregates in memory before inspecting them. No registers or data
    // are modified by the empty asm; the candidate has no such barrier.
    let gcc_body = body.replace(
        "__builtin_va_end(ap);",
        r#"__builtin_va_end(ap);
        __asm__ volatile("" : : "m"(a), "m"(b), "m"(c), "m"(d), "m"(pair), "m"(e));"#,
    );
    let driver = format!(
        "{shared} int other{gcc_body} extern int receive(int, ...); int call{} extern int send(void); int main(void) {{ return call() + 4*send(); }}",
        call.replace("other(", "receive(")
    );
    for arch in [ARM, X86] {
        let p = compile(arch, &src);
        run(arch, "va-hva", &object(arch, &p), &driver);
    }
}

#[test]
fn abi_is_stable_when_plain_char_changes() {
    let src = format!("{VECTORS} uint8x16x2_t pass(uint8x16x2_t a) {{return a;}}");
    for arch in [ARM, X86] {
        let parsed = gpucc_algebra::cpu_parse_tu(src.as_bytes());
        let lower = |unsigned| {
            let mut opts = FrontendLangOpts::c(arch, Standard::Gnu11);
            opts.char_is_unsigned = unsigned;
            let cir = parse_tu(parsed.as_view(src.as_bytes()), opts).unwrap();
            assert_eq!(cir.types.layout_config().char_is_unsigned, unsigned);
            let mut mir = cir.lower(&SequentialBackend).unwrap().mir;
            let pass = mir.funcs.remove(0);
            assert_eq!(pass.has_sret, arch == X86);
            (pass.param_tys, pass.ret_ty)
        };
        assert_eq!(lower(true), lower(false));
    }
}

#[test]
fn interleaved_d_transfers() {
    // Compare loads and stores separately to avoid hiding bugs in inverse maps.
    // Include unaligned pointers and NaN payloads, and check both guard bytes.
    let mut kernel = String::from(
        "#include <arm_neon.h>\nvoid transfer(unsigned char *out, const unsigned char *in) {\n",
    );
    let mut driver = String::from(
        r#"
        extern void transfer(unsigned char *, const unsigned char *);
        int main(void) {
            unsigned char input[34], output[36*66];
            for (int i = 0; i < 34; ++i) input[i] = (i & 2) ? 255 : 37*i;
            for (int i = 0; i < 36*66; ++i) output[i] = 91;
            transfer(output, input+1);
    "#,
    );
    let mut case = 0;
    for (s, base, element, size) in [
        ("s8", "int8x8", "int8_t", 1),
        ("u8", "uint8x8", "uint8_t", 1),
        ("s16", "int16x4", "int16_t", 2),
        ("u16", "uint16x4", "uint16_t", 2),
        ("s32", "int32x2", "int32_t", 4),
        ("u32", "uint32x2", "uint32_t", 4),
        ("s64", "int64x1", "int64_t", 8),
        ("u64", "uint64x1", "uint64_t", 8),
        ("f32", "float32x2", "float32_t", 4),
        ("f64", "float64x1", "float64_t", 8),
        ("p8", "poly8x8", "poly8_t", 1),
        ("p16", "poly16x4", "poly16_t", 2),
    ] {
        for k in 2..=4 {
            let off = case * 66 + 1;
            writeln!(
                kernel,
                r#"{{
                {base}x{k}_t a = vld{k}_{s}((const {element} *)in);
                {base}x{k}_t b;
                __builtin_memcpy(out+{off}, &a, sizeof(a));
                __builtin_memcpy(&b, in, sizeof(b));
                vst{k}_{s}(({element} *)(out+{off}+32), b);
            }}"#
            )
            .unwrap();
            writeln!(
                driver,
                r#"{{
                unsigned char *p = output + {off};
                if (p[-1] != 91 || p[64] != 91) return 127;
                for (int j=0; j<{k}; ++j) for (int b=0; b<8; ++b) {{
                    int interleaved = ({k} * (b/{size}) + j)*{size} + b%{size};
                    if (p[j*8+b] != input[1+interleaved]) return {case}*2+1;
                    if (p[32+interleaved] != input[1+j*8+b]) return {case}*2+2;
                }}
                for (int j={k}*8; j<32; ++j) if (p[j] != 91 || p[j+32] != 91) return 126;
            }}"#
            )
            .unwrap();
            case += 1;
        }
    }
    kernel.push_str("}\n");
    driver.push_str("return 0; }\n");
    for arch in [ARM, X86] {
        let p = compile(arch, &header(arch, &kernel));
        run(arch, "d-transfers", &object(arch, &p), &driver);
    }
}
