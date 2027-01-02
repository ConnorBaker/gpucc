// SPDX-License-Identifier: MIT OR Apache-2.0
//! C99 complex arithmetic/ABI and pre-MIR static inline reachability.
mod common;

use gpucc_algebra::SequentialBackend;
use gpucc_codegen::{EmitOptions, emit_target_artifact_with_options};
use gpucc_fe::{Language, NormalizeOptions, compile_pipeline_for_target};
use gpucc_ir::mir::{AapcsSmallRet, MirOp, MirType};
use gpucc_ir::{MirPipeline, TargetArch};
use gpucc_preproc::{BUILTIN_RESOURCE_DIR, LangMode, PreprocConfig, PreprocTarget, Preprocessor};
use std::{fs, path::Path, process::Command};

const TARGETS: [TargetArch; 2] = [TargetArch::AArch64, TargetArch::X86_64];

fn compile(arch: TargetArch, src: &str) -> MirPipeline {
    compile_pipeline_for_target(&[("test.c", src)], arch, &SequentialBackend)
        .unwrap_or_else(|err| panic!("{arch:?}: {err}"))
        .into_mir_pipeline()
}

fn compile_both(arch: TargetArch, src: &str) -> [MirPipeline; 2] {
    let norm = NormalizeOptions {
        language: Language::C,
        target: arch,
    }
    .normalize_text(src, "test.c")
    .unwrap();
    [compile(arch, src), compile(arch, &norm.source)]
}

fn diagnostic(arch: TargetArch, src: &str) -> String {
    compile_pipeline_for_target(&[("bad.c", src)], arch, &SequentialBackend)
        .err()
        .unwrap_or_else(|| panic!("{arch:?} accepted `{src}`"))
}

fn object(p: &MirPipeline, arch: TargetArch) -> Vec<u8> {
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

#[test]
fn arm_neon_empty_tu() {
    let cfg = PreprocConfig::new(PreprocTarget::AArch64Linux, LangMode::C11)
        .with_nostdinc(true)
        .add_isystem(BUILTIN_RESOURCE_DIR);
    let pp = Preprocessor::with_new_cache(cfg);
    let src = pp
        .preprocess_str(
            "#include <arm_neon.h>\nint main(void) { return 0; }\n",
            Path::new("empty.c"),
        )
        .unwrap()
        .text;
    assert!(src.contains("vaddq_f32"));
    let p = compile(TargetArch::AArch64, &src);
    assert_eq!(p.mir.funcs.len(), 1);
    assert_eq!(p.mir.funcs[0].name, "main");
    let elf = common::parse_elf64(&object(&p, TargetArch::AArch64));
    assert!(elf.defined_symbol("main").is_some());
    assert!(!elf.has_symbol("vaddq_f32"));
}

#[test]
fn static_inline_reachability() {
    let src = r#"
        static inline int dead(void) { return 12; }
        static inline int ignored(int used) { return 42; }
        static inline int attr_unused(void) __attribute__((unused));
        static inline int attr_unused(void) { return 18; }
        extern int unresolved(void);
        static inline int unseen(void) { return unresolved(); }
        static inline int never(void) { return unseen(); }
        static __inline__ int mutual(int n);
        static inline int cycle(int n) { return mutual(n-1); }
        static inline int mutual(int n) { return n ? cycle(n-1) : 0; }
        static inline int leaf(void) { return 1; }
        static inline int mid(void) { return leaf(); }
        static __inline int via_global(void) { return 2; }
        int (*dispatch)(void) = via_global;
        static inline int via_addr(void) { return 3; }
        static inline int via_used(void) __attribute__((used));
        static inline int via_used(void) { return 4; }
        __attribute__((__used__)) static inline int used_too(void) { return 5; }
        static inline int target(void) { return 6; }
        extern int other(void) __attribute__((alias("target")));
        static inline __attribute__((constructor)) void start(void) {}
        static inline __attribute__((destructor)) void stop(void) {}
        static int local(void) { return 7; }
        __attribute__((weak)) int weak_root(void) { return mid(); }
        int entry(void) {
            int dead = 42;
            int (*fp)(void) = &via_addr;
            return fp() + dispatch() + dead;
        }
    "#;
    for arch in TARGETS {
        for p in compile_both(arch, src) {
            let names = p
                .mir
                .funcs
                .iter()
                .map(|f| f.name.as_str())
                .collect::<Vec<_>>();
            assert_eq!(
                names,
                [
                    "leaf",
                    "mid",
                    "via_global",
                    "via_addr",
                    "via_used",
                    "used_too",
                    "target",
                    "start",
                    "stop",
                    "local",
                    "weak_root",
                    "entry"
                ]
            );
            let elf = common::parse_elf64(&object(&p, arch));
            assert!(!elf.has_reloc_against("unresolved"));
            let alias = elf.defined_symbol("other").unwrap();
            assert_eq!(alias.bind, common::STB_GLOBAL);
            assert_eq!(alias.shndx, elf.defined_symbol("target").unwrap().shndx);
            for name in [
                "target", "via_used", "used_too", "start", "stop", "mid", "leaf",
            ] {
                assert_eq!(elf.defined_symbol(name).unwrap().bind, common::STB_LOCAL);
            }
            assert!(elf.has_section(".init_array"));
            assert!(elf.has_section(".fini_array"));
            assert!(elf.has_reloc_against("start"));
            assert!(elf.has_reloc_against("stop"));
        }
    }
}

#[test]
fn static_inline_implicit_function_addresses() {
    let src = r#"
        typedef int (*Callback)(int);
        typedef struct { int (*fn)(int); } Ops;
        static inline int via_local(int x) { return x; }
        static inline int via_return(int x) { return x; }
        static inline int via_argument(int x) { return x; }
        static inline int via_struct(int x) { return x; }
        static inline int via_array(int x) { return x; }
        static inline int via_static(int x) { return x; }
        static inline int unevaluated(int x) { return x; }
        static const Ops ops = { .fn = via_struct };
        static int (*const callbacks[])(int) = { [1] = via_array };
        extern void register_cb(Callback);
        Callback give_cb(void) { return via_return; }
        int dispatch(int x) {
            int (*fp)(int) = via_local;
            static const Ops slot = { .fn = via_static };
            register_cb(via_argument);
            return fp(x) + slot.fn(x) + sizeof(&unevaluated);
        }
    "#;
    for arch in TARGETS {
        for p in compile_both(arch, src) {
            let elf = common::parse_elf64(&object(&p, arch));
            for name in [
                "via_local",
                "via_return",
                "via_argument",
                "via_struct",
                "via_array",
                "via_static",
            ] {
                assert_eq!(
                    elf.defined_symbol(name).unwrap().bind,
                    common::STB_LOCAL,
                    "{name}"
                );
                assert!(elf.has_reloc_against(name), "missing reference to {name}");
            }
            assert!(!elf.has_symbol("unevaluated"));
        }
    }
}

#[test]
fn static_inline_asm_references() {
    for arch in TARGETS {
        let branch = if arch == TargetArch::AArch64 {
            "b"
        } else {
            "jmp"
        };
        let src = format!(
            r#"
            static inline void asm_target(void) {{}}
            static inline void asm_operand(void) {{}}
            static inline void asm_dead(void) {{}}
            static inline void nop(void) {{}}
            static inline void asm_wrapper(void) {{ __asm__ volatile ("{branch} asm_" "target"); }}
            static inline void unused_wrapper(void) {{ __asm__("{branch} asm_dead"); }}
            void entry(void) {{
                __asm__ volatile ("nop" :: "r"(asm_operand));
                asm_wrapper();
            }}
        "#
        );
        for p in compile_both(arch, &src) {
            let elf = common::parse_elf64(&object(&p, arch));
            for name in ["asm_target", "asm_operand", "asm_wrapper"] {
                assert_eq!(
                    elf.defined_symbol(name).map(|s| s.bind),
                    Some(common::STB_LOCAL),
                    "{name}"
                );
            }
            assert!(elf.has_reloc_against("asm_target"));
            assert!(
                !elf.symbols
                    .iter()
                    .any(|s| s.name == "asm_target" && s.shndx == common::SHN_UNDEF)
            );
            assert!(!elf.has_symbol("asm_dead"));
            assert!(!elf.has_symbol("nop"));
        }
    }
}

#[test]
fn inline_linkage() {
    let src = r#"
        static inline int local_proto(int x);
        static inline int inherited(int x);
        extern inline int inherited(int x) { return x; }
        int local_proto(int x) { return inherited(x); }
        static int dead_proto(int x);
        inline int dead_proto(int x) { return x; }
        static inline __attribute__((gnu_inline)) int local_gnu(int x) { return local_proto(x); }
        extern inline int external(int x) { return x; }
        extern inline __attribute__((gnu_inline)) int fallback(int x) { return local_gnu(x); }
        extern inline __attribute__((gnu_inline)) int shadowed(int x) { return x; }
        extern inline __attribute__((gnu_inline)) int replaced(int x) { return x; }
        int replaced(int x) { return x + 1; }
        int exported(int shadowed) { return fallback(shadowed); }
    "#;
    for arch in TARGETS {
        for p in compile_both(arch, src) {
            let elf = common::parse_elf64(&object(&p, arch));
            for name in ["local_proto", "inherited", "local_gnu", "fallback"] {
                assert_eq!(
                    elf.defined_symbol(name).map(|s| s.bind),
                    Some(common::STB_LOCAL),
                    "{name}"
                );
            }
            for name in ["external", "replaced", "exported"] {
                assert_eq!(
                    elf.defined_symbol(name).map(|s| s.bind),
                    Some(common::STB_GLOBAL),
                    "{name}"
                );
            }
            assert!(!elf.has_symbol("dead_proto"));
            assert!(!elf.has_symbol("shadowed"));
        }
    }
}

#[test]
fn type_layout_and_ordering() {
    let mut source = String::new();
    for spelling in ["_Complex", "__complex__", "__complex"] {
        for (width, size) in [("float", 8), ("double", 16), ("long double", 32)] {
            for ty in [format!("{spelling} {width}"), format!("{width} {spelling}")] {
                source.push_str(&format!("_Static_assert(sizeof({ty}) == {size}, \"size\");\n_Static_assert(_Alignof({ty}) == {}, \"align\");\n",size/2));
            }
        }
    }
    source.push_str(
        r#"
        _Static_assert(sizeof(_Complex) == 16, "GNU bare");
        _Static_assert(sizeof(+(unsigned char)1) == sizeof(int), "unary plus promotes");
        _Static_assert(__imag__ (+2.0i) == 2.0, "unary plus preserves both components");
        _Static_assert(1 || (1 / 0 > 0), "do not evaluate short-circuited operands");
        _Static_assert(sizeof(long _Complex const double) == 32, "permutation");
        _Static_assert(sizeof(1.0iF) == 8 && sizeof(2.0fj) == 8, "float");
        _Static_assert(sizeof(1.0LJ) == 32 && sizeof(3.0Il) == 32, "long");
        _Static_assert(sizeof(4i) == 16 && sizeof(4j + 1.0f) == 16, "double");
        _Static_assert(sizeof(__builtin_complex(1.0, 2.0)) == 16, "constructor");
        _Static_assert(sizeof(__imag__ 2.0Li) == 16, "projection");
        _Static_assert(sizeof(1.0if * 0.5) == 16, "usual conversions");
        _Static_assert(sizeof(1.0i + 3.0L) == 32, "usual conversions");
        typedef float __complex__ fc;
        struct A { char c; fc x; };
        _Static_assert(sizeof(struct A) == 12, "packed pair");
        _Static_assert(__builtin_types_compatible_p(fc, __complex__ float), "alias");
        int check[(sizeof(long double _Complex) == 32) ? 1 : -1];
        int test(void) { return sizeof(1.0iF) == 8 && _Alignof(__complex__ double) == 8; }
    "#,
    );
    for arch in TARGETS {
        object(&compile(arch, &source), arch);
    }
}

#[test]
fn complex_type_errors() {
    for arch in TARGETS {
        for expr in [
            "x < y",
            "x > y",
            "x <= 0",
            "0 >= x",
            "sizeof(x < y)",
            "__builtin_constant_p(x <= y)",
            "__builtin_choose_expr(1, 1, x > y)",
            "_Generic(1, int: 0, default: x >= y)",
            "x % y",
            "x &= 1",
            "__builtin_complex(1.f, 2.)",
            "__builtin_complex(1,2)",
            "__builtin_complex(x,y)",
            "__builtin_complex(1.)",
            "__imag__ (x+y) = 1",
            "__real__ (x+y) = 1",
            "__real__ (+x) = 1",
            "__imag__ (+x) += 1",
            "&__imag__ (x+y) != 0",
            "__imag__ get().z = 3",
        ] {
            let src = format!(
                "struct S {{ double _Complex z; }}; struct S get(void); int f(double _Complex x, double _Complex y) {{ return {expr}; }}"
            );
            let err = diagnostic(arch, &src);
            assert!(
                err.contains("_Complex")
                    || err.contains("__builtin_complex")
                    || err.contains("lvalue"),
                "{src}: {err}"
            );
        }
    }
}

#[test]
fn complex_ordering_in_constant_expressions() {
    for arch in TARGETS {
        for src in [
            "int a = __builtin_constant_p(1.0i >= 0.0);",
            "int b = 0 && (1.0i > 0.);",
            "int c = 1 ? 1 : (1.0i <= 0.0);",
            "int d = sizeof(0 || 1.0i < 0);",
        ] {
            let err = diagnostic(arch, src);
            assert!(err.contains("_Complex"), "{src}: {err}");
        }
    }
}

#[test]
fn unsupported_complex_types_are_diagnostics() {
    // GNU integer complex is unsupported, not a synonym for double complex.
    for arch in TARGETS {
        assert!(diagnostic(arch, "long double _Complex z = +;").contains("missing operand"));
        for ty in [
            "_Complex int",
            "int _Complex",
            "unsigned __complex__",
            "long _Complex",
            "_Complex void",
            "void _Complex",
            "_Complex struct S",
            "struct S _Complex",
            "double _Complex _Complex",
        ] {
            for decl in [
                format!("{ty} z;"),
                format!("int f({ty} z) {{ return 0; }}"),
                format!("int f(void) {{ {ty} z; return 0; }}"),
            ] {
                let src = format!("struct S {{ int a; }}; {decl}");
                let err = diagnostic(arch, &src);
                assert!(!err.is_empty(), "{src}");
            }
        }
    }
}

const COMPLEX: &str = r#"
    typedef float complex cf;
    typedef double complex cd;
    typedef long double complex cl;
    struct task { double alpha; int count; };
    extern cf peerf(cf, cf);
    extern cd peerd(cd, cd);
    extern cl peerl(cl, cl);
    cf relayf(cf x, cf y) { return peerf(x, y) + CMPLXF(0, 1); }
    cd relayd(cd x, cd y) { return peerd(x, y) + I; }
    cl relayl(cl x, cl y) { return peerl(x, y) + CMPLXL(0, 1); }
    cf calcf(cf x, cf y) { return x * y + x / y; }
    cd calcd(cd x, cd y) { return x * y + x / y; }
    cl calcl(cl x, cl y) { return x * y + x / y; }
    /* ec_cpu_reduce.c: DO_DT_REDUCE_WITH_OP and VEC_OP(d, count, task->alpha). */
    void reduce_f(struct task *task, cf *d, const cf **s) {
        for (int i = 0; i < task->count; i++) d[i] = s[0][i] + s[1][i];
        for (int i = 0; i < task->count; i++) d[i] = d[i] * task->alpha;
    }
    void reduce_d(struct task *task, cd *d, const cd **s) {
        for (int i = 0; i < task->count; i++) d[i] = s[0][i] * s[1][i];
        for (int i = 0; i < task->count; i++) d[i] = d[i] * task->alpha;
    }
    void reduce_l(struct task *task, cl *d, const cl **s) {
        for (int i = 0; i < task->count; i++) d[i] = s[0][i] + s[1][i];
        for (int i = 0; i < task->count; i++) d[i] = d[i] * task->alpha;
    }
    long double extract(cl a) { return __imag__ a; }
    cl construct(long double a, long double b) { return CMPLXL(a,b); }
    extern long double ld_peer(cl);
    cl call_ld_peer(cl a) { return construct(ld_peer(a), 2.L); }
    extern cl crowded(double,double,double,double,double,double,double,cl,int);
    cl reverse(double a,double b,double c,double d,double e,double f,double g,cl h,int i) {
        return crowded(a,b,c,d,e,f,g,h,i);
    }
    cl indirect(cl (*fp)(cl,cl), cl x) { return fp(x,1.0iL); }
    /* With seven doubles preceding h the pair must spill intact. The trailing
       double is on the stack on AAPCS64, but still in xmm7 on SysV AMD64. */
    cd receive_d(double a,double b,double c,double d,double e,double f,double g,cd h,double tail) {
        return h + CMPLX(a + 2*b + 3*c + 4*d, e + 2*f + 3*g + 4*tail);
    }
    extern cd gcc_receive_d(double,double,double,double,double,double,double,cd,double);
    cd send_d(cd z) { return gcc_receive_d(1,2,3,4,5,6,7,z,11); }
    static int calls;
    static cd slot;
    static cd *next_elem(void) { ++calls; return &slot; }
    int compound_checks(cd alpha) {
        slot = 1.0 + 1.0i;
        (*next_elem()) += 2.0 + 3.0i;
        if (calls != 1 || slot != CMPLX(3,4)) return 1;
        (*next_elem()) *= alpha;
        if (calls != 2 || slot != CMPLX(10,5)) return 2;
        double r = 1.0;
        r += 2.0 + 5.0i;
        if (r != 3.0) return 3;
        r /= 1.0 + 1.0i;
        if (r != 1.5) return 4;
        cd z = 2.0i;
        __real__ z = 4.0;
        __imag__ z += 2.0;
        double *p = &__imag__ z;
        if ((char *)p - (char *)&z != sizeof(double) || *p != 4.0) return 5;
        *p = 9.0;
        return z == CMPLX(4,9) ? 0 : 6;
    }
    cl varargs(int k, ...) {
        __builtin_va_list ap;
        __builtin_va_start(ap, k);
        cf x = __builtin_va_arg(ap, cf);
        cd y = __builtin_va_arg(ap, cd);
        cl z = __builtin_va_arg(ap, cl);
        __builtin_va_end(ap);
        return (x + y) + z;
    }
    static cf init_f[] = { CMPLXF(1,2), 3.0f - 4.0f * I, 5 };
    static cd init_d = 0.5 + 0x1p1i;
    static double *imag_ptr = &__imag__ init_d;
    static cl init_l[] = { CMPLXL(1.000000000000000001L,-0.1L), 3.0L + 2.5Li, 3.0L + 1.000000000000000001L*I };
    _Static_assert(__imag__ (1.0 + 2.0 * I) == 2.0, "constant arithmetic");
    int complex_checks(void) {
        cd z = 1.0 + 2.5i;
        if (creal(z) != 1 || cimag(z) != 2.5) return 1;
        __real__ z = 3.0;
        double *p = &__imag__ z;
        *p = 4.0;
        if (__real z != 3 || __imag z != 4 || z == 0 || z != CMPLX(3,4)) return 2;
        if (__real__ (z+1) != 4 || __imag__ (2-z) != -4) return 3;
        if (~z != conj(z) || -z != CMPLX(-3,-4) || +z != z) return 4;
        int k = 3;
        if (__real__ k != 3 || __imag k++ != 0 || k != 4) return 5;
        if ((double)z != 3 || (int)z != 3 || (cd)7 != CMPLX(7,0)) return 6;
        if (!(_Bool)I || !I || (_Bool)(cd)0 || z == 3) return 7;
        cd zero = 0;
        if (zero || !z || !(z && I) || zero != 0) return 8;
        cd a[2] = {z, 1};
        int i = 0;
        a[i++] *= 2.0;
        a[1] += z;
        a[1] -= I;
        a[0] /= CMPLX(0,2);
        if (i != 1 || a[0] != CMPLX(4,-3) || a[1] != CMPLX(4,3)) return 9;
        double r[2] = {1.0, 2.0};
        i = 0;
        r[i++] += z;
        if (i != 1 || r[0] != 4 || r[1] != 2) return 10;
        cf f = (cf)z;
        if (__builtin_crealf(f) != 3 || cimagf(conjf(f)) != -4) return 11;
        cl w = f;
        if (__real__ w != 3.L || __imag__ w != 4.L || w != z || !w) return 12;
        w *= 2.; w /= 4.; w += 3.0Li; w -= 1.5L;
        if (creall(w) != 0.L || cimagl(conjl(w)) != -5.L || (cd)w != 5i) return 13;
        if (__builtin_creal(z) != 3 || __builtin_cimag(__builtin_conj(z)) != -4) return 14;
        if ((cf)w != 5.0fj || (cl)(1.0 + I) != 1 + 1.0JL) return 15;
        if (init_f[0] != 1+2i || init_f[1] != 3-4i || init_f[2] != 5) return 18;
        if (init_d != 0.5+2i || *imag_ptr != 2) return 19;
        if (init_l[0] != CMPLXL(1.000000000000000001L,-0.1L) || init_l[1] != CMPLXL(3,2.5)) return 20;
        cl ar[2] = {CMPLXL(2,4), CMPLXL(3,1)};
        i = 0;
        __imag__ ar[i++] *= 0.5;
        if (ar[0] != 2 + 2*I || i != 1) return 21;
        cl saved = ar[i++]++;
        if (saved != 3 + I || i != 2 || ar[1] != 4 + I) return 22;
        if (--ar[1] != saved || 1.0 / I != -I) return 23;
        if (sizeof(f*2.0) != 16 || sizeof(f*2.0L) != 32 || sizeof(f*1) != 8) return 16;
        if (__builtin_tgmath(crealf, creal, creall, f) != 3.f) return 17;
        if (!__builtin_types_compatible_p(__typeof__(f + 2.0), cd)) return 24;
        if (_Generic((f * 1.0), cf: 0, cd: 1, cl: 0, default: 0) != 1) return 25;
        cd sel = i ? 1.0 : f;
        if (sel != 1 || !(i ? f : 0.0)) return 26;
        if (I == 0 && (i++ + I)) return 27;
        if (i != 2) return 28;
        if (!(_Bool)(cl)1.0iL || !!(cl)0.0) return 29;
        cd q = CMPLX(2, __builtin_inf());
        if (__real__ (q * 2) != 4 || __imag__ q != __builtin_inf()) return 30;
        cd nan = CMPLX(0., __builtin_nan(""));
        if (nan == nan || !nan || nan == 0) return 31;
        if (1. / __imag__ CMPLX(2., -0.) != -__builtin_inf()) return 32;
        unsigned long wide = 0x800000000000003fUL;
        if ((unsigned long)(cl)wide != wide) return 33;
        if ((int)(cl)-3.125 != -3) return 34;
        if (init_l[2] != CMPLXL(3.0L, 1.000000000000000001L)) return 35;
        return 0;
    }
"#;

const DRIVER: &str = r#"
#include <complex.h>
#include <stdio.h>
typedef float complex cf;
typedef double complex cd;
typedef long double complex cl;
struct task { double alpha; int count; };
cf peerf(cf x, cf y) { return x - y; }
cd peerd(cd x, cd y) { return x - y; }
cl peerl(cl x, cl y) { return x - y; }
extern cf relayf(cf,cf), calcf(cf,cf);
extern cd relayd(cd,cd), calcd(cd,cd);
extern cl relayl(cl,cl), calcl(cl,cl);
extern void reduce_f(struct task *, cf *, const cf **);
extern void reduce_d(struct task *, cd *, const cd **);
extern void reduce_l(struct task *, cl *, const cl **);
extern int complex_checks(void);
extern long double extract(cl);
extern cl construct(long double,long double);
extern cl call_ld_peer(cl);
extern cl reverse(double,double,double,double,double,double,double,cl,int);
extern cl indirect(cl (*)(cl,cl), cl);
extern int compound_checks(cd);
extern cd receive_d(double,double,double,double,double,double,double,cd,double), send_d(cd);
cd gcc_receive_d(double a,double b,double c,double d,double e,double f,double g,cd h,double tail) {
    return h + CMPLX(a + 2*b + 3*c + 4*d, e + 2*f + 3*g + 4*tail);
}
extern cl varargs(int, ...);
long double ld_peer(cl x) { return creall(x); }
cl crowded(double a,double b,double c,double d,double e,double f,double g,cl h,int i) {
    return h - g*I + i;
}
#define CHECK(x,y) do { __auto_type got = (x); __auto_type exp = (y); \
 if (got != exp) { fprintf(stderr, "%s: got %.21Lg + %.21Lgi expected %.21Lg + %.21Lgi\n", \
 #x, creall(got), cimagl(got), creall(exp), cimagl(exp)); return __LINE__; } } while(0)
int main(void) {
    int rc = complex_checks();
    if (rc) { fprintf(stderr,"complex_checks returned %d\n",rc); return rc; }
    rc = compound_checks(2.0 - I);
    if (rc) { fprintf(stderr,"compound_checks returned %d\n",rc); return rc; }
    cd h = CMPLX(123.25, -37.5);
    CHECK(receive_d(1,2,3,4,5,6,7,h,11), h + CMPLX(30,82));
    CHECK(send_d(h), h + CMPLX(30,82));
    cf x = 3 + 4*I, y = 1 - I;
    CHECK(relayf(x,y), x-y+I);
    CHECK(relayd(x,y), x-y+I);
    cl t = CMPLXL(3.0L + 0x1p-60L,4.0L);
    CHECK(relayl(t,y), t-y+I);
    CHECK(extract(t), cimagl(t));
    CHECK(construct(creall(t),cimagl(t)), t);
    CHECK(call_ld_peer(t), CMPLXL(creall(t),2));
    CHECK(reverse(1,2,3,4,5,6,7,t,8), t-7*I+8);
    CHECK(indirect(peerl,t), t-I);
    CHECK(varargs(0,x,(cd)y,t), (x+y)+t);
    CHECK(calcf(x,y), x*y+x/y);
    CHECK(calcd(x,y), x*y+x/y);
    CHECK(calcl(x,y), x*y+x/y);
    // Rounds to 1 if incorrectly narrowed to float before multiplying by 3.
    struct task task = { 1.00000005, 3 };
    const cf a[] = {x,y,1}, b[] = {0,2,3*I}, *s[] = {a,b}; cf d[3];
    reduce_f(&task, d, s);
    for(int i=0; i<3; i++) CHECK(d[i], (cf)((a[i]+b[i])*task.alpha));
    const cd ad[] = {x,y,1}, bd[] = {y,x,I}, *sd[] = {ad,bd}; cd dd[3];
    reduce_d(&task, dd, sd);
    for(int i=0; i<3; i++) CHECK(dd[i], (ad[i]*bd[i])*task.alpha);
    const cl al[] = {t,y,1}, bl[] = {y,x,I}, *sl[] = {al,bl}; cl dl[3];
    reduce_l(&task, dl, sl);
    for(int i=0; i<3; i++) CHECK(dl[i], (al[i]+bl[i])*task.alpha);
    return 0;
}
"#;

#[test]
fn hermetic_object() {
    let src = format!(
        r#"
        #define complex _Complex
        #define I (__extension__ 1.0iF)
        #define CMPLXF(x,y) __builtin_complex((float)(x), (float)(y))
        #define CMPLX(x,y) __builtin_complex((double)(x), (double)(y))
        #define CMPLXL(x,y) __builtin_complex((long double)(x), (long double)(y))
        {COMPLEX}
    "#
    );
    let pp = Preprocessor::with_new_cache(
        PreprocConfig::new(PreprocTarget::AArch64Linux, LangMode::C11).with_nostdinc(true),
    );
    let pp = pp.preprocess_str(&src, Path::new("complex.c")).unwrap();
    for arch in TARGETS {
        let p = compile(arch, &pp.text);
        let get = |name: &str| p.mir.funcs.iter().find(|f| f.name == name).unwrap();
        let cf = get("relayf").ret_struct_desc.unwrap();
        let cd = get("relayd").ret_struct_desc.unwrap();
        assert_eq!(cf.aapcs, AapcsSmallRet::HfaF32(2));
        assert_eq!(cd.aapcs, AapcsSmallRet::HfaF64(2));
        assert!(cf.sysv_eb0_sse && !cf.sysv_eb1_sse);
        assert!(cd.sysv_eb0_sse && cd.sysv_eb1_sse);
        let recv = get("receive_d");
        assert_eq!(&recv.param_tys[..7], &[MirType::F64; 7]);
        assert_eq!(recv.param_struct_layouts[7], Some((16, 8)));
        let abi = recv.param_tys[7].decode_struct_param_abi(16);
        assert_eq!(abi.aapcs, AapcsSmallRet::HfaF64(2));
        assert!(abi.sysv_eb0_sse && abi.sysv_eb1_sse);
        let pair = get("send_d")
            .insts
            .iter()
            .find(|i| i.op == MirOp::CallArgStruct)
            .unwrap();
        assert_eq!(pair.aux, 7);
        assert_eq!(pair.call_arg_struct_abi(), (16, 8, abi));
        let checks = get("compound_checks");
        assert_eq!(
            checks
                .insts
                .iter()
                .filter(
                    |i| i.op == MirOp::Call && checks.call_symbols[i.src0 as usize] == "next_elem"
                )
                .count(),
            2
        );
        let cl = get("relayl");
        assert!(!cl.has_sret);
        if arch == TargetArch::AArch64 {
            assert_eq!(cl.param_tys, [MirType::V128; 4]);
        } else {
            assert_eq!(cl.param_struct_layouts, [Some((32, 16)); 2]);
        }
        // Both parts are multiplied at double precision before narrowing.
        let scales = get("reduce_f")
            .insts
            .iter()
            .filter(|i| i.op == MirOp::Mul && i.ty == MirType::F64);
        assert_eq!(scales.count(), 2);
        let elf = common::parse_elf64(&object(&p, arch));
        for name in [
            "relayf", "relayd", "relayl", "reduce_f", "reduce_d", "reduce_l",
        ] {
            assert!(elf.defined_symbol(name).is_some());
        }
        for name in ["peerf", "peerd", "peerl"] {
            assert!(elf.has_reloc_against(name));
        }
    }
}

fn live(arch: TargetArch, cc: &Path, qemu: Option<&Path>) {
    let dir = common::scratch_dir(&format!("complex-{arch:?}"));
    // Discover the matching libc include paths (including the cross sysroot).
    // GCC does *not* preprocess the code being tested: exercise gpucc's full
    // macro expansion + GNU token normalization on the real glibc header.
    let search = Command::new(cc)
        .env("LC_ALL", "C")
        .args(["-E", "-v", "-x", "c", "-"])
        .output()
        .unwrap();
    assert!(search.status.success());
    let stderr = String::from_utf8(search.stderr).unwrap();
    let (_, dirs) = stderr
        .split_once("#include <...> search starts here:")
        .expect("GCC search list");
    let target = if arch == TargetArch::AArch64 {
        PreprocTarget::AArch64Linux
    } else {
        PreprocTarget::X86_64Linux
    };
    let mut cfg = PreprocConfig::new(target, LangMode::C11)
        .with_nostdinc(true)
        .add_isystem(BUILTIN_RESOURCE_DIR);
    for line in dirs
        .lines()
        .take_while(|l| !l.starts_with("End of search list."))
    {
        if let Some(dir) = line.strip_prefix(' ') {
            cfg = cfg.add_isystem(dir);
        }
    }
    let pp = Preprocessor::with_new_cache(cfg);
    let src =
        format!("#define _GNU_SOURCE 1\n#include <complex.h>\n#include <tgmath.h>\n{COMPLEX}");
    let tokens = pp.preprocess_tokens_str(&src, &dir.join("test.c")).unwrap();
    let norm = gpucc_fe::normalize_token_stream(
        &tokens,
        NormalizeOptions {
            language: Language::C,
            target: arch,
        },
    )
    .unwrap();
    assert!(norm.source.contains("cacos") && norm.source.contains("__builtin_complex"));
    let bytes = object(&compile(arch, &norm.source), arch);
    fs::write(dir.join("test.o"), bytes).unwrap();
    fs::write(dir.join("driver.c"), DRIVER).unwrap();
    let out = Command::new(cc)
        .current_dir(&dir)
        .args([
            "-std=gnu11",
            "-O2",
            "driver.c",
            "test.o",
            "-lm",
            "-o",
            "check",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let exe = dir.join("check");
    let status = match qemu {
        Some(cmd) => Command::new(cmd).arg(&exe).status(),
        None => Command::new(&exe).status(),
    }
    .unwrap();
    assert!(status.success(), "{exe:?}: {status}");
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn live_aarch64() {
    if let Some(cc) = common::native_aarch64_gcc() {
        live(TargetArch::AArch64, &cc, None);
    } else {
        common::skip_note("live_aarch64", "no native AArch64 GCC");
    }
}

#[test]
fn live_x86_64() {
    if cfg!(target_arch = "x86_64")
        && let Some(cc) = common::host_tool("gcc")
    {
        return live(TargetArch::X86_64, &cc, None);
    }
    let cc = common::try_resolve_tool("x86_64-unknown-linux-gnu-gcc", "/nix/store/cmkz5gp9m4980iml79w9r7ny0bkgz2yr-x86_64-unknown-linux-gnu-gcc-wrapper-16.2.0/bin/x86_64-unknown-linux-gnu-gcc").or_else(||common::host_tool("x86_64-linux-gnu-gcc"));
    let qemu = common::try_resolve_tool(
        "qemu-x86_64",
        "/nix/store/hr97iapfja70q1pfyla353zbg9wli46l-qemu-user-11.1.2/bin/qemu-x86_64",
    );
    if let (Some(cc), Some(qemu)) = (cc, qemu) {
        live(TargetArch::X86_64, &cc, Some(&qemu));
    } else {
        common::skip_note("live_x86_64", "no cross GCC and qemu-x86_64");
    }
}
