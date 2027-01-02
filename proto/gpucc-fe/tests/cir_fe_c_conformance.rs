#![forbid(unsafe_code)]
//! Differential semantic checks at the flat CIR/MIR boundary. Native execution
//! of the same constructs is exercised in gpucc-ng's parse-wave test.
use gpucc_algebra::{SequentialBackend, cpu_parse_tu};
use gpucc_cir::{
    CirConstEval, CirDecl, CirExprKind as E, CirTypeTable as T, CleanupAction, DeclId, Linkage,
};
use gpucc_fe::cir_fe::{FrontendLangOpts, ParsedCir, Standard, TargetArch, parse_tu};
use gpucc_ir::{
    MirPipeline,
    lower_cir::lower_cir_with_symbols,
    mir::{GlobalSectionKind, MirOp, SymVisibility},
};

fn parse(src: &str, target: TargetArch, standard: Standard) -> ParsedCir {
    let input = src.as_bytes();
    let cols = cpu_parse_tu(input);
    parse_tu(cols.as_view(input), FrontendLangOpts::c(target, standard)).unwrap_or_else(|e| {
        let off = e
            .rsplit_once(" at byte ")
            .and_then(|(_, n)| n.parse().ok())
            .unwrap_or(0);
        panic!("{e}\n{}", &src[off..]);
    })
}
fn both(src: &str, check: impl Fn(&ParsedCir, &MirPipeline)) {
    for target in [TargetArch::AArch64, TargetArch::X86_64] {
        let c = parse(src, target, Standard::Gnu23);
        let p = lower_cir_with_symbols(
            &c.types,
            &c.arena,
            &c.decls,
            target,
            &SequentialBackend,
            &c.symbols,
        )
        .unwrap();
        assert!(c.arena.exprs.iter().all(|e| e.ty.is_known()));
        check(&c, &p);
    }
}
fn call(c: &ParsedCir, name: &str) -> i128 {
    let id = c
        .arena
        .decls
        .iter()
        .position(
            |d| matches!(d,CirDecl::Function{name:n,body:Some(_),..} if c.arena.get_str(*n)==name),
        )
        .unwrap();
    CirConstEval::new(&c.types, &c.arena)
        .eval_call(DeclId(id as u32), &[])
        .unwrap()
        .as_i128()
        .unwrap()
}

#[test]
fn dialects_splices_op_binding_and_constant_arrays() {
    use Standard::*;
    for standard in [
        C89, Gnu89, C95, C99, Gnu99, C11, Gnu11, C17, Gnu17, C23, Gnu23,
    ] {
        let c = parse(
            "ty\\\npedef int I; enum E {N=1+2*3}; I a[N]; int f(void){ I x=0; return (x=4, (int)sizeof(a)+ (x<<1) + (x<5?6:12)); }",
            TargetArch::AArch64,
            standard,
        );
        assert_eq!(call(&c, "f"), 42);
        c.lower(&SequentialBackend).unwrap();
    }
}

#[test]
fn tags_promotion_bitfields_designators_and_relocations() {
    both(
        r#"
        typedef struct Node Node;
        struct Node { Node *next; unsigned x:3; signed y:5; union { int z; struct { char c; short w; }; }; };
        struct __attribute__((packed, aligned(2))) Pair { char c; unsigned x; };
        static_assert(sizeof(struct Pair)==6); _Static_assert(__builtin_offsetof(Node,w)==14,"anonymous");
        static Node n = {.x=5,.y=-2,.w=42};
        static int a[] = {1,2,[4]=7};
        int *p = &a[3];
        struct Mat { int a[2][2]; int b; } m={1,2,3,4,5};
        int probe(Node *q){ q->x+=1; return q->x+q->y+q->w+((a+4)-a); }
    "#,
        |c, p| {
            assert!(
                c.arena
                    .exprs
                    .iter()
                    .any(|e| matches!(e.kind, E::PtrDiff { stride: 4, .. }))
            );
            let g = |name: &str| p.mir.globals.iter().find(|x| x.name == name).unwrap();
            assert_eq!(g("n").init_bytes[8], 245);
            assert_eq!(g("n").init_bytes[14], 42);
            assert_eq!(g("a").size, 20);
            assert_eq!(&g("a").init_bytes[8..16], &[0; 8]);
            assert_eq!(g("p").relocs[0].addend, 12);
            assert_eq!(g("p").relocs[0].symbol, "a");
            assert_eq!(
                g("m")
                    .init_bytes
                    .iter()
                    .step_by(4)
                    .copied()
                    .collect::<Vec<_>>(),
                [1, 2, 3, 4, 5]
            );
        },
    );
}
#[test]
fn lexical_scope_conditional_and_gnu_control_flow() {
    both(
        r#"
        typedef int I; int f(void) {
          I s=0; { typedef short I; I v=2; s+=v; }
          for(int j=0;j<6;++j){ if(j==1)continue; s+=j; }
          while(s<20) ++s; do { --s; } while(s>19);
          switch (s) {case 1 ... 3: return 9;case 18+1: s+=2; break;default:s=-1;}
          typeof_unqual(s) r=({ int y=s; y*2; });
          return _Generic(r, int: r, default:0);
        }
    "#,
        |c, _| assert_eq!(call(c, "f"), 42),
    );
}
#[test]
fn fn_pointers_cleanup_and_transparent_union() {
    both(
        r#"
        int twice(int x){return 2*x;} int (*fp)(int)=twice;
        int trace; static void clean(int *p){trace=trace*10+*p;}
        typedef union __attribute__((transparent_union)) {int *p; void *v;} Ptr;
        int deref(Ptr p){return *p.p;}
        int f(void){int a __attribute__((cleanup(clean)))=1,b __attribute__((cleanup(clean)))=2;
            int (*local)(int)=fp; return local(deref(&a)+b);}
    "#,
        |c, p| {
            assert!(matches!(
                c.arena.cleanups.as_slice(),
                [
                    CleanupAction::AttrCleanup { .. },
                    CleanupAction::AttrCleanup { .. }
                ]
            ));
            let f = p.mir.funcs.iter().find(|f| f.name == "f").unwrap();
            assert!(f.insts.iter().any(|i| i.op == MirOp::CallIndirect));
            assert_eq!(
                f.insts
                    .iter()
                    .filter(|i| i.op == MirOp::Call && f.call_symbols[i.src0 as usize] == "clean")
                    .count(),
                2
            );
            assert_eq!(
                p.mir
                    .globals
                    .iter()
                    .find(|g| g.name == "fp")
                    .unwrap()
                    .relocs[0]
                    .symbol,
                "twice"
            );
        },
    );
}
#[test]
fn target_layout_storage_and_wide_literals() {
    both(
        r#"
        extern int imported; int tentative; __thread int counter; _Thread_local int data=3;
        __attribute__((weak,visibility("hidden"))) int w(void){return imported;}
        unsigned __int128 big=((unsigned __int128)1<<99)+2;
        long double ld=0x1.8p1L; char a[5]="a" "b"; int z[3]=L"hi";
        int char_sign(void) {return (char)-1<0;}
    "#,
        |c, p| {
            let g = |name: &str| p.mir.globals.iter().find(|x| x.name == name).unwrap();
            assert_eq!(g("counter").section, GlobalSectionKind::Tbss);
            assert_eq!(g("data").section, GlobalSectionKind::Tdata);
            assert_eq!(g("imported").section, GlobalSectionKind::Extern);
            assert_eq!(p.mir.sym_visibilities["w"], SymVisibility::Hidden);
            assert!(c.arena.decls.iter().any(|d| matches!(
                d,
                CirDecl::GlobalVar {
                    linkage: Linkage::Common,
                    ..
                }
            )));
            assert_eq!(g("a").init_bytes, b"ab\0\0\0");
            assert_eq!(g("z").init_bytes[4], 105);
            assert_eq!(g("big").init_bytes, ((1u128 << 99) + 2).to_le_bytes());
            let arm = c.opts.target == TargetArch::AArch64;
            assert_eq!(call(c, "char_sign"), i128::from(!arm));
            assert_eq!(
                g("ld").init_bytes,
                if arm {
                    (0x40008u128 << 108).to_le_bytes()
                } else {
                    (0x4000cu128 << 60).to_le_bytes()
                }
            );
        },
    );
}
#[test]
fn simd_complex_compound_literals_and_builtins() {
    both(
        r#"
        typedef int V __attribute__((vector_size(16)));
        int f(void){V a={1,2,3,4}; V b=__builtin_shufflevector(a,a,3,2,1,0);
          V c=a+b; c[2]+=1; return c[2];}
        double z(double x){double _Complex v=2.0+3.0i; __real__ v=x; return creal(v)+cimag(conj(v));}
        struct P {int x; int y;};
        int g(void){ return (struct P){.y=__builtin_choose_expr(__builtin_types_compatible_p(__typeof__(1),int),42,2)}.y; }
        int probe(unsigned n) {return __builtin_expect(__builtin_constant_p(2),1)+__builtin_ffs(n)+__builtin_clz(n)+__builtin_ctzll(n)+__builtin_bswap16(n)+__builtin_popcountll(n);}
        double fp(double x){return __builtin_fma(x, __builtin_sqrt(x), __builtin_fabs(x));}
    "#,
        |c, p| {
            assert_eq!(call(c, "g"), 42);
            assert!(
                p.mir.funcs[0]
                    .insts
                    .iter()
                    .any(|i| i.op == MirOp::SimdShuffle32)
            );
            assert!(c.arena.exprs.iter().any(|e| e.ty == T::F64));
        },
    );
}
#[test]
fn va_list_and_memory() {
    both(
        r#"
        typedef __builtin_va_list va_list;
        int sum(int n,...){va_list a,b;va_start(a,n);va_copy(b,a);int total=0;
          for(int j=0;j<n;++j) total+=va_arg(b,int);
          va_end(b);va_end(a);return total;}
        int f(void){return sum(2,10,32);}
        void copy(char *p,const char *s){__builtin_memcpy(p,s,3);memmove(p+2,p,2);memset(p,0,1);}
    "#,
        |_, p| {
            assert!(
                p.mir.funcs[0]
                    .call_symbols
                    .iter()
                    .any(|n| n == "__gpucc_va_start")
            )
        },
    );
}
#[test]
fn atomics_become_native_mir() {
    let c = parse(
        "int x; int f(void){__atomic_store_n(&x,2,5); __sync_fetch_and_add(&x,40); return __atomic_load_n(&x,5);}",
        TargetArch::AArch64,
        Standard::Gnu11,
    );
    let p = c.lower(&SequentialBackend).unwrap();
    for op in [MirOp::AtomicStore, MirOp::AtomicLoad, MirOp::AtomicFetchAdd] {
        assert!(p.mir.funcs[0].insts.iter().any(|i| i.op == op));
    }
}
#[test]
fn malformed_nonconstant_and_ill_typed_inputs_fail() {
    for src in [
        "int a[1/0];",
        "int f(int n){static int a[n];}",
        "int f(int n){int a[n] = {1};}",
        "int f(float n){int a[n];}",
        "_Static_assert(0,\"bad\");",
        "int f(){return unknown;}",
        "int f(void){int v;return v.nope;}",
        "int a[2]={[2]=4};",
        "int f(int n){ return (n+2;}",
        "int f(){return (1+);}",
        "int f(int n){int *p; return p*p;}",
        "int f(void){const int n=1;n=2;}",
        "extern int x; float x;",
        "int main(void){break;}",
        "int f(int n){switch(n){case 1 ... 4:return 2;case 3: return 0;}}",
        "int main(void){int a[2]={1,,3};}",
    ] {
        let s = src.as_bytes();
        let cols = cpu_parse_tu(s);
        assert!(
            parse_tu(
                cols.as_view(s),
                FrontendLangOpts::c(TargetArch::AArch64, Standard::C11)
            )
            .is_err(),
            "{src}"
        );
    }
}

#[test]
fn deep_grouping_and_long_ansv_spines_are_not_native_stacks() {
    let src = format!(
        "int f(void){{int x=1; return {}{}-958{};}}",
        "(".repeat(1000),
        vec!["x"; 1000].join("+"),
        ")".repeat(1000)
    );
    let c = parse(&src, TargetArch::AArch64, Standard::C11);
    assert_eq!(call(&c, "f"), 42);
    c.lower(&SequentialBackend).unwrap();
}

#[test]
fn large_ranges_and_c89_identifier_lists() {
    let c = parse(
        "int f(a,b) int a; int b; {switch (a++) {case -5 ... 1000000000: return a+b;default:return 1;}} int g(void){return f(20,21);}",
        TargetArch::AArch64,
        Standard::Gnu89,
    );
    assert_eq!(c.arena.switch_cases.len(), 2);
    assert_eq!(call(&c, "g"), 42);
    c.lower(&SequentialBackend).unwrap();
}

#[test]
fn wide_register_lowering_and_static_compounds() {
    for target in [TargetArch::AArch64, TargetArch::X86_64] {
        let c = parse(
            r#"
            struct P{int x;}; struct P *ref=&(struct P){42};
            typedef unsigned __int128 U;
            U prod(U a,U b){return a*b;}
            U shift(U a, int n){return a<<n;}
            int hi(U a){return (int)(a>>64);}
            long double scale(long double x, int n){return x*n+0.25L;}
            int f(void){return (int)scale(21.0L,2);}
        "#,
            target,
            Standard::Gnu23,
        );
        let p = c.lower(&SequentialBackend).unwrap();
        assert_eq!(
            p.mir
                .globals
                .iter()
                .find(|g| g.name == "ref")
                .unwrap()
                .relocs
                .len(),
            1
        );
        assert!(p.mir.funcs[0].ret_struct_desc.is_some());
        let f = p.mir.funcs.iter().find(|f| f.name == "scale").unwrap();
        if target == TargetArch::AArch64 {
            assert!(f.call_symbols.iter().any(|s| s == "__multf3"));
        } else {
            assert!(!f.inline_asms.is_empty());
            assert_eq!(f.param_struct_layouts[0], Some((16, 16)));
        }
    }
}

#[test]
fn compare_cir_consteval_with_host_gcc() {
    use std::{fs, process::Command};
    if std::env::var_os("GPUCC_PURE_SANDBOX").is_some()
        || Command::new("gcc").arg("--version").output().is_err()
    {
        return;
    }
    let src = r#"
        struct Bits{unsigned a:3; signed b:4; union {int i;float f;};};
        typedef int (*Fp)(int);
        int add(int n){return n+1;}
        int main(void){
            int v[2][2]={1,2,3,4}; struct Bits b={.a=3,.b=-2,.i=5};
            Fp fp=add; int x=({int k=0;for(int i=0;i<4;i++)k+=i;k;});
            return fp(v[1][1]+x+b.i+b.a+b.b)+__builtin_offsetof(struct Bits,i)
                   +_Generic(x,int:20,default:0)+1;
        }
    "#;
    let target = if cfg!(target_arch = "aarch64") {
        TargetArch::AArch64
    } else {
        TargetArch::X86_64
    };
    let cir = parse(src, target, Standard::Gnu11);
    cir.lower(&SequentialBackend).unwrap();
    let dir = std::env::temp_dir().join(format!("gpucc-cir-fe-gcc-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("test.c"), src).unwrap();
    assert!(
        Command::new("gcc")
            .args(["-std=gnu11", "test.c", "-o", "ref"])
            .current_dir(&dir)
            .status()
            .unwrap()
            .success()
    );
    let code = Command::new(dir.join("ref"))
        .status()
        .unwrap()
        .code()
        .unwrap();
    fs::remove_dir_all(&dir).unwrap();
    assert_eq!(call(&cir, "main"), i128::from(code));
    assert_eq!(code, 42);
}

#[test]
fn nested_strings_scalar_designators_and_enum_arguments() {
    both(
        r#"
        enum Mode { A, B }; int f(enum Mode x){return x==B?42:0;}
        struct S {char text[4];int count;}; struct S s={.text="abc",.count=2};
        int g(void){struct S x=(struct S){.text="xyz",.count=3}; return x.text[1]=='y'?f(B):0;}
        int a[]={[3]=9,[0]=1,2,3,4};
        static_assert(sizeof(a)==16);
        int h(void){constexpr int k=6;static_assert(k==6);return k*7;}
    "#,
        |c, p| {
            assert_eq!(call(c, "g"), 42);
            assert_eq!(call(c, "h"), 42);
            let a = p.mir.globals.iter().find(|g| g.name == "a").unwrap();
            assert_eq!(
                a.init_bytes.iter().step_by(4).copied().collect::<Vec<_>>(),
                [1, 2, 3, 4]
            );
        },
    );
}

#[test]
fn columns_drive_parsing_without_relex_or_bracket_search() {
    let input = b"int f(void){return 40 + 2;}";
    let mut cols = cpu_parse_tu(input);
    let open = cols
        .tokens
        .iter()
        .position(|t| t.kind == b'(' as u16)
        .unwrap();
    let old = cols.match_idx[open];
    cols.match_idx[open] = u32::MAX;
    let opts = FrontendLangOpts::c(TargetArch::AArch64, Standard::C11);
    assert!(
        parse_tu(cols.as_view(input), opts)
            .err()
            .unwrap()
            .contains("delimiter")
    );
    cols.match_idx[open] = old;
    // An arbitrary byte in a gap is not a token in this view. Derive the
    // columns with the same offsets and change only the gap afterwards.
    let mut changed = *input;
    changed[21] = b'#';
    assert_eq!(
        call(&parse_tu(cols.as_view(&changed), opts).unwrap(), "f"),
        42
    );
    let mut malformed = cols.as_view(input);
    malformed.nodes = &[];
    assert!(parse_tu(malformed, opts).is_err());
}

#[test]
fn traps_share_a_lowered_volatile_stub_at_all_call_sites() {
    for target in [TargetArch::AArch64, TargetArch::X86_64] {
        let c = parse(
            "void f(int n){if(n<0)__builtin_trap(); if(n>2)__builtin_trap(); if(n==1)__builtin_unreachable();}",
            target,
            Standard::Gnu11,
        );
        let p = c.lower(&SequentialBackend).unwrap();
        for m in [&p.mir, &p.split.host] {
            let f = &m.funcs[0];
            assert!(!f.call_symbols.iter().any(|sym| sym == ".cir.trap"));
            let calls: Vec<_> = f.insts.iter().filter(|i| i.op == MirOp::Call).collect();
            assert_eq!(calls.len(), 3);
            assert_eq!(f.inline_asms.len(), 1);
            assert!(f.inline_asms[0].is_volatile);
            assert_eq!(
                f.inline_asms[0].template,
                if target == TargetArch::AArch64 {
                    "brk #0"
                } else {
                    "ud2"
                }
            );
            for call in calls {
                assert_eq!(
                    f.call_symbols[call.src0 as usize],
                    format!("{}0", gpucc_ir::cuda_abi::PTX_INLINE_ASM_PREFIX)
                );
            }
        }
    }
}

#[test]
fn composite_bounds_and_current_subobject_survive_static_lowering() {
    both(
        r#"
        struct F { int n; unsigned char bytes[]; };
        struct Z { int n; unsigned char bytes[0]; };
        struct Pair { int x,y; };
        struct R { double d; struct { int n; struct Pair arr[3]; } sub; };
        _Static_assert(sizeof(struct F)==4 && sizeof(struct Z)==4, "flex");
        _Static_assert(__builtin_offsetof(struct R,sub.arr[2].y)==32,"nested");
        int chain[]; extern int chain[]; extern int chain[10];
        static const int tbl[]; static const int tbl[]={1,2,3};
        extern int x; int x;
        static struct Pair a[] = {[1].x=10,20,[0].y=4};
        char exact[4] = "abcd";
        int fn(int x){return x;}
        int v; int *p=&v, v=3, arr[2]={1,2}, (*fp)(int)=fn;
    "#,
        |_, p| {
            let g = |name: &str| {
                let mut globals = p.mir.globals.iter().filter(|g| g.name == name);
                let g = globals.next().unwrap();
                assert!(globals.next().is_none(), "duplicate {name}");
                g
            };
            assert_eq!(g("x").section, GlobalSectionKind::Bss);
            assert_eq!(g("chain").size, 40);
            assert_eq!(g("tbl").size, 12);
            assert_eq!(g("exact").init_bytes, b"abcd");
            assert_eq!(
                g("a")
                    .init_bytes
                    .iter()
                    .step_by(4)
                    .copied()
                    .collect::<Vec<_>>(),
                [0, 4, 10, 20]
            );
            assert_eq!(g("p").relocs[0].symbol, "v");
            assert_eq!(g("fp").relocs[0].symbol, "fn");
            assert_eq!(g("arr").size, 8);
        },
    );
}

#[test]
fn unevaluated_expressions_do_not_reach_mir() {
    let c = parse(
        r#"
        extern int side(void);
        int f(void) {
            int i=0;
            __typeof__(side()+i++) x=1;
            int a __attribute__((aligned(32)));
            struct __attribute__((packed)) P { char c; int n; } p;
            return sizeof(({side();i++;0;})) + _Alignof(side()) + __alignof__(a)
                 + _Alignof(p.n) + _Generic(side(),int:x,default:side()) + i;
        }"#,
        TargetArch::AArch64,
        Standard::Gnu11,
    );
    let p = c.lower(&SequentialBackend).unwrap();
    assert!(!p.mir.funcs[0].insts.iter().any(|i| i.op == MirOp::Call));
    assert_eq!(call(&c, "f"), 42);
}

#[test]
fn c11_read_modify_write_is_indivisible_and_malformed_abi_uses_fail() {
    let src = "_Atomic int x; int f(void){int y=x++; x+=2; return ++x+y;}";
    for target in [TargetArch::AArch64, TargetArch::X86_64] {
        let p = parse(src, target, Standard::C11)
            .lower(&SequentialBackend)
            .unwrap();
        let f = &p.split.host.funcs[0];
        assert_eq!(
            f.insts
                .iter()
                .filter(|i| i.op == MirOp::AtomicFetchAdd)
                .count(),
            3
        );
        assert!(
            !f.insts
                .iter()
                .any(|i| matches!(i.op, MirOp::AtomicLoad | MirOp::AtomicStore))
        );
        for src in [
            "int f(int n){__builtin_va_list ap;__builtin_va_start(ap,n);return 0;}",
            "void f(int n,...){struct { long x; } bad;__builtin_va_start(bad,n);}",
            "int f(int n,...){__builtin_va_list ap;return __builtin_va_arg(ap,void);}",
            "int f(unsigned n){switch(n){case -1:break;case 0xffffffffU:break;}return 1;}",
            "struct S {int a[]; int n;};",
            "int f(){int x;short y;return __atomic_compare_exchange_n(&x,&y,1,0,5,5);}",
            "struct S{int *p;}; int q=__builtin_offsetof(struct S,p[3]);",
            "int f(a) int b; {return a;}",
        ] {
            let bytes = src.as_bytes();
            assert!(
                parse_tu(
                    cpu_parse_tu(bytes).as_view(bytes),
                    FrontendLangOpts::c(target, Standard::Gnu11)
                )
                .is_err(),
                "{src}"
            );
        }
    }
}

#[test]
fn c_cutover_rejects_invalid_transfers_constraints_and_dynamic_frame_levels() {
    for (src, diagnostic) in [
        (
            "int f(void){goto bad;} int g(void){bad: return 1;}",
            "undefined label",
        ),
        (
            "static inline void f(void){goto absent;}",
            "undefined label",
        ),
        ("int f(void){ok:; ok: return 0;}", "duplicate label"),
        ("void f(void *p){goto *p;}", "computed goto"),
        (
            "void f(int n){goto end; int v[n]; end:;}",
            "enters a cleanup scope",
        ),
        (
            r#"void f(int x){asm("mov %w0, %1":"=r"(x):"i"(x));}"#,
            "constant integer",
        ),
        (
            r#"void f(int x){asm("mov %w0, %1":"=r"(x):"i"((x,1)));}"#,
            "constant integer",
        ),
        (
            r#"void f(int x){asm("mov %w0, %1":"=r"(x):"2"(x));}"#,
            "constraint",
        ),
        (
            r#"void f(int x){asm("ldr %w0, %1":"=r"(x):"m"(x+1));}"#,
            "lvalue",
        ),
        ("int f(void){return __builtin_object_size(0,4);}", "mode"),
        (
            "void *f(int x){return __builtin_frame_address((x,0));}",
            "constant integer level",
        ),
        (
            "void *f(int x){return __builtin_return_address(x);}",
            "constant integer level",
        ),
        (
            "void *f(int x){return __builtin_alloca_with_align(x,24);}",
            "alignment",
        ),
    ] {
        let bytes = src.as_bytes();
        let err = parse_tu(
            cpu_parse_tu(bytes).as_view(bytes),
            FrontendLangOpts::c(TargetArch::AArch64, Standard::Gnu23),
        )
        .and_then(|c| c.lower(&SequentialBackend))
        .unwrap_err();
        assert!(err.contains(diagnostic), "{src}: {err}");
    }
}

#[test]
fn c_cutover_decl_annotations_and_intrinsic_opcodes() {
    for target in [TargetArch::AArch64, TargetArch::X86_64] {
        let c = parse(
            r#"
            _Noreturn void stop(void);
            __attribute__((used,hot,always_inline)) static inline int twice(int x){return x+x;}
            __attribute__((constructor(210))) static void init(void){}
            __attribute__((destructor)) static void fini(void){}
            __attribute__((cold,noinline,section(".custom"))) int f(int x){return twice(x++);}
            typedef float F __attribute__((ext_vector_type(4)));
            F vf(F a,F b){return __gpucc_v128_fma(a,b,__gpucc_v128_splat_f32(3.0f));}
            __Int8x16_t iv(__Int8x16_t a,__Int8x16_t b){return a+b;}
            __Float64x2_t dv(__Float64x2_t a){return -a;}
            int pred(double arg){return __builtin_isnan(arg) || __builtin_isinf_sign(arg);}
        "#,
            target,
            Standard::Gnu23,
        );
        let p = c.lower(&SequentialBackend).unwrap();
        let host = &p.split.host;
        let meta = &p.split.host_annotations;
        assert_eq!(meta.sections["f"], ".custom");
        assert!(meta.function_attrs["f"].noinline && meta.function_attrs["f"].cold);
        assert!(meta.function_attrs["stop"].noreturn);
        assert!(meta.function_attrs["twice"].used && meta.function_attrs["twice"].always_inline);
        assert_eq!(host.ctors[0].priority, Some(210));
        assert_eq!(host.dtors[0].priority, None);
        let function = |name: &str| host.funcs.iter().find(|f| f.name == name).unwrap();
        assert!(!function("f").call_symbols.iter().any(|s| s == "twice"));
        for (name, op) in [
            ("vf", MirOp::SimdTernaryAcc),
            ("iv", MirOp::SimdBinary),
            ("dv", MirOp::SimdUnary),
        ] {
            let f = function(name);
            assert!(f.insts.iter().any(|i| i.op == op), "{name}: {op:?}");
            assert!(f.call_symbols.is_empty());
        }
        let f = function("pred");
        assert!(
            f.insts
                .iter()
                .filter(|i| i.op == MirOp::Cmp)
                .all(|i| !f.vreg_types[i.src0 as usize].is_float())
        );
    }
}

#[test]
fn variably_modified_scopes_and_fixed_bounds_are_checked() {
    for src in [
        "void f(int n){goto x; int (*p)[n]; x:;}",
        "void f(int n, int a[*][*]){}",
        "void f(int a[3][4]); void f(int a[3][5]){}",
        "void f(int n){goto x; typedef int row[n]; x:;}",
        "void f(int n){switch(n){case 1: int (*p)[n]; case 2:;}}",
        "void f(int n){int a[n][4]; int (*p)[3]=a;}",
        "void f(int n){int a[n]; int (*p)[n]=&a; p+=1.0;}",
        "void f(int n){int a[n]; int (*p)[n]=&a; p[1.0][0]=0;}",
        "void f(int n){int a[n]={1};}",
        "void f(void){int (*p)[0]; int (*q)[4]=p;}",
    ] {
        let bytes = src.as_bytes();
        let result = parse_tu(
            cpu_parse_tu(bytes).as_view(bytes),
            FrontendLangOpts::c(TargetArch::AArch64, Standard::Gnu23),
        )
        .and_then(|c| c.lower(&SequentialBackend));
        assert!(result.is_err(), "accepted {src}");
    }
}

#[test]
fn static_inline_roots_are_retained_and_unreferenced_bodies_still_pruned() {
    both(
        r#"
        static inline int unused(void){return 0;}
        static inline int stored(void){return 1;}
        static inline int local(void){return 2;}
        static inline void release(int *p){*p=3;}
        static inline void __attribute__((constructor)) start(void){}
        static inline void __attribute__((destructor)) stop(void){}
        static inline int target(void){return 4;}
        int (*global)(void)=&stored;
        extern int exported(void) __attribute__((alias("t\141r" "get")));
        int f(void){
            static int (*pf)(void)=local;
            int x __attribute__((cleanup(release)))=5;
            return pf()+global()+exported();
        }
        "#,
        |_, pipe| {
            let host = &pipe.split.host;
            let emitted = |name: &str| host.funcs.iter().any(|f| f.name == name);
            assert!(!emitted("unused"));
            for name in ["stored", "local", "release", "start", "stop", "target"] {
                assert!(emitted(name), "pruned {name}");
            }
            assert_eq!(host.ctors[0].func_name, "start");
            assert_eq!(host.dtors[0].func_name, "stop");
            assert_eq!(host.symbol_aliases[0].target_name, "target");
        },
    );
}
