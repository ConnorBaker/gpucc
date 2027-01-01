// SPDX-License-Identifier: MIT OR Apache-2.0
//! GNU C patterns from UCX: test the IR/ELF contracts even when no host tools
//! are available, and interoperate with GCC on native AArch64 and x86-64.
mod common;

use gpucc_ir::algebra::SequentialBackend;
use gpucc_ir::hir::SymLinkage;
use gpucc_ir::mir::{MirInst, MirOp, MirType};
use gpucc_ir::{
    CompiledPipeline, EmitOptions, TargetArch, compile_pipeline_for_target,
    emit_target_artifact_with_options,
};
use std::fs;
use std::path::Path;
use std::process::Command;

const TARGETS: [TargetArch; 2] = [TargetArch::AArch64, TargetArch::X86_64];

fn compile(arch: TargetArch, src: &str) -> CompiledPipeline {
    compile_pipeline_for_target(&[("ucx.c", src)], arch, &SequentialBackend)
        .unwrap_or_else(|err| panic!("{arch:?}: {err}\n{src}"))
}

fn object(p: &CompiledPipeline, arch: TargetArch) -> Vec<u8> {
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

const UNIONS: &str = r#"
    struct SA { int family; };
    struct IN { int family; int extra; };
    typedef union {
        struct SA *__restrict sa;
        struct IN *__restrict in;
    } Arg __attribute__ ((__transparent_union__));
    union __attribute__((transparent_union)) CArg {
        const struct SA *sa;
        const struct IN *in;
    };
    typedef union __attribute__((transparent_union)) {
        int i; unsigned int u;
    } Status;
    union Raw { unsigned u; float f; };
    typedef union Raw Bits __attribute__((transparent_union));
    _Static_assert(__builtin_types_compatible_p(union Raw, Bits), "same underlying union");
    extern int peer(union CArg);
    int consume(Arg a) { return a.in ? a.in->extra : 8; }
    int status(Status s) { return s.i; }
    unsigned bits(Bits b) { return b.u; }
    extern int spill(int, int, int, int, int, int, int, int, Arg);
    int test_union(void) {
        struct IN obj = { 2, 19 };
        struct SA sa = { 3 };
        const struct IN *c = &obj;
        void *p = &obj;
        Arg a = { .in = &obj };
        int (*fp)(Arg) = consume;
        if (consume(&obj) != 19 || consume(p) != 19 || fp(c) != 19) return 1;
        if (consume(a) != 19 || fp(a) != 19 || consume(0) != 8) return 2;
        if (consume((void*)0) != 8 || consume(2-2) != 8) return 3;
        if (peer(c) != 2 || peer(&sa) != 3 || peer(p) != 2 || peer(0) != 7) return 4;
        union Raw raw = { .u = 9 };
        if (status(5U) != 5 || bits(1.0f) != 0x3f800000U || bits(raw) != 9) return 5;
        if (spill(1,2,3,4,5,6,7,8,&obj) != 55) return 17;
        return 0;
    }
"#;

const FRAMES: &str = r#"
    typedef unsigned long uintptr_t;
    extern int barrier(void);
    void *callee(void) { return __builtin_return_address(0); }
    void *leaf_fp(void) { return __builtin_frame_address(0); }
    void *framed(void) {
        void **fp = (void **)__builtin_frame_address(0);
        if (barrier() != 42) return 0;
        void *pc = __builtin_return_address(1-1);
        return fp && fp[1] == pc ? pc : 0;
    }
    int caller(void) {
        uintptr_t begin = (uintptr_t)&caller;
        uintptr_t leaf = (uintptr_t)callee();
        uintptr_t nonleaf = (uintptr_t)framed();
        if (leaf <= begin || leaf >= begin + 256) return 6;
        if (nonleaf <= begin || nonleaf >= begin + 256 || nonleaf == leaf) return 7;
        if (__builtin_frame_address(1) || __builtin_return_address(2)) return 8;
        return 0;
    }
    _Static_assert(sizeof(__builtin_frame_address(0)) == sizeof(void *), "frame type");
"#;

const CONSTANTS: &str = r#"
    typedef struct Link { struct Link *next; struct Link *prev; } Link;
    struct Parent { long cookie; Link head; };
    struct Outer { long prefix; struct Parent super; };
    static struct Outer root = { .super = { .head = {
        &(&root.super)->head, &(&root.super)->head } } };
    static Link *also = (&(&root.super)->head + 1) - 1;
    typedef struct { unsigned short vendor, device; } Pci;
    typedef struct { const char *name; Pci id; int last; } Device;
    static Device devices[] = {
        { "eth", (Pci){.device = 17, .vendor = 13}, 1 },
        { "ib", {.vendor = 20}, 2 }
    };
    static Pci ids[] = { (Pci){ 7, 9 }, ((Pci){ 8, 10 }) };
    static Pci id = (Pci){ 1, 2 };
    static Pci other[] = (Pci[]){ {3, 4}, {5, 6} };
    static Pci *one = &(Pci){ 3, 4 };
    typedef struct { const char *key; int offset; } Key;
    typedef struct { int (*fn)(int); const Key *keys; } Config;
    typedef int result_t;
    result_t static inline increment(int x) { return x + 1; }
    static const Config *cfg = (const Config[]){
        { increment, (const Key[]){ {"a", 10}, [2] = {"c", 30} } },
        { increment, (const Key[]){ {"b", 20} } }
    };
    struct { int a; } static table[] = { [1] = { .a = 42 } };
    _Static_assert(sizeof(increment) == 1, "GNU function size");
    _Static_assert(sizeof(&increment) == 8, "function pointer size");
    typedef struct {
        unsigned long length;
        unsigned long capacity:63;
        unsigned long fixed:1;
    } Buffer;
    typedef struct { unsigned char code; struct { unsigned char code; } cache; } RKey;
    _Static_assert(__builtin_types_compatible_p(
        __typeof__(((RKey*)0)->code), __typeof__(((RKey*)0)->cache.code)), "same code type");
    _Static_assert(!__builtin_types_compatible_p(unsigned, int), "signedness matters");
    enum { EQ = __builtin_types_compatible_p(const int, result_t) };
    static unsigned long avail(Buffer *p) {
        __typeof__((p->capacity - p->length) - 1) n = p->capacity - p->length - 1;
        return n;
    }
    int test_constants(void) {
        Buffer b = { 10, 0x20000000aUL, 1 };
        if (avail(&b) != 0x1ffffffffUL) return 9;
        if (also != &root.super.head || also->next != also || also->prev != also) return 10;
        if (devices[0].id.device != 17 || devices[0].id.vendor != 13 || devices[0].last != 1) return 11;
        if (ids[1].vendor != 8 || ids[1].device != 10 || id.device != 2 || one->vendor != 3) return 12;
        if (cfg[0].keys[1].key != 0 || cfg[0].keys[2].key[0] != 'c') return 13;
        if (cfg[0].fn(cfg[0].keys[2].offset) != 31 || cfg[1].keys[0].offset != 20) return 14;
        if (table[1].a != 42 || !EQ || !__builtin_types_compatible_p(typeof(b), Buffer)) return 15;
        if (sizeof(other) != 8 || other[1].device != 6) return 18;
        return 0;
    }
"#;

#[test]
fn transparent_parameter_abi() {
    assert_eq!(std::mem::size_of::<MirInst>(), 16);
    for arch in TARGETS {
        let p = compile(arch, UNIONS);
        let host = &p.split.host;
        for (name, ty) in [
            ("consume", MirType::Ptr),
            ("status", MirType::I32),
            ("bits", MirType::U32),
        ] {
            let f = host.funcs.iter().find(|f| f.name == name).unwrap();
            assert_eq!(f.param_tys, [ty]);
            assert_eq!(f.param_struct_layouts, [None]);
        }
        let peer = host.externs.iter().find(|f| f.name == "peer").unwrap();
        assert_eq!(peer.param_tys, [MirType::Ptr]);
        assert_eq!(peer.param_struct_layouts, [None]);
        for f in &host.funcs {
            assert!(
                !f.insts
                    .iter()
                    .any(|i| matches!(i.op, MirOp::CallArgStruct | MirOp::ParamStructCopy))
            );
        }
        object(&p, arch);
    }
}

#[test]
fn constant_data_and_declarators() {
    for arch in TARGETS {
        let p = compile(arch, CONSTANTS);
        let get = |name: &str| p.hir.globals.iter().find(|g| g.name == name).unwrap();
        let root = get("root");
        assert_eq!(root.relocs.len(), 2);
        for (r, offset) in root.relocs.iter().zip([16, 24]) {
            assert_eq!((&*r.symbol, r.offset, r.addend), ("root", offset, 16));
        }
        assert_eq!(get("also").relocs[0].addend, 16);
        assert_eq!(get("ids").init_bytes, [7, 0, 9, 0, 8, 0, 10, 0]);
        assert_eq!(get("table").linkage, SymLinkage::Local);
        let config = get(&get("cfg").relocs[0].symbol);
        assert_eq!((config.size, config.align, config.relocs.len()), (32, 8, 4));
        assert_eq!(config.relocs[0].symbol, "increment");
        assert_eq!(get(&config.relocs[1].symbol).size, 48);
        assert_ne!(config.relocs[1].symbol, config.relocs[3].symbol);
        let bytes = object(&p, arch);
        let elf = common::parse_elf64(&bytes);
        assert_eq!(
            elf.defined_symbol("increment").unwrap().bind,
            object::elf::STB_LOCAL
        );
    }
}

#[test]
fn frame_queries_are_not_external_calls() {
    for arch in TARGETS {
        let bytes = object(&compile(arch, FRAMES), arch);
        let elf = common::parse_elf64(&bytes);
        assert!(elf.symbol("__builtin_return_address").is_none());
        assert!(elf.symbol("__builtin_frame_address").is_none());
        for name in ["callee", "leaf_fp"] {
            let f = elf.defined_symbol(name).unwrap();
            let start = elf.sections[f.shndx as usize].offset + f.value as usize;
            let code = &bytes[start..start + f.size as usize];
            match arch {
                TargetArch::AArch64 => {
                    let words: Vec<_> = code
                        .chunks_exact(4)
                        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                        .collect();
                    assert!(words.contains(&0xa9007bfd)); // stp x29, x30, [sp]
                    assert!(words.contains(&0x910003fd)); // mov x29, sp
                    let read = if name == "callee" {
                        0xf94007a0 // ldr xD, [x29, #8]
                    } else {
                        0xaa1d03e0 // mov xD, x29
                    };
                    assert!(words.iter().any(|word| word & !31 == read));
                }
                TargetArch::X86_64 => {
                    assert!(code.starts_with(&[0x55, 0x48, 0x89, 0xe5])); // push rbp; mov rbp,rsp
                    if name == "callee" {
                        // mov r64, [rbp+8]
                        assert!(code.windows(4).any(|w| w[0] & !4 == 0x48
                            && w[1] == 0x8b
                            && w[2] & 0xc7 == 0x45
                            && w[3] == 8));
                    } else {
                        // mov r64, rbp
                        assert!(
                            code.windows(3)
                                .any(|w| w[0] & !1 == 0x48 && w[1] == 0x89 && w[2] & 0xf8 == 0xe8)
                        );
                    }
                }
                TargetArch::Ptx => unreachable!(),
            }
        }
    }
}

#[test]
fn keep_invalid_programs_invalid() {
    for src in [
        "typedef union { int *i; } A; int f(A); int g(int *p) { return f(p); }",
        "union U { int *i; }; typedef union U T __attribute__((transparent_union)); int f(union U); int g(int *p) { return f(p); }",
        "typedef union { int *i; } A __attribute__((transparent_union)); int f(A); int g(char *p) { return f(p); }",
        "typedef union { int *i; } A __attribute__((transparent_union)); int f(A); int g(void) { return f(1); }",
        "typedef union { int *i; } A __attribute__((transparent_union)); void g(int *p) { A a = p; }",
        "typedef union { int *i; int j; } A __attribute__((transparent_union));",
        "int f(int n) { return __builtin_frame_address(n) != 0; }",
        "void *f(void) { return __builtin_return_address(); }",
        "struct S { unsigned capacity:3; }; int n = __builtin_offsetof(struct S, capacity);",
        "struct S { unsigned capacity:3; }; int n = sizeof(((struct S*)0)->capacity);",
        "struct S { int i; }; int f(void); struct S s = (struct S){ f() };",
        "struct S { int i; }; struct S *s; int *p = &s->i;",
        "_Static_assert(__builtin_types_compatible_p(int, float), \"no\");",
        "int n = __builtin_types_compatible_p(1, 1);",
        "int *p = (int[]){ 1, 2, unknown() };",
        "void f(void) { static int *p = (int[]){ 1 }; }",
        "int x[1]; int y[2]; _Static_assert(__builtin_types_compatible_p(typeof(x),typeof(y)), \"mismatch\");",
    ] {
        for arch in TARGETS {
            assert!(
                compile_pipeline_for_target(&[("bad.c", src)], arch, &SequentialBackend).is_err(),
                "{arch:?}: accepted {src}"
            );
        }
    }
}

const HARNESS: &str = r#"
    struct IN { int family; int extra; };
    struct SA { int family; };
    typedef union { struct SA *sa; struct IN *in; } Arg __attribute__((transparent_union));
    extern int consume(Arg);
    int spill(int a, int b, int c, int d, int e, int f, int g, int h, Arg x) {
        return a+b+c+d+e+f+g+h+x.in->extra;
    }
    extern int caller(void);
    extern int test_union(void);
    extern int test_constants(void);
    int barrier(void) { return 42; }
    int peer(const int *p) { return p ? *p : 7; }
    int main(void) {
        struct IN obj = { 1, 55 };
        if (consume(&obj) != 55) return 16;
        int rc = caller();
        if (!rc) rc = test_union();
        if (!rc) rc = test_constants();
        return rc;
    }
"#;

fn run(arch: TargetArch, cc: &Path, emulator: Option<&Path>) {
    let dir = common::scratch_dir(&format!("ucx-gnu-{arch:?}"));
    let src = [UNIONS, FRAMES, CONSTANTS].join("\n");
    fs::write(dir.join("ucx.o"), object(&compile(arch, &src), arch)).unwrap();
    fs::write(dir.join("harness.c"), HARNESS).unwrap();
    let out = Command::new(cc)
        .current_dir(&dir)
        .args(["-O2", "-fuse-ld=bfd", "harness.c", "ucx.o", "-o", "check"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let exe = dir.join("check");
    let status = if let Some(qemu) = emulator {
        Command::new(qemu).arg(&exe).status()
    } else {
        Command::new(&exe).status()
    }
    .unwrap();
    assert!(status.success(), "{arch:?} {exe:?}: {status}");
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn live_aarch64() {
    if let Some(cc) = common::native_aarch64_gcc() {
        run(TargetArch::AArch64, &cc, None);
    } else {
        common::skip_note("live_aarch64", "no native AArch64 GCC");
    }
}

#[test]
fn live_x86_64() {
    if cfg!(target_arch = "x86_64")
        && let Some(cc) = common::host_tool("gcc")
    {
        return run(TargetArch::X86_64, &cc, None);
    }
    let cc = common::try_resolve_tool(
        "x86_64-unknown-linux-gnu-gcc",
        "/nix/store/cmkz5gp9m4980iml79w9r7ny0bkgz2yr-x86_64-unknown-linux-gnu-gcc-wrapper-16.2.0/bin/x86_64-unknown-linux-gnu-gcc",
    ).or_else(|| common::host_tool("x86_64-linux-gnu-gcc"));
    let qemu = common::try_resolve_tool(
        "qemu-x86_64",
        "/nix/store/hr97iapfja70q1pfyla353zbg9wli46l-qemu-user-11.1.2/bin/qemu-x86_64",
    );
    if let (Some(cc), Some(qemu)) = (cc, qemu) {
        run(TargetArch::X86_64, &cc, Some(&qemu));
    } else {
        common::skip_note("live_x86_64", "no cross GCC and qemu-x86_64");
    }
}
