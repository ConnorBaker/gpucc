// SPDX-License-Identifier: MIT OR Apache-2.0
//! C TLS: inspect ET_REL and link in pure Rust, then verify the ABI against GCC
//! and glibc with concurrent pthreads when native/cross tools are available.
mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use gpucc_ir::algebra::SequentialBackend;
use gpucc_ir::host_inline_asm::prune_unreferenced_host_externs;
use gpucc_ir::mir::MirInst;
use gpucc_ir::{
    EmitOptions, TargetArch, compile_pipeline_for_target, emit_target_artifact_with_options,
};
use gpucc_ld::{LinkerConfig, OutputKind, RawInput, link_raw_inputs};
use object::elf::*;
use object::read::elf::{Dyn, ElfFile64, ProgramHeader};
use object::{Object, ObjectSection, ObjectSymbol, RelocationFlags};

const TARGETS: [TargetArch; 2] = [TargetArch::AArch64, TargetArch::X86_64];

fn object(src: &str, arch: TargetArch, pic: bool, data_sections: bool) -> Vec<u8> {
    let mut p = compile_pipeline_for_target(&[("tls.c", src)], arch, &SequentialBackend)
        .unwrap_or_else(|err| panic!("{arch:?}: {err}\n{src}"));
    p.split.host.data_sections = data_sections;
    emit_target_artifact_with_options(
        &p,
        arch,
        &EmitOptions {
            pic,
            ..Default::default()
        },
    )
    .unwrap()
}

#[test]
fn storage_duration_and_elf_layout() {
    assert_eq!(std::mem::size_of::<MirInst>(), 16);
    let src = r#"
        int ordinary = 3;
        int __thread ucc_log_current_indent = 0;
        int _Thread_local bind_policy;
        __thread int bind_policy = 2;
        __thread int bind_policy;
        extern _Thread_local int bind_policy;
        static __thread int a[4] = {0};
        _Thread_local static struct Pair { int x, y; } p = { 11, 12 };
        thread_local int *ptr = &ordinary;
        _Thread_local const char *s = "tls";
        unsigned __thread static long q = 1, r;
        struct { int v; } thread_local post = { 9 };
        const _Thread_local int c = 9;
        extern __thread int external;
        int f(void) {
            int extern _Thread_local block_ext;
            static __thread struct { int n; } local = { 2 };
            int _Thread_local static first = 4, second;
            return external + block_ext + local.n + first + second;
        }
        int g(void) {
            extern _Thread_local int block_ext;
            return sizeof(({ static int __thread n = 3; n; })) + block_ext;
        }
    "#;
    for arch in TARGETS {
        for split in [false, true] {
            let bytes = object(src, arch, true, split);
            let elf = common::parse_elf64(&bytes);
            let ordinary = elf.defined_symbol("ordinary").unwrap();
            assert_eq!(ordinary.sym_type, STT_OBJECT);
            assert_eq!(elf.sections[ordinary.shndx as usize].name, ".data");
            for name in ["external", "block_ext"] {
                assert_eq!(elf.symbols.iter().filter(|s| s.name == name).count(), 1);
                let sym = elf.symbol(name).unwrap();
                assert_eq!((sym.sym_type, sym.shndx), (STT_TLS, SHN_UNDEF));
                assert!(elf.has_reloc_against(name));
            }
            assert_eq!(
                elf.symbols
                    .iter()
                    .filter(|s| s.name == "bind_policy")
                    .count(),
                1
            );
            for (name, bss, local) in [
                ("ucc_log_current_indent", true, false),
                ("bind_policy", false, false),
                ("a", true, true),
                ("p", false, true),
                ("ptr", false, false),
                ("s", false, false),
                ("q", false, true),
                ("r", true, true),
                ("post", false, false),
                ("c", false, false),
                ("__gpucc_lstat_f_0_local", false, true),
                ("__gpucc_lstat_f_1_first", false, true),
                ("__gpucc_lstat_f_2_second", true, true),
            ] {
                let sym = elf
                    .defined_symbol(name)
                    .unwrap_or_else(|| panic!("{name}: {:?}", elf.symbols));
                assert_eq!(sym.sym_type, STT_TLS, "{name}");
                assert_eq!(sym.bind, if local { STB_LOCAL } else { STB_GLOBAL });
                let sec = &elf.sections[sym.shndx as usize];
                let base = if bss { ".tbss" } else { ".tdata" };
                assert_eq!(
                    sec.name,
                    if split {
                        format!("{base}.{name}")
                    } else {
                        base.into()
                    }
                );
                assert_eq!(sec.sh_type, if bss { SHT_NOBITS } else { SHT_PROGBITS });
                assert_eq!(sec.flags, u64::from(SHF_TLS | SHF_WRITE | SHF_ALLOC));
                assert!(sym.value + sym.size <= sec.size as u64);
                if split {
                    assert_eq!(sym.value, 0);
                }
                if name == "ptr" {
                    assert_eq!(sym.value % 8, 0);
                    assert!(
                        elf.relocs
                            .iter()
                            .any(|r| r.section == format!(".rela{}", sec.name)
                                && r.offset == sym.value
                                && r.symbol == "ordinary"
                                && r.r_type
                                    == if arch == TargetArch::AArch64 {
                                        R_AARCH64_ABS64
                                    } else {
                                        R_X86_64_64
                                    })
                    );
                }
                if name == "p" {
                    let start = sec.offset + sym.value as usize;
                    assert_eq!(&bytes[start..start + 8], &[11, 0, 0, 0, 12, 0, 0, 0]);
                }
            }
            // The anonymous object for a string initializer is *not* TLS.
            assert!(elf.has_section(".rodata"));
        }
    }
}

#[test]
fn tls_nobits_layout_and_pointer_relocations() {
    let src = r#"
        int global_x;
        __thread char zero;
        _Alignas(32) __thread int buf[16384];
        __thread char tag = 1;
        static __thread int *p = &global_x;
    "#;
    for arch in TARGETS {
        for split in [false, true] {
            let bytes = object(src, arch, true, split);
            let elf = common::parse_elf64(&bytes);
            let file = ElfFile64::<object::LittleEndian>::parse(bytes.as_slice()).unwrap();
            let buf = elf.defined_symbol("buf").unwrap();
            let p = elf.defined_symbol("p").unwrap();
            let bss = &elf.sections[buf.shndx as usize];
            let data = &elf.sections[p.shndx as usize];
            assert_eq!(buf.value, if split { 0 } else { 32 });
            assert_eq!(p.value, if split { 0 } else { 8 });
            assert_eq!(p.bind, STB_LOCAL);
            for (section, name, kind, size, align) in [
                (
                    bss,
                    if split { ".tbss.buf" } else { ".tbss" },
                    SHT_NOBITS,
                    buf.value + 65536,
                    32,
                ),
                (
                    data,
                    if split { ".tdata.p" } else { ".tdata" },
                    SHT_PROGBITS,
                    p.value + 8,
                    8,
                ),
            ] {
                assert_eq!(section.name, name);
                assert_eq!(section.sh_type, kind);
                assert_eq!(section.flags, u64::from(SHF_TLS | SHF_ALLOC | SHF_WRITE));
                let sec = file.section_by_name(name).unwrap();
                assert_eq!((sec.size(), sec.align()), (size, align));
                assert_eq!(
                    sec.data().unwrap().len() as u64,
                    if kind == SHT_NOBITS { 0 } else { size }
                );
            }
            // NOBITS does not consume any file bytes, not even for the alignment
            // gap between `zero` and `buf`. The next PROGBITS starts right here.
            let tag = elf.defined_symbol("tag").unwrap();
            assert_eq!(bss.offset, elf.sections[tag.shndx as usize].offset);
            let rela = format!(".rela{}", data.name);
            assert_eq!(elf.section(&rela).unwrap().info, u32::from(p.shndx));
            let abs = if arch == TargetArch::AArch64 {
                R_AARCH64_ABS64
            } else {
                R_X86_64_64
            };
            assert!(elf.relocs.iter().any(|r| r.section == rela
                && r.offset == p.value
                && r.symbol == "global_x"
                && r.r_type == abs
                && r.addend == 0));
        }
    }
}

#[test]
fn prune_unused_extern_tls_like_ordinary_externs() {
    let src = r#"
        extern __thread int unused_tls;
        extern __thread int used_tls;
        extern int unused;
        extern int used;
        int f(void) { return used_tls + used; }
        int layout(void) { return sizeof(unused_tls) + _Alignof(unused_tls); }
    "#;
    for arch in TARGETS {
        let mut p =
            compile_pipeline_for_target(&[("tls.c", src)], arch, &SequentialBackend).unwrap();
        assert_eq!(p.split.host.globals.len(), 4);
        prune_unreferenced_host_externs(&mut p.split.host);
        for pic in [false, true] {
            let bytes = emit_target_artifact_with_options(
                &p,
                arch,
                &EmitOptions {
                    pic,
                    ..Default::default()
                },
            )
            .unwrap();
            let elf = common::parse_elf64(&bytes);
            assert!(!elf.has_symbol("unused"));
            assert!(!elf.has_symbol("unused_tls"));
            for (name, kind) in [("used", STT_NOTYPE), ("used_tls", STT_TLS)] {
                let sym = elf.symbol(name).unwrap();
                assert_eq!((sym.sym_type, sym.shndx), (kind, SHN_UNDEF));
                assert!(elf.has_reloc_against(name));
            }
            assert!(!elf.has_section(".rela.text.layout"));
        }
    }
}

#[test]
fn reject_invalid_storage_and_runtime_initializers() {
    for bad in [
        "int f(void) { __thread int x; return x; }",
        "int f(void) { int _Thread_local x = 4; return x; }",
        "int f(void) { thread_local struct { int n; } x; return x.n; }",
        "int f(void) { extern _Thread_local int x = 1; return x; }",
        "static __thread extern int x;",
        "__thread int f(void);",
        "__thread int x; extern int x;",
        "__thread int x; int f(void) { extern int x; return x; }",
        "__thread int x = 0; thread_local int x = 1;",
        "int f(_Thread_local int x);",
        "void f(__thread int x);",
        "void f(int _Thread_local x) {}",
        "void f(int _Thread_local);",
        "void f(int __thread[static 3]);",
        "void f(int (*cb)(int _Thread_local));",
        "typedef __thread int X;",
        "__thread typedef int T;",
        "typedef int _Thread_local;",
        "struct S { int __thread; };",
        "struct Bad { __thread int x; };",
        "union Bad { _Thread_local int x; };",
        "extern int x; int f(void) { extern __thread int x; return x; }",
        "__thread int x; thread_local int *p = &x;",
        "int f(void); _Thread_local int x = f();",
        "int f(void) { static __thread void *p = &p; return p != 0; }",
        "int f(void) { for (static __thread int x = 0; x < 2; ++x) {} return 0; }",
        "static static _Thread_local int x;",
        "__thread int * __thread p;",
        "int x, __thread y;",
        "__thread int x, __thread y;",
        "int x __thread;",
        "int f(void) { extern __thread int x[]; return sizeof(x); }",
    ] {
        assert!(
            compile_pipeline_for_target(&[("bad.c", bad)], TARGETS[0], &SequentialBackend).is_err(),
            "{bad}"
        );
    }
}

#[test]
fn tls_redeclarations_require_compatible_types_and_linkage() {
    for bad in [
        "extern __thread int x; __thread long x;",
        "__thread int x; extern __thread long x;",
        "extern __thread int x; extern _Thread_local int *x;",
        "__thread int x[4]; extern __thread int x[3];",
        "__thread int x[4]; extern __thread int x[0];",
        "extern __thread int x; static __thread int x;",
        "__thread int x; int x(void);",
        "__thread int x; int f(void) { extern __thread long x; return x; }",
        "int f(void) { static __thread int x; static __thread int x; return x; }",
        "int f(void) { extern __thread int x; static __thread int x; return x; }",
        "int f(void) { static __thread int x; int x; return x; }",
        "int f(int x) { static __thread int x; return x; }",
        "int x; extern __thread int y __attribute__((alias(\"x\")));",
    ] {
        assert!(
            compile_pipeline_for_target(&[("bad.c", bad)], TARGETS[0], &SequentialBackend).is_err(),
            "{bad}"
        );
    }
    let valid = r#"
        static __thread int y;
        extern _Thread_local int y;
        extern __thread int x[];
        __thread int x[4];
        extern _Thread_local int x[];
        _Static_assert(sizeof(x) == 16, "extern must retain complete type");
        int f(void) {
            extern __thread int y;
            extern _Thread_local int y;
            { static __thread int y = 2; y++; }
            return y + x[3];
        }
    "#;
    let bytes = object(valid, TARGETS[0], true, false);
    let elf = common::parse_elf64(&bytes);
    assert_eq!(elf.defined_symbol("x").unwrap().size, 16);
    assert_eq!(elf.defined_symbol("y").unwrap().bind, STB_LOCAL);
    assert!(elf.defined_symbol("__gpucc_lstat_f_0_y").is_some());
}

#[test]
fn tls_alignment_is_a_property_of_the_object_not_the_type() {
    let src = r#"
        _Alignas(32) _Thread_local int t;
        _Thread_local int t = 9;
        _Static_assert(_Alignof(t) == 32, "declaration alignment");
        _Static_assert(sizeof(t) == 4 && _Alignof(int) == 4, "type layout");
        int check(void) {
            { static __thread short t __attribute__((aligned(16))) = _Alignof(t);
              _Static_assert(_Alignof(t) == 16, "shadowing TLS object");
              { extern __thread int t;
                _Static_assert(_Alignof(t) == 32, "extern names file-scope object"); } }
            { char t; _Static_assert(_Alignof(t) == 1, "shadowing auto"); }
            _Static_assert(_Alignof(t) == 32 && sizeof(t) == 4, "file-scope layout restored");
            return __alignof__(t) + sizeof(t);
        }
    "#;
    for arch in TARGETS {
        let bytes = object(src, arch, true, true);
        let file = ElfFile64::<object::LittleEndian>::parse(bytes.as_slice()).unwrap();
        assert_eq!(file.section_by_name(".tdata.t").unwrap().align(), 32);
        let local = file
            .section_by_name(".tdata.__gpucc_lstat_check_0_t")
            .unwrap();
        assert_eq!(local.align(), 16);
        assert_eq!(local.data().unwrap(), &[16, 0]);
        assert!(file.section_by_name(".rela.text.check").is_none());
    }
}

#[test]
fn executable_models_and_descriptor_relaxation() {
    for arch in TARGETS {
        let (le, ie, desc): (&[u32], &[u32], &[u32]) = match arch {
            TargetArch::AArch64 => (
                &[
                    R_AARCH64_TLSLE_ADD_TPREL_HI12,
                    R_AARCH64_TLSLE_ADD_TPREL_LO12_NC,
                ],
                &[
                    R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21,
                    R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC,
                ],
                &[
                    R_AARCH64_TLSDESC_ADR_PAGE21,
                    R_AARCH64_TLSDESC_LD64_LO12,
                    R_AARCH64_TLSDESC_ADD_LO12,
                    R_AARCH64_TLSDESC_CALL,
                ],
            ),
            TargetArch::X86_64 => (
                &[R_X86_64_TPOFF32],
                &[R_X86_64_GOTTPOFF],
                &[R_X86_64_GOTPC32_TLSDESC, R_X86_64_TLSDESC_CALL],
            ),
            _ => unreachable!(),
        };
        for pic in [false, true] {
            let src = "__thread int own = 2; extern __thread int other; int _start(void) { return own + other; }";
            let bytes = object(src, arch, pic, false);
            let elf = common::parse_elf64(&bytes);
            for (name, model) in [("own", le), ("other", ie)] {
                let relocs: Vec<_> = elf
                    .relocs
                    .iter()
                    .filter(|r| r.symbol == name)
                    .map(|r| r.r_type)
                    .collect();
                assert_eq!(relocs, if pic { desc } else { model });
            }
            let inputs = [
                RawInput {
                    name: "main.o".into(),
                    bytes,
                },
                RawInput {
                    name: "other.o".into(),
                    bytes: object("_Thread_local int other;", arch, pic, true),
                },
            ];
            for output_kind in [OutputKind::StaticExec, OutputKind::PieExec] {
                let out = link_raw_inputs(
                    &inputs,
                    &LinkerConfig {
                        output_kind,
                        ..Default::default()
                    },
                )
                .unwrap();
                let linked = common::parse_elf64(&out.bytes);
                assert!(linked.has_section(".tdata") && linked.has_section(".tbss"));
                assert!(!linked.has_symbol("__tls_get_addr"));
                if pic {
                    // Both definitions are in the output. Verify that the linker
                    // rewrote each resolver call to LE, even for the input extern.
                    let exe =
                        ElfFile64::<object::LittleEndian>::parse(out.bytes.as_slice()).unwrap();
                    let start = exe.symbol_by_name("_start").unwrap();
                    let text = exe
                        .section_by_index(start.section_index().unwrap())
                        .unwrap();
                    let code = text
                        .data_range(start.address(), start.size())
                        .unwrap()
                        .unwrap();
                    let calls = elf
                        .relocs
                        .iter()
                        .filter(|r| r.r_type == *desc.last().unwrap());
                    for call in calls {
                        let off = call.offset as usize;
                        if arch == TargetArch::AArch64 {
                            let word = u32::from_le_bytes(code[off..off + 4].try_into().unwrap());
                            assert_eq!(word & !0x1fffe0, 0xf2a00000); // movk x0, #hi, lsl #16
                        } else {
                            assert_eq!(&code[off..off + 2], &[0x66, 0x90]); // xchg %ax,%ax
                        }
                    }
                }
            }
        }
    }
}

// Large enough to force dynamic TLS allocation in a late-loaded module. Include
// a normal address relocation inside the TLS initialization image, too.
const DSO: &str = r#"
int __thread ucc_log_current_indent = 0;
__thread int bind_policy = 2;
struct State { int n, tag; };
_Thread_local static struct State state = { 13, 31 };
static thread_local int lane[3] = { 7, 8, 9 };
_Alignas(16) static __thread int scratch[16384];
static int initial = 17;
static _Thread_local int *address = &initial;
int *indent_addr(void) { return &ucc_log_current_indent; }
int get_indent(int delta) { return ucc_log_current_indent + delta; }
int add_tls_and_args(int a, int b) {
    return a + b + ucc_log_current_indent + bind_policy;
}
int add_tls_and_three_args(int a, int b, int c) {
    return a + b + c + ucc_log_current_indent + bind_policy;
}
int stack_live(int a, int b, int c) {
    int keep[3] = {a, b, c};
    static __thread int counter = 7, ticks;
    counter += 3;
    ticks += 1;
    return keep[0] - keep[1] + keep[2] + counter + ticks;
}
int change(int prev, int next) {
    _Alignas(16) static __thread int counter = 7;
    static __thread int ticks;
    if (ucc_log_current_indent != prev || bind_policy != 2 + prev) return 11;
    if (state.n != 13 + prev || state.tag != 31) return 12;
    if (lane[1] != 8 + prev || scratch[16383] != prev) return 13;
    if (counter != 7 + prev || ticks != prev || *address != 17) return 14;
    if (sizeof(ucc_log_current_indent) != 4 || _Alignof(ucc_log_current_indent) != 4) return 17;
    if (_Alignof(counter) != 16 || __alignof__(scratch) != 16 || sizeof(scratch) != 65536) return 18;
    if (((unsigned long)&counter % 16) || ((unsigned long)scratch % 16)) return 19;
    int delta = next - prev;
    ucc_log_current_indent = next;
    bind_policy += delta;
    state.n += delta;
    lane[1] += delta;
    scratch[16383] = next;
    counter += delta;
    ticks += delta;
    return 0;
}
"#;

#[test]
fn pic_leaf_frames_and_function_local_symbols() {
    for arch in TARGETS {
        for split in [false, true] {
            let bytes = object(DSO, arch, true, split);
            let elf = common::parse_elf64(&bytes);
            for (id, local, base) in [(0, "counter", ".tdata"), (1, "ticks", ".tbss")] {
                let locals = ["stack_live", "change"].map(|func| {
                    let name = format!("__gpucc_lstat_{func}_{id}_{local}");
                    let sym = elf.defined_symbol(&name).unwrap();
                    assert_eq!((sym.sym_type, sym.bind), (STT_TLS, STB_LOCAL));
                    let section = &elf.sections[sym.shndx as usize];
                    assert_eq!(
                        section.name,
                        if split {
                            format!("{base}.{name}")
                        } else {
                            base.into()
                        }
                    );
                    assert!(
                        elf.relocs
                            .iter()
                            .any(|r| r.section == format!(".rela.text.{func}") && r.symbol == name)
                    );
                    (sym.shndx, sym.value)
                });
                assert_ne!(locals[0], locals[1]);
            }
            // No ordinary call triggers a save here. The descriptor itself must
            // preserve the return path even when external execution is unavailable.
            let section = elf.section(".text.get_indent").unwrap();
            let code = &bytes[section.offset..section.offset + section.size];
            if arch == TargetArch::AArch64 {
                let mut words = code
                    .chunks_exact(4)
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap()));
                for insn in [0xa9007bfd, 0xd63f0020, 0xa9407bfd, 0xd65f03c0] {
                    // stp x29,x30,[sp]; blr x1; ldp x29,x30,[sp]; ret
                    assert!(words.any(|word| word == insn), "missing {insn:#x}");
                }
            } else {
                assert!(code.starts_with(&[0x55, 0x48, 0x89, 0xe5])); // push rbp; mov rbp,rsp
                assert!(code.windows(2).any(|b| b == [0xff, 0x10])); // call *(%rax)
                assert!(code.ends_with(&[0x5d, 0xc3])); // pop rbp; ret
            }
        }
    }
}

#[test]
fn shared_tls_image_and_dynamic_resolvers() {
    for arch in TARGETS {
        let input = RawInput {
            name: "dso.o".into(),
            bytes: object(DSO, arch, true, true),
        };
        // A 64 KiB .tbss object should cost no file payload.
        assert!(input.bytes.len() < 16384);
        let config = LinkerConfig {
            output_kind: OutputKind::SharedLib,
            ..Default::default()
        };
        let out = link_raw_inputs(&[input], &config).unwrap();
        let file = ElfFile64::<object::LittleEndian>::parse(out.bytes.as_slice()).unwrap();
        let endian = file.endian();
        let headers = file.elf_program_headers();
        let tls = headers.iter().find(|p| p.p_type(endian) == PT_TLS).unwrap();
        assert!(tls.p_filesz(endian) > 0);
        assert!(tls.p_memsz(endian) >= tls.p_filesz(endian) + 65536);
        let dynamic = headers
            .iter()
            .find_map(|p| p.dynamic(endian, out.bytes.as_slice()).unwrap())
            .unwrap();
        assert!(!dynamic.iter().any(|d| d.tag32(endian) == Some(DT_FLAGS)
            && d.d_val(endian) & u64::from(DF_STATIC_TLS) != 0));
        let desc = if arch == TargetArch::AArch64 {
            R_AARCH64_TLSDESC
        } else {
            R_X86_64_TLSDESC
        };
        assert!(
            file.dynamic_relocations()
                .unwrap()
                .any(|(_, r)| r.flags() == RelocationFlags::Elf { r_type: desc })
        );
    }
}

const EXE: &str = r#"
extern __thread int ucc_log_current_indent;
_Thread_local int app = 42;
int from_app(int prev, int next, int *ptr) {
    extern thread_local int gcc_tls;
    if (&ucc_log_current_indent != ptr || *ptr != next) return 21;
    if (app != 42 + prev || gcc_tls != 56 + prev) return 22;
    app += next - prev;
    gcc_tls += next - prev;
    return 0;
}
"#;

const HARNESS: &str = r#"
#include <pthread.h>
#include <stdint.h>
#include <unistd.h>
#ifdef LATE
#include <dlfcn.h>
static int *(*indent_addr)(void);
static int (*change)(int, int);
static int (*get_indent)(int);
static int (*add_tls_and_args)(int, int);
static int (*add_tls_and_three_args)(int, int, int);
static int (*stack_live)(int, int, int);
#else
extern int *indent_addr(void);
extern int change(int, int);
extern int get_indent(int);
extern int add_tls_and_args(int, int);
extern int add_tls_and_three_args(int, int, int);
extern int stack_live(int, int, int);
extern int from_app(int, int, int *);
extern __thread int ucc_log_current_indent, bind_policy, app;
__thread int gcc_tls = 56;
#endif
static pthread_barrier_t barrier;
static int *addresses[5];
static int calls[5];
static void check(int prev, int next, int slot) {
    // Keep live arguments across the very first (dynamic allocation) resolver,
    // then exercise the same functions with distinct per-thread TLS values.
    if (add_tls_and_args(103, -71) != 34 + 2*prev) _exit(40);
    if (add_tls_and_three_args(-17, slot, 53) != 38 + slot + 2*prev) _exit(41);
    if (get_indent(-23) != prev - 23) _exit(42);
    if (stack_live(73, -4, slot) != 84 + slot + 4*++calls[slot]) _exit(43);
    if (!addresses[slot]) addresses[slot] = indent_addr();
    int err = change(prev, next);
    if (err) _exit(err);
    if (addresses[slot] != indent_addr() || *addresses[slot] != next) _exit(15);
#ifndef LATE
    if (bind_policy != 2 + next || &ucc_log_current_indent != addresses[slot]) _exit(16);
    err = from_app(prev, next, addresses[slot]);
    if (err) _exit(err);
    if (app != 42 + next || gcc_tls != 56 + next) _exit(23);
#endif
}
static void *worker(void *arg) {
    int i = (int)(intptr_t)arg;
    pthread_barrier_wait(&barrier);
    check(0, i, i);
    pthread_barrier_wait(&barrier);
    pthread_barrier_wait(&barrier);
    check(i, i+10, i);
    check(i+10, 0, i);
    return 0;
}
int main(void) {
    alarm(15);
    pthread_t t[4];
    if (pthread_barrier_init(&barrier, 0, 5)) return 31;
    for (int i = 0; i < 4; i++)
        if (pthread_create(&t[i], 0, worker, (void *)(intptr_t)(i+1))) return 32;
#ifdef LATE
    void *dso = dlopen("./libtls_fixture.so", RTLD_NOW | RTLD_LOCAL);
    if (!dso) return 33;
    indent_addr = dlsym(dso, "indent_addr");
    change = dlsym(dso, "change");
    get_indent = dlsym(dso, "get_indent");
    add_tls_and_args = dlsym(dso, "add_tls_and_args");
    add_tls_and_three_args = dlsym(dso, "add_tls_and_three_args");
    stack_live = dlsym(dso, "stack_live");
    if (!indent_addr || !change || !get_indent || !add_tls_and_args ||
        !add_tls_and_three_args || !stack_live) return 34;
#endif
    check(0, 41, 0);
    pthread_barrier_wait(&barrier);
    pthread_barrier_wait(&barrier);
    for (int i = 1; i <= 4; i++) {
        if (*addresses[i] != i) return 35;
        for (int j = 0; j < i; j++) if (addresses[i] == addresses[j]) return 36;
    }
    pthread_barrier_wait(&barrier);
    for (int i = 0; i < 4; i++) if (pthread_join(t[i], 0)) return 37;
    check(41, 0, 0);
    return 0;
}
"#;

fn checked(cmd: &mut Command) -> Output {
    let mut tries = 0u32;
    let out = loop {
        match cmd.output() {
            Ok(out) => break out,
            Err(e) if e.raw_os_error() == Some(26) && tries < 40 => {
                tries += 1;
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Err(e) => panic!("{cmd:?}: {e}"),
        }
    };
    assert!(
        out.status.success(),
        "{cmd:?}: {}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

fn run_threads(arch: TargetArch, cc: &Path, qemu: Option<&Path>) {
    let dir = common::scratch_dir(&format!("c-elf-tls-{arch:?}"));
    let gcc = || {
        let mut c = Command::new(cc);
        c.current_dir(&dir)
            .args(["-O2", "-pthread", "-fuse-ld=bfd"]);
        c
    };
    let gcc_file = |name: &str| {
        let out = checked(gcc().arg(format!("-print-file-name={name}")));
        PathBuf::from(String::from_utf8(out.stdout).unwrap().trim())
            .canonicalize()
            .unwrap()
    };
    let libc = gcc_file("libc.so.6");
    let interp = gcc_file(if arch == TargetArch::AArch64 {
        "ld-linux-aarch64.so.1"
    } else {
        "ld-linux-x86-64.so.2"
    });
    let run = |exe: &str| {
        let path = dir.join(exe);
        let mut cmd = if let Some(qemu) = qemu {
            let mut cmd = Command::new(qemu);
            cmd.arg(path);
            cmd
        } else {
            Command::new(path)
        };
        checked(cmd.current_dir(&dir));
    };
    let so = "libtls_fixture.so";
    fs::write(dir.join("harness.c"), HARNESS).unwrap();
    fs::write(dir.join("lib.o"), object(DSO, arch, true, true)).unwrap();
    checked(gcc().args(["-DLATE", "harness.c", "-ldl", "-o", "late"]));
    for gpucc_ld in [true, false] {
        if gpucc_ld {
            gpucc_ld::link_files(
                &[dir.join("lib.o")],
                dir.join(so),
                &LinkerConfig {
                    output_kind: OutputKind::SharedLib,
                    soname: Some(so.into()),
                    ..Default::default()
                },
            )
            .unwrap();
        } else {
            checked(gcc().args([
                "-shared",
                "lib.o",
                "-Wl,-soname,libtls_fixture.so",
                "-o",
                so,
            ]));
        }
        eprintln!("{arch:?} gpucc_ld={gpucc_ld}: dlopen after pthread_create");
        run("late");
        for pic in [true, false] {
            eprintln!("{arch:?} gpucc_ld={gpucc_ld}: pic={pic} 4 pthreads");
            fs::write(dir.join("app.o"), object(EXE, arch, pic, false)).unwrap();
            checked(gcc().args([
                if pic { "-fPIE" } else { "-fno-pie" },
                "-c",
                "harness.c",
                "-o",
                "harness.o",
            ]));
            if gpucc_ld {
                let crt = gcc_file(if pic { "Scrt1.o" } else { "crt1.o" });
                let cfg = LinkerConfig {
                    output_kind: if pic {
                        OutputKind::PieExec
                    } else {
                        OutputKind::DynamicExec
                    },
                    dynamic_linker: Some(interp.display().to_string()),
                    rpaths: vec![
                        dir.display().to_string(),
                        libc.parent().unwrap().display().to_string(),
                    ],
                    ..Default::default()
                };
                gpucc_ld::link_files(
                    &[
                        crt,
                        dir.join("harness.o"),
                        dir.join("app.o"),
                        dir.join(so),
                        libc.clone(),
                        interp.clone(),
                    ],
                    dir.join("app"),
                    &cfg,
                )
                .unwrap();
            } else {
                checked(gcc().args([
                    if pic { "-pie" } else { "-no-pie" },
                    "harness.o",
                    "app.o",
                    so,
                    "-Wl,-rpath,$ORIGIN",
                    "-o",
                    "app",
                ]));
            }
            run("app");
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn pthreads_aarch64() {
    if let Some(cc) = common::native_aarch64_gcc() {
        run_threads(TargetArch::AArch64, &cc, None);
    } else {
        common::skip_note("pthreads_aarch64", "no native AArch64 GCC");
    }
}

#[test]
fn pthreads_x86_64() {
    if cfg!(target_arch = "x86_64")
        && let Some(cc) = common::host_tool("gcc")
    {
        return run_threads(TargetArch::X86_64, &cc, None);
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
        run_threads(TargetArch::X86_64, &cc, Some(&qemu));
    } else {
        common::skip_note("pthreads_x86_64", "no cross GCC and qemu-x86_64");
    }
}
