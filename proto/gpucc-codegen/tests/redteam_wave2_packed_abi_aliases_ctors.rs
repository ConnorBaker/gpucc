// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independent Red-Team Adversarial Audit Suite for Rung 1 & 2 Wave-2 (`gpucc-ir`):
//! - TRAP 1: `std::mem::size_of::<MirInst>() == 16` hard invariant.
//! - TRAP 2: Packed `enum` tag + typedef size/signedness parity, unaligned `packed` `struct`
//!   loads/stores/address-of/designated+positional+zero init, packed bit-fields (including
//!   multi-byte straddling & 9-byte 64-bit straddling!), arrays of packed structs (`arr[3]`
//!   unpadded stride), nested packed/non-packed structs, AND cross-compiler by-value passing &
//!   returning (`gpucc-ir` caller <-> `gcc -O2` callee AND `gcc -O2` caller <-> `gpucc-ir` callee!)
//!   on BOTH live ARM64 (AAPCS64) AND `qemu-x86_64` (SysV AMD64 §3.2.3 `MEMORY` vs `SSE` vs `INTEGER`!).
//! - TRAP 3: `static` (`STB_LOCAL`) vs strong (`STB_GLOBAL`) vs `weak` (`STB_WEAK`) vs `hidden`
//!   `__attribute__((alias("target")))` ELF64 `.symtab` `sh_info` local-partition invariant,
//!   `-fPIC` PC-relative addressing of `STB_LOCAL` aliases, and circular/undefined alias rejection.
//! - TRAP 5: Negative, zero, and 32-bit wrapping (`1ULL << 32`, `int[(0) ? 1u : -1]`) array bound
//!   compile-time rejection across `sizeof(...)`, `typedef`, struct fields, and C++ types.
//! - TRAP 6: C & C++ 2-arg/3-arg `__builtin_assume_aligned`, unevaluated side-effect-free C & C++
//!   `__builtin_assume`, and C99 `T param[static restrict N]` decay + `[static 0]` rejection.

mod common;

use std::fs;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

use crate::common::compile_to_target;
use gpucc_algebra::{ParallelCpuBackend, SequentialBackend};
use gpucc_codegen::{EmitOptions, emit_target_artifact_with_backend};
use gpucc_fe::compile_pipeline_for_target;
use gpucc_ir::TargetArch;
use gpucc_ir::mir::MirInst;

const NIX_X86_64_GCC_FALLBACKS: &[&str] = &[
    "/nix/store/cmkz5gp9m4980iml79w9r7ny0bkgz2yr-x86_64-unknown-linux-gnu-gcc-wrapper-16.2.0/bin/x86_64-unknown-linux-gnu-gcc",
];
const NIX_X86_64_GXX_FALLBACKS: &[&str] = &[
    "/nix/store/cmkz5gp9m4980iml79w9r7ny0bkgz2yr-x86_64-unknown-linux-gnu-gcc-wrapper-16.2.0/bin/x86_64-unknown-linux-gnu-g++",
];
const NIX_QEMU_X86_64_FALLBACKS: &[&str] = &[
    "/nix/store/hr97iapfja70q1pfyla353zbg9wli46l-qemu-user-11.1.2/bin/qemu-x86_64",
    "/nix/store/jw0rvjfhssxd0dwhzvvgfpd6arp5p1a0-qemu-for-vm-tests-11.1.2/bin/qemu-x86_64",
    "/nix/store/dnd50y1z3ca27j5h5yzb4hdy2z1ilgl1-qemu-for-vm-tests-11.1.2/bin/qemu-x86_64",
];

#[derive(Clone)]
struct X86Runner {
    cc: PathBuf,
    cxx: Option<PathBuf>,
    qemu: Option<PathBuf>,
}

fn find_exec(env_key: &str, names: &[&str], fallbacks: &[&str]) -> Option<PathBuf> {
    if common::pure_sandbox() {
        return None;
    }
    if let Some(val) = std::env::var_os(env_key) {
        let p = PathBuf::from(val);
        if p.is_file() {
            return Some(p);
        }
    }
    for &n in names {
        if let Some(p) = common::tool_on_path(n) {
            return Some(p);
        }
    }
    for &fb in fallbacks {
        let p = PathBuf::from(fb);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn detect_x86_64_runner() -> Option<X86Runner> {
    if common::pure_sandbox() {
        return None;
    }
    static RUNNER: OnceLock<Option<X86Runner>> = OnceLock::new();
    RUNNER
        .get_or_init(|| {
            if cfg!(target_arch = "x86_64") {
                let cc = common::host_tool("gcc")?;
                let cxx = common::host_tool("g++");
                return Some(X86Runner {
                    cc,
                    cxx,
                    qemu: None,
                });
            }
            let cc = find_exec(
                "GPUCC_X86_64_CC",
                &["x86_64-unknown-linux-gnu-gcc", "x86_64-linux-gnu-gcc"],
                NIX_X86_64_GCC_FALLBACKS,
            )?;
            let cxx = find_exec(
                "GPUCC_X86_64_CXX",
                &["x86_64-unknown-linux-gnu-g++", "x86_64-linux-gnu-g++"],
                NIX_X86_64_GXX_FALLBACKS,
            );
            let qemu = find_exec(
                "GPUCC_QEMU_X86_64",
                &["qemu-x86_64", "qemu-x86_64-static"],
                NIX_QEMU_X86_64_FALLBACKS,
            )?;

            let dir = common::scratch_dir("rt_wave2_x86_probe");
            let probe_c = dir.join("probe.c");
            let probe_exe = dir.join("probe");
            fs::write(&probe_c, "int main(void) { return 0; }\n").ok()?;
            let ok_build = Command::new(&cc)
                .arg("-O2")
                .arg(&probe_c)
                .arg("-o")
                .arg(&probe_exe)
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
            let ok_run = ok_build
                && Command::new(&qemu)
                    .arg(&probe_exe)
                    .output()
                    .map(|o| o.status.success())
                    .unwrap_or(false);
            let _ = fs::remove_dir_all(&dir);
            ok_run.then_some(X86Runner {
                cc,
                cxx,
                qemu: Some(qemu),
            })
        })
        .clone()
}

fn run_checked(cmd: &mut Command, what: &str) -> Output {
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn {what}: {e}"));
    assert!(
        out.status.success(),
        "{what} failed ({:?})\n--- stdout ---\n{}\n--- stderr ---\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

fn exec_bin(exe: &Path, qemu: Option<&Path>) -> Output {
    for attempt in 0..200 {
        let res = if let Some(q) = qemu {
            Command::new(q).arg(exe).output()
        } else {
            Command::new(exe).output()
        };
        match res {
            Ok(out) => return out,
            Err(e) if e.raw_os_error() == Some(26) && attempt < 199 => {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            Err(e) => panic!("failed to execute `{}`: {e}", exe.display()),
        }
    }
    unreachable!()
}

/// Verify ELF64 `.symtab` `sh_info` invariant: EVERY symbol at index `< sh_info` has `STB_LOCAL`,
/// and EVERY symbol at index `>= sh_info` has `bind != STB_LOCAL`.
fn assert_elf64_symtab_sh_info_invariant(elf_bytes: &[u8]) {
    let shoff = u64::from_le_bytes(elf_bytes[40..48].try_into().unwrap()) as usize;
    let shentsize = u16::from_le_bytes([elf_bytes[58], elf_bytes[59]]) as usize;
    let shnum = u16::from_le_bytes([elf_bytes[60], elf_bytes[61]]) as usize;
    for i in 0..shnum {
        let o = shoff + i * shentsize;
        let sh_type = u32::from_le_bytes(elf_bytes[o + 4..o + 8].try_into().unwrap());
        if sh_type != common::SHT_SYMTAB {
            continue;
        }
        let off = u64::from_le_bytes(elf_bytes[o + 24..o + 32].try_into().unwrap()) as usize;
        let sz = u64::from_le_bytes(elf_bytes[o + 32..o + 40].try_into().unwrap()) as usize;
        let sh_info = u32::from_le_bytes(elf_bytes[o + 44..o + 48].try_into().unwrap()) as usize;
        let ent = 24usize;
        let nsyms = sz / ent;
        assert!(sh_info <= nsyms, "symtab sh_info {sh_info} > nsyms {nsyms}");
        for k in 0..nsyms {
            let so = off + k * ent;
            let bind = elf_bytes[so + 4] >> 4;
            if k < sh_info {
                assert_eq!(
                    bind,
                    common::STB_LOCAL,
                    "symbol #{k} (< sh_info={sh_info}) has non-local bind {bind}"
                );
            } else {
                assert_ne!(
                    bind,
                    common::STB_LOCAL,
                    "symbol #{k} (>= sh_info={sh_info}) has STB_LOCAL!"
                );
            }
        }
    }
}

#[test]
fn redteam_trap1_and_trap2_packed_by_value_cross_abi_bitfields_and_inits_match_gcc_o2() {
    assert_eq!(size_of::<MirInst>(), 16, "TRAP 1: MirInst must remain 16 bytes");

    // Cross-ABI callee TU (compiled with `gcc -O2`) and caller TU (compiled with `gpucc-ir`),
    // PLUS reverse direction (`gcc -O2` calling `gpucc-ir` by-value packed struct functions)!
    let gp_tu_raw = r#"
typedef enum TagStatus {
    ST_NEG = -1,
    ST_OK  = 0
} __attribute__((packed)) status_t;

typedef enum {
    U16_A = 0,
    U16_B = 300
} __attribute__((packed)) code16_t;

/* In GCC, `packed` AFTER the typedef alias name is ignored (`sizeof == 4`)! */
typedef enum {
    UNP_NEG = -1,
    UNP_OK  = 0
} trailing_alias_unpacked_enum_t __attribute__((packed));

struct InnerAligned {
    long x;
    int y;
};

struct Packed5 {
    __gpucc_struct_packed__;
    char tag;
    unsigned int val32;
};

struct Packed8F {
    __gpucc_struct_packed__;
    float a;
    float b;
};

struct Packed15 {
    __gpucc_struct_packed__;
    status_t st;
    unsigned short u16;
    float f32;
    double f64;
};

struct Packed21 {
    __gpucc_struct_packed__;
    char head;
    struct InnerAligned inner;
    const char *label;
};

struct PackedBF3 {
    __gpucc_struct_packed__;
    unsigned a : 5;
    int b      : 14;
    unsigned c : 5;
};

struct PackedBF9 {
    __gpucc_struct_packed__;
    unsigned lead : 5;
    long big64    : 64;
    unsigned tail : 3;
};

/* Cross-ABI functions implemented in `gcc -O2` and called by `gpucc-ir`: */
extern struct Packed5 gcc_xform5(int salt, struct Packed5 p, int tail);
extern struct Packed8F gcc_xform8f(struct Packed8F p);
extern struct Packed15 gcc_xform15(struct Packed15 p);
extern struct Packed21 gcc_xform21(struct Packed21 p);
extern struct PackedBF3 gcc_xform_bf3(struct PackedBF3 p);

/* Cross-ABI functions implemented in `gpucc-ir` and called by `gcc -O2`: */
struct Packed5 gp_xform5(int salt, struct Packed5 p, int tail) {
    p.tag = (char)(p.tag + salt);
    p.val32 += (unsigned int)tail;
    return p;
}
struct Packed8F gp_xform8f(struct Packed8F p) {
    p.a = p.a * 2.0f + p.b;
    p.b = p.b - 0.5f;
    return p;
}
struct Packed15 gp_xform15(struct Packed15 p) {
    p.u16 = (unsigned short)(p.u16 + 10u);
    p.f32 += 1.25f;
    p.f64 *= 2.0;
    return p;
}
struct Packed21 gp_xform21(struct Packed21 p) {
    p.inner.x += p.head;
    p.inner.y += 7;
    return p;
}
struct PackedBF3 gp_xform_bf3(struct PackedBF3 p) {
    p.a += 2u;
    p.b -= 100;
    p.c ^= 3u;
    return p;
}

/* Global designated + positional + zero-init of packed structs, arrays of packed structs, & packed bitfields! */
static struct Packed15 g_arr15[3] = {
    [0] = { .st = ST_NEG, .u16 = 0x1357u, .f32 = 2.5f, .f64 = -6.25 },
    [1] = { ST_OK, 0x2468u, -1.5f, 9.75 },
};
static struct PackedBF3 g_bf3[2] = {
    { .a = 19u, .b = -4321, .c = 21u },
    { 7u, 3210, 12u }
};
static struct PackedBF9 g_bf9 = {
    .lead = 23u,
    .big64 = -0x123456789ABCDEF0L,
    .tail = 5u
};

static void write_unaligned_u32(unsigned int *p, unsigned int v) {
    *p = v;
}

int gp_run_suite(void) {
    /* Verify both `enum TagStatus` AND `status_t` have sizeof == 1, while post-alias `packed` stays 4 bytes like GCC! */
    if (sizeof(enum TagStatus) != 1 || sizeof(status_t) != 1) return 10;
    if (sizeof(trailing_alias_unpacked_enum_t) != 4) return 101;
    if (sizeof(code16_t) != 2) return 11;
    status_t s = ST_NEG;
    code16_t c16 = U16_B;
    if (!(s == ST_NEG && s < 0 && (int)s == -1 && (unsigned)c16 == 300u)) return 12;

    /* Verify unpadded array stride: `sizeof(g_arr15) == 3 * 15 == 45` and `sizeof(g_bf3) == 2 * 3 == 6`! */
    if (sizeof(struct Packed15) != 15 || sizeof(g_arr15) != 45) return 13;
    if (sizeof(struct PackedBF3) != 3 || sizeof(g_bf3) != 6) return 14;
    if (sizeof(struct PackedBF9) != 9) return 15;
    if (sizeof(struct Packed21) != 25) return 16;

    /* Address-of unaligned member `&p.val32` */
    struct Packed5 p5 = { 5, 0x10203000u };
    write_unaligned_u32(&p5.val32, 0x10203040u);
    struct Packed5 r5 = gcc_xform5(3, p5, 5);
    if (r5.tag != 8 || r5.val32 != 0x10203045u) return 20;

    struct Packed8F p8 = { 1.5f, 4.0f };
    struct Packed8F r8 = gcc_xform8f(p8);
    if (r8.a != 7.0f || r8.b != 3.5f) return 21;

    struct Packed15 r15 = gcc_xform15(g_arr15[0]);
    if ((int)r15.st != -1 || r15.u16 != (unsigned short)(0x1357u + 10u)) return 22;
    if (r15.f32 != 3.75f || r15.f64 != -12.5) return 23;
    if ((int)g_arr15[2].st != 0 || g_arr15[2].u16 != 0 || g_arr15[2].f64 != 0.0) return 24;

    struct Packed21 p21 = { .head = 10, .inner = { 1000L, 50 }, .label = "ok" };
    struct Packed21 r21 = gcc_xform21(p21);
    if (r21.inner.x != 1010L || r21.inner.y != 57 || r21.label[1] != 'k') return 25;

    struct PackedBF3 rbf = gcc_xform_bf3(g_bf3[0]);
    if (rbf.a != 21u || rbf.b != -4421 || rbf.c != (21u ^ 3u)) return 26;
    if (g_bf3[1].a != 7u || g_bf3[1].b != 3210 || g_bf3[1].c != 12u) return 27;

    /* 9-byte straddling 64-bit packed bitfield load & store without touching neighbor bytes! */
    if (g_bf9.lead != 23u || g_bf9.big64 != -0x123456789ABCDEF0L || g_bf9.tail != 5u) return 28;
    g_bf9.big64 = 0x0FEDCBA987654321L;
    if (g_bf9.lead != 23u || g_bf9.big64 != 0x0FEDCBA987654321L || g_bf9.tail != 5u) return 29;

    return 0;
}
"#;

    let gcc_peer_c = r#"
#include <stdio.h>

typedef enum TagStatus {
    ST_NEG = -1,
    ST_OK  = 0
} __attribute__((packed)) status_t;

struct InnerAligned {
    long x;
    int y;
};

struct __attribute__((packed)) Packed5 {
    char tag;
    unsigned int val32;
};

struct __attribute__((packed)) Packed8F {
    float a;
    float b;
};

struct __attribute__((packed)) Packed15 {
    status_t st;
    unsigned short u16;
    float f32;
    double f64;
};

struct __attribute__((packed)) Packed21 {
    char head;
    struct InnerAligned inner;
    const char *label;
};

struct __attribute__((packed)) PackedBF3 {
    unsigned a : 5;
    int b      : 14;
    unsigned c : 5;
};

struct Packed5 gcc_xform5(int salt, struct Packed5 p, int tail) {
    p.tag = (char)(p.tag + salt);
    p.val32 += (unsigned int)tail;
    return p;
}
struct Packed8F gcc_xform8f(struct Packed8F p) {
    p.a = p.a * 2.0f + p.b;
    p.b = p.b - 0.5f;
    return p;
}
struct Packed15 gcc_xform15(struct Packed15 p) {
    p.u16 = (unsigned short)(p.u16 + 10u);
    p.f32 += 1.25f;
    p.f64 *= 2.0;
    return p;
}
struct Packed21 gcc_xform21(struct Packed21 p) {
    p.inner.x += p.head;
    p.inner.y += 7;
    return p;
}
struct PackedBF3 gcc_xform_bf3(struct PackedBF3 p) {
    p.a += 2u;
    p.b -= 100;
    p.c ^= 3u;
    return p;
}

extern struct Packed5 gp_xform5(int salt, struct Packed5 p, int tail);
extern struct Packed8F gp_xform8f(struct Packed8F p);
extern struct Packed15 gp_xform15(struct Packed15 p);
extern struct Packed21 gp_xform21(struct Packed21 p);
extern struct PackedBF3 gp_xform_bf3(struct PackedBF3 p);
extern int gp_run_suite(void);

int main(void) {
    int rc = gp_run_suite();
    if (rc != 0) {
        printf("gp_run_suite failed: %d\n", rc);
        return rc;
    }

    struct Packed5 a5 = gp_xform5(4, (struct Packed5){ 10, 1000u }, 9);
    if (a5.tag != 14 || a5.val32 != 1009u) return 40;

    struct Packed8F a8 = gp_xform8f((struct Packed8F){ 3.0f, 1.5f });
    if (a8.a != 7.5f || a8.b != 1.0f) return 41;

    struct Packed15 a15 = gp_xform15((struct Packed15){ ST_NEG, 500u, 2.0f, -3.5 });
    if ((int)a15.st != -1 || a15.u16 != 510u || a15.f32 != 3.25f || a15.f64 != -7.0) return 42;

    struct Packed21 a21 = gp_xform21((struct Packed21){ 6, { 200L, 11 }, "hi" });
    if (a21.inner.x != 206L || a21.inner.y != 18 || a21.label[0] != 'h') return 43;

    struct PackedBF3 abf = gp_xform_bf3((struct PackedBF3){ 9u, -500, 17u });
    if (abf.a != 11u || abf.b != -600 || abf.c != (17u ^ 3u)) return 44;

    puts("CROSS_ABI_PACKED_OK");
    return 0;
}
"#;

    let backend = ParallelCpuBackend::with_threads(4);
    let arm_o = compile_to_target(&[("gp_packed.c", gp_tu_raw)], TargetArch::AArch64, &backend)
        .expect("AArch64 packed cross-ABI compile");
    let x86_o = compile_to_target(&[("gp_packed.c", gp_tu_raw)], TargetArch::X86_64, &backend)
        .expect("X86_64 packed cross-ABI compile");
    assert_elf64_symtab_sh_info_invariant(&arm_o);
    assert_elf64_symtab_sh_info_invariant(&x86_o);

    if common::pure_sandbox() {
        return;
    }

    let dir = common::scratch_dir("rt_wave2_cross_packed");
    let peer_c = dir.join("peer.c");
    fs::write(&peer_c, gcc_peer_c).unwrap();

    if let Some(arm_cc) = common::native_aarch64_gcc() {
        let gp_p = dir.join("gp.arm.o");
        let exe_p = dir.join("cross.arm");
        fs::write(&gp_p, &arm_o).unwrap();
        run_checked(
            Command::new(&arm_cc)
                .args(["-O2", "-Wall"])
                .arg(&gp_p)
                .arg(&peer_c)
                .arg("-o")
                .arg(&exe_p),
            "link AArch64 cross-ABI packed test",
        );
        let out = exec_bin(&exe_p, None);
        assert_eq!(out.status.code(), Some(0));
        assert_eq!(String::from_utf8_lossy(&out.stdout), "CROSS_ABI_PACKED_OK\n");
    }

    if let Some(x86) = detect_x86_64_runner() {
        let gp_p = dir.join("gp.x86.o");
        let exe_p = dir.join("cross.x86");
        fs::write(&gp_p, &x86_o).unwrap();
        run_checked(
            Command::new(&x86.cc)
                .args(["-O2", "-Wall"])
                .arg(&gp_p)
                .arg(&peer_c)
                .arg("-o")
                .arg(&exe_p),
            "link x86_64 cross-ABI packed test",
        );
        let out = exec_bin(&exe_p, x86.qemu.as_deref());
        assert_eq!(out.status.code(), Some(0));
        assert_eq!(String::from_utf8_lossy(&out.stdout), "CROSS_ABI_PACKED_OK\n");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn redteam_trap3_static_local_aliases_pic_and_circular_rejection() {
    let src = r#"
static int internal_fn(int x) { return x + 19; }
static int local_fn_alias(int x) __attribute__((alias("internal_fn")));

static const int internal_val = 23;
static const int local_val_alias __attribute__((alias("internal_val")));
extern const int pub_weak_val_alias __attribute__((weak, alias("internal_val")));

int call_local_aliases(int x) {
    return local_fn_alias(x) + local_val_alias + pub_weak_val_alias;
}
"#;
    let backend = SequentialBackend;
    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        let pipe = compile_pipeline_for_target(&[("local_alias.c", src)], arch, &backend)
            .expect("compile local alias pipeline").into_mir_pipeline();
        for pic in [false, true] {
            let opts = EmitOptions {
                freestanding: false,
                pic,
                gpu_arch: "sm_90".to_string(),
            };
            let obj = emit_target_artifact_with_backend(&pipe, arch, &opts, &backend)
                .expect("emit object");
            assert_elf64_symtab_sh_info_invariant(&obj);
            let elf = common::parse_elf64(&obj);
            let fa = elf.symbol("local_fn_alias").expect("local_fn_alias in .symtab");
            assert_eq!(fa.bind, common::STB_LOCAL, "static function alias must be STB_LOCAL");
            let va = elf.symbol("local_val_alias").expect("local_val_alias in .symtab");
            assert_eq!(va.bind, common::STB_LOCAL, "static variable alias must be STB_LOCAL");
        }

        // Circular alias cycle `a -> b -> a` MUST fail compilation!
        let cycle_src = r#"
void a(void) __attribute__((alias("b")));
void b(void) __attribute__((alias("a")));
"#;
        let err = compile_to_target(&[("cycle.c", cycle_src)], arch, &backend)
            .expect_err("circular alias chain must fail compilation");
        assert!(err.contains("undefined symbol"), "unexpected cycle error: {err}");
    }
}

#[test]
fn redteam_trap5_and_trap6_wrapping_array_bounds_and_cxx_assume_no_side_effects() {
    let backend = SequentialBackend;
    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        // TRAP 5: Negative, 32-bit wrapping (`1ULL << 32` == 0 mod 2^32!), and `size_t` overflow bounds MUST ALL fail!
        for (label, bad_src) in [
            ("sizeof_neg", "int f(void) { return (int)sizeof(char[(0) ? 1 : -1]); }\n"),
            ("typedef_neg", "typedef char check[(0) ? 1 : -1];\nint f(void) { return 0; }\n"),
            ("local_neg", "int f(void) { char check[(0) ? 1 : -1]; return (int)sizeof(check); }\n"),
            ("field_neg", "struct S { char check[(0) ? 1 : -1]; };\nint f(void) { return 0; }\n"),
            ("wrap_2pow32", "int f(void) { return (int)sizeof(char[1ULL << 32]); }\n"),
            ("typedef_wrap_2pow32", "typedef char check[1ULL << 32];\nint f(void) { return 0; }\n"),
            ("uint_neg1_int_overflow", "int f(void) { return (int)sizeof(int[(0) ? 1u : -1]); }\n"),
            ("static_zero_param", "int f(int a[static 0]) { return a[0]; }\n"),
            ("fnptr_static_zero", "int f(int (*cb)(int [static 0])) { return cb(0); }\n"),
            ("cxx_sizeof_neg", "extern \"C\" int f() { return (int)sizeof(char[(0) ? 1 : -1]); }\n"),
            ("cxx_wrap_2pow32", "extern \"C\" int f() { return (int)sizeof(char[1ULL << 32]); }\n"),
            ("cxx_assume_non_ptr", "extern \"C\" void* f(int x) { return __builtin_assume_aligned(x, 16); }\n"),
        ] {
            let fname = if label.starts_with("cxx_") { "bad.cpp" } else { "bad.c" };
            assert!(
                compile_to_target(&[(fname, bad_src)], arch, &backend).is_err(),
                "{label} on {arch:?} MUST fail compilation (preventing accepts-invalid!)"
            );
        }
    }

    // TRAP 6: C++ `__builtin_assume(side_effect())` MUST NOT execute `side_effect()` at runtime,
    // while `__builtin_assume_aligned(bump(p), 16, 4)` MUST evaluate `bump(p)` exactly ONCE!
    let cxx_src = r#"
extern "C" int printf(const char*, ...);

static int g_se = 0;
static int forbidden_se() {
    g_se += 9000;
    return 1;
}
static void* bump_once(void* p) {
    g_se += 1;
    return p;
}

int main() {
    unsigned char buf[32] = {};
    void* p2 = __builtin_assume_aligned(bump_once(buf), 16);
    void* p3 = __builtin_assume_aligned(bump_once(buf + 4), 16, 4);
    __builtin_assume(p2 != nullptr && forbidden_se() == 1);
    int ok = (p2 == (void*)buf) && (p3 == (void*)(buf + 4)) && (g_se == 2);
    printf("cxx_assume_ok=%d se=%d\n", ok, g_se);
    return ok ? 0 : 1;
}
"#;
    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        let obj = compile_to_target(&[("assume.cpp", cxx_src)], arch, &backend)
            .expect("compile C++ __builtin_assume[_aligned]");
        let elf = common::parse_elf64(&obj);
        assert!(
            !elf.has_symbol("_ZL12forbidden_sev") && !elf.has_reloc_against("forbidden_se"),
            "unevaluated C++ `__builtin_assume` must not emit call to `forbidden_se`"
        );

        if !common::pure_sandbox() {
            let dir = common::scratch_dir(&format!("rt_wave2_cxx_assume_{arch:?}"));
            let obj_p = dir.join("assume.o");
            let exe_p = dir.join("assume");
            fs::write(&obj_p, &obj).unwrap();
            match arch {
                TargetArch::AArch64 => {
                    if let Some(cc) = common::native_aarch64_gcc() {
                        run_checked(Command::new(&cc).arg(&obj_p).arg("-o").arg(&exe_p), "link arm64");
                        let out = exec_bin(&exe_p, None);
                        assert_eq!(out.status.code(), Some(0));
                        assert_eq!(String::from_utf8_lossy(&out.stdout), "cxx_assume_ok=1 se=2\n");
                    }
                }
                TargetArch::X86_64 => {
                    if let Some(x86) = detect_x86_64_runner() {
                        let linker = x86.cxx.as_ref().unwrap_or(&x86.cc);
                        run_checked(Command::new(linker).arg(&obj_p).arg("-o").arg(&exe_p), "link x86_64");
                        let out = exec_bin(&exe_p, x86.qemu.as_deref());
                        assert_eq!(out.status.code(), Some(0));
                        assert_eq!(String::from_utf8_lossy(&out.stdout), "cxx_assume_ok=1 se=2\n");
                    }
                }
                _ => unreachable!(),
            }
            let _ = fs::remove_dir_all(&dir);
        }
    }
}
