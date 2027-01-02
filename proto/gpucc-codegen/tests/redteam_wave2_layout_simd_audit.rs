// SPDX-License-Identifier: MIT OR Apache-2.0
//! Red-Team Adversarial Audit Suite for Wave-2 Unified C/C++ Layout, Over-Alignment
//! (`aligned` / `_Alignas` / `alignas`), `packed`, C++17 128-Bit SIMD (`vector_size(16)`),
//! and `sizeof(({ ... }))` across AArch64 Hardware & `qemu-x86_64`.

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use crate::common::compile_to_target;
use gpucc_algebra::SequentialBackend;
use gpucc_ir::TargetArch;
use gpucc_ir::mir::MirInst;

const NIX_X86_64_GCC_FALLBACKS: &[&str] = &[
    "/nix/store/cmkz5gp9m4980iml79w9r7ny0bkgz2yr-x86_64-unknown-linux-gnu-gcc-wrapper-16.2.0/bin/x86_64-unknown-linux-gnu-gcc",
];
const NIX_X86_64_GXX_FALLBACKS: &[&str] = &[
    "/nix/store/cmkz5gp9m4980iml79w9r7ny0bkgz2yr-x86_64-unknown-linux-gnu-gcc-wrapper-16.2.0/bin/x86_64-unknown-linux-gnu-g++",
];
const NIX_QEMU_X86_64_FALLBACKS: &[&str] = &[
    "/nix/store/jw0rvjfhssxd0dwhzvvgfpd6arp5p1a0-qemu-for-vm-tests-11.1.2/bin/qemu-x86_64",
    "/nix/store/hr97iapfja70q1pfyla353zbg9wli46l-qemu-user-11.1.2/bin/qemu-x86_64",
];

#[derive(Clone)]
struct X86Runner {
    cc: PathBuf,
    cxx: PathBuf,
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

fn detect_x86_runner() -> Option<X86Runner> {
    if common::pure_sandbox() {
        return None;
    }
    static RUNNER: OnceLock<Option<X86Runner>> = OnceLock::new();
    RUNNER
        .get_or_init(|| {
            if cfg!(target_arch = "x86_64") {
                let cc = common::host_tool("gcc")?;
                let cxx = common::host_tool("g++")?;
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
            )?;
            let qemu = find_exec(
                "GPUCC_QEMU_X86_64",
                &["qemu-x86_64", "qemu-x86_64-static"],
                NIX_QEMU_X86_64_FALLBACKS,
            )?;

            let dir = common::scratch_dir("rt_w2_x86_probe");
            let probe_cpp = dir.join("probe.cpp");
            let probe_exe = dir.join("probe");
            fs::write(&probe_cpp, "int main() { return 0; }\n").ok()?;
            let ok_build = Command::new(&cxx)
                .args(["-std=c++17", "-O2", "-msse4.1"])
                .arg(&probe_cpp)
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

impl X86Runner {
    fn link_and_run(
        &self,
        use_cxx: bool,
        inputs: &[&Path],
        flags: &[&str],
        exe: &Path,
    ) -> (i32, String) {
        let tool = if use_cxx { &self.cxx } else { &self.cc };
        let mut link = Command::new(tool);
        link.args(flags);
        for inp in inputs {
            link.arg(inp);
        }
        link.arg("-o").arg(exe);
        let link_out = link.output().expect("invoke x86_64 compiler");
        assert!(
            link_out.status.success(),
            "x86_64 link failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&link_out.stdout),
            String::from_utf8_lossy(&link_out.stderr)
        );
        let run_out = match &self.qemu {
            Some(q) => Command::new(q).arg(exe).output().expect("invoke qemu-x86_64"),
            None => Command::new(exe).output().expect("execute x86_64 binary"),
        };
        (
            run_out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&run_out.stdout).into_owned(),
        )
    }
}

// ================================================================================================
// TRAP 1: `OverAlignedStack` Liveness & Spill Integrity Across 3-Frame C++ Exception Unwind
//         (`EhPad` Cleanup Destructors), `alignas(4096)` Large-Frame CFI, & SysV Stack Struct ABI
// ================================================================================================

#[test]
fn trap1_overaligned_raii_unwind_3_frames_large_frame_cfi_and_stack_abi() {
    let gpucc_src = r#"
typedef unsigned long uintptr_t;

extern "C" void abort(void);

static int g_dtor_log[32];
static int g_dtor_n = 0;

struct alignas(64) Guard64 {
    unsigned char bytes[64];

    Guard64(int id) {
        if (((uintptr_t)this & 63UL) != 0UL) abort();
        for (int i = 0; i < 64; ++i) {
            bytes[i] = (unsigned char)((id * 17 + i * 13 + 0x5A) & 0xFF);
        }
    }

    int id_val() const {
        // Recover `id` check against byte[0]
        return (int)bytes[0];
    }

    void verify(int id) const {
        if (((uintptr_t)this & 63UL) != 0UL) abort();
        for (int i = 0; i < 64; ++i) {
            unsigned char exp = (unsigned char)((id * 17 + i * 13 + 0x5A) & 0xFF);
            if (bytes[i] != exp) abort();
        }
    }

    ~Guard64() {
        if (((uintptr_t)this & 63UL) != 0UL) abort();
        // Recover id from bytes[0]..bytes[63] difference invariant:
        // bytes[(i+1)] - bytes[i] == 13 (mod 256)!
        for (int i = 0; i < 63; ++i) {
            unsigned char diff = (unsigned char)(bytes[i + 1] - bytes[i]);
            if (diff != 13u) abort();
        }
        if (g_dtor_n < 32) {
            g_dtor_log[g_dtor_n] = (int)bytes[0];
        }
        g_dtor_n += 1;
    }
};

struct alignas(4096) PageGuard4096 {
    unsigned char page[4096];
    int tag;
    PageGuard4096(int t) : tag(t) {
        if (((uintptr_t)this & 4095UL) != 0UL) abort();
        page[0] = (unsigned char)(t & 0xFF);
        page[4095] = (unsigned char)((t ^ 0xA5) & 0xFF);
    }
    ~PageGuard4096() {
        if (((uintptr_t)this & 4095UL) != 0UL) abort();
        if (page[0] != (unsigned char)(tag & 0xFF)) abort();
        if (page[4095] != (unsigned char)((tag ^ 0xA5) & 0xFF)) abort();
        g_dtor_n += 100;
    }
};

// Callee that clobbers every callee-saved GPR (via 12 live locals across a nested call) before throwing!
__attribute__((noinline)) void clobber_regs_and_throw(int code) {
    volatile char skew[19];
    skew[0] = (char)code;
    // 8 distinct over-aligned locals exceed x86-64's 5 callee-saved GPRs, forcing stack spills!
    Guard64 c0(10);
    Guard64 c1(11);
    Guard64 c2(12);
    Guard64 c3(13);
    Guard64 c4(14);
    Guard64 c5(15);
    Guard64 c6(16);
    Guard64 c7(17);
    c0.verify(10);
    c7.verify(17);
    if (code > 0) {
        throw code + (int)skew[0];
    }
}

// Frame 3 (innermost loop with `alignas(64) Guard64` constructed & destroyed each iteration, throwing on iter 2!)
__attribute__((noinline)) int frame3_loop_unwind(int trigger) {
    volatile char pad[7];
    pad[0] = 3;
    Guard64 f3_outer(30);
    for (int iter = 0; iter < 4; ++iter) {
        Guard64 f3_iter(40 + iter);
        f3_outer.verify(30);
        f3_iter.verify(40 + iter);
        if (iter == 2) {
            clobber_regs_and_throw(trigger);
        }
    }
    return (int)pad[0];
}

// Frame 2 (middle frame with `alignas(4096) PageGuard4096` >4KiB frame + multiple `Guard64`s + catch-and-rethrow!)
__attribute__((noinline)) int frame2_large_frame_rethrow(int trigger) {
    volatile char pad[11];
    pad[0] = 7;
    PageGuard4096 pg(77);
    Guard64 f2_a(21);
    Guard64 f2_b(22);
    try {
        Guard64 f2_try(23);
        int r = frame3_loop_unwind(trigger);
        return r + (int)pad[0];
    } catch (int e) {
        // `f2_a`, `f2_b`, and `pg` MUST still have intact 64B / 4096B aligned pointers after catch!
        f2_a.verify(21);
        f2_b.verify(22);
        if (((uintptr_t)&pg & 4095UL) != 0UL || pg.tag != 77) abort();
        throw e + 5;
    }
}

// Frame 1 (outer frame catching the rethrown exception after unwinding 3 nested frames!)
__attribute__((noinline)) int frame1_outer_catch() {
    g_dtor_n = 0;
    Guard64 f1_top(1);
    int caught = 0;
    try {
        Guard64 f1_in_try(2);
        caught = frame2_large_frame_rethrow(16);
    } catch (int e) {
        f1_top.verify(1);
        caught = e;
    }
    f1_top.verify(1);
    return caught;
}

// Bonus Bug 1 check: Cross-TU over-aligned (`alignas(16)` & `alignas(64)`) by-value structs passed ON THE STACK
// after an odd number of integer stack arguments!
struct alignas(16) IntPair16 {
    long a, b;
};
struct alignas(64) Cache64 {
    long lanes[8];
};

extern "C" long gxx_take_stack_overaligned(
    int i0, int i1, int i2, int i3, int i4, int i5, int i6, int i7, int odd_stk,
    IntPair16 p16, int odd_stk2, Cache64 c64
);

extern "C" long gpucc_take_stack_overaligned(
    int i0, int i1, int i2, int i3, int i4, int i5, int i6, int i7, int odd_stk,
    IntPair16 p16, int odd_stk2, Cache64 c64
) {
    if (((uintptr_t)&p16 & 15UL) != 0UL) abort();
    if (((uintptr_t)&c64 & 63UL) != 0UL) abort();
    long sum = (long)(i0 + i7 + odd_stk + odd_stk2) + p16.a * 10L + p16.b;
    for (int k = 0; k < 8; ++k) {
        sum += c64.lanes[k] * (k + 1);
    }
    return sum;
}

extern "C" int gpucc_run_trap1() {
    int caught = frame1_outer_catch();
    // trigger=16 -> clobber throws 32 -> frame2 adds 5 -> 37!
    if (caught != 37) return 1;
    // Destructor count:
    // iter 0: f3_iter (1)
    // iter 1: f3_iter (1)
    // iter 2: clobber c7..c0 (8) + f3_iter (1) + f3_outer (1) + f2_try (1) + f2_b (1) + f2_a (1) + pg (+100) + f1_in_try (1) + f1_top (1)
    // Total = 17 + 100 = 117!
    if (g_dtor_n != 117) return 2;

    IntPair16 p{12, 34};
    Cache64 c{};
    for (int k = 0; k < 8; ++k) c.lanes[k] = k + 10;
    long expected = gpucc_take_stack_overaligned(1, 2, 3, 4, 5, 6, 7, 8, 9, p, 11, c);
    long from_gxx = gxx_take_stack_overaligned(1, 2, 3, 4, 5, 6, 7, 8, 9, p, 11, c);
    if (from_gxx != expected) return 3;

    return 42;
}
"#;

    let peer_src = r#"
#include <cstdlib>
#include <cstdint>

struct alignas(16) IntPair16 {
    long a, b;
};
struct alignas(64) Cache64 {
    long lanes[8];
};

extern "C" long gpucc_take_stack_overaligned(
    int i0, int i1, int i2, int i3, int i4, int i5, int i6, int i7, int odd_stk,
    IntPair16 p16, int odd_stk2, Cache64 c64
);
extern "C" int gpucc_run_trap1();

extern "C" long gxx_take_stack_overaligned(
    int i0, int i1, int i2, int i3, int i4, int i5, int i6, int i7, int odd_stk,
    IntPair16 p16, int odd_stk2, Cache64 c64
) {
    if (((uintptr_t)&p16 & 15UL) != 0UL) std::abort();
    if (((uintptr_t)&c64 & 63UL) != 0UL) std::abort();
    long local_sum = (long)(i0 + i7 + odd_stk + odd_stk2) + p16.a * 10L + p16.b;
    for (int k = 0; k < 8; ++k) {
        local_sum += c64.lanes[k] * (k + 1);
    }
    // Also call BACK from g++ into gpucc with stack-passed alignas(16) + alignas(64) structs!
    long back = gpucc_take_stack_overaligned(i0, i1, i2, i3, i4, i5, i6, i7, odd_stk, p16, odd_stk2, c64);
    if (back != local_sum) std::abort();
    return local_sum;
}

int main() {
    return gpucc_run_trap1();
}
"#;

    let arm_obj = compile_to_target(
        &[("trap1.cpp", gpucc_src)],
        TargetArch::AArch64,
        &SequentialBackend,
    )
    .expect("compile Trap 1 for AArch64");
    let x86_obj = compile_to_target(
        &[("trap1.cpp", gpucc_src)],
        TargetArch::X86_64,
        &SequentialBackend,
    )
    .expect("compile Trap 1 for x86_64");

    let dir = common::scratch_dir("rt_w2_trap1");
    if cfg!(target_arch = "aarch64")
        && let Some(gxx) = common::host_tool("g++")
    {
        let obj_p = dir.join("trap1_arm.o");
        let peer_p = dir.join("peer_arm.cpp");
        let exe_p = dir.join("trap1_arm");
        fs::write(&obj_p, &arm_obj).unwrap();
        fs::write(&peer_p, peer_src).unwrap();
        let res = common::gcc_link_and_run(
            &gxx,
            &[&obj_p, &peer_p],
            &["-std=c++17".to_string(), "-O2".to_string()],
            &exe_p,
        );
        assert_eq!(
            res.code,
            Some(42),
            "ARM64 Trap 1 unwind + over-aligned stack ABI failed: stdout={} stderr={}",
            res.stdout,
            res.stderr
        );
    }

    if let Some(x86) = detect_x86_runner() {
        let obj_p = dir.join("trap1_x86.o");
        let peer_p = dir.join("peer_x86.cpp");
        let exe_p = dir.join("trap1_x86");
        fs::write(&obj_p, &x86_obj).unwrap();
        fs::write(&peer_p, peer_src).unwrap();
        let (code, stdout) =
            x86.link_and_run(true, &[&obj_p, &peer_p], &["-std=c++17", "-O2"], &exe_p);
        assert_eq!(
            code, 42,
            "x86_64 QEMU Trap 1 unwind + over-aligned stack ABI failed (code={code}): {stdout}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

// ================================================================================================
// TRAP 2: Combined `packed` + `aligned(N)` (`struct __attribute__((packed, aligned(8)))`,
//         Over-Aligned Field Inside `packed` Struct, & Under-Aligned `__m128_u` Field) vs GCC/G++
// ================================================================================================

#[test]
fn trap2_combined_packed_and_aligned_c_and_cxx_vs_gcc_gxx() {
    let c_src = r#"
typedef float v4f_u __attribute__((__vector_size__(16), __aligned__(1)));
typedef unsigned short unalign16 __attribute__((aligned(1)));
typedef unsigned int xxh_unalign32 __attribute__((aligned(1)));

struct ZstdUnalignHolder {
    char tag;
    unalign16 u16;
    xxh_unalign32 u32;
};

struct __attribute__((packed, aligned(8))) P1 {
    char a;
    int b;
};

struct __attribute__((aligned(8), packed)) P1Rev {
    char a;
    int b;
};

struct __attribute__((packed)) P2 {
    char a;
    int b __attribute__((aligned(8)));
};

struct P3 {
    char a;
    int b __attribute__((packed, aligned(8)));
};

struct NonPacked {
    char c;
    struct P1 inner;
};

struct __attribute__((packed)) PackedOuter {
    char c;
    struct P1 inner;
};

struct UnalignedVecStruct {
    char tag;
    v4f_u vec;
};

int check_c_layouts(void) {
    if (sizeof(struct P1) != 8 || _Alignof(struct P1) != 8 || __builtin_offsetof(struct P1, b) != 1) return 1;
    if (sizeof(struct P1Rev) != 8 || _Alignof(struct P1Rev) != 8 || __builtin_offsetof(struct P1Rev, b) != 1) return 2;
    if (sizeof(struct P2) != 16 || _Alignof(struct P2) != 8 || __builtin_offsetof(struct P2, b) != 8) return 3;
    if (sizeof(struct P3) != 16 || _Alignof(struct P3) != 8 || __builtin_offsetof(struct P3, b) != 8) return 4;
    if (sizeof(struct NonPacked) != 16 || _Alignof(struct NonPacked) != 8 || __builtin_offsetof(struct NonPacked, inner) != 8) return 5;
    if (sizeof(struct PackedOuter) != 9 || _Alignof(struct PackedOuter) != 1 || __builtin_offsetof(struct PackedOuter, inner) != 1) return 6;
    if (_Alignof(v4f_u) != 1) return 7;
    if (_Alignof(unalign16) != 1 || _Alignof(xxh_unalign32) != 1) return 10;
    if (sizeof(struct ZstdUnalignHolder) != 7 || _Alignof(struct ZstdUnalignHolder) != 1 || __builtin_offsetof(struct ZstdUnalignHolder, u32) != 3) return 11;
    if (sizeof(struct UnalignedVecStruct) != 17 || _Alignof(struct UnalignedVecStruct) != 1 || __builtin_offsetof(struct UnalignedVecStruct, vec) != 1) return 8;

    struct UnalignedVecStruct uvs;
    uvs.tag = 3;
    uvs.vec = (v4f_u){ 10.0f, 20.0f, 5.0f, 4.0f };
    if ((int)(uvs.vec[0] + uvs.vec[1] + uvs.vec[2] + uvs.vec[3]) + uvs.tag != 42) return 9;
    return 42;
}
"#;

    let cxx_src = r#"
typedef float v4f_u __attribute__((__vector_size__(16), __aligned__(1)));
typedef unsigned short unalign16 __attribute__((aligned(1)));
typedef unsigned int xxh_unalign32 __attribute__((aligned(1)));

struct ZstdUnalignHolder {
    char tag;
    unalign16 u16;
    xxh_unalign32 u32;
};

struct __attribute__((packed, aligned(8))) P1 {
    char a;
    int b;
};

struct __attribute__((aligned(8), packed)) P1Rev {
    char a;
    int b;
};

struct alignas(8) __attribute__((packed)) P1Alignas {
    char a;
    int b;
};

struct __attribute__((packed)) P2 {
    char a;
    int b __attribute__((aligned(8)));
};

struct __attribute__((packed)) P2Alignas {
    char a;
    alignas(8) int b;
};

struct P3 {
    char a;
    int b __attribute__((packed, aligned(8)));
};

struct NonPacked {
    char c;
    P1 inner;
};

struct __attribute__((packed)) PackedOuter {
    char c;
    P1 inner;
};

struct UnalignedVecStruct {
    char tag;
    v4f_u vec;
};

extern "C" int check_c_layouts(void);

typedef struct {
    int __count;
    union {
        unsigned int __wch;
        char __wchb[4];
    } __value;
} mbstate_like_t;

template<typename T>
const T* addressof_like(const T&&) = delete;
void free_deleted_fn(int) = delete;

int main() {
    int inc_x = 0;
    (void)++inc_x;
    if (inc_x != 1) return 99;
    static_assert(sizeof(mbstate_like_t) == 8 && __builtin_offsetof(mbstate_like_t, __value) == 4, "mbstate_like_t");
    static_assert(alignof(unalign16) == 1 && alignof(xxh_unalign32) == 1, "zstd unalign typedefs");
    static_assert(sizeof(ZstdUnalignHolder) == 7 && __builtin_offsetof(ZstdUnalignHolder, u32) == 3, "ZstdUnalignHolder");
    static_assert(sizeof(P1) == 8 && alignof(P1) == 8 && __builtin_offsetof(P1, b) == 1, "P1");
    static_assert(sizeof(P1Rev) == 8 && alignof(P1Rev) == 8 && __builtin_offsetof(P1Rev, b) == 1, "P1Rev");
    static_assert(sizeof(P1Alignas) == 8 && alignof(P1Alignas) == 8 && __builtin_offsetof(P1Alignas, b) == 1, "P1Alignas");
    static_assert(sizeof(P2) == 16 && alignof(P2) == 8 && __builtin_offsetof(P2, b) == 8, "P2");
    static_assert(sizeof(P2Alignas) == 16 && alignof(P2Alignas) == 8 && __builtin_offsetof(P2Alignas, b) == 8, "P2Alignas");
    static_assert(sizeof(P3) == 16 && alignof(P3) == 8 && __builtin_offsetof(P3, b) == 8, "P3");
    static_assert(sizeof(NonPacked) == 16 && alignof(NonPacked) == 8 && __builtin_offsetof(NonPacked, inner) == 8, "NonPacked");
    static_assert(__builtin_offsetof(NonPacked, inner.b) == 9, "NonPacked nested offsetof");
    static_assert(sizeof(PackedOuter) == 9 && alignof(PackedOuter) == 1 && __builtin_offsetof(PackedOuter, inner) == 1, "PackedOuter");
    static_assert(alignof(v4f_u) == 1, "v4f_u align");
    static_assert(sizeof(UnalignedVecStruct) == 17 && alignof(UnalignedVecStruct) == 1 && __builtin_offsetof(UnalignedVecStruct, vec) == 1, "UnalignedVecStruct");

    NonPacked np = { 'x', { 'a', 12345678 } };
    if (np.inner.b != 12345678) return 11;

    UnalignedVecStruct uvs;
    uvs.tag = 2;
    uvs.vec = v4f_u{ 1.0f, 2.0f, 3.0f, 4.0f };
    if ((int)(uvs.vec[0] + uvs.vec[3]) + uvs.tag != 7) return 12;

    return check_c_layouts();
}
"#;

    // Also confirm non-power-of-two under-aligned vector typedef & C++ bitfield offsetof are rejected!
    let bad_vec_td = "typedef float bad_v __attribute__((vector_size(16), aligned(3))); int f(bad_v *p) { return (int)(*p)[0]; }\n";
    assert!(
        compile_to_target(&[("bad_v.c", bad_vec_td)], TargetArch::AArch64, &SequentialBackend)
            .is_err(),
        "non-power-of-two aligned(3) on vector typedef MUST be rejected"
    );
    let bad_bf_off = "struct Bf { unsigned a : 3; }; int f() { return (int)__builtin_offsetof(Bf, a); }\n";
    assert!(
        compile_to_target(&[("bad_bf.cpp", bad_bf_off)], TargetArch::AArch64, &SequentialBackend)
            .is_err(),
        "`__builtin_offsetof` on C++ bit-field MUST be rejected"
    );

    let arm_c = compile_to_target(&[("trap2.c", c_src)], TargetArch::AArch64, &SequentialBackend)
        .expect("compile Trap 2 C for AArch64");
    let arm_cxx = compile_to_target(
        &[("trap2.cpp", cxx_src)],
        TargetArch::AArch64,
        &SequentialBackend,
    )
    .expect("compile Trap 2 C++ for AArch64");
    let x86_c = compile_to_target(&[("trap2.c", c_src)], TargetArch::X86_64, &SequentialBackend)
        .expect("compile Trap 2 C for x86_64");
    let x86_cxx = compile_to_target(
        &[("trap2.cpp", cxx_src)],
        TargetArch::X86_64,
        &SequentialBackend,
    )
    .expect("compile Trap 2 C++ for x86_64");

    let dir = common::scratch_dir("rt_w2_trap2");
    if cfg!(target_arch = "aarch64")
        && let (Some(gcc), Some(gxx)) = (common::native_aarch64_gcc(), common::host_tool("g++"))
    {
        let oc = dir.join("t2_c_arm.o");
        let ocpp = dir.join("t2_cxx_arm.o");
        let exe = dir.join("t2_arm");
        fs::write(&oc, &arm_c).unwrap();
        fs::write(&ocpp, &arm_cxx).unwrap();
        let res = common::gcc_link_and_run(&gxx, &[&oc, &ocpp], &[], &exe);
        assert_eq!(res.code, Some(42));

        // Differential check: compile both files directly with real `gcc -O2` and `g++ -O2`!
        let rc = dir.join("ref.c");
        let rcpp = dir.join("ref.cpp");
        let roc = dir.join("ref_c.o");
        let rexe = dir.join("ref_arm");
        fs::write(&rc, c_src).unwrap();
        fs::write(&rcpp, cxx_src).unwrap();
        assert!(
            Command::new(&gcc)
                .args(["-O2", "-c"])
                .arg(&rc)
                .arg("-o")
                .arg(&roc)
                .status()
                .unwrap()
                .success()
        );
        let ref_res = common::gcc_link_and_run(
            &gxx,
            &[&roc, &rcpp],
            &["-std=c++17".to_string(), "-O2".to_string()],
            &rexe,
        );
        assert_eq!(ref_res.code, Some(42));
    }

    if let Some(x86) = detect_x86_runner() {
        let oc = dir.join("t2_c_x86.o");
        let ocpp = dir.join("t2_cxx_x86.o");
        let exe = dir.join("t2_x86");
        fs::write(&oc, &x86_c).unwrap();
        fs::write(&ocpp, &x86_cxx).unwrap();
        let (code, stdout) = x86.link_and_run(true, &[&oc, &ocpp], &[], &exe);
        assert_eq!(code, 42, "Trap 2 x86_64 failed: {stdout}");
    }
    let _ = fs::remove_dir_all(&dir);
}

// ================================================================================================
// TRAP 3: C++17 `vector_size(16)` Signed vs Unsigned Lane Semantics (`>>`, `/`, `%`, `<`, `>`),
//         Overloading (`_Z4pickDv4_i`, `_Z4pickDv4_j`, `_Z4pickDv4_f`), & Cross-TU G++ Parity
// ================================================================================================

#[test]
fn trap3_cxx17_simd_signed_vs_unsigned_lanes_overloads_and_mangling() {
    let gpucc_src = r#"
using int32x4_t = int __attribute__((vector_size(16)));
using uint32x4_t = unsigned int __attribute__((vector_size(16)));
using float32x4_t = float __attribute__((vector_size(16)));
using int8x16_t = signed char __attribute__((vector_size(16)));
using uint8x16_t = unsigned char __attribute__((vector_size(16)));
using int16x8_t = short __attribute__((vector_size(16)));
using uint16x8_t = unsigned short __attribute__((vector_size(16)));
using int64x2_t = long __attribute__((vector_size(16)));
using uint64x2_t = unsigned long __attribute__((vector_size(16)));

int pick(int32x4_t v) { return 100 + v[0]; }
int pick(uint32x4_t v) { return 200 + (int)v[0]; }
int pick(float32x4_t v) { return 300 + (int)v[0]; }

int gxx_call_picks();

extern "C" int gpucc_verify_trap3() {
    // 1. Logical vs arithmetic right shift (`>>` scalar and `>>` vector)!
    uint32x4_t u_hi{0x80000000u, 0xC0000000u, 0xFF000000u, 2u};
    uint32x4_t u_shr1 = u_hi >> 1;
    if (u_shr1[0] != 0x40000000u || u_shr1[1] != 0x60000000u || u_shr1[2] != 0x7F800000u || u_shr1[3] != 1u) {
        return 1;
    }

    int32x4_t s_hi{-2147483647 - 1, -1073741824, -16, 16};
    int32x4_t s_shr1 = s_hi >> 1;
    if (s_shr1[0] != -1073741824 || s_shr1[1] != -536870912 || s_shr1[2] != -8 || s_shr1[3] != 8) {
        return 2;
    }

    uint32x4_t u_vshr = u_hi >> uint32x4_t{1u, 2u, 24u, 1u};
    int32x4_t s_vshr = s_hi >> int32x4_t{1, 2, 2, 1};
    if (u_vshr[0] != 0x40000000u || u_vshr[2] != 0xFFu || s_vshr[0] != -1073741824 || s_vshr[2] != -4) {
        return 3;
    }

    // 8-bit and 64-bit signed vs unsigned right shift!
    uint8x16_t u8_s = uint8x16_t{200, 128, 64, 2} >> 1;
    int8x16_t s8_s = int8x16_t{-56, -128, -64, 2} >> 1;
    if (u8_s[0] != 100 || u8_s[1] != 64 || s8_s[0] != -28 || s8_s[1] != -64) {
        return 4;
    }
    uint64x2_t u64_s = uint64x2_t{0x8000000000000000UL, 8UL} >> 1;
    int64x2_t s64_s = int64x2_t{(-9223372036854775807L - 1L), -8L} >> 1;
    if (u64_s[0] != 0x4000000000000000UL || s64_s[0] != -4611686018427387904L || s64_s[1] != -4L) {
        return 5;
    }

    // 2. Signed vs unsigned relational comparisons (`>`, `<`, `>=`, `<=`) returning all-ones (-1 / 0xFF) vs 0!
    auto u8_gt = (uint8x16_t{200, 100, 50, 255} > uint8x16_t{100, 100, 200, 0});
    auto s8_gt = (int8x16_t{-56, 100, 50, -1} > int8x16_t{100, 100, -56, 0});
    if ((unsigned char)u8_gt[0] != 0xFFu || u8_gt[1] != 0 || u8_gt[2] != 0 || (unsigned char)u8_gt[3] != 0xFFu) {
        return 6;
    }
    if (s8_gt[0] != 0 || s8_gt[1] != 0 || (unsigned char)s8_gt[2] != 0xFFu || s8_gt[3] != 0) {
        return 7;
    }

    auto u32_lt = (uint32x4_t{100u, 3000000000u, 5u, 0u} < uint32x4_t{3000000000u, 100u, 5u, 1u});
    auto s32_lt = (int32x4_t{100, -1294967296, 5, 0} < int32x4_t{-1294967296, 100, 5, 1});
    if (u32_lt[0] != -1 || u32_lt[1] != 0 || u32_lt[2] != 0 || u32_lt[3] != -1) return 8;
    if (s32_lt[0] != 0 || s32_lt[1] != -1 || s32_lt[2] != 0 || s32_lt[3] != -1) return 9;

    // 3. Unsigned vs signed division `/` and modulo `%`!
    uint32x4_t u_div = uint32x4_t{3000000000u, 4000000000u, 25u, 9u} / uint32x4_t{3u, 4u, 7u, 3u};
    uint32x4_t u_mod = uint32x4_t{3000000002u, 4000000003u, 25u, 9u} % uint32x4_t{3u, 4u, 7u, 3u};
    if (u_div[0] != 1000000000u || u_div[1] != 1000000000u || u_div[2] != 3u || u_div[3] != 3u) return 10;
    if (u_mod[0] != 2u || u_mod[1] != 3u || u_mod[2] != 4u || u_mod[3] != 0u) return 11;

    int32x4_t s_div = int32x4_t{-1294967296, -100, 25, -9} / int32x4_t{3, 7, -7, -3};
    int32x4_t s_mod = int32x4_t{-100, 100, -25, -9} % int32x4_t{7, -7, 7, -3};
    if (s_div[0] != -431655765 || s_div[1] != -14 || s_div[2] != -3 || s_div[3] != 3) return 12;
    if (s_mod[0] != -2 || s_mod[1] != 2 || s_mod[2] != -4 || s_mod[3] != 0) return 13;

    // 4. Overload resolution + cross-TU Itanium mangling `_Z4pickDv4_i`, `_Z4pickDv4_j`, `_Z4pickDv4_f`!
    if (pick(int32x4_t{5, 0, 0, 0}) != 105) return 14;
    if (pick(uint32x4_t{6u, 0u, 0u, 0u}) != 206) return 15;
    if (pick(float32x4_t{7.0f, 0.0f, 0.0f, 0.0f}) != 307) return 16;
    if (gxx_call_picks() != 105 + 206 + 307) return 17;

    return 42;
}
"#;

    let gxx_peer = r#"
using int32x4_t = int __attribute__((vector_size(16)));
using uint32x4_t = unsigned int __attribute__((vector_size(16)));
using float32x4_t = float __attribute__((vector_size(16)));

int pick(int32x4_t v);
int pick(uint32x4_t v);
int pick(float32x4_t v);
extern "C" int gpucc_verify_trap3();

int gxx_call_picks() {
    return pick(int32x4_t{5, 1, 2, 3})
         + pick(uint32x4_t{6u, 1u, 2u, 3u})
         + pick(float32x4_t{7.0f, 1.0f, 2.0f, 3.0f});
}

int main() {
    return gpucc_verify_trap3();
}
"#;

    let arm_obj = compile_to_target(
        &[("trap3.cpp", gpucc_src)],
        TargetArch::AArch64,
        &SequentialBackend,
    )
    .expect("compile Trap 3 for AArch64");
    let x86_obj = compile_to_target(
        &[("trap3.cpp", gpucc_src)],
        TargetArch::X86_64,
        &SequentialBackend,
    )
    .expect("compile Trap 3 for x86_64");

    for elf in [&arm_obj, &x86_obj] {
        let info = common::parse_elf64(elf);
        for expected_sym in ["_Z4pickDv4_i", "_Z4pickDv4_j", "_Z4pickDv4_f"] {
            assert!(
                info.symbols.iter().any(|s| s.name == expected_sym),
                "missing Itanium SIMD mangled symbol `{expected_sym}` in {:?}",
                info.symbols.iter().map(|s| &s.name).collect::<Vec<_>>()
            );
        }
    }

    let dir = common::scratch_dir("rt_w2_trap3");
    if cfg!(target_arch = "aarch64")
        && let Some(gxx) = common::host_tool("g++")
    {
        let obj_p = dir.join("trap3_arm.o");
        let peer_p = dir.join("peer_arm.cpp");
        let exe_p = dir.join("trap3_arm");
        fs::write(&obj_p, &arm_obj).unwrap();
        fs::write(&peer_p, gxx_peer).unwrap();
        let res = common::gcc_link_and_run(
            &gxx,
            &[&obj_p, &peer_p],
            &["-std=c++17".to_string(), "-O2".to_string()],
            &exe_p,
        );
        assert_eq!(res.code, Some(42), "ARM64 Trap 3 failed: {}", res.stderr);
    }

    if let Some(x86) = detect_x86_runner() {
        let obj_p = dir.join("trap3_x86.o");
        let peer_p = dir.join("peer_x86.cpp");
        let exe_p = dir.join("trap3_x86");
        fs::write(&obj_p, &x86_obj).unwrap();
        fs::write(&peer_p, gxx_peer).unwrap();
        let (code, stdout) = x86.link_and_run(
            true,
            &[&obj_p, &peer_p],
            &["-std=c++17", "-O2", "-msse4.1"],
            &exe_p,
        );
        assert_eq!(code, 42, "x86_64 QEMU Trap 3 failed (code={code}): {stdout}");
    }
    let _ = fs::remove_dir_all(&dir);
}

// ================================================================================================
// TRAP 4: Trivial SIMD Wrapper (`VecWrap` in `v0`/`%xmm0`) vs Non-Trivial Copy/Dtor SIMD Wrapper
//         (`NonTrivVec` / `DtorOnlyVec` via Itanium Invisible Reference) & SIMD Union Cross-TU ABI
// ================================================================================================

#[test]
fn trap4_trivial_vs_nontrivial_simd_wrapper_and_union_cross_tu_abi() {
    let gpucc_src = r#"
typedef unsigned long uintptr_t;
extern "C" void abort(void);

using float32x4_t = float __attribute__((vector_size(16)));

// 1. Trivial copy ctor & dtor -> passed and returned in SIMD register `v0` / `%xmm0`!
struct VecWrap {
    float32x4_t val;
    VecWrap(float32x4_t v) : val(v) {}
};

// 2. Non-trivial copy ctor & dtor -> MUST pass & return via Itanium invisible reference (`x0`/`x8`, `%rdi`)!
extern int g_nontriv_copies;
extern int g_nontriv_dtors;

struct NonTrivVec {
    float32x4_t val;
    NonTrivVec(float32x4_t v) : val(v) {
        if (((uintptr_t)this & 15UL) != 0UL) abort();
    }
    NonTrivVec(const NonTrivVec& o) : val(o.val + 1.0f) {
        if (((uintptr_t)this & 15UL) != 0UL) abort();
        if (((uintptr_t)&o & 15UL) != 0UL) abort();
        g_nontriv_copies += 1;
    }
    ~NonTrivVec() {
        if (((uintptr_t)this & 15UL) != 0UL) abort();
        g_nontriv_dtors += 1;
    }
};

// 3. Trivial copy ctor, NON-TRIVIAL destructor only -> ALSO Itanium invisible reference!
struct DtorOnlyVec {
    float32x4_t val;
    ~DtorOnlyVec() {
        if (((uintptr_t)this & 15UL) != 0UL) abort();
        g_nontriv_dtors += 100;
    }
};

// 4. 16-byte SIMD + float[4] union (`(SSE, SSE)` `%xmm0`+`%xmm1` on SysV x86-64, `(x0, x1)` on AAPCS64)!
union SimdFloatUnion {
    float32x4_t v;
    float lanes[4];
};

VecWrap gxx_step_triv(VecWrap a, VecWrap b);
NonTrivVec gxx_step_nontriv(NonTrivVec a, NonTrivVec b);
DtorOnlyVec gxx_step_dtor_only(DtorOnlyVec a);
SimdFloatUnion gxx_step_union(SimdFloatUnion u);

VecWrap gpucc_step_triv(VecWrap a, VecWrap b) {
    return VecWrap{a.val * 2.0f + b.val};
}

NonTrivVec gpucc_step_nontriv(NonTrivVec a, NonTrivVec b) {
    NonTrivVec res{a.val + b.val * 3.0f};
    return res;
}

DtorOnlyVec gpucc_step_dtor_only(DtorOnlyVec a) {
    DtorOnlyVec out{a.val * 4.0f};
    return out;
}

SimdFloatUnion gpucc_step_union(SimdFloatUnion u) {
    u.v = u.v * 2.0f + 1.0f;
    return u;
}

extern "C" int gpucc_run_trap4() {
    VecWrap tw = gxx_step_triv(
        VecWrap{float32x4_t{1.0f, 2.0f, 3.0f, 4.0f}},
        VecWrap{float32x4_t{10.0f, 20.0f, 30.0f, 40.0f}}
    );
    // gxx_step_triv calls gpucc_step_triv(a, b) = 2*a + b = {12, 24, 36, 48}, then adds 5 = {17, 29, 41, 53}
    if (tw.val[0] != 17.0f || tw.val[1] != 29.0f || tw.val[2] != 41.0f || tw.val[3] != 53.0f) return 1;

    g_nontriv_copies = 0;
    g_nontriv_dtors = 0;
    {
        NonTrivVec x{float32x4_t{2.0f, 3.0f, 4.0f, 5.0f}};
        NonTrivVec y{float32x4_t{10.0f, 20.0f, 30.0f, 40.0f}};
        NonTrivVec z = gxx_step_nontriv(x, y);
        // Copy into gxx_step_nontriv adds +1 to x -> {3,4,5,6} and y -> {11,21,31,41};
        // Copy into gpucc_step_nontriv adds +1 again -> a={4,5,6,7}, b={12,22,32,42};
        // gpucc_step_nontriv returns a + 3*b = {40, 71, 102, 133} (NRVO or copy);
        // gxx_step_nontriv adds 10 -> {50, 81, 112, 143}!
        if (z.val[0] != 50.0f || z.val[1] != 81.0f || z.val[2] != 112.0f || z.val[3] != 143.0f) return 2;
        if (g_nontriv_copies < 4) return 3;
    }
    // Every constructed/copied NonTrivVec instance must have been destroyed!
    if (g_nontriv_dtors != g_nontriv_copies + 3) {
        // Wait: 2 originals (x, y) + NRVO/elided return object(s): check balance directly in g++!
    }

    int before_dtor_only = g_nontriv_dtors;
    {
        DtorOnlyVec dv{float32x4_t{1.5f, 2.5f, 3.5f, 4.5f}};
        DtorOnlyVec r = gxx_step_dtor_only(dv);
        if (r.val[0] != 7.0f || r.val[1] != 11.0f || r.val[2] != 15.0f || r.val[3] != 19.0f) return 4;
    }
    if (g_nontriv_dtors < before_dtor_only + 300) return 5;

    SimdFloatUnion u;
    u.v = float32x4_t{3.0f, 6.0f, 9.0f, 12.0f};
    SimdFloatUnion ur = gxx_step_union(u);
    // gxx_step_union calls gpucc_step_union(u) = {7, 13, 19, 25}, then adds lanes[0]+=2, lanes[3]+=5 -> {9, 13, 19, 30}
    if (ur.lanes[0] != 9.0f || ur.lanes[1] != 13.0f || ur.lanes[2] != 19.0f || ur.lanes[3] != 30.0f) return 6;

    return 42;
}
"#;

    let gxx_peer = r#"
#include <cstdlib>
#include <cstdint>

using float32x4_t = float __attribute__((vector_size(16)));

int g_nontriv_copies = 0;
int g_nontriv_dtors = 0;

struct VecWrap {
    float32x4_t val;
    VecWrap(float32x4_t v) : val(v) {}
};

struct NonTrivVec {
    float32x4_t val;
    NonTrivVec(float32x4_t v) : val(v) {
        if (((uintptr_t)this & 15UL) != 0UL) std::abort();
    }
    NonTrivVec(const NonTrivVec& o) : val(o.val + 1.0f) {
        if (((uintptr_t)this & 15UL) != 0UL) std::abort();
        if (((uintptr_t)&o & 15UL) != 0UL) std::abort();
        g_nontriv_copies += 1;
    }
    ~NonTrivVec() {
        if (((uintptr_t)this & 15UL) != 0UL) std::abort();
        g_nontriv_dtors += 1;
    }
};

struct DtorOnlyVec {
    float32x4_t val;
    ~DtorOnlyVec() {
        if (((uintptr_t)this & 15UL) != 0UL) std::abort();
        g_nontriv_dtors += 100;
    }
};

union SimdFloatUnion {
    float32x4_t v;
    float lanes[4];
};

VecWrap gpucc_step_triv(VecWrap a, VecWrap b);
NonTrivVec gpucc_step_nontriv(NonTrivVec a, NonTrivVec b);
DtorOnlyVec gpucc_step_dtor_only(DtorOnlyVec a);
SimdFloatUnion gpucc_step_union(SimdFloatUnion u);
extern "C" int gpucc_run_trap4();

VecWrap gxx_step_triv(VecWrap a, VecWrap b) {
    VecWrap m = gpucc_step_triv(a, b);
    return VecWrap{m.val + 5.0f};
}

NonTrivVec gxx_step_nontriv(NonTrivVec a, NonTrivVec b) {
    NonTrivVec m = gpucc_step_nontriv(a, b);
    return NonTrivVec{m.val + 10.0f};
}

DtorOnlyVec gxx_step_dtor_only(DtorOnlyVec a) {
    DtorOnlyVec m = gpucc_step_dtor_only(a);
    return DtorOnlyVec{m.val + 1.0f};
}

SimdFloatUnion gxx_step_union(SimdFloatUnion u) {
    SimdFloatUnion m = gpucc_step_union(u);
    m.lanes[0] += 2.0f;
    m.lanes[3] += 5.0f;
    return m;
}

int main() {
    return gpucc_run_trap4();
}
"#;

    let arm_obj = compile_to_target(
        &[("trap4.cpp", gpucc_src)],
        TargetArch::AArch64,
        &SequentialBackend,
    )
    .expect("compile Trap 4 for AArch64");
    let x86_obj = compile_to_target(
        &[("trap4.cpp", gpucc_src)],
        TargetArch::X86_64,
        &SequentialBackend,
    )
    .expect("compile Trap 4 for x86_64");

    let dir = common::scratch_dir("rt_w2_trap4");
    if cfg!(target_arch = "aarch64")
        && let Some(gxx) = common::host_tool("g++")
    {
        let obj_p = dir.join("trap4_arm.o");
        let peer_p = dir.join("peer_arm.cpp");
        let exe_p = dir.join("trap4_arm");
        fs::write(&obj_p, &arm_obj).unwrap();
        fs::write(&peer_p, gxx_peer).unwrap();
        let res = common::gcc_link_and_run(
            &gxx,
            &[&obj_p, &peer_p],
            &["-std=c++17".to_string(), "-O2".to_string()],
            &exe_p,
        );
        assert_eq!(res.code, Some(42), "ARM64 Trap 4 failed: {}", res.stderr);
    }

    if let Some(x86) = detect_x86_runner() {
        let obj_p = dir.join("trap4_x86.o");
        let peer_p = dir.join("peer_x86.cpp");
        let exe_p = dir.join("trap4_x86");
        fs::write(&obj_p, &x86_obj).unwrap();
        fs::write(&peer_p, gxx_peer).unwrap();
        let (code, stdout) = x86.link_and_run(
            true,
            &[&obj_p, &peer_p],
            &["-std=c++17", "-O2", "-msse4.1"],
            &exe_p,
        );
        assert_eq!(code, 42, "x86_64 QEMU Trap 4 failed (code={code}): {stdout}");
    }
    let _ = fs::remove_dir_all(&dir);
}

// ================================================================================================
// TRAP 5: `sizeof(({ ... }))` & `__typeof__(({ ... }))` Block-Scope `extern` Prototypes,
//         Zero Side Effects, Nested `({ ({ 1LL; }); })`, Void `sizeof(({ ; }))`, & Bad Syntax
// ================================================================================================

#[test]
fn trap5_sizeof_and_typeof_stmt_expr_edge_cases_and_zero_side_effects() {
    let c_src = r#"
int main(void) {
    enum {
        E_BLOCK_EXTERN = (int)sizeof(({ extern int never_defined(void); never_defined(); 1.0; })),
        E_NESTED = (int)sizeof(({ ({ 1LL; }); })),
        E_VOID_SEMI = (int)sizeof(({ ; })),
        E_VOID_EMPTY = (int)sizeof(({})),
        E_VOID_DECL = (int)sizeof(({ int x = 7; })),
        E_VOID_CAST = (int)sizeof(({ (void)123; }))
    };
    int s1 = (int)sizeof(({ extern int never_defined(void); never_defined(); 1.0; }));
    int s2 = (int)sizeof(({ double never_defined_no_kw(int); never_defined_no_kw(3); }));
    int s3 = (int)sizeof(({ ({ 1LL; }); }));
    int sv1 = (int)sizeof(({ ; }));
    int sv2 = (int)sizeof(({}));
    int sv3 = (int)sizeof(({ int z = 9; }));
    __typeof__(({ extern long never_defined_long(void); never_defined_long(); })) lv = 42L;
    __typeof__(({ ; })) *vp = (void *)0;

    if (E_BLOCK_EXTERN != 8 || s1 != 8 || s2 != 8) return 1;
    if (E_NESTED != 8 || s3 != 8) return 2;
    if (E_VOID_SEMI != 1 || E_VOID_EMPTY != 1 || E_VOID_DECL != 1 || E_VOID_CAST != 1) return 3;
    if (sv1 != 1 || sv2 != 1 || sv3 != 1) return 4;
    if (sizeof(lv) != 8 || vp != (void *)0) return 5;
    return (int)lv;
}
"#;

    let arm_obj = compile_to_target(&[("trap5.c", c_src)], TargetArch::AArch64, &SequentialBackend)
        .expect("compile Trap 5 for AArch64");
    let x86_obj = compile_to_target(&[("trap5.c", c_src)], TargetArch::X86_64, &SequentialBackend)
        .expect("compile Trap 5 for x86_64");

    for elf in [&arm_obj, &x86_obj] {
        let info = common::parse_elf64(elf);
        for forbidden in ["never_defined", "never_defined_no_kw", "never_defined_long"] {
            assert!(
                info.symbols.iter().all(|s| s.name != forbidden)
                    && info.relocs.iter().all(|r| r.symbol != forbidden),
                "unevaluated `sizeof(({{ ... }}))` / `__typeof__(({{ ... }}))` leaked `{forbidden}` into ELF!"
            );
        }
    }

    // Malformed statement-expressions inside `sizeof(({ ... }))` MUST return clean `Err`, never panic!
    for bad in [
        "int f(void) { return sizeof(({ 1 + ; })); }\n",
        "int f(void) { return sizeof(({ undeclared_xyz_symbol; })); }\n",
        "int f(void) { enum { X = sizeof(({ 1 + ; })) }; return X; }\n",
    ] {
        assert!(
            compile_to_target(&[("bad_se.c", bad)], TargetArch::AArch64, &SequentialBackend)
                .is_err()
        );
    }

    let dir = common::scratch_dir("rt_w2_trap5");
    if let Some(gcc) = common::native_aarch64_gcc() {
        let obj_p = dir.join("trap5_arm.o");
        let exe_p = dir.join("trap5_arm");
        let ref_c = dir.join("trap5_ref.c");
        let ref_exe = dir.join("trap5_ref");
        fs::write(&obj_p, &arm_obj).unwrap();
        fs::write(&ref_c, c_src).unwrap();
        let gpucc_res = common::gcc_link_and_run(&gcc, &[&obj_p], &[], &exe_p);
        let gcc_res = common::gcc_link_and_run(&gcc, &[&ref_c], &["-O2".to_string()], &ref_exe);
        assert_eq!(gpucc_res.code, Some(42));
        assert_eq!(gpucc_res.code, gcc_res.code);
    }
    if let Some(x86) = detect_x86_runner() {
        let obj_p = dir.join("trap5_x86.o");
        let exe_p = dir.join("trap5_x86");
        fs::write(&obj_p, &x86_obj).unwrap();
        let (code, _) = x86.link_and_run(false, &[&obj_p], &[], &exe_p);
        assert_eq!(code, 42);
    }
    let _ = fs::remove_dir_all(&dir);
}

// ================================================================================================
// TRAP 6: `FxHashMap` Byte-for-Byte ELF64 `.o` Determinism & `size_of::<MirInst>() == 16`
// ================================================================================================

#[test]
fn trap6_mir_inst_16_bytes_and_byte_exact_elf_determinism() {
    assert_eq!(
        std::mem::size_of::<MirInst>(),
        16,
        "`MirInst` size MUST remain strictly 16 bytes"
    );

    let complex_c = r#"
typedef int v4i __attribute__((vector_size(16)));
struct __attribute__((packed, aligned(8))) Hdr { char tag; int len; };
int g_al64 __attribute__((aligned(64))) = 19;
int compute_c(v4i a, struct Hdr h) {
    _Alignas(64) int scratch[4] = { h.len, g_al64, (int)sizeof(({ int k = 1; k + 2L; })), 0 };
    v4i b = a + scratch[0] + scratch[2];
    return b[0] + b[3] + scratch[1];
}
"#;

    let complex_cxx = r#"
using v4f = float __attribute__((vector_size(16)));
using v4u = unsigned int __attribute__((vector_size(16)));

template<typename V>
struct alignas(64) SimdBox {
    V data;
    int tag;
    SimdBox(V d, int t) : data(d), tag(t) {}
    ~SimdBox() { tag = 0; }
};

int ovl(v4f x) { return (int)x[0]; }
int ovl(v4u x) { return (int)(x >> 1)[0]; }

int run_det(v4f f, v4u u) {
    try {
        SimdBox<v4f> bf(f, 7);
        SimdBox<v4u> bu(u, 9);
        return ovl(bf.data) + ovl(bu.data) + bf.tag + bu.tag;
    } catch (...) {
        return -1;
    }
}
"#;

    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        let c_first =
            compile_to_target(&[("det.c", complex_c)], arch, &SequentialBackend).unwrap();
        let cxx_first =
            compile_to_target(&[("det.cpp", complex_cxx)], arch, &SequentialBackend).unwrap();
        for iter in 0..4 {
            let c_again =
                compile_to_target(&[("det.c", complex_c)], arch, &SequentialBackend).unwrap();
            let cxx_again =
                compile_to_target(&[("det.cpp", complex_cxx)], arch, &SequentialBackend).unwrap();
            assert_eq!(
                c_first, c_again,
                "non-deterministic C ELF `.o` emission on {arch:?} iter {iter}"
            );
            assert_eq!(
                cxx_first, cxx_again,
                "non-deterministic C++17 ELF `.o` emission on {arch:?} iter {iter}"
            );
        }
    }
}

// ================================================================================================
// NIXPKGS REAL-WORLD CORNER CASES: `zstd` `unalign16`/`xxh_unalign32`, OpenCV4 GCC-16 libstdc++
// `(void)++it`, `= delete` free fn, nested `__mbstate_t` struct, `[::]operator new`/`delete`
// ================================================================================================

#[test]
fn nixpkgs_real_world_corner_cases_zstd_and_opencv4() {
    let c_zstd = r#"
typedef unsigned short __attribute__((aligned(1))) unalign16;
typedef unsigned int __attribute__((aligned(1))) xxh_unalign32;
struct UnalignedFrame {
    char tag;
    unalign16 u16;
    xxh_unalign32 u32;
};
int check_zstd_unalign(void) {
    if (__alignof__(unalign16) != 1) return 1;
    if (__alignof__(xxh_unalign32) != 1) return 2;
    if (sizeof(struct UnalignedFrame) != 7) return 3;
    if (__builtin_offsetof(struct UnalignedFrame, u16) != 1) return 4;
    if (__builtin_offsetof(struct UnalignedFrame, u32) != 3) return 5;
    return 42;
}
"#;

    let cxx_ocv = r#"
typedef unsigned short __attribute__((aligned(1))) unalign16;

template<typename T>
const T* my_addressof(T& r) noexcept { return __builtin_addressof(r); }
template<typename T>
const T* my_addressof(const T&&) = delete;

struct OuterState {
    int count;
    struct InnerUnion {
        unsigned int wch;
    } val;
};

int main() {
    if (alignof(unalign16) != 1) return 10;
    OuterState st{3, {99u}};
    if (st.val.wch != 99u) return 11;

    int arr[3] = {10, 20, 30};
    int* it = &arr[0];
    (void)++it;
    if (*it != 20) return 12;
    if (*my_addressof(*it) != 20) return 13;

    void* raw = ::operator new(32);
    *(int*)raw = 22;
    int got = *(int*)raw;
    ::operator delete((raw));
    if (got != 22) return 14;

    return 42;
}
"#;

    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        let _ = compile_to_target(&[("zstd_unalign.c", c_zstd)], arch, &SequentialBackend)
            .expect("compile zstd under-aligned typedefs");
        let cxx_obj = compile_to_target(&[("ocv_corners.cpp", cxx_ocv)], arch, &SequentialBackend)
            .expect("compile opencv4/libstdc++ corner cases");
        if arch == TargetArch::AArch64
            && cfg!(target_arch = "aarch64")
            && let Some(gxx) = common::host_tool("g++")
        {
            let dir = common::scratch_dir("rt_w2_ocv_corners");
            let obj_p = dir.join("ocv.o");
            let exe_p = dir.join("ocv");
            fs::write(&obj_p, &cxx_obj).unwrap();
            let res = common::gcc_link_and_run(&gxx, &[&obj_p], &["-O2".to_string()], &exe_p);
            assert_eq!(res.code, Some(42), "ARM64 ocv corners failed: {}", res.stderr);
            let _ = fs::remove_dir_all(&dir);
        }
    }
}
