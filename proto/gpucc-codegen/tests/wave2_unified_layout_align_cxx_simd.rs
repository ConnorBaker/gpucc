// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-2 Unified C/C++ Layout, Over-Alignment (`aligned` / `_Alignas` / `alignas`),
//! C++ `packed` Structs/Bitfields/Enums, C++17 128-Bit SIMD (`vector_size(16)`, `<arm_neon.h>`,
//! `<immintrin.h>`), and GNU `sizeof(({ ...; expr; }))` Differential Hardware & QEMU Suite.

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use crate::common::compile_to_target;
use gpucc_algebra::SequentialBackend;
use gpucc_codegen::{EmitOptions, emit_target_artifact_with_options};
use gpucc_fe::compile_pipeline_for_target;
use gpucc_ir::TargetArch;
use gpucc_ir::mir::MirInst;
use gpucc_preproc::{LangMode, PreprocConfig, PreprocTarget, Preprocessor};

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
struct X86CxxRunner {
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

fn detect_x86_64_cxx_runner() -> Option<X86CxxRunner> {
    if common::pure_sandbox() {
        return None;
    }
    static RUNNER: OnceLock<Option<X86CxxRunner>> = OnceLock::new();
    RUNNER
        .get_or_init(|| {
            if cfg!(target_arch = "x86_64") {
                let cc = common::host_tool("gcc")?;
                let cxx = common::host_tool("g++")?;
                return Some(X86CxxRunner {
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

            let dir = common::scratch_dir("w2_x86_cxx_probe");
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
            ok_run.then_some(X86CxxRunner {
                cc,
                cxx,
                qemu: Some(qemu),
            })
        })
        .clone()
}

impl X86CxxRunner {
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

fn preproc_cxx17_nostdlibinc(fname: &str, src: &str, target: PreprocTarget) -> String {
    let cfg = PreprocConfig::new(target, LangMode::Cxx17).with_nostdlibinc();
    let pp = Preprocessor::with_new_cache(cfg);
    pp.preprocess_str(src, Path::new(fname))
        .unwrap_or_else(|e| panic!("C++17 preprocess of `{fname}` failed: {e:?}"))
        .text
}

#[test]
fn wave2_mir_inst_16_byte_and_negative_diagnostics() {
    assert_eq!(
        std::mem::size_of::<MirInst>(),
        16,
        "MirInst MUST remain strictly 16 bytes"
    );

    let c_rejects: &[(&str, &str)] = &[
        (
            "c_align_non_pow2_struct",
            "struct __attribute__((aligned(12))) S { int x; }; int f(struct S *p) { return p->x; }\n",
        ),
        (
            "c_align_negative_var",
            "int g __attribute__((aligned(-8))); int f(void) { return g; }\n",
        ),
        (
            "c_alignas_non_pow2_local",
            "int f(void) { _Alignas(7) int x = 1; return x; }\n",
        ),
        (
            "c_aligned_bitfield",
            "struct S { unsigned a : 3 __attribute__((aligned(8))); }; int f(struct S *p) { return p->a; }\n",
        ),
    ];
    for &(label, src) in c_rejects {
        for arch in [TargetArch::AArch64, TargetArch::X86_64] {
            let res = compile_to_target(&[("bad.c", src)], arch, &SequentialBackend);
            assert!(
                res.is_err(),
                "C negative case `{label}` on {arch:?} MUST be rejected, got Ok"
            );
        }
    }

    let cxx_rejects: &[(&str, &str)] = &[
        (
            "cxx_alignas_non_pow2",
            "struct alignas(9) S { int x; }; int f() { return sizeof(S); }\n",
        ),
        (
            "cxx_alignas_negative",
            "int f() { alignas(-16) int x = 0; return x; }\n",
        ),
        (
            "cxx_gnu_aligned_non_pow2",
            "struct [[gnu::aligned(6)]] S { int x; }; int f() { return sizeof(S); }\n",
        ),
        (
            "cxx_vector_size_32_avx",
            "using v8f = float __attribute__((vector_size(32))); v8f f(v8f a) { return a; }\n",
        ),
        (
            "cxx_vector_size_12",
            "typedef int v3i __attribute__((vector_size(12))); int f() { return sizeof(v3i); }\n",
        ),
        (
            "cxx_vector_size_struct",
            "struct P { int x; }; using Bad = P __attribute__((vector_size(16))); int f() { return sizeof(Bad); }\n",
        ),
        (
            "cxx_addr_of_bitfield",
            "struct S { unsigned a : 4; }; unsigned* f(S* p) { return &p->a; }\n",
        ),
        (
            "cxx_nonconst_ref_to_bitfield",
            "struct S { int a : 5; }; int f(S& s) { int& r = s.a; return r; }\n",
        ),
        (
            "cxx_aligned_bitfield",
            "struct S { unsigned a : 4 __attribute__((aligned(8))); }; int f() { return sizeof(S); }\n",
        ),
        (
            "cxx_packed_forward_decl",
            "struct __attribute__((packed)) Fwd;\n",
        ),
        (
            "cxx_cuda_packed_unaligned_device_load",
            "struct __attribute__((packed)) Pkt { char tag; int payload; };\n\
             __global__ void k(Pkt* p, int* out) { *out = p->payload; }\n",
        ),
        (
            "cxx_cuda_packed_bitfield_device_load",
            "struct __attribute__((packed)) Pbf { unsigned a : 3; unsigned b : 11; };\n\
             __global__ void k(Pbf* p, unsigned* out) { *out = p->b; }\n",
        ),
    ];
    for &(label, src) in cxx_rejects {
        let fname = if label.contains("cuda") {
            "bad.cu"
        } else {
            "bad.cpp"
        };
        let res = compile_to_target(&[(fname, src)], TargetArch::AArch64, &SequentialBackend);
        assert!(
            res.is_err(),
            "C++ negative case `{label}` MUST be rejected, got Ok"
        );
    }
}

#[test]
fn wave2_overaligned_stack_globals_raii_and_cross_tu_abi_arm64_x86_64_ptx() {
    // 1. Verify CUDA C++17 `struct alignas(16) float4` (`size == 16, align == 16`) by-value kernel & device ABI in PTX!
    let cu_src = r#"
struct alignas(16) float4_w2 {
    float x, y, z, w;
};
__device__ float4_w2 scale_add_f4(float4_w2 a, float4_w2 b, float s) {
    float4_w2 r = { a.x * s + b.x, a.y * s + b.y, a.z * s + b.z, a.w * s + b.w };
    return r;
}
__global__ void kern_f4(float4_w2 in_a, float4_w2 in_b, float4_w2* out) {
    *out = scale_add_f4(in_a, in_b, 2.0f);
}
"#;
    let cu_pipe = compile_pipeline_for_target(
        &[("float4_abi.cu", cu_src)],
        TargetArch::AArch64,
        &SequentialBackend,
    )
    .expect("compile CUDA C++17 alignas(16) float4 pipeline").into_mir_pipeline();
    let ptx_opts = EmitOptions {
        gpu_arch: "sm_90".to_string(),
        ..EmitOptions::default()
    };
    let ptx_bytes = emit_target_artifact_with_options(&cu_pipe, TargetArch::Ptx, &ptx_opts)
        .expect("emit PTX for float4_abi.cu");
    let ptx_text = String::from_utf8(ptx_bytes).expect("utf8 PTX");
    assert!(
        ptx_text.contains(".align 16 .b8"),
        "expected `.align 16 .b8` parameter layout in PTX:\n{ptx_text}"
    );
    if let Some(ptxas) = common::try_ptxas() {
        let dir = common::scratch_dir("w2_ptx_float4_align16");
        let cubin =
            common::assemble_ptx_with(&ptxas, &dir, "float4_abi", &ptx_text, "sm_90", false);
        assert!(!cubin.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    // 2. Pure-Rust ELF verification of 64-byte global alignment + C++17 over-aligned stack, RAII, pack-alignas,
    //    `aligned_storage`, and cross-TU `float4` / `CacheBlock` by-value ABI!
    let gpucc_cxx = r#"
typedef unsigned long uintptr_t;

struct alignas(16) Float4 {
    float x, y, z, w;
};

struct alignas(16) Long16 {
    long a;
};

struct alignas(64) CacheBlock {
    long lanes[8];
};

typedef struct {
    void* ptrs[3];
} UnwindBuf __attribute__((__aligned__));

template<typename... Ts>
struct alignas(Ts...) PackTypeAligned {
    char b;
};

template<int... Ns>
struct alignas(Ns...) PackIntAligned {
    char b;
};

template<unsigned long Len, unsigned long Align>
struct AlignedStorageLike {
    union type {
        unsigned char __data[Len];
        struct __attribute__((__aligned__((Align)))) {} __align;
    };
};

struct FieldOverAligned {
    char lead;
    alignas(32) int payload;
    char tail;
};

alignas(64) long g_aligned64_arr[4] = { 11, 22, 33, 44 };
static int g_static128 __attribute__((aligned(128))) = 77;

static int g_ctor_misaligned = 0;
static int g_dtor_misaligned = 0;
static int g_dtor_count = 0;

struct alignas(64) CacheGuard {
    long tag;
    CacheGuard(long t) : tag(t) {
        if (((uintptr_t)this & 63UL) != 0UL) {
            g_ctor_misaligned += 1;
        }
    }
    ~CacheGuard() {
        if (((uintptr_t)this & 63UL) != 0UL) {
            g_dtor_misaligned += 1;
        }
        g_dtor_count += 1;
    }
};

extern "C" Float4 host_gxx_f4_step(Float4 a, Float4 b);
extern "C" Long16 host_gxx_l16_step(Long16 v);
extern "C" CacheBlock host_gxx_cb_step(CacheBlock c);

extern "C" Float4 gpucc_f4_combine(Float4 a, Float4 b) {
    Float4 r{a.x + b.x * 2.0f, a.y + b.y * 2.0f, a.z + b.z * 2.0f, a.w + b.w * 2.0f};
    return r;
}

extern "C" Long16 gpucc_l16_inc(Long16 v) {
    Long16 out{v.a + 19};
    return out;
}

extern "C" CacheBlock gpucc_cb_double_all(CacheBlock c) {
    for (int i = 0; i < 8; ++i) {
        c.lanes[i] = c.lanes[i] * 3 + i;
    }
    return c;
}

__attribute__((noinline)) int check_stack_alignments_recursive(int depth, char perturb) {
    volatile char odd_pad[13];
    odd_pad[0] = perturb;

    alignas(32) int s32 = depth + 1;
    alignas(64) long s64[2] = { depth * 10L, depth * 20L };
    int s128 __attribute__((aligned(128))) = depth + 5;
    [[gnu::aligned(256)]] long s256 = depth + 9;
    alignas(8) alignas(64) alignas(16) int multi_al = depth + 3;
    CacheGuard guard(depth + 100);
    AlignedStorageLike<48, 64>::type storage_u;
    storage_u.__data[0] = (unsigned char)(odd_pad[0] + 1);

    if (((uintptr_t)&s32 & 31UL) != 0UL) return 101;
    if (((uintptr_t)s64 & 63UL) != 0UL) return 102;
    if (((uintptr_t)&s128 & 127UL) != 0UL) return 103;
    if (((uintptr_t)&s256 & 255UL) != 0UL) return 104;
    if (((uintptr_t)&multi_al & 63UL) != 0UL) return 105;
    if (((uintptr_t)&guard & 63UL) != 0UL) return 106;
    if (((uintptr_t)&storage_u & 63UL) != 0UL) return 107;

    if (depth > 0) {
        int sub = check_stack_alignments_recursive(depth - 1, (char)(storage_u.__data[0]));
        if (sub != 0) return sub;
    }
    if (guard.tag != depth + 100) return 108;
    if (s32 + s128 + (int)s256 + multi_al != 4 * depth + 18) return 109;
    return 0;
}

extern "C" int gpucc_run_alignment_suite() {
    static_assert(sizeof(Float4) == 16 && alignof(Float4) == 16, "Float4");
    static_assert(sizeof(Long16) == 16 && alignof(Long16) == 16, "Long16");
    static_assert(sizeof(CacheBlock) == 64 && alignof(CacheBlock) == 64, "CacheBlock");
    static_assert(sizeof(UnwindBuf) == 24 && alignof(UnwindBuf) == 16, "UnwindBuf");
    static_assert(alignof(PackTypeAligned<char, short, CacheBlock, Float4>) == 64, "PackTypeAligned");
    static_assert(alignof(PackIntAligned<4, 32, 16>) == 32, "PackIntAligned");
    static_assert(sizeof(AlignedStorageLike<48, 32>::type) == 64, "AlignedStorage size");
    static_assert(alignof(AlignedStorageLike<48, 32>::type) == 32, "AlignedStorage align");
    static_assert(sizeof(FieldOverAligned) == 64 && alignof(FieldOverAligned) == 32, "FieldOverAligned");

    if (((uintptr_t)g_aligned64_arr & 63UL) != 0UL) return 1;
    if (((uintptr_t)&g_static128 & 127UL) != 0UL) return 2;
    if (g_aligned64_arr[2] != 33 || g_static128 != 77) return 3;

    g_ctor_misaligned = 0;
    g_dtor_misaligned = 0;
    g_dtor_count = 0;
    int rc = check_stack_alignments_recursive(7, 3);
    if (rc != 0) return rc;
    if (g_ctor_misaligned != 0 || g_dtor_misaligned != 0 || g_dtor_count != 8) return 4;

    Float4 a{1.5f, -2.0f, 3.25f, 4.0f};
    Float4 b{0.5f, 4.0f, -1.25f, 2.5f};
    Float4 c = host_gxx_f4_step(a, b);
    if (c.x != 5.5f || c.y != 6.0f || c.z != 5.25f || c.w != 14.0f) return 5;

    Long16 l = host_gxx_l16_step(Long16{23});
    if (l.a != 84) return 6;

    CacheBlock cb{};
    for (int i = 0; i < 8; ++i) cb.lanes[i] = i + 2;
    CacheBlock cb_out = host_gxx_cb_step(cb);
    for (int i = 0; i < 8; ++i) {
        long expected = ((i + 2) * 3 + i) + 100 * i;
        if (cb_out.lanes[i] != expected) return 20 + i;
    }
    return 42;
}
"#;

    let host_gxx_peer = r#"
#include <cstdint>

struct alignas(16) Float4 {
    float x, y, z, w;
};
struct alignas(16) Long16 {
    long a;
};
struct alignas(64) CacheBlock {
    long lanes[8];
};

extern "C" Float4 gpucc_f4_combine(Float4 a, Float4 b);
extern "C" Long16 gpucc_l16_inc(Long16 v);
extern "C" CacheBlock gpucc_cb_double_all(CacheBlock c);
extern "C" int gpucc_run_alignment_suite();

extern "C" Float4 host_gxx_f4_step(Float4 a, Float4 b) {
    Float4 m = gpucc_f4_combine(a, b);
    return Float4{m.x + 3.0f, m.y, m.z + 4.5f, m.w + 5.0f};
}

extern "C" Long16 host_gxx_l16_step(Long16 v) {
    Long16 t = gpucc_l16_inc(v);
    return Long16{t.a * 2};
}

extern "C" CacheBlock host_gxx_cb_step(CacheBlock c) {
    alignas(64) CacheBlock tmp = gpucc_cb_double_all(c);
    for (int i = 0; i < 8; ++i) {
        tmp.lanes[i] += 100L * i;
    }
    return tmp;
}

int main() {
    return gpucc_run_alignment_suite();
}
"#;

    let arm_obj = compile_to_target(
        &[("align_suite.cpp", gpucc_cxx)],
        TargetArch::AArch64,
        &SequentialBackend,
    )
    .expect("compile over-aligned C++17 suite for AArch64");
    let x86_obj = compile_to_target(
        &[("align_suite.cpp", gpucc_cxx)],
        TargetArch::X86_64,
        &SequentialBackend,
    )
    .expect("compile over-aligned C++17 suite for x86_64");

    for elf_bytes in [&arm_obj, &x86_obj] {
        let info = common::parse_elf64(elf_bytes);
        assert!(
            info.symbols.iter().any(|s| s.name == "g_aligned64_arr"),
            "missing `g_aligned64_arr` symbol"
        );
    }

    let dir = common::scratch_dir("w2_overaligned_live");
    if cfg!(target_arch = "aarch64")
        && let Some(gxx) = common::host_tool("g++")
    {
        let obj_p = dir.join("gpucc_arm.o");
        let peer_p = dir.join("peer_arm.cpp");
        let exe_p = dir.join("align_arm");
        fs::write(&obj_p, &arm_obj).unwrap();
        fs::write(&peer_p, host_gxx_peer).unwrap();
        let res = common::gcc_link_and_run(
            &gxx,
            &[&obj_p, &peer_p],
            &["-std=c++17".to_string(), "-O2".to_string()],
            &exe_p,
        );
        assert_eq!(
            res.code,
            Some(42),
            "ARM64 alignment suite failed: stdout={} stderr={}",
            res.stdout,
            res.stderr
        );
    } else {
        common::skip_note("wave2_overaligned (aarch64)", "no native aarch64 g++");
    }

    if let Some(x86) = detect_x86_64_cxx_runner() {
        let obj_p = dir.join("gpucc_x86.o");
        let peer_p = dir.join("peer_x86.cpp");
        let exe_p = dir.join("align_x86");
        fs::write(&obj_p, &x86_obj).unwrap();
        fs::write(&peer_p, host_gxx_peer).unwrap();
        let (code, stdout) =
            x86.link_and_run(true, &[&obj_p, &peer_p], &["-std=c++17", "-O2"], &exe_p);
        assert_eq!(
            code, 42,
            "x86_64 QEMU alignment suite failed (code={code}): {stdout}"
        );
    } else {
        common::skip_note("wave2_overaligned (x86_64)", "no x86_64 g++ + qemu-x86_64");
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn wave2_cxx17_packed_structs_bitfields_and_enums_vs_gxx_o2() {
    let gpucc_packed_cxx = r#"
enum __attribute__((packed)) TinyU8 {
    TU_A = 0,
    TU_B = 200
};

enum __attribute__((packed)) TinyI8 {
    TI_NEG = -12,
    TI_POS = 45
};

enum [[gnu::packed]] MidU16 {
    MU_ZERO = 0,
    MU_BIG = 1000
};

struct __attribute__((packed)) PackedBitHdr {
    unsigned ver : 3;
    int delta : 6;
    unsigned len : 11;
    bool active : 1;
    unsigned tail : 3;
    unsigned char byte_after;
    int unaligned_i32;
    long unaligned_i64;
};

struct [[gnu::packed]] OuterFrame {
    char prefix;
    PackedBitHdr hdr;
    TinyI8 kind;
    MidU16 seq;
};

extern "C" PackedBitHdr gxx_mutate_packed(PackedBitHdr h);

extern "C" PackedBitHdr gpucc_make_packed(int seed) {
    PackedBitHdr h = { 5u, -17, 1345u, true, 6u, 0xABu, seed * 100003, -9876543210123L + seed };
    return h;
}

extern "C" int gpucc_verify_packed() {
    static_assert(sizeof(TinyU8) == 1 && alignof(TinyU8) == 1, "TinyU8");
    static_assert(sizeof(TinyI8) == 1 && alignof(TinyI8) == 1, "TinyI8");
    static_assert(sizeof(MidU16) == 2 && alignof(MidU16) == 2, "MidU16");
    static_assert(sizeof(PackedBitHdr) == 16 && alignof(PackedBitHdr) == 1, "PackedBitHdr");
    static_assert(sizeof(OuterFrame) == 20 && alignof(OuterFrame) == 1, "OuterFrame");

    OuterFrame f = {
        0x11,
        gpucc_make_packed(7),
        TI_NEG,
        MU_BIG
    };
    const int& cref = f.hdr.delta;
    if (cref != -17) return 1;
    if (f.hdr.ver != 5u || f.hdr.len != 1345u || !f.hdr.active || f.hdr.tail != 6u) return 2;
    if (f.hdr.byte_after != 0xABu || f.hdr.unaligned_i32 != 700021) return 3;
    if (f.kind != TI_NEG || f.seq != MU_BIG) return 4;

    f.hdr.delta += 25;
    f.hdr.len += 100u;
    if (f.hdr.delta != 8 || f.hdr.len != 1445u) return 5;

    PackedBitHdr m = gxx_mutate_packed(f.hdr);
    if (m.ver != 2u || m.delta != -29 || m.len != 1450u || m.active != false || m.tail != 5u) return 6;
    if (m.byte_after != 0xACu || m.unaligned_i32 != 700121) return 7;
    if (m.unaligned_i64 != -9876543210116L + 500000L) return 8;
    return 42;
}
"#;

    let gxx_packed_peer = r#"
struct __attribute__((packed)) PackedBitHdr {
    unsigned ver : 3;
    int delta : 6;
    unsigned len : 11;
    bool active : 1;
    unsigned tail : 3;
    unsigned char byte_after;
    int unaligned_i32;
    long unaligned_i64;
};

extern "C" int gpucc_verify_packed();

extern "C" PackedBitHdr gxx_mutate_packed(PackedBitHdr h) {
    h.ver = (h.ver + 5u) & 7u;
    h.delta = -29;
    h.len += 5u;
    h.active = !h.active;
    h.tail -= 1u;
    h.byte_after += 1u;
    h.unaligned_i32 += 100;
    h.unaligned_i64 += 500000L;
    return h;
}

int main() {
    return gpucc_verify_packed();
}
"#;

    let arm_obj = compile_to_target(
        &[("packed_cxx.cpp", gpucc_packed_cxx)],
        TargetArch::AArch64,
        &SequentialBackend,
    )
    .expect("compile C++17 packed suite for AArch64");
    let x86_obj = compile_to_target(
        &[("packed_cxx.cpp", gpucc_packed_cxx)],
        TargetArch::X86_64,
        &SequentialBackend,
    )
    .expect("compile C++17 packed suite for x86_64");

    let dir = common::scratch_dir("w2_cxx_packed_live");
    if cfg!(target_arch = "aarch64")
        && let Some(gxx) = common::host_tool("g++")
    {
        let obj_p = dir.join("packed_arm.o");
        let peer_p = dir.join("packed_peer_arm.cpp");
        let exe_p = dir.join("packed_arm");
        fs::write(&obj_p, &arm_obj).unwrap();
        fs::write(&peer_p, gxx_packed_peer).unwrap();
        let res = common::gcc_link_and_run(
            &gxx,
            &[&obj_p, &peer_p],
            &["-std=c++17".to_string(), "-O2".to_string()],
            &exe_p,
        );
        assert_eq!(
            res.code,
            Some(42),
            "ARM64 C++ packed suite failed: stderr={}",
            res.stderr
        );
    }
    if let Some(x86) = detect_x86_64_cxx_runner() {
        let obj_p = dir.join("packed_x86.o");
        let peer_p = dir.join("packed_peer_x86.cpp");
        let exe_p = dir.join("packed_x86");
        fs::write(&obj_p, &x86_obj).unwrap();
        fs::write(&peer_p, gxx_packed_peer).unwrap();
        let (code, stdout) =
            x86.link_and_run(true, &[&obj_p, &peer_p], &["-std=c++17", "-O2"], &exe_p);
        assert_eq!(
            code, 42,
            "x86_64 QEMU C++ packed suite failed (code={code}): {stdout}"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn wave2_cxx17_simd_vector_size_templates_mangling_neon_and_immintrin() {
    // Part A: Cross-TU C++17 `vector_size(16)`, OpenCV `v_reg<VecT>` templates, scalar broadcast,
    // relational masks, subscripting, bitcasts, `<type_traits>` intrinsics, & Itanium `Dv*` mangling!
    let gpucc_simd_cxx = r#"
typedef float v4f __attribute__((__vector_size__(16)));
using v4i = int __attribute__((vector_size(16)));
using v4u = unsigned int [[gnu::vector_size(16)]];
using v16u8 = unsigned char __attribute__((__vector_size__(16)));
using v2d = double __attribute__((vector_size(16)));

static_assert(sizeof(v4f) == 16 && alignof(v4f) == 16, "v4f layout");
static_assert(__is_trivial(v4f) && __is_trivially_copyable(v4f), "v4f trivial");
static_assert(__is_standard_layout(v4f) && __is_pod(v4f), "v4f pod");
static_assert(__is_object(v4f) && __is_compound(v4f), "v4f object/compound");
static_assert(!__is_fundamental(v4f) && !__is_scalar(v4f), "v4f not scalar");
static_assert(__has_unique_object_representations(v4i), "v4i unique repr");
static_assert(!__has_unique_object_representations(v4f), "v4f float no unique repr");
static_assert(!__is_same(v4i, v4u), "signed vs unsigned vector distinct in C++");

// OpenCV 4 universal-intrinsics-style wrapper template!
template<typename VecT, typename LaneT, int Lanes>
struct v_reg {
    VecT val;
    constexpr int lanes() const { return Lanes; }
    LaneT get(int i) const { return val[i]; }
    void set(int i, LaneT x) { val[i] = x; }
    v_reg operator+(const v_reg& rhs) const { return v_reg{val + rhs.val}; }
    v_reg scale(LaneT s) const { return v_reg{val * s}; }
};

using cv_float32x4 = v_reg<v4f, float, 4>;
using cv_int32x4 = v_reg<v4i, int, 4>;
using cv_uint8x16 = v_reg<v16u8, unsigned char, 16>;

// Overloaded functions distinguished purely by signed/unsigned/float 128-bit vector types (`Dv4_i`, `Dv4_j`, `Dv4_f`)!
int lane_kind(v4i x) { return 10 + x[0]; }
int lane_kind(v4u x) { return 20 + (int)x[0]; }
int lane_kind(v4f x) { return 30 + (int)x[0]; }

// Cross-TU Itanium-mangled functions (`_Z15gxx_simd_mangleDv4_fDv4_jRKS_`, `_Z17gpucc_simd_calleeDv4_fDv16_hRKS_`,
// AND OpenCV `struct v_reg<v4f>` by-value HVA / SSE+SSEUP register ABI!)!
v4f gxx_simd_mangle(v4f a, v4u mask_u, const v4f& bias);
cv_float32x4 gxx_wrap_add(cv_float32x4 x, cv_float32x4 y);

cv_float32x4 gpucc_wrap_mul2(cv_float32x4 x) {
    return x.scale(2.0f);
}

v4f gpucc_simd_callee(v4f a, v16u8 bytes, const v4f& scale_ref) {
    v4f res = a * scale_ref + (float)bytes[3];
    res[2] += 7.0f;
    return res;
}

extern "C" int gpucc_run_cxx_simd_suite() {
    cv_float32x4 a{v4f{1.0f, 2.0f, 3.0f, 4.0f}};
    cv_float32x4 b{v4f{10.0f, 20.0f, 30.0f, 40.0f}};
    cv_float32x4 c = (a + b).scale(2.0f);
    c.set(1, c.get(1) + 5.0f);
    if (c.get(0) != 22.0f || c.get(1) != 49.0f || c.get(2) != 66.0f || c.get(3) != 88.0f) return 1;
    cv_float32x4 xtu = gxx_wrap_add(a, b);
    if (xtu.get(0) != 22.0f || xtu.get(1) != 44.0f || xtu.get(2) != 66.0f || xtu.get(3) != 88.0f) return 14;

    // Scalar broadcast on both LHS and RHS + unary negation + compound ops!
    v4f vf = v4f{2.0f, 4.0f, 8.0f, 16.0f};
    vf = 32.0f / vf + 1.5f;
    vf -= 0.5f;
    v4f neg_vf = -vf;
    if (vf[0] != 17.0f || vf[1] != 9.0f || vf[2] != 5.0f || vf[3] != 3.0f) return 2;
    if (neg_vf[0] != -17.0f || neg_vf[3] != -3.0f) return 3;

    // Signed vs unsigned shifts, modulo, & relational comparison masks (-1 / 0)!
    v4i si{-16, 17, -9, 25};
    v4u su{0x80000000u, 17u, 9u, 25u};
    v4i s_shr = si >> 2;
    v4u u_shr = su >> 29;
    v4i s_mod = si % 5;
    if (s_shr[0] != -4 || s_shr[1] != 4) return 4;
    if (u_shr[0] != 4u) return 5;
    if (s_mod[0] != -1 || s_mod[1] != 2 || s_mod[2] != -4 || s_mod[3] != 0) return 6;

    auto cmp_mask = (vf > v4f{10.0f, 10.0f, 5.0f, 1.0f});
    if (cmp_mask[0] != -1 || cmp_mask[1] != 0 || cmp_mask[2] != 0 || cmp_mask[3] != -1) return 7;

    // Bitcasts: C-style & reinterpret_cast!
    v4f one_f{1.0f, -2.0f, 0.5f, 4.0f};
    v4u bits = reinterpret_cast<v4u>(one_f);
    if (bits[0] != 0x3f800000u || bits[1] != 0xc0000000u) return 8;
    v4f roundtrip = (v4f)bits;
    if (roundtrip[2] != 0.5f || roundtrip[3] != 4.0f) return 9;

    // Overload resolution across v4i / v4u / v4f!
    if (lane_kind(v4i{3, 0, 0, 0}) != 13) return 10;
    if (lane_kind(v4u{4u, 0u, 0u, 0u}) != 24) return 11;
    if (lane_kind(v4f{5.0f, 0.0f, 0.0f, 0.0f}) != 35) return 12;

    // Cross-TU Itanium-mangled call into g++ (which calls back into gpucc_simd_callee)!
    v4f bias{0.25f, 0.5f, 0.75f, 1.0f};
    v4f m = gxx_simd_mangle(v4f{2.0f, 3.0f, 4.0f, 5.0f}, v4u{1u, 2u, 3u, 4u}, bias);
    if (m[0] != 15.5f || m[1] != 19.0f || m[2] != 29.5f || m[3] != 26.0f) return 13;

    return 42;
}
"#;

    let gxx_simd_peer = r#"
typedef float v4f __attribute__((__vector_size__(16)));
using v4u = unsigned int __attribute__((__vector_size__(16)));
using v16u8 = unsigned char __attribute__((__vector_size__(16)));

template<typename VecT, typename LaneT, int Lanes>
struct v_reg {
    VecT val;
    LaneT get(int i) const { return val[i]; }
    void set(int i, LaneT x) { val[i] = x; }
    v_reg operator+(const v_reg& rhs) const { return v_reg{val + rhs.val}; }
    v_reg scale(LaneT s) const { return v_reg{val * s}; }
};
using cv_float32x4 = v_reg<v4f, float, 4>;

cv_float32x4 gpucc_wrap_mul2(cv_float32x4 x);
v4f gpucc_simd_callee(v4f a, v16u8 bytes, const v4f& scale_ref);
extern "C" int gpucc_run_cxx_simd_suite();

cv_float32x4 gxx_wrap_add(cv_float32x4 x, cv_float32x4 y) {
    return gpucc_wrap_mul2(x + y);
}

v4f gxx_simd_mangle(v4f a, v4u mask_u, const v4f& bias) {
    v16u8 b{0, 1, 2, 10, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    v4f scale{2.0f, 2.0f, 2.0f, 2.0f};
    v4f sub = gpucc_simd_callee(a + bias, b, scale);
    v4f addend{(float)mask_u[0], (float)mask_u[1], (float)mask_u[2], (float)mask_u[3]};
    return sub + addend;
}

int main() {
    return gpucc_run_cxx_simd_suite();
}
"#;

    let arm_obj = compile_to_target(
        &[("cxx_simd.cpp", gpucc_simd_cxx)],
        TargetArch::AArch64,
        &SequentialBackend,
    )
    .expect("compile C++17 SIMD suite for AArch64");
    let x86_obj = compile_to_target(
        &[("cxx_simd.cpp", gpucc_simd_cxx)],
        TargetArch::X86_64,
        &SequentialBackend,
    )
    .expect("compile C++17 SIMD suite for x86_64");

    // Verify exact Itanium `Dv*` + `S_` substitution mangled symbol names in ELF symtab!
    for elf_bytes in [&arm_obj, &x86_obj] {
        let info = common::parse_elf64(elf_bytes);
        assert!(
            info.symbols
                .iter()
                .any(|s| s.name == "_Z17gpucc_simd_calleeDv4_fDv16_hRKS_"),
            "expected exact Itanium mangling `_Z17gpucc_simd_calleeDv4_fDv16_hRKS_`, got: {:?}",
            info.symbols.iter().map(|s| &s.name).collect::<Vec<_>>()
        );
    }

    let dir = common::scratch_dir("w2_cxx_simd_live");
    if cfg!(target_arch = "aarch64")
        && let Some(gxx) = common::host_tool("g++")
    {
        let obj_p = dir.join("simd_arm.o");
        let peer_p = dir.join("simd_peer_arm.cpp");
        let exe_p = dir.join("simd_arm");
        fs::write(&obj_p, &arm_obj).unwrap();
        fs::write(&peer_p, gxx_simd_peer).unwrap();
        let res = common::gcc_link_and_run(
            &gxx,
            &[&obj_p, &peer_p],
            &["-std=c++17".to_string(), "-O2".to_string()],
            &exe_p,
        );
        assert_eq!(
            res.code,
            Some(42),
            "ARM64 C++17 SIMD suite failed: stderr={}",
            res.stderr
        );
    }

    if let Some(x86) = detect_x86_64_cxx_runner() {
        let obj_p = dir.join("simd_x86.o");
        let peer_p = dir.join("simd_peer_x86.cpp");
        let exe_p = dir.join("simd_x86");
        fs::write(&obj_p, &x86_obj).unwrap();
        fs::write(&peer_p, gxx_simd_peer).unwrap();
        let (code, stdout) = x86.link_and_run(
            true,
            &[&obj_p, &peer_p],
            &["-std=c++17", "-O2", "-msse4.1"],
            &exe_p,
        );
        assert_eq!(
            code, 42,
            "x86_64 QEMU C++17 SIMD suite failed (code={code}): {stdout}"
        );
    }

    // Part B: Clean-room `#include <arm_neon.h>` preprocessed & compiled in C++17 mode!
    let neon_cxx_raw = r#"
#include <arm_neon.h>

template<typename V>
V neon_add_pair(V a, V b) {
    return a + b;
}

int main() {
    constexpr int kLane = 2;
    alignas(16) float src[4] = { 1.5f, 2.5f, 3.5f, 4.5f };
    alignas(16) float dst[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float32x4_t v = vld1q_f32(src);
    float32x4_t two = vdupq_n_f32(2.0f);
    float32x4_t acc = vdupq_n_f32(10.0f);
    float32x4_t fma = vfmaq_f32(acc, v, two);
    float32x4_t doubled = neon_add_pair(fma, vdupq_n_f32(1.0f));
    vst1q_f32(dst, doubled);

    float32x4_t recomb = vextq_f32(doubled, doubled, kLane);
    float picked = vgetq_lane_f32(recomb, kLane);
    if (dst[0] != 14.0f || dst[1] != 16.0f || dst[2] != 18.0f || dst[3] != 20.0f) return 1;
    if (picked != 14.0f) return 2;
    if (vaddvq_f32(doubled) != 68.0f) return 4;

    uint8x16_t bytes = vdupq_n_u8(5);
    uint8x16_t more = vqaddq_u8(bytes, vdupq_n_u8(37));
    if (vgetq_lane_u8(more, 15) != 42) return 3;
    return (int)vgetq_lane_u8(more, 0);
}
"#;
    let neon_pp =
        preproc_cxx17_nostdlibinc("neon_cxx17.cpp", neon_cxx_raw, PreprocTarget::AArch64Linux);
    let neon_obj = compile_to_target(
        &[("neon_cxx17.cpp", &neon_pp)],
        TargetArch::AArch64,
        &SequentialBackend,
    )
    .expect("compile C++17 `#include <arm_neon.h>`");
    if cfg!(target_arch = "aarch64")
        && let Some(gxx) = common::host_tool("g++")
    {
        let obj_p = dir.join("neon_cxx17.o");
        let exe_p = dir.join("neon_cxx17");
        let ref_cpp = dir.join("neon_ref.cpp");
        let ref_exe = dir.join("neon_ref");
        fs::write(&obj_p, &neon_obj).unwrap();
        fs::write(&ref_cpp, neon_cxx_raw).unwrap();
        let gpucc_run = common::gcc_link_and_run(&gxx, &[&obj_p], &[], &exe_p);
        let gxx_run = common::gcc_link_and_run(
            &gxx,
            &[&ref_cpp],
            &["-std=c++17".to_string(), "-O2".to_string()],
            &ref_exe,
        );
        assert_eq!(gpucc_run.code, Some(42), "neon stdout={} stderr={}", gpucc_run.stdout, gpucc_run.stderr);
        assert_eq!(gpucc_run.code, gxx_run.code);
    }

    // Part C: Clean-room `#include <immintrin.h>` preprocessed & compiled in C++17 mode on ARM64 AND x86_64!
    let imm_cxx_raw = r#"
#include <immintrin.h>

template<typename V>
V sse_twice(V x) {
    return x + x;
}

int main() {
    constexpr int kShuf = _MM_SHUFFLE(0, 1, 2, 3);
    __m128 a = _mm_setr_ps(1.0f, 4.0f, 9.0f, 16.0f);
    __m128 b = _mm_set1_ps(5.0f);
    __m128 sum = sse_twice(_mm_add_ps(a, b));
    __m128 rev = _mm_shuffle_ps(sum, sum, kShuf);
    alignas(16) float out[4];
    _mm_store_ps(out, rev);
    if (out[0] != 42.0f || out[1] != 28.0f || out[2] != 18.0f || out[3] != 12.0f) return 1;

    __m128 mask = _mm_cmplt_ps(a, _mm_set1_ps(6.0f));
    __m128 blended = _mm_blendv_ps(_mm_set1_ps(100.0f), _mm_set1_ps(7.0f), mask);
    alignas(16) float bout[4];
    _mm_store_ps(bout, blended);
    if (bout[0] != 7.0f || bout[1] != 7.0f || bout[2] != 100.0f || bout[3] != 100.0f) return 2;

    __m128i bytes = _mm_set1_epi8((char)0x80);
    if (_mm_movemask_epi8(bytes) != 0xFFFF) return 3;
    return (int)out[0];
}
"#;
    let imm_pp_x86 =
        preproc_cxx17_nostdlibinc("imm_cxx17.cpp", imm_cxx_raw, PreprocTarget::X86_64Linux);
    let imm_x86_obj = compile_to_target(
        &[("imm_cxx17.cpp", &imm_pp_x86)],
        TargetArch::X86_64,
        &SequentialBackend,
    )
    .expect("compile C++17 `#include <immintrin.h>` for x86_64");
    let imm_arm_obj = compile_to_target(
        &[("imm_cxx17.cpp", &imm_pp_x86)],
        TargetArch::AArch64,
        &SequentialBackend,
    )
    .expect("compile C++17 `#include <immintrin.h>` for AArch64");

    if cfg!(target_arch = "aarch64")
        && let Some(gxx) = common::host_tool("g++")
    {
        let obj_p = dir.join("imm_arm.o");
        let exe_p = dir.join("imm_arm");
        fs::write(&obj_p, &imm_arm_obj).unwrap();
        let res = common::gcc_link_and_run(&gxx, &[&obj_p], &[], &exe_p);
        assert_eq!(res.code, Some(42), "ARM64 C++17 <immintrin.h> failed");
    }
    if let Some(x86) = detect_x86_64_cxx_runner() {
        let obj_p = dir.join("imm_x86.o");
        let exe_p = dir.join("imm_x86");
        let ref_cpp = dir.join("imm_ref.cpp");
        let ref_exe = dir.join("imm_ref");
        fs::write(&obj_p, &imm_x86_obj).unwrap();
        fs::write(&ref_cpp, imm_cxx_raw).unwrap();
        let (code_gpucc, _) = x86.link_and_run(true, &[&obj_p], &[], &exe_p);
        let (code_gxx, _) = x86.link_and_run(
            true,
            &[&ref_cpp],
            &["-std=c++17", "-O2", "-msse4.1"],
            &ref_exe,
        );
        assert_eq!(code_gpucc, 42);
        assert_eq!(code_gpucc, code_gxx);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn wave2_gnu_c_sizeof_and_typeof_stmt_expr_unevaluated() {
    // Mirrors `pkgs.ucc`'s `sizeof(({ ...; expr; }))` and `__typeof__(({ ...; expr; }))` macros,
    // including an undefined symbol inside `sizeof(({ never_defined_side_effect(); 1L; }))` to prove
    // zero runtime code is emitted for unevaluated statement-expressions!
    let c_src = r#"
extern int __ucc_never_defined_side_effect(void);

struct Pair16 {
    long a;
    long b;
};

int main(void) {
    enum {
        SZ_LONG_EXPR = (int)sizeof(({ int x = 1; __ucc_never_defined_side_effect(); x + 2L; })),
        SZ_CHAR_LVAL = (int)sizeof(({ char c = 7; c; })),
        SZ_ARR_DECAY = (int)sizeof(({ char buf[19]; buf; })),
        SZ_NESTED_PAIR = (int)sizeof(({
            int k = 3;
            ({
                struct Pair16 p = { k, k + 1 };
                p;
            });
        })),
        SZ_GENERIC = (int)sizeof(({
            double d = 1.0;
            _Generic(d, double: (struct Pair16){1, 2}, default: 0);
        }))
    };

    typedef char chk_long[SZ_LONG_EXPR == 8 ? 1 : -1];
    typedef char chk_char[SZ_CHAR_LVAL == 1 ? 1 : -1];
    typedef char chk_decay[SZ_ARR_DECAY == 8 ? 1 : -1];
    typedef char chk_pair[SZ_NESTED_PAIR == 16 ? 1 : -1];
    typedef char chk_gen[SZ_GENERIC == 16 ? 1 : -1];

    __typeof__(({ int a = 4; __ucc_never_defined_side_effect(); a + 38L; })) v = 42L;
    if (sizeof(v) != 8) return 1;
    if (sizeof(chk_long) != 1 || sizeof(chk_char) != 1 || sizeof(chk_decay) != 1 || sizeof(chk_pair) != 1 || sizeof(chk_gen) != 1) {
        return 2;
    }
    return (int)v;
}
"#;

    let _pipe_arm = compile_pipeline_for_target(
        &[("ucc_stmtexpr.c", c_src)],
        TargetArch::AArch64,
        &SequentialBackend,
    )
    .expect("compile C sizeof(({ ... })) pipeline").into_mir_pipeline();

    let arm_obj =
        compile_to_target(&[("ucc_stmtexpr.c", c_src)], TargetArch::AArch64, &SequentialBackend)
            .expect("compile C sizeof(({ ... })) AArch64 ELF");
    let x86_obj =
        compile_to_target(&[("ucc_stmtexpr.c", c_src)], TargetArch::X86_64, &SequentialBackend)
            .expect("compile C sizeof(({ ... })) x86_64 ELF");
    for elf_bytes in [&arm_obj, &x86_obj] {
        let info = common::parse_elf64(elf_bytes);
        assert!(
            info.relocs
                .iter()
                .all(|r| r.symbol != "__ucc_never_defined_side_effect"),
            "unevaluated `sizeof(({{ ... }}))` MUST NOT emit any call relocation to `__ucc_never_defined_side_effect`"
        );
    }

    let dir = common::scratch_dir("w2_sizeof_stmtexpr");
    if let Some(gcc) = common::native_aarch64_gcc() {
        let obj_p = dir.join("stmtexpr_arm.o");
        let exe_p = dir.join("stmtexpr_arm");
        let ref_c = dir.join("stmtexpr_ref.c");
        let ref_exe = dir.join("stmtexpr_ref");
        fs::write(&obj_p, &arm_obj).unwrap();
        fs::write(&ref_c, c_src).unwrap();
        let gpucc_out = common::gcc_link_and_run(&gcc, &[&obj_p], &[], &exe_p);
        let gcc_out = common::gcc_link_and_run(&gcc, &[&ref_c], &["-O2".to_string()], &ref_exe);
        assert_eq!(gpucc_out.code, Some(42));
        assert_eq!(gpucc_out.code, gcc_out.code);
    }
    if let Some(x86) = detect_x86_64_cxx_runner() {
        let obj_p = dir.join("stmtexpr_x86.o");
        let exe_p = dir.join("stmtexpr_x86");
        fs::write(&obj_p, &x86_obj).unwrap();
        let (code, _) = x86.link_and_run(false, &[&obj_p], &[], &exe_p);
        assert_eq!(code, 42);
    }
    let _ = fs::remove_dir_all(&dir);
}
