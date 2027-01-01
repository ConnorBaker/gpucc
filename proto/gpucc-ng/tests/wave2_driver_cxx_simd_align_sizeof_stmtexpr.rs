// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-2 Full-Driver (`gpucc-ng` `gcc` & `g++`: `gpucc-preproc` -> `gnu_norm` -> `gpucc-ir` ->
//! `gpucc-as` -> `gpucc-ld`) End-to-End Verification for:
//! 1. OpenCV 4 / `pzstd` C++17 `#include <arm_neon.h>` & `#include <immintrin.h>` + `vector_size(16)` templates.
//! 2. CUTLASS / NCCL C++17 `alignas(64)`, `__attribute__((aligned(64)))`, `struct alignas(16) float4`,
//!    and C++ `__attribute__((packed))` structs, bitfields, and enums.
//! 3. `pkgs.ucc` GNU C `sizeof(({ ...; expr; }))` & `__typeof__(({ ...; expr; }))` + `_Alignas(64)`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use gpucc_ng::run_driver_argv;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "gpucc_ng_w2_layout_simd_{}_{}",
        std::process::id(),
        name
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp wave2 driver dir");
    dir
}

fn native_target_flag() -> &'static str {
    if cfg!(target_arch = "aarch64") {
        "--target=aarch64"
    } else {
        "--target=x86_64"
    }
}

fn exec_status(bin: &Path) -> std::process::ExitStatus {
    for attempt in 0..200 {
        match Command::new(bin).status() {
            Ok(st) => return st,
            Err(e) if e.raw_os_error() == Some(26) && attempt < 199 => {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            Err(e) => panic!("failed to execute `{}`: {e}", bin.display()),
        }
    }
    unreachable!()
}

#[test]
fn wave2_driver_cxx17_simd_headers_alignas64_and_packed_freestanding() {
    let dir = scratch("cxx17_simd_align_packed");
    let src_p = dir.join("opencv_cutlass_nccl_pzstd.cpp");
    let exe_p = dir.join("opencv_cutlass_nccl_pzstd");

    let header_include = if cfg!(target_arch = "aarch64") {
        "#include <arm_neon.h>\n#include <immintrin.h>\n"
    } else {
        "#include <immintrin.h>\n"
    };

    let neon_check = if cfg!(target_arch = "aarch64") {
        r#"
    float32x4_t nv = vdupq_n_f32(3.0f);
    nv = vaddq_f32(nv, vdupq_n_f32(4.0f));
    if (vgetq_lane_f32(nv, 2) != 7.0f) return 10;
"#
    } else {
        ""
    };

    let src = format!(
        r#"{header_include}
typedef unsigned long uintptr_t;

// CUTLASS / NCCL over-aligned types:
struct alignas(16) Float4 {{
    float x, y, z, w;
}};

struct __attribute__((aligned(64))) NcclCommSlot {{
    long rank;
    long count;
}};

// NCCL C++ packed struct + bitfields + packed enum:
enum __attribute__((packed)) WireOp {{
    OP_SUM = 1,
    OP_MAX = 2
}};

struct __attribute__((packed)) NcclPackedHdr {{
    WireOp op;
    unsigned chan : 5;
    unsigned flags : 11;
    int seq;
}};

// OpenCV 4 / pzstd C++17 `vector_size(16)` template:
using v4i = int __attribute__((__vector_size__(16)));

template<typename V>
V add_bias(V v, int b) {{
    return v + b;
}}

__attribute__((noinline)) Float4 add_f4(Float4 a, Float4 b) {{
    return Float4{{a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}};
}}

alignas(64) NcclCommSlot g_slot = {{ 20, 22 }};

int main() {{
    static_assert(sizeof(Float4) == 16 && alignof(Float4) == 16, "Float4");
    static_assert(sizeof(NcclCommSlot) == 64 && alignof(NcclCommSlot) == 64, "NcclCommSlot");
    static_assert(sizeof(WireOp) == 1, "WireOp");
    static_assert(sizeof(NcclPackedHdr) == 7 && alignof(NcclPackedHdr) == 1, "NcclPackedHdr");

    alignas(64) char local_cache_line[64];
    local_cache_line[0] = 1;
    if (((uintptr_t)&g_slot & 63UL) != 0UL) return 1;
    if (((uintptr_t)local_cache_line & 63UL) != 0UL) return 2;

    NcclPackedHdr hdr = {{ OP_MAX, 19u, 1025u, 777 }};
    if (hdr.op != OP_MAX || hdr.chan != 19u || hdr.flags != 1025u || hdr.seq != 777) return 3;

    Float4 f = add_f4(Float4{{1.0f, 2.0f, 3.0f, 4.0f}}, Float4{{9.0f, 8.0f, 7.0f, 6.0f}});
    if (f.x != 10.0f || f.w != 10.0f) return 4;

    v4i vi{{1, 2, 3, 4}};
    vi = add_bias(vi, 10);
    if (vi[0] != 11 || vi[3] != 14) return 5;

    __m128 xmm = _mm_add_ps(_mm_set1_ps(5.0f), _mm_setr_ps(1.0f, 2.0f, 3.0f, 4.0f));
    alignas(16) float xout[4];
    _mm_store_ps(xout, xmm);
    if (xout[3] != 9.0f) return 6;
    {neon_check}
    return (int)(g_slot.rank + g_slot.count) * (int)local_cache_line[0];
}}
"#
    );
    fs::write(&src_p, src).unwrap();

    run_driver_argv(&[
        "g++".to_string(),
        "-std=c++17".to_string(),
        native_target_flag().to_string(),
        "--freestanding".to_string(),
        "-nostdlibinc".to_string(),
        src_p.to_string_lossy().into_owned(),
        "-o".to_string(),
        exe_p.to_string_lossy().into_owned(),
    ])
    .expect("compile end-to-end C++17 SIMD + alignas(64) + packed freestanding binary");

    assert_eq!(exec_status(&exe_p).code(), Some(42));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn wave2_driver_ucc_sizeof_stmtexpr_and_c11_alignas_freestanding() {
    let dir = scratch("ucc_sizeof_stmtexpr");
    let src_p = dir.join("ucc_like.c");
    let exe_p = dir.join("ucc_like");

    let src = r#"
extern void __ucc_unreferenced_helper(void);

typedef struct {
    void *ptrs[3];
} __pthread_unwind_like_t __attribute__((__aligned__));

int g_c_aligned64 __attribute__((aligned(64))) = 30;

int main(void) {
    _Alignas(64) long stack_al64[2] = { 4, 8 };
    if (sizeof(__pthread_unwind_like_t) != 24 || _Alignof(__pthread_unwind_like_t) != 16) return 1;
    if (((unsigned long)&g_c_aligned64 & 63UL) != 0UL) return 2;
    if (((unsigned long)stack_al64 & 63UL) != 0UL) return 3;

    int sz1 = (int)sizeof(({ int x = 1; __ucc_unreferenced_helper(); x + 2L; }));
    int sz2 = (int)sizeof(({ char c = 3; c; }));
    __typeof__(({ int y = 5; y * 2L; })) acc = stack_al64[0] + stack_al64[1];
    if (sz1 != 8 || sz2 != 1 || sizeof(acc) != 8) return 4;
    return g_c_aligned64 + (int)acc;
}
"#;
    fs::write(&src_p, src).unwrap();

    run_driver_argv(&[
        "gcc".to_string(),
        native_target_flag().to_string(),
        "--freestanding".to_string(),
        "-nostdlibinc".to_string(),
        src_p.to_string_lossy().into_owned(),
        "-o".to_string(),
        exe_p.to_string_lossy().into_owned(),
    ])
    .expect("compile end-to-end C ucc sizeof(({ ... })) + _Alignas(64) freestanding binary");

    assert_eq!(exec_status(&exe_p).code(), Some(42));
    let _ = fs::remove_dir_all(&dir);
}
