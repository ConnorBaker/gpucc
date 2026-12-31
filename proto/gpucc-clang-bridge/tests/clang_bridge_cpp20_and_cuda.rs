#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use gpucc_clang_bridge::{
    ClangAstConfig, SourceDialect, compile_batch_to_artifacts, lower_file_to_mir,
};
use gpucc_driver::{
    FatbinImage, FatbinImageKind, FatbinPackOptions, HostElfArch, pack_fatbin_elf_object,
    parse_fatbin_container,
};
use gpucc_ir::TargetArch;
use gpucc_ld::{IcfMode, LinkerConfig, MappedInput, SealedMemfd, link_mapped_inputs};

const NIX_PTXAS_FALLBACK: &str =
    "/nix/store/2gg9bplwmbxjpd7fzy1bsrw9p29di8g1-cuda13.5-cuda_nvcc-13.5.37/bin/ptxas";
const NIX_CUOBJDUMP_FALLBACK: &str =
    "/nix/store/4qwl75nxmrgv1kqihmzpk1rj9sxw1m11-cuda13.5-cuda_cuobjdump-13.5.76/bin/cuobjdump";

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TEST_SEQ.fetch_add(1, Ordering::SeqCst);
        let p = std::env::temp_dir().join(format!(
            "gpucc_clang_bridge_{tag}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("create temp test dir");
        Self(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn find_tool(bin_name: &str, nix_fallback: &str) -> Option<PathBuf> {
    if let Ok(out) = Command::new(bin_name).arg("--version").output()
        && out.status.success()
    {
        return Some(PathBuf::from(bin_name));
    }
    let fb = PathBuf::from(nix_fallback);
    if fb.is_file() {
        return Some(fb);
    }
    if let Ok(entries) = fs::read_dir("/nix/store") {
        for ent in entries.flatten() {
            let cand = ent.path().join("bin").join(bin_name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

/// `true` when the host C/C++ toolchain can really produce an executable: the `gcc` driver the
/// bridge CLI links through runs from `$PATH`, and `g++` compiles, assembles and links a trivial
/// program (it shells out to `as` / `ld`, which a pure-sandbox simulation with only `cargo` and
/// `rustc` on `$PATH` lacks even when a bare `g++` binary is reachable by absolute path).
/// Otherwise prints a `[SKIP]` note so the caller skips ONLY its external link + run step.
fn host_link_toolchain_works(test: &str) -> bool {
    static WORKS: OnceLock<bool> = OnceLock::new();
    let works = *WORKS.get_or_init(|| {
        let runs = |tool: &str| {
            Command::new(tool)
                .arg("--version")
                .output()
                .is_ok_and(|o| o.status.success())
        };
        let Some(gxx) = find_tool("g++", "/usr/bin/g++") else {
            return false;
        };
        let dir = TempDir::new("host_toolchain_probe");
        let src = dir.path().join("probe.cpp");
        if fs::write(&src, "int main() { return 0; }\n").is_err() {
            return false;
        }
        runs("gcc")
            && Command::new(gxx)
                .arg(&src)
                .arg("-o")
                .arg(dir.path().join("probe"))
                .output()
                .is_ok_and(|o| o.status.success())
    });
    if !works {
        eprintln!("[SKIP] {test}: no working host gcc/g++ toolchain (pure sandbox?) - skipped link + run");
    }
    works
}

fn extract_elf_section<'a>(elf: &'a [u8], target_name: &str) -> Option<&'a [u8]> {
    if elf.len() < 64 || &elf[0..4] != b"\x7fELF" {
        return None;
    }
    let e_shoff = u64::from_le_bytes(elf[40..48].try_into().ok()?) as usize;
    let e_shentsize = u16::from_le_bytes(elf[58..60].try_into().ok()?) as usize;
    let e_shnum = u16::from_le_bytes(elf[60..62].try_into().ok()?) as usize;
    let e_shstrndx = u16::from_le_bytes(elf[62..64].try_into().ok()?) as usize;
    if e_shnum == 0 || e_shstrndx >= e_shnum {
        return None;
    }
    let shstr_hdr = e_shoff + e_shstrndx * e_shentsize;
    let shstr_off =
        u64::from_le_bytes(elf[shstr_hdr + 24..shstr_hdr + 32].try_into().ok()?) as usize;
    let shstr_sz =
        u64::from_le_bytes(elf[shstr_hdr + 32..shstr_hdr + 40].try_into().ok()?) as usize;
    let shstr = &elf[shstr_off..shstr_off + shstr_sz];

    for idx in 0..e_shnum {
        let sh = e_shoff + idx * e_shentsize;
        let st_name = u32::from_le_bytes(elf[sh..sh + 4].try_into().ok()?) as usize;
        if st_name < shstr.len() {
            let nul = shstr[st_name..]
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(0);
            let name = std::str::from_utf8(&shstr[st_name..st_name + nul]).unwrap_or("");
            if name == target_name {
                let off = u64::from_le_bytes(elf[sh + 24..sh + 32].try_into().ok()?) as usize;
                let sz = u64::from_le_bytes(elf[sh + 32..sh + 40].try_into().ok()?) as usize;
                return Some(&elf[off..off + sz]);
            }
        }
    }
    None
}

#[test]
fn heavy_cpp20_cute_layout_algebra_4tu_dedup_gxx_abi_and_native_arm64_exec() {
    let dir = TempDir::new("cute_cpp20_4tu");
    let hdr_path = dir.path().join("cute_layout.hpp");

    // Shared CuTe-style C++20 header exercising:
    // - Variadic non-type templates `Shape<int... Ns>`, `Stride<int... Ss>`
    // - Partial class template specialization `Layout<Shape<M, N>, Stride<S0, S1>>`
    // - `if constexpr` compile-time fast-path selection (`S1 == 1` contiguous row-major vs general strided)
    // - `constexpr` functions & global `constexpr` constants
    // - Namespaces, constructors (`CXXCtorInitializer` + default parameter), methods (`CXXThisExpr`),
    //   operator overloading (`operator()`, `operator+=`, `operator*`), references (`T&`), and lambdas!
    fs::write(
        &hdr_path,
        r#"#pragma once

namespace cute {

template <int... Ns>
struct Shape {};

template <int... Ss>
struct Stride {};

template <int... Xs>
constexpr int pack_product() {
    return (1 * ... * Xs);
}

template <typename Sh, typename St>
struct Layout;

// Partial specialization for 2D rank-2 CuTe Layout<Shape<M, N>, Stride<S0, S1>>
template <int M, int N, int S0, int S1>
struct Layout<Shape<M, N>, Stride<S0, S1>> {
    int base_offset;
    int scale;

    constexpr Layout(int base = 0, int sc = 1)
        : base_offset(base), scale(sc) {}

    constexpr int operator()(int r, int c) const {
        if constexpr (S1 == 1) {
            // Contiguous row-major fast path (else-branch discarded at compile time!)
            return base_offset + (r * S0 + c) * scale;
        } else if constexpr (S0 == 1) {
            // Contiguous col-major fast path
            return base_offset + (r + c * S1) * scale;
        } else {
            return base_offset + (r * S0 + c * S1) * scale;
        }
    }

    constexpr int size() const {
        return pack_product<M, N>();
    }

    constexpr int cosize_bound() const {
        return (M - 1) * S0 + (N - 1) * S1 + 1;
    }
};

class Accumulator {
    long total_;
    long steps_;
public:
    Accumulator(long init_val) : total_(init_val), steps_(0) {}

    Accumulator& operator+=(long delta) {
        total_ += delta;
        ++steps_;
        return *this;
    }

    long weighted(long factor) const {
        return total_ * factor + steps_;
    }

    long value() const { return total_; }
    long steps() const { return steps_; }
};

template <int M, int N, int K>
long gemm_tile_checksum(const int* a, const int* b, int base_bias) {
    Layout<Shape<M, K>, Stride<K, 1>> lay_a(0, 1);
    Layout<Shape<K, N>, Stride<1, K>> lay_b(0, 1);
    Layout<Shape<M, N>, Stride<N, 1>> lay_c(base_bias, 1);

    long total = 0;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            int acc = lay_c(i, j);
            for (int p = 0; p < K; ++p) {
                acc += a[lay_a(i, p)] * b[lay_b(p, j)];
            }
            total += acc;
        }
    }
    return total;
}

} // namespace cute

// Cross-ABI callbacks defined in g++-compiled harness and gpucc-clang-bridge TUs:
long gxx_callback_adjust(cute::Accumulator& acc, const cute::Layout<cute::Shape<4, 8>, cute::Stride<8, 1>>& lay, int row);
long tu1_compute_gemm(int& ref_counter);
long tu2_compute_strided(int& ref_counter);
long tu3_compute_lambda_accum(cute::Accumulator& shared_acc, int seed);
long tu4_compute_reduction(int seed);
"#,
    )
    .unwrap();

    let tu1 = dir.path().join("tu1.cpp");
    let tu2 = dir.path().join("tu2.cpp");
    let tu3 = dir.path().join("tu3.cpp");
    let tu4 = dir.path().join("tu4.cpp");
    let gxx_main = dir.path().join("gxx_main.cpp");

    // TU 1: Instantiates Layout<Shape<4,8>, Stride<8,1>>, gemm_tile_checksum<2,3,4>, static local helper, reference mutation
    fs::write(
        &tu1,
        r#"#include "cute_layout.hpp"

static int local_tu_salt(int x) { return x + 11; }

constexpr int kBiasTu1 = cute::pack_product<2, 3, 5>(); // 30

long tu1_compute_gemm(int& ref_counter) {
    int a[8] = {1, 2, 3, 4, 5, 6, 7, 8};       // 2x4
    int b[12] = {1, 0, 2, 1, 3, 1, 0, 2, 1, 1, 2, 0}; // 4x3 col-major
    cute::Layout<cute::Shape<4, 8>, cute::Stride<8, 1>> lay(kBiasTu1, 2);
    ref_counter += local_tu_salt(lay.size()); // +(32 + 11) = +43
    long g = cute::gemm_tile_checksum<2, 3, 4>(a, b, 5);
    return g + lay(2, 5); // g + (30 + (16 + 5)*2) = g + 72
}
"#,
    )
    .unwrap();

    // TU 2: Re-instantiates identical Layout<Shape<4,8>, Stride<8,1>> & gemm_tile_checksum<2,3,4>
    // (must be STB_WEAK deduplicated!) PLUS general strided Layout<Shape<3,5>, Stride<10,2>>!
    fs::write(
        &tu2,
        r#"#include "cute_layout.hpp"

static int local_tu_salt(int x) { return x + 29; }

long tu2_compute_strided(int& ref_counter) {
    int a[8] = {2, 1, 0, 3, 1, 4, 2, 1};
    int b[12] = {1, 2, 1, 0, 1, 1, 2, 1, 3, 0, 1, 2};
    cute::Layout<cute::Shape<4, 8>, cute::Stride<8, 1>> shared_lay(10); // default scale = 1
    cute::Layout<cute::Shape<3, 5>, cute::Stride<10, 2>> pitch_lay(100, 1);
    ref_counter += local_tu_salt(shared_lay.cosize_bound()); // +(32 + 29) = +61
    long g = cute::gemm_tile_checksum<2, 3, 4>(a, b, 1);
    return g + shared_lay(1, 3) + pitch_lay(2, 4); // g + (10 + 11) + (100 + 20 + 8) = g + 149
}
"#,
    )
    .unwrap();

    // TU 3: Re-instantiates Layout<Shape<4,8>, Stride<8,1>>, uses C++20 `[&]` and `[=]` lambdas,
    // operator overloading (`Accumulator::operator+=`), AND calls back into g++-compiled `gxx_callback_adjust`!
    fs::write(
        &tu3,
        r#"#include "cute_layout.hpp"

long tu3_compute_lambda_accum(cute::Accumulator& shared_acc, int seed) {
    cute::Layout<cute::Shape<4, 8>, cute::Stride<8, 1>> lay(4, 3);
    long local_hits = 0;
    auto accumulate_row = [&](int row) {
        int idx0 = lay(row, 1);
        int idx1 = lay(row, 2);
        local_hits += 1;
        return static_cast<long>(idx0 + idx1);
    };
    auto scale_by_seed = [=](long v) {
        return v + static_cast<long>(seed * 2);
    };

    (shared_acc += accumulate_row(1)) += scale_by_seed(5);
    long from_gxx = gxx_callback_adjust(shared_acc, lay, 3);
    return from_gxx + local_hits + lay.size();
}
"#,
    )
    .unwrap();

    // TU 4: Re-instantiates Layout<Shape<4,8>, Stride<8,1>> & gemm_tile_checksum<2,3,4> + pointer arithmetic,
    // switch/do-while/ternary/short-circuit && ||
    fs::write(
        &tu4,
        r#"#include "cute_layout.hpp"

long tu4_compute_reduction(int seed) {
    cute::Layout<cute::Shape<4, 8>, cute::Stride<8, 1>> lay(0, 1);
    int buf[8] = {3, 6, 9, 12, 15, 18, 21, 24};
    int* p = &buf[0];
    int* end = p + 8;
    long sum = 0;
    do {
        int v = *p++;
        if ((v > 5 && v < 20) || v == 24) {
            sum += (v % 6 == 0) ? (v * 2) : v;
        }
    } while (p < end);

    int a[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    int b[12] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    long g = cute::gemm_tile_checksum<2, 3, 4>(a, b, 0); // 2*3 * 4 = 24
    return sum + g + lay(3, 7) + seed; // sum + 24 + 31 + seed
}
"#,
    )
    .unwrap();

    // 5th TU compiled by real `g++ -std=c++20` to verify 100% bidirectional Itanium C++ ABI compatibility!
    fs::write(
        &gxx_main,
        r#"#include "cute_layout.hpp"
#include <cstdio>

long gxx_callback_adjust(
    cute::Accumulator& acc,
    const cute::Layout<cute::Shape<4, 8>, cute::Stride<8, 1>>& lay,
    int row
) {
    acc += lay(row, 4);
    return acc.weighted(2);
}

static long ref_tu1(int& ref_counter) {
    int a[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    int b[12] = {1, 0, 2, 1, 3, 1, 0, 2, 1, 1, 2, 0};
    cute::Layout<cute::Shape<4, 8>, cute::Stride<8, 1>> lay(30, 2);
    ref_counter += (lay.size() + 11);
    return cute::gemm_tile_checksum<2, 3, 4>(a, b, 5) + lay(2, 5);
}

static long ref_tu2(int& ref_counter) {
    int a[8] = {2, 1, 0, 3, 1, 4, 2, 1};
    int b[12] = {1, 2, 1, 0, 1, 1, 2, 1, 3, 0, 1, 2};
    cute::Layout<cute::Shape<4, 8>, cute::Stride<8, 1>> shared_lay(10);
    cute::Layout<cute::Shape<3, 5>, cute::Stride<10, 2>> pitch_lay(100, 1);
    ref_counter += (shared_lay.cosize_bound() + 29);
    return cute::gemm_tile_checksum<2, 3, 4>(a, b, 1) + shared_lay(1, 3) + pitch_lay(2, 4);
}

static long ref_tu3(cute::Accumulator& shared_acc, int seed) {
    cute::Layout<cute::Shape<4, 8>, cute::Stride<8, 1>> lay(4, 3);
    long local_hits = 1;
    long r1 = static_cast<long>(lay(1, 1) + lay(1, 2));
    long s5 = 5 + static_cast<long>(seed * 2);
    (shared_acc += r1) += s5;
    long from_gxx = gxx_callback_adjust(shared_acc, lay, 3);
    return from_gxx + local_hits + lay.size();
}

static long ref_tu4(int seed) {
    cute::Layout<cute::Shape<4, 8>, cute::Stride<8, 1>> lay(0, 1);
    int buf[8] = {3, 6, 9, 12, 15, 18, 21, 24};
    long sum = 0;
    for (int i = 0; i < 8; ++i) {
        int v = buf[i];
        if ((v > 5 && v < 20) || v == 24) {
            sum += (v % 6 == 0) ? (v * 2) : v;
        }
    }
    int a[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    int b[12] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    long g = cute::gemm_tile_checksum<2, 3, 4>(a, b, 0);
    return sum + g + lay(3, 7) + seed;
}

int main() {
    int counter_actual = 7;
    long r1 = tu1_compute_gemm(counter_actual);
    long r2 = tu2_compute_strided(counter_actual);
    cute::Accumulator acc_actual(100);
    long r3 = tu3_compute_lambda_accum(acc_actual, 9);
    long r4 = tu4_compute_reduction(13);

    int counter_expected = 7;
    long e1 = ref_tu1(counter_expected);
    long e2 = ref_tu2(counter_expected);
    cute::Accumulator acc_expected(100);
    long e3 = ref_tu3(acc_expected, 9);
    long e4 = ref_tu4(13);

    std::printf(
        "actual=(%ld,%ld,%ld,%ld,cnt=%d,acc=%ld,steps=%ld) expected=(%ld,%ld,%ld,%ld,cnt=%d,acc=%ld,steps=%ld)\n",
        r1, r2, r3, r4, counter_actual, acc_actual.value(), acc_actual.steps(),
        e1, e2, e3, e4, counter_expected, acc_expected.value(), acc_expected.steps()
    );

    if (r1 != e1 || r2 != e2 || r3 != e3 || r4 != e4
        || counter_actual != counter_expected
        || acc_actual.value() != acc_expected.value()
        || acc_actual.steps() != acc_expected.steps()) {
        return 1;
    }
    return 0;
}
"#,
    )
    .unwrap();

    let cfg = ClangAstConfig {
        std_flag: Some("-std=c++20".to_string()),
        extra_frontend_args: vec![
            "-I".to_string(),
            dir.path().to_string_lossy().into_owned(),
        ],
        ..ClangAstConfig::default()
    };

    let host_target = if cfg!(target_arch = "aarch64") {
        TargetArch::AArch64
    } else {
        TargetArch::X86_64
    };

    let tus = vec![tu1, tu2, tu3, tu4];
    let (artifacts, stats) =
        compile_batch_to_artifacts(&tus, host_target, false, &cfg).expect("compile 4 C++20 TUs");

    // 1. Verify Cross-TU STB_WEAK Template Deduplication!
    assert_eq!(stats.tu_count, 4);
    assert!(
        stats.deduplicated_weak_instances_skipped >= 8,
        "expected repeated Layout<Shape<4,8>,Stride<8,1>> & gemm_tile_checksum<2,3,4> instantiations across 4 TUs to deduplicate, got {stats:?}"
    );
    assert!(
        stats.unique_weak_instances_compiled < stats.total_weak_instances_seen,
        "unique compiled weak templates must be strictly smaller than total seen: {stats:?}"
    );
    assert!(
        stats
            .deduplicated_symbols
            .iter()
            .any(|s| s.contains("Layout") && s.contains("Shape") && s.contains("Stride")),
        "expected mangled CuTe Layout<Shape,Stride> specialization in deduplicated_symbols: {:?}",
        stats.deduplicated_symbols
    );
    assert!(
        stats
            .deduplicated_symbols
            .iter()
            .any(|s| s.contains("gemm_tile_checksum")),
        "expected mangled gemm_tile_checksum<2,3,4> in deduplicated_symbols: {:?}",
        stats.deduplicated_symbols
    );

    // Write the 4 gpucc-clang-bridge ELF64 `.o` files to disk and link with `g++`-compiled `gxx_main.cpp`!
    let mut obj_paths = Vec::with_capacity(4);
    for (idx, (_, bytes)) in artifacts.iter().enumerate() {
        assert_eq!(&bytes[0..4], b"\x7fELF");
        let o_path = dir.path().join(format!("bridge_tu_{idx}.o"));
        fs::write(&o_path, bytes).expect("write .o");
        obj_paths.push(o_path);
    }

    if !host_link_toolchain_works("heavy_cpp20_cute_layout_algebra_4tu_dedup_gxx_abi_and_native_arm64_exec") {
        return;
    }
    let gxx_bin = find_tool("g++", "/usr/bin/g++").expect("g++ must be available for Itanium ABI link test");
    let exe_path = dir.path().join("cute_cpp20_abi_test");
    let mut link_cmd = Command::new(&gxx_bin);
    link_cmd
        .arg("-std=c++20")
        .arg("-I")
        .arg(dir.path())
        .arg(&gxx_main);
    for op in &obj_paths {
        link_cmd.arg(op);
    }
    link_cmd.arg("-o").arg(&exe_path);
    let link_out = link_cmd.output().expect("invoke g++ linker");
    assert!(
        link_out.status.success(),
        "g++ link against gpucc-clang-bridge C++20 objects failed:\n{}",
        String::from_utf8_lossy(&link_out.stderr)
    );

    // Execute natively on ARM64 (or x86_64 host) and verify exact numerical match!
    let run_out = Command::new(&exe_path)
        .output()
        .expect("execute linked C++20 binary");
    let stdout = String::from_utf8_lossy(&run_out.stdout);
    assert!(
        run_out.status.success(),
        "C++20 Itanium ABI binary exited {:?}:\nstdout: {stdout}\nstderr: {}",
        run_out.status.code(),
        String::from_utf8_lossy(&run_out.stderr)
    );
    assert!(
        stdout.contains("actual=(") && stdout.contains("expected=("),
        "unexpected stdout: {stdout}"
    );
}

#[test]
fn single_source_cu_cpp20_templated_kernel_ptxas_sm90_fatbin_gpucc_ld_cuobjdump_and_arm64_exec() {
    let dir = TempDir::new("single_source_cu20");
    let cu_path = dir.path().join("cute_templated_kernel.cu");

    // Single-source `.cu` program using C++20 partial template specialization, `if constexpr`,
    // `__device__` function template, `__global__` kernel template, and host C++20 verification `main()`!
    fs::write(
        &cu_path,
        r#"
namespace cute_gpu {

template <int... Ds>
struct TileShape {};

template <typename ShapeT, int STRIDE_R>
struct TileLayout;

template <int ROWS, int COLS, int STRIDE_R>
struct TileLayout<TileShape<ROWS, COLS>, STRIDE_R> {
    int offset;
    constexpr __host__ __device__ TileLayout(int off = 0) : offset(off) {}
    constexpr __host__ __device__ int index(int r, int c) const {
        if constexpr (STRIDE_R == COLS) {
            return offset + r * COLS + c;
        } else {
            return offset + r * STRIDE_R + c;
        }
    }
    constexpr __host__ __device__ int elements() const { return ROWS * COLS; }
};

template <int BLOCK_DIM, typename T>
__device__ T fused_tile_op(T x, T alpha, T bias) {
    if constexpr (BLOCK_DIM >= 128) {
        return x * alpha + bias;
    } else {
        return x + bias;
    }
}

template <int BLOCK_DIM, int ROWS, int COLS>
__global__ void cute_tiled_fma_kernel(const float* src, float* dst, float alpha, int n) {
    int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid < n) {
        int r = tid / COLS;
        int c = tid % COLS;
        TileLayout<TileShape<ROWS, COLS>, COLS> layout(0);
        int linear_idx = layout.index(r, c);
        dst[linear_idx] = dst[linear_idx] + fused_tile_op<BLOCK_DIM, float>(src[linear_idx], alpha, 2.0f);
    }
}

// Explicit template instantiation of our C++20 `__global__` kernel specialization
template __global__ void cute_tiled_fma_kernel<128, 4, 8>(const float*, float*, float, int);

} // namespace cute_gpu

int unused_host_dead_code(int x) {
    return x * 777;
}

int main() {
    cute_gpu::TileLayout<cute_gpu::TileShape<4, 8>, 8> host_lay(5);
    int idx = host_lay.index(2, 3);       // 5 + 2*8 + 3 = 24
    int total = host_lay.elements();      // 4 * 8 = 32
    auto host_lambda = [&](int bonus) {
        return idx + total + bonus;       // 24 + 32 + 17 = 73
    };
    return host_lambda(17);               // 73
}
"#,
    )
    .unwrap();

    let cfg = ClangAstConfig {
        std_flag: Some("-std=c++20".to_string()),
        cuda_gpu_arch: "sm_90".to_string(),
        ..ClangAstConfig::default()
    };

    // 1. Lower CUDA device AST via `gpucc-clang-bridge` -> `gpucc-ir` `MirModule` -> `PTX 8.0`!
    let dev_mir = lower_file_to_mir(&cu_path, SourceDialect::CudaDevice, &cfg)
        .expect("lower .cu device AST to MIR");
    assert!(
        dev_mir
            .funcs
            .iter()
            .any(|f| f.name.contains("cute_tiled_fma_kernel")),
        "device MIR missing instantiated cute_tiled_fma_kernel<128,4,8>: {:?}",
        dev_mir.funcs.iter().map(|f| &f.name).collect::<Vec<_>>()
    );
    assert!(
        dev_mir
            .funcs
            .iter()
            .any(|f| f.name.contains("fused_tile_op")),
        "device MIR missing transitive __device__ template fused_tile_op<128,float>"
    );

    let (ptx_artifacts, _) = compile_batch_to_artifacts(
        std::slice::from_ref(&cu_path),
        TargetArch::Ptx,
        false,
        &cfg,
    )
    .expect("emit PTX 8.0 from .cu device AST");
    let ptx_bytes = &ptx_artifacts[0].1;
    let ptx_text = std::str::from_utf8(ptx_bytes).expect("valid UTF-8 PTX");
    assert!(ptx_text.contains(".version 8.0"), "PTX missing .version 8.0:\n{ptx_text}");
    assert!(ptx_text.contains(".target sm_90"), "PTX missing .target sm_90:\n{ptx_text}");
    assert!(
        ptx_text.contains(".visible .entry _Z") && ptx_text.contains("cute_tiled_fma_kernel"),
        "PTX missing Itanium-mangled .entry kernel:\n{ptx_text}"
    );
    assert!(
        ptx_text.contains("%tid.x") && ptx_text.contains("%ctaid.x") && ptx_text.contains("%ntid.x"),
        "PTX missing GPU special register reads:\n{ptx_text}"
    );

    // 2. Assemble PTX 8.0 into a real `sm_90` SASS cubin with `ptxas -arch=sm_90`
    //    (with pure-FOSS Nix sandbox fallback when unfree `ptxas` is intentionally excluded).
    let (cubin_bytes, used_real_ptxas) = if let Some(ptxas) = find_tool("ptxas", NIX_PTXAS_FALLBACK)
    {
        let ptx_file = dir.path().join("cute_kernel.ptx");
        let cubin_file = dir.path().join("cute_kernel.cubin");
        fs::write(&ptx_file, ptx_bytes).unwrap();
        let ptxas_out = Command::new(&ptxas)
            .args(["-arch=sm_90"])
            .arg(&ptx_file)
            .arg("-o")
            .arg(&cubin_file)
            .output()
            .expect("invoke ptxas -arch=sm_90");
        assert!(
            ptxas_out.status.success(),
            "ptxas -arch=sm_90 failed on emitted PTX 8.0:\n{}\nPTX:\n{ptx_text}",
            String::from_utf8_lossy(&ptxas_out.stderr)
        );
        let bytes = fs::read(&cubin_file).expect("read sm_90 cubin");
        assert_eq!(&bytes[0..4], b"\x7fELF", "assembled cubin must be ELF");
        (bytes, true)
    } else if std::env::var_os("GPUCC_PURE_SANDBOX").is_some() {
        let mut stub = vec![0u8; 64];
        stub[0..8].copy_from_slice(b"\x7fELF\x02\x01\x01\x33");
        (stub, false)
    } else {
        panic!("ptxas must be available in /nix/store or PATH");
    };

    // 3. Lower `.cu` host AST to native freestanding ELF64 `.o` + pack `.nv_fatbin` via `gpucc-driver`,
    //    and link in memory via `gpucc-ld` (`SealedMemfd` + `--gc-sections` + `--icf=safe`)!
    let (host_arch, fatbin_arch) = if cfg!(target_arch = "aarch64") {
        (TargetArch::AArch64, HostElfArch::AArch64)
    } else {
        (TargetArch::X86_64, HostElfArch::X86_64)
    };
    let (host_artifacts, _) = compile_batch_to_artifacts(
        std::slice::from_ref(&cu_path),
        host_arch,
        true, // freestanding `_start` for static `gpucc-ld` executable!
        &cfg,
    )
    .expect("compile .cu host AST to native ELF64 .o");
    let host_obj_bytes = &host_artifacts[0].1;

    let fatbin_images = vec![
        FatbinImage::cubin(90, cubin_bytes),
        FatbinImage::ptx(90, 8, 0, ptx_bytes.clone()),
    ];
    let fatbin_obj_bytes = pack_fatbin_elf_object(
        &fatbin_images,
        &FatbinPackOptions {
            host_arch: fatbin_arch,
            rdc: false,
            global_wrapper_symbol: Some("__gpucc_fatbin_wrapper".to_string()),
            scrub_nix_store_paths: true,
            ..FatbinPackOptions::default()
        },
    )
    .expect("pack sm_90 SASS + PTX 8.0 into .nv_fatbin ELF64 .o");

    let host_memfd = SealedMemfd::create_from_bytes("cu_host.o", host_obj_bytes)
        .expect("create SealedMemfd for host.o");
    let fatbin_memfd = SealedMemfd::create_from_bytes("cu_fatbin.o", &fatbin_obj_bytes)
        .expect("create SealedMemfd for fatbin.o");
    let link_inputs = vec![
        MappedInput::from_sealed_memfd("cu_host.o", &host_memfd),
        MappedInput::from_sealed_memfd("cu_fatbin.o", &fatbin_memfd),
    ];
    let linked = link_mapped_inputs(
        &link_inputs,
        &LinkerConfig {
            entry_symbol: "_start".to_string(),
            base_addr: gpucc_ld::DEFAULT_BASE_ADDR,
            gc_sections: true,
            icf: IcfMode::Safe,
            merge_strings: true,
            ..LinkerConfig::default()
        },
    )
    .expect("link host.o + fatbin.o via gpucc-ld");

    // Confirm dead host code was GC-stripped while SHF_GNU_RETAIN preserved `.nv_fatbin`!
    assert!(
        linked.stats.gc_dead_sections_removed >= 1,
        "expected unused_host_dead_code to be stripped by gpucc-ld --gc-sections"
    );
    let fatbin_sec = extract_elf_section(&linked.bytes, ".nv_fatbin")
        .expect("linked executable must retain .nv_fatbin section");
    let parsed_entries = parse_fatbin_container(fatbin_sec).expect("parse .nv_fatbin");
    assert!(
        parsed_entries
            .iter()
            .any(|e| e.kind == FatbinImageKind::ElfCubin && e.header.sm_arch == 90)
    );
    assert!(
        parsed_entries
            .iter()
            .any(|e| e.kind == FatbinImageKind::Ptx && e.header.sm_arch == 90)
    );

    let linked_exe = dir.path().join("cute_cuda_app");
    fs::write(&linked_exe, &linked.bytes).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(&linked_exe).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&linked_exe, perms).unwrap();
    }

    // 4. Verify with official NVIDIA `cuobjdump -elf -ptx` when present!
    if used_real_ptxas
        && let Some(cuobjdump) = find_tool("cuobjdump", NIX_CUOBJDUMP_FALLBACK)
    {
        let dump_out = Command::new(&cuobjdump)
            .args(["-elf", "-ptx"])
            .arg(&linked_exe)
            .output()
            .expect("run cuobjdump -elf -ptx");
        let dump_stdout = String::from_utf8_lossy(&dump_out.stdout);
        assert!(
            dump_out.status.success(),
            "cuobjdump -elf -ptx failed:\n{}",
            String::from_utf8_lossy(&dump_out.stderr)
        );
        assert!(
            dump_stdout.contains("cute_tiled_fma_kernel") && dump_stdout.contains("sm_90"),
            "cuobjdump -elf -ptx missing templated kernel or sm_90:\n{dump_stdout}"
        );
    } else if std::env::var_os("GPUCC_PURE_SANDBOX").is_none() {
        panic!("cuobjdump must be available in /nix/store or PATH");
    }

    // 5. Execute linked ARM64 executable natively!
    let status = Command::new(&linked_exe)
        .status()
        .expect("execute linked ARM64 .cu binary");
    assert_eq!(status.code(), Some(73), "expected exit code 73 (24 + 32 + 17)");
}

#[test]
fn cli_driver_cmake_probes_c11_multi_tu_and_x86_64_cross_codegen() {
    let dir = TempDir::new("cli_c11_and_probes");
    let bridge_bin = PathBuf::from(env!("CARGO_BIN_EXE_gpucc-clang-bridge"));

    // 1. Verify CMake / Nix compiler probes (`--version`, `-v`, `-dumpmachine`, `expand-response-params`)
    for flag in ["--version", "-v", "-dumpmachine"] {
        let out = Command::new(&bridge_bin)
            .arg(flag)
            .output()
            .expect("probe bridge CLI");
        assert!(out.status.success(), "probe `{flag}` failed");
    }

    // 2. Multi-TU C11 compilation via `@response` file + `-MMD -MF` + native execution
    let c1 = dir.path().join("math_tu.c");
    let c2 = dir.path().join("main_tu.c");
    fs::write(
        &c1,
        r#"
struct Pair { int a; long b; };

static int file_private_scale(int x) { return x * 3; }

long eval_pair_sum(int n) {
    struct Pair p = { 4, 10 };
    long acc = p.a + p.b;
    for (int i = 1; i <= n; ++i) {
        switch (i % 3) {
            case 0: acc += file_private_scale(i); break;
            case 1: acc += i + 2; break;
            default: acc += i; break;
        }
    }
    return acc;
}
"#,
    )
    .unwrap();

    fs::write(
        &c2,
        r#"
static int file_private_scale(int x) { return x * 10; }
extern long eval_pair_sum(int n);

int main(void) {
    const char* tag = "OK";
    long v = eval_pair_sum(5); // 14 + (1+2) + 2 + (3*3) + (4+2) + 5 = 14 + 3 + 2 + 9 + 6 + 5 = 39
    if (tag[0] != 'O' || tag[1] != 'K') return 99;
    return (int)(v + file_private_scale(2)); // 39 + 20 = 59
}
"#,
    )
    .unwrap();

    let dep_file = dir.path().join("c11_build.d");
    let exe_out = dir.path().join("c11_app");
    let rsp_file = dir.path().join("build.rsp");
    fs::write(
        &rsp_file,
        format!(
            "-std=gnu11\n-MMD\n-MF\n{}\n{}\n{}\n-o\n{}\n",
            dep_file.display(),
            c1.display(),
            c2.display(),
            exe_out.display()
        ),
    )
    .unwrap();

    // The bridge CLI links through the host `gcc`: link + run only when that toolchain works.
    if host_link_toolchain_works("cli_driver_cmake_probes_c11_multi_tu_and_x86_64_cross_codegen") {
        let build_out = Command::new(&bridge_bin)
            .arg(format!("@{}", rsp_file.display()))
            .output()
            .expect("run gpucc-clang-bridge @build.rsp");
        assert!(
            build_out.status.success(),
            "C11 @response build failed:\n{}",
            String::from_utf8_lossy(&build_out.stderr)
        );
        assert!(dep_file.is_file(), "expected -MMD depfile");

        let run_st = Command::new(&exe_out).status().expect("run c11_app");
        assert_eq!(run_st.code(), Some(59));
    }

    // 3. Verify `EM_X86_64` cross-target `.o` emission from the exact same C11 TUs!
    let x86_obj = dir.path().join("math_x86_64.o");
    let x86_out = Command::new(&bridge_bin)
        .args(["--target=x86_64", "-c"])
        .arg(&c1)
        .arg("-o")
        .arg(&x86_obj)
        .output()
        .expect("cross-compile C11 to EM_X86_64");
    assert!(
        x86_out.status.success(),
        "x86_64 cross-compile failed:\n{}",
        String::from_utf8_lossy(&x86_out.stderr)
    );
    let x86_bytes = fs::read(&x86_obj).unwrap();
    assert_eq!(&x86_bytes[0..4], b"\x7fELF");
    assert_eq!(u16::from_le_bytes([x86_bytes[18], x86_bytes[19]]), 62); // EM_X86_64
}

#[test]
fn system_headers_cstdint_type_traits_filtering_and_by_value_struct_abi() {
    let dir = TempDir::new("sys_headers_and_byval_struct");
    let hdr = dir.path().join("coord.hpp");
    let bridge_tu = dir.path().join("bridge_coord.cpp");
    let gxx_tu = dir.path().join("gxx_coord_main.cpp");

    fs::write(
        &hdr,
        r#"#pragma once
#include <cstdint>
#include <type_traits>

struct Coord2D {
    std::int32_t row;
    std::int32_t col;
};

template <typename T>
constexpr T clamp_positive(T v) {
    if constexpr (std::is_signed_v<T>) {
        return v < 0 ? static_cast<T>(0) : v;
    } else {
        return v;
    }
}

Coord2D bridge_transform_coord(Coord2D in_c, std::int32_t scale);
std::int64_t gxx_consume_coord(Coord2D c);
"#,
    )
    .unwrap();

    fs::write(
        &bridge_tu,
        r#"#include "coord.hpp"

Coord2D bridge_transform_coord(Coord2D in_c, std::int32_t scale) {
    Coord2D out = {
        clamp_positive<std::int32_t>(in_c.row) * scale + 3,
        clamp_positive<std::int32_t>(in_c.col) * scale + 7
    };
    return out;
}

std::int64_t bridge_roundtrip(std::int32_t r, std::int32_t c) {
    Coord2D tmp = { r, c };
    Coord2D xformed = bridge_transform_coord(tmp, 4);
    return gxx_consume_coord(xformed);
}
"#,
    )
    .unwrap();

    fs::write(
        &gxx_tu,
        r#"#include "coord.hpp"

std::int64_t bridge_roundtrip(std::int32_t r, std::int32_t c);

std::int64_t gxx_consume_coord(Coord2D c) {
    return static_cast<std::int64_t>(c.row) * 100 + static_cast<std::int64_t>(c.col);
}

int main() {
    // r=-5 -> clamped 0 -> 0*4 + 3 = 3; c=6 -> 6*4 + 7 = 31 => 3*100 + 31 = 331
    std::int64_t res = bridge_roundtrip(-5, 6);
    Coord2D direct = bridge_transform_coord(Coord2D{2, 5}, 3); // row=9, col=22
    if (res != 331 || direct.row != 9 || direct.col != 22) {
        return 1;
    }
    return 0;
}
"#,
    )
    .unwrap();

    let cfg = ClangAstConfig {
        std_flag: Some("-std=c++20".to_string()),
        extra_frontend_args: vec!["-I".to_string(), dir.path().to_string_lossy().into_owned()],
        ..ClangAstConfig::default()
    };

    // Verify system headers (<cstdint>, <type_traits>) were cleanly filtered out: only the 3
    // user/instantiated functions should exist in the lowered MIR!
    let mir = lower_file_to_mir(&bridge_tu, SourceDialect::Cpp20, &cfg)
        .expect("lower bridge_coord.cpp with <cstdint> and <type_traits>");
    assert!(
        mir.funcs.len() <= 4,
        "system header bloat leaked into MIR functions ({} funcs): {:?}",
        mir.funcs.len(),
        mir.funcs.iter().map(|f| &f.name).collect::<Vec<_>>()
    );

    let host_target = if cfg!(target_arch = "aarch64") {
        TargetArch::AArch64
    } else {
        TargetArch::X86_64
    };
    let (objs, _) = compile_batch_to_artifacts(
        std::slice::from_ref(&bridge_tu),
        host_target,
        false,
        &cfg,
    )
    .expect("compile bridge_coord.cpp");
    let obj_path = dir.path().join("bridge_coord.o");
    fs::write(&obj_path, &objs[0].1).unwrap();

    if !host_link_toolchain_works("system_headers_cstdint_type_traits_filtering_and_by_value_struct_abi") {
        return;
    }
    let gxx = find_tool("g++", "/usr/bin/g++").expect("g++");
    let exe = dir.path().join("coord_test");
    let out = Command::new(&gxx)
        .args(["-std=c++20", "-I"])
        .arg(dir.path())
        .arg(&gxx_tu)
        .arg(&obj_path)
        .arg("-o")
        .arg(&exe)
        .output()
        .expect("link with g++");
    assert!(
        out.status.success(),
        "g++ link failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let st = Command::new(&exe).status().expect("run coord_test");
    assert!(st.success(), "by-value Coord2D struct ABI test failed");
}
