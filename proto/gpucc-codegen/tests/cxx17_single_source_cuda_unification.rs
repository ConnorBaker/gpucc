//! Deliverable 3 Verification Suite:
//! Single-Source C++17/20 CUDA Unification (`<<<...>>>`, `__shared__`, `__constant__`,
//! `__launch_bounds__`, device builtins, and inline PTX `asm volatile(...)`) inside C++17
//! templated CuTe-style `.cu` translation units — verified through `ptxas` assembly AND live
//! NVIDIA GB10 execution against `libcudart.so` when present!

mod common;

use std::fs;
use std::mem::size_of;

use common::{
    SHT_INIT_ARRAY, assemble_ptx_with, link_cudart_and_run, parse_elf64, scratch_dir, skip_note,
};
use gpucc_algebra::ParallelCpuBackend;
use gpucc_codegen::codegen_ptx::{emit_ptx_module_with_arch, ptx_version_for_arch};
use gpucc_codegen::emit_cuda_host_elf;
use gpucc_driver::{FatbinImage, build_fatbin_container};
use gpucc_fe::compile_pipeline;
use gpucc_ir::TargetArch;
use gpucc_ir::cuda_abi::{
    CudaAbiConfig, DEFAULT_FATBIN_WRAPPER_SYMBOL, deterministic_cuda_module_id,
};
use gpucc_ir::mir::MirInst;

#[test]
fn cute_cxx17_templated_single_source_cuda_launch_ptxas_and_live_gb10() {
    let test = "cute_cxx17_templated_single_source_cuda_launch_ptxas_and_live_gb10";
    assert_eq!(size_of::<MirInst>(), 16);

    let cu_src = r#"
extern "C" int printf(const char* fmt, int a, int b, int c);

__constant__ float c_scale_bias[2];

namespace cute {
    template<int M, int N>
    struct Shape {
        static constexpr int kRows = M;
        static constexpr int kCols = N;
    };

    template<int S0, int S1>
    struct Stride {
        static constexpr int kRowStride = S0;
        static constexpr int kColStride = S1;
    };

    template<typename T>
    struct Size;

    template<int M, int N>
    struct Size<Shape<M, N>> {
        static constexpr int value = M * N;
    };

    template<typename ShapeT, typename StrideT>
    struct Layout {
        static constexpr int kExtent = Size<ShapeT>::value;

        __host__ __device__ constexpr int operator()(int r, int c) const {
            return r * StrideT::kRowStride + c * StrideT::kColStride;
        }
    };

    static_assert(Size<Shape<4, 8>>::value == 32, "4x8 tile extent");
}

template<typename T, int M, int N, int BLOCK>
__global__ __launch_bounds__(BLOCK, 2) void cute_tile_reduce_kernel(
    const T* g_in,
    T* g_tile_out,
    T* g_block_sum,
    int* g_grid_check
) {
    using TileLayout = cute::Layout<cute::Shape<M, N>, cute::Stride<N, 1>>;
    static_assert(TileLayout::kExtent == BLOCK, "tile extent matches block size");

    __shared__ T s_tile[TileLayout::kExtent];
    extern __shared__ T s_dyn[];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int bdim = blockDim.x;
    int gspan = gridDim.x * gridDim.y * gridDim.z;

    TileLayout layout{};
    int row = tid / N;
    int col = tid % N;
    int idx_in_tile = layout(row, col);
    int global_idx = bid * bdim + idx_in_tile;

    auto load_scaled = [=] __host__ __device__ (T raw) {
        float sc = c_scale_bias[0];
        float bi = c_scale_bias[1];
        float prod = raw * sc;
        float out_v = 0.0f;
        asm volatile("add.f32 %0, %1, %2;" : "=f"(out_v) : "f"(prod), "f"(bi));
        return (T)out_v;
    };

    T val = load_scaled(g_in[global_idx]);
    s_tile[idx_in_tile] = val;
    s_dyn[tid] = val;
    __syncthreads();

    // Transpose-neighbor mix using CuTe layout + dynamic shared memory
    int mate = (tid + 1) % BLOCK;
    T mixed = (T)0.5f * (s_tile[idx_in_tile] + s_dyn[mate]);
    g_tile_out[global_idx] = mixed;
    __syncthreads();

    // Warp-level shuffle down reduction across 32-lane warp
    float wsum = (float)val;
    wsum += __shfl_down_sync(0xffffffffu, wsum, 16);
    wsum += __shfl_down_sync(0xffffffffu, wsum, 8);
    wsum += __shfl_down_sync(0xffffffffu, wsum, 4);
    wsum += __shfl_down_sync(0xffffffffu, wsum, 2);
    wsum += __shfl_down_sync(0xffffffffu, wsum, 1);

    if (tid == 0) {
        atomicAdd(g_block_sum, (T)wsum);
        atomicAdd(g_grid_check, gspan);
    }
}

int main() {
    constexpr int kBlocks = 2;
    constexpr int kThreads = 32;
    constexpr int kTotal = kBlocks * kThreads;

    float h_in[kTotal];
    float h_out[kTotal];
    for (int i = 0; i < kTotal; ++i) {
        h_in[i] = (float)(i + 1);
        h_out[i] = 0.0f;
    }

    // Upload scale = 2.0f, bias = 0.5f to `__constant__` memory using C++ 3-arg `cudaMemcpyToSymbol`!
    float h_sb[2] = {2.0f, 0.5f};
    if (cudaMemcpyToSymbol(c_scale_bias, h_sb, sizeof(h_sb)) != 0) {
        return 10;
    }

    // C++ typed `T**` `cudaMalloc(&d_ptr, bytes)` without C `(void**)` cast!
    float* d_in = nullptr;
    float* d_out = nullptr;
    float* d_sum = nullptr;
    int* d_gcheck = nullptr;
    if (cudaMalloc(&d_in, kTotal * sizeof(float)) != 0) return 11;
    if (cudaMalloc(&d_out, kTotal * sizeof(float)) != 0) return 12;
    if (cudaMalloc(&d_sum, sizeof(float)) != 0) return 13;
    if (cudaMalloc(&d_gcheck, sizeof(int)) != 0) return 14;

    float zero_f = 0.0f;
    int zero_i = 0;
    cudaMemcpy(d_in, h_in, kTotal * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sum, &zero_f, sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_gcheck, &zero_i, sizeof(int), cudaMemcpyHostToDevice);

    dim3 grid(kBlocks, 1, 1);
    dim3 block(kThreads, 1, 1);
    cute_tile_reduce_kernel<float, 4, 8, 32><<<grid, block, kThreads * sizeof(float), 0>>>(
        d_in, d_out, d_sum, d_gcheck
    );
    if (cudaDeviceSynchronize() != 0) {
        return 20;
    }

    float h_sum = 0.0f;
    int h_gcheck = 0;
    cudaMemcpy(h_out, d_out, kTotal * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_gcheck, d_gcheck, sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_sum);
    cudaFree(d_gcheck);

    // Expected total sum across 64 elements: sum_{i=1..64} (2.0 * i + 0.5) = 2.0 * 2080 + 32 = 4192.0!
    int sum_i = (int)(h_sum + 0.5f);
    if (sum_i != 4192) return 31;
    // 2 blocks each atomicAdd gspan (2) -> 4
    if (h_gcheck != 4) return 32;

    // Spot-check block 0 mixed output: val(i) = 2*(i+1) + 0.5; h_out[0] = 0.5*(2.5 + 4.5) = 3.5 -> *2 = 7
    int out0_x2 = (int)(h_out[0] * 2.0f + 0.5f);
    if (out0_x2 != 7) return 33;

    printf("CXX17_CUTE_CUDA_GB10_OK sum=%d gcheck=%d out0_x2=%d\n", sum_i, h_gcheck, out0_x2);
    return 0;
}
"#;

    let backend = ParallelCpuBackend::with_threads(4);

    // 1. Check language selection by the actual C++ template specialization
    // and its CUDA execution attributes, not by a parser routing heuristic.
    let pipeline = compile_pipeline(&[("cute_launch.cu", cu_src)], &backend)
        .expect("compile cute_launch.cu")
        .into_mir_pipeline();
    let kernel = pipeline
        .split
        .device
        .funcs
        .iter()
        .find(|f| f.name == "_Z23cute_tile_reduce_kernelIfLi4ELi8ELi32EEvPKT_PS0_S3_Pi")
        .expect("instantiated C++ CUDA kernel");
    assert_eq!(kernel.launch_bounds, Some((32, Some(2))));
    assert!(pipeline.mir.has_cuda_launches);
    assert_eq!(pipeline.mir.const_vars.len(), 1);
    assert_eq!(pipeline.mir.const_vars[0].name, "c_scale_bias");
    assert_eq!(pipeline.split.device.const_vars.len(), 1);
    assert!(pipeline.split.host.has_cuda_launches);
    assert_eq!(pipeline.split.device.const_vars[0].name, "c_scale_bias");

    // 2. Verify emitted PTX 8.8 (`sm_121`) contains mangled templated kernel, `.maxntid`/`.minnctapersm`,
    //    `.const`, static & dynamic `.shared`, warp shuffles, `atom.add.f32`, and inline PTX `add.f32`!
    let ptx_sm121 = emit_ptx_module_with_arch(&pipeline.split.device, "sm_121")
        .expect("emit PTX 8.8 for sm_121");
    assert!(
        ptx_sm121.contains(".visible .entry _Z23cute_tile_reduce_kernelIfLi4ELi8ELi32EEvPKT_PS0_S3_Pi("),
        "expected Itanium-mangled templated kernel in PTX:\n{ptx_sm121}"
    );
    assert!(
        ptx_sm121.contains(".maxntid 32, 1, 1") && ptx_sm121.contains(".minnctapersm 2"),
        "expected `__launch_bounds__(32, 2)` directives in PTX:\n{ptx_sm121}"
    );
    assert!(ptx_sm121.contains(".const .align 4 .b8 c_scale_bias[8];"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains(".extern .shared .align 16 .b8 s_dyn[];"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains(".shared .align 4 .b8 __shared_0_s_tile[128];"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("bar.sync 0;"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("shfl.sync.down.b32"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("atom.add.f32"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("add.f32"), "PTX:\n{ptx_sm121}");

    let dir = scratch_dir("cxx17_cute_cuda_gb10");
    let (_, ptx_maj, ptx_min) = ptx_version_for_arch("sm_121");
    let mut fatbin_images = Vec::new();
    if let Some(ptxas) = common::try_ptxas() {
        let cubin = assemble_ptx_with(&ptxas, &dir, "cute_sm121", &ptx_sm121, "sm_121", false);
        fatbin_images.push(FatbinImage::cubin(121, cubin));
    } else {
        skip_note(test, "ptxas unavailable (pure sandbox) - skipping SASS cubin assembly");
    }
    fatbin_images.push(FatbinImage::ptx(121, ptx_maj, ptx_min, ptx_sm121.as_bytes()));
    let fatbin_bytes = build_fatbin_container(&fatbin_images, true).expect("build fatbin");

    let cuda_cfg = CudaAbiConfig {
        fatbin_wrapper_symbol: DEFAULT_FATBIN_WRAPPER_SYMBOL.to_string(),
        module_id: deterministic_cuda_module_id("cute_launch.cu"),
        rdc: false,
        embedded_fatbin_bytes: Some(fatbin_bytes),
        global_embedded_wrapper: false,
        export_constant_shadows: false,
    };

    // Verify unified CUDA host ELF generation on BOTH AArch64 and x86-64 (`.init_array` + host launch stub)!
    let aarch64_obj = emit_cuda_host_elf(&pipeline, TargetArch::AArch64, &cuda_cfg, false, &backend)
        .expect("emit AArch64 CUDA ELF");
    let x86_64_obj = emit_cuda_host_elf(&pipeline, TargetArch::X86_64, &cuda_cfg, false, &backend)
        .expect("emit x86-64 CUDA ELF");
    for elf_bytes in [&aarch64_obj, &x86_64_obj] {
        let elf = parse_elf64(elf_bytes);
        assert!(
            elf.sections.iter().any(|s| s.sh_type == SHT_INIT_ARRAY),
            "expected `.init_array` fatbin registration section"
        );
        assert!(
            elf.defined_symbol("_Z23cute_tile_reduce_kernelIfLi4ELi8ELi32EEvPKT_PS0_S3_Pi")
                .is_some(),
            "expected synthesized host launch stub for templated C++17 kernel"
        );
    }

    // 3. Live execution on NVIDIA GB10 against `libcudart.so` when present!
    let Some(live) = common::live_gb10() else {
        skip_note(test, "live NVIDIA GB10 / libcudart unavailable - skipping GPU hardware run");
        let _ = fs::remove_dir_all(&dir);
        return;
    };
    let obj_path = dir.join("cute_launch.o");
    let exe_path = dir.join("cute_launch_bin");
    fs::write(&obj_path, &aarch64_obj).unwrap();
    let run = link_cudart_and_run(&live, &[&obj_path], &exe_path);
    assert_eq!(
        run.code,
        Some(0),
        "live GB10 execution failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
        run.code,
        run.stdout,
        run.stderr
    );
    assert!(
        run.stdout
            .contains("CXX17_CUTE_CUDA_GB10_OK sum=4192 gcheck=4 out0_x2=7"),
        "unexpected stdout:\n{}",
        run.stdout
    );
    let _ = fs::remove_dir_all(&dir);
}
