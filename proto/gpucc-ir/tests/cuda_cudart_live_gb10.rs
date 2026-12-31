//! Live NVIDIA GB10 (`sm_121` Blackwell) Hardware `libcudart.so` Execution & `-fgpu-rdc` `nvlink`
//! Verification Suite for `gpucc-ir` + `gpucc-driver`.
//!
//! Verifies end-to-end:
//! 1. Single-source `.cu` triple-chevron `kernel<<<grid, block[, smem[, stream]]>>>(args...)`
//!    (both 12-byte `dim3` struct values packed into two 64-bit GPRs `(x | (y << 32), z)` and
//!    scalar integer launch configs), Host Launch Stubs (`__cudaPopCallConfiguration` +
//!    `cudaLaunchKernel`), and `.init_array` (`__cudaRegisterFatBinary` / `__cudaRegisterFunction` /
//!    `__cudaRegisterVar` / `__cudaRegisterFatBinaryEnd` / `atexit(__cuda_module_dtor)`).
//! 2. CUDA device memory spaces & PTX 8.8 intrinsics on `sm_121`:
//!    - Static `__shared__` memory & dynamic `extern __shared__` memory (`cvta.shared.u64`),
//!    - `__constant__` memory (`cvta.const.u64`) + host `cudaMemcpyToSymbol`,
//!    - `gridDim.{x,y,z}`, `warpSize`, `__syncthreads()`, `__threadfence()`, `__threadfence_block()`,
//!      `__syncwarp(mask)`,
//!    - Warp shuffles (`__shfl_sync`, `__shfl_down_sync`, `__shfl_xor_sync`),
//!    - Generic-pointer atomics (`atomicAdd` for `int`/`unsigned int`/`float`, `atomicMax`,
//!      `atomicMin`, `atomicExch`, `atomicCAS`),
//!    - Fast math (`fmaf`, `sqrtf`, `rsqrtf`, `fabsf`), and inline PTX `asm` / `asm volatile`.
//! 3. Multi-TU `-fgpu-rdc` separate compilation (`ptxas -c -arch=sm_121`) + `nvlink -arch=sm_121`
//!    cross-TU `extern __device__` linking and live GB10 hardware execution via `libcudart.so`.

use std::fs;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::process::Command;

use gpucc_driver::{
    FatbinImage, HostElfArch, build_fatbin_container, device_link_rdc_elf_objects,
    extract_rdc_info_from_elf_object,
};
use gpucc_ir::algebra::ParallelCpuBackend;
use gpucc_ir::codegen_ptx::{emit_ptx_module_with_arch, ptx_version_for_arch};
use gpucc_ir::cuda_abi::{
    CudaAbiConfig, DEFAULT_FATBIN_WRAPPER_SYMBOL, deterministic_cuda_module_id, emit_cuda_host_elf,
};
use gpucc_ir::mir::MirInst;
use gpucc_ir::{TargetArch, compile_pipeline};

const NIX_PTXAS: &str =
    "/nix/store/2gg9bplwmbxjpd7fzy1bsrw9p29di8g1-cuda13.5-cuda_nvcc-13.5.37/bin/ptxas";
const NIX_NVLINK: &str =
    "/nix/store/2gg9bplwmbxjpd7fzy1bsrw9p29di8g1-cuda13.5-cuda_nvcc-13.5.37/bin/nvlink";
const NIX_CUDART_LIBDIR: &str =
    "/nix/store/apv40pd7j1dzs1m7yzfs2zhhkm35sd6l-cuda13.5-cuda_cudart-13.5.76/lib";
const HOST_DRIVER_LIBDIR: &str = "/usr/lib/aarch64-linux-gnu";

fn scratch_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "gpucc-cuda-live-gb10-{}-{tag}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn resolve_tool(name: &str, fallback: &str) -> PathBuf {
    if Command::new(name)
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        return PathBuf::from(name);
    }
    let fb = PathBuf::from(fallback);
    assert!(
        fb.is_file(),
        "required CUDA tool `{name}` not found on PATH or at `{fallback}`"
    );
    fb
}

fn assemble_ptx(dir: &Path, stem: &str, ptx: &str, sm_arch: &str, rdc: bool) -> Vec<u8> {
    let ptxas = resolve_tool("ptxas", NIX_PTXAS);
    let ptx_path = dir.join(format!("{stem}.ptx"));
    let cubin_path = dir.join(format!("{stem}.cubin"));
    fs::write(&ptx_path, ptx).expect("write ptx");

    let mut cmd = Command::new(&ptxas);
    cmd.arg(format!("-arch={sm_arch}"));
    if rdc {
        cmd.arg("-c");
    }
    cmd.arg(&ptx_path).arg("-o").arg(&cubin_path);
    let out = cmd.output().expect("invoke ptxas");
    assert!(
        out.status.success(),
        "ptxas failed on `{stem}` (-arch={sm_arch}, rdc={rdc}):\nPTX:\n{ptx}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    fs::read(&cubin_path).expect("read cubin")
}

#[test]
fn mir_inst_16_byte_abi_invariant_strictly_preserved() {
    assert_eq!(
        size_of::<MirInst>(),
        16,
        "MirInst must remain strictly 16 bytes"
    );
}

#[test]
fn live_gb10_single_source_triple_chevron_shared_shfl_atomics_constant_and_inline_ptx() {
    assert_eq!(size_of::<MirInst>(), 16);
    let dir = scratch_dir("single_source_gb10");

    // Single-source `.cu` program exercising:
    // - `__constant__ float c_weights[4];` + `cudaMemcpyToSymbol`
    // - Static `__shared__ float tile[64];` & `__shared__ float warp_partials[2];`
    // - Dynamic `extern __shared__ int dyn_buf[];`
    // - `__syncthreads()`, `__threadfence_block()`, `__threadfence()`, `__syncwarp(0xffffffffu)`
    // - `__shfl_down_sync`, `__shfl_xor_sync`, `__shfl_sync`
    // - `atomicAdd` (`float*`, `int*`, `unsigned int*`), `atomicMax`, `atomicMin`, `atomicExch`, `atomicCAS`
    // - `fmaf`, `sqrtf`, `rsqrtf`, `fabsf`, `gridDim.{x,y,z}`, `warpSize`
    // - Inline PTX `asm volatile(...)` with register operands (`=f`, `f`, `+r`, `%%laneid`)
    // - Both `dim3` struct `kernel<<<grid, block>>>(...)` AND 4-arg integer `kernel<<<2, 32, 128, 0>>>(...)`
    // - Full host `main()` calling `cudaMalloc`, `cudaMemcpy`, `cudaDeviceSynchronize`, `cudaFree`, `printf`!
    let cu_source = r#"
extern "C" int printf(const char* fmt, int a, int b, int c);

__constant__ float c_weights[4];

__device__ float apply_weighted_op(float x, int lane_mod) {
    float w = c_weights[lane_mod];
    /* fmaf(x, w, 3.0f) -> sqrtf(fabsf(...)) + inline PTX bias 1.5f */
    float t = fmaf(x, w, 3.0f);
    float s = sqrtf(fabsf(t));
    float out_v = 0.0f;
    asm volatile("add.f32 %0, %1, 0f3FC00000;" : "=f"(out_v) : "f"(s));
    return out_v;
}

__global__ void reduce_stencil_kernel(
    const float* d_in,
    float* d_elem_out,
    float* d_total_sum,
    int* d_max_idx,
    int n
) {
    __shared__ float tile[64];
    __shared__ float warp_partials[2];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int grid_span = gridDim.x * gridDim.y * gridDim.z;

    float v = 0.0f;
    if (gid < n && grid_span == 4) {
        v = apply_weighted_op(d_in[gid], tid & 3);
    }
    tile[tid] = v;
    __syncthreads();

    /* Neighbor stencil inside static __shared__ memory (wrap within 64-element block tile) */
    int right = (tid + 1) & 63;
    float st = 0.5f * tile[tid] + 0.5f * tile[right];
    if (gid < n) {
        d_elem_out[gid] = st;
    }
    __syncthreads();

    /* Warp-level tree reduction using __shfl_down_sync across 32-lane warps (`warpSize == 32`) */
    float wsum = st;
    if (warpSize == 32) {
        wsum = wsum + __shfl_down_sync(0xffffffffu, wsum, 16);
        wsum = wsum + __shfl_down_sync(0xffffffffu, wsum, 8);
        wsum = wsum + __shfl_down_sync(0xffffffffu, wsum, 4);
        wsum = wsum + __shfl_down_sync(0xffffffffu, wsum, 2);
        wsum = wsum + __shfl_down_sync(0xffffffffu, wsum, 1);
    }

    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) {
        warp_partials[wid] = wsum;
    }
    __syncthreads();

    if (tid == 0) {
        float block_total = warp_partials[0] + warp_partials[1];
        atomicAdd(d_total_sum, block_total);
    }
    if (gid < n) {
        atomicMax(d_max_idx, gid);
    }
}

__global__ void dyn_smem_shuffle_atomics_kernel(
    int* d_xor_out,
    unsigned int* d_uadd,
    int* d_min_slot,
    int* d_exch_slot,
    int* d_cas_slot,
    float* d_rsqrt_out
) {
    extern __shared__ int dyn_buf[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    /* Inline PTX reading hardware %laneid + read-write `+r` constraint! */
    int hw_lane = 0;
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(hw_lane));
    int val = gid * 10;
    asm volatile("add.s32 %0, %0, %1;" : "+r"(val) : "r"(hw_lane));

    dyn_buf[tid] = val;
    __threadfence_block();
    __syncthreads();

    int loaded = dyn_buf[tid];
    __syncwarp(0xffffffffu);

    /* Butterfly XOR swap with adjacent lane (`tid ^ 1`) + lane-0 broadcast */
    int partner_val = __shfl_xor_sync(0xffffffffu, loaded, 1);
    int base_val = __shfl_sync(0xffffffffu, loaded, 0);
    d_xor_out[gid] = partner_val - base_val;

    atomicAdd(d_uadd, 3u);
    atomicMin(d_min_slot, gid + 100);

    if (gid == 0) {
        d_rsqrt_out[0] = rsqrtf(4.0f);
        atomicExch(d_exch_slot, 777);
        atomicCAS(d_cas_slot, 42, 9001);
        __threadfence();
    }
}

int main(void) {
    float h_weights[4];
    h_weights[0] = 2.0f;
    h_weights[1] = 2.0f;
    h_weights[2] = 2.0f;
    h_weights[3] = 2.0f;

    /* Choose inputs x_i = 3.0f so fmaf(3.0, 2.0, 3.0) = 9.0 -> sqrtf(9.0) = 3.0 -> + 1.5 = 4.5 EXACTLY! */
    float h_in[256];
    float h_out[256];
    int i = 0;
    while (i < 256) {
        if ((i & 1) == 0) {
            h_in[i] = 3.0f;   /* 3*2 + 3 = 9 -> sqrt(9) + 1.5 = 4.5 */
        } else {
            h_in[i] = 11.0f;  /* 11*2 + 3 = 25 -> sqrt(25) + 1.5 = 6.5 */
        }
        h_out[i] = 0.0f;
        i = i + 1;
    }

    float* d_in = 0;
    float* d_out = 0;
    float* d_sum = 0;
    int* d_max = 0;

    if (cudaMalloc((void**)&d_in, 256 * 4) != cudaSuccess) { return 10; }
    if (cudaMalloc((void**)&d_out, 256 * 4) != cudaSuccess) { return 11; }
    if (cudaMalloc((void**)&d_sum, 4) != cudaSuccess) { return 12; }
    if (cudaMalloc((void**)&d_max, 4) != cudaSuccess) { return 13; }

    if (cudaMemcpyToSymbol(c_weights, h_weights, 16, 0, cudaMemcpyHostToDevice) != 0) { return 14; }
    if (cudaMemcpy(d_in, h_in, 256 * 4, cudaMemcpyHostToDevice) != 0) { return 15; }
    if (cudaMemset(d_sum, 0, 4) != 0) { return 16; }
    if (cudaMemset(d_max, 0, 4) != 0) { return 17; }

    /* Launch Kernel 1 with 12-byte `dim3` struct values! (4 blocks x 64 threads = 256 threads) */
    dim3 grid(4, 1, 1);
    dim3 block(64, 1, 1);
    reduce_stencil_kernel<<<grid, block>>>(d_in, d_out, d_sum, d_max, 256);

    if (cudaDeviceSynchronize() != 0) { return 18; }

    float total_sum = 0.0f;
    int max_idx = 0;
    if (cudaMemcpy(h_out, d_out, 256 * 4, cudaMemcpyDeviceToHost) != 0) { return 19; }
    if (cudaMemcpy(&total_sum, d_sum, 4, cudaMemcpyDeviceToHost) != 0) { return 20; }
    if (cudaMemcpy(&max_idx, d_max, 4, cudaMemcpyDeviceToHost) != 0) { return 21; }

    /* Even/odd pairs alternate 4.5 and 6.5 -> every 0.5*(4.5 + 6.5) stencil element == 5.5 EXACTLY!
       Across 256 elements, total_sum == 256 * 5.5 == 1408.0 EXACTLY, and max_idx == 255! */
    int sum_int = (int)total_sum;
    if (sum_int != 1408) { return 22; }
    if (max_idx != 255) { return 23; }
    int k = 0;
    while (k < 256) {
        int elem10 = (int)(h_out[k] * 10.0f);
        if (elem10 != 55) { return 24; }
        k = k + 1;
    }

    /* Launch Kernel 2 with 4-argument integer triple-chevron `<<<2, 32, 128, 0>>>` (128B dynamic smem)! */
    int* d_xor = 0;
    unsigned int* d_uadd = 0;
    int* d_min = 0;
    int* d_exch = 0;
    int* d_cas = 0;
    float* d_rsqrt = 0;
    cudaMalloc((void**)&d_xor, 64 * 4);
    cudaMalloc((void**)&d_uadd, 4);
    cudaMalloc((void**)&d_min, 4);
    cudaMalloc((void**)&d_exch, 4);
    cudaMalloc((void**)&d_cas, 4);
    cudaMalloc((void**)&d_rsqrt, 4);

    unsigned int zero_u = 0u;
    int init_min = 9999;
    int init_exch = 1;
    int init_cas = 42;
    cudaMemcpy(d_uadd, &zero_u, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_min, &init_min, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_exch, &init_exch, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cas, &init_cas, 4, cudaMemcpyHostToDevice);

    dyn_smem_shuffle_atomics_kernel<<<2, 32, 128, 0>>>(d_xor, d_uadd, d_min, d_exch, d_cas, d_rsqrt);
    if (cudaDeviceSynchronize() != 0) { return 30; }

    int h_xor[64];
    unsigned int h_uadd = 0u;
    int h_min = 0;
    int h_exch = 0;
    int h_cas = 0;
    float h_rsqrt = 0.0f;
    cudaMemcpy(h_xor, d_xor, 64 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_uadd, d_uadd, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_min, d_min, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_exch, d_exch, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_cas, d_cas, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_rsqrt, d_rsqrt, 4, cudaMemcpyDeviceToHost);

    /* For block 0, lane 0 had val = 0*10 + 0 = 0, lane 1 had val = 1*10 + 1 = 11 -> h_xor[0] == 11, h_xor[1] == 0!
       64 threads * 3u = 192u; min(gid + 100) = 100; exch = 777; CAS(42 -> 9001) = 9001; rsqrt(4.0) ~= 0.5! */
    if (h_xor[0] != 11 || h_xor[1] != 0) { return 31; }
    if (h_uadd != 192u) { return 32; }
    if (h_min != 100) { return 33; }
    if (h_exch != 777) { return 34; }
    if (h_cas != 9001) { return 35; }
    int rsqrt100 = (int)(h_rsqrt * 100.0f + 0.5f);
    if (rsqrt100 != 50) { return 36; }

    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_sum);
    cudaFree(d_max);
    cudaFree(d_xor);
    cudaFree(d_uadd);
    cudaFree(d_min);
    cudaFree(d_exch);
    cudaFree(d_cas);
    cudaFree(d_rsqrt);

    printf("GB10_LIVE_CUDA_OK sum=%d max_idx=%d cas=%d\n", sum_int, max_idx, h_cas);
    return 0;
}
"#;

    let backend = ParallelCpuBackend::with_threads(4);
    let pipeline =
        compile_pipeline(&[("live_gb10.cu", cu_source)], &backend).expect("compile single-source .cu");

    // 1. Emit PTX 8.8 targeting native NVIDIA GB10 (`sm_121`) and verify emitted PTX instructions!
    let ptx_sm121 =
        emit_ptx_module_with_arch(&pipeline.split.device, "sm_121").expect("emit PTX 8.8 for sm_121");
    assert!(ptx_sm121.contains(".version 8.8"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains(".target sm_121"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains(".const .align 4 .b8 c_weights[16];"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains(".extern .shared .align 16 .b8 dyn_buf[];"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains(".shared .align 4 .b8 __shared_0_tile[256];"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("cvta.shared.u64"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("cvta.const.u64"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("bar.sync 0;"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("membar.cta;"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("membar.gl;"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("bar.warp.sync"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("shfl.sync.down.b32"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("shfl.sync.bfly.b32"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("shfl.sync.idx.b32"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("atom.add.f32"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("atom.add.u32"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("atom.max.s32"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("atom.min.s32"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("atom.exch.b32"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("atom.cas.b32"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("fma.rn.f32"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("sqrt.rn.f32"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("rsqrt.approx.f32"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("abs.f32"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("%nctaid.y"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("%nctaid.z"), "PTX:\n{ptx_sm121}");
    assert!(ptx_sm121.contains("%laneid"), "inline PTX %%laneid missing:\n{ptx_sm121}");

    // 2. Assemble `sm_121` SASS cubin via NVIDIA `ptxas`, package fatbin, and emit unified `EM_AARCH64` `.o`!
    let cubin_sm121 = assemble_ptx(&dir, "live_gb10_sm121", &ptx_sm121, "sm_121", false);
    let (_, ptx_maj, ptx_min) = ptx_version_for_arch("sm_121");
    let fatbin_bytes = build_fatbin_container(
        &[
            FatbinImage::cubin(121, cubin_sm121),
            FatbinImage::ptx(121, ptx_maj, ptx_min, ptx_sm121.as_bytes()),
        ],
        true,
    )
    .expect("build sm_121 fatbin");

    let cuda_cfg = CudaAbiConfig {
        fatbin_wrapper_symbol: DEFAULT_FATBIN_WRAPPER_SYMBOL.to_string(),
        module_id: deterministic_cuda_module_id("live_gb10.cu"),
        rdc: false,
        embedded_fatbin_bytes: Some(fatbin_bytes.clone()),
        global_embedded_wrapper: false,
    };
    let aarch64_obj =
        emit_cuda_host_elf(&pipeline, TargetArch::AArch64, &cuda_cfg, false, &backend)
            .expect("emit AArch64 single-source CUDA .o");
    // Also verify cross-emission of the exact same single-source `.cu` to `EM_X86_64`!
    let x86_64_obj =
        emit_cuda_host_elf(&pipeline, TargetArch::X86_64, &cuda_cfg, false, &backend)
            .expect("emit x86_64 single-source CUDA .o");

    let arm_obj_path = dir.join("live_gb10_aarch64.o");
    let x86_obj_path = dir.join("live_gb10_x86_64.o");
    fs::write(&arm_obj_path, &aarch64_obj).unwrap();
    fs::write(&x86_obj_path, &x86_64_obj).unwrap();

    // Verify ELF `.init_array` (`SHT_INIT_ARRAY`), `.nv_fatbin`, `.nvFatBinSegment`, & relocations on BOTH targets!
    for (p, expected_init_reloc) in [
        (&arm_obj_path, "R_AARCH64_ABS64"),
        (&x86_obj_path, "R_X86_64_64"),
    ] {
        let re = Command::new("readelf")
            .args(["-S", "-r", "-s", "-W", p.to_str().unwrap()])
            .output()
            .expect("run readelf");
        assert!(re.status.success());
        let rep = String::from_utf8_lossy(&re.stdout);
        assert!(rep.contains(".init_array") && rep.contains("INIT_ARRAY"), "readelf:\n{rep}");
        assert!(rep.contains(expected_init_reloc), "missing {expected_init_reloc}:\n{rep}");
        assert!(rep.contains(".nv_fatbin"), "missing .nv_fatbin:\n{rep}");
        assert!(rep.contains(".nvFatBinSegment"), "missing .nvFatBinSegment:\n{rep}");
        for sym in [
            "__cudaPushCallConfiguration",
            "__cudaPopCallConfiguration",
            "cudaLaunchKernel",
            "__cudaRegisterFatBinary",
            "__cudaRegisterFunction",
            "__cudaRegisterVar",
            "__cudaRegisterFatBinaryEnd",
            "__cudaUnregisterFatBinary",
            "atexit",
        ] {
            assert!(rep.contains(sym), "missing CUDA ABI symbol `{sym}`:\n{rep}");
        }
    }

    // 3. Link `live_gb10_aarch64.o` with `/usr/bin/gcc` against `libcudart.so` and RUN LIVE ON GB10!
    if cfg!(target_arch = "aarch64") {
        let exe_path = dir.join("live_gb10_app");
        let rpath = format!("-Wl,-rpath,{NIX_CUDART_LIBDIR}:{HOST_DRIVER_LIBDIR}");
        let link = Command::new("gcc")
            .arg(&arm_obj_path)
            .arg(format!("-L{NIX_CUDART_LIBDIR}"))
            .arg("-lcudart")
            .arg(&rpath)
            .arg("-o")
            .arg(&exe_path)
            .output()
            .expect("link with gcc against libcudart.so");
        assert!(
            link.status.success(),
            "gcc linking against libcudart.so failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&link.stdout),
            String::from_utf8_lossy(&link.stderr)
        );

        let run = Command::new(&exe_path)
            .output()
            .expect("execute live GB10 CUDA binary");
        let stdout = String::from_utf8_lossy(&run.stdout);
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert!(
            run.status.success(),
            "LIVE GB10 EXECUTION FAILED (exit {:?}):\nstdout: {stdout}\nstderr: {stderr}",
            run.status.code()
        );
        assert!(
            stdout.contains("GB10_LIVE_CUDA_OK sum=1408 max_idx=255 cas=9001"),
            "unexpected live GB10 stdout: {stdout}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn live_gb10_multi_tu_fgpu_rdc_nvlink_cross_tu_device_execution() {
    let dir = scratch_dir("multi_tu_rdc_gb10");
    let nvlink = resolve_tool("nvlink", NIX_NVLINK);
    let backend = ParallelCpuBackend::with_threads(4);

    // TU 1: Pure `__device__` library compiled separately with `-fgpu-rdc` (`ptxas -c -arch=sm_121`)!
    let tu_math_src = r#"
__device__ float horner_poly2(float x, float a, float b, float c) {
    /* ((a * x) + b) * x + c via fmaf + inline PTX */
    float t = fmaf(a, x, b);
    float res = 0.0f;
    asm volatile("fma.rn.f32 %0, %1, %2, %3;" : "=f"(res) : "f"(t), "f"(x), "f"(c));
    return res;
}

__device__ int cross_tu_tag(int k) {
    return k * 3 + 7;
}
"#;

    // TU 2: Declares `extern __device__` functions from TU 1, defines `__global__` kernel calling them
    // across TU boundaries, and launches via `rdc_poly_kernel<<<grid, block>>>(...)` in `main()`!
    let tu_main_src = r#"
extern "C" int printf(const char* fmt, int a, int b);

extern __device__ float horner_poly2(float x, float a, float b, float c);
extern __device__ int cross_tu_tag(int k);

__global__ void rdc_poly_reduce_kernel(
    const float* d_x,
    float* d_y,
    float* d_sum,
    int* d_tag_sum,
    int n
) {
    __shared__ float smem[64];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    float y = 0.0f;
    if (gid < n) {
        /* 2*x^2 + 3*x + 5 evaluated across TU boundary via nvlink! */
        y = horner_poly2(d_x[gid], 2.0f, 3.0f, 5.0f);
        d_y[gid] = y;
        atomicAdd(d_tag_sum, cross_tu_tag(1));
    }
    smem[tid] = y;
    __syncthreads();

    float v = smem[tid];
    v = v + __shfl_down_sync(0xffffffffu, v, 16);
    v = v + __shfl_down_sync(0xffffffffu, v, 8);
    v = v + __shfl_down_sync(0xffffffffu, v, 4);
    v = v + __shfl_down_sync(0xffffffffu, v, 2);
    v = v + __shfl_down_sync(0xffffffffu, v, 1);

    if ((tid & 31) == 0) {
        atomicAdd(d_sum, v);
    }
}

int main(void) {
    /* 128 elements all with x = 2.0f -> 2*(4) + 3*(2) + 5 = 8 + 6 + 5 = 19.0f each!
       Total sum across 128 elements = 128 * 19.0 = 2432.0f!
       cross_tu_tag(1) = 10 -> d_tag_sum = 128 * 10 = 1280! */
    float h_x[128];
    float h_y[128];
    int i = 0;
    while (i < 128) {
        h_x[i] = 2.0f;
        h_y[i] = 0.0f;
        i = i + 1;
    }

    float* d_x = 0;
    float* d_y = 0;
    float* d_sum = 0;
    int* d_tags = 0;
    if (cudaMalloc((void**)&d_x, 128 * 4) != 0) { return 40; }
    if (cudaMalloc((void**)&d_y, 128 * 4) != 0) { return 41; }
    if (cudaMalloc((void**)&d_sum, 4) != 0) { return 42; }
    if (cudaMalloc((void**)&d_tags, 4) != 0) { return 43; }

    cudaMemcpy(d_x, h_x, 128 * 4, cudaMemcpyHostToDevice);
    cudaMemset(d_sum, 0, 4);
    cudaMemset(d_tags, 0, 4);

    rdc_poly_reduce_kernel<<<dim3(2, 1, 1), dim3(64, 1, 1)>>>(d_x, d_y, d_sum, d_tags, 128);
    if (cudaDeviceSynchronize() != 0) { return 44; }

    float total = 0.0f;
    int tag_total = 0;
    cudaMemcpy(h_y, d_y, 128 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&total, d_sum, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&tag_total, d_tags, 4, cudaMemcpyDeviceToHost);

    int total_i = (int)total;
    if (total_i != 2432) { return 45; }
    if (tag_total != 1280) { return 46; }
    if ((int)h_y[0] != 19 || (int)h_y[127] != 19) { return 47; }

    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_sum);
    cudaFree(d_tags);

    printf("GB10_LIVE_RDC_NVLINK_OK total=%d tags=%d\n", total_i, tag_total);
    return 0;
}
"#;

    // 1. Compile TU 1 (`tu_math.cu`) separately with `rdc = true` (`ptxas -c -arch=sm_121`)
    let pipe1 = compile_pipeline(&[("tu_math.cu", tu_math_src)], &backend).expect("compile tu_math.cu");
    let ptx1 = emit_ptx_module_with_arch(&pipe1.split.device, "sm_121").expect("emit ptx1");
    let rdc_cubin1 = assemble_ptx(&dir, "tu_math_rdc", &ptx1, "sm_121", true);
    let relfatbin1 =
        build_fatbin_container(&[FatbinImage::cubin(121, rdc_cubin1)], true).expect("relfatbin1");
    let tu1_obj = emit_cuda_host_elf(
        &pipe1,
        TargetArch::AArch64,
        &CudaAbiConfig {
            fatbin_wrapper_symbol: DEFAULT_FATBIN_WRAPPER_SYMBOL.to_string(),
            module_id: deterministic_cuda_module_id("tu_math.cu"),
            rdc: true,
            embedded_fatbin_bytes: Some(relfatbin1),
            global_embedded_wrapper: false,
        },
        false,
        &backend,
    )
    .expect("emit tu1_obj");

    // 2. Compile TU 2 (`tu_main.cu`) separately with `rdc = true` (`ptxas -c -arch=sm_121`)
    let pipe2 = compile_pipeline(&[("tu_main.cu", tu_main_src)], &backend).expect("compile tu_main.cu");
    let ptx2 = emit_ptx_module_with_arch(&pipe2.split.device, "sm_121").expect("emit ptx2");
    assert!(
        ptx2.contains(".extern .func (.param .f32 horner_poly2_retval) horner_poly2("),
        "expected .extern .func prototype in RDC PTX:\n{ptx2}"
    );
    assert!(
        ptx2.contains(".extern .func (.param .u32 cross_tu_tag_retval) cross_tu_tag("),
        "expected .extern .func prototype in RDC PTX:\n{ptx2}"
    );
    let rdc_cubin2 = assemble_ptx(&dir, "tu_main_rdc", &ptx2, "sm_121", true);
    let relfatbin2 =
        build_fatbin_container(&[FatbinImage::cubin(121, rdc_cubin2)], true).expect("relfatbin2");
    let tu2_obj = emit_cuda_host_elf(
        &pipe2,
        TargetArch::AArch64,
        &CudaAbiConfig {
            fatbin_wrapper_symbol: DEFAULT_FATBIN_WRAPPER_SYMBOL.to_string(),
            module_id: deterministic_cuda_module_id("tu_main.cu"),
            rdc: true,
            embedded_fatbin_bytes: Some(relfatbin2),
            global_embedded_wrapper: false,
        },
        false,
        &backend,
    )
    .expect("emit tu2_obj");

    // Verify `__nv_relfatbin`, `__nv_module_id`, and `__gpucc_register_rdc_*` extraction!
    let info1 = extract_rdc_info_from_elf_object(&tu1_obj)
        .unwrap()
        .expect("tu1 must have __nv_relfatbin");
    let info2 = extract_rdc_info_from_elf_object(&tu2_obj)
        .unwrap()
        .expect("tu2 must have __nv_relfatbin");
    assert!(info1.module_id.is_some());
    assert_eq!(info2.register_callbacks.len(), 1);

    // 3. Device-link `tu1_obj` + `tu2_obj` via NVIDIA `nvlink -arch=sm_121` into `dlink.o`!
    let dlink_obj = device_link_rdc_elf_objects(
        &nvlink,
        "sm_121",
        121,
        HostElfArch::AArch64,
        &[&tu1_obj, &tu2_obj],
        true,
    )
    .expect("nvlink RDC device-link succeeded");

    // Also verify `EM_X86_64` RDC `dlink.o` generation cleanly!
    let dlink_x86 = device_link_rdc_elf_objects(
        &nvlink,
        "sm_121",
        121,
        HostElfArch::X86_64,
        &[&tu1_obj, &tu2_obj],
        true,
    )
    .expect("x86_64 nvlink RDC device-link succeeded");
    assert!(dlink_x86.len() > 512);

    let tu1_path = dir.join("tu_math.o");
    let tu2_path = dir.join("tu_main.o");
    let dlink_path = dir.join("dlink.o");
    fs::write(&tu1_path, &tu1_obj).unwrap();
    fs::write(&tu2_path, &tu2_obj).unwrap();
    fs::write(&dlink_path, &dlink_obj).unwrap();

    // 4. Link `tu_math.o + tu_main.o + dlink.o` with `gcc -lcudart` and RUN LIVE ON GB10!
    if cfg!(target_arch = "aarch64") {
        let exe_path = dir.join("rdc_gb10_app");
        let rpath = format!("-Wl,-rpath,{NIX_CUDART_LIBDIR}:{HOST_DRIVER_LIBDIR}");
        let link = Command::new("gcc")
            .arg(&tu1_path)
            .arg(&tu2_path)
            .arg(&dlink_path)
            .arg(format!("-L{NIX_CUDART_LIBDIR}"))
            .arg("-lcudart")
            .arg(&rpath)
            .arg("-o")
            .arg(&exe_path)
            .output()
            .expect("gcc link RDC app");
        assert!(
            link.status.success(),
            "gcc RDC link failed:\n{}",
            String::from_utf8_lossy(&link.stderr)
        );

        let run = Command::new(&exe_path)
            .output()
            .expect("execute live RDC GB10 binary");
        let stdout = String::from_utf8_lossy(&run.stdout);
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert!(
            run.status.success(),
            "LIVE GB10 RDC EXECUTION FAILED (exit {:?}):\nstdout: {stdout}\nstderr: {stderr}",
            run.status.code()
        );
        assert!(
            stdout.contains("GB10_LIVE_RDC_NVLINK_OK total=2432 tags=1280"),
            "unexpected live GB10 RDC stdout: {stdout}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
