#[path = "../../gpucc-codegen/tests/common/mod.rs"]
mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use gpucc_driver::{FatbinImageKind, parse_cli_with_response_files, parse_fatbin_container};
use gpucc_ld::IcfMode;
use gpucc_ng::{NgBuildOptions, compile_sources_to_link_objects, execute_build};

/// Locate an NVIDIA tool on `PATH` or in the Nix store. Always `None` inside a pure Nix `doCheck`
/// sandbox (`GPUCC_PURE_SANDBOX`): there only the pure-Rust PTX / ELF / fatbin paths are tested.
fn find_nix_tool(suffix: &str) -> Option<PathBuf> {
    if common::pure_sandbox() {
        return None;
    }
    let host_em: u16 = if cfg!(target_arch = "aarch64") { 183 } else { 62 };
    // Check PATH first!
    if let Some(path_var) = std::env::var_os("PATH") {
        let bin_name = Path::new(suffix).file_name().unwrap_or_default();
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join(bin_name);
            if is_runnable_host_elf(&cand, host_em) {
                return Some(cand);
            }
        }
    }
    if let Ok(entries) = fs::read_dir("/nix/store") {
        for ent in entries.flatten() {
            let name = ent.file_name();
            let s = name.to_string_lossy();
            if !s.ends_with(".drv") && !s.ends_with("-source") {
                let cand = ent.path().join(suffix);
                if is_runnable_host_elf(&cand, host_em) {
                    return Some(cand);
                }
            }
        }
    }
    None
}

fn is_runnable_host_elf(path: &Path, expected_em: u16) -> bool {
    let Ok(bytes) = fs::read(path) else {
        return false;
    };
    if bytes.len() >= 20 && &bytes[0..4] == b"\x7fELF" {
        return u16::from_le_bytes([bytes[18], bytes[19]]) == expected_em;
    }
    false
}

fn extract_elf_section_bytes<'a>(elf: &'a [u8], target_name: &str) -> Option<&'a [u8]> {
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
    let shstr_off = u64::from_le_bytes(elf[shstr_hdr + 24..shstr_hdr + 32].try_into().ok()?) as usize;
    let shstr_sz = u64::from_le_bytes(elf[shstr_hdr + 32..shstr_hdr + 40].try_into().ok()?) as usize;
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
fn end_to_end_zero_obj_cpp_templates_cuda_fatbin_vulkan_and_native_exec() {
    let dir = std::env::temp_dir().join(format!("gpucc_ng_e2e_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir temp");

    let tu1 = dir.join("tu1.cu");
    let tu2 = dir.join("tu2.cu");
    let out_arm64 = dir.join("app_arm64");
    let out_x86 = dir.join("app_x86_64");
    let dep_path = dir.join("app_arm64.d");

    // Multi-TU C++/CUDA program exercising:
    // - Conflicting file-local `static int bias(int)` across TU1 and TU2
    // - Cross-TU duplicate `template<typename T> T affine_step(T, T)` (STB_WEAK deduplicated!)
    // - Dead unused functions (stripped by `gpucc-ld --gc-sections`)
    // - Identical twin functions (folded by `gpucc-ld --icf`)
    // - Single-source `__host__ __device__` template + `__global__` CUDA kernel (`saxpy_fma_kernel`)
    fs::write(
        &tu1,
        r#"
template<typename T>
__host__ __device__ T affine_step(T x, T scale) {
    return x * scale + 5;
}

static int bias(int v) {
    return v + 10;
}

int dead_unused_in_tu1(int x) {
    return x * 999;
}

int icf_twin_one(int x) {
    return (x + 3) * 7;
}

__global__ void saxpy_fma_kernel(float* out, float* x, float a, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n && out != (float*)0) {
        out[tid] = affine_step<float>(x[tid], a);
    }
}

extern int compute_from_tu2(int v);

int main(void) {
    int a = affine_step<int>(3, 4);   // 3*4 + 5 = 17
    int b = bias(2);                  // 2 + 10  = 12
    int c = compute_from_tu2(3);      // (3*2 + 5) + (3 + 20) = 11 + 23 = 34
    int t = icf_twin_one(1);          // (1 + 3)*7 = 28
    return a + b + c + t;             // 17 + 12 + 34 + 28 = 91
}
"#,
    )
    .unwrap();

    fs::write(
        &tu2,
        r#"
template<typename T>
T affine_step(T x, T scale) {
    return x * scale + 5;
}

static int bias(int v) {
    return v + 20;
}

int icf_twin_two(int x) {
    return (x + 3) * 7;
}

int compute_from_tu2(int v) {
    int dummy = icf_twin_two(1) - 28;
    return affine_step<int>(v, 2) + bias(v) + dummy;
}
"#,
    )
    .unwrap();

    let ptxas_bin = find_nix_tool("bin/ptxas");
    let cuobjdump_bin = find_nix_tool("bin/cuobjdump");

    // 1. Build native AArch64 executable + embedded multi-SM CUDA `.nv_fatbin` (`sm_89` + `sm_90`)
    //    with zero intermediate `.o` files on disk (`SealedMemfd`) AND zero-copy Vulkan UnifiedBuffer prescan!
    let vk_available = !common::pure_sandbox()
        && gpucc_vk::device::VulkanInstance::new()
            .and_then(|i| i.probe_devices())
            .map(|devs| devs.iter().any(|d| d.supports_gpucc_bda_compute()))
            .unwrap_or(false);

    let cli_args = vec![
        "--target=aarch64".to_string(),
        "--freestanding".to_string(),
        "-gencode".to_string(),
        "arch=compute_89,code=sm_89".to_string(),
        "-gencode".to_string(),
        "arch=compute_90,code=[sm_90,compute_90]".to_string(),
        "-MMD".to_string(),
        "-MF".to_string(),
        dep_path.to_string_lossy().into_owned(),
        tu1.to_string_lossy().into_owned(),
        tu2.to_string_lossy().into_owned(),
        "-o".to_string(),
        out_arm64.to_string_lossy().into_owned(),
    ];
    let parsed = parse_cli_with_response_files(&cli_args).expect("parse CLI");
    let report = execute_build(&NgBuildOptions {
        parsed,
        gc_sections: true,
        icf: IcfMode::All,
        merge_strings: true,
        entry_symbol: "_start".to_string(),
        ptxas_bin: ptxas_bin.clone(),
        use_vulkan_lex_prescan: vk_available,
        print_stats: true,
    })
    .expect("gpucc-ng zero-.o build failed");

    // Verify ZERO `.o` files were written to the working directory!
    let o_files: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("o"))
        .collect();
    assert!(
        o_files.is_empty(),
        "zero-.o mode must not write intermediate .o files to disk, found {o_files:?}"
    );
    assert_eq!(report.compiled_source_tus, 2);
    assert_eq!(report.sealed_memfd_objects, 3); // tu1.o, tu2.o, __gpucc_device_fatbin.o
    assert!(dep_path.is_file(), "expected -MMD depfile to be written");
    if vk_available {
        assert!(report.vulkan_prescan_bytes > 400);
    } else {
        assert_eq!(report.vulkan_prescan_bytes, 0);
    }

    let st = report.link_stats.as_ref().expect("link stats");
    assert!(
        st.gc_dead_sections_removed >= 1,
        "expected dead_unused_in_tu1 to be GC-pruned"
    );
    assert!(
        st.icf_folded_sections >= 1,
        "expected icf_twin_one & icf_twin_two to fold"
    );

    // Inspect embedded `.nv_fatbin` inside the linked executable!
    let exe_bytes = fs::read(&out_arm64).expect("read linked executable");
    let fatbin_sec = extract_elf_section_bytes(&exe_bytes, ".nv_fatbin")
        .expect("linked executable must contain .nv_fatbin");
    let entries = parse_fatbin_container(fatbin_sec).expect("valid fatbin container");
    assert!(
        entries.iter().any(|e| e.kind == FatbinImageKind::Ptx),
        "fatbin must contain PTX image"
    );
    if ptxas_bin.is_some() {
        assert!(
            entries.iter().any(|e| e.kind == FatbinImageKind::ElfCubin),
            "fatbin must contain ptxas-assembled SASS cubin image"
        );
    }

    // Validate final linked executable with official NVIDIA `cuobjdump -ptx -elf` if present!
    if let Some(cuobjdump) = &cuobjdump_bin {
        let out_ptx = Command::new(cuobjdump)
            .arg("-ptx")
            .arg(&out_arm64)
            .output()
            .expect("run cuobjdump -ptx");
        assert!(
            out_ptx.status.success(),
            "cuobjdump -ptx failed: {}",
            String::from_utf8_lossy(&out_ptx.stderr)
        );
        let ptx_stdout = String::from_utf8_lossy(&out_ptx.stdout);
        assert!(
            ptx_stdout.contains("saxpy_fma_kernel"),
            "cuobjdump -ptx output missing saxpy_fma_kernel"
        );
        if ptxas_bin.is_some() {
            let out_elf = Command::new(cuobjdump)
                .arg("-elf")
                .arg(&out_arm64)
                .output()
                .expect("run cuobjdump -elf");
            assert!(
                out_elf.status.success(),
                "cuobjdump -elf failed: {}",
                String::from_utf8_lossy(&out_elf.stderr)
            );
        }
    }

    // Execute native AArch64 binary directly on ARM64 Linux hosts!
    if cfg!(target_arch = "aarch64") {
        let status = Command::new(&out_arm64)
            .status()
            .expect("execute linked ARM64 binary");
        assert_eq!(status.code(), Some(91), "expected exit code 91 (17+12+34+28)");
    }

    // 2. Also verify cross-compilation & linking of the exact same 2 `.cu` files to `EM_X86_64`!
    let x86_args = vec![
        "--target=x86_64".to_string(),
        "--freestanding".to_string(),
        "-arch".to_string(),
        "sm_90".to_string(),
        tu1.to_string_lossy().into_owned(),
        tu2.to_string_lossy().into_owned(),
        "-o".to_string(),
        out_x86.to_string_lossy().into_owned(),
    ];
    let parsed_x86 = parse_cli_with_response_files(&x86_args).expect("parse x86 CLI");
    execute_build(&NgBuildOptions {
        parsed: parsed_x86,
        gc_sections: true,
        icf: IcfMode::Safe,
        merge_strings: true,
        entry_symbol: "_start".to_string(),
        ptxas_bin,
        use_vulkan_lex_prescan: false,
        print_stats: true,
    })
    .expect("x86_64 cross zero-.o build failed");

    let x86_bytes = fs::read(&out_x86).expect("read x86_64 exe");
    assert_eq!(&x86_bytes[0..4], b"\x7fELF");
    assert_eq!(u16::from_le_bytes([x86_bytes[18], x86_bytes[19]]), 62); // EM_X86_64
    assert!(
        extract_elf_section_bytes(&x86_bytes, ".nv_fatbin").is_some(),
        "x86_64 executable must also embed .nv_fatbin"
    );

    let _ = Path::new(&dir);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn gpucc_ng_compile_only_and_fgpu_rdc_nvlink_live_gb10_execution() {
    let test = "gpucc_ng_compile_only_and_fgpu_rdc_nvlink_live_gb10_execution";
    // Both `None` inside pure Nix sandboxes: the `-c -fgpu-rdc` compiles below still run (PTX-only
    // relocatable fatbins) and only `nvlink`, `gcc`, and the live GB10 execution are skipped.
    let ptxas_bin = find_nix_tool("bin/ptxas");
    let nvlink_bin = ptxas_bin
        .as_deref()
        .and_then(|p| gpucc_ng::resolve_nvlink_bin(Some(p)));

    let dir = std::env::temp_dir().join(format!("gpucc_ng_rdc_gb10_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir temp");

    // 3 separate `.cu` TUs compiled independently via `gpucc-ng -c -fgpu-rdc -arch=sm_121`:
    // 1. `tu_dev.cu`: pure `__device__` helper library
    // 2. `tu_kern.cu`: pure `__global__` kernel (NO host functions in source!) calling `extern __device__`
    // 3. `tu_host.cu`: `main()` launching `extern __global__` kernel via `<<<grid, block>>>(...)`!
    let tu_dev = dir.join("tu_dev.cu");
    let tu_kern = dir.join("tu_kern.cu");
    let tu_host = dir.join("tu_host.cu");
    let obj_dev = dir.join("tu_dev.o");
    let obj_kern = dir.join("tu_kern.o");
    let obj_host = dir.join("tu_host.o");
    let obj_dlink = dir.join("dlink.o");

    fs::write(
        &tu_dev,
        r#"
__device__ int mix_step(int x, int bias) {
    return x * 5 + bias;
}
"#,
    )
    .unwrap();

    fs::write(
        &tu_kern,
        r#"
extern __device__ int mix_step(int x, int bias);

__global__ void cross_tu_ng_kernel(const int* d_in, int* d_sum, int n) {
    __shared__ int tile[32];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int val = 0;
    if (gid < n) {
        val = mix_step(d_in[gid], 2);
    }
    tile[tid] = val;
    __syncthreads();

    int v = tile[tid];
    v = v + __shfl_down_sync(0xffffffffu, v, 16);
    v = v + __shfl_down_sync(0xffffffffu, v, 8);
    v = v + __shfl_down_sync(0xffffffffu, v, 4);
    v = v + __shfl_down_sync(0xffffffffu, v, 2);
    v = v + __shfl_down_sync(0xffffffffu, v, 1);

    if (tid == 0) {
        atomicAdd(d_sum, v);
    }
}
"#,
    )
    .unwrap();

    fs::write(
        &tu_host,
        r#"
extern __global__ void cross_tu_ng_kernel(const int* d_in, int* d_sum, int n);

int main(void) {
    /* 64 elements with d_in[i] = 4 -> mix_step(4, 2) = 22 -> total sum = 64 * 22 = 1408! */
    int h_in[64];
    int i = 0;
    while (i < 64) {
        h_in[i] = 4;
        i = i + 1;
    }
    int* d_in = 0;
    int* d_sum = 0;
    if (cudaMalloc((void**)&d_in, 64 * 4) != 0) { return 10; }
    if (cudaMalloc((void**)&d_sum, 4) != 0) { return 11; }
    cudaMemcpy(d_in, h_in, 64 * 4, cudaMemcpyHostToDevice);
    cudaMemset(d_sum, 0, 4);

    cross_tu_ng_kernel<<<2, 32>>>(d_in, d_sum, 64);
    if (cudaDeviceSynchronize() != 0) { return 12; }

    int total = 0;
    cudaMemcpy(&total, d_sum, 4, cudaMemcpyDeviceToHost);
    cudaFree(d_in);
    cudaFree(d_sum);

    if (total != 1408) { return 13; }
    return 0;
}
"#,
    )
    .unwrap();

    for (src, obj) in [(&tu_dev, &obj_dev), (&tu_kern, &obj_kern), (&tu_host, &obj_host)] {
        let args = vec![
            "--target=aarch64".to_string(),
            "-c".to_string(),
            "-fgpu-rdc".to_string(),
            "-arch=sm_121".to_string(),
            src.to_string_lossy().into_owned(),
            "-o".to_string(),
            obj.to_string_lossy().into_owned(),
        ];
        let parsed = parse_cli_with_response_files(&args).expect("parse -c -fgpu-rdc CLI");
        execute_build(&NgBuildOptions {
            parsed,
            gc_sections: false,
            icf: IcfMode::None,
            merge_strings: false,
            entry_symbol: "_start".to_string(),
            ptxas_bin: ptxas_bin.clone(),
            use_vulkan_lex_prescan: false,
            print_stats: false,
        })
        .expect("gpucc-ng -c -fgpu-rdc compile succeeded");
        assert!(obj.is_file());
        let elf = common::parse_elf64(&fs::read(obj).unwrap());
        assert_eq!(elf.e_type, common::ET_REL);
        assert_eq!(elf.e_machine, common::EM_AARCH64);
    }
    // TUs carrying device code embed a relocatable `__nv_relfatbin` + `__gpucc_register_rdc*`.
    for obj in [&obj_dev, &obj_kern] {
        let elf = common::parse_elf64(&fs::read(obj).unwrap());
        assert!(elf.has_section("__nv_relfatbin"), "missing __nv_relfatbin in {}", obj.display());
    }

    let (Some(_), Some(nvlink_bin)) = (&ptxas_bin, &nvlink_bin) else {
        common::skip_note(test, "ptxas / nvlink unavailable (pure sandbox?) - skipped device link");
        let _ = fs::remove_dir_all(&dir);
        return;
    };
    gpucc_ng::device_link_rdc_object_files(
        nvlink_bin,
        "sm_121",
        121,
        gpucc_driver::HostElfArch::AArch64,
        &[obj_dev.clone(), obj_kern.clone(), obj_host.clone()],
        &obj_dlink,
    )
    .expect("gpucc-ng nvlink device-link succeeded");
    assert!(obj_dlink.is_file());

    // `gcc` + `libcudart.so` + `/dev/nvidia0` only (never inside a pure Nix sandbox).
    if let Some(live) = common::live_gb10() {
        let run = common::link_cudart_and_run(
            &live,
            &[&obj_dev, &obj_kern, &obj_host, &obj_dlink],
            &dir.join("ng_rdc_app"),
        );
        assert_eq!(
            run.code,
            Some(0),
            "live GB10 3-TU gpucc-ng RDC execution failed:\nstdout: {}\nstderr: {}",
            run.stdout,
            run.stderr
        );
    } else {
        common::skip_note(test, "live NVIDIA GB10 / gcc / libcudart.so unavailable");
    }

    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------------------------
// Red-Team round 2: `[CRITICAL]-3` per-TU non-RDC fatbins + `[MEDIUM]-1` constant shadows / gating.
// ---------------------------------------------------------------------------------------------

const NON_RDC_TU_A: &str = r#"
__constant__ int c_lut[4];

__global__ void kern_a(int* d_out) {
    int tid = threadIdx.x;
    d_out[tid] = c_lut[tid & 3] + 100;
}

int run_a(int* d_out) {
    int h_lut[4];
    h_lut[0] = 1; h_lut[1] = 2; h_lut[2] = 3; h_lut[3] = 4;
    if (cudaMemcpyToSymbol(c_lut, h_lut, 16, 0, cudaMemcpyHostToDevice) != 0) { return 1; }
    kern_a<<<1, 32>>>(d_out);
    return cudaDeviceSynchronize();
}
"#;

const NON_RDC_TU_B: &str = r#"
extern "C" int printf(const char* fmt, int a, int b, int c);
int run_a(int* d_out);
int load_gain(void);
int host_only_bias(int x);

/* Same name as TU A's `__constant__`: non-RDC host shadows are STB_LOCAL, so no `ld` collision. */
__constant__ int c_lut[4];

__global__ void kern_b(int* d_out) {
    int tid = threadIdx.x;
    d_out[tid] = c_lut[tid & 3] + 2000;
}

int main(void) {
    int h_lut[4];
    h_lut[0] = 10; h_lut[1] = 20; h_lut[2] = 30; h_lut[3] = 40;
    int h_a[32];
    int h_b[32];
    int* d_a = 0;
    int* d_b = 0;
    if (cudaMalloc((void**)&d_a, 32 * 4) != 0) { return 10; }
    if (cudaMalloc((void**)&d_b, 32 * 4) != 0) { return 11; }
    if (cudaMemset(d_a, 0, 32 * 4) != 0) { return 12; }
    if (cudaMemset(d_b, 0, 32 * 4) != 0) { return 13; }
    if (cudaMemcpyToSymbol(c_lut, h_lut, 16, 0, cudaMemcpyHostToDevice) != 0) { return 14; }

    /* Kernel of the FIRST TU, then kernel of the SECOND TU (was cudaErrorNotFound = 500). */
    if (run_a(d_a) != 0) { return 15; }
    kern_b<<<1, 32>>>(d_b);
    if (cudaDeviceSynchronize() != 0) { return 16; }

    if (cudaMemcpy(h_a, d_a, 32 * 4, cudaMemcpyDeviceToHost) != 0) { return 17; }
    if (cudaMemcpy(h_b, d_b, 32 * 4, cudaMemcpyDeviceToHost) != 0) { return 18; }
    int ok_a = 0;
    int ok_b = 0;
    int i = 0;
    while (i < 32) {
        int lane = (i & 3) + 1;
        if (h_a[i] == lane + 100) { ok_a = ok_a + 1; }
        if (h_b[i] == lane * 10 + 2000) { ok_b = ok_b + 1; }
        i = i + 1;
    }
    int gain_rc = load_gain();
    cudaFree(d_a);
    cudaFree(d_b);
    printf("GB10_NON_RDC_MULTI_TU a=%d/32 b=%d/32 gain_rc=%d\n", ok_a, ok_b, gain_rc);
    if (ok_a != 32) { return 20; }
    if (ok_b != 32) { return 21; }
    if (gain_rc != 0) { return 22; }
    return host_only_bias(-1);
}
"#;

/// `__constant__`-only TU: no device functions, but it still needs CUDA glue + its own fatbin.
const NON_RDC_TU_CONSTS_ONLY: &str = r#"
__constant__ float c_gain[2];

int load_gain(void) {
    float h[2];
    h[0] = 1.5f; h[1] = 2.5f;
    return cudaMemcpyToSymbol(c_gain, h, 8, 0, cudaMemcpyHostToDevice);
}
"#;

/// Plain host C TU: must get NO CUDA runtime glue.
const NON_RDC_TU_PLAIN: &str = "int host_only_bias(int x) { return x + 1; }\n";

fn non_rdc_sources() -> Vec<(String, String)> {
    vec![
        ("tu_a.cu".to_string(), NON_RDC_TU_A.to_string()),
        ("tu_b.cu".to_string(), NON_RDC_TU_B.to_string()),
        ("consts_only.cu".to_string(), NON_RDC_TU_CONSTS_ONLY.to_string()),
        ("plain.c".to_string(), NON_RDC_TU_PLAIN.to_string()),
    ]
}

fn payload_contains(payload: &[u8], needle: &[u8]) -> bool {
    payload.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn critical3_non_rdc_multi_tu_per_tu_fatbins_and_live_gb10_launch_from_both_tus() {
    let test = "critical3_non_rdc_multi_tu_per_tu_fatbins_and_live_gb10_launch_from_both_tus";
    let ptxas_bin = find_nix_tool("bin/ptxas");
    let args = vec![
        "--target=aarch64".to_string(),
        "-arch=sm_121".to_string(),
        "tu_a.cu".to_string(),
    ];
    let parsed = parse_cli_with_response_files(&args).expect("parse non-RDC CLI");
    assert!(!parsed.gpu_rdc && !parsed.freestanding);

    let link = compile_sources_to_link_objects(&non_rdc_sources(), &parsed, ptxas_bin.as_deref())
        .expect("gpucc-ng non-RDC multi-TU compile");
    let labels: Vec<&str> = link.objects.iter().map(|(l, _)| l.as_str()).collect();
    // One host object per TU and NO merged global `__gpucc_device_fatbin.o`.
    assert_eq!(labels, ["tu_a.cu.o", "tu_b.cu.o", "consts_only.cu.o", "plain.c.o"]);
    assert!(link.fatbin_images_packed >= 3, "every CUDA TU packs >= 1 device image");

    let obj = |label: &str| -> &Vec<u8> {
        &link.objects.iter().find(|(l, _)| l == label).unwrap().1
    };

    // Every CUDA TU embeds ITS OWN fatbin behind an `STB_LOCAL` wrapper + its own `.init_array`.
    for (label, own, foreign) in [
        ("tu_a.cu.o", "kern_a", "kern_b"),
        ("tu_b.cu.o", "kern_b", "kern_a"),
        ("consts_only.cu.o", "c_gain", "kern_a"),
    ] {
        let elf = common::parse_elf64(obj(label));
        assert!(elf.has_section(".nvFatBinSegment"), "{label}: missing .nvFatBinSegment");
        let init = elf.section(".init_array").unwrap_or_else(|| panic!("{label}: no .init_array"));
        assert_eq!(init.sh_type, common::SHT_INIT_ARRAY);
        assert_eq!(
            elf.defined_symbol("__gpucc_fatbin_wrapper")
                .unwrap_or_else(|| panic!("{label}: wrapper must be defined in the TU object"))
                .bind,
            common::STB_LOCAL,
            "{label}: per-TU fatbin wrapper must be STB_LOCAL"
        );
        assert!(elf.has_symbol("__cudaRegisterFatBinary"), "{label}");
        let fatbin = extract_elf_section_bytes(obj(label), ".nv_fatbin")
            .unwrap_or_else(|| panic!("{label}: missing embedded .nv_fatbin"));
        let entries = parse_fatbin_container(fatbin).expect("valid per-TU fatbin container");
        assert!(!entries.is_empty());
        assert!(
            entries.iter().all(|e| payload_contains(&e.payload, own.as_bytes())),
            "{label}: every device image must carry `{own}`"
        );
        assert!(
            entries.iter().all(|e| !payload_contains(&e.payload, foreign.as_bytes())),
            "{label}: device images must not carry another TU's `{foreign}`"
        );
        if ptxas_bin.is_some() {
            assert!(entries.iter().any(|e| e.kind == FatbinImageKind::ElfCubin), "{label}");
        }
    }
    // Same-named non-RDC `__constant__` host shadows are `STB_LOCAL` in both TUs.
    for label in ["tu_a.cu.o", "tu_b.cu.o"] {
        let elf = common::parse_elf64(obj(label));
        assert_eq!(elf.defined_symbol("c_lut").unwrap().bind, common::STB_LOCAL, "{label}");
        assert!(elf.has_symbol("__cudaRegisterVar"), "{label}");
        assert!(elf.has_symbol("__cudaRegisterFunction"), "{label}");
    }
    // The `__constant__`-only TU registers its variable but no kernels.
    let consts = common::parse_elf64(obj("consts_only.cu.o"));
    assert!(consts.has_symbol("__cudaRegisterVar"));
    assert!(!consts.has_symbol("__cudaRegisterFunction"));
    // The plain host TU carries no CUDA glue at all.
    let plain = common::parse_elf64(obj("plain.c.o"));
    assert!(plain.defined_symbol("host_only_bias").is_some());
    for sec in [".nv_fatbin", ".nvFatBinSegment", ".init_array"] {
        assert!(!plain.has_section(sec), "plain.c.o must not contain {sec}");
    }
    assert!(!plain.symbols.iter().any(|s| s.name.starts_with("__cuda")));

    // `-fgpu-rdc` keeps the single device-linked global wrapper object and global shadows.
    let rdc_args = vec![
        "--target=aarch64".to_string(),
        "-fgpu-rdc".to_string(),
        "-arch=sm_121".to_string(),
        "tu_a.cu".to_string(),
    ];
    let rdc_parsed = parse_cli_with_response_files(&rdc_args).expect("parse RDC CLI");
    assert!(rdc_parsed.gpu_rdc);
    let rdc_link = compile_sources_to_link_objects(
        &[("tu_a.cu".to_string(), NON_RDC_TU_A.to_string())],
        &rdc_parsed,
        ptxas_bin.as_deref(),
    )
    .expect("gpucc-ng -fgpu-rdc compile");
    let rdc_labels: Vec<&str> = rdc_link.objects.iter().map(|(l, _)| l.as_str()).collect();
    assert_eq!(rdc_labels, ["tu_a.cu.o", "__gpucc_device_fatbin.o"]);
    let rdc_host = common::parse_elf64(&rdc_link.objects[0].1);
    assert!(!rdc_host.has_section(".nv_fatbin"));
    assert_eq!(rdc_host.defined_symbol("c_lut").unwrap().bind, common::STB_GLOBAL);
    let rdc_fatbin = common::parse_elf64(&rdc_link.objects[1].1);
    assert_eq!(
        rdc_fatbin.defined_symbol("__gpucc_fatbin_wrapper").unwrap().bind,
        common::STB_GLOBAL
    );

    // Live: link all four per-TU objects with `gcc -lcudart` and launch kernels from BOTH TUs.
    let Some(live) = common::live_gb10() else {
        common::skip_note(test, "live NVIDIA GB10 / ptxas / gcc / libcudart.so unavailable");
        return;
    };
    assert!(ptxas_bin.is_some(), "live GB10 run requires ptxas-assembled sm_121 cubins");
    let dir = common::scratch_dir("ng_non_rdc_multi_tu");
    let mut paths = Vec::new();
    for (label, bytes) in &link.objects {
        let p = dir.join(label);
        fs::write(&p, bytes).unwrap();
        paths.push(p);
    }
    let refs: Vec<&Path> = paths.iter().map(|p| p.as_path()).collect();
    let run = common::link_cudart_and_run(&live, &refs, &dir.join("non_rdc_multi_tu_app"));
    assert_eq!(
        run.code,
        Some(0),
        "LIVE GB10 non-RDC multi-TU run failed:\nstdout: {}\nstderr: {}",
        run.stdout,
        run.stderr
    );
    assert!(
        run.stdout.contains("GB10_NON_RDC_MULTI_TU a=32/32 b=32/32 gain_rc=0"),
        "stdout: {}",
        run.stdout
    );
    let _ = fs::remove_dir_all(&dir);
}
