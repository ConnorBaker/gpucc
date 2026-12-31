use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use gpucc_driver::{FatbinImageKind, parse_cli_with_response_files, parse_fatbin_container};
use gpucc_ld::IcfMode;
use gpucc_ng::{NgBuildOptions, execute_build};

fn find_nix_tool(suffix: &str) -> Option<PathBuf> {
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
    let vk_available = gpucc_vk::device::VulkanInstance::new()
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
    let Some(ptxas_bin) = find_nix_tool("bin/ptxas") else {
        return;
    };
    let Some(nvlink_bin) = gpucc_ng::resolve_nvlink_bin(Some(&ptxas_bin)) else {
        return;
    };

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
            ptxas_bin: Some(ptxas_bin.clone()),
            use_vulkan_lex_prescan: false,
            print_stats: false,
        })
        .expect("gpucc-ng -c -fgpu-rdc compile succeeded");
        assert!(obj.is_file());
    }

    gpucc_ng::device_link_rdc_object_files(
        &nvlink_bin,
        "sm_121",
        121,
        gpucc_driver::HostElfArch::AArch64,
        &[obj_dev.clone(), obj_kern.clone(), obj_host.clone()],
        &obj_dlink,
    )
    .expect("gpucc-ng nvlink device-link succeeded");
    assert!(obj_dlink.is_file());

    let cudart_libdir =
        Path::new("/nix/store/apv40pd7j1dzs1m7yzfs2zhhkm35sd6l-cuda13.5-cuda_cudart-13.5.76/lib");
    let libcuda_so = Path::new("/usr/lib/aarch64-linux-gnu/libcuda.so.1");
    if cfg!(target_arch = "aarch64") && cudart_libdir.is_dir() && libcuda_so.is_file() {
        let exe = dir.join("ng_rdc_app");
        let rpath = format!(
            "-Wl,-rpath,{}:/usr/lib/aarch64-linux-gnu",
            cudart_libdir.display()
        );
        let link = Command::new("gcc")
            .arg(&obj_dev)
            .arg(&obj_kern)
            .arg(&obj_host)
            .arg(&obj_dlink)
            .arg(format!("-L{}", cudart_libdir.display()))
            .arg("-lcudart")
            .arg(&rpath)
            .arg("-o")
            .arg(&exe)
            .output()
            .expect("gcc link 3-TU gpucc-ng RDC app");
        assert!(
            link.status.success(),
            "gcc link failed:\n{}",
            String::from_utf8_lossy(&link.stderr)
        );

        let run = Command::new(&exe).output().expect("run 3-TU gpucc-ng RDC app on GB10");
        assert!(
            run.status.success(),
            "live GB10 3-TU gpucc-ng RDC execution failed (exit {:?}):\nstderr: {}",
            run.status.code(),
            String::from_utf8_lossy(&run.stderr)
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
