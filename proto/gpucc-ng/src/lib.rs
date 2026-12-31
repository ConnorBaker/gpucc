//! `gpucc-ng` — Unified Next-Gen Multi-Target C/C++/CUDA Zero-`.o` Compiler, Fatbin Packager & Linker.
//!
//! Unifies all four foundational crates into one end-to-end pipeline:
//! - `gpucc-driver`: `@response` expansion, multi-target Clang/GCC/NVCC CLI, 128-bit content-hashed
//!   VFS (`mtime = 1`-immune), 3 ms Unix micro-batch coalescer, `.d` depfile emission, and
//!   byte-exact `.nv_fatbin` / `.nvFatBinSegment` ELF64 packaging.
//! - `gpucc-vk`: Portable Vulkan 1.4 `PhysicalStorageBuffer64` + `PushConstant` SPIR-V 1.6 engine
//!   with zero-copy `UnifiedBuffer<T>` execution on Grace-Blackwell unified memory & Mesa `lavapipe`.
//! - `gpucc-ir`: 5-pass algebraic Flat-MLIR frontend/middle-end, cross-TU template monomorphization,
//!   Host + `gpu.module` Device split, and multi-target `EM_AARCH64`, `EM_X86_64`, and `PTX 8.0` emission.
//! - `gpucc-ld`: Data-parallel algebraic ELF64 linker with zero-copy `mmap` & kernel-verified
//!   `SealedMemfd` ingestion, `--gc-sections`, `--icf=safe`, and `SHF_STRINGS` deduplication.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use gpucc_driver::{
    ContentDigest128, ContentHashedVfs, FatbinImage, FatbinImageKind, FatbinPackOptions,
    GencodeSpec, HostElfArch, ParsedCommand, TargetArch as CliTargetArch, build_fatbin_container,
    derive_depfile_output_path, device_link_rdc_elf_objects, format_depfile,
    link_rdc_cubins_with_nvlink, pack_fatbin_elf_object,
};
use gpucc_ir::algebra::ParallelCpuBackend;
use gpucc_ir::codegen_ptx::{emit_ptx_module_with_arch, ptx_version_for_arch};
use gpucc_ir::cuda_abi::{
    CudaAbiConfig, DEFAULT_FATBIN_WRAPPER_SYMBOL, deterministic_cuda_module_id, emit_cuda_host_elf,
};
use gpucc_ir::{EmitOptions, TargetArch as IrTargetArch, compile_pipeline, emit_target_artifact_with_backend};
use gpucc_ld::{IcfMode, LinkStats, LinkerConfig, MappedInput, SealedMemfd, link_mapped_inputs};
use gpucc_vk::device::VulkanInstance;
use gpucc_vk::monoid::LexEndo16;
use gpucc_vk::VulkanComputeEngine;

#[derive(Debug, Clone)]
pub struct NgBuildOptions {
    pub parsed: ParsedCommand,
    pub gc_sections: bool,
    pub icf: IcfMode,
    pub merge_strings: bool,
    pub entry_symbol: String,
    pub ptxas_bin: Option<PathBuf>,
    pub use_vulkan_lex_prescan: bool,
    pub print_stats: bool,
}

#[derive(Debug, Clone)]
pub struct NgBuildReport {
    pub output_path: PathBuf,
    pub compiled_source_tus: usize,
    pub external_link_inputs: usize,
    pub sealed_memfd_objects: usize,
    pub fatbin_images_packed: usize,
    pub vulkan_prescan_bytes: usize,
    pub vulkan_device_name: Option<String>,
    pub vfs_content_digests: Vec<ContentDigest128>,
    pub link_stats: Option<LinkStats>,
    pub total_wall_us: u64,
}

fn is_source_input(p: &Path) -> bool {
    matches!(
        p.extension().and_then(|e| e.to_str()),
        Some("c" | "cu" | "cc" | "cpp" | "cxx" | "i" | "ii")
    )
}

fn map_host_targets(cli_target: CliTargetArch) -> Result<(IrTargetArch, HostElfArch), String> {
    match cli_target {
        CliTargetArch::AArch64 => Ok((IrTargetArch::AArch64, HostElfArch::AArch64)),
        CliTargetArch::X86_64 => Ok((IrTargetArch::X86_64, HostElfArch::X86_64)),
        CliTargetArch::Nvptx64 => Ok((IrTargetArch::Ptx, HostElfArch::host_native())),
        CliTargetArch::Spirv64 => Err(
            "direct `--target=spirv64` standalone codegen should use `gpucc-vk`; host/CUDA compilation expects `aarch64`, `x86_64`, or `nvptx64`".to_string(),
        ),
    }
}

fn effective_gencode_specs(parsed: &ParsedCommand) -> Vec<GencodeSpec> {
    if !parsed.gencode_specs.is_empty() {
        return parsed.gencode_specs.clone();
    }
    vec![GencodeSpec {
        virtual_arch: "compute_90".to_string(),
        real_code: "sm_90".to_string(),
        sm_number: 90,
        arch_accelerated: false,
        emit_cubin: true,
        emit_ptx: true,
    }]
}

const NIX_NVLINK_FALLBACK: &str =
    "/nix/store/2gg9bplwmbxjpd7fzy1bsrw9p29di8g1-cuda13.5-cuda_nvcc-13.5.37/bin/nvlink";

/// Resolve NVIDIA `nvlink` adjacent to `ptxas_bin`, on `PATH`, or at the cached Nix store fallback.
pub fn resolve_nvlink_bin(ptxas_bin: Option<&Path>) -> Option<PathBuf> {
    if let Some(ptxas) = ptxas_bin
        && let Some(dir) = ptxas.parent()
    {
        let sibling = dir.join("nvlink");
        if sibling.is_file() {
            return Some(sibling);
        }
    }
    // Pure-Nix `doCheck` sandboxes never shell out to NVIDIA tools that are not explicit inputs.
    if std::env::var_os("GPUCC_PURE_SANDBOX").is_some() {
        return None;
    }
    if Command::new("nvlink")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        return Some(PathBuf::from("nvlink"));
    }
    let fb = PathBuf::from(NIX_NVLINK_FALLBACK);
    fb.is_file().then_some(fb)
}

/// Device-link multiple `-c -fgpu-rdc` `.o` files via `nvlink` into a `dlink.o` ELF64 object
/// ready to be linked with `gcc` / `ld` against `libcudart.so`.
pub fn device_link_rdc_object_files(
    nvlink_bin: &Path,
    sm_arch: &str,
    sm_number: u32,
    host_arch: HostElfArch,
    obj_paths: &[PathBuf],
    dlink_out: &Path,
) -> Result<(), String> {
    let mut owned = Vec::with_capacity(obj_paths.len());
    for p in obj_paths {
        owned.push(
            fs::read(p).map_err(|e| format!("failed reading RDC object `{}`: {e}", p.display()))?,
        );
    }
    let refs: Vec<&[u8]> = owned.iter().map(|v| v.as_slice()).collect();
    let dlink_bytes =
        device_link_rdc_elf_objects(nvlink_bin, sm_arch, sm_number, host_arch, &refs, true)?;
    fs::write(dlink_out, dlink_bytes)
        .map_err(|e| format!("failed writing RDC device-link object `{}`: {e}", dlink_out.display()))
}

fn try_assemble_ptx_with_ptxas(
    ptxas_bin: &Path,
    ptx_bytes: &[u8],
    sm_arch: &str,
    rdc: bool,
) -> Result<Vec<u8>, String> {
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let base = std::env::temp_dir().join(format!("gpucc_ng_ptx_{pid}_{nanos}_{sm_arch}"));
    let ptx_path = base.with_extension("ptx");
    let cubin_path = base.with_extension("cubin");

    fs::write(&ptx_path, ptx_bytes)
        .map_err(|e| format!("failed to write temporary PTX `{}`: {e}", ptx_path.display()))?;

    let mut cmd = Command::new(ptxas_bin);
    cmd.arg("-arch").arg(sm_arch);
    if rdc {
        cmd.arg("-c");
    }
    cmd.arg(&ptx_path).arg("-o").arg(&cubin_path);
    let output = cmd.output();
    let _ = fs::remove_file(&ptx_path);

    let output = match output {
        Ok(o) => o,
        Err(e) => {
            let _ = fs::remove_file(&cubin_path);
            return Err(format!(
                "failed to execute ptxas `{}`: {e}",
                ptxas_bin.display()
            ));
        }
    };
    if !output.status.success() {
        let _ = fs::remove_file(&cubin_path);
        return Err(format!(
            "ptxas `{}` failed for `-arch {sm_arch}`:\n{}",
            ptxas_bin.display(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let cubin = fs::read(&cubin_path)
        .map_err(|e| format!("failed reading cubin `{}`: {e}", cubin_path.display()))?;
    let _ = fs::remove_file(&cubin_path);
    Ok(cubin)
}

/// Optional zero-copy Vulkan 1.4 `UnifiedBuffer<LexEndo16>` lexical pre-scan over all TU bytes.
fn run_optional_vulkan_zero_copy_prescan(sources: &[(String, String)]) -> Result<(usize, String), String> {
    let inst = VulkanInstance::new()?;
    let probes = inst.probe_devices()?;
    let chosen = probes
        .iter()
        .find(|p| p.supports_gpucc_bda_compute() && p.has_coherent_cached_unified_memory())
        .or_else(|| probes.iter().find(|p| p.supports_gpucc_bda_compute()))
        .ok_or_else(|| "no Vulkan 1.4+ BDA compute device found".to_string())?;

    let engine = VulkanComputeEngine::new(&inst, chosen)?;
    let total_bytes: usize = sources.iter().map(|(_, s)| s.len()).sum();
    if total_bytes == 0 {
        return Ok((0, chosen.device_name.clone()));
    }

    // Populate directly inside Grace-Blackwell / unified zero-copy buffer with 0 staging memcpy!
    let mut ubuf = engine.alloc_unified_buffer::<LexEndo16>(total_bytes)?;
    let mut cursor = 0usize;
    for (_, src) in sources {
        for &b in src.as_bytes() {
            ubuf[cursor] = LexEndo16::from_source_byte(b);
            cursor += 1;
        }
    }
    engine.scan_inclusive_in_place_zero_copy(&mut ubuf, total_bytes)?;
    // Touch final state from coherent unified memory to ensure end-to-end completion.
    let _final_state = ubuf[total_bytes - 1].eval(0);
    Ok((total_bytes, chosen.device_name.clone()))
}

/// Execute an end-to-end `gpucc-ng` compile or zero-`.o` compile-and-link invocation.
pub fn execute_build(opts: &NgBuildOptions) -> Result<NgBuildReport, String> {
    let t0 = Instant::now();
    let parsed = &opts.parsed;
    if parsed.inputs.is_empty() {
        return Err("no input files provided".to_string());
    }

    let (ir_arch, host_elf_arch) = map_host_targets(parsed.target)?;
    let vfs = ContentHashedVfs::new();
    let backend = ParallelCpuBackend::default();

    let mut source_paths: Vec<PathBuf> = Vec::new();
    let mut external_obj_paths: Vec<PathBuf> = Vec::new();
    for inp in &parsed.inputs {
        if is_source_input(inp) {
            source_paths.push(inp.clone());
        } else {
            external_obj_paths.push(inp.clone());
        }
    }

    // Load & content-hash all source TUs (`mtime = 1`-immune!).
    let mut loaded_sources: Vec<(String, String)> = Vec::with_capacity(source_paths.len());
    let mut vfs_digests: Vec<ContentDigest128> = Vec::with_capacity(source_paths.len());
    for sp in &source_paths {
        let blob = vfs
            .ingest_file(sp)
            .map_err(|e| format!("cannot read input `{}`: {e}", sp.display()))?;
        let text = std::str::from_utf8(&blob.bytes)
            .map_err(|e| format!("input `{}` is not valid UTF-8: {e}", sp.display()))?
            .to_string();
        vfs_digests.push(blob.digest);
        loaded_sources.push((sp.to_string_lossy().into_owned(), text));
    }

    // Emit `-MD` / `-MMD` / `-M` / `-MM` `.d` depfile(s) if requested.
    if parsed.depfile.enabled {
        for sp in &source_paths {
            let dep_text = format_depfile(&parsed.depfile, sp, parsed.output.as_deref(), &[]);
            if parsed.depfile.preprocess_only && parsed.depfile.output_file.is_none() && parsed.output.is_none() {
                print!("{dep_text}");
            } else if let Some(dep_out) = derive_depfile_output_path(&parsed.depfile, sp, parsed.output.as_deref()) {
                if let Some(parent) = dep_out.parent() && !parent.as_os_str().is_empty() {
                    let _ = fs::create_dir_all(parent);
                }
                fs::write(&dep_out, dep_text)
                    .map_err(|e| format!("failed writing depfile `{}`: {e}", dep_out.display()))?;
            }
        }
        if parsed.depfile.preprocess_only {
            return Ok(NgBuildReport {
                output_path: parsed.output.clone().unwrap_or_default(),
                compiled_source_tus: source_paths.len(),
                external_link_inputs: external_obj_paths.len(),
                sealed_memfd_objects: 0,
                fatbin_images_packed: 0,
                vulkan_prescan_bytes: 0,
                vulkan_device_name: None,
                vfs_content_digests: vfs_digests,
                link_stats: None,
                total_wall_us: t0.elapsed().as_micros() as u64,
            });
        }
    }

    let (vulkan_prescan_bytes, vulkan_device_name) = if opts.use_vulkan_lex_prescan && !loaded_sources.is_empty() {
        let (n, dev) = run_optional_vulkan_zero_copy_prescan(&loaded_sources)?;
        (n, Some(dev))
    } else {
        (0, None)
    };

    // Pure PTX emission mode (`--target=nvptx64`).
    if ir_arch == IrTargetArch::Ptx {
        let refs: Vec<(&str, &str)> = loaded_sources
            .iter()
            .map(|(n, s)| (n.as_str(), s.as_str()))
            .collect();
        let pipe = compile_pipeline(&refs, &backend)?;
        let specs = effective_gencode_specs(parsed);
        let ptx = emit_ptx_module_with_arch(&pipe.split.device, &specs[0].real_code)?;
        let out_path = parsed
            .output
            .clone()
            .unwrap_or_else(|| PathBuf::from("a.ptx"));
        fs::write(&out_path, ptx)
            .map_err(|e| format!("failed writing `{}`: {e}", out_path.display()))?;
        return Ok(NgBuildReport {
            output_path: out_path,
            compiled_source_tus: source_paths.len(),
            external_link_inputs: 0,
            sealed_memfd_objects: 0,
            fatbin_images_packed: 0,
            vulkan_prescan_bytes,
            vulkan_device_name,
            vfs_content_digests: vfs_digests,
            link_stats: None,
            total_wall_us: t0.elapsed().as_micros() as u64,
        });
    }

    // Compile each TU in parallel (preserving per-TU `static` `STB_LOCAL` symbol isolation!)
    // while collecting any single-source CUDA `gpu.module` device kernels for `.nv_fatbin` packaging.
    let gencodes = effective_gencode_specs(parsed);
    let mut fatbin_images: Vec<FatbinImage> = Vec::new();

    if parsed.compile_only {
        if source_paths.len() > 1 && parsed.output.is_some() {
            return Err("cannot specify `-o` with `-c` when compiling multiple source files".to_string());
        }
        // Single-TU `-c`: if `.cu` contains device kernels alongside host code, link/merge or emit host `.o`
        // (for single `.cu -c`, if device kernels exist and ptxas/fatbin is requested without host funcs, or
        // merge via relocatable / emit host `.o`). Here we emit the TU's host `.o` (and if host is empty
        // while device kernels exist, emit the packaged fatbin `.o`!).
        for (idx, (name, src)) in loaded_sources.iter().enumerate() {
            let pipe = compile_pipeline(&[(name.as_str(), src.as_str())], &backend)?;
            let emit_opts = EmitOptions {
                freestanding: parsed.freestanding,
                gpu_arch: gencodes[0].real_code.clone(),
                ..EmitOptions::default()
            };
            // CUDA host glue + fatbin only for TUs carrying device functions or `__constant__` vars.
            let has_cuda =
                !pipe.split.device.funcs.is_empty() || !pipe.hir.constant_vars.is_empty();
            let out_bytes = if has_cuda {
                let imgs = build_fatbin_images_for_device_mir(
                    &pipe.split.device,
                    &gencodes,
                    opts.ptxas_bin.as_deref(),
                    parsed.gpu_rdc,
                )?;
                fatbin_images.extend(imgs.clone());
                let has_global_kernel = pipe
                    .split
                    .device
                    .funcs
                    .iter()
                    .any(|f| f.exec_space == gpucc_ir::hir::ExecSpace::GlobalKernel);
                if pipe.split.host.funcs.is_empty()
                    && pipe.hir.constant_vars.is_empty()
                    && (parsed.freestanding || !has_global_kernel)
                {
                    pack_fatbin_elf_object(
                        &imgs,
                        &FatbinPackOptions {
                            host_arch: host_elf_arch,
                            rdc: parsed.gpu_rdc,
                            ..FatbinPackOptions::default()
                        },
                    )
                    .map_err(|e| format!("fatbin packaging error: {e}"))?
                } else {
                    // Single-source `.cu -c`: emit unified `.o` embedding host functions, CUDA host launch stubs,
                    // `.init_array` (or `-fgpu-rdc` registration callback), and `.nv_fatbin` / `__nv_relfatbin`!
                    let fb_bytes = build_fatbin_container(&imgs, true)
                        .map_err(|e| format!("fatbin container error: {e}"))?;
                    let cuda_cfg = CudaAbiConfig {
                        fatbin_wrapper_symbol: DEFAULT_FATBIN_WRAPPER_SYMBOL.to_string(),
                        module_id: deterministic_cuda_module_id(name),
                        rdc: parsed.gpu_rdc,
                        embedded_fatbin_bytes: Some(fb_bytes),
                        global_embedded_wrapper: false,
                        export_constant_shadows: false,
                    };
                    emit_cuda_host_elf(&pipe, ir_arch, &cuda_cfg, parsed.freestanding, &backend)?
                }
            } else {
                emit_target_artifact_with_backend(&pipe, ir_arch, &emit_opts, &backend)?
            };

            let out_path = if let Some(explicit) = &parsed.output {
                explicit.clone()
            } else {
                let stem = source_paths[idx]
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| format!("out_{idx}"));
                PathBuf::from(format!("{stem}.o"))
            };
            fs::write(&out_path, &out_bytes)
                .map_err(|e| format!("failed writing `{}`: {e}", out_path.display()))?;
        }
        return Ok(NgBuildReport {
            output_path: parsed.output.clone().unwrap_or_else(|| PathBuf::from(".")),
            compiled_source_tus: source_paths.len(),
            external_link_inputs: 0,
            sealed_memfd_objects: 0,
            fatbin_images_packed: fatbin_images.len(),
            vulkan_prescan_bytes,
            vulkan_device_name,
            vfs_content_digests: vfs_digests,
            link_stats: None,
            total_wall_us: t0.elapsed().as_micros() as u64,
        });
    }

    // Zero-`.o` Compile-and-Link Mode:
    // 1. Compile all source TUs in parallel across worker threads, emitting ELF64 `.o` bytes in RAM
    //    (only TU providing `main` generates freestanding `_start` when `--freestanding` is active).
    let NgLinkObjects {
        objects: per_tu_obj_bytes,
        fatbin_images_packed,
    } = compile_sources_to_link_objects(&loaded_sources, parsed, opts.ptxas_bin.as_deref())?;

    // 2. Stage every in-memory `.o` into a kernel-enforced immutable `SealedMemfd`
    //    (`F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE` — zero disk `.o` writes!).
    let mut sealed_fds: Vec<(String, SealedMemfd)> = Vec::with_capacity(per_tu_obj_bytes.len());
    for (idx, (obj_label, bytes)) in per_tu_obj_bytes.iter().enumerate() {
        let memfd = SealedMemfd::create_from_bytes(&format!("gpucc_tu_{idx}"), bytes)
            .map_err(|e| format!("failed creating SealedMemfd for `{obj_label}`: {e}"))?;
        sealed_fds.push((obj_label.clone(), memfd));
    }

    let mut link_inputs: Vec<MappedInput> =
        Vec::with_capacity(sealed_fds.len() + external_obj_paths.len());
    for (label, memfd) in &sealed_fds {
        link_inputs.push(MappedInput::from_sealed_memfd(label.as_str(), memfd));
    }
    if !external_obj_paths.is_empty() {
        let disk_mapped = gpucc_ld::ingest::map_inputs_parallel(&external_obj_paths)
            .map_err(|e| format!("failed mapping external linker input: {e}"))?;
        link_inputs.extend(disk_mapped);
    }

    let link_cfg = LinkerConfig {
        entry_symbol: opts.entry_symbol.clone(),
        base_addr: gpucc_ld::DEFAULT_BASE_ADDR,
        gc_sections: opts.gc_sections,
        icf: opts.icf,
        merge_strings: opts.merge_strings,
        ..LinkerConfig::default()
    };
    let linked = link_mapped_inputs(&link_inputs, &link_cfg)
        .map_err(|e| format!("gpucc-ld link error: {e}"))?;

    let out_path = parsed
        .output
        .clone()
        .unwrap_or_else(|| PathBuf::from("a.out"));
    if let Some(parent) = out_path.parent() && !parent.as_os_str().is_empty() {
        let _ = fs::create_dir_all(parent);
    }
    fs::write(&out_path, &linked.bytes)
        .map_err(|e| format!("failed writing executable `{}`: {e}", out_path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::metadata(&out_path) {
            let mut perms = meta.permissions();
            perms.set_mode(0o755);
            let _ = fs::set_permissions(&out_path, perms);
        }
    }

    let total_wall_us = t0.elapsed().as_micros() as u64;
    if opts.print_stats {
        let st = &linked.stats;
        eprintln!(
            "[gpucc-ng] target={} tus={} sealed_memfds={} fatbin_imgs={} vk_bytes={} | secs={} (gc_removed={}, icf_folded={}, str_dedup={}) out={}B | total={}us",
            st.arch_name,
            source_paths.len(),
            sealed_fds.len(),
            fatbin_images_packed,
            vulkan_prescan_bytes,
            st.total_input_sections,
            st.gc_dead_sections_removed,
            st.icf_folded_sections,
            st.strings_deduplicated,
            st.output_bytes,
            total_wall_us
        );
    }

    Ok(NgBuildReport {
        output_path: out_path,
        compiled_source_tus: source_paths.len(),
        external_link_inputs: external_obj_paths.len(),
        sealed_memfd_objects: sealed_fds.len(),
        fatbin_images_packed,
        vulkan_prescan_bytes,
        vulkan_device_name,
        vfs_content_digests: vfs_digests,
        link_stats: Some(linked.stats),
        total_wall_us,
    })
}

/// In-memory relocatable link inputs produced by [`compile_sources_to_link_objects`].
#[derive(Debug, Clone)]
pub struct NgLinkObjects {
    /// `(label, ELF64 ET_REL bytes)` for every per-TU host object, followed by the optional merged
    /// `__gpucc_device_fatbin.o` (only for `--freestanding` and whole-program `-fgpu-rdc` builds).
    pub objects: Vec<(String, Vec<u8>)>,
    /// Total number of device images packed (embedded per TU + merged).
    pub fatbin_images_packed: usize,
}

/// Compile every source TU to in-memory ELF64 link objects (the zero-`.o` front half of
/// [`execute_build`]).
///
/// CUDA packaging:
/// - Non-RDC hosted TUs each embed their OWN fatbin (`.nv_fatbin` + `STB_LOCAL` wrapper + per-TU
///   `.init_array` constructor), exactly like `-c` mode. NVIDIA's runtime only loads the FIRST
///   matching-SM cubin of a fatbin, so merging several TUs' cubins under one wrapper would make
///   every kernel but the first TU's fail with `cudaErrorNotFound` (500).
/// - `-fgpu-rdc` TUs are device-linked (`nvlink`) into one cubin behind the global
///   `__gpucc_fatbin_wrapper` (`__gpucc_device_fatbin.o`), as are `--freestanding` builds.
/// - TUs without device functions and without `__constant__` variables get no CUDA runtime glue.
pub fn compile_sources_to_link_objects(
    loaded_sources: &[(String, String)],
    parsed: &ParsedCommand,
    ptxas_bin: Option<&Path>,
) -> Result<NgLinkObjects, String> {
    let (ir_arch, host_elf_arch) = map_host_targets(parsed.target)?;
    if ir_arch == IrTargetArch::Ptx {
        return Err("`--target=nvptx64` emits PTX text, not host link objects".to_string());
    }
    let gencodes = effective_gencode_specs(parsed);
    let mut per_tu_obj_bytes: Vec<(String, Vec<u8>)> = Vec::with_capacity(loaded_sources.len() + 1);
    let mut fatbin_images: Vec<FatbinImage> = Vec::new();
    let mut embedded_images = 0usize;

    // (name, host `.o`, device images for the merged fatbin, device images embedded in host `.o`)
    type TuOut = (String, Vec<u8>, Vec<FatbinImage>, usize);
    let compiled_tus: Vec<Result<TuOut, String>> = std::thread::scope(|s| {
        let handles: Vec<_> = loaded_sources
            .iter()
            .map(|(name, src)| {
                let gencodes_cl = gencodes.clone();
                let rdc = parsed.gpu_rdc;
                let want_freestanding = parsed.freestanding;
                s.spawn(move || -> Result<TuOut, String> {
                    let local_be = ParallelCpuBackend::default();
                    let pipe = compile_pipeline(&[(name.as_str(), src.as_str())], &local_be)?;
                    let has_main = pipe.split.host.funcs.iter().any(|f| f.name == "main");
                    let emit_opts = EmitOptions {
                        freestanding: want_freestanding && has_main,
                        gpu_arch: gencodes_cl[0].real_code.clone(),
                        ..EmitOptions::default()
                    };
                    // CUDA host glue + device images only for TUs that actually carry device
                    // functions or `__constant__` variables.
                    let has_cuda = !pipe.split.device.funcs.is_empty()
                        || !pipe.hir.constant_vars.is_empty();
                    let dev_imgs = if has_cuda {
                        build_fatbin_images_for_device_mir(
                            &pipe.split.device,
                            &gencodes_cl,
                            ptxas_bin,
                            rdc,
                        )?
                    } else {
                        Vec::new()
                    };
                    if has_cuda && !want_freestanding {
                        if rdc {
                            // Whole-program `-fgpu-rdc`: the per-TU constructor registers against
                            // the merged, device-linked global `__gpucc_fatbin_wrapper`.
                            let cuda_cfg = CudaAbiConfig {
                                fatbin_wrapper_symbol: DEFAULT_FATBIN_WRAPPER_SYMBOL.to_string(),
                                module_id: deterministic_cuda_module_id(name),
                                rdc: false,
                                embedded_fatbin_bytes: None,
                                global_embedded_wrapper: false,
                                export_constant_shadows: true,
                            };
                            let host_obj =
                                emit_cuda_host_elf(&pipe, ir_arch, &cuda_cfg, false, &local_be)?;
                            return Ok((name.clone(), host_obj, dev_imgs, 0));
                        }
                        // Non-RDC: this TU's fatbin lives in its own host object behind an
                        // `STB_LOCAL` wrapper registered by its own `.init_array` constructor.
                        let embedded = dev_imgs.len();
                        let fb_bytes = build_fatbin_container(&dev_imgs, true)
                            .map_err(|e| format!("fatbin container error: {e}"))?;
                        let cuda_cfg = CudaAbiConfig {
                            fatbin_wrapper_symbol: DEFAULT_FATBIN_WRAPPER_SYMBOL.to_string(),
                            module_id: deterministic_cuda_module_id(name),
                            rdc: false,
                            embedded_fatbin_bytes: Some(fb_bytes),
                            global_embedded_wrapper: false,
                            export_constant_shadows: false,
                        };
                        let host_obj =
                            emit_cuda_host_elf(&pipe, ir_arch, &cuda_cfg, false, &local_be)?;
                        return Ok((name.clone(), host_obj, Vec::new(), embedded));
                    }
                    let host_obj = if !pipe.split.host.funcs.is_empty()
                        || !pipe.hir.constant_vars.is_empty()
                    {
                        emit_target_artifact_with_backend(&pipe, ir_arch, &emit_opts, &local_be)?
                    } else {
                        Vec::new()
                    };
                    Ok((name.clone(), host_obj, dev_imgs, 0))
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for res in compiled_tus {
        let (name, host_obj, dev_imgs, embedded) = res?;
        if !host_obj.is_empty() {
            per_tu_obj_bytes.push((format!("{name}.o"), host_obj));
        }
        fatbin_images.extend(dev_imgs);
        embedded_images += embedded;
    }

    // When `-fgpu-rdc` is active across TUs and `nvlink` is available, link per-TU `ptxas -c`
    // relocatable cubins into unified executable device cubins via `nvlink -arch=<sm_XX>`!
    let mut final_fatbin_rdc = parsed.gpu_rdc;
    if parsed.gpu_rdc
        && !fatbin_images.is_empty()
        && let Some(nvlink) = resolve_nvlink_bin(ptxas_bin)
    {
        let mut linked_images: Vec<FatbinImage> = Vec::new();
        for spec in &gencodes {
            let rdc_cubins: Vec<Vec<u8>> = fatbin_images
                .iter()
                .filter(|img| img.kind == FatbinImageKind::ElfCubin && img.sm_arch == spec.sm_number)
                .map(|img| img.payload.clone())
                .collect();
            if !rdc_cubins.is_empty() {
                let linked_cubin =
                    link_rdc_cubins_with_nvlink(&nvlink, &spec.real_code, &rdc_cubins, true)?;
                linked_images.push(FatbinImage::cubin(spec.sm_number, linked_cubin));
            }
            for ptx_img in fatbin_images
                .iter()
                .filter(|img| img.kind == FatbinImageKind::Ptx && img.sm_arch == spec.sm_number)
            {
                linked_images.push(ptx_img.clone());
            }
        }
        if !linked_images.is_empty() {
            fatbin_images = linked_images;
            final_fatbin_rdc = false;
        }
    }

    let fatbin_images_packed = fatbin_images.len() + embedded_images;
    if !fatbin_images.is_empty() {
        let fatbin_obj = pack_fatbin_elf_object(
            &fatbin_images,
            &FatbinPackOptions {
                host_arch: host_elf_arch,
                rdc: final_fatbin_rdc,
                global_wrapper_symbol: Some("__gpucc_fatbin_wrapper".to_string()),
                scrub_nix_store_paths: true,
                ..FatbinPackOptions::default()
            },
        )
        .map_err(|e| format!("failed to pack CUDA fatbin ELF64 object: {e}"))?;
        per_tu_obj_bytes.push(("__gpucc_device_fatbin.o".to_string(), fatbin_obj));
    }

    Ok(NgLinkObjects {
        objects: per_tu_obj_bytes,
        fatbin_images_packed,
    })
}

fn build_fatbin_images_for_device_mir(
    device_mir: &gpucc_ir::mir::MirModule,
    gencodes: &[GencodeSpec],
    ptxas_bin: Option<&Path>,
    rdc: bool,
) -> Result<Vec<FatbinImage>, String> {
    let mut imgs = Vec::new();
    for spec in gencodes {
        let ptx_text = emit_ptx_module_with_arch(device_mir, &spec.real_code)?;
        let ptx_bytes = ptx_text.into_bytes();
        if spec.emit_cubin
            && let Some(ptxas) = ptxas_bin
        {
            let cubin = try_assemble_ptx_with_ptxas(ptxas, &ptx_bytes, &spec.real_code, rdc)?;
            imgs.push(FatbinImage::cubin(spec.sm_number, cubin));
        }
        if spec.emit_ptx || ptxas_bin.is_none() {
            let (_, ptx_major, ptx_minor) = ptx_version_for_arch(&spec.real_code);
            imgs.push(FatbinImage::ptx(spec.sm_number, ptx_major, ptx_minor, ptx_bytes));
        }
    }
    Ok(imgs)
}
