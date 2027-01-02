//! `gpucc-ng` — Unified Next-Gen Multi-Target C/C++/CUDA/Assembly In-Process Compiler,
//! Preprocessor, Assembler, Fatbin Packager & Parallel ELF64 Linker.
//!
//! Unifies all clean-room workspace crates into a single zero-Clang/LLVM in-process pipeline:
//! - `gpucc-driver`: `@response` expansion, multi-call `gcc`/`g++`/`cc`/`c++`/`clang`/`nvcc`
//!   personas, `-std=` dialect matrix, 128-bit content-hashed VFS (`mtime = 1`-immune), `.d`
//!   Makefile depfile emission, and byte-exact `.nv_fatbin` / `.nvFatBinSegment` ELF64 packaging.
//! - `gpucc-preproc`: Parallel algebraic C11/C++20/GNU/CUDA preprocessor with a cross-TU
//!   `Arc<HeaderCache>`, 5-tier `#include` / `#include_next` resolution, and `$O(1)$` MIOPT.
//! - `gpucc-preproc::norm` → GPU ParseWave → `gpucc-fe::cir_fe` → `lower_cir` for C.
//! - `gpucc-fe`: C++/CUDA parsing, cross-TU template monomorphization and lowering to MIR.
//! - `gpucc-ir`: Columnar MIR, optimization, liveness and host/device splitting.
//! - `gpucc-codegen`: `EM_AARCH64`, `EM_X86_64` (`-fPIC`) and `PTX 8.0` emission.
//! - `gpucc-as`: Clean-room GNU-`as`-compatible `EM_AARCH64` & `EM_X86_64` assembler for `.s`,
//!   preprocessed `.S`, top-level `asm("...")`, and host inline `asm(...)` templates.
//! - `gpucc-ld`: Data-parallel algebraic ELF64 static, dynamic (`PT_INTERP`, PLT/GOT, `.gnu.hash`),
//!   `-pie`, and `-shared` (`.so`, `--version-script`) linker ingesting `SealedMemfd` objects.
//! - `gpucc-vk`: Portable Vulkan 1.4 `PhysicalStorageBuffer64` + `PushConstant` SPIR-V 1.6 engine.

#![forbid(unsafe_code)]

pub mod daemon;
mod parse_wave;
mod sections;
mod timing;
pub mod toolchain;

use parse_wave::{LocalWave, WaveTu};
pub use timing::PhaseTimings;
use timing::{Phase, PhaseClock};

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

use gpucc_algebra::{ComputeBackend, LexEndo16, ParallelCpuBackend};
use gpucc_as::assemble_module;
use gpucc_codegen::codegen_ptx::{emit_ptx_module_with_arch, ptx_version_for_arch};
use gpucc_codegen::host_inline_asm::{
    apply_asm_symbol_renames, lower_tu_host_asm_module, map_as_arch,
    prune_unreferenced_host_externs, synthesize_weak_cudart_registration_stub,
};
use gpucc_codegen::{
    EmitOptions, emit_cuda_host_elf_with_asm, emit_target_artifact_with_asm_and_backend,
};
use gpucc_driver::{
    ContentDigest128, DepInclude, DriverEnv, FatbinImage, FatbinImageKind, FatbinPackOptions,
    GencodeSpec, HostElfArch, LanguageFamily, NvccPhase, OrderedDriverItem, ParsedCommand,
    SourceInputKind, TargetArch as CliTargetArch, build_fatbin_container,
    device_link_rdc_elf_objects, format_depfile, join_cwd_preserving_curdir,
    link_rdc_cubins_with_nvlink, pack_fatbin_elf_object,
};
use gpucc_fe::gnu_norm::{NormalizedIrSource, render_asm_tokens_to_text};
use gpucc_fe::locations::SourceMap;
use gpucc_fe::{
    Language, NormalizeOptions, compile_pipeline_for_target, compile_pipeline_with_options,
};
use gpucc_ir::cuda_abi::{
    CudaAbiConfig, DEFAULT_FATBIN_WRAPPER_SYMBOL, deterministic_cuda_module_id,
};
use gpucc_ir::{FrontendOptions, MirPipeline, TargetArch as IrTargetArch};
use gpucc_ld::{
    IcfMode, InputSpec, LinkStats, MappedInput, SealedMemfd, link_input_specs_named,
    resolve_library_in_dirs,
};
use gpucc_preproc::{HeaderCache, PreprocTokenStream, Preprocessor, tokens_would_fuse};
use gpucc_vk::VulkanComputeEngine;
use gpucc_vk::device::VulkanInstance;

use crate::toolchain::{
    DriverEarlyOutcome, NgDriverInvocation, build_link_plan, build_tu_preproc_config_in_cwd,
    invocation_from_legacy_options, parse_driver_argv, record_nix_store_rpath_for_lib,
    resolve_effective_standard,
};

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

#[derive(Debug, Clone, Default)]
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
    /// Populated even when the textual `-ftime-report` is disabled.
    pub phase_timings: PhaseTimings,
}

pub(crate) fn map_host_targets(cli_target: CliTargetArch) -> Result<(IrTargetArch, HostElfArch), String> {
    match cli_target {
        CliTargetArch::AArch64 => Ok((IrTargetArch::AArch64, HostElfArch::AArch64)),
        CliTargetArch::X86_64 => Ok((IrTargetArch::X86_64, HostElfArch::X86_64)),
        CliTargetArch::Nvptx64 => Ok((IrTargetArch::Ptx, HostElfArch::host_native())),
        CliTargetArch::Spirv64 => Err(
            "direct `--target=spirv64` standalone codegen should use `gpucc-vk`; host/CUDA compilation expects `aarch64`, `x86_64`, or `nvptx64`".to_string(),
        ),
    }
}

fn effective_pic(parsed: &ParsedCommand) -> bool {
    let h = &parsed.hosted;
    let default_pic = !parsed.compile_only
        && !parsed.preprocess_only
        && !h.syntax_only
        && (h.shared || h.pie_override == Some(true));
    h.pic_override.unwrap_or(default_pic)
}

pub(crate) fn effective_gencode_specs(parsed: &ParsedCommand) -> Vec<GencodeSpec> {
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

/// Device-link multiple `-c -fgpu-rdc` `.o` files via `nvlink` into a `dlink.o` ELF64 object.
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

static PTX_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

// Only a daemon job needs to override cwd/PATH and return diagnostics in
// its own response. Local jobs inherit the process context and write stderr.
struct PtxAssembler<'a> {
    bin: &'a Path,
    cwd: Option<&'a Path>,
    path: Option<&'a str>,
    diagnostics: Option<&'a mut String>,
}

impl<'a> PtxAssembler<'a> {
    fn local(bin: &'a Path) -> Self {
        Self {
            bin,
            cwd: None,
            path: None,
            diagnostics: None,
        }
    }

    fn assemble(&mut self, ptx_bytes: &[u8], sm_arch: &str, rdc: bool) -> Result<Vec<u8>, String> {
        let pid = std::process::id();
        let seq = PTX_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let base = std::env::temp_dir().join(format!("gpucc_ng_ptx_{pid}_{seq}_{nanos}_{sm_arch}"));
        let ptx_path = base.with_extension("ptx");
        let cubin_path = base.with_extension("cubin");

        fs::write(&ptx_path, ptx_bytes).map_err(|e| {
            format!(
                "failed to write temporary PTX `{}`: {e}",
                ptx_path.display()
            )
        })?;

        let mut cmd = Command::new(self.bin);
        cmd.env_remove("GPUCC_TIME_REPORT");
        if let Some(cwd) = self.cwd {
            cmd.current_dir(cwd);
        }
        if let Some(path) = self.path {
            cmd.env("PATH", path);
        }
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
                    self.bin.display()
                ));
            }
        };
        if !output.status.success() {
            let _ = fs::remove_file(&cubin_path);
            return Err(format!(
                "ptxas `{}` failed for `-arch {sm_arch}`:\n{}",
                self.bin.display(),
                String::from_utf8_lossy(&output.stderr)
            ));
        }
        if !output.stderr.is_empty() {
            // Don't expose a throwaway path from an earlier request on a hit.
            let mut message = String::from_utf8_lossy(&output.stderr)
                .replace(ptx_path.to_string_lossy().as_ref(), "<input.ptx>")
                .replace(cubin_path.to_string_lossy().as_ref(), "<output.cubin>");
            if !message.ends_with('\n') {
                message.push('\n');
            }
            if let Some(diagnostics) = &mut self.diagnostics {
                diagnostics.push_str(&message);
            } else {
                eprint!("{message}");
            }
        }
        let cubin = fs::read(&cubin_path);
        let _ = fs::remove_file(&cubin_path);
        cubin.map_err(|e| format!("failed reading cubin `{}`: {e}", cubin_path.display()))
    }
}

/// Optional zero-copy Vulkan 1.4 `UnifiedBuffer<LexEndo16>` lexical pre-scan over all TU bytes.
fn run_optional_vulkan_zero_copy_prescan(
    tus: &[PreprocessedTuEntry],
) -> Result<(usize, String), String> {
    let inst = VulkanInstance::new()?;
    let probes = inst.probe_devices()?;
    let chosen = probes
        .iter()
        .find(|p| p.supports_gpucc_bda_compute() && p.has_coherent_cached_unified_memory())
        .or_else(|| probes.iter().find(|p| p.supports_gpucc_bda_compute()))
        .ok_or_else(|| "no Vulkan 1.4+ BDA compute device found".to_string())?;

    let engine = VulkanComputeEngine::new(&inst, chosen)?;
    let chunks = || tus.iter().flat_map(PreprocessedTuEntry::prescan_chunks);
    let total_bytes: usize = chunks().map(str::len).sum();
    if total_bytes == 0 {
        return Ok((0, chosen.device_name.clone()));
    }

    let mut ubuf = engine.alloc_unified_buffer::<LexEndo16>(total_bytes)?;
    let mut cursor = 0usize;
    for src in chunks() {
        for &b in src.as_bytes() {
            ubuf[cursor] = LexEndo16::from_source_byte(b);
            cursor += 1;
        }
    }
    engine.scan_inclusive_in_place_zero_copy(&mut ubuf, total_bytes)?;
    let _final_state = ubuf[total_bytes - 1].eval(0);
    Ok((total_bytes, chosen.device_name.clone()))
}

pub fn print_vk_probe() -> Result<(), String> {
    let inst = VulkanInstance::new()?;
    let probes = inst.probe_devices()?;
    println!(
        "gpucc-ng Vulkan 1.4 HAL Probe ({} physical device(s)):",
        probes.len()
    );
    for (idx, p) in probes.iter().enumerate() {
        println!(
            "  [#{idx}] {} | Vulkan {} | subgroupSize={} | bda={} | unifiedCached={} ({:.2} GiB)",
            p.device_name,
            p.api_version_string(),
            p.subgroup_size,
            p.supports_gpucc_bda_compute(),
            p.has_coherent_cached_unified_memory(),
            (p.max_unified_heap_bytes as f64) / (1024.0 * 1024.0 * 1024.0)
        );
    }
    Ok(())
}

/// Run a full multi-call `argv` (including `argv[0]`), handling personas, query flags,
/// `expand-response-params`, `--daemon` / `--daemon-stop`, transparent `GPUCC_SOCKET` routing,
/// preprocessing (`-E`), `-fsyntax-only`, `-c`, and hosted or freestanding `gpucc-ld` linking.
pub fn run_driver_argv(argv: &[String]) -> Result<Option<NgBuildReport>, String> {
    run_driver_argv_with_code(argv).map_err(|(_, msg)| msg)
}

/// Like [`run_driver_argv`], returning `(exit_code, message)` on failure so `main` preserves
/// remote daemon exit codes verbatim.
pub fn run_driver_argv_with_code(argv: &[String]) -> Result<Option<NgBuildReport>, (i32, String)> {
    match parse_driver_argv(argv).map_err(|e| (1, e))? {
        Err(DriverEarlyOutcome::ExpandResponseParams(expanded)) => {
            let mut out = std::io::stdout().lock();
            for arg in &expanded {
                out.write_all(arg.as_bytes())
                    .and_then(|()| out.write_all(&[0u8]))
                    .map_err(|e| (1, format!("stdout write error: {e}")))?;
            }
            out.flush()
                .map_err(|e| (1, format!("stdout flush error: {e}")))?;
            Ok(None)
        }
        Err(DriverEarlyOutcome::PrintStdout(text)) => {
            print!("{text}");
            let _ = std::io::stdout().flush();
            Ok(None)
        }
        Err(DriverEarlyOutcome::PrintStderr(text)) => {
            eprint!("{text}");
            let _ = std::io::stderr().flush();
            Ok(None)
        }
        Err(DriverEarlyOutcome::VulkanProbe) => {
            print_vk_probe().map_err(|e| (1, e))?;
            Ok(None)
        }
        Err(DriverEarlyOutcome::RunDaemon(opts)) => {
            daemon::run_daemon_blocking(&opts).map_err(|e| (1, e))?;
            Ok(None)
        }
        Err(DriverEarlyOutcome::StopDaemon { socket_path }) => {
            daemon::stop_daemon(socket_path.as_deref()).map_err(|e| (1, e))?;
            Ok(None)
        }
        Ok(inv) => {
            if let Some(routed) = daemon::try_route_compile_via_env_socket(&inv, argv) {
                return routed.map(Some);
            }
            execute_invocation(&inv).map(Some).map_err(|e| (1, e))
        }
    }
}

/// Execute an end-to-end `gpucc-ng` compile or zero-`.o` compile-and-link invocation from
/// [`NgBuildOptions`].
pub fn execute_build(opts: &NgBuildOptions) -> Result<NgBuildReport, String> {
    let inv = invocation_from_legacy_options(opts);
    execute_invocation(&inv)
}

#[derive(Debug)]
pub(crate) struct PreprocessedTuEntry {
    pub(crate) order_idx: usize,
    pub(crate) path: PathBuf,
    pub(crate) kind: SourceInputKind,
    pub(crate) is_cxx: bool,
    standard: gpucc_fe::cir_fe::Standard,
    preproc_target: gpucc_preproc::PreprocTarget,
    pub(crate) digest: ContentDigest128,
    // Text-only inputs, assembly, or `-E`. Empty for ordinary C/C++/CUDA compilations,
    // including the optional Vulkan prescan.
    pub(crate) raw_preproc_text: String,
    pub(crate) preproc_tokens: Option<PreprocTokenStream>,
    pub(crate) dep_includes: Vec<DepInclude>,
    // Live TU diagnostics, not part of a cached artifact or daemon-global stderr.
    diagnostics: String,
    // Count before -E, -M and .S discard the expanded stream.
    expanded_tokens: u64,
}

/// Shared ingestion for local and resident compilation. Only daemon clients supply a
/// working directory: the local driver keeps the original path (including stdin `-`).
struct TuPreprocessor<'a> {
    inv: &'a NgDriverInvocation,
    env: &'a DriverEnv,
    cwd: Option<&'a Path>,
    cache: &'a Arc<HeaderCache>,
    sm_number: u32,
    effective_pic: bool,
}

impl TuPreprocessor<'_> {
    fn ingest(
        &self,
        order_idx: usize,
        path: &Path,
        kind: SourceInputKind,
        explicit_lang: Option<&str>,
    ) -> Result<PreprocessedTuEntry, String> {
        let parsed = &self.inv.parsed;
        let resolved = self.cwd.map(|cwd| join_cwd_preserving_curdir(cwd, path));
        let fs_path = resolved.as_deref().unwrap_or(path);
        let blob = self
            .cache
            .read_blob(fs_path)
            .map_err(|e| format!("cannot read input `{}`: {e}", path.display()))?;
        let eff_std = resolve_effective_standard(parsed, path, kind, explicit_lang);
        let is_cxx = kind.is_cuda()
            || matches!(
                kind,
                SourceInputKind::Cxx | SourceInputKind::PreprocessedCxx
            )
            || eff_std.is_some_and(|st| st.family() == LanguageFamily::Cxx);
        let mut tu = PreprocessedTuEntry {
            order_idx,
            path: path.to_owned(),
            kind,
            is_cxx,
            standard: parse_wave::standard(eff_std),
            preproc_target: parse_wave::preproc_target(
                map_host_targets(parsed.target)?.0,
                self.sm_number,
            ),
            digest: blob.digest,
            raw_preproc_text: String::new(),
            preproc_tokens: None,
            dep_includes: Vec::new(),
            diagnostics: String::new(),
            expanded_tokens: 0,
        };
        if !kind.needs_preproc() {
            tu.raw_preproc_text = std::str::from_utf8(&blob.bytes)
                .map_err(|e| format!("input `{}` is not valid UTF-8: {e}", path.display()))?
                .to_string();
            return Ok(tu);
        }

        let (config, mapper) = build_tu_preproc_config_in_cwd(
            self.inv,
            self.env,
            self.cwd,
            path,
            kind,
            explicit_lang,
            self.sm_number,
            self.effective_pic,
        );
        let preproc = Preprocessor::new(config, Arc::clone(self.cache));
        let mut stream = preproc
            .preprocess_tokens_file(fs_path)
            .map_err(|e| format!("preprocessor error in `{}`: {e}", path.display()))?;
        // The preprocessing lexer stores UTF-8 spellings. Do not silently
        // emit replacement bytes for a non-UTF-8 source literal.
        if !is_cxx
            && !kind.is_assembly()
            && std::str::from_utf8(&blob.bytes).is_err()
            && stream
                .as_slice()
                .iter()
                .any(|t| t.spelling().contains('\u{fffd}'))
        {
            return Err(format!(
                "input `{}` contains a non-UTF-8 token",
                path.display()
            ));
        }
        tu.expanded_tokens = stream.len() as u64;
        if !stream.warnings.is_empty() {
            use std::fmt::Write;
            let options = || toolchain::driver_options(&parsed.expanded_cli_args);
            let silent = options().any(|(arg, _)| arg == "-w");
            let warn_cpp = options().fold(true, |enabled, (arg, _)| match arg {
                "-Wno-cpp" => false,
                "-Wcpp" => true,
                _ => enabled,
            });
            for mut warning in std::mem::take(&mut stream.warnings) {
                if silent
                    || (!warn_cpp && warning.kind == gpucc_preproc::WarningKind::WarningDirective)
                {
                    continue;
                }
                // Keep the user's logical filename (including #line overrides)
                // and match local spelling for relative source and header paths.
                let remap = |file: &str| {
                    if Path::new(file) == fs_path {
                        path.to_string_lossy().into_owned()
                    } else {
                        mapper.map_included_path(Path::new(file))
                    }
                };
                warning.file = remap(&warning.file);
                if warning.kind == gpucc_preproc::WarningKind::MacroRedefined
                    && let Some((message, location)) =
                        warning.message.split_once(" (previous definition at ")
                    && let Some((file, line)) = location.rsplit_once(':')
                {
                    warning.message =
                        format!("{message} (previous definition at {}:{line}", remap(file));
                }
                writeln!(tu.diagnostics, "{warning}").unwrap();
            }
        }
        if parsed.depfile.enabled {
            tu.dep_includes = mapper.map_dep_includes(&stream.to_driver_dep_includes());
            if parsed.depfile.preprocess_only {
                return Ok(tu);
            }
        }
        if self.cwd.is_some() || !mapper.rel_pre_includes().is_empty() {
            daemon::remap_file_tokens(fs_path, path, &mapper, &mut stream);
        }
        tu.set_input(stream, parsed.preprocess_only);
        Ok(tu)
    }
}

impl PreprocessedTuEntry {
    fn prepare(
        &self,
        target: IrTargetArch,
    ) -> Result<(String, NormalizedIrSource, SourceMap<'_>), String> {
        let language = if self.kind.is_cuda() {
            Language::Cuda
        } else if self.is_cxx {
            Language::Cxx
        } else {
            return Err("C translation unit requires a parse wave".into());
        };
        let opts = NormalizeOptions { language, target };
        let (norm, map) = match &self.preproc_tokens {
            Some(stream) => opts.normalize_stream_with_map(stream)?,
            None => {
                opts.normalize_text_with_map(&self.raw_preproc_text, &self.path.to_string_lossy())?
            }
        };
        Ok((opts.ir_filename(&self.path), norm, map))
    }

    fn compile_host<B: ComputeBackend>(
        &self,
        lane: Option<WaveTu<'_>>,
        tu_idx: usize,
        target: IrTargetArch,
        fe_opts: &FrontendOptions,
        backend: &B,
        clock: &PhaseClock,
    ) -> Result<(MirPipeline, Option<gpucc_as::Module>), String> {
        if !self.is_cxx {
            let mut pipe = lane
                .ok_or("missing parse wave for C translation unit")?
                .compile(self, target, fe_opts, backend, clock)?;
            if target == IrTargetArch::Ptx {
                return Ok((pipe, None));
            }
            let _asm = clock.start(Phase::InlineAsm);
            let mut asm = lower_tu_host_asm_module(
                &mut pipe.split.host,
                &pipe.split.host_annotations.top_level_asms,
                target,
                "gpucc_ir",
            )?;
            sections::place_objects(&mut pipe, target, &mut asm)?;
            return Ok((pipe, asm));
        }
        let (name, norm, map) = {
            let _norm = clock.start(Phase::TokenNorm);
            self.prepare(target)?
        };
        let _frontend = clock.start(Phase::FrontendMir);
        let pipe = compile_pipeline_with_options(
            &[(name.as_str(), norm.source.as_str())],
            backend,
            fe_opts,
        )
        .map_err(|e| map.annotate_ir_error(&norm.source, e))?;
        drop(_frontend);
        let mut pipe = pipe.into_mir_pipeline();
        let _asm = clock.start(Phase::InlineAsm);
        let asm = if target != IrTargetArch::Ptx {
            let seed = format!("{}#{tu_idx}", self.path.display());
            let asm = lower_tu_host_asm_module(
                &mut pipe.split.host,
                &norm.top_level_asms,
                target,
                &seed,
            )?;
            apply_asm_symbol_renames(
                &mut pipe.split.host,
                &norm.asm_symbol_renames,
                &norm.cxx_asm_symbol_renames,
            )?;
            asm
        } else {
            None
        };
        Ok((pipe, asm))
    }

    /// Retain just the input needed by the next phase. The assembler and `-E` need text;
    /// the C/C++/CUDA frontend consumes the expanded tokens and their file table directly.
    fn set_input(&mut self, mut stream: PreprocTokenStream, preprocess_only: bool) {
        (self.raw_preproc_text, self.preproc_tokens) = if self.kind == SourceInputKind::AsmWithCpp {
            (render_asm_tokens_to_text(&stream.tokens), None)
        } else if preprocess_only {
            (stream.render_text(), None)
        } else {
            // Don't keep a macro table per TU alive through codegen and linking.
            stream.macros = Default::default();
            (String::new(), Some(stream))
        };
    }

    /// Feed the optional Vulkan byte scan directly from token spellings, with the same
    /// separators as `render_tokens_to_text`, without allocating a second TU-sized string.
    fn prescan_chunks(&self) -> impl Iterator<Item = &str> {
        let tokens = self
            .preproc_tokens
            .as_ref()
            .map_or(&[][..], PreprocTokenStream::as_slice);
        let mut previous = None;
        let chunks = tokens.iter().flat_map(move |tok| {
            let separator = match previous.replace(tok) {
                Some(p) if tok.starts_line || (p.pragma_line && !tok.pragma_line) => "\n",
                Some(p) if tok.leading_space || tokens_would_fuse(p, tok) => " ",
                _ => "",
            };
            [separator, tok.spelling()]
        });
        let tail = if tokens.is_empty() {
            self.raw_preproc_text.as_str()
        } else {
            "\n"
        };
        chunks.chain([tail])
    }
}

pub(crate) fn validate_single_tu_syntax<B: ComputeBackend>(
    tu: &PreprocessedTuEntry,
    lane: Option<WaveTu<'_>>,
    ir_arch: IrTargetArch,
    fe_opts: &FrontendOptions,
    backend: &B,
    clock: &PhaseClock,
) -> Result<(), String> {
    if tu.kind.is_assembly() {
        let _asm = clock.start(Phase::InlineAsm);
        let as_arch = map_as_arch(ir_arch)?;
        let _ = assemble_module(&tu.raw_preproc_text, as_arch)
            .map_err(|e| format!("assembly syntax error in `{}`: {e}", tu.path.display()))?;
    } else {
        tu.compile_host(lane, 0, ir_arch, fe_opts, backend, clock)
            .map_err(|e| format!("syntax/type error in `{}`: {e}", tu.path.display()))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_device_phase_tus<B: ComputeBackend>(
    tus: &[PreprocessedTuEntry],
    lanes: &[Option<WaveTu<'_>>],
    nvcc_phase: NvccPhase,
    gencodes: &[GencodeSpec],
    assembler: Option<PtxAssembler<'_>>,
    gpu_rdc: bool,
    backend: &B,
    clock: &PhaseClock,
) -> Result<(Vec<u8>, usize, &'static str), String> {
    let mut device = gpucc_ir::mir::MirModule::default();
    let mut norm_holder = Vec::new();
    for (idx, tu) in tus.iter().enumerate() {
        if tu.kind.is_assembly() {
            return Err(format!(
                "cannot compile host assembly `{}` in NVPTX device-only mode",
                tu.path.display()
            ));
        }
        if !tu.is_cxx {
            let lane = lanes[idx].ok_or("missing C device parse wave")?;
            let pipe = lane.compile(
                tu,
                IrTargetArch::Ptx,
                &IrTargetArch::Ptx.frontend_options(),
                backend,
                clock,
            )?;
            if !pipe.mir.globals.is_empty() || !pipe.mir.rodata_strings.is_empty() {
                return Err("C static data requires device storage for PTX".into());
            }
            device.const_vars.extend(pipe.split.device.const_vars);
            device.funcs.extend(pipe.split.device.funcs);
            device.externs.extend(pipe.split.device.externs);
        } else {
            let _normalize = clock.start(Phase::TokenNorm);
            let (virt, norm, map) = tu
                .prepare(IrTargetArch::Ptx)
                .map_err(|e| format!("compile error in `{}`: {e}", tu.path.display()))?;
            norm_holder.push((virt, norm.source, map));
        }
    }
    if !norm_holder.is_empty() {
        let refs: Vec<(&str, &str)> = norm_holder
            .iter()
            .map(|(n, s, _)| (n.as_str(), s.as_str()))
            .collect();
        let _frontend = clock.start(Phase::FrontendMir);
        let pipe = compile_pipeline_for_target(&refs, IrTargetArch::Ptx, backend)
            .map_err(|e| {
                // In a multi-TU batch only attribute errors which name their TU unambiguously.
                let mut candidates = norm_holder.iter().filter(|(name, _, _)| {
                    norm_holder.len() == 1
                        || e.strip_prefix(name).is_some_and(|s| s.starts_with(':'))
                });
                if let Some((_, source, map)) = candidates.next()
                    && candidates.next().is_none()
                {
                    map.annotate_ir_error(source, e)
                } else {
                    e
                }
            })?
            .into_mir_pipeline();

        let mut cuda = pipe.split.device;
        cuda.const_vars.extend(device.const_vars);
        cuda.funcs.extend(device.funcs);
        cuda.externs.extend(device.externs);
        device = cuda;
    }
    let _codegen = clock.start(Phase::CodegenElf);
    match nvcc_phase {
        NvccPhase::Fatbin => {
            let imgs = build_fatbin_images_for_device_mir(&device, gencodes, assembler, gpu_rdc)?;
            let count = imgs.len();
            let fb_bytes = build_fatbin_container(&imgs, true)
                .map_err(|e| format!("fatbin container error: {e}"))?;
            Ok((fb_bytes, count, "a.fatbin"))
        }
        NvccPhase::Cubin => {
            let mut ptxas =
                assembler.ok_or_else(|| "`-cubin` requires `--ptxas` or `PTXAS`".to_string())?;
            let ptx = emit_ptx_module_with_arch(&device, &gencodes[0].real_code)?;
            let cubin = ptxas.assemble(ptx.as_bytes(), &gencodes[0].real_code, gpu_rdc)?;
            Ok((cubin, 1, "a.cubin"))
        }
        _ => {
            let ptx = emit_ptx_module_with_arch(&device, &gencodes[0].real_code)?;
            Ok((ptx.into_bytes(), 0, "a.ptx"))
        }
    }
}

fn emit_host<B: ComputeBackend>(
    pipe: &MirPipeline,
    target: IrTargetArch,
    opts: &EmitOptions,
    asm: Option<&gpucc_as::Module>,
    backend: &B,
) -> Result<Vec<u8>, String> {
    let mut bytes = emit_target_artifact_with_asm_and_backend(pipe, target, opts, asm, backend)?;
    sections::name_code(&mut bytes, pipe).map_err(|e| e.to_string())?;
    Ok(bytes)
}

fn assemble_object(
    tu: &PreprocessedTuEntry,
    ir_arch: IrTargetArch,
    clock: &PhaseClock,
) -> Result<Vec<u8>, String> {
    let module = {
        let _asm = clock.start(Phase::InlineAsm);
        assemble_module(&tu.raw_preproc_text, map_as_arch(ir_arch)?)
            .map_err(|e| format!("assembly error in `{}`: {e}", tu.path.display()))?
    };
    let _codegen = clock.start(Phase::CodegenElf);
    Ok(module.to_elf())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_single_tu_object<B: ComputeBackend>(
    tu: &PreprocessedTuEntry,
    tu_idx: usize,
    lane: Option<WaveTu<'_>>,
    ir_arch: IrTargetArch,
    host_elf_arch: HostElfArch,
    fe_opts: &FrontendOptions,
    effective_pic: bool,
    freestanding: bool,
    gpu_rdc: bool,
    gencodes: &[GencodeSpec],
    assembler: Option<PtxAssembler<'_>>,
    backend: &B,
    clock: &PhaseClock,
) -> Result<(Vec<u8>, usize), String> {
    if tu.kind.is_assembly() {
        return Ok((assemble_object(tu, ir_arch, clock)?, 0));
    }

    let real_name = tu.path.to_string_lossy();
    let (mut pipe, asm_module) = tu
        .compile_host(lane, tu_idx, ir_arch, fe_opts, backend, clock)
        .map_err(|e| format!("compile error in `{real_name}`: {e}"))?;
    let assembly = clock.start(Phase::InlineAsm);
    prune_unreferenced_host_externs(&mut pipe.split.host);
    drop(assembly);

    let _codegen = clock.start(Phase::CodegenElf);
    let emit_opts = EmitOptions {
        freestanding,
        pic: effective_pic,
        gpu_arch: gencodes[0].real_code.clone(),
    };
    let has_cuda = !pipe.split.device.funcs.is_empty() || !pipe.split.device.const_vars.is_empty();
    let mut fatbin_imgs = 0usize;

    let out_obj = if has_cuda {
        let imgs =
            build_fatbin_images_for_device_mir(&pipe.split.device, gencodes, assembler, gpu_rdc)?;
        fatbin_imgs += imgs.len();
        let has_global_kernel = pipe
            .split
            .device
            .funcs
            .iter()
            .any(|f| f.exec_space == gpucc_ir::mir::ExecSpace::GlobalKernel);
        if pipe.split.host.funcs.is_empty()
            && pipe.split.device.const_vars.is_empty()
            && asm_module.is_none()
            && (freestanding || !has_global_kernel)
        {
            pack_fatbin_elf_object(
                &imgs,
                &FatbinPackOptions {
                    host_arch: host_elf_arch,
                    rdc: gpu_rdc,
                    ..FatbinPackOptions::default()
                },
            )
            .map_err(|e| format!("fatbin packaging error: {e}"))?
        } else {
            let fb_bytes = build_fatbin_container(&imgs, true)
                .map_err(|e| format!("fatbin container error: {e}"))?;
            let cuda_cfg = CudaAbiConfig {
                fatbin_wrapper_symbol: DEFAULT_FATBIN_WRAPPER_SYMBOL.to_string(),
                module_id: deterministic_cuda_module_id(&real_name),
                rdc: gpu_rdc,
                embedded_fatbin_bytes: Some(fb_bytes),
                global_embedded_wrapper: false,
                export_constant_shadows: false,
            };
            emit_cuda_host_elf_with_asm(
                &pipe,
                ir_arch,
                &cuda_cfg,
                freestanding,
                effective_pic,
                asm_module.as_ref(),
                backend,
            )?
        }
    } else {
        emit_host(&pipe, ir_arch, &emit_opts, asm_module.as_ref(), backend)?
    };

    Ok((out_obj, fatbin_imgs))
}

/// Execute a parsed [`NgDriverInvocation`] end-to-end completely in-process.
pub fn execute_invocation(inv: &NgDriverInvocation) -> Result<NgBuildReport, String> {
    if let Some(ref banner) = inv.verbose_banner {
        eprint!("{banner}");
        let _ = std::io::stderr().flush();
    }
    let mut clock = PhaseClock::new();
    let result = execute_timed(inv, &mut clock);
    let timings = clock.finish();
    if inv.time_report {
        eprint!("{timings}");
    }
    let mut report = result?;
    report.total_wall_us = timings.total_wall_us;
    report.phase_timings = timings;
    if inv.parsed.hosted.print_stats
        && let Some(st) = &report.link_stats
    {
        let hc_stats = timings.header_cache;
        eprintln!(
            "[gpucc-ng] target={} tus={} hdr_cache(hits={},miopt={}) sealed_memfds={} fatbin_imgs={} vk_bytes={} | secs={} (gc_removed={}, icf_folded={}, str_dedup={}) dsos={} out={}B | total={}us",
            st.arch_name,
            report.compiled_source_tus,
            hc_stats.unit_cache_hits,
            hc_stats.include_guard_skips + hc_stats.pragma_once_skips,
            report.sealed_memfd_objects,
            report.fatbin_images_packed,
            report.vulkan_prescan_bytes,
            st.total_input_sections,
            st.gc_dead_sections_removed,
            st.icf_folded_sections,
            st.strings_deduplicated,
            st.needed_shared_libraries,
            st.output_bytes,
            report.total_wall_us
        );
    }
    Ok(report)
}

fn execute_timed(
    inv: &NgDriverInvocation,
    clock: &mut PhaseClock,
) -> Result<NgBuildReport, String> {
    let parsed = &inv.parsed;
    let h = &parsed.hosted;
    if parsed.ordered_items.is_empty() {
        return Err("no input files provided".to_string());
    }
    if parsed.assemble_only && parsed.target != CliTargetArch::Nvptx64 {
        return Err(
            "textual host `-S` emission is not supported (`gpucc-codegen` emits ELF64 machine code directly; use `-c` or `--target=nvptx64`)"
                .to_string(),
        );
    }

    let (ir_arch, host_elf_arch) = map_host_targets(parsed.target)?;
    let gencodes = effective_gencode_specs(parsed);
    let sm_number = gencodes[0].sm_number;
    let effective_pic = effective_pic(parsed);

    // Shared 128-bit content-hashed `HeaderCache` across all translation units in this invocation!
    let header_cache = Arc::new(HeaderCache::new());

    let mut source_specs: Vec<(usize, PathBuf, SourceInputKind, Option<String>)> = Vec::new();
    let mut external_count = 0usize;
    for (order_idx, item) in parsed.ordered_items.iter().enumerate() {
        match item {
            OrderedDriverItem::Source {
                path,
                kind,
                explicit_lang,
            } => {
                source_specs.push((order_idx, path.clone(), *kind, explicit_lang.clone()));
            }
            OrderedDriverItem::ExternalObject { .. }
            | OrderedDriverItem::Library { .. }
            | OrderedDriverItem::LinkerScript { .. } => {
                external_count += 1;
            }
            OrderedDriverItem::StartGroup | OrderedDriverItem::EndGroup => {}
        }
    }

    // If `-` (standard input) appears among source inputs, ingest stdin once into the virtual
    // `HeaderCache` overlay so `-x c -c -`, `-E -`, `-fsyntax-only -`, and `-x c - -o app` work
    // identically to disk files.
    if source_specs.iter().any(|(_, sp, _, _)| sp == Path::new("-")) {
        let mut stdin_bytes = Vec::new();
        std::io::stdin()
            .lock()
            .read_to_end(&mut stdin_bytes)
            .map_err(|e| format!("failed reading standard input `-`: {e}"))?;
        header_cache.insert_virtual_file(Path::new("-"), &stdin_bytes);
    }

    let driver_env = DriverEnv::from_process_env();
    let preprocessor = TuPreprocessor {
        inv,
        env: &driver_env,
        cwd: None,
        cache: &header_cache,
        sm_number,
        effective_pic,
    };

    // 1. Ingest & run `gpucc-preproc` in parallel with one shared `HeaderCache`.
    let preproc = (!source_specs.is_empty()).then(|| clock.start(Phase::Preproc));
    let preproc_results: Vec<_> = source_specs
        .par_iter()
        .map(|(idx, path, kind, lang)| preprocessor.ingest(*idx, path, *kind, lang.as_deref()))
        .collect();

    drop(preproc);
    clock.stats.header_cache = header_cache.stats();
    let mut tus = Vec::with_capacity(preproc_results.len());
    let mut vfs_digests: Vec<ContentDigest128> = Vec::with_capacity(preproc_results.len());
    for res in preproc_results {
        let entry = res?;
        if !entry.diagnostics.is_empty() {
            eprint!("{}", entry.diagnostics);
        }
        clock.stats.expanded_tokens += entry.expanded_tokens;
        vfs_digests.push(entry.digest);
        tus.push(entry);
    }

    // 2. Emit `-MD` / `-MMD` / `-M` / `-MM` `.d` depfile(s) using real transitive header lists!
    //    When multiple source TUs share one `-MF <path>` (or `-o <exe>` without `-c`), combine all
    //    per-TU rules into that `.d` file instead of overwriting earlier TUs!
    if parsed.depfile.enabled {
        let mut dep_files: Vec<(PathBuf, String)> = Vec::new();
        for tu in &tus {
            let dep_text = format_depfile(
                &parsed.depfile,
                &tu.path,
                parsed.output.as_deref(),
                &tu.dep_includes,
            );
            if parsed.depfile.preprocess_only
                && parsed.depfile.output_file.is_none()
                && parsed.output.is_none()
            {
                print!("{dep_text}");
            } else if let Some(dep_out) = daemon::effective_depfile_output_path(
                &parsed.depfile,
                &tu.path,
                parsed.output.as_deref(),
            ) {
                if let Some((_, existing)) = dep_files.iter_mut().find(|(p, _)| *p == dep_out) {
                    existing.push_str(&dep_text);
                } else {
                    dep_files.push((dep_out, dep_text));
                }
            }
        }
        for (dep_out, combined_dep) in dep_files {
            daemon::write_artifact_atomic(&dep_out, combined_dep.as_bytes())
                .map_err(|e| format!("failed writing depfile `{}`: {e}", dep_out.display()))?;
        }
        if parsed.depfile.preprocess_only {
            return Ok(NgBuildReport {
                output_path: parsed.output.clone().unwrap_or_default(),
                compiled_source_tus: tus.len(),
                external_link_inputs: external_count,
                vfs_content_digests: vfs_digests,
                ..NgBuildReport::default()
            });
        }
    }

    // 3. `-E` Preprocess-Only Mode: write preprocessed source text to `-o <path>` or `stdout`.
    if parsed.preprocess_only {
        let mut combined = String::new();
        for (idx, tu) in tus.iter().enumerate() {
            if idx > 0 && !combined.ends_with('\n') {
                combined.push('\n');
            }
            combined.push_str(&tu.raw_preproc_text);
        }
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        let out_path = if let Some(explicit) = &parsed.output
            && explicit != Path::new("-")
        {
            if let Some(parent) = explicit.parent()
                && !parent.as_os_str().is_empty()
            {
                let _ = fs::create_dir_all(parent);
            }
            fs::write(explicit, &combined)
                .map_err(|e| format!("failed writing preprocessed output `{}`: {e}", explicit.display()))?;
            explicit.clone()
        } else {
            let mut stdout = std::io::stdout().lock();
            stdout
                .write_all(combined.as_bytes())
                .and_then(|()| stdout.flush())
                .map_err(|e| format!("failed writing preprocessed output to stdout: {e}"))?;
            PathBuf::from("-")
        };
        return Ok(NgBuildReport {
            output_path: out_path,
            compiled_source_tus: tus.len(),
            external_link_inputs: external_count,
            vfs_content_digests: vfs_digests,
            ..NgBuildReport::default()
        });
    }

    // 4. Optional zero-copy Vulkan 1.4 `UnifiedBuffer<LexEndo16>` lexical prescan.
    let (vulkan_prescan_bytes, vulkan_device_name) =
        if h.use_vulkan_lex_prescan && !tus.is_empty() {
            let (n, dev) = run_optional_vulkan_zero_copy_prescan(&tus)?;
            (n, Some(dev))
        } else {
            (0, None)
        };

    let char_is_unsigned = h
        .char_unsigned_override
        .unwrap_or_else(|| ir_arch.plain_char_is_unsigned());
    let fe_opts = FrontendOptions { char_is_unsigned };

    let backend = if tus.iter().any(|tu| !tu.is_cxx && !tu.kind.is_assembly()) {
        // The local path also pays for ParseWave backend creation. Keep
        // cold Vulkan setup in the same phase as the submission itself.
        let _frontend = clock.start(Phase::FrontendMir);
        gpucc_hal::select_backend()
    } else {
        gpucc_hal::HybridBackend::cpu_only(ParallelCpuBackend::default())
    };
    let wave = LocalWave::new(&mut tus, &backend, clock)?;

    // 5. `-fsyntax-only` Mode: compile to IR / validate assembly without writing outputs!
    if h.syntax_only {
        for (idx, tu) in tus.iter().enumerate() {
            validate_single_tu_syntax(tu, wave.lane(idx, tu)?, ir_arch, &fe_opts, &backend, clock)?;
        }
        return Ok(NgBuildReport {
            output_path: PathBuf::new(),
            compiled_source_tus: tus.len(),
            external_link_inputs: external_count,
            vulkan_prescan_bytes,
            vulkan_device_name,
            vfs_content_digests: vfs_digests,
            ..NgBuildReport::default()
        });
    }

    // 6. Pure PTX / Fatbin / Cubin device emission modes (`--target=nvptx64`, `-ptx`, `-fatbin`, `-cubin`).
    if ir_arch == IrTargetArch::Ptx
        || matches!(
            parsed.nvcc_phase,
            NvccPhase::Ptx | NvccPhase::Fatbin | NvccPhase::Cubin
        )
    {
        let lanes = tus
            .iter()
            .enumerate()
            .map(|(idx, tu)| wave.lane(idx, tu))
            .collect::<Result<Vec<_>, _>>()?;
        let (out_bytes, fatbin_images_packed, default_name) = emit_device_phase_tus(
            &tus,
            &lanes,
            parsed.nvcc_phase,
            &gencodes,
            h.ptxas_bin.as_deref().map(PtxAssembler::local),
            parsed.gpu_rdc,
            &backend,
            clock,
        )?;
        let out_path = parsed
            .output
            .clone()
            .unwrap_or_else(|| PathBuf::from(default_name));
        daemon::write_artifact_atomic(&out_path, &out_bytes)?;
        return Ok(NgBuildReport {
            output_path: out_path,
            compiled_source_tus: tus.len(),
            fatbin_images_packed,
            vulkan_prescan_bytes,
            vulkan_device_name,
            vfs_content_digests: vfs_digests,
            ..NgBuildReport::default()
        });
    }

    // 7. `-c` Compile / Assemble-Only Mode (`ET_REL` `.o` emission).
    if parsed.compile_only {
        if tus.len() > 1 && parsed.output.is_some() {
            return Err(
                "cannot specify `-o` with `-c` when compiling multiple source files".to_string()
            );
        }
        let mut total_fatbin_imgs = 0usize;
        let mut last_written_out = PathBuf::from(".");
        for (idx, tu) in tus.iter().enumerate() {
            let lane = wave.lane(idx, tu)?;
            let (out_bytes, fb_imgs) = compile_single_tu_object(
                tu,
                idx,
                lane,
                ir_arch,
                host_elf_arch,
                &fe_opts,
                effective_pic,
                parsed.freestanding,
                parsed.gpu_rdc,
                &gencodes,
                h.ptxas_bin.as_deref().map(PtxAssembler::local),
                &backend,
                clock,
            )?;
            total_fatbin_imgs += fb_imgs;

            let out_path = if let Some(explicit) = &parsed.output {
                explicit.clone()
            } else {
                let stem = tu
                    .path
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| format!("out_{idx}"));
                PathBuf::from(format!("{stem}.o"))
            };
            daemon::write_artifact_atomic(&out_path, &out_bytes)?;
            last_written_out = out_path;
        }
        let reported_out = if let Some(explicit) = &parsed.output {
            explicit.clone()
        } else if tus.len() == 1 {
            last_written_out
        } else {
            PathBuf::from(".")
        };
        return Ok(NgBuildReport {
            output_path: reported_out,
            compiled_source_tus: tus.len(),
            fatbin_images_packed: total_fatbin_imgs,
            vulkan_prescan_bytes,
            vulkan_device_name,
            vfs_content_digests: vfs_digests,
            ..NgBuildReport::default()
        });
    }

    // 8. Zero-`.o` Full In-Process Compile + Assemble + `SealedMemfd` + `gpucc-ld` Link Pipeline!
    struct CompiledOrderSlot {
        order_idx: usize,
        objects: Vec<(String, Vec<u8>)>,
        merged_fatbin_imgs: Vec<FatbinImage>,
        embedded_fatbin_count: usize,
        is_cxx: bool,
        has_cuda_registration: bool,
        has_cuda_launches: bool,
    }

    let rdc = parsed.gpu_rdc;
    let want_freestanding = parsed.freestanding;
    let ptxas_bin = h.ptxas_bin.as_deref();
    let hw_threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 64))
        .unwrap_or(4);
    let outer_workers = tus.len().min(hw_threads).max(1);
    let inner_cpu_threads = (hw_threads / outer_workers).max(1);
    let compiled_slots: Vec<Result<CompiledOrderSlot, String>> = tus
        .par_iter()
        .enumerate()
        .map(|(tu_idx, tu)| -> Result<CompiledOrderSlot, String> {
            let label_base = tu.path.to_string_lossy().into_owned();
            if tu.kind.is_assembly() {
                let elf = assemble_object(tu, ir_arch, clock)?;
                return Ok(CompiledOrderSlot {
                    order_idx: tu.order_idx,
                    objects: vec![(format!("{label_base}.o"), elf)],
                    merged_fatbin_imgs: Vec::new(),
                    embedded_fatbin_count: 0,
                    is_cxx: false,
                    has_cuda_registration: false,
                    has_cuda_launches: false,
                });
            }

            let local_be = ParallelCpuBackend::with_threads(inner_cpu_threads);
            let (mut pipe, asm_module) = tu
                .compile_host(
                    wave.lane(tu_idx, tu)?,
                    tu_idx,
                    ir_arch,
                    &fe_opts,
                    &backend,
                    clock,
                )
                .map_err(|e| format!("compile error in `{}`: {e}", tu.path.display()))?;
            let assembly = clock.start(Phase::InlineAsm);
            prune_unreferenced_host_externs(&mut pipe.split.host);
            drop(assembly);

            let _codegen = clock.start(Phase::CodegenElf);
            let has_main = pipe.split.host.funcs.iter().any(|f| f.name == "main");
            let emit_opts = EmitOptions {
                freestanding: want_freestanding && has_main,
                pic: effective_pic,
                gpu_arch: gencodes[0].real_code.clone(),
            };
            let has_cuda =
                !pipe.split.device.funcs.is_empty() || !pipe.split.device.const_vars.is_empty();
            let has_cuda_reg = !want_freestanding && has_cuda;
            let has_cuda_launches = pipe.split.host.has_cuda_launches;

            let dev_imgs = if has_cuda {
                build_fatbin_images_for_device_mir(
                    &pipe.split.device,
                    &gencodes,
                    ptxas_bin.map(PtxAssembler::local),
                    rdc,
                )?
            } else {
                Vec::new()
            };

            let mut objs: Vec<(String, Vec<u8>)> = Vec::with_capacity(1);
            let mut merged_imgs = Vec::new();
            let mut embedded_cnt = 0usize;

            if has_cuda && !want_freestanding {
                if rdc {
                    let cuda_cfg = CudaAbiConfig {
                        fatbin_wrapper_symbol: DEFAULT_FATBIN_WRAPPER_SYMBOL.to_string(),
                        module_id: deterministic_cuda_module_id(&label_base),
                        rdc: false,
                        embedded_fatbin_bytes: None,
                        global_embedded_wrapper: false,
                        export_constant_shadows: true,
                    };
                    let host_obj = emit_cuda_host_elf_with_asm(
                        &pipe,
                        ir_arch,
                        &cuda_cfg,
                        false,
                        effective_pic,
                        asm_module.as_ref(),
                        &local_be,
                    )?;
                    objs.push((format!("{label_base}.o"), host_obj));
                    merged_imgs = dev_imgs;
                } else {
                    embedded_cnt = dev_imgs.len();
                    let fb_bytes = build_fatbin_container(&dev_imgs, true)
                        .map_err(|e| format!("fatbin container error: {e}"))?;
                    let cuda_cfg = CudaAbiConfig {
                        fatbin_wrapper_symbol: DEFAULT_FATBIN_WRAPPER_SYMBOL.to_string(),
                        module_id: deterministic_cuda_module_id(&label_base),
                        rdc: false,
                        embedded_fatbin_bytes: Some(fb_bytes),
                        global_embedded_wrapper: false,
                        export_constant_shadows: false,
                    };
                    let host_obj = emit_cuda_host_elf_with_asm(
                        &pipe,
                        ir_arch,
                        &cuda_cfg,
                        false,
                        effective_pic,
                        asm_module.as_ref(),
                        &local_be,
                    )?;
                    objs.push((format!("{label_base}.o"), host_obj));
                }
            } else {
                merged_imgs = dev_imgs;
                if !pipe.split.host.funcs.is_empty()
                    || !pipe.split.host.globals.is_empty()
                    || !pipe.split.device.const_vars.is_empty()
                    || !pipe.split.host.ctors.is_empty()
                    || !pipe.split.host.dtors.is_empty()
                    || !pipe.split.host.init_array_funcs.is_empty()
                    || asm_module.is_some()
                {
                    let host_obj =
                        emit_host(&pipe, ir_arch, &emit_opts, asm_module.as_ref(), &local_be)?;
                    objs.push((format!("{label_base}.o"), host_obj));
                }
            }

            Ok(CompiledOrderSlot {
                order_idx: tu.order_idx,
                objects: objs,
                merged_fatbin_imgs: merged_imgs,
                embedded_fatbin_count: embedded_cnt,
                is_cxx: tu.is_cxx,
                has_cuda_registration: has_cuda_reg,
                has_cuda_launches,
            })
        })
        .collect();

    let mut slots_by_order: Vec<Option<Vec<(String, SealedMemfd)>>> =
        (0..parsed.ordered_items.len()).map(|_| None).collect();
    let mut all_sealed_count = 0usize;
    let mut merged_fatbin_images: Vec<FatbinImage> = Vec::new();
    let mut embedded_images = 0usize;
    let mut any_cxx_tu = false;
    let mut any_cuda_registration = false;
    let mut any_cuda_launches = false;

    for slot_res in compiled_slots {
        let slot = slot_res?;
        any_cxx_tu |= slot.is_cxx;
        any_cuda_registration |= slot.has_cuda_registration;
        any_cuda_launches |= slot.has_cuda_launches;
        merged_fatbin_images.extend(slot.merged_fatbin_imgs);
        embedded_images += slot.embedded_fatbin_count;

        let mut slot_fds = Vec::with_capacity(slot.objects.len());
        for (obj_label, bytes) in &slot.objects {
            let memfd = SealedMemfd::create_from_bytes(
                &format!("gpucc_tu_{}", all_sealed_count),
                bytes,
            )
            .map_err(|e| format!("failed creating SealedMemfd for `{obj_label}`: {e}"))?;
            all_sealed_count += 1;
            slot_fds.push((obj_label.clone(), memfd));
        }
        slots_by_order[slot.order_idx] = Some(slot_fds);
    }

    let packaging = (!merged_fatbin_images.is_empty()).then(|| clock.start(Phase::CodegenElf));
    // Whole-program `-fgpu-rdc` `nvlink` device-linking if `nvlink` is present.
    let mut final_fatbin_rdc = parsed.gpu_rdc;
    if parsed.gpu_rdc
        && !merged_fatbin_images.is_empty()
        && let Some(nvlink) = resolve_nvlink_bin(h.ptxas_bin.as_deref())
    {
        let mut linked_images: Vec<FatbinImage> = Vec::new();
        for spec in &gencodes {
            let rdc_cubins: Vec<Vec<u8>> = merged_fatbin_images
                .iter()
                .filter(|img| img.kind == FatbinImageKind::ElfCubin && img.sm_arch == spec.sm_number)
                .map(|img| img.payload.clone())
                .collect();
            if !rdc_cubins.is_empty() {
                let linked_cubin =
                    link_rdc_cubins_with_nvlink(&nvlink, &spec.real_code, &rdc_cubins, true)?;
                linked_images.push(FatbinImage::cubin(spec.sm_number, linked_cubin));
            }
            for ptx_img in merged_fatbin_images
                .iter()
                .filter(|img| img.kind == FatbinImageKind::Ptx && img.sm_arch == spec.sm_number)
            {
                linked_images.push(ptx_img.clone());
            }
        }
        if !linked_images.is_empty() {
            merged_fatbin_images = linked_images;
            final_fatbin_rdc = false;
        }
    }

    let fatbin_images_packed = merged_fatbin_images.len() + embedded_images;
    let mut extra_tail_memfds: Vec<(String, SealedMemfd)> = Vec::new();
    if !merged_fatbin_images.is_empty() {
        let fatbin_obj = pack_fatbin_elf_object(
            &merged_fatbin_images,
            &FatbinPackOptions {
                host_arch: host_elf_arch,
                rdc: final_fatbin_rdc,
                global_wrapper_symbol: Some(DEFAULT_FATBIN_WRAPPER_SYMBOL.to_string()),
                scrub_nix_store_paths: true,
                ..FatbinPackOptions::default()
            },
        )
        .map_err(|e| format!("failed to pack CUDA fatbin ELF64 object: {e}"))?;
        let memfd = SealedMemfd::create_from_bytes("gpucc_device_fatbin", &fatbin_obj)
            .map_err(|e| format!("failed creating fatbin SealedMemfd: {e}"))?;
        all_sealed_count += 1;
        extra_tail_memfds.push(("__gpucc_device_fatbin.o".to_string(), memfd));
    }

    drop(packaging);
    let _link = clock.start(Phase::Link);
    // Build hosted or freestanding linker plan (CRT discovery, `-L`/`-l`, `PT_INTERP`, Nix `DT_RUNPATH`).
    let mut plan = build_link_plan(inv, any_cxx_tu, any_cuda_registration, any_cuda_launches)?;

    if plan.needs_weak_cudart_stub {
        let stub_bytes = synthesize_weak_cudart_registration_stub(ir_arch)?;
        let memfd = SealedMemfd::create_from_bytes("gpucc_weak_cudart", &stub_bytes)
            .map_err(|e| format!("failed creating weak cudart SealedMemfd: {e}"))?;
        all_sealed_count += 1;
        extra_tail_memfds.push(("__gpucc_weak_cudart_stub.o".to_string(), memfd));
    }

    // Assemble ordered `InputSpec` list:
    // `[CRT prologue]` -> `[CLI positional sources (SealedMemfd), .o/.a/.so, -l<lib>, -T <script>, -( ... -)]`
    // -> `[merged fatbin & weak cudart SealedMemfds]` -> `[default libs]` -> `[CRT epilogue]`.
    let mut link_specs: Vec<InputSpec> = Vec::new();
    let mut input_groups: Vec<Option<u32>> = Vec::new();
    let mut push_link_spec = |spec: InputSpec, gid: Option<u32>| {
        link_specs.push(spec);
        input_groups.push(gid);
    };

    if !plan.prologue_crt_files.is_empty() {
        let mapped = gpucc_ld::ingest::map_inputs_parallel(&plan.prologue_crt_files)
            .map_err(|e| format!("failed mapping prologue CRT object: {e}"))?;
        for input in mapped {
            push_link_spec(
                InputSpec {
                    input,
                    as_needed: None,
                    whole_archive: false,
                },
                None,
            );
        }
    }

    let mut group_depth = 0usize;
    let mut next_group_id = 0u32;
    let mut cur_group_id: Option<u32> = None;

    for (order_idx, item) in parsed.ordered_items.iter().enumerate() {
        match item {
            OrderedDriverItem::StartGroup => {
                if group_depth == 0 {
                    cur_group_id = Some(next_group_id);
                    next_group_id += 1;
                }
                group_depth += 1;
            }
            OrderedDriverItem::EndGroup => {
                group_depth = group_depth.saturating_sub(1);
                if group_depth == 0 {
                    cur_group_id = None;
                }
            }
            OrderedDriverItem::Source { .. } => {
                if let Some(fds) = &slots_by_order[order_idx] {
                    for (label, memfd) in fds {
                        push_link_spec(
                            InputSpec {
                                input: MappedInput::from_sealed_memfd(label.as_str(), memfd),
                                as_needed: None,
                                whole_archive: false,
                            },
                            cur_group_id,
                        );
                    }
                }
            }
            OrderedDriverItem::ExternalObject {
                path,
                as_needed,
                whole_archive,
            } => {
                if plan.allow_shared_inputs
                    && path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.ends_with(".so") || n.contains(".so."))
                {
                    record_nix_store_rpath_for_lib(path, &mut plan.config.rpaths);
                }
                let input = MappedInput::from_file(path)
                    .map_err(|e| format!("failed mapping linker input `{}`: {e}", path.display()))?;
                push_link_spec(
                    InputSpec {
                        input,
                        as_needed: *as_needed,
                        whole_archive: *whole_archive,
                    },
                    cur_group_id,
                );
            }
            OrderedDriverItem::Library {
                spec,
                as_needed,
                allow_shared,
                whole_archive,
            } => {
                let resolved = resolve_library_in_dirs(
                    spec,
                    &plan.config.search_dirs,
                    *allow_shared && plan.allow_shared_inputs,
                )
                .map_err(|e| e.to_string())?;
                if *allow_shared && plan.allow_shared_inputs {
                    record_nix_store_rpath_for_lib(&resolved, &mut plan.config.rpaths);
                }
                let input = MappedInput::from_file(&resolved).map_err(|e| {
                    format!("failed mapping resolved library `{}`: {e}", resolved.display())
                })?;
                push_link_spec(
                    InputSpec {
                        input,
                        as_needed: *as_needed,
                        whole_archive: *whole_archive,
                    },
                    cur_group_id,
                );
            }
            OrderedDriverItem::LinkerScript { path, as_needed } => {
                let resolved_script = if path.is_file() {
                    path.clone()
                } else if path.is_relative() {
                    plan.config
                        .search_dirs
                        .iter()
                        .map(|d| d.join(path))
                        .find(|cand| cand.is_file())
                        .unwrap_or_else(|| path.clone())
                } else {
                    path.clone()
                };
                let input = MappedInput::from_file(&resolved_script).map_err(|e| {
                    format!("failed mapping linker script `{}`: {e}", path.display())
                })?;
                push_link_spec(
                    InputSpec {
                        input,
                        as_needed: *as_needed,
                        whole_archive: false,
                    },
                    cur_group_id,
                );
            }
        }
    }

    for (label, memfd) in &extra_tail_memfds {
        push_link_spec(
            InputSpec {
                input: MappedInput::from_sealed_memfd(label.as_str(), memfd),
                as_needed: None,
                whole_archive: false,
            },
            None,
        );
    }

    for (lib_path, as_needed) in &plan.default_tail_libs {
        let input = MappedInput::from_file(lib_path)
            .map_err(|e| format!("failed mapping default library `{}`: {e}", lib_path.display()))?;
        push_link_spec(
            InputSpec {
                input,
                as_needed: *as_needed,
                whole_archive: false,
            },
            None,
        );
    }

    if !plan.epilogue_crt_files.is_empty() {
        let mapped = gpucc_ld::ingest::map_inputs_parallel(&plan.epilogue_crt_files)
            .map_err(|e| format!("failed mapping epilogue CRT object: {e}"))?;
        for input in mapped {
            push_link_spec(
                InputSpec {
                    input,
                    as_needed: None,
                    whole_archive: false,
                },
                None,
            );
        }
    }

    plan.config.input_groups = input_groups;

    let out_path = parsed.output.clone().unwrap_or_else(|| {
        if h.shared {
            PathBuf::from("a.so")
        } else {
            PathBuf::from("a.out")
        }
    });
    let out_name = out_path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned());

    let linked = link_input_specs_named(
        &link_specs,
        &plan.config,
        plan.allow_shared_inputs,
        out_name.as_deref(),
    )
    .map_err(|e| format!("gpucc-ld link error: {e}"))?;

    // Stage into a sibling temporary file, set `0755`, close the write fd, and atomically rename
    // over `out_path` (matching `mold`/`lld` so rebuilding an active executable never hits `ETXTBSY`,
    // while writing directly in-place for character devices / FIFOs / symlinks to `/dev/null`).
    daemon::write_artifact_atomic_with_mode(&out_path, &linked.bytes, true)?;
    if let (Some(map_path), Some(map_text)) =
        (plan.config.map_file.as_deref(), linked.map.as_deref())
    {
        daemon::write_artifact_atomic(map_path, map_text.as_bytes())?;
    }

    Ok(NgBuildReport {
        output_path: out_path,
        compiled_source_tus: tus.len(),
        external_link_inputs: external_count,
        sealed_memfd_objects: all_sealed_count,
        fatbin_images_packed,
        vulkan_prescan_bytes,
        vulkan_device_name,
        vfs_content_digests: vfs_digests,
        link_stats: Some(linked.stats),
        ..NgBuildReport::default()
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

/// Compile every in-memory `(name, source)` TU to ELF64 relocatable link objects.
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
    let pic = effective_pic(parsed);
    let fe_opts = FrontendOptions {
        char_is_unsigned: parsed.hosted.char_unsigned_override
            .unwrap_or_else(|| ir_arch.plain_char_is_unsigned()),
    };
    let mut per_tu_obj_bytes: Vec<(String, Vec<u8>)> =
        Vec::with_capacity(loaded_sources.len() + 1);
    let mut fatbin_images: Vec<FatbinImage> = Vec::new();
    let mut embedded_images = 0usize;

    type TuOut = (String, Vec<u8>, Vec<FatbinImage>, usize);
    let rdc = parsed.gpu_rdc;
    let want_freestanding = parsed.freestanding;
    let hw_threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 64))
        .unwrap_or(4);
    let outer_workers = loaded_sources.len().min(hw_threads).max(1);
    let inner_cpu_threads = (hw_threads / outer_workers).max(1);
    let clock = PhaseClock::new();
    let mut inputs: Vec<_> = loaded_sources
        .iter()
        .enumerate()
        .map(|(order_idx, (name, src))| {
            let path = Path::new(name);
            let (kind, lang) = parsed
                .ordered_items
                .iter()
                .find_map(|item| match item {
                    OrderedDriverItem::Source {
                        path: p,
                        kind,
                        explicit_lang,
                    } if p == path => Some((*kind, explicit_lang.as_deref())),
                    _ => None,
                })
                .unwrap_or_else(|| {
                    (
                        gpucc_driver::classify_input_path(path, None, parsed.persona)
                            .unwrap_or(SourceInputKind::C),
                        None,
                    )
                });
            let dialect = resolve_effective_standard(parsed, path, kind, lang);
            let is_cxx = kind.is_cuda()
                || matches!(
                    kind,
                    SourceInputKind::Cxx | SourceInputKind::PreprocessedCxx
                )
                || dialect.is_some_and(|s| s.family() == LanguageFamily::Cxx);
            PreprocessedTuEntry {
                order_idx,
                path: path.to_owned(),
                kind,
                is_cxx,
                standard: parse_wave::standard(dialect),
                preproc_target: parse_wave::preproc_target(ir_arch, gencodes[0].sm_number),
                digest: ContentDigest128::ZERO,
                raw_preproc_text: if is_cxx || kind.is_assembly() {
                    String::new()
                } else {
                    src.clone()
                },
                preproc_tokens: None,
                dep_includes: Vec::new(),
                diagnostics: String::new(),
                expanded_tokens: 0,
            }
        })
        .collect();
    let backend = gpucc_hal::select_backend();
    let wave = LocalWave::new(&mut inputs, &backend, &clock)?;
    let compiled_tus: Vec<Result<TuOut, String>> = loaded_sources
        .par_iter()
        .enumerate()
        .map(|(tu_idx, (name, src))| -> Result<TuOut, String> {
            if inputs[tu_idx].kind.is_assembly() {
                let as_arch = map_as_arch(ir_arch)?;
                let elf = gpucc_as::assemble(src, as_arch)
                    .map_err(|e| format!("assembly error in `{name}`: {e}"))?;
                return Ok((name.clone(), elf, Vec::new(), 0));
            }
            let local_be = ParallelCpuBackend::with_threads(inner_cpu_threads);
            let tu = &inputs[tu_idx];
            let (mut pipe, asm_module) = if tu.is_cxx {
                let mut pipe = compile_pipeline_for_target(
                    &[(name.as_str(), src.as_str())],
                    ir_arch,
                    &local_be,
                )?
                .into_mir_pipeline();
                let asm = lower_tu_host_asm_module(
                    &mut pipe.split.host,
                    &[],
                    ir_arch,
                    &format!("{name}#{tu_idx}"),
                )?;
                (pipe, asm)
            } else {
                tu.compile_host(
                    wave.lane(tu_idx, tu)?,
                    tu_idx,
                    ir_arch,
                    &fe_opts,
                    &backend,
                    &clock,
                )?
            };
            prune_unreferenced_host_externs(&mut pipe.split.host);

            let has_main = pipe.split.host.funcs.iter().any(|f| f.name == "main");
            let emit_opts = EmitOptions {
                freestanding: want_freestanding && has_main,
                pic,
                gpu_arch: gencodes[0].real_code.clone(),
            };
            let has_cuda =
                !pipe.split.device.funcs.is_empty() || !pipe.split.device.const_vars.is_empty();
            let dev_imgs = if has_cuda {
                build_fatbin_images_for_device_mir(
                    &pipe.split.device,
                    &gencodes,
                    ptxas_bin.map(PtxAssembler::local),
                    rdc,
                )?
            } else {
                Vec::new()
            };
            if has_cuda && !want_freestanding {
                if rdc {
                    let cuda_cfg = CudaAbiConfig {
                        fatbin_wrapper_symbol: DEFAULT_FATBIN_WRAPPER_SYMBOL.to_string(),
                        module_id: deterministic_cuda_module_id(name),
                        rdc: false,
                        embedded_fatbin_bytes: None,
                        global_embedded_wrapper: false,
                        export_constant_shadows: true,
                    };
                    let host_obj = emit_cuda_host_elf_with_asm(
                        &pipe,
                        ir_arch,
                        &cuda_cfg,
                        false,
                        pic,
                        asm_module.as_ref(),
                        &local_be,
                    )?;
                    return Ok((name.clone(), host_obj, dev_imgs, 0));
                }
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
                let host_obj = emit_cuda_host_elf_with_asm(
                    &pipe,
                    ir_arch,
                    &cuda_cfg,
                    false,
                    pic,
                    asm_module.as_ref(),
                    &local_be,
                )?;
                return Ok((name.clone(), host_obj, Vec::new(), embedded));
            }
            let host_obj = if !pipe.split.host.funcs.is_empty()
                || !pipe.split.host.globals.is_empty()
                || !pipe.split.device.const_vars.is_empty()
                || !pipe.split.host.ctors.is_empty()
                || !pipe.split.host.dtors.is_empty()
                || !pipe.split.host.init_array_funcs.is_empty()
                || asm_module.is_some()
            {
                emit_host(&pipe, ir_arch, &emit_opts, asm_module.as_ref(), &local_be)?
            } else {
                Vec::new()
            };
            Ok((name.clone(), host_obj, dev_imgs, 0))
        })
        .collect();

    for res in compiled_tus {
        let (name, host_obj, dev_imgs, embedded) = res?;
        if !host_obj.is_empty() {
            per_tu_obj_bytes.push((format!("{name}.o"), host_obj));
        }
        fatbin_images.extend(dev_imgs);
        embedded_images += embedded;
    }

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
                global_wrapper_symbol: Some(DEFAULT_FATBIN_WRAPPER_SYMBOL.to_string()),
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
    mut assembler: Option<PtxAssembler<'_>>,
    rdc: bool,
) -> Result<Vec<FatbinImage>, String> {
    let mut imgs = Vec::new();
    for spec in gencodes {
        let ptx_text = emit_ptx_module_with_arch(device_mir, &spec.real_code)?;
        let ptx_bytes = ptx_text.into_bytes();
        if spec.emit_cubin
            && let Some(ptxas) = &mut assembler
        {
            let cubin = ptxas.assemble(&ptx_bytes, &spec.real_code, rdc)?;
            imgs.push(FatbinImage::cubin(spec.sm_number, cubin));
        }
        if spec.emit_ptx || assembler.is_none() {
            let (_, ptx_major, ptx_minor) = ptx_version_for_arch(&spec.real_code);
            imgs.push(FatbinImage::ptx(spec.sm_number, ptx_major, ptx_minor, ptx_bytes));
        }
    }
    Ok(imgs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_preprocess_mode_retains_rendered_c_input() {
        let pp = Preprocessor::with_new_cache(Default::default());
        let path = Path::new("scan.c");
        for source in [
            "",
            "#define INC +\nint x = 1+INC 2;\n#pragma pack(pop)\nint y;",
            "const char *s = \"test\"; _Pragma(\"GCC diagnostic push\") int f(void);",
        ] {
            let stream = pp.preprocess_tokens_str(source, path).unwrap();
            let rendered = stream.render_text();
            let mut tu = PreprocessedTuEntry {
                order_idx: 0,
                path: path.to_owned(),
                kind: SourceInputKind::C,
                is_cxx: false,
                standard: gpucc_fe::cir_fe::Standard::Gnu17,
                preproc_target: gpucc_preproc::PreprocTarget::host_linux(),
                digest: ContentDigest128::default(),
                raw_preproc_text: String::new(),
                preproc_tokens: None,
                dep_includes: Vec::new(),
                diagnostics: String::new(),
                expanded_tokens: 0,
            };
            tu.set_input(stream, false);
            assert_eq!(tu.raw_preproc_text.capacity(), 0);
            assert!(tu.preproc_tokens.as_ref().unwrap().macros.is_empty());
            assert_eq!(tu.prescan_chunks().collect::<String>(), rendered);

            let stream = tu.preproc_tokens.take().unwrap();
            tu.set_input(stream, true);
            assert!(tu.preproc_tokens.is_none());
            assert_eq!(tu.raw_preproc_text, rendered);
        }
    }
}
