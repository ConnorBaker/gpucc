//! `gpucc-ir`: Algebraic Columnar Multi-Level IR ("Flat-MLIR") Compiler Prototype.

pub mod algebra;
pub mod c99_ext;
pub mod codegen_aarch64;
pub mod codegen_ptx;
pub mod codegen_x86_64;
pub mod constexpr_eval;
pub mod cuda_abi;
#[path = "cxx/mod.rs"]
pub mod cxx_frontend;
pub mod dyck;
pub mod eh_tables;
pub mod elf_obj;
pub mod expr_ansv;
pub mod hir;
pub mod host_inline_asm;
pub mod itanium_mangle;
pub mod layout_euler;
pub mod lexer;
pub mod liveness;
pub mod mir;
pub mod simd;

use crate::algebra::{ComputeBackend, ParallelCpuBackend, SequentialBackend};
use crate::codegen_aarch64::emit_aarch64_elf_with_asm;
use crate::codegen_ptx::emit_ptx_module_with_arch;
use crate::codegen_x86_64::emit_x86_64_elf_with_asm;
use crate::hir::{FrontendOptions, HirModule};
use crate::mir::{lower_hir_to_mir, split_host_device, MirModule, SplitMirModules};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetArch {
    AArch64,
    X86_64,
    Ptx,
}

impl TargetArch {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "aarch64" | "arm64" => Ok(Self::AArch64),
            "x86_64" | "amd64" => Ok(Self::X86_64),
            "ptx" | "sm_90" | "nvptx64" => Ok(Self::Ptx),
            other => Err(format!(
                "unknown target `{other}` (expected `aarch64`, `x86_64`, or `ptx`)"
            )),
        }
    }

    /// Whether plain `char` is unsigned in this target's C ABI: `true` for AArch64 (AAPCS64, as
    /// `gcc`/`clang` implement on `aarch64-linux`), `false` for x86-64 SysV and for device PTX.
    pub fn plain_char_is_unsigned(self) -> bool {
        matches!(self, Self::AArch64)
    }

    /// Target-ABI language options for the frontend.
    pub fn frontend_options(self) -> FrontendOptions {
        FrontendOptions {
            char_is_unsigned: self.plain_char_is_unsigned(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct EmitOptions {
    pub freestanding: bool,
    pub pic: bool,
    pub gpu_arch: String,
}

impl Default for EmitOptions {
    fn default() -> Self {
        Self {
            freestanding: false,
            pic: false,
            gpu_arch: "sm_90".to_string(),
        }
    }
}

/// Complete lowered IR bundle across HIR, unified MIR, and Host/Device split MIR.
#[derive(Clone, Debug)]
pub struct CompiledPipeline {
    pub hir: HirModule,
    pub mir: MirModule,
    pub split: SplitMirModules,
}

/// Run the full 5-pass algebraic frontend + HIR monomorphizer + MIR SSA optimizer + Host/Device split.
///
/// This target-neutral entry point uses the default language options (signed plain `char`). Use
/// [`compile_pipeline_for_target`] when the IR will be emitted for one specific target so that
/// ABI-dependent C semantics (plain `char` signedness) match that target's system compiler.
pub fn compile_pipeline<B: ComputeBackend>(
    sources: &[(&str, &str)],
    backend: &B,
) -> Result<CompiledPipeline, String> {
    compile_pipeline_with_options(sources, backend, &FrontendOptions::default())
}

/// [`compile_pipeline`] specialised to `target`'s C ABI (e.g. unsigned plain `char` on AArch64).
pub fn compile_pipeline_for_target<B: ComputeBackend>(
    sources: &[(&str, &str)],
    target: TargetArch,
    backend: &B,
) -> Result<CompiledPipeline, String> {
    compile_pipeline_with_options(sources, backend, &target.frontend_options())
}

/// [`compile_pipeline`] with explicit target-ABI language options.
pub fn compile_pipeline_with_options<B: ComputeBackend>(
    sources: &[(&str, &str)],
    backend: &B,
    options: &FrontendOptions,
) -> Result<CompiledPipeline, String> {
    let (use_cxx, prelexed) = cxx_frontend::classify_and_prelex(sources, backend);
    let hir = if use_cxx {
        cxx_frontend::lower_cxx_sources_to_hir_prelexed_with_options(
            sources,
            prelexed.as_deref(),
            backend,
            options,
        )?
    } else {
        let mut h =
            hir::lower_sources_to_hir_prelexed(sources, prelexed.as_deref(), backend, options)?;
        host_inline_asm::repair_hir_c_inline_asm_templates(&mut h, sources, prelexed.as_deref());
        h
    };
    let mir = lower_hir_to_mir(&hir, backend);
    let split = split_host_device(&mir);
    Ok(CompiledPipeline { hir, mir, split })
}

/// Compile one or more `.c`/`.cu` translation units directly to target artifact bytes.
pub fn compile_to_target<B: ComputeBackend>(
    sources: &[(&str, &str)],
    target: TargetArch,
    backend: &B,
) -> Result<Vec<u8>, String> {
    let pipeline = compile_pipeline_for_target(sources, target, backend)?;
    emit_target_artifact_with_backend(&pipeline, target, &EmitOptions::default(), backend)
}

pub fn emit_target_artifact(
    pipeline: &CompiledPipeline,
    target: TargetArch,
) -> Result<Vec<u8>, String> {
    emit_target_artifact_with_options(pipeline, target, &EmitOptions::default())
}

pub fn emit_target_artifact_with_options(
    pipeline: &CompiledPipeline,
    target: TargetArch,
    opts: &EmitOptions,
) -> Result<Vec<u8>, String> {
    emit_target_artifact_with_backend(pipeline, target, opts, &SequentialBackend)
}

pub fn emit_target_artifact_with_backend<B: ComputeBackend>(
    pipeline: &CompiledPipeline,
    target: TargetArch,
    opts: &EmitOptions,
    backend: &B,
) -> Result<Vec<u8>, String> {
    emit_target_artifact_with_asm_and_backend(pipeline, target, opts, None, backend)
}

/// Emit target artifact bytes (`EM_AARCH64` / `EM_X86_64` ELF64 `ET_REL` `.o` or `PTX`), fusing
/// an optional pre-assembled [`gpucc_as::Module`] (or automatically lowering any host inline
/// `asm(...)` statements in `pipeline` when `asm_module` is `None`) in a single ELF64 pass.
pub fn emit_target_artifact_with_asm_and_backend<B: ComputeBackend>(
    pipeline: &CompiledPipeline,
    target: TargetArch,
    opts: &EmitOptions,
    asm_module: Option<&gpucc_as::Module>,
    backend: &B,
) -> Result<Vec<u8>, String> {
    match target {
        TargetArch::AArch64 | TargetArch::X86_64 => {
            if !opts.freestanding
                && (pipeline.hir.has_cuda_launches || !pipeline.hir.constant_vars.is_empty())
            {
                let cfg = cuda_abi::CudaAbiConfig::default();
                return emit_cuda_host_elf_with_asm(
                    pipeline,
                    target,
                    &cfg,
                    false,
                    opts.pic,
                    asm_module,
                    backend,
                );
            }
            let mut scratch = None;
            let (host_mir, eff_asm) = host_inline_asm::ensure_mir_inline_asms_lowered(
                Some(&pipeline.hir),
                &pipeline.split.host,
                asm_module,
                target,
                "gpucc_ir",
                &mut scratch,
            )?;
            if target == TargetArch::AArch64 {
                emit_aarch64_elf_with_asm(host_mir, opts.freestanding, opts.pic, eff_asm, backend)
            } else {
                emit_x86_64_elf_with_asm(host_mir, opts.freestanding, opts.pic, eff_asm, backend)
            }
        }
        TargetArch::Ptx => {
            emit_ptx_module_with_arch(&pipeline.split.device, &opts.gpu_arch)
                .map(|s| s.into_bytes())
        }
    }
}

/// Emit a CUDA-enabled host ELF64 `.o` (`EM_AARCH64` or `EM_X86_64`), fusing any host inline/top
/// [`gpucc_as::Module`] directly into the single-pass ELF64 `ET_REL` `.o` emission.
pub fn emit_cuda_host_elf_with_asm<B: ComputeBackend>(
    pipeline: &CompiledPipeline,
    target: TargetArch,
    cfg: &cuda_abi::CudaAbiConfig,
    freestanding: bool,
    pic: bool,
    asm_module: Option<&gpucc_as::Module>,
    backend: &B,
) -> Result<Vec<u8>, String> {
    let mut host_mir = pipeline.split.host.clone();
    let auto_asm = if asm_module.is_none() && host_inline_asm::has_unlowered_inline_asms(&host_mir)
    {
        host_inline_asm::lower_tu_host_asm_module(
            Some(&pipeline.hir),
            &mut host_mir,
            &[],
            target,
            "gpucc_ir_cuda",
        )?
    } else {
        None
    };
    if !freestanding {
        cuda_abi::synthesize_cuda_host_runtime(
            &pipeline.hir,
            &pipeline.split.device,
            &mut host_mir,
            cfg,
            backend,
        );
    }
    let eff_asm = asm_module.or(auto_asm.as_ref());
    match target {
        TargetArch::AArch64 => {
            emit_aarch64_elf_with_asm(&host_mir, freestanding, pic, eff_asm, backend)
        }
        TargetArch::X86_64 => {
            emit_x86_64_elf_with_asm(&host_mir, freestanding, pic, eff_asm, backend)
        }
        TargetArch::Ptx => {
            Err("`emit_cuda_host_elf_with_asm` expects host target `AArch64` or `X86_64`".to_string())
        }
    }
}

/// Convenience entry point using the default multi-threaded `ParallelCpuBackend`.
pub fn compile_parallel(sources: &[(&str, &str)], target: TargetArch) -> Result<Vec<u8>, String> {
    let backend = ParallelCpuBackend::default();
    compile_to_target(sources, target, &backend)
}
