//! `gpucc-ir`: Algebraic Columnar Multi-Level IR ("Flat-MLIR") Compiler Prototype.

pub mod algebra;
pub mod codegen_aarch64;
pub mod codegen_ptx;
pub mod codegen_x86_64;
pub mod cuda_abi;
pub mod dyck;
pub mod elf_obj;
pub mod expr_ansv;
pub mod hir;
pub mod layout_euler;
pub mod lexer;
pub mod liveness;
pub mod mir;

use crate::algebra::{ComputeBackend, ParallelCpuBackend, SequentialBackend};
use crate::codegen_aarch64::emit_aarch64_elf_parallel;
use crate::codegen_ptx::emit_ptx_module_with_arch;
use crate::codegen_x86_64::emit_x86_64_elf_parallel;
use crate::hir::{lower_sources_to_hir, HirModule};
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
}

#[derive(Clone, Debug)]
pub struct EmitOptions {
    pub freestanding: bool,
    pub gpu_arch: String,
}

impl Default for EmitOptions {
    fn default() -> Self {
        Self {
            freestanding: false,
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
pub fn compile_pipeline<B: ComputeBackend>(
    sources: &[(&str, &str)],
    backend: &B,
) -> Result<CompiledPipeline, String> {
    let hir = lower_sources_to_hir(sources, backend)?;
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
    let pipeline = compile_pipeline(sources, backend)?;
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
    match target {
        TargetArch::AArch64 | TargetArch::X86_64 => {
            if !opts.freestanding
                && (pipeline.hir.has_cuda_launches || !pipeline.hir.constant_vars.is_empty())
            {
                let cfg = cuda_abi::CudaAbiConfig::default();
                return cuda_abi::emit_cuda_host_elf(pipeline, target, &cfg, false, backend);
            }
            if target == TargetArch::AArch64 {
                emit_aarch64_elf_parallel(&pipeline.split.host, opts.freestanding, backend)
            } else {
                emit_x86_64_elf_parallel(&pipeline.split.host, opts.freestanding, backend)
            }
        }
        TargetArch::Ptx => {
            emit_ptx_module_with_arch(&pipeline.split.device, &opts.gpu_arch)
                .map(|s| s.into_bytes())
        }
    }
}

/// Convenience entry point using the default multi-threaded `ParallelCpuBackend`.
pub fn compile_parallel(sources: &[(&str, &str)], target: TargetArch) -> Result<Vec<u8>, String> {
    let backend = ParallelCpuBackend::default();
    compile_to_target(sources, target, &backend)
}
