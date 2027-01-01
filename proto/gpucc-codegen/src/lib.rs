#![forbid(unsafe_code)]
//! `gpucc-codegen` — Shared `#![forbid(unsafe_code)]`, target-parameterized backend infrastructure
//! across `AArch64` (AAPCS64), `x86_64` (System V AMD64), `NVPTX` (`ptx64`), Vulkan SPIR-V 1.6,
//! and `RISC-V` (`RV64GC`).
//!
//! Emits host ELF64 objects, CUDA host registration code and device PTX from [`gpucc_ir`].
//!
//! Shared backend subsystems:
//! 1. [`isa`] — Declarative [`isa::TargetIsa`] trait and exact ABI/register/DWARF descriptors
//!    ([`isa::AArch64Isa`], [`isa::X86_64Isa`], [`isa::NvptxIsa`], [`isa::Spirv16Isa`], [`isa::Riscv64Isa`]), including AAPCS64's
//!    64-bit `d8..d15` vs 128-bit `q8..q15` callee-saved distinction and dedicated scratch pools.
//! 2. [`regalloc`] — Target-parameterized `(Gen, Kill)` dataflow liveness analyzer, linear-scan
//!    register allocator, `EhPad`-unwind-safe placement engine, and unified stack-frame & DWARF
//!    `.eh_frame` FDE planner ([`regalloc::FramePlan`]).
//! 3. [`rewrite`] — Cranelift *ISLE*-inspired terminating algebraic term-rewriting peephole,
//!    [`rewrite::KnownBits`] abstract-domain simplifier, strength-reduction pass, copy-chain compressor, and
//!    target-aware [`rewrite::AddrMode`] addressing-mode combiner.
//! 4. [`parallel`] — Deterministic `rayon` per-function parallel codegen scheduler with
//!    lowest-function-index error isolation and declaration-ordered `.text`, `.eh_frame`,
//!    `.gcc_except_table`, and relocation assembly.
//! 5. [`dataflow`] — Closed-semiring path summaries for whole-CFG [`dataflow::rewrite_cfg`].
//! 6. [`spirv16`] — Structured Vulkan 1.4 compute kernels with 64-bit device addresses.

pub mod codegen_aarch64;
pub mod codegen_ptx;
pub mod codegen_x86_64;
pub mod dataflow;
pub mod eh_tables;
pub mod elf_obj;
pub mod host_inline_asm;
pub mod isa;
pub mod parallel;
pub mod regalloc;
pub mod rewrite;
pub mod spirv16;

use gpucc_algebra::{ComputeBackend, ParallelCpuBackend, SequentialBackend};
use gpucc_ir::{CompiledPipeline, TargetArch, compile_pipeline_for_target, cuda_abi};

use crate::codegen_aarch64::emit_aarch64_elf_with_asm;
use crate::codegen_ptx::emit_ptx_module_with_arch;
use crate::codegen_x86_64::emit_x86_64_elf_with_asm;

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
                    pipeline, target, &cfg, false, opts.pic, asm_module, backend,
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
        TargetArch::Ptx => emit_ptx_module_with_arch(&pipeline.split.device, &opts.gpu_arch)
            .map(|s| s.into_bytes()),
    }
}

/// Emit a complete CUDA-enabled host ELF64 `.o` (`EM_AARCH64` or `EM_X86_64`) from `pipeline`
/// with explicit `CudaAbiConfig` (supporting single-`.o` embedded fatbin, external fatbin `.o`,
/// and `-fgpu-rdc` separate compilation).
pub fn emit_cuda_host_elf<B: ComputeBackend>(
    pipeline: &CompiledPipeline,
    target: TargetArch,
    cfg: &cuda_abi::CudaAbiConfig,
    freestanding: bool,
    backend: &B,
) -> Result<Vec<u8>, String> {
    emit_cuda_host_elf_with_pic(pipeline, target, cfg, freestanding, false, backend)
}

/// [`emit_cuda_host_elf`] with explicit `-fPIC` (`GOT`-relative global / function addresses).
pub fn emit_cuda_host_elf_with_pic<B: ComputeBackend>(
    pipeline: &CompiledPipeline,
    target: TargetArch,
    cfg: &cuda_abi::CudaAbiConfig,
    freestanding: bool,
    pic: bool,
    backend: &B,
) -> Result<Vec<u8>, String> {
    emit_cuda_host_elf_with_asm(pipeline, target, cfg, freestanding, pic, None, backend)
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
        TargetArch::Ptx => Err(
            "`emit_cuda_host_elf_with_asm` expects host target `AArch64` or `X86_64`".to_string(),
        ),
    }
}

/// Convenience entry point using the default multi-threaded `ParallelCpuBackend`.
pub fn compile_parallel(sources: &[(&str, &str)], target: TargetArch) -> Result<Vec<u8>, String> {
    let backend = ParallelCpuBackend::default();
    compile_to_target(sources, target, &backend)
}
