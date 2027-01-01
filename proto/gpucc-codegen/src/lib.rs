#![forbid(unsafe_code)]
//! `gpucc-codegen` — Shared `#![forbid(unsafe_code)]`, target-parameterized backend infrastructure
//! across `AArch64` (AAPCS64), `x86_64` (System V AMD64), `NVPTX` (`ptx64`), Vulkan SPIR-V 1.6,
//! and `RISC-V` (`RV64GC`).
//!
//! Shared backend subsystems:
//! 1. [`isa`] — Declarative [`TargetIsa`] trait and exact ABI/register/DWARF descriptors
//!    ([`AArch64Isa`], [`X86_64Isa`], [`NvptxIsa`], [`Spirv16Isa`], [`Riscv64Isa`]), including AAPCS64's
//!    64-bit `d8..d15` vs 128-bit `q8..q15` callee-saved distinction and dedicated scratch pools.
//! 2. [`regalloc`] — Target-parameterized `(Gen, Kill)` dataflow liveness analyzer, linear-scan
//!    register allocator, `EhPad`-unwind-safe placement engine, and unified stack-frame & DWARF
//!    `.eh_frame` FDE planner ([`FramePlan`]).
//! 3. [`rewrite`] — Cranelift *ISLE*-inspired terminating algebraic term-rewriting peephole,
//!    [`KnownBits`] abstract-domain simplifier, strength-reduction pass, copy-chain compressor, and
//!    target-aware [`AddrMode`] addressing-mode combiner.
//! 4. [`parallel`] — Deterministic `rayon` per-function parallel codegen scheduler with
//!    lowest-function-index error isolation and declaration-ordered `.text`, `.eh_frame`,
//!    `.gcc_except_table`, and relocation assembly.
//! 5. [`dataflow`] — Closed-semiring path summaries for whole-CFG [`rewrite_cfg`].
//! 6. [`spirv16`] — Structured Vulkan 1.4 compute kernels with 64-bit device addresses.

pub mod dataflow;
pub mod isa;
pub mod parallel;
pub mod regalloc;
pub mod rewrite;
pub mod spirv16;

pub use dataflow::{
    BlockFacts, CfgDataflow, CfgRewriteResult, RewriteBlock, RewriteTerminator, ValueSummary,
    analyze_cfg, rewrite_cfg,
};
pub use isa::{
    AARCH64_ISA, AArch64Isa, FrameModel, IsaId, IsaKind, NVPTX_ISA, NvptxIsa, PhysReg, RISCV64_ISA,
    RegClass, Riscv64Isa, SPIRV16_ISA, Spirv16Isa, TargetIsa, VRegKind, X86_64_ISA, X86_64Isa,
    aarch64_reg, riscv64_reg, x86_64_reg,
};
pub use parallel::{
    AssembledModuleCodegen, CompiledFunction, CompiledReloc, FunctionUnwindArtifact,
    ParallelCodegenError, RelocSymbol, assemble_module_artifacts, compile_and_assemble_module,
    compile_and_assemble_module_with_threads, compile_functions_parallel,
    compile_functions_with_threads, compile_spirv_kernels, compile_spirv_kernels_with_threads,
};
pub use regalloc::{
    CfgBlock, EhPadPolicy, FramePlan, FrameRequest, FrameSlotOffset, InstLivenessSpec,
    LiveInterval, LivenessAnalysis, PhysLoc, RegAllocPlan, SavedRegSlot, StackSlotSpec,
    VariadicSaveArea, allocate_registers, allocate_registers_with_policy, analyze_cfg_liveness,
    analyze_cfg_liveness_with_backend, plan_stack_frame,
};
pub use rewrite::{
    AddrMode, IntWidth, KnownBits, RewriteInst, RewriteOp, RewriteResult, RewriteStats,
    combine_addr_mode, eval_addr_mode, eval_program, rewrite_function,
};
pub use spirv16::{SpirvKernel, emit_spirv16};
