//! Deterministic `rayon` intra-TU parallel per-function codegen scheduler and declaration-ordered
//! `.text`, `.eh_frame`, `.gcc_except_table`, and relocation assembler.
//!
//! ### Determinism Guarantees
//! 1. **Lowest-Index Error Isolation**: If one or more functions fail during parallel compilation,
//!    [`compile_functions_parallel`] deterministically reports the error from the **lowest**
//!    declaration index `0..funcs.len()` regardless of thread count (`RAYON_NUM_THREADS=1` vs `8`)
//!    or OS scheduling order, while skipping not-yet-started higher-indexed functions!
//! 2. **Bit-for-Bit Identical Output Assembly**: Per-function machine code, text relocations,
//!    DWARF `.eh_frame` CIE/FDEs, `.gcc_except_table` LSDAs, and deduplicated `DW.ref.*` indirect
//!    slots are assembled strictly in input declaration order with zero hash-map iteration leakage.

use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};

use gpucc_algebra::align_up_u64;
use gpucc_ehframe::{
    CallSite, EhFrameBuilder, EhFrameSection, FrameUnwindPlan, GccExceptTable,
    GccExceptTableBuilder, Handler, IndirectSlot, LsdaBuilder, SymbolRef,
};
use rayon::prelude::*;
use rustc_hash::FxHashSet;

use crate::isa::{IsaId, TargetIsa};
use crate::spirv16::{SpirvKernel, emit_spirv16};

/// Default Itanium C++ ABI personality routine symbol.
pub const DEFAULT_CXX_PERSONALITY: &str = "__gxx_personality_v0";
const EXCEPT_TABLE_SECTION: &str = ".gcc_except_table";

/// Error produced by parallel function compilation, tagged with its deterministic lowest
/// failing declaration index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParallelCodegenError<E> {
    pub func_index: usize,
    pub error: E,
}

impl<E: fmt::Display> fmt::Display for ParallelCodegenError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "function[{}] codegen failed: {}",
            self.func_index, self.error
        )
    }
}

impl<E: fmt::Debug + fmt::Display> std::error::Error for ParallelCodegenError<E> {}

/// Relocation target symbol or section reference.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum RelocSymbol {
    /// Named global or external symbol.
    Symbol(String),
    /// Per-function text section `.text.<name>`.
    FuncSection(String),
    /// Named ELF section (e.g. `.rodata`, `.gcc_except_table`).
    Section(String),
}

/// Machine-code relocation emitted for a function's text section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledReloc {
    /// Byte offset from the start of the containing `.text` buffer.
    pub offset: u64,
    /// Architecture ELF relocation type (`R_AARCH64_*`, `R_X86_64_*`, `R_RISCV_*`).
    pub r_type: u32,
    pub target: RelocSymbol,
    pub addend: i64,
}

/// Per-function DWARF `.eh_frame` FDE + Itanium `.gcc_except_table` LSDA metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FunctionUnwindArtifact {
    pub plan: FrameUnwindPlan,
    pub call_sites: Vec<CallSite>,
    /// `(filter_id, type_info_symbol)` catch clauses (`None` represents `catch (...)`).
    pub catch_types: Vec<(u32, Option<String>)>,
}

/// Emitted machine-code and unwind artifact for a single compiled function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledFunction {
    pub name: String,
    /// Required function entry alignment in bytes (power of two, e.g. `4` on AArch64, `16` on x86-64).
    pub align: u32,
    pub code: Vec<u8>,
    pub relocs: Vec<CompiledReloc>,
    pub unwind: Option<FunctionUnwindArtifact>,
}

/// Deterministically assembled translation-unit codegen output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssembledModuleCodegen {
    /// Compiled function artifacts in exact declaration order `0..funcs.len()`.
    pub functions: Vec<CompiledFunction>,
    /// Concatenated `.text` bytes padded with architectural NOPs between aligned functions.
    pub combined_text: Vec<u8>,
    /// Start byte offset of each function `i` inside `combined_text`.
    pub func_text_offsets: Vec<u64>,
    /// All function relocations in declaration order with `offset` rebased into `combined_text`.
    pub combined_text_relocs: Vec<CompiledReloc>,
    /// Deterministically ordered `.eh_frame` section (`CIE` + one `FDE` per function with `unwind`).
    pub eh_frame: Option<EhFrameSection>,
    /// Deterministically ordered `.gcc_except_table` LSDAs (present iff at least one call site has a landing pad).
    pub gcc_except_table: Option<GccExceptTable>,
    /// Deduplicated `DW.ref.*` indirect slots in deterministic first-seen declaration order.
    pub indirect_slots: Vec<IndirectSlot>,
}

enum SlotOutcome<T, E> {
    Ok(T),
    Err(E),
    SkippedAfterEarlierError,
}

/// Compile a slice of independent functions `&[F]` in parallel on the active `rayon` thread pool.
///
/// Preserves exact input declaration order `0..funcs.len()` on success, and deterministically
/// returns the lowest-indexed [`ParallelCodegenError`] on failure regardless of worker thread count.
pub fn compile_functions_parallel<F, T, E, C>(
    funcs: &[F],
    compile_fn: C,
) -> Result<Vec<T>, ParallelCodegenError<E>>
where
    F: Sync,
    T: Send,
    E: Send,
    C: Fn(usize, &F) -> Result<T, E> + Sync,
{
    match funcs {
        [] => return Ok(Vec::new()),
        [func] => {
            return compile_fn(0, func)
                .map(|artifact| vec![artifact])
                .map_err(|error| ParallelCodegenError { func_index: 0, error });
        }
        _ => {}
    }

    let min_err_idx = AtomicUsize::new(usize::MAX);

    let outcomes: Vec<SlotOutcome<T, E>> = funcs
        .par_iter()
        .enumerate()
        .map(|(idx, func)| {
            // Soundness proof: if `min_err_idx < idx`, a strictly lower-indexed function `j < idx`
            // has ALREADY failed, so `idx` can never be the minimum failing index!
            if idx > min_err_idx.load(Ordering::Relaxed) {
                return SlotOutcome::SkippedAfterEarlierError;
            }
            match compile_fn(idx, func) {
                Ok(artifact) => SlotOutcome::Ok(artifact),
                Err(err) => {
                    min_err_idx.fetch_min(idx, Ordering::Relaxed);
                    SlotOutcome::Err(err)
                }
            }
        })
        .collect();

    let mut ordered = Vec::with_capacity(funcs.len());
    for (idx, outcome) in outcomes.into_iter().enumerate() {
        match outcome {
            SlotOutcome::Ok(val) => ordered.push(val),
            SlotOutcome::Err(error) => {
                return Err(ParallelCodegenError {
                    func_index: idx,
                    error,
                });
            }
            SlotOutcome::SkippedAfterEarlierError => {
                unreachable!(
                    "function[{idx}] was skipped only when a lower index < {idx} recorded Err, which must have returned earlier in 0..n scan"
                );
            }
        }
    }

    Ok(ordered)
}

/// Compile `&[F]` inside an isolated `rayon` thread pool of `num_threads` workers (`>= 1`).
///
/// Useful both for explicit `-jN` compiler flags and for deterministic multi-thread vs 1-thread
/// differential equivalence verification within a single process.
pub fn compile_functions_with_threads<F, T, E, C>(
    num_threads: usize,
    funcs: &[F],
    compile_fn: C,
) -> Result<Vec<T>, ParallelCodegenError<E>>
where
    F: Sync,
    T: Send,
    E: Send + From<String>,
    C: Fn(usize, &F) -> Result<T, E> + Sync,
{
    let workers = num_threads.max(1);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .map_err(|e| ParallelCodegenError {
            func_index: 0,
            error: E::from(format!("failed to build rayon thread pool ({workers} threads): {e}")),
        })?;
    let compile_ref = &compile_fn;
    pool.install(|| compile_functions_parallel(funcs, compile_ref))
}

/// Compile `&[F]` in parallel on the active `rayon` pool and deterministically assemble `.text`,
/// `.eh_frame`, `.gcc_except_table`, and relocations in declaration order.
pub fn compile_and_assemble_module<F, C>(
    isa: &dyn TargetIsa,
    personality_symbol: Option<&str>,
    funcs: &[F],
    compile_fn: C,
) -> Result<AssembledModuleCodegen, ParallelCodegenError<String>>
where
    F: Sync,
    C: Fn(usize, &F) -> Result<CompiledFunction, String> + Sync,
{
    let compiled = compile_functions_parallel(funcs, compile_fn)?;
    assemble_module_artifacts(isa, personality_symbol, compiled)
}

/// Compile `&[F]` in an isolated `num_threads` `rayon` pool and deterministically assemble the TU.
pub fn compile_and_assemble_module_with_threads<F, C>(
    num_threads: usize,
    isa: &dyn TargetIsa,
    personality_symbol: Option<&str>,
    funcs: &[F],
    compile_fn: C,
) -> Result<AssembledModuleCodegen, ParallelCodegenError<String>>
where
    F: Sync,
    C: Fn(usize, &F) -> Result<CompiledFunction, String> + Sync,
{
    let compiled = compile_functions_with_threads(num_threads, funcs, compile_fn)?;
    assemble_module_artifacts(isa, personality_symbol, compiled)
}

/// Deterministically assemble already-compiled per-function artifacts into combined `.text`,
/// `.eh_frame` CIE/FDEs, `.gcc_except_table` LSDAs, and `DW.ref.*` indirect slots.
pub fn assemble_module_artifacts(
    isa: &dyn TargetIsa,
    personality_symbol: Option<&str>,
    functions: Vec<CompiledFunction>,
) -> Result<AssembledModuleCodegen, ParallelCodegenError<String>> {
    if isa.isa_id() == IsaId::Spirv16 {
        return Err(ParallelCodegenError {
            func_index: 0,
            error: "SPIR-V modules have independent ID spaces; use compile_spirv_kernels".into(),
        });
    }
    let total_code_est: usize = functions.iter().map(|f| f.code.len() + 16).sum();
    let total_reloc_est: usize = functions.iter().map(|f| f.relocs.len()).sum();

    let mut combined_text = Vec::with_capacity(total_code_est);
    let mut func_text_offsets = Vec::with_capacity(functions.len());
    let mut combined_text_relocs = Vec::with_capacity(total_reloc_est);

    for (idx, func) in functions.iter().enumerate() {
        let align = func.align.max(1);
        if !align.is_power_of_two() {
            return Err(ParallelCodegenError {
                func_index: idx,
                error: format!(
                    "function `{}` alignment {} is not a power of two",
                    func.name, func.align
                ),
            });
        }
        let cur = combined_text.len() as u64;
        let aligned = align_up_u64(cur, u64::from(align));
        let pad_bytes = (aligned - cur) as usize;
        if pad_bytes > 0 {
            append_arch_nop_padding(&mut combined_text, isa.isa_id(), pad_bytes);
        }
        let base_off = combined_text.len() as u64;
        func_text_offsets.push(base_off);
        combined_text.extend_from_slice(&func.code);

        for rel in &func.relocs {
            combined_text_relocs.push(CompiledReloc {
                offset: base_off + rel.offset,
                r_type: rel.r_type,
                target: rel.target.clone(),
                addend: rel.addend,
            });
        }
    }

    let mut eh_frame = None;
    let mut gcc_except_table = None;
    let mut indirect_slots: Vec<IndirectSlot> = Vec::new();

    if let Some(arch) = isa.eh_arch() {
        let any_unwind = functions.iter().any(|f| f.unwind.is_some());
        if any_unwind {
            let personality = personality_symbol.unwrap_or(DEFAULT_CXX_PERSONALITY);
            let mut frames = EhFrameBuilder::new(arch);
            let mut except_table = GccExceptTableBuilder::new();
            let mut has_any_lsda = false;

            for (idx, func) in functions.iter().enumerate() {
                let Some(uw) = &func.unwind else {
                    continue;
                };
                let mut plan = uw.plan.clone();
                let has_landing_pad = uw.call_sites.iter().any(|site| site.landing_pad != 0);
                if has_landing_pad {
                    let mut lsda = LsdaBuilder::new(arch);
                    for (filter, ty) in &uw.catch_types {
                        let handler = match ty {
                            Some(sym) => Handler::Catch(sym.clone()),
                            None => Handler::CatchAll,
                        };
                        lsda.declare_type_at(*filter, handler).map_err(|e| {
                            ParallelCodegenError {
                                func_index: idx,
                                error: format!("exception type table of `{}`: {e}", func.name),
                            }
                        })?;
                    }
                    for site in &uw.call_sites {
                        lsda.call_site(site.clone());
                    }
                    let built = lsda.build().map_err(|e| ParallelCodegenError {
                        func_index: idx,
                        error: format!("LSDA of `{}`: {e}", func.name),
                    })?;
                    let lsda_off = except_table.add(&built);
                    if plan.personality.is_none() {
                        plan.personality = Some(personality.to_string());
                    }
                    plan.lsda = Some(SymbolRef::new(EXCEPT_TABLE_SECTION, lsda_off as i64));
                    has_any_lsda = true;
                }
                frames
                    .add_function(&plan)
                    .map_err(|e| ParallelCodegenError {
                        func_index: idx,
                        error: format!("unwind FDE of `{}`: {e}", func.name),
                    })?;
            }

            let built_frames = frames.finish(false);
            let built_table = except_table.finish();

            let mut seen_slot_syms: FxHashSet<String> = FxHashSet::default();
            for slot in built_table
                .type_slots
                .iter()
                .chain(built_frames.personality_slots.iter())
            {
                if seen_slot_syms.insert(slot.symbol.clone()) {
                    indirect_slots.push(slot.clone());
                }
            }

            if has_any_lsda {
                gcc_except_table = Some(built_table);
            }
            eh_frame = Some(built_frames);
        }
    }

    Ok(AssembledModuleCodegen {
        functions,
        combined_text,
        func_text_offsets,
        combined_text_relocs,
        eh_frame,
        gcc_except_table,
        indirect_slots,
    })
}

fn append_arch_nop_padding(buf: &mut Vec<u8>, isa_id: IsaId, mut pad_bytes: usize) {
    match isa_id {
        IsaId::AArch64 => {
            let misalign = buf.len() % 4;
            if misalign != 0 {
                let z = (4 - misalign).min(pad_bytes);
                buf.resize(buf.len() + z, 0);
                pad_bytes -= z;
            }
            // AArch64 `nop` (`0xD503_201F`, little-endian) for 4-byte-aligned multiples.
            const AARCH64_NOP: [u8; 4] = 0xD503_201Fu32.to_le_bytes();
            while pad_bytes >= 4 {
                buf.extend_from_slice(&AARCH64_NOP);
                pad_bytes -= 4;
            }
            buf.resize(buf.len() + pad_bytes, 0);
        }
        IsaId::X86_64 => {
            buf.resize(buf.len() + pad_bytes, 0x90); // 1-byte `nop`
        }
        IsaId::Riscv64 => {
            let misalign = buf.len() % 4;
            if misalign != 0 {
                let z = (4 - misalign).min(pad_bytes);
                buf.resize(buf.len() + z, 0);
                pad_bytes -= z;
            }
            // RV64I `addi x0, x0, 0` (`0x0000_0013`, little-endian).
            const RISCV_NOP: [u8; 4] = 0x0000_0013u32.to_le_bytes();
            while pad_bytes >= 4 {
                buf.extend_from_slice(&RISCV_NOP);
                pad_bytes -= 4;
            }
            buf.resize(buf.len() + pad_bytes, 0);
        }
        IsaId::Spirv16 => unreachable!("SPIR-V has no native .text section"),
        IsaId::Nvptx64 => {
            buf.resize(buf.len() + pad_bytes, 0);
        }
    }
}

/// Emit one self-contained Vulkan module per kernel, in declaration order.
/// Each emitter owns a fresh ID space; modules are never concatenated as text.
pub fn compile_spirv_kernels(
    kernels: &[SpirvKernel],
) -> Result<Vec<Vec<u32>>, ParallelCodegenError<String>> {
    compile_functions_parallel(kernels, |_, kernel| emit_spirv16(kernel))
}

/// As [`compile_spirv_kernels`], using an isolated Rayon pool.
pub fn compile_spirv_kernels_with_threads(
    num_threads: usize,
    kernels: &[SpirvKernel],
) -> Result<Vec<Vec<u32>>, ParallelCodegenError<String>> {
    compile_functions_with_threads(num_threads, kernels, |_, kernel| emit_spirv16(kernel))
}
