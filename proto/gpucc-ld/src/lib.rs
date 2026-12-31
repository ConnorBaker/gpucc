//! `gpucc-ld` — Data-Parallel Algebraic ELF64 Static Linker Prototype (`EM_X86_64` & `EM_AARCH64`).
//!
//! Architecture:
//! 1. **Data-Parallel Columnar Ingestion (`ingest`)**: Multi-threaded ELF64 `.o` and GNU `.a`
//!    archive parsing into flat Structure-of-Arrays (SoA) tables.
//! 2. **Algebraic Semilattice Symbol Resolution (`sym_resolve`)**: Strictly associative,
//!    commutative, and idempotent `SymResolution` join-semilattice with segmented reduction
//!    and bulk-synchronous fixed-point `.a` archive extraction.
//! 3. **Parallel Frontier BFS `--gc-sections`, COMDAT & 128-Bit Merkle ICF (`gc_icf`)**:
//!    `GRP_COMDAT` group deduplication, reachability pruning preserving `.nv_fatbin`/`.gpu_ptx`,
//!    `SHF_MERGE | SHF_STRINGS` string literal deduplication, and multi-round 128-bit Merkle ICF.
//! 4. **Exclusive Prefix-Sum Layout & Parallel Relocation Scatter (`layout`, `reloc`, `emit`)**:
//!    Power-of-two `AlignAffine` monoid prefix scan, `.got` slot allocation, non-executable
//!    `PT_GNU_STACK`, and zero-`unsafe` parallel `split_at_mut` relocation scatter.

#![deny(unsafe_code)]

pub mod elf;
pub mod emit;
pub mod gc_icf;
pub mod ingest;
pub mod layout;
pub mod mmap_io;
pub mod reloc;
pub mod sym_resolve;

use std::fs;
use std::path::Path;
use std::time::Instant;

pub use elf::{Arch, LinkError};
pub use gc_icf::IcfMode;
pub use ingest::{MappedInput, RawInput};
pub use layout::{exclusive_scan_align, AlignAffine};
pub use mmap_io::{MappedBytes, SealedMemfd, MMAP_MIN_FILE_SIZE, REQUIRED_IMMUTABLE_SEALS};
pub use sym_resolve::{segmented_reduce_candidates, DefInfo, SymCandidate, SymResolution};

pub const DEFAULT_BASE_ADDR: u64 = 0x0040_0000;
pub const DEFAULT_ENTRY_SYMBOL: &str = "_start";

#[derive(Debug, Clone)]
pub struct LinkerConfig {
    pub entry_symbol: String,
    pub base_addr: u64,
    pub gc_sections: bool,
    pub icf: IcfMode,
    pub merge_strings: bool,
}

impl Default for LinkerConfig {
    fn default() -> Self {
        Self {
            entry_symbol: DEFAULT_ENTRY_SYMBOL.to_string(),
            base_addr: DEFAULT_BASE_ADDR,
            gc_sections: false,
            icf: IcfMode::None,
            merge_strings: true,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct LinkStats {
    pub arch_name: &'static str,
    pub active_objects: usize,
    pub total_input_sections: usize,
    pub total_input_symbols: usize,
    pub total_input_relocs: usize,
    pub archive_rounds: usize,
    pub extracted_archive_members: usize,
    pub discarded_comdat_groups: usize,
    pub gc_bfs_rounds: usize,
    pub gc_dead_sections_removed: usize,
    pub strings_deduplicated: usize,
    pub icf_merkle_rounds: usize,
    pub icf_folded_sections: usize,
    pub got_entries: usize,
    pub output_sections: usize,
    pub output_bytes: usize,
    pub ingest_us: u64,
    pub resolve_us: u64,
    pub gc_icf_us: u64,
    pub layout_emit_us: u64,
}

#[derive(Debug)]
pub struct LinkOutput {
    pub bytes: Vec<u8>,
    pub entry_vma: u64,
    pub stats: LinkStats,
}

/// Link zero-copy `MappedInput`s (`mmap` files, `SealedMemfd`s, or small buffers) into a static `ET_EXEC` ELF64 executable.
pub fn link_mapped_inputs(
    inputs: &[MappedInput],
    config: &LinkerConfig,
) -> Result<LinkOutput, LinkError> {
    let t0 = Instant::now();
    let mut store = ingest::ingest_mapped_inputs(inputs)?;
    let t1 = Instant::now();

    let global_syms = sym_resolve::resolve_symbols_to_fixed_point(&mut store, &config.entry_symbol)?;
    let t2 = Instant::now();

    let gc = gc_icf::run_gc_sections(&store, &global_syms, &config.entry_symbol, config.gc_sections);
    let merged_strings = gc_icf::build_merged_string_pool(
        &store,
        &global_syms,
        &gc.live_secs,
        config.merge_strings,
    );
    let icf = gc_icf::run_merkle_icf(
        &store,
        &global_syms,
        &gc.live_secs,
        &merged_strings,
        &config.entry_symbol,
        config.icf,
    );
    let t3 = Instant::now();

    let layout = layout::build_layout(
        &store,
        &global_syms,
        &gc,
        &merged_strings,
        &icf,
        config.base_addr,
        &config.entry_symbol,
    )?;
    let bytes = emit::emit_executable(&store, &global_syms, &gc, &merged_strings, &layout)?;
    let t4 = Instant::now();

    let stats = LinkStats {
        arch_name: layout.arch.name(),
        active_objects: store.objs.active.iter().filter(|&&a| a).count(),
        total_input_sections: store.secs.len(),
        total_input_symbols: store.syms.len(),
        total_input_relocs: store.relocs.len(),
        archive_rounds: global_syms.archive_rounds,
        extracted_archive_members: global_syms.extracted_archive_members,
        discarded_comdat_groups: global_syms.discarded_comdat_groups,
        gc_bfs_rounds: gc.bfs_rounds,
        gc_dead_sections_removed: gc.dead_sections_removed,
        strings_deduplicated: merged_strings.strings_deduplicated,
        icf_merkle_rounds: icf.merkle_rounds,
        icf_folded_sections: icf.folded_sections,
        got_entries: layout.got_entries.len(),
        output_sections: layout.output_sections.len(),
        output_bytes: bytes.len(),
        ingest_us: (t1 - t0).as_micros() as u64,
        resolve_us: (t2 - t1).as_micros() as u64,
        gc_icf_us: (t3 - t2).as_micros() as u64,
        layout_emit_us: (t4 - t3).as_micros() as u64,
    };

    Ok(LinkOutput {
        bytes,
        entry_vma: layout.entry_vma,
        stats,
    })
}

/// Link in-memory `.o` / `.a` buffers into a static `ET_EXEC` ELF64 executable.
pub fn link_raw_inputs(
    inputs: &[RawInput],
    config: &LinkerConfig,
) -> Result<LinkOutput, LinkError> {
    let mapped: Vec<MappedInput> = inputs
        .iter()
        .map(|inp| MappedInput::from_vec(inp.name.clone(), inp.bytes.clone()))
        .collect();
    link_mapped_inputs(&mapped, config)
}

/// Link kernel-verified immutable `SealedMemfd` `.o` / `.a` buffers directly with zero copies.
pub fn link_sealed_memfds(
    inputs: &[(impl AsRef<str>, &SealedMemfd)],
    config: &LinkerConfig,
) -> Result<LinkOutput, LinkError> {
    let mapped: Vec<MappedInput> = inputs
        .iter()
        .map(|(name, memfd)| MappedInput::from_sealed_memfd(name.as_ref(), memfd))
        .collect();
    link_mapped_inputs(&mapped, config)
}

/// Map `.o` and `.a` files from disk in parallel via zero-copy `mmap`, link them, and write `out_path`.
pub fn link_files(
    input_paths: &[impl AsRef<Path>],
    out_path: impl AsRef<Path>,
    config: &LinkerConfig,
) -> Result<LinkStats, LinkError> {
    let mapped_inputs = ingest::map_inputs_parallel(input_paths)?;
    let linked = link_mapped_inputs(&mapped_inputs, config)?;
    let out_ref = out_path.as_ref();
    fs::write(out_ref, &linked.bytes)
        .map_err(|e| LinkError::Io(out_ref.to_string_lossy().into_owned(), e))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::metadata(out_ref) {
            let mut perms = meta.permissions();
            perms.set_mode(0o755);
            let _ = fs::set_permissions(out_ref, perms);
        }
    }

    Ok(linked.stats)
}
