//! `gpucc-ld` — Data-Parallel Algebraic ELF64 Static & Dynamic Linker (`EM_X86_64` & `EM_AARCH64`).
//!
//! Architecture:
//! 1. **Data-Parallel Columnar Ingestion (`ingest`, `dynlink`)**: Multi-threaded ELF64 `.o`,
//!    GNU `.a` archive, `ET_DYN` `.so` shared library, and GNU `ld` ASCII linker script
//!    (`GROUP`, `INPUT`, `AS_NEEDED`) parsing into flat Structure-of-Arrays (SoA) tables.
//! 2. **Algebraic Semilattice Symbol Resolution (`sym_resolve`)**: Strictly associative,
//!    commutative, and idempotent `SymResolution` join-semilattice (`StrongDef`, `CommonDef`,
//!    `WeakDef`, `SharedDef`, `LazyArchiveMember`, `Undefined`, `WeakUndefined`) with sharded
//!    `.a` demand tracking, followed by resident Vulkan name interning and reduction.
//! 3. **Parallel Frontier BFS `--gc-sections`, COMDAT & 128-Bit Merkle ICF (`gc_icf`)**:
//!    `GRP_COMDAT` group deduplication, reachability pruning preserving `.init_array`/`.fini_array`
//!    and `.nv_fatbin`/`.gpu_ptx`, `SHF_MERGE | SHF_STRINGS` string literal deduplication, and
//!    multi-round 128-bit Merkle ICF.
//! 4. **Exclusive Prefix-Sum Layout, Dynamic ELF64 / TLS / Veneers & Parallel Scatter (`layout`, `reloc`, `emit`)**:
//!    Power-of-two `AffineAlign` monoid prefix scan, parallel radix-bucketed `.gnu.hash`,
//!    `.plt`/`.got.plt`/`.got`/`.rela.dyn`/`.rela.plt`, `PT_TLS` (`.tdata` + `.tbss`), post-`.bss`
//!    `.nv_fatbin` high-VMA segment, AArch64 `> 128 MiB` range-extension veneers, non-executable
//!    `PT_GNU_STACK = PF_R | PF_W`, and fused Vulkan section scatter + ELF64 RELA patching (bit-exact CPU fallback).

#![deny(unsafe_code)]

pub mod build_id;
pub mod demangle;
pub mod dynlink;
pub mod elf;
pub mod emit;
pub mod gc_icf;
pub mod ingest;
pub mod layout;
pub mod map_file;
pub mod mmap_io;
pub mod reloc;
pub mod sym_resolve;
pub mod version_script;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use rustc_hash::FxHashSet;

pub use build_id::BuildIdStyle;
pub use dynlink::{gnu_hash, resolve_library_in_dirs};
pub use elf::{Arch, LinkError, OutputKind, SymbolicMode, UnresolvedSymbolsPolicy};
pub use gc_icf::IcfMode;
pub use gpucc_algebra::AffineAlign;
use gpucc_hal::{HybridBackend, MemoryTransportPolicy, SelectionEnv};
pub use ingest::{IngestOptions, InputSpec, MappedInput, RawInput};
pub use layout::LayoutOptions;
pub use mmap_io::{MappedBytes, SealedMemfd, MMAP_MIN_FILE_SIZE, REQUIRED_IMMUTABLE_SEALS};
pub use sym_resolve::{
    segmented_reduce_candidates, DefInfo, SharedDefInfo, SymCandidate, SymResolution,
};
pub use version_script::{
    elf_hash, glob_match, is_archive_excluded, parse_retain_symbols_file,
    parse_symbol_ordering_file, push_exclude_libs, split_versioned_name, DynamicList, VersionNode, VersionPattern, VersionScript, VersionVerdict,
};

pub const DEFAULT_BASE_ADDR: u64 = 0x0040_0000;
pub const DEFAULT_ENTRY_SYMBOL: &str = "_start";
pub const DEFAULT_VENEER_RANGE_BYTES: u64 = 0x0800_0000; // 128 MiB

#[derive(Debug, Clone)]
pub struct LinkerConfig {
    pub output_kind: OutputKind,
    pub entry_symbol: String,
    /// `-init <sym>`: override `DT_INIT` symbol (default `None` uses `_init` when `.init` exists).
    pub init_symbol: Option<String>,
    /// `-fini <sym>`: override `DT_FINI` symbol (default `None` uses `_fini` when `.fini` exists).
    pub fini_symbol: Option<String>,
    pub base_addr: u64,
    pub gc_sections: bool,
    pub icf: IcfMode,
    pub merge_strings: bool,
    pub as_needed: bool,
    pub soname: Option<String>,
    pub rpaths: Vec<String>,
    pub dynamic_linker: Option<String>,
    pub search_dirs: Vec<PathBuf>,
    pub sysroot: Option<PathBuf>,
    pub veneer_range_bytes: u64,
    pub fatbin_after_bss: bool,
    /// `-z now`: bind every PLT import at load time (`DT_BIND_NOW`, `DF_BIND_NOW`, `DF_1_NOW`)
    /// and keep `.got.plt` inside `PT_GNU_RELRO`. Default (`-z lazy`): `false`.
    pub bind_now: bool,
    /// `--eh-frame-hdr`: construct binary-search `.eh_frame_hdr` + `PT_GNU_EH_FRAME`.
    pub eh_frame_hdr: bool,
    /// `--exclude-libs`: archive names (or `"ALL"`) whose `STV_DEFAULT` definitions are demoted to `STV_HIDDEN`.
    pub exclude_libs: Vec<String>,
    /// `--export-dynamic` / `-E`: export all defined non-hidden global/weak symbols of a dynamic
    /// executable / PIE into `.dynsym` + `.gnu.hash`.
    pub export_dynamic: bool,
    /// `-Bsymbolic` / `-Bsymbolic-functions` binding mode in `-shared` links.
    pub symbolic: SymbolicMode,
    /// `--build-id` style for deterministic `.note.gnu.build-id` + `PT_NOTE` emission.
    pub build_id: BuildIdStyle,
    /// `--version-script`: which defined symbols a dynamic output exports (`local:` patterns
    /// hide the rest) and, for named nodes, their `.gnu.version` / `.gnu.version_d` versions.
    pub version_script: Option<VersionScript>,
    /// `--dynamic-list`: in a `-shared` output only the listed symbols stay preemptible; every
    /// other reference from inside the library binds directly to the library's own definition.
    pub dynamic_list: Option<DynamicList>,
    /// `--retain-symbols-file`: the only symbol names kept in `.symtab`.
    pub retain_symbols: Option<FxHashSet<String>>,
    /// Relax canonical General-Dynamic / Local-Dynamic `__tls_get_addr` sequences in
    /// executables to Local-Exec / Initial-Exec (default). `false` (`--no-tls-optimize`) keeps
    /// their `.got` `tls_index` pairs and calls. TLS descriptor sequences are always relaxed
    /// in executables.
    pub tls_optimize: bool,
    /// `--symbol-ordering-file`: symbol names in layout priority order. The input sections
    /// defining them come first inside their output section, in this order; names that match
    /// no live definition are ignored.
    pub symbol_ordering: Vec<String>,
    /// `-u <sym>` / `--undefined=<sym>`: explicit undefined root symbols that force `.a`
    /// archive extraction and remain live under `--gc-sections`.
    pub undefined_symbols: Vec<String>,
    /// Optional per-input `--start-group` / `--end-group` group IDs (`Some(gid)` shares a mutual
    /// fixed-point archive group; `None` performs single-pass positional archive scanning).
    pub input_groups: Vec<Option<u32>>,
    /// `--unresolved-symbols=<mode>`.
    pub unresolved_symbols: UnresolvedSymbolsPolicy,
    /// `-z defs` / `--no-undefined`: an unresolved reference from an object file is an error
    /// even in a `-shared` link.
    pub no_undefined: bool,
    /// `--allow-shlib-undefined` (`Some(true)`) / `--no-allow-shlib-undefined` (`Some(false)`:
    /// an undefined symbol of a linked shared library that no input defines is an error).
    /// `None`: allow.
    pub allow_shlib_undefined: Option<bool>,
    /// `-z muldefs` / `--allow-multiple-definition`: the first definition of a symbol wins
    /// instead of a duplicate-definition error.
    pub allow_multiple_definition: bool,
    /// `-Map=<path>`: write a deterministic link map there (the file-writing entry points);
    /// [`LinkOutput::map`] carries its text.
    pub map_file: Option<PathBuf>,
}

impl LinkerConfig {
    /// An unresolved strong reference from an input object is an error.
    pub fn reports_unresolved_in_objects(&self, output_kind: OutputKind) -> bool {
        match self.unresolved_symbols {
            UnresolvedSymbolsPolicy::IgnoreAll | UnresolvedSymbolsPolicy::IgnoreInObjectFiles => {
                false
            }
            UnresolvedSymbolsPolicy::ReportAll | UnresolvedSymbolsPolicy::IgnoreInSharedLibs => {
                true
            }
            UnresolvedSymbolsPolicy::Default => output_kind.is_executable() || self.no_undefined,
        }
    }

    /// An undefined strong symbol of a linked shared library that no input defines is an error.
    pub fn reports_unresolved_in_shlibs(&self) -> bool {
        match self.unresolved_symbols {
            UnresolvedSymbolsPolicy::ReportAll | UnresolvedSymbolsPolicy::IgnoreInObjectFiles => {
                true
            }
            UnresolvedSymbolsPolicy::IgnoreAll | UnresolvedSymbolsPolicy::IgnoreInSharedLibs => {
                false
            }
            UnresolvedSymbolsPolicy::Default => self.allow_shlib_undefined == Some(false),
        }
    }

    /// Load a `--symbol-ordering-file` (one symbol per line, `#` comments).
    pub fn load_symbol_ordering_file(&mut self, path: impl AsRef<Path>) -> Result<(), LinkError> {
        let path = path.as_ref();
        let bytes = Self::read_option_file(path)?;
        self.symbol_ordering = parse_symbol_ordering_file(&path.to_string_lossy(), &bytes)?;
        Ok(())
    }

    fn read_option_file(path: &Path) -> Result<Vec<u8>, LinkError> {
        fs::read(path).map_err(|e| LinkError::Io(path.to_string_lossy().into_owned(), e))
    }

    /// Load and parse a `--version-script` file.
    pub fn load_version_script(&mut self, path: impl AsRef<Path>) -> Result<(), LinkError> {
        let path = path.as_ref();
        let bytes = Self::read_option_file(path)?;
        self.version_script = Some(VersionScript::parse(&path.to_string_lossy(), &bytes)?);
        Ok(())
    }

    /// Load and parse a `--dynamic-list` file.
    pub fn load_dynamic_list(&mut self, path: impl AsRef<Path>) -> Result<(), LinkError> {
        let path = path.as_ref();
        let bytes = Self::read_option_file(path)?;
        self.dynamic_list = Some(DynamicList::parse(&path.to_string_lossy(), &bytes)?);
        Ok(())
    }

    /// Load a `--retain-symbols-file` (whitespace-separated symbol names).
    pub fn load_retain_symbols_file(&mut self, path: impl AsRef<Path>) -> Result<(), LinkError> {
        let bytes = Self::read_option_file(path.as_ref())?;
        self.retain_symbols = Some(parse_retain_symbols_file(&bytes));
        Ok(())
    }
}

impl Default for LinkerConfig {
    fn default() -> Self {
        Self {
            output_kind: OutputKind::StaticExec,
            entry_symbol: DEFAULT_ENTRY_SYMBOL.to_string(),
            init_symbol: None,
            fini_symbol: None,
            base_addr: DEFAULT_BASE_ADDR,
            gc_sections: false,
            icf: IcfMode::None,
            merge_strings: true,
            as_needed: false,
            soname: None,
            rpaths: Vec::new(),
            dynamic_linker: None,
            search_dirs: Vec::new(),
            sysroot: None,
            veneer_range_bytes: DEFAULT_VENEER_RANGE_BYTES,
            fatbin_after_bss: false,
            bind_now: false,
            eh_frame_hdr: false,
            exclude_libs: Vec::new(),
            export_dynamic: false,
            symbolic: SymbolicMode::None,
            build_id: BuildIdStyle::None,
            version_script: None,
            dynamic_list: None,
            retain_symbols: None,
            tls_optimize: true,
            symbol_ordering: Vec::new(),
            undefined_symbols: Vec::new(),
            input_groups: Vec::new(),
            unresolved_symbols: UnresolvedSymbolsPolicy::Default,
            no_undefined: false,
            allow_shlib_undefined: None,
            allow_multiple_definition: false,
            map_file: None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct LinkStats {
    pub arch_name: &'static str,
    pub active_objects: usize,
    pub shared_libraries: usize,
    pub needed_shared_libraries: usize,
    pub total_input_sections: usize,
    pub total_input_symbols: usize,
    pub total_input_relocs: usize,
    /// Standard static / GOT / PLT patches performed by ELF64 waves, not TLS fixups.
    pub wave_relocs: usize,
    pub archive_rounds: usize,
    pub extracted_archive_members: usize,
    pub discarded_comdat_groups: usize,
    pub gc_bfs_rounds: usize,
    pub gc_dead_sections_removed: usize,
    pub strings_deduplicated: usize,
    pub icf_merkle_rounds: usize,
    pub icf_folded_sections: usize,
    pub got_entries: usize,
    pub plt_entries: usize,
    pub veneers_inserted: usize,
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
    /// `-Map` text (only generated when [`LinkerConfig::map_file`] is set).
    pub map: Option<String>,
}

/// Shared with the compiler via HAL on the steady-state path. Do not latch a
/// transient CPU override, or reuse a device with the wrong transport.
pub fn default_backend() -> &'static HybridBackend {
    static SANDBOX: OnceLock<HybridBackend> = OnceLock::new();
    static FORCED_CPU: OnceLock<HybridBackend> = OnceLock::new();
    static BAD_TRANSPORT: OnceLock<HybridBackend> = OnceLock::new();
    static AUTO: OnceLock<HybridBackend> = OnceLock::new();
    static UMA: OnceLock<HybridBackend> = OnceLock::new();
    static STAGED: OnceLock<HybridBackend> = OnceLock::new();
    let env = SelectionEnv::from_process_env();
    // Keep the HAL's reason, and never share the Auto cache with an
    // invalid transport (SelectionEnv defers that error to discovery).
    let select = || gpucc_hal::select_backend_with(Default::default(), env);
    if env.pure_sandbox {
        return SANDBOX.get_or_init(select);
    }
    if env.force_cpu {
        return FORCED_CPU.get_or_init(select);
    }
    if env.transport == MemoryTransportPolicy::Auto && MemoryTransportPolicy::from_env().is_err() {
        return BAD_TRANSPORT.get_or_init(select);
    }
    let cache = match env.transport {
        MemoryTransportPolicy::Auto => &AUTO,
        MemoryTransportPolicy::ForceZeroCopyUma => &UMA,
        MemoryTransportPolicy::ForceStagedDeviceLocal => &STAGED,
    };
    cache.get_or_init(|| {
        let shared = gpucc_hal::select_backend();
        if shared.is_vulkan() && shared.config().transport == env.transport {
            shared
        } else {
            select()
        }
    })
}

/// Link `InputSpec`s (each carrying an optional positional `--as-needed` override) into an ELF64
/// static/dynamic/PIE executable or `-shared` `.so` library.
pub fn link_input_specs(
    specs: &[InputSpec],
    config: &LinkerConfig,
    allow_shared_inputs: bool,
) -> Result<LinkOutput, LinkError> {
    link_input_specs_with_backend(specs, config, allow_shared_inputs, default_backend())
}

/// [`link_input_specs`] using the caller's shared compute engine and dispatch counters.
pub fn link_input_specs_with_backend(
    specs: &[InputSpec],
    config: &LinkerConfig,
    allow_shared_inputs: bool,
    backend: &HybridBackend,
) -> Result<LinkOutput, LinkError> {
    link_input_specs_named_with_backend(specs, config, allow_shared_inputs, None, backend)
}

/// [`link_input_specs`] with the output file name, which names the `VER_FLG_BASE` version
/// definition of a versioned output that has no `-soname`.
pub fn link_input_specs_named(
    specs: &[InputSpec],
    config: &LinkerConfig,
    allow_shared_inputs: bool,
    output_name: Option<&str>,
) -> Result<LinkOutput, LinkError> {
    link_input_specs_named_with_backend(
        specs,
        config,
        allow_shared_inputs,
        output_name,
        default_backend(),
    )
}

/// [`link_input_specs_named`] using the caller's shared compute engine and dispatch counters.
pub fn link_input_specs_named_with_backend(
    specs: &[InputSpec],
    config: &LinkerConfig,
    allow_shared_inputs: bool,
    output_name: Option<&str>,
    backend: &HybridBackend,
) -> Result<LinkOutput, LinkError> {
    // HAL waves also check this at submission; cover trial scans using an
    // explicitly supplied, previously initialized Vulkan backend as well.
    let backend =
        if backend.is_vulkan() && SelectionEnv::from_process_env().forbids_vulkan().is_some() {
            default_backend()
        } else {
            backend
        };
    let t0 = Instant::now();
    let ingest_opts = IngestOptions {
        default_as_needed: config.as_needed,
        allow_shared: allow_shared_inputs,
        search_dirs: config.search_dirs.clone(),
        sysroot: config.sysroot.clone(),
        input_groups: config.input_groups.clone(),
    };
    let mut store = ingest::ingest_input_specs(specs, &ingest_opts)?;
    for sym in &config.undefined_symbols {
        if !sym.is_empty() {
            store.extern_syms.push(sym.clone());
        }
    }
    for sym in [&config.init_symbol, &config.fini_symbol].into_iter().flatten() {
        if !sym.is_empty() {
            store.init_fini_syms.push(sym.clone());
        }
    }
    let t1 = Instant::now();

    // Auto-promote `StaticExec -> DynamicExec` when dynamic inputs (`.so`) or `--dynamic-linker`
    // are present and `-static` was not enforced (`allow_shared_inputs == true`).
    let eff_output_kind = if config.output_kind == OutputKind::StaticExec
        && allow_shared_inputs
        && (!store.shared_libs.is_empty() || config.dynamic_linker.is_some())
    {
        OutputKind::DynamicExec
    } else {
        config.output_kind
    };

    let demand_entry = eff_output_kind != OutputKind::SharedLib
        || (!config.entry_symbol.is_empty() && config.entry_symbol != DEFAULT_ENTRY_SYMBOL);
    let mut global_syms = sym_resolve::resolve_symbols_with_backend(
        &mut store,
        &config.entry_symbol,
        demand_entry,
        config.allow_multiple_definition,
        backend,
    )?;
    // `--exclude-libs`, `--version-script` `local:`, `--dynamic-list`, and `-Bsymbolic`
    // run before `--gc-sections` picks export roots and before PLT / GOT / relocation planning.
    let sym_export = version_script::apply_export_control(
        &store,
        &mut global_syms,
        config.version_script.as_ref(),
        config.dynamic_list.as_ref(),
        &config.exclude_libs,
        config.symbolic,
        eff_output_kind,
    )?;
    let t2 = Instant::now();

    let gc = gc_icf::run_gc_sections_with_exports(
        &store,
        &global_syms,
        &config.entry_symbol,
        config.gc_sections,
        eff_output_kind,
        config.export_dynamic,
        &sym_export,
        config.version_script.as_ref(),
        config.dynamic_list.as_ref(),
    );
    let merged_strings = gc_icf::build_merged_string_pool(
        &store,
        &global_syms,
        &gc.live_secs,
        config.merge_strings,
    );
    let icf = gc_icf::run_merkle_icf_with_exports(
        &store,
        &global_syms,
        &gc.live_secs,
        &merged_strings,
        &config.entry_symbol,
        config.icf,
        eff_output_kind,
        &sym_export,
    );
    let t3 = Instant::now();

    let layout_opts = LayoutOptions {
        output_kind: eff_output_kind,
        base_addr: config.base_addr,
        entry_symbol: config.entry_symbol.clone(),
        init_symbol: config.init_symbol.clone(),
        fini_symbol: config.fini_symbol.clone(),
        soname: config.soname.clone(),
        rpaths: config.rpaths.clone(),
        dynamic_linker: config.dynamic_linker.clone(),
        veneer_range_bytes: config.veneer_range_bytes,
        fatbin_after_bss: config.fatbin_after_bss,
        bind_now: config.bind_now,
        eh_frame_hdr: config.eh_frame_hdr,
        export_dynamic: config.export_dynamic,
        symbolic: config.symbolic,
        build_id: config.build_id.clone(),
        sym_export,
        version_script: config.version_script.clone(),
        dynamic_list: config.dynamic_list.clone(),
        base_version_name: output_name.unwrap_or("a.out").to_string(),
        retain_symbols: config.retain_symbols.clone(),
        tls_optimize: config.tls_optimize,
        symbol_ordering: config.symbol_ordering.clone(),
        report_unresolved_in_objects: config.reports_unresolved_in_objects(eff_output_kind),
        report_unresolved_in_shlibs: config.reports_unresolved_in_shlibs(),
    };
    let layout = layout::build_layout_with_backend(
        &store,
        &global_syms,
        &gc,
        &merged_strings,
        &icf,
        &layout_opts,
        backend,
    )?;
    let (bytes, wave_relocs) = emit::emit_executable_with_backend(
        &store,
        &global_syms,
        &gc,
        &merged_strings,
        &layout,
        backend,
    )?;
    let map = config
        .map_file
        .is_some()
        .then(|| map_file::render_link_map(&store, &global_syms, &gc, &layout));
    let t4 = Instant::now();

    let stats = LinkStats {
        arch_name: layout.arch.name(),
        active_objects: store.objs.active.iter().filter(|&&a| a).count(),
        shared_libraries: store.shared_libs.len(),
        needed_shared_libraries: layout.dyn_plan.needed_sonames.len(),
        total_input_sections: store.secs.len(),
        total_input_symbols: store.syms.len(),
        total_input_relocs: store.relocs.len(),
        wave_relocs,
        archive_rounds: global_syms.archive_rounds,
        extracted_archive_members: global_syms.extracted_archive_members,
        discarded_comdat_groups: global_syms.discarded_comdat_groups,
        gc_bfs_rounds: gc.bfs_rounds,
        gc_dead_sections_removed: gc.dead_sections_removed,
        strings_deduplicated: merged_strings.strings_deduplicated,
        icf_merkle_rounds: icf.merkle_rounds,
        icf_folded_sections: icf.folded_sections,
        got_entries: layout.got_entries.len(),
        plt_entries: layout.dyn_plan.plt_gsyms.len(),
        veneers_inserted: layout.veneers_inserted,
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
        map,
    })
}

/// Positional CLI file input accompanied by `--as-needed`, `--whole-archive`, and `--start-group` states.
#[derive(Debug, Clone)]
pub struct CliFileSpec {
    pub path: PathBuf,
    pub as_needed: Option<bool>,
    pub whole_archive: bool,
    pub group_id: Option<u32>,
}

/// Link zero-copy `MappedInput`s (`mmap` files, `SealedMemfd`s, `.so`s, or GNU linker scripts).
pub fn link_mapped_inputs(
    inputs: &[MappedInput],
    config: &LinkerConfig,
) -> Result<LinkOutput, LinkError> {
    link_mapped_inputs_with_backend(inputs, config, default_backend())
}

/// [`link_mapped_inputs`] using the caller's shared compute engine and dispatch counters.
pub fn link_mapped_inputs_with_backend(
    inputs: &[MappedInput],
    config: &LinkerConfig,
    backend: &HybridBackend,
) -> Result<LinkOutput, LinkError> {
    let specs: Vec<InputSpec> = inputs
        .iter()
        .cloned()
        .map(|input| InputSpec {
            input,
            as_needed: None,
            whole_archive: false,
        })
        .collect();
    link_input_specs_with_backend(&specs, config, true, backend)
}

/// Link in-memory `.o` / `.a` / `.so` / linker-script buffers into an ELF64 output.
pub fn link_raw_inputs(
    inputs: &[RawInput],
    config: &LinkerConfig,
) -> Result<LinkOutput, LinkError> {
    link_raw_inputs_with_backend(inputs, config, default_backend())
}

/// [`link_raw_inputs`] using the caller's shared compute engine and dispatch counters.
pub fn link_raw_inputs_with_backend(
    inputs: &[RawInput],
    config: &LinkerConfig,
    backend: &HybridBackend,
) -> Result<LinkOutput, LinkError> {
    let mapped: Vec<MappedInput> = inputs
        .iter()
        .map(|inp| MappedInput::from_vec(inp.name.clone(), inp.bytes.clone()))
        .collect();
    link_mapped_inputs_with_backend(&mapped, config, backend)
}

/// Link kernel-verified immutable `SealedMemfd` `.o` / `.a` buffers directly with zero copies.
pub fn link_sealed_memfds(
    inputs: &[(impl AsRef<str>, &SealedMemfd)],
    config: &LinkerConfig,
) -> Result<LinkOutput, LinkError> {
    link_sealed_memfds_with_backend(inputs, config, default_backend())
}

/// [`link_sealed_memfds`] using the caller's shared compute engine and dispatch counters.
pub fn link_sealed_memfds_with_backend(
    inputs: &[(impl AsRef<str>, &SealedMemfd)],
    config: &LinkerConfig,
    backend: &HybridBackend,
) -> Result<LinkOutput, LinkError> {
    let mapped: Vec<MappedInput> = inputs
        .iter()
        .map(|(name, memfd)| MappedInput::from_sealed_memfd(name.as_ref(), memfd))
        .collect();
    link_mapped_inputs_with_backend(&mapped, config, backend)
}

/// Map `.o`, `.a`, `.so`, and GNU linker script files from disk in parallel via zero-copy `mmap`,
/// link them, and write `out_path`.
pub fn link_files(
    input_paths: &[impl AsRef<Path>],
    out_path: impl AsRef<Path>,
    config: &LinkerConfig,
) -> Result<LinkStats, LinkError> {
    link_files_with_backend(input_paths, out_path, config, default_backend())
}

/// [`link_files`] using the caller's shared compute engine and dispatch counters.
pub fn link_files_with_backend(
    input_paths: &[impl AsRef<Path>],
    out_path: impl AsRef<Path>,
    config: &LinkerConfig,
    backend: &HybridBackend,
) -> Result<LinkStats, LinkError> {
    let mapped_inputs = ingest::map_inputs_parallel(input_paths)?;
    let specs: Vec<InputSpec> = mapped_inputs
        .into_iter()
        .map(|input| InputSpec {
            input,
            as_needed: None,
            whole_archive: false,
        })
        .collect();
    let linked = link_input_specs_named_with_backend(
        &specs,
        config,
        true,
        output_file_name(out_path.as_ref()).as_deref(),
        backend,
    )?;
    write_linked_output(out_path.as_ref(), &linked.bytes)?;
    write_link_map(config, &linked)?;
    Ok(linked.stats)
}

/// Link positional `(path, as_needed)` CLI file specs and write `out_path`.
pub fn link_file_specs(
    file_specs: &[(PathBuf, Option<bool>)],
    out_path: impl AsRef<Path>,
    config: &LinkerConfig,
    allow_shared_inputs: bool,
) -> Result<LinkStats, LinkError> {
    link_file_specs_with_backend(
        file_specs,
        out_path,
        config,
        allow_shared_inputs,
        default_backend(),
    )
}

/// [`link_file_specs`] using the caller's shared compute engine and dispatch counters.
pub fn link_file_specs_with_backend(
    file_specs: &[(PathBuf, Option<bool>)],
    out_path: impl AsRef<Path>,
    config: &LinkerConfig,
    allow_shared_inputs: bool,
    backend: &HybridBackend,
) -> Result<LinkStats, LinkError> {
    let cli_specs: Vec<CliFileSpec> = file_specs
        .iter()
        .map(|(path, as_needed)| CliFileSpec {
            path: path.clone(),
            as_needed: *as_needed,
            whole_archive: false,
            group_id: None,
        })
        .collect();
    link_cli_file_specs_with_backend(&cli_specs, out_path, config, allow_shared_inputs, backend)
}

/// Link positional `CliFileSpec`s (carrying `--as-needed`, `--whole-archive`, and `--start-group` states) and write `out_path`.
pub fn link_cli_file_specs(
    file_specs: &[CliFileSpec],
    out_path: impl AsRef<Path>,
    config: &LinkerConfig,
    allow_shared_inputs: bool,
) -> Result<LinkStats, LinkError> {
    link_cli_file_specs_with_backend(
        file_specs,
        out_path,
        config,
        allow_shared_inputs,
        default_backend(),
    )
}

/// [`link_cli_file_specs`] using the caller's shared compute engine and dispatch counters.
pub fn link_cli_file_specs_with_backend(
    file_specs: &[CliFileSpec],
    out_path: impl AsRef<Path>,
    config: &LinkerConfig,
    allow_shared_inputs: bool,
    backend: &HybridBackend,
) -> Result<LinkStats, LinkError> {
    let paths: Vec<&Path> = file_specs.iter().map(|s| s.path.as_path()).collect();
    let mapped_inputs = ingest::map_inputs_parallel(&paths)?;
    let specs: Vec<InputSpec> = mapped_inputs
        .into_iter()
        .zip(file_specs.iter())
        .map(|(input, fs)| InputSpec {
            input,
            as_needed: fs.as_needed,
            whole_archive: fs.whole_archive,
        })
        .collect();
    let mut eff_config = config.clone();
    if eff_config.input_groups.is_empty() {
        eff_config.input_groups = file_specs.iter().map(|fs| fs.group_id).collect();
    }
    let linked = link_input_specs_named_with_backend(
        &specs,
        &eff_config,
        allow_shared_inputs,
        output_file_name(out_path.as_ref()).as_deref(),
        backend,
    )?;
    write_linked_output(out_path.as_ref(), &linked.bytes)?;
    write_link_map(config, &linked)?;
    Ok(linked.stats)
}

fn output_file_name(out_path: &Path) -> Option<String> {
    out_path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
}

/// Write the `-Map` file of a finished link (a no-op without [`LinkerConfig::map_file`]).
fn write_link_map(config: &LinkerConfig, linked: &LinkOutput) -> Result<(), LinkError> {
    if let (Some(path), Some(text)) = (config.map_file.as_deref(), linked.map.as_deref()) {
        fs::write(path, text).map_err(|e| LinkError::Io(path.to_string_lossy().into_owned(), e))?;
    }
    Ok(())
}

fn write_linked_output(out_ref: &Path, bytes: &[u8]) -> Result<(), LinkError> {
    if out_ref
        .symlink_metadata()
        .is_ok_and(|m| m.file_type().is_file())
    {
        let _ = fs::remove_file(out_ref);
    }
    fs::write(out_ref, bytes)
        .map_err(|e| LinkError::Io(out_ref.to_string_lossy().into_owned(), e))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::metadata(out_ref)
            && meta.file_type().is_file()
        {
            let mut perms = meta.permissions();
            perms.set_mode(0o755);
            let _ = fs::set_permissions(out_ref, perms);
        }
    }
    Ok(())
}
