//! `gpucc-driver` — Unified Next-Gen Driver, Micro-Batch Coalescing Daemon & NVIDIA Fatbin Packager.
//!
//! Bridges `gpucc-ir`, `gpucc-ld`, and `gpucc-vk` into a drop-in Nixpkgs `stdenv` & CUDA driver:
//! 1. **`fatbin`**: Byte-exact NVIDIA `.nv_fatbin` / `__nv_relfatbin` container (`0xBA55_ED50`,
//!    16B `NvFatbinHeader` + 72B `0x48` `NvFatbinInnerHeader` with explicit `reserved2c = 0`) and
//!    ELF64 `ET_REL` `.o` packager (`EM_AARCH64` & `EM_X86_64`) with `.nvFatBinSegment`
//!    (`__fatBinC_Wrapper_t`, `SHF_ALLOC | SHF_WRITE | SHF_GNU_RETAIN`), 32B-aligned
//!    `__nv_module_id` (`rdc = true`), and non-executable `.note.GNU-stack` (`sh_flags = 0`).
//! 2. **`vfs_hash` & `coalescer`**: Deterministic 128-bit SIMD `blake3` content-hashed VFS cache
//!    (immune to Nix `/build/source` `mtime = 1` collisions and CMake `try_compile` same-path
//!    sub-ms overwrites) and a hardened `UnixListener` 3 ms adaptive micro-batch coalescing server
//!    partitioning waves by `(target_arch, codegen_abi_flags_digest)`.
//! 3. **`cli`, `hosted`, & `depfile`**: Cycle-safe (`(dev, ino)` ancestor `FxHashSet`) and
//!    budget-capped (`MAX_ARGS = 262,144`) GNU `libiberty` `@response` / `-optf` walker with
//!    optional `cwd` resolution, exact GCC `gcc.cc:1277` / `libcpp/mkdeps.cc` `.d` Makefile
//!    dependency formatter, and unified single-pass Clang/GCC/NVCC/hosted-ld CLI parser.
//! 4. **`standards`**: the C89..GNU23 and C++98..GNU++26 `-std=` matrix (`__STDC_VERSION__`,
//!    `__cplusplus`, `__STRICT_ANSI__`, per-standard features, defaults by extension), folded into
//!    the ABI digest so translation units in different dialects never share a wave.
//! 5. **`nvcc_persona`**: driver persona detection from `argv[0]` and the `nvcc --version` and
//!    `nvcc -v` text CMake parses to identify `CMAKE_CUDA_COMPILER_ID="NVIDIA"`.

#![deny(unsafe_code)]

pub mod cli;
pub mod coalescer;
pub mod depfile;
pub mod fatbin;
pub mod hosted;
pub mod mmap_blob;
pub mod nvcc_persona;
pub mod standards;
pub mod vfs_hash;

pub use cli::{
    CliError, GencodeSpec, IncludeDir, IncludeTier, MAX_ARGS, MacroDirective, ParsedCommand,
    TargetArch, expand_response_args, expand_response_args_in_cwd, parse_argv, parse_cli,
    parse_cli_as, parse_cli_with_response_files, parse_driver_command,
    parse_driver_command_with_env_and_cwd,
};
pub use coalescer::{
    AbiWaveKey, BatchCompileFn, CoalescerClient, CoalescerConfig, CoalescerMetrics,
    CoalescerServer, CoalescerServerHandle, CompileRequest, CompileResponse,
    MAX_REQUEST_FRAME_BYTES, MAX_RESPONSE_FRAME_BYTES, TuCompileResult, WaveRecord,
    compute_abi_flags_digest,
};
pub use depfile::{
    DepInclude, DepTarget, DepfileOptions, derive_depfile_output_path, escape_makefile_target_mq,
    format_depfile,
};
pub use fatbin::{
    CudaFatBinaryWrapper, ExtractedRdcObject, FATBIN_HEADER_SIZE, FATBIN_INNER_HEADER_SIZE,
    FATBIN_MAGIC, FATBINC_MAGIC, FatbinError, FatbinImage, FatbinImageKind, FatbinPackOptions,
    HostElfArch, NvFatbinHeader, NvFatbinInnerHeader, ParsedFatbinEntry, SHF_ALLOC, SHF_GNU_RETAIN,
    SHF_WRITE, SHT_INIT_ARRAY, build_fatbin_container, device_link_rdc_elf_objects,
    extract_rdc_info_from_elf_object, link_rdc_cubins_with_nvlink, pack_fatbin_elf_object,
    pack_fatbin_elf_with_init_array, parse_fatbin_container, scrub_nix_store_hashes,
};
pub use hosted::{
    DaemonCliOptions, DriverEnv, DriverParseOutcome, HostedOptions, LinkIcfMode, LinkSymbolicMode,
    LinkUnresolvedPolicy, LinkerStreamState, OrderedDriverItem, SourceInputKind,
    classify_input_path, ingest_linker_tokens, join_cwd_preserving_curdir,
    nix_cc_wrapper_already_active, parse_daemon_subcommand, parse_shell_words_str,
};
pub use nvcc_persona::{
    ARCH_ACCELERATED_SM_TARGETS, AcceleratedGeneration, DriverPersona, NVCC_PERSONA_BUILT_ON,
    NVCC_PERSONA_DEFAULT_SM, NVCC_PERSONA_VERSION, NvccPhase, NvccToolkitLayout, NvccVerboseJob,
    NvccVersion, accelerated_generation, format_nvcc_verbose_preamble, format_nvcc_verbose_trace,
    format_nvcc_version_banner, format_nvcc_version_banner_for,
};
pub use standards::{LanguageFamily, LanguageStandard, StandardFeatures};
pub use mmap_blob::{VFS_MMAP_MIN_FILE_SIZE, VfsBytes};
pub use vfs_hash::{
    BLAKE3_RAYON_MIN_BYTES, Blake3Hasher128, ClosureIncludeInput, ContentDigest128,
    ContentHashedVfs, SipHasher13_128, VfsBlob, VfsStats, hash128_bytes, hash128_domain,
};
