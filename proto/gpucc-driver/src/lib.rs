//! `gpucc-driver` — Unified Next-Gen Driver, Micro-Batch Coalescing Daemon & NVIDIA Fatbin Packager.
//!
//! Bridges `gpucc-ir`, `gpucc-ld`, and `gpucc-vk` into a drop-in Nixpkgs `stdenv` & CUDA driver:
//! 1. **`fatbin`**: Byte-exact NVIDIA `.nv_fatbin` / `__nv_relfatbin` container (`0xBA55_ED50`,
//!    16B `NvFatbinHeader` + 72B `0x48` `NvFatbinInnerHeader` with explicit `reserved2c = 0`) and
//!    ELF64 `ET_REL` `.o` packager (`EM_AARCH64` & `EM_X86_64`) with `.nvFatBinSegment`
//!    (`__fatBinC_Wrapper_t`, `SHF_ALLOC | SHF_WRITE | SHF_GNU_RETAIN`), 32B-aligned
//!    `__nv_module_id` (`rdc = true`), and non-executable `.note.GNU-stack` (`sh_flags = 0`).
//! 2. **`vfs_hash` & `coalescer`**: Deterministic 128-bit content-hashed VFS cache (immune to Nix
//!    `/build/source` `mtime = 1` collisions and CMake `try_compile` same-path sub-ms overwrites)
//!    and a hardened `UnixListener` 3 ms adaptive micro-batch coalescing server partitioning waves
//!    by `(target_arch, codegen_abi_flags_digest)`.
//! 3. **`cli` & `depfile`**: Cycle-safe (`(dev, ino)` ancestor set) and budget-capped
//!    (`MAX_ARGS = 262,144`) GNU `libiberty` `@response` walker, exact GCC `gcc.cc:1277` /
//!    `libcpp/mkdeps.cc` `.d` Makefile dependency formatter, and unified Clang/GCC/NVCC CLI parser.

#![forbid(unsafe_code)]

pub mod cli;
pub mod coalescer;
pub mod depfile;
pub mod fatbin;
pub mod vfs_hash;

pub use cli::{
    CliError, GencodeSpec, IncludeDir, IncludeTier, MAX_ARGS, MacroDirective, ParsedCommand,
    TargetArch, expand_response_args, parse_cli, parse_cli_with_response_files,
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
pub use vfs_hash::{
    ClosureIncludeInput, ContentDigest128, ContentHashedVfs, SipHasher13_128, VfsBlob, VfsStats,
    hash128_bytes, hash128_domain,
};
