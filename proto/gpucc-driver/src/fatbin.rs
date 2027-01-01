//! Byte-Exact NVIDIA `.nv_fatbin` + `.nvFatBinSegment` Container & ELF64 Object Packager.
//!
//! Verified directly against NVIDIA CUDA 13.5 `ptxas`, `fatbinary`, and `cuobjdump -elf -ptx`:
//! - Outer 16-byte [`NvFatbinHeader`] (`magic = 0xBA55_ED50`, `version = 1`, `header_size = 16`).
//! - Inner 72-byte (`0x48`) [`NvFatbinInnerHeader`] with explicit `reserved2c = 0` at `+0x2C`,
//!   supporting multi-image containers mixing `Kind = 1` (PTX text) and `Kind = 2` (ELF cubin)
//!   across `sm_89`, `sm_90`, `sm_100`, `sm_120`, `sm_121`, etc., 8-byte zero-padded.
//! - ELF64 `ET_REL` `.o` packager supporting both `EM_AARCH64` (`R_AARCH64_ABS64`) and
//!   `EM_X86_64` (`R_X86_64_64`), emitting:
//!   - `.nv_fatbin` (or `__nv_relfatbin` + 32B-aligned `__nv_module_id` when `rdc == true`) with
//!     `SHF_ALLOC | SHF_GNU_RETAIN`;
//!   - `.nvFatBinSegment` (24B `__fatBinC_Wrapper_t`, `magic = 0x4662_43B1`) with
//!     `SHF_ALLOC | SHF_WRITE | SHF_GNU_RETAIN` (avoiding `DT_TEXTREL` under `-shared -z text` and
//!     surviving `--gc-sections`);
//!   - `.rela.nvFatBinSegment` and non-executable `.note.GNU-stack` (`sh_flags = 0` for glibc
//!     2.41+ `dlopen` compatibility).

use std::fmt;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::vfs_hash::hash128_domain;

// ============================================================
// NVIDIA Fatbinary Container Constants & Headers
// ============================================================
pub const FATBIN_MAGIC: u32 = 0xBA55_ED50;
pub const FATBIN_VERSION: u16 = 0x0001;
pub const FATBIN_HEADER_SIZE: u16 = 0x0010; // 16 bytes

pub const FATBIN_INNER_VERSION: u16 = 0x0101;
pub const FATBIN_INNER_HEADER_SIZE: u32 = 0x0000_0048; // 72 bytes
pub const FATBIN_MIN_INNER_HEADER_SIZE: u32 = 0x0000_0040; // 64 bytes minimum valid v1.1 header

pub const FATBIN_FLAG_64BIT: u32 = 0x0000_0001;
pub const FATBIN_FLAG_DEBUG: u32 = 0x0000_0004;
pub const FATBIN_FLAG_LINUX: u32 = 0x0000_0010;
pub const FATBIN_FLAG_COMPRESS_LZ4: u32 = 0x0000_2000;

pub const FATBINC_MAGIC: u32 = 0x4662_43B1;
pub const FATBINC_VERSION: u32 = 1;

// ============================================================
// Minimal ELF64 Constants (`ET_REL` Packager)
// ============================================================
// `SHF_GNU_RETAIN` (`0x0020_0000`) lies in `SHF_MASKOS`; GNU Binutils `ld --gc-sections`
// and `readelf` only interpret `0x0020_0000` as `SHF_GNU_RETAIN` when `EI_OSABI == ELFOSABI_GNU (3)`.
const ELFMAG: [u8; 4] = object::elf::ELFMAG;
pub const ELFOSABI_GNU: u8 = object::elf::ELFOSABI_GNU;
const ET_REL: u16 = object::elf::ET_REL;

pub const EM_X86_64: u16 = object::elf::EM_X86_64;
pub const EM_AARCH64: u16 = object::elf::EM_AARCH64;

pub const R_X86_64_64: u32 = object::elf::R_X86_64_64;
pub const R_X86_64_PC32: u32 = object::elf::R_X86_64_PC32;
pub const R_X86_64_PLT32: u32 = object::elf::R_X86_64_PLT32;
pub const R_AARCH64_ABS64: u32 = object::elf::R_AARCH64_ABS64;
pub const R_AARCH64_ADR_PREL_PG_HI21: u32 = object::elf::R_AARCH64_ADR_PREL_PG_HI21;
pub const R_AARCH64_ADD_ABS_LO12_NC: u32 = object::elf::R_AARCH64_ADD_ABS_LO12_NC;
pub const R_AARCH64_CALL26: u32 = object::elf::R_AARCH64_CALL26;

const SHT_PROGBITS: u32 = object::elf::SHT_PROGBITS;
const SHT_SYMTAB: u32 = object::elf::SHT_SYMTAB;
pub const SHT_NOBITS: u32 = object::elf::SHT_NOBITS;
pub const SHT_INIT_ARRAY: u32 = object::elf::SHT_INIT_ARRAY;

pub const SHF_WRITE: u64 = object::elf::SHF_WRITE as u64;
pub const SHF_ALLOC: u64 = object::elf::SHF_ALLOC as u64;
pub const SHF_EXECINSTR: u64 = object::elf::SHF_EXECINSTR as u64;
pub const SHF_GNU_RETAIN: u64 = object::elf::SHF_GNU_RETAIN as u64;

const STB_LOCAL: u8 = object::elf::STB_LOCAL;
const STB_GLOBAL: u8 = object::elf::STB_GLOBAL;
const STT_NOTYPE: u8 = object::elf::STT_NOTYPE;
const STT_OBJECT: u8 = object::elf::STT_OBJECT;
const STT_FUNC: u8 = object::elf::STT_FUNC;
const STT_SECTION: u8 = object::elf::STT_SECTION;

/// 16-byte Outer NVIDIA Fatbin Header emitted at 8-byte alignment into `.nv_fatbin`
/// (or `__nv_relfatbin` when `rdc == true`).
#[repr(C, align(8))]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct NvFatbinHeader {
    pub magic: u32,       // +0x00: 0xBA55_ED50
    pub version: u16,     // +0x04: 0x0001
    pub header_size: u16, // +0x06: 0x0010 (16 bytes)
    pub fat_size: u64,    // +0x08: Total byte size of all inner headers + 8B-padded payloads
}

impl NvFatbinHeader {
    pub const fn new(fat_size: u64) -> Self {
        Self {
            magic: FATBIN_MAGIC,
            version: FATBIN_VERSION,
            header_size: FATBIN_HEADER_SIZE,
            fat_size,
        }
    }

    pub fn to_le_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&self.magic.to_le_bytes());
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6..8].copy_from_slice(&self.header_size.to_le_bytes());
        out[8..16].copy_from_slice(&self.fat_size.to_le_bytes());
        out
    }

    pub fn from_le_bytes(b: [u8; 16]) -> Self {
        Self {
            magic: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            version: u16::from_le_bytes([b[4], b[5]]),
            header_size: u16::from_le_bytes([b[6], b[7]]),
            fat_size: u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
        }
    }
}

/// 72-byte (`0x48`) Inner Per-Image Header inside `.nv_fatbin`, zero implicit padding.
#[repr(C, align(8))]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct NvFatbinInnerHeader {
    pub kind: u16,              // +0x00: 1 = PTX text, 2 = ELF cubin
    pub version: u16,           // +0x02: 0x0101
    pub header_size: u32,       // +0x04: 0x0000_0048 (72 bytes)
    pub padded_payload_sz: u64, // +0x08: 8B-padded payload byte count following this header
    pub compressed_sz: u32,     // +0x10: 0 when uncompressed (compressed size if LZ4)
    pub options_off: u32,       // +0x14: PTX options descriptor offset (0x40 for PTX, 0 for cubin)
    pub minor: u16,             // +0x18: Code/ISA minor version
    pub major: u16,             // +0x1A: Code/ISA major version
    pub sm_arch: u32,           // +0x1C: Target SM integer (e.g. 89, 90, 100, 120, 121)
    pub obj_name_off: u32,      // +0x20: Identifier offset (0 if none)
    pub obj_name_len: u32,      // +0x24: Identifier length (0 if none)
    pub flags: u32,             // +0x28: Low 32-bit flags (0x01 = 64-bit, 0x10 = Linux)
    pub reserved2c: u32,        // +0x2C: Explicit zeroed u32 (prevents implicit pad!)
    pub zero30: u64,            // +0x30: Reserved 0
    pub uncompressed_sz: u64,   // +0x38: Uncompressed payload size when LZ4-compressed (else 0)
    pub ptxas_opts: u64,        // +0x40: 8-byte (off: u32, len: u32) PTX options descriptor (0)
}

impl NvFatbinInnerHeader {
    pub fn to_le_bytes(self) -> [u8; 72] {
        let mut out = [0u8; 72];
        out[0x00..0x02].copy_from_slice(&self.kind.to_le_bytes());
        out[0x02..0x04].copy_from_slice(&self.version.to_le_bytes());
        out[0x04..0x08].copy_from_slice(&self.header_size.to_le_bytes());
        out[0x08..0x10].copy_from_slice(&self.padded_payload_sz.to_le_bytes());
        out[0x10..0x14].copy_from_slice(&self.compressed_sz.to_le_bytes());
        out[0x14..0x18].copy_from_slice(&self.options_off.to_le_bytes());
        out[0x18..0x1A].copy_from_slice(&self.minor.to_le_bytes());
        out[0x1A..0x1C].copy_from_slice(&self.major.to_le_bytes());
        out[0x1C..0x20].copy_from_slice(&self.sm_arch.to_le_bytes());
        out[0x20..0x24].copy_from_slice(&self.obj_name_off.to_le_bytes());
        out[0x24..0x28].copy_from_slice(&self.obj_name_len.to_le_bytes());
        out[0x28..0x2C].copy_from_slice(&self.flags.to_le_bytes());
        out[0x2C..0x30].copy_from_slice(&self.reserved2c.to_le_bytes());
        out[0x30..0x38].copy_from_slice(&self.zero30.to_le_bytes());
        out[0x38..0x40].copy_from_slice(&self.uncompressed_sz.to_le_bytes());
        out[0x40..0x48].copy_from_slice(&self.ptxas_opts.to_le_bytes());
        out
    }

    pub fn from_le_slice(b: &[u8]) -> Option<Self> {
        if b.len() < FATBIN_MIN_INNER_HEADER_SIZE as usize {
            return None;
        }
        let rd_u16 = |o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
        let rd_u32 = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        let rd_u64 = |o: usize| {
            u64::from_le_bytes([
                b[o],
                b[o + 1],
                b[o + 2],
                b[o + 3],
                b[o + 4],
                b[o + 5],
                b[o + 6],
                b[o + 7],
            ])
        };
        let header_size = rd_u32(0x04);
        let ptxas_opts = if b.len() >= 0x48 && header_size >= 0x48 {
            rd_u64(0x40)
        } else {
            0
        };
        Some(Self {
            kind: rd_u16(0x00),
            version: rd_u16(0x02),
            header_size,
            padded_payload_sz: rd_u64(0x08),
            compressed_sz: rd_u32(0x10),
            options_off: rd_u32(0x14),
            minor: rd_u16(0x18),
            major: rd_u16(0x1A),
            sm_arch: rd_u32(0x1C),
            obj_name_off: rd_u32(0x20),
            obj_name_len: rd_u32(0x24),
            flags: rd_u32(0x28),
            reserved2c: rd_u32(0x2C),
            zero30: rd_u64(0x30),
            uncompressed_sz: rd_u64(0x38),
            ptxas_opts,
        })
    }
}

/// 24-byte `__fatBinC_Wrapper_t` emitted into `.nvFatBinSegment`.
#[repr(C, align(8))]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct CudaFatBinaryWrapper {
    pub magic: u32,               // +0x00: 0x4662_43B1 (__cudaFatMAGIC2)
    pub version: u32,             // +0x04: 1
    pub data: u64,                // +0x08: Relocated 64-bit pointer to .nv_fatbin + 0
    pub filename_or_fatbins: u64, // +0x10: 0
}

impl Default for CudaFatBinaryWrapper {
    fn default() -> Self {
        Self::new()
    }
}

impl CudaFatBinaryWrapper {
    pub const fn new() -> Self {
        Self {
            magic: FATBINC_MAGIC,
            version: FATBINC_VERSION,
            data: 0,
            filename_or_fatbins: 0,
        }
    }

    pub fn to_le_bytes(self) -> [u8; 24] {
        let mut out = [0u8; 24];
        out[0..4].copy_from_slice(&self.magic.to_le_bytes());
        out[4..8].copy_from_slice(&self.version.to_le_bytes());
        out[8..16].copy_from_slice(&self.data.to_le_bytes());
        out[16..24].copy_from_slice(&self.filename_or_fatbins.to_le_bytes());
        out
    }
}

// Compile-time ABI layout verification (16B outer, 72B inner, 24B wrapper).
const _: () = {
    assert!(std::mem::size_of::<NvFatbinHeader>() == 16);
    assert!(std::mem::size_of::<NvFatbinInnerHeader>() == 72);
    assert!(std::mem::size_of::<CudaFatBinaryWrapper>() == 24);
};

/// Embedded device image payload kind inside an NVIDIA fatbinary.
#[repr(u16)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum FatbinImageKind {
    Ptx = 1,
    ElfCubin = 2,
}

impl FatbinImageKind {
    pub const fn from_u16(v: u16) -> Option<Self> {
        match v {
            1 => Some(Self::Ptx),
            2 => Some(Self::ElfCubin),
            _ => None,
        }
    }
}

/// High-level specification for a single PTX or cubin device entry to embed into a fatbin.
#[derive(Debug, Clone)]
pub struct FatbinImage {
    pub kind: FatbinImageKind,
    pub sm_arch: u32,
    pub major: u16,
    pub minor: u16,
    pub debug: bool,
    pub payload: Vec<u8>,
}

impl FatbinImage {
    /// Construct a `Kind = 1` PTX entry (e.g., `sm_arch = 90`, `ptx_major = 8`, `ptx_minor = 0`).
    pub fn ptx(sm_arch: u32, ptx_major: u16, ptx_minor: u16, ptx_text: impl Into<Vec<u8>>) -> Self {
        Self {
            kind: FatbinImageKind::Ptx,
            sm_arch,
            major: ptx_major,
            minor: ptx_minor,
            debug: false,
            payload: ptx_text.into(),
        }
    }

    /// Construct a `Kind = 2` ELF cubin entry, auto-reading `EI_ABIVERSION` at ELF offset 8 when
    /// present so `cuobjdump` reports exact `code version = [1, ABI]`.
    pub fn cubin(sm_arch: u32, cubin_bytes: impl Into<Vec<u8>>) -> Self {
        let payload = cubin_bytes.into();
        let abi_minor = if payload.len() >= 16 && payload[0..4] == ELFMAG {
            payload[8] as u16
        } else {
            8
        };
        Self {
            kind: FatbinImageKind::ElfCubin,
            sm_arch,
            major: 1,
            minor: abi_minor,
            debug: false,
            payload,
        }
    }
}

/// Target host ELF64 architecture for relocatable `.o` packaging.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum HostElfArch {
    AArch64,
    X86_64,
}

impl HostElfArch {
    pub const fn host_native() -> Self {
        if cfg!(target_arch = "aarch64") {
            Self::AArch64
        } else {
            Self::X86_64
        }
    }

    pub const fn e_machine(self) -> u16 {
        match self {
            Self::AArch64 => EM_AARCH64,
            Self::X86_64 => EM_X86_64,
        }
    }

    pub const fn abs64_reloc_type(self) -> u32 {
        match self {
            Self::AArch64 => R_AARCH64_ABS64,
            Self::X86_64 => R_X86_64_64,
        }
    }
}

/// Options controlling ELF64 `ET_REL` `.o` fatbinary packaging.
#[derive(Debug, Clone)]
pub struct FatbinPackOptions {
    pub host_arch: HostElfArch,
    /// When `true`, emits `__nv_relfatbin` + 32-byte aligned `__nv_module_id` instead of `.nv_fatbin`.
    pub rdc: bool,
    /// Optional explicit `__nv_module_id` string when `rdc == true` (defaults to deterministic
    /// `_{16-hex-content-hash}`).
    pub module_id: Option<String>,
    /// Optional `STB_GLOBAL` symbol name exported at `.nvFatBinSegment + 0`.
    pub global_wrapper_symbol: Option<String>,
    /// Scrub `/nix/store/<32-char-hash>-` references inside embedded payloads for Nix closure hygiene
    /// (enabled by default!).
    pub scrub_nix_store_paths: bool,
}

impl Default for FatbinPackOptions {
    fn default() -> Self {
        Self {
            host_arch: HostElfArch::host_native(),
            rdc: false,
            module_id: None,
            global_wrapper_symbol: None,
            scrub_nix_store_paths: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FatbinError {
    EmptyImageList,
    TruncatedOuterHeader,
    InvalidOuterMagic(u32),
    InvalidOuterVersion(u16),
    InvalidOuterHeaderSize(u16),
    TruncatedContainer { expected: usize, actual: usize },
    TruncatedInnerHeader { offset: usize },
    InvalidInnerHeaderSize(u32),
    InvalidInnerVersion { offset: usize, version: u16 },
    InvalidInnerKind { offset: usize, kind: u16 },
    NonZeroReserved2c { offset: usize, value: u32 },
    UnalignedPayloadSize { offset: usize, size: u64 },
    TruncatedPayload { offset: usize },
}

impl fmt::Display for FatbinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for FatbinError {}

/// Scrub `/nix/store/<32-nix-base32-chars>-` hashes in-place to
/// `/nix/store/eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee-` without changing byte offsets.
pub fn scrub_nix_store_hashes(buf: &mut [u8]) -> usize {
    const PREFIX: &[u8] = b"/nix/store/";
    const HASH_LEN: usize = 32;
    let mut scrubbed = 0usize;
    let mut i = 0usize;
    while i + PREFIX.len() + HASH_LEN + 1 <= buf.len() {
        if &buf[i..i + PREFIX.len()] == PREFIX {
            let h_start = i + PREFIX.len();
            let h_end = h_start + HASH_LEN;
            if buf[h_end] == b'-'
                && buf[h_start..h_end]
                    .iter()
                    .all(|&c| c.is_ascii_lowercase() || c.is_ascii_digit())
            {
                buf[h_start..h_end].fill(b'e');
                scrubbed += 1;
                i = h_end + 1;
                continue;
            }
        }
        i += 1;
    }
    scrubbed
}

/// Serialize one or more device images (`Kind = 1` PTX and/or `Kind = 2` ELF cubin) into a
/// byte-exact NVIDIA fatbinary container (`0xBA55_ED50`).
pub fn build_fatbin_container(
    images: &[FatbinImage],
    scrub_nix_paths: bool,
) -> Result<Vec<u8>, FatbinError> {
    if images.is_empty() {
        return Err(FatbinError::EmptyImageList);
    }

    let mut body: Vec<u8> = Vec::new();
    for img in images {
        let mut payload = img.payload.clone();
        if scrub_nix_paths {
            scrub_nix_store_hashes(&mut payload);
        }
        // Uncompressed PTX text in `.nv_fatbin` must be NUL-terminated before 8-byte padding.
        if img.kind == FatbinImageKind::Ptx && !payload.ends_with(&[0]) {
            payload.push(0);
        }
        let rem = payload.len() % 8;
        if rem != 0 {
            payload.resize(payload.len() + (8 - rem), 0);
        }

        let mut flags = FATBIN_FLAG_64BIT | FATBIN_FLAG_LINUX;
        if img.debug {
            flags |= FATBIN_FLAG_DEBUG;
        }
        let options_off = match img.kind {
            FatbinImageKind::Ptx => 0x40,
            FatbinImageKind::ElfCubin => 0,
        };

        let inner = NvFatbinInnerHeader {
            kind: img.kind as u16,
            version: FATBIN_INNER_VERSION,
            header_size: FATBIN_INNER_HEADER_SIZE,
            padded_payload_sz: payload.len() as u64,
            compressed_sz: 0,
            options_off,
            minor: img.minor,
            major: img.major,
            sm_arch: img.sm_arch,
            obj_name_off: 0,
            obj_name_len: 0,
            flags,
            reserved2c: 0,
            zero30: 0,
            uncompressed_sz: 0,
            ptxas_opts: 0,
        };
        body.extend_from_slice(&inner.to_le_bytes());
        body.extend_from_slice(&payload);
    }

    let outer = NvFatbinHeader::new(body.len() as u64);
    let mut out = Vec::with_capacity(16 + body.len());
    out.extend_from_slice(&outer.to_le_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

/// Decoded entry returned by [`parse_fatbin_container`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedFatbinEntry {
    pub kind: FatbinImageKind,
    pub header: NvFatbinInnerHeader,
    pub payload: Vec<u8>,
}

/// Parse and validate a binary `.nv_fatbin` / `__nv_relfatbin` container.
pub fn parse_fatbin_container(bytes: &[u8]) -> Result<Vec<ParsedFatbinEntry>, FatbinError> {
    if bytes.len() < 16 {
        return Err(FatbinError::TruncatedOuterHeader);
    }
    let mut hdr_arr = [0u8; 16];
    hdr_arr.copy_from_slice(&bytes[..16]);
    let outer = NvFatbinHeader::from_le_bytes(hdr_arr);
    if outer.magic != FATBIN_MAGIC {
        return Err(FatbinError::InvalidOuterMagic(outer.magic));
    }
    if outer.version != FATBIN_VERSION {
        return Err(FatbinError::InvalidOuterVersion(outer.version));
    }
    if outer.header_size != FATBIN_HEADER_SIZE {
        return Err(FatbinError::InvalidOuterHeaderSize(outer.header_size));
    }
    let Ok(fat_sz_usize) = usize::try_from(outer.fat_size) else {
        return Err(FatbinError::TruncatedContainer {
            expected: usize::MAX,
            actual: bytes.len(),
        });
    };
    let Some(end) = (outer.header_size as usize).checked_add(fat_sz_usize) else {
        return Err(FatbinError::TruncatedContainer {
            expected: usize::MAX,
            actual: bytes.len(),
        });
    };
    if bytes.len() < end {
        return Err(FatbinError::TruncatedContainer {
            expected: end,
            actual: bytes.len(),
        });
    }

    let mut entries = Vec::new();
    let mut off = outer.header_size as usize;
    while off < end {
        let Some(inner) = NvFatbinInnerHeader::from_le_slice(&bytes[off..end]) else {
            // Check whether at least the 8-byte `(kind, version, header_size)` prefix exists so
            // invalid `< 64` `header_size` values surface as `InvalidInnerHeaderSize`.
            if end - off >= 8 {
                let raw_hsz = u32::from_le_bytes([
                    bytes[off + 4],
                    bytes[off + 5],
                    bytes[off + 6],
                    bytes[off + 7],
                ]);
                if raw_hsz < FATBIN_MIN_INNER_HEADER_SIZE || raw_hsz % 8 != 0 {
                    return Err(FatbinError::InvalidInnerHeaderSize(raw_hsz));
                }
            }
            return Err(FatbinError::TruncatedInnerHeader { offset: off });
        };

        // Reject `< 64`, unaligned `header_size % 8 != 0`, or `(off + header_size) > end`
        // so `header_size == 0` can never infinite-loop and `< 64` never reads header bytes as payload!
        if inner.header_size < FATBIN_MIN_INNER_HEADER_SIZE
            || inner.header_size % 8 != 0
            || off
                .checked_add(inner.header_size as usize)
                .is_none_or(|hdr_end| hdr_end > end)
        {
            return Err(FatbinError::InvalidInnerHeaderSize(inner.header_size));
        }

        if inner.version != FATBIN_INNER_VERSION {
            return Err(FatbinError::InvalidInnerVersion {
                offset: off,
                version: inner.version,
            });
        }
        let Some(kind) = FatbinImageKind::from_u16(inner.kind) else {
            return Err(FatbinError::InvalidInnerKind {
                offset: off,
                kind: inner.kind,
            });
        };
        if inner.reserved2c != 0 {
            return Err(FatbinError::NonZeroReserved2c {
                offset: off,
                value: inner.reserved2c,
            });
        }
        if inner.padded_payload_sz % 8 != 0 {
            return Err(FatbinError::UnalignedPayloadSize {
                offset: off,
                size: inner.padded_payload_sz,
            });
        }
        let pay_start = off + (inner.header_size as usize);
        let Ok(padded_usize) = usize::try_from(inner.padded_payload_sz) else {
            return Err(FatbinError::TruncatedPayload { offset: off });
        };
        let Some(pay_end) = pay_start.checked_add(padded_usize) else {
            return Err(FatbinError::TruncatedPayload { offset: off });
        };
        if pay_end > end {
            return Err(FatbinError::TruncatedPayload { offset: off });
        }
        entries.push(ParsedFatbinEntry {
            kind,
            header: inner,
            payload: bytes[pay_start..pay_end].to_vec(),
        });
        off = pay_end;
    }
    Ok(entries)
}

// ============================================================
// ELF64 `ET_REL` `.o` Packager (`object::write::elf::Writer`)
// ============================================================
#[inline]
const fn elf_sym_info(bind: u8, stype: u8) -> u8 {
    (bind << 4) | (stype & 0x0f)
}

#[inline]
fn fat_sym(
    name: Option<object::write::StringId>,
    section: Option<object::write::elf::SectionIndex>,
    bind: u8,
    stype: u8,
    st_size: u64,
) -> object::write::elf::Sym {
    object::write::elf::Sym {
        name,
        section,
        st_info: elf_sym_info(bind, stype),
        st_other: 0,
        st_shndx: if section.is_some() { 0 } else { object::elf::SHN_UNDEF },
        st_value: 0,
        st_size,
    }
}

#[inline]
fn fat_shdr(
    name: object::write::StringId,
    sh_type: u32,
    sh_flags: u64,
    sh_offset: usize,
    sh_size: u64,
    sh_addralign: u64,
    sh_entsize: u64,
) -> object::write::elf::SectionHeader {
    object::write::elf::SectionHeader {
        name: Some(name),
        sh_type,
        sh_flags,
        sh_addr: 0,
        sh_offset: sh_offset as u64,
        sh_size,
        sh_link: 0,
        sh_info: 0,
        sh_addralign,
        sh_entsize,
    }
}

/// Package one or more device images into an ELF64 `ET_REL` `.o` object file compatible with
/// NVIDIA `cuobjdump`, GNU `ld` / `lld`, and `gpucc-ld`.
pub fn pack_fatbin_elf_object(
    images: &[FatbinImage],
    opts: &FatbinPackOptions,
) -> Result<Vec<u8>, FatbinError> {
    use object::Endianness;
    use object::write::elf::{FileHeader, Rel, Writer};

    let fatbin_bytes = build_fatbin_container(images, opts.scrub_nix_store_paths)?;
    let wrapper_bytes = CudaFatBinaryWrapper::new().to_le_bytes();
    let fatbin_sec_name: &[u8] = if opts.rdc { b"__nv_relfatbin" } else { b".nv_fatbin" };

    let module_id_bytes: Option<Vec<u8>> = opts.rdc.then(|| {
        let id_str = opts.module_id.clone().unwrap_or_else(|| {
            let digest = hash128_domain(b"gpucc.nv_module_id.v1", &fatbin_bytes);
            format!("_{}", digest.low64_hex())
        });
        let mut raw = id_str.into_bytes();
        if !raw.ends_with(&[0]) {
            raw.push(0);
        }
        raw
    });

    let mut out = Vec::new();
    {
        let mut writer = Writer::new(Endianness::Little, true, &mut out);
        writer.reserve_file_header();
        writer.reserve_null_section_index();

        let fat_sec = (writer.reserve_section_index(), writer.add_section_name(fatbin_sec_name));
        let mod_sec = module_id_bytes
            .as_ref()
            .map(|_| (writer.reserve_section_index(), writer.add_section_name(b"__nv_module_id")));
        let seg_sec = (writer.reserve_section_index(), writer.add_section_name(b".nvFatBinSegment"));
        let rela_sec = (writer.reserve_section_index(), writer.add_section_name(b".rela.nvFatBinSegment"));
        let gnustack_sec = (writer.reserve_section_index(), writer.add_section_name(b".note.GNU-stack"));

        writer.reserve_null_symbol_index();
        let fatbin_sec_sym = writer.reserve_symbol_index(Some(fat_sec.0));
        writer.reserve_symbol_index(Some(seg_sec.0));
        let mod_sym_str = mod_sec.map(|(m_sec, _)| {
            writer.reserve_symbol_index(Some(m_sec));
            writer.reserve_symbol_index(Some(m_sec));
            writer.add_string(b"__nv_module_id_str")
        });
        writer.reserve_symbol_index(Some(seg_sec.0));
        let wrap_str = writer.add_string(b"__fatbinwrap");
        let num_local_syms = writer.symbol_count();

        let global_wrap_str = opts
            .global_wrapper_symbol
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(|gsym| {
                writer.reserve_symbol_index(Some(seg_sec.0));
                writer.add_string(gsym.as_bytes())
            });

        let symtab_index = writer.reserve_symtab_section_index();
        writer.reserve_strtab_section_index();
        writer.reserve_shstrtab_section_index();

        let off_fatbin = writer.reserve(fatbin_bytes.len(), 8);
        let off_mod = module_id_bytes.as_ref().map(|mb| writer.reserve(mb.len(), 32));
        let off_seg = writer.reserve(wrapper_bytes.len(), 8);
        let off_rela = writer.reserve_relocations(1, true);
        let off_gnustack = writer.reserve(0, 1);
        writer.reserve_symtab();
        writer.reserve_strtab();
        writer.reserve_shstrtab();
        writer.reserve_section_headers();

        writer
            .write_file_header(&FileHeader {
                os_abi: ELFOSABI_GNU,
                abi_version: 0,
                e_type: ET_REL,
                e_machine: opts.host_arch.e_machine(),
                e_entry: 0,
                e_flags: 0,
            })
            .expect("infallible Vec buffer");

        writer.write_align(8);
        writer.write(&fatbin_bytes);
        if let Some(mb) = &module_id_bytes {
            writer.write_align(32);
            writer.write(mb);
        }
        writer.write_align(8);
        writer.write(&wrapper_bytes);

        writer.write_align_relocation();
        writer.write_relocation(
            true,
            &Rel { r_offset: 8, r_sym: fatbin_sec_sym.0, r_type: opts.host_arch.abs64_reloc_type(), r_addend: 0 },
        );

        writer.write_null_symbol();
        writer.write_symbol(&fat_sym(None, Some(fat_sec.0), STB_LOCAL, STT_SECTION, 0));
        writer.write_symbol(&fat_sym(None, Some(seg_sec.0), STB_LOCAL, STT_SECTION, 0));
        if let (Some((m_sec, _)), Some(m_str), Some(mb)) = (mod_sec, mod_sym_str, &module_id_bytes) {
            writer.write_symbol(&fat_sym(None, Some(m_sec), STB_LOCAL, STT_SECTION, 0));
            writer.write_symbol(&fat_sym(Some(m_str), Some(m_sec), STB_LOCAL, STT_OBJECT, mb.len() as u64));
        }
        writer.write_symbol(&fat_sym(Some(wrap_str), Some(seg_sec.0), STB_LOCAL, STT_OBJECT, wrapper_bytes.len() as u64));
        if let Some(g_str) = global_wrap_str {
            writer.write_symbol(&fat_sym(Some(g_str), Some(seg_sec.0), STB_GLOBAL, STT_OBJECT, wrapper_bytes.len() as u64));
        }

        writer.write_strtab();
        writer.write_shstrtab();

        writer.write_null_section_header();
        writer.write_section_header(&fat_shdr(fat_sec.1, SHT_PROGBITS, SHF_ALLOC | SHF_GNU_RETAIN, off_fatbin, fatbin_bytes.len() as u64, 8, 0));
        if let (Some((_, m_nm)), Some(off), Some(mb)) = (mod_sec, off_mod, &module_id_bytes) {
            writer.write_section_header(&fat_shdr(m_nm, SHT_PROGBITS, SHF_ALLOC | SHF_GNU_RETAIN, off, mb.len() as u64, 32, 0));
        }
        writer.write_section_header(&fat_shdr(seg_sec.1, SHT_PROGBITS, SHF_ALLOC | SHF_WRITE | SHF_GNU_RETAIN, off_seg, wrapper_bytes.len() as u64, 8, 0));
        writer.write_relocation_section_header(rela_sec.1, seg_sec.0, symtab_index, off_rela, 1, true);
        writer.write_section_header(&fat_shdr(gnustack_sec.1, SHT_PROGBITS, 0, off_gnustack, 0, 1, 0));
        writer.write_symtab_section_header(num_local_syms);
        writer.write_strtab_section_header();
        writer.write_shstrtab_section_header();
        debug_assert_eq!(writer.reserved_len(), writer.len());
    }

    Ok(out)
}

// ============================================================
// `-fgpu-rdc` `nvlink` Device-Link Orchestration & `.init_array` Packager
// ============================================================
static NVLINK_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

/// Extracted `-fgpu-rdc` device metadata from an ELF64 `ET_REL` `.o` object.
#[derive(Debug, Clone)]
pub struct ExtractedRdcObject {
    pub entries: Vec<ParsedFatbinEntry>,
    pub module_id: Option<String>,
    pub register_callbacks: Vec<String>,
}

/// Extract `__nv_relfatbin` entries, optional `__nv_module_id`, and any exported
/// `__gpucc_register_rdc_*` kernel-registration callback symbols from an ELF64 `.o` file.
pub fn extract_rdc_info_from_elf_object(
    elf: &[u8],
) -> Result<Option<ExtractedRdcObject>, String> {
    use object::LittleEndian as LE;
    use object::elf::{FileHeader64, SHN_UNDEF, SHN_XINDEX};
    use object::read::elf::{FileHeader as _, SectionHeader as _, Sym as _};

    let ehdr = FileHeader64::<LE>::parse(elf)
        .map_err(|e| format!("input is not a valid 64-bit ELF object: {e}"))?;
    let sections = ehdr
        .sections(LE, elf)
        .map_err(|e| format!("invalid ELF section header table: {e}"))?;
    if sections.is_empty() {
        return Ok(None);
    }

    let mut relfatbin_slice: Option<&[u8]> = None;
    let mut mod_id_slice: Option<&[u8]> = None;
    for sh in sections.iter() {
        let Ok(sec_name) = sections.section_name(LE, sh) else {
            continue;
        };
        match sec_name {
            b"__nv_relfatbin" => relfatbin_slice = sh.data(LE, elf).ok(),
            b"__nv_module_id" => mod_id_slice = sh.data(LE, elf).ok(),
            _ => {}
        }
    }

    let Some(raw_relfatbin) = relfatbin_slice else {
        return Ok(None);
    };
    let entries = parse_fatbin_container(raw_relfatbin)
        .map_err(|e| format!("invalid `__nv_relfatbin` container: {e}"))?;

    let module_id = mod_id_slice.map(|s| {
        let end = s.iter().position(|&b| b == 0).unwrap_or(s.len());
        String::from_utf8_lossy(&s[..end]).into_owned()
    });

    let mut register_callbacks = Vec::new();
    if let Ok(symtab) = sections.symbols(LE, elf, SHT_SYMTAB) {
        let strings = symtab.strings();
        for (sym_idx, sym) in symtab.enumerate() {
            let st_shndx = sym.st_shndx(LE);
            let is_defined = st_shndx != SHN_UNDEF
                && (st_shndx != SHN_XINDEX
                    || symtab.shndx(LE, sym_idx).is_some_and(|x| x != 0));
            if sym.st_bind() == STB_GLOBAL
                && sym.st_type() == STT_FUNC
                && is_defined
                && let Ok(raw_name) = sym.name(LE, strings)
                && let Ok(sname) = std::str::from_utf8(raw_name)
                && sname.starts_with("__gpucc_register_rdc_")
            {
                register_callbacks.push(sname.to_string());
            }
        }
    }

    Ok(Some(ExtractedRdcObject {
        entries,
        module_id,
        register_callbacks,
    }))
}

/// Link multiple `ptxas -c` relocatable device cubins into a single executable device cubin
/// via NVIDIA `nvlink -arch=<sm_arch>`.
pub fn link_rdc_cubins_with_nvlink(
    nvlink_bin: &Path,
    sm_arch: &str,
    rdc_cubins: &[Vec<u8>],
    scrub_nix_paths: bool,
) -> Result<Vec<u8>, String> {
    if rdc_cubins.is_empty() {
        return Err("no RDC cubins provided to `nvlink`".to_string());
    }
    let pid = std::process::id();
    let seq = NVLINK_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = std::env::temp_dir();

    let mut in_paths = Vec::with_capacity(rdc_cubins.len());
    for (idx, cubin) in rdc_cubins.iter().enumerate() {
        let p = tmp_dir.join(format!("gpucc_nvlink_in_{pid}_{seq}_{sm_arch}_{idx}.cubin"));
        if let Err(e) = fs::write(&p, cubin) {
            for prev in &in_paths {
                let _ = fs::remove_file(prev);
            }
            return Err(format!("failed writing temporary RDC cubin `{}`: {e}", p.display()));
        }
        in_paths.push(p);
    }
    let out_path = tmp_dir.join(format!("gpucc_nvlink_out_{pid}_{seq}_{sm_arch}.cubin"));

    let mut cmd = Command::new(nvlink_bin);
    cmd.arg(format!("-arch={sm_arch}"));
    for inp in &in_paths {
        cmd.arg(inp);
    }
    cmd.arg("-o").arg(&out_path);

    let output = cmd.output();
    for inp in &in_paths {
        let _ = fs::remove_file(inp);
    }

    let output = match output {
        Ok(o) => o,
        Err(e) => {
            let _ = fs::remove_file(&out_path);
            return Err(format!("failed invoking nvlink `{}`: {e}", nvlink_bin.display()));
        }
    };
    if !output.status.success() {
        let _ = fs::remove_file(&out_path);
        return Err(format!(
            "nvlink `{}` failed for `-arch={sm_arch}`:\n{}",
            nvlink_bin.display(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }

    let mut linked = fs::read(&out_path)
        .map_err(|e| format!("failed reading nvlink output `{}`: {e}", out_path.display()))?;
    let _ = fs::remove_file(&out_path);
    if scrub_nix_paths {
        scrub_nix_store_hashes(&mut linked);
    }
    Ok(linked)
}

/// Package one or more linked device images into an ELF64 `ET_REL` `.o` (`EM_AARCH64` or `EM_X86_64`)
/// WITH a synthesized `.init_array` constructor `__cuda_dlink_ctor` + `atexit` destructor
/// `__cuda_dlink_dtor` calling `__cudaRegisterFatBinary`, invoking every per-TU
/// `__gpucc_register_rdc_*` callback in `register_callbacks`, and calling `__cudaRegisterFatBinaryEnd`.
pub fn pack_fatbin_elf_with_init_array(
    images: &[FatbinImage],
    host_arch: HostElfArch,
    register_callbacks: &[String],
    global_wrapper_symbol: Option<&str>,
    scrub_nix_paths: bool,
) -> Result<Vec<u8>, FatbinError> {
    use object::Endianness;
    use object::write::elf::{FileHeader, Rel, Writer};

    let fatbin_bytes = build_fatbin_container(images, scrub_nix_paths)?;
    let wrapper_bytes = CudaFatBinaryWrapper::new().to_le_bytes();
    let (dtor_code, dtor_relocs, ctor_code, ctor_relocs) =
        encode_dlink_ctor_dtor_code(host_arch, register_callbacks);
    let abs64 = host_arch.abs64_reloc_type();

    let mut out = Vec::new();
    {
        let mut writer = Writer::new(Endianness::Little, true, &mut out);
        writer.reserve_file_header();
        writer.reserve_null_section_index();

        let dtor_sec = (writer.reserve_section_index(), writer.add_section_name(b".text.__cuda_dlink_dtor"));
        let ctor_sec = (writer.reserve_section_index(), writer.add_section_name(b".text.__cuda_dlink_ctor"));
        let bss_sec = (writer.reserve_section_index(), writer.add_section_name(b".bss"));
        let init_array_sec = (writer.reserve_section_index(), writer.add_section_name(b".init_array"));
        let fatbin_sec = (writer.reserve_section_index(), writer.add_section_name(b".nv_fatbin"));
        let seg_sec = (writer.reserve_section_index(), writer.add_section_name(b".nvFatBinSegment"));
        let gnustack_sec = (writer.reserve_section_index(), writer.add_section_name(b".note.GNU-stack"));

        writer.reserve_null_symbol_index();
        let sym_fatbin_sec = writer.reserve_symbol_index(Some(fatbin_sec.0)).0;
        let sym_dtor = writer.reserve_symbol_index(Some(dtor_sec.0)).0;
        let st_dtor = writer.add_string(b"__cuda_dlink_dtor");
        let sym_ctor = writer.reserve_symbol_index(Some(ctor_sec.0)).0;
        let st_ctor = writer.add_string(b"__cuda_dlink_ctor");
        let sym_handle = writer.reserve_symbol_index(Some(bss_sec.0)).0;
        let st_handle = writer.add_string(b"__cuda_dlink_handle");
        let sym_wrap = writer.reserve_symbol_index(Some(seg_sec.0)).0;
        let st_wrap = writer.add_string(b"__fatbinwrap");
        let num_local_syms = writer.symbol_count();

        let st_global_wrap = global_wrapper_symbol.filter(|s| !s.is_empty()).map(|gsym| {
            writer.reserve_symbol_index(Some(seg_sec.0));
            writer.add_string(gsym.as_bytes())
        });
        let sym_reg_fatbin = writer.reserve_symbol_index(None).0;
        let st_reg = writer.add_string(b"__cudaRegisterFatBinary");
        let sym_reg_end = writer.reserve_symbol_index(None).0;
        let st_reg_end = writer.add_string(b"__cudaRegisterFatBinaryEnd");
        let sym_unreg = writer.reserve_symbol_index(None).0;
        let st_unreg = writer.add_string(b"__cudaUnregisterFatBinary");
        let sym_atexit = writer.reserve_symbol_index(None).0;
        let st_atexit = writer.add_string(b"atexit");

        let cb_syms: Vec<_> = register_callbacks
            .iter()
            .map(|cb| (writer.reserve_symbol_index(None).0, writer.add_string(cb.as_bytes())))
            .collect();

        let symtab_index = writer.reserve_symtab_section_index();
        writer.reserve_strtab_section_index();
        let rela_dtor_sec = (writer.reserve_section_index(), writer.add_section_name(b".rela.text.__cuda_dlink_dtor"));
        let rela_ctor_sec = (writer.reserve_section_index(), writer.add_section_name(b".rela.text.__cuda_dlink_ctor"));
        let rela_init_sec = (writer.reserve_section_index(), writer.add_section_name(b".rela.init_array"));
        let rela_seg_sec = (writer.reserve_section_index(), writer.add_section_name(b".rela.nvFatBinSegment"));
        writer.reserve_shstrtab_section_index();

        let off_dtor = writer.reserve(dtor_code.len(), 16);
        let off_ctor = writer.reserve(ctor_code.len(), 16);
        let off_bss = writer.reserve(0, 8);
        let off_init_array = writer.reserve(8, 8);
        let off_fatbin = writer.reserve(fatbin_bytes.len(), 8);
        let off_seg = writer.reserve(wrapper_bytes.len(), 8);
        let off_gnustack = writer.reserve(0, 1);
        writer.reserve_symtab();
        writer.reserve_strtab();
        let off_rela_dtor = writer.reserve_relocations(dtor_relocs.len(), true);
        let off_rela_ctor = writer.reserve_relocations(ctor_relocs.len(), true);
        let off_rela_init = writer.reserve_relocations(1, true);
        let off_rela_seg = writer.reserve_relocations(1, true);
        writer.reserve_shstrtab();
        writer.reserve_section_headers();

        writer
            .write_file_header(&FileHeader {
                os_abi: ELFOSABI_GNU,
                abi_version: 0,
                e_type: ET_REL,
                e_machine: host_arch.e_machine(),
                e_entry: 0,
                e_flags: 0,
            })
            .expect("infallible Vec buffer");

        writer.write_align(16);
        writer.write(&dtor_code);
        writer.write_align(16);
        writer.write(&ctor_code);
        writer.write_align(8);
        writer.write_align(8);
        writer.write(&0u64.to_le_bytes());
        writer.write_align(8);
        writer.write(&fatbin_bytes);
        writer.write_align(8);
        writer.write(&wrapper_bytes);

        writer.write_null_symbol();
        writer.write_symbol(&fat_sym(None, Some(fatbin_sec.0), STB_LOCAL, STT_SECTION, 0));
        writer.write_symbol(&fat_sym(Some(st_dtor), Some(dtor_sec.0), STB_LOCAL, STT_FUNC, dtor_code.len() as u64));
        writer.write_symbol(&fat_sym(Some(st_ctor), Some(ctor_sec.0), STB_LOCAL, STT_FUNC, ctor_code.len() as u64));
        writer.write_symbol(&fat_sym(Some(st_handle), Some(bss_sec.0), STB_LOCAL, STT_OBJECT, 8));
        writer.write_symbol(&fat_sym(Some(st_wrap), Some(seg_sec.0), STB_LOCAL, STT_OBJECT, 24));
        if let Some(st_g) = st_global_wrap {
            writer.write_symbol(&fat_sym(Some(st_g), Some(seg_sec.0), STB_GLOBAL, STT_OBJECT, 24));
        }
        for st_undef in [st_reg, st_reg_end, st_unreg, st_atexit]
            .into_iter()
            .chain(cb_syms.iter().map(|&(_, s)| s))
        {
            writer.write_symbol(&fat_sym(Some(st_undef), None, STB_GLOBAL, STT_NOTYPE, 0));
        }
        writer.write_strtab();

        let resolve_target = |t: DlinkSymTarget| -> u32 {
            match t {
                DlinkSymTarget::Handle => sym_handle,
                DlinkSymTarget::Wrap => sym_wrap,
                DlinkSymTarget::Dtor => sym_dtor,
                DlinkSymTarget::RegFatbin => sym_reg_fatbin,
                DlinkSymTarget::RegFatbinEnd => sym_reg_end,
                DlinkSymTarget::UnregFatbin => sym_unreg,
                DlinkSymTarget::Atexit => sym_atexit,
                DlinkSymTarget::Callback(i) => cb_syms[i].0,
            }
        };
        for rels in [&dtor_relocs, &ctor_relocs] {
            writer.write_align_relocation();
            for r in rels {
                writer.write_relocation(
                    true,
                    &Rel { r_offset: r.offset, r_sym: resolve_target(r.target), r_type: r.r_type, r_addend: r.addend },
                );
            }
        }
        for (off, sym) in [(0u64, sym_ctor), (8u64, sym_fatbin_sec)] {
            writer.write_align_relocation();
            writer.write_relocation(true, &Rel { r_offset: off, r_sym: sym, r_type: abs64, r_addend: 0 });
        }
        writer.write_shstrtab();

        writer.write_null_section_header();
        writer.write_section_header(&fat_shdr(dtor_sec.1, SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, off_dtor, dtor_code.len() as u64, 16, 0));
        writer.write_section_header(&fat_shdr(ctor_sec.1, SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, off_ctor, ctor_code.len() as u64, 16, 0));
        writer.write_section_header(&fat_shdr(bss_sec.1, SHT_NOBITS, SHF_ALLOC | SHF_WRITE, off_bss, 8, 8, 0));
        writer.write_section_header(&fat_shdr(init_array_sec.1, SHT_INIT_ARRAY, SHF_ALLOC | SHF_WRITE, off_init_array, 8, 8, 8));
        writer.write_section_header(&fat_shdr(fatbin_sec.1, SHT_PROGBITS, SHF_ALLOC | SHF_GNU_RETAIN, off_fatbin, fatbin_bytes.len() as u64, 8, 0));
        writer.write_section_header(&fat_shdr(seg_sec.1, SHT_PROGBITS, SHF_ALLOC | SHF_WRITE | SHF_GNU_RETAIN, off_seg, wrapper_bytes.len() as u64, 8, 0));
        writer.write_section_header(&fat_shdr(gnustack_sec.1, SHT_PROGBITS, 0, off_gnustack, 0, 1, 0));
        writer.write_symtab_section_header(num_local_syms);
        writer.write_strtab_section_header();
        writer.write_relocation_section_header(rela_dtor_sec.1, dtor_sec.0, symtab_index, off_rela_dtor, dtor_relocs.len(), true);
        writer.write_relocation_section_header(rela_ctor_sec.1, ctor_sec.0, symtab_index, off_rela_ctor, ctor_relocs.len(), true);
        writer.write_relocation_section_header(rela_init_sec.1, init_array_sec.0, symtab_index, off_rela_init, 1, true);
        writer.write_relocation_section_header(rela_seg_sec.1, seg_sec.0, symtab_index, off_rela_seg, 1, true);
        writer.write_shstrtab_section_header();
        debug_assert_eq!(writer.reserved_len(), writer.len());
    }

    Ok(out)
}

/// High-level `-fgpu-rdc` device linker (`nvcc -dlink` equivalent):
/// 1. Extracts `ptxas -c` relocatable cubins from `__nv_relfatbin` across `rdc_elf_objects`,
/// 2. Collects every per-TU `__gpucc_register_rdc_*` callback symbol,
/// 3. Links all relocatable cubins into one executable device cubin via `nvlink -arch=<sm_arch>`,
/// 4. Packages the linked cubin + `.init_array` runtime registration constructor into `dlink.o`.
pub fn device_link_rdc_elf_objects(
    nvlink_bin: &Path,
    sm_arch: &str,
    sm_number: u32,
    host_arch: HostElfArch,
    rdc_elf_objects: &[&[u8]],
    scrub_nix_paths: bool,
) -> Result<Vec<u8>, String> {
    let mut cubins = Vec::new();
    let mut callbacks = Vec::new();

    for elf in rdc_elf_objects {
        if let Some(info) = extract_rdc_info_from_elf_object(elf)? {
            for ent in info.entries {
                if ent.kind == FatbinImageKind::ElfCubin
                    && (ent.header.sm_arch == sm_number || sm_number == 0)
                {
                    cubins.push(ent.payload);
                }
            }
            for cb in info.register_callbacks {
                if !callbacks.contains(&cb) {
                    callbacks.push(cb);
                }
            }
        }
    }

    if cubins.is_empty() {
        return Err(format!(
            "no `__nv_relfatbin` ELF cubins found for `sm_{sm_number}` across {} input object(s)",
            rdc_elf_objects.len()
        ));
    }

    let linked_cubin = link_rdc_cubins_with_nvlink(nvlink_bin, sm_arch, &cubins, scrub_nix_paths)?;
    let images = [FatbinImage::cubin(sm_number, linked_cubin)];
    pack_fatbin_elf_with_init_array(
        &images,
        host_arch,
        &callbacks,
        Some("__gpucc_rdc_fatbin_wrapper"),
        scrub_nix_paths,
    )
    .map_err(|e| format!("failed packaging RDC device-linked fatbin object: {e}"))
}

#[derive(Copy, Clone)]
enum DlinkSymTarget {
    Handle,
    Wrap,
    Dtor,
    RegFatbin,
    RegFatbinEnd,
    UnregFatbin,
    Atexit,
    Callback(usize),
}

struct DlinkReloc {
    offset: u64,
    r_type: u32,
    target: DlinkSymTarget,
    addend: i64,
}

fn encode_dlink_ctor_dtor_code(
    host_arch: HostElfArch,
    register_callbacks: &[String],
) -> (Vec<u8>, Vec<DlinkReloc>, Vec<u8>, Vec<DlinkReloc>) {
    match host_arch {
        HostElfArch::AArch64 => {
            let push_w = |buf: &mut Vec<u8>, w: u32| buf.extend_from_slice(&w.to_le_bytes());

            // `__cuda_dlink_dtor`
            let mut dtor = Vec::with_capacity(32);
            let mut dtor_rel = Vec::new();
            push_w(&mut dtor, 0xA9BF_7BFD); // stp x29, x30, [sp, #-16]!
            push_w(&mut dtor, 0x9100_03FD); // mov x29, sp
            dtor_rel.push(DlinkReloc {
                offset: dtor.len() as u64,
                r_type: R_AARCH64_ADR_PREL_PG_HI21,
                target: DlinkSymTarget::Handle,
                addend: 0,
            });
            push_w(&mut dtor, 0x9000_0000); // adrp x0, __cuda_dlink_handle
            dtor_rel.push(DlinkReloc {
                offset: dtor.len() as u64,
                r_type: R_AARCH64_ADD_ABS_LO12_NC,
                target: DlinkSymTarget::Handle,
                addend: 0,
            });
            push_w(&mut dtor, 0x9100_0000); // add x0, x0, :lo12:__cuda_dlink_handle
            push_w(&mut dtor, 0xF940_0000); // ldr x0, [x0]
            dtor_rel.push(DlinkReloc {
                offset: dtor.len() as u64,
                r_type: R_AARCH64_CALL26,
                target: DlinkSymTarget::UnregFatbin,
                addend: 0,
            });
            push_w(&mut dtor, 0x9400_0000); // bl __cudaUnregisterFatBinary
            push_w(&mut dtor, 0xA8C1_7BFD); // ldp x29, x30, [sp], #16
            push_w(&mut dtor, 0xD65F_03C0); // ret

            // `__cuda_dlink_ctor`
            let mut ctor = Vec::with_capacity(80 + register_callbacks.len() * 8);
            let mut ctor_rel = Vec::new();
            push_w(&mut ctor, 0xA9BE_7BFD); // stp x29, x30, [sp, #-32]!
            push_w(&mut ctor, 0x9100_03FD); // mov x29, sp
            push_w(&mut ctor, 0xF900_0BF3); // str x19, [sp, #16]

            ctor_rel.push(DlinkReloc {
                offset: ctor.len() as u64,
                r_type: R_AARCH64_ADR_PREL_PG_HI21,
                target: DlinkSymTarget::Wrap,
                addend: 0,
            });
            push_w(&mut ctor, 0x9000_0000); // adrp x0, __fatbinwrap
            ctor_rel.push(DlinkReloc {
                offset: ctor.len() as u64,
                r_type: R_AARCH64_ADD_ABS_LO12_NC,
                target: DlinkSymTarget::Wrap,
                addend: 0,
            });
            push_w(&mut ctor, 0x9100_0000); // add x0, x0, :lo12:__fatbinwrap
            ctor_rel.push(DlinkReloc {
                offset: ctor.len() as u64,
                r_type: R_AARCH64_CALL26,
                target: DlinkSymTarget::RegFatbin,
                addend: 0,
            });
            push_w(&mut ctor, 0x9400_0000); // bl __cudaRegisterFatBinary
            push_w(&mut ctor, 0xAA00_03F3); // mov x19, x0

            ctor_rel.push(DlinkReloc {
                offset: ctor.len() as u64,
                r_type: R_AARCH64_ADR_PREL_PG_HI21,
                target: DlinkSymTarget::Handle,
                addend: 0,
            });
            push_w(&mut ctor, 0x9000_0001); // adrp x1, __cuda_dlink_handle
            ctor_rel.push(DlinkReloc {
                offset: ctor.len() as u64,
                r_type: R_AARCH64_ADD_ABS_LO12_NC,
                target: DlinkSymTarget::Handle,
                addend: 0,
            });
            push_w(&mut ctor, 0x9100_0021); // add x1, x1, :lo12:__cuda_dlink_handle
            push_w(&mut ctor, 0xF900_0033); // str x19, [x1]

            for cb_i in 0..register_callbacks.len() {
                push_w(&mut ctor, 0xAA13_03E0); // mov x0, x19
                ctor_rel.push(DlinkReloc {
                    offset: ctor.len() as u64,
                    r_type: R_AARCH64_CALL26,
                    target: DlinkSymTarget::Callback(cb_i),
                    addend: 0,
                });
                push_w(&mut ctor, 0x9400_0000); // bl __gpucc_register_rdc_*
            }

            push_w(&mut ctor, 0xAA13_03E0); // mov x0, x19
            ctor_rel.push(DlinkReloc {
                offset: ctor.len() as u64,
                r_type: R_AARCH64_CALL26,
                target: DlinkSymTarget::RegFatbinEnd,
                addend: 0,
            });
            push_w(&mut ctor, 0x9400_0000); // bl __cudaRegisterFatBinaryEnd

            ctor_rel.push(DlinkReloc {
                offset: ctor.len() as u64,
                r_type: R_AARCH64_ADR_PREL_PG_HI21,
                target: DlinkSymTarget::Dtor,
                addend: 0,
            });
            push_w(&mut ctor, 0x9000_0000); // adrp x0, __cuda_dlink_dtor
            ctor_rel.push(DlinkReloc {
                offset: ctor.len() as u64,
                r_type: R_AARCH64_ADD_ABS_LO12_NC,
                target: DlinkSymTarget::Dtor,
                addend: 0,
            });
            push_w(&mut ctor, 0x9100_0000); // add x0, x0, :lo12:__cuda_dlink_dtor
            ctor_rel.push(DlinkReloc {
                offset: ctor.len() as u64,
                r_type: R_AARCH64_CALL26,
                target: DlinkSymTarget::Atexit,
                addend: 0,
            });
            push_w(&mut ctor, 0x9400_0000); // bl atexit

            push_w(&mut ctor, 0xF940_0BF3); // ldr x19, [sp, #16]
            push_w(&mut ctor, 0xA8C2_7BFD); // ldp x29, x30, [sp], #32
            push_w(&mut ctor, 0xD65F_03C0); // ret

            (dtor, dtor_rel, ctor, ctor_rel)
        }
        HostElfArch::X86_64 => {
            // `__cuda_dlink_dtor`
            let mut dtor = Vec::with_capacity(24);
            let mut dtor_rel = Vec::new();
            dtor.push(0x55); // push rbp
            dtor.extend_from_slice(&[0x48, 0x89, 0xE5]); // mov rbp, rsp
            dtor.extend_from_slice(&[0x48, 0x8B, 0x3D]); // mov rdi, [rip + disp32]
            dtor_rel.push(DlinkReloc {
                offset: dtor.len() as u64,
                r_type: R_X86_64_PC32,
                target: DlinkSymTarget::Handle,
                addend: -4,
            });
            dtor.extend_from_slice(&0i32.to_le_bytes());
            dtor.push(0xE8); // call __cudaUnregisterFatBinary
            dtor_rel.push(DlinkReloc {
                offset: dtor.len() as u64,
                r_type: R_X86_64_PLT32,
                target: DlinkSymTarget::UnregFatbin,
                addend: -4,
            });
            dtor.extend_from_slice(&0i32.to_le_bytes());
            dtor.push(0x5D); // pop rbp
            dtor.push(0xC3); // ret

            // `__cuda_dlink_ctor`
            let mut ctor = Vec::with_capacity(64 + register_callbacks.len() * 8);
            let mut ctor_rel = Vec::new();
            ctor.push(0x55); // push rbp
            ctor.extend_from_slice(&[0x48, 0x89, 0xE5]); // mov rbp, rsp
            ctor.push(0x53); // push rbx
            ctor.extend_from_slice(&[0x48, 0x83, 0xEC, 0x08]); // sub rsp, 8

            ctor.extend_from_slice(&[0x48, 0x8D, 0x3D]); // lea rdi, [rip + __fatbinwrap]
            ctor_rel.push(DlinkReloc {
                offset: ctor.len() as u64,
                r_type: R_X86_64_PC32,
                target: DlinkSymTarget::Wrap,
                addend: -4,
            });
            ctor.extend_from_slice(&0i32.to_le_bytes());

            ctor.push(0xE8); // call __cudaRegisterFatBinary
            ctor_rel.push(DlinkReloc {
                offset: ctor.len() as u64,
                r_type: R_X86_64_PLT32,
                target: DlinkSymTarget::RegFatbin,
                addend: -4,
            });
            ctor.extend_from_slice(&0i32.to_le_bytes());

            ctor.extend_from_slice(&[0x48, 0x89, 0xC3]); // mov rbx, rax
            ctor.extend_from_slice(&[0x48, 0x89, 0x1D]); // mov [rip + __cuda_dlink_handle], rbx
            ctor_rel.push(DlinkReloc {
                offset: ctor.len() as u64,
                r_type: R_X86_64_PC32,
                target: DlinkSymTarget::Handle,
                addend: -4,
            });
            ctor.extend_from_slice(&0i32.to_le_bytes());

            for cb_i in 0..register_callbacks.len() {
                ctor.extend_from_slice(&[0x48, 0x89, 0xDF]); // mov rdi, rbx
                ctor.push(0xE8);
                ctor_rel.push(DlinkReloc {
                    offset: ctor.len() as u64,
                    r_type: R_X86_64_PLT32,
                    target: DlinkSymTarget::Callback(cb_i),
                    addend: -4,
                });
                ctor.extend_from_slice(&0i32.to_le_bytes());
            }

            ctor.extend_from_slice(&[0x48, 0x89, 0xDF]); // mov rdi, rbx
            ctor.push(0xE8); // call __cudaRegisterFatBinaryEnd
            ctor_rel.push(DlinkReloc {
                offset: ctor.len() as u64,
                r_type: R_X86_64_PLT32,
                target: DlinkSymTarget::RegFatbinEnd,
                addend: -4,
            });
            ctor.extend_from_slice(&0i32.to_le_bytes());

            ctor.extend_from_slice(&[0x48, 0x8D, 0x3D]); // lea rdi, [rip + __cuda_dlink_dtor]
            ctor_rel.push(DlinkReloc {
                offset: ctor.len() as u64,
                r_type: R_X86_64_PC32,
                target: DlinkSymTarget::Dtor,
                addend: -4,
            });
            ctor.extend_from_slice(&0i32.to_le_bytes());

            ctor.push(0xE8); // call atexit
            ctor_rel.push(DlinkReloc {
                offset: ctor.len() as u64,
                r_type: R_X86_64_PLT32,
                target: DlinkSymTarget::Atexit,
                addend: -4,
            });
            ctor.extend_from_slice(&0i32.to_le_bytes());

            ctor.extend_from_slice(&[0x48, 0x83, 0xC4, 0x08]); // add rsp, 8
            ctor.push(0x5B); // pop rbx
            ctor.push(0x5D); // pop rbp
            ctor.push(0xC3); // ret

            (dtor, dtor_rel, ctor, ctor_rel)
        }
    }
}
