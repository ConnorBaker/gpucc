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
const ELFMAG: [u8; 4] = [0x7f, b'E', b'L', b'F'];
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const EV_CURRENT: u8 = 1;
// `SHF_GNU_RETAIN` (`0x0020_0000`) lies in `SHF_MASKOS`; GNU Binutils `ld --gc-sections`
// and `readelf` only interpret `0x0020_0000` as `SHF_GNU_RETAIN` when `EI_OSABI == ELFOSABI_GNU (3)`.
pub const ELFOSABI_GNU: u8 = 3;
const ET_REL: u16 = 1;

pub const EM_X86_64: u16 = 62;
pub const EM_AARCH64: u16 = 183;

pub const R_X86_64_64: u32 = 1;
pub const R_AARCH64_ABS64: u32 = 257;

const SHT_NULL: u32 = 0;
const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;

pub const SHF_WRITE: u64 = 0x1;
pub const SHF_ALLOC: u64 = 0x2;
const SHF_INFO_LINK: u64 = 0x40;
pub const SHF_GNU_RETAIN: u64 = 0x0020_0000;

const STB_LOCAL: u8 = 0;
const STB_GLOBAL: u8 = 1;
const STT_OBJECT: u8 = 1;
const STT_SECTION: u8 = 3;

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
// ELF64 `ET_REL` `.o` Packager (`EM_AARCH64` & `EM_X86_64`)
// ============================================================
struct StrtabBuilder {
    buf: Vec<u8>,
}

impl StrtabBuilder {
    fn new() -> Self {
        Self { buf: vec![0] }
    }

    fn push(&mut self, s: &str) -> u32 {
        if s.is_empty() {
            return 0;
        }
        let off = self.buf.len() as u32;
        self.buf.extend_from_slice(s.as_bytes());
        self.buf.push(0);
        off
    }
}

fn align_vec(buf: &mut Vec<u8>, align: usize) -> u64 {
    if align > 1 {
        let rem = buf.len() % align;
        if rem != 0 {
            buf.resize(buf.len() + (align - rem), 0);
        }
    }
    buf.len() as u64
}

fn push_elf64_sym(
    buf: &mut Vec<u8>,
    st_name: u32,
    st_bind: u8,
    st_type: u8,
    st_shndx: u16,
    st_value: u64,
    st_size: u64,
) {
    buf.extend_from_slice(&st_name.to_le_bytes());
    buf.push((st_bind << 4) | (st_type & 0x0f));
    buf.push(0); // st_other = STV_DEFAULT
    buf.extend_from_slice(&st_shndx.to_le_bytes());
    buf.extend_from_slice(&st_value.to_le_bytes());
    buf.extend_from_slice(&st_size.to_le_bytes());
}

#[allow(clippy::too_many_arguments)]
fn push_elf64_shdr(
    buf: &mut Vec<u8>,
    sh_name: u32,
    sh_type: u32,
    sh_flags: u64,
    sh_addr: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u64,
    sh_entsize: u64,
) {
    buf.extend_from_slice(&sh_name.to_le_bytes());
    buf.extend_from_slice(&sh_type.to_le_bytes());
    buf.extend_from_slice(&sh_flags.to_le_bytes());
    buf.extend_from_slice(&sh_addr.to_le_bytes());
    buf.extend_from_slice(&sh_offset.to_le_bytes());
    buf.extend_from_slice(&sh_size.to_le_bytes());
    buf.extend_from_slice(&sh_link.to_le_bytes());
    buf.extend_from_slice(&sh_info.to_le_bytes());
    buf.extend_from_slice(&sh_addralign.to_le_bytes());
    buf.extend_from_slice(&sh_entsize.to_le_bytes());
}

/// Package one or more device images into an ELF64 `ET_REL` `.o` object file compatible with
/// NVIDIA `cuobjdump`, GNU `ld` / `lld`, and `gpucc-ld`.
pub fn pack_fatbin_elf_object(
    images: &[FatbinImage],
    opts: &FatbinPackOptions,
) -> Result<Vec<u8>, FatbinError> {
    let fatbin_bytes = build_fatbin_container(images, opts.scrub_nix_store_paths)?;
    let wrapper_bytes = CudaFatBinaryWrapper::new().to_le_bytes();

    let fatbin_sec_name = if opts.rdc {
        "__nv_relfatbin"
    } else {
        ".nv_fatbin"
    };

    let module_id_bytes: Option<Vec<u8>> = if opts.rdc {
        let id_str = match &opts.module_id {
            Some(custom) => custom.clone(),
            None => {
                let digest = hash128_domain(b"gpucc.nv_module_id.v1", &fatbin_bytes);
                format!("_{}", digest.low64_hex())
            }
        };
        let mut raw = id_str.into_bytes();
        if !raw.ends_with(&[0]) {
            raw.push(0);
        }
        Some(raw)
    } else {
        None
    };

    // Build `.shstrtab` & `.strtab`.
    let mut shstrtab = StrtabBuilder::new();
    let sh_name_fatbin = shstrtab.push(fatbin_sec_name);
    let sh_name_mod_id = if opts.rdc {
        shstrtab.push("__nv_module_id")
    } else {
        0
    };
    let sh_name_segment = shstrtab.push(".nvFatBinSegment");
    let sh_name_rela = shstrtab.push(".rela.nvFatBinSegment");
    let sh_name_gnustack = shstrtab.push(".note.GNU-stack");
    let sh_name_symtab = shstrtab.push(".symtab");
    let sh_name_strtab = shstrtab.push(".strtab");
    let sh_name_shstrtab = shstrtab.push(".shstrtab");

    let fat_shndx: u16 = 1;
    let mod_shndx: u16 = 2;
    let seg_shndx: u16 = if opts.rdc { 3 } else { 2 };
    let sym_shndx: u32 = if opts.rdc { 6 } else { 5 };
    let str_shndx: u32 = sym_shndx + 1;
    let shstr_shndx: u16 = (str_shndx + 1) as u16;
    let total_sections: u16 = shstr_shndx + 1;

    // Build `.symtab` (all STB_LOCAL entries precede any STB_GLOBAL entry per ELF spec).
    let mut strtab = StrtabBuilder::new();
    let mut symtab_bytes = Vec::with_capacity(24 * 6);
    push_elf64_sym(&mut symtab_bytes, 0, STB_LOCAL, 0, 0, 0, 0);
    let fatbin_sec_sym_idx: u64 = 1;
    push_elf64_sym(&mut symtab_bytes, 0, STB_LOCAL, STT_SECTION, fat_shndx, 0, 0);
    push_elf64_sym(&mut symtab_bytes, 0, STB_LOCAL, STT_SECTION, seg_shndx, 0, 0);
    let mut num_local_syms: u32 = 3;

    if let Some(mod_bytes) = &module_id_bytes {
        push_elf64_sym(&mut symtab_bytes, 0, STB_LOCAL, STT_SECTION, mod_shndx, 0, 0);
        let mod_sym_name = strtab.push("__nv_module_id_str");
        push_elf64_sym(
            &mut symtab_bytes,
            mod_sym_name,
            STB_LOCAL,
            STT_OBJECT,
            mod_shndx,
            0,
            mod_bytes.len() as u64,
        );
        num_local_syms += 2;
    }

    let local_wrap_name = strtab.push("__fatbinwrap");
    push_elf64_sym(
        &mut symtab_bytes,
        local_wrap_name,
        STB_LOCAL,
        STT_OBJECT,
        seg_shndx,
        0,
        wrapper_bytes.len() as u64,
    );
    num_local_syms += 1;

    if let Some(global_sym) = &opts.global_wrapper_symbol {
        let global_name = strtab.push(global_sym);
        push_elf64_sym(
            &mut symtab_bytes,
            global_name,
            STB_GLOBAL,
            STT_OBJECT,
            seg_shndx,
            0,
            wrapper_bytes.len() as u64,
        );
    }

    // Build `.rela.nvFatBinSegment`: 1 relocation patching `wrapper.data` (+8) -> `fatbin + 0`.
    let mut rela_bytes = Vec::with_capacity(24);
    let r_offset: u64 = 8;
    let r_info: u64 = (fatbin_sec_sym_idx << 32) | (opts.host_arch.abs64_reloc_type() as u64);
    let r_addend: i64 = 0;
    rela_bytes.extend_from_slice(&r_offset.to_le_bytes());
    rela_bytes.extend_from_slice(&r_info.to_le_bytes());
    rela_bytes.extend_from_slice(&r_addend.to_le_bytes());

    // Assemble ELF64 file image (64-byte Elf64_Ehdr placeholder at offset 0).
    let mut out = vec![0u8; 64];

    let off_fatbin = align_vec(&mut out, 8);
    out.extend_from_slice(&fatbin_bytes);

    let (off_mod, len_mod) = if let Some(mod_bytes) = &module_id_bytes {
        let off = align_vec(&mut out, 32);
        out.extend_from_slice(mod_bytes);
        (off, mod_bytes.len() as u64)
    } else {
        (0, 0)
    };

    let off_segment = align_vec(&mut out, 8);
    out.extend_from_slice(&wrapper_bytes);

    let off_rela = align_vec(&mut out, 8);
    out.extend_from_slice(&rela_bytes);

    let off_gnustack = out.len() as u64;

    let off_symtab = align_vec(&mut out, 8);
    out.extend_from_slice(&symtab_bytes);

    let off_strtab = out.len() as u64;
    out.extend_from_slice(&strtab.buf);

    let off_shstrtab = out.len() as u64;
    out.extend_from_slice(&shstrtab.buf);

    let off_shdrs = align_vec(&mut out, 8);
    let mut shdrs = Vec::with_capacity((total_sections as usize) * 64);

    // [0] SHT_NULL
    push_elf64_shdr(&mut shdrs, 0, SHT_NULL, 0, 0, 0, 0, 0, 0, 0, 0);
    // [1] .nv_fatbin or __nv_relfatbin (`SHF_ALLOC | SHF_GNU_RETAIN`)
    push_elf64_shdr(
        &mut shdrs,
        sh_name_fatbin,
        SHT_PROGBITS,
        SHF_ALLOC | SHF_GNU_RETAIN,
        0,
        off_fatbin,
        fatbin_bytes.len() as u64,
        0,
        0,
        8,
        0,
    );
    // [2] optional 32B-aligned __nv_module_id (`SHF_ALLOC | SHF_GNU_RETAIN`)
    if opts.rdc {
        push_elf64_shdr(
            &mut shdrs,
            sh_name_mod_id,
            SHT_PROGBITS,
            SHF_ALLOC | SHF_GNU_RETAIN,
            0,
            off_mod,
            len_mod,
            0,
            0,
            32,
            0,
        );
    }
    // .nvFatBinSegment (`SHF_ALLOC | SHF_WRITE | SHF_GNU_RETAIN` — avoids DT_TEXTREL in `-shared -z text`!)
    push_elf64_shdr(
        &mut shdrs,
        sh_name_segment,
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE | SHF_GNU_RETAIN,
        0,
        off_segment,
        wrapper_bytes.len() as u64,
        0,
        0,
        8,
        0,
    );
    // .rela.nvFatBinSegment
    push_elf64_shdr(
        &mut shdrs,
        sh_name_rela,
        SHT_RELA,
        SHF_INFO_LINK,
        0,
        off_rela,
        rela_bytes.len() as u64,
        sym_shndx,
        seg_shndx as u32,
        8,
        24,
    );
    // .note.GNU-stack (`sh_flags = 0`, non-executable stack for glibc 2.41+ `dlopen`!)
    push_elf64_shdr(
        &mut shdrs,
        sh_name_gnustack,
        SHT_PROGBITS,
        0,
        0,
        off_gnustack,
        0,
        0,
        0,
        1,
        0,
    );
    // .symtab
    push_elf64_shdr(
        &mut shdrs,
        sh_name_symtab,
        SHT_SYMTAB,
        0,
        0,
        off_symtab,
        symtab_bytes.len() as u64,
        str_shndx,
        num_local_syms,
        8,
        24,
    );
    // .strtab
    push_elf64_shdr(
        &mut shdrs,
        sh_name_strtab,
        SHT_STRTAB,
        0,
        0,
        off_strtab,
        strtab.buf.len() as u64,
        0,
        0,
        1,
        0,
    );
    // .shstrtab
    push_elf64_shdr(
        &mut shdrs,
        sh_name_shstrtab,
        SHT_STRTAB,
        0,
        0,
        off_shstrtab,
        shstrtab.buf.len() as u64,
        0,
        0,
        1,
        0,
    );

    out.extend_from_slice(&shdrs);

    // Populate 64-byte `Elf64_Ehdr` at offset 0.
    out[0..4].copy_from_slice(&ELFMAG);
    out[4] = ELFCLASS64;
    out[5] = ELFDATA2LSB;
    out[6] = EV_CURRENT;
    out[7] = ELFOSABI_GNU;
    out[16..18].copy_from_slice(&ET_REL.to_le_bytes());
    out[18..20].copy_from_slice(&opts.host_arch.e_machine().to_le_bytes());
    out[20..24].copy_from_slice(&(EV_CURRENT as u32).to_le_bytes());
    out[40..48].copy_from_slice(&off_shdrs.to_le_bytes());
    out[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    out[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    out[60..62].copy_from_slice(&total_sections.to_le_bytes());
    out[62..64].copy_from_slice(&shstr_shndx.to_le_bytes());

    Ok(out)
}
