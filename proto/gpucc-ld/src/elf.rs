//! ELF64 constants & Pod types backed by `object::elf`, safe binary helpers, and error types.

use std::fmt;
use std::io;
use std::mem::size_of;

pub use object::elf::{
    ELFCLASS64, ELFDATA2LSB, ELFMAG, ELFOSABI_GNU, ELFOSABI_NONE, EM_AARCH64, EM_X86_64, ET_DYN,
    ET_EXEC, ET_REL, EV_CURRENT, GRP_COMDAT, Ident, NT_GNU_BUILD_ID, PF_R, PF_W, PF_X, PT_DYNAMIC,
    PT_GNU_EH_FRAME, PT_GNU_RELRO, PT_GNU_STACK, PT_INTERP, PT_LOAD, PT_NOTE, PT_PHDR, PT_TLS,
    R_AARCH64_ABS32, R_AARCH64_ABS64, R_AARCH64_ADD_ABS_LO12_NC, R_AARCH64_ADR_GOT_PAGE,
    R_AARCH64_ADR_PREL_LO21, R_AARCH64_ADR_PREL_PG_HI21, R_AARCH64_ADR_PREL_PG_HI21_NC,
    R_AARCH64_CALL26, R_AARCH64_CONDBR19, R_AARCH64_COPY, R_AARCH64_GLOB_DAT,
    R_AARCH64_IRELATIVE, R_AARCH64_JUMP26, R_AARCH64_JUMP_SLOT, R_AARCH64_LD64_GOT_LO12_NC,
    R_AARCH64_LDST8_ABS_LO12_NC, R_AARCH64_LDST16_ABS_LO12_NC, R_AARCH64_LDST32_ABS_LO12_NC,
    R_AARCH64_LDST64_ABS_LO12_NC, R_AARCH64_LDST128_ABS_LO12_NC, R_AARCH64_NONE, R_AARCH64_PREL32,
    R_AARCH64_PREL64, R_AARCH64_RELATIVE, R_AARCH64_TLS_DTPMOD, R_AARCH64_TLS_DTPREL,
    R_AARCH64_TLSDESC, R_AARCH64_TLSDESC_ADD_LO12, R_AARCH64_TLSDESC_ADR_PAGE21,
    R_AARCH64_TLSDESC_CALL, R_AARCH64_TLSDESC_LD64_LO12, R_AARCH64_TLSGD_ADD_LO12_NC,
    R_AARCH64_TLSGD_ADR_PAGE21, R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21,
    R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC, R_AARCH64_TLSLE_ADD_TPREL_HI12,
    R_AARCH64_TLSLE_ADD_TPREL_LO12, R_AARCH64_TLSLE_ADD_TPREL_LO12_NC, R_X86_64_32, R_X86_64_32S,
    R_X86_64_64, R_X86_64_COPY, R_X86_64_DTPMOD64, R_X86_64_DTPOFF32, R_X86_64_DTPOFF64,
    R_X86_64_GLOB_DAT, R_X86_64_GOT32, R_X86_64_GOT64, R_X86_64_GOTOFF64, R_X86_64_GOTPC32,
    R_X86_64_GOTPC32_TLSDESC, R_X86_64_GOTPC64, R_X86_64_GOTPCREL, R_X86_64_GOTPCREL64,
    R_X86_64_GOTPCRELX, R_X86_64_GOTTPOFF, R_X86_64_IRELATIVE, R_X86_64_JUMP_SLOT, R_X86_64_NONE,
    R_X86_64_PC32, R_X86_64_PC64, R_X86_64_PLT32, R_X86_64_PLTOFF64, R_X86_64_RELATIVE,
    R_X86_64_REX_GOTPCRELX, R_X86_64_TLSDESC, R_X86_64_TLSDESC_CALL, R_X86_64_TLSGD,
    R_X86_64_TLSLD, R_X86_64_TPOFF32, R_X86_64_TPOFF64, SHN_ABS, SHN_COMMON, SHN_LORESERVE,
    SHN_UNDEF, SHN_XINDEX, SHT_DYNAMIC, SHT_DYNSYM, SHT_FINI_ARRAY, SHT_GNU_HASH, SHT_GNU_VERDEF,
    SHT_GNU_VERNEED, SHT_GNU_VERSYM, SHT_GROUP, SHT_HASH, SHT_INIT_ARRAY, SHT_NOBITS, SHT_NOTE,
    SHT_NULL, SHT_PREINIT_ARRAY, SHT_PROGBITS, SHT_REL, SHT_RELA, SHT_STRTAB, SHT_SYMTAB,
    SHT_SYMTAB_SHNDX, SHT_X86_64_UNWIND, STB_GLOBAL, STB_GNU_UNIQUE, STB_LOCAL, STB_WEAK,
    STT_COMMON, STT_FILE, STT_FUNC, STT_GNU_IFUNC, STT_NOTYPE, STT_OBJECT, STT_SECTION, STT_TLS,
    STV_DEFAULT, STV_HIDDEN, STV_INTERNAL, STV_PROTECTED,
};
pub use object::pod::{bytes_of, bytes_of_slice, from_bytes, slice_from_all_bytes, slice_from_bytes};
pub use object::{I64, LittleEndian, U16, U32, U64};

pub type Elf64Ehdr = object::elf::FileHeader64<LittleEndian>;
pub type Elf64Phdr = object::elf::ProgramHeader64<LittleEndian>;
pub type Elf64Shdr = object::elf::SectionHeader64<LittleEndian>;
pub type Elf64Sym = object::elf::Sym64<LittleEndian>;
pub type Elf64Rela = object::elf::Rela64<LittleEndian>;
pub type Elf64Dyn = object::elf::Dyn64<LittleEndian>;
pub type Elf64Nhdr = object::elf::NoteHeader64<LittleEndian>;
pub type Elf64Verdef = object::elf::Verdef<LittleEndian>;
pub type Elf64Verdaux = object::elf::Verdaux<LittleEndian>;
pub type Elf64Verneed = object::elf::Verneed<LittleEndian>;
pub type Elf64Vernaux = object::elf::Vernaux<LittleEndian>;

pub const ELF64_EHDR_SIZE: usize = size_of::<Elf64Ehdr>();
pub const ELF64_PHDR_SIZE: usize = size_of::<Elf64Phdr>();
pub const ELF64_SHDR_SIZE: usize = size_of::<Elf64Shdr>();
pub const ELF64_SYM_SIZE: usize = size_of::<Elf64Sym>();
pub const ELF64_RELA_SIZE: usize = size_of::<Elf64Rela>();
pub const ELF64_DYN_SIZE: usize = size_of::<Elf64Dyn>();

// ELF64 64-bit widened section flags & dynamic tags (`object::elf` defines these as `u32` for ELF32/64 sharing)
pub const SHF_WRITE: u64 = object::elf::SHF_WRITE as u64;
pub const SHF_ALLOC: u64 = object::elf::SHF_ALLOC as u64;
pub const SHF_EXECINSTR: u64 = object::elf::SHF_EXECINSTR as u64;
pub const SHF_MERGE: u64 = object::elf::SHF_MERGE as u64;
pub const SHF_STRINGS: u64 = object::elf::SHF_STRINGS as u64;
pub const SHF_INFO_LINK: u64 = object::elf::SHF_INFO_LINK as u64;
pub const SHF_GROUP: u64 = object::elf::SHF_GROUP as u64;
pub const SHF_TLS: u64 = object::elf::SHF_TLS as u64;
pub const SHF_GNU_RETAIN: u64 = object::elf::SHF_GNU_RETAIN as u64;
pub const SHF_X86_64_LARGE: u64 = 0x1000_0000;

pub const DT_NULL: u64 = object::elf::DT_NULL as u64;
pub const DT_NEEDED: u64 = object::elf::DT_NEEDED as u64;
pub const DT_PLTRELSZ: u64 = object::elf::DT_PLTRELSZ as u64;
pub const DT_PLTGOT: u64 = object::elf::DT_PLTGOT as u64;
pub const DT_STRTAB: u64 = object::elf::DT_STRTAB as u64;
pub const DT_SYMTAB: u64 = object::elf::DT_SYMTAB as u64;
pub const DT_RELA: u64 = object::elf::DT_RELA as u64;
pub const DT_RELASZ: u64 = object::elf::DT_RELASZ as u64;
pub const DT_RELAENT: u64 = object::elf::DT_RELAENT as u64;
pub const DT_STRSZ: u64 = object::elf::DT_STRSZ as u64;
pub const DT_SYMENT: u64 = object::elf::DT_SYMENT as u64;
pub const DT_INIT: u64 = object::elf::DT_INIT as u64;
pub const DT_FINI: u64 = object::elf::DT_FINI as u64;
pub const DT_SONAME: u64 = object::elf::DT_SONAME as u64;
pub const DT_RPATH: u64 = object::elf::DT_RPATH as u64;
pub const DT_SYMBOLIC: u64 = object::elf::DT_SYMBOLIC as u64;
pub const DT_PLTREL: u64 = object::elf::DT_PLTREL as u64;
pub const DT_DEBUG: u64 = object::elf::DT_DEBUG as u64;
pub const DT_JMPREL: u64 = object::elf::DT_JMPREL as u64;
pub const DT_BIND_NOW: u64 = object::elf::DT_BIND_NOW as u64;
pub const DT_INIT_ARRAY: u64 = object::elf::DT_INIT_ARRAY as u64;
pub const DT_FINI_ARRAY: u64 = object::elf::DT_FINI_ARRAY as u64;
pub const DT_INIT_ARRAYSZ: u64 = object::elf::DT_INIT_ARRAYSZ as u64;
pub const DT_FINI_ARRAYSZ: u64 = object::elf::DT_FINI_ARRAYSZ as u64;
pub const DT_RUNPATH: u64 = object::elf::DT_RUNPATH as u64;
pub const DT_FLAGS: u64 = object::elf::DT_FLAGS as u64;
pub const DT_GNU_HASH: u64 = object::elf::DT_GNU_HASH as u64;
pub const DT_VERSYM: u64 = object::elf::DT_VERSYM as u64;
pub const DT_RELACOUNT: u64 = object::elf::DT_RELACOUNT as u64;
pub const DT_FLAGS_1: u64 = object::elf::DT_FLAGS_1 as u64;
pub const DT_VERDEF: u64 = object::elf::DT_VERDEF as u64;
pub const DT_VERDEFNUM: u64 = object::elf::DT_VERDEFNUM as u64;
pub const DT_VERNEED: u64 = object::elf::DT_VERNEED as u64;
pub const DT_VERNEEDNUM: u64 = object::elf::DT_VERNEEDNUM as u64;

pub const DF_SYMBOLIC: u64 = object::elf::DF_SYMBOLIC as u64;
pub const DF_BIND_NOW: u64 = object::elf::DF_BIND_NOW as u64;
pub const DF_STATIC_TLS: u64 = object::elf::DF_STATIC_TLS as u64;
pub const DF_1_NOW: u64 = object::elf::DF_1_NOW as u64;
pub const DF_1_PIE: u64 = object::elf::DF_1_PIE as u64;

pub const R_AARCH64_NONE_256: u32 = 256;
pub const R_AARCH64_TLS_TPREL64: u32 = object::elf::R_AARCH64_TLS_TPREL;

// ============================================================
// Target Architecture
// ============================================================
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Arch {
    X86_64,
    AArch64,
}

impl Arch {
    pub fn from_e_machine(m: u16) -> Option<Self> {
        match m {
            EM_X86_64 => Some(Arch::X86_64),
            EM_AARCH64 => Some(Arch::AArch64),
            _ => None,
        }
    }

    pub const fn e_machine(self) -> u16 {
        match self {
            Arch::X86_64 => EM_X86_64,
            Arch::AArch64 => EM_AARCH64,
        }
    }

    pub const fn max_page_align(self) -> u64 {
        match self {
            Arch::X86_64 => 0x1000,
            Arch::AArch64 => 0x10000,
        }
    }

    pub const fn file_page_align(self) -> u64 {
        0x1000
    }

    pub const fn name(self) -> &'static str {
        match self {
            Arch::X86_64 => "EM_X86_64",
            Arch::AArch64 => "EM_AARCH64",
        }
    }

    pub const fn default_dynamic_linker(self) -> &'static str {
        match self {
            Arch::X86_64 => "/lib64/ld-linux-x86-64.so.2",
            Arch::AArch64 => "/lib/ld-linux-aarch64.so.1",
        }
    }
}

// ============================================================
// `-Bsymbolic` / `-Bsymbolic-functions` Mode
// ============================================================
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SymbolicMode {
    #[default]
    None,
    Functions,
    All,
}

// ============================================================
// Unresolved Symbol Policy (`--unresolved-symbols=...`, `-z defs`, `--no-undefined`)
// ============================================================
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum UnresolvedSymbolsPolicy {
    #[default]
    Default,
    IgnoreAll,
    ReportAll,
    IgnoreInObjectFiles,
    IgnoreInSharedLibs,
}

impl UnresolvedSymbolsPolicy {
    pub fn parse(mode: &str) -> Result<Self, String> {
        match mode {
            "ignore-all" => Ok(Self::IgnoreAll),
            "report-all" => Ok(Self::ReportAll),
            "ignore-in-object-files" => Ok(Self::IgnoreInObjectFiles),
            "ignore-in-shared-libs" => Ok(Self::IgnoreInSharedLibs),
            _ => Err(format!(
                "unsupported --unresolved-symbols mode '{mode}' (expected ignore-all, report-all, \
                 ignore-in-object-files, or ignore-in-shared-libs)"
            )),
        }
    }
}

// ============================================================
// Output Artifact Kind (`StaticExec`, `DynamicExec`, `PieExec`, `SharedLib`)
// ============================================================
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum OutputKind {
    #[default]
    StaticExec,
    DynamicExec,
    PieExec,
    SharedLib,
}

impl OutputKind {
    #[inline]
    pub const fn is_dynamic(self) -> bool {
        matches!(
            self,
            OutputKind::DynamicExec | OutputKind::PieExec | OutputKind::SharedLib
        )
    }

    #[inline]
    pub const fn is_pic_or_dso(self) -> bool {
        matches!(self, OutputKind::PieExec | OutputKind::SharedLib)
    }

    #[inline]
    pub const fn is_executable(self) -> bool {
        matches!(
            self,
            OutputKind::StaticExec | OutputKind::DynamicExec | OutputKind::PieExec
        )
    }

    #[inline]
    pub const fn needs_interp(self) -> bool {
        matches!(self, OutputKind::DynamicExec | OutputKind::PieExec)
    }

    #[inline]
    pub const fn e_type(self) -> u16 {
        if self.is_pic_or_dso() {
            ET_DYN
        } else {
            ET_EXEC
        }
    }
}

// ============================================================
// Linker Error Type
// ============================================================
#[derive(Debug)]
pub enum LinkError {
    Io(String, io::Error),
    Parse(String),
    Wave(String),
    NoInputs,
    ArchMismatch {
        expected: Arch,
        found: Arch,
        object: String,
    },
    DuplicateSymbol {
        symbol: String,
        first_obj: String,
        second_obj: String,
    },
    UndefinedSymbol {
        symbol: String,
        referenced_by: String,
    },
    RelocOverflow {
        object: String,
        section: String,
        offset: u64,
        r_type: u32,
        detail: String,
    },
    UnsupportedReloc {
        arch: Arch,
        object: String,
        section: String,
        r_type: u32,
    },
    UnsupportedTls {
        object: String,
        section: String,
    },
    ReadOnlyDynReloc {
        object: String,
        section: String,
        offset: u64,
        r_type: u32,
        symbol: String,
    },
    NonPicSharedRef {
        object: String,
        section: String,
        offset: u64,
        r_type: u32,
        symbol: String,
        detail: String,
    },
    UndefinedVersion {
        object: String,
        symbol: String,
        version: String,
    },
}

impl fmt::Display for LinkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LinkError::Io(ctx, e) => write!(f, "I/O error ({ctx}): {e}"),
            LinkError::Wave(msg) => write!(f, "ELF64 link wave: {msg}"),
            LinkError::Parse(msg) => write!(f, "ELF/archive parse error: {msg}"),
            LinkError::NoInputs => write!(f, "no active ELF object inputs provided"),
            LinkError::ArchMismatch {
                expected,
                found,
                object,
            } => write!(
                f,
                "architecture mismatch in {object}: expected {}, found {}",
                expected.name(),
                found.name()
            ),
            LinkError::DuplicateSymbol {
                symbol,
                first_obj,
                second_obj,
            } => write!(
                f,
                "duplicate symbol '{symbol}': defined in both {first_obj} and {second_obj}"
            ),
            LinkError::UndefinedSymbol {
                symbol,
                referenced_by,
            } => write!(
                f,
                "undefined reference to '{symbol}' (referenced by {referenced_by})"
            ),
            LinkError::RelocOverflow {
                object,
                section,
                offset,
                r_type,
                detail,
            } => write!(
                f,
                "relocation overflow in {object}({section}+0x{offset:x}, type {r_type}): {detail}"
            ),
            LinkError::UnsupportedReloc {
                arch,
                object,
                section,
                r_type,
            } => write!(
                f,
                "unsupported {} relocation type {r_type} in {object}({section})",
                arch.name()
            ),
            LinkError::UnsupportedTls { object, section } => write!(
                f,
                "unsupported thread-local storage (SHF_TLS / STT_TLS) in {object}({section})"
            ),
            LinkError::ReadOnlyDynReloc {
                object,
                section,
                offset,
                r_type,
                symbol,
            } => write!(
                f,
                "can't create dynamic relocation (type {r_type}) against symbol '{symbol}' in \
                 read-only section {object}({section}+0x{offset:x}); recompile with -fPIC"
            ),
            LinkError::NonPicSharedRef {
                object,
                section,
                offset,
                r_type,
                symbol,
                detail,
            } => write!(
                f,
                "relocation type {r_type} in {object}({section}+0x{offset:x}) cannot reference \
                 shared-library symbol '{symbol}': {detail}; recompile with -fPIC"
            ),
            LinkError::UndefinedVersion {
                object,
                symbol,
                version,
            } => write!(
                f,
                "{object}: version node not found for symbol {symbol}@{version} (define \
                 '{version}' in the --version-script)"
            ),
        }
    }
}

impl std::error::Error for LinkError {}

// ============================================================
// Safe Bounds-Checked Binary Readers & Writers
// ============================================================
#[inline]
pub fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, LinkError> {
    let bytes = buf
        .get(off..off.saturating_add(2))
        .ok_or_else(|| LinkError::Parse(format!("out-of-bounds u16 read at 0x{off:x}")))?;
    Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
}

#[inline]
pub fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, LinkError> {
    let bytes = buf
        .get(off..off.saturating_add(4))
        .ok_or_else(|| LinkError::Parse(format!("out-of-bounds u32 read at 0x{off:x}")))?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

#[inline]
pub fn read_u64_le(buf: &[u8], off: usize) -> Result<u64, LinkError> {
    let bytes = buf
        .get(off..off.saturating_add(8))
        .ok_or_else(|| LinkError::Parse(format!("out-of-bounds u64 read at 0x{off:x}")))?;
    Ok(u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]))
}

#[inline]
pub fn read_i64_le(buf: &[u8], off: usize) -> Result<i64, LinkError> {
    Ok(read_u64_le(buf, off)? as i64)
}

#[inline]
pub fn read_u32_be(buf: &[u8], off: usize) -> Result<u32, LinkError> {
    let bytes = buf
        .get(off..off.saturating_add(4))
        .ok_or_else(|| LinkError::Parse(format!("out-of-bounds be32 read at 0x{off:x}")))?;
    Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

#[inline]
pub fn read_u64_be(buf: &[u8], off: usize) -> Result<u64, LinkError> {
    let bytes = buf
        .get(off..off.saturating_add(8))
        .ok_or_else(|| LinkError::Parse(format!("out-of-bounds be64 read at 0x{off:x}")))?;
    Ok(u64::from_be_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]))
}

#[inline]
pub fn read_cstr(strtab: &[u8], off: usize) -> Result<&str, LinkError> {
    if off >= strtab.len() {
        return Err(LinkError::Parse(format!(
            "string table offset 0x{off:x} exceeds size 0x{:x}",
            strtab.len()
        )));
    }
    let tail = &strtab[off..];
    let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
    std::str::from_utf8(&tail[..end])
        .map_err(|e| LinkError::Parse(format!("invalid UTF-8 in ELF string table: {e}")))
}

#[inline]
pub fn write_u16_le(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn write_u32_le(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn write_u64_le(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub const fn align_up(val: u64, align: u64) -> u64 {
    if align <= 1 {
        val
    } else {
        let mask = align - 1;
        (val + mask) & !mask
    }
}

#[inline]
pub const fn normalize_pow2_align(align: u64) -> u64 {
    if align <= 1 {
        1
    } else if align.is_power_of_two() {
        align
    } else {
        align.next_power_of_two()
    }
}

// ============================================================
// ELF String Table Builder & 128-Bit BLAKE3 Merkle Hasher
// ============================================================
pub struct ElfStrtab {
    pub bytes: Vec<u8>,
    interned: rustc_hash::FxHashMap<String, u32>,
}

impl Default for ElfStrtab {
    fn default() -> Self {
        Self::new()
    }
}

impl ElfStrtab {
    #[inline]
    pub fn new() -> Self {
        Self {
            bytes: vec![0],
            interned: rustc_hash::FxHashMap::default(),
        }
    }

    #[inline]
    pub fn push(&mut self, s: &str) -> u32 {
        if s.is_empty() {
            return 0;
        }
        let off = self.bytes.len() as u32;
        self.bytes.extend_from_slice(s.as_bytes());
        self.bytes.push(0);
        off
    }

    #[inline]
    pub fn intern(&mut self, s: &str) -> u32 {
        if s.is_empty() {
            return 0;
        }
        if let Some(&off) = self.interned.get(s) {
            return off;
        }
        let off = self.push(s);
        self.interned.insert(s.to_string(), off);
        off
    }
}

#[derive(Clone)]
pub struct Hasher128(blake3::Hasher);

impl Hasher128 {
    #[inline]
    pub fn new(domain_tag: u64) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(&domain_tag.to_le_bytes());
        Self(h)
    }

    #[inline]
    pub fn write_u64(&mut self, v: u64) {
        self.0.update(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_u32(&mut self, v: u32) {
        self.0.update(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_u8(&mut self, v: u8) {
        self.0.update(&[v]);
    }

    #[inline]
    pub fn write_u128(&mut self, v: u128) {
        self.0.update(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.0.update(&(bytes.len() as u64).to_le_bytes());
        self.0.update(bytes);
    }

    #[inline]
    pub fn finish(self) -> u128 {
        let digest = self.0.finalize();
        let b = digest.as_bytes();
        u128::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13],
            b[14], b[15],
        ])
    }
}

#[inline]
pub fn hash128_bytes(bytes: &[u8]) -> u128 {
    let mut h = Hasher128::new(0x4750_5543_435f_5359);
    h.write_bytes(bytes);
    h.finish()
}
