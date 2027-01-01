//! ELF64 constants, zero-copy binary readers/writers, error types, and 128-bit Merkle hashing.

use std::fmt;
use std::io;

// ============================================================
// ELF64 Magic & Header Constants
// ============================================================
pub const ELFMAG: [u8; 4] = [0x7f, b'E', b'L', b'F'];
pub const ELFCLASS64: u8 = 2;
pub const ELFDATA2LSB: u8 = 1;
pub const EV_CURRENT: u8 = 1;
pub const ELFOSABI_NONE: u8 = 0;
pub const ELFOSABI_GNU: u8 = 3;

pub const ET_REL: u16 = 1;
pub const ET_EXEC: u16 = 2;
pub const ET_DYN: u16 = 3;

pub const EM_X86_64: u16 = 62;
pub const EM_AARCH64: u16 = 183;

pub const ELF64_EHDR_SIZE: usize = 64;
pub const ELF64_PHDR_SIZE: usize = 56;
pub const ELF64_SHDR_SIZE: usize = 64;
pub const ELF64_SYM_SIZE: usize = 24;
pub const ELF64_RELA_SIZE: usize = 24;
pub const ELF64_DYN_SIZE: usize = 16;

// Section Header Types (sh_type)
pub const SHT_NULL: u32 = 0;
pub const SHT_PROGBITS: u32 = 1;
pub const SHT_SYMTAB: u32 = 2;
pub const SHT_STRTAB: u32 = 3;
pub const SHT_RELA: u32 = 4;
pub const SHT_HASH: u32 = 5;
pub const SHT_DYNAMIC: u32 = 6;
pub const SHT_NOTE: u32 = 7;
pub const SHT_NOBITS: u32 = 8;
pub const SHT_REL: u32 = 9;
pub const SHT_DYNSYM: u32 = 11;
pub const SHT_INIT_ARRAY: u32 = 14;
pub const SHT_FINI_ARRAY: u32 = 15;
pub const SHT_PREINIT_ARRAY: u32 = 16;
pub const SHT_GROUP: u32 = 17;
pub const SHT_SYMTAB_SHNDX: u32 = 18;
pub const SHT_GNU_HASH: u32 = 0x6fff_fff6;
pub const SHT_GNU_VERDEF: u32 = 0x6fff_fffd;
pub const SHT_GNU_VERNEED: u32 = 0x6fff_fffe;
pub const SHT_GNU_VERSYM: u32 = 0x6fff_ffff;
pub const SHT_X86_64_UNWIND: u32 = 0x7000_0001;

// Section Header Flags (sh_flags)
pub const SHF_WRITE: u64 = 0x1;
pub const SHF_ALLOC: u64 = 0x2;
pub const SHF_EXECINSTR: u64 = 0x4;
pub const SHF_MERGE: u64 = 0x10;
pub const SHF_STRINGS: u64 = 0x20;
pub const SHF_INFO_LINK: u64 = 0x40;
pub const SHF_GROUP: u64 = 0x200;
pub const SHF_TLS: u64 = 0x400;
pub const SHF_GNU_RETAIN: u64 = 0x0020_0000;
pub const SHF_X86_64_LARGE: u64 = 0x1000_0000;

// Section Group Flags
pub const GRP_COMDAT: u32 = 0x1;

// Special Section Indices (st_shndx)
pub const SHN_UNDEF: u16 = 0;
pub const SHN_LORESERVE: u16 = 0xff00;
pub const SHN_ABS: u16 = 0xfff1;
pub const SHN_COMMON: u16 = 0xfff2;
pub const SHN_XINDEX: u16 = 0xffff;

// Symbol Binding (ELF64_ST_BIND = st_info >> 4)
pub const STB_LOCAL: u8 = 0;
pub const STB_GLOBAL: u8 = 1;
pub const STB_WEAK: u8 = 2;
pub const STB_GNU_UNIQUE: u8 = 10;

// Symbol Type (ELF64_ST_TYPE = st_info & 0xf)
pub const STT_NOTYPE: u8 = 0;
pub const STT_OBJECT: u8 = 1;
pub const STT_FUNC: u8 = 2;
pub const STT_SECTION: u8 = 3;
pub const STT_FILE: u8 = 4;
pub const STT_COMMON: u8 = 5;
pub const STT_TLS: u8 = 6;
pub const STT_GNU_IFUNC: u8 = 10;

// Symbol Visibility (ELF64_ST_VISIBILITY = st_other & 0x3)
pub const STV_DEFAULT: u8 = 0;
pub const STV_INTERNAL: u8 = 1;
pub const STV_HIDDEN: u8 = 2;
pub const STV_PROTECTED: u8 = 3;

// Program Header Types & Flags
pub const PT_LOAD: u32 = 1;
pub const PT_DYNAMIC: u32 = 2;
pub const PT_INTERP: u32 = 3;
pub const PT_NOTE: u32 = 4;
pub const PT_PHDR: u32 = 6;
pub const PT_TLS: u32 = 7;
pub const PT_GNU_EH_FRAME: u32 = 0x6474_e550;
pub const PT_GNU_STACK: u32 = 0x6474_e551;
pub const PT_GNU_RELRO: u32 = 0x6474_e552;
pub const PF_X: u32 = 0x1;
pub const PF_W: u32 = 0x2;
pub const PF_R: u32 = 0x4;

// ELF Note Types (`n_type` for owner `"GNU\0"`)
pub const NT_GNU_BUILD_ID: u32 = 3;

// Dynamic Section Tags (d_tag) & Flags
pub const DT_NULL: u64 = 0;
pub const DT_NEEDED: u64 = 1;
pub const DT_PLTRELSZ: u64 = 2;
pub const DT_PLTGOT: u64 = 3;
pub const DT_STRTAB: u64 = 5;
pub const DT_SYMTAB: u64 = 6;
pub const DT_RELA: u64 = 7;
pub const DT_RELASZ: u64 = 8;
pub const DT_RELAENT: u64 = 9;
pub const DT_STRSZ: u64 = 10;
pub const DT_SYMENT: u64 = 11;
pub const DT_INIT: u64 = 12;
pub const DT_FINI: u64 = 13;
pub const DT_SONAME: u64 = 14;
pub const DT_RPATH: u64 = 15;
pub const DT_SYMBOLIC: u64 = 16;
pub const DT_PLTREL: u64 = 20;
pub const DT_DEBUG: u64 = 21;
pub const DT_JMPREL: u64 = 23;
pub const DT_BIND_NOW: u64 = 24;
pub const DT_INIT_ARRAY: u64 = 25;
pub const DT_FINI_ARRAY: u64 = 26;
pub const DT_INIT_ARRAYSZ: u64 = 27;
pub const DT_FINI_ARRAYSZ: u64 = 28;
pub const DT_RUNPATH: u64 = 29;
pub const DT_FLAGS: u64 = 30;
pub const DT_GNU_HASH: u64 = 0x6fff_fef5;
pub const DT_VERSYM: u64 = 0x6fff_fff0;
pub const DT_RELACOUNT: u64 = 0x6fff_fff9;
pub const DT_FLAGS_1: u64 = 0x6fff_fffb;
pub const DT_VERDEF: u64 = 0x6fff_fffc;
pub const DT_VERDEFNUM: u64 = 0x6fff_fffd;
pub const DT_VERNEED: u64 = 0x6fff_fffe;
pub const DT_VERNEEDNUM: u64 = 0x6fff_ffff;

pub const DF_SYMBOLIC: u64 = 0x2;
pub const DF_BIND_NOW: u64 = 0x8;
pub const DF_STATIC_TLS: u64 = 0x10;
pub const DF_1_NOW: u64 = 0x0000_0001;
pub const DF_1_PIE: u64 = 0x0800_0000;

// EM_X86_64 Relocation Types
pub const R_X86_64_NONE: u32 = 0;
pub const R_X86_64_64: u32 = 1;
pub const R_X86_64_PC32: u32 = 2;
pub const R_X86_64_GOT32: u32 = 3;
pub const R_X86_64_PLT32: u32 = 4;
pub const R_X86_64_COPY: u32 = 5;
pub const R_X86_64_GLOB_DAT: u32 = 6;
pub const R_X86_64_JUMP_SLOT: u32 = 7;
pub const R_X86_64_RELATIVE: u32 = 8;
pub const R_X86_64_GOTPCREL: u32 = 9;
pub const R_X86_64_32: u32 = 10;
pub const R_X86_64_32S: u32 = 11;
pub const R_X86_64_DTPMOD64: u32 = 16;
pub const R_X86_64_DTPOFF64: u32 = 17;
pub const R_X86_64_TPOFF64: u32 = 18;
pub const R_X86_64_TLSGD: u32 = 19;
pub const R_X86_64_TLSLD: u32 = 20;
pub const R_X86_64_DTPOFF32: u32 = 21;
pub const R_X86_64_GOTTPOFF: u32 = 22;
pub const R_X86_64_TPOFF32: u32 = 23;
pub const R_X86_64_PC64: u32 = 24;
pub const R_X86_64_GOTOFF64: u32 = 25;
pub const R_X86_64_GOTPC32: u32 = 26;
pub const R_X86_64_GOT64: u32 = 27;
pub const R_X86_64_GOTPCREL64: u32 = 28;
pub const R_X86_64_GOTPC64: u32 = 29;
pub const R_X86_64_PLTOFF64: u32 = 31;
pub const R_X86_64_GOTPC32_TLSDESC: u32 = 34;
pub const R_X86_64_TLSDESC_CALL: u32 = 35;
pub const R_X86_64_TLSDESC: u32 = 36;
pub const R_X86_64_IRELATIVE: u32 = 37;
pub const R_X86_64_GOTPCRELX: u32 = 41;
pub const R_X86_64_REX_GOTPCRELX: u32 = 42;

// EM_AARCH64 Relocation Types
pub const R_AARCH64_NONE: u32 = 0;
pub const R_AARCH64_NONE_256: u32 = 256;
pub const R_AARCH64_ABS64: u32 = 257;
pub const R_AARCH64_ABS32: u32 = 258;
pub const R_AARCH64_PREL64: u32 = 260;
pub const R_AARCH64_PREL32: u32 = 261;
pub const R_AARCH64_ADR_PREL_LO21: u32 = 274;
pub const R_AARCH64_ADR_PREL_PG_HI21: u32 = 275;
pub const R_AARCH64_ADR_PREL_PG_HI21_NC: u32 = 276;
pub const R_AARCH64_ADD_ABS_LO12_NC: u32 = 277;
pub const R_AARCH64_LDST8_ABS_LO12_NC: u32 = 278;
pub const R_AARCH64_CONDBR19: u32 = 280;
pub const R_AARCH64_JUMP26: u32 = 282;
pub const R_AARCH64_CALL26: u32 = 283;
pub const R_AARCH64_LDST16_ABS_LO12_NC: u32 = 284;
pub const R_AARCH64_LDST32_ABS_LO12_NC: u32 = 285;
pub const R_AARCH64_LDST64_ABS_LO12_NC: u32 = 286;
pub const R_AARCH64_LDST128_ABS_LO12_NC: u32 = 299;
pub const R_AARCH64_ADR_GOT_PAGE: u32 = 311;
pub const R_AARCH64_LD64_GOT_LO12_NC: u32 = 312;
pub const R_AARCH64_TLSGD_ADR_PAGE21: u32 = 513;
pub const R_AARCH64_TLSGD_ADD_LO12_NC: u32 = 514;
pub const R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21: u32 = 541;
pub const R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC: u32 = 542;
pub const R_AARCH64_TLSLE_ADD_TPREL_HI12: u32 = 549;
pub const R_AARCH64_TLSLE_ADD_TPREL_LO12: u32 = 550;
pub const R_AARCH64_TLSLE_ADD_TPREL_LO12_NC: u32 = 551;
pub const R_AARCH64_TLSDESC_ADR_PAGE21: u32 = 562;
pub const R_AARCH64_TLSDESC_LD64_LO12: u32 = 563;
pub const R_AARCH64_TLSDESC_ADD_LO12: u32 = 564;
pub const R_AARCH64_TLSDESC_CALL: u32 = 569;
pub const R_AARCH64_COPY: u32 = 1024;
pub const R_AARCH64_GLOB_DAT: u32 = 1025;
pub const R_AARCH64_JUMP_SLOT: u32 = 1026;
pub const R_AARCH64_RELATIVE: u32 = 1027;
pub const R_AARCH64_TLS_DTPMOD: u32 = 1028;
pub const R_AARCH64_TLS_DTPREL: u32 = 1029;
pub const R_AARCH64_TLS_TPREL64: u32 = 1030;
pub const R_AARCH64_TLSDESC: u32 = 1031;
pub const R_AARCH64_IRELATIVE: u32 = 1032;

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

    /// Segment VMA maximum page alignment (`0x1000` on x86-64, `0x10000` on AArch64 so linked
    /// binaries execute cleanly on both 4 KiB and 64 KiB ARM64 Linux kernels).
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
    /// `-Bsymbolic-functions`: bind references to defined default-visibility `STT_FUNC` symbols
    /// locally inside `-shared` outputs instead of routing through PLT / symbolic GOT relocations.
    Functions,
    /// `-Bsymbolic`: bind references to all defined default-visibility symbols locally inside
    /// `-shared` outputs and emit `DT_SYMBOLIC` / `DF_SYMBOLIC`.
    All,
}

// ============================================================
// Unresolved Symbol Policy (`--unresolved-symbols=...`, `-z defs`, `--no-undefined`)
// ============================================================
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum UnresolvedSymbolsPolicy {
    /// Standard ELF default: report unresolved symbols from regular object files in executables
    /// (`StaticExec`, `DynamicExec`, `PieExec`), allow them in `-shared`.
    #[default]
    Default,
    /// `--unresolved-symbols=ignore-all`: ignore unresolved symbols in both regular object files
    /// and shared libraries.
    IgnoreAll,
    /// `--unresolved-symbols=report-all`: report unresolved symbols in both regular object files
    /// (including `-shared`) and shared libraries.
    ReportAll,
    /// `--unresolved-symbols=ignore-in-object-files`: ignore in regular object files, report in
    /// shared libraries.
    IgnoreInObjectFiles,
    /// `--unresolved-symbols=ignore-in-shared-libs`: report in regular object files (including
    /// `-shared`), ignore in shared libraries.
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
    /// A load-time dynamic relocation (`RELATIVE`, `ABS64`/`64`, ...) would have to patch a
    /// read-only (`!SHF_WRITE`) section, which `ld.so` can only do by faulting (`SIGSEGV`).
    ReadOnlyDynReloc {
        object: String,
        section: String,
        offset: u64,
        r_type: u32,
        symbol: String,
    },
    /// A non-PIC direct (non-GOT, non-PLT) relocation references a shared-library symbol in a way
    /// that neither a `COPY` relocation nor a canonical PLT entry can satisfy.
    NonPicSharedRef {
        object: String,
        section: String,
        offset: u64,
        r_type: u32,
        symbol: String,
        detail: String,
    },
    /// A `-shared` input defines `symbol@version` / `symbol@@version` (`.symver`), but no
    /// `--version-script` node is named `version`.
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
// Deterministic 128-Bit Merkle & Symbol Hasher (Zero Dependencies)
// ============================================================
#[derive(Clone, Copy)]
pub struct Hasher128 {
    lo: u64,
    hi: u64,
}

impl Hasher128 {
    #[inline]
    pub const fn new(domain_tag: u64) -> Self {
        Self {
            lo: 0x9e37_79b9_7f4a_7c15 ^ domain_tag,
            hi: 0xbf58_476d_1ce4_e5b9 ^ domain_tag.wrapping_mul(0x94d0_49bb_1331_11eb),
        }
    }

    #[inline]
    const fn mix64(mut z: u64) -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn write_u64(&mut self, v: u64) {
        self.lo = Self::mix64(self.lo ^ v);
        self.hi = Self::mix64(self.hi ^ v.rotate_left(29) ^ self.lo);
    }

    #[inline]
    pub fn write_u32(&mut self, v: u32) {
        self.write_u64(v as u64 | ((v as u64) << 32) ^ 0x517c_c1b7_2722_0a95);
    }

    #[inline]
    pub fn write_u8(&mut self, v: u8) {
        self.write_u64((v as u64).wrapping_mul(0x1000_0000_01b3));
    }

    #[inline]
    pub fn write_u128(&mut self, v: u128) {
        self.write_u64(v as u64);
        self.write_u64((v >> 64) as u64);
    }

    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.write_u64(bytes.len() as u64);
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let w = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            self.lo = (self.lo ^ w).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            self.hi = (self.hi ^ w.rotate_left(17)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= (b as u64) << (i * 8);
            }
            self.write_u64(tail ^ 0xd6e8_feb8_6659_fd93);
        }
    }

    #[inline]
    pub fn finish(self) -> u128 {
        let a = Self::mix64(self.lo ^ self.hi.rotate_left(13));
        let b = Self::mix64(self.hi ^ a.rotate_left(37));
        (a as u128) | ((b as u128) << 64)
    }
}

#[inline]
pub fn hash128_bytes(bytes: &[u8]) -> u128 {
    let mut h = Hasher128::new(0x4750_5543_435f_5359); // "GPUCC_SY"
    h.write_bytes(bytes);
    h.finish()
}
