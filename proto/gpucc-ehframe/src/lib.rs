//! `gpucc-ehframe` — clean-room unwind-table emitter for `EM_AARCH64` and `EM_X86_64` ELF64.
//!
//! Everything here is written from the public format descriptions (DWARF v4/v5 §6.4 Call Frame
//! Information, the LSB `.eh_frame` / `.eh_frame_hdr` chapters and the Itanium C++ ABI exception
//! handling tables) and has no dependencies beyond `std`.
//!
//! * [`leb128`] — ULEB128 / SLEB128 and `DW_EH_PE_*` pointer encodings: exact encoders and
//!   bounded decoders.
//! * [`cie_fde`] — `.eh_frame` CIE / FDE builder. It emits only PC-relative 32-bit fields, so the
//!   section stays read-only in PIC output (no `DT_TEXTREL`), and it returns the matching
//!   `Elf64_Rela` records. [`cie_fde::FrameUnwindPlan`] describes a function's frame at a high
//!   level; [`cie_fde::CfiProgram`] is the instruction-level escape hatch.
//! * [`eh_frame_hdr`] — `.eh_frame` parser, linker-side FDE filtering / relocation, parallel
//!   radix sort of `(initial_pc, fde_vma)` and the `.eh_frame_hdr` (`PT_GNU_EH_FRAME`) section.
//! * [`lsda`] — `.gcc_except_table` LSDA builder and parser (call-site table, action records,
//!   type table).

#![forbid(unsafe_code)]

pub mod cie_fde;
pub mod eh_frame_hdr;
pub mod leb128;
pub mod lsda;

use std::fmt;

pub use cie_fde::{
    Arch, CfaInstruction, CfiProgram, EhFrameBuilder, EhFrameSection, EhReloc, Elf64Rela, FdeInfo,
    FdeSpec, FrameUnwindPlan, IndirectSlot, PrologueOffsets, SymbolRef,
};
pub use eh_frame_hdr::{
    EhFrameHdr, EhFrameInput, EhInputReloc, EhRelocKind, HdrEntry, LinkedEhFrame, ParsedEhFrame,
    RelocTarget, build_eh_frame_hdr, eh_frame_hdr_for_section, link_eh_frames, parse_eh_frame,
};
pub use lsda::{CallSite, GccExceptTable, GccExceptTableBuilder, Handler, Lsda, LsdaBuilder};

/// Every failure this crate reports. Decoders never panic on malformed input; they return one of
/// these with the byte offset at which decoding stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EhError {
    /// The input ended before a complete value could be read.
    Truncated { what: &'static str, offset: usize },
    /// A LEB128 value does not fit in 64 bits, or runs past the 10-byte bound.
    LebOverflow { offset: usize },
    /// A `DW_EH_PE_*` byte (or CFA opcode) that is not supported in this position.
    Unsupported { what: &'static str, value: u8, offset: usize },
    /// A value cannot be represented in the requested field.
    OutOfRange { what: &'static str, value: i128 },
    /// Structurally invalid `.eh_frame`, `.eh_frame_hdr` or LSDA data.
    Malformed { what: &'static str, offset: usize },
    /// A builder request violates one of its documented invariants.
    InvalidPlan(String),
    /// A relocation names a symbol the caller could not resolve to a symbol-table index.
    UnknownSymbol(String),
}

impl fmt::Display for EhError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EhError::Truncated { what, offset } => {
                write!(f, "truncated {what} at offset {offset:#x}")
            }
            EhError::LebOverflow { offset } => {
                write!(f, "LEB128 value at offset {offset:#x} overflows 64 bits")
            }
            EhError::Unsupported { what, value, offset } => {
                write!(f, "unsupported {what} {value:#04x} at offset {offset:#x}")
            }
            EhError::OutOfRange { what, value } => {
                write!(f, "{what} out of range: {value:#x}")
            }
            EhError::Malformed { what, offset } => {
                write!(f, "malformed data at offset {offset:#x}: {what}")
            }
            EhError::InvalidPlan(msg) => write!(f, "invalid unwind plan: {msg}"),
            EhError::UnknownSymbol(name) => write!(f, "unknown symbol `{name}`"),
        }
    }
}

impl std::error::Error for EhError {}
