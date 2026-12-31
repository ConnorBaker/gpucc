//! PIC-safe `.eh_frame` CIE / FDE builder with `Elf64_Rela` relocations for `EM_AARCH64` and
//! `EM_X86_64`.
//!
//! Every address-bearing field is emitted as `DW_EH_PE_pcrel | DW_EH_PE_sdata4` (`0x1b`) and
//! covered by an `R_AARCH64_PREL32` / `R_X86_64_PC32` relocation, so the section needs no
//! run-time relocation and never forces `DT_TEXTREL`. Two CIE flavours are produced:
//!
//! * `"zR"` — plain unwinding, no personality.
//! * `"zPLR"` — personality routine referenced through a `DW.ref.<personality>` slot
//!   (`DW_EH_PE_indirect | DW_EH_PE_pcrel | DW_EH_PE_sdata4`, `0x9b`) plus a PC-relative LSDA
//!   pointer in each FDE.
//!
//! The only absolute relocation involved is the `R_*_ABS64` inside the writable `DW.ref.*` slot,
//! described by [`IndirectSlot`]; the caller places that slot in its own COMDAT data section.

use crate::EhError;
use crate::leb128::{
    DW_EH_PE_INDIRECT_PCREL_SDATA4, DW_EH_PE_PCREL_SDATA4, read_sleb128, read_uleb128,
    write_sleb128, write_uleb128,
};

pub const EM_X86_64: u16 = 62;
pub const EM_AARCH64: u16 = 183;

pub const R_X86_64_64: u32 = 1;
pub const R_X86_64_PC32: u32 = 2;
pub const R_AARCH64_ABS64: u32 = 257;
pub const R_AARCH64_PREL32: u32 = 261;

/// `sh_type` of `.eh_frame` on x86-64 (`SHT_X86_64_UNWIND`); AArch64 uses `SHT_PROGBITS`.
pub const SHT_X86_64_UNWIND: u32 = 0x7000_0001;

/// Records are padded with `DW_CFA_nop` to this many bytes.
pub const RECORD_ALIGN: usize = 8;

/// DWARF register numbers for AArch64 (AAPCS64 DWARF ABI).
pub mod aarch64 {
    pub const X19: u16 = 19;
    pub const X20: u16 = 20;
    pub const X21: u16 = 21;
    pub const X22: u16 = 22;
    pub const X23: u16 = 23;
    pub const X24: u16 = 24;
    pub const X25: u16 = 25;
    pub const X26: u16 = 26;
    pub const X27: u16 = 27;
    pub const X28: u16 = 28;
    /// Frame pointer, `x29`.
    pub const FP: u16 = 29;
    /// Link register, `x30`; also the return-address column.
    pub const LR: u16 = 30;
    pub const SP: u16 = 31;
    /// `v8` (its callee-saved low half `d8`); `v9..v15` follow as 73..79.
    pub const V8: u16 = 72;
    pub const V15: u16 = 79;
}

/// DWARF register numbers for x86-64 (System V psABI figure 3.36). These are *not* the machine
/// encoding numbers: `rbx` is 3 and `rbp` is 6.
pub mod x86_64 {
    pub const RBX: u16 = 3;
    pub const RBP: u16 = 6;
    pub const RSP: u16 = 7;
    pub const R12: u16 = 12;
    pub const R13: u16 = 13;
    pub const R14: u16 = 14;
    pub const R15: u16 = 15;
    /// Return-address column (`rip`).
    pub const RA: u16 = 16;
    pub const XMM0: u16 = 17;
    pub const XMM15: u16 = 32;
}

/// Target architecture of the emitted tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Arch {
    Aarch64,
    X86_64,
}

impl Arch {
    pub fn from_e_machine(e_machine: u16) -> Option<Self> {
        match e_machine {
            EM_AARCH64 => Some(Arch::Aarch64),
            EM_X86_64 => Some(Arch::X86_64),
            _ => None,
        }
    }

    pub fn e_machine(self) -> u16 {
        match self {
            Arch::Aarch64 => EM_AARCH64,
            Arch::X86_64 => EM_X86_64,
        }
    }

    /// CIE code alignment factor: every `DW_CFA_advance_loc*` delta is a multiple of it.
    pub fn code_align(self) -> u32 {
        match self {
            Arch::Aarch64 => 4,
            Arch::X86_64 => 1,
        }
    }

    /// CIE data alignment factor: register save offsets are stored divided by it.
    pub fn data_align(self) -> i64 {
        -8
    }

    /// Return-address column.
    pub fn ra_reg(self) -> u16 {
        match self {
            Arch::Aarch64 => aarch64::LR,
            Arch::X86_64 => x86_64::RA,
        }
    }

    pub fn sp_reg(self) -> u16 {
        match self {
            Arch::Aarch64 => aarch64::SP,
            Arch::X86_64 => x86_64::RSP,
        }
    }

    pub fn fp_reg(self) -> u16 {
        match self {
            Arch::Aarch64 => aarch64::FP,
            Arch::X86_64 => x86_64::RBP,
        }
    }

    /// `CFA - SP` on function entry: 0 on AArch64, 8 on x86-64 (the pushed return address).
    pub fn entry_cfa_offset(self) -> u32 {
        match self {
            Arch::Aarch64 => 0,
            Arch::X86_64 => 8,
        }
    }

    /// 32-bit PC-relative relocation: `R_AARCH64_PREL32` (261) or `R_X86_64_PC32` (2).
    pub fn pc32_reloc(self) -> u32 {
        match self {
            Arch::Aarch64 => R_AARCH64_PREL32,
            Arch::X86_64 => R_X86_64_PC32,
        }
    }

    /// 64-bit absolute relocation: `R_AARCH64_ABS64` (257) or `R_X86_64_64` (1).
    pub fn abs64_reloc(self) -> u32 {
        match self {
            Arch::Aarch64 => R_AARCH64_ABS64,
            Arch::X86_64 => R_X86_64_64,
        }
    }

    /// `sh_type` for the `.eh_frame` section header.
    pub fn eh_frame_section_type(self) -> u32 {
        match self {
            Arch::Aarch64 => 1, // SHT_PROGBITS
            Arch::X86_64 => SHT_X86_64_UNWIND,
        }
    }

    fn is_savable_gpr(self, reg: u16) -> bool {
        match self {
            Arch::Aarch64 => (aarch64::X19..=aarch64::LR).contains(&reg),
            Arch::X86_64 => matches!(reg, x86_64::RBX | x86_64::RBP | 12..=15),
        }
    }

    fn is_savable_fpr(self, reg: u16) -> bool {
        match self {
            Arch::Aarch64 => (aarch64::V8..=aarch64::V15).contains(&reg),
            Arch::X86_64 => (x86_64::XMM0..=x86_64::XMM15).contains(&reg),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Relocations
// ---------------------------------------------------------------------------------------------

/// A symbol plus a constant offset.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SymbolRef {
    pub symbol: String,
    pub addend: i64,
}

impl SymbolRef {
    pub fn new(symbol: impl Into<String>, addend: i64) -> Self {
        SymbolRef {
            symbol: symbol.into(),
            addend,
        }
    }
}

/// A relocation against a named symbol, before the caller has assigned symbol-table indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EhReloc {
    /// Offset of the relocated field within its section.
    pub offset: u64,
    /// ELF relocation type (`R_AARCH64_*` / `R_X86_64_*`).
    pub r_type: u32,
    pub symbol: String,
    pub addend: i64,
}

impl EhReloc {
    /// The exact `Elf64_Rela` record for this relocation once `symbol` has index `sym_index`.
    pub fn to_rela(&self, sym_index: u32) -> Elf64Rela {
        Elf64Rela::new(self.offset, sym_index, self.r_type, self.addend)
    }
}

/// One `Elf64_Rela` record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Elf64Rela {
    pub r_offset: u64,
    pub r_info: u64,
    pub r_addend: i64,
}

impl Elf64Rela {
    pub const SIZE: usize = 24;

    pub fn new(r_offset: u64, sym_index: u32, r_type: u32, r_addend: i64) -> Self {
        Elf64Rela {
            r_offset,
            r_info: (u64::from(sym_index) << 32) | u64::from(r_type),
            r_addend,
        }
    }

    pub fn sym(&self) -> u32 {
        (self.r_info >> 32) as u32
    }

    pub fn r_type(&self) -> u32 {
        self.r_info as u32
    }

    /// Little-endian on-disk form.
    pub fn to_bytes(&self) -> [u8; Self::SIZE] {
        let mut out = [0u8; Self::SIZE];
        out[0..8].copy_from_slice(&self.r_offset.to_le_bytes());
        out[8..16].copy_from_slice(&self.r_info.to_le_bytes());
        out[16..24].copy_from_slice(&self.r_addend.to_le_bytes());
        out
    }
}

/// Resolves named relocations to `Elf64_Rela` records with a symbol-index lookup.
pub fn resolve_relocs(
    relocs: &[EhReloc],
    mut sym_index: impl FnMut(&str) -> Option<u32>,
) -> Result<Vec<Elf64Rela>, EhError> {
    relocs
        .iter()
        .map(|reloc| {
            sym_index(&reloc.symbol)
                .map(|index| reloc.to_rela(index))
                .ok_or_else(|| EhError::UnknownSymbol(reloc.symbol.clone()))
        })
        .collect()
}

/// Serialises `Elf64_Rela` records into `.rela.*` section contents.
pub fn rela_section_bytes(records: &[Elf64Rela]) -> Vec<u8> {
    records.iter().flat_map(|record| record.to_bytes()).collect()
}

/// A pointer-sized data slot holding the absolute address of `target`, reached PC-relatively
/// from read-only unwind data (`DW_EH_PE_indirect`).
///
/// The slot is what keeps `.eh_frame` and `.gcc_except_table` free of dynamic relocations: only
/// this writable slot is relocated at load time. Emit it as a weak, hidden, 8-byte `STT_OBJECT`
/// named [`symbol`](Self::symbol) in a `SHF_ALLOC | SHF_WRITE | SHF_GROUP` section named
/// [`section`](Self::section) inside a COMDAT group whose signature is the slot symbol, so that
/// every object defining the same slot collapses to one copy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndirectSlot {
    /// `DW.ref.<target>`.
    pub symbol: String,
    /// `.data.rel.local.DW.ref.<target>`.
    pub section: String,
    /// The symbol whose address the slot holds.
    pub target: String,
    /// `R_AARCH64_ABS64` or `R_X86_64_64`.
    pub r_type: u32,
}

impl IndirectSlot {
    pub const SIZE: usize = 8;
    pub const ALIGN: u64 = 8;

    pub fn new(arch: Arch, target: &str) -> Self {
        IndirectSlot {
            symbol: format!("DW.ref.{target}"),
            section: format!(".data.rel.local.DW.ref.{target}"),
            target: target.to_string(),
            r_type: arch.abs64_reloc(),
        }
    }

    /// The slot's initial contents: eight zero bytes, filled in by [`reloc`](Self::reloc).
    pub fn bytes(&self) -> [u8; Self::SIZE] {
        [0; Self::SIZE]
    }

    /// The relocation at offset 0 of the slot's section.
    pub fn reloc(&self) -> EhReloc {
        EhReloc {
            offset: 0,
            r_type: self.r_type,
            symbol: self.target.clone(),
            addend: 0,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Call frame instructions
// ---------------------------------------------------------------------------------------------

pub const DW_CFA_NOP: u8 = 0x00;
pub const DW_CFA_SET_LOC: u8 = 0x01;
pub const DW_CFA_ADVANCE_LOC1: u8 = 0x02;
pub const DW_CFA_ADVANCE_LOC2: u8 = 0x03;
pub const DW_CFA_ADVANCE_LOC4: u8 = 0x04;
pub const DW_CFA_OFFSET_EXTENDED: u8 = 0x05;
pub const DW_CFA_RESTORE_EXTENDED: u8 = 0x06;
pub const DW_CFA_UNDEFINED: u8 = 0x07;
pub const DW_CFA_SAME_VALUE: u8 = 0x08;
pub const DW_CFA_REGISTER: u8 = 0x09;
pub const DW_CFA_REMEMBER_STATE: u8 = 0x0a;
pub const DW_CFA_RESTORE_STATE: u8 = 0x0b;
pub const DW_CFA_DEF_CFA: u8 = 0x0c;
pub const DW_CFA_DEF_CFA_REGISTER: u8 = 0x0d;
pub const DW_CFA_DEF_CFA_OFFSET: u8 = 0x0e;
pub const DW_CFA_DEF_CFA_EXPRESSION: u8 = 0x0f;
pub const DW_CFA_EXPRESSION: u8 = 0x10;
pub const DW_CFA_OFFSET_EXTENDED_SF: u8 = 0x11;
pub const DW_CFA_DEF_CFA_SF: u8 = 0x12;
pub const DW_CFA_DEF_CFA_OFFSET_SF: u8 = 0x13;
pub const DW_CFA_VAL_OFFSET: u8 = 0x14;
pub const DW_CFA_VAL_OFFSET_SF: u8 = 0x15;
pub const DW_CFA_VAL_EXPRESSION: u8 = 0x16;
/// `DW_CFA_AARCH64_negate_ra_state` (shares its value with `DW_CFA_GNU_window_save`).
pub const DW_CFA_AARCH64_NEGATE_RA_STATE: u8 = 0x2d;
pub const DW_CFA_GNU_ARGS_SIZE: u8 = 0x2e;
/// High-two-bit opcodes; the operand lives in the low six bits.
pub const DW_CFA_ADVANCE_LOC: u8 = 0x40;
pub const DW_CFA_OFFSET: u8 = 0x80;
pub const DW_CFA_RESTORE: u8 = 0xc0;

/// A call frame instruction with unfactored operands: code deltas and CFA offsets are in bytes.
///
/// [`encode`](Self::encode) picks the narrowest opcode that can represent the operands;
/// [`decode_all`](Self::decode_all) maps every opcode form back to the same variant.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CfaInstruction {
    Nop,
    /// Advance the location by this many bytes of code. Encoded as `DW_CFA_advance_loc`,
    /// `_loc1`, `_loc2` or `_loc4` depending on the factored delta; a zero delta emits nothing.
    AdvanceLoc(u32),
    /// `CFA = reg + offset`. `DW_CFA_def_cfa`, or `DW_CFA_def_cfa_sf` for a negative offset.
    DefCfa { reg: u16, offset: i64 },
    /// Keep the offset, change the register.
    DefCfaRegister(u16),
    /// Keep the register, change the offset. `DW_CFA_def_cfa_offset` or `_sf`.
    DefCfaOffset(i64),
    /// `reg` is saved at `CFA + cfa_offset`. `DW_CFA_offset` for registers below 64,
    /// `DW_CFA_offset_extended` above, `DW_CFA_offset_extended_sf` when the factored offset is
    /// negative (a slot above the CFA).
    Offset { reg: u16, cfa_offset: i64 },
    /// The caller's value of `reg` *is* `CFA + cfa_offset`.
    ValOffset { reg: u16, cfa_offset: i64 },
    /// `reg` reverts to its rule from the CIE's initial instructions.
    Restore(u16),
    Undefined(u16),
    SameValue(u16),
    /// `reg` is saved in `in_reg`.
    Register { reg: u16, in_reg: u16 },
    RememberState,
    RestoreState,
    GnuArgsSize(u64),
    NegateRaState,
    /// `DW_CFA_def_cfa_expression` with its raw DWARF expression block.
    DefCfaExpression(Vec<u8>),
    /// `DW_CFA_expression`.
    Expression { reg: u16, expr: Vec<u8> },
    /// `DW_CFA_val_expression`.
    ValExpression { reg: u16, expr: Vec<u8> },
}

fn factor_offset(offset: i64, data_align: i64, what: &'static str) -> Result<i64, EhError> {
    if data_align == 0 || offset % data_align != 0 {
        return Err(EhError::OutOfRange {
            what,
            value: i128::from(offset),
        });
    }
    Ok(offset / data_align)
}

fn write_block(out: &mut Vec<u8>, block: &[u8]) {
    write_uleb128(out, block.len() as u64);
    out.extend_from_slice(block);
}

impl CfaInstruction {
    /// Appends the encoded instruction, factoring operands with the CIE's alignment factors.
    pub fn encode(
        &self,
        code_align: u32,
        data_align: i64,
        out: &mut Vec<u8>,
    ) -> Result<(), EhError> {
        match self {
            CfaInstruction::Nop => out.push(DW_CFA_NOP),
            CfaInstruction::AdvanceLoc(delta) => {
                if code_align == 0 || delta % code_align != 0 {
                    return Err(EhError::OutOfRange {
                        what: "code advance not a multiple of the code alignment factor",
                        value: i128::from(*delta),
                    });
                }
                let factored = delta / code_align;
                match factored {
                    0 => {}
                    1..=0x3f => out.push(DW_CFA_ADVANCE_LOC | factored as u8),
                    0x40..=0xff => out.extend_from_slice(&[DW_CFA_ADVANCE_LOC1, factored as u8]),
                    0x100..=0xffff => {
                        out.push(DW_CFA_ADVANCE_LOC2);
                        out.extend_from_slice(&(factored as u16).to_le_bytes());
                    }
                    _ => {
                        out.push(DW_CFA_ADVANCE_LOC4);
                        out.extend_from_slice(&factored.to_le_bytes());
                    }
                }
            }
            CfaInstruction::DefCfa { reg, offset } => {
                if let Ok(unsigned) = u64::try_from(*offset) {
                    out.push(DW_CFA_DEF_CFA);
                    write_uleb128(out, u64::from(*reg));
                    write_uleb128(out, unsigned);
                } else {
                    let factored = factor_offset(*offset, data_align, "DW_CFA_def_cfa_sf offset")?;
                    out.push(DW_CFA_DEF_CFA_SF);
                    write_uleb128(out, u64::from(*reg));
                    write_sleb128(out, factored);
                }
            }
            CfaInstruction::DefCfaRegister(reg) => {
                out.push(DW_CFA_DEF_CFA_REGISTER);
                write_uleb128(out, u64::from(*reg));
            }
            CfaInstruction::DefCfaOffset(offset) => {
                if let Ok(unsigned) = u64::try_from(*offset) {
                    out.push(DW_CFA_DEF_CFA_OFFSET);
                    write_uleb128(out, unsigned);
                } else {
                    let factored =
                        factor_offset(*offset, data_align, "DW_CFA_def_cfa_offset_sf offset")?;
                    out.push(DW_CFA_DEF_CFA_OFFSET_SF);
                    write_sleb128(out, factored);
                }
            }
            CfaInstruction::Offset { reg, cfa_offset } => {
                let factored = factor_offset(*cfa_offset, data_align, "DW_CFA_offset offset")?;
                match u64::try_from(factored) {
                    Ok(unsigned) if *reg < 0x40 => {
                        out.push(DW_CFA_OFFSET | *reg as u8);
                        write_uleb128(out, unsigned);
                    }
                    Ok(unsigned) => {
                        out.push(DW_CFA_OFFSET_EXTENDED);
                        write_uleb128(out, u64::from(*reg));
                        write_uleb128(out, unsigned);
                    }
                    Err(_) => {
                        out.push(DW_CFA_OFFSET_EXTENDED_SF);
                        write_uleb128(out, u64::from(*reg));
                        write_sleb128(out, factored);
                    }
                }
            }
            CfaInstruction::ValOffset { reg, cfa_offset } => {
                let factored = factor_offset(*cfa_offset, data_align, "DW_CFA_val_offset offset")?;
                if let Ok(unsigned) = u64::try_from(factored) {
                    out.push(DW_CFA_VAL_OFFSET);
                    write_uleb128(out, u64::from(*reg));
                    write_uleb128(out, unsigned);
                } else {
                    out.push(DW_CFA_VAL_OFFSET_SF);
                    write_uleb128(out, u64::from(*reg));
                    write_sleb128(out, factored);
                }
            }
            CfaInstruction::Restore(reg) => {
                if *reg < 0x40 {
                    out.push(DW_CFA_RESTORE | *reg as u8);
                } else {
                    out.push(DW_CFA_RESTORE_EXTENDED);
                    write_uleb128(out, u64::from(*reg));
                }
            }
            CfaInstruction::Undefined(reg) => {
                out.push(DW_CFA_UNDEFINED);
                write_uleb128(out, u64::from(*reg));
            }
            CfaInstruction::SameValue(reg) => {
                out.push(DW_CFA_SAME_VALUE);
                write_uleb128(out, u64::from(*reg));
            }
            CfaInstruction::Register { reg, in_reg } => {
                out.push(DW_CFA_REGISTER);
                write_uleb128(out, u64::from(*reg));
                write_uleb128(out, u64::from(*in_reg));
            }
            CfaInstruction::RememberState => out.push(DW_CFA_REMEMBER_STATE),
            CfaInstruction::RestoreState => out.push(DW_CFA_RESTORE_STATE),
            CfaInstruction::GnuArgsSize(size) => {
                out.push(DW_CFA_GNU_ARGS_SIZE);
                write_uleb128(out, *size);
            }
            CfaInstruction::NegateRaState => out.push(DW_CFA_AARCH64_NEGATE_RA_STATE),
            CfaInstruction::DefCfaExpression(expr) => {
                out.push(DW_CFA_DEF_CFA_EXPRESSION);
                write_block(out, expr);
            }
            CfaInstruction::Expression { reg, expr } => {
                out.push(DW_CFA_EXPRESSION);
                write_uleb128(out, u64::from(*reg));
                write_block(out, expr);
            }
            CfaInstruction::ValExpression { reg, expr } => {
                out.push(DW_CFA_VAL_EXPRESSION);
                write_uleb128(out, u64::from(*reg));
                write_block(out, expr);
            }
        }
        Ok(())
    }

    /// Decodes a whole instruction stream (CIE initial instructions or an FDE body), including
    /// its trailing `DW_CFA_nop` padding.
    ///
    /// `DW_CFA_set_loc` is rejected: its operand uses the FDE pointer encoding and no supported
    /// producer emits it.
    pub fn decode_all(
        bytes: &[u8],
        code_align: u64,
        data_align: i64,
    ) -> Result<Vec<CfaInstruction>, EhError> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        let reg_of = |value: u64, at: usize| {
            u16::try_from(value).map_err(|_| EhError::Malformed {
                what: "register number above 65535",
                offset: at,
            })
        };
        let unfactor = |factored: i64, at: usize| {
            factored.checked_mul(data_align).ok_or(EhError::Malformed {
                what: "factored offset overflows",
                offset: at,
            })
        };
        let unsigned_offset = |value: u64, at: usize| {
            i64::try_from(value).map_err(|_| EhError::Malformed {
                what: "offset above i64::MAX",
                offset: at,
            })
        };
        let advance = |factored: u64, at: usize| {
            factored
                .checked_mul(code_align)
                .and_then(|delta| u32::try_from(delta).ok())
                .map(CfaInstruction::AdvanceLoc)
                .ok_or(EhError::Malformed {
                    what: "code advance overflows 32 bits",
                    offset: at,
                })
        };
        let fixed = |pos: &mut usize, width: usize| -> Result<u64, EhError> {
            let at = *pos;
            let field = at
                .checked_add(width)
                .and_then(|end| bytes.get(at..end))
                .ok_or(EhError::Truncated {
                    what: "CFA operand",
                    offset: at,
                })?;
            let mut value = 0u64;
            for (index, byte) in field.iter().enumerate() {
                value |= u64::from(*byte) << (8 * index);
            }
            *pos = at + width;
            Ok(value)
        };
        let block = |pos: &mut usize| -> Result<Vec<u8>, EhError> {
            let at = *pos;
            let len = read_uleb128(bytes, pos)?;
            let end = usize::try_from(len)
                .ok()
                .and_then(|len| pos.checked_add(len))
                .filter(|end| *end <= bytes.len())
                .ok_or(EhError::Truncated {
                    what: "CFA expression block",
                    offset: at,
                })?;
            let expr = bytes[*pos..end].to_vec();
            *pos = end;
            Ok(expr)
        };

        while pos < bytes.len() {
            let at = pos;
            let opcode = bytes[pos];
            pos += 1;
            let low = u64::from(opcode & 0x3f);
            let instruction = match opcode & 0xc0 {
                DW_CFA_ADVANCE_LOC => advance(low, at)?,
                DW_CFA_OFFSET => {
                    let factored = unsigned_offset(read_uleb128(bytes, &mut pos)?, at)?;
                    CfaInstruction::Offset {
                        reg: low as u16,
                        cfa_offset: unfactor(factored, at)?,
                    }
                }
                DW_CFA_RESTORE => CfaInstruction::Restore(low as u16),
                _ => match opcode {
                    DW_CFA_NOP => CfaInstruction::Nop,
                    DW_CFA_ADVANCE_LOC1 => advance(fixed(&mut pos, 1)?, at)?,
                    DW_CFA_ADVANCE_LOC2 => advance(fixed(&mut pos, 2)?, at)?,
                    DW_CFA_ADVANCE_LOC4 => advance(fixed(&mut pos, 4)?, at)?,
                    DW_CFA_OFFSET_EXTENDED => {
                        let reg = reg_of(read_uleb128(bytes, &mut pos)?, at)?;
                        let factored = unsigned_offset(read_uleb128(bytes, &mut pos)?, at)?;
                        CfaInstruction::Offset {
                            reg,
                            cfa_offset: unfactor(factored, at)?,
                        }
                    }
                    DW_CFA_OFFSET_EXTENDED_SF => {
                        let reg = reg_of(read_uleb128(bytes, &mut pos)?, at)?;
                        let factored = read_sleb128(bytes, &mut pos)?;
                        CfaInstruction::Offset {
                            reg,
                            cfa_offset: unfactor(factored, at)?,
                        }
                    }
                    DW_CFA_RESTORE_EXTENDED => {
                        CfaInstruction::Restore(reg_of(read_uleb128(bytes, &mut pos)?, at)?)
                    }
                    DW_CFA_UNDEFINED => {
                        CfaInstruction::Undefined(reg_of(read_uleb128(bytes, &mut pos)?, at)?)
                    }
                    DW_CFA_SAME_VALUE => {
                        CfaInstruction::SameValue(reg_of(read_uleb128(bytes, &mut pos)?, at)?)
                    }
                    DW_CFA_REGISTER => {
                        let reg = reg_of(read_uleb128(bytes, &mut pos)?, at)?;
                        let in_reg = reg_of(read_uleb128(bytes, &mut pos)?, at)?;
                        CfaInstruction::Register { reg, in_reg }
                    }
                    DW_CFA_REMEMBER_STATE => CfaInstruction::RememberState,
                    DW_CFA_RESTORE_STATE => CfaInstruction::RestoreState,
                    DW_CFA_DEF_CFA => {
                        let reg = reg_of(read_uleb128(bytes, &mut pos)?, at)?;
                        let offset = unsigned_offset(read_uleb128(bytes, &mut pos)?, at)?;
                        CfaInstruction::DefCfa { reg, offset }
                    }
                    DW_CFA_DEF_CFA_SF => {
                        let reg = reg_of(read_uleb128(bytes, &mut pos)?, at)?;
                        let offset = unfactor(read_sleb128(bytes, &mut pos)?, at)?;
                        CfaInstruction::DefCfa { reg, offset }
                    }
                    DW_CFA_DEF_CFA_REGISTER => {
                        CfaInstruction::DefCfaRegister(reg_of(read_uleb128(bytes, &mut pos)?, at)?)
                    }
                    DW_CFA_DEF_CFA_OFFSET => CfaInstruction::DefCfaOffset(unsigned_offset(
                        read_uleb128(bytes, &mut pos)?,
                        at,
                    )?),
                    DW_CFA_DEF_CFA_OFFSET_SF => {
                        CfaInstruction::DefCfaOffset(unfactor(read_sleb128(bytes, &mut pos)?, at)?)
                    }
                    DW_CFA_VAL_OFFSET => {
                        let reg = reg_of(read_uleb128(bytes, &mut pos)?, at)?;
                        let factored = unsigned_offset(read_uleb128(bytes, &mut pos)?, at)?;
                        CfaInstruction::ValOffset {
                            reg,
                            cfa_offset: unfactor(factored, at)?,
                        }
                    }
                    DW_CFA_VAL_OFFSET_SF => {
                        let reg = reg_of(read_uleb128(bytes, &mut pos)?, at)?;
                        let factored = read_sleb128(bytes, &mut pos)?;
                        CfaInstruction::ValOffset {
                            reg,
                            cfa_offset: unfactor(factored, at)?,
                        }
                    }
                    DW_CFA_GNU_ARGS_SIZE => {
                        CfaInstruction::GnuArgsSize(read_uleb128(bytes, &mut pos)?)
                    }
                    DW_CFA_AARCH64_NEGATE_RA_STATE => CfaInstruction::NegateRaState,
                    DW_CFA_DEF_CFA_EXPRESSION => {
                        CfaInstruction::DefCfaExpression(block(&mut pos)?)
                    }
                    DW_CFA_EXPRESSION => {
                        let reg = reg_of(read_uleb128(bytes, &mut pos)?, at)?;
                        CfaInstruction::Expression {
                            reg,
                            expr: block(&mut pos)?,
                        }
                    }
                    DW_CFA_VAL_EXPRESSION => {
                        let reg = reg_of(read_uleb128(bytes, &mut pos)?, at)?;
                        CfaInstruction::ValExpression {
                            reg,
                            expr: block(&mut pos)?,
                        }
                    }
                    _ => {
                        return Err(EhError::Unsupported {
                            what: "DW_CFA opcode",
                            value: opcode,
                            offset: at,
                        });
                    }
                },
            };
            out.push(instruction);
        }
        Ok(out)
    }
}

/// An FDE instruction stream under construction: tracks the current code offset so callers
/// state *where* a rule changes and the right `DW_CFA_advance_loc*` form is chosen for them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CfiProgram {
    arch: Arch,
    bytes: Vec<u8>,
    loc: u32,
}

impl CfiProgram {
    pub fn new(arch: Arch) -> Self {
        CfiProgram {
            arch,
            bytes: Vec::new(),
            loc: 0,
        }
    }

    pub fn arch(&self) -> Arch {
        self.arch
    }

    /// Code offset (bytes from the function start) the next instruction applies from.
    pub fn current_loc(&self) -> u32 {
        self.loc
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Moves the location to `code_offset`, which must not be behind the current location and
    /// must be a multiple of the code alignment factor.
    pub fn advance_to(&mut self, code_offset: u32) -> Result<&mut Self, EhError> {
        let Some(delta) = code_offset.checked_sub(self.loc) else {
            return Err(EhError::InvalidPlan(format!(
                "CFI location moves backwards: {code_offset:#x} after {:#x}",
                self.loc
            )));
        };
        self.push(&CfaInstruction::AdvanceLoc(delta))
    }

    /// Appends one instruction at the current location.
    pub fn push(&mut self, instruction: &CfaInstruction) -> Result<&mut Self, EhError> {
        instruction.encode(self.arch.code_align(), self.arch.data_align(), &mut self.bytes)?;
        if let CfaInstruction::AdvanceLoc(delta) = instruction {
            self.loc = self.loc.checked_add(*delta).ok_or(EhError::OutOfRange {
                what: "CFI location",
                value: i128::from(self.loc) + i128::from(*delta),
            })?;
        }
        Ok(self)
    }
}

// ---------------------------------------------------------------------------------------------
// High-level frame description
// ---------------------------------------------------------------------------------------------

/// Code offsets, in bytes from the function's first instruction, at which each prologue step has
/// *completed* (the address of the instruction after it). They drive the
/// `DW_CFA_advance_loc` / `_loc1` / `_loc2` / `_loc4` instructions. An offset is only consulted
/// when the plan uses the step it belongs to.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrologueOffsets {
    /// SP has reached its final value: `CFA = SP + frame_size` from here on.
    pub frame_alloc: u32,
    /// The frame record (`x29`/`x30`) has been stored, or `push rbp` has executed.
    pub fp_save: u32,
    /// `mov x29, sp` / `mov rbp, rsp` has executed. Used when
    /// [`FrameUnwindPlan::cfa_on_fp`] is set.
    pub fp_setup: u32,
    /// Every register in `saved_gprs` / `saved_fprs` has been stored, and none has been
    /// overwritten yet.
    pub callee_saves: u32,
}

/// A function's frame, described the way a code generator knows it.
///
/// All save-slot offsets are relative to the **CFA** — the caller's SP immediately before the
/// call — and are therefore negative multiples of 8. `CFA - 8` is the top slot of the frame; on
/// x86-64 that slot is the return address.
///
/// The plan describes the prologue only: the rules stay in force to the end of the function,
/// which is what exception unwinding through call sites needs. A producer that also wants
/// instruction-exact epilogues (asynchronous unwinding) can take
/// [`cfi_program`](Self::cfi_program) and append `DW_CFA_remember_state` / `DW_CFA_restore` /
/// `DW_CFA_restore_state` itself.
///
/// The CFA is exact at every prologue instruction for these shapes:
///
/// * AArch64 `stp x29, x30, [sp, #-N]!` (allocation and record store are one instruction, so
///   `frame_alloc == fp_save`);
/// * AArch64 `stp x29, x30, [sp, #-16]!` then `sub sp, sp, #M` (`fp_save < frame_alloc`: the
///   record store is taken to be the push that moved SP down to the record);
/// * AArch64 `sub sp, sp, #N` then `stp x29, x30, [sp, #K]`;
/// * x86-64 `push rbp; mov rbp, rsp` followed by pushes and/or `sub rsp` with `cfa_on_fp`;
/// * x86-64 `sub rsp, N` followed by `mov` saves.
///
/// For other shapes — x86-64 without a frame pointer saving registers with several pushes —
/// the rules are exact once the prologue has finished but not between its instructions; build
/// those with [`CfiProgram`] and [`FdeSpec`] instead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameUnwindPlan {
    pub arch: Arch,
    /// Symbol the FDE's `pc_begin` relocation refers to. For code that may be linked into a
    /// shared object use a local symbol or the section symbol with
    /// [`func_addend`](Self::func_addend): linkers reject a PC-relative reference from
    /// read-only data to a global that could be preempted.
    pub func_symbol: String,
    /// Offset of the function's first instruction from `func_symbol` (non-zero when the
    /// relocation is against a section symbol).
    pub func_addend: i64,
    /// Size of the function's code in bytes.
    pub code_size: u32,
    /// `CFA - SP` once the prologue has finished: every byte the prologue takes off the stack.
    /// On x86-64 this includes the 8-byte return address (and `rbp` when pushed).
    pub frame_size: u32,
    /// AArch64 only: CFA-relative offset of the frame record. `x29` is saved there, `x30` eight
    /// bytes above. `None` for a function that keeps no frame record.
    pub fp_lr_offset: Option<i32>,
    /// x86-64 only: the prologue starts with `push rbp`, saving it at `CFA - 16`.
    pub rbp_saved: bool,
    /// After `prologue.fp_setup` the CFA is computed from the frame pointer instead of SP, so
    /// later SP movement (pushes, dynamic allocation) needs no further CFI. On AArch64 `x29`
    /// must point at the frame record.
    pub cfa_on_fp: bool,
    /// Callee-saved general registers as `(DWARF register, CFA-relative offset)`.
    pub saved_gprs: Vec<(u16, i32)>,
    /// Callee-saved FP/SIMD registers as `(DWARF register, CFA-relative offset)`; on AArch64
    /// `d8..d15` are registers 72..79.
    pub saved_fprs: Vec<(u16, i32)>,
    pub prologue: PrologueOffsets,
    /// Personality routine, e.g. `__gxx_personality_v0`. Selects the `"zPLR"` CIE.
    pub personality: Option<String>,
    /// Location of this function's LSDA in `.gcc_except_table`. Requires `personality`.
    pub lsda: Option<SymbolRef>,
}

impl FrameUnwindPlan {
    /// A frameless leaf: nothing saved, CFA as on entry. Fill in the rest with struct update
    /// syntax.
    pub fn new(arch: Arch, func_symbol: impl Into<String>, code_size: u32) -> Self {
        FrameUnwindPlan {
            arch,
            func_symbol: func_symbol.into(),
            func_addend: 0,
            code_size,
            frame_size: arch.entry_cfa_offset(),
            fp_lr_offset: None,
            rbp_saved: false,
            cfa_on_fp: false,
            saved_gprs: Vec::new(),
            saved_fprs: Vec::new(),
            prologue: PrologueOffsets::default(),
            personality: None,
            lsda: None,
        }
    }

    /// CFA-relative offset of the frame record / saved frame pointer, if the plan has one.
    fn fp_record_offset(&self) -> Option<i32> {
        match self.arch {
            Arch::Aarch64 => self.fp_lr_offset,
            Arch::X86_64 => self.rbp_saved.then_some(-16),
        }
    }

    /// Checks every invariant the encoder relies on.
    pub fn validate(&self) -> Result<(), EhError> {
        let invalid = |message: String| Err(EhError::InvalidPlan(message));
        let arch = self.arch;
        if self.code_size == 0 {
            return invalid(format!("`{}` has zero code size", self.func_symbol));
        }
        if self.func_symbol.is_empty() {
            return invalid("empty function symbol".into());
        }
        match arch {
            Arch::Aarch64 => {
                if self.rbp_saved {
                    return invalid("`rbp_saved` is x86-64 only; use `fp_lr_offset`".into());
                }
                if self.frame_size % 16 != 0 {
                    return invalid(format!(
                        "AArch64 frame size {} is not a multiple of 16",
                        self.frame_size
                    ));
                }
            }
            Arch::X86_64 => {
                if self.fp_lr_offset.is_some() {
                    return invalid("`fp_lr_offset` is AArch64 only; use `rbp_saved`".into());
                }
                let minimum = if self.rbp_saved { 16 } else { 8 };
                if self.frame_size % 8 != 0 || self.frame_size < minimum {
                    return invalid(format!(
                        "x86-64 frame size {} must be a multiple of 8 and at least {minimum}",
                        self.frame_size
                    ));
                }
            }
        }
        if i32::try_from(self.frame_size).is_err() {
            return invalid(format!("frame size {} exceeds 2 GiB", self.frame_size));
        }
        if self.cfa_on_fp && self.fp_record_offset().is_none() {
            return invalid("`cfa_on_fp` needs a saved frame pointer".into());
        }
        if self.lsda.is_some() && self.personality.is_none() {
            return invalid("an LSDA needs a personality routine".into());
        }

        // Every save slot, including the implicit ones, must be distinct and inside the frame.
        let mut slots: Vec<(u16, i64)> = Vec::new();
        if arch == Arch::X86_64 {
            slots.push((x86_64::RA, -8));
        }
        if let Some(offset) = self.fp_record_offset() {
            slots.push((arch.fp_reg(), i64::from(offset)));
            if arch == Arch::Aarch64 {
                slots.push((aarch64::LR, i64::from(offset) + 8));
            }
        }
        for (reg, offset) in &self.saved_gprs {
            if !arch.is_savable_gpr(*reg) {
                return invalid(format!("DWARF register {reg} is not a callee-saved GPR on {arch:?}"));
            }
            slots.push((*reg, i64::from(*offset)));
        }
        for (reg, offset) in &self.saved_fprs {
            if !arch.is_savable_fpr(*reg) {
                return invalid(format!("DWARF register {reg} is not an FP/SIMD register on {arch:?}"));
            }
            slots.push((*reg, i64::from(*offset)));
        }
        for (index, (reg, offset)) in slots.iter().enumerate() {
            if offset % 8 != 0 || *offset > -8 || *offset < -i64::from(self.frame_size) {
                return invalid(format!(
                    "register {reg} save offset {offset} is not an 8-byte slot inside the \
                     {}-byte frame",
                    self.frame_size
                ));
            }
            for (other_reg, other_offset) in &slots[..index] {
                if other_reg == reg {
                    return invalid(format!("register {reg} is saved twice"));
                }
                if other_offset == offset {
                    return invalid(format!(
                        "registers {other_reg} and {reg} share the slot at CFA{offset}"
                    ));
                }
            }
        }

        let has_saves = !self.saved_gprs.is_empty() || !self.saved_fprs.is_empty();
        let used_offsets = [
            (self.frame_size != arch.entry_cfa_offset(), self.prologue.frame_alloc, "frame_alloc"),
            (self.fp_record_offset().is_some(), self.prologue.fp_save, "fp_save"),
            (self.cfa_on_fp, self.prologue.fp_setup, "fp_setup"),
            (has_saves, self.prologue.callee_saves, "callee_saves"),
        ];
        for (used, offset, name) in used_offsets {
            if !used {
                continue;
            }
            if offset == 0 || offset > self.code_size || offset % arch.code_align() != 0 {
                return invalid(format!(
                    "prologue.{name} = {offset:#x} is not an instruction boundary inside the \
                     {:#x}-byte function",
                    self.code_size
                ));
            }
        }
        if self.cfa_on_fp && self.prologue.fp_setup < self.prologue.fp_save {
            return invalid("the frame pointer is set up before it is saved".into());
        }
        Ok(())
    }

    /// Lowers the plan to call frame instructions.
    pub fn cfi_program(&self) -> Result<CfiProgram, EhError> {
        self.validate()?;
        let arch = self.arch;
        let sp = arch.sp_reg();
        let fp = arch.fp_reg();
        let record = self.fp_record_offset();
        let has_saves = !self.saved_gprs.is_empty() || !self.saved_fprs.is_empty();

        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        enum Step {
            // Declaration order is the order steps apply in when they complete at the same
            // code offset.
            FpSave,
            FrameAlloc,
            FpSetup,
            CalleeSaves,
        }
        let mut steps: Vec<(u32, Step)> = Vec::new();
        if record.is_some() {
            steps.push((self.prologue.fp_save, Step::FpSave));
        }
        if self.frame_size != arch.entry_cfa_offset() {
            steps.push((self.prologue.frame_alloc, Step::FrameAlloc));
        }
        if self.cfa_on_fp {
            steps.push((self.prologue.fp_setup, Step::FpSetup));
        }
        if has_saves {
            steps.push((self.prologue.callee_saves, Step::CalleeSaves));
        }
        steps.sort();

        let mut program = CfiProgram::new(arch);
        let mut cfa = (sp, i64::from(arch.entry_cfa_offset()));
        let mut index = 0;
        while index < steps.len() {
            let code_offset = steps[index].0;
            let mut next_cfa = cfa;
            let mut saves: Vec<(u16, i64)> = Vec::new();
            while index < steps.len() && steps[index].0 == code_offset {
                match steps[index].1 {
                    Step::FpSave => {
                        let offset = i64::from(record.unwrap_or_default());
                        // Storing the record below the current CFA offset means the store was
                        // the push that moved SP down to it.
                        if next_cfa.0 == sp && next_cfa.1 < -offset {
                            next_cfa.1 = -offset;
                        }
                        saves.push((fp, offset));
                        if arch == Arch::Aarch64 {
                            saves.push((aarch64::LR, offset + 8));
                        }
                    }
                    Step::FrameAlloc => {
                        if next_cfa.0 == sp {
                            next_cfa.1 = i64::from(self.frame_size);
                        }
                    }
                    Step::FpSetup => {
                        // The frame pointer holds the address of the record it was saved in.
                        next_cfa = (fp, -i64::from(record.unwrap_or_default()));
                    }
                    Step::CalleeSaves => {
                        let all = self.saved_gprs.iter().chain(&self.saved_fprs);
                        saves.extend(all.map(|(reg, offset)| (*reg, i64::from(*offset))));
                    }
                }
                index += 1;
            }
            if next_cfa == cfa && saves.is_empty() {
                // Nothing changes here (SP moved after the CFA left it): no advance either.
                continue;
            }
            program.advance_to(code_offset)?;
            if next_cfa.0 != cfa.0 && next_cfa.1 != cfa.1 {
                program.push(&CfaInstruction::DefCfa {
                    reg: next_cfa.0,
                    offset: next_cfa.1,
                })?;
            } else if next_cfa.0 != cfa.0 {
                program.push(&CfaInstruction::DefCfaRegister(next_cfa.0))?;
            } else if next_cfa.1 != cfa.1 {
                program.push(&CfaInstruction::DefCfaOffset(next_cfa.1))?;
            }
            cfa = next_cfa;
            for (reg, cfa_offset) in saves {
                program.push(&CfaInstruction::Offset { reg, cfa_offset })?;
            }
        }
        Ok(program)
    }

    /// The low-level FDE description this plan lowers to.
    pub fn fde_spec(&self) -> Result<FdeSpec, EhError> {
        Ok(FdeSpec {
            function: SymbolRef::new(self.func_symbol.clone(), self.func_addend),
            code_size: self.code_size,
            personality: self.personality.clone(),
            lsda: self.lsda.clone(),
            instructions: self.cfi_program()?.bytes().to_vec(),
        })
    }

    /// Emits a complete single-function `.eh_frame` section: one CIE, one FDE, and a
    /// terminating zero length word when `terminator` is set.
    pub fn emit_eh_frame(&self, terminator: bool) -> Result<EhFrameSection, EhError> {
        let mut builder = EhFrameBuilder::new(self.arch);
        builder.add_function(self)?;
        Ok(builder.finish(terminator))
    }
}

// ---------------------------------------------------------------------------------------------
// Section builder
// ---------------------------------------------------------------------------------------------

/// One FDE at instruction level: where the function is and its encoded CFA instructions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FdeSpec {
    pub function: SymbolRef,
    pub code_size: u32,
    pub personality: Option<String>,
    pub lsda: Option<SymbolRef>,
    /// Encoded instructions, e.g. [`CfiProgram::bytes`].
    pub instructions: Vec<u8>,
}

/// Where the builder put an FDE; offsets are from the start of `.eh_frame`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FdeInfo {
    pub fde_offset: u32,
    pub cie_offset: u32,
    /// The `pc_begin` field, target of the function relocation.
    pub pc_begin_offset: u32,
    /// The LSDA pointer field, present for `"zPLR"` FDEs.
    pub lsda_offset: Option<u32>,
}

/// A finished `.eh_frame` section and everything needed to place it in an ELF64 object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EhFrameSection {
    pub arch: Arch,
    /// Section contents; relocated fields are zero (the addend lives in the `Elf64_Rela`).
    pub bytes: Vec<u8>,
    /// Relocations in ascending offset order. All are 32-bit PC-relative.
    pub relocs: Vec<EhReloc>,
    /// One `DW.ref.*` slot per distinct personality routine.
    pub personality_slots: Vec<IndirectSlot>,
    pub fdes: Vec<FdeInfo>,
    /// The section ends with a zero length word.
    pub has_terminator: bool,
}

impl EhFrameSection {
    /// Section alignment (`sh_addralign`).
    pub const ALIGN: u64 = RECORD_ALIGN as u64;

    /// The exact `Elf64_Rela` records for `.rela.eh_frame`.
    pub fn rela_records(
        &self,
        sym_index: impl FnMut(&str) -> Option<u32>,
    ) -> Result<Vec<Elf64Rela>, EhError> {
        resolve_relocs(&self.relocs, sym_index)
    }
}

/// Accumulates CIEs and FDEs into one `.eh_frame` section. CIEs are shared: one `"zR"` CIE, and
/// one `"zPLR"` CIE per distinct personality routine.
#[derive(Debug, Clone)]
pub struct EhFrameBuilder {
    arch: Arch,
    bytes: Vec<u8>,
    relocs: Vec<EhReloc>,
    cies: Vec<(Option<String>, u32)>,
    slots: Vec<IndirectSlot>,
    fdes: Vec<FdeInfo>,
}

fn section_offset(len: usize) -> Result<u32, EhError> {
    u32::try_from(len).map_err(|_| EhError::OutOfRange {
        what: ".eh_frame size",
        value: len as i128,
    })
}

impl EhFrameBuilder {
    pub fn new(arch: Arch) -> Self {
        EhFrameBuilder {
            arch,
            bytes: Vec::new(),
            relocs: Vec::new(),
            cies: Vec::new(),
            slots: Vec::new(),
            fdes: Vec::new(),
        }
    }

    pub fn arch(&self) -> Arch {
        self.arch
    }

    /// Pads the record that began at `start` with `DW_CFA_nop` and patches its length word.
    fn close_record(&mut self, start: usize) {
        while (self.bytes.len() - start) % RECORD_ALIGN != 0 {
            self.bytes.push(DW_CFA_NOP);
        }
        let length = (self.bytes.len() - start - 4) as u32;
        self.bytes[start..start + 4].copy_from_slice(&length.to_le_bytes());
    }

    fn cie_for(&mut self, personality: Option<&str>) -> Result<u32, EhError> {
        if let Some((_, offset)) = self
            .cies
            .iter()
            .find(|(existing, _)| existing.as_deref() == personality)
        {
            return Ok(*offset);
        }
        let arch = self.arch;
        let start = self.bytes.len();
        let cie_offset = section_offset(start)?;
        self.bytes.extend_from_slice(&[0; 4]); // length, patched by close_record
        self.bytes.extend_from_slice(&[0; 4]); // CIE id
        self.bytes.push(1); // version
        let augmentation: &[u8] = if personality.is_some() { b"zPLR\0" } else { b"zR\0" };
        self.bytes.extend_from_slice(augmentation);
        write_uleb128(&mut self.bytes, u64::from(arch.code_align()));
        write_sleb128(&mut self.bytes, arch.data_align());
        self.bytes.push(arch.ra_reg() as u8); // version 1: a single byte
        match personality {
            Some(name) => {
                // P: encoding + pointer, L: LSDA encoding, R: FDE encoding.
                write_uleb128(&mut self.bytes, 7);
                self.bytes.push(DW_EH_PE_INDIRECT_PCREL_SDATA4);
                let slot = IndirectSlot::new(arch, name);
                self.relocs.push(EhReloc {
                    offset: self.bytes.len() as u64,
                    r_type: arch.pc32_reloc(),
                    symbol: slot.symbol.clone(),
                    addend: 0,
                });
                self.slots.push(slot);
                self.bytes.extend_from_slice(&[0; 4]);
                self.bytes.push(DW_EH_PE_PCREL_SDATA4);
                self.bytes.push(DW_EH_PE_PCREL_SDATA4);
            }
            None => {
                write_uleb128(&mut self.bytes, 1);
                self.bytes.push(DW_EH_PE_PCREL_SDATA4);
            }
        }
        // Initial rules: CFA = SP + entry offset; on x86-64 the return address is at CFA - 8.
        let mut initial = Vec::new();
        CfaInstruction::DefCfa {
            reg: arch.sp_reg(),
            offset: i64::from(arch.entry_cfa_offset()),
        }
        .encode(arch.code_align(), arch.data_align(), &mut initial)?;
        if arch == Arch::X86_64 {
            CfaInstruction::Offset {
                reg: x86_64::RA,
                cfa_offset: -8,
            }
            .encode(arch.code_align(), arch.data_align(), &mut initial)?;
        }
        self.bytes.extend_from_slice(&initial);
        self.close_record(start);
        self.cies.push((personality.map(str::to_string), cie_offset));
        Ok(cie_offset)
    }

    /// Appends the FDE for `plan`, creating its CIE on first use.
    pub fn add_function(&mut self, plan: &FrameUnwindPlan) -> Result<FdeInfo, EhError> {
        if plan.arch != self.arch {
            return Err(EhError::InvalidPlan(format!(
                "plan for {:?} added to a {:?} section",
                plan.arch, self.arch
            )));
        }
        self.add_fde(&plan.fde_spec()?)
    }

    /// Appends an FDE from already-encoded instructions, creating its CIE on first use.
    pub fn add_fde(&mut self, fde: &FdeSpec) -> Result<FdeInfo, EhError> {
        if fde.lsda.is_some() && fde.personality.is_none() {
            return Err(EhError::InvalidPlan(
                "an LSDA needs a personality routine".into(),
            ));
        }
        if fde.code_size == 0 {
            return Err(EhError::InvalidPlan(format!(
                "`{}` has zero code size",
                fde.function.symbol
            )));
        }
        // Reject instruction bytes that do not decode: a bad FDE is only found at unwind time.
        CfaInstruction::decode_all(
            &fde.instructions,
            u64::from(self.arch.code_align()),
            self.arch.data_align(),
        )?;
        let arch = self.arch;
        let cie_offset = self.cie_for(fde.personality.as_deref())?;
        let start = self.bytes.len();
        let fde_offset = section_offset(start)?;
        self.bytes.extend_from_slice(&[0; 4]); // length, patched by close_record
        // CIE pointer: distance from this field back to the CIE.
        self.bytes
            .extend_from_slice(&(fde_offset + 4 - cie_offset).to_le_bytes());
        let pc_begin_offset = section_offset(self.bytes.len())?;
        self.relocs.push(EhReloc {
            offset: u64::from(pc_begin_offset),
            r_type: arch.pc32_reloc(),
            symbol: fde.function.symbol.clone(),
            addend: fde.function.addend,
        });
        self.bytes.extend_from_slice(&[0; 4]); // pc_begin
        self.bytes.extend_from_slice(&fde.code_size.to_le_bytes()); // pc_range
        let mut lsda_offset = None;
        if fde.personality.is_some() {
            write_uleb128(&mut self.bytes, 4);
            let offset = section_offset(self.bytes.len())?;
            lsda_offset = Some(offset);
            // A function without an LSDA under a "zPLR" CIE stores 0, which reads as null.
            if let Some(lsda) = &fde.lsda {
                self.relocs.push(EhReloc {
                    offset: u64::from(offset),
                    r_type: arch.pc32_reloc(),
                    symbol: lsda.symbol.clone(),
                    addend: lsda.addend,
                });
            }
            self.bytes.extend_from_slice(&[0; 4]);
        } else {
            write_uleb128(&mut self.bytes, 0);
        }
        self.bytes.extend_from_slice(&fde.instructions);
        self.close_record(start);
        let info = FdeInfo {
            fde_offset,
            cie_offset,
            pc_begin_offset,
            lsda_offset,
        };
        self.fdes.push(info);
        Ok(info)
    }

    /// Finishes the section. Set `terminator` only for the last `.eh_frame` input of a link (or
    /// a section that is loaded as-is): a zero length word ends the unwinder's linear scan.
    pub fn finish(mut self, terminator: bool) -> EhFrameSection {
        if terminator {
            self.bytes.extend_from_slice(&[0; 4]);
        }
        EhFrameSection {
            arch: self.arch,
            bytes: self.bytes,
            relocs: self.relocs,
            personality_slots: self.slots,
            fdes: self.fdes,
            has_terminator: terminator,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn aarch64_plan() -> FrameUnwindPlan {
        // stp x29, x30, [sp, #-32]! ; mov x29, sp ; stp x19, x20, [sp, #16] ; ...
        FrameUnwindPlan {
            frame_size: 32,
            fp_lr_offset: Some(-32),
            saved_gprs: vec![(aarch64::X19, -16), (aarch64::X20, -8)],
            prologue: PrologueOffsets {
                frame_alloc: 4,
                fp_save: 4,
                fp_setup: 8,
                callee_saves: 12,
            },
            ..FrameUnwindPlan::new(Arch::Aarch64, "f", 48)
        }
    }

    fn x86_plan() -> FrameUnwindPlan {
        // push rbp ; mov rbp, rsp ; push rbx ; push r12 ; sub rsp, 16 ; ...
        FrameUnwindPlan {
            frame_size: 48,
            rbp_saved: true,
            cfa_on_fp: true,
            saved_gprs: vec![(x86_64::RBX, -24), (x86_64::R12, -32)],
            prologue: PrologueOffsets {
                frame_alloc: 11,
                fp_save: 1,
                fp_setup: 4,
                callee_saves: 7,
            },
            ..FrameUnwindPlan::new(Arch::X86_64, "g", 40)
        }
    }

    fn decode(plan: &FrameUnwindPlan) -> Vec<CfaInstruction> {
        let program = plan.cfi_program().unwrap();
        CfaInstruction::decode_all(
            program.bytes(),
            u64::from(plan.arch.code_align()),
            plan.arch.data_align(),
        )
        .unwrap()
    }

    #[test]
    fn arch_constants() {
        let a = Arch::Aarch64;
        assert_eq!((a.e_machine(), a.code_align(), a.data_align(), a.ra_reg()), (183, 4, -8, 30));
        assert_eq!((a.sp_reg(), a.fp_reg(), a.pc32_reloc(), a.abs64_reloc()), (31, 29, 261, 257));
        let x = Arch::X86_64;
        assert_eq!((x.e_machine(), x.code_align(), x.data_align(), x.ra_reg()), (62, 1, -8, 16));
        assert_eq!((x.sp_reg(), x.fp_reg(), x.pc32_reloc(), x.abs64_reloc()), (7, 6, 2, 1));
        assert_eq!(Arch::from_e_machine(183), Some(Arch::Aarch64));
        assert_eq!(Arch::from_e_machine(62), Some(Arch::X86_64));
        assert_eq!(Arch::from_e_machine(3), None);
        assert_eq!((x86_64::RBX, x86_64::RBP, x86_64::R12, x86_64::R15), (3, 6, 12, 15));
        assert_eq!((aarch64::X19, aarch64::X28, aarch64::V8, aarch64::V15), (19, 28, 72, 79));
    }

    #[test]
    fn aarch64_zr_section_is_byte_exact() {
        let section = aarch64_plan().emit_eh_frame(true).unwrap();
        #[rustfmt::skip]
        let expected: Vec<u8> = vec![
            // CIE
            0x14, 0, 0, 0,          // length 20
            0, 0, 0, 0,             // CIE id
            1,                      // version
            b'z', b'R', 0,          // augmentation
            4,                      // code alignment factor
            0x78,                   // data alignment factor -8
            30,                     // return address register
            1,                      // augmentation data length
            0x1b,                   // FDE encoding: pcrel | sdata4
            0x0c, 31, 0,            // DW_CFA_def_cfa sp, 0
            0, 0, 0, 0,             // DW_CFA_nop padding to 8 bytes
            // FDE
            0x1c, 0, 0, 0,          // length 28
            0x1c, 0, 0, 0,          // CIE pointer: 0x1c back from this field
            0, 0, 0, 0,             // pc_begin (R_AARCH64_PREL32)
            48, 0, 0, 0,            // pc_range
            0,                      // augmentation data length
            0x41,                   // DW_CFA_advance_loc 1 (4 bytes)
            0x0e, 32,               // DW_CFA_def_cfa_offset 32
            0x9d, 4,                // DW_CFA_offset x29 at cfa-32
            0x9e, 3,                // DW_CFA_offset x30 at cfa-24
            0x42,                   // DW_CFA_advance_loc 2 (8 bytes)
            0x93, 2,                // DW_CFA_offset x19 at cfa-16
            0x94, 1,                // DW_CFA_offset x20 at cfa-8
            0, 0, 0,                // DW_CFA_nop padding
            // terminator
            0, 0, 0, 0,
        ];
        assert_eq!(section.bytes, expected);
        assert_eq!(
            section.relocs,
            vec![EhReloc { offset: 0x20, r_type: R_AARCH64_PREL32, symbol: "f".into(), addend: 0 }]
        );
        assert_eq!(
            section.fdes,
            vec![FdeInfo { fde_offset: 0x18, cie_offset: 0, pc_begin_offset: 0x20, lsda_offset: None }]
        );
        assert!(section.personality_slots.is_empty());
        assert!(section.has_terminator);
        // Without the terminator every record is a multiple of 8 bytes.
        let bare = aarch64_plan().emit_eh_frame(false).unwrap();
        assert_eq!(bare.bytes, expected[..expected.len() - 4]);
        assert_eq!(bare.bytes.len() % RECORD_ALIGN, 0);
    }

    #[test]
    fn x86_64_zr_section_is_byte_exact() {
        let section = x86_plan().emit_eh_frame(false).unwrap();
        #[rustfmt::skip]
        let expected: Vec<u8> = vec![
            // CIE
            0x14, 0, 0, 0,          // length 20
            0, 0, 0, 0,             // CIE id
            1,                      // version
            b'z', b'R', 0,          // augmentation
            1,                      // code alignment factor
            0x78,                   // data alignment factor -8
            16,                     // return address register
            1,                      // augmentation data length
            0x1b,                   // FDE encoding
            0x0c, 7, 8,             // DW_CFA_def_cfa rsp, 8
            0x90, 1,                // DW_CFA_offset rip at cfa-8
            0, 0,                   // padding
            // FDE
            0x1c, 0, 0, 0,          // length 28
            0x1c, 0, 0, 0,          // CIE pointer
            0, 0, 0, 0,             // pc_begin (R_X86_64_PC32)
            40, 0, 0, 0,            // pc_range
            0,                      // augmentation data length
            0x41,                   // advance 1
            0x0e, 16,               // DW_CFA_def_cfa_offset 16
            0x86, 2,                // DW_CFA_offset rbp at cfa-16
            0x43,                   // advance 3
            0x0d, 6,                // DW_CFA_def_cfa_register rbp
            0x43,                   // advance 3
            0x83, 3,                // DW_CFA_offset rbx at cfa-24
            0x8c, 4,                // DW_CFA_offset r12 at cfa-32
            0, 0,                   // padding (frame_alloc emits nothing: the CFA is on rbp)
        ];
        assert_eq!(section.bytes, expected);
        assert_eq!(
            section.relocs,
            vec![EhReloc { offset: 0x20, r_type: R_X86_64_PC32, symbol: "g".into(), addend: 0 }]
        );
    }

    #[test]
    fn zplr_cie_uses_an_indirect_personality_slot_and_pcrel_lsda() {
        for arch in [Arch::Aarch64, Arch::X86_64] {
            let base = if arch == Arch::Aarch64 { aarch64_plan() } else { x86_plan() };
            let plan = FrameUnwindPlan {
                func_symbol: ".text".into(),
                func_addend: 0x40,
                personality: Some("__gxx_personality_v0".into()),
                lsda: Some(SymbolRef::new(".gcc_except_table", 0x10)),
                ..base
            };
            let section = plan.emit_eh_frame(false).unwrap();
            let bytes = &section.bytes;
            assert_eq!(&bytes[8..14], b"\x01zPLR\0");
            // code_align, data_align, ra, aug length 7, 0x9b, 4-byte slot, 0x1b, 0x1b
            assert_eq!(bytes[14], arch.code_align() as u8);
            assert_eq!(bytes[15], 0x78);
            assert_eq!(bytes[16], arch.ra_reg() as u8);
            assert_eq!(bytes[17], 7);
            assert_eq!(bytes[18], 0x9b);
            assert_eq!(&bytes[19..23], [0; 4]);
            assert_eq!(&bytes[23..25], [0x1b, 0x1b]);

            let fde = section.fdes[0];
            assert_eq!(fde.lsda_offset, Some(fde.pc_begin_offset + 9));
            assert_eq!(bytes[fde.pc_begin_offset as usize + 8], 4, "FDE augmentation length");
            let pc32 = arch.pc32_reloc();
            assert_eq!(
                section.relocs,
                vec![
                    EhReloc {
                        offset: 19,
                        r_type: pc32,
                        symbol: "DW.ref.__gxx_personality_v0".into(),
                        addend: 0,
                    },
                    EhReloc {
                        offset: u64::from(fde.pc_begin_offset),
                        r_type: pc32,
                        symbol: ".text".into(),
                        addend: 0x40,
                    },
                    EhReloc {
                        offset: u64::from(fde.pc_begin_offset) + 9,
                        r_type: pc32,
                        symbol: ".gcc_except_table".into(),
                        addend: 0x10,
                    },
                ]
            );
            // No relocation in .eh_frame is absolute: nothing can force DT_TEXTREL.
            assert!(section.relocs.iter().all(|reloc| reloc.r_type == pc32));

            let slot = &section.personality_slots[0];
            assert_eq!(slot.symbol, "DW.ref.__gxx_personality_v0");
            assert_eq!(slot.section, ".data.rel.local.DW.ref.__gxx_personality_v0");
            assert_eq!(slot.bytes(), [0; 8]);
            assert_eq!(
                slot.reloc(),
                EhReloc {
                    offset: 0,
                    r_type: arch.abs64_reloc(),
                    symbol: "__gxx_personality_v0".into(),
                    addend: 0,
                }
            );
        }
    }

    #[test]
    fn cies_are_shared_per_personality() {
        let mut builder = EhFrameBuilder::new(Arch::Aarch64);
        let plain = aarch64_plan();
        let with_eh = FrameUnwindPlan {
            personality: Some("__gxx_personality_v0".into()),
            lsda: Some(SymbolRef::new("lsda0", 0)),
            ..aarch64_plan()
        };
        // Personality but no LSDA: shares the "zPLR" CIE and stores a null LSDA pointer.
        let no_lsda = FrameUnwindPlan {
            lsda: None,
            ..with_eh.clone()
        };
        let a = builder.add_function(&plain).unwrap();
        let b = builder.add_function(&with_eh).unwrap();
        let c = builder.add_function(&plain).unwrap();
        let d = builder.add_function(&no_lsda).unwrap();
        assert_eq!(a.cie_offset, c.cie_offset);
        assert_eq!(b.cie_offset, d.cie_offset);
        assert_ne!(a.cie_offset, b.cie_offset);
        let section = builder.finish(false);
        assert_eq!(section.personality_slots.len(), 1);
        assert_eq!(section.fdes.len(), 4);
        let lsda_relocs = section.relocs.iter().filter(|r| r.symbol == "lsda0").count();
        assert_eq!(lsda_relocs, 1);
        assert!(d.lsda_offset.is_some());
        // Relocations come out in ascending offset order.
        assert!(section.relocs.windows(2).all(|pair| pair[0].offset < pair[1].offset));
        // Each FDE's CIE pointer leads back to its CIE.
        for fde in &section.fdes {
            let field = fde.fde_offset as usize + 4;
            let pointer = u32::from_le_bytes(section.bytes[field..field + 4].try_into().unwrap());
            assert_eq!(field as u32 - pointer, fde.cie_offset);
        }
    }

    #[test]
    fn advance_loc_picks_the_narrowest_form() {
        let mut program = CfiProgram::new(Arch::Aarch64);
        program.advance_to(4).unwrap(); // factored 1
        program.advance_to(4 + 63 * 4).unwrap(); // factored 63: last primary-opcode delta
        program.advance_to(256 + 64 * 4).unwrap(); // factored 64: first advance_loc1
        let after_loc1 = program.current_loc();
        program.advance_to(after_loc1 + 255 * 4).unwrap(); // last advance_loc1
        let at = program.current_loc();
        program.advance_to(at + 256 * 4).unwrap(); // first advance_loc2
        let at = program.current_loc();
        program.advance_to(at + 0xffff * 4).unwrap(); // last advance_loc2
        let at = program.current_loc();
        program.advance_to(at + 0x1_0000 * 4).unwrap(); // first advance_loc4
        #[rustfmt::skip]
        assert_eq!(
            program.bytes(),
            [
                0x41,
                0x7f,
                DW_CFA_ADVANCE_LOC1, 0x40,
                DW_CFA_ADVANCE_LOC1, 0xff,
                DW_CFA_ADVANCE_LOC2, 0x00, 0x01,
                DW_CFA_ADVANCE_LOC2, 0xff, 0xff,
                DW_CFA_ADVANCE_LOC4, 0x00, 0x00, 0x01, 0x00,
            ]
        );
        // A zero advance emits nothing; a misaligned or backwards one is rejected.
        let len = program.bytes().len();
        let here = program.current_loc();
        program.advance_to(here).unwrap();
        assert_eq!(program.bytes().len(), len);
        assert!(program.advance_to(here + 2).is_err());
        assert!(program.advance_to(here - 4).is_err());

        // x86-64 has code alignment 1, so byte deltas are used unfactored.
        let mut x86 = CfiProgram::new(Arch::X86_64);
        x86.advance_to(63).unwrap().advance_to(63 + 64).unwrap();
        assert_eq!(x86.bytes(), [0x7f, DW_CFA_ADVANCE_LOC1, 64]);
    }

    #[test]
    fn offset_picks_the_right_opcode() {
        let encode = |instruction: CfaInstruction| {
            let mut out = Vec::new();
            instruction.encode(4, -8, &mut out).map(|()| out)
        };
        // d8 is DWARF register 72: above 63, so the extended form.
        assert_eq!(
            encode(CfaInstruction::Offset { reg: aarch64::V8, cfa_offset: -32 }).unwrap(),
            [DW_CFA_OFFSET_EXTENDED, 72, 4]
        );
        assert_eq!(
            encode(CfaInstruction::Offset { reg: 19, cfa_offset: -16 }).unwrap(),
            [0x80 | 19, 2]
        );
        // A slot above the CFA has a negative factored offset.
        assert_eq!(
            encode(CfaInstruction::Offset { reg: 19, cfa_offset: 16 }).unwrap(),
            [DW_CFA_OFFSET_EXTENDED_SF, 19, 0x7e]
        );
        assert!(encode(CfaInstruction::Offset { reg: 19, cfa_offset: -12 }).is_err());
        assert_eq!(
            encode(CfaInstruction::DefCfa { reg: 29, offset: 64 }).unwrap(),
            [DW_CFA_DEF_CFA, 29, 64]
        );
        assert_eq!(
            encode(CfaInstruction::DefCfa { reg: 29, offset: -16 }).unwrap(),
            [DW_CFA_DEF_CFA_SF, 29, 2]
        );
        assert_eq!(
            encode(CfaInstruction::DefCfaOffset(-8)).unwrap(),
            [DW_CFA_DEF_CFA_OFFSET_SF, 1]
        );
        assert_eq!(encode(CfaInstruction::Restore(30)).unwrap(), [0xc0 | 30]);
        assert_eq!(encode(CfaInstruction::Restore(72)).unwrap(), [DW_CFA_RESTORE_EXTENDED, 72]);
    }

    #[test]
    fn every_instruction_round_trips() {
        let instructions = vec![
            CfaInstruction::AdvanceLoc(4),
            CfaInstruction::DefCfa { reg: 31, offset: 0 },
            CfaInstruction::DefCfa { reg: 29, offset: -48 },
            CfaInstruction::DefCfaRegister(29),
            CfaInstruction::DefCfaOffset(4096),
            CfaInstruction::DefCfaOffset(-64),
            CfaInstruction::AdvanceLoc(1024),
            CfaInstruction::Offset { reg: 19, cfa_offset: -16 },
            CfaInstruction::Offset { reg: 79, cfa_offset: -1024 },
            CfaInstruction::Offset { reg: 20, cfa_offset: 8 },
            CfaInstruction::ValOffset { reg: 31, cfa_offset: -8 },
            CfaInstruction::ValOffset { reg: 31, cfa_offset: 8 },
            CfaInstruction::AdvanceLoc(0x10_0000),
            CfaInstruction::Restore(19),
            CfaInstruction::Restore(72),
            CfaInstruction::Undefined(30),
            CfaInstruction::SameValue(21),
            CfaInstruction::Register { reg: 30, in_reg: 17 },
            CfaInstruction::RememberState,
            CfaInstruction::RestoreState,
            CfaInstruction::GnuArgsSize(48),
            CfaInstruction::NegateRaState,
            CfaInstruction::DefCfaExpression(vec![0x8f, 0x10, 0x06]),
            CfaInstruction::Expression { reg: 19, expr: vec![0x8f, 0x70] },
            CfaInstruction::ValExpression { reg: 31, expr: vec![] },
            CfaInstruction::Nop,
            CfaInstruction::Nop,
        ];
        let mut bytes = Vec::new();
        for instruction in &instructions {
            instruction.encode(4, -8, &mut bytes).unwrap();
        }
        assert_eq!(CfaInstruction::decode_all(&bytes, 4, -8).unwrap(), instructions);
    }

    #[test]
    fn decoder_rejects_truncated_and_unknown_input() {
        for bytes in [
            &[DW_CFA_ADVANCE_LOC2, 0x01][..],
            &[DW_CFA_ADVANCE_LOC4, 0, 0, 0],
            &[DW_CFA_DEF_CFA, 31],
            &[DW_CFA_OFFSET | 19],
            &[DW_CFA_DEF_CFA_EXPRESSION, 4, 1, 2],
            &[DW_CFA_EXPRESSION, 19, 0xff, 0xff, 0xff, 0xff, 0x0f],
            &[DW_CFA_SET_LOC, 0, 0, 0, 0],
            &[0x3f],
            &[DW_CFA_DEF_CFA_OFFSET, 0x80],
        ] {
            assert!(CfaInstruction::decode_all(bytes, 4, -8).is_err(), "{bytes:02x?}");
        }
        // Every prefix of a valid stream either decodes or errors; it never panics.
        let mut valid = Vec::new();
        for instruction in decode(&aarch64_plan()) {
            instruction.encode(4, -8, &mut valid).unwrap();
        }
        for end in 0..=valid.len() {
            let _ = CfaInstruction::decode_all(&valid[..end], 4, -8);
        }
    }

    #[test]
    fn plan_lowering_covers_the_documented_prologue_shapes() {
        use CfaInstruction::*;
        // stp x29, x30, [sp, #-16]! ; mov x29, sp ; sub sp, sp, #48 ; saves, CFA on x29.
        let split = FrameUnwindPlan {
            frame_size: 64,
            fp_lr_offset: Some(-16),
            cfa_on_fp: true,
            saved_gprs: vec![(aarch64::X19, -32), (aarch64::X20, -24)],
            saved_fprs: vec![(aarch64::V8, -48), (aarch64::V8 + 1, -40)],
            prologue: PrologueOffsets { frame_alloc: 12, fp_save: 4, fp_setup: 8, callee_saves: 20 },
            ..FrameUnwindPlan::new(Arch::Aarch64, "split", 64)
        };
        assert_eq!(
            decode(&split),
            vec![
                AdvanceLoc(4),
                DefCfaOffset(16),
                Offset { reg: 29, cfa_offset: -16 },
                Offset { reg: 30, cfa_offset: -8 },
                AdvanceLoc(4),
                DefCfaRegister(29),
                // frame_alloc at 12 emits nothing: the CFA no longer depends on SP.
                AdvanceLoc(12),
                Offset { reg: 19, cfa_offset: -32 },
                Offset { reg: 20, cfa_offset: -24 },
                Offset { reg: 72, cfa_offset: -48 },
                Offset { reg: 73, cfa_offset: -40 },
            ]
        );

        // sub sp, sp, #64 ; stp x29, x30, [sp, #16] ; add x29, sp, #16, CFA moved to x29.
        let sub_first = FrameUnwindPlan {
            frame_size: 64,
            fp_lr_offset: Some(-48),
            cfa_on_fp: true,
            prologue: PrologueOffsets { frame_alloc: 4, fp_save: 8, fp_setup: 12, callee_saves: 0 },
            ..FrameUnwindPlan::new(Arch::Aarch64, "sub_first", 64)
        };
        assert_eq!(
            decode(&sub_first),
            vec![
                AdvanceLoc(4),
                DefCfaOffset(64),
                AdvanceLoc(4),
                Offset { reg: 29, cfa_offset: -48 },
                Offset { reg: 30, cfa_offset: -40 },
                AdvanceLoc(4),
                DefCfa { reg: 29, offset: 48 },
            ]
        );

        // x86-64 frameless: sub rsp, 40 ; mov [rsp+32], rbx.
        let frameless = FrameUnwindPlan {
            frame_size: 48,
            saved_gprs: vec![(x86_64::RBX, -16)],
            prologue: PrologueOffsets { frame_alloc: 4, fp_save: 0, fp_setup: 0, callee_saves: 9 },
            ..FrameUnwindPlan::new(Arch::X86_64, "frameless", 32)
        };
        assert_eq!(
            decode(&frameless),
            vec![
                AdvanceLoc(4),
                DefCfaOffset(48),
                AdvanceLoc(5),
                Offset { reg: 3, cfa_offset: -16 },
            ]
        );

        // x86-64 push rbp without moving the CFA to it.
        let pushed = FrameUnwindPlan {
            frame_size: 32,
            rbp_saved: true,
            prologue: PrologueOffsets { frame_alloc: 8, fp_save: 1, fp_setup: 0, callee_saves: 0 },
            ..FrameUnwindPlan::new(Arch::X86_64, "pushed", 32)
        };
        assert_eq!(
            decode(&pushed),
            vec![
                AdvanceLoc(1),
                DefCfaOffset(16),
                Offset { reg: 6, cfa_offset: -16 },
                AdvanceLoc(7),
                DefCfaOffset(32),
            ]
        );

        // A leaf keeps the CIE's rules: no instructions at all.
        let leaf = FrameUnwindPlan::new(Arch::Aarch64, "leaf", 8);
        assert!(leaf.cfi_program().unwrap().bytes().is_empty());
    }

    #[test]
    fn wide_prologue_gaps_use_wider_advances() {
        let plan = FrameUnwindPlan {
            frame_size: 32,
            fp_lr_offset: Some(-32),
            cfa_on_fp: true,
            saved_gprs: vec![(aarch64::X19, -16)],
            prologue: PrologueOffsets {
                frame_alloc: 4,
                fp_save: 4 + 4 * 100,
                fp_setup: 4 + 4 * 100 + 4 * 300,
                callee_saves: 4 + 4 * 100 + 4 * 300 + 4 * 70_000,
            },
            ..FrameUnwindPlan::new(Arch::Aarch64, "wide", 4 * 80_000)
        };
        let bytes = plan.cfi_program().unwrap().bytes().to_vec();
        #[rustfmt::skip]
        assert_eq!(
            bytes,
            [
                0x41, DW_CFA_DEF_CFA_OFFSET, 32,
                DW_CFA_ADVANCE_LOC1, 100, 0x9d, 4, 0x9e, 3,
                DW_CFA_ADVANCE_LOC2, 0x2c, 0x01, DW_CFA_DEF_CFA_REGISTER, 29,
                DW_CFA_ADVANCE_LOC4, 0x70, 0x11, 0x01, 0x00, 0x93, 2,
            ]
        );
    }

    #[test]
    fn invalid_plans_are_rejected() {
        let bad = |edit: &dyn Fn(&mut FrameUnwindPlan)| {
            let mut plan = aarch64_plan();
            edit(&mut plan);
            plan.validate().is_err() && plan.emit_eh_frame(false).is_err()
        };
        assert!(aarch64_plan().validate().is_ok());
        assert!(bad(&|p| p.code_size = 0));
        assert!(bad(&|p| p.frame_size = 24)); // not 16-aligned
        assert!(bad(&|p| p.rbp_saved = true)); // wrong architecture's field
        assert!(bad(&|p| p.saved_gprs[0].1 = -12)); // not an 8-byte slot
        assert!(bad(&|p| p.saved_gprs[0].1 = -40)); // outside the frame
        assert!(bad(&|p| p.saved_gprs[0].1 = 0)); // at the CFA, not below it
        assert!(bad(&|p| p.saved_gprs[1].1 = -16)); // two registers in one slot
        assert!(bad(&|p| p.saved_gprs[1].0 = aarch64::X19)); // one register twice
        assert!(bad(&|p| p.saved_gprs[0].1 = -32)); // collides with the frame record
        assert!(bad(&|p| p.saved_gprs[0].0 = 3)); // x3 is not callee-saved
        assert!(bad(&|p| p.saved_fprs.push((64, -16)))); // not d8..d15
        assert!(bad(&|p| p.prologue.callee_saves = 10)); // not an instruction boundary
        assert!(bad(&|p| p.prologue.callee_saves = 52)); // past the end of the function
        assert!(bad(&|p| p.prologue.frame_alloc = 0));
        assert!(bad(&|p| p.lsda = Some(SymbolRef::new("lsda", 0)))); // LSDA without personality
        assert!(bad(&|p| {
            p.fp_lr_offset = None;
            p.cfa_on_fp = true;
        }));
        assert!(bad(&|p| {
            p.cfa_on_fp = true;
            p.prologue.fp_setup = 0;
        }));

        let mut x86 = x86_plan();
        x86.fp_lr_offset = Some(-16);
        assert!(x86.validate().is_err());
        let mut x86 = x86_plan();
        x86.saved_gprs.push((x86_64::R13, -8)); // the return address slot
        assert!(x86.validate().is_err());
        let mut x86 = x86_plan();
        x86.saved_gprs[0].0 = 1; // machine number of rbx's neighbour, not a DWARF callee-save
        assert!(x86.validate().is_err());
        let mut x86 = x86_plan();
        x86.frame_size = 8; // rbp pushed needs at least 16
        assert!(x86.validate().is_err());

        // A plan for the wrong architecture cannot be added to a section.
        assert!(EhFrameBuilder::new(Arch::X86_64).add_function(&aarch64_plan()).is_err());
        // Raw FDE instructions must decode.
        let garbage = FdeSpec {
            function: SymbolRef::new("f", 0),
            code_size: 4,
            personality: None,
            lsda: None,
            instructions: vec![DW_CFA_DEF_CFA],
        };
        assert!(EhFrameBuilder::new(Arch::Aarch64).add_fde(&garbage).is_err());
    }

    #[test]
    fn rela_records_are_exact() {
        let section = aarch64_plan().emit_eh_frame(false).unwrap();
        let records = section.rela_records(|name| (name == "f").then_some(7)).unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!((records[0].sym(), records[0].r_type()), (7, 261));
        #[rustfmt::skip]
        assert_eq!(
            rela_section_bytes(&records),
            [
                0x20, 0, 0, 0, 0, 0, 0, 0,       // r_offset
                0x05, 0x01, 0, 0, 7, 0, 0, 0,    // r_info = (7 << 32) | 261
                0, 0, 0, 0, 0, 0, 0, 0,          // r_addend
            ]
        );
        assert_eq!(
            section.rela_records(|_| None),
            Err(EhError::UnknownSymbol("f".into()))
        );
        let negative = Elf64Rela::new(4, 1, R_X86_64_PC32, -4).to_bytes();
        assert_eq!(&negative[16..], (-4i64).to_le_bytes());
    }
}
