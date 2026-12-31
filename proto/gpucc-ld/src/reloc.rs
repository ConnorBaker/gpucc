//! Architecture-aware relocation classification & parallel binary scatter patching
//! for both `EM_X86_64` and `EM_AARCH64`.

use crate::elf::*;

/// Returns `true` if `r_type` requires an 8-byte `.got` entry holding the target symbol's VMA.
#[inline]
pub fn reloc_needs_got_slot(arch: Arch, r_type: u32) -> bool {
    match arch {
        Arch::X86_64 => matches!(
            r_type,
            R_X86_64_GOT32
                | R_X86_64_GOTPCREL
                | R_X86_64_GOTPCRELX
                | R_X86_64_REX_GOTPCRELX
        ),
        Arch::AArch64 => matches!(
            r_type,
            R_AARCH64_ADR_GOT_PAGE | R_AARCH64_LD64_GOT_LO12_NC
        ),
    }
}

/// Returns `true` if `r_type` is an Initial-Exec TLS GOT relocation (`GOTTPOFF` / `TLSIE_*_GOTTPREL_*`).
#[inline]
pub fn reloc_is_tls_got_ie(arch: Arch, r_type: u32) -> bool {
    match arch {
        Arch::X86_64 => r_type == R_X86_64_GOTTPOFF,
        Arch::AArch64 => matches!(
            r_type,
            R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21 | R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC
        ),
    }
}

/// Returns `true` if `r_type` is a Local-Exec TLS TP-relative immediate relocation (`TPOFF32` / `TLSLE_*`).
#[inline]
pub fn reloc_is_tls_le(arch: Arch, r_type: u32) -> bool {
    match arch {
        Arch::X86_64 => r_type == R_X86_64_TPOFF32,
        Arch::AArch64 => matches!(
            r_type,
            R_AARCH64_TLSLE_ADD_TPREL_HI12
                | R_AARCH64_TLSLE_ADD_TPREL_LO12
                | R_AARCH64_TLSLE_ADD_TPREL_LO12_NC
        ),
    }
}

/// The dynamic (`dlopen`-safe) TLS access models a relocation can belong to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TlsDynKind {
    /// AArch64 TLS descriptor sequence (`R_AARCH64_TLSDESC_*`): a 2-qword `.got` descriptor.
    Desc,
    /// x86-64 General-Dynamic (`R_X86_64_TLSGD`): a `(module, offset)` `.got` pair.
    Gd,
    /// x86-64 Local-Dynamic (`R_X86_64_TLSLD`): the output's own `(module, 0)` `.got` pair.
    Ld,
    /// x86-64 `R_X86_64_DTPOFF32`: offset of a symbol inside its module's TLS block.
    DtpOff,
}

/// Classify a General-Dynamic / Local-Dynamic / TLS-descriptor relocation.
#[inline]
pub fn reloc_tls_dyn_kind(arch: Arch, r_type: u32) -> Option<TlsDynKind> {
    match arch {
        Arch::X86_64 => match r_type {
            R_X86_64_TLSGD => Some(TlsDynKind::Gd),
            R_X86_64_TLSLD => Some(TlsDynKind::Ld),
            R_X86_64_DTPOFF32 => Some(TlsDynKind::DtpOff),
            _ => None,
        },
        Arch::AArch64 => matches!(
            r_type,
            R_AARCH64_TLSDESC_ADR_PAGE21
                | R_AARCH64_TLSDESC_LD64_LO12
                | R_AARCH64_TLSDESC_ADD_LO12
                | R_AARCH64_TLSDESC_CALL
        )
        .then_some(TlsDynKind::Desc),
    }
}

/// Returns `true` if `r_type` uses the static TLS block (Initial-Exec or Local-Exec), which a
/// `dlopen`ed library can only do while glibc's static TLS surplus lasts (`DF_STATIC_TLS`).
#[inline]
pub fn reloc_is_static_tls(arch: Arch, r_type: u32) -> bool {
    reloc_is_tls_got_ie(arch, r_type) || reloc_is_tls_le(arch, r_type)
}

/// Returns `true` if `r_type` is any TLS relocation.
#[inline]
pub fn reloc_is_any_tls(arch: Arch, r_type: u32) -> bool {
    reloc_is_static_tls(arch, r_type) || reloc_tls_dyn_kind(arch, r_type).is_some()
}

/// Returns `true` if `r_type` is a direct call/jump relocation eligible for PLT redirection.
#[inline]
pub fn reloc_is_plt_branch(arch: Arch, r_type: u32, caller_is_exec: bool) -> bool {
    match arch {
        Arch::X86_64 => r_type == R_X86_64_PLT32 || (caller_is_exec && r_type == R_X86_64_PC32),
        Arch::AArch64 => matches!(r_type, R_AARCH64_CALL26 | R_AARCH64_JUMP26),
    }
}

/// Returns `true` if `r_type` can only be a call/jump (`PLT32` / `CALL26` / `JUMP26`), unlike the
/// ambiguous x86-64 `PC32`, which is also what `lea sym(%rip)` / `mov sym(%rip)` produce.
#[inline]
pub fn reloc_is_explicit_branch(arch: Arch, r_type: u32) -> bool {
    match arch {
        Arch::X86_64 => r_type == R_X86_64_PLT32,
        Arch::AArch64 => matches!(r_type, R_AARCH64_CALL26 | R_AARCH64_JUMP26),
    }
}

/// Returns `true` for the no-op marker relocations (`R_*_NONE`).
#[inline]
pub fn reloc_is_none(arch: Arch, r_type: u32) -> bool {
    match arch {
        Arch::X86_64 => r_type == R_X86_64_NONE,
        Arch::AArch64 => matches!(r_type, R_AARCH64_NONE | R_AARCH64_NONE_256),
    }
}

pub struct RelocContext<'a> {
    pub arch: Arch,
    pub obj_name: &'a str,
    pub sec_name: &'a str,
    pub r_offset: u64,
    pub r_type: u32,
    /// `S`: resolved target VMA.
    pub s: u64,
    /// `A`: signed addend.
    pub a: i64,
    /// `P`: VMA of the relocation site (`sec_vma + r_offset`).
    pub p: u64,
    /// `G`: VMA of the symbol's 8-byte `.got` slot (if `reloc_needs_got_slot`).
    pub g: Option<u64>,
    /// `GOT`: base VMA of the `.got` section.
    pub got_base: u64,
}

/// Patch a single relocation into `sec_buf` (which begins at `sec_vma`, so `r_offset` indexes directly).
pub fn apply_relocation(sec_buf: &mut [u8], ctx: &RelocContext<'_>) -> Result<(), LinkError> {
    match ctx.arch {
        Arch::X86_64 => apply_x86_64(sec_buf, ctx),
        Arch::AArch64 => apply_aarch64(sec_buf, ctx),
    }
}

fn check_slice(
    sec_buf: &[u8],
    off: usize,
    width: usize,
    ctx: &RelocContext<'_>,
) -> Result<(), LinkError> {
    if off.checked_add(width).is_none_or(|end| end > sec_buf.len()) {
        return Err(LinkError::RelocOverflow {
            object: ctx.obj_name.to_string(),
            section: ctx.sec_name.to_string(),
            offset: ctx.r_offset,
            r_type: ctx.r_type,
            detail: format!(
                "relocation write [0x{off:x}..0x{:x}) exceeds section size 0x{:x}",
                off.saturating_add(width),
                sec_buf.len()
            ),
        });
    }
    Ok(())
}

fn check_i32_range(val: i128, ctx: &RelocContext<'_>) -> Result<i32, LinkError> {
    if val < i32::MIN as i128 || val > i32::MAX as i128 {
        return Err(LinkError::RelocOverflow {
            object: ctx.obj_name.to_string(),
            section: ctx.sec_name.to_string(),
            offset: ctx.r_offset,
            r_type: ctx.r_type,
            detail: format!("signed 32-bit overflow: {val:#x}"),
        });
    }
    Ok(val as i32)
}

// ============================================================
// EM_X86_64 Relocations
// ============================================================
fn apply_x86_64(sec_buf: &mut [u8], ctx: &RelocContext<'_>) -> Result<(), LinkError> {
    let off = ctx.r_offset as usize;
    let s = ctx.s as i128;
    let a = ctx.a as i128;
    let p = ctx.p as i128;

    match ctx.r_type {
        R_X86_64_NONE => Ok(()),
        R_X86_64_64 => {
            check_slice(sec_buf, off, 8, ctx)?;
            let val = (s + a) as u64;
            write_u64_le(sec_buf, off, val);
            Ok(())
        }
        R_X86_64_PC64 => {
            check_slice(sec_buf, off, 8, ctx)?;
            let val = (s + a - p) as u64;
            write_u64_le(sec_buf, off, val);
            Ok(())
        }
        R_X86_64_PC32 | R_X86_64_PLT32 => {
            check_slice(sec_buf, off, 4, ctx)?;
            let disp = check_i32_range(s + a - p, ctx)?;
            write_u32_le(sec_buf, off, disp as u32);
            Ok(())
        }
        R_X86_64_GOTPCREL
        | R_X86_64_GOTPCRELX
        | R_X86_64_REX_GOTPCRELX
        | R_X86_64_GOTTPOFF
        | R_X86_64_TLSGD
        | R_X86_64_TLSLD => {
            check_slice(sec_buf, off, 4, ctx)?;
            let g = ctx.g.ok_or_else(|| LinkError::RelocOverflow {
                object: ctx.obj_name.to_string(),
                section: ctx.sec_name.to_string(),
                offset: ctx.r_offset,
                r_type: ctx.r_type,
                detail: "missing .got slot allocation".to_string(),
            })? as i128;
            let disp = check_i32_range(g + a - p, ctx)?;
            write_u32_le(sec_buf, off, disp as u32);
            Ok(())
        }
        // `S` carries the TP-relative (`TPOFF32`) or module-relative (`DTPOFF32`) TLS offset.
        R_X86_64_TPOFF32 | R_X86_64_DTPOFF32 => {
            check_slice(sec_buf, off, 4, ctx)?;
            let tpoff = (ctx.s as i64 as i128) + a;
            let disp = check_i32_range(tpoff, ctx)?;
            write_u32_le(sec_buf, off, disp as u32);
            Ok(())
        }
        R_X86_64_GOT32 => {
            check_slice(sec_buf, off, 4, ctx)?;
            let g = ctx.g.unwrap_or(ctx.got_base) as i128;
            let disp = check_i32_range(g + a - (ctx.got_base as i128), ctx)?;
            write_u32_le(sec_buf, off, disp as u32);
            Ok(())
        }
        R_X86_64_32 => {
            check_slice(sec_buf, off, 4, ctx)?;
            let val = s + a;
            if val < 0 || val > u32::MAX as i128 {
                return Err(LinkError::RelocOverflow {
                    object: ctx.obj_name.to_string(),
                    section: ctx.sec_name.to_string(),
                    offset: ctx.r_offset,
                    r_type: ctx.r_type,
                    detail: format!("unsigned 32-bit overflow: {val:#x}"),
                });
            }
            write_u32_le(sec_buf, off, val as u32);
            Ok(())
        }
        R_X86_64_32S => {
            check_slice(sec_buf, off, 4, ctx)?;
            let val = check_i32_range(s + a, ctx)?;
            write_u32_le(sec_buf, off, val as u32);
            Ok(())
        }
        other => Err(LinkError::UnsupportedReloc {
            arch: Arch::X86_64,
            object: ctx.obj_name.to_string(),
            section: ctx.sec_name.to_string(),
            r_type: other,
        }),
    }
}

// ============================================================
// EM_AARCH64 Relocations
// ============================================================
fn apply_aarch64(sec_buf: &mut [u8], ctx: &RelocContext<'_>) -> Result<(), LinkError> {
    let off = ctx.r_offset as usize;
    let s = ctx.s as i128;
    let a = ctx.a as i128;
    let p = ctx.p as i128;

    match ctx.r_type {
        R_AARCH64_NONE | R_AARCH64_NONE_256 => Ok(()),
        R_AARCH64_ABS64 => {
            check_slice(sec_buf, off, 8, ctx)?;
            write_u64_le(sec_buf, off, (s + a) as u64);
            Ok(())
        }
        R_AARCH64_ABS32 => {
            check_slice(sec_buf, off, 4, ctx)?;
            let val = s + a;
            if val < i32::MIN as i128 || val > u32::MAX as i128 {
                return Err(LinkError::RelocOverflow {
                    object: ctx.obj_name.to_string(),
                    section: ctx.sec_name.to_string(),
                    offset: ctx.r_offset,
                    r_type: ctx.r_type,
                    detail: format!("ABS32 overflow: {val:#x}"),
                });
            }
            write_u32_le(sec_buf, off, val as u32);
            Ok(())
        }
        R_AARCH64_PREL64 => {
            check_slice(sec_buf, off, 8, ctx)?;
            write_u64_le(sec_buf, off, (s + a - p) as u64);
            Ok(())
        }
        R_AARCH64_PREL32 => {
            check_slice(sec_buf, off, 4, ctx)?;
            let val = s + a - p;
            if val < i32::MIN as i128 || val > u32::MAX as i128 {
                return Err(LinkError::RelocOverflow {
                    object: ctx.obj_name.to_string(),
                    section: ctx.sec_name.to_string(),
                    offset: ctx.r_offset,
                    r_type: ctx.r_type,
                    detail: format!("PREL32 overflow: {val:#x}"),
                });
            }
            write_u32_le(sec_buf, off, val as u32);
            Ok(())
        }
        R_AARCH64_CALL26 | R_AARCH64_JUMP26 => {
            check_slice(sec_buf, off, 4, ctx)?;
            let diff = s + a - p;
            if diff < -(1_i128 << 27) || diff >= (1_i128 << 27) || (diff & 0x3) != 0 {
                return Err(LinkError::RelocOverflow {
                    object: ctx.obj_name.to_string(),
                    section: ctx.sec_name.to_string(),
                    offset: ctx.r_offset,
                    r_type: ctx.r_type,
                    detail: format!("CALL26/JUMP26 out of +-128 MiB or unaligned: {diff:#x}"),
                });
            }
            let imm26 = ((diff >> 2) as u32) & 0x03ff_ffff;
            let insn = read_u32_le(sec_buf, off)?;
            write_u32_le(sec_buf, off, (insn & !0x03ff_ffff) | imm26);
            Ok(())
        }
        R_AARCH64_CONDBR19 => {
            check_slice(sec_buf, off, 4, ctx)?;
            let diff = s + a - p;
            if diff < -(1_i128 << 20) || diff >= (1_i128 << 20) || (diff & 0x3) != 0 {
                return Err(LinkError::RelocOverflow {
                    object: ctx.obj_name.to_string(),
                    section: ctx.sec_name.to_string(),
                    offset: ctx.r_offset,
                    r_type: ctx.r_type,
                    detail: format!("CONDBR19 out of +-1 MiB range: {diff:#x}"),
                });
            }
            let imm19 = ((diff >> 2) as u32) & 0x7_ffff;
            let insn = read_u32_le(sec_buf, off)?;
            write_u32_le(sec_buf, off, (insn & !(0x7_ffff << 5)) | (imm19 << 5));
            Ok(())
        }
        R_AARCH64_ADR_PREL_LO21 => {
            check_slice(sec_buf, off, 4, ctx)?;
            let diff = s + a - p;
            if diff < -(1_i128 << 20) || diff >= (1_i128 << 20) {
                return Err(LinkError::RelocOverflow {
                    object: ctx.obj_name.to_string(),
                    section: ctx.sec_name.to_string(),
                    offset: ctx.r_offset,
                    r_type: ctx.r_type,
                    detail: format!("ADR_PREL_LO21 out of +-1 MiB range: {diff:#x}"),
                });
            }
            encode_adr_imm21(sec_buf, off, diff as i64)
        }
        R_AARCH64_ADR_PREL_PG_HI21 | R_AARCH64_ADR_PREL_PG_HI21_NC => {
            check_slice(sec_buf, off, 4, ctx)?;
            let target_page = (s + a) & !0xfff_i128;
            let pc_page = p & !0xfff_i128;
            let page_diff = target_page - pc_page;
            if ctx.r_type == R_AARCH64_ADR_PREL_PG_HI21
                && (page_diff < -(1_i128 << 32) || page_diff >= (1_i128 << 32))
            {
                return Err(LinkError::RelocOverflow {
                    object: ctx.obj_name.to_string(),
                    section: ctx.sec_name.to_string(),
                    offset: ctx.r_offset,
                    r_type: ctx.r_type,
                    detail: format!("ADRP page offset out of +-4 GiB range: {page_diff:#x}"),
                });
            }
            encode_adr_imm21(sec_buf, off, (page_diff >> 12) as i64)
        }
        R_AARCH64_ADR_GOT_PAGE
        | R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21
        | R_AARCH64_TLSDESC_ADR_PAGE21 => {
            check_slice(sec_buf, off, 4, ctx)?;
            let g = ctx.g.ok_or_else(|| LinkError::RelocOverflow {
                object: ctx.obj_name.to_string(),
                section: ctx.sec_name.to_string(),
                offset: ctx.r_offset,
                r_type: ctx.r_type,
                detail: "missing .got slot for ADR_GOT_PAGE / TLSIE_ADR_GOTTPREL_PAGE21 / \
                         TLSDESC_ADR_PAGE21"
                    .to_string(),
            })? as i128;
            // AAELF64: `Page(G(GDAT(S + A))) - Page(P)` — `A` is encoded into the GOT slot entry, NOT added to `G`!
            let page_diff = (g & !0xfff_i128) - (p & !0xfff_i128);
            if page_diff < -(1_i128 << 32) || page_diff >= (1_i128 << 32) {
                return Err(LinkError::RelocOverflow {
                    object: ctx.obj_name.to_string(),
                    section: ctx.sec_name.to_string(),
                    offset: ctx.r_offset,
                    r_type: ctx.r_type,
                    detail: format!("ADR_GOT_PAGE out of +-4 GiB range: {page_diff:#x}"),
                });
            }
            encode_adr_imm21(sec_buf, off, (page_diff >> 12) as i64)
        }
        R_AARCH64_LD64_GOT_LO12_NC
        | R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC
        | R_AARCH64_TLSDESC_LD64_LO12 => {
            check_slice(sec_buf, off, 4, ctx)?;
            let g = ctx.g.ok_or_else(|| LinkError::RelocOverflow {
                object: ctx.obj_name.to_string(),
                section: ctx.sec_name.to_string(),
                offset: ctx.r_offset,
                r_type: ctx.r_type,
                detail: "missing .got slot for LD64_GOT_LO12_NC / TLSIE_LD64_GOTTPREL_LO12_NC / \
                         TLSDESC_LD64_LO12"
                    .to_string(),
            })?;
            // AAELF64: `G(GDAT(S + A))` bits [11:3] — address the GOT slot `g` directly!
            encode_scaled_lo12(sec_buf, off, g, 3, ctx)
        }
        R_AARCH64_TLSDESC_ADD_LO12 => {
            // `add x0, x0, :tlsdesc_lo12:sym`: low 12 bits of the descriptor's `.got` address.
            check_slice(sec_buf, off, 4, ctx)?;
            let g = ctx.g.ok_or_else(|| LinkError::RelocOverflow {
                object: ctx.obj_name.to_string(),
                section: ctx.sec_name.to_string(),
                offset: ctx.r_offset,
                r_type: ctx.r_type,
                detail: "missing .got descriptor slot for TLSDESC_ADD_LO12".to_string(),
            })?;
            let imm12 = (g & 0xfff) as u32;
            let insn = read_u32_le(sec_buf, off)?;
            write_u32_le(sec_buf, off, (insn & !(0xfff << 10)) | (imm12 << 10));
            Ok(())
        }
        // `.tlsdesccall sym; blr xN`: a marker for linker relaxation; the call stays as is.
        R_AARCH64_TLSDESC_CALL => Ok(()),
        R_AARCH64_TLSLE_ADD_TPREL_HI12 => {
            check_slice(sec_buf, off, 4, ctx)?;
            let tprel = (ctx.s as i64 as i128) + a;
            if !(0..(1_i128 << 24)).contains(&tprel) {
                return Err(LinkError::RelocOverflow {
                    object: ctx.obj_name.to_string(),
                    section: ctx.sec_name.to_string(),
                    offset: ctx.r_offset,
                    r_type: ctx.r_type,
                    detail: format!("TLSLE_ADD_TPREL_HI12 overflow: {tprel:#x}"),
                });
            }
            let imm12 = ((tprel >> 12) & 0xfff) as u32;
            let insn = read_u32_le(sec_buf, off)?;
            // Set `sh` bit 22 = 1 (`lsl #12`) and `imm12` in bits [21:10].
            let patched = (insn & !((0x3 << 22) | (0xfff << 10))) | (0x1 << 22) | (imm12 << 10);
            write_u32_le(sec_buf, off, patched);
            Ok(())
        }
        R_AARCH64_TLSLE_ADD_TPREL_LO12 | R_AARCH64_TLSLE_ADD_TPREL_LO12_NC => {
            check_slice(sec_buf, off, 4, ctx)?;
            let tprel = (ctx.s as i64 as i128) + a;
            if ctx.r_type == R_AARCH64_TLSLE_ADD_TPREL_LO12 && !(0..(1_i128 << 12)).contains(&tprel)
            {
                return Err(LinkError::RelocOverflow {
                    object: ctx.obj_name.to_string(),
                    section: ctx.sec_name.to_string(),
                    offset: ctx.r_offset,
                    r_type: ctx.r_type,
                    detail: format!("TLSLE_ADD_TPREL_LO12 overflow: {tprel:#x}"),
                });
            }
            let imm12 = ((tprel as u64) & 0xfff) as u32;
            let insn = read_u32_le(sec_buf, off)?;
            let patched = (insn & !((0x3 << 22) | (0xfff << 10))) | (imm12 << 10);
            write_u32_le(sec_buf, off, patched);
            Ok(())
        }
        R_AARCH64_ADD_ABS_LO12_NC => {
            check_slice(sec_buf, off, 4, ctx)?;
            let imm12 = (((s + a) as u64) & 0xfff) as u32;
            let insn = read_u32_le(sec_buf, off)?;
            write_u32_le(sec_buf, off, (insn & !(0xfff << 10)) | (imm12 << 10));
            Ok(())
        }
        R_AARCH64_LDST8_ABS_LO12_NC => {
            check_slice(sec_buf, off, 4, ctx)?;
            encode_scaled_lo12(sec_buf, off, (s + a) as u64, 0, ctx)
        }
        R_AARCH64_LDST16_ABS_LO12_NC => {
            check_slice(sec_buf, off, 4, ctx)?;
            encode_scaled_lo12(sec_buf, off, (s + a) as u64, 1, ctx)
        }
        R_AARCH64_LDST32_ABS_LO12_NC => {
            check_slice(sec_buf, off, 4, ctx)?;
            encode_scaled_lo12(sec_buf, off, (s + a) as u64, 2, ctx)
        }
        R_AARCH64_LDST64_ABS_LO12_NC => {
            check_slice(sec_buf, off, 4, ctx)?;
            encode_scaled_lo12(sec_buf, off, (s + a) as u64, 3, ctx)
        }
        R_AARCH64_LDST128_ABS_LO12_NC => {
            check_slice(sec_buf, off, 4, ctx)?;
            encode_scaled_lo12(sec_buf, off, (s + a) as u64, 4, ctx)
        }
        other => Err(LinkError::UnsupportedReloc {
            arch: Arch::AArch64,
            object: ctx.obj_name.to_string(),
            section: ctx.sec_name.to_string(),
            r_type: other,
        }),
    }
}

/// Relax one relocation of the AArch64 TLS-descriptor sequence
///
/// ```text
/// adrp x0, :tlsdesc:sym            R_AARCH64_TLSDESC_ADR_PAGE21  ->  nop
/// ldr  xN, [x0, :tlsdesc_lo12:sym] R_AARCH64_TLSDESC_LD64_LO12   ->  nop
/// add  x0, x0, :tlsdesc_lo12:sym   R_AARCH64_TLSDESC_ADD_LO12    ->  movz x0, #(tprel & 0xffff)
/// blr  xN                          R_AARCH64_TLSDESC_CALL        ->  movk x0, #(tprel >> 16), lsl #16
/// ```
///
/// to Local-Exec, leaving the thread-pointer offset in `x0` exactly as the descriptor call
/// would. `ctx.s` is the symbol's TP-relative offset and `ctx.a` the addend. Valid only in an
/// executable, for a TLS symbol the executable itself defines.
pub fn relax_aarch64_tlsdesc_to_le(
    sec_buf: &mut [u8],
    ctx: &RelocContext<'_>,
) -> Result<(), LinkError> {
    const NOP: u32 = 0xd503_201f;
    const MOVZ_X0: u32 = 0xd280_0000;
    const MOVK_X0_LSL16: u32 = 0xf2a0_0000;
    let off = ctx.r_offset as usize;
    check_slice(sec_buf, off, 4, ctx)?;
    let tprel = (ctx.s as i64 as i128) + (ctx.a as i128);
    if !(0..(1_i128 << 32)).contains(&tprel) {
        return Err(LinkError::RelocOverflow {
            object: ctx.obj_name.to_string(),
            section: ctx.sec_name.to_string(),
            offset: ctx.r_offset,
            r_type: ctx.r_type,
            detail: format!("TLSDESC -> Local-Exec TP offset out of 32-bit range: {tprel:#x}"),
        });
    }
    let tprel = tprel as u32;
    let insn = match ctx.r_type {
        R_AARCH64_TLSDESC_ADR_PAGE21 | R_AARCH64_TLSDESC_LD64_LO12 => NOP,
        R_AARCH64_TLSDESC_ADD_LO12 => MOVZ_X0 | ((tprel & 0xffff) << 5),
        R_AARCH64_TLSDESC_CALL => MOVK_X0_LSL16 | ((tprel >> 16) << 5),
        other => {
            return Err(LinkError::UnsupportedReloc {
                arch: Arch::AArch64,
                object: ctx.obj_name.to_string(),
                section: ctx.sec_name.to_string(),
                r_type: other,
            });
        }
    };
    write_u32_le(sec_buf, off, insn);
    Ok(())
}

#[inline]
fn encode_adr_imm21(sec_buf: &mut [u8], off: usize, imm_signed: i64) -> Result<(), LinkError> {
    let imm21 = (imm_signed as u32) & 0x1f_ffff;
    let immlo = imm21 & 0x3;
    let immhi = (imm21 >> 2) & 0x7_ffff;
    let insn = read_u32_le(sec_buf, off)?;
    let mask: u32 = (0x3 << 29) | (0x7_ffff << 5);
    write_u32_le(sec_buf, off, (insn & !mask) | (immlo << 29) | (immhi << 5));
    Ok(())
}

#[inline]
fn encode_scaled_lo12(
    sec_buf: &mut [u8],
    off: usize,
    addr: u64,
    shift: u32,
    ctx: &RelocContext<'_>,
) -> Result<(), LinkError> {
    let align_mask = (1u64 << shift) - 1;
    if (addr & align_mask) != 0 {
        return Err(LinkError::RelocOverflow {
            object: ctx.obj_name.to_string(),
            section: ctx.sec_name.to_string(),
            offset: ctx.r_offset,
            r_type: ctx.r_type,
            detail: format!(
                "unaligned target {addr:#x} for LDST{}_ABS_LO12_NC",
                8u32 << shift
            ),
        });
    }
    let imm12 = (((addr & 0xfff) >> shift) as u32) & 0xfff;
    let insn = read_u32_le(sec_buf, off)?;
    write_u32_le(sec_buf, off, (insn & !(0xfff << 10)) | (imm12 << 10));
    Ok(())
}
