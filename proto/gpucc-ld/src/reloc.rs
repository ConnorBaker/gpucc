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
                | R_X86_64_GOT64
                | R_X86_64_GOTPCREL64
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
    /// TLS descriptor sequence (`R_AARCH64_TLSDESC_*`, or the x86-64 `gnu2` dialect's
    /// `R_X86_64_GOTPC32_TLSDESC` / `R_X86_64_TLSDESC_CALL`): a 2-qword `.got` descriptor.
    Desc,
    /// General-Dynamic (`R_X86_64_TLSGD`, `R_AARCH64_TLSGD_*`): a `(module, offset)` `.got`
    /// pair passed to `__tls_get_addr`.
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
            R_X86_64_GOTPC32_TLSDESC | R_X86_64_TLSDESC_CALL => Some(TlsDynKind::Desc),
            _ => None,
        },
        Arch::AArch64 => match r_type {
            R_AARCH64_TLSDESC_ADR_PAGE21
            | R_AARCH64_TLSDESC_LD64_LO12
            | R_AARCH64_TLSDESC_ADD_LO12
            | R_AARCH64_TLSDESC_CALL => Some(TlsDynKind::Desc),
            R_AARCH64_TLSGD_ADR_PAGE21 | R_AARCH64_TLSGD_ADD_LO12_NC => Some(TlsDynKind::Gd),
            _ => None,
        },
    }
}

/// A TLS relocation the linker rewrites to a cheaper access model in an executable instead of
/// applying it as written (GNU `ld`'s "TLS transitions").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TlsRelax {
    /// General-Dynamic -> Local-Exec: the `__tls_get_addr` call sequence becomes a
    /// thread-pointer-relative address computation.
    GdToLe,
    /// x86-64 General-Dynamic -> Initial-Exec: `movq %fs:0, %rax; addq x@gottpoff(%rip), %rax`.
    GdToIe,
    /// x86-64 Local-Dynamic -> Local-Exec: the `__tls_get_addr` call becomes `movq %fs:0, %rax`.
    LdToLe,
    /// x86-64 TLS descriptor -> Local-Exec: `movq $x@tpoff, %rax` + `xchg %ax, %ax`.
    DescToLe,
    /// x86-64 TLS descriptor -> Initial-Exec: `movq x@gottpoff(%rip), %rax` + `xchg %ax, %ax`.
    DescToIe,
    /// The `__tls_get_addr` call relocation consumed by a relaxed General-Dynamic /
    /// Local-Dynamic sequence: its instruction bytes are already rewritten.
    SkipCall,
}

/// How a canonical x86-64 General-Dynamic / Local-Dynamic sequence calls `__tls_get_addr`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum X86TlsCallForm {
    /// `call __tls_get_addr@PLT` (`e8 rel32`; `R_X86_64_PLT32` / `R_X86_64_PC32`).
    Direct,
    /// `call *__tls_get_addr@GOTPCREL(%rip)` (`ff 15 rel32`; `R_X86_64_GOTPCREL[X]`, `-fno-plt`).
    IndirectGot,
}

impl X86TlsCallForm {
    /// Whether `r_type` is the relocation this call form carries.
    #[inline]
    pub fn accepts_reloc(self, r_type: u32) -> bool {
        match self {
            X86TlsCallForm::Direct => matches!(r_type, R_X86_64_PLT32 | R_X86_64_PC32),
            X86TlsCallForm::IndirectGot => matches!(
                r_type,
                R_X86_64_GOTPCREL | R_X86_64_GOTPCRELX | R_X86_64_REX_GOTPCRELX
            ),
        }
    }
}

const X86_GD_LEA: [u8; 4] = [0x66, 0x48, 0x8d, 0x3d];
const X86_LD_LEA: [u8; 3] = [0x48, 0x8d, 0x3d];

/// Recognize the canonical x86-64 General-Dynamic sequence around the `R_X86_64_TLSGD`
/// relocation at `off`:
///
/// ```text
/// .byte 0x66; leaq x@tlsgd(%rip), %rdi; .word 0x6666; rex64; call __tls_get_addr@PLT
/// .byte 0x66; leaq x@tlsgd(%rip), %rdi; .byte 0x66; rex64; call *__tls_get_addr@GOTPCREL(%rip)
/// ```
///
/// Returns the call form and the offset of the call's own relocation (`off + 8`).
pub fn x86_64_tlsgd_sequence(data: &[u8], off: u64) -> Option<(X86TlsCallForm, u64)> {
    let o = usize::try_from(off).ok()?;
    let end12 = o.checked_add(12)?;
    if o < 4 || end12 > data.len() || data.get(o - 4..o)? != X86_GD_LEA {
        return None;
    }
    let form = match data.get(o + 4..o + 8)? {
        [0x66, 0x66, 0x48, 0xe8] => X86TlsCallForm::Direct,
        [0x66, 0x48, 0xff, 0x15] => X86TlsCallForm::IndirectGot,
        _ => return None,
    };
    Some((form, off.checked_add(8)?))
}

/// Recognize the canonical x86-64 Local-Dynamic sequence around the `R_X86_64_TLSLD`
/// relocation at `off`:
///
/// ```text
/// leaq x@tlsld(%rip), %rdi; call __tls_get_addr@PLT
/// leaq x@tlsld(%rip), %rdi; call *__tls_get_addr@GOTPCREL(%rip)
/// ```
///
/// Returns the call form and the offset of the call's own relocation.
pub fn x86_64_tlsld_sequence(data: &[u8], off: u64) -> Option<(X86TlsCallForm, u64)> {
    let o = usize::try_from(off).ok()?;
    let o4 = o.checked_add(4)?;
    if o < 3 || data.get(o - 3..o)? != X86_LD_LEA {
        return None;
    }
    if *data.get(o4)? == 0xe8 {
        data.get(o.checked_add(5)?..o.checked_add(9)?)?;
        Some((X86TlsCallForm::Direct, off.checked_add(5)?))
    } else if data.get(o4..o.checked_add(6)?)? == [0xff, 0x15] {
        data.get(o.checked_add(6)?..o.checked_add(10)?)?;
        Some((X86TlsCallForm::IndirectGot, off.checked_add(6)?))
    } else {
        None
    }
}

const A64_NOP: u32 = 0xd503_201f;

/// Recognize GCC's AArch64 traditional General-Dynamic sequence starting at `off`:
///
/// ```text
/// adrp x0, :tlsgd:x; add x0, x0, :tlsgd_lo12:x; bl __tls_get_addr; nop
/// ```
pub fn aarch64_tlsgd_sequence(data: &[u8], off: u64) -> bool {
    let Ok(o) = usize::try_from(off) else {
        return false;
    };
    let insn = |i: usize| o.checked_add(i * 4).and_then(|p| read_u32_le(data, p).ok());
    insn(0).is_some_and(|w| (w & 0x9f00_001f) == 0x9000_0000)
        && insn(1).is_some_and(|w| (w & 0xffc0_03ff) == 0x9100_0000)
        && insn(2).is_some_and(|w| (w & 0xfc00_0000) == 0x9400_0000)
        && insn(3) == Some(A64_NOP)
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

/// Returns `true` if `r_type` is a direct call/jump (or PLTOFF64) relocation eligible for PLT redirection.
#[inline]
pub fn reloc_is_plt_branch(arch: Arch, r_type: u32, caller_is_exec: bool) -> bool {
    match arch {
        Arch::X86_64 => {
            matches!(r_type, R_X86_64_PLT32 | R_X86_64_PLTOFF64)
                || (caller_is_exec && r_type == R_X86_64_PC32)
        }
        Arch::AArch64 => matches!(r_type, R_AARCH64_CALL26 | R_AARCH64_JUMP26),
    }
}

/// Returns `true` if `r_type` can only be a call/jump/PLT reference (`PLT32` / `PLTOFF64` /
/// `CALL26` / `JUMP26`), unlike the ambiguous x86-64 `PC32`, which is also what `lea sym(%rip)` /
/// `mov sym(%rip)` produce.
#[inline]
pub fn reloc_is_explicit_branch(arch: Arch, r_type: u32) -> bool {
    match arch {
        Arch::X86_64 => matches!(r_type, R_X86_64_PLT32 | R_X86_64_PLTOFF64),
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

impl RelocContext<'_> {
    /// PC-relative differences wrap at the ELF64 address width before
    /// range checking, just as in the wave. Keep the linker's wider i128
    /// checks for absolute values and unaligned instruction-site policy.
    pub(crate) fn wave_supported(&self) -> bool {
        let s = self.s as i128 + self.a as i128;
        let p = self.p as i128;
        let signed = |v| i64::try_from(v).is_ok();
        match (self.arch, self.r_type) {
            (Arch::X86_64, R_X86_64_64 | R_X86_64_PC64 | R_X86_64_PC32 | R_X86_64_PLT32)
            | (Arch::AArch64, R_AARCH64_ABS64 | R_AARCH64_PREL64 | R_AARCH64_PREL32) => true,
            (Arch::X86_64, R_X86_64_32 | R_X86_64_32S) | (Arch::AArch64, R_AARCH64_ABS32) => {
                signed(s)
            }
            (Arch::X86_64, R_X86_64_GOTPCREL | R_X86_64_GOTPCRELX | R_X86_64_REX_GOTPCRELX) => self
                .g
                .is_some_and(|g| signed(g as i128 + self.a as i128 - p)),
            (Arch::AArch64, _) if self.p & 3 != 0 => false,
            (Arch::AArch64, R_AARCH64_CALL26 | R_AARCH64_JUMP26 | R_AARCH64_ADR_PREL_PG_HI21) => true,
            (Arch::AArch64, R_AARCH64_ADR_GOT_PAGE | R_AARCH64_LD64_GOT_LO12_NC) => self
                .g
                .is_some_and(|g| signed((g as i128 & !4095) - (p & !4095))),
            (
                Arch::AArch64,
                R_AARCH64_ADD_ABS_LO12_NC
                | R_AARCH64_LDST8_ABS_LO12_NC
                | R_AARCH64_LDST16_ABS_LO12_NC
                | R_AARCH64_LDST32_ABS_LO12_NC
                | R_AARCH64_LDST64_ABS_LO12_NC
                | R_AARCH64_LDST128_ABS_LO12_NC,
            ) => true,
            _ => false,
        }
    }

    pub(crate) fn width(&self) -> u64 {
        match (self.arch, self.r_type) {
            (
                Arch::X86_64,
                R_X86_64_64 | R_X86_64_PC64 | R_X86_64_GOTOFF64 | R_X86_64_PLTOFF64
                | R_X86_64_GOTPC64 | R_X86_64_GOT64 | R_X86_64_GOTPCREL64,
            )
            | (Arch::AArch64, R_AARCH64_ABS64 | R_AARCH64_PREL64) => 8,
            _ => 4,
        }
    }
}

/// Ordered fixups and reconstruction of a rejected wave site must obey
/// the same weak rules, without changing the public RelocContext API.
pub(crate) fn apply_image_relocation(
    sec_buf: &mut [u8],
    mut ctx: RelocContext<'_>,
    weak: bool,
) -> Result<(), LinkError> {
    if weak {
        debug_assert_eq!(ctx.arch, Arch::AArch64);
        ctx.s = match ctx.r_type {
            R_AARCH64_CALL26 | R_AARCH64_JUMP26 => {
                let off = ctx.r_offset as usize;
                check_slice(sec_buf, off, 4, &ctx)?;
                write_u32_le(sec_buf, off, A64_NOP);
                return Ok(());
            }
            R_AARCH64_ADR_PREL_PG_HI21 | R_AARCH64_ADR_PREL_PG_HI21_NC => ctx.p & !4095,
            _ => ctx.p,
        };
    }
    apply_relocation(sec_buf, &ctx)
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
        // `call *x@tlscall(%rax)`: a marker for linker relaxation; the call stays as is.
        R_X86_64_NONE | R_X86_64_TLSDESC_CALL => Ok(()),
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
        R_X86_64_GOTOFF64 | R_X86_64_PLTOFF64 => {
            check_slice(sec_buf, off, 8, ctx)?;
            let val = (s + a - (ctx.got_base as i128)) as u64;
            write_u64_le(sec_buf, off, val);
            Ok(())
        }
        R_X86_64_GOTPC32 => {
            check_slice(sec_buf, off, 4, ctx)?;
            let disp = check_i32_range((ctx.got_base as i128) + a - p, ctx)?;
            write_u32_le(sec_buf, off, disp as u32);
            Ok(())
        }
        R_X86_64_GOTPC64 => {
            check_slice(sec_buf, off, 8, ctx)?;
            let val = ((ctx.got_base as i128) + a - p) as u64;
            write_u64_le(sec_buf, off, val);
            Ok(())
        }
        R_X86_64_GOT64 => {
            check_slice(sec_buf, off, 8, ctx)?;
            let g = ctx.g.ok_or_else(|| LinkError::RelocOverflow {
                object: ctx.obj_name.to_string(),
                section: ctx.sec_name.to_string(),
                offset: ctx.r_offset,
                r_type: ctx.r_type,
                detail: "missing .got slot allocation for R_X86_64_GOT64".to_string(),
            })? as i128;
            let val = (g + a - (ctx.got_base as i128)) as u64;
            write_u64_le(sec_buf, off, val);
            Ok(())
        }
        R_X86_64_GOTPCREL64 => {
            check_slice(sec_buf, off, 8, ctx)?;
            let g = ctx.g.ok_or_else(|| LinkError::RelocOverflow {
                object: ctx.obj_name.to_string(),
                section: ctx.sec_name.to_string(),
                offset: ctx.r_offset,
                r_type: ctx.r_type,
                detail: "missing .got slot allocation for R_X86_64_GOTPCREL64".to_string(),
            })? as i128;
            let val = (g + a - p) as u64;
            write_u64_le(sec_buf, off, val);
            Ok(())
        }
        R_X86_64_PC32 | R_X86_64_PLT32 => {
            check_slice(sec_buf, off, 4, ctx)?;
            let disp = check_i32_range((s + a - p) as i64 as i128, ctx)?;
            write_u32_le(sec_buf, off, disp as u32);
            Ok(())
        }
        R_X86_64_GOTPCREL
        | R_X86_64_GOTPCRELX
        | R_X86_64_REX_GOTPCRELX
        | R_X86_64_GOTTPOFF
        | R_X86_64_TLSGD
        | R_X86_64_TLSLD
        | R_X86_64_GOTPC32_TLSDESC => {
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
            let val = (s + a - p) as i64;
            if i32::try_from(val).is_err() {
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
            let diff = (s + a - p) as i64;
            if !(-(1_i64 << 27)..1_i64 << 27).contains(&diff) || (diff & 0x3) != 0 {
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
            let page_diff = (target_page - pc_page) as i64;
            if ctx.r_type == R_AARCH64_ADR_PREL_PG_HI21
                && !(-(1_i64 << 32)..1_i64 << 32).contains(&page_diff)
            {
                return Err(LinkError::RelocOverflow {
                    object: ctx.obj_name.to_string(),
                    section: ctx.sec_name.to_string(),
                    offset: ctx.r_offset,
                    r_type: ctx.r_type,
                    detail: format!("ADRP page offset out of +-4 GiB range: {page_diff:#x}"),
                });
            }
            encode_adr_imm21(sec_buf, off, page_diff >> 12)
        }
        R_AARCH64_ADR_GOT_PAGE
        | R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21
        | R_AARCH64_TLSDESC_ADR_PAGE21
        | R_AARCH64_TLSGD_ADR_PAGE21 => {
            check_slice(sec_buf, off, 4, ctx)?;
            let g = ctx.g.ok_or_else(|| LinkError::RelocOverflow {
                object: ctx.obj_name.to_string(),
                section: ctx.sec_name.to_string(),
                offset: ctx.r_offset,
                r_type: ctx.r_type,
                detail: "missing .got slot for ADR_GOT_PAGE / TLSIE_ADR_GOTTPREL_PAGE21 / \
                         TLSDESC_ADR_PAGE21 / TLSGD_ADR_PAGE21"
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
        R_AARCH64_TLSDESC_ADD_LO12 | R_AARCH64_TLSGD_ADD_LO12_NC => {
            // `add x0, x0, :tlsdesc_lo12:sym` / `add x0, x0, :tlsgd_lo12:sym`: low 12 bits of
            // the `.got` address of the descriptor / `tls_index` pair.
            check_slice(sec_buf, off, 4, ctx)?;
            let g = ctx.g.ok_or_else(|| LinkError::RelocOverflow {
                object: ctx.obj_name.to_string(),
                section: ctx.sec_name.to_string(),
                offset: ctx.r_offset,
                r_type: ctx.r_type,
                detail: "missing .got pair for TLSDESC_ADD_LO12 / TLSGD_ADD_LO12_NC".to_string(),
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
    const NOP: u32 = A64_NOP;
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

/// Relax one relocation of GCC's AArch64 traditional General-Dynamic sequence (the same
/// instructions GNU `ld` writes), leaving the variable's address in `x0` exactly as
/// `__tls_get_addr` would:
///
/// ```text
///                                 GdToLe                               GdToIe
/// adrp x0, :tlsgd:sym          -> movz x0, #(tprel >> 16), lsl #16     adrp x0, :gottprel:sym
/// add  x0, x0, :tlsgd_lo12:sym -> movk x0, #(tprel & 0xffff)           ldr  x0, [x0, :gottprel_lo12:sym]
/// bl   __tls_get_addr          -> mrs  x1, tpidr_el0                   mrs  x1, tpidr_el0
/// nop                          -> add  x0, x1, x0                      add  x0, x1, x0
/// ```
///
/// `ctx.s` is the symbol's TP-relative offset (`GdToLe`), `ctx.g` the address of its
/// Initial-Exec `.got` slot (`GdToIe`). The caller has verified the sequence with
/// [`aarch64_tlsgd_sequence`].
pub fn relax_aarch64_tlsgd(
    sec_buf: &mut [u8],
    relax: TlsRelax,
    ctx: &RelocContext<'_>,
) -> Result<(), LinkError> {
    const MOVZ_X0_LSL16: u32 = 0xd2a0_0000;
    const MOVK_X0: u32 = 0xf280_0000;
    const ADRP_X0: u32 = 0x9000_0000;
    const LDR_X0_X0: u32 = 0xf940_0000;
    const MRS_X1_TPIDR_EL0: u32 = 0xd53b_d041;
    const ADD_X0_X1_X0: u32 = 0x8b00_0020;
    let off = ctx.r_offset as usize;
    let unsupported = || LinkError::UnsupportedReloc {
        arch: Arch::AArch64,
        object: ctx.obj_name.to_string(),
        section: ctx.sec_name.to_string(),
        r_type: ctx.r_type,
    };
    let is_page = match ctx.r_type {
        R_AARCH64_TLSGD_ADR_PAGE21 => true,
        R_AARCH64_TLSGD_ADD_LO12_NC => false,
        _ => return Err(unsupported()),
    };
    check_slice(sec_buf, off, if is_page { 4 } else { 12 }, ctx)?;
    if !is_page {
        write_u32_le(sec_buf, off + 4, MRS_X1_TPIDR_EL0);
        write_u32_le(sec_buf, off + 8, ADD_X0_X1_X0);
    }
    match relax {
        TlsRelax::GdToLe => {
            let tprel = (ctx.s as i64 as i128) + (ctx.a as i128);
            if !(0..(1_i128 << 32)).contains(&tprel) {
                return Err(LinkError::RelocOverflow {
                    object: ctx.obj_name.to_string(),
                    section: ctx.sec_name.to_string(),
                    offset: ctx.r_offset,
                    r_type: ctx.r_type,
                    detail: format!("TLSGD -> Local-Exec TP offset out of 32-bit range: {tprel:#x}"),
                });
            }
            let tprel = tprel as u32;
            let insn = if is_page {
                MOVZ_X0_LSL16 | ((tprel >> 16) << 5)
            } else {
                MOVK_X0 | ((tprel & 0xffff) << 5)
            };
            write_u32_le(sec_buf, off, insn);
            Ok(())
        }
        TlsRelax::GdToIe => {
            // Plant the Initial-Exec instruction, then relocate it like the compiler's own
            // `:gottprel:` reference to the same `.got` slot.
            let (insn, ie_type) = if is_page {
                (ADRP_X0, R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21)
            } else {
                (LDR_X0_X0, R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC)
            };
            write_u32_le(sec_buf, off, insn);
            apply_relocation(
                sec_buf,
                &RelocContext {
                    arch: ctx.arch,
                    obj_name: ctx.obj_name,
                    sec_name: ctx.sec_name,
                    r_offset: ctx.r_offset,
                    r_type: ie_type,
                    s: ctx.s,
                    a: 0,
                    p: ctx.p,
                    g: ctx.g,
                    got_base: ctx.got_base,
                },
            )
        }
        _ => Err(unsupported()),
    }
}

/// Rewrite one x86-64 TLS relocation's instruction(s) for the transition `relax` (the same
/// bytes GNU `ld` writes):
///
/// ```text
/// GdToLe    .byte 0x66; leaq x@tlsgd(%rip), %rdi; .word 0x6666; rex64; call __tls_get_addr@PLT
///        -> movq %fs:0, %rax; leaq x@tpoff(%rax), %rax
/// GdToIe -> movq %fs:0, %rax; addq x@gottpoff(%rip), %rax
/// LdToLe    leaq x@tlsld(%rip), %rdi; call __tls_get_addr@PLT
///        -> .word 0x6666; .byte 0x66; movq %fs:0, %rax
/// DescToLe  leaq x@tlsdesc(%rip), %rax  ->  movq $x@tpoff, %rax
///           call *x@tlscall(%rax)       ->  xchg %ax, %ax
/// DescToIe  leaq x@tlsdesc(%rip), %rax  ->  movq x@gottpoff(%rip), %rax
///           call *x@tlscall(%rax)       ->  xchg %ax, %ax
/// ```
///
/// `ctx.s` is the symbol's TP-relative offset (Local-Exec), `ctx.g` the VMA of its
/// Initial-Exec `.got` slot, and `ctx.p` the VMA of the relocated field.
pub fn relax_x86_64_tls(
    sec_buf: &mut [u8],
    relax: TlsRelax,
    ctx: &RelocContext<'_>,
) -> Result<(), LinkError> {
    let off = ctx.r_offset as usize;
    let fail = |detail: String| LinkError::RelocOverflow {
        object: ctx.obj_name.to_string(),
        section: ctx.sec_name.to_string(),
        offset: ctx.r_offset,
        r_type: ctx.r_type,
        detail,
    };
    let bad_insn = || {
        fail(format!(
            "TLS transition {relax:?} failed: the instruction is not the canonical sequence \
             for this relocation"
        ))
    };
    let tpoff = || -> Result<u32, LinkError> {
        let v = ctx.s as i64;
        i32::try_from(v)
            .map(|v| v as u32)
            .map_err(|_| fail(format!("TP offset out of signed 32-bit range: {v:#x}")))
    };
    // `x@gottpoff(%rip)` displacement stored in the 4-byte field at `field_vma`, which ends
    // the instruction.
    let got_disp = |field_vma: u64| -> Result<u32, LinkError> {
        let g = ctx
            .g
            .ok_or_else(|| fail("missing Initial-Exec .got slot".to_string()))?;
        let disp = (g as i128) - (field_vma as i128) - 4;
        check_i32_range(disp, ctx).map(|d| d as u32)
    };

    match (relax, ctx.r_type) {
        (TlsRelax::GdToLe | TlsRelax::GdToIe, R_X86_64_TLSGD) => {
            if x86_64_tlsgd_sequence(sec_buf, ctx.r_offset).is_none() {
                return Err(bad_insn());
            }
            let (opcode, field): ([u8; 3], u32) = if relax == TlsRelax::GdToLe {
                ([0x48, 0x8d, 0x80], tpoff()?)
            } else {
                ([0x48, 0x03, 0x05], got_disp(ctx.p + 8)?)
            };
            sec_buf[off - 4..off + 5]
                .copy_from_slice(&[0x64, 0x48, 0x8b, 0x04, 0x25, 0, 0, 0, 0]);
            sec_buf[off + 5..off + 8].copy_from_slice(&opcode);
            write_u32_le(sec_buf, off + 8, field);
            Ok(())
        }
        (TlsRelax::LdToLe, R_X86_64_TLSLD) => {
            const MOV_FS0_RAX: [u8; 9] = [0x64, 0x48, 0x8b, 0x04, 0x25, 0, 0, 0, 0];
            let Some((form, _)) = x86_64_tlsld_sequence(sec_buf, ctx.r_offset) else {
                return Err(bad_insn());
            };
            let pad = match form {
                X86TlsCallForm::Direct => 3,
                X86TlsCallForm::IndirectGot => 4,
            };
            let start = off - 3;
            sec_buf[start..start + pad].fill(0x66);
            sec_buf[start + pad..start + pad + 9].copy_from_slice(&MOV_FS0_RAX);
            Ok(())
        }
        (TlsRelax::DescToLe | TlsRelax::DescToIe, R_X86_64_GOTPC32_TLSDESC) => {
            check_slice(sec_buf, off, 4, ctx)?;
            if off < 3 {
                return Err(bad_insn());
            }
            let (rex, opcode, modrm) = (sec_buf[off - 3], sec_buf[off - 2], sec_buf[off - 1]);
            // `REX.W [REX.R] 8d /r` with a RIP-relative operand: `leaq x@tlsdesc(%rip), %reg`.
            if (rex & 0xfb) != 0x48 || opcode != 0x8d || (modrm & 0xc7) != 0x05 {
                return Err(bad_insn());
            }
            if relax == TlsRelax::DescToLe {
                // `REX.W [REX.B] c7 /0 imm32`: `movq $x@tpoff, %reg`.
                let field = tpoff()?;
                sec_buf[off - 3] = 0x48 | ((rex >> 2) & 1);
                sec_buf[off - 2] = 0xc7;
                sec_buf[off - 1] = 0xc0 | ((modrm >> 3) & 7);
                write_u32_le(sec_buf, off, field);
            } else {
                let field = got_disp(ctx.p)?;
                sec_buf[off - 2] = 0x8b;
                write_u32_le(sec_buf, off, field);
            }
            Ok(())
        }
        (TlsRelax::DescToLe | TlsRelax::DescToIe, R_X86_64_TLSDESC_CALL) => {
            check_slice(sec_buf, off, 2, ctx)?;
            if sec_buf[off..off + 2] != [0xff, 0x10] {
                return Err(bad_insn());
            }
            sec_buf[off..off + 2].copy_from_slice(&[0x66, 0x90]);
            Ok(())
        }
        _ => Err(LinkError::UnsupportedReloc {
            arch: Arch::X86_64,
            object: ctx.obj_name.to_string(),
            section: ctx.sec_name.to_string(),
            r_type: ctx.r_type,
        }),
    }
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
