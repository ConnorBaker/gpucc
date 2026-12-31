//! AArch64 (A64) instruction encoder: integer, load/store, exclusive and LSE atomics,
//! system, and scalar floating-point subset, in GNU as syntax.

use crate::asm::{A64Field, FixKind};
use crate::expr::{Ctx, Expr, P, R};
use crate::lex::Tok;

/// One encoded instruction word, optionally with a symbolic operand to resolve.
pub(crate) struct Insn {
    pub word: u32,
    pub fix: Option<(FixKind, Expr)>,
}

fn w(word: u32) -> R<Insn> {
    Ok(Insn { word, fix: None })
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum RC {
    X,
    W,
    Sp,
    Wsp,
    Xzr,
    Wzr,
    /// Scalar FP/SIMD register; payload is log2 of its size in bytes (b=0 .. q=4).
    V(u32),
}

#[derive(Clone, Copy, Debug)]
struct Reg {
    c: RC,
    n: u32,
}

impl Reg {
    fn is64(self) -> bool {
        matches!(self.c, RC::X | RC::Sp | RC::Xzr)
    }
    fn is_gp(self) -> bool {
        !matches!(self.c, RC::V(_))
    }
    fn is_sp(self) -> bool {
        matches!(self.c, RC::Sp | RC::Wsp)
    }
    fn sf(self) -> u32 {
        self.is64() as u32
    }
    /// Register number where 31 means the zero register.
    fn zr(self) -> R<u32> {
        match self.c {
            RC::X | RC::W | RC::Xzr | RC::Wzr => Ok(self.n),
            RC::Sp | RC::Wsp => Err("stack pointer is not allowed for this operand".to_string()),
            RC::V(_) => Err("general-purpose register expected".to_string()),
        }
    }
    /// Register number where 31 means the stack pointer.
    fn sp(self) -> R<u32> {
        match self.c {
            RC::X | RC::W | RC::Sp | RC::Wsp => Ok(self.n),
            RC::Xzr | RC::Wzr => Err("zero register is not allowed for this operand".to_string()),
            RC::V(_) => Err("general-purpose register expected".to_string()),
        }
    }
    /// 64-bit base register (Xn or SP).
    fn base(self) -> R<u32> {
        match self.c {
            RC::X | RC::Sp => Ok(self.n),
            _ => Err("64-bit base register (Xn or SP) expected".to_string()),
        }
    }
    fn fp(self) -> R<(u32, u32)> {
        match self.c {
            RC::V(sz) => Ok((sz, self.n)),
            _ => Err("floating-point register expected".to_string()),
        }
    }
}

fn parse_reg(s: &str) -> Option<Reg> {
    let l = s.to_ascii_lowercase();
    let r = |c, n| Some(Reg { c, n });
    match l.as_str() {
        "sp" => return r(RC::Sp, 31),
        "wsp" => return r(RC::Wsp, 31),
        "xzr" => return r(RC::Xzr, 31),
        "wzr" => return r(RC::Wzr, 31),
        "lr" => return r(RC::X, 30),
        "fp" => return r(RC::X, 29),
        "ip0" => return r(RC::X, 16),
        "ip1" => return r(RC::X, 17),
        _ => {}
    }
    if l.len() < 2 || l.len() > 3 || !l.is_char_boundary(1) {
        return None;
    }
    let (c, rest) = l.split_at(1);
    if rest.len() > 1 && rest.starts_with('0') || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n: u32 = rest.parse().ok()?;
    match c {
        "x" if n <= 30 => r(RC::X, n),
        "w" if n <= 30 => r(RC::W, n),
        "b" if n <= 31 => r(RC::V(0), n),
        "h" if n <= 31 => r(RC::V(1), n),
        "s" if n <= 31 => r(RC::V(2), n),
        "d" if n <= 31 => r(RC::V(3), n),
        "q" if n <= 31 => r(RC::V(4), n),
        _ => None,
    }
}

const CONDS: &[(&str, u32)] = &[
    ("eq", 0),
    ("ne", 1),
    ("cs", 2),
    ("hs", 2),
    ("cc", 3),
    ("lo", 3),
    ("mi", 4),
    ("pl", 5),
    ("vs", 6),
    ("vc", 7),
    ("hi", 8),
    ("ls", 9),
    ("ge", 10),
    ("lt", 11),
    ("gt", 12),
    ("le", 13),
    ("al", 14),
    ("nv", 15),
];

fn cond_code(s: &str) -> Option<u32> {
    let l = s.to_ascii_lowercase();
    CONDS.iter().find(|c| c.0 == l).map(|c| c.1)
}

/// Instructions without operands.
const SIMPLE: &[(&str, u32)] = &[
    ("nop", 0xd503201f),
    ("yield", 0xd503203f),
    ("wfe", 0xd503205f),
    ("wfi", 0xd503207f),
    ("sev", 0xd503209f),
    ("sevl", 0xd50320bf),
    ("xpaclri", 0xd50320ff),
    ("paciaz", 0xd503231f),
    ("paciasp", 0xd503233f),
    ("pacibz", 0xd503235f),
    ("pacibsp", 0xd503237f),
    ("autiaz", 0xd503239f),
    ("autiasp", 0xd50323bf),
    ("autibz", 0xd50323df),
    ("autibsp", 0xd50323ff),
    ("csdb", 0xd503229f),
    ("eret", 0xd69f03e0),
    ("drps", 0xd6bf03e0),
    ("retaa", 0xd65f0bff),
    ("retab", 0xd65f0fff),
];

/// `(mnemonic, op, set-flags)` for ADD/SUB.
const ARITH: &[(&str, u32, u32)] = &[("add", 0, 0), ("adds", 0, 1), ("sub", 1, 0), ("subs", 1, 1)];

/// `(mnemonic, opc, invert)` for the logical group.
const LOGIC: &[(&str, u32, u32)] = &[
    ("and", 0, 0),
    ("bic", 0, 1),
    ("orr", 1, 0),
    ("orn", 1, 1),
    ("eor", 2, 0),
    ("eon", 2, 1),
    ("ands", 3, 0),
    ("bics", 3, 1),
];

/// `(mnemonic, base)` for three-register data processing `rd, rn, rm`.
const DP3: &[(&str, u32)] = &[
    ("udiv", 0x1ac00800),
    ("sdiv", 0x1ac00c00),
    ("lslv", 0x1ac02000),
    ("lsrv", 0x1ac02400),
    ("asrv", 0x1ac02800),
    ("rorv", 0x1ac02c00),
    ("adc", 0x1a000000),
    ("adcs", 0x3a000000),
    ("sbc", 0x5a000000),
    ("sbcs", 0x7a000000),
];

/// `(mnemonic, base)` for two-register data processing `rd, rn`.
const DP2: &[(&str, u32)] = &[
    ("rbit", 0x5ac00000),
    ("rev16", 0x5ac00400),
    ("clz", 0x5ac01000),
    ("cls", 0x5ac01400),
];

/// `(mnemonic, base, invert-condition-alias)` for conditional select.
const CSEL: &[(&str, u32)] =
    &[("csel", 0x1a800000), ("csinc", 0x1a800400), ("csinv", 0x5a800000), ("csneg", 0x5a800400)];

/// `(mnemonic, opcode)` for scalar FP `rd, rn, rm`.
const FP3: &[(&str, u32)] = &[
    ("fmul", 0),
    ("fdiv", 1),
    ("fadd", 2),
    ("fsub", 3),
    ("fmax", 4),
    ("fmin", 5),
    ("fmaxnm", 6),
    ("fminnm", 7),
    ("fnmul", 8),
];

/// `(mnemonic, base)` for scalar FP `rd, rn` of the same precision.
const FP2: &[(&str, u32)] = &[
    ("fabs", 0x1e20c000),
    ("fneg", 0x1e214000),
    ("fsqrt", 0x1e21c000),
    ("frintn", 0x1e244000),
    ("frintp", 0x1e24c000),
    ("frintm", 0x1e254000),
    ("frintz", 0x1e25c000),
    ("frinta", 0x1e264000),
    ("frintx", 0x1e274000),
    ("frinti", 0x1e27c000),
];

/// `(mnemonic, base, o1o0)` for FMADD family.
const FP4: &[(&str, u32)] =
    &[("fmadd", 0x1f000000), ("fmsub", 0x1f008000), ("fnmadd", 0x1f200000), ("fnmsub", 0x1f208000)];

/// `(mnemonic, base)` for FP <-> integer conversions.
const FCVT_TO_INT: &[(&str, u32)] = &[
    ("fcvtns", 0x1e200000),
    ("fcvtnu", 0x1e210000),
    ("fcvtas", 0x1e240000),
    ("fcvtau", 0x1e250000),
    ("fcvtps", 0x1e280000),
    ("fcvtpu", 0x1e290000),
    ("fcvtms", 0x1e300000),
    ("fcvtmu", 0x1e310000),
    ("fcvtzs", 0x1e380000),
    ("fcvtzu", 0x1e390000),
];

/// `(mnemonic, base, shape)` for exclusive / ordered load-store. Shapes:
/// 0 `rt, [xn]`; 1 `ws, rt, [xn]`; 2 `rt, rt2, [xn]`; 3 `ws, rt, rt2, [xn]`.
const EXCL: &[(&str, u32, u8)] = &[
    ("ldxr", 0x085f7c00, 0),
    ("ldaxr", 0x085ffc00, 0),
    ("ldar", 0x08dffc00, 0),
    ("ldlar", 0x08df7c00, 0),
    ("stlr", 0x089ffc00, 0),
    ("stllr", 0x089f7c00, 0),
    ("stxr", 0x08007c00, 1),
    ("stlxr", 0x0800fc00, 1),
    ("ldxp", 0x887f0000, 2),
    ("ldaxp", 0x887f8000, 2),
    ("stxp", 0x88200000, 3),
    ("stlxp", 0x88208000, 3),
];

/// `(mnemonic stem, o3, opc)` for LSE atomic memory operations.
const LSE: &[(&str, u32, u32)] = &[
    ("ldadd", 0, 0),
    ("ldclr", 0, 1),
    ("ldeor", 0, 2),
    ("ldset", 0, 3),
    ("ldsmax", 0, 4),
    ("ldsmin", 0, 5),
    ("ldumax", 0, 6),
    ("ldumin", 0, 7),
    ("swp", 1, 0),
];

/// `st<op>` aliases of the LSE operations (`rt` = zero register).
const LSE_ST: &[(&str, u32)] = &[
    ("stadd", 0),
    ("stclr", 1),
    ("steor", 2),
    ("stset", 3),
    ("stsmax", 4),
    ("stsmin", 5),
    ("stumax", 6),
    ("stumin", 7),
];

/// Barrier option names -> CRm.
const BARRIER: &[(&str, u32)] = &[
    ("oshld", 1),
    ("oshst", 2),
    ("osh", 3),
    ("nshld", 5),
    ("nshst", 6),
    ("nsh", 7),
    ("ishld", 9),
    ("ishst", 10),
    ("ish", 11),
    ("ld", 13),
    ("st", 14),
    ("sy", 15),
];

/// System registers: `(name, op0, op1, CRn, CRm, op2)`.
const SYSREGS: &[(&str, u32, u32, u32, u32, u32)] = &[
    ("cntfrq_el0", 3, 3, 14, 0, 0),
    ("cntpct_el0", 3, 3, 14, 0, 1),
    ("cntvct_el0", 3, 3, 14, 0, 2),
    ("cntp_tval_el0", 3, 3, 14, 2, 0),
    ("cntp_ctl_el0", 3, 3, 14, 2, 1),
    ("cntp_cval_el0", 3, 3, 14, 2, 2),
    ("cntv_tval_el0", 3, 3, 14, 3, 0),
    ("cntv_ctl_el0", 3, 3, 14, 3, 1),
    ("cntv_cval_el0", 3, 3, 14, 3, 2),
    ("tpidr_el0", 3, 3, 13, 0, 2),
    ("tpidrro_el0", 3, 3, 13, 0, 3),
    ("tpidr_el1", 3, 0, 13, 0, 4),
    ("fpcr", 3, 3, 4, 4, 0),
    ("fpsr", 3, 3, 4, 4, 1),
    ("nzcv", 3, 3, 4, 2, 0),
    ("daif", 3, 3, 4, 2, 1),
    ("currentel", 3, 0, 4, 2, 2),
    ("ctr_el0", 3, 3, 0, 0, 1),
    ("dczid_el0", 3, 3, 0, 0, 7),
    ("midr_el1", 3, 0, 0, 0, 0),
    ("mpidr_el1", 3, 0, 0, 0, 5),
    ("sp_el0", 3, 0, 4, 1, 0),
    ("elr_el1", 3, 0, 4, 0, 1),
    ("spsr_el1", 3, 0, 4, 0, 0),
    ("sctlr_el1", 3, 0, 1, 0, 0),
    ("vbar_el1", 3, 0, 12, 0, 0),
    ("esr_el1", 3, 0, 5, 2, 0),
    ("far_el1", 3, 0, 6, 0, 0),
    ("ttbr0_el1", 3, 0, 2, 0, 0),
    ("ttbr1_el1", 3, 0, 2, 0, 1),
    ("tcr_el1", 3, 0, 2, 0, 2),
    ("mair_el1", 3, 0, 10, 2, 0),
    ("amair_el1", 3, 0, 10, 3, 0),
    ("afsr0_el1", 3, 0, 5, 1, 0),
    ("par_el1", 3, 0, 7, 4, 0),
    ("cpacr_el1", 3, 0, 1, 0, 2),
    ("contextidr_el1", 3, 0, 13, 0, 1),
    ("cntkctl_el1", 3, 0, 14, 1, 0),
    ("revidr_el1", 3, 0, 0, 0, 6),
    ("aidr_el1", 3, 1, 0, 0, 7),
    ("clidr_el1", 3, 1, 0, 0, 1),
    ("ccsidr_el1", 3, 1, 0, 0, 0),
    ("csselr_el1", 3, 2, 0, 0, 0),
    ("id_pfr0_el1", 3, 0, 0, 1, 0),
    ("mvfr0_el1", 3, 0, 0, 3, 0),
    ("id_aa64pfr0_el1", 3, 0, 0, 4, 0),
    ("id_aa64pfr1_el1", 3, 0, 0, 4, 1),
    ("id_aa64zfr0_el1", 3, 0, 0, 4, 4),
    ("id_aa64smfr0_el1", 3, 0, 0, 4, 5),
    ("id_aa64dfr0_el1", 3, 0, 0, 5, 0),
    ("id_aa64isar1_el1", 3, 0, 0, 6, 1),
    ("id_aa64isar2_el1", 3, 0, 0, 6, 2),
    ("id_aa64mmfr0_el1", 3, 0, 0, 7, 0),
    ("id_aa64mmfr1_el1", 3, 0, 0, 7, 1),
    ("id_aa64mmfr2_el1", 3, 0, 0, 7, 2),
    ("pmcr_el0", 3, 3, 9, 12, 0),
    ("pmcntenset_el0", 3, 3, 9, 12, 1),
    ("pmccntr_el0", 3, 3, 9, 13, 0),
    ("pmuserenr_el0", 3, 3, 9, 14, 0),
    ("sp_el1", 3, 4, 4, 1, 0),
    ("elr_el2", 3, 4, 4, 0, 1),
    ("hcr_el2", 3, 4, 1, 1, 0),
    ("tpidr_el2", 3, 4, 13, 0, 2),
    ("mdscr_el1", 2, 0, 0, 2, 2),
    ("osdlr_el1", 2, 0, 1, 3, 4),
    ("dspsr_el0", 3, 3, 4, 5, 0),
    ("dlr_el0", 3, 3, 4, 5, 1),
    ("rndr", 3, 3, 2, 4, 0),
    ("svcr", 3, 3, 4, 2, 2),
    ("tpidr2_el0", 3, 3, 13, 0, 5),
    ("scxtnum_el0", 3, 3, 13, 0, 7),
    ("zcr_el1", 3, 0, 1, 2, 0),
    ("smcr_el1", 3, 0, 1, 2, 6),
    ("gcr_el1", 3, 0, 1, 0, 6),
    ("revidr_el1", 3, 0, 0, 0, 6),
    ("id_aa64pfr0_el1", 3, 0, 0, 4, 0),
    ("id_aa64pfr1_el1", 3, 0, 0, 4, 1),
    ("id_aa64zfr0_el1", 3, 0, 0, 4, 4),
    ("id_aa64smfr0_el1", 3, 0, 0, 4, 5),
    ("id_aa64dfr0_el1", 3, 0, 0, 5, 0),
    ("id_aa64dfr1_el1", 3, 0, 0, 5, 1),
    ("id_aa64isar0_el1", 3, 0, 0, 6, 0),
    ("id_aa64isar1_el1", 3, 0, 0, 6, 1),
    ("id_aa64isar2_el1", 3, 0, 0, 6, 2),
    ("id_aa64mmfr0_el1", 3, 0, 0, 7, 0),
    ("id_aa64mmfr1_el1", 3, 0, 0, 7, 1),
    ("id_aa64mmfr2_el1", 3, 0, 0, 7, 2),
    ("pmccntr_el0", 3, 3, 9, 13, 0),
    ("pmcr_el0", 3, 3, 9, 12, 0),
    ("pmuserenr_el0", 3, 3, 9, 14, 0),
];

/// `:spec:` relocation operators usable on ADD immediates: `(name, rtype, default_lsl12, allow_lsl12)`.
const ADD_SPECS: &[(&str, u32, u32, bool)] = &[
    ("lo12", 277, 0, false),
    ("tlsgd_lo12", 514, 0, false),
    ("tlsldm_lo12_nc", 519, 0, false),
    ("dtprel_hi12", 528, 0, true),
    ("dtprel_lo12", 529, 0, false),
    ("dtprel_lo12_nc", 530, 0, false),
    ("tprel_hi12", 549, 1, true),
    ("tprel_lo12", 550, 0, false),
    ("tprel_lo12_nc", 551, 0, false),
    ("tlsdesc_lo12", 564, 0, false),
];

/// `:spec:` relocation operators usable on ADRP.
const ADRP_SPECS: &[(&str, u32)] = &[
    ("pg_hi21", 275),
    ("pg_hi21_nc", 276),
    ("got", 311),
    ("tlsgd", 513),
    ("tlsldm", 518),
    ("gottprel", 541),
    ("tlsdesc", 562),
];

/// `:spec:` relocation operators usable on MOVZ/MOVN/MOVK: `(name, rtype, hw)`.
const MOVW_SPECS: &[(&str, u32, u32)] = &[
    ("abs_g0", 263, 0),
    ("abs_g0_nc", 264, 0),
    ("abs_g1", 265, 1),
    ("abs_g1_nc", 266, 1),
    ("abs_g2", 267, 2),
    ("abs_g2_nc", 268, 2),
    ("abs_g3", 269, 3),
    ("abs_g0_s", 270, 0),
    ("abs_g1_s", 271, 1),
    ("abs_g2_s", 272, 2),
    ("dtprel_g2", 523, 2),
    ("dtprel_g1", 524, 1),
    ("dtprel_g1_nc", 525, 1),
    ("dtprel_g0", 526, 0),
    ("dtprel_g0_nc", 527, 0),
    ("gottprel_g1", 539, 1),
    ("gottprel_g0_nc", 540, 0),
    ("tprel_g2", 544, 2),
    ("tprel_g1", 545, 1),
    ("tprel_g1_nc", 546, 1),
    ("tprel_g0", 547, 0),
    ("tprel_g0_nc", 548, 0),
];

fn shift_code(s: &str) -> Option<u32> {
    match s.to_ascii_lowercase().as_str() {
        "lsl" => Some(0),
        "lsr" => Some(1),
        "asr" => Some(2),
        "ror" => Some(3),
        _ => None,
    }
}

fn extend_code(s: &str) -> Option<u32> {
    match s.to_ascii_lowercase().as_str() {
        "uxtb" => Some(0),
        "uxth" => Some(1),
        "uxtw" => Some(2),
        "uxtx" => Some(3),
        "sxtb" => Some(4),
        "sxth" => Some(5),
        "sxtw" => Some(6),
        "sxtx" => Some(7),
        _ => None,
    }
}

/// Encode a logical (bitmask) immediate as `N:immr:imms` shifted into place (bits 22..10).
fn bitmask(mut val: u64, is64: bool) -> Option<u32> {
    if !is64 {
        val &= 0xffff_ffff;
        val |= val << 32;
    }
    if val == 0 || val == u64::MAX {
        return None;
    }
    // Smallest element size whose replication yields `val`.
    let mut e = 64u32;
    while e > 2 {
        let half = e / 2;
        let mask = (1u64 << half) - 1;
        if (val & mask) != ((val >> half) & mask) {
            break;
        }
        e = half;
    }
    let mask = if e == 64 { u64::MAX } else { (1u64 << e) - 1 };
    let elem = val & mask;
    let ones = elem.count_ones();
    let target = (1u64 << ones) - 1;
    // elem == ROR(target, immr) within `e` bits  <=>  ROL(elem, immr) == target.
    for immr in 0..e {
        let rol = if immr == 0 { elem } else { ((elem << immr) | (elem >> (e - immr))) & mask };
        if rol == target {
            let imms = ((!(e - 1) << 1) | (ones - 1)) & 0x3f;
            let n = (e == 64) as u32;
            return Some((n << 22) | (immr << 16) | (imms << 10));
        }
    }
    None
}

/// Encode an IEEE double as the 8-bit FMOV immediate.
fn fp_imm8(v: f64) -> Option<u32> {
    let bits = v.to_bits();
    if bits & 0x0000_ffff_ffff_ffff != 0 {
        return None;
    }
    let sign = (bits >> 63) as u32;
    let exp = ((bits >> 52) & 0x7ff) as u32;
    let frac = ((bits >> 48) & 0xf) as u32;
    let b = (exp >> 10) & 1;
    let mid = (exp >> 2) & 0xff;
    if mid != if b == 1 { 0 } else { 0xff } {
        return None;
    }
    Some((sign << 7) | ((b ^ 1) << 6) | ((exp & 3) << 4) | frac)
}

/// A memory operand.
enum Addr {
    Off(Reg, i64),
    Pre(Reg, i64),
    Post(Reg, i64),
    /// `[base, :spec:expr]`
    Sym(Reg, String, Expr),
    /// `[base, rm {, extend {amount}}]`
    Idx(Reg, Reg, u32, Option<i64>),
    Lit(Expr),
}

struct A<'p, 't> {
    p: &'p mut P<'t>,
    cx: &'p mut dyn Ctx,
}

impl A<'_, '_> {
    fn try_reg(&mut self) -> Option<Reg> {
        if let Some(Tok::Ident(s)) = self.p.peek()
            && let Some(r) = parse_reg(s)
        {
            self.p.i += 1;
            return Some(r);
        }
        None
    }

    fn reg(&mut self) -> R<Reg> {
        self.try_reg().ok_or_else(|| format!("register expected{}", self.p.near()))
    }

    fn comma(&mut self) -> R<()> {
        self.p.expect(",")
    }

    /// `rd, rn` style helper: parse a register followed by a comma.
    fn reg_c(&mut self) -> R<Reg> {
        let r = self.reg()?;
        self.comma()?;
        Ok(r)
    }

    fn hash(&mut self) {
        if !self.p.eat("#") {
            self.p.eat("$");
        }
    }

    /// Constant immediate with optional `#`.
    fn imm(&mut self) -> R<i64> {
        self.hash();
        self.p.const_expr(self.cx).map_err(|e| format!("immediate: {e}"))
    }

    fn imm_in(&mut self, lo: i64, hi: i64, what: &str) -> R<u32> {
        let v = self.imm()?;
        if v < lo || v > hi {
            return Err(format!("{what} {v} out of range [{lo}, {hi}]"));
        }
        Ok(v as u32)
    }

    /// Optional `:spec:` relocation operator.
    fn spec(&mut self) -> R<Option<String>> {
        if self.p.is_p(":") {
            self.p.i += 1;
            let s = self.p.ident()?.to_ascii_lowercase();
            self.p.expect(":")?;
            return Ok(Some(s));
        }
        Ok(None)
    }

    fn cond(&mut self) -> R<u32> {
        let s = self.p.ident()?;
        cond_code(s).ok_or_else(|| format!("unknown condition `{s}`"))
    }

    /// Condition for the aliases that encode the inverted condition (`cset`, `cinc`, ...);
    /// `al` and `nv` have no inverse.
    fn cond_invertible(&mut self) -> R<u32> {
        match self.cond()? {
            14 | 15 => Err("the condition must not be `al` or `nv`".to_string()),
            c => Ok(c),
        }
    }

    fn label(&mut self) -> R<Expr> {
        self.p.expr(self.cx)
    }

    fn addr(&mut self) -> R<Addr> {
        if !self.p.eat("[") {
            if self.p.is_p("=") {
                return Err("literal pools (`ldr reg, =value`) are not supported".to_string());
            }
            return Ok(Addr::Lit(self.label()?));
        }
        let base = self.reg()?;
        base.base()?;
        if self.p.eat("]") {
            if self.p.eat(",") {
                return Ok(Addr::Post(base, self.imm()?));
            }
            return Ok(Addr::Off(base, 0));
        }
        self.comma()?;
        if let Some(rm) = self.try_reg() {
            let mut option = 3;
            let mut amount = None;
            if self.p.eat(",") {
                let id = self.p.ident()?;
                option = match id.to_ascii_lowercase().as_str() {
                    "lsl" => 3,
                    "uxtw" => 2,
                    "sxtw" => 6,
                    "sxtx" => 7,
                    other => return Err(format!("bad index extend `{other}`")),
                };
                if !self.p.is_p("]") {
                    amount = Some(self.imm()?);
                } else if option == 3 {
                    return Err("`lsl` needs a shift amount".to_string());
                }
            }
            self.p.expect("]")?;
            let want64 = option & 1 == 1;
            if rm.is64() != want64 || rm.zr().is_err() {
                return Err("index register width does not match the extend operator".to_string());
            }
            return Ok(Addr::Idx(base, rm, option, amount));
        }
        self.hash();
        if let Some(spec) = self.spec()? {
            let e = self.label()?;
            self.p.expect("]")?;
            return Ok(Addr::Sym(base, spec, e));
        }
        let v = self.p.const_expr(self.cx).map_err(|e| format!("offset: {e}"))?;
        self.p.expect("]")?;
        if self.p.eat("!") { Ok(Addr::Pre(base, v)) } else { Ok(Addr::Off(base, v)) }
    }

    /// `[xn]`, `[xn, #0]` — the only form exclusive and atomic instructions take.
    fn base_only(&mut self) -> R<u32> {
        match self.addr()? {
            Addr::Off(r, 0) => r.base(),
            _ => Err("only `[Xn]` (or `[Xn, #0]`) addressing is allowed here".to_string()),
        }
    }
}

fn same(a: Reg, b: Reg) -> R<()> {
    if a.is_gp() && b.is_gp() && a.is64() == b.is64() {
        Ok(())
    } else {
        Err("operand register widths do not match".to_string())
    }
}

pub(crate) fn encode(mn: &str, p: &mut P, cx: &mut dyn Ctx) -> R<Insn> {
    let mut a = A { p, cx };
    let insn = enc(mn, &mut a)?;
    a.p.end()?;
    Ok(insn)
}

#[derive(PartialEq)]
enum ArithForm {
    Normal,
    /// `cmp` / `cmn`: destination is the zero register.
    Cmp,
    /// `neg` / `negs`: first source is the zero register.
    Neg,
}

/// ADD/SUB family. `rd` and `rn` are already parsed; parses the second source operand.
fn arith(a: &mut A, mut op: u32, s: u32, rd: Reg, rn: Reg, form: ArithForm) -> R<Insn> {
    let main = if form == ArithForm::Cmp { rn } else { rd };
    let sf = main.sf();
    if form == ArithForm::Normal {
        same(rd, rn)?;
    }
    let rd_zr = || if form == ArithForm::Cmp { Ok(31) } else { rd.zr() };
    let rn_zr = || if form == ArithForm::Neg { Ok(31) } else { rn.zr() };
    let rd_sp = || match form {
        ArithForm::Cmp => Ok(31),
        _ if s == 1 => rd.zr(),
        _ => rd.sp(),
    };
    if let Some(rm) = a.try_reg() {
        let mut shift: Option<(u32, i64)> = None;
        let mut extend: Option<(u32, i64)> = None;
        if a.p.eat(",") {
            let id = a.p.ident()?;
            if let Some(sh) = shift_code(id) {
                shift = Some((sh, a.imm()?));
            } else if let Some(ex) = extend_code(id) {
                let amt = if a.p.at_end() { 0 } else { a.imm()? };
                extend = Some((ex, amt));
            } else {
                return Err(format!("unknown shift or extend `{id}`"));
            }
        }
        let sp_involved = form != ArithForm::Neg
            && (rn.is_sp() || (form == ArithForm::Normal && s == 0 && rd.is_sp()));
        let use_ext = extend.is_some() || (sp_involved && shift.is_none_or(|(sh, _)| sh == 0));
        if use_ext {
            if form == ArithForm::Neg {
                return Err("`neg` does not take an extended register".to_string());
            }
            // A plain or `lsl`-shifted register next to SP is UXTX, or UXTW for a W register.
            let implied = 2 + rm.is64() as u32;
            let (option, amt) = match (extend, shift) {
                (Some(e), _) => e,
                (None, Some((_, amt))) => (implied, amt),
                (None, None) => (implied, 0),
            };
            if !(0..=4).contains(&amt) {
                return Err(format!("extend amount {amt} out of range [0, 4]"));
            }
            // Like GNU as, a 64-bit operation takes either register width with any extend
            // operator (the operator alone selects the encoding).
            if sf == 0 && rm.is64() {
                return Err("a 32-bit operation cannot extend a 64-bit register".to_string());
            }
            return w((sf << 31)
                | (op << 30)
                | (s << 29)
                | 0x0b20_0000
                | (rm.zr()? << 16)
                | (option << 13)
                | ((amt as u32) << 10)
                | (rn.sp()? << 5)
                | rd_sp()?);
        }
        let (sh, amt) = shift.unwrap_or((0, 0));
        if sh == 3 {
            return Err("`ror` is not valid for add/sub".to_string());
        }
        if amt < 0 || amt >= if sf == 1 { 64 } else { 32 } {
            return Err(format!("shift amount {amt} out of range"));
        }
        same(main, rm)?;
        return w((sf << 31)
            | (op << 30)
            | (s << 29)
            | 0x0b00_0000
            | (sh << 22)
            | (rm.zr()? << 16)
            | ((amt as u32) << 10)
            | (rn_zr()? << 5)
            | rd_zr()?);
    }
    if form == ArithForm::Neg {
        return Err("`neg` needs a register operand".to_string());
    }
    let base = (sf << 31) | (s << 29) | 0x1100_0000 | (rn.sp()? << 5) | rd_sp()?;
    a.hash();
    if let Some(spec) = a.spec()? {
        let Some(&(_, rtype, mut sh, allow_sh12)) = ADD_SPECS.iter().find(|e| e.0 == spec) else {
            return Err(format!("relocation operator `:{spec}:` is not valid here"));
        };
        if op != 0 || s != 0 {
            return Err(format!("`:{spec}:` is only valid on `add`"));
        }
        let e = a.label()?;
        if a.p.eat(",") {
            let id = a.p.ident()?;
            let amt = a.imm()?;
            if !id.eq_ignore_ascii_case("lsl") || !matches!(amt, 0 | 12) || (amt == 12 && !allow_sh12) {
                return Err(format!("shift does not match relocation operator `:{spec}:`"));
            }
            if amt == 12 {
                sh = 1;
            }
        }
        return Ok(Insn {
            word: base | (sh << 22),
            fix: Some((FixKind::Reloc { rtype, adj: 0, adjust: true }, e)),
        });
    }
    let mut v = a.p.const_expr(a.cx).map_err(|e| format!("immediate: {e}"))?;
    let mut sh12 = false;
    let explicit = a.p.eat(",");
    if explicit {
        let id = a.p.ident()?;
        if !id.eq_ignore_ascii_case("lsl") {
            return Err(format!("expected `lsl`, found `{id}`"));
        }
        sh12 = match a.imm()? {
            0 => false,
            12 => true,
            n => return Err(format!("shift amount must be 0 or 12, not {n}")),
        };
    }
    if v < 0 {
        v = v.wrapping_neg();
        op ^= 1;
    }
    if !explicit && v > 0xfff && v & 0xfff == 0 && v <= 0xfff_000 {
        v >>= 12;
        sh12 = true;
    }
    if !(0..=0xfff).contains(&v) {
        return Err("immediate out of range for add/sub (12 bits, optionally shifted by 12)".to_string());
    }
    w(base | (op << 30) | ((sh12 as u32) << 22) | ((v as u32) << 10))
}

/// Logical group. `rd`/`rn` given as register numbers (31 handled by the caller).
fn logic(a: &mut A, opc: u32, inv: u32, sf: u32, rd: Reg, rn: u32, tst: bool) -> R<Insn> {
    if let Some(rm) = a.try_reg() {
        if rm.sf() != sf {
            return Err("operand register widths do not match".to_string());
        }
        let (mut sh, mut amt) = (0, 0);
        if a.p.eat(",") {
            let id = a.p.ident()?;
            sh = shift_code(id).ok_or_else(|| format!("unknown shift `{id}`"))?;
            amt = a.imm_in(0, if sf == 1 { 63 } else { 31 }, "shift amount")?;
        }
        let rd = if tst { 31 } else { rd.zr()? };
        return w((sf << 31)
            | (opc << 29)
            | 0x0a00_0000
            | (sh << 22)
            | (inv << 21)
            | (rm.zr()? << 16)
            | (amt << 10)
            | (rn << 5)
            | rd);
    }
    if inv == 1 && opc != 0 {
        return Err("this instruction does not take an immediate operand".to_string());
    }
    let mut v = a.imm()?;
    if sf == 0 {
        let lo = if inv == 1 { -0xffff_ffff } else { -0x8000_0000 };
        if !(lo..=0xffff_ffff).contains(&v) {
            return Err("immediate out of range for a 32-bit logical operation".to_string());
        }
    }
    if inv == 1 {
        v = !v;
    }
    if sf == 0 {
        v &= 0xffff_ffff;
    }
    let bits = bitmask(v as u64, sf == 1)
        .ok_or_else(|| format!("immediate {v:#x} is not a valid bitmask immediate"))?;
    let rd = if tst {
        31
    } else if opc == 3 {
        rd.zr()?
    } else {
        rd.sp()?
    };
    w((sf << 31) | (opc << 29) | 0x1200_0000 | bits | (rn << 5) | rd)
}

fn bitfield(base: u32, sf: u32, immr: u32, imms: u32, rn: u32, rd: u32) -> R<Insn> {
    w(base | (sf << 31) | (sf << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd)
}

fn mov(a: &mut A) -> R<Insn> {
    let rd = a.reg_c()?;
    if !rd.is_gp() {
        return Err("`mov` needs general-purpose registers (use `fmov` for FP)".to_string());
    }
    let sf = rd.sf();
    if let Some(rm) = a.try_reg() {
        same(rd, rm)?;
        if rd.is_sp() || rm.is_sp() {
            return w((sf << 31) | 0x1100_0000 | (rm.sp()? << 5) | rd.sp()?);
        }
        return w((sf << 31) | 0x2a00_03e0 | (rm.zr()? << 16) | rd.zr()?);
    }
    let v = a.imm()?;
    let val: u64 = if sf == 1 {
        v as u64
    } else {
        if !(-0x8000_0000..=0xffff_ffff).contains(&v) {
            return Err("immediate out of range for a 32-bit register".to_string());
        }
        v as u64 & 0xffff_ffff
    };
    let width = if sf == 1 { 64 } else { 32 };
    let mask = if sf == 1 { u64::MAX } else { 0xffff_ffff };
    if !rd.is_sp() {
        for shift in (0..width).step_by(16) {
            if val & !(0xffffu64 << shift) == 0 {
                let rd = rd.zr()?;
                return w((sf << 31) | 0x5280_0000 | ((shift / 16) << 21) | (((val >> shift) as u32) << 5) | rd);
            }
        }
        let inv = !val & mask;
        for shift in (0..width).step_by(16) {
            if inv & !(0xffffu64 << shift) == 0 {
                let rd = rd.zr()?;
                return w((sf << 31) | 0x1280_0000 | ((shift / 16) << 21) | (((inv >> shift) as u32) << 5) | rd);
            }
        }
    }
    match bitmask(val, sf == 1) {
        Some(bits) => w((sf << 31) | 0x3200_03e0 | bits | rd.sp()?),
        None => Err(format!("immediate {v:#x} cannot be moved with a single instruction")),
    }
}

fn movw(a: &mut A, opc: u32) -> R<Insn> {
    let rd = a.reg_c()?;
    let sf = rd.sf();
    let base = (sf << 31) | (opc << 29) | 0x1280_0000 | rd.zr()?;
    a.hash();
    if let Some(spec) = a.spec()? {
        let Some(&(_, rtype, hw)) = MOVW_SPECS.iter().find(|e| e.0 == spec) else {
            return Err(format!("relocation operator `:{spec}:` is not valid here"));
        };
        let e = a.label()?;
        return Ok(Insn {
            word: base | (hw << 21),
            fix: Some((FixKind::Reloc { rtype, adj: 0, adjust: true }, e)),
        });
    }
    let v = a.p.const_expr(a.cx).map_err(|e| format!("immediate: {e}"))?;
    if !(0..=0xffff).contains(&v) {
        return Err(format!("immediate {v} out of range [0, 65535]"));
    }
    let mut hw = 0;
    if a.p.eat(",") {
        let id = a.p.ident()?;
        if !id.eq_ignore_ascii_case("lsl") {
            return Err(format!("expected `lsl`, found `{id}`"));
        }
        let sh = a.imm()?;
        if sh % 16 != 0 || !(0..if sf == 1 { 64 } else { 32 }).contains(&sh) {
            return Err(format!("bad shift amount {sh}"));
        }
        hw = (sh / 16) as u32;
    }
    w(base | (hw << 21) | ((v as u32) << 5))
}

/// LSL/LSR/ASR/ROR with either a register or an immediate amount.
fn shift(a: &mut A, kind: u32) -> R<Insn> {
    let rd = a.reg_c()?;
    let rn = a.reg_c()?;
    same(rd, rn)?;
    let sf = rd.sf();
    let (d, n) = (rd.zr()?, rn.zr()?);
    if let Some(rm) = a.try_reg() {
        same(rd, rm)?;
        return w((sf << 31) | 0x1ac0_2000 | (kind << 10) | (rm.zr()? << 16) | (n << 5) | d);
    }
    let size = if sf == 1 { 64 } else { 32 };
    let sh = a.imm_in(0, size as i64 - 1, "shift amount")?;
    match kind {
        0 => bitfield(0x5300_0000, sf, (size - sh) % size, size - 1 - sh, n, d),
        1 => bitfield(0x5300_0000, sf, sh, size - 1, n, d),
        2 => bitfield(0x1300_0000, sf, sh, size - 1, n, d),
        _ => w((sf << 31) | 0x1380_0000 | (sf << 22) | (n << 16) | (sh << 10) | (n << 5) | d),
    }
}

/// Prefetch operation: `#imm5` or `p{ld,li,st}l{1,2,3}{keep,strm}`.
fn prefetch_op(a: &mut A) -> R<u32> {
    if let Some(Tok::Ident(s)) = a.p.peek() {
        let s = s.to_ascii_lowercase();
        let b = s.as_bytes();
        let ty = match s.get(..3) {
            Some("pld") => Some(0),
            Some("pli") => Some(1),
            Some("pst") => Some(2),
            _ => None,
        };
        let policy = match s.get(5..) {
            Some("keep") => Some(0),
            Some("strm") => Some(1),
            _ => None,
        };
        if let (Some(ty), Some(policy), Some(b'l'), Some(level @ b'1'..=b'3')) =
            (ty, policy, b.get(3), b.get(4))
        {
            a.p.i += 1;
            return Ok((ty << 3) | (((level - b'1') as u32) << 1) | policy);
        }
        return Err(format!("unknown prefetch operation `{s}`"));
    }
    a.imm_in(0, 31, "prefetch operation")
}

/// Load/store of a single register.
fn ldst(m: &str, a: &mut A) -> R<Insn> {
    let (name, unscaled) = match m {
        "stur" => ("str", true),
        "ldur" => ("ldr", true),
        "sturb" => ("strb", true),
        "ldurb" => ("ldrb", true),
        "sturh" => ("strh", true),
        "ldurh" => ("ldrh", true),
        "ldursb" => ("ldrsb", true),
        "ldursh" => ("ldrsh", true),
        "ldursw" => ("ldrsw", true),
        other => (other, false),
    };
    let prefetch = matches!(m, "prfm" | "prfum");
    let name = if prefetch { "prfm" } else { name };
    let unscaled = unscaled || m == "prfum";
    let rt = if prefetch {
        let op = prefetch_op(a)?;
        a.comma()?;
        Reg { c: RC::X, n: op }
    } else {
        a.reg_c()?
    };
    let gp = rt.is_gp();
    let x = rt.is64();
    let bad = || Err(format!("invalid register for `{m}`"));
    let (size, v, opc) = match (name, rt.c) {
        ("prfm", _) => (3, 0, 2),
        ("str", RC::V(4)) => (0, 1, 2),
        ("ldr", RC::V(4)) => (0, 1, 3),
        ("str", RC::V(s)) => (s, 1, 0),
        ("ldr", RC::V(s)) => (s, 1, 1),
        ("str", _) => (2 + x as u32, 0, 0),
        ("ldr", _) => (2 + x as u32, 0, 1),
        ("strb", _) if gp && !x => (0, 0, 0),
        ("ldrb", _) if gp && !x => (0, 0, 1),
        ("strh", _) if gp && !x => (1, 0, 0),
        ("ldrh", _) if gp && !x => (1, 0, 1),
        ("ldrsb", _) if gp => (0, 0, if x { 2 } else { 3 }),
        ("ldrsh", _) if gp => (1, 0, if x { 2 } else { 3 }),
        ("ldrsw", _) if gp && x => (2, 0, 2),
        _ => return bad(),
    };
    let scale = if matches!(rt.c, RC::V(4)) { 4 } else { size };
    let t = if gp && !prefetch { rt.zr()? } else { rt.n };
    let common = (size << 30) | (v << 26) | (opc << 22) | t;
    let imm9 = |imm: i64| -> R<u32> {
        if !(-256..=255).contains(&imm) {
            return Err(format!("offset {imm} out of range [-256, 255]"));
        }
        Ok(((imm as u32) & 0x1ff) << 12)
    };
    let addr = a.addr()?;
    let offset_only = unscaled && !matches!(addr, Addr::Off(..));
    let writeback = prefetch && matches!(addr, Addr::Pre(..) | Addr::Post(..));
    if offset_only || writeback {
        return Err(format!("invalid addressing mode for `{m}`"));
    }
    match addr {
        Addr::Off(rn, imm) => {
            let rn = rn.base()?;
            if !unscaled && imm >= 0 && imm % (1 << scale) == 0 && (imm >> scale) < 4096 {
                w(0x3900_0000 | common | (((imm >> scale) as u32) << 10) | (rn << 5))
            } else if (-256..=255).contains(&imm) {
                w(0x3800_0000 | common | imm9(imm)? | (rn << 5))
            } else {
                Err(format!("offset {imm} is not encodable"))
            }
        }
        Addr::Pre(rn, imm) => w(0x3800_0c00 | common | imm9(imm)? | (rn.base()? << 5)),
        Addr::Post(rn, imm) => w(0x3800_0400 | common | imm9(imm)? | (rn.base()? << 5)),
        Addr::Sym(rn, spec, e) => {
            let rtype = match (spec.as_str(), scale) {
                ("lo12", 0) => 278,
                ("lo12", 1) => 284,
                ("lo12", 2) => 285,
                ("lo12", 3) => 286,
                ("lo12", 4) => 299,
                ("got_lo12", 3) => 312,
                ("dtprel_lo12", 0..=3) => 531 + 2 * scale,
                ("dtprel_lo12_nc", 0..=3) => 532 + 2 * scale,
                ("gottprel_lo12", 3) => 542,
                ("tprel_lo12", 0..=3) => 552 + 2 * scale,
                ("tprel_lo12_nc", 0..=3) => 553 + 2 * scale,
                ("tlsdesc_lo12", 3) => 563,
                _ => return Err(format!("relocation operator `:{spec}:` is not valid here")),
            };
            Ok(Insn {
                word: 0x3900_0000 | common | (rn.base()? << 5),
                fix: Some((FixKind::Reloc { rtype, adj: 0, adjust: true }, e)),
            })
        }
        Addr::Idx(rn, rm, option, amount) => {
            if prefetch && rt.n >= 24 {
                return Err("the register-index form of `prfm` takes operations 0-23 only".to_string());
            }
            let s = match amount {
                None | Some(0) if scale != 0 => 0,
                None => 0,
                Some(0) => 1,
                Some(n) if n == scale as i64 => 1,
                Some(n) => return Err(format!("index shift amount must be 0 or {scale}, not {n}")),
            };
            w(0x3820_0800 | common | (rm.n << 16) | (option << 13) | (s << 12) | (rn.base()? << 5))
        }
        Addr::Lit(e) => {
            let word = match (name, rt.c) {
                ("ldr", RC::W) | ("ldr", RC::Wzr) => 0x1800_0000,
                ("ldr", RC::X) | ("ldr", RC::Xzr) => 0x5800_0000,
                ("ldrsw", _) => 0x9800_0000,
                ("prfm", _) => 0xd800_0000,
                ("ldr", RC::V(2)) => 0x1c00_0000,
                ("ldr", RC::V(3)) => 0x5c00_0000,
                ("ldr", RC::V(4)) => 0x9c00_0000,
                _ => return Err(format!("`{m}` does not take a literal operand")),
            };
            Ok(Insn { word: word | t, fix: Some((FixKind::A64Pc { rtype: 273, field: A64Field::Imm19 }, e)) })
        }
    }
}

/// LDP / STP / LDPSW.
fn pair(m: &str, a: &mut A) -> R<Insn> {
    let rt = a.reg_c()?;
    let rt2 = a.reg_c()?;
    let load = m.starts_with("ld") as u32;
    let no_alloc = matches!(m, "ldnp" | "stnp");
    let (opc, v, scale) = match (m, rt.c, rt2.c) {
        ("ldpsw", RC::X | RC::Xzr, RC::X | RC::Xzr) => (1, 0, 2),
        ("ldpsw", ..) => return Err("`ldpsw` needs 64-bit registers".to_string()),
        (_, RC::W | RC::Wzr, RC::W | RC::Wzr) => (0, 0, 2),
        (_, RC::X | RC::Xzr, RC::X | RC::Xzr) => (2, 0, 3),
        (_, RC::V(2), RC::V(2)) => (0, 1, 2),
        (_, RC::V(3), RC::V(3)) => (1, 1, 3),
        (_, RC::V(4), RC::V(4)) => (2, 1, 4),
        _ => return Err(format!("invalid register pair for `{m}`")),
    };
    let (mode, rn, imm) = match a.addr()? {
        Addr::Off(rn, imm) if no_alloc => (0, rn, imm),
        Addr::Off(rn, imm) => (2, rn, imm),
        Addr::Pre(rn, imm) if !no_alloc => (3, rn, imm),
        Addr::Post(rn, imm) if !no_alloc => (1, rn, imm),
        _ => return Err(format!("invalid addressing mode for `{m}`")),
    };
    if imm % (1 << scale) != 0 || !(-64..=63).contains(&(imm >> scale)) {
        return Err(format!("pair offset {imm} is not encodable"));
    }
    w((opc << 30)
        | 0x2800_0000
        | (v << 26)
        | (mode << 23)
        | (load << 22)
        | ((((imm >> scale) as u32) & 0x7f) << 15)
        | (rt2.n << 10)
        | (rn.base()? << 5)
        | rt.n)
}

/// Split an atomic mnemonic suffix into (ordering, size) per `{,a,l,al}{,b,h}`.
fn atomic_suffix(rest: &str) -> Option<(u32, u32, Option<u32>)> {
    let (ord, size) = match rest.as_bytes().last() {
        Some(b'b') => (&rest[..rest.len() - 1], Some(0)),
        Some(b'h') => (&rest[..rest.len() - 1], Some(1)),
        _ => (rest, None),
    };
    let (acq, rel) = match ord {
        "" => (0, 0),
        "a" => (1, 0),
        "l" => (0, 1),
        "al" => (1, 1),
        _ => return None,
    };
    Some((acq, rel, size))
}

/// Size field for an atomic access: explicit b/h suffix needs W registers, otherwise the
/// register width selects 32 or 64 bits.
fn atomic_size(size: Option<u32>, regs: &[Reg]) -> R<u32> {
    for r in regs {
        r.zr()?;
    }
    let x = regs[0].is64();
    if regs.iter().any(|r| r.is64() != x) {
        return Err("operand register widths do not match".to_string());
    }
    match size {
        Some(_) if x => Err("byte/halfword atomics need W registers".to_string()),
        Some(s) => Ok(s),
        None => Ok(2 + x as u32),
    }
}

fn excl(a: &mut A, base: u32, shape: u8, size: Option<u32>) -> R<Insn> {
    let status = |a: &mut A| -> R<u32> {
        let rs = a.reg_c()?;
        if rs.is64() {
            return Err("status register must be a W register".to_string());
        }
        rs.zr()
    };
    match shape {
        0 => {
            let rt = a.reg_c()?;
            let sz = atomic_size(size, &[rt])?;
            w(base | (sz << 30) | (a.base_only()? << 5) | rt.n)
        }
        1 => {
            let rs = status(a)?;
            let rt = a.reg_c()?;
            let sz = atomic_size(size, &[rt])?;
            w(base | (sz << 30) | (rs << 16) | (a.base_only()? << 5) | rt.n)
        }
        2 => {
            let rt = a.reg_c()?;
            let rt2 = a.reg_c()?;
            let sz = atomic_size(None, &[rt, rt2])? & 1;
            w(base | (sz << 30) | (rt2.n << 10) | (a.base_only()? << 5) | rt.n)
        }
        _ => {
            let rs = status(a)?;
            let rt = a.reg_c()?;
            let rt2 = a.reg_c()?;
            let sz = atomic_size(None, &[rt, rt2])? & 1;
            w(base | (sz << 30) | (rs << 16) | (rt2.n << 10) | (a.base_only()? << 5) | rt.n)
        }
    }
}

fn sysreg(a: &mut A) -> R<u32> {
    let name = a.p.ident()?.to_ascii_lowercase();
    let field = |op0: u32, op1: u32, crn: u32, crm: u32, op2: u32| {
        (op0 << 19) | (op1 << 16) | (crn << 12) | (crm << 8) | (op2 << 5)
    };
    if let Some(&(_, op0, op1, crn, crm, op2)) = SYSREGS.iter().find(|e| e.0 == name) {
        return Ok(field(op0, op1, crn, crm, op2));
    }
    // Generic `s<op0>_<op1>_c<n>_c<m>_<op2>` form.
    let parts: Vec<&str> = name.split('_').collect();
    if let [p0, p1, p2, p3, p4] = parts.as_slice()
        && let (Some(a0), Some(c2), Some(c3)) =
            (p0.strip_prefix('s'), p2.strip_prefix('c'), p3.strip_prefix('c'))
        && let (Ok(op0), Ok(op1), Ok(crn), Ok(crm), Ok(op2)) =
            (a0.parse::<u32>(), p1.parse::<u32>(), c2.parse::<u32>(), c3.parse::<u32>(), p4.parse::<u32>())
        && (2..=3).contains(&op0)
        && op1 < 8
        && crn < 16
        && crm < 16
        && op2 < 8
    {
        return Ok(field(op0, op1, crn, crm, op2));
    }
    Err(format!("unknown system register `{name}`"))
}

fn fp_type(sz: u32) -> R<u32> {
    match sz {
        2 => Ok(0),
        3 => Ok(1 << 22),
        _ => Err("only single (s) and double (d) precision registers are supported".to_string()),
    }
}

fn fmov(a: &mut A) -> R<Insn> {
    let rd = a.reg_c()?;
    if let Some(rn) = a.try_reg() {
        return match (rd.c, rn.c) {
            (RC::V(x), RC::V(y)) if x == y => w(0x1e20_4000 | fp_type(x)? | (rn.n << 5) | rd.n),
            (RC::W | RC::Wzr, RC::V(2)) => w(0x1e26_0000 | (rn.n << 5) | rd.n),
            (RC::V(2), RC::W | RC::Wzr) => w(0x1e27_0000 | (rn.n << 5) | rd.n),
            (RC::X | RC::Xzr, RC::V(3)) => w(0x9e66_0000 | (rn.n << 5) | rd.n),
            (RC::V(3), RC::X | RC::Xzr) => w(0x9e67_0000 | (rn.n << 5) | rd.n),
            _ => Err("invalid operand combination for `fmov`".to_string()),
        };
    }
    let (sz, d) = rd.fp()?;
    let ty = fp_type(sz)?;
    a.hash();
    let neg = if a.p.eat("-") {
        true
    } else {
        a.p.eat("+");
        false
    };
    let v = match a.p.peek() {
        Some(Tok::Float(f)) => *f,
        Some(Tok::Int(n)) => *n as f64,
        _ => return Err(format!("floating-point immediate expected{}", a.p.near())),
    };
    a.p.i += 1;
    let v = if neg { -v } else { v };
    let imm8 = fp_imm8(v).ok_or_else(|| format!("{v} is not encodable as an FMOV immediate"))?;
    w(0x1e20_1000 | ty | (imm8 << 13) | d)
}

fn enc(m: &str, a: &mut A) -> R<Insn> {
    if let Some(&(_, word)) = SIMPLE.iter().find(|e| e.0 == m) {
        return w(word);
    }
    if let Some(&(_, op, s)) = ARITH.iter().find(|e| e.0 == m) {
        let rd = a.reg_c()?;
        let rn = a.reg_c()?;
        return arith(a, op, s, rd, rn, ArithForm::Normal);
    }
    if let Some(&(_, opc, inv)) = LOGIC.iter().find(|e| e.0 == m) {
        let rd = a.reg_c()?;
        let rn = a.reg_c()?;
        same(rd, rn)?;
        return logic(a, opc, inv, rd.sf(), rd, rn.zr()?, false);
    }
    if let Some(&(_, base)) = DP3.iter().find(|e| e.0 == m) {
        let rd = a.reg_c()?;
        let rn = a.reg_c()?;
        let rm = a.reg()?;
        same(rd, rn)?;
        same(rd, rm)?;
        return w((rd.sf() << 31) | base | (rm.zr()? << 16) | (rn.zr()? << 5) | rd.zr()?);
    }
    if let Some(&(_, base)) = DP2.iter().find(|e| e.0 == m) {
        let rd = a.reg_c()?;
        let rn = a.reg()?;
        same(rd, rn)?;
        return w((rd.sf() << 31) | base | (rn.zr()? << 5) | rd.zr()?);
    }
    if let Some(&(_, base)) = CSEL.iter().find(|e| e.0 == m) {
        let rd = a.reg_c()?;
        let rn = a.reg_c()?;
        let rm = a.reg_c()?;
        same(rd, rn)?;
        same(rd, rm)?;
        let c = a.cond()?;
        return w((rd.sf() << 31) | base | (rm.zr()? << 16) | (c << 12) | (rn.zr()? << 5) | rd.zr()?);
    }
    if let Some(&(_, opcode)) = FP3.iter().find(|e| e.0 == m) {
        let (sz, d) = a.reg_c()?.fp()?;
        let (s1, n) = a.reg_c()?.fp()?;
        let (s2, rm) = a.reg()?.fp()?;
        if sz != s1 || sz != s2 {
            return Err("floating-point operand sizes do not match".to_string());
        }
        return w(0x1e20_0800 | fp_type(sz)? | (rm << 16) | (opcode << 12) | (n << 5) | d);
    }
    if let Some(&(_, base)) = FP2.iter().find(|e| e.0 == m) {
        let (sz, d) = a.reg_c()?.fp()?;
        let (s1, n) = a.reg()?.fp()?;
        if sz != s1 {
            return Err("floating-point operand sizes do not match".to_string());
        }
        return w(base | fp_type(sz)? | (n << 5) | d);
    }
    if let Some(&(_, base)) = FP4.iter().find(|e| e.0 == m) {
        let (sz, d) = a.reg_c()?.fp()?;
        let (s1, n) = a.reg_c()?.fp()?;
        let (s2, rm) = a.reg_c()?.fp()?;
        let (s3, ra) = a.reg()?.fp()?;
        if sz != s1 || sz != s2 || sz != s3 {
            return Err("floating-point operand sizes do not match".to_string());
        }
        return w(base | fp_type(sz)? | (rm << 16) | (ra << 10) | (n << 5) | d);
    }
    if let Some(&(_, base)) = FCVT_TO_INT.iter().find(|e| e.0 == m) {
        let rd = a.reg_c()?;
        let (sz, n) = a.reg()?.fp()?;
        return w((rd.sf() << 31) | base | fp_type(sz)? | (n << 5) | rd.zr()?);
    }
    // Exclusive / ordered accesses, with optional b/h size suffix.
    for &(name, base, shape) in EXCL {
        if m == name {
            return excl(a, base, shape, None);
        }
        if shape < 2
            && let Some(rest) = m.strip_prefix(name)
            && (rest == "b" || rest == "h")
        {
            return excl(a, base, shape, Some((rest == "h") as u32));
        }
    }
    // LSE: CASP before CAS (shared prefix).
    if let Some(rest) = m.strip_prefix("casp")
        && let Some((acq, rel, None)) = atomic_suffix(rest)
    {
        let rs = a.reg_c()?;
        let rs2 = a.reg_c()?;
        let rt = a.reg_c()?;
        let rt2 = a.reg_c()?;
        atomic_size(None, &[rs, rs2, rt, rt2])?;
        if rs.n % 2 != 0 || rs2.n != rs.n + 1 || rt.n % 2 != 0 || rt2.n != rt.n + 1 {
            return Err("`casp` needs consecutive register pairs starting at an even register".to_string());
        }
        return w(0x0820_7c00
            | (rs.sf() << 30)
            | (acq << 22)
            | (rs.n << 16)
            | (rel << 15)
            | (a.base_only()? << 5)
            | rt.n);
    }
    if let Some(rest) = m.strip_prefix("cas")
        && let Some((acq, rel, size)) = atomic_suffix(rest)
    {
        let rs = a.reg_c()?;
        let rt = a.reg_c()?;
        let sz = atomic_size(size, &[rs, rt])?;
        return w(0x08a0_7c00
            | (sz << 30)
            | (acq << 22)
            | (rs.n << 16)
            | (rel << 15)
            | (a.base_only()? << 5)
            | rt.n);
    }
    for &(stem, o3, opc) in LSE {
        if let Some(rest) = m.strip_prefix(stem)
            && let Some((acq, rel, size)) = atomic_suffix(rest)
        {
            let rs = a.reg_c()?;
            let rt = a.reg_c()?;
            let sz = atomic_size(size, &[rs, rt])?;
            return w(0x3820_0000
                | (sz << 30)
                | (acq << 23)
                | (rel << 22)
                | (rs.n << 16)
                | (o3 << 15)
                | (opc << 12)
                | (a.base_only()? << 5)
                | rt.n);
        }
    }
    for &(stem, opc) in LSE_ST {
        if let Some(rest) = m.strip_prefix(stem)
            && let Some((0, rel, size)) = atomic_suffix(rest)
        {
            let rs = a.reg_c()?;
            let sz = atomic_size(size, &[rs])?;
            return w(0x3820_0000
                | (sz << 30)
                | (rel << 22)
                | (rs.n << 16)
                | (opc << 12)
                | (a.base_only()? << 5)
                | 31);
        }
    }

    match m {
        "mov" => mov(a),
        "movz" => movw(a, 2),
        "movn" => movw(a, 0),
        "movk" => movw(a, 3),
        "cmp" | "cmn" => {
            let rn = a.reg_c()?;
            arith(a, (m == "cmp") as u32, 1, rn, rn, ArithForm::Cmp)
        }
        "neg" | "negs" => {
            let rd = a.reg_c()?;
            arith(a, 1, (m == "negs") as u32, rd, rd, ArithForm::Neg)
        }
        "ngc" | "ngcs" => {
            let rd = a.reg_c()?;
            let rm = a.reg()?;
            same(rd, rm)?;
            let base = if m == "ngc" { 0x5a00_03e0 } else { 0x7a00_03e0 };
            w((rd.sf() << 31) | base | (rm.zr()? << 16) | rd.zr()?)
        }
        "tst" => {
            let rn = a.reg_c()?;
            logic(a, 3, 0, rn.sf(), rn, rn.zr()?, true)
        }
        "mvn" => {
            let rd = a.reg_c()?;
            logic(a, 1, 1, rd.sf(), rd, 31, false)
        }
        "lsl" => shift(a, 0),
        "lsr" => shift(a, 1),
        "asr" => shift(a, 2),
        "ror" => shift(a, 3),
        "mul" | "mneg" => {
            let rd = a.reg_c()?;
            let rn = a.reg_c()?;
            let rm = a.reg()?;
            same(rd, rn)?;
            same(rd, rm)?;
            let base = if m == "mul" { 0x1b00_7c00 } else { 0x1b00_fc00 };
            w((rd.sf() << 31) | base | (rm.zr()? << 16) | (rn.zr()? << 5) | rd.zr()?)
        }
        "madd" | "msub" => {
            let rd = a.reg_c()?;
            let rn = a.reg_c()?;
            let rm = a.reg_c()?;
            let ra = a.reg()?;
            same(rd, rn)?;
            same(rd, rm)?;
            same(rd, ra)?;
            let base = if m == "madd" { 0x1b00_0000 } else { 0x1b00_8000 };
            w((rd.sf() << 31) | base | (rm.zr()? << 16) | (ra.zr()? << 10) | (rn.zr()? << 5) | rd.zr()?)
        }
        "smaddl" | "smsubl" | "umaddl" | "umsubl" | "smull" | "umull" | "smnegl" | "umnegl" => {
            let rd = a.reg_c()?;
            let rn = a.reg_c()?;
            let long4 = m.ends_with("ddl") || m.ends_with("ubl");
            let (rm, ra) = if long4 {
                let rm = a.reg_c()?;
                (rm, a.reg()?.zr()?)
            } else {
                (a.reg()?, 31)
            };
            if !rd.is64() || rn.is64() || rm.is64() {
                return Err(format!("`{m}` takes Xd, Wn, Wm"));
            }
            let unsigned = m.starts_with('u') as u32;
            let sub = (m.contains("sub") || m.contains("neg")) as u32;
            w(0x9b20_0000
                | (unsigned << 23)
                | (rm.zr()? << 16)
                | (sub << 15)
                | (ra << 10)
                | (rn.zr()? << 5)
                | rd.zr()?)
        }
        "smulh" | "umulh" => {
            let rd = a.reg_c()?;
            let rn = a.reg_c()?;
            let rm = a.reg()?;
            if !rd.is64() || !rn.is64() || !rm.is64() {
                return Err(format!("`{m}` takes 64-bit registers"));
            }
            let base = if m == "smulh" { 0x9b40_7c00 } else { 0x9bc0_7c00 };
            w(base | (rm.zr()? << 16) | (rn.zr()? << 5) | rd.zr()?)
        }
        "rev" | "rev32" => {
            let rd = a.reg_c()?;
            let rn = a.reg()?;
            same(rd, rn)?;
            let sf = rd.sf();
            if m == "rev32" && sf == 0 {
                return Err("`rev32` needs 64-bit registers".to_string());
            }
            let opc = if m == "rev" { 2 + sf } else { 2 };
            w((sf << 31) | 0x5ac0_0000 | (opc << 10) | (rn.zr()? << 5) | rd.zr()?)
        }
        "cset" | "csetm" => {
            let rd = a.reg_c()?;
            let c = a.cond_invertible()? ^ 1;
            let base = if m == "cset" { 0x1a9f_07e0 } else { 0x5a9f_03e0 };
            w((rd.sf() << 31) | base | (c << 12) | rd.zr()?)
        }
        "cinc" | "cinv" | "cneg" => {
            let rd = a.reg_c()?;
            let rn = a.reg_c()?;
            same(rd, rn)?;
            let c = a.cond_invertible()? ^ 1;
            let base = match m {
                "cinc" => 0x1a80_0400,
                "cinv" => 0x5a80_0000,
                _ => 0x5a80_0400,
            };
            let n = rn.zr()?;
            w((rd.sf() << 31) | base | (n << 16) | (c << 12) | (n << 5) | rd.zr()?)
        }
        "ccmp" | "ccmn" => {
            let rn = a.reg_c()?;
            let base = if m == "ccmp" { 0x7a40_0000 } else { 0x3a40_0000 };
            let op2 = match a.try_reg() {
                Some(rm) => {
                    same(rn, rm)?;
                    rm.zr()? << 16
                }
                None => (a.imm_in(0, 31, "immediate")? << 16) | 0x800,
            };
            a.comma()?;
            let nzcv = a.imm_in(0, 15, "nzcv")?;
            a.comma()?;
            let c = a.cond()?;
            w((rn.sf() << 31) | base | op2 | (c << 12) | (rn.zr()? << 5) | nzcv)
        }
        "bfc" => {
            let rd = a.reg_c()?;
            let sf = rd.sf();
            let size: u32 = if sf == 1 { 64 } else { 32 };
            let lsb = a.imm_in(0, size as i64 - 1, "bit position")?;
            a.comma()?;
            let width = a.imm_in(1, (size - lsb) as i64, "field width")?;
            bitfield(0x3300_0000, sf, (size - lsb) % size, width - 1, 31, rd.zr()?)
        }
        "ubfm" | "sbfm" | "bfm" | "ubfx" | "sbfx" | "bfxil" | "ubfiz" | "sbfiz" | "bfi" => {
            let rd = a.reg_c()?;
            let rn = a.reg_c()?;
            same(rd, rn)?;
            let sf = rd.sf();
            let size: u32 = if sf == 1 { 64 } else { 32 };
            let x = a.imm_in(0, size as i64 - 1, "bit position")?;
            a.comma()?;
            let base = match m.as_bytes()[0] {
                b'u' => 0x5300_0000,
                b's' => 0x1300_0000,
                _ => 0x3300_0000,
            };
            let (immr, imms) = if m.ends_with("fm") {
                (x, a.imm_in(0, size as i64 - 1, "bit position")?)
            } else {
                let width = a.imm_in(1, (size - x) as i64, "field width")?;
                if m.ends_with("fx") || m == "bfxil" {
                    (x, x + width - 1)
                } else {
                    ((size - x) % size, width - 1)
                }
            };
            bitfield(base, sf, immr, imms, rn.zr()?, rd.zr()?)
        }
        "uxtw" => {
            let rd = a.reg_c()?;
            let rn = a.reg()?;
            if !rd.is_gp() || rn.is64() || !rn.is_gp() {
                return Err("`uxtw` takes a W source register".to_string());
            }
            // GNU as assembles this alias as `mov Wd, Wn`, which zero-extends.
            w(0x2a00_03e0 | (rn.zr()? << 16) | rd.zr()?)
        }
        "sxtb" | "sxth" | "sxtw" | "uxtb" | "uxth" => {
            let rd = a.reg_c()?;
            let rn = a.reg()?;
            if rn.is64() || !rn.is_gp() {
                return Err(format!("`{m}` source must be a W register"));
            }
            let signed = m.starts_with('s');
            let imms = match m.as_bytes()[3] {
                b'b' => 7,
                b'h' => 15,
                _ => 31,
            };
            // `uxtb`/`uxth` accept an X destination too: the 32-bit form zero-extends.
            if m == "sxtw" && !rd.is64() {
                return Err(format!("invalid destination width for `{m}`"));
            }
            let sf = if signed { rd.sf() } else { 0 };
            bitfield(if signed { 0x1300_0000 } else { 0x5300_0000 }, sf, 0, imms, rn.zr()?, rd.zr()?)
        }
        "extr" => {
            let rd = a.reg_c()?;
            let rn = a.reg_c()?;
            let rm = a.reg_c()?;
            same(rd, rn)?;
            same(rd, rm)?;
            let sf = rd.sf();
            let lsb = a.imm_in(0, if sf == 1 { 63 } else { 31 }, "lsb")?;
            w((sf << 31) | 0x1380_0000 | (sf << 22) | (rm.zr()? << 16) | (lsb << 10) | (rn.zr()? << 5) | rd.zr()?)
        }
        "b" | "bl" => {
            let e = a.label()?;
            let (word, rtype) = if m == "b" { (0x1400_0000, 282) } else { (0x9400_0000, 283) };
            Ok(Insn { word, fix: Some((FixKind::A64Pc { rtype, field: A64Field::Imm26 }, e)) })
        }
        "br" | "blr" => {
            let rn = a.reg()?;
            if !rn.is64() {
                return Err(format!("`{m}` needs a 64-bit register"));
            }
            w(if m == "br" { 0xd61f_0000 } else { 0xd63f_0000 } | (rn.zr()? << 5))
        }
        "ret" => {
            let rn = if a.p.at_end() { 30 } else { a.reg()?.zr()? };
            w(0xd65f_0000 | (rn << 5))
        }
        "cbz" | "cbnz" => {
            let rt = a.reg_c()?;
            let e = a.label()?;
            let word = (rt.sf() << 31) | if m == "cbz" { 0x3400_0000 } else { 0x3500_0000 } | rt.zr()?;
            Ok(Insn { word, fix: Some((FixKind::A64Pc { rtype: 280, field: A64Field::Imm19 }, e)) })
        }
        "tbz" | "tbnz" => {
            let rt = a.reg_c()?;
            let bit = a.imm_in(0, if rt.is64() { 63 } else { 31 }, "bit number")?;
            a.comma()?;
            let e = a.label()?;
            let word = ((bit >> 5) << 31)
                | if m == "tbz" { 0x3600_0000 } else { 0x3700_0000 }
                | ((bit & 31) << 19)
                | rt.zr()?;
            Ok(Insn { word, fix: Some((FixKind::A64Pc { rtype: 279, field: A64Field::Imm14 }, e)) })
        }
        "adr" => {
            let rd = a.reg_c()?;
            if !rd.is64() {
                return Err("`adr` needs a 64-bit register".to_string());
            }
            let e = a.label()?;
            Ok(Insn {
                word: 0x1000_0000 | rd.zr()?,
                fix: Some((FixKind::A64Pc { rtype: 274, field: A64Field::Adr21 }, e)),
            })
        }
        "adrp" => {
            let rd = a.reg_c()?;
            if !rd.is64() {
                return Err("`adrp` needs a 64-bit register".to_string());
            }
            let rtype = match a.spec()? {
                None => 275,
                Some(spec) => ADRP_SPECS
                    .iter()
                    .find(|e| e.0 == spec)
                    .map(|e| e.1)
                    .ok_or_else(|| format!("relocation operator `:{spec}:` is not valid here"))?,
            };
            let e = a.label()?;
            Ok(Insn {
                word: 0x9000_0000 | rd.zr()?,
                fix: Some((FixKind::Reloc { rtype, adj: 0, adjust: true }, e)),
            })
        }
        "ldr" | "str" | "ldrb" | "strb" | "ldrh" | "strh" | "ldrsb" | "ldrsh" | "ldrsw" | "ldur"
        | "stur" | "ldurb" | "sturb" | "ldurh" | "sturh" | "ldursb" | "ldursh" | "ldursw" | "prfm"
        | "prfum" => ldst(m, a),
        "ldp" | "stp" | "ldpsw" | "ldnp" | "stnp" => pair(m, a),
        "svc" | "hvc" | "smc" | "brk" | "hlt" => {
            let imm = a.imm_in(0, 0xffff, "immediate")?;
            let base = match m {
                "svc" => 0xd400_0001,
                "hvc" => 0xd400_0002,
                "smc" => 0xd400_0003,
                "brk" => 0xd420_0000,
                _ => 0xd440_0000,
            };
            w(base | (imm << 5))
        }
        "udf" => w(a.imm_in(0, 0xffff, "immediate")?),
        "hint" => w(0xd503_201f | (a.imm_in(0, 127, "hint")? << 5)),
        "bti" => {
            let op = if a.p.at_end() {
                0
            } else {
                match a.p.ident()?.to_ascii_lowercase().as_str() {
                    "c" => 1,
                    "j" => 2,
                    "jc" => 3,
                    other => return Err(format!("unknown `bti` target `{other}`")),
                }
            };
            w(0xd503_241f | (op << 6))
        }
        "clrex" => {
            let crm = if a.p.at_end() { 15 } else { a.imm_in(0, 15, "immediate")? };
            w(0xd503_305f | (crm << 8))
        }
        "dmb" | "dsb" | "isb" => {
            let crm = if a.p.at_end() {
                if m != "isb" {
                    return Err(format!("`{m}` needs a barrier option"));
                }
                15
            } else if let Some(Tok::Ident(s)) = a.p.peek() {
                let l = s.to_ascii_lowercase();
                a.p.i += 1;
                BARRIER
                    .iter()
                    .find(|e| e.0 == l)
                    .map(|e| e.1)
                    .ok_or_else(|| format!("unknown barrier option `{l}`"))?
            } else {
                a.imm_in(0, 15, "barrier option")?
            };
            let base = match m {
                "dsb" => 0xd503_309f,
                "dmb" => 0xd503_30bf,
                _ => 0xd503_30df,
            };
            w(base | (crm << 8))
        }
        "mrs" => {
            let rt = a.reg_c()?;
            if !rt.is64() {
                return Err("`mrs` needs a 64-bit register".to_string());
            }
            w(0xd520_0000 | sysreg(a)? | rt.zr()?)
        }
        "msr" => {
            // PSTATE fields take an immediate: `msr daifset, #imm`.
            if let Some(Tok::Ident(s)) = a.p.peek() {
                let field = match s.to_ascii_lowercase().as_str() {
                    "spsel" => Some((0, 5, 1)),
                    "daifset" => Some((3, 6, 15)),
                    "daifclr" => Some((3, 7, 15)),
                    _ => None,
                };
                if let Some((op1, op2, max)) = field {
                    a.p.i += 1;
                    a.comma()?;
                    if !a.p.is_p("#") {
                        return Err("immediate operand required".to_string());
                    }
                    let imm = a.imm_in(0, max, "immediate")?;
                    return w(0xd500_401f | (op1 << 16) | (imm << 8) | (op2 << 5));
                }
            }
            let sr = sysreg(a)?;
            a.comma()?;
            let rt = a.reg()?;
            if !rt.is64() {
                return Err("`msr` needs a 64-bit register".to_string());
            }
            w(0xd500_0000 | sr | rt.zr()?)
        }
        "fmov" => fmov(a),
        "fcmp" | "fcmpe" => {
            let (sz, n) = a.reg_c()?.fp()?;
            let base = 0x1e20_2000 | if m == "fcmpe" { 0x10 } else { 0 } | fp_type(sz)? | (n << 5);
            if let Some(rm) = a.try_reg() {
                let (s2, rm) = rm.fp()?;
                if s2 != sz {
                    return Err("floating-point operand sizes do not match".to_string());
                }
                return w(base | (rm << 16));
            }
            a.hash();
            match a.p.peek() {
                Some(Tok::Float(f)) if *f == 0.0 => {}
                Some(Tok::Int(0)) => {}
                _ => return Err("only #0.0 is allowed as an `fcmp` immediate".to_string()),
            }
            a.p.i += 1;
            w(base | 8)
        }
        "fcvt" => {
            let (dz, d) = a.reg_c()?.fp()?;
            let (sz, n) = a.reg()?.fp()?;
            let code = |z: u32| match z {
                1 => Ok(3),
                2 => Ok(0),
                3 => Ok(1),
                _ => Err("`fcvt` converts between h, s and d registers".to_string()),
            };
            if sz == dz {
                return Err("`fcvt` needs registers of different sizes".to_string());
            }
            w(0x1e22_4000 | (code(sz)? << 22) | (code(dz)? << 15) | (n << 5) | d)
        }
        "fccmp" | "fccmpe" => {
            let (sz, n) = a.reg_c()?.fp()?;
            let (s2, rm) = a.reg_c()?.fp()?;
            if sz != s2 {
                return Err("floating-point operand sizes do not match".to_string());
            }
            let nzcv = a.imm_in(0, 15, "flags")?;
            a.comma()?;
            let c = a.cond()?;
            let e = if m == "fccmpe" { 0x10 } else { 0 };
            w(0x1e20_0400 | e | fp_type(sz)? | (rm << 16) | (c << 12) | (n << 5) | nzcv)
        }
        "scvtf" | "ucvtf" => {
            let (sz, d) = a.reg_c()?.fp()?;
            let rn = a.reg()?;
            let base = if m == "scvtf" { 0x1e22_0000 } else { 0x1e23_0000 };
            w((rn.sf() << 31) | base | fp_type(sz)? | (rn.zr()? << 5) | d)
        }
        "fcsel" => {
            let (sz, d) = a.reg_c()?.fp()?;
            let (s1, n) = a.reg_c()?.fp()?;
            let (s2, rm) = a.reg_c()?.fp()?;
            if sz != s1 || sz != s2 {
                return Err("floating-point operand sizes do not match".to_string());
            }
            let c = a.cond()?;
            w(0x1e20_0c00 | fp_type(sz)? | (rm << 16) | (c << 12) | (n << 5) | d)
        }
        _ => {
            // `b.cond`, or `bcond` (which GNU as does not accept for `al` / `nv`).
            let c = match m.strip_prefix("b.") {
                Some(c) => cond_code(c),
                None => m.strip_prefix('b').and_then(cond_code).filter(|&c| c < 14),
            };
            if let Some(c) = c {
                let e = a.label()?;
                return Ok(Insn {
                    word: 0x5400_0000 | c,
                    fix: Some((FixKind::A64Pc { rtype: 280, field: A64Field::Imm19 }, e)),
                });
            }
            Err(format!("unknown or unsupported instruction `{m}`"))
        }
    }
}
