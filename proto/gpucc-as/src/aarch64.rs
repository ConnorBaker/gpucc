//! AArch64 (A64) instruction encoder: integer, load/store, exclusive, LSE and LS64 atomics,
//! system, scalar floating-point, and AdvSIMD / NEON vector instructions in GNU as syntax.

use crate::asm::{A64Field, FixKind};
use crate::expr::{Ctx, Expr, P, R};
use crate::lex::{KeywordBuf, Tok};

/// One encoded instruction word, optionally with a symbolic operand to resolve.
pub(crate) struct Insn<'a> {
    pub word: u32,
    pub fix: Option<(FixKind, Expr<'a>)>,
}

fn w<'a>(word: u32) -> R<Insn<'a>> {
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
    let mut buf = KeywordBuf::default();
    let l = buf.lowercase(s);
    let r = |c, n| Some(Reg { c, n });
    match l.as_ref() {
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
    CONDS.iter().find(|c| c.0.eq_ignore_ascii_case(s)).map(|c| c.1)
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
    ("id_aa64isar0_el1", 3, 0, 0, 6, 0),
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
    match KeywordBuf::default().lowercase(s).as_ref() {
        "lsl" => Some(0),
        "lsr" => Some(1),
        "asr" => Some(2),
        "ror" => Some(3),
        _ => None,
    }
}

fn extend_code(s: &str) -> Option<u32> {
    match KeywordBuf::default().lowercase(s).as_ref() {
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
enum Addr<'a> {
    Off(Reg, i64),
    Pre(Reg, i64),
    Post(Reg, i64),
    /// `[base, :spec:expr]`
    Sym(Reg, &'a str, Expr<'a>),
    /// `[base, rm {, extend {amount}}]`
    Idx(Reg, Reg, u32, Option<i64>),
    Lit(Expr<'a>),
}

struct A<'p, 't> {
    p: &'p mut P<'t>,
    cx: &'p mut dyn Ctx,
}

impl<'t> A<'_, 't> {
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
    fn spec(&mut self) -> R<Option<&'t str>> {
        if self.p.is_p(":") {
            self.p.i += 1;
            let s = self.p.ident()?;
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

    fn label(&mut self) -> R<Expr<'t>> {
        self.p.expr(self.cx)
    }

    fn addr(&mut self) -> R<Addr<'t>> {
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
                option = match KeywordBuf::default().lowercase(id).as_ref() {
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

pub(crate) fn encode<'a>(mn: &str, p: &mut P<'a>, cx: &mut dyn Ctx) -> R<Insn<'a>> {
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
fn arith<'a>(a: &mut A<'_, 'a>, mut op: u32, s: u32, rd: Reg, rn: Reg, form: ArithForm) -> R<Insn<'a>> {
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
        let mut buf = KeywordBuf::default();
        let spec = buf.lowercase(spec);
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
fn logic<'a>(a: &mut A<'_, 'a>, opc: u32, inv: u32, sf: u32, rd: Reg, rn: u32, tst: bool) -> R<Insn<'a>> {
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

fn bitfield<'a>(base: u32, sf: u32, immr: u32, imms: u32, rn: u32, rd: u32) -> R<Insn<'a>> {
    w(base | (sf << 31) | (sf << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd)
}

fn mov<'a>(a: &mut A<'_, 'a>) -> R<Insn<'a>> {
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

fn movw<'a>(a: &mut A<'_, 'a>, opc: u32) -> R<Insn<'a>> {
    let rd = a.reg_c()?;
    let sf = rd.sf();
    let base = (sf << 31) | (opc << 29) | 0x1280_0000 | rd.zr()?;
    a.hash();
    if let Some(spec) = a.spec()? {
        let mut buf = KeywordBuf::default();
        let spec = buf.lowercase(spec);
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
fn shift<'a>(a: &mut A<'_, 'a>, kind: u32) -> R<Insn<'a>> {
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
        let mut buf = KeywordBuf::default();
        let s = buf.lowercase(s);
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
fn ldst<'a>(m: &str, a: &mut A<'_, 'a>) -> R<Insn<'a>> {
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
            let mut buf = KeywordBuf::default();
            let spec = buf.lowercase(spec);
            let rtype = match (spec.as_ref(), scale) {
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
fn pair<'a>(m: &str, a: &mut A<'_, 'a>) -> R<Insn<'a>> {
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

/// FEAT_LS64, FEAT_LS64_V and FEAT_LS64_ACCDATA: a single 64-byte transfer.
fn ls64<'a>(m: &str, a: &mut A<'_, 'a>) -> R<Insn<'a>> {
    let base = match m {
        "ld64b" => 0xf83f_d000,
        "st64b" => 0xf83f_9000,
        "st64bv" | "st64bv0" => {
            let rs = a.reg_c()?;
            if !rs.is64() {
                return Err(format!("`{m}` needs a 64-bit status register"));
            }
            let op = if m == "st64bv" { 0xf820_b000 } else { 0xf820_a000 };
            op | (rs.zr()? << 16)
        }
        _ => unreachable!(),
    };
    // Rt names eight consecutive X registers. Rt<0> must be 0 and Rt<4:3> cannot be 11.
    let rt = a.reg_c()?;
    if rt.c != RC::X || rt.n % 2 != 0 || rt.n > 22 {
        return Err(format!("`{m}` needs an even data register from x0 through x22"));
    }
    w(base | (a.base_only()? << 5) | rt.n)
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

fn excl<'a>(a: &mut A<'_, 'a>, base: u32, shape: u8, size: Option<u32>) -> R<Insn<'a>> {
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
    let mut buf = KeywordBuf::default();
    let name = buf.lowercase(a.p.ident()?);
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

fn fmov<'a>(a: &mut A<'_, 'a>) -> R<Insn<'a>> {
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
        Some(Tok::Int(n, _)) => *n as f64,
        _ => return Err(format!("floating-point immediate expected{}", a.p.near())),
    };
    a.p.i += 1;
    let v = if neg { -v } else { v };
    let imm8 = fp_imm8(v).ok_or_else(|| format!("{v} is not encodable as an FMOV immediate"))?;
    w(0x1e20_1000 | ty | (imm8 << 13) | d)
}

fn enc<'a>(m: &str, a: &mut A<'_, 'a>) -> R<Insn<'a>> {
    if let Some(res) = try_neon(m, a) {
        return res;
    }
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
        "rev" | "rev32" | "rev64" => {
            let rd = a.reg_c()?;
            let rn = a.reg()?;
            same(rd, rn)?;
            let sf = rd.sf();
            if (m == "rev32" || m == "rev64") && sf == 0 {
                return Err(format!("`{m}` needs 64-bit registers"));
            }
            let opc = if m == "rev32" { 2 } else { 2 + sf };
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
                Some(spec) => {
                    let mut buf = KeywordBuf::default();
                    let spec = buf.lowercase(spec);
                    ADRP_SPECS
                        .iter()
                        .find(|e| e.0 == spec)
                        .map(|e| e.1)
                        .ok_or_else(|| format!("relocation operator `:{spec}:` is not valid here"))?
                }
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
        "ld64b" | "st64b" | "st64bv" | "st64bv0" => ls64(m, a),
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
                match KeywordBuf::default().lowercase(a.p.ident()?).as_ref() {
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
                let mut buf = KeywordBuf::default();
                let l = buf.lowercase(s);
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
                let field = match KeywordBuf::default().lowercase(s).as_ref() {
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
        "sys" | "sysl" => {
            let rt_first = if m == "sysl" {
                let r = a.reg_c()?;
                if !r.is64() {
                    return Err("`sysl` needs a 64-bit register".to_string());
                }
                Some(r.zr()?)
            } else {
                None
            };
            let op1 = a.imm_in(0, 7, "op1")?;
            a.comma()?;
            let parse_creg = |a: &mut A, label: &str| -> R<u32> {
                let mut buf = KeywordBuf::default();
                let s = buf.lowercase(a.p.ident()?);
                let n = s
                    .strip_prefix('c')
                    .and_then(|d| d.parse::<u32>().ok())
                    .filter(|&n| n < 16)
                    .ok_or_else(|| format!("expected `{label}` (`c0`..`c15`), got `{s}`"))?;
                Ok(n)
            };
            let crn = parse_creg(a, "CRn")?;
            a.comma()?;
            let crm = parse_creg(a, "CRm")?;
            a.comma()?;
            let op2 = a.imm_in(0, 7, "op2")?;
            let rt = if let Some(r) = rt_first {
                r
            } else if a.p.eat(",") {
                let r = a.reg()?;
                if !r.is64() {
                    return Err("`sys` needs a 64-bit register".to_string());
                }
                r.zr()?
            } else {
                31
            };
            let base = if m == "sysl" { 0xd528_0000 } else { 0xd508_0000 };
            w(base | (op1 << 16) | (crn << 12) | (crm << 8) | (op2 << 5) | rt)
        }
        "dc" => {
            let mut buf = KeywordBuf::default();
            let op = buf.lowercase(a.p.ident()?);
            let (op1, crm, op2) = match op.as_ref() {
                "ivac" => (0, 6, 1),
                "isw" => (0, 6, 2),
                "csw" => (0, 10, 2),
                "cisw" => (0, 14, 2),
                "zva" => (3, 4, 1),
                "cvac" => (3, 10, 1),
                "cvau" => (3, 11, 1),
                "cvap" => (3, 12, 1),
                "cvadp" => (3, 13, 1),
                "civac" => (3, 14, 1),
                _ => return Err(format!("unknown `dc` operation `{op}`")),
            };
            a.comma()?;
            let rt = a.reg()?;
            if !rt.is64() {
                return Err("`dc` needs a 64-bit register".to_string());
            }
            w(0xd508_7000 | (op1 << 16) | (crm << 8) | (op2 << 5) | rt.zr()?)
        }
        "ic" => {
            let mut buf = KeywordBuf::default();
            let op = buf.lowercase(a.p.ident()?);
            let (op1, crm, op2, needs_reg) = match op.as_ref() {
                "ialluis" => (0, 1, 0, false),
                "iallu" => (0, 5, 0, false),
                "ivau" => (3, 5, 1, true),
                _ => return Err(format!("unknown `ic` operation `{op}`")),
            };
            let rt = if needs_reg {
                a.comma()?;
                let r = a.reg()?;
                if !r.is64() {
                    return Err("`ic` needs a 64-bit register".to_string());
                }
                r.zr()?
            } else {
                31
            };
            w(0xd508_7000 | (op1 << 16) | (crm << 8) | (op2 << 5) | rt)
        }
        "at" => {
            let mut buf = KeywordBuf::default();
            let op = buf.lowercase(a.p.ident()?);
            let (op1, crm, op2) = match op.as_ref() {
                "s1e1r" => (0, 8, 0),
                "s1e1w" => (0, 8, 1),
                "s1e0r" => (0, 8, 2),
                "s1e0w" => (0, 8, 3),
                "s1e1rp" => (0, 9, 0),
                "s1e1wp" => (0, 9, 1),
                "s1e2r" => (4, 8, 0),
                "s1e2w" => (4, 8, 1),
                "s12e1r" => (4, 8, 4),
                "s12e1w" => (4, 8, 5),
                "s12e0r" => (4, 8, 6),
                "s12e0w" => (4, 8, 7),
                _ => return Err(format!("unknown `at` operation `{op}`")),
            };
            a.comma()?;
            let rt = a.reg()?;
            if !rt.is64() {
                return Err("`at` needs a 64-bit register".to_string());
            }
            w(0xd508_7000 | (op1 << 16) | (crm << 8) | (op2 << 5) | rt.zr()?)
        }
        "tlbi" => {
            let mut buf = KeywordBuf::default();
            let op = buf.lowercase(a.p.ident()?);
            let (op1, crm, op2, needs_reg) = match op.as_ref() {
                "vmalle1is" => (0, 3, 0, false),
                "vae1is" => (0, 3, 1, true),
                "aside1is" => (0, 3, 2, true),
                "vaae1is" => (0, 3, 3, true),
                "vale1is" => (0, 3, 5, true),
                "vaale1is" => (0, 3, 7, true),
                "vmalle1" => (0, 7, 0, false),
                "vae1" => (0, 7, 1, true),
                "aside1" => (0, 7, 2, true),
                "vaae1" => (0, 7, 3, true),
                "vale1" => (0, 7, 5, true),
                "vaale1" => (0, 7, 7, true),
                "alle2is" => (4, 3, 0, false),
                "vae2is" => (4, 3, 1, true),
                "alle1is" => (4, 3, 4, false),
                "vale2is" => (4, 3, 5, true),
                "alle2" => (4, 7, 0, false),
                "vae2" => (4, 7, 1, true),
                "alle1" => (4, 7, 4, false),
                "vale2" => (4, 7, 5, true),
                _ => return Err(format!("unknown `tlbi` operation `{op}`")),
            };
            let rt = if needs_reg {
                a.comma()?;
                let r = a.reg()?;
                if !r.is64() {
                    return Err("`tlbi` needs a 64-bit register".to_string());
                }
                r.zr()?
            } else {
                31
            };
            w(0xd508_8000 | (op1 << 16) | (crm << 8) | (op2 << 5) | rt)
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
                Some(Tok::Int(0, _)) => {}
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

// =============================================================================================
// AdvSIMD / NEON Vector & Element Encoder
// =============================================================================================

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Arr {
    B8,
    B16,
    H4,
    H8,
    S2,
    S4,
    D1,
    D2,
}

impl Arr {
    fn q(self) -> u32 {
        matches!(self, Arr::B16 | Arr::H8 | Arr::S4 | Arr::D2) as u32
    }
    fn size(self) -> u32 {
        match self {
            Arr::B8 | Arr::B16 => 0,
            Arr::H4 | Arr::H8 => 1,
            Arr::S2 | Arr::S4 => 2,
            Arr::D1 | Arr::D2 => 3,
        }
    }
    fn bytes(self) -> i64 {
        if self.q() == 1 { 16 } else { 8 }
    }
    fn elem_bits(self) -> i64 {
        8 << self.size()
    }
    fn is_byte(self) -> bool {
        matches!(self, Arr::B8 | Arr::B16)
    }
    /// Standard integer vector arrangements (`8b, 16b, 4h, 8h, 2s, 4s, 2d`; excludes `1d`).
    fn is_int_vec(self) -> bool {
        self != Arr::D1
    }
    /// Standard integer arrangements up to 32-bit lanes (`8b, 16b, 4h, 8h, 2s, 4s`).
    fn is_int_bhw(self) -> bool {
        self.size() <= 2
    }
    /// Floating-point vector arrangements (`2s` -> (0,0), `4s` -> (1,0), `2d` -> (1,1)).
    fn fp_q_sz(self) -> R<(u32, u32)> {
        match self {
            Arr::S2 => Ok((0, 0)),
            Arr::S4 => Ok((1, 0)),
            Arr::D2 => Ok((1, 1)),
            _ => Err("expected `.2s`, `.4s`, or `.2d` floating-point vector arrangement".to_string()),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct VReg {
    n: u32,
    arr: Arr,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct VElem {
    n: u32,
    /// `0=b, 1=h, 2=s, 3=d`.
    esize: u32,
    idx: u32,
}

fn parse_v_num(head: &str) -> Option<u32> {
    let rest = head.strip_prefix('v')?;
    if rest.is_empty() || (rest.len() > 1 && rest.starts_with('0')) || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n: u32 = rest.parse().ok()?;
    (n <= 31).then_some(n)
}

fn parse_vreg(s: &str) -> Option<VReg> {
    let mut buf = KeywordBuf::default();
    let l = buf.lowercase(s);
    let (head, tail) = l.split_once('.')?;
    let n = parse_v_num(head)?;
    let arr = match tail {
        "8b" => Arr::B8,
        "16b" => Arr::B16,
        "4h" => Arr::H4,
        "8h" => Arr::H8,
        "2s" => Arr::S2,
        "4s" => Arr::S4,
        "1d" => Arr::D1,
        "2d" => Arr::D2,
        _ => return None,
    };
    Some(VReg { n, arr })
}

fn parse_velem_head(s: &str) -> Option<(u32, u32)> {
    let mut buf = KeywordBuf::default();
    let l = buf.lowercase(s);
    let (head, tail) = l.split_once('.')?;
    let n = parse_v_num(head)?;
    let esize = match tail {
        "b" => 0,
        "h" => 1,
        "s" => 2,
        "d" => 3,
        _ => return None,
    };
    Some((n, esize))
}

fn peek_is_neon_operand(p: &P) -> bool {
    match p.peek() {
        Some(Tok::P("{")) => true,
        Some(Tok::Ident(s)) => {
            parse_vreg(s).is_some()
                || (parse_velem_head(s).is_some() && matches!(p.peek_at(1), Some(Tok::P("["))))
        }
        _ => false,
    }
}

/// Mnemonics specific to AdvSIMD / NEON (do not overlap with scalar A64 mnemonics).
const NEON_ONLY: &[&str] = &[
    "uqadd", "uqsub", "sqadd", "sqsub", "shadd", "uhadd", "srhadd", "urhadd", "shsub", "uhsub",
    "addp", "addv", "uaddlv", "saddlv", "saddlp", "uaddlp", "smax", "smin", "umax", "umin",
    "smaxp", "sminp", "umaxp", "uminp", "smaxv", "sminv", "umaxv", "uminv", "shl", "sshr", "ushr",
    "srshr", "urshr", "ssra", "usra", "sri", "sli", "sshl", "ushl", "ushll", "ushll2", "sshll",
    "sshll2", "uxtl", "uxtl2", "sxtl", "sxtl2", "xtn", "xtn2", "sqxtn", "sqxtn2", "uqxtn",
    "uqxtn2", "sqxtun", "sqxtun2", "shrn", "shrn2", "rshrn", "rshrn2", "cmeq", "cmgt", "cmge",
    "cmhi", "cmhs", "cmle", "cmlt", "cmtst", "abs", "not", "cnt", "bsl", "bit", "bif", "mla",
    "mls", "pmul", "umull2", "smull2", "umlal", "umlal2", "smlal", "smlal2", "sabd", "uabd",
    "saba", "uaba", "sqdmulh", "sqrdmulh", "fmla", "fmls", "fcmeq", "fcmgt", "fcmge", "fcmle",
    "fcmlt", "faddp", "fmaxp", "fminp", "fmaxnmp", "fminnmp", "fmaxv", "fminv", "dup", "ins",
    "umov", "smov", "ext", "zip1", "zip2", "uzp1", "uzp2", "trn1", "trn2", "tbl", "tbx",
    "movi", "mvni", "ld1", "st1", "ld1r", "ld2", "st2", "ld3", "st3", "ld4", "st4",
];

/// Mnemonics shared between scalar A64 and AdvSIMD / NEON.
const NEON_SHARED: &[&str] = &[
    "add", "sub", "mul", "smull", "umull", "neg", "and", "bic", "orr", "orn", "eor", "mvn",
    "rbit", "rev16", "rev32", "rev64", "clz", "cls", "fadd", "fsub", "fmul", "fdiv", "fmax",
    "fmin", "fmaxnm", "fminnm", "fabs", "fneg", "fsqrt", "frintn", "frintp", "frintm", "frintz",
    "frinta", "frintx", "frinti", "fcvtns", "fcvtnu", "fcvtas", "fcvtau", "fcvtps", "fcvtpu",
    "fcvtms", "fcvtmu", "fcvtzs", "fcvtzu", "scvtf", "ucvtf", "mov", "fmov",
];

fn try_neon<'a>(m: &str, a: &mut A<'_, 'a>) -> Option<R<Insn<'a>>> {
    if NEON_ONLY.contains(&m) {
        return Some(enc_neon(m, a));
    }
    if !NEON_SHARED.contains(&m) {
        return None;
    }
    if peek_is_neon_operand(a.p) {
        return Some(enc_neon(m, a));
    }
    // `mov w0, v1.s[0]` / `mov x0, v1.d[1]` / `mov s0, v1.s[2]` / `fmov x0, v1.d[1]`
    if matches!(m, "mov" | "fmov")
        && matches!(a.p.peek_at(1), Some(Tok::P(",")))
        && let Some(Tok::Ident(s2)) = a.p.peek_at(2)
        && parse_velem_head(s2).is_some()
        && matches!(a.p.peek_at(3), Some(Tok::P("[")))
    {
        return Some(enc_neon(m, a));
    }
    // Scalar SIMD `add d0, d1, d2` / `sub d0, d1, d2` / `neg d0, d1`
    if matches!(m, "add" | "sub" | "neg")
        && let Some(Tok::Ident(s0)) = a.p.peek()
        && matches!(parse_reg(s0), Some(Reg { c: RC::V(3), .. }))
    {
        return Some(enc_neon(m, a));
    }
    None
}

impl A<'_, '_> {
    fn try_vreg(&mut self) -> Option<VReg> {
        if let Some(Tok::Ident(s)) = self.p.peek()
            && let Some(v) = parse_vreg(s)
        {
            self.p.i += 1;
            return Some(v);
        }
        None
    }

    fn vreg(&mut self) -> R<VReg> {
        self.try_vreg().ok_or_else(|| format!("NEON vector register expected{}", self.p.near()))
    }

    fn vreg_c(&mut self) -> R<VReg> {
        let v = self.vreg()?;
        self.comma()?;
        Ok(v)
    }

    fn try_velem(&mut self) -> R<Option<VElem>> {
        if let Some(Tok::Ident(s)) = self.p.peek()
            && let Some((n, esize)) = parse_velem_head(s)
            && matches!(self.p.peek_at(1), Some(Tok::P("[")))
        {
            self.p.i += 2;
            let idx = self.p.const_expr(self.cx).map_err(|e| format!("lane index: {e}"))?;
            self.p.expect("]")?;
            let max_lanes = 16i64 >> esize;
            if idx < 0 || idx >= max_lanes {
                return Err(format!("lane index {idx} out of range [0, {})", max_lanes));
            }
            return Ok(Some(VElem { n, esize, idx: idx as u32 }));
        }
        Ok(None)
    }

    fn velem(&mut self) -> R<VElem> {
        self.try_velem()?
            .ok_or_else(|| format!("NEON indexed element operand expected{}", self.p.near()))
    }

    /// Parse `{ vT.<T>, ... }` or `{ vT.<T> - vLast.<T> }`, returning `(first_reg, arr, count)`.
    fn vreg_list(&mut self) -> R<(u32, Arr, u32)> {
        self.p.expect("{")?;
        let first = self.vreg()?;
        let mut count = 1u32;
        if self.p.eat("-") {
            let last = self.vreg()?;
            if last.arr != first.arr {
                return Err("register list arrangements do not match".to_string());
            }
            let diff = (last.n + 32 - first.n) % 32;
            if diff == 0 {
                return Err("NEON register range must span at least 2 registers".to_string());
            }
            count = diff + 1;
        } else {
            while self.p.eat(",") {
                let next = self.vreg()?;
                if next.arr != first.arr {
                    return Err("register list arrangements do not match".to_string());
                }
                if next.n != (first.n + count) % 32 {
                    return Err("NEON register list must use consecutive registers".to_string());
                }
                count += 1;
            }
        }
        self.p.expect("}")?;
        if !(1..=4).contains(&count) {
            return Err(format!("NEON register list must contain 1 to 4 registers, got {count}"));
        }
        Ok((first.n, first.arr, count))
    }

    /// Check that an integer `#0` constant expression follows (`cmeq`/`cmgt`/etc.).
    fn eat_int_zero_imm(&mut self) -> R<()> {
        self.hash();
        let v = self.p.const_expr(self.cx)?;
        if v == 0 {
            Ok(())
        } else {
            Err("only `#0` is valid as an immediate comparison operand".to_string())
        }
    }

    /// Check that a literal `#0` or `#0.0` follows (`fcmeq`/`fcmgt`/etc.).
    fn eat_fp_zero_imm(&mut self) -> R<()> {
        self.hash();
        match self.p.peek() {
            Some(Tok::Int(0, _)) => {
                self.p.i += 1;
                Ok(())
            }
            Some(Tok::Float(f)) if f.to_bits() == 0 => {
                self.p.i += 1;
                Ok(())
            }
            _ => Err("only `#0.0` is valid as an immediate comparison operand".to_string()),
        }
    }
}

fn same_arr3(a: VReg, b: VReg, c: VReg) -> R<Arr> {
    if a.arr == b.arr && a.arr == c.arr {
        Ok(a.arr)
    } else {
        Err("NEON vector operand arrangements do not match".to_string())
    }
}

fn same_arr2(a: VReg, b: VReg) -> R<Arr> {
    if a.arr == b.arr {
        Ok(a.arr)
    } else {
        Err("NEON vector operand arrangements do not match".to_string())
    }
}

/// Three-same integer vector instructions: `(mnemonic, base, allow_2d, bytes_only)`.
const NEON_INT3: &[(&str, u32, bool, bool)] = &[
    ("add", 0x0e20_8400, true, false),
    ("sub", 0x2e20_8400, true, false),
    ("sqadd", 0x0e20_0c00, true, false),
    ("uqadd", 0x2e20_0c00, true, false),
    ("sqsub", 0x0e20_2c00, true, false),
    ("uqsub", 0x2e20_2c00, true, false),
    ("shadd", 0x0e20_0400, false, false),
    ("uhadd", 0x2e20_0400, false, false),
    ("srhadd", 0x0e20_1400, false, false),
    ("urhadd", 0x2e20_1400, false, false),
    ("shsub", 0x0e20_2400, false, false),
    ("uhsub", 0x2e20_2400, false, false),
    ("sshl", 0x0e20_4400, true, false),
    ("ushl", 0x2e20_4400, true, false),
    ("smax", 0x0e20_6400, false, false),
    ("umax", 0x2e20_6400, false, false),
    ("smin", 0x0e20_6c00, false, false),
    ("umin", 0x2e20_6c00, false, false),
    ("sabd", 0x0e20_7400, false, false),
    ("uabd", 0x2e20_7400, false, false),
    ("saba", 0x0e20_7c00, false, false),
    ("uaba", 0x2e20_7c00, false, false),
    ("smaxp", 0x0e20_a400, false, false),
    ("umaxp", 0x2e20_a400, false, false),
    ("sminp", 0x0e20_ac00, false, false),
    ("uminp", 0x2e20_ac00, false, false),
    ("cmtst", 0x0e20_8c00, true, false),
    ("pmul", 0x2e20_9c00, false, true),
    ("and", 0x0e20_1c00, false, true),
    ("orn", 0x0ee0_1c00, false, true),
    ("eor", 0x2e20_1c00, false, true),
    ("bsl", 0x2e60_1c00, false, true),
    ("bit", 0x2ea0_1c00, false, true),
    ("bif", 0x2ee0_1c00, false, true),
];

/// Permute three-same (`zip1`, `zip2`, `uzp1`, `uzp2`, `trn1`, `trn2`).
const NEON_PERM3: &[(&str, u32)] = &[
    ("uzp1", 0x0e00_1800),
    ("trn1", 0x0e00_2800),
    ("zip1", 0x0e00_3800),
    ("uzp2", 0x0e00_5800),
    ("trn2", 0x0e00_6800),
    ("zip2", 0x0e00_7800),
];

/// Integer vector comparisons: `(mnemonic, reg_base, zero_base)`.
const NEON_ICMP: &[(&str, Option<u32>, Option<u32>)] = &[
    ("cmeq", Some(0x2e20_8c00), Some(0x0e20_9800)),
    ("cmgt", Some(0x0e20_3400), Some(0x0e20_8800)),
    ("cmge", Some(0x0e20_3c00), Some(0x2e20_8800)),
    ("cmhi", Some(0x2e20_3400), None),
    ("cmhs", Some(0x2e20_3c00), None),
    ("cmle", None, Some(0x2e20_9800)),
    ("cmlt", None, Some(0x0e20_a800)),
];

/// FP vector comparisons: `(mnemonic, reg_base, zero_base)`.
const NEON_FCMP: &[(&str, Option<u32>, Option<u32>)] = &[
    ("fcmeq", Some(0x0e20_e400), Some(0x0ea0_d800)),
    ("fcmge", Some(0x2e20_e400), Some(0x2ea0_c800)),
    ("fcmgt", Some(0x2ea0_e400), Some(0x0ea0_c800)),
    ("fcmle", None, Some(0x2ea0_d800)),
    ("fcmlt", None, Some(0x0ea0_e800)),
];

/// Three-same FP vector instructions (`2s, 4s, 2d`).
const NEON_FP3: &[(&str, u32)] = &[
    ("fadd", 0x0e20_d400),
    ("fsub", 0x0ea0_d400),
    ("fdiv", 0x2e20_fc00),
    ("fmax", 0x0e20_f400),
    ("fmin", 0x0ea0_f400),
    ("fmaxnm", 0x0e20_c400),
    ("fminnm", 0x0ea0_c400),
    ("fmaxp", 0x2e20_f400),
    ("fminp", 0x2ea0_f400),
    ("fmaxnmp", 0x2e20_c400),
    ("fminnmp", 0x2ea0_c400),
];

/// Two-register FP vector instructions (`2s, 4s, 2d`).
const NEON_FP2: &[(&str, u32)] = &[
    ("fabs", 0x0ea0_f800),
    ("fneg", 0x2ea0_f800),
    ("fsqrt", 0x2ea1_f800),
    ("frintn", 0x0e21_8800),
    ("frintp", 0x0ea1_8800),
    ("frintm", 0x0e21_9800),
    ("frintz", 0x0ea1_9800),
    ("frinta", 0x2e21_8800),
    ("frintx", 0x2e21_9800),
    ("frinti", 0x2ea1_9800),
    ("fcvtns", 0x0e21_a800),
    ("fcvtnu", 0x2e21_a800),
    ("fcvtas", 0x0e21_c800),
    ("fcvtau", 0x2e21_c800),
    ("fcvtps", 0x0ea1_a800),
    ("fcvtpu", 0x2ea1_a800),
    ("fcvtms", 0x0e21_b800),
    ("fcvtmu", 0x2e21_b800),
    ("fcvtzs", 0x0ea1_b800),
    ("fcvtzu", 0x2ea1_b800),
    ("scvtf", 0x0e21_d800),
    ("ucvtf", 0x2e21_d800),
];

fn neon_imm5(esize: u32, idx: u32) -> u32 {
    (1 << esize) | (idx << (esize + 1))
}

/// Modified immediate encoder for `movi`, `mvni`, `orr`, `bic`.
fn neon_mod_imm<'a>(m: &str, a: &mut A<'_, 'a>, vd: VReg) -> R<Insn<'a>> {
    let q = vd.arr.q();
    let op = (m == "mvni" || m == "bic") as u32;
    let is_logic = m == "orr" || m == "bic";
    if vd.arr == Arr::D2 {
        if is_logic || m == "mvni" {
            return Err(format!("`{m}` immediate does not support `.2d`"));
        }
        let v = a.imm()? as u64;
        let mut mask8 = 0u32;
        for byte_idx in 0..8 {
            match (v >> (byte_idx * 8)) & 0xff {
                0x00 => {}
                0xff => mask8 |= 1 << byte_idx,
                _ => return Err(format!("immediate {v:#x} is not a valid 64-bit bytemask for `movi`")),
            }
        }
        let abc = (mask8 >> 5) & 7;
        let defgh = mask8 & 0x1f;
        return w(0x6f00_e400 | (abc << 16) | (defgh << 5) | vd.n);
    }
    let raw = a.imm()?;
    if !(-0x80..=0xff).contains(&raw) {
        return Err(format!("8-bit immediate {raw} out of range"));
    }
    let imm8 = (raw as u32) & 0xff;
    let mut shift_kind = "lsl";
    let mut shift = 0i64;
    if a.p.eat(",") {
        let mut buf = KeywordBuf::default();
        let kw = buf.lowercase(a.p.ident()?);
        shift_kind = match kw.as_ref() {
            "lsl" => "lsl",
            "msl" if !is_logic => "msl",
            _ => return Err(format!("invalid shift `{kw}` for `{m}`")),
        };
        shift = a.imm()?;
    }
    let cmode = match (vd.arr, shift_kind, shift) {
        (Arr::B8 | Arr::B16, "lsl", 0) if !is_logic && m != "mvni" => 0b1110,
        (Arr::H4 | Arr::H8, "lsl", 0) => 0b1000 | is_logic as u32,
        (Arr::H4 | Arr::H8, "lsl", 8) => 0b1010 | is_logic as u32,
        (Arr::S2 | Arr::S4, "lsl", 0) => 0b0000 | is_logic as u32,
        (Arr::S2 | Arr::S4, "lsl", 8) => 0b0010 | is_logic as u32,
        (Arr::S2 | Arr::S4, "lsl", 16) => 0b0100 | is_logic as u32,
        (Arr::S2 | Arr::S4, "lsl", 24) => 0b0110 | is_logic as u32,
        (Arr::S2 | Arr::S4, "msl", 8) => 0b1100,
        (Arr::S2 | Arr::S4, "msl", 16) => 0b1101,
        _ => return Err(format!("invalid arrangement or shift for `{m}`")),
    };
    let abc = (imm8 >> 5) & 7;
    let defgh = imm8 & 0x1f;
    w((q << 30) | (op << 29) | 0x0f00_0400 | (abc << 16) | (cmode << 12) | (defgh << 5) | vd.n)
}

/// Encode integer multiply / multiply-accumulate (`mul`, `mla`, `mls`, `sqdmulh`, `sqrdmulh`)
/// in both 3-vector and vector-by-element forms.
fn neon_int_mul<'a>(m: &str, a: &mut A<'_, 'a>) -> R<Insn<'a>> {
    let vd = a.vreg_c()?;
    let vn = a.vreg_c()?;
    let arr = same_arr2(vd, vn)?;
    if let Some(el) = a.try_velem()? {
        if arr.size() != el.esize || !matches!(el.esize, 1 | 2) {
            return Err(format!("`{m}` by element requires `.4h`/`.8h` or `.2s`/`.4s`"));
        }
        if el.esize == 1 && el.n >= 16 {
            return Err(format!("`{m}` with 16-bit element requires v0..v15, got v{}", el.n));
        }
        let base = match m {
            "mul" => 0x0f00_8000,
            "mla" => 0x2f00_0000,
            "mls" => 0x2f00_4000,
            "sqdmulh" => 0x0f00_c000,
            "sqrdmulh" => 0x0f00_d000,
            _ => unreachable!(),
        };
        let (h, l, rm_field) = if el.esize == 1 {
            ((el.idx >> 2) & 1, (el.idx >> 1) & 1, ((el.idx & 1) << 4) | (el.n & 0xf))
        } else {
            ((el.idx >> 1) & 1, el.idx & 1, el.n & 0x1f)
        };
        return w((arr.q() << 30)
            | base
            | (el.esize << 22)
            | (l << 21)
            | (rm_field << 16)
            | (h << 11)
            | (vn.n << 5)
            | vd.n);
    }
    let vm = a.vreg()?;
    let arr = same_arr3(vd, vn, vm)?;
    if !arr.is_int_bhw() || (matches!(m, "sqdmulh" | "sqrdmulh") && arr.is_byte()) {
        return Err(format!("invalid vector arrangement for `{m}`"));
    }
    let base = match m {
        "mul" => 0x0e20_9c00,
        "mla" => 0x0e20_9400,
        "mls" => 0x2e20_9400,
        "sqdmulh" => 0x0e20_b400,
        "sqrdmulh" => 0x2e20_b400,
        _ => unreachable!(),
    };
    w((arr.q() << 30) | base | (arr.size() << 22) | (vm.n << 16) | (vn.n << 5) | vd.n)
}

/// Encode FP multiply / FMA (`fmul`, `fmla`, `fmls`) in both 3-vector and vector-by-element forms.
fn neon_fp_mul<'a>(m: &str, a: &mut A<'_, 'a>) -> R<Insn<'a>> {
    let vd = a.vreg_c()?;
    let vn = a.vreg_c()?;
    let arr = same_arr2(vd, vn)?;
    let (q, sz) = arr.fp_q_sz()?;
    if let Some(el) = a.try_velem()? {
        if el.esize != sz + 2 {
            return Err("element size does not match vector arrangement".to_string());
        }
        let base = match m {
            "fmla" => 0x0f80_1000,
            "fmls" => 0x0f80_5000,
            "fmul" => 0x0f80_9000,
            _ => unreachable!(),
        };
        let (h, l) = if sz == 0 { ((el.idx >> 1) & 1, el.idx & 1) } else { (el.idx & 1, 0) };
        return w((q << 30)
            | base
            | (sz << 22)
            | (l << 21)
            | (el.n << 16)
            | (h << 11)
            | (vn.n << 5)
            | vd.n);
    }
    let vm = a.vreg()?;
    same_arr3(vd, vn, vm)?;
    let base = match m {
        "fmla" => 0x0e20_cc00,
        "fmls" => 0x0ea0_cc00,
        "fmul" => 0x2e20_dc00,
        _ => unreachable!(),
    };
    w((q << 30) | base | (sz << 22) | (vm.n << 16) | (vn.n << 5) | vd.n)
}

/// Structure loads/stores (`ld1`/`st1`, `ld1r`, `ld2`/`st2`, `ld3`/`st3`, `ld4`/`st4`).
fn neon_ldst_struct<'a>(m: &str, a: &mut A<'_, 'a>) -> R<Insn<'a>> {
    let load = m.starts_with("ld") as u32;
    let rep = m == "ld1r";
    // Check single-structure element form `{ vT.<b|h|s|d> }[idx]` for `ld1`/`st1`.
    if matches!(m, "ld1" | "st1")
        && a.p.is_p("{")
        && let Some(Tok::Ident(s)) = a.p.peek_at(1)
        && let Some((vt, esize)) = parse_velem_head(s)
        && matches!(a.p.peek_at(2), Some(Tok::P("}")))
    {
        a.p.i += 3;
        a.p.expect("[")?;
        let idx = a.p.const_expr(a.cx).map_err(|e| format!("lane index: {e}"))?;
        a.p.expect("]")?;
        let max_lanes = 16i64 >> esize;
        if idx < 0 || idx >= max_lanes {
            return Err(format!("lane index {idx} out of range [0, {})", max_lanes));
        }
        let idx = idx as u32;
        a.comma()?;
        let (rn, post_rm) = neon_struct_addr(a, 1i64 << esize)?;
        let (q, opcode, s_bit, size_bits) = match esize {
            0 => (idx >> 3, 0u32, (idx >> 2) & 1, idx & 3),
            1 => (idx >> 2, 2u32, (idx >> 1) & 1, (idx & 1) << 1),
            2 => (idx >> 1, 4u32, idx & 1, 0),
            _ => (idx & 1, 4u32, 0, 1),
        };
        let (post, rm) = match post_rm {
            None => (0, 0),
            Some(r) => (1, r),
        };
        return w((q << 30)
            | 0x0d00_0000
            | (post << 23)
            | (load << 22)
            | (rm << 16)
            | (opcode << 13)
            | (s_bit << 12)
            | (size_bits << 10)
            | (rn << 5)
            | vt);
    }

    let (vt, arr, count) = a.vreg_list()?;
    a.comma()?;
    let q = arr.q();
    let size = arr.size();
    if rep {
        if count != 1 {
            return Err("`ld1r` takes a single-register list".to_string());
        }
        let (rn, post_rm) = neon_struct_addr(a, 1i64 << size)?;
        let (post, rm) = match post_rm {
            None => (0, 0),
            Some(r) => (1, r),
        };
        return w((q << 30)
            | 0x0d40_c000
            | (post << 23)
            | (rm << 16)
            | (size << 10)
            | (rn << 5)
            | vt);
    }

    let n_struct = (m.as_bytes()[2] - b'0') as u32;
    let opcode = match (n_struct, count) {
        (1, 1) => 0b0111,
        (1, 2) => 0b1010,
        (1, 3) => 0b0110,
        (1, 4) => 0b0010,
        (2, 2) if arr != Arr::D1 => 0b1000,
        (3, 3) if arr != Arr::D1 => 0b0100,
        (4, 4) if arr != Arr::D1 => 0b0000,
        _ => return Err(format!("invalid register list or arrangement for `{m}`")),
    };
    let total_bytes = (count as i64) * arr.bytes();
    let (rn, post_rm) = neon_struct_addr(a, total_bytes)?;
    let (post, rm) = match post_rm {
        None => (0, 0),
        Some(r) => (1, r),
    };
    w((q << 30)
        | 0x0c00_0000
        | (post << 23)
        | (load << 22)
        | (rm << 16)
        | (opcode << 12)
        | (size << 10)
        | (rn << 5)
        | vt)
}

/// Parse `[Xn]`, `[Xn], #expected_bytes`, or `[Xn], Xm` (`m` in `0..=30`).
fn neon_struct_addr(a: &mut A, expected_bytes: i64) -> R<(u32, Option<u32>)> {
    a.p.expect("[")?;
    let base = a.reg()?.base()?;
    a.p.expect("]")?;
    if !a.p.eat(",") {
        return Ok((base, None));
    }
    if let Some(rm) = a.try_reg() {
        if rm.c != RC::X {
            return Err("post-index offset register must be X0..X30".to_string());
        }
        return Ok((base, Some(rm.n)));
    }
    let imm = a.imm()?;
    if imm != expected_bytes {
        return Err(format!("post-index immediate must be #{expected_bytes}, got #{imm}"));
    }
    Ok((base, Some(31)))
}

fn enc_neon<'a>(m: &str, a: &mut A<'_, 'a>) -> R<Insn<'a>> {
    // Scalar 64-bit SIMD `add d0, d1, d2` / `sub d0, d1, d2` / `neg d0, d1` / `abs d0, d1`.
    if matches!(m, "add" | "sub" | "neg" | "abs")
        && let Some(Tok::Ident(s0)) = a.p.peek()
        && matches!(parse_reg(s0), Some(Reg { c: RC::V(3), .. }))
    {
        let (_, d) = a.reg_c()?.fp()?;
        let (s1, n) = a.reg()?.fp()?;
        if s1 != 3 {
            return Err("expected `d` registers".to_string());
        }
        return match m {
            "add" | "sub" => {
                a.comma()?;
                let (s2, rm) = a.reg()?.fp()?;
                if s2 != 3 {
                    return Err("expected `d` registers".to_string());
                }
                let u = (m == "sub") as u32;
                w(0x5ee0_8400 | (u << 29) | (rm << 16) | (n << 5) | d)
            }
            "neg" => w(0x7ee0_b800 | (n << 5) | d),
            _ => w(0x5ee0_b800 | (n << 5) | d),
        };
    }

    // `orr` and `bic`: either 3-vector logical (`.8b`/`.16b`) or 2-operand modified immediate.
    if m == "orr" || m == "bic" {
        let vd = a.vreg_c()?;
        if let Some(vn) = a.try_vreg() {
            a.comma()?;
            let vm = a.vreg()?;
            let arr = same_arr3(vd, vn, vm)?;
            if !arr.is_byte() {
                return Err(format!("register `{m}` requires `.8b` or `.16b`"));
            }
            let base = if m == "orr" { 0x0ea0_1c00 } else { 0x0e60_1c00 };
            return w((arr.q() << 30) | base | (vm.n << 16) | (vn.n << 5) | vd.n);
        }
        return neon_mod_imm(m, a, vd);
    }

    if m == "movi" || m == "mvni" {
        if m == "movi"
            && let Some(rd) = a.try_reg()
        {
            let (sz, d) = rd.fp()?;
            if sz != 3 {
                return Err("scalar `movi` requires a `d` register".to_string());
            }
            a.comma()?;
            let v = a.imm()? as u64;
            let mut mask8 = 0u32;
            for byte_idx in 0..8 {
                match (v >> (byte_idx * 8)) & 0xff {
                    0x00 => {}
                    0xff => mask8 |= 1 << byte_idx,
                    _ => return Err(format!("immediate {v:#x} is not a valid 64-bit bytemask")),
                }
            }
            return w(0x2f00_e400 | (((mask8 >> 5) & 7) << 16) | ((mask8 & 0x1f) << 5) | d);
        }
        let vd = a.vreg_c()?;
        return neon_mod_imm(m, a, vd);
    }

    if m == "fmov" {
        if let Some(dst) = a.try_velem()? {
            if dst.esize != 3 || dst.idx != 1 {
                return Err("`fmov` general element destination must be `vN.d[1]`".to_string());
            }
            a.comma()?;
            let rn = a.reg()?;
            if !rn.is_gp() || !rn.is64() {
                return Err("`fmov vN.d[1], Xn` requires a 64-bit general-purpose register".to_string());
            }
            return w(0x9eaf_0000 | (rn.zr()? << 5) | dst.n);
        }
        if let Some(rd) = a.try_reg() {
            if !rd.is_gp() || !rd.is64() {
                return Err("`fmov Xd, vN.d[1]` requires a 64-bit general-purpose register".to_string());
            }
            a.comma()?;
            let src = a.velem()?;
            if src.esize != 3 || src.idx != 1 {
                return Err("`fmov` general element source must be `vN.d[1]`".to_string());
            }
            return w(0x9eae_0000 | (src.n << 5) | rd.zr()?);
        }
        let vd = a.vreg_c()?;
        let (q, sz) = vd.arr.fp_q_sz()?;
        a.hash();
        let neg = if a.p.eat("-") {
            true
        } else {
            a.p.eat("+");
            false
        };
        let val = match a.p.peek() {
            Some(Tok::Float(f)) => *f,
            Some(Tok::Int(n, _)) => *n as f64,
            _ => return Err(format!("floating-point immediate expected{}", a.p.near())),
        };
        a.p.i += 1;
        let val = if neg { -val } else { val };
        let imm8 = fp_imm8(val).ok_or_else(|| format!("{val} is not encodable as an FMOV immediate"))?;
        let abc = (imm8 >> 5) & 7;
        let defgh = imm8 & 0x1f;
        return w((q << 30) | (sz << 29) | 0x0f00_f400 | (abc << 16) | (defgh << 5) | vd.n);
    }

    if let Some(&(_, base, allow_2d, bytes_only)) = NEON_INT3.iter().find(|e| e.0 == m) {
        let vd = a.vreg_c()?;
        let vn = a.vreg_c()?;
        let vm = a.vreg()?;
        let arr = same_arr3(vd, vn, vm)?;
        let ok = if bytes_only {
            arr.is_byte()
        } else if allow_2d {
            arr.is_int_vec()
        } else {
            arr.is_int_bhw()
        };
        if !ok {
            return Err(format!("invalid vector arrangement for `{m}`"));
        }
        let sz_bits = if bytes_only { 0 } else { arr.size() << 22 };
        return w((arr.q() << 30) | base | sz_bits | (vm.n << 16) | (vn.n << 5) | vd.n);
    }

    if let Some(&(_, base)) = NEON_PERM3.iter().find(|e| e.0 == m) {
        let vd = a.vreg_c()?;
        let vn = a.vreg_c()?;
        let vm = a.vreg()?;
        let arr = same_arr3(vd, vn, vm)?;
        if !arr.is_int_vec() {
            return Err(format!("invalid vector arrangement for `{m}`"));
        }
        return w((arr.q() << 30) | base | (arr.size() << 22) | (vm.n << 16) | (vn.n << 5) | vd.n);
    }

    if let Some(&(_, reg_base, zero_base)) = NEON_ICMP.iter().find(|e| e.0 == m) {
        let vd = a.vreg_c()?;
        let vn = a.vreg_c()?;
        let arr = same_arr2(vd, vn)?;
        if !arr.is_int_vec() {
            return Err(format!("invalid vector arrangement for `{m}`"));
        }
        if let Some(vm) = a.try_vreg() {
            same_arr2(vd, vm)?;
            let base = reg_base.ok_or_else(|| format!("`{m}` only supports comparison against `#0`"))?;
            return w((arr.q() << 30) | base | (arr.size() << 22) | (vm.n << 16) | (vn.n << 5) | vd.n);
        }
        let base = zero_base.ok_or_else(|| format!("`{m}` does not support an immediate operand"))?;
        a.eat_int_zero_imm()?;
        return w((arr.q() << 30) | base | (arr.size() << 22) | (vn.n << 5) | vd.n);
    }

    if let Some(&(_, reg_base, zero_base)) = NEON_FCMP.iter().find(|e| e.0 == m) {
        let vd = a.vreg_c()?;
        let vn = a.vreg_c()?;
        let arr = same_arr2(vd, vn)?;
        let (q, sz) = arr.fp_q_sz()?;
        if let Some(vm) = a.try_vreg() {
            same_arr2(vd, vm)?;
            let base = reg_base.ok_or_else(|| format!("`{m}` only supports comparison against `#0.0`"))?;
            return w((q << 30) | base | (sz << 22) | (vm.n << 16) | (vn.n << 5) | vd.n);
        }
        let base = zero_base.ok_or_else(|| format!("`{m}` does not support an immediate operand"))?;
        a.eat_fp_zero_imm()?;
        return w((q << 30) | base | (sz << 22) | (vn.n << 5) | vd.n);
    }

    if let Some(&(_, base)) = NEON_FP3.iter().find(|e| e.0 == m) {
        if matches!(m, "fmaxp" | "fminp" | "fmaxnmp" | "fminnmp")
            && let Some(rd) = a.try_reg()
        {
            let (sz, d) = rd.fp()?;
            a.comma()?;
            let vn = a.vreg()?;
            let fsz = match (sz, vn.arr) {
                (2, Arr::S2) => 0,
                (3, Arr::D2) => 1,
                _ => return Err(format!("scalar `{m}` requires `sD, vN.2s` or `dD, vN.2d`")),
            };
            return w((base + 0x5010_0400) | (fsz << 22) | (vn.n << 5) | d);
        }
        let vd = a.vreg_c()?;
        let vn = a.vreg_c()?;
        let vm = a.vreg()?;
        let arr = same_arr3(vd, vn, vm)?;
        let (q, sz) = arr.fp_q_sz()?;
        return w((q << 30) | base | (sz << 22) | (vm.n << 16) | (vn.n << 5) | vd.n);
    }

    if let Some(&(_, base)) = NEON_FP2.iter().find(|e| e.0 == m) {
        let vd = a.vreg_c()?;
        let vn = a.vreg()?;
        let arr = same_arr2(vd, vn)?;
        let (q, sz) = arr.fp_q_sz()?;
        if matches!(m, "fcvtzs" | "fcvtzu" | "scvtf" | "ucvtf") && a.p.eat(",") {
            let max_bits = if sz == 1 { 64 } else { 32 };
            let fbits = a.imm_in(1, max_bits, "fractional bits")?;
            let immh_immb = (1u32 << (6 + sz)) - fbits;
            let u = matches!(m, "fcvtzu" | "ucvtf") as u32;
            let fbits_base = if m.starts_with('f') { 0x0f00_fc00 } else { 0x0f00_e400 };
            return w((q << 30) | (u << 29) | fbits_base | (immh_immb << 16) | (vn.n << 5) | vd.n);
        }
        return w((q << 30) | base | (sz << 22) | (vn.n << 5) | vd.n);
    }

    match m {
        "mul" | "mla" | "mls" | "sqdmulh" | "sqrdmulh" => neon_int_mul(m, a),
        "fmla" | "fmls" | "fmul" => neon_fp_mul(m, a),
        "neg" | "abs" => {
            let vd = a.vreg_c()?;
            let vn = a.vreg()?;
            let arr = same_arr2(vd, vn)?;
            if !arr.is_int_vec() {
                return Err(format!("invalid vector arrangement for `{m}`"));
            }
            let u = (m == "neg") as u32;
            w((arr.q() << 30) | (u << 29) | 0x0e20_b800 | (arr.size() << 22) | (vn.n << 5) | vd.n)
        }
        "not" | "mvn" | "cnt" | "rbit" => {
            let vd = a.vreg_c()?;
            let vn = a.vreg()?;
            let arr = same_arr2(vd, vn)?;
            if !arr.is_byte() {
                return Err(format!("`{m}` requires `.8b` or `.16b`"));
            }
            let base = match m {
                "cnt" => 0x0e20_5800,
                "rbit" => 0x2e60_5800,
                _ => 0x2e20_5800,
            };
            w((arr.q() << 30) | base | (vn.n << 5) | vd.n)
        }
        "clz" | "cls" => {
            let vd = a.vreg_c()?;
            let vn = a.vreg()?;
            let arr = same_arr2(vd, vn)?;
            if !arr.is_int_bhw() {
                return Err(format!("`{m}` requires `.8b`/`.16b`/`.4h`/`.8h`/`.2s`/`.4s`"));
            }
            let u = (m == "clz") as u32;
            w((arr.q() << 30) | (u << 29) | 0x0e20_4800 | (arr.size() << 22) | (vn.n << 5) | vd.n)
        }
        "rev16" | "rev32" | "rev64" => {
            let vd = a.vreg_c()?;
            let vn = a.vreg()?;
            let arr = same_arr2(vd, vn)?;
            let (ok, base) = match m {
                "rev16" => (arr.size() == 0, 0x0e20_1800),
                "rev32" => (arr.size() <= 1, 0x2e20_0800),
                _ => (arr.size() <= 2, 0x0e20_0800),
            };
            if !ok {
                return Err(format!("invalid vector arrangement for `{m}`"));
            }
            w((arr.q() << 30) | base | (arr.size() << 22) | (vn.n << 5) | vd.n)
        }
        "addp" => {
            if let Some(rd) = a.try_reg() {
                let (sz, d) = rd.fp()?;
                a.comma()?;
                let vn = a.vreg()?;
                if sz != 3 || vn.arr != Arr::D2 {
                    return Err("scalar `addp` requires `dD, vN.2d`".to_string());
                }
                return w(0x5ef1_b800 | (vn.n << 5) | d);
            }
            let vd = a.vreg_c()?;
            let vn = a.vreg_c()?;
            let vm = a.vreg()?;
            let arr = same_arr3(vd, vn, vm)?;
            if !arr.is_int_vec() {
                return Err("invalid vector arrangement for `addp`".to_string());
            }
            w((arr.q() << 30) | 0x0e20_bc00 | (arr.size() << 22) | (vm.n << 16) | (vn.n << 5) | vd.n)
        }
        "faddp" => {
            if let Some(rd) = a.try_reg() {
                let (sz, d) = rd.fp()?;
                a.comma()?;
                let vn = a.vreg()?;
                let fsz = match (sz, vn.arr) {
                    (2, Arr::S2) => 0,
                    (3, Arr::D2) => 1,
                    _ => return Err("scalar `faddp` requires `sD, vN.2s` or `dD, vN.2d`".to_string()),
                };
                return w(0x7e30_d800 | (fsz << 22) | (vn.n << 5) | d);
            }
            let vd = a.vreg_c()?;
            let vn = a.vreg_c()?;
            let vm = a.vreg()?;
            let arr = same_arr3(vd, vn, vm)?;
            let (q, sz) = arr.fp_q_sz()?;
            w((q << 30) | 0x2e20_d400 | (sz << 22) | (vm.n << 16) | (vn.n << 5) | vd.n)
        }
        "addv" | "smaxv" | "umaxv" | "sminv" | "uminv" => {
            let (sz, d) = a.reg_c()?.fp()?;
            let vn = a.vreg()?;
            // Across-vector requires at least 4 lanes (`8b, 16b, 4h, 8h, 4s`).
            let valid = matches!((sz, vn.arr), (0, Arr::B8 | Arr::B16) | (1, Arr::H4 | Arr::H8) | (2, Arr::S4));
            if !valid {
                return Err(format!("invalid operands for `{m}`"));
            }
            let base = match m {
                "addv" => 0x0e31_b800,
                "smaxv" => 0x0e30_a800,
                "umaxv" => 0x2e30_a800,
                "sminv" => 0x0e31_a800,
                _ => 0x2e31_a800,
            };
            w((vn.arr.q() << 30) | base | (sz << 22) | (vn.n << 5) | d)
        }
        "fmaxv" | "fminv" => {
            let (sz, d) = a.reg_c()?.fp()?;
            let vn = a.vreg()?;
            if sz != 2 || vn.arr != Arr::S4 {
                return Err(format!("`{m}` requires `sD, vN.4s`"));
            }
            let base = if m == "fmaxv" { 0x6e30_f800 } else { 0x6eb0_f800 };
            w(base | (vn.n << 5) | d)
        }
        "uaddlv" | "saddlv" => {
            let (dsz, d) = a.reg_c()?.fp()?;
            let vn = a.vreg()?;
            let valid = matches!(
                (dsz, vn.arr),
                (1, Arr::B8 | Arr::B16) | (2, Arr::H4 | Arr::H8) | (3, Arr::S4)
            );
            if !valid {
                return Err(format!("invalid operands for `{m}`"));
            }
            let u = (m == "uaddlv") as u32;
            w((vn.arr.q() << 30) | (u << 29) | 0x0e30_3800 | (vn.arr.size() << 22) | (vn.n << 5) | d)
        }
        "saddlp" | "uaddlp" => {
            let vd = a.vreg_c()?;
            let vn = a.vreg()?;
            if vd.arr.q() != vn.arr.q() || vd.arr.size() != vn.arr.size() + 1 || vn.arr.size() > 2 {
                return Err(format!("invalid arrangements for `{m}`"));
            }
            let u = (m == "uaddlp") as u32;
            w((vn.arr.q() << 30) | (u << 29) | 0x0e20_2800 | (vn.arr.size() << 22) | (vn.n << 5) | vd.n)
        }
        "shl" | "sli" => {
            let vd = a.vreg_c()?;
            let vn = a.vreg_c()?;
            let arr = same_arr2(vd, vn)?;
            if !arr.is_int_vec() {
                return Err(format!("invalid vector arrangement for `{m}`"));
            }
            let bits = arr.elem_bits();
            let sh = a.imm_in(0, bits - 1, "shift amount")?;
            let imm = (1u32 << (3 + arr.size())) + sh;
            let u = (m == "sli") as u32;
            w((arr.q() << 30) | (u << 29) | 0x0f00_5400 | (imm << 16) | (vn.n << 5) | vd.n)
        }
        "sshr" | "ushr" | "srshr" | "urshr" | "ssra" | "usra" | "sri" => {
            let vd = a.vreg_c()?;
            let vn = a.vreg_c()?;
            let arr = same_arr2(vd, vn)?;
            if !arr.is_int_vec() {
                return Err(format!("invalid vector arrangement for `{m}`"));
            }
            let bits = arr.elem_bits();
            let sh = a.imm_in(1, bits, "shift amount")?;
            let imm = (1u32 << (4 + arr.size())) - sh;
            let base = match m {
                "sshr" => 0x0f00_0400,
                "ushr" => 0x2f00_0400,
                "ssra" => 0x0f00_1400,
                "usra" => 0x2f00_1400,
                "srshr" => 0x0f00_2400,
                "urshr" => 0x2f00_2400,
                _ => 0x2f00_4400,
            };
            w((arr.q() << 30) | base | (imm << 16) | (vn.n << 5) | vd.n)
        }
        "sshll" | "sshll2" | "ushll" | "ushll2" | "sxtl" | "sxtl2" | "uxtl" | "uxtl2" => {
            let vd = a.vreg_c()?;
            let vn = a.vreg()?;
            let q = m.ends_with('2') as u32;
            let valid = match (q, vn.arr, vd.arr) {
                (0, Arr::B8, Arr::H8) | (0, Arr::H4, Arr::S4) | (0, Arr::S2, Arr::D2) => true,
                (1, Arr::B16, Arr::H8) | (1, Arr::H8, Arr::S4) | (1, Arr::S4, Arr::D2) => true,
                _ => false,
            };
            if !valid {
                return Err(format!("invalid source/destination arrangements for `{m}`"));
            }
            let is_xtl = m.contains("xtl");
            let sh = if is_xtl {
                0
            } else {
                a.comma()?;
                a.imm_in(0, vn.arr.elem_bits() - 1, "shift amount")?
            };
            let u = m.starts_with('u') as u32;
            let imm = (1u32 << (3 + vn.arr.size())) + sh;
            w((q << 30) | (u << 29) | 0x0f00_a400 | (imm << 16) | (vn.n << 5) | vd.n)
        }
        "shrn" | "shrn2" | "rshrn" | "rshrn2" => {
            let vd = a.vreg_c()?;
            let vn = a.vreg_c()?;
            let q = m.ends_with('2') as u32;
            let valid = match (q, vd.arr, vn.arr) {
                (0, Arr::B8, Arr::H8) | (0, Arr::H4, Arr::S4) | (0, Arr::S2, Arr::D2) => true,
                (1, Arr::B16, Arr::H8) | (1, Arr::H8, Arr::S4) | (1, Arr::S4, Arr::D2) => true,
                _ => false,
            };
            if !valid {
                return Err(format!("invalid arrangements for `{m}`"));
            }
            let dst_bits = vd.arr.elem_bits();
            let sh = a.imm_in(1, dst_bits, "shift amount")?;
            let imm = (1u32 << (4 + vd.arr.size())) - sh;
            let base = if m.starts_with('r') { 0x0f00_8c00 } else { 0x0f00_8400 };
            w((q << 30) | base | (imm << 16) | (vn.n << 5) | vd.n)
        }
        "xtn" | "xtn2" | "sqxtun" | "sqxtun2" | "sqxtn" | "sqxtn2" | "uqxtn" | "uqxtn2" => {
            let vd = a.vreg_c()?;
            let vn = a.vreg()?;
            let q = m.ends_with('2') as u32;
            let valid = match (q, vd.arr, vn.arr) {
                (0, Arr::B8, Arr::H8) | (0, Arr::H4, Arr::S4) | (0, Arr::S2, Arr::D2) => true,
                (1, Arr::B16, Arr::H8) | (1, Arr::H8, Arr::S4) | (1, Arr::S4, Arr::D2) => true,
                _ => false,
            };
            if !valid {
                return Err(format!("invalid source/destination arrangements for `{m}`"));
            }
            let base = match m.trim_end_matches('2') {
                "xtn" => 0x0e21_2800,
                "sqxtun" => 0x2e21_2800,
                "sqxtn" => 0x0e21_4800,
                _ => 0x2e21_4800,
            };
            w((q << 30) | base | (vd.arr.size() << 22) | (vn.n << 5) | vd.n)
        }
        "umull" | "umull2" | "smull" | "smull2" | "umlal" | "umlal2" | "smlal" | "smlal2" => {
            let vd = a.vreg_c()?;
            let vn = a.vreg_c()?;
            let vm = a.vreg()?;
            same_arr2(vn, vm)?;
            let q = m.ends_with('2') as u32;
            let valid = match (q, vn.arr, vd.arr) {
                (0, Arr::B8, Arr::H8) | (0, Arr::H4, Arr::S4) | (0, Arr::S2, Arr::D2) => true,
                (1, Arr::B16, Arr::H8) | (1, Arr::H8, Arr::S4) | (1, Arr::S4, Arr::D2) => true,
                _ => false,
            };
            if !valid {
                return Err(format!("invalid arrangements for `{m}`"));
            }
            let u = m.starts_with('u') as u32;
            let base = if m.contains("mlal") { 0x0e20_8000 } else { 0x0e20_c000 };
            w((q << 30) | (u << 29) | base | (vn.arr.size() << 22) | (vm.n << 16) | (vn.n << 5) | vd.n)
        }
        "dup" => {
            if let Some(rd) = a.try_reg() {
                let (sz, d) = rd.fp()?;
                a.comma()?;
                let el = a.velem()?;
                if sz != el.esize {
                    return Err("scalar `dup` element size mismatch".to_string());
                }
                return w(0x5e00_0400 | (neon_imm5(el.esize, el.idx) << 16) | (el.n << 5) | d);
            }
            let vd = a.vreg_c()?;
            if !vd.arr.is_int_vec() {
                return Err("`dup` does not support `.1d`".to_string());
            }
            if let Some(el) = a.try_velem()? {
                if el.esize != vd.arr.size() {
                    return Err("`dup` element size does not match destination arrangement".to_string());
                }
                return w((vd.arr.q() << 30)
                    | 0x0e00_0400
                    | (neon_imm5(el.esize, el.idx) << 16)
                    | (el.n << 5)
                    | vd.n);
            }
            let rn = a.reg()?;
            let want64 = vd.arr.size() == 3;
            if !rn.is_gp() || rn.is64() != want64 {
                return Err("`dup` general-purpose register width does not match lane width".to_string());
            }
            let imm5 = 1u32 << vd.arr.size();
            w((vd.arr.q() << 30) | 0x0e00_0c00 | (imm5 << 16) | (rn.zr()? << 5) | vd.n)
        }
        "ins" => {
            let dst = a.velem()?;
            a.comma()?;
            if let Some(src) = a.try_velem()? {
                if src.esize != dst.esize {
                    return Err("`ins` element sizes do not match".to_string());
                }
                let imm5 = neon_imm5(dst.esize, dst.idx);
                let imm4 = src.idx << dst.esize;
                return w(0x6e00_0400 | (imm5 << 16) | (imm4 << 11) | (src.n << 5) | dst.n);
            }
            let rn = a.reg()?;
            let want64 = dst.esize == 3;
            if !rn.is_gp() || rn.is64() != want64 {
                return Err("`ins` general-purpose register width does not match lane width".to_string());
            }
            w(0x4e00_1c00 | (neon_imm5(dst.esize, dst.idx) << 16) | (rn.zr()? << 5) | dst.n)
        }
        "umov" | "smov" => {
            let rd = a.reg_c()?;
            let dst = rd.zr()?;
            let el = a.velem()?;
            if m == "umov" {
                let want64 = el.esize == 3;
                if rd.is64() != want64 {
                    return Err("`umov` destination width does not match element size".to_string());
                }
                let q = want64 as u32;
                w((q << 30) | 0x0e00_3c00 | (neon_imm5(el.esize, el.idx) << 16) | (el.n << 5) | dst)
            } else {
                if el.esize == 3 || (!rd.is64() && el.esize == 2) {
                    return Err("invalid element/register width combination for `smov`".to_string());
                }
                let q = rd.is64() as u32;
                w((q << 30) | 0x0e00_2c00 | (neon_imm5(el.esize, el.idx) << 16) | (el.n << 5) | dst)
            }
        }
        "mov" => {
            if let Some(vd) = a.try_vreg() {
                a.comma()?;
                let vn = a.vreg()?;
                let arr = same_arr2(vd, vn)?;
                if !arr.is_byte() {
                    return Err("vector `mov` requires `.8b` or `.16b`".to_string());
                }
                return w((arr.q() << 30) | 0x0ea0_1c00 | (vn.n << 16) | (vn.n << 5) | vd.n);
            }
            if let Some(dst) = a.try_velem()? {
                a.comma()?;
                if let Some(src) = a.try_velem()? {
                    if src.esize != dst.esize {
                        return Err("`mov` element sizes do not match".to_string());
                    }
                    let imm5 = neon_imm5(dst.esize, dst.idx);
                    let imm4 = src.idx << dst.esize;
                    return w(0x6e00_0400 | (imm5 << 16) | (imm4 << 11) | (src.n << 5) | dst.n);
                }
                let rn = a.reg()?;
                let want64 = dst.esize == 3;
                if !rn.is_gp() || rn.is64() != want64 {
                    return Err("`mov` register width does not match lane width".to_string());
                }
                return w(0x4e00_1c00 | (neon_imm5(dst.esize, dst.idx) << 16) | (rn.zr()? << 5) | dst.n);
            }
            // `mov w0, v1.s[0]` / `mov x0, v1.d[1]` / `mov s0, v1.s[2]`
            let rd = a.reg_c()?;
            let el = a.velem()?;
            if let RC::V(sz) = rd.c {
                if sz != el.esize {
                    return Err("scalar `mov` element size mismatch".to_string());
                }
                return w(0x5e00_0400 | (neon_imm5(el.esize, el.idx) << 16) | (el.n << 5) | rd.n);
            }
            let dst = rd.zr()?;
            let ok = (el.esize == 2 && !rd.is64()) || (el.esize == 3 && rd.is64());
            if !ok {
                return Err("`mov` to GPR requires `.s[i]` -> `wN` or `.d[i]` -> `xN` (use `umov`)".to_string());
            }
            let q = rd.is64() as u32;
            w((q << 30) | 0x0e00_3c00 | (neon_imm5(el.esize, el.idx) << 16) | (el.n << 5) | dst)
        }
        "ext" => {
            let vd = a.vreg_c()?;
            let vn = a.vreg_c()?;
            let vm = a.vreg_c()?;
            let arr = same_arr3(vd, vn, vm)?;
            if !arr.is_byte() {
                return Err("`ext` requires `.8b` or `.16b`".to_string());
            }
            let max = if arr == Arr::B16 { 15 } else { 7 };
            let imm = a.imm_in(0, max, "byte index")?;
            w((arr.q() << 30) | 0x2e00_0000 | (vm.n << 16) | (imm << 11) | (vn.n << 5) | vd.n)
        }
        "tbl" | "tbx" => {
            let vd = a.vreg_c()?;
            if !vd.arr.is_byte() {
                return Err(format!("`{m}` destination must be `.8b` or `.16b`"));
            }
            let (vt, tarr, count) = a.vreg_list()?;
            if tarr != Arr::B16 {
                return Err(format!("`{m}` table registers must be `.16b`"));
            }
            a.comma()?;
            let vm = a.vreg()?;
            if vm.arr != vd.arr {
                return Err(format!("`{m}` index arrangement must match destination"));
            }
            let op = (m == "tbx") as u32;
            w((vd.arr.q() << 30)
                | 0x0e00_0000
                | (vm.n << 16)
                | ((count - 1) << 13)
                | (op << 12)
                | (vt << 5)
                | vd.n)
        }
        "ld1" | "st1" | "ld1r" | "ld2" | "st2" | "ld3" | "st3" | "ld4" | "st4" => {
            neon_ldst_struct(m, a)
        }
        _ => Err(format!("unknown or unsupported NEON instruction `{m}`")),
    }
}
