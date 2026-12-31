//! x86-64 instruction encoder: integer subset in AT&T syntax with full ModRM/SIB/RIP
//! addressing, operand-size suffixes, and the encoding choices GNU as makes.

use crate::asm::{FixKind, Fixup};
use crate::expr::{Ctx, Expr, P, R};
use crate::lex::Tok;

/// Result of encoding one statement.
pub(crate) enum Out {
    Bytes(Vec<u8>, Vec<Fixup>),
    /// Stand-alone prefix statement (`lock`, `rep`).
    Prefix(Vec<u8>),
    /// A direct `jmp` / `jcc`, relaxed between rel8 and rel32 during layout.
    Jump { prefix: Vec<u8>, cc: Option<u8>, target: Expr },
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Cls {
    Gp,
    Seg,
    Rip,
}

#[derive(Clone, Copy, Debug)]
struct Reg {
    cls: Cls,
    num: u8,
    size: u8,
    /// `%ah`..`%bh`: unencodable together with a REX prefix.
    high: bool,
    /// `%spl`..`%dil`: need a REX prefix.
    rexreq: bool,
}

const R64: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15",
];
const R32: [&str; 16] = [
    "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "r8d", "r9d", "r10d", "r11d", "r12d",
    "r13d", "r14d", "r15d",
];
const R16: [&str; 16] = [
    "ax", "cx", "dx", "bx", "sp", "bp", "si", "di", "r8w", "r9w", "r10w", "r11w", "r12w", "r13w",
    "r14w", "r15w",
];
const R8: [&str; 16] = [
    "al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil", "r8b", "r9b", "r10b", "r11b", "r12b", "r13b",
    "r14b", "r15b",
];
const R8H: [&str; 4] = ["ah", "ch", "dh", "bh"];
const SEGS: [(&str, u8); 6] =
    [("es", 0x26), ("cs", 0x2e), ("ss", 0x36), ("ds", 0x3e), ("fs", 0x64), ("gs", 0x65)];

fn parse_reg(name: &str) -> Option<Reg> {
    let l = name.to_ascii_lowercase();
    let gp = |num: usize, size: u8| Reg {
        cls: Cls::Gp,
        num: num as u8,
        size,
        high: false,
        rexreq: size == 1 && (4..8).contains(&num),
    };
    if let Some(i) = R64.iter().position(|r| *r == l) {
        return Some(gp(i, 8));
    }
    if let Some(i) = R32.iter().position(|r| *r == l) {
        return Some(gp(i, 4));
    }
    if let Some(i) = R16.iter().position(|r| *r == l) {
        return Some(gp(i, 2));
    }
    if let Some(i) = R8.iter().position(|r| *r == l) {
        return Some(gp(i, 1));
    }
    if let Some(i) = R8H.iter().position(|r| *r == l) {
        return Some(Reg { cls: Cls::Gp, num: 4 + i as u8, size: 1, high: true, rexreq: false });
    }
    if l == "rip" {
        return Some(Reg { cls: Cls::Rip, num: 0, size: 8, high: false, rexreq: false });
    }
    if let Some(&(_, pfx)) = SEGS.iter().find(|s| s.0 == l) {
        return Some(Reg { cls: Cls::Seg, num: pfx, size: 2, high: false, rexreq: false });
    }
    None
}

pub(crate) fn is_reg(name: &str) -> bool {
    parse_reg(name).is_some()
}

#[derive(Clone, Debug)]
struct Mem {
    seg: Option<u8>,
    disp: Option<Expr>,
    base: Option<Reg>,
    index: Option<Reg>,
    scale: u8,
}

#[derive(Clone, Debug)]
enum Opd {
    Reg(Reg),
    Imm(Expr),
    Mem(Mem),
}

#[derive(Clone, Debug)]
struct Operand {
    o: Opd,
    /// Written with a leading `*` (indirect branch target).
    star: bool,
}

fn parse_reg_tok(p: &mut P) -> R<Reg> {
    let name = p.ident()?;
    parse_reg(name).ok_or_else(|| format!("unknown register `%{name}`"))
}

fn parse_mem(p: &mut P, cx: &mut dyn Ctx, seg: Option<u8>) -> R<Mem> {
    let paren_is_regs =
        |p: &P| p.is_p("(") && matches!(p.peek_at(1), Some(Tok::P("%")) | Some(Tok::P(",")));
    let mut m = Mem { seg, disp: None, base: None, index: None, scale: 1 };
    if !paren_is_regs(p) {
        m.disp = Some(p.expr(cx)?);
    }
    if paren_is_regs(p) {
        p.i += 1;
        if p.eat("%") {
            m.base = Some(parse_reg_tok(p)?);
        }
        if p.eat(",") {
            let check_scale = |s: i64| -> R<u8> {
                if !matches!(s, 1 | 2 | 4 | 8) {
                    Err(format!("scale factor must be 1, 2, 4 or 8, not {s}"))
                } else {
                    Ok(s as u8)
                }
            };
            if p.eat("%") {
                m.index = Some(parse_reg_tok(p)?);
                if p.eat(",") && !p.is_p(")") {
                    m.scale = check_scale(p.const_expr(cx)?)?;
                }
            } else {
                // Base-less / index-less SIB scale form: `disp(,1)` or `(%rax,1)`.
                m.scale = check_scale(p.const_expr(cx)?)?;
            }
        }
        p.expect(")")?;
    }
    // GNU as drops an override naming the segment the address uses anyway: %ss for a
    // %rsp / %rbp base, %ds otherwise.
    let stack = m.base.as_ref().is_some_and(|b| b.cls == Cls::Gp && matches!(b.num, 4 | 5));
    if m.seg == Some(if stack { 0x36 } else { 0x3e }) {
        m.seg = None;
    }
    Ok(m)
}

fn parse_operand(p: &mut P, cx: &mut dyn Ctx) -> R<Operand> {
    let star = p.eat("*");
    let o = if p.eat("$") {
        Opd::Imm(p.expr(cx)?)
    } else if p.eat("%") {
        let r = parse_reg_tok(p)?;
        if r.cls == Cls::Seg && p.eat(":") {
            Opd::Mem(parse_mem(p, cx, Some(r.num))?)
        } else {
            Opd::Reg(r)
        }
    } else {
        Opd::Mem(parse_mem(p, cx, None)?)
    };
    Ok(Operand { o, star })
}

/// Condition-code suffixes shared by `jcc`, `setcc` and `cmovcc`.
const CC: &[(&str, u8)] = &[
    ("o", 0),
    ("no", 1),
    ("b", 2),
    ("c", 2),
    ("nae", 2),
    ("ae", 3),
    ("nb", 3),
    ("nc", 3),
    ("e", 4),
    ("z", 4),
    ("ne", 5),
    ("nz", 5),
    ("be", 6),
    ("na", 6),
    ("a", 7),
    ("nbe", 7),
    ("s", 8),
    ("ns", 9),
    ("p", 10),
    ("pe", 10),
    ("np", 11),
    ("po", 11),
    ("l", 12),
    ("nge", 12),
    ("ge", 13),
    ("nl", 13),
    ("le", 14),
    ("ng", 14),
    ("g", 15),
    ("nle", 15),
];

fn cc(s: &str) -> Option<u8> {
    CC.iter().find(|c| c.0 == s).map(|c| c.1)
}

/// Instruction classes; the table below maps mnemonics onto them.
#[derive(Clone, Copy)]
enum K {
    /// No operands, fixed bytes.
    Fixed(&'static [u8]),
    /// Instruction prefix (`lock`, `rep`, ...).
    Prefix(u8),
    /// `add`-style binary operation with /digit `n`.
    Alu(u8),
    Test,
    Mov,
    Movabs,
    /// Zero/sign extension: second opcode byte for an 8-bit source, source size, dest size
    /// (0 = infer from operands).
    MovX(u8, u8, u8),
    Movslq,
    Lea,
    /// `F6/F7 /digit` group (not, neg, mul, imul, div, idiv).
    Unary(u8),
    /// `FE/FF /digit` (inc, dec).
    IncDec(u8),
    Imul,
    /// Shift/rotate group with /digit.
    Shift(u8),
    /// Double-precision shift (`shld` / `shrd`): second opcode byte of the immediate form.
    ShiftD(u8),
    Push,
    Pop,
    Call,
    Jmp,
    Jcc(u8),
    Ret,
    Setcc(u8),
    Cmov(u8),
    Xchg,
    /// `0F op` (byte form; +1 for wider operands) with the source register in ModRM.reg.
    RegRm(u8),
    /// `[F3] 0F op /r` with destination register in ModRM.reg.
    RmReg(u8, Option<u8>),
    /// Memory-only operand: opcode bytes, /digit, REX.W.
    MemOnly(&'static [u8], u8, bool),
    /// Bit test group with /digit for the immediate form.
    Bt(u8),
    Bswap,
    Int,
    /// `nop` with an optional r/m operand.
    Nop,
    /// rel8-only branches (`jrcxz`, `loop`).
    Short(u8),
}

const TABLE: &[(&str, K)] = &[
    ("add", K::Alu(0)),
    ("or", K::Alu(1)),
    ("adc", K::Alu(2)),
    ("sbb", K::Alu(3)),
    ("and", K::Alu(4)),
    ("sub", K::Alu(5)),
    ("xor", K::Alu(6)),
    ("cmp", K::Alu(7)),
    ("test", K::Test),
    ("mov", K::Mov),
    ("movabs", K::Movabs),
    ("movzb", K::MovX(0xb6, 1, 0)),
    ("movzw", K::MovX(0xb6, 2, 0)),
    ("movzbw", K::MovX(0xb6, 1, 2)),
    ("movzbl", K::MovX(0xb6, 1, 4)),
    ("movzbq", K::MovX(0xb6, 1, 8)),
    ("movzwl", K::MovX(0xb6, 2, 4)),
    ("movzwq", K::MovX(0xb6, 2, 8)),
    ("movsbw", K::MovX(0xbe, 1, 2)),
    ("movsbl", K::MovX(0xbe, 1, 4)),
    ("movsbq", K::MovX(0xbe, 1, 8)),
    ("movswl", K::MovX(0xbe, 2, 4)),
    ("movswq", K::MovX(0xbe, 2, 8)),
    ("movzx", K::MovX(0xb6, 0, 0)),
    ("movsx", K::MovX(0xbe, 0, 0)),
    ("movslq", K::Movslq),
    ("movsxd", K::Movslq),
    ("lea", K::Lea),
    ("not", K::Unary(2)),
    ("neg", K::Unary(3)),
    ("mul", K::Unary(4)),
    ("imul", K::Imul),
    ("div", K::Unary(6)),
    ("idiv", K::Unary(7)),
    ("inc", K::IncDec(0)),
    ("dec", K::IncDec(1)),
    ("rol", K::Shift(0)),
    ("ror", K::Shift(1)),
    ("rcl", K::Shift(2)),
    ("rcr", K::Shift(3)),
    ("shl", K::Shift(4)),
    ("sal", K::Shift(4)),
    ("shr", K::Shift(5)),
    ("sar", K::Shift(7)),
    ("shld", K::ShiftD(0xa4)),
    ("shrd", K::ShiftD(0xac)),
    ("push", K::Push),
    ("pop", K::Pop),
    ("call", K::Call),
    ("jmp", K::Jmp),
    ("ret", K::Ret),
    ("xchg", K::Xchg),
    ("cmpxchg", K::RegRm(0xb0)),
    ("xadd", K::RegRm(0xc0)),
    ("cmpxchg8b", K::MemOnly(&[0x0f, 0xc7], 1, false)),
    ("cmpxchg16b", K::MemOnly(&[0x0f, 0xc7], 1, true)),
    ("clflush", K::MemOnly(&[0x0f, 0xae], 7, false)),
    ("prefetchnta", K::MemOnly(&[0x0f, 0x18], 0, false)),
    ("prefetcht0", K::MemOnly(&[0x0f, 0x18], 1, false)),
    ("prefetcht1", K::MemOnly(&[0x0f, 0x18], 2, false)),
    ("prefetcht2", K::MemOnly(&[0x0f, 0x18], 3, false)),
    ("bsf", K::RmReg(0xbc, None)),
    ("bsr", K::RmReg(0xbd, None)),
    ("popcnt", K::RmReg(0xb8, Some(0xf3))),
    ("tzcnt", K::RmReg(0xbc, Some(0xf3))),
    ("lzcnt", K::RmReg(0xbd, Some(0xf3))),
    ("bt", K::Bt(4)),
    ("bts", K::Bt(5)),
    ("btr", K::Bt(6)),
    ("btc", K::Bt(7)),
    ("bswap", K::Bswap),
    ("int", K::Int),
    ("nop", K::Nop),
    ("jrcxz", K::Short(0xe3)),
    ("loop", K::Short(0xe2)),
    ("loope", K::Short(0xe1)),
    ("loopne", K::Short(0xe0)),
    ("lock", K::Prefix(0xf0)),
    ("rep", K::Prefix(0xf3)),
    ("repe", K::Prefix(0xf3)),
    ("repz", K::Prefix(0xf3)),
    ("repne", K::Prefix(0xf2)),
    ("repnz", K::Prefix(0xf2)),
    ("rdtsc", K::Fixed(&[0x0f, 0x31])),
    ("rdtscp", K::Fixed(&[0x0f, 0x01, 0xf9])),
    ("rdpmc", K::Fixed(&[0x0f, 0x33])),
    ("cpuid", K::Fixed(&[0x0f, 0xa2])),
    ("xgetbv", K::Fixed(&[0x0f, 0x01, 0xd0])),
    ("pause", K::Fixed(&[0xf3, 0x90])),
    ("mfence", K::Fixed(&[0x0f, 0xae, 0xf0])),
    ("lfence", K::Fixed(&[0x0f, 0xae, 0xe8])),
    ("sfence", K::Fixed(&[0x0f, 0xae, 0xf8])),
    ("syscall", K::Fixed(&[0x0f, 0x05])),
    ("ud2", K::Fixed(&[0x0f, 0x0b])),
    ("hlt", K::Fixed(&[0xf4])),
    ("ud2a", K::Fixed(&[0x0f, 0x0b])),
    ("ud2b", K::Fixed(&[0x0f, 0xb9])),
    ("cli", K::Fixed(&[0xfa])),
    ("sti", K::Fixed(&[0xfb])),
    ("leaveq", K::Fixed(&[0xc9])),
    ("iretq", K::Fixed(&[0x48, 0xcf])),
    ("lretq", K::Fixed(&[0x48, 0xcb])),
    ("sysretq", K::Fixed(&[0x48, 0x0f, 0x07])),
    ("swapgs", K::Fixed(&[0x0f, 0x01, 0xf8])),
    ("rdmsr", K::Fixed(&[0x0f, 0x32])),
    ("wrmsr", K::Fixed(&[0x0f, 0x30])),
    ("wait", K::Fixed(&[0x9b])),
    ("fwait", K::Fixed(&[0x9b])),
    ("xlat", K::Fixed(&[0xd7])),
    ("xlatb", K::Fixed(&[0xd7])),
    ("int3", K::Fixed(&[0xcc])),
    ("leave", K::Fixed(&[0xc9])),
    ("endbr64", K::Fixed(&[0xf3, 0x0f, 0x1e, 0xfa])),
    ("cbtw", K::Fixed(&[0x66, 0x98])),
    ("cbw", K::Fixed(&[0x66, 0x98])),
    ("cwtl", K::Fixed(&[0x98])),
    ("cwde", K::Fixed(&[0x98])),
    ("cltq", K::Fixed(&[0x48, 0x98])),
    ("cdqe", K::Fixed(&[0x48, 0x98])),
    ("cwtd", K::Fixed(&[0x66, 0x99])),
    ("cwd", K::Fixed(&[0x66, 0x99])),
    ("cltd", K::Fixed(&[0x99])),
    ("cdq", K::Fixed(&[0x99])),
    ("cqto", K::Fixed(&[0x48, 0x99])),
    ("cqo", K::Fixed(&[0x48, 0x99])),
    ("clc", K::Fixed(&[0xf8])),
    ("stc", K::Fixed(&[0xf9])),
    ("cmc", K::Fixed(&[0xf5])),
    ("cld", K::Fixed(&[0xfc])),
    ("std", K::Fixed(&[0xfd])),
    ("sahf", K::Fixed(&[0x9e])),
    ("lahf", K::Fixed(&[0x9f])),
    ("pushfq", K::Fixed(&[0x9c])),
    ("popfq", K::Fixed(&[0x9d])),
    ("pushf", K::Fixed(&[0x9c])),
    ("popf", K::Fixed(&[0x9d])),
    ("movsb", K::Fixed(&[0xa4])),
    ("movsw", K::Fixed(&[0x66, 0xa5])),
    ("movsl", K::Fixed(&[0xa5])),
    ("movsq", K::Fixed(&[0x48, 0xa5])),
    ("stosb", K::Fixed(&[0xaa])),
    ("stosw", K::Fixed(&[0x66, 0xab])),
    ("stosl", K::Fixed(&[0xab])),
    ("stosq", K::Fixed(&[0x48, 0xab])),
    ("lodsb", K::Fixed(&[0xac])),
    ("lodsw", K::Fixed(&[0x66, 0xad])),
    ("lodsl", K::Fixed(&[0xad])),
    ("lodsq", K::Fixed(&[0x48, 0xad])),
    ("scasb", K::Fixed(&[0xae])),
    ("scasw", K::Fixed(&[0x66, 0xaf])),
    ("scasl", K::Fixed(&[0xaf])),
    ("scasq", K::Fixed(&[0x48, 0xaf])),
    ("cmpsb", K::Fixed(&[0xa6])),
    ("cmpsw", K::Fixed(&[0x66, 0xa7])),
    ("cmpsl", K::Fixed(&[0xa7])),
    ("cmpsq", K::Fixed(&[0x48, 0xa7])),
];

fn exact(m: &str) -> Option<K> {
    if let Some(e) = TABLE.iter().find(|e| e.0 == m) {
        return Some(e.1);
    }
    if let Some(c) = m.strip_prefix("cmov").and_then(cc) {
        return Some(K::Cmov(c));
    }
    if let Some(c) = m.strip_prefix("set").and_then(cc) {
        return Some(K::Setcc(c));
    }
    if let Some(c) = m.strip_prefix('j').and_then(cc) {
        return Some(K::Jcc(c));
    }
    None
}

/// Resolve a mnemonic, peeling an AT&T operand-size suffix when the bare name is unknown.
fn resolve(m: &str) -> Option<(K, Option<u8>)> {
    if let Some(k) = exact(m) {
        return Some((k, None));
    }
    let size = match m.as_bytes().last()? {
        b'b' => 1,
        b'w' => 2,
        b'l' => 4,
        b'q' => 8,
        _ => return None,
    };
    let k = exact(&m[..m.len() - 1])?;
    let ok = match k {
        K::Fixed(_) | K::Prefix(_) | K::Jcc(_) | K::Short(_) | K::MemOnly(..) | K::Int => false,
        K::Setcc(_) => size == 1,
        K::MovX(_, s, d) => s == 0 && d == 0,
        K::Movslq => false,
        _ => true,
    };
    ok.then_some((k, Some(size)))
}

fn fits_i8(v: i64) -> bool {
    i8::try_from(v).is_ok()
}

fn fits_i32(v: i64) -> bool {
    i32::try_from(v).is_ok()
}

/// Sign-extend a constant from the operand size the way GNU as does before choosing an
/// immediate width (so `$0xffffffff` with a 32-bit operand is -1).
fn normalize(v: i64, size: u8) -> i64 {
    match size {
        1 if (-0x80..=0xff).contains(&v) => v as i8 as i64,
        2 if (-0x8000..=0xffff).contains(&v) => v as i16 as i64,
        4 if (-0x8000_0000..=0xffff_ffff).contains(&v) => v as i32 as i64,
        _ => v,
    }
}

/// Instruction under construction. Prefixes are emitted in GNU as order:
/// segment, address size, operand size, rep / mandatory, lock, REX.
#[derive(Default)]
struct Enc {
    seg: Option<u8>,
    addr32: bool,
    data16: bool,
    rep: Option<u8>,
    lock: bool,
    rex: u8,
    rex_force: bool,
    high8: bool,
    op: Vec<u8>,
    tail: Vec<u8>,
    fix: Vec<Fixup>,
    /// Marker relocations that apply to the instruction as a whole (offset 0).
    insn_fix: Vec<Fixup>,
    modrm_reg: u8,
}

const REX_W: u8 = 8;
const REX_R: u8 = 4;
const REX_X: u8 = 2;
const REX_B: u8 = 1;

impl Enc {
    fn opsize(&mut self, size: u8, default64: bool) {
        match size {
            2 => self.data16 = true,
            8 if !default64 => self.rex |= REX_W,
            _ => {}
        }
    }

    fn use_reg(&mut self, r: &Reg) {
        self.rex_force |= r.rexreq;
        self.high8 |= r.high;
    }

    /// Opcode with a register in its low three bits.
    fn op_reg(&mut self, base: u8, r: &Reg) {
        self.use_reg(r);
        if r.num >= 8 {
            self.rex |= REX_B;
        }
        self.op.push(base + (r.num & 7));
    }

    fn modrm_r(&mut self, reg: &Reg, rm: &Opd, cx: &dyn Ctx) -> R<()> {
        if reg.cls != Cls::Gp {
            return Err("general-purpose register expected".to_string());
        }
        self.use_reg(reg);
        self.modrm_x(reg.num, rm, cx)
    }

    fn modrm_x(&mut self, reg: u8, rm: &Opd, cx: &dyn Ctx) -> R<()> {
        if reg >= 8 {
            self.rex |= REX_R;
        }
        self.modrm_reg = reg & 7;
        match rm {
            Opd::Reg(r) => {
                if r.cls != Cls::Gp {
                    return Err("general-purpose register expected".to_string());
                }
                self.use_reg(r);
                if r.num >= 8 {
                    self.rex |= REX_B;
                }
                self.tail.push(0xc0 | ((reg & 7) << 3) | (r.num & 7));
                Ok(())
            }
            Opd::Mem(m) => self.mem(reg & 7, m, cx),
            Opd::Imm(_) => Err("register or memory operand expected".to_string()),
        }
    }

    fn disp32(&mut self, e: Option<&Expr>, rip: bool, cx: &dyn Ctx) -> R<()> {
        let off = self.tail.len();
        self.tail.extend_from_slice(&[0; 4]);
        let Some(e) = e else { return Ok(()) };
        let spec = e.spec();
        if spec.is_none()
            && let Some(v) = cx.const_eval(e)
        {
            if !fits_i32(v) {
                return Err(format!("displacement {v:#x} does not fit in 32 bits"));
            }
            self.tail[off..off + 4].copy_from_slice(&(v as i32).to_le_bytes());
            return Ok(());
        }
        let reloc = |rtype| FixKind::Reloc { rtype, adj: 0, adjust: false };
        let kind = match (rip, spec) {
            (true, None) => FixKind::X86Pc { size: 4, adj: 0, plt: false, any_binding: false },
            (true, Some("PLT")) => FixKind::X86Pc { size: 4, adj: 0, plt: true, any_binding: false },
            (true, Some("GOTPCREL")) => reloc(9),
            (true, Some("GOTTPOFF")) => reloc(22),
            (true, Some("TLSGD")) => reloc(19),
            (true, Some("TLSLD")) => reloc(20),
            (true, Some("TLSDESC")) => reloc(34),
            (false, None) => FixKind::Abs { size: 4, signed32: true },
            (false, Some("TPOFF")) => reloc(23),
            (false, Some("DTPOFF")) => reloc(21),
            (_, Some(s)) => return Err(format!("relocation specifier `@{s}` is not supported here")),
        };
        self.fix.push(Fixup { off, kind, expr: e.clone() });
        Ok(())
    }

    fn mem(&mut self, regf: u8, m: &Mem, cx: &dyn Ctx) -> R<()> {
        if let Some(s) = m.seg {
            self.seg = Some(s);
        }
        if let Some(b) = &m.base
            && b.cls == Cls::Rip
        {
            if m.index.is_some() {
                return Err("%rip-relative addressing cannot use an index register".to_string());
            }
            self.tail.push((regf << 3) | 5);
            return self.disp32(m.disp.as_ref(), true, cx);
        }
        for r in m.base.iter().chain(m.index.iter()) {
            match (r.cls, r.size) {
                (Cls::Gp, 8) => {}
                (Cls::Gp, 4) => self.addr32 = true,
                _ => return Err("invalid base or index register".to_string()),
            }
        }
        if let (Some(b), Some(i)) = (&m.base, &m.index)
            && b.size != i.size
        {
            return Err("base and index registers differ in size".to_string());
        }
        if m.index.is_some_and(|i| i.num == 4) {
            return Err("%rsp cannot be an index register".to_string());
        }
        if let Some(b) = &m.base
            && b.num >= 8
        {
            self.rex |= REX_B;
        }
        if let Some(i) = &m.index
            && i.num >= 8
        {
            self.rex |= REX_X;
        }
        let scale = if m.index.is_none() {
            0u8
        } else {
            match m.scale {
                1 => 0,
                2 => 1,
                4 => 2,
                _ => 3,
            }
        };
        let Some(base) = &m.base else {
            // No base: SIB with base=101 and a mandatory disp32.
            self.tail.push((regf << 3) | 4);
            let ix = m.index.map_or(4, |i| i.num & 7);
            self.tail.push((scale << 6) | (ix << 3) | 5);
            return self.disp32(m.disp.as_ref(), false, cx);
        };
        let konst = match &m.disp {
            None => Some(0),
            // `call *sym@TLSCALL(%rax)`: no displacement, just a marker relocation.
            Some(e) if e.spec() == Some("TLSCALL") => {
                self.insn_fix.push(Fixup {
                    off: 0,
                    kind: FixKind::Reloc { rtype: 35, adj: 0, adjust: false },
                    expr: e.clone(),
                });
                Some(0)
            }
            Some(e) if e.spec().is_none() => cx.const_eval(e),
            Some(_) => None,
        };
        let need_sib = m.index.is_some() || base.num & 7 == 4;
        let rm = if need_sib { 4 } else { base.num & 7 };
        let mode = match konst {
            Some(0) if base.num & 7 != 5 => 0u8,
            Some(v) if fits_i8(v) => 1,
            _ => 2,
        };
        self.tail.push((mode << 6) | (regf << 3) | rm);
        if need_sib {
            let ix = m.index.map_or(4, |i| i.num & 7);
            self.tail.push((scale << 6) | (ix << 3) | (base.num & 7));
        }
        match mode {
            0 => Ok(()),
            1 => {
                self.tail.push(konst.unwrap_or(0) as u8);
                Ok(())
            }
            _ => self.disp32(m.disp.as_ref(), false, cx),
        }
    }

    /// Immediate of `size` bytes; `sext` means a 4-byte field sign-extended to 64 bits.
    fn imm(&mut self, e: &Expr, size: u8, sext: bool, cx: &dyn Ctx) -> R<()> {
        let spec = e.spec();
        if spec.is_none()
            && let Some(v) = cx.const_eval(e)
        {
            let ok = match size {
                1 => (-0x80..=0xff).contains(&v),
                2 => (-0x8000..=0xffff).contains(&v),
                4 if sext => fits_i32(v),
                4 => (-0x8000_0000..=0xffff_ffff).contains(&v),
                _ => true,
            };
            if !ok {
                return Err(format!("immediate {v:#x} out of range for a {size}-byte operand"));
            }
            self.tail.extend_from_slice(&v.to_le_bytes()[..size as usize]);
            return Ok(());
        }
        let kind = match spec {
            None => FixKind::Abs { size, signed32: sext },
            Some("TPOFF") if size == 4 => FixKind::Reloc { rtype: 23, adj: 0, adjust: false },
            Some("DTPOFF") if size == 4 => FixKind::Reloc { rtype: 21, adj: 0, adjust: false },
            Some(s) => return Err(format!("relocation specifier `@{s}` is not supported here")),
        };
        let off = self.tail.len();
        self.tail.resize(off + size as usize, 0);
        self.fix.push(Fixup { off, kind, expr: e.clone() });
        Ok(())
    }

    fn finish(mut self) -> R<Out> {
        if self.high8 && (self.rex != 0 || self.rex_force) {
            return Err("%ah, %bh, %ch, %dh cannot be used with an operand that needs REX".to_string());
        }
        let mut out = Vec::with_capacity(16);
        out.extend(self.seg);
        if self.addr32 {
            out.push(0x67);
        }
        if self.data16 {
            out.push(0x66);
        }
        out.extend(self.rep);
        if self.lock {
            out.push(0xf0);
        }
        if self.rex != 0 || self.rex_force {
            out.push(0x40 | self.rex);
        }
        out.extend_from_slice(&self.op);
        let tail_start = out.len();
        out.extend_from_slice(&self.tail);
        let total = out.len() as i64;
        // "mov mem, reg", "test reg, mem", "binop mem, reg", indirect call/jmp and pushq
        // may be relaxed by the linker: GNU as marks them with (REX_)GOTPCRELX.
        let relaxable = !self.data16
            && self.op.len() == 1
            && (matches!(self.op[0], 0x8b | 0x85)
                || self.op[0] & !0x38 == 0x03
                || (self.op[0] == 0xff && matches!(self.modrm_reg, 2 | 4 | 6)));
        for f in &mut self.fix {
            f.off += tail_start;
            let adj = f.off as i64 - total;
            match &mut f.kind {
                FixKind::X86Pc { adj: a, .. } => *a = adj,
                FixKind::Reloc { rtype, adj: a, .. } if matches!(*rtype, 9 | 19 | 20 | 22 | 34) => {
                    *a = adj;
                    if *rtype == 9 && relaxable {
                        *rtype = if self.rex != 0 { 42 } else { 41 };
                    }
                }
                _ => {}
            }
        }
        self.fix.append(&mut self.insn_fix);
        Ok(Out::Bytes(out, self.fix))
    }
}

/// Operand size from the suffix and/or the general-purpose register operands.
fn size_of(sfx: Option<u8>, regs: &[&Opd]) -> R<u8> {
    let mut size = sfx;
    for o in regs {
        if let Opd::Reg(r) = o {
            if r.cls != Cls::Gp {
                return Err("general-purpose register expected".to_string());
            }
            match size {
                None => size = Some(r.size),
                Some(s) if s != r.size => {
                    return Err("operand size mismatch between suffix and registers".to_string());
                }
                _ => {}
            }
        }
    }
    size.ok_or_else(|| "ambiguous operand size (add a b/w/l/q suffix)".to_string())
}

fn is_acc(o: &Opd) -> bool {
    matches!(o, Opd::Reg(r) if r.cls == Cls::Gp && r.num == 0 && !r.high)
}

fn wide(size: u8) -> u8 {
    (size > 1) as u8
}

fn not_byte(size: u8, m: &str) -> R<()> {
    if size == 1 { Err(format!("`{m}` has no byte form")) } else { Ok(()) }
}

/// Target expression of a direct branch operand (`label`, not `*...`).
fn direct_target(o: &Operand) -> Option<&Expr> {
    match &o.o {
        Opd::Mem(Mem { seg: None, disp: Some(e), base: None, index: None, .. }) if !o.star => Some(e),
        _ => None,
    }
}

pub(crate) fn encode(mn: &str, p: &mut P, cx: &mut dyn Ctx) -> R<Out> {
    let mut e = Enc::default();
    let mut prefix_bytes = Vec::new();
    let mut m = mn.to_string();
    // Leading prefixes: `lock cmpxchg ...`, `rep movsb`. A lone prefix is a statement too.
    let (k, sfx) = loop {
        let Some((k, sfx)) = resolve(&m) else {
            return Err(format!("unknown or unsupported instruction `{m}`"));
        };
        let K::Prefix(b) = k else { break (k, sfx) };
        prefix_bytes.push(b);
        match b {
            0xf0 => e.lock = true,
            _ => e.rep = Some(b),
        }
        if p.at_end() {
            return Ok(Out::Prefix(prefix_bytes));
        }
        m = p.ident()?.to_ascii_lowercase();
    };
    let m = m.as_str();

    let mut ops: Vec<Operand> = Vec::new();
    if !p.at_end() {
        loop {
            ops.push(parse_operand(p, cx)?);
            if !p.eat(",") {
                break;
            }
        }
    }
    p.end()?;
    let n = ops.len();
    let bad = || Err(format!("invalid operands for `{m}`"));
    let arity = |want: std::ops::RangeInclusive<usize>| -> R<()> {
        if want.contains(&n) { Ok(()) } else { Err(format!("wrong number of operands for `{m}`")) }
    };
    if !matches!(k, K::Call | K::Jmp) && ops.iter().any(|o| o.star) {
        return Err("`*` is only valid on indirect call/jmp operands".to_string());
    }
    let cxr: &dyn Ctx = cx;
    let konst = |x: &Expr| if x.spec().is_some() { None } else { cxr.const_eval(x) };

    // `movsb` and `movsw` with two operands are sign-extending moves (`movsb{w,l,q}`,
    // `movsw{l,q}` with destination size inferred from the register), whereas with zero
    // operands they are the string move instructions in `TABLE`.
    let k = match (m, n, e.rep) {
        ("movsb", 2, None) => K::MovX(0xbe, 1, 0),
        ("movsw", 2, None) => K::MovX(0xbe, 2, 0),
        _ => k,
    };

    match k {
        K::Prefix(_) => unreachable!("prefixes are consumed above"),
        K::Fixed(bytes) => {
            arity(0..=0)?;
            // Keep the operand-size prefix in its canonical slot (`rep stosw` is 66 F3 AB).
            match bytes {
                [0x66, rest @ ..] if !rest.is_empty() => {
                    e.data16 = true;
                    e.op.extend_from_slice(rest);
                }
                _ => e.op.extend_from_slice(bytes),
            }
        }
        K::Alu(digit) => {
            arity(2..=2)?;
            let (src, dst) = (&ops[0].o, &ops[1].o);
            let size = size_of(sfx, &[dst, src])?;
            e.opsize(size, false);
            match (src, dst) {
                (Opd::Imm(x), Opd::Reg(_) | Opd::Mem(_)) => {
                    let c = konst(x).map(|v| normalize(v, size));
                    if size == 1 {
                        if is_acc(dst) {
                            e.op.push(0x04 + 8 * digit);
                        } else {
                            e.op.push(0x80);
                            e.modrm_x(digit, dst, cxr)?;
                        }
                        e.imm(x, 1, false, cxr)?;
                    } else if let Some(v) = c.filter(|v| fits_i8(*v)) {
                        e.op.push(0x83);
                        e.modrm_x(digit, dst, cxr)?;
                        e.tail.push(v as u8);
                    } else {
                        if is_acc(dst) {
                            e.op.push(0x05 + 8 * digit);
                        } else {
                            e.op.push(0x81);
                            e.modrm_x(digit, dst, cxr)?;
                        }
                        e.imm(x, size.min(4), size == 8, cxr)?;
                    }
                }
                (Opd::Reg(r), Opd::Reg(_) | Opd::Mem(_)) => {
                    e.op.push(8 * digit + wide(size));
                    e.modrm_r(r, dst, cxr)?;
                }
                (Opd::Mem(_), Opd::Reg(r)) => {
                    e.op.push(8 * digit + 2 + wide(size));
                    e.modrm_r(r, src, cxr)?;
                }
                _ => return bad(),
            }
        }
        K::Test => {
            arity(2..=2)?;
            let (src, dst) = (&ops[0].o, &ops[1].o);
            let size = size_of(sfx, &[dst, src])?;
            e.opsize(size, false);
            match (src, dst) {
                (Opd::Imm(x), Opd::Reg(_) | Opd::Mem(_)) => {
                    if is_acc(dst) {
                        e.op.push(0xa8 + wide(size));
                    } else {
                        e.op.push(0xf6 + wide(size));
                        e.modrm_x(0, dst, cxr)?;
                    }
                    e.imm(x, size.min(4), size == 8, cxr)?;
                }
                (Opd::Reg(r), Opd::Reg(_) | Opd::Mem(_)) => {
                    e.op.push(0x84 + wide(size));
                    e.modrm_r(r, dst, cxr)?;
                }
                (Opd::Mem(_), Opd::Reg(r)) => {
                    e.op.push(0x84 + wide(size));
                    e.modrm_r(r, src, cxr)?;
                }
                _ => return bad(),
            }
        }
        K::Mov if ops.iter().any(|o| matches!(&o.o, Opd::Reg(r) if r.cls == Cls::Seg)) => {
            // `mov %seg, r/m` (8C /r) and `mov r/m, %seg` (8E /r).
            arity(2..=2)?;
            let (src, dst) = (&ops[0].o, &ops[1].o);
            let (op, seg, other) = match (src, dst) {
                (Opd::Reg(s), o) if s.cls == Cls::Seg => (0x8c, s, o),
                (o, Opd::Reg(s)) => (0x8e, s, o),
                _ => return bad(),
            };
            match other {
                Opd::Reg(r) if r.cls == Cls::Gp && r.size != 1 => {
                    if sfx.is_some_and(|s| s != r.size) {
                        return bad();
                    }
                    // Only a 16-bit destination register needs the operand-size prefix.
                    e.data16 = op == 0x8c && r.size == 2;
                }
                Opd::Mem(_) if sfx.is_none_or(|s| s == 2) => {}
                _ => return bad(),
            }
            let digit = SEGS.iter().position(|x| x.1 == seg.num).expect("segment register") as u8;
            e.op.push(op);
            e.modrm_x(digit, other, cxr)?;
        }
        K::Mov => {
            arity(2..=2)?;
            let (src, dst) = (&ops[0].o, &ops[1].o);
            let size = size_of(sfx, &[dst, src])?;
            e.opsize(size, false);
            match (src, dst) {
                (Opd::Imm(x), Opd::Reg(r)) => match size {
                    1 => {
                        e.op_reg(0xb0, r);
                        e.imm(x, 1, false, cxr)?;
                    }
                    2 | 4 => {
                        e.op_reg(0xb8, r);
                        e.imm(x, size, false, cxr)?;
                    }
                    _ => {
                        if konst(x).is_some_and(|v| !fits_i32(v)) {
                            e.op_reg(0xb8, r);
                            e.imm(x, 8, false, cxr)?;
                        } else {
                            e.op.push(0xc7);
                            e.modrm_x(0, dst, cxr)?;
                            e.imm(x, 4, true, cxr)?;
                        }
                    }
                },
                (Opd::Imm(x), Opd::Mem(_)) => {
                    e.op.push(0xc6 + wide(size));
                    e.modrm_x(0, dst, cxr)?;
                    e.imm(x, size.min(4), size == 8, cxr)?;
                }
                (Opd::Reg(r), Opd::Reg(_) | Opd::Mem(_)) => {
                    e.op.push(0x88 + wide(size));
                    e.modrm_r(r, dst, cxr)?;
                }
                (Opd::Mem(_), Opd::Reg(r)) => {
                    e.op.push(0x8a + wide(size));
                    e.modrm_r(r, src, cxr)?;
                }
                _ => return bad(),
            }
        }
        K::Movabs => {
            arity(2..=2)?;
            match (&ops[0].o, &ops[1].o) {
                (Opd::Imm(x), Opd::Reg(r)) => {
                    if r.size != 8 || r.cls != Cls::Gp || sfx.is_some_and(|s| s != 8) {
                        return Err("`movabs` needs a 64-bit destination register".to_string());
                    }
                    e.rex |= REX_W;
                    e.op_reg(0xb8, r);
                    e.imm(x, 8, false, cxr)?;
                }
                // Accumulator <-> 64-bit absolute address (A0..A3).
                (mem @ Opd::Mem(_), acc @ Opd::Reg(r)) | (acc @ Opd::Reg(r), mem @ Opd::Mem(_))
                    if is_acc(acc) =>
                {
                    let Opd::Mem(Mem { seg, disp: Some(addr), base: None, index: None, .. }) = mem
                    else {
                        return bad();
                    };
                    if sfx.is_some_and(|s| s != r.size) {
                        return bad();
                    }
                    e.seg = *seg;
                    e.opsize(r.size, false);
                    let store = matches!(&ops[0].o, Opd::Reg(_)) as u8;
                    e.op.push(0xa0 + 2 * store + wide(r.size));
                    e.imm(addr, 8, false, cxr)?;
                }
                _ => return bad(),
            }
        }
        K::MovX(op2, ssz, dsz) => {
            arity(2..=2)?;
            let (src, Opd::Reg(dst)) = (&ops[0].o, &ops[1].o) else { return bad() };
            let ssz = match (ssz, src) {
                (0, Opd::Reg(r)) => r.size,
                (0, _) => return Err(format!("`{m}` needs an explicit source size (e.g. `movzbl`)")),
                (s, Opd::Reg(r)) if r.size != s => return bad(),
                (s, _) => s,
            };
            let dsz = if dsz == 0 { sfx.unwrap_or(dst.size) } else { dsz };
            if dst.size != dsz || ssz >= dsz {
                return bad();
            }
            e.opsize(dsz, false);
            match ssz {
                1 => e.op.extend_from_slice(&[0x0f, op2]),
                2 => e.op.extend_from_slice(&[0x0f, op2 + 1]),
                _ if op2 == 0xbe => e.op.push(0x63),
                _ => return bad(),
            }
            e.modrm_r(dst, src, cxr)?;
        }
        K::Movslq => {
            arity(2..=2)?;
            let (src, Opd::Reg(dst)) = (&ops[0].o, &ops[1].o) else { return bad() };
            if dst.size != 8 || matches!(src, Opd::Reg(r) if r.size != 4) {
                return bad();
            }
            e.rex |= REX_W;
            e.op.push(0x63);
            e.modrm_r(dst, src, cxr)?;
        }
        K::Lea => {
            arity(2..=2)?;
            let (src @ Opd::Mem(_), Opd::Reg(dst)) = (&ops[0].o, &ops[1].o) else { return bad() };
            let size = size_of(sfx, &[&ops[1].o])?;
            not_byte(size, m)?;
            e.opsize(size, false);
            e.op.push(0x8d);
            e.modrm_r(dst, src, cxr)?;
        }
        K::Unary(digit) | K::IncDec(digit) => {
            arity(1..=1)?;
            let o = &ops[0].o;
            let size = size_of(sfx, &[o])?;
            e.opsize(size, false);
            e.op.push(if matches!(k, K::Unary(_)) { 0xf6 } else { 0xfe } + wide(size));
            e.modrm_x(digit, o, cxr)?;
        }
        K::Imul => match n {
            1 => {
                let o = &ops[0].o;
                let size = size_of(sfx, &[o])?;
                e.opsize(size, false);
                e.op.push(0xf6 + wide(size));
                e.modrm_x(5, o, cxr)?;
            }
            2 | 3 => {
                let Opd::Reg(dst) = &ops[n - 1].o else { return bad() };
                let size = size_of(sfx, &[&ops[n - 1].o, &ops[n - 2].o])?;
                not_byte(size, m)?;
                e.opsize(size, false);
                if let Opd::Imm(x) = &ops[0].o {
                    // `imul $imm, %reg` multiplies the register in place.
                    let src = &ops[n - if n == 2 { 1 } else { 2 }].o;
                    if matches!(src, Opd::Imm(_)) {
                        return bad();
                    }
                    if let Some(v) = konst(x).map(|v| normalize(v, size)).filter(|v| fits_i8(*v)) {
                        e.op.push(0x6b);
                        e.modrm_r(dst, src, cxr)?;
                        e.tail.push(v as u8);
                    } else {
                        e.op.push(0x69);
                        e.modrm_r(dst, src, cxr)?;
                        e.imm(x, size.min(4), size == 8, cxr)?;
                    }
                } else if n == 2 {
                    e.op.extend_from_slice(&[0x0f, 0xaf]);
                    e.modrm_r(dst, &ops[0].o, cxr)?;
                } else {
                    return bad();
                }
            }
            _ => {
                arity(1..=3)?;
                return bad();
            }
        },
        K::Shift(digit) => {
            arity(1..=2)?;
            let dst = &ops[n - 1].o;
            let size = size_of(sfx, &[dst])?;
            e.opsize(size, false);
            match (n, &ops[0].o) {
                (1, _) => {
                    e.op.push(0xd0 + wide(size));
                    e.modrm_x(digit, dst, cxr)?;
                }
                (_, Opd::Imm(x)) => {
                    if konst(x) == Some(1) {
                        e.op.push(0xd0 + wide(size));
                        e.modrm_x(digit, dst, cxr)?;
                    } else {
                        e.op.push(0xc0 + wide(size));
                        e.modrm_x(digit, dst, cxr)?;
                        e.imm(x, 1, false, cxr)?;
                    }
                }
                (_, Opd::Reg(c)) if c.num == 1 && c.size == 1 && !c.high => {
                    e.op.push(0xd2 + wide(size));
                    e.modrm_x(digit, dst, cxr)?;
                }
                _ => return bad(),
            }
        }
        K::ShiftD(op2) => {
            arity(2..=3)?;
            let (Opd::Reg(r), dst) = (&ops[n - 2].o, &ops[n - 1].o) else { return bad() };
            let size = size_of(sfx, &[dst, &ops[n - 2].o])?;
            not_byte(size, m)?;
            e.opsize(size, false);
            match (n, &ops[0].o) {
                (3, Opd::Imm(x)) => {
                    e.op.extend_from_slice(&[0x0f, op2]);
                    e.modrm_r(r, dst, cxr)?;
                    e.imm(x, 1, false, cxr)?;
                }
                (2, _) => {
                    e.op.extend_from_slice(&[0x0f, op2 + 1]);
                    e.modrm_r(r, dst, cxr)?;
                }
                (3, Opd::Reg(c)) if c.num == 1 && c.size == 1 && !c.high && c.cls == Cls::Gp => {
                    e.op.extend_from_slice(&[0x0f, op2 + 1]);
                    e.modrm_r(r, dst, cxr)?;
                }
                _ => return bad(),
            }
        }
        K::Push | K::Pop if ops.iter().any(|o| matches!(&o.o, Opd::Reg(r) if r.cls == Cls::Seg)) => {
            // Only %fs and %gs can be pushed or popped in 64-bit mode.
            arity(1..=1)?;
            let Opd::Reg(r) = &ops[0].o else { return bad() };
            let base = match r.num {
                0x64 => 0xa0,
                0x65 => 0xa8,
                _ => return bad(),
            };
            match sfx {
                None | Some(8) => {}
                Some(2) => e.data16 = true,
                _ => return bad(),
            }
            e.op.extend_from_slice(&[0x0f, base + matches!(k, K::Pop) as u8]);
        }
        K::Push | K::Pop => {
            arity(1..=1)?;
            let o = &ops[0].o;
            let size = match (sfx, o) {
                (Some(s), _) => s,
                (None, Opd::Reg(r)) => r.size,
                (None, _) => 8,
            };
            if !matches!(size, 2 | 8) {
                return Err(format!("`{m}` only supports 16- and 64-bit operands"));
            }
            e.opsize(size, true);
            match (o, matches!(k, K::Push)) {
                (Opd::Reg(r), push) => {
                    if r.cls != Cls::Gp || r.size != size {
                        return bad();
                    }
                    e.op_reg(if push { 0x50 } else { 0x58 }, r);
                }
                (Opd::Imm(x), true) => {
                    if let Some(v) = konst(x).filter(|v| fits_i8(*v)) {
                        e.op.push(0x6a);
                        e.tail.push(v as u8);
                    } else {
                        e.op.push(0x68);
                        e.imm(x, size.min(4), size == 8, cxr)?;
                    }
                }
                (Opd::Mem(_), true) => {
                    e.op.push(0xff);
                    e.modrm_x(6, o, cxr)?;
                }
                (Opd::Mem(_), false) => {
                    e.op.push(0x8f);
                    e.modrm_x(0, o, cxr)?;
                }
                _ => return bad(),
            }
        }
        K::Call | K::Jmp | K::Jcc(_) => {
            arity(1..=1)?;
            if sfx.is_some_and(|s| s != 8) {
                return Err(format!("`{m}` only supports the `q` suffix"));
            }
            if let Some(target) = direct_target(&ops[0]) {
                // `movsb` and `movsw` with two operands are sign-extending moves (`movsb{w,l,q}`,
    // `movsw{l,q}` with destination size inferred from the register), whereas with zero
    // operands they are the string move instructions in `TABLE`.
    let k = match (m, n, e.rep) {
        ("movsb", 2, None) => K::MovX(0xbe, 1, 0),
        ("movsw", 2, None) => K::MovX(0xbe, 2, 0),
        _ => k,
    };

    match k {
                    K::Call => {
                        // PLT32 marks calls to symbols that may be preempted or are not
                        // yet known to be local, as GNU as decides while assembling.
                        let plt = target.spec() == Some("PLT")
                            || target.plain_symbol().is_some_and(|s| {
                                let f = cxr.sym_flags(s);
                                !f.defined || f.weak || f.global
                            });
                        match target.spec() {
                            None | Some("PLT") => {}
                            Some(s) => return Err(format!("relocation specifier `@{s}` is not valid on a call")),
                        }
                        e.op.push(0xe8);
                        e.tail.extend_from_slice(&[0; 4]);
                        e.fix.push(Fixup {
                            off: 0,
                            kind: FixKind::X86Pc { size: 4, adj: 0, plt, any_binding: false },
                            expr: target.clone(),
                        });
                    }
                    K::Jmp => return Ok(Out::Jump { prefix: prefix_bytes, cc: None, target: target.clone() }),
                    K::Jcc(c) => {
                        return Ok(Out::Jump { prefix: prefix_bytes, cc: Some(c), target: target.clone() });
                    }
                    _ => unreachable!(),
                }
            } else {
                let digit = match k {
                    K::Call => 2,
                    K::Jmp => 4,
                    _ => return bad(),
                };
                if !ops[0].star {
                    return Err(format!("indirect `{m}` operand needs a `*` prefix"));
                }
                if matches!(&ops[0].o, Opd::Reg(r) if r.size != 8) || matches!(ops[0].o, Opd::Imm(_)) {
                    return bad();
                }
                e.op.push(0xff);
                e.modrm_x(digit, &ops[0].o, cxr)?;
            }
        }
        K::Short(opcode) => {
            arity(1..=1)?;
            let Some(target) = direct_target(&ops[0]) else { return bad() };
            e.op.push(opcode);
            e.tail.push(0);
            let kind = FixKind::X86Pc { size: 1, adj: 0, plt: false, any_binding: false };
            e.fix.push(Fixup { off: 0, kind, expr: target.clone() });
        }
        K::Ret => {
            arity(0..=1)?;
            match ops.first().map(|o| &o.o) {
                None => e.op.push(0xc3),
                Some(Opd::Imm(x)) => {
                    e.op.push(0xc2);
                    e.imm(x, 2, false, cxr)?;
                }
                _ => return bad(),
            }
        }
        K::Setcc(c) => {
            arity(1..=1)?;
            let o = &ops[0].o;
            if matches!(o, Opd::Reg(r) if r.size != 1) || matches!(o, Opd::Imm(_)) {
                return bad();
            }
            e.op.extend_from_slice(&[0x0f, 0x90 + c]);
            e.modrm_x(0, o, cxr)?;
        }
        K::Cmov(_) | K::RmReg(..) => {
            arity(2..=2)?;
            let (src, Opd::Reg(dst)) = (&ops[0].o, &ops[1].o) else { return bad() };
            if matches!(src, Opd::Imm(_)) {
                return bad();
            }
            let size = size_of(sfx, &[&ops[1].o, src])?;
            not_byte(size, m)?;
            e.opsize(size, false);
            // `movsb` and `movsw` with two operands are sign-extending moves (`movsb{w,l,q}`,
    // `movsw{l,q}` with destination size inferred from the register), whereas with zero
    // operands they are the string move instructions in `TABLE`.
    let k = match (m, n, e.rep) {
        ("movsb", 2, None) => K::MovX(0xbe, 1, 0),
        ("movsw", 2, None) => K::MovX(0xbe, 2, 0),
        _ => k,
    };

    match k {
                K::Cmov(c) => e.op.extend_from_slice(&[0x0f, 0x40 + c]),
                K::RmReg(op2, pfx) => {
                    if let Some(pf) = pfx {
                        e.rep = Some(pf);
                    }
                    e.op.extend_from_slice(&[0x0f, op2]);
                }
                _ => unreachable!(),
            }
            e.modrm_r(dst, src, cxr)?;
        }
        K::Xchg => {
            arity(2..=2)?;
            let (a, b) = (&ops[0].o, &ops[1].o);
            let size = size_of(sfx, &[b, a])?;
            if size == 8 && is_acc(a) && is_acc(b) {
                // `xchg %rax, %rax` is the plain one-byte NOP for GNU as.
                e.op.push(0x90);
                return e.finish();
            }
            e.opsize(size, false);
            match (a, b) {
                (Opd::Reg(x), Opd::Reg(y)) => {
                    let both_eax = x.num == 0 && y.num == 0 && size == 4;
                    if size > 1 && !both_eax && (x.num == 0 || y.num == 0) {
                        e.op_reg(0x90, if x.num == 0 { y } else { x });
                    } else {
                        e.op.push(0x86 + wide(size));
                        e.modrm_r(x, b, cxr)?;
                    }
                }
                (Opd::Reg(r), Opd::Mem(_)) => {
                    e.op.push(0x86 + wide(size));
                    e.modrm_r(r, b, cxr)?;
                }
                (Opd::Mem(_), Opd::Reg(r)) => {
                    e.op.push(0x86 + wide(size));
                    e.modrm_r(r, a, cxr)?;
                }
                _ => return bad(),
            }
        }
        K::RegRm(op2) => {
            arity(2..=2)?;
            let (Opd::Reg(src), dst) = (&ops[0].o, &ops[1].o) else { return bad() };
            if matches!(dst, Opd::Imm(_)) {
                return bad();
            }
            let size = size_of(sfx, &[dst, &ops[0].o])?;
            e.opsize(size, false);
            e.op.extend_from_slice(&[0x0f, op2 + wide(size)]);
            e.modrm_r(src, dst, cxr)?;
        }
        K::MemOnly(opcode, digit, rexw) => {
            arity(1..=1)?;
            let o @ Opd::Mem(_) = &ops[0].o else { return bad() };
            if rexw {
                e.rex |= REX_W;
            }
            e.op.extend_from_slice(opcode);
            e.modrm_x(digit, o, cxr)?;
        }
        K::Bt(digit) => {
            arity(2..=2)?;
            let (src, dst) = (&ops[0].o, &ops[1].o);
            if matches!(dst, Opd::Imm(_)) {
                return bad();
            }
            match src {
                Opd::Reg(r) => {
                    let size = size_of(sfx, &[dst, src])?;
                    not_byte(size, m)?;
                    e.opsize(size, false);
                    e.op.extend_from_slice(&[0x0f, 0x83 + 8 * digit]);
                    e.modrm_r(r, dst, cxr)?;
                }
                Opd::Imm(x) => {
                    if konst(x).is_some_and(|v| v < 0) {
                        return Err("bit offset must not be negative".to_string());
                    }
                    let size = size_of(sfx, &[dst])?;
                    not_byte(size, m)?;
                    e.opsize(size, false);
                    e.op.extend_from_slice(&[0x0f, 0xba]);
                    e.modrm_x(digit, dst, cxr)?;
                    e.imm(x, 1, false, cxr)?;
                }
                Opd::Mem(_) => return bad(),
            }
        }
        K::Bswap => {
            arity(1..=1)?;
            let Opd::Reg(r) = &ops[0].o else { return bad() };
            let size = size_of(sfx, &[&ops[0].o])?;
            if size < 4 {
                return Err("`bswap` needs a 32- or 64-bit register".to_string());
            }
            e.opsize(size, false);
            e.op.push(0x0f);
            e.op_reg(0xc8, r);
        }
        K::Int => {
            arity(1..=1)?;
            let Opd::Imm(x) = &ops[0].o else { return bad() };
            if konst(x) == Some(3) {
                e.op.push(0xcc);
            } else {
                e.op.push(0xcd);
                e.imm(x, 1, false, cxr)?;
            }
        }
        K::Nop => {
            arity(0..=1)?;
            match ops.first() {
                None if sfx.is_none() => e.op.push(0x90),
                None => return bad(),
                Some(o) => {
                    let size = size_of(sfx, &[&o.o])?;
                    not_byte(size, m)?;
                    e.opsize(size, false);
                    e.op.extend_from_slice(&[0x0f, 0x1f]);
                    e.modrm_x(0, &o.o, cxr)?;
                }
            }
        }
    }
    if e.lock {
        // `lock` needs a read-modify-write instruction with a memory destination.
        let lockable = match k {
            K::Alu(digit) => digit != 7,
            K::Unary(digit) => matches!(digit, 2 | 3),
            K::Bt(digit) => digit != 4,
            K::IncDec(_) | K::RegRm(_) | K::Xchg => true,
            K::MemOnly(..) => m.starts_with("cmpxchg"),
            _ => false,
        };
        let dest_mem = match k {
            K::Xchg => ops.iter().any(|o| matches!(o.o, Opd::Mem(_))),
            _ => matches!(ops.last().map(|o| &o.o), Some(Opd::Mem(_))),
        };
        if !lockable || !dest_mem {
            return Err("expecting lockable instruction after `lock`".to_string());
        }
    }
    e.finish()
}
