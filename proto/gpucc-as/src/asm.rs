//! Assembler core: statements, labels, directives, sections, symbols, fragment layout
//! (with x86 branch relaxation) and fixup resolution.

use std::borrow::Cow;

pub(crate) use object::elf::{
    SHT_FINI_ARRAY, SHT_INIT_ARRAY, SHT_NOBITS, SHT_NOTE, SHT_PREINIT_ARRAY, SHT_PROGBITS,
    SHT_X86_64_UNWIND, STT_COMMON, STT_FILE, STT_FUNC, STT_GNU_IFUNC, STT_NOTYPE, STT_OBJECT,
    STT_TLS,
};
use rustc_hash::FxHashMap;

use crate::expr::{Ctx, Expr, P, R, SymFlags, apply_bin, tok_text};
use crate::lex::{KeywordBuf, Stmt, Tok, lex};
use crate::{
    Arch, AsmError, Binding, Diagnostic, Module, Reloc, RelocTarget, Section, Symbol,
    SymbolSection, aarch64, x86_64,
};

pub(crate) const SHF_WRITE: u64 = object::elf::SHF_WRITE as u64;
pub(crate) const SHF_ALLOC: u64 = object::elf::SHF_ALLOC as u64;
pub(crate) const SHF_EXECINSTR: u64 = object::elf::SHF_EXECINSTR as u64;
pub(crate) const SHF_MERGE: u64 = object::elf::SHF_MERGE as u64;
pub(crate) const SHF_STRINGS: u64 = object::elf::SHF_STRINGS as u64;
pub(crate) const SHF_GROUP: u64 = object::elf::SHF_GROUP as u64;
pub(crate) const SHF_TLS: u64 = object::elf::SHF_TLS as u64;
pub(crate) const SHF_GNU_RETAIN: u64 = object::elf::SHF_GNU_RETAIN as u64;
pub(crate) const SHF_EXCLUDE: u64 = object::elf::SHF_EXCLUDE as u64;

/// Bit field of an A64 instruction that receives a PC-relative value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum A64Field {
    /// `imm26` at bit 0, scaled by 4 (B / BL).
    Imm26,
    /// `imm19` at bit 5, scaled by 4 (B.cond, CBZ, LDR literal).
    Imm19,
    /// `imm14` at bit 5, scaled by 4 (TBZ).
    Imm14,
    /// `immlo:immhi` of ADR, unscaled.
    Adr21,
}

/// How an encoder wants a symbolic operand turned into bytes or a relocation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum FixKind {
    /// Absolute little-endian datum. `signed32` selects `R_X86_64_32S` for 4-byte fields.
    Abs { size: u8, signed32: bool },
    /// x86 PC-relative field of `size` bytes; `adj` is field start minus instruction end.
    /// `plt` requests `R_X86_64_PLT32` when a relocation is needed. `any_binding` lets a
    /// same-section target be resolved even when it is global (relaxed branches).
    X86Pc { size: u8, adj: i64, plt: bool, any_binding: bool },
    /// A64 PC-relative field, resolved at assembly time when the target is a local symbol
    /// of the same section, otherwise relocation `rtype`.
    A64Pc { rtype: u32, field: A64Field },
    /// Always emit relocation `rtype` with addend `expr + adj`. `adjust` allows the usual
    /// conversion of local symbols into section symbols.
    Reloc { rtype: u32, adj: i64, adjust: bool },
}

/// A fixup relative to the start of the bytes an encoder produced.
#[derive(Clone, Debug)]
pub(crate) struct Fixup<'a> {
    pub off: usize,
    pub kind: FixKind,
    pub expr: Expr<'a>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct Loc {
    sec: usize,
    frag: usize,
    off: u64,
}

enum Tail<'a> {
    None,
    Align { align: u64, fill: Option<u8>, max: Option<u64>, lead: bool },
    Jump { cc: Option<u8>, target: Expr<'a>, long: bool, line: usize },
}

/// Largest section contents this assembler will build (1 GiB), and the largest
/// `SHT_NOBITS` section. Exceeding them is reported instead of exhausting memory.
const MAX_SECTION: u64 = 1 << 30;
const MAX_NOBITS: u64 = 1 << 48;
/// Bound on the statements a (possibly nested) `.rept` may expand to.
const MAX_REPEATED: u64 = 1 << 24;
/// Once this many diagnostics exist, further ones from inside `.rept` are dropped.
const MAX_REPT_DIAGNOSTICS: usize = 1000;

/// A replay frame indexes the original statements, never a copy of their tokens.
struct Repeat {
    start: usize,
    end: usize,
    remaining: u64,
    unconditional: bool,
}

struct Frag<'a> {
    fixed: Vec<u8>,
    tail: Tail<'a>,
    addr: u64,
}

impl<'a> Frag<'a> {
    fn new() -> Self {
        Frag { fixed: Vec::new(), tail: Tail::None, addr: 0 }
    }
}

struct Sec<'a> {
    name: String,
    ty: u32,
    flags: u64,
    entsize: u64,
    align: u64,
    frags: Vec<Frag<'a>>,
    /// Size of a `SHT_NOBITS` section (its fragments stay empty).
    nobits: u64,
    group: Option<&'a str>,
    /// AArch64 mapping-symbol state: 0 none, 1 code (`$x`), 2 data (`$d`).
    map: u8,
    /// AArch64 mapping symbols as (offset, is_code), in increasing offset order.
    maps: Vec<(u64, bool)>,
    /// Upper bound of the bytes emitted so far, checked against the size limits.
    grown: u64,
    /// True once a relaxable jump was emitted: later offsets depend on layout.
    inexact: bool,
    /// x86: the last thing emitted was data or a lone prefix, not an instruction. GNU as
    /// then starts code-alignment padding with a plain one-byte NOP.
    after_data: bool,
}

/// A deferred `.lcomm` allocation; `marks` records that its alignment is where `.bss`
/// entered the AArch64 data mapping state.
struct Lcomm {
    sym: usize,
    size: u64,
    align: u64,
    marks: bool,
}

#[derive(Clone, Debug)]
enum Def<'a> {
    Undef,
    At(Loc),
    Expr(Expr<'a>),
    Abs(i64),
    Common { size: u64, align: u64 },
    /// `.lcomm` storage that is placed in `.bss` once the whole input has been read.
    Pending,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Bind {
    Default,
    Local,
    Global,
    Weak,
}

struct Sym<'a> {
    name: String,
    def: Def<'a>,
    bind: Bind,
    vis: u8,
    ty: u8,
    size: Option<(Expr<'a>, usize)>,
    in_reloc: bool,
    tls: bool,
}

#[derive(Clone, Debug)]
enum CfiOp {
    Insn(gpucc_ehframe::CfaInstruction),
    Escape(Vec<u8>),
}

struct CfiOpen<'a> {
    sec: usize,
    start: Loc,
    start_line: usize,
    simple: bool,
    signal_frame: bool,
    b_key_frame: bool,
    return_column: Option<u16>,
    personality: Option<(u8, Expr<'a>, usize)>,
    lsda: Option<(u8, Expr<'a>, usize)>,
    cfa_offset: i64,
    cfa_stack: Vec<i64>,
    ops: Vec<(Loc, usize, CfiOp)>,
}

struct CfiProc<'a> {
    sec: usize,
    start: Loc,
    end: Loc,
    start_line: usize,
    simple: bool,
    signal_frame: bool,
    b_key_frame: bool,
    return_column: Option<u16>,
    personality: Option<(u8, Expr<'a>, usize)>,
    lsda: Option<(u8, Expr<'a>, usize)>,
    ops: Vec<(Loc, usize, CfiOp)>,
}

struct Placed<'a> {
    loc: Loc,
    line: usize,
    kind: FixKind,
    expr: Expr<'a>,
}

#[derive(Default, Clone, Debug)]
struct Lin {
    terms: Vec<(usize, i64)>,
    k: i64,
}

struct Asm<'a> {
    arch: Arch,
    secs: Vec<Sec<'a>>,
    sec_idx: FxHashMap<(Cow<'a, str>, Option<&'a str>), usize>,
    cur: usize,
    prev: usize,
    stack: Vec<(usize, usize)>,
    syms: Vec<Sym<'a>>,
    // Only generated names need an owned key. Source names borrow from the same
    // buffer as the tokens; the one owned copy in `Sym` moves into the module.
    sym_idx: FxHashMap<Cow<'a, str>, usize>,
    // Replay can execute a single statement containing many labels millions of
    // times, independently of the u32 bound on lexed tokens.
    locals: FxHashMap<u32, u64>,
    // Most recent forward reference per (label, source line): (generation, order).
    // Avoid scanning or storing a growing list of names on every replay.
    fwd_locals: FxHashMap<(u32, usize), (u64, u64)>,
    fwd_order: u64,
    ndot: usize,
    fixups: Vec<Placed<'a>>,
    /// `.lcomm` / local `.comm` allocations. GNU as places them in a `.bss` subsection
    /// that follows everything written to `.bss` directly, so they are laid out last.
    lcomm: Vec<Lcomm>,
    errs: Vec<Diagnostic>,
    repeats: Vec<Repeat>,
    /// Some output was dropped because of a size limit: the sections are not laid out.
    truncated: bool,
    line: usize,
    file: Option<String>,
    /// `.if` nesting: (currently active, some branch already taken, parent active).
    cond: Vec<(bool, bool, bool)>,
    /// Whether `.eh_frame` should be emitted for `.cfi_startproc` blocks.
    cfi_want_eh: bool,
    cfi_open: Option<CfiOpen<'a>>,
    cfi_procs: Vec<CfiProc<'a>>,
}

fn is_dot_l(name: &str) -> bool {
    name.starts_with(".L")
}

fn default_attrs(name: &str) -> (u32, u64, u64) {
    let has = |p: &str| name == p || name.strip_prefix(p).is_some_and(|rest| rest.starts_with('.'));
    if has(".text") || name == ".init" || name == ".fini" {
        (SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 0)
    } else if has(".data") || name == ".got" {
        (SHT_PROGBITS, SHF_ALLOC | SHF_WRITE, 0)
    } else if has(".bss") {
        (SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 0)
    } else if has(".rodata") {
        (SHT_PROGBITS, SHF_ALLOC, 0)
    } else if has(".tdata") {
        (SHT_PROGBITS, SHF_ALLOC | SHF_WRITE | SHF_TLS, 0)
    } else if has(".tbss") {
        (SHT_NOBITS, SHF_ALLOC | SHF_WRITE | SHF_TLS, 0)
    } else if has(".init_array") {
        (SHT_INIT_ARRAY, SHF_ALLOC | SHF_WRITE, 0)
    } else if has(".fini_array") {
        (SHT_FINI_ARRAY, SHF_ALLOC | SHF_WRITE, 0)
    } else if has(".preinit_array") {
        (SHT_PREINIT_ARRAY, SHF_ALLOC | SHF_WRITE, 0)
    } else if name == ".note.GNU-stack" {
        (SHT_PROGBITS, 0, 0)
    } else if has(".note") {
        (SHT_NOTE, 0, 0)
    } else if name == ".comment" {
        (SHT_PROGBITS, SHF_MERGE | SHF_STRINGS, 1)
    } else {
        (SHT_PROGBITS, 0, 0)
    }
}

/// x86 multi-byte NOPs used by GNU as for code alignment (index = length - 1).
const X86_NOPS: [&[u8]; 11] = [
    &[0x90],
    &[0x66, 0x90],
    &[0x0f, 0x1f, 0x00],
    &[0x0f, 0x1f, 0x40, 0x00],
    &[0x0f, 0x1f, 0x44, 0x00, 0x00],
    &[0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00],
    &[0x0f, 0x1f, 0x80, 0x00, 0x00, 0x00, 0x00],
    &[0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
    &[0x66, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
    &[0x66, 0x2e, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
    &[0x66, 0x66, 0x2e, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
];

fn x86_nops(out: &mut Vec<u8>, mut count: u64) {
    const MAX: u64 = X86_NOPS.len() as u64;
    // GNU as jumps over long runs of padding instead of executing many NOPs.
    if count / MAX > 7 {
        if count - 2 <= 127 {
            out.extend_from_slice(&[0xeb, (count - 2) as u8]);
            count -= 2;
        } else {
            out.push(0xe9);
            out.extend_from_slice(&((count - 5) as u32).to_le_bytes());
            count -= 5;
        }
    }
    // The odd-sized NOP goes first, then as many maximal ones as fit (binutils 2.46).
    if count % MAX > 0 {
        out.extend_from_slice(X86_NOPS[(count % MAX) as usize - 1]);
    }
    for _ in 0..count / MAX {
        out.extend_from_slice(X86_NOPS[MAX as usize - 1]);
    }
}

fn fill_bytes(arch: Arch, code: bool, mut pad: u64, mut fill: Option<u8>, lead: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(pad as usize);
    if arch == Arch::X86_64 && code {
        // A fill byte of 0x90 in code still means "pad with NOP instructions".
        fill = fill.filter(|&b| b != 0x90);
        if fill.is_none() && lead && pad > 0 {
            out.push(0x90);
            pad -= 1;
        }
    }
    match (fill, code, arch) {
        (Some(b), _, _) => out.resize(pad as usize, b),
        (None, false, _) => out.resize(pad as usize, 0),
        (None, true, Arch::Aarch64) => {
            out.resize((pad % 4) as usize, 0);
            for _ in 0..pad / 4 {
                out.extend_from_slice(&0xd503_201fu32.to_le_bytes());
            }
        }
        (None, true, Arch::X86_64) => x86_nops(&mut out, pad),
    }
    out
}

fn fits_signed(v: i64, bytes: u8) -> bool {
    match bytes {
        1 => i8::try_from(v).is_ok(),
        2 => i16::try_from(v).is_ok(),
        4 => i32::try_from(v).is_ok(),
        _ => true,
    }
}

fn fits_any(v: i64, bytes: u8) -> bool {
    match bytes {
        1 => (-0x80..=0xff).contains(&v),
        2 => (-0x8000..=0xffff).contains(&v),
        4 => (-0x8000_0000..=0xffff_ffff).contains(&v),
        _ => true,
    }
}

fn is_tls_reloc(arch: Arch, rtype: u32) -> bool {
    match arch {
        Arch::Aarch64 => (512..=573).contains(&rtype),
        Arch::X86_64 => matches!(rtype, 19..=23 | 34..=36),
    }
}

impl Ctx for Asm<'_> {
    fn local_ref(&mut self, n: u32, fwd: bool) -> R<String> {
        let count = self.locals.get(&n).copied().unwrap_or(0);
        if fwd {
            let reference = self.fwd_locals.entry((n, self.line)).or_default();
            if reference.0 != count + 1 {
                *reference = (count + 1, self.fwd_order);
                self.fwd_order += 1;
            }
            Ok(format!(".L{n}\u{2}{}", count + 1))
        } else if count == 0 {
            Err(format!("backward reference to undefined local label `{n}`"))
        } else {
            Ok(format!(".L{n}\u{2}{count}"))
        }
    }

    fn dot(&mut self) -> String {
        self.ndot += 1;
        let name = Cow::Owned(format!(".L\u{1}dot{}", self.ndot));
        let id = self.intern_name(&name);
        self.syms[id].def = Def::At(self.cur_loc());
        name.into_owned()
    }

    fn abs_now(&self, name: &str) -> Option<i64> {
        match self.sym_idx.get(name).map(|&i| &self.syms[i].def) {
            Some(Def::Abs(v)) => Some(*v),
            _ => None,
        }
    }

    fn const_eval(&self, e: &Expr) -> Option<i64> {
        match self.lin(e, false, 0) {
            Ok(l) if l.terms.is_empty() => Some(l.k),
            _ => None,
        }
    }

    fn sym_flags(&self, name: &str) -> SymFlags {
        match self.sym_idx.get(name).map(|&i| &self.syms[i]) {
            Some(s) => SymFlags {
                defined: !matches!(s.def, Def::Undef | Def::Common { .. }),
                global: s.bind == Bind::Global,
                weak: s.bind == Bind::Weak,
            },
            None => SymFlags::default(),
        }
    }
}

impl<'a> Asm<'a> {
    fn new(arch: Arch) -> Self {
        let mut a = Asm {
            arch,
            secs: Vec::new(),
            sec_idx: FxHashMap::default(),
            cur: 0,
            prev: 0,
            stack: Vec::new(),
            syms: Vec::new(),
            sym_idx: FxHashMap::default(),
            locals: FxHashMap::default(),
            fwd_locals: FxHashMap::default(),
            fwd_order: 0,
            ndot: 0,
            fixups: Vec::new(),
            lcomm: Vec::new(),
            errs: Vec::new(),
            repeats: Vec::new(),
            truncated: false,
            line: 0,
            file: None,
            cond: Vec::new(),
            cfi_want_eh: true,
            cfi_open: None,
            cfi_procs: Vec::new(),
        };
        for name in [".text", ".data", ".bss"] {
            let (ty, flags, ent) = default_attrs(name);
            a.section(name.into(), ty, flags, ent, None);
        }
        a.cur = 0;
        a.prev = 0;
        a
    }

    fn x86(&self) -> bool {
        self.arch == Arch::X86_64
    }

    fn err(&mut self, msg: impl Into<String>) {
        // A statement repeated by `.rept` can fail an unbounded number of times; outside
        // of `.rept` every diagnostic is kept.
        if self.repeats.is_empty() || self.errs.len() < MAX_REPT_DIAGNOSTICS {
            self.errs.push(Diagnostic { line: self.line, message: msg.into() });
        }
    }

    /// Check that the current section may grow by `n` bytes.
    fn room(&mut self, n: u64) -> bool {
        let s = &mut self.secs[self.cur];
        let limit = if s.ty == SHT_NOBITS { MAX_NOBITS } else { MAX_SECTION };
        match s.grown.checked_add(n) {
            Some(total) if total <= limit => {
                s.grown = total;
                true
            }
            _ => {
                let name = s.name.clone();
                self.truncated = true;
                self.err(format!("section `{name}` grows beyond the supported size"));
                false
            }
        }
    }

    // ----- sections -------------------------------------------------------------------

    fn section(
        &mut self,
        name: Cow<'a, str>,
        ty: u32,
        flags: u64,
        entsize: u64,
        group: Option<&'a str>,
    ) -> usize {
        let key = (name, group);
        if let Some(&i) = self.sec_idx.get(&key) {
            return i;
        }
        let i = self.secs.len();
        self.secs.push(Sec {
            name: key.0.to_string(),
            ty,
            flags,
            entsize,
            align: 1,
            frags: vec![Frag::new()],
            nobits: 0,
            group,
            map: 0,
            maps: Vec::new(),
            grown: 0,
            inexact: false,
            after_data: false,
        });
        self.sec_idx.insert(key, i);
        i
    }

    fn switch(&mut self, idx: usize) {
        self.prev = self.cur;
        self.cur = idx;
    }

    fn cur_loc(&self) -> Loc {
        let s = &self.secs[self.cur];
        let frag = s.frags.len() - 1;
        let off = if s.ty == SHT_NOBITS { s.nobits } else { s.frags[frag].fixed.len() as u64 };
        Loc { sec: self.cur, frag, off }
    }

    fn is_code(&self) -> bool {
        self.secs[self.cur].flags & SHF_EXECINSTR != 0
    }

    fn emit(&mut self, bytes: &[u8]) {
        if !self.room(bytes.len() as u64) {
            return;
        }
        let s = &mut self.secs[self.cur];
        if s.ty == SHT_NOBITS {
            s.nobits += bytes.len() as u64;
        } else {
            s.frags.last_mut().expect("section has a fragment").fixed.extend_from_slice(bytes);
        }
    }

    fn emit_fill(&mut self, n: u64, byte: u8) {
        if !self.room(n) {
            return;
        }
        let s = &mut self.secs[self.cur];
        if s.ty == SHT_NOBITS {
            s.nobits += n;
        } else {
            let f = &mut s.frags.last_mut().expect("section has a fragment").fixed;
            f.resize(f.len() + n as usize, byte);
        }
    }

    /// Add an AArch64 mapping symbol to section `sec`. As in GNU as, a symbol placed where
    /// the previous one sits replaces it.
    fn map_sym(&mut self, sec: usize, off: u64, code: bool) {
        let maps = &mut self.secs[sec].maps;
        if maps.last().is_some_and(|&(o, _)| o == off) {
            maps.pop();
        }
        maps.push((off, code));
    }

    /// Switch the mapping state of the current section, marking the change at `off`.
    fn map_state(&mut self, code: bool, off: u64) {
        if self.arch != Arch::Aarch64 {
            return;
        }
        let want = if code { 1 } else { 2 };
        if self.secs[self.cur].map != want {
            self.secs[self.cur].map = want;
            self.map_sym(self.cur, off, code);
        }
    }

    /// Note that code or data is about to be emitted. On AArch64 this maintains the
    /// `$x` / `$d` mapping symbols with the rules of GNU as: data at the start of a
    /// non-executable section is not marked until something else forces a state.
    fn mark(&mut self, code: bool) {
        self.secs[self.cur].after_data = !code;
        if self.arch != Arch::Aarch64 {
            return;
        }
        let state = self.secs[self.cur].map;
        if state == if code { 1 } else { 2 } {
            return;
        }
        let off = self.cur_loc().off;
        if state == 0 {
            if !code && !self.is_code() {
                return;
            }
            if code && off > 0 {
                self.map_sym(self.cur, 0, false);
            }
        }
        self.map_state(code, off);
    }

    /// Like `mark(false)` for directives that reserve space (`.zero`, `.fill`): these
    /// always put the section into the data state.
    fn mark_fill(&mut self) {
        self.mark(false);
        let off = self.cur_loc().off;
        self.map_state(false, off);
    }

    /// AArch64: an instruction following data in an executable section is aligned to a
    /// 4-byte boundary first, exactly as GNU as does.
    fn align_insn(&mut self) {
        if self.arch == Arch::Aarch64 && self.is_code() && self.secs[self.cur].map == 2 {
            self.align(4, None, None);
        }
    }

    fn place(&mut self, off: u64, kind: FixKind, expr: Expr<'a>) {
        self.intern_expr(&expr);
        let mut loc = self.cur_loc();
        loc.off += off;
        if self.secs[self.cur].ty == SHT_NOBITS {
            self.err("relocated data in a nobits section");
            return;
        }
        self.fixups.push(Placed { loc, line: self.line, kind, expr });
    }

    fn end_frag(&mut self, tail: Tail<'a>) {
        let s = &mut self.secs[self.cur];
        s.frags.last_mut().expect("section has a fragment").tail = tail;
        s.frags.push(Frag::new());
    }

    fn align(&mut self, align: u64, fill: Option<u8>, max: Option<u64>) {
        if align <= 1 {
            return;
        }
        let code = self.is_code();
        let arch = self.arch;
        // Alignment padding counts as code in executable sections and as data elsewhere.
        let start = self.cur_loc().off;
        let worst = if self.secs[self.cur].inexact { align - 1 } else { (align - start % align) % align };
        if max.is_none_or(|m| worst <= m) && !self.room(worst) {
            return;
        }
        self.map_state(code, start);
        let s = &mut self.secs[self.cur];
        let lead = s.after_data;
        s.align = s.align.max(align);
        if s.ty == SHT_NOBITS {
            let pad = (align - s.nobits % align) % align;
            if max.is_none_or(|m| pad <= m) {
                s.nobits += pad;
            }
        } else if s.inexact {
            self.end_frag(Tail::Align { align, fill, max, lead });
        } else {
            let f = &mut s.frags.last_mut().expect("section has a fragment").fixed;
            let pad = (align - f.len() as u64 % align) % align;
            if max.is_none_or(|m| pad <= m) {
                f.extend_from_slice(&fill_bytes(arch, code, pad, fill, lead));
                // NOP padding starts with zero bytes up to the next instruction boundary;
                // those are data.
                if arch == Arch::Aarch64 && code && fill.is_none() && pad % 4 != 0 {
                    let cur = self.cur;
                    self.map_sym(cur, start, false);
                    self.map_sym(cur, start + pad % 4, true);
                }
            }
        }
    }

    // ----- symbols --------------------------------------------------------------------

    fn intern(&mut self, name: &'a str) -> usize {
        self.intern_name(&Cow::Borrowed(name))
    }

    fn intern_name(&mut self, key: &Cow<'a, str>) -> usize {
        let name = key.as_ref();
        if let Some(&i) = self.sym_idx.get(name) {
            return i;
        }
        let i = self.syms.len();
        self.syms.push(Sym {
            name: name.to_string(),
            def: Def::Undef,
            bind: Bind::Default,
            vis: 0,
            ty: STT_NOTYPE,
            size: None,
            in_reloc: false,
            tls: false,
        });
        self.sym_idx.insert(key.clone(), i);
        i
    }

    fn intern_expr(&mut self, e: &Expr<'a>) {
        match e {
            Expr::Num(_) => {}
            Expr::Sym(n, spec) => {
                self.intern_name(n);
                // Like GNU as, any x86 GOT/TLS relocation operator pulls in a reference
                // to the global offset table symbol.
                if spec.as_deref().is_some_and(|s| s != "PLT") {
                    let got = self.intern("_GLOBAL_OFFSET_TABLE_");
                    self.syms[got].in_reloc = true;
                }
            }
            Expr::Un(_, a) => self.intern_expr(a),
            Expr::Bin(_, a, b) => {
                self.intern_expr(a);
                self.intern_expr(b);
            }
        }
    }

    fn define_label(&mut self, name: Cow<'a, str>) {
        let id = self.intern_name(&name);
        if !matches!(self.syms[id].def, Def::Undef) {
            self.err(format!("symbol `{name}` is already defined"));
            return;
        }
        self.syms[id].def = Def::At(self.cur_loc());
        if self.secs[self.cur].flags & SHF_TLS != 0 {
            self.syms[id].tls = true;
        }
    }

    fn set_symbol(&mut self, name: &'a str, e: Expr<'a>) {
        self.intern_expr(&e);
        let id = self.intern(name);
        let def = match self.lin(&e, false, 0) {
            Ok(l) if l.terms.is_empty() => Def::Abs(l.k),
            Ok(l) if l.terms.len() == 1 && l.terms[0].1 == 1 => match self.syms[l.terms[0].0].def {
                Def::At(loc) if l.k >= 0 || loc.off as i64 + l.k >= 0 => {
                    Def::At(Loc { off: (loc.off as i64 + l.k) as u64, ..loc })
                }
                _ => Def::Expr(e),
            },
            _ => Def::Expr(e),
        };
        self.syms[id].def = def;
    }

    fn addr(&self, loc: Loc) -> u64 {
        self.secs[loc.sec].frags[loc.frag].addr + loc.off
    }

    /// Reduce `e` to `constant + sum(coefficient * symbol)`. With `fin` false only
    /// distances known before layout (same fragment) are folded.
    fn lin(&self, e: &Expr, fin: bool, depth: u32) -> R<Lin> {
        if depth > 64 {
            return Err("symbol definition loop".to_string());
        }
        match e {
            Expr::Num(n) => Ok(Lin { terms: Vec::new(), k: *n }),
            Expr::Sym(name, _) => {
                let id = *self
                    .sym_idx
                    .get(name.as_ref())
                    .ok_or_else(|| format!("undefined symbol `{name}` in expression"))?;
                match &self.syms[id].def {
                    Def::Abs(v) => Ok(Lin { terms: Vec::new(), k: *v }),
                    Def::Expr(e2) => self.lin(e2, fin, depth + 1),
                    _ => Ok(Lin { terms: vec![(id, 1)], k: 0 }),
                }
            }
            Expr::Un(b'-', x) => {
                let mut l = self.lin(x, fin, depth + 1)?;
                l.k = l.k.wrapping_neg();
                for t in &mut l.terms {
                    t.1 = -t.1;
                }
                Ok(l)
            }
            Expr::Un(op, x) => {
                let l = self.lin(x, fin, depth + 1)?;
                if !l.terms.is_empty() {
                    return Err("operator needs a constant operand".to_string());
                }
                Ok(Lin { terms: Vec::new(), k: if *op == b'~' { !l.k } else { (l.k == 0) as i64 } })
            }
            Expr::Bin(op, a, b) => {
                let mut l = self.lin(a, fin, depth + 1)?;
                let r = self.lin(b, fin, depth + 1)?;
                match *op {
                    "+" | "-" => {
                        let sign = if *op == "+" { 1 } else { -1 };
                        l.k = if sign == 1 { l.k.wrapping_add(r.k) } else { l.k.wrapping_sub(r.k) };
                        for (id, c) in r.terms {
                            l.terms.push((id, c * sign));
                        }
                        self.fold(&mut l, fin);
                        Ok(l)
                    }
                    _ => {
                        if !l.terms.is_empty() || !r.terms.is_empty() {
                            // `sym * 1` style identities are not worth supporting.
                            return Err(format!("operator `{op}` needs constant operands"));
                        }
                        Ok(Lin { terms: Vec::new(), k: apply_bin(op, l.k, r.k)? })
                    }
                }
            }
        }
    }

    fn fold(&self, l: &mut Lin, fin: bool) {
        l.terms.sort_by_key(|t| t.0);
        let mut merged: Vec<(usize, i64)> = Vec::new();
        for &(id, c) in &l.terms {
            match merged.last_mut() {
                Some(last) if last.0 == id => last.1 += c,
                _ => merged.push((id, c)),
            }
        }
        merged.retain(|t| t.1 != 0);
        loop {
            let mut found = None;
            'outer: for (i, &(a, ca)) in merged.iter().enumerate() {
                let Def::At(la) = self.syms[a].def else { continue };
                if ca <= 0 {
                    continue;
                }
                for (j, &(b, cb)) in merged.iter().enumerate() {
                    let Def::At(lb) = self.syms[b].def else { continue };
                    if cb < 0 && la.sec == lb.sec && (fin || la.frag == lb.frag) {
                        let d = if fin {
                            self.addr(la) as i64 - self.addr(lb) as i64
                        } else {
                            la.off as i64 - lb.off as i64
                        };
                        found = Some((i, j, d));
                        break 'outer;
                    }
                }
            }
            let Some((i, j, d)) = found else { break };
            l.k = l.k.wrapping_add(d);
            merged[i].1 -= 1;
            merged[j].1 += 1;
            merged.retain(|t| t.1 != 0);
        }
        l.terms = merged;
    }

    // ----- statements -----------------------------------------------------------------

    fn run(&mut self, stmts: &[Stmt], arena: &'a [Tok<'a>]) {
        fn control<'t>(toks: &'t [Tok], buf: &'t mut KeywordBuf) -> Cow<'t, str> {
            match toks.first() {
                // Skip longer directives and `.L...` labels. `.ifndef` and `.elseif`
                // are the longest control directives recognized below.
                Some(Tok::Ident(s)) if s.len() <= 7 && s.starts_with('.') => buf.lowercase(s),
                _ => Cow::Borrowed(""),
            }
        }

        let mut i = 0;
        let mut repeated = 0u64;
        let mut exhausted = false;
        let mut head_buf = KeywordBuf::default();
        while i < stmts.len() {
            // Nested `.rept 1` blocks can exhaust the call stack well before they
            // exhaust the statement budget. Replay them with explicit cursors.
            if let Some(frame) = self.repeats.last_mut()
                && i == frame.end
            {
                if !exhausted && frame.remaining > 1 {
                    frame.remaining -= 1;
                    i = frame.start;
                } else {
                    self.repeats.pop();
                    i += 1; // matching `.endr`
                }
                continue;
            }
            let st = &stmts[i];
            self.line = st.line;
            i += 1;
            let toks = st.tokens(arena);
            let head = control(toks, &mut head_buf);
            // Conditional assembly.
            let active = self.cond.last().is_none_or(|c| c.0);
            match head.as_ref() {
                ".if" | ".ifne" | ".ifeq" | ".ifdef" | ".ifndef" | ".ifgt" | ".ifge" | ".iflt" | ".ifle" => {
                    let truth = active && self.eval_if(&head, &toks[1..]);
                    self.cond.push((truth, truth, active));
                    continue;
                }
                ".else" | ".elseif" => {
                    match self.cond.last().copied() {
                        None => self.err(format!("`{head}` without `.if`")),
                        Some((_, taken, parent)) => {
                            let truth = parent
                                && !taken
                                && (head == ".else" || self.eval_if(".if", &toks[1..]));
                            let n = self.cond.len() - 1;
                            self.cond[n] = (truth, taken || truth, parent);
                        }
                    }
                    continue;
                }
                ".endif" => {
                    if self.cond.pop().is_none() {
                        self.err("`.endif` without `.if`");
                    }
                    continue;
                }
                _ => {}
            }
            if !active {
                continue;
            }
            if head == ".rept" {
                let mut depth = 1usize;
                let mut unconditional = true;
                let mut j = i;
                while j < stmts.len() {
                    match control(stmts[j].tokens(arena), &mut head_buf).as_ref() {
                        ".rept" => depth += 1,
                        ".endr" => {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        ".else" | ".elseif" | ".endif" => unconditional = false,
                        name if name.starts_with(".if") => unconditional = false,
                        _ => {}
                    }
                    j += 1;
                }
                if j >= stmts.len() {
                    self.err("`.rept` without `.endr`");
                    return;
                }
                let mut p = P::new(&toks[1..], self.x86());
                match p.const_expr(self) {
                    Ok(n) if (0..=1_000_000).contains(&n) => {
                        // A literal count in an unconditional parent will be charged
                        // once per remaining visit. Reject a guaranteed overrun before
                        // emitting millions of fragments. Otherwise `.set` and `.if`
                        // can change the expansion, so charge only this visit.
                        let visits = match (self.repeats.last(), &toks[1..]) {
                            (Some(parent), [Tok::Int(..)]) if parent.unconditional => parent.remaining,
                            _ => 1,
                        };
                        let cost = (n as u64).saturating_mul((j - i) as u64 + 1);
                        let projected = repeated.saturating_add(cost.saturating_mul(visits));
                        if !exhausted && projected > MAX_REPEATED {
                            exhausted = true;
                            self.err("`.rept` expands to too many statements");
                        } else if !exhausted {
                            repeated += cost;
                            if n > 0 && i < j {
                                self.repeats.push(Repeat {
                                    start: i,
                                    end: j,
                                    remaining: n as u64,
                                    unconditional,
                                });
                                continue;
                            }
                        }
                    }
                    Ok(_) => self.err("`.rept` count out of range"),
                    Err(e) => self.err(e),
                }
                i = j + 1;
                continue;
            }
            if let Err(e) = self.statement(toks) {
                self.line = st.line;
                self.err(e);
            }
        }
    }

    fn eval_if(&mut self, head: &str, toks: &[Tok]) -> bool {
        let mut p = P::new(toks, self.x86());
        if head == ".ifdef" || head == ".ifndef" {
            let defined = match p.ident() {
                Ok(name) => self
                    .sym_idx
                    .get(name)
                    .is_some_and(|&i| !matches!(self.syms[i].def, Def::Undef)),
                Err(e) => {
                    self.err(e);
                    false
                }
            };
            return defined == (head == ".ifdef");
        }
        match p.const_expr(self) {
            Ok(v) => match head {
                ".ifeq" => v == 0,
                ".ifgt" => v > 0,
                ".ifge" => v >= 0,
                ".iflt" => v < 0,
                ".ifle" => v <= 0,
                _ => v != 0,
            },
            Err(e) => {
                self.err(format!("{head}: {e}"));
                false
            }
        }
    }

    fn statement(&mut self, toks: &'a [Tok<'a>]) -> R<()> {
        let mut p = P::new(toks, self.x86());
        loop {
            match (p.peek(), p.peek_at(1)) {
                (Some(Tok::Ident(name)), Some(Tok::P(":"))) => {
                    self.define_label(Cow::Borrowed(name));
                    p.i += 2;
                }
                (Some(Tok::Int(n, overflow)), Some(Tok::P(":"))) => {
                    let (Ok(n), false) = (u32::try_from(*n), *overflow) else {
                        return Err("local label number out of range".to_string());
                    };
                    let c = self.locals.entry(n).or_insert(0);
                    *c += 1;
                    let name = format!(".L{n}\u{2}{c}");
                    self.define_label(Cow::Owned(name));
                    p.i += 2;
                }
                _ => break,
            }
        }
        let Some(first) = p.peek() else { return Ok(()) };
        let Tok::Ident(name) = first else {
            return Err(format!("expected instruction or directive{}", p.near()));
        };
        p.i += 1;
        if p.eat("=") {
            let e = p.expr(self)?;
            p.end()?;
            self.set_symbol(name, e);
            return Ok(());
        }
        let mut buf = KeywordBuf::default();
        let name = buf.lowercase(name);
        if name.starts_with('.') {
            return self.directive(&name, &mut p);
        }
        self.instruction(&name, &mut p)
    }

    fn instruction(&mut self, mn: &str, p: &mut P<'a>) -> R<()> {
        if self.secs[self.cur].ty == SHT_NOBITS {
            return Err("instruction in a nobits section".to_string());
        }
        match self.arch {
            Arch::Aarch64 => {
                self.align_insn();
                let insn = aarch64::encode(mn, p, self)?;
                self.mark(true);
                let s = &mut self.secs[self.cur];
                s.align = s.align.max(4);
                if let Some((kind, expr)) = insn.fix {
                    self.place(0, kind, expr);
                }
                self.emit(&insn.word.to_le_bytes());
            }
            Arch::X86_64 => match x86_64::encode(mn, p, self)? {
                x86_64::Out::Prefix(bytes) => {
                    self.mark(false);
                    self.emit(&bytes);
                }
                x86_64::Out::Bytes(bytes, fixups) => {
                    self.mark(true);
                    for f in fixups {
                        self.place(f.off as u64, f.kind, f.expr);
                    }
                    self.emit(&bytes);
                }
                x86_64::Out::Jump { prefix, cc, target } => {
                    self.mark(true);
                    self.intern_expr(&target);
                    self.emit(&prefix);
                    self.secs[self.cur].inexact = true;
                    let line = self.line;
                    self.end_frag(Tail::Jump { cc, target, long: false, line });
                }
            },
        }
        Ok(())
    }

    // ----- directives -----------------------------------------------------------------

    fn sym_list(&mut self, p: &mut P<'a>, mut f: impl FnMut(&mut Sym)) -> R<()> {
        loop {
            let name = p.ident()?;
            let id = self.intern(name);
            f(&mut self.syms[id]);
            if !p.eat(",") {
                break;
            }
        }
        p.end()
    }

    fn data(&mut self, p: &mut P<'a>, size: u8) -> R<()> {
        self.mark(false);
        if p.at_end() {
            return Ok(());
        }
        loop {
            let e = p.expr(self)?;
            self.value(e, size)?;
            if !p.eat(",") {
                break;
            }
        }
        p.end()
    }

    fn value(&mut self, e: Expr<'a>, size: u8) -> R<()> {
        if let Some(spec) = e.spec() {
            return Err(format!("relocation specifier `@{spec}` is not supported in data directives"));
        }
        match self.const_eval(&e) {
            Some(v) => self.emit(&v.to_le_bytes()[..size as usize]),
            None => {
                self.place(0, FixKind::Abs { size, signed32: false }, e);
                self.emit_fill(size as u64, 0);
            }
        }
        Ok(())
    }

    fn float(p: &mut P) -> R<f64> {
        let neg = if p.eat("-") {
            true
        } else {
            p.eat("+");
            false
        };
        let v = match p.peek() {
            Some(Tok::Float(f)) => *f,
            Some(Tok::Int(n, _)) => *n as f64,
            Some(Tok::Ident(s)) if s.eq_ignore_ascii_case("inf") || s.eq_ignore_ascii_case("infinity") => {
                f64::INFINITY
            }
            Some(Tok::Ident(s)) if s.eq_ignore_ascii_case("nan") => f64::NAN,
            _ => return Err(format!("expected floating point constant{}", p.near())),
        };
        p.i += 1;
        Ok(if neg { -v } else { v })
    }

    fn section_directive(&mut self, p: &mut P<'a>, push: bool) -> R<()> {
        // The name may contain characters the lexer splits on (e.g. `.note.GNU-stack`).
        let name = if let Some(Tok::Str(s)) = p.peek() {
            p.i += 1;
            String::from_utf8_lossy(s)
        } else {
            let mut name = Cow::Borrowed("");
            while let Some(t) = p.peek() {
                if matches!(t, Tok::P(",")) {
                    break;
                }
                if name.is_empty() {
                    name = tok_text(t);
                } else {
                    name.to_mut().push_str(&tok_text(t));
                }
                p.i += 1;
            }
            name
        };
        if name.is_empty() {
            return Err("missing section name".to_string());
        }
        let (mut ty, mut flags, mut entsize) = default_attrs(&name);
        let mut group = None;
        if p.eat(",") {
            // Either a flags string, or (for `.pushsection name, subsection`) a number.
            match p.peek() {
                Some(Tok::Str(s)) => {
                    p.i += 1;
                    flags = 0;
                    entsize = 0;
                    if ty == SHT_NOBITS && !s.is_empty() {
                        // Keep nobits for .bss-like names unless a type says otherwise.
                    }
                    for &c in s {
                        flags |= match c {
                            b'a' => SHF_ALLOC,
                            b'w' => SHF_WRITE,
                            b'x' => SHF_EXECINSTR,
                            b'M' => SHF_MERGE,
                            b'S' => SHF_STRINGS,
                            b'G' => SHF_GROUP,
                            b'T' => SHF_TLS,
                            b'R' => SHF_GNU_RETAIN,
                            b'e' => SHF_EXCLUDE,
                            b'd' | b'?' => 0,
                            _ => return Err(format!("unsupported section flag `{}`", c as char)),
                        };
                    }
                    if p.eat(",") {
                        if p.eat("@") || p.eat("%") {
                            let t = p.ident()?;
                            ty = match KeywordBuf::default().lowercase(t).as_ref() {
                                "progbits" => SHT_PROGBITS,
                                "nobits" => SHT_NOBITS,
                                "note" => SHT_NOTE,
                                "init_array" => SHT_INIT_ARRAY,
                                "fini_array" => SHT_FINI_ARRAY,
                                "preinit_array" => SHT_PREINIT_ARRAY,
                                "unwind" => SHT_X86_64_UNWIND,
                                other => return Err(format!("unsupported section type `{other}`")),
                            };
                        } else if let Some(Tok::Str(t)) = p.peek() {
                            p.i += 1;
                            ty = match t.as_slice() {
                                b"progbits" => SHT_PROGBITS,
                                b"nobits" => SHT_NOBITS,
                                b"note" => SHT_NOTE,
                                _ => return Err("unsupported section type".to_string()),
                            };
                        } else {
                            return Err(format!("expected section type{}", p.near()));
                        }
                        if flags & SHF_MERGE != 0 {
                            p.expect(",")?;
                            entsize = p.const_expr(self)? as u64;
                        }
                        if flags & SHF_GROUP != 0 {
                            p.expect(",")?;
                            group = Some(p.ident()?);
                            if p.eat(",") {
                                let kind = p.ident()?;
                                if !kind.eq_ignore_ascii_case("comdat") {
                                    return Err(format!("unsupported group kind `{kind}`"));
                                }
                            }
                        }
                    } else if flags & (SHF_MERGE | SHF_GROUP) != 0 {
                        return Err("section flags `M`/`G` need a type and extra arguments".to_string());
                    }
                }
                _ => {
                    let _subsection = p.const_expr(self)?;
                }
            }
        }
        p.end()?;
        let i = self.section(name, ty, flags, entsize, group);
        if push {
            self.stack.push((self.cur, self.prev));
        }
        self.switch(i);
        Ok(())
    }

    fn align_directive(&mut self, p: &mut P, mode: u8) -> R<()> {
        // mode 0: power of two; 1: bytes.
        let n = if p.at_end() { 0 } else { p.const_expr(self)? };
        let mut fill = None;
        let mut max = None;
        if p.eat(",") {
            if !p.is_p(",") && !p.at_end() {
                fill = Some(p.const_expr(self)? as u8);
            }
            if p.eat(",") {
                max = Some(p.const_expr(self)? as u64);
            }
        }
        p.end()?;
        let align = if mode == 0 {
            if !(0..=31).contains(&n) {
                return Err(format!("alignment too large: 2^{n}"));
            }
            1u64 << n
        } else {
            if n < 0 || (n != 0 && (n as u64).count_ones() != 1) {
                return Err(format!("alignment not a power of 2: {n}"));
            }
            n as u64
        };
        self.align(align, fill, max);
        Ok(())
    }

    fn directive(&mut self, name: &str, p: &mut P<'a>) -> R<()> {
        if name.starts_with(".cfi_") {
            return self.cfi_directive(name, p);
        }
        let x86 = self.x86();
        match name {
            ".text" | ".data" | ".bss" => {
                if !p.at_end() {
                    p.const_expr(self)?;
                }
                p.end()?;
                let i = self.sec_idx[&(name.into(), None)];
                self.switch(i);
            }
            ".section" => self.section_directive(p, false)?,
            ".pushsection" => self.section_directive(p, true)?,
            ".popsection" => {
                p.end()?;
                let (cur, prev) = self.stack.pop().ok_or(".popsection without .pushsection")?;
                self.cur = cur;
                self.prev = prev;
            }
            ".previous" => {
                p.end()?;
                std::mem::swap(&mut self.cur, &mut self.prev);
            }
            ".globl" | ".global" => self.sym_list(p, |s| s.bind = Bind::Global)?,
            ".weak" => self.sym_list(p, |s| s.bind = Bind::Weak)?,
            ".local" => self.sym_list(p, |s| s.bind = Bind::Local)?,
            ".hidden" => self.sym_list(p, |s| s.vis = 2)?,
            ".protected" => self.sym_list(p, |s| s.vis = 3)?,
            ".internal" => self.sym_list(p, |s| s.vis = 1)?,
            ".extern" => self.sym_list(p, |_| {})?,
            ".type" => {
                let sym = p.ident()?;
                p.eat(",");
                let kind = match p.peek() {
                    Some(Tok::P("@" | "%" | "#")) => {
                        p.i += 1;
                        Cow::Borrowed(p.ident()?)
                    }
                    Some(Tok::Str(s)) => {
                        p.i += 1;
                        String::from_utf8_lossy(s)
                    }
                    _ => Cow::Borrowed(p.ident()?),
                };
                p.end()?;
                let ty = match KeywordBuf::default().lowercase(&kind).as_ref() {
                    "function" | "stt_func" => STT_FUNC,
                    "object" | "stt_object" => STT_OBJECT,
                    "tls_object" | "stt_tls" => STT_TLS,
                    "notype" | "stt_notype" => STT_NOTYPE,
                    "common" | "stt_common" => STT_COMMON,
                    "gnu_indirect_function" | "stt_gnu_ifunc" => STT_GNU_IFUNC,
                    other => return Err(format!("unrecognized symbol type `{other}`")),
                };
                let id = self.intern(sym);
                self.syms[id].ty = ty;
            }
            ".size" => {
                let sym = p.ident()?;
                p.expect(",")?;
                let e = p.expr(self)?;
                p.end()?;
                self.intern_expr(&e);
                let id = self.intern(sym);
                self.syms[id].size = Some((e, self.line));
            }
            ".set" | ".equ" | ".equiv" => {
                let sym = p.ident()?;
                p.expect(",")?;
                let e = p.expr(self)?;
                p.end()?;
                if name == ".equiv"
                    && self
                        .sym_idx
                        .get(sym)
                        .is_some_and(|&id| !matches!(self.syms[id].def, Def::Undef))
                {
                    return Err(format!("symbol `{sym}` is already defined"));
                }
                self.set_symbol(sym, e);
            }
            ".align" => self.align_directive(p, if x86 { 1 } else { 0 })?,
            ".p2align" => self.align_directive(p, 0)?,
            ".balign" => self.align_directive(p, 1)?,
            ".byte" => self.data(p, 1)?,
            ".short" | ".hword" | ".2byte" | ".value" => self.data(p, 2)?,
            ".word" => self.data(p, if x86 { 2 } else { 4 })?,
            ".long" | ".int" | ".4byte" => self.data(p, 4)?,
            ".quad" | ".8byte" | ".xword" | ".dword" => self.data(p, 8)?,
            ".inst" if !x86 => {
                loop {
                    let v = p.const_expr(self)?;
                    self.align_insn();
                    self.mark(true);
                    let s = &mut self.secs[self.cur];
                    s.align = s.align.max(4);
                    self.emit(&(v as u32).to_le_bytes());
                    if !p.eat(",") {
                        break;
                    }
                }
                p.end()?;
            }
            ".ascii" | ".asciz" | ".string" => {
                self.mark(false);
                loop {
                    match p.peek() {
                        Some(Tok::Str(s)) => {
                            p.i += 1;
                            self.emit(s);
                            while let Some(Tok::Str(more)) = p.peek() {
                                p.i += 1;
                                self.emit(more);
                            }
                            if name != ".ascii" {
                                self.emit(&[0]);
                            }
                        }
                        None => break,
                        _ => return Err(format!("expected string{}", p.near())),
                    }
                    if !p.eat(",") {
                        break;
                    }
                }
                p.end()?;
            }
            ".zero" | ".skip" | ".space" => {
                let n = p.const_expr(self)?;
                let fill = if p.eat(",") { p.const_expr(self)? as u8 } else { 0 };
                p.end()?;
                if n < 0 {
                    return Err(format!("`{name}` size is negative"));
                }
                if n > 0 {
                    self.mark_fill();
                } else {
                    self.mark(false);
                }
                self.emit_fill(n as u64, fill);
            }
            ".fill" => {
                let repeat = p.const_expr(self)?;
                let size = if p.eat(",") { p.const_expr(self)? } else { 1 };
                let val = if p.eat(",") { p.const_expr(self)? } else { 0 };
                p.end()?;
                if repeat < 0 || !(0..=8).contains(&size) {
                    return Err("bad `.fill` repeat or size".to_string());
                }
                if repeat.saturating_mul(size) as u64 > MAX_SECTION {
                    return Err("`.fill` is too large".to_string());
                }
                if repeat > 0 && size > 0 {
                    self.mark_fill();
                } else {
                    self.mark(false);
                }
                for _ in 0..repeat {
                    self.emit(&val.to_le_bytes()[..size as usize]);
                }
            }
            ".float" | ".single" | ".double" => {
                self.mark(false);
                loop {
                    let v = Self::float(p)?;
                    if name == ".double" {
                        self.emit(&v.to_le_bytes());
                    } else {
                        self.emit(&(v as f32).to_le_bytes());
                    }
                    if !p.eat(",") {
                        break;
                    }
                }
                p.end()?;
            }
            ".uleb128" | ".sleb128" => {
                self.mark(false);
                loop {
                    let mut v = p.const_expr(self)?;
                    let mut out = Vec::new();
                    if name == ".uleb128" {
                        let mut u = v as u64;
                        loop {
                            let b = (u & 0x7f) as u8;
                            u >>= 7;
                            out.push(if u != 0 { b | 0x80 } else { b });
                            if u == 0 {
                                break;
                            }
                        }
                    } else {
                        loop {
                            let b = (v & 0x7f) as u8;
                            v >>= 7;
                            let done = (v == 0 && b & 0x40 == 0) || (v == -1 && b & 0x40 != 0);
                            out.push(if done { b } else { b | 0x80 });
                            if done {
                                break;
                            }
                        }
                    }
                    self.emit(&out);
                    if !p.eat(",") {
                        break;
                    }
                }
                p.end()?;
            }
            ".comm" | ".lcomm" => {
                let sym = p.ident()?;
                p.expect(",")?;
                let size = p.const_expr(self)?;
                let align = if p.eat(",") { Some(p.const_expr(self)?) } else { None };
                p.end()?;
                if size < 0 || align.is_some_and(|a| a <= 0 || (a as u64).count_ones() != 1) {
                    return Err(format!("bad `{name}` size or alignment"));
                }
                let id = self.intern(sym);
                if !matches!(self.syms[id].def, Def::Undef | Def::Common { .. }) {
                    return Err(format!("symbol `{sym}` is already defined"));
                }
                if name == ".lcomm" || self.syms[id].bind == Bind::Local {
                    let natural = match size {
                        8.. => 8,
                        4.. => 4,
                        2.. => 2,
                        _ => 1,
                    };
                    let align = align.map_or(natural, |a| a as u64);
                    self.syms[id].def = Def::Pending;
                    if self.syms[id].ty == STT_NOTYPE {
                        self.syms[id].ty = STT_OBJECT;
                    }
                    if self.syms[id].size.is_none() {
                        self.syms[id].size = Some((Expr::Num(size), self.line));
                    }
                    // The alignment in front of the symbol switches `.bss` to the data
                    // state now, even though the storage is laid out at the end.
                    let bss_idx = self.sec_idx[&(".bss".into(), None)];
                    let bss = &mut self.secs[bss_idx];
                    bss.align = bss.align.max(align);
                    let marks = self.arch == Arch::Aarch64 && align > 1 && bss.map != 2;
                    if marks {
                        bss.map = 2;
                    }
                    self.lcomm.push(Lcomm { sym: id, size: size as u64, align, marks });
                } else {
                    self.syms[id].def =
                        Def::Common { size: size as u64, align: align.map_or(1, |a| a as u64) };
                }
            }
            ".file" => {
                if let (Some(Tok::Str(s)), None) = (p.peek(), p.peek_at(1)) {
                    self.file = Some(String::from_utf8_lossy(s).into_owned());
                }
            }
            ".tlsdesccall" if !x86 => {
                let e = p.expr(self)?;
                p.end()?;
                self.place(0, FixKind::Reloc { rtype: 569, adj: 0, adjust: false }, e);
            }
            ".ident" | ".loc" | ".arch" | ".arch_extension" | ".cpu" | ".code64" | ".att_syntax"
            | ".addrsig" | ".addrsig_sym" | ".gnu_attribute" | ".variant_pcs" | ".end"
            | ".ltorg" | ".pool" | ".loc_mark_labels" | ".func" | ".endfunc" | ".warning"
            | ".list" | ".nolist" | ".eject" | ".title" | ".sbttl" | ".psize" | ".linkonce" => {}
            ".err" | ".error" => {
                let msg = match p.peek() {
                    Some(Tok::Str(s)) => String::from_utf8_lossy(s).into_owned(),
                    _ => ".err encountered".to_string(),
                };
                return Err(msg);
            }
            ".intel_syntax" => return Err("Intel syntax is not supported (AT&T only)".to_string()),
            ".macro" | ".endm" | ".irp" | ".irpc" | ".include" | ".incbin" | ".org" | ".endr" => {
                return Err(format!("directive `{name}` is not supported"));
            }
            _ => return Err(format!("unknown directive `{name}`")),
        }
        Ok(())
    }

    // ----- layout and output ----------------------------------------------------------

    fn assign(&mut self, si: usize) -> u64 {
        let s = &mut self.secs[si];
        if s.ty == SHT_NOBITS {
            return s.nobits;
        }
        let mut a = 0u64;
        for f in &mut s.frags {
            f.addr = a;
            a += f.fixed.len() as u64;
            match &f.tail {
                Tail::None => {}
                Tail::Align { align, max, .. } => {
                    let pad = (align - a % align) % align;
                    if max.is_none_or(|m| pad <= m) {
                        a += pad;
                    }
                }
                Tail::Jump { cc, long, .. } => {
                    a += match (long, cc) {
                        (false, _) => 2,
                        (true, None) => 5,
                        (true, Some(_)) => 6,
                    }
                }
            }
        }
        a
    }

    /// Address of a relaxable jump's target when GNU as resolves it at assembly time:
    /// defined in this section, not weak, and not an explicit `@PLT` reference to a
    /// global (without `-mshared`, global symbols are not treated as preemptible).
    fn jump_target(&self, si: usize, target: &Expr) -> Option<i64> {
        let l = self.lin(target, true, 0).ok()?;
        let [(id, 1)] = l.terms.as_slice() else { return None };
        let s = &self.syms[*id];
        match s.def {
            Def::At(loc)
                if loc.sec == si
                    && s.bind != Bind::Weak
                    && !(s.bind == Bind::Global && target.spec() == Some("PLT")) =>
            {
                Some(self.addr(loc) as i64 + l.k)
            }
            _ => None,
        }
    }

    fn relax(&mut self, si: usize) {
        loop {
            self.assign(si);
            let mut grow = Vec::new();
            for (fi, f) in self.secs[si].frags.iter().enumerate() {
                if let Tail::Jump { target, long: false, .. } = &f.tail {
                    let end = f.addr as i64 + f.fixed.len() as i64 + 2;
                    let ok = self
                        .jump_target(si, target)
                        .is_some_and(|t| i8::try_from(t - end).is_ok());
                    if !ok {
                        grow.push(fi);
                    }
                }
            }
            if grow.is_empty() {
                break;
            }
            for fi in grow {
                if let Tail::Jump { long, .. } = &mut self.secs[si].frags[fi].tail {
                    *long = true;
                }
            }
        }
    }

    fn render(&mut self, si: usize) -> Vec<u8> {
        let size = self.assign(si);
        if self.secs[si].ty == SHT_NOBITS {
            return Vec::new();
        }
        let code = self.secs[si].flags & SHF_EXECINSTR != 0;
        let arch = self.arch;
        let mut data = Vec::with_capacity(size as usize);
        let mut jumps = Vec::new();
        for (fi, f) in self.secs[si].frags.iter().enumerate() {
            data.extend_from_slice(&f.fixed);
            match &f.tail {
                Tail::None => {}
                Tail::Align { align, fill, max, lead } => {
                    let a = data.len() as u64;
                    let pad = (align - a % align) % align;
                    if max.is_none_or(|m| pad <= m) {
                        data.extend_from_slice(&fill_bytes(arch, code, pad, *fill, *lead));
                    }
                }
                Tail::Jump { cc, target, long, line } => {
                    let base = f.fixed.len() as u64;
                    let (oplen, size) = match (long, cc) {
                        (false, None) => {
                            data.extend_from_slice(&[0xeb, 0]);
                            (1, 1)
                        }
                        (false, Some(c)) => {
                            data.extend_from_slice(&[0x70 + c, 0]);
                            (1, 1)
                        }
                        (true, None) => {
                            data.extend_from_slice(&[0xe9, 0, 0, 0, 0]);
                            (1, 4)
                        }
                        (true, Some(c)) => {
                            data.extend_from_slice(&[0x0f, 0x80 + c, 0, 0, 0, 0]);
                            (2, 4)
                        }
                    };
                    jumps.push((fi, base + oplen, size, target.clone(), *line));
                }
            }
        }
        for (fi, off, size, target, line) in jumps {
            // GNU as marks 32-bit branches to symbols that may be preempted with PLT32
            // (only for a bare symbol: `jmp sym+4` gets PC32).
            let plt = target.spec() == Some("PLT")
                || self.lin(&target, true, 0).is_ok_and(|l| match l.terms.as_slice() {
                    [(id, 1)] if l.k == 0 => {
                        let s = &self.syms[*id];
                        matches!(s.def, Def::Undef | Def::Common { .. })
                            || matches!(s.bind, Bind::Global | Bind::Weak)
                    }
                    _ => false,
                });
            let any_binding = self.jump_target(si, &target).is_some();
            self.fixups.push(Placed {
                loc: Loc { sec: si, frag: fi, off },
                line,
                kind: FixKind::X86Pc { size, adj: -(size as i64), plt, any_binding },
                expr: target,
            });
        }
        data
    }

    /// Pick the relocation target for symbol `id`, converting local symbols into
    /// `section + offset` the way GNU as does.
    fn target(&mut self, id: usize, addend: i64, adjust: bool, pcrel: bool) -> (RelocTarget, i64) {
        let s = &self.syms[id];
        if let Def::At(loc) = s.def
            && adjust
            && !matches!(s.bind, Bind::Global | Bind::Weak)
        {
            let sec = &self.secs[loc.sec];
            let merge = sec.flags & SHF_MERGE != 0;
            let keep = sec.flags & SHF_TLS != 0
                || (merge && addend != 0)
                || (merge && pcrel && self.arch == Arch::X86_64);
            if !keep {
                return (RelocTarget::Section(loc.sec), addend.wrapping_add(self.addr(loc) as i64));
            }
        }
        self.syms[id].in_reloc = true;
        (RelocTarget::Symbol(id), addend)
    }

    fn has_undef_local(&self, e: &Expr, depth: u32) -> bool {
        if depth > 64 {
            return false;
        }
        match e {
            Expr::Num(_) => false,
            Expr::Sym(name, _) => match self.sym_idx.get(name.as_ref()).map(|&id| &self.syms[id].def) {
                Some(Def::Undef) | None => name.contains('\u{2}'),
                Some(Def::Expr(e2)) => self.has_undef_local(e2, depth + 1),
                _ => false,
            },
            Expr::Un(_, a) => self.has_undef_local(a, depth + 1),
            Expr::Bin(_, a, b) => {
                self.has_undef_local(a, depth + 1) || self.has_undef_local(b, depth + 1)
            }
        }
    }

    fn resolve(&mut self, f: &Placed, data: &mut [Vec<u8>], relocs: &mut [Vec<Reloc>]) -> R<()> {
        if self.has_undef_local(&f.expr, 0) {
            return Ok(());
        }
        let si = f.loc.sec;
        let p_addr = self.addr(f.loc);
        let l = self.lin(&f.expr, true, 0)?;
        let x86 = self.x86();
        // Classify the value: constant, symbol + k, or (symbol - here-ish) + k.
        let (sym, k, diff) = match l.terms.as_slice() {
            [] => (None, l.k, false),
            [(s, 1)] => (Some(*s), l.k, false),
            [(a, ca), (b, cb)] if ca * cb == -1 => {
                let (s, t) = if *ca == 1 { (*a, *b) } else { (*b, *a) };
                match self.syms[t].def {
                    Def::At(lt) if lt.sec == si => {
                        (Some(s), l.k.wrapping_add(p_addr as i64 - self.addr(lt) as i64), true)
                    }
                    _ => {
                        return Err(format!(
                            "can't resolve `{}` - `{}`: subtrahend is not in this section",
                            self.syms[s].name, self.syms[t].name
                        ));
                    }
                }
            }
            _ => return Err("expression is too complex for a relocation".to_string()),
        };
        let patch = |data: &mut [Vec<u8>], v: i64, size: usize| {
            let at = p_addr as usize;
            data[si][at..at + size].copy_from_slice(&v.to_le_bytes()[..size]);
        };
        // Is `sym` a local symbol of this very section (resolvable PC-relative distance)?
        let local_here = |a: &Asm, s: usize| match a.syms[s].def {
            Def::At(loc) if loc.sec == si && !matches!(a.syms[s].bind, Bind::Global | Bind::Weak) => {
                Some(a.addr(loc) as i64)
            }
            _ => None,
        };
        let mut emit = |a: &mut Asm, rtype: u32, s: usize, addend: i64, adjust: bool, pcrel: bool| {
            if is_tls_reloc(a.arch, rtype) {
                a.syms[s].tls = true;
            }
            let (target, addend) = a.target(s, addend, adjust, pcrel);
            relocs[si].push(Reloc { offset: p_addr, rtype, target, addend });
        };
        match f.kind {
            FixKind::Abs { size, signed32 } => {
                let Some(s) = sym else {
                    if signed32 && !fits_signed(k, 4) || !fits_any(k, size) && !diff {
                        return Err(format!("value {k:#x} does not fit in {size} byte(s)"));
                    }
                    patch(data, k, size as usize);
                    return Ok(());
                };
                let rtype = match (x86, diff, size) {
                    (true, false, 8) => 1,
                    (true, false, 4) => {
                        if signed32 {
                            11
                        } else {
                            10
                        }
                    }
                    (true, false, 2) => 12,
                    (true, false, 1) => 14,
                    (true, true, 8) => 24,
                    (true, true, 4) => 2,
                    (true, true, 2) => 13,
                    (true, true, 1) => 15,
                    (false, false, 8) => 257,
                    (false, false, 4) => 258,
                    (false, false, 2) => 259,
                    (false, true, 8) => 260,
                    (false, true, 4) => 261,
                    (false, true, 2) => 262,
                    _ => return Err(format!("no {size}-byte relocation for this target")),
                };
                emit(self, rtype, s, k, true, diff);
            }
            FixKind::X86Pc { size, adj, plt, any_binding } => {
                let Some(s) = sym.filter(|_| !diff) else {
                    return Err("PC-relative operand must be `symbol + constant`".to_string());
                };
                let a = k.wrapping_add(adj);
                let here = match self.syms[s].def {
                    Def::At(loc) if any_binding && loc.sec == si => Some(self.addr(loc) as i64),
                    _ => local_here(self, s),
                };
                // A symbol that turned out to be a plain local definition elsewhere
                // needs no PLT32 marker: GNU as emits PC32 against its section.
                let local_def = matches!(self.syms[s].def, Def::At(_))
                    && !matches!(self.syms[s].bind, Bind::Global | Bind::Weak);
                if let Some(t) = here {
                    let v = t.wrapping_add(a).wrapping_sub(p_addr as i64);
                    if !fits_signed(v, size) {
                        return Err(format!("PC-relative target out of range ({v} bytes)"));
                    }
                    patch(data, v, size as usize);
                } else if plt && size == 4 && !local_def {
                    emit(self, 4, s, a, false, true);
                } else {
                    let rtype = match size {
                        1 => 15,
                        2 => 13,
                        4 => 2,
                        _ => 24,
                    };
                    emit(self, rtype, s, a, true, true);
                }
            }
            FixKind::A64Pc { rtype, field } => {
                let Some(s) = sym.filter(|_| !diff) else {
                    return Err("PC-relative operand must be `symbol + constant`".to_string());
                };
                if let Some(t) = local_here(self, s) {
                    let v = t.wrapping_add(k).wrapping_sub(p_addr as i64);
                    let (bits, shift) = match field {
                        A64Field::Imm26 => (26, 2),
                        A64Field::Imm19 => (19, 2),
                        A64Field::Imm14 => (14, 2),
                        A64Field::Adr21 => (21, 0),
                    };
                    if shift == 2 && v & 3 != 0 {
                        return Err("branch target is not a multiple of 4".to_string());
                    }
                    let lim = 1i64 << (bits + shift - 1);
                    if v < -lim || v >= lim {
                        return Err(format!("PC-relative target out of range ({v} bytes)"));
                    }
                    let at = p_addr as usize;
                    let mut w = u32::from_le_bytes(data[si][at..at + 4].try_into().expect("4 bytes"));
                    let imm = ((v >> shift) as u32) & ((1u32 << bits) - 1);
                    w |= match field {
                        A64Field::Imm26 => imm,
                        A64Field::Imm19 | A64Field::Imm14 => imm << 5,
                        A64Field::Adr21 => ((imm & 3) << 29) | ((imm >> 2) << 5),
                    };
                    data[si][at..at + 4].copy_from_slice(&w.to_le_bytes());
                } else {
                    emit(self, rtype, s, k, true, true);
                }
            }
            FixKind::Reloc { rtype, adj, adjust } => {
                let Some(s) = sym.filter(|_| !diff) else {
                    return Err("relocated operand must be `symbol + constant`".to_string());
                };
                emit(self, rtype, s, k.wrapping_add(adj), adjust, false);
            }
        }
        Ok(())
    }

    /// Lay out the deferred `.lcomm` storage and settle the AArch64 mapping symbols.
    fn finish_mapping(&mut self) {
        let a64 = self.arch == Arch::Aarch64;
        let (cur, prev) = (self.cur, self.prev);
        if a64 {
            // GNU as closes every section with an alignment, which forces a mapping state.
            for si in 0..self.secs.len() {
                self.cur = si;
                let (code, off) = (self.is_code(), self.cur_loc().off);
                self.map_state(code, off);
            }
        }
        let bss = self.sec_idx[&(".bss".into(), None)];
        self.cur = bss;
        for l in std::mem::take(&mut self.lcomm) {
            let start = self.secs[bss].nobits;
            if !self.room((l.align - start % l.align) % l.align + l.size) {
                break;
            }
            self.secs[bss].nobits += (l.align - start % l.align) % l.align;
            if l.marks {
                self.map_sym(bss, start, false);
            }
            self.syms[l.sym].def = Def::At(self.cur_loc());
            self.secs[bss].nobits += l.size;
        }
        (self.cur, self.prev) = (cur, prev);
        if a64 {
            // A mapping symbol at the very end of a section marks nothing.
            for s in &mut self.secs {
                let end = if s.ty == SHT_NOBITS { s.nobits } else { s.frags[0].fixed.len() as u64 };
                s.maps.retain(|&(off, _)| off != end);
            }
        }
    }

    fn cfi_reg_by_name(arch: Arch, raw: &str) -> Option<u16> {
        let mut buf = KeywordBuf::default();
        let s = buf.lowercase(raw);
        match arch {
            Arch::Aarch64 => {
                match s.as_ref() {
                    "fp" => return Some(29),
                    "lr" => return Some(30),
                    "sp" | "wsp" => return Some(31),
                    "ip0" => return Some(16),
                    "ip1" => return Some(17),
                    _ => {}
                }
                if s.len() >= 2 && s.len() <= 3 && s.is_char_boundary(1) {
                    let (p, rest) = s.split_at(1);
                    if (rest.len() == 1 || !rest.starts_with('0'))
                        && rest.bytes().all(|b| b.is_ascii_digit())
                        && let Ok(n) = rest.parse::<u16>()
                    {
                        return match p {
                            "x" | "w" if n <= 30 => Some(n),
                            "q" | "d" | "s" | "h" | "b" if n <= 31 => Some(64 + n),
                            _ => None,
                        };
                    }
                }
                None
            }
            Arch::X86_64 => match s.as_ref() {
                "rax" => Some(0),
                "rdx" => Some(1),
                "rcx" => Some(2),
                "rbx" => Some(3),
                "rsi" => Some(4),
                "rdi" => Some(5),
                "rbp" => Some(6),
                "rsp" => Some(7),
                "rip" => Some(16),
                _ => {
                    if let Some(rest) = s.strip_prefix("xmm").or_else(|| s.strip_prefix("ymm"))
                        && !rest.is_empty()
                        && (rest.len() == 1 || !rest.starts_with('0'))
                        && rest.bytes().all(|b| b.is_ascii_digit())
                        && let Ok(n) = rest.parse::<u16>()
                        && n <= 15
                    {
                        return Some(17 + n);
                    }
                    if let Some(rest) = s.strip_prefix('r')
                        && !rest.is_empty()
                        && (rest.len() == 1 || !rest.starts_with('0'))
                        && rest.bytes().all(|b| b.is_ascii_digit())
                        && let Ok(n) = rest.parse::<u16>()
                        && (8..=15).contains(&n)
                    {
                        return Some(n);
                    }
                    None
                }
            },
        }
    }

    fn cfi_reg(&mut self, p: &mut P) -> R<u16> {
        if self.x86() && p.eat("%") {
            let name = p.ident()?;
            return Self::cfi_reg_by_name(Arch::X86_64, name)
                .ok_or_else(|| format!("unknown CFI register `%{name}`"));
        }
        if let Some(Tok::Ident(s)) = p.peek()
            && self.abs_now(s).is_none()
            && let Some(r) = Self::cfi_reg_by_name(self.arch, s)
        {
            p.i += 1;
            return Ok(r);
        }
        let v = p.const_expr(self)?;
        u16::try_from(v).map_err(|_| format!("CFI register number {v} out of range"))
    }

    fn push_cfi_op(&mut self, op: CfiOp) -> R<()> {
        let loc = self.cur_loc();
        let line = self.line;
        let Some(open) = self.cfi_open.as_mut() else {
            return Err("CFI directive outside of `.cfi_startproc`".to_string());
        };
        if loc.sec != open.sec {
            return Err("CFI directive in a different section from `.cfi_startproc`".to_string());
        }
        open.ops.push((loc, line, op));
        Ok(())
    }

    fn cfi_directive(&mut self, name: &str, p: &mut P<'a>) -> R<()> {
        use gpucc_ehframe::CfaInstruction;
        match name {
            ".cfi_sections" => {
                if self.cfi_open.is_some() {
                    return Err("`.cfi_sections` cannot be used inside `.cfi_startproc`".to_string());
                }
                let mut want_eh = false;
                if !p.at_end() {
                    loop {
                        let sec = p.ident()?;
                        match sec {
                            ".eh_frame" => want_eh = true,
                            ".debug_frame" => {}
                            other => {
                                return Err(format!("unsupported `.cfi_sections` target `{other}`"));
                            }
                        }
                        if !p.eat(",") {
                            break;
                        }
                    }
                }
                p.end()?;
                self.cfi_want_eh = want_eh;
                Ok(())
            }
            ".cfi_startproc" => {
                if self.cfi_open.is_some() {
                    return Err("previous `.cfi_startproc` was not closed with `.cfi_endproc`".to_string());
                }
                if self.secs[self.cur].ty == SHT_NOBITS {
                    return Err("`.cfi_startproc` in a nobits section".to_string());
                }
                let mut simple = false;
                if !p.at_end() {
                    let kw = p.ident()?;
                    if kw.eq_ignore_ascii_case("simple") {
                        simple = true;
                    } else {
                        return Err(format!("unexpected `.cfi_startproc` argument `{kw}`"));
                    }
                }
                p.end()?;
                let entry_cfa = if simple {
                    0
                } else {
                    match self.arch {
                        Arch::Aarch64 => 0,
                        Arch::X86_64 => 8,
                    }
                };
                self.cfi_open = Some(CfiOpen {
                    sec: self.cur,
                    start: self.cur_loc(),
                    start_line: self.line,
                    simple,
                    signal_frame: false,
                    b_key_frame: false,
                    return_column: None,
                    personality: None,
                    lsda: None,
                    cfa_offset: entry_cfa,
                    cfa_stack: Vec::new(),
                    ops: Vec::new(),
                });
                Ok(())
            }
            ".cfi_endproc" => {
                p.end()?;
                let Some(open) = self.cfi_open.take() else {
                    return Err("`.cfi_endproc` without matching `.cfi_startproc`".to_string());
                };
                if self.cur != open.sec {
                    return Err("`.cfi_endproc` in a different section from `.cfi_startproc`".to_string());
                }
                self.cfi_procs.push(CfiProc {
                    sec: open.sec,
                    start: open.start,
                    end: self.cur_loc(),
                    start_line: open.start_line,
                    simple: open.simple,
                    signal_frame: open.signal_frame,
                    b_key_frame: open.b_key_frame,
                    return_column: open.return_column,
                    personality: open.personality,
                    lsda: open.lsda,
                    ops: open.ops,
                });
                Ok(())
            }
            ".cfi_def_cfa" => {
                let reg = self.cfi_reg(p)?;
                p.expect(",")?;
                let offset = p.const_expr(self)?;
                p.end()?;
                if let Some(open) = self.cfi_open.as_mut() {
                    open.cfa_offset = offset;
                }
                self.push_cfi_op(CfiOp::Insn(CfaInstruction::DefCfa { reg, offset }))
            }
            ".cfi_def_cfa_register" => {
                let reg = self.cfi_reg(p)?;
                p.end()?;
                self.push_cfi_op(CfiOp::Insn(CfaInstruction::DefCfaRegister(reg)))
            }
            ".cfi_def_cfa_offset" => {
                let offset = p.const_expr(self)?;
                p.end()?;
                if let Some(open) = self.cfi_open.as_mut() {
                    open.cfa_offset = offset;
                }
                self.push_cfi_op(CfiOp::Insn(CfaInstruction::DefCfaOffset(offset)))
            }
            ".cfi_adjust_cfa_offset" => {
                let delta = p.const_expr(self)?;
                p.end()?;
                let new_off = match self.cfi_open.as_mut() {
                    Some(open) => {
                        open.cfa_offset = open.cfa_offset.wrapping_add(delta);
                        open.cfa_offset
                    }
                    None => return Err("CFI directive outside of `.cfi_startproc`".to_string()),
                };
                self.push_cfi_op(CfiOp::Insn(CfaInstruction::DefCfaOffset(new_off)))
            }
            ".cfi_offset" => {
                let reg = self.cfi_reg(p)?;
                p.expect(",")?;
                let cfa_offset = p.const_expr(self)?;
                p.end()?;
                self.push_cfi_op(CfiOp::Insn(CfaInstruction::Offset { reg, cfa_offset }))
            }
            ".cfi_rel_offset" => {
                let reg = self.cfi_reg(p)?;
                p.expect(",")?;
                let rel = p.const_expr(self)?;
                p.end()?;
                let cur_cfa = self
                    .cfi_open
                    .as_ref()
                    .ok_or_else(|| "CFI directive outside of `.cfi_startproc`".to_string())?
                    .cfa_offset;
                self.push_cfi_op(CfiOp::Insn(CfaInstruction::Offset {
                    reg,
                    cfa_offset: rel.wrapping_sub(cur_cfa),
                }))
            }
            ".cfi_val_offset" => {
                let reg = self.cfi_reg(p)?;
                p.expect(",")?;
                let cfa_offset = p.const_expr(self)?;
                p.end()?;
                self.push_cfi_op(CfiOp::Insn(CfaInstruction::ValOffset { reg, cfa_offset }))
            }
            ".cfi_restore" => {
                let mut regs = Vec::new();
                loop {
                    regs.push(self.cfi_reg(p)?);
                    if !p.eat(",") {
                        break;
                    }
                }
                p.end()?;
                for reg in regs {
                    self.push_cfi_op(CfiOp::Insn(CfaInstruction::Restore(reg)))?;
                }
                Ok(())
            }
            ".cfi_undefined" => {
                let mut regs = Vec::new();
                loop {
                    regs.push(self.cfi_reg(p)?);
                    if !p.eat(",") {
                        break;
                    }
                }
                p.end()?;
                for reg in regs {
                    self.push_cfi_op(CfiOp::Insn(CfaInstruction::Undefined(reg)))?;
                }
                Ok(())
            }
            ".cfi_same_value" => {
                let mut regs = Vec::new();
                loop {
                    regs.push(self.cfi_reg(p)?);
                    if !p.eat(",") {
                        break;
                    }
                }
                p.end()?;
                for reg in regs {
                    self.push_cfi_op(CfiOp::Insn(CfaInstruction::SameValue(reg)))?;
                }
                Ok(())
            }
            ".cfi_register" => {
                let reg = self.cfi_reg(p)?;
                p.expect(",")?;
                let in_reg = self.cfi_reg(p)?;
                p.end()?;
                self.push_cfi_op(CfiOp::Insn(CfaInstruction::Register { reg, in_reg }))
            }
            ".cfi_remember_state" => {
                p.end()?;
                if let Some(open) = self.cfi_open.as_mut() {
                    open.cfa_stack.push(open.cfa_offset);
                }
                self.push_cfi_op(CfiOp::Insn(CfaInstruction::RememberState))
            }
            ".cfi_restore_state" => {
                p.end()?;
                match self.cfi_open.as_mut() {
                    Some(open) => {
                        let Some(prev) = open.cfa_stack.pop() else {
                            return Err("`.cfi_restore_state` without matching `.cfi_remember_state`".to_string());
                        };
                        open.cfa_offset = prev;
                    }
                    None => return Err("CFI directive outside of `.cfi_startproc`".to_string()),
                }
                self.push_cfi_op(CfiOp::Insn(CfaInstruction::RestoreState))
            }
            ".cfi_gnu_args_size" => {
                let sz = p.const_expr(self)?;
                p.end()?;
                if sz < 0 {
                    return Err("`.cfi_gnu_args_size` must not be negative".to_string());
                }
                self.push_cfi_op(CfiOp::Insn(CfaInstruction::GnuArgsSize(sz as u64)))
            }
            ".cfi_negate_ra_state" | ".cfi_window_save" => {
                p.end()?;
                self.push_cfi_op(CfiOp::Insn(CfaInstruction::NegateRaState))
            }
            ".cfi_b_key_frame" => {
                p.end()?;
                if self.arch != Arch::Aarch64 {
                    return Err("`.cfi_b_key_frame` is only supported on AArch64".to_string());
                }
                let Some(open) = self.cfi_open.as_mut() else {
                    return Err("CFI directive outside of `.cfi_startproc`".to_string());
                };
                open.b_key_frame = true;
                Ok(())
            }
            ".cfi_signal_frame" => {
                p.end()?;
                let Some(open) = self.cfi_open.as_mut() else {
                    return Err("CFI directive outside of `.cfi_startproc`".to_string());
                };
                open.signal_frame = true;
                Ok(())
            }
            ".cfi_return_column" => {
                let reg = self.cfi_reg(p)?;
                p.end()?;
                let Some(open) = self.cfi_open.as_mut() else {
                    return Err("CFI directive outside of `.cfi_startproc`".to_string());
                };
                open.return_column = Some(reg);
                Ok(())
            }
            ".cfi_escape" => {
                let mut raw = Vec::new();
                loop {
                    let b = p.const_expr(self)?;
                    if !(-0x80..=0xff).contains(&b) {
                        return Err(format!("`.cfi_escape` byte {b} out of range"));
                    }
                    raw.push(b as u8);
                    if !p.eat(",") {
                        break;
                    }
                }
                p.end()?;
                self.push_cfi_op(CfiOp::Escape(raw))
            }
            ".cfi_personality" | ".cfi_lsda" => {
                let enc = p.const_expr(self)?;
                if !(0..=0xff).contains(&enc) {
                    return Err(format!("`{name}` encoding {enc:#x} out of range"));
                }
                let enc = enc as u8;
                let entry = if enc == 0xff {
                    p.end()?;
                    None
                } else {
                    if Self::cfi_ptr_encoding(self.arch, enc).is_none() {
                        return Err(format!(
                            "`{name}` encoding {enc:#x} is not a supported DWARF pointer encoding"
                        ));
                    }
                    p.expect(",")?;
                    let expr = p.expr(self)?;
                    p.end()?;
                    self.intern_expr(&expr);
                    Some((enc, expr, self.line))
                };
                let Some(open) = self.cfi_open.as_mut() else {
                    return Err("CFI directive outside of `.cfi_startproc`".to_string());
                };
                if name == ".cfi_personality" {
                    open.personality = entry;
                } else {
                    open.lsda = entry;
                }
                Ok(())
            }
            _ => Err(format!("unsupported CFI directive `{name}`")),
        }
    }

    /// Decode a DWARF `DW_EH_PE_*` pointer encoding into `(byte_size, reloc_type, is_pcrel)`.
    fn cfi_ptr_encoding(arch: Arch, enc: u8) -> Option<(usize, u32, bool)> {
        let pcrel = match enc & 0x70 {
            0x00 => false,
            0x10 => true,
            _ => return None,
        };
        let size = match enc & 0x0f {
            0x00 | 0x04 | 0x0c => 8,
            0x03 | 0x0b => 4,
            0x02 | 0x0a => 2,
            _ => return None,
        };
        let rtype = match (arch, pcrel, size) {
            (Arch::X86_64, false, 8) => 1,
            (Arch::X86_64, true, 8) => 24,
            (Arch::X86_64, false, 4) => 10,
            (Arch::X86_64, true, 4) => 2,
            (Arch::X86_64, false, 2) => 12,
            (Arch::X86_64, true, 2) => 13,
            (Arch::Aarch64, false, 8) => 257,
            (Arch::Aarch64, true, 8) => 260,
            (Arch::Aarch64, false, 4) => 258,
            (Arch::Aarch64, true, 4) => 261,
            (Arch::Aarch64, false, 2) => 259,
            (Arch::Aarch64, true, 2) => 262,
            _ => unreachable!(),
        };
        Some((size, rtype, pcrel))
    }

    fn resolve_cfi_sym_reloc(
        &mut self,
        expr: &Expr,
        line: usize,
        offset: u64,
        rtype: u32,
        pcrel: bool,
    ) -> Option<Reloc> {
        match self.lin(expr, true, 0) {
            Ok(l) => match l.terms.as_slice() {
                [(sym_id, 1)] => {
                    let (target, addend) = self.target(*sym_id, l.k, true, pcrel);
                    Some(Reloc { offset, rtype, target, addend })
                }
                _ => {
                    self.line = line;
                    self.err("CFI pointer operand must be `symbol + constant`");
                    None
                }
            },
            Err(e) => {
                self.line = line;
                self.err(e);
                None
            }
        }
    }

    /// Build `.eh_frame` bytes and `.rela.eh_frame` relocations from collected `.cfi_startproc`
    /// procedures using `gpucc-ehframe`.
    fn build_eh_frame(&mut self) -> Option<(Vec<u8>, Vec<Reloc>)> {
        use gpucc_ehframe::cie_fde::{DW_CFA_NOP, RECORD_ALIGN};
        use gpucc_ehframe::leb128::{DW_EH_PE_PCREL_SDATA4, write_sleb128, write_uleb128};
        use gpucc_ehframe::{CfaInstruction, CfiProgram, EhFrameBuilder, FdeSpec, SymbolRef};

        if !self.cfi_want_eh || self.cfi_procs.is_empty() {
            return None;
        }
        if self.secs.iter().any(|s| s.name == ".eh_frame") {
            return None;
        }
        let eh_arch = match self.arch {
            Arch::Aarch64 => gpucc_ehframe::Arch::Aarch64,
            Arch::X86_64 => gpucc_ehframe::Arch::X86_64,
        };
        let procs = std::mem::take(&mut self.cfi_procs);

        // Fast path through `gpucc_ehframe::EhFrameBuilder` + `CfiProgram` when all procedures
        // use the standard "zR" CIE with non-empty, instruction-aligned bodies.
        let standard_zr = procs.iter().all(|pr| {
            let start = self.addr(pr.start);
            let end = self.addr(pr.end);
            end > start
                && !pr.simple
                && !pr.signal_frame
                && !pr.b_key_frame
                && pr.return_column.is_none()
                && pr.personality.is_none()
                && pr.lsda.is_none()
                && pr.ops.iter().all(|(loc, _, op)| {
                    matches!(op, CfiOp::Insn(_))
                        && (self.addr(*loc).saturating_sub(start)) % u64::from(eh_arch.code_align()) == 0
                })
        });

        if standard_zr {
            let mut builder = EhFrameBuilder::new(eh_arch);
            let mut fde_targets: Vec<(usize, i64)> = Vec::with_capacity(procs.len());
            for pr in &procs {
                let start = self.addr(pr.start);
                let end = self.addr(pr.end);
                let Ok(code_size) = u32::try_from(end - start) else {
                    self.line = pr.start_line;
                    self.err("CFI procedure exceeds 4 GiB");
                    return None;
                };
                let mut prog = CfiProgram::new(eh_arch);
                for (loc, line, op) in &pr.ops {
                    let CfiOp::Insn(insn) = op else { unreachable!() };
                    let off = (self.addr(*loc) - start) as u32;
                    if let Err(e) = prog.advance_to(off).and_then(|g| g.push(insn)) {
                        self.line = *line;
                        self.err(e.to_string());
                        return None;
                    }
                }
                let spec = FdeSpec {
                    function: SymbolRef::new(".eh_func", start as i64),
                    code_size,
                    personality: None,
                    lsda: None,
                    instructions: prog.bytes().to_vec(),
                };
                if let Err(e) = builder.add_fde(&spec) {
                    self.line = pr.start_line;
                    self.err(e.to_string());
                    return None;
                }
                fde_targets.push((pr.sec, start as i64));
            }
            let built = builder.finish(false);
            let relocs = built
                .fdes
                .iter()
                .zip(fde_targets)
                .map(|(fde, (sec, addend))| Reloc {
                    offset: u64::from(fde.pc_begin_offset),
                    rtype: eh_arch.pc32_reloc(),
                    target: RelocTarget::Section(sec),
                    addend,
                })
                .collect();
            return Some((built.bytes, relocs));
        }

        // General path supporting `simple`, empty procedures, `.cfi_signal_frame`,
        // `.cfi_return_column`, `.cfi_personality`/`.cfi_lsda`, `.cfi_escape`, and
        // byte-granular code advances via `gpucc_ehframe::CfaInstruction` & `leb128`.
        #[derive(PartialEq)]
        struct CieKey<'a> {
            simple: bool,
            signal_frame: bool,
            b_key_frame: bool,
            ra_reg: u16,
            code_align: u32,
            personality: Option<(u8, Expr<'a>)>,
            lsda_enc: Option<u8>,
        }

        let mut bytes: Vec<u8> = Vec::new();
        let mut relocs: Vec<Reloc> = Vec::new();
        let mut cies: Vec<(CieKey, u32)> = Vec::new();
        let close_record = |buf: &mut Vec<u8>, start: usize| {
            while (buf.len() - start) % RECORD_ALIGN != 0 {
                buf.push(DW_CFA_NOP);
            }
            let len = (buf.len() - start - 4) as u32;
            buf[start..start + 4].copy_from_slice(&len.to_le_bytes());
        };

        for pr in &procs {
            let start = self.addr(pr.start);
            let end = self.addr(pr.end);
            let Some(span) = end.checked_sub(start) else {
                self.line = pr.start_line;
                self.err("CFI procedure end precedes start");
                return None;
            };
            let Ok(code_size) = u32::try_from(span) else {
                self.line = pr.start_line;
                self.err("CFI procedure exceeds 4 GiB");
                return None;
            };
            let default_ca = eh_arch.code_align();
            let aligned = pr
                .ops
                .iter()
                .all(|(loc, _, _)| (self.addr(*loc).saturating_sub(start)) % u64::from(default_ca) == 0);
            let code_align = if aligned { default_ca } else { 1 };
            let data_align = eh_arch.data_align();
            let ra_reg = pr.return_column.unwrap_or_else(|| eh_arch.ra_reg());
            let key = CieKey {
                simple: pr.simple,
                signal_frame: pr.signal_frame,
                b_key_frame: pr.b_key_frame,
                ra_reg,
                code_align,
                personality: pr.personality.as_ref().map(|(e, x, _)| (*e, x.clone())),
                lsda_enc: pr.lsda.as_ref().map(|(e, _, _)| *e),
            };
            let cie_offset = if let Some((_, off)) = cies.iter().find(|(k, _)| *k == key) {
                *off
            } else {
                let c_start = bytes.len();
                let c_off = c_start as u32;
                bytes.extend_from_slice(&[0; 4]);
                bytes.extend_from_slice(&[0; 4]); // CIE id = 0 in .eh_frame
                bytes.push(1); // version 1
                let mut aug = vec![b'z'];
                if key.personality.is_some() {
                    aug.push(b'P');
                }
                if key.lsda_enc.is_some() {
                    aug.push(b'L');
                }
                aug.push(b'R');
                if key.b_key_frame {
                    aug.push(b'B');
                }
                if key.signal_frame {
                    aug.push(b'S');
                }
                aug.push(0);
                bytes.extend_from_slice(&aug);
                write_uleb128(&mut bytes, u64::from(code_align));
                write_sleb128(&mut bytes, data_align);
                write_uleb128(&mut bytes, u64::from(ra_reg));

                let pers_info = pr.personality.as_ref().map(|(e, expr, line)| {
                    let (sz, rtype, pcrel) = Self::cfi_ptr_encoding(self.arch, *e).expect("validated");
                    (*e, sz, rtype, pcrel, expr, *line)
                });
                let aug_data_len = 1
                    + pers_info.as_ref().map_or(0, |(_, sz, ..)| 1 + *sz as u64)
                    + if key.lsda_enc.is_some() { 1 } else { 0 };
                write_uleb128(&mut bytes, aug_data_len);
                if let Some((p_enc, p_sz, p_rtype, p_pcrel, p_expr, p_line)) = pers_info {
                    bytes.push(p_enc);
                    let p_off = bytes.len() as u64;
                    if let Some(r) = self.resolve_cfi_sym_reloc(p_expr, p_line, p_off, p_rtype, p_pcrel) {
                        relocs.push(r);
                    }
                    bytes.resize(bytes.len() + p_sz, 0);
                }
                if let Some(l_enc) = key.lsda_enc {
                    bytes.push(l_enc);
                }
                bytes.push(DW_EH_PE_PCREL_SDATA4);

                if !pr.simple {
                    let _ = CfaInstruction::DefCfa {
                        reg: eh_arch.sp_reg(),
                        offset: i64::from(eh_arch.entry_cfa_offset()),
                    }
                    .encode(code_align, data_align, &mut bytes);
                    if eh_arch == gpucc_ehframe::Arch::X86_64 {
                        let _ = CfaInstruction::Offset { reg: 16, cfa_offset: -8 }
                            .encode(code_align, data_align, &mut bytes);
                    }
                }
                close_record(&mut bytes, c_start);
                cies.push((key, c_off));
                c_off
            };

            // Encode FDE instruction stream.
            let mut insn_bytes = Vec::new();
            let mut cur_off = 0u32;
            for (loc, line, op) in &pr.ops {
                let target_off = (self.addr(*loc).saturating_sub(start)) as u32;
                if target_off < cur_off {
                    self.line = *line;
                    self.err("CFI location moves backwards");
                    return None;
                }
                if target_off > cur_off {
                    if let Err(e) = CfaInstruction::AdvanceLoc(target_off - cur_off)
                        .encode(code_align, data_align, &mut insn_bytes)
                    {
                        self.line = *line;
                        self.err(e.to_string());
                        return None;
                    }
                    cur_off = target_off;
                }
                match op {
                    CfiOp::Insn(insn) => {
                        if let Err(e) = insn.encode(code_align, data_align, &mut insn_bytes) {
                            self.line = *line;
                            self.err(e.to_string());
                            return None;
                        }
                    }
                    CfiOp::Escape(raw) => insn_bytes.extend_from_slice(raw),
                }
            }

            let f_start = bytes.len();
            let f_off = f_start as u32;
            bytes.extend_from_slice(&[0; 4]);
            bytes.extend_from_slice(&(f_off + 4 - cie_offset).to_le_bytes());
            let pc_begin_off = bytes.len() as u64;
            relocs.push(Reloc {
                offset: pc_begin_off,
                rtype: eh_arch.pc32_reloc(),
                target: RelocTarget::Section(pr.sec),
                addend: start as i64,
            });
            bytes.extend_from_slice(&[0; 4]);
            bytes.extend_from_slice(&code_size.to_le_bytes());
            if let Some((l_enc, l_expr, l_line)) = &pr.lsda {
                let (l_sz, l_rtype, l_pcrel) =
                    Self::cfi_ptr_encoding(self.arch, *l_enc).expect("validated");
                write_uleb128(&mut bytes, l_sz as u64);
                let l_off = bytes.len() as u64;
                if let Some(r) = self.resolve_cfi_sym_reloc(l_expr, *l_line, l_off, l_rtype, l_pcrel) {
                    relocs.push(r);
                }
                bytes.resize(bytes.len() + l_sz, 0);
            } else {
                write_uleb128(&mut bytes, 0);
            }
            bytes.extend_from_slice(&insn_bytes);
            close_record(&mut bytes, f_start);
        }
        Some((bytes, relocs))
    }

    fn finish(mut self) -> Result<Module, AsmError> {
        if !self.cond.is_empty() {
            self.err("`.if` without `.endif`");
        }
        if let Some(open) = &self.cfi_open {
            self.errs.push(Diagnostic {
                line: open.start_line,
                message: "unclosed `.cfi_startproc` (missing `.cfi_endproc`)".to_string(),
            });
        }
        let mut dangling = Vec::new();
        for ((num, line), (generation, order)) in std::mem::take(&mut self.fwd_locals) {
            if self.locals.get(&num).copied().unwrap_or(0) < generation {
                dangling.push((order, num, line));
            }
        }
        dangling.sort_unstable();
        for (_, num, line) in dangling {
            self.errs.push(Diagnostic {
                line,
                message: format!("forward reference to undefined local label `{num}`"),
            });
        }
        if self.truncated {
            self.errs.sort_by_key(|d| d.line);
            return Err(AsmError { diagnostics: self.errs });
        }
        let n = self.secs.len();
        self.finish_mapping();
        if self.truncated {
            self.errs.sort_by_key(|d| d.line);
            return Err(AsmError { diagnostics: self.errs });
        }
        for si in 0..n {
            self.relax(si);
        }
        let mut data: Vec<Vec<u8>> = (0..n).map(|si| self.render(si)).collect();
        let mut relocs: Vec<Vec<Reloc>> = vec![Vec::new(); n];
        let fixups = std::mem::take(&mut self.fixups);
        for f in &fixups {
            if let Err(e) = self.resolve(f, &mut data, &mut relocs) {
                self.line = f.line;
                self.err(e);
            }
        }
        if let Some((eh_bytes, eh_relocs)) = self.build_eh_frame() {
            let eh_idx = self.section(".eh_frame".into(), SHT_PROGBITS, SHF_ALLOC, 0, None);
            self.secs[eh_idx].align = gpucc_ehframe::EhFrameSection::ALIGN;
            data.push(eh_bytes);
            relocs.push(eh_relocs);
        }

        // Symbol table: locals first, then globals; remember where each symbol went.
        let mut out: Vec<Symbol> = Vec::new();
        let mut globals: Vec<(usize, Symbol)> = Vec::new();
        let mut index: FxHashMap<usize, usize> = FxHashMap::default();
        if let Some(file) = self.file.take() {
            out.push(Symbol {
                name: file,
                section: SymbolSection::Absolute,
                value: 0,
                size: 0,
                binding: Binding::Local,
                kind: STT_FILE,
                visibility: 0,
            });
        }
        for id in 0..self.syms.len() {
            let s = &self.syms[id];
            let (section, value) = match &s.def {
                Def::Undef | Def::Pending => (SymbolSection::Undefined, 0),
                Def::At(loc) => (SymbolSection::Section(loc.sec), self.addr(*loc)),
                Def::Abs(v) => (SymbolSection::Absolute, *v as u64),
                Def::Common { align, .. } => (SymbolSection::Common, *align),
                Def::Expr(e) => match self.lin(e, true, 0) {
                    Ok(l) if l.terms.is_empty() => (SymbolSection::Absolute, l.k as u64),
                    Ok(l) if l.terms.len() == 1 && l.terms[0].1 == 1 => match self.syms[l.terms[0].0].def {
                        Def::At(loc) => {
                            (SymbolSection::Section(loc.sec), (self.addr(loc) as i64 + l.k) as u64)
                        }
                        _ => continue,
                    },
                    _ => continue,
                },
            };
            let undefined = section == SymbolSection::Undefined;
            let explicit = !matches!(s.bind, Bind::Default) || s.vis != 0 || s.ty != STT_NOTYPE;
            if undefined && !s.in_reloc && !explicit {
                continue;
            }
            if is_dot_l(&s.name) && !s.in_reloc {
                continue;
            }
            let binding = match s.bind {
                Bind::Global => Binding::Global,
                Bind::Weak => Binding::Weak,
                Bind::Local => Binding::Local,
                Bind::Default => {
                    if undefined || section == SymbolSection::Common {
                        Binding::Global
                    } else {
                        Binding::Local
                    }
                }
            };
            let mut size = match &s.def {
                Def::Common { size, .. } => *size,
                _ => 0,
            };
            if let Some((e, line)) = &s.size {
                match self.lin(e, true, 0) {
                    Ok(l) if l.terms.is_empty() => size = l.k as u64,
                    _ => {
                        let (line, name) = (*line, s.name.clone());
                        self.line = line;
                        self.err(format!("`.size` of `{name}` is not a constant"));
                        continue;
                    }
                }
            }
            let s = &mut self.syms[id];
            let mut kind = s.ty;
            if kind == STT_NOTYPE || kind == STT_OBJECT {
                if s.tls {
                    kind = STT_TLS;
                } else if section == SymbolSection::Common {
                    kind = STT_OBJECT;
                }
            }
            let sym = Symbol {
                name: std::mem::take(&mut s.name),
                section,
                value,
                size,
                binding,
                kind,
                visibility: s.vis,
            };
            if binding == Binding::Local {
                index.insert(id, out.len());
                out.push(sym);
            } else {
                globals.push((id, sym));
            }
        }
        for (si, s) in self.secs.iter().enumerate() {
            for &(off, code) in &s.maps {
                out.push(Symbol {
                    name: if code { "$x" } else { "$d" }.to_string(),
                    section: SymbolSection::Section(si),
                    value: off,
                    size: 0,
                    binding: Binding::Local,
                    // GNU as types mapping symbols of TLS sections as TLS objects.
                    kind: if s.flags & SHF_TLS != 0 { STT_TLS } else { STT_NOTYPE },
                    visibility: 0,
                });
            }
        }
        for (id, sym) in globals {
            index.insert(id, out.len());
            out.push(sym);
        }

        if !self.errs.is_empty() {
            self.errs.sort_by_key(|d| d.line);
            return Err(AsmError { diagnostics: self.errs });
        }

        let mut sections = Vec::with_capacity(n);
        for ((s, d), mut rl) in self.secs.into_iter().zip(data).zip(relocs) {
            for r in &mut rl {
                if let RelocTarget::Symbol(id) = r.target {
                    r.target = RelocTarget::Symbol(index[&id]);
                }
            }
            rl.sort_by_key(|r| r.offset);
            let size = if s.ty == SHT_NOBITS { s.nobits } else { d.len() as u64 };
            sections.push(Section {
                name: s.name,
                kind: s.ty,
                flags: s.flags,
                align: s.align,
                entsize: s.entsize,
                data: d,
                size,
                relocs: rl,
                group: s.group.map(str::to_owned),
            });
        }
        Ok(Module { arch: self.arch, sections, symbols: out })
    }
}

pub(crate) fn assemble_module(src: &str, arch: Arch) -> Result<Module, AsmError> {
    let (stmts, arena, lex_errs) = lex(src, arch);
    let mut a = Asm::new(arch);
    a.errs = lex_errs;
    a.run(&stmts, &arena);
    drop(stmts);
    a.finish()
}
