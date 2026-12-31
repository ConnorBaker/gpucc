//! Assembler core: statements, labels, directives, sections, symbols, fragment layout
//! (with x86 branch relaxation) and fixup resolution.

use std::collections::HashMap;

use crate::expr::{Ctx, Expr, P, R, SymFlags, apply_bin};
use crate::lex::{Stmt, Tok, lex};
use crate::{
    Arch, AsmError, Binding, Diagnostic, Module, Reloc, RelocTarget, Section, Symbol,
    SymbolSection, aarch64, x86_64,
};

pub(crate) const SHT_PROGBITS: u32 = 1;
pub(crate) const SHT_NOTE: u32 = 7;
pub(crate) const SHT_NOBITS: u32 = 8;
pub(crate) const SHT_INIT_ARRAY: u32 = 14;
pub(crate) const SHT_FINI_ARRAY: u32 = 15;
pub(crate) const SHT_PREINIT_ARRAY: u32 = 16;
pub(crate) const SHT_X86_64_UNWIND: u32 = 0x7000_0001;

pub(crate) const SHF_WRITE: u64 = 0x1;
pub(crate) const SHF_ALLOC: u64 = 0x2;
pub(crate) const SHF_EXECINSTR: u64 = 0x4;
pub(crate) const SHF_MERGE: u64 = 0x10;
pub(crate) const SHF_STRINGS: u64 = 0x20;
pub(crate) const SHF_GROUP: u64 = 0x200;
pub(crate) const SHF_TLS: u64 = 0x400;
pub(crate) const SHF_GNU_RETAIN: u64 = 0x20_0000;
pub(crate) const SHF_EXCLUDE: u64 = 0x8000_0000;

pub(crate) const STT_NOTYPE: u8 = 0;
pub(crate) const STT_OBJECT: u8 = 1;
pub(crate) const STT_FUNC: u8 = 2;
pub(crate) const STT_FILE: u8 = 4;
pub(crate) const STT_COMMON: u8 = 5;
pub(crate) const STT_TLS: u8 = 6;
pub(crate) const STT_GNU_IFUNC: u8 = 10;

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
pub(crate) struct Fixup {
    pub off: usize,
    pub kind: FixKind,
    pub expr: Expr,
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct Loc {
    sec: usize,
    frag: usize,
    off: u64,
}

enum Tail {
    None,
    Align { align: u64, fill: Option<u8>, max: Option<u64>, lead: bool },
    Jump { cc: Option<u8>, target: Expr, long: bool, line: usize },
}

/// Largest section contents this assembler will build (1 GiB), and the largest
/// `SHT_NOBITS` section. Exceeding them is reported instead of exhausting memory.
const MAX_SECTION: u64 = 1 << 30;
const MAX_NOBITS: u64 = 1 << 48;
/// Bound on the statements a (possibly nested) `.rept` may expand to.
const MAX_REPEATED: u64 = 1 << 24;
/// Once this many diagnostics exist, further ones from inside `.rept` are dropped.
const MAX_REPT_DIAGNOSTICS: usize = 1000;

struct Frag {
    fixed: Vec<u8>,
    tail: Tail,
    addr: u64,
}

impl Frag {
    fn new() -> Frag {
        Frag { fixed: Vec::new(), tail: Tail::None, addr: 0 }
    }
}

struct Sec {
    name: String,
    ty: u32,
    flags: u64,
    entsize: u64,
    align: u64,
    frags: Vec<Frag>,
    /// Size of a `SHT_NOBITS` section (its fragments stay empty).
    nobits: u64,
    group: Option<String>,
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
enum Def {
    Undef,
    At(Loc),
    Expr(Expr),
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

struct Sym {
    name: String,
    def: Def,
    bind: Bind,
    vis: u8,
    ty: u8,
    size: Option<(Expr, usize)>,
    in_reloc: bool,
    tls: bool,
}

struct Placed {
    loc: Loc,
    line: usize,
    kind: FixKind,
    expr: Expr,
}

#[derive(Default, Clone, Debug)]
struct Lin {
    terms: Vec<(usize, i64)>,
    k: i64,
}

struct Asm {
    arch: Arch,
    secs: Vec<Sec>,
    sec_idx: HashMap<(String, Option<String>), usize>,
    cur: usize,
    prev: usize,
    stack: Vec<(usize, usize)>,
    syms: Vec<Sym>,
    sym_idx: HashMap<String, usize>,
    locals: HashMap<u32, u32>,
    fwd_locals: Vec<(String, u32, usize)>,
    ndot: usize,
    fixups: Vec<Placed>,
    /// `.lcomm` / local `.comm` allocations. GNU as places them in a `.bss` subsection
    /// that follows everything written to `.bss` directly, so they are laid out last.
    lcomm: Vec<Lcomm>,
    errs: Vec<Diagnostic>,
    /// Statements executed through `.rept` so far.
    repeated: u64,
    /// Nesting depth of the `.rept` bodies being expanded.
    rept_depth: u32,
    /// The `.rept` budget ran out: enclosing repetitions stop as well.
    rept_exhausted: bool,
    /// Some output was dropped because of a size limit: the sections are not laid out.
    truncated: bool,
    line: usize,
    file: Option<String>,
    /// `.if` nesting: (currently active, some branch already taken, parent active).
    cond: Vec<(bool, bool, bool)>,
}

fn is_dot_l(name: &str) -> bool {
    name.starts_with(".L")
}

fn default_attrs(name: &str) -> (u32, u64, u64) {
    let has = |p: &str| name == p || name.starts_with(&format!("{p}."));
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

impl Ctx for Asm {
    fn local_ref(&mut self, n: u32, fwd: bool) -> R<String> {
        let count = self.locals.get(&n).copied().unwrap_or(0);
        if fwd {
            let name = format!(".L{n}\u{2}{}", count + 1);
            if !self.fwd_locals.iter().any(|(s, _, l)| s == &name && *l == self.line) {
                self.fwd_locals.push((name.clone(), n, self.line));
            }
            Ok(name)
        } else if count == 0 {
            Err(format!("backward reference to undefined local label `{n}`"))
        } else {
            Ok(format!(".L{n}\u{2}{count}"))
        }
    }

    fn dot(&mut self) -> String {
        self.ndot += 1;
        let name = format!(".L\u{1}dot{}", self.ndot);
        let id = self.intern(&name);
        self.syms[id].def = Def::At(self.cur_loc());
        name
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

impl Asm {
    fn new(arch: Arch) -> Asm {
        let mut a = Asm {
            arch,
            secs: Vec::new(),
            sec_idx: HashMap::new(),
            cur: 0,
            prev: 0,
            stack: Vec::new(),
            syms: Vec::new(),
            sym_idx: HashMap::new(),
            locals: HashMap::new(),
            fwd_locals: Vec::new(),
            ndot: 0,
            fixups: Vec::new(),
            lcomm: Vec::new(),
            errs: Vec::new(),
            repeated: 0,
            rept_depth: 0,
            rept_exhausted: false,
            truncated: false,
            line: 0,
            file: None,
            cond: Vec::new(),
        };
        for name in [".text", ".data", ".bss"] {
            let (ty, flags, ent) = default_attrs(name);
            a.section(name, ty, flags, ent, None);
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
        if self.rept_depth == 0 || self.errs.len() < MAX_REPT_DIAGNOSTICS {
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

    fn section(&mut self, name: &str, ty: u32, flags: u64, entsize: u64, group: Option<String>) -> usize {
        let key = (name.to_string(), group.clone());
        if let Some(&i) = self.sec_idx.get(&key) {
            return i;
        }
        let i = self.secs.len();
        self.secs.push(Sec {
            name: name.to_string(),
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

    fn place(&mut self, off: u64, kind: FixKind, expr: Expr) {
        self.intern_expr(&expr);
        let mut loc = self.cur_loc();
        loc.off += off;
        if self.secs[self.cur].ty == SHT_NOBITS {
            self.err("relocated data in a nobits section");
            return;
        }
        self.fixups.push(Placed { loc, line: self.line, kind, expr });
    }

    fn end_frag(&mut self, tail: Tail) {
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

    fn intern(&mut self, name: &str) -> usize {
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
        self.sym_idx.insert(name.to_string(), i);
        i
    }

    fn intern_expr(&mut self, e: &Expr) {
        match e {
            Expr::Num(_) => {}
            Expr::Sym(n, spec) => {
                self.intern(n);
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

    fn define_label(&mut self, name: &str) {
        let id = self.intern(name);
        if !matches!(self.syms[id].def, Def::Undef) {
            self.err(format!("symbol `{name}` is already defined"));
            return;
        }
        self.syms[id].def = Def::At(self.cur_loc());
        if self.secs[self.cur].flags & SHF_TLS != 0 {
            self.syms[id].tls = true;
        }
    }

    fn set_symbol(&mut self, name: &str, e: Expr) {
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
                    .get(name)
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

    fn run(&mut self, stmts: &[Stmt]) {
        let mut i = 0;
        while i < stmts.len() {
            let st = &stmts[i];
            self.line = st.line;
            i += 1;
            let head = match st.toks.first() {
                Some(Tok::Ident(s)) if s.starts_with('.') => s.to_ascii_lowercase(),
                _ => String::new(),
            };
            // Conditional assembly.
            let active = self.cond.last().is_none_or(|c| c.0);
            match head.as_str() {
                ".if" | ".ifne" | ".ifeq" | ".ifdef" | ".ifndef" | ".ifgt" | ".ifge" | ".iflt" | ".ifle" => {
                    let truth = active && self.eval_if(&head, &st.toks[1..]);
                    self.cond.push((truth, truth, active));
                    continue;
                }
                ".else" | ".elseif" => {
                    match self.cond.last().copied() {
                        None => self.err(format!("`{head}` without `.if`")),
                        Some((_, taken, parent)) => {
                            let truth = parent
                                && !taken
                                && (head == ".else" || self.eval_if(".if", &st.toks[1..]));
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
                let mut depth = 1;
                let mut j = i;
                while j < stmts.len() {
                    match stmts[j].toks.first() {
                        Some(Tok::Ident(s)) if s.eq_ignore_ascii_case(".rept") => depth += 1,
                        Some(Tok::Ident(s)) if s.eq_ignore_ascii_case(".endr") => {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        _ => {}
                    }
                    j += 1;
                }
                if j >= stmts.len() {
                    self.err("`.rept` without `.endr`");
                    return;
                }
                let mut p = P::new(&st.toks[1..], self.x86());
                match p.const_expr(self) {
                    Ok(n) if (0..=1_000_000).contains(&n) => {
                        // Charge the whole expansion up front so that runaway (nested)
                        // repetition is refused before it is executed.
                        let cost = (n as u64).saturating_mul((j - i) as u64 + 1);
                        let total = self.repeated.saturating_add(cost);
                        if self.rept_exhausted {
                        } else if total > MAX_REPEATED {
                            self.rept_exhausted = true;
                            self.err("`.rept` expands to too many statements");
                        } else {
                            self.repeated = total;
                            self.rept_depth += 1;
                            for _ in 0..n {
                                if self.rept_exhausted {
                                    break;
                                }
                                self.run(&stmts[i..j]);
                            }
                            self.rept_depth -= 1;
                        }
                    }
                    Ok(_) => self.err("`.rept` count out of range"),
                    Err(e) => self.err(e),
                }
                i = j + 1;
                continue;
            }
            if let Err(e) = self.statement(st) {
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

    fn statement(&mut self, st: &Stmt) -> R<()> {
        let mut p = P::new(&st.toks, self.x86());
        loop {
            match (p.peek(), p.peek_at(1)) {
                (Some(Tok::Ident(name)), Some(Tok::P(":"))) => {
                    self.define_label(name);
                    p.i += 2;
                }
                (Some(Tok::Int(n)), Some(Tok::P(":"))) => {
                    let n = u32::try_from(*n).map_err(|_| "local label number out of range")?;
                    let c = self.locals.entry(n).or_insert(0);
                    *c += 1;
                    let name = format!(".L{n}\u{2}{c}");
                    self.define_label(&name);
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
        if name.starts_with('.') {
            return self.directive(&name.to_ascii_lowercase(), &mut p);
        }
        self.instruction(&name.to_ascii_lowercase(), &mut p)
    }

    fn instruction(&mut self, mn: &str, p: &mut P) -> R<()> {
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

    fn sym_list(&mut self, p: &mut P, mut f: impl FnMut(&mut Sym)) -> R<()> {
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

    fn data(&mut self, p: &mut P, size: u8) -> R<()> {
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

    fn value(&mut self, e: Expr, size: u8) -> R<()> {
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
            Some(Tok::Int(n)) => *n as f64,
            Some(Tok::Ident(s)) if s.eq_ignore_ascii_case("inf") || s.eq_ignore_ascii_case("infinity") => {
                f64::INFINITY
            }
            Some(Tok::Ident(s)) if s.eq_ignore_ascii_case("nan") => f64::NAN,
            _ => return Err(format!("expected floating point constant{}", p.near())),
        };
        p.i += 1;
        Ok(if neg { -v } else { v })
    }

    fn section_directive(&mut self, p: &mut P, push: bool) -> R<()> {
        // The name may contain characters the lexer splits on (e.g. `.note.GNU-stack`).
        let mut name = String::new();
        if let Some(Tok::Str(s)) = p.peek() {
            name = String::from_utf8_lossy(s).into_owned();
            p.i += 1;
        } else {
            while let Some(t) = p.peek() {
                if matches!(t, Tok::P(",")) {
                    break;
                }
                name.push_str(&crate::expr::tok_text(t));
                p.i += 1;
            }
        }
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
                            ty = match t.to_ascii_lowercase().as_str() {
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
                            group = Some(p.ident()?.to_string());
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
        let key = (name.clone(), group.clone());
        if let Some(&i) = self.sec_idx.get(&key) {
            let _ = (ty, flags);
            if push {
                self.stack.push((self.cur, self.prev));
            }
            self.switch(i);
            return Ok(());
        }
        let i = self.section(&name, ty, flags, entsize, group);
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

    fn directive(&mut self, name: &str, p: &mut P) -> R<()> {
        if name.starts_with(".cfi_") {
            return Ok(());
        }
        let x86 = self.x86();
        match name {
            ".text" | ".data" | ".bss" => {
                if !p.at_end() {
                    p.const_expr(self)?;
                }
                p.end()?;
                let i = self.sec_idx[&(name.to_string(), None)];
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
                        p.ident()?.to_ascii_lowercase()
                    }
                    Some(Tok::Str(s)) => {
                        p.i += 1;
                        String::from_utf8_lossy(s).to_ascii_lowercase()
                    }
                    _ => p.ident()?.to_ascii_lowercase(),
                };
                p.end()?;
                let ty = match kind.as_str() {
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
                    let bss_idx = self.sec_idx[&(".bss".to_string(), None)];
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
            Expr::Sym(name, _) => match self.sym_idx.get(name).map(|&id| &self.syms[id].def) {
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
        let bss = self.sec_idx[&(".bss".to_string(), None)];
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

    fn finish(mut self) -> Result<Module, AsmError> {
        if !self.cond.is_empty() {
            self.err("`.if` without `.endif`");
        }
        for (sym_name, num, line) in &self.fwd_locals {
            let defined = self
                .sym_idx
                .get(sym_name)
                .is_some_and(|&id| !matches!(self.syms[id].def, Def::Undef));
            if !defined {
                self.errs.push(Diagnostic {
                    line: *line,
                    message: format!("forward reference to undefined local label `{num}`"),
                });
            }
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

        // Symbol table: locals first, then globals; remember where each symbol went.
        let mut out: Vec<Symbol> = Vec::new();
        let mut globals: Vec<(usize, Symbol)> = Vec::new();
        let mut index: HashMap<usize, usize> = HashMap::new();
        if let Some(file) = &self.file {
            out.push(Symbol {
                name: file.clone(),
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
            let s = &self.syms[id];
            let mut kind = s.ty;
            if kind == STT_NOTYPE || kind == STT_OBJECT {
                if s.tls {
                    kind = STT_TLS;
                } else if section == SymbolSection::Common {
                    kind = STT_OBJECT;
                }
            }
            let sym = Symbol { name: s.name.clone(), section, value, size, binding, kind, visibility: s.vis };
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
        for (si, (d, mut rl)) in data.into_iter().zip(relocs).enumerate() {
            let s = &self.secs[si];
            for r in &mut rl {
                if let RelocTarget::Symbol(id) = r.target {
                    r.target = RelocTarget::Symbol(index[&id]);
                }
            }
            rl.sort_by_key(|r| r.offset);
            let size = if s.ty == SHT_NOBITS { s.nobits } else { d.len() as u64 };
            sections.push(Section {
                name: s.name.clone(),
                kind: s.ty,
                flags: s.flags,
                align: s.align,
                entsize: s.entsize,
                data: d,
                size,
                relocs: rl,
                group: s.group.clone(),
            });
        }
        Ok(Module { arch: self.arch, sections, symbols: out })
    }
}

pub(crate) fn assemble_module(src: &str, arch: Arch) -> Result<Module, AsmError> {
    let (stmts, lex_errs) = lex(src, arch);
    let mut a = Asm::new(arch);
    a.errs = lex_errs;
    a.run(&stmts);
    a.finish()
}
