//! Typed, column-driven frontend. Token indices and half-open intervals are
//! the sole syntax handles. Operators reduce directly to CIR expression IDs;
//! no CPU lexer, Dyck stack, heap expression/statement tree or HIR is involved.
#![forbid(unsafe_code)]

mod asm;
mod atomic;
mod builtins;
mod expr;
mod init;
mod inline;
mod lang_opts;
mod libc;
mod literals;
mod math;
mod simd;
mod stmt;
mod types_decl;
mod varargs;
mod wide;
mod x87;

pub use crate::Language;
pub use gpucc_algebra::ParseTuView;
use gpucc_algebra::frontend::{NONE, precedence};
use gpucc_algebra::{ComputeBackend, GpuToken, token_kind as k};
use gpucc_cir::{
    BinOp as Op, CirExprKind as E, CirStmtKind as S, CirType as T, CirTypeId as Ty,
    CirTypeTable as Types, RecordMemberIndex as Member, UnaryOp as U, *,
};
pub use gpucc_ir::TargetArch;
use gpucc_ir::lower_cir::{CirSymbols, lower_cir_with_symbols};
use gpucc_ir::{
    MirPipeline,
    mir::{FunctionAttrs, SymLinkage, SymVisibility, SymbolAlias},
};
pub use lang_opts::{FrontendLangOpts, Standard};
use rustc_hash::{FxHashMap, FxHashSet};

type Result<T> = std::result::Result<T, String>;

/// Typed translation unit with the ELF annotations that are not part of the
/// language dialect. Declaration IDs are original arena IDs, not remapped IDs.
pub struct ParsedCir {
    pub types: Types,
    pub arena: CirArena,
    pub symbols: CirSymbols,
    pub decls: Vec<DeclId>,
    pub opts: FrontendLangOpts,
}

impl ParsedCir {
    /// Bind extracted module assembly and GNU linkage names to declaration
    /// IDs before nanopass relocation. lower_cir resolves all redeclarations,
    /// references, static data relocations, ctor/dtor entries and aliases.
    pub fn attach_assembly(&mut self, input: &gpucc_preproc::norm::NormalizedSourceBuffer) {
        self.symbols
            .top_level_asms
            .clone_from(&input.top_level_asms);
        if !input.asm_symbol_renames.is_empty() {
            for (idx, decl) in self.arena.decls.iter().enumerate() {
                let name = match *decl {
                    CirDecl::Function { name, .. } | CirDecl::GlobalVar { name, .. } => name,
                };
                if let Some(label) = input.asm_symbol_renames.get(self.arena.get_str(name)) {
                    self.symbols
                        .asm_symbol_renames
                        .insert(DeclId(idx as u32), label.clone());
                }
            }
        }
    }

    pub fn lower<B: ComputeBackend>(&self, backend: &B) -> Result<MirPipeline> {
        let needs_wide = wide::needed(&self.types, &self.arena);
        let x87 = if needs_wide && self.opts.target == TargetArch::X86_64 {
            Some(x87::X87::collect(&self.types, &self.arena, &self.symbols))
        } else {
            None
        };
        let mut lowered;
        let (types, arena) = if needs_wide {
            lowered = (self.types.clone(), self.arena.clone());
            wide::lower(&mut lowered.0, &mut lowered.1)?;
            (&lowered.0, &lowered.1)
        } else {
            (&self.types, &self.arena)
        };
        let mut pipeline = lower_cir_with_symbols(
            types,
            arena,
            &self.decls,
            self.opts.target,
            backend,
            &self.symbols,
        )?;
        for module in [&mut pipeline.mir, &mut pipeline.split.host] {
            if let Some(x87) = &x87 {
                x87.adjust(module)?;
            }
            for f in &mut module.funcs {
                atomic::specialize(f)?;
                // lower_cir interns names, but keep the rewrite exhaustive even
                // if a later MIR pass appends a duplicate call-symbol slot.
                for sym in f
                    .call_symbols
                    .iter_mut()
                    .filter(|s| s.as_str() == ".cir.trap")
                {
                    let template = if self.opts.target == TargetArch::AArch64 {
                        "brk #0"
                    } else {
                        "ud2"
                    };
                    *sym = format!(
                        "{}{}",
                        gpucc_ir::cuda_abi::PTX_INLINE_ASM_PREFIX,
                        f.inline_asms.len()
                    );
                    f.inline_asms.push(gpucc_ir::mir::MirInlineAsm {
                        template: template.into(),
                        is_volatile: true,
                        num_outputs: 0,
                        output_via_ptrs: false,
                        output_is_readwrite: vec![],
                        output_tys: vec![],
                        output_constraints: vec![],
                        input_constraints: vec![],
                        clobbers: vec!["memory".into()],
                    });
                }
            }
        }
        Ok(pipeline)
    }
}

/// Frontend entry point for either GPU-resident columns or the CPU oracle.
pub fn parse_tu(view: ParseTuView<'_>, opts: FrontendLangOpts) -> Result<ParsedCir> {
    parse_tu_with_backend(view, opts, &gpucc_algebra::SequentialBackend)
}

pub fn parse_tu_with_backend<B: ComputeBackend>(
    view: ParseTuView<'_>,
    opts: FrontendLangOpts,
    backend: &B,
) -> Result<ParsedCir> {
    parse_view(view, opts, backend, None)
}

/// Parse the borrowed columns against their preprocessing provenance. The
/// source map also marks optional system-header inline definitions. Keep all
/// user code subject to semantic checks, even when it will not be emitted.
pub fn parse_normalized_tu<B: ComputeBackend>(
    view: ParseTuView<'_>,
    opts: FrontendLangOpts,
    backend: &B,
    input: &gpucc_preproc::norm::NormalizedSourceBuffer,
) -> Result<ParsedCir> {
    let mut parsed = parse_view(view, opts, backend, Some(input))?;
    parsed.attach_assembly(input);
    Ok(parsed)
}
fn parse_view<B: ComputeBackend>(
    view: ParseTuView<'_>,
    opts: FrontendLangOpts,
    backend: &B,
    input: Option<&gpucc_preproc::norm::NormalizedSourceBuffer>,
) -> Result<ParsedCir> {
    let mut p = Parser::new(view, opts, backend)?;
    if let Some(input) = input {
        p.source_map = Some(&input.source_map);
        // Module asm can be the only reference to a static inline function.
        for asm in &input.top_level_asms {
            for name in asm
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .filter(|s| !s.is_empty())
            {
                *p.mentions.entry(name).or_default() += 1;
            }
        }
        for name in input.asm_symbol_renames.keys() {
            *p.mentions.entry(name).or_default() += 1;
        }
    }
    p.translation_unit()?;
    p.inline_wrappers();
    let decls = (0..p.a.decls.len() as u32)
        .map(DeclId)
        .filter(|id| !p.omit.contains(id))
        .collect();
    Ok(ParsedCir {
        types: p.t,
        arena: p.a,
        symbols: p.symbols,
        decls,
        opts,
    })
}

#[derive(Clone, Copy)]
enum Binding {
    Typedef(Ty, Option<VarId>),
    Global(DeclId),
    Local(VarId),
    Constant(i128, Ty),
}
#[derive(Default)]
struct Scope {
    names: FxHashMap<String, Binding>,
    tags: FxHashMap<String, Ty>,
    cleanups: Vec<CleanupAction>,
}

struct Parser<'a, B> {
    v: ParseTuView<'a>,
    source: &'a str,
    spliced: FxHashMap<usize, String>,
    contextual: Vec<usize>,
    opts: FrontendLangOpts,
    backend: &'a B,
    t: Types,
    a: CirArena,
    symbols: CirSymbols,
    scopes: Vec<Scope>,
    current: Option<(StrId, Ty)>,
    va_list: Option<Ty>,
    variadic: bool,
    omit: FxHashSet<DeclId>,
    nesting: usize,
    loops: usize,
    switches: Vec<stmt::Switch>,
    labels: FxHashMap<StrId, Vec<usize>>,
    gotos: Vec<(StrId, usize, Vec<usize>)>,
    // C 6.8.6.1 applies even to typedefs and pointers which do not move SP.
    active_vm: Vec<usize>,
    cast_temps: Vec<StmtId>,
    // Runtime byte counts, outermost first. Designators index the stride
    // of the *next* dereference (0 for a pointer-to-VLA, 1 for an array).
    // This is per declaration, never per hash-consed CIR array type.
    vla_sizes: FxHashMap<VarId, Vec<VarId>>,
    vla_subarrays: FxHashMap<ExprId, (VarId, usize)>,
    // None outside a parameter list, Some(true) in prototype scope.
    prototype: Option<bool>,
    source_map: Option<&'a gpucc_preproc::norm::ByteSourceMap>,
    mentions: FxHashMap<&'a str, usize>,
}

impl<'a, B: ComputeBackend> Parser<'a, B> {
    fn new(v: ParseTuView<'a>, opts: FrontendLangOpts, backend: &'a B) -> Result<Self> {
        let n = v.tokens.len();
        if [
            v.depth.len(),
            v.match_idx.len(),
            v.parent_open.len(),
            v.nodes.len(),
        ]
        .iter()
        .any(|&len| len != n)
        {
            return Err("inconsistent parse column lengths".into());
        }
        let source = std::str::from_utf8(v.source).map_err(|e| e.to_string())?;
        let mut p = Self {
            v,
            source,
            spliced: Default::default(),
            contextual: vec![],
            opts,
            backend,
            t: Types::new(opts.layout()),
            a: CirArena::new(),
            symbols: Default::default(),
            scopes: vec![Scope::default()],
            current: None,
            va_list: None,
            variadic: false,
            omit: Default::default(),
            nesting: 0,
            loops: 0,
            switches: vec![],
            labels: Default::default(),
            gotos: vec![],
            active_vm: vec![],
            cast_temps: vec![],
            vla_sizes: Default::default(),
            vla_subarrays: Default::default(),
            prototype: None,
            mentions: Default::default(),
            source_map: None,
        };
        let mut end = 0;
        let mut indirect = Vec::new();
        for (i, tok) in v.tokens.iter().enumerate() {
            let start = tok.offset as usize;
            let next = start + tok.len as usize;
            let Some(word) = source
                .get(start..next)
                .filter(|s| !s.is_empty() && start >= end)
            else {
                return Err(p.err(i, "invalid token span"));
            };
            end = next;
            if tok.kind == k::IDENT || tok.flags & GpuToken::KEYWORD != 0 {
                *p.mentions.entry(word).or_default() += 1;
            } else if tok.kind == k::STRING {
                for name in word
                    .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                    .filter(|s| !s.is_empty())
                {
                    *p.mentions.entry(name).or_default() += 1;
                }
            }
            if matches!(word, "alias" | "__alias__") {
                indirect.push(i);
            }
            if word.starts_with("__")
                && let Some((elem, n)) = simd::acle_type(word)
                && !p.scopes[0].names.contains_key(word)
            {
                let ty = p.t.intern_vector(elem, n);
                p.scopes[0]
                    .names
                    .insert(word.into(), Binding::Typedef(ty, None));
            }
            if word.as_bytes().contains(&b'\\') && word.as_bytes().contains(&b'\n') {
                p.spliced
                    .insert(i, word.replace("\\\r\n", "").replace("\\\n", ""));
            }
            if matches!(
                tok.kind,
                k::LPAREN
                    | k::RPAREN
                    | k::LBRACKET
                    | k::RBRACKET
                    | k::LBRACE
                    | k::RBRACE
                    | k::LAUNCH
                    | k::END_LAUNCH
            ) || tok.flags & GpuToken::ANGLE != 0
            {
                let j = v.match_idx[i] as usize;
                if j >= n
                    || j == i
                    || (j > i)
                        != matches!(
                            tok.kind,
                            k::LPAREN | k::LBRACE | k::LBRACKET | k::LAUNCH | k::LT
                        )
                    || v.match_idx[j] as usize != i
                    || v.parent_open[j] != v.parent_open[i]
                    || (if i < j {
                        v.depth[j] != v.depth[i].wrapping_add(1)
                    } else {
                        v.depth[i] != v.depth[j].wrapping_add(1)
                    })
                {
                    return Err(p.err(i, "unmatched delimiter"));
                }
            }
            // The syntactic forest cannot know which `(name)` is a cast, or
            // which angle/alternative operator spellings are identifiers in C.
            if matches!(tok.kind, k::LBRACE | k::RBRACE | 63)
                || tok.flags & GpuToken::ANGLE != 0
                || (tok.flags & GpuToken::KEYWORD != 0 && !matches!(tok.kind, k::VALUE | k::PREFIX))
                || (matches!(tok.kind, 43 | 45 | 42 | 38 | k::INC | k::DEC)
                    && i > 0
                    && matches!(v.tokens[i - 1].kind, k::RPAREN | k::INC | k::DEC))
            {
                p.contextual.push(i);
            }
        }
        // Resolve alias targets after validating all token spans, but before
        // deciding whether to parse optional system-header inline bodies.
        // Raw string tokens do not account for escapes or concatenation.
        for i in indirect {
            if p.word(i + 1) == "(" {
                let mut target = String::new();
                let mut j = i + 2;
                while v.tokens.get(j).is_some_and(|t| t.kind == k::STRING) {
                    target.push_str(&gpucc_preproc::norm::decode_c_string_literal(p.word(j)));
                    j += 1;
                }
                if let Some(count) = p.mentions.get_mut(target.as_str()) {
                    *count += 1;
                }
            }
        }
        for name in p.spliced.values() {
            if let Some(count) = p.mentions.get_mut(name.as_str()) {
                *count += 1;
            }
        }
        Ok(p)
    }
    fn word(&self, i: usize) -> &str {
        let Some(t) = self.v.tokens.get(i) else {
            return "";
        };
        match t.kind {
            k::LBRACE => "{",
            k::RBRACE => "}",
            k::LPAREN => "(",
            k::RPAREN => ")",
            k::LBRACKET => "[",
            k::RBRACKET => "]",
            _ => {
                if !self.spliced.is_empty()
                    && let Some(w) = self.spliced.get(&i)
                {
                    return w;
                }
                &self.source[t.offset as usize..t.offset as usize + t.len as usize]
            }
        }
    }
    fn ident(&self, i: usize) -> bool {
        self.v.tokens.get(i).is_some_and(|t| {
            t.kind == k::IDENT
                || t.flags & GpuToken::KEYWORD != 0
                    && !matches!(
                        self.word(i),
                        "return"
                            | "switch"
                            | "case"
                            | "if"
                            | "else"
                            | "continue"
                            | "break"
                            | "for"
                            | "while"
                            | "do"
                            | "default"
                            | "sizeof"
                            | "goto"
                            | "int"
                            | "long"
                            | "short"
                            | "float"
                            | "double"
                            | "char"
                            | "void"
                            | "struct"
                            | "union"
                            | "enum"
                            | "signed"
                            | "unsigned"
                            | "typedef"
                            | "_Bool"
                            | "_Atomic"
                            | "static"
                            | "const"
                            | "volatile"
                            | "extern"
                    )
        })
    }
    fn span(&self, i: usize) -> Span {
        Span::new(
            0,
            1,
            self.v
                .tokens
                .get(i)
                .map_or(self.source.len() as u32, |t| t.offset)
                .saturating_add(1),
        )
    }
    fn err(&self, i: usize, msg: impl std::fmt::Display) -> String {
        format!("{msg} at byte {}", self.span(i).col - 1)
    }
    fn expect(&self, i: usize, w: &str) -> Result<()> {
        if self.word(i) == w {
            Ok(())
        } else {
            Err(self.err(i, format!("expected `{w}`, got `{}`", self.word(i))))
        }
    }
    /// A match is consumed only inside its enclosing interval. C comparisons
    /// misclassified by the language-neutral template heuristic remain infix.
    fn close(&self, i: usize, end: usize) -> Result<usize> {
        let j = self.v.match_idx.get(i).copied().unwrap_or(NONE) as usize;
        if j <= i || j >= end {
            Err(self.err(i, "expected matched delimiter"))
        } else {
            Ok(j)
        }
    }
    fn jump(&self, i: usize, end: usize) -> usize {
        let t = self.v.tokens[i];
        if matches!(t.kind, k::LPAREN | k::LBRACE | k::LBRACKET | k::LAUNCH)
            || (self.opts.language != Language::C
                && t.kind == k::LT
                && t.flags & GpuToken::ANGLE != 0)
        {
            (self.v.match_idx[i] as usize + 1).min(end)
        } else {
            i + 1
        }
    }
    /// Find an ungrouped separator. The middle operand of ?: is a full
    /// expression and can itself contain commas and nested conditionals.
    fn until(&self, mut i: usize, end: usize, stops: &[&str]) -> usize {
        let mut questions = 0;
        while i < end {
            let w = self.word(i);
            if questions == 0 && stops.contains(&w) {
                break;
            }
            match w {
                "?" => questions += 1,
                ":" if questions > 0 => questions -= 1,
                _ => {}
            }
            i = self.jump(i, end);
        }
        i
    }
    fn parts(&self, mut i: usize, end: usize) -> Vec<(usize, usize)> {
        let mut out = vec![];
        while i < end {
            let j = self.until(i, end, &[","]);
            out.push((i, j));
            i = j + 1;
        }
        out
    }
    fn lookup(&self, name: &str) -> Option<Binding> {
        self.scopes
            .iter()
            .rev()
            .find_map(|s| s.names.get(name).copied())
    }
    fn scope(&mut self) -> &mut Scope {
        self.scopes.last_mut().unwrap()
    }
    fn kind(&self, ty: Ty) -> T {
        *self.t.get(self.t.unqualified(ty))
    }
    fn pointee(&self, ty: Ty) -> Option<Ty> {
        match self.kind(ty) {
            T::Ptr { pointee, .. } | T::Array { elem: pointee, .. } => Some(pointee),
            _ => None,
        }
    }
    fn checker(&mut self) -> (TypeChecker<'_>, &mut CirArena) {
        let mut checker = TypeChecker::new(&mut self.t, self.opts.language != Language::C);
        checker.gnu_void_pointer_arithmetic = self.opts.gnu_extensions;
        (checker, &mut self.a)
    }
    fn ty(&mut self, id: ExprId) -> Result<Ty> {
        let e = self.a.expr(id);
        if e.ty.is_known() {
            return Ok(e.ty);
        }
        let (mut tc, a) = self.checker();
        tc.synth_unevaluated(a, id)
            .map(|(ty, _)| ty)
            .map_err(|err| format!("{err} at byte {}", e.span.col - 1))
    }
    fn synth(&mut self, id: ExprId) -> Result<ExprId> {
        let (mut tc, a) = self.checker();
        tc.synth(a, id)
            .map_err(|err| format!("{err} at byte {}", a.expr(id).span.col - 1))?;
        Ok(id)
    }
    fn check(&mut self, id: ExprId, ty: Ty) -> Result<ExprId> {
        let (mut tc, a) = self.checker();
        tc.check(a, id, ty)
            .map_err(|err| format!("{err} at byte {}", a.expr(id).span.col - 1))
    }
    fn raw(&mut self, kind: E, i: usize) -> ExprId {
        self.a.push_untyped_expr(kind, self.span(i))
    }
    fn value(&mut self, kind: E, ty: Ty, i: usize) -> ExprId {
        self.a.push_expr(CirExpr {
            kind,
            ty,
            span: self.span(i),
            value_cat: ValueCat::PRValue,
        })
    }
    fn int(&mut self, v: i128, i: usize) -> ExprId {
        self.a.int_lit(v, Types::I32, self.span(i))
    }
    fn constant(&mut self, lo: usize, hi: usize) -> Result<i128> {
        let e = self.expr(lo, hi)?;
        // Eliminate unevaluated arms before checking side effects, e.g.
        // `__builtin_constant_p(x) ? 3 : runtime(x)` in an array designator.
        let e = ConstFoldPass::new(&self.t).fold_expr(&mut self.a, e);
        if expr_has_side_effects(&self.a, &self.t, e) {
            return Err(self.err(lo, "expected integer constant expression"));
        }
        CirConstEval::new(&self.t, &self.a)
            .eval_expr(e)
            .map_err(|err| self.err(lo, err))?
            .as_i128()
            .ok_or_else(|| self.err(lo, "expected integer constant expression"))
    }
    fn enter(&mut self, i: usize) -> Result<()> {
        // Also protects the checker and downstream normalization from hostile
        // nesting; this is independent of TU size or number of siblings.
        if self.nesting >= 64 {
            return Err(self.err(i, "excessive syntax nesting"));
        }
        self.nesting += 1;
        Ok(())
    }
}
