use super::*;

#[derive(Clone, Default)]
struct Attrs {
    packed: bool,
    transparent: bool,
    weak: bool,
    vector: Option<u64>,
    lanes: Option<u32>,
    section: Option<String>,
    gnu_inline: bool,
    function: FunctionAttrs,
    fallthrough: bool,
    align: Option<AlignSpec>,
    visibility: Option<SymVisibility>,
    cleanup: Option<String>,
    alias: Option<String>,
    symver: Option<String>,
    ctor: Option<Option<u16>>,
    dtor: Option<Option<u16>>,
    mode: Option<String>,
}
// Saved byte count and optional declaration-time initializer. A typedef or
// typeof of an existing array reuses its sizes, never the bound expressions.
type Extent = (VarId, Option<ExprId>);

#[derive(Default)]
struct Spec {
    typedef: bool,
    external: bool,
    internal: bool,
    tls: bool,
    inline: bool,
    constexpr: bool,
    inferred: bool,
    base_shape: Vec<Extent>,
    attrs: Attrs,
}

struct Declarator {
    name: Option<String>,
    ty: Ty,
    params: Vec<VarId>,
    // Reverse declaration order: the byte count for an inner VLA is a
    // dependency of the next outer count. Fixed inner extents stay in T.
    vla: Vec<Extent>,
    param_bounds: Vec<StmtId>,
}

fn qualifier(w: &str) -> Option<TypeQuals> {
    Some(match w {
        "const" | "__const" | "__const__" => TypeQuals::CONST,
        "volatile" | "__volatile" | "__volatile__" => TypeQuals::VOLATILE,
        "restrict" | "__restrict" | "__restrict__" => TypeQuals::RESTRICT,
        "_Atomic" => TypeQuals::ATOMIC,
        _ => return None,
    })
}

impl<B: ComputeBackend> Parser<'_, B> {
    pub(super) fn attr_start(&self, i: usize) -> bool {
        matches!(
            self.word(i),
            "__attribute__" | "__attribute" | "_Alignas" | "alignas"
        ) || self.word(i) == "[" && self.word(i + 1) == "["
    }
    fn attributes(&mut self, i: &mut usize, end: usize, a: &mut Attrs) -> Result<()> {
        while *i < end && self.attr_start(*i) {
            let at = *i;
            let bracket = self.word(at) == "[";
            let open = at + usize::from(!bracket);
            if !bracket {
                self.expect(open, "(")?;
            }
            let close = self.close(open, end)?;
            *i = close + 1;
            if matches!(self.word(at), "alignas" | "_Alignas") {
                let align = if self.type_start(open + 1) {
                    let ty = self.type_name(open + 1, close)?;
                    self.t.align_of(ty)
                } else {
                    self.const_u32(open + 1, close)?
                };
                if align != 0 {
                    a.align = Some(AlignSpec::IsoAlignas(align));
                }
                continue;
            }
            if self.close(open + 1, close)? != close - 1 {
                return Err(self.err(at, "invalid attribute list"));
            }
            for (mut lo, hi) in self.parts(open + 2, close - 1) {
                if self.word(lo + 1) == "::" {
                    lo += 2;
                }
                let name = self.word(lo).trim_matches('_');
                let args = self.word(lo + 1) == "(" && lo + 1 < hi;
                let first = lo + 2;
                let last = hi.saturating_sub(1);
                let text = || self.word(first).trim_matches('"').to_string();
                let string = || {
                    if first >= last || (first..last).any(|i| self.v.tokens[i].kind != k::STRING) {
                        return Err(self.err(lo, "expected attribute string"));
                    }
                    let value: String = (first..last)
                        .map(|i| gpucc_preproc::norm::decode_c_string_literal(self.word(i)))
                        .collect();
                    if value.is_empty() || value.contains('\0') {
                        return Err(self.err(lo, "invalid attribute string"));
                    }
                    Ok(value)
                };
                match name {
                    "packed" => a.packed = true,
                    "transparent_union" => a.transparent = true,
                    "weak" => a.weak = true,
                    "section" => a.section = Some(string()?),
                    "gnu_inline" => a.gnu_inline = true,
                    "used" => a.function.used = true,
                    "cold" => a.function.cold = true,
                    "hot" => a.function.hot = true,
                    "always_inline" => a.function.always_inline = true,
                    "noinline" => a.function.noinline = true,
                    "noreturn" => a.function.noreturn = true,
                    "fallthrough" => a.fallthrough = true,
                    "ext_vector_type" => a.lanes = Some(self.const_u32(first, last)?),
                    "vector_size" => a.vector = Some(self.const_u32(first, last)?.into()),
                    "aligned" => {
                        a.align = Some(AlignSpec::GnuAligned(if args {
                            self.const_u32(first, last)?
                        } else {
                            16
                        }))
                    }
                    "cleanup" => a.cleanup = Some(text()),
                    "mode" => a.mode = Some(text()),
                    "alias" => a.alias = Some(string()?),
                    "symver" => a.symver = Some(string()?),
                    "constructor" | "destructor" => {
                        let ctor = name == "constructor";
                        let priority = if args && first != last {
                            Some(
                                u16::try_from(self.const_u32(first, last)?)
                                    .map_err(|_| self.err(lo, "invalid priority"))?,
                            )
                        } else {
                            None
                        };
                        if ctor {
                            a.ctor = Some(priority);
                        } else {
                            a.dtor = Some(priority);
                        }
                    }
                    "visibility" => {
                        a.visibility = Some(match string()?.as_str() {
                            "default" => SymVisibility::Default,
                            "hidden" => SymVisibility::Hidden,
                            "internal" => SymVisibility::Internal,
                            "protected" => SymVisibility::Protected,
                            _ => return Err(self.err(first, "invalid visibility")),
                        })
                    }
                    "weakref" => return Err(self.err(lo, "unsupported symbol `weakref` attribute")),
                    _ => {}
                }
            }
        }
        if a.align.is_some_and(|n| !n.bytes().is_power_of_two()) {
            return Err(self.err(*i, "invalid alignment"));
        }
        Ok(())
    }
    fn const_u32(&mut self, lo: usize, hi: usize) -> Result<u32> {
        self.constant(lo, hi)?
            .try_into()
            .map_err(|_| self.err(lo, "integer out of range"))
    }
    pub(super) fn type_start(&self, i: usize) -> bool {
        let w = self.word(i);
        matches!(
            w,
            "void"
                | "char"
                | "signed"
                | "__signed"
                | "__signed__"
                | "unsigned"
                | "short"
                | "int"
                | "long"
                | "__int128"
                | "__int128_t"
                | "__uint128_t"
                | "float"
                | "double"
                | "_Float16"
                | "_Float32"
                | "_Float64"
                | "_Float32x"
                | "_Float64x"
                | "_Float128"
                | "__float128"
                | "_Complex"
                | "__complex"
                | "__complex__"
                | "_Bool"
                | "struct"
                | "union"
                | "enum"
                | "__gpucc_aarch64_va_list"
                | "__gpucc_x86_64_va_list"
                | "__builtin_va_list"
                | "__typeof__"
                | "__typeof"
                | "__typeof_unqual__"
                | "__auto_type"
        ) || (self.opts.c23() && matches!(w, "typeof_unqual" | "bool"))
            || w == "typeof"
                && (self.opts.c23() || self.opts.gnu_extensions || self.word(i + 1) == "(")
            || matches!(self.lookup(w), Some(Binding::Typedef(..)))
            || qualifier(w).is_some()
            || self.attr_start(i)
    }
    pub(super) fn decl_start(&self, i: usize) -> bool {
        self.type_start(i)
            || matches!(
                self.word(i),
                "typedef"
                    | "static"
                    | "extern"
                    | "register"
                    | "auto"
                    | "inline"
                    | "__inline__"
                    | "__inline"
                    | "__thread"
                    | "_Thread_local"
                    | "_Noreturn"
                    | "_Static_assert"
                    | "static_assert"
            )
            || self.opts.c23() && matches!(self.word(i), "thread_local" | "constexpr")
            || self.word(i) == "__extension__" && self.type_start(i + 1)
    }
    fn spec(&mut self, i: &mut usize, end: usize) -> Result<(Ty, Spec)> {
        let start = *i;
        let mut spec = Spec::default();
        let mut quals = TypeQuals::NONE;
        let mut base = None;
        let (mut long, mut short, mut signed, mut complex) = (0, false, None, false);
        while *i < end {
            if self.attr_start(*i) {
                self.attributes(i, end, &mut spec.attrs)?;
                continue;
            }
            let w = self.word(*i);
            match w {
                "typedef" => spec.typedef = true,
                "extern" => spec.external = true,
                "static" => spec.internal = true,
                "inline" | "__inline__" | "__inline" | "__forceinline__" => spec.inline = true,
                "__thread" | "_Thread_local" => spec.tls = true,
                "thread_local" if self.opts.c23() => spec.tls = true,
                "constexpr" if self.opts.c23() => {
                    spec.constexpr = true;
                    quals = quals.union(TypeQuals::CONST);
                }
                "auto" if self.opts.c23() => spec.inferred = true,
                "__auto_type" => spec.inferred = true,
                "_Noreturn" => spec.attrs.function.noreturn = true,
                "auto" | "register" | "__extension__" => {}
                "_Atomic" if self.word(*i + 1) == "(" => {
                    let close = self.close(*i + 1, end)?;
                    base = Some(self.type_name(*i + 2, close)?);
                    *i = close;
                    quals = quals.union(TypeQuals::ATOMIC);
                }
                _ if qualifier(w).is_some() => quals = quals.union(qualifier(w).unwrap()),
                "long" => long += 1,
                "short" => short = true,
                "signed" | "__signed" | "__signed__" => signed = Some(true),
                "unsigned" => signed = Some(false),
                "_Complex" | "__complex" | "__complex__" => complex = true,
                _ if base.is_some() => break,
                "void" => base = Some(Types::VOID),
                "_Bool" => base = Some(Types::BOOL),
                "bool" if self.opts.c23() => base = Some(Types::BOOL),
                "char" => base = Some(self.t.plain_char_ty()),
                "int" => base = Some(Types::I32),
                "__int128" | "__int128_t" => base = Some(Types::I128),
                "__uint128_t" => base = Some(Types::U128),
                "float" | "_Float32" => base = Some(Types::F32),
                "_Float16" => base = Some(Types::F16),
                "double" | "_Float64" | "_Float32x" => base = Some(Types::F64),
                "__float128" | "_Float128" => base = Some(Types::F128),
                "_Float64x" => base = Some(self.t.long_double_ty()),
                "__gpucc_aarch64_va_list" | "__gpucc_x86_64_va_list" | "__builtin_va_list" => {
                    base = Some(self.va_list_type())
                }
                "struct" | "union" | "enum" => {
                    self.enter(*i)?;
                    base = Some(self.tag(i, end, &spec.attrs)?);
                    self.nesting -= 1;
                    continue;
                }
                "__typeof__" | "__typeof" | "typeof" | "typeof_unqual" | "__typeof_unqual__"
                    if self.type_start(*i) =>
                {
                    let unqual = w.contains("unqual");
                    self.expect(*i + 1, "(")?;
                    let close = self.close(*i + 1, end)?;
                    let ty = if self.type_start(*i + 2) {
                        let d = self.type_declarator(*i + 2, close)?;
                        spec.base_shape = d.vla;
                        d.ty
                    } else {
                        let e = self.expr(*i + 2, close)?;
                        if let Some((v, level)) = self.vla_designator(e) {
                            let array = matches!(self.kind(self.a.expr(e).ty), T::Array { .. });
                            let skip = level.saturating_sub(usize::from(array));
                            spec.base_shape = self.saved_extents(v, skip);
                            if let Some(extent) = spec.base_shape.last_mut()
                                && expr_has_side_effects(&self.a, &self.t, e)
                            {
                                let size = self.raw(E::VarRef(extent.0), *i);
                                let eval = self.bin(Op::Comma, e, size, *i);
                                let var = self.a.fresh_temp_var(
                                    "typeof_bytes",
                                    Types::U64,
                                    self.span(*i),
                                );
                                *extent = (var, Some(self.synth(eval)?));
                            }
                        }
                        let (mut tc, a) = self.checker();
                        tc.typeof_expr(a, e).map_err(|e| self.err(*i, e))?
                    };
                    base = Some(if unqual { self.t.unqualified(ty) } else { ty });
                    *i = close;
                }
                _ if signed.is_none() && !short && long == 0 && !complex => match self.lookup(w) {
                    Some(Binding::Typedef(ty, shape)) => {
                        base = Some(ty);
                        if let Some(key) = shape {
                            spec.base_shape = self.saved_extents(key, 0);
                        }
                    }
                    _ => break,
                },
                _ => break,
            }
            *i += 1;
        }
        if base.is_none()
            && !short
            && long == 0
            && signed.is_none()
            && !complex
            && !spec.inferred
            && !matches!(
                self.opts.standard,
                Standard::C89 | Standard::Gnu89 | Standard::C95
            )
        {
            return Err(self.err(
                start,
                format!("expected type specifier, got `{}`", self.word(*i)),
            ));
        }
        if base.is_some() {
            spec.inferred = false;
        }
        let mut ty = base.unwrap_or(if complex { Types::F64 } else { Types::I32 });
        if long > 2 || long > 0 && short {
            return Err(self.err(start, "invalid type specifiers"));
        }
        if ty == Types::F64 && long > 0 {
            ty = self.t.long_double_ty();
        } else if ty == Types::I32 && (long > 0 || short) {
            ty = if short { Types::I16 } else { Types::I64 };
        }
        if let Some(signed) = signed {
            let T::Int { bits, .. } = self.kind(ty) else {
                return Err(self.err(start, "signedness on non-integer"));
            };
            ty = self.t.intern_int(bits, signed);
        }
        if complex {
            let T::Float { bits, format } = self.kind(ty) else {
                return Err(self.err(start, "expected floating _Complex element"));
            };
            ty = self
                .t
                .try_intern_complex(bits, format)
                .map_err(|e| self.err(start, e))?;
        }
        if quals.is_atomic()
            && (!(self.t.is_integral_or_unscoped_enum(ty) || self.t.is_pointer(ty))
                || !matches!(self.t.size_of(ty), 1 | 2 | 4 | 8))
        {
            return Err(self.err(
                start,
                "unsupported _Atomic type; use generic atomic builtins",
            ));
        }
        Ok((self.t.intern_qualified(ty, quals), spec))
    }
    fn tag(&mut self, i: &mut usize, end: usize, leading: &Attrs) -> Result<Ty> {
        let at = *i;
        let is_enum = self.word(at) == "enum";
        let kind = if self.word(at) == "union" {
            RecordKind::CUnion
        } else {
            RecordKind::CStruct
        };
        *i += 1;
        let mut attrs = Attrs {
            transparent: leading.transparent,
            packed: leading.packed,
            ..Attrs::default()
        };
        self.attributes(i, end, &mut attrs)?;
        let name = if *i < end && self.ident(*i) {
            let s = self.word(*i).to_string();
            *i += 1;
            Some(s)
        } else {
            None
        };
        self.attributes(i, end, &mut attrs)?;
        let fixed = if is_enum && self.word(*i) == ":" {
            *i += 1;
            Some(self.spec(i, end)?.0)
        } else {
            None
        };
        let definition = *i < end && self.word(*i) == "{";
        if !definition && (attrs.packed || attrs.align.is_some()) {
            return Err(self.err(at, "layout attribute requires a complete tag definition"));
        }
        if !definition && name.is_none() {
            return Err(self.err(at, "expected tag or definition"));
        }
        let prev = name.as_ref().and_then(|name| {
            if definition || self.word(*i) == ";" {
                self.scopes.last()?.tags.get(name).copied()
            } else {
                self.scopes
                    .iter()
                    .rev()
                    .find_map(|s| s.tags.get(name).copied())
            }
        });
        if let Some(ty) = prev
            && !definition
        {
            match self.kind(ty) {
                T::Enum(_) if is_enum => {}
                T::Record(r) if !is_enum && self.t.record_def(r).kind == kind => {}
                _ => return Err(self.err(at, "incompatible tag")),
            }
            return Ok(ty);
        }
        if is_enum {
            let mut variants = vec![];
            let mut n = 0i128;
            if definition {
                let close = self.close(*i, end)?;
                for (lo, hi) in self.parts(*i + 1, close) {
                    if !self.ident(lo) {
                        return Err(self.err(lo, "expected enumerator"));
                    }
                    let ident = self.word(lo).to_string();
                    if hi > lo + 1 {
                        self.expect(lo + 1, "=")?;
                        n = self.constant(lo + 2, hi)?;
                    }
                    variants.push((ident.clone(), n));
                    let ty = if i32::try_from(n).is_ok() {
                        Types::I32
                    } else {
                        Types::I64
                    };
                    self.scope().names.insert(ident, Binding::Constant(n, ty));
                    n = n.wrapping_add(1);
                }
                *i = close + 1;
                self.attributes(i, end, &mut attrs)?;
            }
            let min = variants.iter().map(|(_, n)| *n).min().unwrap_or(0);
            let max = variants.iter().map(|(_, n)| *n).max().unwrap_or(0);
            let signed = min < 0;
            let bits = [8u16, 16, 32, 64, 128]
                .into_iter()
                .find(|&bits| {
                    (bits >= 32 || attrs.packed)
                        && (bits == 128
                            || (min >= -(1i128 << (bits - 1))
                                && max < (1i128 << (bits - u16::from(signed)))))
                })
                .unwrap();
            let underlying_ty = fixed.unwrap_or_else(|| self.t.intern_int(bits, signed));
            let (_, ty) = self.t.register_enum(EnumDef {
                name: name.clone(),
                underlying_ty,
                is_scoped: false,
                enumerators: variants,
            });
            if let Some(name) = name {
                self.scope().tags.insert(name, ty);
            }
            return Ok(ty);
        }
        let (rid, ty) = match prev {
            Some(ty) => {
                let T::Record(r) = self.kind(ty) else {
                    return Err(self.err(at, "not a record"));
                };
                if self.t.record_def(r).is_complete() || self.t.record_def(r).kind != kind {
                    return Err(self.err(at, "conflicting record definition"));
                }
                (r, ty)
            }
            None => self.t.declare_record(name.clone(), kind),
        };
        if let Some(name) = &name {
            self.scope().tags.insert(name.clone(), ty);
        }
        if !definition {
            return Ok(ty);
        }
        let close = self.close(*i, end)?;
        *i += 1;
        let mut members = vec![];
        let mut names = FxHashSet::default();
        while *i < close {
            if self.word(*i) == ";" {
                *i += 1;
                continue;
            }
            if self.static_assert(i, close)? {
                continue;
            }
            let (base, spec) = self.spec(i, close)?;
            loop {
                let mut attr = spec.attrs.clone();
                let Declarator { name, ty, vla, .. } =
                    self.declarator(i, close, base, &spec.base_shape, &mut attr)?;
                if !vla.is_empty() {
                    return Err(self.err(*i, "VLA member is not permitted"));
                }
                if let Some(s) = &name
                    && !names.insert(s.clone())
                {
                    return Err(self.err(*i, "duplicate member"));
                }
                if self.word(*i) == ":" {
                    let next = self.until(*i + 1, close, &[",", ";", "__attribute__"]);
                    let bit_width = self
                        .constant(*i + 1, next)?
                        .try_into()
                        .map_err(|_| self.err(*i, "invalid bitfield width"))?;
                    *i = next;
                    self.attributes(i, close, &mut attr)?;
                    members.push(RecordMemberSpec::Bitfield {
                        name,
                        storage_ty: ty,
                        bit_width,
                        packed: attr.packed,
                        align: attr.align,
                    });
                } else if name.is_some() || self.t.as_record_id(ty).is_some() {
                    members.push(RecordMemberSpec::Field {
                        name,
                        ty,
                        packed: attr.packed,
                        align: attr.align,
                    });
                } else {
                    return Err(self.err(*i, "expected member name"));
                }
                if self.word(*i) != "," {
                    break;
                }
                *i += 1;
            }
            self.expect(*i, ";")?;
            *i += 1;
        }
        *i = close + 1;
        self.attributes(i, end, &mut attrs)?;
        // GCC also accepts the attribute following a typedef declarator.
        if kind.is_union() && self.ident(*i) && self.attr_start(*i + 1) {
            let mut next = *i + 1;
            let mut trailing = Attrs::default();
            self.attributes(&mut next, end, &mut trailing)?;
            attrs.transparent |= trailing.transparent;
        }
        let mut record = RecordSpec::c_struct(name.as_deref(), members);
        record.kind = kind;
        record.is_transparent_union = attrs.transparent;
        record.packed = attrs.packed;
        record.align = attrs.align;
        self.t
            .complete_record_with_backend(rid, record, self.backend)
            .map(|_| ())
            .map_err(|e| self.err(at, e))?;
        Ok(ty)
    }
    fn apply_type_attrs(&mut self, mut ty: Ty, a: &Attrs, i: usize) -> Result<Ty> {
        if let Some(mode) = &a.mode {
            let signed = matches!(self.kind(ty), T::Int { signed: true, .. });
            ty = match mode.trim_matches('_') {
                "QI" => self.t.intern_int(8, signed),
                "HI" => self.t.intern_int(16, signed),
                "SI" => self.t.intern_int(32, signed),
                "DI" | "word" | "pointer" => self.t.intern_int(64, signed),
                "TI" => self.t.intern_int(128, signed),
                "SF" => Types::F32,
                "DF" => Types::F64,
                _ => return Err(self.err(i, "unsupported mode")),
            };
        }
        if a.vector.is_some() && a.lanes.is_some() {
            return Err(self.err(i, "conflicting vector attributes"));
        }
        if let Some(size) = a.vector.or_else(|| {
            a.lanes
                .map(|n| u64::from(n).saturating_mul(self.t.size_of(ty)))
        }) {
            let width = self.t.size_of(ty);
            if !self.t.is_real(ty)
                || a.vector.is_some() && !size.is_power_of_two()
                || width == 0
                || size < width
                || size / width > u16::MAX as u64
            {
                return Err(self.err(i, "invalid vector_size"));
            }
            let q = self.t.top_quals(ty);
            ty = self.t.intern_vector(ty, (size / width) as u16);
            ty = self.t.intern_qualified(ty, q);
        }
        Ok(ty)
    }
    /// Bind prefix pointers inside-out, then reverse suffixes. Parenthesized
    /// declarators defer their inner interval until the outer type is known.
    fn declarator(
        &mut self,
        i: &mut usize,
        end: usize,
        base: Ty,
        base_shape: &[Extent],
        a: &mut Attrs,
    ) -> Result<Declarator> {
        self.enter(*i)?;
        let at = *i;
        let mut pointers = vec![];
        self.attributes(i, end, a)?;
        while *i < end && self.word(*i) == "*" {
            *i += 1;
            let mut q = TypeQuals::NONE;
            while *i < end
                && let Some(c) = qualifier(self.word(*i))
            {
                q = q.union(c);
                *i += 1;
            }
            self.attributes(i, end, a)?;
            pointers.push(q);
        }
        let mut group = None;
        let mut name = None;
        if *i < end
            && self.word(*i) == "("
            && self.word(*i + 1) != ")"
            && !self.type_start(*i + 1)
            && self.word(*i + 1) != "..."
        {
            let close = self.close(*i, end)?;
            group = Some((*i + 1, close));
            *i = close + 1;
        } else if *i < end && self.ident(*i) {
            name = Some(self.word(*i).to_string());
            *i += 1;
        }
        let mut suffixes = vec![];
        self.attributes(i, end, a)?;
        while *i < end && matches!(self.word(*i), "(" | "[") {
            let close = self.close(*i, end)?;
            suffixes.push((*i, close));
            *i = close + 1;
            self.attributes(i, end, a)?;
        }
        let mut ty = self.apply_type_attrs(base, a, at)?;
        for q in pointers {
            let ptr = self.t.intern_ptr(ty);
            ty = self.t.intern_qualified(ptr, q);
        }
        let mut params = vec![];
        let mut vla = base_shape.to_vec();
        let mut param_bounds = Vec::new();
        for (open, close) in suffixes.into_iter().rev() {
            if self.word(open) == "[" {
                let mut start = open + 1;
                while start < close
                    && (qualifier(self.word(start)).is_some() || self.word(start) == "static")
                {
                    start += 1;
                }
                let mut variable = false;
                let len = if start == close {
                    None
                } else if start + 1 == close && self.word(start) == "*" {
                    if self.prototype != Some(true) {
                        return Err(self.err(start, "[*] requires function prototype scope"));
                    }
                    // C 6.7.6.2: unspecified VLA extents are complete types,
                    // unlike [] and distinct from GNU zero-length arrays.
                    variable = true;
                    Some(0)
                } else {
                    let n = if self.current.is_some() || self.prototype.is_some() {
                        let e = self.expr(start, close)?;
                        if !self.t.is_integral_or_unscoped_enum(self.a.expr(e).ty) {
                            return Err(self.err(start, "non-integer array bound"));
                        }
                        let constant = (!expr_has_side_effects(&self.a, &self.t, e))
                            .then(|| {
                                CirConstEval::new(&self.t, &self.a)
                                    .eval_expr(e)
                                    .ok()?
                                    .as_i128()
                            })
                            .flatten();
                        if let Some(n) = constant
                            && vla.is_empty()
                        {
                            n
                        } else {
                            if constant.is_some_and(|n| n < 0) {
                                return Err(self.err(start, "negative array bound"));
                            }
                            let span = self.span(start);
                            let count = self.check(e, Types::U64)?;
                            let width = if let Some(&(inner, _)) = vla.last() {
                                self.raw(E::VarRef(inner), start)
                            } else {
                                self.a.uint_lit(self.t.size_of(ty).into(), Types::U64, span)
                            };
                            let bytes = self.bin(Op::Mul, count, width, start);
                            let bytes = self.synth(bytes)?;
                            let size = self.a.fresh_temp_var("vla_bytes", Types::U64, span);
                            vla.push((size, Some(bytes)));
                            variable = constant.is_none();
                            constant.unwrap_or(0)
                        }
                    } else {
                        self.constant(start, close)?
                    };
                    let n = u64::try_from(n)
                        .map_err(|_| self.err(start, "negative or oversized array bound"))?;
                    if self
                        .t
                        .size_of(ty)
                        .checked_mul(n)
                        .is_none_or(|size| size > isize::MAX as u64)
                    {
                        return Err(self.err(start, "array too large"));
                    }
                    Some(n)
                };
                let array = self
                    .t
                    .try_intern_array(ty, len)
                    .map_err(|e| self.err(open, e))?;
                ty = if variable {
                    self.t.intern_variable_array(ty)
                } else {
                    array
                };
            } else {
                let mut param_tys = vec![];
                let mut variadic = open + 1 == close
                    && !self.opts.c23()
                    && self.opts.language == Language::C
                    && self.word(*i) != "{";
                params.clear();
                // An identifier list is not a prototype. In particular,
                // `register int x` and `__extension__ T x` aren't lists.
                // GCC still accepts K&R definitions in GNU23 mode.
                let old_style = self.opts.standard != Standard::C23
                    && self.opts.language == Language::C
                    && self.ident(open + 1)
                    && !self.decl_start(open + 1)
                    && matches!(self.word(open + 2), "," | ")");
                let outer = self.prototype.replace(self.word(*i) != "{");
                self.scopes.push(Scope::default());
                for (mut pos, last) in self.parts(open + 1, close) {
                    if self.word(pos) == "..." && pos + 1 == last && last == close {
                        variadic = true;
                        break;
                    }
                    if self.word(pos) == "void"
                        && pos + 1 == last
                        && last == close
                        && params.is_empty()
                    {
                        break;
                    }
                    let pstart = pos;
                    let (pty, mut spec) = if old_style {
                        (Types::I32, Spec::default())
                    } else {
                        self.spec(&mut pos, last)?
                    };
                    let d =
                        self.declarator(&mut pos, last, pty, &spec.base_shape, &mut spec.attrs)?;
                    if pos != last || self.t.is_void(d.ty) {
                        return Err(self.err(pos, "invalid parameter"));
                    }
                    let pty = match self.kind(d.ty) {
                        T::Array { elem, .. } => self.t.intern_ptr(elem),
                        T::Func(_) => self.t.intern_ptr(d.ty),
                        _ => d.ty,
                    };
                    param_tys.push(self.t.unqualified(pty));
                    let name = self.a.intern_str(d.name.as_deref().unwrap_or(""));
                    params.push(self.a.push_var(CirVar {
                        name,
                        ty: pty,
                        addr_space: AddrSpace::Default,
                        is_param: true,
                        is_temporary: false,
                        align_override: None,
                        span: self.span(pstart),
                    }));
                    let param = *params.last().unwrap();
                    // C 6.9.1: parameter bound expressions are evaluated at
                    // function entry, not when a prototype is encountered.
                    // The outer bound of an array parameter is evaluated
                    // but not part of the adjusted pointer's stride.
                    let adjusted = matches!(self.kind(d.ty), T::Array { len: Some(_), .. });
                    self.bind_vla_shape(param, &d.vla, adjusted, &mut param_bounds);
                    if let Some(ident) = d.name {
                        self.scope().names.insert(ident, Binding::Local(param));
                    }
                }
                self.scopes.pop();
                self.prototype = outer;
                if old_style {
                    let mut seen = FxHashSet::default();
                    while *i < end && self.decl_start(*i) {
                        let (base, spec) = self.spec(i, end)?;
                        loop {
                            let mut attr = spec.attrs.clone();
                            let param =
                                self.declarator(i, end, base, &spec.base_shape, &mut attr)?;
                            let n = param
                                .name
                                .ok_or_else(|| self.err(*i, "expected parameter name"))?;
                            let k = params
                                .iter()
                                .position(|v| self.a.get_str(self.a.var(*v).name) == n)
                                .ok_or_else(|| self.err(*i, "not in identifier list"))?;
                            if !seen.insert(k) {
                                return Err(self.err(*i, "duplicate parameter declaration"));
                            }
                            let adjusted = match self.kind(param.ty) {
                                T::Array { elem, .. } => self.t.intern_ptr(elem),
                                T::Func(_) => self.t.intern_ptr(param.ty),
                                _ => param.ty,
                            };
                            self.a.vars[params[k].0 as usize].ty = adjusted;
                            // Old-style definitions receive default-promoted
                            // *arguments*, but their local parameter objects
                            // retain the declared types (C17 6.9.1p10).
                            param_tys[k] = if self.t.unqualified(adjusted) == Types::F32 {
                                Types::F64
                            } else {
                                self.checker().0.integer_promote_type(adjusted)
                            };
                            if self.word(*i) != "," {
                                break;
                            }
                            *i += 1;
                        }
                        self.expect(*i, ";")?;
                        *i += 1;
                    }
                    if self.word(*i) != "{" {
                        return Err(self.err(*i, "identifier list requires a function definition"));
                    }
                }
                if matches!(self.kind(ty), T::Func(_) | T::Array { .. }) {
                    return Err(self.err(open, "invalid function return type"));
                }
                ty = self
                    .t
                    .intern_func(FuncSig {
                        ret_ty: ty,
                        params: param_tys,
                        is_variadic: variadic,
                    })
                    .1;
            }
        }
        let result = if let Some((mut lo, hi)) = group {
            let mut inner = Attrs::default();
            let mut d = self.declarator(&mut lo, hi, ty, &[], &mut inner)?;
            if !vla.is_empty() {
                // In `T (*p)[n]` the suffix belongs to the pointee. Bind
                // its saved count to p, not to a stack allocation for p.
                if !d.vla.is_empty() || d.ty != ty && self.pointee(d.ty) != Some(ty) {
                    return Err(self.err(lo, "unsupported nested variably modified declarator"));
                }
                d.vla = vla;
            }
            if lo != hi {
                return Err(self.err(lo, "invalid parenthesized declarator"));
            }
            d
        } else {
            Declarator {
                name,
                ty,
                params,
                vla,
                param_bounds,
            }
        };
        self.nesting -= 1;
        Ok(result)
    }
    pub(super) fn type_name(&mut self, lo: usize, hi: usize) -> Result<Ty> {
        Ok(self.type_name_with_size(lo, hi)?.0)
    }
    fn type_declarator(&mut self, mut lo: usize, hi: usize) -> Result<Declarator> {
        let (ty, mut spec) = self.spec(&mut lo, hi)?;
        let d = self.declarator(&mut lo, hi, ty, &spec.base_shape, &mut spec.attrs)?;
        if lo != hi || d.name.is_some() {
            return Err(self.err(lo, "expected type name"));
        }
        Ok(d)
    }
    pub(super) fn type_name_with_size(
        &mut self,
        lo: usize,
        hi: usize,
    ) -> Result<(Ty, Option<ExprId>)> {
        let d = self.type_declarator(lo, hi)?;
        if !matches!(self.kind(d.ty), T::Array { .. }) {
            return Ok((d.ty, None));
        }
        let mut sizes = d.vla.into_iter().rev();
        let bytes = sizes.next().map(|(var, init)| {
            let outer = init.unwrap_or_else(|| self.raw(E::VarRef(var), lo));
            sizes.fold(outer, |body, (tmp_var, init)| match init {
                None => body,
                Some(init) => self.value(
                    E::LetTmp {
                        tmp_var,
                        init,
                        body,
                    },
                    Types::U64,
                    lo,
                ),
            })
        });
        Ok((d.ty, bytes))
    }
    /// Bound storage belongs to the function, but assignments must stay at
    /// the cast site (including inside a short-circuit or unevaluated arm).
    pub(super) fn cast_type(
        &mut self,
        lo: usize,
        hi: usize,
    ) -> Result<(Ty, Option<(VarId, ExprId)>)> {
        let d = self.type_declarator(lo, hi)?;
        if d.vla.is_empty() || !self.t.is_pointer(d.ty) {
            return Ok((d.ty, None));
        }
        let mut sequence = None;
        for &(var, init) in &d.vla {
            if let Some(rhs) = init {
                self.cast_temps.push(
                    self.a
                        .push_stmt(S::VarDecl { var, init: None }, self.span(lo)),
                );
                let lhs = self.raw(E::VarRef(var), lo);
                let store = self.raw(
                    E::Assign {
                        op: AssignOp::Assign,
                        lhs,
                        rhs,
                    },
                    lo,
                );
                sequence = Some(match sequence {
                    None => store,
                    Some(prev) => self.bin(Op::Comma, prev, store, lo),
                });
            }
        }
        let key = d.vla.last().unwrap().0;
        self.vla_sizes
            .insert(key, d.vla.iter().rev().map(|&(id, _)| id).collect());
        Ok((
            d.ty,
            Some((key, sequence.unwrap_or_else(|| self.int(0, lo)))),
        ))
    }
    fn saved_extents(&self, owner: VarId, skip: usize) -> Vec<Extent> {
        self.vla_sizes[&owner]
            .iter()
            .skip(skip)
            .rev()
            .map(|&v| (v, None))
            .collect()
    }
    fn bind_vla_shape(
        &mut self,
        owner: VarId,
        shape: &[Extent],
        adjusted: bool,
        out: &mut Vec<StmtId>,
    ) {
        if shape.len() > usize::from(adjusted) {
            let sizes = shape
                .iter()
                .rev()
                .skip(usize::from(adjusted))
                .map(|&(id, _)| id);
            self.vla_sizes.insert(owner, sizes.collect());
        }
        for &(var, init) in shape {
            if init.is_some() {
                out.push(
                    self.a
                        .push_stmt(S::VarDecl { var, init }, self.a.var(var).span),
                );
            }
        }
    }
    fn static_assert(&mut self, i: &mut usize, end: usize) -> Result<bool> {
        if !matches!(self.word(*i), "static_assert" | "_Static_assert") {
            return Ok(false);
        }
        self.expect(*i + 1, "(")?;
        let close = self.close(*i + 1, end)?;
        let sep = self.until(*i + 2, close, &[","]);
        if self.constant(*i + 2, sep)? == 0 {
            return Err(self.err(
                *i,
                format!(
                    "static assertion failed: {}",
                    if sep < close { self.word(sep + 1) } else { "" }
                ),
            ));
        }
        self.expect(close + 1, ";")?;
        *i = close + 2;
        Ok(true)
    }
    pub(super) fn translation_unit(&mut self) -> Result<()> {
        let end = self.v.tokens.len();
        let mut i = 0;
        while i < end {
            if self.word(i) == ";" {
                i += 1;
                continue;
            }
            if self.word(i) == "__attribute__" && self.word(i + 3) == "__symver_pair__" {
                // A file-scope .symver emitted by preproc::norm can target
                // an alias as well as an ordinary function or object.
                let close = self.close(i + 1, end)?;
                self.expect(i + 4, "(")?;
                self.expect(i + 6, ",")?;
                self.expect(close + 1, ";")?;
                self.symbols.symbol_aliases.push(SymbolAlias {
                    alias_name: gpucc_preproc::norm::decode_c_string_literal(self.word(i + 7)),
                    target_name: gpucc_preproc::norm::decode_c_string_literal(self.word(i + 5)),
                    is_symver: true,
                    visibility: SymVisibility::Default,
                    linkage: None,
                });
                i = close + 2;
                continue;
            }
            self.declaration(&mut i, end, &mut vec![])?;
        }
        // lower_cir keeps the first equally strong tentative definition.
        // Propagate the final composite bound to *all* declarations, even
        // through a chain of intervening `extern` declarations. Complete an
        // unbounded tentative only at end of TU, never an extern-only array.
        let mut bounds = FxHashMap::default();
        for (i, decl) in self.a.decls.iter().enumerate() {
            if let CirDecl::GlobalVar { name, ty, .. } = *decl
                && let T::Array { len, .. } = self.kind(ty)
            {
                if let Some(n) = len {
                    bounds.insert(name, n);
                } else if !self
                    .symbols
                    .extern_globals
                    .get(&DeclId(i as u32))
                    .copied()
                    .unwrap_or(false)
                {
                    bounds.entry(name).or_insert(1);
                }
            }
        }
        for decl in &mut self.a.decls {
            if let CirDecl::GlobalVar { name, ty, .. } = decl
                && let T::Array { elem, len: None } = *self.t.get(*ty)
                && let Some(&n) = bounds.get(name)
            {
                *ty = self.t.intern_array(elem, Some(n));
            }
        }
        Ok(())
    }
    fn compatible_prototypes(&self, x: FuncSigId, y: FuncSigId) -> bool {
        let (a, b) = (self.t.func_sig(x), self.t.func_sig(y));
        a.ret_ty == b.ret_ty && a.is_variadic == b.is_variadic
            && a.params.len() == b.params.len()
            && a.params.iter().zip(&b.params).all(|(&l, &r)| {
                l == r || matches!((self.pointee(l), self.pointee(r)), (Some(p), Some(q))
                    if self.t.top_quals(p) == self.t.top_quals(q) && self.t.compatible_c_arrays(p, q))
            })
    }
    pub(super) fn declaration(
        &mut self,
        i: &mut usize,
        end: usize,
        out: &mut Vec<StmtId>,
    ) -> Result<()> {
        let start = *i;
        if self.static_assert(i, end)? {
            return Ok(());
        }
        if self.attr_start(*i) {
            let mut after = *i;
            let mut leading = Attrs::default();
            self.attributes(&mut after, end, &mut leading)?;
            if self.word(after) == ";" && leading.fallthrough {
                // The end of a scoped case arm can intervene, as in xz's
                // `case A: { ...; FALLTHROUGH; } case B:`.
                let mut next = after + 1;
                while self.word(next) == "}" {
                    next += 1;
                }
                if self.switches.is_empty() || !matches!(self.word(next), "case" | "default") {
                    return Err(self.err(start, "fallthrough must precede a case or default label"));
                }
                *i = after + 1;
                return Ok(());
            }
        }
        let (base, mut spec) = self.spec(i, end)?;
        // Evaluate a shared typeof specifier once for all declarators.
        for (var, init) in &mut spec.base_shape {
            if init.is_some() {
                out.push(self.a.push_stmt(
                    S::VarDecl {
                        var: *var,
                        init: init.take(),
                    },
                    self.a.var(*var).span,
                ));
            }
        }
        if self.word(*i) == ";" && matches!(self.kind(base), T::Record(_) | T::Enum(_)) {
            *i += 1;
            return Ok(());
        }
        let global = self.current.is_none();
        loop {
            let at = *i;
            let span = self.span(at);
            let mut attrs = spec.attrs.clone();
            let Declarator {
                name,
                mut ty,
                params,
                mut vla,
                param_bounds,
            } = self.declarator(i, end, base, &spec.base_shape, &mut attrs)?;
            let ident = name.ok_or_else(|| self.err(at, "expected declarator name"))?;
            let name = self.a.intern_str(&ident);
            let init = self.word(*i) == "=";
            if spec.constexpr && !init {
                return Err(self.err(at, "constexpr object requires an initializer"));
            }
            if init && (spec.typedef || matches!(self.kind(ty), T::Func(_))) {
                return Err(self.err(at, "invalid initializer"));
            }
            if let Some(AlignSpec::IsoAlignas(n)) = attrs.align
                && n < self.t.align_of(ty)
            {
                return Err(self.err(at, "alignment weakens natural alignment"));
            }
            let next = if init {
                self.until(*i + 1, end, &[",", ";"])
            } else {
                *i
            };
            let mut inferred = None;
            if spec.inferred {
                if !init {
                    return Err(self.err(at, "missing initializer for inferred type"));
                }
                let e = self.expr(*i + 1, next)?;
                ty = self.a.expr(e).ty;
                if let Some((v, level)) = self.vla_stride(e) {
                    vla = self.saved_extents(v, level);
                }
                inferred = Some(match self.kind(ty) {
                    T::Array { elem, .. } => {
                        ty = self.t.intern_ptr(elem);
                        self.check(e, ty)?
                    }
                    T::Func(_) => {
                        ty = self.t.intern_ptr(ty);
                        self.check(e, ty)?
                    }
                    _ => e,
                });
            }
            let array = matches!(self.kind(ty), T::Array { .. });
            let zero_vla = array
                && init
                && self.opts.c23()
                && next == *i + 3
                && self.word(*i + 1) == "{"
                && self.word(*i + 2) == "}";
            if !vla.is_empty()
                && (global
                    || spec.constexpr
                    || spec.external
                    || spec.internal
                    || spec.tls
                    || array && init && !zero_vla
                    || !array && !self.t.is_pointer(ty))
            {
                return Err(self.err(at, "VLA requires an uninitialized automatic object"));
            }
            if !vla.is_empty() {
                self.active_vm.push(at);
            }
            if spec.typedef {
                if let Some(align) = attrs.align {
                    ty = self
                        .t
                        .apply_gnu_typedef_align(ty, align.bytes())
                        .map_err(|e| self.err(at, e))?;
                }
                let shape = vla.last().map(|&(key, _)| {
                    self.bind_vla_shape(key, &vla, false, out);
                    key
                });
                if let Some(old) = self
                    .scope()
                    .names
                    .insert(ident, Binding::Typedef(ty, shape))
                    && !matches!(old,Binding::Typedef(t, None) if ty==t && shape.is_none())
                {
                    return Err(self.err(at, "conflicting typedef"));
                }
            } else if global
                || spec.internal
                || spec.external
                || spec.tls
                || matches!(self.kind(ty), T::Func(_))
            {
                let sym = if !global && (spec.internal || spec.tls && !spec.external) {
                    self.a
                        .intern_str(&format!(".Lstatic.{}.{}", self.a.decls.len(), ident))
                } else {
                    name
                };
                let mut linkage =
                    if spec.internal || spec.constexpr || !global && spec.tls && !spec.external {
                        Linkage::Internal
                    } else if attrs.weak {
                        Linkage::WeakODR
                    } else {
                        Linkage::External
                    };
                if global && let Some(old) = self.lookup(&ident) {
                    let Binding::Global(old) = old else {
                        return Err(self.err(at, "conflicting declaration"));
                    };
                    let (old_ty, old_linkage) = match *self.a.decl(old) {
                        CirDecl::Function {
                            func_ty, linkage, ..
                        } => (func_ty, linkage),
                        CirDecl::GlobalVar {
                            ty,
                            linkage,
                            is_tls,
                            ..
                        } => {
                            if is_tls != spec.tls {
                                return Err(self.err(at, "inconsistent thread storage"));
                            }
                            (ty, linkage)
                        }
                    };
                    if old_ty != ty {
                        match (self.kind(old_ty), self.kind(ty)) {
                            (T::Array { elem: a, len: l }, T::Array { elem: b, len: r })
                                if a == b && (l.is_none() || r.is_none()) =>
                            {
                                if r.is_none() {
                                    ty = old_ty;
                                } else if let CirDecl::GlobalVar { ty: slot, .. } =
                                    self.a.decl_mut(old)
                                {
                                    *slot = ty;
                                }
                            }
                            (T::Func(x), T::Func(y)) if self.compatible_prototypes(x, y) => {}
                            (T::Func(x), T::Func(y))
                                if !self.opts.c23()
                                    && self.t.func_sig(x).ret_ty == self.t.func_sig(y).ret_ty
                                    && [x, y].iter().any(|&sig| {
                                        let f = self.t.func_sig(sig);
                                        f.is_variadic && f.params.is_empty()
                                    }) => {}
                            _ => {
                                return Err(
                                    self.err(at, format!("conflicting types for `{ident}`"))
                                );
                            }
                        }
                    }
                    if matches!(old_linkage, Linkage::Internal | Linkage::WeakODR) {
                        linkage = old_linkage;
                    }
                    if let Some(&prior) = self.symbols.function_attrs.get(&old) {
                        attrs.function.merge(prior);
                    }
                    if let Some(&v) = self.symbols.visibilities.get(&old) {
                        attrs.visibility.get_or_insert(v);
                    }
                }
                let id = if let T::Func(sig) = self.kind(ty) {
                    let definition = self.word(*i) == "{";
                    if spec.tls {
                        return Err(self.err(at, "function cannot be thread local"));
                    }
                    if spec.inline && spec.external && attrs.gnu_inline {
                        linkage = Linkage::Internal;
                    }
                    if spec.inline
                        && !spec.external
                        && linkage == Linkage::External
                        && !matches!(self.opts.standard, Standard::Gnu89)
                    {
                        linkage = Linkage::WeakODR;
                    }
                    if definition && !global {
                        return Err(self.err(*i, "nested function definition"));
                    }
                    let mut incoming = params.clone();
                    let mut conversions = vec![];
                    if definition {
                        for (idx, arg) in incoming.iter_mut().enumerate() {
                            let var = self.a.var(*arg);
                            let slot = *self.t.func_sig(sig).params.get(idx).ok_or_else(|| {
                                self.err(at, "parameter does not match function declarator")
                            })?;
                            if self.t.unqualified(var.ty) != slot {
                                let local = *arg;
                                self.a.vars[local.0 as usize].is_param = false;
                                *arg = self.a.push_var(CirVar { ty: slot, ..var });
                                let src = self.raw(E::VarRef(*arg), at);
                                let cast = self.cast(src, var.ty, at)?;
                                let init = Some(self.synth(cast)?);
                                conversions
                                    .push(self.a.push_stmt(S::VarDecl { var: local, init }, span));
                            }
                        }
                    }
                    let id = self.a.push_decl(CirDecl::Function {
                        name: sym,
                        sig,
                        func_ty: ty,
                        params: incoming,
                        body: None,
                        exec_space: if self.opts.target == TargetArch::Ptx {
                            ExecSpace::Device
                        } else {
                            ExecSpace::Host
                        },
                        linkage,
                        span,
                    });
                    self.scope()
                        .names
                        .insert(ident.clone(), Binding::Global(id));
                    if attrs.function != FunctionAttrs::default() {
                        self.symbols.function_attrs.insert(id, attrs.function);
                    }
                    let unused = definition
                        && spec.inline
                        && linkage == Linkage::Internal
                        && !attrs.function.used
                        && attrs.ctor.is_none()
                        && attrs.dtor.is_none()
                        && self.mentions.get(ident.as_str()) == Some(&1);
                    if unused
                        && self
                            .source_map
                            .and_then(|m| m.location_at(span.col - 1))
                            .is_some_and(|loc| loc.is_system_header)
                    {
                        // No user, prototype, alias target or asm operand can
                        // refer to this optional inline header definition.
                        // Do not instantiate target-only ACLE wrapper bodies.
                        self.omit.insert(id);
                        *i = self.close(*i, end)? + 1;
                        return Ok(());
                    }
                    if definition {
                        self.current = Some((name, self.t.func_sig(sig).ret_ty));
                        self.variadic = self.t.func_sig(sig).is_variadic;
                        self.scopes.push(Scope::default());
                        for v in params {
                            let n = self.a.get_str(self.a.var(v).name).to_string();
                            if !n.is_empty()
                                && self.scope().names.insert(n, Binding::Local(v)).is_some()
                            {
                                return Err(self.err(at, "duplicate parameter"));
                            }
                        }
                        let (mut body, _) = self.block(i, end, false)?;
                        for (target, pos, active) in std::mem::take(&mut self.gotos) {
                            let Some(destination) = self.labels.get(&target) else {
                                return Err(self.err(
                                    pos + 1,
                                    format!("undefined label `{}`", self.a.get_str(target)),
                                ));
                            };
                            if !active.starts_with(destination) {
                                return Err(self.err(pos, format!(
                                    "{ident}: goto {} enters a cleanup scope, bypassing a variably modified declaration",
                                    self.a.get_str(target)
                                )));
                            }
                        }
                        self.labels.clear();
                        if unused {
                            self.omit.insert(id);
                        }
                        conversions.append(&mut self.cast_temps);
                        conversions.extend(param_bounds);
                        if !conversions.is_empty() {
                            conversions.push(body);
                            body = self.scope_stmt(&conversions, &[], at);
                        }
                        self.scopes.pop();
                        self.current = None;
                        self.variadic = false;
                        if let CirDecl::Function { body: slot, .. } = self.a.decl_mut(id) {
                            *slot = Some(body);
                        }
                    }
                    if let Some(priority) = attrs.ctor {
                        self.symbols.ctors.push((id, priority));
                    }
                    if let Some(priority) = attrs.dtor {
                        self.symbols.dtors.push((id, priority));
                    }
                    id
                } else {
                    if self.t.is_void(ty) {
                        return Err(self.err(at, "object of void type"));
                    }
                    if !init && !spec.external && linkage == Linkage::External {
                        linkage = Linkage::Common;
                    }
                    let mut element = ty;
                    while let T::Array { elem, .. } = self.kind(element) {
                        element = elem;
                    }
                    let addr_space = if self.opts.target == TargetArch::Ptx
                        && self.t.top_quals(element).is_const()
                    {
                        AddrSpace::Constant
                    } else {
                        AddrSpace::Default
                    };
                    let id = self.a.push_decl(CirDecl::GlobalVar {
                        name: sym,
                        ty,
                        addr_space,
                        init: None,
                        is_const: self.t.top_quals(ty).is_const(),
                        is_tls: spec.tls,
                        linkage,
                        align_override: attrs.align.map(AlignSpec::bytes),
                        span,
                    });
                    self.scope()
                        .names
                        .insert(ident.clone(), Binding::Global(id));
                    self.symbols
                        .extern_globals
                        .insert(id, spec.external && !init);
                    if init {
                        let e = if let Some(e) = inferred {
                            e
                        } else {
                            self.initializer(&mut ty, *i + 1, next)?
                        };
                        if spec.constexpr {
                            CirConstEval::new(&self.t, &self.a)
                                .eval_expr(e)
                                .map_err(|err| self.err(at, err))?;
                        }
                        if let CirDecl::GlobalVar { init, ty: slot, .. } = self.a.decl_mut(id) {
                            *init = Some(e);
                            *slot = ty;
                        }
                    }
                    id
                };
                if let Some(section) = attrs.section {
                    self.symbols.sections.insert(id, section);
                }
                if let Some(v) = attrs.visibility {
                    self.symbols.visibilities.insert(id, v);
                }
                if let Some(alias) = attrs.alias.as_ref().or(attrs.symver.as_ref()) {
                    let is_symver = attrs.symver.is_some();
                    let (alias_name, target_name) = if is_symver {
                        (alias.clone(), ident)
                    } else {
                        self.omit.insert(id);
                        (ident, alias.clone())
                    };
                    self.symbols.symbol_aliases.push(SymbolAlias {
                        alias_name,
                        target_name,
                        is_symver,
                        visibility: attrs.visibility.unwrap_or_default(),
                        linkage: Some(if attrs.weak {
                            SymLinkage::Weak
                        } else {
                            SymLinkage::Global
                        }),
                    });
                }
                if matches!(self.a.decl(id), CirDecl::Function { body: Some(_), .. }) {
                    return Ok(());
                }
            } else {
                let var = self.a.push_var(CirVar {
                    name,
                    ty,
                    addr_space: AddrSpace::Default,
                    is_param: false,
                    is_temporary: false,
                    align_override: attrs.align.map(AlignSpec::bytes),
                    span,
                });
                if self.scopes.len() == 3 && self.scopes[1].names.contains_key(&ident) {
                    return Err(self.err(at, "redeclaration of parameter"));
                }
                if self
                    .scope()
                    .names
                    .insert(ident.clone(), Binding::Local(var))
                    .is_some()
                {
                    return Err(self.err(at, "redeclaration of local"));
                }
                self.bind_vla_shape(var, &vla, false, out);
                let value = if array && let Some(&(len, _)) = vla.last() {
                    let size = self.raw(E::VarRef(len), at);
                    let size = self.synth(size)?;
                    let align = self
                        .t
                        .align_of(ty)
                        .max(attrs.align.map_or(1, AlignSpec::bytes));
                    Some(self.intrinsic(
                        BuiltinId::StackAlloc {
                            align,
                            scoped: true,
                            zeroed: zero_vla,
                        },
                        &[size],
                        ty,
                        at,
                    ))
                } else if init {
                    let e = if let Some(e) = inferred {
                        e
                    } else {
                        self.initializer(&mut ty, *i + 1, next)?
                    };
                    if spec.constexpr {
                        let v = CirConstEval::new(&self.t, &self.a)
                            .eval_expr(e)
                            .map_err(|err| self.err(at, err))?;
                        if let Some(n) = v.as_i128() {
                            self.scope().names.insert(ident, Binding::Constant(n, ty));
                        }
                    }
                    self.a.vars[var.0 as usize].ty = ty;
                    Some(e)
                } else {
                    None
                };
                if !self.t.is_complete(ty) {
                    return Err(self.err(at, "incomplete local object type"));
                }
                if let Some(callback) = attrs.cleanup {
                    let Some(Binding::Global(cleanup_fn)) = self.lookup(&callback) else {
                        return Err(self.err(at, "unknown cleanup function"));
                    };
                    let CirDecl::Function { sig, .. } = self.a.decl(cleanup_fn) else {
                        return Err(self.err(at, "expected cleanup function"));
                    };
                    let params = &self.t.func_sig(*sig).params;
                    if params.len() != 1
                        || self.pointee(params[0]).is_none_or(|p| {
                            !self.t.is_void(p) && self.t.unqualified(p) != self.t.unqualified(ty)
                        })
                    {
                        return Err(self.err(at, "invalid cleanup signature"));
                    }
                    self.scope()
                        .cleanups
                        .push(CleanupAction::AttrCleanup { var, cleanup_fn });
                }
                out.push(self.a.push_stmt(S::VarDecl { var, init: value }, span));
            }
            *i = next;
            if self.word(*i) != "," {
                break;
            }
            *i += 1;
        }
        if *i == start {
            return Err(self.err(start, "expected declaration"));
        }
        self.expect(*i, ";")?;
        *i += 1;
        Ok(())
    }
}
