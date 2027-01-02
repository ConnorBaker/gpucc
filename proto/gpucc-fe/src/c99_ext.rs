//! C99 / C11 Language Extensions for `gpucc-fe`:
//! - Complete scalar types (`_Bool`/`bool`, `uint8_t`, `int16_t`, `uint16_t`, `uint32_t`, `double` `F64`,
//!   `size_t`, `uintptr_t`, `intptr_t`, `ptrdiff_t`) & C99 usual arithmetic conversions.
//! - `typedef`, `enum` (named & anonymous), `union` (offset-0 aligned layout), fixed-size arrays,
//!   and function pointer declarators (`int (*fn)(int, int)`).
//! - Compile-time constant expression evaluation & global `.data` / `.bss` / `.rodata` initializer packing.
//! - Core GCC builtins (`__builtin_expect`, `__builtin_clz*`, `__builtin_ctz*`, `__builtin_popcount*`,
//!   `__builtin_bswap*`, `__atomic_load_n`, `__atomic_store_n`, `__atomic_fetch_add`, `__sync_synchronize`).

use crate::dyck::DyckTree;
use crate::expr_ansv::{
    BinExprOp, ExprCartesianTree, ExprNodeKind, GenericAssoc, IntLitVal, NO_EXPR, ParsedTypeSpec,
    UnaryExprOp, decode_string_literal, parse_expr_ansv, try_parse_type_slice,
};
use crate::hir::{
    HirAggLayoutAttr, HirAggMemberRef, HirAggMemberSpec, HirGlobalVar, HirType, HirTypeTable,
    StructId, TlsLayout, TypeId,
};
use crate::lexer::{TokKind, TokTable};
use gpucc_algebra::{ComputeBackend, SequentialBackend};
use gpucc_ir::mir::{
    BitIntrinsicKind, DataReloc, GlobalSectionKind, SymLinkage, string_literal_bytes,
};
use rustc_hash::FxHashMap;

/// Built-in `<stdint.h>` / `<stddef.h>` / `<sys/types.h>` identifier aliases recognized even when
/// `#include <stdint.h>` was stripped as a preprocessor directive by Pass 1.
pub fn is_builtin_c99_typedef(ident: &str) -> bool {
    matches!(
        ident,
        "int8_t"
            | "__int8_t"
            | "uint8_t"
            | "__uint8_t"
            | "int16_t"
            | "__int16_t"
            | "uint16_t"
            | "__uint16_t"
            | "int32_t"
            | "__int32_t"
            | "uint32_t"
            | "__uint32_t"
            | "int64_t"
            | "__int64_t"
            | "uint64_t"
            | "__uint64_t"
            | "size_t"
            | "ssize_t"
            | "uintptr_t"
            | "intptr_t"
            | "ptrdiff_t"
            | "__builtin_va_list"
            | "__gpucc_aarch64_va_list"
            | "__gpucc_x86_64_va_list"
            | "__gpucc_aarch64_long_double"
            | "__gpucc_x86_64_long_double"
    )
}

pub fn resolve_builtin_c99_type(name: &str) -> Option<TypeId> {
    match name {
        "void" => Some(HirTypeTable::VOID),
        "bool" | "_Bool" => Some(HirTypeTable::BOOL),
        "char" | "schar" | "int8_t" | "__int8_t" => Some(HirTypeTable::I8),
        "uchar" | "uint8_t" | "__uint8_t" => Some(HirTypeTable::U8),
        "short" | "int16_t" | "__int16_t" => Some(HirTypeTable::I16),
        "ushort" | "uint16_t" | "__uint16_t" => Some(HirTypeTable::U16),
        "int" | "int32_t" | "__int32_t" => Some(HirTypeTable::I32),
        "uint" | "uint32_t" | "__uint32_t" => Some(HirTypeTable::U32),
        "long" | "int64_t" | "__int64_t" | "ssize_t" | "intptr_t" | "ptrdiff_t" => {
            Some(HirTypeTable::I64)
        }
        "ulong" | "uint64_t" | "__uint64_t" | "size_t" | "uintptr_t" => Some(HirTypeTable::U64),
        "float" => Some(HirTypeTable::F32),
        "double" => Some(HirTypeTable::F64),
        _ => None,
    }
}

/// C99 <complex.h> projection and conjugation families. As with the other
/// math builtins the spelling fixes the argument type, not the operand.
pub(crate) fn complex_builtin<'a>(
    name: &'a str,
    types: &HirTypeTable,
) -> Option<(&'a str, TypeId)> {
    let name = name.strip_prefix("__builtin_").unwrap_or(name);
    let (fun, elem) = if let Some(fun) = name.strip_suffix('f') {
        (fun, HirTypeTable::F32)
    } else if matches!(name, "creall" | "cimagl" | "conjl") {
        (&name[..name.len() - 1], types.long_double_ty())
    } else {
        (name, HirTypeTable::F64)
    };
    matches!(fun, "creal" | "cimag" | "conj").then(|| (fun, types.complex_of(elem).unwrap()))
}

/// glibc <tgmath.h> passes candidate function *designators* followed by
/// the value. Don't evaluate or take the addresses of the unused functions.
pub(crate) fn complex_tgmath<'a>(
    tree: &'a ExprCartesianTree,
    args: &[u32],
) -> Option<(&'a str, u32)> {
    let (&arg, candidates) = args.split_last()?;
    let &[f, d, l, ..] = candidates else {
        return None;
    };
    let ident = |idx: u32| match tree.kinds.get(idx as usize)? {
        ExprNodeKind::Ident(s) => Some(s.as_str()),
        _ => None,
    };
    let name = ident(d)?;
    (matches!(name, "conj" | "creal" | "cimag")
        && ident(f)?.strip_suffix('f') == Some(name)
        && ident(l)?.strip_suffix('l') == Some(name))
    .then_some((name, arg))
}

pub(crate) fn complex_tgmath_type(types: &HirTypeTable, operand: TypeId) -> TypeId {
    let elem = types.complex_elem(operand).unwrap_or(operand);
    types
        .complex_of(elem)
        .unwrap_or_else(|| types.complex_of(HirTypeTable::F64).unwrap())
}

/// C99 Section 6.3.1.1 integer promotion: narrow integer types (`_Bool`, `char`, `unsigned char`,
/// `short`, `unsigned short`) promote to `int` (`I32`).
#[inline]
pub fn promote_c99_integer(ty: TypeId) -> TypeId {
    if matches!(
        ty,
        HirTypeTable::BOOL
            | HirTypeTable::I8
            | HirTypeTable::U8
            | HirTypeTable::I16
            | HirTypeTable::U16
    ) {
        HirTypeTable::I32
    } else {
        ty
    }
}

/// C99 Section 6.3.1.8 Usual Arithmetic Conversions on LP64 Linux (`aarch64` / `x86_64`).
pub fn usual_arithmetic_type(a: TypeId, b: TypeId) -> TypeId {
    if a == HirTypeTable::F64 || b == HirTypeTable::F64 {
        return HirTypeTable::F64;
    }
    if a == HirTypeTable::F32 || b == HirTypeTable::F32 {
        return HirTypeTable::F32;
    }
    let pa = promote_c99_integer(a);
    let pb = promote_c99_integer(b);
    if pa == pb {
        return pa;
    }
    if pa == HirTypeTable::U64 || pb == HirTypeTable::U64 {
        return HirTypeTable::U64;
    }
    if pa == HirTypeTable::I64 || pb == HirTypeTable::I64 {
        // 64-bit signed `long` represents all values of 32-bit `unsigned int` & `int`.
        return HirTypeTable::I64;
    }
    if pa == HirTypeTable::U32 || pb == HirTypeTable::U32 {
        return HirTypeTable::U32;
    }
    HirTypeTable::I32
}

/// C99 Section 6.5.2.2 Default Argument Promotions for variadic (`...`) call arguments:
/// `float` -> `double`, and narrow integers (`_Bool`, `char`, `uchar`, `short`, `ushort`) -> `int`.
pub fn default_variadic_arg_type(ty: TypeId) -> TypeId {
    if ty == HirTypeTable::F32 {
        HirTypeTable::F64
    } else {
        promote_c99_integer(ty)
    }
}

/// Recognize an abstract function pointer type slice `RetType (*)(Param1, Param2, ...)`
/// inside `try_parse_type_slice` without requiring a `DyckTree`.
pub fn try_parse_abstract_fn_ptr_slice(
    src: &str,
    tokens: &TokTable,
    start: usize,
    end: usize,
    known_type_names: &[String],
) -> Option<ParsedTypeSpec> {
    if end < start + 5 || !matches!(tokens.kinds[end - 1], TokKind::RParen | TokKind::RBracket) {
        return None;
    }
    // Find top-level `(` of `(*)`
    let mut depth = 0i32;
    let mut lp1 = None;
    let mut rp1 = None;
    for idx in start..end {
        match tokens.kinds[idx] {
            TokKind::LParen => {
                if depth == 0 && lp1.is_none() {
                    lp1 = Some(idx);
                }
                depth += 1;
            }
            TokKind::RParen => {
                depth -= 1;
                if depth < 0 {
                    return None;
                }
                if depth == 0 && lp1.is_some() && rp1.is_none() {
                    rp1 = Some(idx);
                    break;
                }
            }
            _ => {}
        }
    }
    let (lp1, rp1) = (lp1?, rp1?);
    if lp1 == start || rp1 <= lp1 + 1 || rp1 + 1 >= end {
        return None;
    }
    // Inside `lp1 + 1 .. rp1` must be one or more `*` (abstract function pointer `(*)`).
    let mut ptr_depth = 0usize;
    for k in (lp1 + 1)..rp1 {
        match tokens.kinds[k] {
            TokKind::Star => ptr_depth += 1,
            TokKind::KwConst | TokKind::KwVolatile => {}
            _ => return None,
        }
    }
    if ptr_depth == 0 {
        return None;
    }
    let lp2 = rp1 + 1;
    if tokens.kinds[lp2] == TokKind::LBracket {
        // Abstract pointer-to-array type `ElemType (*)(...)` vs `ElemType (*)[N][M]`!
        let mut cur = lp2;
        let mut dims = Vec::new();
        while cur < end {
            if tokens.kinds[cur] != TokKind::LBracket {
                return None;
            }
            let mut d = 0i32;
            let mut rbr = None;
            for k in cur..end {
                match tokens.kinds[k] {
                    TokKind::LBracket => d += 1,
                    TokKind::RBracket => {
                        d -= 1;
                        if d == 0 {
                            rbr = Some(k);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let rbr = rbr?;
            if cur + 1 >= rbr {
                return None;
            }
            if let Some(lit) = (cur + 2 == rbr && tokens.kinds[cur + 1] == TokKind::IntLit)
                .then(|| crate::expr_ansv::parse_int_literal(tokens.text(src, cur + 1)).ok())
                .flatten()
                .and_then(|v| (v.bits > 0 && v.bits <= u32::MAX as u64).then_some(v.bits as u32))
            {
                dims.push(Ok(lit));
            } else {
                let b0 = tokens.offsets[cur + 1] as usize;
                let b1 = tokens.offsets[rbr - 1] as usize + tokens.lengths[rbr - 1] as usize;
                dims.push(Err(src[b0..b1].to_string()));
            }
            cur = rbr + 1;
        }
        let mut spec = try_parse_type_slice(src, tokens, start, lp1, known_type_names)?;
        for d in dims.into_iter().rev() {
            spec = match d {
                Ok(len) => ParsedTypeSpec::Array(Box::new(spec), len),
                Err(bound_src) => ParsedTypeSpec::ArrayExpr {
                    elem: Box::new(spec),
                    bound_src,
                },
            };
        }
        for _ in 0..ptr_depth {
            spec = ParsedTypeSpec::Ptr(Box::new(spec));
        }
        return Some(spec);
    }
    if tokens.kinds[lp2] != TokKind::LParen || tokens.kinds[end - 1] != TokKind::RParen {
        return None;
    }
    // Verify `lp2` matches `end - 1`.
    let mut d2 = 0i32;
    for k in lp2..end {
        match tokens.kinds[k] {
            TokKind::LParen => d2 += 1,
            TokKind::RParen => {
                d2 -= 1;
                if d2 == 0 && k != end - 1 {
                    return None;
                }
            }
            _ => {}
        }
    }
    if d2 != 0 {
        return None;
    }

    let ret_spec = try_parse_type_slice(src, tokens, start, lp1, known_type_names)?;
    let (params, variadic) =
        parse_abstract_or_named_param_specs(src, tokens, lp2 + 1, end - 1, known_type_names)?;
    let mut fn_spec = ParsedTypeSpec::FnPtr {
        ret: Box::new(ret_spec),
        params,
        variadic,
    };
    for _ in 1..ptr_depth {
        fn_spec = ParsedTypeSpec::Ptr(Box::new(fn_spec));
    }
    Some(fn_spec)
}

fn parse_abstract_or_named_param_specs(
    src: &str,
    tokens: &TokTable,
    inner_start: usize,
    inner_end: usize,
    known_type_names: &[String],
) -> Option<(Vec<ParsedTypeSpec>, bool)> {
    if inner_start == inner_end
        || (inner_start + 1 == inner_end && tokens.kinds[inner_start] == TokKind::KwVoid)
    {
        return Some((Vec::new(), false));
    }
    let mut params = Vec::new();
    let mut variadic = false;
    let mut seg_start = inner_start;
    let mut depth = 0i32;
    let mut i = inner_start;
    while i <= inner_end {
        if i < inner_end && depth == 0 && is_tls_specifier(src, tokens, i) {
            return None;
        }
        let is_sep = i == inner_end || (tokens.kinds[i] == TokKind::Comma && depth == 0);
        if is_sep {
            if i <= seg_start {
                return None;
            }
            let mut ps = seg_start;
            if ps < i && tokens.kinds[ps] == TokKind::Ident && tokens.text(src, ps) == "register" {
                ps += 1;
            }
            if ps >= i {
                return None;
            }
            if ps + 1 == i && tokens.kinds[ps] == TokKind::Ellipsis {
                variadic = true;
            } else if i > ps + 2 && tokens.kinds[i - 1] == TokKind::RBracket {
                // Named or unnamed array parameter `char buf[20]`, `const char s[]`,
                // `regmatch_t __pmatch[__restrict]`, `int a[static const 4]`, `int m[][4]`
                // — check BEFORE `try_parse_type_slice` so `[__restrict]` / `[static N]` is not
                // misparsed as an ordinary constant-expression array bound!
                let mut b_end = i;
                let mut inner_dims: Vec<Option<Result<u32, String>>> = Vec::new();
                while b_end > ps && tokens.kinds[b_end - 1] == TokKind::RBracket {
                    let mut bd = 0i32;
                    let mut open_b = None;
                    for k in (ps..b_end).rev() {
                        match tokens.kinds[k] {
                            TokKind::RBracket => bd += 1,
                            TokKind::LBracket => {
                                bd -= 1;
                                if bd == 0 {
                                    open_b = Some(k);
                                    break;
                                }
                            }
                            _ => {}
                        }
                    }
                    let open_b = open_b?;
                    let close_b = b_end - 1;
                    // Strip leading C99 §6.7.5.3p7 array-parameter qualifiers (`restrict`, `const`, `volatile`, `static`).
                    let mut qs = open_b + 1;
                    let mut saw_static = false;
                    while qs < close_b {
                        match tokens.kinds[qs] {
                            TokKind::KwConst => qs += 1,
                            TokKind::KwVolatile
                                if !matches!(
                                    tokens.text(src, qs),
                                    "inline" | "__inline" | "__inline__"
                                ) =>
                            {
                                qs += 1;
                            }
                            TokKind::KwStatic if !saw_static => {
                                saw_static = true;
                                qs += 1;
                            }
                            _ => break,
                        }
                    }
                    if saw_static && qs >= close_b {
                        return None;
                    }
                    if qs == close_b || (qs + 1 == close_b && tokens.kinds[qs] == TokKind::Star) {
                        inner_dims.push(None);
                    } else if qs + 1 == close_b && tokens.kinds[qs] == TokKind::IntLit {
                        let lit = crate::expr_ansv::parse_int_literal(tokens.text(src, qs)).ok()?;
                        if saw_static && lit.bits == 0 {
                            return None;
                        }
                        if lit.bits > i32::MAX as u64 {
                            return None;
                        }
                        inner_dims.push(Some(Ok(lit.bits as u32)));
                    } else {
                        let b0 = tokens.offsets[qs] as usize;
                        let b1 = tokens.offsets[close_b - 1] as usize
                            + tokens.lengths[close_b - 1] as usize;
                        inner_dims.push(Some(Err(src[b0..b1].to_string())));
                    }
                    b_end = open_b;
                }
                let type_end = if b_end > ps + 1
                    && tokens.kinds[b_end - 1] == TokKind::Ident
                    && try_parse_type_slice(src, tokens, ps, b_end, known_type_names).is_none()
                {
                    b_end - 1
                } else {
                    b_end
                };
                let mut spec = try_parse_type_slice(src, tokens, ps, type_end, known_type_names)?;
                for dim_opt in inner_dims {
                    spec = match dim_opt {
                        None => ParsedTypeSpec::Array(Box::new(spec), 1),
                        Some(Ok(n)) => ParsedTypeSpec::Array(Box::new(spec), n),
                        Some(Err(s)) => ParsedTypeSpec::ArrayExpr {
                            elem: Box::new(spec),
                            bound_src: s,
                        },
                    };
                }
                // Decay outermost array dimension to pointer (`C99 §6.7.5.3p7`).
                spec = match spec {
                    ParsedTypeSpec::Array(elem, _) | ParsedTypeSpec::ArrayExpr { elem, .. } => {
                        ParsedTypeSpec::Ptr(elem)
                    }
                    other => other,
                };
                params.push(spec);
            } else if let Some(spec) =
                try_parse_type_slice(src, tokens, ps, i, known_type_names)
            {
                let decayed = match spec {
                    ParsedTypeSpec::Array(elem, _) | ParsedTypeSpec::ArrayExpr { elem, .. } => {
                        ParsedTypeSpec::Ptr(elem)
                    }
                    other => other,
                };
                params.push(decayed);
            } else if i > ps + 1 && tokens.kinds[i - 1] == TokKind::Ident {
                let spec = try_parse_type_slice(src, tokens, ps, i - 1, known_type_names)?;
                params.push(spec);
            } else if i > ps + 5 && tokens.kinds[i - 1] == TokKind::RParen {
                // Named function-pointer parameter `void (*cb)(void *)`
                let spec = try_parse_named_fn_ptr_param_spec(src, tokens, ps, i, known_type_names)?;
                params.push(spec);
            } else {
                return None;
            }
            seg_start = i + 1;
        } else {
            match tokens.kinds[i] {
                TokKind::LParen | TokKind::LBracket => depth += 1,
                TokKind::RParen | TokKind::RBracket => depth -= 1,
                _ => {}
            }
        }
        i += 1;
    }
    Some((params, variadic))
}

fn try_parse_named_fn_ptr_param_spec(
    src: &str,
    tokens: &TokTable,
    start: usize,
    end: usize,
    known_type_names: &[String],
) -> Option<ParsedTypeSpec> {
    if end < start + 6 || tokens.kinds[end - 1] != TokKind::RParen {
        return None;
    }
    let mut depth = 0i32;
    let mut lp1 = None;
    let mut rp1 = None;
    for idx in start..end {
        match tokens.kinds[idx] {
            TokKind::LParen => {
                if depth == 0 && lp1.is_none() {
                    lp1 = Some(idx);
                }
                depth += 1;
            }
            TokKind::RParen => {
                depth -= 1;
                if depth < 0 {
                    return None;
                }
                if depth == 0 && lp1.is_some() && rp1.is_none() {
                    rp1 = Some(idx);
                    break;
                }
            }
            _ => {}
        }
    }
    let (lp1, rp1) = (lp1?, rp1?);
    if lp1 == start || rp1 <= lp1 + 1 || rp1 + 1 >= end {
        return None;
    }
    let mut ptr_depth = 0usize;
    let mut saw_name = false;
    for k in (lp1 + 1)..rp1 {
        match tokens.kinds[k] {
            TokKind::Star if !saw_name => ptr_depth += 1,
            TokKind::KwConst | TokKind::KwVolatile => {}
            TokKind::Ident if ptr_depth > 0 && !saw_name => saw_name = true,
            _ => return None,
        }
    }
    if ptr_depth == 0 || !saw_name {
        return None;
    }
    let lp2 = rp1 + 1;
    if tokens.kinds[lp2] != TokKind::LParen || tokens.kinds[end - 1] != TokKind::RParen {
        return None;
    }
    let mut d2 = 0i32;
    for k in lp2..end {
        match tokens.kinds[k] {
            TokKind::LParen => d2 += 1,
            TokKind::RParen => {
                d2 -= 1;
                if d2 == 0 && k != end - 1 {
                    return None;
                }
            }
            _ => {}
        }
    }
    if d2 != 0 {
        return None;
    }
    let ret_spec = try_parse_type_slice(src, tokens, start, lp1, known_type_names)?;
    let (params, variadic) =
        parse_abstract_or_named_param_specs(src, tokens, lp2 + 1, end - 1, known_type_names)?;
    let mut fn_spec = ParsedTypeSpec::FnPtr {
        ret: Box::new(ret_spec),
        params,
        variadic,
    };
    for _ in 1..ptr_depth {
        fn_spec = ParsedTypeSpec::Ptr(Box::new(fn_spec));
    }
    Some(fn_spec)
}

#[derive(Clone, Debug)]
pub struct ParsedDeclarator {
    pub name: String,
    pub ty: TypeId,
    /// `Some(elem_ty)` when declared as `T name[]` without an explicit bound (for `int a[] = {1,2,3}` or `int f(int a[])`).
    pub unsized_array_elem: Option<TypeId>,
    pub is_const: bool,
}

/// Thread storage is a property of an object declaration, not its type. The
/// C lexer leaves the GNU, C11 and C23 spellings as identifiers.
pub(crate) fn is_tls_specifier(src: &str, tokens: &TokTable, i: usize) -> bool {
    tokens.kinds[i] == TokKind::Ident
        && matches!(tokens.text(src, i), "__thread" | "_Thread_local" | "thread_local")
}

#[derive(Clone, Copy)]
pub struct GlobalStorage {
    pub linkage: SymLinkage,
    pub has_extern: bool,
    pub is_tls: bool,
}

impl GlobalStorage {
    /// Scan the declaration specifiers up to the first declarator. Ignore nested
    /// tokens (e.g. an inline struct body, parameter list or attribute). Storage
    /// classes can occur *after* the type, but not within a declarator.
    pub(crate) fn parse(
        src: &str,
        tokens: &TokTable,
        dyck: &DyckTree,
        start: usize,
        end: usize,
        block: bool,
    ) -> Result<Self, String> {
        let mut is_static = false;
        let mut has_extern = false;
        let mut is_tls = false;
        let mut incompatible = false;
        let mut in_declarator = false;
        let mut i = start;
        while i < end {
            match tokens.kinds[i] {
                TokKind::Semi => break,
                TokKind::Assign | TokKind::Comma | TokKind::Star => in_declarator = true,
                TokKind::LBrace | TokKind::LParen | TokKind::LBracket => {
                    i = dyck.match_idx[i] as usize;
                }
                _ if in_declarator => {
                    if is_tls_specifier(src, tokens, i) {
                        return Err("misplaced thread-local storage specifier".into());
                    }
                }
                TokKind::KwStatic => {
                    incompatible |= is_static;
                    is_static = true;
                }
                TokKind::KwExtern => {
                    incompatible |= has_extern;
                    has_extern = true;
                }
                TokKind::KwShared | TokKind::KwTypedef => incompatible = true,
                TokKind::Ident if is_tls_specifier(src, tokens, i) => {
                    if is_tls {
                        return Err("duplicate thread-local storage specifier".into());
                    }
                    if i + 1 == end || matches!(tokens.kinds[i + 1], TokKind::Comma | TokKind::Assign) {
                        return Err("missing declarator after thread-local storage specifier".into());
                    }
                    is_tls = true;
                }
                TokKind::Ident if matches!(tokens.text(src, i), "auto" | "register") => {
                    incompatible = true;
                }
                _ => {}
            }
            i += 1;
        }
        if is_tls {
            if incompatible || (is_static && has_extern) {
                return Err("conflicting thread-local storage classes".into());
            }
            if block && !is_static && !has_extern {
                return Err("block-scope thread-local variable requires `static` or `extern`".into());
            }
        }
        Ok(Self {
            linkage: if is_static { SymLinkage::Local } else { SymLinkage::Global },
            has_extern,
            is_tls,
        })
    }
}

/// Remove interleaved storage classes before parsing an object declarator or
/// the common base type of a comma-separated list. Never strip storage in a
/// nested type (in particular `static` in an array parameter).
fn without_storage(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    end: usize,
    allow_tls: bool,
) -> Option<TokTable> {
    let storage = |i: usize| {
        dyck.depth[i] == dyck.depth[start]
            && (matches!(tokens.kinds[i], TokKind::KwStatic | TokKind::KwExtern)
                || (tokens.kinds[i] == TokKind::Ident
                    && matches!(tokens.text(src, i), "register" | "auto"))
                || (allow_tls && is_tls_specifier(src, tokens, i)))
    };
    if !(start..end).any(storage) {
        return None;
    }
    let mut filtered = TokTable::default();
    for k in start..end {
        if !storage(k) {
            filtered.push(
                tokens.kinds[k],
                tokens.offsets[k] as usize,
                tokens.lengths[k] as usize,
                tokens.flags[k],
            );
        }
    }
    Some(filtered)
}

pub(crate) fn global_base_spec(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    end: usize,
    known: &[String],
) -> Option<ParsedTypeSpec> {
    if let Some(filtered) = without_storage(src, tokens, dyck, start, end, true) {
        try_parse_type_slice(src, &filtered, 0, filtered.len(), known)
    } else {
        try_parse_type_slice(src, tokens, start, end, known)
    }
}

/// Parse a C99 variable / parameter / field / typedef declarator from `tokens[start..end]`,
/// supporting function pointers `int (*fn)(int, int)`, fixed/unsized arrays `int arr[8]` / `int arr[]`,
/// and standard pointer/scalar/aggregate types.
pub fn parse_c99_declarator(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    end: usize,
    types: &mut HirTypeTable,
    type_subst: &FxHashMap<String, TypeId>,
) -> Result<Option<ParsedDeclarator>, String> {
    parse_object_declarator(src, tokens, dyck, start, end, types, type_subst, false)
}

#[allow(clippy::too_many_arguments)]
fn parse_object_declarator(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    end: usize,
    types: &mut HirTypeTable,
    type_subst: &FxHashMap<String, TypeId>,
    allow_tls: bool,
) -> Result<Option<ParsedDeclarator>, String> {
    if let Some(filtered) = without_storage(src, tokens, dyck, start, end, allow_tls) {
        let f_dyck = crate::dyck::analyze_delimiters(&filtered, &SequentialBackend)
            .map_err(|e| format!("declarator delimiter error: {e:?}"))?;
        return parse_c99_declarator(src, &filtered, &f_dyck, 0, filtered.len(), types, type_subst);
    }
    if let (vec_bytes, Some((stripped_toks, stripped_dyck))) =
        crate::simd::scan_and_strip_gnu_attributes(src, tokens, dyck, start, end, types)?
    {
        let mut parsed = parse_c99_declarator_core(
            src,
            &stripped_toks,
            &stripped_dyck,
            0,
            stripped_toks.len(),
            types,
            type_subst,
        )?;
        if let (Some(decl), Some(vb)) = (&mut parsed, vec_bytes) {
            decl.ty = crate::simd::apply_vector_size_to_type(decl.ty, vb, types)?;
        }
        return Ok(parsed);
    }
    parse_c99_declarator_core(src, tokens, dyck, start, end, types, type_subst)
}

fn parse_c99_declarator_core(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    end: usize,
    types: &mut HirTypeTable,
    type_subst: &FxHashMap<String, TypeId>,
) -> Result<Option<ParsedDeclarator>, String> {
    if end <= start + 1 {
        return Ok(None);
    }
    let base_d = dyck.depth[start];
    // `const` qualifies the declared OBJECT only when it follows the last `*` of the declarator:
    // `const char *p` is a writable pointer to const data, `char *const p` is a const pointer.
    let object_is_const = |from: usize, to: usize| -> bool {
        let last_star = (from..to)
            .rev()
            .find(|&k| tokens.kinds[k] == TokKind::Star && dyck.depth[k] == dyck.depth[from]);
        let scan_from = last_star.map(|k| k + 1).unwrap_or(from);
        (scan_from..to)
            .take_while(|&k| dyck.depth[k] == dyck.depth[from])
            .any(|k| tokens.kinds[k] == TokKind::KwConst)
    };

    let mut known_types = types.known_type_names();
    for k in type_subst.keys() {
        known_types.push(k.clone());
    }

    // 1. Check for function pointer declarator: `RetType (*name)(ParamTypes...)`
    for idx in start..end {
        if dyck.depth[idx] == base_d
            && tokens.kinds[idx] == TokKind::LParen
            && idx > start
            && idx + 2 < end
            && tokens.kinds[idx + 1] == TokKind::Star
        {
            let rp1 = dyck.match_idx[idx] as usize;
            if rp1 + 1 < end && tokens.kinds[rp1 + 1] == TokKind::LParen {
                let lp2 = rp1 + 1;
                let rp2 = dyck.match_idx[lp2] as usize;
                if rp2 == end - 1 {
                    // Inside the parentheses: `* [*...] [const] name [N][M]...`, i.e. a (pointer to)
                    // function pointer `(*fp)`, or an ARRAY of function pointers `(*table[4])` /
                    // `(*table[])` (C99 §6.7.5: `[]` binds tighter than `*`).
                    let mut k = idx + 1;
                    let mut stars = 0usize;
                    let mut const_after_star = false;
                    while k < rp1 {
                        match tokens.kinds[k] {
                            TokKind::Star => {
                                stars += 1;
                                const_after_star = false;
                            }
                            TokKind::KwConst => const_after_star = true,
                            TokKind::KwVolatile => {}
                            _ => break,
                        }
                        k += 1;
                    }
                    if stars == 0 || k >= rp1 || tokens.kinds[k] != TokKind::Ident {
                        return Ok(None);
                    }
                    let name_tok = k;
                    let mut dim_spans: Vec<(usize, usize)> = Vec::new();
                    k += 1;
                    while k < rp1 {
                        if tokens.kinds[k] != TokKind::LBracket {
                            return Ok(None);
                        }
                        let rbr = dyck.match_idx[k] as usize;
                        if rbr >= rp1 {
                            return Ok(None);
                        }
                        dim_spans.push((k, rbr));
                        k = rbr + 1;
                    }
                    let Some(ret_spec) =
                        try_parse_type_slice(src, tokens, start, idx, &known_types)
                    else {
                        return Ok(None);
                    };
                    let Some((param_specs, variadic)) = parse_abstract_or_named_param_specs(
                        src,
                        tokens,
                        lp2 + 1,
                        rp2,
                        &known_types,
                    ) else {
                        return Ok(None);
                    };
                    let fn_spec = ParsedTypeSpec::FnPtr {
                        ret: Box::new(ret_spec),
                        params: param_specs,
                        variadic,
                    };
                    let mut ty = types.resolve_parsed_type(&fn_spec, type_subst)?;
                    for _ in 1..stars {
                        ty = types.intern_ptr(ty);
                    }
                    let var_name = tokens.text(src, name_tok).to_string();
                    // Apply array dimensions innermost (rightmost) first; only the outermost
                    // (leftmost) may be unsized, taking its length from the initializer.
                    let mut unsized_outer = None;
                    for (pos, &(lbr, rbr)) in dim_spans.iter().enumerate().rev() {
                        if lbr + 1 == rbr {
                            if pos != 0 {
                                return Err(format!(
                                    "inner dimension of multidimensional array `{var_name}` must have explicit bound"
                                ));
                            }
                            unsized_outer = Some(ty);
                        } else {
                            let len_val =
                                eval_const_int_tokens(src, tokens, dyck, lbr + 1, rbr, types)?;
                            let len = checked_c_array_bound(ty, len_val, false, types)?;
                            ty = types.intern_array(ty, len);
                        }
                    }
                    return Ok(Some(ParsedDeclarator {
                        name: var_name,
                        ty,
                        unsized_array_elem: unsized_outer,
                        is_const: const_after_star,
                    }));
                }
            } else if rp1 + 1 < end && tokens.kinds[rp1 + 1] == TokKind::LBracket {
                // Pointer-to-array declarator: `ElemType (*name)[N][M]`
                let mut k = idx + 1;
                let mut stars = 0usize;
                let mut const_after_star = false;
                while k < rp1 {
                    match tokens.kinds[k] {
                        TokKind::Star => {
                            stars += 1;
                            const_after_star = false;
                        }
                        TokKind::KwConst => const_after_star = true,
                        TokKind::KwVolatile => {}
                        _ => break,
                    }
                    k += 1;
                }
                if stars > 0 && k + 1 == rp1 && tokens.kinds[k] == TokKind::Ident {
                    let var_name = tokens.text(src, k).to_string();
                    let mut dim_spans = Vec::new();
                    let mut cur = rp1 + 1;
                    let mut ok_dims = true;
                    while cur < end {
                        if tokens.kinds[cur] != TokKind::LBracket {
                            ok_dims = false;
                            break;
                        }
                        let rbr = dyck.match_idx[cur] as usize;
                        if rbr >= end || lbr_is_empty(cur, rbr) {
                            ok_dims = false;
                            break;
                        }
                        dim_spans.push((cur, rbr));
                        cur = rbr + 1;
                    }
                    if ok_dims
                        && !dim_spans.is_empty()
                        && let Some(elem_spec) =
                            try_parse_type_slice(src, tokens, start, idx, &known_types)
                    {
                        let mut ty = types.resolve_parsed_type(&elem_spec, type_subst)?;
                        for &(lbr, rbr) in dim_spans.iter().rev() {
                            let len_val =
                                eval_const_int_tokens(src, tokens, dyck, lbr + 1, rbr, types)?;
                            let len = checked_c_array_bound(ty, len_val, false, types)?;
                            ty = types.intern_array(ty, len);
                        }
                        for _ in 0..stars {
                            ty = types.intern_ptr(ty);
                        }
                        return Ok(Some(ParsedDeclarator {
                            name: var_name,
                            ty,
                            unsized_array_elem: None,
                            is_const: const_after_star,
                        }));
                    }
                }
            }
        }
    }

    // 2. Collect trailing array bracket token ranges `[...]` FIRST, validate the base type
    //    specifier before evaluating `[...]` so expression statements ending in `ptr[i]` (like
    //    `total += ptr[i];`) return `Ok(None)` cleanly without evaluating runtime index `i`!
    let mut decl_end = end;
    let mut bracket_spans: Vec<(usize, usize)> = Vec::new();
    while decl_end > start + 2 && tokens.kinds[decl_end - 1] == TokKind::RBracket {
        let rbr = decl_end - 1;
        let lbr = dyck.match_idx[rbr] as usize;
        if lbr <= start + 1 || dyck.depth[lbr] != base_d {
            return Ok(None);
        }
        bracket_spans.push((lbr, rbr));
        decl_end = lbr;
    }

    // 3. Standard declarator `Type name` (or parenthesized `Type (name)`) in `start..decl_end`.
    if decl_end <= start + 1 {
        return Ok(None);
    }
    let (type_end, name_tok) = if decl_end >= start + 4
        && tokens.kinds[decl_end - 1] == TokKind::RParen
        && dyck.match_idx[decl_end - 1] as usize + 2 == decl_end - 1
        && tokens.kinds[decl_end - 2] == TokKind::Ident
    {
        (decl_end - 3, decl_end - 2)
    } else {
        (decl_end - 1, decl_end - 1)
    };
    if tokens.kinds[name_tok] != TokKind::Ident {
        return Ok(None);
    }
    let Some(base_spec) = try_parse_type_slice(src, tokens, start, type_end, &known_types) else {
        return Ok(None);
    };
    let mut ty = types.resolve_parsed_type(&base_spec, type_subst)?;
    let var_name = tokens.text(src, name_tok).to_string();
    let is_const = object_is_const(start, type_end);
    let base_td_align = match &base_spec {
        ParsedTypeSpec::Named(nm) => types.typedef_alignments.get(nm).copied(),
        _ => None,
    };

    if bracket_spans.is_empty() {
        return Ok(Some(ParsedDeclarator {
            name: var_name,
            ty,
            unsized_array_elem: None,
            is_const,
        }));
    }

    if let Some(td_al) = base_td_align
        && td_al > types.size_of(ty).max(1)
    {
        return Err(format!(
            "alignment of array elements ({td_al}) is greater than element size ({})",
            types.size_of(ty)
        ));
    }

    let mut array_dims: Vec<Option<i64>> = Vec::with_capacity(bracket_spans.len());
    for &(lbr, rbr) in &bracket_spans {
        if lbr + 1 == rbr {
            array_dims.push(None);
        } else {
            let len_val = eval_const_int_tokens(src, tokens, dyck, lbr + 1, rbr, types)?;
            // `T x[0]` is the GNU zero-length array (the pre-C99 flexible array member idiom,
            // e.g. glibc's `struct file_handle::f_handle[0]`): a zero-sized array.
            if len_val < 0 {
                return Err(format!("array dimension must not be negative, got {len_val}"));
            }
            array_dims.push(Some(len_val));
        }
    }

    // Apply dimensions from innermost (first pushed = rightmost `[C]`) to outermost (last pushed = leftmost `[R]`).
    let mut unsized_outer = None;
    for (pos, dim_opt) in array_dims.iter().enumerate() {
        let is_outermost = pos + 1 == array_dims.len();
        match dim_opt {
            Some(len_val) => {
                let len = checked_c_array_bound(ty, *len_val, true, types)?;
                ty = types.intern_array(ty, len);
            }
            None if is_outermost => {
                unsized_outer = Some(ty);
            }
            None => {
                return Err(format!(
                    "inner dimension of multidimensional array `{var_name}` must have explicit bound"
                ));
            }
        }
    }

    Ok(Some(ParsedDeclarator {
        name: var_name,
        ty,
        unsized_array_elem: unsized_outer,
        is_const,
    }))
}

#[inline]
fn lbr_is_empty(lbr: usize, rbr: usize) -> bool {
    lbr + 1 == rbr
}

fn checked_c_array_bound(
    elem_ty: TypeId,
    len_val: i64,
    allow_zero: bool,
    types: &HirTypeTable,
) -> Result<u32, String> {
    if len_val < 0 {
        return Err(format!("array dimension must not be negative, got {len_val}"));
    }
    if !allow_zero && len_val == 0 {
        return Err("array dimension must be positive, got 0".to_string());
    }
    if len_val > i64::from(i32::MAX) {
        return Err(format!("size of array is too large ({len_val})"));
    }
    let elem_sz = u64::from(types.size_of(elem_ty).max(1));
    if elem_sz.saturating_mul(len_val as u64) > u64::from(i32::MAX as u32) {
        return Err(format!("size of array is too large ({len_val})"));
    }
    let elem_al = types.align_of(elem_ty).max(1);
    if len_val > 0 && elem_sz > 0 && elem_al as u64 > elem_sz && (elem_sz % (elem_al as u64)) != 0 {
        return Err(format!(
            "alignment of array elements ({elem_al}) is greater than element size ({elem_sz})"
        ));
    }
    Ok(len_val as u32)
}

/// Extract any over-aligned scalar/typedef alignment declared via `typedef T Alias __attribute__((aligned(N)))`
/// from the leading base type specifier of `tokens[start..end]`.
pub fn lookup_leading_typedef_alignment(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    end: usize,
    types: &HirTypeTable,
) -> Option<u32> {
    if types.typedef_alignments.is_empty() {
        return None;
    }
    let mut i = start;
    while i < end {
        if let Some(after) = crate::simd::is_gnu_attribute_at(src, tokens, dyck, i)
            .or_else(|| crate::simd::is_bracket_attribute_at(tokens, dyck, i))
            .or_else(|| crate::simd::is_c11_alignas_at(src, tokens, dyck, i))
        {
            i = after;
            continue;
        }
        if matches!(
            tokens.kinds[i],
            TokKind::KwConst | TokKind::KwVolatile | TokKind::KwStatic | TokKind::KwExtern
        ) || is_tls_specifier(src, tokens, i)
            || (tokens.kinds[i] == TokKind::Ident
                && matches!(tokens.text(src, i), "__extension__" | "register" | "auto"))
        {
            i += 1;
            continue;
        }
        break;
    }
    if i < end && tokens.kinds[i] == TokKind::Ident {
        let nm = tokens.text(src, i);
        if let Some(&al) = types.typedef_alignments.get(nm) {
            // Only applies when the declarator isn't a pointer `Alias *p`!
            let base_d = dyck.depth[i];
            let has_ptr = ((i + 1)..end)
                .any(|k| dyck.depth[k] == base_d && tokens.kinds[k] == TokKind::Star);
            if !has_ptr {
                return Some(al);
            }
        }
    }
    None
}

/// Record the GNU parameter ABI on the underlying union, not the pointer
/// types of its members. Only inspect attributes at the declaration's depth.
pub(crate) fn apply_transparent_union(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    end: usize,
    ty: TypeId,
    alias: bool,
    types: &mut HirTypeTable,
) -> Result<TypeId, String> {
    let mut i = start;
    while i < end {
        if let Some(after) = crate::simd::is_gnu_attribute_at(src, tokens, dyck, i) {
            if (i + 2..after).any(|j| {
                dyck.depth[j] == dyck.depth[i] + 2
                    && tokens.kinds[j] == TokKind::Ident
                    && matches!(
                        tokens.text(src, j),
                        "transparent_union" | "__transparent_union__"
                    )
            }) {
                let HirType::Struct(sid) = *types.get(ty) else {
                    return Err("transparent_union requires a union type".into());
                };
                let def = &types.structs[sid.0 as usize];
                if !def.is_union {
                    return Err("transparent_union requires a union type".into());
                }
                if def.fields.is_empty()
                    || !def.bitfields.is_empty()
                    || def
                        .fields
                        .iter()
                        .any(|&(_, t)| types.size_of(t) != def.layout.total_size)
                {
                    return Err(
                        "transparent_union requires members of the same machine size".into(),
                    );
                }
                return Ok(types.transparent_union(ty, alias));
            }
            i = after;
        } else if matches!(
            tokens.kinds[i],
            TokKind::LBrace | TokKind::LParen | TokKind::LBracket
        ) {
            i = dyck.match_idx[i] as usize + 1;
        } else {
            i += 1;
        }
    }
    Ok(ty)
}

/// If `tokens[agg_tok]` (`KwStruct` or `KwUnion`) introduces an inline `{ ... }` aggregate definition
/// (with optional `__attribute__((...))` / `[[...]]` / `_Alignas(...)` before/after the optional tag
/// and immediately after `}`), return `Some((opt_tag, open_brace, attrs, after_tail_attrs))`.
/// Rejects `struct __attribute__((packed)) ForwardOnly;` forward declarations with layout attributes.
pub fn try_match_agg_inline_def(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    agg_tok: usize,
    limit: usize,
    types: Option<&HirTypeTable>,
) -> Result<Option<(Option<String>, usize, crate::simd::ParsedGnuDeclAttrs, usize)>, String> {
    if agg_tok >= limit || !matches!(tokens.kinds[agg_tok], TokKind::KwStruct | TokKind::KwUnion) {
        return Ok(None);
    }
    let mut cur = agg_tok + 1;
    let mut attrs = crate::simd::ParsedGnuDeclAttrs::default();
    while cur < limit {
        if crate::simd::is_gnu_attribute_at(src, tokens, dyck, cur).is_some() {
            cur = crate::simd::parse_gnu_decl_attr_at_with_types(
                src, tokens, dyck, cur, types, &mut attrs,
            )?;
        } else if crate::simd::is_bracket_attribute_at(tokens, dyck, cur).is_some() {
            cur = crate::simd::parse_bracket_decl_attr_at_with_types(
                src, tokens, dyck, cur, types, &mut attrs,
            )?;
        } else if crate::simd::is_c11_alignas_at(src, tokens, dyck, cur).is_some() {
            cur = crate::simd::parse_c11_alignas_at(src, tokens, dyck, cur, types, &mut attrs)?;
        } else {
            break;
        }
    }
    let mut tag_opt = None;
    if cur < limit && tokens.kinds[cur] == TokKind::Ident {
        tag_opt = Some(tokens.text(src, cur).to_string());
        cur += 1;
        while cur < limit {
            if crate::simd::is_gnu_attribute_at(src, tokens, dyck, cur).is_some() {
                cur = crate::simd::parse_gnu_decl_attr_at_with_types(
                    src, tokens, dyck, cur, types, &mut attrs,
                )?;
            } else if crate::simd::is_bracket_attribute_at(tokens, dyck, cur).is_some() {
                cur = crate::simd::parse_bracket_decl_attr_at_with_types(
                    src, tokens, dyck, cur, types, &mut attrs,
                )?;
            } else if crate::simd::is_c11_alignas_at(src, tokens, dyck, cur).is_some() {
                cur =
                    crate::simd::parse_c11_alignas_at(src, tokens, dyck, cur, types, &mut attrs)?;
            } else {
                break;
            }
        }
    }
    if cur < limit && tokens.kinds[cur] == TokKind::Semi && (attrs.is_packed || attrs.aligned.is_some())
    {
        return Err(
            "layout-altering attribute `packed` / `aligned` on forward declaration is not supported"
                .to_string(),
        );
    }
    if cur >= limit || tokens.kinds[cur] != TokKind::LBrace {
        return Ok(None);
    }
    let open_brace = cur;
    let close_brace = dyck.match_idx[open_brace] as usize;
    let mut after = close_brace + 1;
    while after < limit {
        if crate::simd::is_gnu_attribute_at(src, tokens, dyck, after).is_some() {
            after = crate::simd::parse_gnu_decl_attr_at_with_types(
                src, tokens, dyck, after, types, &mut attrs,
            )?;
        } else if crate::simd::is_bracket_attribute_at(tokens, dyck, after).is_some() {
            after = crate::simd::parse_bracket_decl_attr_at_with_types(
                src, tokens, dyck, after, types, &mut attrs,
            )?;
        } else {
            break;
        }
    }
    Ok(Some((tag_opt, open_brace, attrs, after)))
}

/// Prepend aggregate-level `StructPacked` / `StructAlign(N)` layout markers to `members`.
pub fn prepend_agg_layout_attrs(
    attrs: &crate::simd::ParsedGnuDeclAttrs,
    members: &mut Vec<HirAggMemberSpec>,
) {
    let mut prefix = Vec::new();
    if attrs.is_packed {
        prefix.push(HirAggMemberSpec::LayoutAttr(HirAggLayoutAttr::StructPacked));
    }
    if let Some(al) = attrs.aligned {
        prefix.push(HirAggMemberSpec::LayoutAttr(HirAggLayoutAttr::StructAlign(
            al,
        )));
    }
    if !prefix.is_empty() {
        prefix.append(members);
        *members = prefix;
    }
}

/// Parse a C99 §6.7.5.3p7 function parameter declarator (named OR unnamed, supporting outermost
/// `[restrict]` / `[__restrict]` / `[const]` / `[volatile]` / `[static N]` / `[*]` array-parameter
/// syntax and decaying outermost `T[...]` to `T*`).
pub fn parse_c99_param_declarator(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    mut start: usize,
    end: usize,
    param_ordinal: usize,
    types: &mut HirTypeTable,
    type_subst: &FxHashMap<String, TypeId>,
) -> Result<Option<(String, TypeId)>, String> {
    if start < end && tokens.kinds[start] == TokKind::Ident && tokens.text(src, start) == "register"
    {
        start += 1;
    }
    if start >= end {
        return Ok(None);
    }

    // The lexer represents TLS keywords as identifiers. Don't interpret
    // `int _Thread_local` as a parameter named `_Thread_local`.
    if (start..end).any(|i| dyck.depth[i] == dyck.depth[start] && is_tls_specifier(src, tokens, i)) {
        return Err("thread-local storage is not allowed on a parameter".into());
    }

    // Check trailing `[...]` dimensions first so C99 §6.7.5.3p7 `[__restrict]` / `[static N]` is
    // handled before generic `parse_c99_declarator` or `try_parse_type_slice` tries to evaluate
    // `__restrict` as an integer constant expression!
    let base_d = dyck.depth[start];
    let mut decl_end = end;
    while decl_end > start {
        // Strip any trailing `__attribute__((...))` after parameter declarator.
        let mut found_trailing_attr = None;
        for k in start..decl_end {
            if dyck.depth[k] == base_d
                && crate::simd::is_gnu_attribute_at(src, tokens, dyck, k) == Some(decl_end)
            {
                found_trailing_attr = Some(k);
                break;
            }
        }
        if let Some(attr_s) = found_trailing_attr {
            decl_end = attr_s;
        } else {
            break;
        }
    }

    let mut bracket_spans: Vec<(usize, usize)> = Vec::new();
    let mut scan_end = decl_end;
    while scan_end > start + 1 && tokens.kinds[scan_end - 1] == TokKind::RBracket {
        let rbr = scan_end - 1;
        let lbr = dyck.match_idx[rbr] as usize;
        if lbr < start + 1 || dyck.depth[lbr] != base_d {
            break;
        }
        bracket_spans.push((lbr, rbr));
        scan_end = lbr;
    }

    if !bracket_spans.is_empty() {
        let mut known_types = types.known_type_names();
        for k in type_subst.keys() {
            known_types.push(k.clone());
        }
        // Check if `scan_end` ends with a parameter identifier vs an unnamed parameter `T [__restrict]`.
        let (type_end, param_name) = if try_parse_type_slice(
            src,
            tokens,
            start,
            scan_end,
            &known_types,
        )
        .is_some()
        {
            (scan_end, format!("__param_{param_ordinal}"))
        } else if scan_end > start + 1 && tokens.kinds[scan_end - 1] == TokKind::Ident {
            (scan_end - 1, tokens.text(src, scan_end - 1).to_string())
        } else {
            (0, String::new())
        };

        if type_end > start
            && let Some(base_spec) =
                try_parse_type_slice(src, tokens, start, type_end, &known_types)
        {
            let mut ty = types.resolve_parsed_type(&base_spec, type_subst)?;
            // `bracket_spans` is ordered innermost (`[C]`, index 0) to outermost (`[R]`, last).
            for (pos, &(lbr, rbr)) in bracket_spans.iter().enumerate() {
                let is_outermost = pos + 1 == bracket_spans.len();
                let mut qs = lbr + 1;
                if is_outermost {
                    let mut saw_static = false;
                    while qs < rbr {
                        match tokens.kinds[qs] {
                            TokKind::KwConst => qs += 1,
                            TokKind::KwVolatile
                                if !matches!(
                                    tokens.text(src, qs),
                                    "inline" | "__inline" | "__inline__"
                                ) =>
                            {
                                qs += 1;
                            }
                            TokKind::KwStatic if !saw_static => {
                                saw_static = true;
                                qs += 1;
                            }
                            _ => break,
                        }
                    }
                    if saw_static && (qs >= rbr || (qs + 1 == rbr && tokens.kinds[qs] == TokKind::Star))
                    {
                        return Err(format!(
                            "C99 `static` array parameter `{param_name}` requires a size expression"
                        ));
                    }
                    if qs < rbr && !(qs + 1 == rbr && tokens.kinds[qs] == TokKind::Star) {
                        // C99 §6.7.5.3p7: outermost `[qualifiers_opt assignment_expr_opt]` may be
                        // a runtime VLA size expression (e.g. `regmatch_t __pmatch[__restrict __nmatch]`)
                        // and still decays to `T *`. Reject only if it folds to a negative constant.
                        if let Ok(len_val) = eval_const_int_tokens(src, tokens, dyck, qs, rbr, types)
                        {
                            if len_val <= 0 && saw_static {
                                return Err(format!(
                                    "`static` array parameter `{param_name}` size must be positive, got {len_val}"
                                ));
                            }
                            if len_val < 0 {
                                return Err(format!(
                                    "array parameter `{param_name}` dimension must not be negative, got {len_val}"
                                ));
                            }
                        }
                    }
                    ty = types.intern_ptr(ty);
                } else {
                    if qs >= rbr {
                        return Err(format!(
                            "inner dimension of multidimensional array parameter `{param_name}` must have explicit bound"
                        ));
                    }
                    let len_val = eval_const_int_tokens(src, tokens, dyck, qs, rbr, types)?;
                    let len = checked_c_array_bound(ty, len_val, true, types)?;
                    ty = types.intern_array(ty, len);
                }
            }
            return Ok(Some((param_name, ty)));
        }
    }

    if let Some(decl) = parse_c99_declarator(src, tokens, dyck, start, decl_end, types, type_subst)?
    {
        let final_ty = if let Some(elem) = decl.unsized_array_elem {
            types.intern_ptr(elem)
        } else if let HirType::Array { elem, .. } = *types.get(decl.ty) {
            types.intern_ptr(elem)
        } else {
            decl.ty
        };
        return Ok(Some((decl.name, final_ty)));
    }

    let mut known_types = types.known_type_names();
    for k in type_subst.keys() {
        known_types.push(k.clone());
    }
    if let Some(pspec) = try_parse_type_slice(src, tokens, start, decl_end, &known_types) {
        let pty = types.resolve_parsed_type(&pspec, type_subst)?;
        let final_ty = if let HirType::Array { elem, .. } = *types.get(pty) {
            types.intern_ptr(elem)
        } else {
            pty
        };
        return Ok(Some((format!("__param_{param_ordinal}"), final_ty)));
    }

    Ok(None)
}

/// Legacy wrapper returning only regular `(name, ty)` fields (rejecting bitfields if called directly).
pub fn parse_aggregate_fields(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    open_brace: usize,
    types: &mut HirTypeTable,
    type_subst: &FxHashMap<String, TypeId>,
) -> Result<Vec<(String, TypeId)>, String> {
    let mut anon_counter = 0u32;
    let members = parse_aggregate_members(
        src,
        tokens,
        dyck,
        open_brace,
        types,
        type_subst,
        &mut anon_counter,
        &SequentialBackend,
    )?;
    let mut out = Vec::with_capacity(members.len());
    for m in members {
        match m {
            HirAggMemberSpec::Regular(n, t) => out.push((n, t)),
            HirAggMemberSpec::Bitfield { .. } => {
                return Err("unexpected bitfield in `parse_aggregate_fields`".to_string());
            }
            HirAggMemberSpec::LayoutAttr(_) => {
                return Err(
                    "unexpected `packed` / `aligned` attribute in `parse_aggregate_fields`"
                        .to_string(),
                );
            }
        }
    }
    Ok(out)
}

/// Parse `{ member1; member2; ... }` of a C `struct` or `union`, supporting:
/// - Regular fields (single, comma-separated, arrays, function pointers),
/// - C99/C11 bitfields (`unsigned a : 3, b : 5;`, `int flags : 24;`, `_Bool f : 1;`, `int : 0;`),
/// - Inline nested `struct`/`union` definitions (both named `union { ... } fc;` and C11 anonymous `union { ... };`).
#[allow(clippy::too_many_arguments)]
pub fn parse_aggregate_members<B: ComputeBackend>(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    open_brace: usize,
    types: &mut HirTypeTable,
    type_subst: &FxHashMap<String, TypeId>,
    anon_counter: &mut u32,
    backend: &B,
) -> Result<Vec<HirAggMemberSpec>, String> {
    let close_brace = dyck.match_idx[open_brace] as usize;
    let inner_d = dyck.depth[open_brace] + 1;
    let mut f_idx = open_brace + 1;
    if (f_idx..close_brace).any(|i| dyck.depth[i] == inner_d && is_tls_specifier(src, tokens, i)) {
        return Err("thread-local storage is not allowed on a struct or union member".into());
    }
    let mut members = Vec::new();

    while f_idx < close_brace {
        if tokens.kinds[f_idx] == TokKind::Semi {
            f_idx += 1;
            continue;
        }
        //Layout attribute pseudo-members emitted by `gpucc-ng`'s GNU normalizer, plus C11/C23 `_Static_assert`.
        if tokens.kinds[f_idx] == TokKind::Ident {
            let marker = tokens.text(src, f_idx);
            if matches!(marker, "_Static_assert" | "static_assert") {
                f_idx = eval_c_static_assert_at(src, tokens, dyck, f_idx, close_brace, types)?;
                continue;
            }
            let simple = match marker {
                "__gpucc_struct_packed__" => Some(HirAggLayoutAttr::StructPacked),
                "__gpucc_field_packed__" => Some(HirAggLayoutAttr::FieldPacked),
                _ => None,
            };
            if let Some(attr) = simple {
                if f_idx + 1 >= close_brace || tokens.kinds[f_idx + 1] != TokKind::Semi {
                    return Err(format!("malformed `{marker}` layout marker"));
                }
                members.push(HirAggMemberSpec::LayoutAttr(attr));
                f_idx += 2;
                continue;
            }
            if matches!(marker, "__gpucc_struct_aligned__" | "__gpucc_field_aligned__") {
                if f_idx + 1 >= close_brace || tokens.kinds[f_idx + 1] != TokKind::LParen {
                    return Err(format!("malformed `{marker}(N)` layout marker"));
                }
                let rp = dyck.match_idx[f_idx + 1] as usize;
                if rp + 1 >= close_brace || tokens.kinds[rp + 1] != TokKind::Semi || f_idx + 2 >= rp
                {
                    return Err(format!("malformed `{marker}(N)` layout marker"));
                }
                let raw_n = eval_const_int_tokens(src, tokens, dyck, f_idx + 2, rp, types)?;
                if let Some(al) = crate::simd::validate_alignment_value(i128::from(raw_n))? {
                    members.push(HirAggMemberSpec::LayoutAttr(
                        if marker == "__gpucc_struct_aligned__" {
                            HirAggLayoutAttr::StructAlign(al)
                        } else {
                            HirAggLayoutAttr::FieldAlign(al)
                        },
                    ));
                }
                f_idx = rp + 2;
                continue;
            }
        }

        let mut cur_s = f_idx;
        while cur_s < close_brace
            && ((tokens.kinds[cur_s] == TokKind::Ident
                && tokens.text(src, cur_s) == "__extension__")
                || matches!(tokens.kinds[cur_s], TokKind::KwConst | TokKind::KwVolatile))
        {
            if matches!(tokens.kinds[cur_s], TokKind::KwConst | TokKind::KwVolatile) {
                break;
            }
            cur_s += 1;
        }
        f_idx = cur_s;
        if f_idx >= close_brace {
            break;
        }

        // Check for inline nested `struct [Tag] { ... } [decl...];` or `union [Tag] { ... } [decl...];`
        let mut agg_kw_i = f_idx;
        while agg_kw_i < close_brace
            && matches!(tokens.kinds[agg_kw_i], TokKind::KwConst | TokKind::KwVolatile)
        {
            agg_kw_i += 1;
        }
        if agg_kw_i < close_brace
            && matches!(tokens.kinds[agg_kw_i], TokKind::KwStruct | TokKind::KwUnion)
            && let Some((sub_tag_opt, sub_ob, sub_attrs, after_sub)) =
                try_match_agg_inline_def(src, tokens, dyck, agg_kw_i, close_brace, Some(types))?
        {
            let sub_is_union = tokens.kinds[agg_kw_i] == TokKind::KwUnion;
            let sub_tag = sub_tag_opt.unwrap_or_else(|| {
                let id = *anon_counter;
                *anon_counter += 1;
                format!("__anon_nested_{id}")
            });
            {
                if sub_is_union {
                    types.ensure_incomplete_union(sub_tag.clone());
                } else {
                    types.ensure_incomplete_struct(sub_tag.clone());
                }
                let mut sub_members = parse_aggregate_members(
                    src,
                    tokens,
                    dyck,
                    sub_ob,
                    types,
                    type_subst,
                    anon_counter,
                    backend,
                )?;
                prepend_agg_layout_attrs(&sub_attrs, &mut sub_members);
                let sub_tid = if sub_is_union {
                    types.register_union_with_members(sub_tag, sub_members)
                } else {
                    types.register_struct_with_members(sub_tag, sub_members, backend)
                };
                apply_transparent_union(
                    src, tokens, dyck, agg_kw_i, after_sub, sub_tid, false, types,
                )?;
                let mut semi = after_sub;
                while semi < close_brace
                    && !(tokens.kinds[semi] == TokKind::Semi && dyck.depth[semi] == inner_d)
                {
                    semi += 1;
                }
                let field_decl_attrs = crate::simd::scan_gnu_decl_attrs_in_range_with_types(
                    src,
                    tokens,
                    dyck,
                    after_sub,
                    semi,
                    inner_d,
                    Some(types),
                )?;
                if after_sub == semi {
                    // C11 anonymous nested struct/union `union { int a; float b; };`!
                    let anon_id = *anon_counter;
                    *anon_counter += 1;
                    members.push(HirAggMemberSpec::Regular(
                        format!("__gpucc_anon_f_{anon_id}"),
                        sub_tid,
                    ));
                } else {
                    let mut commas = Vec::new();
                    for k in after_sub..semi {
                        if tokens.kinds[k] == TokKind::Comma && dyck.depth[k] == inner_d {
                            commas.push(k);
                        }
                    }
                    let mut seg_s = after_sub;
                    for ci in 0..=commas.len() {
                        let seg_e = commas.get(ci).copied().unwrap_or(semi);
                        if field_decl_attrs.is_packed {
                            members.push(HirAggMemberSpec::LayoutAttr(
                                HirAggLayoutAttr::FieldPacked,
                            ));
                        }
                        if let Some(al) = field_decl_attrs.aligned {
                            members.push(HirAggMemberSpec::LayoutAttr(
                                HirAggLayoutAttr::FieldAlign(al),
                            ));
                        }
                        let (sub_name, sub_ty) = parse_sub_declarator_with_base(
                            src, tokens, dyck, seg_s, seg_e, sub_tid, types,
                        )?;
                        members.push(HirAggMemberSpec::Regular(sub_name, sub_ty));
                        seg_s = seg_e + 1;
                    }
                }
                f_idx = semi + 1;
                continue;
            }
        }

        // Also support inline `enum [attrs] [Tag] [attrs] { ... } [attrs] [field];` inside struct/union!
        if agg_kw_i < close_brace
            && tokens.kinds[agg_kw_i] == TokKind::KwEnum
            && enum_head_has_inline_body(src, tokens, dyck, agg_kw_i, close_brace)
        {
            let (ety, after_eb) = parse_enum_def(src, tokens, dyck, agg_kw_i, types)?;
            let mut semi = after_eb;
            while semi < close_brace
                && !(tokens.kinds[semi] == TokKind::Semi && dyck.depth[semi] == inner_d)
            {
                semi += 1;
            }
            if after_eb < semi {
                let mut commas = Vec::new();
                for k in after_eb..semi {
                    if tokens.kinds[k] == TokKind::Comma && dyck.depth[k] == inner_d {
                        commas.push(k);
                    }
                }
                let mut seg_s = after_eb;
                for ci in 0..=commas.len() {
                    let seg_e = commas.get(ci).copied().unwrap_or(semi);
                    let (sub_name, sub_ty) = parse_sub_declarator_with_base(
                        src, tokens, dyck, seg_s, seg_e, ety, types,
                    )?;
                    members.push(HirAggMemberSpec::Regular(sub_name, sub_ty));
                    seg_s = seg_e + 1;
                }
            }
            f_idx = semi + 1;
            continue;
        }

        let mut semi = f_idx;
        while semi < close_brace
            && !(tokens.kinds[semi] == TokKind::Semi && dyck.depth[semi] == inner_d)
        {
            semi += 1;
        }
        if semi > f_idx {
            let field_stmt_attrs = crate::simd::scan_gnu_decl_attrs_in_range_with_types(
                src,
                tokens,
                dyck,
                f_idx,
                semi,
                inner_d,
                Some(types),
            )?;
            let td_align = lookup_leading_typedef_alignment(src, tokens, dyck, f_idx, semi, types);
            let eff_field_align = match (field_stmt_attrs.aligned, td_align) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            let mut commas = Vec::new();
            let mut has_top_colon = false;
            for k in f_idx..semi {
                if dyck.depth[k] == inner_d {
                    if tokens.kinds[k] == TokKind::Comma {
                        commas.push(k);
                    } else if tokens.kinds[k] == TokKind::Colon {
                        has_top_colon = true;
                    }
                }
            }

            if has_top_colon {
                if field_stmt_attrs.aligned.is_some() {
                    return Err(
                        "unsupported `aligned` attribute on a bit-field member".to_string()
                    );
                }
                let mut f_clean_toks = TokTable::default();
                let mut k = f_idx;
                let mut stripped_any = false;
                while k < semi {
                    if dyck.depth[k] == inner_d
                        && let Some(after) = crate::simd::is_gnu_attribute_at(src, tokens, dyck, k)
                            .or_else(|| crate::simd::is_bracket_attribute_at(tokens, dyck, k))
                    {
                        stripped_any = true;
                        k = after;
                        continue;
                    }
                    f_clean_toks.push(
                        tokens.kinds[k],
                        tokens.offsets[k] as usize,
                        tokens.lengths[k] as usize,
                        tokens.flags[k],
                    );
                    k += 1;
                }
                let bfs = if stripped_any {
                    let seq = SequentialBackend;
                    let c_dyck = crate::dyck::analyze_delimiters(&f_clean_toks, &seq)
                        .map_err(|e| format!("bitfield delimiter error: {e:?}"))?;
                    let c_commas: Vec<usize> = (0..f_clean_toks.len())
                        .filter(|&i| {
                            c_dyck.depth[i] == 0 && f_clean_toks.kinds[i] == TokKind::Comma
                        })
                        .collect();
                    parse_bitfield_member_stmt(
                        src,
                        &f_clean_toks,
                        &c_dyck,
                        0,
                        f_clean_toks.len(),
                        0,
                        &c_commas,
                        types,
                        type_subst,
                    )?
                } else {
                    parse_bitfield_member_stmt(
                        src,
                        tokens,
                        dyck,
                        f_idx,
                        semi,
                        inner_d,
                        &commas,
                        types,
                        type_subst,
                    )?
                };
                for bf in bfs {
                    if field_stmt_attrs.is_packed {
                        members.push(HirAggMemberSpec::LayoutAttr(HirAggLayoutAttr::FieldPacked));
                    }
                    members.push(bf);
                }
            } else if commas.is_empty() {
                let decl = parse_c99_declarator(src, tokens, dyck, f_idx, semi, types, type_subst)?
                    .ok_or_else(|| {
                        format!(
                            "invalid field declaration `{}`",
                            slice_tokens_text(src, tokens, f_idx, semi)
                        )
                    })?;
                // C99 §6.7.2.1p16 flexible array member `T tail[];`: an array of unknown length
                // that contributes its alignment but no storage (NOT a member of type `T`).
                let member_ty = match decl.unsized_array_elem {
                    Some(elem) => types.intern_array(elem, 0),
                    None => decl.ty,
                };
                let nat_al = types.align_of(member_ty).max(1);
                let is_underaligned_td = !field_stmt_attrs.is_packed
                    && field_stmt_attrs.aligned.is_none()
                    && eff_field_align.is_some_and(|al| al < nat_al);
                if field_stmt_attrs.is_packed || is_underaligned_td {
                    members.push(HirAggMemberSpec::LayoutAttr(HirAggLayoutAttr::FieldPacked));
                }
                if let Some(al) = eff_field_align {
                    members.push(HirAggMemberSpec::LayoutAttr(
                        HirAggLayoutAttr::FieldAlign(al),
                    ));
                }
                members.push(HirAggMemberSpec::Regular(decl.name, member_ty));
            } else {
                // Multi-field declaration `BaseType a, *b, arr[4];`: extract base type before first field name!
                let first_end = commas[0];
                let first_decl =
                    parse_c99_declarator(src, tokens, dyck, f_idx, first_end, types, type_subst)?
                        .ok_or_else(|| "invalid multi-field declaration".to_string())?;
                let mut base_end = first_end;
                while base_end > f_idx && tokens.kinds[base_end - 1] == TokKind::RBracket {
                    base_end = dyck.match_idx[base_end - 1] as usize;
                }
                if base_end > f_idx && tokens.kinds[base_end - 1] == TokKind::Ident {
                    base_end -= 1;
                }
                while base_end > f_idx
                    && matches!(
                        tokens.kinds[base_end - 1],
                        TokKind::Star | TokKind::KwConst | TokKind::KwVolatile
                    )
                {
                    base_end -= 1;
                }
                while base_end < first_end
                    && matches!(tokens.kinds[base_end], TokKind::KwConst | TokKind::KwVolatile)
                {
                    base_end += 1;
                }
                let mut known = types.known_type_names();
                for k in type_subst.keys() {
                    known.push(k.clone());
                }
                let base_spec = try_parse_type_slice(src, tokens, f_idx, base_end, &known)
                    .ok_or_else(|| "invalid base type in multi-field struct decl".to_string())?;
                let base_ty = types.resolve_parsed_type(&base_spec, type_subst)?;

                let first_ty = match first_decl.unsized_array_elem {
                    Some(elem) => types.intern_array(elem, 0),
                    None => first_decl.ty,
                };
                let first_underaligned_td = !field_stmt_attrs.is_packed
                    && field_stmt_attrs.aligned.is_none()
                    && eff_field_align.is_some_and(|al| al < types.align_of(first_ty).max(1));
                if field_stmt_attrs.is_packed || first_underaligned_td {
                    members.push(HirAggMemberSpec::LayoutAttr(HirAggLayoutAttr::FieldPacked));
                }
                if let Some(al) = eff_field_align {
                    members.push(HirAggMemberSpec::LayoutAttr(
                        HirAggLayoutAttr::FieldAlign(al),
                    ));
                }
                members.push(HirAggMemberSpec::Regular(first_decl.name, first_ty));
                for (ci, &cpos) in commas.iter().enumerate() {
                    let seg_s = cpos + 1;
                    let seg_e = commas.get(ci + 1).copied().unwrap_or(semi);
                    let sub_underaligned_td = !field_stmt_attrs.is_packed
                        && field_stmt_attrs.aligned.is_none()
                        && eff_field_align.is_some_and(|al| al < types.align_of(base_ty).max(1));
                    if field_stmt_attrs.is_packed || sub_underaligned_td {
                        members.push(HirAggMemberSpec::LayoutAttr(HirAggLayoutAttr::FieldPacked));
                    }
                    if let Some(al) = eff_field_align {
                        members.push(HirAggMemberSpec::LayoutAttr(
                            HirAggLayoutAttr::FieldAlign(al),
                        ));
                    }
                    let (sub_name, sub_ty) =
                        parse_sub_declarator_with_base(src, tokens, dyck, seg_s, seg_e, base_ty, types)?;
                    members.push(HirAggMemberSpec::Regular(sub_name, sub_ty));
                }
            }
        }
        f_idx = semi + 1;
    }

    // Check member-level `packed` / `aligned(N)` attributes: `packed` applies to both regular
    // fields and bit-fields, while `aligned(N)` on a bit-field or dangling at `}` is rejected.
    let mut pend_field_packed = false;
    let mut pend_field_align = false;
    for m in &members {
        match m {
            HirAggMemberSpec::LayoutAttr(HirAggLayoutAttr::FieldPacked) => {
                pend_field_packed = true;
            }
            HirAggMemberSpec::LayoutAttr(HirAggLayoutAttr::FieldAlign(_)) => {
                pend_field_align = true;
            }
            HirAggMemberSpec::LayoutAttr(_) => {}
            HirAggMemberSpec::Regular(..) => {
                pend_field_packed = false;
                pend_field_align = false;
            }
            HirAggMemberSpec::Bitfield { .. } => {
                if pend_field_align {
                    return Err(
                        "unsupported `aligned` attribute on a bit-field member".to_string()
                    );
                }
                pend_field_packed = false;
            }
        }
    }
    if pend_field_packed || pend_field_align {
        return Err("dangling `packed` / `aligned` member attribute".to_string());
    }
    Ok(members)
}

#[allow(clippy::too_many_arguments)]
fn parse_bitfield_member_stmt(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    f_idx: usize,
    semi: usize,
    inner_d: u32,
    commas: &[usize],
    types: &mut HirTypeTable,
    type_subst: &FxHashMap<String, TypeId>,
) -> Result<Vec<HirAggMemberSpec>, String> {
    let mut known = types.known_type_names();
    for k in type_subst.keys() {
        known.push(k.clone());
    }
    let first_end = commas.first().copied().unwrap_or(semi);
    let first_colon = (f_idx..first_end)
        .find(|&k| dyck.depth[k] == inner_d && tokens.kinds[k] == TokKind::Colon)
        .ok_or_else(|| {
            "mixed non-bitfield and bitfield declarators in one member statement are not supported"
                .to_string()
        })?;
    if first_colon == f_idx {
        return Err("missing base type before `:` in bitfield".to_string());
    }

    let (base_end, first_name) =
        if try_parse_type_slice(src, tokens, f_idx, first_colon, &known).is_some() {
            (first_colon, None)
        } else if first_colon >= f_idx + 2 && tokens.kinds[first_colon - 1] == TokKind::Ident {
            (
                first_colon - 1,
                Some(tokens.text(src, first_colon - 1).to_string()),
            )
        } else {
            return Err(format!(
                "invalid bitfield declaration `{}`",
                slice_tokens_text(src, tokens, f_idx, semi)
            ));
        };

    let base_spec = try_parse_type_slice(src, tokens, f_idx, base_end, &known)
        .ok_or_else(|| "invalid bitfield base type".to_string())?;
    let base_ty = types.resolve_parsed_type(&base_spec, type_subst)?;

    let is_bool = base_ty == HirTypeTable::BOOL;
    let is_integral = matches!(
        types.get(base_ty),
        HirType::Bool
            | HirType::I8
            | HirType::U8
            | HirType::I16
            | HirType::U16
            | HirType::I32
            | HirType::U32
            | HirType::I64
            | HirType::U64
    );
    if !is_integral {
        return Err("bitfield requires an integer or enum base type".to_string());
    }
    let is_signed = !types.is_unsigned(base_ty);
    let max_bits: u32 = if is_bool {
        1
    } else {
        types.size_of(base_ty) * 8
    };

    let eval_bf = |w_s: usize, w_e: usize, fname: Option<&str>| -> Result<u8, String> {
        let val = eval_const_int_tokens(src, tokens, dyck, w_s, w_e, types)?;
        if val < 0 {
            return Err(format!("negative bitfield width `{val}`"));
        }
        let w = val as u32;
        if w > max_bits {
            return Err(format!(
                "bitfield width ({w}) exceeds width of its base type ({max_bits} bits)"
            ));
        }
        if w == 0 && fname.is_some() {
            return Err("zero-width bitfield shall not have a declarator name".to_string());
        }
        Ok(w as u8)
    };

    let mut out = Vec::with_capacity(commas.len() + 1);
    let w0 = eval_bf(first_colon + 1, first_end, first_name.as_deref())?;
    out.push(HirAggMemberSpec::Bitfield {
        name: first_name,
        base_ty,
        bit_width: w0,
        is_signed,
        is_bool,
    });

    for (ci, &cpos) in commas.iter().enumerate() {
        let seg_s = cpos + 1;
        let seg_e = commas.get(ci + 1).copied().unwrap_or(semi);
        let col = (seg_s..seg_e)
            .find(|&k| dyck.depth[k] == inner_d && tokens.kinds[k] == TokKind::Colon)
            .ok_or_else(|| {
                "mixed bitfield and non-bitfield declarators in one member statement are not supported"
                    .to_string()
            })?;
        let fname = if col == seg_s {
            None
        } else if col == seg_s + 1 && tokens.kinds[seg_s] == TokKind::Ident {
            Some(tokens.text(src, seg_s).to_string())
        } else {
            return Err("malformed comma-separated bitfield declarator".to_string());
        };
        let w = eval_bf(col + 1, seg_e, fname.as_deref())?;
        out.push(HirAggMemberSpec::Bitfield {
            name: fname,
            base_ty,
            bit_width: w,
            is_signed,
            is_bool,
        });
    }
    Ok(out)
}

/// Parse a subsequent comma-separated declarator `*p`, `arr[4]`, or `y` given `base_ty`.
pub fn parse_sub_declarator_with_base(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    end: usize,
    base_ty: TypeId,
    types: &mut HirTypeTable,
) -> Result<(String, TypeId), String> {
    if let (vec_bytes, Some((stripped_toks, stripped_dyck))) =
        crate::simd::scan_and_strip_gnu_attributes(src, tokens, dyck, start, end, types)?
    {
        let (name, mut ty) = parse_sub_declarator_core(
            src,
            &stripped_toks,
            &stripped_dyck,
            0,
            stripped_toks.len(),
            base_ty,
            types,
        )?;
        if let Some(vb) = vec_bytes {
            ty = crate::simd::apply_vector_size_to_type(ty, vb, types)?;
        }
        return Ok((name, ty));
    }
    parse_sub_declarator_core(src, tokens, dyck, start, end, base_ty, types)
}

fn parse_sub_declarator_core(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    end: usize,
    base_ty: TypeId,
    types: &mut HirTypeTable,
) -> Result<(String, TypeId), String> {
    let mut i = start;
    let mut ty = base_ty;
    while i < end {
        if let Some(after_attr) = crate::simd::is_gnu_attribute_at(src, tokens, dyck, i) {
            i = after_attr;
            continue;
        }
        match tokens.kinds[i] {
            TokKind::Star => {
                ty = types.intern_ptr(ty);
                i += 1;
            }
            TokKind::KwConst | TokKind::KwVolatile => i += 1,
            _ => break,
        }
    }
    if i >= end || tokens.kinds[i] != TokKind::Ident {
        return Err("expected identifier in comma-separated declaration".to_string());
    }
    let name = tokens.text(src, i).to_string();
    i += 1;
    let mut dims = Vec::new();
    while i < end {
        if let Some(after_attr) = crate::simd::is_gnu_attribute_at(src, tokens, dyck, i) {
            i = after_attr;
            continue;
        }
        if tokens.kinds[i] != TokKind::LBracket {
            return Err(format!("unexpected token after `{name}`"));
        }
        let rbr = dyck.match_idx[i] as usize;
        // `T a, tail[];` / `T a, tail[0];`: flexible / zero-length array member (zero-sized).
        let len_val = if i + 1 == rbr {
            0
        } else {
            eval_const_int_tokens(src, tokens, dyck, i + 1, rbr, types)?
        };
        if len_val < 0 {
            return Err(format!("array size must not be negative on `{name}`"));
        }
        dims.push(len_val);
        i = rbr + 1;
    }
    for &len_val in dims.iter().rev() {
        let len = checked_c_array_bound(ty, len_val, true, types)?;
        ty = types.intern_array(ty, len);
    }
    Ok((name, ty))
}

/// Return `true` if `tokens[enum_tok]` (`TokKind::KwEnum`) is followed by optional GNU attributes,
/// an optional enum tag identifier, optional GNU attributes, and an opening `{` before `limit`.
pub fn enum_head_has_inline_body(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    enum_tok: usize,
    limit: usize,
) -> bool {
    if enum_tok >= limit || tokens.kinds[enum_tok] != TokKind::KwEnum {
        return false;
    }
    let mut i = enum_tok + 1;
    while i < limit
        && let Some(after) = crate::simd::is_gnu_attribute_at(src, tokens, dyck, i)
            .or_else(|| crate::simd::is_bracket_attribute_at(tokens, dyck, i))
    {
        i = after;
    }
    if i < limit && tokens.kinds[i] == TokKind::Ident {
        i += 1;
        while i < limit
            && let Some(after) = crate::simd::is_gnu_attribute_at(src, tokens, dyck, i)
                .or_else(|| crate::simd::is_bracket_attribute_at(tokens, dyck, i))
        {
            i = after;
        }
    }
    i < limit && tokens.kinds[i] == TokKind::LBrace
}

/// Parse `enum [attrs] [Tag] [attrs] { A [= expr], B, ... } [attrs]` starting at `enum_tok`
/// (`TokKind::KwEnum`), returning `(enum_underlying_TypeId, token_after_closing_brace_and_attrs)`.
///
/// Matches GCC LP64 C enumeration typing:
/// - Unpacked: `unsigned int` (`U32`) when all enumerators are non-negative and fit in 32 bits,
///   `int` (`I32`) when at least one enumerator is negative and all fit in `i32`, `unsigned long`
///   (`U64`) when all are non-negative and at least one exceeds `u32::MAX`, and `long` (`I64`) otherwise.
/// - With `__attribute__((packed))`: smallest integer type (`U8`/`I8`, `U16`/`I16`, `U32`/`I32`,
///   `U64`/`I64`) capable of representing all enumerator values (e.g. `0..-100` -> `I8`, `sizeof == 1`).
/// - Enumerator constants have type `int` (`I32`) whenever all enumerators of the `enum` fit in `i32`
///   (ISO C11 §6.7.2.2p3), and otherwise widen to the enumeration's underlying type (GNU C).
pub fn parse_enum_def(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    enum_tok: usize,
    types: &mut HirTypeTable,
) -> Result<(TypeId, usize), String> {
    parse_enum_def_ext(src, tokens, dyck, enum_tok, false, types)
}

pub fn parse_enum_def_ext(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    enum_tok: usize,
    force_packed: bool,
    types: &mut HirTypeTable,
) -> Result<(TypeId, usize), String> {
    let n = tokens.len();
    let mut i = enum_tok + 1;
    let mut attr_acc = crate::simd::ParsedGnuDeclAttrs::default();
    attr_acc.is_packed = force_packed;
    while i < n {
        if crate::simd::is_gnu_attribute_at(src, tokens, dyck, i).is_some() {
            i = crate::simd::parse_gnu_decl_attr_at_with_types(
                src,
                tokens,
                dyck,
                i,
                Some(types),
                &mut attr_acc,
            )?;
        } else if crate::simd::is_bracket_attribute_at(tokens, dyck, i).is_some() {
            i = crate::simd::parse_bracket_decl_attr_at_with_types(
                src,
                tokens,
                dyck,
                i,
                Some(types),
                &mut attr_acc,
            )?;
        } else {
            break;
        }
    }
    let mut tag_opt: Option<String> = None;
    if i < n && tokens.kinds[i] == TokKind::Ident {
        let tag = tokens.text(src, i).to_string();
        types.register_enum_tag(tag.clone());
        tag_opt = Some(tag);
        i += 1;
        while i < n {
            if crate::simd::is_gnu_attribute_at(src, tokens, dyck, i).is_some() {
                i = crate::simd::parse_gnu_decl_attr_at_with_types(
                    src,
                    tokens,
                    dyck,
                    i,
                    Some(types),
                    &mut attr_acc,
                )?;
            } else if crate::simd::is_bracket_attribute_at(tokens, dyck, i).is_some() {
                i = crate::simd::parse_bracket_decl_attr_at_with_types(
                    src,
                    tokens,
                    dyck,
                    i,
                    Some(types),
                    &mut attr_acc,
                )?;
            } else {
                break;
            }
        }
    }
    if i >= n || tokens.kinds[i] != TokKind::LBrace {
        return Err("expected `{` in `enum` definition".to_string());
    }
    let open_brace = i;
    let close_brace = dyck.match_idx[open_brace] as usize;
    let inner_d = dyck.depth[open_brace] + 1;
    let mut after_brace = close_brace + 1;
    while after_brace < n {
        if crate::simd::is_gnu_attribute_at(src, tokens, dyck, after_brace).is_some() {
            after_brace = crate::simd::parse_gnu_decl_attr_at_with_types(
                src,
                tokens,
                dyck,
                after_brace,
                Some(types),
                &mut attr_acc,
            )?;
        } else if crate::simd::is_bracket_attribute_at(tokens, dyck, after_brace).is_some() {
            after_brace = crate::simd::parse_bracket_decl_attr_at_with_types(
                src,
                tokens,
                dyck,
                after_brace,
                Some(types),
                &mut attr_acc,
            )?;
        } else {
            break;
        }
    }

    let mut cur = open_brace + 1;
    let mut next_val: i128 = 0;
    let mut items: Vec<(String, i128)> = Vec::new();
    while cur < close_brace {
        let mut comma = cur;
        while comma < close_brace
            && !(tokens.kinds[comma] == TokKind::Comma && dyck.depth[comma] == inner_d)
        {
            comma += 1;
        }
        if comma > cur {
            if tokens.kinds[cur] != TokKind::Ident {
                return Err("expected enumerator identifier in `enum`".to_string());
            }
            let ename = tokens.text(src, cur).to_string();
            let mut after_ename = cur + 1;
            while after_ename < comma
                && let Some(next_a) =
                    crate::simd::is_gnu_attribute_at(src, tokens, dyck, after_ename)
            {
                after_ename = next_a;
            }
            let val_128: i128 = if after_ename < comma {
                if tokens.kinds[after_ename] != TokKind::Assign {
                    return Err(format!("expected `=` after enumerator `{ename}`"));
                }
                match eval_const_val_tokens(src, tokens, dyck, after_ename + 1, comma, types)? {
                    ConstVal::Int {
                        bits,
                        is_unsigned: true,
                        is_long: true,
                    } => i128::from(bits as u64),
                    ConstVal::Int {
                        bits,
                        is_unsigned: true,
                        is_long: false,
                    } => i128::from(bits as u32),
                    other => i128::from(other.as_i64()?),
                }
            } else {
                next_val
            };
            let prov_ty = if val_128 >= i128::from(i32::MIN) && val_128 <= i128::from(i32::MAX) {
                HirTypeTable::I32
            } else if val_128 >= 0 && val_128 <= i128::from(u32::MAX) {
                HirTypeTable::U32
            } else if val_128 < 0 {
                HirTypeTable::I64
            } else {
                HirTypeTable::U64
            };
            types.register_enum_const_typed(ename.clone(), val_128 as i64, prov_ty);
            items.push((ename, val_128));
            next_val = val_128.wrapping_add(1);
        }
        cur = comma + 1;
    }

    let has_neg = items.iter().any(|&(_, v)| v < 0);
    let all_fit_i32 = items
        .iter()
        .all(|&(_, v)| v >= i128::from(i32::MIN) && v <= i128::from(i32::MAX));
    let all_fit_u32 = items
        .iter()
        .all(|&(_, v)| v >= 0 && v <= i128::from(u32::MAX));
    let enum_ty = if attr_acc.is_packed {
        if !has_neg {
            if items.iter().all(|&(_, v)| v <= i128::from(u8::MAX)) {
                HirTypeTable::U8
            } else if items.iter().all(|&(_, v)| v <= i128::from(u16::MAX)) {
                HirTypeTable::U16
            } else if all_fit_u32 {
                HirTypeTable::U32
            } else {
                HirTypeTable::U64
            }
        } else if items
            .iter()
            .all(|&(_, v)| v >= i128::from(i8::MIN) && v <= i128::from(i8::MAX))
        {
            HirTypeTable::I8
        } else if items
            .iter()
            .all(|&(_, v)| v >= i128::from(i16::MIN) && v <= i128::from(i16::MAX))
        {
            HirTypeTable::I16
        } else if all_fit_i32 {
            HirTypeTable::I32
        } else {
            HirTypeTable::I64
        }
    } else if !has_neg {
        if all_fit_u32 {
            HirTypeTable::U32
        } else {
            HirTypeTable::U64
        }
    } else if all_fit_i32 {
        HirTypeTable::I32
    } else {
        HirTypeTable::I64
    };
    let const_ty = if all_fit_i32 {
        HirTypeTable::I32
    } else {
        enum_ty
    };
    for (ename, val_128) in items {
        types.register_enum_const_typed(ename, val_128 as i64, const_ty);
    }
    if let Some(tag) = tag_opt {
        types.set_enum_underlying(tag, enum_ty);
    }

    Ok((enum_ty, after_brace))
}

/// Parse `typedef ...;` starting at `typedef_tok` (`TokKind::KwTypedef`),
/// returning the token index immediately past the terminating `;`.
pub fn parse_typedef_decl<B: ComputeBackend>(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    typedef_tok: usize,
    limit: usize,
    types: &mut HirTypeTable,
    type_subst: &FxHashMap<String, TypeId>,
    anon_counter: &mut u32,
    backend: &B,
) -> Result<usize, String> {
    let base_d = dyck.depth[typedef_tok];
    let mut cur = typedef_tok + 1;
    let mut lead_td_attrs = crate::simd::ParsedGnuDeclAttrs::default();
    while cur < limit {
        if matches!(tokens.kinds[cur], TokKind::KwConst | TokKind::KwVolatile) {
            cur += 1;
        } else if crate::simd::is_gnu_attribute_at(src, tokens, dyck, cur).is_some() {
            cur = crate::simd::parse_gnu_decl_attr_at_with_types(
                src,
                tokens,
                dyck,
                cur,
                Some(types),
                &mut lead_td_attrs,
            )?;
        } else if crate::simd::is_bracket_attribute_at(tokens, dyck, cur).is_some() {
            cur = crate::simd::parse_bracket_decl_attr_at_with_types(
                src,
                tokens,
                dyck,
                cur,
                Some(types),
                &mut lead_td_attrs,
            )?;
        } else {
            break;
        }
    }
    if cur >= limit {
        return Err("incomplete `typedef`".to_string());
    }

    // `typedef T Alias __gpucc_typedef_aligned_N__;` (GNU `aligned(N)` on a plain typedef, moved
    // to the end of the declaration by `gpucc-ng`'s GNU normalizer).
    {
        let semi = find_top_semi(tokens, dyck, typedef_tok + 1, limit, base_d)?;
        if (typedef_tok + 1..semi).any(|i| dyck.depth[i] == base_d && is_tls_specifier(src, tokens, i)) {
            return Err("thread-local storage is not allowed on a typedef".into());
        }
        if semi >= typedef_tok + 3
            && tokens.kinds[semi - 1] == TokKind::Ident
            && let Some(n_text) = tokens
                .text(src, semi - 1)
                .strip_prefix("__gpucc_typedef_aligned_")
                .and_then(|r| r.strip_suffix("__"))
        {
            let n: u64 = n_text
                .parse()
                .map_err(|_| format!("malformed typedef alignment marker `{n_text}`"))?;
            let decl_end = semi - 1;
            if n == 0 || n > u64::from(u32::MAX) {
                return Err(format!("invalid typedef alignment `aligned({n})`"));
            }
            // `typedef struct [Tag] { ... } Alias <marker>;`
            if matches!(tokens.kinds[cur], TokKind::KwStruct | TokKind::KwUnion) {
                let is_union = tokens.kinds[cur] == TokKind::KwUnion;
                let body = if cur + 1 < decl_end && tokens.kinds[cur + 1] == TokKind::LBrace {
                    let id = *anon_counter;
                    *anon_counter += 1;
                    Some((format!("__anon_agg_{id}"), cur + 1))
                } else if cur + 2 < decl_end
                    && tokens.kinds[cur + 1] == TokKind::Ident
                    && tokens.kinds[cur + 2] == TokKind::LBrace
                {
                    Some((tokens.text(src, cur + 1).to_string(), cur + 2))
                } else {
                    None
                };
                if let Some((tag_name, open_brace)) = body {
                    let close_brace = dyck.match_idx[open_brace] as usize;
                    if close_brace + 2 != decl_end || tokens.kinds[close_brace + 1] != TokKind::Ident
                    {
                        return Err(
                            "unsupported layout-altering attribute `aligned` on a non-trivial typedef declarator"
                                .to_string(),
                        );
                    }
                    if is_union {
                        types.ensure_incomplete_union(tag_name.clone());
                    } else {
                        types.ensure_incomplete_struct(tag_name.clone());
                    }
                    let members = parse_aggregate_members(
                        src,
                        tokens,
                        dyck,
                        open_brace,
                        types,
                        type_subst,
                        anon_counter,
                        backend,
                    )?;
                    let base_tid = if is_union {
                        types.register_union_with_members(tag_name, members)
                    } else {
                        types.register_struct_with_members(tag_name, members, backend)
                    };
                    let alias = tokens.text(src, close_brace + 1).to_string();
                    let aligned_ty = types.apply_typedef_alignment(&alias, base_tid, n as u32);
                    types.register_typedef(alias, aligned_ty);
                    return Ok(semi + 1);
                }
            }
            if ((typedef_tok + 1)..decl_end)
                .any(|k| dyck.depth[k] == base_d && tokens.kinds[k] == TokKind::Comma)
            {
                return Err(
                    "unsupported layout-altering attribute `aligned` on a multi-alias typedef"
                        .to_string(),
                );
            }
            let mut decl = parse_c99_declarator(
                src,
                tokens,
                dyck,
                typedef_tok + 1,
                decl_end,
                types,
                type_subst,
            )?
            .ok_or_else(|| {
                format!(
                    "invalid `typedef` declaration `{}`",
                    slice_tokens_text(src, tokens, typedef_tok, semi)
                )
            })?;
            if let Some(elem) = decl.unsized_array_elem {
                decl.ty = types.intern_array(elem, 1);
            }
            let aligned_ty = types.apply_typedef_alignment(&decl.name, decl.ty, n as u32);
            types.register_typedef(decl.name, aligned_ty);
            return Ok(semi + 1);
        }
    }

    // Case A: `typedef struct [attrs] [Tag] [attrs] { ... } [attrs] [*...] Alias1 [attrs][, *Alias2];`
    if matches!(tokens.kinds[cur], TokKind::KwStruct | TokKind::KwUnion)
        && let Some((tag_opt, open_brace, mut agg_attrs, after_agg)) =
            try_match_agg_inline_def(src, tokens, dyck, cur, limit, Some(types))?
    {
        let is_union = tokens.kinds[cur] == TokKind::KwUnion;
        agg_attrs.is_packed |= lead_td_attrs.is_packed;
        if let Some(la) = lead_td_attrs.aligned {
            agg_attrs.aligned = Some(agg_attrs.aligned.unwrap_or(1).max(la));
        }
        let tag_name = tag_opt.unwrap_or_else(|| {
            let id = *anon_counter;
            *anon_counter += 1;
            format!("__anon_agg_{id}")
        });
        if is_union {
            types.ensure_incomplete_union(tag_name.clone());
        } else {
            types.ensure_incomplete_struct(tag_name.clone());
        }
        let mut members = parse_aggregate_members(
            src,
            tokens,
            dyck,
            open_brace,
            types,
            type_subst,
            anon_counter,
            backend,
        )?;
        prepend_agg_layout_attrs(&agg_attrs, &mut members);
        let base_tid = if is_union {
            types.register_union_with_members(tag_name, members)
        } else {
            types.register_struct_with_members(tag_name, members, backend)
        };
        let semi = find_top_semi(tokens, dyck, after_agg, limit, base_d)?;
        apply_transparent_union(src, tokens, dyck, typedef_tok + 1, after_agg, base_tid, false, types)?;
        register_typedef_aliases_with_base(
            src,
            tokens,
            dyck,
            after_agg,
            semi,
            base_tid,
            base_d,
            types,
        )?;
        return Ok(semi + 1);
    }

    // Case B: `typedef enum [attrs] [Tag] [attrs] { ... } [attrs] Alias1[, *Alias2];`
    // Note: in GNU C (`gcc`), `__attribute__((packed))` placed AFTER the typedef alias name
    // (`typedef enum { ... } Alias __attribute__((packed));`) is ignored with `-Wattributes` and
    // leaves `sizeof(Alias) == 4`; only attributes on the `enum` specifier itself (after `enum` or
    // immediately after `}`) pack the enumeration!
    if tokens.kinds[cur] == TokKind::KwEnum {
        if enum_head_has_inline_body(src, tokens, dyck, cur, limit) {
            let semi = find_top_semi(tokens, dyck, cur + 1, limit, base_d)?;
            let (enum_ty, after_brace) = parse_enum_def(src, tokens, dyck, cur, types)?;
            register_typedef_aliases_with_base(
                src,
                tokens,
                dyck,
                after_brace,
                semi,
                enum_ty,
                base_d,
                types,
            )?;
            return Ok(semi + 1);
        }
    }

    // Case C: General `typedef <declarator>[, <sub_declarator>...];`
    let semi = find_top_semi(tokens, dyck, typedef_tok + 1, limit, base_d)?;
    let td_decl_attrs = crate::simd::scan_gnu_decl_attrs_in_range_with_types(
        src,
        tokens,
        dyck,
        typedef_tok + 1,
        semi,
        base_d,
        Some(types),
    )?;
    let commas: Vec<usize> = ((typedef_tok + 1)..semi)
        .filter(|&k| dyck.depth[k] == base_d && tokens.kinds[k] == TokKind::Comma)
        .collect();
    let first_end = commas.first().copied().unwrap_or(semi);
    let mut decl = parse_c99_declarator(
        src,
        tokens,
        dyck,
        typedef_tok + 1,
        first_end,
        types,
        type_subst,
    )?
    .ok_or_else(|| {
        format!(
            "invalid `typedef` declaration `{}`",
            slice_tokens_text(src, tokens, typedef_tok, semi)
        )
    })?;
    if let Some(elem) = decl.unsized_array_elem {
        decl.ty = types.intern_array(elem, 1);
    }
    if let Some(al) = td_decl_attrs.aligned {
        if commas.is_empty() {
            decl.ty = types.apply_typedef_alignment(&decl.name, decl.ty, al);
        } else {
            return Err(
                "unsupported layout-altering attribute `aligned` on a multi-alias typedef"
                    .to_string(),
            );
        }
    }
    decl.ty = apply_transparent_union(
        src,
        tokens,
        dyck,
        typedef_tok + 1,
        first_end,
        decl.ty,
        true,
        types,
    )?;
    types.register_typedef(decl.name, decl.ty);
    if !commas.is_empty() {
        let mut base_end = first_end;
        while base_end > typedef_tok + 1 && tokens.kinds[base_end - 1] == TokKind::RBracket {
            base_end = dyck.match_idx[base_end - 1] as usize;
        }
        if base_end > typedef_tok + 1 && tokens.kinds[base_end - 1] == TokKind::Ident {
            base_end -= 1;
        }
        while base_end > typedef_tok + 1
            && matches!(
                tokens.kinds[base_end - 1],
                TokKind::Star | TokKind::KwConst | TokKind::KwVolatile
            )
        {
            base_end -= 1;
        }
        let mut known = types.known_type_names();
        for k in type_subst.keys() {
            known.push(k.clone());
        }
        let base_spec = try_parse_type_slice(src, tokens, typedef_tok + 1, base_end, &known)
            .ok_or_else(|| "invalid base type in multi-alias typedef".to_string())?;
        let base_ty = types.resolve_parsed_type(&base_spec, type_subst)?;
        for (ci, &cpos) in commas.iter().enumerate() {
            let seg_s = cpos + 1;
            let seg_e = commas.get(ci + 1).copied().unwrap_or(semi);
            let (alias_name, alias_ty) =
                parse_sub_declarator_with_base(src, tokens, dyck, seg_s, seg_e, base_ty, types)?;
            let alias_ty =
                apply_transparent_union(src, tokens, dyck, seg_s, seg_e, alias_ty, true, types)?;
            types.register_typedef(alias_name, alias_ty);
        }
    }
    Ok(semi + 1)
}

#[allow(clippy::too_many_arguments)]
fn register_typedef_aliases_with_base(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    semi: usize,
    base_tid: TypeId,
    base_d: u32,
    types: &mut HirTypeTable,
) -> Result<(), String> {
    let commas: Vec<usize> = (start..semi)
        .filter(|&k| dyck.depth[k] == base_d && tokens.kinds[k] == TokKind::Comma)
        .collect();
    let mut seg_s = start;
    for ci in 0..=commas.len() {
        let seg_e = commas.get(ci).copied().unwrap_or(semi);
        let alias_attrs = crate::simd::scan_gnu_decl_attrs_in_range_with_types(
            src,
            tokens,
            dyck,
            seg_s,
            seg_e,
            base_d,
            Some(types),
        )?;
        let (alias_name, mut alias_ty) =
            parse_sub_declarator_with_base(src, tokens, dyck, seg_s, seg_e, base_tid, types)?;
        if let Some(al) = alias_attrs.aligned {
            alias_ty = types.apply_typedef_alignment(&alias_name, alias_ty, al);
        }
        alias_ty = apply_transparent_union(src, tokens, dyck, seg_s, seg_e, alias_ty, true, types)?;
        types.register_typedef(alias_name, alias_ty);
        seg_s = seg_e + 1;
    }
    Ok(())
}

fn find_top_semi(
    tokens: &TokTable,
    dyck: &DyckTree,
    mut i: usize,
    limit: usize,
    base_d: u32,
) -> Result<usize, String> {
    while i < limit {
        if tokens.kinds[i] == TokKind::Semi && dyck.depth[i] == base_d {
            return Ok(i);
        }
        i += 1;
    }
    Err("expected `;`".to_string())
}

fn slice_tokens_text<'a>(src: &'a str, tokens: &TokTable, start: usize, end: usize) -> &'a str {
    if start >= end || start >= tokens.len() {
        return "";
    }
    let last = (end - 1).min(tokens.len() - 1);
    let b_start = tokens.offsets[start] as usize;
    let b_end = tokens.offsets[last] as usize + tokens.lengths[last] as usize;
    &src[b_start..b_end]
}

// ============================================================================
// Compile-Time Constant Expression Evaluator (for `enum`, `[N]`, `case K:`, Globals)
// ============================================================================

#[derive(Clone, Debug)]
pub enum ConstVal {
    /// Integer constant carrying its C type: `int` / `unsigned int` (`is_long == false`, `bits` holds
    /// the 32-bit value sign- or zero-extended to 64 bits) or `long` / `unsigned long`.
    Int {
        bits: i64,
        is_unsigned: bool,
        is_long: bool,
    },
    F32(f32),
    F64(f64),
    /// Arithmetic constant in the float or double complex domain. Keep both
    /// components, including independent signs of zero for CMPLX and conj.
    Complex {
        elem: TypeId,
        re: f64,
        im: f64,
    },
    /// Address constant `&symbol + addend` (C99 §6.6p9), emitted as a data relocation. `addend` is in
    /// bytes; `stride` is the size of the pointed-to type, by which further pointer arithmetic
    /// (`g_arr + 2`, `&g_arr[3]`) is scaled (`1` for `void *`, function, or unknown pointees).
    SymAddr {
        symbol: String,
        addend: i64,
        stride: i64,
    },
    /// Address of an anonymous string literal (`const char *p = "text";`), emitted as a data
    /// relocation against a module-level `.rodata` string.
    StrAddr(String),
    /// Address of an anonymous wide/UTF-16/UTF-32 string literal (`L"..."`, `u"..."`, `U"..."`).
    WideStrAddr {
        unit_bytes: u8,
        bytes: Vec<u8>,
    },
}

/// Evaluate a C11/C23 `_Static_assert(cond[, "msg"]);` / `static_assert(cond[, "msg"]);`
/// declaration starting at `kw_idx`, returning the token index immediately past `;`.
pub fn eval_c_static_assert_at(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    kw_idx: usize,
    limit: usize,
    types: &HirTypeTable,
) -> Result<usize, String> {
    let lp = kw_idx + 1;
    if lp >= limit || tokens.kinds[lp] != TokKind::LParen {
        return Err("expected `(` after `_Static_assert`".to_string());
    }
    let rp = dyck.match_idx[lp] as usize;
    if rp >= limit {
        return Err("unclosed `_Static_assert(...)`".to_string());
    }
    let inner_d = dyck.depth[lp] + 1;
    let comma = (lp + 1..rp).find(|&k| dyck.depth[k] == inner_d && tokens.kinds[k] == TokKind::Comma);
    let cond_end = comma.unwrap_or(rp);
    if lp + 1 >= cond_end {
        return Err("empty condition in `_Static_assert`".to_string());
    }
    let val = eval_const_int_tokens(src, tokens, dyck, lp + 1, cond_end, types)?;
    if val == 0 {
        let msg = comma
            .and_then(|c| decode_concatenated_string_tokens(src, tokens, c + 1, rp))
            .unwrap_or_default();
        if msg.is_empty() {
            return Err("static assertion failed".to_string());
        } else {
            return Err(format!("static assertion failed: {msg}"));
        }
    }
    let mut after = rp + 1;
    if after < limit && tokens.kinds[after] == TokKind::Semi {
        after += 1;
    }
    Ok(after)
}

impl ConstVal {
    /// Build an integer constant of C type (`is_unsigned`, `is_long`), wrapping `bits` to the width
    /// of that type exactly like C arithmetic does (C99 §6.2.5p9 / §6.3.1.3).
    pub fn int(bits: i64, is_unsigned: bool, is_long: bool) -> Self {
        let bits = if is_long {
            bits
        } else if is_unsigned {
            (bits as u32) as i64
        } else {
            (bits as i32) as i64
        };
        Self::Int {
            bits,
            is_unsigned,
            is_long,
        }
    }

    /// A plain `int` constant.
    pub fn int32(v: i64) -> Self {
        Self::int(v, false, false)
    }

    pub fn as_i64(&self) -> Result<i64, String> {
        match self {
            Self::Int { bits, .. } => Ok(*bits),
            Self::F32(f) => Ok(*f as i64),
            Self::F64(d) | Self::Complex { re: d, .. } => Ok(*d as i64),
            Self::SymAddr { symbol, .. } => Err(format!(
                "symbol address `&{symbol}` is not an integer constant expression"
            )),
            Self::StrAddr(_) | Self::WideStrAddr { .. } => {
                Err("string literal address is not an integer constant expression".to_string())
            }
        }
    }

    pub fn as_f64(&self) -> Result<f64, String> {
        match self {
            Self::Int {
                bits,
                is_unsigned: true,
                ..
            } => Ok((*bits as u64) as f64),
            Self::Int {
                bits,
                is_unsigned: false,
                ..
            } => Ok(*bits as f64),
            Self::F32(f) => Ok(*f as f64),
            Self::F64(d) | Self::Complex { re: d, .. } => Ok(*d),
            Self::SymAddr { symbol, .. } => Err(format!(
                "symbol address `&{symbol}` cannot initialize floating constant"
            )),
            Self::StrAddr(_) | Self::WideStrAddr { .. } => {
                Err("string literal address cannot initialize floating constant".to_string())
            }
        }
    }

    /// C truth value (`!= 0`) of an arithmetic constant; address constants are never null.
    pub(crate) fn truthy(&self) -> bool {
        match self {
            Self::Int { bits, .. } => *bits != 0,
            Self::F32(f) => *f != 0.0,
            Self::Complex { re, im, .. } => *re != 0.0 || *im != 0.0,
            Self::F64(d) => *d != 0.0,
            Self::SymAddr { .. } | Self::StrAddr(_) | Self::WideStrAddr { .. } => true,
        }
    }

    fn pair(elem: TypeId, re: f64, im: f64) -> Self {
        let round = |x: f64| {
            if elem == HirTypeTable::F32 {
                (x as f32) as f64
            } else {
                x
            }
        };
        Self::Complex {
            elem,
            re: round(re),
            im: round(im),
        }
    }

    fn imaginary(&self) -> f64 {
        if let Self::Complex { im, .. } = self {
            *im
        } else {
            0.0
        }
    }

    fn complex_binary(&self, op: BinExprOp, rhs: &Self) -> Result<Self, String> {
        use BinExprOp::*;
        let wide = |x: &Self| {
            matches!(
                x,
                Self::F64(_)
                    | Self::Complex {
                        elem: HirTypeTable::F64,
                        ..
                    }
            )
        };
        let elem = if wide(self) || wide(rhs) {
            HirTypeTable::F64
        } else {
            HirTypeTable::F32
        };
        let round = |x: f64| {
            if elem == HirTypeTable::F32 {
                (x as f32) as f64
            } else {
                x
            }
        };
        let (a, b) = (round(self.as_f64()?), self.imaginary());
        let (c, d) = (round(rhs.as_f64()?), rhs.imaginary());
        let left = matches!(self, Self::Complex { .. });
        let right = matches!(rhs, Self::Complex { .. });
        let (re, im) = match op {
            Eq | Ne => return Ok(Self::int32(i64::from((a == c && b == d) == (op == Eq)))),
            Add => (
                a + c,
                if left && right {
                    b + d
                } else if left {
                    b
                } else {
                    d
                },
            ),
            Sub => (
                a - c,
                if left && right {
                    b - d
                } else if left {
                    b
                } else {
                    -d
                },
            ),
            Mul if !right => (a * c, b * c),
            Mul if !left => (a * c, a * d),
            Mul => (round(a * c) - round(b * d), round(a * d) + round(b * c)),
            Div if !right => (a / c, b / c),
            Div if c.abs() >= d.abs() => {
                let r = d / c;
                let denom = c + d * r;
                ((a + b * r) / denom, (b - a * r) / denom)
            }
            Div => {
                let r = c / d;
                let denom = c * r + d;
                ((a * r + b) / denom, (b * r - a) / denom)
            }
            _ => return Err(format!("invalid operator `{op:?}` on _Complex constants")),
        };
        Ok(Self::pair(elem, re, im))
    }

    fn is_float(&self) -> bool {
        matches!(self, Self::F32(_) | Self::F64(_))
    }
}

/// `__builtin_types_compatible_p` takes type names, not expressions. Feed its
/// operands through the expression parser's existing unevaluated type-name
/// production (`sizeof(T)`). The synthetic tokens have empty spelling so raw
/// source slices (including nested `typeof`) still refer to the original text.
/// No layout is queried: the two parsed types are compared below.
pub(crate) fn prepare_type_queries(src: &str, tokens: &mut TokTable) {
    const QUERY: &str = "__builtin_types_compatible_p";
    if !src.contains(QUERY) {
        return;
    }
    let mut out = TokTable::default();
    let mut depth = 0usize;
    let mut queries = Vec::new();
    for i in 0..tokens.len() {
        let kind = tokens.kinds[i];
        let offset = tokens.offsets[i] as usize;
        let open = kind == TokKind::LParen
            && i > 0
            && tokens.kinds[i - 1] == TokKind::Ident
            && tokens.text(src, i - 1) == QUERY;
        let inside = queries.last() == Some(&depth);
        if inside && matches!(kind, TokKind::Comma | TokKind::RParen) {
            out.push(TokKind::RParen, offset, 0, 0);
            if kind == TokKind::RParen {
                queries.pop();
            }
        }
        out.push(kind, offset, tokens.lengths[i] as usize, tokens.flags[i]);
        match kind {
            TokKind::LParen | TokKind::LBrace | TokKind::LBracket => depth += 1,
            TokKind::RParen | TokKind::RBrace | TokKind::RBracket => {
                depth = depth.saturating_sub(1)
            }
            _ => {}
        }
        if open {
            queries.push(depth);
        }
        if open || (inside && kind == TokKind::Comma) {
            let after = offset + tokens.lengths[i] as usize;
            out.push(TokKind::KwSizeof, after, 0, 0);
            out.push(TokKind::LParen, after, 0, 0);
        }
    }
    *tokens = out;
}

pub fn eval_const_int_tokens(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    end: usize,
    types: &HirTypeTable,
) -> Result<i64, String> {
    eval_const_val_tokens(src, tokens, dyck, start, end, types)?.as_i64()
}

pub fn eval_const_val_tokens(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    end: usize,
    types: &HirTypeTable,
) -> Result<ConstVal, String> {
    eval_const_val_tokens_with_syms(src, tokens, dyck, start, end, types, &|_| None)
}

/// Resolves the declared type of a file-scope symbol while evaluating address constants.
pub type SymTypeResolver<'a> = &'a dyn Fn(&str) -> Option<TypeId>;

/// [`eval_const_val_tokens`] with a resolver for the types of previously declared globals, which lets
/// address constants be scaled correctly (`&g_arr[2]`, `g_arr + 1`, `&g_struct_array[1]`).
pub fn eval_const_val_tokens_with_syms(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    end: usize,
    types: &HirTypeTable,
    sym_ty: SymTypeResolver<'_>,
) -> Result<ConstVal, String> {
    let known = types.known_type_names();
    let tree = parse_expr_ansv(
        src,
        tokens,
        dyck,
        start,
        end,
        &known,
        &[],
        &SequentialBackend,
    )?;
    let merged_sym_ty = |name: &str| -> Option<TypeId> {
        sym_ty(name).or_else(|| types.value_sym_types.get(name).copied())
    };
    check_complex_ordering(src, tokens, dyck, &tree, types, &merged_sym_ty)?;
    eval_const_node(src, tokens, dyck, &tree, tree.root, types, &merged_sym_ty)
}

/// C11 6.5.8p2 is a type constraint even in an unchosen arm or the
/// short-circuited RHS of a constant expression. Check the operand types
/// without evaluating those subexpressions (which may include e.g. 1/0).
/// Leave other diagnostics to the usual expression/type lowering: this
/// inference path need not know the type of every GNU builtin or macro.
pub(crate) fn check_complex_ordering(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    tree: &ExprCartesianTree,
    types: &HirTypeTable,
    sym_ty: SymTypeResolver<'_>,
) -> Result<(), String> {
    let mut scratch = None;
    for (node, kind) in tree.kinds.iter().enumerate() {
        match kind {
            ExprNodeKind::Binary(
                op @ (BinExprOp::Lt | BinExprOp::Le | BinExprOp::Gt | BinExprOp::Ge),
            ) => {
                let tbl = scratch.get_or_insert_with(|| types.clone());
                for child in [tree.left[node], tree.right[node]] {
                    if let Ok(ty) =
                        infer_const_sizeof_expr_type(src, tokens, dyck, tree, child, tbl, sym_ty)
                        && tbl.complex_elem(ty).is_some()
                    {
                        return Err(format!("invalid operator `{op:?}` on _Complex operands"));
                    }
                }
            }
            // Generic associations are stored as token ranges, not child nodes.
            ExprNodeKind::Generic { ctrl_range, assocs } => {
                for (s, e) in
                    std::iter::once(*ctrl_range).chain(assocs.iter().map(|a| a.expr_range))
                {
                    if tokens.kinds[s..e]
                        .iter()
                        .any(|k| matches!(k, TokKind::Lt | TokKind::Le | TokKind::Gt | TokKind::Ge))
                        && let Ok(sub) = parse_expr_ansv(
                            src,
                            tokens,
                            dyck,
                            s,
                            e,
                            &types.known_type_names(),
                            &[],
                            &SequentialBackend,
                        )
                    {
                        check_complex_ordering(src, tokens, dyck, &sub, types, sym_ty)?;
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Evaluate the byte offset of a C99 `offsetof(Type, member.sub[idx]...)` designator chain
/// spanning `tokens[d_start..d_end]` starting from `root_ty`.
pub fn eval_offsetof_designator(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    mut cur_ty: TypeId,
    d_start: usize,
    d_end: usize,
    types: &HirTypeTable,
) -> Result<u64, String> {
    if d_start >= d_end {
        return Err("empty member designator in `offsetof`".to_string());
    }
    let mut total_off: u64 = 0;
    let mut i = d_start;
    let mut first = true;
    while i < d_end {
        if first {
            first = false;
            if tokens.kinds[i] != TokKind::Ident {
                return Err("expected field identifier in `offsetof`".to_string());
            }
            let fname = tokens.text(src, i);
            let HirType::Struct(sid) = *types.get(cur_ty) else {
                return Err("`offsetof` target is not a struct or union".to_string());
            };
            let (f_off, f_ty) = resolve_struct_regular_field_offset(types, sid, fname)?;
            total_off += f_off;
            cur_ty = f_ty;
            i += 1;
            continue;
        }
        match tokens.kinds[i] {
            TokKind::Dot => {
                i += 1;
                if i >= d_end || tokens.kinds[i] != TokKind::Ident {
                    return Err("expected field identifier after `.` in `offsetof`".to_string());
                }
                let fname = tokens.text(src, i);
                let HirType::Struct(sid) = *types.get(cur_ty) else {
                    return Err("`.` in `offsetof` applied to non-struct/union member".to_string());
                };
                let (f_off, f_ty) = resolve_struct_regular_field_offset(types, sid, fname)?;
                total_off += f_off;
                cur_ty = f_ty;
                i += 1;
            }
            TokKind::LBracket => {
                let rbr = dyck.match_idx[i] as usize;
                if rbr >= d_end {
                    return Err("unclosed `[` in `offsetof`".to_string());
                }
                let idx = eval_const_int_tokens(src, tokens, dyck, i + 1, rbr, types)?;
                let HirType::Array { elem, .. } = *types.get(cur_ty) else {
                    return Err("`[...]` in `offsetof` applied to non-array member".to_string());
                };
                let elem_sz = types.size_of(elem) as i64;
                total_off = (total_off as i64 + idx * elem_sz) as u64;
                cur_ty = elem;
                i = rbr + 1;
            }
            _ => {
                return Err(format!(
                    "unexpected token `{}` in `offsetof` designator",
                    tokens.text(src, i)
                ));
            }
        }
    }
    Ok(total_off)
}

fn resolve_struct_regular_field_offset(
    types: &HirTypeTable,
    sid: StructId,
    fname: &str,
) -> Result<(u64, TypeId), String> {
    let sdef = &types.structs[sid.0 as usize];
    if sdef.bitfields.iter().any(|bf| bf.name == fname) {
        return Err(format!("cannot apply `offsetof` to bit-field `{fname}`"));
    }
    if let Some((fidx, &(_, fty))) = sdef
        .fields
        .iter()
        .enumerate()
        .find(|(_, (n, _))| n == fname)
    {
        return Ok((sdef.layout.field_offsets[fidx] as u64, fty));
    }
    // Search C11 anonymous nested struct/union fields (`__gpucc_anon_f_*`).
    for (fidx, (n, fty)) in sdef.fields.iter().enumerate() {
        if n.starts_with("__gpucc_anon_f_")
            && let HirType::Struct(sub_sid) = *types.get(*fty)
            && let Ok((sub_off, leaf_ty)) =
                resolve_struct_regular_field_offset(types, sub_sid, fname)
        {
            return Ok((sdef.layout.field_offsets[fidx] as u64 + sub_off, leaf_ty));
        }
    }
    Err(format!("unknown field `{fname}` on `{}`", sdef.name))
}

/// Evaluate the address of a static lvalue, retaining the selected subobject's
/// type so subsequent `.` and `[]` steps use the correct offsets. The base can
/// be absolute (the null-pointer offsetof idiom) or a symbol + byte addend.
fn const_lvalue_address(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    tree: &ExprCartesianTree,
    node: u32,
    types: &HirTypeTable,
    sym_ty: SymTypeResolver<'_>,
) -> Result<(TypeId, ConstVal), String> {
    if node == NO_EXPR {
        return Err("missing lvalue in address constant".into());
    }
    let lhs = tree.left[node as usize];
    let rhs = tree.right[node as usize];
    let address = |n| const_lvalue_address(src, tokens, dyck, tree, n, types, sym_ty);
    let eval = |n| eval_const_node(src, tokens, dyck, tree, n, types, sym_ty);
    let deref = |n| {
        if n == NO_EXPR {
            return Err("missing pointer in address constant".into());
        }
        if let ExprNodeKind::Unary(UnaryExprOp::AddrOf) = tree.kinds[n as usize] {
            // `(&obj.sub)->field`: cancel *& without loading obj.sub.
            return address(tree.right[n as usize]);
        }
        // Inference can intern a transient pointer type. Only return a
        // pointee id present in the enclosing type table.
        let mut tmp = types.clone();
        let ty = infer_const_sizeof_expr_type(src, tokens, dyck, tree, n, &mut tmp, sym_ty)?;
        match *tmp.get(ty) {
            HirType::Ptr(t) | HirType::Array { elem: t, .. }
                if (t.0 as usize) < types.types.len() =>
            {
                Ok((t, eval(n)?))
            }
            _ => Err("expected pointer in address constant".into()),
        }
    };
    let (ty, base, delta) = match &tree.kinds[node as usize] {
        ExprNodeKind::Ident(symbol) => {
            let ty = sym_ty(symbol).unwrap_or(HirTypeTable::VOID);
            return Ok((
                ty,
                ConstVal::SymAddr {
                    symbol: symbol.clone(),
                    addend: 0,
                    stride: types.size_of(ty).max(1) as i64,
                },
            ));
        }
        ExprNodeKind::Unary(op @ (UnaryExprOp::Real | UnaryExprOp::Imag)) => {
            let (ty, base) = address(rhs)?;
            let elem = types.complex_elem(ty).ok_or("expected _Complex lvalue")?;
            let off = if *op == UnaryExprOp::Imag {
                types.size_of(elem)
            } else {
                0
            };
            (elem, base, i64::from(off))
        }
        ExprNodeKind::Unary(UnaryExprOp::Deref) => return deref(rhs),
        ExprNodeKind::Binary(op @ (BinExprOp::Dot | BinExprOp::Arrow)) => {
            let (base_ty, base) = if *op == BinExprOp::Dot {
                address(lhs)?
            } else {
                deref(lhs)?
            };
            let (HirType::Struct(sid), ExprNodeKind::Ident(name)) =
                (types.get(base_ty), &tree.kinds[rhs as usize])
            else {
                return Err("expected struct/union member in address constant".into());
            };
            let (offset, field_ty) = resolve_struct_regular_field_offset(types, *sid, name)?;
            (field_ty, base, offset as i64)
        }
        ExprNodeKind::Index => {
            let (elem, base) = if let Ok((ty, base)) = address(lhs)
                && let HirType::Array { elem, .. } = *types.get(ty)
            {
                (elem, base)
            } else {
                deref(lhs)?
            };
            let idx = eval(rhs)?.as_i64()?;
            (elem, base, idx.wrapping_mul(types.size_of(elem) as i64))
        }
        _ => return Err("expected lvalue in address constant".into()),
    };
    let addr = match base {
        ConstVal::SymAddr { symbol, addend, .. } => ConstVal::SymAddr {
            symbol,
            addend: addend.wrapping_add(delta),
            stride: types.size_of(ty).max(1) as i64,
        },
        ConstVal::Int { bits, .. } => ConstVal::int(bits.wrapping_add(delta), true, true),
        _ => return Err("invalid base for address constant".into()),
    };
    Ok((ty, addr))
}

/// Recursively import a `TypeId` from a cloned/extended `src_tbl` back into `dst_tbl`.
pub fn import_type_from_table(
    dst_tbl: &mut HirTypeTable,
    src_tbl: &HirTypeTable,
    tid: TypeId,
) -> Result<TypeId, String> {
    if (tid.0 as usize) < dst_tbl.types.len()
        && dst_tbl.types[tid.0 as usize] == src_tbl.types[tid.0 as usize]
    {
        return Ok(tid);
    }
    match src_tbl.types[tid.0 as usize].clone() {
        HirType::Ptr(inner) => {
            let m = import_type_from_table(dst_tbl, src_tbl, inner)?;
            Ok(dst_tbl.intern_ptr(m))
        }
        HirType::Array { elem, len } => {
            let m = import_type_from_table(dst_tbl, src_tbl, elem)?;
            Ok(dst_tbl.intern_array(m, len))
        }
        HirType::Vector { elem, lanes } => {
            let m = import_type_from_table(dst_tbl, src_tbl, elem)?;
            Ok(dst_tbl.intern_vector(m, lanes))
        }
        HirType::FnPtr(sig_id) => {
            let sig = &src_tbl.fn_sigs[sig_id as usize];
            let ret = import_type_from_table(dst_tbl, src_tbl, sig.ret)?;
            let mut params = Vec::with_capacity(sig.params.len());
            for &p in &sig.params {
                params.push(import_type_from_table(dst_tbl, src_tbl, p)?);
            }
            Ok(dst_tbl.intern_fn_ptr(crate::hir::HirFnSig {
                ret,
                params,
                variadic: sig.variadic,
            }))
        }
        HirType::Struct(sid) => {
            let sdef = &src_tbl.structs[sid.0 as usize];
            if (sid.0 as usize) < dst_tbl.structs.len()
                && dst_tbl.structs[sid.0 as usize].name == sdef.name
            {
                return Ok(dst_tbl.type_id_for_struct(sid));
            }
            let mut cloned = sdef.clone();
            for (_, fty) in &mut cloned.fields {
                *fty = import_type_from_table(dst_tbl, src_tbl, *fty)?;
            }
            for bf in &mut cloned.bitfields {
                bf.base_ty = import_type_from_table(dst_tbl, src_tbl, bf.base_ty)?;
                bf.container_ty = import_type_from_table(dst_tbl, src_tbl, bf.container_ty)?;
            }
            let new_sid = StructId(dst_tbl.structs.len() as u32);
            dst_tbl.structs.push(cloned);
            let new_tid = TypeId(dst_tbl.types.len() as u32);
            dst_tbl.types.push(HirType::Struct(new_sid));
            dst_tbl.register_imported_struct_type_id(new_sid, new_tid);
            Ok(new_tid)
        }
        other => {
            if let Some(pos) = dst_tbl.types.iter().position(|t| *t == other) {
                Ok(TypeId(pos as u32))
            } else {
                Err(format!("cannot import complex type `{other:?}`"))
            }
        }
    }
}

/// Infer the decayed C type of a GNU statement-expression `({ stmt1; stmt2; ...; last_expr; })`
/// inside an unevaluated `sizeof(...)` / `_Alignof(...)` / `__typeof__(...)` context with ZERO
/// runtime code emission or side-effect evaluation.
fn infer_stmt_expr_type_unevaluated(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    lbrace_tok: usize,
    types: &mut HirTypeTable,
    sym_ty: SymTypeResolver<'_>,
) -> Result<TypeId, String> {
    let rbrace_tok = dyck.match_idx[lbrace_tok] as usize;
    let inner_d = dyck.depth[lbrace_tok] + 1;
    let mut local_types = types.clone();
    let mut stmt_locals: FxHashMap<String, TypeId> = FxHashMap::default();
    let mut anon_counter = 0x5000_0000u32;
    let empty_subst = FxHashMap::default();
    let seq = SequentialBackend;

    let skip_one_control_stmt = |mut c: usize, limit: usize| -> Result<usize, String> {
        let d = dyck.depth[c];
        while c < limit {
            match tokens.kinds[c] {
                TokKind::LParen | TokKind::LBracket => {
                    c = dyck.match_idx[c] as usize + 1;
                }
                TokKind::LBrace if dyck.depth[c] == d => {
                    c = dyck.match_idx[c] as usize + 1;
                    if c < limit && tokens.kinds[c] == TokKind::KwElse {
                        c += 1;
                        continue;
                    }
                    if c < limit && tokens.kinds[c] == TokKind::KwWhile {
                        // `do { ... } while (...);`
                        continue;
                    }
                    return Ok(c);
                }
                TokKind::Semi if dyck.depth[c] == d => {
                    c += 1;
                    if c < limit && tokens.kinds[c] == TokKind::KwElse {
                        c += 1;
                        continue;
                    }
                    return Ok(c);
                }
                _ => c += 1,
            }
        }
        Ok(limit)
    };

    let mut cur = lbrace_tok + 1;
    let mut last_ty = HirTypeTable::VOID;

    while cur < rbrace_tok {
        if tokens.kinds[cur] == TokKind::Semi {
            cur += 1;
            continue;
        }
        if tokens.kinds[cur] == TokKind::Ident && tokens.text(src, cur) == "__extension__" {
            cur += 1;
            continue;
        }
        // Label `lbl: stmt`
        if tokens.kinds[cur] == TokKind::Ident
            && cur + 1 < rbrace_tok
            && tokens.kinds[cur + 1] == TokKind::Colon
        {
            cur += 2;
            continue;
        }
        // `_Static_assert(...)` / `static_assert(...)`
        if tokens.kinds[cur] == TokKind::Ident
            && matches!(tokens.text(src, cur), "_Static_assert" | "static_assert")
        {
            cur = eval_c_static_assert_at(src, tokens, dyck, cur, rbrace_tok, &local_types)?;
            last_ty = HirTypeTable::VOID;
            continue;
        }
        // Nested `{ ... }` block
        if tokens.kinds[cur] == TokKind::LBrace {
            cur = dyck.match_idx[cur] as usize + 1;
            last_ty = HirTypeTable::VOID;
            continue;
        }
        // Local `typedef ...;`
        if tokens.kinds[cur] == TokKind::KwTypedef {
            cur = parse_typedef_decl(
                src,
                tokens,
                dyck,
                cur,
                rbrace_tok,
                &mut local_types,
                &empty_subst,
                &mut anon_counter,
                &seq,
            )?;
            last_ty = HirTypeTable::VOID;
            continue;
        }
        // Control-flow statements produce `void` if trailing and require no type bindings.
        if matches!(
            tokens.kinds[cur],
            TokKind::KwIf
                | TokKind::KwWhile
                | TokKind::KwDo
                | TokKind::KwFor
                | TokKind::KwSwitch
                | TokKind::KwBreak
                | TokKind::KwContinue
                | TokKind::KwReturn
                | TokKind::KwAsm
                | TokKind::KwCase
                | TokKind::KwDefault
        ) || (tokens.kinds[cur] == TokKind::Ident && tokens.text(src, cur) == "goto")
        {
            cur = skip_one_control_stmt(cur, rbrace_tok)?;
            last_ty = HirTypeTable::VOID;
            continue;
        }

        // Check for `[static|const|volatile] struct/union/enum { ... } [vars...];`
        let mut q = cur;
        while q < rbrace_tok {
            if let Some(after) = crate::simd::is_gnu_attribute_at(src, tokens, dyck, q)
                .or_else(|| crate::simd::is_bracket_attribute_at(tokens, dyck, q))
                .or_else(|| crate::simd::is_c11_alignas_at(src, tokens, dyck, q))
            {
                q = after;
                continue;
            }
            if matches!(
                tokens.kinds[q],
                TokKind::KwStatic | TokKind::KwExtern | TokKind::KwConst | TokKind::KwVolatile
            ) || is_tls_specifier(src, tokens, q)
                || (tokens.kinds[q] == TokKind::Ident
                    && matches!(tokens.text(src, q), "__extension__" | "register" | "auto"))
            {
                q += 1;
                continue;
            }
            break;
        }

        if q < rbrace_tok && tokens.kinds[q] == TokKind::KwEnum
            && enum_head_has_inline_body(src, tokens, dyck, q, rbrace_tok)
        {
            let (ety, after_b) = parse_enum_def(src, tokens, dyck, q, &mut local_types)?;
            let semi = find_top_semi(tokens, dyck, after_b, rbrace_tok, inner_d)?;
            if after_b < semi {
                let commas: Vec<usize> = (after_b..semi)
                    .filter(|&k| dyck.depth[k] == inner_d && tokens.kinds[k] == TokKind::Comma)
                    .collect();
                let mut seg_s = after_b;
                for ci in 0..=commas.len() {
                    let seg_e = commas.get(ci).copied().unwrap_or(semi);
                    let lhs_e = (seg_s..seg_e)
                        .find(|&k| dyck.depth[k] == inner_d && tokens.kinds[k] == TokKind::Assign)
                        .unwrap_or(seg_e);
                    let (vname, vty, _) = parse_sub_declarator_ext(
                        src, tokens, dyck, seg_s, lhs_e, ety, &mut local_types,
                    )?;
                    stmt_locals.insert(vname.clone(), vty);
                    local_types.value_sym_types.insert(vname, vty);
                    seg_s = seg_e + 1;
                }
            }
            last_ty = HirTypeTable::VOID;
            cur = semi + 1;
            continue;
        }

        if q < rbrace_tok
            && matches!(tokens.kinds[q], TokKind::KwStruct | TokKind::KwUnion)
            && let Some((tag_opt, ob, agg_attrs, after_agg)) =
                try_match_agg_inline_def(src, tokens, dyck, q, rbrace_tok, Some(&local_types))?
        {
            let is_u = tokens.kinds[q] == TokKind::KwUnion;
            let tag = tag_opt.unwrap_or_else(|| {
                let id = anon_counter;
                anon_counter += 1;
                format!("__se_anon_{id}")
            });
            if is_u {
                local_types.ensure_incomplete_union(tag.clone());
            } else {
                local_types.ensure_incomplete_struct(tag.clone());
            }
            let mut mems = parse_aggregate_members(
                src,
                tokens,
                dyck,
                ob,
                &mut local_types,
                &empty_subst,
                &mut anon_counter,
                &seq,
            )?;
            prepend_agg_layout_attrs(&agg_attrs, &mut mems);
            let agg_tid = if is_u {
                local_types.register_union_with_members(tag, mems)
            } else {
                local_types.register_struct_with_members(tag, mems, &seq)
            };
            let semi = find_top_semi(tokens, dyck, after_agg, rbrace_tok, inner_d)?;
            if after_agg < semi {
                let commas: Vec<usize> = (after_agg..semi)
                    .filter(|&k| dyck.depth[k] == inner_d && tokens.kinds[k] == TokKind::Comma)
                    .collect();
                let mut seg_s = after_agg;
                for ci in 0..=commas.len() {
                    let seg_e = commas.get(ci).copied().unwrap_or(semi);
                    let lhs_e = (seg_s..seg_e)
                        .find(|&k| dyck.depth[k] == inner_d && tokens.kinds[k] == TokKind::Assign)
                        .unwrap_or(seg_e);
                    let (vname, vty, _) = parse_sub_declarator_ext(
                        src, tokens, dyck, seg_s, lhs_e, agg_tid, &mut local_types,
                    )?;
                    stmt_locals.insert(vname.clone(), vty);
                    local_types.value_sym_types.insert(vname, vty);
                    seg_s = seg_e + 1;
                }
            }
            last_ty = HirTypeTable::VOID;
            cur = semi + 1;
            continue;
        }

        let semi = find_top_semi(tokens, dyck, cur, rbrace_tok, inner_d)?;

        // Try local variable declaration `T a [= init], *b [= init];`
        let mut decl_s = cur;
        let mut force_decl = false;
        let mut first_const = None;
        while decl_s < semi {
            if let Some(after) = crate::simd::is_gnu_attribute_at(src, tokens, dyck, decl_s)
                .or_else(|| crate::simd::is_bracket_attribute_at(tokens, dyck, decl_s))
                .or_else(|| crate::simd::is_c11_alignas_at(src, tokens, dyck, decl_s))
            {
                force_decl = true;
                decl_s = after;
                continue;
            }
            match tokens.kinds[decl_s] {
                TokKind::KwStatic | TokKind::KwExtern => {
                    force_decl = true;
                    decl_s += 1;
                }
                TokKind::Ident
                    if is_tls_specifier(src, tokens, decl_s)
                        || matches!(tokens.text(src, decl_s), "__extension__" | "register" | "auto") =>
                {
                    if tokens.text(src, decl_s) != "__extension__" {
                        force_decl = true;
                    }
                    decl_s += 1;
                }
                TokKind::KwConst => {
                    if first_const.is_none() {
                        first_const = Some(decl_s);
                    }
                    decl_s += 1;
                }
                TokKind::KwVolatile => decl_s += 1,
                _ => break,
            }
        }
        if let Some(fc) = first_const {
            decl_s = fc;
        }

        let shadowed_expr = !force_decl
            && decl_s < semi
            && tokens.kinds[decl_s] == TokKind::Ident
            && {
                let lead = tokens.text(src, decl_s);
                let is_td = local_types.typedefs.contains_key(lead)
                    || is_builtin_c99_typedef(lead)
                    || lead == "dim3"
                    || matches!(lead, "typeof" | "__typeof" | "__typeof__");
                (!is_td
                    && (stmt_locals.contains_key(lead)
                        || local_types.value_sym_types.contains_key(lead)
                        || sym_ty(lead).is_some()
                        || local_types.enum_consts.contains_key(lead)))
                    || (is_td && stmt_locals.contains_key(lead))
            };

        if !shadowed_expr && decl_s + 1 < semi {
            // Block-scope `[extern] Ret fn(Params...);` function prototype declaration!
            if tokens.kinds[semi - 1] == TokKind::RParen {
                let open_p = dyck.match_idx[semi - 1] as usize;
                if open_p >= decl_s + 2 && tokens.kinds[open_p - 1] == TokKind::Ident {
                    let name_tok = open_p - 1;
                    let known = local_types.known_type_names();
                    if let Some(rspec) =
                        try_parse_type_slice(src, tokens, decl_s, name_tok, &known)
                        && crate::hir::parse_param_list(
                            src,
                            tokens,
                            dyck,
                            open_p,
                            &mut local_types,
                            &empty_subst,
                        )
                        .is_ok()
                    {
                        let rty = local_types.resolve_parsed_type(&rspec, &empty_subst)?;
                        let fn_name = tokens.text(src, name_tok).to_string();
                        local_types.func_ret_types.insert(fn_name, rty);
                        last_ty = HirTypeTable::VOID;
                        cur = semi + 1;
                        continue;
                    }
                }
            }

            let commas: Vec<usize> = (decl_s..semi)
                .filter(|&k| dyck.depth[k] == inner_d && tokens.kinds[k] == TokKind::Comma)
                .collect();
            let first_seg_end = commas.first().copied().unwrap_or(semi);
            let first_eq = (decl_s..first_seg_end)
                .find(|&k| dyck.depth[k] == inner_d && tokens.kinds[k] == TokKind::Assign);
            let first_lhs_end = first_eq.unwrap_or(first_seg_end);
            // Make any outer `sym_ty` symbols visible to `typeof(...)` inside the declarator!
            let storage = GlobalStorage::parse(src, tokens, dyck, cur, first_lhs_end, true)?;
            if let Ok(Some(mut first_decl)) = parse_object_declarator(
                src,
                tokens,
                dyck,
                decl_s,
                first_lhs_end,
                &mut local_types,
                &empty_subst,
                storage.is_tls,
            ) {
                if let Some(elem_ty) = first_decl.unsized_array_elem {
                    let len = if let Some(eq) = first_eq {
                        deduce_unsized_array_bound(
                            src,
                            tokens,
                            dyck,
                            eq + 1,
                            first_seg_end,
                            elem_ty,
                            &local_types,
                        )
                        .unwrap_or(1)
                    } else {
                        1
                    };
                    first_decl.ty = local_types.intern_array(elem_ty, len);
                }
                stmt_locals.insert(first_decl.name.clone(), first_decl.ty);
                local_types
                    .value_sym_types
                    .insert(first_decl.name, first_decl.ty);

                if !commas.is_empty() {
                    let mut base_end = first_lhs_end;
                    while base_end > decl_s && tokens.kinds[base_end - 1] == TokKind::RBracket {
                        base_end = dyck.match_idx[base_end - 1] as usize;
                    }
                    if base_end > decl_s && tokens.kinds[base_end - 1] == TokKind::Ident {
                        base_end -= 1;
                    }
                    while base_end > decl_s
                        && matches!(
                            tokens.kinds[base_end - 1],
                            TokKind::Star | TokKind::KwConst | TokKind::KwVolatile
                        )
                    {
                        base_end -= 1;
                    }
                    while base_end < first_lhs_end
                        && matches!(tokens.kinds[base_end], TokKind::KwConst | TokKind::KwVolatile)
                    {
                        base_end += 1;
                    }
                    let known = local_types.known_type_names();
                    if let Some(bspec) =
                        global_base_spec(src, tokens, dyck, decl_s, base_end, &known)
                        && let Ok(base_ty) = local_types.resolve_parsed_type(&bspec, &empty_subst)
                    {
                        for (ci, &cpos) in commas.iter().enumerate() {
                            let seg_s = cpos + 1;
                            let seg_e = commas.get(ci + 1).copied().unwrap_or(semi);
                            let sub_eq = (seg_s..seg_e).find(|&k| {
                                dyck.depth[k] == inner_d && tokens.kinds[k] == TokKind::Assign
                            });
                            let sub_lhs = sub_eq.unwrap_or(seg_e);
                            if let Ok((sname, mut sty, unsized_opt)) = parse_sub_declarator_ext(
                                src,
                                tokens,
                                dyck,
                                seg_s,
                                sub_lhs,
                                base_ty,
                                &mut local_types,
                            ) {
                                if let Some(elem_ty) = unsized_opt {
                                    let len = if let Some(eq) = sub_eq {
                                        deduce_unsized_array_bound(
                                            src,
                                            tokens,
                                            dyck,
                                            eq + 1,
                                            seg_e,
                                            elem_ty,
                                            &local_types,
                                        )
                                        .unwrap_or(1)
                                    } else {
                                        1
                                    };
                                    sty = local_types.intern_array(elem_ty, len);
                                }
                                stmt_locals.insert(sname.clone(), sty);
                                local_types.value_sym_types.insert(sname, sty);
                            }
                        }
                    }
                }
                last_ty = HirTypeTable::VOID;
                cur = semi + 1;
                continue;
            }
        }

        // Expression statement! Only the final expression statement determines the `({ ... })` type.
        let is_trailing_expr = ((semi + 1)..rbrace_tok).all(|k| tokens.kinds[k] == TokKind::Semi);
        if is_trailing_expr {
            let known: Vec<String> = local_types
                .known_type_names()
                .into_iter()
                .filter(|nm| !stmt_locals.contains_key(nm))
                .collect();
            let sub_tree =
                parse_expr_ansv(src, tokens, dyck, cur, semi, &known, &[], &seq)?;
            let raw_ty = {
                let locals_ref = &stmt_locals;
                let combined_sym = |nm: &str| -> Option<TypeId> {
                    locals_ref.get(nm).copied().or_else(|| sym_ty(nm))
                };
                infer_const_sizeof_expr_type(
                    src,
                    tokens,
                    dyck,
                    &sub_tree,
                    sub_tree.root,
                    &mut local_types,
                    &combined_sym,
                )?
            };
            // In GNU C, the result of `({ ...; expr; })` is an rvalue: arrays decay to pointers,
            // while narrow scalars (`char`, `short`) keep their unpromoted type (`sizeof(({ char c = 1; c; })) == 1`)!
            let decayed = match *local_types.get(raw_ty) {
                HirType::Array { elem, .. } => local_types.intern_ptr(elem),
                _ => raw_ty,
            };
            last_ty = decayed;
        } else {
            last_ty = HirTypeTable::VOID;
        }
        cur = semi + 1;
    }

    import_type_from_table(types, &local_types, last_ty)
}

/// Infer the C type of an unevaluated `sizeof(expr)` / `__alignof__(expr)` operand inside a
/// compile-time constant expression (e.g. `sizeof(kWords) / sizeof(kWords[0])`, `sizeof(*ptr)`).
pub(crate) fn infer_const_sizeof_expr_type(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    tree: &ExprCartesianTree,
    node: u32,
    types: &mut HirTypeTable,
    sym_ty: SymTypeResolver<'_>,
) -> Result<TypeId, String> {
    if node == NO_EXPR {
        return Err("missing operand in `sizeof`".to_string());
    }
    let decay = |t: TypeId, tbl: &mut HirTypeTable| -> TypeId {
        match *tbl.get(t) {
            HirType::Array { elem, .. } => tbl.intern_ptr(elem),
            _ => t,
        }
    };
    match &tree.kinds[node as usize] {
        ExprNodeKind::StringLit(s) => {
            let cty = types.plain_char();
            let len = (string_literal_bytes(s).len() + 1) as u32;
            Ok(types.intern_array(cty, len))
        }
        ExprNodeKind::WideStringLit { unit_bytes, bytes } => {
            let ety = if *unit_bytes == 4 {
                HirTypeTable::I32
            } else {
                HirTypeTable::U16
            };
            let len = (bytes.len() / (*unit_bytes as usize) + 1) as u32;
            Ok(types.intern_array(ety, len))
        }
        ExprNodeKind::IntLit(IntLitVal {
            bits,
            is_unsigned,
            is_long,
            is_char,
        }) => {
            if *is_char {
                Ok(HirTypeTable::I32)
            } else if *is_unsigned && *is_long {
                Ok(HirTypeTable::U64)
            } else if *is_unsigned {
                Ok(if *bits > u32::MAX as u64 {
                    HirTypeTable::U64
                } else {
                    HirTypeTable::U32
                })
            } else if *is_long {
                Ok(HirTypeTable::I64)
            } else {
                Ok(HirTypeTable::I32)
            }
        }
        ExprNodeKind::FloatLit(_) => Ok(HirTypeTable::F32),
        ExprNodeKind::DoubleLit(_) => Ok(HirTypeTable::F64),
        ExprNodeKind::Imaginary(v) => {
            use crate::expr_ansv::ImaginaryLit;
            let elem = match v {
                ImaginaryLit::Float(_) => HirTypeTable::F32,
                ImaginaryLit::Double(_) => HirTypeTable::F64,
                ImaginaryLit::Long(_) => types.long_double_ty(),
            };
            Ok(types.complex_of(elem).unwrap())
        }
        ExprNodeKind::LongDoubleLit(_) => Ok(types.long_double_ty()),
        ExprNodeKind::Ident(name) => {
            if let Some(t) = sym_ty(name).or_else(|| types.value_sym_types.get(name).copied()) {
                return Ok(t);
            }
            if let Some(&ety) = types.enum_const_types.get(name) {
                return Ok(ety);
            }
            if types.enum_consts.contains_key(name) || name == "true" || name == "false" {
                return Ok(HirTypeTable::I32);
            }
            if name == "NULL" {
                return Ok(types.intern_ptr(HirTypeTable::VOID));
            }
            if matches!(name.as_str(), "__func__" | "__FUNCTION__" | "__PRETTY_FUNCTION__") {
                return Err(format!("`sizeof({name})` depends on enclosing function name"));
            }
            Err(format!("unknown identifier `{name}` in constant `sizeof`"))
        }
        ExprNodeKind::SizeofType(_)
        | ExprNodeKind::AlignofType(_)
        | ExprNodeKind::Offsetof { .. } => Ok(HirTypeTable::U64),
        ExprNodeKind::Cast(spec)
        | ExprNodeKind::CompoundLit { ty: spec, .. }
        | ExprNodeKind::VaArg { ty: spec, .. } => {
            types.resolve_parsed_type(spec, &FxHashMap::default())
        }
        ExprNodeKind::StmtExpr { lbrace_tok } => {
            infer_stmt_expr_type_unevaluated(src, tokens, dyck, *lbrace_tok, types, sym_ty)
        }
        ExprNodeKind::Generic { ctrl_range, assocs } => {
            let known = types.known_type_names();
            let seq = SequentialBackend;
            let ctrl_tree = parse_expr_ansv(
                src,
                tokens,
                dyck,
                ctrl_range.0,
                ctrl_range.1,
                &known,
                &[],
                &seq,
            )?;
            let ctrl_raw = infer_const_sizeof_expr_type(
                src,
                tokens,
                dyck,
                &ctrl_tree,
                ctrl_tree.root,
                types,
                sym_ty,
            )?;
            let ctrl_ty = decay(ctrl_raw, types);
            let empty_subst = FxHashMap::default();
            let mut chosen_range: Option<(usize, usize)> = None;
            let mut default_range: Option<(usize, usize)> = None;
            for GenericAssoc {
                ty: assoc_spec,
                expr_range,
                ..
            } in assocs
            {
                if let Some(spec) = assoc_spec {
                    if let Ok(aty) = types.resolve_parsed_type(spec, &empty_subst)
                        && aty == ctrl_ty
                        && chosen_range.is_none()
                    {
                        chosen_range = Some(*expr_range);
                    }
                } else {
                    default_range = Some(*expr_range);
                }
            }
            let arm_range = chosen_range
                .or(default_range)
                .ok_or_else(|| "no matching association in `_Generic` inside `sizeof`".to_string())?;
            let arm_known = types.known_type_names();
            let arm_tree = parse_expr_ansv(
                src,
                tokens,
                dyck,
                arm_range.0,
                arm_range.1,
                &arm_known,
                &[],
                &seq,
            )?;
            infer_const_sizeof_expr_type(
                src,
                tokens,
                dyck,
                &arm_tree,
                arm_tree.root,
                types,
                sym_ty,
            )
        }
        ExprNodeKind::Comma => {
            let r = infer_const_sizeof_expr_type(
                src,
                tokens,
                dyck,
                tree,
                tree.right[node as usize],
                types,
                sym_ty,
            )?;
            Ok(decay(r, types))
        }
        ExprNodeKind::Index => {
            let lt = infer_const_sizeof_expr_type(
                src,
                tokens,
                dyck,
                tree,
                tree.left[node as usize],
                types,
                sym_ty,
            )?;
            match *types.get(lt) {
                HirType::Array { elem, .. }
                | HirType::Ptr(elem)
                | HirType::Vector { elem, .. } => Ok(elem),
                _ => {
                    let rt = infer_const_sizeof_expr_type(
                        src,
                        tokens,
                        dyck,
                        tree,
                        tree.right[node as usize],
                        types,
                        sym_ty,
                    )?;
                    match *types.get(rt) {
                        HirType::Array { elem, .. } | HirType::Ptr(elem) => Ok(elem),
                        _ => Err("subscripted value in `sizeof` is not an array or pointer".to_string()),
                    }
                }
            }
        }
        ExprNodeKind::Binary(op @ (BinExprOp::Dot | BinExprOp::Arrow)) => {
            let lt = infer_const_sizeof_expr_type(
                src,
                tokens,
                dyck,
                tree,
                tree.left[node as usize],
                types,
                sym_ty,
            )?;
            let ExprNodeKind::Ident(fname) = &tree.kinds[tree.right[node as usize] as usize] else {
                return Err("expected member name in `sizeof`".to_string());
            };
            let agg_ty = if *op == BinExprOp::Arrow {
                match *types.get(lt) {
                    HirType::Ptr(inner) | HirType::Array { elem: inner, .. } => inner,
                    _ => return Err("`->` base in `sizeof` is not a pointer".to_string()),
                }
            } else {
                lt
            };
            let HirType::Struct(sid) = *types.get(agg_ty) else {
                return Err("member access base in `sizeof` is not a struct/union".to_string());
            };
            // A bit-field has a value type in e.g. typeof(p->capacity - p->length),
            // even though the field itself has neither an address nor a sizeof.
            match resolve_struct_designator_step(types, sid, 0, fname)?.1 {
                ConstInitPlace::Typed { ty, .. } => Ok(ty),
                ConstInitPlace::Bitfield { sid, bf_idx, .. } => {
                    let parent = tree.parent[node as usize];
                    if parent == NO_EXPR
                        || matches!(
                            tree.kinds[parent as usize],
                            ExprNodeKind::Unary(
                                UnaryExprOp::AddrOf
                                    | UnaryExprOp::SizeofExpr
                                    | UnaryExprOp::AlignofExpr
                            )
                        )
                    {
                        return Err(format!(
                            "cannot apply type or address query to bit-field `{fname}`"
                        ));
                    }
                    Ok(types.structs[sid.0 as usize].bitfields[bf_idx].expr_type())
                }
            }
        }
        ExprNodeKind::PostfixIncDec { .. } => {
            let lt = infer_const_sizeof_expr_type(
                src,
                tokens,
                dyck,
                tree,
                tree.left[node as usize],
                types,
                sym_ty,
            )?;
            Ok(decay(lt, types))
        }
        ExprNodeKind::Unary(uop) => {
            let rhs = tree.right[node as usize];
            match uop {
                UnaryExprOp::SizeofExpr | UnaryExprOp::AlignofExpr => Ok(HirTypeTable::U64),
                UnaryExprOp::LogNot => Ok(HirTypeTable::I32),
                UnaryExprOp::AddrOf => {
                    let inner = infer_const_sizeof_expr_type(
                        src, tokens, dyck, tree, rhs, types, sym_ty,
                    )?;
                    Ok(types.intern_ptr(inner))
                }
                UnaryExprOp::Deref => {
                    let inner = infer_const_sizeof_expr_type(
                        src, tokens, dyck, tree, rhs, types, sym_ty,
                    )?;
                    match *types.get(inner) {
                        HirType::Ptr(e) | HirType::Array { elem: e, .. } => Ok(e),
                        _ => Err("dereference of non-pointer in `sizeof`".to_string()),
                    }
                }
                UnaryExprOp::Real | UnaryExprOp::Imag => {
                    let ty =
                        infer_const_sizeof_expr_type(src, tokens, dyck, tree, rhs, types, sym_ty)?;
                    Ok(types.complex_elem(ty).unwrap_or(ty))
                }
                UnaryExprOp::Plus | UnaryExprOp::Neg | UnaryExprOp::BitNot => {
                    let inner = infer_const_sizeof_expr_type(
                        src, tokens, dyck, tree, rhs, types, sym_ty,
                    )?;
                    let d = decay(inner, types);
                    Ok(if types.is_float(d) || matches!(types.get(d), HirType::Vector { .. }) {
                        d
                    } else {
                        promote_c99_integer(d)
                    })
                }
                UnaryExprOp::PreInc | UnaryExprOp::PreDec => {
                    let inner = infer_const_sizeof_expr_type(
                        src, tokens, dyck, tree, rhs, types, sym_ty,
                    )?;
                    Ok(decay(inner, types))
                }
            }
        }
        ExprNodeKind::TernaryCond => {
            let colon = tree.right[node as usize];
            let lt_raw = infer_const_sizeof_expr_type(
                src,
                tokens,
                dyck,
                tree,
                tree.left[colon as usize],
                types,
                sym_ty,
            )?;
            let rt_raw = infer_const_sizeof_expr_type(
                src,
                tokens,
                dyck,
                tree,
                tree.right[colon as usize],
                types,
                sym_ty,
            )?;
            let lt = decay(lt_raw, types);
            let rt = decay(rt_raw, types);
            if types.complex_elem(lt).is_some() || types.complex_elem(rt).is_some() {
                types.complex_common(lt, rt)
            } else if lt == rt {
                Ok(lt)
            } else if matches!(types.get(lt), HirType::Ptr(_) | HirType::FnPtr(_)) {
                Ok(lt)
            } else if matches!(types.get(rt), HirType::Ptr(_) | HirType::FnPtr(_)) {
                Ok(rt)
            } else {
                Ok(usual_arithmetic_type(lt, rt))
            }
        }
        ExprNodeKind::Binary(bop) => {
            if matches!(bop, BinExprOp::LogAnd | BinExprOp::LogOr) {
                return Ok(HirTypeTable::I32);
            }
            if matches!(
                bop,
                BinExprOp::Eq
                    | BinExprOp::Ne
                    | BinExprOp::Lt
                    | BinExprOp::Le
                    | BinExprOp::Gt
                    | BinExprOp::Ge
            ) {
                for child in [tree.left[node as usize], tree.right[node as usize]] {
                    let ty = infer_const_sizeof_expr_type(
                        src, tokens, dyck, tree, child, types, sym_ty,
                    )?;
                    if types.complex_elem(ty).is_some()
                        && !matches!(bop, BinExprOp::Eq | BinExprOp::Ne)
                    {
                        return Err(format!("invalid operator `{bop:?}` on _Complex operands"));
                    }
                    if let HirType::Vector { lanes, .. } = *types.get(ty)
                        && !types.is_long_double(ty)
                        && let Some(kind) = crate::simd::simd_lane_kind(ty, types)
                    {
                        let elem = crate::simd::elem_type_id(kind.mask_lane_kind());
                        return Ok(types.intern_vector(elem, lanes));
                    }
                }
                return Ok(HirTypeTable::I32);
            }
            let lt_raw = infer_const_sizeof_expr_type(
                src,
                tokens,
                dyck,
                tree,
                tree.left[node as usize],
                types,
                sym_ty,
            )?;
            let lt = decay(lt_raw, types);
            if matches!(
                bop,
                BinExprOp::Assign
                    | BinExprOp::AddAssign
                    | BinExprOp::SubAssign
                    | BinExprOp::MulAssign
                    | BinExprOp::DivAssign
                    | BinExprOp::RemAssign
                    | BinExprOp::BitAndAssign
                    | BinExprOp::BitOrAssign
                    | BinExprOp::BitXorAssign
                    | BinExprOp::ShlAssign
                    | BinExprOp::ShrAssign
            ) {
                return Ok(lt);
            }
            if matches!(bop, BinExprOp::Shl | BinExprOp::Shr) {
                if matches!(types.get(lt), HirType::Vector { .. }) {
                    return Ok(lt);
                }
                return Ok(promote_c99_integer(lt));
            }
            let rt_raw = infer_const_sizeof_expr_type(
                src,
                tokens,
                dyck,
                tree,
                tree.right[node as usize],
                types,
                sym_ty,
            )?;
            let rt = decay(rt_raw, types);
            if types.complex_elem(lt).is_some() || types.complex_elem(rt).is_some() {
                return types.complex_common(lt, rt);
            }
            if matches!(types.get(lt), HirType::Vector { .. }) {
                return Ok(lt);
            }
            if matches!(types.get(rt), HirType::Vector { .. }) {
                return Ok(rt);
            }
            let lp = matches!(types.get(lt), HirType::Ptr(_));
            let rp = matches!(types.get(rt), HirType::Ptr(_));
            match (bop, lp, rp) {
                (BinExprOp::Add | BinExprOp::Sub, true, false) => Ok(lt),
                (BinExprOp::Add, false, true) => Ok(rt),
                (BinExprOp::Sub, true, true) => Ok(HirTypeTable::I64),
                _ => Ok(usual_arithmetic_type(lt, rt)),
            }
        }
        ExprNodeKind::Call => {
            let callee = tree.left[node as usize];
            if let ExprNodeKind::Ident(fname) = &tree.kinds[callee as usize] {
                if let Some(suffix) = fname.strip_prefix("__gpucc_v128_") {
                    if let Some(kind) = suffix
                        .strip_prefix("splat_")
                        .or_else(|| suffix.strip_prefix("loadu_"))
                    {
                        return crate::simd::builtin_vector_type(kind, types);
                    }
                    if matches!(suffix, "get_lane" | "set_lane" | "ext_bytes")
                        && let Some(&arg) = tree.collect_call_args(node).first()
                    {
                        let ty = infer_const_sizeof_expr_type(
                            src, tokens, dyck, tree, arg, types, sym_ty,
                        )?;
                        if let HirType::Vector { elem, .. } = *types.get(ty) {
                            return Ok(if suffix == "get_lane" { elem } else { ty });
                        }
                    }
                }
                if fname == "__builtin_tgmath"
                    && let Some((name, arg)) = complex_tgmath(tree, &tree.collect_call_args(node))
                {
                    let operand =
                        infer_const_sizeof_expr_type(src, tokens, dyck, tree, arg, types, sym_ty)?;
                    let ty = complex_tgmath_type(types, operand);
                    return Ok(if name == "conj" {
                        ty
                    } else {
                        types.complex_elem(ty).unwrap()
                    });
                }
                if fname == "__builtin_complex" {
                    let args = tree.collect_call_args(node);
                    let &[re, im] = args.as_slice() else {
                        return Err("__builtin_complex expects two arguments".into());
                    };
                    let a =
                        infer_const_sizeof_expr_type(src, tokens, dyck, tree, re, types, sym_ty)?;
                    let b =
                        infer_const_sizeof_expr_type(src, tokens, dyck, tree, im, types, sym_ty)?;
                    return types.complex_of(a).filter(|_| a == b).ok_or_else(|| {
                        "__builtin_complex requires matching real floating-point arguments".into()
                    });
                }
                if let Some((fun, ty)) = complex_builtin(fname, types) {
                    return Ok(if fun == "conj" {
                        ty
                    } else {
                        types.complex_elem(ty).unwrap()
                    });
                }
                if fname == "__builtin_types_compatible_p" {
                    return Ok(HirTypeTable::I32);
                }
                if matches!(
                    fname.as_str(),
                    "__builtin_frame_address" | "__builtin_return_address"
                ) {
                    return Ok(types.intern_ptr(HirTypeTable::VOID));
                }
                if fname == "__builtin_choose_expr" {
                    let args = tree.collect_call_args(node);
                    if args.len() == 3 {
                        let cond =
                            eval_const_node(src, tokens, dyck, tree, args[0], types, sym_ty)?
                                .truthy();
                        let chosen = if cond { args[1] } else { args[2] };
                        return infer_const_sizeof_expr_type(
                            src, tokens, dyck, tree, chosen, types, sym_ty,
                        );
                    }
                }
                if let Some(&rty) = types.func_ret_types.get(fname) {
                    return Ok(rty);
                }
                match fname.as_str() {
                    "__builtin_bswap16" => return Ok(HirTypeTable::U16),
                    "__builtin_bswap32" => return Ok(HirTypeTable::U32),
                    "__builtin_bswap64" => return Ok(HirTypeTable::U64),
                    "__builtin_expect" | "__builtin_expect_with_probability" => {
                        return Ok(HirTypeTable::I64);
                    }
                    "__builtin_assume_aligned" => {
                        return Ok(types.intern_ptr(HirTypeTable::VOID));
                    }
                    "__builtin_assume" => return Ok(HirTypeTable::VOID),
                    s if s.starts_with("__builtin_clz")
                        || s.starts_with("__builtin_ctz")
                        || s.starts_with("__builtin_popcount")
                        || s.starts_with("__builtin_ffs")
                        || s == "__builtin_constant_p" =>
                    {
                        return Ok(HirTypeTable::I32);
                    }
                    _ => {}
                }
            }
            if let Ok(cty) =
                infer_const_sizeof_expr_type(src, tokens, dyck, tree, callee, types, sym_ty)
            {
                match *types.get(cty) {
                    HirType::FnPtr(sig_id) => return Ok(types.fn_sigs[sig_id as usize].ret),
                    HirType::Ptr(inner) => {
                        if let HirType::FnPtr(sig_id) = *types.get(inner) {
                            return Ok(types.fn_sigs[sig_id as usize].ret);
                        }
                    }
                    _ => {}
                }
            }
            Err("cannot infer return type of undeclared call inside constant `sizeof`".to_string())
        }
        other => Err(format!("unsupported operand `{other:?}` in constant `sizeof`")),
    }
}

/// Infer the C type of `typeof(expr)` / `__typeof__(expr)` from its raw expression source text.
pub fn infer_typeof_expr_src(expr_src: &str, types: &mut HirTypeTable) -> Result<TypeId, String> {
    let seq = SequentialBackend;
    let mut etoks = crate::lexer::lex_source(expr_src, &seq);
    prepare_type_queries(expr_src, &mut etoks);
    let edyck = crate::dyck::analyze_delimiters(&etoks, &seq)
        .map_err(|e| format!("delimiter error in `typeof({expr_src})`: {e:?}"))?;
    crate::lexer::demote_non_template_cxx_keywords(&mut etoks, &edyck);
    let known = types.known_type_names();
    let tree = parse_expr_ansv(
        expr_src,
        &etoks,
        &edyck,
        0,
        etoks.len(),
        &known,
        &[],
        &seq,
    )?;
    check_complex_ordering(expr_src, &etoks, &edyck, &tree, types, &|_| None)?;
    let raw =
        infer_const_sizeof_expr_type(expr_src, &etoks, &edyck, &tree, tree.root, types, &|_| None)?;
    Ok(raw)
}

/// Convert an arithmetic constant to the scalar type `tid` (C99 §6.3.1: integer conversions wrap or
/// sign/zero-extend, float -> integer truncates toward zero, `_Bool` tests `!= 0`).
fn const_cast_to(inner: ConstVal, tid: TypeId, types: &HirTypeTable) -> Result<ConstVal, String> {
    // Float -> unsigned must go through the unsigned range (`(unsigned long)1.8e19`).
    let as_int = |v: &ConstVal, unsigned_64: bool| -> Result<i64, String> {
        match v {
            ConstVal::F32(f) if unsigned_64 => Ok((*f as u64) as i64),
            ConstVal::F64(d) if unsigned_64 => Ok((*d as u64) as i64),
            other => other.as_i64(),
        }
    };
    if let Some(elem) = types.complex_elem(tid)
        && !types.is_long_double(elem)
    {
        return Ok(ConstVal::pair(elem, inner.as_f64()?, inner.imaginary()));
    }
    match types.get(tid) {
        HirType::F64 => Ok(ConstVal::F64(inner.as_f64()?)),
        HirType::F32 => Ok(ConstVal::F32(inner.as_f64()? as f32)),
        HirType::Bool => Ok(ConstVal::int32(i64::from(inner.truthy()))),
        HirType::I8 => Ok(ConstVal::int32((as_int(&inner, false)? as i8) as i64)),
        HirType::U8 => Ok(ConstVal::int32((as_int(&inner, false)? as u8) as i64)),
        HirType::I16 => Ok(ConstVal::int32((as_int(&inner, false)? as i16) as i64)),
        HirType::U16 => Ok(ConstVal::int32((as_int(&inner, false)? as u16) as i64)),
        HirType::I32 => Ok(ConstVal::int(as_int(&inner, false)?, false, false)),
        HirType::U32 => Ok(ConstVal::int(as_int(&inner, false)?, true, false)),
        HirType::I64 => match inner {
            ConstVal::SymAddr { .. } | ConstVal::StrAddr(_) | ConstVal::WideStrAddr { .. } => {
                Ok(inner)
            }
            other => Ok(ConstVal::int(as_int(&other, false)?, false, true)),
        },
        HirType::U64 | HirType::Ptr(_) | HirType::FnPtr(_) => {
            // A cast to `T *` makes later arithmetic step by `sizeof(T)` (`(char *)&g + 1`).
            let new_stride = match types.get(tid) {
                HirType::Ptr(pointee) => types.size_of(*pointee).max(1) as i64,
                _ => 1,
            };
            match inner {
                ConstVal::SymAddr { symbol, addend, .. } => Ok(ConstVal::SymAddr {
                    symbol,
                    addend,
                    stride: new_stride,
                }),
                ConstVal::StrAddr(_) | ConstVal::WideStrAddr { .. } => Ok(inner),
                other => Ok(ConstVal::int(as_int(&other, true)?, true, true)),
            }
        }
        HirType::Void | HirType::Array { .. } | HirType::Struct(_) | HirType::Vector { .. } => {
            Err("invalid cast target in constant expression".to_string())
        }
    }
}

/// C99 §6.3.1.8 usual arithmetic conversions for two integer constants on LP64:
/// returns `(is_unsigned, is_long)` of the common type.
fn const_common_int_type(ua: bool, la: bool, ub: bool, lb: bool) -> (bool, bool) {
    match (la, lb) {
        (true, true) | (false, false) => (ua || ub, la),
        // `long` vs `(unsigned) int`: `long` represents every `unsigned int`, so the `long` operand's
        // signedness wins.
        (true, false) => (ua, true),
        (false, true) => (ub, true),
    }
}

pub(crate) fn eval_const_node(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    tree: &ExprCartesianTree,
    node: u32,
    types: &HirTypeTable,
    sym_ty: SymTypeResolver<'_>,
) -> Result<ConstVal, String> {
    if node == NO_EXPR {
        return Err("missing operand in constant expression".to_string());
    }
    match &tree.kinds[node as usize] {
        ExprNodeKind::IntLit(IntLitVal {
            bits,
            is_unsigned,
            is_long,
            is_char,
        }) => {
            let v = if *is_char && types.char_is_unsigned {
                (*bits as u8) as i64
            } else {
                *bits as i64
            };
            Ok(ConstVal::int(v, *is_unsigned, *is_long))
        }
        ExprNodeKind::FloatLit(v) => Ok(ConstVal::F32(*v)),
        ExprNodeKind::DoubleLit(v) => Ok(ConstVal::F64(*v)),
        ExprNodeKind::Imaginary(lit) => {
            use crate::expr_ansv::ImaginaryLit;
            match *lit {
                ImaginaryLit::Float(v) => Ok(ConstVal::pair(HirTypeTable::F32, 0.0, v as f64)),
                ImaginaryLit::Double(v) => Ok(ConstVal::pair(HirTypeTable::F64, 0.0, v)),
                ImaginaryLit::Long(_) => Err("expected a long double _Complex initializer".into()),
            }
        }
        ExprNodeKind::LongDoubleLit(_) => Err(
            "unsupported: `long double` arithmetic in a constant expression (only a plain \
             `long double` literal may initialize a `long double` object)"
                .to_string(),
        ),
        ExprNodeKind::StringLit(s) => Ok(ConstVal::StrAddr(s.clone())),
        ExprNodeKind::WideStringLit { unit_bytes, bytes } => Ok(ConstVal::WideStrAddr {
            unit_bytes: *unit_bytes,
            bytes: bytes.clone(),
        }),
        ExprNodeKind::Ident(name) => {
            if let Some(mo) = match name.as_str() {
                "__ATOMIC_RELAXED" => Some(0),
                "__ATOMIC_CONSUME" => Some(1),
                "__ATOMIC_ACQUIRE" => Some(2),
                "__ATOMIC_RELEASE" => Some(3),
                "__ATOMIC_ACQ_REL" => Some(4),
                "__ATOMIC_SEQ_CST" => Some(5),
                _ => None,
            } {
                return Ok(ConstVal::int32(mo));
            }
            if let Some(&v) = types.enum_consts.get(name) {
                let ety = types
                    .enum_const_types
                    .get(name)
                    .copied()
                    .unwrap_or(HirTypeTable::I32);
                let is_u = types.is_unsigned(ety);
                let is_l = types.size_of(ety) == 8;
                Ok(ConstVal::int(v, is_u, is_l))
            } else if name == "true" {
                Ok(ConstVal::int32(1))
            } else if name == "false" || name == "NULL" {
                Ok(ConstVal::int32(0))
            } else {
                match sym_ty(name).map(|t| types.get(t).clone()) {
                    // A global ARRAY decays to the address of its first element.
                    Some(HirType::Array { elem, .. }) => Ok(ConstVal::SymAddr {
                        symbol: name.clone(),
                        addend: 0,
                        stride: types.size_of(elem).max(1) as i64,
                    }),
                    // The VALUE of another object is not a constant expression (C99 §6.6p7).
                    Some(_) => Err(format!(
                        "initializer element `{name}` is not a constant expression"
                    )),
                    // Function designator (or not-yet-declared symbol): decays to its address
                    // (`int (*fn)(int) = add;`).
                    None => Ok(ConstVal::SymAddr {
                        symbol: name.clone(),
                        addend: 0,
                        stride: 1,
                    }),
                }
            }
        }
        ExprNodeKind::SizeofType(spec) => {
            let mut tmp_types = types.clone();
            let tid = tmp_types.resolve_parsed_type(spec, &FxHashMap::default())?;
            let sz = if tid == HirTypeTable::VOID {
                1
            } else {
                tmp_types.size_of(tid) as i64
            };
            Ok(ConstVal::int(sz, true, true))
        }
        ExprNodeKind::AlignofType(spec) => {
            let mut tmp_types = types.clone();
            let tid = tmp_types.resolve_parsed_type(spec, &FxHashMap::default())?;
            let mut al = tmp_types.align_of(tid);
            if let ParsedTypeSpec::Named(nm) = spec
                && let Some(&td_al) = tmp_types.typedef_alignments.get(nm)
            {
                al = td_al;
            }
            Ok(ConstVal::int(al as i64, true, true))
        }
        ExprNodeKind::Offsetof {
            ty,
            designator_range: (ds, de),
        } => {
            let mut tmp_types = types.clone();
            let tid = tmp_types.resolve_parsed_type(ty, &FxHashMap::default())?;
            let off = eval_offsetof_designator(src, tokens, dyck, tid, *ds, *de, &tmp_types)?;
            Ok(ConstVal::int(off as i64, true, true))
        }
        ExprNodeKind::Cast(spec) => {
            let mut tmp_types = types.clone();
            let tid = tmp_types.resolve_parsed_type(spec, &FxHashMap::default())?;
            let inner = eval_const_node(
                src,
                tokens,
                dyck,
                tree,
                tree.right[node as usize],
                types,
                sym_ty,
            )?;
            const_cast_to(inner, tid, &tmp_types)
        }
        ExprNodeKind::Comma => {
            let _ = eval_const_node(
                src,
                tokens,
                dyck,
                tree,
                tree.left[node as usize],
                types,
                sym_ty,
            )?;
            eval_const_node(
                src,
                tokens,
                dyck,
                tree,
                tree.right[node as usize],
                types,
                sym_ty,
            )
        }
        ExprNodeKind::Call => {
            let callee = tree.left[node as usize];
            let args = tree.collect_call_args(node);
            if let ExprNodeKind::Ident(fname) = &tree.kinds[callee as usize] {
                if fname == "__builtin_complex" {
                    let ty = infer_const_sizeof_expr_type(
                        src,
                        tokens,
                        dyck,
                        tree,
                        node,
                        &mut types.clone(),
                        sym_ty,
                    )?;
                    let elem = types.complex_elem(ty).unwrap();
                    if types.is_long_double(elem) {
                        return Err("expected a long double _Complex initializer".into());
                    }
                    let eval =
                        |i| eval_const_node(src, tokens, dyck, tree, i, types, sym_ty)?.as_f64();
                    return Ok(ConstVal::pair(elem, eval(args[0])?, eval(args[1])?));
                }
                if let Some((fun, ty)) = complex_builtin(fname, types)
                    && args.len() == 1
                {
                    let elem = types.complex_elem(ty).unwrap();
                    let val = eval_const_node(src, tokens, dyck, tree, args[0], types, sym_ty)?;
                    return match fun {
                        "conj" => Ok(ConstVal::pair(elem, val.as_f64()?, -val.imaginary())),
                        "creal" => const_cast_to(val, elem, types),
                        _ => const_cast_to(ConstVal::F64(val.imaginary()), elem, types),
                    };
                }
                match fname.as_str() {
                    "__builtin_types_compatible_p" => {
                        let [a, b] = args.as_slice() else {
                            return Err(format!("{fname} expects two type names"));
                        };
                        let mut tmp = types.clone();
                        let mut resolve = |n: u32| {
                            let ExprNodeKind::SizeofType(spec) = &tree.kinds[n as usize] else {
                                return Err(format!("{fname} expects type names, not values"));
                            };
                            tmp.resolve_parsed_type(spec, &FxHashMap::default())
                        };
                        let (lhs, rhs) = (resolve(*a)?, resolve(*b)?);
                        let same = tmp.same_c_type(lhs, rhs);
                        return Ok(ConstVal::int32(i64::from(same)));
                    }
                    "__builtin_constant_p" if args.len() == 1 => {
                        let is_c = eval_const_node(
                            src, tokens, dyck, tree, args[0], types, sym_ty,
                        )
                        .is_ok();
                        return Ok(ConstVal::int32(i64::from(is_c)));
                    }
                    "__builtin_expect" if args.len() == 2 => {
                        return eval_const_node(
                            src, tokens, dyck, tree, args[0], types, sym_ty,
                        );
                    }
                    "__builtin_expect_with_probability" if args.len() == 3 => {
                        return eval_const_node(
                            src, tokens, dyck, tree, args[0], types, sym_ty,
                        );
                    }
                    "__builtin_choose_expr" if args.len() == 3 => {
                        let c = eval_const_node(
                            src, tokens, dyck, tree, args[0], types, sym_ty,
                        )?
                        .truthy();
                        let chosen = if c { args[1] } else { args[2] };
                        return eval_const_node(
                            src, tokens, dyck, tree, chosen, types, sym_ty,
                        );
                    }
                    "__builtin_ffs" if args.len() == 1 => {
                        let v = eval_const_node(src, tokens, dyck, tree, args[0], types, sym_ty)?
                            .as_i64()? as u32;
                        let r = if v == 0 { 0 } else { v.trailing_zeros() as i64 + 1 };
                        return Ok(ConstVal::int32(r));
                    }
                    "__builtin_ffsl" | "__builtin_ffsll" if args.len() == 1 => {
                        let v = eval_const_node(src, tokens, dyck, tree, args[0], types, sym_ty)?
                            .as_i64()? as u64;
                        let r = if v == 0 { 0 } else { v.trailing_zeros() as i64 + 1 };
                        return Ok(ConstVal::int32(r));
                    }
                    "__builtin_inf" | "__builtin_inff128" | "__builtin_infl" | "__builtin_huge_val" | "__builtin_huge_vall"
                        if args.is_empty() =>
                    {
                        return Ok(ConstVal::F64(f64::INFINITY));
                    }
                    "__builtin_inff" | "__builtin_huge_valf" if args.is_empty() => {
                        return Ok(ConstVal::F32(f32::INFINITY));
                    }
                    "__builtin_nan" | "__builtin_nanl" | "__builtin_nans" | "__builtin_nansl"
                        if args.len() == 1 =>
                    {
                        return Ok(ConstVal::F64(f64::NAN));
                    }
                    "__builtin_nanf" | "__builtin_nansf" if args.len() == 1 => {
                        return Ok(ConstVal::F32(f32::NAN));
                    }
                    "__builtin_assume_aligned" if args.len() == 2 || args.len() == 3 => {
                        let _ = eval_const_node(
                            src, tokens, dyck, tree, args[1], types, sym_ty,
                        )?;
                        if args.len() == 3 {
                            let _ = eval_const_node(
                                src, tokens, dyck, tree, args[2], types, sym_ty,
                            )?;
                        }
                        let inner = eval_const_node(
                            src, tokens, dyck, tree, args[0], types, sym_ty,
                        )?;
                        let vp = {
                            let mut tmp = types.clone();
                            tmp.intern_ptr(HirTypeTable::VOID)
                        };
                        return const_cast_to(inner, vp, types);
                    }
                    "__builtin_bswap16" if args.len() == 1 => {
                        let v = eval_const_node(src, tokens, dyck, tree, args[0], types, sym_ty)?
                            .as_i64()? as u16;
                        return Ok(ConstVal::int32(v.swap_bytes() as i64));
                    }
                    "__builtin_bswap32" if args.len() == 1 => {
                        let v = eval_const_node(src, tokens, dyck, tree, args[0], types, sym_ty)?
                            .as_i64()? as u32;
                        return Ok(ConstVal::int(v.swap_bytes() as i64, true, false));
                    }
                    "__builtin_bswap64" if args.len() == 1 => {
                        let v = eval_const_node(src, tokens, dyck, tree, args[0], types, sym_ty)?
                            .as_i64()? as u64;
                        return Ok(ConstVal::int(v.swap_bytes() as i64, true, true));
                    }
                    "__builtin_clz" if args.len() == 1 => {
                        let v = eval_const_node(src, tokens, dyck, tree, args[0], types, sym_ty)?
                            .as_i64()?;
                        return Ok(ConstVal::int32(BitIntrinsicKind::Clz32.eval_const(v)));
                    }
                    "__builtin_clzl" | "__builtin_clzll" if args.len() == 1 => {
                        let v = eval_const_node(src, tokens, dyck, tree, args[0], types, sym_ty)?
                            .as_i64()?;
                        return Ok(ConstVal::int32(BitIntrinsicKind::Clz64.eval_const(v)));
                    }
                    "__builtin_ctz" if args.len() == 1 => {
                        let v = eval_const_node(src, tokens, dyck, tree, args[0], types, sym_ty)?
                            .as_i64()?;
                        return Ok(ConstVal::int32(BitIntrinsicKind::Ctz32.eval_const(v)));
                    }
                    "__builtin_ctzl" | "__builtin_ctzll" if args.len() == 1 => {
                        let v = eval_const_node(src, tokens, dyck, tree, args[0], types, sym_ty)?
                            .as_i64()?;
                        return Ok(ConstVal::int32(BitIntrinsicKind::Ctz64.eval_const(v)));
                    }
                    "__builtin_popcount" if args.len() == 1 => {
                        let v = eval_const_node(src, tokens, dyck, tree, args[0], types, sym_ty)?
                            .as_i64()?;
                        return Ok(ConstVal::int32(BitIntrinsicKind::Popcnt32.eval_const(v)));
                    }
                    "__builtin_popcountl" | "__builtin_popcountll" if args.len() == 1 => {
                        let v = eval_const_node(src, tokens, dyck, tree, args[0], types, sym_ty)?
                            .as_i64()?;
                        return Ok(ConstVal::int32(BitIntrinsicKind::Popcnt64.eval_const(v)));
                    }
                    _ => {}
                }
            }
            Err("function call is not a compile-time constant expression".to_string())
        }
        ExprNodeKind::Unary(uop) => {
            let rhs = tree.right[node as usize];
            match uop {
                UnaryExprOp::AddrOf => {
                    if let Some(ExprNodeKind::Unary(UnaryExprOp::Deref)) =
                        tree.kinds.get(rhs as usize)
                    {
                        return eval_const_node(
                            src,
                            tokens,
                            dyck,
                            tree,
                            tree.right[rhs as usize],
                            types,
                            sym_ty,
                        );
                    }
                    let (_, address) =
                        const_lvalue_address(src, tokens, dyck, tree, rhs, types, sym_ty)?;
                    Ok(address)
                }
                // `*fn_name` designates the function itself, which decays right back to its address.
                UnaryExprOp::Deref => {
                    match eval_const_node(src, tokens, dyck, tree, rhs, types, sym_ty)? {
                        v @ ConstVal::SymAddr { .. } => Ok(v),
                        _ => Err("unsupported dereference in constant expression".to_string()),
                    }
                }
                UnaryExprOp::Real | UnaryExprOp::Imag => {
                    let value = eval_const_node(src, tokens, dyck, tree, rhs, types, sym_ty)?;
                    match value {
                        ConstVal::Complex { elem, re, im } => {
                            let n = if *uop == UnaryExprOp::Real { re } else { im };
                            const_cast_to(ConstVal::F64(n), elem, types)
                        }
                        _ if *uop == UnaryExprOp::Real => Ok(value),
                        ConstVal::F32(_) => Ok(ConstVal::F32(0.0)),
                        ConstVal::F64(_) => Ok(ConstVal::F64(0.0)),
                        _ => Ok(ConstVal::int32(0)),
                    }
                }
                UnaryExprOp::Plus => eval_const_node(src, tokens, dyck, tree, rhs, types, sym_ty),
                UnaryExprOp::Neg => {
                    match eval_const_node(src, tokens, dyck, tree, rhs, types, sym_ty)? {
                        ConstVal::Int {
                            bits,
                            is_unsigned,
                            is_long,
                        } => Ok(ConstVal::int(bits.wrapping_neg(), is_unsigned, is_long)),
                        ConstVal::F32(f) => Ok(ConstVal::F32(-f)),
                        ConstVal::Complex { elem, re, im } => Ok(ConstVal::pair(elem, -re, -im)),
                        ConstVal::F64(d) => Ok(ConstVal::F64(-d)),
                        ConstVal::SymAddr { .. }
                        | ConstVal::StrAddr(_)
                        | ConstVal::WideStrAddr { .. } => {
                            Err("cannot negate symbol address".to_string())
                        }
                    }
                }
                UnaryExprOp::BitNot => {
                    match eval_const_node(src, tokens, dyck, tree, rhs, types, sym_ty)? {
                        ConstVal::Int {
                            bits,
                            is_unsigned,
                            is_long,
                        } => Ok(ConstVal::int(!bits, is_unsigned, is_long)),
                        ConstVal::Complex { elem, re, im } => Ok(ConstVal::pair(elem, re, -im)),
                        _ => Err("invalid operand to `~` in constant expression".to_string()),
                    }
                }
                UnaryExprOp::LogNot => {
                    let v = eval_const_node(src, tokens, dyck, tree, rhs, types, sym_ty)?;
                    Ok(ConstVal::int32(i64::from(!v.truthy())))
                }
                UnaryExprOp::SizeofExpr | UnaryExprOp::AlignofExpr => {
                    // A function designator does not decay under sizeof (GNU C).
                    let by_address = matches!(
                        tree.kinds[rhs as usize],
                        ExprNodeKind::Unary(UnaryExprOp::AddrOf)
                    );
                    let designator = if by_address {
                        tree.right[rhs as usize]
                    } else {
                        rhs
                    };
                    if *uop == UnaryExprOp::SizeofExpr
                        && let Some(ExprNodeKind::Ident(name)) = tree.kinds.get(designator as usize)
                        && sym_ty(name).is_none()
                        && types.func_ret_types.contains_key(name)
                    {
                        return Ok(ConstVal::int(if by_address { 8 } else { 1 }, true, true));
                    }
                    let mut tmp_types = types.clone();
                    let ety = infer_const_sizeof_expr_type(
                        src, tokens, dyck, tree, rhs, &mut tmp_types, sym_ty,
                    )?;
                    let val = tmp_types.expr_layout(
                        &tree.kinds[rhs as usize], ety, *uop == UnaryExprOp::AlignofExpr,
                    )?;
                    Ok(ConstVal::int(i64::from(val), true, true))
                }
                _ => Err(format!("unsupported unary op `{uop:?}` in constant expression")),
            }
        }
        ExprNodeKind::TernaryCond => {
            let cond = eval_const_node(
                src,
                tokens,
                dyck,
                tree,
                tree.left[node as usize],
                types,
                sym_ty,
            )?
            .truthy();
            let colon = tree.right[node as usize];
            if colon == NO_EXPR || !matches!(tree.kinds[colon as usize], ExprNodeKind::TernaryColon)
            {
                return Err("malformed ternary in constant expression".to_string());
            }
            let (taken_node, untaken_node) = if cond {
                (tree.left[colon as usize], tree.right[colon as usize])
            } else {
                (tree.right[colon as usize], tree.left[colon as usize])
            };
            let taken = eval_const_node(src, tokens, dyck, tree, taken_node, types, sym_ty)?;
            // Per C99 §6.6p3, the untaken arm of `?:` is NOT evaluated (it may contain runtime
            // calls such as `__ucs_ilog2_u32(n)` or `1 / 0`), while its static type still
            // participates in the usual arithmetic conversions (`1 ? -1 : 0U` -> `unsigned`).
            if let Ok(untaken) =
                eval_const_node(src, tokens, dyck, tree, untaken_node, types, sym_ty)
            {
                let (lv, rv) = if cond {
                    (&taken, &untaken)
                } else {
                    (&untaken, &taken)
                };
                match (lv, rv) {
                    (
                        ConstVal::Int {
                            is_unsigned: ua,
                            is_long: la,
                            ..
                        },
                        ConstVal::Int {
                            is_unsigned: ub,
                            is_long: lb,
                            ..
                        },
                    ) => {
                        let (u, l) = const_common_int_type(*ua, *la, *ub, *lb);
                        Ok(ConstVal::int(taken.as_i64()?, u, l))
                    }
                    (ConstVal::Complex { .. }, _) | (_, ConstVal::Complex { .. }) => {
                        let ty = infer_const_sizeof_expr_type(
                            src,
                            tokens,
                            dyck,
                            tree,
                            node,
                            &mut types.clone(),
                            sym_ty,
                        )?;
                        const_cast_to(taken, ty, types)
                    }
                    _ if lv.is_float() || rv.is_float() => {
                        if matches!(lv, ConstVal::F64(_)) || matches!(rv, ConstVal::F64(_)) {
                            Ok(ConstVal::F64(taken.as_f64()?))
                        } else {
                            Ok(ConstVal::F32(taken.as_f64()? as f32))
                        }
                    }
                    _ => Ok(taken),
                }
            } else {
                let mut tmp_types = types.clone();
                if let Ok(ut) = infer_const_sizeof_expr_type(
                    src,
                    tokens,
                    dyck,
                    tree,
                    untaken_node,
                    &mut tmp_types,
                    sym_ty,
                ) {
                    match taken {
                        ConstVal::Int {
                            bits,
                            is_unsigned: ua,
                            is_long: la,
                        } => {
                            if ut == HirTypeTable::F64 || tmp_types.is_long_double(ut) {
                                return Ok(ConstVal::F64(taken.as_f64()?));
                            }
                            if ut == HirTypeTable::F32 {
                                return Ok(ConstVal::F32(taken.as_f64()? as f32));
                            }
                            if matches!(
                                tmp_types.get(ut),
                                HirType::Bool
                                    | HirType::I8
                                    | HirType::U8
                                    | HirType::I16
                                    | HirType::U16
                                    | HirType::I32
                                    | HirType::U32
                                    | HirType::I64
                                    | HirType::U64
                            ) {
                                let ub = matches!(
                                    tmp_types.get(ut),
                                    HirType::Bool | HirType::U8 | HirType::U16 | HirType::U32 | HirType::U64
                                );
                                let lb = tmp_types.size_of(ut) >= 8;
                                let (u, l) = const_common_int_type(ua, la, ub, lb);
                                return Ok(ConstVal::int(bits, u, l));
                            }
                        }
                        ConstVal::F32(f)
                            if ut == HirTypeTable::F64 || tmp_types.is_long_double(ut) =>
                        {
                            return Ok(ConstVal::F64(f as f64));
                        }
                        _ => {}
                    }
                }
                Ok(taken)
            }
        }
        ExprNodeKind::Binary(bop) => {
            let lv = eval_const_node(
                src,
                tokens,
                dyck,
                tree,
                tree.left[node as usize],
                types,
                sym_ty,
            )?;
            // `&&` / `||` short-circuit per C99 §6.6p3 without evaluating the untaken RHS.
            if matches!(bop, BinExprOp::LogAnd | BinExprOp::LogOr) {
                if *bop == BinExprOp::LogAnd && !lv.truthy() {
                    return Ok(ConstVal::int32(0));
                }
                if *bop == BinExprOp::LogOr && lv.truthy() {
                    return Ok(ConstVal::int32(1));
                }
                let rv = eval_const_node(
                    src,
                    tokens,
                    dyck,
                    tree,
                    tree.right[node as usize],
                    types,
                    sym_ty,
                )?;
                return Ok(ConstVal::int32(i64::from(rv.truthy())));
            }
            let rv = eval_const_node(
                src,
                tokens,
                dyck,
                tree,
                tree.right[node as usize],
                types,
                sym_ty,
            )?;
            if matches!(lv, ConstVal::Complex { .. }) || matches!(rv, ConstVal::Complex { .. }) {
                return lv.complex_binary(*bop, &rv);
            }
            if lv.is_float() || rv.is_float() {
                let is_f64 = matches!(lv, ConstVal::F64(_)) || matches!(rv, ConstVal::F64(_));
                let a = lv.as_f64()?;
                let b = rv.as_f64()?;
                // IEEE-754 comparisons (false on NaN, except `!=`) yield `int`.
                let cmp = match bop {
                    BinExprOp::Eq => Some(a == b),
                    BinExprOp::Ne => Some(a != b),
                    BinExprOp::Lt => Some(a < b),
                    BinExprOp::Le => Some(a <= b),
                    BinExprOp::Gt => Some(a > b),
                    BinExprOp::Ge => Some(a >= b),
                    _ => None,
                };
                if let Some(c) = cmp {
                    return Ok(ConstVal::int32(i64::from(c)));
                }
                if is_f64 {
                    return match bop {
                        BinExprOp::Add => Ok(ConstVal::F64(a + b)),
                        BinExprOp::Sub => Ok(ConstVal::F64(a - b)),
                        BinExprOp::Mul => Ok(ConstVal::F64(a * b)),
                        BinExprOp::Div => Ok(ConstVal::F64(a / b)),
                        _ => Err(format!("unsupported float constant binary op `{bop:?}`")),
                    };
                }
                let (a, b) = (a as f32, b as f32);
                return match bop {
                    BinExprOp::Add => Ok(ConstVal::F32(a + b)),
                    BinExprOp::Sub => Ok(ConstVal::F32(a - b)),
                    BinExprOp::Mul => Ok(ConstVal::F32(a * b)),
                    BinExprOp::Div => Ok(ConstVal::F32(a / b)),
                    _ => Err(format!("unsupported float constant binary op `{bop:?}`")),
                };
            }
            // Address constant +/- integer, scaled by the pointee size like any pointer arithmetic.
            match (&lv, &rv, bop) {
                (
                    ConstVal::SymAddr {
                        symbol,
                        addend,
                        stride,
                    },
                    ConstVal::Int { bits, .. },
                    BinExprOp::Add | BinExprOp::Sub,
                ) => {
                    let delta = bits.wrapping_mul(*stride);
                    return Ok(ConstVal::SymAddr {
                        symbol: symbol.clone(),
                        addend: if *bop == BinExprOp::Add {
                            addend + delta
                        } else {
                            addend - delta
                        },
                        stride: *stride,
                    });
                }
                (
                    ConstVal::Int { bits, .. },
                    ConstVal::SymAddr {
                        symbol,
                        addend,
                        stride,
                    },
                    BinExprOp::Add,
                ) => {
                    return Ok(ConstVal::SymAddr {
                        symbol: symbol.clone(),
                        addend: addend + bits.wrapping_mul(*stride),
                        stride: *stride,
                    });
                }
                _ => {}
            }
            let (a, ua, la) = match lv {
                ConstVal::Int {
                    bits,
                    is_unsigned,
                    is_long,
                } => (bits, is_unsigned, is_long),
                _ => return Err("invalid constant lhs".to_string()),
            };
            let (b, ub, lb) = match rv {
                ConstVal::Int {
                    bits,
                    is_unsigned,
                    is_long,
                } => (bits, is_unsigned, is_long),
                _ => return Err("invalid constant rhs".to_string()),
            };
            // Shifts: the result has the (promoted) type of the LEFT operand only (C99 §6.5.7p3).
            if matches!(bop, BinExprOp::Shl | BinExprOp::Shr) {
                let width_mask = if la { 63 } else { 31 };
                let sh = (b & width_mask) as u32;
                let res = if *bop == BinExprOp::Shl {
                    a.wrapping_shl(sh)
                } else if ua {
                    // `a` is zero-extended for `unsigned int`, so a 64-bit logical shift is exact.
                    ((a as u64) >> sh) as i64
                } else {
                    a >> sh
                };
                return Ok(ConstVal::int(res, ua, la));
            }
            // Usual arithmetic conversions: convert both operands to the common type first, so that
            // e.g. `-1 < 0U` compares `0xFFFFFFFF` and `0xFFFFFFFFU + 1U` wraps to `0`.
            let (is_u, is_l) = const_common_int_type(ua, la, ub, lb);
            let a = ConstVal::int(a, is_u, is_l).as_i64()?;
            let b = ConstVal::int(b, is_u, is_l).as_i64()?;
            let cmp = match bop {
                BinExprOp::Eq => Some(a == b),
                BinExprOp::Ne => Some(a != b),
                BinExprOp::Lt => Some(if is_u { (a as u64) < (b as u64) } else { a < b }),
                BinExprOp::Le => Some(if is_u { (a as u64) <= (b as u64) } else { a <= b }),
                BinExprOp::Gt => Some(if is_u { (a as u64) > (b as u64) } else { a > b }),
                BinExprOp::Ge => Some(if is_u { (a as u64) >= (b as u64) } else { a >= b }),
                _ => None,
            };
            if let Some(c) = cmp {
                return Ok(ConstVal::int32(i64::from(c)));
            }
            let res = match bop {
                BinExprOp::Add => a.wrapping_add(b),
                BinExprOp::Sub => a.wrapping_sub(b),
                BinExprOp::Mul => a.wrapping_mul(b),
                BinExprOp::Div => {
                    if b == 0 {
                        return Err("division by zero in constant expression".to_string());
                    }
                    if is_u {
                        ((a as u64).wrapping_div(b as u64)) as i64
                    } else {
                        a.wrapping_div(b)
                    }
                }
                BinExprOp::Rem => {
                    if b == 0 {
                        return Err("remainder by zero in constant expression".to_string());
                    }
                    if is_u {
                        ((a as u64).wrapping_rem(b as u64)) as i64
                    } else {
                        a.wrapping_rem(b)
                    }
                }
                BinExprOp::BitAnd => a & b,
                BinExprOp::BitOr => a | b,
                BinExprOp::BitXor => a ^ b,
                _ => return Err(format!("unsupported op `{bop:?}` in constant expression")),
            };
            Ok(ConstVal::int(res, is_u, is_l))
        }
        other => Err(format!("non-constant expression `{other:?}`")),
    }
}

/// Split top-level comma-separated elements inside `{ elem0, elem1, ... }` (ignoring optional trailing comma!).
pub fn split_brace_init_items(
    tokens: &TokTable,
    dyck: &DyckTree,
    open_brace: usize,
) -> Vec<(usize, usize)> {
    let close_brace = dyck.match_idx[open_brace] as usize;
    let inner_d = dyck.depth[open_brace] + 1;
    let mut items = Vec::new();
    let mut seg_s = open_brace + 1;
    let mut i = seg_s;
    while i <= close_brace {
        let is_sep =
            i == close_brace || (tokens.kinds[i] == TokKind::Comma && dyck.depth[i] == inner_d);
        if is_sep {
            if i > seg_s {
                items.push((seg_s, i));
            }
            seg_s = i + 1;
        }
        i += 1;
    }
    items
}

/// Parse and pack a top-level global variable declaration (`decl_start..semi`), appending the
/// resulting `HirGlobalVar`(s) to `globals`: one per declarator of a comma-separated declaration
/// (`static int a = 1, *p = &a, arr[3];`), plus anonymous `.rodata` objects for string literals
/// whose address initializes a pointer.
#[allow(clippy::too_many_arguments)]
pub fn parse_top_level_global(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    decl_start: usize,
    semi: usize,
    storage: GlobalStorage,
    extra_align: Option<u32>,
    types: &mut HirTypeTable,
    globals: &mut Vec<HirGlobalVar>,
) -> Result<(), String> {
    let base_d = dyck.depth[decl_start];
    let commas: Vec<usize> = (decl_start..semi)
        .filter(|&k| dyck.depth[k] == base_d && tokens.kinds[k] == TokKind::Comma)
        .collect();
    let first_end = commas.first().copied().unwrap_or(semi);
    let td_align = lookup_leading_typedef_alignment(src, tokens, dyck, decl_start, first_end, types);
    let eff_extra_align = match (extra_align, td_align) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    let first = parse_one_global(
        src,
        tokens,
        dyck,
        decl_start,
        first_end,
        None,
        storage,
        eff_extra_align,
        None,
        None,
        types,
        globals,
    )?;
    types.value_sym_types.insert(first.name.clone(), first.ty);
    globals.push(first);
    if commas.is_empty() {
        return Ok(());
    }

    // Shared declaration specifiers = the first declarator minus its `[N]` suffixes, its
    // identifier, and its pointer stars / pointer qualifiers.
    let first_lhs_end = (decl_start..first_end)
        .find(|&k| dyck.depth[k] == base_d && tokens.kinds[k] == TokKind::Assign)
        .unwrap_or(first_end);
    let mut base_end = first_lhs_end;
    while base_end > decl_start && tokens.kinds[base_end - 1] == TokKind::RBracket {
        base_end = dyck.match_idx[base_end - 1] as usize;
    }
    if base_end > decl_start && tokens.kinds[base_end - 1] == TokKind::Ident {
        base_end -= 1;
    }
    while base_end > decl_start
        && matches!(
            tokens.kinds[base_end - 1],
            TokKind::Star | TokKind::KwConst | TokKind::KwVolatile
        )
    {
        base_end -= 1;
    }
    // Keep qualifiers that belong to the specifiers themselves (`int const a, b;`).
    while base_end < first_lhs_end
        && matches!(tokens.kinds[base_end], TokKind::KwConst | TokKind::KwVolatile)
    {
        base_end += 1;
    }
    let known = types.known_type_names();
    let base_spec = global_base_spec(src, tokens, dyck, decl_start, base_end, &known).ok_or_else(|| {
        format!(
            "invalid base type in multi-variable global declaration `{}`",
            slice_tokens_text(src, tokens, decl_start, semi)
        )
    })?;
    let base_ty = types.resolve_parsed_type(&base_spec, &FxHashMap::default())?;
    let base_is_const = (decl_start..base_end).any(|k| tokens.kinds[k] == TokKind::KwConst);

    for (ci, &cpos) in commas.iter().enumerate() {
        let seg_s = cpos + 1;
        let seg_e = commas.get(ci + 1).copied().unwrap_or(semi);
        let g = parse_one_global(
            src,
            tokens,
            dyck,
            seg_s,
            seg_e,
            Some((base_ty, base_is_const)),
            storage,
            eff_extra_align,
            None,
            None,
            types,
            globals,
        )?;
        types.value_sym_types.insert(g.name.clone(), g.ty);
        globals.push(g);
    }
    Ok(())
}

/// Parse one or more comma-separated global declarators sharing an already-resolved aggregate/enum
/// base type `base_ty` (`[static] [const] struct { ... } a = { 1 }, *p = &a;`).
#[allow(clippy::too_many_arguments)]
pub fn parse_globals_with_base(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    semi: usize,
    base_ty: TypeId,
    base_is_const: bool,
    storage: GlobalStorage,
    extra_align: Option<u32>,
    types: &mut HirTypeTable,
    globals: &mut Vec<HirGlobalVar>,
) -> Result<(), String> {
    let base_d = dyck.depth[start];
    let commas: Vec<usize> = (start..semi)
        .filter(|&k| dyck.depth[k] == base_d && tokens.kinds[k] == TokKind::Comma)
        .collect();
    let mut seg_s = start;
    for ci in 0..=commas.len() {
        let seg_e = commas.get(ci).copied().unwrap_or(semi);
        let g = parse_one_global(
            src,
            tokens,
            dyck,
            seg_s,
            seg_e,
            Some((base_ty, base_is_const)),
            storage,
            extra_align,
            None,
            None,
            types,
            globals,
        )?;
        types.value_sym_types.insert(g.name.clone(), g.ty);
        globals.push(g);
        seg_s = seg_e + 1;
    }
    Ok(())
}

/// Parse a block-scope static (mangled local symbol) or extern TLS object (original
/// symbol name). Return the source name, ELF name and resolved type for lexical lookup.
#[allow(clippy::too_many_arguments)]
pub fn parse_local_static_global(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    decl_start: usize,
    semi: usize,
    sub_base: Option<(TypeId, bool)>,
    extra_align: Option<u32>,
    storage: GlobalStorage,
    mangled_prefix: &str,
    in_scope_local_statics: &FxHashMap<String, (String, TypeId)>,
    types: &mut HirTypeTable,
    globals: &mut Vec<HirGlobalVar>,
) -> Result<(String, String, TypeId), String> {
    let td_align = if sub_base.is_none() {
        lookup_leading_typedef_alignment(src, tokens, dyck, decl_start, semi, types)
    } else {
        None
    };
    let eff_extra = match (extra_align, td_align) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    let g = parse_one_global(
        src,
        tokens,
        dyck,
        decl_start,
        semi,
        sub_base,
        storage,
        eff_extra,
        Some(mangled_prefix),
        Some(in_scope_local_statics),
        types,
        globals,
    )?;
    if storage.has_extern && !g.section.is_extern() {
        return Err("block-scope extern variable may not have an initializer".into());
    }
    let ty = g.ty;
    let mangled = g.name.clone();
    let orig_name = mangled.strip_prefix(mangled_prefix).unwrap().to_string();
    globals.push(g);
    Ok((orig_name, mangled, ty))
}

fn parse_sub_declarator_ext(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    end: usize,
    base_ty: TypeId,
    types: &mut HirTypeTable,
) -> Result<(String, TypeId, Option<TypeId>), String> {
    let mut i = start;
    let mut ty = base_ty;
    while i < end {
        if let Some(after_attr) = crate::simd::is_gnu_attribute_at(src, tokens, dyck, i)
            .or_else(|| crate::simd::is_bracket_attribute_at(tokens, dyck, i))
            .or_else(|| crate::simd::is_c11_alignas_at(src, tokens, dyck, i))
        {
            i = after_attr;
            continue;
        }
        match tokens.kinds[i] {
            TokKind::Star => {
                ty = types.intern_ptr(ty);
                i += 1;
            }
            // An inline aggregate definition can precede storage specifiers:
            // `struct { int n; } static _Thread_local x;`.
            TokKind::KwStatic | TokKind::KwExtern => i += 1,
            TokKind::Ident if is_tls_specifier(src, tokens, i) => i += 1,
            TokKind::KwConst | TokKind::KwVolatile => i += 1,
            _ => break,
        }
    }
    if i >= end || tokens.kinds[i] != TokKind::Ident {
        return Err("expected identifier in declarator".to_string());
    }
    let name = tokens.text(src, i).to_string();
    i += 1;
    let mut dims: Vec<Option<i64>> = Vec::new();
    while i < end {
        if let Some(after_attr) = crate::simd::is_gnu_attribute_at(src, tokens, dyck, i)
            .or_else(|| crate::simd::is_bracket_attribute_at(tokens, dyck, i))
            .or_else(|| crate::simd::is_c11_alignas_at(src, tokens, dyck, i))
        {
            i = after_attr;
            continue;
        }
        if tokens.kinds[i] != TokKind::LBracket {
            return Err(format!("unexpected token after `{name}`"));
        }
        let rbr = dyck.match_idx[i] as usize;
        if i + 1 == rbr {
            dims.push(None);
        } else {
            let len_val = eval_const_int_tokens(src, tokens, dyck, i + 1, rbr, types)?;
            if len_val <= 0 {
                return Err(format!("array size must be > 0 on `{name}`"));
            }
            dims.push(Some(len_val));
        }
        i = rbr + 1;
    }
    let mut unsized_outer = None;
    for (pos, dim_opt) in dims.iter().enumerate().rev() {
        match dim_opt {
            Some(len_val) => {
                let len = checked_c_array_bound(ty, *len_val, false, types)?;
                ty = types.intern_array(ty, len);
            }
            None if pos == 0 => unsized_outer = Some(ty),
            None => {
                return Err(format!(
                    "inner dimension of multidimensional array `{name}` must have explicit bound"
                ));
            }
        }
    }
    Ok((name, ty, unsized_outer))
}

pub fn decode_concatenated_string_tokens(
    src: &str,
    tokens: &TokTable,
    start: usize,
    end: usize,
) -> Option<String> {
    if start >= end {
        return None;
    }
    for k in start..end {
        if tokens.kinds[k] != TokKind::StringLit {
            return None;
        }
    }
    let mut out = String::new();
    for k in start..end {
        out.push_str(&decode_string_literal(tokens.text(src, k)));
    }
    Some(out)
}

/// Deduce the outer array bound of `T arr[] = { ... }` or `char arr[] = "str"` / `= { "str" }`,
/// respecting C99 `[const_idx] = ...` array designators!
pub fn deduce_unsized_array_bound(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    init_s: usize,
    init_e: usize,
    elem_ty: TypeId,
    types: &HirTypeTable,
) -> Result<u32, String> {
    let is_char_elem = matches!(types.get(elem_ty), HirType::I8 | HirType::U8);
    if is_char_elem
        && let Some(s) = decode_concatenated_string_tokens(src, tokens, init_s, init_e)
    {
        return Ok((string_literal_bytes(&s).len() + 1) as u32);
    }
    if init_s < init_e && tokens.kinds[init_s] == TokKind::LBrace {
        let items = split_brace_init_items(tokens, dyck, init_s);
        if is_char_elem
            && items.len() == 1
            && let Some(s) =
                decode_concatenated_string_tokens(src, tokens, items[0].0, items[0].1)
        {
            return Ok((string_literal_bytes(&s).len() + 1) as u32);
        }
        let mut cur_idx = 0usize;
        let mut max_len = 0usize;
        for &(is, ie) in &items {
            if is < ie
                && tokens.kinds[is] == TokKind::LBracket
                && split_item_designator_eq(tokens, dyck, is, ie).is_some()
            {
                let rbr = dyck.match_idx[is] as usize;
                let idx_val = eval_const_int_tokens(src, tokens, dyck, is + 1, rbr, types)?;
                if idx_val < 0 {
                    return Err(format!("negative array designator index `{idx_val}`"));
                }
                cur_idx = idx_val as usize;
            }
            cur_idx += 1;
            max_len = max_len.max(cur_idx);
        }
        return Ok(max_len.max(1) as u32);
    }
    Err("unsized array requires `{...}` or string literal initializer".to_string())
}

/// Return the top-level `=` token index of a C99 designated initializer item (`.field = expr` or `[idx] = expr`).
pub fn split_item_designator_eq(
    tokens: &TokTable,
    dyck: &DyckTree,
    is: usize,
    ie: usize,
) -> Option<usize> {
    if is >= ie || !matches!(tokens.kinds[is], TokKind::Dot | TokKind::LBracket) {
        return None;
    }
    let item_d = dyck.depth[is];
    (is..ie).find(|&k| dyck.depth[k] == item_d && tokens.kinds[k] == TokKind::Assign)
}

/// Parse ONE global declarator in `decl_start..semi` (`semi` = its terminating `,` or `;`). With
/// `sub_base == None` the range starts with the declaration specifiers; otherwise it is a subsequent
/// declarator (`*p = &a`) of a declaration whose shared specifiers resolved to `sub_base`.
#[allow(clippy::too_many_arguments)]
fn parse_one_global(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    decl_start: usize,
    semi: usize,
    sub_base: Option<(TypeId, bool)>,
    storage: GlobalStorage,
    extra_align: Option<u32>,
    mangle_prefix: Option<&str>,
    local_static_syms: Option<&FxHashMap<String, (String, TypeId)>>,
    types: &mut HirTypeTable,
    anon_strings: &mut Vec<HirGlobalVar>,
) -> Result<HirGlobalVar, String> {
    let GlobalStorage { has_extern, linkage, is_tls } = storage;
    let base_d = dyck.depth[decl_start];
    let decl_attrs = crate::simd::scan_gnu_decl_attrs_in_range_with_types(
        src,
        tokens,
        dyck,
        decl_start,
        semi,
        base_d,
        Some(types),
    )?;
    let mut eq_pos = None;
    for k in decl_start..semi {
        if dyck.depth[k] == base_d && tokens.kinds[k] == TokKind::Assign {
            eq_pos = Some(k);
            break;
        }
    }
    let lhs_end = eq_pos.unwrap_or(semi);
    let empty_subst = FxHashMap::default();
    let mut decl = if let Some((base_ty, base_is_const)) = sub_base {
        let (name, ty, unsized_array_elem) =
            parse_sub_declarator_ext(src, tokens, dyck, decl_start, lhs_end, base_ty, types)?;
        // `const int a, *p;`: `a` is const, `p` is a writable pointer to const.
        let last_star = (decl_start..lhs_end)
            .rev()
            .find(|&k| tokens.kinds[k] == TokKind::Star && dyck.depth[k] == base_d);
        let is_const = match last_star {
            Some(star) => (star + 1..lhs_end).any(|k| tokens.kinds[k] == TokKind::KwConst),
            None => base_is_const,
        };
        ParsedDeclarator {
            name,
            ty,
            unsized_array_elem,
            is_const,
        }
    } else {
        parse_object_declarator(src, tokens, dyck, decl_start, lhs_end, types, &empty_subst, is_tls)?
            .ok_or_else(|| {
                format!(
                    "invalid global declaration `{}`",
                    slice_tokens_text(src, tokens, decl_start, semi)
                )
            })?
    };

    let orig_decl_name = decl.name.clone();
    if let Some(pref) = mangle_prefix {
        decl.name = format!("{pref}{}", decl.name);
    }

    let has_linkage = mangle_prefix.is_none() || has_extern;
    let previous = if is_tls && has_linkage {
        types.linked_tls_layout(&orig_decl_name)
    } else {
        None
    };
    // Resolve unsized array `T arr[]`:
    let mut incomplete = false;
    if let Some(elem_ty) = decl.unsized_array_elem {
        if let Some(eq) = eq_pos {
            let len = if let Some(span) = compound_init_span(tokens, dyck, eq + 1, semi)
                && span.address.is_none()
            {
                let lit = compound_init_type(src, tokens, dyck, span.ty_start, span.brace, types)?;
                let HirType::Array { len, .. } = *types.get(lit) else {
                    return Err("array initializer requires an array compound literal".into());
                };
                len
            } else {
                deduce_unsized_array_bound(src, tokens, dyck, eq + 1, semi, elem_ty, types)?
            };
            decl.ty = types.intern_array(elem_ty, len);
        } else if has_extern || decl_attrs.alias_target.is_some() {
            // Do not turn an incomplete extern TLS declaration into a one-element
            // definition or discard the bound of an earlier declaration.
            let len = if !is_tls {
                1
            } else if let Some(old) = previous
                && !old.incomplete
                && let HirType::Array { elem, len } = types.get(old.ty)
                && *elem == elem_ty
            {
                *len
            } else {
                incomplete = true;
                0
            };
            decl.ty = types.intern_array(elem_ty, len);
        } else {
            return Err(format!("tentative unsized array `{}` missing bound", decl.name));
        }
    }

    let total_size = types.size_of(decl.ty).max(1);
    let align = types
        .align_of(decl.ty)
        .max(1)
        .max(decl_attrs.aligned.unwrap_or(1))
        .max(extra_align.unwrap_or(1))
        .max(previous.map_or(1, |old| old.align));

    if let Some(old) = previous
        && !old.incomplete && !incomplete && decl.ty != old.ty
    {
        return Err(format!("conflicting declarations of thread-local `{}`", decl.name));
    }
    if is_tls || mangle_prefix.is_some() {
        let layout = is_tls.then_some(TlsLayout { ty: decl.ty, align, incomplete, has_linkage });
        types.bind_tls_layout(&orig_decl_name, layout, mangle_prefix.is_some());
    }

    if decl_attrs.alias_target.is_some() && eq_pos.is_some() {
        return Err(format!(
            "variable `{}` has both `alias` attribute and an initializer",
            decl.name
        ));
    }

    if (has_extern || decl_attrs.alias_target.is_some()) && eq_pos.is_none() {
        return Ok(HirGlobalVar {
            name: decl.name,
            ty: decl.ty,
            linkage: if decl_attrs.alias_target.is_some() {
                linkage
            } else {
                SymLinkage::Global
            },
            section: if is_tls { GlobalSectionKind::TlsExtern } else { GlobalSectionKind::Extern },
            size: 0,
            align,
            init_bytes: Vec::new(),
            relocs: Vec::new(),
        });
    }

    // There is no initialization image to allocate for an uninitialized TLS
    // object. Keep explicit `= 0` distinguishable from a tentative definition.
    let mut init_bytes = if is_tls && eq_pos.is_none() {
        Vec::new()
    } else {
        vec![0u8; total_size as usize]
    };
    let mut relocs = Vec::new();

    if let Some(eq) = eq_pos {
        let mut str_pool: Vec<(u8, Vec<u8>)> = Vec::new();
        let mut literals = Vec::new();
        let prior_globals: &[HirGlobalVar] = anon_strings;
        let own_name = decl.name.as_str();
        let orig_name = orig_decl_name.as_str();
        let own_ty = decl.ty;
        let sym_ty = |name: &str| -> Option<TypeId> {
            if name == own_name || name == orig_name {
                return Some(own_ty);
            }
            if let Some(ls) = local_static_syms
                && let Some((_, lty)) = ls.get(name)
            {
                return Some(*lty);
            }
            prior_globals
                .iter()
                .rev()
                .find(|g| g.name == name)
                .map(|g| g.ty)
        };
        pack_const_initializer(
            src,
            tokens,
            dyck,
            eq + 1,
            semi,
            decl.ty,
            0,
            types,
            &mut init_bytes,
            &mut relocs,
            &mut InitPool {
                owner: &decl.name,
                strings: &mut str_pool,
                literals: &mut literals,
                file_scope: mangle_prefix.is_none(),
                sym_ty: &sym_ty,
            },
        )?;
        if let Some(ls) = local_static_syms {
            for rel in &mut relocs {
                // An object's own name is in scope in its initializer. Preserve
                // the true ELF target so TLS validation also sees `p = &p`.
                if rel.symbol == orig_name {
                    rel.symbol = own_name.to_owned();
                } else if let Some((mangled, _)) = ls.get(&rel.symbol) {
                    rel.symbol = mangled.clone();
                }
            }
        }
        anon_strings.extend(literals);
        for (idx, (unit_b, raw_units)) in str_pool.into_iter().enumerate() {
            let mut bytes = raw_units;
            bytes.resize(bytes.len() + (unit_b as usize), 0);
            let elem_ty = match unit_b {
                4 => HirTypeTable::I32,
                2 => HirTypeTable::U16,
                _ => types.plain_char(),
            };
            let n_units = (bytes.len() / (unit_b as usize)) as u32;
            anon_strings.push(HirGlobalVar {
                name: InitPool::symbol_name(&decl.name, idx),
                ty: types.intern_array(elem_ty, n_units),
                linkage: SymLinkage::Local,
                section: GlobalSectionKind::Rodata,
                size: bytes.len() as u32,
                align: u32::from(unit_b),
                init_bytes: bytes,
                relocs: Vec::new(),
            });
        }
    }

    let all_zero = relocs.is_empty() && init_bytes.iter().all(|&b| b == 0);
    let section = if is_tls {
        if all_zero { GlobalSectionKind::Tbss } else { GlobalSectionKind::Tdata }
    } else if decl.is_const && relocs.is_empty() {
        GlobalSectionKind::Rodata
    } else if all_zero && !decl.is_const {
        GlobalSectionKind::Bss
    } else {
        GlobalSectionKind::Data
    };

    Ok(HirGlobalVar {
        name: decl.name,
        ty: decl.ty,
        linkage,
        section,
        size: total_size,
        align,
        init_bytes,
        relocs,
    })
}

/// Anonymous objects whose addresses are taken inside one global's initializer.
struct InitPool<'a> {
    owner: &'a str,
    strings: &'a mut Vec<(u8, Vec<u8>)>,
    literals: &'a mut Vec<HirGlobalVar>,
    file_scope: bool,
    /// Types of the file-scope objects declared before `owner` (for scaling address constants).
    sym_ty: SymTypeResolver<'a>,
}

impl InitPool<'_> {
    /// Assembler-local (`.L`) symbol naming the `idx`-th pooled string of global `owner`.
    fn symbol_name(owner: &str, idx: usize) -> String {
        format!(".Lgpucc.str.{owner}.{idx}")
    }

    fn intern(&mut self, s: String) -> String {
        let idx = self.strings.len();
        self.strings.push((1, string_literal_bytes(&s)));
        Self::symbol_name(self.owner, idx)
    }

    fn intern_wide(&mut self, unit_bytes: u8, bytes: Vec<u8>) -> String {
        let idx = self.strings.len();
        self.strings.push((unit_bytes, bytes));
        Self::symbol_name(self.owner, idx)
    }
}

#[derive(Clone, Copy)]
enum ConstInitPlace {
    Typed { ty: TypeId, byte_off: usize },
    Bitfield {
        sid: StructId,
        bf_idx: usize,
        struct_byte_off: usize,
    },
}

#[inline]
pub fn bitfield_mask_u64(width: u8) -> u64 {
    if width >= 64 {
        u64::MAX
    } else if width == 0 {
        0
    } else {
        (1u64 << width) - 1
    }
}

fn pack_const_bitfield_value(
    buf: &mut [u8],
    struct_byte_off: usize,
    sid: StructId,
    bf_idx: usize,
    raw_val: i64,
    types: &HirTypeTable,
) {
    let bf = &types.structs[sid.0 as usize].bitfields[bf_idx];
    let cbytes = if bf.packed_byte_span > 0 {
        bf.packed_byte_span as usize
    } else {
        types.size_of(bf.container_ty) as usize
    };
    let off = struct_byte_off + bf.container_byte_off as usize;
    let mut cur_bytes = [0u8; 16];
    cur_bytes[..cbytes].copy_from_slice(&buf[off..off + cbytes]);
    let cur = u128::from_le_bytes(cur_bytes);
    let mask = u128::from(bitfield_mask_u64(bf.bit_width));
    let bits: u128 = if bf.is_bool {
        u128::from(raw_val != 0)
    } else {
        u128::from(raw_val as u64) & mask
    };
    let shift = u32::from(bf.bit_offset_in_container);
    let next = (cur & !(mask << shift)) | (bits << shift);
    buf[off..off + cbytes].copy_from_slice(&next.to_le_bytes()[..cbytes]);
}

/// Find a named member (regular field or bitfield, including inside C11 anonymous `__gpucc_anon_f_*`
/// sub-structs/unions) inside `sid`, returning `(member_order_idx_at_sid, resolved_place)`.
fn resolve_struct_designator_step(
    types: &HirTypeTable,
    sid: StructId,
    struct_byte_off: usize,
    fname: &str,
) -> Result<(usize, ConstInitPlace), String> {
    let sdef = &types.structs[sid.0 as usize];
    for (ord_idx, &mref) in sdef.member_order.iter().enumerate() {
        match mref {
            HirAggMemberRef::RegularField(fidx) => {
                let (ref n, fty) = sdef.fields[fidx as usize];
                let foff = struct_byte_off + sdef.layout.field_offsets[fidx as usize] as usize;
                if n == fname {
                    return Ok((
                        ord_idx,
                        ConstInitPlace::Typed {
                            ty: fty,
                            byte_off: foff,
                        },
                    ));
                }
                if n.starts_with("__gpucc_anon_f_")
                    && let HirType::Struct(sub_sid) = *types.get(fty)
                    && let Ok((_, sub_place)) =
                        resolve_struct_designator_step(types, sub_sid, foff, fname)
                {
                    return Ok((ord_idx, sub_place));
                }
            }
            HirAggMemberRef::Bitfield(bidx) => {
                if sdef.bitfields[bidx as usize].name == fname {
                    return Ok((
                        ord_idx,
                        ConstInitPlace::Bitfield {
                            sid,
                            bf_idx: bidx as usize,
                            struct_byte_off,
                        },
                    ));
                }
            }
        }
    }
    Err(format!("unknown field `{fname}` in designated initializer for `{}`", sdef.name))
}

fn resolve_const_designator_chain(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    root_ty: TypeId,
    root_byte_off: usize,
    desig_s: usize,
    desig_e: usize,
    types: &HirTypeTable,
) -> Result<(usize, ConstInitPlace), String> {
    let mut i = desig_s;
    let mut first_ord: Option<usize> = None;
    let mut place = ConstInitPlace::Typed {
        ty: root_ty,
        byte_off: root_byte_off,
    };
    while i < desig_e {
        let ConstInitPlace::Typed { ty, byte_off } = place else {
            return Err("cannot nest designator inside a bit-field".to_string());
        };
        match tokens.kinds[i] {
            TokKind::Dot => {
                i += 1;
                if i >= desig_e || tokens.kinds[i] != TokKind::Ident {
                    return Err("expected field name after `.` in designator".to_string());
                }
                let fname = tokens.text(src, i);
                let HirType::Struct(sid) = *types.get(ty) else {
                    return Err("`.field` designator used on non-struct/union type".to_string());
                };
                let (ord, next_p) = resolve_struct_designator_step(types, sid, byte_off, fname)?;
                if first_ord.is_none() {
                    first_ord = Some(ord);
                }
                place = next_p;
                i += 1;
            }
            TokKind::LBracket => {
                let rbr = dyck.match_idx[i] as usize;
                if rbr >= desig_e {
                    return Err("unclosed `[` in array designator".to_string());
                }
                let idx_val = eval_const_int_tokens(src, tokens, dyck, i + 1, rbr, types)?;
                let HirType::Array { elem, len } = *types.get(ty) else {
                    return Err("`[idx]` designator used on non-array type".to_string());
                };
                if idx_val < 0 || idx_val >= i64::from(len) {
                    return Err(format!(
                        "array designator index {idx_val} out of bounds 0..{len}"
                    ));
                }
                let idx = idx_val as usize;
                if first_ord.is_none() {
                    first_ord = Some(idx);
                }
                let elem_sz = types.size_of(elem) as usize;
                place = ConstInitPlace::Typed {
                    ty: elem,
                    byte_off: byte_off + idx * elem_sz,
                };
                i = rbr + 1;
            }
            _ => {
                return Err(format!(
                    "unexpected token `{}` in designator",
                    tokens.text(src, i)
                ));
            }
        }
    }
    Ok((first_ord.unwrap_or(0), place))
}

/// Flatten all scalar/bitfield leaf slots of `ty` at `byte_off` in C99 sub-object order for
/// brace-elided constant aggregate initializers (e.g. `{ 0 }` on nested structs/unions/arrays,
/// or `int mat[2][2] = { 1, 2, 3, 4 };`).
fn collect_const_leaf_places(
    ty: TypeId,
    byte_off: usize,
    types: &HirTypeTable,
    out: &mut Vec<ConstInitPlace>,
) {
    match *types.get(ty) {
        HirType::Array { elem, len } => {
            let elem_sz = types.size_of(elem) as usize;
            for k in 0..(len as usize) {
                collect_const_leaf_places(elem, byte_off + k * elem_sz, types, out);
            }
        }
        HirType::Struct(sid) if types.complex_elem(ty).is_none() => {
            let sdef = &types.structs[sid.0 as usize];
            let limit = if sdef.is_union {
                sdef.member_order.len().min(1)
            } else {
                sdef.member_order.len()
            };
            for &mref in &sdef.member_order[..limit] {
                match mref {
                    HirAggMemberRef::RegularField(fidx) => {
                        let fty = sdef.fields[fidx as usize].1;
                        let foff = byte_off + sdef.layout.field_offsets[fidx as usize] as usize;
                        collect_const_leaf_places(fty, foff, types, out);
                    }
                    HirAggMemberRef::Bitfield(bidx) => {
                        out.push(ConstInitPlace::Bitfield {
                            sid,
                            bf_idx: bidx as usize,
                            struct_byte_off: byte_off,
                        });
                    }
                }
            }
        }
        _ => out.push(ConstInitPlace::Typed { ty, byte_off }),
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_const_place(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    end: usize,
    place: ConstInitPlace,
    types: &mut HirTypeTable,
    buf: &mut [u8],
    relocs: &mut Vec<DataReloc>,
    strs: &mut InitPool<'_>,
) -> Result<(), String> {
    match place {
        ConstInitPlace::Typed { ty, byte_off } => {
            pack_const_initializer(src, tokens, dyck, start, end, ty, byte_off, types, buf, relocs, strs)
        }
        ConstInitPlace::Bitfield {
            sid,
            bf_idx,
            struct_byte_off,
        } => {
            let (s, e) = if start < end && tokens.kinds[start] == TokKind::LBrace {
                let items = split_brace_init_items(tokens, dyck, start);
                if items.is_empty() {
                    return Ok(());
                }
                items[0]
            } else {
                (start, end)
            };
            let cv = eval_const_val_tokens_with_syms(src, tokens, dyck, s, e, types, strs.sym_ty)?;
            pack_const_bitfield_value(buf, struct_byte_off, sid, bf_idx, cv.as_i64()?, types);
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
/// IEEE 754 binary128 bit pattern of a static `long double` initializer: an optionally signed /
/// parenthesized / braced `long double` literal (converted exactly), or any integer / `double`
/// constant expression (every such value widens exactly).
fn eval_const_long_double_bits(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    end: usize,
    ty: TypeId,
    types: &HirTypeTable,
) -> Result<u128, String> {
    if ty == types.long_double_x87_ty {
        return Err(
            "unsupported: initializer for a `long double` object (x87 80-bit extended precision \
             is not implemented by `gpucc-fe` on x86-64)"
                .to_string(),
        );
    }
    let (mut s, mut e) = (start, end);
    let mut negative = false;
    loop {
        if s >= e {
            return Err("empty `long double` initializer".to_string());
        }
        let k = tokens.kinds[s];
        if matches!(k, TokKind::LParen | TokKind::LBrace) && dyck.match_idx[s] as usize == e - 1 {
            s += 1;
            e -= 1;
            // `{ 1.0L, }`: a scalar's braced initializer may carry a trailing comma.
            if k == TokKind::LBrace && e > s && tokens.kinds[e - 1] == TokKind::Comma {
                e -= 1;
            }
        } else if e - s >= 2 && matches!(k, TokKind::Minus | TokKind::Plus) {
            // Only a sign directly applied to one literal is peeled here; `-1 + 2` is left to the
            // general evaluator below.
            let (mut ls, mut le) = (s + 1, e);
            while le - ls >= 2
                && tokens.kinds[ls] == TokKind::LParen
                && dyck.match_idx[ls] as usize == le - 1
            {
                ls += 1;
                le -= 1;
            }
            let single_literal = le == ls + 1 && tokens.kinds[ls] == TokKind::FloatLit;
            let nested_sign = matches!(tokens.kinds[s + 1], TokKind::Minus | TokKind::Plus);
            if !single_literal && !nested_sign {
                break;
            }
            negative ^= k == TokKind::Minus;
            s += 1;
        } else {
            break;
        }
    }
    let magnitude = if e == s + 1 && tokens.kinds[s] == TokKind::FloatLit {
        let text = tokens.text(src, s);
        if text.ends_with(['l', 'L']) {
            Some(crate::expr_ansv::f128_bits_from_literal(
                text.trim_end_matches(['l', 'L']),
            )?)
        } else {
            None
        }
    } else {
        None
    };
    let bits = match magnitude {
        Some(m) => m,
        None => {
            if negative {
                // A peeled sign is only valid in front of a literal handled above.
                return eval_const_long_double_bits(src, tokens, dyck, s, e, ty, types)
                    .map(|b| b ^ (1u128 << 127));
            }
            match eval_const_val_tokens(src, tokens, dyck, s, e, types)? {
                ConstVal::Int {
                    bits, is_unsigned, ..
                } => crate::expr_ansv::f128_bits_from_int(bits, is_unsigned),
                ConstVal::F32(v) => crate::expr_ansv::f128_bits_from_f64(f64::from(v)),
                ConstVal::F64(v) => crate::expr_ansv::f128_bits_from_f64(v),
                _ => {
                    return Err(
                        "`long double` initializer is not an arithmetic constant expression"
                            .to_string(),
                    );
                }
            }
        }
    };
    Ok(if negative && magnitude.is_some() {
        bits ^ (1u128 << 127)
    } else {
        bits
    })
}

/// Initializing the elements of a flexible / zero-length array member is a GNU extension that
/// grows the object past `sizeof`; it is rejected rather than dropped.
pub const FLEXIBLE_ARRAY_INIT_ERR: &str =
    "unsupported: initializer for the elements of a flexible / zero-length array member";

/// `true` for the initializer `{}` / `{ }` (tokens `[start, end)`).
pub fn is_empty_brace_initializer(tokens: &TokTable, dyck: &DyckTree, start: usize, end: usize) -> bool {
    end == start + 2
        && tokens.kinds[start] == TokKind::LBrace
        && dyck.match_idx[start] as usize == start + 1
}

struct CompoundInitSpan {
    ty_start: usize,
    brace: usize,
    /// For `&` expressions, the trailing `.field` / `[index]` selectors, if any.
    /// An empty range addresses the whole literal; `None` means no `&`.
    address: Option<std::ops::Range<usize>>,
}

/// Recognize a whole `(T){...}` initializer before brace elision flattens
/// its destination to scalar leaves. Parentheses around the literal are OK.
fn compound_init_span(
    tokens: &TokTable,
    dyck: &DyckTree,
    mut start: usize,
    mut end: usize,
) -> Option<CompoundInitSpan> {
    let strip_parens = |start: &mut usize, end: &mut usize| {
        while *start < *end
            && tokens.kinds[*start] == TokKind::LParen
            && dyck.match_idx[*start] as usize == *end - 1
        {
            *start += 1;
            *end -= 1;
        }
    };
    strip_parens(&mut start, &mut end);
    let mut address = None;
    if start < end && tokens.kinds[start] == TokKind::Amp {
        start += 1;
        strip_parens(&mut start, &mut end);
        // Keep `&(T[]){...}[i].field` anchored to the full unnamed array.
        let tail = end;
        while end > start {
            if tokens.kinds[end - 1] == TokKind::RBracket {
                end = dyck.match_idx[end - 1] as usize;
            } else if end >= start + 2
                && tokens.kinds[end - 1] == TokKind::Ident
                && tokens.kinds[end - 2] == TokKind::Dot
            {
                end -= 2;
            } else {
                break;
            }
        }
        address = Some(end..tail);
        strip_parens(&mut start, &mut end);
    }
    if start >= end || tokens.kinds[start] != TokKind::LParen {
        return None;
    }
    let brace = dyck.match_idx[start] as usize + 1;
    (brace < end
        && tokens.kinds[brace] == TokKind::LBrace
        && dyck.match_idx[brace] as usize == end - 1)
        .then_some(CompoundInitSpan {
            ty_start: start + 1,
            brace,
            address,
        })
}

/// Parse the compound literal's type, completing an omitted outer array
/// dimension from the initializer (including sparse designators).
fn compound_init_type(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    brace: usize,
    types: &mut HirTypeTable,
) -> Result<TypeId, String> {
    let end = brace - 1;
    let omitted = (start..end)
        .find(|&k| dyck.depth[k] == dyck.depth[start] && tokens.kinds[k] == TokKind::LBracket)
        .filter(|&k| dyck.match_idx[k] as usize == k + 1);
    let known = types.known_type_names();
    let spec = if let Some(open) = omitted {
        let mut elem = TokTable::default();
        for i in (start..open).chain(open + 2..end) {
            elem.push(
                tokens.kinds[i],
                tokens.offsets[i] as usize,
                tokens.lengths[i] as usize,
                tokens.flags[i],
            );
        }
        try_parse_type_slice(src, &elem, 0, elem.len(), &known)
    } else {
        try_parse_type_slice(src, tokens, start, end, &known)
    }
    .ok_or_else(|| "invalid compound literal type".to_string())?;
    let ty = types.resolve_parsed_type(&spec, &FxHashMap::default())?;
    if omitted.is_none() {
        return Ok(ty);
    }
    let len = deduce_unsized_array_bound(
        src,
        tokens,
        dyck,
        brace,
        dyck.match_idx[brace] as usize + 1,
        ty,
        types,
    )?;
    let len = checked_c_array_bound(ty, i64::from(len), false, types)?;
    Ok(types.intern_array(ty, len))
}

/// Preserve long components exactly (including 0.1L, signed zeros and the
/// full exponent range). Compose disjoint real and imaginary literals without
/// rounding the wide component through a host f64. Like scalar long double,
/// do not silently fold arbitrary extended arithmetic at double precision.
fn const_long_pair(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    tree: &ExprCartesianTree,
    node: u32,
    types: &HirTypeTable,
    sym_ty: SymTypeResolver<'_>,
) -> Result<[u128; 2], String> {
    use crate::expr_ansv::{
        ImaginaryLit, LongDoubleLitVal, f128_bits_from_f64, f128_bits_from_int,
    };
    let sign = 1u128 << if types.is_aapcs64() { 127 } else { 79 };
    let wide = |v: LongDoubleLitVal| {
        if types.is_aapcs64() {
            v.binary128
        } else {
            v.x87.bits()
        }
    };
    // Binary128 and x87 have the same exponent bias. Every double or 64-bit
    // integer fits exactly, so rebiasing and rounding are unnecessary.
    let bits = |v: u128| {
        if types.is_aapcs64() {
            return v;
        }
        let exp = v >> 112;
        (exp << 64) | (u128::from(exp & 0x7fff != 0) << 63) | ((v >> 49) & ((1 << 63) - 1))
    };
    let eval = |n| const_long_pair(src, tokens, dyck, tree, n, types, sym_ty);
    if node == NO_EXPR {
        return Err("missing operand in long double _Complex initializer".into());
    }
    let idx = node as usize;
    let (lhs, rhs) = (tree.left[idx], tree.right[idx]);
    match &tree.kinds[idx] {
        ExprNodeKind::Imaginary(ImaginaryLit::Long(v)) => return Ok([0, wide(*v)]),
        ExprNodeKind::LongDoubleLit(v) => return Ok([wide(*v), 0]),
        ExprNodeKind::Cast(spec) => {
            let t = types
                .clone()
                .resolve_parsed_type(spec, &FxHashMap::default())?;
            if types.is_long_complex(t) {
                return eval(rhs);
            }
            if types.is_long_double(t) {
                return Ok([eval(rhs)?[0], 0]);
            }
        }
        ExprNodeKind::Call if matches!(&tree.kinds[lhs as usize], ExprNodeKind::Ident(s) if s == "__builtin_complex") =>
        {
            let ty = infer_const_sizeof_expr_type(
                src,
                tokens,
                dyck,
                tree,
                node,
                &mut types.clone(),
                sym_ty,
            )?;
            if types.is_long_complex(ty) {
                let args = tree.collect_call_args(node);
                return Ok([eval(args[0])?[0], eval(args[1])?[0]]);
            }
        }
        ExprNodeKind::Unary(UnaryExprOp::Plus) => return eval(rhs),
        ExprNodeKind::Unary(op @ (UnaryExprOp::Neg | UnaryExprOp::BitNot)) => {
            let ty = infer_const_sizeof_expr_type(
                src,
                tokens,
                dyck,
                tree,
                rhs,
                &mut types.clone(),
                sym_ty,
            )?;
            if types.is_long_double(ty) || types.is_long_complex(ty) {
                let [a, b] = eval(rhs)?;
                return Ok([
                    if *op == UnaryExprOp::Neg { a ^ sign } else { a },
                    if types.is_long_complex(ty) {
                        b ^ sign
                    } else {
                        0
                    },
                ]);
            }
        }
        ExprNodeKind::Binary(BinExprOp::Mul) => {
            let ty = infer_const_sizeof_expr_type(
                src,
                tokens,
                dyck,
                tree,
                node,
                &mut types.clone(),
                sym_ty,
            )?;
            if types.is_long_complex(ty) {
                let one = bits(f128_bits_from_f64(1.0));
                for (imag, real) in [(lhs, rhs), (rhs, lhs)] {
                    let a = eval(imag)?;
                    let b = eval(real)?;
                    if a[0] == 0 && a[1] == one && b[1] == 0 {
                        return Ok([b[0] & sign, b[0]]);
                    }
                }
            }
        }
        ExprNodeKind::Binary(op @ (BinExprOp::Add | BinExprOp::Sub)) => {
            let ty = infer_const_sizeof_expr_type(
                src,
                tokens,
                dyck,
                tree,
                node,
                &mut types.clone(),
                sym_ty,
            )?;
            if types.is_long_complex(ty) {
                let a = eval(lhs)?;
                let b = eval(rhs)?;
                let mut out = [0; 2];
                for i in 0..2 {
                    out[i] = if b[i] & !sign == 0 {
                        a[i]
                    } else if a[i] & !sign == 0 {
                        b[i] ^ if *op == BinExprOp::Sub { sign } else { 0 }
                    } else {
                        return Err(
                            "unsupported long double arithmetic in static _Complex initializer"
                                .into(),
                        );
                    };
                }
                return Ok(out);
            }
        }
        _ => {}
    }
    let v = eval_const_node(src, tokens, dyck, tree, node, types, sym_ty)?;
    if let ConstVal::Int {
        bits: n,
        is_unsigned,
        ..
    } = v
    {
        return Ok([bits(f128_bits_from_int(n, is_unsigned)), 0]);
    }
    Ok([
        bits(f128_bits_from_f64(v.as_f64()?)),
        bits(f128_bits_from_f64(v.imaginary())),
    ])
}

fn pack_const_initializer(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    end: usize,
    ty: TypeId,
    byte_off: usize,
    types: &mut HirTypeTable,
    buf: &mut [u8],
    relocs: &mut Vec<DataReloc>,
    strs: &mut InitPool<'_>,
) -> Result<(), String> {
    if start >= end {
        return Ok(());
    }
    if let Some(span) = compound_init_span(tokens, dyck, start, end) {
        let brace = span.brace;
        let lit = compound_init_type(src, tokens, dyck, span.ty_start, brace, types)?;
        let after = dyck.match_idx[brace] as usize + 1;
        // GNU C permits direct initialization from a same-type compound literal.
        if span.address.is_none() && types.same_c_type(ty, lit) {
            return pack_const_initializer(
                src, tokens, dyck, brace, after, ty, byte_off, types, buf, relocs, strs,
            );
        }
        // Array-to-pointer decay (or explicit &): materialize distinct static
        // storage with its own alignment, bytes and nested data relocations.
        if matches!(types.get(ty), HirType::Ptr(_))
            && (span.address.is_some() || matches!(types.get(lit), HirType::Array { .. }))
        {
            if !strs.file_scope {
                return Err("address of block-scope compound literal is not constant".into());
            }
            let addend = if let Some(range) = span.address {
                let (_, place) = resolve_const_designator_chain(
                    src, tokens, dyck, lit, 0, range.start, range.end, types,
                )?;
                let ConstInitPlace::Typed { byte_off, .. } = place else {
                    return Err("cannot take the address of a bit-field".into());
                };
                byte_off as i64
            } else {
                0
            };
            let size = types.size_of(lit);
            let mut bytes = vec![0; size as usize];
            let mut refs = Vec::new();
            pack_const_initializer(
                src, tokens, dyck, brace, after, lit, 0, types, &mut bytes, &mut refs, strs,
            )?;
            let name = format!(".Lgpucc.literal.{}.{}", strs.owner, strs.literals.len());
            relocs.push(DataReloc {
                offset: byte_off as u64,
                symbol: name.clone(),
                addend,
            });
            strs.literals.push(HirGlobalVar {
                name,
                ty: lit,
                linkage: SymLinkage::Local,
                section: GlobalSectionKind::Data,
                size,
                align: types.align_of(lit),
                init_bytes: bytes,
                relocs: refs,
            });
            return Ok(());
        }
        return Err("incompatible types in compound literal initializer".into());
    }
    if let Some(elem) = types.complex_elem(ty) {
        let (s, e) = if tokens.kinds[start] == TokKind::LBrace {
            let items = split_brace_init_items(tokens, dyck, start);
            if items.is_empty() {
                return Ok(());
            }
            items[0]
        } else {
            (start, end)
        };
        let size = types.size_of(elem) as usize;
        if types.is_long_double(elem) {
            let tree = parse_expr_ansv(
                src,
                tokens,
                dyck,
                s,
                e,
                &types.known_type_names(),
                &[],
                &SequentialBackend,
            )?;
            check_complex_ordering(src, tokens, dyck, &tree, types, strs.sym_ty)?;
            let parts = const_long_pair(src, tokens, dyck, &tree, tree.root, types, strs.sym_ty)?;
            for (index, bits) in parts.into_iter().enumerate() {
                let off = byte_off + index * size;
                buf[off..off + size].copy_from_slice(&bits.to_le_bytes());
            }
        } else {
            let cv = eval_const_val_tokens_with_syms(src, tokens, dyck, s, e, types, strs.sym_ty)?;
            for (index, v) in [cv.as_f64()?, cv.imaginary()].into_iter().enumerate() {
                let off = byte_off + index * size;
                if elem == HirTypeTable::F32 {
                    buf[off..off + size].copy_from_slice(&(v as f32).to_le_bytes());
                } else {
                    buf[off..off + size].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        return Ok(());
    }
    match types.get(ty).clone() {
        HirType::Array { elem, len } => {
            if len == 0 && !is_empty_brace_initializer(tokens, dyck, start, end) {
                return Err(FLEXIBLE_ARRAY_INIT_ERR.to_string());
            }
            let is_char_elem = matches!(types.get(elem), HirType::I8 | HirType::U8);
            if is_char_elem
                && let Some(s) = decode_concatenated_string_tokens(src, tokens, start, end)
            {
                let sb = string_literal_bytes(&s);
                let copy_n = sb.len().min(len as usize);
                buf[byte_off..byte_off + copy_n].copy_from_slice(&sb[..copy_n]);
                return Ok(());
            }
            if tokens.kinds[start] != TokKind::LBrace {
                return Err("array initializer must be `{...}` or string literal".to_string());
            }
            let items = split_brace_init_items(tokens, dyck, start);
            if is_char_elem
                && items.len() == 1
                && let Some(s) =
                    decode_concatenated_string_tokens(src, tokens, items[0].0, items[0].1)
            {
                let sb = string_literal_bytes(&s);
                let copy_n = sb.len().min(len as usize);
                buf[byte_off..byte_off + copy_n].copy_from_slice(&sb[..copy_n]);
                return Ok(());
            }
            let elem_sz = types.size_of(elem) as usize;
            let elem_is_sub_agg = types.complex_elem(elem).is_none()
                && matches!(types.get(elem), HirType::Array { .. } | HirType::Struct(_));
            let elem_is_char_arr = matches!(
                types.get(elem),
                HirType::Array { elem: ce, .. } if matches!(types.get(*ce), HirType::I8 | HirType::U8)
            );

            let mut cur_idx = 0usize;
            let mut item_i = 0usize;
            while item_i < items.len() {
                let (is, ie) = items[item_i];
                if let Some(eq_tok) = split_item_designator_eq(tokens, dyck, is, ie) {
                    let (first_ord, place) =
                        resolve_const_designator_chain(src, tokens, dyck, ty, byte_off, is, eq_tok, types)?;
                    pack_const_place(
                        src,
                        tokens,
                        dyck,
                        eq_tok + 1,
                        ie,
                        place,
                        types,
                        buf,
                        relocs,
                        strs,
                    )?;
                    cur_idx = first_ord + 1;
                    item_i += 1;
                    continue;
                }
                if cur_idx >= len as usize {
                    break;
                }
                let is_str_for_char_arr = elem_is_char_arr
                    && decode_concatenated_string_tokens(src, tokens, is, ie).is_some();
                if elem_is_sub_agg
                    && tokens.kinds[is] != TokKind::LBrace
                    && !is_str_for_char_arr
                    && compound_init_span(tokens, dyck, is, ie).is_none()
                {
                    let mut leaves = Vec::new();
                    collect_const_leaf_places(elem, byte_off + cur_idx * elem_sz, types, &mut leaves);
                    if leaves.is_empty() {
                        item_i += 1;
                    } else {
                        for leaf in leaves {
                            if item_i >= items.len() {
                                break;
                            }
                            let (ls, le) = items[item_i];
                            if split_item_designator_eq(tokens, dyck, ls, le).is_some()
                                || tokens.kinds[ls] == TokKind::LBrace
                            {
                                break;
                            }
                            pack_const_place(src, tokens, dyck, ls, le, leaf, types, buf, relocs, strs)?;
                            item_i += 1;
                        }
                    }
                    cur_idx += 1;
                    continue;
                }
                pack_const_initializer(
                    src,
                    tokens,
                    dyck,
                    is,
                    ie,
                    elem,
                    byte_off + cur_idx * elem_sz,
                    types,
                    buf,
                    relocs,
                    strs,
                )?;
                cur_idx += 1;
                item_i += 1;
            }
            Ok(())
        }
        HirType::Vector { .. } if types.is_long_double(ty) => {
            let bits = eval_const_long_double_bits(src, tokens, dyck, start, end, ty, types)?;
            buf[byte_off..byte_off + 16].copy_from_slice(&bits.to_le_bytes());
            Ok(())
        }
        HirType::Vector { elem, lanes } => {
            // An aggregate's `{0}` can reach a vector by brace elision.
            if end == start + 1 && tokens.text(src, start) == "0" {
                buf[byte_off..byte_off + types.size_of(ty) as usize].fill(0);
                return Ok(());
            }
            if tokens.kinds[start] != TokKind::LBrace {
                return Err("vector global initializer must be `{...}`".to_string());
            }
            let items = split_brace_init_items(tokens, dyck, start);
            if items.len() > lanes as usize {
                return Err(format!(
                    "too many elements in {lanes}-lane vector initializer"
                ));
            }
            let elem_sz = types.size_of(elem) as usize;
            for (idx, &(is, ie)) in items.iter().enumerate() {
                pack_const_initializer(
                    src,
                    tokens,
                    dyck,
                    is,
                    ie,
                    elem,
                    byte_off + idx * elem_sz,
                    types,
                    buf,
                    relocs,
                    strs,
                )?;
            }
            Ok(())
        }
        HirType::Struct(sid) => {
            if tokens.kinds[start] != TokKind::LBrace {
                return Err("struct/union initializer must be `{...}`".to_string());
            }
            let items = split_brace_init_items(tokens, dyck, start);
            let sdef = types.structs[sid.0 as usize].clone();
            let max_members = if sdef.is_union {
                sdef.member_order.len().min(1)
            } else {
                sdef.member_order.len()
            };

            let mut cur_ord = 0usize;
            let mut item_i = 0usize;
            while item_i < items.len() {
                let (is, ie) = items[item_i];
                if let Some(eq_tok) = split_item_designator_eq(tokens, dyck, is, ie) {
                    let (first_ord, place) =
                        resolve_const_designator_chain(src, tokens, dyck, ty, byte_off, is, eq_tok, types)?;
                    pack_const_place(
                        src,
                        tokens,
                        dyck,
                        eq_tok + 1,
                        ie,
                        place,
                        types,
                        buf,
                        relocs,
                        strs,
                    )?;
                    cur_ord = first_ord + 1;
                    item_i += 1;
                    continue;
                }
                if cur_ord >= max_members {
                    break;
                }
                match sdef.member_order[cur_ord] {
                    HirAggMemberRef::RegularField(fidx) => {
                        let fty = sdef.fields[fidx as usize].1;
                        let foff = byte_off + sdef.layout.field_offsets[fidx as usize] as usize;
                        let f_is_sub_agg = types.complex_elem(fty).is_none()
                            && matches!(types.get(fty), HirType::Array { .. } | HirType::Struct(_));
                        let f_is_char_arr = matches!(
                            types.get(fty),
                            HirType::Array { elem: ce, .. } if matches!(types.get(*ce), HirType::I8 | HirType::U8)
                        );
                        let is_str_for_char_arr = f_is_char_arr
                            && decode_concatenated_string_tokens(src, tokens, is, ie).is_some();
                        if f_is_sub_agg && tokens.kinds[is] != TokKind::LBrace && !is_str_for_char_arr
                            && compound_init_span(tokens, dyck, is, ie).is_none()
                        {
                            let mut leaves = Vec::new();
                            collect_const_leaf_places(fty, foff, types, &mut leaves);
                            if leaves.is_empty() {
                                item_i += 1;
                            } else {
                                for leaf in leaves {
                                    if item_i >= items.len() {
                                        break;
                                    }
                                    let (ls, le) = items[item_i];
                                    if split_item_designator_eq(tokens, dyck, ls, le).is_some()
                                        || tokens.kinds[ls] == TokKind::LBrace
                                    {
                                        break;
                                    }
                                    pack_const_place(
                                        src, tokens, dyck, ls, le, leaf, types, buf, relocs, strs,
                                    )?;
                                    item_i += 1;
                                }
                            }
                        } else {
                            pack_const_initializer(
                                src, tokens, dyck, is, ie, fty, foff, types, buf, relocs, strs,
                            )?;
                            item_i += 1;
                        }
                    }
                    HirAggMemberRef::Bitfield(bidx) => {
                        pack_const_place(
                            src,
                            tokens,
                            dyck,
                            is,
                            ie,
                            ConstInitPlace::Bitfield {
                                sid,
                                bf_idx: bidx as usize,
                                struct_byte_off: byte_off,
                            },
                            types,
                            buf,
                            relocs,
                            strs,
                        )?;
                        item_i += 1;
                    }
                }
                cur_ord += 1;
            }
            Ok(())
        }
        scalar_ty => {
            let (s, e) = if tokens.kinds[start] == TokKind::LBrace {
                let items = split_brace_init_items(tokens, dyck, start);
                if items.is_empty() {
                    return Ok(());
                }
                items[0]
            } else {
                (start, end)
            };
            let cv = eval_const_val_tokens_with_syms(src, tokens, dyck, s, e, types, strs.sym_ty)?;
            match scalar_ty {
                HirType::Bool => {
                    buf[byte_off] = u8::from(cv.truthy());
                }
                HirType::I8 | HirType::U8 => {
                    buf[byte_off] = cv.as_i64()? as u8;
                }
                HirType::I16 | HirType::U16 => {
                    let b = (cv.as_i64()? as u16).to_le_bytes();
                    buf[byte_off..byte_off + 2].copy_from_slice(&b);
                }
                HirType::I32 | HirType::U32 => {
                    let b = (cv.as_i64()? as u32).to_le_bytes();
                    buf[byte_off..byte_off + 4].copy_from_slice(&b);
                }
                HirType::F32 => {
                    let f = cv.as_f64()? as f32;
                    buf[byte_off..byte_off + 4].copy_from_slice(&f.to_bits().to_le_bytes());
                }
                HirType::F64 => {
                    let d = cv.as_f64()?;
                    buf[byte_off..byte_off + 8].copy_from_slice(&d.to_bits().to_le_bytes());
                }
                HirType::I64 | HirType::U64 | HirType::Ptr(_) | HirType::FnPtr(_) => match cv {
                    ConstVal::SymAddr { symbol, addend, .. } => {
                        relocs.push(DataReloc {
                            offset: byte_off as u64,
                            symbol,
                            addend,
                        });
                    }
                    ConstVal::StrAddr(text) => {
                        relocs.push(DataReloc {
                            offset: byte_off as u64,
                            symbol: strs.intern(text),
                            addend: 0,
                        });
                    }
                    ConstVal::WideStrAddr { unit_bytes, bytes } => {
                        relocs.push(DataReloc {
                            offset: byte_off as u64,
                            symbol: strs.intern_wide(unit_bytes, bytes),
                            addend: 0,
                        });
                    }
                    other => {
                        let b = (other.as_i64()? as u64).to_le_bytes();
                        buf[byte_off..byte_off + 8].copy_from_slice(&b);
                    }
                },
                HirType::Void
                | HirType::Array { .. }
                | HirType::Struct(_)
                | HirType::Vector { .. } => {}
            }
            Ok(())
        }
    }
}
