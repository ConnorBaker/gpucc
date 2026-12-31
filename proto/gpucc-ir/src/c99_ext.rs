//! C99 / C11 Language Extensions for `gpucc-ir`:
//! - Complete scalar types (`_Bool`/`bool`, `uint8_t`, `int16_t`, `uint16_t`, `uint32_t`, `double` `F64`,
//!   `size_t`, `uintptr_t`, `intptr_t`, `ptrdiff_t`) & C99 usual arithmetic conversions.
//! - `typedef`, `enum` (named & anonymous), `union` (offset-0 aligned layout), fixed-size arrays,
//!   and function pointer declarators (`int (*fn)(int, int)`).
//! - Compile-time constant expression evaluation & global `.data` / `.bss` / `.rodata` initializer packing.
//! - Core GCC builtins (`__builtin_expect`, `__builtin_clz*`, `__builtin_ctz*`, `__builtin_popcount*`,
//!   `__builtin_bswap*`, `__atomic_load_n`, `__atomic_store_n`, `__atomic_fetch_add`, `__sync_synchronize`).

use std::collections::HashMap;

use crate::algebra::{ComputeBackend, SequentialBackend};
use crate::dyck::DyckTree;
use crate::expr_ansv::{
    decode_string_literal, parse_expr_ansv, string_literal_bytes, try_parse_type_slice, BinExprOp, ExprCartesianTree,
    ExprNodeKind, IntLitVal, ParsedTypeSpec, UnaryExprOp, NO_EXPR,
};
use crate::hir::{
    DataReloc, GlobalSectionKind, HirGlobalVar, HirType, HirTypeTable, SymLinkage, TypeId,
};
use crate::lexer::{TokKind, TokTable};

/// Bit-manipulation intrinsic sub-opcode packed into `MirInst::aux` for `MirOp::BitIntrinsic`.
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitIntrinsicKind {
    Clz32 = 0,
    Clz64 = 1,
    Ctz32 = 2,
    Ctz64 = 3,
    Popcnt32 = 4,
    Popcnt64 = 5,
    Bswap32 = 6,
    Bswap64 = 7,
}

impl BitIntrinsicKind {
    pub fn from_u16(v: u16) -> Self {
        match v {
            0 => Self::Clz32,
            1 => Self::Clz64,
            2 => Self::Ctz32,
            3 => Self::Ctz64,
            4 => Self::Popcnt32,
            5 => Self::Popcnt64,
            6 => Self::Bswap32,
            _ => Self::Bswap64,
        }
    }

    pub fn eval_const(self, val: i64) -> i64 {
        match self {
            Self::Clz32 => (val as u32).leading_zeros() as i64,
            Self::Clz64 => (val as u64).leading_zeros() as i64,
            Self::Ctz32 => (val as u32).trailing_zeros() as i64,
            Self::Ctz64 => (val as u64).trailing_zeros() as i64,
            Self::Popcnt32 => (val as u32).count_ones() as i64,
            Self::Popcnt64 => (val as u64).count_ones() as i64,
            Self::Bswap32 => ((val as u32).swap_bytes()) as i64,
            Self::Bswap64 => ((val as u64).swap_bytes()) as i64,
        }
    }
}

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
    )
}

pub fn resolve_builtin_c99_type(name: &str) -> Option<TypeId> {
    match name {
        "void" => Some(HirTypeTable::VOID),
        "__builtin_va_list" => Some(HirTypeTable::U64),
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
    if end < start + 5 || tokens.kinds[end - 1] != TokKind::RParen {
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
    if tokens.kinds[lp2] != TokKind::LParen {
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
        let is_sep = i == inner_end || (tokens.kinds[i] == TokKind::Comma && depth == 0);
        if is_sep {
            if i <= seg_start {
                return None;
            }
            if seg_start + 1 == i && tokens.kinds[seg_start] == TokKind::Ellipsis {
                variadic = true;
            } else if let Some(spec) =
                try_parse_type_slice(src, tokens, seg_start, i, known_type_names)
            {
                params.push(spec);
            } else if i > seg_start + 1 && tokens.kinds[i - 1] == TokKind::Ident {
                let spec = try_parse_type_slice(src, tokens, seg_start, i - 1, known_type_names)?;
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

#[derive(Clone, Debug)]
pub struct ParsedDeclarator {
    pub name: String,
    pub ty: TypeId,
    /// `Some(elem_ty)` when declared as `T name[]` without an explicit bound (for `int a[] = {1,2,3}` or `int f(int a[])`).
    pub unsized_array_elem: Option<TypeId>,
    pub is_const: bool,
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
    type_subst: &HashMap<String, TypeId>,
) -> Result<Option<ParsedDeclarator>, String> {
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
    type_subst: &HashMap<String, TypeId>,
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
                            if len_val <= 0 {
                                return Err(format!(
                                    "array dimension must be positive, got {len_val}"
                                ));
                            }
                            ty = types.intern_array(ty, len_val as u32);
                        }
                    }
                    return Ok(Some(ParsedDeclarator {
                        name: var_name,
                        ty,
                        unsized_array_elem: unsized_outer,
                        is_const: const_after_star,
                    }));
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

    // 3. Standard declarator `Type name` in `start..decl_end`.
    if decl_end <= start + 1 {
        return Ok(None);
    }
    let name_tok = decl_end - 1;
    if tokens.kinds[name_tok] != TokKind::Ident {
        return Ok(None);
    }
    let Some(base_spec) = try_parse_type_slice(src, tokens, start, name_tok, &known_types) else {
        return Ok(None);
    };
    let mut ty = types.resolve_parsed_type(&base_spec, type_subst)?;
    let var_name = tokens.text(src, name_tok).to_string();
    let is_const = object_is_const(start, name_tok);

    if bracket_spans.is_empty() {
        return Ok(Some(ParsedDeclarator {
            name: var_name,
            ty,
            unsized_array_elem: None,
            is_const,
        }));
    }

    let mut array_dims: Vec<Option<u32>> = Vec::with_capacity(bracket_spans.len());
    for &(lbr, rbr) in &bracket_spans {
        if lbr + 1 == rbr {
            array_dims.push(None);
        } else {
            let len_val = eval_const_int_tokens(src, tokens, dyck, lbr + 1, rbr, types)?;
            if len_val <= 0 {
                return Err(format!("array dimension must be positive, got {len_val}"));
            }
            array_dims.push(Some(len_val as u32));
        }
    }

    // Apply dimensions from innermost (first pushed = rightmost `[C]`) to outermost (last pushed = leftmost `[R]`).
    let mut unsized_outer = None;
    for (pos, dim_opt) in array_dims.iter().enumerate() {
        let is_outermost = pos + 1 == array_dims.len();
        match dim_opt {
            Some(len) => {
                ty = types.intern_array(ty, *len);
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

/// Parse `{ field1; field2; ... }` of a `struct` or `union` definition.
pub fn parse_aggregate_fields(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    open_brace: usize,
    types: &mut HirTypeTable,
    type_subst: &HashMap<String, TypeId>,
) -> Result<Vec<(String, TypeId)>, String> {
    let close_brace = dyck.match_idx[open_brace] as usize;
    let inner_d = dyck.depth[open_brace] + 1;
    let mut f_idx = open_brace + 1;
    let mut fields = Vec::new();

    while f_idx < close_brace {
        if tokens.kinds[f_idx] == TokKind::Semi {
            f_idx += 1;
            continue;
        }
        let mut semi = f_idx;
        while semi < close_brace
            && !(tokens.kinds[semi] == TokKind::Semi && dyck.depth[semi] == inner_d)
        {
            semi += 1;
        }
        if semi > f_idx {
            // Check if there are top-level commas (`int x, y;`) or a single declarator (`int (*fn)(int, int);`).
            let mut commas = Vec::new();
            for k in f_idx..semi {
                if tokens.kinds[k] == TokKind::Comma && dyck.depth[k] == inner_d {
                    commas.push(k);
                }
            }
            if commas.is_empty() {
                let decl = parse_c99_declarator(src, tokens, dyck, f_idx, semi, types, type_subst)?
                    .ok_or_else(|| {
                        format!(
                            "invalid field declaration `{}`",
                            slice_tokens_text(src, tokens, f_idx, semi)
                        )
                    })?;
                fields.push((decl.name, decl.ty));
            } else {
                // Multi-field declaration `BaseType a, *b, arr[4];`: extract base type before first field name!
                let first_end = commas[0];
                let first_decl =
                    parse_c99_declarator(src, tokens, dyck, f_idx, first_end, types, type_subst)?
                        .ok_or_else(|| "invalid multi-field declaration".to_string())?;
                // Base type tokens precede any `*` / name in `f_idx..first_end`.
                let mut base_end = first_end - 1;
                while base_end > f_idx && tokens.kinds[base_end - 1] == TokKind::RBracket {
                    base_end = dyck.match_idx[base_end - 1] as usize;
                }
                if tokens.kinds[base_end] == TokKind::Ident {
                    while base_end > f_idx
                        && matches!(
                            tokens.kinds[base_end - 1],
                            TokKind::Star | TokKind::KwConst | TokKind::KwVolatile
                        )
                    {
                        base_end -= 1;
                    }
                }
                let known = types.known_type_names();
                let base_spec = try_parse_type_slice(src, tokens, f_idx, base_end, &known)
                    .ok_or_else(|| "invalid base type in multi-field struct decl".to_string())?;
                let base_ty = types.resolve_parsed_type(&base_spec, type_subst)?;

                fields.push((first_decl.name, first_decl.ty));
                for (ci, &cpos) in commas.iter().enumerate() {
                    let seg_s = cpos + 1;
                    let seg_e = commas.get(ci + 1).copied().unwrap_or(semi);
                    let (sub_name, sub_ty) =
                        parse_sub_declarator_with_base(src, tokens, dyck, seg_s, seg_e, base_ty, types)?;
                    fields.push((sub_name, sub_ty));
                }
            }
        }
        f_idx = semi + 1;
    }
    Ok(fields)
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
        if tokens.kinds[i] != TokKind::LBracket {
            return Err(format!("unexpected token after `{name}`"));
        }
        let rbr = dyck.match_idx[i] as usize;
        let len_val = eval_const_int_tokens(src, tokens, dyck, i + 1, rbr, types)?;
        if len_val <= 0 {
            return Err(format!("array size must be > 0 on `{name}`"));
        }
        dims.push(len_val as u32);
        i = rbr + 1;
    }
    for &len in dims.iter().rev() {
        ty = types.intern_array(ty, len);
    }
    Ok((name, ty))
}

/// Parse `enum [Tag] { A [= expr], B, ... }` starting at `enum_tok` (`TokKind::KwEnum`),
/// returning `(enum_TypeId (I32), token_after_closing_brace)`.
pub fn parse_enum_def(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    enum_tok: usize,
    types: &mut HirTypeTable,
) -> Result<(TypeId, usize), String> {
    let n = tokens.len();
    let mut i = enum_tok + 1;
    if i < n && tokens.kinds[i] == TokKind::Ident {
        let tag = tokens.text(src, i).to_string();
        types.register_enum_tag(tag);
        i += 1;
    }
    if i >= n || tokens.kinds[i] != TokKind::LBrace {
        return Err("expected `{` in `enum` definition".to_string());
    }
    let open_brace = i;
    let close_brace = dyck.match_idx[open_brace] as usize;
    let inner_d = dyck.depth[open_brace] + 1;

    let mut cur = open_brace + 1;
    let mut next_val: i64 = 0;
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
            let val = if cur + 1 < comma {
                if tokens.kinds[cur + 1] != TokKind::Assign {
                    return Err(format!("expected `=` after enumerator `{ename}`"));
                }
                eval_const_int_tokens(src, tokens, dyck, cur + 2, comma, types)?
            } else {
                next_val
            };
            types.register_enum_const(ename, val);
            next_val = val.wrapping_add(1);
        }
        cur = comma + 1;
    }

    Ok((HirTypeTable::I32, close_brace + 1))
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
    type_subst: &HashMap<String, TypeId>,
    anon_counter: &mut u32,
    backend: &B,
) -> Result<usize, String> {
    let base_d = dyck.depth[typedef_tok];
    let mut cur = typedef_tok + 1;
    while cur < limit && matches!(tokens.kinds[cur], TokKind::KwConst | TokKind::KwVolatile) {
        cur += 1;
    }
    if cur >= limit {
        return Err("incomplete `typedef`".to_string());
    }

    // Case A: `typedef struct [Tag] { ... } [*...] Alias;` or `typedef union [Tag] { ... } [*...] Alias;`
    if matches!(tokens.kinds[cur], TokKind::KwStruct | TokKind::KwUnion) {
        let is_union = tokens.kinds[cur] == TokKind::KwUnion;
        let has_inline_body = (cur + 1 < limit && tokens.kinds[cur + 1] == TokKind::LBrace)
            || (cur + 2 < limit
                && tokens.kinds[cur + 1] == TokKind::Ident
                && tokens.kinds[cur + 2] == TokKind::LBrace);
        if has_inline_body {
            let (tag_name, open_brace) = if tokens.kinds[cur + 1] == TokKind::Ident {
                (tokens.text(src, cur + 1).to_string(), cur + 2)
            } else {
                let id = *anon_counter;
                *anon_counter += 1;
                (format!("__anon_agg_{id}"), cur + 1)
            };
            let close_brace = dyck.match_idx[open_brace] as usize;
            let fields =
                parse_aggregate_fields(src, tokens, dyck, open_brace, types, type_subst)?;
            let base_tid = if is_union {
                types.register_union(tag_name, fields)
            } else {
                types.register_struct(tag_name, fields, backend)
            };
            let semi = find_top_semi(tokens, dyck, close_brace + 1, limit, base_d)?;
            let (alias_name, alias_ty) = parse_sub_declarator_with_base(
                src,
                tokens,
                dyck,
                close_brace + 1,
                semi,
                base_tid,
                types,
            )?;
            types.register_typedef(alias_name, alias_ty);
            return Ok(semi + 1);
        }
    }

    // Case B: `typedef enum [Tag] { ... } Alias;`
    if tokens.kinds[cur] == TokKind::KwEnum {
        let has_inline_body = (cur + 1 < limit && tokens.kinds[cur + 1] == TokKind::LBrace)
            || (cur + 2 < limit
                && tokens.kinds[cur + 1] == TokKind::Ident
                && tokens.kinds[cur + 2] == TokKind::LBrace);
        if has_inline_body {
            let (enum_ty, after_brace) = parse_enum_def(src, tokens, dyck, cur, types)?;
            let semi = find_top_semi(tokens, dyck, after_brace, limit, base_d)?;
            let (alias_name, alias_ty) = parse_sub_declarator_with_base(
                src,
                tokens,
                dyck,
                after_brace,
                semi,
                enum_ty,
                types,
            )?;
            types.register_typedef(alias_name, alias_ty);
            return Ok(semi + 1);
        }
    }

    // Case C: General `typedef <declarator>;` (e.g. `typedef unsigned long size_t;`, `typedef int (*fn_t)(int, int);`, `typedef int vec4_t[4];`)
    let semi = find_top_semi(tokens, dyck, typedef_tok + 1, limit, base_d)?;
    let decl = parse_c99_declarator(
        src,
        tokens,
        dyck,
        typedef_tok + 1,
        semi,
        types,
        type_subst,
    )?
    .ok_or_else(|| {
        format!(
            "invalid `typedef` declaration `{}`",
            slice_tokens_text(src, tokens, typedef_tok, semi)
        )
    })?;
    types.register_typedef(decl.name, decl.ty);
    Ok(semi + 1)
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
            Self::F64(d) => Ok(*d as i64),
            Self::SymAddr { symbol, .. } => Err(format!(
                "symbol address `&{symbol}` is not an integer constant expression"
            )),
            Self::StrAddr(_) => {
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
            Self::F64(d) => Ok(*d),
            Self::SymAddr { symbol, .. } => Err(format!(
                "symbol address `&{symbol}` cannot initialize floating constant"
            )),
            Self::StrAddr(_) => {
                Err("string literal address cannot initialize floating constant".to_string())
            }
        }
    }

    /// C truth value (`!= 0`) of an arithmetic constant; address constants are never null.
    fn truthy(&self) -> bool {
        match self {
            Self::Int { bits, .. } => *bits != 0,
            Self::F32(f) => *f != 0.0,
            Self::F64(d) => *d != 0.0,
            Self::SymAddr { .. } | Self::StrAddr(_) => true,
        }
    }

    fn is_float(&self) -> bool {
        matches!(self, Self::F32(_) | Self::F64(_))
    }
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
    eval_const_node(&tree, tree.root, types, sym_ty)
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
            ConstVal::SymAddr { .. } | ConstVal::StrAddr(_) => Ok(inner),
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
                ConstVal::StrAddr(_) => Ok(inner),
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

fn eval_const_node(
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
        ExprNodeKind::StringLit(s) => Ok(ConstVal::StrAddr(s.clone())),
        ExprNodeKind::Ident(name) => {
            if let Some(&v) = types.enum_consts.get(name) {
                Ok(ConstVal::int32(v))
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
            let tid = tmp_types.resolve_parsed_type(spec, &HashMap::new())?;
            Ok(ConstVal::int(tmp_types.size_of(tid) as i64, true, true))
        }
        ExprNodeKind::Cast(spec) => {
            let mut tmp_types = types.clone();
            let tid = tmp_types.resolve_parsed_type(spec, &HashMap::new())?;
            let inner = eval_const_node(tree, tree.right[node as usize], types, sym_ty)?;
            const_cast_to(inner, tid, &tmp_types)
        }
        ExprNodeKind::Unary(uop) => {
            let rhs = tree.right[node as usize];
            match uop {
                UnaryExprOp::AddrOf => match &tree.kinds[rhs as usize] {
                    // `&object` / `&function`: pointer to the WHOLE object.
                    ExprNodeKind::Ident(sym) => Ok(ConstVal::SymAddr {
                        symbol: sym.clone(),
                        addend: 0,
                        stride: sym_ty(sym)
                            .map(|t| types.size_of(t).max(1) as i64)
                            .unwrap_or(1),
                    }),
                    // `&array[i]`: element address, scaled by the element size.
                    ExprNodeKind::Index => {
                        let base = eval_const_node(tree, tree.left[rhs as usize], types, sym_ty)?;
                        let idx =
                            eval_const_node(tree, tree.right[rhs as usize], types, sym_ty)?.as_i64()?;
                        match base {
                            ConstVal::SymAddr {
                                symbol,
                                addend,
                                stride,
                            } => Ok(ConstVal::SymAddr {
                                symbol,
                                addend: addend + idx * stride,
                                stride,
                            }),
                            _ => Err("unsupported `&expr[i]` in constant expression".to_string()),
                        }
                    }
                    _ => eval_const_node(tree, rhs, types, sym_ty),
                },
                // `*fn_name` designates the function itself, which decays right back to its address.
                UnaryExprOp::Deref => match eval_const_node(tree, rhs, types, sym_ty)? {
                    v @ ConstVal::SymAddr { .. } => Ok(v),
                    _ => Err("unsupported dereference in constant expression".to_string()),
                },
                UnaryExprOp::Neg => match eval_const_node(tree, rhs, types, sym_ty)? {
                    ConstVal::Int {
                        bits,
                        is_unsigned,
                        is_long,
                    } => Ok(ConstVal::int(bits.wrapping_neg(), is_unsigned, is_long)),
                    ConstVal::F32(f) => Ok(ConstVal::F32(-f)),
                    ConstVal::F64(d) => Ok(ConstVal::F64(-d)),
                    ConstVal::SymAddr { .. } | ConstVal::StrAddr(_) => {
                        Err("cannot negate symbol address".to_string())
                    }
                },
                UnaryExprOp::BitNot => match eval_const_node(tree, rhs, types, sym_ty)? {
                    ConstVal::Int {
                        bits,
                        is_unsigned,
                        is_long,
                    } => Ok(ConstVal::int(!bits, is_unsigned, is_long)),
                    _ => Err("invalid operand to `~` in constant expression".to_string()),
                },
                UnaryExprOp::LogNot => {
                    let v = eval_const_node(tree, rhs, types, sym_ty)?;
                    Ok(ConstVal::int32(i64::from(!v.truthy())))
                }
                UnaryExprOp::SizeofExpr => {
                    if let ExprNodeKind::StringLit(s) = &tree.kinds[rhs as usize] {
                        return Ok(ConstVal::int((s.chars().count() + 1) as i64, true, true));
                    }
                    Err("sizeof(runtime_expr) not supported in top-level constant".to_string())
                }
                _ => Err(format!("unsupported unary op `{uop:?}` in constant expression")),
            }
        }
        ExprNodeKind::TernaryCond => {
            let cond = eval_const_node(tree, tree.left[node as usize], types, sym_ty)?.truthy();
            let colon = tree.right[node as usize];
            if colon == NO_EXPR || !matches!(tree.kinds[colon as usize], ExprNodeKind::TernaryColon)
            {
                return Err("malformed ternary in constant expression".to_string());
            }
            let lv = eval_const_node(tree, tree.left[colon as usize], types, sym_ty)?;
            let rv = eval_const_node(tree, tree.right[colon as usize], types, sym_ty)?;
            // The result has the common type of BOTH arms (C99 §6.5.15p5): `1 ? -1 : 0U` is unsigned.
            match (&lv, &rv) {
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
                    let chosen = if cond { lv.as_i64()? } else { rv.as_i64()? };
                    Ok(ConstVal::int(chosen, u, l))
                }
                _ if lv.is_float() || rv.is_float() => {
                    let chosen = if cond { &lv } else { &rv };
                    if matches!(lv, ConstVal::F64(_)) || matches!(rv, ConstVal::F64(_)) {
                        Ok(ConstVal::F64(chosen.as_f64()?))
                    } else {
                        Ok(ConstVal::F32(chosen.as_f64()? as f32))
                    }
                }
                _ => Ok(if cond { lv } else { rv }),
            }
        }
        ExprNodeKind::Binary(bop) => {
            let lv = eval_const_node(tree, tree.left[node as usize], types, sym_ty)?;
            // `&&` / `||` only need truth values (and may mix integer and floating operands).
            if matches!(bop, BinExprOp::LogAnd | BinExprOp::LogOr) {
                let rv = eval_const_node(tree, tree.right[node as usize], types, sym_ty)?;
                let r = if *bop == BinExprOp::LogAnd {
                    lv.truthy() && rv.truthy()
                } else {
                    lv.truthy() || rv.truthy()
                };
                return Ok(ConstVal::int32(i64::from(r)));
            }
            let rv = eval_const_node(tree, tree.right[node as usize], types, sym_ty)?;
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
    has_extern: bool,
    linkage: SymLinkage,
    types: &mut HirTypeTable,
    globals: &mut Vec<HirGlobalVar>,
) -> Result<(), String> {
    let base_d = dyck.depth[decl_start];
    let commas: Vec<usize> = (decl_start..semi)
        .filter(|&k| dyck.depth[k] == base_d && tokens.kinds[k] == TokKind::Comma)
        .collect();
    let first_end = commas.first().copied().unwrap_or(semi);
    let first = parse_one_global(
        src, tokens, dyck, decl_start, first_end, None, has_extern, linkage, types, globals,
    )?;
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
    let base_spec = try_parse_type_slice(src, tokens, decl_start, base_end, &known).ok_or_else(|| {
        format!(
            "invalid base type in multi-variable global declaration `{}`",
            slice_tokens_text(src, tokens, decl_start, semi)
        )
    })?;
    let base_ty = types.resolve_parsed_type(&base_spec, &HashMap::new())?;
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
            has_extern,
            linkage,
            types,
            globals,
        )?;
        globals.push(g);
    }
    Ok(())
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
    has_extern: bool,
    linkage: SymLinkage,
    types: &mut HirTypeTable,
    anon_strings: &mut Vec<HirGlobalVar>,
) -> Result<HirGlobalVar, String> {
    let base_d = dyck.depth[decl_start];
    let mut eq_pos = None;
    for k in decl_start..semi {
        if dyck.depth[k] == base_d && tokens.kinds[k] == TokKind::Assign {
            eq_pos = Some(k);
            break;
        }
    }
    let lhs_end = eq_pos.unwrap_or(semi);
    let empty_subst = HashMap::new();
    let mut decl = if let Some((base_ty, base_is_const)) = sub_base {
        let (name, ty) =
            parse_sub_declarator_with_base(src, tokens, dyck, decl_start, lhs_end, base_ty, types)?;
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
            unsized_array_elem: None,
            is_const,
        }
    } else {
        parse_c99_declarator(src, tokens, dyck, decl_start, lhs_end, types, &empty_subst)?
            .ok_or_else(|| {
                format!(
                    "invalid global declaration `{}`",
                    slice_tokens_text(src, tokens, decl_start, semi)
                )
            })?
    };

    // Resolve unsized array `T arr[]`:
    if let Some(elem_ty) = decl.unsized_array_elem {
        if let Some(eq) = eq_pos {
            let init_s = eq + 1;
            if init_s < semi && tokens.kinds[init_s] == TokKind::LBrace {
                let items = split_brace_init_items(tokens, dyck, init_s);
                let len = items.len().max(1) as u32;
                decl.ty = types.intern_array(elem_ty, len);
            } else if init_s < semi && tokens.kinds[init_s] == TokKind::StringLit {
                let s = decode_string_literal(tokens.text(src, init_s));
                decl.ty = types.intern_array(elem_ty, (s.chars().count() + 1) as u32);
            } else {
                return Err(format!(
                    "unsized global array `{}` requires brace or string initializer",
                    decl.name
                ));
            }
        } else if has_extern {
            // `extern int g_arr[];` -> treat size as 0 (resolved by defining TU), type as `Array(elem, 0)` or `1`
            decl.ty = types.intern_array(elem_ty, 1);
        } else {
            return Err(format!("tentative unsized array `{}` missing bound", decl.name));
        }
    }

    let total_size = types.size_of(decl.ty).max(1);
    let align = types.align_of(decl.ty).max(1);

    if has_extern && eq_pos.is_none() {
        return Ok(HirGlobalVar {
            name: decl.name,
            ty: decl.ty,
            linkage: SymLinkage::Global,
            section: GlobalSectionKind::Extern,
            size: 0,
            align,
            init_bytes: Vec::new(),
            relocs: Vec::new(),
        });
    }

    let mut init_bytes = vec![0u8; total_size as usize];
    let mut relocs = Vec::new();

    if let Some(eq) = eq_pos {
        let mut str_pool: Vec<String> = Vec::new();
        let prior_globals: &[HirGlobalVar] = anon_strings;
        let own_name = decl.name.as_str();
        let own_ty = decl.ty;
        let sym_ty = |name: &str| -> Option<TypeId> {
            if name == own_name {
                // Self-reference: `struct Node g = { &g };`
                return Some(own_ty);
            }
            prior_globals.iter().rev().find(|g| g.name == name).map(|g| g.ty)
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
            &mut StrPool {
                owner: &decl.name,
                strings: &mut str_pool,
                sym_ty: &sym_ty,
            },
        )?;
        // Each string literal whose ADDRESS initializes a pointer (`const char *p = "text";`,
        // `char *names[] = { "a", "b" };`) becomes an anonymous local `.rodata` object.
        for (idx, s) in str_pool.iter().enumerate() {
            let mut bytes = string_literal_bytes(s);
            bytes.push(0);
            anon_strings.push(HirGlobalVar {
                name: StrPool::symbol_name(&decl.name, idx),
                ty: {
                    let char_ty = types.plain_char();
                    types.intern_array(char_ty, bytes.len() as u32)
                },
                linkage: SymLinkage::Local,
                section: GlobalSectionKind::Rodata,
                size: bytes.len() as u32,
                align: 1,
                init_bytes: bytes,
                relocs: Vec::new(),
            });
        }
    }

    let all_zero = relocs.is_empty() && init_bytes.iter().all(|&b| b == 0);
    let section = if decl.is_const && relocs.is_empty() {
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

/// String literals whose address is taken inside one global's initializer.
struct StrPool<'a> {
    owner: &'a str,
    strings: &'a mut Vec<String>,
    /// Types of the file-scope objects declared before `owner` (for scaling address constants).
    sym_ty: SymTypeResolver<'a>,
}

impl StrPool<'_> {
    /// Assembler-local (`.L`) symbol naming the `idx`-th pooled string of global `owner`.
    fn symbol_name(owner: &str, idx: usize) -> String {
        format!(".Lgpucc.str.{owner}.{idx}")
    }

    fn intern(&mut self, s: String) -> String {
        let idx = self.strings.len();
        self.strings.push(s);
        Self::symbol_name(self.owner, idx)
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_const_initializer(
    src: &str,
    tokens: &TokTable,
    dyck: &DyckTree,
    start: usize,
    end: usize,
    ty: TypeId,
    byte_off: usize,
    types: &HirTypeTable,
    buf: &mut [u8],
    relocs: &mut Vec<DataReloc>,
    strs: &mut StrPool<'_>,
) -> Result<(), String> {
    if start >= end {
        return Ok(());
    }
    match types.get(ty).clone() {
        HirType::Array { elem, len } => {
            if tokens.kinds[start] == TokKind::StringLit
                && matches!(types.get(elem), HirType::I8 | HirType::U8)
            {
                let s = decode_string_literal(tokens.text(src, start));
                let sb = string_literal_bytes(&s);
                let copy_n = sb.len().min(len as usize);
                buf[byte_off..byte_off + copy_n].copy_from_slice(&sb[..copy_n]);
                return Ok(());
            }
            if tokens.kinds[start] != TokKind::LBrace {
                return Err("array initializer must be `{...}` or string literal".to_string());
            }
            let items = split_brace_init_items(tokens, dyck, start);
            let elem_sz = types.size_of(elem) as usize;
            for (idx, &(is, ie)) in items.iter().take(len as usize).enumerate() {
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
        HirType::Vector { elem, lanes } => {
            if tokens.kinds[start] != TokKind::LBrace {
                return Err("vector global initializer must be `{...}`".to_string());
            }
            let items = split_brace_init_items(tokens, dyck, start);
            let elem_sz = types.size_of(elem) as usize;
            for (idx, &(is, ie)) in items.iter().take(lanes as usize).enumerate() {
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
            let max_items = if sdef.is_union {
                1
            } else {
                sdef.fields.len()
            };
            for (idx, &(is, ie)) in items.iter().take(max_items).enumerate() {
                let fty = sdef.fields[idx].1;
                let foff = sdef.layout.field_offsets[idx] as usize;
                pack_const_initializer(
                    src,
                    tokens,
                    dyck,
                    is,
                    ie,
                    fty,
                    byte_off + foff,
                    types,
                    buf,
                    relocs,
                    strs,
                )?;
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
                    buf[byte_off] = u8::from(cv.as_i64()? != 0);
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
