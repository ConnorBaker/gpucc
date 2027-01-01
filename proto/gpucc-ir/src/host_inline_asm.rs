//! Direct `gpucc-as` Host Inline `asm(...)` & Top-Level `asm("...")` Lowering,
//! GNU `__asm__("sym")` Linkage Renaming, and Passive CUDA Weak Registration Stubs.
//!
//! Lowers function-level `MirInlineAsm` statements and top-level `asm("...")` blocks directly
//! into a structured [`gpucc_as::Module`] via [`gpucc_as::assemble_module`] so
//! [`crate::elf_obj::Elf64ObjectBuilder`] fuses host IR and assembly into ONE unified ELF64
//! `ET_REL` `.o` in a single serialization pass.

use std::collections::HashMap;

use gpucc_as::inline::{InlineOperand, expand_inline_template};
use gpucc_as::{Arch as AsArch, Module as AssembledModule, assemble_module};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::TargetArch;
use crate::algebra::SequentialBackend;
use crate::cuda_abi::PTX_INLINE_ASM_PREFIX;
use crate::dyck::analyze_delimiters;
use crate::elf_obj::{EM_AARCH64, EM_X86_64, Elf64ObjectBuilder};
use crate::hir::{GlobalSectionKind, HirInlineAsm, HirModule};
use crate::lexer::{TokKind, TokTable, lex_source};
use crate::mir::{MirFunc, MirInlineAsm, MirModule, MirOp, MirType};

/// Prefix for synthesized TU-local host inline-asm helper stubs (`STB_LOCAL`, `< sh_info`).
pub const HOST_INLINE_ASM_STUB_PREFIX: &str = "__gpucc_host_iasm_";

pub fn map_as_arch(ir_arch: TargetArch) -> Result<AsArch, String> {
    match ir_arch {
        TargetArch::AArch64 => Ok(AsArch::Aarch64),
        TargetArch::X86_64 => Ok(AsArch::X86_64),
        TargetArch::Ptx => {
            Err("`gpucc-as` requires host architecture `AArch64` or `X86_64`".to_string())
        }
    }
}

fn is_gp_int_or_ptr(ty: MirType) -> bool {
    matches!(
        ty,
        MirType::I8
            | MirType::U8
            | MirType::I16
            | MirType::U16
            | MirType::I32
            | MirType::U32
            | MirType::I64
            | MirType::U64
            | MirType::Ptr
    )
}

fn fnv1a_64(seed: &str, extra: u64) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let extra_bytes = extra.to_le_bytes();
    for &b in seed.as_bytes().iter().chain(extra_bytes.iter()) {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn itanium_symbol_matches_unqualified(sym: &str, unqual: &str) -> bool {
    if sym == unqual {
        return true;
    }
    let len_prefix = format!("{}{}", unqual.len(), unqual);
    if let Some(rest) = sym.strip_prefix("_Z") {
        if rest.starts_with(&len_prefix) {
            return true;
        }
        if let Some(nested) = rest.strip_prefix('N') && nested.contains(&format!("{len_prefix}E"))
        {
            return true;
        }
    }
    false
}

/// Apply GNU `__asm__("target_sym")` declaration/definition symbol renames across all functions,
/// call targets, externs, globals, relocations, and `.init_array`/`.fini_array` entries.
pub fn apply_asm_symbol_renames(
    host_mir: &mut MirModule,
    exact_renames: &HashMap<String, String>,
    cxx_unqual_renames: &[(String, String)],
) -> Result<(), String> {
    if exact_renames.is_empty() && cxx_unqual_renames.is_empty() {
        return Ok(());
    }
    let mut eff: FxHashMap<String, String> = exact_renames
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();

    if !cxx_unqual_renames.is_empty() {
        let mut all_syms: Vec<String> = Vec::new();
        let mut seen: FxHashSet<String> = FxHashSet::default();
        let mut rec = |s: &str| {
            if seen.insert(s.to_string()) {
                all_syms.push(s.to_string());
            }
        };
        for f in &host_mir.funcs {
            rec(&f.name);
            f.call_symbols.iter().for_each(|cs| rec(cs));
        }
        host_mir.externs.iter().for_each(|e| rec(&e.name));
        for g in &host_mir.globals {
            rec(&g.name);
            g.relocs.iter().for_each(|r| rec(&r.symbol));
        }
        for (unqual, target_sym) in cxx_unqual_renames {
            let matches: Vec<&String> = all_syms
                .iter()
                .filter(|s| itanium_symbol_matches_unqualified(s, unqual))
                .collect();
            if matches.len() > 1 {
                return Err(format!(
                    "ambiguous `__asm__(\"{target_sym}\")` label on overloaded C++ declaration `{unqual}`"
                ));
            }
            if let Some(m) = matches.first() {
                eff.insert((*m).clone(), target_sym.clone());
            }
        }
    }
    if eff.is_empty() {
        return Ok(());
    }

    let rename = |s: &mut String| {
        if let Some(n) = eff.get(s) {
            *s = n.clone();
        }
    };
    for f in &mut host_mir.funcs {
        rename(&mut f.name);
        f.call_symbols.iter_mut().for_each(&rename);
    }
    host_mir.externs.iter_mut().for_each(|e| rename(&mut e.name));
    let mut seen_ext: FxHashSet<String> = FxHashSet::default();
    host_mir.externs.retain(|e| seen_ext.insert(e.name.clone()));
    for g in &mut host_mir.globals {
        rename(&mut g.name);
        g.relocs.iter_mut().for_each(|r| rename(&mut r.symbol));
    }
    host_mir.init_array_funcs.iter_mut().for_each(&rename);
    host_mir.ctors.iter_mut().for_each(|c| rename(&mut c.func_name));
    host_mir.dtors.iter_mut().for_each(|d| rename(&mut d.func_name));
    Ok(())
}

fn skip_c_string_encoding_prefix(bytes: &[u8], i: usize) -> usize {
    let rem = &bytes[i..];
    if rem.starts_with(b"u8\"") || rem.starts_with(b"u8R\"(") {
        i + 2
    } else if matches!(rem.first(), Some(b'L' | b'u' | b'U'))
        && (rem.get(1) == Some(&b'"') || rem.get(1..4) == Some(b"R\"("))
    {
        i + 1
    } else {
        i
    }
}

/// Unescape one or more C Phase-5/6 concatenated string literal segments (`"seg1" /*...*/ "seg2"`
/// or `R"delim(...)delim"`) in a single state-machine pass: `\"` inside a literal unescapes to `"`,
/// while an unescaped `"` closes the current literal and scans whitespace/comments to the next `"`.
pub fn decode_concatenated_c_string_literals(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut buf: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0usize;

    while i < bytes.len() {
        i = skip_c_string_encoding_prefix(bytes, i);
        if i >= bytes.len() {
            break;
        }
        // C++11 / GNU raw string literal `R"delim(...)delim"`
        if bytes[i] == b'R'
            && bytes.get(i + 1) == Some(&b'"')
            && let Some(rel_lp) = bytes[i + 2..].iter().position(|&b| b == b'(')
        {
            let delim = &bytes[i + 2..i + 2 + rel_lp];
            let body_start = i + 2 + rel_lp + 1;
            let mut end_pat = Vec::with_capacity(delim.len() + 2);
            end_pat.push(b')');
            end_pat.extend_from_slice(delim);
            end_pat.push(b'"');
            if let Some(rel_end) = bytes[body_start..]
                .windows(end_pat.len())
                .position(|w| w == end_pat.as_slice())
            {
                buf.extend_from_slice(&bytes[body_start..body_start + rel_end]);
                i = body_start + rel_end + end_pat.len();
                continue;
            }
        }
        if bytes[i] != b'"' {
            if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
                i += 2;
                while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                    i += 1;
                }
                i = (i + 2).min(bytes.len());
            } else if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'/') {
                i += 2;
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            } else {
                i += 1;
            }
            continue;
        }

        i += 1; // opening `"`
        while i < bytes.len() && bytes[i] != b'"' {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                if bytes[i + 1] == b'\n' {
                    i += 2;
                    continue;
                }
                if bytes[i + 1] == b'\r' && bytes.get(i + 2) == Some(&b'\n') {
                    i += 3;
                    continue;
                }
                i += 1;
                match bytes[i] {
                    b'n' => {
                        buf.push(b'\n');
                        i += 1;
                    }
                    b't' => {
                        buf.push(b'\t');
                        i += 1;
                    }
                    b'r' => {
                        buf.push(b'\r');
                        i += 1;
                    }
                    b'a' => {
                        buf.push(0x07);
                        i += 1;
                    }
                    b'b' => {
                        buf.push(0x08);
                        i += 1;
                    }
                    b'f' => {
                        buf.push(0x0c);
                        i += 1;
                    }
                    b'v' => {
                        buf.push(0x0b);
                        i += 1;
                    }
                    b'e' | b'E' => {
                        buf.push(0x1b);
                        i += 1;
                    }
                    b'\\' => {
                        buf.push(b'\\');
                        i += 1;
                    }
                    b'"' => {
                        buf.push(b'"');
                        i += 1;
                    }
                    b'\'' => {
                        buf.push(b'\'');
                        i += 1;
                    }
                    b'?' => {
                        buf.push(b'?');
                        i += 1;
                    }
                    b'0'..=b'7' => {
                        let mut val = (bytes[i] - b'0') as u32;
                        i += 1;
                        for _ in 0..2 {
                            if i < bytes.len() && (b'0'..=b'7').contains(&bytes[i]) {
                                val = (val << 3) | ((bytes[i] - b'0') as u32);
                                i += 1;
                            } else {
                                break;
                            }
                        }
                        buf.push((val & 0xff) as u8);
                    }
                    b'x' => {
                        i += 1;
                        let mut val = 0u32;
                        let mut saw = false;
                        while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                            let d = (bytes[i] as char).to_digit(16).unwrap_or(0);
                            val = (val << 4) | d;
                            saw = true;
                            i += 1;
                        }
                        if saw {
                            buf.push((val & 0xff) as u8);
                        } else {
                            buf.push(b'x');
                        }
                    }
                    b'u' | b'U' => {
                        let digits = if bytes[i] == b'U' { 8 } else { 4 };
                        if i + digits < bytes.len()
                            && bytes[i + 1..=i + digits].iter().all(|c| c.is_ascii_hexdigit())
                        {
                            let hex_s = std::str::from_utf8(&bytes[i + 1..=i + digits]).unwrap_or("0");
                            if let Ok(cp) = u32::from_str_radix(hex_s, 16)
                                && let Some(ch) = char::from_u32(cp)
                            {
                                let mut tmp = [0u8; 4];
                                buf.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                                i += 1 + digits;
                                continue;
                            }
                        }
                        buf.push(bytes[i]);
                        i += 1;
                    }
                    other => {
                        buf.push(other);
                        i += 1;
                    }
                }
            } else {
                buf.push(bytes[i]);
                i += 1;
            }
        }
        if i < bytes.len() && bytes[i] == b'"' {
            i += 1; // closing `"`
        }
    }

    match String::from_utf8(buf) {
        Ok(s) => s,
        Err(e) => e.into_bytes().into_iter().map(|b| b as char).collect(),
    }
}

fn legacy_decode_c_string_token(raw: &str) -> String {
    if let Some(rest) = raw.strip_prefix("R\"(")
        && let Some(body) = rest.strip_suffix(")\"")
    {
        return body.to_string();
    }
    let inner = raw
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(raw);
    let mut out = String::with_capacity(inner.len());
    let b = inner.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        if b[i] == b'\\' && i + 1 < b.len() {
            let c = match b[i + 1] {
                b'n' => '\n',
                b't' => '\t',
                b'r' => '\r',
                b'0' => '\0',
                b'\\' => '\\',
                b'"' => '"',
                other => other as char,
            };
            out.push(c);
            i += 2;
        } else {
            out.push(b[i] as char);
            i += 1;
        }
    }
    out
}

fn extract_c_fn_header_name<'a>(
    src: &'a str,
    tokens: &TokTable,
    dyck: &crate::dyck::DyckTree,
    decl_start: usize,
    lbrace: usize,
) -> Option<&'a str> {
    let is_skip_kw = |s: &str| {
        matches!(
            s,
            "__attribute__"
                | "__attribute"
                | "__declspec"
                | "_Alignas"
                | "typeof"
                | "__typeof"
                | "__typeof__"
        )
    };
    let mut k = decl_start;
    while k < lbrace {
        if dyck.depth[k] == 0 && tokens.kinds[k] == TokKind::Ident {
            let ident = tokens.text(src, k);
            if is_skip_kw(ident) && k + 1 < lbrace && tokens.kinds[k + 1] == TokKind::LParen {
                k = (dyck.match_idx[k + 1] as usize) + 1;
                continue;
            }
        }
        if dyck.depth[k] == 0 && tokens.kinds[k] == TokKind::LParen {
            if k > decl_start && tokens.kinds[k - 1] == TokKind::Ident {
                return Some(tokens.text(src, k - 1));
            }
            let rp = (dyck.match_idx[k] as usize).min(lbrace);
            let mut m = k + 1;
            while m + 1 < rp {
                if tokens.kinds[m] == TokKind::Ident && tokens.kinds[m + 1] == TokKind::LParen {
                    let inner_id = tokens.text(src, m);
                    if !is_skip_kw(inner_id) {
                        return Some(inner_id);
                    }
                    m = (dyck.match_idx[m + 1] as usize) + 1;
                    continue;
                }
                m += 1;
            }
            return None;
        }
        k += 1;
    }
    None
}

/// Repair C11 `HirInlineAsm::template` strings directly from the raw `TokKind::StringLit` spans
/// using [`decode_concatenated_c_string_literals`] before `\"` escapes inside single literals can
/// collide with C Phase-6 adjacent string literal boundaries.
pub fn repair_hir_c_inline_asm_templates(
    hir: &mut HirModule,
    sources: &[(&str, &str)],
    prelexed: Option<&[TokTable]>,
) {
    if !hir.funcs.iter().any(|f| !f.inline_asms.is_empty()) {
        return;
    }
    struct FnAsmBlock {
        fn_name: Option<String>,
        asms: Vec<(String, String)>,
        used: bool,
    }

    let seq = SequentialBackend;
    let mut blocks: Vec<FnAsmBlock> = Vec::new();
    for (tu_idx, &(_, src)) in sources.iter().enumerate() {
        let owned_toks;
        let tokens = match prelexed.and_then(|p| p.get(tu_idx)) {
            Some(t) => t,
            None => {
                owned_toks = lex_source(src, &seq);
                &owned_toks
            }
        };
        let Ok(dyck) = analyze_delimiters(tokens, &seq) else {
            continue;
        };
        let n = tokens.len();
        let mut decl_start = 0usize;
        let mut i = 0usize;
        while i < n {
            if dyck.depth[i] == 0 {
                if tokens.kinds[i] == TokKind::Semi {
                    decl_start = i + 1;
                    i += 1;
                    continue;
                }
                if tokens.kinds[i] == TokKind::LBrace {
                    let rb = (dyck.match_idx[i] as usize).min(n);
                    let mut cur = i + 1;
                    let mut asms: Vec<(String, String)> = Vec::new();
                    while cur < rb {
                        if tokens.kinds[cur] == TokKind::KwAsm {
                            let mut p = cur + 1;
                            if p < rb && tokens.kinds[p] == TokKind::KwVolatile {
                                p += 1;
                            }
                            if p < rb && tokens.kinds[p] == TokKind::LParen {
                                let rp = (dyck.match_idx[p] as usize).min(rb);
                                let mut s_idx = p + 1;
                                let mut legacy = String::new();
                                let mut clean = String::new();
                                let mut saw = false;
                                while s_idx < rp && tokens.kinds[s_idx] == TokKind::StringLit {
                                    saw = true;
                                    let raw = tokens.text(src, s_idx);
                                    legacy.push_str(&legacy_decode_c_string_token(raw));
                                    clean.push_str(&decode_concatenated_c_string_literals(raw));
                                    s_idx += 1;
                                }
                                if saw && rp + 1 < rb && tokens.kinds[rp + 1] == TokKind::Semi {
                                    asms.push((legacy, clean));
                                    cur = rp + 2;
                                    continue;
                                }
                            }
                        }
                        cur += 1;
                    }
                    if !asms.is_empty() {
                        let fn_name = extract_c_fn_header_name(src, tokens, &dyck, decl_start, i)
                            .map(str::to_string);
                        blocks.push(FnAsmBlock {
                            fn_name,
                            asms,
                            used: false,
                        });
                    }
                    decl_start = rb + 1;
                    i = rb + 1;
                    continue;
                }
            }
            i += 1;
        }
    }

    for func in &mut hir.funcs {
        if func.inline_asms.is_empty() {
            continue;
        }
        let exact_match = blocks
            .iter()
            .position(|b| {
                !b.used
                    && b.fn_name.as_deref() == Some(func.name.as_str())
                    && b.asms.len() == func.inline_asms.len()
                    && func
                        .inline_asms
                        .iter()
                        .zip(&b.asms)
                        .all(|(h, (leg, _))| h.template == *leg)
            })
            .or_else(|| {
                blocks.iter().position(|b| {
                    !b.used
                        && b.asms.len() == func.inline_asms.len()
                        && func
                            .inline_asms
                            .iter()
                            .zip(&b.asms)
                            .all(|(h, (leg, _))| h.template == *leg)
                })
            });
        if let Some(bi) = exact_match {
            blocks[bi].used = true;
            for (h, (_, clean)) in func.inline_asms.iter_mut().zip(&blocks[bi].asms) {
                h.template.clone_from(clean);
            }
        }
    }
}

pub fn has_unlowered_inline_asms(host_mir: &MirModule) -> bool {
    host_mir.funcs.iter().any(|f| {
        !f.inline_asms.is_empty()
            && f.call_symbols
                .iter()
                .any(|s| s.starts_with(PTX_INLINE_ASM_PREFIX))
    })
}

/// Auto-lower any unlowered `MirFunc::inline_asms` in `module` when `asm_module` was not already
/// pre-lowered by the caller (enabling standalone `gpucc_ir::compile_to_target` inline-asm support).
pub fn ensure_mir_inline_asms_lowered<'a>(
    hir: Option<&HirModule>,
    module: &'a MirModule,
    asm_module: Option<&'a AssembledModule>,
    arch: TargetArch,
    seed: &str,
    scratch: &'a mut Option<(MirModule, AssembledModule)>,
) -> Result<(&'a MirModule, Option<&'a AssembledModule>), String> {
    if asm_module.is_none() && has_unlowered_inline_asms(module) {
        let mut copy = module.clone();
        if let Some(m) = lower_tu_host_asm_module(hir, &mut copy, &[], arch, seed)? {
            let slot = scratch.insert((copy, m));
            return Ok((&slot.0, Some(&slot.1)));
        }
    }
    Ok((module, asm_module))
}

/// Lower function-level `MirInlineAsm` statements and top-level `asm("...")` blocks directly
/// into an in-memory [`gpucc_as::Module`] via [`gpucc_as::assemble_module`].
pub fn lower_tu_host_asm_module(
    hir_module: Option<&HirModule>,
    host_mir: &mut MirModule,
    top_level_asms: &[String],
    ir_arch: TargetArch,
    tu_seed: &str,
) -> Result<Option<AssembledModule>, String> {
    let has_fn_asm = has_unlowered_inline_asms(host_mir);
    if !has_fn_asm && top_level_asms.is_empty() {
        return Ok(None);
    }
    let as_arch = map_as_arch(ir_arch)?;
    let tu_hash = fnv1a_64(tu_seed, host_mir.content_fingerprint());
    let mut asm_src = String::new();

    for top in top_level_asms {
        asm_src.push_str(top);
        if !asm_src.ends_with('\n') {
            asm_src.push('\n');
        }
    }
    if has_fn_asm {
        for (fi, func) in host_mir.funcs.iter_mut().enumerate() {
            if func.inline_asms.is_empty() {
                continue;
            }
            let hir_fn = hir_module.and_then(|hm| hm.funcs.iter().find(|hf| hf.name == func.name));
            for k in 0..func.inline_asms.len() {
                let old_sym = format!("{PTX_INLINE_ASM_PREFIX}{k}");
                if !func.call_symbols.iter().any(|cs| cs == &old_sym) {
                    continue;
                }
                let unique_sym = format!("{HOST_INLINE_ASM_STUB_PREFIX}{tu_hash:016x}_{fi}_{k}");
                let hir_iasm = hir_fn.and_then(|hf| hf.inline_asms.get(k));
                let arg_tys = find_call_arg_types(func, &old_sym);
                for cs in &mut func.call_symbols {
                    if *cs == old_sym {
                        *cs = unique_sym.clone();
                    }
                }
                host_mir.externs.retain(|ext| ext.name != old_sym);
                asm_src.push_str(&synthesize_inline_asm_stub(
                    &unique_sym,
                    &func.name,
                    &func.inline_asms[k],
                    hir_iasm,
                    &arg_tys,
                    as_arch,
                )?);
            }
        }
    }
    assemble_module(&asm_src, as_arch)
        .map(Some)
        .map_err(|e| format!("host assembly error in `{tu_seed}`: {e}"))
}

fn find_call_arg_types(func: &MirFunc, target_sym: &str) -> Vec<MirType> {
    let Some(sym_id) = func.call_symbols.iter().position(|s| s == target_sym).map(|i| i as u32)
    else {
        return Vec::new();
    };
    let mut pending_args: Vec<MirType> = Vec::new();
    for inst in &func.insts {
        if inst.op == MirOp::CallArg {
            let idx = inst.aux as usize;
            if idx >= pending_args.len() {
                pending_args.resize(idx + 1, MirType::I64);
            }
            pending_args[idx] = inst.ty;
        } else if inst.op == MirOp::Call {
            if inst.src0 == sym_id {
                pending_args.truncate(inst.aux as usize);
                return pending_args;
            }
            pending_args.clear();
        }
    }
    Vec::new()
}

fn validate_host_inline_asm_constraints(
    fn_name: &str,
    iasm: &MirInlineAsm,
    hir_iasm: Option<&HirInlineAsm>,
    staged_arg_tys: &[MirType],
) -> Result<(), String> {
    if iasm.output_tys.iter().any(|&t| !is_gp_int_or_ptr(t)) {
        return Err(format!(
            "unsupported floating-point output operand in host inline `asm` in `{fn_name}` (only integer/pointer GP register operands are supported)"
        ));
    }
    if staged_arg_tys.iter().any(|&t| !is_gp_int_or_ptr(t)) {
        return Err(format!(
            "unsupported floating-point input operand in host inline `asm` in `{fn_name}` (only integer/pointer GP register operands are supported)"
        ));
    }
    if let Some(hasm) = hir_iasm {
        for (constr, _, _) in &hasm.outputs {
            let c = constr.trim();
            if !matches!(c, "=r" | "=&r" | "+r" | "+&r") {
                return Err(format!(
                    "unsupported host inline `asm` output constraint `{c}` in `{fn_name}` (supported: `=r`, `=&r`, `+r`, `+&r`)"
                ));
            }
        }
        for (constr, _) in &hasm.inputs {
            let c = constr.trim();
            if c != "r" {
                return Err(format!(
                    "unsupported host inline `asm` input constraint `{c}` in `{fn_name}` (supported: `r`)"
                ));
            }
        }
    }
    Ok(())
}

fn classify_aarch64_clobbers(
    fn_name: &str,
    clobbers: &[String],
    used_reg_families: &FxHashSet<&'static str>,
) -> Result<Vec<&'static str>, String> {
    const ALL_X: [&str; 31] = [
        "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13",
        "x14", "x15", "x16", "x17", "x18", "x19", "x20", "x21", "x22", "x23", "x24", "x25",
        "x26", "x27", "x28", "x29", "x30",
    ];
    let mut callee_saves: Vec<&'static str> = Vec::new();
    for raw in clobbers {
        let lower = raw.trim().trim_start_matches('%').to_ascii_lowercase();
        if matches!(lower.as_str(), "memory" | "cc") {
            continue;
        }
        if matches!(lower.as_str(), "sp" | "wsp" | "xzr" | "wzr") {
            return Err(format!(
                "unsupported stack/zero-register clobber `{raw}` in host inline `asm` in `{fn_name}`"
            ));
        }
        let reg_num = match lower.as_str() {
            "fp" => Some(29),
            "lr" => Some(30),
            "ip0" => Some(16),
            "ip1" => Some(17),
            _ => lower
                .strip_prefix(['x', 'w'])
                .and_then(|d| d.parse::<usize>().ok())
                .filter(|&n| n <= 30),
        };
        if let Some(n) = reg_num {
            if n == 18 {
                return Err(format!("unsupported platform register clobber `x18` in `{fn_name}`"));
            }
            let canon = ALL_X[n];
            if used_reg_families.contains(canon) {
                return Err(format!(
                    "inline `asm` clobber `{raw}` conflicts with allocated operand/scratch register `{canon}` in `{fn_name}`"
                ));
            }
            if n >= 19 && !callee_saves.contains(&canon) {
                callee_saves.push(canon);
            }
            continue;
        }
        if let Some(vn) = lower
            .strip_prefix(['v', 'q', 'd', 's', 'h', 'b'])
            .and_then(|d| d.parse::<usize>().ok())
            .filter(|&n| n <= 31)
        {
            if (8..=15).contains(&vn) {
                return Err(format!(
                    "callee-saved SIMD/FP register clobber `{raw}` is not supported in host inline `asm` in `{fn_name}`"
                ));
            }
            continue;
        }
        return Err(format!(
            "unknown or unsupported clobber `{raw}` in host inline `asm` in `{fn_name}`"
        ));
    }
    Ok(callee_saves)
}

fn classify_x86_64_clobbers(
    fn_name: &str,
    clobbers: &[String],
    used_reg_families: &FxHashSet<&'static str>,
) -> Result<Vec<&'static str>, String> {
    const FAMILIES: [(&str, &[&str], bool); 16] = [
        ("rax", &["rax", "eax", "ax", "al", "ah"], false),
        ("rcx", &["rcx", "ecx", "cx", "cl", "ch"], false),
        ("rdx", &["rdx", "edx", "dx", "dl", "dh"], false),
        ("rbx", &["rbx", "ebx", "bx", "bl", "bh"], true),
        ("rsp", &["rsp", "esp", "sp", "spl"], false),
        ("rbp", &["rbp", "ebp", "bp", "bpl"], true),
        ("rsi", &["rsi", "esi", "si", "sil"], false),
        ("rdi", &["rdi", "edi", "di", "dil"], false),
        ("r8", &["r8", "r8d", "r8w", "r8b"], false),
        ("r9", &["r9", "r9d", "r9w", "r9b"], false),
        ("r10", &["r10", "r10d", "r10w", "r10b"], false),
        ("r11", &["r11", "r11d", "r11w", "r11b"], false),
        ("r12", &["r12", "r12d", "r12w", "r12b"], true),
        ("r13", &["r13", "r13d", "r13w", "r13b"], true),
        ("r14", &["r14", "r14d", "r14w", "r14b"], true),
        ("r15", &["r15", "r15d", "r15w", "r15b"], true),
    ];
    let mut callee_saves: Vec<&'static str> = Vec::new();
    for raw in clobbers {
        let lower = raw.trim().trim_start_matches('%').to_ascii_lowercase();
        if matches!(lower.as_str(), "memory" | "cc" | "flags" | "dirflag" | "fpsr") {
            continue;
        }
        if let Some(&(canon, _, is_callee_saved)) =
            FAMILIES.iter().find(|(_, aliases, _)| aliases.contains(&lower.as_str()))
        {
            if canon == "rsp" {
                return Err(format!(
                    "unsupported stack-pointer clobber `{raw}` in host inline `asm` in `{fn_name}`"
                ));
            }
            if used_reg_families.contains(canon) {
                return Err(format!(
                    "inline `asm` clobber `{raw}` conflicts with allocated operand/scratch register `%{canon}` in `{fn_name}`"
                ));
            }
            if is_callee_saved && !callee_saves.contains(&canon) {
                callee_saves.push(canon);
            }
            continue;
        }
        if lower
            .strip_prefix("xmm")
            .or_else(|| lower.strip_prefix("ymm"))
            .or_else(|| lower.strip_prefix("zmm"))
            .and_then(|d| d.parse::<usize>().ok())
            .is_some_and(|n| n <= 31)
        {
            continue;
        }
        return Err(format!(
            "unknown or unsupported clobber `{raw}` in host inline `asm` in `{fn_name}`"
        ));
    }
    Ok(callee_saves)
}

fn synthesize_inline_asm_stub(
    sym_name: &str,
    fn_name: &str,
    iasm: &MirInlineAsm,
    hir_iasm: Option<&HirInlineAsm>,
    staged_arg_tys: &[MirType],
    arch: AsArch,
) -> Result<String, String> {
    validate_host_inline_asm_constraints(fn_name, iasm, hir_iasm, staged_arg_tys)?;
    let clobbers: &[String] = hir_iasm.map_or(&[], |h| h.clobbers.as_slice());
    let num_out = iasm.num_outputs as usize;
    let mut save_prologue = String::new();
    let mut prologue = String::new();
    let mut epilogue = String::new();
    let mut restore_epilogue = String::new();
    let mut operands: Vec<InlineOperand> = Vec::new();

    match arch {
        AsArch::Aarch64 => {
            // GCC/Clang AArch64 default `%0` substitutes 64-bit `xN`; `%w0` selects `wN`.
            const ARG_X: [&str; 8] = ["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"];
            const SCR_X: [&str; 4] = ["x9", "x10", "x11", "x12"];
            const SCR_W: [&str; 4] = ["w9", "w10", "w11", "w12"];
            const PTR_SAVE: [&str; 4] = ["x13", "x14", "x15", "x16"];
            let mut used_x: FxHashSet<&'static str> = FxHashSet::default();

            if num_out == 0 {
                if staged_arg_tys.len() > 8 {
                    return Err("inline asm supports up to 8 register arguments on AArch64".into());
                }
                for &rx in &ARG_X[..staged_arg_tys.len()] {
                    used_x.insert(rx);
                    operands.push(InlineOperand::new(rx));
                }
            } else if num_out == 1 {
                let rw = iasm.output_is_readwrite.first().copied().unwrap_or(false);
                used_x.insert("x0");
                operands.push(InlineOperand::new("x0"));
                if rw {
                    if staged_arg_tys.len() > 8 {
                        return Err(
                            "inline asm supports up to 8 register arguments on AArch64".into(),
                        );
                    }
                    for &rx in &ARG_X[1..staged_arg_tys.len()] {
                        used_x.insert(rx);
                        operands.push(InlineOperand::new(rx));
                    }
                } else {
                    if staged_arg_tys.len() > 7 {
                        return Err(
                            "inline asm supports up to 7 inputs with 1 output on AArch64".into(),
                        );
                    }
                    if !staged_arg_tys.is_empty() {
                        used_x.insert("x9");
                        prologue.push_str("  mov x9, x0\n");
                        operands.push(InlineOperand::new("x9"));
                        for &rx in &ARG_X[1..staged_arg_tys.len()] {
                            used_x.insert(rx);
                            operands.push(InlineOperand::new(rx));
                        }
                    }
                }
            } else {
                if num_out > 4 || staged_arg_tys.len() > 8 {
                    return Err(
                        "inline asm supports up to 4 pointer outputs and 8 total args on AArch64"
                            .into(),
                    );
                }
                for j in 0..num_out {
                    let (oty, ptr_in, ptr_saved) = (iasm.output_tys[j], ARG_X[j], PTR_SAVE[j]);
                    used_x.insert(SCR_X[j]);
                    used_x.insert(ptr_saved);
                    prologue.push_str(&format!("  mov {ptr_saved}, {ptr_in}\n"));
                    if iasm.output_is_readwrite.get(j).copied().unwrap_or(false) {
                        let (ld, reg) = match oty {
                            MirType::I8 => ("ldrsb", SCR_W[j]),
                            MirType::U8 => ("ldrb", SCR_W[j]),
                            MirType::I16 => ("ldrsh", SCR_W[j]),
                            MirType::U16 => ("ldrh", SCR_W[j]),
                            MirType::I32 | MirType::U32 => ("ldr", SCR_W[j]),
                            _ => ("ldr", SCR_X[j]),
                        };
                        prologue.push_str(&format!("  {ld} {reg}, [{ptr_saved}]\n"));
                    }
                    operands.push(InlineOperand::new(SCR_X[j]));
                    let (st, reg) = match oty {
                        MirType::I8 | MirType::U8 => ("strb", SCR_W[j]),
                        MirType::I16 | MirType::U16 => ("strh", SCR_W[j]),
                        MirType::I32 | MirType::U32 => ("str", SCR_W[j]),
                        _ => ("str", SCR_X[j]),
                    };
                    epilogue.push_str(&format!("  {st} {reg}, [{ptr_saved}]\n"));
                }
                for &rx in &ARG_X[num_out..staged_arg_tys.len()] {
                    used_x.insert(rx);
                    operands.push(InlineOperand::new(rx));
                }
            }

            let callee_saves = classify_aarch64_clobbers(fn_name, clobbers, &used_x)?;
            let pairs: Vec<_> = callee_saves.chunks(2).collect();
            for chunk in &pairs {
                if let [r0, r1] = chunk {
                    save_prologue.push_str(&format!("  stp {r0}, {r1}, [sp, #-16]!\n"));
                } else {
                    save_prologue.push_str(&format!("  str {}, [sp, #-16]!\n", chunk[0]));
                }
            }
            for chunk in pairs.iter().rev() {
                if let [r0, r1] = chunk {
                    restore_epilogue.push_str(&format!("  ldp {r0}, {r1}, [sp], #16\n"));
                } else {
                    restore_epilogue.push_str(&format!("  ldr {}, [sp], #16\n", chunk[0]));
                }
            }
        }
        AsArch::X86_64 => {
            const ARG_FAM: [&str; 6] = ["rdi", "rsi", "rdx", "rcx", "r8", "r9"];
            const ARG_Q: [&str; 6] = ["%rdi", "%rsi", "%rdx", "%rcx", "%r8", "%r9"];
            const ARG_D: [&str; 6] = ["%edi", "%esi", "%edx", "%ecx", "%r8d", "%r9d"];
            const ARG_W: [&str; 6] = ["%di", "%si", "%dx", "%cx", "%r8w", "%r9w"];
            const ARG_B: [&str; 6] = ["%dil", "%sil", "%dl", "%cl", "%r8b", "%r9b"];
            const OUT_FAM: [&str; 3] = ["rax", "r10", "r11"];
            const OUT_Q: [&str; 3] = ["%rax", "%r10", "%r11"];
            const OUT_D: [&str; 3] = ["%eax", "%r10d", "%r11d"];
            const OUT_W: [&str; 3] = ["%ax", "%r10w", "%r11w"];
            const OUT_B: [&str; 3] = ["%al", "%r10b", "%r11b"];

            let mut used_fam: FxHashSet<&'static str> = FxHashSet::default();
            let pick = |q: &[&'static str],
                        d: &[&'static str],
                        w: &[&'static str],
                        b: &[&'static str],
                        idx: usize,
                        ty: MirType| match ty {
                MirType::I8 | MirType::U8 => b[idx],
                MirType::I16 | MirType::U16 => w[idx],
                MirType::I32 | MirType::U32 => d[idx],
                _ => q[idx],
            };

            if num_out == 0 {
                if staged_arg_tys.len() > 6 {
                    return Err("inline asm supports up to 6 register arguments on x86_64".into());
                }
                for (ai, &aty) in staged_arg_tys.iter().enumerate() {
                    used_fam.insert(ARG_FAM[ai]);
                    operands.push(InlineOperand::new(pick(&ARG_Q, &ARG_D, &ARG_W, &ARG_B, ai, aty)));
                }
            } else if num_out == 1 {
                if staged_arg_tys.len() > 6 {
                    return Err(
                        "inline asm supports up to 6 inputs/arguments with 1 output on x86_64"
                            .into(),
                    );
                }
                let rw = iasm.output_is_readwrite.first().copied().unwrap_or(false);
                used_fam.insert("rax");
                operands.push(InlineOperand::new(pick(
                    &OUT_Q, &OUT_D, &OUT_W, &OUT_B, 0, iasm.output_tys[0],
                )));
                if rw {
                    prologue.push_str("  movq %rdi, %rax\n");
                }
                for (ai, &aty) in staged_arg_tys.iter().enumerate().skip(usize::from(rw)) {
                    used_fam.insert(ARG_FAM[ai]);
                    operands.push(InlineOperand::new(pick(&ARG_Q, &ARG_D, &ARG_W, &ARG_B, ai, aty)));
                }
            } else {
                if num_out > 3 || staged_arg_tys.len() > 6 {
                    return Err(
                        "inline asm supports up to 3 pointer outputs and 6 total args on x86_64"
                            .into(),
                    );
                }
                for j in 0..num_out {
                    let (oty, ptr_reg) = (iasm.output_tys[j], ARG_Q[j]);
                    used_fam.insert(OUT_FAM[j]);
                    if iasm.output_is_readwrite.get(j).copied().unwrap_or(false) {
                        let (mv, dst) = match oty {
                            MirType::I8 => ("movsbq", OUT_Q[j]),
                            MirType::U8 => ("movzbq", OUT_Q[j]),
                            MirType::I16 => ("movswq", OUT_Q[j]),
                            MirType::U16 => ("movzwq", OUT_Q[j]),
                            MirType::I32 | MirType::U32 => ("movl", OUT_D[j]),
                            _ => ("movq", OUT_Q[j]),
                        };
                        prologue.push_str(&format!("  {mv} ({ptr_reg}), {dst}\n"));
                    }
                    prologue.push_str(&format!("  pushq {ptr_reg}\n"));
                    operands.push(InlineOperand::new(pick(&OUT_Q, &OUT_D, &OUT_W, &OUT_B, j, oty)));
                }
                for (ai, &aty) in staged_arg_tys.iter().enumerate().skip(num_out) {
                    used_fam.insert(ARG_FAM[ai]);
                    operands.push(InlineOperand::new(pick(&ARG_Q, &ARG_D, &ARG_W, &ARG_B, ai, aty)));
                }
                for j in (0..num_out).rev() {
                    let (st, src) = match iasm.output_tys[j] {
                        MirType::I8 | MirType::U8 => ("movb", OUT_B[j]),
                        MirType::I16 | MirType::U16 => ("movw", OUT_W[j]),
                        MirType::I32 | MirType::U32 => ("movl", OUT_D[j]),
                        _ => ("movq", OUT_Q[j]),
                    };
                    epilogue.push_str(&format!("  popq %rcx\n  {st} {src}, (%rcx)\n"));
                }
            }

            let callee_saves = classify_x86_64_clobbers(fn_name, clobbers, &used_fam)?;
            for &cs in &callee_saves {
                save_prologue.push_str(&format!("  pushq %{cs}\n"));
            }
            for &cs in callee_saves.iter().rev() {
                restore_epilogue.push_str(&format!("  popq %{cs}\n"));
            }
        }
    }

    let expanded = expand_inline_template(&iasm.template, arch, &operands)
        .map_err(|e| format!("inline asm template error in `{fn_name}`: {e}"))?;

    let mut out = format!(
        ".section .text.{sym_name},\"ax\",@progbits\n.local {sym_name}\n.type {sym_name}, @function\n{sym_name}:\n{save_prologue}{prologue}  {expanded}"
    );
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(&epilogue);
    out.push_str(&restore_epilogue);
    out.push_str("  ret\n");
    Ok(out)
}

/// Prune unreferenced `MirModule::externs` and `GlobalSectionKind::Extern` entries before ELF64
/// object emission so unused header prototypes do not emit phantom `SHN_UNDEF` symbols.
pub fn prune_unreferenced_host_externs(host_mir: &mut MirModule) {
    let mut referenced: FxHashSet<String> = FxHashSet::default();
    for f in &host_mir.funcs {
        referenced.extend(f.call_symbols.iter().cloned());
    }
    for g in &host_mir.globals {
        referenced.extend(g.relocs.iter().map(|r| r.symbol.clone()));
    }
    referenced.extend(host_mir.init_array_funcs.iter().cloned());
    referenced.extend(host_mir.ctors.iter().map(|c| c.func_name.clone()));
    referenced.extend(host_mir.dtors.iter().map(|d| d.func_name.clone()));

    host_mir.externs.retain(|e| referenced.contains(&e.name));
    host_mir
        .globals
        .retain(|g| g.section != GlobalSectionKind::Extern || referenced.contains(&g.name));
}

/// Synthesize a structured [`gpucc_as::Module`] providing `STB_WEAK` passive fatbin-registration
/// hooks and `exit_group(127)` aborting launch guards when linking passive CUDA TUs without `-lcudart`.
pub fn synthesize_weak_cudart_registration_module(
    ir_arch: TargetArch,
) -> Result<AssembledModule, String> {
    let as_arch = map_as_arch(ir_arch)?;
    let registration_hooks = [
        "__cudaRegisterFatBinary",
        "__cudaRegisterFatBinaryEnd",
        "__cudaRegisterFunction",
        "__cudaRegisterVar",
        "__cudaUnregisterFatBinary",
    ];
    let aborting_launch_hooks = [
        "__cudaPushCallConfiguration",
        "__cudaPopCallConfiguration",
        "cudaLaunchKernel",
    ];

    let mut asm = String::new();
    for sym in registration_hooks {
        asm.push_str(&format!(
            ".section .text.{sym},\"ax\",@progbits\n.weak {sym}\n.type {sym}, @function\n{sym}:\n"
        ));
        match (as_arch, sym == "__cudaRegisterFatBinary") {
            (AsArch::Aarch64, true) => asm.push_str("  mov x0, #1\n  ret\n"),
            (AsArch::Aarch64, false) => asm.push_str("  mov x0, #0\n  ret\n"),
            (AsArch::X86_64, true) => asm.push_str("  movq $1, %rax\n  ret\n"),
            (AsArch::X86_64, false) => asm.push_str("  xorl %eax, %eax\n  ret\n"),
        }
    }
    for sym in aborting_launch_hooks {
        asm.push_str(&format!(
            ".section .text.{sym},\"ax\",@progbits\n.weak {sym}\n.type {sym}, @function\n{sym}:\n"
        ));
        match as_arch {
            AsArch::Aarch64 => asm.push_str("  mov x0, #127\n  mov x8, #94\n  svc #0\n  brk #1\n"),
            AsArch::X86_64 => {
                asm.push_str("  movl $127, %edi\n  movl $231, %eax\n  syscall\n  ud2\n")
            }
        }
    }
    assemble_module(&asm, as_arch)
        .map_err(|e| format!("failed assembling weak cudart registration stub: {e}"))
}

/// Emit the weak CUDA fatbin-registration stub object directly via [`Elf64ObjectBuilder`].
pub fn synthesize_weak_cudart_registration_stub(ir_arch: TargetArch) -> Result<Vec<u8>, String> {
    let asm_mod = synthesize_weak_cudart_registration_module(ir_arch)?;
    let machine = match ir_arch {
        TargetArch::AArch64 => EM_AARCH64,
        TargetArch::X86_64 => EM_X86_64,
        TargetArch::Ptx => {
            return Err("weak cudart stub requires host architecture `AArch64` or `X86_64`".into());
        }
    };
    let mut obj = Elf64ObjectBuilder::new(machine);
    obj.add_asm_module(asm_mod);
    Ok(obj.emit_bytes())
}
