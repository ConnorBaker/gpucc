//! Deterministic oracle and CPU fallback. Unlike the GPU implementation this
//! uses ordinary stacks for the delimiter and Cartesian trees, never a heap.
use crate::{
    GpuExprNode, GpuToken, ParseBuffer, ParseReport, ParseWave, PolyHashEndo64, WaveBackend,
};
use gpucc_algebra::{
    cpu_lex_cpp20_source_states, extract_cpp20_raw_string_spans,
    frontend::{KEYWORDS, NONE, PUNCTUATORS, keyword_kind, precedence, token_kind::*},
};
use rayon::prelude::*;
use std::time::{Duration, Instant};

fn hash(bytes: &[u8]) -> u32 {
    bytes.iter().fold(0u32, |h, &b| {
        h.wrapping_mul(PolyHashEndo64::DEFAULT_BASE as u32)
            .wrapping_add(b as u32 + 1)
    })
}

fn tokenize(src: &[u8]) -> Vec<GpuToken> {
    let physical = cpu_lex_cpp20_source_states(src);
    let mut raw = extract_cpp20_raw_string_spans(src).into_iter().peekable();
    let mut bytes = Vec::new();
    let mut states = Vec::new();
    let mut offsets = Vec::new();
    let mut i = 0;
    while i < src.len() {
        if raw.peek().is_some_and(|&(_, end)| i > end as usize) {
            raw.next();
        }
        if !raw.peek().is_some_and(|&(start, _)| i >= start as usize) {
            if src[i..].starts_with(b"\\\n") {
                i += 2;
                continue;
            }
            if src[i..].starts_with(b"\\\r\n") {
                i += 3;
                continue;
            }
        }
        bytes.push(src[i]);
        states.push(physical[i]);
        offsets.push(i as u32);
        i += 1;
    }
    let byte = |i: usize| bytes.get(i).copied().unwrap_or(0);
    let state = |i: usize| states.get(i).copied().unwrap_or(0);
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let start = i;
        let b = byte(i);
        let st = state(i);
        if matches!(st, 9..=11)
            || matches!(state(i.wrapping_sub(1)), 9..=11)
            || b == b' '
            || (9..=13).contains(&b)
            || (st == 8 && matches!(state(i + 1), 9 | 10))
        {
            i += 1;
            continue;
        }
        let mut flags = 0;
        let mut kind = match st {
            1..=4 => IDENT,
            5..=7 => NUMBER,
            12 => STRING,
            14 => CHARACTER,
            _ if b >= 128 => IDENT,
            _ if b == b'.' && byte(i + 1).is_ascii_digit() => NUMBER,
            _ => 0,
        };
        if kind == 0 {
            let punct = PUNCTUATORS.iter().find(|&&(p, _)| {
                bytes[i..].starts_with(p)
                    && !(p == b"<:" && byte(i + 2) == b':' && !matches!(byte(i + 3), b':' | b'>'))
            });
            if let Some(&(p, k)) = punct {
                kind = k;
                i += p.len();
            } else {
                kind = if b == 0 { UNKNOWN } else { u16::from(b) };
                i += 1;
            }
        } else {
            i += 1;
            while i < bytes.len() {
                let (a, c) = (state(i - 1), state(i));
                if matches!(a, 12..=15)
                    || (matches!(a, 2..=4) && matches!(c, 12 | 14))
                    || (a == 0 && matches!(byte(i - 1), 34 | 39) && matches!(c, 1..=4))
                    || ((matches!(c, 1..=4) || byte(i) >= 128)
                        && (matches!(a, 1..=4) || byte(i - 1) >= 128))
                    || (matches!(c, 5..=7)
                        && (matches!(a, 5..=7)
                            || (byte(i - 1) == 46 && byte(i).is_ascii_digit())
                            || byte(i - 1) >= 128))
                {
                    i += 1;
                } else {
                    break;
                }
            }
            if kind == IDENT {
                for &s in &states[start + 1..i.min(start + 4)] {
                    match s {
                        12 => kind = STRING,
                        14 => kind = CHARACTER,
                        _ => {}
                    }
                }
                if kind == IDENT
                    && let Ok(word) = std::str::from_utf8(&bytes[start..i])
                    && KEYWORDS.split_ascii_whitespace().any(|s| s == word)
                {
                    flags = GpuToken::KEYWORD;
                    kind = keyword_kind(word);
                }
            }
        }
        let offset = offsets[start];
        tokens.push(GpuToken {
            offset,
            len: offsets[i - 1] - offset + 1,
            kind,
            flags,
            sym_hash_lo: hash(&bytes[start..i]),
        });
    }
    tokens
}

#[derive(Default)]
struct Parsed {
    tokens: Vec<GpuToken>,
    depth: Vec<u32>,
    matches: Vec<u32>,
    parent: Vec<u32>,
    nodes: Vec<GpuExprNode>,
}
fn brackets(tokens: &[GpuToken], complete: bool) -> Parsed {
    let mut out = Parsed {
        matches: vec![NONE; tokens.len()],
        ..Parsed::default()
    };
    let mut stack = Vec::<usize>::new();
    let mut d = 0u32;
    for (i, t) in tokens.iter().enumerate() {
        out.depth.push(d);
        let angle = t.flags & GpuToken::ANGLE != 0;
        let open = matches!(t.kind, LPAREN | LBRACKET | LBRACE)
            || complete && (t.kind == LAUNCH || angle && t.kind == LT);
        let close = matches!(t.kind, RPAREN | RBRACKET | RBRACE)
            || complete && (t.kind == END_LAUNCH || angle && t.kind == GT);
        if close {
            d = d.wrapping_sub(1);
            if let Some(j) = stack.pop() {
                let k = tokens[j].kind;
                if k + if matches!(k, LPAREN | LAUNCH) { 1 } else { 2 } == t.kind {
                    out.matches[i] = j as u32;
                    out.matches[j] = i as u32;
                }
            }
        }
        out.parent.push(stack.last().map_or(NONE, |&v| v as u32));
        if open {
            stack.push(i);
            d = d.wrapping_add(1);
        }
    }
    out
}

fn angles(src: &[u8], mut tokens: Vec<GpuToken>) -> Vec<GpuToken> {
    let mut pair = brackets(&tokens, false).matches;
    // Splices disappear before tokenization. Offsets still span the original
    // physical spelling, so test the intervening bytes, not offset equality.
    let adjacent = |a: GpuToken, b: GpuToken| {
        let mut gap = &src[(a.offset + a.len) as usize..b.offset as usize];
        while !gap.is_empty() {
            match gap {
                [b'\\', b'\n', rest @ ..] | [b'\\', b'\r', b'\n', rest @ ..] => gap = rest,
                _ => return false,
            }
        }
        true
    };
    let candidate = |i: usize| {
        if i == 0 {
            return (false, false);
        }
        let prev = tokens[i - 1];
        let next_type = tokens.get(i + 1).is_some_and(|t| {
            matches!(t.kind, KEYWORD | CAST | TEMPLATE)
                || (t.kind == IDENT && src[t.offset as usize].is_ascii_uppercase())
        });
        let strong = matches!(prev.kind, TEMPLATE | CAST | OPERATOR)
            || (prev.kind == IDENT
                && (next_type
                    || i >= 2 && matches!(tokens[i - 2].kind, TEMPLATE | SCOPE)
                    || src[prev.offset as usize].is_ascii_uppercase()));
        (
            strong || prev.kind == IDENT && adjacent(prev, tokens[i]),
            strong,
        )
    };
    for i in 0..tokens.len() {
        if tokens[i].kind != LT || !candidate(i).0 {
            continue;
        }
        let mut p = i + 1;
        let mut debt = 1;
        while p < tokens.len() {
            match tokens[p].kind {
                LPAREN | LBRACKET => {
                    if pair[p] == NONE {
                        break;
                    }
                    p = pair[p] as usize;
                }
                59 | LBRACE | RBRACE | RPAREN | RBRACKET => break,
                LT if candidate(p).0 => debt += 1,
                GT => {
                    debt -= 1;
                    if debt == 0 {
                        if candidate(i).1
                            || !tokens.get(p + 1).is_some_and(|t| {
                                matches!(t.kind, IDENT | NUMBER | VALUE | STRING | CHARACTER)
                            })
                        {
                            pair[p] = i as u32;
                            pair[i] = p as u32;
                        }
                        break;
                    }
                }
                _ => {}
            }
            p += 1;
        }
    }
    let mut i = 0;
    let mut j = 0;
    while i < tokens.len() {
        let mut t = tokens[i];
        let mut len = 1;
        if matches!(t.kind, LT | GT) && pair[i] != NONE {
            t.flags |= GpuToken::ANGLE;
        } else if t.kind == GT {
            while len < 3
                && i + len < tokens.len()
                && tokens[i + len].kind == GT
                && pair[i + len] == NONE
                && adjacent(tokens[i + len - 1], tokens[i + len])
            {
                len += 1;
            }
            if len > 1 {
                t.kind = if len == 2 { SHR } else { END_LAUNCH };
                t.len = tokens[i + len - 1].offset - t.offset + 1;
                t.sym_hash_lo = hash(&b">>>"[..len]);
            }
        }
        tokens[j] = t;
        j += 1;
        i += len;
    }
    tokens.truncate(j);
    tokens
}

fn parse(src: &[u8]) -> Parsed {
    let tokens = angles(src, tokenize(src));
    let mut out = brackets(&tokens, true);
    out.nodes.resize(tokens.len(), GpuExprNode::EMPTY);
    let mut stack = Vec::<(usize, [u32; 4])>::new();
    for (i, t) in tokens.iter().enumerate() {
        let operand = i > 0
            && (matches!(
                tokens[i - 1].kind,
                IDENT
                    | NUMBER
                    | STRING
                    | CHARACTER
                    | VALUE
                    | RPAREN
                    | RBRACKET
                    | END_LAUNCH
                    | INC
                    | DEC
            ) || tokens[i - 1].kind == GT && tokens[i - 1].flags & GpuToken::ANGLE != 0);
        let angle = t.flags & GpuToken::ANGLE != 0;
        if (angle
            || matches!(
                t.kind,
                LPAREN | LBRACKET | LBRACE | LAUNCH | RPAREN | RBRACKET | RBRACE | END_LAUNCH
            ))
            && out.matches[i] == NONE
        {
            stack.clear();
            continue;
        }
        if !operand && matches!(t.kind, LPAREN | LBRACKET)
            || matches!(t.kind, RPAREN | RBRACKET | END_LAUNCH)
            || angle && t.kind == GT
        {
            continue;
        }
        let prec = if !operand && matches!(t.kind, 43 | 45 | 42 | 38 | INC | DEC) {
            16
        } else if angle {
            17
        } else {
            precedence(t.kind)
        };
        if prec == 0 {
            stack.clear();
            continue;
        }
        let tie = if matches!(prec, 2 | 3 | 16) {
            i as u32
        } else {
            !(i as u32)
        };
        let key = [
            out.depth[i].wrapping_add(src.len() as u32 + 1),
            prec,
            tie,
            i as u32,
        ];
        let mut last = None;
        while stack.last().is_some_and(|&(_, k)| key < k) {
            last = stack.pop();
        }
        out.nodes[i].aux = prec;
        if let Some(&(p, _)) = stack.last() {
            out.nodes[i].parent = p as u32;
            out.nodes[p].right_child = i as u32;
        }
        if let Some((l, _)) = last {
            out.nodes[l].parent = i as u32;
            out.nodes[i].left_child = l as u32;
        }
        stack.push((i, key));
    }
    out.tokens = tokens;
    out
}

pub fn cpu_parse_frontend_wave(tus: &[&[u8]]) -> Result<ParseWave, String> {
    let start = Instant::now();
    if tus
        .iter()
        .any(|src| src.len() > crate::VulkanComputeEngine::MAX_PARSE_TU_BYTES)
    {
        return Err("parse TU too large".into());
    }
    let mut parts: Vec<_> = tus.par_iter().map(|src| parse(src)).collect();
    let mut ranges = Vec::new();
    let mut all = Parsed::default();
    for part in &mut parts {
        let start = all.tokens.len();
        all.tokens.append(&mut part.tokens);
        ranges.push(start..all.tokens.len());
        all.depth.append(&mut part.depth);
        all.matches.append(&mut part.matches);
        all.parent.append(&mut part.parent);
        all.nodes.append(&mut part.nodes);
    }
    let report = ParseReport {
        backend: WaveBackend::Cpu,
        source_bytes: tus.iter().map(|s| s.len()).sum(),
        token_count: all.tokens.len(),
        queue_submits: 0,
        gpu_dispatches: 0,
        compute_time: Duration::ZERO,
        wall_time: start.elapsed(),
    };
    Ok(ParseWave {
        ranges,
        tokens: ParseBuffer::Host(all.tokens),
        depth: ParseBuffer::Host(all.depth),
        match_idx: ParseBuffer::Host(all.matches),
        parent_open: ParseBuffer::Host(all.parent),
        nodes: ParseBuffer::Host(all.nodes),
        report,
    })
}
