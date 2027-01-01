//! Shared `#[repr(C)]` Algebraic Compiler/Linker Monoids, C++20 Splice + Raw-String Pipeline,
//! & Pure-Rust CPU Reference Scans (RFC-0001 §3.1, §3.2, & §3.4).
//!
//! Algebraic Associativity Domains & CPU/SPIR-V 1.6 Bit-Exactness:
//!   - `LexEndo16`, `AffineAlign`, and `PolyHashEndo64` are unconditionally associative over all
//!     bit-valid `u32`/`u64` states (including modular $2^{64}$ wraparound).
//!   - `BicyclicDyck` is strictly associative over the non-overflowing delimiter domain
//!     $\sum \text{closes} \le \text{u32::MAX} \land \sum \text{opens} \le \text{u32::MAX}$
//!     (which holds unconditionally for every single-delimiter token stream of length $N \le \text{u32::MAX}$),
//!     and matches SPIR-V `GLSL.std.450` `UMin` + `OpIAdd` + `OpISub` bit-for-bit.

/// Associative (not necessarily commutative!) monoid trait shared with Vulkan 1.4 compute kernels.
pub trait Monoid: Copy + Clone + PartialEq + Eq + core::fmt::Debug + Send + Sync + 'static {
    const IDENTITY: Self;
    /// Diagram-order composition `self ⊗ rhs` (`self` applied first, then `rhs`).
    fn combine(self, rhs: Self) -> Self;
}

/// Pure-Rust CPU inclusive prefix scan: `out[i] = in[0] ⊗ in[1] ⊗ ... ⊗ in[i]`.
pub fn cpu_inclusive_scan<M: Monoid>(input: &[M]) -> Vec<M> {
    let mut out = Vec::with_capacity(input.len());
    let mut acc = M::IDENTITY;
    for &x in input {
        acc = acc.combine(x);
        out.push(acc);
    }
    out
}

/// Pure-Rust CPU exclusive prefix scan: `out[0] = IDENTITY`, `out[i] = in[0] ⊗ ... ⊗ in[i - 1]`.
pub fn cpu_exclusive_scan<M: Monoid>(input: &[M]) -> (Vec<M>, M) {
    let mut out = Vec::with_capacity(input.len());
    let mut acc = M::IDENTITY;
    for &x in input {
        out.push(acc);
        acc = acc.combine(x);
    }
    (out, acc)
}

// ============================================================================
// Kernel 1 Monoid: `LexEndo16` — 16-State C++20/C23/CUDA Lexical DFA Monoid
// (RFC-0001 §3.1: End(Q_16) packed into 16 * 4-bit nibbles = u64, 8 bytes)
// ============================================================================

#[repr(C)]
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
pub struct LexEndo16(pub u64);

impl core::fmt::Debug for LexEndo16 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "LexEndo16(0x{:016X})", self.0)
    }
}

pub mod lex_state {
    pub const CODE: u8 = 0;
    pub const IDENT: u8 = 1;
    pub const PREFIX_U: u8 = 2;
    pub const PREFIX_L_U_U8: u8 = 3;
    pub const RAW_PREFIX_R: u8 = 4;
    pub const PP_NUM: u8 = 5;
    pub const PP_NUM_SEP: u8 = 6;
    pub const PP_NUM_EXP: u8 = 7;
    pub const SLASH: u8 = 8;
    pub const LINE_COM: u8 = 9;
    pub const BLOCK_COM: u8 = 10;
    pub const BLOCK_STAR: u8 = 11;
    pub const STR: u8 = 12;
    pub const STR_ESC: u8 = 13;
    pub const CHR: u8 = 14;
    pub const CHR_ESC: u8 = 15;
}

/// `LexEndo16::from_source_byte` for every byte value, evaluated at compile time.
static LEX_SOURCE_BYTE_TABLE: [LexEndo16; 256] = {
    let mut table = [LexEndo16(0); 256];
    let mut b = 0usize;
    while b < 256 {
        table[b] = LexEndo16::build_from_source_byte(b as u8);
        b += 1;
    }
    table
};

impl LexEndo16 {
    /// Evaluate endomorphism on incoming state `q in 0..16` (masked with `& 0xF` so out-of-range
    /// `u8` inputs never overflow the 64-bit shift).
    #[inline(always)]
    pub const fn eval(self, q: u8) -> u8 {
        ((self.0 >> (((q & 0xF) as u32) * 4)) & 0xF) as u8
    }

    /// Constant endomorphism mapping every state `q in 0..16` to `target_state`.
    #[inline(always)]
    pub const fn constant(target_state: u8) -> Self {
        let nib = (target_state & 0xF) as u64;
        Self(nib * 0x1111_1111_1111_1111)
    }

    /// Return a copy of `self` with incoming state `src_q` redirected to `dst_q`.
    #[inline(always)]
    pub const fn with_override(self, src_q: u8, dst_q: u8) -> Self {
        let shift = ((src_q & 0xF) as u32) * 4;
        let cleared = self.0 & !(0xFu64 << shift);
        Self(cleared | (((dst_q & 0xF) as u64) << shift))
    }

    /// Packed `LexEndo16` transition table for a single source byte `b` (RFC-0001 §3.1): one load
    /// from a 256-entry table built at compile time by [`Self::build_from_source_byte`].
    #[inline(always)]
    pub const fn from_source_byte(b: u8) -> Self {
        LEX_SOURCE_BYTE_TABLE[b as usize]
    }

    /// Build packed `LexEndo16` transition table for a single source byte `b` (RFC-0001 §3.1).
    const fn build_from_source_byte(b: u8) -> Self {
        use lex_state::*;
        let is_digit = b.is_ascii_digit();
        let is_alpha = b.is_ascii_alphabetic() || b == b'_' || b == b'$';
        let is_alnum = is_alpha || is_digit;

        let code_next = match b {
            b'u' => PREFIX_U,
            b'L' | b'U' => PREFIX_L_U_U8,
            b'R' => RAW_PREFIX_R,
            _ if is_alpha => IDENT,
            _ if is_digit => PP_NUM,
            b'/' => SLASH,
            b'"' => STR,
            b'\'' => CHR,
            _ => CODE,
        };

        let mut packed = 0u64;
        let mut q = 0u8;
        while q < 16 {
            let next = match q {
                CODE => code_next,
                IDENT => {
                    if is_alnum {
                        IDENT
                    } else if b == b'"' {
                        STR
                    } else if b == b'\'' {
                        CHR
                    } else if b == b'/' {
                        SLASH
                    } else {
                        CODE
                    }
                }
                PREFIX_U => match b {
                    b'8' => PREFIX_L_U_U8,
                    b'R' => RAW_PREFIX_R,
                    b'"' => STR,
                    b'\'' => CHR,
                    b'/' => SLASH,
                    _ if is_alnum => IDENT,
                    _ => CODE,
                },
                PREFIX_L_U_U8 => match b {
                    b'R' => RAW_PREFIX_R,
                    b'"' => STR,
                    b'\'' => CHR,
                    b'/' => SLASH,
                    _ if is_alnum => IDENT,
                    _ => CODE,
                },
                RAW_PREFIX_R => match b {
                    b'"' => STR,
                    b'\'' => CHR,
                    b'/' => SLASH,
                    _ if is_alnum => IDENT,
                    _ => CODE,
                },
                PP_NUM => match b {
                    b'e' | b'E' | b'p' | b'P' => PP_NUM_EXP,
                    b'\'' => PP_NUM_SEP,
                    _ if is_alnum || b == b'.' => PP_NUM,
                    b'"' => STR,
                    b'/' => SLASH,
                    _ => CODE,
                },
                PP_NUM_SEP => match b {
                    b'e' | b'E' | b'p' | b'P' => PP_NUM_EXP,
                    _ if is_alnum => PP_NUM,
                    b'"' => STR,
                    b'\'' => CHR,
                    b'/' => SLASH,
                    _ => CODE,
                },
                PP_NUM_EXP => match b {
                    b'+' | b'-' => PP_NUM,
                    b'\'' => PP_NUM_SEP,
                    b'e' | b'E' | b'p' | b'P' => PP_NUM_EXP,
                    _ if is_alnum || b == b'.' => PP_NUM,
                    b'"' => STR,
                    b'/' => SLASH,
                    _ => CODE,
                },
                SLASH => match b {
                    b'/' => LINE_COM,
                    b'*' => BLOCK_COM,
                    _ => code_next,
                },
                LINE_COM => {
                    if b == b'\n' {
                        CODE
                    } else {
                        LINE_COM
                    }
                }
                BLOCK_COM => {
                    if b == b'*' {
                        BLOCK_STAR
                    } else {
                        BLOCK_COM
                    }
                }
                BLOCK_STAR => match b {
                    b'/' => CODE,
                    b'*' => BLOCK_STAR,
                    _ => BLOCK_COM,
                },
                STR => match b {
                    b'"' | b'\n' => CODE,
                    b'\\' => STR_ESC,
                    _ => STR,
                },
                STR_ESC => {
                    if b == b'\r' {
                        STR_ESC
                    } else {
                        STR
                    }
                }
                CHR => match b {
                    b'\'' | b'\n' => CODE,
                    b'\\' => CHR_ESC,
                    _ => CHR,
                },
                CHR_ESC => {
                    if b == b'\r' {
                        CHR_ESC
                    } else {
                        CHR
                    }
                }
                _ => CODE,
            };
            packed |= (next as u64) << ((q as u32) * 4);
            q += 1;
        }
        Self(packed)
    }
}

impl Monoid for LexEndo16 {
    const IDENTITY: Self = Self(0xFEDC_BA98_7654_3210);

    #[inline(always)]
    fn combine(self, rhs: Self) -> Self {
        let mut out = 0u64;
        let mut q = 0u32;
        while q < 16 {
            let mid = ((self.0 >> (q * 4)) & 0xF) as u32;
            let dst = (rhs.0 >> (mid * 4)) & 0xF;
            out |= dst << (q * 4);
            q += 1;
        }
        Self(out)
    }
}

// ============================================================================
// C++20 Full Phase-2 Line Splice + `LexEndo16` Scan + Sparse Raw-String Jump
// & Post-Literal `ud-suffix` Guard (RFC-0001 §3.1 Steps A1.0 – A1.2)
// ============================================================================

struct EndoSegTree {
    size: usize,
    nodes: Vec<LexEndo16>,
}

impl EndoSegTree {
    fn build(leaves: &[LexEndo16]) -> Self {
        let size = leaves.len().next_power_of_two().max(1);
        let mut nodes = vec![LexEndo16::IDENTITY; 2 * size];
        nodes[size..(size + leaves.len())].copy_from_slice(leaves);
        for i in (1..size).rev() {
            nodes[i] = nodes[2 * i].combine(nodes[2 * i + 1]);
        }
        Self { size, nodes }
    }

    fn update(&mut self, idx: usize, val: LexEndo16) {
        let mut p = self.size + idx;
        self.nodes[p] = val;
        p >>= 1;
        while p >= 1 {
            self.nodes[p] = self.nodes[2 * p].combine(self.nodes[2 * p + 1]);
            p >>= 1;
        }
    }

    fn eval_range(&self, mut l: usize, mut r: usize, q_in: u8) -> u8 {
        if l >= r {
            return q_in;
        }
        l += self.size;
        r += self.size;
        let mut left_acc = LexEndo16::IDENTITY;
        let mut right_acc = LexEndo16::IDENTITY;
        while l < r {
            if (l & 1) == 1 {
                left_acc = left_acc.combine(self.nodes[l]);
                l += 1;
            }
            if (r & 1) == 1 {
                r -= 1;
                right_acc = self.nodes[r].combine(right_acc);
            }
            l >>= 1;
            r >>= 1;
        }
        left_acc.combine(right_acc).eval(q_in)
    }
}

#[inline]
fn is_valid_raw_dchar(b: u8) -> bool {
    !matches!(
        b,
        b' ' | b'(' | b')' | b'\\' | b'\t' | 0x0B | 0x0C | b'\n' | b'\r'
    )
}

#[inline]
fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_' || b == b'$'
}

fn find_raw_string_closer_unspliced(raw: &[u8], raw_quote_open: usize) -> Option<usize> {
    let mut lparen = raw_quote_open + 1;
    while lparen < raw.len() && raw[lparen] != b'(' {
        if (lparen - (raw_quote_open + 1)) >= 16 || !is_valid_raw_dchar(raw[lparen]) {
            return None;
        }
        lparen += 1;
    }
    if lparen >= raw.len() {
        return None;
    }
    let delim = &raw[(raw_quote_open + 1)..lparen];
    let need_after_rparen = delim.len() + 1;
    let mut i = lparen + 1;
    while i + need_after_rparen < raw.len() {
        if raw[i] == b')'
            && &raw[(i + 1)..(i + 1 + delim.len())] == delim
            && raw[i + 1 + delim.len()] == b'"'
        {
            return Some(i + 1 + delim.len());
        }
        i += 1;
    }
    None
}

/// Execute ISO C++20 Phase-2 line-splice compaction + `LexEndo16` inclusive scan + Step A1.2 sparse
/// raw-string `R"delim(...)delim"` causal jump & post-literal `ud-suffix` guard.
pub fn lex_cpp20_source_states_with<F>(raw: &[u8], mut scan_inclusive: F) -> Result<Vec<u8>, String>
where
    F: FnMut(&[LexEndo16]) -> Result<Vec<LexEndo16>, String>,
{
    if raw.is_empty() {
        return Ok(Vec::new());
    }

    let mut spliced = Vec::with_capacity(raw.len());
    let mut spliced_to_raw = Vec::with_capacity(raw.len());
    let mut raw_to_spliced = vec![usize::MAX; raw.len()];

    let mut idx = 0usize;
    while idx < raw.len() {
        if raw[idx] == b'\\' {
            if idx + 1 < raw.len() && raw[idx + 1] == b'\n' {
                idx += 2;
                continue;
            }
            if idx + 2 < raw.len() && raw[idx + 1] == b'\r' && raw[idx + 2] == b'\n' {
                idx += 3;
                continue;
            }
        }
        let sp_idx = spliced.len();
        spliced.push(raw[idx]);
        spliced_to_raw.push(idx);
        raw_to_spliced[idx] = sp_idx;
        idx += 1;
    }

    if spliced.is_empty() {
        return Ok(vec![lex_state::CODE; raw.len()]);
    }

    let mut endos: Vec<LexEndo16> = spliced
        .iter()
        .map(|&b| LexEndo16::from_source_byte(b))
        .collect();

    let has_candidates = (1..spliced.len()).any(|k| {
        (spliced[k - 1] == b'R' && spliced[k] == b'"')
            || ((spliced[k - 1] == b'"' || spliced[k - 1] == b'\'') && is_ident_start(spliced[k]))
    });

    let mut raw_string_physical_spans: Vec<(usize, usize)> = Vec::new();

    if has_candidates {
        let mut seg = EndoSegTree::build(&endos);
        let mut cur_pos = 0usize;
        let mut cur_state = lex_state::CODE;
        let mut k = 1usize;

        while k < spliced.len() {
            let prev_b = spliced[k - 1];
            let cur_b = spliced[k];

            if (prev_b == b'"' || prev_b == b'\'') && is_ident_start(cur_b) {
                let state_before_quote = seg.eval_range(cur_pos, k - 1, cur_state);
                let is_closing_quote = (prev_b == b'"' && state_before_quote == lex_state::STR)
                    || (prev_b == b'\'' && state_before_quote == lex_state::CHR);
                if is_closing_quote {
                    let patched = endos[k].with_override(lex_state::CODE, lex_state::IDENT);
                    endos[k] = patched;
                    seg.update(k, patched);
                    cur_pos = k + 1;
                    cur_state = lex_state::IDENT;
                    k += 1;
                    continue;
                }
            }

            if prev_b == b'R' && cur_b == b'"' {
                let state_at_r = seg.eval_range(cur_pos, k, cur_state);
                if state_at_r == lex_state::RAW_PREFIX_R {
                    let raw_q_open = spliced_to_raw[k];
                    if let Some(raw_q_close) = find_raw_string_closer_unspliced(raw, raw_q_open) {
                        let sp_close = raw_to_spliced[raw_q_close];
                        debug_assert_ne!(sp_close, usize::MAX);
                        raw_string_physical_spans.push((raw_q_open, raw_q_close));

                        for pos in k..sp_close {
                            endos[pos] = LexEndo16::constant(lex_state::STR);
                        }
                        endos[sp_close] = LexEndo16::constant(lex_state::CODE);

                        if sp_close + 1 < spliced.len() && is_ident_start(spliced[sp_close + 1]) {
                            endos[sp_close + 1] =
                                endos[sp_close + 1].with_override(lex_state::CODE, lex_state::IDENT);
                            cur_pos = sp_close + 2;
                            cur_state = lex_state::IDENT;
                            k = sp_close + 2;
                        } else {
                            cur_pos = sp_close + 1;
                            cur_state = lex_state::CODE;
                            k = sp_close + 1;
                        }
                        continue;
                    }
                }
            }
            k += 1;
        }
    }

    let scanned = scan_inclusive(&endos)?;
    let spliced_states: Vec<u8> = scanned.iter().map(|e| e.eval(lex_state::CODE)).collect();

    let mut physical_states = vec![lex_state::CODE; raw.len()];
    let mut active = lex_state::CODE;
    for r_idx in 0..raw.len() {
        let sp = raw_to_spliced[r_idx];
        if sp != usize::MAX {
            active = spliced_states[sp];
        }
        physical_states[r_idx] = active;
    }
    for (r_open, r_close) in raw_string_physical_spans {
        for st in &mut physical_states[r_open..r_close] {
            *st = lex_state::STR;
        }
        physical_states[r_close] = lex_state::CODE;
    }

    Ok(physical_states)
}

/// Pure-Rust CPU reference implementation of `lex_cpp20_source_states_with`.
pub fn cpu_lex_cpp20_source_states(raw: &[u8]) -> Vec<u8> {
    lex_cpp20_source_states_with(raw, |endos| Ok(cpu_inclusive_scan(endos)))
        .expect("CPU inclusive scan is infallible")
}

#[inline]
fn has_raw_string_open_prefix(raw: &[u8], raw_quote_open: usize) -> bool {
    let mut lparen = raw_quote_open + 1;
    while lparen < raw.len() && raw[lparen] != b'(' {
        if (lparen - (raw_quote_open + 1)) >= 16 || !is_valid_raw_dchar(raw[lparen]) {
            return false;
        }
        lparen += 1;
    }
    lparen < raw.len()
}

/// Fast zero-allocation $O(N)$ filter returning `true` only if `raw` contains at least one
/// syntactic `R"dchar*(` candidate (including `R` separated from `"` by C++20 line splices).
///
/// Uses a bounded `<= 17`-byte `d-char-seq(` lookahead per candidate quote so TUs with thousands
/// of unclosed `// R"(` patterns in comments still finish in strict $O(N)$ linear time, while
/// rejecting 99.99% of C/C++ translation units in one byte pass without touching CPU lexer state.
///
/// The pass itself is SWAR: `"` bytes are located 32 bytes per step with an exact (carry-free)
/// zero-byte mask, and only those positions run the `R` / splice / `d-char-seq(` checks.
pub fn has_cpp20_raw_string_candidate(raw: &[u8]) -> bool {
    const LOW7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    const QUOTES: u64 = 0x0101_0101_0101_0101 * (b'"' as u64);
    /// `0x80` in exactly the byte lanes of `word` that equal `"`.
    #[inline(always)]
    fn quote_mask(word: u64) -> u64 {
        let x = word ^ QUOTES;
        !(((x & LOW7) + LOW7) | x | LOW7)
    }
    let is_candidate = |i: usize| -> bool {
        i >= 1
            && (raw[i - 1] == b'R' || raw[i - 1] == b'\n')
            && has_raw_string_open_prefix(raw, i)
    };

    let mut chunks = raw.chunks_exact(32);
    let mut base = 0usize;
    for chunk in &mut chunks {
        let mut masks = [0u64; 4];
        for (mask, word) in masks.iter_mut().zip(chunk.chunks_exact(8)) {
            let mut le = [0u8; 8];
            le.copy_from_slice(word);
            *mask = quote_mask(u64::from_le_bytes(le));
        }
        if (masks[0] | masks[1] | masks[2] | masks[3]) != 0 {
            for (w, &mask) in masks.iter().enumerate() {
                let mut m = mask;
                while m != 0 {
                    if is_candidate(base + w * 8 + (m.trailing_zeros() as usize) / 8) {
                        return true;
                    }
                    m &= m - 1;
                }
            }
        }
        base += 32;
    }
    chunks
        .remainder()
        .iter()
        .enumerate()
        .any(|(j, &b)| b == b'"' && is_candidate(base + j))
}

/// Extract the exact sorted, pairwise-disjoint physical `(open_quote_byte, close_quote_byte)`
/// spans of active ISO C++20 `R"delim(...)delim"` raw string literals in `raw`.
///
/// Returns an empty vector immediately when `!has_cpp20_raw_string_candidate(raw)`. When a
/// candidate exists, runs a single zero-`EndoSegTree` scalar C++20 DFA pass matching
/// [`lex_cpp20_source_states_with`] bit for bit (respecting line splices, comments, normal
/// literals, and post-literal `ud-suffix`es such as `"hello "R"(not_raw)"`).
pub fn extract_cpp20_raw_string_spans(raw: &[u8]) -> Vec<(u32, u32)> {
    if !has_cpp20_raw_string_candidate(raw) {
        return Vec::new();
    }

    let mut spans = Vec::new();
    let mut state = lex_state::CODE;
    let mut prev_unspliced: Option<u8> = None;
    let mut idx = 0usize;

    while idx < raw.len() {
        if raw[idx] == b'\\' {
            if idx + 1 < raw.len() && raw[idx + 1] == b'\n' {
                idx += 2;
                continue;
            }
            if idx + 2 < raw.len() && raw[idx + 1] == b'\r' && raw[idx + 2] == b'\n' {
                idx += 3;
                continue;
            }
        }

        let cur_b = raw[idx];

        // Post-literal `ud-suffix` guard: `"` exits to `CODE` exclusively from `STR` (or a closed
        // raw string), and `'` exits to `CODE` exclusively from `CHR`.
        if matches!(prev_unspliced, Some(b'"' | b'\''))
            && is_ident_start(cur_b)
            && state == lex_state::CODE
        {
            state = lex_state::IDENT;
            prev_unspliced = Some(cur_b);
            idx += 1;
            continue;
        }

        if prev_unspliced == Some(b'R') && cur_b == b'"' && state == lex_state::RAW_PREFIX_R {
            if let Some(raw_q_close) = find_raw_string_closer_unspliced(raw, idx) {
                if let (Ok(open_u32), Ok(close_u32)) =
                    (u32::try_from(idx), u32::try_from(raw_q_close))
                {
                    spans.push((open_u32, close_u32));
                }
                state = lex_state::CODE;
                prev_unspliced = Some(b'"');
                idx = raw_q_close + 1;
                continue;
            }
        }

        state = LexEndo16::from_source_byte(cur_b).eval(state);
        prev_unspliced = Some(cur_b);
        idx += 1;
    }

    spans
}

// ============================================================================
// Kernel 2 Monoid: `AffineAlign` — Closed-Form 3-Tuple Struct/Section Layout
// (RFC-0001 §3.4.2: f_{p, a, s}(x) = align_up(x + p, a) + s, 16 bytes)
// ============================================================================

/// 16-byte aligned 3-tuple affine alignment monoid `(p: pre_pad, a: align, s: post_size)`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct AffineAlign {
    p: u32,
    a: u32,
    s: u64,
}

const _: () = assert!(std::mem::size_of::<AffineAlign>() == 16);

pub type AffineLayoutMonoid = AffineAlign;

/// Wrapping power-of-two alignment matching SPIR-V `OpIAdd` / `OpISub` / `OpBitwiseAnd`.
#[inline(always)]
pub const fn align_up_u64(x: u64, a: u64) -> u64 {
    debug_assert!(a.is_power_of_two());
    let mask = a.wrapping_sub(1);
    x.wrapping_add(mask) & !mask
}

impl AffineAlign {
    #[inline(always)]
    pub const fn new(pre_pad: u32, align: u32, post_size: u64) -> Self {
        assert!(
            align.is_power_of_two(),
            "AffineAlign: align must be a power of two"
        );
        assert!(
            pre_pad < align,
            "AffineAlign: pre_pad must satisfy 0 <= pre_pad < align"
        );
        Self {
            p: pre_pad,
            a: align,
            s: post_size,
        }
    }

    #[inline(always)]
    pub const fn try_new(pre_pad: u32, align: u32, post_size: u64) -> Option<Self> {
        if align.is_power_of_two() && pre_pad < align {
            Some(Self {
                p: pre_pad,
                a: align,
                s: post_size,
            })
        } else {
            None
        }
    }

    #[inline(always)]
    pub const fn field(align: u32, size: u64) -> Self {
        Self::new(0, align, size)
    }

    #[inline(always)]
    pub const fn pre_pad(self) -> u32 {
        self.p
    }

    #[inline(always)]
    pub const fn align(self) -> u32 {
        self.a
    }

    #[inline(always)]
    pub const fn post_size(self) -> u64 {
        self.s
    }

    #[inline(always)]
    pub const fn apply(self, x: u64) -> u64 {
        align_up_u64(x.wrapping_add(self.p as u64), self.a as u64).wrapping_add(self.s)
    }

    #[inline(always)]
    pub const fn offset_after_prefix(prefix_before: Self, field_align: u32) -> u64 {
        assert!(
            field_align.is_power_of_two(),
            "field_align must be a power of two"
        );
        align_up_u64(prefix_before.apply(0), field_align as u64)
    }
}

impl Monoid for AffineAlign {
    const IDENTITY: Self = Self { p: 0, a: 1, s: 0 };

    #[inline(always)]
    fn combine(self, rhs: Self) -> Self {
        let a1 = self.a as u64;
        let a2 = rhs.a as u64;
        let m = self.s.wrapping_add(rhs.p as u64);
        if a1 >= a2 {
            Self {
                p: self.p,
                a: self.a,
                s: align_up_u64(m, a2).wrapping_add(rhs.s),
            }
        } else {
            let big_p = (self.p as u64).wrapping_add(align_up_u64(m, a1));
            let a2_m1 = a2.wrapping_sub(1);
            Self {
                p: (big_p & a2_m1) as u32,
                a: rhs.a,
                s: (big_p & !a2_m1).wrapping_add(rhs.s),
            }
        }
    }
}

// ============================================================================
// Kernel 3 Monoid: `BicyclicDyck` — Associative Delimiter & `#if..#endif` Nesting
// `(a, b) * (c, d) = (a + c - min(b, c), d + b - min(b, c))` (8 bytes)
// ============================================================================

/// 8-byte aligned associative bicyclic monoid `(closes, opens)` for Pass 2 delimiter nesting
/// depth (`(`, `{`, `[` vs `)`, `}`, `]`) and preprocessor `#if...#endif` tree scans.
///
/// # Algebraic Associativity Domain
/// Over $\mathbb{N} \times \mathbb{N}$, `(a, b) * (c, d) = (a + c - min(b, c), d + b - min(b, c))` is
/// the free bicyclic monoid. In 32-bit hardware registers, `BicyclicDyck::combine` is strictly
/// associative over the domain $\sum \text{closes} \le \text{u32::MAX} \land \sum \text{opens} \le \text{u32::MAX}$,
/// which holds unconditionally for every single-delimiter token stream of length $N \le \text{u32::MAX}$
/// (the `n: u32` scan bound). Because `UMin` on `{0..=u32::MAX}` is not a congruence mod $2^{32}$
/// (and saturating `u32` arithmetic is likewise non-associative at `u32::MAX`), wrapping `u32`
/// addition/subtraction is used solely for panic-free bit-exact parity with SPIR-V `UMin` + `OpIAdd` + `OpISub`.
#[repr(C, align(8))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct BicyclicDyck {
    /// Unmatched closing delimiters facing left (`a`).
    pub closes: u32,
    /// Unmatched opening delimiters facing right (`b`).
    pub opens: u32,
}

const _: () = assert!(std::mem::size_of::<BicyclicDyck>() == 8);
const _: () = assert!(std::mem::align_of::<BicyclicDyck>() == 8);

impl BicyclicDyck {
    pub const NEUTRAL: Self = Self {
        closes: 0,
        opens: 0,
    };
    pub const OPEN: Self = Self {
        closes: 0,
        opens: 1,
    };
    pub const CLOSE: Self = Self {
        closes: 1,
        opens: 0,
    };

    #[inline(always)]
    pub const fn new(closes: u32, opens: u32) -> Self {
        Self { closes, opens }
    }

    /// Map an ASCII delimiter byte (`(`, `[`, `{` -> `OPEN`; `)`, `]`, `}` -> `CLOSE`) into the bicyclic monoid.
    #[inline(always)]
    pub const fn from_ascii_delimiter(b: u8) -> Self {
        match b {
            b'(' | b'[' | b'{' => Self::OPEN,
            b')' | b']' | b'}' => Self::CLOSE,
            _ => Self::NEUTRAL,
        }
    }

    /// True iff all delimiters in the scanned span cancelled cleanly (`closes == 0 && opens == 0`).
    #[inline(always)]
    pub const fn is_balanced(self) -> bool {
        self.closes == 0 && self.opens == 0
    }

    /// Return valid nesting depth `Some(opens)` if no unmatched close has occurred (`closes == 0`),
    /// or `None` if an unmatched closing delimiter underflowed the prefix.
    #[inline(always)]
    pub const fn net_depth(self) -> Option<u32> {
        if self.closes == 0 {
            Some(self.opens)
        } else {
            None
        }
    }
}

impl Monoid for BicyclicDyck {
    const IDENTITY: Self = Self {
        closes: 0,
        opens: 0,
    };

    #[inline(always)]
    fn combine(self, rhs: Self) -> Self {
        let matched = if self.opens < rhs.closes {
            self.opens
        } else {
            rhs.closes
        };
        Self {
            closes: self.closes.wrapping_add(rhs.closes).wrapping_sub(matched),
            opens: rhs.opens.wrapping_add(self.opens).wrapping_sub(matched),
        }
    }
}

// ============================================================================
// Kernel 4 Monoid: `PolyHashEndo64` — Modular Polynomial Rolling Hash Endomorphism
// `(m1, h1) * (m2, h2) = (m1 * m2 mod 2^64, (h1 * m2 + h2) mod 2^64)` (16 bytes)
// ============================================================================

/// 16-byte aligned associative affine rolling-hash endomorphism $x \mapsto \text{mul} \cdot x + \text{hash} \pmod{2^{64}}$.
///
/// Strictly associative over $\mathbb{Z}_{2^{64}}$ for ALL `(mul, hash)` pairs, enabling parallel
/// prefix scans over translation units and ELF `SHF_STRINGS` tables with $O(1)$ substring queries.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct PolyHashEndo64 {
    pub mul: u64,
    pub hash: u64,
}

const _: () = assert!(std::mem::size_of::<PolyHashEndo64>() == 16);
const _: () = assert!(std::mem::align_of::<PolyHashEndo64>() == 16);

/// Compute the multiplicative inverse of `x` in $\mathbb{Z}_{2^{64}}^\times$ via 5 Newton-Raphson
/// steps, returning `None` if `x` is even (`(x & 1) == 0`, not an invertible unit mod $2^{64}$).
#[inline(always)]
pub const fn invert_odd_u64(x: u64) -> Option<u64> {
    if (x & 1) == 0 {
        return None;
    }
    // x^-1 == x (mod 8) gives 3 exact bits for every odd x; 5 Newton steps 3 -> 6 -> 12 -> 24 -> 48 -> 64 bits.
    let mut inv = x;
    inv = inv.wrapping_mul(2u64.wrapping_sub(x.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u64.wrapping_sub(x.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u64.wrapping_sub(x.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u64.wrapping_sub(x.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u64.wrapping_sub(x.wrapping_mul(inv)));
    Some(inv)
}

impl PolyHashEndo64 {
    /// Odd 64-bit golden-ratio multiplier (invertible unit in $\mathbb{Z}_{2^{64}}^\times$).
    pub const DEFAULT_BASE: u64 = 0x9E37_79B9_7F4A_7C15;

    #[inline(always)]
    pub const fn new(mul: u64, hash: u64) -> Self {
        Self { mul, hash }
    }

    /// Map a 64-bit token `x` to `(base, x)` (`acc -> acc * base + x mod 2^64`).
    #[inline(always)]
    pub const fn from_token_with_base(base: u64, token: u64) -> Self {
        Self {
            mul: base,
            hash: token,
        }
    }

    /// Map a 64-bit token `x` using `DEFAULT_BASE`.
    #[inline(always)]
    pub const fn from_token(token: u64) -> Self {
        Self::from_token_with_base(Self::DEFAULT_BASE, token)
    }

    /// Map a single byte `b` to `(DEFAULT_BASE, (b as u64) + 1)` (1-biased so `"\0"` != `"\0\0"`).
    #[inline(always)]
    pub const fn from_byte(b: u8) -> Self {
        Self::from_token((b as u64) + 1)
    }

    /// Evaluate the affine rolling-hash endomorphism `acc * self.mul + self.hash (mod 2^64)`.
    #[inline(always)]
    pub const fn apply(self, acc: u64) -> u64 {
        acc.wrapping_mul(self.mul).wrapping_add(self.hash)
    }

    /// Recover the exact subrange monoid composition `in[l] ⊗ ... ⊗ in[r - 1]` in $O(1)$ time
    /// from prefix values `prefix_l = in[0..l]` and `prefix_r = in[0..r]` (requires odd `prefix_l.mul`).
    ///
    /// Equivalently computes `(BASE^(r - l), H[r] - H[l] * BASE^(r - l))` mod $2^{64}$ with zero tables!
    #[inline(always)]
    pub const fn slice_from_prefixes(prefix_l: Self, prefix_r: Self) -> Option<Self> {
        let Some(inv_ml) = invert_odd_u64(prefix_l.mul) else {
            return None;
        };
        let mul_sub = prefix_r.mul.wrapping_mul(inv_ml);
        let hash_sub = prefix_r
            .hash
            .wrapping_sub(prefix_l.hash.wrapping_mul(mul_sub));
        Some(Self {
            mul: mul_sub,
            hash: hash_sub,
        })
    }

    /// Query the exact subrange composition `in[l] ⊗ ... ⊗ in[r - 1]` in $O(1)$ time from a
    /// `(N + 1)`-element prefix slice (`prefixes[0] == IDENTITY`, `prefixes[k] = in[0..k]`).
    ///
    /// Returns `None` if `l > r`, `r >= prefixes.len()`, or `prefixes[l].mul` is even.
    #[inline(always)]
    pub const fn slice_range(prefixes: &[Self], l: usize, r: usize) -> Option<Self> {
        if l > r || r >= prefixes.len() {
            return None;
        }
        Self::slice_from_prefixes(prefixes[l], prefixes[r])
    }
}

impl Monoid for PolyHashEndo64 {
    const IDENTITY: Self = Self { mul: 1, hash: 0 };

    #[inline(always)]
    fn combine(self, rhs: Self) -> Self {
        Self {
            mul: self.mul.wrapping_mul(rhs.mul),
            hash: self.hash.wrapping_mul(rhs.mul).wrapping_add(rhs.hash),
        }
    }
}
