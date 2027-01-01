//! `LexEndo16` & `DfaEndo`: 16-state 4-bit nibble-packed `u64` lexical DFA endomorphism monoid
//! (`#[repr(C)]`, 8 bytes) and C++20 Phase-2 splice + raw-string lexical prepass (RFC-0001 §3.1).

use crate::{CopyMonoid, Monoid, cpu_inclusive_scan};

/// Number of states in `gpucc-ir`'s 14-state lookahead C/CUDA lexical DFA, embedded in `LexEndo16`
/// with states `14` and `15` held as fixed points.
pub const N_DFA_STATES_14: usize = 14;

/// 8-byte `#[repr(C)]` 16-state lexical DFA endomorphism `End(Q_16)` packed into 16 x 4-bit nibbles.
///
/// Exact SPIR-V 1.6 `PhysicalStorageBuffer64` ABI layout:
/// - byte offset 0: `u64` (8 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Copy, Clone, PartialEq, Eq, Hash)]
pub struct LexEndo16(pub u64);

const _: () = assert!(core::mem::size_of::<LexEndo16>() == 8);
const _: () = assert!(core::mem::align_of::<LexEndo16>() == 8);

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
    pub const IDENTITY: Self = Self(0xFEDC_BA98_7654_3210);

    /// Diagram-order composition `self ⊗ rhs` (`out[q] = rhs[self[q]]`), usable in `const` contexts.
    #[inline(always)]
    pub const fn combine_const(self, rhs: Self) -> Self {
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

    /// State-resetting TU boundary sentinel: the constant endomorphism `f(s) = CODE (0)` for all
    /// 16 states, which is the all-zero nibble table `LexEndo16(0)`.
    ///
    /// `prev.combine(&reset) == reset` for every `prev`, so an unsegmented scan over
    /// `tu_0 ++ [reset] ++ tu_1 ++ ...` restarts each TU in `CODE` regardless of how the previous
    /// TU ended.
    #[inline(always)]
    pub const fn tu_boundary_reset() -> Self {
        Self(0)
    }

    /// True iff `self` followed by the TU boundary sentinel maps every state to `CODE`.
    #[inline]
    pub fn is_reset_by_tu_boundary(self) -> bool {
        let after = self.combine_const(Self::tu_boundary_reset());
        after == Self::tu_boundary_reset() && (0u8..16).all(|s| after.eval(s) == lex_state::CODE)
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

const _: () = {
    let reset = LexEndo16::tu_boundary_reset();
    assert!(reset.0 == LexEndo16::constant(lex_state::CODE).0);
    let mut s = 0u8;
    while s < 16 {
        assert!(reset.eval(s) == lex_state::CODE);
        s += 1;
    }
};

impl Monoid for LexEndo16 {
    #[inline(always)]
    fn identity() -> Self {
        Self::IDENTITY
    }

    #[inline(always)]
    fn combine(&self, other: &Self) -> Self {
        self.combine_const(*other)
    }

    #[inline(always)]
    fn as_lex_endo16_slice(items: &[Self]) -> Option<&[LexEndo16]> {
        Some(items)
    }
}

impl CopyMonoid for LexEndo16 {
    const IDENTITY: Self = Self::IDENTITY;
}

/// Thin 8-byte `#[repr(transparent)]` wrapper around [`LexEndo16`] embedding any `N <= 16`-state
/// lexical DFA (`[u8; N]`) into `LexEndo16`'s 16 nibbles with unused nibbles `N..16` held as fixed
/// points (`q -> q`), so `DfaEndo::IDENTITY == DfaEndo(LexEndo16::IDENTITY)`.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct DfaEndo(pub LexEndo16);

const _: () = assert!(core::mem::size_of::<DfaEndo>() == 8);
const _: () = assert!(core::mem::align_of::<DfaEndo>() == 8);

impl DfaEndo {
    pub const IDENTITY: Self = Self(LexEndo16::IDENTITY);

    #[inline(always)]
    pub const fn pad_nibbles<const N: usize>() -> u64 {
        assert!(N <= 16, "DfaEndo state count N must be <= 16");
        let mut pad = 0u64;
        let mut q = N;
        while q < 16 {
            pad |= (q as u64) << (q * 4);
            q += 1;
        }
        pad
    }

    #[inline(always)]
    pub const fn state_mask<const N: usize>() -> u64 {
        assert!(N <= 16, "DfaEndo state count N must be <= 16");
        if N == 16 {
            u64::MAX
        } else {
            (1u64 << (N * 4)) - 1
        }
    }

    /// Pack an `N`-state `[u8; N]` transition table (`N <= 16`) into `LexEndo16`, returning `None`
    /// if any entry is `>= N`.
    #[inline]
    pub fn pack_table<const N: usize>(table: &[u8; N]) -> Option<LexEndo16> {
        let mut packed = Self::pad_nibbles::<N>();
        let mut bad = 0u8;
        for (q, &dst) in table.iter().enumerate() {
            bad |= u8::from(dst >= N as u8);
            packed |= u64::from(dst & 0xF) << (q * 4);
        }
        (bad == 0).then_some(LexEndo16(packed))
    }

    /// Unpack a `LexEndo16` back into an `N`-state `[u8; N]` table (`N <= 16`), returning `None`
    /// if any unused nibble `N..16` moved from its fixed point or any active nibble is `>= N`.
    #[inline]
    pub fn unpack_table<const N: usize>(wire: LexEndo16) -> Option<[u8; N]> {
        if (wire.0 & !Self::state_mask::<N>()) != Self::pad_nibbles::<N>() {
            return None;
        }
        let mut table = [0u8; N];
        let mut bad = 0u8;
        for (q, slot) in table.iter_mut().enumerate() {
            let dst = wire.eval(q as u8);
            bad |= u8::from(dst >= N as u8);
            *slot = dst;
        }
        (bad == 0).then_some(table)
    }

    #[inline]
    pub fn from_table<const N: usize>(table: &[u8; N]) -> Option<Self> {
        Self::pack_table(table).map(Self)
    }

    #[inline]
    pub fn to_table<const N: usize>(self) -> Option<[u8; N]> {
        Self::unpack_table(self.0)
    }

    #[inline(always)]
    pub const fn eval(self, q: u8) -> u8 {
        self.0.eval(q)
    }
}

impl Monoid for DfaEndo {
    #[inline(always)]
    fn identity() -> Self {
        Self::IDENTITY
    }

    #[inline(always)]
    fn combine(&self, other: &Self) -> Self {
        Self(self.0.combine_const(other.0))
    }

    #[inline(always)]
    fn as_dfa_endo_slice(items: &[Self]) -> Option<&[DfaEndo]> {
        Some(items)
    }
}

impl CopyMonoid for DfaEndo {
    const IDENTITY: Self = Self::IDENTITY;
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
            nodes[i] = nodes[2 * i].combine_const(nodes[2 * i + 1]);
        }
        Self { size, nodes }
    }

    fn update(&mut self, idx: usize, val: LexEndo16) {
        let mut p = self.size + idx;
        self.nodes[p] = val;
        p >>= 1;
        while p >= 1 {
            self.nodes[p] = self.nodes[2 * p].combine_const(self.nodes[2 * p + 1]);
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
                left_acc = left_acc.combine_const(self.nodes[l]);
                l += 1;
            }
            if (r & 1) == 1 {
                r -= 1;
                right_acc = self.nodes[r].combine_const(right_acc);
            }
            l >>= 1;
            r >>= 1;
        }
        left_acc.combine_const(right_acc).eval(q_in)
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

/// Fast zero-allocation $O(N)$ SWAR filter returning `true` only if `raw` contains at least one
/// syntactic `R"dchar*(` candidate (including `R` separated from `"` by C++20 line splices).
pub fn has_cpp20_raw_string_candidate(raw: &[u8]) -> bool {
    const LOW7: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    const QUOTES: u64 = 0x0101_0101_0101_0101 * (b'"' as u64);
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
