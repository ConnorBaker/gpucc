//! Shared `#[repr(C)]` Algebraic Compiler Monoids, C++20 Splice + Raw-String Pipeline,
//! & Pure-Rust CPU Reference Scans (RFC-0001 §3.1 & §3.4).
//!
//! Both monoids are strictly associative, non-commutative, and bitwise-identical between CPU reference
//! execution and `PhysicalStorageBuffer64` SPIR-V 1.6 compute kernels.

/// Associative (not necessarily commutative!) monoid trait shared with Vulkan compute kernels.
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
// (RFC-0001 §3.1: End(Q_16) packed into 16 * 4-bit nibbles = u64)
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

impl LexEndo16 {
    /// Evaluate endomorphism on incoming state `q in 0..16`.
    #[inline(always)]
    pub const fn eval(self, q: u8) -> u8 {
        ((self.0 >> ((q as u32) * 4)) & 0xF) as u8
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
        let shift = (src_q as u32) * 4;
        let cleared = self.0 & !(0xFu64 << shift);
        Self(cleared | (((dst_q & 0xF) as u64) << shift))
    }

    /// Build packed `LexEndo16` transition table for a single source byte `b` (RFC-0001 §3.1).
    pub const fn from_source_byte(b: u8) -> Self {
        use lex_state::*;
        let is_digit = b.is_ascii_digit();
        let is_alpha = b.is_ascii_alphabetic() || b == b'_' || b == b'$';
        let is_alnum = is_alpha || is_digit;

        // Default Code(0) transition on byte `b`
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
                // Spliced `\<LF>` and `\<CRLF>` inside `"..."` remain inside `STR`!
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
                // Spliced `\<LF>` and `\<CRLF>` inside `'...'` remain inside `CHR`!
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

    /// Evaluate $F_{[l, r)}(q_{\text{in}})$ in $O(\log M)$ time.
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

/// Parse unspliced C++20 `R"delim(...)delim"` starting at `raw_quote_open` (`raw[raw_quote_open] == b'"'`).
/// Returns physical index `raw_quote_close` of the closing `"` in `raw` if well-formed.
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
    let need_after_rparen = delim.len() + 1; // `delim` + `"`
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
/// raw-string `R"delim(...)delim"` causal jump & post-literal `ud-suffix` guard, returning the
/// exact lexical state (`lex_state::*`) after every physical byte of `raw`.
pub fn lex_cpp20_source_states_with<F>(raw: &[u8], mut scan_inclusive: F) -> Result<Vec<u8>, String>
where
    F: FnMut(&[LexEndo16]) -> Result<Vec<LexEndo16>, String>,
{
    if raw.is_empty() {
        return Ok(Vec::new());
    }

    // Step A1.0: Phase-2 `\` + `\n` / `\r\n` splice compaction with reversible index map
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

    // Check if sparse Step A1.2 candidates exist:
    //   1. `'R'` followed by `'"'` (potential raw-string opener)
    //   2. `'"'` or `'\''` immediately followed by `[a-zA-Z_$]` (potential post-literal `ud-suffix`)
    let mut has_candidates = false;
    for k in 1..spliced.len() {
        if (spliced[k - 1] == b'R' && spliced[k] == b'"')
            || ((spliced[k - 1] == b'"' || spliced[k - 1] == b'\'') && is_ident_start(spliced[k]))
        {
            has_candidates = true;
            break;
        }
    }

    let mut raw_string_physical_spans: Vec<(usize, usize)> = Vec::new();

    if has_candidates {
        let mut seg = EndoSegTree::build(&endos);
        let mut cur_pos = 0usize;
        let mut cur_state = lex_state::CODE;
        let mut k = 1usize;

        while k < spliced.len() {
            let prev_b = spliced[k - 1];
            let cur_b = spliced[k];

            // Event A: Post-literal `ud-suffix` (`"hello "R` or `'x'R` -> `IDENT`, never raw-string prefix!)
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

            // Event B: Candidate raw-string opener `R"` at `k` (`spliced[k - 1] == b'R'`, `spliced[k] == b'"'`)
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

                        // Also guard optional `ud-suffix` immediately following raw string `R"(...)"_ud`!
                        if sp_close + 1 < spliced.len() && is_ident_start(spliced[sp_close + 1]) {
                            let patched = endos[sp_close + 1]
                                .with_override(lex_state::CODE, lex_state::IDENT);
                            endos[sp_close + 1] = patched;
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

    // Execute the full associative `LexEndo16` prefix scan on the target engine (Vulkan GPU / CPU)
    let scanned = scan_inclusive(&endos)?;
    let mut spliced_states = Vec::with_capacity(scanned.len());
    for &e in &scanned {
        spliced_states.push(e.eval(lex_state::CODE));
    }

    // Project states back to physical `raw` bytes (propagating active state across Phase-2 splices
    // and restoring unspliced raw-string bodies per ISO C++20 `[lex.phases]` Phase-2 reversion).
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

// ============================================================================
// Kernel 2 Monoid: `AffineAlign` — Closed-Form 3-Tuple Struct/Section Layout
// (RFC-0001 §3.4.2: f_{p, a, s}(x) = align_up(x + p, a) + s)
// ============================================================================

/// 16-byte aligned 3-tuple affine alignment monoid `(p: pre_pad, a: align, s: post_size)`.
/// Fields are private to enforce the dyadic alignment invariant `a.is_power_of_two() && p < a`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct AffineAlign {
    /// Pre-alignment phase residue `p in [0, a)`.
    p: u32,
    /// Power-of-two alignment `a = 2^k` (`1, 2, 4, 8, 16, 32, 64, 4096, ...`).
    a: u32,
    /// Post-alignment byte advance `s`.
    s: u64,
}

pub type AffineLayoutMonoid = AffineAlign;

/// Wrapping power-of-two alignment matching SPIR-V `OpIAdd` / `OpISub` / `OpBitwiseAnd`.
#[inline(always)]
pub const fn align_up_u64(x: u64, a: u64) -> u64 {
    debug_assert!(a.is_power_of_two());
    let mask = a.wrapping_sub(1);
    x.wrapping_add(mask) & !mask
}

impl AffineAlign {
    /// Validated constructor enforcing `align.is_power_of_two()` and `pre_pad < align`.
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

    /// Fallible constructor returning `None` if `!align.is_power_of_two() || pre_pad >= align`.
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

    /// Embed a single struct field or ELF section with power-of-two `align` and byte `size`.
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

    /// Evaluate the affine advance function `f_{p, a, s}(x) = align_up(x + p, a) + s` (wrapping mod 2^64).
    #[inline(always)]
    pub const fn apply(self, x: u64) -> u64 {
        align_up_u64(x.wrapping_add(self.p as u64), self.a as u64).wrapping_add(self.s)
    }

    /// Given exclusive prefix `prefix_before` from starting offset `0`, compute exact field offset.
    #[inline(always)]
    pub const fn offset_after_prefix(prefix_before: Self, field_align: u32) -> u64 {
        assert!(
            field_align.is_power_of_two(),
            "field_align must be a power of two"
        );
        let end_before = prefix_before.apply(0);
        align_up_u64(end_before, field_align as u64)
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
