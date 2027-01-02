//! Common wire ABI and tables for the byte -> token -> delimiter -> ANSV pipeline.
//! Indices are local to a TU. Missing links and inactive expression slots use [`NONE`].

/// Canonical ANSV minimum in the GPU ABI. The root `MinAnsvKey` default
/// retains the host-only `Option` representation used by `gpucc-fe`.
pub use crate::GpuMinAnsvKey as MinAnsvKey;

pub const NONE: u32 = u32::MAX;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuToken {
    /// Physical source byte position (not a UTF-8 character index).
    pub offset: u32,
    pub len: u32,
    pub kind: u16,
    pub flags: u16,
    /// Low word of the `PolyHashEndo64` hash of the spelling.
    pub sym_hash_lo: u32,
}

impl GpuToken {
    pub const EMPTY: Self = Self {
        offset: 0,
        len: 0,
        kind: 0,
        flags: 0,
        sym_hash_lo: 0,
    };
    pub const ANGLE: u16 = 1;
    pub const KEYWORD: u16 = 2;
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuExprNode {
    pub left_child: u32,
    pub right_child: u32,
    pub parent: u32,
    /// Binding strength, or `NONE` for inactive tokens (including grouping delimiters).
    pub aux: u32,
}

impl GpuExprNode {
    pub const EMPTY: Self = Self {
        left_child: NONE,
        right_child: NONE,
        parent: NONE,
        aux: NONE,
    };
}

const _: () = {
    assert!(size_of::<GpuToken>() == 16 && core::mem::offset_of!(GpuToken, flags) == 10);
    assert!(size_of::<GpuExprNode>() == 16);
};

/// Single-character punctuators have their ASCII value. Keywords with distinct
/// syntactic roles and the alternative operator spellings are classified eagerly.
pub mod token_kind {
    pub const IDENT: u16 = 128;
    pub const NUMBER: u16 = 129;
    pub const STRING: u16 = 130;
    pub const CHARACTER: u16 = 131;
    pub const KEYWORD: u16 = 132;
    pub const TEMPLATE: u16 = 133;
    pub const CAST: u16 = 134;
    pub const OPERATOR: u16 = 135;
    pub const RETURN: u16 = 136;
    pub const VALUE: u16 = 137;
    pub const SCOPE: u16 = 138;
    pub const ARROW: u16 = 139;
    pub const ARROW_STAR: u16 = 140;
    pub const DOT_STAR: u16 = 141;
    pub const ELLIPSIS: u16 = 142;
    pub const INC: u16 = 143;
    pub const DEC: u16 = 144;
    pub const SHL: u16 = 145;
    pub const SHR: u16 = 146;
    pub const LAUNCH: u16 = 147;
    pub const END_LAUNCH: u16 = 148;
    pub const LE: u16 = 149;
    pub const GE: u16 = 150;
    pub const EQ: u16 = 151;
    pub const NE: u16 = 152;
    pub const AND: u16 = 153;
    pub const OR: u16 = 154;
    pub const SPACESHIP: u16 = 155;
    pub const PASTE: u16 = 156;
    pub const ADD_EQ: u16 = 157;
    pub const SUB_EQ: u16 = 158;
    pub const MUL_EQ: u16 = 159;
    pub const DIV_EQ: u16 = 160;
    pub const MOD_EQ: u16 = 161;
    pub const AND_EQ: u16 = 162;
    pub const OR_EQ: u16 = 163;
    pub const XOR_EQ: u16 = 164;
    pub const SHL_EQ: u16 = 165;
    pub const SHR_EQ: u16 = 166;
    pub const PREFIX: u16 = 167;
    pub const UNKNOWN: u16 = 168;
    pub const LPAREN: u16 = b'(' as u16;
    pub const RPAREN: u16 = b')' as u16;
    pub const LBRACKET: u16 = b'[' as u16;
    pub const RBRACKET: u16 = b']' as u16;
    pub const LBRACE: u16 = b'{' as u16;
    pub const RBRACE: u16 = b'}' as u16;
    pub const LT: u16 = b'<' as u16;
    pub const GT: u16 = b'>' as u16;
}

use token_kind::*;

/// `>` runs are kept as separate atoms until the depth-segmented angle pass:
/// neither `>>` nor `>>>` can be classified correctly using byte lookahead alone.
pub const PUNCTUATORS: &[(&[u8], u16)] = &[
    (b"%:%:", PASTE),
    (b"->*", ARROW_STAR),
    (b"...", ELLIPSIS),
    (b"<<<", LAUNCH),
    (b"<<=", SHL_EQ),
    (b">>=", SHR_EQ),
    (b"<=>", SPACESHIP),
    (b"::", SCOPE),
    (b"->", ARROW),
    (b".*", DOT_STAR),
    (b"++", INC),
    (b"--", DEC),
    (b"<<", SHL),
    (b"<=", LE),
    (b">=", GE),
    (b"==", EQ),
    (b"!=", NE),
    (b"&&", AND),
    (b"||", OR),
    (b"##", PASTE),
    (b"+=", ADD_EQ),
    (b"-=", SUB_EQ),
    (b"*=", MUL_EQ),
    (b"/=", DIV_EQ),
    (b"%=", MOD_EQ),
    (b"&=", AND_EQ),
    (b"|=", OR_EQ),
    (b"^=", XOR_EQ),
    (b"<:", LBRACKET),
    (b":>", RBRACKET),
    (b"<%", LBRACE),
    (b"%>", RBRACE),
    (b"%:", b'#' as u16),
];

pub const KEYWORDS: &str = "alignas alignof and and_eq asm auto bitand bitor bool break case catch char char8_t char16_t char32_t class compl concept const consteval constexpr constinit const_cast continue co_await co_return co_yield decltype default delete do double dynamic_cast else enum explicit export extern false float for friend goto if inline int long mutable namespace new noexcept not not_eq nullptr operator or or_eq private protected public register reinterpret_cast requires return short signed sizeof static static_assert static_cast struct switch template this thread_local throw true try typedef typeid typename union unsigned using virtual void volatile wchar_t while xor xor_eq restrict _Alignas _Alignof _Atomic _Bool _Complex _Generic _Imaginary _Noreturn _Static_assert _Thread_local __global__ __device__ __host__ __shared__ __constant__ __managed__ __restrict__ __forceinline__ __noinline__ __launch_bounds__";

pub fn keyword_kind(word: &str) -> u16 {
    match word {
        "template" => TEMPLATE,
        "operator" => OPERATOR,
        "static_cast" | "reinterpret_cast" | "dynamic_cast" | "const_cast" => CAST,
        "return" | "co_return" | "throw" => RETURN,
        "true" | "false" | "nullptr" | "this" => VALUE,
        "sizeof" | "alignof" | "_Alignof" | "new" | "delete" | "co_await" => PREFIX,
        "and" => AND,
        "or" => OR,
        "not" => b'!' as u16,
        "bitand" => b'&' as u16,
        "bitor" => b'|' as u16,
        "compl" => b'~' as u16,
        "xor" => b'^' as u16,
        "and_eq" => AND_EQ,
        "or_eq" => OR_EQ,
        "xor_eq" => XOR_EQ,
        "not_eq" => NE,
        _ => KEYWORD,
    }
}

/// Lower numbers bind less tightly. Zero is reserved for statement boundaries.
pub const fn precedence(k: u16) -> u32 {
    match k {
        RETURN | LBRACE | RBRACE => 0,
        ADD_EQ..=SHR_EQ => 2,
        OR => 4,
        AND => 5,
        EQ | NE => 9,
        LT | GT | LE | GE => 10,
        SPACESHIP => 11,
        SHL | SHR => 12,
        DOT_STAR | ARROW_STAR => 15,
        PREFIX => 16,
        INC | DEC | ARROW | LPAREN | LBRACKET | LAUNCH => 17,
        SCOPE => 18,
        0..=127 => match k as u8 {
            b';' => 0,
            b',' => 1,
            b'=' => 2,
            b'?' | b':' => 3,
            b'|' => 6,
            b'^' => 7,
            b'&' => 8,
            b'+' | b'-' => 13,
            b'*' | b'/' | b'%' => 14,
            b'!' | b'~' => 16,
            b'.' => 17,
            _ => 19,
        },
        _ => 19,
    }
}

mod oracle;
pub use oracle::cpu_parse_tu;

/// Borrowed, TU-local slice of a dense parse wave. Source offsets refer to
/// physical bytes, including any phase-2 line splices inside a token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParseTuView<'a> {
    pub source: &'a [u8],
    pub tokens: &'a [GpuToken],
    pub depth: &'a [u32],
    pub match_idx: &'a [u32],
    pub parent_open: &'a [u32],
    pub nodes: &'a [GpuExprNode],
}

/// Owning counterpart for a single TU on hosts without a GPU. Like the GPU
/// backend this doesn't retain a private copy of the source.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CpuParsedTu {
    pub tokens: Vec<GpuToken>,
    pub depth: Vec<u32>,
    pub match_idx: Vec<u32>,
    pub parent_open: Vec<u32>,
    pub nodes: Vec<GpuExprNode>,
}

impl CpuParsedTu {
    pub fn as_view<'a>(&'a self, source: &'a [u8]) -> ParseTuView<'a> {
        ParseTuView {
            source,
            tokens: &self.tokens,
            depth: &self.depth,
            match_idx: &self.match_idx,
            parent_open: &self.parent_open,
            nodes: &self.nodes,
        }
    }
}
