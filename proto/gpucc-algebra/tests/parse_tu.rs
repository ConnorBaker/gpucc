#![forbid(unsafe_code)]
//! Pinned TU-local wire fixtures. A live HAL and SPIR-V comparison lives
//! downstream in gpucc-ng/tests/gpu_parse_wave_cir_e2e.rs (no reverse dep).
use gpucc_algebra::{
    GpuExprNode, GpuToken, ParseTuView, cpu_parse_tu, frontend::NONE as X, token_kind::*,
};

#[test]
fn exact_dense_wire_words_and_borrowing() {
    let source = b"a=(b+c)*d;";
    let cols = cpu_parse_tu(source);
    let tokens: Vec<_> = source
        .iter()
        .enumerate()
        .map(|(i, &b)| GpuToken {
            offset: i as u32,
            len: 1,
            kind: if b.is_ascii_alphabetic() {
                IDENT
            } else {
                b.into()
            },
            flags: 0,
            sym_hash_lo: u32::from(b) + 1,
        })
        .collect();
    let nodes = [
        [X, X, 1, 19],
        [0, 7, X, 2],
        [X; 4],
        [X, X, 4, 19],
        [3, 5, 7, 13],
        [X, X, 4, 19],
        [X; 4],
        [4, 8, 1, 14],
        [X, X, 7, 19],
        [X; 4],
    ]
    .map(|[left_child, right_child, parent, aux]| GpuExprNode {
        left_child,
        right_child,
        parent,
        aux,
    });
    let expected = ParseTuView {
        source,
        tokens: &tokens,
        depth: &[0, 0, 0, 1, 1, 1, 1, 0, 0, 0],
        match_idx: &[X, X, 6, X, X, X, 2, X, X, X],
        parent_open: &[X, X, X, 2, 2, 2, X, X, X, X],
        nodes: &nodes,
    };
    let borrowed = cols.as_view(source);
    assert_eq!(borrowed, expected);
    assert!(std::ptr::eq(borrowed.tokens, cols.tokens.as_slice()));
    assert!(std::ptr::eq(borrowed.nodes, cols.nodes.as_slice()));
    assert!(std::ptr::eq(borrowed.source, source.as_slice()));
}
#[test]
fn nested_template_launch_grouping_and_splice_hash_parity() {
    let source = b"F<A<T>><<<a,b>>>(x[y]);";
    let p = cpu_parse_tu(source);
    let v = p.as_view(source);
    assert_eq!(
        v.tokens.iter().map(|t| t.kind).collect::<Vec<_>>(),
        [
            IDENT, LT, IDENT, LT, IDENT, GT, GT, LAUNCH, IDENT, 44, IDENT, END_LAUNCH, LPAREN,
            IDENT, LBRACKET, IDENT, RBRACKET, RPAREN, 59
        ]
    );
    assert_eq!(
        v.match_idx,
        [X, 6, X, 5, X, 3, 1, 11, X, X, X, 7, 17, X, 16, X, 14, 12, X]
    );
    assert_eq!(
        v.parent_open,
        [X, X, 1, 1, 3, 1, X, X, 7, 7, 7, X, X, 12, 12, 14, 12, X, X]
    );
    assert_eq!(
        v.depth,
        [0, 0, 1, 1, 2, 2, 1, 0, 1, 1, 1, 1, 0, 1, 1, 2, 2, 1, 0]
    );
    assert_eq!(
        v.tokens
            .iter()
            .filter(|t| t.flags == GpuToken::ANGLE)
            .count(),
        4
    );
    let a = cpu_parse_tu(b"int x=foo>>2;");
    let mut b = cpu_parse_tu(b"i\\\nnt x=fo\\\r\no>\\\n>2;");
    assert_eq!(
        [b.tokens[0].len, b.tokens[3].len, b.tokens[4].len],
        [5, 6, 4]
    );
    assert_eq!(b.tokens[4].kind, SHR);
    for (physical, logical) in b.tokens.iter_mut().zip(&a.tokens) {
        physical.offset = logical.offset;
        physical.len = logical.len;
    }
    assert_eq!(a, b);
}
#[test]
fn assignment_ties_and_inactive_delimiters() {
    let p = cpu_parse_tu(b"a=b=c;d-e-f;");
    assert_eq!(p.nodes[1].right_child, 3);
    assert_eq!(p.nodes[9].left_child, 7);
    let broken = cpu_parse_tu(b"(x]");
    assert_eq!(broken.match_idx, [X; 3]);
    assert_eq!(broken.nodes[0], GpuExprNode::EMPTY);
    assert_eq!(broken.nodes[2], GpuExprNode::EMPTY);
    assert_eq!(cpu_parse_tu(b""), Default::default());
}

#[test]
fn c_pp_numbers_escapes_digraphs_and_spliced_compound_shifts() {
    let src = b"a<:1:> = <%1e-5,0x1.fp+3,'\\'', '\\\"',\"/* x */\"%>; x>\\\n>=2; y>\\\r\n>1;";
    let p = cpu_parse_tu(src);
    let words: Vec<_> = p
        .tokens
        .iter()
        .map(|t| {
            let start = t.offset as usize;
            std::str::from_utf8(&src[start..start + t.len as usize]).unwrap()
        })
        .collect();
    assert_eq!(
        words,
        [
            "a",
            "<:",
            "1",
            ":>",
            "=",
            "<%",
            "1e-5",
            ",",
            "0x1.fp+3",
            ",",
            "'\\''",
            ",",
            "'\\\"'",
            ",",
            "\"/* x */\"",
            "%>",
            ";",
            "x",
            ">\\\n>=",
            "2",
            ";",
            "y",
            ">\\\r\n>",
            "1",
            ";"
        ]
    );
    assert_eq!(p.match_idx[1], 3);
    assert_eq!(p.match_idx[5], 15);
    for (i, k) in [
        (6, NUMBER),
        (8, NUMBER),
        (10, CHARACTER),
        (12, CHARACTER),
        (14, STRING),
        (18, SHR_EQ),
        (22, SHR),
    ] {
        assert_eq!(p.tokens[i].kind, k, "token {i}");
    }
}
