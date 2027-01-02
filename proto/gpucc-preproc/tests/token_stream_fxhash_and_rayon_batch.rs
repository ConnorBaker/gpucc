//! Integration tests for `gpucc-preproc` `FxHashMap`/`FxHashSet` determinism, `rayon` parallel
//! multi-TU batch preprocessing, and the zero-text-serialization [`PreprocTokenStream`] API
//! (`FileId`, `SourceFileTable`, 1-based `(line, col)` across comments/splicing/raw-strings,
//! `#line` remapping, `is_system_header` propagation, `##`/`#` token boundaries, and `-dM` dumps).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gpucc_preproc::{
    BatchTuJob, BatchTuSource, FileId, HeaderCache, LangMode, PpToken, PpTokenKind, PreprocConfig,
    PreprocError, PreprocTarget, Preprocessor, TokenLocation, WarningKind, preprocess_batch,
    preprocess_tokens_batch,
};

#[test]
fn token_stream_exact_file_id_line_col_and_system_header_provenance() {
    let cache = Arc::new(HeaderCache::new());

    // System header that transitively includes a relative sibling `"sys_detail.h"`.
    cache.insert_virtual_file(
        "/sys/inc/sys_detail.h",
        b"#pragma once\ntypedef unsigned long sys_u64_t;\n",
    );
    cache.insert_virtual_file(
        "/sys/inc/sys_api.h",
        b"#pragma once\n#include \"sys_detail.h\"\n#define SYS_WRAP(v) ((sys_u64_t)(v))\nint sys_global_flag;\n",
    );

    // User `-include` pre-include and user `#include` header.
    cache.insert_virtual_file(
        "/proj/inc/pre_defs.h",
        b"#pragma once\nint pre_included_sym = 7;\n",
    );
    cache.insert_virtual_file(
        "/proj/inc/user_hdr.h",
        b"#ifndef USER_HDR_H\n#define USER_HDR_H\nint user_hdr_val = 99;\n#endif\n",
    );

    let root_src = concat!(
        "#include <stdint.h>\n",
        "#include <sys_api.h>\n",
        "#include \"user_hdr.h\"\n",
        "int/*block*/alpha = 42;\n",
        "int \\\n",
        "spliced_var = SYS_WRAP(alpha);\n",
        "const char *raw = R\"delim(first\n",
        "   second)delim\"; int after_raw = 1;\n",
        "#pragma GCC diagnostic push\n",
    );

    let cfg = PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::Cxx20)
        .with_nostdlibinc()
        .add_include_dir("/proj/inc")
        .add_isystem("/sys/inc")
        .add_pre_include("pre_defs.h");
    let pp = Preprocessor::new(cfg, Arc::clone(&cache));

    let root_path = Path::new("/proj/src/main.cpp");
    let stream = pp
        .preprocess_tokens_str(root_src, root_path)
        .expect("preprocess_tokens_str succeeded");

    // 1. Index 0 is always FileId::SYNTHETIC; FileId(1) is always the root translation unit.
    let syn_entry = stream.file_entry(FileId::SYNTHETIC);
    assert_eq!(syn_entry.id, FileId::SYNTHETIC);
    assert_eq!(syn_entry.logical_name, "<synthetic>");
    assert!(!syn_entry.is_system_header);

    let root_entry = stream.file_entry(FileId(1));
    assert_eq!(root_entry.id, FileId(1));
    assert_eq!(root_entry.logical_name, "/proj/src/main.cpp");
    assert_eq!(root_entry.physical_path.as_deref(), Some(root_path));
    assert!(!root_entry.is_system_header);
    assert!(root_entry.digest.is_some());

    // Synthetic tokens created via `PpToken::new` resolve safely to `<synthetic>`.
    let synth_tok = PpToken::new(PpTokenKind::Ident("tmp".to_string()), false, false, 1);
    assert_eq!(stream.token_file(&synth_tok).id, FileId::SYNTHETIC);

    // 2. Verify system vs user header classification across `-include`, `<stdint.h>`,
    //    `-isystem` `<sys_api.h>`, relative `"sys_detail.h"` inside `-isystem`, and `"user_hdr.h"`.
    let find_ident = |name: &str| -> &PpToken {
        stream
            .tokens
            .iter()
            .find(|t| t.as_ident() == Some(name))
            .unwrap_or_else(|| panic!("missing identifier `{name}` in token stream"))
    };

    let pre_tok = find_ident("pre_included_sym");
    assert!(!pre_tok.is_system_header);
    assert_eq!(
        stream.token_file(pre_tok).logical_name,
        "/proj/inc/pre_defs.h"
    );
    assert!(!stream.token_file(pre_tok).is_system_header);
    assert_eq!((pre_tok.line, pre_tok.col), (2, 5));

    let stdint_tok = find_ident("uint64_t");
    assert!(stdint_tok.is_system_header);
    assert!(stream.token_file(stdint_tok).is_system_header);
    assert!(
        stream
            .token_file(stdint_tok)
            .logical_name
            .ends_with("/stdint.h")
    );

    let sys_detail_tok = find_ident("sys_u64_t");
    assert!(
        sys_detail_tok.is_system_header,
        "relative include inside `-isystem` header must inherit is_system_header = true"
    );
    assert_eq!(
        stream.token_file(sys_detail_tok).logical_name,
        "/sys/inc/sys_detail.h"
    );

    let sys_tok = find_ident("sys_global_flag");
    assert!(sys_tok.is_system_header);
    assert_eq!(stream.token_file(sys_tok).logical_name, "/sys/inc/sys_api.h");
    assert_eq!((sys_tok.line, sys_tok.col), (4, 5));

    let user_tok = find_ident("user_hdr_val");
    assert!(!user_tok.is_system_header);
    assert_eq!(
        stream.token_file(user_tok).logical_name,
        "/proj/inc/user_hdr.h"
    );
    assert_eq!((user_tok.line, user_tok.col), (3, 5));

    // 3. Verify exact 1-based `(line, col)` and whitespace provenance in root TU (`FileId(1)`).
    // Line 4: `int/*block*/alpha = 42;`
    // `int` at col 1..4, `/*block*/` at col 4..13, `alpha` at col 13!
    let alpha_idx = stream
        .tokens
        .iter()
        .position(|t| t.as_ident() == Some("alpha") && t.line == 4)
        .expect("found `alpha` declaration on line 4");
    let int_tok = &stream.tokens[alpha_idx - 1];
    let alpha_tok = &stream.tokens[alpha_idx];
    let eq_tok = &stream.tokens[alpha_idx + 1];
    let lit42_tok = &stream.tokens[alpha_idx + 2];
    let semi_tok = &stream.tokens[alpha_idx + 3];

    assert_eq!(
        int_tok.location(),
        TokenLocation {
            file_id: FileId(1),
            line: 4,
            col: 1,
            is_system_header: false,
        }
    );
    assert_eq!(
        alpha_tok.location(),
        TokenLocation {
            file_id: FileId(1),
            line: 4,
            col: 13,
            is_system_header: false,
        }
    );
    assert!(
        alpha_tok.leading_space && alpha_tok.leading_whitespace() && !alpha_tok.starts_line,
        "stripped block comment must set leading_space on `alpha`"
    );
    assert_eq!((eq_tok.line, eq_tok.col), (4, 19));
    assert_eq!((lit42_tok.line, lit42_tok.col), (4, 21));
    assert_eq!((semi_tok.line, semi_tok.col), (4, 23));
    assert!(!semi_tok.leading_whitespace());

    // Line 5-6: `int \` on line 5 col 1, `spliced_var = SYS_WRAP(alpha);` on line 6 col 1.
    let spliced_idx = stream
        .tokens
        .iter()
        .position(|t| t.as_ident() == Some("spliced_var"))
        .expect("found `spliced_var`");
    let spliced_int = &stream.tokens[spliced_idx - 1];
    let spliced_var = &stream.tokens[spliced_idx];
    assert_eq!((spliced_int.line, spliced_int.col), (5, 1));
    assert_eq!((spliced_var.line, spliced_var.col), (6, 1));

    // `SYS_WRAP(alpha)` was defined in system header `/sys/inc/sys_api.h` but invoked in root TU
    // at line 6, col 15: all expanded tokens carry the root TU call-site provenance!
    let lparen_expansion = &stream.tokens[spliced_idx + 2];
    assert!(lparen_expansion.is_punct("("));
    assert_eq!(
        lparen_expansion.location(),
        TokenLocation {
            file_id: FileId(1),
            line: 6,
            col: 15,
            is_system_header: false,
        }
    );

    // Line 7-8: multi-line raw string `const char *raw = R"delim(first\n   second)delim"; int after_raw = 1;`
    // On line 8: `   second)delim"` occupies cols 1..=16, `;` is at col 17, space at 18, `int` at 19,
    // `after_raw` at 23!
    let raw_var_idx = stream
        .tokens
        .iter()
        .position(|t| t.as_ident() == Some("raw"))
        .expect("found `raw`");
    let raw_lit_tok = &stream.tokens[raw_var_idx + 2];
    assert!(matches!(raw_lit_tok.kind, PpTokenKind::StringLit(_)));
    assert_eq!((raw_lit_tok.line, raw_lit_tok.col), (7, 19));

    let after_raw_idx = stream
        .tokens
        .iter()
        .position(|t| t.as_ident() == Some("after_raw"))
        .expect("found `after_raw`");
    let after_raw_int = &stream.tokens[after_raw_idx - 1];
    let after_raw_tok = &stream.tokens[after_raw_idx];
    assert_eq!((after_raw_int.line, after_raw_int.col), (8, 19));
    assert_eq!((after_raw_tok.line, after_raw_tok.col), (8, 23));

    // Line 9: `#pragma GCC diagnostic push` carries root `FileId(1)`, `line = 9`, `pragma_line = true`.
    let pragma_hash = stream
        .tokens
        .iter()
        .find(|t| t.pragma_line && t.is_punct("#"))
        .expect("found `#pragma` token");
    assert_eq!(pragma_hash.file_id, FileId(1));
    assert_eq!(pragma_hash.line, 9);
    assert!(!pragma_hash.is_system_header);

    // 4. Verify zero-roundtrip lazy text rendering matches `preprocess_str` byte-for-byte.
    let full_out = pp
        .preprocess_str(root_src, root_path)
        .expect("preprocess_str succeeded");
    assert_eq!(stream.render_text(), full_out.text);
    assert_eq!(stream.tokens, full_out.tokens);
    assert_eq!(stream.files, full_out.files);
    assert_eq!(stream.md_dependencies(), full_out.md_dependencies());
    assert_eq!(stream.mmd_dependencies(), full_out.mmd_dependencies());
    let converted = stream.into_output();
    assert_eq!(converted.text, full_out.text);
}

#[test]
fn line_directive_updates_effective_line_and_logical_file_id_while_preserving_system_flag() {
    let cache = Arc::new(HeaderCache::new());
    cache.insert_virtual_file(
        "/sys/gen_sys.h",
        concat!(
            "#pragma once\n",
            "#line 400 \"virtual_sys_table.inc\"\n",
            "int sys_remapped_sym = __LINE__;\n",
        )
        .as_bytes(),
    );

    let src = concat!(
        "#include <gen_sys.h>\n",
        "int before_line = __LINE__;\n",
        "#line 500\n",
        "int shifted_same_file = __LINE__;\n",
        "#define TARGET_LINE 910\n",
        "#define TARGET_FILE \"parser.y\"\n",
        "#line TARGET_LINE TARGET_FILE\n",
        "int remapped_user = __LINE__;\n",
        "const char *remapped_name = __FILE__;\n",
    );

    let cfg = PreprocConfig::new(PreprocTarget::AArch64Linux, LangMode::C11)
        .with_nostdinc(true)
        .add_isystem("/sys");
    let pp = Preprocessor::new(cfg, cache);
    let root_path = Path::new("/work/tu.c");
    let stream = pp.preprocess_tokens_str(src, root_path).unwrap();

    let find_decl = |name: &str| -> (usize, &PpToken) {
        let idx = stream
            .tokens
            .iter()
            .position(|t| t.as_ident() == Some(name))
            .unwrap_or_else(|| panic!("missing `{name}`"));
        (idx, &stream.tokens[idx])
    };

    // 1. Inside `-isystem` header after `#line 400 "virtual_sys_table.inc"`:
    //    logical_name changes, physical_path stays `/sys/gen_sys.h`, `is_system_header` stays `true`!
    let (sys_idx, sys_sym) = find_decl("sys_remapped_sym");
    assert_eq!(sys_sym.line, 400);
    assert!(sys_sym.is_system_header);
    let sys_file = stream.token_file(sys_sym);
    assert_eq!(sys_file.logical_name, "virtual_sys_table.inc");
    assert_eq!(
        sys_file.physical_path.as_deref(),
        Some(Path::new("/sys/gen_sys.h"))
    );
    assert!(sys_file.is_system_header);
    assert_eq!(stream.tokens[sys_idx + 2].spelling(), "400");

    // 2. Root TU before `#line`: physical line 2, `FileId(1)`.
    let (before_idx, before_sym) = find_decl("before_line");
    assert_eq!(before_sym.file_id, FileId(1));
    assert_eq!(before_sym.line, 2);
    assert!(!before_sym.is_system_header);
    assert_eq!(stream.tokens[before_idx + 2].spelling(), "2");

    // 3. `#line 500` without filename keeps `FileId(1)` and shifts effective line to 500.
    let (shift_idx, shift_sym) = find_decl("shifted_same_file");
    assert_eq!(shift_sym.file_id, FileId(1));
    assert_eq!(shift_sym.line, 500);
    assert_eq!(stream.tokens[shift_idx + 2].spelling(), "500");

    // 4. Macro-computed `#line TARGET_LINE TARGET_FILE` interns a distinct `FileId` with
    //    `logical_name == "parser.y"` and `physical_path == Some("/work/tu.c")`.
    let (remap_idx, remap_sym) = find_decl("remapped_user");
    assert_ne!(remap_sym.file_id, FileId(1));
    assert_eq!(remap_sym.line, 910);
    assert!(!remap_sym.is_system_header);
    let remap_file = stream.token_file(remap_sym);
    assert_eq!(remap_file.logical_name, "parser.y");
    assert_eq!(remap_file.physical_path.as_deref(), Some(root_path));
    assert!(!remap_file.is_system_header);
    assert_eq!(stream.tokens[remap_idx + 2].spelling(), "910");

    let (fname_idx, fname_sym) = find_decl("remapped_name");
    assert_eq!(fname_sym.file_id, remap_sym.file_id);
    assert_eq!(fname_sym.line, 911);
    assert_eq!(
        stream.tokens[fname_idx + 2].kind,
        PpTokenKind::StringLit("\"parser.y\"".to_string())
    );
}

#[test]
fn paste_and_stringify_token_kinds_boundaries_and_whitespace_flags() {
    let cfg = PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::Cxx20).with_nostdinc(true);
    let pp = Preprocessor::with_new_cache(cfg);

    let src = concat!(
        "#define PASTE(a, b) a ## b\n",
        "#define STR(x) #x\n",
        "#define VA_STR(fmt, ...) #__VA_OPT__(fmt: __VA_ARGS__)\n",
        "#define EMPTY\n",
        "#define PLACE_L(e, x) e ## x\n",
        "#define PLACE_R(x, e) x ## e\n",
        "#define EMIT_PACK _Pragma(\"pack(push, 1)\")\n",
        "PASTE(ident_, 42) PASTE(0x1p+, 4) PASTE(0x1p, +4) PASTE(<<, =)\n",
        "PLACE_L(, alpha)PLACE_R(beta, )\n",
        "STR(  hello   \"world\"  'x' ) VA_STR(tag, 1, 2) VA_STR(tag)\n",
        "[[nodiscard]] Box<Vec<int>> k<<<g, b>>>(x); a > > c;\n",
        "char ch = 'Q'; char8_t u8c = u8'Z'; @\n",
        "#line 700 \"pragma_origin.cu\"\n",
        "    EMIT_PACK\n",
    );

    let stream = pp
        .preprocess_tokens_str(src, Path::new("paste_boundaries.cu"))
        .unwrap();

    // 1. `PASTE(ident_, 42)` -> single `Ident("ident_42")`;
    //    `PASTE(0x1p+, 4)` -> single `PpNumber("0x1p+4")`;
    //    `PASTE(0x1p, +4)` -> C11 §6.10.3.3p2 pastes `0x1p` with `+` (`PpNumber("0x1p+")`)
    //                         followed by separate `PpNumber("4")` (`!leading_whitespace()`);
    //    `PASTE(<<, =)` -> single `Punct("<<=")`.
    assert_eq!(
        stream.tokens[0].kind,
        PpTokenKind::Ident("ident_42".to_string())
    );
    assert_eq!((stream.tokens[0].line, stream.tokens[0].col), (8, 1));
    assert_eq!(
        stream.tokens[1].kind,
        PpTokenKind::PpNumber("0x1p+4".to_string())
    );
    assert!(stream.tokens[1].leading_whitespace());
    assert_eq!((stream.tokens[1].line, stream.tokens[1].col), (8, 19));
    assert_eq!(
        stream.tokens[2].kind,
        PpTokenKind::PpNumber("0x1p+".to_string())
    );
    assert!(stream.tokens[2].leading_whitespace());
    assert_eq!(
        stream.tokens[3].kind,
        PpTokenKind::PpNumber("4".to_string())
    );
    assert!(!stream.tokens[3].leading_whitespace());
    assert_eq!(
        stream.tokens[4].kind,
        PpTokenKind::Punct("<<=".to_string())
    );
    assert!(stream.tokens[4].leading_whitespace());

    // 2. Adjacent invocations `PLACE_L(alpha)PLACE_R(beta)` with zero space between them stay
    //    two distinct `Ident` tokens (`alpha`, `beta`) with `beta.leading_whitespace() == false`!
    //    Yet `stream.render_text()` safely inserts a fusion-preventing space so `-E` outputs `alpha beta`.
    assert_eq!(
        stream.tokens[5].kind,
        PpTokenKind::Ident("alpha".to_string())
    );
    assert!(stream.tokens[5].starts_line);
    assert_eq!(
        stream.tokens[6].kind,
        PpTokenKind::Ident("beta".to_string())
    );
    assert!(
        !stream.tokens[6].leading_whitespace(),
        "direct token stream preserves exact zero-whitespace adjacency without fusing tokens"
    );
    assert!(stream.render_text().contains("\nalpha beta\n"));

    // 3. `#` stringification & `#__VA_OPT__` produce distinct `PpTokenKind::StringLit` tokens.
    assert_eq!(
        stream.tokens[7].kind,
        PpTokenKind::StringLit("\"hello \\\"world\\\" 'x'\"".to_string())
    );
    assert_eq!(
        stream.tokens[8].kind,
        PpTokenKind::StringLit("\"tag: 1, 2\"".to_string())
    );
    assert_eq!(
        stream.tokens[9].kind,
        PpTokenKind::StringLit("\"\"".to_string())
    );

    // 4. Direct token adjacency flags for C++ `[[...]]`, `>>`, and CUDA `<<<` / `>>>` vs `> >`.
    let bracket_idx = stream
        .tokens
        .iter()
        .position(|t| t.line == 11 && t.is_punct("["))
        .expect("found opening `[` of `[[nodiscard]]`");
    assert!(stream.tokens[bracket_idx].starts_line);
    assert!(stream.tokens[bracket_idx + 1].is_punct("["));
    assert!(
        !stream.tokens[bracket_idx + 1].leading_whitespace(),
        "second `[` in `[[nodiscard]]` has no leading whitespace"
    );

    // `k<<<g, b>>>`: `<<` followed immediately by `<` (`!leading_whitespace()`), and `>>` followed
    // immediately by `>` (`!leading_whitespace()`).
    let lll_idx = stream
        .tokens
        .iter()
        .position(|t| t.line == 11 && t.is_punct("<<"))
        .expect("found `<<` of `<<<`");
    assert!(stream.tokens[lll_idx + 1].is_punct("<"));
    assert!(!stream.tokens[lll_idx + 1].leading_whitespace());

    // `a > > c`: second `>` HAS `leading_whitespace() == true`.
    let a_idx = stream
        .tokens
        .iter()
        .position(|t| t.line == 11 && t.as_ident() == Some("a"))
        .expect("found `a`");
    assert!(stream.tokens[a_idx + 1].is_punct(">"));
    assert!(stream.tokens[a_idx + 2].is_punct(">"));
    assert!(stream.tokens[a_idx + 2].leading_whitespace());

    // 5. Verify `CharLit`, `Other`, and `_Pragma` provenance after `#line 700 "pragma_origin.cu"`.
    let q_char = stream
        .tokens
        .iter()
        .find(|t| matches!(&t.kind, PpTokenKind::CharLit(s) if s == "'Q'"))
        .expect("found `'Q'` CharLit");
    assert_eq!((q_char.line, q_char.col), (12, 11));

    let u8_char = stream
        .tokens
        .iter()
        .find(|t| matches!(&t.kind, PpTokenKind::CharLit(s) if s == "u8'Z'"))
        .expect("found `u8'Z'` CharLit");
    assert_eq!((u8_char.line, u8_char.col), (12, 30));

    let other_at = stream
        .tokens
        .iter()
        .find(|t| matches!(&t.kind, PpTokenKind::Other(s) if s == "@"))
        .expect("found `@` Other token");
    assert_eq!((other_at.line, other_at.col), (12, 37));

    let pack_hash = stream
        .tokens
        .iter()
        .find(|t| t.pragma_line && t.is_punct("#"))
        .expect("found `_Pragma` `#` token");
    assert_eq!(pack_hash.line, 700);
    assert_eq!(pack_hash.col, 5);
    assert_eq!(stream.token_file(pack_hash).logical_name, "pragma_origin.cu");

    // 6. Invalid paste `P(1, + 2)` (`1 ## +`): verify `InvalidTokenPaste` warning and preserved boundary.
    let pp_bad = Preprocessor::with_new_cache(
        PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C11).with_nostdinc(true),
    );
    let bad_stream = pp_bad
        .preprocess_tokens_str(
            "#define P(a, b) a ## b\nint x = P(1, + 2);\n",
            Path::new("bad_paste.c"),
        )
        .unwrap();
    assert!(
        bad_stream
            .warnings
            .iter()
            .any(|w| w.kind == WarningKind::InvalidTokenPaste),
        "expected InvalidTokenPaste warning for `1 ## +`, got {:?}",
        bad_stream.warnings
    );
    // `1` and `+` remain separate tokens `PpNumber("1")`, `Punct("+")`, `PpNumber("2")`.
    let eq_pos = bad_stream
        .tokens
        .iter()
        .position(|t| t.is_punct("="))
        .unwrap();
    assert_eq!(
        bad_stream.tokens[eq_pos + 1].kind,
        PpTokenKind::PpNumber("1".to_string())
    );
    assert_eq!(
        bad_stream.tokens[eq_pos + 2].kind,
        PpTokenKind::Punct("+".to_string())
    );
    assert_eq!(
        bad_stream.tokens[eq_pos + 3].kind,
        PpTokenKind::PpNumber("2".to_string())
    );
}

#[test]
fn dm_macro_dump_is_100_percent_deterministic_and_roundtrips_cleanly() {
    let defs: Vec<(&str, &str)> = vec![
        ("Z_EMPTY", ""),
        ("A_CONST", "0x7ffeULL"),
        ("M_EXPR", "(A_CONST + 1)"),
        ("FN_ADD(a, b)", "((a) + (b))"),
        ("FN_PASTE(lhs, rhs)", "lhs ## _ ## rhs"),
        ("FN_STR(msg)", "#msg"),
        ("FN_VARIADIC(fmt, ...)", "printf(fmt __VA_OPT__(,) __VA_ARGS__)"),
        ("FN_ONLY_VA(...)", "__VA_ARGS__"),
        ("FN_GNU_VA(head, rest...)", "call(head, ## rest)"),
        ("B_STR", "\"deterministic -dM\""),
    ];

    // TU A defines macros in forward order alongside `#undef` churn to perturb FxHashMap buckets.
    let mut src_a = String::new();
    for i in 0..32 {
        src_a.push_str(&format!("#define CHURN_{i} {i}\n"));
    }
    for (sig, body) in &defs {
        if body.is_empty() {
            src_a.push_str(&format!("#define {sig}\n"));
        } else {
            src_a.push_str(&format!("#define {sig} {body}\n"));
        }
    }
    for i in 0..32 {
        src_a.push_str(&format!("#undef CHURN_{i}\n"));
    }

    // TU B defines the exact same surviving macros in reverse order with different churn keys.
    let mut src_b = String::new();
    for i in (100..145).rev() {
        src_b.push_str(&format!("#define OTHER_BUCKET_{i} ({i} * 3)\n"));
    }
    for (sig, body) in defs.iter().rev() {
        if body.is_empty() {
            src_b.push_str(&format!("#define {sig}\n"));
        } else {
            src_b.push_str(&format!("#define {sig} {body}\n"));
        }
    }
    for i in 100..145 {
        src_b.push_str(&format!("#undef OTHER_BUCKET_{i}\n"));
    }

    let cfg = PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::Cxx20)
        .with_nostdinc(true)
        .with_source_date_epoch(1_700_000_000);
    let pp = Preprocessor::with_new_cache(cfg.clone());

    let stream_a = pp.preprocess_tokens_str(&src_a, Path::new("a.cpp")).unwrap();
    let stream_b = pp.preprocess_tokens_str(&src_b, Path::new("b.cpp")).unwrap();
    let out_a = pp.preprocess_str(&src_a, Path::new("a.cpp")).unwrap();

    let dump_a = stream_a.dump_macros_dm();
    let dump_b = stream_b.dump_macros_dm();
    assert_eq!(
        dump_a, dump_b,
        "`-dM` macro dump must be 100% deterministic regardless of FxHashMap insertion/churn order"
    );
    assert_eq!(dump_a, out_a.dump_macros_dm());

    // Verify strict lexicographical ordering of every `#define` line.
    let sorted_names: Vec<&str> = stream_a.sorted_macros().iter().map(|m| m.name.as_str()).collect();
    let mut check_sorted = sorted_names.clone();
    check_sorted.sort_unstable();
    assert_eq!(sorted_names, check_sorted);

    // Round-trip the entire `-dM` dump back through `Preprocessor` and verify zero redefinition
    // warnings and 100% benign equivalence of every macro definition!
    let roundtrip = pp
        .preprocess_tokens_str(&dump_a, Path::new("roundtrip_dm.cpp"))
        .expect("`-dM` output must re-parse as valid C/C++ `#define` directives");
    assert!(
        roundtrip.warnings.is_empty(),
        "re-ingesting `-dM` output produced unexpected warnings: {:?}",
        roundtrip.warnings
    );
    assert_eq!(roundtrip.dump_macros_dm(), dump_a);
    for (name, orig_def) in &stream_a.macros {
        let rt_def = roundtrip
            .macros
            .get(name)
            .unwrap_or_else(|| panic!("missing round-tripped macro `{name}`"));
        assert!(
            orig_def.is_benign_redefinition_of(rt_def),
            "macro `{name}` changed across `-dM` roundtrip: orig={orig_def:?}, rt={rt_def:?}"
        );
    }
}

#[test]
fn rayon_batch_preprocessing_parity_determinism_and_shared_header_cache_hits() {
    let tmp_dir = std::env::temp_dir().join(format!(
        "gpucc_preproc_rayon_batch_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    let inc_dir = tmp_dir.join("include");
    let sys_dir = tmp_dir.join("sys");
    let src_dir = tmp_dir.join("src");
    fs::create_dir_all(&inc_dir).unwrap();
    fs::create_dir_all(&sys_dir).unwrap();
    fs::create_dir_all(&src_dir).unwrap();

    fs::write(
        sys_dir.join("common_sys.h"),
        concat!(
            "#pragma once\n",
            "#include <stdint.h>\n",
            "#include <stddef.h>\n",
            "typedef uint64_t batch_word_t;\n",
            "#define BATCH_SCALE(x, k) (((batch_word_t)(x)) * (k))\n",
        ),
    )
    .unwrap();

    fs::write(
        inc_dir.join("guarded_math.h"),
        concat!(
            "#ifndef GUARDED_MATH_H\n",
            "#define GUARDED_MATH_H\n",
            "#include <common_sys.h>\n",
            "#define BATCH_ACC(a, b, c) (BATCH_SCALE(a, b) + (c))\n",
            "#endif\n",
        ),
    )
    .unwrap();

    let num_tus = 36usize;
    let mut disk_paths: Vec<PathBuf> = Vec::with_capacity(num_tus);
    let mut tu_sources: Vec<String> = Vec::with_capacity(num_tus);

    for idx in 0..num_tus {
        let p = src_dir.join(format!("tu_{idx:02}.c"));
        // Inject intentional errors at two deterministic indices to verify error isolation.
        let content = if idx == 11 {
            "#include \"guarded_math.h\"\n#error intentional failure in tu_11\n".to_string()
        } else if idx == 27 {
            "#include <nonexistent_header_27.h>\n".to_string()
        } else {
            // Include both headers twice to exercise `$O(1)$` `#pragma once` and MIOPT guard skips!
            format!(
                concat!(
                    "#include <common_sys.h>\n",
                    "#include \"guarded_math.h\"\n",
                    "#include <common_sys.h>\n",
                    "#include \"guarded_math.h\"\n",
                    "batch_word_t compute_{idx}(batch_word_t v) {{\n",
                    "    return BATCH_ACC(v, {scale}ULL, {bias}ULL);\n",
                    "}}\n",
                ),
                idx = idx,
                scale = idx + 3,
                bias = idx * 7 + 1,
            )
        };
        fs::write(&p, &content).unwrap();
        disk_paths.push(p);
        tu_sources.push(content);
    }

    let base_cfg = PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C11)
        .with_nostdlibinc()
        .with_source_date_epoch(1_700_000_000)
        .add_include_dir(&inc_dir)
        .add_isystem(&sys_dir);

    // 1. Sequential ground-truth reference (fresh cache per TU).
    let mut seq_ref = Vec::with_capacity(num_tus);
    for path in &disk_paths {
        let pp_seq = Preprocessor::with_new_cache(base_cfg.clone());
        seq_ref.push(pp_seq.preprocess_file(path));
    }

    // 2. Homogeneous Rayon file batch (`preprocess_tokens_files_batch` + `preprocess_files_batch`).
    let shared_cache = Arc::new(HeaderCache::new());
    let pp_shared = Preprocessor::new(base_cfg.clone(), Arc::clone(&shared_cache));

    let batch_token_streams = pp_shared.preprocess_tokens_files_batch(&disk_paths);
    let batch_outputs = pp_shared.preprocess_files_batch(&disk_paths);
    assert_eq!(batch_token_streams.len(), num_tus);
    assert_eq!(batch_outputs.len(), num_tus);

    for idx in 0..num_tus {
        match (&seq_ref[idx], &batch_token_streams[idx], &batch_outputs[idx]) {
            (Ok(expected), Ok(got_stream), Ok(got_out)) => {
                assert_eq!(got_stream.tokens, expected.tokens, "token mismatch at TU {idx}");
                assert_eq!(got_stream.files, expected.files, "file table mismatch at TU {idx}");
                assert_eq!(got_stream.render_text(), expected.text, "text mismatch at TU {idx}");
                assert_eq!(got_out.text, expected.text, "output text mismatch at TU {idx}");
                assert_eq!(
                    got_stream.md_dependencies(),
                    expected.md_dependencies(),
                    "-MD order mismatch at TU {idx}"
                );
                assert_eq!(
                    got_stream.mmd_dependencies(),
                    expected.mmd_dependencies(),
                    "-MMD order mismatch at TU {idx}"
                );
                assert_eq!(
                    got_stream.dump_macros_dm(),
                    expected.dump_macros_dm(),
                    "-dM mismatch at TU {idx}"
                );
            }
            (
                Err(PreprocError::ErrorDirective { message: m1, .. }),
                Err(PreprocError::ErrorDirective { message: m2, .. }),
                Err(PreprocError::ErrorDirective { message: m3, .. }),
            ) => {
                assert_eq!(idx, 11);
                assert_eq!(m1, m2);
                assert_eq!(m1, m3);
            }
            (
                Err(PreprocError::IncludeNotFound { header: h1, .. }),
                Err(PreprocError::IncludeNotFound { header: h2, .. }),
                Err(PreprocError::IncludeNotFound { header: h3, .. }),
            ) => {
                assert_eq!(idx, 27);
                assert_eq!(h1, h2);
                assert_eq!(h1, h3);
            }
            other => panic!("unexpected result tuple at TU {idx}: {other:?}"),
        }
    }

    let stats = shared_cache.stats();
    assert!(
        stats.unit_cache_hits >= 60,
        "expected shared HeaderCache hits across Rayon batch, got {stats:?}"
    );
    assert!(
        stats.pragma_once_skips >= 30 && stats.include_guard_skips >= 30,
        "expected O(1) #pragma once and MIOPT guard skips across Rayon batch, got {stats:?}"
    );

    // 3. Heterogeneous multi-language / multi-target Rayon batch (`preprocess_tokens_batch` & `preprocess_batch`)
    //    mixing C11, C23, C++17, C++20, CudaHost, and CudaDevice configs across File and InMemory TUs!
    let modes = [
        (PreprocTarget::X86_64Linux, LangMode::C11),
        (PreprocTarget::AArch64Linux, LangMode::C23),
        (PreprocTarget::X86_64Linux, LangMode::Cxx17),
        (PreprocTarget::AArch64Linux, LangMode::Cxx20),
        (PreprocTarget::X86_64Linux, LangMode::CudaHost { sm_arch: 90 }),
        (PreprocTarget::Nvptx64 { sm_arch: 90 }, LangMode::CudaDevice { sm_arch: 90 }),
    ];

    let mut hetero_jobs: Vec<BatchTuJob<'_>> = Vec::with_capacity(num_tus);
    for idx in 0..num_tus {
        let (target, lang) = modes[idx % modes.len()];
        let cfg = PreprocConfig::new(target, lang)
            .with_nostdlibinc()
            .with_source_date_epoch(1_700_000_000)
            .add_include_dir(&inc_dir)
            .add_isystem(&sys_dir)
            .define_kv("TU_SLOT", idx.to_string());
        let source = if idx % 2 == 0 {
            BatchTuSource::File(&disk_paths[idx])
        } else {
            BatchTuSource::InMemory {
                source: &tu_sources[idx],
                virtual_path: &disk_paths[idx],
            }
        };
        hetero_jobs.push(BatchTuJob { config: cfg, source });
    }

    let hetero_cache = Arc::new(HeaderCache::new());
    let hetero_streams = preprocess_tokens_batch(&hetero_cache, &hetero_jobs);
    let hetero_outputs = preprocess_batch(&hetero_cache, &hetero_jobs);
    assert_eq!(hetero_streams.len(), num_tus);
    assert_eq!(hetero_outputs.len(), num_tus);

    for idx in 0..num_tus {
        let pp_single = Preprocessor::with_new_cache(hetero_jobs[idx].config.clone());
        let single_res = match hetero_jobs[idx].source {
            BatchTuSource::File(p) => pp_single.preprocess_tokens(p),
            BatchTuSource::InMemory {
                source,
                virtual_path,
            } => pp_single.preprocess_tokens_str(source, virtual_path),
        };
        match (&single_res, &hetero_streams[idx], &hetero_outputs[idx]) {
            (Ok(exp), Ok(got_s), Ok(got_o)) => {
                assert_eq!(got_s.tokens, exp.tokens, "hetero token mismatch at slot {idx}");
                assert_eq!(got_s.files, exp.files, "hetero files mismatch at slot {idx}");
                assert_eq!(got_o.text, exp.render_text(), "hetero text mismatch at slot {idx}");
                assert_eq!(
                    got_s.dump_macros_dm(),
                    exp.dump_macros_dm(),
                    "hetero -dM mismatch at slot {idx}"
                );
            }
            (Err(_), Err(_), Err(_)) => {
                assert!(idx == 11 || idx == 27);
            }
            other => panic!("hetero batch mismatch at slot {idx}: {other:?}"),
        }
    }

    // 4. Also exercise `preprocess_strs_batch` and `preprocess_tokens_strs_batch`.
    let str_inputs: Vec<(&str, &Path)> = (0..10)
        .map(|i| (tu_sources[i].as_str(), disk_paths[i].as_path()))
        .collect();
    let str_streams = pp_shared.preprocess_tokens_strs_batch(&str_inputs);
    let str_outs = pp_shared.preprocess_strs_batch(&str_inputs);
    assert_eq!(str_streams.len(), 10);
    for i in 0..10 {
        let s = str_streams[i].as_ref().unwrap();
        let o = str_outs[i].as_ref().unwrap();
        assert_eq!(s.render_text(), o.text);
        assert_eq!(s.tokens, o.tokens);
    }

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn cold_lex_cxx17_header_token_equivalence_and_throughput() {
    use std::fmt::Write;
    use std::time::Instant;

    use PpTokenKind::{Ident, PpNumber, Punct};

    const LINES: u32 = 50_000;
    // Both line endings, with splices in identifiers, numbers and line comments.
    let mut header = String::from(concat!(
        "constexpr int fo\\\n",
        "o \t= 1\\\n",
        "2; // continued \\\n",
        "not code\n",
        "constexpr double ba\\\r\n",
        "r = 1e\\\r\n",
        "-9; // continued \\\r\n",
        "also not code\r\n",
    ));
    for i in 9..=LINES {
        writeln!(
            header,
            "\t  inline  constexpr double coefficient_{i:05} = {i:05}.0 + 1e-9 * 1'000'000; // normalized coefficient"
        )
        .unwrap();
    }
    assert_eq!(header.lines().count(), LINES as usize);

    // No header cache or macro expansion. Time only lexing, not generation or checks.
    let start = Instant::now();
    let tokens = gpucc_preproc::lex_tokens_from_str(&header, "coefficients.hpp").unwrap();
    let elapsed = start.elapsed();

    // Independent oracle: fixed-width source fields give exact byte columns. Check
    // every token (including spacing flags), without keeping a second large vector.
    let mut actual = tokens.iter();
    let mut check = |line, col, space, bol, kind| {
        let want = PpToken::new_at(kind, space, bol, line, col);
        assert_eq!(actual.next(), Some(&want), "at {line}:{col}");
    };
    check(1, 1, false, false, Ident("constexpr".into()));
    check(1, 11, true, false, Ident("int".into()));
    check(1, 15, true, false, Ident("foo".into()));
    check(2, 4, true, false, Punct("=".into()));
    check(2, 6, true, false, PpNumber("12".into()));
    check(3, 2, false, false, Punct(";".into()));
    check(5, 1, true, true, Ident("constexpr".into()));
    check(5, 11, true, false, Ident("double".into()));
    check(5, 18, true, false, Ident("bar".into()));
    check(6, 3, true, false, Punct("=".into()));
    check(6, 5, true, false, PpNumber("1e-9".into()));
    check(7, 3, false, false, Punct(";".into()));
    for i in 9..=LINES {
        check(i, 4, true, true, Ident("inline".into()));
        check(i, 12, true, false, Ident("constexpr".into()));
        check(i, 22, true, false, Ident("double".into()));
        check(i, 29, true, false, Ident(format!("coefficient_{i:05}")));
        check(i, 47, true, false, Punct("=".into()));
        check(i, 49, true, false, PpNumber(format!("{i:05}.0")));
        check(i, 57, true, false, Punct("+".into()));
        check(i, 59, true, false, PpNumber("1e-9".into()));
        check(i, 64, true, false, Punct("*".into()));
        check(i, 66, true, false, PpNumber("1'000'000".into()));
        check(i, 75, false, false, Punct(";".into()));
    }
    assert_eq!(actual.next(), None);
    let million_secs = 1e6 * elapsed.as_secs_f64();
    eprintln!(
        "cold C++17 header: {} bytes, {} tokens in {elapsed:?} ({:.2} M bytes/sec, {:.2} M tokens/sec)",
        header.len(),
        tokens.len(),
        header.len() as f64 / million_secs,
        tokens.len() as f64 / million_secs,
    );
}

#[test]
fn cold_lex_splices_at_scan_boundaries_and_utf8_byte_columns() {
    use PpTokenKind::{Ident, Other, PpNumber, Punct};

    let src = concat!(
        "\\\r\n",
        "  \t$a0_éx \r .5e+2 0x1.P-3 3-4 5'\\\n",
        "000 1'e+2 \\foo//text\rtext\\\n",
        "ignored\r\n",
        "ok",
    );
    let tokens = gpucc_preproc::lex_tokens_from_str(src, "edges.hpp").unwrap();
    assert_eq!(
        tokens,
        [
            PpToken::new_at(Ident("$a0_".into()), true, false, 2, 4),
            PpToken::new_at(Other("é".into()), false, false, 2, 8),
            PpToken::new_at(Ident("x".into()), false, false, 2, 10),
            PpToken::new_at(PpNumber(".5e+2".into()), true, false, 2, 13),
            PpToken::new_at(PpNumber("0x1.P-3".into()), true, false, 2, 19),
            PpToken::new_at(PpNumber("3".into()), true, false, 2, 27),
            PpToken::new_at(Punct("-".into()), false, false, 2, 28),
            PpToken::new_at(PpNumber("4".into()), false, false, 2, 29),
            PpToken::new_at(PpNumber("5'000".into()), true, false, 2, 31),
            // A letter consumed as part of the separator pair doesn't take a sign.
            PpToken::new_at(PpNumber("1'e".into()), true, false, 3, 5),
            PpToken::new_at(Punct("+".into()), false, false, 3, 8),
            PpToken::new_at(PpNumber("2".into()), false, false, 3, 9),
            PpToken::new_at(Other("\\".into()), true, false, 3, 11),
            PpToken::new_at(Ident("foo".into()), false, false, 3, 12),
            PpToken::new_at(Ident("ok".into()), true, true, 5, 1),
        ]
    );
}

// Check the contiguous token and both splice forms after every byte of `head`.
// Keep the quoted body in `tail`: splices *inside* a raw string are not removed.
fn check_token_splices(head: &str, tail: &str, kind: fn(String) -> PpTokenKind) {
    let expected = PpToken::new_at(kind(format!("{head}{tail}")), true, false, 1, 3);
    let check = |src: &str, line, col| {
        let semi = PpToken::new_at(PpTokenKind::Punct(";".into()), false, false, line, col);
        assert_eq!(
            gpucc_preproc::lex_tokens_from_str(src, "edges.hpp").unwrap(),
            [expected.clone(), semi],
            "{src:?}"
        );
    };
    check(
        &format!(" \t{head}{tail};"),
        1,
        3 + (head.len() + tail.len()) as u32,
    );
    for split in 1..=head.len() {
        let (left, right) = head.split_at(split);
        for splice in ["\\\n", "\\\r\n"] {
            check(
                &format!(" \t{left}{splice}{right}{tail};"),
                2,
                1 + (right.len() + tail.len()) as u32,
            );
        }
    }
}

#[test]
fn cold_lex_literal_prefixes_take_priority_over_identifiers() {
    use PpTokenKind::{CharLit, StringLit};

    // C++20 includes all these prefixes (raw strings are C++ only, u8 character
    // literals start with C++17 / C23). The snippet lexer has no dialect argument.
    for prefix in ["L", "u", "U", "u8"] {
        check_token_splices(prefix, "\"hi\"", StringLit);
        check_token_splices(prefix, "'a'", CharLit);
    }
    for prefix in ["R", "LR", "uR", "UR", "u8R"] {
        check_token_splices(prefix, "\"d(abc)d\"", StringLit);
    }
}

#[test]
fn cold_lex_pp_number_signs_and_separator_boundaries() {
    use PpTokenKind::{PpNumber, Punct};

    // C11 6.4.8: e/E/p/P + sign does not depend on the eventual literal radix.
    for number in [
        "1e+5",
        "1e-5",
        "1E+5",
        "0x1p+3",
        "0x1p-3",
        "0x1P-3",
        "0x1e+2",
        "1'000'000",
        "1'000e-3",
        "123456",
        ".25e-2",
    ] {
        check_token_splices(number, "", PpNumber);
    }
    assert_eq!(
        gpucc_preproc::lex_tokens_from_str("1+2", "sum.c").unwrap(),
        [
            PpToken::new_at(PpNumber("1".into()), false, false, 1, 1),
            PpToken::new_at(Punct("+".into()), false, false, 1, 2),
            PpToken::new_at(PpNumber("2".into()), false, false, 1, 3),
        ]
    );
    // The malformed quote(s) cannot extend the pp-number. Do not require a
    // particular recovery token kind for an invalid character literal.
    for src in ["1'", "1''2"] {
        let tokens = gpucc_preproc::lex_tokens_from_str(src, "invalid.cpp").unwrap();
        assert_eq!(tokens[0].kind, PpNumber("1".into()), "{src:?}");
        assert_eq!(tokens[1].col, 2);
        assert_eq!(
            tokens[1..]
                .iter()
                .map(PpToken::spelling)
                .collect::<String>(),
            &src[1..]
        );
    }
}

#[test]
fn cold_lex_comment_continuations_and_physical_byte_columns() {
    use PpTokenKind::Ident;

    let src = concat!(
        " \t  a// comment \\\n",
        " next_line_still_in_comment\n",
        " \tb/* multi\n",
        "line */c \t  d// comment \\\r\n",
        " next_line_still_in_comment\r\n",
        "\t  e// comment",
    );
    assert_eq!(
        gpucc_preproc::lex_tokens_from_str(src, "trivia.c").unwrap(),
        [
            PpToken::new_at(Ident("a".into()), true, false, 1, 5),
            PpToken::new_at(Ident("b".into()), true, true, 3, 3),
            PpToken::new_at(Ident("c".into()), true, false, 4, 8),
            PpToken::new_at(Ident("d".into()), true, false, 4, 13),
            PpToken::new_at(Ident("e".into()), true, true, 6, 4),
        ]
    );
}

#[test]
fn cached_cxx17_template_header_token_equivalence_and_throughput() {
    use std::fmt::Write;
    use std::time::{Duration, Instant};

    const HEADER: &str = "/sys/traits.hpp";
    const LINES: usize = 5_000;
    const TUS: usize = 32;

    let mut header = String::new();
    for i in 0..LINES {
        writeln!(
            header,
            "template<class T> inline constexpr bool matches_{i} = sizeof(T) == (BASE + {i});"
        )
        .unwrap();
    }
    let pp = Preprocessor::with_new_cache(
        PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::Cxx17)
            .with_nostdinc(true)
            .with_source_date_epoch(1_700_000_000)
            .add_isystem("/sys"),
    );
    let cache = pp.cache();
    cache.insert_virtual_file(HEADER, header.as_bytes());
    let blob = cache.read_blob(Path::new(HEADER)).unwrap();
    cache.get_or_parse_unit(&blob, HEADER).unwrap();
    let before = cache.stats();

    // Independent oracle: lex the header without the expander. Substituting a single
    // pp-number for BASE preserves its location, whitespace and all other tokens.
    let mut expected = gpucc_preproc::lex_tokens_from_str(&header, HEADER).unwrap();
    let mut slots = Vec::new();
    for (i, tok) in expected.iter_mut().enumerate() {
        tok.file_id = FileId(2);
        tok.is_system_header = true;
        if tok.as_ident() == Some("BASE") {
            slots.push(i);
        }
    }
    assert_eq!(slots.len(), LINES);
    assert!(expected.len() >= 100_000);

    // Time just token production, one TU at a time to bound memory and avoid
    // conflating expansion speed with the number of available Rayon workers.
    let mut elapsed = Duration::ZERO;
    let mut count = 0;
    for tu in 0..TUS {
        let base = (1024 + tu).to_string();
        let src = format!("#define BASE {base}\n#include <traits.hpp>\n");
        let path = PathBuf::from(format!("/src/tu_{tu}.cpp"));
        let start = Instant::now();
        let stream = pp.preprocess_tokens_str(&src, &path).unwrap();
        elapsed += start.elapsed();
        count += stream.len();

        assert!(stream.warnings.is_empty());
        assert_eq!(stream.file_entry(FileId(2)).logical_name, HEADER);
        assert_eq!(stream.len(), expected.len());
        for &slot in &slots {
            expected[slot].kind = PpTokenKind::PpNumber(base.clone());
        }
        for (i, (got, want)) in stream.tokens.iter().zip(&expected).enumerate() {
            assert_eq!(got, want, "TU {tu}, token {i}");
        }
    }
    // Each root has unique content; only the header can hit the cache.
    assert_eq!(
        cache.stats().unit_cache_hits - before.unit_cache_hits,
        TUS as u64
    );
    assert!(count > 200_000);
    eprintln!(
        "cached C++17 header: {count} tokens across {TUS} TUs in {elapsed:?} ({:.0} tokens/sec)",
        count as f64 / elapsed.as_secs_f64()
    );
}

#[test]
fn rescan_across_replacements_input_and_conditional_blocks() {
    let pp = Preprocessor::with_new_cache(
        PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::Cxx17).with_nostdinc(true),
    );
    pp.cache()
        .insert_virtual_file("/included.hpp", b"between\n");
    let src = concat!(
        "#define ID(x) x\n",
        "#define ALIAS ID\n",
        "#define DROP()\n",
        "#define PREFIX DROP()inner\n",
        "before\n",
        "#line 400 \"mapped.hpp\"\n",
        "DROP()name DROP()next ALIAS(1)\n",
        "ID(\n",
        "#if 0\n",
        "ignored\n",
        "#else\n",
        "ALIAS(2)\n",
        "#endif\n",
        ") PREFIX\n",
        "_Pragma(\"unroll\")DROP()tail\n",
        // A pending function-like name without `(` must flush before an include
        // and at EOF, even if a conditional skips every intervening code block.
        "ID\n#if 0\n(never)\n#endif\n",
        "#include \"included.hpp\"\n",
        "ID\n#if 0\n(never)\n#endif\n",
    );
    let stream = pp
        .preprocess_tokens_str(src, Path::new("/main.cpp"))
        .unwrap();
    let toks = stream.as_slice();
    assert_eq!(
        toks.iter().map(PpToken::spelling).collect::<Vec<_>>(),
        [
            "before", "name", "next", "1", "2", "inner", "#", "pragma", "unroll", "tail", "ID",
            "between", "ID"
        ]
    );
    assert_eq!(toks[0].file_id, FileId(1));
    assert!(toks[1..11].iter().all(|tok| tok.file_id == FileId(2)));
    assert_eq!(toks[11].file_id, FileId(3));
    assert_eq!(toks[12].file_id, FileId(2));
    assert_eq!((toks[1].line, toks[1].col), (400, 7));
    assert!(toks[1].starts_line);
    assert!(toks[2].leading_space && !toks[2].starts_line);
    assert_eq!((toks[3].line, toks[3].col), (400, 23));
    assert_eq!((toks[4].line, toks[4].col), (401, 1));
    assert!(toks[5].leading_space && !toks[5].starts_line);
    assert!(toks[6..9].iter().all(|tok| tok.pragma_line));
    assert!(toks[9].starts_line && !toks[9].pragma_line);
}

// Expected output checked against GCC 16.2 -E -P in all three modes. Keep the
// same checks in the pure sandbox without requiring a host preprocessor.
fn assert_iso_expansion(src: &str, expected: &str) {
    for lang in [LangMode::C11, LangMode::C23, LangMode::Cxx20] {
        let pp = Preprocessor::with_new_cache(
            PreprocConfig::new(PreprocTarget::X86_64Linux, lang)
                .with_nostdinc(true)
                .with_gnu_extensions(false),
        );
        let stream = pp.preprocess_tokens_str(src, Path::new("/test.c")).unwrap();
        assert_eq!(stream.render_text(), expected, "{lang:?}");
    }
}

#[test]
fn only_standalone_identifiers_expand_at_phase_three_boundaries() {
    // Macro expansion distinguishes a single pp-token from adjacent tokens
    // that might otherwise have identical spellings under `-E -P`.
    let src = concat!(
        "#define u8 expanded\n#define L expanded\n",
        "#define X 42 // comment \\\r\n#error ignored\r\n",
        "u8\\\n\"hi\" L\\\r\n'a' u8 \"hi\" L/**/'a'\n",
        "1e+X 1e-X 0x1p+X 0x1p-X 0x1e+X 1+X\n",
    );
    assert_iso_expansion(
        src,
        "u8\"hi\" L'a' expanded \"hi\" expanded 'a'\n1e+X 1e-X 0x1p+X 0x1p-X 0x1e+X 1+42\n",
    );
}

#[test]
fn rescan_retires_enclosing_macros_before_and_during_argument_collection() {
    let src = concat!(
        "#define ADD(a, b) ((a) + (b))\n",
        "#define FN_NAME ADD\n",
        "FN_NAME (10, 20)\n",
        "#undef FN_NAME\n",
        "#define ID(x, y) x + y\n",
        "#define FN_NAME ID\n",
        "FN_NAME(FN_NAME, 1)\n",
        "#define ALIAS FN_NAME\n",
        "ALIAS(ALIAS(2, 3), 4)\n",
        "FN_NAME;\n", // Failed lookahead must not consume the semicolon.
        // The opening parenthesis and first argument are in START's replacement.
        // APPLY is disabled there but must be re-enabled for the second argument.
        "#define APPLY(f) f()\n",
        "#define START() ID(APPLY(left),\n",
        "#define left() wrong\n",
        "#define right() ok\n",
        "APPLY(START) APPLY(right))\n",
    );
    assert_iso_expansion(
        src,
        "((10) + (20))\nID + 1\n2 + 3 + 4\nID;\nAPPLY(left) + ok\n",
    );
}

#[test]
fn defined_consumes_unexpanded_operands_only_in_conditional_expressions() {
    let src = concat!(
        "#define FOO __COUNTER__\n",
        "#if defined FOO && defined(FOO) && defined __LINE__ && defined(__COUNTER__)\n",
        "defined FOO defined(FOO)\n", // Ordinary identifiers here; first two counter uses.
        "#endif\n",
        "#if defined MISSING || defined(MISSING)\n",
        "#error undefined name\n",
        "#elif defined(FOO)\n",
        "FOO\n",
        "#endif\n",
    );
    assert_iso_expansion(src, "defined 0 defined(1)\n2\n");
}

#[test]
fn streamed_macro_tokens_use_the_remapped_call_site_across_include_frames() {
    let pp = Preprocessor::with_new_cache(
        PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::Cxx20)
            .with_nostdinc(true)
            .add_include_dir("/user")
            .add_isystem("/sys"),
    );
    let src = concat!(
        "#define USER(x) from_user x __FILE__\n",
        "#line 100 \"root.inc\"\n",
        "#include <lib.h>\n",
        "  SYS(__LINE__)\n",
    );
    pp.cache().insert_virtual_file(
        "/sys/lib.h",
        concat!(
            "#define SYS(x) from_sys x __FILE__\n",
            "#line 200 \"same.inc\"\n",
            " USER(__LINE__)\n",
            "#include <nested.h>\n",
            "    USER(__LINE__)\n",
        )
        .as_bytes(),
    );
    // Same logical name, but a user header with a negative line delta.
    pp.cache().insert_virtual_file(
        "/user/nested.h",
        b"#line 1 \"same.inc\"\n   SYS(__LINE__)\n",
    );
    let stream = pp
        .preprocess_tokens_str(src, Path::new("/main.cpp"))
        .unwrap();
    assert_eq!(
        stream.render_text(),
        concat!(
            "from_user 200 \"same.inc\"\n",
            "from_sys 1 \"same.inc\"\n",
            "from_user 202 \"same.inc\"\n",
            "from_sys 101 \"root.inc\"\n",
        )
    );
    // Check the replacement token, pre-expanded argument and dynamic builtin alike.
    let origins = [
        (4, 200, 2, true, "/sys/lib.h"),
        (6, 1, 4, false, "/user/nested.h"),
        (4, 202, 5, true, "/sys/lib.h"),
        (2, 101, 3, false, "/main.cpp"),
    ];
    assert_eq!(stream.len(), 3 * origins.len());
    for (tokens, (id, line, col, is_system_header, path)) in
        stream.tokens.chunks_exact(3).zip(origins)
    {
        let file_id = FileId(id);
        let entry = stream.file_entry(file_id);
        assert_eq!(entry.physical_path.as_deref(), Some(Path::new(path)));
        assert_eq!(entry.is_system_header, is_system_header);
        for (i, tok) in tokens.iter().enumerate() {
            assert_eq!(
                tok.location(),
                TokenLocation {
                    file_id,
                    line,
                    col,
                    is_system_header,
                }
            );
            assert!(tok.leading_space);
            assert_eq!(tok.starts_line, i == 0);
        }
    }
}

#[test]
fn mid_line_pragma_starts_exactly_one_new_line_in_the_remaining_input() {
    let pp = Preprocessor::with_new_cache(
        PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C23).with_nostdinc(true),
    );
    let src = concat!(
        "#define unroll 99\n",
        "#define OP _Pragma\n",
        "#define P() _Pragma(\"unroll 4\")\n",
        "#line 50 \"mid.c\"\n",
        "x _Pragma(\"unroll 4\")y z\n",
        "x OP(\"unroll 4\")y z\n",
        "x P()y z\n",
    );
    let stream = pp
        .preprocess_tokens_str(src, Path::new("/pragma.c"))
        .unwrap();
    assert_eq!(stream.render_text(), "x\n#pragma unroll 4\ny z\n".repeat(3));
    assert_eq!(stream.len(), 21);
    for (tokens, (line, y_col)) in stream
        .tokens
        .chunks_exact(7)
        .zip([(50, 22), (51, 17), (52, 6)])
    {
        let cols = [1, 3, 3, 3, 3, y_col, y_col + 2];
        for (i, tok) in tokens.iter().enumerate() {
            assert_eq!((tok.file_id, tok.line, tok.col), (FileId(2), line, cols[i]));
            assert_eq!(tok.pragma_line, (1..5).contains(&i), "{tok:?}");
            assert_eq!(tok.starts_line, matches!(i, 0 | 1 | 5), "{tok:?}");
        }
        assert!(!tokens[5].leading_space && tokens[6].leading_space);
    }
}
