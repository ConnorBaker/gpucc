// SPDX-License-Identifier: MIT OR Apache-2.0
//! Red-Team Adversarial Audit Suite for `gpucc-preproc` Unification & `PreprocTokenStream`:
//!
//! 1. **Trap 1**: `HeaderCache::predef_macros` & warm `Arc<HeaderCache>` cross-client isolation
//!    across 8 heterogeneous `BatchTuJob`s varying `source_date_epoch`, `gnu_extensions`,
//!    `cuda_version`, `lang`, `target`, `cli_macros`, and per-TU `__BASE_FILE__`, plus live
//!    `SOURCE_DATE_EPOCH` env transitions on a warm `HeaderCache`.
//! 2. **Trap 2**: `#line` directive & `is_system_header` stack isolation across nested `#include`s,
//!    repeated non-`#pragma once` `CachedHeaderUnit` inclusions, concurrent Rayon workers,
//!    macro-expanded `#line LN FN`, multi-line spliced/commented `#line` directives, and strict
//!    rejection of wide/raw/extra-token `#line` forms.
//! 3. **Trap 3**: `Phase2Cursor` 1-based `(line, col)` arithmetic across mid-line multi-line block
//!    comments, `\<LF>` / `\<CRLF>` mid-identifier and mid-whitespace splices, multi-line C++ raw
//!    strings (`R"delim(...)delim"`), `##` token pasting (including `/` ## `*` and `/` ## `/`),
//!    and nested macro expansions (zero `col == 0` or `u32` underflow).
//! 4. **Trap 4**: `PreprocTokenStream::render_text()` vs `PreprocOutput::text` byte-for-byte parity
//!    and re-lex token-identity invariance across all token-fusion hazards (`+`+`+`, `-`+`-`,
//!    `-`+`>`, `->`+`*`, `<=`+`>`, `.`+`.`+`.`, `0x1p`+`+2`, `0x1p+`+`2`, `/`+`*`, `/`+`/`,
//!    `L`+`"x"`, `u8`+`"x"`, `%:`+`%:`), `_Pragma` / `#pragma`, and empty-expansion macros at BOL.
//! 5. **Trap 5**: `FxHashMap` determinism (`dump_macros_dm`, `-MD` / `-MMD` `included_headers`,
//!    `SourceFileTable` `FileId` assignments) and 16-TU `rayon` `preprocess_tokens_batch` error
//!    propagation at index 7 without panicking or poisoning `HeaderCache`.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use gpucc_preproc::{
    BatchTuJob, BatchTuSource, FileId, HeaderCache, LangMode, PpToken, PpTokenKind, PreprocConfig,
    PreprocError, PreprocTarget, Preprocessor, TokenLocation, UtcCivilTimestamp, WarningKind,
    lex_tokens_from_str, preprocess_batch, preprocess_tokens_batch,
};

// ============================================================================
// TRAP 1 — `HeaderCache::predef_macros` Cross-Client Poisoning on Warm `Arc<HeaderCache>`
// ============================================================================

#[test]
fn trap1_warm_header_cache_8_heterogeneous_batch_jobs_zero_predef_or_epoch_poisoning() {
    let cache = Arc::new(HeaderCache::new());

    // Shared header included by all 8 heterogeneous TUs.
    cache.insert_virtual_file(
        "/shared/inc/env_probe.h",
        concat!(
            "const char *p_date = __DATE__;\n",
            "const char *p_time = __TIME__;\n",
            "const char *p_ts = __TIMESTAMP__;\n",
            "const char *p_base = __BASE_FILE__;\n",
            "const char *p_file = __FILE__;\n",
            "#ifdef __STRICT_ANSI__\n",
            "int p_strict = __STRICT_ANSI__;\n",
            "#else\n",
            "int p_strict = 0;\n",
            "#endif\n",
            "#ifdef __CUDACC_VER_MAJOR__\n",
            "int p_cuda_ver[3] = { __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__, __CUDACC_VER_BUILD__ };\n",
            "#else\n",
            "int p_cuda_ver[3] = { -1, -1, -1 };\n",
            "#endif\n",
            "#ifdef __LP64__\n",
            "int p_lp64 = __LP64__;\n",
            "#else\n",
            "int p_lp64 = 0;\n",
            "#endif\n",
            "int p_gnuc = __GNUC__;\n",
        )
        .as_bytes(),
    );

    struct JobSpec {
        tu_path: PathBuf,
        source: String,
        cfg: PreprocConfig,
        expected_epoch: u64,
        expected_strict: i32,
        expected_cuda: [i32; 3],
        expected_lp64: i32,
        expected_gnuc: i32,
        expected_extra: &'static str,
    }

    let epoch_zero = 0u64; // 1970-01-01 00:00:00 UTC
    let epoch_leap = 1_709_208_005u64; // 2024-02-29 12:00:05 UTC (Wait: 1709208005)
    let epoch_nix = 315_532_800u64; // 1980-01-01 00:00:00 UTC
    let epoch_2025 = 1_736_942_705u64; // 2025-01-15 12:05:05 UTC

    let specs: Vec<JobSpec> = vec![
        // Job 0: C11 GNU extensions ON, epoch = 0, mutates `__GNUC__` and `-U__LP64__` via CLI.
        JobSpec {
            tu_path: PathBuf::from("/proj/tu0_c11_gnu.c"),
            source: "#include <env_probe.h>\nint extra = __STDC_VERSION__ == 201112L ? 10 : 0;\n"
                .to_string(),
            cfg: PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C11)
                .with_nostdinc(true)
                .add_isystem("/shared/inc")
                .with_gnu_extensions(true)
                .with_source_date_epoch(epoch_zero)
                .define_kv("__GNUC__", "99")
                .undef("__LP64__"),
            expected_epoch: epoch_zero,
            expected_strict: 0,
            expected_cuda: [-1, -1, -1],
            expected_lp64: 0,
            expected_gnuc: 99,
            expected_extra: "int extra = 201112L == 201112L ? 10 : 0;",
        },
        // Job 1: EXACT SAME `(X86_64Linux, C11, gnu_extensions=true)` predef key as Job 0,
        //        different `source_date_epoch` (1709208005) and untouched `__GNUC__`/`__LP64__`!
        JobSpec {
            tu_path: PathBuf::from("/proj/tu1_c11_gnu_clean.c"),
            source: "#include <env_probe.h>\nint extra = 11;\n".to_string(),
            cfg: PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C11)
                .with_nostdinc(true)
                .add_isystem("/shared/inc")
                .with_gnu_extensions(true)
                .with_source_date_epoch(epoch_leap),
            expected_epoch: epoch_leap,
            expected_strict: 0,
            expected_cuda: [-1, -1, -1],
            expected_lp64: 1,
            expected_gnuc: 13,
            expected_extra: "int extra = 11;",
        },
        // Job 2: C11 strict ISO (`gnu_extensions = false` -> `__STRICT_ANSI__ == 1`).
        JobSpec {
            tu_path: PathBuf::from("/proj/tu2_c11_strict.c"),
            source: "#include <env_probe.h>\nint extra = 22;\n".to_string(),
            cfg: PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C11)
                .with_nostdinc(true)
                .add_isystem("/shared/inc")
                .with_gnu_extensions(false)
                .with_source_date_epoch(epoch_nix),
            expected_epoch: epoch_nix,
            expected_strict: 1,
            expected_cuda: [-1, -1, -1],
            expected_lp64: 1,
            expected_gnuc: 13,
            expected_extra: "int extra = 22;",
        },
        // Job 3: C23 on AArch64Linux (`__CHAR_UNSIGNED__ == 1`, `#if true`), strict ISO.
        JobSpec {
            tu_path: PathBuf::from("/proj/tu3_c23_aarch64.c"),
            source: "#include <env_probe.h>\n#if true && defined(__CHAR_UNSIGNED__)\nint extra = 33;\n#endif\n"
                .to_string(),
            cfg: PreprocConfig::new(PreprocTarget::AArch64Linux, LangMode::C23)
                .with_nostdinc(true)
                .add_isystem("/shared/inc")
                .with_gnu_extensions(false)
                .with_source_date_epoch(epoch_2025),
            expected_epoch: epoch_2025,
            expected_strict: 1,
            expected_cuda: [-1, -1, -1],
            expected_lp64: 1,
            expected_gnuc: 13,
            expected_extra: "int extra = 33;",
        },
        // Job 4: C++17 GNU mode on X86_64Linux (`__cplusplus == 201703L`).
        JobSpec {
            tu_path: PathBuf::from("/proj/tu4_cxx17.cpp"),
            source: "#include <env_probe.h>\n#if __cplusplus == 201703L\nint extra = 44;\n#endif\n"
                .to_string(),
            cfg: PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::Cxx17)
                .with_nostdinc(true)
                .add_isystem("/shared/inc")
                .with_gnu_extensions(true)
                .with_source_date_epoch(epoch_zero),
            expected_epoch: epoch_zero,
            expected_strict: 0,
            expected_cuda: [-1, -1, -1],
            expected_lp64: 1,
            expected_gnuc: 13,
            expected_extra: "int extra = 44;",
        },
        // Job 5: C++20 strict ISO on AArch64Linux (`__cplusplus == 202002L`, `__STRICT_ANSI__ == 1`).
        JobSpec {
            tu_path: PathBuf::from("/proj/tu5_cxx20_strict.cpp"),
            source: "#include <env_probe.h>\n#if __cplusplus == 202002L\nint extra = 55;\n#endif\n"
                .to_string(),
            cfg: PreprocConfig::new(PreprocTarget::AArch64Linux, LangMode::Cxx20)
                .with_nostdinc(true)
                .add_isystem("/shared/inc")
                .with_gnu_extensions(false)
                .with_source_date_epoch(epoch_leap),
            expected_epoch: epoch_leap,
            expected_strict: 1,
            expected_cuda: [-1, -1, -1],
            expected_lp64: 1,
            expected_gnuc: 13,
            expected_extra: "int extra = 55;",
        },
        // Job 6: CudaHost sm_90 with CUDA 12.4.1 (`!defined(__CUDA_ARCH__)`).
        JobSpec {
            tu_path: PathBuf::from("/proj/tu6_cuda_host_12_4.cu"),
            source: "#include <env_probe.h>\n#ifndef __CUDA_ARCH__\nint extra = 66;\n#endif\n"
                .to_string(),
            cfg: PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::CudaHost { sm_arch: 90 })
                .with_nostdinc(true)
                .add_isystem("/shared/inc")
                .with_cuda_version(12, 4, 1)
                .with_gnu_extensions(true)
                .with_source_date_epoch(epoch_nix),
            expected_epoch: epoch_nix,
            expected_strict: 0,
            expected_cuda: [12, 4, 1],
            expected_lp64: 1,
            expected_gnuc: 13,
            expected_extra: "int extra = 66;",
        },
        // Job 7: CudaHost sm_90 + CudaDevice sm_100 with CUDA 13.5.0 (same target/lang family,
        //        different `cuda_version` & `gnu_extensions` & `source_date_epoch`!).
        JobSpec {
            tu_path: PathBuf::from("/proj/tu7_cuda_dev_13_5.cu"),
            source: "#include <env_probe.h>\n#if __CUDA_ARCH__ == 1000\nint extra = 77;\n#endif\n"
                .to_string(),
            cfg: PreprocConfig::new(
                PreprocTarget::Nvptx64 { sm_arch: 100 },
                LangMode::CudaDevice { sm_arch: 100 },
            )
            .with_nostdinc(true)
            .add_isystem("/shared/inc")
            .with_cuda_version(13, 5, 0)
            .with_gnu_extensions(false)
            .with_source_date_epoch(epoch_2025),
            expected_epoch: epoch_2025,
            expected_strict: 1,
            expected_cuda: [13, 5, 0],
            expected_lp64: 1,
            expected_gnuc: 13,
            expected_extra: "int extra = 77;",
        },
    ];

    let batch_jobs: Vec<BatchTuJob<'_>> = specs
        .iter()
        .map(|s| BatchTuJob {
            config: s.cfg.clone(),
            source: BatchTuSource::InMemory {
                source: &s.source,
                virtual_path: &s.tu_path,
            },
        })
        .collect();

    // Run twice on the SAME `Arc<HeaderCache>`: Pass 1 warms `predef_macros` & `units_by_digest`;
    // Pass 2 hits 100% warm `HeaderCache` entries concurrently across Rayon workers.
    for pass in 0..2 {
        let streams = preprocess_tokens_batch(&cache, &batch_jobs);
        let outputs = preprocess_batch(&cache, &batch_jobs);
        assert_eq!(streams.len(), 8);
        assert_eq!(outputs.len(), 8);

        for (idx, spec) in specs.iter().enumerate() {
            let stream = streams[idx]
                .as_ref()
                .unwrap_or_else(|e| panic!("pass {pass} job {idx} failed: {e}"));
            let out = outputs[idx]
                .as_ref()
                .unwrap_or_else(|e| panic!("pass {pass} output {idx} failed: {e}"));
            let rendered = stream.render_text();
            assert_eq!(rendered, out.text, "pass {pass} job {idx} render parity");

            let ts = UtcCivilTimestamp::from_unix_seconds(spec.expected_epoch);
            let expected_text = format!(
                concat!(
                    "const char *p_date = {date};\n",
                    "const char *p_time = {time};\n",
                    "const char *p_ts = {ts};\n",
                    "const char *p_base = \"{base}\";\n",
                    "const char *p_file = \"/shared/inc/env_probe.h\";\n",
                    "int p_strict = {strict};\n",
                    "int p_cuda_ver[3] = {{ {c0}, {c1}, {c2} }};\n",
                    "int p_lp64 = {lp64};\n",
                    "int p_gnuc = {gnuc};\n",
                    "{extra}\n",
                ),
                date = ts.date_literal(),
                time = ts.time_literal(),
                ts = ts.timestamp_literal(),
                base = spec.tu_path.display(),
                strict = spec.expected_strict,
                c0 = spec.expected_cuda[0],
                c1 = spec.expected_cuda[1],
                c2 = spec.expected_cuda[2],
                lp64 = spec.expected_lp64,
                gnuc = spec.expected_gnuc,
                extra = spec.expected_extra,
            );
            assert_eq!(
                rendered, expected_text,
                "cross-client HeaderCache poisoning detected at pass {pass} job {idx}"
            );
        }
    }

    // Also verify two CudaHost jobs sharing `(X86_64Linux, CudaHost { sm_arch: 90 })` with
    // DIFFERENT `cuda_version` (`(12, 4, 1)` vs `(13, 5, 0)`) on the now-warm `cache` never collide!
    let cuda_13_5_host = Preprocessor::new(
        PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::CudaHost { sm_arch: 90 })
            .with_nostdinc(true)
            .add_isystem("/shared/inc")
            .with_cuda_version(13, 5, 0)
            .with_source_date_epoch(epoch_leap),
        Arc::clone(&cache),
    );
    let host_check = cuda_13_5_host
        .preprocess_tokens_str("#include <env_probe.h>\n", Path::new("/proj/host_13_5.cu"))
        .unwrap();
    assert!(
        host_check
            .render_text()
            .contains("int p_cuda_ver[3] = { 13, 5, 0 };"),
        "{}",
        host_check.render_text()
    );
}

#[test]
fn trap1_env_source_date_epoch_never_cached_in_predef_macros() {
    if let Ok(expected_date) = std::env::var("GPUCC_RT_TRAP1_CHILD_EXPECTED_DATE") {
        let cache = Arc::new(HeaderCache::new());
        // Pre-warm `predef_macros` with an explicit `source_date_epoch = 0` first!
        let warm_pp = Preprocessor::new(
            PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C11)
                .with_nostdinc(true)
                .with_source_date_epoch(0),
            Arc::clone(&cache),
        );
        let warm_out = warm_pp
            .preprocess_tokens_str("__DATE__\n", Path::new("warm.c"))
            .unwrap();
        assert_eq!(warm_out.render_text().trim(), "\"Jan  1 1970\"");

        // Now run with `source_date_epoch: None` on the SAME warm `Arc<HeaderCache>`:
        // it MUST read live `SOURCE_DATE_EPOCH` from env, NOT `"Jan  1 1970"`!
        let env_pp = Preprocessor::new(
            PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C11).with_nostdinc(true),
            Arc::clone(&cache),
        );
        let env_out = env_pp
            .preprocess_tokens_str("__DATE__\n", Path::new("from_env.c"))
            .unwrap();
        assert_eq!(env_out.render_text().trim(), expected_date);
        return;
    }

    let exe = std::env::current_exe().expect("test binary");
    for (epoch_str, expected_date) in [
        ("315532800", "\"Jan  1 1980\""),
        ("1709208005", "\"Feb 29 2024\""),
    ] {
        let out = Command::new(&exe)
            .args([
                "--exact",
                "trap1_env_source_date_epoch_never_cached_in_predef_macros",
                "--nocapture",
            ])
            .env("SOURCE_DATE_EPOCH", epoch_str)
            .env("GPUCC_RT_TRAP1_CHILD_EXPECTED_DATE", expected_date)
            .output()
            .expect("spawn child");
        assert!(
            out.status.success(),
            "child failed for {epoch_str}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

// ============================================================================
// TRAP 2 — `#line` Directive & `is_system_header` Stack Isolation
// ============================================================================

#[test]
fn trap2_line_directive_and_system_header_stack_isolation_across_repeated_and_nested_includes() {
    let cache = Arc::new(HeaderCache::new());

    // System header WITHOUT `#pragma once` or include guard so it executes twice per TU!
    cache.insert_virtual_file(
        "/sys/unguarded_sys.h",
        concat!(
            "int sys_pre_line = __LINE__;\n",
            "#include \"sys_inner.h\"\n",
            "#line 500 \"gen.inc\"\n",
            "int sys_post_line = __LINE__;\n",
            "const char *sys_post_file = __FILE__;\n",
            "const char *sys_post_base = __BASE_FILE__;\n",
        )
        .as_bytes(),
    );
    // Relative child of `/sys/unguarded_sys.h` that ALSO uses a spliced multi-line `#line`!
    cache.insert_virtual_file(
        "/sys/sys_inner.h",
        concat!(
            "#line \\\n",
            "900 \"inner_gen.inc\"\n",
            "int sys_inner_sym = __LINE__;\n",
        )
        .as_bytes(),
    );

    // User header with macro-computed `#line LN FN` and multi-line block-commented `#line`.
    cache.insert_virtual_file(
        "/user/macro_line.h",
        concat!(
            "#pragma once\n",
            "#define LN 777\n",
            "#define FN \"virt.c\"\n",
            "#line LN FN\n",
            "int macro_line_sym = __LINE__;\n",
            "const char *macro_line_file = __FILE__;\n",
            "#line /* multi-line\n",
            "   block comment inside #line */ 888 \"commented_virt.c\"\n",
            "int commented_line_sym = __LINE__;\n",
        )
        .as_bytes(),
    );

    let main_src = concat!(
        "int main_top = __LINE__;\n",             // physical line 1
        "#include <unguarded_sys.h>\n",           // physical line 2 (1st inclusion)
        "int main_mid = __LINE__;\n",             // physical line 3
        "const char *main_mid_file = __FILE__;\n",// physical line 4
        "#include <unguarded_sys.h>\n",           // physical line 5 (2nd inclusion of same CachedHeaderUnit!)
        "int main_after_second = __LINE__;\n",    // physical line 6
        "#include \"macro_line.h\"\n",            // physical line 7
        "int main_bottom = __LINE__;\n",          // physical line 8
        "const char *main_bot_file = __FILE__;\n",// physical line 9
    );

    let cfg = PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C11)
        .with_nostdinc(true)
        .add_include_dir("/user")
        .add_isystem("/sys");

    // Run 8 concurrent Rayon TUs sharing `cache` to stress concurrent `#line` execution on the
    // exact same `Arc<CachedHeaderUnit>`!
    let paths: Vec<PathBuf> = (0..8)
        .map(|i| PathBuf::from(format!("/work/main_{i}.c")))
        .collect();
    let jobs: Vec<BatchTuJob<'_>> = paths
        .iter()
        .map(|p| BatchTuJob {
            config: cfg.clone(),
            source: BatchTuSource::InMemory {
                source: main_src,
                virtual_path: p,
            },
        })
        .collect();

    let results = preprocess_tokens_batch(&cache, &jobs);
    for (tu_idx, res) in results.iter().enumerate() {
        let stream = res.as_ref().expect("TU succeeded");
        let root_name = format!("/work/main_{tu_idx}.c");

        // 1. Root TU is FileId(1), non-system.
        assert_eq!(stream.file_entry(FileId(1)).logical_name, root_name);
        assert!(!stream.file_entry(FileId(1)).is_system_header);

        let find_all = |ident: &str| -> Vec<(usize, &PpToken)> {
            stream
                .tokens
                .iter()
                .enumerate()
                .filter(|(_, t)| t.as_ident() == Some(ident))
                .collect()
        };

        // 2. Check `main_top`, `main_mid`, `main_after_second`, `main_bottom`:
        //    EVERY one must resume at exact `FileId(1)`, exact physical line (1, 3, 6, 8), and
        //    `is_system_header == false`!
        for (sym, expected_line) in [
            ("main_top", 1u32),
            ("main_mid", 3u32),
            ("main_after_second", 6u32),
            ("main_bottom", 8u32),
        ] {
            let hits = find_all(sym);
            assert_eq!(hits.len(), 1);
            let (pos, tok) = hits[0];
            assert_eq!(
                tok.location(),
                TokenLocation {
                    file_id: FileId(1),
                    line: expected_line,
                    col: 5,
                    is_system_header: false,
                },
                "corrupted root TU provenance at `{sym}`"
            );
            assert_eq!(
                stream.tokens[pos + 2].spelling(),
                expected_line.to_string(),
                "corrupted __LINE__ at `{sym}`"
            );
        }

        for (f_sym, expected_line) in [("main_mid_file", 4u32), ("main_bot_file", 9u32)] {
            let (pos, tok) = find_all(f_sym)[0];
            assert_eq!(tok.file_id, FileId(1));
            assert_eq!(tok.line, expected_line);
            assert!(!tok.is_system_header);
            assert_eq!(
                stream.tokens[pos + 2].kind,
                PpTokenKind::StringLit(format!("\"{root_name}\""))
            );
        }

        // 3. Check BOTH inclusions of `<unguarded_sys.h>`:
        //    - `sys_pre_line` appears TWICE: both MUST start at line 1, `/sys/unguarded_sys.h`,
        //      `is_system_header == true` (zero leak from 1st inclusion's `#line 500 "gen.inc"`!).
        let pre_hits = find_all("sys_pre_line");
        assert_eq!(pre_hits.len(), 2);
        for (inc_n, (pos, tok)) in pre_hits.iter().copied().enumerate() {
            assert_eq!(tok.line, 1, "inclusion #{inc_n} pre-line corrupted");
            assert!(tok.is_system_header);
            let fe = stream.token_file(tok);
            assert_eq!(fe.logical_name, "/sys/unguarded_sys.h");
            assert!(fe.is_system_header);
            assert_eq!(stream.tokens[pos + 2].spelling(), "1");
        }

        //    - `sys_inner_sym` appears TWICE: spliced `#line \\\n 900 "inner_gen.inc"` -> line 900!
        let inner_hits = find_all("sys_inner_sym");
        assert_eq!(inner_hits.len(), 2);
        for (pos, tok) in inner_hits {
            assert_eq!(tok.line, 900);
            assert!(tok.is_system_header);
            assert_eq!(stream.token_file(tok).logical_name, "inner_gen.inc");
            assert_eq!(
                stream.token_file(tok).physical_path.as_deref(),
                Some(Path::new("/sys/sys_inner.h"))
            );
            assert_eq!(stream.tokens[pos + 2].spelling(), "900");
        }

        //    - `sys_post_line` appears TWICE: line 500, logical `"gen.inc"`, physical `/sys/unguarded_sys.h`,
        //      `is_system_header == true`, and `__BASE_FILE__` stays `root_name`!
        let post_hits = find_all("sys_post_line");
        assert_eq!(post_hits.len(), 2);
        for (pos, tok) in post_hits {
            assert_eq!(tok.line, 500);
            assert!(tok.is_system_header);
            let fe = stream.token_file(tok);
            assert_eq!(fe.logical_name, "gen.inc");
            assert_eq!(
                fe.physical_path.as_deref(),
                Some(Path::new("/sys/unguarded_sys.h"))
            );
            assert!(fe.is_system_header);
            assert_eq!(stream.tokens[pos + 2].spelling(), "500");
        }
        for (pos, tok) in find_all("sys_post_base") {
            assert_eq!(tok.line, 502);
            assert!(tok.is_system_header);
            assert_eq!(
                stream.tokens[pos + 2].kind,
                PpTokenKind::StringLit(format!("\"{root_name}\""))
            );
        }

        // 4. Macro-expanded `#line LN FN` -> line 777, `"virt.c"`, `is_system_header == false`,
        //    and multi-line block-commented `#line` -> line 888, `"commented_virt.c"`.
        let (m_pos, m_tok) = find_all("macro_line_sym")[0];
        assert_eq!(m_tok.line, 777);
        assert!(!m_tok.is_system_header);
        assert_eq!(stream.token_file(m_tok).logical_name, "virt.c");
        assert_eq!(
            stream.token_file(m_tok).physical_path.as_deref(),
            Some(Path::new("/user/macro_line.h"))
        );
        assert_eq!(stream.tokens[m_pos + 2].spelling(), "777");

        let (c_pos, c_tok) = find_all("commented_line_sym")[0];
        assert_eq!(c_tok.line, 888);
        assert!(!c_tok.is_system_header);
        assert_eq!(stream.token_file(c_tok).logical_name, "commented_virt.c");
        assert_eq!(stream.tokens[c_pos + 2].spelling(), "888");
    }

    // 5. Malformed `#line` directives (wide/UTF-8/raw string filenames, line 0, extra trailing tokens)
    //    MUST fail with `PreprocError::InvalidDirective` rather than silently corrupting or ignoring!
    let pp = Preprocessor::new(cfg, cache);
    for bad_line in [
        "#line 0 \"zero.c\"\nint x;\n",
        "#line 500 L\"wide.c\"\nint x;\n",
        "#line 500 u8\"utf8.c\"\nint x;\n",
        "#line 500 R\"(raw.c)\"\nint x;\n",
        "#line 500 \"ok.c\" trailing_garbage\nint x;\n",
        "#line 0x10 \"hex_not_digit_seq.c\"\nint x;\n",
    ] {
        let err = pp
            .preprocess_tokens_str(bad_line, Path::new("/work/bad_line.c"))
            .expect_err(&format!("expected `#line` error for `{bad_line}`"));
        assert!(
            matches!(err, PreprocError::InvalidDirective { .. }),
            "expected InvalidDirective for `{bad_line}`, got {err:?}"
        );
    }
}

// ============================================================================
// TRAP 3 — `Phase2Cursor` 1-Based `(line, col)` Arithmetic & `##` Paste Safety
// ============================================================================

#[test]
fn trap3_phase2_cursor_line_col_multiline_comments_splices_raw_strings_and_pastes() {
    let pp = Preprocessor::with_new_cache(
        PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::Cxx20).with_nostdinc(true),
    );

    let src = concat!(
        "int /* line1\n",                       // line 1
        "   line2 */ x;\n",                     // line 2: `   line2 */ ` is cols 1..=12, `x` MUST be (2, 13)!
        "int fo\\\n",                           // line 3: `fo` starts at (3, 5)
        "o after_lf;\n",                        // line 4: `o` at col 1, ` ` at col 2, `after_lf` at (4, 3)!
        "int ba\\\r\n",                         // line 5: `ba` starts at (5, 5)
        "r after_crlf;\n",                      // line 6: `r` at col 1, ` ` at col 2, `after_crlf` at (6, 3)!
        "int   \\\n",                           // line 7: mid-whitespace `<LF>` splice
        "    ws_spliced = 1;\n",                // line 8: 4 spaces -> `ws_spliced` at (8, 5), `!starts_line`!
        "const char *s = R\"delim(abc\n",       // line 9: raw string starts at (9, 17)
        "def)delim\" + y;\n",                   // line 10: `def)delim"` cols 1..=10, `+` at (10, 12), `y` at (10, 14)!
        "const char *s2 = u8R\"d(lineA\\\n",    // line 11: backslash inside raw string MUST NOT splice!
        "  lineB)d\" + z;\n",                   // line 12: `  lineB)d"` cols 1..=10, `+` at (12, 12), `z` at (12, 14)!
        "#define PASTE(a, b) a ## b\n",         // line 13
        "#define OUTER(p, q) PASTE(p, q) + 1\n",// line 14
        "   OUTER(nested_, sym);\n",            // line 15: col 4
        "int slash_star = 10 PASTE(/, *) 2;\n", // line 16: invalid paste `/` ## `*` must warn & keep `/` `*`!
        "int slash_slash = 20 PASTE(/, /) 5;\n",// line 17: invalid paste `/` ## `/` must warn & keep `/` `/`!
    );

    let stream = pp
        .preprocess_tokens_str(src, Path::new("trap3.cpp"))
        .expect("trap3 preprocess succeeded");

    // Global invariant: NO token anywhere in the stream may ever have `line == 0` or `col == 0`!
    for (idx, tok) in stream.tokens.iter().enumerate() {
        assert!(
            tok.line >= 1 && tok.col >= 1,
            "token #{idx} ({tok:?}) violated 1-based `(line, col)` invariant"
        );
    }

    let find = |ident: &str| -> (usize, &PpToken) {
        let idx = stream
            .tokens
            .iter()
            .position(|t| t.as_ident() == Some(ident))
            .unwrap_or_else(|| panic!("missing identifier `{ident}`"));
        (idx, &stream.tokens[idx])
    };

    // 1. Mid-line multi-line block comment: `int /* line1\n   line2 */ x;`
    let (x_idx, x_tok) = find("x");
    let int1_tok = &stream.tokens[x_idx - 1];
    assert_eq!((int1_tok.line, int1_tok.col), (1, 1));
    assert_eq!(
        (x_tok.line, x_tok.col),
        (2, 13),
        "`x` after multi-line comment must reset column on newline to 13"
    );
    assert!(x_tok.leading_space && !x_tok.starts_line);
    assert_eq!(
        (stream.tokens[x_idx + 1].line, stream.tokens[x_idx + 1].col),
        (2, 14)
    );

    // 2. `\<LF>` and `\<CRLF>` mid-identifier and mid-whitespace splices.
    let (foo_idx, foo_tok) = find("foo");
    let after_lf_tok = &stream.tokens[foo_idx + 1];
    assert_eq!((foo_tok.line, foo_tok.col), (3, 5));
    assert!(foo_tok.leading_space && !foo_tok.starts_line);
    assert_eq!(after_lf_tok.as_ident(), Some("after_lf"));
    assert_eq!((after_lf_tok.line, after_lf_tok.col), (4, 3));
    assert!(after_lf_tok.leading_space && !after_lf_tok.starts_line);

    let (bar_idx, bar_tok) = find("bar");
    let after_crlf_tok = &stream.tokens[bar_idx + 1];
    assert_eq!((bar_tok.line, bar_tok.col), (5, 5));
    assert_eq!(after_crlf_tok.as_ident(), Some("after_crlf"));
    assert_eq!((after_crlf_tok.line, after_crlf_tok.col), (6, 3));
    assert!(after_crlf_tok.leading_space && !after_crlf_tok.starts_line);

    let (_, ws_tok) = find("ws_spliced");
    assert_eq!((ws_tok.line, ws_tok.col), (8, 5));
    assert!(ws_tok.leading_space && !ws_tok.starts_line);

    // 3. Multi-line C++ raw string `R"delim(abc\ndef)delim" + y` and `u8R"d(lineA\\\n  lineB)d" + z`.
    let (y_idx, y_tok) = find("y");
    let raw1_tok = &stream.tokens[y_idx - 2];
    let plus1_tok = &stream.tokens[y_idx - 1];
    assert_eq!((raw1_tok.line, raw1_tok.col), (9, 17));
    assert!(plus1_tok.is_punct("+"));
    assert_eq!((plus1_tok.line, plus1_tok.col), (10, 12));
    assert_eq!((y_tok.line, y_tok.col), (10, 14));

    let (z_idx, z_tok) = find("z");
    let raw2_tok = &stream.tokens[z_idx - 2];
    let plus2_tok = &stream.tokens[z_idx - 1];
    assert_eq!(
        raw2_tok.kind,
        PpTokenKind::StringLit("u8R\"d(lineA\\\n  lineB)d\"".to_string())
    );
    assert_eq!((raw2_tok.line, raw2_tok.col), (11, 18));
    assert_eq!((plus2_tok.line, plus2_tok.col), (12, 12));
    assert_eq!((z_tok.line, z_tok.col), (12, 14));

    // 4. Nested `##` paste `   OUTER(nested_, sym);` on line 15, col 4:
    let (ns_idx, ns_tok) = find("nested_sym");
    assert_eq!((ns_tok.line, ns_tok.col), (15, 4));
    assert!(ns_tok.starts_line && ns_tok.leading_space);
    assert_eq!(
        (stream.tokens[ns_idx + 1].line, stream.tokens[ns_idx + 1].col),
        (15, 4)
    );

    // 5. Phase 4 `PASTE(/, *)` and `PASTE(/, /)` emit `InvalidTokenPaste` warnings without
    //    starting comments or dropping `/` tokens, and `render_text()` separates them safely!
    let paste_warns: Vec<_> = stream
        .warnings
        .iter()
        .filter(|w| w.kind == WarningKind::InvalidTokenPaste)
        .collect();
    assert_eq!(paste_warns.len(), 2, "expected 2 InvalidTokenPaste warnings: {paste_warns:?}");

    let (ss_idx, _) = find("slash_star");
    assert_eq!(stream.tokens[ss_idx + 2].spelling(), "10");
    assert_eq!(stream.tokens[ss_idx + 3].spelling(), "/");
    assert_eq!(stream.tokens[ss_idx + 4].spelling(), "*");
    assert_eq!(stream.tokens[ss_idx + 5].spelling(), "2");

    let (sl_idx, _) = find("slash_slash");
    assert_eq!(stream.tokens[sl_idx + 2].spelling(), "20");
    assert_eq!(stream.tokens[sl_idx + 3].spelling(), "/");
    assert_eq!(stream.tokens[sl_idx + 4].spelling(), "/");
    assert_eq!(stream.tokens[sl_idx + 5].spelling(), "5");

    let rendered = stream.render_text();
    assert!(rendered.contains("int slash_star = 10 / * 2;\n"), "{rendered}");
    assert!(rendered.contains("int slash_slash = 20 / / 5;\n"), "{rendered}");
}

// ============================================================================
// TRAP 4 — `PreprocTokenStream` vs `-E` Text Parity & Token-Fusion Hazards
// ============================================================================

#[test]
fn trap4_render_text_vs_preprocess_str_parity_and_relex_anti_fusion_invariance() {
    let pp = Preprocessor::with_new_cache(
        PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::Cxx20).with_nostdinc(true),
    );

    let src = concat!(
        "#define ID(x) x\n",
        "#define PASTE(a, b) a ## b\n",
        "#define EMPTY\n",
        "#define EMPTY2 EMPTY\n",
        "#define EMPTY_FN()\n",
        "#define EMIT_PRAGMA(s) _Pragma(#s)\n",
        // 1. All token-avoidance fusion hazards (zero spaces between macro invocations):
        "ID(+)ID(+) ID(+)ID(=)\n",
        "ID(-)ID(-) ID(-)ID(=) ID(-)ID(>) ID(->)ID(*)\n",
        "ID(<)ID(<) ID(<)ID(=) ID(<=)ID(>) ID(>)ID(>) ID(>)ID(=)\n",
        "ID(.)ID(.)ID(.) ID(.)ID(*) ID(.)ID(5) ID(1)ID(.)\n",
        "ID(0x1p)ID(+2) ID(0x1P)ID(-4) ID(1e)ID(+3) ID(1E)ID(-5)\n",
        "PASTE(0x1p, +2) PASTE(1e, -3)\n",
        "ID(/)ID(*) ID(/)ID(/) ID(/)ID(=)\n",
        "ID(L)ID(\"x\") ID(u8)ID(\"x\") ID(u)ID(\"x\") ID(U)ID(\"x\") ID(L)ID('c') ID(u8)ID('c')\n",
        "ID(R)ID(\"delim(raw)delim\") ID(%:)ID(%:) ID(#)ID(#) ID(&)ID(&) ID(|)ID(|) ID(:)ID(:)\n",
        // 2. `_Pragma` & `#pragma` lines:
        "_Pragma(\"pack(push, 1)\")\n",
        "int packed_field; EMIT_PRAGMA(pack(pop)) int after_pack;\n",
        "#pragma GCC visibility push(default)\n",
        // 3. Empty-expansion macros at BOL (`starts_line` + `leading_space` preservation):
        "int bol_anchor;\n",
        "EMPTY int after_bol_empty;\n",
        "EMPTY2 EMPTY_FN() int after_chained_bol_empty;\n",
        "EMPTY_FN()int after_tight_bol_empty;\n",
        "    EMPTY int after_indented_bol_empty;\n",
    );

    let path = Path::new("trap4_fusion.cpp");
    let stream = pp.preprocess_tokens_str(src, path).unwrap();
    let out = pp.preprocess_str(src, path).unwrap();

    // 1. Byte-for-byte parity between `PreprocTokenStream::render_text()`, `into_output().text`,
    //    and `PreprocOutput::text`.
    let rendered = stream.render_text();
    assert_eq!(rendered, out.text);
    assert_eq!(stream.clone().into_output().text, out.text);

    // 2. Verify empty-expansion macros at BOL preserved `starts_line = true` on every following `int`!
    for sym in [
        "after_bol_empty",
        "after_chained_bol_empty",
        "after_tight_bol_empty",
        "after_indented_bol_empty",
    ] {
        let idx = stream
            .tokens
            .iter()
            .position(|t| t.as_ident() == Some(sym))
            .unwrap_or_else(|| panic!("missing `{sym}`"));
        let kw_int = &stream.tokens[idx - 1];
        assert_eq!(kw_int.as_ident(), Some("int"));
        assert!(
            kw_int.starts_line,
            "`int` before `{sym}` lost `starts_line = true` after BOL empty macro expansion"
        );
        if sym != "after_tight_bol_empty" {
            assert!(
                kw_int.leading_space,
                "`int` before `{sym}` lost `leading_space = true`"
            );
        }
    }

    assert!(
        rendered.contains(
            "int bol_anchor;\n\
             int after_bol_empty;\n\
             int after_chained_bol_empty;\n\
             int after_tight_bol_empty;\n\
             int after_indented_bol_empty;\n"
        ),
        "unexpected BOL empty-macro text rendering:\n{rendered}"
    );

    // 3. CRITICAL ANTI-FUSION PROOF: Re-lexing `rendered` back into tokens via `lex_tokens_from_str`
    //    MUST recover the EXACT same token sequence (1-to-1 `kind` and `spelling`!) with ZERO fused tokens!
    let relexed = lex_tokens_from_str(&rendered, "relexed_trap4.cpp")
        .expect("rendered `-E` text must lex cleanly with zero comment/literal errors");
    let orig_kinds: Vec<&PpTokenKind> = stream.tokens.iter().map(|t| &t.kind).collect();
    let relex_kinds: Vec<&PpTokenKind> = relexed.iter().map(|t| &t.kind).collect();
    assert_eq!(
        relex_kinds, orig_kinds,
        "token fusion detected when re-lexing rendered `-E` text!\nrendered:\n{rendered}"
    );
}

// ============================================================================
// TRAP 5 — `FxHashMap` Determinism & 16-TU `rayon` Error Propagation at Index 7
// ============================================================================

#[test]
fn trap5_fxhashmap_determinism_and_16_tu_rayon_error_at_tu7_without_cache_poisoning() {
    let populate_headers = |hc: &HeaderCache| {
        hc.insert_virtual_file(
            "/sys/s_base.h",
            b"#pragma once\n#define SYS_BASE_M(x) ((x) + 100)\ntypedef unsigned long sys_word_t;\n",
        );
        hc.insert_virtual_file(
            "/sys/s_ext.h",
            b"#ifndef S_EXT_H\n#define S_EXT_H\n#include <s_base.h>\n#define SYS_EXT_CONST 0x55UL\n#endif\n",
        );
        hc.insert_virtual_file(
            "/inc/u_first.h",
            b"#pragma once\n#include <s_ext.h>\n#define USER_FIRST(a, b) (SYS_BASE_M(a) * (b))\nint u_first_decl;\n",
        );
        hc.insert_virtual_file(
            "/inc/u_second.h",
            b"#ifndef U_SECOND_H\n#define U_SECOND_H\n#include \"u_first.h\"\n#include <s_base.h>\n#define USER_SECOND_VA(fmt, ...) fmt __VA_OPT__(,) __VA_ARGS__\nint u_second_decl;\n#endif\n",
        );
    };
    let cache = Arc::new(HeaderCache::new());
    populate_headers(&cache);

    let cfg = PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::Cxx20)
        .with_nostdinc(true)
        .with_source_date_epoch(1_700_000_000)
        .add_include_dir("/inc")
        .add_isystem("/sys");

    // Build a 16-TU batch where TU #7 intentionally triggers a fatal preprocessor error AFTER
    // touching the shared cached headers!
    let tu_paths: Vec<PathBuf> = (0..16)
        .map(|i| PathBuf::from(format!("/src/batch_tu_{i:02}.cpp")))
        .collect();
    let tu_sources: Vec<String> = (0..16)
        .map(|i| {
            if i == 7 {
                concat!(
                    "#include \"u_second.h\"\n",
                    "#include <s_ext.h>\n",
                    "#error fatal red-team error injected in TU #7\n",
                )
                .to_string()
            } else {
                // Perturb FxHashMap with per-TU define/undef churn, then leave canonical macros.
                let mut s = String::from(
                    "#include \"u_second.h\"\n\
                     #include \"u_first.h\"\n\
                     #include <s_ext.h>\n",
                );
                for k in 0..(i + 5) {
                    s.push_str(&format!("#define TEMP_CHURN_{i}_{k} ({k} + 1)\n"));
                }
                s.push_str("#define COMMON_SURVIVOR_A 111\n#define COMMON_SURVIVOR_B(x) ((x) ^ 1)\n");
                for k in 0..(i + 5) {
                    s.push_str(&format!("#undef TEMP_CHURN_{i}_{k}\n"));
                }
                s.push_str(&format!(
                    "sys_word_t fn_tu_{i:02}() {{ return USER_FIRST({i}UL, SYS_EXT_CONST); }}\n",
                ));
                s
            }
        })
        .collect();

    let jobs: Vec<BatchTuJob<'_>> = (0..16)
        .map(|i| BatchTuJob {
            config: cfg.clone(),
            source: BatchTuSource::InMemory {
                source: &tu_sources[i],
                virtual_path: &tu_paths[i],
            },
        })
        .collect();

    // Sequential reference on isolated caches.
    let baseline_results: Vec<Result<_, PreprocError>> = (0..16)
        .map(|i| {
            let isolated_cache = Arc::new(HeaderCache::new());
            populate_headers(&isolated_cache);
            let pp_isolated = Preprocessor::new(cfg.clone(), isolated_cache);
            pp_isolated.preprocess_tokens_str(&tu_sources[i], &tu_paths[i])
        })
        .collect();

    // Execute 12 repeated concurrent 16-TU Rayon batches sharing ONE `Arc<HeaderCache>`!
    let mut reference_dm: Option<String> = None;
    for round in 0..12 {
        let batch_res = preprocess_tokens_batch(&cache, &jobs);
        assert_eq!(batch_res.len(), 16);

        // TU #7 MUST fail cleanly at index 7 with the exact `#error` diagnostic.
        match &batch_res[7] {
            Err(PreprocError::ErrorDirective {
                file,
                line,
                message,
            }) => {
                assert_eq!(file, "/src/batch_tu_07.cpp");
                assert_eq!(*line, 3);
                assert_eq!(message, "fatal red-team error injected in TU #7");
            }
            other => panic!("round {round}: expected ErrorDirective at TU #7, got {other:?}"),
        }

        // Every other TU (`0..7` and `8..16`) MUST succeed with 100% deterministic outputs!
        for idx in (0..16).filter(|&i| i != 7) {
            let got = batch_res[idx]
                .as_ref()
                .unwrap_or_else(|e| panic!("round {round} TU #{idx} failed: {e}"));
            let exp = baseline_results[idx].as_ref().unwrap();

            assert_eq!(got.tokens, exp.tokens, "round {round} TU #{idx} tokens");
            assert_eq!(got.files, exp.files, "round {round} TU #{idx} SourceFileTable");
            assert_eq!(
                got.md_dependencies(),
                vec![
                    PathBuf::from("/inc/u_second.h"),
                    PathBuf::from("/inc/u_first.h"),
                    PathBuf::from("/sys/s_ext.h"),
                    PathBuf::from("/sys/s_base.h"),
                ],
                "round {round} TU #{idx} -MD order"
            );
            assert_eq!(
                got.mmd_dependencies(),
                vec![
                    PathBuf::from("/inc/u_second.h"),
                    PathBuf::from("/inc/u_first.h"),
                ],
                "round {round} TU #{idx} -MMD order"
            );

            // Verify exact FileId assignments:
            // 0 = <synthetic>, 1 = root TU, 2 = u_second.h, 3 = u_first.h, 4 = s_ext.h, 5 = s_base.h.
            assert_eq!(got.files.len(), 6);
            assert_eq!(got.file_entry(FileId(0)).logical_name, "<synthetic>");
            assert_eq!(
                got.file_entry(FileId(1)).logical_name,
                format!("/src/batch_tu_{idx:02}.cpp")
            );
            assert_eq!(got.file_entry(FileId(2)).logical_name, "/inc/u_second.h");
            assert_eq!(got.file_entry(FileId(3)).logical_name, "/inc/u_first.h");
            assert_eq!(got.file_entry(FileId(4)).logical_name, "/sys/s_ext.h");
            assert_eq!(got.file_entry(FileId(5)).logical_name, "/sys/s_base.h");

            // Every surviving macro set across all 15 non-failing TUs is identical despite
            // distinct per-TU `#define` / `#undef` churn counts!
            let dm = got.dump_macros_dm();
            if let Some(ref ref_dm) = reference_dm {
                assert_eq!(&dm, ref_dm, "round {round} TU #{idx} -dM non-determinism");
            } else {
                reference_dm = Some(dm);
            }
        }
    }

    // Verify `HeaderCache` remained healthy and unpoisoned after 12 rounds of TU #7 failures.
    let stats = cache.stats();
    assert!(stats.unit_cache_hits > 100, "unexpected cache stats: {stats:?}");
    let post_pp = Preprocessor::new(cfg, Arc::clone(&cache));
    let post_ok = post_pp
        .preprocess_tokens_str(&tu_sources[0], &tu_paths[0])
        .expect("post-error warm HeaderCache reuse succeeded");
    assert_eq!(Some(post_ok.dump_macros_dm()), reference_dm);
}
