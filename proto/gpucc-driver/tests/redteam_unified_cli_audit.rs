#![forbid(unsafe_code)]
//! Red-Team Adversarial Regression Suite for Unified Single-Pass CLI Parser, Coalescer Wave Panic
//! Isolation, Nix Segment Boundaries, Positional `gpucc-ld` Forwarding & `blake3` Streaming (`01683fa..78219ea`).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier};

use gpucc_driver::{
    Blake3Hasher128, CliError, CoalescerClient, CoalescerConfig, CoalescerServer, CompileRequest,
    ContentDigest128, DepTarget, DriverEnv, DriverParseOutcome, DriverPersona, IncludeTier,
    LanguageStandard, LinkUnresolvedPolicy, MacroDirective, OrderedDriverItem, SourceInputKind,
    TuCompileResult, hash128_bytes, parse_argv, parse_driver_command_with_env_and_cwd,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "gpucc-driver-rt-cli-{tag}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn sv(args: &[&str]) -> Vec<String> {
    args.iter().map(|s| (*s).to_string()).collect()
}

// ============================================================================
// TRAP 1 — `CoalescerServer` Wave Panic Survival (Zero Dropped Sockets / Alive `batch_thread`)
// ============================================================================

#[test]
fn trap1_coalescer_server_survives_panicking_batch_compile_fn_and_serves_subsequent_waves() {
    let tmp = TempDir::new("coalescer_panic");
    let sock = tmp.path().join("coalesce.sock");
    let mut cfg = CoalescerConfig::new(&sock);
    cfg.window_ms = 20;

    let should_panic = Arc::new(AtomicBool::new(true));
    let panic_flag = Arc::clone(&should_panic);

    let server = CoalescerServer::start(cfg, move |_key, reqs| {
        if panic_flag.load(Ordering::SeqCst) {
            panic!("deliberate BatchCompileFn wave panic");
        }
        reqs.iter()
            .map(|r| TuCompileResult {
                exit_code: 0,
                diagnostics: String::new(),
                output_bytes: format!("OK:{}", r.source_path).into_bytes(),
                depfile_bytes: None,
            })
            .collect()
    })
    .expect("start coalescer server");

    // Wave 1: 3 concurrent clients hit a panicking `BatchCompileFn`; all 3 must receive clean
    // `exit_code == 1` responses instead of `UnexpectedEof`, and `batch_thread` must stay alive!
    let barrier = Arc::new(Barrier::new(3));
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for idx in 0..3 {
            let bar = Arc::clone(&barrier);
            let sock_p = sock.clone();
            handles.push(s.spawn(move || {
                let req = CompileRequest {
                    cwd: "/tmp".to_string(),
                    source_path: format!("tu_{idx}.c"),
                    output_path: format!("tu_{idx}.o"),
                    target_arch: "x86_64".to_string(),
                    codegen_abi_flags_digest: ContentDigest128::ZERO,
                    tu_closure_digest: ContentDigest128::ZERO,
                    argv: sv(&["gcc", "-c", "tu.c"]),
                };
                bar.wait();
                CoalescerClient::compile(&sock_p, &req).expect("client must not hit UnexpectedEof")
            }));
        }
        for h in handles {
            let resp = h.join().unwrap();
            assert_eq!(resp.exit_code, 1);
            assert!(
                resp.diagnostics.contains("deliberate BatchCompileFn wave panic"),
                "unexpected diagnostics: {:?}",
                resp.diagnostics
            );
        }
    });

    // Wave 2: Clear panic trigger and confirm `batch_thread` is still alive and serving waves!
    should_panic.store(false, Ordering::SeqCst);
    let ok_resp = CoalescerClient::compile(
        &sock,
        &CompileRequest {
            cwd: "/tmp".to_string(),
            source_path: "healthy.c".to_string(),
            output_path: "healthy.o".to_string(),
            target_arch: "x86_64".to_string(),
            codegen_abi_flags_digest: ContentDigest128::ZERO,
            tu_closure_digest: ContentDigest128::ZERO,
            argv: sv(&["gcc", "-c", "healthy.c"]),
        },
    )
    .expect("post-panic wave must succeed");
    assert_eq!(ok_resp.exit_code, 0);
    assert_eq!(ok_resp.output_bytes, b"OK:healthy.c");

    server.shutdown();
}

// ============================================================================
// TRAP 2 — Segment Boundary Isolation (`$NIX_CFLAGS_COMPILE_BEFORE`, User CLI `--`,
// `$NIX_CFLAGS_COMPILE`, `$NIX_LDFLAGS*`, Positional `-x <lang>`)
// ============================================================================

#[test]
fn trap2_nix_segment_boundaries_double_dash_isolation_and_positional_x_lang() {
    // 2a. Dangling 2-arg flags in `$NIX_CFLAGS_COMPILE_BEFORE` MUST reject immediately and NEVER
    //     swallow `main.c` from user CLI!
    for dangling in [
        "-I",
        "-isystem",
        "-iquote",
        "-idirafter",
        "-include",
        "-L",
        "-l",
        "-o",
        "-x",
        "-D",
        "-U",
        "-Xlinker",
        "-Wl,-rpath",
        "-Xcompiler -D",
        "-u",
        "-T",
    ] {
        let env = DriverEnv {
            nix_cflags_compile_before: Some(dangling.to_string()),
            ..DriverEnv::default()
        };
        let err = parse_driver_command_with_env_and_cwd(&sv(&["gcc", "-c", "main.c"]), &env, None)
            .expect_err("dangling flag in NIX_CFLAGS_COMPILE_BEFORE must error");
        assert!(
            matches!(err, CliError::MissingFlagValue { .. }),
            "expected MissingFlagValue for {dangling:?}, got {err:?}"
        );
    }

    // 2b. User CLI `--` (`gpucc-ng -c -- -strange.c -optf`) followed by `$NIX_CFLAGS_COMPILE`:
    //     - `-strange.c` and `-optf` after `--` are literal positional inputs (never options!);
    //     - `$NIX_CFLAGS_COMPILE="-DFOO=1 -isystem /nix/after"` AFTER user CLI is parsed as
    //       compiler flags, NEVER positional filenames!
    //     - `-x c++` at the end of `$NIX_CFLAGS_COMPILE_BEFORE` MUST NOT leak into user CLI to
    //       misclassify `-strange.c` as C++!
    //     - `$NIX_LDFLAGS="-lnix_tail"` MUST NOT pollute `ordered_items` on a `-c` compile-only job!
    let env_seg = DriverEnv {
        nix_cflags_compile_before: Some("-I/nix/before -x c++".to_string()),
        nix_cflags_compile: Some("-DFOO=1 -isystem /nix/after".to_string()),
        nix_ldflags_before: Some("-L/nix/lib_before -learly".to_string()),
        nix_ldflags: Some("-rpath /nix/rpath -lnix_tail".to_string()),
        ..DriverEnv::default()
    };
    let DriverParseOutcome::Command(cmd_c) = parse_driver_command_with_env_and_cwd(
        &sv(&["gcc", "-c", "--", "-strange.c", "--options-file=literal.c"]),
        &env_seg,
        None,
    )
    .expect("parse -- with NIX_CFLAGS_COMPILE")
    else {
        panic!("expected Command");
    };

    assert_eq!(
        cmd_c.macros,
        vec![MacroDirective::Define {
            name: "FOO".to_string(),
            value: "1".to_string(),
        }]
    );
    assert_eq!(cmd_c.include_dirs.len(), 2);
    assert_eq!(cmd_c.include_dirs[0].path, PathBuf::from("/nix/before"));
    assert_eq!(cmd_c.include_dirs[1].tier, IncludeTier::Isystem);
    assert_eq!(cmd_c.include_dirs[1].path, PathBuf::from("/nix/after"));
    // Both positional files after `--` are classified as C (NOT C++ from NIX_CFLAGS_COMPILE_BEFORE!),
    // and neither `-DFOO=1` nor `-lnix_tail` entered `ordered_items`!
    assert_eq!(
        cmd_c.ordered_items,
        vec![
            OrderedDriverItem::Source {
                path: PathBuf::from("-strange.c"),
                kind: SourceInputKind::C,
                explicit_lang: None,
            },
            OrderedDriverItem::Source {
                path: PathBuf::from("--options-file=literal.c"),
                kind: SourceInputKind::C,
                explicit_lang: None,
            },
        ]
    );

    // When actually LINKING (`gcc main.c -o app`), `$NIX_LDFLAGS_BEFORE`'s `-learly` is prepended
    // and `$NIX_LDFLAGS`'s `-lnix_tail` is appended in exact order!
    let DriverParseOutcome::Command(cmd_link) = parse_driver_command_with_env_and_cwd(
        &sv(&["gcc", "main.c", "-o", "app"]),
        &env_seg,
        None,
    )
    .expect("parse link with NIX_LDFLAGS*")
    else {
        panic!("expected Command");
    };
    assert_eq!(
        cmd_link.ordered_items,
        vec![
            OrderedDriverItem::Library {
                spec: "early".to_string(),
                as_needed: Some(false),
                allow_shared: true,
                whole_archive: false,
            },
            OrderedDriverItem::Source {
                path: PathBuf::from("main.c"),
                kind: SourceInputKind::C,
                explicit_lang: None,
            },
            OrderedDriverItem::Library {
                spec: "nix_tail".to_string(),
                as_needed: Some(false),
                allow_shared: true,
                whole_archive: false,
            },
        ]
    );

    // 2c. Positional `bar.c -x c++ foo.c` (without trailing `-x none`): `bar.c` MUST stay C (`Gnu23`)
    //     and NEVER be retroactively contaminated by `cmd.explicit_language == Some("c++")`!
    let mixed = parse_argv(&sv(&["gcc", "bar.c", "-x", "c++", "foo.c"])).unwrap();
    assert_eq!(
        mixed.resolve_input_standard(Path::new("bar.c"), SourceInputKind::C, None),
        Some(LanguageStandard::Gnu23)
    );
    assert_eq!(
        mixed.resolve_input_standard(Path::new("foo.c"), SourceInputKind::Cxx, Some("c++")),
        Some(LanguageStandard::GnuCxx17)
    );
}

// ============================================================================
// TRAP 3 — Positional `gpucc-ld` Flag Forwarding (`--start-group`/`--end-group`, `-u`/`--undefined`,
// `--symbol-ordering-file`, `-Map`, `-z defs`/`nodefs`/`muldefs`, `--unresolved-symbols`, `-T`)
// ============================================================================

#[test]
fn trap3_all_gpucc_ld_flags_and_positional_groups_survive_wl_xlinker_and_top_level() {
    let cmd = parse_argv(&sv(&[
        "gcc",
        "-undef",
        "-u",
        "top_hook",
        "-uattached_hook",
        "--undefined=eq_hook",
        "-Wl,-u,wl_hook,--undefined,wl_undef2,-undefined=wl_undef3",
        "-Wl,--symbol-ordering-file,sym.order",
        "-Xlinker",
        "-Map",
        "-Xlinker",
        "out.map",
        "-Wl,-z,defs,-z,muldefs,--no-allow-shlib-undefined",
        "lead.c",
        "-Wl,--start-group",
        "liba.a",
        "-lmid",
        "-Wl,-T,group_script.ld",
        "libb.a",
        "-Xlinker",
        "-)",
        "-Wl,-static",
        "-lonly_static",
        "-Wl,-Bdynamic,--hash-style,gnu,-O,1,--thread-count,4",
        "-lback_to_shared",
        "-Ttop_script.ld",
        "-o",
        "linked_app",
    ]))
    .expect("parse full gpucc-ld flag matrix");

    assert!(!cmd.hosted.static_link, "-Wl,-static must act as -Bstatic, not global -static");
    assert_eq!(
        cmd.hosted.undefined_symbols,
        vec![
            "top_hook",
            "attached_hook",
            "eq_hook",
            "wl_hook",
            "wl_undef2",
            "wl_undef3",
        ]
    );
    assert_eq!(
        cmd.hosted.symbol_ordering_file,
        Some(PathBuf::from("sym.order"))
    );
    assert_eq!(cmd.hosted.map_file, Some(PathBuf::from("out.map")));
    assert!(cmd.hosted.no_undefined);
    assert!(cmd.hosted.allow_multiple_definition);
    assert_eq!(cmd.hosted.allow_shlib_undefined, Some(false));

    assert_eq!(
        cmd.ordered_items,
        vec![
            OrderedDriverItem::Source {
                path: PathBuf::from("lead.c"),
                kind: SourceInputKind::C,
                explicit_lang: None,
            },
            OrderedDriverItem::StartGroup,
            OrderedDriverItem::ExternalObject {
                path: PathBuf::from("liba.a"),
                as_needed: Some(false),
                whole_archive: false,
            },
            OrderedDriverItem::Library {
                spec: "mid".to_string(),
                as_needed: Some(false),
                allow_shared: true,
                whole_archive: false,
            },
            OrderedDriverItem::LinkerScript {
                path: PathBuf::from("group_script.ld"),
                as_needed: Some(false),
            },
            OrderedDriverItem::ExternalObject {
                path: PathBuf::from("libb.a"),
                as_needed: Some(false),
                whole_archive: false,
            },
            OrderedDriverItem::EndGroup,
            OrderedDriverItem::Library {
                spec: "only_static".to_string(),
                as_needed: Some(false),
                allow_shared: false,
                whole_archive: false,
            },
            OrderedDriverItem::Library {
                spec: "back_to_shared".to_string(),
                as_needed: Some(false),
                allow_shared: true,
                whole_archive: false,
            },
            OrderedDriverItem::LinkerScript {
                path: PathBuf::from("top_script.ld"),
                as_needed: Some(false),
            },
        ]
    );

    // GNU `ld` last-option-wins interplay between `--unresolved-symbols=`, `-z defs`, `-z nodefs`,
    // and `--[no-]allow-shlib-undefined`.
    let p1 = parse_argv(&sv(&[
        "gcc",
        "-Wl,--unresolved-symbols=ignore-all,-z,defs",
        "a.c",
    ]))
    .unwrap();
    assert_eq!(
        p1.hosted.unresolved_symbols,
        LinkUnresolvedPolicy::IgnoreInSharedLibs
    );

    let p2 = parse_argv(&sv(&[
        "gcc",
        "-shared",
        "-Wl,--unresolved-symbols=report-all,-z,nodefs,--Map=eq.map",
        "a.c",
    ]))
    .unwrap();
    assert!(!p2.hosted.no_undefined);
    assert_eq!(
        p2.hosted.unresolved_symbols,
        LinkUnresolvedPolicy::IgnoreInObjectFiles
    );
    assert_eq!(p2.hosted.map_file, Some(PathBuf::from("eq.map")));

    // Unmatched `--end-group` / `-)` and unclosed `--start-group` / `-(` MUST error cleanly!
    assert!(matches!(
        parse_argv(&sv(&["gcc", "a.c", "-Wl,--end-group"])),
        Err(CliError::InvalidLinkerFlag { .. })
    ));
    assert!(matches!(
        parse_argv(&sv(&["gcc", "-Wl,-(", "liba.a"])),
        Err(CliError::InvalidLinkerFlag { .. })
    ));
    assert!(matches!(
        parse_argv(&sv(&["gcc", "-Wl,--unresolved-symbols=bogus", "a.c"])),
        Err(CliError::InvalidLinkerFlag { .. })
    ));
}

// ============================================================================
// TRAP 4 — Split `-Xcompiler` / `-Xlinker` / `-Wl,` / `-Wp,` / Joined Flags & `gpucc-ng++` Persona
// ============================================================================

#[test]
fn trap4_split_xcompiler_xlinker_joined_flags_and_gpucc_ngxx_persona() {
    // `gpucc-ng++` and target-prefixed / Nix-wrapped variants MUST resolve to C++ `Gxx` persona!
    for argv0 in [
        "gpucc-ng++",
        "/nix/store/abc/bin/.gpucc-ng++-wrapped",
        "aarch64-unknown-linux-gnu-gpucc-ng++",
        "x86_64-unknown-linux-gnu-gpucc++-15",
    ] {
        assert_eq!(DriverPersona::from_argv0(argv0), DriverPersona::Gxx, "{argv0}");
        assert!(DriverPersona::from_argv0(argv0).is_cxx_driver(), "{argv0}");
    }

    // Split `-Xlinker` pairs with spaces & commas in path, `-Wl,-rpath,/a,-rpath,/b`,
    // `-Wl,--push-state,--as-needed -lm -Wl,--pop-state`, joined `-isystem/dir`, `-iquote/dir`,
    // `-idirafter/dir`, `-MFdep.d -MTtarget.o`, `-include=pre.h`, `-includepre2.h`, and `-Wp,...`.
    let gcc_cmd = parse_argv(&sv(&[
        "gpucc-ng++",
        "-Xlinker",
        "-rpath",
        "-Xlinker",
        "/custom/rpath with space,and,comma",
        "-Wl,-rpath,/a,-rpath,/b",
        "-isystem/sys_dir",
        "-iquote/quote_dir",
        "-idirafter/after_dir",
        "-MMD",
        "-MFdep.d",
        "-MTtarget.o",
        "-include=pre.h",
        "-includepre2.h",
        "-Wp,-DWP_FLAG=9,-MQ,q$target.o",
        "-x",
        "c++",
        "foo.c",
        "-x",
        "none",
        "bar.c",
        "-Wl,--push-state,--as-needed",
        "-lm",
        "-Wl,--pop-state",
        "-lc",
    ]))
    .expect("parse trap4 gcc/gpucc-ng++ matrix");

    assert_eq!(gcc_cmd.persona, DriverPersona::Gxx);
    assert_eq!(
        gcc_cmd.hosted.rpaths,
        vec![
            "/custom/rpath with space,and,comma",
            "/a",
            "/b",
        ]
    );
    assert_eq!(gcc_cmd.include_dirs.len(), 3);
    assert_eq!(gcc_cmd.include_dirs[0].tier, IncludeTier::Isystem);
    assert_eq!(gcc_cmd.include_dirs[0].path, PathBuf::from("/sys_dir"));
    assert_eq!(gcc_cmd.include_dirs[1].tier, IncludeTier::Iquote);
    assert_eq!(gcc_cmd.include_dirs[1].path, PathBuf::from("/quote_dir"));
    assert_eq!(gcc_cmd.include_dirs[2].tier, IncludeTier::Idirafter);
    assert_eq!(gcc_cmd.include_dirs[2].path, PathBuf::from("/after_dir"));
    assert!(gcc_cmd.depfile.enabled && gcc_cmd.depfile.exclude_system);
    assert_eq!(gcc_cmd.depfile.output_file, Some(PathBuf::from("dep.d")));
    assert_eq!(
        gcc_cmd.depfile.targets,
        vec![
            DepTarget::LiteralMt("target.o".to_string()),
            DepTarget::QuotedMq("q$target.o".to_string()),
        ]
    );
    assert_eq!(
        gcc_cmd.hosted.pre_includes,
        vec![PathBuf::from("pre.h"), PathBuf::from("pre2.h")]
    );
    assert_eq!(
        gcc_cmd.macros,
        vec![MacroDirective::Define {
            name: "WP_FLAG".to_string(),
            value: "9".to_string(),
        }]
    );
    // Because `gpucc-ng++` is a C++ driver, even after `-x none`, `bar.c` defaults to C++ (`g++ bar.c`)!
    // Under `gcc`, `-x c++ foo.c -x none bar.c` classifies `foo.c` as `Cxx` and `bar.c` as `C`.
    assert_eq!(
        gcc_cmd.ordered_items,
        vec![
            OrderedDriverItem::Source {
                path: PathBuf::from("foo.c"),
                kind: SourceInputKind::Cxx,
                explicit_lang: Some("c++".to_string()),
            },
            OrderedDriverItem::Source {
                path: PathBuf::from("bar.c"),
                kind: SourceInputKind::Cxx,
                explicit_lang: None,
            },
            OrderedDriverItem::Library {
                spec: "m".to_string(),
                as_needed: Some(true),
                allow_shared: true,
                whole_archive: false,
            },
            OrderedDriverItem::Library {
                spec: "c".to_string(),
                as_needed: Some(false),
                allow_shared: true,
                whole_archive: false,
            },
        ]
    );

    // Split `-Xcompiler` pairs under `nvcc`!
    let nvcc_cmd = parse_argv(&sv(&[
        "nvcc",
        "-Xcompiler",
        "-D",
        "-Xcompiler",
        "SPLIT_MACRO=77",
        "-Xcompiler",
        "-isystem",
        "-Xcompiler",
        "/nvcc_sys",
        "-Xcompiler",
        "-include",
        "-Xcompiler",
        "nvcc_pre.h",
        "-Xcompiler",
        "-Wl,--push-state,--as-needed",
        "-lm",
        "-Xcompiler",
        "-Wl,--pop-state",
        "-ldl",
        "kern.cu",
    ]))
    .expect("parse split -Xcompiler pairs");

    assert_eq!(
        nvcc_cmd.macros,
        vec![MacroDirective::Define {
            name: "SPLIT_MACRO".to_string(),
            value: "77".to_string(),
        }]
    );
    assert_eq!(nvcc_cmd.include_dirs.len(), 1);
    assert_eq!(nvcc_cmd.include_dirs[0].tier, IncludeTier::Isystem);
    assert_eq!(nvcc_cmd.include_dirs[0].path, PathBuf::from("/nvcc_sys"));
    assert_eq!(
        nvcc_cmd.hosted.pre_includes,
        vec![PathBuf::from("nvcc_pre.h")]
    );
    assert_eq!(
        nvcc_cmd.ordered_items[0],
        OrderedDriverItem::Library {
            spec: "m".to_string(),
            as_needed: Some(true),
            allow_shared: true,
            whole_archive: false,
        }
    );
    assert_eq!(
        nvcc_cmd.ordered_items[1],
        OrderedDriverItem::Library {
            spec: "dl".to_string(),
            as_needed: Some(false),
            allow_shared: true,
            whole_archive: false,
        }
    );
}

// ============================================================================
// TRAP 5 — `blake3` `ContentDigest128` Streaming vs One-Shot Across Multi-Chunk Tree Boundaries
// ============================================================================

#[test]
fn trap5_blake3_streaming_matches_one_shot_across_1kb_chunk_and_16kb_tree_boundaries() {
    // Construct a 70 KiB deterministic payload spanning > 68 `blake3` 1 KiB chunks and multiple
    // 16 KiB SIMD parent-CV subtrees so XOR/chain bugs or non-incremental hashing would diverge!
    let payload: Vec<u8> = (0..71_680u32)
        .map(|i| ((i.wrapping_mul(2654435761)) >> 16) as u8)
        .collect();

    let expected = ContentDigest128::of_bytes(&payload);
    assert_eq!(expected, hash128_bytes(&payload));
    assert_ne!(expected, ContentDigest128::ZERO);

    // 1. Fixed chunk sizes: 1B, 7B (prime), 64B, 1023B, 1024B, 1025B, 16383B, 16384B, 16385B.
    for step in [1usize, 7, 64, 1023, 1024, 1025, 16383, 16384, 16385] {
        let mut h = Blake3Hasher128::new();
        for chunk in payload.chunks(step) {
            h.update(chunk);
        }
        assert_eq!(
            h.finalize(),
            expected,
            "streaming Blake3Hasher128 diverged at chunk size {step}"
        );
    }

    // 2. Empty updates interspersed with irregular splits must be exact identity operations.
    let mut irregular = Blake3Hasher128::new();
    irregular.update(&[]);
    irregular.update(&payload[..1024]);
    irregular.update(&[]);
    irregular.update(&payload[1024..16384]);
    irregular.update(&payload[16384..16385]);
    irregular.update(&[]);
    irregular.update(&payload[16385..]);
    assert_eq!(irregular.finalize(), expected);
}
