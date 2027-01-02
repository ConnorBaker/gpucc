#![forbid(unsafe_code)]
//! Unified Single-Pass Hosted, Preprocessor-Search, Linker-Stream & `cwd` `@response` Tests for `gpucc-driver`.

use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use gpucc_driver::{
    Blake3Hasher128, CliError, DaemonCliOptions, DriverEnv, DriverParseOutcome, DriverPersona,
    IncludeTier, LanguageStandard, LinkIcfMode, LinkSymbolicMode, NvccPhase, OrderedDriverItem,
    SourceInputKind, TargetArch, expand_response_args_in_cwd, hash128_bytes, hash128_domain,
    join_cwd_preserving_curdir, parse_argv, parse_cli, parse_driver_command_with_env_and_cwd,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "gpucc-driver-unified-{tag}-{}-{seq}",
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

#[test]
fn host_drivers_reject_foreign_compiler_probes() {
    let reject = |flags: &[&str]| {
        for driver in ["gcc", "g++", "clang", "clang++", "gpucc-ng"] {
            let argv = [&[driver][..], flags, &["-c", "probe.c", "-o", "probe.o"]].concat();
            assert_eq!(
                parse_argv(&sv(&argv)).unwrap_err(),
                CliError::UnrecognizedOption {
                    option: flags[0].to_string(),
                },
                "{argv:?}"
            );
        }
    };

    // Reject the flag itself, before a separate diagnostic number can become a linker input.
    for (action, code) in [
        ("error", "10006"),
        ("error", "10148"),
        ("disable", "269"),
        ("disable", "1478"),
        ("warning", "42"),
        ("remark", "1"),
        ("once", "2"),
        ("enable", "3"),
        ("suppress", "181"),
    ] {
        for prefix in ["-diag-", "-diag_", "--diag-", "--diag_"] {
            let flag = format!("{prefix}{action}");
            reject(&[&flag, code]);
            reject(&[&format!("{flag}={code}")]);
        }
    }
    for flag in [
        "-wd181,381",
        "-we123",
        "-ww4,5,6",
        "-wr7",
        "-qopenmp",
        "-qno-openmp",
        "-ipo",
        "-no-ipo",
        "-intel-extensions",
        "-no-intel-extensions",
        "-Minform=warn",
        "-Minfo",
        "-Minfo=all",
        "-silent",
        "-noswitcherror",
        "-qhalt=e",
        "-qflag=w:w",
        "-errwarn=%all",
        "-errtags=yes",
    ] {
        reject(&[flag]);
    }
}

#[test]
fn host_warning_options_and_foreign_flag_near_misses_are_untouched() {
    for driver in ["gcc", "g++", "clang", "clang++"] {
        for flag in [
            "-Wall",
            "-Werror",
            "-Wextra",
            "-Wwrite-strings",
            "-fopenmp",
            "-wd",
            "-we1x",
            "-ww=1",
            "-wr1,a",
            "-wd１２",
            "-diag-errors",
            "--diag_warn_again=42",
            "-qhalt",
        ] {
            parse_argv(&sv(&[driver, flag, "-c", "probe.c", "-o", "probe.o"]))
                .unwrap_or_else(|e| panic!("{driver} {flag}: {e}"));
        }
    }
}

#[test]
fn nvcc_diagnostic_numbers_are_not_positional_inputs() {
    let cmd = parse_argv(&sv(&[
        "nvcc",
        "--forward-unknown-to-host-compiler",
        "-qopenmp",
        "--diag-suppress",
        "177",
        "-diag-error",
        "42",
        "--diag-warn",
        "123",
        "-Xcudafe",
        "--diag_suppress=181",
        "-c",
        "kernel.cu",
        "-o",
        "kernel.o",
    ]))
    .unwrap();
    assert_eq!(cmd.inputs, [PathBuf::from("kernel.cu")]);
    assert_eq!(cmd.cudafe_args, ["--diag_suppress=181"]);
    assert_eq!(cmd.host_compiler_args, ["-qopenmp"]);
}

#[test]
fn non_link_phases_reject_one_output_for_multiple_files() {
    for argv in [
        ["gcc", "-c", "a.c", "b.c", "-o", "out.o"],
        ["gcc", "-S", "a.c", "b.c", "-o", "out.s"],
        ["gcc", "-E", "a.c", "b.c", "-o", "out.i"],
        ["gcc", "-E", "a.c", "b.c", "-o", "-"],
        ["gcc", "-c", "bogus_arg", "a.c", "-o", "out.o"],
        ["clang++", "-c", "-o", "out.o", "a.cpp", "b.o"],
        ["g++", "-c", "-oout.o", "--", "a.o", "b.o"],
        ["nvcc", "-dc", "a.cu", "b.cu", "-o", "out.o"],
    ] {
        let err = parse_argv(&sv(&argv)).unwrap_err();
        assert_eq!(
            err,
            CliError::CannotSpecifyOutputWithMultipleFiles,
            "{argv:?}"
        );
        assert_eq!(
            err.to_string(),
            "cannot specify '-o' with '-c', '-S' or '-E' with multiple files",
            "{argv:?}"
        );
    }
}

#[test]
fn multiple_files_without_a_shared_output_or_when_linking_are_valid() {
    for argv in [
        &["gcc", "-c", "a.c", "b.c"][..],
        &["gcc", "a.c", "b.c", "-o", "app"],
        &["nvcc", "-dlink", "a.o", "b.o", "-o", "link.o"],
        &["nvcc", "-c", "__cmake_determine_cuda", "k.cu", "-o", "k.o"],
        &[
            "gcc",
            "-c",
            "a.c",
            "--start-group",
            "-lfoo",
            "--end-group",
            "-Tfoo.ld",
            "-o",
            "a.o",
        ],
    ] {
        parse_argv(&sv(argv)).unwrap_or_else(|e| panic!("{argv:?}: {e}"));
    }
}

#[test]
fn positional_linker_stream_ordering_wl_buffering_and_push_pop_state() {
    let cmd = parse_argv(&sv(&[
        "gcc",
        "-shared",
        "-fPIC",
        "-fno-pie",
        "-B/nix/store/glibc/lib",
        "-B",
        "/nix/store/gcc/lib",
        "-L/lib/a",
        "-L",
        "/lib/b",
        "-Wl,-rpath",
        "-Wl,/nix/store/rpath1",
        "-Xlinker",
        "-rpath",
        "-Xlinker",
        "/nix/store/rpath2",
        "first.c",
        "-leager_before",
        "-Wl,--push-state,--as-needed,--whole-archive",
        "archive_in.a",
        "-lscoped_lib",
        "-Wl,--pop-state",
        "-Wl,-Bstatic",
        "-lstatic_only",
        "-Wl,-Bdynamic,-Bsymbolic-functions,-soname,libdemo.so.2,-z,now,--build-id=fast,--icf=all,--no-gc-sections",
        "tail.o",
        "-leager_after",
        "-o",
        "libdemo.so",
    ]))
    .expect("parse unified hosted linker CLI");

    assert!(cmd.hosted.shared);
    // `-fno-pie` after `-fPIC` must NOT clobber `pic_override == Some(true)`!
    assert_eq!(cmd.hosted.pic_override, Some(true));
    assert_eq!(cmd.hosted.pie_override, Some(false));
    assert_eq!(
        cmd.hosted.b_dirs,
        vec![
            PathBuf::from("/nix/store/glibc/lib"),
            PathBuf::from("/nix/store/gcc/lib"),
        ]
    );
    assert_eq!(
        cmd.hosted.search_dirs,
        vec![PathBuf::from("/lib/a"), PathBuf::from("/lib/b")]
    );
    assert_eq!(
        cmd.hosted.rpaths,
        vec!["/nix/store/rpath1", "/nix/store/rpath2"]
    );
    assert_eq!(cmd.hosted.soname.as_deref(), Some("libdemo.so.2"));
    assert!(cmd.hosted.bind_now);
    assert_eq!(cmd.hosted.symbolic, LinkSymbolicMode::Functions);
    assert_eq!(cmd.hosted.build_id.as_deref(), Some("fast"));
    assert_eq!(cmd.hosted.icf, LinkIcfMode::All);
    assert!(!cmd.hosted.gc_sections);

    // Exact 7-element left-to-right positional sequence!
    assert_eq!(
        cmd.ordered_items,
        vec![
            OrderedDriverItem::Source {
                path: PathBuf::from("first.c"),
                kind: SourceInputKind::C,
                explicit_lang: None,
            },
            OrderedDriverItem::Library {
                spec: "eager_before".to_string(),
                as_needed: Some(false),
                allow_shared: true,
                whole_archive: false,
            },
            OrderedDriverItem::ExternalObject {
                path: PathBuf::from("archive_in.a"),
                as_needed: Some(true),
                whole_archive: true,
            },
            OrderedDriverItem::Library {
                spec: "scoped_lib".to_string(),
                as_needed: Some(true),
                allow_shared: true,
                whole_archive: true,
            },
            OrderedDriverItem::Library {
                spec: "static_only".to_string(),
                as_needed: Some(false),
                allow_shared: false,
                whole_archive: false,
            },
            OrderedDriverItem::ExternalObject {
                path: PathBuf::from("tail.o"),
                as_needed: Some(false),
                whole_archive: false,
            },
            OrderedDriverItem::Library {
                spec: "eager_after".to_string(),
                as_needed: Some(false),
                allow_shared: true,
                whole_archive: false,
            },
        ]
    );
}

#[test]
fn positional_x_language_stdin_rules_and_double_dash_literals() {
    let cmd = parse_argv(&sv(&[
        "gcc",
        "-xc++",
        "as_cxx.c",
        "-x",
        "assembler-with-cpp",
        "as_asm.ext",
        "-x",
        "none",
        "plain.c",
        "--",
        "-literal_dash.c",
    ]))
    .expect("parse positional -x languages");

    assert_eq!(cmd.explicit_language, None);
    assert_eq!(
        cmd.ordered_items,
        vec![
            OrderedDriverItem::Source {
                path: PathBuf::from("as_cxx.c"),
                kind: SourceInputKind::Cxx,
                explicit_lang: Some("c++".to_string()),
            },
            OrderedDriverItem::Source {
                path: PathBuf::from("as_asm.ext"),
                kind: SourceInputKind::AsmWithCpp,
                explicit_lang: Some("assembler-with-cpp".to_string()),
            },
            OrderedDriverItem::Source {
                path: PathBuf::from("plain.c"),
                kind: SourceInputKind::C,
                explicit_lang: None,
            },
            OrderedDriverItem::Source {
                path: PathBuf::from("-literal_dash.c"),
                kind: SourceInputKind::C,
                explicit_lang: None,
            },
        ]
    );
    assert_eq!(
        cmd.effective_language_standards(),
        vec![LanguageStandard::Gnu23, LanguageStandard::GnuCxx17]
    );

    // Stdin `"-"` rules: valid with `-E` (either order), `-M`, `-MM`, or `-x <lang>`; rejected otherwise!
    for valid_stdin in [
        &["gcc", "-E", "-"][..],
        &["g++", "-", "-E"][..],
        &["gcc", "-MM", "-"][..],
        &["gcc", "-x", "c", "-c", "-"][..],
    ] {
        let ok = parse_argv(&sv(valid_stdin)).expect("valid stdin invocation");
        assert_eq!(ok.inputs, vec![PathBuf::from("-")]);
    }
    for invalid_stdin in [&["gcc", "-c", "-"][..], &["gcc", "-x", "bogus", "-"][..]] {
        let err = parse_argv(&sv(invalid_stdin)).unwrap_err();
        assert_eq!(err, CliError::StdinRequiresPreprocessOrLanguage);
        assert_eq!(
            err.to_string(),
            "-E or -x required when input is from standard input"
        );
    }
}

#[test]
fn cwd_relative_response_and_optf_expansion_plus_nix_env_segment_isolation() {
    let tmp = TempDir::new("cwd_rsp_nix");
    let client_cwd = tmp.path().join("client_sub");
    fs::create_dir_all(client_cwd.join("rsp")).unwrap();

    fs::write(
        client_cwd.join("rsp/leaf.optf"),
        "-include ./pre.h -cxx-isystem/cxx/sys -fvisibility=hidden -ffunction-sections -fdata-sections -fopenmp -pthread\n",
    )
    .unwrap();
    fs::write(
        client_cwd.join("rsp/top.rsp"),
        "-optf rsp/leaf.optf -include=second.h -c ./src/mod.c -o ./out.o\n",
    )
    .unwrap();

    assert_eq!(
        join_cwd_preserving_curdir(&client_cwd, Path::new("./src/mod.c")),
        PathBuf::from(format!("{}/./src/mod.c", client_cwd.display()))
    );

    // Expand relative `@rsp/top.rsp` against `Some(&client_cwd)` WITHOUT mutating process cwd!
    let expanded =
        expand_response_args_in_cwd(&sv(&["@rsp/top.rsp"]), Some(&client_cwd)).unwrap();
    assert!(expanded.contains(&"./src/mod.c".to_string()));

    // Cycle check in explicit `cwd` via symlink!
    let cyc_a = client_cwd.join("rsp/cyc_a.rsp");
    let cyc_sym = client_cwd.join("rsp/cyc_sym.rsp");
    symlink(&cyc_a, &cyc_sym).unwrap();
    fs::write(&cyc_a, "@rsp/cyc_sym.rsp\n").unwrap();
    assert!(matches!(
        expand_response_args_in_cwd(&sv(&["@rsp/cyc_a.rsp"]), Some(&client_cwd)),
        Err(CliError::ResponseFileCycle { .. })
    ));

    // Full unified driver parse with `DriverEnv` (`NIX_CFLAGS_COMPILE*` & `NIX_LDFLAGS*`) + synthetic env round-trip!
    let env = DriverEnv {
        driver_persona: Some("clang++".to_string()),
        nix_cc_wrapper_active: false,
        args_preexpanded: false,
        nix_cflags_compile_before: Some("-isystem /nix/before/inc".to_string()),
        nix_cflags_compile: Some("-DFROM_NIX=\"hello nix\" -idirafter /nix/after/inc".to_string()),
        nix_ldflags_before: Some("-L/nix/before/lib".to_string()),
        nix_ldflags: Some("-rpath /nix/run/lib -lnix_tail".to_string()),
        ptxas: Some("/nix/cuda/bin/ptxas".to_string()),
        ..DriverEnv::default()
    };
    let synth = env.encode_to_synthetic_args();
    let mut wire_argv = vec!["gpucc-ng".to_string()];
    wire_argv.extend(synth);
    wire_argv.push("@rsp/top.rsp".to_string());
    let (clean_argv, decoded_env) = DriverEnv::strip_from_synthetic_args(&wire_argv);
    assert_eq!(decoded_env.as_ref(), Some(&env));

    let DriverParseOutcome::Command(cmd) =
        parse_driver_command_with_env_and_cwd(&clean_argv, &env, Some(&client_cwd))
            .expect("unified parse with DriverEnv and explicit cwd")
    else {
        panic!("expected DriverParseOutcome::Command");
    };

    assert_eq!(cmd.persona, DriverPersona::Clangxx);
    assert_eq!(
        cmd.hosted.pre_includes,
        vec![PathBuf::from("./pre.h"), PathBuf::from("second.h")]
    );
    assert_eq!(cmd.hosted.visibility.as_deref(), Some("hidden"));
    assert!(cmd.hosted.function_sections && cmd.hosted.data_sections);
    assert!(cmd.hosted.fopenmp && cmd.hosted.pthread);
    assert_eq!(
        cmd.hosted.ptxas_bin,
        Some(PathBuf::from("/nix/cuda/bin/ptxas"))
    );
    assert_eq!(cmd.hosted.rpaths, vec!["/nix/run/lib"]);
    assert_eq!(cmd.hosted.search_dirs, vec![PathBuf::from("/nix/before/lib")]);
    assert_eq!(cmd.include_dirs.len(), 3);
    assert_eq!(cmd.include_dirs[0].tier, IncludeTier::Isystem);
    assert_eq!(cmd.include_dirs[1].path, PathBuf::from("/cxx/sys"));
    assert_eq!(cmd.include_dirs[2].tier, IncludeTier::Idirafter);

    // Segment boundary invariant: a trailing 2-arg flag on user CLI MUST fail with MissingFlagValue
    // and NEVER swallow the first token of `NIX_CFLAGS_COMPILE`!
    for dangling in ["-L", "-l", "-o", "-I", "-B", "-include", "-Xlinker", "--param"] {
        let err = parse_driver_command_with_env_and_cwd(
            &sv(&["gcc", "-c", "tu.c", dangling]),
            &env,
            Some(&client_cwd),
        )
        .unwrap_err();
        assert_eq!(
            err,
            CliError::MissingFlagValue {
                flag: dangling.to_string(),
            }
        );
    }
}

#[test]
fn cuda_host_device_only_subcommands_queries_and_blake3_digests() {
    let host_only = parse_cli(&sv(&["--cuda-host-only", "-c", "k.cu"])).unwrap();
    let dev_only = parse_cli(&sv(&["--cuda-device-only", "-S", "k.cu"])).unwrap();
    assert!(host_only.cuda_host_only && !host_only.cuda_device_only);
    assert!(dev_only.cuda_device_only && !dev_only.cuda_host_only);
    assert_ne!(host_only.abi_flags_digest(), dev_only.abi_flags_digest());

    // In full driver mode, `--cuda-device-only -S` switches target to `Nvptx64` (`NvccPhase::Ptx`).
    let DriverParseOutcome::Command(dev_cmd) = parse_driver_command_with_env_and_cwd(
        &sv(&["clang++", "--cuda-device-only", "--cuda-gpu-arch=sm_90", "-S", "k.cu"]),
        &DriverEnv::default(),
        None,
    )
    .unwrap()
    else {
        panic!("expected Command");
    };
    assert_eq!(dev_cmd.target, TargetArch::Nvptx64);
    assert_eq!(dev_cmd.nvcc_phase, NvccPhase::Ptx);

    // Daemon subcommands & `expand-response-params` early outcomes.
    assert_eq!(
        parse_driver_command_with_env_and_cwd(
            &sv(&[
                "gpucc-ng",
                "--daemon",
                "--daemon-sock=/tmp/u.sock",
                "--daemon-window-ms=5",
                "--daemon-max-batch=16",
            ]),
            &DriverEnv::default(),
            None,
        )
        .unwrap(),
        DriverParseOutcome::RunDaemon(DaemonCliOptions {
            socket_path: Some(PathBuf::from("/tmp/u.sock")),
            window_ms: Some(5),
            max_batch: Some(16),
        })
    );
    assert!(
        parse_driver_command_with_env_and_cwd(
            &sv(&["gpucc-ng", "--daemon", "--daemon-stop"]),
            &DriverEnv::default(),
            None,
        )
        .is_err()
    );
    assert_eq!(
        parse_driver_command_with_env_and_cwd(
            &sv(&["/nix/store/x/bin/.expand-response-params-wrapped", "-O2", "a.c"]),
            &DriverEnv::default(),
            None,
        )
        .unwrap(),
        DriverParseOutcome::ExpandResponseParams(sv(&["-O2", "a.c"]))
    );

    // SIMD `blake3` 128-bit content & domain-separated digest invariants.
    let d1 = hash128_bytes(b"int main(void) { return 0; }\n");
    let d2 = hash128_bytes(b"int main(void) { return 1; }\n");
    assert_ne!(d1, d2);
    assert_ne!(
        hash128_domain(b"domain.a", b"payload"),
        hash128_domain(b"domain.b", b"payload")
    );
    let mut streaming = Blake3Hasher128::new();
    streaming.update(b"int main(void) ");
    streaming.update(b"{ return 0; }\n");
    assert_eq!(streaming.finalize(), d1);
}

#[test]
fn init_and_fini_flags_across_wl_xlinker_nix_ldflags_and_top_level() {
    // 1. Standard libnuma `-Wl,-init,numa_init -Wl,-fini,numa_fini`.
    let DriverParseOutcome::Command(cmd) = parse_driver_command_with_env_and_cwd(
        &sv(&[
            "gcc",
            "-shared",
            "-fPIC",
            "libnuma.o",
            "-Wl,-init,numa_init",
            "-Wl,-fini,numa_fini",
            "-o",
            "libnuma.so",
        ]),
        &DriverEnv::default(),
        None,
    )
    .unwrap()
    else {
        panic!("expected Command");
    };
    assert_eq!(cmd.hosted.init_symbol.as_deref(), Some("numa_init"));
    assert_eq!(cmd.hosted.fini_symbol.as_deref(), Some("numa_fini"));

    // 2. `$NIX_LDFLAGS_BEFORE` / `$NIX_LDFLAGS`, `-Xlinker`, `=`, and `--init` / `--fini`
    //    with last-flag-wins semantics.
    let env = DriverEnv {
        nix_ldflags_before: Some("-init before_init --fini=before_fini".to_string()),
        nix_ldflags: Some("--init=nix_tail_init".to_string()),
        ..DriverEnv::default()
    };
    let DriverParseOutcome::Command(cmd2) = parse_driver_command_with_env_and_cwd(
        &sv(&[
            "gcc",
            "-shared",
            "a.o",
            "-Wl,-init=cli_init",
            "-Xlinker",
            "-fini",
            "-Xlinker",
            "cli_fini",
        ]),
        &env,
        None,
    )
    .unwrap()
    else {
        panic!("expected Command");
    };
    // `$NIX_LDFLAGS` runs after user CLI, so `nix_tail_init` overrides `cli_init`, while `cli_fini`
    // overrides `$NIX_LDFLAGS_BEFORE`'s `before_fini`.
    assert_eq!(cmd2.hosted.init_symbol.as_deref(), Some("nix_tail_init"));
    assert_eq!(cmd2.hosted.fini_symbol.as_deref(), Some("cli_fini"));

    // 3. Direct top-level `-init` / `--init` / `-fini` / `--fini`.
    let DriverParseOutcome::Command(cmd3) = parse_driver_command_with_env_and_cwd(
        &sv(&[
            "gpucc-ng",
            "-shared",
            "a.o",
            "-init",
            "first_init",
            "--init=final_init",
            "-fini=first_fini",
            "--fini",
            "final_fini",
        ]),
        &DriverEnv::default(),
        None,
    )
    .unwrap()
    else {
        panic!("expected Command");
    };
    assert_eq!(cmd3.hosted.init_symbol.as_deref(), Some("final_init"));
    assert_eq!(cmd3.hosted.fini_symbol.as_deref(), Some("final_fini"));

    // 4. `nvcc` / `gpucc-ng` `-Xlinker` & `--linker-options` separate-token `-init` / `-fini`
    //    (`pending_linker_flag_awaits_value` regression check).
    let DriverParseOutcome::Command(cmd_nvcc) = parse_driver_command_with_env_and_cwd(
        &sv(&[
            "nvcc",
            "-shared",
            "a.o",
            "-Xlinker",
            "-init",
            "-Xlinker",
            "nvcc_custom_init",
            "--linker-options",
            "--fini",
            "--linker-options",
            "nvcc_custom_fini",
        ]),
        &DriverEnv::default(),
        None,
    )
    .unwrap()
    else {
        panic!("expected Command");
    };
    assert_eq!(cmd_nvcc.hosted.init_symbol.as_deref(), Some("nvcc_custom_init"));
    assert_eq!(cmd_nvcc.hosted.fini_symbol.as_deref(), Some("nvcc_custom_fini"));

    // 5. Missing or empty values fail cleanly with `MissingFlagValue`.
    for bad in [
        &["gcc", "-shared", "a.o", "-Wl,-init"][..],
        &["gcc", "-shared", "a.o", "-Wl,-init="],
        &["gcc", "-shared", "a.o", "-fini"],
        &["gcc", "-shared", "a.o", "--fini="],
    ] {
        assert!(matches!(
            parse_driver_command_with_env_and_cwd(&sv(bad), &DriverEnv::default(), None),
            Err(CliError::MissingFlagValue { .. })
        ));
    }
}
