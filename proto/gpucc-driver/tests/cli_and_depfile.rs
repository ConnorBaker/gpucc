#![forbid(unsafe_code)]

use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use gpucc_driver::cli::{
    CliError, IncludeTier, MacroDirective, MAX_ARGS, TargetArch, expand_response_args,
    parse_cli_with_response_files,
};
use gpucc_driver::depfile::{
    DepInclude, derive_depfile_output_path, escape_makefile_target_mq, format_depfile,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempRspDir(PathBuf);

impl TempRspDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "gpucc-driver-cli-{tag}-{}-{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempRspDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn libiberty_response_quoting_single_quote_backslash_and_dag_reuse() {
    let tmp = TempRspDir::new("quotes");

    // Verify GNU `libiberty` `buildargv` behavior:
    // 1. `\'` inside single quotes yields literal `'` without terminating the single quote!
    // 2. `\"` inside double quotes, `\ ` unquoted space, empty `""` and `''`.
    // 3. Valid DAG diamond (`@shared.rsp` included twice) succeeds under `(dev, ino)` ancestor set.
    // 4. Non-existent `@does_not_exist.rsp` passes through untouched.
    let shared_rsp = tmp.path().join("shared.rsp");
    fs::write(&shared_rsp, "-I/nix/store/inc\\ dir\n").unwrap();

    let main_rsp = tmp.path().join("main.rsp");
    fs::write(
        &main_rsp,
        format!(
            "'single\\'quote' \"double\\\"quote\" '' \"\" @{} @{} @/nonexistent_passthrough_rsp\n",
            shared_rsp.display(),
            shared_rsp.display()
        ),
    )
    .unwrap();

    let expanded =
        expand_response_args(&[format!("@{}", main_rsp.display())]).expect("expand response");
    assert_eq!(
        expanded,
        vec![
            "single'quote".to_string(),
            "double\"quote".to_string(),
            "".to_string(),
            "".to_string(),
            "-I/nix/store/inc dir".to_string(),
            "-I/nix/store/inc dir".to_string(),
            "@/nonexistent_passthrough_rsp".to_string(),
        ]
    );
}

#[test]
fn libiberty_response_detects_direct_mutual_and_symlink_dev_ino_cycles() {
    let tmp = TempRspDir::new("cycles");

    // 1. Direct self-cycle: `self.rsp` -> `@self.rsp`
    let self_rsp = tmp.path().join("self.rsp");
    fs::write(&self_rsp, format!("-O2 @{}", self_rsp.display())).unwrap();
    let err = expand_response_args(&[format!("@{}", self_rsp.display())]).unwrap_err();
    assert!(matches!(err, CliError::ResponseFileCycle { .. }), "{err:?}");

    // 2. Mutual cycle: `a.rsp` -> `@b.rsp` -> `@a.rsp`
    let a_rsp = tmp.path().join("a.rsp");
    let b_rsp = tmp.path().join("b.rsp");
    fs::write(&a_rsp, format!("-DFOO @{}", b_rsp.display())).unwrap();
    fs::write(&b_rsp, format!("-DBAR @{}", a_rsp.display())).unwrap();
    let err2 = expand_response_args(&[format!("@{}", a_rsp.display())]).unwrap_err();
    assert!(
        matches!(err2, CliError::ResponseFileCycle { .. }),
        "{err2:?}"
    );

    // 3. Symlink alias cycle (`orig.rsp` -> `@alias.rsp` where `alias.rsp` symlinks `orig.rsp`):
    //    Caught immediately because Unix `(dev, ino)` matches!
    let orig_rsp = tmp.path().join("orig.rsp");
    let alias_rsp = tmp.path().join("alias.rsp");
    symlink(&orig_rsp, &alias_rsp).expect("create symlink");
    fs::write(&orig_rsp, format!("-Wall @{}", alias_rsp.display())).unwrap();
    let err3 = expand_response_args(&[format!("@{}", orig_rsp.display())]).unwrap_err();
    assert!(
        matches!(err3, CliError::ResponseFileCycle { .. }),
        "{err3:?}"
    );
}

#[test]
fn libiberty_response_enforces_max_args_262144_budget_against_dag_bomb() {
    let tmp = TempRspDir::new("budget");

    // 3-level DAG: 64 * 64 * 65 = 266,240 > MAX_ARGS (262,144) using < 1 KiB on disk!
    let leaf = tmp.path().join("leaf.rsp");
    let mid = tmp.path().join("mid.rsp");
    let root = tmp.path().join("root.rsp");

    let leaf_body = std::iter::repeat_n("-DTOK", 65)
        .collect::<Vec<_>>()
        .join(" ");
    fs::write(&leaf, leaf_body).unwrap();

    let mid_ref = format!("@{}", leaf.display());
    let mid_body = std::iter::repeat_n(mid_ref.as_str(), 64)
        .collect::<Vec<_>>()
        .join(" ");
    fs::write(&mid, mid_body).unwrap();

    let root_ref = format!("@{}", mid.display());
    let root_body = std::iter::repeat_n(root_ref.as_str(), 64)
        .collect::<Vec<_>>()
        .join(" ");
    fs::write(&root, root_body).unwrap();

    let err = expand_response_args(&[format!("@{}", root.display())]).unwrap_err();
    assert_eq!(err, CliError::TooManyArguments { limit: MAX_ARGS });
}

#[test]
fn gcc_1277_depfile_escaping_path_derivation_and_mmd_mq_mp_formatting() {
    // 1. Exact `escape_makefile_target_mq` checks (`$`, `#`, spaces, and `\` before spaces).
    assert_eq!(
        escape_makefile_target_mq("build dir/$ORIGIN/a#1.o"),
        "build\\ dir/$$ORIGIN/a\\#1.o"
    );
    assert_eq!(
        escape_makefile_target_mq(r"win\ path/foo.o"),
        r"win\\\ path/foo.o"
    );

    // 2. End-to-end CLI parse + GCC `gcc.cc:1277` `.d` path derivation + `-MMD -MQ -MP`.
    let args: Vec<String> = [
        "--target=aarch64",
        "-c",
        "src/kernels/attn$1.cu",
        "-o",
        "build/cuda/sub/attn$1.o",
        "-MMD",
        "-MP",
        "-MQ",
        "build/cuda/sub/attn$1.o",
        "-MT",
        "raw_phony_alias",
    ]
    .into_iter()
    .map(String::from)
    .collect();

    let parsed = parse_cli_with_response_files(&args).expect("parse depfile CLI");
    assert_eq!(parsed.target, TargetArch::AArch64);

    let derived_d = derive_depfile_output_path(
        &parsed.depfile,
        &parsed.inputs[0],
        parsed.output.as_deref(),
    )
    .expect("derived .d path");
    assert_eq!(derived_d, PathBuf::from("build/cuda/sub/attn$1.d"));

    let includes = vec![
        DepInclude {
            path: "include/my header#1.cuh".to_string(),
            is_system: false,
        },
        DepInclude {
            path: "/nix/store/cuda/include/cuda_runtime.h".to_string(),
            is_system: true, // Excluded by `-MMD`!
        },
        DepInclude {
            path: "include/$cfg.h".to_string(),
            is_system: false,
        },
    ];

    let rendered = format_depfile(
        &parsed.depfile,
        &parsed.inputs[0],
        parsed.output.as_deref(),
        &includes,
    );

    // `-MQ` target is escaped (`$$1`), `-MT` target is literal (`raw_phony_alias`),
    // system header `cuda_runtime.h` is excluded by `-MMD`, and `-MP` emits phony rules ONLY for
    // the two user headers (never for primary source `src/kernels/attn$$1.cu`)!
    assert!(
        rendered.starts_with("build/cuda/sub/attn$$1.o raw_phony_alias:"),
        "{rendered}"
    );
    assert!(rendered.contains("src/kernels/attn$$1.cu"), "{rendered}");
    assert!(rendered.contains("include/my\\ header\\#1.cuh"), "{rendered}");
    assert!(rendered.contains("include/$$cfg.h"), "{rendered}");
    assert!(!rendered.contains("cuda_runtime.h"), "{rendered}");
    assert!(
        rendered.contains("\ninclude/my\\ header\\#1.cuh:\n"),
        "{rendered}"
    );
    assert!(rendered.contains("\ninclude/$$cfg.h:\n"), "{rendered}");
    assert!(
        !rendered.contains("\nsrc/kernels/attn$$1.cu:\n"),
        "primary TU must not have a phony -MP rule: {rendered}"
    );
}

#[test]
fn unified_multi_target_clang_nvcc_cli_parser_covers_all_required_flags() {
    let args: Vec<String> = [
        "--target=nvptx64",
        "-c",
        "gemm.cu",
        "-o",
        "gemm.o",
        "-I",
        "inc/user",
        "-isystem",
        "/nix/store/libstdcxx/include",
        "-idirafter",
        "/nix/store/glibc/include",
        "-DFOO=42",
        "-DBAR",
        "-UBAZ",
        "--freestanding",
        "-rdc=true",
        "-gencode",
        "arch=compute_90,code=sm_90",
        "-gencode=arch=compute_120,code=[sm_120a,compute_120a]",
        "--expt-extended-lambda",
        "--expt-relaxed-constexpr",
        "-Xcompiler",
        "-fPIC,-mavx512f,-fopenmp",
        "--daemon",
        "--socket=/tmp/gpucc_test.sock",
    ]
    .into_iter()
    .map(String::from)
    .collect();

    let cmd = parse_cli_with_response_files(&args).expect("parse unified NVCC/Clang CLI");
    assert_eq!(cmd.target, TargetArch::Nvptx64);
    assert!(cmd.compile_only);
    assert_eq!(cmd.output, Some(PathBuf::from("gemm.o")));
    assert_eq!(cmd.inputs, vec![PathBuf::from("gemm.cu")]);

    assert_eq!(cmd.include_dirs.len(), 3);
    assert_eq!(cmd.include_dirs[0].tier, IncludeTier::Include);
    assert_eq!(cmd.include_dirs[1].tier, IncludeTier::Isystem);
    assert_eq!(cmd.include_dirs[2].tier, IncludeTier::Idirafter);

    assert_eq!(
        cmd.macros,
        vec![
            MacroDirective::Define {
                name: "FOO".to_string(),
                value: "42".to_string(),
            },
            MacroDirective::Define {
                name: "BAR".to_string(),
                value: "1".to_string(),
            },
            MacroDirective::Undef {
                name: "BAZ".to_string(),
            },
        ]
    );

    assert!(cmd.freestanding);
    assert!(cmd.gpu_rdc);
    assert!(cmd.expt_extended_lambda);
    assert!(cmd.expt_relaxed_constexpr);

    assert_eq!(cmd.gencode_specs.len(), 3);
    assert_eq!(cmd.gencode_specs[0].sm_number, 90);
    assert!(cmd.gencode_specs[0].emit_cubin && !cmd.gencode_specs[0].emit_ptx);
    assert_eq!(cmd.gencode_specs[1].sm_number, 120);
    assert!(cmd.gencode_specs[1].arch_accelerated && cmd.gencode_specs[1].emit_cubin);
    assert_eq!(cmd.gencode_specs[2].sm_number, 120);
    assert!(cmd.gencode_specs[2].arch_accelerated && cmd.gencode_specs[2].emit_ptx);

    assert_eq!(
        cmd.host_compiler_args,
        vec!["-fPIC", "-mavx512f", "-fopenmp"]
    );
    assert!(cmd.codegen_abi_flags.contains(&"-mavx512f".to_string()));
    assert!(cmd.daemon_mode);
    assert_eq!(cmd.socket_path, Some(PathBuf::from("/tmp/gpucc_test.sock")));

    // Verify all 4 required `--target` values parse cleanly.
    for (raw, expected) in [
        ("--target=aarch64", TargetArch::AArch64),
        ("--target=x86_64", TargetArch::X86_64),
        ("--target=nvptx64", TargetArch::Nvptx64),
        ("--target=spirv64", TargetArch::Spirv64),
    ] {
        let p = parse_cli_with_response_files(&[raw.to_string()]).unwrap();
        assert_eq!(p.target, expected);
    }
}
