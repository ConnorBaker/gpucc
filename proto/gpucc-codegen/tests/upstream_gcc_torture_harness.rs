//! Native AArch64 gcc.c-torture differential tests. Run the full scoreboards with
//! `cargo test --release -p gpucc-codegen --test upstream_gcc_torture_harness -- --ignored --nocapture`.
//! This tests one hosted GNU C11 configuration, not DejaGnu's target/optimization matrix.
//! Stock GCC determines applicability **even for gpucc successes**; only its linker
//! driver (CRT, libc and libm) is used with the object produced by gpucc.
//! Set `GPUCC_TORTURE_VERBOSE=1` for per-case outcomes. Limit parallelism with
//! `RAYON_NUM_THREADS` on smaller hosts. The live tests require `gcc` and GNU
//! `timeout` on PATH; the full boards also use `prlimit` for resource stressors.

mod common;

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io;
use std::os::unix::fs::DirBuilderExt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};

use gpucc_algebra::SequentialBackend;
use gpucc_codegen::host_inline_asm::{
    apply_asm_symbol_renames, lower_tu_host_asm_module, prune_unreferenced_host_externs,
};
use gpucc_codegen::{EmitOptions, emit_target_artifact_with_asm_and_backend};
use gpucc_fe::{Language, NormalizeOptions, compile_pipeline_for_target, normalize_token_stream};
use gpucc_ir::TargetArch;
use gpucc_preproc::{LangMode, PreprocConfig, PreprocTarget, Preprocessor};
use object::{Architecture, Object, ObjectKind};
use rayon::prelude::*;

const CORPUS: &str = "/home/connorbaker/Packages/gcc/gcc/testsuite/gcc.c-torture";
const TARGET: TargetArch = TargetArch::AArch64;
const CHILD_SOURCE: &str = "GPUCC_TORTURE_ISOLATED_SOURCE";

// Share one pool across both ignored tests. Parallelize across TUs, not within
// each small TU. Some torture inputs have very deeply nested expressions.
static POOL: LazyLock<rayon::ThreadPool> = LazyLock::new(|| {
    rayon::ThreadPoolBuilder::new()
        .stack_size(32 << 20)
        .build()
        .unwrap()
});

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> io::Result<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(format!("/tmp/gpucc-torture-{}-{id}", std::process::id()));
        fs::DirBuilder::new().mode(0o700).create(&dir)?;
        Ok(Self(dir))
    }

    fn command(&self, program: &str) -> Command {
        let mut cmd = Command::new(program);
        cmd.current_dir(&self.0)
            .env_clear()
            .env("PATH", env::var_os("PATH").unwrap())
            .env("TMPDIR", &self.0)
            .env("HOME", &self.0)
            .env("LC_ALL", "C")
            .stdin(Stdio::null());
        cmd
    }

    fn execute(&self, binary: &str) -> io::Result<ExitStatus> {
        self.command("timeout")
            .args(["-k", "1s", "2s", binary])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).expect("clean gcc.c-torture scratch directory");
    }
}

fn hosted_preprocessor() -> io::Result<Preprocessor> {
    let output = Scratch::new()?
        .command("gcc")
        .args(["-E", "-Wp,-v", "-xc", "/dev/null"])
        .output()?;
    let search = String::from_utf8_lossy(&output.stderr);
    let mut cfg = PreprocConfig::new(PreprocTarget::AArch64Linux, LangMode::C11);
    // As in hosted gpucc-ng, PreprocConfig inserts BUILTIN_RESOURCE_DIR before
    // these builtin system paths. Do not mix Nix GCC and FHS glibc headers.
    cfg.builtin_system_dirs = search
        .lines()
        .skip_while(|line| !line.starts_with("#include <...> search starts here:"))
        .skip(1)
        .take_while(|line| line.starts_with(' '))
        .map(|line| PathBuf::from(line.trim()))
        .collect();
    assert!(
        output.status.success() && !cfg.builtin_system_dirs.is_empty(),
        "gcc include probe failed: {search}"
    );
    Ok(Preprocessor::with_new_cache(cfg))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Stage {
    Preproc,
    Frontend,
    Codegen,
    Link,
    Runtime,
}

#[derive(Debug)]
enum Outcome {
    NotApplicable,
    Pass,
    Fail(Stage, String),
}

// A compiler panic in one TU should not erase the rest of the scoreboard.
fn stage<T>(at: Stage, f: impl FnOnce() -> Result<T, String>) -> Result<T, (Stage, String)> {
    if env::var_os(CHILD_SOURCE).is_some() {
        // Preserve the last stage across an abort, stack overflow, or timeout.
        eprintln!("stage={at:?}");
    }
    catch_unwind(AssertUnwindSafe(f))
        .unwrap_or_else(|panic| {
            let msg = panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| panic.downcast_ref::<&str>().copied())
                .unwrap_or("unknown");
            Err(format!("panic: {msg}"))
        })
        .map_err(|msg| (at, msg))
}

fn compile(pp: &Preprocessor, path: &Path) -> Result<Vec<u8>, (Stage, String)> {
    let tokens = stage(Stage::Preproc, || {
        pp.preprocess_tokens_file(path).map_err(|e| e.to_string())
    })?;
    let opts = NormalizeOptions {
        language: Language::C,
        target: TARGET,
    };
    let label = opts.ir_filename(path);
    let (mut pipe, norm) = stage(Stage::Frontend, || {
        let norm = normalize_token_stream(&tokens, opts)?;
        let pipe =
            compile_pipeline_for_target(&[(&label, &norm.source)], TARGET, &SequentialBackend)?;
        Ok((pipe.into_mir_pipeline(), norm))
    })?;
    stage(Stage::Codegen, || {
        let host = &mut pipe.split.host;
        let asm = lower_tu_host_asm_module(host, &norm.top_level_asms, TARGET, &label)?;
        apply_asm_symbol_renames(host, &norm.asm_symbol_renames, &norm.cxx_asm_symbol_renames)?;
        prune_unreferenced_host_externs(host);
        let bytes = emit_target_artifact_with_asm_and_backend(
            &pipe,
            TARGET,
            &EmitOptions::default(),
            asm.as_ref(),
            &SequentialBackend,
        )?;
        let obj = object::File::parse(&*bytes).map_err(|e| e.to_string())?;
        if obj.format() != object::BinaryFormat::Elf
            || !obj.is_64()
            || !obj.is_little_endian()
            || obj.kind() != ObjectKind::Relocatable
            || obj.architecture() != Architecture::Aarch64
        {
            return Err("invalid AArch64 ELF64 object".into());
        }
        Ok(bytes)
    })
}

// These stressors have exhausted the host allocator/stack, or failed to
// terminate. catch_unwind cannot contain those failures. Re-exec only these TUs
// in a bounded copy of this test. They use exactly the same in-process Rust
// compiler and count against gpucc, not as skipped or expected failures.
fn needs_isolation(path: &Path) -> bool {
    matches!(
        path.file_name().unwrap().to_str().unwrap(),
        "20001226-1.c"
            | "20010518-2.c"
            | "20050622-1.c"
            | "limits-caselabels.c"
            | "limits-externdecl.c"
            | "limits-fndefn.c"
            | "pr110271.c"
            | "pr125039.c"
            | "pr20621-1.c"
            | "pr28982b.c"
    )
}

fn isolated_child(path: &Path) -> io::Result<()> {
    assert!(needs_isolation(path));
    assert!(
        env::current_dir()?
            .to_string_lossy()
            .starts_with("/tmp/gpucc-torture-")
    );
    let pp = hosted_preprocessor()?;
    match compile(&pp, path) {
        Ok(bytes) => fs::write("gpucc.o", bytes),
        Err((_, msg)) => fs::write("error", msg),
    }
}

fn isolated_compile(dir: &Scratch, path: &Path) -> io::Result<Outcome> {
    let out = dir
        .command("timeout")
        .args([
            "-k",
            "1s",
            "10s",
            "prlimit",
            "--core=0",
            "--as=2147483648",
            "--",
        ])
        .arg(env::current_exe()?)
        .args([
            "--ignored",
            "--exact",
            "full_gcc_c_torture_compile_scoreboard",
            "--nocapture",
        ])
        .env(CHILD_SOURCE, path)
        .env("RAYON_NUM_THREADS", "1")
        .env("RUST_MIN_STACK", "67108864")
        .output()?;
    let stderr = String::from_utf8_lossy(&out.stderr);
    let at = if stderr.contains("stage=Codegen") {
        Stage::Codegen
    } else if stderr.contains("stage=Frontend") {
        Stage::Frontend
    } else if stderr.contains("stage=Preproc") {
        Stage::Preproc
    } else {
        return Err(io::Error::other(format!(
            "compiler worker did not start: {stderr}"
        )));
    };
    if out.status.success() {
        if dir.0.join("error").is_file() {
            return Ok(Outcome::Fail(at, fs::read_to_string(dir.0.join("error"))?));
        }
        assert!(
            dir.0.join("gpucc.o").is_file(),
            "compiler worker produced no object"
        );
        return Ok(Outcome::Pass);
    }
    let msg = if out.status.code() == Some(124) {
        "compiler timeout (10s)".into()
    } else if stderr.contains("memory allocation of") {
        "compiler allocation failed (2 GiB limit)".into()
    } else if stderr.contains("stack overflow") {
        "compiler stack overflow (64 MiB stack)".into()
    } else {
        format!("compiler worker: {}", out.status)
    };
    Ok(Outcome::Fail(at, msg))
}

fn run_case(pp: &Preprocessor, path: &Path, execute: bool) -> io::Result<Outcome> {
    let dir = Scratch::new()?;
    let mut gcc = dir.command("gcc");
    gcc.args(["-w", "-std=gnu11", "-fno-pie"]).arg(path);
    if execute {
        gcc.args(["-no-pie", "-lm", "-o", "reference"]);
    } else {
        gcc.args(["-c", "-o", "reference.o"]);
    }
    if !gcc.output()?.status.success() || (execute && !dir.execute("./reference")?.success()) {
        return Ok(Outcome::NotApplicable);
    }
    if needs_isolation(path) {
        let result = isolated_compile(&dir, path)?;
        if !execute || !matches!(result, Outcome::Pass) {
            return Ok(result);
        }
    } else {
        match compile(pp, path) {
            Err((at, msg)) => return Ok(Outcome::Fail(at, msg)),
            Ok(bytes) if execute => fs::write(dir.0.join("gpucc.o"), bytes)?,
            Ok(_) => return Ok(Outcome::Pass),
        }
    }
    let link = dir
        .command("gcc")
        .args(["-no-pie", "gpucc.o", "-lm", "-o", "gpucc"])
        .output()?;
    if !link.status.success() {
        return Ok(Outcome::Fail(
            Stage::Link,
            String::from_utf8_lossy(&link.stderr).into_owned(),
        ));
    }
    let status = dir.execute("./gpucc")?;
    Ok(if status.success() {
        Outcome::Pass
    } else if status.code() == Some(124) {
        Outcome::Fail(Stage::Runtime, "timeout (2s)".into())
    } else {
        Outcome::Fail(Stage::Runtime, status.to_string())
    })
}

// Group incidental TU-specific names, preserving meaningful identifiers
// such as missing builtins, vector widths, and inline assembly constraints.
fn signature(stage: Stage, msg: &str) -> String {
    let mut line = msg.lines().next().unwrap_or(msg);
    if stage == Stage::Link {
        if let Some((_, reason)) = msg.split_once("undefined reference to ") {
            return format!(
                "undefined reference to {}",
                reason.lines().next().unwrap_or("?")
            );
        }
        line = line.split_once(": ").map_or(line, |(_, rest)| rest);
    } else if stage == Stage::Preproc {
        line = line.split_once(": ").map_or(line, |(_, rest)| rest);
    } else if line.starts_with("expected `{` or `;` after `") {
        return "expected `{` or `;` after function declarator".into();
    } else if line.starts_with("initializer element `")
        && line.ends_with(" is not a constant expression")
    {
        return "initializer element is not a constant expression".into();
    } else if line.contains("128-bit integer arithmetic is not implemented") {
        return "128-bit integer arithmetic is not implemented".into();
    } else if line.starts_with("unsupported host inline `asm`") {
        line = line.split(" in `").next().unwrap();
    }
    line.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(110)
        .collect()
}

fn report(suite: &str, cases: &[(String, Outcome)], smoke: bool) {
    // libtest can run both full boards simultaneously, including verbose output.
    static REPORT: Mutex<()> = Mutex::new(());
    let _guard = REPORT.lock().unwrap();
    let mut passed = 0;
    let mut skipped = 0;
    let mut counts = BTreeMap::new();
    let mut errors = BTreeMap::new();
    let verbose = env::var_os("GPUCC_TORTURE_VERBOSE").is_some();
    for (name, result) in cases {
        match result {
            Outcome::Pass => passed += 1,
            Outcome::NotApplicable => skipped += 1,
            Outcome::Fail(stage, msg) => {
                *counts.entry(*stage).or_insert(0) += 1;
                errors
                    .entry((*stage, signature(*stage, msg)))
                    .or_insert_with(Vec::new)
                    .push(name);
            }
        }
        if verbose || (smoke && !matches!(result, Outcome::Pass)) {
            eprintln!("{suite}/{name}: {result:?}");
        }
    }
    let applicable = cases.len() - skipped;
    assert!(applicable != 0, "no stock gcc successes in {suite}");
    let mut ranked: Vec<_> = errors.into_iter().collect();
    ranked.sort_by_key(|(_, names)| Reverse(names.len()));
    println!("\n=== gcc.c-torture/{suite} (GNU11, AArch64) ===");
    println!("Total                                      {}", cases.len());
    let excluded = if suite == "compile" {
        "upstream_skip_or_xfail (stock gcc rejects)"
    } else {
        "not_applicable_on_aarch64_gcc"
    };
    println!("{excluded:<43}{skipped}");
    println!("Applicable on AArch64 (passes stock gcc)   {applicable}");
    println!("gpucc Passed                               {passed}");
    println!(
        "Pass Rate (%)                              {:.2}",
        passed as f64 * 100.0 / applicable as f64
    );
    for (stage, label) in [
        (Stage::Preproc, "Preproc Failures"),
        (Stage::Frontend, "Frontend Failures"),
        (Stage::Codegen, "Codegen/Asm Failures"),
        (Stage::Link, "Link Failures"),
        (Stage::Runtime, "Runtime Exit/Signal Failures"),
    ] {
        println!("{label:<43}{}", counts.get(&stage).unwrap_or(&0));
    }
    println!("Top 15 Ranked Error Signatures (count, stage, example)");
    for ((stage, msg), names) in ranked.iter().take(15) {
        println!("{:>5} {stage:?}: {msg} [{}]", names.len(), names[0]);
    }
    if smoke {
        assert_eq!(passed, cases.len(), "curated execute regression");
    }
}

fn run(suite: &str, curated: Option<&[&str]>) -> io::Result<()> {
    if common::pure_sandbox()
        || !cfg!(target_os = "linux")
        || !Path::new(CORPUS).is_dir()
        || common::native_aarch64_gcc().is_none()
        || common::host_tool("timeout").is_none()
    {
        return Ok(());
    }
    if curated.is_none() {
        if let Some(source) = env::var_os(CHILD_SOURCE) {
            return isolated_child(Path::new(&source));
        }
        assert!(
            common::host_tool("prlimit").is_some(),
            "full torture boards require prlimit"
        );
    }
    let root = Path::new(CORPUS).join(suite);
    let mut names = Vec::new();
    if let Some(curated) = curated {
        names.extend(curated.iter().map(|s| s.to_string()));
    } else {
        for entry in fs::read_dir(&root)? {
            let name = entry?.file_name().into_string().unwrap();
            if name.ends_with(".c") {
                names.push(name);
            }
        }
        names.sort();
    }
    let pp = hosted_preprocessor()?;
    let cases = POOL.install(|| {
        names
            .into_par_iter()
            .map(|name| {
                let outcome = run_case(&pp, &root.join(&name), suite == "execute")?;
                Ok((name, outcome))
            })
            .collect::<io::Result<Vec<_>>>()
    })?;
    report(suite, &cases, curated.is_some());
    Ok(())
}

#[test]
fn gcc_c_torture_curated_smoke() -> io::Result<()> {
    run(
        "execute",
        Some(&[
            "20000113-1.c",
            "20000121-1.c",
            "20000205-1.c",
            "20000217-1.c",
            "20000224-1.c",
            "20000225-1.c",
            "20000313-1.c",
            "20000314-1.c",
            "20000314-2.c",
            "20000402-1.c",
            "20000412-1.c",
            "20000412-2.c",
            "20000412-5.c",
            "20000412-6.c",
            "20000419-1.c",
            "20000503-1.c",
            "20000519-2.c",
            "20000523-1.c",
            "20000605-2.c",
            "20000622-1.c",
            "20000706-3.c",
            "20000715-2.c",
            "20000717-2.c",
            "enum-1.c",
            "func-ptr-1.c",
        ]),
    )
}

#[test]
#[ignore = "live upstream gcc.c-torture compile corpus"]
fn full_gcc_c_torture_compile_scoreboard() -> io::Result<()> {
    run("compile", None)
}

#[test]
#[ignore = "live upstream gcc.c-torture execute corpus"]
fn full_gcc_c_torture_execute_scoreboard() -> io::Result<()> {
    run("execute", None)
}
