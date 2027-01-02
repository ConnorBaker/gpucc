//! Differential C++ test support: compile a fixture with `gpucc-ir` (optionally through
//! `gpucc-preproc` and the toolchain's real libstdc++ headers), link it with that toolchain's
//! `g++`, run it, and compare stdout + exit status against the same source built by `g++ -O2`.
//!
//! Two live toolchains are probed, each independently optional:
//! - the host `g++` (`PATH`), running natively;
//! - an x86-64 cross `g++` plus `qemu-x86_64` (`GPUCC_X86_64_CXX`, or `GPUCC_X86_64_CC` with
//!   `gcc` -> `g++`, or `x86_64-unknown-linux-gnu-g++` / `x86_64-linux-gnu-g++` on `PATH`; the
//!   emulator from `GPUCC_QEMU_X86_64` or `qemu-x86_64[-static]` on `PATH`).
//!
//! Under `GPUCC_PURE_SANDBOX=1` nothing is spawned: callers still run every pure-Rust
//! `gpucc-ir` compilation, and each live step prints `[SKIP]`.

#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use crate::common::compile_to_target;
use gpucc_algebra::SequentialBackend;
use gpucc_ir::TargetArch;
use gpucc_preproc::{LangMode, PreprocConfig, PreprocTarget, Preprocessor};

pub fn pure_sandbox() -> bool {
    std::env::var_os("GPUCC_PURE_SANDBOX").is_some()
}

pub fn skip(test: &str, what: &str) {
    eprintln!("[SKIP] {test}: {what}");
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Std {
    Cxx17,
    Cxx20,
}

impl Std {
    pub fn flag(self) -> &'static str {
        match self {
            Std::Cxx17 => "-std=c++17",
            Std::Cxx20 => "-std=c++20",
        }
    }

    pub fn tag(self) -> &'static str {
        match self {
            Std::Cxx17 => "cxx17",
            Std::Cxx20 => "cxx20",
        }
    }

    fn lang_mode(self) -> LangMode {
        match self {
            Std::Cxx17 => LangMode::Cxx17,
            Std::Cxx20 => LangMode::Cxx20,
        }
    }
}

pub const BOTH_STDS: [Std; 2] = [Std::Cxx17, Std::Cxx20];
pub const BOTH_ARCHES: [TargetArch; 2] = [TargetArch::AArch64, TargetArch::X86_64];

pub fn arch_tag(arch: TargetArch) -> &'static str {
    match arch {
        TargetArch::X86_64 => "x86_64",
        _ => "aarch64",
    }
}

/// A `g++` able to link for `arch`, plus the emulator (if any) needed to run its output.
pub struct LiveToolchain {
    pub arch: TargetArch,
    pub gxx: String,
    pub runner: Option<String>,
}

fn is_executable_file(p: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    fs::metadata(p)
        .map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        .unwrap_or(false)
}

/// Resolve `name` (an absolute path or a `PATH` entry) without spawning anything.
fn find_tool(name: &str) -> Option<String> {
    if name.contains('/') {
        return is_executable_file(Path::new(name)).then(|| name.to_string());
    }
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|d| d.join(name))
        .find(|c| is_executable_file(c))
        .map(|p| p.to_string_lossy().into_owned())
}

pub fn scratch_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gpucc-cxx-test-{}-{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

const PROBE_SRC: &str = r#"
#include <cstdio>
struct Probe { int v; };
int main() {
    try { throw Probe{7}; } catch (const Probe& p) { std::printf("gpucc-cxx-probe-ok %d\n", p.v); }
    return 0;
}
"#;

/// A toolchain is trusted only after it really builds and runs a C++ program that throws.
fn probe(tc: LiveToolchain, tag: &str) -> Option<LiveToolchain> {
    let dir = scratch_dir(&format!("probe-{tag}"));
    let src = dir.join("probe.cpp");
    let exe = dir.join("probe");
    fs::write(&src, PROBE_SRC).ok()?;
    let built = Command::new(&tc.gxx)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    let ran = built
        && run_command(&tc, &exe)
            .output()
            .map(|o| o.status.success() && o.stdout.starts_with(b"gpucc-cxx-probe-ok 7"))
            .unwrap_or(false);
    let _ = fs::remove_dir_all(&dir);
    ran.then_some(tc)
}

fn run_command(tc: &LiveToolchain, exe: &Path) -> Command {
    match &tc.runner {
        Some(r) => {
            let mut c = Command::new(r);
            c.arg(exe);
            c
        }
        None => Command::new(exe),
    }
}

fn host_arch() -> Option<TargetArch> {
    if cfg!(target_arch = "aarch64") {
        Some(TargetArch::AArch64)
    } else if cfg!(target_arch = "x86_64") {
        Some(TargetArch::X86_64)
    } else {
        None
    }
}

/// Native `g++` for the machine running the tests.
pub fn host_toolchain() -> Option<&'static LiveToolchain> {
    static TC: OnceLock<Option<LiveToolchain>> = OnceLock::new();
    TC.get_or_init(|| {
        if pure_sandbox() {
            return None;
        }
        let arch = host_arch()?;
        let gxx = find_tool("g++")?;
        probe(
            LiveToolchain {
                arch,
                gxx,
                runner: None,
            },
            "host",
        )
    })
    .as_ref()
}

/// x86-64 cross `g++` + `qemu-x86_64` (only probed when the host itself is not x86-64).
pub fn x86_64_toolchain() -> Option<&'static LiveToolchain> {
    static TC: OnceLock<Option<LiveToolchain>> = OnceLock::new();
    TC.get_or_init(|| {
        if pure_sandbox() || host_arch() == Some(TargetArch::X86_64) {
            return None;
        }
        let mut gxx_names: Vec<String> = std::env::var("GPUCC_X86_64_CXX").into_iter().collect();
        if let Ok(cc) = std::env::var("GPUCC_X86_64_CC")
            && let Some(stem) = cc.strip_suffix("gcc")
        {
            gxx_names.push(format!("{stem}g++"));
        }
        gxx_names.extend(["x86_64-unknown-linux-gnu-g++", "x86_64-linux-gnu-g++"].map(String::from));
        let mut qemu_names: Vec<String> = std::env::var("GPUCC_QEMU_X86_64").into_iter().collect();
        qemu_names.extend(["qemu-x86_64", "qemu-x86_64-static"].map(String::from));
        let gxx = gxx_names.iter().find_map(|n| find_tool(n))?;
        let qemu = qemu_names.iter().find_map(|n| find_tool(n))?;
        probe(
            LiveToolchain {
                arch: TargetArch::X86_64,
                gxx,
                runner: Some(qemu),
            },
            "x86_64",
        )
    })
    .as_ref()
}

/// Live toolchain for `arch`, or `None` after printing why that live step is skipped.
pub fn live_toolchain(test: &str, arch: TargetArch) -> Option<&'static LiveToolchain> {
    let found = match host_toolchain() {
        Some(tc) if tc.arch == arch => Some(tc),
        _ if arch == TargetArch::X86_64 => x86_64_toolchain(),
        _ => None,
    };
    if found.is_none() {
        let why = if pure_sandbox() {
            "GPUCC_PURE_SANDBOX=1"
        } else if arch == TargetArch::X86_64 {
            "no x86-64 cross g++ / qemu-x86_64 (set GPUCC_X86_64_CXX and GPUCC_QEMU_X86_64)"
        } else {
            "no host g++ for this architecture"
        };
        skip(test, &format!("{} live run skipped: {why}", arch_tag(arch)));
    }
    found
}

/// Compile a self-contained (header-free) translation unit with `gpucc-ir`.
pub fn gpucc_compile(name: &str, src: &str, arch: TargetArch) -> Vec<u8> {
    match compile_to_target(&[(name, src)], arch, &SequentialBackend) {
        Ok(obj) => {
            assert!(!obj.is_empty(), "gpucc-ir produced an empty object for {name}");
            obj
        }
        Err(e) => panic!("gpucc-ir failed to compile {name} for {}: {e}", arch_tag(arch)),
    }
}

/// `#include <...>` search directories of `tc`'s `g++`, in search order.
pub fn system_include_dirs(tc: &LiveToolchain, std: Std) -> Vec<PathBuf> {
    let out = Command::new(&tc.gxx)
        .args([std.flag(), "-E", "-v", "-x", "c++", "/dev/null"])
        .output()
        .expect("spawn g++ -E -v");
    let text = String::from_utf8_lossy(&out.stderr);
    let mut dirs = Vec::new();
    let mut in_list = false;
    for line in text.lines() {
        if line.starts_with("#include <...> search starts here:") {
            in_list = true;
        } else if line.starts_with("End of search list.") {
            break;
        } else if in_list {
            dirs.push(PathBuf::from(line.trim()));
        }
    }
    assert!(!dirs.is_empty(), "could not read the include search list of {}", tc.gxx);
    dirs
}

/// Preprocess `src` with `gpucc-preproc` against `tc`'s real system headers, then compile the
/// result with `gpucc-ir` for `tc`'s architecture.
pub fn gpucc_compile_with_headers(name: &str, src: &str, std: Std, tc: &LiveToolchain) -> Vec<u8> {
    let pp_target = match tc.arch {
        TargetArch::X86_64 => PreprocTarget::X86_64Linux,
        _ => PreprocTarget::AArch64Linux,
    };
    let mut cfg = PreprocConfig::new(pp_target, std.lang_mode());
    cfg.builtin_system_dirs = system_include_dirs(tc, std);
    let pp = Preprocessor::with_new_cache(cfg);
    let pre = pp
        .preprocess_str(src, Path::new(name))
        .unwrap_or_else(|e| panic!("gpucc-preproc failed on {name} ({}): {e:?}", std.tag()));
    match compile_to_target(&[(name, pre.text.as_str())], tc.arch, &SequentialBackend) {
        Ok(obj) => obj,
        Err(e) => panic!(
            "gpucc-ir failed to compile {name} with real libstdc++ headers ({}, {}): {e}",
            std.tag(),
            arch_tag(tc.arch)
        ),
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct RunResult {
    pub stdout: String,
    pub code: Option<i32>,
}

fn run(tc: &LiveToolchain, exe: &Path) -> RunResult {
    let out = run_command(tc, exe)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", exe.display()));
    RunResult {
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        code: out.status.code(),
    }
}

fn checked(cmd: &mut Command, what: &str) {
    let out = cmd.output().unwrap_or_else(|e| panic!("failed to spawn {what}: {e}"));
    assert!(
        out.status.success(),
        "{what} failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Build `src` entirely with `g++ -O2` and run it: the oracle.
pub fn reference_run(tc: &LiveToolchain, std: Std, dir: &Path, stem: &str, src: &str) -> RunResult {
    reference_run_srcs(tc, std, dir, stem, &[(&format!("{stem}.cpp"), src)])
}

/// Multi-TU oracle: every `(file name, source)` pair is compiled and linked by `g++ -O2`.
pub fn reference_run_srcs(
    tc: &LiveToolchain,
    std: Std,
    dir: &Path,
    stem: &str,
    srcs: &[(&str, &str)],
) -> RunResult {
    let ref_dir = dir.join("ref");
    fs::create_dir_all(&ref_dir).unwrap();
    let exe = ref_dir.join(stem);
    let mut cmd = Command::new(&tc.gxx);
    cmd.args([std.flag(), "-O2", "-w"]);
    for (name, text) in srcs {
        let p = ref_dir.join(name);
        fs::write(&p, text).unwrap();
        cmd.arg(p);
    }
    cmd.arg("-o").arg(&exe);
    checked(&mut cmd, &format!("g++ -O2 reference build of {stem}"));
    run(tc, &exe)
}

/// Link a `gpucc-ir` object (plus optional `g++`-compiled companion sources) with `g++` and run it.
pub fn link_and_run(
    tc: &LiveToolchain,
    std: Std,
    dir: &Path,
    stem: &str,
    obj: &[u8],
    companion_srcs: &[(&str, &str)],
) -> RunResult {
    link_objects_and_run(tc, std, dir, stem, &[obj], companion_srcs)
}

/// Link several `gpucc-ir` objects (plus `g++ -O2`-compiled companion sources) and run.
pub fn link_objects_and_run(
    tc: &LiveToolchain,
    std: Std,
    dir: &Path,
    stem: &str,
    objs: &[&[u8]],
    companion_srcs: &[(&str, &str)],
) -> RunResult {
    let exe = dir.join(format!("{stem}.gpucc"));
    let mut cmd = Command::new(&tc.gxx);
    cmd.args([std.flag(), "-O2", "-w"]);
    for (name, text) in companion_srcs {
        let p = dir.join(name);
        fs::write(&p, text).unwrap();
        cmd.arg(p);
    }
    for (i, obj) in objs.iter().enumerate() {
        let o = dir.join(format!("{stem}.gpucc{i}.o"));
        fs::write(&o, obj).unwrap();
        cmd.arg(o);
    }
    cmd.arg("-o").arg(&exe);
    checked(&mut cmd, &format!("g++ link of gpucc-ir object(s) for {stem}"));
    run(tc, &exe)
}

/// Compile `src` to an object with `g++ -O0 -c` and return its bytes (symbol-table oracle).
pub fn gxx_object(tc: &LiveToolchain, std: Std, dir: &Path, stem: &str, src: &str) -> Vec<u8> {
    let cpp = dir.join(format!("{stem}.sym.cpp"));
    let o = dir.join(format!("{stem}.sym.o"));
    fs::write(&cpp, src).unwrap();
    checked(
        Command::new(&tc.gxx)
            .args([std.flag(), "-O0", "-w", "-c"])
            .arg(&cpp)
            .arg("-o")
            .arg(&o),
        &format!("g++ -c of {stem}"),
    );
    fs::read(&o).unwrap()
}

pub fn assert_same_run(what: &str, reference: &RunResult, ours: &RunResult) {
    assert!(
        reference.code == Some(0),
        "{what}: the g++ reference itself did not exit 0 ({:?}); fix the fixture",
        reference.code
    );
    assert!(
        !reference.stdout.is_empty(),
        "{what}: the g++ reference printed nothing; the comparison would be vacuous"
    );
    if reference == ours {
        return;
    }
    let first_diff = reference
        .stdout
        .lines()
        .zip(ours.stdout.lines())
        .enumerate()
        .find(|(_, (r, o))| r != o)
        .map(|(i, (r, o))| format!("line {}: g++ `{r}` vs gpucc `{o}`", i + 1))
        .unwrap_or_else(|| "outputs differ in length or exit status".to_string());
    panic!(
        "{what}: gpucc-ir disagrees with g++ -O2 ({first_diff})\n--- g++ (exit {:?}) ---\n{}\n--- gpucc (exit {:?}) ---\n{}",
        reference.code, reference.stdout, ours.code, ours.stdout
    );
}

/// Header-free fixture: always compiled by `gpucc-ir` for AArch64 and x86-64 (pure Rust, runs in
/// the sandbox too); wherever a live toolchain exists the result is linked, run and compared
/// with `g++ -O2`. Returns how many live comparisons actually ran.
pub fn differential(test: &str, stem: &str, src: &str, std: Std) -> usize {
    let mut live = 0;
    for arch in BOTH_ARCHES {
        let name = format!("{stem}.cpp");
        let obj = gpucc_compile(&name, src, arch);
        let Some(tc) = live_toolchain(test, arch) else {
            continue;
        };
        let tag = format!("{stem}-{}-{}", std.tag(), arch_tag(arch));
        let dir = scratch_dir(&tag);
        let reference = reference_run(tc, std, &dir, stem, src);
        let ours = link_and_run(tc, std, &dir, stem, &obj, &[]);
        assert_same_run(&tag, &reference, &ours);
        eprintln!("[LIVE] {test}: {tag} matches g++ -O2 ({} bytes of output)", ours.stdout.len());
        let _ = fs::remove_dir_all(&dir);
        live += 1;
    }
    live
}

/// Fixture that `#include`s real libstdc++ headers: for every live toolchain and both language
/// modes, preprocess with `gpucc-preproc` against that toolchain's own headers, compile with
/// `gpucc-ir`, link, run and compare with `g++ -O2`. Returns the number of comparisons run.
pub fn differential_with_headers(test: &str, stem: &str, src: &str) -> usize {
    let mut live = 0;
    for arch in BOTH_ARCHES {
        let Some(tc) = live_toolchain(test, arch) else {
            continue;
        };
        for std in BOTH_STDS {
            let tag = format!("{stem}-{}-{}", std.tag(), arch_tag(arch));
            let obj = gpucc_compile_with_headers(&format!("{stem}.cpp"), src, std, tc);
            let dir = scratch_dir(&tag);
            let reference = reference_run(tc, std, &dir, stem, src);
            let ours = link_and_run(tc, std, &dir, stem, &obj, &[]);
            assert_same_run(&tag, &reference, &ours);
            eprintln!("[LIVE] {test}: {tag} matches g++ -O2 ({} bytes of output)", ours.stdout.len());
            let _ = fs::remove_dir_all(&dir);
            live += 1;
        }
    }
    live
}
