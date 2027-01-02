//! Native AArch64 mold ELF conformance. Run the full scoreboard with
//! `cargo test --release -p gpucc-ld --test upstream_mold_elf_harness -- --ignored --nocapture`.
//! Upstream scripts and common.inc are read only. All script paths, including
//! `./mold`, `-B.` and `out/test`, resolve in a fresh private directory per case.
//! Capability checks use the host linker; only actual gpucc-ld invocations
//! in this case can earn a pass. Set `GPUCC_MOLD_VERBOSE=1` for details.

#![cfg(target_os = "linux")]

mod common;

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::{self, Read};
use std::os::fd::OwnedFd;
use std::os::unix::fs::{DirBuilderExt, PermissionsExt, symlink};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use rayon::prelude::*;

const CORPUS: &str = "/home/connorbaker/Packages/mold/tests/elf";
const LD: &str = env!("CARGO_BIN_EXE_gpucc-ld");
const MARKER: &str = ".gpucc-ld-invocations";

// One O_APPEND byte per completed invocation, including intentional failures
// (many upstream scripts use `not`). Do not record shell exec failures.
const LINKER_SHIM: &str = r#"#!/usr/bin/env bash
"$GPUCC_LD_BIN" "$@"
status=$?
case $status in
  126|127) ;;
  *) printf x >> "$GPUCC_LD_MARKER" || exit 125 ;;
esac
exit "$status"
"#;

// common.inc's test_cflags/test_cxxflags and the inline GCC/Clang LTO probes
// link stdin to /dev/null via -B. Probe those flags with the *stock* linker:
// otherwise missing gpucc-ld support (notably -plugin) triggers `|| skip`.
// Do not change script inputs or strip flags from any real test link. GCC
// injects -plugin on ordinary non-LTO links; disable only that implicit use.
const COMPILER_SHIM: &str = r#"#!/usr/bin/env bash
PATH=${PATH#*:}
case ${0##*/} in
  cc|gcc) compiler=gcc ;;
  c++|g++) compiler=g++ ;;
  *) compiler=${0##*/} ;;
esac
case " $* " in
  *' -o /dev/null -xc - '*|*' -o /dev/null -xc++ - '*)
    flags=()
    for arg; do [[ "$arg" == -B. ]] || flags+=("$arg"); done
    exec "$compiler" "${flags[@]}" ;;
esac
case "$compiler: $* " in
  clang*|*' -flto'*|*' -fuse-linker-plugin '*|*' -fno-use-linker-plugin '*) ;;
  *' -B. '*) set -- -fno-use-linker-plugin "$@" ;;
esac
exec "$compiler" "$@"
"#;

fn write_script(path: &Path, script: &str) -> io::Result<()> {
    fs::write(path, script)?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o700))
}

const TOOL_TIMEOUT: Duration = Duration::from_secs(10);
const OUTPUT_LIMIT: usize = 1 << 20; // per stream; exceeding it is a failure, not a prefix match

// Linux has no stable std API for subreaping or signalling a whole process
// group. Adopt orphans before spawning, and wait only for this command's PGID:
// other libtest/Rayon threads can have children of their own.
mod process_group {
    use std::io;

    unsafe extern "C" {
        fn prctl(option: i32, ...) -> i32;
        fn kill(pid: i32, sig: i32) -> i32;
        fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
    }

    pub fn become_subreaper() -> io::Result<()> {
        const PR_SET_CHILD_SUBREAPER: i32 = 36;
        // SAFETY: this Linux prctl takes an unsigned long boolean and three zeroes.
        if unsafe { prctl(PR_SET_CHILD_SUBREAPER, 1usize, 0usize, 0usize, 0usize) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    fn reap(group: i32, options: i32) -> io::Result<bool> {
        const ECHILD: i32 = 10;
        loop {
            // SAFETY: a null status pointer explicitly discards the wait status.
            match unsafe { waitpid(group, std::ptr::null_mut(), options) } {
                0 => return Ok(false), // WNOHANG: live children remain
                -1 => {
                    let e = io::Error::last_os_error();
                    if e.raw_os_error() == Some(ECHILD) {
                        return Ok(true);
                    }
                    if e.kind() != io::ErrorKind::Interrupted {
                        return Err(e);
                    }
                }
                _ => continue,
            }
        }
    }

    pub fn terminate(child: &mut std::process::Child) -> io::Result<std::process::ExitStatus> {
        const SIGKILL: i32 = 9;
        const WNOHANG: i32 = 1;
        const ESRCH: i32 = 3;
        let group = -(child.id() as i32);
        assert!(group < -1);
        // Once the leader exits, only signal a group still containing one of
        // our own (adopted) children. Never signal a potentially recycled PID.
        if let Some(status) = child.try_wait()?
            && reap(group, WNOHANG)?
        {
            return Ok(status);
        }
        // SAFETY: process_group(0) made this child the group leader. No pointers.
        if unsafe { kill(group, SIGKILL) } < 0 {
            let e = io::Error::last_os_error();
            if e.raw_os_error() != Some(ESRCH) {
                return Err(e);
            }
        }
        let status = child.wait()?;
        reap(group, 0)?;
        Ok(status)
    }
}

// Nonblocking capture keeps both streams draining without a wait_with_output or
// reader-thread join that can hang on an inherited fd. Never allocate unbounded
// space or silently compare truncated output from a runaway executable.
fn capture(stream: &UnixStream, bytes: &mut Vec<u8>) -> io::Result<()> {
    let remaining = OUTPUT_LIMIT + 1 - bytes.len();
    match stream.take(remaining as u64).read_to_end(bytes) {
        Err(e) if e.kind() != io::ErrorKind::WouldBlock => return Err(e),
        _ => {}
    }
    if bytes.len() > OUTPUT_LIMIT {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "output exceeded 1 MiB",
        ));
    }
    Ok(())
}

fn run_bounded(cmd: &mut Command, timeout: Duration) -> io::Result<Output> {
    process_group::become_subreaper()?;
    let (out, out_writer) = UnixStream::pair()?;
    let (err, err_writer) = UnixStream::pair()?;
    out.set_nonblocking(true)?;
    err.set_nonblocking(true)?;
    let start = Instant::now();
    let mut child = cmd
        .process_group(0)
        .stdin(Stdio::null())
        .stdout(OwnedFd::from(out_writer))
        .stderr(OwnedFd::from(err_writer))
        .spawn()?;
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let result = (|| loop {
        capture(&out, &mut stdout)?;
        capture(&err, &mut stderr)?;
        if child.try_wait()?.is_some() {
            break Ok(());
        }
        if start.elapsed() >= timeout {
            break Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!("timeout ({timeout:?})"),
            ));
        }
        std::thread::sleep(Duration::from_millis(2));
    })();
    // Also kill/reap any background jobs left by a normally exiting leader.
    // Do this even on capture/poll errors, before the caller can drop Scratch.
    let status = process_group::terminate(&mut child)?;
    result?;
    capture(&out, &mut stdout)?;
    capture(&err, &mut stderr)?;
    Ok(Output {
        status,
        stdout,
        stderr,
    })
}

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> io::Result<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(format!("/tmp/gpucc-mold-{}-{id}", std::process::id()));
        fs::DirBuilder::new().mode(0o700).create(&dir)?;
        Ok(Self(dir))
    }

    fn stage(&self, name: &str) -> io::Result<()> {
        let tests = self.0.join("tests/elf");
        fs::create_dir_all(&tests)?;
        for file in [name, "common.inc"] {
            fs::copy(Path::new(CORPUS).join(file), tests.join(file))?;
        }
        self.stage_linkers()
    }

    fn stage_linkers(&self) -> io::Result<()> {
        write_script(&self.0.join("mold"), LINKER_SHIM)?;
        for stub in ["ld", "ld.lld"] {
            symlink("mold", self.0.join(stub))?;
        }
        Ok(())
    }

    fn invoked(&self) -> io::Result<bool> {
        match fs::read(self.0.join(MARKER)) {
            Ok(markers) => Ok(markers.contains(&b'x')),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(e),
        }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).expect("clean mold scratch directory");
    }
}

struct Tools {
    _dir: Scratch,
    path: OsString,
    runtime: PathBuf,
}

impl Tools {
    fn new() -> io::Result<Self> {
        let dir = Scratch::new()?;
        let path = env::var_os("PATH").unwrap();
        for alias in ["cc", "gcc", "c++", "g++", "clang", "clang++"] {
            // Do not make `command -v clang` succeed if the host lacks clang.
            if !alias.starts_with("clang") || common::tool_on_path(alias) {
                write_script(&dir.0.join(alias), COMPILER_SHIM)?;
            }
        }
        // `nm mold` checks the actual linker for sanitizer symbols, not
        // the shell shim. A nested GNU timeout must stay in our group.
        if common::tool_on_path("nm") {
            write_script(
                &dir.0.join("nm"),
                r#"#!/usr/bin/env bash
PATH=${PATH#*:}
if [[ $# == 1 && $1 == mold ]]; then set -- "$GPUCC_LD_BIN"; fi
exec nm "$@"
"#,
            )?;
        }
        if common::tool_on_path("timeout") {
            write_script(
                &dir.0.join("timeout"),
                r#"#!/usr/bin/env bash
PATH=${PATH#*:}
exec timeout --foreground "$@"
"#,
            )?;
        }
        // Nix's compiler runtime isn't in the FHS loader search path. Include
        // only the toolchain's libdir, not $t (that would mask DSO path bugs).
        let runtime = run_bounded(
            Command::new("g++")
                .current_dir(&dir.0)
                .env_clear()
                .env("PATH", &path)
                .env("HOME", &dir.0)
                .env("TMPDIR", &dir.0)
                .arg("-print-file-name=libstdc++.so.6"),
            TOOL_TIMEOUT,
        )?;
        assert!(runtime.status.success());
        let runtime = PathBuf::from(String::from_utf8_lossy(&runtime.stdout).trim());
        let path =
            env::join_paths(std::iter::once(dir.0.clone()).chain(env::split_paths(&path))).unwrap();
        Ok(Self {
            _dir: dir,
            path,
            runtime,
        })
    }

    fn command(&self, program: &str, dir: &Scratch) -> Command {
        let mut cmd = Command::new(program);
        cmd.current_dir(&dir.0)
            .env_clear()
            .env("PATH", &self.path)
            .env("TMPDIR", &dir.0)
            .env("HOME", &dir.0)
            .env("LC_ALL", "C")
            .env("MACHINE", "aarch64")
            .env("GPUCC_LD_BIN", LD)
            .env("GPUCC_LD_MARKER", dir.0.join(MARKER))
            .env("RAYON_NUM_THREADS", "1"); // parallel across scripts, not within each ld
        // Do not put FHS libc on the search path of a Nix-built gpucc-ld.
        if self.runtime.starts_with("/nix/store") {
            cmd.env("LD_LIBRARY_PATH", self.runtime.parent().unwrap());
        }
        cmd
    }

    fn verify_ld(&self) -> io::Result<()> {
        let dir = Scratch::new()?;
        dir.stage_linkers()?;
        for cc in ["cc", "c++"] {
            let probe = run_bounded(
                self.command(cc, &dir).args(["-B.", "-print-prog-name=ld"]),
                TOOL_TIMEOUT,
            )?;
            assert!(probe.status.success(), "{cc} linker probe: {probe:?}");
            let selected = dir.0.join(String::from_utf8_lossy(&probe.stdout).trim());
            assert_eq!(
                selected.canonicalize()?,
                dir.0.join("mold").canonicalize()?,
                "{cc} -B. must use gpucc-ld"
            );
        }
        Ok(())
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    ForeignArch,
    Skipped,
    Pass,
    Fail(String),
}

fn signature(stdout: &str, stderr: &str) -> String {
    if let Some(error) = stderr
        .lines()
        .chain(stdout.lines())
        .rev()
        .find_map(|line| line.strip_prefix("gpucc-ld: error: "))
    {
        if let Some(flag) = error.strip_prefix("unrecognized option '") {
            let flag = flag.split(['=', '\'']).next().unwrap();
            return format!("unrecognized option '{flag}'");
        }
        if error.contains("relocation type ") {
            return error.split(" in ").next().unwrap().into();
        }
        if error.starts_with("ELF/archive parse error: ") {
            let reason = error.rsplit(": ").next().unwrap();
            return format!(
                "ELF/archive parse error: {}",
                reason.chars().take(80).collect::<String>()
            );
        }
        return error
            .split(" (referenced by ")
            .next()
            .unwrap()
            .chars()
            .take(100)
            .collect();
    }
    if stderr.contains("error while loading shared libraries:") {
        return "runtime: error while loading shared libraries".into();
    }
    if let Some(reason) = stderr
        .lines()
        .rev()
        .find(|s| !s.starts_with('+') && !s.is_empty() && !s.starts_with("collect2:"))
    {
        return reason.chars().take(100).collect();
    }
    if let Some((_, cmd)) = stdout.rsplit_once("command failed: ")
        && let Some((_, cmd)) = cmd.split_once(": ")
    {
        // `not` reports `return 1` when a negative assertion unexpectedly succeeds.
        if cmd.trim() == "return 1" && stderr.lines().any(|line| line.starts_with("+ not ")) {
            return "negative assertion failed (unexpected command success)".into();
        }
        return format!(
            "command failed: {}",
            cmd.trim().chars().take(90).collect::<String>()
        );
    }
    "script failed without diagnostic".into()
}

fn classify(out: &Output, invoked: bool) -> Outcome {
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let skip = stdout.split_ascii_whitespace().next_back() == Some("skipped");
    if out.status.success() {
        return match (invoked, skip) {
            (false, true) => Outcome::Skipped,
            (false, false) => Outcome::Fail("script succeeded without invoking gpucc-ld".into()),
            (true, true) => Outcome::Fail(format!(
                "skip after gpucc-ld invocation: {}",
                signature(&stdout, &stderr)
            )),
            (true, false) => Outcome::Pass,
        };
    }
    // Some scripts don't guard optional host commands with `command -v`.
    // Confirm the tool really is absent, not just mentioned in a diagnostic.
    if !invoked
        && out.status.code() == Some(127)
        && ["clang", "clang++", "llvm-profdata"].iter().any(|tool| {
            stderr.contains(&format!(": {tool}: command not found")) && !common::tool_on_path(tool)
        })
    {
        return Outcome::Skipped;
    }
    Outcome::Fail(signature(&stdout, &stderr))
}

fn run_script(dir: &Scratch, script: &mut Command) -> io::Result<Outcome> {
    Ok(match run_bounded(script, TOOL_TIMEOUT) {
        Ok(out) => classify(&out, dir.invoked()?),
        Err(e) => Outcome::Fail(format!("script: {e}")),
    })
}

fn run_case(tools: &Tools, name: &str) -> io::Result<Outcome> {
    // Match mold's tests/lib.rs::matches_target, before running any shell code.
    if name.starts_with("arch-") && !name.starts_with("arch-aarch64-") {
        return Ok(Outcome::ForeignArch);
    }
    let dir = Scratch::new()?;
    dir.stage(name)?;
    let mut outcome = run_script(
        &dir,
        tools.command("bash", &dir).arg(format!("tests/elf/{name}")),
    )?;
    if let Outcome::Fail(msg) = &mut outcome {
        let testdir = format!("out/test/aarch64/{}", name.trim_end_matches(".sh"));
        *msg = msg
            .replace(dir.0.to_str().unwrap(), "<scratch>")
            .replace(&testdir, "$t");
    }
    Ok(outcome)
}

fn report(results: &[(String, Outcome)], smoke: bool) {
    let mut foreign = 0;
    let mut skipped = 0;
    let mut passed = 0;
    let mut failures = BTreeMap::new();
    let verbose = smoke || env::var_os("GPUCC_MOLD_VERBOSE").is_some();
    for (name, outcome) in results {
        match outcome {
            Outcome::ForeignArch => foreign += 1,
            Outcome::Skipped => skipped += 1,
            Outcome::Pass => passed += 1,
            Outcome::Fail(msg) => failures.entry(msg).or_insert_with(Vec::new).push(name),
        }
        if verbose {
            eprintln!("{name}: {outcome:?}");
        }
    }
    let total = results.len();
    let applicable = total - foreign - skipped;
    let mut ranked: Vec<_> = failures.into_iter().collect();
    ranked.sort_by_key(|(_, names)| Reverse(names.len()));
    assert!(applicable != 0, "no applicable mold tests");
    println!("\n=== mold/tests/elf (AArch64) ===");
    println!("Total                            {total}");
    println!(
        "SKIPPED                          {} ({foreign} foreign arch, {skipped} host/upstream skip)",
        foreign + skipped
    );
    println!("Applicable (Total - Skipped)     {applicable}");
    println!("gpucc-ld Passed                  {passed}");
    println!("FAIL                             {}", applicable - passed);
    println!(
        "Pass Rate (%)                    {:.2}",
        passed as f64 * 100.0 / applicable as f64
    );
    println!("Top 20 Ranked Failure Signatures (count, example)");
    for (msg, names) in ranked.iter().take(20) {
        println!("{:>5} {msg} [{}]", names.len(), names[0]);
    }
    if smoke {
        assert_eq!(passed, applicable, "curated mold ELF regression");
    }
}

fn run(curated: Option<&[&str]>) -> io::Result<()> {
    if env::var_os("GPUCC_PURE_SANDBOX").is_some() {
        eprintln!("[SKIP] upstream mold ELF: live host corpus disabled in pure sandbox");
        return Ok(());
    }
    if !cfg!(target_arch = "aarch64")
        || !Path::new(CORPUS).is_dir()
        || !common::require_host_tools(
            "upstream mold ELF",
            &[
                "bash", "gcc", "g++", "ar", "readelf", "objdump", "objcopy", "nm", "strip", "grep",
                "sed", "awk", "file", "python3",
            ],
        )
    {
        return Ok(());
    }
    let mut names = Vec::new();
    if let Some(curated) = curated {
        names.extend(curated.iter().map(|s| s.to_string()));
    } else {
        for entry in fs::read_dir(CORPUS)? {
            let name = entry?.file_name().into_string().unwrap();
            if name.ends_with(".sh") {
                names.push(name);
            }
        }
        names.sort();
    }
    let tools = Tools::new()?;
    tools.verify_ld()?;
    let cases = names
        .into_par_iter()
        .map(|name| {
            let outcome = run_case(&tools, &name)?;
            Ok((name, outcome))
        })
        .collect::<io::Result<Vec<_>>>()?;
    report(&cases, curated.is_some());
    Ok(())
}

#[test]
fn mold_elf_curated_smoke() -> io::Result<()> {
    run(Some(&[
        "hello-dynamic.sh",
        "hello-static.sh",
        "pie.sh",
        "no-interp-on-shared.sh",
        "weak-export-dso.sh",
        "tls-pic.sh",
        "tls-phdr-order.sh",
        "as-needed-gc.sh",
        "as-needed.sh",
        "version-script.sh",
        "version-script4.sh",
        "weak-undef.sh",
        "whole-archive.sh",
        // The two C++ inline variables are in duplicate COMDAT groups named foo.
        "gnu-unique.sh",
        // Also covers static linking and --gc-sections if test_cflags -static
        // in hello-static.sh skips because Nix GCC has no static libc.
        "output-is-input.sh",
    ]))
}

#[test]
#[ignore = "live upstream mold ELF shell corpus"]
fn full_mold_elf_aarch64_scoreboard() -> io::Result<()> {
    run(None)
}

#[test]
fn timeout_reaps_process_group_before_scratch_drop() -> io::Result<()> {
    // Self-exec a fixture so the negative control also runs with an empty
    // host-tool PATH. The grandchild inherits the group AND the output fds.
    const FIXTURE: &str = "GPUCC_TIMEOUT_FIXTURE";
    let mut fixture = Command::new(env::current_exe()?);
    fixture.args(["--exact", "timeout_reaps_process_group_before_scratch_drop"]);
    match env::var(FIXTURE).as_deref() {
        Ok("leader") => {
            fs::write("leader", std::process::id().to_string())?;
            // Deliberately stay inside the outer run_bounded's process group.
            fixture.env(FIXTURE, "grandchild").status()?;
            return Ok(());
        }
        Ok("leave-background-job") => {
            // The subreaper also owns jobs left by a successful group leader.
            let child = fixture.env(FIXTURE, "background").spawn()?;
            return fs::write("orphan", child.id().to_string());
        }
        Ok(role @ ("grandchild" | "background")) => {
            fs::write(role, std::process::id().to_string())?;
            std::thread::sleep(Duration::from_secs(5));
            return fs::write("survived", "");
        }
        _ => {}
    }
    let dir = Scratch::new()?;
    let path = dir.0.clone();
    fixture.current_dir(&path).env(FIXTURE, "leader");
    let error = run_bounded(&mut fixture, Duration::from_millis(500)).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::TimedOut);
    let out = run_bounded(fixture.env(FIXTURE, "leave-background-job"), TOOL_TIMEOUT)?;
    assert!(out.status.success(), "{out:?}");
    assert!(!path.join("survived").try_exists()?);
    for name in ["leader", "grandchild", "orphan"] {
        let pid: u32 = fs::read_to_string(path.join(name))?.parse().unwrap();
        assert!(
            !Path::new(&format!("/proc/{pid}")).try_exists()?,
            "{name} {pid} still alive or zombie"
        );
    }
    drop(dir);
    assert!(!path.try_exists()?);
    Ok(())
}

#[test]
fn zero_invocations_cannot_pass() -> io::Result<()> {
    let dir = Scratch::new()?;
    dir.stage_linkers()?;
    // A successful process that never uses the staged linker is not a pass,
    // even if a different script/capability check invoked it earlier.
    let other = Scratch::new()?;
    fs::write(other.0.join(MARKER), b"x")?;
    assert!(other.invoked()?);
    let mut baseline = Command::new(env::current_exe()?);
    baseline.current_dir(&dir.0).arg("--list");
    assert_eq!(
        run_script(&dir, &mut baseline)?,
        Outcome::Fail("script succeeded without invoking gpucc-ld".into())
    );
    assert!(!dir.invoked()?);
    Ok(())
}

#[test]
fn skip_cannot_mask_linker_rejection() {
    use std::os::unix::process::ExitStatusExt;
    let mut out = Output {
        status: std::process::ExitStatus::from_raw(0),
        stdout: b"Testing probe ... skipped\n".to_vec(),
        stderr: vec![],
    };
    assert_eq!(classify(&out, false), Outcome::Skipped);
    out.stderr = b"gpucc-ld: error: unrecognized option '-plugin'\n".to_vec();
    assert!(matches!(classify(&out, true), Outcome::Fail(msg) if msg.contains("-plugin")));
    out.stderr.clear(); // upstream may redirect diagnostics to /dev/null
    assert!(matches!(classify(&out, true), Outcome::Fail(_)));
}

#[test]
fn shims_distinguish_host_probes_from_real_links() -> io::Result<()> {
    if env::var_os("GPUCC_PURE_SANDBOX").is_some()
        || !common::require_host_tools("mold shim control", &["bash", "gcc", "g++"])
    {
        eprintln!("[SKIP] mold shim control: requires host tools");
        return Ok(());
    }
    let tools = Tools::new()?;
    let dir = Scratch::new()?;
    dir.stage_linkers()?;
    let script = |body: &str| run_script(&dir, tools.command("bash", &dir).args(["-c", body]));
    // No upstream files are needed. Model both the optional baseline-only
    // path and a script reporting success without a -B. link.
    assert!(matches!(script("exit 0")?, Outcome::Fail(_)));
    assert_eq!(script("echo skipped")?, Outcome::Skipped);
    let host = "echo 'int main() {}' | cc -B. -o /dev/null -xc - || exit 1";
    assert_eq!(
        script(host)?,
        Outcome::Fail("script succeeded without invoking gpucc-ld".into())
    );
    assert!(!dir.invoked()?);
    assert_eq!(
        script("./ld --help & ./mold --help & ./ld.lld --help & wait")?,
        Outcome::Pass
    );
    assert_eq!(fs::read(dir.0.join(MARKER))?, b"xxx");
    fs::remove_file(dir.0.join(MARKER))?;
    assert!(
        matches!(script("./ld -plugin dummy || echo skipped")?, Outcome::Fail(msg) if msg.contains("-plugin"))
    );
    fs::remove_file(dir.0.join(MARKER))?;
    // A host with LTO support must reach the real linker, not silently
    // classify its -plugin rejection as an unsupported compiler feature.
    let host_lto = "echo 'int main() {}' | gcc -flto -o /dev/null -xc -";
    let has_lto = run_bounded(
        tools.command("bash", &dir).args(["-c", host_lto]),
        TOOL_TIMEOUT,
    )?
    .status
    .success();
    let outcome = script(
        r#"
echo 'int main() {}' | gcc -B. -flto -o /dev/null -xc - || { echo skipped; exit 0; }
echo 'int main() {}' | gcc -B. -flto -o probe -xc -
"#,
    )?;
    if has_lto {
        assert!(dir.invoked()?);
        // A future linker that implements -plugin may legitimately pass.
        assert!(
            outcome == Outcome::Pass
                || matches!(outcome, Outcome::Fail(ref msg) if msg.contains("-plugin")),
            "{outcome:?}"
        );
    } else {
        assert!(!dir.invoked()?);
        assert_eq!(outcome, Outcome::Skipped);
    }
    Ok(())
}
