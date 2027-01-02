//! Native AArch64 gcc.c-torture differential tests. Run the full scoreboards with
//! `cargo test --release -p gpucc-codegen --test upstream_gcc_torture_harness -- --ignored --nocapture`.
//! This tests one hosted GNU C11 configuration, not DejaGnu's target/optimization matrix.
//! Stock GCC determines applicability **even for gpucc successes**; only its linker
//! driver (CRT, libc and libm) is used with the object produced by gpucc.
//! Set `GPUCC_TORTURE_VERBOSE=1` for per-case outcomes. Limit parallelism with
//! `RAYON_NUM_THREADS` on smaller hosts. Live tests require `gcc` and `prlimit`.
//! Every TU runs in a bounded copy of this test, including the curated suite.

#![cfg(target_os = "linux")]

mod common;

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, Read};
use std::os::fd::OwnedFd;
use std::os::unix::fs::DirBuilderExt;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use gpucc_algebra::SequentialBackend;
use gpucc_codegen::host_inline_asm::{
    lower_tu_host_asm_module, prune_unreferenced_host_externs,
};
use gpucc_codegen::{EmitOptions, emit_target_artifact_with_asm_and_backend};
use gpucc_fe::cir_fe::{FrontendLangOpts, Standard, parse_normalized_tu};
use gpucc_ir::TargetArch;
use gpucc_preproc::{LangMode, PreprocConfig, PreprocTarget, Preprocessor};
use object::read::elf::{ElfFile64, FileHeader, ProgramHeader, SectionHeader};
use object::{LittleEndian, elf};
use rayon::prelude::*;

const CORPUS: &str = "/home/connorbaker/Packages/gcc/gcc/testsuite/gcc.c-torture";
const TARGET: TargetArch = TargetArch::AArch64;
const CHILD_SOURCE: &str = "GPUCC_TORTURE_ISOLATED_SOURCE";
const INCLUDE_PATH: &str = "GPUCC_TORTURE_INCLUDES";
const EXEC_TIMEOUT: Duration = Duration::from_secs(2);

// Share one pool across both boards. Parallelize across TUs, not within a TU.
static POOL: LazyLock<rayon::ThreadPool> =
    LazyLock::new(|| rayon::ThreadPoolBuilder::new().build().unwrap());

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
            .env("LC_ALL", "C");
        cmd
    }

    fn execute(&self, binary: &str) -> io::Result<Output> {
        validate_file(&self.0.join(binary), Artifact::Executable)?;
        run_bounded(&mut self.command(binary), EXEC_TIMEOUT)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).expect("clean gcc.c-torture scratch directory");
    }
}

fn hosted_includes() -> io::Result<std::ffi::OsString> {
    let dir = Scratch::new()?;
    let output = run_bounded(
        dir.command("gcc")
            .args(["-E", "-Wp,-v", "-xc", "/dev/null"]),
        TOOL_TIMEOUT,
    )?;
    let search = String::from_utf8_lossy(&output.stderr);
    // Probe once in the parent. A crashing/timed-out compiler worker must never
    // own a Scratch directory. Do not mix Nix GCC and FHS glibc headers.
    let dirs = search
        .lines()
        .skip_while(|line| !line.starts_with("#include <...> search starts here:"))
        .skip(1)
        .take_while(|line| line.starts_with(' '))
        .map(str::trim);
    let paths = env::join_paths(dirs).map_err(io::Error::other)?;
    if !output.status.success() || paths.is_empty() {
        return Err(io::Error::other(format!(
            "gcc include probe failed: {search}"
        )));
    }
    Ok(paths)
}

#[derive(Debug, PartialEq, Eq)]
enum Artifact {
    Object,
    Executable,
}

// ElfFile64 checks the class and header tables but section contents, names,
// symbol references and program segment contents are lazy. Force those reads
// on the actual on-disk artifact, including for compile-only successes.
fn validate_elf(bytes: &[u8], kind: Artifact) -> Result<(), Box<dyn std::error::Error>> {
    let file = ElfFile64::<LittleEndian>::parse(bytes)?;
    let h = file.elf_header();
    let e = file.endian();
    if h.e_machine(e) != elf::EM_AARCH64
        || h.e_version(e) != elf::EV_CURRENT.into()
        || h.e_ehsize(e) != 64
    {
        return Err("invalid AArch64 ELF64 header".into());
    }
    let sections = file.elf_section_table();
    match kind {
        Artifact::Object
            if h.e_type(e) != elf::ET_REL
                || h.e_phnum(e) != 0
                || h.e_phoff(e) != 0
                || file.elf_symbol_table().is_empty() =>
        {
            return Err("expected an ELF64 ET_REL object with a symbol table".into());
        }
        Artifact::Executable
            if !matches!(h.e_type(e), elf::ET_EXEC | elf::ET_DYN) || h.e_phoff(e) < 64 =>
        {
            return Err("expected an ELF64 ET_EXEC/ET_DYN executable".into());
        }
        _ => {}
    }
    if !sections.is_empty() {
        if h.e_shoff(e) < 64 || sections.iter().next().unwrap().sh_type(e) != elf::SHT_NULL {
            return Err("invalid section header table".into());
        }
        sections.strings(e, bytes, h.section_strings_index(e, bytes)?)?;
    } else if h.e_shoff(e) != 0 || h.e_shnum(e) != 0 || h.e_shstrndx(e) != 0 {
        return Err("missing section header table".into());
    }
    for (index, section) in sections.enumerate().skip(1) {
        sections.section_name(e, section)?;
        let data = section.data(e, bytes)?; // SHT_NOBITS has no file payload
        let align = section.sh_addralign(e);
        if (align > 1 && !align.is_power_of_two())
            || (!data.is_empty() && section.sh_offset(e) < 64)
            || section.link(e).0 >= sections.len()
            || (section.has_info_link(e) && section.info_link(e).0 >= sections.len())
        {
            return Err("invalid section alignment, offset or link".into());
        }
        match section.sh_type(e) {
            elf::SHT_STRTAB if data.first() != Some(&0) || data.last() != Some(&0) => {
                return Err("invalid ELF string table".into());
            }
            elf::SHT_SYMTAB | elf::SHT_DYNSYM => {
                let symbols = sections.symbol_table_by_index(e, bytes, index)?;
                if section.sh_entsize(e) != 24
                    || data.len() != symbols.len() * 24
                    || section.sh_info(e) as usize > symbols.len()
                {
                    return Err("invalid symbol table layout".into());
                }
                for (id, sym) in symbols.enumerate() {
                    symbols.symbol_name(e, sym)?;
                    if let Some(section) = symbols.symbol_section(e, sym, id)? {
                        sections.section(section)?;
                    }
                }
            }
            elf::SHT_RELA | elf::SHT_REL => {
                let size = if section.sh_type(e) == elf::SHT_RELA {
                    24
                } else {
                    16
                };
                if section.sh_entsize(e) != size
                    || section.sh_size(e) % size != 0
                    || section.info_link(e).0 >= sections.len()
                    || (kind == Artifact::Object
                        && (section.sh_info(e) == 0
                            || section.link(e) != file.elf_symbol_table().section()))
                {
                    return Err("invalid relocation table".into());
                }
            }
            _ => {}
        }
    }
    if kind == Artifact::Executable {
        let mut runnable = false;
        for segment in file.elf_program_headers() {
            segment.data(e, bytes).map_err(|_| "segment outside file")?;
            if segment.p_type(e) == elf::PT_LOAD {
                let start = segment.p_vaddr(e);
                let size = segment.p_filesz(e);
                let align = segment.p_align(e);
                if size > segment.p_memsz(e)
                    || start.checked_add(segment.p_memsz(e)).is_none()
                    || (align > 1
                        && (!align.is_power_of_two()
                            || start % align != segment.p_offset(e) % align))
                {
                    return Err("invalid PT_LOAD layout".into());
                }
                runnable |= segment.p_flags(e) & elf::PF_X != 0
                    && h.e_entry(e) >= start
                    && size >= 4
                    && h.e_entry(e) - start <= size - 4;
            }
        }
        if !runnable || h.e_entry(e) == 0 || h.e_entry(e) % 4 != 0 {
            return Err("no file-backed executable entry point".into());
        }
    }
    Ok(())
}

fn validate_file(path: &Path, kind: Artifact) -> io::Result<()> {
    if !fs::symlink_metadata(path)?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "expected a regular artifact",
        ));
    }
    validate_elf(&fs::read(path)?, kind)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err.to_string()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Stage {
    Reference,
    Preproc,
    Frontend,
    Codegen,
    Link,
    Runtime,
}

#[derive(Debug)]
enum Outcome {
    NotApplicable(&'static str),
    Pass,
    Fail(Stage, String),
}

// A compiler panic in one TU should not erase the rest of the scoreboard.
fn stage<T>(at: Stage, f: impl FnOnce() -> Result<T, String>) -> Result<T, (Stage, String)> {
    // Preserve the stage across aborts/timeouts, independent of stderr capture.
    fs::write("stage", format!("{at:?}")).map_err(|e| (at, e.to_string()))?;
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
    let label = path.with_extension("c");
    let label = label.file_name().unwrap_or_default().to_string_lossy();
    let mut pipe = stage(Stage::Frontend, || {
        let norm = tokens.into_normalized_buffer(pp.config().lang, pp.config().target)?;
        let view = gpucc_algebra::cpu_parse_tu(norm.as_bytes());
        let parsed = parse_normalized_tu(
            view.as_view(norm.as_bytes()),
            FrontendLangOpts::c(TARGET, Standard::Gnu11),
            &SequentialBackend,
            &norm,
        )?;
        parsed.lower(&SequentialBackend)
    })?;
    stage(Stage::Codegen, || {
        let host = &mut pipe.split.host;
        let asm = lower_tu_host_asm_module(
            host,
            &pipe.split.host_annotations.top_level_asms,
            TARGET,
            &label,
        )?;
        prune_unreferenced_host_externs(host);
        emit_target_artifact_with_asm_and_backend(
            &pipe,
            TARGET,
            &EmitOptions::default(),
            asm.as_ref(),
            &SequentialBackend,
        )
    })
}

fn isolated_child(path: &Path) -> io::Result<()> {
    assert!(
        env::current_dir()?
            .to_string_lossy()
            .starts_with("/tmp/gpucc-torture-")
    );
    let mut cfg = PreprocConfig::new(PreprocTarget::AArch64Linux, LangMode::C11);
    cfg.builtin_system_dirs = env::split_paths(&env::var_os(INCLUDE_PATH).unwrap()).collect();
    let pp = Preprocessor::with_new_cache(cfg);
    match compile(&pp, path) {
        Ok(bytes) => fs::write("gpucc.o", bytes),
        Err((_, msg)) => fs::write("error", msg),
    }
}

fn isolated_compile(dir: &Scratch, path: &Path, includes: &std::ffi::OsStr) -> io::Result<Outcome> {
    let result = run_bounded(
        dir.command("prlimit")
            .args(["--core=0", "--as=2147483648", "--"])
            .arg(env::current_exe()?)
            .args([
                "--ignored",
                "--exact",
                "full_gcc_c_torture_compile_scoreboard",
                "--nocapture",
            ])
            .env(CHILD_SOURCE, path)
            .env(INCLUDE_PATH, includes)
            .env("RAYON_NUM_THREADS", "1")
            .env("RUST_MIN_STACK", "67108864"),
        TOOL_TIMEOUT,
    );
    let at = match fs::read_to_string(dir.0.join("stage")).as_deref() {
        Ok("Codegen") => Stage::Codegen,
        Ok("Frontend") => Stage::Frontend,
        _ => Stage::Preproc,
    };
    let out = match result {
        Ok(out) => out,
        Err(err) => return Ok(Outcome::Fail(at, format!("compiler worker: {err}"))),
    };
    if out.status.success() {
        if dir.0.join("error").is_file() {
            return Ok(Outcome::Fail(at, fs::read_to_string(dir.0.join("error"))?));
        }
        return Ok(
            match validate_file(&dir.0.join("gpucc.o"), Artifact::Object) {
                Ok(()) => Outcome::Pass,
                Err(e) => Outcome::Fail(Stage::Codegen, format!("invalid gpucc.o: {e}")),
            },
        );
    }
    let stderr = String::from_utf8_lossy(&out.stderr);
    let msg = if stderr.contains("memory allocation of") {
        "compiler allocation failed (2 GiB limit)".into()
    } else if stderr.contains("stack overflow") {
        "compiler stack overflow (64 MiB stack)".into()
    } else {
        format!("compiler worker: {}: {stderr}", out.status)
    };
    Ok(Outcome::Fail(at, msg))
}

// Only unconditional requirements and unambiguous foreign selectors found
// in this corpus. A random dg-skip-if or conditional option is NOT a reason
// to ignore an AArch64 reference failure.
fn foreign_target(source: &str) -> bool {
    source.lines().any(|line| {
        if line.contains(r#"{ dg-require-dll "" }"#)
            || line.contains(r#"{ dg-skip-if "" { ! { i?86-*-* x86_64-*-* } } }"#)
        {
            return true;
        }
        let Some((_, directive)) = line.split_once("{ dg-do ") else {
            return false;
        };
        let Some((_, selector)) = directive.split_once("{ target ") else {
            return false;
        };
        let Some((selector, _)) = selector.rsplit_once(" } }") else {
            return false;
        };
        matches!(
            selector,
            "i?86-*-* x86_64-*-*"
                | "{ i?86-*-* x86_64-*-* }"
                | "{ { i?86-*-* x86_64-*-* } && { ! ia32 } }"
                | "mips*-*-*"
                | "ia64-*-*"
                | "powerpc-ibm-aix*"
                | "{ powerpc-*-* powerpcle-*-* }"
                | "s390x-*-* *-*-*vms*"
        )
    })
}

// These negative compile tests ask for a diagnostic, not an object. Check
// both its location and text. Do not treat a conditional dg-error (or a
// coincidental error elsewhere) as a blanket exclusion.
fn expects_diagnostic(source: &str, stderr: &str) -> bool {
    source.lines().enumerate().any(|(n, line)| {
        let Some((_, expected)) = line.split_once("{ dg-error \"") else {
            return false;
        };
        let Some((pattern, _)) = expected.split_once("\" }") else {
            return false;
        };
        stderr.lines().any(|diag| {
            let Some((loc, message)) = diag.split_once(": error: ") else {
                return false;
            };
            if loc.rsplit(':').nth(1).and_then(|x| x.parse::<usize>().ok()) != Some(n + 1) {
                return false;
            }
            // Only the two nonliteral forms present in the GNU11 corpus.
            match pattern {
                "(initialization of flexible array member|near)" => {
                    message.contains("initialization of flexible array member")
                }
                "second argument to .va_arg. is of incomplete type .void." => {
                    message.contains("second argument to 'va_arg' is of incomplete type 'void'")
                }
                _ => !pattern.is_empty() && message.contains(pattern),
            }
        })
    })
}

// Only consider a normal GCC diagnostic (not a signal, timeout or ICE).
// Confirm a requested dialect/extension actually explains a rejection by
// retrying with those allowlisted options. Never pass arbitrary dg text to gcc.
fn reference_rejection(gcc: &mut Command, source: &str, out: &Output) -> Outcome {
    let stderr = String::from_utf8_lossy(&out.stderr);
    if out.status.code() == Some(1)
        && stderr.contains("error:")
        && !stderr.contains("internal compiler error")
        && !stderr.contains("fatal error:")
    {
        if source.contains("{ dg-require-effective-target dfp }")
            && stderr.contains("decimal floating-point not supported")
        {
            return Outcome::NotApplicable("target lacks decimal floating point");
        }
        if expects_diagnostic(source, &stderr) {
            return Outcome::NotApplicable("expected dg-error diagnostic");
        }
        let mut flags: Vec<_> = source
            .lines()
            .filter(|line| {
                line.contains("{ dg-options ") || line.contains("{ dg-additional-options ")
            })
            .filter(|line| !line.contains("{ target "))
            .filter_map(|line| line.split('"').nth(1))
            .flat_map(str::split_ascii_whitespace)
            .filter(|flag| {
                matches!(
                    *flag,
                    "-std=gnu89"
                        | "-std=gnu17"
                        | "-std=gnu23"
                        | "-std=c89"
                        | "-std=c99"
                        | "-fpermissive"
                        | "-fgnu89-inline"
                        | "-fgimple"
                )
            })
            .collect();
        if source.contains("{ dg-do compile }") {
            // DejaGnu's `compile` stops before the assembler. Some tests
            // deliberately contain placeholder assembly instructions.
            flags.push("-S");
        }
        if stderr.contains("macro 'va_start' requires 2 arguments, but only 1 given") {
            flags.push("-std=gnu23");
        }
        if !flags.is_empty() {
            match run_bounded(gcc.args(flags), TOOL_TIMEOUT) {
                Ok(retry) if retry.status.success() => {
                    return Outcome::NotApplicable("requires different mode/dialect");
                }
                Err(err) => return Outcome::Fail(Stage::Reference, format!("gcc retry: {err}")),
                _ => {}
            }
        }
    }
    Outcome::Fail(Stage::Reference, format!("gcc: {}: {stderr}", out.status))
}

fn compare_execution(reference: &Output, candidate: &Output) -> Outcome {
    if candidate.status != reference.status {
        Outcome::Fail(
            Stage::Runtime,
            format!("{} (expected {})", candidate.status, reference.status),
        )
    } else if candidate.stdout != reference.stdout {
        Outcome::Fail(
            Stage::Runtime,
            format!(
                "stdout mismatch ({} bytes, expected {})",
                candidate.stdout.len(),
                reference.stdout.len()
            ),
        )
    } else {
        Outcome::Pass
    }
}

fn run_case(includes: &std::ffi::OsStr, path: &Path, execute: bool) -> io::Result<Outcome> {
    let source = fs::read(path)?;
    let source = String::from_utf8_lossy(&source);
    if foreign_target(&source) {
        return Ok(Outcome::NotApplicable("foreign DejaGnu target"));
    }
    let dir = Scratch::new()?;
    let mut gcc = dir.command("gcc");
    gcc.args(["-w", "-std=gnu11", "-fno-pie"]).arg(path);
    if execute {
        gcc.args(["-no-pie", "-lm", "-o", "reference"]);
    } else {
        gcc.args(["-c", "-o", "reference.o"]);
    }
    match run_bounded(&mut gcc, TOOL_TIMEOUT) {
        Err(e) => return Ok(Outcome::Fail(Stage::Reference, format!("gcc: {e}"))),
        Ok(out) if !out.status.success() => {
            return Ok(reference_rejection(&mut gcc, &source, &out));
        }
        Ok(_) => {}
    }
    let reference = if execute {
        // This API tests GCC's instrumentation callbacks, not plain C.
        if source.contains(r#"{ dg-options "-finstrument-functions" }"#) {
            return Ok(Outcome::NotApplicable("requires function instrumentation"));
        }
        match dir.execute("./reference") {
            Ok(out) if out.status.success() => Some(out),
            Ok(out) => {
                return Ok(Outcome::Fail(
                    Stage::Reference,
                    format!("reference: {}", out.status),
                ));
            }
            Err(e) => return Ok(Outcome::Fail(Stage::Reference, format!("reference: {e}"))),
        }
    } else {
        if let Err(e) = validate_file(&dir.0.join("reference.o"), Artifact::Object) {
            return Ok(Outcome::Fail(
                Stage::Reference,
                format!("invalid reference.o: {e}"),
            ));
        }
        None
    };
    let result = isolated_compile(&dir, path, includes)?;
    let Some(reference) = reference else {
        return Ok(result);
    };
    if !matches!(result, Outcome::Pass) {
        return Ok(result);
    }
    match run_bounded(
        dir.command("gcc")
            .args(["-no-pie", "gpucc.o", "-lm", "-o", "gpucc"]),
        TOOL_TIMEOUT,
    ) {
        Err(e) => return Ok(Outcome::Fail(Stage::Link, e.to_string())),
        Ok(link) if !link.status.success() => {
            return Ok(Outcome::Fail(
                Stage::Link,
                format!("{}: {}", link.status, String::from_utf8_lossy(&link.stderr)),
            ));
        }
        Ok(_) => {}
    }
    Ok(match dir.execute("./gpucc") {
        Ok(candidate) => compare_execution(&reference, &candidate),
        Err(e) => Outcome::Fail(Stage::Runtime, e.to_string()),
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
    let mut skipped = BTreeMap::new();
    let mut counts = BTreeMap::new();
    let mut errors = BTreeMap::new();
    let verbose = env::var_os("GPUCC_TORTURE_VERBOSE").is_some();
    for (name, result) in cases {
        match result {
            Outcome::Pass => passed += 1,
            Outcome::NotApplicable(reason) => *skipped.entry(reason).or_insert(0usize) += 1,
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
    let excluded: usize = skipped.values().sum();
    let reference_failures = *counts.get(&Stage::Reference).unwrap_or(&0);
    let applicable = cases.len() - excluded - reference_failures;
    let mut ranked: Vec<_> = errors.into_iter().collect();
    ranked.sort_by_key(|(_, names)| Reverse(names.len()));
    println!("\n=== gcc.c-torture/{suite} (GNU11, AArch64) ===");
    println!("Total                                      {}", cases.len());
    println!("Not applicable (upstream exclusions)       {excluded}");
    for (reason, count) in skipped {
        println!("  {reason:<41}{count}");
    }
    println!("Stock GCC reference failures               {reference_failures}");
    assert!(applicable != 0, "no stock gcc successes in {suite}");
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
        (Stage::Runtime, "Runtime/Output Failures"),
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
    if common::pure_sandbox() {
        common::skip_note("gcc.c-torture", "live host corpus disabled in pure sandbox");
        return Ok(());
    }
    if let Some(source) = env::var_os(CHILD_SOURCE) {
        return isolated_child(Path::new(&source));
    }
    if !Path::new(CORPUS).is_dir()
        || common::native_aarch64_gcc().is_none()
        || common::host_tool("prlimit").is_none()
    {
        common::skip_note(
            "gcc.c-torture",
            "requires AArch64 gcc, prlimit and local corpus",
        );
        return Ok(());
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
    let includes = hosted_includes()?;
    let cases = POOL.install(|| {
        names
            .into_par_iter()
            .map(|name| {
                let outcome = run_case(&includes, &root.join(&name), suite == "execute")?;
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

fn test_object() -> Vec<u8> {
    common::compile_to_target(
        &[("tiny.c", "void _start(void) {}")],
        TARGET,
        &SequentialBackend,
    )
    .unwrap()
}

#[test]
fn reject_header_only_and_out_of_bounds_relocatables() {
    let bytes = test_object();
    validate_elf(&bytes, Artifact::Object).unwrap();
    assert!(validate_elf(&bytes[..64], Artifact::Object).is_err());
    let mut header_only = bytes[..64].to_vec();
    header_only[40..48].fill(0); // e_shoff = 0, no section headers even claimed
    header_only[58..64].fill(0);
    assert!(validate_elf(&header_only, Artifact::Object).is_err());

    let file = ElfFile64::<LittleEndian>::parse(&*bytes).unwrap();
    let sections = file.elf_section_table();
    let e = file.endian();
    let (text, _) = sections
        .enumerate()
        .find(|(_, section)| {
            sections
                .section_name(e, section)
                .unwrap()
                .starts_with(b".text")
                && section.sh_size(e) != 0
        })
        .unwrap();
    let mut bad = bytes.clone();
    let offset = file.elf_header().e_shoff(e) as usize + text.0 * 64 + 24;
    bad[offset..offset + 8].copy_from_slice(&(bytes.len() as u64).to_le_bytes());
    assert!(
        ElfFile64::<LittleEndian>::parse(&*bad).is_ok(),
        "lazy parser alone misses bad .text"
    );
    assert!(validate_elf(&bad, Artifact::Object).is_err());

    let mut bad = bytes.clone();
    let (_, symtab) = sections.section_by_name(e, b".symtab").unwrap();
    let name = symtab.sh_offset(e) as usize + 24;
    bad[name..name + 4].fill(0xff); // symbol #1 st_name past .strtab
    assert!(validate_elf(&bad, Artifact::Object).is_err());
}

#[test]
fn reject_non_executable_elf_and_shell_script() -> io::Result<()> {
    use gpucc_ld::{LinkerConfig, RawInput, link_raw_inputs};
    use std::os::unix::fs::PermissionsExt;
    let obj = test_object();
    assert!(validate_elf(&obj, Artifact::Executable).is_err());
    let linked = link_raw_inputs(
        &[RawInput {
            name: "tiny.o".into(),
            bytes: obj,
        }],
        &LinkerConfig::default(),
    )
    .unwrap();
    let mut bytes = linked.bytes;
    validate_elf(&bytes, Artifact::Executable).unwrap();
    bytes[16..18].copy_from_slice(&elf::ET_DYN.to_le_bytes());
    validate_elf(&bytes, Artifact::Executable).unwrap();
    assert!(validate_elf(&bytes[..64], Artifact::Executable).is_err());
    let file = ElfFile64::<LittleEndian>::parse(&*bytes).unwrap();
    let ph = file.elf_header().e_phoff(file.endian()) as usize;
    let mut bad = bytes.clone();
    bad[ph + 32..ph + 40].fill(0xff); // p_filesz extends past EOF
    assert!(validate_elf(&bad, Artifact::Executable).is_err());
    let mut bad = bytes.clone();
    bad[18..20].copy_from_slice(&elf::EM_X86_64.to_le_bytes());
    assert!(validate_elf(&bad, Artifact::Executable).is_err());
    bytes[24..32].fill(0); // executable headers but no entry point
    assert!(validate_elf(&bytes, Artifact::Executable).is_err());

    let dir = Scratch::new()?;
    let path = dir.0.join("gpucc");
    fs::write(&path, "#!/bin/sh\n: > ran-script\nexit 0\n")?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    assert_eq!(
        dir.execute("./gpucc").unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    assert!(!dir.0.join("ran-script").exists());
    Ok(())
}

fn output(status: i32, stdout: &[u8]) -> Output {
    use std::os::unix::process::ExitStatusExt;
    Output {
        status: std::process::ExitStatus::from_raw(status),
        stdout: stdout.to_vec(),
        stderr: vec![],
    }
}

#[test]
fn require_exact_exit_and_bounded_stdout() -> io::Result<()> {
    use std::io::Write;
    let reference = output(0, b"hello\0\xff\n");
    assert!(matches!(
        compare_execution(&reference, &reference),
        Outcome::Pass
    ));
    for bad in [
        output(0, b"hello\0\xfe\n"),
        output(0, b"hello\0\xff"),
        output(1 << 8, &reference.stdout),
    ] {
        assert!(matches!(
            compare_execution(&reference, &bad),
            Outcome::Fail(Stage::Runtime, _)
        ));
    }
    let (reader, mut writer) = UnixStream::pair()?;
    reader.set_nonblocking(true)?;
    writer.write_all(b"!")?;
    let mut bytes = vec![0; OUTPUT_LIMIT];
    assert_eq!(
        capture(&reader, &mut bytes).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    Ok(())
}

#[test]
fn reference_crashes_are_not_target_exclusions() {
    assert!(foreign_target(
        "/* { dg-do compile { target mips*-*-* } } */"
    ));
    assert!(!foreign_target(
        "/* { dg-do compile { target arm*-*-* aarch64*-*-* } } */"
    ));
    assert!(foreign_target(
        r#"/* { dg-skip-if "" { ! { i?86-*-* x86_64-*-* } } } */"#
    ));
    assert!(!foreign_target(r#"/* { dg-skip-if "" { pdp11-*-* } } */"#));
    let expected = r#"/* { dg-error "test error" } */"#;
    assert!(expects_diagnostic(expected, "src.c:1:1: error: test error"));
    assert!(!expects_diagnostic(
        expected,
        "src.c:2:1: error: test error"
    ));
    assert!(!expects_diagnostic(
        expected,
        "src.c:1:1: error: unexpected"
    ));
    let source = "/* { dg-require-effective-target dfp } */";
    let mut gcc = Command::new("not-invoked");
    let mut diag = output(1 << 8, b"");
    diag.stderr = b"error: decimal floating-point not supported for this target".to_vec();
    assert!(matches!(
        reference_rejection(&mut gcc, source, &diag),
        Outcome::NotApplicable(_)
    ));
    assert!(matches!(
        reference_rejection(&mut gcc, "", &diag),
        Outcome::Fail(Stage::Reference, _)
    ));
    for mut failure in [output(11, b""), output(124 << 8, b""), output(1 << 8, b"")] {
        failure.stderr = b"internal compiler error: decimal floating-point not supported".to_vec();
        assert!(matches!(
            reference_rejection(&mut gcc, source, &failure),
            Outcome::Fail(Stage::Reference, _)
        ));
    }
}

#[test]
fn live_stdout_mismatch_and_overflow_fail() -> io::Result<()> {
    if common::native_aarch64_gcc().is_none() {
        common::skip_note("live stdout control", "requires native AArch64 gcc");
        return Ok(());
    }
    let dir = Scratch::new()?;
    for (name, body) in [
        ("reference", "puts(\"good\");"),
        ("candidate", "puts(\"oops\");"),
        (
            "overflow",
            "for (int i = 0; i < 65536; ++i) puts(\"0123456789abcdef\");",
        ),
    ] {
        fs::write(
            dir.0.join("fixture.c"),
            format!("#include <stdio.h>\nint main(void) {{ {body} }}"),
        )?;
        let out = run_bounded(
            dir.command("gcc").args(["fixture.c", "-o", name]),
            TOOL_TIMEOUT,
        )?;
        assert!(out.status.success(), "{out:?}");
    }
    let reference = dir.execute("./reference")?;
    let candidate = dir.execute("./candidate")?;
    assert_eq!(reference.stdout, b"good\n");
    assert_eq!(candidate.stdout, b"oops\n");
    assert!(matches!(
        compare_execution(&reference, &candidate),
        Outcome::Fail(Stage::Runtime, _)
    ));
    assert_eq!(
        dir.execute("./overflow").unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    Ok(())
}
