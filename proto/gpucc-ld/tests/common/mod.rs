//! Shared integration-test helpers: host-tool probes so tests that shell out to `gcc`, `ar` or
//! `readelf` skip (with a `[SKIP]` note) instead of panicking when a tool is absent, e.g. in a
//! pure-sandbox simulation whose `PATH` holds only `cargo` and `rustc`.

#![allow(dead_code)]

pub mod elfkit;

use std::path::Path;

/// `true` when an executable named `tool` is found by scanning `$PATH`.
///
/// This deliberately never spawns a process: these test binaries link executables in-process and
/// then run them, and a `fork` on another test thread while such a file is still open for writing
/// makes that `execve` fail with `ETXTBSY`. A `tool --version` probe would add exactly that fork.
pub fn tool_on_path(tool: &str) -> bool {
    let Some(path) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&path).any(|dir| is_executable_file(&dir.join(tool)))
}

fn is_executable_file(p: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(unix))]
    {
        p.is_file()
    }
}

/// `true` when every host tool in `tools` is on `$PATH`. Otherwise prints a uniform `[SKIP]` note
/// (visible with `--nocapture`) naming the first missing tool, and the caller returns early.
pub fn require_host_tools(test: &str, tools: &[&str]) -> bool {
    match tools.iter().find(|t| !tool_on_path(t)) {
        Some(missing) => {
            eprintln!("[SKIP] {test}: host tool `{missing}` is not on $PATH (pure sandbox?)");
            false
        }
        None => true,
    }
}

/// glibc dynamic loader the live AArch64 tests pass to `--dynamic-linker` (their `PT_INTERP`).
pub const FHS_AARCH64_DYNAMIC_LOADER: &str = "/lib/ld-linux-aarch64.so.1";

/// `true` when the dynamically linked executables the live tests produce can be run here, i.e. the
/// FHS glibc loader they hard-code as `PT_INTERP` exists. A pure Nix build sandbox has no `/lib`
/// (and lays out `libgcc` differently), so `execve` of such a binary fails with `ENOENT`. When it
/// is missing this prints a `[SKIP]` note and the caller skips ONLY the live execution, after its
/// link-time and `readelf` assertions ran.
pub fn require_fhs_dynamic_loader(test: &str) -> bool {
    if Path::new(FHS_AARCH64_DYNAMIC_LOADER).exists() {
        return true;
    }
    eprintln!(
        "[SKIP] {test}: no FHS dynamic loader `{FHS_AARCH64_DYNAMIC_LOADER}` (pure Nix sandbox?) - skipped live execution"
    );
    false
}

/// Run a freshly written test executable, retrying transient `ETXTBSY` (`errno == 26`) caused when
/// a sibling test thread calls `fork()` while this binary's write fd was closing.
pub fn exec_status(bin: &Path) -> std::process::ExitStatus {
    for attempt in 0..200 {
        match std::process::Command::new(bin).status() {
            Ok(st) => return st,
            Err(e) if e.raw_os_error() == Some(26) && attempt < 199 => {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            Err(e) => panic!("failed to execute `{}`: {e}", bin.display()),
        }
    }
    unreachable!()
}

/// Run a freshly written test executable and capture stdout/stderr, retrying transient `ETXTBSY`
/// (`errno == 26`) caused by concurrent sibling test `fork()` calls.
pub fn exec_output(bin: &Path) -> std::process::Output {
    exec_output_args(bin, &[])
}

/// Run a freshly written test executable with arguments and capture stdout/stderr, retrying
/// transient `ETXTBSY` (`errno == 26`) caused by concurrent sibling test `fork()` calls.
pub fn exec_output_args(bin: &Path, args: &[&str]) -> std::process::Output {
    for attempt in 0..200 {
        match std::process::Command::new(bin).args(args).output() {
            Ok(out) => return out,
            Err(e) if e.raw_os_error() == Some(26) && attempt < 199 => {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            Err(e) => panic!("failed to execute `{}`: {e}", bin.display()),
        }
    }
    unreachable!()
}
