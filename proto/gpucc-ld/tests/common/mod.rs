//! Shared integration-test helpers: host-tool probes so tests that shell out to `gcc`, `ar` or
//! `readelf` skip (with a `[SKIP]` note) instead of panicking when a tool is absent, e.g. in a
//! pure-sandbox simulation whose `PATH` holds only `cargo` and `rustc`.

#![allow(dead_code)]

use std::process::{Command, Stdio};

/// `true` when `tool --version` can be spawned from `$PATH` and exits successfully.
pub fn tool_runs(tool: &str) -> bool {
    Command::new(tool)
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// `true` when every host tool in `tools` runs. Otherwise prints a uniform `[SKIP]` note (visible
/// with `--nocapture`) naming the first missing tool, and the caller returns early.
pub fn require_host_tools(test: &str, tools: &[&str]) -> bool {
    match tools.iter().find(|t| !tool_runs(t)) {
        Some(missing) => {
            eprintln!("[SKIP] {test}: host tool `{missing}` is not runnable from $PATH (pure sandbox?)");
            false
        }
        None => true,
    }
}
