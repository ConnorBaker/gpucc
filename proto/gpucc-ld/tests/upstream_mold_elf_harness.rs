//! Native AArch64 mold ELF conformance. Run the full scoreboard with
//! `cargo test --release -p gpucc-ld --test upstream_mold_elf_harness -- --ignored --nocapture`.
//! Upstream scripts and common.inc are read only. All script paths, including
//! `./mold`, `-B.` and `out/test`, resolve in a fresh private directory per case.
//! Set `GPUCC_MOLD_VERBOSE=1` to also see per-script outcomes.

mod common;

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::env;
use std::ffi::OsString;
use std::fs;
use std::io;
use std::os::unix::fs::{DirBuilderExt, PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;

const CORPUS: &str = "/home/connorbaker/Packages/mold/tests/elf";
const LD: &str = env!("CARGO_BIN_EXE_gpucc-ld");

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
        for stub in ["ld", "ld.lld", "mold"] {
            symlink(LD, self.0.join(stub))?;
        }
        Ok(())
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
        // GCC injects -plugin even for non-LTO links. Disable only that implicit
        // plugin on -B. links: don't drop any linker arguments or change the
        // scripts' host/reference links, explicit LTO or plugin choices.
        let wrapper = r#"#!/usr/bin/env bash
PATH=${PATH#*:}
case ${0##*/} in cc|gcc) compiler=gcc;; *) compiler=g++;; esac
case " $* " in
  *' -flto'*|*' -fuse-linker-plugin '*|*' -fno-use-linker-plugin '*) ;;
  *' -B. '*) set -- -fno-use-linker-plugin "$@" ;;
esac
exec "$compiler" "$@"
"#;
        for alias in ["cc", "gcc", "c++", "g++"] {
            let file = dir.0.join(alias);
            fs::write(&file, wrapper)?;
            fs::set_permissions(&file, fs::Permissions::from_mode(0o700))?;
        }
        // Nix's compiler runtime isn't in the FHS loader search path. Include
        // only the toolchain's libdir, not $t (that would mask DSO path bugs).
        let runtime = Command::new("g++")
            .current_dir(&dir.0)
            .env("TMPDIR", &dir.0)
            .arg("-print-file-name=libstdc++.so.6")
            .output()?;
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
            .env("RAYON_NUM_THREADS", "1"); // parallel across scripts, not within each ld
        // Do not put FHS libc on the search path of a Nix-built gpucc-ld.
        if self.runtime.starts_with("/nix/store") {
            cmd.env("LD_LIBRARY_PATH", self.runtime.parent().unwrap());
        }
        cmd
    }

    fn verify_ld(&self) -> io::Result<()> {
        let dir = Scratch::new()?;
        symlink(LD, dir.0.join("ld"))?;
        for cc in ["cc", "c++"] {
            let probe = self
                .command(cc, &dir)
                .args(["-B.", "-print-prog-name=ld"])
                .output()?;
            assert!(probe.status.success(), "{cc} linker probe: {probe:?}");
            let selected = dir.0.join(String::from_utf8_lossy(&probe.stdout).trim());
            assert_eq!(
                selected.canonicalize()?,
                fs::canonicalize(LD)?,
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

fn classify(out: &Output) -> Outcome {
    let stdout = String::from_utf8_lossy(&out.stdout);
    if out.status.success() {
        if stdout.trim_end().ends_with("skipped") {
            Outcome::Skipped
        } else {
            Outcome::Pass
        }
    } else if out.status.code() == Some(124) {
        Outcome::Fail("timeout (10s)".into())
    } else {
        Outcome::Fail(signature(&stdout, &String::from_utf8_lossy(&out.stderr)))
    }
}

fn run_case(tools: &Tools, name: &str) -> io::Result<Outcome> {
    // Match mold's tests/lib.rs::matches_target, before running any shell code.
    if name.starts_with("arch-") && !name.starts_with("arch-aarch64-") {
        return Ok(Outcome::ForeignArch);
    }
    let dir = Scratch::new()?;
    dir.stage(name)?;
    let out = tools
        .command("timeout", &dir)
        .args(["-k", "1s", "10s", "bash"])
        .arg(format!("tests/elf/{name}"))
        .output()?;
    let mut outcome = classify(&out);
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
        "SKIPPED                          {} ({foreign} foreign arch, {skipped} upstream skip)",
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
    if env::var_os("GPUCC_PURE_SANDBOX").is_some()
        || !cfg!(all(target_arch = "aarch64", target_os = "linux"))
        || !Path::new(CORPUS).is_dir()
        || !common::require_host_tools(
            "upstream mold ELF",
            &[
                "timeout", "bash", "gcc", "g++", "ar", "readelf", "objdump", "objcopy", "nm",
                "strip", "grep", "sed", "awk", "file", "python3",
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
