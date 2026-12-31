//! Tool-free regression test: every corpus snippet must assemble to exactly what GNU as
//! produced when `tests/corpus/<arch>.golden` was recorded (section bytes, relocation
//! tuples and symbol table).
//!
//! Unlike `differential_gnu_as.rs` this needs no external program, so it also runs
//! inside the Nix sandbox. Re-record the golden files with
//! `GPUCC_AS_BLESS=1 cargo test -p gpucc-as --test differential_gnu_as`.

mod common;

use common::*;
use gpucc_as::{Arch, assemble};

fn check(arch: Arch, corpus_file: &str, golden_file: &str) {
    let corpus = load_corpus(corpus_file);
    assert!(corpus.len() >= 300, "corpus must hold at least 300 forms, has {}", corpus.len());
    let golden = std::fs::read_to_string(corpus_path(golden_file)).expect("read golden file");
    let golden: Vec<&str> = golden.lines().collect();
    assert_eq!(
        golden.len(),
        corpus.len(),
        "{golden_file} is out of date with {corpus_file}: re-record it (GPUCC_AS_BLESS=1)"
    );
    let mut failures = Vec::new();
    for (idx, (entry, line)) in corpus.iter().zip(&golden).enumerate() {
        let (snippet, want) = line.split_once("\t=> ").expect("golden line `snippet\\t=> signature`");
        assert_eq!(
            snippet, entry.text,
            "{golden_file} entry {idx} does not match {corpus_file}: re-record it (GPUCC_AS_BLESS=1)"
        );
        let got = assemble(&snippet_source(&entry.text), arch)
            .map_err(|e| e.to_string())
            .and_then(|bytes| parse_elf(&bytes))
            .map(|obj| signature(&obj));
        match got {
            Ok(sig) if sig == want => {}
            Ok(sig) => failures.push(format!("[{idx}] `{snippet}`\n    gnu:  {want}\n    ours: {sig}")),
            Err(e) => failures.push(format!("[{idx}] `{snippet}`\n    gnu:  {want}\n    ours: ERROR {e}")),
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} corpus entries differ from the recorded GNU as output:\n{}",
        failures.len(),
        corpus.len(),
        failures.iter().take(25).cloned().collect::<Vec<_>>().join("\n")
    );
}

#[test]
fn aarch64_corpus_matches_recorded_gnu_as_output() {
    check(Arch::Aarch64, "aarch64.txt", "aarch64.golden");
}

#[test]
fn x86_64_corpus_matches_recorded_gnu_as_output() {
    check(Arch::X86_64, "x86_64.txt", "x86_64.golden");
}

/// The corpus is only meaningful if it is broad: count distinct mnemonics too.
#[test]
fn corpora_cover_many_distinct_mnemonics() {
    for (file, min) in [("aarch64.txt", 120), ("x86_64.txt", 120)] {
        let mut mnemonics = std::collections::BTreeSet::new();
        for entry in load_corpus(file) {
            for stmt in snippet_source(&entry.text).split([';', '\n']) {
                let stmt = stmt.rsplit(':').next().unwrap_or("").trim();
                if let Some(word) = stmt.split_whitespace().next()
                    && !word.starts_with('.')
                {
                    mnemonics.insert(word.to_ascii_lowercase());
                }
            }
        }
        assert!(mnemonics.len() >= min, "{file}: only {} distinct mnemonics", mnemonics.len());
    }
}
