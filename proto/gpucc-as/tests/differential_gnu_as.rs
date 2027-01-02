//! Differential tests against the real GNU assembler, plus live execution tests.
//!
//! Every snippet of `tests/corpus/<arch>.txt` is assembled with GNU as and with gpucc-as;
//! section bytes and relocation tuples `(offset, type, symbol, addend)` must be identical.
//! Whole programs under `tests/corpus/programs/` are additionally compared symbol by symbol.
//!
//! All tests here skip (they never fail) when the required tools are missing or when
//! `GPUCC_PURE_SANDBOX=1`; `tests/golden_corpus.rs` checks the same corpus against
//! recorded GNU as output without needing any tool.
//!
//! `GPUCC_AS_BLESS=1 cargo test -p gpucc-as --test differential_gnu_as` re-records the
//! golden files from the installed GNU as.

mod common;

use std::path::Path;
use std::process::Command;
use std::sync::Mutex;

use common::*;
use gpucc_as::{Arch, assemble};

fn ours(src: &str, arch: Arch) -> Result<Obj, String> {
    let bytes = assemble(src, arch).map_err(|e| e.to_string())?;
    parse_elf(&bytes)
}

/// Compare every corpus snippet; returns (compared, skipped for GNU as version, failures).
fn run_corpus(arch: Arch, tool: &Path, corpus: &[Entry], tag: &str) -> (usize, usize, Vec<String>) {
    let dir = scratch(tag);
    let version = gnu_as_version(tool);
    let failures = Mutex::new(Vec::new());
    let golden = Mutex::new(vec![None; corpus.len()]);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    let chunk = corpus.len().div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (t, part) in corpus.chunks(chunk).enumerate() {
            let (dir, failures, golden) = (&dir, &failures, &golden);
            scope.spawn(move || {
                for (k, entry) in part.iter().enumerate() {
                    let idx = t * chunk + k;
                    if let (Some(min), Some(have)) = (entry.min_gas, version)
                        && have < min
                    {
                        continue;
                    }
                    let snippet = &entry.text;
                    let src = snippet_source(snippet);
                    let gnu = match run_gnu_as(tool, dir, &format!("s{idx}"), &src) {
                        Ok(o) => signature(&o),
                        Err(e) => {
                            failures.lock().unwrap().push(format!(
                                "[{idx}] `{snippet}`\n    GNU as rejected the corpus entry: {e}"
                            ));
                            continue;
                        }
                    };
                    golden.lock().unwrap()[idx] = Some(gnu.clone());
                    match ours(&src, arch).map(|o| signature(&o)) {
                        Ok(sig) if sig == gnu => {}
                        Ok(sig) => failures.lock().unwrap().push(format!(
                            "[{idx}] `{snippet}`\n    gnu:  {gnu}\n    ours: {sig}"
                        )),
                        Err(e) => failures.lock().unwrap().push(format!(
                            "[{idx}] `{snippet}`\n    gnu:  {gnu}\n    ours: ERROR {e}"
                        )),
                    }
                }
            });
        }
    });
    let mut failures = failures.into_inner().unwrap();
    failures.sort();
    let golden = golden.into_inner().unwrap();
    let compared = golden.iter().filter(|g| g.is_some()).count();
    if std::env::var("GPUCC_AS_BLESS").is_ok_and(|v| v == "1") {
        let name = if arch == Arch::Aarch64 { "aarch64.golden" } else { "x86_64.golden" };
        assert!(
            golden.iter().all(Option::is_some),
            "cannot bless {name}: GNU as rejected or was too old for some entries"
        );
        let mut text = String::new();
        for (entry, sig) in corpus.iter().zip(&golden) {
            text.push_str(&format!("{}\t=> {}\n", entry.text, sig.as_deref().unwrap_or("")));
        }
        std::fs::write(corpus_path(name), text).expect("write golden file");
        eprintln!("blessed {name} from {}", tool.display());
    }
    let _ = std::fs::remove_dir_all(&dir);
    (compared, corpus.len() - compared - failures.len().min(corpus.len() - compared), failures)
}

fn differential(arch: Arch, corpus_file: &str, tag: &str) {
    let Some(tool) = gnu_as(arch) else {
        eprintln!("SKIP {tag}: GNU as for {arch:?} not available (or GPUCC_PURE_SANDBOX=1)");
        return;
    };
    let corpus = load_corpus(corpus_file);
    assert!(corpus.len() >= 300, "corpus must hold at least 300 forms, has {}", corpus.len());
    let (n, skipped, failures) = run_corpus(arch, &tool, &corpus, tag);
    if !failures.is_empty() {
        let report = failures.join("\n");
        let path = std::env::temp_dir().join(format!("gpucc-as-{tag}-failures.txt"));
        let _ = std::fs::write(&path, &report);
        let shown: Vec<&str> = failures.iter().take(25).map(String::as_str).collect();
        panic!(
            "{} of {} corpus entries differ from {} (full report: {}):\n{}",
            failures.len(),
            corpus.len(),
            tool.display(),
            path.display(),
            shown.join("\n")
        );
    }
    assert!(n >= 300, "only {n} forms were compared against GNU as");
    eprintln!(
        "{tag}: {n} instruction forms identical to {} ({skipped} skipped: need a newer GNU as)",
        tool.display()
    );
}

#[test]
fn aarch64_corpus_matches_gnu_as() {
    differential(Arch::Aarch64, "aarch64.txt", "diff-aarch64");
}

#[test]
fn x86_64_corpus_matches_gnu_as() {
    differential(Arch::X86_64, "x86_64.txt", "diff-x86_64");
}

/// Human-readable list of section and symbol differences between two objects.
fn describe_differences(mine: &Obj, gnu: &Obj) -> Vec<String> {
    let clip = |s: &str| if s.len() > 400 { format!("{}...", &s[..400]) } else { s.to_string() };
    let mut out = Vec::new();
    let (a, b) = (signature(mine), signature(gnu));
    let (a, b): (Vec<&str>, Vec<&str>) = (a.split(' ').collect(), b.split(' ').collect());
    for part in &b {
        if !a.contains(part) {
            let name = part.split('[').next().unwrap_or("");
            let other = a.iter().find(|p| p.split('[').next() == Some(name));
            out.push(format!(
                "section {name}:\n    gnu:  {}\n    ours: {}",
                clip(part),
                other.map_or("<missing>".to_string(), |o| clip(o))
            ));
        }
    }
    for part in &a {
        let name = part.split('[').next().unwrap_or("");
        if !b.iter().any(|p| p.split('[').next() == Some(name)) {
            out.push(format!("section {name} only in ours: {}", clip(part)));
        }
    }
    let (sa, sb) = (symbol_set(mine), symbol_set(gnu));
    for s in &sb {
        if !sa.contains(s) {
            out.push(format!("symbol only in gnu:  {s:?}"));
        }
    }
    for s in &sa {
        if !sb.contains(s) {
            out.push(format!("symbol only in ours: {s:?}"));
        }
    }
    out.retain(|d| !d.starts_with("section symtab"));
    out
}

/// AArch64 GNU as 2.46 keeps local STT_FUNC names where 2.42 and gpucc-as
/// use `.text.* + offset`. Translate only the GNU reference to the older spelling;
/// gpucc-as must still emit the exact section-relative tuple and symbol table.
fn canonicalize_gnu_local_functions(gnu: &mut Obj) {
    use object::elf::{R_AARCH64_ABS64, R_AARCH64_CALL26, STB_LOCAL, STT_FUNC};

    for sec in &mut gnu.sections {
        for (_, ty, name, addend) in &mut sec.relocs {
            if matches!(*ty, R_AARCH64_ABS64 | R_AARCH64_CALL26)
                && let Some(sym) = gnu.symbols.iter().find(|s| {
                    s.bind == STB_LOCAL
                        && s.ty == STT_FUNC
                        && s.name == *name
                        && s.section.starts_with(".text.")
                })
            {
                name.clone_from(&sym.section);
                *addend = addend.wrapping_add(sym.value as i64);
            }
        }
    }
}

#[test]
fn aarch64_local_function_relocation_spelling() {
    use object::elf::{R_AARCH64_ABS64, R_AARCH64_CALL26, R_AARCH64_JUMP26};

    let mine = ours(
        r#"
        .section .text.f,"ax",@progbits
        nop
        .type f,%function
    f:  ret
        .globl g
        .type g,%function
    g:  ret
        .text
        bl f
        bl g
        .data
        .quad f+2, g
        "#,
        Arch::Aarch64,
    )
    .unwrap();
    let text = mine.sections.iter().position(|s| s.name == ".text").unwrap();
    let data = mine.sections.iter().position(|s| s.name == ".data").unwrap();
    assert_eq!(
        mine.sections[text].relocs,
        [(0, R_AARCH64_CALL26, ".text.f".to_owned(), 4), (4, R_AARCH64_CALL26, "g".to_owned(), 0)]
    );
    assert_eq!(
        mine.sections[data].relocs,
        [(0, R_AARCH64_ABS64, ".text.f".to_owned(), 6), (8, R_AARCH64_ABS64, "g".to_owned(), 0)]
    );
    // Simulate 2.46 with a nonzero symbol value and addend. The global must not change.
    let mut gnu = mine.clone();
    gnu.sections[text].relocs[0] = (0, R_AARCH64_CALL26, "f".to_owned(), 0);
    gnu.sections[data].relocs[0] = (0, R_AARCH64_ABS64, "f".to_owned(), 2);
    canonicalize_gnu_local_functions(&mut gnu);
    assert!(describe_differences(&mine, &gnu).is_empty());
    // Wrong addends and unrelated relocation kinds must remain visible.
    gnu.sections[data].relocs[0].3 += 1;
    assert!(!describe_differences(&mine, &gnu).is_empty());
    gnu.sections[text].relocs[0] = (0, R_AARCH64_JUMP26, "f".to_owned(), 0);
    canonicalize_gnu_local_functions(&mut gnu);
    assert_eq!(gnu.sections[text].relocs[0], (0, R_AARCH64_JUMP26, "f".to_owned(), 0));
}

/// Whole translation units: sections, relocations and the symbol table must agree.
fn programs(arch: Arch, suffix: &str, tag: &str) {
    let Some(tool) = gnu_as(arch) else {
        eprintln!("SKIP {tag}: GNU as for {arch:?} not available (or GPUCC_PURE_SANDBOX=1)");
        return;
    };
    let dir = scratch(tag);
    let named_local_functions =
        arch == Arch::Aarch64 && gnu_as_version(&tool).is_some_and(|v| v >= (2, 46));
    let mut count = 0;
    let mut entries: Vec<_> = std::fs::read_dir(corpus_path("programs"))
        .expect("programs directory")
        .map(|e| e.expect("dir entry").path())
        .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().ends_with(suffix)))
        .collect();
    entries.sort();
    for path in entries {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let src = std::fs::read_to_string(&path).expect("read program");
        let mut gnu = run_gnu_as(&tool, &dir, "prog", &src)
            .unwrap_or_else(|e| panic!("GNU as rejected {name}: {e}"));
        if named_local_functions {
            canonicalize_gnu_local_functions(&mut gnu);
        }
        let mine = ours(&src, arch).unwrap_or_else(|e| panic!("gpucc-as rejected {name}:\n{e}"));
        let diffs = describe_differences(&mine, &gnu);
        assert!(diffs.is_empty(), "{name} differs from {}:\n{}", tool.display(), diffs.join("\n"));
        count += 1;
    }
    assert!(count > 0, "no `*{suffix}` programs found");
    let _ = std::fs::remove_dir_all(&dir);
    eprintln!("{tag}: {count} programs identical to {}", tool.display());
}

#[test]
fn aarch64_programs_match_gnu_as() {
    programs(Arch::Aarch64, ".aarch64.s", "prog-aarch64");
}

#[test]
fn x86_64_programs_match_gnu_as() {
    programs(Arch::X86_64, ".x86_64.s", "prog-x86_64");
}

const LIVE_C: &str = r#"
#include <stdint.h>
#include <stdio.h>
#include <pthread.h>

extern uint64_t gas_fetch_add(uint64_t *p, uint64_t v);
extern uint64_t gas_read_counter(void);
extern uint64_t gas_call_back(uint64_t (*f)(uint64_t), uint64_t x);
extern uint64_t gas_table_sum(void);
extern uint32_t gas_counter32;

static uint64_t shared;

static uint64_t triple(uint64_t x) { return 3 * x; }

static void *worker(void *arg) {
    (void)arg;
    for (int i = 0; i < 100000; i++) gas_fetch_add(&shared, 1);
    return 0;
}

int main(void) {
    uint64_t v = 40;
    uint64_t old = gas_fetch_add(&v, 2);
    if (old != 40 || v != 42) { printf("FAIL fetch_add %lu %lu\n", (unsigned long)old, (unsigned long)v); return 1; }

    pthread_t t[4];
    for (int i = 0; i < 4; i++) pthread_create(&t[i], 0, worker, 0);
    for (int i = 0; i < 4; i++) pthread_join(t[i], 0);
    if (shared != 400000) { printf("FAIL atomic %lu\n", (unsigned long)shared); return 1; }

    uint64_t a = gas_read_counter();
    for (volatile int i = 0; i < 1000000; i++) { }
    uint64_t b = gas_read_counter();
    if (b <= a) { printf("FAIL counter %lu %lu\n", (unsigned long)a, (unsigned long)b); return 1; }

    if (gas_call_back(triple, 14) != 43) { printf("FAIL callback\n"); return 1; }
    if (gas_table_sum() != 1 + 2 + 3 + 4) { printf("FAIL table\n"); return 1; }
    if (gas_counter32 != 7) { printf("FAIL data %u\n", gas_counter32); return 1; }
    printf("OK %lu\n", (unsigned long)shared);
    return 0;
}
"#;

const LIVE_AARCH64_S: &str = r#"
// Atomic fetch-add (LL/SC loop), generic timer read, C callback, PC-relative data.
	.section .rodata
	.p2align 3
.Ltable:
	.quad	1, 2, 3, 4
.Ltable_end:

	.text
	.p2align 2
	.globl	gas_fetch_add
	.type	gas_fetch_add, %function
gas_fetch_add:			// x0 = uint64_t *p, x1 = v; returns the old value
1:	ldaxr	x2, [x0]
	add	x3, x2, x1
	stlxr	w4, x3, [x0]
	cbnz	w4, 1b
	mov	x0, x2
	ret
	.size	gas_fetch_add, .-gas_fetch_add

	.globl	gas_read_counter
	.type	gas_read_counter, %function
gas_read_counter:
	isb
	mrs	x0, cntvct_el0
	ret
	.size	gas_read_counter, .-gas_read_counter

	.globl	gas_call_back
	.type	gas_call_back, %function
gas_call_back:			// x0 = f, x1 = x; returns f(x) + 1
	stp	x29, x30, [sp, #-16]!
	mov	x29, sp
	mov	x9, x0
	mov	x0, x1
	blr	x9
	add	x0, x0, #1
	ldp	x29, x30, [sp], #16
	ret
	.size	gas_call_back, .-gas_call_back

	.globl	gas_table_sum
	.type	gas_table_sum, %function
gas_table_sum:
	adrp	x1, .Ltable
	add	x1, x1, :lo12:.Ltable
	mov	x0, #0
	mov	w2, #(.Ltable_end - .Ltable) / 8
2:	ldr	x3, [x1], #8
	add	x0, x0, x3
	subs	w2, w2, #1
	b.ne	2b
	adrp	x4, gas_counter32
	ldr	w5, [x4, :lo12:gas_counter32]
	add	w5, w5, #2
	str	w5, [x4, :lo12:gas_counter32]
	ret
	.size	gas_table_sum, .-gas_table_sum

	.data
	.globl	gas_counter32
	.type	gas_counter32, %object
	.p2align 2
gas_counter32:
	.word	5
	.size	gas_counter32, 4
"#;

const LIVE_X86_64_S: &str = r#"
# Atomic fetch-add (lock xadd), TSC read, C callback, RIP-relative data.
	.text
	.globl	gas_fetch_add
	.type	gas_fetch_add, @function
gas_fetch_add:
	movq	%rsi, %rax
	lock xaddq %rax, (%rdi)
	ret
	.size	gas_fetch_add, .-gas_fetch_add

	.globl	gas_read_counter
	.type	gas_read_counter, @function
gas_read_counter:
	lfence
	rdtsc
	shlq	$32, %rdx
	orq	%rdx, %rax
	ret
	.size	gas_read_counter, .-gas_read_counter

	.globl	gas_call_back
	.type	gas_call_back, @function
gas_call_back:
	pushq	%rbp
	movq	%rsp, %rbp
	movq	%rdi, %rax
	movq	%rsi, %rdi
	call	*%rax
	incq	%rax
	popq	%rbp
	ret
	.size	gas_call_back, .-gas_call_back

	.globl	gas_table_sum
	.type	gas_table_sum, @function
gas_table_sum:
	leaq	.Ltable(%rip), %rsi
	xorl	%eax, %eax
	movl	$(.Ltable_end - .Ltable) / 8, %ecx
2:	addq	(%rsi), %rax
	addq	$8, %rsi
	decl	%ecx
	jne	2b
	addl	$2, gas_counter32(%rip)
	ret
	.size	gas_table_sum, .-gas_table_sum

	.section .rodata
	.p2align 3
.Ltable:
	.quad	1, 2, 3, 4
.Ltable_end:

	.data
	.globl	gas_counter32
	.type	gas_counter32, @object
	.p2align 2
gas_counter32:
	.long	5
	.size	gas_counter32, 4
"#;

/// Assemble `asm` with gpucc-as, link it with a C driver using `cc`, and run the result.
fn live(tag: &str, arch: Arch, asm: &str, cc: &Path, runner: Option<&Path>) {
    let dir = scratch(tag);
    let obj = dir.join("asm.o");
    let c = dir.join("main.c");
    let exe = dir.join("live");
    std::fs::write(&obj, assemble(asm, arch).unwrap_or_else(|e| panic!("assembly failed:\n{e}")))
        .expect("write object");
    std::fs::write(&c, LIVE_C).expect("write C driver");
    let link = Command::new(cc)
        .args(["-O1", "-pthread", "-o"])
        .arg(&exe)
        .arg(&c)
        .arg(&obj)
        .output()
        .expect("run C compiler");
    assert!(
        link.status.success(),
        "linking the gpucc-as object failed:\n{}",
        String::from_utf8_lossy(&link.stderr)
    );
    let stderr = String::from_utf8_lossy(&link.stderr);
    assert!(
        !stderr.contains("executable stack"),
        "linker complained about an executable stack:\n{stderr}"
    );
    let run = match runner {
        Some(r) => Command::new(r).arg(&exe).output(),
        None => Command::new(&exe).output(),
    }
    .expect("run linked program");
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success() && stdout.starts_with("OK 400000"),
        "live program failed: status {:?}\nstdout: {stdout}\nstderr: {}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    let _ = std::fs::remove_dir_all(&dir);
    eprintln!("{tag}: linked with {} and executed: {}", cc.display(), stdout.trim());
}

/// Live ARM64 test: LL/SC atomic fetch-add under 4 threads, `cntvct_el0` read, a function
/// called from C that calls back into C, and data relocations — linked by gcc and executed.
#[test]
fn live_aarch64_atomics_timer_and_c_call() {
    if pure_sandbox() {
        eprintln!("SKIP live-aarch64: GPUCC_PURE_SANDBOX=1");
        return;
    }
    if !cfg!(all(target_arch = "aarch64", target_os = "linux")) {
        eprintln!("SKIP live-aarch64: host is not aarch64 Linux");
        return;
    }
    let Some(cc) = find_on_path("gcc").or_else(|| find_on_path("cc")) else {
        eprintln!("SKIP live-aarch64: no gcc/cc on PATH");
        return;
    };
    live("live-aarch64", Arch::Aarch64, LIVE_AARCH64_S, &cc, None);
}

/// Live x86-64 test: natively on an x86-64 host, or with a cross gcc plus `qemu-x86_64`.
#[test]
fn live_x86_64_atomics_timer_and_c_call() {
    if pure_sandbox() {
        eprintln!("SKIP live-x86_64: GPUCC_PURE_SANDBOX=1");
        return;
    }
    if cfg!(all(target_arch = "x86_64", target_os = "linux")) {
        let Some(cc) = find_on_path("gcc").or_else(|| find_on_path("cc")) else {
            eprintln!("SKIP live-x86_64: no gcc/cc on PATH");
            return;
        };
        live("live-x86_64", Arch::X86_64, LIVE_X86_64_S, &cc, None);
        return;
    }
    let cc = ["x86_64-unknown-linux-gnu-gcc", "x86_64-linux-gnu-gcc"].into_iter().find_map(find_on_path);
    let (Some(cc), Some(qemu)) = (cc, find_on_path("qemu-x86_64")) else {
        eprintln!("SKIP live-x86_64: needs an x86-64 cross gcc and qemu-x86_64 on PATH");
        return;
    };
    live("live-x86_64", Arch::X86_64, LIVE_X86_64_S, &cc, Some(&qemu));
}
