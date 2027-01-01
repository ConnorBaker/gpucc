//! `--symbol-ordering-file`, x86-64 `SHF_X86_64_LARGE` sections and build-system flags.
//!
//! 1. `--symbol-ordering-file` (`=` and separate-argument forms): sections ranked inside each
//!    output section, unknown / garbage-collected names ignored, with `--gc-sections`, `--icf`,
//!    `.eh_frame_hdr` and AArch64 range-extension veneers.
//! 2. `SHF_X86_64_LARGE` (`.lrodata` / `.ldata` / `.lbss`): post-`.bss` high-VMA `PT_LOAD`s next
//!    to `--fatbin-after-bss`, reached through 64-bit relocations only.
//! 3. `-z defs` / `--no-undefined`, `--[no-]allow-shlib-undefined`, `--unresolved-symbols=`,
//!    `-z muldefs` / `--allow-multiple-definition`, `-Map`, and the accepted no-op flags.
//!
//! The synthetic tests need no host tool (they run in the pure sandbox). The live tests use
//! `gcc` + GNU `ld` on an AArch64 host and a cross compiler + `qemu-x86_64` for x86-64, and
//! print `[SKIP]` when a tool is missing.

mod common;

use std::fs;
use std::path::{Path, PathBuf};

use common::elfkit::*;
use gpucc_ld::elf::*;
use gpucc_ld::{
    link_raw_inputs, IcfMode, LinkError, LinkOutput, LinkerConfig, OutputKind, RawInput,
    UnresolvedSymbolsPolicy,
};

const SUITE: &str = "gpucc-ld-ordering-large-flags-test";

const A64_BL: u32 = 0x9400_0000;
const A64_RET: u32 = 0xd65f_03c0;
const A64_NOP: u32 = 0xd503_201f;
const AX: u64 = SHF_ALLOC | SHF_EXECINSTR;
const WA: u64 = SHF_ALLOC | SHF_WRITE;

fn a64(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn raw(name: &str, bytes: Vec<u8>) -> RawInput {
    RawInput {
        name: name.to_string(),
        bytes,
    }
}

fn link(inputs: &[RawInput], config: &LinkerConfig) -> Result<LinkOutput, LinkError> {
    link_raw_inputs(inputs, config)
}

fn link_ok(inputs: &[RawInput], config: &LinkerConfig) -> (LinkOutput, Elf) {
    let out = link(inputs, config).unwrap_or_else(|e| panic!("link failed: {e}"));
    let elf = Elf::parse(&out.bytes);
    (out, elf)
}

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

/// `true` when the listed symbols have strictly increasing addresses.
fn ascending(elf: &Elf, syms: &[&str]) -> bool {
    syms.windows(2).all(|w| elf.sym(w[0]).value < elf.sym(w[1]).value)
}

fn a64_bl_target(elf: &Elf, pc: u64) -> u64 {
    let insn = elf.u32_at(pc);
    assert_eq!(insn & 0xfc00_0000, A64_BL, "bl at {pc:#x}");
    let imm = ((insn & 0x03ff_ffff) as i64) << 38 >> 38;
    (pc as i64 + imm * 4) as u64
}

// ============================================================
// 1. --symbol-ordering-file
// ============================================================

/// `_start` (in `.text`) calls `a`, `b`, `c`, `b2` and points at `x`, `y`, `p`, `q`.
/// `b` / `b2` are byte-identical; `dead` is unreferenced.
fn ordering_obj() -> ObjBuilder {
    let mut o = ObjBuilder::aarch64();
    let mut code = a64(&[A64_BL, A64_BL, A64_BL, A64_BL, A64_RET, A64_NOP]);
    code.extend_from_slice(&[0u8; 32]); // literal pool: &x, &y, &p, &q
    let text = o.sec(".text", AX, 8, &code);
    let sa = o.sec(".text.a", AX, 4, &a64(&[A64_NOP, A64_RET]));
    let sb = o.sec(".text.b", AX, 4, &a64(&[A64_NOP, A64_NOP, A64_RET]));
    let sb2 = o.sec(".text.b2", AX, 4, &a64(&[A64_NOP, A64_NOP, A64_RET]));
    let sc = o.sec(".text.c", AX, 4, &a64(&[A64_NOP, A64_NOP, A64_NOP, A64_RET]));
    let sdead = o.sec(".text.dead", AX, 4, &a64(&[A64_RET]));
    let dx = o.sec(".data.x", WA, 8, &[0x11; 8]);
    let dy = o.sec(".data.y", WA, 8, &[0x22; 8]);
    let rp = o.sec(".rodata.p", SHF_ALLOC, 8, &[0x33; 8]);
    let rq = o.sec(".rodata.q", SHF_ALLOC, 8, &[0x44; 8]);
    o.def("_start", STB_GLOBAL, STT_FUNC, text, 0, 24);
    let a = o.def("a", STB_GLOBAL, STT_FUNC, sa, 0, 8);
    let b = o.def("b", STB_GLOBAL, STT_FUNC, sb, 0, 12);
    let b2 = o.def("b2", STB_GLOBAL, STT_FUNC, sb2, 0, 12);
    let c = o.def("c", STB_GLOBAL, STT_FUNC, sc, 0, 16);
    o.def("dead", STB_GLOBAL, STT_FUNC, sdead, 0, 4);
    let x = o.def("x", STB_GLOBAL, STT_OBJECT, dx, 0, 8);
    let y = o.def("y", STB_GLOBAL, STT_OBJECT, dy, 0, 8);
    let p = o.def("p", STB_GLOBAL, STT_OBJECT, rp, 0, 8);
    // A file-local symbol is ranked by name too.
    let q = o.def("q", STB_LOCAL, STT_OBJECT, rq, 0, 8);
    for (i, sym) in [a, b, c, b2].into_iter().enumerate() {
        o.reloc(text, 4 * i as u64, sym, R_AARCH64_CALL26, 0);
    }
    for (i, sym) in [x, y, p, q].into_iter().enumerate() {
        o.reloc(text, 24 + 8 * i as u64, sym, R_AARCH64_ABS64, 0);
    }
    o
}

const ORDER: [&str; 7] = ["c", "y", "no_such_symbol", "dead", "a", "q", "b2"];

#[test]
fn symbol_ordering_ranks_sections_per_output_section() {
    let inputs = [raw("order.o", ordering_obj().build())];

    // Baseline: link order.
    let (_, base) = link_ok(&inputs, &LinkerConfig::default());
    assert!(ascending(&base, &["_start", "a", "b", "b2", "c", "dead"]));
    assert!(ascending(&base, &["x", "y"]) && ascending(&base, &["p", "q"]));

    // Ranked sections first, in file order; the rest keep link order behind them. Unknown
    // names are ignored. Each output section is ordered on its own.
    let ordered_cfg = LinkerConfig {
        symbol_ordering: names(&ORDER),
        ..LinkerConfig::default()
    };
    let (_, elf) = link_ok(&inputs, &ordered_cfg);
    assert!(ascending(&elf, &["c", "dead", "a", "b2", "_start", "b"]));
    assert!(ascending(&elf, &["y", "x"]) && ascending(&elf, &["q", "p"]));
    assert_eq!(elf.sym("c").value, elf.sec(".text").unwrap().addr, "first ranked symbol leads .text");
    // The relocated code still reaches everything.
    let start = elf.sym("_start").value;
    for (i, callee) in ["a", "b", "c", "b2"].into_iter().enumerate() {
        assert_eq!(a64_bl_target(&elf, start + 4 * i as u64), elf.sym(callee).value, "{callee}");
    }
    for (i, obj) in ["x", "y", "p", "q"].into_iter().enumerate() {
        assert_eq!(elf.u64_at(start + 24 + 8 * i as u64), elf.sym(obj).value, "&{obj}");
    }

    // `--gc-sections`: a ranked but collected section simply vanishes.
    let gc_cfg = LinkerConfig {
        gc_sections: true,
        ..ordered_cfg.clone()
    };
    let (_, gc) = link_ok(&inputs, &gc_cfg);
    assert!(gc.try_sym("dead").is_none());
    assert!(ascending(&gc, &["c", "a", "b2", "_start", "b"]));

    // `--icf`: `b2` folds into `b`; the kept copy inherits `b2`'s rank.
    let icf_cfg = LinkerConfig {
        icf: IcfMode::All,
        ..gc_cfg
    };
    let (out, icf) = link_ok(&inputs, &icf_cfg);
    assert!(out.stats.icf_folded_sections >= 1);
    assert_eq!(icf.sym("b").value, icf.sym("b2").value);
    assert!(ascending(&icf, &["c", "a", "b", "_start"]));

    // An ordering naming nothing that exists changes nothing.
    let noop_cfg = LinkerConfig {
        symbol_ordering: names(&["nothing", "here"]),
        ..LinkerConfig::default()
    };
    assert_eq!(link_ok(&inputs, &noop_cfg).0.bytes, link_ok(&inputs, &LinkerConfig::default()).0.bytes);
}

#[test]
fn symbol_ordering_cli_equals_and_separate_argument_forms() {
    let dir = test_dir(SUITE, "ordering-cli");
    let obj = dir.join("order.o");
    fs::write(&obj, ordering_obj().build()).unwrap();
    let ord = dir.join("order.txt");
    fs::write(&ord, "# hot path first\nc\n  y  \n\nno_such_symbol\ndead # collected\na\nq\nb2\nc\n").unwrap();

    let (out_eq, out_sep, out_plain) = (dir.join("eq"), dir.join("sep"), dir.join("plain"));
    gpucc_ld(&[&format!("--symbol-ordering-file={}", ord.display()), s(&obj), "-o", s(&out_eq)]);
    gpucc_ld(&["--symbol-ordering-file", s(&ord), s(&obj), "-o", s(&out_sep)]);
    gpucc_ld(&[s(&obj), "-o", s(&out_plain)]);
    let (eq, sep, plain) = (fs::read(&out_eq).unwrap(), fs::read(&out_sep).unwrap(), fs::read(&out_plain).unwrap());
    assert_eq!(eq, sep, "both option forms give the same output");
    assert_ne!(eq, plain);
    let elf = Elf::parse(&eq);
    assert!(ascending(&elf, &["c", "dead", "a", "b2", "_start", "b"]));
    assert!(ascending(&elf, &["y", "x"]) && ascending(&elf, &["q", "p"]));

    // In-process: the parsed file gives the same link.
    let mut cfg = LinkerConfig::default();
    cfg.load_symbol_ordering_file(&ord).unwrap();
    assert_eq!(cfg.symbol_ordering, names(&["c", "y", "no_such_symbol", "dead", "a", "q", "b2"]));
    assert_eq!(link_ok(&[raw(s(&obj), ordering_obj().build())], &cfg).0.bytes, eq);

    // With `--gc-sections --icf=all`, both forms again.
    let (gc_eq, gc_sep) = (dir.join("gc-eq"), dir.join("gc-sep"));
    gpucc_ld(&["--gc-sections", "--icf=all", &format!("--symbol-ordering-file={}", ord.display()), s(&obj), "-o", s(&gc_eq)]);
    gpucc_ld(&["--gc-sections", "--icf=all", "--symbol-ordering-file", s(&ord), s(&obj), "-o", s(&gc_sep)]);
    assert_eq!(fs::read(&gc_eq).unwrap(), fs::read(&gc_sep).unwrap());
    let gc = Elf::parse(&fs::read(&gc_eq).unwrap());
    assert!(gc.try_sym("dead").is_none());
    assert!(ascending(&gc, &["c", "a", "b", "_start"]));

    let err = gpucc_ld_err(&["--symbol-ordering-file", s(&dir.join("missing.txt")), s(&obj), "-o", s(&dir.join("x"))]);
    assert!(err.contains("missing.txt"), "{err}");
    let err = gpucc_ld_err(&[s(&obj), "-o", s(&dir.join("x")), "--symbol-ordering-file"]);
    assert!(err.contains("requires a file path"), "{err}");
}

/// The address an AArch64 range-extension veneer (`adrp x16; add x16; br x16`) jumps to.
fn veneer_target(elf: &Elf, veneer: u64) -> u64 {
    let (adrp, add) = (elf.u32_at(veneer), elf.u32_at(veneer + 4));
    assert_eq!(adrp & 0x9f00_001f, 0x9000_0010, "adrp x16 at {veneer:#x}");
    assert_eq!(add & 0xffc0_03ff, 0x9100_0210, "add x16, x16, #lo12");
    assert_eq!(elf.u32_at(veneer + 8), 0xd61f_0200, "br x16");
    let imm = ((((adrp >> 5) & 0x7_ffff) << 2) | ((adrp >> 29) & 3)) as i64;
    let page = ((veneer & !0xfff) as i64 + (((imm << 43) >> 43) << 12)) as u64;
    page + ((add >> 10) & 0xfff) as u64
}

#[test]
fn symbol_ordering_keeps_aarch64_veneer_islands_with_their_callers() {
    let mut o = ObjBuilder::aarch64();
    let text = o.sec(".text", AX, 4, &a64(&[A64_BL, A64_RET]));
    let caller = o.sec(".text.caller", AX, 4, &a64(&[A64_BL, A64_RET]));
    let pad = o.sec(".text.pad", AX, 4, &vec![0u8; 0x3000]);
    let far = o.sec(".text.far", AX, 4, &a64(&[A64_RET]));
    o.def("_start", STB_GLOBAL, STT_FUNC, text, 0, 8);
    let caller_sym = o.def("caller", STB_GLOBAL, STT_FUNC, caller, 0, 8);
    o.def("pad", STB_GLOBAL, STT_FUNC, pad, 0, 0x3000);
    let far_sym = o.def("far", STB_GLOBAL, STT_FUNC, far, 0, 4);
    o.reloc(text, 0, caller_sym, R_AARCH64_CALL26, 0);
    o.reloc(caller, 0, far_sym, R_AARCH64_CALL26, 0);

    // Ranked: caller, pad, far. `caller` -> `far` is now 0x3000 away, beyond the 0x1000 range.
    let cfg = LinkerConfig {
        symbol_ordering: names(&["caller", "pad", "far"]),
        veneer_range_bytes: 0x1000,
        ..LinkerConfig::default()
    };
    let (out, elf) = link_ok(&[raw("veneer.o", o.build())], &cfg);
    assert!(out.stats.veneers_inserted >= 1, "{:?}", out.stats);
    assert!(ascending(&elf, &["caller", "pad", "far", "_start"]));
    let (caller_vma, pad_vma, far_vma) = (elf.sym("caller").value, elf.sym("pad").value, elf.sym("far").value);
    assert!(far_vma - caller_vma >= 0x3000);

    // The branch goes to an island glued to `caller` (directly before or after it, never
    // behind the ranked `pad`), and the veneer there reaches `far`.
    let island = a64_bl_target(&elf, caller_vma);
    assert!(
        island < pad_vma && island.abs_diff(caller_vma) <= 0x20,
        "island {island:#x} stays with caller {caller_vma:#x} (pad {pad_vma:#x})"
    );
    assert_eq!(veneer_target(&elf, island), far_vma);
    // `_start` (unranked, behind `far`) reaches `caller` through its own island.
    let start = elf.sym("_start").value;
    let hop = a64_bl_target(&elf, start);
    let dest = if hop == caller_vma { hop } else { veneer_target(&elf, hop) };
    assert_eq!(dest, caller_vma);
}

/// `(initial_pc, fde address)` rows of the `.eh_frame_hdr` binary-search table.
fn eh_frame_hdr_table(elf: &Elf) -> Vec<(u64, u64)> {
    let sh = elf.sec(".eh_frame_hdr").expect(".eh_frame_hdr");
    let b = &elf.bytes[sh.offset as usize..(sh.offset + sh.size) as usize];
    assert_eq!(b[0], 1, "version");
    assert_eq!((b[2], b[3]), (0x03, 0x3b), "udata4 count, datarel|sdata4 table");
    let count = rd32(b, 8) as usize;
    (0..count)
        .map(|i| {
            let loc = rd32(b, 12 + 8 * i) as i32 as i64;
            let fde = rd32(b, 16 + 8 * i) as i32 as i64;
            ((sh.addr as i64 + loc) as u64, (sh.addr as i64 + fde) as u64)
        })
        .collect()
}

const ORDER_C: &str = r#"
__attribute__((noinline)) int a1(int v) { return v + 1; }
__attribute__((noinline)) int b2(int v) { return a1(v) * 2; }
__attribute__((noinline)) int c3(int v) { return b2(v) + 3; }
__attribute__((noinline)) int d4(int v) { return v * 3 + 1; }
__attribute__((noinline)) int d5(int v) { return v * 3 + 1; }
int unused_fn(int v) { return v - 9; }
int data_first = 41;
int data_second = 42;
#ifdef WITH_PAD
__asm__(".section .text.zpad,\"ax\"\n.globl zpad\nzpad:\n.skip 0x10000\n.previous");
extern char zpad[];
char *volatile keep_pad = zpad;
#endif
int run_checks(void) {
    if (c3(4) != 13) return 1;
    if (d4(2) + d5(2) != 14) return 2;
    if (data_first + data_second != 83) return 3;
#ifdef WITH_PAD
    if (keep_pad != zpad) return 4;
#endif
    return 0;
}
"#;

/// Freestanding startup: exit with `run_checks()`.
const START_C: &str = r#"
int run_checks(void);
static void do_exit(long code) {
#if defined(__aarch64__)
    register long x0 __asm__("x0") = code;
    register long x8 __asm__("x8") = 93;
    __asm__ volatile("svc 0" : : "r"(x0), "r"(x8));
#else
    __asm__ volatile("syscall" : : "a"(60L), "D"(code) : "rcx", "r11", "memory");
#endif
    for (;;) {}
}
#if defined(__x86_64__)
__attribute__((force_align_arg_pointer))
#endif
void _start(void) { do_exit(run_checks()); }
"#;

fn live_ordering_scenario(tc: &Toolchain, test: &str) {
    let dir = tc.dir("ordering");
    let with_pad = !tc.x86;
    let mut flags = vec!["-ffreestanding", "-fno-builtin", "-fno-pic", "-fasynchronous-unwind-tables"];
    if with_pad {
        flags.push("-DWITH_PAD");
    }
    let start = tc.compile(&dir, "start", START_C, &flags);
    let order = tc.compile(&dir, "order", ORDER_C, &flags);
    let ord = dir.join("order.txt");
    let pad_line = if with_pad { "zpad\n" } else { "" };
    fs::write(&ord, format!("c3\n{pad_line}a1\nunused_fn\nnope\ndata_second\nd5\n")).unwrap();

    let mut common_args = vec!["-static", "--gc-sections", "--icf=all", "--eh-frame-hdr"];
    if with_pad {
        // Force range-extension veneers across the 64 KiB pad.
        common_args.extend(["--veneer-range", "0x4000"]);
    }
    let objs = [s(&start), s(&order)];
    let link = |extra: &[&str], out: &Path| -> String {
        let mut args = common_args.clone();
        args.extend_from_slice(extra);
        args.extend_from_slice(&objs);
        args.extend(["--stats", "-o", s(out)]);
        let (ok, stdout, stderr) = run(GPUCC_LD, &args);
        assert!(ok, "gpucc-ld {args:?}: {stdout}{stderr}");
        stderr
    };
    let (out_eq, out_sep, out_plain) = (dir.join("eq"), dir.join("sep"), dir.join("plain"));
    let stats = link(&[&format!("--symbol-ordering-file={}", ord.display())], &out_eq);
    link(&["--symbol-ordering-file", s(&ord)], &out_sep);
    link(&[], &out_plain);
    assert_eq!(fs::read(&out_eq).unwrap(), fs::read(&out_sep).unwrap());

    let elf = Elf::parse(&fs::read(&out_eq).unwrap());
    assert!(elf.try_sym("unused_fn").is_none(), "--gc-sections");
    assert_eq!(elf.sym("d4").value, elf.sym("d5").value, "--icf");
    // The first ranked function leads `.text` (behind, at most, its own veneer island).
    let lead = elf.sym("c3").value - elf.sec(".text").unwrap().addr;
    assert!(if with_pad { lead <= 0x40 } else { lead == 0 }, "c3 at .text+{lead:#x}");
    if with_pad {
        assert!(ascending(&elf, &["c3", "zpad", "a1", "d5"]));
        let veneers: usize = stats
            .split("veneers=")
            .nth(1)
            .and_then(|rest| rest.split([',', ' ']).next())
            .and_then(|n| n.trim().parse().ok())
            .unwrap_or_else(|| panic!("no veneer count in --stats: {stats}"));
        assert!(veneers >= 2, "c3 -> b2 and run_checks -> c3 cross the pad: {stats}");
    } else {
        assert!(ascending(&elf, &["c3", "a1", "d5"]));
    }
    for unranked in ["b2", "run_checks", "_start"] {
        assert!(elf.sym("d5").value < elf.sym(unranked).value, "{unranked} follows the ranked functions");
    }
    assert!(ascending(&elf, &["data_second", "data_first"]));

    // `.eh_frame_hdr` stays a sorted search table covering the moved functions.
    let table = eh_frame_hdr_table(&elf);
    assert!(table.windows(2).all(|w| w[0].0 < w[1].0), "sorted by initial PC");
    for func in ["c3", "a1", "b2", "d5", "run_checks"] {
        let vma = elf.sym(func).value;
        assert!(table.iter().any(|&(pc, _)| pc == vma), "FDE for {func}");
    }
    assert!(elf.phdrs.iter().any(|p| p.p_type == PT_GNU_EH_FRAME));

    // Same behaviour ordered, unordered and (without the lld-only option) under GNU ld.
    for exe in [&out_eq, &out_plain] {
        if let Some((code, _)) = tc.run(test, exe, &[], false) {
            assert_eq!(code, Some(0), "{} {}", tc.tag, exe.display());
        }
    }
    match tc.gnu_ld.as_deref() {
        Some(gnu_ld) => {
            let ref_exe = dir.join("ref");
            run_ok(gnu_ld, &["-static", "--gc-sections", "--eh-frame-hdr", s(&start), s(&order), "-o", s(&ref_exe)]);
            if let Some((code, _)) = tc.run(test, &ref_exe, &[], false) {
                assert_eq!(code, Some(0), "GNU ld reference");
            }
            let ref_elf = Elf::parse(&fs::read(&ref_exe).unwrap());
            // One FDE per kept function in both (gpucc-ld additionally folded d4/d5).
            assert_eq!(eh_frame_hdr_table(&ref_elf).len(), table.len() + 1, "FDE count vs GNU ld");
            let text = readelf_all("readelf", &out_eq);
            assert!(text.contains(".eh_frame_hdr") && text.contains("GNU_EH_FRAME"), "{text}");
        }
        None => eprintln!("[SKIP] {test}: no GNU ld for {}; skipping the differential", tc.tag),
    }
}

#[test]
fn live_symbol_ordering_gc_icf_eh_frame_hdr_veneers_aarch64() {
    let test = "live_symbol_ordering_gc_icf_eh_frame_hdr_veneers_aarch64";
    let Some(tc) = Toolchain::host_aarch64(SUITE, test) else {
        return;
    };
    live_ordering_scenario(&tc, test);
}

#[test]
fn live_symbol_ordering_gc_icf_eh_frame_hdr_x86_64_qemu() {
    let test = "live_symbol_ordering_gc_icf_eh_frame_hdr_x86_64_qemu";
    let Some(tc) = Toolchain::x86_64(SUITE, test) else {
        return;
    };
    live_ordering_scenario(&tc, test);
}

const BACKTRACE_C: &str = r#"
#include <execinfo.h>
#include <stdio.h>
__attribute__((noinline)) int leaf(int v) { void *buf[32]; int n = backtrace(buf, 32); return n * 100 + v; }
__attribute__((noinline)) int a1(int v) { return leaf(v + 1) + 1; }
__attribute__((noinline)) int b2(int v) { return a1(v) + 2; }
__attribute__((noinline)) int c3(int v) { return b2(v) + 3; }
int main(void) { printf("bt=%d\n", c3(1)); return 0; }
"#;

#[test]
fn live_symbol_ordering_unwinds_through_eh_frame_hdr_aarch64() {
    let test = "live_symbol_ordering_unwinds_through_eh_frame_hdr_aarch64";
    let Some(tc) = Toolchain::host_aarch64(SUITE, test) else {
        return;
    };
    let dir = tc.dir("backtrace");
    let obj = tc.compile(
        &dir,
        "bt",
        BACKTRACE_C,
        &["-fno-pic", "-fno-omit-frame-pointer", "-fno-optimize-sibling-calls", "-fasynchronous-unwind-tables"],
    );
    let ord = dir.join("order.txt");
    fs::write(&ord, "leaf\nc3\nmain\na1\n").unwrap();

    let link_args = |out: &Path| host_glibc_link_args(false, &[obj.as_path()], &dir, out);
    let (ordered, plain) = (dir.join("ordered"), dir.join("plain"));
    let mut args = vec!["--eh-frame-hdr".to_string(), format!("--symbol-ordering-file={}", ord.display())];
    args.extend(link_args(&ordered));
    gpucc_ld(&as_strs(&args));
    let mut args = vec!["--eh-frame-hdr".to_string()];
    args.extend(link_args(&plain));
    gpucc_ld(&as_strs(&args));

    let elf = Elf::parse(&fs::read(&ordered).unwrap());
    assert!(ascending(&elf, &["leaf", "c3", "main", "a1"]));
    assert!(elf.sym("a1").value < elf.sym("b2").value);
    let table = eh_frame_hdr_table(&elf);
    assert!(table.windows(2).all(|w| w[0].0 < w[1].0));

    if !common::require_fhs_dynamic_loader(test) {
        return;
    }
    let run_bt = |exe: &Path| -> String {
        let out = common::exec_output(exe);
        assert!(out.status.success(), "{}: {:?}", exe.display(), out.status);
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };
    let (bt_ordered, bt_plain) = (run_bt(&ordered), run_bt(&plain));
    // leaf, a1, b2, c3, main at least: the unwinder found every FDE through the search table.
    let depth: i32 = bt_ordered.trim_start_matches("bt=").parse::<i32>().unwrap() / 100;
    assert!(depth >= 5, "backtrace depth {depth} ({bt_ordered})");
    assert_eq!(bt_ordered, bt_plain, "ordering does not change behaviour");
    if common::tool_on_path("ld") {
        let reference = dir.join("ref");
        let mut args = vec!["--eh-frame-hdr".to_string()];
        args.extend(link_args(&reference));
        run_ok("ld", &as_strs(&args));
        assert_eq!(bt_ordered, run_bt(&reference), "same unwind depth as the GNU ld link");
    } else {
        eprintln!("[SKIP] {test}: no GNU ld; skipping the differential");
    }
}

// ============================================================
// 2. SHF_X86_64_LARGE
// ============================================================
const LARGE: u64 = SHF_X86_64_LARGE;

struct LargeObj {
    obj: ObjBuilder,
}

/// x86-64 object with small and large data. `_start`:
///   `movabs $ldata_sym, %rax` ; `movabs $lro_sym, %rax` ; `ret`
/// plus, when `pc32_to_large`, `lea ldata_sym(%rip), %rax`.
fn large_obj(bss_size: u64, pc32_to_large: bool) -> LargeObj {
    let mut o = ObjBuilder::x86_64();
    let mut code = vec![0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0xc3];
    if pc32_to_large {
        code.extend_from_slice(&[0x48, 0x8d, 0x05, 0, 0, 0, 0, 0xc3]);
    }
    let text = o.sec(".text", AX, 16, &code);
    let data = o.sec(".data", WA, 8, &[0x5a; 16]);
    let bss = o.nobits(".bss", WA, 16, bss_size);
    let lro = o.sec(".lrodata", SHF_ALLOC | LARGE, 32, b"LARGE-READ-ONLY!");
    let ldata = o.sec(".ldata", WA | LARGE, 32, &[0x7e; 16]);
    let lbss = o.nobits(".lbss", WA | LARGE, 32, 0x1000);
    let fat = o.sec(".nv_fatbin", SHF_ALLOC, 8, &[0xfa; 32]);
    o.def("_start", STB_GLOBAL, STT_FUNC, text, 0, code.len() as u64);
    o.def("small_data", STB_GLOBAL, STT_OBJECT, data, 0, 8);
    o.def("small_bss", STB_GLOBAL, STT_OBJECT, bss, 0, 8);
    let lro_sym = o.def("lro_sym", STB_GLOBAL, STT_OBJECT, lro, 0, 16);
    let ldata_sym = o.def("ldata_sym", STB_GLOBAL, STT_OBJECT, ldata, 0, 16);
    let lbss_sym = o.def("lbss_sym", STB_GLOBAL, STT_OBJECT, lbss, 0, 0x1000);
    o.def("fat_blob", STB_GLOBAL, STT_OBJECT, fat, 0, 32);
    o.reloc(text, 2, ldata_sym, R_X86_64_64, 0);
    o.reloc(text, 12, lro_sym, R_X86_64_64, 4);
    o.reloc(ldata, 0, lbss_sym, R_X86_64_64, 8);
    let end = o.undef("_end", STB_GLOBAL);
    o.reloc(data, 8, end, R_X86_64_64, 0);
    if pc32_to_large {
        o.reloc(text, 24, ldata_sym, R_X86_64_PC32, -4);
    }
    LargeObj { obj: o }
}

#[test]
fn large_sections_live_in_post_bss_segments_beside_fatbin() {
    let cfg = LinkerConfig {
        fatbin_after_bss: true,
        ..LinkerConfig::default()
    };
    let (_, elf) = link_ok(&[raw("large.o", large_obj(0x100, false).obj.build())], &cfg);

    // The large output sections keep their names, types and the `l` flag.
    let (lro, ldata, lbss) = (elf.sec(".lrodata").unwrap(), elf.sec(".ldata").unwrap(), elf.sec(".lbss").unwrap());
    assert_eq!(lro.flags, SHF_ALLOC | LARGE);
    assert_eq!(ldata.flags, WA | LARGE);
    assert_eq!((lbss.flags, lbss.sh_type), (WA | LARGE, SHT_NOBITS));
    for small in [".text", ".data", ".bss", ".nv_fatbin"] {
        assert_eq!(elf.sec(small).unwrap().flags & LARGE, 0, "{small}");
    }

    // Everything large sits above the end of `.bss`: `.lrodata` shares the read-only
    // post-`.bss` segment with `.nv_fatbin`; `.ldata` + `.lbss` form the last, writable one.
    let bss = elf.sec(".bss").unwrap();
    let fat = elf.sec(".nv_fatbin").unwrap();
    let bss_end = bss.addr + bss.size;
    assert!(lro.addr >= bss_end && fat.addr > lro.addr && ldata.addr > fat.addr && lbss.addr >= ldata.addr + ldata.size);
    let (ro_seg, rw_seg) = (elf.load_of(lro.addr), elf.load_of(ldata.addr));
    assert_eq!(ro_seg.flags, PF_R);
    assert_eq!(elf.load_of(fat.addr).vaddr, ro_seg.vaddr, ".lrodata and .nv_fatbin share a PT_LOAD");
    assert_eq!(rw_seg.flags, PF_R | PF_W);
    assert_eq!(elf.load_of(lbss.addr).vaddr, rw_seg.vaddr);
    assert_ne!(rw_seg.vaddr, elf.load_of(bss.addr).vaddr, "not the small data segment");
    assert_eq!(rw_seg.memsz - rw_seg.filesz, lbss.size + (lbss.addr - (ldata.addr + ldata.size)));
    let last_load = elf.phdrs.iter().filter(|p| p.p_type == PT_LOAD).next_back().unwrap();
    assert_eq!(last_load.vaddr, rw_seg.vaddr, "the large data segment is the last PT_LOAD");
    // `_end` lies behind the large data too, as with GNU ld (whatever is above `_end` is
    // free for its users); `__bss_start` / `_edata` still bound the small `.bss`.
    let image_end = lbss.addr + lbss.size;
    assert_eq!(elf.sym("_end").value, image_end, "_end ends the large data");
    assert_eq!(elf.u64_at(elf.sym("small_data").value + 8), image_end);
    assert_eq!(last_load.vaddr + last_load.memsz, image_end);

    // 64-bit relocations reach them.
    let text = elf.sec(".text").unwrap().addr;
    assert_eq!(elf.u64_at(text + 2), elf.sym("ldata_sym").value);
    assert_eq!(elf.u64_at(text + 12), elf.sym("lro_sym").value + 4);
    assert_eq!(elf.u64_at(ldata.addr), elf.sym("lbss_sym").value + 8);
    assert_eq!(&elf.bytes[lro.offset as usize..lro.offset as usize + 16], b"LARGE-READ-ONLY!");
    assert_eq!(elf.sym("ldata_sym").shndx as usize, elf.sec_index(".ldata").unwrap());
}

#[test]
fn large_sections_beyond_2gib_need_64_bit_relocations() {
    // A 2.25 GiB `.bss` pushes the large sections out of `R_X86_64_PC32` reach.
    let huge_bss = 0x9000_0000u64;
    let (_, elf) = link_ok(&[raw("large.o", large_obj(huge_bss, false).obj.build())], &LinkerConfig::default());
    let text = elf.sec(".text").unwrap().addr;
    let ldata_vma = elf.sym("ldata_sym").value;
    assert!(ldata_vma - text > 0x8000_0000, "{ldata_vma:#x}");
    assert_eq!(elf.u64_at(text + 2), ldata_vma, "movabs carries the full 64-bit address");
    assert_eq!(elf.u64_at(elf.sec(".ldata").unwrap().addr), elf.sym("lbss_sym").value + 8);

    // The same layout with a 32-bit PC-relative reference must fail, never truncate.
    let err = link(&[raw("large.o", large_obj(huge_bss, true).obj.build())], &LinkerConfig::default())
        .expect_err("PC32 to a large section beyond 2 GiB");
    assert!(matches!(err, LinkError::RelocOverflow { .. }), "{err}");
    // ... while it is fine when everything is close.
    link_ok(&[raw("large.o", large_obj(0x100, true).obj.build())], &LinkerConfig::default());
}

#[test]
fn large_sections_in_pie_use_relative_and_gotoff64_relocations() {
    // lea _GLOBAL_OFFSET_TABLE_(%rip), %rbx ; movabs $ldata_sym@GOTOFF, %rax ; ret
    let mut o = ObjBuilder::x86_64();
    let code = [0x48, 0x8d, 0x1d, 0, 0, 0, 0, 0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0xc3];
    let text = o.sec(".text", AX, 16, &code);
    let ldata = o.sec(".ldata", WA | LARGE, 32, &[0u8; 16]);
    let lbss = o.nobits(".lbss", WA | LARGE, 32, 0x800);
    o.def("entry", STB_GLOBAL, STT_FUNC, text, 0, code.len() as u64);
    let ldata_sym = o.def("ldata_sym", STB_LOCAL, STT_OBJECT, ldata, 0, 16);
    let lbss_sym = o.def("lbss_sym", STB_LOCAL, STT_OBJECT, lbss, 0, 0x800);
    let got = o.undef("_GLOBAL_OFFSET_TABLE_", STB_GLOBAL);
    o.reloc(text, 3, got, R_X86_64_GOTPC32, -4);
    o.reloc(text, 9, ldata_sym, R_X86_64_GOTOFF64, 0);
    o.reloc(ldata, 0, lbss_sym, R_X86_64_64, 16);
    o.reloc(ldata, 8, ldata_sym, R_X86_64_64, 0);
    let cfg = LinkerConfig {
        output_kind: OutputKind::PieExec,
        entry_symbol: "entry".to_string(),
        ..LinkerConfig::default()
    };
    let (_, elf) = link_ok(&[raw("large_pic.o", o.build())], &cfg);

    let text_vma = elf.sec(".text").unwrap().addr;
    let ldata_sec = elf.sec(".ldata").unwrap();
    // `GOT` is one consistent in-image anchor for GOTPC32 and GOTOFF64.
    let got_base = (text_vma as i64 + 7 + elf.u32_at(text_vma + 3) as i32 as i64) as u64;
    assert_eq!(got_base, elf.sym("_GLOBAL_OFFSET_TABLE_").value);
    assert_eq!(got_base.wrapping_add(elf.u64_at(text_vma + 9)), ldata_sec.addr);

    // Pointers stored in large data are load-time RELATIVE relocations inside the writable
    // large segment.
    let relas = elf.relas(".rela.dyn");
    let lbss_vma = elf.sec(".lbss").unwrap().addr;
    assert!(relas.contains(&Rela { offset: ldata_sec.addr, sym: 0, r_type: R_X86_64_RELATIVE, addend: (lbss_vma + 16) as i64 }));
    assert!(relas.contains(&Rela { offset: ldata_sec.addr + 8, sym: 0, r_type: R_X86_64_RELATIVE, addend: ldata_sec.addr as i64 }));
    assert_eq!(elf.load_of(ldata_sec.addr).flags, PF_R | PF_W);
    assert!(ldata_sec.addr > elf.sec(".dynamic").unwrap().addr, "above the small data segment");
}

const LARGE_C: &str = r#"
const char big_ro[4096] = "large read-only data";
int big_data[2048] = { 11, 22, 33 };
int big_bss[100000];
int small_data = 5;
int small_bss;
int *ptr_into_large = &big_data[2];
const char *ro_ptr = &big_ro[6];
int *large_table[64] = { &small_data, &big_data[1], &big_bss[7] };
__asm__(".section .nv_fatbin,\"a\",@progbits\n.globl fat_blob\nfat_blob:\n.ascii \"FATBIN-PAYLOAD!!\"\n.previous");
extern const char fat_blob[];
#ifdef GPUCC_FATBIN_SYMS
extern const char __nv_fatbin_start[], __nv_fatbin_end[];
#endif
int run_checks(void) {
    if (big_ro[0] != 'l' || big_ro[19] != 'a' || big_ro[4095] != 0) return 1;
    if (big_data[0] != 11 || big_data[2] != 33 || big_data[2047] != 0) return 2;
    big_bss[99999] = 77; big_bss[0] = 1;
    if (big_bss[99999] + big_bss[0] != 78 || big_bss[500] != 0) return 3;
    if (*ptr_into_large != 33) return 4;
    if (ro_ptr[0] != 'r') return 5;
    if (*large_table[0] != 5 || *large_table[1] != 22 || large_table[2] != &big_bss[7]) return 6;
    *large_table[0] = 9;
    if (small_data != 9 || small_bss != 0) return 7;
    if (fat_blob[0] != 'F' || fat_blob[15] != '!') return 8;
#ifdef GPUCC_FATBIN_SYMS
    if (__nv_fatbin_end - __nv_fatbin_start != 16 || __nv_fatbin_start != fat_blob) return 9;
    /* gpucc-ld layout: .ldata then .lbss (GNU ld puts .lbss first). */
    if ((unsigned long)big_bss < (unsigned long)big_data) return 12;
#endif
    if ((unsigned long)big_ro < (unsigned long)&small_bss) return 10;
    if ((unsigned long)big_data < (unsigned long)&small_bss) return 11;
    return 0;
}
"#;

const LARGE_HOSTED_C: &str = r#"
#include <stdio.h>
int run_checks(void);
int main(void) { int rc = run_checks(); printf("large=%d\n", rc); return rc; }
"#;

#[test]
fn live_large_sections_medium_model_x86_64_qemu_vs_gnu_ld() {
    let test = "live_large_sections_medium_model_x86_64_qemu_vs_gnu_ld";
    let Some(tc) = Toolchain::x86_64(SUITE, test) else {
        return;
    };
    let dir = tc.dir("large");
    let medium = ["-mcmodel=medium", "-mlarge-data-threshold=32"];
    let with = |extra: &[&'static str]| -> Vec<&'static str> {
        let mut v = medium.to_vec();
        v.extend_from_slice(extra);
        v
    };
    let start = tc.compile(&dir, "start", START_C, &with(&["-ffreestanding", "-fno-pic"]));
    let ours_nopic = tc.compile(&dir, "large_nopic", LARGE_C, &with(&["-ffreestanding", "-fno-pic", "-DGPUCC_FATBIN_SYMS"]));
    let ref_nopic = tc.compile(&dir, "large_nopic_ref", LARGE_C, &with(&["-ffreestanding", "-fno-pic"]));
    let hosted = tc.compile(&dir, "hosted", LARGE_HOSTED_C, &with(&["-fPIC"]));
    let ours_pic = tc.compile(&dir, "large_pic", LARGE_C, &with(&["-fPIC", "-DGPUCC_FATBIN_SYMS"]));
    let ref_pic = tc.compile(&dir, "large_pic_ref", LARGE_C, &with(&["-fPIC"]));

    // The compiler really produced large sections and 64-bit references.
    let obj = Elf::parse(&fs::read(&ours_nopic).unwrap());
    for prefix in [".lrodata", ".ldata", ".lbss"] {
        let sec = obj.secs.iter().find(|sec| sec.name.starts_with(prefix)).unwrap_or_else(|| panic!("{prefix}* in the object"));
        assert_ne!(sec.flags & LARGE, 0, "{}", sec.name);
    }

    // Static ET_EXEC with the fatbin forced behind `.bss`.
    let st = dir.join("st");
    gpucc_ld(&["-static", "--fatbin-after-bss", s(&start), s(&ours_nopic), "-o", s(&st)]);
    // PIE against glibc.
    let pie = dir.join("pie");
    let mut pie_args = vec!["--fatbin-after-bss".to_string()];
    pie_args.extend(tc.glibc_link_args(true, &[hosted.as_path(), ours_pic.as_path()], &dir, &pie));
    gpucc_ld(&as_strs(&pie_args));

    for exe in [&st, &pie] {
        let elf = Elf::parse(&fs::read(exe).unwrap());
        let bss = elf.sec(".bss").unwrap();
        let (lro, ldata, lbss, fat) = (
            elf.sec(".lrodata").unwrap(),
            elf.sec(".ldata").unwrap(),
            elf.sec(".lbss").unwrap(),
            elf.sec(".nv_fatbin").unwrap(),
        );
        assert!(lro.addr >= bss.addr + bss.size, "{}: .lrodata above .bss", exe.display());
        assert_eq!(elf.load_of(lro.addr).vaddr, elf.load_of(fat.addr).vaddr);
        assert_eq!(elf.load_of(lro.addr).flags, PF_R);
        assert_eq!(elf.load_of(ldata.addr).vaddr, elf.load_of(lbss.addr).vaddr);
        assert_eq!(elf.load_of(ldata.addr).flags, PF_R | PF_W);
        assert!(ldata.addr > fat.addr);
        for sec in [lro, ldata, lbss] {
            assert_ne!(sec.flags & LARGE, 0, "{} keeps SHF_X86_64_LARGE", sec.name);
        }
        let text = readelf_all("readelf", exe);
        for name in [".lrodata", ".ldata", ".lbss"] {
            let line = text.lines().find(|l| l.contains(&format!("] {name} "))).unwrap_or_else(|| panic!("{name}: {text}"));
            assert!(line.contains('l'), "readelf shows the large flag: {line}");
        }
    }

    if let Some((code, _)) = tc.run(test, &st, &[], false) {
        assert_eq!(code, Some(0), "static medium-model run");
    }
    if let Some((code, stdout)) = tc.run(test, &pie, &[], true) {
        assert_eq!((code, stdout.trim()), (Some(0), "large=0"), "PIE medium-model run");
    }

    // GNU ld on the same sources (minus the gpucc-only `__nv_fatbin_*` symbols).
    let Some(gnu_ld) = tc.gnu_ld.as_deref() else {
        eprintln!("[SKIP] {test}: no x86-64 GNU ld; skipping the differential");
        return;
    };
    let (ref_st, ref_pie) = (dir.join("ref-st"), dir.join("ref-pie"));
    run_ok(gnu_ld, &["-static", s(&start), s(&ref_nopic), "-o", s(&ref_st)]);
    run_ok(gnu_ld, &as_strs(&tc.glibc_link_args(true, &[hosted.as_path(), ref_pic.as_path()], &dir, &ref_pie)));
    for (ours, reference) in [(&st, &ref_st), (&pie, &ref_pie)] {
        let (ours_elf, ref_elf) = (Elf::parse(&fs::read(ours).unwrap()), Elf::parse(&fs::read(reference).unwrap()));
        for name in [".lrodata", ".ldata", ".lbss"] {
            let (a, b) = (ours_elf.sec(name).unwrap(), ref_elf.sec(name).unwrap());
            assert_eq!((a.sh_type, a.flags, a.size), (b.sh_type, b.flags, b.size), "{name} vs GNU ld");
        }
        // Both place the large data above the small `.bss`.
        let ref_bss = ref_elf.sec(".bss").unwrap();
        assert!(ref_elf.sec(".ldata").unwrap().addr >= ref_bss.addr + ref_bss.size);
    }
    if let Some((code, _)) = tc.run(test, &ref_st, &[], false) {
        assert_eq!(code, Some(0), "GNU ld static reference");
    }
    if let Some((code, stdout)) = tc.run(test, &ref_pie, &[], true) {
        assert_eq!((code, stdout.trim()), (Some(0), "large=0"), "GNU ld PIE reference");
    }
}

// ============================================================
// 3. Build-system flags
// ============================================================

/// `entry` / `_start`: `bl <callee>; ret`.
fn caller_obj(callee: &str) -> ObjBuilder {
    let mut o = ObjBuilder::aarch64();
    let text = o.sec(".text", AX, 4, &a64(&[A64_BL, A64_RET]));
    o.def("_start", STB_GLOBAL, STT_FUNC, text, 0, 8);
    o.def("entry", STB_GLOBAL, STT_FUNC, text, 0, 8);
    let target = o.undef(callee, STB_GLOBAL);
    o.reloc(text, 0, target, R_AARCH64_CALL26, 0);
    o
}

/// A library function `name`: `bl <callee>; ret` (or just `ret`).
fn func_obj(name: &str, callee: Option<&str>, pad_nops: usize) -> ObjBuilder {
    let mut o = ObjBuilder::aarch64();
    let mut words = vec![A64_NOP; pad_nops];
    let call_at = words.len() as u64 * 4;
    if callee.is_some() {
        words.push(A64_BL);
    }
    words.push(A64_RET);
    let text = o.sec(".text", AX, 4, &a64(&words));
    o.def(name, STB_GLOBAL, STT_FUNC, text, 0, words.len() as u64 * 4);
    if let Some(callee) = callee {
        let target = o.undef(callee, STB_GLOBAL);
        o.reloc(text, call_at, target, R_AARCH64_CALL26, 0);
    }
    o
}

fn is_undefined(err: &LinkError, name: &str) -> bool {
    matches!(err, LinkError::UndefinedSymbol { symbol, .. } if symbol == name)
}

fn shared_cfg(soname: &str) -> LinkerConfig {
    LinkerConfig {
        output_kind: OutputKind::SharedLib,
        soname: Some(soname.to_string()),
        ..LinkerConfig::default()
    }
}

#[test]
fn z_defs_no_undefined_and_unresolved_symbols_policy() {
    let inputs = [raw("undef.o", caller_obj("missing").build())];
    let shared = shared_cfg("libu.so");
    let with = |f: &dyn Fn(&mut LinkerConfig), base: &LinkerConfig| {
        let mut cfg = base.clone();
        f(&mut cfg);
        cfg
    };

    // -shared: undefined references are imports by default, errors under `-z defs`.
    let (_, elf) = link_ok(&inputs, &shared);
    let missing = elf.try_dynsym("missing").expect("imported");
    assert_eq!((missing.shndx, missing.bind()), (SHN_UNDEF, STB_GLOBAL));
    let err = link(&inputs, &with(&|c| c.no_undefined = true, &shared)).unwrap_err();
    assert!(is_undefined(&err, "missing"), "{err}");
    assert!(err.to_string().contains("undef.o"), "{err}");

    // Executables: errors by default, `--unresolved-symbols=ignore-*` lifts that.
    let exe = LinkerConfig::default();
    assert!(is_undefined(&link(&inputs, &exe).unwrap_err(), "missing"));
    for (policy, objects_reported) in [
        (UnresolvedSymbolsPolicy::IgnoreAll, false),
        (UnresolvedSymbolsPolicy::IgnoreInObjectFiles, false),
        (UnresolvedSymbolsPolicy::ReportAll, true),
        (UnresolvedSymbolsPolicy::IgnoreInSharedLibs, true),
    ] {
        for base in [&exe, &shared] {
            let cfg = with(&|c| c.unresolved_symbols = policy, base);
            let result = link(&inputs, &cfg);
            assert_eq!(result.is_err(), objects_reported, "{policy:?} {:?}", base.output_kind);
            if let Err(err) = result {
                assert!(is_undefined(&err, "missing"), "{err}");
            }
        }
        // The explicit policy also wins over `-z defs`.
        let cfg = with(&|c| { c.unresolved_symbols = policy; c.no_undefined = true; }, &shared);
        assert_eq!(link(&inputs, &cfg).is_err(), objects_reported, "{policy:?} + -z defs");
    }

    // An ignored reference in a static executable resolves to 0 ...
    let (_, st) = link_ok(&inputs, &with(&|c| c.unresolved_symbols = UnresolvedSymbolsPolicy::IgnoreAll, &exe));
    assert_eq!(a64_bl_target(&st, st.sym("_start").value), 0);
    // ... and is left to `ld.so` (PLT import) in a dynamic one.
    let pie = LinkerConfig {
        output_kind: OutputKind::PieExec,
        unresolved_symbols: UnresolvedSymbolsPolicy::IgnoreAll,
        ..LinkerConfig::default()
    };
    let (_, pie_elf) = link_ok(&inputs, &pie);
    let idx = pie_elf.dynsym.iter().position(|sym| sym.name == "missing").expect("imported") as u32;
    assert!(pie_elf.relas(".rela.plt").iter().any(|r| r.sym == idx));
    // A defined symbol satisfies every policy.
    let defined = [inputs[0].clone(), raw("def.o", func_obj("missing", None, 0).build())];
    link_ok(&defined, &with(&|c| c.no_undefined = true, &shared));
    link_ok(&defined, &with(&|c| c.unresolved_symbols = UnresolvedSymbolsPolicy::ReportAll, &exe));
}

#[test]
fn allow_shlib_undefined_checks_linked_shared_libraries() {
    // libneedy.so: `needy` calls `not_anywhere`, which nothing defines.
    let needy_o = raw("needy.o", func_obj("needy", Some("not_anywhere"), 0).build());
    let libneedy = raw("libneedy.so", link_ok(&[needy_o.clone()], &shared_cfg("libneedy.so")).0.bytes);
    let exe_o = raw("main.o", caller_obj("needy").build());
    let pie = LinkerConfig {
        output_kind: OutputKind::PieExec,
        ..LinkerConfig::default()
    };
    let no_allow = LinkerConfig {
        allow_shlib_undefined: Some(false),
        ..pie.clone()
    };
    let allow = LinkerConfig {
        allow_shlib_undefined: Some(true),
        ..pie.clone()
    };
    let inputs = [exe_o.clone(), libneedy.clone()];

    link_ok(&inputs, &pie);
    link_ok(&inputs, &allow);
    let err = link(&inputs, &no_allow).unwrap_err();
    assert!(is_undefined(&err, "not_anywhere"), "{err}");
    assert!(err.to_string().contains("libneedy.so"), "names the library: {err}");
    // `--unresolved-symbols=` decides the shared-library half as well.
    for (policy, shlibs_reported) in [
        (UnresolvedSymbolsPolicy::ReportAll, true),
        (UnresolvedSymbolsPolicy::IgnoreInObjectFiles, true),
        (UnresolvedSymbolsPolicy::IgnoreAll, false),
        (UnresolvedSymbolsPolicy::IgnoreInSharedLibs, false),
    ] {
        let cfg = LinkerConfig {
            unresolved_symbols: policy,
            ..no_allow.clone()
        };
        assert_eq!(link(&inputs, &cfg).is_err(), shlibs_reported, "{policy:?}");
    }

    // Defined by an object, or exported by another linked library: satisfied.
    let def_o = raw("def.o", func_obj("not_anywhere", None, 0).build());
    link_ok(&[exe_o.clone(), libneedy.clone(), def_o.clone()], &no_allow);
    let libdef = raw("libdef.so", link_ok(&[def_o], &shared_cfg("libdef.so")).0.bytes);
    link_ok(&[exe_o.clone(), libneedy.clone(), libdef], &no_allow);

    // A library with a DT_NEEDED that is not part of the link is not judged: the symbol
    // may come from that dependency.
    let libdep = raw("libdep.so", link_ok(&[raw("dep.o", func_obj("dep_fn", None, 0).build())], &shared_cfg("libdep.so")).0.bytes);
    let libneedy2 = raw("libneedy2.so", link_ok(&[needy_o, libdep.clone()], &shared_cfg("libneedy2.so")).0.bytes);
    assert!(Elf::parse(&libneedy2.bytes).dynamic().iter().any(|&(tag, _)| tag == DT_NEEDED));
    link_ok(&[exe_o.clone(), libneedy2.clone()], &no_allow);
    // With the dependency on the command line the library is complete, and still lacks it.
    let err = link(&[exe_o, libneedy2, libdep], &no_allow).unwrap_err();
    assert!(is_undefined(&err, "not_anywhere"), "{err}");
}

#[test]
fn z_muldefs_first_definition_wins() {
    let start = raw("start.o", caller_obj("dup").build());
    // `dup` #1: `ret`; `dup` #2: `nop; nop; ret`.
    let (first, second) = (raw("first.o", func_obj("dup", None, 0).build()), raw("second.o", func_obj("dup", None, 2).build()));
    let inputs = [start.clone(), first.clone(), second.clone()];

    let err = link(&inputs, &LinkerConfig::default()).unwrap_err();
    assert!(matches!(&err, LinkError::DuplicateSymbol { .. }), "{err}");
    assert!(err.to_string().contains("dup"), "{err}");

    let muldefs = LinkerConfig {
        allow_multiple_definition: true,
        ..LinkerConfig::default()
    };
    let (_, elf) = link_ok(&inputs, &muldefs);
    let dup = elf.sym("dup").value;
    assert_eq!(elf.u32_at(dup), A64_RET, "the first definition on the command line wins");
    assert_eq!(a64_bl_target(&elf, elf.sym("_start").value), dup);
    assert_eq!(elf.symtab.iter().filter(|sym| sym.name == "dup").count(), 1);

    let (_, swapped) = link_ok(&[start, second, first], &muldefs);
    let dup = swapped.sym("dup").value;
    assert_eq!((swapped.u32_at(dup), swapped.u32_at(dup + 8)), (A64_NOP, A64_RET));
}

#[test]
fn map_file_is_deterministic_and_lists_sections_and_symbols() {
    let inputs = [raw("order.o", ordering_obj().build())];
    assert!(link_ok(&inputs, &LinkerConfig::default()).0.map.is_none(), "no map unless asked");
    let cfg = LinkerConfig {
        map_file: Some(PathBuf::from("unused.map")),
        ..LinkerConfig::default()
    };
    let (out, elf) = link_ok(&inputs, &cfg);
    let map = out.map.clone().expect("map text");
    assert_eq!(link_ok(&inputs, &cfg).0.map.unwrap(), map, "deterministic");
    assert_eq!(out.bytes, link_ok(&inputs, &LinkerConfig::default()).0.bytes, "-Map does not change the output");

    let mut lines = map.lines();
    assert_eq!(lines.next().unwrap().split_whitespace().collect::<Vec<_>>(), ["VMA", "LMA", "Size", "Align", "Out", "In", "Symbol"]);
    // Every allocated output section, with its address and size ...
    for sec in elf.secs.iter().filter(|sec| sec.flags & SHF_ALLOC != 0) {
        let row = format!("{:16x} {:16x} {:8x} {:5} {}", sec.addr, sec.addr, sec.size, sec.align, sec.name);
        assert!(map.lines().any(|l| l == row), "missing `{row}` in:\n{map}");
    }
    // ... each input section under it, and the symbols it defines at their final addresses.
    for (sec, sym) in [(".text.c", "c"), (".data.y", "y"), (".rodata.q", "q"), (".text", "_start")] {
        let at = map.lines().position(|l| l.ends_with(&format!("order.o:({sec})"))).unwrap_or_else(|| panic!("{sec}:\n{map}"));
        let sym_row = map.lines().nth(at + 1).unwrap();
        let value = elf.sym(sym).value;
        assert!(sym_row.starts_with(&format!("{value:16x} {value:16x}")) && sym_row.trim_end().ends_with(sym), "{sym_row}");
    }
    // Rows are in address order.
    let vmas: Vec<u64> = map
        .lines()
        .skip(1)
        .filter(|l| !l[49..].starts_with(' '))
        .map(|l| u64::from_str_radix(l[..16].trim(), 16).unwrap())
        .collect();
    assert!(vmas.windows(2).all(|w| w[0] <= w[1]), "{map}");
}

#[test]
fn cli_build_system_flags() {
    let dir = test_dir(SUITE, "flags-cli");
    let write = |name: &str, obj: &ObjBuilder| -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, obj.build()).unwrap();
        path
    };
    let undef = write("undef.o", &caller_obj("missing"));
    let start = write("start.o", &caller_obj("dup"));
    let first = write("first.o", &func_obj("dup", None, 0));
    let second = write("second.o", &func_obj("dup", None, 2));
    let out = |name: &str| dir.join(name);

    // -z defs / --no-undefined / -z undefs.
    gpucc_ld(&["-shared", s(&undef), "-o", s(&out("u-default.so"))]);
    for flags in [&["-z", "defs"][..], &["-zdefs"], &["--no-undefined"], &["-z", "undefs", "-z", "defs"]] {
        let defs_out = out("u-defs.so");
        let mut args = vec!["-shared"];
        args.extend_from_slice(flags);
        args.extend([s(&undef), "-o", s(&defs_out)]);
        let err = gpucc_ld_err(&args);
        assert!(err.contains("missing"), "{flags:?}: {err}");
    }
    gpucc_ld(&["-shared", "-z", "defs", "-z", "undefs", s(&undef), "-o", s(&out("u-undefs.so"))]);

    // --unresolved-symbols (both forms), and its interplay with later flags.
    assert!(gpucc_ld_err(&[s(&undef), "-o", s(&out("u-exe"))]).contains("missing"));
    gpucc_ld(&["--unresolved-symbols=ignore-all", s(&undef), "-o", s(&out("u-ignore"))]);
    gpucc_ld(&["--unresolved-symbols", "ignore-in-object-files", s(&undef), "-o", s(&out("u-ignore2"))]);
    assert_eq!(fs::read(out("u-ignore")).unwrap(), fs::read(out("u-ignore2")).unwrap());
    assert!(gpucc_ld_err(&["--unresolved-symbols=report-all", "-shared", s(&undef), "-o", s(&out("x"))]).contains("missing"));
    assert!(gpucc_ld_err(&["--unresolved-symbols=ignore-all", "--no-undefined", s(&undef), "-o", s(&out("x"))]).contains("missing"));
    assert!(gpucc_ld_err(&["--unresolved-symbols=sometimes", s(&undef), "-o", s(&out("x"))]).contains("sometimes"));

    // -z muldefs / --allow-multiple-definition.
    let dup_inputs = [s(&start), s(&first), s(&second)];
    let err = gpucc_ld_err(&[dup_inputs[0], dup_inputs[1], dup_inputs[2], "-o", s(&out("x"))]);
    assert!(err.contains("dup"), "{err}");
    gpucc_ld(&["-z", "muldefs", dup_inputs[0], dup_inputs[1], dup_inputs[2], "-o", s(&out("m1"))]);
    gpucc_ld(&["--allow-multiple-definition", dup_inputs[0], dup_inputs[1], dup_inputs[2], "-o", s(&out("m2"))]);
    let m1 = fs::read(out("m1")).unwrap();
    assert_eq!(m1, fs::read(out("m2")).unwrap());
    let elf = Elf::parse(&m1);
    assert_eq!(elf.u32_at(elf.sym("dup").value), A64_RET, "first definition");

    // --allow-shlib-undefined / --no-allow-shlib-undefined.
    let needy = write("needy.o", &func_obj("needy", Some("not_anywhere"), 0));
    let main = write("main.o", &caller_obj("needy"));
    let lib = out("libneedy.so");
    gpucc_ld(&["-shared", s(&needy), "-soname", "libneedy.so", "-o", s(&lib)]);
    gpucc_ld(&["-pie", s(&main), s(&lib), "-o", s(&out("n-default"))]);
    gpucc_ld(&["-pie", "--no-allow-shlib-undefined", "--allow-shlib-undefined", s(&main), s(&lib), "-o", s(&out("n-allow"))]);
    let err = gpucc_ld_err(&["-pie", "--no-allow-shlib-undefined", s(&main), s(&lib), "-o", s(&out("x"))]);
    assert!(err.contains("not_anywhere") && err.contains("libneedy.so"), "{err}");
    let err = gpucc_ld_err(&["-pie", "--unresolved-symbols=ignore-all", "--no-allow-shlib-undefined", s(&main), s(&lib), "-o", s(&out("x"))]);
    assert!(err.contains("not_anywhere"), "the later option wins: {err}");

    // -Map=<path> / -Map <path>: same deterministic text; the binary is unaffected.
    let order = write("order.o", &ordering_obj());
    let (map_eq, map_sep, map_again) = (out("eq.map"), out("sep.map"), out("again.map"));
    gpucc_ld(&[&format!("-Map={}", map_eq.display()), s(&order), "-o", s(&out("map-eq"))]);
    gpucc_ld(&["-Map", s(&map_sep), s(&order), "-o", s(&out("map-sep"))]);
    gpucc_ld(&[&format!("--Map={}", map_again.display()), s(&order), "-o", s(&out("map-again"))]);
    gpucc_ld(&[s(&order), "-o", s(&out("map-none"))]);
    let map = fs::read_to_string(&map_eq).unwrap();
    assert_eq!(map, fs::read_to_string(&map_sep).unwrap());
    assert_eq!(map, fs::read_to_string(&map_again).unwrap());
    assert!(map.starts_with("             VMA              LMA     Size Align Out     In      Symbol\n"), "{map}");
    assert!(map.contains("order.o:(.text.c)") && map.lines().any(|l| l.trim_end().ends_with(" _start")), "{map}");
    assert_eq!(fs::read(out("map-eq")).unwrap(), fs::read(out("map-none")).unwrap());
    assert_eq!(fs::read(out("map-sep")).unwrap(), fs::read(out("map-none")).unwrap());
    assert!(gpucc_ld_err(&[s(&order), "-o", s(&out("x")), "-Map"]).contains("requires a file path"));

    // Accepted no-ops leave the output byte-identical.
    gpucc_ld(&[
        "--warn-common", "--no-warn-common", "--fatal-warnings", "--no-fatal-warnings", "-O2", "-O0", "-O", "1",
        "--threads", "--threads=4", "--no-threads", "--thread-count=2", "--thread-count", "2",
        s(&order), "-o", s(&out("noop")),
    ]);
    assert_eq!(fs::read(out("noop")).unwrap(), fs::read(out("map-none")).unwrap());
    // Unknown options are still rejected.
    assert!(gpucc_ld_err(&["--definitely-not-an-option", s(&order), "-o", s(&out("x"))]).contains("unrecognized option"));
}

/// Build a minimal symbol-table-less GNU `.a` archive (`!<arch>\n` + 60-byte member headers).
fn build_plain_archive(members: &[(&str, &[u8])]) -> Vec<u8> {
    let mut ar = b"!<arch>\n".to_vec();
    for &(name, data) in members {
        if ar.len() % 2 != 0 {
            ar.push(b'\n');
        }
        let ident = format!("{name}/");
        let hdr = format!(
            "{ident:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
            "0", "0", "0", "100644", data.len()
        );
        assert_eq!(hdr.len(), 60);
        ar.extend_from_slice(hdr.as_bytes());
        ar.extend_from_slice(data);
    }
    ar
}

#[test]
fn dt_init_and_dt_fini_override_gc_roots_archive_extraction_and_cli() {
    use gpucc_ld::VersionScript;

    // `crti.o`-like object providing `.init` (`_init`) and `.fini` (`_fini`).
    let mut crti = ObjBuilder::aarch64();
    let s_init = crti.sec(".init", AX, 4, &a64(&[A64_RET]));
    let s_fini = crti.sec(".fini", AX, 4, &a64(&[A64_RET]));
    crti.def("_init", STB_GLOBAL, STT_FUNC, s_init, 0, 4);
    crti.def("_fini", STB_GLOBAL, STT_FUNC, s_fini, 0, 4);
    let crti_bytes = crti.build();

    // `numa.o`-like object: exported `numa_available`, STV_HIDDEN `numa_init` in `.text.numa_init`,
    // version-script-hidden `numa_fini` in `.text.numa_fini`, and unreferenced `dead_helper`.
    let mut numa = ObjBuilder::aarch64();
    let s_api = numa.sec(".text.numa_available", AX, 4, &a64(&[A64_RET]));
    let s_ninit = numa.sec(".text.numa_init", AX, 4, &a64(&[A64_NOP, A64_RET]));
    let s_nfini = numa.sec(".text.numa_fini", AX, 4, &a64(&[A64_NOP, A64_NOP, A64_RET]));
    let s_dead = numa.sec(".text.dead_helper", AX, 4, &a64(&[A64_NOP, A64_NOP, A64_NOP, A64_RET]));
    numa.def("numa_available", STB_GLOBAL, STT_FUNC, s_api, 0, 4);
    let sym_ninit = numa.def("numa_init", STB_GLOBAL, STT_FUNC, s_ninit, 0, 8);
    numa.set_visibility(sym_ninit, STV_HIDDEN);
    numa.def("numa_fini", STB_GLOBAL, STT_FUNC, s_nfini, 0, 12);
    let sym_dead = numa.def("dead_helper", STB_GLOBAL, STT_FUNC, s_dead, 0, 16);
    numa.set_visibility(sym_dead, STV_HIDDEN);
    let numa_bytes = numa.build();

    let vs = VersionScript::parse(
        "libnuma.ver",
        b"libnuma_1.1 { global: numa_available; local: *; };",
    )
    .unwrap();

    // 1. Default (`init_symbol = None`, `fini_symbol = None`): `DT_INIT` = `_init`, `DT_FINI` = `_fini`,
    //    and `--gc-sections` strips unreferenced hidden `numa_init`, `numa_fini`, and `dead_helper`.
    let default_cfg = LinkerConfig {
        output_kind: OutputKind::SharedLib,
        gc_sections: true,
        icf: IcfMode::Safe,
        version_script: Some(vs.clone()),
        ..LinkerConfig::default()
    };
    let (_, def_elf) = link_ok(
        &[raw("crti.o", crti_bytes.clone()), raw("numa.o", numa_bytes.clone())],
        &default_cfg,
    );
    let def_dyn = def_elf.dynamic();
    assert_eq!(
        def_dyn.iter().find(|&&(t, _)| t == DT_INIT).map(|&(_, v)| v),
        Some(def_elf.sym("_init").value)
    );
    assert_eq!(
        def_dyn.iter().find(|&&(t, _)| t == DT_FINI).map(|&(_, v)| v),
        Some(def_elf.sym("_fini").value)
    );
    assert!(def_elf.try_sym("numa_init").is_none(), "unreferenced without -init");
    assert!(def_elf.try_sym("numa_fini").is_none(), "unreferenced without -fini");

    // 2. `-init numa_init -fini numa_fini` with `--gc-sections` + `--icf=safe` + `--version-script`:
    //    keeps `numa_init` and `numa_fini` alive, strips `dead_helper`, and overrides `_init`/`_fini`!
    let custom_cfg = LinkerConfig {
        init_symbol: Some("numa_init".to_string()),
        fini_symbol: Some("numa_fini".to_string()),
        ..default_cfg.clone()
    };
    let (_, cust_elf) = link_ok(
        &[raw("crti.o", crti_bytes.clone()), raw("numa.o", numa_bytes.clone())],
        &custom_cfg,
    );
    let cust_dyn = cust_elf.dynamic();
    let vma_ninit = cust_elf.sym("numa_init").value;
    let vma_nfini = cust_elf.sym("numa_fini").value;
    assert_ne!(vma_ninit, cust_elf.sym("_init").value);
    assert_ne!(vma_nfini, cust_elf.sym("_fini").value);
    assert_eq!(
        cust_dyn.iter().find(|&&(t, _)| t == DT_INIT).map(|&(_, v)| v),
        Some(vma_ninit)
    );
    assert_eq!(
        cust_dyn.iter().find(|&&(t, _)| t == DT_FINI).map(|&(_, v)| v),
        Some(vma_nfini)
    );
    assert!(cust_elf.try_sym("dead_helper").is_none(), "dead_helper must still be GC'd");

    // 3. Works WITHOUT `.init` / `.fini` sections (`-nostartfiles` / no `crti.o`).
    let (_, no_crti_elf) = link_ok(&[raw("numa.o", numa_bytes.clone())], &custom_cfg);
    let no_crti_dyn = no_crti_elf.dynamic();
    assert!(no_crti_elf.sec(".init").is_none() && no_crti_elf.sec(".fini").is_none());
    assert_eq!(
        no_crti_dyn.iter().find(|&&(t, _)| t == DT_INIT).map(|&(_, v)| v),
        Some(no_crti_elf.sym("numa_init").value)
    );
    assert_eq!(
        no_crti_dyn.iter().find(|&&(t, _)| t == DT_FINI).map(|&(_, v)| v),
        Some(no_crti_elf.sym("numa_fini").value)
    );

    // 4. Archive extraction: `-init ar_init_fn` extracts `ar_init.o` from `.a` without pulling `ar_unused.o`.
    let ar_init_bytes = func_obj("ar_init_fn", None, 1).build();
    let ar_unused_bytes = func_obj("ar_unused_fn", None, 2).build();
    let ar_bytes = build_plain_archive(&[
        ("ar_init.o", &ar_init_bytes),
        ("ar_unused.o", &ar_unused_bytes),
    ]);
    let ar_cfg = LinkerConfig {
        output_kind: OutputKind::SharedLib,
        gc_sections: true,
        init_symbol: Some("ar_init_fn".to_string()),
        ..LinkerConfig::default()
    };
    let (ar_out, ar_elf) = link_ok(
        &[raw("numa.o", numa_bytes.clone()), raw("libinit.a", ar_bytes)],
        &ar_cfg,
    );
    assert_eq!(ar_out.stats.extracted_archive_members, 1);
    assert!(ar_elf.try_sym("ar_unused_fn").is_none());
    assert_eq!(
        ar_elf.dynamic().iter().find(|&&(t, _)| t == DT_INIT).map(|&(_, v)| v),
        Some(ar_elf.sym("ar_init_fn").value)
    );

    // 5. Missing `-init` / `-fini` symbol under `-z defs`: does NOT error, omits `DT_INIT`/`DT_FINI`,
    //    and does NOT emit `SHN_UNDEF` entries into `.symtab` or `.dynsym`.
    let missing_cfg = LinkerConfig {
        output_kind: OutputKind::SharedLib,
        no_undefined: true,
        init_symbol: Some("nonexistent_init".to_string()),
        fini_symbol: Some("nonexistent_fini".to_string()),
        ..LinkerConfig::default()
    };
    let (_, miss_elf) = link_ok(
        &[raw("crti.o", crti_bytes.clone()), raw("numa.o", numa_bytes.clone())],
        &missing_cfg,
    );
    assert!(!miss_elf.dynamic().iter().any(|&(t, _)| t == DT_INIT || t == DT_FINI));
    assert!(miss_elf.try_sym("nonexistent_init").is_none());
    assert!(miss_elf.try_dynsym("nonexistent_init").is_none());

    // 6. `gpucc-ld` CLI flag spellings (`-init`, `-init=`, `--init`, `--init=`, `-fini`, `-fini=`,
    //    `--fini`, `--fini=`) with last-flag-wins semantics.
    let dir = test_dir(SUITE, "init-fini-cli");
    let crti_p = dir.join("crti.o");
    let numa_p = dir.join("numa.o");
    fs::write(&crti_p, &crti_bytes).unwrap();
    fs::write(&numa_p, &numa_bytes).unwrap();
    let so1 = dir.join("cli1.so");
    let so2 = dir.join("cli2.so");
    gpucc_ld(&[
        "-shared",
        "--gc-sections",
        "-init",
        "overridden_a",
        "-init=overridden_b",
        "--init",
        "overridden_c",
        "--init=numa_init",
        "-fini=overridden_x",
        "--fini=overridden_y",
        "-fini",
        "overridden_z",
        "--fini",
        "numa_fini",
        s(&crti_p),
        s(&numa_p),
        "-o",
        s(&so1),
    ]);
    gpucc_ld(&[
        "-shared",
        "--gc-sections",
        "-init",
        "numa_init",
        "-fini",
        "numa_fini",
        s(&crti_p),
        s(&numa_p),
        "-o",
        s(&so2),
    ]);
    let cli_bytes = fs::read(&so1).unwrap();
    assert_eq!(cli_bytes, fs::read(&so2).unwrap());
    let cli_elf = Elf::parse(&cli_bytes);
    assert_eq!(
        cli_elf.dynamic().iter().find(|&&(t, _)| t == DT_INIT).map(|&(_, v)| v),
        Some(cli_elf.sym("numa_init").value)
    );
    assert_eq!(
        cli_elf.dynamic().iter().find(|&&(t, _)| t == DT_FINI).map(|&(_, v)| v),
        Some(cli_elf.sym("numa_fini").value)
    );
    for bad in [&["-init"][..], &["-init="], &["--fini"], &["--fini="]] {
        let mut args = vec!["-shared", s(&numa_p), "-o", s(&so2)];
        args.extend_from_slice(bad);
        assert!(gpucc_ld_err(&args).contains("requires a symbol name"));
    }
}

/// Build a GNU `.a` archive WITH an explicit `/` 32-bit big-endian symbol index (`!<arch>\n` + `/`).
fn build_gnu_symtab_archive(members: &[(&str, &[u8], &[&str])]) -> Vec<u8> {
    let mut str_bytes = Vec::new();
    let mut sym_count = 0u32;
    for &(_, _, syms) in members {
        for &sym in syms {
            str_bytes.extend_from_slice(sym.as_bytes());
            str_bytes.push(0);
            sym_count += 1;
        }
    }
    let symtab_body_len = 4 + (sym_count as usize) * 4 + str_bytes.len();
    let mut first_member_off = 8 + 60 + symtab_body_len;
    if first_member_off % 2 != 0 {
        first_member_off += 1;
    }

    let mut member_offsets = Vec::with_capacity(members.len());
    let mut cur_off = first_member_off;
    for &(_, data, _) in members {
        if cur_off % 2 != 0 {
            cur_off += 1;
        }
        member_offsets.push(cur_off as u32);
        cur_off += 60 + data.len();
    }

    let mut symtab_body = Vec::with_capacity(symtab_body_len);
    symtab_body.extend_from_slice(&sym_count.to_be_bytes());
    for (m_idx, &(_, _, syms)) in members.iter().enumerate() {
        for _ in syms {
            symtab_body.extend_from_slice(&member_offsets[m_idx].to_be_bytes());
        }
    }
    symtab_body.extend_from_slice(&str_bytes);

    let mut ar = b"!<arch>\n".to_vec();
    let sym_hdr = format!(
        "{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
        "/", "0", "0", "0", "0", symtab_body.len()
    );
    assert_eq!(sym_hdr.len(), 60);
    ar.extend_from_slice(sym_hdr.as_bytes());
    ar.extend_from_slice(&symtab_body);

    for (m_idx, &(name, data, _)) in members.iter().enumerate() {
        if ar.len() % 2 != 0 {
            ar.push(b'\n');
        }
        assert_eq!(ar.len() as u32, member_offsets[m_idx]);
        let ident = format!("{name}/");
        let hdr = format!(
            "{ident:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
            "0", "0", "0", "100644", data.len()
        );
        assert_eq!(hdr.len(), 60);
        ar.extend_from_slice(hdr.as_bytes());
        ar.extend_from_slice(data);
    }
    ar
}

#[test]
fn redteam_init_fini_libnuma_symver_icf_all_positional_archives_pie_and_weak_undef() {
    use gpucc_ld::VersionScript;

    // 1. TRAP 1 (`libnuma.so` `.symver` + `--version-script` `local: *;` + `STV_HIDDEN` +
    //    `--gc-sections` + `--icf=all`):
    let mut crti = ObjBuilder::aarch64();
    let s_init = crti.sec(".init", AX, 4, &a64(&[A64_RET]));
    let s_fini = crti.sec(".fini", AX, 4, &a64(&[A64_RET]));
    crti.def("_init", STB_GLOBAL, STT_FUNC, s_init, 0, 4);
    crti.def("_fini", STB_GLOBAL, STT_FUNC, s_fini, 0, 4);
    let crti_bytes = crti.build();

    let mut numa = ObjBuilder::aarch64();
    let s_avail = numa.sec(".text.numa_available", AX, 4, &a64(&[A64_RET]));
    let s_v1 = numa.sec(".text.sched_v1", AX, 4, &a64(&[A64_NOP, A64_RET]));
    let s_v2 = numa.sec(".text.sched_v2", AX, 4, &a64(&[A64_NOP, A64_NOP, A64_RET]));
    // Identical body to `s_twin` so `--icf=all` actively folds `s_ninit` with `s_twin`!
    let init_body = a64(&[0xd280_0540, A64_RET]); // mov x0, #42; ret
    let s_ninit = numa.sec(".text.numa_init", AX, 4, &init_body);
    let s_twin = numa.sec(".text.exported_twin", AX, 4, &init_body);
    let s_nfini = numa.sec(".text.numa_fini", AX, 4, &a64(&[0xd280_0000, A64_RET]));
    let s_dead = numa.sec(".text.dead_fn", AX, 4, &a64(&[A64_NOP, A64_NOP, A64_NOP, A64_RET]));

    numa.def("numa_available", STB_GLOBAL, STT_FUNC, s_avail, 0, 4);
    numa.def(
        "numa_sched_getaffinity@libnuma_1.1",
        STB_GLOBAL,
        STT_FUNC,
        s_v1,
        0,
        8,
    );
    numa.def(
        "numa_sched_getaffinity@@libnuma_1.2",
        STB_GLOBAL,
        STT_FUNC,
        s_v2,
        0,
        12,
    );
    numa.def("exported_twin", STB_GLOBAL, STT_FUNC, s_twin, 0, 8);
    let sym_ninit = numa.def("numa_init", STB_GLOBAL, STT_FUNC, s_ninit, 0, 8);
    numa.set_visibility(sym_ninit, STV_HIDDEN);
    // `numa_fini` starts `STV_DEFAULT`, demoted strictly by `local: *;` in `--version-script`.
    numa.def("numa_fini", STB_GLOBAL, STT_FUNC, s_nfini, 0, 8);
    numa.def("dead_fn", STB_GLOBAL, STT_FUNC, s_dead, 0, 16);
    let numa_bytes = numa.build();

    let vs = VersionScript::parse(
        "versions.ldscript",
        b"libnuma_1.1 {\n  global:\n    numa_available;\n    exported_twin;\n    numa_sched_getaffinity;\n  local:\n    *;\n};\n\
          libnuma_1.2 {\n  global:\n    numa_sched_getaffinity;\n} libnuma_1.1;\n",
    )
    .unwrap();

    let icf_all_cfg = LinkerConfig {
        output_kind: OutputKind::SharedLib,
        gc_sections: true,
        icf: IcfMode::All,
        init_symbol: Some("numa_init".to_string()),
        fini_symbol: Some("numa_fini".to_string()),
        version_script: Some(vs),
        ..LinkerConfig::default()
    };
    let (numa_out, numa_elf) = link_ok(
        &[raw("crti.o", crti_bytes.clone()), raw("numa.o", numa_bytes)],
        &icf_all_cfg,
    );
    assert!(
        numa_out.stats.icf_folded_sections >= 1,
        "--icf=all must fold identical .text.numa_init and .text.exported_twin"
    );
    // Neither `numa_init` nor `numa_fini` may leak into `.dynsym`!
    assert!(
        numa_elf.try_dynsym("numa_init").is_none(),
        "STV_HIDDEN numa_init must NOT appear in .dynsym"
    );
    assert!(
        numa_elf.try_dynsym("numa_fini").is_none(),
        "version-script local:* numa_fini must NOT appear in .dynsym"
    );
    assert!(numa_elf.try_dynsym("numa_available").is_some());
    assert_eq!(
        numa_elf.dynsym.iter().filter(|s| s.name == "numa_sched_getaffinity").count(),
        2,
        "both @libnuma_1.1 and @@libnuma_1.2 .symver definitions must be exported in .dynsym"
    );
    // In `.symtab`, `STV_HIDDEN` `numa_init` stays `STB_GLOBAL` + `STV_HIDDEN` (matching GNU `ld`
    // / `lld`), while `STV_DEFAULT` `numa_fini` demoted by `--version-script` `local: *;` becomes `STB_LOCAL`.
    let sym_ni = numa_elf.sym("numa_init");
    let sym_nf = numa_elf.sym("numa_fini");
    assert_eq!(sym_ni.bind(), STB_GLOBAL);
    assert_eq!(sym_ni.other & 0x3, STV_HIDDEN);
    assert_eq!(sym_nf.bind(), STB_LOCAL);
    assert!(numa_elf.try_sym("dead_fn").is_none());
    let dyn_tags = numa_elf.dynamic();
    assert_eq!(
        dyn_tags.iter().find(|&&(t, _)| t == DT_INIT).map(|&(_, v)| v),
        Some(sym_ni.value)
    );
    assert_eq!(
        dyn_tags.iter().find(|&&(t, _)| t == DT_FINI).map(|&(_, v)| v),
        Some(sym_nf.value)
    );
    // Verify zero dynamic relocations overwrite `.dynamic` (ld.so adds load bias `l_addr` once).
    let dyn_sh = numa_elf.sec(".dynamic").expect(".dynamic section");
    for r in numa_elf.all_relas() {
        assert!(
            r.offset < dyn_sh.addr || r.offset >= dyn_sh.addr + dyn_sh.size,
            "unexpected dynamic relocation at {:#x} inside .dynamic ({:#x}..{:#x})",
            r.offset,
            dyn_sh.addr,
            dyn_sh.addr + dyn_sh.size
        );
    }

    // 2. TRAP 2A: Positional single-pass `.a` archive extraction WITHOUT `--start-group`:
    //    `[libinit.a, libhelper.a, main.o]` where `libinit.a` precedes `main.o` at Stage 0 and
    //    `arch_init.o` inside `libinit.a` references `arch_helper` inside `libhelper.a` at Stage 1!
    let mut arch_init_obj = ObjBuilder::aarch64();
    let s_ai = arch_init_obj.sec(".text.arch_init", AX, 4, &a64(&[A64_BL, A64_RET]));
    arch_init_obj.def("arch_init", STB_GLOBAL, STT_FUNC, s_ai, 0, 8);
    let u_helper = arch_init_obj.undef("arch_helper", STB_GLOBAL);
    arch_init_obj.reloc(s_ai, 0, u_helper, R_AARCH64_CALL26, 0);
    let arch_init_b = arch_init_obj.build();

    let arch_unused_b = func_obj("arch_unused", None, 1).build();
    let arch_helper_b = func_obj("arch_helper", None, 2).build();
    let arch_fini_b = func_obj("arch_fini", None, 3).build();

    let libinit_ar = build_gnu_symtab_archive(&[
        ("arch_init.o", &arch_init_b, &["arch_init"]),
        ("arch_unused.o", &arch_unused_b, &["arch_unused"]),
    ]);
    let libhelper_ar = build_gnu_symtab_archive(&[
        ("arch_helper.o", &arch_helper_b, &["arch_helper"]),
        ("arch_fini.o", &arch_fini_b, &["arch_fini"]),
    ]);

    let mut pie_main = ObjBuilder::aarch64();
    let s_start = pie_main.sec(".text._start", AX, 4, &a64(&[A64_RET]));
    pie_main.def("_start", STB_GLOBAL, STT_FUNC, s_start, 0, 4);
    let pie_main_b = pie_main.build();

    // 2B: Link as `-pie` (`OutputKind::PieExec`, `ET_DYN`) with positional archives BEFORE `_start`!
    let pie_cfg = LinkerConfig {
        output_kind: OutputKind::PieExec,
        gc_sections: true,
        no_undefined: true,
        init_symbol: Some("arch_init".to_string()),
        fini_symbol: Some("arch_fini".to_string()),
        ..LinkerConfig::default()
    };
    let (pie_out, pie_elf) = link_ok(
        &[
            raw("libinit.a", libinit_ar),
            raw("libhelper.a", libhelper_ar),
            raw("crti.o", crti_bytes),
            raw("main.o", pie_main_b),
        ],
        &pie_cfg,
    );
    assert_eq!(pie_elf.e_type(), ET_DYN);
    assert_eq!(
        pie_out.stats.extracted_archive_members, 3,
        "must extract arch_init.o, arch_helper.o, and arch_fini.o without pulling arch_unused.o"
    );
    assert!(pie_elf.try_sym("arch_unused").is_none());
    assert!(pie_elf.try_sym("arch_helper").is_some());
    let pie_dyn = pie_elf.dynamic();
    assert_eq!(
        pie_dyn.iter().find(|&&(t, _)| t == DT_INIT).map(|&(_, v)| v),
        Some(pie_elf.sym("arch_init").value)
    );
    assert_eq!(
        pie_dyn.iter().find(|&&(t, _)| t == DT_FINI).map(|&(_, v)| v),
        Some(pie_elf.sym("arch_fini").value)
    );
    let pie_dyn_sh = pie_elf.sec(".dynamic").expect("PIE .dynamic");
    for r in pie_elf.all_relas() {
        assert!(
            r.offset < pie_dyn_sh.addr || r.offset >= pie_dyn_sh.addr + pie_dyn_sh.size,
            "PIE must NOT emit dynamic relocation inside .dynamic ({:#x})",
            r.offset
        );
    }

    // 3. Bug #4 Regression: unsatisfied `STB_WEAK` `SHN_UNDEF` reference to `opt_weak_init` in an
    //    active `.o` combined with `-init opt_weak_init` MUST NOT upgrade `WeakUndefined` to a
    //    strong `Undefined` error under `PieExec` / `-z defs`, and MUST preserve `STB_WEAK` in
    //    `-shared` `.dynsym`!
    let mut weak_caller = ObjBuilder::aarch64();
    let s_wc = weak_caller.sec(".text", AX, 4, &a64(&[A64_BL, A64_RET]));
    weak_caller.def("_start", STB_GLOBAL, STT_FUNC, s_wc, 0, 8);
    let w_sym = weak_caller.undef("opt_weak_init", STB_WEAK);
    weak_caller.reloc(s_wc, 0, w_sym, R_AARCH64_CALL26, 0);
    let weak_caller_b = weak_caller.build();

    let (_, weak_pie) = link_ok(
        &[raw("weak_caller.o", weak_caller_b.clone())],
        &LinkerConfig {
            output_kind: OutputKind::PieExec,
            no_undefined: true,
            init_symbol: Some("opt_weak_init".to_string()),
            ..LinkerConfig::default()
        },
    );
    assert!(
        !weak_pie.dynamic().iter().any(|&(t, _)| t == DT_INIT),
        "unsatisfied weak -init symbol must omit DT_INIT"
    );
    let weak_dynsym = weak_pie
        .try_dynsym("opt_weak_init")
        .expect("preemptible weak undef in dynamic pie enters .dynsym as STB_WEAK");
    assert_eq!(
        weak_dynsym.bind(),
        STB_WEAK,
        "-init opt_weak_init must NOT upgrade STB_WEAK undefined reference to STB_GLOBAL"
    );

    let (_, weak_shlib_zdefs) = link_ok(
        &[raw("weak_caller.o", weak_caller_b)],
        &LinkerConfig {
            output_kind: OutputKind::SharedLib,
            no_undefined: true,
            init_symbol: Some("opt_weak_init".to_string()),
            ..LinkerConfig::default()
        },
    );
    assert_eq!(
        weak_shlib_zdefs.try_dynsym("opt_weak_init").unwrap().bind(),
        STB_WEAK
    );
}

const PICK_FIRST_C: &str = "int pick(void) { return 11; }\n";
const PICK_SECOND_C: &str = "int pick(void) { return 22; }\n";
const PICK_MAIN_C: &str = "int pick(void);\nint run_checks(void) { return pick(); }\n";
const MAYBE_CALL_C: &str = r#"
int missing_fn(int);
volatile int never = 0;
int run_checks(void) { return never ? missing_fn(1) : 7; }
"#;
const NEEDY_C: &str = "int not_anywhere(int);\nint needy(int v) { return not_anywhere(v) + 1; }\n";
const NEEDY_USER_C: &str = "int needy(int);\nvolatile int never = 0;\nint run_checks(void) { return never ? needy(1) : 5; }\n";

#[test]
fn live_flags_agree_with_gnu_ld_aarch64() {
    let test = "live_flags_agree_with_gnu_ld_aarch64";
    let Some(tc) = Toolchain::host_aarch64(SUITE, test) else {
        return;
    };
    let Some(gnu_ld) = tc.gnu_ld.clone() else {
        eprintln!("[SKIP] {test}: no GNU ld");
        return;
    };
    let dir = tc.dir("flags");
    let free = ["-ffreestanding", "-fno-builtin", "-fno-pic"];
    let pic = ["-ffreestanding", "-fno-builtin", "-fPIC"];
    let start = tc.compile(&dir, "start", START_C, &free);
    let first = tc.compile(&dir, "first", PICK_FIRST_C, &free);
    let second = tc.compile(&dir, "second", PICK_SECOND_C, &free);
    let pick_main = tc.compile(&dir, "pick_main", PICK_MAIN_C, &free);
    let maybe = tc.compile(&dir, "maybe", MAYBE_CALL_C, &free);
    let maybe_pic = tc.compile(&dir, "maybe_pic", MAYBE_CALL_C, &pic);
    let needy = tc.compile(&dir, "needy", NEEDY_C, &pic);
    let needy_user = tc.compile(&dir, "needy_user", NEEDY_USER_C, &free);
    let libneedy = dir.join("libneedy.so");
    run_ok(&gnu_ld, &["-shared", s(&needy), "-soname", "libneedy.so", "-o", s(&libneedy)]);

    // (flags + inputs, expected to link, exit code of the static result if it runs)
    let (st, f, sec, pm, mb, mbp, nu, lib) = (s(&start), s(&first), s(&second), s(&pick_main), s(&maybe), s(&maybe_pic), s(&needy_user), s(&libneedy));
    let cases: Vec<(&str, Vec<&str>, bool, Option<i32>)> = vec![
        ("duplicate definition", vec!["-static", st, pm, f, sec], false, None),
        ("-z muldefs", vec!["-static", "-z", "muldefs", st, pm, f, sec], true, Some(11)),
        ("-z muldefs (swapped)", vec!["-static", "-z", "muldefs", st, pm, sec, f], true, Some(22)),
        ("--allow-multiple-definition", vec!["-static", "--allow-multiple-definition", st, pm, f, sec], true, Some(11)),
        ("undefined in an executable", vec!["-static", st, mb], false, None),
        ("--unresolved-symbols=ignore-all", vec!["-static", "--unresolved-symbols=ignore-all", st, mb], true, Some(7)),
        ("--unresolved-symbols=ignore-in-object-files", vec!["-static", "--unresolved-symbols=ignore-in-object-files", st, mb], true, Some(7)),
        ("-shared with an undefined reference", vec!["-shared", mbp], true, None),
        ("-shared -z defs", vec!["-shared", "-z", "defs", mbp], false, None),
        ("-shared --no-undefined", vec!["-shared", "--no-undefined", mbp], false, None),
        ("-shared -z defs -z undefs", vec!["-shared", "-z", "defs", "-z", "undefs", mbp], true, None),
        ("-shared --unresolved-symbols=report-all", vec!["-shared", "--unresolved-symbols=report-all", mbp], false, None),
        ("--allow-shlib-undefined", vec!["--allow-shlib-undefined", st, nu, lib], true, None),
        ("--no-allow-shlib-undefined", vec!["--no-allow-shlib-undefined", st, nu, lib], false, None),
        ("--unresolved-symbols=ignore-in-shared-libs", vec!["--unresolved-symbols=ignore-in-shared-libs", st, nu, lib], true, None),
        ("--unresolved-symbols=ignore-in-object-files + library", vec!["--unresolved-symbols=ignore-in-object-files", st, nu, lib], false, None),
        ("accepted no-ops", vec!["-static", "--warn-common", "--no-fatal-warnings", "-O1", "-z", "muldefs", st, pm, f, sec], true, Some(11)),
    ];
    for (idx, (what, args, expect_ok, expect_code)) in cases.iter().enumerate() {
        let mut results = Vec::new();
        for (who, linker) in [("gpucc-ld", GPUCC_LD), ("GNU ld", gnu_ld.as_str())] {
            let exe = dir.join(format!("case{idx}-{}", who.replace(' ', "-")));
            let mut full = args.clone();
            full.extend(["-o", s(&exe)]);
            let (ok, stdout, stderr) = run(linker, &full);
            assert_eq!(ok, *expect_ok, "{who}: {what}: {stdout}{stderr}");
            let code = match (ok, expect_code) {
                (true, Some(_)) => tc.run(test, &exe, &[], false).and_then(|(code, _)| code),
                _ => None,
            };
            results.push((ok, code));
        }
        assert_eq!(results[0], results[1], "{what}: gpucc-ld vs GNU ld");
        assert_eq!(results[0].1, *expect_code, "{what}: exit code");
    }

    // -Map: both linkers write one; ours lists every allocated section of its output.
    let (ours_map, ref_map, exe) = (dir.join("ours.map"), dir.join("ref.map"), dir.join("map-exe"));
    gpucc_ld(&["-static", &format!("-Map={}", ours_map.display()), st, pm, f, "-o", s(&exe)]);
    run_ok(&gnu_ld, &["-static", &format!("-Map={}", ref_map.display()), st, pm, f, "-o", s(&dir.join("map-ref"))]);
    let (map, ref_text) = (fs::read_to_string(&ours_map).unwrap(), fs::read_to_string(&ref_map).unwrap());
    assert!(!ref_text.is_empty());
    let sections = run_ok("readelf", &["-SW", s(&exe)]);
    let elf = Elf::parse(&fs::read(&exe).unwrap());
    for sec in elf.secs.iter().filter(|sec| sec.flags & SHF_ALLOC != 0) {
        assert!(sections.contains(&sec.name));
        assert!(map.lines().any(|l| l.ends_with(&format!(" {}", sec.name))), "{} missing from the map:\n{map}", sec.name);
        assert!(ref_text.contains(&sec.name), "GNU ld map also lists {}", sec.name);
    }
    for sym in ["pick", "run_checks", "_start"] {
        let value = elf.sym(sym).value;
        assert!(map.lines().any(|l| l.starts_with(&format!("{value:16x} ")) && l.trim_end().ends_with(&format!(" {sym}"))), "{sym}:\n{map}");
        assert!(ref_text.contains(sym));
    }
}
