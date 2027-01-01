//! Red-team regressions for the IFUNC / `SHF_X86_64_LARGE` work. Each test reproduces a
//! defect found by differential testing against GNU `ld` and glibc's `ld.so`:
//!
//! 1. `&ifunc + addend` in a data word of a position-independent output became an
//!    `IRELATIVE` relocation whose `r_addend` was `resolver + addend`: `ld.so` then *called*
//!    into the middle of the resolver and stored whatever came back. (GNU ld rejects the
//!    relocation; gpucc-ld now uses the canonical `.iplt` address + addend.)
//! 2. The `.igot.plt` `IRELATIVE` relocations always ended `.rela.dyn`, which `ld.so`
//!    relocates before `.rela.plt`: a resolver calling an imported function (`getauxval`)
//!    jumped through a `.got.plt` slot that was not bound (`-z now`) or not rebased (PIE)
//!    yet and crashed, where the GNU ld output runs. They now end `.rela.plt`, behind every
//!    `JUMP_SLOT`, whenever the output has a PLT.
//! 3. `_end` / `end` stopped at the small `.bss`, below the writable large data (`.ldata`,
//!    `.lbss`): whatever treats `_end` as the end of the program's data (heap start of a
//!    freestanding allocator, conservative GC root scan) missed or overwrote it. GNU ld puts
//!    `_end` behind the large data.
//!
//! The synthetic tests need no host tool. The live ones compile with `gcc` (and the x86-64
//! cross compiler under `qemu-x86_64`), and print `[SKIP]` when a tool is missing.

mod common;

use std::fs;

use common::elfkit::*;
use gpucc_ld::elf::*;
use gpucc_ld::{link_raw_inputs, LinkerConfig, OutputKind, RawInput};

const SUITE: &str = "gpucc-ld-redteam-ifunc-large-test";

const A64_BL: u32 = 0x9400_0000;
const A64_RET: u32 = 0xd65f_03c0;
const AX: u64 = SHF_ALLOC | SHF_EXECINSTR;
const WA: u64 = SHF_ALLOC | SHF_WRITE;
const LARGE: u64 = SHF_X86_64_LARGE;

fn a64(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn link_elf(name: &str, obj: &ObjBuilder, config: &LinkerConfig) -> Elf {
    let out = link_raw_inputs(
        &[RawInput {
            name: name.to_string(),
            bytes: obj.build(),
        }],
        config,
    )
    .unwrap_or_else(|e| panic!("link {name}: {e}"));
    Elf::parse(&out.bytes)
}

fn irelative(x86: bool) -> u32 {
    if x86 {
        R_X86_64_IRELATIVE
    } else {
        R_AARCH64_IRELATIVE
    }
}

fn relative(x86: bool) -> u32 {
    if x86 {
        R_X86_64_RELATIVE
    } else {
        R_AARCH64_RELATIVE
    }
}

fn jump_slot(x86: bool) -> u32 {
    if x86 {
        R_X86_64_JUMP_SLOT
    } else {
        R_AARCH64_JUMP_SLOT
    }
}

fn dyn_tag(elf: &Elf, tag: u64) -> Option<u64> {
    elf.dynamic().iter().find(|&&(t, _)| t == tag).map(|&(_, v)| v)
}

// ============================================================
// 1. `&ifunc + addend` in a data word
// ============================================================

/// PIE object: `entry` calls the hidden IFUNC `h` (resolver = the last `ret`); `.data` holds
/// the listed `&h + addend` words. Returns `(object, offset of the resolver in .text)`.
fn ifunc_data_words_obj(x86: bool, addends: &[i64]) -> (ObjBuilder, u64) {
    let (mut o, text, resolver_off) = if x86 {
        let mut o = ObjBuilder::x86_64();
        // call h ; ret ; ret
        let text = o.sec(".text", AX, 16, &[0xe8, 0, 0, 0, 0, 0xc3, 0xc3]);
        (o, text, 6u64)
    } else {
        let mut o = ObjBuilder::aarch64();
        let text = o.sec(".text", AX, 4, &a64(&[A64_BL, A64_RET, A64_RET]));
        (o, text, 8u64)
    };
    let data = o.sec(".data", WA, 8, &vec![0u8; addends.len() * 8]);
    o.def("entry", STB_GLOBAL, STT_FUNC, text, 0, resolver_off);
    let h = o.def("h", STB_GLOBAL, STT_GNU_IFUNC, text, resolver_off, if x86 { 1 } else { 4 });
    o.set_visibility(h, STV_HIDDEN);
    o.def("words", STB_GLOBAL, STT_OBJECT, data, 0, addends.len() as u64 * 8);
    if x86 {
        o.reloc(text, 1, h, R_X86_64_PLT32, -4);
    } else {
        o.reloc(text, 0, h, R_AARCH64_CALL26, 0);
    }
    let abs64 = if x86 { R_X86_64_64 } else { R_AARCH64_ABS64 };
    for (i, &addend) in addends.iter().enumerate() {
        o.reloc(data, i as u64 * 8, h, abs64, addend);
    }
    (o, resolver_off)
}

fn pie_config() -> LinkerConfig {
    LinkerConfig {
        output_kind: OutputKind::PieExec,
        entry_symbol: "entry".to_string(),
        ..LinkerConfig::default()
    }
}

#[test]
fn ifunc_data_word_with_addend_never_moves_the_resolver_entry_point() {
    for x86 in [false, true] {
        let tag = if x86 { "x86_64" } else { "aarch64" };

        // Control: a plain `&h` word is an IRELATIVE at the place, naming the resolver.
        let (obj, resolver_off) = ifunc_data_words_obj(x86, &[0]);
        let elf = link_elf("ifunc_word.o", &obj, &pie_config());
        let resolver = elf.sec(".text").unwrap().addr + resolver_off;
        let words = elf.sym("words").value;
        let relas = elf.all_relas();
        assert!(
            relas.contains(&Rela { offset: words, sym: 0, r_type: irelative(x86), addend: resolver as i64 }),
            "{tag}: &h is an IRELATIVE at the word: {relas:x?}"
        );

        // `&h + 4`, `&h`, `&h - 8`: no IRELATIVE may carry anything but the resolver address
        // (its `r_addend` is what `ld.so` calls).
        let (obj, resolver_off) = ifunc_data_words_obj(x86, &[4, 0, -8]);
        let elf = link_elf("ifunc_word_addend.o", &obj, &pie_config());
        let resolver = elf.sec(".text").unwrap().addr + resolver_off;
        let words = elf.sym("words").value;
        let iplt = elf.sec(".iplt").expect(".iplt").addr;
        let igot = elf.sec(".igot.plt").expect(".igot.plt").addr;
        let relas = elf.all_relas();
        let irel: Vec<&Rela> = relas.iter().filter(|r| r.r_type == irelative(x86)).collect();
        assert!(
            irel.iter().all(|r| r.addend as u64 == resolver),
            "{tag}: an IRELATIVE calls something other than the resolver {resolver:#x}: {irel:x?}"
        );
        // The symbol has one canonical address, its `.iplt` stub, for all three words.
        assert_eq!(irel.len(), 1, "{tag}: only the .igot.plt slot is IRELATIVE: {irel:x?}");
        assert_eq!(irel[0].offset, igot, "{tag}");
        for (i, addend) in [4i64, 0, -8].into_iter().enumerate() {
            let want = Rela {
                offset: words + i as u64 * 8,
                sym: 0,
                r_type: relative(x86),
                addend: iplt as i64 + addend,
            };
            assert!(relas.contains(&want), "{tag}: word {i} = .iplt stub {addend:+}: {relas:x?}");
        }
        let h = elf.sym("h");
        assert_eq!((h.st_type(), h.value), (STT_FUNC, iplt), "{tag}: h is the canonical stub");
    }
}

/// `&f + 4` / `&s + 8` in data initializers next to plain `&f` words and code references.
const ADDEND_C: &str = r#"
#include <stdio.h>
typedef int (*fn_t)(int);
static int impl_a(int x) { return x + 100; }
static fn_t resolve_f(void) { return impl_a; }
int f(int) __attribute__((ifunc("resolve_f")));
static int s(int) __attribute__((ifunc("resolve_f")));
char *f_plus = (char *)f + 4;
char *s_plus = (char *)s + 8;
fn_t tab[] = { f, s };
fn_t volatile vf = f;
int main(void) {
    int rc = 0;
    if (f_plus != (char *)tab[0] + 4) rc |= 1;
    if (f_plus != (char *)f + 4) rc |= 2;
    if (s_plus != (char *)tab[1] + 8) rc |= 4;
    if (vf != f || tab[0] != f) rc |= 8;
    if (tab[0](1) != 101 || tab[1](1) != 101 || ((fn_t)(f_plus - 4))(2) != 102) rc |= 16;
    printf("addend=%d\n", rc);
    return rc;
}
"#;

fn live_addend_scenario(tc: &Toolchain, test: &str) {
    let dir = tc.dir("addend");
    for (mode, pic_flag, pie) in [("nopic", "-fno-pic", false), ("pie", "-fPIE", true), ("pic", "-fPIC", true)] {
        let obj = tc.compile(&dir, &format!("addend_{mode}"), ADDEND_C, &[pic_flag]);
        let exe = dir.join(format!("addend-{mode}"));
        gpucc_ld(&as_strs(&tc.glibc_link_args(pie, &[obj.as_path()], &dir, &exe)));

        let elf = Elf::parse(&fs::read(&exe).unwrap());
        let resolver = elf.sym("resolve_f").value;
        let irel: Vec<Rela> = elf.all_relas().into_iter().filter(|r| r.r_type == irelative(tc.x86)).collect();
        assert!(!irel.is_empty(), "{} {mode}: the IFUNCs are resolved by IRELATIVE", tc.tag);
        assert!(
            irel.iter().all(|r| r.addend as u64 == resolver),
            "{} {mode}: every IRELATIVE calls resolve_f ({resolver:#x}): {irel:x?}",
            tc.tag
        );
        if let Some((code, stdout)) = tc.run(test, &exe, &[], true) {
            assert_eq!((code, stdout.trim()), (Some(0), "addend=0"), "{} {mode}", tc.tag);
        }
    }
}

#[test]
fn live_ifunc_pointer_plus_addend_aarch64() {
    let test = "live_ifunc_pointer_plus_addend_aarch64";
    let Some(tc) = Toolchain::host_aarch64(SUITE, test) else {
        return;
    };
    live_addend_scenario(&tc, test);
}

#[test]
fn live_ifunc_pointer_plus_addend_x86_64_qemu() {
    let test = "live_ifunc_pointer_plus_addend_x86_64_qemu";
    let Some(tc) = Toolchain::x86_64(SUITE, test) else {
        return;
    };
    live_addend_scenario(&tc, test);
}

// ============================================================
// 2. `.igot.plt` IRELATIVE relocations behind the JUMP_SLOTs
// ============================================================

/// `-shared` object: `entry` calls the imported `ext` and the hidden IFUNC `h`.
fn ifunc_and_import_obj(x86: bool) -> (ObjBuilder, u64) {
    let (mut o, text, resolver_off) = if x86 {
        let mut o = ObjBuilder::x86_64();
        // call ext ; call h ; ret ; ret
        let text = o.sec(".text", AX, 16, &[0xe8, 0, 0, 0, 0, 0xe8, 0, 0, 0, 0, 0xc3, 0xc3]);
        (o, text, 11u64)
    } else {
        let mut o = ObjBuilder::aarch64();
        let text = o.sec(".text", AX, 4, &a64(&[A64_BL, A64_BL, A64_RET, A64_RET]));
        (o, text, 12u64)
    };
    o.def("entry", STB_GLOBAL, STT_FUNC, text, 0, resolver_off);
    let h = o.def("h", STB_GLOBAL, STT_GNU_IFUNC, text, resolver_off, if x86 { 1 } else { 4 });
    o.set_visibility(h, STV_HIDDEN);
    let ext = o.undef("ext", STB_GLOBAL);
    if x86 {
        o.reloc(text, 1, ext, R_X86_64_PLT32, -4);
        o.reloc(text, 6, h, R_X86_64_PLT32, -4);
    } else {
        o.reloc(text, 0, ext, R_AARCH64_CALL26, 0);
        o.reloc(text, 4, h, R_AARCH64_CALL26, 0);
    }
    (o, resolver_off)
}

#[test]
fn igot_irelative_follows_the_jump_slots_in_rela_plt() {
    for x86 in [false, true] {
        for bind_now in [false, true] {
            let tag = format!("{} bind_now={bind_now}", if x86 { "x86_64" } else { "aarch64" });
            let (obj, resolver_off) = ifunc_and_import_obj(x86);
            let config = LinkerConfig {
                output_kind: OutputKind::SharedLib,
                soname: Some("librt.so".to_string()),
                bind_now,
                ..LinkerConfig::default()
            };
            let elf = link_elf("ifunc_import.o", &obj, &config);
            let resolver = elf.sec(".text").unwrap().addr + resolver_off;
            let igot = elf.sec(".igot.plt").expect(".igot.plt").addr;
            let ext_idx = elf.dynsym.iter().position(|s| s.name == "ext").expect("ext imported") as u32;

            let plt = elf.relas(".rela.plt");
            assert_eq!(plt.len(), 2, "{tag}: {plt:x?}");
            assert_eq!((plt[0].r_type, plt[0].sym), (jump_slot(x86), ext_idx), "{tag}");
            assert_eq!(
                plt[1],
                Rela { offset: igot, sym: 0, r_type: irelative(x86), addend: resolver as i64 },
                "{tag}: the .igot.plt IRELATIVE is the last .rela.plt entry"
            );
            assert!(
                elf.relas(".rela.dyn").iter().all(|r| r.r_type != irelative(x86)),
                "{tag}: no IRELATIVE runs before the JUMP_SLOTs are relocated"
            );
            // `DT_JMPREL` / `DT_PLTRELSZ` cover it, so `ld.so` applies it.
            let rela_plt = elf.sec(".rela.plt").unwrap();
            assert_eq!(dyn_tag(&elf, DT_JMPREL), Some(rela_plt.addr), "{tag}");
            assert_eq!(dyn_tag(&elf, DT_PLTRELSZ), Some(48), "{tag}");
            assert_eq!(rela_plt.size, 48, "{tag}");
        }
    }
}

/// A resolver that calls an imported function, with only call / `.got` references to the
/// IFUNC (a data-word `IRELATIVE` would run from `.rela.dyn` with GNU ld as well).
const RESOLVER_CALLS_PLT_C: &str = r#"
#include <stdio.h>
#include <sys/auxv.h>
typedef int (*fn_t)(int);
static int impl_a(int x) { return x + 100; }
static int impl_b(int x) { return x + 200; }
static fn_t resolve_f(void) { return getauxval(AT_PAGESZ) ? impl_b : impl_a; }
int f(int) __attribute__((ifunc("resolve_f")));
fn_t get(void) { return f; }
int main(void) { printf("%d %d\n", f(1), get() == f); return 0; }
"#;

fn live_resolver_scenario(tc: &Toolchain, test: &str) {
    let dir = tc.dir("resolver-plt");
    for (mode, pic_flag, pie) in [("nopic", "-fno-pic", false), ("pie", "-fPIE", true)] {
        let obj = tc.compile(&dir, &format!("resolver_{mode}"), RESOLVER_CALLS_PLT_C, &[pic_flag]);
        for (binding, extra) in [("lazy", &[][..]), ("now", &["-z", "now"][..])] {
            let what = format!("{} {mode}/{binding}", tc.tag);
            let exe = dir.join(format!("resolver-{mode}-{binding}"));
            let mut args = tc.glibc_link_args(pie, &[obj.as_path()], &dir, &exe);
            args.extend(extra.iter().map(|s| s.to_string()));
            gpucc_ld(&as_strs(&args));

            // The resolver's IRELATIVE comes after the JUMP_SLOT of the function it calls.
            let elf = Elf::parse(&fs::read(&exe).unwrap());
            let plt = elf.relas(".rela.plt");
            let getauxval = plt
                .iter()
                .position(|r| r.r_type == jump_slot(tc.x86) && elf.dynsym[r.sym as usize].name == "getauxval")
                .unwrap_or_else(|| panic!("{what}: getauxval is called through the PLT"));
            let irel = plt
                .iter()
                .position(|r| r.r_type == irelative(tc.x86))
                .unwrap_or_else(|| panic!("{what}: the .igot.plt IRELATIVE is in .rela.plt: {plt:x?}"));
            assert!(irel > getauxval, "{what}");
            assert_eq!(plt[irel].addend as u64, elf.sym("resolve_f").value, "{what}");
            assert!(elf.relas(".rela.dyn").iter().all(|r| r.r_type != irelative(tc.x86)), "{what}");

            if let Some((code, stdout)) = tc.run(test, &exe, &[], true) {
                assert_eq!((code, stdout.trim()), (Some(0), "201 1"), "{what}");
            }

            // GNU ld on the same object runs too: this is a differential, not a stricter rule.
            let Some(gnu_ld) = tc.gnu_ld.as_deref() else {
                eprintln!("[SKIP] {test}: no GNU ld for {}; skipping the differential", tc.tag);
                continue;
            };
            let ref_exe = dir.join(format!("ref-resolver-{mode}-{binding}"));
            let mut ref_args = tc.glibc_link_args(pie, &[obj.as_path()], &dir, &ref_exe);
            ref_args.extend(extra.iter().map(|s| s.to_string()));
            run_ok(gnu_ld, &as_strs(&ref_args));
            if let Some((code, stdout)) = tc.run(test, &ref_exe, &[], true) {
                assert_eq!((code, stdout.trim()), (Some(0), "201 1"), "{what}: GNU ld reference");
            }
        }
    }
}

#[test]
fn live_ifunc_resolver_calling_an_imported_function_aarch64_vs_gnu_ld() {
    let test = "live_ifunc_resolver_calling_an_imported_function_aarch64_vs_gnu_ld";
    let Some(tc) = Toolchain::host_aarch64(SUITE, test) else {
        return;
    };
    live_resolver_scenario(&tc, test);
}

#[test]
fn live_ifunc_resolver_calling_an_imported_function_x86_64_qemu_vs_gnu_ld() {
    let test = "live_ifunc_resolver_calling_an_imported_function_x86_64_qemu_vs_gnu_ld";
    let Some(tc) = Toolchain::x86_64(SUITE, test) else {
        return;
    };
    live_resolver_scenario(&tc, test);
}

// ============================================================
// 3. `_end` behind the large data
// ============================================================

/// x86-64 static object with a small `.data` / `.bss` and the chosen large sections;
/// `.data` holds `&_end` and `&end`.
fn end_symbol_obj(lrodata: bool, ldata: bool, lbss: bool, fatbin: bool) -> ObjBuilder {
    let mut o = ObjBuilder::x86_64();
    let text = o.sec(".text", AX, 16, &[0xc3]);
    let data = o.sec(".data", WA, 8, &[0u8; 16]);
    let bss = o.nobits(".bss", WA, 16, 0x100);
    o.def("_start", STB_GLOBAL, STT_FUNC, text, 0, 1);
    o.def("small_data", STB_GLOBAL, STT_OBJECT, data, 0, 16);
    o.def("small_bss", STB_GLOBAL, STT_OBJECT, bss, 0, 0x100);
    if lrodata {
        o.sec(".lrodata", SHF_ALLOC | LARGE, 32, b"LARGE-READ-ONLY!");
    }
    if ldata {
        o.sec(".ldata", WA | LARGE, 32, &[0x7e; 48]);
    }
    if lbss {
        o.nobits(".lbss", WA | LARGE, 32, 0x3000);
    }
    if fatbin {
        o.sec(".nv_fatbin", SHF_ALLOC, 8, &[0xfa; 32]);
    }
    let end1 = o.undef("_end", STB_GLOBAL);
    let end2 = o.undef("end", STB_GLOBAL);
    o.reloc(data, 0, end1, R_X86_64_64, 0);
    o.reloc(data, 8, end2, R_X86_64_64, 0);
    o
}

fn sec_end(elf: &Elf, name: &str) -> u64 {
    let sec = elf.sec(name).unwrap_or_else(|| panic!("{name} in the output"));
    sec.addr + sec.size
}

#[test]
fn end_symbol_lies_behind_the_large_data() {
    let check = |what: &str, elf: &Elf, want: u64| {
        assert_eq!(elf.sym("_end").value, want, "{what}: _end");
        assert_eq!(elf.sym("end").value, want, "{what}: end");
        let data = elf.sym("small_data").value;
        assert_eq!((elf.u64_at(data), elf.u64_at(data + 8)), (want, want), "{what}: &_end, &end");
        // The small-data bounds are untouched.
        assert!(elf.sym("small_bss").value + 0x100 <= want, "{what}");
    };
    let fatbin_cfg = LinkerConfig {
        fatbin_after_bss: true,
        ..LinkerConfig::default()
    };

    // `.lbss` alone (the common medium-model case: one big zero-initialized array).
    let elf = link_elf("end_lbss.o", &end_symbol_obj(false, false, true, false), &LinkerConfig::default());
    let image_end = sec_end(&elf, ".lbss");
    check(".lbss", &elf, image_end);
    let last_load = elf.phdrs.iter().filter(|p| p.p_type == PT_LOAD).next_back().unwrap();
    assert_eq!(last_load.vaddr + last_load.memsz, image_end, "_end is the end of the image");
    assert!(image_end > sec_end(&elf, ".bss"));

    // `.ldata` + `.lbss` + `.lrodata`, with and without a post-`.bss` fatbin in between.
    for (what, cfg, fatbin) in [("all", LinkerConfig::default(), false), ("all+fatbin", fatbin_cfg.clone(), true)] {
        let elf = link_elf("end_all.o", &end_symbol_obj(true, true, true, fatbin), &cfg);
        let want = sec_end(&elf, ".lbss").max(sec_end(&elf, ".ldata"));
        check(what, &elf, want);
        assert!(want > sec_end(&elf, ".lrodata"));
        for writable_large in [".ldata", ".lbss"] {
            assert!(sec_end(&elf, writable_large) <= want, "{what}: {writable_large} below _end");
        }
    }

    // Read-only large data alone: `_end` is its end.
    let elf = link_elf("end_lrodata.o", &end_symbol_obj(true, false, false, false), &LinkerConfig::default());
    check(".lrodata", &elf, sec_end(&elf, ".lrodata"));

    // No large data: `_end` still ends `.bss`, whether or not a fatbin follows it.
    for (what, cfg, fatbin) in [("small", LinkerConfig::default(), false), ("small+fatbin", fatbin_cfg, true)] {
        let elf = link_elf("end_small.o", &end_symbol_obj(false, false, false, fatbin), &cfg);
        check(what, &elf, sec_end(&elf, ".bss"));
    }
}

const END_C: &str = r#"
#include <stdio.h>
char big_bss[1 << 20];
int big_data[4096] = { 1, 2, 3 };
int small_bss[4];
extern char _end[], end[], _edata[], __bss_start[];
int main(void) {
    big_bss[5] = 1; small_bss[1] = 2;
    printf("end_after_lbss=%d end_after_ldata=%d end_eq=%d edata=%d bss_start=%d\n",
           (char *)_end >= big_bss + sizeof big_bss,
           (char *)_end >= (char *)big_data + sizeof big_data,
           _end == end,
           (char *)_edata <= (char *)small_bss,
           (char *)__bss_start <= (char *)small_bss);
    return 0;
}
"#;

#[test]
fn live_end_symbol_with_medium_model_large_data_x86_64_qemu_vs_gnu_ld() {
    let test = "live_end_symbol_with_medium_model_large_data_x86_64_qemu_vs_gnu_ld";
    let Some(tc) = Toolchain::x86_64(SUITE, test) else {
        return;
    };
    let dir = tc.dir("end");
    let expect = "end_after_lbss=1 end_after_ldata=1 end_eq=1 edata=1 bss_start=1";
    for (mode, pic_flag, pie) in [("nopic", "-fno-pic", false), ("pie", "-fPIE", true)] {
        let obj = tc.compile(
            &dir,
            &format!("end_{mode}"),
            END_C,
            &["-mcmodel=medium", "-mlarge-data-threshold=32", pic_flag],
        );
        let sections = Elf::parse(&fs::read(&obj).unwrap());
        assert!(
            sections.secs.iter().any(|sec| sec.name.starts_with(".lbss") && sec.flags & LARGE != 0),
            "the compiler produced a large .lbss"
        );

        let exe = dir.join(format!("end-{mode}"));
        gpucc_ld(&as_strs(&tc.glibc_link_args(pie, &[obj.as_path()], &dir, &exe)));
        if let Some((code, stdout)) = tc.run(test, &exe, &[], true) {
            assert_eq!((code, stdout.trim()), (Some(0), expect), "{mode}");
        }

        let Some(gnu_ld) = tc.gnu_ld.as_deref() else {
            eprintln!("[SKIP] {test}: no x86-64 GNU ld; skipping the differential");
            continue;
        };
        let ref_exe = dir.join(format!("ref-end-{mode}"));
        run_ok(gnu_ld, &as_strs(&tc.glibc_link_args(pie, &[obj.as_path()], &dir, &ref_exe)));
        if let Some((code, stdout)) = tc.run(test, &ref_exe, &[], true) {
            assert_eq!((code, stdout.trim()), (Some(0), expect), "{mode}: GNU ld reference");
        }
    }
}
