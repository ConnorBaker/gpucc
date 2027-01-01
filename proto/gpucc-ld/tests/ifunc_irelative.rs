//! `STT_GNU_IFUNC` + `R_AARCH64_IRELATIVE` / `R_X86_64_IRELATIVE`.
//!
//! 1. Synthetic objects (no host tools; run in the pure sandbox): static `ET_EXEC` layout
//!    (`.iplt`, `.igot.plt`, `.rela.iplt`, hidden `__rela_iplt_start` / `__rela_iplt_end`,
//!    `EI_OSABI = ELFOSABI_GNU`), canonical vs. call-only IFUNCs, `-pie` / `-shared`
//!    (`IRELATIVE` after `RELATIVE`; a preemptible exported IFUNC stays `STT_GNU_IFUNC` in
//!    `.dynsym`), `--gc-sections` keeping resolvers and `--icf` never folding IFUNCs.
//! 2. Live programs built by `gcc` from `__attribute__((ifunc("resolver")))` sources: direct
//!    calls, `&f` in code, static function-pointer tables, `dlopen`. Linked by `gpucc-ld` and by
//!    GNU `ld`, compared through `readelf -SW -lW -rW -d -sW`, and executed: natively on ARM64
//!    and under `qemu-x86_64` for x86-64 (cross compiler: `GPUCC_X86_64_CC`, or the nix store).
//!
//! Every tool-dependent step prints `[SKIP]` and returns when its tool is missing.

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use common::elfkit::*;
use gpucc_ld::elf::*;
use gpucc_ld::{link_raw_inputs, IcfMode, LinkOutput, LinkerConfig, OutputKind, RawInput};

const SUITE: &str = "gpucc-ld-ifunc-test";

const A64_BL: u32 = 0x9400_0000;
const A64_RET: u32 = 0xd65f_03c0;
const A64_NOP: u32 = 0xd503_201f;

fn a64(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn link_one(name: &str, obj: &ObjBuilder, config: &LinkerConfig) -> LinkOutput {
    link_raw_inputs(
        &[RawInput {
            name: name.to_string(),
            bytes: obj.build(),
        }],
        config,
    )
    .unwrap_or_else(|e| panic!("link {name}: {e}"))
}

fn irelative_type(machine_is_x86: bool) -> u32 {
    if machine_is_x86 {
        R_X86_64_IRELATIVE
    } else {
        R_AARCH64_IRELATIVE
    }
}

/// The `.igot.plt` slot VMA `.iplt` stub `idx` jumps through, decoded from its instructions.
fn iplt_stub_slot(elf: &Elf, x86: bool, idx: u64) -> u64 {
    let iplt = elf.sec(".iplt").expect(".iplt");
    let stub = iplt.addr + idx * 16;
    if x86 {
        let off = elf.file_off(stub);
        assert_eq!(&elf.bytes[off..off + 2], &[0xff, 0x25], "jmp *disp32(%rip)");
        let disp = rd32(&elf.bytes, off + 2) as i32 as i64;
        (stub as i64 + 6 + disp) as u64
    } else {
        let (adrp, ldr) = (elf.u32_at(stub), elf.u32_at(stub + 4));
        assert_eq!(adrp & 0x9f00_001f, 0x9000_0010, "adrp x16");
        assert_eq!(ldr & 0xffc0_03ff, 0xf940_0211, "ldr x17, [x16, #imm]");
        assert_eq!(elf.u32_at(stub + 12), 0xd61f_0220, "br x17");
        let imm = ((((adrp >> 5) & 0x7_ffff) << 2) | ((adrp >> 29) & 3)) as i64;
        let imm = (imm << 43) >> 43; // sign-extend 21 bits
        let page = ((stub & !0xfff) as i64 + (imm << 12)) as u64;
        page + (((ldr >> 10) & 0xfff) as u64) * 8
    }
}

/// Assertions every static `ET_EXEC` with `n` IFUNC entries must satisfy; returns the resolver
/// addresses (the `IRELATIVE` addends) in `.rela.iplt` order.
fn check_static_ifunc_tables(elf: &Elf, x86: bool, n: u64) -> Vec<u64> {
    assert_eq!(elf.osabi(), ELFOSABI_GNU, "EI_OSABI");
    let iplt = elf.sec(".iplt").expect(".iplt");
    let igot = elf.sec(".igot.plt").expect(".igot.plt");
    let rela = elf.sec(".rela.iplt").expect(".rela.iplt");
    assert_eq!(iplt.size, 16 * n);
    assert_eq!(iplt.flags, SHF_ALLOC | SHF_EXECINSTR);
    assert_eq!(igot.size, 8 * n);
    assert_eq!(igot.flags, SHF_ALLOC | SHF_WRITE);
    assert_eq!(rela.sh_type, SHT_RELA);
    assert_eq!(rela.size, 24 * n);
    assert_eq!(rela.flags, SHF_ALLOC | SHF_INFO_LINK);
    assert_eq!(rela.info as usize, elf.sec_index(".igot.plt").unwrap(), "sh_info");
    assert_eq!(elf.load_of(rela.addr).flags & PF_W, 0, ".rela.iplt is read-only");

    // (Like GNU ld's `PROVIDE_HIDDEN`, the bounds exist only when something references them.)
    if let (Some(start), Some(end)) = (elf.try_sym("__rela_iplt_start"), elf.try_sym("__rela_iplt_end")) {
        assert_eq!((start.value, end.value), (rela.addr, rela.addr + rela.size));
        for sym in [start, end] {
            assert_eq!(sym.bind(), STB_LOCAL, "{} binding", sym.name);
            assert_eq!(sym.other & 3, STV_HIDDEN, "{} visibility", sym.name);
        }
    }

    let relas = elf.relas(".rela.iplt");
    assert_eq!(relas.len() as u64, n);
    for (i, r) in relas.iter().enumerate() {
        let slot = igot.addr + 8 * i as u64;
        assert_eq!(r.offset, slot);
        assert_eq!((r.r_type, r.sym), (irelative_type(x86), 0));
        assert_eq!(elf.u64_at(slot), r.addend as u64, "slot preset to the resolver");
        assert_eq!(iplt_stub_slot(elf, x86, i as u64), slot, "stub {i} reads slot {i}");
    }
    relas.iter().map(|r| r.addend as u64).collect()
}

// ============================================================
// 1. Synthetic objects
// ============================================================

/// AArch64: `_start` calls `f` and `g`; `.data` holds `&f`. `f` and `g` are IFUNCs whose
/// resolvers are the one-instruction functions at `.text+8` / `.text+12`.
fn a64_static_obj() -> ObjBuilder {
    let mut o = ObjBuilder::aarch64();
    let text = o.sec(
        ".text",
        SHF_ALLOC | SHF_EXECINSTR,
        4,
        &a64(&[A64_BL, A64_BL, A64_RET, A64_RET]),
    );
    let data = o.sec(".data", SHF_ALLOC | SHF_WRITE, 8, &[0u8; 24]);
    o.def("_start", STB_GLOBAL, STT_FUNC, text, 0, 8);
    o.def("resolve_f", STB_LOCAL, STT_FUNC, text, 8, 4);
    o.def("resolve_g", STB_LOCAL, STT_FUNC, text, 12, 4);
    let f = o.def("f", STB_GLOBAL, STT_GNU_IFUNC, text, 8, 4);
    let g = o.def("g", STB_GLOBAL, STT_GNU_IFUNC, text, 12, 4);
    o.def("fptr", STB_GLOBAL, STT_OBJECT, data, 0, 8);
    o.def("bounds", STB_GLOBAL, STT_OBJECT, data, 8, 16);
    // The table bounds a static libc walks at startup.
    let start = o.undef("__rela_iplt_start", STB_GLOBAL);
    let end = o.undef("__rela_iplt_end", STB_GLOBAL);
    o.set_visibility(start, STV_HIDDEN);
    o.set_visibility(end, STV_HIDDEN);
    o.reloc(text, 0, f, R_AARCH64_CALL26, 0);
    o.reloc(text, 4, g, R_AARCH64_CALL26, 0);
    o.reloc(data, 0, f, R_AARCH64_ABS64, 0);
    o.reloc(data, 8, start, R_AARCH64_ABS64, 0);
    o.reloc(data, 16, end, R_AARCH64_ABS64, 0);
    o
}

fn a64_bl_target(elf: &Elf, pc: u64) -> u64 {
    let insn = elf.u32_at(pc);
    assert_eq!(insn & 0xfc00_0000, A64_BL);
    let imm = ((insn & 0x03ff_ffff) as i64) << 38 >> 38;
    (pc as i64 + imm * 4) as u64
}

#[test]
fn synthetic_static_aarch64_iplt_igot_rela_iplt() {
    let out = link_one("ifunc.o", &a64_static_obj(), &LinkerConfig::default());
    let elf = Elf::parse(&out.bytes);
    let resolvers = check_static_ifunc_tables(&elf, false, 2);

    let text = elf.sec(".text").unwrap().addr;
    let iplt = elf.sec(".iplt").unwrap().addr;
    assert_eq!(resolvers, vec![text + 8, text + 12]);
    assert_eq!(elf.sym("resolve_f").value, text + 8);
    // `__rela_iplt_start` / `__rela_iplt_end` bracket `.rela.iplt`, as symbols and as data.
    let rela = elf.sec(".rela.iplt").unwrap();
    let bounds = elf.sym("bounds").value;
    assert_eq!(elf.sym("__rela_iplt_start").value, rela.addr);
    assert_eq!(elf.u64_at(bounds), rela.addr);
    assert_eq!(elf.u64_at(bounds + 8), rela.addr + rela.size);

    // Calls go to the stubs.
    assert_eq!(a64_bl_target(&elf, text), iplt);
    assert_eq!(a64_bl_target(&elf, text + 4), iplt + 16);

    // `&f` in data (non-PIC): the stub is the canonical address, and `f` a plain function
    // located there.
    assert_eq!(elf.u64_at(elf.sym("fptr").value), iplt);
    let f = elf.sym("f");
    assert_eq!((f.st_type(), f.value, f.size), (STT_FUNC, iplt, 0));
    assert_eq!(f.shndx as usize, elf.sec_index(".iplt").unwrap());
    // `g` is only called: it stays an IFUNC naming its resolver.
    let g = elf.sym("g");
    assert_eq!((g.st_type(), g.value), (STT_GNU_IFUNC, text + 12));
}

#[test]
fn synthetic_static_x86_64_iplt_igot_rela_iplt() {
    // `_start`: call f; call g; ret.  resolvers: two `ret`s.
    let mut o = ObjBuilder::x86_64();
    let mut code = vec![0xe8, 0, 0, 0, 0, 0xe8, 0, 0, 0, 0, 0xc3, 0xc3, 0xc3];
    code.extend_from_slice(&[0x48, 0x8d, 0x05, 0, 0, 0, 0, 0xc3]); // lea g(%rip), %rax; ret
    let text = o.sec(".text", SHF_ALLOC | SHF_EXECINSTR, 1, &code);
    let data = o.sec(".data", SHF_ALLOC | SHF_WRITE, 8, &[0u8; 8]);
    o.def("_start", STB_GLOBAL, STT_FUNC, text, 0, 11);
    let f = o.def("f", STB_GLOBAL, STT_GNU_IFUNC, text, 11, 1);
    let g = o.def("g", STB_GLOBAL, STT_GNU_IFUNC, text, 12, 1);
    o.def("addr_of_g", STB_GLOBAL, STT_FUNC, text, 13, 8);
    o.def("fptr", STB_GLOBAL, STT_OBJECT, data, 0, 8);
    o.reloc(text, 1, f, R_X86_64_PLT32, -4);
    o.reloc(text, 6, g, R_X86_64_PLT32, -4);
    o.reloc(text, 16, g, R_X86_64_PC32, -4);
    o.reloc(data, 0, f, R_X86_64_64, 0);

    let out = link_one("ifunc.o", &o, &LinkerConfig::default());
    let elf = Elf::parse(&out.bytes);
    let resolvers = check_static_ifunc_tables(&elf, true, 2);
    let text_vma = elf.sec(".text").unwrap().addr;
    let iplt = elf.sec(".iplt").unwrap().addr;
    assert_eq!(resolvers, vec![text_vma + 11, text_vma + 12]);

    let call_target = |pc: u64| -> u64 {
        let disp = elf.u32_at(pc + 1) as i32 as i64;
        (pc as i64 + 5 + disp) as u64
    };
    assert_eq!(call_target(text_vma), iplt);
    assert_eq!(call_target(text_vma + 5), iplt + 16);
    // `lea g(%rip)` takes the address directly: `g` becomes canonical too.
    let lea_disp = elf.u32_at(text_vma + 16) as i32 as i64;
    assert_eq!((text_vma as i64 + 20 + lea_disp) as u64, iplt + 16);
    assert_eq!(elf.u64_at(elf.sym("fptr").value), iplt);
    for (name, stub) in [("f", iplt), ("g", iplt + 16)] {
        let sym = elf.sym(name);
        assert_eq!((sym.st_type(), sym.value), (STT_FUNC, stub), "{name}");
    }
}

#[test]
fn synthetic_no_ifunc_keeps_sysv_osabi_and_empty_iplt_bounds() {
    let mut o = ObjBuilder::aarch64();
    let text = o.sec(".text", SHF_ALLOC | SHF_EXECINSTR, 4, &a64(&[A64_RET]));
    let data = o.sec(".data", SHF_ALLOC | SHF_WRITE, 8, &[0u8; 16]);
    o.def("_start", STB_GLOBAL, STT_FUNC, text, 0, 4);
    let start = o.undef("__rela_iplt_start", STB_GLOBAL);
    let end = o.undef("__rela_iplt_end", STB_GLOBAL);
    o.reloc(data, 0, start, R_AARCH64_ABS64, 0);
    o.reloc(data, 8, end, R_AARCH64_ABS64, 0);
    let out = link_one("plain.o", &o, &LinkerConfig::default());
    let elf = Elf::parse(&out.bytes);
    assert_eq!(elf.osabi(), ELFOSABI_NONE);
    assert!(elf.sec(".iplt").is_none() && elf.sec(".rela.iplt").is_none());
    let data_vma = elf.sec(".data").unwrap().addr;
    assert_eq!(elf.u64_at(data_vma), elf.u64_at(data_vma + 8), "empty IRELATIVE range");
}

/// `-shared` / `-pie` object: exported IFUNC `f`, hidden IFUNC `h`; code calls both; data
/// holds `&f`, `&h` and a pointer to itself.
fn a64_pic_obj() -> ObjBuilder {
    let mut o = ObjBuilder::aarch64();
    let text = o.sec(
        ".text",
        SHF_ALLOC | SHF_EXECINSTR,
        4,
        &a64(&[A64_BL, A64_BL, A64_RET, A64_RET, A64_RET]),
    );
    let data = o.sec(".data", SHF_ALLOC | SHF_WRITE, 8, &[0u8; 24]);
    o.def("entry", STB_GLOBAL, STT_FUNC, text, 0, 12);
    let f = o.def("f", STB_GLOBAL, STT_GNU_IFUNC, text, 12, 4);
    let h = o.def("h", STB_GLOBAL, STT_GNU_IFUNC, text, 16, 4);
    o.set_visibility(h, STV_HIDDEN);
    o.def("table", STB_GLOBAL, STT_OBJECT, data, 0, 24);
    let self_ptr = o.def("self_ptr", STB_LOCAL, STT_OBJECT, data, 16, 8);
    o.reloc(text, 0, f, R_AARCH64_CALL26, 0);
    o.reloc(text, 4, h, R_AARCH64_CALL26, 0);
    o.reloc(data, 0, f, R_AARCH64_ABS64, 0);
    o.reloc(data, 8, h, R_AARCH64_ABS64, 0);
    o.reloc(data, 16, self_ptr, R_AARCH64_ABS64, 0);
    o
}

/// `RELATIVE` relocations lead `.rela.dyn` (`DT_RELACOUNT` of them) and `IRELATIVE` end it;
/// in `.rela.plt` (which holds the `.igot.plt` ones whenever the output has a PLT, as with
/// GNU ld) they follow every `JUMP_SLOT`. Returns `(RELATIVE count, total IRELATIVE count)`.
fn check_irelative_after_relative(elf: &Elf, x86: bool) -> (usize, usize) {
    let relative = if x86 { R_X86_64_RELATIVE } else { R_AARCH64_RELATIVE };
    let relas = elf.relas(".rela.dyn");
    let n_relative = relas.iter().filter(|r| r.r_type == relative).count();
    let n_irel = relas.iter().filter(|r| r.r_type == irelative_type(x86)).count();
    assert!(
        relas[..n_relative].iter().all(|r| r.r_type == relative),
        "RELATIVE relocations come first"
    );
    assert!(
        relas[relas.len() - n_irel..].iter().all(|r| r.r_type == irelative_type(x86)),
        "IRELATIVE relocations come last"
    );
    let relacount = elf.dynamic().iter().find(|&&(t, _)| t == DT_RELACOUNT).map(|&(_, v)| v);
    assert_eq!(relacount.unwrap_or(0) as usize, n_relative, "DT_RELACOUNT");

    let plt = elf.relas(".rela.plt");
    let n_plt_irel = plt.iter().filter(|r| r.r_type == irelative_type(x86)).count();
    assert!(
        plt[plt.len() - n_plt_irel..].iter().all(|r| r.r_type == irelative_type(x86)),
        "IRELATIVE relocations end .rela.plt, behind every JUMP_SLOT"
    );
    if let Some(igot) = elf.sec(".igot.plt") {
        // Every `.igot.plt` slot has exactly one IRELATIVE, all in one of the two sections.
        let on_igot = |r: &&Rela| r.r_type == irelative_type(x86) && r.offset >= igot.addr && r.offset < igot.addr + igot.size;
        let (in_dyn, in_plt) = (relas.iter().filter(on_igot).count(), plt.iter().filter(on_igot).count());
        assert_eq!((in_dyn + in_plt) as u64, igot.size / 8, "one IRELATIVE per .igot.plt slot");
        assert!(in_dyn == 0 || in_plt == 0, ".igot.plt IRELATIVEs are not split");
        assert_eq!(in_plt == 0, plt.len() == n_plt_irel, "with JUMP_SLOTs they live in .rela.plt");
        let pltrelsz = elf.dynamic().iter().find(|&&(t, _)| t == 2).map(|&(_, v)| v);
        assert_eq!(pltrelsz.unwrap_or(0) as usize, plt.len() * 24, "DT_PLTRELSZ covers them");
    }
    (n_relative, n_irel + n_plt_irel)
}

#[test]
fn synthetic_shared_preemptible_ifunc_stays_ifunc_in_dynsym() {
    let config = LinkerConfig {
        output_kind: OutputKind::SharedLib,
        soname: Some("libif.so".to_string()),
        ..LinkerConfig::default()
    };
    let out = link_one("ifunc_pic.o", &a64_pic_obj(), &config);
    let elf = Elf::parse(&out.bytes);
    assert_eq!(elf.osabi(), ELFOSABI_GNU);

    // The interposable `f`: still an IFUNC for `ld.so` to resolve, reached through the
    // regular PLT / a symbolic data relocation.
    let f = elf.try_dynsym("f").expect("f exported");
    let text = elf.sec(".text").unwrap().addr;
    assert_eq!((f.st_type(), f.bind(), f.value), (STT_GNU_IFUNC, STB_GLOBAL, text + 12));
    assert!(elf.try_dynsym("h").is_none(), "hidden IFUNC is not exported");
    let f_idx = elf.dynsym.iter().position(|s| s.name == "f").unwrap() as u32;
    let plt = elf.relas(".rela.plt");
    assert_eq!(plt.len(), 2, "JUMP_SLOT f, then the .igot.plt IRELATIVE of h");
    assert_eq!((plt[0].r_type, plt[0].sym), (R_AARCH64_JUMP_SLOT, f_idx));
    let table = elf.sym("table").value;
    let dynrel = elf.relas(".rela.dyn");
    assert!(dynrel.contains(&Rela { offset: table, sym: f_idx, r_type: R_AARCH64_ABS64, addend: 0 }));

    // The hidden `h`: one `.iplt` stub, its `.igot.plt` slot and the data word, all IRELATIVE.
    assert_eq!(elf.sec(".iplt").unwrap().size, 16);
    assert!(elf.sec(".rela.iplt").is_none(), "ld.so applies IRELATIVE from .rela.plt / .rela.dyn");
    let igot = elf.sec(".igot.plt").unwrap().addr;
    let (n_relative, n_irel) = check_irelative_after_relative(&elf, false);
    assert_eq!((n_relative, n_irel), (1, 2));
    // The slot's IRELATIVE follows the JUMP_SLOT in `.rela.plt` (a resolver may call through
    // the PLT); the data word's ends `.rela.dyn`.
    assert_eq!(plt[1], Rela { offset: igot, sym: 0, r_type: R_AARCH64_IRELATIVE, addend: (text + 16) as i64 });
    let irel: Vec<&Rela> = dynrel.iter().filter(|r| r.r_type == R_AARCH64_IRELATIVE).collect();
    assert_eq!(irel.len(), 1);
    assert_eq!((irel[0].offset, irel[0].addend as u64), (table + 8, text + 16));
    assert_eq!(a64_bl_target(&elf, text + 4), elf.sec(".iplt").unwrap().addr);
    let h = elf.sym("h");
    assert_eq!((h.st_type(), h.value), (STT_GNU_IFUNC, text + 16));
    // RELRO covers `.igot.plt`: it is final once the resolvers ran.
    let relro = elf.phdrs.iter().find(|p| p.p_type == PT_GNU_RELRO).expect("PT_GNU_RELRO");
    assert!(igot >= relro.vaddr && igot + 8 <= relro.vaddr + relro.memsz);
}

#[test]
fn synthetic_pie_ifuncs_are_local_and_irelative_comes_last() {
    let config = LinkerConfig {
        output_kind: OutputKind::PieExec,
        entry_symbol: "entry".to_string(),
        ..LinkerConfig::default()
    };
    let out = link_one("ifunc_pic.o", &a64_pic_obj(), &config);
    let elf = Elf::parse(&out.bytes);
    assert_eq!(elf.osabi(), ELFOSABI_GNU);
    // Nothing is interposable in an executable: both IFUNCs get stubs, no PLT import.
    assert_eq!(elf.sec(".iplt").unwrap().size, 32);
    assert!(elf.relas(".rela.plt").is_empty());
    let (n_relative, n_irel) = check_irelative_after_relative(&elf, false);
    assert_eq!((n_relative, n_irel), (1, 4), "2 .igot.plt slots + 2 data words");
}

#[test]
fn synthetic_shared_rejects_direct_address_of_preemptible_ifunc() {
    let mut o = ObjBuilder::aarch64();
    // adrp x0, f ; add x0, x0, :lo12:f ; ret ; resolver
    let text = o.sec(
        ".text",
        SHF_ALLOC | SHF_EXECINSTR,
        4,
        &a64(&[0x9000_0000, 0x9100_0000, A64_RET, A64_RET]),
    );
    o.def("get_f", STB_GLOBAL, STT_FUNC, text, 0, 12);
    let f = o.def("f", STB_GLOBAL, STT_GNU_IFUNC, text, 12, 4);
    o.reloc(text, 0, f, R_AARCH64_ADR_PREL_PG_HI21, 0);
    o.reloc(text, 4, f, R_AARCH64_ADD_ABS_LO12_NC, 0);
    let config = LinkerConfig {
        output_kind: OutputKind::SharedLib,
        ..LinkerConfig::default()
    };
    let err = link_raw_inputs(
        &[RawInput {
            name: "direct.o".to_string(),
            bytes: o.build(),
        }],
        &config,
    )
    .expect_err("a direct address of an interposable IFUNC must not link silently");
    assert!(err.to_string().contains("STT_GNU_IFUNC"), "{err}");

    // The same object is fine once `f` cannot be interposed (`-Bsymbolic`): canonical stub.
    let symbolic = LinkerConfig {
        symbolic: gpucc_ld::SymbolicMode::All,
        ..config
    };
    let out = link_one("direct.o", &o, &symbolic);
    let elf = Elf::parse(&out.bytes);
    let f = elf.try_dynsym("f").expect("f exported");
    assert_eq!((f.st_type(), f.value), (STT_FUNC, elf.sec(".iplt").unwrap().addr));
}

/// Four functions in their own sections: two byte-identical IFUNC resolvers and two
/// byte-identical plain functions, plus an unreferenced one. `_start` calls all but `dead`.
fn a64_gc_icf_obj() -> ObjBuilder {
    let mut o = ObjBuilder::aarch64();
    let ax = SHF_ALLOC | SHF_EXECINSTR;
    let text = o.sec(".text", ax, 4, &a64(&[A64_BL, A64_BL, A64_BL, A64_BL, A64_RET]));
    let ra = o.sec(".text.resolve_a", ax, 4, &a64(&[A64_NOP, A64_RET]));
    let rb = o.sec(".text.resolve_b", ax, 4, &a64(&[A64_NOP, A64_RET]));
    let d1 = o.sec(".text.dup1", ax, 4, &a64(&[A64_NOP, A64_NOP, A64_RET]));
    let d2 = o.sec(".text.dup2", ax, 4, &a64(&[A64_NOP, A64_NOP, A64_RET]));
    let dead = o.sec(".text.dead", ax, 4, &a64(&[A64_RET]));
    o.def("_start", STB_GLOBAL, STT_FUNC, text, 0, 20);
    o.def("resolve_a", STB_LOCAL, STT_FUNC, ra, 0, 8);
    o.def("resolve_b", STB_LOCAL, STT_FUNC, rb, 0, 8);
    let ia = o.def("ia", STB_GLOBAL, STT_GNU_IFUNC, ra, 0, 8);
    let ib = o.def("ib", STB_GLOBAL, STT_GNU_IFUNC, rb, 0, 8);
    let dup1 = o.def("dup1", STB_GLOBAL, STT_FUNC, d1, 0, 12);
    let dup2 = o.def("dup2", STB_GLOBAL, STT_FUNC, d2, 0, 12);
    o.def("dead", STB_GLOBAL, STT_FUNC, dead, 0, 4);
    for (i, sym) in [ia, ib, dup1, dup2].into_iter().enumerate() {
        o.reloc(text, 4 * i as u64, sym, R_AARCH64_CALL26, 0);
    }
    o
}

#[test]
fn synthetic_gc_sections_keeps_resolvers_and_icf_never_folds_ifuncs() {
    let config = LinkerConfig {
        gc_sections: true,
        icf: IcfMode::All,
        ..LinkerConfig::default()
    };
    let out = link_one("gc_icf.o", &a64_gc_icf_obj(), &config);
    let elf = Elf::parse(&out.bytes);

    // ICF ran (the plain duplicates share one address) but the two IFUNCs, although their
    // resolver sections are byte-identical, keep separate resolvers, stubs and slots.
    assert!(out.stats.icf_folded_sections >= 1, "{:?}", out.stats);
    assert_eq!(elf.sym("dup1").value, elf.sym("dup2").value);
    let resolvers = check_static_ifunc_tables(&elf, false, 2);
    let (ra, rb) = (elf.sym("resolve_a").value, elf.sym("resolve_b").value);
    assert_ne!(ra, rb, "IFUNC-defining sections are never folded");
    assert_eq!(resolvers, vec![ra, rb]);

    // `--gc-sections`: a resolver is reachable only through its IFUNC symbol, yet it (and its
    // code) stays; the unreferenced function goes.
    assert!(out.stats.gc_dead_sections_removed >= 1, "{:?}", out.stats);
    assert!(elf.try_sym("dead").is_none());
    for r in resolvers {
        assert_eq!((elf.u32_at(r), elf.u32_at(r + 4)), (A64_NOP, A64_RET));
    }
}

#[test]
fn synthetic_local_ifunc_gets_its_own_stub() {
    // A `static` IFUNC (`STB_LOCAL`) called and address-taken through a `.got` load.
    let mut o = ObjBuilder::aarch64();
    // bl s ; adrp x0, :got:s ; ldr x0, [x0, :got_lo12:s] ; ret ; resolver: ret
    let text = o.sec(
        ".text",
        SHF_ALLOC | SHF_EXECINSTR,
        4,
        &a64(&[A64_BL, 0x9000_0000, 0xf940_0000, A64_RET, A64_RET]),
    );
    o.def("_start", STB_GLOBAL, STT_FUNC, text, 0, 16);
    let sym = o.def("s", STB_LOCAL, STT_GNU_IFUNC, text, 16, 4);
    o.reloc(text, 0, sym, R_AARCH64_CALL26, 0);
    o.reloc(text, 4, sym, R_AARCH64_ADR_GOT_PAGE, 0);
    o.reloc(text, 8, sym, R_AARCH64_LD64_GOT_LO12_NC, 0);
    let out = link_one("local.o", &o, &LinkerConfig::default());
    let elf = Elf::parse(&out.bytes);
    let resolvers = check_static_ifunc_tables(&elf, false, 1);
    let text_vma = elf.sec(".text").unwrap().addr;
    assert_eq!(resolvers, vec![text_vma + 16]);
    assert_eq!(a64_bl_target(&elf, text_vma), elf.sec(".iplt").unwrap().addr);

    // The `.got` load reads the `.igot.plt` slot itself (the resolved address): no `.got`.
    assert!(elf.sec(".got").is_none());
    let igot = elf.sec(".igot.plt").unwrap().addr;
    let (adrp, ldr) = (elf.u32_at(text_vma + 4), elf.u32_at(text_vma + 8));
    let imm = ((((adrp >> 5) & 0x7_ffff) << 2) | ((adrp >> 29) & 3)) as i64;
    let page = (((text_vma + 4) & !0xfff) as i64 + (((imm << 43) >> 43) << 12)) as u64;
    assert_eq!(page + (((ldr >> 10) & 0xfff) as u64) * 8, igot);
    let s_sym = elf.sym("s");
    assert_eq!((s_sym.st_type(), s_sym.bind(), s_sym.value), (STT_GNU_IFUNC, STB_LOCAL, text_vma + 16));
}

// ============================================================
// 2. Live programs (gcc `__attribute__((ifunc))`), differential against GNU ld
// ============================================================

const LIB_C: &str = r#"
typedef int (*fn_t)(int);
static int impl_a(int x) { return x + 100; }
static int impl_b(int x) { return x + 200; }
int pick = 1;
static fn_t resolve_f(void) { return pick ? impl_b : impl_a; }
int f(int) __attribute__((ifunc("resolve_f")));
static fn_t resolve_s(void) { return impl_a; }
static int s(int) __attribute__((ifunc("resolve_s")));
__attribute__((visibility("hidden"))) int h(int) __attribute__((ifunc("resolve_s")));
static fn_t resolve_x(void) { return impl_a; }
static fn_t resolve_y(void) { return impl_a; }
int x(int) __attribute__((ifunc("resolve_x")));
int y(int) __attribute__((ifunc("resolve_y")));
int dup1(int v) { return v * 3 + 1; }
int dup2(int v) { return v * 3 + 1; }
int dead_fn(int v) { return v - 77; }
fn_t table[] = { f, s, h };
fn_t get_f(void) { return f; }
fn_t get_s(void) { return s; }
fn_t get_h(void) { return h; }
int call_all(int v) { return f(v) + s(v) + h(v); }
"#;

/// Everything inside one link unit: direct calls, `&f` in code and in data initializers of
/// two translation units, function-pointer tables, calls through the pointers.
const MAIN_C: &str = r#"
typedef int (*fn_t)(int);
extern fn_t table[];
fn_t get_f(void); fn_t get_s(void); fn_t get_h(void); int call_all(int);
int f(int); int x(int); int y(int); int dup1(int); int dup2(int);
__attribute__((visibility("hidden"))) int h(int);
static fn_t ptab[] = { f, h };
fn_t volatile vf = f;
int run_checks(void) {
    if (call_all(1) != 403) return 1;
    if (f(2) != 202) return 2;
    if (h(2) != 102) return 3;
    if (table[0] != get_f()) return 4;
    if (table[0] != f) return 5;
    if (ptab[0] != table[0]) return 6;
    if (vf != f) return 7;
    if (table[1] != get_s()) return 8;
    if (table[2] != get_h()) return 9;
    if (ptab[1] != table[2]) return 10;
    if (table[0](5) != 205) return 11;
    if (table[1](5) != 105) return 12;
    if (table[2](5) != 105) return 13;
    if (get_f()(7) != 207) return 14;
    if (x(1) + y(1) != 202) return 15;
    if (dup1(2) != 7 || dup2(2) != 7) return 16;
    return 0;
}
"#;

/// Freestanding startup: applies the `IRELATIVE` relocations exactly as a static libc does.
const START_C: &str = r#"
typedef unsigned long u64;
typedef struct { u64 r_offset, r_info; long r_addend; } Rela;
extern const Rela __rela_iplt_start[] __attribute__((visibility("hidden")));
extern const Rela __rela_iplt_end[] __attribute__((visibility("hidden")));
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
void _start(void) {
    for (const Rela *r = __rela_iplt_start; r < __rela_iplt_end; ++r) {
        u64 (*resolver)(void) = (u64 (*)(void))r->r_addend;
        *(u64 *)r->r_offset = resolver();
    }
    do_exit(run_checks());
}
"#;

const HOSTED_C: &str = r#"
#include <stdio.h>
int run_checks(void);
int main(void) { int rc = run_checks(); printf("checks=%d\n", rc); return rc; }
"#;

/// An executable using the IFUNCs of a shared library (`f` is preemptible there).
const USER_C: &str = r#"
#include <stdio.h>
typedef int (*fn_t)(int);
extern fn_t table[];
fn_t get_f(void); fn_t get_s(void); int call_all(int);
int f(int);
static fn_t ptab[] = { f };
fn_t volatile vf = f;
int main(void) {
    int rc = 0;
    if (call_all(1) != 403) rc = 1;
    else if (f(2) != 202) rc = 2;
    else if (table[0] != get_f()) rc = 4;
    else if (table[0] != f) rc = 5;
    else if (ptab[0] != table[0]) rc = 6;
    else if (vf != f) rc = 7;
    else if (table[1] != get_s()) rc = 8;
    else if (table[0](5) != 205) rc = 11;
    else if (table[1](5) != 105 || table[2](5) != 105) rc = 12;
    printf("user=%d\n", rc);
    return rc;
}
"#;

const DL_C: &str = r#"
#include <dlfcn.h>
#include <stdio.h>
typedef int (*fn_t)(int);
int main(int argc, char **argv) {
    void *h = dlopen(argc > 1 ? argv[1] : "", RTLD_NOW | RTLD_LOCAL);
    if (!h) { printf("dlopen: %s\n", dlerror()); return 1; }
    fn_t f = (fn_t)dlsym(h, "f");
    fn_t (*get_f)(void) = (fn_t (*)(void))dlsym(h, "get_f");
    fn_t (*get_s)(void) = (fn_t (*)(void))dlsym(h, "get_s");
    int (*call_all)(int) = (int (*)(int))dlsym(h, "call_all");
    fn_t *table = (fn_t *)dlsym(h, "table");
    if (!f || !get_f || !get_s || !call_all || !table) return 2;
    if (f(1) != 201) return 3;
    if (get_f() != f) return 4;
    if (table[0] != f) return 5;
    if (call_all(1) != 403) return 6;
    if (table[1] != get_s()) return 7;
    if (table[1](3) != 103 || table[2](3) != 103) return 8;
    printf("dl ok\n");
    return 0;
}
"#;

/// `resolver name -> count` over the `IRELATIVE` relocations of `elf` (all relocation
/// sections), naming each addend through the output's own `.symtab`.
fn irelative_resolvers(elf: &Elf, x86: bool) -> BTreeMap<String, usize> {
    let mut by_name = BTreeMap::new();
    for r in elf.all_relas().iter().filter(|r| r.r_type == irelative_type(x86)) {
        let name = elf
            .symtab
            .iter()
            .filter(|sym| sym.value == r.addend as u64 && sym.name.starts_with("resolve_"))
            .map(|sym| sym.name.clone())
            .min()
            .unwrap_or_else(|| format!("<no resolver symbol at {:#x}>", r.addend));
        *by_name.entry(name).or_insert(0) += 1;
    }
    by_name
}

/// `(relocation type, symbol name) -> count` over the symbolic dynamic relocations.
fn symbolic_relocs(elf: &Elf) -> BTreeMap<(u32, String), usize> {
    let mut counts = BTreeMap::new();
    for r in elf.all_relas().iter().filter(|r| r.sym != 0) {
        let name = elf.dynsym[r.sym as usize].name.clone();
        *counts.entry((r.r_type, name)).or_insert(0) += 1;
    }
    counts
}

fn count_lines(text: &str, needle: &str) -> usize {
    text.lines().filter(|l| l.contains(needle)).count()
}

fn osabi_line(readelf_text: &str) -> String {
    readelf_text
        .lines()
        .find(|l| l.contains("OS/ABI:"))
        .unwrap_or("")
        .trim()
        .to_string()
}

fn static_scenario(tc: &Toolchain, test: &str) {
    for (mode, pic_flag) in [("nopic", "-fno-pic"), ("pic", "-fPIC")] {
        let dir = tc.dir(&format!("static-{mode}"));
        let free = ["-ffreestanding", "-fno-builtin", pic_flag];
        let start = tc.compile(&dir, "start", START_C, &free);
        let main = tc.compile(&dir, "main", MAIN_C, &free);
        let lib = tc.compile(&dir, "lib", LIB_C, &free);
        let objs = [s(&start), s(&main), s(&lib)];

        for (variant, extra) in [("plain", &[][..]), ("gc-icf", &["--gc-sections", "--icf=all"][..])] {
            let exe = dir.join(format!("st-{variant}"));
            let mut args = vec!["-static"];
            args.extend_from_slice(extra);
            args.extend_from_slice(&objs);
            args.extend(["-o", s(&exe)]);
            gpucc_ld(&args);

            let elf = Elf::parse(&fs::read(&exe).unwrap());
            assert_eq!(elf.e_type(), 2, "ET_EXEC");
            assert_eq!(elf.sym("__rela_iplt_start").value, elf.sec(".rela.iplt").unwrap().addr);
            // f, s, h, x, y: five stubs; every resolver is applied exactly once.
            let resolvers = check_static_ifunc_tables(&elf, tc.x86, 5);
            let names = irelative_resolvers(&elf, tc.x86);
            let expected: BTreeMap<String, usize> = [("resolve_f", 1), ("resolve_s", 2), ("resolve_x", 1), ("resolve_y", 1)]
                .into_iter()
                .map(|(n, c)| (n.to_string(), c))
                .collect();
            assert_eq!(names, expected, "{mode}/{variant}");
            assert_eq!(resolvers.len(), 5);
            if variant == "gc-icf" {
                assert!(elf.try_sym("dead_fn").is_none(), "--gc-sections dropped dead_fn");
                assert_eq!(elf.sym("dup1").value, elf.sym("dup2").value, "--icf folded the duplicates");
                assert_ne!(elf.sym("resolve_x").value, elf.sym("resolve_y").value, "IFUNCs never fold");
            } else {
                assert!(elf.try_sym("dead_fn").is_some());
            }

            let ours_text = readelf_all("readelf", &exe);
            assert_eq!(count_lines(&ours_text, "_IRELATIV"), 5, "{ours_text}");

            if let Some((code, _)) = tc.run(test, &exe, &[], false) {
                assert_eq!(code, Some(0), "{} {mode}/{variant} static run", tc.tag);
            }

            // GNU ld on the same objects (it has no ICF; `--gc-sections` alone for the variant).
            let Some(gnu_ld) = tc.gnu_ld.as_deref() else {
                eprintln!("[SKIP] {test}: no GNU ld for {}; skipping the differential", tc.tag);
                continue;
            };
            let ref_exe = dir.join(format!("ref-st-{variant}"));
            let mut ref_args = vec!["-static"];
            if variant == "gc-icf" {
                ref_args.push("--gc-sections");
            }
            ref_args.extend_from_slice(&objs);
            ref_args.extend(["-o", s(&ref_exe)]);
            run_ok(gnu_ld, &ref_args);
            let ref_elf = Elf::parse(&fs::read(&ref_exe).unwrap());
            let ref_text = readelf_all("readelf", &ref_exe);
            assert_eq!(osabi_line(&ours_text), osabi_line(&ref_text), "EI_OSABI");
            assert_eq!(
                count_lines(&ours_text, "_IRELATIV"),
                count_lines(&ref_text, "_IRELATIV"),
                "IRELATIVE count vs GNU ld"
            );
            assert_eq!(names, irelative_resolvers(&ref_elf, tc.x86), "resolvers vs GNU ld");
            if let Some((ref_code, _)) = tc.run(test, &ref_exe, &[], false) {
                assert_eq!(ref_code, Some(0), "GNU ld reference run");
            }
        }
    }
}

fn dynamic_scenario(tc: &Toolchain, test: &str) {
    let dir = tc.dir("dynamic");
    let mut objs: BTreeMap<String, PathBuf> = BTreeMap::new();
    for (mode, pic_flag) in [("nopic", "-fno-pic"), ("pic", "-fPIC")] {
        for (name, src) in [("lib", LIB_C), ("main", MAIN_C), ("hosted", HOSTED_C), ("user", USER_C), ("dl", DL_C)] {
            let key = format!("{name}_{mode}");
            objs.insert(key.clone(), tc.compile(&dir, &key, src, &[pic_flag]));
        }
    }
    let obj = |key: &str| objs[key].as_path();

    // Each scenario is linked by gpucc-ld and (when available) GNU ld.
    let mut linkers: Vec<(&str, String)> = vec![("ours", GPUCC_LD.to_string())];
    match tc.gnu_ld.as_deref() {
        Some(ld) => linkers.push(("gnu", ld.to_string())),
        None => eprintln!("[SKIP] {test}: no GNU ld for {}; skipping the differential", tc.tag),
    }

    let mut outputs: BTreeMap<(String, String), PathBuf> = BTreeMap::new();
    for (who, linker) in &linkers {
        let out = |name: &str| dir.join(format!("{name}-{who}"));
        // Non-PIC dynamic executable, PIE, and the shared library.
        let exe = out("dyn");
        run_ok(linker, &as_strs(&tc.glibc_link_args(false, &[obj("hosted_nopic"), obj("main_nopic"), obj("lib_nopic")], &dir, &exe)));
        outputs.insert((who.to_string(), "dyn".into()), exe);
        let pie = out("pie");
        run_ok(linker, &as_strs(&tc.glibc_link_args(true, &[obj("hosted_pic"), obj("main_pic"), obj("lib_pic")], &dir, &pie)));
        outputs.insert((who.to_string(), "pie".into()), pie);
        let so = dir.join(format!("libif-{who}.so"));
        let soname = format!("libif-{who}.so");
        run_ok(linker, &["-shared", s(obj("lib_pic")), "-soname", &soname, "-o", s(&so)]);
        outputs.insert((who.to_string(), "so".into()), so.clone());
        // Executables importing the library's IFUNC, and a dlopen host.
        let user = out("user");
        run_ok(linker, &as_strs(&tc.glibc_link_args(false, &[obj("user_nopic"), &so], &dir, &user)));
        outputs.insert((who.to_string(), "user".into()), user);
        let user_pie = out("user-pie");
        run_ok(linker, &as_strs(&tc.glibc_link_args(true, &[obj("user_pic"), &so], &dir, &user_pie)));
        outputs.insert((who.to_string(), "user-pie".into()), user_pie);
        let dl = out("dl");
        run_ok(linker, &as_strs(&tc.glibc_link_args(true, &[obj("dl_pic")], &dir, &dl)));
        outputs.insert((who.to_string(), "dl".into()), dl);
    }
    let path = |who: &str, what: &str| outputs[&(who.to_string(), what.to_string())].as_path();

    // ---- Structure of our outputs ----
    let ours_so = Elf::parse(&fs::read(path("ours", "so")).unwrap());
    assert_eq!(ours_so.osabi(), ELFOSABI_GNU);
    let f = ours_so.try_dynsym("f").expect("f in .dynsym");
    assert_eq!((f.st_type(), f.bind(), f.other & 3), (STT_GNU_IFUNC, STB_GLOBAL, STV_DEFAULT));
    assert_eq!(f.value, ours_so.sym("resolve_f").value, "the exported IFUNC names its resolver");
    assert!(ours_so.try_dynsym("h").is_none() && ours_so.try_dynsym("s").is_none());
    check_irelative_after_relative(&ours_so, tc.x86);

    let ours_pie = Elf::parse(&fs::read(path("ours", "pie")).unwrap());
    assert_eq!(ours_pie.osabi(), ELFOSABI_GNU);
    let (_, pie_irel) = check_irelative_after_relative(&ours_pie, tc.x86);
    assert!(pie_irel >= 5, "one IRELATIVE per IFUNC at least, got {pie_irel}");
    assert!(ours_pie.sec(".rela.iplt").is_none());
    let ours_dyn = Elf::parse(&fs::read(path("ours", "dyn")).unwrap());
    assert_eq!(ours_dyn.osabi(), ELFOSABI_GNU);
    check_irelative_after_relative(&ours_dyn, tc.x86);

    // ---- Differential against GNU ld (`readelf -SW -lW -rW -d -sW` of both) ----
    if linkers.len() == 2 {
        for what in ["dyn", "pie", "so", "user", "user-pie", "dl"] {
            let (ours_text, ref_text) = (readelf_all("readelf", path("ours", what)), readelf_all("readelf", path("gnu", what)));
            assert_eq!(osabi_line(&ours_text), osabi_line(&ref_text), "{what}: EI_OSABI vs GNU ld");
        }
        let ref_so = Elf::parse(&fs::read(path("gnu", "so")).unwrap());
        // Same interposable bindings (GLOB_DAT / JUMP_SLOT / ABS64 by symbol) and the same
        // resolvers behind the IRELATIVE relocations. (Their number may differ: where the
        // address of a local IFUNC is also taken PC-relatively, GNU ld still relocates a
        // data word with IRELATIVE, while gpucc-ld points it at the canonical stub.)
        assert_eq!(symbolic_relocs(&ours_so), symbolic_relocs(&ref_so), "-shared symbolic relocations vs GNU ld");
        assert_eq!(
            irelative_resolvers(&ours_so, tc.x86).keys().collect::<Vec<_>>(),
            irelative_resolvers(&ref_so, tc.x86).keys().collect::<Vec<_>>(),
            "-shared IRELATIVE resolvers vs GNU ld"
        );
        let ref_f = ref_so.try_dynsym("f").expect("f in GNU .dynsym");
        assert_eq!((f.st_type(), f.bind()), (ref_f.st_type(), ref_f.bind()));
        let ref_dyn = Elf::parse(&fs::read(path("gnu", "dyn")).unwrap());
        assert_eq!(
            irelative_resolvers(&ours_dyn, tc.x86).keys().collect::<Vec<_>>(),
            irelative_resolvers(&ref_dyn, tc.x86).keys().collect::<Vec<_>>(),
            "non-PIC executable: same resolvers as GNU ld"
        );
    }

    // ---- Live runs ----
    let run_expect = |exe: &Path, args: &[&str], expect: &str, must_pass: bool, what: &str| {
        let Some((code, stdout)) = tc.run(test, exe, args, true) else {
            return;
        };
        if must_pass {
            assert_eq!((code, stdout.trim()), (Some(0), expect), "{} {what}", tc.tag);
        } else if (code, stdout.trim()) != (Some(0), expect) {
            // GNU ld does not keep `&ifunc` equal between a PC-relative / data-word reference
            // and a `.got` load of a non-preemptible IFUNC in position-independent output.
            eprintln!("note: {} {what}: GNU ld reference gives {code:?} {:?}", tc.tag, stdout.trim());
        }
    };
    run_expect(path("ours", "dyn"), &[], "checks=0", true, "dynamic executable");
    run_expect(path("ours", "pie"), &[], "checks=0", true, "PIE");
    run_expect(path("ours", "user"), &[], "user=0", true, "executable + libif");
    run_expect(path("ours", "user-pie"), &[], "user=0", true, "PIE + libif");
    run_expect(path("ours", "dl"), &[s(path("ours", "so"))], "dl ok", true, "dlopen(libif)");
    if linkers.len() == 2 {
        // Our library under GNU-linked hosts, and GNU's own outputs as the reference.
        run_expect(path("gnu", "dl"), &[s(path("ours", "so"))], "dl ok", true, "GNU dlopen host + our libif");
        run_expect(path("gnu", "dyn"), &[], "checks=0", true, "GNU dynamic executable");
        run_expect(path("gnu", "pie"), &[], "checks=0", false, "GNU PIE");
        run_expect(path("gnu", "user"), &[], "user=0", false, "GNU executable + GNU libif");
        run_expect(path("gnu", "dl"), &[s(path("gnu", "so"))], "dl ok", false, "GNU dlopen(GNU libif)");
    }
}

#[test]
fn live_static_ifunc_aarch64_vs_gnu_ld() {
    let test = "live_static_ifunc_aarch64_vs_gnu_ld";
    let Some(tc) = Toolchain::host_aarch64(SUITE, test) else {
        return;
    };
    static_scenario(&tc, test);
}

#[test]
fn live_dynamic_pie_shared_dlopen_ifunc_aarch64_vs_gnu_ld() {
    let test = "live_dynamic_pie_shared_dlopen_ifunc_aarch64_vs_gnu_ld";
    let Some(tc) = Toolchain::host_aarch64(SUITE, test) else {
        return;
    };
    dynamic_scenario(&tc, test);
}

#[test]
fn live_static_ifunc_x86_64_qemu_vs_gnu_ld() {
    let test = "live_static_ifunc_x86_64_qemu_vs_gnu_ld";
    let Some(tc) = Toolchain::x86_64(SUITE, test) else {
        return;
    };
    static_scenario(&tc, test);
}

#[test]
fn live_dynamic_pie_shared_dlopen_ifunc_x86_64_qemu_vs_gnu_ld() {
    let test = "live_dynamic_pie_shared_dlopen_ifunc_x86_64_qemu_vs_gnu_ld";
    let Some(tc) = Toolchain::x86_64(SUITE, test) else {
        return;
    };
    dynamic_scenario(&tc, test);
}
