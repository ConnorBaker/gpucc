//! Static `glibc` `libc.a` Completeness Suite (`EM_AARCH64` & `EM_X86_64`):
//!
//! 1. **Pure-Sandbox Synthetic `libc.a` Pattern Verification** (runs without any host C compiler,
//!    binutils, or `/nix/store` access, including under `GPUCC_PURE_SANDBOX=1`):
//!    - `.symtab`-only strong `STB_GLOBAL` `SHN_UNDEF` companion archive extraction (the exact
//!      `glibc` `libc.a(stdio.o -> filedoalloc.o)` & `pthread_create.o` pattern with zero
//!      relocations on the strong undefined symbol, populating weak vtable slots that survive
//!      `--gc-sections`), while preserving Issue #11 tolerance of unsatisfied unreferenced
//!      `.symtab` `SHN_UNDEF` symbols and ensuring weak `STB_WEAK` `SHN_UNDEF` never triggers
//!      archive extraction;
//!    - `-u <sym>` / `-u<sym>` / `--undefined=<sym>` / `--undefined <sym>` CLI & `LinkerConfig`
//!      explicit undefined root extraction and `--gc-sections` root liveness;
//!    - Unsatisfied weak undefined TLS (`STB_WEAK` + `STT_TLS` `SHN_UNDEF`, e.g.
//!      `_nl_current_LC_COLLATE`) across Initial-Exec (`TLSIE` / `GOTTPOFF`), Local-Exec
//!      (`TLSLE` / `TPOFF32`), `TLSDESC`, and `TLSGD` on both `EM_AARCH64` and `EM_X86_64`,
//!      both WITH and WITHOUT a `PT_TLS` segment, matching GNU `ld.bfd` byte-for-byte;
//!    - Combined synthetic `libc.a` static link with `STT_GNU_IFUNC` (`.iplt`, `.igot.plt`,
//!      `.rela.iplt`, `__rela_iplt_start`..`__rela_iplt_end`), weak undefined TLS, companion
//!      archive extraction, and standard `PROVIDE` segment boundary symbols (`etext`, `_etext`,
//!      `__etext`, `edata`, `_edata`, `__bss_start`, `_end`, `end`), including user-override
//!      precedence and `-pie` / `-shared` `R_*_RELATIVE` load-bias relocation.
//!
//! 2. **Live `glibc` `libc.a` `-static` Differential & Multi-Threaded Hardware/QEMU Execution**:
//!    - Links a real multi-threaded C program (`printf`, `snprintf`, `malloc`/`calloc`/`realloc`,
//!      IFUNC `memcpy`/`strlen`/`strcmp`, `setlocale(LC_ALL, "C")` + `<ctype.h>` locale TLS,
//!      `pthread_create`/`pthread_join`/`pthread_mutex_lock`/`pthread_once`, `__thread` TLS,
//!      unsatisfied weak `__thread` TLS, `etext`/`edata`/`__bss_start`/`_end`, and `-u` archive
//!      extraction) `-static` against real `glibc` `libc.a` + `libgcc.a` + `libgcc_eh.a` + CRT
//!      objects with BOTH `gpucc-ld` (default and `--gc-sections --eh-frame-hdr --build-id=sha1`)
//!      and GNU `ld`, compares ELF structure, and executes natively on ARM64 and under
//!      `qemu-x86_64` for `x86_64` (skipping cleanly under `GPUCC_PURE_SANDBOX=1` or if tools /
//!      `libc.a` are absent).

mod common;

use std::fs;
use std::path::{Path, PathBuf};

use common::elfkit::*;
use gpucc_ld::elf::*;
use gpucc_ld::{link_raw_inputs, BuildIdStyle, IcfMode, LinkOutput, LinkerConfig, OutputKind, RawInput};

const SUITE: &str = "gpucc-ld-static-glibc-test";

const AX: u64 = SHF_ALLOC | SHF_EXECINSTR;
const WA: u64 = SHF_ALLOC | SHF_WRITE;
const WAT: u64 = SHF_ALLOC | SHF_WRITE | SHF_TLS;

const A64_RET: u32 = 0xd65f_03c0;
const A64_NOP: u32 = 0xd503_201f;
const A64_BL: u32 = 0x9400_0000;
const A64_ADRP_X0: u32 = 0x9000_0000;
const A64_LDR_X0_X0: u32 = 0xf940_0000;
const A64_LDR_X2_X0: u32 = 0xf940_0002;
const A64_ADD_X0_X0: u32 = 0x9100_0000;
const A64_ADD_X1_X1: u32 = 0x9100_0021;
const A64_BLR_X2: u32 = 0xd63f_0040;
const A64_MRS_X1_TPIDR_EL0: u32 = 0xd53b_d041;
const A64_ADD_X0_X1_X0: u32 = 0x8b00_0020;

fn a64(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn raw(name: &str, bytes: Vec<u8>) -> RawInput {
    RawInput {
        name: name.to_string(),
        bytes,
    }
}

fn link_ok(inputs: &[RawInput], config: &LinkerConfig) -> (LinkOutput, Elf) {
    let out = link_raw_inputs(inputs, config).unwrap_or_else(|e| panic!("link failed: {e}"));
    let elf = Elf::parse(&out.bytes);
    (out, elf)
}

/// Build an in-memory GNU `.a` archive (with `/` big-endian symbol table when `with_symtab` is
/// `true`, or symbol-table-less `gpucc --emit-archive` format when `false`).
fn build_gnu_archive(members: &[(&str, Vec<u8>, &[&str])], with_symtab: bool) -> Vec<u8> {
    let mut member_chunks: Vec<(String, Vec<u8>)> = Vec::with_capacity(members.len());
    for (name, bytes, _) in members {
        let ar_name = format!("{name}/");
        assert!(ar_name.len() <= 16, "short archive member name: {ar_name}");
        member_chunks.push((ar_name, bytes.clone()));
    }

    let symtab_payload_len = if with_symtab {
        let total_syms: usize = members.iter().map(|(_, _, syms)| syms.len()).sum();
        let str_bytes: usize = members
            .iter()
            .flat_map(|(_, _, syms)| syms.iter().map(|s| s.len() + 1))
            .sum();
        4 + total_syms * 4 + str_bytes
    } else {
        0
    };
    let symtab_member_total = if with_symtab {
        60 + symtab_payload_len + (symtab_payload_len & 1)
    } else {
        0
    };

    let mut member_offsets = Vec::with_capacity(members.len());
    let mut cur_off = 8 + symtab_member_total;
    for (_, bytes) in &member_chunks {
        member_offsets.push(cur_off as u32);
        cur_off += 60 + bytes.len() + (bytes.len() & 1);
    }

    let mut out = Vec::with_capacity(cur_off);
    out.extend_from_slice(b"!<arch>\n");

    let push_hdr = |buf: &mut Vec<u8>, name_field: &str, size: usize| {
        let hdr = format!(
            "{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
            name_field, "0", "0", "0", "100644", size
        );
        assert_eq!(hdr.len(), 60);
        buf.extend_from_slice(hdr.as_bytes());
    };

    if with_symtab {
        let total_syms: u32 = members.iter().map(|(_, _, syms)| syms.len() as u32).sum();
        let mut sym_data = Vec::with_capacity(symtab_payload_len);
        sym_data.extend_from_slice(&total_syms.to_be_bytes());
        for (m_idx, (_, _, syms)) in members.iter().enumerate() {
            for _ in *syms {
                sym_data.extend_from_slice(&member_offsets[m_idx].to_be_bytes());
            }
        }
        for (_, _, syms) in members {
            for s in *syms {
                sym_data.extend_from_slice(s.as_bytes());
                sym_data.push(0);
            }
        }
        assert_eq!(sym_data.len(), symtab_payload_len);
        push_hdr(&mut out, "/", sym_data.len());
        out.extend_from_slice(&sym_data);
        if sym_data.len() & 1 == 1 {
            out.push(b'\n');
        }
    }

    for (ar_name, bytes) in &member_chunks {
        push_hdr(&mut out, ar_name, bytes.len());
        out.extend_from_slice(bytes);
        if bytes.len() & 1 == 1 {
            out.push(b'\n');
        }
    }
    out
}

fn def_tls_undef(o: &mut ObjBuilder, name: &str, bind: u8, vis: u8) -> usize {
    o.syms.push(ObjSym {
        name: name.to_string(),
        bind,
        st_type: STT_TLS,
        other: vis,
        sec: None,
        value: 0,
        size: 0,
    });
    o.syms.len() - 1
}

// ============================================================
// 1. Pure-Sandbox Synthetic `libc.a` Pattern Tests
// ============================================================

#[test]
fn synthetic_glibc_stdio_symtab_undef_companion_archive_extraction() {
    for (x86, abs64_reloc, call_reloc, call_addend) in [
        (false, R_AARCH64_ABS64, R_AARCH64_CALL26, 0i64),
        (true, R_X86_64_64, R_X86_64_PLT32, -4i64),
    ] {
        let machine = if x86 { EM_X86_64 } else { EM_AARCH64 };
        let ret_code = if x86 { vec![0xc3] } else { a64(&[A64_RET]) };

        // Archive member 0 (`filedoalloc.o` — placed FIRST in `libc.a` before `stdio.o`!):
        // defines `_IO_file_doallocate`.
        let mut o_doalloc = ObjBuilder::new(machine);
        let s_do = o_doalloc.sec(".text._IO_file_doallocate", AX, 4, &ret_code);
        o_doalloc.def(
            "_IO_file_doallocate",
            STB_GLOBAL,
            STT_FUNC,
            s_do,
            0,
            ret_code.len() as u64,
        );
        // Also carries an unreferenced helper section that `--gc-sections` must prune!
        let s_do_dead = o_doalloc.sec(".text.filedoalloc_unused", AX, 4, &ret_code);
        o_doalloc.def(
            "filedoalloc_unused",
            STB_GLOBAL,
            STT_FUNC,
            s_do_dead,
            0,
            ret_code.len() as u64,
        );

        // Archive member 1 (`fileops.o`): defines `_IO_file_jumps` vtable with a WEAK reference
        // to `_IO_file_doallocate` (alone, this weak ref would resolve to 0 without pulling `filedoalloc.o`!).
        let mut o_fileops = ObjBuilder::new(machine);
        let s_jumps = o_fileops.sec(".data._IO_file_jumps", WA, 8, &[0u8; 8]);
        o_fileops.def("_IO_file_jumps", STB_GLOBAL, STT_OBJECT, s_jumps, 0, 8);
        let weak_doalloc = o_fileops.undef("_IO_file_doallocate", STB_WEAK);
        o_fileops.reloc(s_jumps, 0, weak_doalloc, abs64_reloc, 0);

        // Archive member 2 (`stdio.o`): defines `stdout_ptr` AND has an intentional `.symtab`-only
        // strong `STB_GLOBAL` `SHN_UNDEF` entry for `_IO_file_doallocate` with ZERO relocations!
        let mut o_stdio = ObjBuilder::new(machine);
        let s_stdout = o_stdio.sec(".data.stdout", WA, 8, &[0u8; 8]);
        o_stdio.def("stdout_ptr", STB_GLOBAL, STT_OBJECT, s_stdout, 0, 8);
        let jumps_ref = o_stdio.undef("_IO_file_jumps", STB_GLOBAL);
        o_stdio.reloc(s_stdout, 0, jumps_ref, abs64_reloc, 0);
        // `.globl _IO_file_doallocate` with NO relocation referencing it!
        o_stdio.undef("_IO_file_doallocate", STB_GLOBAL);

        // Archive member 3 (`vfprintf.o`): defines `vfprintf_core`, references `stdout_ptr`.
        let mut o_vfprintf = ObjBuilder::new(machine);
        let vfp_code = if x86 {
            vec![0x48, 0x8b, 0x05, 0, 0, 0, 0, 0xc3] // mov stdout_ptr(%rip), %rax; ret
        } else {
            a64(&[A64_ADRP_X0, A64_ADD_X0_X0, A64_RET])
        };
        let s_vfp = o_vfprintf.sec(".text.vfprintf", AX, 4, &vfp_code);
        o_vfprintf.def(
            "vfprintf_core",
            STB_GLOBAL,
            STT_FUNC,
            s_vfp,
            0,
            vfp_code.len() as u64,
        );
        let stdout_u = o_vfprintf.undef("stdout_ptr", STB_GLOBAL);
        if x86 {
            o_vfprintf.reloc(s_vfp, 3, stdout_u, R_X86_64_PC32, -4);
        } else {
            o_vfprintf.reloc(s_vfp, 0, stdout_u, R_AARCH64_ADR_PREL_PG_HI21, 0);
            o_vfprintf.reloc(s_vfp, 4, stdout_u, R_AARCH64_ADD_ABS_LO12_NC, 0);
        }

        // Archive member 4 (`unused_locale.o`): only referenced via weak `SHN_UNDEF` -> MUST NOT extract!
        let mut o_unused = ObjBuilder::new(machine);
        let s_un = o_unused.sec(".text.unused_locale", AX, 4, &ret_code);
        o_unused.def(
            "unused_locale_hook",
            STB_GLOBAL,
            STT_FUNC,
            s_un,
            0,
            ret_code.len() as u64,
        );

        // `main.o`: `_start` calls `vfprintf_core`, has a weak ref to `unused_locale_hook`, AND has
        // an unsatisfied `.symtab`-only strong `SHN_UNDEF` `issue11_unreferenced_proto` (not in any archive).
        let mut o_main = ObjBuilder::new(machine);
        let start_code = if x86 {
            vec![0xe8, 0, 0, 0, 0, 0xc3]
        } else {
            a64(&[A64_BL, A64_RET])
        };
        let s_start = o_main.sec(".text._start", AX, 4, &start_code);
        let s_ro = o_main.sec(".rodata.weak_check", SHF_ALLOC, 8, &[0u8; 8]);
        o_main.def("_start", STB_GLOBAL, STT_FUNC, s_start, 0, start_code.len() as u64);
        let vfp_u = o_main.undef("vfprintf_core", STB_GLOBAL);
        o_main.reloc(s_start, if x86 { 1 } else { 0 }, vfp_u, call_reloc, call_addend);
        let weak_loc = o_main.undef("unused_locale_hook", STB_WEAK);
        o_main.reloc(s_ro, 0, weak_loc, abs64_reloc, 0);
        // Unsatisfied unreferenced `.symtab` `UND` (Issue #11): must NOT cause an error!
        o_main.undef("issue11_unreferenced_proto", STB_GLOBAL);

        for with_symtab in [true, false] {
            let ar = build_gnu_archive(
                &[
                    ("filedoalloc.o", o_doalloc.build(), &["_IO_file_doallocate", "filedoalloc_unused"]),
                    ("fileops.o", o_fileops.build(), &["_IO_file_jumps"]),
                    ("stdio.o", o_stdio.build(), &["stdout_ptr"]),
                    ("vfprintf.o", o_vfprintf.build(), &["vfprintf_core"]),
                    ("unused_loc.o", o_unused.build(), &["unused_locale_hook"]),
                ],
                with_symtab,
            );

            for gc_sections in [false, true] {
                let (linked, elf) = link_ok(
                    &[raw("main.o", o_main.build()), raw("libc.a", ar.clone())],
                    &LinkerConfig {
                        gc_sections,
                        ..LinkerConfig::default()
                    },
                );
                // Exactly 4 archive members extracted (`vfprintf.o`, `stdio.o`, `fileops.o`, `filedoalloc.o`);
                // `unused_loc.o` is NOT extracted!
                assert_eq!(linked.stats.extracted_archive_members, 4);
                assert!(elf.try_sym("unused_locale_hook").is_none());

                let doalloc_vma = elf.sym("_IO_file_doallocate").value;
                assert_ne!(doalloc_vma, 0);
                let jumps_vma = elf.sym("_IO_file_jumps").value;
                assert_eq!(
                    elf.u64_at(jumps_vma),
                    doalloc_vma,
                    "_IO_file_jumps vtable slot must resolve to extracted _IO_file_doallocate, never NULL!"
                );

                if gc_sections {
                    assert!(
                        elf.try_sym("filedoalloc_unused").is_none(),
                        "--gc-sections must still strip dead sections inside extracted companion members"
                    );
                } else {
                    assert!(elf.try_sym("filedoalloc_unused").is_some());
                }
            }
        }
    }
}

#[test]
fn synthetic_u_undefined_flag_archive_extraction_gc_root_and_cli() {
    let mut o_main = ObjBuilder::aarch64();
    let s_start = o_main.sec(".text._start", AX, 4, &a64(&[A64_RET]));
    o_main.def("_start", STB_GLOBAL, STT_FUNC, s_start, 0, 4);

    // Archive member 0 (`plugin.o`): defines `forced_plugin_entry` (even as `STB_WEAK`!), which
    // calls `plugin_leaf` in member 1. Nothing in `main.o` mentions either symbol!
    let mut o_plugin = ObjBuilder::aarch64();
    let s_plug = o_plugin.sec(".text.plugin", AX, 4, &a64(&[A64_BL, A64_RET]));
    o_plugin.def("forced_plugin_entry", STB_WEAK, STT_FUNC, s_plug, 0, 8);
    let leaf_u = o_plugin.undef("plugin_leaf", STB_GLOBAL);
    o_plugin.reloc(s_plug, 0, leaf_u, R_AARCH64_CALL26, 0);

    let mut o_leaf = ObjBuilder::aarch64();
    let s_leaf = o_leaf.sec(".text.leaf", AX, 4, &a64(&[A64_RET]));
    o_leaf.def("plugin_leaf", STB_GLOBAL, STT_FUNC, s_leaf, 0, 4);

    let mut o_dead = ObjBuilder::aarch64();
    let s_dead = o_dead.sec(".text.dead", AX, 4, &a64(&[A64_RET]));
    o_dead.def("never_demanded", STB_GLOBAL, STT_FUNC, s_dead, 0, 4);

    let ar = build_gnu_archive(
        &[
            ("leaf.o", o_leaf.build(), &["plugin_leaf"]),
            ("plugin.o", o_plugin.build(), &["forced_plugin_entry"]),
            ("dead.o", o_dead.build(), &["never_demanded"]),
        ],
        true,
    );

    // Without `-u`, zero archive members are extracted.
    let (base_out, base_elf) = link_ok(
        &[raw("main.o", o_main.build()), raw("libplug.a", ar.clone())],
        &LinkerConfig {
            gc_sections: true,
            ..LinkerConfig::default()
        },
    );
    assert_eq!(base_out.stats.extracted_archive_members, 0);
    assert!(base_elf.try_sym("forced_plugin_entry").is_none());

    // With `undefined_symbols = ["forced_plugin_entry", "nonexistent_u_sym"]` + `--gc-sections` + `-z defs`:
    // `plugin.o` and `leaf.o` are both extracted AND kept live under `--gc-sections`, while
    // `nonexistent_u_sym` does not fail the link (matching GNU `ld.bfd` and `ld.lld`).
    let (u_out, u_elf) = link_ok(
        &[raw("main.o", o_main.build()), raw("libplug.a", ar.clone())],
        &LinkerConfig {
            gc_sections: true,
            no_undefined: true,
            undefined_symbols: vec![
                "forced_plugin_entry".to_string(),
                "nonexistent_u_sym".to_string(),
            ],
            ..LinkerConfig::default()
        },
    );
    assert_eq!(u_out.stats.extracted_archive_members, 2);
    assert!(u_elf.try_sym("forced_plugin_entry").is_some());
    assert!(u_elf.try_sym("plugin_leaf").is_some());
    assert!(u_elf.try_sym("never_demanded").is_none());

    // Verify all 4 CLI forms (`-u <sym>`, `-u<sym>`, `--undefined=<sym>`, `--undefined <sym>`) via `gpucc-ld` binary.
    let dir = test_dir(SUITE, "cli_u_forms");
    let main_path = dir.join("main.o");
    let ar_path = dir.join("libplug.a");
    fs::write(&main_path, o_main.build()).unwrap();
    fs::write(&ar_path, &ar).unwrap();

    for (idx, flag_args) in [
        vec!["-u", "forced_plugin_entry"],
        vec!["-uforced_plugin_entry"],
        vec!["--undefined=forced_plugin_entry"],
        vec!["--undefined", "forced_plugin_entry"],
    ]
    .into_iter()
    .enumerate()
    {
        let out_bin = dir.join(format!("out_{idx}"));
        let mut cli_args = vec![s(&main_path), s(&ar_path), "--gc-sections", "-o", s(&out_bin)];
        cli_args.extend(flag_args);
        gpucc_ld(&cli_args);
        let parsed = Elf::parse(&fs::read(&out_bin).unwrap());
        assert!(parsed.try_sym("forced_plugin_entry").is_some());
        assert!(parsed.try_sym("plugin_leaf").is_some());
    }
}

#[test]
fn synthetic_unsatisfied_weak_undefined_tls_all_models_aarch64_and_x86_64() {
    // 1. AArch64: test TLSIE, TLSLE, TLSDESC, and TLSGD against unsatisfied `STB_WEAK` `STT_TLS`
    //    both WITH `PT_TLS` (`align=32, memsz=48`) and WITHOUT `PT_TLS`.
    for with_pt_tls in [true, false] {
        let mut o = ObjBuilder::aarch64();
        let code = a64(&[
            // [0..8] TLSIE: adrp x0, :gottprel:w_ie; ldr x0, [x0, :gottprel_lo12:w_ie]
            A64_ADRP_X0,
            A64_LDR_X0_X0,
            // [8..16] TLSLE: add x1, x1, :tprel_hi12:w_le; add x1, x1, :tprel_lo12_nc:w_le
            A64_ADD_X1_X1,
            A64_ADD_X1_X1,
            // [16..32] TLSDESC: adrp x0; ldr x2; add x0; blr x2
            A64_ADRP_X0,
            A64_LDR_X2_X0,
            A64_ADD_X0_X0,
            A64_BLR_X2,
            // [32..48] TLSGD: adrp x0; add x0; bl __tls_get_addr; nop
            A64_ADRP_X0,
            A64_ADD_X0_X0,
            A64_BL,
            A64_NOP,
            A64_RET,
        ]);
        let text = o.sec(".text", AX, 4, &code);
        o.def("_start", STB_GLOBAL, STT_FUNC, text, 0, code.len() as u64);
        if with_pt_tls {
            let tdata = o.sec(".tdata", WAT, 32, &[0x55; 16]);
            let tbss = o.nobits(".tbss", WAT, 16, 32);
            o.def("real_tdata", STB_GLOBAL, STT_TLS, tdata, 0, 16);
            o.def("real_tbss", STB_GLOBAL, STT_TLS, tbss, 0, 32);
        }
        let w_ie = def_tls_undef(&mut o, "weak_tls_ie", STB_WEAK, STV_HIDDEN);
        let w_le = def_tls_undef(&mut o, "weak_tls_le", STB_WEAK, STV_DEFAULT);
        let w_desc = def_tls_undef(&mut o, "weak_tls_desc", STB_WEAK, STV_DEFAULT);
        let w_gd = def_tls_undef(&mut o, "weak_tls_gd", STB_WEAK, STV_DEFAULT);
        let tga = o.undef("__tls_get_addr", STB_GLOBAL);

        o.reloc(text, 0, w_ie, R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21, 0);
        o.reloc(text, 4, w_ie, R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC, 0);
        o.reloc(text, 8, w_le, R_AARCH64_TLSLE_ADD_TPREL_HI12, 0);
        o.reloc(text, 12, w_le, R_AARCH64_TLSLE_ADD_TPREL_LO12_NC, 0);
        o.reloc(text, 16, w_desc, R_AARCH64_TLSDESC_ADR_PAGE21, 0);
        o.reloc(text, 20, w_desc, R_AARCH64_TLSDESC_LD64_LO12, 0);
        o.reloc(text, 24, w_desc, R_AARCH64_TLSDESC_ADD_LO12, 0);
        o.reloc(text, 28, w_desc, R_AARCH64_TLSDESC_CALL, 0);
        o.reloc(text, 32, w_gd, R_AARCH64_TLSGD_ADR_PAGE21, 0);
        o.reloc(text, 36, w_gd, R_AARCH64_TLSGD_ADD_LO12_NC, 0);
        o.reloc(text, 40, tga, R_AARCH64_CALL26, 0);

        let (_, elf) = link_ok(&[raw("a64_weak_tls.o", o.build())], &LinkerConfig::default());
        let got = elf.sec(".got").expect(".got present for TLSIE");
        assert_eq!(got.size, 8, "only TLSIE allocates a .got slot");
        let got_val = elf.u64_at(got.addr);
        let tls_phdr = elf.phdrs.iter().find(|p| p.p_type == PT_TLS);
        assert_eq!(tls_phdr.is_some(), with_pt_tls);
        let expected_ie_got = match tls_phdr {
            Some(tls) => (align_up(16, tls.align) as i64).wrapping_sub(tls.vaddr as i64) as u64,
            None => 0u64,
        };
        assert_eq!(
            got_val, expected_ie_got,
            "AArch64 static weak undefined TLSIE .got slot must match GNU ld.bfd (with_pt_tls={with_pt_tls})"
        );

        let text_vma = elf.sec(".text").unwrap().addr;
        // TLSLE: `add x1, x1, #0, lsl #12` (0x9140_0021) + `add x1, x1, #0` (0x9100_0021)
        assert_eq!(elf.u32_at(text_vma + 8), 0x9140_0021);
        assert_eq!(elf.u32_at(text_vma + 12), 0x9100_0021);
        // TLSDESC -> LE: `nop; nop; movz x0, #0; movk x0, #0, lsl #16`
        assert_eq!(elf.u32_at(text_vma + 16), A64_NOP);
        assert_eq!(elf.u32_at(text_vma + 20), A64_NOP);
        assert_eq!(elf.u32_at(text_vma + 24), 0xd280_0000);
        assert_eq!(elf.u32_at(text_vma + 28), 0xf2a0_0000);
        // TLSGD -> LE: `movz x0, #0, lsl #16; movk x0, #0; mrs x1, tpidr_el0; add x0, x1, x0`
        assert_eq!(elf.u32_at(text_vma + 32), 0xd2a0_0000);
        assert_eq!(elf.u32_at(text_vma + 36), 0xf280_0000);
        assert_eq!(elf.u32_at(text_vma + 40), A64_MRS_X1_TPIDR_EL0);
        assert_eq!(elf.u32_at(text_vma + 44), A64_ADD_X0_X1_X0);
    }

    // 2. x86-64: test GOTTPOFF, TPOFF32, gnu2 TLSDESC, and traditional TLSGD against unsatisfied
    //    `STB_WEAK` `STT_TLS` both WITH `PT_TLS` and WITHOUT `PT_TLS`.
    for with_pt_tls in [true, false] {
        let mut o = ObjBuilder::x86_64();
        let mut code = Vec::new();
        // [0..7] TLSIE: `addq w_ie@GOTTPOFF(%rip), %rax` (r_offset = 3)
        code.extend_from_slice(&[0x48, 0x03, 0x05, 0, 0, 0, 0]);
        // [7..14] TLSLE: `leaq w_le@TPOFF(%rax), %rcx` (r_offset = 10)
        code.extend_from_slice(&[0x48, 0x8d, 0x88, 0, 0, 0, 0]);
        // [14..23] gnu2 TLSDESC: `leaq w_desc@TLSDESC(%rip), %rax; call *w_desc@TLSCALL(%rax)` (r_offsets = 17, 21)
        code.extend_from_slice(&[0x48, 0x8d, 0x05, 0, 0, 0, 0, 0xff, 0x10]);
        // [23..39] TLSGD: `.byte 0x66; leaq w_gd@TLSGD(%rip), %rdi; .word 0x6666; rex64; call __tls_get_addr` (r_offsets = 27, 35)
        code.extend_from_slice(&[
            0x66, 0x48, 0x8d, 0x3d, 0, 0, 0, 0, 0x66, 0x66, 0x48, 0xe8, 0, 0, 0, 0,
        ]);
        code.push(0xc3);

        let text = o.sec(".text", AX, 16, &code);
        o.def("_start", STB_GLOBAL, STT_FUNC, text, 0, code.len() as u64);
        if with_pt_tls {
            let tdata = o.sec(".tdata", WAT, 32, &[0x77; 24]);
            let tbss = o.nobits(".tbss", WAT, 16, 24);
            o.def("real_tdata", STB_GLOBAL, STT_TLS, tdata, 0, 24);
            o.def("real_tbss", STB_GLOBAL, STT_TLS, tbss, 0, 24);
        }
        let w_ie = def_tls_undef(&mut o, "weak_tls_ie", STB_WEAK, STV_HIDDEN);
        let w_le = def_tls_undef(&mut o, "weak_tls_le", STB_WEAK, STV_DEFAULT);
        let w_desc = def_tls_undef(&mut o, "weak_tls_desc", STB_WEAK, STV_DEFAULT);
        let w_gd = def_tls_undef(&mut o, "weak_tls_gd", STB_WEAK, STV_DEFAULT);
        let tga = o.undef("__tls_get_addr", STB_GLOBAL);

        o.reloc(text, 3, w_ie, R_X86_64_GOTTPOFF, -4);
        o.reloc(text, 10, w_le, R_X86_64_TPOFF32, 0);
        o.reloc(text, 17, w_desc, R_X86_64_GOTPC32_TLSDESC, -4);
        o.reloc(text, 21, w_desc, R_X86_64_TLSDESC_CALL, 0);
        o.reloc(text, 27, w_gd, R_X86_64_TLSGD, -4);
        o.reloc(text, 35, tga, R_X86_64_PLT32, -4);

        let (_, elf) = link_ok(&[raw("x86_weak_tls.o", o.build())], &LinkerConfig::default());
        let tls_phdr = elf.phdrs.iter().find(|p| p.p_type == PT_TLS);
        assert_eq!(tls_phdr.is_some(), with_pt_tls);
        let expected_tpoff: i64 = match tls_phdr {
            Some(tls) => -((tls.vaddr + align_up(tls.memsz, tls.align)) as i64),
            None => 0,
        };
        let got = elf.sec(".got").expect(".got present for GOTTPOFF");
        assert_eq!(got.size, 8);
        assert_eq!(
            elf.u64_at(got.addr),
            expected_tpoff as u64,
            "x86-64 static weak undefined GOTTPOFF .got slot must match GNU ld.bfd (with_pt_tls={with_pt_tls})"
        );

        let text_vma = elf.sec(".text").unwrap().addr;
        let want_i32 = expected_tpoff as i32;
        assert_eq!(elf.u32_at(text_vma + 10) as i32, want_i32, "TPOFF32 immediate");
        // DescToLe: `48 c7 c0 imm32` (`mov $tpoff, %rax`) + `66 90` (`xchg %ax, %ax`)
        let desc_off = elf.file_off(text_vma + 14);
        assert_eq!(&elf.bytes[desc_off..desc_off + 3], &[0x48, 0xc7, 0xc0]);
        assert_eq!(rd32(&elf.bytes, desc_off + 3) as i32, want_i32, "DescToLe immediate");
        assert_eq!(&elf.bytes[desc_off + 7..desc_off + 9], &[0x66, 0x90]);
        // GdToLe: `64 48 8b 04 25 00 00 00 00` (`mov %fs:0, %rax`) + `48 8d 80 imm32` (`lea tpoff(%rax), %rax`)
        let gd_off = elf.file_off(text_vma + 23);
        assert_eq!(
            &elf.bytes[gd_off..gd_off + 12],
            &[0x64, 0x48, 0x8b, 0x04, 0x25, 0, 0, 0, 0, 0x48, 0x8d, 0x80]
        );
        assert_eq!(rd32(&elf.bytes, gd_off + 12) as i32, want_i32, "GdToLe immediate");
    }
}

#[test]
fn synthetic_combined_glibc_static_pattern_ifunc_tls_archive_and_segment_bounds() {
    for x86 in [false, true] {
        let machine = if x86 { EM_X86_64 } else { EM_AARCH64 };
        let abs64 = if x86 { R_X86_64_64 } else { R_AARCH64_ABS64 };
        let ret = if x86 { vec![0xc3] } else { a64(&[A64_RET]) };

        // 1. Companion archive member (`filedoalloc.o`) pulled ONLY by `.symtab` `SHN_UNDEF`
        //    from `stdio.o`, plus an `STT_GNU_IFUNC` `memcpy_fast` member!
        let mut o_doalloc = ObjBuilder::new(machine);
        let s_do = o_doalloc.sec(".text.doalloc", AX, 4, &ret);
        o_doalloc.def("_IO_file_doallocate", STB_GLOBAL, STT_FUNC, s_do, 0, ret.len() as u64);

        let mut o_ifunc = ObjBuilder::new(machine);
        let s_if = o_ifunc.sec(".text.memcpy_ifunc", AX, 4, &ret);
        o_ifunc.def("memcpy_ifunc", STB_GLOBAL, STT_GNU_IFUNC, s_if, 0, ret.len() as u64);

        let mut o_stdio = ObjBuilder::new(machine);
        let s_jumps = o_stdio.sec(".data.jumps", WA, 8, &[0u8; 8]);
        o_stdio.def("_IO_file_jumps", STB_GLOBAL, STT_OBJECT, s_jumps, 0, 8);
        let weak_do = o_stdio.undef("_IO_file_doallocate", STB_WEAK);
        o_stdio.reloc(s_jumps, 0, weak_do, abs64, 0);
        // Companion `.symtab`-only strong `SHN_UNDEF`!
        o_stdio.undef("_IO_file_doallocate", STB_GLOBAL);

        let ar = build_gnu_archive(
            &[
                ("filedoalloc.o", o_doalloc.build(), &["_IO_file_doallocate"]),
                ("memcpy_ifunc.o", o_ifunc.build(), &["memcpy_ifunc"]),
                ("stdio.o", o_stdio.build(), &["_IO_file_jumps"]),
            ],
            true,
        );

        // 2. `crt1_and_app.o`:
        //    - Calls `memcpy_ifunc` (`STT_GNU_IFUNC`),
        //    - References `_nl_current_LC_CTYPE` (`STB_WEAK` `STT_TLS` `SHN_UNDEF`) via GOT IE,
        //    - Defines a real `.tdata` + `.tbss` TLS variable (`errno_tls`),
        //    - Records `__rela_iplt_start`, `__rela_iplt_end`, `_IO_file_jumps`, and all 8
        //      standard segment boundary symbols (`etext`, `_etext`, `__etext`, `edata`, `_edata`,
        //      `__bss_start`, `_end`, `end`) in `.data`, plus a `.rodata` constant and `.bss` block!
        let mut o_app = ObjBuilder::new(machine);
        let code = if x86 {
            // call memcpy_ifunc; addq _nl_current_LC_CTYPE@GOTTPOFF(%rip), %rax; ret
            vec![0xe8, 0, 0, 0, 0, 0x48, 0x03, 0x05, 0, 0, 0, 0, 0xc3]
        } else {
            a64(&[A64_BL, A64_ADRP_X0, A64_LDR_X0_X0, A64_RET])
        };
        let s_text = o_app.sec(".text", AX, 16, &code);
        let _s_ro = o_app.sec(".rodata", SHF_ALLOC, 8, b"GLIBC_RODATA_CONST\0");
        let s_data = o_app.sec(".data", WA, 8, &[0u8; 12 * 8]);
        let s_bss = o_app.nobits(".bss", WA, 16, 64);
        let s_tdata = o_app.sec(".tdata", WAT, 8, &[1, 0, 0, 0]);
        let s_tbss = o_app.nobits(".tbss", WAT, 8, 8);

        o_app.def("_start", STB_GLOBAL, STT_FUNC, s_text, 0, code.len() as u64);
        o_app.def("errno_tls", STB_GLOBAL, STT_TLS, s_tdata, 0, 4);
        o_app.def("locale_tbss", STB_GLOBAL, STT_TLS, s_tbss, 0, 8);
        o_app.def("recorded_table", STB_GLOBAL, STT_OBJECT, s_data, 0, 12 * 8);
        let bss_anchor = o_app.def("bss_anchor", STB_GLOBAL, STT_OBJECT, s_bss, 0, 64);

        let ifunc_u = o_app.undef("memcpy_ifunc", STB_GLOBAL);
        let weak_lc = def_tls_undef(&mut o_app, "_nl_current_LC_CTYPE", STB_WEAK, STV_HIDDEN);
        if x86 {
            o_app.reloc(s_text, 1, ifunc_u, R_X86_64_PLT32, -4);
            o_app.reloc(s_text, 8, weak_lc, R_X86_64_GOTTPOFF, -4);
        } else {
            o_app.reloc(s_text, 0, ifunc_u, R_AARCH64_CALL26, 0);
            o_app.reloc(s_text, 4, weak_lc, R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21, 0);
            o_app.reloc(s_text, 8, weak_lc, R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC, 0);
        }

        let slot_names = [
            "__rela_iplt_start",
            "__rela_iplt_end",
            "_IO_file_jumps",
            "etext",
            "_etext",
            "__etext",
            "edata",
            "_edata",
            "__bss_start",
            "_end",
            "end",
        ];
        for (idx, sym_name) in slot_names.iter().enumerate() {
            let u = o_app.undef(sym_name, STB_GLOBAL);
            if sym_name.starts_with("__rela_iplt_") {
                o_app.set_visibility(u, STV_HIDDEN);
            }
            o_app.reloc(s_data, (idx * 8) as u64, u, abs64, 0);
        }
        o_app.reloc(s_data, 11 * 8, bss_anchor, abs64, 0);

        let (_, elf) = link_ok(
            &[raw("app.o", o_app.build()), raw("libc.a", ar)],
            &LinkerConfig {
                gc_sections: true,
                icf: IcfMode::Safe,
                undefined_symbols: vec!["recorded_table".to_string()],
                ..LinkerConfig::default()
            },
        );

        // Verify IFUNC static machinery (`.iplt`, `.igot.plt`, `.rela.iplt`, `ELFOSABI_GNU`).
        assert_eq!(elf.osabi(), ELFOSABI_GNU);
        let rela_iplt = elf.sec(".rela.iplt").expect(".rela.iplt");
        assert_eq!(rela_iplt.size, 24);
        let table_vma = elf.sym("recorded_table").value;
        assert_eq!(elf.u64_at(table_vma), rela_iplt.addr);
        assert_eq!(elf.u64_at(table_vma + 8), rela_iplt.addr + rela_iplt.size);

        // Verify companion archive extraction populated `_IO_file_jumps` with `_IO_file_doallocate`.
        let jumps_vma = elf.u64_at(table_vma + 16);
        assert_eq!(jumps_vma, elf.sym("_IO_file_jumps").value);
        assert_eq!(elf.u64_at(jumps_vma), elf.sym("_IO_file_doallocate").value);

        // Verify segment boundary symbols (`etext`, `_etext`, `__etext`, `edata`, `_edata`,
        // `__bss_start`, `_end`, `end`).
        let rx_load = elf
            .phdrs
            .iter()
            .find(|p| p.p_type == PT_LOAD && (p.flags & PF_X) != 0)
            .expect("RX PT_LOAD");
        let rw_load = elf
            .phdrs
            .iter()
            .find(|p| p.p_type == PT_LOAD && (p.flags & PF_W) != 0)
            .expect("RW PT_LOAD");
        let bss_sec = elf.sec(".bss").expect(".bss");

        let v_etext = elf.u64_at(table_vma + 24);
        let v_u_etext = elf.u64_at(table_vma + 32);
        let v_uu_etext = elf.u64_at(table_vma + 40);
        let v_edata = elf.u64_at(table_vma + 48);
        let v_u_edata = elf.u64_at(table_vma + 56);
        let v_bss_start = elf.u64_at(table_vma + 64);
        let v_u_end = elf.u64_at(table_vma + 72);
        let v_end = elf.u64_at(table_vma + 80);

        assert_eq!(v_etext, rx_load.vaddr + rx_load.filesz);
        assert_eq!(v_etext, v_u_etext);
        assert_eq!(v_etext, v_uu_etext);
        assert_eq!(v_edata, rw_load.vaddr + rw_load.filesz);
        assert_eq!(v_edata, v_u_edata);
        assert_eq!(v_bss_start, bss_sec.addr);
        assert_eq!(v_end, bss_sec.addr + bss_sec.size);
        assert_eq!(v_end, v_u_end);
        assert!(v_etext < v_edata && v_edata <= v_bss_start && v_bss_start < v_end);
    }

    // Verify `PROVIDE(...)` semantics:
    // (a) unreferenced `etext` / `edata` / `_end` are NOT emitted into `.symtab`,
    // (b) user-defined `etext` / `edata` / `end` win over linker-provided defaults, and
    // (c) weak undefined `etext` / `_end` in `-pie` emit `R_AARCH64_RELATIVE` relocations!
    let mut o_plain = ObjBuilder::aarch64();
    let s_pt = o_plain.sec(".text", AX, 4, &a64(&[A64_RET]));
    o_plain.def("_start", STB_GLOBAL, STT_FUNC, s_pt, 0, 4);
    let (_, plain_elf) = link_ok(&[raw("plain.o", o_plain.build())], &LinkerConfig::default());
    for sym in ["etext", "_etext", "__etext", "edata", "_edata", "__bss_start", "_end", "end"] {
        assert!(
            plain_elf.try_sym(sym).is_none(),
            "unreferenced PROVIDE symbol `{sym}` must not pollute .symtab"
        );
    }

    let mut o_override = ObjBuilder::aarch64();
    let s_ot = o_override.sec(".text", AX, 4, &a64(&[A64_RET]));
    let s_od = o_override.sec(".data", WA, 8, &[0u8; 24]);
    o_override.def("_start", STB_GLOBAL, STT_FUNC, s_ot, 0, 4);
    let custom_etext = o_override.def("etext", STB_GLOBAL, STT_OBJECT, s_od, 0, 8);
    let custom_edata = o_override.def("edata", STB_GLOBAL, STT_OBJECT, s_od, 8, 8);
    let custom_end = o_override.def("end", STB_GLOBAL, STT_OBJECT, s_od, 16, 8);
    o_override.reloc(s_od, 0, custom_etext, R_AARCH64_ABS64, 0);
    o_override.reloc(s_od, 8, custom_edata, R_AARCH64_ABS64, 0);
    o_override.reloc(s_od, 16, custom_end, R_AARCH64_ABS64, 0);
    let (_, ov_elf) = link_ok(&[raw("ov.o", o_override.build())], &LinkerConfig::default());
    let od_vma = ov_elf.sec(".data").unwrap().addr;
    assert_eq!(ov_elf.sym("etext").value, od_vma);
    assert_eq!(ov_elf.sym("edata").value, od_vma + 8);
    assert_eq!(ov_elf.sym("end").value, od_vma + 16);

    let mut o_pie = ObjBuilder::aarch64();
    let s_piet = o_pie.sec(".text", AX, 4, &a64(&[A64_RET]));
    let s_pied = o_pie.sec(".data", WA, 8, &[0u8; 16]);
    o_pie.def("_start", STB_GLOBAL, STT_FUNC, s_piet, 0, 4);
    let w_etext = o_pie.undef("etext", STB_WEAK);
    o_pie.set_visibility(w_etext, STV_HIDDEN);
    let w_ehdr = o_pie.undef("__ehdr_start", STB_WEAK);
    o_pie.set_visibility(w_ehdr, STV_HIDDEN);
    o_pie.reloc(s_pied, 0, w_etext, R_AARCH64_ABS64, 0);
    o_pie.reloc(s_pied, 8, w_ehdr, R_AARCH64_ABS64, 0);
    let (_, pie_elf) = link_ok(
        &[raw("pie_bounds.o", o_pie.build())],
        &LinkerConfig {
            output_kind: OutputKind::PieExec,
            ..LinkerConfig::default()
        },
    );
    let relas = pie_elf.relas(".rela.dyn");
    assert_eq!(
        relas.iter().filter(|r| r.r_type == R_AARCH64_RELATIVE).count(),
        2,
        "weak hidden references to image-relative linker-defined symbols in -pie must receive R_AARCH64_RELATIVE"
    );
}

// ============================================================
// 2. Live `glibc` `libc.a` `-static` Differential & Execution Tests
// ============================================================

const LIVE_STATIC_GLIBC_C: &str = r#"
#define _GNU_SOURCE
#include <ctype.h>
#include <locale.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern char etext[], _etext[], __etext[];
extern char edata[], _edata[];
extern char __bss_start[];
extern char _end[], end[];

extern __thread int unsatisfied_weak_tls __attribute__((weak, tls_model("initial-exec")));
extern int forced_by_u_flag(void) __attribute__((weak));

static __thread int tls_counter = 100;
static __thread long tls_bss_acc;
static volatile int weak_tls_guard = 0;
static int init_data_var = 7;
static int bss_array[64];

static pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t once_ctrl = PTHREAD_ONCE_INIT;
static int once_ran = 0;
static int shared_sum = 0;

static void init_once_fn(void) {
    once_ran += 1;
}

static void *worker(void *arg) {
    int id = (int)(intptr_t)arg;
    pthread_once(&once_ctrl, init_once_fn);
    if (tls_counter != 100 || tls_bss_acc != 0) {
        return (void *)(intptr_t)-1;
    }
    tls_counter += id;
    tls_bss_acc = tls_counter * 2;
    char *buf = malloc(128);
    if (!buf) return (void *)(intptr_t)-2;
    memcpy(buf, "thread_ifunc_memcpy_test", 25);
    size_t len = strlen(buf);
    free(buf);
    pthread_mutex_lock(&mtx);
    shared_sum += (int)tls_bss_acc + (int)len;
    pthread_mutex_unlock(&mtx);
    return (void *)(intptr_t)0;
}

int main(void) {
    setlocale(LC_ALL, "C");
    if (!isalpha('A') || tolower('Z') != 'z') return 10;

    // Force an unsatisfied weak undefined TLS IE relocation into `.text` + `.got`
    // (guarded by `weak_tls_guard == 0`, matching glibc's `_nl_current_LC_*_used` idiom).
    if (weak_tls_guard) {
        return unsatisfied_weak_tls;
    }

    uintptr_t p_main = (uintptr_t)&main;
    uintptr_t p_etext = (uintptr_t)etext;
    uintptr_t p_edata = (uintptr_t)edata;
    uintptr_t p_bss_start = (uintptr_t)__bss_start;
    uintptr_t p_end = (uintptr_t)_end;
    if (etext != _etext || etext != __etext) return 11;
    if (edata != _edata) return 12;
    if (_end != end) return 13;
    if (!(p_main < p_etext && p_etext <= (uintptr_t)&init_data_var && (uintptr_t)&init_data_var < p_edata)) return 14;
    if (!(p_edata <= p_bss_start && p_bss_start <= (uintptr_t)bss_array && (uintptr_t)bss_array < p_end)) return 15;

    char *p = calloc(1, 256);
    if (!p) return 16;
    const char *msg = "STATIC_GLIBC_IFUNC_AND_MALLOC_OK";
    memcpy(p, msg, strlen(msg) + 1);
    p = realloc(p, 512);
    if (strcmp(p, msg) != 0) return 17;
    free(p);

    pthread_t t1, t2;
    if (pthread_create(&t1, NULL, worker, (void *)(intptr_t)5) != 0) return 18;
    if (pthread_create(&t2, NULL, worker, (void *)(intptr_t)9) != 0) return 19;
    void *r1 = NULL, *r2 = NULL;
    pthread_join(t1, &r1);
    pthread_join(t2, &r2);
    if ((intptr_t)r1 != 0 || (intptr_t)r2 != 0) return 20;
    if (tls_counter != 100 || tls_bss_acc != 0) return 21;
    if (once_ran != 1 || shared_sum != 476) return 22;

    int u_val = forced_by_u_flag ? forced_by_u_flag() : 0;
    char formatted[96];
    snprintf(formatted, sizeof(formatted), "STATIC_GLIBC_OK %d u=%d sum=%d", 42, u_val, shared_sum);
    printf("%s\n", formatted);
    return 0;
}
"#;

const LIVE_U_HOOK_C: &str = "int forced_by_u_flag(void) { return 77; }\n";

struct StaticGlibcFiles {
    libc_dir: PathBuf,
    crt1: PathBuf,
    crti: PathBuf,
    crtn: PathBuf,
    crtbegin_t: PathBuf,
    crtend: PathBuf,
    libgcc_dir: PathBuf,
    libgcc_eh_dir: PathBuf,
}

fn elf_machine_of_object_or_archive(path: &Path) -> Option<u16> {
    let bytes = fs::read(path).ok()?;
    if bytes.len() >= 20 && bytes.starts_with(&ELFMAG) {
        return Some(rd16(&bytes, 18));
    }
    if bytes.starts_with(b"!<arch>\n") {
        let mut pos = 8usize;
        while pos + 60 <= bytes.len() {
            let name = std::str::from_utf8(&bytes[pos..pos + 16]).ok()?.trim();
            let sz_str = std::str::from_utf8(&bytes[pos + 48..pos + 58]).ok()?.trim();
            let sz: usize = sz_str.parse().ok()?;
            let data_start = pos + 60;
            let data_end = data_start.checked_add(sz)?;
            if data_end > bytes.len() {
                break;
            }
            if name != "/" && name != "//" && name != "/SYM64/" && sz >= 20 && bytes[data_start..data_start + 4] == ELFMAG {
                return Some(rd16(&bytes, data_start + 18));
            }
            pos = data_end + (sz & 1);
        }
    }
    None
}

fn locate_static_glibc(tc: &Toolchain, want_machine: u16) -> Option<StaticGlibcFiles> {
    if std::env::var_os("GPUCC_PURE_SANDBOX").is_some() {
        return None;
    }
    let print_file = |name: &str| -> PathBuf {
        PathBuf::from(run_ok(&tc.cc, &[&format!("--print-file-name={name}")]).trim())
    };
    let crtbegin_t = print_file("crtbeginT.o");
    let crtend = print_file("crtend.o");
    let libgcc = print_file("libgcc.a");
    let libgcc_eh = print_file("libgcc_eh.a");
    if !crtbegin_t.is_file() || !crtend.is_file() || !libgcc.is_file() || !libgcc_eh.is_file() {
        return None;
    }

    // 1. Check compiler's own `--print-file-name=libc.a`.
    let mut candidate_dirs: Vec<PathBuf> = Vec::new();
    let cc_libc_a = print_file("libc.a");
    if cc_libc_a.is_file()
        && let Some(parent) = cc_libc_a.parent()
    {
        candidate_dirs.push(parent.to_path_buf());
    }

    // 2. Scan `/nix/store/*glibc*/lib` for a matching-architecture `libc.a` + `crt1.o`.
    if let Ok(entries) = fs::read_dir("/nix/store") {
        let mut nix_dirs: Vec<PathBuf> = entries
            .flatten()
            .filter_map(|e| {
                let name = e.file_name();
                let s = name.to_str()?;
                if s.contains("glibc") && !s.ends_with(".drv") {
                    let lib = e.path().join("lib");
                    if lib.join("libc.a").is_file() && lib.join("crt1.o").is_file() {
                        return Some(lib);
                    }
                }
                None
            })
            .collect();
        nix_dirs.sort();
        candidate_dirs.extend(nix_dirs);
    }

    for dir in candidate_dirs {
        let libc_a = dir.join("libc.a");
        let crt1 = dir.join("crt1.o");
        let crti = dir.join("crti.o");
        let crtn = dir.join("crtn.o");
        if libc_a.is_file()
            && crt1.is_file()
            && crti.is_file()
            && crtn.is_file()
            && elf_machine_of_object_or_archive(&libc_a) == Some(want_machine)
            && elf_machine_of_object_or_archive(&crt1) == Some(want_machine)
        {
            return Some(StaticGlibcFiles {
                libc_dir: dir,
                crt1,
                crti,
                crtn,
                crtbegin_t,
                crtend,
                libgcc_dir: libgcc.parent().unwrap().to_path_buf(),
                libgcc_eh_dir: libgcc_eh.parent().unwrap().to_path_buf(),
            });
        }
    }
    None
}

fn run_live_static_glibc_differential(test: &str, tc: Toolchain) {
    let want_machine = if tc.x86 { EM_X86_64 } else { EM_AARCH64 };
    let Some(glibc) = locate_static_glibc(&tc, want_machine) else {
        eprintln!(
            "[SKIP] {test}: no matching static glibc `libc.a` + CRT objects found for {}",
            tc.tag
        );
        return;
    };
    let ar_tool = if tc.x86 {
        if common::tool_on_path("x86_64-unknown-linux-gnu-ar") {
            "x86_64-unknown-linux-gnu-ar".to_string()
        } else if common::tool_on_path("ar") {
            "ar".to_string()
        } else {
            eprintln!("[SKIP] {test}: no `ar` tool on $PATH");
            return;
        }
    } else if common::tool_on_path("ar") {
        "ar".to_string()
    } else {
        eprintln!("[SKIP] {test}: no `ar` tool on $PATH");
        return;
    };

    let dir = tc.dir("live_glibc_static");
    let app_obj = tc.compile(&dir, "torture", LIVE_STATIC_GLIBC_C, &["-fno-pie"]);
    let hook_obj = tc.compile(&dir, "u_hook", LIVE_U_HOOK_C, &["-fno-pie"]);
    let hook_ar = dir.join("libuhook.a");
    let _ = fs::remove_file(&hook_ar);
    run_ok(&ar_tool, &["rcs", s(&hook_ar), s(&hook_obj)]);

    let build_link_args = |out_bin: &Path, extra_flags: &[&str]| -> Vec<String> {
        let mut args: Vec<String> = vec![
            "-static".to_string(),
            "-u".to_string(),
            "forced_by_u_flag".to_string(),
        ];
        args.extend(extra_flags.iter().map(|f| (*f).to_string()));
        args.extend([
            "-o".to_string(),
            s(out_bin).to_string(),
            s(&glibc.crt1).to_string(),
            s(&glibc.crti).to_string(),
            s(&glibc.crtbegin_t).to_string(),
            format!("-L{}", glibc.libgcc_dir.display()),
            format!("-L{}", glibc.libgcc_eh_dir.display()),
            format!("-L{}", glibc.libc_dir.display()),
            s(&app_obj).to_string(),
            s(&hook_ar).to_string(),
            "--start-group".to_string(),
            "-lgcc".to_string(),
            "-lgcc_eh".to_string(),
            "-lc".to_string(),
            "--end-group".to_string(),
            s(&glibc.crtend).to_string(),
            s(&glibc.crtn).to_string(),
        ]);
        args
    };

    let expected_stdout = "STATIC_GLIBC_OK 42 u=77 sum=476\n";

    // Reference link & execution via GNU `ld` when available.
    if let Some(ref gnu_ld_bin) = tc.gnu_ld {
        let gnu_out = dir.join("torture_gnu_ld");
        let gnu_args = build_link_args(&gnu_out, &[]);
        run_ok(gnu_ld_bin, &as_strs(&gnu_args));
        if let Some((code, stdout)) = tc.run(test, &gnu_out, &[], false) {
            assert_eq!(code, Some(0), "GNU ld static binary exit code");
            assert_eq!(stdout, expected_stdout, "GNU ld static binary stdout");
        }
    }

    // `gpucc-ld` link & execution in both standard and `--gc-sections --eh-frame-hdr --build-id=sha1` modes!
    for (label, extra) in [
        ("default", &[][..]),
        (
            "gc_eh_buildid",
            &["--gc-sections", "--eh-frame-hdr", "--build-id=sha1"][..],
        ),
    ] {
        let gpucc_out = dir.join(format!("torture_gpucc_{label}"));
        let args = build_link_args(&gpucc_out, extra);
        gpucc_ld(&as_strs(&args));

        let elf = Elf::parse(&fs::read(&gpucc_out).unwrap());
        assert_eq!(elf.e_type(), ET_EXEC);
        assert!(
            elf.phdrs.iter().all(|p| p.p_type != PT_INTERP && p.p_type != PT_DYNAMIC),
            "static executable must have no PT_INTERP or PT_DYNAMIC"
        );
        assert!(
            elf.phdrs.iter().any(|p| p.p_type == PT_TLS),
            "static glibc executable must emit PT_TLS"
        );
        let stack = elf
            .phdrs
            .iter()
            .find(|p| p.p_type == PT_GNU_STACK)
            .expect("PT_GNU_STACK");
        assert_eq!(stack.flags, PF_R | PF_W, "non-executable PT_GNU_STACK");
        if extra.contains(&"--eh-frame-hdr") {
            assert!(elf.phdrs.iter().any(|p| p.p_type == PT_GNU_EH_FRAME));
            assert_eq!(BuildIdStyle::Sha1.note_section_size(), Some(36));
            assert!(elf.sec(".note.gnu.build-id").is_some());
        }
        // glibc multiarch string routines (`memcpy` / `strlen` / `strcmp`) use static IFUNCs!
        assert_eq!(elf.osabi(), ELFOSABI_GNU);
        assert!(elf.sec(".rela.iplt").is_some());
        assert!(elf.sec(".iplt").is_some());
        assert!(elf.sec(".igot.plt").is_some());
        // Verify segment boundary symbols exist and follow segment ordering.
        assert_eq!(elf.sym("etext").value, elf.sym("_etext").value);
        assert_eq!(elf.sym("etext").value, elf.sym("__etext").value);
        assert_eq!(elf.sym("edata").value, elf.sym("_edata").value);
        assert_eq!(elf.sym("_end").value, elf.sym("end").value);

        if let Some((code, stdout)) = tc.run(test, &gpucc_out, &[], false) {
            assert_eq!(code, Some(0), "gpucc-ld ({label}) static binary exit code");
            assert_eq!(stdout, expected_stdout, "gpucc-ld ({label}) static binary stdout");
        }
    }
}

#[test]
fn live_aarch64_static_glibc_printf_malloc_ifunc_tls_pthreads_vs_gnu_ld() {
    let test = "live_aarch64_static_glibc_printf_malloc_ifunc_tls_pthreads_vs_gnu_ld";
    let Some(tc) = Toolchain::host_aarch64(SUITE, test) else {
        return;
    };
    run_live_static_glibc_differential(test, tc);
}

#[test]
fn live_x86_64_static_glibc_printf_malloc_ifunc_tls_pthreads_qemu_vs_gnu_ld() {
    let test = "live_x86_64_static_glibc_printf_malloc_ifunc_tls_pthreads_qemu_vs_gnu_ld";
    let Some(tc) = Toolchain::x86_64(SUITE, test) else {
        return;
    };
    run_live_static_glibc_differential(test, tc);
}
