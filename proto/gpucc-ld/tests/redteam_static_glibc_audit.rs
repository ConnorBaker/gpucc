//! Red-Team Adversarial Audit Suite for Static `glibc` `libc.a` Linking (`ccf79c9..267bb22`):
//!
//! 1. **TRAP 1 — Multi-Hop `.symtab`-Only `SHN_UNDEF` Archive Extraction With & Without
//!    `--start-group` / `--end-group` and `--whole-archive`**:
//!    - 3-hop chain `main.o -> liba.a(a1.o) -> libb.a(b1.o) -> liba.a(a2.o)` via `.symtab`-only
//!      `STB_GLOBAL` `SHN_UNDEF` (`0` relocations):
//!      * Inside `--start-group liba.a libb.a --end-group` (and `-( ... -)`, GNU linker script
//!        `GROUP ( ... )`, and `LinkerConfig::input_groups`): `a2.o` MUST be extracted.
//!      * Outside `--start-group` (`main.o liba.a libb.a` single-pass, `INPUT ( ... )`, and
//!        `liba.a main.o` archive-before-object): positional archive ordering matches GNU `ld.bfd`.
//!      * `STB_WEAK` `SHN_UNDEF` (relocation-referenced or `.symtab`-only) NEVER extracts an
//!        archive member, and an unextracted `.a` candidate never corrupts `WeakUndefined` into a
//!        load-biased `R_*_RELATIVE` relocation in `-pie` / `-shared`.
//!      * Extracted archive members carrying `.init_array` (`SHT_INIT_ARRAY`) keep their
//!        `.init_array` root and referenced constructors alive under `--gc-sections`.
//!
//! 2. **TRAP 2 — `-u <sym>` / `--undefined=<sym>` With Unsatisfied Symbol, Archive Symbol +
//!    `--gc-sections`, and Version Scripts**:
//!    - `-u missing_sym` with and without `-z defs` across `-static`, `-pie`, dynamic `ET_EXEC`,
//!      and `-shared`: enters `STB_GLOBAL` `SHN_UNDEF` `missing_sym` into `.symtab` without
//!      failing the link, matching GNU `ld.bfd`.
//!    - `-u dso_fn` against `--as-needed` vs `--no-as-needed` `.so` inputs matches GNU `ld.bfd`
//!      (`.symtab`, `.dynsym`, and `DT_NEEDED`).
//!    - `-u keep_me` pulling `keep_me` from an archive under `--gc-sections` where `keep_me`
//!      transitively calls `helper_in_another_archive`, with and without `--version-script`.
//!
//! 3. **TRAP 3 — Unsatisfied Weak Undefined TLS (`extern __thread int w __attribute__((weak));`)**:
//!    - `Initial-Exec`, `Global-Dynamic` (`TLSDESC` / `gnu2` and traditional `TLSGD`), and
//!      `Local-Exec` (`TLSLE` / `TPOFF32`, including non-zero signed addends and `-pie` /
//!      dynamic `ET_EXEC` executables), both WITH `PT_TLS` and WITHOUT `PT_TLS`, and when an
//!      unextracted `.a` archive defines `w`.
//!    - Live ARM64 & `qemu-x86_64` execution comparing `ld.bfd -static` vs `gpucc-ld -static`,
//!      plus `-pie` and dynamic `ET_EXEC` verification (`&w == NULL` under `TLSDESC` via `ld.so`).
//!
//! 4. **TRAP 4 — `PROVIDE` Boundary Symbols (`etext`, `_etext`, `__etext`, `edata`, `_edata`,
//!    `__bss_start`, `_end`, `end`) Edge Cases**:
//!    - Strong and weak user overrides win with zero multiple-definition error and remain
//!      properly exported / preemptible in `-shared` and `--export-dynamic`.
//!    - Monotonic `0 < etext <= edata <= __bss_start <= _end` across binaries with no `.data`,
//!      no `.bss`, `.rodata`-only, and custom trailing `SHT_NOBITS` sections.
//!    - Live `-pie` ASLR relocation of boundary addresses stored in `.data` pointer initializers
//!      and PC-relative code loads on ARM64 & `qemu-x86_64`.
//!
//! 5. **TRAP 5 — Static C++ Exception Unwinding (`crtbeginT.o` + `libstdc++.a` + `libgcc_eh.a` +
//!    `libc.a`)**:
//!    - Pure-sandbox verification of `crtbeginT.o` `0`-byte `.eh_frame` (`__EH_FRAME_BEGIN__`) +
//!      `crtend.o` 4-byte terminator (`__FRAME_END__`) + x86-64 `-fno-pie` `R_X86_64_32` /
//!      `R_X86_64_32S` `DW_EH_PE_udata4` / `DW_EH_PE_sdata4` CIE personality & LSDA encodings.
//!    - Live `g++ -O2 -fno-pie` + `gpucc-ld -static` C++ `throw`/`catch` (`int` +
//!      `std::runtime_error`) + RAII destructors + `pthread_create` + `std::printf` differential
//!      execution on ARM64 and `qemu-x86_64` (default and `--gc-sections --eh-frame-hdr`).

mod common;

use std::fs;
use std::path::{Path, PathBuf};

use common::elfkit::*;
use gpucc_ehframe::{EhFrameHdr, parse_eh_frame};
use gpucc_ld::elf::*;
use gpucc_ld::{
    BuildIdStyle, LinkOutput, LinkerConfig, OutputKind, RawInput, VersionScript, link_raw_inputs,
};

const SUITE: &str = "gpucc-ld-redteam-static-glibc";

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

fn add_typed_sec(
    o: &mut ObjBuilder,
    name: &str,
    sh_type: u32,
    sh_flags: u64,
    align: u64,
    data: &[u8],
) -> usize {
    o.secs.push(ObjSec {
        name: name.to_string(),
        sh_type,
        sh_flags,
        align,
        data: data.to_vec(),
        nobits_size: 0,
        relocs: Vec::new(),
    });
    o.secs.len() - 1
}

// ============================================================
// TRAP 1 — Multi-Hop `.symtab`-Only `SHN_UNDEF` Archive Extraction
// ============================================================

#[test]
fn trap1_three_hop_symtab_undef_group_vs_positional_weak_and_init_array_gc() {
    for (idx_arch, (x86, abs64_rel, call_rel, call_add, got_rel, got_add, rel_dyn_ty)) in [
        (
            false,
            R_AARCH64_ABS64,
            R_AARCH64_CALL26,
            0i64,
            R_AARCH64_ADR_GOT_PAGE,
            0i64,
            R_AARCH64_RELATIVE,
        ),
        (
            true,
            R_X86_64_64,
            R_X86_64_PLT32,
            -4i64,
            R_X86_64_GOTPCREL,
            -4i64,
            R_X86_64_RELATIVE,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let machine = if x86 { EM_X86_64 } else { EM_AARCH64 };
        let ret = if x86 { vec![0xc3] } else { a64(&[A64_RET]) };
        let call_seq = if x86 {
            vec![0xe8, 0, 0, 0, 0, 0xc3]
        } else {
            a64(&[A64_BL, A64_RET])
        };
        let call_off = if x86 { 1u64 } else { 0u64 };

        // `main.o`: `_start` calls `sym_a1`, has relocation-referenced `STB_WEAK` `UND weak_reloc`,
        // and `.symtab`-only `STB_WEAK` `UND weak_symtab_only`.
        let mut o_main = ObjBuilder::new(machine);
        let s_start = o_main.sec(".text._start", AX, 4, &call_seq);
        let s_ro = o_main.sec(".rodata.weak", SHF_ALLOC, 8, &[0u8; 8]);
        o_main.def("_start", STB_GLOBAL, STT_FUNC, s_start, 0, call_seq.len() as u64);
        o_main.def("ro_weak_slot", STB_GLOBAL, STT_OBJECT, s_ro, 0, 8);
        let u_a1 = o_main.undef("sym_a1", STB_GLOBAL);
        o_main.reloc(s_start, call_off, u_a1, call_rel, call_add);
        let u_weak_rel = o_main.undef("weak_reloc_sym", STB_WEAK);
        o_main.reloc(s_ro, 0, u_weak_rel, abs64_rel, 0);
        o_main.undef("weak_symtab_only_sym", STB_WEAK);

        // `a1.o` (in `liba.a`): defines `sym_a1`, carries `.symtab`-only `STB_GLOBAL` `SHN_UNDEF`
        // for `sym_b` (0 relocations!).
        let mut o_a1 = ObjBuilder::new(machine);
        let s_a1 = o_a1.sec(".text.a1", AX, 4, &ret);
        o_a1.def("sym_a1", STB_GLOBAL, STT_FUNC, s_a1, 0, ret.len() as u64);
        o_a1.undef("sym_b", STB_GLOBAL);

        // `a2.o` (placed FIRST in `liba.a` before `a1.o`!): defines `sym_a2`, PLUS an
        // `SHT_INIT_ARRAY` `.init_array` pointing to `a2_init_ctor` (must survive `--gc-sections`!),
        // PLUS `a2_dead_fn` (must be pruned by `--gc-sections`!).
        let mut o_a2 = ObjBuilder::new(machine);
        let s_a2 = o_a2.sec(".text.a2", AX, 4, &ret);
        o_a2.def("sym_a2", STB_GLOBAL, STT_FUNC, s_a2, 0, ret.len() as u64);
        let s_ctor = o_a2.sec(".text.a2_ctor", AX, 4, &ret);
        let ctor_sym = o_a2.def("a2_init_ctor", STB_GLOBAL, STT_FUNC, s_ctor, 0, ret.len() as u64);
        let s_ia = add_typed_sec(&mut o_a2, ".init_array", SHT_INIT_ARRAY, WA, 8, &[0u8; 8]);
        o_a2.reloc(s_ia, 0, ctor_sym, abs64_rel, 0);
        let s_dead = o_a2.sec(".text.a2_dead", AX, 4, &ret);
        o_a2.def("a2_dead_fn", STB_GLOBAL, STT_FUNC, s_dead, 0, ret.len() as u64);

        // `b1.o` (in `libb.a`): defines `sym_b`, carries `.symtab`-only `STB_GLOBAL` `SHN_UNDEF`
        // for `sym_a2` (0 relocations!).
        let mut o_b1 = ObjBuilder::new(machine);
        let s_b1 = o_b1.sec(".text.b1", AX, 4, &ret);
        o_b1.def("sym_b", STB_GLOBAL, STT_FUNC, s_b1, 0, ret.len() as u64);
        o_b1.undef("sym_a2", STB_GLOBAL);

        // `b1_reloc.o` (in `libb_reloc.a`): defines `sym_b` and has an actual CALL relocation to `sym_a2`.
        let mut o_b1_rel = ObjBuilder::new(machine);
        let s_b1r = o_b1_rel.sec(".text.b1r", AX, 4, &call_seq);
        o_b1_rel.def("sym_b", STB_GLOBAL, STT_FUNC, s_b1r, 0, call_seq.len() as u64);
        let u_a2 = o_b1_rel.undef("sym_a2", STB_GLOBAL);
        o_b1_rel.reloc(s_b1r, call_off, u_a2, call_rel, call_add);

        // Weak-only members in `libb.a`: MUST NEVER be extracted unless `--whole-archive`!
        let mut o_w1 = ObjBuilder::new(machine);
        let s_w1 = o_w1.sec(".text.w1", AX, 4, &ret);
        o_w1.def("weak_reloc_sym", STB_GLOBAL, STT_FUNC, s_w1, 0, ret.len() as u64);

        let mut o_w2 = ObjBuilder::new(machine);
        let s_w2 = o_w2.sec(".text.w2", AX, 4, &ret);
        o_w2.def("weak_symtab_only_sym", STB_GLOBAL, STT_FUNC, s_w2, 0, ret.len() as u64);

        for with_symtab in [true, false] {
            let liba = build_gnu_archive(
                &[
                    ("a2.o", o_a2.build(), &["sym_a2", "a2_init_ctor", "a2_dead_fn"]),
                    ("a1.o", o_a1.build(), &["sym_a1"]),
                ],
                with_symtab,
            );
            let libb = build_gnu_archive(
                &[
                    ("b1.o", o_b1.build(), &["sym_b"]),
                    ("w1.o", o_w1.build(), &["weak_reloc_sym"]),
                    ("w2.o", o_w2.build(), &["weak_symtab_only_sym"]),
                ],
                with_symtab,
            );
            let libb_reloc = build_gnu_archive(&[("b1r.o", o_b1_rel.build(), &["sym_b"])], with_symtab);

            // 1A. Inside `--start-group liba.a libb.a --end-group` (`input_groups`):
            //     ALL 3 hops (`a1.o -> b1.o -> a2.o`) MUST extract! Without `--gc-sections`,
            //     `sym_a1`, `sym_b`, and `sym_a2` are all retained; with `--gc-sections`,
            //     unreferenced `.text.b1`/`a2_dead_fn` are pruned while `a2.o`'s `.init_array`
            //     root + `a2_init_ctor` MUST survive!
            let (grp_nogc_out, grp_nogc_elf) = link_ok(
                &[
                    raw("main.o", o_main.build()),
                    raw("liba.a", liba.clone()),
                    raw("libb.a", libb.clone()),
                ],
                &LinkerConfig {
                    gc_sections: false,
                    input_groups: vec![None, Some(0), Some(0)],
                    ..LinkerConfig::default()
                },
            );
            assert_eq!(grp_nogc_out.stats.extracted_archive_members, 3);
            assert!(grp_nogc_elf.try_sym("sym_a1").is_some());
            assert!(grp_nogc_elf.try_sym("sym_b").is_some());
            assert!(grp_nogc_elf.try_sym("sym_a2").is_some());

            let (grp_out, grp_elf) = link_ok(
                &[
                    raw("main.o", o_main.build()),
                    raw("liba.a", liba.clone()),
                    raw("libb.a", libb.clone()),
                ],
                &LinkerConfig {
                    gc_sections: true,
                    input_groups: vec![None, Some(0), Some(0)],
                    ..LinkerConfig::default()
                },
            );
            assert_eq!(grp_out.stats.extracted_archive_members, 3);
            assert!(grp_elf.try_sym("sym_a1").is_some());
            assert!(grp_elf.try_sym("sym_b").is_none());
            assert!(
                grp_elf.try_sym("a2_init_ctor").is_some(),
                "extracted archive member's .init_array root must survive --gc-sections"
            );
            assert!(grp_elf.sec(".init_array").is_some());
            assert_eq!(
                grp_elf.u64_at(grp_elf.sec(".init_array").unwrap().addr),
                grp_elf.sym("a2_init_ctor").value
            );
            assert!(
                grp_elf.try_sym("a2_dead_fn").is_none(),
                "unreferenced non-root section in a2.o must be pruned by --gc-sections"
            );
            assert!(grp_elf.try_sym("weak_reloc_sym").is_none());
            assert!(grp_elf.try_sym("weak_symtab_only_sym").is_none());

            // 1B. Outside `--start-group` (`main.o liba.a libb.a` single-pass):
            //     `a1.o` and `b1.o` extract, `a2.o` MUST NOT extract!
            let (sp_out, sp_elf) = link_ok(
                &[
                    raw("main.o", o_main.build()),
                    raw("liba.a", liba.clone()),
                    raw("libb.a", libb.clone()),
                ],
                &LinkerConfig::default(),
            );
            assert_eq!(sp_out.stats.extracted_archive_members, 2);
            assert!(sp_elf.try_sym("sym_a1").is_some());
            assert!(sp_elf.try_sym("sym_b").is_some());
            assert!(
                sp_elf.try_sym("sym_a2").is_none(),
                "single-pass archive ordering without --start-group must not re-scan liba.a"
            );

            // And with a relocation from `b1r.o` to `sym_a2`, single-pass fails with UndefinedSymbol,
            // while `--start-group` succeeds!
            let err = link_raw_inputs(
                &[
                    raw("main.o", o_main.build()),
                    raw("liba.a", liba.clone()),
                    raw("libbr.a", libb_reloc.clone()),
                ],
                &LinkerConfig::default(),
            )
            .expect_err("single-pass cyclic relocation reference without --start-group must fail");
            assert!(err.to_string().contains("sym_a2"), "{err}");

            // Archive placed BEFORE `main.o` (`liba.a main.o`) fails single-pass, succeeds grouped!
            let err_order = link_raw_inputs(
                &[raw("liba.a", liba.clone()), raw("main.o", o_main.build())],
                &LinkerConfig::default(),
            )
            .expect_err("archive before main.o without --start-group must not extract sym_a1");
            assert!(err_order.to_string().contains("sym_a1"), "{err_order}");

            let (ord_grp_out, _) = link_ok(
                &[
                    raw("liba.a", liba.clone()),
                    raw("libb.a", libb.clone()),
                    raw("main.o", o_main.build()),
                ],
                &LinkerConfig {
                    input_groups: vec![Some(0), Some(0), Some(0)],
                    ..LinkerConfig::default()
                },
            );
            assert_eq!(ord_grp_out.stats.extracted_archive_members, 3);

            // 1C. CLI verification of `--start-group`/`--end-group`, `-( ... -)`, GNU linker script
            //     `GROUP ( ... )` vs `INPUT ( ... )`, and `--whole-archive`.
            let dir = test_dir(SUITE, &format!("trap1_cli_{idx_arch}_{with_symtab}"));
            let p_main = dir.join("main.o");
            let p_liba = dir.join("liba.a");
            let p_libb = dir.join("libb.a");
            let p_grp_script = dir.join("group_ab.lds");
            let p_inp_script = dir.join("input_ab.lds");
            fs::write(&p_main, o_main.build()).unwrap();
            fs::write(&p_liba, &liba).unwrap();
            fs::write(&p_libb, &libb).unwrap();
            fs::write(
                &p_grp_script,
                format!("GROUP ( {} {} )\n", p_liba.display(), p_libb.display()),
            )
            .unwrap();
            fs::write(
                &p_inp_script,
                format!("INPUT ( {} {} )\n", p_liba.display(), p_libb.display()),
            )
            .unwrap();

            let out_cli_grp = dir.join("cli_grp");
            gpucc_ld(&[
                s(&p_main),
                "--start-group",
                s(&p_liba),
                s(&p_libb),
                "--end-group",
                "-o",
                s(&out_cli_grp),
            ]);
            let elf_cli_grp = Elf::parse(&fs::read(&out_cli_grp).unwrap());
            assert!(elf_cli_grp.try_sym("sym_a2").is_some());

            let out_lds_grp = dir.join("lds_grp");
            gpucc_ld(&[s(&p_main), s(&p_grp_script), "-o", s(&out_lds_grp)]);
            assert!(Elf::parse(&fs::read(&out_lds_grp).unwrap()).try_sym("sym_a2").is_some());

            let out_lds_inp = dir.join("lds_inp");
            gpucc_ld(&[s(&p_main), s(&p_inp_script), "-o", s(&out_lds_inp)]);
            assert!(Elf::parse(&fs::read(&out_lds_inp).unwrap()).try_sym("sym_a2").is_none());

            let out_wa = dir.join("cli_wa");
            gpucc_ld(&[
                s(&p_main),
                "-u",
                "ro_weak_slot",
                "--whole-archive",
                s(&p_liba),
                s(&p_libb),
                "--no-whole-archive",
                "--gc-sections",
                "-o",
                s(&out_wa),
            ]);
            let elf_wa = Elf::parse(&fs::read(&out_wa).unwrap());
            assert!(elf_wa.try_sym("a2_init_ctor").is_some());
            assert!(elf_wa.try_sym("weak_reloc_sym").is_some());
            assert!(elf_wa.try_sym("weak_symtab_only_sym").is_none());

            // 1D. Regression check (Bug 1B): in `-pie`, a `WeakUndefined` GOT reference to
            //     `weak_reloc_sym` when `libb.a` (unextracted) offers `weak_reloc_sym` MUST stay
            //     `WeakUndefined` (imported via `.dynsym`, NOT turned into `R_*_RELATIVE`!).
            let mut o_pie_weak = ObjBuilder::new(machine);
            let pie_code = if x86 {
                vec![0x48, 0x8b, 0x05, 0, 0, 0, 0, 0xc3]
            } else {
                a64(&[A64_ADRP_X0, A64_LDR_X0_X0, A64_RET])
            };
            let s_pt = o_pie_weak.sec(".text", AX, 4, &pie_code);
            let s_pd = o_pie_weak.sec(".data", WA, 8, &[0u8; 8]);
            o_pie_weak.def("_start", STB_GLOBAL, STT_FUNC, s_pt, 0, pie_code.len() as u64);
            let w_u = o_pie_weak.undef("weak_reloc_sym", STB_WEAK);
            if x86 {
                o_pie_weak.reloc(s_pt, 3, w_u, got_rel, got_add);
            } else {
                o_pie_weak.reloc(s_pt, 0, w_u, got_rel, got_add);
                o_pie_weak.reloc(s_pt, 4, w_u, R_AARCH64_LD64_GOT_LO12_NC, 0);
            }
            o_pie_weak.reloc(s_pd, 0, w_u, abs64_rel, 0);

            let (pie_out, pie_elf) = link_ok(
                &[raw("pie_weak.o", o_pie_weak.build()), raw("libb.a", libb.clone())],
                &LinkerConfig {
                    output_kind: OutputKind::PieExec,
                    ..LinkerConfig::default()
                },
            );
            assert_eq!(pie_out.stats.extracted_archive_members, 0);
            assert!(
                pie_elf.try_dynsym("weak_reloc_sym").is_some(),
                "unextracted archive candidate must not block WeakUndefined from entering .dynsym"
            );
            assert!(
                pie_elf.relas(".rela.dyn").iter().all(|r| r.r_type != rel_dyn_ty),
                "unsatisfied WeakUndefined must never receive an R_*_RELATIVE load-bias relocation!"
            );
        }
    }
}

fn run_trap1_live_differential(test: &str, tc: Toolchain) {
    let Some(ref gnu_ld) = tc.gnu_ld.clone() else {
        eprintln!("[SKIP] {test}: no GNU ld for {}", tc.tag);
        return;
    };
    let ar = if tc.x86 && common::tool_on_path("x86_64-unknown-linux-gnu-ar") {
        "x86_64-unknown-linux-gnu-ar"
    } else if common::tool_on_path("ar") {
        "ar"
    } else {
        eprintln!("[SKIP] {test}: no `ar` tool on $PATH");
        return;
    };
    let dir = tc.dir("trap1_live");

    let main_o = tc.compile(
        &dir,
        "main",
        r#"
        extern int sym_a1(void);
        extern int weak_never_pulled(void) __attribute__((weak));
        int g_ctor_ran = 0;
        void _start(void) {
            int r = sym_a1() + g_ctor_ran + (weak_never_pulled ? weak_never_pulled() : 0);
        #if defined(__aarch64__)
            register long x0 __asm__("x0") = r;
            register long x8 __asm__("x8") = 93;
            __asm__ volatile("svc #0" :: "r"(x0), "r"(x8));
        #elif defined(__x86_64__)
            register long rdi __asm__("rdi") = r;
            register long rax __asm__("rax") = 60;
            __asm__ volatile("syscall" :: "r"(rdi), "r"(rax));
        #endif
            __builtin_unreachable();
        }
        "#,
        &["-ffreestanding", "-fno-pie"],
    );
    let a1_o = tc.compile(
        &dir,
        "a1",
        r#"
        __asm__(".globl sym_b");
        int sym_a1(void) { return 10; }
        "#,
        &["-ffreestanding", "-fno-pie"],
    );
    let a2_o = tc.compile(
        &dir,
        "a2",
        r#"
        extern int g_ctor_ran;
        __attribute__((constructor)) static void a2_ctor(void) { g_ctor_ran += 32; }
        int sym_a2(void) { return 5; }
        "#,
        &["-ffreestanding", "-fno-pie"],
    );
    let b1_o = tc.compile(
        &dir,
        "b1",
        r#"
        __asm__(".globl sym_a2");
        int sym_b(void) { return 20; }
        "#,
        &["-ffreestanding", "-fno-pie"],
    );
    let w_o = tc.compile(
        &dir,
        "w",
        "int weak_never_pulled(void) { return 99; }\n",
        &["-ffreestanding", "-fno-pie"],
    );

    let liba = dir.join("liba.a");
    let libb = dir.join("libb.a");
    let _ = fs::remove_file(&liba);
    let _ = fs::remove_file(&libb);
    run_ok(ar, &["rcs", s(&liba), s(&a2_o), s(&a1_o)]);
    run_ok(ar, &["rcs", s(&libb), s(&b1_o), s(&w_o)]);

    for (label, args, want_syms, forbid_syms) in [
        (
            "grouped_nogc",
            vec![
                "-static",
                s(&main_o),
                "--start-group",
                s(&liba),
                s(&libb),
                "--end-group",
            ],
            &["sym_a1", "sym_b", "sym_a2"][..],
            &["weak_never_pulled"][..],
        ),
        (
            "grouped_gc",
            vec![
                "-static",
                "--gc-sections",
                s(&main_o),
                "--start-group",
                s(&liba),
                s(&libb),
                "--end-group",
            ],
            &["sym_a1"][..],
            &["sym_b", "sym_a2", "weak_never_pulled"][..],
        ),
        (
            "single_pass",
            vec!["-static", s(&main_o), s(&liba), s(&libb)],
            &["sym_a1", "sym_b"][..],
            &["sym_a2", "weak_never_pulled"][..],
        ),
    ] {
        let bfd_out = dir.join(format!("bfd_{label}"));
        let gpu_out = dir.join(format!("gpu_{label}"));
        let mut bfd_args = args.clone();
        bfd_args.extend(["-o", s(&bfd_out)]);
        let mut gpu_args = args;
        gpu_args.extend(["-o", s(&gpu_out)]);

        run_ok(gnu_ld, &bfd_args);
        gpucc_ld(&gpu_args);

        let bfd_elf = Elf::parse(&fs::read(&bfd_out).unwrap());
        let gpu_elf = Elf::parse(&fs::read(&gpu_out).unwrap());
        for sym in want_syms {
            assert!(bfd_elf.try_sym(sym).is_some(), "bfd missing {sym} in {label}");
            assert!(gpu_elf.try_sym(sym).is_some(), "gpucc-ld missing {sym} in {label}");
        }
        for sym in forbid_syms {
            assert!(bfd_elf.try_sym(sym).is_none(), "bfd unexpectedly had {sym} in {label}");
            assert!(
                gpu_elf.try_sym(sym).is_none(),
                "gpucc-ld unexpectedly had {sym} in {label}"
            );
        }
        if label == "grouped_gc" {
            assert!(bfd_elf.sec(".init_array").is_some());
            assert!(gpu_elf.sec(".init_array").is_some());
        }
    }

    // Both `ld.bfd` and `gpucc-ld` must reject `liba.a main.o` outside `--start-group`.
    let (bfd_ok, _, _) = run(
        gnu_ld,
        &["-static", s(&liba), s(&main_o), "-o", s(&dir.join("bad_bfd"))],
    );
    assert!(!bfd_ok);
    gpucc_ld_err(&["-static", s(&liba), s(&main_o), "-o", s(&dir.join("bad_gpu"))]);
}

#[test]
fn trap1_live_aarch64_and_x86_64_vs_gnu_ld() {
    let t_a64 = "trap1_live_aarch64_vs_gnu_ld";
    if let Some(tc) = Toolchain::host_aarch64(SUITE, t_a64) {
        run_trap1_live_differential(t_a64, tc);
    }
    let t_x86 = "trap1_live_x86_64_vs_gnu_ld";
    if let Some(tc) = Toolchain::x86_64(SUITE, t_x86) {
        run_trap1_live_differential(t_x86, tc);
    }
}

// ============================================================
// TRAP 2 — `-u <sym>` / `--undefined=<sym>` Differential Tests
// ============================================================

#[test]
fn trap2_u_undefined_missing_sym_dso_as_needed_gc_and_version_scripts() {
    let mut o_main = ObjBuilder::aarch64();
    let s_start = o_main.sec(".text._start", AX, 4, &a64(&[A64_RET]));
    o_main.def("_start", STB_GLOBAL, STT_FUNC, s_start, 0, 4);

    // 2A. Unsatisfied `-u missing_sym` with & without `-z defs` across StaticExec, PieExec,
    //     DynamicExec, and SharedLib: link succeeds AND enters `UND missing_sym` in `.symtab`!
    for output_kind in [
        OutputKind::StaticExec,
        OutputKind::PieExec,
        OutputKind::DynamicExec,
        OutputKind::SharedLib,
    ] {
        for no_undefined in [false, true] {
            let (_, elf) = link_ok(
                &[raw("main.o", o_main.build())],
                &LinkerConfig {
                    output_kind,
                    no_undefined,
                    undefined_symbols: vec!["missing_sym".to_string()],
                    ..LinkerConfig::default()
                },
            );
            let sym = elf
                .try_sym("missing_sym")
                .unwrap_or_else(|| panic!("missing_sym absent from .symtab in {output_kind:?}"));
            assert_eq!(sym.shndx, SHN_UNDEF);
            assert_eq!(sym.bind(), STB_GLOBAL);
            assert_eq!(sym.st_type(), STT_NOTYPE);
            assert!(
                elf.try_dynsym("missing_sym").is_none(),
                "unsatisfied -u symbol without relocation must not enter .dynsym"
            );
        }
    }

    // 2B. `-u dso_fn` against a shared library `.so` under `--as-needed` vs `--no-as-needed`.
    let mut o_dso = ObjBuilder::aarch64();
    let s_dso = o_dso.sec(".text.dso_fn", AX, 4, &a64(&[A64_RET]));
    o_dso.def("dso_fn", STB_GLOBAL, STT_FUNC, s_dso, 0, 4);
    let (dso_out, _) = link_ok(
        &[raw("dso.o", o_dso.build())],
        &LinkerConfig {
            output_kind: OutputKind::SharedLib,
            soname: Some("libtrap2.so".to_string()),
            ..LinkerConfig::default()
        },
    );

    for (as_needed, want_needed_and_dynsym) in [(true, false), (false, true)] {
        let (out, elf) = link_ok(
            &[raw("main.o", o_main.build()), raw("libtrap2.so", dso_out.bytes.clone())],
            &LinkerConfig {
                output_kind: OutputKind::DynamicExec,
                as_needed,
                undefined_symbols: vec!["dso_fn".to_string()],
                ..LinkerConfig::default()
            },
        );
        let st_sym = elf.sym("dso_fn");
        assert_eq!(st_sym.shndx, SHN_UNDEF);
        assert_eq!(st_sym.bind(), STB_GLOBAL);
        assert_eq!(
            out.stats.needed_shared_libraries == 1,
            want_needed_and_dynsym
        );
        assert_eq!(elf.try_dynsym("dso_fn").is_some(), want_needed_and_dynsym);
    }

    // 2C. `-u keep_me` pulling `keep_me` from `libk.a` under `--gc-sections`, where `keep_me`
    //     transitively calls `helper_in_another_archive` in `libh.a`, WITH version scripts!
    let mut o_keep = ObjBuilder::aarch64();
    let s_keep = o_keep.sec(".text.keep_me", AX, 4, &a64(&[A64_BL, A64_RET]));
    o_keep.def("keep_me", STB_GLOBAL, STT_FUNC, s_keep, 0, 8);
    let u_help = o_keep.undef("helper_in_another_archive", STB_GLOBAL);
    o_keep.reloc(s_keep, 0, u_help, R_AARCH64_CALL26, 0);
    let s_kdead = o_keep.sec(".text.keep_dead", AX, 4, &a64(&[A64_RET]));
    o_keep.def("keep_dead", STB_GLOBAL, STT_FUNC, s_kdead, 0, 4);

    let mut o_help = ObjBuilder::aarch64();
    let s_help = o_help.sec(".text.helper", AX, 4, &a64(&[A64_RET]));
    o_help.def("helper_in_another_archive", STB_GLOBAL, STT_FUNC, s_help, 0, 4);
    let s_hdead = o_help.sec(".text.helper_dead", AX, 4, &a64(&[A64_RET]));
    o_help.def("helper_dead", STB_GLOBAL, STT_FUNC, s_hdead, 0, 4);

    let libk = build_gnu_archive(&[("keep.o", o_keep.build(), &["keep_me", "keep_dead"])], true);
    let libh = build_gnu_archive(
        &[(
            "help.o",
            o_help.build(),
            &["helper_in_another_archive", "helper_dead"],
        )],
        true,
    );

    let vs_hide_all = VersionScript::parse("hide.map", b"{ local: *; };").unwrap();
    let vs_export_keep =
        VersionScript::parse("exp.map", b"V1 { global: keep_me; local: *; };").unwrap();

    for (output_kind, vs, want_dynsym_keep) in [
        (OutputKind::StaticExec, None, false),
        (OutputKind::StaticExec, Some(vs_hide_all.clone()), false),
        (OutputKind::PieExec, Some(vs_hide_all.clone()), false),
        (OutputKind::SharedLib, Some(vs_hide_all), false),
        (OutputKind::SharedLib, Some(vs_export_keep), true),
    ] {
        let (_, elf) = link_ok(
            &[
                raw("main.o", o_main.build()),
                raw("libk.a", libk.clone()),
                raw("libh.a", libh.clone()),
            ],
            &LinkerConfig {
                output_kind,
                gc_sections: true,
                undefined_symbols: vec!["keep_me".to_string()],
                version_script: vs,
                ..LinkerConfig::default()
            },
        );
        assert!(elf.try_sym("keep_me").is_some());
        assert!(elf.try_sym("helper_in_another_archive").is_some());
        assert!(elf.try_sym("keep_dead").is_none());
        assert!(elf.try_sym("helper_dead").is_none());
        assert_eq!(elf.try_dynsym("keep_me").is_some(), want_dynsym_keep);
        assert!(elf.try_dynsym("helper_in_another_archive").is_none());
    }
}

#[test]
fn trap2_live_differential_vs_gnu_ld() {
    let test = "trap2_live_differential_vs_gnu_ld";
    let Some(tc) = Toolchain::host_aarch64(SUITE, test) else {
        return;
    };
    let Some(ref gnu_ld) = tc.gnu_ld.clone() else {
        eprintln!("[SKIP] {test}: no GNU ld");
        return;
    };
    let dir = tc.dir("trap2_live");
    let m_o = tc.compile(&dir, "m", "void _start(void) {}\n", &["-ffreestanding", "-fPIC"]);
    let d_o = tc.compile(&dir, "d", "int dso_fn(void) { return 7; }\n", &["-ffreestanding", "-fPIC"]);
    let libd = dir.join("libd.so");
    run_ok(gnu_ld, &["-shared", s(&d_o), "-o", s(&libd)]);

    for (label, flags) in [
        ("static", vec!["-static", s(&m_o), "-u", "missing_sym"]),
        ("static_zdefs", vec!["-static", "-z", "defs", s(&m_o), "-u", "missing_sym"]),
        ("pie_zdefs", vec!["-pie", "-z", "defs", s(&m_o), "-u", "missing_sym"]),
        ("shared_zdefs", vec!["-shared", "-z", "defs", s(&m_o), "-u", "missing_sym"]),
        ("dyn_as_needed", vec![s(&m_o), "--as-needed", s(&libd), "-u", "dso_fn"]),
        ("dyn_no_as_needed", vec![s(&m_o), "--no-as-needed", s(&libd), "-u", "dso_fn"]),
    ] {
        let bfd_out = dir.join(format!("bfd_{label}"));
        let gpu_out = dir.join(format!("gpu_{label}"));
        let mut bfd_args = flags.clone();
        bfd_args.extend(["-o", s(&bfd_out)]);
        let mut gpu_args = flags;
        gpu_args.extend(["-o", s(&gpu_out)]);

        run_ok(gnu_ld, &bfd_args);
        gpucc_ld(&gpu_args);

        let bfd_elf = Elf::parse(&fs::read(&bfd_out).unwrap());
        let gpu_elf = Elf::parse(&fs::read(&gpu_out).unwrap());
        let target = if label.starts_with("dyn_") {
            "dso_fn"
        } else {
            "missing_sym"
        };
        assert_eq!(
            bfd_elf.try_sym(target).map(|s| (s.shndx, s.bind())),
            gpu_elf.try_sym(target).map(|s| (s.shndx, s.bind())),
            ".symtab mismatch for {label}"
        );
        assert_eq!(
            bfd_elf.try_dynsym(target).is_some(),
            gpu_elf.try_dynsym(target).is_some(),
            ".dynsym mismatch for {label}"
        );
    }
}

// ============================================================
// TRAP 3 — Unsatisfied Weak Undefined TLS (Static, PIE & Dynamic)
// ============================================================

#[test]
fn trap3_synthetic_weak_undef_tls_le_in_pie_dyn_addends_and_unextracted_archive() {
    // 3A. Local-Exec (`TLSLE` / `TPOFF32`) against unsatisfied `WeakUndefined` TLS MUST succeed
    //     in StaticExec, DynamicExec, AND PieExec (including non-zero signed addends!), while
    //     still failing in SharedLib (`-shared`), and MUST work even when an unextracted `.a`
    //     archive on the link line offers `w`!
    for x86 in [false, true] {
        let machine = if x86 { EM_X86_64 } else { EM_AARCH64 };
        let mut o_ar = ObjBuilder::new(machine);
        let s_ar_tls = o_ar.sec(".tdata", WAT, 8, &[9, 0, 0, 0, 8, 0, 0, 0]);
        o_ar.def("w", STB_GLOBAL, STT_TLS, s_ar_tls, 0, 8);
        let ar_with_w = build_gnu_archive(&[("w_tls.o", o_ar.build(), &["w"])], true);

        for with_pt_tls in [true, false] {
            for addend in [0i64, 4i64, -4i64] {
                let mut o = ObjBuilder::new(machine);
                let code = if x86 {
                    vec![0x48, 0x8d, 0x80, 0, 0, 0, 0, 0xc3] // lea w@TPOFF(%rax), %rax; ret
                } else {
                    a64(&[
                        A64_ADD_X1_X1,
                        A64_ADD_X1_X1,
                        A64_ADRP_X0,
                        A64_LDR_X2_X0,
                        A64_ADD_X0_X0,
                        A64_BLR_X2,
                        A64_RET,
                    ])
                };
                let s_text = o.sec(".text", AX, 4, &code);
                o.def("_start", STB_GLOBAL, STT_FUNC, s_text, 0, code.len() as u64);
                if with_pt_tls {
                    let s_td = o.sec(".tdata", WAT, 8, &[123, 0, 0, 0]);
                    o.def("real_tls", STB_GLOBAL, STT_TLS, s_td, 0, 4);
                }
                let w_sym = def_tls_undef(&mut o, "w", STB_WEAK, STV_DEFAULT);
                if x86 {
                    o.reloc(s_text, 3, w_sym, R_X86_64_TPOFF32, addend);
                } else {
                    o.reloc(s_text, 0, w_sym, R_AARCH64_TLSLE_ADD_TPREL_HI12, addend);
                    o.reloc(s_text, 4, w_sym, R_AARCH64_TLSLE_ADD_TPREL_LO12_NC, addend);
                    o.reloc(s_text, 8, w_sym, R_AARCH64_TLSDESC_ADR_PAGE21, 0);
                    o.reloc(s_text, 12, w_sym, R_AARCH64_TLSDESC_LD64_LO12, 0);
                    o.reloc(s_text, 16, w_sym, R_AARCH64_TLSDESC_ADD_LO12, 0);
                    o.reloc(s_text, 20, w_sym, R_AARCH64_TLSDESC_CALL, 0);
                }

                for output_kind in [
                    OutputKind::StaticExec,
                    OutputKind::DynamicExec,
                    OutputKind::PieExec,
                ] {
                    let (out, elf) = link_ok(
                        &[raw("t.o", o.build()), raw("libw.a", ar_with_w.clone())],
                        &LinkerConfig {
                            output_kind,
                            ..LinkerConfig::default()
                        },
                    );
                    assert_eq!(out.stats.extracted_archive_members, 0);
                    let text_vma = elf.sec(".text").unwrap().addr;
                    if x86 {
                        let tls_ph = elf.phdrs.iter().find(|p| p.p_type == PT_TLS);
                        let want = match tls_ph {
                            Some(t) => addend.wrapping_sub((t.vaddr + align_up(t.memsz, t.align)) as i64),
                            None => addend,
                        };
                        assert_eq!(elf.u32_at(text_vma + 3) as i32, want as i32);
                    } else {
                        let clamped = addend.max(0) as u32;
                        assert_eq!(elf.u32_at(text_vma + 4), A64_ADD_X1_X1 | ((clamped & 0xfff) << 10));
                        if output_kind.is_dynamic() {
                            assert!(
                                elf.relas(".rela.dyn")
                                    .iter()
                                    .any(|r| r.r_type == R_AARCH64_TLSDESC),
                                "dynamic/PIE AArch64 TLSDESC against weak undefined TLS must emit R_AARCH64_TLSDESC"
                            );
                            let w_dyn = elf.try_dynsym("w").expect("w in .dynsym");
                            assert_eq!(w_dyn.bind(), STB_WEAK);
                            assert_eq!(w_dyn.st_type(), STT_TLS);
                        } else {
                            assert_eq!(elf.u32_at(text_vma + 8), A64_NOP);
                        }
                    }
                }

                // `-shared` MUST still reject `Local-Exec`!
                assert!(
                    link_raw_inputs(
                        &[raw("t.o", o.build())],
                        &LinkerConfig {
                            output_kind: OutputKind::SharedLib,
                            ..LinkerConfig::default()
                        },
                    )
                    .is_err(),
                    "-shared must reject Local-Exec TLS relocation"
                );
            }
        }
    }
}

fn run_trap3_live_weak_tls_runtime(test: &str, tc: Toolchain) {
    let dir = tc.dir("trap3_live_tls");

    // 1. Freestanding `-static` differential test vs GNU `ld` covering BOTH `PT_TLS` present
    //    (`WITH_REAL_TLS`) AND `PT_TLS` truly absent (`!WITH_REAL_TLS`) across all TLS models!
    let free_src = r#"
        extern __thread int w __attribute__((weak));
        #ifdef WITH_REAL_TLS
        __thread int real_tls = 123;
        #endif

        static unsigned long fake_tcb[16] __attribute__((aligned(64)));

        __attribute__((noinline)) unsigned long addr_of_w(void) {
            return (unsigned long)&w;
        }

        void _start(void) {
            unsigned long tp_val = (unsigned long)&fake_tcb[8];
            fake_tcb[8] = tp_val;
        #if defined(__aarch64__)
            __asm__ volatile("msr tpidr_el0, %0" :: "r"(tp_val));
        #elif defined(__x86_64__)
            register long rax __asm__("rax") = 158;
            register long rdi __asm__("rdi") = 0x1002;
            register long rsi __asm__("rsi") = tp_val;
            __asm__ volatile("syscall" : "+r"(rax) : "r"(rdi), "r"(rsi) : "rcx", "r11", "memory");
        #endif
            unsigned long p = addr_of_w();
            int code = (p == 0) ? 10 : ((p == tp_val) ? 20 : 30);
        #if defined(__aarch64__)
            register long x0 __asm__("x0") = code;
            register long x8 __asm__("x8") = 93;
            __asm__ volatile("svc #0" :: "r"(x0), "r"(x8));
        #elif defined(__x86_64__)
            register long erdi __asm__("rdi") = code;
            register long erax __asm__("rax") = 60;
            __asm__ volatile("syscall" :: "r"(erdi), "r"(erax));
        #endif
            __builtin_unreachable();
        }
    "#;

    let models: &[(&str, &[&str])] = if tc.x86 {
        &[
            ("ie", &["-ftls-model=initial-exec"]),
            ("gd_gnu2", &["-ftls-model=global-dynamic", "-mtls-dialect=gnu2", "-fPIC"]),
            ("gd_gnu", &["-ftls-model=global-dynamic", "-mtls-dialect=gnu", "-fPIC"]),
            ("le", &["-ftls-model=local-exec"]),
        ]
    } else {
        &[
            ("ie", &["-ftls-model=initial-exec"]),
            ("gd_desc", &["-ftls-model=global-dynamic", "-mtls-dialect=desc", "-fPIC"]),
            ("gd_trad", &["-ftls-model=global-dynamic", "-mtls-dialect=trad", "-fPIC"]),
            ("le", &["-ftls-model=local-exec"]),
        ]
    };

    for &(mname, mflags) in models {
        for with_tls in [true, false] {
            let mut cflags = vec![
                "-O2",
                "-ffreestanding",
                "-fno-asynchronous-unwind-tables",
            ];
            cflags.extend_from_slice(mflags);
            if with_tls {
                cflags.push("-DWITH_REAL_TLS");
            }
            let stem = format!("free_{mname}_{with_tls}");
            let obj = tc.compile(&dir, &stem, free_src, &cflags);
            let gpu_bin = dir.join(format!("gpu_{stem}"));
            gpucc_ld(&["-static", s(&obj), "-o", s(&gpu_bin)]);

            let gpu_elf = Elf::parse(&fs::read(&gpu_bin).unwrap());
            assert_eq!(
                gpu_elf.phdrs.iter().any(|p| p.p_type == PT_TLS),
                with_tls,
                "PT_TLS presence mismatch for {stem}"
            );

            let want_code = if !with_tls || (!tc.x86 && mname != "ie") {
                20 // tp_val + 0
            } else {
                30 // BFD static tpoff(0) != 0 when PT_TLS is present
            };

            if let Some((code, _)) = tc.run(test, &gpu_bin, &[], false) {
                assert_eq!(code, Some(want_code), "gpucc-ld freestanding runtime {stem}");
            }

            // Where GNU `ld.bfd` does not crash (BFD segfaults on AArch64 static weak TLSDESC /
            // missing PT_TLS), verify GNU `ld.bfd` produces the exact same runtime exit code & GOT offset!
            if let Some(ref gnu_ld) = tc.gnu_ld {
                let bfd_bin = dir.join(format!("bfd_{stem}"));
                let (bfd_ok, _, _) = run(gnu_ld, &["-static", s(&obj), "-o", s(&bfd_bin)]);
                if bfd_ok {
                    if let Some((bfd_code, _)) = tc.run(test, &bfd_bin, &[], false) {
                        assert_eq!(
                            bfd_code,
                            Some(want_code),
                            "ld.bfd vs gpucc-ld freestanding runtime mismatch for {stem}"
                        );
                    }
                }
            }
        }
    }

    // 2. Dynamic `-pie` and non-PIE `ET_EXEC` links against `libc.so`:
    //    - Verify `&w == NULL` (`0x0`) at runtime under AArch64 `TLSDESC` (`ld.so` `_dl_tlsdesc_undefweak`)!
    //    - Verify `-ftls-model=local-exec` and `-ftls-model=initial-exec` link and execute cleanly
    //      in BOTH `-pie` and dynamic `ET_EXEC`!
    let dyn_src = r#"
        #include <stdint.h>
        #include <stdio.h>
        extern __thread int w __attribute__((weak));
        __thread int real_tls = 123;
        __attribute__((noinline)) int *get_w_ptr(void) { return &w; }
        int main(void) {
            if (real_tls != 123) return 99;
            uintptr_t p = (uintptr_t)get_w_ptr();
            printf("W_PTR=%d\n", p == 0 ? 0 : 1);
            return 0;
        }
    "#;

    let dyn_models: &[(&str, &[&str], bool)] = if tc.x86 {
        &[
            ("gnu2", &["-O2", "-fPIC", "-ftls-model=global-dynamic", "-mtls-dialect=gnu2"], false),
            ("ie", &["-O2", "-fPIC", "-ftls-model=initial-exec"], false),
            ("le", &["-O2", "-fno-pie", "-ftls-model=local-exec"], false),
        ]
    } else {
        &[
            ("desc", &["-O2", "-fPIC", "-ftls-model=global-dynamic", "-mtls-dialect=desc"], true),
            ("ie", &["-O2", "-fPIC", "-ftls-model=initial-exec"], false),
            ("le", &["-O2", "-fno-pie", "-ftls-model=local-exec"], false),
        ]
    };

    for &(mname, cflags, expect_null) in dyn_models {
        let obj = tc.compile(&dir, &format!("dyn_{mname}"), dyn_src, cflags);
        for pie in [true, false] {
            if tc.x86 && pie && mname == "le" {
                continue;
            }
            let out_bin = dir.join(format!("dyn_exe_{mname}_pie_{pie}"));
            let args = tc.glibc_link_args(pie, &[&obj], &dir, &out_bin);
            gpucc_ld(&as_strs(&args));
            if let Some((code, stdout)) = tc.run(test, &out_bin, &[], true) {
                assert_eq!(code, Some(0), "dynamic weak TLS exit code ({mname}, pie={pie})");
                if expect_null {
                    assert_eq!(
                        stdout, "W_PTR=0\n",
                        "TLSDESC weak undefined TLS must resolve &w == NULL via ld.so (pie={pie})"
                    );
                }
            }
        }
    }
}

#[test]
fn trap3_live_aarch64_and_x86_64_weak_undef_tls_runtime() {
    let t_a64 = "trap3_live_aarch64_weak_undef_tls_runtime";
    if let Some(tc) = Toolchain::host_aarch64(SUITE, t_a64) {
        run_trap3_live_weak_tls_runtime(t_a64, tc);
    }
    let t_x86 = "trap3_live_x86_64_weak_undef_tls_runtime";
    if let Some(tc) = Toolchain::x86_64(SUITE, t_x86) {
        run_trap3_live_weak_tls_runtime(t_x86, tc);
    }
}

// ============================================================
// TRAP 4 — `PROVIDE` Boundary Symbols Edge Cases & `-pie` ASLR
// ============================================================

#[test]
fn trap4_provide_overrides_missing_sections_custom_nobits_and_shared_exports() {
    for x86 in [false, true] {
        let machine = if x86 { EM_X86_64 } else { EM_AARCH64 };
        let abs64 = if x86 { R_X86_64_64 } else { R_AARCH64_ABS64 };
        let rel_ty = if x86 {
            R_X86_64_RELATIVE
        } else {
            R_AARCH64_RELATIVE
        };
        let glob_dat_ty = if x86 {
            R_X86_64_GLOB_DAT
        } else {
            R_AARCH64_GLOB_DAT
        };
        let ret = if x86 { vec![0xc3] } else { a64(&[A64_RET]) };

        // 4A. User-defined strong AND weak overrides win in `-static`, `-pie`, AND `-shared`
        //     (with zero multiple-definition error, and proper `.dynsym` export + `GLOB_DAT`
        //     preemptibility in `-shared` — pinning Bug 4A!).
        let mut o_ov = ObjBuilder::new(machine);
        let code = if x86 {
            vec![
                0x48, 0x8b, 0x05, 0, 0, 0, 0, // mov etext@GOTPCREL(%rip), %rax
                0x48, 0x8b, 0x0d, 0, 0, 0, 0, // mov edata@GOTPCREL(%rip), %rcx
                0xc3,
            ]
        } else {
            a64(&[A64_ADRP_X0, A64_LDR_X0_X0, A64_ADRP_X0, A64_LDR_X0_X0, A64_RET])
        };
        let s_t = o_ov.sec(".text", AX, 4, &code);
        let s_d = o_ov.sec(".data", WA, 8, &[77, 0, 0, 0, 88, 0, 0, 0, 99, 0, 0, 0, 11, 0, 0, 0]);
        o_ov.def("_start", STB_GLOBAL, STT_FUNC, s_t, 0, code.len() as u64);
        let sym_etext = o_ov.def("etext", STB_GLOBAL, STT_OBJECT, s_d, 0, 4);
        let sym_edata = o_ov.def("edata", STB_WEAK, STT_OBJECT, s_d, 4, 4);
        o_ov.def("__bss_start", STB_WEAK, STT_OBJECT, s_d, 8, 4);
        o_ov.def("_end", STB_GLOBAL, STT_OBJECT, s_d, 12, 4);
        if x86 {
            o_ov.reloc(s_t, 3, sym_etext, R_X86_64_GOTPCREL, -4);
            o_ov.reloc(s_t, 10, sym_edata, R_X86_64_GOTPCREL, -4);
        } else {
            o_ov.reloc(s_t, 0, sym_etext, R_AARCH64_ADR_GOT_PAGE, 0);
            o_ov.reloc(s_t, 4, sym_etext, R_AARCH64_LD64_GOT_LO12_NC, 0);
            o_ov.reloc(s_t, 8, sym_edata, R_AARCH64_ADR_GOT_PAGE, 0);
            o_ov.reloc(s_t, 12, sym_edata, R_AARCH64_LD64_GOT_LO12_NC, 0);
        }

        for output_kind in [OutputKind::StaticExec, OutputKind::PieExec, OutputKind::SharedLib] {
            let (_, elf) = link_ok(
                &[raw("ov.o", o_ov.build())],
                &LinkerConfig {
                    output_kind,
                    ..LinkerConfig::default()
                },
            );
            let data_vma = elf.sec(".data").unwrap().addr;
            assert_eq!(elf.sym("etext").value, data_vma);
            assert_eq!(elf.sym("edata").value, data_vma + 4);
            assert_eq!(elf.sym("edata").bind(), STB_WEAK);
            assert_eq!(elf.sym("__bss_start").value, data_vma + 8);
            assert_eq!(elf.sym("_end").value, data_vma + 12);
            if output_kind == OutputKind::SharedLib {
                assert!(
                    elf.try_dynsym("etext").is_some() && elf.try_dynsym("edata").is_some(),
                    "user-defined etext/edata must be exported in .dynsym of -shared DSO"
                );
                assert_eq!(
                    elf.relas(".rela.dyn")
                        .iter()
                        .filter(|r| r.r_type == glob_dat_ty)
                        .count(),
                    2,
                    "user-defined default-visibility etext/edata in -shared must be preemptible via GLOB_DAT"
                );
            }
        }

        // 4B. Missing `.data` and/or missing `.bss` + custom trailing `SHT_NOBITS` `.my_nobits`
        //     (pinning Bug 4B!): `0 < etext <= edata <= __bss_start <= _end` in ALL shapes!
        for (has_rodata, has_data, has_bss, has_custom_nobits) in [
            (false, false, false, false),
            (true, false, false, false),
            (false, false, true, false),
            (false, true, false, false),
            (true, true, true, false),
            (true, true, true, true),
            (false, false, false, true),
        ] {
            let mut o = ObjBuilder::new(machine);
            // Reference all 8 boundary symbols from `.text` (when `.data` is absent, use `.symtab`
            // `UND` + `-u` or `.rodata` in static / `.data` in pie).
            let s_text = o.sec(".text", AX, 16, &ret);
            o.def("_start", STB_GLOBAL, STT_FUNC, s_text, 0, ret.len() as u64);
            if has_rodata {
                o.sec(".rodata", SHF_ALLOC, 8, &[0xaa; 24]);
            }
            if has_data {
                let s_data = o.sec(".data", WA, 8, &[0u8; 64]);
                for (i, name) in [
                    "etext",
                    "_etext",
                    "__etext",
                    "edata",
                    "_edata",
                    "__bss_start",
                    "_end",
                    "end",
                ]
                .iter()
                .enumerate()
                {
                    let u = o.undef(name, STB_GLOBAL);
                    o.reloc(s_data, (i * 8) as u64, u, abs64, 0);
                }
            } else {
                for name in [
                    "etext",
                    "_etext",
                    "__etext",
                    "edata",
                    "_edata",
                    "__bss_start",
                    "_end",
                    "end",
                ] {
                    o.undef(name, STB_GLOBAL);
                }
            }
            if has_bss {
                o.nobits(".bss", WA, 16, 32);
            }
            if has_custom_nobits {
                o.nobits(".zzz_custom_nobits", WA, 16, 48);
            }

            for output_kind in [OutputKind::StaticExec, OutputKind::PieExec] {
                let (_, elf) = link_ok(
                    &[raw("shape.o", o.build())],
                    &LinkerConfig {
                        output_kind,
                        ..LinkerConfig::default()
                    },
                );
                let v_etext = elf.sym("etext").value;
                let v_edata = elf.sym("edata").value;
                let v_bss = elf.sym("__bss_start").value;
                let v_end = elf.sym("_end").value;

                assert!(v_etext > 0, "etext must never be 0");
                assert_eq!(v_etext, elf.sym("_etext").value);
                assert_eq!(v_etext, elf.sym("__etext").value);
                assert_eq!(v_edata, elf.sym("_edata").value);
                assert_eq!(v_end, elf.sym("end").value);
                assert!(
                    v_etext <= v_edata && v_edata <= v_bss && v_bss <= v_end,
                    "non-monotonic bounds ({has_rodata},{has_data},{has_bss},{has_custom_nobits},{output_kind:?}): \
                     etext={v_etext:#x} edata={v_edata:#x} bss={v_bss:#x} end={v_end:#x}"
                );
                if let Some(custom_nb) = elf.sec(".zzz_custom_nobits") {
                    assert!(
                        v_end >= custom_nb.addr + custom_nb.size,
                        "_end ({v_end:#x}) must cover trailing SHT_NOBITS section ({:#x}..{:#x})",
                        custom_nb.addr,
                        custom_nb.addr + custom_nb.size
                    );
                }
                if has_data && output_kind == OutputKind::PieExec {
                    assert_eq!(
                        elf.relas(".rela.dyn")
                            .iter()
                            .filter(|r| r.r_type == rel_ty)
                            .count(),
                        8,
                        "all 8 boundary pointer initializers in -pie .data must emit R_*_RELATIVE"
                    );
                }
            }
        }
    }
}

fn run_trap4_live_pie_aslr_and_overrides(test: &str, tc: Toolchain) {
    let dir = tc.dir("trap4_live_pie");

    // 1. `-pie` ASLR execution with global `.data` pointer initializers AND PC-relative code loads.
    let pie_src = r#"
        #include <stdint.h>
        #include <stdio.h>
        extern char etext[], _etext[], __etext[];
        extern char edata[], _edata[];
        extern char __bss_start[];
        extern char _end[], end[];

        const char *g_etext = etext;
        const char *g_u_etext = _etext;
        const char *g_uu_etext = __etext;
        const char *g_edata = edata;
        const char *g_u_edata = _edata;
        const char *g_bss_start = __bss_start;
        const char *g_u_end = _end;
        const char *g_end = end;
        static int zero_bss_buf[32];

        int main(void) {
            if (g_etext != etext || g_u_etext != _etext || g_uu_etext != __etext) return 11;
            if (g_edata != edata || g_u_edata != _edata) return 12;
            if (g_bss_start != __bss_start) return 13;
            if (g_u_end != _end || g_end != end) return 14;
            uintptr_t pm = (uintptr_t)&main;
            uintptr_t pt = (uintptr_t)g_etext;
            uintptr_t pd = (uintptr_t)g_edata;
            uintptr_t pb = (uintptr_t)g_bss_start;
            uintptr_t pe = (uintptr_t)g_end;
            if (!(pm < pt && pt <= pd && pd <= pb && pb <= (uintptr_t)zero_bss_buf && (uintptr_t)zero_bss_buf < pe)) {
                return 15;
            }
            puts("TRAP4_PIE_BOUNDS_OK");
            return 0;
        }
    "#;
    let pie_obj = tc.compile(&dir, "pie_bounds", pie_src, &["-O2", "-fPIE"]);
    let pie_bin = dir.join("pie_bounds_exe");
    let args = tc.glibc_link_args(true, &[&pie_obj], &dir, &pie_bin);
    gpucc_ld(&as_strs(&args));
    if let Some((code, stdout)) = tc.run(test, &pie_bin, &[], true) {
        assert_eq!(code, Some(0));
        assert_eq!(stdout, "TRAP4_PIE_BOUNDS_OK\n");
    }

    // 2. User strong `etext` and weak `edata` overrides executed live in `-pie`!
    let ov_src = r#"
        #include <stdio.h>
        int etext = 77;
        __attribute__((weak)) int edata = 88;
        int main(void) {
            if (etext != 77 || edata != 88) return 21;
            puts("TRAP4_USER_OVERRIDE_OK");
            return 0;
        }
    "#;
    let ov_obj = tc.compile(&dir, "pie_ov", ov_src, &["-O2", "-fPIE"]);
    let ov_bin = dir.join("pie_ov_exe");
    let ov_args = tc.glibc_link_args(true, &[&ov_obj], &dir, &ov_bin);
    gpucc_ld(&as_strs(&ov_args));
    if let Some((code, stdout)) = tc.run(test, &ov_bin, &[], true) {
        assert_eq!(code, Some(0));
        assert_eq!(stdout, "TRAP4_USER_OVERRIDE_OK\n");
    }
}

#[test]
fn trap4_live_aarch64_and_x86_64_pie_aslr_bounds() {
    let t_a64 = "trap4_live_aarch64_pie_aslr_bounds";
    if let Some(tc) = Toolchain::host_aarch64(SUITE, t_a64) {
        run_trap4_live_pie_aslr_and_overrides(t_a64, tc);
    }
    let t_x86 = "trap4_live_x86_64_pie_aslr_bounds";
    if let Some(tc) = Toolchain::x86_64(SUITE, t_x86) {
        run_trap4_live_pie_aslr_and_overrides(t_x86, tc);
    }
}

// ============================================================
// TRAP 5 — Static C++ Exception Unwinding (`crtbeginT.o` + `libstdc++.a` + `libgcc_eh.a` + `libc.a`)
// ============================================================

#[test]
fn trap5_synthetic_x86_64_crtbegint_empty_eh_frame_and_abs32_udata4_cie() {
    // Pure-sandbox regression pinning Bugs 5A & 5B:
    // 1) `crtbeginT.o` has a `0`-byte `.eh_frame` section defining local `__EH_FRAME_BEGIN__`
    //    referenced via `R_X86_64_32`: its VMA MUST resolve to `.eh_frame`'s start VMA (never 0
    //    and never the trailing 4-byte terminator!).
    // 2) `app.o` has a `"zPLR"` CIE with `DW_EH_PE_udata4` (`0x03`) personality & LSDA relocated
    //    by `R_X86_64_32` (`10`) and `R_X86_64_32S` (`11`), plus a second FDE with `00 00 00 00`
    //    null LSDA (no relocation).
    // 3) `crtend.o` has a 4-byte `[0, 0, 0, 0]` terminator `.eh_frame` defining `__FRAME_END__`:
    //    its VMA MUST resolve to `.eh_frame.addr + .eh_frame.size - 4`.
    let mut o_crtbt = ObjBuilder::x86_64();
    let s_bt_data = o_crtbt.sec(".data.eh_ptrs", WA, 8, &[0u8; 8]);
    let s_bt_eh = o_crtbt.sec(".eh_frame", SHF_ALLOC, 8, &[]);
    let sym_eh_begin = o_crtbt.def("__EH_FRAME_BEGIN__", STB_LOCAL, STT_OBJECT, s_bt_eh, 0, 0);
    o_crtbt.def("eh_ptrs", STB_GLOBAL, STT_OBJECT, s_bt_data, 0, 8);
    o_crtbt.reloc(s_bt_data, 0, sym_eh_begin, R_X86_64_32, 0);

    let mut o_app = ObjBuilder::x86_64();
    let s_text1 = o_app.sec(".text.fn1", AX, 16, &[0x90, 0xc3]);
    let s_text2 = o_app.sec(".text.fn2", AX, 16, &[0x90, 0x90, 0xc3]);
    let s_pers = o_app.sec(".text.pers", AX, 16, &[0xc3]);
    let s_lsda = o_app.sec(".gcc_except_table", SHF_ALLOC, 4, &[0xff, 0xff, 0x01, 0x00]);
    let sym_fn1 = o_app.def("_start", STB_GLOBAL, STT_FUNC, s_text1, 0, 2);
    let sym_fn2 = o_app.def("fn2", STB_GLOBAL, STT_FUNC, s_text2, 0, 3);
    let sym_pers = o_app.def("__gxx_personality_v0", STB_GLOBAL, STT_FUNC, s_pers, 0, 1);
    let sym_lsda = o_app.def("lsda_fn1", STB_LOCAL, STT_OBJECT, s_lsda, 0, 4);

    // Hand-craft `"zPLR"` CIE (`P = 0x03 udata4`, `L = 0x0b sdata4`, `R = 0x1b pcrel|sdata4`) + 2 FDEs:
    // CIE body (28 bytes + 4-byte length = 32 bytes):
    //   [0..4]   len = 28 (0x1c)
    //   [4..8]   CIE_id = 0
    //   [8]      version = 1
    //   [9..14]  "zPLR\0"
    //   [14]     code_align = 1
    //   [15]     data_align = 0x78 (-8)
    //   [16]     ra_reg = 16
    //   [17]     aug_len = 7
    //   [18]     P_enc = 0x03 (DW_EH_PE_udata4)
    //   [19..23] personality (4B, R_X86_64_32 at offset 19)
    //   [23]     L_enc = 0x0b (DW_EH_PE_sdata4)
    //   [24]     R_enc = 0x1b (DW_EH_PE_pcrel | DW_EH_PE_sdata4)
    //   [25..32] DW_CFA_nop padding (7 bytes)
    let mut eh_bytes: Vec<u8> = vec![
        0x1c, 0, 0, 0, // length = 28
        0, 0, 0, 0, // CIE id = 0
        1, // version 1
        b'z', b'P', b'L', b'R', 0, // augmentation
        1, 0x78, 16, // code_align=1, data_align=-8, ra_reg=16
        7,  // aug_len = 7
        0x03, 0, 0, 0, 0, // P: DW_EH_PE_udata4 + 4B slot (offset 19)
        0x0b, // L: DW_EH_PE_sdata4
        0x1b, // R: DW_EH_PE_pcrel | DW_EH_PE_sdata4
        0, 0, 0, 0, 0, 0, 0, // CFA nops to 32B
    ];
    assert_eq!(eh_bytes.len(), 32);

    // FDE 1 at offset 32 (24 bytes: len=20): covers `_start` with `R_X86_64_32S` LSDA!
    eh_bytes.extend_from_slice(&[
        0x14, 0, 0, 0, // length = 20
        0x24, 0, 0, 0, // CIE_ptr = 36 - 0 = 36 (0x24)
        0, 0, 0, 0, // pc_begin (offset 40: R_X86_64_PC32)
        2, 0, 0, 0, // pc_range = 2
        4, // aug_len = 4
        0, 0, 0, 0, // LSDA (offset 49: R_X86_64_32S)
        0, 0, 0, // CFA nops
    ]);
    assert_eq!(eh_bytes.len(), 56);

    // FDE 2 at offset 56 (24 bytes: len=20): covers `fn2` with NULL LSDA (`00 00 00 00`, no reloc)!
    eh_bytes.extend_from_slice(&[
        0x14, 0, 0, 0, // length = 20
        0x3c, 0, 0, 0, // CIE_ptr = 60 - 0 = 60 (0x3c)
        0, 0, 0, 0, // pc_begin (offset 64: R_X86_64_PC32)
        3, 0, 0, 0, // pc_range = 3
        4, // aug_len = 4
        0, 0, 0, 0, // NULL LSDA (00 00 00 00)
        0, 0, 0,
    ]);
    assert_eq!(eh_bytes.len(), 80);

    let s_app_eh = o_app.sec(".eh_frame", SHF_ALLOC, 8, &eh_bytes);
    o_app.reloc(s_app_eh, 19, sym_pers, R_X86_64_32, 0);
    o_app.reloc(s_app_eh, 40, sym_fn1, R_X86_64_PC32, 0);
    o_app.reloc(s_app_eh, 49, sym_lsda, R_X86_64_32S, 0);
    o_app.reloc(s_app_eh, 64, sym_fn2, R_X86_64_PC32, 0);

    let mut o_crtend = ObjBuilder::x86_64();
    let s_end_eh = o_crtend.sec(".eh_frame", SHF_ALLOC, 8, &[0, 0, 0, 0]);
    let sym_eh_end = o_crtend.def("__FRAME_END__", STB_LOCAL, STT_OBJECT, s_end_eh, 0, 0);
    let s_end_data = o_crtend.sec(".data.eh_end_ptr", WA, 4, &[0u8; 4]);
    o_crtend.def("eh_end_ptr", STB_GLOBAL, STT_OBJECT, s_end_data, 0, 4);
    o_crtend.reloc(s_end_data, 0, sym_eh_end, R_X86_64_32, 0);

    for (gc_sections, eh_frame_hdr) in [(false, false), (true, true)] {
        let (_, elf) = link_ok(
            &[
                raw("crtbeginT.o", o_crtbt.build()),
                raw("app.o", o_app.build()),
                raw("crtend.o", o_crtend.build()),
            ],
            &LinkerConfig {
                gc_sections,
                eh_frame_hdr,
                undefined_symbols: vec![
                    "eh_ptrs".to_string(),
                    "eh_end_ptr".to_string(),
                    "fn2".to_string(),
                ],
                ..LinkerConfig::default()
            },
        );
        let eh_sec = elf.sec(".eh_frame").expect(".eh_frame");
        let ptrs_vma = elf.sym("eh_ptrs").value;
        let end_ptr_vma = elf.sym("eh_end_ptr").value;
        let eh_begin_recorded = elf.u32_at(ptrs_vma) as u64;
        let eh_end_recorded = elf.u32_at(end_ptr_vma) as u64;
        assert_eq!(
            eh_begin_recorded, eh_sec.addr,
            "crtbeginT.o 0-byte .eh_frame (__EH_FRAME_BEGIN__) must resolve to .eh_frame start VMA!"
        );
        assert_eq!(
            eh_end_recorded,
            eh_sec.addr + eh_sec.size - 4,
            "crtend.o terminator (__FRAME_END__) must resolve to trailing 4-byte zero terminator!"
        );

        let eh_slice =
            &elf.bytes[eh_sec.offset as usize..(eh_sec.offset + eh_sec.size) as usize];
        let parsed = parse_eh_frame(eh_slice, eh_sec.addr, 1).expect("parse linked .eh_frame");
        assert_eq!(parsed.cies.len(), 1);
        assert_eq!(parsed.fdes.len(), 2);
        let (p_enc, p_dec, _) = parsed.cies[0].personality.expect("CIE personality");
        assert_eq!(p_enc, 0x1b, "udata4 CIE personality upgraded to pcrel|sdata4");
        assert_eq!(p_dec.value, elf.sym("__gxx_personality_v0").value);
        assert_eq!(parsed.cies[0].lsda_encoding, Some(0x1b));
        assert!(parsed.fdes[0].lsda.is_some());
        assert_eq!(parsed.fdes[1].lsda, None, "null 00 00 00 00 LSDA must remain None");

        if eh_frame_hdr {
            let hdr_sec = elf.sec(".eh_frame_hdr").expect(".eh_frame_hdr");
            let hdr_slice =
                &elf.bytes[hdr_sec.offset as usize..(hdr_sec.offset + hdr_sec.size) as usize];
            let hdr = EhFrameHdr::parse(hdr_slice, hdr_sec.addr).expect("parse .eh_frame_hdr");
            assert_eq!(hdr.eh_frame_vma, eh_sec.addr);
            assert_eq!(hdr.entries.len(), 2);
        }
    }
}

const LIVE_STATIC_CXX_EH_SRC: &str = r#"
#include <cstdio>
#include <pthread.h>
#include <stdexcept>
#include <string>

struct RaiiCounter {
    int *slot;
    int delta;
    ~RaiiCounter() { *slot += delta; }
};

static void *cxx_worker(void *arg) {
    int *out = static_cast<int *>(arg);
    int acc = 0;
    try {
        RaiiCounter guard{&acc, 10};
        throw std::runtime_error("static_pthread_exception_payload");
    } catch (const std::exception &ex) {
        if (std::string(ex.what()) == "static_pthread_exception_payload") {
            acc += 5;
        }
    }
    *out = acc;
    return nullptr;
}

int main() {
    int main_acc = 0;
    try {
        RaiiCounter guard{&main_acc, 10};
        throw 42;
    } catch (int v) {
        main_acc += v;
    }

    pthread_t th;
    int thread_acc = 0;
    if (pthread_create(&th, nullptr, cxx_worker, &thread_acc) != 0) {
        return 2;
    }
    pthread_join(th, nullptr);
    std::printf("STATIC_CXX_EH_OK main=%d thread=%d\n", main_acc, thread_acc);
    return (main_acc == 52 && thread_acc == 15) ? 0 : 1;
}
"#;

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
            if name != "/"
                && name != "//"
                && name != "/SYM64/"
                && sz >= 20
                && bytes[data_start..data_start + 4] == ELFMAG
            {
                return Some(rd16(&bytes, data_start + 18));
            }
            pos = data_end + (sz & 1);
        }
    }
    None
}

fn find_matching_cxx(cc: &str) -> Option<String> {
    let cand = if let Some(prefix) = cc.strip_suffix("gcc") {
        format!("{prefix}g++")
    } else {
        return None;
    };
    let exists = if Path::new(&cand).components().count() > 1 {
        Path::new(&cand).is_file()
    } else {
        common::tool_on_path(&cand)
    };
    exists.then_some(cand)
}

fn locate_static_glibc_dir(cxx: &str, want_machine: u16) -> Option<PathBuf> {
    if std::env::var_os("GPUCC_PURE_SANDBOX").is_some() {
        return None;
    }
    let mut candidates = Vec::new();
    let cc_libc = PathBuf::from(run_ok(cxx, &["--print-file-name=libc.a"]).trim());
    if cc_libc.is_file()
        && let Some(p) = cc_libc.parent()
    {
        candidates.push(p.to_path_buf());
    }
    if let Ok(entries) = fs::read_dir("/nix/store") {
        let mut nix_dirs: Vec<PathBuf> = entries
            .flatten()
            .filter_map(|e| {
                let name = e.file_name();
                let s = name.to_str()?;
                if s.contains("glibc") && !s.ends_with(".drv") {
                    let lib = e.path().join("lib");
                    if lib.join("libc.a").is_file()
                        && lib.join("libm.a").is_file()
                        && lib.join("crt1.o").is_file()
                    {
                        return Some(lib);
                    }
                }
                None
            })
            .collect();
        nix_dirs.sort();
        candidates.extend(nix_dirs);
    }
    candidates.into_iter().find(|dir| {
        dir.join("libc.a").is_file()
            && dir.join("libm.a").is_file()
            && dir.join("crt1.o").is_file()
            && dir.join("crti.o").is_file()
            && dir.join("crtn.o").is_file()
            && elf_machine_of_object_or_archive(&dir.join("libc.a")) == Some(want_machine)
            && elf_machine_of_object_or_archive(&dir.join("crt1.o")) == Some(want_machine)
    })
}

fn run_trap5_live_static_cxx_eh(test: &str, tc: Toolchain) {
    if std::env::var_os("GPUCC_PURE_SANDBOX").is_some() {
        eprintln!("[SKIP] {test}: GPUCC_PURE_SANDBOX=1");
        return;
    }
    let Some(cxx) = find_matching_cxx(&tc.cc) else {
        eprintln!("[SKIP] {test}: no matching g++ for {}", tc.cc);
        return;
    };
    let want_machine = if tc.x86 { EM_X86_64 } else { EM_AARCH64 };
    let pf = |name: &str| PathBuf::from(run_ok(&cxx, &[&format!("--print-file-name={name}")]).trim());
    let crtbt = pf("crtbeginT.o");
    let crtend = pf("crtend.o");
    let libstdcxx = pf("libstdc++.a");
    let libgcc = pf("libgcc.a");
    let libgcc_eh = pf("libgcc_eh.a");
    if !crtbt.is_file()
        || !crtend.is_file()
        || !libstdcxx.is_file()
        || !libgcc.is_file()
        || !libgcc_eh.is_file()
    {
        eprintln!("[SKIP] {test}: missing static libstdc++.a / libgcc_eh.a for {}", tc.tag);
        return;
    }
    let Some(libc_dir) = locate_static_glibc_dir(&cxx, want_machine) else {
        eprintln!("[SKIP] {test}: no matching static glibc libc.a + libm.a for {}", tc.tag);
        return;
    };

    let dir = tc.dir("trap5_static_cxx_eh");
    let cpp_path = dir.join("eh.cpp");
    let obj_path = dir.join("eh.o");
    fs::write(&cpp_path, LIVE_STATIC_CXX_EH_SRC).unwrap();
    run_ok(&cxx, &["-O2", "-fno-pie", "-c", s(&cpp_path), "-o", s(&obj_path)]);

    let build_args = |out_bin: &Path, extra: &[&str]| -> Vec<String> {
        let mut v = vec!["-static".to_string()];
        v.extend(extra.iter().map(|f| (*f).to_string()));
        v.extend([
            "-o".to_string(),
            s(out_bin).to_string(),
            s(&libc_dir.join("crt1.o")).to_string(),
            s(&libc_dir.join("crti.o")).to_string(),
            s(&crtbt).to_string(),
            s(&obj_path).to_string(),
            format!("-L{}", libstdcxx.parent().unwrap().display()),
            format!("-L{}", libgcc.parent().unwrap().display()),
            format!("-L{}", libgcc_eh.parent().unwrap().display()),
            format!("-L{}", libc_dir.display()),
            "-lstdc++".to_string(),
            "-lm".to_string(),
            "--start-group".to_string(),
            "-lgcc".to_string(),
            "-lgcc_eh".to_string(),
            "-lc".to_string(),
            "--end-group".to_string(),
            s(&crtend).to_string(),
            s(&libc_dir.join("crtn.o")).to_string(),
        ]);
        v
    };

    let want_stdout = "STATIC_CXX_EH_OK main=52 thread=15\n";

    if let Some(ref gnu_ld) = tc.gnu_ld {
        let bfd_out = dir.join("cxx_eh_bfd");
        let bfd_args = build_args(&bfd_out, &[]);
        run_ok(gnu_ld, &as_strs(&bfd_args));
        if let Some((code, stdout)) = tc.run(test, &bfd_out, &[], false) {
            assert_eq!(code, Some(0));
            assert_eq!(stdout, want_stdout);
        }
    }

    for (label, extra) in [
        ("default", &[][..]),
        (
            "gc_eh_buildid",
            &["--gc-sections", "--eh-frame-hdr", "--build-id=sha1"][..],
        ),
    ] {
        let gpu_out = dir.join(format!("cxx_eh_gpucc_{label}"));
        let args = build_args(&gpu_out, extra);
        gpucc_ld(&as_strs(&args));

        let elf = Elf::parse(&fs::read(&gpu_out).unwrap());
        assert_eq!(elf.e_type(), ET_EXEC);
        assert!(elf.phdrs.iter().all(|p| p.p_type != PT_INTERP && p.p_type != PT_DYNAMIC));
        if extra.contains(&"--eh-frame-hdr") {
            assert!(elf.phdrs.iter().any(|p| p.p_type == PT_GNU_EH_FRAME));
            assert_eq!(BuildIdStyle::Sha1.note_section_size(), Some(36));
        }

        if let Some((code, stdout)) = tc.run(test, &gpu_out, &[], false) {
            assert_eq!(code, Some(0), "gpucc-ld static C++ EH ({label}) exit code");
            assert_eq!(stdout, want_stdout, "gpucc-ld static C++ EH ({label}) stdout");
        }
    }
}

#[test]
fn trap5_live_aarch64_static_cxx_exception_unwinding_pthreads_printf() {
    let test = "trap5_live_aarch64_static_cxx_exception_unwinding_pthreads_printf";
    if let Some(tc) = Toolchain::host_aarch64(SUITE, test) {
        run_trap5_live_static_cxx_eh(test, tc);
    }
}

#[test]
fn trap5_live_x86_64_static_cxx_exception_unwinding_pthreads_printf_qemu() {
    let test = "trap5_live_x86_64_static_cxx_exception_unwinding_pthreads_printf_qemu";
    if let Some(tc) = Toolchain::x86_64(SUITE, test) {
        run_trap5_live_static_cxx_eh(test, tc);
    }
}
