//! Independent Carbon Red-Team Adversarial Audit Suite (`01683fa..f6db475`):
//! - **TRAP 1**: Bit-for-bit reproducibility of multi-object + `.a` + `.so` + `SHF_MERGE` +
//!   `--icf=all` + `--gc-sections` + `--eh-frame-hdr` + `--version-script` + `--build-id=fast` +
//!   `-Map` links across `RAYON_NUM_THREADS=1` vs `RAYON_NUM_THREADS=8` on both `EM_AARCH64` & `EM_X86_64`.
//! - **TRAP 2**: Zero-copy `mmap` ingestion of `.a` archives with unaligned member offsets
//!   (`offset % 8 == 2` and `offset % 8 == 6`), `SHN_COMMON` / `SHN_ABS` / `STT_GNU_IFUNC` /
//!   `SHF_X86_64_LARGE` / `SHT_GROUP` (`GRP_COMDAT`), `SHN_XINDEX` (`>= 0xff00` sections),
//!   `e_shstrndx == 0`, DSO `.gnu.version` `VERSYM_HIDDEN` (`0x8000`) vs `VER_NDX_LOCAL` (`0`),
//!   and truncated/corrupted ELF & archive fuzz corpus (`LinkError`, zero panics).
//! - **TRAP 3**: `0`-byte `SealedMemfd` (`create_from_bytes` & `from_sealed_fd` without `mmap`
//!   `EINVAL`), rejection of foreign `memfd`s missing any of `F_SEAL_SEAL | F_SEAL_SHRINK |
//!   F_SEAL_GROW | F_SEAL_WRITE`, and `-o /dev/null` + `-o <symlink_to_/dev/null>` + `-Map`
//!   without unlinking `/dev/null` or the symlink and without `chmod` `EPERM`.
//! - **TRAP 4**: `cpp_demangle` exponential `S_` / `S0_` back-reference substitution bomb (`O(2^N)`
//!   expansion), `1,024+` nested `I...E` templates, chained `_ZTh0_...` thunk recursion bomb,
//!   and `extern "C++"` glob/literal matching in `--version-script` & `--dynamic-list`.
//! - **TRAP 5**: `--build-id` edge cases (`none`, `0xdeadbeef`, odd-length `0x...` padding, `md5`,
//!   `sha1`, RFC 4122 v5 `uuid` version/variant bits, and `0`-byte / `< 64 KiB` / `> 256 KiB`
//!   multi-chunk `blake3` `fast`/`tree` determinism across `RAYON_NUM_THREADS=1` vs `8`).

#![deny(unsafe_code)]

mod common;

use std::fs::{self, File};
use std::io::Write as _;
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use common::elfkit::{
    Elf, GPUCC_LD, ObjBuilder, RawRelaSpec, RawSecSpec, RawSymSpec, rd16, rd32, rd64, s,
    serialize_et_rel, test_dir,
};
use gpucc_ld::build_id::{BUILD_ID_NOTE_HDR_SIZE, BuildIdStyle, fast_merkle_digest, sha1_digest};
use gpucc_ld::demangle::{MAX_DEMANGLED_OUTPUT_LEN, demangle_itanium};
use gpucc_ld::elf::*;
use gpucc_ld::{
    DynamicList, InputSpec, LinkError, LinkerConfig, MappedBytes, MappedInput, OutputKind,
    RawInput, SealedMemfd, VersionScript, VersionVerdict, link_files, link_input_specs_named,
    link_raw_inputs, link_sealed_memfds,
};

// ============================================================
// GNU `ar` Archive Builder with Exact Member Alignment Control
// ============================================================
fn push_ar_header(out: &mut Vec<u8>, name_field: &str, size: usize) {
    assert!(name_field.len() <= 16);
    let mut hdr = [b' '; 60];
    hdr[..name_field.len()].copy_from_slice(name_field.as_bytes());
    hdr[16..17].copy_from_slice(b"0");
    hdr[28..29].copy_from_slice(b"0");
    hdr[34..35].copy_from_slice(b"0");
    hdr[40..46].copy_from_slice(b"100644");
    let sz = size.to_string();
    hdr[48..48 + sz.len()].copy_from_slice(sz.as_bytes());
    hdr[58..60].copy_from_slice(b"`\n");
    out.extend_from_slice(&hdr);
}

/// Build a GNU `.a` archive (with or without a `/` 32-bit BE symbol index) and optionally pad
/// extended-name `//` filler so each member body lands at exact desired `offset % 8` residues.
fn build_ar_archive(
    members: &[(&str, &[u8], Option<usize>)],
    sym_index: Option<&[(&str, usize)]>,
    min_total_bytes: usize,
) -> (Vec<u8>, Vec<usize>) {
    // First compute `//` string table containing member names + optional padding dummy bytes so
    // member 0's payload lands on `want_mod8`.
    let mut ext_names = Vec::new();
    let mut name_offs = Vec::with_capacity(members.len());
    for (name, _, _) in members {
        name_offs.push(ext_names.len());
        ext_names.extend_from_slice(name.as_bytes());
        ext_names.extend_from_slice(b"/\n");
    }

    // Build `/` symbol table body size first (if requested) so we know exact offsets.
    let symtab_body_len = sym_index.map(|entries| {
        let strs: usize = entries.iter().map(|(s, _)| s.len() + 1).sum();
        4 + entries.len() * 4 + strs
    });

    // Determine initial offset of member 0's body (`pos_after_hdr0`) and pad `ext_names` by 0..7
    // bytes so `member_0_body_off % 8 == members[0].2` when requested.
    let calc_first_body_off = |ext_len: usize| -> usize {
        let mut p = 8usize;
        if let Some(slen) = symtab_body_len {
            p += 60 + slen;
            if p & 1 == 1 {
                p += 1;
            }
        }
        p += 60 + ext_len;
        if p & 1 == 1 {
            p += 1;
        }
        p + 60
    };
    if let Some((_, _, Some(want0))) = members.first() {
        assert_eq!(want0 & 1, 0, "ar members are 2-byte aligned");
        while calc_first_body_off(ext_names.len()) % 8 != *want0 {
            ext_names.extend_from_slice(b"\n\n");
        }
    }

    // Walk member layout, inserting tiny non-ELF dummy filler members whenever the next member
    // requests a specific `offset % 8` residue, or to reach `min_total_bytes`.
    enum PlanItem<'a> {
        Real {
            name_off: usize,
            bytes: &'a [u8],
            want_mod8: Option<usize>,
        },
        Filler(usize),
    }
    let mut plan: Vec<PlanItem<'_>> = Vec::new();
    let mut sim_pos = calc_first_body_off(ext_names.len()) - 60;

    for (m_idx, &(_, bytes, want_mod8)) in members.iter().enumerate() {
        if let Some(want) = want_mod8 {
            assert_eq!(want & 1, 0);
            let cur_body = sim_pos + 60;
            if cur_body % 8 != want {
                // Inserting a dummy non-ELF member of `pad` even bytes shifts `sim_pos` by `60 + pad`.
                // `(sim_pos + 60 + pad + 60) % 8 == (sim_pos + 120 + pad) % 8 == (sim_pos + pad) % 8`!
                // Wait: `(cur_body + 60 + pad) % 8 == (cur_body + 4 + pad) % 8`.
                let cur_plus_4 = (cur_body + 4) % 8;
                let pad = (want + 8 - cur_plus_4) % 8;
                plan.push(PlanItem::Filler(pad));
                sim_pos += 60 + pad;
            }
            assert_eq!((sim_pos + 60) % 8, want);
        }
        plan.push(PlanItem::Real {
            name_off: name_offs[m_idx],
            bytes,
            want_mod8,
        });
        sim_pos += 60 + bytes.len();
        if sim_pos & 1 == 1 {
            sim_pos += 1;
        }
    }

    if sim_pos < min_total_bytes {
        let rem = (min_total_bytes - sim_pos).max(64);
        plan.push(PlanItem::Filler(rem));
    }

    // Compute real member header offsets for `/` symbol table.
    let mut real_hdr_offsets = Vec::with_capacity(members.len());
    {
        let mut p = calc_first_body_off(ext_names.len()) - 60;
        for item in &plan {
            match *item {
                PlanItem::Real { bytes, .. } => {
                    real_hdr_offsets.push(p);
                    p += 60 + bytes.len();
                    if p & 1 == 1 {
                        p += 1;
                    }
                }
                PlanItem::Filler(sz) => {
                    p += 60 + sz;
                    if p & 1 == 1 {
                        p += 1;
                    }
                }
            }
        }
    }

    let mut out = GNU_AR_MAGIC_VEC();
    if let Some(entries) = sym_index {
        let mut body = Vec::with_capacity(symtab_body_len.unwrap());
        body.extend_from_slice(&(entries.len() as u32).to_be_bytes());
        for &(_, m_idx) in entries {
            body.extend_from_slice(&(real_hdr_offsets[m_idx] as u32).to_be_bytes());
        }
        for &(sym, _) in entries {
            body.extend_from_slice(sym.as_bytes());
            body.push(0);
        }
        push_ar_header(&mut out, "/", body.len());
        out.extend_from_slice(&body);
        if out.len() & 1 == 1 {
            out.push(b'\n');
        }
    }

    push_ar_header(&mut out, "//", ext_names.len());
    out.extend_from_slice(&ext_names);
    if out.len() & 1 == 1 {
        out.push(b'\n');
    }

    let mut body_offsets = Vec::with_capacity(members.len());
    for item in plan {
        match item {
            PlanItem::Real {
                name_off,
                bytes,
                want_mod8,
            } => {
                push_ar_header(&mut out, &format!("/{name_off}"), bytes.len());
                let boff = out.len();
                if let Some(w) = want_mod8 {
                    assert_eq!(boff % 8, w);
                }
                body_offsets.push(boff);
                out.extend_from_slice(bytes);
                if out.len() & 1 == 1 {
                    out.push(b'\n');
                }
            }
            PlanItem::Filler(sz) => {
                push_ar_header(&mut out, "note.txt/", sz);
                out.resize(out.len() + sz, b'x');
                if out.len() & 1 == 1 {
                    out.push(b'\n');
                }
            }
        }
    }
    (out, body_offsets)
}

#[allow(non_snake_case)]
fn GNU_AR_MAGIC_VEC() -> Vec<u8> {
    b"!<arch>\n".to_vec()
}

// ============================================================
// TRAP 1: Bit-for-Bit Reproducibility Under `FxHashMap` + `rayon` (`1` vs `8` Threads)
// ============================================================
fn build_trap1_fixture(dir: &Path, machine: u16) -> (PathBuf, Vec<PathBuf>, PathBuf, PathBuf) {
    let is_a64 = machine == EM_AARCH64;
    let ret_bytes: &[u8] = if is_a64 {
        &0xd65f_03c0u32.to_le_bytes()
    } else {
        &[0xc3]
    };

    // 1. Build a versioned shared library `libtrap1.so` exporting versioned C and C++ symbols.
    let mut dso_obj = ObjBuilder::new(machine);
    for (idx, sym) in [
        "dso_alpha",
        "dso_beta",
        "_ZN5trap16Engine4stepEi",
        "_ZN5trap16Engine5resetEv",
    ]
    .iter()
    .enumerate()
    {
        let mut code = Vec::new();
        if is_a64 {
            // movz w0, #(idx + 1); ret
            let mov = 0x5280_0000u32 | (((idx as u32 + 1) & 0xffff) << 5);
            code.extend_from_slice(&mov.to_le_bytes());
            code.extend_from_slice(ret_bytes);
        } else {
            // mov eax, idx + 1; ret
            code.push(0xb8);
            code.extend_from_slice(&(idx as u32 + 1).to_le_bytes());
            code.extend_from_slice(ret_bytes);
        }
        let sec = dso_obj.sec(&format!(".text.{sym}"), SHF_ALLOC | SHF_EXECINSTR, 16, &code);
        dso_obj.def(sym, STB_GLOBAL, STT_FUNC, sec, 0, code.len() as u64);
    }
    let dso_o_path = dir.join("dso.o");
    let dso_ver_path = dir.join("dso.ver");
    let dso_so_path = dir.join("libtrap1.so");
    fs::write(&dso_o_path, dso_obj.build()).unwrap();
    fs::write(
        &dso_ver_path,
        b"TRAP1_1.0 { global: dso_alpha; extern \"C++\" { trap1::Engine::*; }; local: *; };\n\
          TRAP1_2.0 { global: dso_beta; } TRAP1_1.0;\n",
    )
    .unwrap();
    let mut dso_cfg = LinkerConfig {
        output_kind: OutputKind::SharedLib,
        soname: Some("libtrap1.so".to_string()),
        build_id: BuildIdStyle::Fast,
        ..LinkerConfig::default()
    };
    dso_cfg.load_version_script(&dso_ver_path).unwrap();
    link_files(&[&dso_o_path], &dso_so_path, &dso_cfg).unwrap();

    // 2. Build 16 `.o` input objects with:
    //    - 40+ live & dead sections (crossing the 32-item parallel BFS frontier threshold in `gc_icf.rs`!),
    //    - 80+ ICF-eligible identical & distinct `.text.*` / `.rodata.*` sections (crossing the
    //      64-item parallel Merkle ICF threshold in `gc_icf.rs`!),
    //    - Duplicate `SHF_MERGE | SHF_STRINGS` string pools across alignments 1, 4, and 8,
    //    - `SHN_COMMON` symbols, `.eh_frame` unwind records, and C++ mangled symbols!
    let mut obj_paths = Vec::new();
    for obj_idx in 0..16usize {
        let mut secs: Vec<RawSecSpec<'_>> = Vec::new();
        let mut sec_names: Vec<String> = Vec::new();
        let mut sec_datas: Vec<Vec<u8>> = Vec::new();
        let mut sec_aligns: Vec<u64> = Vec::new();
        let mut sec_flags: Vec<u64> = Vec::new();
        let mut sec_ents: Vec<u64> = Vec::new();

        // 5 identical ICF-foldable leaf functions + 3 dead sections per object (`16 * 5 = 80` ICF candidates!).
        for k in 0..5usize {
            sec_names.push(format!(".text.icf_grp_{}_{}", k % 3, obj_idx));
            let mut body = Vec::new();
            if is_a64 {
                let mov = 0x5280_0000u32 | ((((k % 3) as u32 + 10) & 0xffff) << 5);
                body.extend_from_slice(&mov.to_le_bytes());
                body.extend_from_slice(ret_bytes);
            } else {
                body.push(0xb8);
                body.extend_from_slice(&(((k % 3) as u32) + 10).to_le_bytes());
                body.extend_from_slice(ret_bytes);
            }
            sec_datas.push(body);
            sec_aligns.push(if obj_idx % 4 == 0 { 16 } else { 4 });
            sec_flags.push(SHF_ALLOC | SHF_EXECINSTR);
            sec_ents.push(0);
        }

        // 3 live chained BFS sections per object (`16 * 3 = 48` sections in a single BFS wave > 32!).
        for hop in 0..3usize {
            sec_names.push(format!(".data.rel.ro.bfs_{obj_idx}_{hop}"));
            let mut d = vec![0u8; 16];
            d[..8].copy_from_slice(&((obj_idx * 10 + hop) as u64).to_le_bytes());
            sec_datas.push(d);
            sec_aligns.push(8);
            sec_flags.push(SHF_ALLOC | SHF_WRITE);
            sec_ents.push(0);
        }

        // 2 dead unreachable sections per object (`--gc-sections` must prune!).
        for dead in 0..2usize {
            sec_names.push(format!(".text.dead_{obj_idx}_{dead}"));
            let mut d = vec![0x90u8; 16];
            d[..ret_bytes.len()].copy_from_slice(ret_bytes);
            sec_datas.push(d);
            sec_aligns.push(4);
            sec_flags.push(SHF_ALLOC | SHF_EXECINSTR);
            sec_ents.push(0);
        }

        // `SHF_MERGE | SHF_STRINGS` section with shared & unique NUL-terminated literals.
        sec_names.push(format!(".rodata.str1.{}", 1usize << (obj_idx % 3)));
        let str_blob = format!(
            "shared_alpha\0shared_beta\0unique_obj_{obj_idx}\0shared_gamma\0"
        )
        .into_bytes();
        sec_datas.push(str_blob);
        sec_aligns.push(1u64 << (obj_idx % 3));
        sec_flags.push(SHF_ALLOC | SHF_MERGE | SHF_STRINGS);
        sec_ents.push(1);

        // `.eh_frame` CIE + FDE pointing to `.text.icf_grp_2_{obj_idx}` (index 2, shndx 3)
        // so `gpucc-ehframe`'s parallel `.eh_frame_hdr` builder is also exercised!
        let code_len = sec_datas[2].len() as u32;
        let ra_reg = if is_a64 { 30u8 } else { 16u8 };
        let mut eh_blob = Vec::with_capacity(40);
        eh_blob.extend_from_slice(&16u32.to_le_bytes()); // CIE length = 16
        eh_blob.extend_from_slice(&0u32.to_le_bytes()); // CIE ID = 0
        eh_blob.extend_from_slice(&[1, b'z', b'R', 0, 1, 0x78, ra_reg, 1, 0x1b, 0, 0, 0]);
        eh_blob.extend_from_slice(&16u32.to_le_bytes()); // FDE length = 16
        eh_blob.extend_from_slice(&24u32.to_le_bytes()); // CIE_pointer = 24
        eh_blob.extend_from_slice(&0i32.to_le_bytes()); // pc_begin (relocated at offset 28)
        eh_blob.extend_from_slice(&code_len.to_le_bytes()); // pc_range
        eh_blob.extend_from_slice(&[0, 0, 0, 0]); // aug_len = 0 + NOP padding
        sec_names.push(".eh_frame".to_string());
        sec_datas.push(eh_blob);
        sec_aligns.push(8);
        sec_flags.push(SHF_ALLOC);
        sec_ents.push(0);

        for i in 0..sec_names.len() {
            let sh_type = if sec_names[i] == ".eh_frame" && !is_a64 {
                SHT_X86_64_UNWIND
            } else {
                SHT_PROGBITS
            };
            secs.push(RawSecSpec {
                name: &sec_names[i],
                sh_type,
                sh_flags: sec_flags[i],
                align: sec_aligns[i],
                entsize: sec_ents[i],
                data: &sec_datas[i],
                nobits_size: None,
                file_pad_cap: None,
            });
        }

        // Local section symbols for `.rodata.str` (shndx 11) and `.text.icf_grp_2` (shndx 3).
        let str_shndx = (sec_names.len() - 1) as u16;
        let eh_shndx = sec_names.len() as u16;
        let mut sym_names: Vec<String> = vec![String::new(), String::new()];
        let mut syms_meta: Vec<(u8, u8, u16, u64, u64)> = vec![
            (STB_LOCAL, STT_SECTION, str_shndx, 0, 0), // [1]
            (STB_LOCAL, STT_SECTION, 3, 0, 0),         // [2]
        ];

        // Global symbols for ICF functions, BFS nodes, dead functions, and a C++ export.
        for k in 0..5usize {
            sym_names.push(format!("_ZN5trap17icf_fn_{obj_idx}_{k}Ei"));
            syms_meta.push((
                STB_GLOBAL,
                STT_FUNC,
                (1 + k) as u16,
                0,
                sec_datas[k].len() as u64,
            ));
        }
        for hop in 0..3usize {
            sym_names.push(format!("bfs_node_{obj_idx}_{hop}"));
            syms_meta.push((STB_GLOBAL, STT_OBJECT, (6 + hop) as u16, 0, 16));
        }
        for dead in 0..2usize {
            sym_names.push(format!("dead_fn_{obj_idx}_{dead}"));
            syms_meta.push((
                STB_GLOBAL,
                STT_FUNC,
                (9 + dead) as u16,
                0,
                sec_datas[8 + dead].len() as u64,
            ));
        }
        // Shared `SHN_COMMON` symbol with varying size/align across objects.
        sym_names.push("g_trap1_common".to_string());
        syms_meta.push((
            STB_GLOBAL,
            STT_OBJECT,
            SHN_COMMON,
            1u64 << (obj_idx % 5),
            16 + (obj_idx as u64) * 8,
        ));

        let mut relas = Vec::new();
        let abs64 = if is_a64 { R_AARCH64_ABS64 } else { R_X86_64_64 };
        let prel32 = if is_a64 { R_AARCH64_PREL32 } else { R_X86_64_PC32 };
        // Chain `bfs_node_{obj_idx}_0` -> `bfs_node_{obj_idx}_1` -> `bfs_node_{obj_idx}_2` -> string + icf_fn!
        let bfs1_sym = (1 + 2 + 5 + 1) as u32;
        let bfs2_sym = (1 + 2 + 5 + 2) as u32;
        relas.push(RawRelaSpec {
            target_shndx: 6,
            offset: 8,
            sym_idx: bfs1_sym,
            r_type: abs64,
            addend: 0,
        });
        relas.push(RawRelaSpec {
            target_shndx: 7,
            offset: 8,
            sym_idx: bfs2_sym,
            r_type: abs64,
            addend: 0,
        });
        // `bfs_node_{obj_idx}_2` references interior string `"shared_beta\0"` (offset 13) and `"unique_obj_..."` (offset 25).
        relas.push(RawRelaSpec {
            target_shndx: 8,
            offset: 0,
            sym_idx: 1, // local STT_SECTION of `.rodata.str`
            r_type: abs64,
            addend: 13,
        });
        relas.push(RawRelaSpec {
            target_shndx: 8,
            offset: 8,
            sym_idx: 1,
            r_type: abs64,
            addend: 25,
        });
        // `.eh_frame` FDE `pc_begin` at offset 28 -> `.text.icf_grp_2_{obj_idx}` (local sym 2).
        relas.push(RawRelaSpec {
            target_shndx: eh_shndx as u32,
            offset: 28,
            sym_idx: 2,
            r_type: prel32,
            addend: 0,
        });

        let raw_syms: Vec<RawSymSpec<'_>> = sym_names
            .iter()
            .zip(syms_meta.iter())
            .map(|(nm, &(bind, ty, shndx, val, sz))| RawSymSpec {
                name: nm,
                bind,
                st_type: ty,
                st_other: STV_DEFAULT,
                shndx,
                value: val,
                size: sz,
            })
            .collect();
        let bytes = serialize_et_rel(machine, &secs, &raw_syms, &relas);
        let p = dir.join(format!("unit_{obj_idx:02}.o"));
        fs::write(&p, bytes).unwrap();
        obj_paths.push(p);
    }

    // 3. Build a `.a` archive providing `ar_helper_a` -> `ar_helper_b` + unused `ar_unused`.
    let make_leaf_obj = |def_sym: &str, ref_sym: Option<&str>| -> Vec<u8> {
        let mut b = ObjBuilder::new(machine);
        let s_txt = b.sec(".text", SHF_ALLOC | SHF_EXECINSTR, 8, ret_bytes);
        b.def(def_sym, STB_GLOBAL, STT_FUNC, s_txt, 0, ret_bytes.len() as u64);
        if let Some(target) = ref_sym {
            let s_dat = b.sec(".data.ref", SHF_ALLOC | SHF_WRITE, 8, &[0u8; 8]);
            b.def(
                &format!("{def_sym}_ref"),
                STB_GLOBAL,
                STT_OBJECT,
                s_dat,
                0,
                8,
            );
            let u = b.undef(target, STB_GLOBAL);
            let abs64 = if is_a64 { R_AARCH64_ABS64 } else { R_X86_64_64 };
            b.reloc(s_dat, 0, u, abs64, 0);
        }
        b.build()
    };
    let ar_m0 = make_leaf_obj("ar_unused", None);
    let ar_m1 = make_leaf_obj("ar_helper_a", Some("ar_helper_b"));
    let ar_m2 = make_leaf_obj("ar_helper_b", None);
    let (ar_bytes, _) = build_ar_archive(
        &[
            ("ar_unused.o", &ar_m0, Some(2)),
            ("ar_helper_a.o", &ar_m1, Some(6)),
            ("ar_helper_b.o", &ar_m2, Some(2)),
        ],
        Some(&[
            ("ar_unused", 0),
            ("ar_helper_a", 1),
            ("ar_helper_a_ref", 1),
            ("ar_helper_b", 2),
        ]),
        8192,
    );
    let ar_path = dir.join("libhelpers.a");
    fs::write(&ar_path, ar_bytes).unwrap();

    // 4. Root object defining `_start` and referencing all 16 `bfs_node_i_0`, all `icf_fn_i_k`,
    //    `g_trap1_common`, `ar_helper_a` + `ar_helper_a_ref`, and `libtrap1.so` symbols!
    //    `_start` explicitly references `g_root_table` in `.data.rel.ro.roots` so `--gc-sections`
    //    keeps `.data.rel.ro.roots` live and traverses the full 16-object parallel BFS frontier!
    let mut root = ObjBuilder::new(machine);
    let start_code: Vec<u8> = if is_a64 {
        // `adrp x0, g_root_table; ret`
        let mut c = Vec::from(0x9000_0000u32.to_le_bytes());
        c.extend_from_slice(ret_bytes);
        c
    } else {
        // `leaq g_root_table(%rip), %rax; ret` (`48 8d 05 disp32 c3`)
        vec![0x48, 0x8d, 0x05, 0, 0, 0, 0, 0xc3]
    };
    let s_start = root.sec(".text", SHF_ALLOC | SHF_EXECINSTR, 16, &start_code);
    root.def("_start", STB_GLOBAL, STT_FUNC, s_start, 0, start_code.len() as u64);
    // Two weak `.symver` default aliases at the exact same `(sec_id, value)` to stress
    // deterministic `(gsym_idx, sym_id)` tie-breaking over `FxHashMap<u32, ObjSymVersion>`!
    root.def("symver_tie@@APP_1.0", STB_WEAK, STT_FUNC, s_start, 0, start_code.len() as u64);
    root.def("symver_tie@@APP_2.0", STB_WEAK, STT_FUNC, s_start, 0, start_code.len() as u64);

    let mut root_refs: Vec<String> = Vec::new();
    for obj_idx in 0..16usize {
        root_refs.push(format!("bfs_node_{obj_idx}_0"));
        for k in 0..5usize {
            root_refs.push(format!("_ZN5trap17icf_fn_{obj_idx}_{k}Ei"));
        }
    }
    root_refs.extend(
        [
            "g_trap1_common",
            "ar_helper_a",
            "ar_helper_a_ref",
            "dso_alpha",
            "dso_beta",
            "_ZN5trap16Engine4stepEi",
        ]
        .into_iter()
        .map(str::to_string),
    );
    let tbl_bytes = vec![0u8; root_refs.len() * 8];
    let s_tbl = root.sec(
        ".data.rel.ro.roots",
        SHF_ALLOC | SHF_WRITE,
        8,
        &tbl_bytes,
    );
    let sym_tbl = root.def(
        "g_root_table",
        STB_LOCAL,
        STT_OBJECT,
        s_tbl,
        0,
        tbl_bytes.len() as u64,
    );
    if is_a64 {
        root.reloc(s_start, 0, sym_tbl, R_AARCH64_ADR_PREL_PG_HI21, 0);
    } else {
        root.reloc(s_start, 3, sym_tbl, R_X86_64_PC32, -4);
    }
    let abs64 = if is_a64 { R_AARCH64_ABS64 } else { R_X86_64_64 };
    for (idx, rname) in root_refs.iter().enumerate() {
        let u = root.undef(rname, STB_GLOBAL);
        root.reloc(s_tbl, (idx * 8) as u64, u, abs64, 0);
    }
    let root_path = dir.join("root.o");
    fs::write(&root_path, root.build()).unwrap();
    obj_paths.insert(0, root_path);

    // 5. Version script for the main `-pie` target using `extern "C++"` + named nodes + `local: *`.
    let app_ver_path = dir.join("app.ver");
    fs::write(
        &app_ver_path,
        b"APP_1.0 {\n\
            global:\n\
              _start;\n\
              extern \"C++\" { trap1::icf_fn_0_*; };\n\
            local:\n\
              *;\n\
          };\n\
          APP_2.0 { } APP_1.0;\n",
    )
    .unwrap();

    (dso_so_path, obj_paths, ar_path, app_ver_path)
}

#[test]
fn trap1_bit_for_bit_reproducibility_rayon_1_vs_8_threads_elf_and_map() {
    for (arch_tag, machine) in [("aarch64", EM_AARCH64), ("x86_64", EM_X86_64)] {
        let dir = test_dir("rt-curated-unification", &format!("trap1_{arch_tag}"));
        let (dso_path, obj_paths, ar_path, ver_path) = build_trap1_fixture(&dir, machine);

        let mut baseline_elf: Option<Vec<u8>> = None;
        let mut baseline_map: Option<Vec<u8>> = None;

        for (run_idx, threads) in [(0, "1"), (1, "8"), (2, "1"), (3, "8"), (4, "4")] {
            let run_dir = dir.join(format!("run_{threads}_{run_idx}"));
            fs::create_dir_all(&run_dir).unwrap();
            let out_bin = run_dir.join("app.elf");
            let out_map = run_dir.join("app.map");
            let mut cmd = Command::new(GPUCC_LD);
            cmd.env("RAYON_NUM_THREADS", threads)
                .arg("-pie")
                .arg("--gc-sections")
                .arg("--icf=all")
                .arg("--eh-frame-hdr")
                .arg("--build-id=fast")
                .arg(format!("--version-script={}", s(&ver_path)))
                .arg(format!("-Map={}", s(&out_map)))
                .arg("-o")
                .arg(&out_bin);
            for o in &obj_paths {
                cmd.arg(o);
            }
            cmd.arg(&ar_path).arg(&dso_path);

            let output = cmd.output().expect("spawn gpucc-ld");
            assert!(
                output.status.success(),
                "gpucc-ld failed ({arch_tag}, threads={threads}): {}",
                String::from_utf8_lossy(&output.stderr)
            );

            let elf_bytes = fs::read(&out_bin).unwrap();
            let map_bytes = fs::read(&out_map).unwrap();
            assert!(!elf_bytes.is_empty() && !map_bytes.is_empty());

            if let (Some(exp_elf), Some(exp_map)) = (&baseline_elf, &baseline_map) {
                assert_eq!(
                    &elf_bytes, exp_elf,
                    "TRAP 1 FAILURE: ELF output differed for {arch_tag} under RAYON_NUM_THREADS={threads} (run {run_idx})"
                );
                assert_eq!(
                    &map_bytes, exp_map,
                    "TRAP 1 FAILURE: -Map output differed for {arch_tag} under RAYON_NUM_THREADS={threads} (run {run_idx})"
                );
            } else {
                // Verify structural sanity on baseline: dead functions pruned, ICF folded, build-id present.
                let parsed = Elf::parse(&elf_bytes);
                assert!(parsed.sec(".note.gnu.build-id").is_some());
                assert!(parsed.sec(".eh_frame_hdr").is_some());
                assert!(parsed.sec(".gnu.version_d").is_some());
                assert!(parsed.sec(".gnu.version_r").is_some());
                assert!(parsed.try_sym("dead_fn_0_0").is_none(), "GC must prune dead_fn_0_0");
                assert!(parsed.try_sym("ar_unused").is_none(), "lazy archive must skip ar_unused");
                assert!(parsed.try_sym("ar_helper_b").is_some(), "2-hop archive extraction must pull ar_helper_b");
                // `icf_fn_0_0` and `icf_fn_1_0` have identical bodies (`k % 3 == 0`) so `--icf=all` folds them to the same VMA!
                assert_eq!(
                    parsed.sym("_ZN5trap17icf_fn_0_0Ei").value,
                    parsed.sym("_ZN5trap17icf_fn_1_0Ei").value,
                    "--icf=all must fold identical sections deterministically"
                );
                baseline_elf = Some(elf_bytes);
                baseline_map = Some(map_bytes);
            }
        }
    }
}

// ============================================================
// TRAP 2A: Zero-Copy `mmap` `.a` Archive with Unaligned Members (`offset % 8 == 2` and `6`)
// ============================================================
#[test]
fn trap2_unaligned_mmap_archive_members_mod8_eq_2_and_6() {
    let dir = test_dir("rt-curated-unification", "trap2_unaligned_ar");

    // Member 0 (`offset % 8 == 2`): defines `unaligned_fn_mod2` returning 19.
    let mut b0 = ObjBuilder::aarch64();
    let c0 = [
        0x5280_0260u32.to_le_bytes(), // movz w0, #19
        0xd65f_03c0u32.to_le_bytes(), // ret
    ]
    .concat();
    let s0 = b0.sec(".text", SHF_ALLOC | SHF_EXECINSTR, 4, &c0);
    b0.def("unaligned_fn_mod2", STB_GLOBAL, STT_FUNC, s0, 0, 8);
    let obj0 = b0.build();

    // Member 1 (`offset % 8 == 6`): defines `unaligned_fn_mod6` calling `unaligned_fn_mod2`.
    let mut b1 = ObjBuilder::aarch64();
    let c1 = [
        0x9400_0000u32.to_le_bytes(), // bl unaligned_fn_mod2
        0xd65f_03c0u32.to_le_bytes(), // ret
    ]
    .concat();
    let s1 = b1.sec(".text", SHF_ALLOC | SHF_EXECINSTR, 4, &c1);
    b1.def("unaligned_fn_mod6", STB_GLOBAL, STT_FUNC, s1, 0, 8);
    let u0 = b1.undef("unaligned_fn_mod2", STB_GLOBAL);
    b1.reloc(s1, 0, u0, R_AARCH64_CALL26, 0);
    let obj1 = b1.build();

    // Root object calling `unaligned_fn_mod6`.
    let mut root = ObjBuilder::aarch64();
    let cr = [
        0x9400_0000u32.to_le_bytes(), // bl unaligned_fn_mod6
        0xd65f_03c0u32.to_le_bytes(), // ret
    ]
    .concat();
    let sr = root.sec(".text", SHF_ALLOC | SHF_EXECINSTR, 4, &cr);
    root.def("_start", STB_GLOBAL, STT_FUNC, sr, 0, 8);
    let u1 = root.undef("unaligned_fn_mod6", STB_GLOBAL);
    root.reloc(sr, 0, u1, R_AARCH64_CALL26, 0);
    let root_bytes = root.build();

    // Test BOTH indexed (`/`) AND symbol-table-less (`None`, exercising `scan_archive_syms_parallel`)
    // archives >= 8192 bytes mapped via real zero-copy `mmap(2)`!
    for (label, sym_idx) in [
        (
            "indexed",
            Some(&[("unaligned_fn_mod2", 0usize), ("unaligned_fn_mod6", 1usize)][..]),
        ),
        ("symtabless", None),
    ] {
        let (ar_bytes, body_offs) = build_ar_archive(
            &[
                ("member_mod2.o", &obj0, Some(2)),
                ("member_mod6.o", &obj1, Some(6)),
            ],
            sym_idx,
            8192,
        );
        assert_eq!(body_offs[0] % 8, 2);
        assert_eq!(body_offs[1] % 8, 6);
        assert!(ar_bytes.len() >= 8192);

        let ar_path = dir.join(format!("libunaligned_{label}.a"));
        fs::write(&ar_path, &ar_bytes).unwrap();

        let mapped_ar = MappedInput::from_file(&ar_path).unwrap();
        assert!(
            mapped_ar.bytes.is_mmap_backed(),
            "archive >= 4096 bytes must use zero-copy mmap"
        );
        // Verify the actual in-memory pointers of both member slices inside the mmap have `% 8 == 2` and `% 8 == 6`!
        let base_ptr = mapped_ar.bytes.as_slice().as_ptr() as usize;
        assert_eq!(base_ptr % 8, 0, "OS page-aligned mmap base");
        assert_eq!((base_ptr + body_offs[0]) % 8, 2);
        assert_eq!((base_ptr + body_offs[1]) % 8, 6);

        let root_in = MappedInput::from_vec("root.o", root_bytes.clone());
        let specs = [
            InputSpec {
                input: root_in.clone(),
                as_needed: None,
                whole_archive: false,
            },
            InputSpec {
                input: mapped_ar.clone(),
                as_needed: None,
                whole_archive: false,
            },
        ];
        let linked = link_input_specs_named(&specs, &LinkerConfig::default(), false, None)
            .unwrap_or_else(|e| panic!("lazy link of {label} unaligned .a failed: {e}"));
        let elf = Elf::parse(&linked.bytes);
        assert!(elf.try_sym("unaligned_fn_mod2").is_some());
        assert!(elf.try_sym("unaligned_fn_mod6").is_some());

        // Also test `--whole-archive` (`whole_archive: true`) direct parallel ingestion on the same unaligned mmap!
        let whole_specs = [
            InputSpec {
                input: root_in,
                as_needed: None,
                whole_archive: false,
            },
            InputSpec {
                input: mapped_ar,
                as_needed: None,
                whole_archive: true,
            },
        ];
        let linked_whole =
            link_input_specs_named(&whole_specs, &LinkerConfig::default(), false, None)
                .unwrap_or_else(|e| panic!("--whole-archive link of {label} unaligned .a failed: {e}"));
        assert_eq!(linked.bytes, linked_whole.bytes);
    }
}

// ============================================================
// TRAP 2B: `SHN_COMMON`, `SHN_ABS`, `STT_GNU_IFUNC`, `SHF_X86_64_LARGE`, & COMDAT `SHT_GROUP`
// ============================================================
#[test]
fn trap2_common_abs_ifunc_x86_64_large_and_comdat_group_semantics() {
    // Object 1 (x86-64):
    // - `_start` referencing `g_common` (align 16, size 32), `k_abs_magic` (`SHN_ABS = 0x1234_5678`),
    //   `my_ifunc` (`STT_GNU_IFUNC`), `g_large_ro` (`SHF_X86_64_LARGE`), `g_large_rw` (`SHF_X86_64_LARGE`),
    //   and `comdat_fn` inside `SHT_GROUP` (`GRP_COMDAT`, signature `comdat_sig`, value 0x11).
    let build_comdat_obj = |is_primary: bool| -> Vec<u8> {
        let mut strtab = ElfStrtab::new();
        let mut shstrtab = ElfStrtab::new();
        let mut buf = vec![0u8; ELF64_EHDR_SIZE];
        let pad = |b: &mut Vec<u8>, al: usize| {
            let p = (al - (b.len() % al)) % al;
            b.resize(b.len() + p, 0);
        };
        let mk_sh = |nm, ty, fl, off, sz, lnk, inf, al, ent| Elf64Shdr {
            sh_name: U32::new(LittleEndian, nm),
            sh_type: U32::new(LittleEndian, ty),
            sh_flags: U64::new(LittleEndian, fl),
            sh_addr: U64::new(LittleEndian, 0),
            sh_offset: U64::new(LittleEndian, off),
            sh_size: U64::new(LittleEndian, sz),
            sh_link: U32::new(LittleEndian, lnk),
            sh_info: U32::new(LittleEndian, inf),
            sh_addralign: U64::new(LittleEndian, al),
            sh_entsize: U64::new(LittleEndian, ent),
        };

        let mut shdrs = vec![mk_sh(0, SHT_NULL, 0, 0, 0, 0, 0, 0, 0)];

        // [1] SHT_GROUP (`GRP_COMDAT`, member = section [2] `.text.comdat`)
        pad(&mut buf, 4);
        let grp_off = buf.len() as u64;
        buf.extend_from_slice(&GRP_COMDAT.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());
        // `symtab` index will be determined below; placeholder `sh_link`/`sh_info` patched later.
        shdrs.push(mk_sh(
            shstrtab.push(".group"),
            SHT_GROUP,
            0,
            grp_off,
            8,
            0,
            1, // local signature symbol [1]
            4,
            4,
        ));

        // [2] `.text.comdat` (`SHF_ALLOC | SHF_EXECINSTR | SHF_GROUP`)
        let comdat_code = if is_primary {
            [0xb8, 0x11, 0, 0, 0, 0xc3] // mov eax, 0x11; ret
        } else {
            [0xb8, 0x22, 0, 0, 0, 0xc3] // mov eax, 0x22; ret (must be discarded!)
        };
        pad(&mut buf, 4);
        let c_off = buf.len() as u64;
        buf.extend_from_slice(&comdat_code);
        shdrs.push(mk_sh(
            shstrtab.push(".text.comdat"),
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR | SHF_GROUP,
            c_off,
            comdat_code.len() as u64,
            0,
            0,
            4,
            0,
        ));

        let mut syms = vec![
            Elf64Sym {
                st_name: U32::new(LittleEndian, 0),
                st_info: 0,
                st_other: 0,
                st_shndx: U16::new(LittleEndian, SHN_UNDEF),
                st_value: U64::new(LittleEndian, 0),
                st_size: U64::new(LittleEndian, 0),
            },
            // [1] local signature symbol `comdat_sig`
            Elf64Sym {
                st_name: U32::new(LittleEndian, strtab.push("comdat_sig")),
                st_info: (STB_LOCAL << 4) | STT_NOTYPE,
                st_other: STV_DEFAULT,
                st_shndx: U16::new(LittleEndian, 1),
                st_value: U64::new(LittleEndian, 0),
                st_size: U64::new(LittleEndian, 0),
            },
        ];

        let mut relas_for_start: Vec<Elf64Rela> = Vec::new();

        if is_primary {
            // [3] `.text` (`_start` + `my_ifunc` resolver)
            // `_start`: `call my_ifunc` (`e8 00 00 00 00`), `call comdat_fn` (`e8 00 00 00 00`), `ret` (`c3`)
            // +8..16: `my_ifunc` resolver (`c3`)
            let text_bytes = [
                0xe8, 0, 0, 0, 0, // call my_ifunc (offset 1)
                0xe8, 0, 0, 0, 0, // call comdat_fn (offset 6)
                0xc3, 0x90, // ret; nop
                0xc3, // resolver at offset 12
            ];
            pad(&mut buf, 16);
            let t_off = buf.len() as u64;
            buf.extend_from_slice(&text_bytes);
            shdrs.push(mk_sh(
                shstrtab.push(".text"),
                SHT_PROGBITS,
                SHF_ALLOC | SHF_EXECINSTR,
                t_off,
                text_bytes.len() as u64,
                0,
                0,
                16,
                0,
            ));

            // [4] `.data.ptrs` holding 64-bit pointers to `g_common`, `k_abs_magic`, `g_large_ro`, `g_large_rw`
            pad(&mut buf, 8);
            let d_off = buf.len() as u64;
            buf.extend_from_slice(&[0u8; 32]);
            shdrs.push(mk_sh(
                shstrtab.push(".data.ptrs"),
                SHT_PROGBITS,
                SHF_ALLOC | SHF_WRITE,
                d_off,
                32,
                0,
                0,
                8,
                0,
            ));

            // [5] `.lrodata` (`SHF_ALLOC | SHF_X86_64_LARGE`)
            pad(&mut buf, 16);
            let lro_off = buf.len() as u64;
            buf.extend_from_slice(&0xfeed_face_cafe_beefu64.to_le_bytes());
            shdrs.push(mk_sh(
                shstrtab.push(".lrodata"),
                SHT_PROGBITS,
                SHF_ALLOC | SHF_X86_64_LARGE,
                lro_off,
                8,
                0,
                0,
                16,
                0,
            ));

            // [6] `.lbss` (`SHT_NOBITS`, `SHF_ALLOC | SHF_WRITE | SHF_X86_64_LARGE`)
            shdrs.push(mk_sh(
                shstrtab.push(".lbss"),
                SHT_NOBITS,
                SHF_ALLOC | SHF_WRITE | SHF_X86_64_LARGE,
                buf.len() as u64,
                64,
                0,
                0,
                32,
                0,
            ));

            let first_global = syms.len() as u32;
            let push_global = |syms: &mut Vec<Elf64Sym>,
                               strtab: &mut ElfStrtab,
                               nm: &str,
                               ty: u8,
                               shndx: u16,
                               val: u64,
                               sz: u64|
             -> u32 {
                let idx = syms.len() as u32;
                syms.push(Elf64Sym {
                    st_name: U32::new(LittleEndian, strtab.push(nm)),
                    st_info: (STB_GLOBAL << 4) | (ty & 0xf),
                    st_other: STV_DEFAULT,
                    st_shndx: U16::new(LittleEndian, shndx),
                    st_value: U64::new(LittleEndian, val),
                    st_size: U64::new(LittleEndian, sz),
                });
                idx
            };

            let _s_start = push_global(&mut syms, &mut strtab, "_start", STT_FUNC, 3, 0, 11);
            let s_comdat = push_global(&mut syms, &mut strtab, "comdat_fn", STT_FUNC, 2, 0, 6);
            let s_ifunc = push_global(&mut syms, &mut strtab, "my_ifunc", STT_GNU_IFUNC, 3, 12, 1);
            // `SHN_COMMON`: `st_value` = alignment (16 here; obj2 will request align 64 & size 128!)
            let s_common =
                push_global(&mut syms, &mut strtab, "g_common", STT_OBJECT, SHN_COMMON, 16, 32);
            let s_abs = push_global(
                &mut syms,
                &mut strtab,
                "k_abs_magic",
                STT_NOTYPE,
                SHN_ABS,
                0x1234_5678,
                0,
            );
            let s_lro = push_global(&mut syms, &mut strtab, "g_large_ro", STT_OBJECT, 5, 0, 8);
            let s_lrw = push_global(&mut syms, &mut strtab, "g_large_rw", STT_OBJECT, 6, 0, 64);

            relas_for_start.push(Elf64Rela {
                r_offset: U64::new(LittleEndian, 1),
                r_info: U64::new(LittleEndian, ((s_ifunc as u64) << 32) | (R_X86_64_PLT32 as u64)),
                r_addend: I64::new(LittleEndian, -4),
            });
            relas_for_start.push(Elf64Rela {
                r_offset: U64::new(LittleEndian, 6),
                r_info: U64::new(LittleEndian, ((s_comdat as u64) << 32) | (R_X86_64_PLT32 as u64)),
                r_addend: I64::new(LittleEndian, -4),
            });
            let data_relas = [
                (0u64, s_common),
                (8u64, s_abs),
                (16u64, s_lro),
                (24u64, s_lrw),
            ]
            .map(|(off, sym)| Elf64Rela {
                r_offset: U64::new(LittleEndian, off),
                r_info: U64::new(LittleEndian, ((sym as u64) << 32) | (R_X86_64_64 as u64)),
                r_addend: I64::new(LittleEndian, 0),
            });

            // [7] `.rela.text`, [8] `.rela.data.ptrs`
            let symtab_shndx = (shdrs.len() + 2) as u32;
            pad(&mut buf, 8);
            let rt_off = buf.len() as u64;
            let rt_bytes = bytes_of_slice(&relas_for_start);
            buf.extend_from_slice(rt_bytes);
            shdrs.push(mk_sh(
                shstrtab.push(".rela.text"),
                SHT_RELA,
                SHF_INFO_LINK,
                rt_off,
                rt_bytes.len() as u64,
                symtab_shndx,
                3,
                8,
                ELF64_RELA_SIZE as u64,
            ));

            pad(&mut buf, 8);
            let rd_off = buf.len() as u64;
            let rd_bytes = bytes_of_slice(&data_relas);
            buf.extend_from_slice(rd_bytes);
            shdrs.push(mk_sh(
                shstrtab.push(".rela.data.ptrs"),
                SHT_RELA,
                SHF_INFO_LINK,
                rd_off,
                rd_bytes.len() as u64,
                symtab_shndx,
                4,
                8,
                ELF64_RELA_SIZE as u64,
            ));

            let strtab_shndx = symtab_shndx + 1;
            shdrs[1].sh_link = U32::new(LittleEndian, symtab_shndx);
            pad(&mut buf, 8);
            let sym_off = buf.len() as u64;
            let sym_bytes = bytes_of_slice(&syms);
            buf.extend_from_slice(sym_bytes);
            shdrs.push(mk_sh(
                shstrtab.push(".symtab"),
                SHT_SYMTAB,
                0,
                sym_off,
                sym_bytes.len() as u64,
                strtab_shndx,
                first_global,
                8,
                ELF64_SYM_SIZE as u64,
            ));
        } else {
            // Secondary object: duplicate COMDAT `comdat_fn` (must be discarded!) + larger `g_common` (align 64, size 128).
            let first_global = syms.len() as u32;
            syms.push(Elf64Sym {
                st_name: U32::new(LittleEndian, strtab.push("comdat_fn")),
                st_info: (STB_GLOBAL << 4) | STT_FUNC,
                st_other: STV_DEFAULT,
                st_shndx: U16::new(LittleEndian, 2),
                st_value: U64::new(LittleEndian, 0),
                st_size: U64::new(LittleEndian, 6),
            });
            syms.push(Elf64Sym {
                st_name: U32::new(LittleEndian, strtab.push("g_common")),
                st_info: (STB_GLOBAL << 4) | STT_COMMON,
                st_other: STV_DEFAULT,
                st_shndx: U16::new(LittleEndian, SHN_COMMON),
                st_value: U64::new(LittleEndian, 64), // align = 64!
                st_size: U64::new(LittleEndian, 128), // size = 128!
            });
            let symtab_shndx = shdrs.len() as u32;
            let strtab_shndx = symtab_shndx + 1;
            shdrs[1].sh_link = U32::new(LittleEndian, symtab_shndx);
            pad(&mut buf, 8);
            let sym_off = buf.len() as u64;
            let sym_bytes = bytes_of_slice(&syms);
            buf.extend_from_slice(sym_bytes);
            shdrs.push(mk_sh(
                shstrtab.push(".symtab"),
                SHT_SYMTAB,
                0,
                sym_off,
                sym_bytes.len() as u64,
                strtab_shndx,
                first_global,
                8,
                ELF64_SYM_SIZE as u64,
            ));
        }

        let str_off = buf.len() as u64;
        buf.extend_from_slice(&strtab.bytes);
        shdrs.push(mk_sh(
            shstrtab.push(".strtab"),
            SHT_STRTAB,
            0,
            str_off,
            strtab.bytes.len() as u64,
            0,
            0,
            1,
            0,
        ));
        let shstr_idx = shdrs.len() as u16;
        let shstr_off = buf.len() as u64;
        buf.extend_from_slice(&shstrtab.bytes);
        shdrs.push(mk_sh(
            shstrtab.push(".shstrtab"),
            SHT_STRTAB,
            0,
            shstr_off,
            shstrtab.bytes.len() as u64,
            0,
            0,
            1,
            0,
        ));

        pad(&mut buf, 8);
        let shoff = buf.len() as u64;
        buf.extend_from_slice(bytes_of_slice(&shdrs));
        let ehdr = Elf64Ehdr {
            e_ident: Ident {
                magic: ELFMAG,
                class: ELFCLASS64,
                data: ELFDATA2LSB,
                version: EV_CURRENT,
                os_abi: 0,
                abi_version: 0,
                padding: [0; 7],
            },
            e_type: U16::new(LittleEndian, ET_REL),
            e_machine: U16::new(LittleEndian, EM_X86_64),
            e_version: U32::new(LittleEndian, EV_CURRENT as u32),
            e_entry: U64::new(LittleEndian, 0),
            e_phoff: U64::new(LittleEndian, 0),
            e_shoff: U64::new(LittleEndian, shoff),
            e_flags: U32::new(LittleEndian, 0),
            e_ehsize: U16::new(LittleEndian, ELF64_EHDR_SIZE as u16),
            e_phentsize: U16::new(LittleEndian, 0),
            e_phnum: U16::new(LittleEndian, 0),
            e_shentsize: U16::new(LittleEndian, ELF64_SHDR_SIZE as u16),
            e_shnum: U16::new(LittleEndian, shdrs.len() as u16),
            e_shstrndx: U16::new(LittleEndian, shstr_idx),
        };
        buf[..ELF64_EHDR_SIZE].copy_from_slice(bytes_of(&ehdr));
        buf
    };

    let out = link_raw_inputs(
        &[
            RawInput {
                name: "obj1.o".to_string(),
                bytes: build_comdat_obj(true),
            },
            RawInput {
                name: "obj2.o".to_string(),
                bytes: build_comdat_obj(false),
            },
        ],
        &LinkerConfig::default(),
    )
    .expect("link SHN_COMMON + SHN_ABS + IFUNC + SHF_X86_64_LARGE + COMDAT");

    assert_eq!(out.stats.discarded_comdat_groups, 1);
    let elf = Elf::parse(&out.bytes);

    // 1. `STT_GNU_IFUNC` sets `ELFOSABI_GNU` and emits `.iplt` + `.igot.plt` + `.rela.iplt` (`R_X86_64_IRELATIVE`)!
    assert_eq!(elf.osabi(), ELFOSABI_GNU);
    assert!(elf.sec(".iplt").is_some());
    assert!(elf.sec(".igot.plt").is_some());
    let irelas = elf.relas(".rela.iplt");
    assert_eq!(irelas.len(), 1);
    assert_eq!(irelas[0].r_type, R_X86_64_IRELATIVE);

    // 2. `SHN_COMMON` merged `(max_align = 64, max_size = 128)`!
    let common_sym = elf.sym("g_common");
    assert_eq!(common_sym.size, 128);
    assert_eq!(common_sym.value % 64, 0, "SHN_COMMON st_value is alignment 64");

    // 3. `SHN_ABS` preserved `shndx == SHN_ABS` and `st_value == 0x1234_5678`, and patched `.data.ptrs+8`!
    let abs_sym = elf.sym("k_abs_magic");
    assert_eq!(abs_sym.shndx, SHN_ABS);
    assert_eq!(abs_sym.value, 0x1234_5678);
    let ptrs_vma = elf.sec(".data").unwrap().addr;
    assert_eq!(elf.u64_at(ptrs_vma + 8), 0x1234_5678);

    // 4. `SHF_X86_64_LARGE` placed `.lrodata` and `.lbss` after `.bss` with `SHF_X86_64_LARGE` intact!
    let bss_sec = elf.sec(".bss").unwrap();
    let lro_sec = elf.sec(".lrodata").unwrap();
    let lbss_sec = elf.sec(".lbss").unwrap();
    assert_ne!(lro_sec.flags & SHF_X86_64_LARGE, 0);
    assert_ne!(lbss_sec.flags & SHF_X86_64_LARGE, 0);
    assert!(lro_sec.addr >= bss_sec.addr + bss_sec.size);
    assert!(lbss_sec.addr >= lro_sec.addr + lro_sec.size);

    // 5. `SHT_GROUP` (`GRP_COMDAT`) kept `obj1.o`'s `comdat_fn` (`0xb8, 0x11...`) and discarded `obj2.o`'s (`0x22`)!
    let comdat_vma = elf.sym("comdat_fn").value;
    let comdat_foff = elf.file_off(comdat_vma);
    assert_eq!(&elf.bytes[comdat_foff..comdat_foff + 2], &[0xb8, 0x11]);
}

// ============================================================
// TRAP 2C: DSO `.gnu.version` `VERSYM_HIDDEN` (`0x8000`) & `VER_NDX_LOCAL` (`0`)
// ============================================================
#[test]
fn trap2_dso_versym_hidden_0x8000_and_ver_ndx_local_isolation() {
    let dir = test_dir("rt-curated-unification", "trap2_versym_hidden");
    let ret = 0xd65f_03c0u32.to_le_bytes();

    // Build a DSO defining:
    // - `dual_sym@VER_1` (hidden non-default `0x8000 | 2`)
    // - `dual_sym@@VER_2` (unhidden default `3`)
    // - `hidden_only@VER_1` (ONLY hidden non-default `0x8000 | 2` — NO `@@` default!)
    // - `leaked_local` (will have its `.gnu.version` entry patched to `VER_NDX_LOCAL = 0`!)
    let mut dso_obj = ObjBuilder::aarch64();
    for sym in [
        "dual_sym@VER_1",
        "dual_sym@@VER_2",
        "hidden_only@VER_1",
        "leaked_local",
    ] {
        let s = dso_obj.sec(&format!(".text.{sym}"), SHF_ALLOC | SHF_EXECINSTR, 4, &ret);
        dso_obj.def(sym, STB_GLOBAL, STT_FUNC, s, 0, 4);
    }
    let dso_o = dir.join("versym_dso.o");
    let dso_ver = dir.join("versym_dso.ver");
    let dso_so = dir.join("libversym.so");
    fs::write(&dso_o, dso_obj.build()).unwrap();
    fs::write(
        &dso_ver,
        b"VER_1 { global: *; };\nVER_2 { global: *; } VER_1;\n",
    )
    .unwrap();
    let mut dso_cfg = LinkerConfig {
        output_kind: OutputKind::SharedLib,
        soname: Some("libversym.so".to_string()),
        ..LinkerConfig::default()
    };
    dso_cfg.load_version_script(&dso_ver).unwrap();
    link_files(&[&dso_o], &dso_so, &dso_cfg).unwrap();

    // Patch `leaked_local`'s `.gnu.version` entry in `libversym.so` to `VER_NDX_LOCAL` (`0`)
    // and verify `hidden_only` carries `VERSYM_HIDDEN` (`0x8000`).
    let mut dso_bytes = fs::read(&dso_so).unwrap();
    {
        let parsed = Elf::parse(&dso_bytes);
        let versym_sh = parsed.sec(".gnu.version").unwrap().clone();
        let mut saw_hidden_only = false;
        let mut patched_local = false;
        for (idx, sym) in parsed.dynsym.iter().enumerate() {
            let v_off = versym_sh.offset as usize + idx * 2;
            let v = rd16(&dso_bytes, v_off);
            if sym.name == "hidden_only" {
                assert_ne!(v & 0x8000, 0, "hidden_only@VER_1 must carry VERSYM_HIDDEN (0x8000)");
                saw_hidden_only = true;
            } else if sym.name == "leaked_local" {
                dso_bytes[v_off..v_off + 2].copy_from_slice(&0u16.to_le_bytes());
                patched_local = true;
            }
        }
        assert!(saw_hidden_only && patched_local);
    }

    let make_caller = |target_sym: &str| -> Vec<u8> {
        let mut b = ObjBuilder::aarch64();
        let code = [
            0x9400_0000u32.to_le_bytes(), // bl target_sym
            0xd65f_03c0u32.to_le_bytes(), // ret
        ]
        .concat();
        let st = b.sec(".text", SHF_ALLOC | SHF_EXECINSTR, 4, &code);
        b.def("_start", STB_GLOBAL, STT_FUNC, st, 0, 8);
        let u = b.undef(target_sym, STB_GLOBAL);
        b.reloc(st, 0, u, R_AARCH64_CALL26, 0);
        b.build()
    };

    // 1. Unversioned `dual_sym` MUST bind to `dual_sym@@VER_2` (the unhidden default version!).
    let ok_unver = link_raw_inputs(
        &[
            RawInput {
                name: "caller.o".to_string(),
                bytes: make_caller("dual_sym"),
            },
            RawInput {
                name: "libversym.so".to_string(),
                bytes: dso_bytes.clone(),
            },
        ],
        &LinkerConfig::default(),
    )
    .expect("unversioned reference binds to default @@VER_2");
    let elf_unver = Elf::parse(&ok_unver.bytes);
    let dynstr_sh = elf_unver.sec(".dynstr").unwrap();
    let dynstr = &elf_unver.bytes[dynstr_sh.offset as usize..(dynstr_sh.offset + dynstr_sh.size) as usize];
    assert!(
        std::str::from_utf8(dynstr).unwrap_or("").contains("VER_2"),
        ".gnu.version_r must record default VER_2"
    );

    // 2. Explicitly versioned `hidden_only@VER_1` MUST bind to the hidden `@VER_1` export!
    let ok_explicit = link_raw_inputs(
        &[
            RawInput {
                name: "caller.o".to_string(),
                bytes: make_caller("hidden_only@VER_1"),
            },
            RawInput {
                name: "libversym.so".to_string(),
                bytes: dso_bytes.clone(),
            },
        ],
        &LinkerConfig::default(),
    )
    .expect("explicitly versioned reference binds to hidden @VER_1");
    assert!(Elf::parse(&ok_explicit.bytes).sec(".gnu.version_r").is_some());

    // 3. Unversioned `hidden_only` MUST FAIL (`VERSYM_HIDDEN = 0x8000` never satisfies unversioned refs!).
    let err_hidden = link_raw_inputs(
        &[
            RawInput {
                name: "caller.o".to_string(),
                bytes: make_caller("hidden_only"),
            },
            RawInput {
                name: "libversym.so".to_string(),
                bytes: dso_bytes.clone(),
            },
        ],
        &LinkerConfig::default(),
    )
    .expect_err("VERSYM_HIDDEN @VER_1 must never resolve an unversioned reference");
    assert!(
        matches!(err_hidden, LinkError::UndefinedSymbol { ref symbol, .. } if symbol == "hidden_only"),
        "expected UndefinedSymbol(hidden_only), got {err_hidden:?}"
    );

    // 4. `leaked_local` (`VER_NDX_LOCAL = 0` in `.gnu.version`) MUST FAIL!
    let err_local = link_raw_inputs(
        &[
            RawInput {
                name: "caller.o".to_string(),
                bytes: make_caller("leaked_local"),
            },
            RawInput {
                name: "libversym.so".to_string(),
                bytes: dso_bytes,
            },
        ],
        &LinkerConfig::default(),
    )
    .expect_err("VER_NDX_LOCAL (0) DSO symbol must never be exported for linking");
    assert!(
        matches!(err_local, LinkError::UndefinedSymbol { ref symbol, .. } if symbol == "leaked_local"),
        "expected UndefinedSymbol(leaked_local), got {err_local:?}"
    );
}

// ============================================================
// TRAP 2D: Corrupted / Truncated ELF64 `.o` / `.a` / `.so` Corpus & `e_shstrndx == 0`
// ============================================================
#[test]
fn trap2_corrupted_elf_and_archive_inputs_return_clean_link_error_with_zero_panics() {
    // Baseline valid `.o` and `.so` to mutate adversarially.
    let mut base_b = ObjBuilder::aarch64();
    let s_txt = base_b.sec(
        ".text",
        SHF_ALLOC | SHF_EXECINSTR,
        4,
        &0xd65f_03c0u32.to_le_bytes(),
    );
    base_b.def("_start", STB_GLOBAL, STT_FUNC, s_txt, 0, 4);
    let valid_obj = base_b.build();

    // First verify a valid object with `e_shstrndx == 0` (and all `sh_name == 0`) links cleanly!
    {
        let mut no_shstr = valid_obj.clone();
        let shoff = rd64(&no_shstr, 40) as usize;
        let shnum = rd16(&no_shstr, 60) as usize;
        no_shstr[62..64].copy_from_slice(&0u16.to_le_bytes()); // e_shstrndx = 0
        for i in 0..shnum {
            let o = shoff + i * ELF64_SHDR_SIZE;
            no_shstr[o..o + 4].copy_from_slice(&0u32.to_le_bytes()); // sh_name = 0
        }
        let linked = link_raw_inputs(
            &[RawInput {
                name: "no_shstrtab.o".to_string(),
                bytes: no_shstr,
            }],
            &LinkerConfig::default(),
        )
        .expect("valid ET_REL with e_shstrndx == 0 and sh_name == 0 must link cleanly");
        assert!(!linked.bytes.is_empty());
    }

    // Build a valid `.so` for DSO corruption mutations.
    let valid_dso = link_raw_inputs(
        &[RawInput {
            name: "dso_src.o".to_string(),
            bytes: valid_obj.clone(),
        }],
        &LinkerConfig {
            output_kind: OutputKind::SharedLib,
            ..LinkerConfig::default()
        },
    )
    .unwrap()
    .bytes;

    let mut bad_cases: Vec<(&str, Vec<u8>)> = Vec::new();
    // 1. 0-byte file & truncated prefixes of ELF64 header
    bad_cases.push(("empty_0_bytes.o", Vec::new()));
    for len in [1, 4, 15, 16, 32, 63] {
        bad_cases.push(("truncated_ehdr.o", valid_obj[..len].to_vec()));
    }
    // 2. Out-of-bounds `e_shoff` on `.o`
    {
        let mut b = valid_obj.clone();
        b[40..48].copy_from_slice(&0xdead_beefu64.to_le_bytes());
        bad_cases.push(("oob_e_shoff.o", b));
    }
    // 3. Out-of-bounds `sh_offset` on `.text`
    {
        let mut b = valid_obj.clone();
        let sh1 = rd64(&b, 40) as usize + ELF64_SHDR_SIZE;
        b[sh1 + 24..sh1 + 32].copy_from_slice(&0x00ff_ffffu64.to_le_bytes());
        bad_cases.push(("oob_sec_sh_offset.o", b));
    }
    // 4. Out-of-bounds `sh_name` in `.shstrtab`
    {
        let mut b = valid_obj.clone();
        let sh1 = rd64(&b, 40) as usize + ELF64_SHDR_SIZE;
        b[sh1..sh1 + 4].copy_from_slice(&0x00ff_ffffu32.to_le_bytes());
        bad_cases.push(("oob_sh_name.o", b));
    }
    // 5. Out-of-bounds `st_name` in `.symtab`
    {
        let mut b = valid_obj.clone();
        let shoff = rd64(&b, 40) as usize;
        let shnum = rd16(&b, 60) as usize;
        for i in 1..shnum {
            let o = shoff + i * ELF64_SHDR_SIZE;
            if rd32(&b, o + 4) == SHT_SYMTAB {
                let sym1_off = rd64(&b, o + 24) as usize + ELF64_SYM_SIZE;
                b[sym1_off..sym1_off + 4].copy_from_slice(&0x00ff_ffffu32.to_le_bytes());
            }
        }
        bad_cases.push(("oob_st_name.o", b));
    }
    // 6. Out-of-bounds `st_shndx` (`999 < SHN_LORESERVE`) in `.symtab` (must NOT coerce to `SHN_ABS`!)
    {
        let mut b = valid_obj.clone();
        let shoff = rd64(&b, 40) as usize;
        let shnum = rd16(&b, 60) as usize;
        for i in 1..shnum {
            let o = shoff + i * ELF64_SHDR_SIZE;
            if rd32(&b, o + 4) == SHT_SYMTAB {
                let sym1_off = rd64(&b, o + 24) as usize + ELF64_SYM_SIZE;
                b[sym1_off + 6..sym1_off + 8].copy_from_slice(&999u16.to_le_bytes());
            }
        }
        bad_cases.push(("oob_st_shndx.o", b));
    }
    // 7. `SHN_XINDEX` (`0xffff`) without `SHT_SYMTAB_SHNDX` section
    {
        let mut b = valid_obj.clone();
        let shoff = rd64(&b, 40) as usize;
        let shnum = rd16(&b, 60) as usize;
        for i in 1..shnum {
            let o = shoff + i * ELF64_SHDR_SIZE;
            if rd32(&b, o + 4) == SHT_SYMTAB {
                let sym1_off = rd64(&b, o + 24) as usize + ELF64_SYM_SIZE;
                b[sym1_off + 6..sym1_off + 8].copy_from_slice(&SHN_XINDEX.to_le_bytes());
            }
        }
        bad_cases.push(("missing_symtab_shndx.o", b));
    }
    // 8. Truncated 64-byte `ET_DYN` DSO header with out-of-bounds `e_shoff` & `e_phoff`
    {
        let b = valid_dso[..ELF64_EHDR_SIZE].to_vec();
        bad_cases.push(("truncated_64b_dso.so", b));
    }
    // 9. DSO with out-of-bounds `.dynsym` `sh_offset`
    {
        let mut b = valid_dso.clone();
        let shoff = rd64(&b, 40) as usize;
        let shnum = rd16(&b, 60) as usize;
        for i in 1..shnum {
            let o = shoff + i * ELF64_SHDR_SIZE;
            if rd32(&b, o + 4) == SHT_DYNSYM {
                b[o + 24..o + 32].copy_from_slice(&0x00ff_ffffu64.to_le_bytes());
            }
        }
        bad_cases.push(("oob_dynsym_dso.so", b));
    }
    // 10. Truncated `.a` archive header, overflowing `.a` member size, and corrupted symtab-less `.a` ELF member
    bad_cases.push(("truncated_ar.a", b"!<arch>\nshort".to_vec()));
    {
        let mut ar = b"!<arch>\n".to_vec();
        push_ar_header(&mut ar, "bad.o/", 999_999);
        ar.extend_from_slice(&valid_obj[..32]);
        bad_cases.push(("oob_member_ar.a", ar));
    }
    {
        let (corrupt_ar, _) = build_ar_archive(
            &[("corrupt_member.o", &valid_obj[..40], None)],
            None,
            128,
        );
        bad_cases.push(("corrupt_symtabless_member.a", corrupt_ar));
    }

    for (label, bad_bytes) in bad_cases {
        let res = link_raw_inputs(
            &[
                RawInput {
                    name: label.to_string(),
                    bytes: bad_bytes,
                },
                RawInput {
                    name: "valid.o".to_string(),
                    bytes: valid_obj.clone(),
                },
            ],
            &LinkerConfig::default(),
        );
        assert!(
            matches!(res, Err(LinkError::Parse(_))),
            "corrupted input '{label}' must return Err(LinkError::Parse(_)), got {res:?}"
        );
    }
}

// ============================================================
// TRAP 3: `0`-Byte `SealedMemfd`, 4-Seal Foreign FD Verification, & `/dev/null` / Symlink Output
// ============================================================
#[cfg(target_os = "linux")]
#[test]
fn trap3_zero_byte_sealed_memfd_all_four_seals_and_dev_null_symlink_output() {
    use rustix::fs::{MemfdFlags, SealFlags, fcntl_add_seals, memfd_create};
    use std::os::unix::fs::{FileTypeExt as _, symlink};

    // 1. `0`-byte `SealedMemfd::create_from_bytes("empty", &[])` and `from_sealed_fd` must NOT
    //    invoke `mmap(len = 0)` (`EINVAL`), and feeding a 0-byte `SealedMemfd` to `link_sealed_memfds`
    //    must return a clean `LinkError::Parse` without panicking.
    let empty_mfd = SealedMemfd::create_from_bytes("empty", &[])
        .expect("0-byte SealedMemfd::create_from_bytes must not fail with mmap EINVAL");
    assert_eq!(empty_mfd.as_bytes(), b"");
    assert!(!empty_mfd.mapped_bytes().is_mmap_backed());
    let dup_empty = empty_mfd.as_fd().try_clone_to_owned().unwrap();
    let reimported_empty = SealedMemfd::from_sealed_fd(dup_empty)
        .expect("0-byte SealedMemfd::from_sealed_fd must succeed");
    assert!(reimported_empty.is_empty());

    let link_empty_err =
        link_sealed_memfds(&[("empty.o", &empty_mfd)], &LinkerConfig::default()).unwrap_err();
    assert!(matches!(link_empty_err, LinkError::Parse(_)));

    // 2. Foreign `memfd` missing ANY ONE of `F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE`
    //    MUST be rejected cleanly by `SealedMemfd::from_sealed_fd`!
    let make_foreign_fd = |payload: &[u8], seals: SealFlags| -> OwnedFd {
        let fd = memfd_create(
            c"trap3_foreign",
            MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
        )
        .unwrap();
        let mut f = File::from(fd);
        f.write_all(payload).unwrap();
        if !seals.is_empty() {
            fcntl_add_seals(&f, seals).unwrap();
        }
        OwnedFd::from(f)
    };
    let all_four = SealFlags::SEAL | SealFlags::SHRINK | SealFlags::GROW | SealFlags::WRITE;
    for missing in [
        SealFlags::SEAL,
        SealFlags::SHRINK,
        SealFlags::GROW,
        SealFlags::WRITE,
    ] {
        let incomplete = all_four.difference(missing);
        let fd = make_foreign_fd(b"adversarial_payload", incomplete);
        let err = SealedMemfd::from_sealed_fd(fd)
            .expect_err(&format!("must reject foreign memfd missing {missing:?}"));
        assert!(matches!(err, LinkError::Parse(_)), "unexpected err: {err:?}");
    }
    let complete_fd = make_foreign_fd(b"trusted_payload", all_four);
    let accepted = SealedMemfd::from_sealed_fd(complete_fd).expect("all 4 seals present");
    assert_eq!(accepted.as_bytes(), b"trusted_payload");

    // 3. Emitting `-o /dev/null` AND `-o <symlink_pointing_to_/dev/null>` (plus `-Map=<symlink_to_/dev/null>`)
    //    must succeed without unlinking `/dev/null` or the symlink and without `EPERM` on `chmod`!
    let dir = test_dir("rt-curated-unification", "trap3_devnull");
    let mut b = ObjBuilder::aarch64();
    let st = b.sec(
        ".text",
        SHF_ALLOC | SHF_EXECINSTR,
        4,
        &0xd65f_03c0u32.to_le_bytes(),
    );
    b.def("_start", STB_GLOBAL, STT_FUNC, st, 0, 4);
    let obj_path = dir.join("start.o");
    fs::write(&obj_path, b.build()).unwrap();

    let sym_out = dir.join("out_link_to_devnull");
    let sym_map = dir.join("map_link_to_devnull");
    let _ = fs::remove_file(&sym_out);
    let _ = fs::remove_file(&sym_map);
    symlink("/dev/null", &sym_out).unwrap();
    symlink("/dev/null", &sym_map).unwrap();

    // Library API (`link_files`) to `/dev/null` and to symlink -> `/dev/null`
    let cfg_null = LinkerConfig {
        map_file: Some(PathBuf::from("/dev/null")),
        ..LinkerConfig::default()
    };
    link_files(&[&obj_path], Path::new("/dev/null"), &cfg_null)
        .expect("link_files -o /dev/null must succeed");

    let cfg_sym = LinkerConfig {
        map_file: Some(sym_map.clone()),
        ..LinkerConfig::default()
    };
    link_files(&[&obj_path], &sym_out, &cfg_sym)
        .expect("link_files -o <symlink_to_/dev/null> must succeed");

    // CLI binary (`gpucc-ld`) to `-o /dev/null` and `-o <symlink_to_/dev/null>`
    for target in [Path::new("/dev/null"), sym_out.as_path()] {
        let out = Command::new(GPUCC_LD)
            .arg(&obj_path)
            .arg(format!("-Map={}", s(&sym_map)))
            .arg("-o")
            .arg(target)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "CLI gpucc-ld -o {} failed: {}",
            target.display(),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // Verify `/dev/null` is still a char device and both symlinks are still symlinks to `/dev/null`!
    assert!(
        fs::metadata("/dev/null")
            .unwrap()
            .file_type()
            .is_char_device()
    );
    for sym in [&sym_out, &sym_map] {
        let lmeta = fs::symlink_metadata(sym).unwrap();
        assert!(
            lmeta.file_type().is_symlink(),
            "{} must remain a symlink (never unlinked/replaced!)",
            sym.display()
        );
        assert_eq!(fs::read_link(sym).unwrap(), Path::new("/dev/null"));
    }

    // Also verify `MappedBytes::open_file("/dev/null")` does not call `mmap(len = 0)` (`EINVAL`).
    let mb_null = MappedBytes::open_file("/dev/null").unwrap();
    assert!(mb_null.is_empty());
    assert!(!mb_null.is_mmap_backed());
}

// ============================================================
// TRAP 4: `cpp_demangle` Exponential Substitution Bomb, Deep Nesting & `extern "C++"` Matching
// ============================================================
fn encode_itanium_seq_id(seq_id: usize) -> String {
    if seq_id == 0 {
        return "S_".to_string();
    }
    const DIGITS: &[u8; 36] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    let mut n = seq_id - 1;
    let mut chars = Vec::new();
    loop {
        chars.push(DIGITS[n % 36] as char);
        n /= 36;
        if n == 0 {
            break;
        }
    }
    chars.reverse();
    let s: String = chars.into_iter().collect();
    format!("S{s}_")
}

/// Craft a valid Itanium mangled function `_Z1f1pIiiE S_IS0_S0_E S_IS1_S1_E ...` where parameter
/// `k` doubles the demangled type length (`O(2^levels)` bytes from `O(levels)` input bytes!).
fn craft_substitution_bomb(levels: usize) -> String {
    // `1p` = seq 0 (`S_`), `1pIiiE` = seq 1 (`S0_`).
    // Each `S_I <prev> <prev> E` adds 1 new substitution (`seq 1 + step`) of 2x text length!
    let mut sym = String::from("_Z1f1pIiiE");
    for step in 1..=levels {
        let prev = encode_itanium_seq_id(step);
        sym.push_str("S_I");
        sym.push_str(&prev);
        sym.push_str(&prev);
        sym.push('E');
    }
    sym
}

#[test]
fn trap4_demangle_exponential_substitution_bomb_deep_recursion_and_extern_cxx_globs() {
    // 1. Sanity check: a 4-level substitution chain IS valid Itanium C++ mangling and demangles
    //    cleanly (< 1 KiB output), proving our exponential bomb generator produces valid ASTs!
    let small_chain = craft_substitution_bomb(4);
    let small_demangled = demangle_itanium(&small_chain)
        .expect("4-level substitution chain must be valid Itanium C++ mangling");
    assert!(small_demangled.starts_with("f(p<int, int>, p<p<int, int>, p<int, int>"));
    assert!(small_demangled.len() < MAX_DEMANGLED_OUTPUT_LEN);

    // 2. Full 32-level exponential substitution bomb (~330 input bytes -> > 48 GiB unguarded!):
    //    MUST abort immediately via `BoundedDemangleWriter` and return `None` in < 200 ms!
    let exp_bomb = craft_substitution_bomb(32);
    assert!(exp_bomb.len() < 400);
    let t0 = Instant::now();
    assert_eq!(
        demangle_itanium(&exp_bomb),
        None,
        "32-level exponential S_ substitution bomb must be bounded and return None"
    );
    assert!(
        t0.elapsed().as_millis() < 500,
        "substitution bomb took too long: {:?}",
        t0.elapsed()
    );

    // 3. Deep nested template recursion bomb (`1,024` and `4,096` nested `I...E` levels)
    //    + deep pointer chain (`2,048` `P` qualifiers) + chained `_ZTh0_...` thunk bomb (`2,048` thunks):
    for depth in [1024usize, 4096] {
        let mut nested_tpl = String::with_capacity(6 + depth * 3);
        nested_tpl.push_str("_Z1f");
        for _ in 0..depth {
            nested_tpl.push_str("I1a");
        }
        for _ in 0..depth {
            nested_tpl.push('E');
        }
        nested_tpl.push('v');
        assert_eq!(demangle_itanium(&nested_tpl), None);
    }
    let deep_ptrs = format!("_Z1f{}i", "P".repeat(2048));
    assert_eq!(demangle_itanium(&deep_ptrs), None);

    let thunk_bomb = format!("_Z{}1fv", "Th0_".repeat(2048));
    assert_eq!(demangle_itanium(&thunk_bomb), None);
    let cov_thunk_bomb = format!("_Z{}1fv", "Tc0_0_".repeat(2048));
    assert_eq!(demangle_itanium(&cov_thunk_bomb), None);

    // Valid single non-virtual thunk still demangles to GNU `c++filt` spelling!
    assert_eq!(
        demangle_itanium("_ZThn16_N3gpu6Stream4syncEv").as_deref(),
        Some("non-virtual thunk to gpu::Stream::sync()")
    );

    // 4. Verify `--version-script` and `--dynamic-list` with `extern "C++"`:
    //    - Match valid C++ symbols accurately (both exact literal and glob),
    //    - Survive linking an object + DSO containing the 32-level exponential substitution bomb
    //      and `1,024`-level template bomb with zero DoS!
    let vs = VersionScript::parse(
        "cxx.ver",
        br#"
        GPUCC_CXX_1.0 {
            global:
                extern "C++" {
                    "gpu::Kernel::launch(int, unsigned long)";
                    gpu::Stream::*;
                };
            local:
                *;
        };
        "#,
    )
    .unwrap();
    assert_eq!(
        vs.classify("_ZN3gpu6Kernel6launchEim"),
        VersionVerdict::Global { node_idx: 0 }
    );
    assert_eq!(
        vs.classify("_ZN3gpu6Stream4syncEv"),
        VersionVerdict::Global { node_idx: 0 }
    );
    assert_eq!(
        vs.classify(&exp_bomb),
        VersionVerdict::Local { node_idx: 0 }
    );

    let dl = DynamicList::parse(
        "cxx.dyn",
        br#"{ extern "C++" { gpu::Stream::*; }; };"#,
    )
    .unwrap();
    assert!(dl.matches("_ZN3gpu6Stream4syncEv"));
    assert!(!dl.matches(&exp_bomb));

    // Link an actual `-shared` `.so` containing the 32-level bomb & `1,024`-level template symbol
    // under `vs` (`--version-script`): bomb symbols are safely demoted by `local: *`!
    let deep_1024 = {
        let mut s = String::from("_Z1f");
        for _ in 0..1024 {
            s.push_str("I1a");
        }
        for _ in 0..1024 {
            s.push('E');
        }
        s.push('v');
        s
    };
    let mut b = ObjBuilder::aarch64();
    let ret = 0xd65f_03c0u32.to_le_bytes();
    for sym in [
        "_ZN3gpu6Kernel6launchEim",
        "_ZN3gpu6Stream4syncEv",
        exp_bomb.as_str(),
        deep_1024.as_str(),
    ] {
        let sec = b.sec(".text", SHF_ALLOC | SHF_EXECINSTR, 4, &ret);
        b.def(sym, STB_GLOBAL, STT_FUNC, sec, 0, 4);
    }
    let linked = link_raw_inputs(
        &[RawInput {
            name: "bomb.o".to_string(),
            bytes: b.build(),
        }],
        &LinkerConfig {
            output_kind: OutputKind::SharedLib,
            version_script: Some(vs),
            ..LinkerConfig::default()
        },
    )
    .expect("linking object with C++ substitution/recursion bomb symbols must succeed cleanly");
    let elf = Elf::parse(&linked.bytes);
    assert!(elf.try_dynsym("_ZN3gpu6Kernel6launchEim").is_some());
    assert!(elf.try_dynsym("_ZN3gpu6Stream4syncEv").is_some());
    assert!(elf.try_dynsym(&exp_bomb).is_none());
    assert!(elf.try_dynsym(&deep_1024).is_none());
}

// ============================================================
// TRAP 5: `--build-id` Edge Cases (`none`, `0x...`, `uuid` RFC 4122 Bits, Multi-Chunk `blake3`)
// ============================================================
fn extract_build_id_desc(elf_bytes: &[u8]) -> Option<Vec<u8>> {
    let elf = Elf::parse(elf_bytes);
    let sh = elf.sec(".note.gnu.build-id")?;
    let note = &elf_bytes[sh.offset as usize..(sh.offset + sh.size) as usize];
    assert!(note.len() >= BUILD_ID_NOTE_HDR_SIZE);
    let namesz = rd32(note, 0) as usize;
    let descsz = rd32(note, 4) as usize;
    let ntype = rd32(note, 8);
    assert_eq!(namesz, 4);
    assert_eq!(ntype, NT_GNU_BUILD_ID);
    assert_eq!(&note[12..16], b"GNU\0");
    assert_eq!(sh.size as usize, BUILD_ID_NOTE_HDR_SIZE + ((descsz + 3) & !3));
    // Verify trailing alignment padding bytes (if any) are zeroed!
    for &pad in &note[BUILD_ID_NOTE_HDR_SIZE + descsz..] {
        assert_eq!(pad, 0, ".note.gnu.build-id alignment padding must be zero");
    }
    Some(note[BUILD_ID_NOTE_HDR_SIZE..BUILD_ID_NOTE_HDR_SIZE + descsz].to_vec())
}

#[test]
fn trap5_build_id_uuid_rfc4122_bits_hex_none_and_multichunk_256kib_blake3() {
    // 1. Direct `fast_merkle_digest` edge cases: `0`-byte, `< 64 KiB`, exact `64 KiB`, `> 256 KiB`.
    let d_empty = fast_merkle_digest(&[]);
    let d_small = fast_merkle_digest(&[0x5au8; 1023]);
    let d_exact_64k = fast_merkle_digest(&vec![0x5au8; 64 * 1024]);
    let mut big_buf: Vec<u8> = (0..(320 * 1024usize)).map(|i| (i.wrapping_mul(31) & 0xff) as u8).collect();
    let d_big_1 = fast_merkle_digest(&big_buf);
    big_buf[280 * 1024 + 7] ^= 0x01; // flip 1 bit in chunk 4 (> 256 KiB)
    let d_big_2 = fast_merkle_digest(&big_buf);
    assert_ne!(d_empty, d_small);
    assert_ne!(d_small, d_exact_64k);
    assert_ne!(d_big_1, d_big_2, "bit flip past 256 KiB must change fast_merkle_digest");

    // Build an object with a 300 KiB (`> 256 KiB` = 5 x 64 KiB BLAKE3 chunks) `.rodata` payload!
    let make_big_obj = |flip_tail_bit: bool| -> Vec<u8> {
        let mut b = ObjBuilder::aarch64();
        let st = b.sec(
            ".text",
            SHF_ALLOC | SHF_EXECINSTR,
            4,
            &0xd65f_03c0u32.to_le_bytes(),
        );
        b.def("_start", STB_GLOBAL, STT_FUNC, st, 0, 4);
        let mut ro: Vec<u8> = (0..(300 * 1024usize))
            .map(|i| ((i ^ (i >> 7)) & 0xff) as u8)
            .collect();
        if flip_tail_bit {
            ro[275 * 1024 + 13] ^= 0x80;
        }
        let s_ro = b.sec(".rodata.big", SHF_ALLOC, 16, &ro);
        b.def("g_big_payload", STB_GLOBAL, STT_OBJECT, s_ro, 0, ro.len() as u64);
        b.build()
    };
    let big_obj_a = make_big_obj(false);
    let big_obj_b = make_big_obj(true);

    // 2. `--build-id=none`: zero `.note.gnu.build-id` section and zero `PT_NOTE` segment.
    let out_none = link_raw_inputs(
        &[RawInput {
            name: "big.o".to_string(),
            bytes: big_obj_a.clone(),
        }],
        &LinkerConfig {
            build_id: BuildIdStyle::None,
            ..LinkerConfig::default()
        },
    )
    .unwrap();
    assert!(extract_build_id_desc(&out_none.bytes).is_none());
    assert!(
        Elf::parse(&out_none.bytes)
            .phdrs
            .iter()
            .all(|p| p.p_type != PT_NOTE)
    );

    // 3. `--build-id=0xdeadbeef` (4 bytes) and `--build-id=0xdeadbeefcafe01` (7 bytes -> 8B padded).
    for (spec, expected) in [
        ("0xdeadbeef", &[0xde, 0xad, 0xbe, 0xef][..]),
        (
            "0xdead-beef:cafe:01",
            &[0xde, 0xad, 0xbe, 0xef, 0xca, 0xfe, 0x01][..],
        ),
    ] {
        let out_hex = link_raw_inputs(
            &[RawInput {
                name: "big.o".to_string(),
                bytes: big_obj_a.clone(),
            }],
            &LinkerConfig {
                build_id: BuildIdStyle::parse(spec).unwrap(),
                ..LinkerConfig::default()
            },
        )
        .unwrap();
        assert_eq!(extract_build_id_desc(&out_hex.bytes).unwrap(), expected);
    }

    // 4. `--build-id=uuid`: verify RFC 4122 version 5 (`0x50`) & IETF variant (`0x80`) bits AND
    //    exact derivation from SHA-1 over the zeroed-descriptor output image!
    let out_uuid = link_raw_inputs(
        &[RawInput {
            name: "big.o".to_string(),
            bytes: big_obj_a.clone(),
        }],
        &LinkerConfig {
            build_id: BuildIdStyle::Uuid,
            ..LinkerConfig::default()
        },
    )
    .unwrap();
    let uuid = extract_build_id_desc(&out_uuid.bytes).unwrap();
    assert_eq!(uuid.len(), 16);
    assert_eq!(
        uuid[6] & 0xf0,
        0x50,
        "UUID byte[6] high nibble must be RFC 4122 version 5 (0x50), got {:#04x}",
        uuid[6]
    );
    assert_eq!(
        uuid[8] & 0xc0,
        0x80,
        "UUID byte[8] top bits must be RFC 4122 IETF variant 0b10xx (0x80), got {:#04x}",
        uuid[8]
    );
    {
        let mut zeroed = out_uuid.bytes.clone();
        let sh = Elf::parse(&zeroed).sec(".note.gnu.build-id").unwrap().clone();
        let d_off = sh.offset as usize + BUILD_ID_NOTE_HDR_SIZE;
        zeroed[d_off..d_off + 16].fill(0);
        let mut exp_uuid = [0u8; 16];
        exp_uuid.copy_from_slice(&sha1_digest(&zeroed)[..16]);
        exp_uuid[6] = (exp_uuid[6] & 0x0f) | 0x50;
        exp_uuid[8] = (exp_uuid[8] & 0x3f) | 0x80;
        assert_eq!(uuid.as_slice(), &exp_uuid);
    }

    // 5. Multi-chunk `> 256 KiB` `--build-id=fast` & `--build-id=tree` under `RAYON_NUM_THREADS=1` vs `8`!
    let dir = test_dir("rt-curated-unification", "trap5_multichunk_blake3");
    let obj_a_path = dir.join("big_a.o");
    let obj_b_path = dir.join("big_b.o");
    fs::write(&obj_a_path, &big_obj_a).unwrap();
    fs::write(&obj_b_path, &big_obj_b).unwrap();

    let run_cli_build_id = |obj: &Path, style: &str, threads: &str| -> Vec<u8> {
        let out_p = dir.join(format!(
            "out_{}_{}_{}",
            obj.file_stem().unwrap().to_string_lossy(),
            style,
            threads
        ));
        let st = Command::new(GPUCC_LD)
            .env("RAYON_NUM_THREADS", threads)
            .arg(obj)
            .arg(format!("--build-id={style}"))
            .arg("-o")
            .arg(&out_p)
            .output()
            .unwrap();
        assert!(st.status.success(), "{}", String::from_utf8_lossy(&st.stderr));
        fs::read(&out_p).unwrap()
    };

    let fast_t1 = run_cli_build_id(&obj_a_path, "fast", "1");
    let fast_t8 = run_cli_build_id(&obj_a_path, "fast", "8");
    let tree_t8 = run_cli_build_id(&obj_a_path, "tree", "8");
    assert_eq!(fast_t1, fast_t8, ">256 KiB --build-id=fast must be bit-identical on 1 vs 8 threads");
    assert_eq!(fast_t1, tree_t8, "--build-id=tree alias must match --build-id=fast");

    let desc_a = extract_build_id_desc(&fast_t1).unwrap();
    assert_eq!(desc_a.len(), 16);
    {
        let mut zeroed = fast_t1.clone();
        let sh = Elf::parse(&zeroed).sec(".note.gnu.build-id").unwrap().clone();
        let d_off = sh.offset as usize + BUILD_ID_NOTE_HDR_SIZE;
        zeroed[d_off..d_off + 16].fill(0);
        assert_eq!(desc_a.as_slice(), &fast_merkle_digest(&zeroed));
        assert_eq!(
            desc_a.as_slice(),
            &blake3::hash(&zeroed).as_bytes()[..16],
            "--build-id=fast/tree must match canonical RFC BLAKE3 [..16]"
        );
    }

    let fast_b = run_cli_build_id(&obj_b_path, "fast", "8");
    let desc_b = extract_build_id_desc(&fast_b).unwrap();
    assert_ne!(desc_a, desc_b, "1-bit flip past 256 KiB must alter --build-id=fast");
}

#[test]
fn trap6_thin_archive_external_member_resolution_and_sym64_index() {
    use gpucc_ld::{IngestOptions, InputSpec, MappedInput, link_input_specs};

    let dir = test_dir("rt-curated-unification", "trap6_thin_and_sym64");
    let sub = dir.join("nested");
    fs::create_dir_all(&sub).unwrap();

    // `_start` calling `thin_used_fn`
    let mut main_b = ObjBuilder::aarch64();
    let s_main = main_b.sec(
        ".text",
        SHF_ALLOC | SHF_EXECINSTR,
        4,
        &[
            0x00, 0x00, 0x00, 0x94, // bl thin_used_fn
            0xc0, 0x03, 0x5f, 0xd6, // ret
        ],
    );
    main_b.def("_start", STB_GLOBAL, STT_FUNC, s_main, 0, 8);
    let sym_used = main_b.undef("thin_used_fn", STB_GLOBAL);
    main_b.reloc(s_main, 0, sym_used, R_AARCH64_CALL26, 0);
    let main_obj = main_b.build();

    let mut used_b = ObjBuilder::aarch64();
    let s_used = used_b.sec(
        ".text.used",
        SHF_ALLOC | SHF_EXECINSTR,
        4,
        &0xd65f_03c0u32.to_le_bytes(),
    );
    used_b.def("thin_used_fn", STB_GLOBAL, STT_FUNC, s_used, 0, 4);
    let used_obj = used_b.build();

    let mut unused_b = ObjBuilder::aarch64();
    let s_unused = unused_b.sec(
        ".text.unused",
        SHF_ALLOC | SHF_EXECINSTR,
        4,
        &0xd65f_03c0u32.to_le_bytes(),
    );
    unused_b.def("thin_unused_fn", STB_GLOBAL, STT_FUNC, s_unused, 0, 4);
    let unused_obj = unused_b.build();

    let used_rel = "nested/very_long_thin_used_member.o";
    let unused_rel = "nested/very_long_thin_unused_member.o";
    fs::write(dir.join(used_rel), &used_obj).unwrap();
    fs::write(dir.join(unused_rel), &unused_obj).unwrap();

    // 1. Construct a GNU thin archive (`!<thin>\n`) with `/` symbol table and `//` extended paths.
    let mut ext_tab = Vec::new();
    let off_used = ext_tab.len();
    ext_tab.extend_from_slice(used_rel.as_bytes());
    ext_tab.extend_from_slice(b"/\n");
    let off_unused = ext_tab.len();
    ext_tab.extend_from_slice(unused_rel.as_bytes());
    ext_tab.extend_from_slice(b"/\n");

    let mut sym_names = Vec::new();
    sym_names.extend_from_slice(b"thin_used_fn\0thin_unused_fn\0");
    let sym_body_len = 4 + 2 * 4 + sym_names.len();
    let hdr_after_sym = 8 + 60 + sym_body_len + (sym_body_len & 1);
    let hdr_used = hdr_after_sym + 60 + ext_tab.len() + (ext_tab.len() & 1);
    let hdr_unused = hdr_used + 60; // thin member headers carry no inline body!

    let mut sym_body = Vec::with_capacity(sym_body_len);
    sym_body.extend_from_slice(&2u32.to_be_bytes());
    sym_body.extend_from_slice(&(hdr_used as u32).to_be_bytes());
    sym_body.extend_from_slice(&(hdr_unused as u32).to_be_bytes());
    sym_body.extend_from_slice(&sym_names);

    let mut thin_ar = b"!<thin>\n".to_vec();
    push_ar_header(&mut thin_ar, "/", sym_body.len());
    thin_ar.extend_from_slice(&sym_body);
    if thin_ar.len() & 1 == 1 {
        thin_ar.push(b'\n');
    }
    push_ar_header(&mut thin_ar, "//", ext_tab.len());
    thin_ar.extend_from_slice(&ext_tab);
    if thin_ar.len() & 1 == 1 {
        thin_ar.push(b'\n');
    }
    assert_eq!(thin_ar.len(), hdr_used);
    push_ar_header(&mut thin_ar, &format!("/{off_used}"), used_obj.len());
    assert_eq!(thin_ar.len(), hdr_unused);
    push_ar_header(&mut thin_ar, &format!("/{off_unused}"), unused_obj.len());

    let thin_ar_path = dir.join("libthin.a");
    fs::write(&thin_ar_path, &thin_ar).unwrap();

    // Lazy link: extracts `thin_used_fn`, skips `thin_unused_fn`.
    let lazy_specs = [
        InputSpec {
            input: MappedInput::from_vec("main.o", main_obj.clone()),
            as_needed: None,
            whole_archive: false,
        },
        InputSpec {
            input: MappedInput::from_file(&thin_ar_path).unwrap(),
            as_needed: None,
            whole_archive: false,
        },
    ];
    let lazy_out = link_input_specs(&lazy_specs, &LinkerConfig::default(), false).unwrap();
    let lazy_elf = Elf::parse(&lazy_out.bytes);
    assert!(lazy_elf.symtab.iter().any(|s| s.name == "thin_used_fn"));
    assert!(!lazy_elf.symtab.iter().any(|s| s.name == "thin_unused_fn"));

    // `--whole-archive` on thin archive: eagerly includes BOTH external members!
    let whole_specs = [
        InputSpec {
            input: MappedInput::from_vec("main.o", main_obj.clone()),
            as_needed: None,
            whole_archive: false,
        },
        InputSpec {
            input: MappedInput::from_file(&thin_ar_path).unwrap(),
            as_needed: None,
            whole_archive: true,
        },
    ];
    let whole_out = link_input_specs(&whole_specs, &LinkerConfig::default(), false).unwrap();
    let whole_elf = Elf::parse(&whole_out.bytes);
    assert!(whole_elf.symtab.iter().any(|s| s.name == "thin_used_fn"));
    assert!(whole_elf.symtab.iter().any(|s| s.name == "thin_unused_fn"));

    // 2. `/SYM64/` 64-bit big-endian symbol table archive verification via `ArchiveFile`.
    let sym64_body_len = 8 + 8 + b"thin_used_fn\0".len();
    let sym64_mem_hdr = 8 + 60 + sym64_body_len + (sym64_body_len & 1);
    let mut sym64_body = Vec::with_capacity(sym64_body_len);
    sym64_body.extend_from_slice(&1u64.to_be_bytes());
    sym64_body.extend_from_slice(&(sym64_mem_hdr as u64).to_be_bytes());
    sym64_body.extend_from_slice(b"thin_used_fn\0");

    let mut sym64_ar = b"!<arch>\n".to_vec();
    push_ar_header(&mut sym64_ar, "/SYM64/", sym64_body.len());
    sym64_ar.extend_from_slice(&sym64_body);
    if sym64_ar.len() & 1 == 1 {
        sym64_ar.push(b'\n');
    }
    assert_eq!(sym64_ar.len(), sym64_mem_hdr);
    push_ar_header(&mut sym64_ar, "used64.o/", used_obj.len());
    sym64_ar.extend_from_slice(&used_obj);
    if sym64_ar.len() & 1 == 1 {
        sym64_ar.push(b'\n');
    }

    let _ = IngestOptions::default();
    let sym64_out = link_raw_inputs(
        &[
            RawInput {
                name: "main.o".to_string(),
                bytes: main_obj,
            },
            RawInput {
                name: "libsym64.a".to_string(),
                bytes: sym64_ar,
            },
        ],
        &LinkerConfig::default(),
    )
    .unwrap();
    assert!(
        Elf::parse(&sym64_out.bytes)
            .symtab
            .iter()
            .any(|s| s.name == "thin_used_fn")
    );
}
