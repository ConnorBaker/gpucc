//! Comprehensive verification for `gpucc-ld` Unwind Header (`PT_GNU_EH_FRAME`) & Build-System Flags:
//! 1. Real `.eh_frame` coalescing, CIE deduplication, dead (`--gc-sections`) & ICF-folded FDE
//!    elimination, single trailing zero terminator, `.eh_frame_hdr`, and `PT_GNU_EH_FRAME`
//!    on both `EM_X86_64` and `EM_AARCH64` (plus live ARM64 C++ `throw`/`catch` across a
//!    `gpucc-ld -shared` DSO and `gpucc-ld -pie` executable with RAII destructors!).
//! 2. Essential Nixpkgs / CMake / OpenCV / PyTorch linker CLI & archive flags:
//!    - `--whole-archive` / `--no-whole-archive` (and `--push-state` / `--pop-state`),
//!    - `--start-group` / `--end-group` (`-(` / `-)`) across mutually-recursive `.a` archives,
//!    - `--exclude-libs` (`--exclude-libs=ALL` and `libfoo.a,libbar.a:libbaz.a`),
//!    - `--export-dynamic` / `-E` (including `--gc-sections` root retention & live `dlopen` callback),
//!    - `-Bsymbolic` (`DT_SYMBOLIC` / `DF_SYMBOLIC`) and `-Bsymbolic-functions`.
//! 3. Deterministic `--build-id` (`none`, `fast`, `md5`, `sha1`, `uuid`, `0xHEX`) emitting
//!    `.note.gnu.build-id` (`SHT_NOTE`, `SHF_ALLOC`, align 4, `NT_GNU_BUILD_ID = 3`, `"GNU\0"`)
//!    + `PT_NOTE`.

mod common;

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use gpucc_ehframe::{
    Arch as EhArch, EhFrameBuilder, EhFrameHdr, FrameUnwindPlan, IndirectSlot, PrologueOffsets,
    SymbolRef, parse_eh_frame,
};
use gpucc_ld::build_id::{md5_digest, sha1_digest};
use gpucc_ld::elf::*;
use gpucc_ld::{
    BuildIdStyle, IcfMode, LinkerConfig, OutputKind, RawInput, SymbolicMode, gnu_hash,
    link_raw_inputs,
};

fn test_dir(sub: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join("gpucc-ld-eh-flags-test")
        .join(sub);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn readelf_checked(args: &[&str], file: &Path) -> Option<String> {
    if !common::tool_on_path("readelf") {
        return None;
    }
    let out = Command::new("readelf")
        .args(args)
        .arg(file)
        .output()
        .expect("invoke readelf");
    assert!(
        out.status.success(),
        "readelf {:?} failed on {}:\n{}",
        args,
        file.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.stderr.is_empty(),
        "readelf {:?} emitted warnings on {}:\n{}",
        args,
        file.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

// ============================================================
// Minimal In-Memory ELF64 `ET_REL` & GNU `.a` Archive Builders
// ============================================================
struct TestSec {
    name: String,
    sh_type: u32,
    sh_flags: u64,
    align: u64,
    data: Vec<u8>,
}

struct TestSym {
    name: String,
    bind: u8,
    st_type: u8,
    st_other: u8,
    shndx: u16,
    value: u64,
    size: u64,
}

struct TestRela {
    target_sec_shndx: u32,
    offset: u64,
    sym_idx: u32,
    r_type: u32,
    addend: i64,
}

struct ObjBuilder {
    e_machine: u16,
    sections: Vec<TestSec>,
    symbols: Vec<TestSym>,
    relas: Vec<TestRela>,
}

impl ObjBuilder {
    fn new(e_machine: u16) -> Self {
        Self {
            e_machine,
            sections: Vec::new(),
            symbols: Vec::new(),
            relas: Vec::new(),
        }
    }

    fn add_section(
        &mut self,
        name: &str,
        sh_type: u32,
        sh_flags: u64,
        align: u64,
        data: Vec<u8>,
    ) -> u16 {
        let idx = (self.sections.len() + 1) as u16;
        self.sections.push(TestSec {
            name: name.to_string(),
            sh_type,
            sh_flags,
            align,
            data,
        });
        idx
    }

    /// Symbols must be added `STB_LOCAL` first, then globals/weaks.
    #[allow(clippy::too_many_arguments)]
    fn add_symbol(
        &mut self,
        name: &str,
        bind: u8,
        st_type: u8,
        st_other: u8,
        shndx: u16,
        value: u64,
        size: u64,
    ) -> u32 {
        let idx = (self.symbols.len() + 1) as u32;
        self.symbols.push(TestSym {
            name: name.to_string(),
            bind,
            st_type,
            st_other,
            shndx,
            value,
            size,
        });
        idx
    }

    fn add_rela(&mut self, target_sec: u16, offset: u64, sym_idx: u32, r_type: u32, addend: i64) {
        self.relas.push(TestRela {
            target_sec_shndx: target_sec as u32,
            offset,
            sym_idx,
            r_type,
            addend,
        });
    }

    fn finish(self) -> Vec<u8> {
        let mut rela_by_sec: HashMap<u32, Vec<TestRela>> = HashMap::new();
        for r in self.relas {
            rela_by_sec.entry(r.target_sec_shndx).or_default().push(r);
        }
        let mut keys: Vec<u32> = rela_by_sec.keys().copied().collect();
        keys.sort_unstable();
        let mut rela_secs = Vec::new();
        for k in keys {
            let mut bytes = Vec::new();
            for r in &rela_by_sec[&k] {
                bytes.extend_from_slice(&r.offset.to_le_bytes());
                let info = ((r.sym_idx as u64) << 32) | (r.r_type as u64);
                bytes.extend_from_slice(&info.to_le_bytes());
                bytes.extend_from_slice(&r.addend.to_le_bytes());
            }
            rela_secs.push((k, bytes));
        }

        fn push_str(tab: &mut Vec<u8>, s: &str) -> u32 {
            if s.is_empty() {
                return 0;
            }
            let off = tab.len() as u32;
            tab.extend_from_slice(s.as_bytes());
            tab.push(0);
            off
        }

        let mut strtab = vec![0u8];
        let first_global = 1 + self.symbols.iter().filter(|s| s.bind == STB_LOCAL).count() as u32;
        let mut symtab = vec![0u8; ELF64_SYM_SIZE];
        for sym in &self.symbols {
            let st_name = push_str(&mut strtab, &sym.name);
            let mut entry = [0u8; ELF64_SYM_SIZE];
            write_u32_le(&mut entry, 0, st_name);
            entry[4] = (sym.bind << 4) | (sym.st_type & 0xf);
            entry[5] = sym.st_other;
            write_u16_le(&mut entry, 6, sym.shndx);
            write_u64_le(&mut entry, 8, sym.value);
            write_u64_le(&mut entry, 16, sym.size);
            symtab.extend_from_slice(&entry);
        }

        let symtab_shndx = (1 + self.sections.len() + rela_secs.len()) as u32;
        let strtab_shndx = symtab_shndx + 1;
        let shstrtab_shndx = strtab_shndx + 1;
        let total_shnum = (shstrtab_shndx + 1) as usize;

        let mut shstrtab = vec![0u8];
        let mut buf = vec![0u8; ELF64_EHDR_SIZE];
        let mut shdrs: Vec<[u8; ELF64_SHDR_SIZE]> = vec![[0u8; ELF64_SHDR_SIZE]];
        let pad_to = |buf: &mut Vec<u8>, align: u64| {
            while !(buf.len() as u64).is_multiple_of(align.max(1)) {
                buf.push(0);
            }
        };
        #[allow(clippy::too_many_arguments)]
        fn make_shdr(
            name: u32,
            sh_type: u32,
            flags: u64,
            off: u64,
            size: u64,
            link: u32,
            info: u32,
            align: u64,
            entsize: u64,
        ) -> [u8; ELF64_SHDR_SIZE] {
            let mut sh = [0u8; ELF64_SHDR_SIZE];
            write_u32_le(&mut sh, 0, name);
            write_u32_le(&mut sh, 4, sh_type);
            write_u64_le(&mut sh, 8, flags);
            write_u64_le(&mut sh, 24, off);
            write_u64_le(&mut sh, 32, size);
            write_u32_le(&mut sh, 40, link);
            write_u32_le(&mut sh, 44, info);
            write_u64_le(&mut sh, 48, align);
            write_u64_le(&mut sh, 56, entsize);
            sh
        }

        for sec in &self.sections {
            let nm = push_str(&mut shstrtab, &sec.name);
            pad_to(&mut buf, sec.align);
            let off = buf.len() as u64;
            if sec.sh_type != SHT_NOBITS {
                buf.extend_from_slice(&sec.data);
            }
            shdrs.push(make_shdr(
                nm,
                sec.sh_type,
                sec.sh_flags,
                off,
                sec.data.len() as u64,
                0,
                0,
                sec.align.max(1),
                0,
            ));
        }
        for (target_shndx, rbytes) in &rela_secs {
            let nm = push_str(&mut shstrtab, ".rela.sec");
            pad_to(&mut buf, 8);
            let off = buf.len() as u64;
            buf.extend_from_slice(rbytes);
            shdrs.push(make_shdr(
                nm,
                SHT_RELA,
                SHF_INFO_LINK,
                off,
                rbytes.len() as u64,
                symtab_shndx,
                *target_shndx,
                8,
                ELF64_RELA_SIZE as u64,
            ));
        }

        let sym_nm = push_str(&mut shstrtab, ".symtab");
        pad_to(&mut buf, 8);
        let sym_off = buf.len() as u64;
        buf.extend_from_slice(&symtab);
        shdrs.push(make_shdr(
            sym_nm,
            SHT_SYMTAB,
            0,
            sym_off,
            symtab.len() as u64,
            strtab_shndx,
            first_global,
            8,
            ELF64_SYM_SIZE as u64,
        ));

        let str_nm = push_str(&mut shstrtab, ".strtab");
        let str_off = buf.len() as u64;
        buf.extend_from_slice(&strtab);
        shdrs.push(make_shdr(
            str_nm,
            SHT_STRTAB,
            0,
            str_off,
            strtab.len() as u64,
            0,
            0,
            1,
            0,
        ));

        let shstr_nm = push_str(&mut shstrtab, ".shstrtab");
        let shstr_off = buf.len() as u64;
        buf.extend_from_slice(&shstrtab);
        shdrs.push(make_shdr(
            shstr_nm,
            SHT_STRTAB,
            0,
            shstr_off,
            shstrtab.len() as u64,
            0,
            0,
            1,
            0,
        ));

        pad_to(&mut buf, 8);
        let shoff = buf.len() as u64;
        for sh in &shdrs {
            buf.extend_from_slice(sh);
        }

        buf[0..4].copy_from_slice(&ELFMAG);
        buf[4] = ELFCLASS64;
        buf[5] = ELFDATA2LSB;
        buf[6] = EV_CURRENT;
        write_u16_le(&mut buf, 16, ET_REL);
        write_u16_le(&mut buf, 18, self.e_machine);
        write_u32_le(&mut buf, 20, EV_CURRENT as u32);
        write_u64_le(&mut buf, 40, shoff);
        write_u16_le(&mut buf, 52, ELF64_EHDR_SIZE as u16);
        write_u16_le(&mut buf, 58, ELF64_SHDR_SIZE as u16);
        write_u16_le(&mut buf, 60, total_shnum as u16);
        write_u16_le(&mut buf, 62, shstrtab_shndx as u16);
        buf
    }
}

/// Build a GNU `.a` archive with a `/` 32-bit big-endian symbol index (zero external tools needed!).
fn build_gnu_archive(members: &[(&str, &[u8], &[&str])]) -> Vec<u8> {
    let mut member_headers_and_data: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut sym_names: Vec<&str> = Vec::new();
    let mut sym_member_idx: Vec<usize> = Vec::new();
    for (m_idx, &(_, _, exported_syms)) in members.iter().enumerate() {
        for &s in exported_syms {
            sym_names.push(s);
            sym_member_idx.push(m_idx);
        }
    }

    let symtab_payload_len = if sym_names.is_empty() {
        0usize
    } else {
        let strs_len: usize = sym_names.iter().map(|s| s.len() + 1).sum();
        4 + sym_names.len() * 4 + strs_len
    };
    let symtab_total = if symtab_payload_len == 0 {
        0usize
    } else {
        60 + symtab_payload_len + (symtab_payload_len & 1)
    };

    let mut cur_off = (8 + symtab_total) as u64;
    for &(name, data, _) in members {
        let hdr_off = cur_off;
        let mut block = Vec::with_capacity(60 + data.len() + 1);
        let name_field = format!("{name}/");
        block.extend_from_slice(format!("{name_field:<16}").as_bytes());
        block.extend_from_slice(b"0           0     0     644     ");
        block.extend_from_slice(format!("{:<10}", data.len()).as_bytes());
        block.extend_from_slice(b"`\n");
        block.extend_from_slice(data);
        if !data.len().is_multiple_of(2) {
            block.push(b'\n');
        }
        cur_off += block.len() as u64;
        member_headers_and_data.push((hdr_off, block));
    }

    let mut out = Vec::new();
    out.extend_from_slice(b"!<arch>\n");
    if symtab_payload_len > 0 {
        out.extend_from_slice(b"/               0           0     0     0       ");
        out.extend_from_slice(format!("{symtab_payload_len:<10}").as_bytes());
        out.extend_from_slice(b"`\n");
        out.extend_from_slice(&(sym_names.len() as u32).to_be_bytes());
        for &m_idx in &sym_member_idx {
            let off = member_headers_and_data[m_idx].0 as u32;
            out.extend_from_slice(&off.to_be_bytes());
        }
        for s in &sym_names {
            out.extend_from_slice(s.as_bytes());
            out.push(0);
        }
        if !symtab_payload_len.is_multiple_of(2) {
            out.push(0);
        }
    }
    for (_, block) in member_headers_and_data {
        out.extend_from_slice(&block);
    }
    out
}

// ============================================================
// ELF64 Output Inspector Helpers
// ============================================================
#[derive(Debug, Clone)]
struct OutSec {
    sh_type: u32,
    sh_flags: u64,
    vma: u64,
    foff: usize,
    size: usize,
    align: u64,
}

#[derive(Debug, Clone)]
struct OutPhdr {
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
}

#[derive(Debug, Clone)]
struct OutSym {
    name: String,
    bind: u8,
    st_type: u8,
    vis: u8,
    shndx: u16,
    value: u64,
}

#[derive(Debug, Clone)]
struct OutRela {
    r_type: u32,
}

fn parse_phdrs(bytes: &[u8]) -> Vec<OutPhdr> {
    let phoff = read_u64_le(bytes, 32).unwrap() as usize;
    let phent = read_u16_le(bytes, 54).unwrap() as usize;
    let phnum = read_u16_le(bytes, 56).unwrap() as usize;
    (0..phnum)
        .map(|i| {
            let o = phoff + i * phent;
            OutPhdr {
                p_type: read_u32_le(bytes, o).unwrap(),
                p_flags: read_u32_le(bytes, o + 4).unwrap(),
                p_offset: read_u64_le(bytes, o + 8).unwrap(),
                p_vaddr: read_u64_le(bytes, o + 16).unwrap(),
                p_filesz: read_u64_le(bytes, o + 32).unwrap(),
                p_memsz: read_u64_le(bytes, o + 40).unwrap(),
                p_align: read_u64_le(bytes, o + 48).unwrap(),
            }
        })
        .collect()
}

fn parse_secs(bytes: &[u8]) -> HashMap<String, OutSec> {
    let shoff = read_u64_le(bytes, 40).unwrap() as usize;
    let shent = read_u16_le(bytes, 58).unwrap() as usize;
    let shnum = read_u16_le(bytes, 60).unwrap() as usize;
    let shstrndx = read_u16_le(bytes, 62).unwrap() as usize;
    let str_sh = shoff + shstrndx * shent;
    let str_off = read_u64_le(bytes, str_sh + 24).unwrap() as usize;
    let str_sz = read_u64_le(bytes, str_sh + 32).unwrap() as usize;
    let shstr = &bytes[str_off..str_off + str_sz];

    let mut out = HashMap::new();
    for i in 1..shnum {
        let o = shoff + i * shent;
        let nm_off = read_u32_le(bytes, o).unwrap() as usize;
        let nm = read_cstr(shstr, nm_off).unwrap().to_string();
        out.insert(
            nm,
            OutSec {
                sh_type: read_u32_le(bytes, o + 4).unwrap(),
                sh_flags: read_u64_le(bytes, o + 8).unwrap(),
                vma: read_u64_le(bytes, o + 16).unwrap(),
                foff: read_u64_le(bytes, o + 24).unwrap() as usize,
                size: read_u64_le(bytes, o + 32).unwrap() as usize,
                align: read_u64_le(bytes, o + 48).unwrap(),
            },
        );
    }
    out
}

fn parse_sym_table(bytes: &[u8], secs: &HashMap<String, OutSec>, sym_sec: &str, str_sec: &str) -> Vec<OutSym> {
    let Some(s) = secs.get(sym_sec) else {
        return Vec::new();
    };
    let st = &secs[str_sec];
    let strtab = &bytes[st.foff..st.foff + st.size];
    let n = s.size / ELF64_SYM_SIZE;
    (0..n)
        .map(|i| {
            let o = s.foff + i * ELF64_SYM_SIZE;
            let nm_off = read_u32_le(bytes, o).unwrap() as usize;
            let info = bytes[o + 4];
            let other = bytes[o + 5];
            OutSym {
                name: read_cstr(strtab, nm_off).unwrap().to_string(),
                bind: info >> 4,
                st_type: info & 0xf,
                vis: other & 0x3,
                shndx: read_u16_le(bytes, o + 6).unwrap(),
                value: read_u64_le(bytes, o + 8).unwrap(),
            }
        })
        .collect()
}

fn parse_relas(bytes: &[u8], secs: &HashMap<String, OutSec>, sec_name: &str) -> Vec<OutRela> {
    let Some(s) = secs.get(sec_name) else {
        return Vec::new();
    };
    let n = s.size / ELF64_RELA_SIZE;
    (0..n)
        .map(|i| {
            let o = s.foff + i * ELF64_RELA_SIZE;
            let r_info = read_u64_le(bytes, o + 8).unwrap();
            OutRela {
                r_type: r_info as u32,
            }
        })
        .collect()
}

fn parse_dyn_tags(bytes: &[u8], secs: &HashMap<String, OutSec>) -> Vec<(u64, u64)> {
    let Some(s) = secs.get(".dynamic") else {
        return Vec::new();
    };
    let n = s.size / ELF64_DYN_SIZE;
    let mut tags = Vec::new();
    for i in 0..n {
        let o = s.foff + i * ELF64_DYN_SIZE;
        let tag = read_u64_le(bytes, o).unwrap();
        let val = read_u64_le(bytes, o + 8).unwrap();
        if tag == DT_NULL {
            break;
        }
        tags.push((tag, val));
    }
    tags
}

fn gnu_hash_contains(bytes: &[u8], secs: &HashMap<String, OutSec>, target_name: &str) -> bool {
    let Some(gh) = secs.get(".gnu.hash") else {
        return false;
    };
    let dynsyms = parse_sym_table(bytes, secs, ".dynsym", ".dynstr");
    let gbytes = &bytes[gh.foff..gh.foff + gh.size];
    let nbuckets = read_u32_le(gbytes, 0).unwrap() as usize;
    let symoffset = read_u32_le(gbytes, 4).unwrap() as usize;
    let bloom_size = read_u32_le(gbytes, 8).unwrap() as usize;
    let bloom_shift = read_u32_le(gbytes, 12).unwrap();
    let h = gnu_hash(target_name.as_bytes());
    let word_idx = ((h as usize) / 64) % bloom_size;
    let bloom_word = read_u64_le(gbytes, 16 + word_idx * 8).unwrap();
    let mask = (1u64 << (h % 64)) | (1u64 << ((h >> bloom_shift) % 64));
    if (bloom_word & mask) != mask {
        return false;
    }
    let buckets_off = 16 + bloom_size * 8;
    let chains_off = buckets_off + nbuckets * 4;
    let bucket = read_u32_le(gbytes, buckets_off + ((h as usize) % nbuckets) * 4).unwrap() as usize;
    if bucket < symoffset {
        return false;
    }
    let mut idx = bucket;
    loop {
        let chain_val = read_u32_le(gbytes, chains_off + (idx - symoffset) * 4).unwrap();
        if (chain_val | 1) == (h | 1) && dynsyms[idx].name == target_name {
            return true;
        }
        if (chain_val & 1) != 0 {
            return false;
        }
        idx += 1;
    }
}

// ============================================================
// Deliverable 1 (Pure-Sandbox Multi-Arch): `.eh_frame`, `.eh_frame_hdr` & `PT_GNU_EH_FRAME`
// ============================================================
#[test]
fn test_eh_frame_coalesce_gc_icf_and_pt_gnu_eh_frame_multi_arch() {
    let dir = test_dir("multi_arch_eh_frame_hdr");
    for (e_machine, eh_arch, code_bytes, call_reloc, call_off, call_addend) in [
        (
            EM_AARCH64,
            EhArch::Aarch64,
            // `stp x29, x30, [sp, #-16]!; bl callee; ldp x29, x30, [sp], #16; ret`
            vec![
                0xfd, 0x7b, 0xbf, 0xa9, 0x00, 0x00, 0x00, 0x94, 0xfd, 0x7b, 0xc1, 0xa8, 0xc0, 0x03,
                0x5f, 0xd6,
            ],
            R_AARCH64_CALL26,
            4u64,
            0i64,
        ),
        (
            EM_X86_64,
            EhArch::X86_64,
            // `push %rbp; mov %rsp, %rbp; call callee; pop %rbp; ret; nop..` (16B)
            vec![
                0x55, 0x48, 0x89, 0xe5, 0xe8, 0x00, 0x00, 0x00, 0x00, 0x5d, 0xc3, 0x90, 0x90, 0x90,
                0x90, 0x90,
            ],
            R_X86_64_PLT32,
            5u64,
            -4i64,
        ),
    ] {
        let make_plan = |sym: &str, with_eh: Option<&str>| -> FrameUnwindPlan {
            let mut p = match eh_arch {
                EhArch::Aarch64 => FrameUnwindPlan {
                    frame_size: 16,
                    fp_lr_offset: Some(-16),
                    prologue: PrologueOffsets {
                        frame_alloc: 4,
                        fp_save: 4,
                        ..PrologueOffsets::default()
                    },
                    ..FrameUnwindPlan::new(eh_arch, sym, 16)
                },
                EhArch::X86_64 => FrameUnwindPlan {
                    frame_size: 16,
                    rbp_saved: true,
                    cfa_on_fp: true,
                    prologue: PrologueOffsets {
                        frame_alloc: 1,
                        fp_save: 1,
                        fp_setup: 4,
                        callee_saves: 0,
                    },
                    ..FrameUnwindPlan::new(eh_arch, sym, 16)
                },
            };
            if let Some(lsda_sym) = with_eh {
                p.personality = Some("__gxx_personality_v0".to_string());
                p.lsda = Some(SymbolRef::new(lsda_sym, 0));
            }
            p
        };

        // TU 1: `_start` (calls `live_eh_fn`, `icf_a`, `icf_b`), `live_eh_fn` (with LSDA),
        //       AND `dead_eh_fn` (with dead LSDA — MUST be dropped by `--gc-sections`!).
        let mut eh1 = EhFrameBuilder::new(eh_arch);
        eh1.add_function(&make_plan(".L_start", None)).unwrap();
        eh1.add_function(&make_plan(".L_live_eh", Some(".L_lsda_live")))
            .unwrap();
        eh1.add_function(&make_plan(".L_dead_eh", Some(".L_lsda_dead")))
            .unwrap();
        let eh1_sec = eh1.finish(true); // Intermediate terminator that MUST be stripped!

        let mut b1 = ObjBuilder::new(e_machine);
        let s_start = b1.add_section(
            ".text._start",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            16,
            code_bytes.clone(),
        );
        let s_live = b1.add_section(
            ".text.live_eh",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            16,
            code_bytes.clone(),
        );
        let s_dead = b1.add_section(
            ".text.dead_eh",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            16,
            code_bytes.clone(),
        );
        let s_lsda_live = b1.add_section(
            ".gcc_except_table.live",
            SHT_PROGBITS,
            SHF_ALLOC,
            4,
            vec![0xff, 0xff, 0x01, 0x00],
        );
        let s_lsda_dead = b1.add_section(
            ".gcc_except_table.dead",
            SHT_PROGBITS,
            SHF_ALLOC,
            4,
            vec![0xff, 0xff, 0x01, 0x00, 0xaa, 0xbb, 0xcc, 0xdd],
        );
        let slot = IndirectSlot::new(eh_arch, "__gxx_personality_v0");
        let s_dw_ref = b1.add_section(
            &slot.section,
            SHT_PROGBITS,
            SHF_ALLOC | SHF_WRITE,
            8,
            slot.bytes().to_vec(),
        );
        let s_eh1 = b1.add_section(
            ".eh_frame",
            eh_arch.eh_frame_section_type(),
            SHF_ALLOC,
            8,
            eh1_sec.bytes.clone(),
        );

        let sym_l_start = b1.add_symbol(".L_start", STB_LOCAL, STT_FUNC, STV_DEFAULT, s_start, 0, 16);
        let sym_l_live = b1.add_symbol(".L_live_eh", STB_LOCAL, STT_FUNC, STV_DEFAULT, s_live, 0, 16);
        let sym_l_dead = b1.add_symbol(".L_dead_eh", STB_LOCAL, STT_FUNC, STV_DEFAULT, s_dead, 0, 16);
        let sym_lsda_live =
            b1.add_symbol(".L_lsda_live", STB_LOCAL, STT_OBJECT, STV_DEFAULT, s_lsda_live, 0, 4);
        let sym_lsda_dead =
            b1.add_symbol(".L_lsda_dead", STB_LOCAL, STT_OBJECT, STV_DEFAULT, s_lsda_dead, 0, 8);
        let _sym_g_start = b1.add_symbol("_start", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_start, 0, 16);
        let sym_dw_ref = b1.add_symbol(
            &slot.symbol,
            STB_WEAK,
            STT_OBJECT,
            STV_HIDDEN,
            s_dw_ref,
            0,
            8,
        );
        let sym_pers = b1.add_symbol(
            "__gxx_personality_v0",
            STB_GLOBAL,
            STT_FUNC,
            STV_DEFAULT,
            s_live,
            0,
            16,
        );
        let sym_icf_a_u = b1.add_symbol("icf_a", STB_GLOBAL, STT_FUNC, STV_DEFAULT, SHN_UNDEF, 0, 0);
        let sym_icf_b_u = b1.add_symbol("icf_b", STB_GLOBAL, STT_FUNC, STV_DEFAULT, SHN_UNDEF, 0, 0);

        // `_start` -> `live_eh`, `live_eh` -> `icf_a`, `icf_a` & `icf_b` in TU2 (`live_eh` also refs `icf_b`).
        b1.add_rela(s_start, call_off, sym_l_live, call_reloc, call_addend);
        b1.add_rela(s_live, call_off, sym_icf_a_u, call_reloc, call_addend);
        b1.add_rela(s_live, 0, sym_icf_b_u, call_reloc, call_addend);
        b1.add_rela(s_dw_ref, 0, sym_pers, eh_arch.abs64_reloc(), 0);
        for rel in &eh1_sec.relocs {
            let sid = match rel.symbol.as_str() {
                ".L_start" => sym_l_start,
                ".L_live_eh" => sym_l_live,
                ".L_dead_eh" => sym_l_dead,
                ".L_lsda_live" => sym_lsda_live,
                ".L_lsda_dead" => sym_lsda_dead,
                s if s == slot.symbol => sym_dw_ref,
                other => panic!("unexpected symbol {other}"),
            };
            b1.add_rela(s_eh1, rel.offset, sid, rel.r_type, rel.addend);
        }

        // TU 2: Two identical functions `icf_a` and `icf_b` (folded by `--icf=all`!) + duplicate CIE!
        let leaf_bytes = match eh_arch {
            EhArch::Aarch64 => vec![
                0xfd, 0x7b, 0xbf, 0xa9, 0x20, 0x05, 0x80, 0x52, 0xfd, 0x7b, 0xc1, 0xa8, 0xc0, 0x03,
                0x5f, 0xd6,
            ],
            EhArch::X86_64 => vec![
                0x55, 0x48, 0x89, 0xe5, 0xb8, 0x2a, 0x00, 0x00, 0x00, 0x5d, 0xc3, 0x90, 0x90, 0x90,
                0x90, 0x90,
            ],
        };
        let mut eh2 = EhFrameBuilder::new(eh_arch);
        eh2.add_function(&make_plan(".L_icf_a", None)).unwrap();
        eh2.add_function(&make_plan(".L_icf_b", None)).unwrap();
        let eh2_sec = eh2.finish(false);

        let mut b2 = ObjBuilder::new(e_machine);
        let s_ia = b2.add_section(
            ".text.icf_a",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            16,
            leaf_bytes.clone(),
        );
        let s_ib = b2.add_section(
            ".text.icf_b",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            16,
            leaf_bytes,
        );
        let s_eh2 = b2.add_section(
            ".eh_frame",
            eh_arch.eh_frame_section_type(),
            SHF_ALLOC,
            8,
            eh2_sec.bytes.clone(),
        );
        let sym_lia = b2.add_symbol(".L_icf_a", STB_LOCAL, STT_FUNC, STV_DEFAULT, s_ia, 0, 16);
        let sym_lib = b2.add_symbol(".L_icf_b", STB_LOCAL, STT_FUNC, STV_DEFAULT, s_ib, 0, 16);
        b2.add_symbol("icf_a", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_ia, 0, 16);
        b2.add_symbol("icf_b", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_ib, 0, 16);
        for rel in &eh2_sec.relocs {
            let sid = match rel.symbol.as_str() {
                ".L_icf_a" => sym_lia,
                ".L_icf_b" => sym_lib,
                other => panic!("unexpected {other}"),
            };
            b2.add_rela(s_eh2, rel.offset, sid, rel.r_type, rel.addend);
        }

        // TU 3: `crtend.o`-style 4-byte zero terminator `.eh_frame` with `__FRAME_END__`!
        let mut b3 = ObjBuilder::new(e_machine);
        let s_eh_end = b3.add_section(
            ".eh_frame",
            eh_arch.eh_frame_section_type(),
            SHF_ALLOC,
            4,
            vec![0, 0, 0, 0],
        );
        b3.add_symbol("__FRAME_END__", STB_LOCAL, STT_OBJECT, STV_DEFAULT, s_eh_end, 0, 0);

        let linked = link_raw_inputs(
            &[
                RawInput {
                    name: "tu1.o".to_string(),
                    bytes: b1.finish(),
                },
                RawInput {
                    name: "tu2.o".to_string(),
                    bytes: b2.finish(),
                },
                RawInput {
                    name: "crtend.o".to_string(),
                    bytes: b3.finish(),
                },
            ],
            &LinkerConfig {
                output_kind: OutputKind::StaticExec,
                gc_sections: true,
                icf: IcfMode::All,
                eh_frame_hdr: true,
                ..LinkerConfig::default()
            },
        )
        .expect("link multi-TU .eh_frame + .eh_frame_hdr");

        assert_eq!(linked.stats.icf_folded_sections, 1, "icf_b folded into icf_a");
        assert!(
            linked.stats.gc_dead_sections_removed >= 2,
            "both .text.dead_eh and .gcc_except_table.dead must be GC-removed"
        );

        let secs = parse_secs(&linked.bytes);
        let eh_sec = secs.get(".eh_frame").expect("present .eh_frame");
        let hdr_sec = secs.get(".eh_frame_hdr").expect("present .eh_frame_hdr");
        let except_sec = secs.get(".gcc_except_table").expect("live LSDA kept under --gc-sections");
        assert_eq!(
            except_sec.size, 4,
            "only live 4-byte LSDA kept; dead 8-byte LSDA stripped!"
        );
        assert_eq!(hdr_sec.sh_type, SHT_PROGBITS);
        assert_eq!(hdr_sec.sh_flags, SHF_ALLOC);
        assert_eq!(hdr_sec.align, 4);

        // Verify `PT_GNU_EH_FRAME` points strictly to `.eh_frame_hdr`!
        let phdrs = parse_phdrs(&linked.bytes);
        let eh_phdrs: Vec<&OutPhdr> = phdrs
            .iter()
            .filter(|p| p.p_type == PT_GNU_EH_FRAME)
            .collect();
        assert_eq!(eh_phdrs.len(), 1);
        assert_eq!(eh_phdrs[0].p_flags, PF_R);
        assert_eq!(eh_phdrs[0].p_offset, hdr_sec.foff as u64);
        assert_eq!(eh_phdrs[0].p_vaddr, hdr_sec.vma);
        assert_eq!(eh_phdrs[0].p_filesz, hdr_sec.size as u64);
        assert_eq!(eh_phdrs[0].p_memsz, hdr_sec.size as u64);
        assert_eq!(eh_phdrs[0].p_align, 4);

        // Parse final `.eh_frame` & `.eh_frame_hdr` via `gpucc-ehframe`:
        // - Input had 5 FDEs (`_start`, `live_eh`, `dead_eh`, `icf_a`, `icf_b`) and 3 CIEs;
        // - Output MUST have exactly 3 FDEs (`_start`, `live_eh`, `icf_a`) and 2 deduplicated CIEs,
        //   plus strictly one trailing 4-byte zero terminator!
        let eh_bytes = &linked.bytes[eh_sec.foff..eh_sec.foff + eh_sec.size];
        let hdr_bytes = &linked.bytes[hdr_sec.foff..hdr_sec.foff + hdr_sec.size];
        let parsed_eh = parse_eh_frame(eh_bytes, eh_sec.vma, 1).expect("parse linked .eh_frame");
        assert_eq!(parsed_eh.cies.len(), 2, "deduplicated zR and zPLR CIEs");
        assert_eq!(parsed_eh.fdes.len(), 3, "dead_eh and icf_b FDEs dropped");
        assert_eq!(
            parsed_eh.terminator,
            Some(eh_bytes.len() - 4),
            "single trailing 4-byte zero terminator"
        );

        let parsed_hdr = EhFrameHdr::parse(hdr_bytes, hdr_sec.vma).expect("parse .eh_frame_hdr");
        assert_eq!(parsed_hdr.eh_frame_vma, eh_sec.vma);
        assert_eq!(parsed_hdr.entries.len(), 3);
        for pair in parsed_hdr.entries.windows(2) {
            assert!(pair[0].initial_pc < pair[1].initial_pc);
        }
        assert!(
            parsed_hdr.entries.iter().all(|e| e.initial_pc != 0),
            "zero bogus 0x0 PC entries in .eh_frame_hdr"
        );
        let rebuilt_hdr = gpucc_ehframe::eh_frame_hdr_for_section(
            eh_bytes,
            eh_sec.vma,
            hdr_sec.vma,
            1,
        )
        .unwrap();
        assert_eq!(hdr_bytes, rebuilt_hdr.as_slice());

        // Verify `__FRAME_END__` points to the trailing 4-byte zero terminator!
        let syms = parse_sym_table(&linked.bytes, &secs, ".symtab", ".strtab");
        let frame_end = syms
            .iter()
            .find(|s| s.name == "__FRAME_END__")
            .expect("__FRAME_END__ symbol");
        assert_eq!(frame_end.value, eh_sec.vma + (eh_sec.size as u64) - 4);

        // Optional system `readelf --debug-dump=frames -l -W` zero-warning check!
        let bin_file = dir.join(format!("eh_multi_{e_machine}.elf"));
        fs::write(&bin_file, &linked.bytes).unwrap();
        if let Some(txt) = readelf_checked(&["--debug-dump=frames", "-l", "-W"], &bin_file) {
            assert!(txt.contains("GNU_EH_FRAME"));
            assert!(txt.contains("ZERO terminator"));
        }
    }
}

// ============================================================
// Deliverable 2.1 & 2.2 (Pure-Sandbox CLI): `--whole-archive`, `--push-state`, `--start-group` / `-(`
// ============================================================
#[test]
fn test_cli_whole_archive_push_pop_state_and_start_end_group() {
    let dir = test_dir("cli_whole_archive_and_groups");
    let cli_bin = env!("CARGO_BIN_EXE_gpucc-ld");

    // 1. Build `main.o` (`_start` calling `ping_1`)
    let mut b_main = ObjBuilder::new(EM_X86_64);
    let s_t = b_main.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        vec![0xe8, 0, 0, 0, 0, 0xc3],
    );
    b_main.add_symbol("_start", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_t, 0, 6);
    let sym_ping1_u = b_main.add_symbol("ping_1", STB_GLOBAL, STT_FUNC, STV_DEFAULT, SHN_UNDEF, 0, 0);
    b_main.add_rela(s_t, 1, sym_ping1_u, R_X86_64_PLT32, -4);
    let main_o = dir.join("main.o");
    fs::write(&main_o, b_main.finish()).unwrap();

    // 2. Build `libeager.a` with an UNREFERENCED member `reg.o` containing `.init_array` + `eager_ctor`!
    let mut b_reg = ObjBuilder::new(EM_X86_64);
    let s_rt = b_reg.add_section(
        ".text.eager",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        vec![0xc3],
    );
    let s_ia = b_reg.add_section(
        ".init_array",
        SHT_INIT_ARRAY,
        SHF_ALLOC | SHF_WRITE,
        8,
        vec![0; 8],
    );
    let sym_ctor = b_reg.add_symbol("eager_registered_ctor", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_rt, 0, 1);
    b_reg.add_rela(s_ia, 0, sym_ctor, R_X86_64_64, 0);
    let reg_bytes = b_reg.finish();
    let libeager_a = dir.join("libeager.a");
    fs::write(
        &libeager_a,
        build_gnu_archive(&[("reg.o", &reg_bytes, &["eager_registered_ctor"])]),
    )
    .unwrap();

    // 3. Build mutually-recursive archives `libping.a` <-> `libpong.a` + unreferenced `unused_pong.o`:
    //    `main.o` -> `ping_1` (in `libping.a`) -> `pong_1` (in `libpong.a`) -> `ping_2` (in `libping.a`)!
    let make_caller_obj = |def_name: &str, callee_name: Option<&str>| -> Vec<u8> {
        let mut b = ObjBuilder::new(EM_X86_64);
        let code = if callee_name.is_some() {
            vec![0xe8, 0, 0, 0, 0, 0xc3]
        } else {
            vec![0xb8, 0x2a, 0, 0, 0, 0xc3]
        };
        let s = b.add_section(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 16, code.clone());
        b.add_symbol(def_name, STB_GLOBAL, STT_FUNC, STV_DEFAULT, s, 0, code.len() as u64);
        if let Some(callee) = callee_name {
            let u = b.add_symbol(callee, STB_GLOBAL, STT_FUNC, STV_DEFAULT, SHN_UNDEF, 0, 0);
            b.add_rela(s, 1, u, R_X86_64_PLT32, -4);
        }
        b.finish()
    };
    let ping1_o = make_caller_obj("ping_1", Some("pong_1"));
    let ping2_o = make_caller_obj("ping_2", None);
    let pong1_o = make_caller_obj("pong_1", Some("ping_2"));
    let pong_unused_o = make_caller_obj("pong_never_pulled", None);

    let libping_a = dir.join("libping.a");
    let libpong_a = dir.join("libpong.a");
    fs::write(
        &libping_a,
        build_gnu_archive(&[
            ("ping2.o", &ping2_o, &["ping_2"]),
            ("ping1.o", &ping1_o, &["ping_1"]),
        ]),
    )
    .unwrap();
    fs::write(
        &libpong_a,
        build_gnu_archive(&[
            ("pong1.o", &pong1_o, &["pong_1"]),
            ("pong_unused.o", &pong_unused_o, &["pong_never_pulled"]),
        ]),
    )
    .unwrap();

    // 4A. Without `--whole-archive`: `eager_registered_ctor` is NOT pulled!
    let out_lazy = dir.join("out_lazy.elf");
    let st_lazy = Command::new(cli_bin)
        .args([
            main_o.to_str().unwrap(),
            libeager_a.to_str().unwrap(),
            "--start-group",
            libping_a.to_str().unwrap(),
            libpong_a.to_str().unwrap(),
            "--end-group",
            "-o",
            out_lazy.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        st_lazy.status.success(),
        "lazy group link failed: {}",
        String::from_utf8_lossy(&st_lazy.stderr)
    );
    let bytes_lazy = fs::read(&out_lazy).unwrap();
    let secs_lazy = parse_secs(&bytes_lazy);
    let syms_lazy = parse_sym_table(&bytes_lazy, &secs_lazy, ".symtab", ".strtab");
    assert!(!syms_lazy.iter().any(|s| s.name == "eager_registered_ctor"));
    assert!(syms_lazy.iter().any(|s| s.name == "ping_1"));
    assert!(syms_lazy.iter().any(|s| s.name == "pong_1"));
    assert!(syms_lazy.iter().any(|s| s.name == "ping_2"));
    assert!(!syms_lazy.iter().any(|s| s.name == "pong_never_pulled"));

    // 4B. With `--whole-archive libeager.a --no-whole-archive` AND `-( ... -)`:
    //     `eager_registered_ctor` + `.init_array` ARE eagerly included, while `libpong.a`'s
    //     `pong_never_pulled` AFTER `--no-whole-archive` stays unextracted!
    for (idx, flag_seq) in [
        vec![
            "--whole-archive",
            libeager_a.to_str().unwrap(),
            "--no-whole-archive",
            "-(",
            libping_a.to_str().unwrap(),
            libpong_a.to_str().unwrap(),
            "-)",
        ],
        vec![
            "--push-state",
            "--whole-archive",
            libeager_a.to_str().unwrap(),
            "--pop-state",
            "--start-group",
            "-(",
            libping_a.to_str().unwrap(),
            libpong_a.to_str().unwrap(),
            "-)",
            "--end-group",
        ],
    ]
    .into_iter()
    .enumerate()
    {
        let out_wa = dir.join(format!("out_wa_{idx}.elf"));
        let mut cmd = Command::new(cli_bin);
        cmd.arg(&main_o).args(&flag_seq).arg("-o").arg(&out_wa);
        let st = cmd.output().unwrap();
        assert!(
            st.status.success(),
            "whole-archive link {idx} failed: {}",
            String::from_utf8_lossy(&st.stderr)
        );
        let b = fs::read(&out_wa).unwrap();
        let secs = parse_secs(&b);
        let syms = parse_sym_table(&b, &secs, ".symtab", ".strtab");
        assert!(secs.contains_key(".init_array"));
        assert!(syms.iter().any(|s| s.name == "eager_registered_ctor"));
        assert!(syms.iter().any(|s| s.name == "ping_2"));
        assert!(
            !syms.iter().any(|s| s.name == "pong_never_pulled"),
            "positional --no-whole-archive / --pop-state must restore lazy archive mode!"
        );
    }

    // 4C. Also verify `-L <dir> --whole-archive -leager --no-whole-archive` AND GNU linker script
    //     `GROUP ( libeager.a )` under `--whole-archive`!
    let script_path = dir.join("libeager_script.a");
    fs::write(&script_path, format!("GROUP ( {} )\n", libeager_a.display())).unwrap();
    for (idx, extra_args) in [
        vec![
            "-L",
            dir.to_str().unwrap(),
            "--whole-archive",
            "-leager",
            "--no-whole-archive",
            "-(",
            libping_a.to_str().unwrap(),
            libpong_a.to_str().unwrap(),
            "-)",
        ],
        vec![
            "--whole-archive",
            script_path.to_str().unwrap(),
            "--no-whole-archive",
            "-(",
            libping_a.to_str().unwrap(),
            libpong_a.to_str().unwrap(),
            "-)",
        ],
    ]
    .into_iter()
    .enumerate()
    {
        let out_sc = dir.join(format!("out_wa_script_{idx}.elf"));
        let st = Command::new(cli_bin)
            .arg(&main_o)
            .args(&extra_args)
            .arg("-o")
            .arg(&out_sc)
            .output()
            .unwrap();
        assert!(
            st.status.success(),
            "whole-archive -l/script {idx} failed: {}",
            String::from_utf8_lossy(&st.stderr)
        );
        let b = fs::read(&out_sc).unwrap();
        let secs = parse_secs(&b);
        let syms = parse_sym_table(&b, &secs, ".symtab", ".strtab");
        assert!(syms.iter().any(|s| s.name == "eager_registered_ctor"));
        assert!(!syms.iter().any(|s| s.name == "pong_never_pulled"));
    }

    // 4D. Unmatched `--end-group` and unclosed `--start-group` must fail cleanly!
    let bad_end = Command::new(cli_bin)
        .args([main_o.to_str().unwrap(), "--end-group", "-o", dir.join("bad1").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!bad_end.status.success());
    let bad_open = Command::new(cli_bin)
        .args([main_o.to_str().unwrap(), "-(" , "-o", dir.join("bad2").to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!bad_open.status.success());
}

// ============================================================
// Deliverable 2.3 (Pure-Sandbox CLI): `--exclude-libs` (`ALL` & comma/colon list)
// ============================================================
#[test]
fn test_cli_exclude_libs_all_and_selective_list() {
    let dir = test_dir("cli_exclude_libs");
    let cli_bin = env!("CARGO_BIN_EXE_gpucc-ld");

    let make_archive_member = |fn_name: &str, vis: u8| -> Vec<u8> {
        let mut b = ObjBuilder::new(EM_X86_64);
        let s = b.add_section(
            ".text",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            16,
            vec![0xb8, 0x07, 0, 0, 0, 0xc3],
        );
        b.add_symbol(fn_name, STB_GLOBAL, STT_FUNC, vis, s, 0, 6);
        b.finish()
    };

    let foo_o = make_archive_member("foo_internal", STV_DEFAULT);
    let bar_o = make_archive_member("bar_internal", STV_DEFAULT);
    let keep_o = make_archive_member("keep_exported", STV_DEFAULT);

    let libfoo_a = dir.join("libfoo.a");
    let libbar_a = dir.join("libbar.a");
    let libkeep_a = dir.join("libkeep.a");
    fs::write(&libfoo_a, build_gnu_archive(&[("foo.o", &foo_o, &["foo_internal"])])).unwrap();
    fs::write(&libbar_a, build_gnu_archive(&[("bar.o", &bar_o, &["bar_internal"])])).unwrap();
    fs::write(&libkeep_a, build_gnu_archive(&[("keep.o", &keep_o, &["keep_exported"])])).unwrap();

    // `dso_api.o` calls `foo_internal`, `bar_internal`, `keep_exported`, and exports `public_dso_entry`.
    let mut b_dso = ObjBuilder::new(EM_X86_64);
    let s_t = b_dso.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        vec![
            0xe8, 0, 0, 0, 0, // call foo_internal
            0xe8, 0, 0, 0, 0, // call bar_internal
            0xe8, 0, 0, 0, 0, // call keep_exported
            0xc3,
        ],
    );
    b_dso.add_symbol("public_dso_entry", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_t, 0, 16);
    let u_foo = b_dso.add_symbol("foo_internal", STB_GLOBAL, STT_FUNC, STV_DEFAULT, SHN_UNDEF, 0, 0);
    let u_bar = b_dso.add_symbol("bar_internal", STB_GLOBAL, STT_FUNC, STV_DEFAULT, SHN_UNDEF, 0, 0);
    let u_keep = b_dso.add_symbol("keep_exported", STB_GLOBAL, STT_FUNC, STV_DEFAULT, SHN_UNDEF, 0, 0);
    b_dso.add_rela(s_t, 1, u_foo, R_X86_64_PLT32, -4);
    b_dso.add_rela(s_t, 6, u_bar, R_X86_64_PLT32, -4);
    b_dso.add_rela(s_t, 11, u_keep, R_X86_64_PLT32, -4);
    let dso_o = dir.join("dso_api.o");
    fs::write(&dso_o, b_dso.finish()).unwrap();

    // Case A: `--exclude-libs libfoo.a:libbar.a` -> `foo_internal` & `bar_internal` hidden from `.dynsym`,
    //         `keep_exported` and `public_dso_entry` remain exported in `.dynsym` + `.gnu.hash`!
    let so_selective = dir.join("libselective.so");
    let st_sel = Command::new(cli_bin)
        .args([
            "-shared",
            dso_o.to_str().unwrap(),
            libfoo_a.to_str().unwrap(),
            "--whole-archive",
            libbar_a.to_str().unwrap(),
            "--no-whole-archive",
            libkeep_a.to_str().unwrap(),
            "--exclude-libs",
            "libfoo.a,libother.a:libbar.a",
            "-o",
            so_selective.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        st_sel.status.success(),
        "selective --exclude-libs failed: {}",
        String::from_utf8_lossy(&st_sel.stderr)
    );
    let b_sel = fs::read(&so_selective).unwrap();
    let secs_sel = parse_secs(&b_sel);
    let dynsyms_sel = parse_sym_table(&b_sel, &secs_sel, ".dynsym", ".dynstr");
    assert!(dynsyms_sel.iter().any(|s| s.name == "public_dso_entry"));
    assert!(dynsyms_sel.iter().any(|s| s.name == "keep_exported"));
    assert!(!dynsyms_sel.iter().any(|s| s.name == "foo_internal"));
    assert!(!dynsyms_sel.iter().any(|s| s.name == "bar_internal"));
    assert!(gnu_hash_contains(&b_sel, &secs_sel, "public_dso_entry"));
    assert!(gnu_hash_contains(&b_sel, &secs_sel, "keep_exported"));
    assert!(!gnu_hash_contains(&b_sel, &secs_sel, "foo_internal"));
    // Verify `.symtab` demoted `foo_internal` & `bar_internal` to `STB_LOCAL` + `STV_HIDDEN`!
    let symtab_sel = parse_sym_table(&b_sel, &secs_sel, ".symtab", ".strtab");
    for demoted in ["foo_internal", "bar_internal"] {
        let s = symtab_sel.iter().find(|s| s.name == demoted).unwrap();
        assert_eq!((s.bind, s.st_type, s.vis), (STB_LOCAL, STT_FUNC, STV_HIDDEN));
    }
    // Furthermore, because `foo_internal` & `bar_internal` were demoted to `STV_HIDDEN` before layout,
    // `public_dso_entry` calls them directly without allocating PLT stubs for them (only `keep_exported` gets a PLT)!
    assert_eq!(parse_relas(&b_sel, &secs_sel, ".rela.plt").len(), 1);

    // Case B: `--exclude-libs=ALL` -> ALL three `.a` symbols hidden; ONLY `public_dso_entry` exported!
    let so_all = dir.join("liball.so");
    let st_all = Command::new(cli_bin)
        .args([
            "-shared",
            dso_o.to_str().unwrap(),
            libfoo_a.to_str().unwrap(),
            libbar_a.to_str().unwrap(),
            libkeep_a.to_str().unwrap(),
            "--exclude-libs=ALL",
            "-o",
            so_all.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(st_all.status.success());
    let b_all = fs::read(&so_all).unwrap();
    let secs_all = parse_secs(&b_all);
    let dynsyms_all: Vec<String> = parse_sym_table(&b_all, &secs_all, ".dynsym", ".dynstr")
        .into_iter()
        .filter(|s| !s.name.is_empty())
        .map(|s| s.name)
        .collect();
    assert_eq!(dynsyms_all, vec!["public_dso_entry".to_string()]);
    assert!(!secs_all.contains_key(".rela.plt"), "0 PLT entries when all archive callees are hidden");
}

// ============================================================
// Deliverable 2.4 & 2.5 (Pure-Sandbox): `--export-dynamic` / `-E` & `-Bsymbolic[-functions]`
// ============================================================
#[test]
fn test_export_dynamic_and_bsymbolic_modes_multi_arch() {
    let dir = test_dir("export_dynamic_and_bsymbolic");
    let cli_bin = env!("CARGO_BIN_EXE_gpucc-ld");

    // 1. Build a minimal `.so` dependency so our PIE executable is dynamic.
    let mut b_dep = ObjBuilder::new(EM_X86_64);
    let s_dt = b_dep.add_section(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 16, vec![0xc3]);
    b_dep.add_symbol("dep_fn", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_dt, 0, 1);
    let dep_so = dir.join("libdep.so");
    let dep_linked = link_raw_inputs(
        &[RawInput {
            name: "dep.o".to_string(),
            bytes: b_dep.finish(),
        }],
        &LinkerConfig {
            output_kind: OutputKind::SharedLib,
            soname: Some("libdep.so".to_string()),
            build_id: BuildIdStyle::Sha1,
            ..LinkerConfig::default()
        },
    )
    .unwrap();
    fs::write(&dep_so, &dep_linked.bytes).unwrap();

    // 2. Build `host.o` with `_start` (calling `dep_fn`) and an UNREFERENCED `host_plugin_hook`
    //    in `.text.hook` (which `--gc-sections` strips unless `--export-dynamic` / `-E` is active!).
    let mut b_host = ObjBuilder::new(EM_X86_64);
    let s_ht = b_host.add_section(
        ".text._start",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        vec![0xe8, 0, 0, 0, 0, 0xc3],
    );
    let s_hook = b_host.add_section(
        ".text.hook",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        vec![0xb8, 0x55, 0, 0, 0, 0xc3],
    );
    b_host.add_symbol("_start", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_ht, 0, 6);
    b_host.add_symbol("host_plugin_hook", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_hook, 0, 6);
    let u_dep = b_host.add_symbol("dep_fn", STB_GLOBAL, STT_FUNC, STV_DEFAULT, SHN_UNDEF, 0, 0);
    b_host.add_rela(s_ht, 1, u_dep, R_X86_64_PLT32, -4);
    let host_o = dir.join("host.o");
    fs::write(&host_o, b_host.finish()).unwrap();

    // Without `-E` / `--export-dynamic`: `host_plugin_hook` is NOT in `.dynsym` (and GC-stripped!).
    let pie_no_exp = dir.join("pie_no_exp");
    let st1 = Command::new(cli_bin)
        .args([
            "-pie",
            "--gc-sections",
            host_o.to_str().unwrap(),
            dep_so.to_str().unwrap(),
            "-o",
            pie_no_exp.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(st1.status.success());
    let b_no = fs::read(&pie_no_exp).unwrap();
    let secs_no = parse_secs(&b_no);
    let dynsyms_no = parse_sym_table(&b_no, &secs_no, ".dynsym", ".dynstr");
    assert!(!dynsyms_no.iter().any(|s| s.name == "host_plugin_hook"));
    assert!(!gnu_hash_contains(&b_no, &secs_no, "host_plugin_hook"));

    // With `-E` and `--export-dynamic`: `host_plugin_hook` survives `--gc-sections` AND is in `.dynsym` + `.gnu.hash`!
    for flag in ["-E", "--export-dynamic"] {
        let pie_exp = dir.join(format!("pie_exp_{}", flag.trim_start_matches('-')));
        let st2 = Command::new(cli_bin)
            .args([
                "-pie",
                "--gc-sections",
                flag,
                host_o.to_str().unwrap(),
                dep_so.to_str().unwrap(),
                "-o",
                pie_exp.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(st2.status.success());
        let b_yes = fs::read(&pie_exp).unwrap();
        let secs_yes = parse_secs(&b_yes);
        let dynsyms_yes = parse_sym_table(&b_yes, &secs_yes, ".dynsym", ".dynstr");
        assert!(dynsyms_yes.iter().any(|s| s.name == "host_plugin_hook" && s.shndx != SHN_UNDEF));
        assert!(gnu_hash_contains(&b_yes, &secs_yes, "host_plugin_hook"));
    }

    // 3. Verify `-Bsymbolic` vs `-Bsymbolic-functions` vs default in `-shared`:
    //    `dso_sym.o` defines `STT_FUNC` `api_func` and `STT_OBJECT` `api_var`, and `caller`:
    //    - calls `api_func` (`PLT32`),
    //    - loads `api_func` via GOT (`GOTPCREL`),
    //    - loads `api_var` via GOT (`GOTPCREL`),
    //    - has `.data` 64-bit pointers to `api_func` and `api_var`.
    let mut b_sym = ObjBuilder::new(EM_X86_64);
    let s_code = b_sym.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        vec![
            0xc3, // +0: api_func: ret
            0xe8, 0, 0, 0, 0, // +1: call api_func
            0x48, 0x8b, 0x05, 0, 0, 0, 0, // +6: mov api_func@GOTPCREL(%rip), %rax
            0x48, 0x8b, 0x0d, 0, 0, 0, 0, // +13: mov api_var@GOTPCREL(%rip), %rcx
            0xc3, // +20: ret
        ],
    );
    let s_data = b_sym.add_section(
        ".data",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE,
        8,
        vec![0u8; 24],
    );
    let sym_f = b_sym.add_symbol("api_func", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_code, 0, 1);
    let _sym_c = b_sym.add_symbol("caller", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_code, 1, 20);
    let sym_v = b_sym.add_symbol("api_var", STB_GLOBAL, STT_OBJECT, STV_DEFAULT, s_data, 0, 8);
    b_sym.add_rela(s_code, 2, sym_f, R_X86_64_PLT32, -4);
    b_sym.add_rela(s_code, 9, sym_f, R_X86_64_GOTPCREL, -4);
    b_sym.add_rela(s_code, 16, sym_v, R_X86_64_GOTPCREL, -4);
    b_sym.add_rela(s_data, 8, sym_f, R_X86_64_64, 0);
    b_sym.add_rela(s_data, 16, sym_v, R_X86_64_64, 0);
    let sym_obj_bytes = b_sym.finish();

    for (mode, want_plt, want_glob_dat, want_abs64, want_relative, want_dt_symbolic) in [
        (SymbolicMode::None, 1usize, 2usize, 2usize, 0usize, false),
        (SymbolicMode::Functions, 0usize, 1usize, 1usize, 2usize, false),
        (SymbolicMode::All, 0usize, 0usize, 0usize, 4usize, true),
    ] {
        let out = link_raw_inputs(
            &[RawInput {
                name: "dso_sym.o".to_string(),
                bytes: sym_obj_bytes.clone(),
            }],
            &LinkerConfig {
                output_kind: OutputKind::SharedLib,
                symbolic: mode,
                ..LinkerConfig::default()
            },
        )
        .unwrap();

        let secs = parse_secs(&out.bytes);
        let dynsyms = parse_sym_table(&out.bytes, &secs, ".dynsym", ".dynstr");
        // Both `api_func` and `api_var` MUST remain exported in `.dynsym` in all 3 modes!
        assert!(dynsyms.iter().any(|s| s.name == "api_func" && s.shndx != SHN_UNDEF));
        assert!(dynsyms.iter().any(|s| s.name == "api_var" && s.shndx != SHN_UNDEF));

        let rela_plt = parse_relas(&out.bytes, &secs, ".rela.plt");
        let rela_dyn = parse_relas(&out.bytes, &secs, ".rela.dyn");
        assert_eq!(rela_plt.len(), want_plt, "{mode:?}: PLT count");
        assert_eq!(
            rela_dyn.iter().filter(|r| r.r_type == R_X86_64_GLOB_DAT).count(),
            want_glob_dat,
            "{mode:?}: GLOB_DAT count"
        );
        assert_eq!(
            rela_dyn.iter().filter(|r| r.r_type == R_X86_64_64).count(),
            want_abs64,
            "{mode:?}: R_X86_64_64 count"
        );
        assert_eq!(
            rela_dyn.iter().filter(|r| r.r_type == R_X86_64_RELATIVE).count(),
            want_relative,
            "{mode:?}: R_X86_64_RELATIVE count"
        );

        let tags = parse_dyn_tags(&out.bytes, &secs);
        let has_dt_sym = tags.iter().any(|&(t, _)| t == DT_SYMBOLIC);
        let has_df_sym = tags
            .iter()
            .any(|&(t, v)| t == DT_FLAGS && (v & DF_SYMBOLIC) != 0);
        assert_eq!(has_dt_sym, want_dt_symbolic, "{mode:?}: DT_SYMBOLIC");
        assert_eq!(has_df_sym, want_dt_symbolic, "{mode:?}: DF_SYMBOLIC");
    }

    // 4. Verify `EM_AARCH64` `-Bsymbolic` & `-Bsymbolic-functions` in-memory as well!
    let mut b_a64 = ObjBuilder::new(EM_AARCH64);
    let s_a64_code = b_a64.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        vec![
            0xc0, 0x03, 0x5f, 0xd6, // +0: api_func: ret
            0x00, 0x00, 0x00, 0x94, // +4: bl api_func
            0x00, 0x00, 0x00, 0x90, // +8: adrp x0, :got:api_func
            0x00, 0x00, 0x40, 0xf9, // +12: ldr x0, [x0, :got_lo12:api_func]
            0x01, 0x00, 0x00, 0x90, // +16: adrp x1, :got:api_var
            0x21, 0x00, 0x40, 0xf9, // +20: ldr x1, [x1, :got_lo12:api_var]
            0xc0, 0x03, 0x5f, 0xd6, // +24: ret
        ],
    );
    let s_a64_data = b_a64.add_section(
        ".data",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE,
        8,
        vec![0u8; 24],
    );
    let a64_f = b_a64.add_symbol("api_func", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_a64_code, 0, 4);
    let _a64_c = b_a64.add_symbol("caller", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_a64_code, 4, 24);
    let a64_v = b_a64.add_symbol("api_var", STB_GLOBAL, STT_OBJECT, STV_DEFAULT, s_a64_data, 0, 8);
    b_a64.add_rela(s_a64_code, 4, a64_f, R_AARCH64_CALL26, 0);
    b_a64.add_rela(s_a64_code, 8, a64_f, R_AARCH64_ADR_GOT_PAGE, 0);
    b_a64.add_rela(s_a64_code, 12, a64_f, R_AARCH64_LD64_GOT_LO12_NC, 0);
    b_a64.add_rela(s_a64_code, 16, a64_v, R_AARCH64_ADR_GOT_PAGE, 0);
    b_a64.add_rela(s_a64_code, 20, a64_v, R_AARCH64_LD64_GOT_LO12_NC, 0);
    b_a64.add_rela(s_a64_data, 8, a64_f, R_AARCH64_ABS64, 0);
    b_a64.add_rela(s_a64_data, 16, a64_v, R_AARCH64_ABS64, 0);
    let a64_obj_bytes = b_a64.finish();

    for (mode, want_plt, want_glob_dat, want_abs64, want_relative, want_dt_symbolic) in [
        (SymbolicMode::None, 1usize, 2usize, 2usize, 0usize, false),
        (SymbolicMode::Functions, 0usize, 1usize, 1usize, 2usize, false),
        (SymbolicMode::All, 0usize, 0usize, 0usize, 4usize, true),
    ] {
        let out = link_raw_inputs(
            &[RawInput {
                name: "dso_a64.o".to_string(),
                bytes: a64_obj_bytes.clone(),
            }],
            &LinkerConfig {
                output_kind: OutputKind::SharedLib,
                symbolic: mode,
                ..LinkerConfig::default()
            },
        )
        .unwrap();
        let secs = parse_secs(&out.bytes);
        let rela_plt = parse_relas(&out.bytes, &secs, ".rela.plt");
        let rela_dyn = parse_relas(&out.bytes, &secs, ".rela.dyn");
        assert_eq!(rela_plt.len(), want_plt, "AArch64 {mode:?}: PLT");
        assert_eq!(
            rela_dyn.iter().filter(|r| r.r_type == R_AARCH64_GLOB_DAT).count(),
            want_glob_dat,
            "AArch64 {mode:?}: GLOB_DAT"
        );
        assert_eq!(
            rela_dyn.iter().filter(|r| r.r_type == R_AARCH64_ABS64).count(),
            want_abs64,
            "AArch64 {mode:?}: ABS64"
        );
        assert_eq!(
            rela_dyn.iter().filter(|r| r.r_type == R_AARCH64_RELATIVE).count(),
            want_relative,
            "AArch64 {mode:?}: RELATIVE"
        );
        let tags = parse_dyn_tags(&out.bytes, &secs);
        assert_eq!(
            tags.iter().any(|&(t, _)| t == DT_SYMBOLIC),
            want_dt_symbolic
        );
        assert_eq!(
            tags.iter().any(|&(t, v)| t == DT_FLAGS && (v & DF_SYMBOLIC) != 0),
            want_dt_symbolic
        );
    }
}

// ============================================================
// Deliverable 3 (Pure-Sandbox CLI + Cryptographic & `readelf -n` Verification): `--build-id`
// ============================================================
#[test]
fn test_deterministic_build_id_all_styles_and_pt_note() {
    let dir = test_dir("build_id_styles");
    let cli_bin = env!("CARGO_BIN_EXE_gpucc-ld");

    let make_input = |ro_byte: u8| -> Vec<u8> {
        let mut b = ObjBuilder::new(EM_X86_64);
        let s_t = b.add_section(
            ".text",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            16,
            vec![0x31, 0xff, 0xb8, 0x3c, 0, 0, 0, 0x0f, 0x05],
        );
        let _s_ro = b.add_section(".rodata", SHT_PROGBITS, SHF_ALLOC, 4, vec![ro_byte; 16]);
        b.add_symbol("_start", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_t, 0, 9);
        b.finish()
    };

    let obj_a = dir.join("a.o");
    let obj_b = dir.join("b.o");
    fs::write(&obj_a, make_input(0x11)).unwrap();
    fs::write(&obj_b, make_input(0x22)).unwrap();

    // 1. `--build-id=none`: omit `.note.gnu.build-id`!
    let out_none = dir.join("out_none");
    let st_none = Command::new(cli_bin)
        .args([obj_a.to_str().unwrap(), "--build-id=none", "-o", out_none.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(st_none.status.success());
    let secs_none = parse_secs(&fs::read(&out_none).unwrap());
    assert!(!secs_none.contains_key(".note.gnu.build-id"));

    // 2. Test `--build-id`, `--build-id=sha1`, `--build-id=md5`, `--build-id=fast`,
    //    `--build-id=uuid`, `--build-id=0xdeadbeefcafebabe`, `--build-id=0x010203`!
    let cases: [(&str, usize); 7] = [
        ("--build-id", 20),
        ("--build-id=sha1", 20),
        ("--build-id=md5", 16),
        ("--build-id=fast", 16),
        ("--build-id=uuid", 16),
        ("--build-id=0xdead-beef:cafe-babe", 8),
        ("--build-id=0x010203", 3),
    ];

    let mut bare_build_id_bytes = Vec::new();
    for (idx, &(flag, want_desc_len)) in cases.iter().enumerate() {
        let out1 = dir.join(format!("bid_{idx}_run1"));
        let out2 = dir.join(format!("bid_{idx}_run2"));
        let out_diff = dir.join(format!("bid_{idx}_diff"));

        for (inp, out) in [(&obj_a, &out1), (&obj_a, &out2), (&obj_b, &out_diff)] {
            let st = Command::new(cli_bin)
                .args([inp.to_str().unwrap(), flag, "-o", out.to_str().unwrap()])
                .output()
                .unwrap();
            assert!(
                st.status.success(),
                "{flag} failed: {}",
                String::from_utf8_lossy(&st.stderr)
            );
        }

        let b1 = fs::read(&out1).unwrap();
        let b2 = fs::read(&out2).unwrap();
        let b_diff = fs::read(&out_diff).unwrap();
        // Bit-for-bit reproducible output across identical invocations!
        assert_eq!(b1, b2, "{flag} must be 100% deterministic");

        let secs = parse_secs(&b1);
        let note = secs
            .get(".note.gnu.build-id")
            .expect(".note.gnu.build-id section emitted");
        assert_eq!(note.sh_type, SHT_NOTE);
        assert_eq!(note.sh_flags, SHF_ALLOC);
        assert_eq!(note.align, 4);
        let padded_desc = align_up(want_desc_len as u64, 4) as usize;
        assert_eq!(note.size, 16 + padded_desc);

        // Verify `PT_NOTE` covers `.note.gnu.build-id`!
        let phdrs = parse_phdrs(&b1);
        assert!(
            phdrs.iter().any(|p| {
                p.p_type == PT_NOTE
                    && p.p_flags == PF_R
                    && p.p_align == 4
                    && note.vma >= p.p_vaddr
                    && note.vma + (note.size as u64) <= p.p_vaddr + p.p_filesz
            }),
            "{flag}: PT_NOTE must cover .note.gnu.build-id"
        );

        let nbytes = &b1[note.foff..note.foff + note.size];
        assert_eq!(read_u32_le(nbytes, 0).unwrap(), 4, "n_namesz");
        assert_eq!(read_u32_le(nbytes, 4).unwrap(), want_desc_len as u32, "n_descsz");
        assert_eq!(read_u32_le(nbytes, 8).unwrap(), NT_GNU_BUILD_ID, "n_type");
        assert_eq!(&nbytes[12..16], b"GNU\0");
        let desc = &nbytes[16..16 + want_desc_len];

        if idx == 0 {
            bare_build_id_bytes = b1.clone();
        } else if idx == 1 {
            assert_eq!(b1, bare_build_id_bytes, "bare --build-id equals --build-id=sha1");
        }

        // Verify exact digest computation over zeroed note payload!
        let mut zeroed = b1.clone();
        zeroed[note.foff + 16..note.foff + 16 + want_desc_len].fill(0);
        match flag {
            "--build-id" | "--build-id=sha1" => {
                assert_eq!(desc, &sha1_digest(&zeroed));
            }
            "--build-id=md5" => {
                assert_eq!(desc, &md5_digest(&zeroed));
            }
            "--build-id=uuid" => {
                assert_eq!(desc[6] >> 4, 5, "RFC 4122 UUID version 5");
                assert_eq!(desc[8] >> 6, 0b10, "RFC 4122 IETF variant");
            }
            "--build-id=0xdead-beef:cafe-babe" => {
                assert_eq!(desc, &[0xde, 0xad, 0xbe, 0xef, 0xca, 0xfe, 0xba, 0xbe]);
            }
            "--build-id=0x010203" => {
                assert_eq!(desc, &[0x01, 0x02, 0x03]);
                assert_eq!(nbytes[19], 0, "4-byte zero padding after 3-byte hex descriptor");
            }
            _ => {}
        }

        if !flag.starts_with("--build-id=0x") {
            let secs_d = parse_secs(&b_diff);
            let note_d = &secs_d[".note.gnu.build-id"];
            let desc_d = &b_diff[note_d.foff + 16..note_d.foff + 16 + want_desc_len];
            assert_ne!(
                desc, desc_d,
                "{flag}: changing input content MUST change build-id digest!"
            );
        }

        if let Some(re_txt) = readelf_checked(&["-n", "-l", "-W"], &out1) {
            assert!(re_txt.contains("NT_GNU_BUILD_ID"));
            let mut want_hex = String::new();
            for &byte in desc {
                use std::fmt::Write;
                let _ = write!(&mut want_hex, "{byte:02x}");
            }
            assert!(
                re_txt.contains(&want_hex),
                "readelf -n output did not contain {want_hex}:\n{re_txt}"
            );
        }
    }
}

// ============================================================
// Live ARM64 Hardware Execution Tests (C++ Unwinding Across DSO + Linker Build Flags)
// ============================================================
#[cfg(target_arch = "aarch64")]
mod aarch64_live {
    use super::*;

    fn gxx_print_file(name: &str) -> PathBuf {
        let out = Command::new("g++")
            .arg(format!("-print-file-name={name}"))
            .output()
            .expect("invoke g++ -print-file-name");
        assert!(out.status.success());
        PathBuf::from(String::from_utf8_lossy(&out.stdout).trim())
    }

    fn compile_cxx_pic(src: &Path, obj: &Path) {
        let st = Command::new("g++")
            .args([
                "-O2",
                "-fPIC",
                "-ffunction-sections",
                "-fdata-sections",
                "-fno-stack-protector",
                "-c",
            ])
            .arg(src)
            .arg("-o")
            .arg(obj)
            .status()
            .expect("invoke g++");
        assert!(st.success(), "g++ failed on {}", src.display());
    }

    fn compile_c_pic(src: &Path, obj: &Path) {
        let st = Command::new("gcc")
            .args([
                "-O2",
                "-fPIC",
                "-ffunction-sections",
                "-fdata-sections",
                "-fno-stack-protector",
                "-c",
            ])
            .arg(src)
            .arg("-o")
            .arg(obj)
            .status()
            .expect("invoke gcc");
        assert!(st.success(), "gcc failed on {}", src.display());
    }

    /// Deliverable 1.3: Live multi-TU + `-shared` DSO C++ exception throwing, cross-DSO stack
    /// unwinding through an intermediate RAII cleanup frame, catching in `-pie` `main`,
    /// `--gc-sections` dead-FDE elimination (zero `0x0` entries in `.eh_frame_hdr`),
    /// `readelf --debug-dump=frames` zero-warning verification, and `--build-id=sha1`!
    #[test]
    fn test_live_aarch64_cxx_exception_unwind_across_gpucc_ld_dso_and_pie() {
        if !crate::common::require_host_tools(
            "test_live_aarch64_cxx_exception_unwind_across_gpucc_ld_dso_and_pie",
            &["g++", "readelf"],
        ) {
            return;
        }
        let dir = test_dir("live_arm64_cxx_unwind");
        let cli_bin = env!("CARGO_BIN_EXE_gpucc-ld");

        let scrt1 = gxx_print_file("Scrt1.o");
        let crti = gxx_print_file("crti.o");
        let crtn = gxx_print_file("crtn.o");
        let crtbegin_s = gxx_print_file("crtbeginS.o");
        let crtend_s = gxx_print_file("crtendS.o");
        let libstdcxx_dir = gxx_print_file("libstdc++.so")
            .parent()
            .unwrap()
            .to_path_buf();
        let libgcc_dir = gxx_print_file("libgcc_s.so.1")
            .parent()
            .unwrap()
            .to_path_buf();
        let libgcc_a_dir = gxx_print_file("libgcc.a")
            .parent()
            .unwrap()
            .to_path_buf();
        let libc_dir = gxx_print_file("libc.so").parent().unwrap().to_path_buf();

        // 1. `thrower_dso.cpp` -> `libthrower.so` linked by `gpucc-ld -shared --eh-frame-hdr --gc-sections`!
        let dso_cpp = dir.join("thrower_dso.cpp");
        fs::write(
            &dso_cpp,
            r#"
#include <stdexcept>

struct GpuccUnwindError : public std::runtime_error {
    int code;
    explicit GpuccUnwindError(const char* msg, int c)
        : std::runtime_error(msg), code(c) {}
    ~GpuccUnwindError() noexcept override = default;
};

struct DsoRaiiGuard {
    int* step_counter;
    int* dso_dtor_step;
    ~DsoRaiiGuard() {
        *step_counter += 1;
        *dso_dtor_step = *step_counter;
    }
};

// Hidden dead throwing function — `--gc-sections` MUST strip both its `.text.*` and its FDE/LSDA!
__attribute__((visibility("hidden"), noinline))
int dso_dead_never_called_thrower(int x) {
    if (x >= 0) {
        throw std::logic_error("dead_dso_exception");
    }
    return x - 1;
}

extern "C" __attribute__((noinline))
int dso_maybe_throw(int x, int* step_counter, int* dso_dtor_step) {
    DsoRaiiGuard guard{step_counter, dso_dtor_step};
    if (x < 0) {
        throw GpuccUnwindError("GPUCC_EH_OK", -x);
    }
    return x * 3;
}
"#,
        )
        .unwrap();
        let dso_o = dir.join("thrower_dso.o");
        compile_cxx_pic(&dso_cpp, &dso_o);

        let libthrower_so = dir.join("libthrower.so");
        let st_dso = Command::new(cli_bin)
            .args([
                "-shared",
                "-soname",
                "libthrower.so",
                "--eh-frame-hdr",
                "--gc-sections",
                "--build-id=sha1",
                crti.to_str().unwrap(),
                crtbegin_s.to_str().unwrap(),
                dso_o.to_str().unwrap(),
                "-L",
                libstdcxx_dir.to_str().unwrap(),
                "-L",
                libgcc_dir.to_str().unwrap(),
                "-L",
                libgcc_a_dir.to_str().unwrap(),
                "-L",
                libc_dir.to_str().unwrap(),
                "-lstdc++",
                "-lgcc_s",
                "-lc",
                crtend_s.to_str().unwrap(),
                crtn.to_str().unwrap(),
                "-o",
                libthrower_so.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            st_dso.status.success(),
            "gpucc-ld -shared libthrower.so failed: {}",
            String::from_utf8_lossy(&st_dso.stderr)
        );

        // 2. `middle.cpp` (intermediate frame with RAII destructor + callee-saved state + dead function)
        let mid_cpp = dir.join("middle.cpp");
        fs::write(
            &mid_cpp,
            r#"
#include <stdexcept>

extern "C" int dso_maybe_throw(int x, int* step_counter, int* dso_dtor_step);

struct MiddleRaiiGuard {
    int* step_counter;
    int* mid_dtor_step;
    ~MiddleRaiiGuard() {
        *step_counter += 1;
        *mid_dtor_step = *step_counter;
    }
};

// Dead function in the PIE executable — `--gc-sections` MUST strip both its code and its FDE/LSDA!
__attribute__((noinline))
int exe_dead_never_called_thrower(int v) {
    if (v == 0) {
        throw std::out_of_range("dead_exe_exception");
    }
    return v + 99;
}

__attribute__((noinline))
int middle_frame_call(int x, int* step_counter, int* dso_dtor_step, int* mid_dtor_step) {
    MiddleRaiiGuard guard{step_counter, mid_dtor_step};
    int r = dso_maybe_throw(x, step_counter, dso_dtor_step);
    return r + 5;
}
"#,
        )
        .unwrap();
        let mid_o = dir.join("middle.o");
        compile_cxx_pic(&mid_cpp, &mid_o);

        // 3. `main.cpp` (catches `GpuccUnwindError` thrown inside `libthrower.so`, verifies RAII order & rethrow!)
        let main_cpp = dir.join("main.cpp");
        fs::write(
            &main_cpp,
            r#"
#include <cstdio>
#include <cstring>
#include <stdexcept>

struct GpuccUnwindError : public std::runtime_error {
    int code;
    explicit GpuccUnwindError(const char* msg, int c)
        : std::runtime_error(msg), code(c) {}
    ~GpuccUnwindError() noexcept override = default;
};

int middle_frame_call(int x, int* step_counter, int* dso_dtor_step, int* mid_dtor_step);

int main() {
    // 1. Non-throwing path: dso_maybe_throw(4) = 12, + 5 = 17; Middle dtor runs after Dso dtor!
    int step_ok = 0, dso_ok = 0, mid_ok = 0;
    int ok_val = middle_frame_call(4, &step_ok, &dso_ok, &mid_ok);
    if (ok_val != 17 || dso_ok != 1 || mid_ok != 2) {
        return 11;
    }

    // 2. Cross-DSO C++ exception path + inner rethrow + outer catch!
    int step = 0, dso_dtor = 0, mid_dtor = 0, catch_step = 0, caught_code = 0;
    try {
        try {
            (void)middle_frame_call(-25, &step, &dso_dtor, &mid_dtor);
            return 12; // unreachable
        } catch (const GpuccUnwindError& e) {
            step += 1;
            catch_step = step;
            if (std::strcmp(e.what(), "GPUCC_EH_OK") != 0) {
                return 13;
            }
            caught_code = e.code;
            throw; // rethrow to outer std::exception handler!
        }
    } catch (const std::exception& outer) {
        if (std::strcmp(outer.what(), "GPUCC_EH_OK") != 0) {
            return 14;
        }
        step += 1;
    }

    // Exact unwinding causal order:
    //   step 1: DsoRaiiGuard::~DsoRaiiGuard inside libthrower.so
    //   step 2: MiddleRaiiGuard::~MiddleRaiiGuard inside main_pie (middle.o)
    //   step 3: inner catch (const GpuccUnwindError&)
    //   step 4: outer catch (const std::exception&) after rethrow
    if (dso_dtor != 1 || mid_dtor != 2 || catch_step != 3 || step != 4 || caught_code != 25) {
        return 15;
    }

    std::puts("CXX_DSO_UNWIND_OK");
    return ok_val + caught_code; // 17 + 25 = 42!
}
"#,
        )
        .unwrap();
        let main_o = dir.join("main.o");
        compile_cxx_pic(&main_cpp, &main_o);

        let main_pie = dir.join("main_pie");
        let st_pie = Command::new(cli_bin)
            .args([
                "-pie",
                "--dynamic-linker",
                "/lib/ld-linux-aarch64.so.1",
                "--eh-frame-hdr",
                "--gc-sections",
                "--build-id=sha1",
                scrt1.to_str().unwrap(),
                crti.to_str().unwrap(),
                crtbegin_s.to_str().unwrap(),
                main_o.to_str().unwrap(),
                mid_o.to_str().unwrap(),
                "-L",
                dir.to_str().unwrap(),
                "-L",
                libstdcxx_dir.to_str().unwrap(),
                "-L",
                libgcc_dir.to_str().unwrap(),
                "-L",
                libgcc_a_dir.to_str().unwrap(),
                "-L",
                libc_dir.to_str().unwrap(),
                "-lthrower",
                "-lstdc++",
                "-lgcc_s",
                "-lc",
                "-rpath",
                dir.to_str().unwrap(),
                crtend_s.to_str().unwrap(),
                crtn.to_str().unwrap(),
                "-o",
                main_pie.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            st_pie.status.success(),
            "gpucc-ld -pie main_pie failed: {}",
            String::from_utf8_lossy(&st_pie.stderr)
        );

        // Verify BOTH `libthrower.so` and `main_pie`:
        // - `readelf -l -n --debug-dump=frames -W` succeeds with ZERO stderr warnings,
        // - `PT_GNU_EH_FRAME` + `.eh_frame_hdr` has strictly ascending non-zero PCs,
        // - Dead functions (`dso_dead_never_called_thrower`, `exe_dead_never_called_thrower`)
        //   were removed by `--gc-sections` and left ZERO bogus `0x0` entries in `.eh_frame_hdr`!
        for (artifact, dead_substr) in [
            (&libthrower_so, "dso_dead_never_called_thrower"),
            (&main_pie, "exe_dead_never_called_thrower"),
        ] {
            let frames_txt =
                readelf_checked(&["-l", "-n", "--debug-dump=frames", "-W"], artifact).unwrap();
            assert!(frames_txt.contains("GNU_EH_FRAME"));
            assert!(frames_txt.contains("NT_GNU_BUILD_ID"));

            let bytes = fs::read(artifact).unwrap();
            let secs = parse_secs(&bytes);
            let syms = parse_sym_table(&bytes, &secs, ".symtab", ".strtab");
            assert!(
                !syms.iter().any(|s| s.name.contains(dead_substr)),
                "{dead_substr} must be stripped by --gc-sections"
            );

            let eh = &secs[".eh_frame"];
            let hdr = &secs[".eh_frame_hdr"];
            let parsed_hdr =
                EhFrameHdr::parse(&bytes[hdr.foff..hdr.foff + hdr.size], hdr.vma).unwrap();
            assert_eq!(parsed_hdr.eh_frame_vma, eh.vma);
            assert!(!parsed_hdr.entries.is_empty());
            assert!(
                parsed_hdr.entries.iter().all(|e| e.initial_pc != 0),
                "zero 0x0 PC entries allowed in {}",
                artifact.display()
            );
            for w in parsed_hdr.entries.windows(2) {
                assert!(w[0].initial_pc < w[1].initial_pc);
            }
        }

        // Also link & verify non-PIE `ET_EXEC` (`crt1.o` + `crtbegin.o` + `crtend.o` + `--icf=safe`)!
        let crt1 = gxx_print_file("crt1.o");
        let crtbegin = gxx_print_file("crtbegin.o");
        let crtend = gxx_print_file("crtend.o");
        let main_no_pie = dir.join("main_no_pie");
        let st_nopie = Command::new(cli_bin)
            .args([
                "--dynamic-linker=/lib/ld-linux-aarch64.so.1",
                "--eh-frame-hdr",
                "--gc-sections",
                "--icf=safe",
                "--build-id=0xc0ffee0011223344",
                crt1.to_str().unwrap(),
                crti.to_str().unwrap(),
                crtbegin.to_str().unwrap(),
                main_o.to_str().unwrap(),
                mid_o.to_str().unwrap(),
                "-L",
                dir.to_str().unwrap(),
                "-L",
                libstdcxx_dir.to_str().unwrap(),
                "-L",
                libgcc_dir.to_str().unwrap(),
                "-L",
                libgcc_a_dir.to_str().unwrap(),
                "-L",
                libc_dir.to_str().unwrap(),
                "-lthrower",
                "-lstdc++",
                "-lgcc_s",
                "-lc",
                "-rpath",
                dir.to_str().unwrap(),
                crtend.to_str().unwrap(),
                crtn.to_str().unwrap(),
                "-o",
                main_no_pie.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            st_nopie.status.success(),
            "gpucc-ld ET_EXEC main_no_pie failed: {}",
            String::from_utf8_lossy(&st_nopie.stderr)
        );
        let nopie_frames =
            readelf_checked(&["-l", "-n", "--debug-dump=frames", "-W"], &main_no_pie).unwrap();
        assert!(nopie_frames.contains("c0ffee0011223344"));

        if !crate::common::require_fhs_dynamic_loader(
            "test_live_aarch64_cxx_exception_unwind_across_gpucc_ld_dso_and_pie",
        ) {
            return;
        }

        // EXECUTE BOTH `main_pie` AND `main_no_pie` LIVE ON ARM64 HARDWARE!
        for exe in [&main_pie, &main_no_pie] {
            let run = crate::common::exec_output(exe);
            assert_eq!(
                run.status.code(),
                Some(42),
                "live C++ cross-DSO unwind failed on {}! stdout={} stderr={}",
                exe.display(),
                String::from_utf8_lossy(&run.stdout),
                String::from_utf8_lossy(&run.stderr)
            );
            assert_eq!(String::from_utf8_lossy(&run.stdout), "CXX_DSO_UNWIND_OK\n");
        }
    }

    /// Deliverable 2 & 3 Live End-to-End on ARM64:
    /// - `--whole-archive` static `.init_array` plugin registry archive + `--start-group`
    ///   mutually-recursive `.a` archives + `--exclude-libs=ALL` + `-Bsymbolic-functions`
    ///   (function stays bound inside DSO while data global remains interposable!) + `-Bsymbolic`
    ///   (both function and data bound inside DSO!),
    /// - Host `-pie` linked with `-E` (`--export-dynamic`) + `--gc-sections` + `--build-id=fast`
    ///   whose unreferenced `host_callback_api` is resolved back by a `dlopen`ed `libplugin.so`!
    #[test]
    fn test_live_aarch64_whole_archive_exclude_libs_bsymbolic_and_export_dynamic_dlopen() {
        if !crate::common::require_host_tools(
            "test_live_aarch64_whole_archive_exclude_libs_bsymbolic_and_export_dynamic_dlopen",
            &["gcc", "ar", "readelf"],
        ) {
            return;
        }
        let dir = test_dir("live_arm64_build_flags");
        let cli_bin = env!("CARGO_BIN_EXE_gpucc-ld");

        let scrt1 = gxx_print_file("Scrt1.o");
        let crti = gxx_print_file("crti.o");
        let crtn = gxx_print_file("crtn.o");
        let crtbegin_s = gxx_print_file("crtbeginS.o");
        let crtend_s = gxx_print_file("crtendS.o");
        let libc_dir = gxx_print_file("libc.so").parent().unwrap().to_path_buf();

        // 1. `libreg.a`: static `.init_array` constructor that mutates `g_reg_accumulator` in `engine.c`
        //    even though NOTHING references `reg_member.o` by symbol (requires `--whole-archive`!).
        let reg_c = dir.join("reg_member.c");
        fs::write(
            &reg_c,
            r#"
extern int g_reg_accumulator;
int reg_archive_secret_helper(void) { return 7; }
__attribute__((constructor))
static void init_register_op(void) {
    g_reg_accumulator += reg_archive_secret_helper();
}
"#,
        )
        .unwrap();
        let reg_o = dir.join("reg_member.o");
        compile_c_pic(&reg_c, &reg_o);
        let libreg_a = dir.join("libreg.a");
        assert!(Command::new("ar").args(["rcs"]).arg(&libreg_a).arg(&reg_o).status().unwrap().success());

        // 2. Mutually-recursive `libalpha.a` <-> `libbeta.a`:
        //    `alpha_entry(3)` -> `beta_step(3)` -> `alpha_leaf(3)` = 3 + 5 + 2 = 10.
        let alpha1_c = dir.join("alpha1.c");
        let alpha2_c = dir.join("alpha2.c");
        let beta_c = dir.join("beta.c");
        fs::write(&alpha1_c, "extern int beta_step(int x); int alpha_entry(int x) { return beta_step(x) + 2; }\n").unwrap();
        fs::write(&alpha2_c, "int alpha_leaf(int x) { return x + 5; }\n").unwrap();
        fs::write(&beta_c, "extern int alpha_leaf(int x); int beta_step(int x) { return alpha_leaf(x); }\n").unwrap();
        let (alpha1_o, alpha2_o, beta_o) = (dir.join("alpha1.o"), dir.join("alpha2.o"), dir.join("beta.o"));
        compile_c_pic(&alpha1_c, &alpha1_o);
        compile_c_pic(&alpha2_c, &alpha2_o);
        compile_c_pic(&beta_c, &beta_o);
        let (libalpha_a, libbeta_a) = (dir.join("libalpha.a"), dir.join("libbeta.a"));
        assert!(Command::new("ar").args(["rcs"]).arg(&libalpha_a).arg(&alpha2_o).arg(&alpha1_o).status().unwrap().success());
        assert!(Command::new("ar").args(["rcs"]).arg(&libbeta_a).arg(&beta_o).status().unwrap().success());

        // 3. `engine.c`: defines `engine_hot_fn()` (returns 10) and `engine_knob = 4`.
        //    `main` will interpose BOTH `engine_hot_fn()` (returning 999) and `engine_knob = 15`!
        //    - Under `-Bsymbolic-functions` (`libengine_fn.so`): `engine_compute()` calls its OWN
        //      `engine_hot_fn()` (10) AND reads `main`'s interposed `engine_knob` (15)!
        //    - Under `-Bsymbolic` (`libengine_all.so`): `engine_all_compute()` calls its OWN
        //      `engine_all_fn()` (10) AND reads its OWN `engine_all_knob` (4)!
        let eng_fn_c = dir.join("engine_fn.c");
        fs::write(
            &eng_fn_c,
            r#"
extern int alpha_entry(int x);
int g_reg_accumulator = 0;
int engine_knob = 4;

__attribute__((noinline))
int engine_hot_fn(void) { return 10; }

int engine_compute(int x) {
    // g_reg_accumulator (7 from --whole-archive ctor) + alpha_entry(3) (10) + engine_hot_fn() (10) + engine_knob (15 interposed!)
    return g_reg_accumulator + alpha_entry(x) + engine_hot_fn() + engine_knob;
}
"#,
        )
        .unwrap();
        let eng_fn_o = dir.join("engine_fn.o");
        compile_c_pic(&eng_fn_c, &eng_fn_o);

        let libengine_fn_so = dir.join("libengine_fn.so");
        let st_efn = Command::new(cli_bin)
            .args([
                "-shared",
                "-soname",
                "libengine_fn.so",
                "-Bsymbolic-functions",
                "--exclude-libs=ALL",
                "--eh-frame-hdr",
                "--build-id=md5",
                crti.to_str().unwrap(),
                crtbegin_s.to_str().unwrap(),
                eng_fn_o.to_str().unwrap(),
                "--whole-archive",
                libreg_a.to_str().unwrap(),
                "--no-whole-archive",
                "--start-group",
                libalpha_a.to_str().unwrap(),
                libbeta_a.to_str().unwrap(),
                "--end-group",
                "-L",
                libc_dir.to_str().unwrap(),
                "-lc",
                crtend_s.to_str().unwrap(),
                crtn.to_str().unwrap(),
                "-o",
                libengine_fn_so.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            st_efn.status.success(),
            "libengine_fn.so failed: {}",
            String::from_utf8_lossy(&st_efn.stderr)
        );

        // Verify `--exclude-libs=ALL` hid `reg_archive_secret_helper`, `alpha_entry`, `alpha_leaf`, `beta_step`!
        let efn_bytes = fs::read(&libengine_fn_so).unwrap();
        let efn_secs = parse_secs(&efn_bytes);
        let efn_dynsyms = parse_sym_table(&efn_bytes, &efn_secs, ".dynsym", ".dynstr");
        for hidden_ar_sym in ["reg_archive_secret_helper", "alpha_entry", "alpha_leaf", "beta_step"] {
            assert!(
                !efn_dynsyms.iter().any(|s| s.name == hidden_ar_sym),
                "{hidden_ar_sym} leaked into .dynsym despite --exclude-libs=ALL"
            );
        }
        assert!(efn_dynsyms.iter().any(|s| s.name == "engine_compute"));

        // Build `libengine_all.so` with `-Bsymbolic`!
        let eng_all_c = dir.join("engine_all.c");
        fs::write(
            &eng_all_c,
            r#"
int engine_all_knob = 4;
__attribute__((noinline))
int engine_all_fn(void) { return 6; }
int engine_all_compute(void) { return engine_all_fn() + engine_all_knob; } // 6 + 4 = 10
"#,
        )
        .unwrap();
        let eng_all_o = dir.join("engine_all.o");
        compile_c_pic(&eng_all_c, &eng_all_o);
        let libengine_all_so = dir.join("libengine_all.so");
        let st_eall = Command::new(cli_bin)
            .args([
                "-shared",
                "-soname",
                "libengine_all.so",
                "-Bsymbolic",
                "--build-id=uuid",
                eng_all_o.to_str().unwrap(),
                "-o",
                libengine_all_so.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(st_eall.status.success());
        let re_all = readelf_checked(&["-d", "-n", "-W"], &libengine_all_so).unwrap();
        assert!(re_all.contains("SYMBOLIC"));
        assert!(re_all.contains("NT_GNU_BUILD_ID"));

        // 4. `libplugin.so`: `dlopen`ed at runtime, calls `host_only_service_cb(int)` back in `main_host`!
        let plug_c = dir.join("plugin.c");
        fs::write(
            &plug_c,
            r#"
extern int host_only_service_cb(int v);
int plugin_entry(int v) {
    return host_only_service_cb(v) - 10;
}
"#,
        )
        .unwrap();
        let plug_o = dir.join("plugin.o");
        compile_c_pic(&plug_c, &plug_o);
        let libplugin_so = dir.join("libplugin.so");
        let st_plug = Command::new(cli_bin)
            .args([
                "-shared",
                "-soname",
                "libplugin.so",
                plug_o.to_str().unwrap(),
                "-o",
                libplugin_so.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(st_plug.status.success());

        // 5. `main_host.c`: linked with `-pie -E --gc-sections --eh-frame-hdr --build-id=fast`!
        let main_c = dir.join("main_host.c");
        fs::write(
            &main_c,
            format!(
                r#"
extern void *dlopen(const char *filename, int flags);
extern void *dlsym(void *handle, const char *symbol);
extern int dlclose(void *handle);
extern int puts(const char *s);

extern int engine_compute(int x);
extern int engine_all_compute(void);

// Interpose attempts against `libengine_fn.so` (-Bsymbolic-functions) and `libengine_all.so` (-Bsymbolic):
int engine_hot_fn(void) {{ return 999; }}      // MUST be ignored by libengine_fn.so (-Bsymbolic-functions)!
int engine_knob = 15;                          // MUST interpose libengine_fn.so's data global (4 -> 15)!
int engine_all_fn(void) {{ return 888; }}      // MUST be ignored by libengine_all.so (-Bsymbolic)!
int engine_all_knob = 777;                     // MUST be ignored by libengine_all.so (-Bsymbolic)!

// Unreferenced inside main_host! Kept alive under `--gc-sections` and exported ONLY by `-E`!
int host_only_service_cb(int v) {{
    return v * 2;
}}

int main(void) {{
    // 7 (whole-archive ctor) + 10 (start-group alpha<->beta) + 10 (symbolic engine_hot_fn) + 15 (interposed engine_knob) = 42
    int v1 = engine_compute(3);
    if (v1 != 42) return 21;

    // -Bsymbolic: 6 + 4 = 10 (neither function nor data interposed!)
    int v2 = engine_all_compute();
    if (v2 != 10) return 22;

    void *h = dlopen("{plugin_path}", 2 /* RTLD_NOW */);
    if (!h) return 23;
    int (*pfn)(int) = (int (*)(int))dlsym(h, "plugin_entry");
    if (!pfn) return 24;
    // plugin_entry(5) -> host_only_service_cb(5) - 10 = 10 - 10 = 0
    if (pfn(5) != 0) return 25;
    dlclose(h);

    puts("BUILD_FLAGS_LIVE_OK");
    return v1 + v2 - 10; // 42!
}}
"#,
                plugin_path = libplugin_so.display()
            ),
        )
        .unwrap();
        let main_o = dir.join("main_host.o");
        compile_c_pic(&main_c, &main_o);

        let main_bin = dir.join("main_host");
        let st_main = Command::new(cli_bin)
            .args([
                "-pie",
                "-E",
                "--gc-sections",
                "--eh-frame-hdr",
                "--build-id=fast",
                "--dynamic-linker=/lib/ld-linux-aarch64.so.1",
                scrt1.to_str().unwrap(),
                crti.to_str().unwrap(),
                crtbegin_s.to_str().unwrap(),
                main_o.to_str().unwrap(),
                "-L",
                dir.to_str().unwrap(),
                "-L",
                libc_dir.to_str().unwrap(),
                "-lengine_fn",
                "-lengine_all",
                "-lc",
                "-rpath",
                dir.to_str().unwrap(),
                crtend_s.to_str().unwrap(),
                crtn.to_str().unwrap(),
                "-o",
                main_bin.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            st_main.status.success(),
            "main_host link failed: {}",
            String::from_utf8_lossy(&st_main.stderr)
        );
        let re_main = readelf_checked(&["-l", "-n", "--dyn-syms", "-W"], &main_bin).unwrap();
        assert!(re_main.contains("host_only_service_cb"));
        assert!(re_main.contains("NT_GNU_BUILD_ID"));
        assert!(re_main.contains("GNU_EH_FRAME"));

        if !crate::common::require_fhs_dynamic_loader(
            "test_live_aarch64_whole_archive_exclude_libs_bsymbolic_and_export_dynamic_dlopen",
        ) {
            return;
        }
        let run = crate::common::exec_output(&main_bin);
        assert_eq!(
            run.status.code(),
            Some(42),
            "live build flags execution failed: stdout={} stderr={}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&run.stdout), "BUILD_FLAGS_LIVE_OK\n");
    }
}
