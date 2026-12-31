//! Adversarial Red-Team Regression Suite for `.eh_frame_hdr` / `PT_GNU_EH_FRAME`,
//! `--build-id` / `PT_NOTE` alignment, and Nixpkgs / PyTorch build flags (`b2f01477` audit):
//!
//! - **Trap 1**: Multi-TU `-fno-function-sections` monolithic `.text` & `.gcc_except_table`
//!   non-zero chunk offsets, cross-TU RAII cleanup + catch-miss + catch-hit unwinding across
//!   `-shared` DSO and `-pie` executable, and COMDAT `DW.ref.*` survival when the COMDAT winner's
//!   own code section is `--gc-sections`-discarded.
//! - **Trap 2**: `.note.gnu.build-id` (`sha1`, `uuid`, odd-length `0x010203`) coexistence with
//!   4-byte `.note.ABI-tag` and 8-byte `.note.gnu.property` (including same-named `.note` sections
//!   of mixed 4B/8B alignment and section-header-stripped raw `PT_NOTE` decoding).
//! - **Trap 3**: `--whole-archive` + `--gc-sections` preserving unreferenced static `.init_array`
//!   constructors (`__attribute__((constructor)) static void register_op(void)`).
//! - **Trap 4**: `--exclude-libs` matching forms (`foo`, `libfoo`, `libfoo.a`, `/abs/path/libfoo.a`,
//!   `ALL`), `STV_PROTECTED` archive symbol demotion, and interaction with `--export-dynamic` `-pie`.
//! - **Trap 5**: `-Bsymbolic-functions` function local binding vs data GOT `GLOB_DAT` preemption,
//!   and `-Bsymbolic` undefined weak symbols (`STV_DEFAULT` and `STV_HIDDEN`, AAELF64 `NOP`
//!   branch rewrite, zero `RELATIVE` relocations on NULL slots, high-base `StaticExec`).
//! - **Trap 6**: `--icf=all` + `.eh_frame_hdr` strict `initial_pc` monotonicity / deduplication,
//!   live unwinding through ICF-folded C++ frames, and panic-free CLI/API error handling.

mod common;

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use gpucc_ehframe::{
    Arch as EhArch, EhFrameBuilder, EhFrameHdr, FrameUnwindPlan, SymbolRef, parse_eh_frame,
};
use gpucc_ld::elf::*;
use gpucc_ld::{
    BuildIdStyle, IcfMode, LinkerConfig, OutputKind, RawInput, SymbolicMode, gnu_hash,
    is_archive_excluded, link_raw_inputs,
};

fn test_dir(sub: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join("gpucc-ld-redteam-eh-flags")
        .join(sub);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn readelf_strict(args: &[&str], file: &Path) -> Option<String> {
    if !common::tool_on_path("readelf") {
        return None;
    }
    let out = Command::new("readelf")
        .args(args)
        .arg(file)
        .output()
        .expect("invoke readelf");
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "readelf {:?} exited non-zero on {}:\nstderr:\n{}\nstdout:\n{}",
        args,
        file.display(),
        stderr,
        stdout
    );
    assert!(
        stderr.is_empty(),
        "readelf {:?} emitted stderr warnings/errors on {}:\n{}",
        args,
        file.display(),
        stderr
    );
    let lower = stdout.to_ascii_lowercase();
    for bad in ["warning:", "error:", "corrupt", "bogus", "bad value"] {
        assert!(
            !lower.contains(bad),
            "readelf {:?} stdout contained `{bad}` on {}:\n{}",
            args,
            file.display(),
            stdout
        );
    }
    Some(stdout)
}

// ============================================================
// In-Memory ELF64 `ET_REL` & GNU `.a` Builders (Pure-Sandbox Safe)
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

#[derive(Debug, Clone)]
struct OutSec {
    name: String,
    sh_type: u32,
    vma: u64,
    foff: usize,
    size: usize,
    align: u64,
}

#[derive(Debug, Clone)]
struct OutPhdr {
    p_type: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_filesz: u64,
    p_align: u64,
}

#[derive(Debug, Clone)]
struct OutSym {
    name: String,
    bind: u8,
    vis: u8,
    shndx: u16,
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
                p_offset: read_u64_le(bytes, o + 8).unwrap(),
                p_vaddr: read_u64_le(bytes, o + 16).unwrap(),
                p_filesz: read_u64_le(bytes, o + 32).unwrap(),
                p_align: read_u64_le(bytes, o + 48).unwrap(),
            }
        })
        .collect()
}

fn parse_sec_list(bytes: &[u8]) -> Vec<OutSec> {
    let shoff = read_u64_le(bytes, 40).unwrap() as usize;
    let shent = read_u16_le(bytes, 58).unwrap() as usize;
    let shnum = read_u16_le(bytes, 60).unwrap() as usize;
    let shstrndx = read_u16_le(bytes, 62).unwrap() as usize;
    let str_sh = shoff + shstrndx * shent;
    let str_off = read_u64_le(bytes, str_sh + 24).unwrap() as usize;
    let str_sz = read_u64_le(bytes, str_sh + 32).unwrap() as usize;
    let shstr = &bytes[str_off..str_off + str_sz];

    (1..shnum)
        .map(|i| {
            let o = shoff + i * shent;
            let nm_off = read_u32_le(bytes, o).unwrap() as usize;
            OutSec {
                name: read_cstr(shstr, nm_off).unwrap().to_string(),
                sh_type: read_u32_le(bytes, o + 4).unwrap(),
                vma: read_u64_le(bytes, o + 16).unwrap(),
                foff: read_u64_le(bytes, o + 24).unwrap() as usize,
                size: read_u64_le(bytes, o + 32).unwrap() as usize,
                align: read_u64_le(bytes, o + 48).unwrap(),
            }
        })
        .collect()
}

fn parse_secs(bytes: &[u8]) -> HashMap<String, OutSec> {
    parse_sec_list(bytes)
        .into_iter()
        .map(|s| (s.name.clone(), s))
        .collect()
}

fn parse_sym_table(
    bytes: &[u8],
    secs: &HashMap<String, OutSec>,
    sym_sec: &str,
    str_sec: &str,
) -> Vec<OutSym> {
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
                vis: other & 0x3,
                shndx: read_u16_le(bytes, o + 6).unwrap(),
            }
        })
        .collect()
}

fn parse_rela_types(bytes: &[u8], secs: &HashMap<String, OutSec>, sec_name: &str) -> Vec<u32> {
    let Some(s) = secs.get(sec_name) else {
        return Vec::new();
    };
    let n = s.size / ELF64_RELA_SIZE;
    (0..n)
        .map(|i| read_u64_le(bytes, s.foff + i * ELF64_RELA_SIZE + 8).unwrap() as u32)
        .collect()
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
    let bucket =
        read_u32_le(gbytes, buckets_off + ((h as usize) % nbuckets) * 4).unwrap() as usize;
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
// Pure-Sandbox Trap 2: 4B & 8B `SHT_NOTE` Coexistence (Including Same-Named `.note`!)
// ============================================================
#[test]
fn test_trap2_mixed_4byte_and_8byte_notes_even_same_section_name() {
    let dir = test_dir("trap2_pure_notes");

    // 1. `.note.ABI-tag` (align 4, 32 bytes: owner "GNU\0", NT_GNU_ABI_TAG = 1)
    let mut abi_tag = Vec::new();
    abi_tag.extend_from_slice(&4u32.to_le_bytes()); // namesz
    abi_tag.extend_from_slice(&16u32.to_le_bytes()); // descsz
    abi_tag.extend_from_slice(&1u32.to_le_bytes()); // NT_GNU_ABI_TAG
    abi_tag.extend_from_slice(b"GNU\0");
    abi_tag.extend_from_slice(&[0, 0, 0, 0, 3, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0]);

    // 2. Same-named `.note` in Obj 1 with align 4 and 5-byte owner `"TEST\0"` (4B-padded to 8B!
    //    If wrongly promoted to an 8B-aligned `PT_NOTE`, `readelf -n` aligns `12 + 5` to 24 instead
    //    of 20 and reports `corrupt note`!).
    let mut vendor_4b = Vec::new();
    vendor_4b.extend_from_slice(&5u32.to_le_bytes()); // namesz = 5 ("TEST\0")
    vendor_4b.extend_from_slice(&4u32.to_le_bytes()); // descsz = 4
    vendor_4b.extend_from_slice(&1u32.to_le_bytes()); // type = 1
    vendor_4b.extend_from_slice(b"TEST\0\0\0\0"); // 8B padded name -> offset 20
    vendor_4b.extend_from_slice(&0x1234_5678u32.to_le_bytes()); // 4B desc -> total 24B

    // 3. `.note.gnu.property` AND same-named `.note` in Obj 2 with align 8 (`NT_GNU_PROPERTY_TYPE_0 = 5`)
    let mut gnu_prop_8b = Vec::new();
    gnu_prop_8b.extend_from_slice(&4u32.to_le_bytes()); // namesz = 4
    gnu_prop_8b.extend_from_slice(&16u32.to_le_bytes()); // descsz = 16
    gnu_prop_8b.extend_from_slice(&5u32.to_le_bytes()); // NT_GNU_PROPERTY_TYPE_0
    gnu_prop_8b.extend_from_slice(b"GNU\0");
    gnu_prop_8b.extend_from_slice(&0xc000_0000u32.to_le_bytes()); // GNU_PROPERTY_AARCH64_FEATURE_1_AND
    gnu_prop_8b.extend_from_slice(&4u32.to_le_bytes()); // datasz = 4
    gnu_prop_8b.extend_from_slice(&3u32.to_le_bytes()); // BTI | PAC
    gnu_prop_8b.extend_from_slice(&0u32.to_le_bytes()); // 8B pad

    let mut b1 = ObjBuilder::new(EM_AARCH64);
    let s_t = b1.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        vec![0xc0, 0x03, 0x5f, 0xd6],
    );
    b1.add_section(".note.ABI-tag", SHT_NOTE, SHF_ALLOC, 4, abi_tag);
    b1.add_section(".note", SHT_NOTE, SHF_ALLOC, 4, vendor_4b);
    b1.add_symbol("_start", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_t, 0, 4);

    let mut b2 = ObjBuilder::new(EM_AARCH64);
    b2.add_section(
        ".note.gnu.property",
        SHT_NOTE,
        SHF_ALLOC,
        8,
        gnu_prop_8b.clone(),
    );
    b2.add_section(".note", SHT_NOTE, SHF_ALLOC, 8, gnu_prop_8b);

    let raw1 = b1.finish();
    let raw2 = b2.finish();

    for (tag, style, kind) in [
        ("sha1_pie", BuildIdStyle::Sha1, OutputKind::PieExec),
        ("uuid_pie", BuildIdStyle::Uuid, OutputKind::PieExec),
        (
            "oddhex_static",
            BuildIdStyle::Hex(vec![0x01, 0x02, 0x03]),
            OutputKind::StaticExec,
        ),
    ] {
        let out = link_raw_inputs(
            &[
                RawInput {
                    name: "crt1.o".to_string(),
                    bytes: raw1.clone(),
                },
                RawInput {
                    name: "prop.o".to_string(),
                    bytes: raw2.clone(),
                },
            ],
            &LinkerConfig {
                output_kind: kind,
                build_id: style,
                ..LinkerConfig::default()
            },
        )
        .expect("link mixed 4B/8B notes");

        let phdrs = parse_phdrs(&out.bytes);
        let note_phdrs: Vec<&OutPhdr> = phdrs.iter().filter(|p| p.p_type == PT_NOTE).collect();
        assert_eq!(
            note_phdrs.len(),
            2,
            "{tag}: expected 2 separate PT_NOTE headers (4B-aligned and 8B-aligned)"
        );
        assert_eq!(note_phdrs[0].p_align, 4);
        assert_eq!(note_phdrs[1].p_align, 8);
        assert_eq!(note_phdrs[1].p_vaddr % 8, 0);
        // Any 4-byte alignment gap between 4B notes and 8B notes MUST lie outside both PT_NOTEs!
        assert!(note_phdrs[0].p_offset + note_phdrs[0].p_filesz <= note_phdrs[1].p_offset);

        let sec_list = parse_sec_list(&out.bytes);
        let note_secs: Vec<&OutSec> = sec_list.iter().filter(|s| s.sh_type == SHT_NOTE).collect();
        assert_eq!(note_secs.len(), 5, "{tag}: 3 x 4B note sections + 2 x 8B note sections");
        for ns in &note_secs {
            assert_eq!(ns.vma % ns.align, 0);
        }

        let elf_path = dir.join(format!("{tag}.elf"));
        fs::write(&elf_path, &out.bytes).unwrap();
        if let Some(txt) = readelf_strict(&["-n", "-l", "-W"], &elf_path) {
            assert!(txt.contains("NT_GNU_ABI_TAG"));
            assert!(txt.contains("NT_GNU_BUILD_ID"));
            assert!(txt.contains("NT_GNU_PROPERTY_TYPE_0"));
            assert!(txt.contains("TEST"));
        }

        // Also strip section headers and verify `readelf -n` decodes raw `PT_NOTE` segments cleanly!
        let mut stripped = out.bytes.clone();
        write_u64_le(&mut stripped, 40, 0); // e_shoff = 0
        write_u16_le(&mut stripped, 60, 0); // e_shnum = 0
        write_u16_le(&mut stripped, 62, 0); // e_shstrndx = 0
        let stripped_path = dir.join(format!("{tag}_stripped.elf"));
        fs::write(&stripped_path, &stripped).unwrap();
        if let Some(txt) = readelf_strict(&["-n", "-W"], &stripped_path) {
            assert!(txt.contains("NT_GNU_ABI_TAG"));
            assert!(txt.contains("NT_GNU_BUILD_ID"));
            assert!(txt.contains("NT_GNU_PROPERTY_TYPE_0"));
        }
    }
}

// ============================================================
// Pure-Sandbox Trap 4: `--exclude-libs` Forms, `STV_PROTECTED`, & `--export-dynamic`
// ============================================================
#[test]
fn test_trap4_exclude_libs_short_stem_basename_abspath_protected_and_export_dynamic() {
    let dir = test_dir("trap4_exclude_libs");
    let cli_bin = env!("CARGO_BIN_EXE_gpucc-ld");

    // 1. Unit-check `is_archive_excluded` across all matching forms + non-matching paths.
    assert!(is_archive_excluded("/abs/path/libfoo.a", &["foo".to_string()]));
    assert!(is_archive_excluded("/abs/path/libfoo.a", &["libfoo".to_string()]));
    assert!(is_archive_excluded("/abs/path/libfoo.a", &["libfoo.a".to_string()]));
    assert!(is_archive_excluded(
        "/abs/path/libfoo.a",
        &["/abs/path/libfoo.a".to_string()]
    ));
    assert!(!is_archive_excluded(
        "/abs/path/libfoo.a",
        &["/different/dir/libfoo.a".to_string()]
    ));
    assert!(!is_archive_excluded("/abs/path/lib.a", &["".to_string()]));

    // 2. Build `libfoo.a` exporting `foo_default` (`STV_DEFAULT`), `foo_protected` (`STV_PROTECTED`),
    //    and `foo_common` (`SHN_COMMON`), plus `libbar.a` exporting `bar_default`.
    let mut b_foo = ObjBuilder::new(EM_X86_64);
    let s_ft = b_foo.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        vec![0xb8, 0x0a, 0, 0, 0, 0xc3, 0xb8, 0x14, 0, 0, 0, 0xc3],
    );
    b_foo.add_symbol("foo_default", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_ft, 0, 6);
    b_foo.add_symbol(
        "foo_protected",
        STB_GLOBAL,
        STT_FUNC,
        STV_PROTECTED,
        s_ft,
        6,
        6,
    );
    b_foo.add_symbol("foo_common", STB_GLOBAL, STT_OBJECT, STV_DEFAULT, SHN_COMMON, 8, 8);
    let foo_o = b_foo.finish();

    let mut b_bar = ObjBuilder::new(EM_X86_64);
    let s_bt = b_bar.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        vec![0xb8, 0x0c, 0, 0, 0, 0xc3],
    );
    b_bar.add_symbol("bar_default", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_bt, 0, 6);
    let bar_o = b_bar.finish();

    let libfoo_a = dir.join("libfoo.a");
    let libbar_a = dir.join("libbar.a");
    fs::write(
        &libfoo_a,
        build_gnu_archive(&[(
            "foo.o",
            &foo_o,
            &["foo_default", "foo_protected", "foo_common"],
        )]),
    )
    .unwrap();
    fs::write(
        &libbar_a,
        build_gnu_archive(&[("bar.o", &bar_o, &["bar_default"])]),
    )
    .unwrap();

    // Build `main.o` referencing `foo_default`, `foo_protected`, `foo_common`, `bar_default`,
    // and defining `obj_exported_fn` (`STV_DEFAULT`).
    let mut b_main = ObjBuilder::new(EM_X86_64);
    let s_mt = b_main.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        vec![
            0xe8, 0, 0, 0, 0, // call foo_default
            0xe8, 0, 0, 0, 0, // call foo_protected
            0xe8, 0, 0, 0, 0, // call bar_default
            0x48, 0x8b, 0x05, 0, 0, 0, 0, // mov foo_common@GOTPCREL(%rip), %rax
            0xc3,
        ],
    );
    b_main.add_symbol("_start", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_mt, 0, 23);
    b_main.add_symbol("obj_exported_fn", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_mt, 0, 23);
    let u_fd = b_main.add_symbol("foo_default", STB_GLOBAL, STT_FUNC, STV_DEFAULT, SHN_UNDEF, 0, 0);
    let u_fp = b_main.add_symbol("foo_protected", STB_GLOBAL, STT_FUNC, STV_DEFAULT, SHN_UNDEF, 0, 0);
    let u_bd = b_main.add_symbol("bar_default", STB_GLOBAL, STT_FUNC, STV_DEFAULT, SHN_UNDEF, 0, 0);
    let u_fc = b_main.add_symbol("foo_common", STB_GLOBAL, STT_OBJECT, STV_DEFAULT, SHN_UNDEF, 0, 0);
    b_main.add_rela(s_mt, 1, u_fd, R_X86_64_PLT32, -4);
    b_main.add_rela(s_mt, 6, u_fp, R_X86_64_PLT32, -4);
    b_main.add_rela(s_mt, 11, u_bd, R_X86_64_PLT32, -4);
    b_main.add_rela(s_mt, 18, u_fc, R_X86_64_GOTPCREL, -4);
    let main_o = dir.join("main.o");
    fs::write(&main_o, b_main.finish()).unwrap();

    let canon_libfoo = fs::canonicalize(&libfoo_a).unwrap();

    // Test every `--exclude-libs` spelling against BOTH `-L <dir> -lfoo` AND `/abs/path/libfoo.a`
    // in a `-pie --export-dynamic` link!
    for (idx, (exclude_arg, use_l_flag, exclude_all)) in [
        ("foo", true, false),
        ("foo", false, false),
        ("libfoo", true, false),
        ("libfoo.a", true, false),
        ("libfoo.a", false, false),
        (canon_libfoo.to_str().unwrap(), true, false),
        (canon_libfoo.to_str().unwrap(), false, false),
        ("ALL", true, true),
    ]
    .into_iter()
    .enumerate()
    {
        let out_pie = dir.join(format!("pie_excl_{idx}"));
        let mut cmd = Command::new(cli_bin);
        cmd.args([
            "-pie",
            "--export-dynamic",
            "--exclude-libs",
            exclude_arg,
            main_o.to_str().unwrap(),
        ]);
        if use_l_flag {
            cmd.args(["-L", dir.to_str().unwrap(), "-lfoo", "-lbar"]);
        } else {
            cmd.arg(&libfoo_a).arg(&libbar_a);
        }
        cmd.arg("-o").arg(&out_pie);
        let res = cmd.output().unwrap();
        assert!(
            res.status.success(),
            "case {idx} ({exclude_arg}) failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );

        let bytes = fs::read(&out_pie).unwrap();
        let secs = parse_secs(&bytes);
        let dynsyms = parse_sym_table(&bytes, &secs, ".dynsym", ".dynstr");

        // `.o` input symbols MUST still be exported under `--export-dynamic`!
        assert!(dynsyms.iter().any(|s| s.name == "obj_exported_fn"));
        assert!(gnu_hash_contains(&bytes, &secs, "obj_exported_fn"));

        // All 3 `libfoo.a` symbols (`STV_DEFAULT`, `STV_PROTECTED`, `SHN_COMMON`) MUST be hidden!
        for hidden_sym in ["foo_default", "foo_protected", "foo_common"] {
            assert!(
                !dynsyms.iter().any(|s| s.name == hidden_sym),
                "case {idx} ({exclude_arg}, -l={use_l_flag}): {hidden_sym} leaked into .dynsym!"
            );
            assert!(!gnu_hash_contains(&bytes, &secs, hidden_sym));
        }

        // `libbar.a`'s `bar_default` is hidden ONLY when `exclude_arg == "ALL"`!
        assert_eq!(
            dynsyms.iter().any(|s| s.name == "bar_default"),
            !exclude_all,
            "case {idx}: unexpected bar_default export state"
        );

        // Verify `.symtab` demoted `foo_default`, `foo_protected`, AND `foo_common` to `STB_LOCAL` + `STV_HIDDEN`!
        let symtab = parse_sym_table(&bytes, &secs, ".symtab", ".strtab");
        for hidden_sym in ["foo_default", "foo_protected", "foo_common"] {
            let s = symtab.iter().find(|s| s.name == hidden_sym).unwrap();
            assert_eq!(
                (s.bind, s.vis),
                (STB_LOCAL, STV_HIDDEN),
                "case {idx}: {hidden_sym} must be STB_LOCAL + STV_HIDDEN in .symtab"
            );
        }
    }
}

// ============================================================
// Pure-Sandbox Trap 5: Undefined Weak (`STV_DEFAULT` vs `STV_HIDDEN`), AAELF64 `NOP`, & `.eh_frame` NULL
// ============================================================
#[test]
fn test_trap5_hidden_and_default_weak_undefined_under_bsymbolic_and_high_base_static() {
    // 1. AArch64 `-shared -Bsymbolic` with BOTH `STV_DEFAULT` `default_undef_weak` AND
    //    `STV_HIDDEN` `hidden_undef_weak` (GOT load + `CALL26` + `JUMP26` + `.data` pointer):
    let mut b_a64 = ObjBuilder::new(EM_AARCH64);
    let s_code = b_a64.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        vec![
            0x00, 0x00, 0x00, 0x90, // +0:  adrp x0, :got:hidden_undef_weak
            0x00, 0x00, 0x40, 0xf9, // +4:  ldr  x0, [x0, :got_lo12:hidden_undef_weak]
            0x00, 0x00, 0x00, 0x94, // +8:  bl   hidden_undef_weak  -> MUST become NOP (0xd503201f)!
            0x00, 0x00, 0x00, 0x14, // +12: b    hidden_undef_weak  -> MUST become NOP (0xd503201f)!
            0x01, 0x00, 0x00, 0x90, // +16: adrp x1, :got:default_undef_weak
            0x21, 0x00, 0x40, 0xf9, // +20: ldr  x1, [x1, :got_lo12:default_undef_weak]
            0x00, 0x00, 0x00, 0x94, // +24: bl   default_undef_weak -> MUST use PLT!
            0xc0, 0x03, 0x5f, 0xd6, // +28: ret
        ],
    );
    let s_data = b_a64.add_section(
        ".data",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE,
        8,
        vec![0u8; 8],
    );
    b_a64.add_symbol("dso_entry", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_code, 0, 32);
    let sym_hw = b_a64.add_symbol(
        "hidden_undef_weak",
        STB_WEAK,
        STT_FUNC,
        STV_HIDDEN,
        SHN_UNDEF,
        0,
        0,
    );
    let sym_dw = b_a64.add_symbol(
        "default_undef_weak",
        STB_WEAK,
        STT_FUNC,
        STV_DEFAULT,
        SHN_UNDEF,
        0,
        0,
    );
    b_a64.add_rela(s_code, 0, sym_hw, R_AARCH64_ADR_GOT_PAGE, 0);
    b_a64.add_rela(s_code, 4, sym_hw, R_AARCH64_LD64_GOT_LO12_NC, 0);
    b_a64.add_rela(s_code, 8, sym_hw, R_AARCH64_CALL26, 0);
    b_a64.add_rela(s_code, 12, sym_hw, R_AARCH64_JUMP26, 0);
    b_a64.add_rela(s_code, 16, sym_dw, R_AARCH64_ADR_GOT_PAGE, 0);
    b_a64.add_rela(s_code, 20, sym_dw, R_AARCH64_LD64_GOT_LO12_NC, 0);
    b_a64.add_rela(s_code, 24, sym_dw, R_AARCH64_CALL26, 0);
    b_a64.add_rela(s_data, 0, sym_hw, R_AARCH64_ABS64, 0);
    let a64_bytes = b_a64.finish();

    let dso_out = link_raw_inputs(
        &[RawInput {
            name: "a64_weak.o".to_string(),
            bytes: a64_bytes.clone(),
        }],
        &LinkerConfig {
            output_kind: OutputKind::SharedLib,
            symbolic: SymbolicMode::All,
            ..LinkerConfig::default()
        },
    )
    .expect("link AArch64 -shared -Bsymbolic with default & hidden weak undef");

    let secs = parse_secs(&dso_out.bytes);
    let dynsyms = parse_sym_table(&dso_out.bytes, &secs, ".dynsym", ".dynstr");
    assert!(
        !dynsyms.iter().any(|s| s.name == "hidden_undef_weak"),
        "STV_HIDDEN WeakUndefined must NOT leak into .dynsym"
    );
    assert!(
        dynsyms
            .iter()
            .any(|s| s.name == "default_undef_weak" && s.bind == STB_WEAK && s.shndx == SHN_UNDEF),
        "STV_DEFAULT WeakUndefined must remain a weak import in .dynsym under -Bsymbolic"
    );

    // Zero `R_AARCH64_RELATIVE` relocations allowed on NULL weak slots (would add ASLR load_bias!).
    let rela_dyn = parse_rela_types(&dso_out.bytes, &secs, ".rela.dyn");
    assert_eq!(
        rela_dyn.iter().filter(|&&t| t == R_AARCH64_RELATIVE).count(),
        0,
        "unresolved hidden weak slots in .got / .data must NOT receive R_AARCH64_RELATIVE"
    );
    assert_eq!(
        rela_dyn.iter().filter(|&&t| t == R_AARCH64_GLOB_DAT).count(),
        1,
        "only default_undef_weak gets GLOB_DAT"
    );
    assert_eq!(
        parse_rela_types(&dso_out.bytes, &secs, ".rela.plt").len(),
        1,
        "only default_undef_weak gets JUMP_SLOT"
    );

    // Verify AAELF64 §5.7.6 `NOP` (`0xd503201f`) at `+8` and `+12`, and `.data` qword == 0!
    let text_sec = &secs[".text"];
    assert_eq!(read_u32_le(&dso_out.bytes, text_sec.foff + 8).unwrap(), 0xd503_201f);
    assert_eq!(read_u32_le(&dso_out.bytes, text_sec.foff + 12).unwrap(), 0xd503_201f);
    let data_sec = &secs[".data"];
    assert_eq!(read_u64_le(&dso_out.bytes, data_sec.foff).unwrap(), 0);

    // 2. High-base `StaticExec` (`0x2000_0000` = 512 MiB > 128 MiB on AArch64; `0x1_0000_0000` =
    //    4 GiB > 2 GiB on x86-64) with direct branch to `WeakUndefined` + `.eh_frame` weak LSDA!
    for (e_machine, eh_arch, base_addr, code, br_type, br_off, br_add) in [
        (
            EM_AARCH64,
            EhArch::Aarch64,
            0x2000_0000u64,
            vec![0x00, 0x00, 0x00, 0x94, 0xc0, 0x03, 0x5f, 0xd6],
            R_AARCH64_CALL26,
            0u64,
            0i64,
        ),
        (
            EM_X86_64,
            EhArch::X86_64,
            0x1_0000_0000u64,
            vec![0xe8, 0, 0, 0, 0, 0xc3, 0x90, 0x90],
            R_X86_64_PLT32,
            1u64,
            -4i64,
        ),
    ] {
        let mut plan = FrameUnwindPlan::new(eh_arch, ".L_start", 8);
        plan.personality = Some("__gxx_personality_v0".to_string());
        plan.lsda = Some(SymbolRef::new("optional_weak_lsda", 0));
        let mut ehb = EhFrameBuilder::new(eh_arch);
        ehb.add_function(&plan).unwrap();
        let eh_sec = ehb.finish(true);

        let mut b = ObjBuilder::new(e_machine);
        let s_t = b.add_section(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 16, code);
        let s_eh = b.add_section(
            ".eh_frame",
            eh_arch.eh_frame_section_type(),
            SHF_ALLOC,
            8,
            eh_sec.bytes.clone(),
        );
        let sym_l = b.add_symbol(".L_start", STB_LOCAL, STT_FUNC, STV_DEFAULT, s_t, 0, 8);
        b.add_symbol("_start", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_t, 0, 8);
        let sym_wf = b.add_symbol("undef_weak_fn", STB_WEAK, STT_FUNC, STV_DEFAULT, SHN_UNDEF, 0, 0);
        let sym_wp = b.add_symbol(
            "DW.ref.__gxx_personality_v0",
            STB_WEAK,
            STT_OBJECT,
            STV_HIDDEN,
            SHN_UNDEF,
            0,
            0,
        );
        let sym_wl = b.add_symbol(
            "optional_weak_lsda",
            STB_WEAK,
            STT_OBJECT,
            STV_DEFAULT,
            SHN_UNDEF,
            0,
            0,
        );
        b.add_rela(s_t, br_off, sym_wf, br_type, br_add);
        for rel in &eh_sec.relocs {
            let sid = match rel.symbol.as_str() {
                ".L_start" => sym_l,
                "DW.ref.__gxx_personality_v0" => sym_wp,
                "optional_weak_lsda" => sym_wl,
                other => panic!("unexpected {other}"),
            };
            b.add_rela(s_eh, rel.offset, sid, rel.r_type, rel.addend);
        }

        let linked = link_raw_inputs(
            &[RawInput {
                name: "high_base_weak.o".to_string(),
                bytes: b.finish(),
            }],
            &LinkerConfig {
                output_kind: OutputKind::StaticExec,
                base_addr,
                eh_frame_hdr: true,
                ..LinkerConfig::default()
            },
        )
        .expect("high-base StaticExec with WeakUndefined branch + weak LSDA must succeed");

        let lsecs = parse_secs(&linked.bytes);
        let eh = &lsecs[".eh_frame"];
        let parsed = parse_eh_frame(&linked.bytes[eh.foff..eh.foff + eh.size], eh.vma, 1).unwrap();
        assert_eq!(parsed.fdes.len(), 1);
        assert_eq!(
            parsed.fdes[0].lsda, None,
            "unresolved weak LSDA in .eh_frame must encode as DWARF NULL (0x00000000)"
        );
    }
}

// ============================================================
// Pure-Sandbox Trap 6: `--icf=all` + `.eh_frame_hdr` Monotonicity & Malformed Flag Errors
// ============================================================
#[test]
fn test_trap6_icf_all_eh_frame_hdr_monotonicity_and_cli_malformed_errors() {
    let dir = test_dir("trap6_icf_and_errors");
    let cli_bin = env!("CARGO_BIN_EXE_gpucc-ld");

    for (e_machine, eh_arch, ident_body, unique_body) in [
        (
            EM_AARCH64,
            EhArch::Aarch64,
            vec![
                0xfd, 0x7b, 0xbf, 0xa9, 0x40, 0x05, 0x80, 0x52, 0xfd, 0x7b, 0xc1, 0xa8, 0xc0, 0x03,
                0x5f, 0xd6,
            ],
            vec![
                0xfd, 0x7b, 0xbf, 0xa9, 0x20, 0x01, 0x80, 0x52, 0xfd, 0x7b, 0xc1, 0xa8, 0xc0, 0x03,
                0x5f, 0xd6,
            ],
        ),
        (
            EM_X86_64,
            EhArch::X86_64,
            vec![
                0x55, 0x48, 0x89, 0xe5, 0xb8, 0x2a, 0, 0, 0, 0x5d, 0xc3, 0x90, 0x90, 0x90, 0x90,
                0x90,
            ],
            vec![
                0x55, 0x48, 0x89, 0xe5, 0xb8, 0x09, 0, 0, 0, 0x5d, 0xc3, 0x90, 0x90, 0x90, 0x90,
                0x90,
            ],
        ),
    ] {
        // Place `.init` (rank 0, lower VMA) AFTER `.text.*` (rank 2, higher VMA) in input order so
        // input FDE order is deliberately OUT OF VMA ORDER, while `fn_a`, `fn_b`, and `fn_c` all
        // have FDEs and fold into the SAME VMA under `--icf=all`!
        let make_plan = |sym: &str| FrameUnwindPlan::new(eh_arch, sym, 16);
        let mut eh1 = EhFrameBuilder::new(eh_arch);
        eh1.add_function(&make_plan(".L_start")).unwrap();
        eh1.add_function(&make_plan(".L_fn_a")).unwrap();
        eh1.add_function(&make_plan(".L_fn_b")).unwrap();
        eh1.add_function(&make_plan(".L_init_fn")).unwrap();
        let eh1_sec = eh1.finish(false);

        let mut b1 = ObjBuilder::new(e_machine);
        let s_st = b1.add_section(
            ".text._start",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            16,
            unique_body.clone(),
        );
        let s_a = b1.add_section(
            ".text.fn_a",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            16,
            ident_body.clone(),
        );
        let s_b = b1.add_section(
            ".text.fn_b",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            16,
            ident_body.clone(),
        );
        let s_init = b1.add_section(
            ".init",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            16,
            unique_body,
        );
        let s_eh1 = b1.add_section(
            ".eh_frame",
            eh_arch.eh_frame_section_type(),
            SHF_ALLOC,
            8,
            eh1_sec.bytes.clone(),
        );
        let l_st = b1.add_symbol(".L_start", STB_LOCAL, STT_FUNC, STV_DEFAULT, s_st, 0, 16);
        let l_a = b1.add_symbol(".L_fn_a", STB_LOCAL, STT_FUNC, STV_DEFAULT, s_a, 0, 16);
        let l_b = b1.add_symbol(".L_fn_b", STB_LOCAL, STT_FUNC, STV_DEFAULT, s_b, 0, 16);
        let l_in = b1.add_symbol(".L_init_fn", STB_LOCAL, STT_FUNC, STV_DEFAULT, s_init, 0, 16);
        b1.add_symbol("_start", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_st, 0, 16);
        b1.add_symbol("fn_a", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_a, 0, 16);
        b1.add_symbol("fn_b", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_b, 0, 16);
        for rel in &eh1_sec.relocs {
            let sid = match rel.symbol.as_str() {
                ".L_start" => l_st,
                ".L_fn_a" => l_a,
                ".L_fn_b" => l_b,
                ".L_init_fn" => l_in,
                other => panic!("unexpected {other}"),
            };
            b1.add_rela(s_eh1, rel.offset, sid, rel.r_type, rel.addend);
        }

        // Second TU with `fn_c` (also identical, AND its FDE targets GLOBAL symbol `fn_a` directly
        // to exercise duplicate-PC FDE deduplication on top of ICF section folding!).
        let mut eh2 = EhFrameBuilder::new(eh_arch);
        eh2.add_function(&make_plan(".L_fn_c")).unwrap();
        eh2.add_function(&make_plan("fn_a")).unwrap();
        let eh2_sec = eh2.finish(true);

        let mut b2 = ObjBuilder::new(e_machine);
        let s_c = b2.add_section(
            ".text.fn_c",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            16,
            ident_body,
        );
        let s_eh2 = b2.add_section(
            ".eh_frame",
            eh_arch.eh_frame_section_type(),
            SHF_ALLOC,
            8,
            eh2_sec.bytes.clone(),
        );
        let l_c = b2.add_symbol(".L_fn_c", STB_LOCAL, STT_FUNC, STV_DEFAULT, s_c, 0, 16);
        b2.add_symbol("fn_c", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_c, 0, 16);
        let u_fna = b2.add_symbol("fn_a", STB_GLOBAL, STT_FUNC, STV_DEFAULT, SHN_UNDEF, 0, 0);
        for rel in &eh2_sec.relocs {
            let sid = match rel.symbol.as_str() {
                ".L_fn_c" => l_c,
                "fn_a" => u_fna,
                other => panic!("unexpected {other}"),
            };
            b2.add_rela(s_eh2, rel.offset, sid, rel.r_type, rel.addend);
        }

        let linked = link_raw_inputs(
            &[
                RawInput {
                    name: "icf1.o".to_string(),
                    bytes: b1.finish(),
                },
                RawInput {
                    name: "icf2.o".to_string(),
                    bytes: b2.finish(),
                },
            ],
            &LinkerConfig {
                output_kind: OutputKind::StaticExec,
                icf: IcfMode::All,
                eh_frame_hdr: true,
                ..LinkerConfig::default()
            },
        )
        .expect("link --icf=all + --eh-frame-hdr");

        assert_eq!(linked.stats.icf_folded_sections, 2, "fn_b and fn_c folded into fn_a");
        let secs = parse_secs(&linked.bytes);
        let eh = &secs[".eh_frame"];
        let hdr = &secs[".eh_frame_hdr"];
        let parsed_eh =
            parse_eh_frame(&linked.bytes[eh.foff..eh.foff + eh.size], eh.vma, 1).unwrap();
        let parsed_hdr =
            EhFrameHdr::parse(&linked.bytes[hdr.foff..hdr.foff + hdr.size], hdr.vma).unwrap();

        // Strictly 3 unique functions survive (`.init`, `_start`, `fn_a`), strictly ascending!
        assert_eq!(parsed_eh.fdes.len(), 3);
        assert_eq!(parsed_hdr.entries.len(), 3);
        for pair in parsed_hdr.entries.windows(2) {
            assert!(
                pair[0].initial_pc < pair[1].initial_pc,
                "non-monotonic .eh_frame_hdr entries: {:?}",
                parsed_hdr.entries
            );
        }

        let elf_file = dir.join(format!("icf_hdr_{e_machine}.elf"));
        fs::write(&elf_file, &linked.bytes).unwrap();
        let _ = readelf_strict(&["--debug-dump=frames", "-W"], &elf_file);
    }

    // Verify clean `Err` (zero panic!) on unmatched `--start-group` / `--end-group` and malformed `--build-id`.
    for bad_style in ["0xGG", "0x", "0x123", "0x---:::", "blake2b"] {
        assert!(BuildIdStyle::parse(bad_style).is_err());
    }

    let mut b_min = ObjBuilder::new(EM_X86_64);
    let s = b_min.add_section(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 4, vec![0xc3]);
    b_min.add_symbol("_start", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s, 0, 1);
    let min_o = dir.join("min.o");
    fs::write(&min_o, b_min.finish()).unwrap();

    for bad_cli in [
        vec![min_o.to_str().unwrap(), "--end-group"],
        vec![min_o.to_str().unwrap(), "-)"],
        vec![min_o.to_str().unwrap(), "--start-group"],
        vec![min_o.to_str().unwrap(), "-("],
        vec![min_o.to_str().unwrap(), "--start-group", "-(", "--end-group"],
        vec![min_o.to_str().unwrap(), "--build-id=0xGG"],
        vec![min_o.to_str().unwrap(), "--build-id=0x"],
        vec![min_o.to_str().unwrap(), "--build-id=0xabc"],
        vec![min_o.to_str().unwrap(), "-build-id=0xGG"],
        vec![min_o.to_str().unwrap(), "--exclude-libs"],
    ] {
        let out = Command::new(cli_bin)
            .args(&bad_cli)
            .arg("-o")
            .arg(dir.join("never_written"))
            .output()
            .unwrap();
        assert!(!out.status.success(), "CLI {:?} unexpectedly succeeded", bad_cli);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("gpucc-ld: error:") && !stderr.contains("panicked"),
            "CLI {:?} did not emit clean error: {stderr}",
            bad_cli
        );
    }
}

// ============================================================
// Live ARM64 Hardware Adversarial Execution Tests (Traps 1..6)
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

    fn compile_with(compiler: &str, flags: &[&str], src: &Path, obj: &Path) {
        let st = Command::new(compiler)
            .args(flags)
            .arg("-c")
            .arg(src)
            .arg("-o")
            .arg(obj)
            .status()
            .expect("invoke compiler");
        assert!(st.success(), "{compiler} {:?} failed on {}", flags, src.display());
    }

    /// TRAP 1: 3 separate C++ `.cpp` TUs compiled with `g++ -O2 -fPIC -fno-function-sections -c`
    /// (plus a dead 0th TU winning `DW.ref.*` COMDATs while its `.text` is GC-removed!), linked
    /// into BOTH `-shared` and `-pie` with `--eh-frame-hdr --gc-sections`, verified with
    /// `readelf --debug-dump=frames` (0 warnings on stderr & stdout) + exact distinct non-zero
    /// LSDA VMA checks inside merged `.gcc_except_table` + live ARM64 execution!
    #[test]
    fn test_live_trap1_three_tu_no_function_sections_nonzero_lsda_offsets_dso_and_pie() {
        let test_name =
            "test_live_trap1_three_tu_no_function_sections_nonzero_lsda_offsets_dso_and_pie";
        if !crate::common::require_host_tools(test_name, &["g++", "readelf"]) {
            return;
        }
        let dir = test_dir("live_trap1_3tu_monolithic_lsda");
        let cli_bin = env!("CARGO_BIN_EXE_gpucc-ld");

        let scrt1 = gxx_print_file("Scrt1.o");
        let crti = gxx_print_file("crti.o");
        let crtn = gxx_print_file("crtn.o");
        let crtbegin_s = gxx_print_file("crtbeginS.o");
        let crtend_s = gxx_print_file("crtendS.o");
        let libstdcxx_dir = gxx_print_file("libstdc++.so").parent().unwrap().to_path_buf();
        let libgcc_dir = gxx_print_file("libgcc_s.so.1").parent().unwrap().to_path_buf();
        let libgcc_a_dir = gxx_print_file("libgcc.a").parent().unwrap().to_path_buf();
        let libc_dir = gxx_print_file("libc.so").parent().unwrap().to_path_buf();

        // TU0 (first on link line -> wins `DW.ref.__gxx_personality_v0` & `DW.ref._ZTIi` COMDATs,
        // while its own monolithic `.text` and `.gcc_except_table` are 100% dead under `--gc-sections`!).
        let tu0_cpp = dir.join("tu0_dead.cpp");
        fs::write(
            &tu0_cpp,
            r#"
__attribute__((visibility("hidden"), noinline))
int tu0_completely_unreferenced(int x) {
    try {
        if (x < 0) throw 999;
        return x;
    } catch (int v) {
        return v;
    } catch (double d) {
        return (int)d;
    }
}
"#,
        )
        .unwrap();

        // TU1: throws `int` after RAII `Guard1` cleanup.
        let tu1_cpp = dir.join("tu1.cpp");
        fs::write(
            &tu1_cpp,
            r#"
struct Guard1 {
    int* log;
    int tag;
    ~Guard1() { *log = (*log) * 10 + tag; }
};

__attribute__((noinline))
int tu1_non_throwing_leaf(int x) {
    Guard1 g{&x, 1};
    if (x == -9999) throw 2.5;
    return x + 10;
}

__attribute__((noinline))
int tu1_throw_int(int x, int* log) {
    Guard1 g{log, 1};
    if (x < 0) {
        throw (-x); // throws int!
    }
    return tu1_non_throwing_leaf(x);
}
"#,
        )
        .unwrap();

        // TU2: TWO throwing/catching functions in ONE monolithic `.text` and TWO LSDAs in ONE
        // monolithic `.gcc_except_table` (throws/catches `long`, then catches `double` -> MISS
        // on `int` -> runs RAII `Guard2` -> unwinds to TU3!).
        let tu2_cpp = dir.join("tu2.cpp");
        fs::write(
            &tu2_cpp,
            r#"
extern int tu1_throw_int(int x, int* log);

struct Guard2 {
    int* log;
    int tag;
    ~Guard2() { *log = (*log) * 10 + tag; }
};

__attribute__((noinline))
long tu2_throw_and_catch_long(long v, int* log) {
    try {
        Guard2 g_inner{log, 5};
        if (v > 0) {
            throw (v * 100L);
        }
        return v;
    } catch (long caught_l) {
        *log = (*log) * 10 + 6;
        return caught_l + 7;
    }
}

__attribute__((noinline))
int tu2_catch_double_miss(int x, int* log) {
    long lv = tu2_throw_and_catch_long(3, log);
    if (lv != 307) return -1000;
    Guard2 g_outer{log, 2};
    try {
        return tu1_throw_int(x, log) + (int)lv;
    } catch (double d) {
        *log = 999999; // MUST NOT match `int`!
        return (int)d;
    }
}
"#,
        )
        .unwrap();

        // TU3: catches `int` after running its own RAII `Guard3` destructor!
        let tu3_cpp = dir.join("tu3.cpp");
        fs::write(
            &tu3_cpp,
            r#"
extern int tu2_catch_double_miss(int x, int* log);

struct Guard3 {
    int* log;
    int tag;
    ~Guard3() { *log = (*log) * 10 + tag; }
};

extern "C" __attribute__((noinline))
int dso_run_3tu_unwind(int x, int* out_log) {
    int log = 0;
    try {
        Guard3 g3{&log, 3};
        int r = tu2_catch_double_miss(x, &log);
        *out_log = log;
        return r;
    } catch (int caught_i) {
        log = log * 10 + 4;
        *out_log = log;
        return caught_i;
    }
}
"#,
        )
        .unwrap();

        let main_cpp = dir.join("main_t1.cpp");
        fs::write(
            &main_cpp,
            r#"
#include <cstdio>
extern "C" int dso_run_3tu_unwind(int x, int* out_log);
extern int tu2_catch_double_miss(int x, int* log);

struct MainGuard {
    int* log;
    ~MainGuard() { *log = (*log) * 10 + 8; }
};

int main() {
    int dso_log = 0;
    int dso_caught = dso_run_3tu_unwind(-27, &dso_log);
    if (dso_caught != 27 || dso_log != 561234) {
        return 11;
    }
    int pie_log = 0;
    int pie_caught = 0;
    try {
        MainGuard mg{&pie_log};
        (void)tu2_catch_double_miss(-15, &pie_log);
        return 12;
    } catch (int c) {
        pie_log = pie_log * 10 + 9;
        pie_caught = c;
    }
    if (pie_caught != 15 || pie_log != 561289) {
        return 13;
    }
    std::puts("TRAP1_3TU_OK");
    return dso_caught + pie_caught; // 42
}
"#,
        )
        .unwrap();

        let mono_flags = ["-O2", "-fPIC", "-fno-function-sections", "-fno-stack-protector"];
        let (tu0_o, tu1_o, tu2_o, tu3_o, main_o) = (
            dir.join("tu0_dead.o"),
            dir.join("tu1.o"),
            dir.join("tu2.o"),
            dir.join("tu3.o"),
            dir.join("main_t1.o"),
        );
        for (src, obj) in [
            (&tu0_cpp, &tu0_o),
            (&tu1_cpp, &tu1_o),
            (&tu2_cpp, &tu2_o),
            (&tu3_cpp, &tu3_o),
            (&main_cpp, &main_o),
        ] {
            compile_with("g++", &mono_flags, src, obj);
        }

        let libt1_so = dir.join("libt1.so");
        let st_dso = Command::new(cli_bin)
            .args([
                "-shared",
                "-soname",
                "libt1.so",
                "--eh-frame-hdr",
                "--gc-sections",
                crti.to_str().unwrap(),
                crtbegin_s.to_str().unwrap(),
                tu0_o.to_str().unwrap(),
                tu1_o.to_str().unwrap(),
                tu2_o.to_str().unwrap(),
                tu3_o.to_str().unwrap(),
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
                libt1_so.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            st_dso.status.success(),
            "libt1.so failed: {}",
            String::from_utf8_lossy(&st_dso.stderr)
        );

        let main_pie = dir.join("main_t1_pie");
        let st_pie = Command::new(cli_bin)
            .args([
                "-pie",
                "--dynamic-linker",
                "/lib/ld-linux-aarch64.so.1",
                "--eh-frame-hdr",
                "--gc-sections",
                scrt1.to_str().unwrap(),
                crti.to_str().unwrap(),
                crtbegin_s.to_str().unwrap(),
                tu0_o.to_str().unwrap(),
                tu1_o.to_str().unwrap(),
                tu2_o.to_str().unwrap(),
                tu3_o.to_str().unwrap(),
                main_o.to_str().unwrap(),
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
                "-lt1",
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
            "main_t1_pie failed: {}",
            String::from_utf8_lossy(&st_pie.stderr)
        );

        for artifact in [&libt1_so, &main_pie] {
            let frames_txt = readelf_strict(&["--debug-dump=frames", "-l", "-W"], artifact).unwrap();
            assert!(frames_txt.contains("GNU_EH_FRAME"));

            // Verify every FDE in `.eh_frame_hdr` resolves cleanly and that multiple distinct
            // non-zero-offset LSDAs lie strictly inside `.gcc_except_table`!
            let bytes = fs::read(artifact).unwrap();
            let secs = parse_secs(&bytes);
            let eh = &secs[".eh_frame"];
            let hdr = &secs[".eh_frame_hdr"];
            let except = &secs[".gcc_except_table"];
            let parsed_eh =
                parse_eh_frame(&bytes[eh.foff..eh.foff + eh.size], eh.vma, 1).unwrap();
            let parsed_hdr =
                EhFrameHdr::parse(&bytes[hdr.foff..hdr.foff + hdr.size], hdr.vma).unwrap();

            assert_eq!(parsed_hdr.entries.len(), parsed_eh.fdes.len());
            let mut lsdas: Vec<u64> = Vec::new();
            for entry in &parsed_hdr.entries {
                let fde = parsed_eh
                    .fdes
                    .iter()
                    .find(|f| eh.vma + (f.offset as u64) == entry.fde_vma)
                    .expect("hdr entry points to exact FDE");
                assert_eq!(fde.initial_pc, entry.initial_pc);
                if let Some(lsda_vma) = fde.lsda {
                    assert!(
                        lsda_vma >= except.vma && lsda_vma < except.vma + (except.size as u64),
                        "LSDA {lsda_vma:#x} outside .gcc_except_table [{:#x}..{:#x})",
                        except.vma,
                        except.vma + (except.size as u64)
                    );
                    lsdas.push(lsda_vma);
                }
            }
            lsdas.sort_unstable();
            let total_lsda_fdes = lsdas.len();
            lsdas.dedup();
            assert!(
                total_lsda_fdes >= 4 && lsdas.len() == total_lsda_fdes,
                "expected >= 4 distinct LSDA addresses across 3 monolithic TUs, got {:?}",
                lsdas
            );
            assert!(
                lsdas.iter().any(|&v| v > except.vma),
                "TU2/TU3 LSDAs must sit at non-zero offsets inside merged .gcc_except_table"
            );
        }

        if !crate::common::require_fhs_dynamic_loader(test_name) {
            return;
        }
        let run = crate::common::exec_output(&main_pie);
        assert_eq!(
            run.status.code(),
            Some(42),
            "Trap 1 live run failed: stdout={} stderr={}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&run.stdout), "TRAP1_3TU_OK\n");
    }

    /// TRAP 2 Live: Real `Scrt1.o` (`.note.ABI-tag`, align 4) + `-mbranch-protection=standard` C++
    /// objects (`.note.gnu.property`, align 8) + `--build-id=sha1` and `--build-id=uuid`.
    #[test]
    fn test_live_trap2_scrt1_and_bti_pac_property_notes_with_sha1_and_uuid_build_id() {
        let test_name =
            "test_live_trap2_scrt1_and_bti_pac_property_notes_with_sha1_and_uuid_build_id";
        if !crate::common::require_host_tools(test_name, &["g++", "readelf"]) {
            return;
        }
        let dir = test_dir("live_trap2_notes");
        let cli_bin = env!("CARGO_BIN_EXE_gpucc-ld");

        let scrt1 = gxx_print_file("Scrt1.o");
        let crti = gxx_print_file("crti.o");
        let crtn = gxx_print_file("crtn.o");
        let crtbegin_s = gxx_print_file("crtbeginS.o");
        let crtend_s = gxx_print_file("crtendS.o");
        let libc_dir = gxx_print_file("libc.so").parent().unwrap().to_path_buf();

        let a_cpp = dir.join("bp_a.cpp");
        let main_cpp = dir.join("bp_main.cpp");
        fs::write(&a_cpp, "int bp_mul(int x) { return x * 6; }\n").unwrap();
        fs::write(&main_cpp, "extern int bp_mul(int); int main() { return bp_mul(7); }\n").unwrap();
        let (a_o, main_o) = (dir.join("bp_a.o"), dir.join("bp_main.o"));
        let bp_flags = ["-O2", "-fPIC", "-mbranch-protection=standard"];
        compile_with("g++", &bp_flags, &a_cpp, &a_o);
        compile_with("g++", &bp_flags, &main_cpp, &main_o);

        for style in ["sha1", "uuid"] {
            let exe = dir.join(format!("bp_pie_{style}"));
            let st = Command::new(cli_bin)
                .args([
                    "-pie",
                    "--dynamic-linker",
                    "/lib/ld-linux-aarch64.so.1",
                    "--eh-frame-hdr",
                    &format!("--build-id={style}"),
                    scrt1.to_str().unwrap(),
                    crti.to_str().unwrap(),
                    crtbegin_s.to_str().unwrap(),
                    a_o.to_str().unwrap(),
                    main_o.to_str().unwrap(),
                    "-L",
                    libc_dir.to_str().unwrap(),
                    "-lc",
                    crtend_s.to_str().unwrap(),
                    crtn.to_str().unwrap(),
                    "-o",
                    exe.to_str().unwrap(),
                ])
                .output()
                .unwrap();
            assert!(
                st.status.success(),
                "--build-id={style} failed: {}",
                String::from_utf8_lossy(&st.stderr)
            );

            let notes_txt = readelf_strict(&["-n", "-l", "-W"], &exe).unwrap();
            assert!(notes_txt.contains("NT_GNU_ABI_TAG"));
            assert!(notes_txt.contains("NT_GNU_BUILD_ID"));
            assert!(notes_txt.contains("NT_GNU_PROPERTY_TYPE_0"));

            if crate::common::require_fhs_dynamic_loader(test_name) {
                let run = crate::common::exec_output(&exe);
                assert_eq!(run.status.code(), Some(42));
            }
        }
    }

    /// TRAP 3 Live: `--whole-archive` + `--gc-sections` preserving unreferenced `.init_array`
    /// static constructor (`g_registered == 42` with `--whole-archive`, `0` without).
    #[test]
    fn test_live_trap3_whole_archive_plus_gc_sections_preserves_unreferenced_init_array_ctor() {
        let test_name =
            "test_live_trap3_whole_archive_plus_gc_sections_preserves_unreferenced_init_array_ctor";
        if !crate::common::require_host_tools(test_name, &["gcc", "ar"]) {
            return;
        }
        let dir = test_dir("live_trap3_whole_archive_gc");
        let cli_bin = env!("CARGO_BIN_EXE_gpucc-ld");

        let scrt1 = gxx_print_file("Scrt1.o");
        let crti = gxx_print_file("crti.o");
        let crtn = gxx_print_file("crtn.o");
        let crtbegin_s = gxx_print_file("crtbeginS.o");
        let crtend_s = gxx_print_file("crtendS.o");
        let libc_dir = gxx_print_file("libc.so").parent().unwrap().to_path_buf();

        let reg_c = dir.join("reg.c");
        let main_c = dir.join("main.c");
        fs::write(
            &reg_c,
            r#"
extern int g_registered;
__attribute__((constructor))
static void register_op(void) {
    g_registered += 42;
}
"#,
        )
        .unwrap();
        fs::write(
            &main_c,
            r#"
int g_registered = 0;
int main(void) {
    return g_registered;
}
"#,
        )
        .unwrap();

        let (reg_o, main_o) = (dir.join("reg.o"), dir.join("main.o"));
        let c_flags = ["-O2", "-fPIC", "-ffunction-sections", "-fdata-sections"];
        compile_with("gcc", &c_flags, &reg_c, &reg_o);
        compile_with("gcc", &c_flags, &main_c, &main_o);

        let libreg_a = dir.join("libreg.a");
        assert!(
            Command::new("ar")
                .args(["rcs"])
                .arg(&libreg_a)
                .arg(&reg_o)
                .status()
                .unwrap()
                .success()
        );

        let bin_with_wa = dir.join("with_wa");
        let st_with = Command::new(cli_bin)
            .args([
                "-pie",
                "--dynamic-linker",
                "/lib/ld-linux-aarch64.so.1",
                "--gc-sections",
                scrt1.to_str().unwrap(),
                crti.to_str().unwrap(),
                crtbegin_s.to_str().unwrap(),
                main_o.to_str().unwrap(),
                "--whole-archive",
                libreg_a.to_str().unwrap(),
                "--no-whole-archive",
                "-L",
                libc_dir.to_str().unwrap(),
                "-lc",
                crtend_s.to_str().unwrap(),
                crtn.to_str().unwrap(),
                "-o",
                bin_with_wa.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(st_with.status.success());

        let bin_without_wa = dir.join("without_wa");
        let st_without = Command::new(cli_bin)
            .args([
                "-pie",
                "--dynamic-linker",
                "/lib/ld-linux-aarch64.so.1",
                "--gc-sections",
                scrt1.to_str().unwrap(),
                crti.to_str().unwrap(),
                crtbegin_s.to_str().unwrap(),
                main_o.to_str().unwrap(),
                libreg_a.to_str().unwrap(),
                "-L",
                libc_dir.to_str().unwrap(),
                "-lc",
                crtend_s.to_str().unwrap(),
                crtn.to_str().unwrap(),
                "-o",
                bin_without_wa.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(st_without.status.success());

        if !crate::common::require_fhs_dynamic_loader(test_name) {
            return;
        }
        assert_eq!(crate::common::exec_output(&bin_with_wa).status.code(), Some(42));
        assert_eq!(crate::common::exec_output(&bin_without_wa).status.code(), Some(0));
    }

    /// TRAP 4 Live: `--exclude-libs` forms (`foo`, `libfoo.a`, `/abs/path/libfoo.a`, `ALL`) +
    /// `--export-dynamic` on a `-pie` link.
    #[test]
    fn test_live_trap4_exclude_libs_forms_with_export_dynamic_pie() {
        let test_name = "test_live_trap4_exclude_libs_forms_with_export_dynamic_pie";
        if !crate::common::require_host_tools(test_name, &["gcc", "ar", "readelf"]) {
            return;
        }
        let dir = test_dir("live_trap4_exclude_libs");
        let cli_bin = env!("CARGO_BIN_EXE_gpucc-ld");

        let scrt1 = gxx_print_file("Scrt1.o");
        let crti = gxx_print_file("crti.o");
        let crtn = gxx_print_file("crtn.o");
        let crtbegin_s = gxx_print_file("crtbeginS.o");
        let crtend_s = gxx_print_file("crtendS.o");
        let libc_dir = gxx_print_file("libc.so").parent().unwrap().to_path_buf();

        let foo_c = dir.join("foo.c");
        let main_c = dir.join("main.c");
        fs::write(
            &foo_c,
            r#"
int foo_ar_default(void) { return 10; }
__attribute__((visibility("protected")))
int foo_ar_protected(void) { return 20; }
"#,
        )
        .unwrap();
        fs::write(
            &main_c,
            r#"
extern int foo_ar_default(void);
extern int foo_ar_protected(void);
int main_obj_exported(void) { return 12; }
int main(void) { return foo_ar_default() + foo_ar_protected() + main_obj_exported(); }
"#,
        )
        .unwrap();

        let (foo_o, main_o) = (dir.join("foo.o"), dir.join("main.o"));
        compile_with("gcc", &["-O2", "-fPIC"], &foo_c, &foo_o);
        compile_with("gcc", &["-O2", "-fPIC"], &main_c, &main_o);
        let libfoo_a = dir.join("libfoo.a");
        assert!(
            Command::new("ar")
                .args(["rcs"])
                .arg(&libfoo_a)
                .arg(&foo_o)
                .status()
                .unwrap()
                .success()
        );
        let abs_libfoo = fs::canonicalize(&libfoo_a).unwrap();

        for (idx, (spec, via_l)) in [
            ("foo", true),
            ("foo", false),
            ("libfoo.a", true),
            ("libfoo.a", false),
            (abs_libfoo.to_str().unwrap(), true),
            ("ALL", true),
        ]
        .into_iter()
        .enumerate()
        {
            let exe = dir.join(format!("t4_pie_{idx}"));
            let mut cmd = Command::new(cli_bin);
            cmd.args([
                "-pie",
                "--dynamic-linker",
                "/lib/ld-linux-aarch64.so.1",
                "--export-dynamic",
                "--exclude-libs",
                spec,
                scrt1.to_str().unwrap(),
                crti.to_str().unwrap(),
                crtbegin_s.to_str().unwrap(),
                main_o.to_str().unwrap(),
            ]);
            if via_l {
                cmd.args(["-L", dir.to_str().unwrap(), "-lfoo"]);
            } else {
                cmd.arg(&abs_libfoo);
            }
            cmd.args([
                "-L",
                libc_dir.to_str().unwrap(),
                "-lc",
                crtend_s.to_str().unwrap(),
                crtn.to_str().unwrap(),
                "-o",
                exe.to_str().unwrap(),
            ]);
            let st = cmd.output().unwrap();
            assert!(st.status.success());

            let dyn_txt = readelf_strict(&["--dyn-syms", "-W"], &exe).unwrap();
            assert!(dyn_txt.contains("main_obj_exported"));
            assert!(!dyn_txt.contains("foo_ar_default"));
            assert!(!dyn_txt.contains("foo_ar_protected"));

            if crate::common::require_fhs_dynamic_loader(test_name) {
                assert_eq!(crate::common::exec_output(&exe).status.code(), Some(42));
            }
        }
    }

    /// TRAP 5 Live: `-Bsymbolic-functions` (function bound locally, data global interposed via
    /// GOT `GLOB_DAT`) + `-Bsymbolic` undefined weak symbols (`STV_DEFAULT` and `STV_HIDDEN`,
    /// compiled at `-O0` to force direct `R_AARCH64_CALL26` `bl` alongside GOT null check).
    #[test]
    fn test_live_trap5_bsymbolic_functions_data_preemption_and_bsymbolic_undef_weak() {
        let test_name =
            "test_live_trap5_bsymbolic_functions_data_preemption_and_bsymbolic_undef_weak";
        if !crate::common::require_host_tools(test_name, &["gcc", "readelf"]) {
            return;
        }
        let dir = test_dir("live_trap5_symbolic");
        let cli_bin = env!("CARGO_BIN_EXE_gpucc-ld");

        let scrt1 = gxx_print_file("Scrt1.o");
        let crti = gxx_print_file("crti.o");
        let crtn = gxx_print_file("crtn.o");
        let crtbegin_s = gxx_print_file("crtbeginS.o");
        let crtend_s = gxx_print_file("crtendS.o");
        let libc_dir = gxx_print_file("libc.so").parent().unwrap().to_path_buf();

        let dso_fn_c = dir.join("dso_fn.c");
        fs::write(
            &dso_fn_c,
            r#"
int hook_var = 10;
__attribute__((noinline))
int hook_fn(void) { return 5; }
int eval_bsymbolic_functions(void) {
    return hook_fn() + hook_var; // 5 (DSO local) + 37 (main interposed) = 42
}
"#,
        )
        .unwrap();

        let dso_sym_c = dir.join("dso_sym.c");
        fs::write(
            &dso_sym_c,
            r#"
extern int undef_weak_fn(void) __attribute__((weak));
extern int undef_weak_var __attribute__((weak));
__attribute__((weak, visibility("hidden")))
extern int hidden_undef_weak_fn(void);

int eval_bsymbolic_weak(void) {
    if (undef_weak_fn) return 91;
    if (&undef_weak_var) return 92;
    if (hidden_undef_weak_fn) return hidden_undef_weak_fn(); // MUST stay NULL (not main's 99)!
    return 42;
}
"#,
        )
        .unwrap();

        let main_c = dir.join("main.c");
        fs::write(
            &main_c,
            r#"
extern int eval_bsymbolic_functions(void);
extern int eval_bsymbolic_weak(void);

int hook_fn(void) { return 999; }
int hook_var = 37;
int hidden_undef_weak_fn(void) { return 99; }

int main(void) {
    if (eval_bsymbolic_functions() != 42) return 11;
    if (eval_bsymbolic_weak() != 42) return 12;
    return 42;
}
"#,
        )
        .unwrap();

        let (dso_fn_o, dso_sym_o, main_o) = (
            dir.join("dso_fn.o"),
            dir.join("dso_sym.o"),
            dir.join("main.o"),
        );
        compile_with("gcc", &["-O2", "-fPIC"], &dso_fn_c, &dso_fn_o);
        // `-O0 -fPIC` forces separate GOT load + direct `R_AARCH64_CALL26` `bl undef_weak_fn`!
        compile_with("gcc", &["-O0", "-fPIC"], &dso_sym_c, &dso_sym_o);
        compile_with("gcc", &["-O2", "-fPIC"], &main_c, &main_o);

        let libfn_so = dir.join("libt5fn.so");
        let st1 = Command::new(cli_bin)
            .args([
                "-shared",
                "-soname",
                "libt5fn.so",
                "-Bsymbolic-functions",
                crti.to_str().unwrap(),
                crtbegin_s.to_str().unwrap(),
                dso_fn_o.to_str().unwrap(),
                "-L",
                libc_dir.to_str().unwrap(),
                "-lc",
                crtend_s.to_str().unwrap(),
                crtn.to_str().unwrap(),
                "-o",
                libfn_so.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(st1.status.success());

        let libsym_so = dir.join("libt5sym.so");
        let st2 = Command::new(cli_bin)
            .args([
                "-shared",
                "-soname",
                "libt5sym.so",
                "-Bsymbolic",
                crti.to_str().unwrap(),
                crtbegin_s.to_str().unwrap(),
                dso_sym_o.to_str().unwrap(),
                "-L",
                libc_dir.to_str().unwrap(),
                "-lc",
                crtend_s.to_str().unwrap(),
                crtn.to_str().unwrap(),
                "-o",
                libsym_so.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(st2.status.success());

        let exe = dir.join("t5_pie");
        let st3 = Command::new(cli_bin)
            .args([
                "-pie",
                "--dynamic-linker",
                "/lib/ld-linux-aarch64.so.1",
                "--export-dynamic",
                scrt1.to_str().unwrap(),
                crti.to_str().unwrap(),
                crtbegin_s.to_str().unwrap(),
                main_o.to_str().unwrap(),
                "-L",
                dir.to_str().unwrap(),
                "-L",
                libc_dir.to_str().unwrap(),
                "-lt5fn",
                "-lt5sym",
                "-lc",
                "-rpath",
                dir.to_str().unwrap(),
                crtend_s.to_str().unwrap(),
                crtn.to_str().unwrap(),
                "-o",
                exe.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(st3.status.success());

        let sym_relocs = readelf_strict(&["-r", "--dyn-syms", "-W"], &libsym_so).unwrap();
        assert!(!sym_relocs.contains("hidden_undef_weak_fn"));
        assert!(sym_relocs.contains("undef_weak_fn"));

        if !crate::common::require_fhs_dynamic_loader(test_name) {
            return;
        }
        assert_eq!(crate::common::exec_output(&exe).status.code(), Some(42));
    }

    /// TRAP 6 Live: `--icf=all` folds `fn_a` and `fn_b` (both with FDEs and RAII destructors)
    /// into the same output VMA (`&fn_a == &fn_b`), `.eh_frame_hdr` stays strictly ascending
    /// with 0 duplicate PCs, `readelf --debug-dump=frames` reports 0 warnings, and C++ exceptions
    /// unwind cleanly through both `fn_a` and `fn_b` on ARM64!
    #[test]
    fn test_live_trap6_icf_all_folded_cxx_unwind_and_eh_frame_hdr() {
        let test_name = "test_live_trap6_icf_all_folded_cxx_unwind_and_eh_frame_hdr";
        if !crate::common::require_host_tools(test_name, &["g++", "readelf"]) {
            return;
        }
        let dir = test_dir("live_trap6_icf_unwind");
        let cli_bin = env!("CARGO_BIN_EXE_gpucc-ld");

        let scrt1 = gxx_print_file("Scrt1.o");
        let crti = gxx_print_file("crti.o");
        let crtn = gxx_print_file("crtn.o");
        let crtbegin_s = gxx_print_file("crtbeginS.o");
        let crtend_s = gxx_print_file("crtendS.o");
        let libstdcxx_dir = gxx_print_file("libstdc++.so").parent().unwrap().to_path_buf();
        let libgcc_dir = gxx_print_file("libgcc_s.so.1").parent().unwrap().to_path_buf();
        let libgcc_a_dir = gxx_print_file("libgcc.a").parent().unwrap().to_path_buf();
        let libc_dir = gxx_print_file("libc.so").parent().unwrap().to_path_buf();

        for (fname, sym) in [("icf_a.cpp", "fn_a"), ("icf_b.cpp", "fn_b")] {
            fs::write(
                dir.join(fname),
                format!(
                    r#"
struct IcfGuard {{
    int* counter;
    ~IcfGuard() {{ *counter += 10; }}
}};
extern "C" void icf_leaf_throw(int v);
__attribute__((noinline))
int {sym}(int x, int* counter) {{
    IcfGuard g{{counter}};
    icf_leaf_throw(x);
    return x + 1;
}}
"#
                ),
            )
            .unwrap();
        }

        let main_cpp = dir.join("icf_main.cpp");
        fs::write(
            &main_cpp,
            r#"
#include <cstdint>
extern int fn_a(int x, int* counter);
extern int fn_b(int x, int* counter);

extern "C" __attribute__((noinline))
void icf_leaf_throw(int v) {
    if (v < 0) throw (-v);
}

int main() {
    if (reinterpret_cast<uintptr_t>(&fn_a) != reinterpret_cast<uintptr_t>(&fn_b)) {
        return 11;
    }
    int counter = 0;
    int caught = 0;
    try { (void)fn_a(-11, &counter); return 12; } catch (int e) { caught += e; }
    try { (void)fn_b(-11, &counter); return 13; } catch (int e) { caught += e; }
    return counter + caught; // 20 + 22 = 42
}
"#,
        )
        .unwrap();

        let cxx_flags = [
            "-O2",
            "-fPIC",
            "-ffunction-sections",
            "-fdata-sections",
            "-fno-stack-protector",
        ];
        let (a_o, b_o, main_o) = (dir.join("icf_a.o"), dir.join("icf_b.o"), dir.join("icf_main.o"));
        compile_with("g++", &cxx_flags, &dir.join("icf_a.cpp"), &a_o);
        compile_with("g++", &cxx_flags, &dir.join("icf_b.cpp"), &b_o);
        compile_with("g++", &cxx_flags, &main_cpp, &main_o);

        let exe = dir.join("icf_eh_pie");
        let st = Command::new(cli_bin)
            .args([
                "-pie",
                "--dynamic-linker",
                "/lib/ld-linux-aarch64.so.1",
                "--eh-frame-hdr",
                "--gc-sections",
                "--icf=all",
                scrt1.to_str().unwrap(),
                crti.to_str().unwrap(),
                crtbegin_s.to_str().unwrap(),
                a_o.to_str().unwrap(),
                b_o.to_str().unwrap(),
                main_o.to_str().unwrap(),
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
                exe.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(st.status.success());

        let _ = readelf_strict(&["--debug-dump=frames", "-W"], &exe).unwrap();
        let bytes = fs::read(&exe).unwrap();
        let secs = parse_secs(&bytes);
        let hdr = &secs[".eh_frame_hdr"];
        let parsed_hdr =
            EhFrameHdr::parse(&bytes[hdr.foff..hdr.foff + hdr.size], hdr.vma).unwrap();
        for w in parsed_hdr.entries.windows(2) {
            assert!(w[0].initial_pc < w[1].initial_pc);
        }

        if !crate::common::require_fhs_dynamic_loader(test_name) {
            return;
        }
        assert_eq!(crate::common::exec_output(&exe).status.code(), Some(42));
    }
}
