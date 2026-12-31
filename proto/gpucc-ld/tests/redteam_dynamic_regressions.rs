//! Red-Team Audit Regression Suite for the dynamic ELF64 linker (`track/ld-dynamic`), one section
//! per defect. Cross-architecture tests build `EM_X86_64` / `EM_AARCH64` objects in memory and
//! inspect the linked bytes; the `aarch64_live` module compiles real C / assembly with `gcc`,
//! links it with `gpucc-ld`, and EXECUTES the result on ARM64 Linux.
//!
//! - `[CRITICAL-1]` Non-PIC (`-fno-pie -fno-pic`) references to DSO data (`shared_global`, `stdout`,
//!   `environ`) get `.bss` `R_*_COPY` slots (never a PLT stub); impossible cases are diagnosed.
//! - `[CRITICAL-2]` Cascading AArch64 veneers iterate layout to a true fixed point.
//! - `[HIGH-1]` Address-taken external functions get a canonical PLT (`.dynsym` `st_value`), so
//!   `&fn` in the executable `==` `&fn` in the `.so`; call-only imports keep `st_value == 0`.
//! - `[HIGH-2]` Dynamic relocations in read-only sections are rejected under `-pie` / `-shared`.
//! - `[HIGH-3]` `-shared --icf`: callers of distinct preemptible symbols never fold.
//! - `[MEDIUM-1]` A `.text` section larger than the branch range gets a pre-section veneer island.
//! - `[MEDIUM-2]` `PT_GNU_RELRO` ends on a max-page boundary (64 KiB AArch64, 4 KiB x86-64).
//! - `[LOW-1]` `-z now` / `LinkerConfig::bind_now`: `DT_BIND_NOW`, `DF_BIND_NOW`, `DF_1_NOW`.

mod common;

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use gpucc_ld::elf::*;
use gpucc_ld::{
    gnu_hash, link_raw_inputs, IcfMode, LinkError, LinkerConfig, OutputKind, RawInput,
};

// ============================================================
// Minimal In-Memory ELF64 `ET_REL` Builder (Multi-Arch: X86_64 & AArch64)
// ============================================================
struct TestSec {
    name: String,
    sh_type: u32,
    sh_flags: u64,
    align: u64,
    entsize: u64,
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
        entsize: u64,
        data: Vec<u8>,
    ) -> u16 {
        let idx = (self.sections.len() + 1) as u16;
        self.sections.push(TestSec {
            name: name.to_string(),
            sh_type,
            sh_flags,
            align,
            entsize,
            data,
        });
        idx
    }

    fn add_symbol(
        &mut self,
        name: &str,
        bind: u8,
        st_type: u8,
        shndx: u16,
        value: u64,
        size: u64,
    ) -> u32 {
        self.add_symbol_vis(name, bind, st_type, STV_DEFAULT, shndx, value, size)
    }

    #[allow(clippy::too_many_arguments)]
    fn add_symbol_vis(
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

        let mut strtab = vec![0u8];
        let mut push_str = |s: &str| -> u32 {
            if s.is_empty() {
                return 0;
            }
            let off = strtab.len() as u32;
            strtab.extend_from_slice(s.as_bytes());
            strtab.push(0);
            off
        };

        let first_global = 1 + self.symbols.iter().filter(|s| s.bind == STB_LOCAL).count() as u32;
        let mut symtab = vec![0u8; ELF64_SYM_SIZE];
        for sym in &self.symbols {
            let st_name = push_str(&sym.name);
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
        let mut push_shstr = |s: &str| -> u32 {
            if s.is_empty() {
                return 0;
            }
            let off = shstrtab.len() as u32;
            shstrtab.extend_from_slice(s.as_bytes());
            shstrtab.push(0);
            off
        };

        let mut buf = vec![0u8; ELF64_EHDR_SIZE];
        let mut shdrs: Vec<[u8; ELF64_SHDR_SIZE]> = vec![[0u8; ELF64_SHDR_SIZE]];

        for sec in &self.sections {
            let nm = push_shstr(&sec.name);
            while (buf.len() as u64) % sec.align.max(1) != 0 {
                buf.push(0);
            }
            let off = buf.len() as u64;
            let sz = sec.data.len() as u64;
            if sec.sh_type != SHT_NOBITS {
                buf.extend_from_slice(&sec.data);
            }
            let mut sh = [0u8; ELF64_SHDR_SIZE];
            write_u32_le(&mut sh, 0, nm);
            write_u32_le(&mut sh, 4, sec.sh_type);
            write_u64_le(&mut sh, 8, sec.sh_flags);
            write_u64_le(&mut sh, 24, off);
            write_u64_le(&mut sh, 32, sz);
            write_u64_le(&mut sh, 48, sec.align.max(1));
            write_u64_le(&mut sh, 56, sec.entsize);
            shdrs.push(sh);
        }

        for (target_shndx, rbytes) in &rela_secs {
            let nm = push_shstr(".rela.sec");
            while buf.len() % 8 != 0 {
                buf.push(0);
            }
            let off = buf.len() as u64;
            buf.extend_from_slice(rbytes);
            let mut sh = [0u8; ELF64_SHDR_SIZE];
            write_u32_le(&mut sh, 0, nm);
            write_u32_le(&mut sh, 4, SHT_RELA);
            write_u64_le(&mut sh, 8, SHF_INFO_LINK);
            write_u64_le(&mut sh, 24, off);
            write_u64_le(&mut sh, 32, rbytes.len() as u64);
            write_u32_le(&mut sh, 40, symtab_shndx);
            write_u32_le(&mut sh, 44, *target_shndx);
            write_u64_le(&mut sh, 48, 8);
            write_u64_le(&mut sh, 56, ELF64_RELA_SIZE as u64);
            shdrs.push(sh);
        }

        let sym_nm = push_shstr(".symtab");
        while buf.len() % 8 != 0 {
            buf.push(0);
        }
        let sym_off = buf.len() as u64;
        buf.extend_from_slice(&symtab);
        let mut sym_sh = [0u8; ELF64_SHDR_SIZE];
        write_u32_le(&mut sym_sh, 0, sym_nm);
        write_u32_le(&mut sym_sh, 4, SHT_SYMTAB);
        write_u64_le(&mut sym_sh, 24, sym_off);
        write_u64_le(&mut sym_sh, 32, symtab.len() as u64);
        write_u32_le(&mut sym_sh, 40, strtab_shndx);
        write_u32_le(&mut sym_sh, 44, first_global);
        write_u64_le(&mut sym_sh, 48, 8);
        write_u64_le(&mut sym_sh, 56, ELF64_SYM_SIZE as u64);
        shdrs.push(sym_sh);

        let str_nm = push_shstr(".strtab");
        let str_off = buf.len() as u64;
        buf.extend_from_slice(&strtab);
        let mut str_sh = [0u8; ELF64_SHDR_SIZE];
        write_u32_le(&mut str_sh, 0, str_nm);
        write_u32_le(&mut str_sh, 4, SHT_STRTAB);
        write_u64_le(&mut str_sh, 24, str_off);
        write_u64_le(&mut str_sh, 32, strtab.len() as u64);
        write_u64_le(&mut str_sh, 48, 1);
        shdrs.push(str_sh);

        let shstr_nm = push_shstr(".shstrtab");
        let shstr_off = buf.len() as u64;
        buf.extend_from_slice(&shstrtab);
        let mut shstr_sh = [0u8; ELF64_SHDR_SIZE];
        write_u32_le(&mut shstr_sh, 0, shstr_nm);
        write_u32_le(&mut shstr_sh, 4, SHT_STRTAB);
        write_u64_le(&mut shstr_sh, 24, shstr_off);
        write_u64_le(&mut shstr_sh, 32, shstrtab.len() as u64);
        write_u64_le(&mut shstr_sh, 48, 1);
        shdrs.push(shstr_sh);

        while buf.len() % 8 != 0 {
            buf.push(0);
        }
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

// ============================================================
// Output ELF64 Inspection Helpers
// ============================================================
#[derive(Debug, Clone)]
struct OutSec {
    idx: u16,
    vma: u64,
    foff: usize,
    size: usize,
}

fn parse_secs(out: &[u8]) -> HashMap<String, OutSec> {
    let shoff = read_u64_le(out, 40).unwrap() as usize;
    let shnum = read_u16_le(out, 60).unwrap() as usize;
    let shstrndx = read_u16_le(out, 62).unwrap() as usize;
    let shstr_off = read_u64_le(out, shoff + shstrndx * ELF64_SHDR_SIZE + 24).unwrap() as usize;
    let shstr_sz = read_u64_le(out, shoff + shstrndx * ELF64_SHDR_SIZE + 32).unwrap() as usize;
    let shstrtab = &out[shstr_off..shstr_off + shstr_sz];

    let mut map = HashMap::new();
    for i in 1..shnum {
        let off = shoff + i * ELF64_SHDR_SIZE;
        let name = read_cstr(shstrtab, read_u32_le(out, off).unwrap() as usize)
            .unwrap()
            .to_string();
        map.insert(
            name,
            OutSec {
                idx: i as u16,
                vma: read_u64_le(out, off + 16).unwrap(),
                foff: read_u64_le(out, off + 24).unwrap() as usize,
                size: read_u64_le(out, off + 32).unwrap() as usize,
            },
        );
    }
    map
}

#[derive(Debug, Clone)]
struct OutPhdr {
    p_type: u32,
    vaddr: u64,
    memsz: u64,
}

fn parse_phdrs(out: &[u8]) -> Vec<OutPhdr> {
    let phoff = read_u64_le(out, 32).unwrap() as usize;
    let phnum = read_u16_le(out, 56).unwrap() as usize;
    (0..phnum)
        .map(|i| {
            let off = phoff + i * ELF64_PHDR_SIZE;
            OutPhdr {
                p_type: read_u32_le(out, off).unwrap(),
                vaddr: read_u64_le(out, off + 16).unwrap(),
                memsz: read_u64_le(out, off + 40).unwrap(),
            }
        })
        .collect()
}

/// `(vaddr, vaddr + memsz)` of the single `PT_GNU_RELRO` program header.
fn relro_bounds(out: &[u8]) -> (u64, u64) {
    let relros: Vec<OutPhdr> = parse_phdrs(out)
        .into_iter()
        .filter(|p| p.p_type == PT_GNU_RELRO)
        .collect();
    assert_eq!(relros.len(), 1, "expected exactly one PT_GNU_RELRO");
    (relros[0].vaddr, relros[0].vaddr + relros[0].memsz)
}

#[derive(Debug, Clone)]
struct OutDynSym {
    name: String,
    value: u64,
    size: u64,
    bind: u8,
    st_type: u8,
    shndx: u16,
}

/// All `.dynsym` entries, index-aligned with the ELF table (entry 0 is `STN_UNDEF`).
fn parse_dynsyms(out: &[u8]) -> Vec<OutDynSym> {
    let secs = parse_secs(out);
    let dynsym = &secs[".dynsym"];
    let dynstr = &secs[".dynstr"];
    let strtab = &out[dynstr.foff..dynstr.foff + dynstr.size];
    (0..dynsym.size / ELF64_SYM_SIZE)
        .map(|i| {
            let off = dynsym.foff + i * ELF64_SYM_SIZE;
            OutDynSym {
                name: read_cstr(strtab, read_u32_le(out, off).unwrap() as usize)
                    .unwrap()
                    .to_string(),
                bind: out[off + 4] >> 4,
                st_type: out[off + 4] & 0xf,
                shndx: read_u16_le(out, off + 6).unwrap(),
                value: read_u64_le(out, off + 8).unwrap(),
                size: read_u64_le(out, off + 16).unwrap(),
            }
        })
        .collect()
}

fn dynsym_named(out: &[u8], name: &str) -> (usize, OutDynSym) {
    let syms = parse_dynsyms(out);
    let hits: Vec<usize> = (0..syms.len()).filter(|&i| syms[i].name == name).collect();
    assert_eq!(hits.len(), 1, "expected exactly one .dynsym entry named {name}");
    (hits[0], syms[hits[0]].clone())
}

#[derive(Debug, Clone)]
struct OutRela {
    offset: u64,
    r_type: u32,
    sym: usize,
    addend: i64,
}

/// Entries of the named `SHT_RELA` output section (empty if the section does not exist).
fn parse_relas(out: &[u8], sec_name: &str) -> Vec<OutRela> {
    let secs = parse_secs(out);
    let Some(sec) = secs.get(sec_name) else {
        return Vec::new();
    };
    (0..sec.size / ELF64_RELA_SIZE)
        .map(|i| {
            let off = sec.foff + i * ELF64_RELA_SIZE;
            let info = read_u64_le(out, off + 8).unwrap();
            OutRela {
                offset: read_u64_le(out, off).unwrap(),
                r_type: info as u32,
                sym: (info >> 32) as usize,
                addend: read_i64_le(out, off + 16).unwrap(),
            }
        })
        .collect()
}

/// Every `(d_tag, d_val)` of `.dynamic` up to (excluding) `DT_NULL`.
fn parse_dynamic(out: &[u8]) -> Vec<(u64, u64)> {
    let secs = parse_secs(out);
    let dynamic = &secs[".dynamic"];
    let mut tags = Vec::new();
    for i in 0..dynamic.size / ELF64_DYN_SIZE {
        let off = dynamic.foff + i * ELF64_DYN_SIZE;
        let tag = read_u64_le(out, off).unwrap();
        if tag == DT_NULL {
            break;
        }
        tags.push((tag, read_u64_le(out, off + 8).unwrap()));
    }
    tags
}

fn dyn_tag_values(out: &[u8], tag: u64) -> Vec<u64> {
    parse_dynamic(out)
        .into_iter()
        .filter(|&(t, _)| t == tag)
        .map(|(_, v)| v)
        .collect()
}

/// Look `name` up exactly the way `ld.so` does: `.gnu.hash` Bloom filter, bucket, hash chain.
/// Returns the `.dynsym` index, or `None` if the symbol is not reachable through the hash table.
fn gnu_hash_lookup(out: &[u8], name: &str) -> Option<usize> {
    let secs = parse_secs(out);
    let gh = &secs[".gnu.hash"];
    let syms = parse_dynsyms(out);
    let nbuckets = read_u32_le(out, gh.foff).unwrap() as usize;
    let symoffset = read_u32_le(out, gh.foff + 4).unwrap() as usize;
    let bloom_size = read_u32_le(out, gh.foff + 8).unwrap() as usize;
    let bloom_shift = read_u32_le(out, gh.foff + 12).unwrap();
    let bloom_off = gh.foff + 16;
    let buckets_off = bloom_off + bloom_size * 8;
    let chains_off = buckets_off + nbuckets * 4;

    let h = gnu_hash(name.as_bytes());
    let word = read_u64_le(out, bloom_off + ((h as usize / 64) % bloom_size) * 8).unwrap();
    let mask = (1u64 << (h % 64)) | (1u64 << ((h >> bloom_shift) % 64));
    if word & mask != mask {
        return None;
    }
    let mut idx = read_u32_le(out, buckets_off + (h as usize % nbuckets) * 4).unwrap() as usize;
    if idx < symoffset {
        return None;
    }
    loop {
        let chain = read_u32_le(out, chains_off + (idx - symoffset) * 4).unwrap();
        if (chain | 1) == (h | 1) && syms[idx].name == name {
            return Some(idx);
        }
        if chain & 1 != 0 {
            return None;
        }
        idx += 1;
    }
}

fn raw(name: &str, bytes: &[u8]) -> RawInput {
    RawInput {
        name: name.to_string(),
        bytes: bytes.to_vec(),
    }
}

/// Scratch directory reused across runs (every file a test reads is rewritten by that test first).
fn test_dir(sub: &str) -> PathBuf {
    let dir = PathBuf::from("/tmp/gpucc-ld-redteam-dyn-test").join(sub);
    fs::create_dir_all(&dir).expect("create /tmp/gpucc-ld-redteam-dyn-test subdir");
    dir
}

const AX: u64 = SHF_ALLOC | SHF_EXECINSTR;
const WA: u64 = SHF_ALLOC | SHF_WRITE;

/// `libx86dso.so` (`EM_X86_64`, `-shared`) exporting:
/// - `shared_global` (`STT_OBJECT`, 4 bytes, value 41) and its weak alias `shared_global_alias`,
/// - `zero_sized_obj` (`STT_OBJECT`, size 0),
/// - `ext_fn` / `other_fn` (`STT_FUNC`).
fn build_x86_64_dso() -> Vec<u8> {
    let mut b = ObjBuilder::new(EM_X86_64);
    let s_text = b.add_section(
        ".text",
        SHT_PROGBITS,
        AX,
        16,
        0,
        vec![
            0x8d, 0x47, 0x01, 0xc3, // ext_fn:   lea 1(%rdi), %eax; ret
            0x8d, 0x47, 0x02, 0xc3, // other_fn: lea 2(%rdi), %eax; ret
        ],
    );
    let mut data = 41u32.to_le_bytes().to_vec();
    data.extend_from_slice(&[0u8; 12]);
    let s_data = b.add_section(".data", SHT_PROGBITS, WA, 8, 0, data);
    b.add_symbol("ext_fn", STB_GLOBAL, STT_FUNC, s_text, 0, 4);
    b.add_symbol("other_fn", STB_GLOBAL, STT_FUNC, s_text, 4, 4);
    b.add_symbol("shared_global", STB_GLOBAL, STT_OBJECT, s_data, 0, 4);
    b.add_symbol("shared_global_alias", STB_WEAK, STT_OBJECT, s_data, 0, 4);
    b.add_symbol("zero_sized_obj", STB_GLOBAL, STT_OBJECT, s_data, 8, 0);
    link_raw_inputs(
        &[raw("x86dso.o", &b.finish())],
        &LinkerConfig {
            output_kind: OutputKind::SharedLib,
            soname: Some("libx86dso.so".to_string()),
            ..LinkerConfig::default()
        },
    )
    .expect("link libx86dso.so")
    .bytes
}

fn expect_err(res: Result<gpucc_ld::LinkOutput, LinkError>, what: &str) -> LinkError {
    match res {
        Ok(_) => panic!("{what}: expected a LinkError, but the link succeeded"),
        Err(e) => e,
    }
}

// ============================================================
// [CRITICAL-1] Non-PIC external DSO data: `R_X86_64_COPY`, never a PLT stub
// ============================================================
#[test]
fn test_critical1_x86_64_non_pic_dso_object_gets_copy_reloc_not_plt() {
    let dso = build_x86_64_dso();

    // `_start`:
    //   [0..6]   8b 1d disp32      mov shared_global(%rip), %ebx   (R_X86_64_PC32, addend -4)
    //   [6..13]  8b 04 25 abs32    mov shared_global, %eax         (R_X86_64_32S,  addend 0)
    //   [13]     c3                ret
    let build_exe_obj = |sym_name: &str, first_r_type: u32| {
        let mut b = ObjBuilder::new(EM_X86_64);
        let mut code = vec![0x8b, 0x1d, 0, 0, 0, 0];
        code.extend_from_slice(&[0x8b, 0x04, 0x25, 0, 0, 0, 0]);
        code.push(0xc3);
        let s_text = b.add_section(".text", SHT_PROGBITS, AX, 16, 0, code);
        b.add_symbol("_start", STB_GLOBAL, STT_FUNC, s_text, 0, 14);
        let sym = b.add_symbol(sym_name, STB_GLOBAL, STT_NOTYPE, SHN_UNDEF, 0, 0);
        b.add_rela(s_text, 2, sym, first_r_type, -4);
        b.add_rela(s_text, 9, sym, R_X86_64_32S, 0);
        b.finish()
    };
    let exe_obj = build_exe_obj("shared_global", R_X86_64_PC32);

    // Inputs include a `.so`, so the default `StaticExec` auto-promotes to non-PIC `DynamicExec`.
    let linked = link_raw_inputs(
        &[raw("app.o", &exe_obj), raw("libx86dso.so", &dso)],
        &LinkerConfig::default(),
    )
    .expect("link non-PIC x86-64 executable reading a DSO global");
    let out = &linked.bytes;
    assert_eq!(read_u16_le(out, 16).unwrap(), ET_EXEC);

    // No PLT stub and no JUMP_SLOT may ever be synthesized for an `STT_OBJECT`.
    let secs = parse_secs(out);
    assert_eq!(linked.stats.plt_entries, 0, "STT_OBJECT must not get a PLT stub");
    assert!(!secs.contains_key(".plt") && !secs.contains_key(".rela.plt"));

    // `.dynsym`: `shared_global` is DEFINED by the executable, in `.bss`, with the DSO's size.
    let bss = &secs[".bss"];
    let (sym_idx, sym) = dynsym_named(out, "shared_global");
    assert_eq!(sym.st_type, STT_OBJECT);
    assert_eq!(sym.bind, STB_GLOBAL);
    assert_eq!(sym.size, 4);
    assert_eq!(sym.shndx, bss.idx, "COPY slot must live in .bss");
    assert!(sym.value >= bss.vma && sym.value + 4 <= bss.vma + bss.size as u64);
    assert_eq!(sym.value % 4, 0, "COPY slot must be aligned for a 4-byte object");

    // Exactly one `R_X86_64_COPY`, at the slot, naming `shared_global`.
    let copies: Vec<OutRela> = parse_relas(out, ".rela.dyn")
        .into_iter()
        .filter(|r| r.r_type == R_X86_64_COPY)
        .collect();
    assert_eq!(copies.len(), 1, "expected exactly one R_X86_64_COPY");
    assert_eq!(copies[0].offset, sym.value);
    assert_eq!(copies[0].sym, sym_idx);
    assert_eq!(copies[0].addend, 0);

    // `ld.so` must be able to find the executable's definition (and the alias the DSO may use
    // internally), so both sit in `.gnu.hash` and resolve to the same slot.
    assert_eq!(gnu_hash_lookup(out, "shared_global"), Some(sym_idx));
    let (alias_idx, alias) = dynsym_named(out, "shared_global_alias");
    assert_eq!(alias.value, sym.value, "alias must share the COPY slot");
    assert_eq!((alias.shndx, alias.bind, alias.size), (bss.idx, STB_WEAK, 4));
    assert_eq!(gnu_hash_lookup(out, "shared_global_alias"), Some(alias_idx));

    // Both direct relocations resolve to the `.bss` slot (the old linker pointed them at PLT bytes).
    let text = &secs[".text"];
    let disp = read_u32_le(out, text.foff + 2).unwrap() as i32;
    assert_eq!((text.vma as i64 + 6 + disp as i64) as u64, sym.value);
    assert_eq!(read_u32_le(out, text.foff + 9).unwrap() as u64, sym.value);

    if !common::require_host_tools("test_critical1_x86_64_non_pic_dso_object_gets_copy_reloc_not_plt", &["readelf"]) {
        return;
    }
    // `readelf` agrees and reports no warnings about the dynamic tables.
    let dir = test_dir("x86_64_copy");
    let exe_path = dir.join("app_copy");
    fs::write(&exe_path, out).unwrap();
    let re = Command::new("readelf")
        .args(["-r", "--dyn-syms", "-W"])
        .arg(&exe_path)
        .output()
        .expect("run readelf");
    assert!(re.status.success() && re.stderr.is_empty());
    let re_txt = String::from_utf8_lossy(&re.stdout);
    assert!(re_txt
        .lines()
        .any(|l| l.contains("R_X86_64_COPY") && l.contains("shared_global")));
    assert!(!re_txt.contains("R_X86_64_JUMP_SLO"));

    // A size-0 object cannot be COPY-relocated: diagnose instead of resolving to VMA 0.
    let err = expect_err(
        link_raw_inputs(
            &[
                raw("app.o", &build_exe_obj("zero_sized_obj", R_X86_64_PC32)),
                raw("libx86dso.so", &dso),
            ],
            &LinkerConfig::default(),
        ),
        "size-0 COPY",
    );
    assert!(
        matches!(&err, LinkError::NonPicSharedRef { symbol, .. } if symbol == "zero_sized_obj"),
        "got {err:?}"
    );
    assert!(err.to_string().contains("recompile with -fPIC"), "{err}");

    // `-pie` / `-shared`: a direct data reference is an error telling the user to use -fPIC.
    for kind in [OutputKind::PieExec, OutputKind::SharedLib] {
        let err = expect_err(
            link_raw_inputs(
                &[raw("app.o", &exe_obj), raw("libx86dso.so", &dso)],
                &LinkerConfig {
                    output_kind: kind,
                    ..LinkerConfig::default()
                },
            ),
            "direct data reference in PIC output",
        );
        assert!(
            matches!(&err, LinkError::NonPicSharedRef { symbol, .. } if symbol == "shared_global"),
            "{kind:?}: got {err:?}"
        );
        assert!(err.to_string().contains("recompile with -fPIC"), "{err}");
    }

    // An explicit call relocation (`R_X86_64_PLT32`) against data is rejected, not PLT-redirected.
    let err = expect_err(
        link_raw_inputs(
            &[
                raw("app.o", &build_exe_obj("shared_global", R_X86_64_PLT32)),
                raw("libx86dso.so", &dso),
            ],
            &LinkerConfig::default(),
        ),
        "PLT32 against STT_OBJECT",
    );
    assert!(matches!(err, LinkError::NonPicSharedRef { .. }), "got {err:?}");
}

// ============================================================
// [HIGH-1] Canonical PLT `.dynsym` `st_value` for address-taken external functions
// ============================================================
#[test]
fn test_high1_x86_64_canonical_plt_st_value_for_address_taken_function() {
    let dso = build_x86_64_dso();

    // `_start`:
    //   [0..5]   b8 imm32     mov $ext_fn, %eax    (R_X86_64_32: address taken, NEVER called)
    //   [5..10]  e8 rel32     call other_fn        (R_X86_64_PLT32: call-only import)
    //   [10]     c3           ret
    let mut b = ObjBuilder::new(EM_X86_64);
    let s_text = b.add_section(
        ".text",
        SHT_PROGBITS,
        AX,
        16,
        0,
        vec![0xb8, 0, 0, 0, 0, 0xe8, 0, 0, 0, 0, 0xc3],
    );
    let s_rodata = b.add_section(".rodata", SHT_PROGBITS, SHF_ALLOC, 8, 0, vec![0u8; 8]);
    let s_data = b.add_section(".data", SHT_PROGBITS, WA, 8, 0, vec![0u8; 8]);
    b.add_symbol("_start", STB_GLOBAL, STT_FUNC, s_text, 0, 11);
    let sym_ext = b.add_symbol("ext_fn", STB_GLOBAL, STT_NOTYPE, SHN_UNDEF, 0, 0);
    let sym_other = b.add_symbol("other_fn", STB_GLOBAL, STT_NOTYPE, SHN_UNDEF, 0, 0);
    b.add_rela(s_text, 1, sym_ext, R_X86_64_32, 0);
    b.add_rela(s_text, 6, sym_other, R_X86_64_PLT32, -4);
    b.add_rela(s_rodata, 0, sym_ext, R_X86_64_64, 0); // const fn-pointer table
    b.add_rela(s_data, 0, sym_ext, R_X86_64_64, 0); // mutable fn-pointer table
    let exe_obj = b.finish();

    let linked = link_raw_inputs(
        &[raw("app.o", &exe_obj), raw("libx86dso.so", &dso)],
        &LinkerConfig::default(),
    )
    .expect("link non-PIC x86-64 executable taking &ext_fn");
    let out = &linked.bytes;
    let secs = parse_secs(out);
    assert_eq!(linked.stats.plt_entries, 2, "ext_fn (canonical) + other_fn");

    let (ext_idx, ext) = dynsym_named(out, "ext_fn");
    let (other_idx, other) = dynsym_named(out, "other_fn");
    let plt = &secs[".plt"];
    let rela_plt = parse_relas(out, ".rela.plt");
    assert!(rela_plt.iter().all(|r| r.r_type == R_X86_64_JUMP_SLOT));
    let ext_plt_idx = rela_plt.iter().position(|r| r.sym == ext_idx).unwrap() as u64;
    assert!(rela_plt.iter().any(|r| r.sym == other_idx));
    let ext_plt_slot = plt.vma + 16 + 16 * ext_plt_idx; // PLT0 is 16 bytes on x86-64

    // Canonical PLT: `SHN_UNDEF`, `STT_FUNC`, `st_value = PLT slot`, reachable via `.gnu.hash`.
    assert_eq!((ext.shndx, ext.st_type), (SHN_UNDEF, STT_FUNC));
    assert_eq!(ext.value, ext_plt_slot, "canonical PLT st_value");
    assert_eq!(gnu_hash_lookup(out, "ext_fn"), Some(ext_idx));

    // Call-only import: `st_value` stays 0 and it is NOT a hash-table candidate.
    assert_eq!((other.shndx, other.value), (SHN_UNDEF, 0));
    assert_eq!(gnu_hash_lookup(out, "other_fn"), None);

    // Every statically resolved `&ext_fn` in the executable is the canonical PLT address.
    let text = &secs[".text"];
    assert_eq!(read_u32_le(out, text.foff + 1).unwrap() as u64, ext_plt_slot);
    let rodata = &secs[".rodata"];
    assert_eq!(read_u64_le(out, rodata.foff).unwrap(), ext_plt_slot);

    // `.rodata` gets no dynamic relocation; the writable table gets `R_X86_64_64` against `ext_fn`
    // (which `ld.so` resolves to the same canonical address).
    let rela_dyn = parse_relas(out, ".rela.dyn");
    assert!(rela_dyn.iter().all(|r| r.offset != rodata.vma));
    let data = &secs[".data"];
    assert!(rela_dyn
        .iter()
        .any(|r| r.offset == data.vma && r.r_type == R_X86_64_64 && r.sym == ext_idx));

    // `-pie`: a PLT import NEVER gets a non-zero `st_value` (gABI), even via `PC32` in code.
    let mut bp = ObjBuilder::new(EM_X86_64);
    let s_ptext = bp.add_section(".text", SHT_PROGBITS, AX, 16, 0, vec![0xe8, 0, 0, 0, 0, 0xc3]);
    bp.add_symbol("_start", STB_GLOBAL, STT_FUNC, s_ptext, 0, 6);
    let sym_pext = bp.add_symbol("ext_fn", STB_GLOBAL, STT_NOTYPE, SHN_UNDEF, 0, 0);
    bp.add_rela(s_ptext, 1, sym_pext, R_X86_64_PC32, -4);
    let pie = link_raw_inputs(
        &[raw("pie.o", &bp.finish()), raw("libx86dso.so", &dso)],
        &LinkerConfig {
            output_kind: OutputKind::PieExec,
            ..LinkerConfig::default()
        },
    )
    .expect("link PIE calling ext_fn");
    assert_eq!(pie.stats.plt_entries, 1);
    let (_, pie_ext) = dynsym_named(&pie.bytes, "ext_fn");
    assert_eq!((pie_ext.shndx, pie_ext.value), (SHN_UNDEF, 0));
    assert_eq!(gnu_hash_lookup(&pie.bytes, "ext_fn"), None);

    // `-pie` taking the function's address without a GOT (read-only `PC32`): diagnosed.
    let mut be = ObjBuilder::new(EM_X86_64);
    let s_etext = be.add_section(".text", SHT_PROGBITS, AX, 16, 0, vec![0xc3]);
    let s_erodata = be.add_section(".rodata", SHT_PROGBITS, SHF_ALLOC, 4, 0, vec![0u8; 4]);
    be.add_symbol("_start", STB_GLOBAL, STT_FUNC, s_etext, 0, 1);
    let sym_eext = be.add_symbol("ext_fn", STB_GLOBAL, STT_NOTYPE, SHN_UNDEF, 0, 0);
    be.add_rela(s_erodata, 0, sym_eext, R_X86_64_PC32, 0);
    let err = expect_err(
        link_raw_inputs(
            &[raw("pie_bad.o", &be.finish()), raw("libx86dso.so", &dso)],
            &LinkerConfig {
                output_kind: OutputKind::PieExec,
                ..LinkerConfig::default()
            },
        ),
        "non-GOT &ext_fn in PIE",
    );
    assert!(
        matches!(&err, LinkError::NonPicSharedRef { symbol, .. } if symbol == "ext_fn"),
        "got {err:?}"
    );
}

// ============================================================
// [HIGH-2] Dynamic relocations in read-only sections are rejected
// ============================================================

/// One object whose `reloc_sec` holds an 8-byte absolute pointer (`abs64_ty`) to `target`:
/// - `Target::LocalData`: the local `.data` section symbol (`RELATIVE` in PIC outputs),
/// - `Target::OwnGlobal`: a default-visibility global the object defines (symbolic in `-shared`),
/// - `Target::Undefined` / `Target::WeakUndefined`: an unresolved (weak) reference.
#[derive(Clone, Copy)]
enum Target {
    LocalData,
    OwnGlobal,
    Undefined,
    WeakUndefined,
}

fn build_abs64_obj(
    e_machine: u16,
    reloc_sec: &str,
    reloc_sec_flags: u64,
    abs64_ty: u32,
    target: Target,
) -> Vec<u8> {
    let ret_insn: Vec<u8> = if e_machine == EM_X86_64 {
        vec![0xc3, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90]
    } else {
        vec![0xc0, 0x03, 0x5f, 0xd6, 0x1f, 0x20, 0x03, 0xd5] // ret; nop
    };
    let mut b = ObjBuilder::new(e_machine);
    let s_text = b.add_section(".text", SHT_PROGBITS, AX, 16, 0, ret_insn);
    let s_data = b.add_section(".data", SHT_PROGBITS, WA, 8, 0, vec![7u8; 8]);
    // `.text` doubles as the relocated section when `reloc_sec == ".text"`.
    let s_reloc = if reloc_sec == ".text" {
        s_text
    } else {
        b.add_section(reloc_sec, SHT_PROGBITS, reloc_sec_flags, 8, 0, vec![0u8; 8])
    };
    let sym_data_sec = b.add_symbol("", STB_LOCAL, STT_SECTION, s_data, 0, 0);
    b.add_symbol("_start", STB_GLOBAL, STT_FUNC, s_text, 0, 4);
    let sym_target = match target {
        Target::LocalData => sym_data_sec,
        Target::OwnGlobal => b.add_symbol("own_global", STB_GLOBAL, STT_OBJECT, s_data, 0, 8),
        Target::Undefined => {
            b.add_symbol("ext_undefined", STB_GLOBAL, STT_NOTYPE, SHN_UNDEF, 0, 0)
        }
        Target::WeakUndefined => {
            b.add_symbol("weak_undefined", STB_WEAK, STT_NOTYPE, SHN_UNDEF, 0, 0)
        }
    };
    b.add_rela(s_reloc, 0, sym_target, abs64_ty, 0);
    b.finish()
}

fn link_kind(obj: &[u8], kind: OutputKind) -> Result<gpucc_ld::LinkOutput, LinkError> {
    link_raw_inputs(
        &[raw("ro.o", obj)],
        &LinkerConfig {
            output_kind: kind,
            ..LinkerConfig::default()
        },
    )
}

fn assert_ro_dyn_reloc_err(err: &LinkError, want_section: &str, want_symbol: &str) {
    match err {
        LinkError::ReadOnlyDynReloc {
            object,
            section,
            symbol,
            ..
        } => {
            assert_eq!(object, "ro.o");
            assert_eq!(section, want_section);
            assert_eq!(symbol, want_symbol);
        }
        other => panic!("expected ReadOnlyDynReloc, got {other:?}"),
    }
    let msg = err.to_string();
    assert!(
        msg.contains("can't create dynamic relocation")
            && msg.contains("read-only section")
            && msg.contains("recompile with -fPIC"),
        "unhelpful diagnostic: {msg}"
    );
}

#[test]
fn test_high2_dynamic_relocs_in_read_only_sections_are_rejected() {
    for (e_machine, abs64_ty, relative_ty, sym_abs64_ty) in [
        (EM_X86_64, R_X86_64_64, R_X86_64_RELATIVE, R_X86_64_64),
        (EM_AARCH64, R_AARCH64_ABS64, R_AARCH64_RELATIVE, R_AARCH64_ABS64),
    ] {
        // 1. `RELATIVE` needed in `.rodata` (`const void *p = &local;` compiled without -fPIC).
        let ro_local = build_abs64_obj(e_machine, ".rodata", SHF_ALLOC, abs64_ty, Target::LocalData);
        for kind in [OutputKind::PieExec, OutputKind::SharedLib] {
            let err = expect_err(link_kind(&ro_local, kind), "RELATIVE in .rodata");
            // (The diagnostic names the section symbol the pointer refers to.)
            assert_ro_dyn_reloc_err(&err, ".rodata", ".data");
        }
        // Fixed-address executables resolve it statically: no dynamic relocation, no error.
        for kind in [OutputKind::StaticExec, OutputKind::DynamicExec] {
            let ok = link_kind(&ro_local, kind).expect("non-PIC executable links statically");
            let secs = parse_secs(&ok.bytes);
            assert_eq!(
                read_u64_le(&ok.bytes, secs[".rodata"].foff).unwrap(),
                secs[".data"].vma
            );
            assert!(parse_relas(&ok.bytes, ".rela.dyn").is_empty());
        }

        // 2. `RELATIVE` needed in executable `.text`.
        let text_local = build_abs64_obj(e_machine, ".text", AX, abs64_ty, Target::LocalData);
        for kind in [OutputKind::PieExec, OutputKind::SharedLib] {
            let err = expect_err(link_kind(&text_local, kind), "RELATIVE in .text");
            assert_ro_dyn_reloc_err(&err, ".text", ".data");
        }

        // 3. The same pointer in a writable section is fine and yields exactly one `RELATIVE`
        //    (`.data.rel.ro` is `PF_W` while `ld.so` relocates, then RELRO-protected).
        for sec_name in [".data.rel.ro", ".mydata"] {
            let rw_local = build_abs64_obj(e_machine, sec_name, WA, abs64_ty, Target::LocalData);
            for kind in [OutputKind::PieExec, OutputKind::SharedLib] {
                let ok = link_kind(&rw_local, kind).expect("writable RELATIVE links");
                let secs = parse_secs(&ok.bytes);
                let out_name = if sec_name == ".mydata" { ".data" } else { sec_name };
                let relas = parse_relas(&ok.bytes, ".rela.dyn");
                let hits: Vec<&OutRela> = relas
                    .iter()
                    .filter(|r| {
                        r.offset >= secs[out_name].vma
                            && r.offset < secs[out_name].vma + secs[out_name].size as u64
                    })
                    .collect();
                assert_eq!(hits.len(), 1, "{sec_name} {kind:?}");
                assert_eq!((hits[0].r_type, hits[0].sym), (relative_ty, 0));
            }
        }

        // 4. Symbolic `ABS64`/`64` needed in `.rodata` of a `-shared` library (own preemptible
        //    global, or an undefined import).
        for (target, sym_name) in [
            (Target::OwnGlobal, "own_global"),
            (Target::Undefined, "ext_undefined"),
        ] {
            let ro_sym = build_abs64_obj(e_machine, ".rodata", SHF_ALLOC, abs64_ty, target);
            let err = expect_err(
                link_kind(&ro_sym, OutputKind::SharedLib),
                "symbolic reloc in .rodata",
            );
            assert_ro_dyn_reloc_err(&err, ".rodata", sym_name);

            let rw_sym = build_abs64_obj(e_machine, ".mydata", WA, abs64_ty, target);
            let ok = link_kind(&rw_sym, OutputKind::SharedLib).expect("writable symbolic reloc");
            let (sym_idx, _) = dynsym_named(&ok.bytes, sym_name);
            assert!(parse_relas(&ok.bytes, ".rela.dyn")
                .iter()
                .any(|r| r.r_type == sym_abs64_ty && r.sym == sym_idx));
        }

        // 5. Weak undefined reference from `.rodata`: an error in PIC outputs, but a non-PIC
        //    `DynamicExec` binds it statically to 0 WITHOUT a dynamic relocation in `.rodata`.
        let ro_weak = build_abs64_obj(e_machine, ".rodata", SHF_ALLOC, abs64_ty, Target::WeakUndefined);
        let err = expect_err(link_kind(&ro_weak, OutputKind::PieExec), "weak ref in .rodata");
        assert_ro_dyn_reloc_err(&err, ".rodata", "weak_undefined");
        let ok = link_kind(&ro_weak, OutputKind::DynamicExec).expect("non-PIC weak ref links");
        let secs = parse_secs(&ok.bytes);
        assert_eq!(read_u64_le(&ok.bytes, secs[".rodata"].foff).unwrap(), 0);
        assert!(parse_relas(&ok.bytes, ".rela.dyn")
            .iter()
            .all(|r| r.offset != secs[".rodata"].vma));
    }
}

// ============================================================
// [HIGH-3] `-shared --icf`: callers of distinct preemptible symbols never fold
// ============================================================
#[test]
fn test_high3_shared_icf_keeps_callers_of_distinct_preemptible_symbols_apart() {
    // `impl_a` / `impl_b`: byte-identical leaf functions. `call_a` / `call_b`: byte-identical
    // callers whose only difference is WHICH symbol their `R_X86_64_PLT32` names.
    let build = |impl_vis: u8, with_start: bool| {
        let mut b = ObjBuilder::new(EM_X86_64);
        let leaf = vec![0xb8, 0x07, 0, 0, 0, 0xc3]; // mov $7, %eax; ret
        let caller = vec![0xe8, 0, 0, 0, 0, 0xc3]; // call <impl>; ret
        let s_impl_a = b.add_section(".text.impl_a", SHT_PROGBITS, AX, 16, 0, leaf.clone());
        let s_impl_b = b.add_section(".text.impl_b", SHT_PROGBITS, AX, 16, 0, leaf);
        let s_call_a = b.add_section(".text.call_a", SHT_PROGBITS, AX, 16, 0, caller.clone());
        let s_call_b = b.add_section(".text.call_b", SHT_PROGBITS, AX, 16, 0, caller);
        let sym_impl_a =
            b.add_symbol_vis("impl_a", STB_GLOBAL, STT_FUNC, impl_vis, s_impl_a, 0, 6);
        let sym_impl_b =
            b.add_symbol_vis("impl_b", STB_GLOBAL, STT_FUNC, impl_vis, s_impl_b, 0, 6);
        b.add_symbol("call_a", STB_GLOBAL, STT_FUNC, s_call_a, 0, 6);
        b.add_symbol("call_b", STB_GLOBAL, STT_FUNC, s_call_b, 0, 6);
        b.add_rela(s_call_a, 1, sym_impl_a, R_X86_64_PLT32, -4);
        b.add_rela(s_call_b, 1, sym_impl_b, R_X86_64_PLT32, -4);
        if with_start {
            let s_start = b.add_section(".text.start", SHT_PROGBITS, AX, 16, 0, vec![0xc3]);
            b.add_symbol("_start", STB_GLOBAL, STT_FUNC, s_start, 0, 1);
        }
        b.finish()
    };
    let link = |obj: &[u8], kind: OutputKind, icf: IcfMode| {
        link_raw_inputs(
            &[raw("icf.o", obj)],
            &LinkerConfig {
                output_kind: kind,
                icf,
                ..LinkerConfig::default()
            },
        )
        .expect("link ICF object")
    };

    for icf in [IcfMode::Safe, IcfMode::All] {
        // `-shared`, default visibility: `impl_a`/`impl_b` are interposable, so `call_a` and
        // `call_b` may bind to different functions at run time and must stay distinct. (The two
        // identical leaves themselves may share bytes: folding them changes no binding.)
        let so = link(&build(STV_DEFAULT, false), OutputKind::SharedLib, icf);
        let call_a = dynsym_named(&so.bytes, "call_a").1.value;
        let call_b = dynsym_named(&so.bytes, "call_b").1.value;
        assert_ne!(call_a, call_b, "{icf:?}: callers of distinct preemptible symbols folded");
        assert_eq!(so.stats.icf_folded_sections, 1, "{icf:?}: only the leaves fold");
        assert_eq!(
            dynsym_named(&so.bytes, "impl_a").1.value,
            dynsym_named(&so.bytes, "impl_b").1.value
        );
        // Each caller still reaches its OWN symbol through its own PLT stub / JUMP_SLOT.
        assert_eq!(so.stats.plt_entries, 2);
        let secs = parse_secs(&so.bytes);
        let text = &secs[".text"];
        let call_target = |caller_vma: u64| {
            let foff = text.foff + (caller_vma - text.vma) as usize;
            let rel = read_u32_le(&so.bytes, foff + 1).unwrap() as i32;
            (caller_vma as i64 + 5 + rel as i64) as u64
        };
        assert_ne!(call_target(call_a), call_target(call_b));

        // `-shared`, hidden visibility: not interposable, so folding the callers is still legal
        // and still happens (the fix must not disable ICF wholesale).
        let so_hidden = link(&build(STV_HIDDEN, false), OutputKind::SharedLib, icf);
        assert_eq!(so_hidden.stats.icf_folded_sections, 2, "{icf:?}: hidden impls");
        assert_eq!(
            dynsym_named(&so_hidden.bytes, "call_a").1.value,
            dynsym_named(&so_hidden.bytes, "call_b").1.value
        );

        // Executable: its own definitions are never preempted, so both pairs fold as before.
        let exe = link(&build(STV_DEFAULT, true), OutputKind::StaticExec, icf);
        assert_eq!(exe.stats.icf_folded_sections, 2, "{icf:?}: static executable");
    }
}

// ============================================================
// [MEDIUM-2] `PT_GNU_RELRO` ends on a max-page-size boundary
// ============================================================
#[test]
fn test_medium2_relro_end_is_max_page_aligned_per_arch() {
    for (e_machine, abs64_ty, max_page) in [
        (EM_AARCH64, R_AARCH64_ABS64, 0x1_0000u64),
        (EM_X86_64, R_X86_64_64, 0x1000u64),
    ] {
        // (a) RELRO prefix (`.init_array`, `.dynamic`) followed by mutable `.data`.
        let with_data = build_abs64_obj(e_machine, ".init_array", WA, abs64_ty, Target::LocalData);
        // (b) Nothing after the RELRO prefix: only `.dynamic` in the RW segment.
        let relro_only = {
            let mut b = ObjBuilder::new(e_machine);
            let code = if e_machine == EM_X86_64 {
                vec![0xc3]
            } else {
                vec![0xc0, 0x03, 0x5f, 0xd6]
            };
            let s_text = b.add_section(".text", SHT_PROGBITS, AX, 16, 0, code);
            b.add_symbol("lib_fn", STB_GLOBAL, STT_FUNC, s_text, 0, 1);
            b.finish()
        };

        for kind in [OutputKind::SharedLib, OutputKind::PieExec] {
            let out = link_kind(&with_data, kind).expect("link RELRO + .data").bytes;
            let secs = parse_secs(&out);
            let (relro_start, relro_end) = relro_bounds(&out);
            assert_eq!(
                relro_end % max_page,
                0,
                "{e_machine} {kind:?}: RELRO end {relro_end:#x} not {max_page:#x}-aligned"
            );
            // RELRO covers `.init_array` + `.dynamic`, and mutable `.data` starts exactly at
            // its end, so `mprotect(PROT_READ)` rounded to ANY page size <= max_page is exact.
            for name in [".init_array", ".dynamic"] {
                let s = &secs[name];
                assert!(s.vma >= relro_start && s.vma + s.size as u64 <= relro_end, "{name}");
            }
            assert_eq!(secs[".data"].vma, relro_end);
        }

        let out = link_kind(&relro_only, OutputKind::SharedLib)
            .expect("link RELRO-only library")
            .bytes;
        let (_, relro_end) = relro_bounds(&out);
        assert_eq!(relro_end % max_page, 0, "{e_machine}: RELRO-only end {relro_end:#x}");
        // The RW `PT_LOAD` is padded so the whole RELRO range is actually mapped.
        let rw_end = parse_phdrs(&out)
            .iter()
            .filter(|p| p.p_type == PT_LOAD)
            .map(|p| p.vaddr + p.memsz)
            .max()
            .unwrap();
        assert!(rw_end >= relro_end);
    }
}

// ============================================================
// [LOW-1] `-z now`: `DT_BIND_NOW`, `DF_BIND_NOW`, `DF_1_NOW`, `.got.plt` inside RELRO
// ============================================================

/// An x86-64 object calling `ext_fn@PLT`, so the output has `.plt` / `.got.plt`.
fn build_x86_64_plt_caller() -> Vec<u8> {
    let mut b = ObjBuilder::new(EM_X86_64);
    let s_text = b.add_section(".text", SHT_PROGBITS, AX, 16, 0, vec![0xe8, 0, 0, 0, 0, 0xc3]);
    let s_data = b.add_section(".data", SHT_PROGBITS, WA, 8, 0, vec![1u8; 8]);
    b.add_symbol("_start", STB_GLOBAL, STT_FUNC, s_text, 0, 6);
    b.add_symbol("app_data", STB_GLOBAL, STT_OBJECT, s_data, 0, 8);
    let sym_ext = b.add_symbol("ext_fn", STB_GLOBAL, STT_NOTYPE, SHN_UNDEF, 0, 0);
    b.add_rela(s_text, 1, sym_ext, R_X86_64_PLT32, -4);
    b.finish()
}

/// Checks the `.dynamic` tags and the `.got.plt` placement for `bind_now` on/off.
fn assert_bind_now_state(out: &[u8], want_now: bool, want_pie: bool, what: &str) {
    let flags = dyn_tag_values(out, DT_FLAGS);
    let flags_1 = dyn_tag_values(out, DT_FLAGS_1);
    assert!(flags.len() <= 1 && flags_1.len() <= 1, "{what}: duplicate DT_FLAGS/DT_FLAGS_1");
    let has_bind_now_tag = !dyn_tag_values(out, DT_BIND_NOW).is_empty();
    let df_bind_now = flags.first().is_some_and(|f| f & DF_BIND_NOW != 0);
    let df_1_now = flags_1.first().is_some_and(|f| f & DF_1_NOW != 0);
    let df_1_pie = flags_1.first().is_some_and(|f| f & DF_1_PIE != 0);
    assert_eq!(has_bind_now_tag, want_now, "{what}: DT_BIND_NOW");
    assert_eq!(df_bind_now, want_now, "{what}: DF_BIND_NOW in DT_FLAGS");
    assert_eq!(df_1_now, want_now, "{what}: DF_1_NOW in DT_FLAGS_1");
    assert_eq!(df_1_pie, want_pie, "{what}: DF_1_PIE must survive alongside DF_1_NOW");

    let secs = parse_secs(out);
    let got_plt = &secs[".got.plt"];
    let (relro_start, relro_end) = relro_bounds(out);
    let inside = got_plt.vma >= relro_start && got_plt.vma + got_plt.size as u64 <= relro_end;
    assert_eq!(inside, want_now, "{what}: .got.plt inside PT_GNU_RELRO");
    // Mutable `.data` is never write-protected.
    assert!(secs[".data"].vma >= relro_end, "{what}: .data must stay outside RELRO");
}

#[test]
fn test_low1_bind_now_config_emits_flags_and_moves_got_plt_into_relro() {
    let dso = build_x86_64_dso();
    let obj = build_x86_64_plt_caller();
    for (kind, want_pie) in [
        (OutputKind::PieExec, true),
        (OutputKind::SharedLib, false),
        (OutputKind::DynamicExec, false),
    ] {
        for bind_now in [false, true] {
            let out = link_raw_inputs(
                &[raw("app.o", &obj), raw("libx86dso.so", &dso)],
                &LinkerConfig {
                    output_kind: kind,
                    bind_now,
                    ..LinkerConfig::default()
                },
            )
            .expect("link with bind_now")
            .bytes;
            assert_bind_now_state(&out, bind_now, want_pie, &format!("{kind:?} bind_now={bind_now}"));
        }
    }
    assert!(!LinkerConfig::default().bind_now, "lazy binding is the default");
}

#[test]
fn test_low1_cli_parses_z_now_and_z_lazy() {
    let dir = test_dir("cli_z_now");
    let cli_bin = env!("CARGO_BIN_EXE_gpucc-ld");
    let dso_path = dir.join("libx86dso.so");
    let obj_path = dir.join("app.o");
    fs::write(&dso_path, build_x86_64_dso()).unwrap();
    fs::write(&obj_path, build_x86_64_plt_caller()).unwrap();

    let cases: [(&[&str], bool); 6] = [
        (&[], false),
        (&["-z", "now"], true),
        (&["-znow"], true),
        (&["-z", "lazy"], false),
        (&["-z", "now", "-z", "lazy"], false), // last one wins
        (&["-z", "relro", "-z", "noexecstack", "-zdefs"], false), // other keywords stay ignored
    ];
    for (i, (z_args, want_now)) in cases.iter().enumerate() {
        let out_path = dir.join(format!("app_pie_{i}"));
        let run = Command::new(cli_bin)
            .arg("-pie")
            .args(*z_args)
            .arg(&obj_path)
            .arg(&dso_path)
            .arg("-o")
            .arg(&out_path)
            .output()
            .expect("run gpucc-ld");
        assert!(
            run.status.success(),
            "gpucc-ld {z_args:?} failed: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        let out = fs::read(&out_path).unwrap();
        assert_bind_now_state(&out, *want_now, true, &format!("CLI {z_args:?}"));
    }
}

// ============================================================
// Live ARM64 Hardware Execution Regression Tests
// ============================================================
#[cfg(target_arch = "aarch64")]
mod aarch64_live {
    use std::path::Path;

    use gpucc_ld::link_files;

    use super::*;

    const DYNAMIC_LINKER: &str = "--dynamic-linker=/lib/ld-linux-aarch64.so.1";

    fn gcc_print_file(name: &str) -> PathBuf {
        let out = Command::new("gcc")
            .arg(format!("--print-file-name={name}"))
            .output()
            .expect("invoke gcc --print-file-name");
        assert!(out.status.success());
        PathBuf::from(String::from_utf8_lossy(&out.stdout).trim())
    }

    fn libc_dir() -> PathBuf {
        gcc_print_file("libc.so").parent().unwrap().to_path_buf()
    }

    /// Write `src` to `dir/name` and compile it to `dir/name.o` with `gcc -c <flags>`.
    fn compile(dir: &Path, name: &str, src: &str, flags: &[&str]) -> PathBuf {
        let src_path = dir.join(name);
        let obj_path = dir.join(format!("{name}.o"));
        fs::write(&src_path, src).unwrap();
        let st = Command::new("gcc")
            .arg("-c")
            .args(flags)
            .arg(&src_path)
            .arg("-o")
            .arg(&obj_path)
            .status()
            .expect("invoke gcc -c");
        assert!(st.success(), "gcc failed on {}", src_path.display());
        obj_path
    }

    const PIC: &[&str] = &["-O2", "-fPIC", "-fno-stack-protector", "-ffunction-sections"];
    const NON_PIC: &[&str] = &["-O2", "-fno-pie", "-fno-pic", "-fno-stack-protector"];

    /// Run the `gpucc-ld` CLI; returns `(success, stderr)`.
    fn run_ld(args: &[&str]) -> (bool, String) {
        let out = Command::new(env!("CARGO_BIN_EXE_gpucc-ld"))
            .args(args)
            .output()
            .expect("run gpucc-ld");
        (
            out.status.success(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    }

    fn ld_ok(args: &[&str]) {
        let (ok, stderr) = run_ld(args);
        assert!(ok, "gpucc-ld {args:?} failed: {stderr}");
    }

    fn readelf(flags: &[&str], path: &Path) -> String {
        let out = Command::new("readelf")
            .args(flags)
            .arg(path)
            .output()
            .expect("run readelf");
        assert!(
            out.status.success() && out.stderr.is_empty(),
            "readelf {flags:?} {}: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    fn s(p: &Path) -> &str {
        p.to_str().unwrap()
    }

    /// `[CRITICAL-1]` `-fno-pie -fno-pic` code reads AND writes a `.so` global (`ADRP` + `LDR`/`STR`
    /// with no GOT), plus libc's `stdout` and `environ`: all must go through `R_AARCH64_COPY`
    /// slots that the DSOs themselves also use.
    #[test]
    fn test_live_critical1_non_pic_copy_reloc_reads_and_mutates_dso_global() {
        if !crate::common::require_host_tools("test_live_critical1_non_pic_copy_reloc_reads_and_mutates_dso_global", &["gcc", "readelf"]) {
            return;
        }
        let dir = test_dir("arm64_copy_reloc");
        let dso_o = compile(
            &dir,
            "copy_dso.c",
            r#"
int shared_global = 41;
int dso_read_global(void) { return shared_global; }
void dso_bump(void) { shared_global += 1; }
"#,
            PIC,
        );
        let main_o = compile(
            &dir,
            "copy_main.c",
            r#"
extern int shared_global;
extern int dso_read_global(void);
extern void dso_bump(void);
extern char **environ;
extern int setenv(const char *, const char *, int);
extern int strcmp(const char *, const char *);
struct _IO_FILE;
extern struct _IO_FILE *stdout;
extern int fputs(const char *, struct _IO_FILE *);
extern int fflush(struct _IO_FILE *);

static int environ_has(const char *kv) {
    for (char **e = environ; e && *e; ++e)
        if (strcmp(*e, kv) == 0) return 1;
    return 0;
}

int main(void) {
    if (shared_global != 41) return 1;        // COPY brought the DSO's initializer over
    shared_global = 100;                      // write through the executable's slot...
    if (dso_read_global() != 100) return 2;   // ...and the DSO reads the very same slot
    dso_bump();                               // the DSO writes it...
    if (shared_global != 101) return 3;       // ...and the executable sees the update
    if (!environ) return 4;
    // Grow the environment until libc reallocates the array and stores the new pointer in ITS
    // name for the variable (`__environ`): the executable's `environ` must be that same object.
    for (int i = 0; i < 64; ++i) {
        char name[] = "GPUCC_COPY_VAR_aA";
        name[15] = (char)('a' + i / 26);
        name[16] = (char)('A' + i % 26);
        if (setenv(name, "1", 1) != 0) return 5;
    }
    if (setenv("GPUCC_COPY_ALIAS", "yes", 1) != 0) return 5;
    if (!environ_has("GPUCC_COPY_ALIAS=yes")) return 6;
    if (fputs("COPY_RELOC_OK\n", stdout) < 0) return 7;
    fflush(stdout);
    return shared_global - 59;                // 42
}
"#,
            NON_PIC,
        );

        // The object really is non-PIC: direct page/offset relocations, no GOT indirection.
        let main_relocs = readelf(&["-r", "-W"], &main_o);
        for sym in ["shared_global", "environ", "stdout"] {
            assert!(
                main_relocs
                    .lines()
                    .any(|l| l.contains("R_AARCH64_ADR_PREL_PG_HI21") && l.contains(sym)),
                "expected a direct ADRP relocation against {sym}:\n{main_relocs}"
            );
        }
        assert!(!main_relocs.contains("R_AARCH64_ADR_GOT_PAGE"));

        let libdso = dir.join("libcopydso.so");
        ld_ok(&["-shared", "-soname", "libcopydso.so", s(&dso_o), "-o", s(&libdso)]);

        let crt1 = gcc_print_file("crt1.o");
        let libc = libc_dir();
        let exe = dir.join("copy_exec");
        ld_ok(&[
            DYNAMIC_LINKER,
            s(&crt1),
            s(&main_o),
            "-L",
            s(&dir),
            "-L",
            s(&libc),
            "-lcopydso",
            "-lc",
            "-rpath",
            s(&dir),
            "-o",
            s(&exe),
        ]);

        let out = fs::read(&exe).unwrap();
        assert_eq!(read_u16_le(&out, 16).unwrap(), ET_EXEC);
        let secs = parse_secs(&out);
        let bss = &secs[".bss"];
        let syms = parse_dynsyms(&out);
        let relas = parse_relas(&out, ".rela.dyn");
        let copies: Vec<&OutRela> = relas.iter().filter(|r| r.r_type == R_AARCH64_COPY).collect();
        assert_eq!(copies.len(), 3, "shared_global + stdout + environ");

        for name in ["shared_global", "stdout", "environ"] {
            let (_, sym) = dynsym_named(&out, name);
            assert_eq!(sym.st_type, STT_OBJECT, "{name}");
            assert_eq!(sym.shndx, bss.idx, "{name} must be defined in .bss");
            assert!(sym.value >= bss.vma && sym.value + sym.size <= bss.vma + bss.size as u64);
            assert!(sym.size > 0 && sym.value % sym.size.min(8) == 0, "{name} alignment");
            assert!(
                copies.iter().any(|r| r.offset == sym.value),
                "no R_AARCH64_COPY at {name}'s slot"
            );
            assert!(gnu_hash_lookup(&out, name).is_some(), "{name} not in .gnu.hash");
        }
        assert_eq!(dynsym_named(&out, "shared_global").1.size, 4);
        // libc's other names for `environ` are exported at the same slot.
        let environ_vma = dynsym_named(&out, "environ").1.value;
        for alias in ["__environ", "_environ"] {
            assert_eq!(dynsym_named(&out, alias).1.value, environ_vma, "{alias}");
        }
        // No data symbol was turned into a PLT import.
        for r in parse_relas(&out, ".rela.plt") {
            assert_eq!(syms[r.sym].st_type, STT_FUNC, "JUMP_SLOT against {}", syms[r.sym].name);
        }
        let re_txt = readelf(&["-r", "-W"], &exe);
        assert!(re_txt
            .lines()
            .any(|l| l.contains("R_AARCH64_COPY") && l.contains("shared_global")));

        if !crate::common::require_fhs_dynamic_loader("test_live_critical1_non_pic_copy_reloc_reads_and_mutates_dso_global") {
            return;
        }
        // EXECUTE LIVE ON ARM64.
        let run = Command::new(&exe).output().expect("execute copy_exec");
        assert_eq!(
            run.status.code(),
            Some(42),
            "stderr: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&run.stdout), "COPY_RELOC_OK\n");

        // The same non-PIC object in a `-pie` link is diagnosed, not mis-linked.
        let scrt1 = gcc_print_file("Scrt1.o");
        let (ok, stderr) = run_ld(&[
            "-pie",
            DYNAMIC_LINKER,
            s(&scrt1),
            s(&main_o),
            "-L",
            s(&dir),
            "-L",
            s(&libc),
            "-lcopydso",
            "-lc",
            "-o",
            s(&dir.join("copy_pie_must_fail")),
        ]);
        assert!(!ok, "-pie link of non-PIC code must fail");
        assert!(stderr.contains("recompile with -fPIC"), "{stderr}");
    }

    /// `[CRITICAL-2]` A 5-deep veneer cascade: each veneer the linker adds grows the island by
    /// 16 bytes, which pushes exactly one more `BL` out of the 4096-byte range. The layout must
    /// keep iterating until NO branch needs a new veneer (7 layout passes here).
    #[test]
    fn test_live_critical2_cascading_veneers_reach_fixed_point() {
        if !crate::common::require_host_tools("test_live_critical2_cascading_veneers_reach_fixed_point", &["gcc", "readelf"]) {
            return;
        }
        let dir = test_dir("arm64_veneer_cascade");
        // `.text.callers` is 112 bytes: a 64-byte pad (so every `BL` is nearer the section END and
        // uses the post-section island), then `_start` with `bl t0` at +68 ... `bl t5` at +88.
        // `.text.targets` follows immediately. With no veneers, `bl tK` (K = 1..5) is exactly
        // `4096 - 16 * K` bytes from `tK`: in range by K island slots. `t0` is out of range.
        //   pass 1: t0 needs a veneer        -> island = 16 bytes -> t1 now 4096 away
        //   pass 2: t1 needs a veneer        -> island = 32 bytes -> t2 now 4096 away
        //   ...     (t2, t3, t4, t5)         -> passes 3..6
        //   pass 7: nothing new              -> converged with 6 veneers
        // The old 4-pass loop recorded t3's veneer without re-running layout, so `bl t3` jumped
        // one stub past the 3-stub island, straight into `.text.targets`.
        let casc_o = compile(
            &dir,
            "cascade.s",
            r#"
.section .text.callers, "ax", %progbits
.p2align 4
    .rept 16
    nop
    .endr
.globl _start
.type _start, %function
_start:
    mov w0, #0
    bl t0
    bl t1
    bl t2
    bl t3
    bl t4
    bl t5
    mov x8, #93
    svc #0
    .p2align 4

.section .text.targets, "ax", %progbits
.p2align 4
    .org 3992
t5: add w0, w0, #32
    ret
    .org 4004
t4: add w0, w0, #16
    ret
    .org 4016
t3: add w0, w0, #8
    ret
    .org 4028
t2: add w0, w0, #4
    ret
    .org 4040
t1: add w0, w0, #2
    ret
    .org 8192
t0: add w0, w0, #1
    ret
"#,
            &[],
        );
        let out_bin = dir.join("cascade_exec");
        let stats = link_files(
            &[&casc_o],
            &out_bin,
            &LinkerConfig {
                veneer_range_bytes: 4096,
                ..LinkerConfig::default()
            },
        )
        .expect("link 5-deep veneer cascade");
        assert_eq!(stats.veneers_inserted, 6, "t0 + five cascaded veneers");

        // Every `BL` in `_start` lands on a veneer stub (`... br x16`) within range, and each
        // stub's `ADRP`+`ADD` target is a distinct `add w0, w0, #imm; ret` function.
        let out = fs::read(&out_bin).unwrap();
        let secs = parse_secs(&out);
        let text = &secs[".text"];
        let word = |vma: u64| read_u32_le(&out, text.foff + (vma - text.vma) as usize).unwrap();
        let entry = read_u64_le(&out, 24).unwrap();
        let mut veneer_targets = Vec::new();
        for k in 0..6u64 {
            let pc = entry + 4 + 4 * k;
            let stub = bl_target(word(pc), pc);
            assert!(stub.abs_diff(pc) < 4096, "bl t{k}: veneer out of range");
            assert_eq!(word(stub + 8), 0xd61f_0200, "bl t{k} must land on a veneer (br x16)");
            let target = veneer_target(word(stub), word(stub + 4), stub);
            assert_eq!(word(target) & 0xffc0_03ff, 0x1100_0000, "t{k}: add w0, w0, #imm");
            assert_eq!(word(target + 4), 0xd65f_03c0, "t{k}: ret");
            veneer_targets.push(target);
        }
        veneer_targets.sort_unstable();
        veneer_targets.dedup();
        assert_eq!(veneer_targets.len(), 6, "each BL must reach its own target");

        // EXECUTE LIVE: every target adds a distinct bit, so only all six calls give 63.
        let run = Command::new(&out_bin).status().expect("execute cascade_exec");
        assert_eq!(run.code(), Some(1 + 2 + 4 + 8 + 16 + 32));
    }

    /// Decode an AArch64 `BL` at `pc` and return its target VMA.
    fn bl_target(insn: u32, pc: u64) -> u64 {
        assert_eq!(insn & 0xfc00_0000, 0x9400_0000, "not a BL: {insn:#x}");
        let imm26 = ((insn & 0x03ff_ffff) << 6) as i32 >> 6;
        (pc as i64 + (imm26 as i64) * 4) as u64
    }

    /// Decode a veneer's `ADRP x16, page; ADD x16, x16, #lo12` and return the address it loads.
    fn veneer_target(adrp: u32, add: u32, pc: u64) -> u64 {
        assert_eq!(adrp & 0x9f00_001f, 0x9000_0010, "not ADRP x16: {adrp:#x}");
        assert_eq!(add & 0xffc0_03ff, 0x9100_0210, "not ADD x16, x16, #imm: {add:#x}");
        let immlo = ((adrp >> 29) & 0x3) as i64;
        let immhi = (((adrp >> 5) & 0x7_ffff) << 13) as i32 >> 13;
        let page_delta = (((immhi as i64) << 2) | immlo) << 12;
        let lo12 = ((add >> 10) & 0xfff) as i64;
        ((pc & !0xfff) as i64 + page_delta + lo12) as u64
    }

    /// `[MEDIUM-1]` One 8204-byte `.text` section with a far `BL` at its very start and another at
    /// its very end, under a 4096-byte branch range: the first can only reach a veneer placed
    /// BEFORE the section, the second only one placed AFTER it.
    #[test]
    fn test_live_medium1_monolithic_text_uses_pre_and_post_section_islands() {
        if !crate::common::require_host_tools("test_live_medium1_monolithic_text_uses_pre_and_post_section_islands", &["gcc", "readelf"]) {
            return;
        }
        let dir = test_dir("arm64_veneer_monolithic");
        let mono_o = compile(
            &dir,
            "mono.s",
            r#"
.section .text.mono, "ax", %progbits
.p2align 4
.globl _start
.type _start, %function
_start:
    mov w0, #20
    bl far_add              // +4: 8200 bytes from the section end
    b mono_tail
    .rept 2045
    nop
    .endr
mono_tail:                  // +8192
    bl far_add              // 12 bytes from the section end
    mov x8, #93
    svc #0
"#,
            &[],
        );
        let gap_o = compile(
            &dir,
            "gap.s",
            r#"
.section .text.gap, "ax", %progbits
.globl keep_gap
keep_gap:
    .rept 2048
    nop
    .endr
    ret
"#,
            &[],
        );
        let far_o = compile(
            &dir,
            "far.s",
            r#"
.section .text.far, "ax", %progbits
.globl far_add
.type far_add, %function
far_add:
    add w0, w0, #11
    ret
"#,
            &[],
        );

        let out_bin = dir.join("mono_exec");
        let cfg = LinkerConfig {
            veneer_range_bytes: 4096,
            ..LinkerConfig::default()
        };
        let stats = link_files(&[&mono_o, &gap_o, &far_o], &out_bin, &cfg)
            .expect("link monolithic .text with pre + post veneer islands");
        assert_eq!(stats.veneers_inserted, 2, "one stub in each island");

        let out = fs::read(&out_bin).unwrap();
        let secs = parse_secs(&out);
        let text = &secs[".text"];
        let word = |vma: u64| read_u32_le(&out, text.foff + (vma - text.vma) as usize).unwrap();
        let entry = read_u64_le(&out, 24).unwrap();
        let sec_end = entry + 8204;

        let head_pc = entry + 4;
        let head_stub = bl_target(word(head_pc), head_pc);
        assert!(head_stub < entry, "first BL must use the PRE-section island");
        assert!(head_pc - head_stub < 4096, "pre-island veneer out of range");

        let tail_pc = entry + 8192;
        let tail_stub = bl_target(word(tail_pc), tail_pc);
        assert!(tail_stub >= sec_end, "last BL must use the POST-section island");
        assert!(tail_stub - tail_pc < 4096, "post-island veneer out of range");

        let mut far_add_vmas = Vec::new();
        for stub in [head_stub, tail_stub] {
            assert_eq!(word(stub + 8), 0xd61f_0200, "veneer must end in br x16");
            far_add_vmas.push(veneer_target(word(stub), word(stub + 4), stub));
        }
        assert_eq!(far_add_vmas[0], far_add_vmas[1], "both veneers reach far_add");
        assert_eq!(word(far_add_vmas[0] + 4), 0xd65f_03c0, "far_add: ret");

        // EXECUTE LIVE: 20 + 11 + 11.
        let run = Command::new(&out_bin).status().expect("execute mono_exec");
        assert_eq!(run.code(), Some(42));

        // A `BL` in the MIDDLE of an 8816-byte section is 4404+ bytes from both islands: the
        // linker must report it instead of emitting a branch beyond the configured range.
        let mid_o = compile(
            &dir,
            "mid.s",
            r#"
.section .text.mid, "ax", %progbits
.p2align 4
.globl _start
.type _start, %function
_start:
    b mid_call
    .rept 1100
    nop
    .endr
mid_call:
    bl far_add
    mov x8, #93
    svc #0
    .rept 1100
    nop
    .endr
"#,
            &[],
        );
        let err = link_files(&[&mid_o, &gap_o, &far_o], dir.join("mid_must_fail"), &cfg)
            .expect_err("mid-section BL cannot reach either island");
        match &err {
            LinkError::RelocOverflow {
                section,
                offset,
                r_type,
                ..
            } => {
                assert_eq!(section, ".text.mid");
                assert_eq!(*offset, 4404);
                assert_eq!(*r_type, R_AARCH64_CALL26);
            }
            other => panic!("expected RelocOverflow, got {other:?}"),
        }
        assert!(err.to_string().contains("cannot reach its range-extension veneer"), "{err}");
    }

    /// `[HIGH-1]` `-fno-pie` code takes `&ext_fn` (`ADRP` + `ADD`, plus `.rodata` / `.data`
    /// function-pointer tables) and never calls it directly. The address must be callable AND
    /// compare equal to the `&ext_fn` the DSO computes through its own GOT.
    #[test]
    fn test_live_high1_non_pic_external_function_pointer_equality() {
        if !crate::common::require_host_tools("test_live_high1_non_pic_external_function_pointer_equality", &["gcc", "readelf"]) {
            return;
        }
        let dir = test_dir("arm64_fn_pointer_equality");
        let dso_o = compile(
            &dir,
            "fn_dso.c",
            r#"
typedef int (*fp_t)(int);
int ext_fn(int x) { return x + 1; }
fp_t dso_get_fn(void) { return &ext_fn; }
int dso_call_through(fp_t f, int x) { return f(x); }
"#,
            PIC,
        );
        let main_o = compile(
            &dir,
            "fn_main.c",
            r#"
typedef int (*fp_t)(int);
extern int ext_fn(int);
extern fp_t dso_get_fn(void);
extern int dso_call_through(fp_t f, int x);

fp_t g_data_tbl[1] = { &ext_fn };                                      // ABS64 in .data
__attribute__((used)) static const fp_t k_rodata_tbl[1] = { &ext_fn }; // ABS64 in .rodata

int main(void) {
    fp_t volatile p = &ext_fn;               // ADRP + ADD: address only, no BL ext_fn
    volatile int idx = 0;
    if (p != dso_get_fn()) return 1;         // == the DSO's own &ext_fn
    if (g_data_tbl[idx] != p) return 2;      // == the ld.so-relocated table entry
    if (k_rodata_tbl[idx] != p) return 3;    // == the link-time constant
    if (dso_call_through(p, 9) != 10) return 4;
    return p(41);                            // 42, through the canonical PLT stub
}
"#,
            NON_PIC,
        );
        let main_relocs = readelf(&["-r", "-W"], &main_o);
        let ext_fn_relocs: Vec<&str> = main_relocs
            .lines()
            .filter(|l| l.contains(" ext_fn "))
            .collect();
        assert!(ext_fn_relocs.iter().any(|l| l.contains("R_AARCH64_ADR_PREL_PG_HI21")));
        assert!(ext_fn_relocs.iter().any(|l| l.contains("R_AARCH64_ADD_ABS_LO12_NC")));
        assert!(
            !ext_fn_relocs
                .iter()
                .any(|l| l.contains("CALL26") || l.contains("JUMP26") || l.contains("GOT")),
            "main must take ext_fn's address only:\n{main_relocs}"
        );

        let libfn = dir.join("libfnptr.so");
        ld_ok(&["-shared", "-soname", "libfnptr.so", s(&dso_o), "-o", s(&libfn)]);
        let crt1 = gcc_print_file("crt1.o");
        let libc = libc_dir();
        let exe = dir.join("fn_exec");
        ld_ok(&[
            DYNAMIC_LINKER,
            s(&crt1),
            s(&main_o),
            "-L",
            s(&dir),
            "-L",
            s(&libc),
            "-lfnptr",
            "-lc",
            "-rpath",
            s(&dir),
            "-o",
            s(&exe),
        ]);

        let out = fs::read(&exe).unwrap();
        let secs = parse_secs(&out);
        let plt = &secs[".plt"];
        let (ext_idx, ext) = dynsym_named(&out, "ext_fn");
        let rela_plt = parse_relas(&out, ".rela.plt");
        let ext_plt_idx = rela_plt
            .iter()
            .position(|r| r.sym == ext_idx && r.r_type == R_AARCH64_JUMP_SLOT)
            .expect("ext_fn needs a JUMP_SLOT") as u64;
        // AArch64 PLT0 is 32 bytes, each PLTn 16 bytes.
        let ext_plt_slot = plt.vma + 32 + 16 * ext_plt_idx;
        assert_eq!((ext.shndx, ext.st_type), (SHN_UNDEF, STT_FUNC));
        assert_eq!(ext.value, ext_plt_slot, "canonical PLT st_value");
        assert_eq!(gnu_hash_lookup(&out, "ext_fn"), Some(ext_idx));
        // Call-only imports keep `st_value == 0`.
        for name in ["dso_get_fn", "dso_call_through", "__libc_start_main"] {
            let (_, sym) = dynsym_named(&out, name);
            assert_eq!((sym.shndx, sym.value), (SHN_UNDEF, 0), "{name}");
        }

        if !crate::common::require_fhs_dynamic_loader("test_live_high1_non_pic_external_function_pointer_equality") {
            return;
        }
        // EXECUTE LIVE ON ARM64.
        let run = Command::new(&exe).output().expect("execute fn_exec");
        assert_eq!(
            run.status.code(),
            Some(42),
            "stderr: {}",
            String::from_utf8_lossy(&run.stderr)
        );
    }

    /// `[HIGH-3]` `gpucc-ld -shared --icf=safe`: the executable interposes `impl_b`. `call_b()`
    /// inside the library must reach the executable's `impl_b`, which it cannot if `call_b` was
    /// folded into the byte-identical `call_a` (whose PLT call names `impl_a`).
    #[test]
    fn test_live_high3_shared_icf_safe_preserves_symbol_interposition() {
        if !crate::common::require_host_tools("test_live_high3_shared_icf_safe_preserves_symbol_interposition", &["gcc", "readelf"]) {
            return;
        }
        let dir = test_dir("arm64_shared_icf_interpose");
        let dso_o = compile(
            &dir,
            "icf_dso.c",
            r#"
__attribute__((noinline)) int impl_a(void) { return 7; }
__attribute__((noinline)) int impl_b(void) { return 7; }
int call_a(void) { return impl_a() + 1; }
int call_b(void) { return impl_b() + 1; }
"#,
            PIC,
        );
        let main_o = compile(
            &dir,
            "icf_main.c",
            r#"
extern int call_a(void);
extern int call_b(void);
int impl_b(void) { return 30; }   // interposes libicf.so's impl_b
int main(void) {
    if (call_a() != 8) return 1;  // library impl_a: 7 + 1
    if (call_b() != 31) return 2; // OUR impl_b: 30 + 1
    return call_a() + call_b() + 3; // 42
}
"#,
            PIC,
        );
        // Precondition: the two callers are byte-identical apart from the symbol they call.
        let dso_relocs = readelf(&["-r", "-W"], &dso_o);
        for sym in ["impl_a", "impl_b"] {
            assert!(dso_relocs
                .lines()
                .any(|l| l.contains("R_AARCH64_CALL26") && l.contains(sym)));
        }

        let scrt1 = gcc_print_file("Scrt1.o");
        let libc = libc_dir();
        for icf_flag in ["--icf=safe", "--icf=all"] {
            let libicf = dir.join("libicf.so");
            ld_ok(&["-shared", "-soname", "libicf.so", icf_flag, s(&dso_o), "-o", s(&libicf)]);
            let so = fs::read(&libicf).unwrap();
            assert_ne!(
                dynsym_named(&so, "call_a").1.value,
                dynsym_named(&so, "call_b").1.value,
                "{icf_flag}: call_a / call_b folded"
            );

            let exe = dir.join("icf_exec");
            ld_ok(&[
                "-pie",
                DYNAMIC_LINKER,
                s(&scrt1),
                s(&main_o),
                "-L",
                s(&dir),
                "-L",
                s(&libc),
                "-licf",
                "-lc",
                "-rpath",
                s(&dir),
                "-o",
                s(&exe),
            ]);
            if !crate::common::require_fhs_dynamic_loader("test_live_high3_shared_icf_safe_preserves_symbol_interposition") {
                continue;
            }
            let run = Command::new(&exe).status().expect("execute icf_exec");
            assert_eq!(run.code(), Some(42), "{icf_flag}: interposition broken");
        }
    }

    /// `[LOW-1]` + `[MEDIUM-2]` live: a `-pie -z now` executable carries `BIND_NOW` / `NOW`, keeps
    /// `.got.plt` inside a 64 KiB-aligned `PT_GNU_RELRO`, and still runs (its PLT calls work even
    /// though `.got.plt` is read-only by the time `main` runs).
    #[test]
    fn test_live_low1_medium2_z_now_pie_runs_with_got_plt_in_64k_aligned_relro() {
        if !crate::common::require_host_tools("test_live_low1_medium2_z_now_pie_runs_with_got_plt_in_64k_aligned_relro", &["gcc", "readelf"]) {
            return;
        }
        let dir = test_dir("arm64_z_now");
        let main_o = compile(
            &dir,
            "now_main.c",
            r#"
extern int puts(const char *);
extern unsigned long strlen(const char *);
int g_counter = 30;
int main(void) {
    puts("Z_NOW_OK");
    g_counter += (int)strlen("twelve chars"); // mutable .data stays writable
    return g_counter;                         // 42
}
"#,
            PIC,
        );
        let scrt1 = gcc_print_file("Scrt1.o");
        let libc = libc_dir();
        let exe = dir.join("now_pie");
        ld_ok(&[
            "-pie",
            "-z",
            "now",
            DYNAMIC_LINKER,
            s(&scrt1),
            s(&main_o),
            "-L",
            s(&libc),
            "-lc",
            "-o",
            s(&exe),
        ]);

        let out = fs::read(&exe).unwrap();
        assert_bind_now_state(&out, true, true, "live -pie -z now");
        let (_, relro_end) = relro_bounds(&out);
        assert_eq!(relro_end % 0x1_0000, 0, "AArch64 RELRO end must be 64 KiB aligned");
        assert!(!parse_relas(&out, ".rela.plt").is_empty(), "test needs real PLT imports");

        let dyn_txt = readelf(&["-d", "-W"], &exe);
        assert!(dyn_txt.contains("(BIND_NOW)"), "{dyn_txt}");
        assert!(dyn_txt.lines().any(|l| l.contains("(FLAGS)") && l.contains("BIND_NOW")));
        assert!(dyn_txt
            .lines()
            .any(|l| l.contains("(FLAGS_1)") && l.contains("NOW") && l.contains("PIE")));

        if !crate::common::require_fhs_dynamic_loader("test_live_low1_medium2_z_now_pie_runs_with_got_plt_in_64k_aligned_relro") {
            return;
        }
        let run = Command::new(&exe).output().expect("execute now_pie");
        assert_eq!(
            run.status.code(),
            Some(42),
            "stderr: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&run.stdout), "Z_NOW_OK\n");
    }
}
