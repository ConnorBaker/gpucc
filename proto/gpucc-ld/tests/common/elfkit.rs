//! Test kit shared by the IFUNC / symbol-ordering / large-section / build-flag suites:
//! - [`ObjBuilder`]: a minimal in-memory ELF64 `ET_REL` writer, so structural tests run without
//!   any host compiler (pure sandbox included);
//! - [`Elf`]: a small ELF64 reader for the linker's outputs;
//! - host / cross tool discovery and process helpers for the live differential tests.

#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use gpucc_ld::elf::*;

// ============================================================
// Little-endian helpers
// ============================================================
pub fn rd16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(b[off..off + 2].try_into().unwrap())
}
pub fn rd32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}
pub fn rd64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

// ============================================================
// In-memory ELF64 `ET_REL` builder
// ============================================================
pub struct ObjRela {
    pub offset: u64,
    pub sym: usize,
    pub r_type: u32,
    pub addend: i64,
}

pub struct ObjSec {
    pub name: String,
    pub sh_type: u32,
    pub sh_flags: u64,
    pub align: u64,
    pub data: Vec<u8>,
    /// Size of an `SHT_NOBITS` section (its `data` is empty).
    pub nobits_size: u64,
    pub relocs: Vec<ObjRela>,
}

pub struct ObjSym {
    pub name: String,
    pub bind: u8,
    pub st_type: u8,
    pub other: u8,
    /// Index into the builder's sections; `None`: `SHN_UNDEF`.
    pub sec: Option<usize>,
    pub value: u64,
    pub size: u64,
}

pub struct ObjBuilder {
    pub machine: u16,
    pub secs: Vec<ObjSec>,
    pub syms: Vec<ObjSym>,
}

impl ObjBuilder {
    pub fn new(machine: u16) -> Self {
        Self {
            machine,
            secs: Vec::new(),
            syms: Vec::new(),
        }
    }

    pub fn aarch64() -> Self {
        Self::new(EM_AARCH64)
    }

    pub fn x86_64() -> Self {
        Self::new(EM_X86_64)
    }

    /// Add a `SHT_PROGBITS` section; returns its index.
    pub fn sec(&mut self, name: &str, sh_flags: u64, align: u64, data: &[u8]) -> usize {
        self.secs.push(ObjSec {
            name: name.to_string(),
            sh_type: SHT_PROGBITS,
            sh_flags,
            align,
            data: data.to_vec(),
            nobits_size: 0,
            relocs: Vec::new(),
        });
        self.secs.len() - 1
    }

    /// Add a `SHT_NOBITS` section of `size` bytes; returns its index.
    pub fn nobits(&mut self, name: &str, sh_flags: u64, align: u64, size: u64) -> usize {
        self.secs.push(ObjSec {
            name: name.to_string(),
            sh_type: SHT_NOBITS,
            sh_flags,
            align,
            data: Vec::new(),
            nobits_size: size,
            relocs: Vec::new(),
        });
        self.secs.len() - 1
    }

    /// Define a symbol in section `sec` at `value`; returns its index.
    pub fn def(&mut self, name: &str, bind: u8, st_type: u8, sec: usize, value: u64, size: u64) -> usize {
        self.syms.push(ObjSym {
            name: name.to_string(),
            bind,
            st_type,
            other: STV_DEFAULT,
            sec: Some(sec),
            value,
            size,
        });
        self.syms.len() - 1
    }

    /// Reference an undefined symbol; returns its index.
    pub fn undef(&mut self, name: &str, bind: u8) -> usize {
        self.syms.push(ObjSym {
            name: name.to_string(),
            bind,
            st_type: STT_NOTYPE,
            other: STV_DEFAULT,
            sec: None,
            value: 0,
            size: 0,
        });
        self.syms.len() - 1
    }

    pub fn set_visibility(&mut self, sym: usize, other: u8) {
        self.syms[sym].other = other;
    }

    pub fn reloc(&mut self, sec: usize, offset: u64, sym: usize, r_type: u32, addend: i64) {
        self.secs[sec].relocs.push(ObjRela {
            offset,
            sym,
            r_type,
            addend,
        });
    }

    pub fn build(&self) -> Vec<u8> {
        let mut order: Vec<usize> = (0..self.syms.len()).collect();
        order.sort_by_key(|&i| (self.syms[i].bind != STB_LOCAL, i));
        let mut final_idx = vec![0u32; self.syms.len()];
        for (pos, &i) in order.iter().enumerate() {
            final_idx[i] = (pos + 1) as u32;
        }
        let secs: Vec<RawSecSpec<'_>> = self
            .secs
            .iter()
            .map(|s| RawSecSpec {
                name: &s.name,
                sh_type: s.sh_type,
                sh_flags: s.sh_flags,
                align: s.align,
                entsize: 0,
                data: &s.data,
                nobits_size: Some(s.nobits_size),
                file_pad_cap: Some(16),
            })
            .collect();
        let syms: Vec<RawSymSpec<'_>> = order
            .iter()
            .map(|&i| {
                let sym = &self.syms[i];
                RawSymSpec {
                    name: &sym.name,
                    bind: sym.bind,
                    st_type: sym.st_type,
                    st_other: sym.other,
                    shndx: sym.sec.map(|s| (s + 1) as u16).unwrap_or(SHN_UNDEF),
                    value: sym.value,
                    size: sym.size,
                }
            })
            .collect();
        let mut relas = Vec::new();
        for (si, sec) in self.secs.iter().enumerate() {
            for r in &sec.relocs {
                relas.push(RawRelaSpec {
                    target_shndx: (si + 1) as u32,
                    offset: r.offset,
                    sym_idx: final_idx[r.sym],
                    r_type: r.r_type,
                    addend: r.addend,
                });
            }
        }
        serialize_et_rel(self.machine, &secs, &syms, &relas)
    }
}

pub struct RawSecSpec<'a> {
    pub name: &'a str,
    pub sh_type: u32,
    pub sh_flags: u64,
    pub align: u64,
    pub entsize: u64,
    pub data: &'a [u8],
    pub nobits_size: Option<u64>,
    pub file_pad_cap: Option<u64>,
}

pub struct RawSymSpec<'a> {
    pub name: &'a str,
    pub bind: u8,
    pub st_type: u8,
    pub st_other: u8,
    pub shndx: u16,
    pub value: u64,
    pub size: u64,
}

pub struct RawRelaSpec {
    pub target_shndx: u32,
    pub offset: u64,
    pub sym_idx: u32,
    pub r_type: u32,
    pub addend: i64,
}

/// Shared `object::elf`-backed ELF64 `ET_REL` serializer for integration-test `ObjBuilder`s.
pub fn serialize_et_rel(
    e_machine: u16,
    sections: &[RawSecSpec<'_>],
    symbols: &[RawSymSpec<'_>],
    relas: &[RawRelaSpec],
) -> Vec<u8> {
    let mut rela_by_sec: std::collections::BTreeMap<u32, Vec<Elf64Rela>> =
        std::collections::BTreeMap::new();
    for r in relas {
        rela_by_sec.entry(r.target_shndx).or_default().push(Elf64Rela {
            r_offset: U64::new(LittleEndian, r.offset),
            r_info: U64::new(LittleEndian, ((r.sym_idx as u64) << 32) | (r.r_type as u64)),
            r_addend: I64::new(LittleEndian, r.addend),
        });
    }

    let mut strtab = ElfStrtab::new();
    let first_global = 1 + symbols.iter().filter(|s| s.bind == STB_LOCAL).count() as u32;
    let mut raw_syms = Vec::with_capacity(1 + symbols.len());
    raw_syms.push(Elf64Sym {
        st_name: U32::new(LittleEndian, 0),
        st_info: 0,
        st_other: 0,
        st_shndx: U16::new(LittleEndian, SHN_UNDEF),
        st_value: U64::new(LittleEndian, 0),
        st_size: U64::new(LittleEndian, 0),
    });
    for sym in symbols {
        raw_syms.push(Elf64Sym {
            st_name: U32::new(LittleEndian, strtab.push(sym.name)),
            st_info: (sym.bind << 4) | (sym.st_type & 0xf),
            st_other: sym.st_other,
            st_shndx: U16::new(LittleEndian, sym.shndx),
            st_value: U64::new(LittleEndian, sym.value),
            st_size: U64::new(LittleEndian, sym.size),
        });
    }
    let symtab = bytes_of_slice(&raw_syms);

    let symtab_shndx = (1 + sections.len() + rela_by_sec.len()) as u32;
    let strtab_shndx = symtab_shndx + 1;
    let shstrtab_shndx = strtab_shndx + 1;
    let mut shstrtab = ElfStrtab::new();
    let mut buf = vec![0u8; ELF64_EHDR_SIZE];
    let pad_to = |buf: &mut Vec<u8>, align: u64| {
        let a = align.max(1) as usize;
        let pad = (a - (buf.len() % a)) % a;
        buf.resize(buf.len() + pad, 0);
    };
    let mk_shdr = |name, sh_type, sh_flags, sh_offset, sh_size, sh_link, sh_info, align, ent| {
        Elf64Shdr {
            sh_name: U32::new(LittleEndian, name),
            sh_type: U32::new(LittleEndian, sh_type),
            sh_flags: U64::new(LittleEndian, sh_flags),
            sh_addr: U64::new(LittleEndian, 0),
            sh_offset: U64::new(LittleEndian, sh_offset),
            sh_size: U64::new(LittleEndian, sh_size),
            sh_link: U32::new(LittleEndian, sh_link),
            sh_info: U32::new(LittleEndian, sh_info),
            sh_addralign: U64::new(LittleEndian, align),
            sh_entsize: U64::new(LittleEndian, ent),
        }
    };

    let mut shdrs = Vec::with_capacity(shstrtab_shndx as usize + 1);
    shdrs.push(mk_shdr(0, SHT_NULL, 0, 0, 0, 0, 0, 0, 0));

    for sec in sections {
        let nm = shstrtab.push(sec.name);
        let pad_al = sec.file_pad_cap.map_or(sec.align, |cap| sec.align.min(cap));
        pad_to(&mut buf, pad_al);
        let off = buf.len() as u64;
        if sec.sh_type != SHT_NOBITS {
            buf.extend_from_slice(sec.data);
        }
        let sz = if sec.sh_type == SHT_NOBITS {
            sec.nobits_size.unwrap_or(sec.data.len() as u64)
        } else {
            sec.data.len() as u64
        };
        shdrs.push(mk_shdr(nm, sec.sh_type, sec.sh_flags, off, sz, 0, 0, sec.align.max(1), sec.entsize));
    }
    for (&target_shndx, rlist) in &rela_by_sec {
        let sec_nm = sections
            .get((target_shndx as usize).wrapping_sub(1))
            .map_or(".sec", |s| s.name);
        let nm = shstrtab.push(&format!(".rela{sec_nm}"));
        pad_to(&mut buf, 8);
        let off = buf.len() as u64;
        let rbytes = bytes_of_slice(rlist);
        buf.extend_from_slice(rbytes);
        shdrs.push(mk_shdr(nm, SHT_RELA, SHF_INFO_LINK, off, rbytes.len() as u64, symtab_shndx, target_shndx, 8, ELF64_RELA_SIZE as u64));
    }
    let sym_nm = shstrtab.push(".symtab");
    pad_to(&mut buf, 8);
    let sym_off = buf.len() as u64;
    buf.extend_from_slice(symtab);
    shdrs.push(mk_shdr(sym_nm, SHT_SYMTAB, 0, sym_off, symtab.len() as u64, strtab_shndx, first_global, 8, ELF64_SYM_SIZE as u64));

    let str_nm = shstrtab.push(".strtab");
    let str_off = buf.len() as u64;
    buf.extend_from_slice(&strtab.bytes);
    shdrs.push(mk_shdr(str_nm, SHT_STRTAB, 0, str_off, strtab.bytes.len() as u64, 0, 0, 1, 0));

    let shstr_nm = shstrtab.push(".shstrtab");
    let shstr_off = buf.len() as u64;
    buf.extend_from_slice(&shstrtab.bytes);
    shdrs.push(mk_shdr(shstr_nm, SHT_STRTAB, 0, shstr_off, shstrtab.bytes.len() as u64, 0, 0, 1, 0));

    pad_to(&mut buf, 8);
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
        e_machine: U16::new(LittleEndian, e_machine),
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
        e_shstrndx: U16::new(LittleEndian, shstrtab_shndx as u16),
    };
    buf[..ELF64_EHDR_SIZE].copy_from_slice(bytes_of(&ehdr));
    buf
}

// ============================================================
// ELF64 output reader
// ============================================================
#[derive(Debug, Clone)]
pub struct Shdr {
    pub name: String,
    pub sh_type: u32,
    pub flags: u64,
    pub addr: u64,
    pub offset: u64,
    pub size: u64,
    pub link: u32,
    pub info: u32,
    pub align: u64,
    pub entsize: u64,
}

#[derive(Debug, Clone)]
pub struct Phdr {
    pub p_type: u32,
    pub flags: u32,
    pub offset: u64,
    pub vaddr: u64,
    pub filesz: u64,
    pub memsz: u64,
    pub align: u64,
}

#[derive(Debug, Clone)]
pub struct Sym {
    pub name: String,
    pub info: u8,
    pub other: u8,
    pub shndx: u16,
    pub value: u64,
    pub size: u64,
}

impl Sym {
    pub fn bind(&self) -> u8 {
        self.info >> 4
    }
    pub fn st_type(&self) -> u8 {
        self.info & 0xf
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rela {
    pub offset: u64,
    pub sym: u32,
    pub r_type: u32,
    pub addend: i64,
}

pub struct Elf {
    pub bytes: Vec<u8>,
    pub secs: Vec<Shdr>,
    pub phdrs: Vec<Phdr>,
    pub symtab: Vec<Sym>,
    pub dynsym: Vec<Sym>,
}

fn cstr(b: &[u8], off: usize) -> String {
    let end = b[off..].iter().position(|&c| c == 0).map(|p| off + p).unwrap_or(b.len());
    String::from_utf8_lossy(&b[off..end]).into_owned()
}

impl Elf {
    pub fn parse(bytes: &[u8]) -> Self {
        assert_eq!(&bytes[0..4], &ELFMAG, "not an ELF file");
        let b = bytes;
        let (phoff, shoff) = (rd64(b, 32) as usize, rd64(b, 40) as usize);
        let (phnum, shnum, shstrndx) = (rd16(b, 56) as usize, rd16(b, 60) as usize, rd16(b, 62) as usize);
        let phdrs = (0..phnum)
            .map(|i| {
                let o = phoff + i * 56;
                Phdr {
                    p_type: rd32(b, o),
                    flags: rd32(b, o + 4),
                    offset: rd64(b, o + 8),
                    vaddr: rd64(b, o + 16),
                    filesz: rd64(b, o + 32),
                    memsz: rd64(b, o + 40),
                    align: rd64(b, o + 48),
                }
            })
            .collect();
        let raw = |i: usize| shoff + i * 64;
        let shstr_off = rd64(b, raw(shstrndx) + 24) as usize;
        let secs: Vec<Shdr> = (0..shnum)
            .map(|i| {
                let o = raw(i);
                Shdr {
                    name: cstr(b, shstr_off + rd32(b, o) as usize),
                    sh_type: rd32(b, o + 4),
                    flags: rd64(b, o + 8),
                    addr: rd64(b, o + 16),
                    offset: rd64(b, o + 24),
                    size: rd64(b, o + 32),
                    link: rd32(b, o + 40),
                    info: rd32(b, o + 44),
                    align: rd64(b, o + 48),
                    entsize: rd64(b, o + 56),
                }
            })
            .collect();
        let read_syms = |sh_type: u32| -> Vec<Sym> {
            let Some(sh) = secs.iter().find(|s| s.sh_type == sh_type) else {
                return Vec::new();
            };
            let str_off = secs[sh.link as usize].offset as usize;
            (0..(sh.size / 24) as usize)
                .map(|i| {
                    let o = sh.offset as usize + i * 24;
                    Sym {
                        name: cstr(b, str_off + rd32(b, o) as usize),
                        info: b[o + 4],
                        other: b[o + 5],
                        shndx: rd16(b, o + 6),
                        value: rd64(b, o + 8),
                        size: rd64(b, o + 16),
                    }
                })
                .collect()
        };
        let symtab = read_syms(SHT_SYMTAB);
        let dynsym = read_syms(SHT_DYNSYM);
        Self {
            bytes: bytes.to_vec(),
            secs,
            phdrs,
            symtab,
            dynsym,
        }
    }

    pub fn osabi(&self) -> u8 {
        self.bytes[7]
    }

    pub fn e_type(&self) -> u16 {
        rd16(&self.bytes, 16)
    }

    pub fn entry(&self) -> u64 {
        rd64(&self.bytes, 24)
    }

    pub fn sec(&self, name: &str) -> Option<&Shdr> {
        self.secs.iter().find(|s| s.name == name)
    }

    pub fn sec_index(&self, name: &str) -> Option<usize> {
        self.secs.iter().position(|s| s.name == name)
    }

    /// The `.symtab` symbol `name` (panics when absent).
    pub fn sym(&self, name: &str) -> &Sym {
        self.try_sym(name)
            .unwrap_or_else(|| panic!("symbol `{name}` not in .symtab"))
    }

    pub fn try_sym(&self, name: &str) -> Option<&Sym> {
        self.symtab.iter().find(|s| s.name == name)
    }

    pub fn try_dynsym(&self, name: &str) -> Option<&Sym> {
        self.dynsym.iter().find(|s| s.name == name)
    }

    /// Relocations of the `SHT_RELA` section `name` (empty when absent).
    pub fn relas(&self, name: &str) -> Vec<Rela> {
        let Some(sh) = self.sec(name) else {
            return Vec::new();
        };
        (0..(sh.size / 24) as usize)
            .map(|i| {
                let o = sh.offset as usize + i * 24;
                let info = rd64(&self.bytes, o + 8);
                Rela {
                    offset: rd64(&self.bytes, o),
                    sym: (info >> 32) as u32,
                    r_type: info as u32,
                    addend: rd64(&self.bytes, o + 16) as i64,
                }
            })
            .collect()
    }

    /// Every dynamic relocation (`.rela.dyn` then `.rela.plt` then `.rela.iplt`).
    pub fn all_relas(&self) -> Vec<Rela> {
        let mut v = self.relas(".rela.dyn");
        v.extend(self.relas(".rela.plt"));
        v.extend(self.relas(".rela.iplt"));
        v
    }

    /// File offset of `vma` (inside a file-backed part of a `PT_LOAD`).
    pub fn file_off(&self, vma: u64) -> usize {
        self.phdrs
            .iter()
            .find(|p| p.p_type == PT_LOAD && vma >= p.vaddr && vma < p.vaddr + p.filesz)
            .map(|p| (p.offset + (vma - p.vaddr)) as usize)
            .unwrap_or_else(|| panic!("VMA {vma:#x} is not file-backed"))
    }

    pub fn u32_at(&self, vma: u64) -> u32 {
        rd32(&self.bytes, self.file_off(vma))
    }

    pub fn u64_at(&self, vma: u64) -> u64 {
        rd64(&self.bytes, self.file_off(vma))
    }

    /// The `PT_LOAD` containing `vma` (by memory range).
    pub fn load_of(&self, vma: u64) -> &Phdr {
        self.phdrs
            .iter()
            .find(|p| p.p_type == PT_LOAD && vma >= p.vaddr && vma < p.vaddr + p.memsz.max(1))
            .unwrap_or_else(|| panic!("VMA {vma:#x} is in no PT_LOAD"))
    }

    /// `(tag, value)` pairs of `.dynamic` up to `DT_NULL`.
    pub fn dynamic(&self) -> Vec<(u64, u64)> {
        let Some(sh) = self.sec(".dynamic") else {
            return Vec::new();
        };
        (0..(sh.size / 16) as usize)
            .map(|i| {
                let o = sh.offset as usize + i * 16;
                (rd64(&self.bytes, o), rd64(&self.bytes, o + 8))
            })
            .take_while(|&(tag, _)| tag != DT_NULL)
            .collect()
    }
}

// ============================================================
// Processes and tool discovery
// ============================================================
pub fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// Per-test scratch directory under the system temp dir. Tests rewrite every file they read.
pub fn test_dir(suite: &str, sub: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(suite).join(sub);
    std::fs::create_dir_all(&dir).expect("create test scratch dir");
    dir
}

/// Run `program args` (retrying a transient `ETXTBSY`); returns `(success, stdout, stderr)`.
pub fn run(program: &str, args: &[&str]) -> (bool, String, String) {
    let mut cmd = Command::new(program);
    cmd.args(args);
    if program == "ld" && args.contains(&"--dynamic-linker=/lib/ld-linux-aarch64.so.1") {
        // A GNU ld reference explicitly using the host loader must also run with
        // host libc. Do not let Nix's ld wrapper append its own glibc to RUNPATH.
        // Explicit -rpath arguments (including the test's DSOs) are unaffected.
        cmd.env("NIX_DONT_SET_RPATH_aarch64_unknown_linux_gnu", "1");
    }
    let out = (0..200)
        .find_map(|attempt| match cmd.output() {
            Ok(o) => Some(o),
            Err(e) if e.raw_os_error() == Some(26) && attempt < 199 => {
                std::thread::sleep(std::time::Duration::from_millis(1));
                None
            }
            Err(e) => panic!("{program}: {e}"),
        })
        .unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// Run `program args`, asserting success; returns its stdout.
pub fn run_ok(program: &str, args: &[&str]) -> String {
    let (ok, stdout, stderr) = run(program, args);
    assert!(ok, "{program} {args:?} failed: {stdout}{stderr}");
    stdout
}

/// The `gpucc-ld` command-line binary under test.
pub const GPUCC_LD: &str = env!("CARGO_BIN_EXE_gpucc-ld");

pub fn gpucc_ld(args: &[&str]) {
    run_ok(GPUCC_LD, args);
}

/// `gpucc-ld args` expected to fail; returns its stderr.
pub fn gpucc_ld_err(args: &[&str]) -> String {
    let (ok, _, stderr) = run(GPUCC_LD, args);
    assert!(!ok, "gpucc-ld {args:?} unexpectedly succeeded");
    stderr
}

fn program_exists(tool: &str) -> bool {
    if Path::new(tool).components().count() > 1 {
        Path::new(tool).is_file()
    } else {
        super::tool_on_path(tool)
    }
}

/// `<store path>/bin` of the nixpkgs attribute `attr` when `nix` can evaluate it offline and
/// the package is already in the store. Never builds or downloads; never runs in a pure sandbox.
fn nix_bin_dir(attr: &str) -> Option<PathBuf> {
    if std::env::var_os("GPUCC_PURE_SANDBOX").is_some() || !super::tool_on_path("nix") {
        return None;
    }
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let installable = format!("nixpkgs#{attr}.outPath");
    let eval = |extra: &[&str]| -> Option<PathBuf> {
        let out = Command::new("nix")
            .args(["--extra-experimental-features", "nix-command flakes"])
            .args(["eval", "--offline", "--raw"])
            .args(extra)
            .arg(&installable)
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let dir = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()).join("bin");
        dir.is_dir().then_some(dir)
    };
    // Prefer the flake's own pinned nixpkgs, then the registry's.
    eval(&["--inputs-from", s(&repo)]).or_else(|| eval(&[]))
}

fn find_program(env_override: &str, candidates: &[&str], nix_attr: Option<&str>) -> Option<String> {
    if let Ok(path) = std::env::var(env_override) {
        return Some(path).filter(|p| program_exists(p));
    }
    if let Some(c) = candidates.iter().find(|c| program_exists(c)) {
        return Some(c.to_string());
    }
    let dir = nix_bin_dir(nix_attr?)?;
    candidates
        .iter()
        .map(|c| dir.join(c).to_string_lossy().into_owned())
        .find(|p| program_exists(p))
}

/// x86-64 C compiler, GNU `ld` and a way to run x86-64 executables (natively or `qemu-x86_64`).
#[derive(Clone)]
pub struct X86Tools {
    pub cc: String,
    pub gnu_ld: Option<String>,
    pub qemu: Option<String>,
    pub can_run: bool,
}

impl X86Tools {
    /// Discovered once per test binary; `None` (with a `[SKIP]` note) without a compiler.
    pub fn find(what: &str) -> Option<Self> {
        static TOOLS: OnceLock<Option<X86Tools>> = OnceLock::new();
        let tools = TOOLS.get_or_init(|| {
            let native = cfg!(target_arch = "x86_64");
            let cc_candidates: &[&str] = if native {
                &["gcc"]
            } else {
                &["x86_64-unknown-linux-gnu-gcc", "x86_64-linux-gnu-gcc"]
            };
            let ld_candidates: &[&str] = if native {
                &["ld.bfd", "ld"]
            } else {
                &["x86_64-unknown-linux-gnu-ld", "x86_64-linux-gnu-ld"]
            };
            let cross_attr = (!native).then_some("pkgsCross.gnu64.stdenv.cc");
            let cc = find_program("GPUCC_X86_64_CC", cc_candidates, cross_attr)?;
            let gnu_ld = find_program("GPUCC_X86_64_LD", ld_candidates, cross_attr);
            let qemu = if native {
                None
            } else {
                find_program("GPUCC_QEMU_X86_64", &["qemu-x86_64"], Some("qemu-user"))
            };
            let can_run = native || qemu.is_some();
            Some(X86Tools {
                cc,
                gnu_ld,
                qemu,
                can_run,
            })
        });
        if tools.is_none() {
            eprintln!("[SKIP] {what}: no x86-64 C compiler (set GPUCC_X86_64_CC)");
        }
        tools.clone()
    }

    pub fn cc(&self, args: &[&str]) {
        run_ok(&self.cc, args);
    }

    pub fn print_file(&self, name: &str) -> PathBuf {
        PathBuf::from(run_ok(&self.cc, &[&format!("--print-file-name={name}")]).trim())
    }

    /// Run `exe args` (under qemu when cross): `(exit code, stdout)`; `None` when it cannot
    /// be run on this host.
    pub fn run(&self, exe: &Path, args: &[&str]) -> Option<(Option<i32>, String)> {
        if !self.can_run {
            eprintln!("[SKIP] {}: qemu-x86_64 not found (set GPUCC_QEMU_X86_64)", exe.display());
            return None;
        }
        let out = match &self.qemu {
            Some(q) => {
                let mut all: Vec<&str> = vec![s(exe)];
                all.extend_from_slice(args);
                Command::new(q)
                    .args(&all)
                    .output()
                    .unwrap_or_else(|e| panic!("run {q} {}: {e}", exe.display()))
            }
            None => super::exec_output_args(exe, args),
        };
        if !out.stderr.is_empty() {
            eprintln!("{} stderr: {}", exe.display(), String::from_utf8_lossy(&out.stderr));
        }
        Some((out.status.code(), String::from_utf8_lossy(&out.stdout).into_owned()))
    }

    /// Arguments linking a glibc executable: `[-pie] crt1.o crti.o <inputs> -lc crtn.o ...`.
    pub fn glibc_link_args(&self, pie: bool, inputs: &[&Path], rpath: &Path, out: &Path) -> Vec<String> {
        let libc_dir = self.print_file("libc.so").parent().unwrap().to_path_buf();
        let crt1 = self.print_file(if pie { "Scrt1.o" } else { "crt1.o" });
        let ld_so = self.print_file("ld-linux-x86-64.so.2");
        let mut args: Vec<String> = Vec::new();
        if pie {
            args.push("-pie".to_string());
        }
        args.push(s(&crt1).to_string());
        args.push(s(&self.print_file("crti.o")).to_string());
        args.extend(inputs.iter().map(|p| s(p).to_string()));
        args.push(format!("-L{}", libc_dir.display()));
        args.push("-lc".to_string());
        args.push(s(&self.print_file("crtn.o")).to_string());
        args.push(format!("-rpath={}", rpath.display()));
        args.push(format!("-rpath={}", libc_dir.display()));
        args.push(format!("--dynamic-linker={}", ld_so.display()));
        args.push("-o".to_string());
        args.push(s(out).to_string());
        args
    }
}

/// Native (host) glibc link line: `[-pie] crt1.o crti.o <inputs> -lc crtn.o ...`, with the FHS
/// AArch64 loader as `PT_INTERP`.
pub fn host_glibc_link_args(pie: bool, inputs: &[&Path], rpath: &Path, out: &Path) -> Vec<String> {
    let print_file =
        |name: &str| PathBuf::from(run_ok("gcc", &[&format!("--print-file-name={name}")]).trim());
    let libc_dir = print_file("libc.so").parent().unwrap().to_path_buf();
    let crt1 = print_file(if pie { "Scrt1.o" } else { "crt1.o" });
    let mut args: Vec<String> = Vec::new();
    if pie {
        args.push("-pie".to_string());
    }
    args.push(s(&crt1).to_string());
    args.push(s(&print_file("crti.o")).to_string());
    args.extend(inputs.iter().map(|p| s(p).to_string()));
    args.push(format!("-L{}", libc_dir.display()));
    args.push("-lc".to_string());
    args.push(s(&print_file("crtn.o")).to_string());
    args.push(format!("-rpath={}", rpath.display()));
    args.push(format!("--dynamic-linker={}", super::FHS_AARCH64_DYNAMIC_LOADER));
    args.push("-o".to_string());
    args.push(s(out).to_string());
    args
}

/// A C toolchain + GNU `ld` + a way to run its executables.
pub struct Toolchain {
    pub suite: &'static str,
    pub tag: &'static str,
    pub x86: bool,
    pub cc: String,
    pub opt: &'static str,
    pub gnu_ld: Option<String>,
    pub x86_tools: Option<X86Tools>,
}

impl Toolchain {
    pub fn host_aarch64(suite: &'static str, test: &str) -> Option<Self> {
        if !cfg!(target_arch = "aarch64") {
            eprintln!("[SKIP] {test}: not an AArch64 host");
            return None;
        }
        if !super::require_host_tools(test, &["gcc", "readelf"]) {
            return None;
        }
        Some(Self {
            suite,
            tag: "aarch64",
            x86: false,
            cc: "gcc".to_string(),
            opt: "-O2",
            gnu_ld: super::tool_on_path("ld").then(|| "ld".to_string()),
            x86_tools: None,
        })
    }

    pub fn x86_64(suite: &'static str, test: &str) -> Option<Self> {
        if !super::require_host_tools(test, &["readelf"]) {
            return None;
        }
        let tools = X86Tools::find(test)?;
        Some(Self {
            suite,
            tag: "x86_64",
            x86: true,
            cc: tools.cc.clone(),
            // (`-O0`: the reference cross compiler miscompiles some `-O2` code.)
            opt: "-O0",
            gnu_ld: tools.gnu_ld.clone(),
            x86_tools: Some(tools),
        })
    }

    pub fn dir(&self, sub: &str) -> PathBuf {
        test_dir(self.suite, &format!("{}-{sub}", self.tag))
    }

    /// Compile `src` into `dir/<name>.o`.
    pub fn compile(&self, dir: &Path, name: &str, src: &str, flags: &[&str]) -> PathBuf {
        let c = dir.join(format!("{name}.c"));
        let o = dir.join(format!("{name}.o"));
        std::fs::write(&c, src).unwrap();
        let mut args = vec![
            self.opt,
            "-fno-stack-protector",
            "-ffunction-sections",
            "-fdata-sections",
            "-fno-ipa-icf",
        ];
        args.extend_from_slice(flags);
        args.extend(["-c", s(&c), "-o", s(&o)]);
        run_ok(&self.cc, &args);
        o
    }

    /// Run `exe args`: `(exit code, stdout)`; `None` when this host cannot run it.
    pub fn run(&self, test: &str, exe: &Path, args: &[&str], dynamic: bool) -> Option<(Option<i32>, String)> {
        match &self.x86_tools {
            Some(tools) => tools.run(exe, args),
            None => {
                if dynamic && !super::require_fhs_dynamic_loader(test) {
                    return None;
                }
                let out = super::exec_output_args(exe, args);
                Some((out.status.code(), String::from_utf8_lossy(&out.stdout).into_owned()))
            }
        }
    }

    pub fn glibc_link_args(&self, pie: bool, inputs: &[&Path], rpath: &Path, out: &Path) -> Vec<String> {
        match &self.x86_tools {
            Some(tools) => tools.glibc_link_args(pie, inputs, rpath, out),
            None => host_glibc_link_args(pie, inputs, rpath, out),
        }
    }
}

pub fn as_strs(v: &[String]) -> Vec<&str> {
    v.iter().map(String::as_str).collect()
}

/// `readelf -SW -lW -rW -d -sW file` (the differential view both linkers are compared in).
pub fn readelf_all(readelf: &str, file: &Path) -> String {
    run_ok(readelf, &["-hSW", "-lW", "-rW", "-d", "-sW", s(file)])
}
