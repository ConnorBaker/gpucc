//! End-to-End Verification for Wave-3 Linker Track D (`gpucc-ld` symbol versioning & dynamic TLS):
//! 1. GNU `ld` version-script parser (`{ global: ...; local: *; };`, named nodes with parents,
//!    comments, quoted literals, `extern "C"` / `extern "C++"` blocks, globs) and GNU `ld`'s
//!    pattern precedence, plus `elf_hash` and the Itanium demangler behind `extern "C++"`.
//! 2. `.gnu.version` / `.gnu.version_d` / `DT_VERSYM` / `DT_VERDEF` / `DT_VERDEFNUM` emission and
//!    `local:` demotion, `--dynamic-list`, `--retain-symbols-file`.
//! 3. `EM_X86_64` General-Dynamic / Local-Dynamic TLS (`R_X86_64_TLSGD`, `R_X86_64_TLSLD`,
//!    `R_X86_64_DTPOFF32` -> `.got` `tls_index` pairs with `R_X86_64_DTPMOD64` / `R_X86_64_DTPOFF64`).
//! 4. `EM_AARCH64` TLS descriptors (`R_AARCH64_TLSDESC_*` -> 16-byte `.got` descriptors with
//!    `R_AARCH64_TLSDESC`, or Local-Exec relaxation inside executables).
//! 5. Live ARM64: `dlopen` + `dlsym` + `dlvsym` of a versioned `.so`, a default `gcc -fPIC`
//!    TLSDESC `.so` `dlopen`ed and exercised from 4 `pthread_create` threads, and TLSDESC inside
//!    `-pie`, non-PIE dynamic and static executables.

mod common;

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use gpucc_ld::demangle::demangle_itanium;
use gpucc_ld::elf::*;
use gpucc_ld::{
    elf_hash, glob_match, link_files, DynamicList, LinkerConfig, OutputKind, VersionScript,
    VersionVerdict,
};

/// Per-test scratch directory. Every test (re)writes all the files it reads, so a directory
/// left over from an earlier run never needs to be cleared.
fn test_dir(sub: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("gpucc-ld-versym-test").join(sub);
    fs::create_dir_all(&dir).expect("create gpucc-ld-versym-test subdir");
    dir
}

fn tool_on_path(tool: &str) -> bool {
    common::tool_on_path(tool)
}

/// Run `readelf <args> <file>`; `None` when `readelf` is not installed.
fn readelf(args: &[&str], file: &Path) -> Option<String> {
    if !tool_on_path("readelf") {
        eprintln!("note: readelf not on PATH; skipping readelf assertions");
        return None;
    }
    let out = Command::new("readelf")
        .args(args)
        .arg(file)
        .output()
        .expect("run readelf");
    assert!(out.status.success(), "readelf failed on {}", file.display());
    assert!(
        out.stderr.is_empty(),
        "readelf reported warnings on {}: {}",
        file.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

// ============================================================
// Minimal In-Memory ELF64 `ET_REL` Builder (Multi-Arch: X86_64 & AArch64)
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

    fn add_section(&mut self, name: &str, sh_type: u32, sh_flags: u64, align: u64, data: Vec<u8>) -> u16 {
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

    /// Symbols must be added locals-first (ELF `sh_info` partitioning).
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
        fn shdr(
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
            shdrs.push(shdr(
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
            shdrs.push(shdr(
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
        shdrs.push(shdr(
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
        shdrs.push(shdr(str_nm, SHT_STRTAB, 0, str_off, strtab.len() as u64, 0, 0, 1, 0));

        let shstr_nm = push_str(&mut shstrtab, ".shstrtab");
        let shstr_off = buf.len() as u64;
        buf.extend_from_slice(&shstrtab);
        shdrs.push(shdr(shstr_nm, SHT_STRTAB, 0, shstr_off, shstrtab.len() as u64, 0, 0, 1, 0));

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

// ============================================================
// Linked-Output Inspection Helpers (independent of the linker's own emit code)
// ============================================================
#[derive(Debug, Clone, Copy)]
struct SecInfo {
    sh_type: u32,
    vma: u64,
    foff: usize,
    size: usize,
    link: u32,
    info: u32,
    entsize: u64,
}

struct OutElf {
    bytes: Vec<u8>,
    secs: HashMap<String, SecInfo>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DynReloc {
    r_offset: u64,
    r_type: u32,
    sym_name: String,
    addend: i64,
}

#[derive(Debug, Clone)]
struct OutSym {
    name: String,
    bind: u8,
    st_type: u8,
    shndx: u16,
    value: u64,
}

impl OutElf {
    fn load(path: &Path) -> Self {
        let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let shoff = read_u64_le(&bytes, 40).unwrap() as usize;
        let shnum = read_u16_le(&bytes, 60).unwrap() as usize;
        let shstrndx = read_u16_le(&bytes, 62).unwrap() as usize;
        let shstr_off = read_u64_le(&bytes, shoff + shstrndx * ELF64_SHDR_SIZE + 24).unwrap() as usize;
        let shstr_sz = read_u64_le(&bytes, shoff + shstrndx * ELF64_SHDR_SIZE + 32).unwrap() as usize;
        let mut secs = HashMap::new();
        for i in 1..shnum {
            let off = shoff + i * ELF64_SHDR_SIZE;
            let name = read_cstr(
                &bytes[shstr_off..shstr_off + shstr_sz],
                read_u32_le(&bytes, off).unwrap() as usize,
            )
            .unwrap()
            .to_string();
            secs.insert(
                name,
                SecInfo {
                    sh_type: read_u32_le(&bytes, off + 4).unwrap(),
                    vma: read_u64_le(&bytes, off + 16).unwrap(),
                    foff: read_u64_le(&bytes, off + 24).unwrap() as usize,
                    size: read_u64_le(&bytes, off + 32).unwrap() as usize,
                    link: read_u32_le(&bytes, off + 40).unwrap(),
                    info: read_u32_le(&bytes, off + 44).unwrap(),
                    entsize: read_u64_le(&bytes, off + 56).unwrap(),
                },
            );
        }
        Self { bytes, secs }
    }

    fn sec(&self, name: &str) -> SecInfo {
        *self
            .secs
            .get(name)
            .unwrap_or_else(|| panic!("output has no section {name}"))
    }

    fn sec_bytes(&self, name: &str) -> &[u8] {
        let s = self.sec(name);
        &self.bytes[s.foff..s.foff + s.size]
    }

    fn syms_of(&self, symtab: &str, strtab: &str) -> Vec<OutSym> {
        let tab = self.sec_bytes(symtab);
        let strs = self.sec_bytes(strtab);
        (0..tab.len() / ELF64_SYM_SIZE)
            .map(|i| {
                let off = i * ELF64_SYM_SIZE;
                OutSym {
                    name: read_cstr(strs, read_u32_le(tab, off).unwrap() as usize)
                        .unwrap()
                        .to_string(),
                    bind: tab[off + 4] >> 4,
                    st_type: tab[off + 4] & 0xf,
                    shndx: read_u16_le(tab, off + 6).unwrap(),
                    value: read_u64_le(tab, off + 8).unwrap(),
                }
            })
            .collect()
    }

    fn dynsyms(&self) -> Vec<OutSym> {
        self.syms_of(".dynsym", ".dynstr")
    }

    fn relocs_of(&self, sec_name: &str) -> Vec<DynReloc> {
        if !self.secs.contains_key(sec_name) {
            return Vec::new();
        }
        let dynsyms = self.dynsyms();
        let tab = self.sec_bytes(sec_name);
        (0..tab.len() / ELF64_RELA_SIZE)
            .map(|i| {
                let off = i * ELF64_RELA_SIZE;
                let info = read_u64_le(tab, off + 8).unwrap();
                DynReloc {
                    r_offset: read_u64_le(tab, off).unwrap(),
                    r_type: info as u32,
                    sym_name: dynsyms[(info >> 32) as usize].name.clone(),
                    addend: read_i64_le(tab, off + 16).unwrap(),
                }
            })
            .collect()
    }

    fn rela_dyn(&self) -> Vec<DynReloc> {
        self.relocs_of(".rela.dyn")
    }

    /// Value of the first `.dynamic` entry tagged `tag`.
    fn dyn_tag(&self, tag: u64) -> Option<u64> {
        let tab = self.sec_bytes(".dynamic");
        (0..tab.len() / ELF64_DYN_SIZE)
            .map(|i| {
                (
                    read_u64_le(tab, i * ELF64_DYN_SIZE).unwrap(),
                    read_u64_le(tab, i * ELF64_DYN_SIZE + 8).unwrap(),
                )
            })
            .take_while(|&(t, _)| t != DT_NULL)
            .find(|&(t, _)| t == tag)
            .map(|(_, v)| v)
    }

    /// The 8-byte word stored at virtual address `vma` inside section `sec_name`.
    fn word_at(&self, sec_name: &str, vma: u64) -> u64 {
        let s = self.sec(sec_name);
        assert!(vma >= s.vma && vma + 8 <= s.vma + s.size as u64, "{vma:#x} outside {sec_name}");
        read_u64_le(&self.bytes, s.foff + (vma - s.vma) as usize).unwrap()
    }

    fn u32_at(&self, sec_name: &str, sec_off: usize) -> u32 {
        read_u32_le(&self.bytes, self.sec(sec_name).foff + sec_off).unwrap()
    }
}

// ============================================================
// 1. Version-Script Parser, Globs, Precedence, `elf_hash`
// ============================================================
#[test]
fn test_version_script_parser_anonymous_named_comments_extern_blocks_and_errors() {
    // Anonymous node (libtool `-export-symbols` / NCCL style).
    let anon = VersionScript::parse("anon.map", b"{ global: nccl*; pnccl*; local: *; };").unwrap();
    assert!(anon.is_anonymous());
    assert_eq!(anon.nodes.len(), 1);
    assert_eq!(anon.nodes[0].globals.len(), 2);
    assert_eq!(anon.nodes[0].globals[0].pattern, "nccl*");
    assert!(!anon.nodes[0].globals[0].is_literal);
    assert_eq!(anon.nodes[0].locals.len(), 1);
    assert!(anon.nodes[0].locals[0].is_star());

    // Named nodes with `/* */` and `#` comments, a parent dependency, a quoted literal that
    // would otherwise be a glob, `extern "C"` / `extern "C++"` blocks, and a final pattern
    // without its `;`.
    let text = br#"
/* NCCL public ABI */
NCCL_2.0 {
  global:
    ncclCommInitRank;   # exact
    ncclAllReduce;
    "literal*star";
    extern "C" { c_block_sym; c_glob_? };
    extern "C++" {
      "nccl::Comm::init(int)";
      nccl::detail::*;
    };
  local:
    *;
};
NCCL_2.4 { global: ncclGroupStart; ncclGroup[E-F]* } NCCL_2.0;
NCCL_3.0 { } NCCL_2.4 NCCL_2.0;
"#;
    let named = VersionScript::parse("nccl.map", text).unwrap();
    assert!(!named.is_anonymous());
    let names: Vec<&str> = named.nodes.iter().map(|n| n.name.as_str()).collect();
    assert_eq!(names, ["NCCL_2.0", "NCCL_2.4", "NCCL_3.0"]);
    assert!(named.nodes[0].parents.is_empty());
    assert_eq!(named.nodes[1].parents, ["NCCL_2.0"]);
    assert_eq!(named.nodes[2].parents, ["NCCL_2.4", "NCCL_2.0"]);

    let g0 = &named.nodes[0].globals;
    let pats: Vec<(&str, bool, bool)> = g0
        .iter()
        .map(|p| (p.pattern.as_str(), p.is_literal, p.is_cxx))
        .collect();
    assert_eq!(
        pats,
        [
            ("ncclCommInitRank", true, false),
            ("ncclAllReduce", true, false),
            ("literal*star", true, false),
            ("c_block_sym", true, false),
            ("c_glob_?", false, false),
            ("nccl::Comm::init(int)", true, true),
            ("nccl::detail::*", false, true),
        ]
    );
    assert_eq!(named.nodes[1].globals.len(), 2);
    assert_eq!(named.nodes[1].globals[1].pattern, "ncclGroup[E-F]*");
    assert!(named.nodes[2].globals.is_empty() && named.nodes[2].locals.is_empty());

    // Sections may be repeated, and `global` / `local` are ordinary names unless followed by ':'.
    let mixed = VersionScript::parse("m.map", b"V1 { local: hid; global: a; local: b; global; };").unwrap();
    let globals: Vec<&str> = mixed.nodes[0].globals.iter().map(|p| p.pattern.as_str()).collect();
    let locals: Vec<&str> = mixed.nodes[0].locals.iter().map(|p| p.pattern.as_str()).collect();
    assert_eq!(globals, ["a"]);
    assert_eq!(locals, ["hid", "b", "global"]);

    // Malformed scripts are rejected with a diagnostic naming the script.
    let expect_err = |text: &str, needle: &str| {
        let err = VersionScript::parse("bad.map", text.as_bytes())
            .expect_err(text)
            .to_string();
        assert!(
            err.contains("bad.map") && err.contains(needle),
            "script {text:?}: error {err:?} should mention {needle:?}"
        );
    };
    expect_err("", "no version node");
    expect_err("V1 { global: a; }", "expected ';' after version node 'V1'");
    expect_err("V1 { global: a;", "missing closing '}'");
    expect_err("V1 { a; }; V1 { b; };", "duplicate version node 'V1'");
    expect_err("V2 { a; } V1;", "undefined version 'V1'");
    expect_err("V1 { a; } V1;", "depends on itself");
    expect_err("{ a; }; V1 { b; };", "anonymous version node cannot be combined");
    expect_err("{ a; } V1;", "anonymous version node cannot have a parent");
    expect_err("V1 { a b; };", "expected ';' after a symbol pattern");
    expect_err("V1 { /* open", "unterminated /* ... */ comment");
    expect_err("V1 { \"open; };", "unterminated quoted string");
    expect_err("V1 { extern \"Java\" { a; }; };", "unsupported language");
    expect_err("V1 { extern \"C++\" { a;", "unterminated extern");

    // `--dynamic-list` shares the pattern grammar.
    let dl = DynamicList::parse("dyn.list", b"{ keep_me; keep_glob_*; extern \"C++\" { \"ns::f()\"; }; };").unwrap();
    assert_eq!(dl.patterns.len(), 3);
    assert!(dl.matches("keep_me") && dl.matches("keep_glob_x") && dl.matches("_ZN2ns1fEv"));
    assert!(!dl.matches("other") && !dl.matches("_ZN2ns1gEv"));
    assert!(DynamicList::parse("dyn.list", b"{ local: a; };").is_err());
    assert!(DynamicList::parse("dyn.list", b"V1 { a; };").is_err());
}

#[test]
fn test_glob_elf_hash_and_gnu_ld_version_pattern_precedence() {
    // `fnmatch`-style globs.
    for (pat, text, want) in [
        ("*", "", true),
        ("*", "anything", true),
        ("foo*", "foo", true),
        ("foo*", "foobar", true),
        ("foo*", "fo", false),
        ("*bar*", "xxbarxx", true),
        ("*bar*", "xxbaxrx", false),
        ("foo?", "foo1", true),
        ("foo?", "foo", false),
        ("foo?", "foo12", false),
        ("a*b*c", "a__b__c", true),
        ("a*b*c", "a__b__", false),
        ("*a*a*a", "aaa", true),
        ("*a*a*a", "aa", false),
        ("nccl[A-C]*", "ncclBroadcast", true),
        ("nccl[A-C]*", "ncclReduce", false),
        ("x[!0-9]", "xa", true),
        ("x[!0-9]", "x5", false),
        ("x[^0-9]", "x5", false),
        ("x[]]", "x]", true),
        ("lit\\*", "lit*", true),
        ("lit\\*", "litx", false),
        ("std::*", "std::vector", true),
    ] {
        assert_eq!(
            glob_match(pat.as_bytes(), text.as_bytes()),
            want,
            "glob_match({pat:?}, {text:?})"
        );
    }

    // ELF SysV hash: reference values printed by `objdump -p` for glibc's version definitions.
    assert_eq!(elf_hash(b""), 0);
    assert_eq!(elf_hash(b"GLIBC_2.17"), 0x0696_9197);
    assert_eq!(elf_hash(b"GLIBC_2.18"), 0x0696_9198);
    assert_eq!(elf_hash(b"NCCL_2.0"), 0x0782_2230);
    assert_eq!(elf_hash(b"NCCL_2.4"), 0x0782_2234);
    assert_eq!(elf_hash(b"libnccl.so.2"), 0x0eda_1682);

    use VersionVerdict::{Global, Local, Unmatched};
    let nccl = VersionScript::parse(
        "nccl.map",
        b"NCCL_2.0 { global: nccl_public_*; local: *; }; NCCL_2.4 { global: nccl_v2_*; } NCCL_2.0;",
    )
    .unwrap();
    assert_eq!(nccl.classify("nccl_public_add"), Global { node_idx: 0 });
    assert_eq!(nccl.classify("nccl_v2_sub"), Global { node_idx: 1 });
    assert_eq!(nccl.classify("internal_secret_helper"), Local { node_idx: 0 });

    // An exact name beats any glob, in either direction.
    let s = VersionScript::parse(
        "p.map",
        b"V1 { global: api_*; local: api_private; hidden_*; };
          V2 { global: hidden_but_exported; api_v2_*; };
          V3 { global: *; };",
    )
    .unwrap();
    assert_eq!(s.classify("api_open"), Global { node_idx: 0 });
    assert_eq!(s.classify("api_private"), Local { node_idx: 0 });
    assert_eq!(s.classify("hidden_x"), Local { node_idx: 0 });
    assert_eq!(s.classify("hidden_but_exported"), Global { node_idx: 1 });
    // Among non-`*` globs the last matching node wins; a non-`*` glob beats `*`.
    assert_eq!(s.classify("api_v2_new"), Global { node_idx: 1 });
    assert_eq!(s.classify("unrelated"), Global { node_idx: 2 });

    // A non-`*` `local:` glob beats `global: *`; `global: *` beats `local: *`.
    let t = VersionScript::parse("t.map", b"{ global: *; local: priv_*; };").unwrap();
    assert_eq!(t.classify("priv_x"), Local { node_idx: 0 });
    assert_eq!(t.classify("pub_x"), Global { node_idx: 0 });
    let u = VersionScript::parse("u.map", b"{ local: *; global: *; };").unwrap();
    assert_eq!(u.classify("whatever"), Global { node_idx: 0 });

    // No pattern at all: the symbol keeps its default treatment.
    let v = VersionScript::parse("v.map", b"V1 { global: only_this; };").unwrap();
    assert_eq!(v.classify("only_this"), Global { node_idx: 0 });
    assert_eq!(v.classify("something_else"), Unmatched);

    // `extern "C++"` patterns see the demangled name; plain patterns see the mangled one.
    let cxx = VersionScript::parse(
        "cxx.map",
        br#"CXX_1 {
              global:
                extern "C++" {
                  "nccl::init()";
                  nccl::Comm::*;
                  "vtable for nccl::Comm";
                  "typeinfo for nccl::Comm";
                };
                _ZN4nccl8mangled1Ev;
              local: *;
            };"#,
    )
    .unwrap();
    assert_eq!(cxx.classify("_ZN4nccl4initEv"), Global { node_idx: 0 });
    assert_eq!(cxx.classify("_ZN4nccl4CommC1Ei"), Global { node_idx: 0 });
    assert_eq!(cxx.classify("_ZNK4nccl4Comm4rankEv"), Global { node_idx: 0 });
    assert_eq!(cxx.classify("_ZTVN4nccl4CommE"), Global { node_idx: 0 });
    assert_eq!(cxx.classify("_ZTIN4nccl4CommE"), Global { node_idx: 0 });
    assert_eq!(cxx.classify("_ZN4nccl8mangled1Ev"), Global { node_idx: 0 });
    assert_eq!(cxx.classify("_ZN4nccl4initEi"), Local { node_idx: 0 });
    assert_eq!(cxx.classify("_ZN4nccl6detail6helperEv"), Local { node_idx: 0 });
    assert_eq!(cxx.classify("plain_c_symbol"), Local { node_idx: 0 });
}

#[test]
fn test_itanium_demangler_matches_cxxfilt_and_never_guesses() {
    for (mangled, want) in [
        ("_ZN4nccl4initEv", "nccl::init()"),
        ("_ZN4nccl4CommC1Ei", "nccl::Comm::Comm(int)"),
        ("_ZN4nccl4CommD0Ev", "nccl::Comm::~Comm()"),
        ("_ZNK4nccl4Comm4rankEv", "nccl::Comm::rank() const"),
        ("_ZTVN4nccl4CommE", "vtable for nccl::Comm"),
        ("_ZTIN4nccl4CommE", "typeinfo for nccl::Comm"),
        ("_ZTSN4nccl4CommE", "typeinfo name for nccl::Comm"),
        ("_Z3fooPKcRKSsm", "foo(char const*, std::string const&, unsigned long)"),
        ("_Z3barIiET_S0_", "int bar<int>(int)"),
        ("_Z3bazIiEvT_S0_", "void baz<int>(int, int)"),
        ("_ZN3FooIiE3bazEPS0_", "Foo<int>::baz(Foo<int>*)"),
        ("_ZSt4cout", "std::cout"),
        ("_Znwm", "operator new(unsigned long)"),
        ("_ZN1AplERKS_", "A::operator+(A const&)"),
        (
            "_ZNSt6vectorIiSaIiEE9push_backERKi",
            "std::vector<int, std::allocator<int> >::push_back(int const&)",
        ),
        ("_ZNSsC1Ev", "std::basic_string<char, std::char_traits<char>, std::allocator<char> >::basic_string()"),
        ("_ZNKSs4sizeEv", "std::string::size() const"),
        (
            "_ZNKSt3_V214error_category10_M_messageB5cxx11Ei",
            "std::_V2::error_category::_M_message[abi:cxx11](int) const",
        ),
        ("_ZN12_GLOBAL__N_13fooEv", "(anonymous namespace)::foo()"),
        ("_ZThn16_N3Foo3barEv", "non-virtual thunk to Foo::bar()"),
    ] {
        assert_eq!(demangle_itanium(mangled).as_deref(), Some(want), "{mangled}");
    }
    // Not mangled names, truncated names, and constructs outside the demangler's scope yield
    // `None` (the caller then matches the raw name) instead of a guess.
    for sym in [
        "plain_c_symbol",
        "_Z",
        "_ZN4nccl4init",      // truncated nested name
        "_Z3fooQ",            // trailing garbage
        "_ZN3foo3barEv.cold", // compiler clone suffix
        "_Z3fooPFvvE",        // function-pointer parameter
        "_Z3fooA4_i",         // array parameter
        "_ZZ4mainE1x",        // local name
        "_Z3fooIJicEEvDpT_",  // parameter pack
    ] {
        assert_eq!(demangle_itanium(sym), None, "{sym}");
    }
    // Data symbols carry no parameter list.
    assert_eq!(demangle_itanium("_Z3foo").as_deref(), Some("foo"));
    assert_eq!(demangle_itanium("_ZN4nccl4initE").as_deref(), Some("nccl::init"));

    // Oracle: every exported libstdc++ symbol this demangler accepts must print exactly what
    // GNU `c++filt --no-verbose` (the spelling GNU `ld` matches version scripts against) prints.
    let libstdcxx = Command::new("gcc")
        .arg("--print-file-name=libstdc++.so.6")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| PathBuf::from(String::from_utf8_lossy(&o.stdout).trim()))
        .filter(|p| p.is_file());
    let Some(libstdcxx) = libstdcxx else {
        eprintln!("note: libstdc++.so.6 not found; skipping the c++filt oracle");
        return;
    };
    if !tool_on_path("nm") || !tool_on_path("c++filt") {
        eprintln!("note: nm / c++filt not on PATH; skipping the c++filt oracle");
        return;
    }
    let nm = Command::new("nm")
        .args(["-D", "--defined-only"])
        .arg(&libstdcxx)
        .output()
        .expect("run nm");
    assert!(nm.status.success());
    let mut mangled: Vec<String> = String::from_utf8_lossy(&nm.stdout)
        .lines()
        .filter_map(|l| l.split_whitespace().nth(2))
        .map(|s| s.split('@').next().unwrap_or(s).to_string())
        .filter(|s| s.starts_with("_Z"))
        .collect();
    mangled.sort_unstable();
    mangled.dedup();
    assert!(mangled.len() > 1000, "expected thousands of libstdc++ exports");

    let dir = test_dir("demangle_oracle");
    let list_path = dir.join("mangled.txt");
    fs::write(&list_path, mangled.join("\n") + "\n").unwrap();
    let filt = Command::new("c++filt")
        .arg("--no-verbose")
        .stdin(fs::File::open(&list_path).unwrap())
        .output()
        .expect("run c++filt");
    assert!(filt.status.success());
    let reference: Vec<String> = String::from_utf8_lossy(&filt.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(reference.len(), mangled.len());

    let mut accepted = 0usize;
    for (sym, want) in mangled.iter().zip(&reference) {
        if let Some(got) = demangle_itanium(sym) {
            assert_eq!(&got, want, "demangle_itanium({sym}) disagrees with c++filt");
            accepted += 1;
        }
    }
    eprintln!(
        "demangler oracle: {accepted} of {} libstdc++ exports demangled identically to c++filt",
        mangled.len()
    );
    assert!(
        accepted * 10 >= mangled.len() * 9,
        "demangler covers only {accepted} of {} libstdc++ exports",
        mangled.len()
    );
}

// ============================================================
// 2. `--dynamic-list` & `--retain-symbols-file` (CLI, `EM_X86_64` object built in memory)
// ============================================================
#[test]
fn test_dynamic_list_and_retain_symbols_file_cli() {
    let dir = test_dir("dynlist_retain");
    let cli_bin = env!("CARGO_BIN_EXE_gpucc-ld");

    // `.data`: two pointers, `&listed_sym` and `&unlisted_sym`, both default-visibility globals
    // defined by this very library.
    let mut b = ObjBuilder::new(EM_X86_64);
    let s_data = b.add_section(".data", SHT_PROGBITS, SHF_ALLOC | SHF_WRITE, 8, vec![0u8; 32]);
    let sym_listed = b.add_symbol("listed_sym", STB_GLOBAL, STT_OBJECT, STV_DEFAULT, s_data, 16, 8);
    let sym_unlisted =
        b.add_symbol("unlisted_sym", STB_GLOBAL, STT_OBJECT, STV_DEFAULT, s_data, 24, 8);
    b.add_rela(s_data, 0, sym_listed, R_X86_64_64, 0);
    b.add_rela(s_data, 8, sym_unlisted, R_X86_64_64, 0);
    let obj = dir.join("ptrs.o");
    fs::write(&obj, b.finish()).unwrap();

    let link = |extra: &[&str], out: &Path| {
        let res = Command::new(cli_bin)
            .args(["-shared", obj.to_str().unwrap(), "-o", out.to_str().unwrap()])
            .args(extra)
            .output()
            .unwrap();
        assert!(
            res.status.success(),
            "gpucc-ld {extra:?} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        OutElf::load(out)
    };
    let symbolic = |elf: &OutElf| -> Vec<(u32, String)> {
        elf.rela_dyn()
            .into_iter()
            .map(|r| (r.r_type, r.sym_name))
            .collect()
    };

    // Baseline: both pointers are preemptible symbolic relocations.
    let plain = link(&[], &dir.join("libplain.so"));
    assert_eq!(
        symbolic(&plain),
        [
            (R_X86_64_64, "listed_sym".to_string()),
            (R_X86_64_64, "unlisted_sym".to_string())
        ]
    );

    // `--dynamic-list`: only `listed_*` stays preemptible; `unlisted_sym` binds locally
    // (`R_X86_64_RELATIVE`) but is still exported.
    let list = dir.join("dyn.list");
    fs::write(&list, "{ listed_*; };\n").unwrap();
    for (form, out_name) in [
        (vec![format!("--dynamic-list={}", list.display())], "libdl_eq.so"),
        (vec!["--dynamic-list".to_string(), list.display().to_string()], "libdl_sp.so"),
    ] {
        let args: Vec<&str> = form.iter().map(String::as_str).collect();
        let elf = link(&args, &dir.join(out_name));
        let relocs = elf.rela_dyn();
        assert_eq!(relocs.len(), 2);
        let data_vma = elf.sec(".data").vma;
        let rel = relocs.iter().find(|r| r.r_type == R_X86_64_RELATIVE).expect("RELATIVE");
        assert_eq!(rel.r_offset, data_vma + 8);
        assert_eq!(rel.addend as u64, data_vma + 24, "RELATIVE addend = &unlisted_sym");
        assert_eq!(elf.dyn_tag(DT_RELACOUNT), Some(1));
        let abs = relocs.iter().find(|r| r.r_type == R_X86_64_64).expect("R_X86_64_64");
        assert_eq!((abs.r_offset, abs.sym_name.as_str()), (data_vma, "listed_sym"));
        let exported: Vec<String> = elf.dynsyms().into_iter().map(|s| s.name).collect();
        assert!(exported.contains(&"listed_sym".to_string()));
        assert!(exported.contains(&"unlisted_sym".to_string()));
    }

    // `--retain-symbols-file`: `.symtab` keeps only the listed names; `.dynsym` is unaffected.
    let retain = dir.join("retain.txt");
    fs::write(&retain, "unlisted_sym\nnot_a_real_symbol\n").unwrap();
    for (form, out_name) in [
        (vec![format!("--retain-symbols-file={}", retain.display())], "libret_eq.so"),
        (vec!["--retain-symbols-file".to_string(), retain.display().to_string()], "libret_sp.so"),
    ] {
        let args: Vec<&str> = form.iter().map(String::as_str).collect();
        let elf = link(&args, &dir.join(out_name));
        let symtab: Vec<String> = elf
            .syms_of(".symtab", ".strtab")
            .into_iter()
            .map(|s| s.name)
            .filter(|n| !n.is_empty())
            .collect();
        assert_eq!(symtab, ["unlisted_sym"]);
        assert_eq!(elf.dynsyms().len(), 3, "STN_UNDEF + both exported symbols");
    }
    let full: Vec<String> = plain
        .syms_of(".symtab", ".strtab")
        .into_iter()
        .map(|s| s.name)
        .collect();
    assert!(full.contains(&"listed_sym".to_string()) && full.contains(&"unlisted_sym".to_string()));

    // A missing or malformed control file is a hard error, not a silently ignored option.
    let bad = dir.join("bad.map");
    fs::write(&bad, "V1 { global: a; }\n").unwrap();
    for args in [
        vec![format!("--version-script={}", bad.display())],
        vec![format!("--version-script={}", dir.join("does-not-exist.map").display())],
        vec!["--version-script".to_string()],
    ] {
        let res = Command::new(cli_bin)
            .args(["-shared", obj.to_str().unwrap(), "-o", dir.join("libbad.so").to_str().unwrap()])
            .args(&args)
            .output()
            .unwrap();
        assert!(!res.status.success(), "gpucc-ld {args:?} must fail");
        assert!(String::from_utf8_lossy(&res.stderr).contains("gpucc-ld: error:"));
    }
}

// ============================================================
// 3. `EM_X86_64` `-shared` General-Dynamic / Local-Dynamic TLS + `--version-script`
// ============================================================
/// `data16 lea sym@tlsgd(%rip), %rdi; data16 data16 rex.W call __tls_get_addr@PLT; ret`
/// (17 bytes; `R_X86_64_TLSGD` at `+4`, `R_X86_64_PLT32` at `+12`).
fn x86_tlsgd_sequence() -> Vec<u8> {
    let mut code = vec![0x66, 0x48, 0x8d, 0x3d, 0, 0, 0, 0];
    code.extend_from_slice(&[0x66, 0x66, 0x48, 0xe8, 0, 0, 0, 0]);
    code.push(0xc3);
    code
}

#[test]
fn test_x86_64_shared_tlsgd_tlsld_dtpmod_dtpoff_and_version_script_readelf_verified() {
    let dir = test_dir("x86_64_tlsgd_versym");

    // `.text`:
    //   +0   x86_gd_pub:    TLSGD x86_tls_pub     (exported, preemptible)
    //   +17  x86_gd_hidden: TLSGD x86_tls_hidden  (hidden by the version script's `local: *`)
    //   +34  x86_gd_static: TLSGD x86_tls_static  (`STB_LOCAL`)
    //   +51  x86_ld_static: lea x86_tls_static@tlsld(%rip), %rdi; call __tls_get_addr@PLT;
    //                       lea x86_tls_static@dtpoff(%rax), %rax; ret
    let mut code = Vec::new();
    for _ in 0..3 {
        code.extend_from_slice(&x86_tlsgd_sequence());
    }
    code.extend_from_slice(&[0x48, 0x8d, 0x3d, 0, 0, 0, 0]);
    code.extend_from_slice(&[0xe8, 0, 0, 0, 0]);
    code.extend_from_slice(&[0x48, 0x8d, 0x80, 0, 0, 0, 0]);
    code.push(0xc3);
    assert_eq!(code.len(), 71);

    let mut b = ObjBuilder::new(EM_X86_64);
    let s_text = b.add_section(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 16, code);
    // `.tdata` (16 bytes) then `.tbss` (16 bytes): module TLS offsets 0, 8 and 16 + 8 = 24.
    let mut tdata = 0x1111u64.to_le_bytes().to_vec();
    tdata.extend_from_slice(&0x2222u64.to_le_bytes());
    let s_tdata = b.add_section(".tdata", SHT_PROGBITS, SHF_ALLOC | SHF_WRITE | SHF_TLS, 8, tdata);
    let s_tbss = b.add_section(".tbss", SHT_NOBITS, SHF_ALLOC | SHF_WRITE | SHF_TLS, 8, vec![0; 16]);

    let sym_static = b.add_symbol("x86_tls_static", STB_LOCAL, STT_TLS, STV_DEFAULT, s_tbss, 8, 8);
    b.add_symbol("x86_gd_pub", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_text, 0, 17);
    b.add_symbol("x86_gd_hidden", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_text, 17, 17);
    b.add_symbol("x86_gd_static", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_text, 34, 17);
    b.add_symbol("x86_ld_static", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_text, 51, 20);
    let sym_pub = b.add_symbol("x86_tls_pub", STB_GLOBAL, STT_TLS, STV_DEFAULT, s_tdata, 0, 8);
    let sym_hidden = b.add_symbol("x86_tls_hidden", STB_GLOBAL, STT_TLS, STV_DEFAULT, s_tdata, 8, 8);
    let sym_tga = b.add_symbol("__tls_get_addr", STB_GLOBAL, STT_NOTYPE, STV_DEFAULT, SHN_UNDEF, 0, 0);

    for (base, sym) in [(0u64, sym_pub), (17, sym_hidden), (34, sym_static)] {
        b.add_rela(s_text, base + 4, sym, R_X86_64_TLSGD, -4);
        b.add_rela(s_text, base + 12, sym_tga, R_X86_64_PLT32, -4);
    }
    b.add_rela(s_text, 51 + 3, sym_static, R_X86_64_TLSLD, -4);
    b.add_rela(s_text, 51 + 8, sym_tga, R_X86_64_PLT32, -4);
    b.add_rela(s_text, 51 + 15, sym_static, R_X86_64_DTPOFF32, 0);

    let obj_path = dir.join("x86tls.o");
    let so_path = dir.join("libx86tls.so");
    fs::write(&obj_path, b.finish()).unwrap();

    let script = VersionScript::parse(
        "x86.map",
        b"X86VER_1.0 { global: x86_gd_*; x86_tls_pub; local: *; };
          X86VER_1.1 { global: x86_ld_*; } X86VER_1.0;",
    )
    .unwrap();
    link_files(
        &[&obj_path],
        &so_path,
        &LinkerConfig {
            output_kind: OutputKind::SharedLib,
            soname: Some("libx86tls.so.1".to_string()),
            version_script: Some(script),
            ..LinkerConfig::default()
        },
    )
    .expect("link EM_X86_64 libx86tls.so with TLSGD/TLSLD");

    let elf = OutElf::load(&so_path);
    let text = elf.sec(".text");
    let got = elf.sec(".got");
    assert_eq!(got.size, 4 * 16, "one 16-byte tls_index pair per TLSGD symbol + one for TLSLD");

    // Each `lea ...(%rip), %rdi` displacement (addend -4) must address its `.got` pair.
    let pair_of = |site_off: u64| -> u64 {
        let disp = elf.u32_at(".text", site_off as usize) as i32 as i64;
        let pair = (text.vma as i64 + site_off as i64 + 4 + disp) as u64;
        assert!(
            pair >= got.vma && pair + 16 <= got.vma + got.size as u64 && (pair - got.vma) % 16 == 0,
            "lea at .text+{site_off:#x} addresses {pair:#x}, not a .got pair"
        );
        pair
    };
    let pair_pub = pair_of(4);
    let pair_hidden = pair_of(17 + 4);
    let pair_static = pair_of(34 + 4);
    let pair_ld = pair_of(51 + 3);
    let mut pairs = [pair_pub, pair_hidden, pair_static, pair_ld];
    pairs.sort_unstable();
    assert!(pairs.windows(2).all(|w| w[0] != w[1]), "four distinct .got pairs");

    // `.rela.dyn`: `DTPMOD64` on every pair's first qword; `DTPOFF64` only for the exported
    // (preemptible) symbol. Local / hidden symbols use `r_sym = 0` plus a link-time offset.
    let relocs = elf.rela_dyn();
    let find = |r_offset: u64| -> Vec<&DynReloc> {
        relocs.iter().filter(|r| r.r_offset == r_offset).collect()
    };
    let expect_one = |r_offset: u64, r_type: u32, sym: &str, addend: i64| {
        let hits = find(r_offset);
        assert_eq!(hits.len(), 1, "exactly one relocation at {r_offset:#x}: {hits:?}");
        assert_eq!(
            (hits[0].r_type, hits[0].sym_name.as_str(), hits[0].addend),
            (r_type, sym, addend),
            "relocation at {r_offset:#x}"
        );
    };
    expect_one(pair_pub, R_X86_64_DTPMOD64, "x86_tls_pub", 0);
    expect_one(pair_pub + 8, R_X86_64_DTPOFF64, "x86_tls_pub", 0);
    expect_one(pair_hidden, R_X86_64_DTPMOD64, "", 0);
    assert!(find(pair_hidden + 8).is_empty());
    expect_one(pair_static, R_X86_64_DTPMOD64, "", 0);
    assert!(find(pair_static + 8).is_empty());
    expect_one(pair_ld, R_X86_64_DTPMOD64, "", 0);
    assert!(find(pair_ld + 8).is_empty());
    assert_eq!(relocs.len(), 5);

    // Statically filled `tls_index.ti_offset` words (module-relative TLS offsets).
    assert_eq!(elf.word_at(".got", pair_hidden + 8), 8, "x86_tls_hidden @ .tdata+8");
    assert_eq!(elf.word_at(".got", pair_static + 8), 24, "x86_tls_static @ .tbss+8");
    assert_eq!(elf.word_at(".got", pair_ld + 8), 0);
    for pair in [pair_pub, pair_hidden, pair_static, pair_ld] {
        assert_eq!(elf.word_at(".got", pair), 0, "module ID is assigned by ld.so");
    }
    // `lea x86_tls_static@dtpoff(%rax), %rax`
    assert_eq!(elf.u32_at(".text", 51 + 15), 24);

    // `__tls_get_addr` is imported through the PLT.
    let plt_relocs = elf.relocs_of(".rela.plt");
    assert_eq!(plt_relocs.len(), 1);
    assert_eq!(
        (plt_relocs[0].r_type, plt_relocs[0].sym_name.as_str()),
        (R_X86_64_JUMP_SLOT, "__tls_get_addr")
    );
    // General-Dynamic needs no static TLS, so the library stays freely `dlopen`able.
    assert_eq!(elf.dyn_tag(DT_FLAGS).unwrap_or(0) & DF_STATIC_TLS, 0);

    // Symbol versions: `.gnu.version` is parallel to `.dynsym`; hidden symbols are absent.
    let dynsyms = elf.dynsyms();
    let versym = elf.sec_bytes(".gnu.version");
    assert_eq!(versym.len(), dynsyms.len() * 2);
    let ver_of = |name: &str| -> Option<u16> {
        dynsyms
            .iter()
            .position(|s| s.name == name)
            .map(|i| read_u16_le(versym, i * 2).unwrap())
    };
    assert_eq!(ver_of("x86_gd_pub"), Some(2));
    assert_eq!(ver_of("x86_gd_hidden"), Some(2));
    assert_eq!(ver_of("x86_gd_static"), Some(2));
    assert_eq!(ver_of("x86_tls_pub"), Some(2));
    assert_eq!(ver_of("x86_ld_static"), Some(3));
    assert_eq!(ver_of("__tls_get_addr"), Some(1), "an import is unversioned (VER_NDX_GLOBAL)");
    assert_eq!(ver_of("x86_tls_hidden"), None, "local: * removes it from .dynsym");
    assert_eq!(read_u16_le(versym, 0).unwrap(), 0);
    let tls_pub = dynsyms.iter().find(|s| s.name == "x86_tls_pub").unwrap();
    assert_eq!((tls_pub.st_type, tls_pub.value), (STT_TLS, 0));

    let vs = elf.sec(".gnu.version");
    let vd = elf.sec(".gnu.version_d");
    let dynsym_sec = elf.sec(".dynsym");
    assert_eq!((vs.sh_type, vs.entsize), (SHT_GNU_VERSYM, 2));
    assert_eq!(vd.sh_type, SHT_GNU_VERDEF);
    assert_eq!(vd.info, 3, "base + 2 named version definitions");
    assert_eq!(elf.dyn_tag(DT_VERSYM), Some(vs.vma));
    assert_eq!(elf.dyn_tag(DT_VERDEF), Some(vd.vma));
    assert_eq!(elf.dyn_tag(DT_VERDEFNUM), Some(3));
    assert_eq!(elf.dyn_tag(DT_SYMTAB), Some(dynsym_sec.vma));
    // `sh_link`: `.gnu.version` -> `.dynsym`, `.gnu.version_d` -> `.dynstr` (found via `.dynsym`).
    assert_eq!(vd.link, dynsym_sec.link);
    assert_ne!(vs.link, vd.link);

    // Walk the `Elf64_Verdef` chain by hand.
    let vdb = elf.sec_bytes(".gnu.version_d");
    let dynstr = elf.sec_bytes(".dynstr");
    let mut defs = Vec::new();
    let mut off = 0usize;
    loop {
        assert_eq!(read_u16_le(vdb, off).unwrap(), 1, "vd_version");
        let flags = read_u16_le(vdb, off + 2).unwrap();
        let ndx = read_u16_le(vdb, off + 4).unwrap();
        let cnt = read_u16_le(vdb, off + 6).unwrap() as usize;
        let hash = read_u32_le(vdb, off + 8).unwrap();
        let mut aux = off + read_u32_le(vdb, off + 12).unwrap() as usize;
        let mut names = Vec::new();
        for _ in 0..cnt {
            names.push(read_cstr(dynstr, read_u32_le(vdb, aux).unwrap() as usize).unwrap().to_string());
            aux += read_u32_le(vdb, aux + 4).unwrap() as usize;
        }
        assert_eq!(hash, elf_hash(names[0].as_bytes()));
        defs.push((ndx, flags, names));
        let next = read_u32_le(vdb, off + 16).unwrap() as usize;
        if next == 0 {
            break;
        }
        off += next;
    }
    assert_eq!(
        defs,
        [
            (1, 1, vec!["libx86tls.so.1".to_string()]),
            (2, 0, vec!["X86VER_1.0".to_string()]),
            (3, 0, vec!["X86VER_1.1".to_string(), "X86VER_1.0".to_string()]),
        ]
    );

    if let Some(txt) = readelf(&["-r", "-V", "--dyn-syms", "-d", "-W"], &so_path) {
        assert!(txt.contains("R_X86_64_DTPMOD64"), "{txt}");
        assert!(txt.contains("R_X86_64_DTPOFF64"), "{txt}");
        assert!(txt.contains("R_X86_64_JUMP_SLO") && txt.contains("__tls_get_addr"));
        assert!(txt.contains("x86_gd_pub@@X86VER_1.0"), "{txt}");
        assert!(txt.contains("x86_tls_pub@@X86VER_1.0"), "{txt}");
        assert!(txt.contains("x86_ld_static@@X86VER_1.1"), "{txt}");
        assert!(!txt.contains("x86_tls_hidden"), "{txt}");
        assert!(txt.contains("Version definition section '.gnu.version_d' contains 3 entries"));
        assert!(txt.contains("Flags: BASE") && txt.contains("Name: libx86tls.so.1"));
        assert!(txt.contains("Name: X86VER_1.0") && txt.contains("Name: X86VER_1.1"));
        assert!(txt.contains("Parent 1: X86VER_1.0"));
        assert!(txt.contains("(VERSYM)") && txt.contains("(VERDEF)") && txt.contains("(VERDEFNUM)"));
        assert!(!txt.contains("STATIC_TLS"));
    }

    // ---- An `EM_X86_64` PIE that uses General-Dynamic for its own TLS and for a DSO's TLS ----
    // `libx86dep.so` exports the TLS variable `x86_dep_tls` and a stand-in `__tls_get_addr`.
    let mut bdep = ObjBuilder::new(EM_X86_64);
    let s_dtext = bdep.add_section(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 16, vec![0xc3]);
    let s_dtdata = bdep.add_section(
        ".tdata",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE | SHF_TLS,
        8,
        7u64.to_le_bytes().to_vec(),
    );
    bdep.add_symbol("__tls_get_addr", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_dtext, 0, 1);
    bdep.add_symbol("x86_dep_tls", STB_GLOBAL, STT_TLS, STV_DEFAULT, s_dtdata, 0, 8);
    let dep_obj = dir.join("x86dep.o");
    let dep_so = dir.join("libx86dep.so");
    fs::write(&dep_obj, bdep.finish()).unwrap();
    link_files(
        &[&dep_obj],
        &dep_so,
        &LinkerConfig {
            output_kind: OutputKind::SharedLib,
            soname: Some("libx86dep.so".to_string()),
            ..LinkerConfig::default()
        },
    )
    .expect("link libx86dep.so");

    let mut bapp = ObjBuilder::new(EM_X86_64);
    let mut app_code = x86_tlsgd_sequence();
    app_code.pop();
    app_code.extend_from_slice(&x86_tlsgd_sequence());
    let s_atext = bapp.add_section(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 16, app_code);
    let mut app_tdata = 1u64.to_le_bytes().to_vec();
    app_tdata.extend_from_slice(&2u64.to_le_bytes());
    let s_atdata =
        bapp.add_section(".tdata", SHT_PROGBITS, SHF_ALLOC | SHF_WRITE | SHF_TLS, 8, app_tdata);
    bapp.add_symbol("_start", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_atext, 0, 33);
    let sym_own = bapp.add_symbol("x86_own_tls", STB_GLOBAL, STT_TLS, STV_DEFAULT, s_atdata, 8, 8);
    let sym_dep = bapp.add_symbol("x86_dep_tls", STB_GLOBAL, STT_TLS, STV_DEFAULT, SHN_UNDEF, 0, 0);
    let sym_atga = bapp.add_symbol("__tls_get_addr", STB_GLOBAL, STT_NOTYPE, STV_DEFAULT, SHN_UNDEF, 0, 0);
    bapp.add_rela(s_atext, 4, sym_own, R_X86_64_TLSGD, -4);
    bapp.add_rela(s_atext, 12, sym_atga, R_X86_64_PLT32, -4);
    bapp.add_rela(s_atext, 16 + 4, sym_dep, R_X86_64_TLSGD, -4);
    bapp.add_rela(s_atext, 16 + 12, sym_atga, R_X86_64_PLT32, -4);
    let app_obj = dir.join("x86app.o");
    let app_bin = dir.join("x86app_pie");
    fs::write(&app_obj, bapp.finish()).unwrap();
    // (`--no-tls-optimize`: by default both sequences are relaxed to Local-Exec /
    // Initial-Exec, which `tests/tls_gnu2_and_verneed.rs` covers.)
    link_files(
        &[&app_obj, &dep_so],
        &app_bin,
        &LinkerConfig {
            output_kind: OutputKind::PieExec,
            tls_optimize: false,
            ..LinkerConfig::default()
        },
    )
    .expect("link EM_X86_64 PIE with TLSGD");

    let app = OutElf::load(&app_bin);
    let atext = app.sec(".text");
    let apair = |site_off: u64| -> u64 {
        let disp = app.u32_at(".text", site_off as usize) as i32 as i64;
        (atext.vma as i64 + site_off as i64 + 4 + disp) as u64
    };
    let own_pair = apair(4);
    let dep_pair = apair(16 + 4);
    // The executable's own TLS: module ID 1 and the offset are link-time constants.
    assert_eq!(app.word_at(".got", own_pair), 1);
    assert_eq!(app.word_at(".got", own_pair + 8), 8);
    let app_relocs = app.rela_dyn();
    assert!(app_relocs.iter().all(|r| r.r_offset != own_pair && r.r_offset != own_pair + 8));
    // The DSO's TLS: resolved by `ld.so` through the symbol.
    let dep_relocs: Vec<(u64, u32, &str)> = app_relocs
        .iter()
        .filter(|r| r.r_offset == dep_pair || r.r_offset == dep_pair + 8)
        .map(|r| (r.r_offset, r.r_type, r.sym_name.as_str()))
        .collect();
    assert_eq!(
        dep_relocs,
        [
            (dep_pair, R_X86_64_DTPMOD64, "x86_dep_tls"),
            (dep_pair + 8, R_X86_64_DTPOFF64, "x86_dep_tls"),
        ]
    );
    let dep_dynsym = app.dynsyms().into_iter().find(|s| s.name == "x86_dep_tls").unwrap();
    assert_eq!((dep_dynsym.st_type, dep_dynsym.shndx), (STT_TLS, SHN_UNDEF));
}

// ============================================================
// 4. `EM_AARCH64` TLS Descriptors: `.got` Descriptors in `-shared`, Local-Exec Relaxation in
//    Executables (object built in memory, so this runs on any host)
// ============================================================
const A64_ADRP_X0: u32 = 0x9000_0000;
const A64_LDR_X1_X0: u32 = 0xf940_0001;
const A64_ADD_X0_X0: u32 = 0x9100_0000;
const A64_BLR_X1: u32 = 0xd63f_0020;
const A64_RET: u32 = 0xd65f_03c0;
const A64_NOP: u32 = 0xd503_201f;

fn a64_movz_x0(imm16: u32) -> u32 {
    0xd280_0000 | (imm16 << 5)
}

fn a64_movk_x0_lsl16(imm16: u32) -> u32 {
    0xf2a0_0000 | (imm16 << 5)
}

/// Append `adrp x0; ldr x1, [x0]; add x0, x0, #0; blr x1` with its four TLSDESC relocations.
fn push_a64_tlsdesc_sequence(b: &mut ObjBuilder, code: &mut Vec<u8>, s_text: u16, sym: u32) {
    let base = code.len() as u64;
    for insn in [A64_ADRP_X0, A64_LDR_X1_X0, A64_ADD_X0_X0, A64_BLR_X1] {
        code.extend_from_slice(&insn.to_le_bytes());
    }
    b.add_rela(s_text, base, sym, R_AARCH64_TLSDESC_ADR_PAGE21, 0);
    b.add_rela(s_text, base + 4, sym, R_AARCH64_TLSDESC_LD64_LO12, 0);
    b.add_rela(s_text, base + 8, sym, R_AARCH64_TLSDESC_ADD_LO12, 0);
    b.add_rela(s_text, base + 12, sym, R_AARCH64_TLSDESC_CALL, 0);
}

/// Decode the `.got` address a patched `adrp x0; ldr xN, [x0, #lo]; add x0, x0, #lo` addresses.
fn a64_decode_tlsdesc_got_addr(elf: &OutElf, seq_off: usize) -> u64 {
    let pc = elf.sec(".text").vma + seq_off as u64;
    let adrp = elf.u32_at(".text", seq_off);
    let ldr = elf.u32_at(".text", seq_off + 4);
    let add = elf.u32_at(".text", seq_off + 8);
    assert_eq!(adrp & 0x9f00_001f, A64_ADRP_X0, "adrp x0 opcode preserved");
    let imm21 = (((adrp >> 5) & 0x7_ffff) << 2) | ((adrp >> 29) & 0x3);
    let page_delta = (((imm21 << 11) as i32) >> 11) as i64 * 4096;
    let page = ((pc & !0xfff) as i64 + page_delta) as u64;
    assert_eq!(ldr & 0xffc0_03ff, A64_LDR_X1_X0, "ldr x1, [x0, #imm] opcode preserved");
    assert_eq!(add & 0xffc0_03ff, A64_ADD_X0_X0, "add x0, x0, #imm opcode preserved");
    let ldr_lo12 = (((ldr >> 10) & 0xfff) * 8) as u64;
    let add_lo12 = ((add >> 10) & 0xfff) as u64;
    assert_eq!(ldr_lo12, add_lo12, "ldr and add must address the same descriptor");
    assert_eq!(elf.u32_at(".text", seq_off + 12), A64_BLR_X1, "blr x1 must stay untouched");
    page + add_lo12
}

/// Build the AArch64 object shared by the `-shared` and static-executable checks:
/// `.tdata` holds `g_tls_a` (module offset 0); `.tbss` holds hidden `h_tls_c` (offset 16) and
/// local `l_tls_b` (offset `8 + 0x12340`, forcing a non-zero `movk` half).
fn build_a64_tlsdesc_object() -> Vec<u8> {
    let mut b = ObjBuilder::new(EM_AARCH64);
    let s_text = 1u16;
    let s_tdata = 2u16;
    let s_tbss = 3u16;
    let sym_local = b.add_symbol("l_tls_b", STB_LOCAL, STT_TLS, STV_DEFAULT, s_tbss, 0x12340, 8);
    b.add_symbol("_start", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_text, 0, 52);
    let sym_global = b.add_symbol("g_tls_a", STB_GLOBAL, STT_TLS, STV_DEFAULT, s_tdata, 0, 8);
    let sym_hidden = b.add_symbol("h_tls_c", STB_GLOBAL, STT_TLS, STV_HIDDEN, s_tbss, 8, 8);

    let mut code = Vec::new();
    push_a64_tlsdesc_sequence(&mut b, &mut code, s_text, sym_global);
    push_a64_tlsdesc_sequence(&mut b, &mut code, s_text, sym_local);
    push_a64_tlsdesc_sequence(&mut b, &mut code, s_text, sym_hidden);
    code.extend_from_slice(&A64_RET.to_le_bytes());
    assert_eq!(b.add_section(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 4, code), s_text);
    assert_eq!(
        b.add_section(
            ".tdata",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_WRITE | SHF_TLS,
            8,
            0x1234_5678u64.to_le_bytes().to_vec(),
        ),
        s_tdata
    );
    assert_eq!(
        b.add_section(".tbss", SHT_NOBITS, SHF_ALLOC | SHF_WRITE | SHF_TLS, 8, vec![0; 0x12350]),
        s_tbss
    );
    b.finish()
}

#[test]
fn test_aarch64_tlsdesc_got_descriptors_in_shared_and_local_exec_relaxation_in_executables() {
    let dir = test_dir("aarch64_tlsdesc_synth");
    let obj_path = dir.join("a64tls.o");
    fs::write(&obj_path, build_a64_tlsdesc_object()).unwrap();

    // ---- `-shared`: one 16-byte `.got` descriptor + `R_AARCH64_TLSDESC` per TLS symbol ----
    let so_path = dir.join("liba64tls.so");
    link_files(
        &[&obj_path],
        &so_path,
        &LinkerConfig {
            output_kind: OutputKind::SharedLib,
            soname: Some("liba64tls.so".to_string()),
            ..LinkerConfig::default()
        },
    )
    .expect("link AArch64 TLSDESC -shared");
    let so = OutElf::load(&so_path);
    let got = so.sec(".got");
    assert_eq!(got.size, 3 * 16, "three 2-qword TLS descriptors");
    let desc_global = a64_decode_tlsdesc_got_addr(&so, 0);
    let desc_local = a64_decode_tlsdesc_got_addr(&so, 16);
    let desc_hidden = a64_decode_tlsdesc_got_addr(&so, 32);
    for d in [desc_global, desc_local, desc_hidden] {
        assert!(d >= got.vma && d + 16 <= got.vma + got.size as u64 && (d - got.vma) % 16 == 0);
        assert_eq!((so.word_at(".got", d), so.word_at(".got", d + 8)), (0, 0));
    }
    let mut relocs: Vec<(u64, u32, String, i64)> = so
        .rela_dyn()
        .into_iter()
        .map(|r| (r.r_offset, r.r_type, r.sym_name, r.addend))
        .collect();
    relocs.sort();
    let mut want = vec![
        // Preemptible global: named, so another module's definition can interpose.
        (desc_global, R_AARCH64_TLSDESC, "g_tls_a".to_string(), 0i64),
        // Local and hidden symbols: `r_sym = 0`, addend = offset inside this module's TLS block.
        (desc_local, R_AARCH64_TLSDESC, String::new(), 8 + 0x12340),
        (desc_hidden, R_AARCH64_TLSDESC, String::new(), 8 + 8),
    ];
    want.sort();
    assert_eq!(relocs, want);
    assert_eq!(so.dyn_tag(DT_FLAGS).unwrap_or(0) & DF_STATIC_TLS, 0, "TLSDESC is dlopen-safe");
    let exported: Vec<String> = so.dynsyms().into_iter().map(|s| s.name).collect();
    assert!(exported.contains(&"g_tls_a".to_string()) && !exported.contains(&"h_tls_c".to_string()));
    if let Some(txt) = readelf(&["-r", "-d", "-l", "-W"], &so_path) {
        assert_eq!(txt.matches("R_AARCH64_TLSDESC").count(), 3, "{txt}");
        assert!(txt.contains("TLS ") && !txt.contains("STATIC_TLS"));
    }

    // ---- Static executable: every sequence relaxes to `nop; nop; movz x0; movk x0, lsl #16` ----
    let exe_path = dir.join("a64tls_static");
    link_files(
        &[&obj_path],
        &exe_path,
        &LinkerConfig {
            output_kind: OutputKind::StaticExec,
            ..LinkerConfig::default()
        },
    )
    .expect("link AArch64 TLSDESC static executable");
    let exe = OutElf::load(&exe_path);
    assert!(!exe.secs.contains_key(".got"), "Local-Exec needs no descriptor");
    assert!(!exe.secs.contains_key(".rela.dyn"));
    // Variant I: TP offset = 16-byte TCB + offset inside the TLS block.
    for (seq, tprel) in [(0usize, 16u32), (16, 16 + 8 + 0x12340), (32, 16 + 16)] {
        let words: Vec<u32> = (0..4).map(|k| exe.u32_at(".text", seq + 4 * k)).collect();
        assert_eq!(
            words,
            [
                A64_NOP,
                A64_NOP,
                a64_movz_x0(tprel & 0xffff),
                a64_movk_x0_lsl16(tprel >> 16)
            ],
            "sequence at .text+{seq} must load TP offset {tprel:#x} into x0"
        );
    }
    assert_eq!(exe.u32_at(".text", 48), A64_RET);

    // ---- Dynamic executable: own TLS relaxes; a DSO's TLS keeps a named descriptor ----
    let mut bdep = ObjBuilder::new(EM_AARCH64);
    let s_dtdata = bdep.add_section(
        ".tdata",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE | SHF_TLS,
        8,
        9u64.to_le_bytes().to_vec(),
    );
    bdep.add_symbol("dep_tls", STB_GLOBAL, STT_TLS, STV_DEFAULT, s_dtdata, 0, 8);
    let dep_obj = dir.join("a64dep.o");
    let dep_so = dir.join("liba64dep.so");
    fs::write(&dep_obj, bdep.finish()).unwrap();
    link_files(
        &[&dep_obj],
        &dep_so,
        &LinkerConfig {
            output_kind: OutputKind::SharedLib,
            soname: Some("liba64dep.so".to_string()),
            ..LinkerConfig::default()
        },
    )
    .expect("link liba64dep.so");

    let mut bapp = ObjBuilder::new(EM_AARCH64);
    let s_atext = 1u16;
    let s_atdata = 2u16;
    bapp.add_symbol("_start", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_atext, 0, 36);
    let sym_own = bapp.add_symbol("own_tls", STB_GLOBAL, STT_TLS, STV_DEFAULT, s_atdata, 8, 8);
    let sym_dep = bapp.add_symbol("dep_tls", STB_GLOBAL, STT_TLS, STV_DEFAULT, SHN_UNDEF, 0, 0);
    let mut app_code = Vec::new();
    push_a64_tlsdesc_sequence(&mut bapp, &mut app_code, s_atext, sym_own);
    push_a64_tlsdesc_sequence(&mut bapp, &mut app_code, s_atext, sym_dep);
    app_code.extend_from_slice(&A64_RET.to_le_bytes());
    bapp.add_section(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 4, app_code);
    bapp.add_section(".tdata", SHT_PROGBITS, SHF_ALLOC | SHF_WRITE | SHF_TLS, 8, vec![0u8; 16]);
    let app_obj = dir.join("a64app.o");
    fs::write(&app_obj, bapp.finish()).unwrap();

    for (kind, out_name) in [
        (OutputKind::PieExec, "a64app_pie"),
        (OutputKind::DynamicExec, "a64app_dyn"),
    ] {
        let app_path = dir.join(out_name);
        link_files(
            &[&app_obj, &dep_so],
            &app_path,
            &LinkerConfig {
                output_kind: kind,
                ..LinkerConfig::default()
            },
        )
        .unwrap_or_else(|e| panic!("link {out_name}: {e}"));
        let app = OutElf::load(&app_path);
        let own: Vec<u32> = (0..4).map(|k| app.u32_at(".text", 4 * k)).collect();
        assert_eq!(
            own,
            [A64_NOP, A64_NOP, a64_movz_x0(16 + 8), a64_movk_x0_lsl16(0)],
            "{out_name}: own TLS relaxes to Local-Exec"
        );
        let desc_dep = a64_decode_tlsdesc_got_addr(&app, 16);
        let relocs: Vec<(u64, u32, String, i64)> = app
            .rela_dyn()
            .into_iter()
            .filter(|r| r.r_type == R_AARCH64_TLSDESC)
            .map(|r| (r.r_offset, r.r_type, r.sym_name, r.addend))
            .collect();
        assert_eq!(
            relocs,
            [(desc_dep, R_AARCH64_TLSDESC, "dep_tls".to_string(), 0)],
            "{out_name}: the DSO's TLS keeps a named descriptor"
        );
        assert_eq!(app.sec(".got").size, 16);
    }

    // An unsatisfied weak undefined TLS symbol in a static executable relaxes cleanly to a zero
    // Local-Exec offset (matching `ld.lld -static` / x86-64 `ld.bfd -static`, without crashing
    // when no `PT_TLS` segment exists), whereas a TLSDESC reference against a defined non-TLS
    // symbol (`STT_OBJECT` in `.data`) is rejected.
    let mut bweak = ObjBuilder::new(EM_AARCH64);
    let s_wtext = 1u16;
    bweak.add_symbol("_start", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_wtext, 0, 20);
    let sym_weak = bweak.add_symbol("missing_tls", STB_WEAK, STT_TLS, STV_DEFAULT, SHN_UNDEF, 0, 0);
    let mut weak_code = Vec::new();
    push_a64_tlsdesc_sequence(&mut bweak, &mut weak_code, s_wtext, sym_weak);
    weak_code.extend_from_slice(&A64_RET.to_le_bytes());
    bweak.add_section(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 4, weak_code);
    let weak_obj = dir.join("a64weak_tls.o");
    let weak_out_path = dir.join("a64weak_static");
    fs::write(&weak_obj, bweak.finish()).unwrap();
    link_files(
        &[&weak_obj],
        &weak_out_path,
        &LinkerConfig {
            output_kind: OutputKind::StaticExec,
            ..LinkerConfig::default()
        },
    )
    .expect("static TLSDESC against an unsatisfied weak undefined TLS symbol relaxes cleanly");
    let weak_app = OutElf::load(&weak_out_path);
    let weak_insns: Vec<u32> = (0..4).map(|k| weak_app.u32_at(".text", 4 * k)).collect();
    assert_eq!(
        weak_insns,
        [A64_NOP, A64_NOP, a64_movz_x0(0), a64_movk_x0_lsl16(0)],
        "unsatisfied weak static TLSDESC relaxes to zero TP offset"
    );

    let mut bbad = ObjBuilder::new(EM_AARCH64);
    let s_btext = 1u16;
    let s_bdata = 2u16;
    bbad.add_symbol("_start", STB_GLOBAL, STT_FUNC, STV_DEFAULT, s_btext, 0, 20);
    let sym_non_tls =
        bbad.add_symbol("not_a_tls_sym", STB_GLOBAL, STT_OBJECT, STV_DEFAULT, s_bdata, 0, 8);
    let mut bad_code = Vec::new();
    push_a64_tlsdesc_sequence(&mut bbad, &mut bad_code, s_btext, sym_non_tls);
    bad_code.extend_from_slice(&A64_RET.to_le_bytes());
    bbad.add_section(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 4, bad_code);
    bbad.add_section(".data", SHT_PROGBITS, SHF_ALLOC | SHF_WRITE, 8, vec![0u8; 8]);
    let bad_obj = dir.join("a64bad.o");
    fs::write(&bad_obj, bbad.finish()).unwrap();
    let err = link_files(
        &[&bad_obj],
        dir.join("a64bad_static"),
        &LinkerConfig {
            output_kind: OutputKind::StaticExec,
            ..LinkerConfig::default()
        },
    )
    .expect_err("static TLSDESC against a non-TLS symbol must be rejected")
    .to_string();
    assert!(err.contains("not_a_tls_sym"), "{err}");
}

// ============================================================
// 4b. Live `EM_X86_64` General-Dynamic / Local-Dynamic TLS under `qemu-x86_64`
//     (runs when an x86-64 C compiler and, on other hosts, qemu-user are available)
// ============================================================
/// The program named by `env_override`, else the first of `candidates` answering `--version`.
fn find_program(env_override: &str, candidates: &[&str]) -> Option<String> {
    if let Ok(path) = std::env::var(env_override) {
        return Some(path).filter(|p| tool_on_path(p));
    }
    candidates
        .iter()
        .find(|c| tool_on_path(c))
        .map(|c| c.to_string())
}

const X86_TLS_LIB_C: &str = r#"
__thread long g_tls_counter = 1000;
static __thread int s_tls_local = 42;
static __thread long s_tls_other = 7;
__thread long g_tls_zero;
long tls_bump(long d) {
    g_tls_counter += d; s_tls_local += 1; s_tls_other += 2; g_tls_zero += 2;
    return g_tls_counter + s_tls_local;
}
long *tls_counter_addr(void) { return &g_tls_counter; }
int tls_local_get(void) { return s_tls_local; }
long tls_other_get(void) { return s_tls_other; }
long tls_zero_get(void) { return g_tls_zero; }
long internal_helper(void) { return 1; }
"#;

const X86_TLS_MAIN_C: &str = r#"
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>

static long (*bump)(long);
static long *(*counter_addr)(void);
static int (*local_get)(void);
static long (*other_get)(void);
static long (*zero_get)(void);

static void *worker(void *arg) {
    long id = (long)arg;
    if (*counter_addr() != 1000 || local_get() != 42 || zero_get() != 0 || other_get() != 7)
        return (void *)1;
    for (int i = 0; i < 1000; i++) bump(id);
    if (*counter_addr() != 1000 + 1000 * id) return (void *)2;
    if (local_get() != 1042) return (void *)3;
    if (zero_get() != 2000) return (void *)4;
    if (other_get() != 2007) return (void *)5;
    return (void *)counter_addr();
}

int main(int argc, char **argv) {
    if (argc < 2) return 89;
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 90; }
    bump = (long (*)(long))dlsym(h, "tls_bump");
    counter_addr = (long *(*)(void))dlsym(h, "tls_counter_addr");
    local_get = (int (*)(void))dlsym(h, "tls_local_get");
    other_get = (long (*)(void))dlsym(h, "tls_other_get");
    zero_get = (long (*)(void))dlsym(h, "tls_zero_get");
    if (!bump || !counter_addr || !local_get || !other_get || !zero_get) return 91;
    if ((long *)dlsym(h, "g_tls_counter") != counter_addr()) return 92;
    if (dlsym(h, "internal_helper") != NULL) return 95;
    if ((void *)dlvsym(h, "tls_bump", "XT_1.0") != (void *)bump) return 96;
    if (dlvsym(h, "tls_bump", "XT_9.9") != NULL) return 97;
    if (bump(7) != 1007 + 43) return 93;

    pthread_t threads[4];
    void *results[4];
    for (long i = 0; i < 4; i++)
        if (pthread_create(&threads[i], NULL, worker, (void *)(i + 1)) != 0) return 94;
    for (int i = 0; i < 4; i++) pthread_join(threads[i], &results[i]);
    for (int i = 0; i < 4; i++) {
        if ((unsigned long)results[i] < 16) return 10 + (int)(long)results[i];
        if (results[i] == (void *)counter_addr()) return 20;
        for (int j = 0; j < i; j++)
            if (results[i] == results[j]) return 21;
    }
    if (*counter_addr() != 1007 || local_get() != 43 || zero_get() != 2 || other_get() != 9)
        return 30;
    puts("X86_TLSGD_DLOPEN_PTHREAD_OK");
    return 0;
}
"#;

/// Compiler-generated `EM_X86_64` General-Dynamic / Local-Dynamic code (`-mtls-dialect=gnu`),
/// linked `-shared` with a version script and executed (under `qemu-x86_64` on other hosts):
/// `dlopen`, `dlsym`, `dlvsym`, and 4 `pthread_create` threads. Skipped with a note when no
/// x86-64 C compiler is available; only the run step is skipped when just qemu is missing.
#[test]
fn test_live_x86_64_gcc_tlsgd_tlsld_shared_lib_dlopen_and_pthreads_under_qemu() {
    let native_x86 = cfg!(target_arch = "x86_64");
    let cc_candidates: &[&str] = if native_x86 {
        &["gcc"]
    } else {
        &["x86_64-unknown-linux-gnu-gcc", "x86_64-linux-gnu-gcc"]
    };
    let Some(cc) = find_program("GPUCC_X86_64_CC", cc_candidates) else {
        eprintln!("note: no x86-64 C compiler (set GPUCC_X86_64_CC); skipping live x86-64 TLSGD test");
        return;
    };
    let dir = test_dir("x86_64_live_tlsgd");
    let lib_c = dir.join("xtls.c");
    let lib_o = dir.join("xtls.o");
    let map = dir.join("xtls.map");
    let lib_so = dir.join("libxtls.so");
    fs::write(&lib_c, X86_TLS_LIB_C).unwrap();
    fs::write(&map, "XT_1.0 { global: tls_*; g_tls_*; local: *; };\n").unwrap();
    let run_ok = |program: &str, args: &[&str]| {
        let out = Command::new(program)
            .args(args)
            .output()
            .unwrap_or_else(|e| panic!("{program}: {e}"));
        assert!(
            out.status.success(),
            "{program} {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    };
    // `-mtls-dialect=gnu` selects `__tls_get_addr` General-Dynamic; recent GCC releases default
    // to the `gnu2` (TLSDESC) dialect on x86-64, which `tests/tls_gnu2_and_verneed.rs` covers.
    run_ok(
        &cc,
        &[
            "-O2",
            "-fPIC",
            "-mtls-dialect=gnu",
            "-c",
            lib_c.to_str().unwrap(),
            "-o",
            lib_o.to_str().unwrap(),
        ],
    );
    if let Some(txt) = readelf(&["-r", "-W"], &lib_o) {
        for r_type in ["R_X86_64_TLSGD", "R_X86_64_TLSLD", "R_X86_64_DTPOFF32"] {
            assert!(txt.contains(r_type), "expected {r_type} in xtls.o:\n{txt}");
        }
    }
    run_ok(
        env!("CARGO_BIN_EXE_gpucc-ld"),
        &[
            "-shared",
            "-soname",
            "libxtls.so",
            &format!("--version-script={}", map.display()),
            lib_o.to_str().unwrap(),
            "-o",
            lib_so.to_str().unwrap(),
        ],
    );

    let elf = OutElf::load(&lib_so);
    let mut dyn_relocs: Vec<(u32, String)> = elf
        .rela_dyn()
        .into_iter()
        .map(|r| (r.r_type, r.sym_name))
        .collect();
    dyn_relocs.sort();
    assert_eq!(
        dyn_relocs,
        [
            // The statics share one Local-Dynamic module pair (`r_sym = 0`); each exported
            // variable gets a `tls_index` pair bound by symbol.
            (R_X86_64_DTPMOD64, String::new()),
            (R_X86_64_DTPMOD64, "g_tls_counter".to_string()),
            (R_X86_64_DTPMOD64, "g_tls_zero".to_string()),
            (R_X86_64_DTPOFF64, "g_tls_counter".to_string()),
            (R_X86_64_DTPOFF64, "g_tls_zero".to_string()),
        ]
    );
    assert_eq!(elf.dyn_tag(DT_FLAGS).unwrap_or(0) & DF_STATIC_TLS, 0);
    assert_eq!(elf.dyn_tag(DT_VERDEFNUM), Some(2));
    if let Some(txt) = readelf(&["-r", "-V", "--dyn-syms", "-W"], &lib_so) {
        assert!(
            txt.contains("g_tls_counter@@XT_1.0") && txt.contains("tls_bump@@XT_1.0"),
            "{txt}"
        );
        assert!(!txt.contains("internal_helper"), "{txt}");
    }

    let qemu = if native_x86 {
        None
    } else {
        let Some(q) = find_program("GPUCC_QEMU_X86_64", &["qemu-x86_64"]) else {
            eprintln!("note: qemu-x86_64 not found (set GPUCC_QEMU_X86_64); skipping the live run");
            return;
        };
        Some(q)
    };
    let main_c = dir.join("xmain.c");
    let main_bin = dir.join("xmain");
    fs::write(&main_c, X86_TLS_MAIN_C).unwrap();
    run_ok(
        &cc,
        &[
            "-O0",
            main_c.to_str().unwrap(),
            "-o",
            main_bin.to_str().unwrap(),
            "-ldl",
            "-lpthread",
        ],
    );
    let mut cmd = match &qemu {
        Some(q) => {
            let mut c = Command::new(q);
            c.arg(&main_bin);
            c
        }
        None => Command::new(&main_bin),
    };
    let run = cmd.arg(&lib_so).output().expect("run xmain");
    assert_eq!(
        run.status.code(),
        Some(0),
        "xmain stdout: {} stderr: {}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stdout), "X86_TLSGD_DLOPEN_PTHREAD_OK\n");
}

// ============================================================
// 5. Live ARM64 Hardware Execution Tests
// ============================================================
#[cfg(target_arch = "aarch64")]
mod aarch64_live {
    use super::*;

    fn gcc_print_file(name: &str) -> PathBuf {
        let out = Command::new("gcc")
            .arg(format!("--print-file-name={name}"))
            .output()
            .expect("invoke gcc --print-file-name");
        assert!(out.status.success());
        PathBuf::from(String::from_utf8_lossy(&out.stdout).trim())
    }

    fn gcc(args: &[&str]) {
        let out = Command::new("gcc").args(args).output().expect("invoke gcc");
        assert!(
            out.status.success(),
            "gcc {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn gpucc_ld(args: &[&str]) {
        let out = Command::new(env!("CARGO_BIN_EXE_gpucc-ld"))
            .args(args)
            .output()
            .expect("invoke gpucc-ld");
        assert!(
            out.status.success(),
            "gpucc-ld {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    fn s(p: &Path) -> &str {
        p.to_str().unwrap()
    }

    const NCCL_C: &str = r#"
int g_internal_state = 5;
int internal_secret_helper(int x) { return x * 3 + g_internal_state; }
int nccl_public_add(int a, int b) { return a + b + internal_secret_helper(0) - 5; }
int nccl_public_mul(int a, int b) { return a * b; }
int nccl_v2_sub(int a, int b) { return internal_secret_helper(a) - 3 * a - 5 + a - b; }
"#;

    /// Live `--version-script` test: named nodes (`@@NCCL_2.0`, `@@NCCL_2.4`), `local: *`
    /// demotion, `readelf --dyn-syms -V`, `dlopen` + `dlsym` + `dlvsym`, a client linked by the
    /// system linker against the versioned library, and the anonymous-script variant.
    #[test]
    fn test_live_aarch64_version_script_readelf_dlopen_dlsym_dlvsym() {
        if !crate::common::require_host_tools(
            "test_live_aarch64_version_script_readelf_dlopen_dlsym_dlvsym",
            &["gcc"],
        ) {
            return;
        }
        let dir = test_dir("arm64_live_version_script");
        let nccl_c = dir.join("nccl.c");
        let nccl_o = dir.join("nccl.o");
        let nccl_map = dir.join("nccl.map");
        let libnccl = dir.join("libnccl.so.2");
        fs::write(&nccl_c, NCCL_C).unwrap();
        fs::write(
            &nccl_map,
            "/* NCCL-style versioned ABI */\n\
             NCCL_2.0 { global: nccl_public_*; local: *; };\n\
             # added in 2.4\n\
             NCCL_2.4 { global: nccl_v2_*; } NCCL_2.0;\n",
        )
        .unwrap();
        gcc(&["-O2", "-fPIC", "-fno-stack-protector", "-c", s(&nccl_c), "-o", s(&nccl_o)]);
        gpucc_ld(&[
            "-shared",
            "-soname",
            "libnccl.so.2",
            &format!("--version-script={}", nccl_map.display()),
            s(&nccl_o),
            "-o",
            s(&libnccl),
        ]);

        // Structural checks straight from the bytes.
        let elf = OutElf::load(&libnccl);
        let mut exported: Vec<String> = elf
            .dynsyms()
            .into_iter()
            .map(|sym| sym.name)
            .filter(|n| !n.is_empty())
            .collect();
        exported.sort();
        assert_eq!(exported, ["nccl_public_add", "nccl_public_mul", "nccl_v2_sub"]);
        assert_eq!(elf.dyn_tag(DT_VERDEFNUM), Some(3));
        assert_eq!(elf.dyn_tag(DT_VERSYM), Some(elf.sec(".gnu.version").vma));
        assert_eq!(elf.dyn_tag(DT_VERDEF), Some(elf.sec(".gnu.version_d").vma));
        // The hidden helper and its data are bound inside the library: no symbolic relocation
        // and no PLT may name them (their symbols are gone from `.dynsym`).
        assert!(elf.rela_dyn().iter().all(|r| r.sym_name.is_empty()));
        assert!(!elf.secs.contains_key(".rela.plt") && !elf.secs.contains_key(".plt"));

        if let Some(txt) = readelf(&["--dyn-syms", "-V", "-d", "-W"], &libnccl) {
            assert!(txt.contains("nccl_public_add@@NCCL_2.0"), "{txt}");
            assert!(txt.contains("nccl_public_mul@@NCCL_2.0"), "{txt}");
            assert!(txt.contains("nccl_v2_sub@@NCCL_2.4"), "{txt}");
            assert!(!txt.contains("internal_secret_helper"), "{txt}");
            assert!(!txt.contains("g_internal_state"), "{txt}");
            assert!(txt.contains("Version symbols section '.gnu.version' contains 4 entries"));
            assert!(txt.contains("Version definition section '.gnu.version_d' contains 3 entries"));
            assert!(txt.contains("Flags: BASE") && txt.contains("Name: libnccl.so.2"));
            assert!(txt.contains("Index: 2") && txt.contains("Name: NCCL_2.0"));
            assert!(txt.contains("Index: 3") && txt.contains("Name: NCCL_2.4"));
            assert!(txt.contains("Parent 1: NCCL_2.0"));
            assert!(txt.contains("(VERSYM)") && txt.contains("(VERDEF)"));
        }
        // `.symtab` still records the helper (demoted to hidden) for debuggers.
        if let Some(txt) = readelf(&["-s", "-W"], &libnccl) {
            let helper_line = txt
                .lines()
                .find(|l| l.ends_with(" internal_secret_helper"))
                .expect("internal_secret_helper stays in .symtab");
            assert!(helper_line.contains("HIDDEN"), "{helper_line}");
        }

        // `dlopen` the library and resolve through `.gnu.hash` + `.gnu.version`.
        let main_c = dir.join("dl_main.c");
        let main_bin = dir.join("dl_main");
        fs::write(
            &main_c,
            r#"
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>

typedef int (*binop)(int, int);

int main(int argc, char **argv) {
    if (argc < 2) return 89;
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 90; }
    binop add = (binop)dlsym(h, "nccl_public_add");
    binop mul = (binop)dlsym(h, "nccl_public_mul");
    binop sub = (binop)dlsym(h, "nccl_v2_sub");
    if (!add || !mul || !sub) return 91;
    if (dlsym(h, "internal_secret_helper") != NULL) return 92;
    if (dlsym(h, "g_internal_state") != NULL) return 93;
    if ((binop)dlvsym(h, "nccl_v2_sub", "NCCL_2.4") != sub) return 94;
    if ((binop)dlvsym(h, "nccl_public_add", "NCCL_2.0") != add) return 95;
    if ((binop)dlvsym(h, "nccl_public_mul", "NCCL_2.0") != mul) return 96;
    /* A version the symbol does not carry must not resolve. */
    if (dlvsym(h, "nccl_v2_sub", "NCCL_2.0") != NULL) return 97;
    if (dlvsym(h, "nccl_public_add", "NCCL_2.4") != NULL) return 98;
    if (dlvsym(h, "nccl_public_add", "NCCL_9.9") != NULL) return 99;
    if (add(2, 3) != 5 || mul(6, 7) != 42 || sub(10, 4) != 6) return 100;
    puts("VERSYM_DLOPEN_OK");
    return 0;
}
"#,
        )
        .unwrap();
        gcc(&["-O2", s(&main_c), "-o", s(&main_bin), "-ldl"]);
        let run = crate::common::exec_output_args(&main_bin, &[s(&libnccl)]);
        assert_eq!(
            run.status.code(),
            Some(0),
            "dl_main stderr: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&run.stdout), "VERSYM_DLOPEN_OK\n");

        // A client linked by the *system* linker records `NCCL_2.0` / `NCCL_2.4` version needs
        // from our `.gnu.version_d`; glibc's `ld.so` then verifies them (hash + name) at startup.
        let client_c = dir.join("client.c");
        let client_bin = dir.join("client");
        fs::write(
            &client_c,
            r#"
extern int nccl_public_add(int, int);
extern int nccl_public_mul(int, int);
extern int nccl_v2_sub(int, int);
int main(void) {
    return (nccl_public_add(20, 1) + nccl_public_mul(4, 5) + nccl_v2_sub(3, 2) == 42) ? 0 : 1;
}
"#,
        )
        .unwrap();
        gcc(&[
            "-O2",
            s(&client_c),
            "-o",
            s(&client_bin),
            &format!("-L{}", dir.display()),
            "-l:libnccl.so.2",
            &format!("-Wl,-rpath,{}", dir.display()),
        ]);
        if let Some(txt) = readelf(&["-V", "-W"], &client_bin) {
            assert!(txt.contains("File: libnccl.so.2"), "{txt}");
            assert!(txt.contains("Name: NCCL_2.0") && txt.contains("Name: NCCL_2.4"), "{txt}");
        }
        let run_client = crate::common::exec_output(&client_bin);
        assert_eq!(
            run_client.status.code(),
            Some(0),
            "client stderr: {}",
            String::from_utf8_lossy(&run_client.stderr)
        );

        // Anonymous script (`--version-script <path>` spelling): export control only.
        let anon_map = dir.join("anon.map");
        let libanon = dir.join("libnccl_anon.so");
        fs::write(&anon_map, "{ global: nccl*; pnccl*; local: *; };\n").unwrap();
        gpucc_ld(&[
            "-shared",
            "--version-script",
            s(&anon_map),
            "--gc-sections",
            s(&nccl_o),
            "-o",
            s(&libanon),
        ]);
        let anon = OutElf::load(&libanon);
        let mut anon_exported: Vec<String> = anon
            .dynsyms()
            .into_iter()
            .map(|sym| sym.name)
            .filter(|n| !n.is_empty())
            .collect();
        anon_exported.sort();
        assert_eq!(anon_exported, ["nccl_public_add", "nccl_public_mul", "nccl_v2_sub"]);
        assert!(!anon.secs.contains_key(".gnu.version"));
        assert!(!anon.secs.contains_key(".gnu.version_d"));
        assert_eq!(anon.dyn_tag(DT_VERSYM), None);
        assert_eq!(anon.dyn_tag(DT_VERDEF), None);
        let run_anon = crate::common::exec_output_args(&main_bin, &[s(&libanon)]);
        // Unversioned library: `dlsym` works and the hidden helper is invisible (exit codes 91-93
        // not taken). glibc accepts *any* requested version for an object without a version
        // table, so the run stops at the first "wrong version must not resolve" check.
        assert_eq!(
            run_anon.status.code(),
            Some(97),
            "stderr: {}",
            String::from_utf8_lossy(&run_anon.stderr)
        );

        // Without a script every default-visibility symbol is exported (the baseline).
        let libplain = dir.join("libnccl_plain.so");
        gpucc_ld(&["-shared", s(&nccl_o), "-o", s(&libplain)]);
        let plain_names: Vec<String> = OutElf::load(&libplain)
            .dynsyms()
            .into_iter()
            .map(|sym| sym.name)
            .collect();
        assert!(plain_names.contains(&"internal_secret_helper".to_string()));
        assert!(plain_names.contains(&"g_internal_state".to_string()));
    }

    /// The library under test for the TLSDESC `dlopen` test. Compiled with plain
    /// `gcc -O2 -fPIC -c` (no `-ftls-model`), so every access is a TLS-descriptor sequence.
    const TLSDESC_LIB_C: &str = r#"
__thread long g_tls_counter = 1000;
static __thread int s_tls_local = 42;
__thread long g_tls_zero;
extern __thread long g_dep_tls;

long tls_bump(long d) {
    g_tls_counter += d;
    s_tls_local += 1;
    g_tls_zero += 2;
    g_dep_tls += 3;
    return g_tls_counter + s_tls_local;
}
long *tls_counter_addr(void) { return &g_tls_counter; }
int tls_local_get(void) { return s_tls_local; }
long tls_zero_get(void) { return g_tls_zero; }
long tls_dep_get(void) { return g_dep_tls; }
"#;

    const TLSDESC_MAIN_C: &str = r#"
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>

static long (*bump)(long);
static long *(*counter_addr)(void);
static int (*local_get)(void);
static long (*zero_get)(void);
static long (*dep_get)(void);

static void *worker(void *arg) {
    long id = (long)arg;
    /* Every thread starts from the TLS initialization image. */
    if (*counter_addr() != 1000 || local_get() != 42 || zero_get() != 0 || dep_get() != 500)
        return (void *)1;
    for (int i = 0; i < 1000; i++) bump(id);
    if (*counter_addr() != 1000 + 1000 * id) return (void *)2;
    if (local_get() != 1042) return (void *)3;
    if (zero_get() != 2000) return (void *)4;
    if (dep_get() != 3500) return (void *)5;
    return (void *)counter_addr();
}

int main(int argc, char **argv) {
    if (argc < 2) return 89;
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 90; }
    bump = (long (*)(long))dlsym(h, "tls_bump");
    counter_addr = (long *(*)(void))dlsym(h, "tls_counter_addr");
    local_get = (int (*)(void))dlsym(h, "tls_local_get");
    zero_get = (long (*)(void))dlsym(h, "tls_zero_get");
    dep_get = (long (*)(void))dlsym(h, "tls_dep_get");
    if (!bump || !counter_addr || !local_get || !zero_get || !dep_get) return 91;
    /* dlsym on a TLS symbol yields this thread's instance. */
    if ((long *)dlsym(h, "g_tls_counter") != counter_addr()) return 92;
    if (bump(7) != 1007 + 43) return 93;

    pthread_t threads[4];
    void *results[4];
    for (long i = 0; i < 4; i++)
        if (pthread_create(&threads[i], NULL, worker, (void *)(i + 1)) != 0) return 94;
    for (int i = 0; i < 4; i++) pthread_join(threads[i], &results[i]);
    for (int i = 0; i < 4; i++) {
        if ((unsigned long)results[i] < 16) return 10 + (int)(long)results[i];
        if (results[i] == (void *)counter_addr()) return 20;
        for (int j = 0; j < i; j++)
            if (results[i] == results[j]) return 21;
    }
    /* The main thread's instances were touched only by its own single bump(7). */
    if (*counter_addr() != 1007 || local_get() != 43 || zero_get() != 2 || dep_get() != 503)
        return 30;
    puts("TLSDESC_DLOPEN_PTHREAD_OK");
    return 0;
}
"#;

    /// Live default-`-fPIC` TLSDESC shared library, `dlopen`ed at run time and mutated from the
    /// main thread plus 4 `pthread_create` threads.
    #[test]
    fn test_live_aarch64_fpic_tlsdesc_shared_lib_dlopen_and_pthreads() {
        if !crate::common::require_host_tools(
            "test_live_aarch64_fpic_tlsdesc_shared_lib_dlopen_and_pthreads",
            &["gcc"],
        ) {
            return;
        }
        let dir = test_dir("arm64_live_tlsdesc_dlopen");

        // A second library defines `g_dep_tls`, so `libtlsdesc.so` holds a descriptor that
        // `ld.so` must resolve across modules by symbol name.
        let dep_c = dir.join("tlsdep.c");
        let dep_o = dir.join("tlsdep.o");
        let libdep = dir.join("libtlsdep.so");
        fs::write(&dep_c, "__thread long g_dep_tls = 500;\n").unwrap();
        gcc(&["-O2", "-fPIC", "-c", s(&dep_c), "-o", s(&dep_o)]);
        gpucc_ld(&["-shared", "-soname", "libtlsdep.so", s(&dep_o), "-o", s(&libdep)]);

        let lib_c = dir.join("tlsdesc.c");
        let lib_o = dir.join("tlsdesc.o");
        let libtlsdesc = dir.join("libtlsdesc.so");
        fs::write(&lib_c, TLSDESC_LIB_C).unwrap();
        // Exactly `gcc -O2 -fPIC -c`: the compiler's default TLS dialect and model.
        gcc(&["-O2", "-fPIC", "-c", s(&lib_c), "-o", s(&lib_o)]);
        if let Some(txt) = readelf(&["-r", "-W"], &lib_o) {
            for r_type in [
                "R_AARCH64_TLSDESC_ADR_PAGE21",
                "R_AARCH64_TLSDESC_LD64_LO12",
                "R_AARCH64_TLSDESC_ADD_LO12",
                "R_AARCH64_TLSDESC_CALL",
            ] {
                assert!(txt.contains(r_type), "gcc -fPIC must emit {r_type}:\n{txt}");
            }
            assert!(!txt.contains("TLSIE") && !txt.contains("TLSLE"), "{txt}");
        }
        gpucc_ld(&[
            "-shared",
            "-soname",
            "libtlsdesc.so",
            s(&lib_o),
            &format!("-L{}", dir.display()),
            "-ltlsdep",
            "-rpath",
            s(&dir),
            "-o",
            s(&libtlsdesc),
        ]);

        let elf = OutElf::load(&libtlsdesc);
        let mut descs: Vec<(String, i64)> = elf
            .rela_dyn()
            .into_iter()
            .map(|r| {
                assert_eq!(r.r_type, R_AARCH64_TLSDESC, "only TLS descriptors expected: {r:?}");
                (r.sym_name, r.addend)
            })
            .collect();
        descs.sort();
        // `.tdata`: `s_tls_local` (static, `r_sym = 0`) precedes or follows `g_tls_counter`
        // depending on the compiler's anchor layout; its addend is its module TLS offset.
        let local_tls_off = elf
            .syms_of(".symtab", ".strtab")
            .into_iter()
            .find(|sym| sym.name == "s_tls_local")
            .map(|sym| sym.value as i64)
            .expect("s_tls_local in .symtab");
        let mut want = vec![
            (String::new(), local_tls_off),
            ("g_dep_tls".to_string(), 0),
            ("g_tls_counter".to_string(), 0),
            ("g_tls_zero".to_string(), 0),
        ];
        want.sort();
        assert_eq!(descs, want);
        assert_eq!(elf.sec(".got").size, 4 * 16, "four 2-qword descriptors");
        assert_eq!(elf.dyn_tag(DT_FLAGS).unwrap_or(0) & DF_STATIC_TLS, 0);
        let dep_import = elf.dynsyms().into_iter().find(|sym| sym.name == "g_dep_tls").unwrap();
        assert_eq!((dep_import.st_type, dep_import.shndx, dep_import.bind), (STT_TLS, SHN_UNDEF, STB_GLOBAL));
        if let Some(txt) = readelf(&["-r", "-d", "-l", "-W"], &libtlsdesc) {
            assert_eq!(txt.matches("R_AARCH64_TLSDESC").count(), 4, "{txt}");
            assert!(!txt.contains("TLS_TPREL"), "{txt}");
            assert!(!txt.contains("STATIC_TLS"), "{txt}");
            assert!(txt.contains("[libtlsdep.so]"));
        }

        let main_c = dir.join("tls_main.c");
        let main_bin = dir.join("tls_main");
        fs::write(&main_c, TLSDESC_MAIN_C).unwrap();
        gcc(&["-O2", s(&main_c), "-o", s(&main_bin), "-ldl", "-lpthread"]);
        let run = crate::common::exec_output_args(&main_bin, &[s(&libtlsdesc)]);
        assert_eq!(
            run.status.code(),
            Some(0),
            "tls_main stdout: {} stderr: {}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&run.stdout), "TLSDESC_DLOPEN_PTHREAD_OK\n");
    }

    /// `-fPIC` TLSDESC code inside executables linked by `gpucc-ld`: the executable's own TLS
    /// relaxes to Local-Exec, a DSO's TLS keeps an `R_AARCH64_TLSDESC` descriptor resolved by
    /// `ld-linux-aarch64.so.1`. Covers `-pie`, non-PIE dynamic, and a freestanding static
    /// executable.
    #[test]
    fn test_live_aarch64_tlsdesc_in_pie_dynamic_and_static_executables() {
        if !crate::common::require_host_tools(
            "test_live_aarch64_tlsdesc_in_pie_dynamic_and_static_executables",
            &["gcc"],
        ) {
            return;
        }
        let dir = test_dir("arm64_live_tlsdesc_exec");
        let libc_dir = gcc_print_file("libc.so").parent().unwrap().to_path_buf();
        let scrt1_o = gcc_print_file("Scrt1.o");
        let crt1_o = gcc_print_file("crt1.o");

        let dep_c = dir.join("tlsdep.c");
        let dep_o = dir.join("tlsdep.o");
        let libdep = dir.join("libtlsdep.so");
        fs::write(
            &dep_c,
            "__thread long g_dep_tls = 500;\nlong dep_tls_read(void) { return g_dep_tls; }\n",
        )
        .unwrap();
        gcc(&["-O2", "-fPIC", "-c", s(&dep_c), "-o", s(&dep_o)]);
        gpucc_ld(&["-shared", "-soname", "libtlsdep.so", s(&dep_o), "-o", s(&libdep)]);

        let main_c = dir.join("exe_main.c");
        let main_o = dir.join("exe_main.o");
        fs::write(
            &main_c,
            r#"
typedef unsigned long pthread_t;
extern int pthread_create(pthread_t *thread, const void *attr, void *(*start)(void *), void *arg);
extern int pthread_join(pthread_t thread, void **retval);
extern int puts(const char *s);
extern long dep_tls_read(void);

__thread long g_main_tls = 7;
static __thread int s_main_tls = 3;
__thread long g_main_zero;
extern __thread long g_dep_tls;

__attribute__((noinline)) static long touch(long d) {
    g_main_tls += d;
    s_main_tls += 1;
    g_main_zero += d * 2;
    g_dep_tls += d;
    return g_main_tls + s_main_tls + g_main_zero + g_dep_tls;
}

static void *worker(void *arg) {
    long id = (long)arg;
    if (g_main_tls != 7 || s_main_tls != 3 || g_main_zero != 0 || g_dep_tls != 500) return (void *)1;
    /* 7 + id, 4, 2 * id, 500 + id */
    if (touch(id) != 511 + 4 * id) return (void *)2;
    if (dep_tls_read() != 500 + id) return (void *)3;
    return (void *)0;
}

int main(void) {
    pthread_t threads[4];
    void *res;
    for (long i = 0; i < 4; i++)
        if (pthread_create(&threads[i], 0, worker, (void *)(i + 1)) != 0) return 90;
    for (int i = 0; i < 4; i++) {
        if (pthread_join(threads[i], &res) != 0) return 91;
        if (res != 0) return 10 + (int)(long)res;
    }
    if (g_main_tls != 7 || s_main_tls != 3 || g_main_zero != 0 || g_dep_tls != 500) return 92;
    if (touch(10) != 551) return 93;
    if (dep_tls_read() != 510) return 94;
    puts("TLSDESC_EXEC_OK");
    return 42;
}
"#,
        )
        .unwrap();
        gcc(&["-O2", "-fPIC", "-fno-stack-protector", "-c", s(&main_c), "-o", s(&main_o)]);
        if let Some(txt) = readelf(&["-r", "-W"], &main_o) {
            assert!(txt.contains("R_AARCH64_TLSDESC_CALL"), "{txt}");
        }

        let libs = [
            format!("-L{}", dir.display()),
            format!("-L{}", libc_dir.display()),
            "-ltlsdep".to_string(),
            "-lc".to_string(),
            format!("-rpath={}", dir.display()),
            "--dynamic-linker=/lib/ld-linux-aarch64.so.1".to_string(),
        ];
        for (mode, crt, out_name, e_type) in [
            (Some("-pie"), &scrt1_o, "exe_pie", ET_DYN),
            (None, &crt1_o, "exe_dyn", ET_EXEC),
        ] {
            let out = dir.join(out_name);
            let mut args: Vec<&str> = Vec::new();
            args.extend(mode);
            args.push(s(crt));
            args.push(s(&main_o));
            args.extend(libs.iter().map(String::as_str));
            args.extend(["-o", s(&out)]);
            gpucc_ld(&args);

            let elf = OutElf::load(&out);
            assert_eq!(read_u16_le(&elf.bytes, 16).unwrap(), e_type);
            // Exactly one descriptor survives: the one for the DSO's `g_dep_tls`.
            let descs: Vec<String> = elf
                .rela_dyn()
                .into_iter()
                .filter(|r| r.r_type == R_AARCH64_TLSDESC)
                .map(|r| r.sym_name)
                .collect();
            assert_eq!(descs, ["g_dep_tls"], "{out_name}");

            if crate::common::require_fhs_dynamic_loader(
                "test_live_aarch64_tlsdesc_in_pie_dynamic_and_static_executables",
            ) {
                let run = crate::common::exec_output(&out);
                assert_eq!(
                    run.status.code(),
                    Some(42),
                    "{out_name} stdout: {} stderr: {}",
                    String::from_utf8_lossy(&run.stdout),
                    String::from_utf8_lossy(&run.stderr)
                );
                assert_eq!(String::from_utf8_lossy(&run.stdout), "TLSDESC_EXEC_OK\n");
            }
        }

        // Freestanding static executable: no `ld.so`, so the descriptor sequences MUST relax.
        // `_start` points `tpidr_el0` at a zeroed block (the variables are all `.tbss`).
        let st_c = dir.join("static_tls.c");
        let st_o = dir.join("static_tls.o");
        let st_bin = dir.join("static_tls");
        fs::write(
            &st_c,
            r#"
__thread long t_zero_a;
static __thread long t_zero_b;
static char g_tls_area[512] __attribute__((aligned(16)));

__attribute__((noinline)) long tls_work(long x) {
    t_zero_a += x;
    t_zero_b += 2 * x;
    return t_zero_a + t_zero_b;
}

__attribute__((noreturn)) void _start(void) {
    register char *tp __asm__("x0") = g_tls_area;
    __asm__ volatile("msr tpidr_el0, x0" : : "r"(tp));
    /* (5 + 10) + (9 + 18) = 42 */
    long r = tls_work(5) + tls_work(4);
    register long x0 __asm__("x0") = r;
    register long x8 __asm__("x8") = 93;
    __asm__ volatile("svc #0" : : "r"(x0), "r"(x8) : "memory");
    __builtin_unreachable();
}
"#,
        )
        .unwrap();
        gcc(&[
            "-O2",
            "-fPIC",
            "-ffreestanding",
            "-fno-stack-protector",
            "-c",
            s(&st_c),
            "-o",
            s(&st_o),
        ]);
        if let Some(txt) = readelf(&["-r", "-W"], &st_o) {
            assert!(txt.contains("R_AARCH64_TLSDESC_CALL"), "{txt}");
        }
        gpucc_ld(&["-static", s(&st_o), "-o", s(&st_bin)]);
        let st_elf = OutElf::load(&st_bin);
        assert_eq!(read_u16_le(&st_elf.bytes, 16).unwrap(), ET_EXEC);
        assert!(!st_elf.secs.contains_key(".rela.dyn") && !st_elf.secs.contains_key(".dynamic"));
        let run = crate::common::exec_output(&st_bin);
        assert_eq!(run.status.code(), Some(42));
    }
}
