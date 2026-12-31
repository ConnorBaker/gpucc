//! End-to-End Verification for the `gpucc-ld` gnu2-TLS / symbol-version-requirement track:
//! 1. `EM_X86_64` `gnu2` TLS descriptors (`R_X86_64_GOTPC32_TLSDESC`, `R_X86_64_TLSDESC_CALL`,
//!    dynamic `R_X86_64_TLSDESC`): 16-byte `.got` descriptors in `-shared`, Local-Exec and
//!    Initial-Exec transitions in executables.
//! 2. `EM_AARCH64` traditional General-Dynamic (`R_AARCH64_TLSGD_ADR_PAGE21`,
//!    `R_AARCH64_TLSGD_ADD_LO12_NC` + `bl __tls_get_addr`): `R_AARCH64_TLS_DTPMOD` /
//!    `R_AARCH64_TLS_DTPREL` `.got` pairs, Local-Exec / Initial-Exec transitions in executables.
//! 3. `EM_X86_64` General-Dynamic / Local-Dynamic -> Local-Exec / Initial-Exec transitions.
//! 4. `.symver` versioned definitions / references (`foo@VER`, `foo@@VER`) and `.gnu.version_r`
//!    (`DT_VERNEED`, `DT_VERNEEDNUM`) for references to versioned symbols of input `.so` files.
//! 5. Version-script-hidden symbols demoted to `STB_LOCAL` in `.symtab`.
//!
//! The synthetic tests run everywhere and pin the exact instruction bytes GNU `ld` writes for
//! each transition. The live ARM64 tests compare against the system GNU `ld` when it is
//! installed. The x86-64 compiler-driven tests need an x86-64 C compiler (`GPUCC_X86_64_CC`
//! or `x86_64-unknown-linux-gnu-gcc` / `x86_64-linux-gnu-gcc` on `PATH`), compare against
//! GNU `ld` (`GPUCC_X86_64_LD`) when present, and run under `qemu-x86_64`
//! (`GPUCC_QEMU_X86_64`) on other hosts. Tools found neither way are looked up in the nix
//! store (`nixpkgs#pkgsCross.gnu64.stdenv.cc`, `nixpkgs#qemu-user`; evaluation only, used
//! only if already built). Each step is skipped with a note when its tool is missing.

mod common;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use gpucc_ld::elf::*;
use gpucc_ld::{link_files, split_versioned_name, LinkError, LinkerConfig, OutputKind, VersionScript};

/// Per-test scratch directory. Every test (re)writes all the files it reads, so a directory
/// left over from an earlier run never needs to be cleared.
fn test_dir(sub: &str) -> PathBuf {
    let dir = std::env::temp_dir().join("gpucc-ld-tls-gnu2-test").join(sub);
    fs::create_dir_all(&dir).expect("create gpucc-ld-tls-gnu2-test subdir");
    dir
}

fn tool_on_path(tool: &str) -> bool {
    if Path::new(tool).components().count() > 1 {
        let p = Path::new(tool);
        p.is_file()
    } else {
        common::tool_on_path(tool)
    }
}

/// `<store path>/bin` of the nixpkgs attribute `attr`, if `nix` can evaluate it offline and
/// the package is already in the store. Never builds or downloads anything.
fn nix_bin_dir(attr: &str) -> Option<PathBuf> {
    if std::env::var_os("GPUCC_PURE_SANDBOX").is_some() || !common::tool_on_path("nix") {
        return None;
    }
    let out = Command::new("nix")
        .args(["--extra-experimental-features", "nix-command flakes"])
        .args(["eval", "--offline", "--raw", &format!("nixpkgs#{attr}.outPath")])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let dir = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()).join("bin");
    dir.is_dir().then_some(dir)
}

/// The program named by `env_override`, else the first of `candidates` answering `--version`
/// on `PATH`, else in the `bin` directory of the nixpkgs attribute `nix_attr`.
fn find_program(env_override: &str, candidates: &[&str], nix_attr: Option<&str>) -> Option<String> {
    if let Ok(path) = std::env::var(env_override) {
        return Some(path).filter(|p| tool_on_path(p));
    }
    if let Some(c) = candidates.iter().find(|c| tool_on_path(c)) {
        return Some(c.to_string());
    }
    let dir = nix_bin_dir(nix_attr?)?;
    candidates
        .iter()
        .map(|c| dir.join(c).to_string_lossy().into_owned())
        .find(|p| tool_on_path(p))
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// Run `program args`, asserting success; returns its stdout.
fn run_ok(program: &str, args: &[&str]) -> String {
    let out = (0..200)
        .find_map(|attempt| match Command::new(program).args(args).output() {
            Ok(o) => Some(o),
            Err(e) if e.raw_os_error() == Some(26) && attempt < 199 => {
                std::thread::sleep(std::time::Duration::from_millis(1));
                None
            }
            Err(e) => panic!("{program}: {e}"),
        })
        .unwrap();
    assert!(
        out.status.success(),
        "{program} {args:?} failed: {}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn gpucc_ld(args: &[&str]) {
    run_ok(env!("CARGO_BIN_EXE_gpucc-ld"), args);
}

// ============================================================
// Minimal In-Memory ELF64 `ET_REL` Builder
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
    shndx: u16,
    value: u64,
    size: u64,
}

struct ObjBuilder {
    e_machine: u16,
    sections: Vec<TestSec>,
    symbols: Vec<TestSym>,
    /// `(target section, r_offset, symbol, r_type, addend)`, in `r_offset` order per section.
    relas: Vec<(u16, u64, u32, u32, i64)>,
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
        self.sections.push(TestSec {
            name: name.to_string(),
            sh_type,
            sh_flags,
            align,
            data,
        });
        self.sections.len() as u16
    }

    /// Symbols must be added locals-first (ELF `sh_info` partitioning).
    fn add_symbol(&mut self, name: &str, bind: u8, st_type: u8, shndx: u16, value: u64, size: u64) -> u32 {
        self.symbols.push(TestSym {
            name: name.to_string(),
            bind,
            st_type,
            shndx,
            value,
            size,
        });
        self.symbols.len() as u32
    }

    fn add_rela(&mut self, target_sec: u16, offset: u64, sym_idx: u32, r_type: u32, addend: i64) {
        self.relas.push((target_sec, offset, sym_idx, r_type, addend));
    }

    fn finish(self) -> Vec<u8> {
        fn push_str(tab: &mut Vec<u8>, s: &str) -> u32 {
            if s.is_empty() {
                return 0;
            }
            let off = tab.len() as u32;
            tab.extend_from_slice(s.as_bytes());
            tab.push(0);
            off
        }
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
        let pad_to = |buf: &mut Vec<u8>, align: u64| {
            while !(buf.len() as u64).is_multiple_of(align.max(1)) {
                buf.push(0);
            }
        };

        let mut rela_secs: BTreeMap<u16, Vec<u8>> = BTreeMap::new();
        for &(target, offset, sym, r_type, addend) in &self.relas {
            let bytes = rela_secs.entry(target).or_default();
            bytes.extend_from_slice(&offset.to_le_bytes());
            bytes.extend_from_slice(&(((sym as u64) << 32) | r_type as u64).to_le_bytes());
            bytes.extend_from_slice(&addend.to_le_bytes());
        }

        let mut strtab = vec![0u8];
        let first_global = 1 + self.symbols.iter().filter(|s| s.bind == STB_LOCAL).count() as u32;
        let mut symtab = vec![0u8; ELF64_SYM_SIZE];
        for sym in &self.symbols {
            let mut entry = [0u8; ELF64_SYM_SIZE];
            write_u32_le(&mut entry, 0, push_str(&mut strtab, &sym.name));
            entry[4] = (sym.bind << 4) | (sym.st_type & 0xf);
            write_u16_le(&mut entry, 6, sym.shndx);
            write_u64_le(&mut entry, 8, sym.value);
            write_u64_le(&mut entry, 16, sym.size);
            symtab.extend_from_slice(&entry);
        }

        let symtab_shndx = (1 + self.sections.len() + rela_secs.len()) as u32;
        let strtab_shndx = symtab_shndx + 1;
        let shstrtab_shndx = strtab_shndx + 1;

        let mut shstrtab = vec![0u8];
        let mut buf = vec![0u8; ELF64_EHDR_SIZE];
        let mut shdrs: Vec<[u8; ELF64_SHDR_SIZE]> = vec![[0u8; ELF64_SHDR_SIZE]];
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
        for (target, rbytes) in &rela_secs {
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
                *target as u32,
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
        write_u16_le(&mut buf, 60, shdrs.len() as u16);
        write_u16_le(&mut buf, 62, shstrtab_shndx as u16);
        buf
    }
}

// ============================================================
// Linked-Output Inspection Helpers (independent of the linker's own emit code)
// ============================================================
#[derive(Debug, Clone, Copy)]
struct SecInfo {
    vma: u64,
    foff: usize,
    size: usize,
    sh_type: u32,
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
    size: u64,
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
                    size: read_u64_le(tab, off + 16).unwrap(),
                }
            })
            .collect()
    }

    fn dynsyms(&self) -> Vec<OutSym> {
        self.syms_of(".dynsym", ".dynstr")
    }

    fn symtab(&self) -> Vec<OutSym> {
        self.syms_of(".symtab", ".strtab")
    }

    fn rela_dyn(&self) -> Vec<DynReloc> {
        if !self.secs.contains_key(".rela.dyn") {
            return Vec::new();
        }
        let dynsyms = self.dynsyms();
        let tab = self.sec_bytes(".rela.dyn");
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

    /// The file bytes of the `len` bytes at virtual address `vma` (inside a `PROGBITS` section).
    fn bytes_at(&self, vma: u64, len: usize) -> &[u8] {
        let sec = self
            .secs
            .values()
            .find(|s| {
                s.sh_type == SHT_PROGBITS && s.vma != 0 && vma >= s.vma && vma + len as u64 <= s.vma + s.size as u64
            })
            .unwrap_or_else(|| panic!("no PROGBITS section holds {vma:#x}..+{len}"));
        let off = sec.foff + (vma - sec.vma) as usize;
        &self.bytes[off..off + len]
    }

    /// `(address, code bytes)` of the function symbol `name` (from `.symtab`).
    fn func(&self, name: &str) -> (u64, Vec<u8>) {
        let sym = self
            .symtab()
            .into_iter()
            .find(|s| s.name == name && s.st_type == STT_FUNC)
            .unwrap_or_else(|| panic!("no function symbol {name} in .symtab"));
        (sym.value, self.bytes_at(sym.value, sym.size as usize).to_vec())
    }

    fn u32_at(&self, vma: u64) -> u32 {
        read_u32_le(self.bytes_at(vma, 4), 0).unwrap()
    }

    /// Is `[vma, vma + len)` inside `.got`?
    fn in_got(&self, vma: u64, len: u64) -> bool {
        let got = self.sec(".got");
        vma >= got.vma && vma + len <= got.vma + got.size as u64
    }

    /// PT_TLS `(p_memsz, p_align)`.
    fn tls_segment(&self) -> (u64, u64) {
        let phoff = read_u64_le(&self.bytes, 32).unwrap() as usize;
        let phnum = read_u16_le(&self.bytes, 56).unwrap() as usize;
        (0..phnum)
            .map(|i| phoff + i * ELF64_PHDR_SIZE)
            .find(|&off| read_u32_le(&self.bytes, off).unwrap() == PT_TLS)
            .map(|off| {
                (
                    read_u64_le(&self.bytes, off + 40).unwrap(),
                    read_u64_le(&self.bytes, off + 48).unwrap(),
                )
            })
            .expect("output has a PT_TLS segment")
    }
}

/// x86-64 (TLS variant II) thread-pointer offset of module TLS offset `off`.
fn x86_tpoff(elf: &OutElf, off: u64) -> i32 {
    let (memsz, align) = elf.tls_segment();
    (off as i64 - memsz.next_multiple_of(align.max(1)) as i64) as i32
}

/// AArch64 (TLS variant I) thread-pointer offset of module TLS offset `off`: the TLS block
/// starts after the 16-byte TCB, rounded up to the segment alignment.
fn a64_tpoff(elf: &OutElf, off: u64) -> u32 {
    let (_, align) = elf.tls_segment();
    (16u64.next_multiple_of(align.max(1)) + off) as u32
}

/// The `.symver` / version tables of a linked file as `readelf` prints them, reduced to what
/// is link-order independent.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
#[derive(Debug, Default, PartialEq, Eq)]
struct VersionView {
    /// `.dynsym` names with their version suffix (`foo@VER`, `foo@@VER`), minus `ignored`.
    dynsyms: BTreeSet<String>,
    /// `.gnu.version_r`: `(file, version name, flags)`.
    needs: BTreeSet<(String, String, String)>,
    /// `.gnu.version_d`: `(version name, flags)`.
    defs: BTreeSet<(String, String)>,
}

/// Parse `readelf --dyn-syms -V -W` output. Symbols for which `keep` is false are dropped, as
/// are version requirements that no kept symbol uses.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
fn version_view(file: &Path, keep: impl Fn(&str, bool) -> bool) -> Option<VersionView> {
    if !tool_on_path("readelf") {
        eprintln!("note: readelf not on PATH; skipping readelf assertions");
        return None;
    }
    let out = Command::new("readelf")
        .args(["--dyn-syms", "-V", "-W"])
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
    let txt = String::from_utf8_lossy(&out.stdout).into_owned();
    let mut view = VersionView::default();
    let mut used_versions: BTreeSet<String> = BTreeSet::new();
    let mut need_file = String::new();
    let field = |line: &str, key: &str| -> Option<String> {
        let rest = &line[line.find(key)? + key.len()..];
        Some(rest.split_whitespace().next().unwrap_or("").to_string())
    };
    let mut in_dynsym = false;
    for line in txt.lines() {
        if line.starts_with("Symbol table") {
            in_dynsym = true;
            continue;
        }
        if line.starts_with("Version") {
            in_dynsym = false;
            continue;
        }
        let cols: Vec<&str> = line.split_whitespace().collect();
        if in_dynsym {
            // `Num: Value Size Type Bind Vis Ndx Name [(idx)]`
            if cols.len() < 8 || cols[0].trim_end_matches(':').parse::<u32>().is_err() {
                continue;
            }
            if matches!(cols[3], "SECTION" | "FILE") || cols[4] == "LOCAL" {
                continue;
            }
            let (name, is_undef) = (cols[7], cols[6] == "UND");
            let base = name.split('@').next().unwrap();
            // GNU `ld` also puts one `ABS` symbol per version node into `.dynsym`.
            if cols[6] == "ABS" || !keep(base, is_undef) {
                continue;
            }
            if let (true, Some((_, version, _))) = (is_undef, split_versioned_name(name)) {
                used_versions.insert(version.to_string());
            }
            view.dynsyms.insert(name.to_string());
        } else if line.contains("File:") && line.contains("Cnt:") {
            need_file = field(line, "File:").unwrap();
        } else if line.contains("Name:") && line.contains("Flags:") && line.contains("Version:") {
            view.needs.insert((
                need_file.clone(),
                field(line, "Name:").unwrap(),
                field(line, "Flags:").unwrap(),
            ));
        } else if line.contains("Rev:") && line.contains("Index:") {
            view.defs
                .insert((field(line, "Name:").unwrap(), field(line, "Flags:").unwrap()));
        }
    }
    view.needs.retain(|(_, version, _)| used_versions.contains(version));
    Some(view)
}

// ============================================================
// 1. `.symver` Name Syntax
// ============================================================
#[test]
fn test_split_versioned_name_default_and_hidden_forms() {
    assert_eq!(split_versioned_name("foo@@VER_2"), Some(("foo", "VER_2", true)));
    assert_eq!(split_versioned_name("foo@VER_1"), Some(("foo", "VER_1", false)));
    assert_eq!(split_versioned_name("memcpy@GLIBC_2.17"), Some(("memcpy", "GLIBC_2.17", false)));
    for unversioned in ["foo", "foo@", "foo@@", "@VER", "@@VER", "foo@a@b", ""] {
        assert_eq!(split_versioned_name(unversioned), None, "{unversioned:?}");
    }
}

// ============================================================
// 2. `EM_X86_64` gnu2 Descriptors and GD / LD Transitions (synthetic, exact bytes)
// ============================================================
const X86_TEXT: u64 = SHF_ALLOC | SHF_EXECINSTR;
const TLS_DATA: u64 = SHF_ALLOC | SHF_WRITE | SHF_TLS;

/// `leaq sym@tlsdesc(%rip), %rax; [nop;] call *sym@tlscall(%rax); ret`.
fn push_x86_tlsdesc(b: &mut ObjBuilder, code: &mut Vec<u8>, s_text: u16, sym: u32, gap: bool) {
    let base = code.len() as u64;
    code.extend_from_slice(&[0x48, 0x8d, 0x05, 0, 0, 0, 0]);
    if gap {
        code.push(0x90);
    }
    let call_off = code.len() as u64;
    code.extend_from_slice(&[0xff, 0x10, 0xc3]);
    b.add_rela(s_text, base + 3, sym, R_X86_64_GOTPC32_TLSDESC, -4);
    b.add_rela(s_text, call_off, sym, R_X86_64_TLSDESC_CALL, 0);
}

/// The canonical 16-byte General-Dynamic sequence + `ret`, calling `__tls_get_addr` through
/// the PLT (`indirect == false`) or its `.got` slot (`-fno-plt`).
fn push_x86_tlsgd(b: &mut ObjBuilder, code: &mut Vec<u8>, s_text: u16, sym: u32, tga: u32, indirect: bool) {
    let base = code.len() as u64;
    code.extend_from_slice(&[0x66, 0x48, 0x8d, 0x3d, 0, 0, 0, 0]);
    if indirect {
        code.extend_from_slice(&[0x66, 0x48, 0xff, 0x15, 0, 0, 0, 0]);
    } else {
        code.extend_from_slice(&[0x66, 0x66, 0x48, 0xe8, 0, 0, 0, 0]);
    }
    code.push(0xc3);
    b.add_rela(s_text, base + 4, sym, R_X86_64_TLSGD, -4);
    let call_type = if indirect { R_X86_64_GOTPCRELX } else { R_X86_64_PLT32 };
    b.add_rela(s_text, base + 12, tga, call_type, -4);
}

/// A DSO defining the thread-local `ext_tls` (8 bytes of `.tdata`), linked by `gpucc-ld`.
fn build_tls_dep_dso(dir: &Path, e_machine: u16) -> PathBuf {
    let mut b = ObjBuilder::new(e_machine);
    let s_tdata = b.add_section(".tdata", SHT_PROGBITS, TLS_DATA, 8, 0x5555u64.to_le_bytes().to_vec());
    b.add_symbol("ext_tls", STB_GLOBAL, STT_TLS, s_tdata, 0, 8);
    let obj = dir.join("dep.o");
    let so = dir.join("libdep.so");
    fs::write(&obj, b.finish()).unwrap();
    link_files(
        &[&obj],
        &so,
        &LinkerConfig {
            output_kind: OutputKind::SharedLib,
            soname: Some("libdep.so".to_string()),
            ..LinkerConfig::default()
        },
    )
    .expect("link libdep.so");
    so
}

/// x86-64 `gnu2` object:
/// - `desc_global`: descriptor access to the exported `tls_g` (`.tdata + 8`)
/// - `desc_static`: descriptor access to the `STB_LOCAL` `tls_s` (`.tbss + 8`), with an
///   instruction between the `lea` and the `call` (the two relocations are independent)
/// - `desc_ext` (only with `with_ext`): descriptor access to the undefined `ext_tls`
fn build_x86_gnu2_object(with_ext: bool) -> Vec<u8> {
    let mut b = ObjBuilder::new(EM_X86_64);
    let s_text = b.add_section(".text", SHT_PROGBITS, X86_TEXT, 16, Vec::new());
    let mut tdata = 0x1111u64.to_le_bytes().to_vec();
    tdata.extend_from_slice(&0x2222u64.to_le_bytes());
    let s_tdata = b.add_section(".tdata", SHT_PROGBITS, TLS_DATA, 8, tdata);
    let s_tbss = b.add_section(".tbss", SHT_NOBITS, TLS_DATA, 8, vec![0; 16]);

    let sym_s = b.add_symbol("tls_s", STB_LOCAL, STT_TLS, s_tbss, 8, 8);
    let sym_g = b.add_symbol("tls_g", STB_GLOBAL, STT_TLS, s_tdata, 8, 8);
    let mut code = Vec::new();
    push_x86_tlsdesc(&mut b, &mut code, s_text, sym_g, false);
    b.add_symbol("desc_global", STB_GLOBAL, STT_FUNC, s_text, 0, 10);
    push_x86_tlsdesc(&mut b, &mut code, s_text, sym_s, true);
    b.add_symbol("desc_static", STB_GLOBAL, STT_FUNC, s_text, 10, 11);
    b.add_symbol("_start", STB_GLOBAL, STT_FUNC, s_text, 0, 0);
    if with_ext {
        let sym_e = b.add_symbol("ext_tls", STB_GLOBAL, STT_TLS, SHN_UNDEF, 0, 0);
        push_x86_tlsdesc(&mut b, &mut code, s_text, sym_e, false);
        b.add_symbol("desc_ext", STB_GLOBAL, STT_FUNC, s_text, 21, 10);
    }
    b.sections[s_text as usize - 1].data = code;
    b.finish()
}

/// The `.got` address a RIP-relative 4-byte field at `field_vma` (ending its instruction)
/// refers to.
fn rip_target(elf: &OutElf, field_vma: u64) -> u64 {
    (field_vma as i64 + 4 + elf.u32_at(field_vma) as i32 as i64) as u64
}

#[test]
fn test_x86_64_gnu2_tlsdesc_got_descriptors_in_shared_and_le_ie_transitions_in_executables() {
    let dir = test_dir("x86_64_gnu2_synthetic");
    let obj = dir.join("gnu2.o");
    let obj_ext = dir.join("gnu2_ext.o");
    fs::write(&obj, build_x86_gnu2_object(false)).unwrap();
    fs::write(&obj_ext, build_x86_gnu2_object(true)).unwrap();
    let libdep = build_tls_dep_dso(&dir, EM_X86_64);

    // --- `-shared`: 16-byte descriptors + `R_X86_64_TLSDESC`, code left as written ---------
    let so = dir.join("libgnu2.so");
    link_files(
        &[&obj_ext],
        &so,
        &LinkerConfig {
            output_kind: OutputKind::SharedLib,
            ..LinkerConfig::default()
        },
    )
    .expect("link gnu2 -shared");
    let elf = OutElf::load(&so);
    let relocs = elf.rela_dyn();
    let mut descs: Vec<(String, i64)> = relocs
        .iter()
        .filter(|r| r.r_type == R_X86_64_TLSDESC)
        .map(|r| (r.sym_name.clone(), r.addend))
        .collect();
    descs.sort();
    // `tls_s` is local: `r_sym = 0`, addend = its module TLS offset (`.tdata` 16 + 8).
    assert_eq!(
        descs,
        [(String::new(), 24), ("ext_tls".to_string(), 0), ("tls_g".to_string(), 0)],
        "{relocs:?}"
    );
    assert_eq!(relocs.len(), 3, "{relocs:?}");
    let mut desc_slots = Vec::new();
    for (name, sym, call_off) in [("desc_global", "tls_g", 7), ("desc_static", "", 8), ("desc_ext", "ext_tls", 7)] {
        let (vma, code) = elf.func(name);
        assert_eq!(code[..3], [0x48, 0x8d, 0x05], "{name}: lea kept");
        assert_eq!(code[call_off..call_off + 2], [0xff, 0x10], "{name}: call *(%rax) kept");
        let slot = rip_target(&elf, vma + 3);
        assert!(elf.in_got(slot, 16), "{name}: {slot:#x} is not a .got descriptor");
        let reloc = relocs.iter().find(|r| r.r_offset == slot).expect("descriptor relocation");
        assert_eq!((reloc.r_type, reloc.sym_name.as_str()), (R_X86_64_TLSDESC, sym), "{name}");
        desc_slots.push(slot);
    }
    desc_slots.sort_unstable();
    assert!(desc_slots.windows(2).all(|w| w[1] - w[0] >= 16), "descriptors overlap: {desc_slots:x?}");
    assert_eq!(elf.dyn_tag(DT_FLAGS).unwrap_or(0) & DF_STATIC_TLS, 0, "descriptors are not static TLS");

    // --- static executable: Local-Exec, no `.got` descriptor, no dynamic relocation --------
    let exe = dir.join("gnu2_static");
    link_files(&[&obj], &exe, &LinkerConfig::default()).expect("link gnu2 static exe");
    let elf = OutElf::load(&exe);
    assert!(!elf.secs.contains_key(".rela.dyn"));
    // GNU `ld`: `48 c7 c0 imm32` (`movq $tpoff, %rax`) and `66 90` (`xchg %ax, %ax`).
    let mut want = vec![0x48, 0xc7, 0xc0];
    want.extend_from_slice(&x86_tpoff(&elf, 8).to_le_bytes());
    want.extend_from_slice(&[0x66, 0x90, 0xc3]);
    assert_eq!(elf.func("desc_global").1, want);
    assert_eq!(x86_tpoff(&elf, 8), -24, "32-byte TLS block: tls_g at %fs:-24");
    let mut want = vec![0x48, 0xc7, 0xc0];
    want.extend_from_slice(&x86_tpoff(&elf, 24).to_le_bytes());
    want.extend_from_slice(&[0x90, 0x66, 0x90, 0xc3]);
    assert_eq!(elf.func("desc_static").1, want);

    // --- dynamic executable: own TLS Local-Exec, the DSO's `ext_tls` Initial-Exec ----------
    for (kind, name) in [(OutputKind::DynamicExec, "gnu2_dyn"), (OutputKind::PieExec, "gnu2_pie")] {
        let exe = dir.join(name);
        link_files(
            &[&obj_ext, &libdep],
            &exe,
            &LinkerConfig {
                output_kind: kind,
                dynamic_linker: Some("/lib64/ld-linux-x86-64.so.2".to_string()),
                ..LinkerConfig::default()
            },
        )
        .unwrap_or_else(|e| panic!("link {name}: {e}"));
        let elf = OutElf::load(&exe);
        let mut want = vec![0x48, 0xc7, 0xc0];
        want.extend_from_slice(&x86_tpoff(&elf, 8).to_le_bytes());
        want.extend_from_slice(&[0x66, 0x90, 0xc3]);
        assert_eq!(elf.func("desc_global").1, want, "{name}");
        // GNU `ld`: `48 8b 05 disp32` (`movq ext_tls@gottpoff(%rip), %rax`) and `66 90`.
        let (vma, code) = elf.func("desc_ext");
        assert_eq!(code[..3], [0x48, 0x8b, 0x05], "{name}");
        assert_eq!(code[7..], [0x66, 0x90, 0xc3], "{name}");
        let slot = rip_target(&elf, vma + 3);
        assert!(elf.in_got(slot, 8), "{name}: {slot:#x} outside .got");
        let tls_relocs: Vec<DynReloc> = elf
            .rela_dyn()
            .into_iter()
            .filter(|r| r.r_type != R_X86_64_RELATIVE)
            .collect();
        assert_eq!(
            tls_relocs,
            [DynReloc {
                r_offset: slot,
                r_type: R_X86_64_TPOFF64,
                sym_name: "ext_tls".to_string(),
                addend: 0
            }],
            "{name}"
        );
        assert!(!elf.dynsyms().iter().any(|s| s.name == "__tls_get_addr"), "{name}");
    }
}

/// x86-64 `gnu` dialect object: `gd_global` / `gd_static` (PLT call), `gd_static_noplt`
/// (`call *__tls_get_addr@GOTPCREL(%rip)`), `ld_static` (Local-Dynamic + `DTPOFF32`) and,
/// with `with_ext`, `gd_ext` against the undefined `ext_tls`.
fn build_x86_gd_ld_object(with_ext: bool) -> Vec<u8> {
    let mut b = ObjBuilder::new(EM_X86_64);
    let s_text = b.add_section(".text", SHT_PROGBITS, X86_TEXT, 16, Vec::new());
    let mut tdata = 0x1111u64.to_le_bytes().to_vec();
    tdata.extend_from_slice(&0x2222u64.to_le_bytes());
    let s_tdata = b.add_section(".tdata", SHT_PROGBITS, TLS_DATA, 8, tdata);
    let s_tbss = b.add_section(".tbss", SHT_NOBITS, TLS_DATA, 8, vec![0; 16]);

    let sym_s = b.add_symbol("tls_s", STB_LOCAL, STT_TLS, s_tbss, 8, 8);
    let sym_g = b.add_symbol("tls_g", STB_GLOBAL, STT_TLS, s_tdata, 8, 8);
    let tga = b.add_symbol("__tls_get_addr", STB_GLOBAL, STT_NOTYPE, SHN_UNDEF, 0, 0);
    b.add_symbol("_start", STB_GLOBAL, STT_FUNC, s_text, 0, 0);
    let mut code = Vec::new();
    push_x86_tlsgd(&mut b, &mut code, s_text, sym_g, tga, false);
    b.add_symbol("gd_global", STB_GLOBAL, STT_FUNC, s_text, 0, 17);
    push_x86_tlsgd(&mut b, &mut code, s_text, sym_s, tga, false);
    b.add_symbol("gd_static", STB_GLOBAL, STT_FUNC, s_text, 17, 17);
    push_x86_tlsgd(&mut b, &mut code, s_text, sym_s, tga, true);
    b.add_symbol("gd_static_noplt", STB_GLOBAL, STT_FUNC, s_text, 34, 17);
    // `leaq tls_s@tlsld(%rip), %rdi; call __tls_get_addr@PLT; leaq tls_s@dtpoff(%rax), %rax; ret`
    code.extend_from_slice(&[0x48, 0x8d, 0x3d, 0, 0, 0, 0]);
    code.extend_from_slice(&[0xe8, 0, 0, 0, 0]);
    code.extend_from_slice(&[0x48, 0x8d, 0x80, 0, 0, 0, 0, 0xc3]);
    b.add_rela(s_text, 51 + 3, sym_s, R_X86_64_TLSLD, -4);
    b.add_rela(s_text, 51 + 8, tga, R_X86_64_PLT32, -4);
    b.add_rela(s_text, 51 + 15, sym_s, R_X86_64_DTPOFF32, 0);
    b.add_symbol("ld_static", STB_GLOBAL, STT_FUNC, s_text, 51, 20);
    if with_ext {
        let sym_e = b.add_symbol("ext_tls", STB_GLOBAL, STT_TLS, SHN_UNDEF, 0, 0);
        push_x86_tlsgd(&mut b, &mut code, s_text, sym_e, tga, false);
        b.add_symbol("gd_ext", STB_GLOBAL, STT_FUNC, s_text, 71, 17);
    }
    b.sections[s_text as usize - 1].data = code;
    b.finish()
}

const X86_MOV_FS0_RAX: [u8; 9] = [0x64, 0x48, 0x8b, 0x04, 0x25, 0, 0, 0, 0];

/// GNU `ld`'s GD -> LE bytes: `movq %fs:0, %rax; leaq tpoff(%rax), %rax; ret`.
fn x86_gd_le_bytes(tpoff: i32) -> Vec<u8> {
    let mut want = X86_MOV_FS0_RAX.to_vec();
    want.extend_from_slice(&[0x48, 0x8d, 0x80]);
    want.extend_from_slice(&tpoff.to_le_bytes());
    want.push(0xc3);
    want
}

#[test]
fn test_x86_64_tlsgd_tlsld_to_local_exec_and_initial_exec_transition_bytes() {
    let dir = test_dir("x86_64_gd_ld_synthetic");
    let obj = dir.join("gd.o");
    let obj_ext = dir.join("gd_ext.o");
    fs::write(&obj, build_x86_gd_ld_object(false)).unwrap();
    fs::write(&obj_ext, build_x86_gd_ld_object(true)).unwrap();
    let libdep = build_tls_dep_dso(&dir, EM_X86_64);

    // --- static executable: everything Local-Exec; `__tls_get_addr` is never needed --------
    let exe = dir.join("gd_static");
    link_files(&[&obj], &exe, &LinkerConfig::default())
        .expect("static link must not need __tls_get_addr once GD/LD are relaxed");
    let elf = OutElf::load(&exe);
    assert!(!elf.secs.contains_key(".rela.dyn"));
    assert_eq!(elf.func("gd_global").1, x86_gd_le_bytes(x86_tpoff(&elf, 8)));
    assert_eq!(elf.func("gd_static").1, x86_gd_le_bytes(x86_tpoff(&elf, 24)));
    assert_eq!(elf.func("gd_static_noplt").1, x86_gd_le_bytes(x86_tpoff(&elf, 24)));
    // GNU `ld`'s LD -> LE bytes: `.word 0x6666; .byte 0x66; movq %fs:0, %rax`, and the
    // `DTPOFF32` of `leaq tls_s@dtpoff(%rax), %rax` becomes the TP offset.
    let mut want = vec![0x66, 0x66, 0x66];
    want.extend_from_slice(&X86_MOV_FS0_RAX);
    want.extend_from_slice(&[0x48, 0x8d, 0x80]);
    want.extend_from_slice(&x86_tpoff(&elf, 24).to_le_bytes());
    want.push(0xc3);
    assert_eq!(elf.func("ld_static").1, want);

    // --- dynamic executable: own TLS Local-Exec, the DSO's `ext_tls` Initial-Exec ----------
    let exe = dir.join("gd_dyn");
    let dyn_cfg = LinkerConfig {
        output_kind: OutputKind::DynamicExec,
        dynamic_linker: Some("/lib64/ld-linux-x86-64.so.2".to_string()),
        ..LinkerConfig::default()
    };
    link_files(&[&obj_ext, &libdep], &exe, &dyn_cfg).expect("link gd_dyn");
    let elf = OutElf::load(&exe);
    assert_eq!(elf.func("gd_global").1, x86_gd_le_bytes(x86_tpoff(&elf, 8)));
    // GNU `ld`'s GD -> IE bytes: `movq %fs:0, %rax; addq ext_tls@gottpoff(%rip), %rax`.
    let (vma, code) = elf.func("gd_ext");
    assert_eq!(code[..9], X86_MOV_FS0_RAX);
    assert_eq!(code[9..12], [0x48, 0x03, 0x05]);
    assert_eq!(code[16], 0xc3);
    let slot = rip_target(&elf, vma + 12);
    assert!(elf.in_got(slot, 8), "{slot:#x} outside .got");
    assert_eq!(
        elf.rela_dyn(),
        [DynReloc {
            r_offset: slot,
            r_type: R_X86_64_TPOFF64,
            sym_name: "ext_tls".to_string(),
            addend: 0
        }]
    );
    assert!(!elf.dynsyms().iter().any(|s| s.name == "__tls_get_addr"));
    assert!(!elf.secs.contains_key(".rela.plt"), "no PLT import survives the transitions");

    // --- `tls_optimize: false`: the sequences and their `tls_index` pairs are kept ---------
    let exe = dir.join("gd_dyn_noopt");
    let err = link_files(
        &[&obj_ext, &libdep],
        &exe,
        &LinkerConfig {
            tls_optimize: false,
            ..dyn_cfg
        },
    )
    .expect_err("unrelaxed GD needs __tls_get_addr, which nothing here defines");
    assert!(
        matches!(&err, LinkError::UndefinedSymbol { symbol, .. } if symbol == "__tls_get_addr"),
        "{err}"
    );
}

// ============================================================
// 3. `EM_AARCH64` Traditional General-Dynamic (synthetic, exact instructions)
// ============================================================
const A64_ADRP_X0: u32 = 0x9000_0000;
const A64_ADD_X0_X0: u32 = 0x9100_0000;
const A64_BL: u32 = 0x9400_0000;
const A64_NOP: u32 = 0xd503_201f;
const A64_RET: u32 = 0xd65f_03c0;
const A64_MRS_X1_TPIDR_EL0: u32 = 0xd53b_d041;
const A64_ADD_X0_X1_X0: u32 = 0x8b00_0020;

/// `adrp x0, :tlsgd:sym; add x0, x0, :tlsgd_lo12:sym; bl __tls_get_addr; nop; ret`.
fn push_a64_tlsgd(b: &mut ObjBuilder, code: &mut Vec<u8>, s_text: u16, sym: u32, tga: u32) {
    let base = code.len() as u64;
    for insn in [A64_ADRP_X0, A64_ADD_X0_X0, A64_BL, A64_NOP, A64_RET] {
        code.extend_from_slice(&insn.to_le_bytes());
    }
    b.add_rela(s_text, base, sym, R_AARCH64_TLSGD_ADR_PAGE21, 0);
    b.add_rela(s_text, base + 4, sym, R_AARCH64_TLSGD_ADD_LO12_NC, 0);
    b.add_rela(s_text, base + 8, tga, R_AARCH64_CALL26, 0);
}

/// AArch64 `-mtls-dialect=trad` object: `gd_global` (exported `tls_g`, `.tdata + 8`),
/// `gd_static` (`STB_LOCAL` `tls_s`, `.tbss + 8`) and, with `with_ext`, `gd_ext` (undefined
/// `ext_tls`).
fn build_a64_gd_object(with_ext: bool) -> Vec<u8> {
    let mut b = ObjBuilder::new(EM_AARCH64);
    let s_text = b.add_section(".text", SHT_PROGBITS, X86_TEXT, 4, Vec::new());
    let mut tdata = 0x1111u64.to_le_bytes().to_vec();
    tdata.extend_from_slice(&0x2222u64.to_le_bytes());
    let s_tdata = b.add_section(".tdata", SHT_PROGBITS, TLS_DATA, 8, tdata);
    let s_tbss = b.add_section(".tbss", SHT_NOBITS, TLS_DATA, 8, vec![0; 16]);

    let sym_s = b.add_symbol("tls_s", STB_LOCAL, STT_TLS, s_tbss, 8, 8);
    let sym_g = b.add_symbol("tls_g", STB_GLOBAL, STT_TLS, s_tdata, 8, 8);
    let tga = b.add_symbol("__tls_get_addr", STB_GLOBAL, STT_NOTYPE, SHN_UNDEF, 0, 0);
    b.add_symbol("_start", STB_GLOBAL, STT_FUNC, s_text, 0, 0);
    let mut code = Vec::new();
    push_a64_tlsgd(&mut b, &mut code, s_text, sym_g, tga);
    b.add_symbol("gd_global", STB_GLOBAL, STT_FUNC, s_text, 0, 20);
    push_a64_tlsgd(&mut b, &mut code, s_text, sym_s, tga);
    b.add_symbol("gd_static", STB_GLOBAL, STT_FUNC, s_text, 20, 20);
    if with_ext {
        let sym_e = b.add_symbol("ext_tls", STB_GLOBAL, STT_TLS, SHN_UNDEF, 0, 0);
        push_a64_tlsgd(&mut b, &mut code, s_text, sym_e, tga);
        b.add_symbol("gd_ext", STB_GLOBAL, STT_FUNC, s_text, 40, 20);
    }
    b.sections[s_text as usize - 1].data = code;
    b.finish()
}

fn a64_words(code: &[u8]) -> Vec<u32> {
    code.chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect()
}

/// The address `adrp x0, PAGE` at `vma` + the following instruction's 12-bit offset (an
/// `add` immediate, or an `ldr` offset scaled by 8) refer to.
fn a64_adrp_pair_target(vma: u64, adrp: u32, lo_insn: u32) -> u64 {
    let imm = (((adrp >> 5) & 0x7ffff) << 2) | ((adrp >> 29) & 3);
    let page_delta = ((imm as i64) << 43 >> 43) << 12;
    let lo12 = ((lo_insn >> 10) & 0xfff) as u64;
    let lo = if lo_insn & 0xffc0_0000 == 0xf940_0000 { lo12 * 8 } else { lo12 };
    ((vma & !0xfff) as i64 + page_delta) as u64 + lo
}

/// GNU `ld`'s AArch64 GD -> LE instructions for a TP offset.
fn a64_gd_le_words(tpoff: u32) -> [u32; 5] {
    [
        0xd2a0_0000 | ((tpoff >> 16) << 5), // movz x0, #hi16, lsl #16
        0xf280_0000 | ((tpoff & 0xffff) << 5), // movk x0, #lo16
        A64_MRS_X1_TPIDR_EL0,
        A64_ADD_X0_X1_X0,
        A64_RET,
    ]
}

#[test]
fn test_aarch64_tlsgd_dtpmod_dtprel_pairs_in_shared_and_le_ie_transitions_in_executables() {
    let dir = test_dir("aarch64_tlsgd_synthetic");
    let obj = dir.join("a64gd.o");
    let obj_ext = dir.join("a64gd_ext.o");
    fs::write(&obj, build_a64_gd_object(false)).unwrap();
    fs::write(&obj_ext, build_a64_gd_object(true)).unwrap();
    let libdep = build_tls_dep_dso(&dir, EM_AARCH64);

    // --- `-shared`: `tls_index` pairs with DTPMOD / DTPREL, the call goes through the PLT ---
    let so = dir.join("liba64gd.so");
    link_files(
        &[&obj_ext],
        &so,
        &LinkerConfig {
            output_kind: OutputKind::SharedLib,
            ..LinkerConfig::default()
        },
    )
    .expect("link AArch64 TLSGD -shared");
    let elf = OutElf::load(&so);
    let relocs = elf.rela_dyn();
    let at = |r_offset: u64| -> Vec<(u32, &str, i64)> {
        relocs
            .iter()
            .filter(|r| r.r_offset == r_offset)
            .map(|r| (r.r_type, r.sym_name.as_str(), r.addend))
            .collect()
    };
    let mut pairs = Vec::new();
    for (name, sym) in [("gd_global", "tls_g"), ("gd_static", ""), ("gd_ext", "ext_tls")] {
        let (vma, code) = elf.func(name);
        let w = a64_words(&code);
        assert_eq!(w[0] & 0x9f00_001f, A64_ADRP_X0, "{name}: adrp x0 kept");
        assert_eq!(w[1] & 0xffc0_03ff, A64_ADD_X0_X0, "{name}: add x0, x0 kept");
        assert_eq!(w[2] & 0xfc00_0000, A64_BL, "{name}: bl kept");
        assert_eq!(w[3..], [A64_NOP, A64_RET], "{name}");
        let pair = a64_adrp_pair_target(vma, w[0], w[1]);
        assert!(elf.in_got(pair, 16), "{name}: {pair:#x} is not a .got pair");
        assert_eq!(at(pair), [(R_AARCH64_TLS_DTPMOD, sym, 0)], "{name}: module id word");
        if sym.is_empty() {
            // Local symbol: the offset word is a link-time constant (`.tdata` 16 + 8).
            assert!(at(pair + 8).is_empty(), "{name}");
            assert_eq!(read_u64_le(elf.bytes_at(pair + 8, 8), 0).unwrap(), 24, "{name}");
        } else {
            assert_eq!(at(pair + 8), [(R_AARCH64_TLS_DTPREL, sym, 0)], "{name}: offset word");
        }
        pairs.push(pair);
    }
    pairs.sort_unstable();
    assert!(pairs.windows(2).all(|w| w[1] - w[0] >= 16), "pairs overlap: {pairs:x?}");
    assert_eq!(relocs.len(), 5, "{relocs:?}");
    assert!(elf.dynsyms().iter().any(|s| s.name == "__tls_get_addr" && s.shndx == SHN_UNDEF));
    assert_eq!(elf.dyn_tag(DT_FLAGS).unwrap_or(0) & DF_STATIC_TLS, 0);

    // --- static executable: Local-Exec, `__tls_get_addr` never needed ----------------------
    let exe = dir.join("a64gd_static");
    link_files(&[&obj], &exe, &LinkerConfig::default())
        .expect("static link must not need __tls_get_addr once GD is relaxed");
    let elf = OutElf::load(&exe);
    assert!(!elf.secs.contains_key(".rela.dyn"));
    assert_eq!(a64_tpoff(&elf, 8), 24, "16-byte TCB, then tls_g at .tdata + 8");
    assert_eq!(a64_words(&elf.func("gd_global").1), a64_gd_le_words(a64_tpoff(&elf, 8)));
    assert_eq!(a64_words(&elf.func("gd_static").1), a64_gd_le_words(a64_tpoff(&elf, 24)));

    // --- dynamic executable: own TLS Local-Exec, the DSO's `ext_tls` Initial-Exec ----------
    let exe = dir.join("a64gd_dyn");
    let dyn_cfg = LinkerConfig {
        output_kind: OutputKind::DynamicExec,
        dynamic_linker: Some("/lib/ld-linux-aarch64.so.1".to_string()),
        ..LinkerConfig::default()
    };
    link_files(&[&obj_ext, &libdep], &exe, &dyn_cfg).expect("link a64gd_dyn");
    let elf = OutElf::load(&exe);
    assert_eq!(a64_words(&elf.func("gd_global").1), a64_gd_le_words(a64_tpoff(&elf, 8)));
    // GNU `ld`: `adrp x0, :gottprel:ext_tls; ldr x0, [x0, :gottprel_lo12:ext_tls];
    //            mrs x1, tpidr_el0; add x0, x1, x0`.
    let (vma, code) = elf.func("gd_ext");
    let w = a64_words(&code);
    assert_eq!(w[0] & 0x9f00_001f, A64_ADRP_X0);
    assert_eq!(w[1] & 0xffc0_03ff, 0xf940_0000, "ldr x0, [x0, #lo12]");
    assert_eq!(w[2..], [A64_MRS_X1_TPIDR_EL0, A64_ADD_X0_X1_X0, A64_RET]);
    let slot = a64_adrp_pair_target(vma, w[0], w[1]);
    assert!(elf.in_got(slot, 8), "{slot:#x} outside .got");
    assert_eq!(
        elf.rela_dyn(),
        [DynReloc {
            r_offset: slot,
            r_type: R_AARCH64_TLS_TPREL64,
            sym_name: "ext_tls".to_string(),
            addend: 0
        }]
    );
    assert!(!elf.dynsyms().iter().any(|s| s.name == "__tls_get_addr"));

    // --- `tls_optimize: false`: the calls stay, so `__tls_get_addr` must resolve ------------
    let err = link_files(
        &[&obj_ext, &libdep],
        dir.join("a64gd_dyn_noopt"),
        &LinkerConfig {
            tls_optimize: false,
            ..dyn_cfg
        },
    )
    .expect_err("unrelaxed GD needs __tls_get_addr, which nothing here defines");
    assert!(
        matches!(&err, LinkError::UndefinedSymbol { symbol, .. } if symbol == "__tls_get_addr"),
        "{err}"
    );
}

// ============================================================
// 4. `.symver` Definitions / References and Hidden-Symbol Demotion (synthetic)
// ============================================================
/// One `ret`-sized function per name in `defs` plus undefined references `undefs`.
fn build_symver_object(e_machine: u16, defs: &[&str], undefs: &[&str]) -> Vec<u8> {
    let mut b = ObjBuilder::new(e_machine);
    let insn: &[u8] = if e_machine == EM_AARCH64 { &[0xc0, 0x03, 0x5f, 0xd6] } else { &[0xc3, 0x90, 0x90, 0x90] };
    let code: Vec<u8> = insn.iter().copied().cycle().take(4 * defs.len().max(1)).collect();
    let s_text = b.add_section(".text", SHT_PROGBITS, X86_TEXT, 4, code);
    let s_data = b.add_section(".data", SHT_PROGBITS, SHF_ALLOC | SHF_WRITE, 8, vec![0; 8 * undefs.len().max(1)]);
    for (i, name) in defs.iter().enumerate() {
        b.add_symbol(name, STB_GLOBAL, STT_FUNC, s_text, 4 * i as u64, 4);
    }
    let abs64 = if e_machine == EM_AARCH64 { R_AARCH64_ABS64 } else { R_X86_64_64 };
    for (i, name) in undefs.iter().enumerate() {
        let sym = b.add_symbol(name, STB_GLOBAL, STT_NOTYPE, SHN_UNDEF, 0, 0);
        b.add_rela(s_data, 8 * i as u64, sym, abs64, 0);
    }
    b.finish()
}

/// `.gnu.version` index (with `VERSYM_HIDDEN`) of each `.dynsym` entry, by position.
fn versym_table(elf: &OutElf) -> Vec<u16> {
    let tab = elf.sec_bytes(".gnu.version");
    (0..tab.len() / 2).map(|i| read_u16_le(tab, i * 2).unwrap()).collect()
}

/// Walk `.gnu.version_r`: `file -> [(version name, vna_other, vna_hash)]`.
fn verneed_entries(elf: &OutElf) -> BTreeMap<String, Vec<(String, u16, u32)>> {
    let tab = elf.sec_bytes(".gnu.version_r");
    let strs = elf.sec_bytes(".dynstr");
    let name = |off: u32| read_cstr(strs, off as usize).unwrap().to_string();
    let mut out = BTreeMap::new();
    let mut vn = 0usize;
    loop {
        assert_eq!(read_u16_le(tab, vn).unwrap(), 1, "vn_version");
        let cnt = read_u16_le(tab, vn + 2).unwrap();
        let file = name(read_u32_le(tab, vn + 4).unwrap());
        let mut aux = vn + read_u32_le(tab, vn + 8).unwrap() as usize;
        let mut versions = Vec::new();
        for _ in 0..cnt {
            versions.push((
                name(read_u32_le(tab, aux + 8).unwrap()),
                read_u16_le(tab, aux + 6).unwrap(),
                read_u32_le(tab, aux).unwrap(),
            ));
            aux += read_u32_le(tab, aux + 12).unwrap() as usize;
        }
        out.insert(file, versions);
        let next = read_u32_le(tab, vn + 12).unwrap() as usize;
        if next == 0 {
            return out;
        }
        vn += next;
    }
}

#[test]
fn test_symver_definitions_references_verneed_and_local_demotion() {
    let dir = test_dir("symver_synthetic");
    let lib_o = dir.join("sv.o");
    let use_o = dir.join("sv_use.o");
    // `foo@SV_1.0` (compat) and `foo@@SV_2.0` (default) + the aliases GAS leaves behind, an
    // exported `bar`, and `secret` which the script hides.
    fs::write(
        &lib_o,
        build_symver_object(EM_X86_64, &["foo@SV_1.0", "foo@@SV_2.0", "bar", "secret", "foo_v1", "foo_v2"], &[]),
    )
    .unwrap();
    // A second object of the same library binds to the compat and the default version.
    fs::write(&use_o, build_symver_object(EM_X86_64, &["user"], &["foo@SV_1.0", "foo", "secret"])).unwrap();
    let script = VersionScript::parse(
        "sv.map",
        b"SV_1.0 { global: foo; bar; user; local: *; };\nSV_2.0 { global: foo; } SV_1.0;\n",
    )
    .unwrap();
    let so = dir.join("libsv.so");
    let shared_cfg = LinkerConfig {
        output_kind: OutputKind::SharedLib,
        soname: Some("libsv.so".to_string()),
        version_script: Some(script),
        ..LinkerConfig::default()
    };
    link_files(&[&lib_o, &use_o], &so, &shared_cfg).expect("link libsv.so");

    let elf = OutElf::load(&so);
    let dynsyms = elf.dynsyms();
    let versym = versym_table(&elf);
    assert_eq!(versym.len(), dynsyms.len());
    // Index 1 is the base definition (the soname), then the script's nodes in order.
    let mut exported: Vec<(String, u16)> = dynsyms
        .iter()
        .zip(&versym)
        .skip(1)
        .map(|(sym, &v)| (sym.name.clone(), v))
        .collect();
    exported.sort();
    assert_eq!(
        exported,
        [
            ("bar".to_string(), 2),
            ("foo".to_string(), 3),          // foo@@SV_2.0
            ("foo".to_string(), 2 | 0x8000), // foo@SV_1.0: hidden (non-default) version
            ("user".to_string(), 2),
        ]
    );
    assert_eq!(elf.dyn_tag(DT_VERDEFNUM), Some(3));
    // The two `foo`s are different functions.
    let foo_addrs: BTreeSet<u64> = dynsyms.iter().filter(|s| s.name == "foo").map(|s| s.value).collect();
    assert_eq!(foo_addrs.len(), 2);

    // `.symtab`: everything the script hides is `STB_LOCAL`, locals precede globals, and
    // versioned definitions carry their `.symver` names.
    let symtab = elf.symtab();
    let bind_of = |name: &str| -> u8 {
        let hits: Vec<&OutSym> = symtab.iter().filter(|s| s.name == name).collect();
        assert_eq!(hits.len(), 1, ".symtab entries named {name}: {hits:?}");
        hits[0].bind
    };
    for hidden in ["secret", "foo_v1", "foo_v2"] {
        assert_eq!(bind_of(hidden), STB_LOCAL, "{hidden} is demoted to STB_LOCAL");
    }
    for (public, bind) in [("bar", STB_GLOBAL), ("user", STB_GLOBAL), ("foo@SV_1.0", STB_GLOBAL), ("foo@@SV_2.0", STB_GLOBAL)] {
        assert_eq!(bind_of(public), bind, "{public}");
    }
    let first_global = symtab.iter().position(|s| s.bind != STB_LOCAL).unwrap();
    assert!(symtab[first_global..].iter().all(|s| s.bind != STB_LOCAL), "locals precede globals");
    let symtab_shdr_info = {
        let shoff = read_u64_le(&elf.bytes, 40).unwrap() as usize;
        let shnum = read_u16_le(&elf.bytes, 60).unwrap() as usize;
        (1..shnum)
            .map(|i| shoff + i * ELF64_SHDR_SIZE)
            .find(|&off| read_u32_le(&elf.bytes, off + 4).unwrap() == SHT_SYMTAB)
            .map(|off| read_u32_le(&elf.bytes, off + 44).unwrap())
            .unwrap()
    };
    assert_eq!(symtab_shdr_info as usize, first_global, ".symtab sh_info = first non-local");
    assert!(!dynsyms.iter().any(|s| matches!(s.name.as_str(), "secret" | "foo_v1" | "foo_v2")));

    // A client: `foo` binds to the default `SV_2.0`, `foo@SV_1.0` to the compat version; the
    // executable records both requirements against libsv.so in `.gnu.version_r`.
    let client_o = dir.join("client.o");
    fs::write(&client_o, build_symver_object(EM_X86_64, &["_start"], &["foo", "foo@SV_1.0", "bar"])).unwrap();
    let exe = dir.join("client");
    link_files(
        &[&client_o, &so],
        &exe,
        &LinkerConfig {
            output_kind: OutputKind::DynamicExec,
            dynamic_linker: Some("/lib64/ld-linux-x86-64.so.2".to_string()),
            ..LinkerConfig::default()
        },
    )
    .expect("link client against libsv.so");
    let elf = OutElf::load(&exe);
    let needs = verneed_entries(&elf);
    assert_eq!(needs.keys().collect::<Vec<_>>(), ["libsv.so"]);
    let mut by_version: BTreeMap<String, u16> = BTreeMap::new();
    for (version, idx, hash) in &needs["libsv.so"] {
        assert_eq!(*hash, gpucc_ld::elf_hash(version.as_bytes()), "vna_hash of {version}");
        assert!(*idx >= 2, "version index 0 / 1 are reserved");
        by_version.insert(version.clone(), *idx);
    }
    assert_eq!(by_version.keys().collect::<Vec<_>>(), ["SV_1.0", "SV_2.0"]);
    assert_ne!(by_version["SV_1.0"], by_version["SV_2.0"]);
    assert_eq!(elf.dyn_tag(DT_VERNEEDNUM), Some(1));
    assert_eq!(elf.dyn_tag(DT_VERNEED), Some(elf.sec(".gnu.version_r").vma));
    assert_eq!(elf.dyn_tag(DT_VERSYM), Some(elf.sec(".gnu.version").vma));
    let versym = versym_table(&elf);
    let mut imports: Vec<(String, u16)> = elf
        .dynsyms()
        .iter()
        .zip(&versym)
        .filter(|(sym, _)| sym.shndx == SHN_UNDEF && !sym.name.is_empty())
        .map(|(sym, &v)| (sym.name.clone(), v))
        .collect();
    imports.sort();
    let mut want = vec![
        ("bar".to_string(), by_version["SV_1.0"]),
        ("foo".to_string(), by_version["SV_1.0"]),
        ("foo".to_string(), by_version["SV_2.0"]),
    ];
    want.sort();
    assert_eq!(imports, want);

    // A `.symver` version that no script node defines is an error in `-shared`, as in GNU ld.
    let err = link_files(
        &[&lib_o, &use_o],
        dir.join("libsv_noscript.so"),
        &LinkerConfig {
            version_script: None,
            ..shared_cfg
        },
    )
    .expect_err("foo@@SV_2.0 without a version node");
    assert!(matches!(err, LinkError::UndefinedVersion { .. }), "{err}");
    assert!(err.to_string().contains("version node not found"), "{err}");
}

// ============================================================
// 5. Live ARM64 Hardware Execution Tests
// ============================================================
#[cfg(target_arch = "aarch64")]
mod aarch64_live {
    use super::*;

    fn gcc_print_file(name: &str) -> PathBuf {
        PathBuf::from(run_ok("gcc", &[&format!("--print-file-name={name}")]).trim())
    }

    fn gcc(args: &[&str]) {
        run_ok("gcc", args);
    }

    /// Link a glibc executable from `inputs` (objects and `.so` paths) with `linker`
    /// (`gpucc-ld` or GNU `ld`): `crt1.o crti.o <inputs> -lc crtn.o`.
    fn link_glibc_exe(linker: &str, pie: bool, inputs: &[&Path], rpath: &Path, out: &Path) {
        let libc_dir = gcc_print_file("libc.so").parent().unwrap().to_path_buf();
        let crt1 = gcc_print_file(if pie { "Scrt1.o" } else { "crt1.o" });
        let (crti, crtn) = (gcc_print_file("crti.o"), gcc_print_file("crtn.o"));
        let (l_flag, rpath_flag) = (format!("-L{}", libc_dir.display()), format!("-rpath={}", rpath.display()));
        let mut args: Vec<&str> = Vec::new();
        if pie {
            args.push("-pie");
        }
        args.extend([s(&crt1), s(&crti)]);
        args.extend(inputs.iter().map(|p| s(p)));
        args.extend([
            l_flag.as_str(),
            "-lc",
            s(&crtn),
            rpath_flag.as_str(),
            "--dynamic-linker=/lib/ld-linux-aarch64.so.1",
            "-o",
            s(out),
        ]);
        run_ok(linker, &args);
    }

    const GD_LIB_C: &str = r#"
__thread long g_tls = 1000;
static __thread int s_a = 42;
static __thread long s_b = 7;
__thread long g_zero;
extern __thread long ext_tls;
long bump(long d) { g_tls += d; s_a += 1; s_b += 2; g_zero += 3; return g_tls + s_a + s_b + g_zero; }
long *g_tls_addr(void) { return &g_tls; }
long get_e(void) { return ext_tls; }
void set_e(long v) { ext_tls = v; }
"#;
    const GD_EXT_C: &str = "__thread long ext_tls = 5;\n";

    /// `bump(d)` on a fresh thread returns `1000 + d + 43 + 9 + 3`; `get_e()` returns 5.
    const GD_DLOPEN_MAIN_C: &str = r#"
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
static long (*bump)(long); static long (*get_e)(void); static void (*set_e)(long);
static long *(*g_tls_addr)(void);
static void *worker(void *arg) {
    long id = (long)arg;
    if (get_e() != 5 || *g_tls_addr() != 1000) return (void *)1;
    if (bump(id) != 1055 + id) return (void *)2;
    if (bump(id) != 1055 + 2 * id + 6) return (void *)3;
    set_e(100 + id);
    if (get_e() != 100 + id) return (void *)4;
    return (void *)g_tls_addr();
}
int main(int argc, char **argv) {
    if (argc < 2) return 89;
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 90; }
    bump = (long (*)(long))dlsym(h, "bump");
    get_e = (long (*)(void))dlsym(h, "get_e");
    set_e = (void (*)(long))dlsym(h, "set_e");
    g_tls_addr = (long *(*)(void))dlsym(h, "g_tls_addr");
    if (!bump || !get_e || !set_e || !g_tls_addr) return 91;
    if ((long *)dlsym(h, "g_tls") != g_tls_addr()) return 92;
    if (bump(7) != 1062) return 93;
    pthread_t threads[4];
    void *results[4];
    for (long i = 0; i < 4; i++)
        if (pthread_create(&threads[i], NULL, worker, (void *)(i + 1)) != 0) return 94;
    for (int i = 0; i < 4; i++) pthread_join(threads[i], &results[i]);
    for (int i = 0; i < 4; i++) {
        if ((unsigned long)results[i] < 16) return 10 + (int)(long)results[i];
        if (results[i] == (void *)g_tls_addr()) return 20;
        for (int j = 0; j < i; j++)
            if (results[i] == results[j]) return 21;
    }
    if (*g_tls_addr() != 1007 || get_e() != 5) return 30;
    puts("A64_TLSGD_DLOPEN_PTHREAD_OK");
    return 0;
}
"#;

    const GD_EXE_MAIN_C: &str = r#"
#include <pthread.h>
#include <stdio.h>
extern __thread long ext_tls;
__thread long own_tls = 11;
long bump(long); long get_e(void); void set_e(long); long *g_tls_addr(void);
static void *worker(void *arg) {
    long id = (long)arg;
    if (own_tls != 11 || ext_tls != 5 || get_e() != 5) return (void *)1;
    own_tls += id; ext_tls += id;
    if (bump(id) != 1055 + id) return (void *)2;
    if (get_e() != 5 + id || own_tls != 11 + id) return (void *)3;
    return (void *)0;
}
int main(void) {
    pthread_t threads[4];
    void *res;
    for (long i = 0; i < 4; i++)
        if (pthread_create(&threads[i], NULL, worker, (void *)(i + 1)) != 0) return 90;
    for (int i = 0; i < 4; i++) {
        if (pthread_join(threads[i], &res) != 0) return 91;
        if (res != 0) return 10 + (int)(long)res;
    }
    if (own_tls != 11 || ext_tls != 5 || *g_tls_addr() != 1000) return 92;
    set_e(9);
    if (ext_tls != 9 || bump(1) != 1056) return 93;
    puts("A64_TLSGD_EXEC_OK");
    return 42;
}
"#;

    /// Compiler-generated `-mtls-dialect=trad` General-Dynamic code: a `dlopen`ed `.so` whose
    /// `tls_index` pairs `ld.so` fills in (4 threads), and glibc executables (non-PIE, PIE,
    /// and `--no-tls-optimize`) whose sequences relax to Local-Exec / Initial-Exec exactly
    /// like the system GNU `ld`'s.
    #[test]
    fn test_live_aarch64_trad_tlsgd_shared_lib_dlopen_pthreads_and_exec_relaxation_vs_gnu_ld() {
        if !crate::common::require_host_tools(
            "test_live_aarch64_trad_tlsgd_shared_lib_dlopen_pthreads_and_exec_relaxation_vs_gnu_ld",
            &["gcc"],
        ) {
            return;
        }
        let dir = test_dir("arm64_live_tlsgd");
        let (lib_c, lib_o) = (dir.join("gdlib.c"), dir.join("gdlib.o"));
        let (ext_c, ext_o) = (dir.join("gdext.c"), dir.join("gdext.o"));
        fs::write(&lib_c, GD_LIB_C).unwrap();
        fs::write(&ext_c, GD_EXT_C).unwrap();
        gcc(&["-O2", "-fPIC", "-mtls-dialect=trad", "-c", s(&lib_c), "-o", s(&lib_o)]);
        gcc(&["-O2", "-fPIC", "-mtls-dialect=trad", "-c", s(&ext_c), "-o", s(&ext_o)]);
        if tool_on_path("readelf") {
            let txt = run_ok("readelf", &["-r", "-W", s(&lib_o)]);
            for r_type in ["R_AARCH64_TLSGD_ADR_PAGE21", "R_AARCH64_TLSGD_ADD_LO12_NC"] {
                assert!(txt.contains(r_type), "expected {r_type} in gdlib.o:\n{txt}");
            }
        }

        // --- `.so`: DTPMOD / DTPREL pairs resolved by ld.so -------------------------------
        let lib_so = dir.join("libgd.so");
        gpucc_ld(&["-shared", "-soname", "libgd.so", s(&lib_o), s(&ext_o), "-o", s(&lib_so)]);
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
                // The statics share one module-only pair (`r_sym = 0`, link-time offset).
                (R_AARCH64_TLS_DTPMOD, String::new()),
                (R_AARCH64_TLS_DTPMOD, "ext_tls".to_string()),
                (R_AARCH64_TLS_DTPMOD, "g_tls".to_string()),
                (R_AARCH64_TLS_DTPMOD, "g_zero".to_string()),
                (R_AARCH64_TLS_DTPREL, "ext_tls".to_string()),
                (R_AARCH64_TLS_DTPREL, "g_tls".to_string()),
                (R_AARCH64_TLS_DTPREL, "g_zero".to_string()),
            ]
        );
        assert_eq!(elf.dyn_tag(DT_FLAGS).unwrap_or(0) & DF_STATIC_TLS, 0);
        let (main_c, main_bin) = (dir.join("gdmain.c"), dir.join("gdmain"));
        fs::write(&main_c, GD_DLOPEN_MAIN_C).unwrap();
        gcc(&["-O0", s(&main_c), "-o", s(&main_bin), "-ldl", "-lpthread"]);
        assert_eq!(run_ok(s(&main_bin), &[s(&lib_so)]), "A64_TLSGD_DLOPEN_PTHREAD_OK\n");

        // --- executables ------------------------------------------------------------------
        let (exe_c, exe_o) = (dir.join("gdexe.c"), dir.join("gdexe.o"));
        fs::write(&exe_c, GD_EXE_MAIN_C).unwrap();
        gcc(&["-O2", "-fPIC", "-mtls-dialect=trad", "-c", s(&exe_c), "-o", s(&exe_o)]);
        let libext = dir.join("libgdext.so");
        gpucc_ld(&["-shared", "-soname", "libgdext.so", s(&ext_o), "-o", s(&libext)]);
        let has_fhs_loader = crate::common::require_fhs_dynamic_loader(
            "test_live_aarch64_trad_tlsgd_shared_lib_dlopen_pthreads_and_exec_relaxation_vs_gnu_ld",
        );
        let run_exe = |path: &Path| {
            if !has_fhs_loader {
                return;
            }
            let run = crate::common::exec_output(path);
            assert_eq!(
                (run.status.code(), String::from_utf8_lossy(&run.stdout).as_ref()),
                (Some(42), "A64_TLSGD_EXEC_OK\n"),
                "{}: {}",
                path.display(),
                String::from_utf8_lossy(&run.stderr)
            );
        };
        let has_gnu_ld = tool_on_path("ld");
        if !has_gnu_ld {
            eprintln!("note: GNU ld not on PATH; skipping the instruction comparison against it");
        }
        // (name, pie, ext_tls defined by the executable itself?)
        for (name, pie, ext_local) in [("exe_le", false, true), ("exe_ie", false, false), ("pie_ie", true, false)] {
            let ext_input: &Path = if ext_local { &ext_o } else { &libext };
            let inputs = [exe_o.as_path(), lib_o.as_path(), ext_input];
            let out = dir.join(name);
            link_glibc_exe(env!("CARGO_BIN_EXE_gpucc-ld"), pie, &inputs, &dir, &out);
            run_exe(&out);

            let elf = OutElf::load(&out);
            let tls_relocs: Vec<(u32, String)> = elf
                .rela_dyn()
                .into_iter()
                .filter(|r| matches!(r.r_type, R_AARCH64_TLS_DTPMOD | R_AARCH64_TLS_DTPREL | R_AARCH64_TLS_TPREL64 | R_AARCH64_TLSDESC))
                .map(|r| (r.r_type, r.sym_name))
                .collect();
            let want: Vec<(u32, String)> = if ext_local {
                Vec::new()
            } else {
                vec![(R_AARCH64_TLS_TPREL64, "ext_tls".to_string())]
            };
            assert_eq!(tls_relocs, want, "{name}");
            assert!(!elf.dynsyms().iter().any(|s| s.name == "__tls_get_addr"), "{name}");

            // `bump` only touches the executable's own TLS: Local-Exec, bit-identical to GNU ld.
            let (_, bump) = elf.func("bump");
            let words = a64_words(&bump);
            assert!(words.contains(&A64_MRS_X1_TPIDR_EL0), "{name}: bump reads tpidr_el0");
            assert!(!words.iter().any(|w| w & 0xfc00_0000 == A64_BL), "{name}: no call left in bump");
            if has_gnu_ld {
                let ref_out = dir.join(format!("{name}_gnu_ld"));
                link_glibc_exe("ld", pie, &inputs, &dir, &ref_out);
                run_exe(&ref_out);
                let ref_elf = OutElf::load(&ref_out);
                assert_eq!(bump, ref_elf.func("bump").1, "{name}: bump differs from GNU ld's");
                // `get_e`: Local-Exec is bit-identical; Initial-Exec differs only in where the
                // `.got` slot lives (the `adrp` / `ldr` immediates).
                let (ours, theirs) = (a64_words(&elf.func("get_e").1), a64_words(&ref_elf.func("get_e").1));
                if ext_local {
                    assert_eq!(ours, theirs, "{name}: get_e differs from GNU ld's");
                } else {
                    let mask = |w: &[u32]| -> Vec<u32> {
                        w.iter()
                            .map(|&i| match i {
                                _ if i & 0x9f00_001f == A64_ADRP_X0 => A64_ADRP_X0,
                                _ if i & 0xffc0_03ff == 0xf940_0000 => 0xf940_0000,
                                _ => i,
                            })
                            .collect()
                    };
                    assert_eq!(mask(&ours), mask(&theirs), "{name}: get_e differs from GNU ld's");
                    assert_ne!(mask(&ours), ours, "{name}: get_e uses adrp + ldr");
                }
            }
        }

        // `--no-tls-optimize` keeps the `tls_index` pairs and the `__tls_get_addr` calls.
        let noopt = dir.join("exe_noopt");
        let libc_dir = gcc_print_file("libc.so").parent().unwrap().to_path_buf();
        gpucc_ld(&[
            "--no-tls-optimize",
            s(&gcc_print_file("crt1.o")),
            s(&gcc_print_file("crti.o")),
            s(&exe_o),
            s(&lib_o),
            s(&libext),
            &format!("-L{}", libc_dir.display()),
            "-lc",
            s(&gcc_print_file("crtn.o")),
            &format!("-rpath={}", dir.display()),
            "--dynamic-linker=/lib/ld-linux-aarch64.so.1",
            "-o",
            s(&noopt),
        ]);
        run_exe(&noopt);
        let elf = OutElf::load(&noopt);
        assert!(elf.dynsyms().iter().any(|s| s.name == "__tls_get_addr"));
        assert!(elf.rela_dyn().iter().any(|r| r.r_type == R_AARCH64_TLS_DTPMOD && r.sym_name == "ext_tls"));
    }

    const SV_LIB_C: &str = r#"
int foo_v1(void) { return 1; }
int foo_v2(void) { return 2; }
__asm__(".symver foo_v1, foo@SV_1.0");
__asm__(".symver foo_v2, foo@@SV_2.0");
int bar(void) { return 10; }
int hidden_helper(void) { return 99; }
int g_hidden_state = 7;
"#;
    const SV_USE_C: &str = r#"
int foo_old(void); __asm__(".symver foo_old, foo@SV_1.0");
int foo(void);
int hidden_helper(void);
extern int g_hidden_state;
int call_old(void) { return foo_old() * 100 + foo() + (hidden_helper() - 99) + (g_hidden_state - 7); }
"#;
    const SV_MAIN_C: &str = r#"
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>
int foo(void); int bar(void); int call_old(void);
int foo_legacy(void); __asm__(".symver foo_legacy, foo@SV_1.0");
int main(int argc, char **argv) {
    char buf[64];
    memcpy(buf, argv[0], argc + 3);   /* not constant: a real memcpy@GLIBC_2.17 call */
    if ((volatile char)buf[0] == 127) return 11;
    if (foo() != 2) return 1;         /* default version */
    if (foo_legacy() != 1) return 2;  /* foo@SV_1.0 */
    if (bar() != 10) return 3;
    if (call_old() != 102) return 4;  /* in-library foo@SV_1.0 + foo@@SV_2.0 */
    int (*v1)(void) = (int (*)(void))dlvsym(RTLD_DEFAULT, "foo", "SV_1.0");
    int (*v2)(void) = (int (*)(void))dlvsym(RTLD_DEFAULT, "foo", "SV_2.0");
    if (!v1 || v1() != 1) return 5;
    if (!v2 || v2() != 2) return 6;
    if (dlvsym(RTLD_DEFAULT, "foo", "SV_9.9")) return 7;
    if ((void *)dlsym(RTLD_DEFAULT, "foo") != (void *)v2) return 8;
    void *lib = dlopen("libsv.so", RTLD_NOW | RTLD_NOLOAD);
    if (!lib) return 9;
    if (dlsym(lib, "hidden_helper") || dlsym(lib, "foo_v1") || dlsym(lib, "g_hidden_state")) return 10;
    fputs("SYMVER_OK\n", stdout);
    return 42;
}
"#;

    /// `.symver` definitions (`foo@SV_1.0`, `foo@@SV_2.0`) and references in compiler output,
    /// `.gnu.version` / `.gnu.version_d` / `.gnu.version_r` checked with `readelf -V` against
    /// the system GNU `ld` linking the very same objects, `STB_LOCAL` demotion of everything
    /// the version script hides, and a live run using `dlvsym`.
    #[test]
    fn test_live_aarch64_symver_verneed_readelf_matches_gnu_ld_and_local_demotion() {
        if !crate::common::require_host_tools(
            "test_live_aarch64_symver_verneed_readelf_matches_gnu_ld_and_local_demotion",
            &["gcc"],
        ) {
            return;
        }
        let dir = test_dir("arm64_live_symver");
        let (lib_c, lib_o) = (dir.join("sv.c"), dir.join("sv.o"));
        let (use_c, use_o) = (dir.join("svuse.c"), dir.join("svuse.o"));
        let (main_c, main_o) = (dir.join("svmain.c"), dir.join("svmain.o"));
        let map = dir.join("sv.map");
        fs::write(&lib_c, SV_LIB_C).unwrap();
        fs::write(&use_c, SV_USE_C).unwrap();
        fs::write(&main_c, SV_MAIN_C).unwrap();
        fs::write(&map, "SV_1.0 { global: foo; bar; call_old; local: *; };\nSV_2.0 { global: foo; } SV_1.0;\n").unwrap();
        gcc(&["-O2", "-fPIC", "-c", s(&lib_c), "-o", s(&lib_o)]);
        gcc(&["-O2", "-fPIC", "-c", s(&use_c), "-o", s(&use_o)]);
        // (`-O0 -U_FORTIFY_SOURCE`: prevent GCC 16 DSE from eliding `memcpy` and keep `memcpy` vs `__memcpy_chk`.)
        gcc(&["-O0", "-fno-builtin", "-U_FORTIFY_SOURCE", "-c", s(&main_c), "-o", s(&main_o)]);

        let lib_so = dir.join("libsv.so");
        let script_flag = format!("--version-script={}", map.display());
        let lib_args = ["-shared", "-soname", "libsv.so", script_flag.as_str(), s(&lib_o), s(&use_o), "-o"];
        gpucc_ld(&[&lib_args[..], &[s(&lib_so)]].concat());

        // --- the library's version tables ------------------------------------------------
        let elf = OutElf::load(&lib_so);
        assert_eq!(elf.dyn_tag(DT_VERDEFNUM), Some(3));
        let versym = versym_table(&elf);
        let mut exported: Vec<(String, u16)> = elf
            .dynsyms()
            .iter()
            .zip(&versym)
            .skip(1)
            .map(|(sym, &v)| (sym.name.clone(), v))
            .collect();
        exported.sort();
        assert_eq!(
            exported,
            [
                ("bar".to_string(), 2),
                ("call_old".to_string(), 2),
                ("foo".to_string(), 3),
                ("foo".to_string(), 2 | 0x8000),
            ]
        );

        // --- hidden symbols are `STB_LOCAL` in `.symtab` (and absent from `.dynsym`) -------
        let symtab = elf.symtab();
        let binds = |name: &str| -> Vec<u8> { symtab.iter().filter(|s| s.name == name).map(|s| s.bind).collect() };
        for hidden in ["hidden_helper", "g_hidden_state", "foo_v1", "foo_v2"] {
            assert_eq!(binds(hidden), [STB_LOCAL], "{hidden} must be one STB_LOCAL .symtab entry");
        }
        for public in ["bar", "call_old", "foo@SV_1.0", "foo@@SV_2.0"] {
            assert_eq!(binds(public), [STB_GLOBAL], "{public}");
        }
        let first_global = symtab.iter().position(|s| s.bind != STB_LOCAL).unwrap();
        assert!(symtab[first_global..].iter().all(|s| s.bind != STB_LOCAL));
        if tool_on_path("readelf") {
            // readelf validates `sh_info` (it warns about a local symbol past it).
            let out = Command::new("readelf").args(["-s", "-W"]).arg(&lib_so).output().unwrap();
            assert!(out.status.success() && out.stderr.is_empty(), "{}", String::from_utf8_lossy(&out.stderr));
            let txt = String::from_utf8_lossy(&out.stdout);
            let symtab_txt = &txt[txt.find("'.symtab'").expect(".symtab in readelf -s")..];
            let line = symtab_txt.lines().find(|l| l.ends_with(" hidden_helper")).expect("hidden_helper line");
            assert!(line.contains("FUNC") && line.contains("LOCAL"), "{line}");
            assert!(!line.contains("GLOBAL"), "{line}");
        }

        // --- the client executable ---------------------------------------------------------
        let exe = dir.join("svmain");
        let inputs = [main_o.as_path(), lib_so.as_path()];
        link_glibc_exe(env!("CARGO_BIN_EXE_gpucc-ld"), false, &inputs, &dir, &exe);
        if crate::common::require_fhs_dynamic_loader(
            "test_live_aarch64_symver_verneed_readelf_matches_gnu_ld_and_local_demotion",
        ) {
            let run = crate::common::exec_output(&exe);
            assert_eq!(
                (run.status.code(), String::from_utf8_lossy(&run.stdout).as_ref()),
                (Some(42), "SYMVER_OK\n"),
                "{}",
                String::from_utf8_lossy(&run.stderr)
            );
        }
        let exe_elf = OutElf::load(&exe);
        let needs = verneed_entries(&exe_elf);
        assert_eq!(exe_elf.dyn_tag(DT_VERNEEDNUM), Some(needs.len() as u64));
        let sv: BTreeSet<&str> = needs["libsv.so"].iter().map(|(v, _, _)| v.as_str()).collect();
        assert_eq!(sv, BTreeSet::from(["SV_1.0", "SV_2.0"]));
        assert!(needs["libc.so.6"].iter().any(|(v, _, _)| v == "GLIBC_2.17"), "{needs:?}");
        // Every version index is unique and referenced by `.gnu.version`.
        let all_idx: Vec<u16> = needs.values().flatten().map(|(_, idx, _)| *idx).collect();
        assert_eq!(all_idx.iter().collect::<BTreeSet<_>>().len(), all_idx.len(), "{needs:?}");
        let exe_versym = versym_table(&exe_elf);
        assert!(all_idx.iter().all(|idx| exe_versym.contains(idx)), "{needs:?} vs {exe_versym:?}");

        // --- `readelf -V --dyn-syms` against GNU ld on the same inputs ----------------------
        if !tool_on_path("ld") {
            eprintln!("note: GNU ld not on PATH; skipping the readelf -V comparison against it");
            return;
        }
        let ref_dir = dir.join("gnu_ld");
        fs::create_dir_all(&ref_dir).unwrap();
        let ref_so = ref_dir.join("libsv.so");
        run_ok("ld", &[&lib_args[..], &[s(&ref_so)]].concat());
        let all = |_: &str, _: bool| true;
        let (Some(ours), Some(theirs)) = (version_view(&lib_so, all), version_view(&ref_so, all)) else {
            return;
        };
        assert_eq!(ours, theirs, "libsv.so version tables differ from GNU ld's");
        assert!(ours.dynsyms.contains("foo@SV_1.0") && ours.dynsyms.contains("foo@@SV_2.0"), "{ours:?}");
        assert_eq!(ours.defs.len(), 3, "{ours:?}");

        // The executable: compare what it imports (GNU ld does not export an executable's own
        // definitions without `--export-dynamic`, so only undefined symbols are comparable).
        let ref_exe = ref_dir.join("svmain");
        link_glibc_exe("ld", false, &[main_o.as_path(), ref_so.as_path()], &ref_dir, &ref_exe);
        let imports = |_: &str, is_undef: bool| is_undef;
        let ours = version_view(&exe, imports).unwrap();
        let theirs = version_view(&ref_exe, imports).unwrap();
        assert_eq!(ours, theirs, "svmain version requirements differ from GNU ld's");
        for want in ["memcpy@GLIBC_2.17", "foo@SV_1.0", "foo@SV_2.0", "bar@SV_1.0", "call_old@SV_1.0"] {
            assert!(ours.dynsyms.iter().any(|n| n.starts_with(want)), "{want} missing: {ours:?}");
        }
        assert!(ours.needs.contains(&("libsv.so".to_string(), "SV_2.0".to_string(), "none".to_string())), "{ours:?}");
    }

    const VN_MAIN_C: &str = r#"
#include <stdio.h>
#include <string.h>
extern int __attribute__((weak)) not_anywhere(void);
extern const char *__attribute__((weak)) gnu_get_libc_version(void);
int main(int argc, char **argv) {
    char buf[64];
    memcpy(buf, argv[0], argc + 3);
    buf[4] = 0;
    if (not_anywhere) not_anywhere();
    fprintf(stdout, "%zu %d\n", strlen(buf), gnu_get_libc_version && gnu_get_libc_version()[0] == '2');
    return 42;
}
"#;

    /// glibc version requirements of an ordinary program (`memcpy@GLIBC_2.17`,
    /// `__libc_start_main@GLIBC_2.34`, a COPY-relocated `stdout`, an unresolved weak import
    /// that stays unversioned): `.gnu.version_r` must match GNU `ld`'s for non-PIE and PIE.
    #[test]
    fn test_live_aarch64_glibc_verneed_matches_gnu_ld() {
        if !crate::common::require_host_tools(
            "test_live_aarch64_glibc_verneed_matches_gnu_ld",
            &["gcc"],
        ) {
            return;
        }
        let dir = test_dir("arm64_live_verneed");
        let (main_c, main_o, main_pic_o) = (dir.join("vn.c"), dir.join("vn.o"), dir.join("vn_pic.o"));
        fs::write(&main_c, VN_MAIN_C).unwrap();
        gcc(&["-O0", "-fno-pie", "-fno-builtin", "-c", s(&main_c), "-o", s(&main_o)]);
        gcc(&["-O0", "-fPIE", "-fno-builtin", "-c", s(&main_c), "-o", s(&main_pic_o)]);
        let has_gnu_ld = tool_on_path("ld");
        if !has_gnu_ld {
            eprintln!("note: GNU ld not on PATH; skipping the readelf -V comparison against it");
        }
        let has_fhs_loader =
            crate::common::require_fhs_dynamic_loader("test_live_aarch64_glibc_verneed_matches_gnu_ld");
        for (name, pie, obj) in [("vn", false, &main_o), ("vn_pie", true, &main_pic_o)] {
            let exe = dir.join(name);
            link_glibc_exe(env!("CARGO_BIN_EXE_gpucc-ld"), pie, &[obj.as_path()], &dir, &exe);
            if has_fhs_loader {
                let run = crate::common::exec_output(&exe);
                assert_eq!(
                    (run.status.code(), String::from_utf8_lossy(&run.stdout).as_ref()),
                    (Some(42), "4 1\n"),
                    "{name}: {}",
                    String::from_utf8_lossy(&run.stderr)
                );
            }

            let elf = OutElf::load(&exe);
            let needs = verneed_entries(&elf);
            assert_eq!(elf.dyn_tag(DT_VERNEEDNUM), Some(needs.len() as u64), "{name}");
            assert_eq!(elf.dyn_tag(DT_VERNEED), Some(elf.sec(".gnu.version_r").vma), "{name}");
            let libc: BTreeSet<&str> = needs["libc.so.6"].iter().map(|(v, _, _)| v.as_str()).collect();
            assert!(libc.contains("GLIBC_2.17") && libc.contains("GLIBC_2.34"), "{name}: {needs:?}");
            let versym = versym_table(&elf);
            let dynsyms = elf.dynsyms();
            let version_of = |sym: &str| -> u16 {
                let i = dynsyms.iter().position(|s| s.name == sym).unwrap_or_else(|| panic!("{name}: no {sym}"));
                versym[i]
            };
            let idx_of = |file: &str, version: &str| -> u16 {
                needs[file].iter().find(|(v, _, _)| v == version).map(|(_, idx, _)| *idx).unwrap()
            };
            assert_eq!(version_of("memcpy"), idx_of("libc.so.6", "GLIBC_2.17"), "{name}");
            assert_eq!(version_of("__libc_start_main"), idx_of("libc.so.6", "GLIBC_2.34"), "{name}");
            assert_eq!(version_of("gnu_get_libc_version"), idx_of("libc.so.6", "GLIBC_2.17"), "{name}");
            assert_eq!(version_of("not_anywhere"), 1, "{name}: unresolved weak import is *global*");

            if !has_gnu_ld {
                continue;
            }
            let ref_exe = dir.join(format!("{name}_gnu_ld"));
            link_glibc_exe("ld", pie, &[obj.as_path()], &dir, &ref_exe);
            // Imports plus the COPY-relocated `stdout`, which keeps its `GLIBC_2.17` version.
            let keep = |base: &str, is_undef: bool| is_undef || base == "stdout";
            let (Some(ours), Some(theirs)) = (version_view(&exe, keep), version_view(&ref_exe, keep)) else {
                continue;
            };
            assert_eq!(ours, theirs, "{name}: version requirements differ from GNU ld's");
            assert!(ours.dynsyms.iter().any(|n| n.starts_with("memcpy@GLIBC_2.17")), "{ours:?}");
            assert!(ours.dynsyms.contains("not_anywhere"), "{ours:?}");
        }
    }
}

// ============================================================
// 6. Live `EM_X86_64` Tests (compiler-driven; under `qemu-x86_64` on other hosts)
// ============================================================
struct X86Tools {
    cc: String,
    /// GNU `ld` for x86-64, for the byte-level comparisons.
    gnu_ld: Option<String>,
    /// `None` on an x86-64 host (run natively) — or when qemu is missing (`can_run == false`).
    qemu: Option<String>,
    can_run: bool,
}

impl X86Tools {
    fn find(what: &str) -> Option<Self> {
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
        // The cross toolchain of the flake's nixpkgs; an x86-64 host uses its own compiler.
        let cross_attr = (!native).then_some("pkgsCross.gnu64.stdenv.cc");
        let Some(cc) = find_program("GPUCC_X86_64_CC", cc_candidates, cross_attr) else {
            eprintln!("note: no x86-64 C compiler (set GPUCC_X86_64_CC); skipping {what}");
            return None;
        };
        let gnu_ld = find_program("GPUCC_X86_64_LD", ld_candidates, cross_attr);
        if gnu_ld.is_none() {
            eprintln!("note: no x86-64 GNU ld (set GPUCC_X86_64_LD); skipping the byte comparison against it");
        }
        let qemu = if native {
            None
        } else {
            find_program("GPUCC_QEMU_X86_64", &["qemu-x86_64"], Some("qemu-user"))
        };
        let can_run = native || qemu.is_some();
        if !can_run {
            eprintln!("note: qemu-x86_64 not found (set GPUCC_QEMU_X86_64); skipping the live runs");
        }
        Some(Self { cc, gnu_ld, qemu, can_run })
    }

    fn cc(&self, args: &[&str]) {
        run_ok(&self.cc, args);
    }

    fn print_file(&self, name: &str) -> PathBuf {
        PathBuf::from(run_ok(&self.cc, &[&format!("--print-file-name={name}")]).trim())
    }

    /// Run `exe args` (under qemu when cross); `None` when it cannot be run here.
    fn run(&self, exe: &Path, args: &[&str]) -> Option<(Option<i32>, String)> {
        if !self.can_run {
            return None;
        }
        let mut cmd = match &self.qemu {
            Some(q) => {
                let mut c = Command::new(q);
                c.arg(exe);
                c
            }
            None => Command::new(exe),
        };
        let out = cmd.args(args).output().unwrap_or_else(|e| panic!("run {}: {e}", exe.display()));
        if !out.stderr.is_empty() {
            eprintln!("{} stderr: {}", exe.display(), String::from_utf8_lossy(&out.stderr));
        }
        Some((out.status.code(), String::from_utf8_lossy(&out.stdout).into_owned()))
    }

    /// Link a glibc executable `crt1.o crti.o <inputs> -lc crtn.o` with `linker`.
    fn link_glibc_exe(&self, linker: &str, extra: &[&str], inputs: &[&Path], rpath: &Path, out: &Path) {
        let libc_dir = self.print_file("libc.so").parent().unwrap().to_path_buf();
        let (crt1, crti, crtn) = (self.print_file("crt1.o"), self.print_file("crti.o"), self.print_file("crtn.o"));
        let ld_so = self.print_file("ld-linux-x86-64.so.2");
        let flags = [
            format!("-L{}", libc_dir.display()),
            format!("-rpath={}", rpath.display()),
            format!("-rpath={}", libc_dir.display()),
            format!("--dynamic-linker={}", ld_so.display()),
        ];
        let mut args: Vec<&str> = extra.to_vec();
        args.extend([s(&crt1), s(&crti)]);
        args.extend(inputs.iter().map(|p| s(p)));
        args.push(flags[0].as_str());
        args.extend(["-lc", s(&crtn)]);
        args.extend(flags[1..].iter().map(String::as_str));
        args.extend(["-o", s(out)]);
        run_ok(linker, &args);
    }
}

const X86_LIB_C: &str = r#"
__thread long g_tls = 1000;
static __thread int s_a = 42;
static __thread long s_b = 7;
__thread long g_zero;
extern __thread long ext_tls;
long bump(long d) { g_tls += d; s_a += 1; s_b += 2; g_zero += 3; return g_tls + s_a + s_b + g_zero; }
long *g_tls_addr(void) { return &g_tls; }
long get_e(void) { return ext_tls; }
void set_e(long v) { ext_tls = v; }
"#;
const X86_EXT_C: &str = "__thread long ext_tls = 5;\n";

const X86_DLOPEN_MAIN_C: &str = r#"
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
static long (*bump)(long); static long (*get_e)(void); static void (*set_e)(long);
static long *(*g_tls_addr)(void);
static void *worker(void *arg) {
    long id = (long)arg;
    if (get_e() != 5 || *g_tls_addr() != 1000) return (void *)1;
    if (bump(id) != 1055 + id) return (void *)2;
    if (bump(id) != 1055 + 2 * id + 6) return (void *)3;
    set_e(100 + id);
    if (get_e() != 100 + id) return (void *)4;
    return (void *)g_tls_addr();
}
int main(int argc, char **argv) {
    if (argc < 2) return 89;
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 90; }
    bump = (long (*)(long))dlsym(h, "bump");
    get_e = (long (*)(void))dlsym(h, "get_e");
    set_e = (void (*)(long))dlsym(h, "set_e");
    g_tls_addr = (long *(*)(void))dlsym(h, "g_tls_addr");
    if (!bump || !get_e || !set_e || !g_tls_addr) return 91;
    if ((long *)dlsym(h, "g_tls") != g_tls_addr()) return 92;
    if (bump(7) != 1062) return 93;
    pthread_t threads[4];
    void *results[4];
    for (long i = 0; i < 4; i++)
        if (pthread_create(&threads[i], NULL, worker, (void *)(i + 1)) != 0) return 94;
    for (int i = 0; i < 4; i++) pthread_join(threads[i], &results[i]);
    for (int i = 0; i < 4; i++) {
        if ((unsigned long)results[i] < 16) return 10 + (int)(long)results[i];
        if (results[i] == (void *)g_tls_addr()) return 20;
        for (int j = 0; j < i; j++)
            if (results[i] == results[j]) return 21;
    }
    if (*g_tls_addr() != 1007 || get_e() != 5) return 30;
    puts("X86_TLS_DLOPEN_PTHREAD_OK");
    return 0;
}
"#;

const X86_EXE_MAIN_C: &str = r#"
#include <pthread.h>
#include <stdio.h>
extern __thread long ext_tls;
__thread long own_tls = 11;
long bump(long); long get_e(void); void set_e(long); long *g_tls_addr(void);
static void *worker(void *arg) {
    long id = (long)arg;
    if (own_tls != 11 || ext_tls != 5 || get_e() != 5) return (void *)1;
    own_tls += id; ext_tls += id;
    if (bump(id) != 1055 + id) return (void *)2;
    if (get_e() != 5 + id || own_tls != 11 + id) return (void *)3;
    return (void *)0;
}
int main(void) {
    pthread_t threads[4];
    void *res;
    for (long i = 0; i < 4; i++)
        if (pthread_create(&threads[i], NULL, worker, (void *)(i + 1)) != 0) return 90;
    for (int i = 0; i < 4; i++) {
        if (pthread_join(threads[i], &res) != 0) return 91;
        if (res != 0) return 10 + (int)(long)res;
    }
    if (own_tls != 11 || ext_tls != 5 || *g_tls_addr() != 1000) return 92;
    set_e(9);
    if (ext_tls != 9 || bump(1) != 1056) return 93;
    puts("X86_TLS_EXEC_OK");
    return 42;
}
"#;

/// Freestanding entry point for the static byte-comparison links (never executed: nothing
/// sets up `%fs`).
const X86_START_C: &str = r#"
long bump(long); long get_e(void); void set_e(long); long *g_tls_addr(void);
void _start(void) { set_e(bump(1) + get_e() + *g_tls_addr()); for (;;) {} }
"#;

const X86_TLS_FUNCS: [&str; 4] = ["bump", "g_tls_addr", "get_e", "set_e"];

/// `mov` / `add x@gottpoff(%rip), %rax`.
const X86_GOTTPOFF_OPCODES: [u8; 2] = [0x8b, 0x03];
/// `lea x@tlsdesc(%rip), %rax`.
const X86_TLSDESC_LEA_OPCODES: [u8; 1] = [0x8d];

/// Zero the 4-byte RIP-relative displacement of every `48 <opcode> 05 disp32` instruction, so
/// code that differs only in where `.got` lives compares equal. Returns the masked code and
/// the number of masked instructions.
fn mask_x86_rip_disp(code: &[u8], opcodes: &[u8]) -> (Vec<u8>, usize) {
    let mut out = code.to_vec();
    let (mut i, mut masked) = (0, 0);
    while i + 7 <= out.len() {
        if out[i] == 0x48 && opcodes.contains(&out[i + 1]) && out[i + 2] == 0x05 {
            out[i + 3..i + 7].fill(0);
            masked += 1;
            i += 7;
        } else {
            i += 1;
        }
    }
    (out, masked)
}

/// Compile the shared x86-64 TLS test sources with TLS dialect `dialect`; returns
/// `(lib.o, ext.o, exe_main.o, start.o)`.
fn compile_x86_tls_objects(tools: &X86Tools, dir: &Path, dialect: &str) -> (PathBuf, PathBuf, PathBuf, PathBuf) {
    let flag = format!("-mtls-dialect={dialect}");
    let compile = |name: &str, src: &str, pic: bool| -> PathBuf {
        let (c, o) = (dir.join(format!("{name}.c")), dir.join(format!("{name}.o")));
        fs::write(&c, src).unwrap();
        let mut args = vec!["-O2", flag.as_str(), "-fno-stack-protector", "-c", s(&c), "-o", s(&o)];
        args.push(if pic { "-fPIC" } else { "-fno-pic" });
        tools.cc(&args);
        o
    };
    (
        compile("lib", X86_LIB_C, true),
        compile("ext", X86_EXT_C, true),
        compile("exe_main", X86_EXE_MAIN_C, true),
        compile("start", X86_START_C, false),
    )
}

/// The parts shared by the gnu2 and gnu dialect tests: byte-level comparison of the relaxed
/// executables against GNU `ld`, and live runs of glibc executables linked by `gpucc-ld`.
fn check_x86_exec_transitions(tools: &X86Tools, dir: &Path, objs: &(PathBuf, PathBuf, PathBuf, PathBuf)) {
    let (lib_o, ext_o, exe_o, start_o) = objs;
    let libext = dir.join("libxext.so");
    gpucc_ld(&["-shared", "-soname", "libxext.so", s(ext_o), "-o", s(&libext)]);

    // --- freestanding static link: every access is Local-Exec ------------------------------
    let st = dir.join("static_le");
    gpucc_ld(&["-static", s(start_o), s(lib_o), s(ext_o), "-o", s(&st)]);
    let st_elf = OutElf::load(&st);
    assert!(!st_elf.secs.contains_key(".rela.dyn") && !st_elf.secs.contains_key(".got.plt"));
    for f in X86_TLS_FUNCS {
        let code = st_elf.func(f).1;
        assert!(!code.windows(2).any(|w| w == [0xff, 0x10]), "{f}: a TLSDESC call survived");
    }
    // --- freestanding dynamic link: `ext_tls` comes from a DSO -> Initial-Exec ---------------
    let dy = dir.join("dyn_ie");
    gpucc_ld(&[s(start_o), s(lib_o), s(&libext), "--dynamic-linker=/lib64/ld-linux-x86-64.so.2", "-o", s(&dy)]);
    let dy_elf = OutElf::load(&dy);
    let tpoff_relocs: Vec<DynReloc> = dy_elf.rela_dyn().into_iter().filter(|r| r.r_type == R_X86_64_TPOFF64).collect();
    assert_eq!(tpoff_relocs.len(), 1, "{tpoff_relocs:?}");
    assert_eq!(tpoff_relocs[0].sym_name, "ext_tls");
    assert!(dy_elf.in_got(tpoff_relocs[0].r_offset, 8));
    assert!(
        !dy_elf.rela_dyn().iter().any(|r| matches!(r.r_type, R_X86_64_TLSDESC | R_X86_64_DTPMOD64 | R_X86_64_DTPOFF64)),
        "{:?}",
        dy_elf.rela_dyn()
    );
    assert!(!dy_elf.dynsyms().iter().any(|s| s.name == "__tls_get_addr"));
    // Every `x@gottpoff(%rip)` in `get_e` / `set_e` addresses that one slot.
    for f in ["get_e", "set_e"] {
        let (vma, code) = dy_elf.func(f);
        let sites: Vec<usize> = (0..code.len().saturating_sub(6))
            .filter(|&i| code[i] == 0x48 && matches!(code[i + 1], 0x8b | 0x03) && code[i + 2] == 0x05)
            .collect();
        assert!(!sites.is_empty(), "{f}: no Initial-Exec access found in {code:02x?}");
        for i in sites {
            assert_eq!(rip_target(&dy_elf, vma + i as u64 + 3), tpoff_relocs[0].r_offset, "{f}+{i:#x}");
        }
    }

    if let Some(gnu_ld) = &tools.gnu_ld {
        let ref_st = dir.join("static_le_gnu_ld");
        run_ok(gnu_ld, &["-static", s(start_o), s(lib_o), s(ext_o), "-o", s(&ref_st)]);
        let ref_elf = OutElf::load(&ref_st);
        assert_eq!(st_elf.tls_segment().0, ref_elf.tls_segment().0, "PT_TLS p_memsz");
        for f in X86_TLS_FUNCS {
            assert_eq!(st_elf.func(f).1, ref_elf.func(f).1, "static {f}: bytes differ from GNU ld's");
        }
        let ref_dy = dir.join("dyn_ie_gnu_ld");
        run_ok(gnu_ld, &[s(start_o), s(lib_o), s(&libext), "--dynamic-linker=/lib64/ld-linux-x86-64.so.2", "-o", s(&ref_dy)]);
        let ref_elf = OutElf::load(&ref_dy);
        for f in X86_TLS_FUNCS {
            let (ours, n_ours) = mask_x86_rip_disp(&dy_elf.func(f).1, &X86_GOTTPOFF_OPCODES);
            let (theirs, n_theirs) = mask_x86_rip_disp(&ref_elf.func(f).1, &X86_GOTTPOFF_OPCODES);
            assert_eq!(ours, theirs, "dynamic {f}: bytes differ from GNU ld's");
            assert_eq!(n_ours, n_theirs);
            if matches!(f, "bump" | "g_tls_addr") {
                // No `.got` reference at all: the unmasked bytes are identical too.
                assert_eq!(dy_elf.func(f).1, ref_elf.func(f).1, "dynamic {f}");
            }
        }
        let ref_tpoff: Vec<String> = ref_elf
            .rela_dyn()
            .into_iter()
            .filter(|r| r.r_type == R_X86_64_TPOFF64)
            .map(|r| r.sym_name)
            .collect();
        assert_eq!(ref_tpoff, ["ext_tls"], "GNU ld's Initial-Exec relocation");
    }

    // --- glibc executables linked by gpucc-ld, run with 4 threads ---------------------------
    let (no_extra, no_opt): (&[&str], &[&str]) = (&[], &["--no-tls-optimize"]);
    for (name, extra, ext_input) in [
        ("exe_le", no_extra, ext_o.as_path()),
        ("exe_ie", no_extra, libext.as_path()),
        ("exe_noopt", no_opt, libext.as_path()),
    ] {
        let out = dir.join(name);
        let inputs = [exe_o.as_path(), lib_o.as_path(), ext_input];
        tools.link_glibc_exe(env!("CARGO_BIN_EXE_gpucc-ld"), extra, &inputs, dir, &out);
        let elf = OutElf::load(&out);
        assert!(
            !elf.rela_dyn().iter().any(|r| r.r_type == R_X86_64_TLSDESC),
            "{name}: executables never keep a TLS descriptor"
        );
        if let Some((code, stdout)) = tools.run(&out, &[]) {
            assert_eq!((code, stdout.as_str()), (Some(42), "X86_TLS_EXEC_OK\n"), "{name}");
        }
    }
}

/// GCC's `gnu2` dialect (TLS descriptors; the default for `-fPIC` since GCC 16):
/// `-shared` keeps 16-byte descriptors with `R_X86_64_TLSDESC` that glibc resolves at
/// `dlopen` (4 threads), executables relax to Local-Exec / Initial-Exec byte-for-byte like
/// GNU `ld`.
#[test]
fn test_live_x86_64_gnu2_tlsdesc_shared_lib_and_exec_transitions_vs_gnu_ld_under_qemu() {
    let Some(tools) = X86Tools::find("live x86-64 gnu2 TLSDESC test") else {
        return;
    };
    let dir = test_dir("x86_64_live_gnu2");
    let objs = compile_x86_tls_objects(&tools, &dir, "gnu2");
    let (lib_o, ext_o, _, _) = &objs;
    {
        // The compiler really emitted descriptor relocations (types 34 / 35).
        let obj = OutElf::load(lib_o);
        let mut types = BTreeSet::new();
        for (name, sec) in &obj.secs {
            if sec.sh_type == SHT_RELA && name.starts_with(".rela.text") {
                let tab = &obj.bytes[sec.foff..sec.foff + sec.size];
                types.extend((0..tab.len() / ELF64_RELA_SIZE).map(|i| read_u64_le(tab, i * ELF64_RELA_SIZE + 8).unwrap() as u32));
            }
        }
        assert!(
            types.contains(&R_X86_64_GOTPC32_TLSDESC) && types.contains(&R_X86_64_TLSDESC_CALL),
            "lib.o relocation types: {types:?}"
        );
        assert!(!types.contains(&R_X86_64_TLSGD), "{types:?}");
    }

    // --- `-shared`: descriptors ----------------------------------------------------------
    let lib_so = dir.join("libxgnu2.so");
    gpucc_ld(&["-shared", "-soname", "libxgnu2.so", s(lib_o), s(ext_o), "-o", s(&lib_so)]);
    let elf = OutElf::load(&lib_so);
    let relocs = elf.rela_dyn();
    let mut descs: Vec<String> = relocs
        .iter()
        .filter(|r| r.r_type == R_X86_64_TLSDESC)
        .map(|r| r.sym_name.clone())
        .collect();
    descs.sort();
    // One descriptor per exported variable + one module-base descriptor (`r_sym = 0`) shared
    // by the statics (`_TLS_MODULE_BASE_`).
    assert_eq!(descs, ["", "ext_tls", "g_tls", "g_zero"], "{relocs:?}");
    for r in relocs.iter().filter(|r| r.r_type == R_X86_64_TLSDESC) {
        assert!(elf.in_got(r.r_offset, 16), "descriptor at {:#x} outside .got", r.r_offset);
    }
    assert!(
        !relocs.iter().any(|r| matches!(r.r_type, R_X86_64_DTPMOD64 | R_X86_64_DTPOFF64 | R_X86_64_TPOFF64)),
        "{relocs:?}"
    );
    assert_eq!(elf.dyn_tag(DT_FLAGS).unwrap_or(0) & DF_STATIC_TLS, 0);
    assert!(!elf.dynsyms().iter().any(|s| s.name == "__tls_get_addr" || s.name == "_TLS_MODULE_BASE_"));
    if let Some(gnu_ld) = &tools.gnu_ld {
        // GNU ld emits the same descriptor set for the same objects.
        let ref_so = dir.join("libxgnu2_gnu_ld.so");
        run_ok(gnu_ld, &["-shared", "-soname", "libxgnu2.so", s(lib_o), s(ext_o), "-o", s(&ref_so)]);
        let ref_elf = OutElf::load(&ref_so);
        let descriptors = |e: &OutElf| -> Vec<(String, i64)> {
            let dynsyms = e.dynsyms();
            let mut found = Vec::new();
            for sec in [".rela.dyn", ".rela.plt"] {
                if !e.secs.contains_key(sec) {
                    continue;
                }
                let tab = e.sec_bytes(sec);
                for i in 0..tab.len() / ELF64_RELA_SIZE {
                    let info = read_u64_le(tab, i * ELF64_RELA_SIZE + 8).unwrap();
                    if info as u32 == R_X86_64_TLSDESC {
                        let addend = read_i64_le(tab, i * ELF64_RELA_SIZE + 16).unwrap();
                        found.push((dynsyms[(info >> 32) as usize].name.clone(), addend));
                    }
                }
            }
            found.sort();
            found
        };
        assert_eq!(descriptors(&elf), descriptors(&ref_elf), "descriptor relocations differ from GNU ld's");
        // The library code is not rewritten: identical modulo the descriptor displacements.
        for f in X86_TLS_FUNCS {
            let (ours, n_ours) = mask_x86_rip_disp(&elf.func(f).1, &X86_TLSDESC_LEA_OPCODES);
            let (theirs, n_theirs) = mask_x86_rip_disp(&ref_elf.func(f).1, &X86_TLSDESC_LEA_OPCODES);
            assert_eq!(ours, theirs, "-shared {f}: bytes differ from GNU ld's");
            assert!(n_ours == n_theirs && n_ours > 0, "{f}: {n_ours} vs {n_theirs} descriptor accesses");
        }
    }
    let (main_c, main_bin) = (dir.join("dlmain.c"), dir.join("dlmain"));
    fs::write(&main_c, X86_DLOPEN_MAIN_C).unwrap();
    tools.cc(&["-O0", s(&main_c), "-o", s(&main_bin), "-ldl", "-lpthread"]);
    if let Some((code, stdout)) = tools.run(&main_bin, &[s(&lib_so)]) {
        assert_eq!((code, stdout.as_str()), (Some(0), "X86_TLS_DLOPEN_PTHREAD_OK\n"));
    }

    // --- executables: Local-Exec / Initial-Exec -------------------------------------------
    check_x86_exec_transitions(&tools, &dir, &objs);
    // The exact gnu2 -> LE shape: `movq $tpoff, %rax` + `xchg %ax, %ax` where the compiler
    // wrote `leaq g_tls@tlsdesc(%rip), %rax; call *g_tls@tlscall(%rax)`.
    let st_elf = OutElf::load(&dir.join("static_le"));
    let code = st_elf.func("g_tls_addr").1;
    let g_tls = st_elf.symtab().into_iter().find(|s| s.name == "g_tls" && s.st_type == STT_TLS).expect("g_tls");
    let mut want = vec![0x48, 0xc7, 0xc0];
    want.extend_from_slice(&x86_tpoff(&st_elf, g_tls.value).to_le_bytes());
    want.extend_from_slice(&[0x66, 0x90]);
    assert!(
        code.windows(want.len()).any(|w| w == want),
        "g_tls_addr = {code:02x?}, expected to contain {want:02x?}"
    );
    // gnu2 -> IE: `movq ext_tls@gottpoff(%rip), %rax` + `xchg %ax, %ax`.
    let dy_elf = OutElf::load(&dir.join("dyn_ie"));
    let code = dy_elf.func("get_e").1;
    let at = code.windows(3).position(|w| w == [0x48, 0x8b, 0x05]).expect("mov x@gottpoff(%rip), %rax");
    assert_eq!(code[at + 7..at + 9], [0x66, 0x90], "get_e = {code:02x?}");
}

/// GCC's `gnu` dialect (`__tls_get_addr`): in executables the canonical General-Dynamic and
/// Local-Dynamic sequences relax to Local-Exec (Initial-Exec for a DSO's variable)
/// byte-for-byte like GNU `ld`; `--no-tls-optimize` keeps the calls. All variants run.
#[test]
fn test_live_x86_64_tlsgd_tlsld_exec_transitions_vs_gnu_ld_under_qemu() {
    let Some(tools) = X86Tools::find("live x86-64 TLSGD/TLSLD transition test") else {
        return;
    };
    let dir = test_dir("x86_64_live_gd_ld_exec");
    let objs = compile_x86_tls_objects(&tools, &dir, "gnu");
    {
        let obj = OutElf::load(&objs.0);
        let mut types = BTreeSet::new();
        for (name, sec) in &obj.secs {
            if sec.sh_type == SHT_RELA && name.starts_with(".rela.text") {
                let tab = &obj.bytes[sec.foff..sec.foff + sec.size];
                types.extend((0..tab.len() / ELF64_RELA_SIZE).map(|i| read_u64_le(tab, i * ELF64_RELA_SIZE + 8).unwrap() as u32));
            }
        }
        for want in [R_X86_64_TLSGD, R_X86_64_TLSLD, R_X86_64_DTPOFF32] {
            assert!(types.contains(&want), "lib.o lacks relocation type {want}: {types:?}");
        }
    }
    check_x86_exec_transitions(&tools, &dir, &objs);

    // The exact GD -> LE shape for `g_tls_addr` (`return &g_tls`).
    let st_elf = OutElf::load(&dir.join("static_le"));
    let g_tls = st_elf.symtab().into_iter().find(|s| s.name == "g_tls" && s.st_type == STT_TLS).expect("g_tls");
    let want = x86_gd_le_bytes(x86_tpoff(&st_elf, g_tls.value));
    let code = st_elf.func("g_tls_addr").1;
    assert!(
        code.windows(want.len() - 1).any(|w| w == &want[..want.len() - 1]),
        "g_tls_addr = {code:02x?}, expected to contain {:02x?}",
        &want[..want.len() - 1]
    );
    // LD -> LE in `bump`: `66 66 66 64 48 8b 04 25 00 00 00 00`.
    let mut ld_le = vec![0x66, 0x66, 0x66];
    ld_le.extend_from_slice(&X86_MOV_FS0_RAX);
    let bump = st_elf.func("bump").1;
    assert!(bump.windows(ld_le.len()).any(|w| w == ld_le), "bump = {bump:02x?}");
    // (That static link has no libc: it only succeeds because no `__tls_get_addr` call is left.)

    // `--no-tls-optimize` really kept General-Dynamic in the glibc executable.
    let noopt = OutElf::load(&dir.join("exe_noopt"));
    assert!(noopt.dynsyms().iter().any(|s| s.name == "__tls_get_addr"));
    assert!(noopt.rela_dyn().iter().any(|r| r.r_type == R_X86_64_DTPMOD64));
    let opt = OutElf::load(&dir.join("exe_ie"));
    assert!(!opt.dynsyms().iter().any(|s| s.name == "__tls_get_addr"));
    assert!(!opt.rela_dyn().iter().any(|r| r.r_type == R_X86_64_DTPMOD64));
}
