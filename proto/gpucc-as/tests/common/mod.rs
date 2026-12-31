//! Shared test support: a minimal ELF64 reader, tool discovery, and the canonical
//! "signature" (section bytes + relocation tuples) used to compare assemblers.

#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;

use gpucc_as::Arch;

#[derive(Debug, Clone)]
pub struct Sec {
    pub name: String,
    pub ty: u32,
    pub flags: u64,
    pub link: u32,
    pub info: u32,
    pub align: u64,
    pub entsize: u64,
    pub size: u64,
    pub data: Vec<u8>,
    /// (offset, type, symbol-or-section name, addend)
    pub relocs: Vec<(u64, u32, String, i64)>,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct SymEnt {
    pub name: String,
    pub bind: u8,
    pub ty: u8,
    pub vis: u8,
    /// Section name, or `*UND*` / `*ABS*` / `*COM*`.
    pub section: String,
    pub value: u64,
    pub size: u64,
}

#[derive(Debug, Clone)]
pub struct Obj {
    pub machine: u16,
    pub etype: u16,
    pub sections: Vec<Sec>,
    pub symbols: Vec<SymEnt>,
    /// Index of the first non-local symbol according to `.symtab`'s `sh_info`.
    pub symtab_info: u32,
}

fn u16le(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}
fn u32le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn u64le(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

fn cstr(b: &[u8], o: usize) -> String {
    let end = b[o..].iter().position(|&c| c == 0).map_or(b.len(), |p| o + p);
    String::from_utf8_lossy(&b[o..end]).into_owned()
}

pub fn parse_elf(b: &[u8]) -> Result<Obj, String> {
    if b.len() < 64 || &b[0..4] != b"\x7fELF" || b[4] != 2 || b[5] != 1 {
        return Err("not an ELF64 little-endian file".to_string());
    }
    let shoff = u64le(b, 0x28) as usize;
    let shentsize = u16le(b, 0x3a) as usize;
    let shnum = u16le(b, 0x3c) as usize;
    let shstrndx = u16le(b, 0x3e) as usize;
    if shentsize != 64 || shoff + shnum * 64 > b.len() {
        return Err("bad section header table".to_string());
    }
    struct Raw {
        name: u32,
        ty: u32,
        flags: u64,
        off: usize,
        size: usize,
        link: u32,
        info: u32,
        align: u64,
        entsize: u64,
    }
    let raw: Vec<Raw> = (0..shnum)
        .map(|i| {
            let o = shoff + i * 64;
            Raw {
                name: u32le(b, o),
                ty: u32le(b, o + 4),
                flags: u64le(b, o + 8),
                off: u64le(b, o + 24) as usize,
                size: u64le(b, o + 32) as usize,
                link: u32le(b, o + 40),
                info: u32le(b, o + 44),
                align: u64le(b, o + 48),
                entsize: u64le(b, o + 56),
            }
        })
        .collect();
    let body = |r: &Raw| -> &[u8] { if r.ty == 8 { &[] } else { &b[r.off..r.off + r.size] } };
    let shstr = body(&raw[shstrndx]);
    let mut sections: Vec<Sec> = raw
        .iter()
        .map(|r| Sec {
            name: cstr(shstr, r.name as usize),
            ty: r.ty,
            flags: r.flags,
            link: r.link,
            info: r.info,
            align: r.align,
            entsize: r.entsize,
            size: r.size as u64,
            data: body(r).to_vec(),
            relocs: Vec::new(),
        })
        .collect();

    let mut symbols = Vec::new();
    let mut sym_names: Vec<String> = Vec::new();
    let mut symtab_info = 0;
    if let Some(st) = raw.iter().find(|r| r.ty == 2) {
        symtab_info = st.info;
        let strtab = body(&raw[st.link as usize]);
        let d = body(st);
        for e in d.chunks_exact(24) {
            let name = cstr(strtab, u32le(e, 0) as usize);
            let info = e[4];
            let shndx = u16le(e, 6);
            let section = match shndx {
                0 => "*UND*".to_string(),
                0xfff1 => "*ABS*".to_string(),
                0xfff2 => "*COM*".to_string(),
                n => sections.get(n as usize).map_or_else(|| format!("?{n}"), |s| s.name.clone()),
            };
            // Relocations refer to section symbols by the section's name.
            sym_names.push(if info & 0xf == 3 { section.clone() } else { name.clone() });
            symbols.push(SymEnt {
                name,
                bind: info >> 4,
                ty: info & 0xf,
                vis: e[5] & 3,
                section,
                value: u64le(e, 8),
                size: u64le(e, 16),
            });
        }
    }
    for r in raw.iter().filter(|r| r.ty == 4) {
        let mut relocs = Vec::new();
        for e in body(r).chunks_exact(24) {
            let info = u64le(e, 8);
            let sym = sym_names.get((info >> 32) as usize).cloned().unwrap_or_else(|| "?".to_string());
            relocs.push((u64le(e, 0), info as u32, sym, u64le(e, 16) as i64));
        }
        relocs.sort();
        sections[r.info as usize].relocs = relocs;
    }
    Ok(Obj { machine: u16le(b, 18), etype: u16le(b, 16), sections, symbols, symtab_info })
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Canonical description of everything an assembler put into loadable/user sections:
/// `name[hex bytes]{off:type:sym:addend,...}` for each non-empty section, sorted by name,
/// followed by `symtab{name:bind:type:vis:section:value:size,...}`.
pub fn signature(obj: &Obj) -> String {
    let mut parts = Vec::new();
    for s in &obj.sections {
        let skip = s.ty == 0
            || matches!(s.ty, 2 | 3 | 4 | 17)
            || s.name.starts_with(".note")
            || s.name == ".comment"
            // `.cfi_*` directives are accepted but no unwind tables are generated.
            || s.name == ".eh_frame";
        if skip || (s.size == 0 && s.relocs.is_empty()) {
            continue;
        }
        let body = if s.ty == 8 { format!("nobits:{}", s.size) } else { hex(&s.data) };
        let relocs: Vec<String> =
            s.relocs.iter().map(|(o, t, n, a)| format!("{o:#x}:{t}:{n}:{a}")).collect();
        parts.push(format!("{}[{}]{{{}}}", s.name, body, relocs.join(",")));
    }
    parts.sort();
    let syms: Vec<String> = symbol_set(obj)
        .iter()
        .map(|s| {
            format!("{}:{}:{}:{}:{}:{:#x}:{}", s.name, s.bind, s.ty, s.vis, s.section, s.value, s.size)
        })
        .collect();
    parts.push(format!("symtab{{{}}}", syms.join(",")));
    parts.join(" ")
}

/// Symbols compared between assemblers: everything but the null entry and section
/// symbols (GNU as versions differ in which unused section symbols they keep).
pub fn symbol_set(obj: &Obj) -> Vec<SymEnt> {
    let mut v: Vec<SymEnt> = obj
        .symbols
        .iter()
        .skip(1)
        .filter(|s| s.ty != 3 && s.section != ".eh_frame")
        .cloned()
        .collect();
    v.sort();
    v
}

/// True inside the Nix build sandbox, where host tools must not be used.
pub fn pure_sandbox() -> bool {
    std::env::var("GPUCC_PURE_SANDBOX").is_ok_and(|v| v == "1")
}

pub fn find_on_path(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).map(|d| d.join(name)).find(|p| p.is_file())
}

fn works(tool: &Path) -> bool {
    Command::new(tool).arg("--version").output().is_ok_and(|o| o.status.success())
}

/// Locate GNU as for `arch`: `GPUCC_GNU_AS_AARCH64` / `GPUCC_GNU_AS_X86_64` override,
/// then plain `as` when the host matches, then the usual cross prefixes.
pub fn gnu_as(arch: Arch) -> Option<PathBuf> {
    if pure_sandbox() {
        return None;
    }
    let (var, cross): (&str, &[&str]) = match arch {
        Arch::Aarch64 => (
            "GPUCC_GNU_AS_AARCH64",
            &["aarch64-unknown-linux-gnu-as", "aarch64-linux-gnu-as"],
        ),
        Arch::X86_64 => ("GPUCC_GNU_AS_X86_64", &["x86_64-unknown-linux-gnu-as", "x86_64-linux-gnu-as"]),
    };
    if let Some(p) = std::env::var_os(var).map(PathBuf::from) {
        return works(&p).then_some(p);
    }
    let mut names: Vec<&str> = Vec::new();
    if Arch::host() == Some(arch) {
        names.push("as");
    }
    names.extend_from_slice(cross);
    let tool = names.into_iter().find_map(find_on_path)?;
    // Make sure it really is GNU as (not, say, an LLVM wrapper).
    let out = Command::new(&tool).arg("--version").output().ok()?;
    String::from_utf8_lossy(&out.stdout).contains("GNU assembler").then_some(tool)
}

/// Fresh scratch directory under the system temp dir (never inside the source tree).
pub fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gpucc-as-test-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

/// Assemble `src` with GNU as; `Err` carries its diagnostics.
pub fn run_gnu_as(tool: &Path, dir: &Path, stem: &str, src: &str) -> Result<Obj, String> {
    let s = dir.join(format!("{stem}.s"));
    let o = dir.join(format!("{stem}.o"));
    std::fs::write(&s, src).map_err(|e| e.to_string())?;
    let out = Command::new(tool).arg("-o").arg(&o).arg(&s).output().map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    }
    let bytes = std::fs::read(&o).map_err(|e| e.to_string())?;
    parse_elf(&bytes)
}

pub fn corpus_path(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("corpus").join(file)
}

/// One corpus entry.
#[derive(Debug, Clone)]
pub struct Entry {
    /// Statements separated by `;` (a literal `\n` stands for a real newline).
    pub text: String,
    /// Oldest GNU as release whose output this entry is compared against. Used for the
    /// few behaviours that changed between binutils releases (x86 NOP padding choice).
    pub min_gas: Option<(u32, u32)>,
}

/// Corpus snippets: one per line. Blank lines and lines starting with `//` are skipped;
/// a `[gas>=MAJOR.MINOR] ` prefix restricts the live comparison to newer GNU as.
pub fn load_corpus(file: &str) -> Vec<Entry> {
    let text = std::fs::read_to_string(corpus_path(file)).expect("read corpus");
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with("//"))
        .map(|l| match l.strip_prefix("[gas>=").and_then(|r| r.split_once("] ")) {
            Some((ver, rest)) => {
                let (major, minor) = ver.split_once('.').expect("version tag MAJOR.MINOR");
                Entry {
                    text: rest.to_string(),
                    min_gas: Some((major.parse().expect("major"), minor.parse().expect("minor"))),
                }
            }
            None => Entry { text: l.to_string(), min_gas: None },
        })
        .collect()
}

/// `(major, minor)` of a GNU as binary, from `as --version`.
pub fn gnu_as_version(tool: &Path) -> Option<(u32, u32)> {
    let out = Command::new(tool).arg("--version").output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let ver = text.lines().next()?.split_whitespace().last()?;
    let mut parts = ver.split('.');
    Some((parts.next()?.parse().ok()?, parts.next()?.parse().ok()?))
}

/// Source text GNU as and gpucc-as both receive for a corpus snippet.
pub fn snippet_source(snippet: &str) -> String {
    format!("{}\n", snippet.replace("\\n", "\n"))
}
