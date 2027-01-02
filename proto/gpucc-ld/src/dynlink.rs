//! Dynamic ELF64 Linking Primitives:
//! - Zero-copy `ET_DYN` shared library (`.so`) `.dynsym` / `.dynstr` / `.dynamic` (`DT_SONAME`) ingestion,
//! - GNU `ld` ASCII linker script parser (`GROUP`, `INPUT`, `AS_NEEDED`, `OUTPUT_FORMAT`, `EXTERN`, `SEARCH_DIR`),
//! - Library search (`-L<dir>`, `-l<name>` preferring `lib<name>.so` then `lib<name>.a`, or `lib<name>.a` under `-static`),
//! - Parallel radix-bucketed `.gnu.hash` (`SHT_GNU_HASH` / `DT_GNU_HASH`, 64-bit Bloom filter + `djb2` hash buckets & chains),
//! - Executable `.plt` & `.got.plt` stub generation for `EM_AARCH64` (32B `PLT0` + 16B `PLTn`) and `EM_X86_64` (16B `PLT0` + 16B `PLTn`),
//! - 16-byte AArch64 `> 128 MiB` range-extension veneer encoding (`ADRP x16; ADD x16; BR x16; NOP`).

use std::mem::size_of;
use std::path::{Path, PathBuf};

pub use object::elf::gnu_hash;
use object::elf::{
    GnuHashHeader, VER_FLG_BASE, VER_NDX_LOCAL, VERSYM_HIDDEN, VERSYM_VERSION, Versym,
};
use object::read::elf::{FileHeader as _, ProgramHeader as _, SectionHeader as _, Sym as _};
use gpucc_hal::{HybridBackend, LinkRank, LinkSymbol};
use rustc_hash::FxHashMap;

use crate::elf::*;

// ============================================================
// Library Search (`-L` / `-l`) & GNU `ld` ASCII Linker Script Parser
// ============================================================

/// Resolve `-l<spec>` across `search_dirs`.
/// - `-l:filename` searches exact `filename`.
/// - When `allow_shared == true`, checks `dir/lib<spec>.so` then `dir/lib<spec>.a` in each directory.
/// - When `allow_shared == false` (`-static`), checks `dir/lib<spec>.a` in each directory.
pub fn resolve_library_in_dirs(
    spec: &str,
    search_dirs: &[PathBuf],
    allow_shared: bool,
) -> Result<PathBuf, LinkError> {
    if let Some(exact) = spec.strip_prefix(':') {
        for dir in search_dirs {
            let cand = dir.join(exact);
            if cand.is_file() {
                return Ok(cand);
            }
        }
        return Err(LinkError::Parse(format!(
            "unable to find library '{exact}' in -L search paths"
        )));
    }

    let so_name = format!("lib{spec}.so");
    let ar_name = format!("lib{spec}.a");
    for dir in search_dirs {
        if allow_shared {
            let cand_so = dir.join(&so_name);
            if cand_so.is_file() {
                return Ok(cand_so);
            }
        }
        let cand_ar = dir.join(&ar_name);
        if cand_ar.is_file() {
            return Ok(cand_ar);
        }
    }

    let kind = if allow_shared {
        format!("{so_name} or {ar_name}")
    } else {
        ar_name
    };
    Err(LinkError::Parse(format!(
        "unable to find library '{kind}' in -L search paths"
    )))
}

/// Fast heuristic check whether a non-ELF, non-archive byte slice is an ASCII GNU `ld` script.
pub fn looks_like_gnu_linker_script(buf: &[u8]) -> bool {
    if buf.is_empty() || buf.starts_with(&ELFMAG) || crate::ingest::is_archive_magic(buf) {
        return false;
    }
    // Reject binary blobs containing NUL bytes in the first 4 KiB.
    let probe = &buf[..buf.len().min(4096)];
    if probe.contains(&0) {
        return false;
    }
    let Ok(text) = std::str::from_utf8(buf) else {
        return false;
    };
    text.contains("GROUP")
        || text.contains("INPUT")
        || text.contains("AS_NEEDED")
        || text.contains("OUTPUT_FORMAT")
        || text.contains("SEARCH_DIR")
        || text.contains("EXTERN")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptResolvedItem {
    pub path: PathBuf,
    pub as_needed: bool,
    pub script_group: Option<u32>,
}

#[derive(Debug, Default)]
pub struct ParsedLinkerScript {
    pub items: Vec<ScriptResolvedItem>,
    pub extern_syms: Vec<String>,
    pub extra_search_dirs: Vec<PathBuf>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ScriptTok {
    LParen,
    RParen,
    Comma,
    Semi,
    Word(String),
}

fn tokenize_linker_script(script_name: &str, text: &str) -> Result<Vec<ScriptTok>, LinkError> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut toks = Vec::new();

    while i < n {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // C-style `/* ... */` block comment
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
            i += 2;
            let mut closed = false;
            while i + 1 < n {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err(LinkError::Parse(format!(
                    "{script_name}: unterminated /* ... */ comment in GNU linker script"
                )));
            }
            continue;
        }
        // Line `#` comment
        if b == b'#' {
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        match b {
            b'(' => {
                toks.push(ScriptTok::LParen);
                i += 1;
            }
            b')' => {
                toks.push(ScriptTok::RParen);
                i += 1;
            }
            b',' => {
                toks.push(ScriptTok::Comma);
                i += 1;
            }
            b';' => {
                toks.push(ScriptTok::Semi);
                i += 1;
            }
            b'"' => {
                i += 1;
                let start = i;
                while i < n && bytes[i] != b'"' {
                    i += 1;
                }
                if i >= n {
                    return Err(LinkError::Parse(format!(
                        "{script_name}: unterminated quoted string in GNU linker script"
                    )));
                }
                toks.push(ScriptTok::Word(text[start..i].to_string()));
                i += 1;
            }
            _ => {
                let start = i;
                while i < n {
                    let c = bytes[i];
                    if c.is_ascii_whitespace()
                        || matches!(c, b'(' | b')' | b',' | b';' | b'"')
                        || (c == b'/' && i + 1 < n && bytes[i + 1] == b'*')
                    {
                        break;
                    }
                    i += 1;
                }
                toks.push(ScriptTok::Word(text[start..i].to_string()));
            }
        }
    }
    Ok(toks)
}

fn skip_balanced_parens(
    script_name: &str,
    toks: &[ScriptTok],
    pos: &mut usize,
) -> Result<(), LinkError> {
    if toks.get(*pos) != Some(&ScriptTok::LParen) {
        return Err(LinkError::Parse(format!(
            "{script_name}: expected '(' in GNU linker script"
        )));
    }
    *pos += 1;
    let mut depth = 1usize;
    while *pos < toks.len() && depth > 0 {
        match toks[*pos] {
            ScriptTok::LParen => depth += 1,
            ScriptTok::RParen => depth -= 1,
            _ => {}
        }
        *pos += 1;
    }
    if depth != 0 {
        return Err(LinkError::Parse(format!(
            "{script_name}: unbalanced '(' in GNU linker script"
        )));
    }
    Ok(())
}

fn resolve_script_entry_path(
    raw_token: &str,
    script_dir: Option<&Path>,
    local_search_dirs: &[PathBuf],
    sysroot: Option<&Path>,
    allow_shared: bool,
) -> Result<PathBuf, LinkError> {
    if let Some(lib_name) = raw_token.strip_prefix("-l") {
        let mut dirs = Vec::with_capacity(local_search_dirs.len() + 1);
        if let Some(sd) = script_dir {
            dirs.push(sd.to_path_buf());
        }
        dirs.extend_from_slice(local_search_dirs);
        return resolve_library_in_dirs(lib_name, &dirs, allow_shared);
    }

    // Handle `=` or `$SYSROOT` sysroot prefix used by GNU ld scripts
    let (had_sysroot_prefix, stripped) = if let Some(s) = raw_token.strip_prefix("$SYSROOT") {
        (true, s)
    } else if let Some(s) = raw_token.strip_prefix('=') {
        (true, s)
    } else {
        (false, raw_token)
    };

    let p = Path::new(stripped);
    if p.is_absolute() || had_sysroot_prefix {
        if let Some(sr) = sysroot {
            let rel = stripped.trim_start_matches('/');
            let cand = sr.join(rel);
            if cand.is_file() {
                return Ok(cand);
            }
        }
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        // Fallback: try basename in script_dir or search_dirs (vital for hermetic/relocated sysroots!)
        if let Some(fname) = p.file_name() {
            if let Some(sd) = script_dir {
                let cand = sd.join(fname);
                if cand.is_file() {
                    return Ok(cand);
                }
            }
            for dir in local_search_dirs {
                let cand = dir.join(fname);
                if cand.is_file() {
                    return Ok(cand);
                }
            }
        }
        return Err(LinkError::Parse(format!(
            "GNU linker script referenced missing file '{raw_token}'"
        )));
    }

    // Relative / bare filename (e.g. `GROUP ( libgcc_s.so.1 -lgcc )`)
    if let Some(sd) = script_dir {
        let cand = sd.join(p);
        if cand.is_file() {
            return Ok(cand);
        }
    }
    for dir in local_search_dirs {
        let cand = dir.join(p);
        if cand.is_file() {
            return Ok(cand);
        }
    }
    if p.is_file() {
        return Ok(p.to_path_buf());
    }

    Err(LinkError::Parse(format!(
        "unable to resolve '{raw_token}' referenced by GNU linker script"
    )))
}

#[allow(clippy::too_many_arguments)]
fn parse_group_or_input_list(
    script_name: &str,
    toks: &[ScriptTok],
    pos: &mut usize,
    inherited_as_needed: bool,
    inherited_group: Option<u32>,
    script_dir: Option<&Path>,
    search_dirs: &[PathBuf],
    sysroot: Option<&Path>,
    allow_shared: bool,
    out_items: &mut Vec<ScriptResolvedItem>,
) -> Result<(), LinkError> {
    if toks.get(*pos) != Some(&ScriptTok::LParen) {
        return Err(LinkError::Parse(format!(
            "{script_name}: expected '(' after GROUP/INPUT/AS_NEEDED"
        )));
    }
    *pos += 1;

    while *pos < toks.len() {
        match &toks[*pos] {
            ScriptTok::RParen => {
                *pos += 1;
                return Ok(());
            }
            ScriptTok::Comma | ScriptTok::Semi => {
                *pos += 1;
            }
            ScriptTok::Word(w) if w == "AS_NEEDED" => {
                *pos += 1;
                parse_group_or_input_list(
                    script_name,
                    toks,
                    pos,
                    true,
                    inherited_group,
                    script_dir,
                    search_dirs,
                    sysroot,
                    allow_shared,
                    out_items,
                )?;
            }
            ScriptTok::Word(w) if w == "-l" => {
                *pos += 1;
                let Some(ScriptTok::Word(lib_name)) = toks.get(*pos) else {
                    return Err(LinkError::Parse(format!(
                        "{script_name}: '-l' requires library name in linker script"
                    )));
                };
                *pos += 1;
                let flag = format!("-l{lib_name}");
                let resolved = resolve_script_entry_path(
                    &flag,
                    script_dir,
                    search_dirs,
                    sysroot,
                    allow_shared,
                )?;
                out_items.push(ScriptResolvedItem {
                    path: resolved,
                    as_needed: inherited_as_needed,
                    script_group: inherited_group,
                });
            }
            ScriptTok::Word(w) => {
                *pos += 1;
                let resolved = resolve_script_entry_path(
                    w,
                    script_dir,
                    search_dirs,
                    sysroot,
                    allow_shared,
                )?;
                out_items.push(ScriptResolvedItem {
                    path: resolved,
                    as_needed: inherited_as_needed,
                    script_group: inherited_group,
                });
            }
            ScriptTok::LParen => {
                return Err(LinkError::Parse(format!(
                    "{script_name}: unexpected '(' inside GROUP/INPUT list"
                )));
            }
        }
    }

    Err(LinkError::Parse(format!(
        "{script_name}: missing closing ')' in GROUP/INPUT/AS_NEEDED"
    )))
}

pub fn parse_gnu_linker_script(
    script_name: &str,
    script_bytes: &[u8],
    inherited_as_needed: bool,
    search_dirs: &[PathBuf],
    sysroot: Option<&Path>,
    allow_shared: bool,
) -> Result<ParsedLinkerScript, LinkError> {
    let text = std::str::from_utf8(script_bytes).map_err(|e| {
        LinkError::Parse(format!("{script_name}: invalid UTF-8 in linker script: {e}"))
    })?;
    let toks = tokenize_linker_script(script_name, text)?;
    let script_path = Path::new(script_name);
    let script_dir = script_path.parent().filter(|p| !p.as_os_str().is_empty());

    let mut local_dirs: Vec<PathBuf> = search_dirs.to_vec();
    let mut parsed = ParsedLinkerScript::default();
    let mut next_script_group: u32 = 0;
    let mut pos = 0usize;

    while pos < toks.len() {
        match &toks[pos] {
            ScriptTok::Semi | ScriptTok::Comma => {
                pos += 1;
            }
            ScriptTok::Word(cmd) if cmd == "GROUP" || cmd == "INPUT" => {
                let grp = if cmd == "GROUP" {
                    let g = next_script_group;
                    next_script_group += 1;
                    Some(g)
                } else {
                    None
                };
                pos += 1;
                parse_group_or_input_list(
                    script_name,
                    &toks,
                    &mut pos,
                    inherited_as_needed,
                    grp,
                    script_dir,
                    &local_dirs,
                    sysroot,
                    allow_shared,
                    &mut parsed.items,
                )?;
            }
            ScriptTok::Word(cmd) if cmd == "AS_NEEDED" => {
                pos += 1;
                parse_group_or_input_list(
                    script_name,
                    &toks,
                    &mut pos,
                    true,
                    None,
                    script_dir,
                    &local_dirs,
                    sysroot,
                    allow_shared,
                    &mut parsed.items,
                )?;
            }
            ScriptTok::Word(cmd) if cmd == "SEARCH_DIR" => {
                pos += 1;
                if toks.get(pos) != Some(&ScriptTok::LParen) {
                    return Err(LinkError::Parse(format!(
                        "{script_name}: expected '(' after SEARCH_DIR"
                    )));
                }
                pos += 1;
                while pos < toks.len() && toks[pos] != ScriptTok::RParen {
                    if let ScriptTok::Word(dir_tok) = &toks[pos] {
                        let clean = dir_tok
                            .strip_prefix("$SYSROOT")
                            .or_else(|| dir_tok.strip_prefix('='))
                            .unwrap_or(dir_tok.as_str());
                        let pb = if let Some(sr) = sysroot
                            && (dir_tok.starts_with('=') || dir_tok.starts_with("$SYSROOT"))
                        {
                            sr.join(clean.trim_start_matches('/'))
                        } else {
                            PathBuf::from(clean)
                        };
                        local_dirs.push(pb.clone());
                        parsed.extra_search_dirs.push(pb);
                    }
                    pos += 1;
                }
                if toks.get(pos) == Some(&ScriptTok::RParen) {
                    pos += 1;
                }
            }
            ScriptTok::Word(cmd) if cmd == "EXTERN" => {
                pos += 1;
                if toks.get(pos) != Some(&ScriptTok::LParen) {
                    return Err(LinkError::Parse(format!(
                        "{script_name}: expected '(' after EXTERN"
                    )));
                }
                pos += 1;
                while pos < toks.len() && toks[pos] != ScriptTok::RParen {
                    if let ScriptTok::Word(sym) = &toks[pos] {
                        parsed.extern_syms.push(sym.clone());
                    }
                    pos += 1;
                }
                if toks.get(pos) == Some(&ScriptTok::RParen) {
                    pos += 1;
                }
            }
            ScriptTok::Word(cmd)
                if matches!(
                    cmd.as_str(),
                    "OUTPUT_FORMAT" | "OUTPUT_ARCH" | "ENTRY" | "VERSION"
                ) =>
            {
                pos += 1;
                if toks.get(pos) == Some(&ScriptTok::LParen) {
                    skip_balanced_parens(script_name, &toks, &mut pos)?;
                }
            }
            other => {
                return Err(LinkError::Parse(format!(
                    "{script_name}: unsupported token {other:?} in GNU linker script"
                )));
            }
        }
    }

    Ok(parsed)
}

// ============================================================
// Zero-Copy `ET_DYN` Shared Library (`.so`) Ingestion
// ============================================================

#[derive(Debug, Clone)]
pub struct SharedExportSym {
    pub name: String,
    pub name_hash_128: u128,
    pub st_bind: u8,
    pub st_type: u8,
    pub st_size: u64,
    /// The symbol's address inside the DSO; equal values identify aliases (`environ`/`__environ`).
    pub st_value: u64,
    /// `sh_addralign` of the DSO section defining the symbol (`0` when section headers are stripped).
    pub sec_align: u64,
    /// Index into [`ParsedSharedObject::version_names`] of the symbol's version
    /// (`None`: unversioned).
    pub ver_idx: Option<u32>,
    /// `true`: `name` is spelled `symbol@VERSION`, so only an explicitly versioned reference
    /// (`.symver`) binds to this record. Every versioned export has one, default or not.
    pub is_qualified: bool,
}

#[derive(Debug, Clone)]
pub struct ParsedSharedObject {
    pub dso_id: u32,
    pub cli_order: u32,
    pub path_name: String,
    pub soname: String,
    pub arch: Arch,
    pub as_needed: bool,
    pub exports: Vec<SharedExportSym>,
    /// Undefined global/weak symbol names (`SHN_UNDEF`) appearing in the DSO's `.dynsym`.
    pub undefined_syms: Vec<String>,
    /// The `STB_GLOBAL` subset of `undefined_syms`: what `--no-allow-shlib-undefined` checks.
    pub strong_undefined_syms: Vec<String>,
    /// `DT_NEEDED` sonames of the DSO itself.
    pub needed: Vec<String>,
    /// Names of the version definitions (`.gnu.version_d`) the exports refer to.
    pub version_names: Vec<String>,
}

fn default_soname_from_path(path_name: &str) -> String {
    Path::new(path_name)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| path_name.to_string())
}

/// Parse an `ET_DYN` shared library (`.so`) directly from a zero-copy `&[u8]` slice (`MappedBytes`),
/// extracting `DT_SONAME` (or basename fallback) and all default-visible exported dynamic symbols.
pub fn parse_elf64_shared_object(
    dso_id: u32,
    cli_order: u32,
    obj_name: &str,
    as_needed: bool,
    buf: &[u8],
) -> Result<ParsedSharedObject, LinkError> {
    let ehdr = Elf64Ehdr::parse(buf).map_err(|e| LinkError::Parse(format!("{obj_name}: {e}")))?;
    if !ehdr.is_little_endian() {
        return Err(LinkError::Parse(format!(
            "{obj_name}: expected 64-bit little-endian ELF64 DSO"
        )));
    }
    let e_type = ehdr.e_type(LittleEndian);
    if e_type != ET_DYN {
        return Err(LinkError::Parse(format!(
            "{obj_name}: expected ET_DYN (3), found e_type={e_type}"
        )));
    }
    let e_machine = ehdr.e_machine(LittleEndian);
    let arch = Arch::from_e_machine(e_machine).ok_or_else(|| {
        LinkError::Parse(format!(
            "{obj_name}: unsupported DSO architecture e_machine={e_machine}"
        ))
    })?;

    let raw_shdrs = ehdr
        .section_headers(LittleEndian, buf)
        .map_err(|e| LinkError::Parse(format!("{obj_name}: {e}")))?;
    let linked_strtab = |sh: &Elf64Shdr, ctx_sec: &str| -> Result<Option<&[u8]>, LinkError> {
        let link = sh.sh_link(LittleEndian) as usize;
        if link == 0 {
            return Ok(None);
        }
        let str_sh = raw_shdrs.get(link).ok_or_else(|| {
            LinkError::Parse(format!("{obj_name}: {ctx_sec} sh_link {link} out of range"))
        })?;
        str_sh
            .data(LittleEndian, buf)
            .map(Some)
            .map_err(|e| LinkError::Parse(format!("{obj_name}: {ctx_sec} string table: {e}")))
    };

    let mut dynsyms: Option<&[Elf64Sym]> = None;
    let mut dynstr_slice: Option<&[u8]> = None;
    let mut dynamic_entries: Option<&[Elf64Dyn]> = None;
    let mut dyn_str_for_dynamic: Option<&[u8]> = None;
    let mut versyms: Option<&[Versym<LittleEndian>]> = None;
    let mut verdef_slices: Option<(&[u8], &[u8])> = None;
    let mut sec_aligns: Vec<u64> = Vec::with_capacity(raw_shdrs.len());

    for sh in raw_shdrs {
        sec_aligns.push(sh.sh_addralign(LittleEndian));
        match sh.sh_type(LittleEndian) {
            SHT_DYNSYM => {
                dynsyms = Some(
                    sh.data_as_array(LittleEndian, buf)
                        .map_err(|e| LinkError::Parse(format!("{obj_name}: .dynsym: {e}")))?,
                );
                dynstr_slice = linked_strtab(sh, ".dynsym")?;
            }
            SHT_DYNAMIC => {
                dynamic_entries = Some(
                    sh.data_as_array(LittleEndian, buf)
                        .map_err(|e| LinkError::Parse(format!("{obj_name}: .dynamic: {e}")))?,
                );
                dyn_str_for_dynamic = linked_strtab(sh, ".dynamic")?;
            }
            SHT_GNU_VERSYM => {
                versyms = Some(
                    sh.data_as_array(LittleEndian, buf)
                        .map_err(|e| LinkError::Parse(format!("{obj_name}: .gnu.version: {e}")))?,
                );
            }
            SHT_GNU_VERDEF => {
                let defs = sh
                    .data(LittleEndian, buf)
                    .map_err(|e| LinkError::Parse(format!("{obj_name}: .gnu.version_d: {e}")))?;
                if let Some(strs) = linked_strtab(sh, ".gnu.version_d")? {
                    verdef_slices = Some((defs, strs));
                }
            }
            _ => {}
        }
    }

    let phdrs = ehdr
        .program_headers(LittleEndian, buf)
        .map_err(|e| LinkError::Parse(format!("{obj_name}: {e}")))?;
    if raw_shdrs.is_empty() && phdrs.is_empty() {
        return Err(LinkError::Parse(format!(
            "{obj_name}: missing both section headers and program headers"
        )));
    }

    // Fallback to `PT_DYNAMIC` + `PT_LOAD` VMA-to-offset mapping if `.dynamic` section header was stripped.
    if dynamic_entries.is_none() && !phdrs.is_empty() {
        let mut loads: Vec<(u64, u64, u64)> = Vec::new();
        for ph in phdrs {
            let p_type = ph.p_type(LittleEndian);
            if p_type == PT_LOAD {
                loads.push((
                    ph.p_vaddr(LittleEndian),
                    ph.p_filesz(LittleEndian),
                    ph.p_offset(LittleEndian),
                ));
            } else if p_type == PT_DYNAMIC {
                let dbytes = ph
                    .data(LittleEndian, buf)
                    .map_err(|_| LinkError::Parse(format!("{obj_name}: PT_DYNAMIC out of bounds")))?;
                let count = dbytes.len() / ELF64_DYN_SIZE;
                dynamic_entries = slice_from_bytes::<Elf64Dyn>(dbytes, count)
                    .ok()
                    .map(|(s, _)| s);
            }
        }
        if dynstr_slice.is_none()
            && let Some(dyns) = dynamic_entries
        {
            let mut strtab_vma = None;
            let mut strsz = None;
            for d in dyns {
                let tag = d.d_tag.get(LittleEndian);
                let val = d.d_val.get(LittleEndian);
                if tag == DT_NULL {
                    break;
                } else if tag == DT_STRTAB {
                    strtab_vma = Some(val);
                } else if tag == DT_STRSZ {
                    strsz = Some(val as usize);
                }
            }
            if let (Some(vma), Some(sz)) = (strtab_vma, strsz) {
                for &(lv, lfsz, loff) in &loads {
                    if let Some(lv_end) = lv.checked_add(lfsz)
                        && vma >= lv
                        && vma < lv_end
                        && let Some(foff_u64) = loff.checked_add(vma - lv)
                        && let Ok(foff) = usize::try_from(foff_u64)
                    {
                        let fend = foff.checked_add(sz).ok_or_else(|| {
                            LinkError::Parse(format!("{obj_name}: DT_STRTAB size overflow"))
                        })?;
                        dynstr_slice = Some(buf.get(foff..fend).ok_or_else(|| {
                            LinkError::Parse(format!("{obj_name}: DT_STRTAB out of bounds"))
                        })?);
                        break;
                    }
                }
            }
        }
    }

    let eff_dynstr = dynstr_slice.or(dyn_str_for_dynamic).unwrap_or(&[]);
    let has_dynstr = dynstr_slice.is_some() || dyn_str_for_dynamic.is_some();
    let mut soname = None;
    let mut needed: Vec<String> = Vec::new();
    if let Some(dyns) = dynamic_entries {
        let dyn_strs = dyn_str_for_dynamic.unwrap_or(eff_dynstr);
        for d in dyns {
            let tag = d.d_tag.get(LittleEndian);
            let val = d.d_val.get(LittleEndian) as usize;
            if tag == DT_NULL {
                break;
            }
            if tag == DT_SONAME && has_dynstr {
                let s = read_cstr(dyn_strs, val)?;
                if !s.is_empty() {
                    soname = Some(s.to_string());
                }
            } else if tag == DT_NEEDED && has_dynstr {
                let s = read_cstr(dyn_strs, val)?;
                if !s.is_empty() {
                    needed.push(s.to_string());
                }
            }
        }
    }
    let soname = soname.unwrap_or_else(|| default_soname_from_path(obj_name));

    let mut version_names: Vec<String> = Vec::new();
    let mut ver_ndx_to_name: FxHashMap<u16, u32> = FxHashMap::default();
    if let Some((defs, strs)) = verdef_slices {
        let mut off = 0usize;
        for _ in 0..=defs.len() / size_of::<Elf64Verdef>() {
            let Some(tail) = defs.get(off..) else {
                return Err(LinkError::Parse(format!(
                    "{obj_name}: .gnu.version_d vd_next out of bounds"
                )));
            };
            if tail.is_empty() {
                break;
            }
            let Ok((vd, _)) = from_bytes::<Elf64Verdef>(tail) else {
                return Err(LinkError::Parse(format!(
                    "{obj_name}: truncated Elf64_Verdef in .gnu.version_d"
                )));
            };
            let vd_flags = vd.vd_flags.get(LittleEndian);
            let vd_ndx = vd.vd_ndx.get(LittleEndian) & VERSYM_VERSION;
            let vd_cnt = vd.vd_cnt.get(LittleEndian);
            let vd_aux = vd.vd_aux.get(LittleEndian) as usize;
            let vd_next = vd.vd_next.get(LittleEndian) as usize;
            if (vd_flags & VER_FLG_BASE) == 0 && vd_ndx > 1 && vd_cnt > 0 {
                let aux_slice = tail.get(vd_aux..).ok_or_else(|| {
                    LinkError::Parse(format!("{obj_name}: .gnu.version_d vd_aux out of bounds"))
                })?;
                let (vda, _) = from_bytes::<Elf64Verdaux>(aux_slice).map_err(|_| {
                    LinkError::Parse(format!(
                        "{obj_name}: truncated Elf64_Verdaux in .gnu.version_d"
                    ))
                })?;
                let vda_name = vda.vda_name.get(LittleEndian) as usize;
                let name = read_cstr(strs, vda_name)?;
                if !name.is_empty() {
                    ver_ndx_to_name.insert(vd_ndx, version_names.len() as u32);
                    version_names.push(name.to_string());
                }
            }
            if vd_next == 0 {
                break;
            }
            off = off.checked_add(vd_next).ok_or_else(|| {
                LinkError::Parse(format!("{obj_name}: .gnu.version_d vd_next overflow"))
            })?;
        }
    }

    let mut exports = Vec::new();
    let mut undefined_syms = Vec::new();
    let mut strong_undefined_syms = Vec::new();
    if let Some(syms) = dynsyms {
        for (s_idx, sym) in syms.iter().enumerate().skip(1) {
            let st_name = sym.st_name(LittleEndian) as usize;
            if st_name != 0 {
                let _ = read_cstr(eff_dynstr, st_name)?;
            }
            let st_bind = sym.st_bind();
            let st_type = sym.st_type();
            let vis = sym.st_other() & 0x3;
            let st_shndx = sym.st_shndx(LittleEndian);
            let st_value = sym.st_value(LittleEndian);
            let st_size = sym.st_size(LittleEndian);

            if st_name == 0 || !matches!(st_bind, STB_GLOBAL | STB_WEAK) {
                continue;
            }
            if st_shndx == SHN_UNDEF {
                let name = read_cstr(eff_dynstr, st_name)?;
                if !name.is_empty() {
                    undefined_syms.push(name.to_string());
                    if st_bind == STB_GLOBAL {
                        strong_undefined_syms.push(name.to_string());
                    }
                }
                continue;
            }

            let mut is_hidden_version = false;
            let mut ver_idx: Option<u32> = None;
            if let Some(vs) = versyms
                && let Some(v) = vs.get(s_idx)
            {
                let ver = v.0.get(LittleEndian);
                let ver_num = ver & VERSYM_VERSION;
                // `VER_NDX_LOCAL` (0) marks a DSO-internal symbol: never export for linking!
                if ver_num == VER_NDX_LOCAL {
                    continue;
                }
                is_hidden_version = (ver & VERSYM_HIDDEN) != 0;
                ver_idx = ver_ndx_to_name.get(&ver_num).copied();
            }
            if is_hidden_version && ver_idx.is_none() {
                continue;
            }
            if matches!(vis, STV_HIDDEN | STV_INTERNAL) {
                continue;
            }
            let name = read_cstr(eff_dynstr, st_name)?;
            if name.is_empty() {
                continue;
            }
            let sec_align = sec_aligns.get(st_shndx as usize).copied().unwrap_or(0);
            if !is_hidden_version {
                exports.push(SharedExportSym {
                    name: name.to_string(),
                    name_hash_128: hash128_bytes(name.as_bytes()),
                    st_bind,
                    st_type,
                    st_size,
                    st_value,
                    sec_align,
                    ver_idx,
                    is_qualified: false,
                });
            }
            if let Some(vi) = ver_idx {
                let qualified = format!("{name}@{}", version_names[vi as usize]);
                exports.push(SharedExportSym {
                    name_hash_128: hash128_bytes(qualified.as_bytes()),
                    name: qualified,
                    st_bind,
                    st_type,
                    st_size,
                    st_value,
                    sec_align,
                    ver_idx,
                    is_qualified: true,
                });
            }
        }
    }

    Ok(ParsedSharedObject {
        dso_id,
        cli_order,
        path_name: obj_name.to_string(),
        soname,
        arch,
        as_needed,
        exports,
        undefined_syms,
        strong_undefined_syms,
        needed,
        version_names,
    })
}

// ============================================================
// Parallel Radix-Bucketed `.gnu.hash` (`SHT_GNU_HASH` / `DT_GNU_HASH`)
// ============================================================

#[derive(Debug, Clone)]
pub struct ExportSymForHash {
    pub gsym_idx: u32,
    pub hash: u32,
    pub bucket: u32,
}

#[derive(Debug, Clone)]
pub struct BuiltGnuHash {
    pub bytes: Vec<u8>,
    pub ordered_exported_gsyms: Vec<u32>,
    pub nbuckets: u32,
    pub symoffset: u32,
    pub maskwords: u32,
}

/// Build an ELF64 `.gnu.hash` section (`SHT_GNU_HASH`) with a 64-bit Bloom filter, radix-sorted
/// hash buckets, and chain array (`symoffset = 1 + num_unhashed_undef_dynsyms`).
pub fn build_gnu_hash_section(
    exported_gsyms: &[(u32, &str)],
    symoffset: u32,
) -> BuiltGnuHash {
    assemble_gnu_hash(
        exported_gsyms
            .iter()
            .map(|&(id, name)| (id, gnu_hash(name.as_bytes()))),
        symoffset,
    )
}

/// Use the precise `.dynstr` names, including unqualified spellings of
/// versioned exports and COPY aliases not in the object symbol table.
pub(crate) fn build_gnu_hash_with_backend(
    exported_gsyms: &[(u32, &str)],
    symoffset: u32,
    arch: Arch,
    backend: &HybridBackend,
) -> Result<BuiltGnuHash, LinkError> {
    if exported_gsyms.is_empty() {
        return Ok(build_gnu_hash_section(&[], symoffset));
    }
    let symbols = crate::sym_resolve::symbol_wave(
        backend,
        arch,
        exported_gsyms.iter().map(|&(_, name)| {
            (
                name,
                LinkSymbol {
                    rank: LinkRank::SharedDef,
                    ..Default::default()
                },
            )
        }),
    )?;
    Ok(assemble_gnu_hash(
        exported_gsyms
            .iter()
            .zip(symbols.iter())
            .map(|(&(id, _), s)| (id, s.gnu_hash)),
        symoffset,
    ))
}

fn assemble_gnu_hash(
    exports: impl ExactSizeIterator<Item = (u32, u32)>,
    symoffset: u32,
) -> BuiltGnuHash {
    let n_exp = exports.len();
    let shift2: u32 = 6;

    if n_exp == 0 {
        let hdr = GnuHashHeader {
            bucket_count: U32::new(LittleEndian, 1),
            symbol_base: U32::new(LittleEndian, symoffset.max(1)),
            bloom_count: U32::new(LittleEndian, 1),
            bloom_shift: U32::new(LittleEndian, shift2),
        };
        let mut bytes = vec![0u8; 28];
        bytes[..16].copy_from_slice(bytes_of(&hdr));
        return BuiltGnuHash {
            bytes,
            ordered_exported_gsyms: Vec::new(),
            nbuckets: 1,
            symoffset: symoffset.max(1),
            maskwords: 1,
        };
    }

    let nbuckets = (n_exp.div_ceil(2)).max(1).next_power_of_two() as u32;
    let maskwords = ((n_exp / 8).max(1).next_power_of_two()) as u32;

    let hashed: Vec<ExportSymForHash> = exports
        .map(|(gsym_idx, hash)| ExportSymForHash {
            gsym_idx,
            hash,
            bucket: hash % nbuckets,
        })
        .collect();

    // 2. Deterministic radix-bucket sort by `(bucket, gsym_idx)` (`O(N + B)` counting prefix-sum!).
    let nb = nbuckets as usize;
    let mut counts = vec![0usize; nb];
    for item in &hashed {
        counts[item.bucket as usize] += 1;
    }
    let mut offsets = vec![0usize; nb];
    let mut running = 0usize;
    for b in 0..nb {
        offsets[b] = running;
        running += counts[b];
    }
    let mut radix_sorted = vec![
        ExportSymForHash {
            gsym_idx: 0,
            hash: 0,
            bucket: 0,
        };
        n_exp
    ];
    let mut cursors = offsets.clone();
    for item in hashed {
        let dst = cursors[item.bucket as usize];
        cursors[item.bucket as usize] += 1;
        radix_sorted[dst] = item;
    }

    // 3. Populate 64-bit Bloom filter, `buckets` array, and `chains` array.
    let mw = maskwords as usize;
    let mut bloom = vec![0u64; mw];
    for item in &radix_sorted {
        let h1 = item.hash;
        let h2 = h1 >> shift2;
        let word_idx = ((h1 as usize) / 64) & (mw - 1);
        let bit1 = h1 & 63;
        let bit2 = h2 & 63;
        bloom[word_idx] |= (1u64 << bit1) | (1u64 << bit2);
    }

    let mut buckets = vec![0u32; nb];
    let mut chains = vec![0u32; n_exp];
    for b in 0..nb {
        let count = counts[b];
        if count == 0 {
            continue;
        }
        let start = offsets[b];
        let end = start + count;
        buckets[b] = symoffset + (start as u32);
        for k in start..end {
            let mut c = radix_sorted[k].hash & !1u32;
            if k + 1 == end {
                c |= 1u32; // Bit 0 terminates the bucket chain!
            }
            chains[k] = c;
        }
    }

    // 4. Serialize `.gnu.hash` binary payload.
    let total_bytes = 16 + mw * 8 + nb * 4 + n_exp * 4;
    let mut bytes = vec![0u8; total_bytes];
    write_u32_le(&mut bytes, 0, nbuckets);
    write_u32_le(&mut bytes, 4, symoffset);
    write_u32_le(&mut bytes, 8, maskwords);
    write_u32_le(&mut bytes, 12, shift2);

    let mut cursor = 16usize;
    for &w in &bloom {
        write_u64_le(&mut bytes, cursor, w);
        cursor += 8;
    }
    for &b in &buckets {
        write_u32_le(&mut bytes, cursor, b);
        cursor += 4;
    }
    for &c in &chains {
        write_u32_le(&mut bytes, cursor, c);
        cursor += 4;
    }

    let ordered_exported_gsyms = radix_sorted.into_iter().map(|e| e.gsym_idx).collect();

    BuiltGnuHash {
        bytes,
        ordered_exported_gsyms,
        nbuckets,
        symoffset,
        maskwords,
    }
}

// ============================================================
// Executable `.plt`, `.got.plt`, and AArch64 Range-Extension Veneers
// ============================================================

#[inline]
pub const fn plt_header_size(arch: Arch) -> u64 {
    match arch {
        Arch::AArch64 => 32,
        Arch::X86_64 => 16,
    }
}

#[inline]
pub const fn plt_entry_size(_arch: Arch) -> u64 {
    16
}

#[inline]
pub const fn plt_total_size(arch: Arch, n_entries: usize) -> u64 {
    if n_entries == 0 {
        0
    } else {
        plt_header_size(arch) + (n_entries as u64) * plt_entry_size(arch)
    }
}

#[inline]
pub const fn plt_slot_vma(arch: Arch, plt_base_vma: u64, plt_idx: u32) -> u64 {
    plt_base_vma + plt_header_size(arch) + (plt_idx as u64) * plt_entry_size(arch)
}

#[inline]
fn encode_aarch64_adrp_x16(pc: u64, target: u64) -> Result<u32, LinkError> {
    let page_diff = ((target as i128) & !0xfff) - ((pc as i128) & !0xfff);
    if page_diff < -(1_i128 << 32) || page_diff >= (1_i128 << 32) {
        return Err(LinkError::RelocOverflow {
            object: "<synthesized-stub>".to_string(),
            section: ".plt/.text.veneer".to_string(),
            offset: pc,
            r_type: R_AARCH64_ADR_PREL_PG_HI21,
            detail: format!("synthesized ADRP x16 out of +-4 GiB range: {page_diff:#x}"),
        });
    }
    let imm21 = ((page_diff >> 12) as i64 as u32) & 0x1f_ffff;
    let immlo = imm21 & 0x3;
    let immhi = (imm21 >> 2) & 0x7_ffff;
    Ok(0x9000_0010 | (immlo << 29) | (immhi << 5))
}

/// Encode the entire `.plt` section (`PLT0` + `n_plt` `PLTn` entries) for `EM_AARCH64` or `EM_X86_64`.
pub fn encode_plt_section(
    arch: Arch,
    plt_vma: u64,
    got_plt_vma: u64,
    n_plt: usize,
    dst: &mut [u8],
) -> Result<(), LinkError> {
    if n_plt == 0 {
        return Ok(());
    }
    match arch {
        Arch::AArch64 => {
            // PLT0 (32 bytes):
            //   +0x00: stp  x16, x30, [sp, #-16]!
            //   +0x04: adrp x16, Page(&got_plt[2])
            //   +0x08: ldr  x17, [x16, :lo12:(&got_plt[2])]
            //   +0x0c: add  x16, x16, :lo12:(&got_plt[2])
            //   +0x10: br   x17
            //   +0x14..+0x1c: nop x 3
            let got2 = got_plt_vma + 16;
            let adrp0 = encode_aarch64_adrp_x16(plt_vma + 4, got2)?;
            let ldr0 = 0xf940_0211 | ((((got2 & 0xfff) >> 3) as u32) << 10);
            let add0 = 0x9100_0210 | (((got2 & 0xfff) as u32) << 10);
            write_u32_le(dst, 0, 0xa9bf_7bf0);
            write_u32_le(dst, 4, adrp0);
            write_u32_le(dst, 8, ldr0);
            write_u32_le(dst, 12, add0);
            write_u32_le(dst, 16, 0xd61f_0220); // br x17
            write_u32_le(dst, 20, 0xd503_201f); // nop
            write_u32_le(dst, 24, 0xd503_201f); // nop
            write_u32_le(dst, 28, 0xd503_201f); // nop

            // PLTi (16 bytes each at `plt_vma + 32 + 16 * i`):
            //   +0x00: adrp x16, Page(&got_plt[3 + i])
            //   +0x04: ldr  x17, [x16, :lo12:(&got_plt[3 + i])]
            //   +0x08: add  x16, x16, :lo12:(&got_plt[3 + i])
            //   +0x0c: br   x17
            for i in 0..n_plt {
                let off = 32 + i * 16;
                let entry_pc = plt_vma + (off as u64);
                let slot_vma = got_plt_vma + 24 + (i as u64) * 8;
                let adrp_i = encode_aarch64_adrp_x16(entry_pc, slot_vma)?;
                let ldr_i = 0xf940_0211 | ((((slot_vma & 0xfff) >> 3) as u32) << 10);
                let add_i = 0x9100_0210 | (((slot_vma & 0xfff) as u32) << 10);
                write_u32_le(dst, off, adrp_i);
                write_u32_le(dst, off + 4, ldr_i);
                write_u32_le(dst, off + 8, add_i);
                write_u32_le(dst, off + 12, 0xd61f_0220); // br x17
            }
            Ok(())
        }
        Arch::X86_64 => {
            let check_rel32 = |target: u64, next_rip: u64| -> Result<u32, LinkError> {
                let diff = (target as i128) - (next_rip as i128);
                if diff < i32::MIN as i128 || diff > i32::MAX as i128 {
                    return Err(LinkError::RelocOverflow {
                        object: "<synthesized-plt>".to_string(),
                        section: ".plt".to_string(),
                        offset: next_rip,
                        r_type: R_X86_64_PC32,
                        detail: format!("x86_64 PLT RIP-relative overflow: {diff:#x}"),
                    });
                }
                Ok((diff as i32) as u32)
            };

            // PLT0 (16 bytes):
            //   +0x00: ff 35 disp32   pushq got_plt+8(%rip)
            //   +0x06: ff 25 disp32   jmpq  *got_plt+16(%rip)
            //   +0x0c: 0f 1f 40 00    nopl  0x0(%rax)
            dst[0] = 0xff;
            dst[1] = 0x35;
            write_u32_le(dst, 2, check_rel32(got_plt_vma + 8, plt_vma + 6)?);
            dst[6] = 0xff;
            dst[7] = 0x25;
            write_u32_le(dst, 8, check_rel32(got_plt_vma + 16, plt_vma + 12)?);
            dst[12..16].copy_from_slice(&[0x0f, 0x1f, 0x40, 0x00]);

            // PLTi (16 bytes each at `plt_vma + 16 + 16 * i`):
            //   +0x00: ff 25 disp32   jmpq  *got_plt[3 + i](%rip)
            //   +0x06: 68 imm32       pushq $i
            //   +0x0b: e9 disp32      jmpq  PLT0
            for i in 0..n_plt {
                let off = 16 + i * 16;
                let entry_vma = plt_vma + (off as u64);
                let slot_vma = got_plt_vma + 24 + (i as u64) * 8;
                dst[off] = 0xff;
                dst[off + 1] = 0x25;
                write_u32_le(dst, off + 2, check_rel32(slot_vma, entry_vma + 6)?);
                dst[off + 6] = 0x68;
                write_u32_le(dst, off + 7, i as u32);
                dst[off + 11] = 0xe9;
                write_u32_le(dst, off + 12, check_rel32(plt_vma, entry_vma + 16)?);
            }
            Ok(())
        }
    }
}

/// Size of one `.iplt` stub (`STT_GNU_IFUNC` call trampoline) on both architectures.
pub const IPLT_ENTRY_SIZE: u64 = 16;

/// VMA of `.iplt` stub `iplt_idx`.
#[inline]
pub const fn iplt_entry_vma(iplt_base_vma: u64, iplt_idx: u32) -> u64 {
    iplt_base_vma + (iplt_idx as u64) * IPLT_ENTRY_SIZE
}

/// Encode the `.iplt` section: one header-less 16-byte stub per non-preemptible
/// `STT_GNU_IFUNC` symbol, each jumping through its own `.igot.plt` slot (filled at startup
/// by an `IRELATIVE` relocation with the resolver's result).
///
/// - `EM_AARCH64`: `adrp x16, Page(slot); ldr x17, [x16, :lo12:slot]; add x16, x16, :lo12:slot; br x17`
/// - `EM_X86_64`: `jmpq *slot(%rip)` + `int3` padding
pub fn encode_iplt_section(
    arch: Arch,
    iplt_vma: u64,
    igot_vma: u64,
    n_iplt: usize,
    dst: &mut [u8],
) -> Result<(), LinkError> {
    for i in 0..n_iplt {
        let off = i * IPLT_ENTRY_SIZE as usize;
        let entry_vma = iplt_vma + off as u64;
        let slot_vma = igot_vma + (i as u64) * 8;
        match arch {
            Arch::AArch64 => {
                let adrp = encode_aarch64_adrp_x16(entry_vma, slot_vma)?;
                let ldr = 0xf940_0211 | ((((slot_vma & 0xfff) >> 3) as u32) << 10);
                let add = 0x9100_0210 | (((slot_vma & 0xfff) as u32) << 10);
                write_u32_le(dst, off, adrp);
                write_u32_le(dst, off + 4, ldr);
                write_u32_le(dst, off + 8, add);
                write_u32_le(dst, off + 12, 0xd61f_0220); // br x17
            }
            Arch::X86_64 => {
                let diff = (slot_vma as i128) - ((entry_vma + 6) as i128);
                if diff < i32::MIN as i128 || diff > i32::MAX as i128 {
                    return Err(LinkError::RelocOverflow {
                        object: "<synthesized-iplt>".to_string(),
                        section: ".iplt".to_string(),
                        offset: entry_vma,
                        r_type: R_X86_64_PC32,
                        detail: format!("x86_64 IPLT RIP-relative overflow: {diff:#x}"),
                    });
                }
                dst[off] = 0xff;
                dst[off + 1] = 0x25;
                write_u32_le(dst, off + 2, (diff as i32) as u32);
                dst[off + 6..off + 16].fill(0xcc); // int3
            }
        }
    }
    Ok(())
}

/// Encode `.got.plt` (`3 + n_plt` 8-byte slots: `[0] = _DYNAMIC`, `[1..2] = 0`, `[3+i] = lazy target`).
pub fn encode_got_plt_section(
    arch: Arch,
    plt_vma: u64,
    dynamic_vma: u64,
    n_plt: usize,
    dst: &mut [u8],
) {
    if dst.len() < 24 {
        return;
    }
    write_u64_le(dst, 0, dynamic_vma);
    write_u64_le(dst, 8, 0);
    write_u64_le(dst, 16, 0);
    for i in 0..n_plt {
        let lazy_val = match arch {
            Arch::AArch64 => plt_vma, // PLT0
            Arch::X86_64 => plt_vma + 16 + (i as u64) * 16 + 6, // `pushq $i` inside PLTi
        };
        write_u64_le(dst, 24 + i * 8, lazy_val);
    }
}

/// Encode a 16-byte AArch64 `R_AARCH64_CALL26` / `R_AARCH64_JUMP26` range-extension veneer:
/// `ADRP x16, target_page; ADD x16, x16, :lo12:target; BR x16; NOP`.
pub fn encode_aarch64_veneer(
    veneer_vma: u64,
    target_vma: u64,
    dst_16: &mut [u8],
) -> Result<(), LinkError> {
    let adrp = encode_aarch64_adrp_x16(veneer_vma, target_vma)?;
    let add = 0x9100_0210 | (((target_vma & 0xfff) as u32) << 10);
    let br_x16 = 0xd61f_0200; // br x16
    let nop = 0xd503_201f; // nop
    write_u32_le(dst_16, 0, adrp);
    write_u32_le(dst_16, 4, add);
    write_u32_le(dst_16, 8, br_x16);
    write_u32_le(dst_16, 12, nop);
    Ok(())
}
