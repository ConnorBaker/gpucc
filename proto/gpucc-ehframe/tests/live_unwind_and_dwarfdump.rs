//! Toolchain and hardware verification of the tables `gpucc-ehframe` emits.
//!
//! * `readelf --debug-dump=frames` / `frames-interp` must decode the `EM_AARCH64` and
//!   `EM_X86_64` objects without a single warning, and its row tables must match the frames the
//!   plans describe. Skipped when `readelf` is not on `PATH`.
//! * On an AArch64 host, hand-assembled functions whose only unwind information is the CIE,
//!   FDE and LSDA produced by this crate are linked with a `g++ -O2` harness and **executed**:
//!   a C++ `throw` has to unwind through them via `libgcc_s.so.1`, restoring `x19`/`x20`,
//!   `d8`/`d9`, `sp` and `x29`, running a cleanup landing pad, and entering a catch landing pad
//!   selected through the LSDA type table. The harness reserves those registers as global
//!   register variables so that its checks read the physical registers. Control objects with
//!   deliberately wrong or missing CFI must fail, which shows the checks depend on the emitted
//!   tables.
//! * GNU ld's `.eh_frame_hdr` for the linked binary must equal, byte for byte, the header this
//!   crate builds from the same `.eh_frame`.

#![forbid(unsafe_code)]
// The ELF reader's program-header and dynamic-section accessors, and the control-object modes,
// are only exercised by the live tests.
#![cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use gpucc_ehframe::cie_fde::{self, aarch64, x86_64};
use gpucc_ehframe::eh_frame_hdr::{self, EhFrameHdr};
use gpucc_ehframe::lsda::ParsedLsda;
use gpucc_ehframe::{
    Arch, CallSite, EhFrameBuilder, EhReloc, FrameUnwindPlan, GccExceptTableBuilder, Handler,
    IndirectSlot, LsdaBuilder, PrologueOffsets, SymbolRef, parse_eh_frame,
};

// ---------------------------------------------------------------------------------------------
// Minimal ELF64 relocatable-object writer
// ---------------------------------------------------------------------------------------------

const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_DYNAMIC: u32 = 6;
const SHT_GROUP: u32 = 17;
const SHF_WRITE: u64 = 0x1;
const SHF_ALLOC: u64 = 0x2;
const SHF_EXECINSTR: u64 = 0x4;
const SHF_INFO_LINK: u64 = 0x40;
const SHF_GROUP: u64 = 0x200;
const GRP_COMDAT: u32 = 1;
const STB_LOCAL: u8 = 0;
const STB_GLOBAL: u8 = 1;
const STB_WEAK: u8 = 2;
const STT_NOTYPE: u8 = 0;
const STT_OBJECT: u8 = 1;
const STT_FUNC: u8 = 2;
const STT_SECTION: u8 = 3;
const STV_DEFAULT: u8 = 0;
const STV_HIDDEN: u8 = 2;
const R_AARCH64_CALL26: u32 = 283;
const R_X86_64_PLT32: u32 = 4;
const DT_TEXTREL: u64 = 22;
const DT_FLAGS: u64 = 30;
const DF_TEXTREL: u64 = 0x4;

struct ObjSection {
    name: String,
    sh_type: u32,
    flags: u64,
    align: u64,
    data: Vec<u8>,
    relocs: Vec<EhReloc>,
    /// Signature symbol of the COMDAT group this section belongs to.
    group: Option<String>,
}

struct ObjSymbol {
    name: String,
    section: String,
    value: u64,
    size: u64,
    bind: u8,
    kind: u8,
    visibility: u8,
}

struct ObjectFile {
    arch: Arch,
    sections: Vec<ObjSection>,
    symbols: Vec<ObjSymbol>,
}

struct RawSection {
    name: String,
    sh_type: u32,
    flags: u64,
    link: u32,
    info: u32,
    align: u64,
    entsize: u64,
    data: Vec<u8>,
}

fn strtab_add(table: &mut Vec<u8>, name: &str) -> u32 {
    if name.is_empty() {
        return 0;
    }
    let offset = table.len() as u32;
    table.extend_from_slice(name.as_bytes());
    table.push(0);
    offset
}

impl ObjectFile {
    /// Serialises the object. Relocations name their symbol: a section name refers to that
    /// section's `STT_SECTION` symbol, an unknown name becomes an undefined global.
    fn write(&self) -> Vec<u8> {
        let mut groups: Vec<&str> = Vec::new();
        for section in &self.sections {
            if let Some(group) = section.group.as_deref() {
                if !groups.contains(&group) {
                    groups.push(group);
                }
            }
        }
        // Section header order: null, groups, user sections, their .rela sections, tables.
        let user_index = |index: usize| (1 + groups.len() + index) as u32;
        let with_relocs: Vec<usize> = (0..self.sections.len())
            .filter(|index| !self.sections[*index].relocs.is_empty())
            .collect();
        let rela_index = |position: usize| user_index(self.sections.len() + position);
        let symtab_index = rela_index(with_relocs.len());
        let strtab_index = symtab_index + 1;
        let shstrtab_index = symtab_index + 2;

        // Symbols: null, one section symbol per user section, locals, globals, undefined.
        let mut strtab = vec![0u8];
        let mut symtab = vec![0u8; 24];
        let mut symbol_index: HashMap<String, u32> = HashMap::new();
        let mut count = 1u32;
        let mut push_symbol =
            |name: &str, key: &str, info: u8, other: u8, shndx: u16, value: u64, size: u64| {
                let name_offset = strtab_add(&mut strtab, name);
                symtab.extend_from_slice(&name_offset.to_le_bytes());
                symtab.push(info);
                symtab.push(other);
                symtab.extend_from_slice(&shndx.to_le_bytes());
                symtab.extend_from_slice(&value.to_le_bytes());
                symtab.extend_from_slice(&size.to_le_bytes());
                symbol_index.insert(key.to_string(), count);
                count += 1;
            };
        let section_number = |name: &str| {
            let position = self
                .sections
                .iter()
                .position(|section| section.name == name)
                .unwrap_or_else(|| panic!("symbol placed in unknown section {name}"));
            user_index(position) as u16
        };
        for (index, section) in self.sections.iter().enumerate() {
            let info = (STB_LOCAL << 4) | STT_SECTION;
            push_symbol("", &section.name, info, STV_DEFAULT, user_index(index) as u16, 0, 0);
        }
        let is_local = |symbol: &&ObjSymbol| symbol.bind == STB_LOCAL;
        let locals = self.symbols.iter().filter(is_local);
        let globals = self.symbols.iter().filter(|symbol| !is_local(symbol));
        let first_global = 1 + self.sections.len() + locals.clone().count();
        for symbol in locals.chain(globals) {
            push_symbol(
                &symbol.name,
                &symbol.name,
                (symbol.bind << 4) | symbol.kind,
                symbol.visibility,
                section_number(&symbol.section),
                symbol.value,
                symbol.size,
            );
        }
        let mut undefined: Vec<&str> = Vec::new();
        for reloc in self.sections.iter().flat_map(|section| &section.relocs) {
            let known = self.symbols.iter().any(|symbol| symbol.name == reloc.symbol)
                || self.sections.iter().any(|section| section.name == reloc.symbol);
            if !known && !undefined.contains(&reloc.symbol.as_str()) {
                undefined.push(&reloc.symbol);
            }
        }
        for name in undefined {
            push_symbol(name, name, (STB_GLOBAL << 4) | STT_NOTYPE, STV_DEFAULT, 0, 0, 0);
        }

        let mut raw: Vec<RawSection> = Vec::new();
        for group in &groups {
            let mut data = GRP_COMDAT.to_le_bytes().to_vec();
            for (index, section) in self.sections.iter().enumerate() {
                if section.group.as_deref() != Some(*group) {
                    continue;
                }
                data.extend_from_slice(&user_index(index).to_le_bytes());
                if let Some(position) = with_relocs.iter().position(|with| *with == index) {
                    data.extend_from_slice(&rela_index(position).to_le_bytes());
                }
            }
            raw.push(RawSection {
                name: ".group".into(),
                sh_type: SHT_GROUP,
                flags: 0,
                link: symtab_index,
                info: symbol_index[*group],
                align: 4,
                entsize: 4,
                data,
            });
        }
        for section in &self.sections {
            let group_flag = if section.group.is_some() { SHF_GROUP } else { 0 };
            raw.push(RawSection {
                name: section.name.clone(),
                sh_type: section.sh_type,
                flags: section.flags | group_flag,
                link: 0,
                info: 0,
                align: section.align,
                entsize: 0,
                data: section.data.clone(),
            });
        }
        for index in &with_relocs {
            let section = &self.sections[*index];
            // The crate turns named relocations into exact Elf64_Rela records.
            let records = cie_fde::resolve_relocs(&section.relocs, |name| {
                symbol_index.get(name).copied()
            })
            .expect("every relocation symbol has an index");
            let group_flag = if section.group.is_some() { SHF_GROUP } else { 0 };
            raw.push(RawSection {
                name: format!(".rela{}", section.name),
                sh_type: SHT_RELA,
                flags: SHF_INFO_LINK | group_flag,
                link: symtab_index,
                info: user_index(*index),
                align: 8,
                entsize: 24,
                data: cie_fde::rela_section_bytes(&records),
            });
        }
        raw.push(RawSection {
            name: ".symtab".into(),
            sh_type: SHT_SYMTAB,
            flags: 0,
            link: strtab_index,
            info: first_global as u32,
            align: 8,
            entsize: 24,
            data: symtab,
        });
        raw.push(RawSection {
            name: ".strtab".into(),
            sh_type: SHT_STRTAB,
            flags: 0,
            link: 0,
            info: 0,
            align: 1,
            entsize: 0,
            data: strtab,
        });
        let mut shstrtab = vec![0u8];
        let mut name_offsets: Vec<u32> =
            raw.iter().map(|section| strtab_add(&mut shstrtab, &section.name)).collect();
        name_offsets.push(strtab_add(&mut shstrtab, ".shstrtab"));
        raw.push(RawSection {
            name: ".shstrtab".into(),
            sh_type: SHT_STRTAB,
            flags: 0,
            link: 0,
            info: 0,
            align: 1,
            entsize: 0,
            data: shstrtab,
        });
        assert_eq!(raw.len() as u32, shstrtab_index);

        let mut out = vec![0u8; 64];
        let mut headers = vec![0u8; 64]; // the null section header
        for (section, name_offset) in raw.iter().zip(&name_offsets) {
            out.resize(out.len().next_multiple_of(section.align.max(1) as usize), 0);
            let offset = out.len() as u64;
            out.extend_from_slice(&section.data);
            headers.extend_from_slice(&name_offset.to_le_bytes());
            headers.extend_from_slice(&section.sh_type.to_le_bytes());
            for field in [section.flags, 0, offset, section.data.len() as u64] {
                headers.extend_from_slice(&field.to_le_bytes());
            }
            headers.extend_from_slice(&section.link.to_le_bytes());
            headers.extend_from_slice(&section.info.to_le_bytes());
            headers.extend_from_slice(&section.align.to_le_bytes());
            headers.extend_from_slice(&section.entsize.to_le_bytes());
        }
        out.resize(out.len().next_multiple_of(8), 0);
        let shoff = out.len() as u64;
        out.extend_from_slice(&headers);

        out[0..8].copy_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1, 0]);
        out[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
        out[18..20].copy_from_slice(&self.arch.e_machine().to_le_bytes());
        out[20..24].copy_from_slice(&1u32.to_le_bytes());
        out[40..48].copy_from_slice(&shoff.to_le_bytes());
        out[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
        out[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
        out[60..62].copy_from_slice(&(raw.len() as u16 + 1).to_le_bytes());
        out[62..64].copy_from_slice(&(shstrtab_index as u16).to_le_bytes());
        out
    }
}

// ---------------------------------------------------------------------------------------------
// Minimal ELF64 reader for the linked binary
// ---------------------------------------------------------------------------------------------

fn le16(data: &[u8], at: usize) -> u64 {
    u64::from(u16::from_le_bytes(data[at..at + 2].try_into().unwrap()))
}

fn le32(data: &[u8], at: usize) -> u64 {
    u64::from(u32::from_le_bytes(data[at..at + 4].try_into().unwrap()))
}

fn le64(data: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(data[at..at + 8].try_into().unwrap())
}

fn c_string(data: &[u8], at: usize) -> String {
    let end = data[at..].iter().position(|byte| *byte == 0).unwrap();
    String::from_utf8_lossy(&data[at..at + end]).into_owned()
}

struct ElfSection {
    name: String,
    sh_type: u32,
    addr: u64,
    offset: usize,
    size: usize,
    link: usize,
}

struct ElfFile {
    data: Vec<u8>,
    sections: Vec<ElfSection>,
}

impl ElfFile {
    fn read(path: &Path) -> Self {
        let data = fs::read(path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        assert_eq!(&data[0..4], b"\x7fELF");
        let shoff = le64(&data, 40) as usize;
        let shnum = le16(&data, 60) as usize;
        let shstrndx = le16(&data, 62) as usize;
        let header = |index: usize| shoff + index * 64;
        let names_offset = le64(&data, header(shstrndx) + 24) as usize;
        let sections = (0..shnum)
            .map(|index| {
                let at = header(index);
                ElfSection {
                    name: c_string(&data, names_offset + le32(&data, at) as usize),
                    sh_type: le32(&data, at + 4) as u32,
                    addr: le64(&data, at + 16),
                    offset: le64(&data, at + 24) as usize,
                    size: le64(&data, at + 32) as usize,
                    link: le32(&data, at + 40) as usize,
                }
            })
            .collect();
        ElfFile { data, sections }
    }

    fn section(&self, name: &str) -> &ElfSection {
        self.sections
            .iter()
            .find(|section| section.name == name)
            .unwrap_or_else(|| panic!("no section {name}"))
    }

    fn bytes(&self, section: &ElfSection) -> &[u8] {
        &self.data[section.offset..section.offset + section.size]
    }

    /// `.symtab` as name -> (value, size).
    fn symbols(&self) -> HashMap<String, (u64, u64)> {
        let symtab = self.section(".symtab");
        let strings = self.sections[symtab.link].offset;
        self.bytes(symtab)
            .chunks_exact(24)
            .map(|entry| {
                let name = c_string(&self.data, strings + le32(entry, 0) as usize);
                (name, (le64(entry, 8), le64(entry, 16)))
            })
            .collect()
    }

    /// Program headers as (p_type, p_vaddr, p_filesz).
    fn program_headers(&self) -> Vec<(u32, u64, u64)> {
        let phoff = le64(&self.data, 32) as usize;
        let phentsize = le16(&self.data, 54) as usize;
        let phnum = le16(&self.data, 56) as usize;
        (0..phnum)
            .map(|index| {
                let at = phoff + index * phentsize;
                (le32(&self.data, at) as u32, le64(&self.data, at + 16), le64(&self.data, at + 32))
            })
            .collect()
    }

    /// `.dynamic` as (d_tag, d_val).
    fn dynamic(&self) -> Vec<(u64, u64)> {
        let dynamic = self
            .sections
            .iter()
            .find(|section| section.sh_type == SHT_DYNAMIC)
            .expect("a dynamically linked binary");
        self.bytes(dynamic)
            .chunks_exact(16)
            .map(|entry| (le64(entry, 0), le64(entry, 8)))
            .collect()
    }
}

// ---------------------------------------------------------------------------------------------
// Tools
// ---------------------------------------------------------------------------------------------

fn find_tool(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|directory| directory.join(name))
        .find(|candidate| candidate.is_file())
}

fn work_dir(name: &str) -> PathBuf {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join("gpucc-ehframe").join(name);
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(&directory).expect("create test work directory");
    directory
}

fn run(command: &mut Command) -> Output {
    for attempt in 0..200 {
        match command.output() {
            Ok(out) => return out,
            Err(e) if e.raw_os_error() == Some(26) && attempt < 199 => {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            Err(error) => panic!("failed to run {command:?}: {error}"),
        }
    }
    unreachable!()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// Collapses runs of whitespace so column layout does not matter.
fn squeeze(line: &str) -> String {
    line.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Runs `readelf <mode>` and fails on anything that indicates a decode problem. Returns the
/// dump with whitespace squeezed, or `None` when `readelf` is not installed.
fn readelf_dump(path: &Path, mode: &str) -> Option<String> {
    let Some(readelf) = find_tool("readelf") else {
        eprintln!("SKIP: readelf is not on PATH; {mode} check of {} not run", path.display());
        return None;
    };
    let output = run(Command::new(readelf).arg(mode).arg("--wide").arg(path));
    let stdout = text(&output.stdout);
    let stderr = text(&output.stderr);
    assert!(output.status.success(), "readelf {mode} failed on {}:\n{stderr}", path.display());
    assert!(
        stderr.trim().is_empty(),
        "readelf {mode} reported problems for {}:\n{stderr}",
        path.display()
    );
    let lowered = stdout.to_lowercase();
    for marker in ["warning", "error", "corrupt", "invalid", "unknown", "bad ", "???", "user defined"] {
        assert!(
            !lowered.contains(marker),
            "readelf {mode} output for {} contains `{marker}`:\n{stdout}",
            path.display()
        );
    }
    Some(stdout.lines().map(squeeze).collect::<Vec<_>>().join("\n"))
}

#[track_caller]
fn assert_lines(dump: &str, expected: &[&str]) {
    for line in expected {
        assert!(
            dump.lines().any(|candidate| candidate == *line),
            "expected line `{line}` in:\n{dump}"
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Synthesized functions
// ---------------------------------------------------------------------------------------------

/// A function assembled in this file, with the unwind description its code generator knows.
struct SynthFunction {
    name: &'static str,
    code: Vec<u8>,
    /// Relocations in the code, offsets relative to the function.
    code_relocs: Vec<EhReloc>,
    /// The frame description; `func_symbol`, `func_addend` and `lsda` are filled in at layout.
    plan: FrameUnwindPlan,
    lsda: Option<LsdaBuilder>,
    /// Refer to the function through the `.text` section symbol plus an offset, as compilers do,
    /// instead of through its own global symbol.
    via_section_symbol: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Cfi {
    /// Everything the plan describes.
    Full,
    /// Leave the callee-saved register rules out of the FDE: the unwinder then cannot restore
    /// them.
    OmitCalleeSaves,
    /// Leave out only the FP/SIMD register rules.
    OmitFprs,
    /// No `.eh_frame` at all.
    None,
}

const PERSONALITY: &str = "__gxx_personality_v0";

/// Lays the functions out in `.text` and builds every unwind section with `gpucc-ehframe`.
fn build_object(arch: Arch, functions: Vec<SynthFunction>, cfi: Cfi) -> ObjectFile {
    let mut text = Vec::new();
    let mut text_relocs = Vec::new();
    let mut symbols = Vec::new();
    let mut except_table = GccExceptTableBuilder::new();
    let mut eh_frame = EhFrameBuilder::new(arch);
    for function in functions {
        text.resize(text.len().next_multiple_of(16), 0);
        let start = text.len() as u64;
        text.extend_from_slice(&function.code);
        text_relocs.extend(function.code_relocs.iter().map(|reloc| EhReloc {
            offset: reloc.offset + start,
            ..reloc.clone()
        }));
        symbols.push(ObjSymbol {
            name: function.name.into(),
            section: ".text".into(),
            value: start,
            size: function.code.len() as u64,
            bind: STB_GLOBAL,
            kind: STT_FUNC,
            visibility: STV_DEFAULT,
        });
        let mut plan = function.plan;
        assert_eq!(plan.code_size as usize, function.code.len(), "{}", function.name);
        if function.via_section_symbol {
            plan.func_symbol = ".text".into();
            plan.func_addend = start as i64;
        } else {
            plan.func_symbol = function.name.into();
        }
        if let Some(lsda) = function.lsda {
            let offset = except_table.add(&lsda.build().expect("valid LSDA"));
            plan.personality = Some(PERSONALITY.into());
            plan.lsda = Some(SymbolRef::new(".gcc_except_table", offset as i64));
        }
        if cfi == Cfi::OmitCalleeSaves {
            plan.saved_gprs.clear();
        }
        if matches!(cfi, Cfi::OmitCalleeSaves | Cfi::OmitFprs) {
            plan.saved_fprs.clear();
        }
        eh_frame.add_function(&plan).expect("valid unwind plan");
    }
    let except_table = except_table.finish();
    // A relocatable object must not end .eh_frame with a terminator: the linker appends the
    // sections of later objects, and crtend.o supplies the final zero word.
    let eh_frame = eh_frame.finish(false);

    let mut sections = vec![ObjSection {
        name: ".text".into(),
        sh_type: SHT_PROGBITS,
        flags: SHF_ALLOC | SHF_EXECINSTR,
        align: 16,
        data: text,
        relocs: text_relocs,
        group: None,
    }];
    if cfi != Cfi::None {
        let mut slots: Vec<IndirectSlot> = eh_frame.personality_slots.clone();
        if !except_table.bytes.is_empty() {
            slots.extend(except_table.type_slots.iter().cloned());
            sections.push(ObjSection {
                name: ".gcc_except_table".into(),
                sh_type: SHT_PROGBITS,
                flags: SHF_ALLOC,
                align: gpucc_ehframe::GccExceptTable::ALIGN,
                data: except_table.bytes,
                relocs: except_table.relocs,
                group: None,
            });
        }
        for slot in slots {
            // One writable, COMDAT-deduplicated pointer per personality / typeinfo: the only
            // place an absolute address is needed.
            sections.push(ObjSection {
                name: slot.section.clone(),
                sh_type: SHT_PROGBITS,
                flags: SHF_ALLOC | SHF_WRITE,
                align: IndirectSlot::ALIGN,
                data: slot.bytes().to_vec(),
                relocs: vec![slot.reloc()],
                group: Some(slot.symbol.clone()),
            });
            symbols.push(ObjSymbol {
                name: slot.symbol.clone(),
                section: slot.section.clone(),
                value: 0,
                size: IndirectSlot::SIZE as u64,
                bind: STB_WEAK,
                kind: STT_OBJECT,
                visibility: STV_HIDDEN,
            });
        }
        sections.push(ObjSection {
            name: ".eh_frame".into(),
            sh_type: arch.eh_frame_section_type(),
            flags: SHF_ALLOC,
            align: gpucc_ehframe::EhFrameSection::ALIGN,
            data: eh_frame.bytes,
            relocs: eh_frame.relocs,
            group: None,
        });
    }
    sections.push(ObjSection {
        name: ".note.GNU-stack".into(),
        sh_type: SHT_PROGBITS,
        flags: 0,
        align: 1,
        data: Vec::new(),
        relocs: Vec::new(),
        group: None,
    });
    ObjectFile {
        arch,
        sections,
        symbols,
    }
}

/// A64 instruction encodings, limited to what the synthesized functions use.
mod a64 {
    pub const SP: u32 = 31;
    pub const FP: u32 = 29;
    pub const LR: u32 = 30;

    fn imm7(offset: i32) -> u32 {
        assert!(offset % 8 == 0 && (-512..=504).contains(&offset));
        ((offset / 8) as u32) & 0x7f
    }

    fn pair(base: u32, rt: u32, rt2: u32, rn: u32, offset: i32) -> u32 {
        base | (imm7(offset) << 15) | (rt2 << 10) | (rn << 5) | rt
    }

    /// `stp xt, xt2, [xn, #offset]!`
    pub fn stp_pre(rt: u32, rt2: u32, rn: u32, offset: i32) -> u32 {
        pair(0xa980_0000, rt, rt2, rn, offset)
    }

    /// `stp xt, xt2, [xn, #offset]`
    pub fn stp(rt: u32, rt2: u32, rn: u32, offset: i32) -> u32 {
        pair(0xa900_0000, rt, rt2, rn, offset)
    }

    /// `ldp xt, xt2, [xn, #offset]`
    pub fn ldp(rt: u32, rt2: u32, rn: u32, offset: i32) -> u32 {
        pair(0xa940_0000, rt, rt2, rn, offset)
    }

    /// `ldp xt, xt2, [xn], #offset`
    pub fn ldp_post(rt: u32, rt2: u32, rn: u32, offset: i32) -> u32 {
        pair(0xa8c0_0000, rt, rt2, rn, offset)
    }

    /// `stp dt, dt2, [xn, #offset]`
    pub fn stp_d(rt: u32, rt2: u32, rn: u32, offset: i32) -> u32 {
        pair(0x6d00_0000, rt, rt2, rn, offset)
    }

    /// `ldp dt, dt2, [xn, #offset]`
    pub fn ldp_d(rt: u32, rt2: u32, rn: u32, offset: i32) -> u32 {
        pair(0x6d40_0000, rt, rt2, rn, offset)
    }

    /// `add xd, xn, #imm` (register 31 is SP in both positions)
    pub fn add_imm(rd: u32, rn: u32, imm: u32) -> u32 {
        assert!(imm < 4096);
        0x9100_0000 | (imm << 10) | (rn << 5) | rd
    }

    /// `sub xd, xn, #imm` (register 31 is SP in both positions)
    pub fn sub_imm(rd: u32, rn: u32, imm: u32) -> u32 {
        assert!(imm < 4096);
        0xd100_0000 | (imm << 10) | (rn << 5) | rd
    }

    /// `movz xd, #imm16, lsl #(16 * hw)`
    pub fn movz(rd: u32, imm16: u32, hw: u32) -> u32 {
        assert!(imm16 < 0x1_0000 && hw < 4);
        0xd280_0000 | (hw << 21) | (imm16 << 5) | rd
    }

    /// `movk xd, #imm16, lsl #(16 * hw)`
    pub fn movk(rd: u32, imm16: u32, hw: u32) -> u32 {
        assert!(imm16 < 0x1_0000 && hw < 4);
        0xf280_0000 | (hw << 21) | (imm16 << 5) | rd
    }

    /// `movn w0, #0` (w0 = -1)
    pub const MOVN_W0_0: u32 = 0x1280_0000;

    /// `mov xd, xm`
    pub fn mov(rd: u32, rm: u32) -> u32 {
        0xaa00_03e0 | (rm << 16) | rd
    }

    /// `str xt, [xn, #offset]`
    pub fn str_x(rt: u32, rn: u32, offset: u32) -> u32 {
        assert!(offset % 8 == 0 && offset / 8 < 4096);
        0xf900_0000 | ((offset / 8) << 10) | (rn << 5) | rt
    }

    /// `ldr wt, [xn, #offset]`
    pub fn ldr_w(rt: u32, rn: u32, offset: u32) -> u32 {
        assert!(offset % 4 == 0 && offset / 4 < 4096);
        0xb940_0000 | ((offset / 4) << 10) | (rn << 5) | rt
    }

    /// `fmov dd, xn`
    pub fn fmov_d_x(rd: u32, rn: u32) -> u32 {
        0x9e67_0000 | (rn << 5) | rd
    }

    /// `cmp xn, #imm`
    pub fn cmp_imm(rn: u32, imm: u32) -> u32 {
        assert!(imm < 4096);
        0xf100_001f | (imm << 10) | (rn << 5)
    }

    /// `b.ne` to `to`, from the instruction at `from`
    pub fn b_ne(from: u32, to: u32) -> u32 {
        let words = (i64::from(to) - i64::from(from)) / 4;
        0x5400_0001 | (((words as u32) & 0x7_ffff) << 5)
    }

    /// `b` to `to`, from the instruction at `from`
    pub fn b(from: u32, to: u32) -> u32 {
        let words = (i64::from(to) - i64::from(from)) / 4;
        0x1400_0000 | ((words as u32) & 0x03ff_ffff)
    }

    /// `blr xn`
    pub fn blr(rn: u32) -> u32 {
        0xd63f_0000 | (rn << 5)
    }

    /// `bl <symbol>`; the displacement comes from an `R_AARCH64_CALL26` relocation.
    pub const BL: u32 = 0x9400_0000;
    pub const RET: u32 = 0xd65f_03c0;
    pub const NOP: u32 = 0xd503_201f;
    pub const BRK_1: u32 = 0xd420_0020;
}

/// Collects A64 instructions and the relocations of their calls.
#[derive(Default)]
struct Asm {
    words: Vec<u32>,
    relocs: Vec<EhReloc>,
}

impl Asm {
    /// Offset of the next instruction from the function start.
    fn here(&self) -> u32 {
        self.words.len() as u32 * 4
    }

    /// Appends an instruction and returns its offset.
    fn emit(&mut self, word: u32) -> u32 {
        self.words.push(word);
        self.here() - 4
    }

    /// Appends `bl symbol` and returns its offset.
    fn bl(&mut self, symbol: &str) -> u32 {
        self.relocs.push(EhReloc {
            offset: u64::from(self.here()),
            r_type: R_AARCH64_CALL26,
            symbol: symbol.into(),
            addend: 0,
        });
        self.emit(a64::BL)
    }

    fn nops(&mut self, count: usize) {
        self.words.extend(std::iter::repeat_n(a64::NOP, count));
    }

    fn patch(&mut self, offset: u32, word: u32) {
        self.words[offset as usize / 4] = word;
    }

    fn code(&self) -> Vec<u8> {
        self.words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }
}

const CLOBBER_X19: u64 = 0xdead_0019;
const CLOBBER_X20: u64 = 0xbeef_0020;

/// Loads a 32-bit constant into `xd`.
fn load_u32(asm: &mut Asm, rd: u32, value: u64) {
    asm.emit(a64::movz(rd, (value & 0xffff) as u32, 0));
    asm.emit(a64::movk(rd, ((value >> 16) & 0xffff) as u32, 1));
}

/// `int gpucc_synth_middle_frame(void (*callback)(void), long* saved_check)`
///
/// Saves `x29`, `x30`, `x19`, `x20`, overwrites `x19` and `x20`, records the overwritten values
/// in `saved_check[0..2]`, and calls `callback`. Plain `"zR"` unwinding, no personality.
fn middle_frame() -> SynthFunction {
    let mut asm = Asm::default();
    asm.emit(a64::stp_pre(a64::FP, a64::LR, a64::SP, -32));
    let frame_alloc = asm.here();
    asm.emit(a64::add_imm(a64::FP, a64::SP, 0)); // mov x29, sp
    asm.emit(a64::stp(19, 20, a64::SP, 16));
    let callee_saves = asm.here();
    load_u32(&mut asm, 19, CLOBBER_X19);
    load_u32(&mut asm, 20, CLOBBER_X20);
    asm.emit(a64::str_x(19, 1, 0));
    asm.emit(a64::str_x(20, 1, 8));
    asm.emit(a64::blr(0));
    asm.emit(a64::movz(0, 7, 0));
    asm.emit(a64::ldp(19, 20, a64::SP, 16));
    asm.emit(a64::ldp_post(a64::FP, a64::LR, a64::SP, 32));
    asm.emit(a64::RET);
    SynthFunction {
        name: "gpucc_synth_middle_frame",
        code: asm.code(),
        code_relocs: asm.relocs,
        plan: FrameUnwindPlan {
            frame_size: 32,
            fp_lr_offset: Some(-32),
            saved_gprs: vec![(aarch64::X19, -16), (aarch64::X20, -8)],
            prologue: PrologueOffsets {
                frame_alloc,
                fp_save: frame_alloc,
                fp_setup: 0,
                callee_saves,
            },
            ..FrameUnwindPlan::new(Arch::Aarch64, "", asm.words.len() as u32 * 4)
        },
        lsda: None,
        via_section_symbol: false,
    }
}

/// `int gpucc_synth_cleanup_frame(void (*callback)(void), long* state)`
///
/// The shape of `{ Guard guard(state); callback(); return 7; }`: `gpucc_cleanup_hook(state)`
/// runs on the normal path and, through a cleanup landing pad (`cs_action = 0`) followed by
/// `_Unwind_Resume`, on the exceptional path. `"zPLR"` CIE plus LSDA.
///
/// With `with_pad` unset the LSDA records the callback call without a landing pad, so the
/// cleanup code is still there but nothing tells the personality routine about it.
fn cleanup_frame(with_pad: bool) -> (SynthFunction, [u32; 3]) {
    let mut asm = Asm::default();
    asm.emit(a64::stp_pre(a64::FP, a64::LR, a64::SP, -32));
    let frame_alloc = asm.here();
    asm.emit(a64::add_imm(a64::FP, a64::SP, 0));
    asm.emit(a64::stp(19, 20, a64::SP, 16));
    let callee_saves = asm.here();
    asm.emit(a64::mov(19, 1)); // keep `state` in a callee-saved register
    load_u32(&mut asm, 20, CLOBBER_X20);
    let call = asm.emit(a64::blr(0));
    asm.emit(a64::mov(0, 19));
    asm.bl("gpucc_cleanup_hook");
    asm.emit(a64::movz(0, 7, 0));
    asm.emit(a64::ldp(19, 20, a64::SP, 16));
    asm.emit(a64::ldp_post(a64::FP, a64::LR, a64::SP, 32));
    asm.emit(a64::RET);
    // Landing pad: x0 = exception object. x19 is `state` again, restored by the unwinder.
    let landing_pad = asm.emit(a64::mov(20, 0));
    asm.emit(a64::mov(0, 19));
    asm.bl("gpucc_cleanup_hook");
    asm.emit(a64::mov(0, 20));
    let resume = asm.bl("_Unwind_Resume");
    asm.emit(a64::BRK_1);

    let mut lsda = LsdaBuilder::new(Arch::Aarch64);
    lsda.call_site(if with_pad {
        CallSite::cleanup(call, 4, landing_pad)
    } else {
        CallSite::no_landing_pad(call, 4)
    })
    .call_site(CallSite::no_landing_pad(resume, 4));
    let function = SynthFunction {
        name: "gpucc_synth_cleanup_frame",
        code: asm.code(),
        code_relocs: asm.relocs,
        plan: FrameUnwindPlan {
            frame_size: 32,
            fp_lr_offset: Some(-32),
            saved_gprs: vec![(aarch64::X19, -16), (aarch64::X20, -8)],
            prologue: PrologueOffsets {
                frame_alloc,
                fp_save: frame_alloc,
                fp_setup: 0,
                callee_saves,
            },
            ..FrameUnwindPlan::new(Arch::Aarch64, "", asm.words.len() as u32 * 4)
        },
        lsda: Some(lsda),
        via_section_symbol: true,
    };
    (function, [call, landing_pad, resume])
}

/// `int gpucc_synth_catch_frame(void (*callback)(void), long* out)`
///
/// The shape of `try { callback(); return -1; } catch (int e) { out[0] = e; return e; }`. The
/// landing pad is chosen through the LSDA action record and the `DW.ref._ZTIi` type-table entry.
fn catch_frame() -> SynthFunction {
    let mut asm = Asm::default();
    asm.emit(a64::stp_pre(a64::FP, a64::LR, a64::SP, -32));
    let frame_alloc = asm.here();
    asm.emit(a64::add_imm(a64::FP, a64::SP, 0));
    asm.emit(a64::stp(19, 20, a64::SP, 16));
    let callee_saves = asm.here();
    asm.emit(a64::mov(19, 1)); // out
    let call = asm.emit(a64::blr(0));
    asm.emit(a64::MOVN_W0_0); // nothing thrown: return -1
    let epilogue = asm.emit(a64::ldp(19, 20, a64::SP, 16));
    asm.emit(a64::ldp_post(a64::FP, a64::LR, a64::SP, 32));
    asm.emit(a64::RET);
    // Landing pad: x0 = exception object, x1 = selector (1 = the first type-table entry).
    let landing_pad = asm.emit(a64::cmp_imm(1, 1));
    let branch = asm.emit(a64::NOP); // b.ne resume, patched below
    asm.bl("__cxa_begin_catch"); // returns the address of the caught int
    asm.emit(a64::ldr_w(20, 0, 0));
    asm.emit(a64::str_x(20, 19, 0)); // out[0] = e
    asm.bl("__cxa_end_catch");
    asm.emit(a64::mov(0, 20));
    let back = asm.here();
    asm.emit(a64::b(back, epilogue));
    let resume = asm.bl("_Unwind_Resume");
    asm.emit(a64::BRK_1);
    asm.patch(branch, a64::b_ne(branch, resume));

    let mut lsda = LsdaBuilder::new(Arch::Aarch64);
    lsda.call_site(CallSite::catching(call, 4, landing_pad, vec![Handler::Catch("_ZTIi".into())]))
        .call_site(CallSite::no_landing_pad(resume, 4));
    SynthFunction {
        name: "gpucc_synth_catch_frame",
        code: asm.code(),
        code_relocs: asm.relocs,
        plan: FrameUnwindPlan {
            frame_size: 32,
            fp_lr_offset: Some(-32),
            saved_gprs: vec![(aarch64::X19, -16), (aarch64::X20, -8)],
            prologue: PrologueOffsets {
                frame_alloc,
                fp_save: frame_alloc,
                fp_setup: 0,
                callee_saves,
            },
            ..FrameUnwindPlan::new(Arch::Aarch64, "", asm.words.len() as u32 * 4)
        },
        lsda: Some(lsda),
        via_section_symbol: true,
    }
}

/// `int gpucc_synth_wide_frame(void (*callback)(void), long* saved_check)`
///
/// A prologue stretched with `nop` sleds so that its CFI needs `DW_CFA_advance_loc1`, `_loc2`
/// and `_loc4`; it saves `d8`/`d9` (`DW_CFA_offset_extended`), moves the CFA to `x29`, and then
/// drops SP by a further 256 bytes that no CFI mentions.
fn wide_frame() -> SynthFunction {
    let mut asm = Asm::default();
    asm.emit(a64::sub_imm(a64::SP, a64::SP, 64));
    let frame_alloc = asm.here();
    asm.nops(70);
    asm.emit(a64::stp(a64::FP, a64::LR, a64::SP, 0));
    let fp_save = asm.here();
    asm.nops(300);
    asm.emit(a64::add_imm(a64::FP, a64::SP, 0)); // mov x29, sp
    let fp_setup = asm.here();
    asm.nops(66_000);
    asm.emit(a64::stp(19, 20, a64::SP, 16));
    asm.emit(a64::stp_d(8, 9, a64::SP, 32));
    let callee_saves = asm.here();
    asm.emit(a64::sub_imm(a64::SP, a64::SP, 256)); // only correct to unwind if the CFA is on x29
    load_u32(&mut asm, 19, CLOBBER_X19);
    load_u32(&mut asm, 20, CLOBBER_X20);
    asm.emit(a64::fmov_d_x(8, 19));
    asm.emit(a64::fmov_d_x(9, 20));
    asm.emit(a64::str_x(19, 1, 0));
    asm.emit(a64::str_x(20, 1, 8));
    asm.emit(a64::blr(0));
    asm.emit(a64::movz(0, 7, 0));
    asm.emit(a64::add_imm(a64::SP, a64::FP, 0)); // mov sp, x29
    asm.emit(a64::ldp_d(8, 9, a64::SP, 32));
    asm.emit(a64::ldp(19, 20, a64::SP, 16));
    asm.emit(a64::ldp(a64::FP, a64::LR, a64::SP, 0));
    asm.emit(a64::add_imm(a64::SP, a64::SP, 64));
    asm.emit(a64::RET);
    SynthFunction {
        name: "gpucc_synth_wide_frame",
        code: asm.code(),
        code_relocs: asm.relocs,
        plan: FrameUnwindPlan {
            frame_size: 64,
            fp_lr_offset: Some(-64),
            cfa_on_fp: true,
            saved_gprs: vec![(aarch64::X19, -48), (aarch64::X20, -40)],
            saved_fprs: vec![(aarch64::V8, -32), (aarch64::V8 + 1, -24)],
            prologue: PrologueOffsets {
                frame_alloc,
                fp_save,
                fp_setup,
                callee_saves,
            },
            ..FrameUnwindPlan::new(Arch::Aarch64, "", asm.words.len() as u32 * 4)
        },
        lsda: None,
        via_section_symbol: true,
    }
}

fn aarch64_object(cfi: Cfi, cleanup_pad: bool) -> ObjectFile {
    let (cleanup, _) = cleanup_frame(cleanup_pad);
    build_object(
        Arch::Aarch64,
        vec![middle_frame(), cleanup, catch_frame(), wide_frame()],
        cfi,
    )
}

/// Three x86-64 functions covering a frame-pointer prologue with a wide gap, a `"zPLR"`
/// function with a cleanup pad, and a frameless `sub rsp` prologue.
fn x86_64_object() -> ObjectFile {
    let plt_call = |offset: u64, symbol: &str| EhReloc {
        offset,
        r_type: R_X86_64_PLT32,
        symbol: symbol.into(),
        addend: -4,
    };

    // push rbp; mov rbp, rsp; <300 nops>; push rbx; push r12; sub rsp, 16; call rdi;
    // add rsp, 16; pop r12; pop rbx; pop rbp; ret
    let mut framed = vec![0x55, 0x48, 0x89, 0xe5];
    framed.extend(std::iter::repeat_n(0x90, 300));
    framed.extend_from_slice(&[0x53, 0x41, 0x54]);
    let framed_saves = framed.len() as u32;
    framed.extend_from_slice(&[0x48, 0x83, 0xec, 0x10]);
    let framed_alloc = framed.len() as u32;
    framed.extend_from_slice(&[0xff, 0xd7, 0x48, 0x83, 0xc4, 0x10, 0x41, 0x5c, 0x5b, 0x5d, 0xc3]);
    let framed = SynthFunction {
        name: "x86_framed",
        plan: FrameUnwindPlan {
            frame_size: 48,
            rbp_saved: true,
            cfa_on_fp: true,
            saved_gprs: vec![(x86_64::RBX, -24), (x86_64::R12, -32)],
            prologue: PrologueOffsets {
                frame_alloc: framed_alloc,
                fp_save: 1,
                fp_setup: 4,
                callee_saves: framed_saves,
            },
            ..FrameUnwindPlan::new(Arch::X86_64, "", framed.len() as u32)
        },
        code: framed,
        code_relocs: Vec::new(),
        lsda: None,
        via_section_symbol: true,
    };

    // push rbp; mov rbp, rsp; push rbx; push rax; mov rbx, rsi; call rdi; add rsp, 8; pop rbx;
    // pop rbp; ret; nop; pad: mov rdi, rax; call _Unwind_Resume; ud2
    #[rustfmt::skip]
    let cleanup: Vec<u8> = vec![
        0x55, 0x48, 0x89, 0xe5, 0x53, 0x50, 0x48, 0x89, 0xf3,
        0xff, 0xd7,                         // 9: call rdi
        0x48, 0x83, 0xc4, 0x08, 0x5b, 0x5d, 0xc3, 0x66, 0x90,
        0x48, 0x89, 0xc7,                   // 20: landing pad
        0xe8, 0, 0, 0, 0,                   // 23: call _Unwind_Resume
        0x0f, 0x0b,
    ];
    let mut lsda = LsdaBuilder::new(Arch::X86_64);
    lsda.call_site(CallSite::cleanup(9, 2, 20))
        .call_site(CallSite::no_landing_pad(23, 5));
    let cleanup = SynthFunction {
        name: "x86_cleanup",
        plan: FrameUnwindPlan {
            frame_size: 32,
            rbp_saved: true,
            cfa_on_fp: true,
            saved_gprs: vec![(x86_64::RBX, -24)],
            prologue: PrologueOffsets {
                frame_alloc: 6,
                fp_save: 1,
                fp_setup: 4,
                callee_saves: 5,
            },
            ..FrameUnwindPlan::new(Arch::X86_64, "", cleanup.len() as u32)
        },
        code: cleanup,
        code_relocs: vec![plt_call(24, "_Unwind_Resume")],
        lsda: Some(lsda),
        via_section_symbol: true,
    };

    // sub rsp, 24; <100 nops>; mov [rsp+16], rbx; call rdi; mov rbx, [rsp+16]; add rsp, 24; ret
    let mut frameless = vec![0x48, 0x83, 0xec, 0x18];
    frameless.extend(std::iter::repeat_n(0x90, 100));
    frameless.extend_from_slice(&[0x48, 0x89, 0x5c, 0x24, 0x10]);
    let frameless_saves = frameless.len() as u32;
    frameless.extend_from_slice(&[0xff, 0xd7, 0x48, 0x8b, 0x5c, 0x24, 0x10, 0x48, 0x83, 0xc4, 0x18, 0xc3]);
    let frameless = SynthFunction {
        name: "x86_frameless",
        plan: FrameUnwindPlan {
            frame_size: 32,
            saved_gprs: vec![(x86_64::RBX, -16)],
            prologue: PrologueOffsets {
                frame_alloc: 4,
                fp_save: 0,
                fp_setup: 0,
                callee_saves: frameless_saves,
            },
            ..FrameUnwindPlan::new(Arch::X86_64, "", frameless.len() as u32)
        },
        code: frameless,
        code_relocs: Vec::new(),
        lsda: None,
        via_section_symbol: false,
    };
    build_object(Arch::X86_64, vec![framed, cleanup, frameless], Cfi::Full)
}

// ---------------------------------------------------------------------------------------------
// readelf validation (both architectures, any host)
// ---------------------------------------------------------------------------------------------

#[test]
fn readelf_decodes_aarch64_object_without_warnings() {
    let directory = work_dir("readelf-aarch64");
    let path = directory.join("synth_aarch64.o");
    fs::write(&path, aarch64_object(Cfi::Full, true).write()).unwrap();
    let Some(frames) = readelf_dump(&path, "--debug-dump=frames") else {
        return;
    };
    println!("{frames}");
    assert_lines(
        &frames,
        &[
            "Augmentation: \"zR\"",
            "Augmentation: \"zPLR\"",
            "Code alignment factor: 4",
            "Data alignment factor: -8",
            "Return address column: 30",
            "DW_CFA_def_cfa: r31 (sp) ofs 0",
            "DW_CFA_def_cfa_offset: 32",
            "DW_CFA_offset: r29 (x29) at cfa-32",
            "DW_CFA_offset: r30 (x30) at cfa-24",
            "DW_CFA_offset: r19 (x19) at cfa-16",
            "DW_CFA_offset: r20 (x20) at cfa-8",
            // The wide frame: every advance form, the CFA moved to x29, and d8/d9.
            "DW_CFA_def_cfa_offset: 64",
            "DW_CFA_def_cfa_register: r29 (x29)",
            "DW_CFA_offset_extended: r72 (v8) at cfa-32",
            "DW_CFA_offset_extended: r73 (v9) at cfa-24",
        ],
    );
    for opcode in ["DW_CFA_advance_loc1: ", "DW_CFA_advance_loc2: ", "DW_CFA_advance_loc4: "] {
        assert!(frames.contains(opcode), "no {opcode} in:\n{frames}");
    }
    assert_eq!(frames.matches(" CIE").count(), 2, "one CIE per augmentation:\n{frames}");
    assert_eq!(frames.matches(" FDE cie=").count(), 4);

    let rows = readelf_dump(&path, "--debug-dump=frames-interp").unwrap();
    println!("{rows}");
    // readelf's own evaluation of the middle frame: entry, after the stp, after the saves.
    assert_lines(
        &rows,
        &[
            "LOC CFA x19 x20 x29 ra",
            "0000000000000000 sp+0 u u u u",
            "0000000000000004 sp+32 u u c-32 c-24",
            "000000000000000c sp+32 c-16 c-8 c-32 c-24",
        ],
    );

    let relocs = readelf_dump(&path, "--relocs").unwrap();
    println!("{relocs}");
    let section = |name: &str| {
        let start = relocs
            .find(&format!("Relocation section '{name}'"))
            .unwrap_or_else(|| panic!("no {name} in:\n{relocs}"));
        let rest = &relocs[start..];
        let end = rest[1..].find("Relocation section").map_or(rest.len(), |end| end + 1);
        rest[..end].to_string()
    };
    // .eh_frame holds only 32-bit PC-relative relocations; the absolute ones live in the
    // writable DW.ref slots.
    let eh_frame = section(".rela.eh_frame");
    assert_eq!(eh_frame.matches("R_AARCH64_PREL32").count(), 7, "{eh_frame}");
    assert_eq!(eh_frame.matches("R_AARCH64_").count(), 7, "{eh_frame}");
    assert!(eh_frame.contains("DW.ref.__gxx_personality_v0 + 0"));
    assert!(eh_frame.contains("gpucc_synth_middle_frame + 0"));
    assert!(eh_frame.contains(".gcc_except_table + "));
    let except_table = section(".rela.gcc_except_table");
    assert_eq!(except_table.matches("R_AARCH64_").count(), 1);
    assert!(except_table.contains("R_AARCH64_PREL32") && except_table.contains("DW.ref._ZTIi + 0"));
    for slot in ["DW.ref.__gxx_personality_v0", "DW.ref._ZTIi"] {
        let slot_relocs = section(&format!(".rela.data.rel.local.{slot}"));
        assert!(slot_relocs.contains("R_AARCH64_ABS64"), "{slot_relocs}");
    }
}

#[test]
fn readelf_decodes_x86_64_object_without_warnings() {
    let directory = work_dir("readelf-x86_64");
    let path = directory.join("synth_x86_64.o");
    let object = x86_64_object();
    fs::write(&path, object.write()).unwrap();
    let Some(frames) = readelf_dump(&path, "--debug-dump=frames") else {
        return;
    };
    println!("{frames}");
    assert_lines(
        &frames,
        &[
            "Augmentation: \"zR\"",
            "Augmentation: \"zPLR\"",
            "Code alignment factor: 1",
            "Data alignment factor: -8",
            "Return address column: 16",
            "DW_CFA_def_cfa: r7 (rsp) ofs 8",
            "DW_CFA_offset: r16 (rip) at cfa-8",
            "DW_CFA_def_cfa_offset: 16",
            "DW_CFA_offset: r6 (rbp) at cfa-16",
            "DW_CFA_def_cfa_register: r6 (rbp)",
            "DW_CFA_offset: r3 (rbx) at cfa-24",
            "DW_CFA_offset: r12 (r12) at cfa-32",
            "DW_CFA_def_cfa_offset: 32",
            "DW_CFA_offset: r3 (rbx) at cfa-16",
        ],
    );
    // 300 nops in the framed prologue, 100 in the frameless one.
    assert!(frames.contains("DW_CFA_advance_loc2: 303 to "), "{frames}");
    assert!(frames.contains("DW_CFA_advance_loc1: 105 to "), "{frames}");
    assert_eq!(frames.matches(" CIE").count(), 2);
    assert_eq!(frames.matches(" FDE cie=").count(), 3);

    let rows = readelf_dump(&path, "--debug-dump=frames-interp").unwrap();
    println!("{rows}");
    assert_lines(
        &rows,
        &[
            // x86_framed at .text + 0
            "LOC CFA rbx rbp r12 ra",
            "0000000000000000 rsp+8 u u u c-8",
            "0000000000000001 rsp+16 u c-16 u c-8",
            "0000000000000004 rbp+16 u c-16 u c-8",
            "0000000000000133 rbp+16 c-24 c-16 c-32 c-8",
        ],
    );

    let relocs = readelf_dump(&path, "--relocs").unwrap();
    println!("{relocs}");
    let eh_frame_start = relocs.find("Relocation section '.rela.eh_frame'").unwrap();
    let eh_frame = &relocs[eh_frame_start..];
    assert_eq!(eh_frame.matches("R_X86_64_PC32").count(), 5, "{eh_frame}");
    assert_eq!(eh_frame.matches("R_X86_64_").count(), 5, "{eh_frame}");
    assert!(relocs.contains("R_X86_64_64") && relocs.contains("__gxx_personality_v0 + 0"));

    // "Link" the object with this crate: resolve the Elf64_Rela records read back from the file
    // against a made-up layout, drop one function as garbage-collected, and check the result.
    let elf = ElfFile::read(&path);
    let symbols = elf.symbols();
    let text_vma = 0x40_1000u64;
    let table_vma = 0x40_3000u64;
    let rela = elf.section(".rela.eh_frame");
    let symtab = elf.section(".symtab");
    let section_addresses: HashMap<&str, u64> =
        [(".text", text_vma), (".gcc_except_table", table_vma)].into();
    let dead = symbols["x86_frameless"].0;
    let relocs: Vec<eh_frame_hdr::EhInputReloc> = elf
        .bytes(rela)
        .chunks_exact(24)
        .map(|record| {
            let info = le64(record, 8);
            let addend = le64(record, 16);
            let symbol = &elf.bytes(symtab)[(info >> 32) as usize * 24..][..24];
            let name = c_string(&elf.data, elf.sections[symtab.link].offset + le32(symbol, 0) as usize);
            let shndx = le16(symbol, 6) as usize;
            let value = le64(symbol, 8);
            let target = if name == "x86_frameless" {
                eh_frame_hdr::RelocTarget::GcDiscarded
            } else if name.starts_with("DW.ref.") {
                eh_frame_hdr::RelocTarget::Address(0x40_4000)
            } else {
                let base = section_addresses[elf.sections[shndx].name.as_str()];
                eh_frame_hdr::RelocTarget::Address(base.wrapping_add(value).wrapping_add(addend))
            };
            eh_frame_hdr::EhInputReloc {
                offset: le64(record, 0),
                kind: eh_frame_hdr::EhRelocKind::from_elf(Arch::X86_64, info as u32).unwrap(),
                target,
            }
        })
        .collect();
    let eh_frame_bytes = elf.bytes(elf.section(".eh_frame"));
    let inputs = [eh_frame_hdr::EhFrameInput { data: eh_frame_bytes, relocs: &relocs }];
    let eh_frame_vma = 0x40_2000u64;
    let linked = eh_frame_hdr::link_eh_frames(&inputs, eh_frame_vma, 0, true).unwrap();
    assert_eq!((linked.stats.output_fdes, linked.stats.dropped_gc), (2, 1));
    let parsed = parse_eh_frame(&linked.bytes, eh_frame_vma, 0).unwrap();
    let framed = symbols["x86_framed"];
    let cleanup = symbols["x86_cleanup"];
    assert_eq!(
        parsed.fdes.iter().map(|fde| (fde.initial_pc, fde.pc_range)).collect::<Vec<_>>(),
        [(text_vma + framed.0, framed.1), (text_vma + cleanup.0, cleanup.1)]
    );
    assert!(parsed.fdes.iter().all(|fde| fde.initial_pc != text_vma + dead));
    let lsda_vma = parsed.fdes[1].lsda.expect("x86_cleanup has an LSDA");
    assert_eq!(lsda_vma, table_vma);
    let hdr_vma = 0x40_1f00u64;
    let hdr = EhFrameHdr::parse(&linked.eh_frame_hdr(hdr_vma).unwrap(), hdr_vma).unwrap();
    assert_eq!(hdr.eh_frame_vma, eh_frame_vma);
    assert_eq!(hdr.lookup(text_vma + cleanup.0 + 9), Some(eh_frame_vma + parsed.fdes[1].offset as u64));
    // The LSDA the FDE points at decodes to the cleanup pad for the call at offset 9.
    let lsda_bytes = elf.bytes(elf.section(".gcc_except_table"));
    let lsda = ParsedLsda::parse(lsda_bytes).unwrap();
    let site = lsda.find_call_site(9 + 2 - 1).expect("return address - 1 is covered");
    assert_eq!((site.landing_pad, site.action), (20, 0));
    assert!(object.sections.iter().any(|s| s.sh_type == cie_fde::SHT_X86_64_UNWIND));
}

// ---------------------------------------------------------------------------------------------
// Live AArch64 execution
// ---------------------------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
mod live {
    use super::*;
    use gpucc_ehframe::eh_frame_hdr::PT_GNU_EH_FRAME;
    use std::os::unix::process::ExitStatusExt;
    use std::sync::OnceLock;

    const HARNESS: &str = r#"// Harness for the gpucc-ehframe live unwinding tests; see tests/live_unwind_and_dwarfdump.rs.
#include <cstdio>
#include <cstring>
#include <exception>

extern "C" {
int gpucc_synth_middle_frame(void (*callback)(void), long* saved_check);
int gpucc_synth_cleanup_frame(void (*callback)(void), long* state);
int gpucc_synth_catch_frame(void (*callback)(void), long* out);
int gpucc_synth_wide_frame(void (*callback)(void), long* saved_check);
void gpucc_cleanup_hook(long* state) noexcept;
}

// x19, x20, d8 and d9 are global register variables: the compiler never allocates them in this
// translation unit, so a read below is a read of the physical register, holding exactly what
// the unwinder put there. (A *local* `register ... asm("x19")` variable does not give that: the
// compiler is free to keep its value anywhere between inline-asm statements.)
register long reg_x19 asm("x19");
register long reg_x20 asm("x20");

// Read through volatile so the compiler cannot fold the comparisons below.
static volatile long g_sentinel19 = 0x1919191919191919L;
static volatile long g_sentinel20 = 0x2020202020202020L;
static long g_sequence = 0;

__attribute__((noinline)) static void throw_42() { throw 42; }

void gpucc_cleanup_hook(long* state) noexcept {
    state[0] += 1;            // how often the cleanup ran
    state[1] = ++g_sequence;  // when it ran
}

#define READ_SP(var) asm volatile("mov %0, sp" : "=r"(var))
#define CHECK(cond, code, ...)                 \
    do {                                       \
        if (!(cond)) {                         \
            std::printf("FAIL[%d]: ", code);   \
            std::printf(__VA_ARGS__);          \
            std::printf("\n");                 \
            return code;                       \
        }                                      \
    } while (0)

// throw_42 -> gpucc_synth_middle_frame -> here. The synthesized frame overwrote x19 and x20;
// only its FDE says where their old values are.
__attribute__((noinline)) static int unwind_through_middle_frame(bool report) {
    long check[2] = {0, 0};
    unsigned long sp_before = 0, sp_in_handler = 0;
    void* fp_before = __builtin_frame_address(0);
    void* fp_in_handler = nullptr;
    long got19 = 0, got20 = 0;
    int caught = 0;
    READ_SP(sp_before);
    reg_x19 = g_sentinel19;
    reg_x20 = g_sentinel20;
    try {
        int returned = gpucc_synth_middle_frame(throw_42, check);
        CHECK(false, 10, "the middle frame returned %d instead of unwinding", returned);
    } catch (int e) {
        got19 = reg_x19;
        got20 = reg_x20;
        READ_SP(sp_in_handler);
        fp_in_handler = __builtin_frame_address(0);
        caught = e;
    }
    CHECK(caught == 42, 11, "caught %d, expected 42", caught);
    CHECK(check[0] == 0xdead0019L && check[1] == 0xbeef0020L, 16,
          "the middle frame did not overwrite x19/x20 before calling back (%#lx, %#lx)", check[0], check[1]);
    CHECK(got19 == g_sentinel19, 12, "x19 = %#lx after unwinding, expected %#lx", got19, g_sentinel19);
    CHECK(got20 == g_sentinel20, 13, "x20 = %#lx after unwinding, expected %#lx", got20, g_sentinel20);
    CHECK(sp_in_handler == sp_before, 14, "sp = %#lx in the handler, expected %#lx", sp_in_handler, sp_before);
    CHECK(fp_in_handler == fp_before, 15, "x29 = %p in the handler, expected %p", fp_in_handler, fp_before);
    if (report) {
        std::printf("caught e=%d; middle frame had x19=%#lx x20=%#lx; restored x19=%#lx x20=%#lx sp=%#lx x29=%p\n",
                    caught, check[0], check[1], got19, got20, sp_in_handler, fp_in_handler);
    }
    return 0;
}

#ifndef GPUCC_ONLY_MIDDLE
register double reg_d8 asm("d8");
register double reg_d9 asm("d9");
static volatile double g_sentinel8 = 8.125;
static volatile double g_sentinel9 = 9.25;

__attribute__((noinline)) static void throw_double() { throw 2.5; }
__attribute__((noinline)) static void no_throw() {}

__attribute__((noinline)) static int cleanup_landing_pad() {
    long state[2] = {0, 0};
    unsigned long sp_before = 0, sp_in_handler = 0;
    long got19 = 0, got20 = 0;
    READ_SP(sp_before);

    // Nothing thrown: the cleanup runs once on the normal path.
    g_sequence = 0;
    int returned = gpucc_synth_cleanup_frame(no_throw, state);
    CHECK(returned == 7 && state[0] == 1, 20, "normal path: returned %d, cleanup ran %ld times", returned, state[0]);

    // Thrown: the landing pad runs the cleanup, _Unwind_Resume carries on to this handler.
    state[0] = state[1] = 0;
    g_sequence = 0;
    long handler_sequence = 0;
    int caught = 0;
    reg_x19 = g_sentinel19;
    reg_x20 = g_sentinel20;
    try {
        returned = gpucc_synth_cleanup_frame(throw_42, state);
        CHECK(false, 21, "the cleanup frame returned %d instead of unwinding", returned);
    } catch (int e) {
        got19 = reg_x19;
        got20 = reg_x20;
        READ_SP(sp_in_handler);
        handler_sequence = ++g_sequence;
        caught = e;
    }
    CHECK(caught == 42, 22, "caught %d, expected 42", caught);
    CHECK(state[0] == 1, 23, "the cleanup ran %ld times, expected once", state[0]);
    CHECK(state[1] == 1 && handler_sequence == 2, 24,
          "cleanup ran at step %ld and the handler at step %ld; expected 1 then 2", state[1], handler_sequence);
    CHECK(got19 == g_sentinel19, 25, "x19 = %#lx after unwinding, expected %#lx", got19, g_sentinel19);
    CHECK(got20 == g_sentinel20, 26, "x20 = %#lx after unwinding, expected %#lx", got20, g_sentinel20);
    CHECK(sp_in_handler == sp_before, 27, "sp = %#lx in the handler, expected %#lx", sp_in_handler, sp_before);
    std::printf("caught e=%d; cleanup ran %ld time(s) at step %ld, handler at step %ld; x19=%#lx x20=%#lx\n",
                caught, state[0], state[1], handler_sequence, got19, got20);
    return 0;
}

__attribute__((noinline)) static int catch_landing_pad() {
    long out[1] = {0};
    long got19 = 0, got20 = 0;

    // Nothing thrown.
    int returned = gpucc_synth_catch_frame(no_throw, out);
    CHECK(returned == -1 && out[0] == 0, 30, "normal path: returned %d, out=%ld", returned, out[0]);

    // An int is caught inside the synthesized frame and never reaches this one. The frame
    // returns normally afterwards, so its epilogue has to have restored x19 and x20.
    reg_x19 = g_sentinel19;
    reg_x20 = g_sentinel20;
    try {
        returned = gpucc_synth_catch_frame(throw_42, out);
    } catch (...) {
        CHECK(false, 31, "the int escaped the synthesized catch frame");
    }
    CHECK(returned == 42 && out[0] == 42, 32, "the catch frame returned %d, out=%ld; expected 42", returned, out[0]);
    CHECK(std::uncaught_exceptions() == 0, 33, "an exception is still active");
    CHECK(reg_x19 == g_sentinel19 && reg_x20 == g_sentinel20, 38,
          "x19/x20 = %#lx/%#lx after the catch frame returned", reg_x19, reg_x20);
    int caught_inside = returned;

    // A double matches no clause in the synthesized frame and passes through it.
    out[0] = 0;
    double caught = 0;
    try {
        returned = gpucc_synth_catch_frame(throw_double, out);
        CHECK(false, 34, "the catch frame swallowed a double (returned %d)", returned);
    } catch (double d) {
        got19 = reg_x19;
        got20 = reg_x20;
        caught = d;
    }
    CHECK(caught == 2.5 && out[0] == 0, 35, "caught %f with out=%ld; expected 2.5 and 0", caught, out[0]);
    CHECK(got19 == g_sentinel19, 36, "x19 = %#lx after unwinding, expected %#lx", got19, g_sentinel19);
    CHECK(got20 == g_sentinel20, 37, "x20 = %#lx after unwinding, expected %#lx", got20, g_sentinel20);
    std::printf("int caught in the synthesized frame (returned %d); double passed through (caught %.1f); x19=%#lx x20=%#lx\n",
                caught_inside, caught, got19, got20);
    return 0;
}

__attribute__((noinline)) static int wide_frame() {
    long check[2] = {0, 0};
    unsigned long sp_before = 0, sp_in_handler = 0;
    long got19 = 0, got20 = 0;
    double got8 = 0, got9 = 0;
    READ_SP(sp_before);

    reg_x19 = g_sentinel19;
    reg_x20 = g_sentinel20;
    reg_d8 = g_sentinel8;
    reg_d9 = g_sentinel9;
    int returned = gpucc_synth_wide_frame(no_throw, check);
    CHECK(returned == 7, 40, "normal path returned %d", returned);
    CHECK(reg_x19 == g_sentinel19 && reg_x20 == g_sentinel20 && reg_d8 == g_sentinel8 && reg_d9 == g_sentinel9, 41,
          "the epilogue did not restore the callee-saved registers");

    check[0] = check[1] = 0;
    int caught = 0;
    try {
        returned = gpucc_synth_wide_frame(throw_42, check);
        CHECK(false, 42, "the wide frame returned %d instead of unwinding", returned);
    } catch (int e) {
        got19 = reg_x19;
        got20 = reg_x20;
        got8 = reg_d8;
        got9 = reg_d9;
        READ_SP(sp_in_handler);
        caught = e;
    }
    CHECK(caught == 42, 43, "caught %d, expected 42", caught);
    CHECK(check[0] == 0xdead0019L && check[1] == 0xbeef0020L, 44, "the wide frame did not overwrite x19/x20");
    CHECK(got19 == g_sentinel19, 45, "x19 = %#lx after unwinding, expected %#lx", got19, g_sentinel19);
    CHECK(got20 == g_sentinel20, 46, "x20 = %#lx after unwinding, expected %#lx", got20, g_sentinel20);
    CHECK(got8 == g_sentinel8, 47, "d8 = %f after unwinding, expected %f", got8, g_sentinel8);
    CHECK(got9 == g_sentinel9, 48, "d9 = %f after unwinding, expected %f", got9, g_sentinel9);
    CHECK(sp_in_handler == sp_before, 49, "sp = %#lx in the handler, expected %#lx", sp_in_handler, sp_before);
    std::printf("caught e=%d; restored x19=%#lx x20=%#lx d8=%.3f d9=%.3f sp=%#lx\n",
                caught, got19, got20, got8, got9, sp_in_handler);
    return 0;
}
#endif

static int run_scenario(const char* scenario) {
    if (!std::strcmp(scenario, "middle")) {
        // Repeat: a wrong CFA would walk the stack off somewhere within a thousand throws.
        for (int i = 0; i < 1000; i++) {
            int code = unwind_through_middle_frame(i == 0);
            if (code != 0) return code;
        }
        std::printf("PASS middle: 1000 throws unwound through gpucc_synth_middle_frame\n");
        return 0;
    }
#ifndef GPUCC_ONLY_MIDDLE
    int code = 2;
    if (!std::strcmp(scenario, "cleanup")) code = cleanup_landing_pad();
    else if (!std::strcmp(scenario, "catch")) code = catch_landing_pad();
    else if (!std::strcmp(scenario, "wide")) code = wide_frame();
    else std::printf("unknown scenario '%s'\n", scenario);
    if (code == 0) std::printf("PASS %s\n", scenario);
    return code;
#else
    std::printf("unknown scenario '%s'\n", scenario);
    return 2;
#endif
}

int main(int argc, char** argv) {
    // The reserved registers are callee-saved for main's caller too, and nothing saves a global
    // register variable automatically.
    const long entry_x19 = reg_x19, entry_x20 = reg_x20;
#ifndef GPUCC_ONLY_MIDDLE
    const double entry_d8 = reg_d8, entry_d9 = reg_d9;
#endif
    int code = run_scenario(argc > 1 ? argv[1] : "");
    reg_x19 = entry_x19;
    reg_x20 = entry_x20;
#ifndef GPUCC_ONLY_MIDDLE
    reg_d8 = entry_d8;
    reg_d9 = entry_d9;
#endif
    return code;
}
"#;

    fn require(tool: &str) -> PathBuf {
        find_tool(tool).unwrap_or_else(|| {
            panic!("{tool} is required for the live AArch64 unwinding tests but is not on PATH")
        })
    }

    /// Compiles the harness with `g++ -O2` and links it with `object`.
    fn link_harness(directory: &Path, object: &ObjectFile, only_middle: bool) -> PathBuf {
        let gxx = require("g++");
        let source = directory.join("harness.cpp");
        let harness_object = directory.join("harness.o");
        let synth_object = directory.join("synth.o");
        let binary = directory.join("unwind_test");
        fs::write(&source, HARNESS).unwrap();
        fs::write(&synth_object, object.write()).unwrap();

        let mut compile = Command::new(&gxx);
        compile.args(["-O2", "-std=gnu++17", "-fPIE", "-Wall", "-Wextra", "-Werror", "-Wno-register"]);
        if only_middle {
            compile.arg("-DGPUCC_ONLY_MIDDLE");
        }
        let output = run(compile.arg("-c").arg(&source).arg("-o").arg(&harness_object));
        assert!(
            output.status.success() && output.stderr.is_empty(),
            "g++ -c failed:\n{}",
            text(&output.stderr)
        );
        // -z text makes the link fail if any read-only section, .eh_frame and .gcc_except_table
        // included, would need a dynamic relocation.
        let output = run(Command::new(&gxx)
            .arg("-pie")
            .arg(&harness_object)
            .arg(&synth_object)
            .args(["-Wl,-z,text", "-Wl,--eh-frame-hdr", "-Wl,--fatal-warnings"])
            .arg("-o")
            .arg(&binary));
        assert!(
            output.status.success() && output.stderr.is_empty(),
            "link failed:\n{}{}",
            text(&output.stdout),
            text(&output.stderr)
        );
        binary
    }

    /// The fully described object linked with the harness; built once for every test, or `None`
    /// when `g++` is absent from `PATH` (e.g. pure-sandbox simulation with only `cargo`+`rustc`).
    fn linked_binary() -> Option<&'static Path> {
        static BINARY: OnceLock<Option<PathBuf>> = OnceLock::new();
        BINARY
            .get_or_init(|| {
                if find_tool("g++").is_none() {
                    eprintln!("[SKIP] gpucc-ehframe live AArch64 unwinding: `g++` is not on $PATH");
                    return None;
                }
                Some(link_harness(
                    &work_dir("live-aarch64"),
                    &aarch64_object(Cfi::Full, true),
                    false,
                ))
            })
            .as_deref()
    }

    fn run_scenario(binary: &Path, scenario: &str) -> Output {
        let output = run(Command::new(binary).arg(scenario));
        println!(
            "[{} {scenario}] {:?}\n{}{}",
            binary.display(),
            output.status,
            text(&output.stdout),
            text(&output.stderr)
        );
        output
    }

    #[track_caller]
    fn assert_passes(scenario: &str) -> Option<String> {
        let binary = linked_binary()?;
        let output = run_scenario(binary, scenario);
        let stdout = text(&output.stdout);
        assert_eq!(output.status.code(), Some(0), "scenario {scenario} failed:\n{stdout}");
        assert!(stdout.contains(&format!("PASS {scenario}")), "{stdout}");
        Some(stdout)
    }

    #[test]
    fn live_throw_unwinds_through_synth_middle_frame() {
        let Some(stdout) = assert_passes("middle") else {
            return;
        };
        assert!(stdout.contains("caught e=42"), "{stdout}");
        assert!(stdout.contains("middle frame had x19=0xdead0019 x20=0xbeef0020"), "{stdout}");
        assert!(
            stdout.contains("restored x19=0x1919191919191919 x20=0x2020202020202020"),
            "{stdout}"
        );
    }

    #[test]
    fn live_cleanup_landing_pad_runs_before_the_handler() {
        let Some(stdout) = assert_passes("cleanup") else {
            return;
        };
        assert!(
            stdout.contains("cleanup ran 1 time(s) at step 1, handler at step 2"),
            "{stdout}"
        );
    }

    #[test]
    fn live_catch_landing_pad_is_selected_by_the_type_table() {
        let Some(stdout) = assert_passes("catch") else {
            return;
        };
        assert!(stdout.contains("double passed through (caught 2.5)"), "{stdout}");
    }

    #[test]
    fn live_wide_prologue_restores_fp_registers_through_fp_based_cfa() {
        let Some(stdout) = assert_passes("wide") else {
            return;
        };
        assert!(stdout.contains("d8=8.125 d9=9.250"), "{stdout}");
    }

    /// The unwinder is the shared libgcc one, not something linked statically.
    #[test]
    fn live_binary_unwinds_with_libgcc_s() {
        let Some(bin) = linked_binary() else {
            return;
        };
        let output = run(Command::new(bin).env("LD_TRACE_LOADED_OBJECTS", "1"));
        let loaded = text(&output.stdout);
        println!("{loaded}");
        assert!(loaded.contains("libgcc_s.so.1"), "libgcc_s.so.1 is not loaded:\n{loaded}");
        assert!(loaded.contains("libstdc++.so.6"), "{loaded}");
    }

    /// The same code with deliberately incomplete tables must fail, each in its own way:
    ///
    /// * no `x19`/`x20` rules: the handler sees the values the synthesized frame left there;
    /// * no FDE at all: the throw cannot get past the synthesized frame (`std::terminate`);
    /// * no `d8`/`d9` rules: the handler sees the wrong `d8`;
    /// * no landing pad in the LSDA: the cleanup never runs.
    ///
    /// This is what shows the passing runs depend on the emitted CFI and LSDA.
    #[test]
    fn live_control_objects_with_wrong_or_missing_tables_fail() {
        if find_tool("g++").is_none() {
            eprintln!("[SKIP] live_control_objects_with_wrong_or_missing_tables_fail: `g++` is not on $PATH");
            return;
        }
        let control = |name: &str, cfi: Cfi| {
            let object = build_object(Arch::Aarch64, vec![middle_frame()], cfi);
            let binary = link_harness(&work_dir(name), &object, true);
            run_scenario(&binary, "middle")
        };
        // Sanity: the single-function object with full CFI passes in this configuration too.
        let full = control("control-full-cfi", Cfi::Full);
        assert_eq!(full.status.code(), Some(0), "{}", text(&full.stdout));

        let omitted = control("control-no-callee-saves", Cfi::OmitCalleeSaves);
        let stdout = text(&omitted.stdout);
        assert_eq!(omitted.status.code(), Some(12), "expected the x19 check to fail:\n{stdout}");
        assert!(stdout.contains("FAIL[12]: x19 = 0xdead0019 after unwinding"), "{stdout}");

        let missing = control("control-no-eh-frame", Cfi::None);
        assert_eq!(
            missing.status.signal(),
            Some(6),
            "expected std::terminate (SIGABRT) without an FDE, got {:?}\n{}",
            missing.status,
            text(&missing.stderr)
        );
        assert!(text(&missing.stderr).contains("terminate called"), "{}", text(&missing.stderr));

        let full_harness = |name: &str, object: ObjectFile, scenario: &str| {
            let binary = link_harness(&work_dir(name), &object, false);
            run_scenario(&binary, scenario)
        };
        let no_fprs = full_harness("control-no-fprs", aarch64_object(Cfi::OmitFprs, true), "wide");
        let stdout = text(&no_fprs.stdout);
        assert_eq!(no_fprs.status.code(), Some(47), "expected the d8 check to fail:\n{stdout}");
        assert!(stdout.contains("FAIL[47]: d8 = "), "{stdout}");

        let no_pad = full_harness("control-no-pad", aarch64_object(Cfi::Full, false), "cleanup");
        let stdout = text(&no_pad.stdout);
        assert_eq!(no_pad.status.code(), Some(23), "expected the cleanup count to fail:\n{stdout}");
        assert!(stdout.contains("FAIL[23]: the cleanup ran 0 times"), "{stdout}");
    }

    /// The linked image: our FDEs are in `.eh_frame`, reachable through `PT_GNU_EH_FRAME`, the
    /// image has no text relocations, and GNU ld's `.eh_frame_hdr` is exactly what this crate
    /// builds from the same section.
    #[test]
    fn live_binary_eh_frame_hdr_matches_this_crate_byte_for_byte() {
        let Some(binary) = linked_binary() else {
            return;
        };
        let elf = ElfFile::read(binary);
        let symbols = elf.symbols();
        let eh_frame = elf.section(".eh_frame");
        let hdr = elf.section(".eh_frame_hdr");

        let dynamic = elf.dynamic();
        assert!(dynamic.iter().all(|(tag, _)| *tag != DT_TEXTREL), "DT_TEXTREL present");
        for (tag, value) in &dynamic {
            assert!(*tag != DT_FLAGS || value & DF_TEXTREL == 0, "DF_TEXTREL set");
        }
        let gnu_eh_frame: Vec<_> = elf
            .program_headers()
            .into_iter()
            .filter(|(p_type, _, _)| *p_type == PT_GNU_EH_FRAME)
            .collect();
        assert_eq!(gnu_eh_frame, [(PT_GNU_EH_FRAME, hdr.addr, hdr.size as u64)]);

        let parsed = parse_eh_frame(elf.bytes(eh_frame), eh_frame.addr, 0).unwrap();
        assert!(parsed.terminator.is_some(), "crtend.o terminates the section");
        let view = EhFrameHdr::parse(elf.bytes(hdr), hdr.addr).unwrap();
        assert_eq!(view.eh_frame_vma, eh_frame.addr);
        let except_table = elf.section(".gcc_except_table");
        let (cleanup, [call, landing_pad, resume]) = cleanup_frame(true);
        for (name, code_size, augmentation) in [
            ("gpucc_synth_middle_frame", middle_frame().code.len(), "zR"),
            ("gpucc_synth_cleanup_frame", cleanup.code.len(), "zPLR"),
            ("gpucc_synth_catch_frame", catch_frame().code.len(), "zPLR"),
            ("gpucc_synth_wide_frame", wide_frame().code.len(), "zR"),
        ] {
            let (address, size) = symbols[name];
            assert_eq!(size as usize, code_size);
            let fde = parsed
                .fdes
                .iter()
                .find(|fde| fde.initial_pc == address)
                .unwrap_or_else(|| panic!("no FDE for {name} at {address:#x}"));
            assert_eq!(fde.pc_range, size, "{name}");
            assert_eq!(parsed.cies[fde.cie_index].augmentation, augmentation, "{name}");
            // The run-time lookup: binary search, from any address inside the function.
            let fde_vma = eh_frame.addr + fde.offset as u64;
            assert_eq!(view.lookup(address), Some(fde_vma), "{name}");
            assert_eq!(view.lookup(address + size - 1), Some(fde_vma), "{name}");
            if augmentation == "zPLR" {
                let lsda = fde.lsda.expect("LSDA pointer");
                let in_table = except_table.addr..except_table.addr + except_table.size as u64;
                assert!(in_table.contains(&lsda), "{name}: LSDA {lsda:#x} outside {in_table:#x?}");
                let (_, personality, _) = parsed.cies[fde.cie_index].personality.unwrap();
                assert!(personality.indirect);
                assert_eq!(personality.value, symbols["DW.ref.__gxx_personality_v0"].0);
            }
            println!("{name}: pc={address:#x}..{:#x} fde={fde_vma:#x} cie=\"{augmentation}\"", address + size);
        }
        // The cleanup frame's LSDA, as relocated by ld, still decodes to what was built.
        let (address, _) = symbols["gpucc_synth_cleanup_frame"];
        let fde = parsed.fdes.iter().find(|fde| fde.initial_pc == address).unwrap();
        let lsda_offset = (fde.lsda.unwrap() - except_table.addr) as usize;
        let lsda = ParsedLsda::parse(&elf.bytes(except_table)[lsda_offset..]).unwrap();
        let site = lsda.find_call_site(u64::from(call) + 3).expect("the callback call is covered");
        assert_eq!((site.landing_pad, site.action), (u64::from(landing_pad), 0));
        let site = lsda.find_call_site(u64::from(resume) + 3).expect("_Unwind_Resume is covered");
        assert_eq!((site.landing_pad, site.action), (0, 0));

        // GNU ld built this table from every FDE in the image, the C++ harness's and the C
        // runtime's included. Ours must be identical.
        let ours = eh_frame_hdr::eh_frame_hdr_for_section(
            elf.bytes(eh_frame),
            eh_frame.addr,
            hdr.addr,
            0,
        )
        .unwrap();
        assert_eq!(view.entries.len(), parsed.fdes.len());
        assert!(
            ours == elf.bytes(hdr),
            "our .eh_frame_hdr differs from GNU ld's:\nours: {ours:02x?}\n  ld: {:02x?}",
            elf.bytes(hdr)
        );
        println!(
            ".eh_frame_hdr: {} bytes, {} FDEs, identical to GNU ld's",
            ours.len(),
            view.entries.len()
        );

        if let Some(frames) = readelf_dump(binary, "--debug-dump=frames") {
            assert!(frames.contains("Augmentation: \"zPLR\""));
            assert!(frames.contains("DW_CFA_offset_extended: r72 (v8) at cfa-32"));
        }
    }
}
