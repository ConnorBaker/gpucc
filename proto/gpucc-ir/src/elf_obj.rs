//! Zero-dependency standard ELF64 relocatable object (`.o`) emitter for
//! `EM_AARCH64` (`183`) and `EM_X86_64` (`62`).
//!
//! Emits:
//! - Per-function `.text.<func_name>` & `.rela.text.<func_name>` sections for dead-code
//!   section GC (`--gc-sections`) and Identical Code Folding (`--icf`).
//! - `.rodata.str1.1` with `SHF_ALLOC | SHF_MERGE | SHF_STRINGS` (`sh_entsize = 1`)
//!   for cross-TU NUL-terminated string literal deduplication.
//! - Proper ELF symbol bindings: `STB_LOCAL` for `static` functions (ordered strictly
//!   before `sh_info`), `STB_GLOBAL` for normal functions, and `STB_WEAK` for C++
//!   monomorphized template instantiations.

use crate::hir::SymLinkage;

pub const EM_X86_64: u16 = 62;
pub const EM_AARCH64: u16 = 183;

// AArch64 ELF64 relocation codes
pub const R_AARCH64_ADR_PREL_PG_HI21: u32 = 275;
pub const R_AARCH64_ADD_ABS_LO12_NC: u32 = 277;
pub const R_AARCH64_CALL26: u32 = 283;

// x86_64 ELF64 relocation codes
pub const R_X86_64_PC32: u32 = 2;
pub const R_X86_64_PLT32: u32 = 4;

const ET_REL: u16 = 1;
const SHT_NULL: u32 = 0;
const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;

const SHF_ALLOC: u64 = 0x2;
const SHF_EXECINSTR: u64 = 0x4;
const SHF_MERGE: u64 = 0x10;
const SHF_STRINGS: u64 = 0x20;
const SHF_INFO_LINK: u64 = 0x40;

const STB_LOCAL: u8 = 0;
const STB_GLOBAL: u8 = 1;
const STB_WEAK: u8 = 2;
const STT_NOTYPE: u8 = 0;
const STT_OBJECT: u8 = 1;
const STT_FUNC: u8 = 2;
const STT_SECTION: u8 = 3;

const SHN_UNDEF: u16 = 0;

#[derive(Clone, Debug)]
pub enum RelocTarget {
    Symbol(String),
    RodataString(u32),
}

#[derive(Clone, Debug)]
pub struct TextReloc {
    /// Byte offset relative to the start of THIS function's `.text.<name>` section!
    pub offset: u64,
    pub r_type: u32,
    pub target: RelocTarget,
    pub addend: i64,
}

#[derive(Clone, Debug)]
pub struct FuncSection {
    pub name: String,
    pub linkage: SymLinkage,
    pub code: Vec<u8>,
    pub relocs: Vec<TextReloc>,
}

#[derive(Clone, Debug)]
struct RodataStrEntry {
    offset: u64,
    size: u64,
}

/// Builder for a standard Linux ELF64 `.o` relocatable object file.
#[derive(Clone, Debug)]
pub struct Elf64ObjectBuilder {
    pub machine: u16,
    pub rodata_str: Vec<u8>,
    rodata_entries: Vec<RodataStrEntry>,
    pub funcs: Vec<FuncSection>,
    pub externs: Vec<String>,
}

impl Elf64ObjectBuilder {
    pub fn new(machine: u16) -> Self {
        Self {
            machine,
            rodata_str: Vec::new(),
            rodata_entries: Vec::new(),
            funcs: Vec::new(),
            externs: Vec::new(),
        }
    }

    /// Pack a NUL-terminated C string into `.rodata.str1.1` (`SHF_MERGE | SHF_STRINGS`, align 1)
    /// and return its string symbol index `id` (`RelocTarget::RodataString(id)`).
    pub fn add_rodata_cstr(&mut self, s: &str) -> u32 {
        let off = self.rodata_str.len() as u64;
        self.rodata_str.extend_from_slice(s.as_bytes());
        self.rodata_str.push(0);
        let size = (s.len() + 1) as u64;
        let id = self.rodata_entries.len() as u32;
        self.rodata_entries.push(RodataStrEntry { offset: off, size });
        id
    }

    pub fn push_func(&mut self, section: FuncSection) {
        self.funcs.push(section);
    }

    pub fn emit_bytes(&self) -> Vec<u8> {
        // Assign ELF section indices:
        // 0: SHT_NULL
        // 1..=F: `.text.<func_i>`
        // (optional): `.rodata.str1.1` (always emitted so section layout is uniform)
        // `.note.GNU-stack`
        // `.symtab`
        // `.strtab`
        // `.rela.text.<func_i>` (for each function with `!relocs.is_empty()`)
        // `.shstrtab`
        let num_funcs = self.funcs.len();
        let func_sec_base: u16 = 1;
        let rodata_sec_idx: u16 = func_sec_base + num_funcs as u16;
        let gnustack_sec_idx: u16 = rodata_sec_idx + 1;
        let symtab_sec_idx: u16 = gnustack_sec_idx + 1;
        let strtab_sec_idx: u16 = symtab_sec_idx + 1;
        let rela_sec_base: u16 = strtab_sec_idx + 1;

        let funcs_with_relocs: Vec<usize> = (0..num_funcs)
            .filter(|&i| !self.funcs[i].relocs.is_empty())
            .collect();
        let shstrtab_sec_idx: u16 = rela_sec_base + funcs_with_relocs.len() as u16;
        let total_sections: u16 = shstrtab_sec_idx + 1;

        let mut strtab = StrTab::new();
        let mut symtab_bytes: Vec<u8> = Vec::new();
        let mut sym_index_by_name: std::collections::HashMap<String, u32> =
            std::collections::HashMap::new();
        let mut next_sym_idx: u32 = 0;

        // --- PART A: ALL `STB_LOCAL` SYMBOLS MUST PRECEDE `sh_info`! ---

        // 0: Undefined null symbol (STB_LOCAL)
        push_elf64_sym(&mut symtab_bytes, 0, 0, 0, SHN_UNDEF, 0, 0);
        next_sym_idx += 1;

        // Section symbols for each `.text.<func>` and `.rodata.str1.1`
        for f_idx in 0..num_funcs {
            push_elf64_sym(
                &mut symtab_bytes,
                0,
                sym_info(STB_LOCAL, STT_SECTION),
                0,
                func_sec_base + f_idx as u16,
                0,
                0,
            );
            next_sym_idx += 1;
        }
        push_elf64_sym(
            &mut symtab_bytes,
            0,
            sym_info(STB_LOCAL, STT_SECTION),
            0,
            rodata_sec_idx,
            0,
            0,
        );
        next_sym_idx += 1;

        // Local `.LC{i}` symbols for each string in `.rodata.str1.1` (`SHF_MERGE | SHF_STRINGS`)
        let mut rodata_str_sym_ids: Vec<u32> = Vec::with_capacity(self.rodata_entries.len());
        for (i, entry) in self.rodata_entries.iter().enumerate() {
            let lc_name = format!(".LC{i}");
            let name_off = strtab.intern(&lc_name);
            push_elf64_sym(
                &mut symtab_bytes,
                name_off,
                sym_info(STB_LOCAL, STT_OBJECT),
                0,
                rodata_sec_idx,
                entry.offset,
                entry.size,
            );
            rodata_str_sym_ids.push(next_sym_idx);
            next_sym_idx += 1;
        }

        // `static` (`SymLinkage::Local`) defined functions (`STB_LOCAL | STT_FUNC`)
        let mut defined_set = std::collections::HashSet::new();
        for (f_idx, f) in self.funcs.iter().enumerate() {
            if f.linkage == SymLinkage::Local {
                let name_off = strtab.intern(&f.name);
                push_elf64_sym(
                    &mut symtab_bytes,
                    name_off,
                    sym_info(STB_LOCAL, STT_FUNC),
                    0,
                    func_sec_base + f_idx as u16,
                    0,
                    f.code.len() as u64,
                );
                sym_index_by_name.insert(f.name.clone(), next_sym_idx);
                defined_set.insert(f.name.clone());
                next_sym_idx += 1;
            }
        }

        let first_non_local_sym: u32 = next_sym_idx;

        // --- PART B: `STB_GLOBAL` and `STB_WEAK` SYMBOLS ---

        for (f_idx, f) in self.funcs.iter().enumerate() {
            if f.linkage == SymLinkage::Local {
                continue;
            }
            let bind = match f.linkage {
                SymLinkage::Global => STB_GLOBAL,
                SymLinkage::Weak => STB_WEAK,
                SymLinkage::Local => unreachable!(),
            };
            let name_off = strtab.intern(&f.name);
            push_elf64_sym(
                &mut symtab_bytes,
                name_off,
                sym_info(bind, STT_FUNC),
                0,
                func_sec_base + f_idx as u16,
                0,
                f.code.len() as u64,
            );
            sym_index_by_name.insert(f.name.clone(), next_sym_idx);
            defined_set.insert(f.name.clone());
            next_sym_idx += 1;
        }

        // External undefined symbols (`STB_GLOBAL | STT_NOTYPE`, `SHN_UNDEF`)
        let mut all_externs: Vec<String> = Vec::new();
        let mut seen_externs: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        for ext in &self.externs {
            if !defined_set.contains(ext) && seen_externs.insert(ext.clone()) {
                all_externs.push(ext.clone());
            }
        }
        for f in &self.funcs {
            for r in &f.relocs {
                if let RelocTarget::Symbol(ref s) = r.target {
                    if !defined_set.contains(s) && seen_externs.insert(s.clone()) {
                        all_externs.push(s.clone());
                    }
                }
            }
        }
        for ext in &all_externs {
            if defined_set.contains(ext) || sym_index_by_name.contains_key(ext) {
                continue;
            }
            let name_off = strtab.intern(ext);
            push_elf64_sym(
                &mut symtab_bytes,
                name_off,
                sym_info(STB_GLOBAL, STT_NOTYPE),
                0,
                SHN_UNDEF,
                0,
                0,
            );
            sym_index_by_name.insert(ext.clone(), next_sym_idx);
            next_sym_idx += 1;
        }

        // Build per-function `.rela.text.<func>` byte payloads
        let mut rela_payloads: Vec<Vec<u8>> = Vec::with_capacity(funcs_with_relocs.len());
        for &f_idx in &funcs_with_relocs {
            let f = &self.funcs[f_idx];
            let mut rbytes = Vec::with_capacity(f.relocs.len() * 24);
            for r in &f.relocs {
                let (sym_idx, addend) = match &r.target {
                    RelocTarget::Symbol(name) => {
                        let idx = *sym_index_by_name
                            .get(name)
                            .expect("relocation target symbol missing from symtab");
                        (idx, r.addend)
                    }
                    RelocTarget::RodataString(str_id) => {
                        (rodata_str_sym_ids[*str_id as usize], r.addend)
                    }
                };
                let r_info = ((sym_idx as u64) << 32) | (r.r_type as u64);
                rbytes.extend_from_slice(&r.offset.to_le_bytes());
                rbytes.extend_from_slice(&r_info.to_le_bytes());
                rbytes.extend_from_slice(&addend.to_le_bytes());
            }
            rela_payloads.push(rbytes);
        }

        // Build `.shstrtab`
        let mut shstrtab = StrTab::new();
        let mut sh_name_funcs = Vec::with_capacity(num_funcs);
        for f in &self.funcs {
            sh_name_funcs.push(shstrtab.intern(&format!(".text.{}", f.name)));
        }
        let sh_name_rodata = shstrtab.intern(".rodata.str1.1");
        let sh_name_gnustack = shstrtab.intern(".note.GNU-stack");
        let sh_name_symtab = shstrtab.intern(".symtab");
        let sh_name_strtab = shstrtab.intern(".strtab");
        let mut sh_name_relas = Vec::with_capacity(funcs_with_relocs.len());
        for &f_idx in &funcs_with_relocs {
            sh_name_relas.push(shstrtab.intern(&format!(".rela.text.{}", self.funcs[f_idx].name)));
        }
        let sh_name_shstrtab = shstrtab.intern(".shstrtab");

        // Assemble file payload
        let mut out = vec![0u8; 64]; // reserve 64 bytes for Elf64_Ehdr

        let mut func_offsets = Vec::with_capacity(num_funcs);
        for f in &self.funcs {
            align_vec(&mut out, 16);
            let f_off = out.len() as u64;
            out.extend_from_slice(&f.code);
            func_offsets.push((f_off, f.code.len() as u64));
        }

        let rodata_off = out.len() as u64;
        out.extend_from_slice(&self.rodata_str);
        let rodata_size = self.rodata_str.len() as u64;

        let gnustack_off = out.len() as u64;

        align_vec(&mut out, 8);
        let symtab_off = out.len() as u64;
        out.extend_from_slice(&symtab_bytes);
        let symtab_size = symtab_bytes.len() as u64;

        let strtab_off = out.len() as u64;
        out.extend_from_slice(&strtab.bytes);
        let strtab_size = strtab.bytes.len() as u64;

        let mut rela_offsets = Vec::with_capacity(rela_payloads.len());
        for rbytes in &rela_payloads {
            align_vec(&mut out, 8);
            let r_off = out.len() as u64;
            out.extend_from_slice(rbytes);
            rela_offsets.push((r_off, rbytes.len() as u64));
        }

        let shstrtab_off = out.len() as u64;
        out.extend_from_slice(&shstrtab.bytes);
        let shstrtab_size = shstrtab.bytes.len() as u64;

        align_vec(&mut out, 8);
        let shoff = out.len() as u64;

        // Emit Section Headers
        // 0: NULL
        push_elf64_shdr(&mut out, 0, SHT_NULL, 0, 0, 0, 0, 0, 0, 0, 0);

        // 1..=F: `.text.<func>`
        for f_idx in 0..num_funcs {
            let (f_off, f_sz) = func_offsets[f_idx];
            push_elf64_shdr(
                &mut out,
                sh_name_funcs[f_idx],
                SHT_PROGBITS,
                SHF_ALLOC | SHF_EXECINSTR,
                0,
                f_off,
                f_sz,
                0,
                0,
                16,
                0,
            );
        }

        // `.rodata.str1.1` (`SHF_ALLOC | SHF_MERGE | SHF_STRINGS`, `sh_addralign = 1`, `sh_entsize = 1`)
        push_elf64_shdr(
            &mut out,
            sh_name_rodata,
            SHT_PROGBITS,
            SHF_ALLOC | SHF_MERGE | SHF_STRINGS,
            0,
            rodata_off,
            rodata_size,
            0,
            0,
            1,
            1,
        );

        // `.note.GNU-stack`
        push_elf64_shdr(
            &mut out,
            sh_name_gnustack,
            SHT_PROGBITS,
            0,
            0,
            gnustack_off,
            0,
            0,
            0,
            1,
            0,
        );

        // `.symtab`
        push_elf64_shdr(
            &mut out,
            sh_name_symtab,
            SHT_SYMTAB,
            0,
            0,
            symtab_off,
            symtab_size,
            strtab_sec_idx as u32,
            first_non_local_sym,
            8,
            24,
        );

        // `.strtab`
        push_elf64_shdr(
            &mut out,
            sh_name_strtab,
            SHT_STRTAB,
            0,
            0,
            strtab_off,
            strtab_size,
            0,
            0,
            1,
            0,
        );

        // `.rela.text.<func>`
        for (k, &f_idx) in funcs_with_relocs.iter().enumerate() {
            let (r_off, r_sz) = rela_offsets[k];
            push_elf64_shdr(
                &mut out,
                sh_name_relas[k],
                SHT_RELA,
                SHF_INFO_LINK,
                0,
                r_off,
                r_sz,
                symtab_sec_idx as u32,
                (func_sec_base + f_idx as u16) as u32,
                8,
                24,
            );
        }

        // `.shstrtab`
        push_elf64_shdr(
            &mut out,
            sh_name_shstrtab,
            SHT_STRTAB,
            0,
            0,
            shstrtab_off,
            shstrtab_size,
            0,
            0,
            1,
            0,
        );

        // Write 64-byte Elf64_Ehdr at offset 0.
        let mut ehdr = Vec::with_capacity(64);
        ehdr.extend_from_slice(&[
            0x7f, b'E', b'L', b'F', 2, // ELFCLASS64
            1, // ELFDATA2LSB
            1, // EV_CURRENT
            0, // ELFOSABI_NONE
            0, 0, 0, 0, 0, 0, 0, 0,
        ]);
        ehdr.extend_from_slice(&ET_REL.to_le_bytes());
        ehdr.extend_from_slice(&self.machine.to_le_bytes());
        ehdr.extend_from_slice(&1u32.to_le_bytes());
        ehdr.extend_from_slice(&0u64.to_le_bytes());
        ehdr.extend_from_slice(&0u64.to_le_bytes());
        ehdr.extend_from_slice(&shoff.to_le_bytes());
        ehdr.extend_from_slice(&0u32.to_le_bytes());
        ehdr.extend_from_slice(&64u16.to_le_bytes());
        ehdr.extend_from_slice(&0u16.to_le_bytes());
        ehdr.extend_from_slice(&0u16.to_le_bytes());
        ehdr.extend_from_slice(&64u16.to_le_bytes());
        ehdr.extend_from_slice(&total_sections.to_le_bytes());
        ehdr.extend_from_slice(&shstrtab_sec_idx.to_le_bytes());
        debug_assert_eq!(ehdr.len(), 64);
        out[..64].copy_from_slice(&ehdr);
        out
    }
}

struct StrTab {
    bytes: Vec<u8>,
}

impl StrTab {
    fn new() -> Self {
        Self { bytes: vec![0] }
    }

    fn intern(&mut self, s: &str) -> u32 {
        let off = self.bytes.len() as u32;
        self.bytes.extend_from_slice(s.as_bytes());
        self.bytes.push(0);
        off
    }
}

#[inline]
fn sym_info(bind: u8, stype: u8) -> u8 {
    (bind << 4) | (stype & 0xf)
}

fn align_vec(v: &mut Vec<u8>, align: usize) {
    while v.len() % align != 0 {
        v.push(0);
    }
}

fn push_elf64_sym(
    buf: &mut Vec<u8>,
    st_name: u32,
    st_info: u8,
    st_other: u8,
    st_shndx: u16,
    st_value: u64,
    st_size: u64,
) {
    buf.extend_from_slice(&st_name.to_le_bytes());
    buf.push(st_info);
    buf.push(st_other);
    buf.extend_from_slice(&st_shndx.to_le_bytes());
    buf.extend_from_slice(&st_value.to_le_bytes());
    buf.extend_from_slice(&st_size.to_le_bytes());
}

#[allow(clippy::too_many_arguments)]
fn push_elf64_shdr(
    buf: &mut Vec<u8>,
    sh_name: u32,
    sh_type: u32,
    sh_flags: u64,
    sh_addr: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u64,
    sh_entsize: u64,
) {
    buf.extend_from_slice(&sh_name.to_le_bytes());
    buf.extend_from_slice(&sh_type.to_le_bytes());
    buf.extend_from_slice(&sh_flags.to_le_bytes());
    buf.extend_from_slice(&sh_addr.to_le_bytes());
    buf.extend_from_slice(&sh_offset.to_le_bytes());
    buf.extend_from_slice(&sh_size.to_le_bytes());
    buf.extend_from_slice(&sh_link.to_le_bytes());
    buf.extend_from_slice(&sh_info.to_le_bytes());
    buf.extend_from_slice(&sh_addralign.to_le_bytes());
    buf.extend_from_slice(&sh_entsize.to_le_bytes());
}
