//! Zero-dependency standard ELF64 relocatable object (`.o`) emitter for
//! `EM_AARCH64` (`183`) and `EM_X86_64` (`62`).
//!
//! Emits:
//! - Per-function `.text.<func_name>` & `.rela.text.<func_name>` sections for dead-code
//!   section GC (`--gc-sections`) and Identical Code Folding (`--icf`).
//! - `.rodata.str1.1` with `SHF_ALLOC | SHF_MERGE | SHF_STRINGS` (`sh_entsize = 1`)
//!   for cross-TU NUL-terminated string literal deduplication.
//! - Optional `.rodata`, `.data` (`SHT_PROGBITS`, `SHF_ALLOC | SHF_WRITE`, + `.rela.data`) and
//!   `.bss` (`SHT_NOBITS`) object symbols: C99 file-scope globals, CUDA fatbin handles and
//!   host `__constant__` shadows all travel as [`HirGlobalVar`]s.
//! - Optional `.init_array` (`SHT_INIT_ARRAY`, `SHF_ALLOC | SHF_WRITE`) + `.rela.init_array`
//!   8-byte function-pointer relocations for `__cuda_module_ctor` registration.
//! - Optional embedded NVIDIA `.nv_fatbin` (or `__nv_relfatbin` + `__nv_module_id`) and
//!   24-byte `.nvFatBinSegment` (`__fatBinC_Wrapper_t`, `magic = 0x4662_43B1`).
//! - Proper ELF symbol bindings: `STB_LOCAL` for `static` functions (ordered strictly
//!   before `sh_info`), `STB_GLOBAL` for normal functions, and `STB_WEAK` for C++
//!   monomorphized template instantiations.

use crate::hir::{
    GlobalSectionKind, HirGlobalVar, HirInitFiniEntry, HirSymbolAlias, SymLinkage, SymVisibility,
};

pub const EM_X86_64: u16 = 62;
pub const EM_AARCH64: u16 = 183;

// AArch64 ELF64 relocation codes
pub const R_AARCH64_ABS64: u32 = 257;
pub const R_AARCH64_ADR_PREL_PG_HI21: u32 = 275;
pub const R_AARCH64_ADD_ABS_LO12_NC: u32 = 277;
pub const R_AARCH64_CALL26: u32 = 283;
pub const R_AARCH64_ADR_GOT_PAGE: u32 = 311;
pub const R_AARCH64_LD64_GOT_LO12_NC: u32 = 312;

// x86_64 ELF64 relocation codes
pub const R_X86_64_64: u32 = 1;
pub const R_X86_64_PC32: u32 = 2;
pub const R_X86_64_PLT32: u32 = 4;
pub const R_X86_64_GOTPCREL: u32 = 9;

pub const ELFOSABI_NONE: u8 = 0;
pub const ELFOSABI_GNU: u8 = 3;

const ET_REL: u16 = 1;
const SHT_NULL: u32 = 0;
const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
pub const SHT_NOBITS: u32 = 8;
pub const SHT_INIT_ARRAY: u32 = 14;
pub const SHT_FINI_ARRAY: u32 = 15;

pub const SHF_WRITE: u64 = 0x1;
pub const SHF_ALLOC: u64 = 0x2;
const SHF_EXECINSTR: u64 = 0x4;
const SHF_MERGE: u64 = 0x10;
const SHF_STRINGS: u64 = 0x20;
const SHF_INFO_LINK: u64 = 0x40;
pub const SHF_GNU_RETAIN: u64 = 0x0020_0000;

const STB_LOCAL: u8 = 0;
const STB_GLOBAL: u8 = 1;
const STB_WEAK: u8 = 2;
const STT_NOTYPE: u8 = 0;
const STT_OBJECT: u8 = 1;
const STT_FUNC: u8 = 2;
const STT_SECTION: u8 = 3;

const SHN_UNDEF: u16 = 0;

const FATBINC_MAGIC: u32 = 0x4662_43B1;
const FATBINC_VERSION: u32 = 1;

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

/// What a relocation in an [`ExtraSection`] refers to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExtraRelocTarget {
    /// A named symbol: defined in this object, or undefined (then added to the symbol table).
    Symbol(String),
    /// The section symbol of the `.text.<name>` section of the function `name`. Unlike the
    /// function's own (possibly weak) symbol this always denotes this object's copy.
    FuncSection(String),
    /// The section symbol of the extra section with this name.
    Section(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtraReloc {
    pub offset: u64,
    pub r_type: u32,
    pub target: ExtraRelocTarget,
    pub addend: i64,
}

/// An additional section written verbatim with its own `.rela<name>` section: `.eh_frame`,
/// `.gcc_except_table`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtraSection {
    pub name: String,
    pub sh_type: u32,
    pub sh_flags: u64,
    pub align: u64,
    pub bytes: Vec<u8>,
    pub relocs: Vec<ExtraReloc>,
}

/// Embedded NVIDIA `.nv_fatbin` / `__nv_relfatbin` + `.nvFatBinSegment` payload for single-`.o` `.cu` output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbeddedFatbin {
    pub fatbin_bytes: Vec<u8>,
    pub rdc: bool,
    pub module_id: Option<String>,
    /// Symbol name defined at `.nvFatBinSegment + 0` (e.g. `"__gpucc_fatbin_wrapper"`).
    pub wrapper_symbol: String,
    pub global_wrapper: bool,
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
    /// Some literal contains an interior NUL, so the string section must not be linker-mergeable.
    rodata_has_embedded_nul: bool,
    pub funcs: Vec<FuncSection>,
    pub globals: Vec<HirGlobalVar>,
    pub externs: Vec<String>,
    pub init_array_funcs: Vec<String>,
    pub ctors: Vec<HirInitFiniEntry>,
    pub dtors: Vec<HirInitFiniEntry>,
    pub symbol_aliases: Vec<HirSymbolAlias>,
    pub sym_visibilities: std::collections::HashMap<String, SymVisibility>,
    pub embedded_fatbin: Option<EmbeddedFatbin>,
    /// Sections emitted after the built-in data sections, each with a section symbol.
    pub extra_sections: Vec<ExtraSection>,
    /// Undefined symbols emitted `STB_WEAK` instead of `STB_GLOBAL`: the link succeeds without
    /// a definition and the reference then resolves to zero.
    pub weak_externs: std::collections::HashSet<String>,
}

impl Elf64ObjectBuilder {
    pub fn new(machine: u16) -> Self {
        Self {
            machine,
            rodata_str: Vec::new(),
            rodata_entries: Vec::new(),
            rodata_has_embedded_nul: false,
            funcs: Vec::new(),
            globals: Vec::new(),
            externs: Vec::new(),
            init_array_funcs: Vec::new(),
            ctors: Vec::new(),
            dtors: Vec::new(),
            symbol_aliases: Vec::new(),
            sym_visibilities: std::collections::HashMap::new(),
            embedded_fatbin: None,
            extra_sections: Vec::new(),
            weak_externs: std::collections::HashSet::new(),
        }
    }

    #[inline]
    pub fn abs64_reloc_type(&self) -> u32 {
        if self.machine == EM_AARCH64 {
            R_AARCH64_ABS64
        } else {
            R_X86_64_64
        }
    }

    /// Pack a NUL-terminated C string into `.rodata.str1.1` (`SHF_MERGE | SHF_STRINGS`, align 1)
    /// and return its string symbol index `id` (`RelocTarget::RodataString(id)`).
    pub fn add_rodata_cstr(&mut self, s: &str) -> u32 {
        let off = self.rodata_str.len() as u64;
        // String literals travel through the IR as Latin-1 `String`s (one `char` per byte).
        let bytes = crate::expr_ansv::string_literal_bytes(s);
        // The linker splits an `SHF_MERGE | SHF_STRINGS` section at every NUL and may dedupe,
        // tail-merge, or reorder the pieces, which would tear a literal like `"AB\0hidden"` apart.
        self.rodata_has_embedded_nul |= bytes.contains(&0);
        self.rodata_str.extend_from_slice(&bytes);
        self.rodata_str.push(0);
        let size = (bytes.len() + 1) as u64;
        let id = self.rodata_entries.len() as u32;
        self.rodata_entries.push(RodataStrEntry { offset: off, size });
        id
    }

    pub fn push_func(&mut self, section: FuncSection) {
        self.funcs.push(section);
    }

    pub fn push_global(&mut self, global: HirGlobalVar) {
        self.globals.push(global);
    }

    pub fn emit_bytes(&self) -> Vec<u8> {
        // Pack `.rodata`, `.data`, and `.bss` global object symbols if present.
        struct PlacedGlobal<'a> {
            g: &'a HirGlobalVar,
            sec_idx: u16,
            offset: u64,
        }

        let mut rodata_obj_bytes: Vec<u8> = Vec::new();
        let mut rodata_obj_align: u64 = 1;
        let mut rodata_globals: Vec<(&HirGlobalVar, u64)> = Vec::new();

        let mut data_bytes: Vec<u8> = Vec::new();
        let mut data_align: u64 = 1;
        let mut data_globals: Vec<(&HirGlobalVar, u64)> = Vec::new();
        let mut data_relocs: Vec<(u64, String, i64)> = Vec::new();

        let mut bss_size: u64 = 0;
        let mut bss_align: u64 = 1;
        let mut bss_globals: Vec<(&HirGlobalVar, u64)> = Vec::new();

        let mut extern_globals: Vec<String> = Vec::new();

        for g in &self.globals {
            let al = (g.align.max(1) as usize).next_power_of_two();
            match g.section {
                GlobalSectionKind::Rodata => {
                    align_vec(&mut rodata_obj_bytes, al);
                    rodata_obj_align = rodata_obj_align.max(al as u64);
                    let off = rodata_obj_bytes.len() as u64;
                    rodata_obj_bytes.extend_from_slice(&g.init_bytes);
                    rodata_globals.push((g, off));
                }
                GlobalSectionKind::Data => {
                    align_vec(&mut data_bytes, al);
                    data_align = data_align.max(al as u64);
                    let off = data_bytes.len() as u64;
                    data_bytes.extend_from_slice(&g.init_bytes);
                    if g.init_bytes.len() < g.size as usize {
                        data_bytes.resize(off as usize + g.size as usize, 0);
                    }
                    for dr in &g.relocs {
                        data_relocs.push((off + dr.offset, dr.symbol.clone(), dr.addend));
                    }
                    data_globals.push((g, off));
                }
                GlobalSectionKind::Bss => {
                    let mask = (al as u64) - 1;
                    bss_size = (bss_size + mask) & !mask;
                    bss_align = bss_align.max(al as u64);
                    let off = bss_size;
                    bss_size += g.size.max(1) as u64;
                    bss_globals.push((g, off));
                }
                GlobalSectionKind::Extern => {
                    extern_globals.push(g.name.clone());
                }
            }
        }

        // Assign ELF section indices:
        // 0: SHT_NULL
        // 1..=F: `.text.<func_i>`
        // `.rodata.str1.1`
        // (optional) `.rodata`
        // (optional) `.data`
        // (optional) `.bss`
        // (optional) `.init_array`
        // (optional) `.nv_fatbin` / `__nv_relfatbin`
        // (optional) `__nv_module_id`
        // (optional) `.nvFatBinSegment`
        // `.note.GNU-stack`
        // `.symtab`
        // `.strtab`
        // `.rela.text.<func_i>` (for each function with `!relocs.is_empty()`)
        // (optional) `.rela.data`
        // (optional) `.rela.init_array`
        // (optional) `.rela.nvFatBinSegment`
        // `.shstrtab`
        // Materialize prioritized & unprioritized `.init_array*` / `.fini_array*` sections in exact
        // ascending priority order (`.init_array.<prio:05>` before `.init_array`,
        // `.fini_array.<prio:05>` before `.fini_array`) so both GNU `ld` and `gpucc-ld` preserve
        // exact GNU constructor / destructor priority ordering!
        let abs64_r_type = self.abs64_reloc_type();
        let has_prioritized_or_fini = !self.ctors.is_empty() || !self.dtors.is_empty();
        let mut effective_extra_sections: Vec<ExtraSection> = Vec::new();
        if has_prioritized_or_fini {
            let mut prio_ctors: std::collections::BTreeMap<u16, Vec<String>> =
                std::collections::BTreeMap::new();
            let mut default_ctors: Vec<String> = Vec::new();
            for c in &self.ctors {
                match c.priority {
                    Some(p) => prio_ctors.entry(p).or_default().push(c.func_name.clone()),
                    None => default_ctors.push(c.func_name.clone()),
                }
            }
            for f in &self.init_array_funcs {
                default_ctors.push(f.clone());
            }
            for (prio, fns) in prio_ctors {
                let relocs = fns
                    .iter()
                    .enumerate()
                    .map(|(i, sym)| ExtraReloc {
                        offset: (i as u64) * 8,
                        r_type: abs64_r_type,
                        target: ExtraRelocTarget::Symbol(sym.clone()),
                        addend: 0,
                    })
                    .collect();
                effective_extra_sections.push(ExtraSection {
                    name: format!(".init_array.{prio:05}"),
                    sh_type: SHT_INIT_ARRAY,
                    sh_flags: SHF_ALLOC | SHF_WRITE,
                    align: 8,
                    bytes: vec![0u8; fns.len() * 8],
                    relocs,
                });
            }
            if !default_ctors.is_empty() {
                let relocs = default_ctors
                    .iter()
                    .enumerate()
                    .map(|(i, sym)| ExtraReloc {
                        offset: (i as u64) * 8,
                        r_type: abs64_r_type,
                        target: ExtraRelocTarget::Symbol(sym.clone()),
                        addend: 0,
                    })
                    .collect();
                effective_extra_sections.push(ExtraSection {
                    name: ".init_array".to_string(),
                    sh_type: SHT_INIT_ARRAY,
                    sh_flags: SHF_ALLOC | SHF_WRITE,
                    align: 8,
                    bytes: vec![0u8; default_ctors.len() * 8],
                    relocs,
                });
            }

            let mut prio_dtors: std::collections::BTreeMap<u16, Vec<String>> =
                std::collections::BTreeMap::new();
            let mut default_dtors: Vec<String> = Vec::new();
            for d in &self.dtors {
                match d.priority {
                    Some(p) => prio_dtors.entry(p).or_default().push(d.func_name.clone()),
                    None => default_dtors.push(d.func_name.clone()),
                }
            }
            for (prio, fns) in prio_dtors {
                let relocs = fns
                    .iter()
                    .enumerate()
                    .map(|(i, sym)| ExtraReloc {
                        offset: (i as u64) * 8,
                        r_type: abs64_r_type,
                        target: ExtraRelocTarget::Symbol(sym.clone()),
                        addend: 0,
                    })
                    .collect();
                effective_extra_sections.push(ExtraSection {
                    name: format!(".fini_array.{prio:05}"),
                    sh_type: SHT_FINI_ARRAY,
                    sh_flags: SHF_ALLOC | SHF_WRITE,
                    align: 8,
                    bytes: vec![0u8; fns.len() * 8],
                    relocs,
                });
            }
            if !default_dtors.is_empty() {
                let relocs = default_dtors
                    .iter()
                    .enumerate()
                    .map(|(i, sym)| ExtraReloc {
                        offset: (i as u64) * 8,
                        r_type: abs64_r_type,
                        target: ExtraRelocTarget::Symbol(sym.clone()),
                        addend: 0,
                    })
                    .collect();
                effective_extra_sections.push(ExtraSection {
                    name: ".fini_array".to_string(),
                    sh_type: SHT_FINI_ARRAY,
                    sh_flags: SHF_ALLOC | SHF_WRITE,
                    align: 8,
                    bytes: vec![0u8; default_dtors.len() * 8],
                    relocs,
                });
            }
        }
        effective_extra_sections.extend(self.extra_sections.iter().cloned());
        let extra_sections = &effective_extra_sections;

        let has_init_array = !has_prioritized_or_fini && !self.init_array_funcs.is_empty();
        let has_fatbin = self.embedded_fatbin.is_some();
        let has_fatbin_mod_id = self.embedded_fatbin.as_ref().is_some_and(|fb| fb.rdc);
        let num_funcs = self.funcs.len();
        let func_sec_base: u16 = 1;
        let rodata_str_sec_idx: u16 = func_sec_base + num_funcs as u16;
        let mut sec_cursor: u16 = rodata_str_sec_idx + 1;

        let rodata_obj_sec_idx = if !rodata_globals.is_empty() {
            let idx = sec_cursor;
            sec_cursor += 1;
            Some(idx)
        } else {
            None
        };
        let data_sec_idx = if !data_globals.is_empty() {
            let idx = sec_cursor;
            sec_cursor += 1;
            Some(idx)
        } else {
            None
        };
        let bss_sec_idx = if !bss_globals.is_empty() {
            let idx = sec_cursor;
            sec_cursor += 1;
            Some(idx)
        } else {
            None
        };

        let mut placed_globals: Vec<PlacedGlobal<'_>> = Vec::new();
        if let Some(sidx) = rodata_obj_sec_idx {
            for &(g, off) in &rodata_globals {
                placed_globals.push(PlacedGlobal {
                    g,
                    sec_idx: sidx,
                    offset: off,
                });
            }
        }
        if let Some(sidx) = data_sec_idx {
            for &(g, off) in &data_globals {
                placed_globals.push(PlacedGlobal {
                    g,
                    sec_idx: sidx,
                    offset: off,
                });
            }
        }
        if let Some(sidx) = bss_sec_idx {
            for &(g, off) in &bss_globals {
                placed_globals.push(PlacedGlobal {
                    g,
                    sec_idx: sidx,
                    offset: off,
                });
            }
        }

        let mut alloc_sec = |present: bool| -> Option<u16> {
            if present {
                let idx = sec_cursor;
                sec_cursor += 1;
                Some(idx)
            } else {
                None
            }
        };
        let init_array_sec_idx = alloc_sec(has_init_array);
        let fatbin_sec_idx = alloc_sec(has_fatbin);
        let fatbin_mod_sec_idx = alloc_sec(has_fatbin_mod_id);
        let fatbin_seg_sec_idx = alloc_sec(has_fatbin);

        let extra_sec_base: u16 = sec_cursor;
        sec_cursor += extra_sections.len() as u16;
        let extras_with_relocs: Vec<usize> = (0..extra_sections.len())
            .filter(|&i| !extra_sections[i].relocs.is_empty())
            .collect();

        let gnustack_sec_idx: u16 = sec_cursor;
        let symtab_sec_idx: u16 = gnustack_sec_idx + 1;
        let strtab_sec_idx: u16 = symtab_sec_idx + 1;
        let rela_sec_base: u16 = strtab_sec_idx + 1;

        let funcs_with_relocs: Vec<usize> = (0..num_funcs)
            .filter(|&i| !self.funcs[i].relocs.is_empty())
            .collect();
        let mut rela_cursor = rela_sec_base + funcs_with_relocs.len() as u16;
        let has_rela_data = !data_relocs.is_empty();
        if has_rela_data {
            rela_cursor += 1;
        }
        if has_init_array {
            rela_cursor += 1; // `.rela.init_array`
        }
        if has_fatbin {
            rela_cursor += 1; // `.rela.nvFatBinSegment`
        }
        rela_cursor += extras_with_relocs.len() as u16;
        let shstrtab_sec_idx: u16 = rela_cursor;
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

        // Section symbols for `.text.<func>`, `.rodata.str1.1`, and optional `.rodata`/`.data`/`.bss`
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
            rodata_str_sec_idx,
            0,
            0,
        );
        next_sym_idx += 1;
        for opt_sec in [rodata_obj_sec_idx, data_sec_idx, bss_sec_idx]
            .into_iter()
            .flatten()
        {
            push_elf64_sym(
                &mut symtab_bytes,
                0,
                sym_info(STB_LOCAL, STT_SECTION),
                0,
                opt_sec,
                0,
                0,
            );
            next_sym_idx += 1;
        }

        let mut fatbin_sec_sym_idx: u32 = 0;
        for (k, opt_sec) in [fatbin_sec_idx, fatbin_seg_sec_idx, fatbin_mod_sec_idx]
            .into_iter()
            .enumerate()
        {
            let Some(sec) = opt_sec else { continue };
            if k == 0 {
                fatbin_sec_sym_idx = next_sym_idx;
            }
            push_elf64_sym(
                &mut symtab_bytes,
                0,
                sym_info(STB_LOCAL, STT_SECTION),
                0,
                sec,
                0,
                0,
            );
            next_sym_idx += 1;
        }

        // Section symbols of the extra sections.
        let mut extra_sec_sym_ids: Vec<u32> = Vec::with_capacity(extra_sections.len());
        for k in 0..extra_sections.len() {
            push_elf64_sym(
                &mut symtab_bytes,
                0,
                sym_info(STB_LOCAL, STT_SECTION),
                0,
                extra_sec_base + k as u16,
                0,
                0,
            );
            extra_sec_sym_ids.push(next_sym_idx);
            next_sym_idx += 1;
        }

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
                rodata_str_sec_idx,
                entry.offset,
                entry.size,
            );
            rodata_str_sym_ids.push(next_sym_idx);
            next_sym_idx += 1;
        }

        // Pre-index all defined local and global/weak symbols (`(sec_idx, offset, size, st_type, bind)`)
        // BEFORE splitting `.symtab` into PART A (`STB_LOCAL`, `< sh_info`) and PART B
        // (`STB_GLOBAL`/`STB_WEAK`, `>= sh_info`) so `static ... __attribute__((alias("...")))`
        // (`STB_LOCAL`) is emitted BEFORE `first_non_local_sym` (`sh_info`), strictly preserving
        // the ELF64 `.symtab` local/non-local partition invariant!
        let mut defined_set = std::collections::HashSet::new();
        let mut defined_sym_meta: std::collections::HashMap<String, (u16, u64, u64, u8, u8)> =
            std::collections::HashMap::new();
        for (f_idx, f) in self.funcs.iter().enumerate() {
            let bind = match f.linkage {
                SymLinkage::Local => STB_LOCAL,
                SymLinkage::Global => STB_GLOBAL,
                SymLinkage::Weak => STB_WEAK,
            };
            defined_sym_meta.insert(
                f.name.clone(),
                (func_sec_base + f_idx as u16, 0, f.code.len() as u64, STT_FUNC, bind),
            );
        }
        for pg in &placed_globals {
            let bind = match pg.g.linkage {
                SymLinkage::Local => STB_LOCAL,
                SymLinkage::Global => STB_GLOBAL,
                SymLinkage::Weak => STB_WEAK,
            };
            defined_sym_meta.insert(
                pg.g.name.clone(),
                (pg.sec_idx, pg.offset, pg.g.size as u64, STT_OBJECT, bind),
            );
        }

        // Resolve `__attribute__((alias("target")))` and `.symver` / `__attribute__((symver))`
        // transitively, partitioning resolved aliases into `STB_LOCAL` vs `STB_GLOBAL`/`STB_WEAK`.
        let mut resolved_local_aliases: Vec<(String, u16, u64, u64, u8, u8)> = Vec::new();
        let mut resolved_global_aliases: Vec<(String, u8, u16, u64, u64, u8, u8)> = Vec::new();
        let mut symver_undef_renames: std::collections::HashMap<String, String> =
            std::collections::HashMap::new();
        if !self.symbol_aliases.is_empty() {
            let alias_map: std::collections::HashMap<&str, &HirSymbolAlias> = self
                .symbol_aliases
                .iter()
                .filter(|a| !a.is_symver)
                .map(|a| (a.alias_name.as_str(), a))
                .collect();
            let max_hops = alias_map.len() + 1;
            let mut planned_names: std::collections::HashSet<String> = defined_sym_meta.keys().cloned().collect();

            for al in &self.symbol_aliases {
                let mut cur_target = al.target_name.as_str();
                let mut inherited_weak = false;
                let mut resolved_meta = None;
                for _ in 0..max_hops {
                    if let Some(&meta) = defined_sym_meta.get(cur_target) {
                        resolved_meta = Some(meta);
                        break;
                    }
                    if let Some(next_al) = alias_map.get(cur_target) {
                        if next_al.linkage == Some(SymLinkage::Weak) {
                            inherited_weak = true;
                        }
                        cur_target = next_al.target_name.as_str();
                    } else {
                        break;
                    }
                }

                if let Some((sec_idx, offset, size, st_type, target_bind)) = resolved_meta {
                    let emit_name = if al.is_symver && al.alias_name.contains("@@@") {
                        al.alias_name.replacen("@@@", "@@", 1)
                    } else {
                        al.alias_name.clone()
                    };
                    if !planned_names.insert(emit_name.clone()) {
                        continue;
                    }
                    let bind = match al.linkage {
                        Some(SymLinkage::Weak) => STB_WEAK,
                        Some(SymLinkage::Global) => STB_GLOBAL,
                        Some(SymLinkage::Local) => STB_LOCAL,
                        None if al.is_symver && (target_bind == STB_WEAK || inherited_weak) => {
                            STB_WEAK
                        }
                        None => STB_GLOBAL,
                    };
                    let vis = if al.visibility != SymVisibility::Default {
                        al.visibility as u8
                    } else {
                        self.sym_visibilities
                            .get(&emit_name)
                            .copied()
                            .unwrap_or_default() as u8
                    };
                    defined_sym_meta
                        .insert(emit_name.clone(), (sec_idx, offset, size, st_type, bind));
                    if bind == STB_LOCAL {
                        resolved_local_aliases.push((emit_name, sec_idx, offset, size, st_type, vis));
                    } else {
                        resolved_global_aliases.push((
                            emit_name, bind, sec_idx, offset, size, st_type, vis,
                        ));
                    }
                } else if al.is_symver {
                    let undef_ver = if al.alias_name.contains("@@@") {
                        al.alias_name.replacen("@@@", "@", 1)
                    } else {
                        al.alias_name.clone()
                    };
                    symver_undef_renames.insert(al.target_name.clone(), undef_ver);
                }
            }
        }

        // `static` (`SymLinkage::Local`) defined functions (`STB_LOCAL | STT_FUNC`)
        for (f_idx, f) in self.funcs.iter().enumerate() {
            if f.linkage == SymLinkage::Local {
                let sec = func_sec_base + f_idx as u16;
                let sz = f.code.len() as u64;
                let name_off = strtab.intern(&f.name);
                push_elf64_sym(
                    &mut symtab_bytes,
                    name_off,
                    sym_info(STB_LOCAL, STT_FUNC),
                    0,
                    sec,
                    0,
                    sz,
                );
                sym_index_by_name.insert(f.name.clone(), next_sym_idx);
                defined_set.insert(f.name.clone());
                next_sym_idx += 1;
            }
        }

        // `static` (`SymLinkage::Local`) defined global objects (`STB_LOCAL | STT_OBJECT`)
        for pg in &placed_globals {
            if pg.g.linkage == SymLinkage::Local {
                let name_off = strtab.intern(&pg.g.name);
                push_elf64_sym(
                    &mut symtab_bytes,
                    name_off,
                    sym_info(STB_LOCAL, STT_OBJECT),
                    0,
                    pg.sec_idx,
                    pg.offset,
                    pg.g.size as u64,
                );
                sym_index_by_name.insert(pg.g.name.clone(), next_sym_idx);
                defined_set.insert(pg.g.name.clone());
                next_sym_idx += 1;
            }
        }

        // `static` (`STB_LOCAL`) symbol aliases (`< sh_info`)
        for (emit_name, sec_idx, offset, size, st_type, vis) in resolved_local_aliases {
            let name_off = strtab.intern(&emit_name);
            push_elf64_sym(
                &mut symtab_bytes,
                name_off,
                sym_info(STB_LOCAL, st_type),
                vis,
                sec_idx,
                offset,
                size,
            );
            sym_index_by_name.insert(emit_name.clone(), next_sym_idx);
            defined_set.insert(emit_name);
            next_sym_idx += 1;
        }

        // Embedded fatbin local symbols (`__fatbinwrap`, optional `__nv_module_id_str`, and local wrapper symbol)
        let fatbin_mod_bytes: Option<Vec<u8>> = if let Some(fb) = &self.embedded_fatbin {
            if fb.rdc {
                let mut raw = fb
                    .module_id
                    .clone()
                    .unwrap_or_else(|| "_gpucc_rdc_mod".to_string())
                    .into_bytes();
                if !raw.ends_with(&[0]) {
                    raw.push(0);
                }
                Some(raw)
            } else {
                None
            }
        } else {
            None
        };

        if let (Some(mod_sec), Some(mod_bytes)) = (fatbin_mod_sec_idx, &fatbin_mod_bytes) {
            let name_off = strtab.intern("__nv_module_id_str");
            push_elf64_sym(
                &mut symtab_bytes,
                name_off,
                sym_info(STB_LOCAL, STT_OBJECT),
                0,
                mod_sec,
                0,
                mod_bytes.len() as u64,
            );
            next_sym_idx += 1;
        }
        if let (Some(seg_sec), Some(fb)) = (fatbin_seg_sec_idx, &self.embedded_fatbin) {
            let wrap_off = strtab.intern("__fatbinwrap");
            push_elf64_sym(
                &mut symtab_bytes,
                wrap_off,
                sym_info(STB_LOCAL, STT_OBJECT),
                0,
                seg_sec,
                0,
                24,
            );
            sym_index_by_name.insert("__fatbinwrap".to_string(), next_sym_idx);
            defined_set.insert("__fatbinwrap".to_string());
            next_sym_idx += 1;

            if !fb.global_wrapper && !fb.wrapper_symbol.is_empty() && fb.wrapper_symbol != "__fatbinwrap" {
                let sym_off = strtab.intern(&fb.wrapper_symbol);
                push_elf64_sym(
                    &mut symtab_bytes,
                    sym_off,
                    sym_info(STB_LOCAL, STT_OBJECT),
                    0,
                    seg_sec,
                    0,
                    24,
                );
                sym_index_by_name.insert(fb.wrapper_symbol.clone(), next_sym_idx);
                defined_set.insert(fb.wrapper_symbol.clone());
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
            let vis = self
                .sym_visibilities
                .get(&f.name)
                .copied()
                .unwrap_or_default() as u8;
            let sec = func_sec_base + f_idx as u16;
            let sz = f.code.len() as u64;
            let name_off = strtab.intern(&f.name);
            push_elf64_sym(
                &mut symtab_bytes,
                name_off,
                sym_info(bind, STT_FUNC),
                vis,
                sec,
                0,
                sz,
            );
            sym_index_by_name.insert(f.name.clone(), next_sym_idx);
            defined_set.insert(f.name.clone());
            next_sym_idx += 1;
        }

        for pg in &placed_globals {
            if pg.g.linkage == SymLinkage::Local {
                continue;
            }
            let bind = match pg.g.linkage {
                SymLinkage::Global => STB_GLOBAL,
                SymLinkage::Weak => STB_WEAK,
                SymLinkage::Local => unreachable!(),
            };
            let vis = self
                .sym_visibilities
                .get(&pg.g.name)
                .copied()
                .unwrap_or_default() as u8;
            let name_off = strtab.intern(&pg.g.name);
            push_elf64_sym(
                &mut symtab_bytes,
                name_off,
                sym_info(bind, STT_OBJECT),
                vis,
                pg.sec_idx,
                pg.offset,
                pg.g.size as u64,
            );
            sym_index_by_name.insert(pg.g.name.clone(), next_sym_idx);
            defined_set.insert(pg.g.name.clone());
            next_sym_idx += 1;
        }

        // Emit `STB_GLOBAL` / `STB_WEAK` `__attribute__((alias("target")))` and `.symver` aliases (`>= sh_info`).
        for (emit_name, bind, sec_idx, offset, size, st_type, vis) in resolved_global_aliases {
            let name_off = strtab.intern(&emit_name);
            push_elf64_sym(
                &mut symtab_bytes,
                name_off,
                sym_info(bind, st_type),
                vis,
                sec_idx,
                offset,
                size,
            );
            sym_index_by_name.insert(emit_name.clone(), next_sym_idx);
            defined_set.insert(emit_name);
            next_sym_idx += 1;
        }

        if let (Some(seg_sec), Some(fb)) = (fatbin_seg_sec_idx, &self.embedded_fatbin)
            && fb.global_wrapper
            && !fb.wrapper_symbol.is_empty()
        {
            let sym_off = strtab.intern(&fb.wrapper_symbol);
            push_elf64_sym(
                &mut symtab_bytes,
                sym_off,
                sym_info(STB_GLOBAL, STT_OBJECT),
                0,
                seg_sec,
                0,
                24,
            );
            sym_index_by_name.insert(fb.wrapper_symbol.clone(), next_sym_idx);
            defined_set.insert(fb.wrapper_symbol.clone());
            next_sym_idx += 1;
        }

        // External undefined symbols (`STB_GLOBAL | STT_NOTYPE`, `SHN_UNDEF`)
        let mut all_externs: Vec<String> = Vec::new();
        let mut seen_externs: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        for ext in self.externs.iter().chain(extern_globals.iter()) {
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
        for (_, s, _) in &data_relocs {
            if !defined_set.contains(s) && seen_externs.insert(s.clone()) {
                all_externs.push(s.clone());
            }
        }
        if has_init_array {
            for ctor in &self.init_array_funcs {
                if !defined_set.contains(ctor) && seen_externs.insert(ctor.clone()) {
                    all_externs.push(ctor.clone());
                }
            }
        }
        for sec in extra_sections {
            for r in &sec.relocs {
                if let ExtraRelocTarget::Symbol(ref s) = r.target {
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
            let symtab_label = symver_undef_renames
                .get(ext)
                .map(|s| s.as_str())
                .unwrap_or(ext.as_str());
            let name_off = strtab.intern(symtab_label);
            let bind = if self.weak_externs.contains(ext) {
                STB_WEAK
            } else {
                STB_GLOBAL
            };
            let vis = self
                .sym_visibilities
                .get(ext)
                .copied()
                .unwrap_or_default() as u8;
            push_elf64_sym(
                &mut symtab_bytes,
                name_off,
                sym_info(bind, STT_NOTYPE),
                vis,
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

        // Optional `.rela.data` payload
        let mut rela_data_payload = Vec::new();
        if has_rela_data {
            let r_abs64 = self.abs64_reloc_type();
            for (off, sym_name, addend) in &data_relocs {
                let sym_idx = *sym_index_by_name
                    .get(sym_name)
                    .expect("data relocation symbol missing from symtab");
                let r_info = ((sym_idx as u64) << 32) | (r_abs64 as u64);
                rela_data_payload.extend_from_slice(&off.to_le_bytes());
                rela_data_payload.extend_from_slice(&r_info.to_le_bytes());
                rela_data_payload.extend_from_slice(&addend.to_le_bytes());
            }
        }

        // Optional `.rela.init_array`
        let mut init_array_rela_bytes = Vec::new();
        if has_init_array {
            init_array_rela_bytes.reserve(self.init_array_funcs.len() * 24);
            for (idx, ctor_name) in self.init_array_funcs.iter().enumerate() {
                let sym_idx = *sym_index_by_name
                    .get(ctor_name)
                    .expect("init_array constructor symbol missing from symtab");
                let r_off = (idx as u64) * 8;
                let r_info = ((sym_idx as u64) << 32) | (abs64_r_type as u64);
                init_array_rela_bytes.extend_from_slice(&r_off.to_le_bytes());
                init_array_rela_bytes.extend_from_slice(&r_info.to_le_bytes());
                init_array_rela_bytes.extend_from_slice(&0i64.to_le_bytes());
            }
        }

        // Optional `.rela.nvFatBinSegment` (`wrapper.data` at `+8` -> `fatbin + 0`)
        let mut fatbin_seg_rela_bytes = Vec::new();
        if has_fatbin {
            let r_off: u64 = 8;
            let r_info: u64 = ((fatbin_sec_sym_idx as u64) << 32) | (abs64_r_type as u64);
            fatbin_seg_rela_bytes.extend_from_slice(&r_off.to_le_bytes());
            fatbin_seg_rela_bytes.extend_from_slice(&r_info.to_le_bytes());
            fatbin_seg_rela_bytes.extend_from_slice(&0i64.to_le_bytes());
        }

        // `.rela<extra>` payloads
        let mut extra_rela_payloads: Vec<Vec<u8>> = Vec::with_capacity(extras_with_relocs.len());
        for &k in &extras_with_relocs {
            let sec = &extra_sections[k];
            let mut rbytes = Vec::with_capacity(sec.relocs.len() * 24);
            for r in &sec.relocs {
                let sym_idx = match &r.target {
                    ExtraRelocTarget::Symbol(name) => *sym_index_by_name
                        .get(name)
                        .expect("extra-section relocation symbol missing from symtab"),
                    ExtraRelocTarget::FuncSection(name) => {
                        let f_idx = self
                            .funcs
                            .iter()
                            .position(|f| &f.name == name)
                            .expect("extra-section relocation against an unknown function");
                        1 + f_idx as u32
                    }
                    ExtraRelocTarget::Section(name) => {
                        let e_idx = extra_sections
                            .iter()
                            .position(|e| &e.name == name)
                            .expect("extra-section relocation against an unknown section");
                        extra_sec_sym_ids[e_idx]
                    }
                };
                let r_info = ((sym_idx as u64) << 32) | (r.r_type as u64);
                rbytes.extend_from_slice(&r.offset.to_le_bytes());
                rbytes.extend_from_slice(&r_info.to_le_bytes());
                rbytes.extend_from_slice(&r.addend.to_le_bytes());
            }
            extra_rela_payloads.push(rbytes);
        }

        // Build `.shstrtab`
        let mut shstrtab = StrTab::new();
        let mut sh_name_funcs = Vec::with_capacity(num_funcs);
        for f in &self.funcs {
            sh_name_funcs.push(shstrtab.intern(&format!(".text.{}", f.name)));
        }
        let sh_name_rodata_str = shstrtab.intern(".rodata.str1.1");
        let sh_name_rodata_obj = rodata_obj_sec_idx.map(|_| shstrtab.intern(".rodata"));
        let sh_name_data = data_sec_idx.map(|_| shstrtab.intern(".data"));
        let sh_name_bss = bss_sec_idx.map(|_| shstrtab.intern(".bss"));
        let sh_name_init_array = if has_init_array {
            shstrtab.intern(".init_array")
        } else {
            0
        };
        let sh_name_fatbin = if let Some(fb) = &self.embedded_fatbin {
            shstrtab.intern(if fb.rdc { "__nv_relfatbin" } else { ".nv_fatbin" })
        } else {
            0
        };
        let sh_name_fatbin_mod = if has_fatbin_mod_id {
            shstrtab.intern("__nv_module_id")
        } else {
            0
        };
        let sh_name_fatbin_seg = if has_fatbin {
            shstrtab.intern(".nvFatBinSegment")
        } else {
            0
        };
        let sh_name_gnustack = shstrtab.intern(".note.GNU-stack");
        let sh_name_symtab = shstrtab.intern(".symtab");
        let sh_name_strtab = shstrtab.intern(".strtab");
        let mut sh_name_relas = Vec::with_capacity(funcs_with_relocs.len());
        for &f_idx in &funcs_with_relocs {
            sh_name_relas.push(shstrtab.intern(&format!(".rela.text.{}", self.funcs[f_idx].name)));
        }
        let sh_name_rela_data = if has_rela_data {
            Some(shstrtab.intern(".rela.data"))
        } else {
            None
        };
        let sh_name_rela_init_array = if has_init_array {
            shstrtab.intern(".rela.init_array")
        } else {
            0
        };
        let sh_name_rela_fatbin_seg = if has_fatbin {
            shstrtab.intern(".rela.nvFatBinSegment")
        } else {
            0
        };
        let sh_name_extras: Vec<u32> = extra_sections
            .iter()
            .map(|sec| shstrtab.intern(&sec.name))
            .collect();
        let sh_name_extra_relas: Vec<u32> = extras_with_relocs
            .iter()
            .map(|&k| shstrtab.intern(&format!(".rela{}", extra_sections[k].name)))
            .collect();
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

        let rodata_str_off = out.len() as u64;
        out.extend_from_slice(&self.rodata_str);
        let rodata_str_size = self.rodata_str.len() as u64;

        let rodata_obj_off = if rodata_obj_sec_idx.is_some() {
            align_vec(&mut out, rodata_obj_align as usize);
            let off = out.len() as u64;
            out.extend_from_slice(&rodata_obj_bytes);
            off
        } else {
            0
        };

        let data_off = if data_sec_idx.is_some() {
            align_vec(&mut out, data_align as usize);
            let off = out.len() as u64;
            out.extend_from_slice(&data_bytes);
            off
        } else {
            0
        };

        let bss_off = out.len() as u64;

        let init_array_size = (self.init_array_funcs.len() as u64) * 8;
        let init_array_off = if has_init_array {
            align_vec(&mut out, 8);
            let off = out.len() as u64;
            out.resize(out.len() + init_array_size as usize, 0);
            off
        } else {
            0
        };

        let (fatbin_off, fatbin_len) = if let Some(fb) = &self.embedded_fatbin {
            align_vec(&mut out, 8);
            let off = out.len() as u64;
            out.extend_from_slice(&fb.fatbin_bytes);
            (off, fb.fatbin_bytes.len() as u64)
        } else {
            (0, 0)
        };

        let (fatbin_mod_off, fatbin_mod_len) = if let Some(mod_bytes) = &fatbin_mod_bytes {
            align_vec(&mut out, 32);
            let off = out.len() as u64;
            out.extend_from_slice(mod_bytes);
            (off, mod_bytes.len() as u64)
        } else {
            (0, 0)
        };

        let fatbin_seg_off = if has_fatbin {
            align_vec(&mut out, 8);
            let off = out.len() as u64;
            let mut wrapper = [0u8; 24];
            wrapper[0..4].copy_from_slice(&FATBINC_MAGIC.to_le_bytes());
            wrapper[4..8].copy_from_slice(&FATBINC_VERSION.to_le_bytes());
            out.extend_from_slice(&wrapper);
            off
        } else {
            0
        };

        let mut extra_offsets: Vec<u64> = Vec::with_capacity(extra_sections.len());
        for sec in extra_sections {
            align_vec(&mut out, sec.align.max(1) as usize);
            extra_offsets.push(out.len() as u64);
            out.extend_from_slice(&sec.bytes);
        }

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

        let rela_data_off = if has_rela_data {
            align_vec(&mut out, 8);
            let r_off = out.len() as u64;
            out.extend_from_slice(&rela_data_payload);
            (r_off, rela_data_payload.len() as u64)
        } else {
            (0, 0)
        };

        let rela_init_array_off = if has_init_array {
            align_vec(&mut out, 8);
            let off = out.len() as u64;
            out.extend_from_slice(&init_array_rela_bytes);
            off
        } else {
            0
        };

        let rela_fatbin_seg_off = if has_fatbin {
            align_vec(&mut out, 8);
            let off = out.len() as u64;
            out.extend_from_slice(&fatbin_seg_rela_bytes);
            off
        } else {
            0
        };

        let mut extra_rela_offsets: Vec<u64> = Vec::with_capacity(extra_rela_payloads.len());
        for rbytes in &extra_rela_payloads {
            align_vec(&mut out, 8);
            extra_rela_offsets.push(out.len() as u64);
            out.extend_from_slice(rbytes);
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

        // `.rodata.str1.1` (`SHF_ALLOC | SHF_MERGE | SHF_STRINGS`, `sh_addralign = 1`, `sh_entsize = 1`),
        // demoted to a plain `SHF_ALLOC` section when any literal has an interior NUL.
        let (str_flags, str_entsize) = if self.rodata_has_embedded_nul {
            (SHF_ALLOC, 0)
        } else {
            (SHF_ALLOC | SHF_MERGE | SHF_STRINGS, 1)
        };
        push_elf64_shdr(
            &mut out,
            sh_name_rodata_str,
            SHT_PROGBITS,
            str_flags,
            0,
            rodata_str_off,
            rodata_str_size,
            0,
            0,
            1,
            str_entsize,
        );

        // Optional `.rodata`
        if let Some(sh_name) = sh_name_rodata_obj {
            push_elf64_shdr(
                &mut out,
                sh_name,
                SHT_PROGBITS,
                SHF_ALLOC,
                0,
                rodata_obj_off,
                rodata_obj_bytes.len() as u64,
                0,
                0,
                rodata_obj_align,
                0,
            );
        }

        // Optional `.data`
        if let Some(sh_name) = sh_name_data {
            push_elf64_shdr(
                &mut out,
                sh_name,
                SHT_PROGBITS,
                SHF_ALLOC | SHF_WRITE,
                0,
                data_off,
                data_bytes.len() as u64,
                0,
                0,
                data_align,
                0,
            );
        }

        // Optional `.bss` (`SHT_NOBITS`)
        if let Some(sh_name) = sh_name_bss {
            push_elf64_shdr(
                &mut out,
                sh_name,
                SHT_NOBITS,
                SHF_ALLOC | SHF_WRITE,
                0,
                bss_off,
                bss_size,
                0,
                0,
                bss_align,
                0,
            );
        }

        // Optional `.init_array`
        if has_init_array {
            push_elf64_shdr(
                &mut out,
                sh_name_init_array,
                SHT_INIT_ARRAY,
                SHF_ALLOC | SHF_WRITE,
                0,
                init_array_off,
                init_array_size,
                0,
                0,
                8,
                8,
            );
        }

        // Optional `.nv_fatbin` / `__nv_relfatbin`, `__nv_module_id`, `.nvFatBinSegment`
        if has_fatbin {
            push_elf64_shdr(
                &mut out,
                sh_name_fatbin,
                SHT_PROGBITS,
                SHF_ALLOC | SHF_GNU_RETAIN,
                0,
                fatbin_off,
                fatbin_len,
                0,
                0,
                8,
                0,
            );
            if has_fatbin_mod_id {
                push_elf64_shdr(
                    &mut out,
                    sh_name_fatbin_mod,
                    SHT_PROGBITS,
                    SHF_ALLOC | SHF_GNU_RETAIN,
                    0,
                    fatbin_mod_off,
                    fatbin_mod_len,
                    0,
                    0,
                    32,
                    0,
                );
            }
            push_elf64_shdr(
                &mut out,
                sh_name_fatbin_seg,
                SHT_PROGBITS,
                SHF_ALLOC | SHF_WRITE | SHF_GNU_RETAIN,
                0,
                fatbin_seg_off,
                24,
                0,
                0,
                8,
                0,
            );
        }

        // Extra sections (`.init_array*`, `.fini_array*`, `.gcc_except_table`, `.eh_frame`)
        for (k, sec) in extra_sections.iter().enumerate() {
            let entsize = if matches!(sec.sh_type, SHT_INIT_ARRAY | SHT_FINI_ARRAY) {
                8
            } else {
                0
            };
            push_elf64_shdr(
                &mut out,
                sh_name_extras[k],
                sec.sh_type,
                sec.sh_flags,
                0,
                extra_offsets[k],
                sec.bytes.len() as u64,
                0,
                0,
                sec.align.max(1),
                entsize,
            );
        }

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

        // Optional `.rela.data`
        if let (Some(sh_name), Some(d_sec)) = (sh_name_rela_data, data_sec_idx) {
            push_elf64_shdr(
                &mut out,
                sh_name,
                SHT_RELA,
                SHF_INFO_LINK,
                0,
                rela_data_off.0,
                rela_data_off.1,
                symtab_sec_idx as u32,
                d_sec as u32,
                8,
                24,
            );
        }

        // Optional `.rela.init_array`
        if let Some(ia_sec) = init_array_sec_idx {
            push_elf64_shdr(
                &mut out,
                sh_name_rela_init_array,
                SHT_RELA,
                SHF_INFO_LINK,
                0,
                rela_init_array_off,
                init_array_rela_bytes.len() as u64,
                symtab_sec_idx as u32,
                ia_sec as u32,
                8,
                24,
            );
        }

        // Optional `.rela.nvFatBinSegment`
        if let Some(seg_sec) = fatbin_seg_sec_idx {
            push_elf64_shdr(
                &mut out,
                sh_name_rela_fatbin_seg,
                SHT_RELA,
                SHF_INFO_LINK,
                0,
                rela_fatbin_seg_off,
                fatbin_seg_rela_bytes.len() as u64,
                symtab_sec_idx as u32,
                seg_sec as u32,
                8,
                24,
            );
        }

        // `.rela<extra>`
        for (j, &k) in extras_with_relocs.iter().enumerate() {
            push_elf64_shdr(
                &mut out,
                sh_name_extra_relas[j],
                SHT_RELA,
                SHF_INFO_LINK,
                0,
                extra_rela_offsets[j],
                extra_rela_payloads[j].len() as u64,
                symtab_sec_idx as u32,
                (extra_sec_base + k as u16) as u32,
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

        let osabi = if has_fatbin {
            ELFOSABI_GNU
        } else {
            ELFOSABI_NONE
        };

        // Write 64-byte Elf64_Ehdr at offset 0.
        let mut ehdr = Vec::with_capacity(64);
        ehdr.extend_from_slice(&[
            0x7f, b'E', b'L', b'F', 2, // ELFCLASS64
            1, // ELFDATA2LSB
            1, // EV_CURRENT
            osabi, 0, 0, 0, 0, 0, 0, 0, 0,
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
