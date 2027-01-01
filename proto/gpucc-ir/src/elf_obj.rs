//! Unified standard ELF64 relocatable object (`.o`) emitter for `EM_AARCH64` (`183`) and
//! `EM_X86_64` (`62`) backed by `object::elf` Pod headers/tables and direct structured
//! [`gpucc_as::Module`] fusion (zero post-hoc ELF64 binary surgery).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::mem::size_of;

use gpucc_as::{
    Binding as AsBinding, Module as AssembledModule, RelocTarget as AsRelocTarget,
    SymbolSection as AsSymbolSection,
};
use object::elf::{
    ELFCLASS64, ELFDATA2LSB, ELFMAG, ET_REL, EV_CURRENT, FileHeader64, GRP_COMDAT, Ident, Rela64,
    SHN_ABS, SHN_COMMON, SHN_LORESERVE, SHN_UNDEF, SHN_XINDEX, SHT_GROUP, SHT_NULL, SHT_PROGBITS,
    SHT_RELA, SHT_STRTAB, SHT_SYMTAB, SHT_SYMTAB_SHNDX, STB_GLOBAL, STB_LOCAL, STB_WEAK, STT_FILE,
    STT_FUNC, STT_NOTYPE, STT_OBJECT, STT_SECTION, STT_TLS, SectionHeader64, Sym64,
};
pub use object::elf::{
    ELFOSABI_GNU, ELFOSABI_NONE, EM_AARCH64, EM_X86_64, R_AARCH64_ABS64,
    R_AARCH64_ADD_ABS_LO12_NC, R_AARCH64_ADR_GOT_PAGE, R_AARCH64_ADR_PREL_PG_HI21,
    R_AARCH64_CALL26, R_AARCH64_LD64_GOT_LO12_NC, R_X86_64_64, R_X86_64_GOTPCREL, R_X86_64_PC32,
    R_X86_64_PLT32, SHT_FINI_ARRAY, SHT_INIT_ARRAY, SHT_NOBITS,
};
use object::pod::{bytes_of, bytes_of_slice};
use object::{I64, LittleEndian as LE, U16, U32, U64};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::hir::{
    GlobalSectionKind, HirGlobalVar, HirInitFiniEntry, HirSymbolAlias, SymLinkage, SymVisibility,
};
use crate::host_inline_asm::HOST_INLINE_ASM_STUB_PREFIX;

pub const SHF_WRITE: u64 = object::elf::SHF_WRITE as u64;
pub const SHF_ALLOC: u64 = object::elf::SHF_ALLOC as u64;
const SHF_EXECINSTR: u64 = object::elf::SHF_EXECINSTR as u64;
const SHF_MERGE: u64 = object::elf::SHF_MERGE as u64;
const SHF_STRINGS: u64 = object::elf::SHF_STRINGS as u64;
const SHF_INFO_LINK: u64 = object::elf::SHF_INFO_LINK as u64;
const SHF_GROUP: u64 = object::elf::SHF_GROUP as u64;
pub const SHF_GNU_RETAIN: u64 = object::elf::SHF_GNU_RETAIN as u64;

const FATBINC_MAGIC: u32 = 0x4662_43B1;
const FATBINC_VERSION: u32 = 1;

#[derive(Clone, Debug)]
pub enum RelocTarget {
    Symbol(String),
    RodataString(u32),
}

#[derive(Clone, Debug)]
pub struct TextReloc {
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExtraRelocTarget {
    Symbol(String),
    FuncSection(String),
    Section(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtraReloc {
    pub offset: u64,
    pub r_type: u32,
    pub target: ExtraRelocTarget,
    pub addend: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtraSection {
    pub name: String,
    pub sh_type: u32,
    pub sh_flags: u64,
    pub align: u64,
    pub bytes: Vec<u8>,
    pub relocs: Vec<ExtraReloc>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbeddedFatbin {
    pub fatbin_bytes: Vec<u8>,
    pub rdc: bool,
    pub module_id: Option<String>,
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
    rodata_has_embedded_nul: bool,
    pub funcs: Vec<FuncSection>,
    pub globals: Vec<HirGlobalVar>,
    pub data_sections: bool,
    pub externs: Vec<String>,
    pub init_array_funcs: Vec<String>,
    pub ctors: Vec<HirInitFiniEntry>,
    pub dtors: Vec<HirInitFiniEntry>,
    pub symbol_aliases: Vec<HirSymbolAlias>,
    pub sym_visibilities: HashMap<String, SymVisibility>,
    pub embedded_fatbin: Option<EmbeddedFatbin>,
    pub extra_sections: Vec<ExtraSection>,
    pub weak_externs: HashSet<String>,
    pub asm_modules: Vec<AssembledModule>,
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
            data_sections: false,
            externs: Vec::new(),
            init_array_funcs: Vec::new(),
            ctors: Vec::new(),
            dtors: Vec::new(),
            symbol_aliases: Vec::new(),
            sym_visibilities: HashMap::new(),
            embedded_fatbin: None,
            extra_sections: Vec::new(),
            weak_externs: HashSet::new(),
            asm_modules: Vec::new(),
        }
    }

    #[inline]
    pub fn abs64_reloc_type(&self) -> u32 {
        if self.machine == EM_AARCH64 { R_AARCH64_ABS64 } else { R_X86_64_64 }
    }

    pub fn add_rodata_cstr(&mut self, s: &str) -> u32 {
        let off = self.rodata_str.len() as u64;
        let bytes = crate::expr_ansv::string_literal_bytes(s);
        self.rodata_has_embedded_nul |= bytes.contains(&0);
        self.rodata_str.extend_from_slice(&bytes);
        self.rodata_str.push(0);
        let id = self.rodata_entries.len() as u32;
        self.rodata_entries.push(RodataStrEntry {
            offset: off,
            size: (bytes.len() + 1) as u64,
        });
        id
    }

    pub fn push_func(&mut self, section: FuncSection) {
        self.funcs.push(section);
    }

    pub fn push_global(&mut self, global: HirGlobalVar) {
        self.globals.push(global);
    }

    pub fn add_asm_module(&mut self, module: AssembledModule) {
        let mod_machine = match module.arch {
            gpucc_as::Arch::Aarch64 => EM_AARCH64,
            gpucc_as::Arch::X86_64 => EM_X86_64,
        };
        assert_eq!(self.machine, mod_machine, "AssembledModule e_machine mismatch");
        self.asm_modules.push(module);
    }

    pub fn emit_bytes(&self) -> Vec<u8> {
        struct PlacedGlobal<'a> {
            g: &'a HirGlobalVar,
            sec_idx: usize,
            offset: u64,
        }

        // 1. Pack `.rodata`, `.data`, and `.bss` global object symbols.
        let (mut rodata_obj_bytes, mut rodata_obj_align) = (Vec::new(), 1u64);
        let mut rodata_globals: Vec<(&HirGlobalVar, u64)> = Vec::new();
        let (mut data_bytes, mut data_align) = (Vec::new(), 1u64);
        let mut data_globals: Vec<(&HirGlobalVar, u64)> = Vec::new();
        let mut data_relocs: Vec<(u64, String, i64)> = Vec::new();
        let (mut bss_size, mut bss_align) = (0u64, 1u64);
        let mut bss_globals: Vec<(&HirGlobalVar, u64)> = Vec::new();
        let abs64_r_type = self.abs64_reloc_type();
        let mut effective_extra_sections: Vec<ExtraSection> = Vec::new();
        // Use the extra-section relocation path for pointers in the TLS image.
        let mut tls_globals = Vec::new();
        let mut tls_sizes = Vec::new(); // logical sizes, including unmaterialized SHT_NOBITS
        let mut tls_sections = [None; 2];
        let object_type = |g: &HirGlobalVar| if g.section.is_tls() { STT_TLS } else { STT_OBJECT };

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
                GlobalSectionKind::Extern | GlobalSectionKind::TlsExtern => {}
                GlobalSectionKind::Tdata | GlobalSectionKind::Tbss => {
                    let bss = g.section == GlobalSectionKind::Tbss;
                    let slot = &mut tls_sections[usize::from(bss)];
                    if self.data_sections { *slot = None; }
                    let idx = *slot.get_or_insert_with(|| {
                        let base = if bss { ".tbss" } else { ".tdata" };
                        effective_extra_sections.push(ExtraSection {
                            name: if self.data_sections { format!("{base}.{}", g.name) } else { base.into() },
                            sh_type: if bss { SHT_NOBITS } else { SHT_PROGBITS },
                            sh_flags: SHF_ALLOC | SHF_WRITE | u64::from(object::elf::SHF_TLS),
                            align: 1, bytes: Vec::new(), relocs: Vec::new(),
                        });
                        tls_sizes.push(0u64);
                        tls_sizes.len() - 1
                    });
                    let sec = &mut effective_extra_sections[idx];
                    sec.align = sec.align.max(al as u64);
                    let off = tls_sizes[idx].next_multiple_of(al as u64);
                    tls_sizes[idx] = off + u64::from(g.size);
                    if !bss {
                        sec.bytes.resize(off as usize, 0);
                        sec.bytes.extend_from_slice(&g.init_bytes);
                        sec.relocs.extend(g.relocs.iter().map(|r| ExtraReloc {
                            offset: off + r.offset, r_type: abs64_r_type,
                            target: ExtraRelocTarget::Symbol(r.symbol.clone()), addend: r.addend,
                        }));
                    }
                    tls_globals.push((g, idx, off));
                }
            }
        }

        // 2. Materialize prioritized `.init_array*` / `.fini_array*` sections in ascending priority order.
        let has_prioritized_or_fini = !self.ctors.is_empty() || !self.dtors.is_empty();
        if has_prioritized_or_fini {
            let mut emit_ptr_array_group =
                |entries: &[HirInitFiniEntry], tail_defaults: &[String], base: &str, sh_type: u32| {
                    let mut by_prio: BTreeMap<u16, Vec<String>> = BTreeMap::new();
                    let mut defaults: Vec<String> = Vec::new();
                    for e in entries {
                        match e.priority {
                            Some(p) => by_prio.entry(p).or_default().push(e.func_name.clone()),
                            None => defaults.push(e.func_name.clone()),
                        }
                    }
                    defaults.extend(tail_defaults.iter().cloned());
                    let mut push_sec = |name: String, syms: &[String]| {
                        if syms.is_empty() {
                            return;
                        }
                        let relocs = syms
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
                            name,
                            sh_type,
                            sh_flags: SHF_ALLOC | SHF_WRITE,
                            align: 8,
                            bytes: vec![0u8; syms.len() * 8],
                            relocs,
                        });
                    };
                    for (prio, fns) in by_prio {
                        push_sec(format!("{base}.{prio:05}"), &fns);
                    }
                    push_sec(base.to_string(), &defaults);
                };
            emit_ptr_array_group(&self.ctors, &self.init_array_funcs, ".init_array", SHT_INIT_ARRAY);
            emit_ptr_array_group(&self.dtors, &[], ".fini_array", SHT_FINI_ARRAY);
        }
        effective_extra_sections.extend(self.extra_sections.iter().cloned());
        let extra_sections = &effective_extra_sections;

        // 3. Classify fused `asm_modules` sections and COMDAT `SHT_GROUP` groups.
        let mut gnustack_flags: u64 = 0;
        let mut asm_groups: Vec<(usize, String)> = Vec::new();
        let mut asm_group_lookup: FxHashMap<(usize, String), usize> = FxHashMap::default();
        let mut kept_asm_secs: Vec<(usize, usize)> = Vec::new();
        let mut asm_sec_needs_secsym: Vec<Vec<bool>> = Vec::with_capacity(self.asm_modules.len());

        for (mod_i, m) in self.asm_modules.iter().enumerate() {
            let mut referenced = vec![false; m.sections.len()];
            let mut needs_secsym = vec![false; m.sections.len()];
            for sym in &m.symbols {
                if let AsSymbolSection::Section(si) = sym.section {
                    referenced[si] = true;
                }
            }
            for s in &m.sections {
                for r in &s.relocs {
                    if let AsRelocTarget::Section(si) = r.target {
                        referenced[si] = true;
                        needs_secsym[si] = true;
                    }
                }
            }
            for (si, s) in m.sections.iter().enumerate() {
                if s.name == ".note.GNU-stack"
                    && s.data.is_empty()
                    && s.relocs.is_empty()
                    && s.group.is_none()
                    && !referenced[si]
                {
                    gnustack_flags |= s.flags;
                    continue;
                }
                if !(referenced[si]
                    || s.size > 0
                    || !s.data.is_empty()
                    || !s.relocs.is_empty()
                    || s.group.is_some())
                {
                    continue;
                }
                if let Some(ref g) = s.group {
                    let key = (mod_i, g.clone());
                    if !asm_group_lookup.contains_key(&key) {
                        asm_group_lookup.insert(key.clone(), asm_groups.len());
                        asm_groups.push(key);
                    }
                }
                kept_asm_secs.push((mod_i, si));
            }
            asm_sec_needs_secsym.push(needs_secsym);
        }

        // 4. Assign `usize` ELF section indices (`SHN_XINDEX` engages automatically >= `0xff00`).
        let has_init_array = !has_prioritized_or_fini && !self.init_array_funcs.is_empty();
        let has_fatbin = self.embedded_fatbin.is_some();
        let has_fatbin_mod_id = self.embedded_fatbin.as_ref().is_some_and(|fb| fb.rdc);
        let num_funcs = self.funcs.len();

        let func_sec_base: usize = 1;
        let rodata_str_sec_idx: usize = func_sec_base + num_funcs;
        let mut sec_cursor: usize = rodata_str_sec_idx + 1;
        let mut alloc_sec = |present: bool| -> Option<usize> {
            present.then(|| {
                let idx = sec_cursor;
                sec_cursor += 1;
                idx
            })
        };

        let rodata_obj_sec_idx = alloc_sec(!rodata_globals.is_empty());
        let data_sec_idx = alloc_sec(!data_globals.is_empty());
        let bss_sec_idx = alloc_sec(!bss_globals.is_empty());

        let mut placed_globals: Vec<PlacedGlobal<'_>> = Vec::new();
        for (opt_idx, list) in [
            (rodata_obj_sec_idx, &rodata_globals),
            (data_sec_idx, &data_globals),
            (bss_sec_idx, &bss_globals),
        ] {
            if let Some(sec_idx) = opt_idx {
                for &(g, offset) in list {
                    placed_globals.push(PlacedGlobal { g, sec_idx, offset });
                }
            }
        }

        let init_array_sec_idx = alloc_sec(has_init_array);
        let fatbin_sec_idx = alloc_sec(has_fatbin);
        let fatbin_mod_sec_idx = alloc_sec(has_fatbin_mod_id);
        let fatbin_seg_sec_idx = alloc_sec(has_fatbin);

        let extra_sec_base: usize = sec_cursor;
        for (g, idx, offset) in tls_globals {
            placed_globals.push(PlacedGlobal { g, sec_idx: extra_sec_base + idx, offset });
        }
        sec_cursor += extra_sections.len();
        let extras_with_relocs: Vec<usize> = (0..extra_sections.len())
            .filter(|&i| !extra_sections[i].relocs.is_empty())
            .collect();

        let asm_group_sec_base: usize = sec_cursor;
        sec_cursor += asm_groups.len();
        let asm_sec_base: usize = sec_cursor;
        sec_cursor += kept_asm_secs.len();

        let mut asm_sec_elf_idx: Vec<Vec<Option<usize>>> = self
            .asm_modules
            .iter()
            .map(|m| vec![None; m.sections.len()])
            .collect();
        for (k, &(mod_i, si)) in kept_asm_secs.iter().enumerate() {
            asm_sec_elf_idx[mod_i][si] = Some(asm_sec_base + k);
        }
        let asm_secs_with_relocs: Vec<usize> = (0..kept_asm_secs.len())
            .filter(|&k| {
                let (mod_i, si) = kept_asm_secs[k];
                !self.asm_modules[mod_i].sections[si].relocs.is_empty()
            })
            .collect();

        let gnustack_sec_idx: usize = sec_cursor;
        let symtab_sec_idx: usize = gnustack_sec_idx + 1;

        // 5. Build unified `.symtab` (`PART A`: `STB_LOCAL < sh_info`; `PART B`: `>= sh_info`).
        let mut syms: Vec<(String, Sym64<LE>, u32)> = Vec::new();
        let mut sym_index_by_name: FxHashMap<String, u32> = FxHashMap::default();
        let mut defined_set: FxHashSet<String> = FxHashSet::default();
        let push_sym = |syms: &mut Vec<(String, Sym64<LE>, u32)>,
                        name: String,
                        info: u8,
                        other: u8,
                        sec_opt: Result<usize, u16>,
                        value: u64,
                        size: u64|
         -> u32 {
            let idx = syms.len() as u32;
            let (shndx, xsh) = match sec_opt {
                Ok(sec_ndx) => encode_shndx(sec_ndx),
                Err(sp) => (sp, 0),
            };
            syms.push((name, sym64(0, info, other, shndx, value, size), xsh));
            idx
        };

        // --- PART A: `STB_LOCAL` (`< sh_info`) ---
        push_sym(&mut syms, String::new(), 0, 0, Err(SHN_UNDEF), 0, 0);

        let mut asm_sym_elf_idx: Vec<Vec<u32>> = self
            .asm_modules
            .iter()
            .map(|m| vec![0u32; m.symbols.len()])
            .collect();
        for (mod_i, m) in self.asm_modules.iter().enumerate() {
            for (sym_k, s) in m.symbols.iter().enumerate() {
                if s.binding == AsBinding::Local && s.kind == STT_FILE {
                    asm_sym_elf_idx[mod_i][sym_k] = push_sym(
                        &mut syms, s.name.clone(), sym_info(STB_LOCAL, STT_FILE),
                        s.visibility & 3, Err(SHN_ABS), s.value, s.size,
                    );
                }
            }
        }

        let sec_sym_info = sym_info(STB_LOCAL, STT_SECTION);
        let mut func_sec_sym_ids: Vec<u32> = Vec::with_capacity(num_funcs);
        let mut func_idx_by_name: FxHashMap<&str, usize> = FxHashMap::default();
        for (f_idx, f) in self.funcs.iter().enumerate() {
            func_idx_by_name.entry(f.name.as_str()).or_insert(f_idx);
            func_sec_sym_ids.push(push_sym(&mut syms, String::new(), sec_sym_info, 0, Ok(func_sec_base + f_idx), 0, 0));
        }
        push_sym(&mut syms, String::new(), sec_sym_info, 0, Ok(rodata_str_sec_idx), 0, 0);
        for opt_sec in [rodata_obj_sec_idx, data_sec_idx, bss_sec_idx].into_iter().flatten() {
            push_sym(&mut syms, String::new(), sec_sym_info, 0, Ok(opt_sec), 0, 0);
        }

        let mut fatbin_sec_sym_idx: u32 = 0;
        for (k, opt_sec) in [fatbin_sec_idx, fatbin_seg_sec_idx, fatbin_mod_sec_idx].into_iter().enumerate() {
            let Some(sec) = opt_sec else { continue };
            let sid = push_sym(&mut syms, String::new(), sec_sym_info, 0, Ok(sec), 0, 0);
            if k == 0 {
                fatbin_sec_sym_idx = sid;
            }
        }

        let mut extra_sec_sym_ids: Vec<u32> = Vec::with_capacity(extra_sections.len());
        let mut extra_idx_by_name: FxHashMap<&str, usize> = FxHashMap::default();
        for (k, sec) in extra_sections.iter().enumerate() {
            extra_idx_by_name.entry(sec.name.as_str()).or_insert(k);
            extra_sec_sym_ids.push(push_sym(&mut syms, String::new(), sec_sym_info, 0, Ok(extra_sec_base + k), 0, 0));
        }

        let mut asm_sec_sym_ids: Vec<Vec<u32>> = self
            .asm_modules
            .iter()
            .map(|m| vec![0u32; m.sections.len()])
            .collect();
        for &(mod_i, si) in &kept_asm_secs {
            if asm_sec_needs_secsym[mod_i][si] && let Some(elf_sec) = asm_sec_elf_idx[mod_i][si] {
                asm_sec_sym_ids[mod_i][si] = push_sym(&mut syms, String::new(), sec_sym_info, 0, Ok(elf_sec), 0, 0);
            }
        }

        let mut rodata_str_sym_ids: Vec<u32> = Vec::with_capacity(self.rodata_entries.len());
        for (i, entry) in self.rodata_entries.iter().enumerate() {
            rodata_str_sym_ids.push(push_sym(
                &mut syms, format!(".LC{i}"), sym_info(STB_LOCAL, STT_OBJECT),
                0, Ok(rodata_str_sec_idx), entry.offset, entry.size,
            ));
        }

        // Pre-index defined symbols across host IR and `asm_modules` before resolving aliases / `.symver`.
        let mut defined_sym_meta: FxHashMap<String, (usize, u64, u64, u8, u8)> = FxHashMap::default();
        for (f_idx, f) in self.funcs.iter().enumerate() {
            defined_sym_meta.insert(
                f.name.clone(),
                (func_sec_base + f_idx, 0, f.code.len() as u64, STT_FUNC, map_linkage(f.linkage)),
            );
        }
        for pg in &placed_globals {
            defined_sym_meta.insert(
                pg.g.name.clone(),
                (pg.sec_idx, pg.offset, pg.g.size as u64, object_type(pg.g), map_linkage(pg.g.linkage)),
            );
        }
        for (mod_i, m) in self.asm_modules.iter().enumerate() {
            for s in &m.symbols {
                if matches!(s.name.as_str(), "" | "$x" | "$d")
                    || s.kind == STT_FILE
                    || s.name.starts_with(HOST_INLINE_ASM_STUB_PREFIX)
                {
                    continue;
                }
                if let AsSymbolSection::Section(si) = s.section
                    && let Some(elf_sec) = asm_sec_elf_idx[mod_i][si]
                {
                    let bind = map_as_binding(s.binding);
                    match defined_sym_meta.get_mut(&s.name) {
                        Some(existing) if existing.4 == STB_WEAK && bind == STB_GLOBAL => {
                            *existing = (elf_sec, s.value, s.size, s.kind, bind);
                        }
                        None => {
                            defined_sym_meta
                                .insert(s.name.clone(), (elf_sec, s.value, s.size, s.kind, bind));
                        }
                        Some(_) => {}
                    }
                }
            }
        }

        let mut resolved_local_aliases: Vec<(String, usize, u64, u64, u8, u8)> = Vec::new();
        let mut resolved_global_aliases: Vec<(String, u8, usize, u64, u64, u8, u8)> = Vec::new();
        let mut symver_undef_renames: FxHashMap<String, String> = FxHashMap::default();
        if !self.symbol_aliases.is_empty() {
            let alias_map: FxHashMap<&str, &HirSymbolAlias> = self
                .symbol_aliases
                .iter()
                .filter(|a| !a.is_symver)
                .map(|a| (a.alias_name.as_str(), a))
                .collect();
            let max_hops = alias_map.len() + 1;
            let mut planned_names: FxHashSet<String> = defined_sym_meta.keys().cloned().collect();

            for al in &self.symbol_aliases {
                let (mut cur_target, mut inherited_weak, mut resolved_meta) =
                    (al.target_name.as_str(), false, None);
                for _ in 0..max_hops {
                    if let Some(&meta) = defined_sym_meta.get(cur_target) {
                        resolved_meta = Some(meta);
                        break;
                    }
                    let Some(next_al) = alias_map.get(cur_target) else { break };
                    inherited_weak |= next_al.linkage == Some(SymLinkage::Weak);
                    cur_target = next_al.target_name.as_str();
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
                        Some(l) => map_linkage(l),
                        None if al.is_symver && (target_bind == STB_WEAK || inherited_weak) => STB_WEAK,
                        None => STB_GLOBAL,
                    };
                    let vis = if al.visibility != SymVisibility::Default {
                        al.visibility as u8
                    } else {
                        self.sym_visibilities.get(&emit_name).copied().unwrap_or_default() as u8
                    };
                    defined_sym_meta.insert(emit_name.clone(), (sec_idx, offset, size, st_type, bind));
                    if bind == STB_LOCAL {
                        resolved_local_aliases.push((emit_name, sec_idx, offset, size, st_type, vis));
                    } else {
                        resolved_global_aliases.push((emit_name, bind, sec_idx, offset, size, st_type, vis));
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

        for (f_idx, f) in self.funcs.iter().enumerate() {
            if f.linkage == SymLinkage::Local {
                let sid = push_sym(
                    &mut syms, f.name.clone(), sym_info(STB_LOCAL, STT_FUNC),
                    0, Ok(func_sec_base + f_idx), 0, f.code.len() as u64,
                );
                sym_index_by_name.insert(f.name.clone(), sid);
                defined_set.insert(f.name.clone());
            }
        }
        for pg in &placed_globals {
            if pg.g.linkage == SymLinkage::Local {
                let sid = push_sym(
                    &mut syms, pg.g.name.clone(), sym_info(STB_LOCAL, object_type(pg.g)),
                    0, Ok(pg.sec_idx), pg.offset, pg.g.size as u64,
                );
                sym_index_by_name.insert(pg.g.name.clone(), sid);
                defined_set.insert(pg.g.name.clone());
            }
        }
        for (emit_name, sec_idx, offset, size, st_type, vis) in resolved_local_aliases {
            let sid = push_sym(
                &mut syms, emit_name.clone(), sym_info(STB_LOCAL, st_type),
                vis, Ok(sec_idx), offset, size,
            );
            sym_index_by_name.insert(emit_name.clone(), sid);
            defined_set.insert(emit_name);
        }

        let conv_asm_sec = |mod_i: usize, sec: AsSymbolSection| -> Option<Result<usize, u16>> {
            match sec {
                AsSymbolSection::Undefined => None,
                AsSymbolSection::Absolute => Some(Err(SHN_ABS)),
                AsSymbolSection::Common => Some(Err(SHN_COMMON)),
                AsSymbolSection::Section(si) => asm_sec_elf_idx[mod_i][si].map(Ok),
            }
        };
        for (mod_i, m) in self.asm_modules.iter().enumerate() {
            for (sym_k, s) in m.symbols.iter().enumerate() {
                if s.kind == STT_FILE {
                    continue;
                }
                let is_iasm = s.section != AsSymbolSection::Undefined
                    && s.name.starts_with(HOST_INLINE_ASM_STUB_PREFIX);
                if s.binding != AsBinding::Local && !is_iasm {
                    continue;
                }
                if s.section == AsSymbolSection::Undefined {
                    if !s.name.is_empty() {
                        if let Some(&existing_sid) = sym_index_by_name.get(&s.name) {
                            asm_sym_elf_idx[mod_i][sym_k] = existing_sid;
                        } else if !defined_sym_meta.contains_key(&s.name) {
                            let sid = push_sym(
                                &mut syms, s.name.clone(), sym_info(STB_LOCAL, s.kind),
                                s.visibility & 3, Err(SHN_UNDEF), 0, 0,
                            );
                            asm_sym_elf_idx[mod_i][sym_k] = sid;
                        }
                    }
                    continue;
                }
                let Some(sec_opt) = conv_asm_sec(mod_i, s.section) else { continue };
                let sid = push_sym(
                    &mut syms, s.name.clone(), sym_info(STB_LOCAL, s.kind),
                    s.visibility & 3, sec_opt, s.value, s.size,
                );
                asm_sym_elf_idx[mod_i][sym_k] = sid;
                if is_iasm
                    || (!matches!(s.name.as_str(), "" | "$x" | "$d") && !defined_set.contains(&s.name))
                {
                    sym_index_by_name.insert(s.name.clone(), sid);
                    defined_set.insert(s.name.clone());
                }
            }
        }

        let fatbin_mod_bytes: Option<Vec<u8>> = self.embedded_fatbin.as_ref().and_then(|fb| {
            if !fb.rdc {
                return None;
            }
            let mut raw = fb.module_id.clone().unwrap_or_else(|| "_gpucc_rdc_mod".into()).into_bytes();
            if !raw.ends_with(&[0]) {
                raw.push(0);
            }
            Some(raw)
        });
        if let (Some(mod_sec), Some(mod_bytes)) = (fatbin_mod_sec_idx, &fatbin_mod_bytes) {
            push_sym(
                &mut syms, "__nv_module_id_str".into(), sym_info(STB_LOCAL, STT_OBJECT),
                0, Ok(mod_sec), 0, mod_bytes.len() as u64,
            );
        }
        if let (Some(seg_sec), Some(fb)) = (fatbin_seg_sec_idx, &self.embedded_fatbin) {
            let wrap_sid = push_sym(
                &mut syms, "__fatbinwrap".into(), sym_info(STB_LOCAL, STT_OBJECT),
                0, Ok(seg_sec), 0, 24,
            );
            sym_index_by_name.insert("__fatbinwrap".into(), wrap_sid);
            defined_set.insert("__fatbinwrap".into());
            if !fb.global_wrapper && !fb.wrapper_symbol.is_empty() && fb.wrapper_symbol != "__fatbinwrap" {
                let w_sid = push_sym(
                    &mut syms, fb.wrapper_symbol.clone(), sym_info(STB_LOCAL, STT_OBJECT),
                    0, Ok(seg_sec), 0, 24,
                );
                sym_index_by_name.insert(fb.wrapper_symbol.clone(), w_sid);
                defined_set.insert(fb.wrapper_symbol.clone());
            }
        }

        enum GroupSymSource {
            LocalSynthesized(u32),
            AsmSymbol(usize, usize),
            ByName(String),
        }
        let mut group_sym_sources: Vec<GroupSymSource> = Vec::with_capacity(asm_groups.len());
        for (gi, (mod_i, sig)) in asm_groups.iter().enumerate() {
            if let Some(pos) = self.asm_modules[*mod_i].symbols.iter().position(|s| &s.name == sig) {
                group_sym_sources.push(GroupSymSource::AsmSymbol(*mod_i, pos));
            } else if defined_sym_meta.contains_key(sig) {
                group_sym_sources.push(GroupSymSource::ByName(sig.clone()));
            } else {
                let sid = push_sym(
                    &mut syms, sig.clone(), sym_info(STB_LOCAL, STT_NOTYPE),
                    0, Ok(asm_group_sec_base + gi), 0, 0,
                );
                group_sym_sources.push(GroupSymSource::LocalSynthesized(sid));
            }
        }

        let first_non_local_sym: u32 = syms.len() as u32;

        // --- PART B: `STB_GLOBAL` / `STB_WEAK` (`>= sh_info`) ---
        for (f_idx, f) in self.funcs.iter().enumerate() {
            if f.linkage == SymLinkage::Local {
                continue;
            }
            let vis = self.sym_visibilities.get(&f.name).copied().unwrap_or_default() as u8;
            let sid = push_sym(
                &mut syms, f.name.clone(), sym_info(map_linkage(f.linkage), STT_FUNC),
                vis, Ok(func_sec_base + f_idx), 0, f.code.len() as u64,
            );
            sym_index_by_name.insert(f.name.clone(), sid);
            defined_set.insert(f.name.clone());
        }
        for pg in &placed_globals {
            if pg.g.linkage == SymLinkage::Local {
                continue;
            }
            let vis = self.sym_visibilities.get(&pg.g.name).copied().unwrap_or_default() as u8;
            let sid = push_sym(
                &mut syms, pg.g.name.clone(), sym_info(map_linkage(pg.g.linkage), object_type(pg.g)),
                vis, Ok(pg.sec_idx), pg.offset, pg.g.size as u64,
            );
            sym_index_by_name.insert(pg.g.name.clone(), sid);
            defined_set.insert(pg.g.name.clone());
        }
        for (emit_name, bind, sec_idx, offset, size, st_type, vis) in resolved_global_aliases {
            let sid = push_sym(
                &mut syms, emit_name.clone(), sym_info(bind, st_type),
                vis, Ok(sec_idx), offset, size,
            );
            sym_index_by_name.insert(emit_name.clone(), sid);
            defined_set.insert(emit_name);
        }

        for (mod_i, m) in self.asm_modules.iter().enumerate() {
            for (sym_k, s) in m.symbols.iter().enumerate() {
                if s.binding == AsBinding::Local
                    || s.section == AsSymbolSection::Undefined
                    || s.name.starts_with(HOST_INLINE_ASM_STUB_PREFIX)
                {
                    continue;
                }
                let Some(sec_opt) = conv_asm_sec(mod_i, s.section) else { continue };
                let bind = map_as_binding(s.binding);
                let vis = if s.visibility != 0 {
                    s.visibility & 3
                } else {
                    self.sym_visibilities.get(&s.name).copied().unwrap_or_default() as u8
                };
                if defined_set.contains(&s.name)
                    && let Some(&existing_idx) = sym_index_by_name.get(&s.name)
                    && existing_idx >= first_non_local_sym
                {
                    let slot = &mut syms[existing_idx as usize];
                    if (slot.1.st_info >> 4) == STB_WEAK && bind == STB_GLOBAL {
                        let (shndx, xsh) = match sec_opt {
                            Ok(sec_ndx) => encode_shndx(sec_ndx),
                            Err(sp) => (sp, 0),
                        };
                        slot.1 = sym64(0, sym_info(bind, s.kind), vis, shndx, s.value, s.size);
                        slot.2 = xsh;
                    }
                    asm_sym_elf_idx[mod_i][sym_k] = existing_idx;
                    continue;
                }
                let sid = push_sym(
                    &mut syms, s.name.clone(), sym_info(bind, s.kind),
                    vis, sec_opt, s.value, s.size,
                );
                asm_sym_elf_idx[mod_i][sym_k] = sid;
                sym_index_by_name.insert(s.name.clone(), sid);
                defined_set.insert(s.name.clone());
            }
        }

        if let (Some(seg_sec), Some(fb)) = (fatbin_seg_sec_idx, &self.embedded_fatbin)
            && fb.global_wrapper
            && !fb.wrapper_symbol.is_empty()
        {
            let sid = push_sym(
                &mut syms, fb.wrapper_symbol.clone(), sym_info(STB_GLOBAL, STT_OBJECT),
                0, Ok(seg_sec), 0, 24,
            );
            sym_index_by_name.insert(fb.wrapper_symbol.clone(), sid);
            defined_set.insert(fb.wrapper_symbol.clone());
        }

        let mut all_externs: Vec<(String, u8, u8, bool)> = Vec::new();
        let mut seen_externs: FxHashMap<String, usize> = FxHashMap::default();
        let mut record_undef = |name: &str, kind: u8, vis: u8, is_weak: bool| {
            if defined_set.contains(name) {
                return;
            }
            if let Some(&pos) = seen_externs.get(name) {
                if kind != STT_NOTYPE && all_externs[pos].1 == STT_NOTYPE {
                    all_externs[pos].1 = kind;
                }
                if vis != 0 && all_externs[pos].2 == 0 {
                    all_externs[pos].2 = vis;
                }
                all_externs[pos].3 &= is_weak;
            } else {
                seen_externs.insert(name.to_string(), all_externs.len());
                all_externs.push((name.to_string(), kind, vis, is_weak));
            }
        };

        for ext in &self.externs {
            record_undef(ext, STT_NOTYPE, 0, self.weak_externs.contains(ext));
        }
        for g in self.globals.iter().filter(|g| g.section.is_extern()) {
            let kind = if g.section.is_tls() { STT_TLS } else { STT_NOTYPE };
            record_undef(&g.name, kind, 0, self.weak_externs.contains(&g.name));
        }
        for f in &self.funcs {
            for r in &f.relocs {
                if let RelocTarget::Symbol(ref s) = r.target {
                    record_undef(s, STT_NOTYPE, 0, self.weak_externs.contains(s));
                }
            }
        }
        for (_, s, _) in &data_relocs {
            record_undef(s, STT_NOTYPE, 0, self.weak_externs.contains(s));
        }
        if has_init_array {
            for ctor in &self.init_array_funcs {
                record_undef(ctor, STT_NOTYPE, 0, self.weak_externs.contains(ctor));
            }
        }
        for sec in extra_sections {
            for r in &sec.relocs {
                if let ExtraRelocTarget::Symbol(ref s) = r.target {
                    record_undef(s, STT_NOTYPE, 0, self.weak_externs.contains(s));
                }
            }
        }
        for (mod_i, m) in self.asm_modules.iter().enumerate() {
            for (sym_k, s) in m.symbols.iter().enumerate() {
                if s.section == AsSymbolSection::Undefined
                    && !s.name.is_empty()
                    && asm_sym_elf_idx[mod_i][sym_k] == 0
                {
                    record_undef(
                        &s.name, s.kind, s.visibility & 3,
                        s.binding == AsBinding::Weak || self.weak_externs.contains(&s.name),
                    );
                }
            }
        }

        for (ext, kind, asm_vis, is_weak) in &all_externs {
            if defined_set.contains(ext) || sym_index_by_name.contains_key(ext) {
                continue;
            }
            let label = symver_undef_renames.get(ext).map_or(ext.as_str(), String::as_str);
            let bind = if *is_weak { STB_WEAK } else { STB_GLOBAL };
            let vis = if *asm_vis != 0 {
                *asm_vis
            } else {
                self.sym_visibilities.get(ext).copied().unwrap_or_default() as u8
            };
            let sid = push_sym(&mut syms, label.to_string(), sym_info(bind, *kind), vis, Err(SHN_UNDEF), 0, 0);
            sym_index_by_name.insert(ext.clone(), sid);
        }

        for (mod_i, m) in self.asm_modules.iter().enumerate() {
            for (sym_k, s) in m.symbols.iter().enumerate() {
                if s.section == AsSymbolSection::Undefined
                    && !s.name.is_empty()
                    && asm_sym_elf_idx[mod_i][sym_k] == 0
                {
                    asm_sym_elf_idx[mod_i][sym_k] = sym_index_by_name[&s.name];
                }
            }
        }

        let need_symtab_shndx = syms.iter().any(|&(_, _, xsh)| xsh != 0);
        let strtab_sec_idx = symtab_sec_idx + 1 + usize::from(need_symtab_shndx);
        let rela_sec_base = strtab_sec_idx + 1;

        let mut strtab = Strtab::new();
        let mut xindex_words: Vec<U32<LE>> = Vec::with_capacity(if need_symtab_shndx { syms.len() } else { 0 });
        let raw_syms: Vec<Sym64<LE>> = syms
            .into_iter()
            .map(|(nm, mut sym, xsh)| {
                sym.st_name = U32::new(LE, strtab.add(&nm));
                if need_symtab_shndx {
                    xindex_words.push(U32::new(LE, xsh));
                }
                sym
            })
            .collect();
        let symtab_bytes = bytes_of_slice(&raw_syms).to_vec();

        // 6. Build all `Rela64<LE>` and `SHT_GROUP` payloads via `object::pod`.
        let funcs_with_relocs: Vec<usize> = (0..num_funcs)
            .filter(|&i| !self.funcs[i].relocs.is_empty())
            .collect();
        let has_rela_data = !data_relocs.is_empty();
        let asm_rela_sec_base = rela_sec_base
            + funcs_with_relocs.len()
            + usize::from(has_rela_data)
            + usize::from(has_init_array)
            + usize::from(has_fatbin)
            + extras_with_relocs.len();
        let mut asm_rela_elf_idx: Vec<Option<usize>> = vec![None; kept_asm_secs.len()];
        for (j, &kept_k) in asm_secs_with_relocs.iter().enumerate() {
            asm_rela_elf_idx[kept_k] = Some(asm_rela_sec_base + j);
        }

        let make_rela = |offset: u64, sym_idx: u32, r_type: u32, addend: i64| Rela64 {
            r_offset: U64::new(LE, offset),
            r_info: U64::new(LE, ((sym_idx as u64) << 32) | (r_type as u64)),
            r_addend: I64::new(LE, addend),
        };

        let rela_payloads: Vec<Vec<u8>> = funcs_with_relocs
            .iter()
            .map(|&f_idx| {
                let relas: Vec<Rela64<LE>> = self.funcs[f_idx]
                    .relocs
                    .iter()
                    .map(|r| {
                        let sym_idx = match &r.target {
                            RelocTarget::Symbol(name) => sym_index_by_name[name],
                            RelocTarget::RodataString(id) => rodata_str_sym_ids[*id as usize],
                        };
                        make_rela(r.offset, sym_idx, r.r_type, r.addend)
                    })
                    .collect();
                bytes_of_slice(&relas).to_vec()
            })
            .collect();

        let rela_data_payload = if has_rela_data {
            let relas: Vec<Rela64<LE>> = data_relocs
                .iter()
                .map(|(off, name, add)| make_rela(*off, sym_index_by_name[name], abs64_r_type, *add))
                .collect();
            bytes_of_slice(&relas).to_vec()
        } else {
            Vec::new()
        };

        let init_array_rela_bytes = if has_init_array {
            let relas: Vec<Rela64<LE>> = self
                .init_array_funcs
                .iter()
                .enumerate()
                .map(|(i, c)| make_rela((i as u64) * 8, sym_index_by_name[c], abs64_r_type, 0))
                .collect();
            bytes_of_slice(&relas).to_vec()
        } else {
            Vec::new()
        };

        let fatbin_seg_rela_bytes = if has_fatbin {
            bytes_of(&make_rela(8, fatbin_sec_sym_idx, abs64_r_type, 0)).to_vec()
        } else {
            Vec::new()
        };

        let extra_rela_payloads: Vec<Vec<u8>> = extras_with_relocs
            .iter()
            .map(|&k| {
                let relas: Vec<Rela64<LE>> = extra_sections[k]
                    .relocs
                    .iter()
                    .map(|r| {
                        let sym_idx = match &r.target {
                            ExtraRelocTarget::Symbol(name) => sym_index_by_name[name],
                            ExtraRelocTarget::FuncSection(name) => {
                                func_sec_sym_ids[func_idx_by_name[name.as_str()]]
                            }
                            ExtraRelocTarget::Section(name) => {
                                extra_sec_sym_ids[extra_idx_by_name[name.as_str()]]
                            }
                        };
                        make_rela(r.offset, sym_idx, r.r_type, r.addend)
                    })
                    .collect();
                bytes_of_slice(&relas).to_vec()
            })
            .collect();

        let asm_rela_payloads: Vec<Vec<u8>> = asm_secs_with_relocs
            .iter()
            .map(|&kept_k| {
                let (mod_i, si) = kept_asm_secs[kept_k];
                let relas: Vec<Rela64<LE>> = self.asm_modules[mod_i].sections[si]
                    .relocs
                    .iter()
                    .map(|r| {
                        let sym_idx = match r.target {
                            AsRelocTarget::Symbol(sk) => asm_sym_elf_idx[mod_i][sk],
                            AsRelocTarget::Section(ck) => asm_sec_sym_ids[mod_i][ck],
                        };
                        make_rela(r.offset, sym_idx, r.rtype, r.addend)
                    })
                    .collect();
                bytes_of_slice(&relas).to_vec()
            })
            .collect();

        let mut asm_group_payloads: Vec<(u32, Vec<u8>)> = Vec::with_capacity(asm_groups.len());
        for (gi, (mod_i, sig)) in asm_groups.iter().enumerate() {
            let mut words = vec![U32::new(LE, GRP_COMDAT)];
            for (kept_k, &(km, ksi)) in kept_asm_secs.iter().enumerate() {
                if km == *mod_i && self.asm_modules[km].sections[ksi].group.as_deref() == Some(sig) {
                    words.push(U32::new(LE, (asm_sec_base + kept_k) as u32));
                    if let Some(r_elf) = asm_rela_elf_idx[kept_k] {
                        words.push(U32::new(LE, r_elf as u32));
                    }
                }
            }
            let sig_sym_idx = match &group_sym_sources[gi] {
                GroupSymSource::LocalSynthesized(sid) => *sid,
                GroupSymSource::AsmSymbol(mi, si) => asm_sym_elf_idx[*mi][*si],
                GroupSymSource::ByName(name) => sym_index_by_name[name],
            };
            asm_group_payloads.push((sig_sym_idx, bytes_of_slice(&words).to_vec()));
        }

        // 7. Assemble `(SectionHeader64<LE>, Vec<u8>)` table and serialize via `object::pod`.
        let mut shstr = Strtab::new();
        let mut shdrs: Vec<(SectionHeader64<LE>, Vec<u8>)> =
            Vec::with_capacity(asm_rela_sec_base + asm_secs_with_relocs.len() + 2);
        shdrs.push((shdr64(0, SHT_NULL, 0, 0, 0, 0, 0, 0), Vec::new()));

        for f in &self.funcs {
            let nm = shstr.add(&format!(".text.{}", f.name));
            shdrs.push((
                shdr64(nm, SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 0, 0, 16, 0, f.code.len() as u64),
                f.code.clone(),
            ));
        }

        let (str_flags, str_entsize) = if self.rodata_has_embedded_nul {
            (SHF_ALLOC, 0)
        } else {
            (SHF_ALLOC | SHF_MERGE | SHF_STRINGS, 1)
        };
        let nm_rstr = shstr.add(".rodata.str1.1");
        shdrs.push((
            shdr64(nm_rstr, SHT_PROGBITS, str_flags, 0, 0, 1, str_entsize, self.rodata_str.len() as u64),
            self.rodata_str.clone(),
        ));

        if rodata_obj_sec_idx.is_some() {
            let (nm, sz) = (shstr.add(".rodata"), rodata_obj_bytes.len() as u64);
            shdrs.push((shdr64(nm, SHT_PROGBITS, SHF_ALLOC, 0, 0, rodata_obj_align, 0, sz), rodata_obj_bytes));
        }
        if data_sec_idx.is_some() {
            let (nm, sz) = (shstr.add(".data"), data_bytes.len() as u64);
            shdrs.push((shdr64(nm, SHT_PROGBITS, SHF_ALLOC | SHF_WRITE, 0, 0, data_align, 0, sz), data_bytes));
        }
        if bss_sec_idx.is_some() {
            let nm = shstr.add(".bss");
            shdrs.push((shdr64(nm, SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 0, 0, bss_align, 0, bss_size), Vec::new()));
        }
        if has_init_array {
            let (nm, sz) = (shstr.add(".init_array"), (self.init_array_funcs.len() as u64) * 8);
            shdrs.push((shdr64(nm, SHT_INIT_ARRAY, SHF_ALLOC | SHF_WRITE, 0, 0, 8, 8, sz), vec![0u8; sz as usize]));
        }

        if let Some(fb) = &self.embedded_fatbin {
            let nm_fb = shstr.add(if fb.rdc { "__nv_relfatbin" } else { ".nv_fatbin" });
            shdrs.push((
                shdr64(nm_fb, SHT_PROGBITS, SHF_ALLOC | SHF_GNU_RETAIN, 0, 0, 8, 0, fb.fatbin_bytes.len() as u64),
                fb.fatbin_bytes.clone(),
            ));
            if let Some(mod_bytes) = fatbin_mod_bytes {
                let (nm_mod, sz) = (shstr.add("__nv_module_id"), mod_bytes.len() as u64);
                shdrs.push((shdr64(nm_mod, SHT_PROGBITS, SHF_ALLOC | SHF_GNU_RETAIN, 0, 0, 32, 0, sz), mod_bytes));
            }
            let nm_seg = shstr.add(".nvFatBinSegment");
            let mut wrapper = vec![0u8; 24];
            wrapper[0..4].copy_from_slice(&FATBINC_MAGIC.to_le_bytes());
            wrapper[4..8].copy_from_slice(&FATBINC_VERSION.to_le_bytes());
            shdrs.push((shdr64(nm_seg, SHT_PROGBITS, SHF_ALLOC | SHF_WRITE | SHF_GNU_RETAIN, 0, 0, 8, 0, 24), wrapper));
        }

        for (idx, sec) in extra_sections.iter().enumerate() {
            let size = tls_sizes.get(idx).copied().unwrap_or(sec.bytes.len() as u64);
            let entsize = if matches!(sec.sh_type, SHT_INIT_ARRAY | SHT_FINI_ARRAY) { 8 } else { 0 };
            let nm = shstr.add(&sec.name);
            shdrs.push((
                shdr64(nm, sec.sh_type, sec.sh_flags, 0, 0, sec.align.max(1), entsize, size),
                sec.bytes.clone(),
            ));
        }
        for (sig_sym_idx, grp_bytes) in asm_group_payloads {
            let (nm, sz) = (shstr.add(".group"), grp_bytes.len() as u64);
            shdrs.push((shdr64(nm, SHT_GROUP, 0, symtab_sec_idx as u32, sig_sym_idx, 4, 4, sz), grp_bytes));
        }
        for &(mod_i, si) in &kept_asm_secs {
            let s = &self.asm_modules[mod_i].sections[si];
            let sz = if s.kind == SHT_NOBITS { s.size } else { s.data.len() as u64 };
            let nm = shstr.add(&s.name);
            shdrs.push((shdr64(nm, s.kind, s.flags, 0, 0, s.align.max(1), s.entsize, sz), s.data.clone()));
        }

        let nm_gnustack = shstr.add(".note.GNU-stack");
        shdrs.push((shdr64(nm_gnustack, SHT_PROGBITS, gnustack_flags, 0, 0, 1, 0, 0), Vec::new()));
        debug_assert_eq!(shdrs.len(), symtab_sec_idx);

        let nm_symtab = shstr.add(".symtab");
        shdrs.push((
            shdr64(
                nm_symtab, SHT_SYMTAB, 0, strtab_sec_idx as u32, first_non_local_sym,
                8, size_of::<Sym64<LE>>() as u64, symtab_bytes.len() as u64,
            ),
            symtab_bytes,
        ));
        if need_symtab_shndx {
            let (nm_xndx, xndx_bytes) = (shstr.add(".symtab_shndx"), bytes_of_slice(&xindex_words).to_vec());
            shdrs.push((
                shdr64(nm_xndx, SHT_SYMTAB_SHNDX, 0, symtab_sec_idx as u32, 0, 4, 4, xndx_bytes.len() as u64),
                xndx_bytes,
            ));
        }
        let nm_strtab = shstr.add(".strtab");
        shdrs.push((shdr64(nm_strtab, SHT_STRTAB, 0, 0, 0, 1, 0, strtab.data.len() as u64), strtab.data));

        let rela_ent = size_of::<Rela64<LE>>() as u64;
        let sym_link = symtab_sec_idx as u32;
        for (&f_idx, rbytes) in funcs_with_relocs.iter().zip(rela_payloads) {
            let (nm, sz) = (shstr.add(&format!(".rela.text.{}", self.funcs[f_idx].name)), rbytes.len() as u64);
            shdrs.push((shdr64(nm, SHT_RELA, SHF_INFO_LINK, sym_link, (func_sec_base + f_idx) as u32, 8, rela_ent, sz), rbytes));
        }
        if let (true, Some(d_sec)) = (has_rela_data, data_sec_idx) {
            let (nm, sz) = (shstr.add(".rela.data"), rela_data_payload.len() as u64);
            shdrs.push((shdr64(nm, SHT_RELA, SHF_INFO_LINK, sym_link, d_sec as u32, 8, rela_ent, sz), rela_data_payload));
        }
        if let Some(ia_sec) = init_array_sec_idx {
            let (nm, sz) = (shstr.add(".rela.init_array"), init_array_rela_bytes.len() as u64);
            shdrs.push((shdr64(nm, SHT_RELA, SHF_INFO_LINK, sym_link, ia_sec as u32, 8, rela_ent, sz), init_array_rela_bytes));
        }
        if let Some(seg_sec) = fatbin_seg_sec_idx {
            let (nm, sz) = (shstr.add(".rela.nvFatBinSegment"), fatbin_seg_rela_bytes.len() as u64);
            shdrs.push((shdr64(nm, SHT_RELA, SHF_INFO_LINK, sym_link, seg_sec as u32, 8, rela_ent, sz), fatbin_seg_rela_bytes));
        }
        for (&k, rbytes) in extras_with_relocs.iter().zip(extra_rela_payloads) {
            let (nm, sz) = (shstr.add(&format!(".rela{}", extra_sections[k].name)), rbytes.len() as u64);
            shdrs.push((shdr64(nm, SHT_RELA, SHF_INFO_LINK, sym_link, (extra_sec_base + k) as u32, 8, rela_ent, sz), rbytes));
        }
        for (&kept_k, rbytes) in asm_secs_with_relocs.iter().zip(asm_rela_payloads) {
            let (mod_i, si) = kept_asm_secs[kept_k];
            let s = &self.asm_modules[mod_i].sections[si];
            let (nm, sz) = (shstr.add(&format!(".rela{}", s.name)), rbytes.len() as u64);
            shdrs.push((
                shdr64(nm, SHT_RELA, SHF_INFO_LINK | (s.flags & SHF_GROUP), sym_link, (asm_sec_base + kept_k) as u32, 8, rela_ent, sz),
                rbytes,
            ));
        }

        let nm_shstr = shstr.add(".shstrtab");
        let shstr_data = shstr.data;
        shdrs.push((shdr64(nm_shstr, SHT_STRTAB, 0, 0, 0, 1, 0, shstr_data.len() as u64), shstr_data));

        let mut out = vec![0u8; size_of::<FileHeader64<LE>>()];
        let mut raw_shdrs: Vec<SectionHeader64<LE>> = Vec::with_capacity(shdrs.len());
        for (mut sh, payload) in shdrs {
            let ty = sh.sh_type.get(LE);
            let align = sh.sh_addralign.get(LE).max(1) as usize;
            if ty != SHT_NULL {
                align_vec(&mut out, align);
                sh.sh_offset = U64::new(LE, out.len() as u64);
            }
            if ty != SHT_NULL && ty != SHT_NOBITS {
                out.extend_from_slice(&payload);
            }
            raw_shdrs.push(sh);
        }

        let total_shdrs = raw_shdrs.len();
        let shstr_idx = total_shdrs - 1;
        let e_shnum = if total_shdrs >= SHN_LORESERVE as usize {
            raw_shdrs[0].sh_size = U64::new(LE, total_shdrs as u64);
            0
        } else {
            total_shdrs as u16
        };
        let e_shstrndx = if shstr_idx >= SHN_LORESERVE as usize {
            raw_shdrs[0].sh_link = U32::new(LE, shstr_idx as u32);
            SHN_XINDEX
        } else {
            shstr_idx as u16
        };

        align_vec(&mut out, 8);
        let shoff = out.len() as u64;
        out.extend_from_slice(bytes_of_slice(&raw_shdrs));

        let ehdr = FileHeader64 {
            e_ident: Ident {
                magic: ELFMAG,
                class: ELFCLASS64,
                data: ELFDATA2LSB,
                version: EV_CURRENT,
                os_abi: if has_fatbin { ELFOSABI_GNU } else { ELFOSABI_NONE },
                abi_version: 0,
                padding: [0; 7],
            },
            e_type: U16::new(LE, ET_REL),
            e_machine: U16::new(LE, self.machine),
            e_version: U32::new(LE, EV_CURRENT as u32),
            e_entry: U64::new(LE, 0),
            e_phoff: U64::new(LE, 0),
            e_shoff: U64::new(LE, shoff),
            e_flags: U32::new(LE, 0),
            e_ehsize: U16::new(LE, size_of::<FileHeader64<LE>>() as u16),
            e_phentsize: U16::new(LE, 0),
            e_phnum: U16::new(LE, 0),
            e_shentsize: U16::new(LE, size_of::<SectionHeader64<LE>>() as u16),
            e_shnum: U16::new(LE, e_shnum),
            e_shstrndx: U16::new(LE, e_shstrndx),
        };
        out[..size_of::<FileHeader64<LE>>()].copy_from_slice(bytes_of(&ehdr));
        out
    }
}

struct Strtab {
    data: Vec<u8>,
    seen: FxHashMap<String, u32>,
}

impl Strtab {
    fn new() -> Self {
        Self { data: vec![0], seen: FxHashMap::default() }
    }

    fn add(&mut self, s: &str) -> u32 {
        if s.is_empty() {
            return 0;
        }
        if let Some(&off) = self.seen.get(s) {
            return off;
        }
        let off = self.data.len() as u32;
        self.data.extend_from_slice(s.as_bytes());
        self.data.push(0);
        self.seen.insert(s.to_string(), off);
        off
    }
}

#[inline]
fn map_linkage(l: SymLinkage) -> u8 {
    match l {
        SymLinkage::Local => STB_LOCAL,
        SymLinkage::Global => STB_GLOBAL,
        SymLinkage::Weak => STB_WEAK,
    }
}

#[inline]
fn map_as_binding(b: AsBinding) -> u8 {
    match b {
        AsBinding::Local => STB_LOCAL,
        AsBinding::Global => STB_GLOBAL,
        AsBinding::Weak => STB_WEAK,
    }
}

#[inline]
fn sym_info(bind: u8, stype: u8) -> u8 {
    (bind << 4) | (stype & 0xf)
}

#[inline]
fn encode_shndx(sec_ndx: usize) -> (u16, u32) {
    if sec_ndx >= SHN_LORESERVE as usize {
        (SHN_XINDEX, sec_ndx as u32)
    } else {
        (sec_ndx as u16, 0)
    }
}

#[inline]
fn sym64(name: u32, info: u8, other: u8, shndx: u16, value: u64, size: u64) -> Sym64<LE> {
    Sym64 {
        st_name: U32::new(LE, name),
        st_info: info,
        st_other: other,
        st_shndx: U16::new(LE, shndx),
        st_value: U64::new(LE, value),
        st_size: U64::new(LE, size),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn shdr64(
    name: u32,
    ty: u32,
    flags: u64,
    link: u32,
    info: u32,
    align: u64,
    entsize: u64,
    size: u64,
) -> SectionHeader64<LE> {
    SectionHeader64 {
        sh_name: U32::new(LE, name),
        sh_type: U32::new(LE, ty),
        sh_flags: U64::new(LE, flags),
        sh_addr: U64::new(LE, 0),
        sh_offset: U64::new(LE, 0),
        sh_size: U64::new(LE, size),
        sh_link: U32::new(LE, link),
        sh_info: U32::new(LE, info),
        sh_addralign: U64::new(LE, align),
        sh_entsize: U64::new(LE, entsize),
    }
}

#[inline]
fn align_vec(v: &mut Vec<u8>, align: usize) {
    let rem = v.len() % align;
    if rem != 0 {
        v.resize(v.len() + (align - rem), 0);
    }
}
