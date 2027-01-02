//! Unified standard ELF64 relocatable object (`.o`) emitter for `EM_AARCH64` (`183`) and
//! `EM_X86_64` (`62`) backed by [`object::write::elf::Writer`] and direct structured
//! [`gpucc_as::Module`] fusion (zero post-hoc ELF64 binary surgery).

use std::borrow::Cow;
use std::collections::{BTreeMap, hash_map::Entry};
use std::mem::size_of;
use std::ops::Range;

use gpucc_as::{
    Binding as AsBinding, Module as AssembledModule, RelocTarget as AsRelocTarget,
    SymbolSection as AsSymbolSection,
};
use object::Endianness;
use object::elf::{
    ELFOSABI_GNU, ELFOSABI_NONE, EM_AARCH64, EM_X86_64, ET_REL, R_AARCH64_ABS64, R_X86_64_64,
    Rela64, SHN_ABS, SHN_COMMON, SHN_UNDEF, SHT_FINI_ARRAY, SHT_INIT_ARRAY, SHT_NOBITS,
    SHT_PROGBITS, SHT_RELA, STB_GLOBAL, STB_LOCAL, STB_WEAK, STT_FILE, STT_FUNC, STT_NOTYPE,
    STT_OBJECT, STT_SECTION, STT_TLS,
};
use object::write::StringId;
use object::write::elf::{FileHeader, Rel, SectionHeader, SectionIndex, Sym, SymbolIndex, Writer};
use rustc_hash::{FxHashMap, FxHashSet};

use gpucc_ir::mir::{
    EmbeddedFatbin, GlobalSectionKind, HOST_INLINE_ASM_STUB_PREFIX, InitFiniEntry, MirGlobalVar,
    MirModule, SymLinkage, SymVisibility, SymbolAlias, TlsModel,
};

/// Select once per object, not per `SymbolAddr`. A PIC object may become a
/// dlopen'd DSO, even for internal definitions. The linker can relax the
/// descriptor sequence when this is actually an executable.
pub(crate) fn tls_models(module: &MirModule, pic: bool) -> FxHashMap<&str, TlsModel> {
    let mut models = FxHashMap::default();
    for g in &module.globals {
        if g.section.is_tls() {
            let model = if pic {
                TlsModel::Descriptor
            } else if g.section.is_extern() {
                TlsModel::InitialExec
            } else {
                TlsModel::LocalExec
            };
            models.insert(g.name.as_str(), model);
        }
    }
    // An alias is a definition even though its source declaration was extern.
    if !models.is_empty() {
        loop {
            let count = models.len();
            for alias in &module.symbol_aliases {
                if !alias.is_symver
                    && let Some(&model) = models.get(alias.target_name.as_str())
                {
                    models.insert(alias.alias_name.as_str(), model);
                }
            }
            if count == models.len() {
                break;
            }
        }
    }
    models
}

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

#[derive(Clone, Debug)]
struct RodataStrEntry {
    offset: u64,
    size: u64,
}

struct PendingSym<'a> {
    name: &'a str,
    info: u8,
    other: u8,
    section: Option<SectionIndex>,
    shndx: u16,
    value: u64,
    size: u64,
}

enum PreSymtabSec<'a> {
    Regular {
        name: Cow<'a, str>,
        sh_type: u32,
        sh_flags: u64,
        align: u64,
        entsize: u64,
        sh_size: u64,
        bytes: Option<Cow<'a, [u8]>>,
    },
    ComdatGroup {
        group_idx: usize,
    },
}

struct PlannedRela<'a> {
    name: Cow<'a, str>,
    target_sec: SectionIndex,
    extra_flags: u64,
    relocs: Range<usize>,
}

/// Builder for a standard Linux ELF64 `.o` relocatable object file.
#[derive(Clone, Debug)]
pub struct Elf64ObjectBuilder {
    pub machine: u16,
    pub rodata_str: Vec<u8>,
    rodata_entries: Vec<RodataStrEntry>,
    rodata_has_embedded_nul: bool,
    pub funcs: Vec<FuncSection>,
    pub globals: Vec<MirGlobalVar>,
    pub data_sections: bool,
    pub externs: Vec<String>,
    pub init_array_funcs: Vec<String>,
    pub ctors: Vec<InitFiniEntry>,
    pub dtors: Vec<InitFiniEntry>,
    pub symbol_aliases: Vec<SymbolAlias>,
    pub sym_visibilities: FxHashMap<String, SymVisibility>,
    pub embedded_fatbin: Option<EmbeddedFatbin>,
    pub extra_sections: Vec<ExtraSection>,
    pub weak_externs: FxHashSet<String>,
    pub asm_modules: Vec<AssembledModule>,
}

/// The public builder can own all of these inputs. Host codegen can instead borrow
/// them from the MIR and optional assembler module for the duration of serialization.
struct ElfInputs<'a> {
    globals: &'a [MirGlobalVar],
    externs: Vec<&'a str>,
    init_array_funcs: &'a [String],
    ctors: &'a [InitFiniEntry],
    dtors: &'a [InitFiniEntry],
    symbol_aliases: &'a [SymbolAlias],
    sym_visibilities: FxHashMap<&'a str, SymVisibility>,
    weak_externs: FxHashSet<&'a str>,
    embedded_fatbin: Option<&'a EmbeddedFatbin>,
    asm_modules: &'a [AssembledModule],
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
            sym_visibilities: FxHashMap::default(),
            embedded_fatbin: None,
            extra_sections: Vec::new(),
            weak_externs: FxHashSet::default(),
            asm_modules: Vec::new(),
        }
    }

    /// Shared setup for both host backends. MIR vectors determine declaration order;
    /// name tables (including those imported from the frontend) are lookup-only.
    pub(crate) fn for_mir<'a>(
        machine: u16,
        module: &'a MirModule,
        asm_module: Option<&'a AssembledModule>,
        emit_freestanding_start: bool,
    ) -> (Self, FxHashSet<&'a str>) {
        let mut obj = Self::new(machine);
        obj.data_sections = module.data_sections;
        obj.funcs = Vec::with_capacity(module.funcs.len() + usize::from(emit_freestanding_start));
        obj.rodata_entries = Vec::with_capacity(module.rodata_strings.len());
        // Unwind lowering checks for existing DW.ref globals and may append new ones.
        if module.unwind_tables {
            obj.globals = module.globals.clone();
        }

        let mut local_syms: FxHashSet<&str> = FxHashSet::default();
        for f in &module.funcs {
            if f.linkage == SymLinkage::Local {
                local_syms.insert(f.name.as_str());
            }
        }
        for g in &module.globals {
            if !g.section.is_extern() && g.linkage == SymLinkage::Local {
                local_syms.insert(g.name.as_str());
            }
        }
        for al in &module.symbol_aliases {
            if !al.is_symver && al.linkage == Some(SymLinkage::Local) {
                local_syms.insert(al.alias_name.as_str());
            }
        }
        if let Some(asm_mod) = asm_module {
            for s in &asm_mod.symbols {
                if s.section != gpucc_as::SymbolSection::Undefined
                    && (s.binding == gpucc_as::Binding::Local
                        || s.name.starts_with(HOST_INLINE_ASM_STUB_PREFIX))
                {
                    local_syms.insert(s.name.as_str());
                }
            }
            obj.check_asm_machine(asm_mod);
        }
        (obj, local_syms)
    }

    #[inline]
    pub fn abs64_reloc_type(&self) -> u32 {
        if self.machine == EM_AARCH64 { R_AARCH64_ABS64 } else { R_X86_64_64 }
    }

    pub fn add_rodata_cstr(&mut self, s: &str) -> u32 {
        let off = self.rodata_str.len() as u64;
        let bytes = gpucc_ir::mir::string_literal_bytes(s);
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

    pub fn push_global(&mut self, global: MirGlobalVar) {
        self.globals.push(global);
    }

    fn check_asm_machine(&self, module: &AssembledModule) {
        let mod_machine = match module.arch {
            gpucc_as::Arch::Aarch64 => EM_AARCH64,
            gpucc_as::Arch::X86_64 => EM_X86_64,
        };
        assert_eq!(self.machine, mod_machine, "AssembledModule e_machine mismatch");
    }

    pub fn add_asm_module(&mut self, module: AssembledModule) {
        self.check_asm_machine(&module);
        self.asm_modules.push(module);
    }

    pub fn emit_bytes(&self) -> Vec<u8> {
        self.emit(ElfInputs {
            globals: &self.globals,
            externs: self.externs.iter().map(String::as_str).collect(),
            init_array_funcs: &self.init_array_funcs,
            ctors: &self.ctors,
            dtors: &self.dtors,
            symbol_aliases: &self.symbol_aliases,
            sym_visibilities: self.sym_visibilities.iter().map(|(k, &v)| (k.as_str(), v)).collect(),
            weak_externs: self.weak_externs.iter().map(String::as_str).collect(),
            embedded_fatbin: self.embedded_fatbin.as_ref(),
            asm_modules: &self.asm_modules,
        })
    }

    pub(crate) fn emit_mir_bytes(
        &self,
        module: &MirModule,
        asm_module: Option<&AssembledModule>,
        freestanding: bool,
    ) -> Vec<u8> {
        let mut externs = Vec::with_capacity(module.externs.len());
        for ext in &module.externs {
            if !ext.name.starts_with("__gpucc_") {
                externs.push(ext.name.as_str());
            }
        }
        let mut weak_externs: FxHashSet<_> = module.weak_externs.iter().map(String::as_str).collect();
        weak_externs.extend(self.weak_externs.iter().map(String::as_str));
        self.emit(ElfInputs {
            globals: if module.unwind_tables { &self.globals } else { &module.globals },
            externs,
            init_array_funcs: if freestanding { &[] } else { &module.init_array_funcs },
            ctors: if freestanding { &[] } else { &module.ctors },
            dtors: if freestanding { &[] } else { &module.dtors },
            symbol_aliases: &module.symbol_aliases,
            sym_visibilities: module.sym_visibilities.iter().map(|(k, &v)| (k.as_str(), v)).collect(),
            weak_externs,
            embedded_fatbin: module.embedded_fatbin.as_ref(),
            asm_modules: asm_module.map_or(&[], std::slice::from_ref),
        })
    }

    fn emit(&self, input: ElfInputs<'_>) -> Vec<u8> {
        struct PlacedGlobal<'a> {
            g: &'a MirGlobalVar,
            sec_idx: SectionIndex,
            offset: u64,
        }

        // 1. Pack `.rodata`, `.data`, and `.bss` global object symbols.
        let (mut rodata_obj_bytes, mut rodata_obj_align) = (Vec::new(), 1u64);
        let mut rodata_globals: Vec<(&MirGlobalVar, u64)> = Vec::new();
        let (mut data_bytes, mut data_align) = (Vec::new(), 1u64);
        let mut data_globals: Vec<(&MirGlobalVar, u64)> = Vec::new();
        let data_reloc_count = input.globals.iter()
            .filter(|g| g.section == GlobalSectionKind::Data)
            .map(|g| g.relocs.len())
            .sum();
        let mut data_relocs = Vec::with_capacity(data_reloc_count);
        let (mut bss_size, mut bss_align) = (0u64, 1u64);
        let mut bss_globals: Vec<(&MirGlobalVar, u64)> = Vec::new();
        let abs64_r_type = self.abs64_reloc_type();
        let mut generated_sections: Vec<ExtraSection> = Vec::new();
        // Use the extra-section relocation path for pointers in the TLS image.
        let mut tls_globals = Vec::new();
        // TLS occupies the leading extra section slots. Track logical sizes separately
        // so a .tbss section requires no backing bytes, even during layout.
        let mut tls_sizes = Vec::new();
        let mut tls_sections = [None; 2];
        let object_type = |g: &MirGlobalVar| if g.section.is_tls() { STT_TLS } else { STT_OBJECT };

        for g in input.globals {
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
                        data_relocs.push((off + dr.offset, dr.symbol.as_str(), dr.addend));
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
                        generated_sections.push(ExtraSection {
                            name: if self.data_sections { format!("{base}.{}", g.name) } else { base.into() },
                            sh_type: if bss { SHT_NOBITS } else { SHT_PROGBITS },
                            sh_flags: SHF_ALLOC | SHF_WRITE | u64::from(object::elf::SHF_TLS),
                            align: 1, bytes: Vec::new(), relocs: Vec::new(),
                        });
                        tls_sizes.push(0u64);
                        tls_sizes.len() - 1
                    });
                    let sec = &mut generated_sections[idx];
                    sec.align = sec.align.max(al as u64);
                    let off = tls_sizes[idx].next_multiple_of(al as u64);
                    tls_sizes[idx] = off + u64::from(g.size);
                    if !bss {
                        sec.bytes.resize(off as usize, 0);
                        sec.bytes.extend_from_slice(&g.init_bytes);
                        sec.bytes.resize(tls_sizes[idx] as usize, 0);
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
        let has_prioritized_or_fini = !input.ctors.is_empty() || !input.dtors.is_empty();
        if has_prioritized_or_fini {
            let mut emit_ptr_array_group =
                |entries: &[InitFiniEntry], tail_defaults: &[String], base: &str, sh_type: u32| {
                    let mut by_prio: BTreeMap<u16, Vec<String>> = BTreeMap::new();
                    let mut defaults: Vec<String> = Vec::new();
                    for e in entries {
                        match e.priority {
                            Some(p) => by_prio.entry(p).or_default().push(e.func_name.clone()),
                            None => defaults.push(e.func_name.clone()),
                        }
                    }
                    defaults.extend(tail_defaults.iter().cloned());
                    let mut push_sec = |name: String, syms: Vec<String>| {
                        if syms.is_empty() {
                            return;
                        }
                        let bytes = vec![0u8; syms.len() * 8];
                        let relocs = syms
                            .into_iter()
                            .enumerate()
                            .map(|(i, sym)| ExtraReloc {
                                offset: (i as u64) * 8,
                                r_type: abs64_r_type,
                                target: ExtraRelocTarget::Symbol(sym),
                                addend: 0,
                            })
                            .collect();
                        generated_sections.push(ExtraSection {
                            name,
                            sh_type,
                            sh_flags: SHF_ALLOC | SHF_WRITE,
                            align: 8,
                            bytes,
                            relocs,
                        });
                    };
                    for (prio, fns) in by_prio {
                        push_sec(format!("{base}.{prio:05}"), fns);
                    }
                    push_sec(base.to_string(), defaults);
                };
            emit_ptr_array_group(input.ctors, input.init_array_funcs, ".init_array", SHT_INIT_ARRAY);
            emit_ptr_array_group(input.dtors, &[], ".fini_array", SHT_FINI_ARRAY);
        }
        // Borrow caller-provided sections (notably .eh_frame and its per-function relocs).
        let extra_sections: Vec<_> = generated_sections.iter().chain(&self.extra_sections).collect();

        // 3. Classify fused `asm_modules` sections and COMDAT `SHT_GROUP` groups.
        let mut gnustack_flags: u64 = 0;
        let mut asm_groups: Vec<(usize, &str)> = Vec::new();
        let mut asm_group_lookup: FxHashMap<(usize, &str), usize> = FxHashMap::default();
        let mut kept_asm_secs: Vec<(usize, usize)> = Vec::new();
        let mut asm_sec_needs_secsym: Vec<Vec<bool>> = Vec::with_capacity(input.asm_modules.len());

        for (mod_i, m) in input.asm_modules.iter().enumerate() {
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
                    let key = (mod_i, g.as_str());
                    if let Entry::Vacant(slot) = asm_group_lookup.entry(key) {
                        slot.insert(asm_groups.len());
                        asm_groups.push(key);
                    }
                }
                kept_asm_secs.push((mod_i, si));
            }
            asm_sec_needs_secsym.push(needs_secsym);
        }

        // 4. Plan pre-`.symtab` sections in creation order (`SectionIndex(1..)`).
        let has_init_array = !has_prioritized_or_fini && !input.init_array_funcs.is_empty();
        let has_fatbin = input.embedded_fatbin.is_some();
        let fatbin_mod_bytes: Option<Vec<u8>> = input.embedded_fatbin.and_then(|fb| {
            if !fb.rdc {
                return None;
            }
            let mut raw = fb.module_id.as_deref().unwrap_or("_gpucc_rdc_mod").as_bytes().to_vec();
            if !raw.ends_with(&[0]) {
                raw.push(0);
            }
            Some(raw)
        });

        // At most nine fixed sections: string pool, three global sections, init array,
        // three fatbin sections and .note.GNU-stack.
        let mut pre_secs = Vec::with_capacity(
            self.funcs.len() + extra_sections.len() + asm_groups.len() + kept_asm_secs.len() + 9,
        );

        // A function's .text name is a suffix of its .rela.text name. Share the
        // same backing bytes all the way through Writer's string table.
        let mut rela_count = 0;
        let mut text_reloc_count = 0;
        let mut text_names = Vec::with_capacity(self.funcs.len());
        for f in &self.funcs {
            let prefix = if f.relocs.is_empty() {
                ".text."
            } else {
                rela_count += 1;
                text_reloc_count += f.relocs.len();
                ".rela.text."
            };
            text_names.push([prefix, &f.name].concat());
        }
        let func_sec_ids: Vec<SectionIndex> = self
            .funcs
            .iter()
            .zip(&text_names)
            .map(|(f, name)| {
                push_reg_sec(
                    &mut pre_secs,
                    Cow::Borrowed(name.strip_prefix(".rela").unwrap_or(name)),
                    SHT_PROGBITS,
                    SHF_ALLOC | SHF_EXECINSTR,
                    16,
                    0,
                    f.code.len() as u64,
                    Some(Cow::Borrowed(&f.code)),
                )
            })
            .collect();

        let (rstr_flags, rstr_ent) = if self.rodata_has_embedded_nul {
            (SHF_ALLOC, 0)
        } else {
            (SHF_ALLOC | SHF_MERGE | SHF_STRINGS, 1)
        };
        let rodata_str_sec_idx = push_reg_sec(
            &mut pre_secs,
            Cow::Borrowed(".rodata.str1.1"),
            SHT_PROGBITS,
            rstr_flags,
            1,
            rstr_ent,
            self.rodata_str.len() as u64,
            Some(Cow::Borrowed(&self.rodata_str)),
        );

        let rodata_obj_sec_idx = (!rodata_globals.is_empty()).then(|| {
            let sz = rodata_obj_bytes.len() as u64;
            push_reg_sec(
                &mut pre_secs,
                Cow::Borrowed(".rodata"),
                SHT_PROGBITS,
                SHF_ALLOC,
                rodata_obj_align,
                0,
                sz,
                Some(Cow::Owned(rodata_obj_bytes)),
            )
        });
        let data_sec_idx = (!data_globals.is_empty()).then(|| {
            let sz = data_bytes.len() as u64;
            push_reg_sec(
                &mut pre_secs,
                Cow::Borrowed(".data"),
                SHT_PROGBITS,
                SHF_ALLOC | SHF_WRITE,
                data_align,
                0,
                sz,
                Some(Cow::Owned(data_bytes)),
            )
        });
        let bss_sec_idx = (!bss_globals.is_empty()).then(|| {
            push_reg_sec(
                &mut pre_secs,
                Cow::Borrowed(".bss"),
                SHT_NOBITS,
                SHF_ALLOC | SHF_WRITE,
                bss_align,
                0,
                bss_size,
                None,
            )
        });

        let mut placed_globals = Vec::with_capacity(input.globals.len());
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

        let init_array_sec_idx = has_init_array.then(|| {
            let sz = input.init_array_funcs.len() * 8;
            push_reg_sec(
                &mut pre_secs,
                Cow::Borrowed(".init_array"),
                SHT_INIT_ARRAY,
                SHF_ALLOC | SHF_WRITE,
                8,
                8,
                sz as u64,
                Some(Cow::Owned(vec![0u8; sz])),
            )
        });

        let (fatbin_sec_idx, fatbin_mod_sec_idx, fatbin_seg_sec_idx) =
            if let Some(fb) = input.embedded_fatbin {
                let fb_nm = if fb.rdc { "__nv_relfatbin" } else { ".nv_fatbin" };
                let fb_idx = push_reg_sec(
                    &mut pre_secs,
                    Cow::Borrowed(fb_nm),
                    SHT_PROGBITS,
                    SHF_ALLOC | SHF_GNU_RETAIN,
                    8,
                    0,
                    fb.fatbin_bytes.len() as u64,
                    Some(Cow::Borrowed(&fb.fatbin_bytes)),
                );
                let mod_idx = fatbin_mod_bytes.as_ref().map(|mb| {
                    push_reg_sec(
                        &mut pre_secs,
                        Cow::Borrowed("__nv_module_id"),
                        SHT_PROGBITS,
                        SHF_ALLOC | SHF_GNU_RETAIN,
                        32,
                        0,
                        mb.len() as u64,
                        Some(Cow::Borrowed(mb)),
                    )
                });
                let mut wrapper = vec![0u8; 24];
                wrapper[0..4].copy_from_slice(&FATBINC_MAGIC.to_le_bytes());
                wrapper[4..8].copy_from_slice(&FATBINC_VERSION.to_le_bytes());
                let seg_idx = push_reg_sec(
                    &mut pre_secs,
                    Cow::Borrowed(".nvFatBinSegment"),
                    SHT_PROGBITS,
                    SHF_ALLOC | SHF_WRITE | SHF_GNU_RETAIN,
                    8,
                    0,
                    24,
                    Some(Cow::Owned(wrapper)),
                );
                (Some(fb_idx), mod_idx, Some(seg_idx))
            } else {
                (None, None, None)
            };

        let extra_sec_ids: Vec<SectionIndex> = extra_sections
            .iter()
            .enumerate()
            .map(|(idx, sec)| {
                let entsize = if matches!(sec.sh_type, SHT_INIT_ARRAY | SHT_FINI_ARRAY) { 8 } else { 0 };
                let size = sec.bytes.len() as u64;
                let (sh_size, bytes) = if sec.sh_type == SHT_NOBITS {
                    (tls_sizes.get(idx).copied().unwrap_or(size), None)
                } else {
                    (size, Some(Cow::Borrowed(sec.bytes.as_slice())))
                };
                push_reg_sec(
                    &mut pre_secs,
                    Cow::Borrowed(&sec.name),
                    sec.sh_type,
                    sec.sh_flags,
                    sec.align,
                    entsize,
                    sh_size,
                    bytes,
                )
            })
            .collect();
        for (g, idx, offset) in tls_globals {
            placed_globals.push(PlacedGlobal { g, sec_idx: extra_sec_ids[idx], offset });
        }

        let mut asm_group_sec_ids = Vec::with_capacity(asm_groups.len());
        for group_idx in 0..asm_groups.len() {
            let idx = SectionIndex((pre_secs.len() + 1) as u32);
            pre_secs.push(PreSymtabSec::ComdatGroup { group_idx });
            asm_group_sec_ids.push(idx);
        }

        let mut asm_sec_elf_idx: Vec<Vec<Option<SectionIndex>>> = input
            .asm_modules
            .iter()
            .map(|m| vec![None; m.sections.len()])
            .collect();
        let mut kept_asm_sec_ids = Vec::with_capacity(kept_asm_secs.len());
        for &(mod_i, si) in &kept_asm_secs {
            let s = &input.asm_modules[mod_i].sections[si];
            let idx = SectionIndex((pre_secs.len() + 1) as u32);
            let (sh_size, bytes) = if s.kind == SHT_NOBITS {
                (s.size, None)
            } else {
                (s.data.len() as u64, Some(Cow::Borrowed(s.data.as_slice())))
            };
            pre_secs.push(PreSymtabSec::Regular {
                name: Cow::Borrowed(&s.name),
                sh_type: s.kind,
                sh_flags: s.flags,
                align: s.align.max(1),
                entsize: s.entsize,
                sh_size,
                bytes,
            });
            asm_sec_elf_idx[mod_i][si] = Some(idx);
            kept_asm_sec_ids.push(idx);
        }

        pre_secs.push(PreSymtabSec::Regular {
            name: Cow::Borrowed(".note.GNU-stack"),
            sh_type: SHT_PROGBITS,
            sh_flags: gnustack_flags,
            align: 1,
            entsize: 0,
            sh_size: 0,
            bytes: Some(Cow::Borrowed(&[])),
        });

        // 5. Build unified `.symtab` (`PART A`: `STB_LOCAL < sh_info`; `PART B`: `>= sh_info`).
        let named_count = self.funcs.len() + placed_globals.len() + input.symbol_aliases.len()
            + input.asm_modules.iter().map(|m| m.symbols.len()).sum::<usize>();
        let mut syms = Vec::with_capacity(
            1 + named_count + pre_secs.len() + self.rodata_entries.len() + input.externs.len(),
        );
        // Until the undefined-symbol pass this index is also the set of definitions.
        // The ordered `syms` vector, never a hash-table iteration, determines ELF indices.
        let mut sym_index_by_name: FxHashMap<&str, u32> = FxHashMap::with_capacity_and_hasher(
            named_count + input.externs.len(), Default::default(),
        );
        fn push_sym<'a>(
            syms: &mut Vec<PendingSym<'a>>,
            name: &'a str,
            info: u8,
            other: u8,
            sec_opt: Result<SectionIndex, u16>,
            value: u64,
            size: u64,
        ) -> u32 {
            let idx = syms.len() as u32;
            let (section, shndx) = match sec_opt {
                Ok(sec_ndx) => (Some(sec_ndx), 0),
                Err(sp) => (None, sp),
            };
            syms.push(PendingSym { name, info, other, section, shndx, value, size });
            idx
        }

        // --- PART A: `STB_LOCAL` (`< sh_info`) ---
        push_sym(&mut syms, "", 0, 0, Err(SHN_UNDEF), 0, 0);

        let mut asm_sym_elf_idx: Vec<Vec<u32>> = input
            .asm_modules
            .iter()
            .map(|m| vec![0u32; m.symbols.len()])
            .collect();
        for (mod_i, m) in input.asm_modules.iter().enumerate() {
            for (sym_k, s) in m.symbols.iter().enumerate() {
                if s.binding == AsBinding::Local && s.kind == STT_FILE {
                    asm_sym_elf_idx[mod_i][sym_k] = push_sym(
                        &mut syms, s.name.as_str(), sym_info(STB_LOCAL, STT_FILE),
                        s.visibility & 3, Err(SHN_ABS), s.value, s.size,
                    );
                }
            }
        }

        let sec_sym_info = sym_info(STB_LOCAL, STT_SECTION);
        // Only extra-section relocations can refer to a function's section symbol.
        let mut func_sec_sym_by_name = FxHashMap::default();
        if !self.extra_sections.is_empty() {
            func_sec_sym_by_name.reserve(self.funcs.len());
        }
        for (f, &sec) in self.funcs.iter().zip(&func_sec_ids) {
            let sid = push_sym(&mut syms, "", sec_sym_info, 0, Ok(sec), 0, 0);
            if !self.extra_sections.is_empty() {
                func_sec_sym_by_name.entry(f.name.as_str()).or_insert(sid);
            }
        }
        push_sym(&mut syms, "", sec_sym_info, 0, Ok(rodata_str_sec_idx), 0, 0);
        for sec_idx in [rodata_obj_sec_idx, data_sec_idx, bss_sec_idx].into_iter().flatten() {
            push_sym(&mut syms, "", sec_sym_info, 0, Ok(sec_idx), 0, 0);
        }

        let mut fatbin_sec_sym_idx: u32 = 0;
        for (k, opt_sec) in [fatbin_sec_idx, fatbin_seg_sec_idx, fatbin_mod_sec_idx].into_iter().enumerate() {
            let Some(sec_idx) = opt_sec else { continue };
            let sid = push_sym(&mut syms, "", sec_sym_info, 0, Ok(sec_idx), 0, 0);
            if k == 0 {
                fatbin_sec_sym_idx = sid;
            }
        }

        let mut extra_sec_sym_by_name = FxHashMap::default();
        for (sec, &idx) in extra_sections.iter().zip(&extra_sec_ids) {
            let sid = push_sym(&mut syms, "", sec_sym_info, 0, Ok(idx), 0, 0);
            extra_sec_sym_by_name.entry(sec.name.as_str()).or_insert(sid);
        }

        let mut asm_sec_sym_ids: Vec<Vec<u32>> = input
            .asm_modules
            .iter()
            .map(|m| vec![0u32; m.sections.len()])
            .collect();
        for &(mod_i, si) in &kept_asm_secs {
            if asm_sec_needs_secsym[mod_i][si] && let Some(elf_sec) = asm_sec_elf_idx[mod_i][si] {
                asm_sec_sym_ids[mod_i][si] = push_sym(&mut syms, "", sec_sym_info, 0, Ok(elf_sec), 0, 0);
            }
        }

        let rodata_names: Vec<_> = (0..self.rodata_entries.len()).map(|i| format!(".LC{i}")).collect();
        let rodata_str_sym_ids: Vec<u32> = self
            .rodata_entries
            .iter()
            .zip(&rodata_names)
            .map(|(entry, name)| {
                push_sym(
                    &mut syms, name, sym_info(STB_LOCAL, STT_OBJECT),
                    0, Ok(rodata_str_sec_idx), entry.offset, entry.size,
                )
            })
            .collect();

        // Pre-index defined symbols across host IR and `asm_modules` before resolving aliases / `.symver`.
        let mut defined_sym_meta: FxHashMap<&str, (SectionIndex, u64, u64, u8, u8)> = FxHashMap::default();
        if !input.symbol_aliases.is_empty() || !input.asm_modules.is_empty() {
            defined_sym_meta.reserve(named_count);
            for (f_idx, f) in self.funcs.iter().enumerate() {
                defined_sym_meta.insert(
                    f.name.as_str(),
                    (func_sec_ids[f_idx], 0, f.code.len() as u64, STT_FUNC, map_linkage(f.linkage)),
                );
            }
            for pg in &placed_globals {
                defined_sym_meta.insert(
                    pg.g.name.as_str(),
                    (pg.sec_idx, pg.offset, pg.g.size as u64, object_type(pg.g), map_linkage(pg.g.linkage)),
                );
            }
            for (mod_i, m) in input.asm_modules.iter().enumerate() {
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
                        match defined_sym_meta.get_mut(s.name.as_str()) {
                            Some(existing) if existing.4 == STB_WEAK && bind == STB_GLOBAL => {
                                *existing = (elf_sec, s.value, s.size, s.kind, bind);
                            }
                            None => {
                                defined_sym_meta.insert(s.name.as_str(), (elf_sec, s.value, s.size, s.kind, bind));
                            }
                            Some(_) => {}
                        }
                    }
                }
            }
        }

        let mut resolved_local_aliases = Vec::new();
        let mut resolved_global_aliases = Vec::with_capacity(input.symbol_aliases.len());
        let mut symver_undef_renames: FxHashMap<&str, &str> = FxHashMap::default();
        // Each @@@ alias needs at most one new spelling. Borrow the other names directly.
        let mut symver_names = vec![String::new(); input.symbol_aliases.len()];
        if !input.symbol_aliases.is_empty() {
            let alias_map: FxHashMap<&str, &SymbolAlias> = input
                .symbol_aliases
                .iter()
                .filter(|a| !a.is_symver)
                .map(|a| (a.alias_name.as_str(), a))
                .collect();
            let max_hops = alias_map.len() + 1;

            for (al, synthesized) in input.symbol_aliases.iter().zip(&mut symver_names) {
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

                let emit_name = if al.is_symver && al.alias_name.contains("@@@") {
                    let version = if resolved_meta.is_some() { "@@" } else { "@" };
                    *synthesized = al.alias_name.replacen("@@@", version, 1);
                    synthesized.as_str()
                } else {
                    al.alias_name.as_str()
                };
                if let Some((sec_idx, offset, size, st_type, target_bind)) = resolved_meta {
                    let Entry::Vacant(slot) = defined_sym_meta.entry(emit_name) else { continue };
                    let bind = match al.linkage {
                        Some(l) => map_linkage(l),
                        None if al.is_symver && (target_bind == STB_WEAK || inherited_weak) => STB_WEAK,
                        None => STB_GLOBAL,
                    };
                    let vis = if al.visibility != SymVisibility::Default {
                        al.visibility as u8
                    } else {
                        input.sym_visibilities.get(emit_name).copied().unwrap_or_default() as u8
                    };
                    slot.insert((sec_idx, offset, size, st_type, bind));
                    if bind == STB_LOCAL {
                        resolved_local_aliases.push((emit_name, sec_idx, offset, size, st_type, vis));
                    } else {
                        resolved_global_aliases.push((emit_name, bind, sec_idx, offset, size, st_type, vis));
                    }
                } else if al.is_symver {
                    symver_undef_renames.insert(al.target_name.as_str(), emit_name);
                }
            }
        }

        for (f_idx, f) in self.funcs.iter().enumerate() {
            if f.linkage == SymLinkage::Local {
                let sid = push_sym(
                    &mut syms, f.name.as_str(), sym_info(STB_LOCAL, STT_FUNC),
                    0, Ok(func_sec_ids[f_idx]), 0, f.code.len() as u64,
                );
                sym_index_by_name.insert(f.name.as_str(), sid);
            }
        }
        for pg in &placed_globals {
            if pg.g.linkage == SymLinkage::Local {
                let sid = push_sym(
                    &mut syms, pg.g.name.as_str(), sym_info(STB_LOCAL, object_type(pg.g)),
                    0, Ok(pg.sec_idx), pg.offset, pg.g.size as u64,
                );
                sym_index_by_name.insert(pg.g.name.as_str(), sid);
            }
        }
        for (emit_name, sec_idx, offset, size, st_type, vis) in resolved_local_aliases {
            let sid = push_sym(
                &mut syms, emit_name, sym_info(STB_LOCAL, st_type),
                vis, Ok(sec_idx), offset, size,
            );
            sym_index_by_name.insert(emit_name, sid);
        }

        let conv_asm_sec = |mod_i: usize, sec: AsSymbolSection| -> Option<Result<SectionIndex, u16>> {
            match sec {
                AsSymbolSection::Undefined => None,
                AsSymbolSection::Absolute => Some(Err(SHN_ABS)),
                AsSymbolSection::Common => Some(Err(SHN_COMMON)),
                AsSymbolSection::Section(si) => asm_sec_elf_idx[mod_i][si].map(Ok),
            }
        };
        for (mod_i, m) in input.asm_modules.iter().enumerate() {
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
                        if let Some(&existing_sid) = sym_index_by_name.get(s.name.as_str()) {
                            asm_sym_elf_idx[mod_i][sym_k] = existing_sid;
                        } else if !defined_sym_meta.contains_key(s.name.as_str()) {
                            let sid = push_sym(
                                &mut syms, s.name.as_str(), sym_info(STB_LOCAL, s.kind),
                                s.visibility & 3, Err(SHN_UNDEF), 0, 0,
                            );
                            asm_sym_elf_idx[mod_i][sym_k] = sid;
                        }
                    }
                    continue;
                }
                let Some(sec_opt) = conv_asm_sec(mod_i, s.section) else { continue };
                let sid = push_sym(
                    &mut syms, s.name.as_str(), sym_info(STB_LOCAL, s.kind),
                    s.visibility & 3, sec_opt, s.value, s.size,
                );
                asm_sym_elf_idx[mod_i][sym_k] = sid;
                if is_iasm {
                    sym_index_by_name.insert(s.name.as_str(), sid);
                } else if !matches!(s.name.as_str(), "" | "$x" | "$d") {
                    sym_index_by_name.entry(s.name.as_str()).or_insert(sid);
                }
            }
        }

        if let (Some(mod_sec), Some(mod_bytes)) = (fatbin_mod_sec_idx, &fatbin_mod_bytes) {
            push_sym(
                &mut syms, "__nv_module_id_str", sym_info(STB_LOCAL, STT_OBJECT),
                0, Ok(mod_sec), 0, mod_bytes.len() as u64,
            );
        }
        if let (Some(seg_sec), Some(fb)) = (fatbin_seg_sec_idx, input.embedded_fatbin) {
            let wrap_sid = push_sym(
                &mut syms, "__fatbinwrap", sym_info(STB_LOCAL, STT_OBJECT),
                0, Ok(seg_sec), 0, 24,
            );
            sym_index_by_name.insert("__fatbinwrap", wrap_sid);
            if !fb.global_wrapper && !fb.wrapper_symbol.is_empty() && fb.wrapper_symbol != "__fatbinwrap" {
                let w_sid = push_sym(
                    &mut syms, fb.wrapper_symbol.as_str(), sym_info(STB_LOCAL, STT_OBJECT),
                    0, Ok(seg_sec), 0, 24,
                );
                sym_index_by_name.insert(fb.wrapper_symbol.as_str(), w_sid);
            }
        }

        enum GroupSymSource<'a> {
            LocalSynthesized(u32),
            AsmSymbol(usize, usize),
            ByName(&'a str),
        }
        let mut group_sym_sources = Vec::with_capacity(asm_groups.len());
        for (gi, &(mod_i, sig)) in asm_groups.iter().enumerate() {
            if let Some(pos) = input.asm_modules[mod_i].symbols.iter().position(|s| s.name == sig) {
                group_sym_sources.push(GroupSymSource::AsmSymbol(mod_i, pos));
            } else if defined_sym_meta.contains_key(sig) {
                group_sym_sources.push(GroupSymSource::ByName(sig));
            } else {
                let sid = push_sym(
                    &mut syms, sig, sym_info(STB_LOCAL, STT_NOTYPE),
                    0, Ok(asm_group_sec_ids[gi]), 0, 0,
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
            let vis = input.sym_visibilities.get(f.name.as_str()).copied().unwrap_or_default() as u8;
            let sid = push_sym(
                &mut syms, f.name.as_str(), sym_info(map_linkage(f.linkage), STT_FUNC),
                vis, Ok(func_sec_ids[f_idx]), 0, f.code.len() as u64,
            );
            sym_index_by_name.insert(f.name.as_str(), sid);
        }
        for pg in &placed_globals {
            if pg.g.linkage == SymLinkage::Local {
                continue;
            }
            let vis = input.sym_visibilities.get(pg.g.name.as_str()).copied().unwrap_or_default() as u8;
            let sid = push_sym(
                &mut syms, pg.g.name.as_str(), sym_info(map_linkage(pg.g.linkage), object_type(pg.g)),
                vis, Ok(pg.sec_idx), pg.offset, pg.g.size as u64,
            );
            sym_index_by_name.insert(pg.g.name.as_str(), sid);
        }
        for (emit_name, bind, sec_idx, offset, size, st_type, vis) in resolved_global_aliases {
            let sid = push_sym(
                &mut syms, emit_name, sym_info(bind, st_type),
                vis, Ok(sec_idx), offset, size,
            );
            sym_index_by_name.insert(emit_name, sid);
        }

        for (mod_i, m) in input.asm_modules.iter().enumerate() {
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
                    input.sym_visibilities.get(s.name.as_str()).copied().unwrap_or_default() as u8
                };
                if let Some(&existing_idx) = sym_index_by_name.get(s.name.as_str())
                    && existing_idx >= first_non_local_sym
                {
                    let slot = &mut syms[existing_idx as usize];
                    if (slot.info >> 4) == STB_WEAK && bind == STB_GLOBAL {
                        let (section, shndx) = match sec_opt {
                            Ok(sec_ndx) => (Some(sec_ndx), 0),
                            Err(sp) => (None, sp),
                        };
                        slot.info = sym_info(bind, s.kind);
                        slot.other = vis;
                        slot.section = section;
                        slot.shndx = shndx;
                        slot.value = s.value;
                        slot.size = s.size;
                    }
                    asm_sym_elf_idx[mod_i][sym_k] = existing_idx;
                    continue;
                }
                let sid = push_sym(
                    &mut syms, s.name.as_str(), sym_info(bind, s.kind),
                    vis, sec_opt, s.value, s.size,
                );
                asm_sym_elf_idx[mod_i][sym_k] = sid;
                sym_index_by_name.insert(s.name.as_str(), sid);
            }
        }

        if let (Some(seg_sec), Some(fb)) = (fatbin_seg_sec_idx, input.embedded_fatbin)
            && fb.global_wrapper
            && !fb.wrapper_symbol.is_empty()
        {
            let sid = push_sym(
                &mut syms, fb.wrapper_symbol.as_str(), sym_info(STB_GLOBAL, STT_OBJECT),
                0, Ok(seg_sec), 0, 24,
            );
            sym_index_by_name.insert(fb.wrapper_symbol.as_str(), sid);
        }

        let mut all_externs: Vec<(&str, u8, u8, bool)> = Vec::with_capacity(input.externs.len());
        let mut seen_externs: FxHashMap<&str, usize> = FxHashMap::with_capacity_and_hasher(
            input.externs.len(), Default::default(),
        );
        let mut record_undef = |name, kind: u8, vis: u8, asm_weak: bool| {
            if sym_index_by_name.contains_key(name) {
                return;
            }
            let is_weak = asm_weak || input.weak_externs.contains(name);
            let pos = *seen_externs.entry(name).or_insert(all_externs.len());
            if pos == all_externs.len() {
                all_externs.push((name, kind, vis, is_weak));
            } else {
                let (_, old_kind, old_vis, old_weak) = &mut all_externs[pos];
                if *old_kind == STT_NOTYPE {
                    *old_kind = kind;
                }
                if *old_vis == 0 {
                    *old_vis = vis;
                }
                *old_weak &= is_weak;
            }
        };

        for &ext in &input.externs {
            record_undef(ext, STT_NOTYPE, 0, false);
        }
        for g in input.globals.iter().filter(|g| g.section.is_extern()) {
            let kind = if g.section.is_tls() { STT_TLS } else { STT_NOTYPE };
            record_undef(&g.name, kind, 0, false);
        }
        for f in &self.funcs {
            for r in &f.relocs {
                if let RelocTarget::Symbol(ref s) = r.target {
                    record_undef(s, STT_NOTYPE, 0, false);
                }
            }
        }
        for &(_, s, _) in &data_relocs {
            record_undef(s, STT_NOTYPE, 0, false);
        }
        if has_init_array {
            for ctor in input.init_array_funcs {
                record_undef(ctor, STT_NOTYPE, 0, false);
            }
        }
        for sec in &extra_sections {
            for r in &sec.relocs {
                if let ExtraRelocTarget::Symbol(ref s) = r.target {
                    record_undef(s, STT_NOTYPE, 0, false);
                }
            }
        }
        for (mod_i, m) in input.asm_modules.iter().enumerate() {
            for (sym_k, s) in m.symbols.iter().enumerate() {
                if s.section == AsSymbolSection::Undefined
                    && !s.name.is_empty()
                    && asm_sym_elf_idx[mod_i][sym_k] == 0
                {
                    record_undef(
                        &s.name, s.kind, s.visibility & 3,
                        s.binding == AsBinding::Weak,
                    );
                }
            }
        }

        for (ext, kind, asm_vis, is_weak) in all_externs {
            let label = symver_undef_renames.get(ext).copied().unwrap_or(ext);
            let bind = if is_weak { STB_WEAK } else { STB_GLOBAL };
            let vis = if asm_vis != 0 {
                asm_vis
            } else {
                input.sym_visibilities.get(ext).copied().unwrap_or_default() as u8
            };
            let sid = push_sym(&mut syms, label, sym_info(bind, kind), vis, Err(SHN_UNDEF), 0, 0);
            sym_index_by_name.insert(ext, sid);
        }

        for (mod_i, m) in input.asm_modules.iter().enumerate() {
            for (sym_k, s) in m.symbols.iter().enumerate() {
                if s.section == AsSymbolSection::Undefined
                    && !s.name.is_empty()
                    && asm_sym_elf_idx[mod_i][sym_k] == 0
                {
                    asm_sym_elf_idx[mod_i][sym_k] = sym_index_by_name[s.name.as_str()];
                }
            }
        }

        // 6. Plan all `.rela.*` sections uniformly.
        // Up to three fixed relocation sections: data, init array and fatbin wrapper.
        let mut planned_relas = Vec::with_capacity(
            rela_count + extra_sections.len() + kept_asm_secs.len() + 3,
        );
        // Store contiguous ranges instead of allocating a Vec per function.
        let mut relocs = Vec::with_capacity(
            text_reloc_count + data_relocs.len() + usize::from(has_fatbin)
                + init_array_sec_idx.map_or(0, |_| input.init_array_funcs.len())
                + extra_sections.iter().map(|s| s.relocs.len()).sum::<usize>()
                + kept_asm_secs.iter()
                    .map(|&(m, s)| input.asm_modules[m].sections[s].relocs.len())
                    .sum::<usize>(),
        );
        for (f_idx, f) in self.funcs.iter().enumerate() {
            if f.relocs.is_empty() {
                continue;
            }
            let start = relocs.len();
            relocs.extend(f.relocs.iter().map(|r| Rel {
                r_offset: r.offset,
                r_sym: match &r.target {
                    RelocTarget::Symbol(name) => sym_index_by_name[name.as_str()],
                    RelocTarget::RodataString(id) => rodata_str_sym_ids[*id as usize],
                },
                r_type: r.r_type,
                r_addend: r.addend,
            }));
            planned_relas.push(PlannedRela {
                name: Cow::Borrowed(&text_names[f_idx]),
                target_sec: func_sec_ids[f_idx],
                extra_flags: 0,
                relocs: start..relocs.len(),
            });
        }
        if let (false, Some(d_sec)) = (data_relocs.is_empty(), data_sec_idx) {
            let start = relocs.len();
            relocs.extend(data_relocs.iter().map(|(off, name, add)| Rel {
                r_offset: *off,
                r_sym: sym_index_by_name[name],
                r_type: abs64_r_type,
                r_addend: *add,
            }));
            planned_relas.push(PlannedRela {
                name: ".rela.data".into(),
                target_sec: d_sec,
                extra_flags: 0,
                relocs: start..relocs.len(),
            });
        }
        if let Some(ia_sec) = init_array_sec_idx {
            let start = relocs.len();
            relocs.extend(input.init_array_funcs.iter().enumerate().map(|(i, c)| Rel {
                r_offset: (i as u64) * 8,
                r_sym: sym_index_by_name[c.as_str()],
                r_type: abs64_r_type,
                r_addend: 0,
            }));
            planned_relas.push(PlannedRela {
                name: ".rela.init_array".into(),
                target_sec: ia_sec,
                extra_flags: 0,
                relocs: start..relocs.len(),
            });
        }
        if let Some(seg_sec) = fatbin_seg_sec_idx {
            let start = relocs.len();
            relocs.push(Rel { r_offset: 8, r_sym: fatbin_sec_sym_idx, r_type: abs64_r_type, r_addend: 0 });
            planned_relas.push(PlannedRela {
                name: ".rela.nvFatBinSegment".into(),
                target_sec: seg_sec,
                extra_flags: 0,
                relocs: start..relocs.len(),
            });
        }
        for (k, sec) in extra_sections.iter().enumerate() {
            if sec.relocs.is_empty() {
                continue;
            }
            let start = relocs.len();
            relocs.extend(sec.relocs.iter().map(|r| Rel {
                r_offset: r.offset,
                r_sym: match &r.target {
                    ExtraRelocTarget::Symbol(name) => sym_index_by_name[name.as_str()],
                    ExtraRelocTarget::FuncSection(name) => func_sec_sym_by_name[name.as_str()],
                    ExtraRelocTarget::Section(name) => extra_sec_sym_by_name[name.as_str()],
                },
                r_type: r.r_type,
                r_addend: r.addend,
            }));
            planned_relas.push(PlannedRela {
                name: Cow::Owned(format!(".rela{}", sec.name)),
                target_sec: extra_sec_ids[k],
                extra_flags: 0,
                relocs: start..relocs.len(),
            });
        }

        let mut asm_rela_slot_for_kept: Vec<Option<usize>> = vec![None; kept_asm_secs.len()];
        for (kept_k, &(mod_i, si)) in kept_asm_secs.iter().enumerate() {
            let s = &input.asm_modules[mod_i].sections[si];
            if s.relocs.is_empty() {
                continue;
            }
            let start = relocs.len();
            relocs.extend(s.relocs.iter().map(|r| Rel {
                r_offset: r.offset,
                r_sym: match r.target {
                    AsRelocTarget::Symbol(sk) => asm_sym_elf_idx[mod_i][sk],
                    AsRelocTarget::Section(ck) => asm_sec_sym_ids[mod_i][ck],
                },
                r_type: r.rtype,
                r_addend: r.addend,
            }));
            asm_rela_slot_for_kept[kept_k] = Some(planned_relas.len());
            planned_relas.push(PlannedRela {
                name: Cow::Owned(format!(".rela{}", s.name)),
                target_sec: kept_asm_sec_ids[kept_k],
                extra_flags: s.flags & SHF_GROUP,
                relocs: start..relocs.len(),
            });
        }

        // 7. Stream entire ELF64 `ET_REL` object via `object::write::elf::Writer`.
        let mut out = Vec::new();
        {
            let mut writer = Writer::new(Endianness::Little, true, &mut out);
            writer.reserve_file_header();
            writer.reserve_null_section_index();

            let pre_sec_names: Vec<Option<StringId>> = pre_secs
                .iter()
                .enumerate()
                .map(|(i, sec)| {
                    let assigned = writer.reserve_section_index();
                    debug_assert_eq!(assigned.0, (i + 1) as u32);
                    match sec {
                        PreSymtabSec::Regular { name, .. } => {
                            cstr_prefix(name).map(|b| writer.add_section_name(b))
                        }
                        PreSymtabSec::ComdatGroup { .. } => Some(writer.add_section_name(b".group")),
                    }
                })
                .collect();

            writer.reserve_null_symbol_index();
            let mut sym_name_ids = Vec::with_capacity(syms.len());
            sym_name_ids.push(None);
            for ps in &syms[1..] {
                writer.reserve_symbol_index(ps.section);
                sym_name_ids.push(cstr_prefix(ps.name).map(|b| writer.add_string(b)));
            }

            let symtab_index = writer.reserve_symtab_section_index();
            if writer.symtab_shndx_needed() {
                writer.reserve_symtab_shndx_section_index();
            }
            writer.reserve_strtab_section_index();

            let rela_sec_slots: Vec<(SectionIndex, StringId)> = planned_relas
                .iter()
                .map(|pr| {
                    let idx = writer.reserve_section_index();
                    let nm = cstr_prefix(&pr.name)
                        .map(|b| writer.add_section_name(b))
                        .unwrap_or_else(|| writer.add_section_name(b".rela"));
                    (idx, nm)
                })
                .collect();
            writer.reserve_shstrtab_section_index();

            let mut asm_group_infos: Vec<(SymbolIndex, Vec<SectionIndex>)> = group_sym_sources
                .iter()
                .map(|source| {
                    let sig_sym = match source {
                        GroupSymSource::LocalSynthesized(sid) => *sid,
                        GroupSymSource::AsmSymbol(mi, si) => asm_sym_elf_idx[*mi][*si],
                        GroupSymSource::ByName(name) => sym_index_by_name[name],
                    };
                    (SymbolIndex(sig_sym), Vec::new())
                })
                .collect();
            // Preserve the original section order within each group without scanning
            // every section for every COMDAT signature.
            for (kept_k, &(km, ksi)) in kept_asm_secs.iter().enumerate() {
                if let Some(sig) = input.asm_modules[km].sections[ksi].group.as_deref() {
                    let gi = asm_group_lookup[&(km, sig)];
                    let members = &mut asm_group_infos[gi].1;
                    members.push(kept_asm_sec_ids[kept_k]);
                    if let Some(r_slot) = asm_rela_slot_for_kept[kept_k] {
                        members.push(rela_sec_slots[r_slot].0);
                    }
                }
            }

            let pre_sec_offs: Vec<usize> = pre_secs
                .iter()
                .map(|sec| match sec {
                    PreSymtabSec::Regular { align, bytes, .. } => {
                        let al = (*align as usize).next_power_of_two();
                        writer.reserve(bytes.as_ref().map_or(0, |b| b.len()), al)
                    }
                    PreSymtabSec::ComdatGroup { group_idx } => {
                        writer.reserve_comdat(asm_group_infos[*group_idx].1.len())
                    }
                })
                .collect();

            writer.reserve_symtab();
            writer.reserve_symtab_shndx();
            writer.reserve_strtab();
            let rela_offs: Vec<usize> = planned_relas
                .iter()
                .map(|pr| writer.reserve_relocations(pr.relocs.len(), true))
                .collect();
            writer.reserve_shstrtab();
            writer.reserve_section_headers();

            writer
                .write_file_header(&FileHeader {
                    os_abi: if has_fatbin { ELFOSABI_GNU } else { ELFOSABI_NONE },
                    abi_version: 0,
                    e_type: ET_REL,
                    e_machine: self.machine,
                    e_entry: 0,
                    e_flags: 0,
                })
                .expect("infallible Vec buffer");

            for sec in &pre_secs {
                match sec {
                    PreSymtabSec::Regular { align, bytes, .. } => {
                        writer.write_align((*align as usize).next_power_of_two());
                        if let Some(b) = bytes {
                            writer.write(b);
                        }
                    }
                    PreSymtabSec::ComdatGroup { group_idx } => {
                        writer.write_comdat_header();
                        for &entry in &asm_group_infos[*group_idx].1 {
                            writer.write_comdat_entry(entry);
                        }
                    }
                }
            }

            writer.write_null_symbol();
            for (ps, &name) in syms[1..].iter().zip(&sym_name_ids[1..]) {
                writer.write_symbol(&Sym {
                    name,
                    section: ps.section,
                    st_info: ps.info,
                    st_other: ps.other,
                    st_shndx: ps.shndx,
                    st_value: ps.value,
                    st_size: ps.size,
                });
            }
            writer.write_symtab_shndx();
            writer.write_strtab();

            for pr in &planned_relas {
                writer.write_align_relocation();
                for rel in &relocs[pr.relocs.clone()] {
                    writer.write_relocation(true, rel);
                }
            }
            writer.write_shstrtab();

            writer.write_null_section_header();
            for (i, sec) in pre_secs.iter().enumerate() {
                match sec {
                    PreSymtabSec::Regular { sh_type, sh_flags, align, entsize, sh_size, .. } => {
                        writer.write_section_header(&SectionHeader {
                            name: pre_sec_names[i],
                            sh_type: *sh_type,
                            sh_flags: *sh_flags,
                            sh_addr: 0,
                            sh_offset: pre_sec_offs[i] as u64,
                            sh_size: *sh_size,
                            sh_link: 0,
                            sh_info: 0,
                            sh_addralign: *align,
                            sh_entsize: *entsize,
                        });
                    }
                    PreSymtabSec::ComdatGroup { group_idx } => {
                        let (sig_sym, ref members) = asm_group_infos[*group_idx];
                        writer.write_comdat_section_header(
                            pre_sec_names[i].unwrap(),
                            symtab_index,
                            sig_sym,
                            pre_sec_offs[i],
                            members.len(),
                        );
                    }
                }
            }

            writer.write_symtab_section_header(first_non_local_sym);
            writer.write_symtab_shndx_section_header();
            writer.write_strtab_section_header();

            let rela_ent = size_of::<Rela64<Endianness>>() as u64;
            for (j, pr) in planned_relas.iter().enumerate() {
                if pr.extra_flags == 0 {
                    writer.write_relocation_section_header(
                        rela_sec_slots[j].1,
                        pr.target_sec,
                        symtab_index,
                        rela_offs[j],
                        pr.relocs.len(),
                        true,
                    );
                } else {
                    writer.write_section_header(&SectionHeader {
                        name: Some(rela_sec_slots[j].1),
                        sh_type: SHT_RELA,
                        sh_flags: SHF_INFO_LINK | pr.extra_flags,
                        sh_addr: 0,
                        sh_offset: rela_offs[j] as u64,
                        sh_size: (pr.relocs.len() as u64) * rela_ent,
                        sh_link: symtab_index.0,
                        sh_info: pr.target_sec.0,
                        sh_addralign: 8,
                        sh_entsize: rela_ent,
                    });
                }
            }

            writer.write_shstrtab_section_header();
            debug_assert_eq!(writer.reserved_len(), writer.len());
        }
        out
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn push_reg_sec<'a>(
    pre_secs: &mut Vec<PreSymtabSec<'a>>,
    name: Cow<'a, str>,
    sh_type: u32,
    sh_flags: u64,
    align: u64,
    entsize: u64,
    sh_size: u64,
    bytes: Option<Cow<'a, [u8]>>,
) -> SectionIndex {
    let idx = SectionIndex((pre_secs.len() + 1) as u32);
    pre_secs.push(PreSymtabSec::Regular {
        name,
        sh_type,
        sh_flags,
        align: align.max(1),
        entsize,
        sh_size,
        bytes,
    });
    idx
}

#[inline]
fn cstr_prefix(s: &str) -> Option<&[u8]> {
    let trimmed = s.split_once('\0').map_or(s, |(prefix, _)| prefix);
    (!trimmed.is_empty()).then_some(trimmed.as_bytes())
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
fn align_vec(v: &mut Vec<u8>, align: usize) {
    let rem = v.len() % align;
    if rem != 0 {
        v.resize(v.len() + (align - rem), 0);
    }
}
