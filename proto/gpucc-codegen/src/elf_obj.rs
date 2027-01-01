//! Unified standard ELF64 relocatable object (`.o`) emitter for `EM_AARCH64` (`183`) and
//! `EM_X86_64` (`62`) backed by [`object::write::elf::Writer`] and direct structured
//! [`gpucc_as::Module`] fusion (zero post-hoc ELF64 binary surgery).

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::mem::size_of;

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

use gpucc_ir::hir::{
    GlobalSectionKind, HirGlobalVar, HirInitFiniEntry, HirSymbolAlias, SymLinkage, SymVisibility,
};
use gpucc_ir::mir::{EmbeddedFatbin, HOST_INLINE_ASM_STUB_PREFIX, MirModule};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TlsModel {
    LocalExec,
    InitialExec,
    Descriptor,
}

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

struct PendingSym {
    name: String,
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

struct PlannedRela {
    name: String,
    target_sec: SectionIndex,
    extra_flags: u64,
    relocs: Vec<Rel>,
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
        let bytes = gpucc_ir::expr_ansv::string_literal_bytes(s);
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
            sec_idx: SectionIndex,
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
        // TLS occupies the leading extra section slots. Track logical sizes separately
        // so a .tbss section requires no backing bytes, even during layout.
        let mut tls_sizes = Vec::new();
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

        // 4. Plan pre-`.symtab` sections in creation order (`SectionIndex(1..)`).
        let has_init_array = !has_prioritized_or_fini && !self.init_array_funcs.is_empty();
        let has_fatbin = self.embedded_fatbin.is_some();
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

        let mut pre_secs: Vec<PreSymtabSec<'_>> = Vec::new();

        let func_sec_ids: Vec<SectionIndex> = self
            .funcs
            .iter()
            .map(|f| {
                push_reg_sec(
                    &mut pre_secs,
                    Cow::Owned(format!(".text.{}", f.name)),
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

        let init_array_sec_idx = has_init_array.then(|| {
            let sz = self.init_array_funcs.len() * 8;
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
            if let Some(fb) = &self.embedded_fatbin {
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

        let mut asm_sec_elf_idx: Vec<Vec<Option<SectionIndex>>> = self
            .asm_modules
            .iter()
            .map(|m| vec![None; m.sections.len()])
            .collect();
        let mut kept_asm_sec_ids = Vec::with_capacity(kept_asm_secs.len());
        for &(mod_i, si) in &kept_asm_secs {
            let s = &self.asm_modules[mod_i].sections[si];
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
        let mut syms: Vec<PendingSym> = Vec::new();
        let mut sym_index_by_name: FxHashMap<String, u32> = FxHashMap::default();
        let mut defined_set: FxHashSet<String> = FxHashSet::default();
        let push_sym = |syms: &mut Vec<PendingSym>,
                        name: String,
                        info: u8,
                        other: u8,
                        sec_opt: Result<SectionIndex, u16>,
                        value: u64,
                        size: u64|
         -> u32 {
            let idx = syms.len() as u32;
            let (section, shndx) = match sec_opt {
                Ok(sec_ndx) => (Some(sec_ndx), 0),
                Err(sp) => (None, sp),
            };
            syms.push(PendingSym { name, info, other, section, shndx, value, size });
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
        let mut func_sec_sym_ids = Vec::with_capacity(self.funcs.len());
        let mut func_idx_by_name: FxHashMap<&str, usize> = FxHashMap::default();
        for (f_idx, f) in self.funcs.iter().enumerate() {
            func_idx_by_name.entry(f.name.as_str()).or_insert(f_idx);
            func_sec_sym_ids.push(push_sym(&mut syms, String::new(), sec_sym_info, 0, Ok(func_sec_ids[f_idx]), 0, 0));
        }
        push_sym(&mut syms, String::new(), sec_sym_info, 0, Ok(rodata_str_sec_idx), 0, 0);
        for sec_idx in [rodata_obj_sec_idx, data_sec_idx, bss_sec_idx].into_iter().flatten() {
            push_sym(&mut syms, String::new(), sec_sym_info, 0, Ok(sec_idx), 0, 0);
        }

        let mut fatbin_sec_sym_idx: u32 = 0;
        for (k, opt_sec) in [fatbin_sec_idx, fatbin_seg_sec_idx, fatbin_mod_sec_idx].into_iter().enumerate() {
            let Some(sec_idx) = opt_sec else { continue };
            let sid = push_sym(&mut syms, String::new(), sec_sym_info, 0, Ok(sec_idx), 0, 0);
            if k == 0 {
                fatbin_sec_sym_idx = sid;
            }
        }

        let mut extra_sec_sym_ids = Vec::with_capacity(extra_sections.len());
        let mut extra_idx_by_name: FxHashMap<&str, usize> = FxHashMap::default();
        for (k, sec) in extra_sections.iter().enumerate() {
            extra_idx_by_name.entry(sec.name.as_str()).or_insert(k);
            extra_sec_sym_ids.push(push_sym(&mut syms, String::new(), sec_sym_info, 0, Ok(extra_sec_ids[k]), 0, 0));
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

        let rodata_str_sym_ids: Vec<u32> = self
            .rodata_entries
            .iter()
            .enumerate()
            .map(|(i, entry)| {
                push_sym(
                    &mut syms, format!(".LC{i}"), sym_info(STB_LOCAL, STT_OBJECT),
                    0, Ok(rodata_str_sec_idx), entry.offset, entry.size,
                )
            })
            .collect();

        // Pre-index defined symbols across host IR and `asm_modules` before resolving aliases / `.symver`.
        let mut defined_sym_meta: FxHashMap<String, (SectionIndex, u64, u64, u8, u8)> = FxHashMap::default();
        for (f_idx, f) in self.funcs.iter().enumerate() {
            defined_sym_meta.insert(
                f.name.clone(),
                (func_sec_ids[f_idx], 0, f.code.len() as u64, STT_FUNC, map_linkage(f.linkage)),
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
                            defined_sym_meta.insert(s.name.clone(), (elf_sec, s.value, s.size, s.kind, bind));
                        }
                        Some(_) => {}
                    }
                }
            }
        }

        let mut resolved_local_aliases: Vec<(String, SectionIndex, u64, u64, u8, u8)> = Vec::new();
        let mut resolved_global_aliases: Vec<(String, u8, SectionIndex, u64, u64, u8, u8)> = Vec::new();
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
                    0, Ok(func_sec_ids[f_idx]), 0, f.code.len() as u64,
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

        let conv_asm_sec = |mod_i: usize, sec: AsSymbolSection| -> Option<Result<SectionIndex, u16>> {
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
        let mut group_sym_sources = Vec::with_capacity(asm_groups.len());
        for (gi, (mod_i, sig)) in asm_groups.iter().enumerate() {
            if let Some(pos) = self.asm_modules[*mod_i].symbols.iter().position(|s| &s.name == sig) {
                group_sym_sources.push(GroupSymSource::AsmSymbol(*mod_i, pos));
            } else if defined_sym_meta.contains_key(sig) {
                group_sym_sources.push(GroupSymSource::ByName(sig.clone()));
            } else {
                let sid = push_sym(
                    &mut syms, sig.clone(), sym_info(STB_LOCAL, STT_NOTYPE),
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
            let vis = self.sym_visibilities.get(&f.name).copied().unwrap_or_default() as u8;
            let sid = push_sym(
                &mut syms, f.name.clone(), sym_info(map_linkage(f.linkage), STT_FUNC),
                vis, Ok(func_sec_ids[f_idx]), 0, f.code.len() as u64,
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

        // 6. Plan all `.rela.*` sections uniformly.
        let mut planned_relas: Vec<PlannedRela> = Vec::new();
        for (f_idx, f) in self.funcs.iter().enumerate() {
            if f.relocs.is_empty() {
                continue;
            }
            let relocs = f
                .relocs
                .iter()
                .map(|r| Rel {
                    r_offset: r.offset,
                    r_sym: match &r.target {
                        RelocTarget::Symbol(name) => sym_index_by_name[name],
                        RelocTarget::RodataString(id) => rodata_str_sym_ids[*id as usize],
                    },
                    r_type: r.r_type,
                    r_addend: r.addend,
                })
                .collect();
            planned_relas.push(PlannedRela {
                name: format!(".rela.text.{}", f.name),
                target_sec: func_sec_ids[f_idx],
                extra_flags: 0,
                relocs,
            });
        }
        if let (false, Some(d_sec)) = (data_relocs.is_empty(), data_sec_idx) {
            let relocs = data_relocs
                .iter()
                .map(|(off, name, add)| Rel {
                    r_offset: *off,
                    r_sym: sym_index_by_name[name],
                    r_type: abs64_r_type,
                    r_addend: *add,
                })
                .collect();
            planned_relas.push(PlannedRela {
                name: ".rela.data".into(),
                target_sec: d_sec,
                extra_flags: 0,
                relocs,
            });
        }
        if let Some(ia_sec) = init_array_sec_idx {
            let relocs = self
                .init_array_funcs
                .iter()
                .enumerate()
                .map(|(i, c)| Rel {
                    r_offset: (i as u64) * 8,
                    r_sym: sym_index_by_name[c],
                    r_type: abs64_r_type,
                    r_addend: 0,
                })
                .collect();
            planned_relas.push(PlannedRela {
                name: ".rela.init_array".into(),
                target_sec: ia_sec,
                extra_flags: 0,
                relocs,
            });
        }
        if let Some(seg_sec) = fatbin_seg_sec_idx {
            planned_relas.push(PlannedRela {
                name: ".rela.nvFatBinSegment".into(),
                target_sec: seg_sec,
                extra_flags: 0,
                relocs: vec![Rel { r_offset: 8, r_sym: fatbin_sec_sym_idx, r_type: abs64_r_type, r_addend: 0 }],
            });
        }
        for (k, sec) in extra_sections.iter().enumerate() {
            if sec.relocs.is_empty() {
                continue;
            }
            let relocs = sec
                .relocs
                .iter()
                .map(|r| Rel {
                    r_offset: r.offset,
                    r_sym: match &r.target {
                        ExtraRelocTarget::Symbol(name) => sym_index_by_name[name],
                        ExtraRelocTarget::FuncSection(name) => func_sec_sym_ids[func_idx_by_name[name.as_str()]],
                        ExtraRelocTarget::Section(name) => extra_sec_sym_ids[extra_idx_by_name[name.as_str()]],
                    },
                    r_type: r.r_type,
                    r_addend: r.addend,
                })
                .collect();
            planned_relas.push(PlannedRela {
                name: format!(".rela{}", sec.name),
                target_sec: extra_sec_ids[k],
                extra_flags: 0,
                relocs,
            });
        }

        let mut asm_rela_slot_for_kept: Vec<Option<usize>> = vec![None; kept_asm_secs.len()];
        for (kept_k, &(mod_i, si)) in kept_asm_secs.iter().enumerate() {
            let s = &self.asm_modules[mod_i].sections[si];
            if s.relocs.is_empty() {
                continue;
            }
            let relocs = s
                .relocs
                .iter()
                .map(|r| Rel {
                    r_offset: r.offset,
                    r_sym: match r.target {
                        AsRelocTarget::Symbol(sk) => asm_sym_elf_idx[mod_i][sk],
                        AsRelocTarget::Section(ck) => asm_sec_sym_ids[mod_i][ck],
                    },
                    r_type: r.rtype,
                    r_addend: r.addend,
                })
                .collect();
            asm_rela_slot_for_kept[kept_k] = Some(planned_relas.len());
            planned_relas.push(PlannedRela {
                name: format!(".rela{}", s.name),
                target_sec: kept_asm_sec_ids[kept_k],
                extra_flags: s.flags & SHF_GROUP,
                relocs,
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
                sym_name_ids.push(cstr_prefix(&ps.name).map(|b| writer.add_string(b)));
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

            let asm_group_infos: Vec<(SymbolIndex, Vec<SectionIndex>)> = asm_groups
                .iter()
                .enumerate()
                .map(|(gi, (mod_i, sig))| {
                    let mut members = Vec::new();
                    for (kept_k, &(km, ksi)) in kept_asm_secs.iter().enumerate() {
                        if km == *mod_i && self.asm_modules[km].sections[ksi].group.as_deref() == Some(sig) {
                            members.push(kept_asm_sec_ids[kept_k]);
                            if let Some(r_slot) = asm_rela_slot_for_kept[kept_k] {
                                members.push(rela_sec_slots[r_slot].0);
                            }
                        }
                    }
                    let sig_sym = match &group_sym_sources[gi] {
                        GroupSymSource::LocalSynthesized(sid) => *sid,
                        GroupSymSource::AsmSymbol(mi, si) => asm_sym_elf_idx[*mi][*si],
                        GroupSymSource::ByName(name) => sym_index_by_name[name],
                    };
                    (SymbolIndex(sig_sym), members)
                })
                .collect();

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
                for rel in &pr.relocs {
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
    let b = s.as_bytes();
    let trimmed = b.iter().position(|&c| c == 0).map_or(b, |n| &b[..n]);
    (!trimmed.is_empty()).then_some(trimmed)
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
