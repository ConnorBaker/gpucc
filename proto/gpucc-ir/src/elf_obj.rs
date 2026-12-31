//! Zero-dependency standard ELF64 relocatable object (`.o`) emitter for
//! `EM_AARCH64` (`183`) and `EM_X86_64` (`62`).
//!
//! Emits:
//! - Per-function `.text.<func_name>` & `.rela.text.<func_name>` sections for dead-code
//!   section GC (`--gc-sections`) and Identical Code Folding (`--icf`).
//! - `.rodata.str1.1` with `SHF_ALLOC | SHF_MERGE | SHF_STRINGS` (`sh_entsize = 1`)
//!   for cross-TU NUL-terminated string literal deduplication.
//! - Optional `.data` (`SHT_PROGBITS`, `SHF_ALLOC | SHF_WRITE`) and `.bss` (`SHT_NOBITS`,
//!   `SHF_ALLOC | SHF_WRITE`) object symbols (e.g., CUDA fatbin handles & `__constant__` shadows).
//! - Optional `.init_array` (`SHT_INIT_ARRAY`, `SHF_ALLOC | SHF_WRITE`) + `.rela.init_array`
//!   8-byte function-pointer relocations for `__cuda_module_ctor` registration.
//! - Optional embedded NVIDIA `.nv_fatbin` (or `__nv_relfatbin` + `__nv_module_id`) and
//!   24-byte `.nvFatBinSegment` (`__fatBinC_Wrapper_t`, `magic = 0x4662_43B1`).
//! - Proper ELF symbol bindings: `STB_LOCAL` for `static` functions/objects (ordered strictly
//!   before `sh_info`), `STB_GLOBAL` for normal definitions, and `STB_WEAK` for C++
//!   monomorphized template instantiations.

use crate::hir::SymLinkage;

pub const EM_X86_64: u16 = 62;
pub const EM_AARCH64: u16 = 183;

// AArch64 ELF64 relocation codes
pub const R_AARCH64_ABS64: u32 = 257;
pub const R_AARCH64_ADR_PREL_PG_HI21: u32 = 275;
pub const R_AARCH64_ADD_ABS_LO12_NC: u32 = 277;
pub const R_AARCH64_CALL26: u32 = 283;

// x86_64 ELF64 relocation codes
pub const R_X86_64_64: u32 = 1;
pub const R_X86_64_PC32: u32 = 2;
pub const R_X86_64_PLT32: u32 = 4;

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

/// Host `.bss` (zero-initialized) or `.data` (explicitly initialized) object symbol.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataObject {
    pub name: String,
    pub size: u64,
    pub align: u64,
    pub linkage: SymLinkage,
    /// `None` => emitted in `.bss` (`SHT_NOBITS`); `Some(bytes)` => emitted in `.data` (`SHT_PROGBITS`).
    pub init_bytes: Option<Vec<u8>>,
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
    pub funcs: Vec<FuncSection>,
    pub externs: Vec<String>,
    pub data_objects: Vec<DataObject>,
    pub init_array_funcs: Vec<String>,
    pub embedded_fatbin: Option<EmbeddedFatbin>,
}

impl Elf64ObjectBuilder {
    pub fn new(machine: u16) -> Self {
        Self {
            machine,
            rodata_str: Vec::new(),
            rodata_entries: Vec::new(),
            funcs: Vec::new(),
            externs: Vec::new(),
            data_objects: Vec::new(),
            init_array_funcs: Vec::new(),
            embedded_fatbin: None,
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
        let num_funcs = self.funcs.len();

        // Partition `data_objects` into `.data` (initialized) and `.bss` (zero-initialized).
        let mut data_buf: Vec<u8> = Vec::new();
        let mut data_max_align: u64 = 1;
        let mut data_placements: Vec<(usize, u64, u64)> = Vec::new(); // (obj_idx, off, size)

        let mut bss_size: u64 = 0;
        let mut bss_max_align: u64 = 1;
        let mut bss_placements: Vec<(usize, u64, u64)> = Vec::new(); // (obj_idx, off, size)

        for (obj_idx, obj) in self.data_objects.iter().enumerate() {
            let al = obj.align.max(1);
            let sz = obj.size.max(1);
            if let Some(init) = &obj.init_bytes {
                data_max_align = data_max_align.max(al);
                align_vec(&mut data_buf, al as usize);
                let off = data_buf.len() as u64;
                data_buf.extend_from_slice(init);
                if (init.len() as u64) < sz {
                    data_buf.resize(off as usize + sz as usize, 0);
                }
                data_placements.push((obj_idx, off, sz));
            } else {
                bss_max_align = bss_max_align.max(al);
                let rem = bss_size % al;
                if rem != 0 {
                    bss_size += al - rem;
                }
                let off = bss_size;
                bss_size += sz;
                bss_placements.push((obj_idx, off, sz));
            }
        }

        let has_data = !data_placements.is_empty();
        let has_bss = !bss_placements.is_empty();
        let has_init_array = !self.init_array_funcs.is_empty();
        let has_fatbin = self.embedded_fatbin.is_some();
        let has_fatbin_mod_id = self
            .embedded_fatbin
            .as_ref()
            .is_some_and(|fb| fb.rdc);

        // Assign ELF section indices deterministically:
        // 0: SHT_NULL
        // 1..=F: `.text.<func_i>`
        // `.rodata.str1.1`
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
        // (optional) `.rela.init_array`
        // (optional) `.rela.nvFatBinSegment`
        // `.shstrtab`
        let mut next_sec: u16 = 1;
        let func_sec_base: u16 = next_sec;
        next_sec += num_funcs as u16;

        let rodata_sec_idx: u16 = next_sec;
        next_sec += 1;

        let data_sec_idx: Option<u16> = if has_data {
            let s = next_sec;
            next_sec += 1;
            Some(s)
        } else {
            None
        };
        let bss_sec_idx: Option<u16> = if has_bss {
            let s = next_sec;
            next_sec += 1;
            Some(s)
        } else {
            None
        };
        let init_array_sec_idx: Option<u16> = if has_init_array {
            let s = next_sec;
            next_sec += 1;
            Some(s)
        } else {
            None
        };
        let fatbin_sec_idx: Option<u16> = if has_fatbin {
            let s = next_sec;
            next_sec += 1;
            Some(s)
        } else {
            None
        };
        let fatbin_mod_sec_idx: Option<u16> = if has_fatbin_mod_id {
            let s = next_sec;
            next_sec += 1;
            Some(s)
        } else {
            None
        };
        let fatbin_seg_sec_idx: Option<u16> = if has_fatbin {
            let s = next_sec;
            next_sec += 1;
            Some(s)
        } else {
            None
        };

        let gnustack_sec_idx: u16 = next_sec;
        let _ = gnustack_sec_idx;
        next_sec += 1;
        let symtab_sec_idx: u16 = next_sec;
        next_sec += 1;
        let strtab_sec_idx: u16 = next_sec;
        next_sec += 1;

        let funcs_with_relocs: Vec<usize> = (0..num_funcs)
            .filter(|&i| !self.funcs[i].relocs.is_empty())
            .collect();
        next_sec += funcs_with_relocs.len() as u16;

        if has_init_array {
            next_sec += 1; // `.rela.init_array`
        }
        if has_fatbin {
            next_sec += 1; // `.rela.nvFatBinSegment`
        }

        let shstrtab_sec_idx: u16 = next_sec;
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

        // Section symbols for `.text.<func>` and `.rodata.str1.1`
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

        if let Some(d_sec) = data_sec_idx {
            push_elf64_sym(
                &mut symtab_bytes,
                0,
                sym_info(STB_LOCAL, STT_SECTION),
                0,
                d_sec,
                0,
                0,
            );
            next_sym_idx += 1;
        }
        if let Some(b_sec) = bss_sec_idx {
            push_elf64_sym(
                &mut symtab_bytes,
                0,
                sym_info(STB_LOCAL, STT_SECTION),
                0,
                b_sec,
                0,
                0,
            );
            next_sym_idx += 1;
        }

        let mut fatbin_sec_sym_idx: u32 = 0;
        if let Some(fb_sec) = fatbin_sec_idx {
            fatbin_sec_sym_idx = next_sym_idx;
            push_elf64_sym(
                &mut symtab_bytes,
                0,
                sym_info(STB_LOCAL, STT_SECTION),
                0,
                fb_sec,
                0,
                0,
            );
            next_sym_idx += 1;
        }
        if let Some(fb_seg_sec) = fatbin_seg_sec_idx {
            push_elf64_sym(
                &mut symtab_bytes,
                0,
                sym_info(STB_LOCAL, STT_SECTION),
                0,
                fb_seg_sec,
                0,
                0,
            );
            next_sym_idx += 1;
        }
        if let Some(fb_mod_sec) = fatbin_mod_sec_idx {
            push_elf64_sym(
                &mut symtab_bytes,
                0,
                sym_info(STB_LOCAL, STT_SECTION),
                0,
                fb_mod_sec,
                0,
                0,
            );
            next_sym_idx += 1;
        }

        // Local `.LC{i}` symbols for each string in `.rodata.str1.1`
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

        let mut defined_set = std::collections::HashSet::new();

        // `STB_LOCAL` defined functions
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

        // `STB_LOCAL` defined `.data` & `.bss` objects
        if let Some(d_sec) = data_sec_idx {
            for &(obj_idx, off, sz) in &data_placements {
                let obj = &self.data_objects[obj_idx];
                if obj.linkage == SymLinkage::Local {
                    let name_off = strtab.intern(&obj.name);
                    push_elf64_sym(
                        &mut symtab_bytes,
                        name_off,
                        sym_info(STB_LOCAL, STT_OBJECT),
                        0,
                        d_sec,
                        off,
                        sz,
                    );
                    sym_index_by_name.insert(obj.name.clone(), next_sym_idx);
                    defined_set.insert(obj.name.clone());
                    next_sym_idx += 1;
                }
            }
        }
        if let Some(b_sec) = bss_sec_idx {
            for &(obj_idx, off, sz) in &bss_placements {
                let obj = &self.data_objects[obj_idx];
                if obj.linkage == SymLinkage::Local {
                    let name_off = strtab.intern(&obj.name);
                    push_elf64_sym(
                        &mut symtab_bytes,
                        name_off,
                        sym_info(STB_LOCAL, STT_OBJECT),
                        0,
                        b_sec,
                        off,
                        sz,
                    );
                    sym_index_by_name.insert(obj.name.clone(), next_sym_idx);
                    defined_set.insert(obj.name.clone());
                    next_sym_idx += 1;
                }
            }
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

        if let Some(d_sec) = data_sec_idx {
            for &(obj_idx, off, sz) in &data_placements {
                let obj = &self.data_objects[obj_idx];
                if obj.linkage == SymLinkage::Local {
                    continue;
                }
                let bind = match obj.linkage {
                    SymLinkage::Global => STB_GLOBAL,
                    SymLinkage::Weak => STB_WEAK,
                    SymLinkage::Local => unreachable!(),
                };
                let name_off = strtab.intern(&obj.name);
                push_elf64_sym(
                    &mut symtab_bytes,
                    name_off,
                    sym_info(bind, STT_OBJECT),
                    0,
                    d_sec,
                    off,
                    sz,
                );
                sym_index_by_name.insert(obj.name.clone(), next_sym_idx);
                defined_set.insert(obj.name.clone());
                next_sym_idx += 1;
            }
        }
        if let Some(b_sec) = bss_sec_idx {
            for &(obj_idx, off, sz) in &bss_placements {
                let obj = &self.data_objects[obj_idx];
                if obj.linkage == SymLinkage::Local {
                    continue;
                }
                let bind = match obj.linkage {
                    SymLinkage::Global => STB_GLOBAL,
                    SymLinkage::Weak => STB_WEAK,
                    SymLinkage::Local => unreachable!(),
                };
                let name_off = strtab.intern(&obj.name);
                push_elf64_sym(
                    &mut symtab_bytes,
                    name_off,
                    sym_info(bind, STT_OBJECT),
                    0,
                    b_sec,
                    off,
                    sz,
                );
                sym_index_by_name.insert(obj.name.clone(), next_sym_idx);
                defined_set.insert(obj.name.clone());
                next_sym_idx += 1;
            }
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
        for ext in &self.externs {
            if !defined_set.contains(ext) && seen_externs.insert(ext.clone()) {
                all_externs.push(ext.clone());
            }
        }
        for f in &self.funcs {
            for r in &f.relocs {
                if let RelocTarget::Symbol(ref s) = r.target
                    && !defined_set.contains(s)
                    && seen_externs.insert(s.clone())
                {
                    all_externs.push(s.clone());
                }
            }
        }
        for ctor in &self.init_array_funcs {
            if !defined_set.contains(ctor) && seen_externs.insert(ctor.clone()) {
                all_externs.push(ctor.clone());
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

        // Optional `.rela.init_array`
        let abs64_r_type = self.abs64_reloc_type();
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

        // Build `.shstrtab`
        let mut shstrtab = StrTab::new();
        let mut sh_name_funcs = Vec::with_capacity(num_funcs);
        for f in &self.funcs {
            sh_name_funcs.push(shstrtab.intern(&format!(".text.{}", f.name)));
        }
        let sh_name_rodata = shstrtab.intern(".rodata.str1.1");
        let sh_name_data = if has_data {
            shstrtab.intern(".data")
        } else {
            0
        };
        let sh_name_bss = if has_bss {
            shstrtab.intern(".bss")
        } else {
            0
        };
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

        let data_off = if has_data {
            align_vec(&mut out, data_max_align as usize);
            let off = out.len() as u64;
            out.extend_from_slice(&data_buf);
            off
        } else {
            0
        };

        let bss_off = if has_bss {
            align_vec(&mut out, bss_max_align.min(16) as usize);
            out.len() as u64
        } else {
            0
        };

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

        // `.rodata.str1.1`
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

        // Optional `.data`
        if has_data {
            push_elf64_shdr(
                &mut out,
                sh_name_data,
                SHT_PROGBITS,
                SHF_ALLOC | SHF_WRITE,
                0,
                data_off,
                data_buf.len() as u64,
                0,
                0,
                data_max_align,
                0,
            );
        }

        // Optional `.bss`
        if has_bss {
            push_elf64_shdr(
                &mut out,
                sh_name_bss,
                SHT_NOBITS,
                SHF_ALLOC | SHF_WRITE,
                0,
                bss_off,
                bss_size,
                0,
                0,
                bss_max_align,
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
    while !v.len().is_multiple_of(align) {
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
