//! ELF64 little-endian `ET_REL` writer backed by `object::elf` Pod headers/tables.
//!
//! Layout: user sections in creation order, each followed by its `.rela.<name>`, then
//! `.note.GNU-stack` (non-executable stack marker, added unless the source declared one),
//! `.symtab` (locals first, `sh_info` = first global), `.strtab`, `.shstrtab`.

use std::mem::size_of;

use object::elf::{
    ELFCLASS64, ELFDATA2LSB, ELFMAG, EM_AARCH64, EM_X86_64, ET_REL, EV_CURRENT, FileHeader64,
    GRP_COMDAT, Ident, Rela64, SectionHeader64, SHN_ABS, SHN_COMMON, SHN_LORESERVE, SHN_UNDEF,
    SHN_XINDEX, SHT_GROUP, SHT_NOBITS, SHT_NULL, SHT_PROGBITS, SHT_RELA, SHT_STRTAB, SHT_SYMTAB,
    SHT_SYMTAB_SHNDX, STB_GLOBAL, STB_LOCAL, STB_WEAK, STT_FILE, STT_SECTION, Sym64,
};
use object::pod::{bytes_of, bytes_of_slice};
use object::{I64, LittleEndian as LE, U16, U32, U64};
use rustc_hash::FxHashMap;

use crate::asm::SHF_GROUP;
use crate::{Arch, Binding, Module, RelocTarget, SymbolSection};

const SHF_INFO_LINK: u64 = object::elf::SHF_INFO_LINK as u64;

struct Strtab {
    data: Vec<u8>,
    seen: FxHashMap<String, u32>,
}

impl Strtab {
    fn new() -> Self {
        Self {
            data: vec![0],
            seen: FxHashMap::default(),
        }
    }
    fn add(&mut self, s: &str) -> u32 {
        if s.is_empty() {
            return 0;
        }
        if let Some(&o) = self.seen.get(s) {
            return o;
        }
        let o = self.data.len() as u32;
        self.data.extend_from_slice(s.as_bytes());
        self.data.push(0);
        self.seen.insert(s.to_string(), o);
        o
    }
}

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

pub(crate) fn write(m: &Module) -> Vec<u8> {
    let mut groups: Vec<&str> = Vec::new();
    for s in &m.sections {
        if let Some(g) = &s.group
            && !groups.contains(&g.as_str())
        {
            groups.push(g);
        }
    }
    let mut next = 1 + groups.len();
    let mut shndx = Vec::with_capacity(m.sections.len());
    let mut rela_ndx = Vec::with_capacity(m.sections.len());
    for s in &m.sections {
        shndx.push(next);
        next += 1;
        rela_ndx.push(if s.relocs.is_empty() {
            0
        } else {
            let r = next;
            next += 1;
            r
        });
    }
    let has_stack_note = m.sections.iter().any(|s| s.name == ".note.GNU-stack");
    if !has_stack_note {
        next += 1;
    }
    let symtab_ndx = next as u32;

    // --- symbol table (deferred st_name so string table insertion order matches syms) ---
    let mut syms: Vec<(&str, Sym64<LE>, u32)> = vec![("", sym64(0, 0, 0, SHN_UNDEF, 0, 0), 0)];
    let encode_shndx = |sec_ndx: usize| -> (u16, u32) {
        if sec_ndx >= SHN_LORESERVE as usize {
            (SHN_XINDEX, sec_ndx as u32)
        } else {
            (sec_ndx as u16, 0)
        }
    };
    let conv = |s: &crate::Symbol| -> (Sym64<LE>, u32) {
        let bind = match s.binding {
            Binding::Local => STB_LOCAL,
            Binding::Global => STB_GLOBAL,
            Binding::Weak => STB_WEAK,
        };
        let (sh, xsh) = match s.section {
            SymbolSection::Undefined => (SHN_UNDEF, 0),
            SymbolSection::Absolute => (SHN_ABS, 0),
            SymbolSection::Common => (SHN_COMMON, 0),
            SymbolSection::Section(i) => encode_shndx(shndx[i]),
        };
        (
            sym64(0, (bind << 4) | (s.kind & 0xf), s.visibility & 3, sh, s.value, s.size),
            xsh,
        )
    };
    let mut sym_index = vec![0u32; m.symbols.len()];
    for (i, s) in m.symbols.iter().enumerate() {
        if s.binding == Binding::Local && s.kind == STT_FILE {
            sym_index[i] = syms.len() as u32;
            let (sym, xsh) = conv(s);
            syms.push((&s.name, sym, xsh));
        }
    }
    let mut sec_sym = vec![0u32; m.sections.len()];
    for s in &m.sections {
        for r in &s.relocs {
            if let RelocTarget::Section(i) = r.target
                && sec_sym[i] == 0
            {
                sec_sym[i] = syms.len() as u32;
                let (sh, xsh) = encode_shndx(shndx[i]);
                syms.push(("", sym64(0, STT_SECTION, 0, sh, 0, 0), xsh));
            }
        }
    }
    for (i, s) in m.symbols.iter().enumerate() {
        if s.binding == Binding::Local && s.kind != STT_FILE {
            sym_index[i] = syms.len() as u32;
            let (sym, xsh) = conv(s);
            syms.push((&s.name, sym, xsh));
        }
    }
    let mut group_sym = Vec::with_capacity(groups.len());
    for (gi, g) in groups.iter().enumerate() {
        match m.symbols.iter().position(|s| s.name == *g) {
            Some(i) => group_sym.push(Err(i)),
            None => {
                group_sym.push(Ok(syms.len() as u32));
                let (sh, xsh) = encode_shndx(1 + gi);
                syms.push((*g, sym64(0, 0, 0, sh, 0, 0), xsh));
            }
        }
    }
    let first_global = syms.len() as u32;
    for (i, s) in m.symbols.iter().enumerate() {
        if s.binding != Binding::Local {
            sym_index[i] = syms.len() as u32;
            let (sym, xsh) = conv(s);
            syms.push((&s.name, sym, xsh));
        }
    }

    let need_symtab_shndx = syms.iter().any(|&(_, _, xsh)| xsh != 0);
    let strtab_ndx = if need_symtab_shndx {
        symtab_ndx + 2
    } else {
        symtab_ndx + 1
    };

    let mut strtab = Strtab::new();
    let mut xindex_words: Vec<U32<LE>> = if need_symtab_shndx {
        Vec::with_capacity(syms.len())
    } else {
        Vec::new()
    };
    let raw_syms: Vec<Sym64<LE>> = syms
        .into_iter()
        .map(|(nm, mut sym, xsh)| {
            sym.st_name = U32::new(LE, strtab.add(nm));
            if need_symtab_shndx {
                xindex_words.push(U32::new(LE, xsh));
            }
            sym
        })
        .collect();
    let symtab = bytes_of_slice(&raw_syms).to_vec();

    // --- section headers & payloads -----------------------------------------------------
    let mut shstr = Strtab::new();
    let mut shdrs: Vec<(SectionHeader64<LE>, Vec<u8>)> = Vec::with_capacity(next + 3);
    shdrs.push((shdr64(0, SHT_NULL, 0, 0, 0, 0, 0, 0), Vec::new()));

    for (gi, g) in groups.iter().enumerate() {
        let mut words = vec![U32::new(LE, GRP_COMDAT)];
        for (i, s) in m.sections.iter().enumerate() {
            if s.group.as_deref() == Some(g) {
                words.push(U32::new(LE, shndx[i] as u32));
                if rela_ndx[i] != 0 {
                    words.push(U32::new(LE, rela_ndx[i] as u32));
                }
            }
        }
        let info = group_sym[gi].unwrap_or_else(|i| sym_index[i]);
        let data = bytes_of_slice(&words).to_vec();
        let nm = shstr.add(".group");
        shdrs.push((
            shdr64(nm, SHT_GROUP, 0, symtab_ndx, info, 4, 4, data.len() as u64),
            data,
        ));
    }
    for (i, s) in m.sections.iter().enumerate() {
        let size = if s.kind == SHT_NOBITS { s.size } else { s.data.len() as u64 };
        let nm = shstr.add(&s.name);
        shdrs.push((
            shdr64(nm, s.kind, s.flags, 0, 0, s.align.max(1), s.entsize, size),
            s.data.clone(),
        ));
        if !s.relocs.is_empty() {
            let relas: Vec<Rela64<LE>> = s
                .relocs
                .iter()
                .map(|r| {
                    let sym = match r.target {
                        RelocTarget::Symbol(k) => sym_index[k],
                        RelocTarget::Section(k) => sec_sym[k],
                    };
                    Rela64 {
                        r_offset: U64::new(LE, r.offset),
                        r_info: U64::new(LE, ((sym as u64) << 32) | r.rtype as u64),
                        r_addend: I64::new(LE, r.addend),
                    }
                })
                .collect();
            let data = bytes_of_slice(&relas).to_vec();
            let rnm = shstr.add(&format!(".rela{}", s.name));
            shdrs.push((
                shdr64(
                    rnm,
                    SHT_RELA,
                    SHF_INFO_LINK | (s.flags & SHF_GROUP),
                    symtab_ndx,
                    shndx[i] as u32,
                    8,
                    size_of::<Rela64<LE>>() as u64,
                    data.len() as u64,
                ),
                data,
            ));
        }
    }
    if !has_stack_note {
        let nm = shstr.add(".note.GNU-stack");
        shdrs.push((shdr64(nm, SHT_PROGBITS, 0, 0, 0, 1, 0, 0), Vec::new()));
    }
    let sym_nm = shstr.add(".symtab");
    shdrs.push((
        shdr64(
            sym_nm,
            SHT_SYMTAB,
            0,
            strtab_ndx,
            first_global,
            8,
            size_of::<Sym64<LE>>() as u64,
            symtab.len() as u64,
        ),
        symtab,
    ));
    if need_symtab_shndx {
        let xndx_nm = shstr.add(".symtab_shndx");
        let xndx_bytes = bytes_of_slice(&xindex_words).to_vec();
        shdrs.push((
            shdr64(
                xndx_nm,
                SHT_SYMTAB_SHNDX,
                0,
                symtab_ndx,
                0,
                4,
                4,
                xndx_bytes.len() as u64,
            ),
            xndx_bytes,
        ));
    }
    let str_nm = shstr.add(".strtab");
    shdrs.push((
        shdr64(str_nm, SHT_STRTAB, 0, 0, 0, 1, 0, strtab.data.len() as u64),
        strtab.data,
    ));
    let shstr_nm = shstr.add(".shstrtab");
    let shstr_data = shstr.data;
    shdrs.push((
        shdr64(shstr_nm, SHT_STRTAB, 0, 0, 0, 1, 0, shstr_data.len() as u64),
        shstr_data,
    ));

    // --- file image ---------------------------------------------------------------------
    let mut out = vec![0u8; size_of::<FileHeader64<LE>>()];
    let mut raw_shdrs = Vec::with_capacity(shdrs.len());
    for (mut sh, data) in shdrs {
        let ty = sh.sh_type.get(LE);
        let align = sh.sh_addralign.get(LE).max(1) as usize;
        if ty != SHT_NULL {
            let pad = (align - out.len() % align) % align;
            out.resize(out.len() + pad, 0);
            sh.sh_offset = U64::new(LE, out.len() as u64);
        }
        if ty != SHT_NOBITS {
            out.extend_from_slice(&data);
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
    let pad = (8 - out.len() % 8) % 8;
    out.resize(out.len() + pad, 0);
    let shoff = out.len() as u64;
    out.extend_from_slice(bytes_of_slice(&raw_shdrs));

    let ehdr = FileHeader64 {
        e_ident: Ident {
            magic: ELFMAG,
            class: ELFCLASS64,
            data: ELFDATA2LSB,
            version: EV_CURRENT,
            os_abi: 0,
            abi_version: 0,
            padding: [0; 7],
        },
        e_type: U16::new(LE, ET_REL),
        e_machine: U16::new(
            LE,
            match m.arch {
                Arch::Aarch64 => EM_AARCH64,
                Arch::X86_64 => EM_X86_64,
            },
        ),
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
