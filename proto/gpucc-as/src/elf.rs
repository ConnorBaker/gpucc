//! ELF64 little-endian `ET_REL` writer.
//!
//! Layout: user sections in creation order, each followed by its `.rela.<name>`, then
//! `.note.GNU-stack` (non-executable stack marker, added unless the source declared one),
//! `.symtab` (locals first, `sh_info` = first global), `.strtab`, `.shstrtab`.

use std::collections::HashMap;

use crate::asm::{SHF_GROUP, SHT_NOBITS, SHT_PROGBITS};
use crate::{Arch, Binding, Module, RelocTarget, SymbolSection};

const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_GROUP: u32 = 17;
const SHF_INFO_LINK: u64 = 0x40;
const STT_SECTION: u8 = 3;
const STT_FILE: u8 = 4;
const SHN_ABS: u16 = 0xfff1;
const SHN_COMMON: u16 = 0xfff2;

#[derive(Default)]
struct Strtab {
    data: Vec<u8>,
    seen: HashMap<String, u32>,
}

impl Strtab {
    fn new() -> Strtab {
        Strtab { data: vec![0], seen: HashMap::new() }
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

struct Shdr {
    name: String,
    ty: u32,
    flags: u64,
    link: u32,
    info: u32,
    align: u64,
    entsize: u64,
    data: Vec<u8>,
    /// Size for `SHT_NOBITS`.
    size: u64,
}

struct Sym {
    name: String,
    info: u8,
    other: u8,
    shndx: u16,
    value: u64,
    size: u64,
}

pub(crate) fn write(m: &Module) -> Vec<u8> {
    // --- section header numbering -------------------------------------------------------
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
        if s.relocs.is_empty() {
            rela_ndx.push(0);
        } else {
            rela_ndx.push(next);
            next += 1;
        }
    }
    let has_stack_note = m.sections.iter().any(|s| s.name == ".note.GNU-stack");
    if !has_stack_note {
        next += 1;
    }
    let symtab_ndx = next as u32;
    let strtab_ndx = symtab_ndx + 1;

    // --- symbol table -------------------------------------------------------------------
    let mut syms: Vec<Sym> =
        vec![Sym { name: String::new(), info: 0, other: 0, shndx: 0, value: 0, size: 0 }];
    let conv = |s: &crate::Symbol| {
        let bind = match s.binding {
            Binding::Local => 0u8,
            Binding::Global => 1,
            Binding::Weak => 2,
        };
        let sh = match s.section {
            SymbolSection::Undefined => 0,
            SymbolSection::Absolute => SHN_ABS,
            SymbolSection::Common => SHN_COMMON,
            SymbolSection::Section(i) => shndx[i] as u16,
        };
        Sym {
            name: s.name.clone(),
            info: (bind << 4) | (s.kind & 0xf),
            other: s.visibility & 3,
            shndx: sh,
            value: s.value,
            size: s.size,
        }
    };
    // FILE symbols first, by convention.
    let mut sym_index = vec![0u32; m.symbols.len()];
    for (i, s) in m.symbols.iter().enumerate() {
        if s.binding == Binding::Local && s.kind == STT_FILE {
            sym_index[i] = syms.len() as u32;
            syms.push(conv(s));
        }
    }
    // Section symbols for sections that relocations refer to.
    let mut sec_sym = vec![0u32; m.sections.len()];
    for s in &m.sections {
        for r in &s.relocs {
            if let RelocTarget::Section(i) = r.target
                && sec_sym[i] == 0
            {
                sec_sym[i] = syms.len() as u32;
                syms.push(Sym {
                    name: String::new(),
                    info: STT_SECTION,
                    other: 0,
                    shndx: shndx[i] as u16,
                    value: 0,
                    size: 0,
                });
            }
        }
    }
    for (i, s) in m.symbols.iter().enumerate() {
        if s.binding == Binding::Local && s.kind != STT_FILE {
            sym_index[i] = syms.len() as u32;
            syms.push(conv(s));
        }
    }
    // Group signatures that name no existing symbol become local symbols of the first member.
    let mut group_sym = Vec::with_capacity(groups.len());
    for g in &groups {
        match m.symbols.iter().position(|s| s.name == *g) {
            Some(i) => group_sym.push(Err(i)),
            None => {
                let first = m.sections.iter().position(|s| s.group.as_deref() == Some(g)).unwrap_or(0);
                group_sym.push(Ok(syms.len() as u32));
                syms.push(Sym {
                    name: (*g).to_string(),
                    info: 0,
                    other: 0,
                    shndx: shndx[first] as u16,
                    value: 0,
                    size: 0,
                });
            }
        }
    }
    let first_global = syms.len() as u32;
    for (i, s) in m.symbols.iter().enumerate() {
        if s.binding != Binding::Local {
            sym_index[i] = syms.len() as u32;
            syms.push(conv(s));
        }
    }

    let mut strtab = Strtab::new();
    let mut symtab = Vec::with_capacity(syms.len() * 24);
    for s in &syms {
        symtab.extend_from_slice(&strtab.add(&s.name).to_le_bytes());
        symtab.push(s.info);
        symtab.push(s.other);
        symtab.extend_from_slice(&s.shndx.to_le_bytes());
        symtab.extend_from_slice(&s.value.to_le_bytes());
        symtab.extend_from_slice(&s.size.to_le_bytes());
    }

    // --- section headers ----------------------------------------------------------------
    let mut shdrs: Vec<Shdr> = Vec::with_capacity(next + 3);
    shdrs.push(Shdr {
        name: String::new(),
        ty: 0,
        flags: 0,
        link: 0,
        info: 0,
        align: 0,
        entsize: 0,
        data: Vec::new(),
        size: 0,
    });
    for (gi, g) in groups.iter().enumerate() {
        let mut data = 1u32.to_le_bytes().to_vec(); // GRP_COMDAT
        for (i, s) in m.sections.iter().enumerate() {
            if s.group.as_deref() == Some(g) {
                data.extend_from_slice(&(shndx[i] as u32).to_le_bytes());
                if rela_ndx[i] != 0 {
                    data.extend_from_slice(&(rela_ndx[i] as u32).to_le_bytes());
                }
            }
        }
        let info = match group_sym[gi] {
            Ok(i) => i,
            Err(i) => sym_index[i],
        };
        shdrs.push(Shdr {
            name: ".group".to_string(),
            ty: SHT_GROUP,
            flags: 0,
            link: symtab_ndx,
            info,
            align: 4,
            entsize: 4,
            data,
            size: 0,
        });
    }
    for (i, s) in m.sections.iter().enumerate() {
        shdrs.push(Shdr {
            name: s.name.clone(),
            ty: s.kind,
            flags: s.flags,
            link: 0,
            info: 0,
            align: s.align.max(1),
            entsize: s.entsize,
            data: s.data.clone(),
            size: s.size,
        });
        if !s.relocs.is_empty() {
            let mut data = Vec::with_capacity(s.relocs.len() * 24);
            for r in &s.relocs {
                let sym = match r.target {
                    RelocTarget::Symbol(k) => sym_index[k],
                    RelocTarget::Section(k) => sec_sym[k],
                };
                data.extend_from_slice(&r.offset.to_le_bytes());
                data.extend_from_slice(&(((sym as u64) << 32) | r.rtype as u64).to_le_bytes());
                data.extend_from_slice(&r.addend.to_le_bytes());
            }
            shdrs.push(Shdr {
                name: format!(".rela{}", s.name),
                ty: SHT_RELA,
                flags: SHF_INFO_LINK | (s.flags & SHF_GROUP),
                link: symtab_ndx,
                info: shndx[i] as u32,
                align: 8,
                entsize: 24,
                data,
                size: 0,
            });
        }
    }
    if !has_stack_note {
        shdrs.push(Shdr {
            name: ".note.GNU-stack".to_string(),
            ty: SHT_PROGBITS,
            flags: 0,
            link: 0,
            info: 0,
            align: 1,
            entsize: 0,
            data: Vec::new(),
            size: 0,
        });
    }
    shdrs.push(Shdr {
        name: ".symtab".to_string(),
        ty: SHT_SYMTAB,
        flags: 0,
        link: strtab_ndx,
        info: first_global,
        align: 8,
        entsize: 24,
        data: symtab,
        size: 0,
    });
    shdrs.push(Shdr {
        name: ".strtab".to_string(),
        ty: SHT_STRTAB,
        flags: 0,
        link: 0,
        info: 0,
        align: 1,
        entsize: 0,
        data: strtab.data,
        size: 0,
    });
    let mut shstr = Strtab::new();
    let mut names: Vec<u32> = shdrs.iter().map(|s| shstr.add(&s.name)).collect();
    names.push(shstr.add(".shstrtab"));
    shdrs.push(Shdr {
        name: ".shstrtab".to_string(),
        ty: SHT_STRTAB,
        flags: 0,
        link: 0,
        info: 0,
        align: 1,
        entsize: 0,
        data: shstr.data,
        size: 0,
    });

    // --- file image ---------------------------------------------------------------------
    let mut out = vec![0u8; 64];
    let mut offsets = Vec::with_capacity(shdrs.len());
    for s in &shdrs {
        let align = s.align.max(1) as usize;
        if s.ty != 0 {
            let pad = (align - out.len() % align) % align;
            out.resize(out.len() + pad, 0);
        }
        offsets.push(if s.ty == 0 { 0 } else { out.len() as u64 });
        if s.ty != SHT_NOBITS {
            out.extend_from_slice(&s.data);
        }
    }
    let pad = (8 - out.len() % 8) % 8;
    out.resize(out.len() + pad, 0);
    let shoff = out.len() as u64;
    for (i, s) in shdrs.iter().enumerate() {
        let size = if s.ty == SHT_NOBITS { s.size } else { s.data.len() as u64 };
        out.extend_from_slice(&names[i].to_le_bytes());
        out.extend_from_slice(&s.ty.to_le_bytes());
        out.extend_from_slice(&s.flags.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&offsets[i].to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&s.link.to_le_bytes());
        out.extend_from_slice(&s.info.to_le_bytes());
        out.extend_from_slice(&s.align.to_le_bytes());
        out.extend_from_slice(&s.entsize.to_le_bytes());
    }

    let machine: u16 = match m.arch {
        Arch::Aarch64 => 183,
        Arch::X86_64 => 62,
    };
    out[0..4].copy_from_slice(b"\x7fELF");
    out[4] = 2; // ELFCLASS64
    out[5] = 1; // ELFDATA2LSB
    out[6] = 1; // EV_CURRENT
    out[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
    out[18..20].copy_from_slice(&machine.to_le_bytes());
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    out[40..48].copy_from_slice(&shoff.to_le_bytes());
    out[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    out[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    out[60..62].copy_from_slice(&(shdrs.len() as u16).to_le_bytes());
    out[62..64].copy_from_slice(&(shdrs.len() as u16 - 1).to_le_bytes()); // e_shstrndx
    out
}
