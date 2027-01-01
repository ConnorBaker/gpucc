//! ELF64 little-endian `ET_REL` writer backed by [`object::write::elf::Writer`].
//!
//! Layout: COMDAT `.group` sections first, then user sections in creation order (each followed
//! immediately by its `.rela.<name>`), `.note.GNU-stack` (non-executable stack marker, added
//! unless the source declared one), `.symtab` (`STB_LOCAL` before `sh_info`), optional
//! `.symtab_shndx` (`SHN_XINDEX`), tail-merged `.strtab`, and tail-merged `.shstrtab`.

use std::mem::size_of;

use object::Endianness;
use object::elf::{
    EM_AARCH64, EM_X86_64, ET_REL, Rela64, SHN_ABS, SHN_COMMON, SHN_UNDEF, SHT_NOBITS,
    SHT_PROGBITS, SHT_RELA, STB_GLOBAL, STB_LOCAL, STB_WEAK, STT_FILE, STT_SECTION,
};
use object::write::StringId;
use object::write::elf::{
    FileHeader, Rel, SectionHeader, SectionIndex, Sym, SymbolIndex, Writer,
};

use crate::asm::SHF_GROUP;
use crate::{Arch, Binding, Module, RelocTarget, SymbolSection};

const SHF_INFO_LINK: u64 = object::elf::SHF_INFO_LINK as u64;

struct PendingSym<'a> {
    name: &'a str,
    section: Option<SectionIndex>,
    shndx: u16,
    info: u8,
    other: u8,
    value: u64,
    size: u64,
}

#[inline]
fn cstr_prefix(s: &str) -> Option<&[u8]> {
    let b = s.as_bytes();
    let trimmed = b.iter().position(|&c| c == 0).map_or(b, |n| &b[..n]);
    (!trimmed.is_empty()).then_some(trimmed)
}

#[inline]
fn plain_shdr(
    name: Option<StringId>,
    sh_type: u32,
    sh_flags: u64,
    sh_offset: usize,
    sh_size: u64,
    sh_addralign: u64,
    sh_entsize: u64,
) -> SectionHeader {
    SectionHeader {
        name,
        sh_type,
        sh_flags,
        sh_addr: 0,
        sh_offset: sh_offset as u64,
        sh_size,
        sh_link: 0,
        sh_info: 0,
        sh_addralign,
        sh_entsize,
    }
}

pub(crate) fn write<'a>(m: &'a Module) -> Vec<u8> {
    let mut groups: Vec<&str> = Vec::new();
    for s in &m.sections {
        if let Some(g) = &s.group
            && !groups.contains(&g.as_str())
        {
            groups.push(g);
        }
    }
    let rela_names: Vec<String> = m
        .sections
        .iter()
        .map(|s| if s.relocs.is_empty() { String::new() } else { format!(".rela{}", s.name) })
        .collect();
    let has_stack_note = m.sections.iter().any(|s| s.name == ".note.GNU-stack");

    let mut out = Vec::new();
    let mut syms: Vec<PendingSym<'_>> = Vec::new();
    {
        let mut writer = Writer::new(Endianness::Little, true, &mut out);
        writer.reserve_file_header();
        writer.reserve_null_section_index();

        let grp_secs: Vec<(SectionIndex, StringId)> = (0..groups.len())
            .map(|_| (writer.reserve_section_index(), writer.add_section_name(b".group")))
            .collect();

        let mut sec_slots = Vec::with_capacity(m.sections.len());
        let mut rela_slots = Vec::with_capacity(m.sections.len());
        for (i, s) in m.sections.iter().enumerate() {
            sec_slots.push((
                writer.reserve_section_index(),
                cstr_prefix(&s.name).map(|b| writer.add_section_name(b)),
            ));
            rela_slots.push((!s.relocs.is_empty()).then(|| {
                let r_idx = writer.reserve_section_index();
                let r_nm = cstr_prefix(&rela_names[i])
                    .map(|b| writer.add_section_name(b))
                    .unwrap_or_else(|| writer.add_section_name(b".rela"));
                (r_idx, r_nm)
            }));
        }

        let stack_note_slot = (!has_stack_note)
            .then(|| (writer.reserve_section_index(), writer.add_section_name(b".note.GNU-stack")));

        syms.push(PendingSym {
            name: "",
            section: None,
            shndx: SHN_UNDEF,
            info: 0,
            other: 0,
            value: 0,
            size: 0,
        });
        let conv = |s: &'a crate::Symbol| -> PendingSym<'a> {
            let bind = match s.binding {
                Binding::Local => STB_LOCAL,
                Binding::Global => STB_GLOBAL,
                Binding::Weak => STB_WEAK,
            };
            let (section, shndx) = match s.section {
                SymbolSection::Undefined => (None, SHN_UNDEF),
                SymbolSection::Absolute => (None, SHN_ABS),
                SymbolSection::Common => (None, SHN_COMMON),
                SymbolSection::Section(i) => (Some(sec_slots[i].0), 0),
            };
            PendingSym {
                name: &s.name,
                section,
                shndx,
                info: (bind << 4) | (s.kind & 0xf),
                other: s.visibility & 3,
                value: s.value,
                size: s.size,
            }
        };

        let mut sym_index = vec![0u32; m.symbols.len()];
        for (i, s) in m.symbols.iter().enumerate() {
            if s.binding == Binding::Local && s.kind == STT_FILE {
                sym_index[i] = syms.len() as u32;
                syms.push(conv(s));
            }
        }
        let mut sec_sym = vec![0u32; m.sections.len()];
        for s in &m.sections {
            for r in &s.relocs {
                if let RelocTarget::Section(i) = r.target
                    && sec_sym[i] == 0
                {
                    sec_sym[i] = syms.len() as u32;
                    syms.push(PendingSym {
                        name: "",
                        section: Some(sec_slots[i].0),
                        shndx: 0,
                        info: STT_SECTION,
                        other: 0,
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
        let mut group_sym = Vec::with_capacity(groups.len());
        for (gi, &g) in groups.iter().enumerate() {
            match m.symbols.iter().position(|s| s.name == g) {
                Some(i) => group_sym.push(Err(i)),
                None => {
                    group_sym.push(Ok(syms.len() as u32));
                    syms.push(PendingSym {
                        name: g,
                        section: Some(grp_secs[gi].0),
                        shndx: 0,
                        info: 0,
                        other: 0,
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
        writer.reserve_shstrtab_section_index();

        let mut grp_members = Vec::with_capacity(groups.len());
        let mut grp_offsets = Vec::with_capacity(groups.len());
        for &g in &groups {
            let mut members = Vec::new();
            for (i, s) in m.sections.iter().enumerate() {
                if s.group.as_deref() == Some(g) {
                    members.push(sec_slots[i].0);
                    if let Some((r_idx, _)) = rela_slots[i] {
                        members.push(r_idx);
                    }
                }
            }
            grp_offsets.push(writer.reserve_comdat(members.len()));
            grp_members.push(members);
        }

        let mut sec_offsets = Vec::with_capacity(m.sections.len());
        let mut rela_offsets = Vec::with_capacity(m.sections.len());
        for s in &m.sections {
            let align = (s.align.max(1) as usize).next_power_of_two();
            let file_len = if s.kind == SHT_NOBITS { 0 } else { s.data.len() };
            sec_offsets.push(writer.reserve(file_len, align));
            rela_offsets.push(if s.relocs.is_empty() {
                0
            } else {
                writer.reserve_relocations(s.relocs.len(), true)
            });
        }
        let stack_note_offset = stack_note_slot.map_or(0, |_| writer.reserve(0, 1));

        writer.reserve_symtab();
        writer.reserve_symtab_shndx();
        writer.reserve_strtab();
        writer.reserve_shstrtab();
        writer.reserve_section_headers();

        let e_machine = match m.arch {
            Arch::Aarch64 => EM_AARCH64,
            Arch::X86_64 => EM_X86_64,
        };
        writer
            .write_file_header(&FileHeader {
                os_abi: 0,
                abi_version: 0,
                e_type: ET_REL,
                e_machine,
                e_entry: 0,
                e_flags: 0,
            })
            .expect("infallible Vec buffer");

        for members in &grp_members {
            writer.write_comdat_header();
            for &entry in members {
                writer.write_comdat_entry(entry);
            }
        }
        for s in &m.sections {
            writer.write_align((s.align.max(1) as usize).next_power_of_two());
            if s.kind != SHT_NOBITS {
                writer.write(&s.data);
            }
            if !s.relocs.is_empty() {
                writer.write_align_relocation();
                for r in &s.relocs {
                    let r_sym = match r.target {
                        RelocTarget::Symbol(k) => sym_index[k],
                        RelocTarget::Section(k) => sec_sym[k],
                    };
                    writer.write_relocation(
                        true,
                        &Rel { r_offset: r.offset, r_sym, r_type: r.rtype, r_addend: r.addend },
                    );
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
        writer.write_shstrtab();

        writer.write_null_section_header();
        for (gi, members) in grp_members.iter().enumerate() {
            let sig_sym = group_sym[gi].unwrap_or_else(|i| sym_index[i]);
            writer.write_comdat_section_header(
                grp_secs[gi].1,
                symtab_index,
                SymbolIndex(sig_sym),
                grp_offsets[gi],
                members.len(),
            );
        }

        let rela_ent = size_of::<Rela64<Endianness>>() as u64;
        for (i, s) in m.sections.iter().enumerate() {
            let sh_size = if s.kind == SHT_NOBITS { s.size } else { s.data.len() as u64 };
            writer.write_section_header(&plain_shdr(
                sec_slots[i].1,
                s.kind,
                s.flags,
                sec_offsets[i],
                sh_size,
                s.align.max(1),
                s.entsize,
            ));
            if let Some((_, r_nm)) = rela_slots[i] {
                let grp_flag = s.flags & SHF_GROUP;
                if grp_flag == 0 {
                    writer.write_relocation_section_header(
                        r_nm,
                        sec_slots[i].0,
                        symtab_index,
                        rela_offsets[i],
                        s.relocs.len(),
                        true,
                    );
                } else {
                    writer.write_section_header(&SectionHeader {
                        name: Some(r_nm),
                        sh_type: SHT_RELA,
                        sh_flags: SHF_INFO_LINK | grp_flag,
                        sh_addr: 0,
                        sh_offset: rela_offsets[i] as u64,
                        sh_size: (s.relocs.len() as u64) * rela_ent,
                        sh_link: symtab_index.0,
                        sh_info: sec_slots[i].0.0,
                        sh_addralign: 8,
                        sh_entsize: rela_ent,
                    });
                }
            }
        }
        if let Some((_, nm)) = stack_note_slot {
            writer.write_section_header(&plain_shdr(
                Some(nm),
                SHT_PROGBITS,
                0,
                stack_note_offset,
                0,
                1,
                0,
            ));
        }
        writer.write_symtab_section_header(first_global);
        writer.write_symtab_shndx_section_header();
        writer.write_strtab_section_header();
        writer.write_shstrtab_section_header();
        debug_assert_eq!(writer.reserved_len(), writer.len());
    }
    out
}
