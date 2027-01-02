//! ELF section attributes. Data can be placed directly through the assembler's
//! section/symbol/RELA columns. Machine functions already have private sections;
//! only their sh_name (and that of any associated RELA) needs to change.
use gpucc_as::{Binding, Module, Reloc, RelocTarget, Section, Symbol, SymbolSection};
use gpucc_ir::{
    MirPipeline, TargetArch,
    mir::{GlobalSectionKind, SymLinkage},
};
use gpucc_ld::elf::*;
use rustc_hash::FxHashMap;

pub(super) fn place_objects(
    pipe: &mut MirPipeline,
    target: TargetArch,
    asm: &mut Option<Module>,
) -> Result<(), String> {
    let annotations = &pipe.split.host_annotations.sections;
    if annotations.is_empty() {
        return Ok(());
    }
    let host = &mut pipe.split.host;
    let arch = gpucc_codegen::host_inline_asm::map_as_arch(target)?;
    let rtype = if target == TargetArch::AArch64 {
        R_AARCH64_ABS64
    } else {
        R_X86_64_64
    };
    let module = asm.get_or_insert_with(|| Module {
        arch,
        sections: vec![],
        symbols: vec![],
    });
    let mut symbols: FxHashMap<_, _> = module
        .symbols
        .iter()
        .enumerate()
        .map(|(i, s)| (s.name.clone(), i))
        .collect();
    let mut sections = FxHashMap::default();
    let code: rustc_hash::FxHashSet<_> = host
        .funcs
        .iter()
        .filter_map(|f| annotations.get(&f.name))
        .collect();
    let mut retained = Vec::new();
    for g in std::mem::take(&mut host.globals) {
        let Some(name) = annotations.get(&g.name).filter(|_| !g.section.is_extern()) else {
            retained.push(g);
            continue;
        };
        if code.contains(name) {
            return Err(format!("section type conflict for `{name}`"));
        }
        let mut flags = SHF_ALLOC;
        if g.section != GlobalSectionKind::Rodata {
            flags |= SHF_WRITE;
        }
        if g.section.is_tls() {
            flags |= SHF_TLS;
        }
        // Match GNU as section families, including priority and per-symbol
        // suffixes. A similarly prefixed name such as .bssdata is unrelated.
        let family = name.strip_prefix('.').and_then(|s| s.split('.').next());
        let (kind, entsize) = match family {
            Some("bss" | "tbss") => (SHT_NOBITS, 0),
            Some("init_array") => (SHT_INIT_ARRAY, 8),
            Some("fini_array") => (SHT_FINI_ARRAY, 8),
            Some("preinit_array") => (SHT_PREINIT_ARRAY, 8),
            _ => (SHT_PROGBITS, 0),
        };
        let index = *sections.entry(name).or_insert_with(|| {
            module.sections.push(Section {
                name: name.clone(),
                kind,
                flags,
                align: 1,
                entsize,
                data: vec![],
                size: 0,
                relocs: vec![],
                group: None,
            });
            module.sections.len() - 1
        });
        let section = &mut module.sections[index];
        if section.flags != flags {
            return Err(format!("section type conflict for `{name}`"));
        }
        let align = u64::from(g.align);
        section.align = section.align.max(align);
        let value = align_up(section.size, align);
        section.size = value + u64::from(g.size);
        if kind == SHT_NOBITS {
            if g.init_bytes.iter().any(|&b| b != 0) || !g.relocs.is_empty() {
                return Err(format!("nonzero initializer in `{name}`"));
            }
        } else {
            section.data.resize(value as usize, 0);
            section.data.extend_from_slice(&g.init_bytes);
            section.data.resize(section.size as usize, 0);
        }
        let mut symbol = |name: &str| {
            *symbols.entry(name.to_owned()).or_insert_with(|| {
                module.symbols.push(Symbol {
                    name: name.into(),
                    section: SymbolSection::Undefined,
                    value: 0,
                    size: 0,
                    binding: Binding::Global,
                    kind: STT_NOTYPE,
                    visibility: 0,
                });
                module.symbols.len() - 1
            })
        };
        for r in &g.relocs {
            section.relocs.push(Reloc {
                offset: value + r.offset,
                rtype,
                target: RelocTarget::Symbol(symbol(&r.symbol)),
                addend: r.addend,
            });
        }
        let id = symbol(&g.name);
        let s = &mut module.symbols[id];
        if s.section != SymbolSection::Undefined {
            return Err(format!("duplicate definition of `{}`", g.name));
        }
        s.section = SymbolSection::Section(index);
        s.value = value;
        s.size = g.size.into();
        s.binding = match g.linkage {
            SymLinkage::Local => Binding::Local,
            SymLinkage::Weak => Binding::Weak,
            SymLinkage::Global => Binding::Global,
        };
        s.kind = if g.section.is_tls() {
            STT_TLS
        } else {
            STT_OBJECT
        };
        s.visibility = host
            .sym_visibilities
            .get(&g.name)
            .copied()
            .unwrap_or_default() as u8;
        if g.section.is_tls() {
            retained.push(gpucc_ir::mir::MirGlobalVar {
                section: GlobalSectionKind::TlsExtern,
                ..g
            });
        }
    }
    host.globals = retained;
    Ok(())
}

/// Append an extended section-name table. Existing name offsets remain
/// valid, including suffix-shared names. Never rewrite symbol strings.
pub(super) fn name_code(bytes: &mut Vec<u8>, pipe: &MirPipeline) -> Result<(), LinkError> {
    let names = &pipe.split.host_annotations.sections;
    if names.is_empty() {
        return Ok(());
    }
    let base = read_u64_le(bytes, 40)? as usize;
    // ELF64 extended section indices live in section header zero.
    let count = match read_u16_le(bytes, 60)? {
        0 => read_u64_le(bytes, base + 32)? as usize,
        n => n as usize,
    };
    let names_idx = match read_u16_le(bytes, 62)? {
        SHN_XINDEX => read_u32_le(bytes, base + 40)? as usize,
        n => n as usize,
    };
    let str_hdr = base + ELF64_SHDR_SIZE * names_idx;
    let off = read_u64_le(bytes, str_hdr + 24)? as usize;
    let size = read_u64_le(bytes, str_hdr + 32)? as usize;
    let mut strings = bytes
        .get(off..off.saturating_add(size))
        .ok_or_else(|| LinkError::Parse("invalid section string table".into()))?
        .to_vec();
    for i in 1..count {
        let header = base + i * ELF64_SHDR_SIZE;
        let name = read_cstr(&strings, read_u32_le(bytes, header)? as usize)?;
        let (prefix, symbol) = if let Some(s) = name.strip_prefix(".rela.text.") {
            (".rela", s)
        } else if let Some(s) = name.strip_prefix(".text.") {
            ("", s)
        } else {
            continue;
        };
        let Some(section) = names.get(symbol) else {
            continue;
        };
        write_u32_le(bytes, header, strings.len() as u32);
        strings.extend_from_slice(prefix.as_bytes());
        strings.extend_from_slice(section.as_bytes());
        strings.push(0);
    }
    if strings.len() != size {
        let offset = bytes.len();
        write_u64_le(bytes, str_hdr + 24, offset as u64);
        write_u64_le(bytes, str_hdr + 32, strings.len() as u64);
        bytes.extend(strings);
    }
    Ok(())
}
