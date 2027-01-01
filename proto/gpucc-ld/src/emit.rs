//! ELF64 (`ET_EXEC` & `ET_DYN` PIE / `-shared` `.so`) binary emitter, dynamic table serializer,
//! TLS / PLT / AArch64 veneer encoder, and zero-`unsafe` parallel `split_at_mut` relocation scatter.

use rayon::prelude::*;
use rustc_hash::FxHashSet;

use crate::dynlink::{
    encode_aarch64_veneer, encode_got_plt_section, encode_iplt_section, encode_plt_section,
    plt_slot_vma,
};
use crate::elf::*;
use crate::gc_icf::{is_unwind_metadata_section, GcResult, MergedStringPool};
use crate::ingest::{worker_count, ColumnarStore};
use crate::layout::{
    compute_static_tls_tprel, compute_weak_undef_static_tls_le_tprel,
    compute_weak_undef_static_tls_tprel, decompose_got_addend, is_linker_defined_symbol,
    ChunkPayload, DynRelaPlan, DynTagKind, GotKey, LinkLayout, PlacedChunk, VeneerTarget,
    RELA_IPLT_END_SYMBOL, RELA_IPLT_START_SYMBOL,
};
use crate::reloc::{
    apply_relocation, relax_aarch64_tlsdesc_to_le, relax_aarch64_tlsgd, relax_x86_64_tls,
    reloc_is_plt_branch, reloc_is_tls_got_ie, reloc_is_tls_le, reloc_needs_got_slot,
    reloc_tls_dyn_kind, RelocContext, TlsDynKind, TlsRelax,
};
use crate::sym_resolve::{GlobalSymTable, SymResolution};

type StringTableBuilder = ElfStrtab;

#[inline]
fn make_sym64(
    st_name: u32,
    st_info: u8,
    st_other: u8,
    st_shndx: u16,
    st_value: u64,
    st_size: u64,
) -> Elf64Sym {
    Elf64Sym {
        st_name: U32::new(LittleEndian, st_name),
        st_info,
        st_other,
        st_shndx: U16::new(LittleEndian, st_shndx),
        st_value: U64::new(LittleEndian, st_value),
        st_size: U64::new(LittleEndian, st_size),
    }
}

/// Count and scatter must use exactly the same eligibility predicate, including
/// `--retain-symbols-file` and mapping symbols. Keep the input `.symtab` order.
fn live_locals<'a>(
    obj_id: usize,
    store: &'a ColumnarStore,
    gc: &GcResult,
    layout: &LinkLayout,
) -> impl Iterator<Item = (usize, u16, &'a str)> {
    let (start, end) = store.objs.sym_range[obj_id];
    (start as usize..end as usize).filter_map(move |si| {
        if store.syms.st_bind[si] != STB_LOCAL
            || matches!(store.syms.st_type[si], STT_SECTION | STT_FILE)
        {
            return None;
        }
        let sec = store.syms.sec_id[si]? as usize;
        let shndx = layout.sec_out_shndx[sec];
        let name = store.syms.name[si].as_str();
        if !gc.live_secs[sec]
            || shndx == SHN_UNDEF
            || name.is_empty()
            || name.starts_with("$x")
            || name.starts_with("$d")
            || layout
                .retain_symbols
                .as_ref()
                .is_some_and(|keep| !keep.contains(name))
        {
            return None;
        }
        Some((si, shndx, name))
    })
}

fn emit_local_symbols(
    store: &ColumnarStore,
    gc: &GcResult,
    layout: &LinkLayout,
) -> (Vec<Elf64Sym>, StringTableBuilder) {
    let mut offsets: Vec<_> = (0..store.objs.len())
        .into_par_iter()
        .map(|obj| {
            if !store.objs.active[obj] {
                return (0, 0);
            }
            live_locals(obj, store, gc, layout).fold((0, 0), |(count, bytes), (_, _, name)| {
                (count + 1, bytes + name.len() + 1)
            })
        })
        .collect();

    // Exclusive scan in link order. Reserve index 0 and byte 0 for the null entries.
    let mut end = (1, 1);
    for offset in &mut offsets {
        let (count, bytes) = *offset;
        *offset = end;
        end.0 += count;
        end.1 += bytes;
    }
    offsets.push(end);
    let mut syms = vec![make_sym64(0, 0, 0, SHN_UNDEF, 0, 0); end.0];
    let mut strings = StringTableBuilder::new();
    strings.bytes.resize(end.1, 0);

    // Give each nonempty object exclusive ownership of both of its output slices.
    let mut tasks = Vec::new();
    let mut remaining_syms = &mut syms[1..];
    let mut remaining_names = &mut strings.bytes[1..];
    for (obj, pair) in offsets.windows(2).enumerate() {
        let (sym, byte) = pair[0];
        if sym == pair[1].0 {
            continue;
        }
        let (entries, tail) = remaining_syms.split_at_mut(pair[1].0 - sym);
        remaining_syms = tail;
        let (names, tail) = remaining_names.split_at_mut(pair[1].1 - byte);
        remaining_names = tail;
        tasks.push((obj, byte, entries, names));
    }
    tasks
        .into_par_iter()
        .for_each(|(obj, base, entries, names)| {
            let mut cursor = 0;
            for (slot, (si, shndx, name)) in
                entries.iter_mut().zip(live_locals(obj, store, gc, layout))
            {
                let st_name = (base + cursor) as u32;
                names[cursor..cursor + name.len()].copy_from_slice(name.as_bytes());
                cursor += name.len() + 1; // The NUL terminator was zero-filled by `resize`.

                let st_type = store.syms.st_type[si];
                // TLS values are offsets from PT_TLS.p_vaddr, not absolute VMAs.
                let st_value = if st_type == STT_TLS {
                    layout.input_sym_tls_offset[si].unwrap_or(0)
                } else {
                    layout.input_sym_vma[si]
                };
                // A referenced IFUNC names its canonical `.iplt` stub or its resolver.
                let (st_type, shndx, st_value, st_size) = match layout.ifunc.local(si) {
                    Some((_, ie)) if ie.canonical => (STT_FUNC, layout.iplt_out_shndx, st_value, 0),
                    Some((idx, _)) => (
                        st_type,
                        shndx,
                        layout.ifunc_resolver_vma[idx as usize],
                        store.syms.st_size[si],
                    ),
                    None => (st_type, shndx, st_value, store.syms.st_size[si]),
                };
                *slot = make_sym64(
                    st_name,
                    (STB_LOCAL << 4) | (st_type & 0xf),
                    store.syms.st_other[si],
                    shndx,
                    st_value,
                    st_size,
                );
            }
            debug_assert_eq!(cursor, names.len());
        });
    (syms, strings)
}

pub fn emit_executable(
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    gc: &GcResult,
    merged_strings: &MergedStringPool,
    layout: &LinkLayout,
) -> Result<Vec<u8>, LinkError> {
    // 1. Emit live `STB_LOCAL` symbols first (ELF `sh_info` partitioning).
    let (mut out_syms, mut strtab) = emit_local_symbols(store, gc, layout);

    // `--retain-symbols-file`: keep only the listed names in `.symtab` (never affects `.dynsym`).
    let retained = |name: &str| -> bool {
        layout
            .retain_symbols
            .as_ref()
            .is_none_or(|keep| keep.contains(name))
    };

    // Emit live defined global symbols: first the ones a `--version-script` `local:` pattern
    // hides (demoted to `STB_LOCAL`; they keep the `STV_HIDDEN` visibility the export pass
    // gave them, as `lld` lists them), then the `STB_GLOBAL` / `STB_WEAK` ones.
    let is_hidden_linker_sym =
        |name: &str| name == RELA_IPLT_START_SYMBOL || name == RELA_IPLT_END_SYMBOL;
    let is_force_local =
        |g_idx: usize| layout.symtab_force_local.get(g_idx).copied().unwrap_or(false);
    let extern_sym_set: FxHashSet<&str> = store.extern_syms.iter().map(String::as_str).collect();
    let mut symtab_first_global = out_syms.len() as u32;
    for demote_pass in [true, false] {
        for (g_idx, entry) in global_syms.entries.iter().enumerate() {
            let shndx = layout.global_sym_shndx[g_idx];
            let linker_hidden = shndx == SHN_ABS
                && is_hidden_linker_sym(&entry.name)
                && !matches!(
                    entry.resolution,
                    SymResolution::StrongDef(_) | SymResolution::WeakDef(_)
                );
            if shndx == SHN_UNDEF {
                // GNU `ld` `-u <sym>` / `EXTERN(<sym>)`: enter explicit undefined symbols into
                // `.symtab` as `STB_GLOBAL` `STT_NOTYPE` `SHN_UNDEF` when unsatisfied or DSO-bound.
                if !demote_pass
                    && !is_force_local(g_idx)
                    && !linker_hidden
                    && extern_sym_set.contains(entry.name.as_str())
                    && retained(&entry.name)
                {
                    let st_name = strtab.push(&entry.name);
                    out_syms.push(make_sym64(
                        st_name,
                        (STB_GLOBAL << 4) | STT_NOTYPE,
                        STV_DEFAULT,
                        SHN_UNDEF,
                        0,
                        0,
                    ));
                }
                continue;
            }
            if (is_force_local(g_idx) || linker_hidden) != demote_pass
                || !retained(&entry.name)
            {
                continue;
            }
            let (bind, st_type, st_other, st_size) = match entry.resolution {
                SymResolution::StrongDef(def) => {
                    (STB_GLOBAL, def.st_type, def.st_other, def.size)
                }
                SymResolution::WeakDef(def) => (STB_WEAK, def.st_type, def.st_other, def.size),
                SymResolution::CommonDef { max_size, .. } => {
                    let vis = if demote_pass { STV_HIDDEN } else { STV_DEFAULT };
                    (STB_GLOBAL, STT_OBJECT, vis, max_size)
                }
                // Only a COPY-relocated DSO object is "defined" here (in its `.bss` slot).
                SymResolution::SharedDef(sdef) => (sdef.st_bind, STT_OBJECT, 0, sdef.size),
                _ if linker_hidden => (STB_LOCAL, STT_NOTYPE, STV_HIDDEN, 0),
                _ => (STB_GLOBAL, STT_NOTYPE, 0, 0),
            };
            let bind = if demote_pass { STB_LOCAL } else { bind };
            let st_value = if st_type == STT_TLS {
                layout.global_sym_tls_offset[g_idx].unwrap_or(0)
            } else {
                layout.global_sym_vma[g_idx]
            };
            // A referenced IFUNC (see the local symbols above).
            let (st_type, st_value, st_size) = match layout.ifunc.global(g_idx) {
                Some((_, ie)) if ie.canonical => (STT_FUNC, st_value, 0),
                Some((idx, _)) => (st_type, layout.ifunc_resolver_vma[idx as usize], st_size),
                None => (st_type, st_value, st_size),
            };
            // A `.symver` default definition is listed as `name@@VERSION`.
            let st_name = match layout.symtab_default_version.get(&(g_idx as u32)) {
                Some(version) => strtab.push(&format!("{}@@{version}", entry.name)),
                None => strtab.push(&entry.name),
            };
            out_syms.push(make_sym64(
                st_name,
                (bind << 4) | (st_type & 0xf),
                st_other,
                shndx,
                st_value,
                st_size,
            ));
        }
        if demote_pass {
            symtab_first_global = out_syms.len() as u32;
        }
    }

    // Build `.shstrtab` names for all output sections + `.symtab` + `.strtab` + `.shstrtab`.
    let mut shstrtab = StringTableBuilder::new();
    let mut alloc_sh_names = Vec::with_capacity(layout.output_sections.len());
    for os in &layout.output_sections {
        alloc_sh_names.push(shstrtab.push(&os.name));
    }
    let symtab_sh_name = shstrtab.push(".symtab");
    let strtab_sh_name = shstrtab.push(".strtab");
    let shstrtab_sh_name = shstrtab.push(".shstrtab");

    let symtab_off = align_up(layout.payload_file_end, 8);
    let symtab_size = (out_syms.len() * ELF64_SYM_SIZE) as u64;
    let strtab_off = symtab_off + symtab_size;
    let strtab_size = strtab.bytes.len() as u64;
    let shstrtab_off = strtab_off + strtab_size;
    let shstrtab_size = shstrtab.bytes.len() as u64;
    let shdr_table_off = align_up(shstrtab_off + shstrtab_size, 8);

    let total_shnum = 1 + layout.output_sections.len() + 3;
    let total_file_size = (shdr_table_off as usize) + total_shnum * ELF64_SHDR_SIZE;
    let mut out_buf = vec![0u8; total_file_size];

    // 2. Write `Elf64_Ehdr` (64 bytes at offset 0).
    let ehdr = Elf64Ehdr {
        e_ident: Ident {
            magic: ELFMAG,
            class: ELFCLASS64,
            data: ELFDATA2LSB,
            version: EV_CURRENT,
            os_abi: if layout.has_gnu_ifunc {
                ELFOSABI_GNU
            } else {
                ELFOSABI_NONE
            },
            abi_version: 0,
            padding: [0; 7],
        },
        e_type: U16::new(LittleEndian, layout.output_kind.e_type()),
        e_machine: U16::new(LittleEndian, layout.arch.e_machine()),
        e_version: U32::new(LittleEndian, EV_CURRENT as u32),
        e_entry: U64::new(LittleEndian, layout.entry_vma),
        e_phoff: U64::new(LittleEndian, ELF64_EHDR_SIZE as u64),
        e_shoff: U64::new(LittleEndian, shdr_table_off),
        e_flags: U32::new(LittleEndian, 0),
        e_ehsize: U16::new(LittleEndian, ELF64_EHDR_SIZE as u16),
        e_phentsize: U16::new(LittleEndian, ELF64_PHDR_SIZE as u16),
        e_phnum: U16::new(LittleEndian, layout.phnum),
        e_shentsize: U16::new(LittleEndian, ELF64_SHDR_SIZE as u16),
        e_shnum: U16::new(LittleEndian, total_shnum as u16),
        e_shstrndx: U16::new(LittleEndian, (total_shnum - 1) as u16),
    };
    out_buf[..ELF64_EHDR_SIZE].copy_from_slice(bytes_of(&ehdr));

    // 3. Write `Elf64_Phdr` table:
    let mut ph_off = ELF64_EHDR_SIZE;
    let mut push_phdr = |ty, fl, foff, vma, fsz, msz, al| {
        write_phdr(&mut out_buf, ph_off, ty, fl, foff, vma, vma, fsz, msz, al);
        ph_off += ELF64_PHDR_SIZE;
    };
    if layout.output_kind.is_dynamic() {
        let phdr_bytes = (layout.phnum as u64) * (ELF64_PHDR_SIZE as u64);
        let phdr_vma = layout.base_addr + (ELF64_EHDR_SIZE as u64);
        push_phdr(PT_PHDR, PF_R, ELF64_EHDR_SIZE as u64, phdr_vma, phdr_bytes, phdr_bytes, 8);
        if layout.output_kind.needs_interp()
            && let Some((ifoff, ivma, isz)) = layout.interp_bounds
        {
            push_phdr(PT_INTERP, PF_R, ifoff, ivma, isz, isz, 1);
        }
    }
    for seg in &layout.segments {
        push_phdr(PT_LOAD, seg.p_flags, seg.file_offset, seg.vaddr, seg.filesz, seg.memsz, seg.align);
    }
    if layout.output_kind.is_dynamic()
        && let Some((dfoff, dvma, dsz)) = layout.dynamic_bounds
    {
        push_phdr(PT_DYNAMIC, PF_R | PF_W, dfoff, dvma, dsz, dsz, 8);
    }
    for note in &layout.note_segments {
        push_phdr(PT_NOTE, PF_R, note.file_offset, note.vaddr, note.size, note.size, note.align);
    }
    if let Some(ref tls) = layout.tls_segment {
        push_phdr(PT_TLS, PF_R, tls.file_offset, tls.vaddr, tls.filesz, tls.memsz, tls.align);
    }
    if let Some((eh_foff, eh_vma, eh_sz)) = layout.eh_frame_hdr_bounds {
        push_phdr(PT_GNU_EH_FRAME, PF_R, eh_foff, eh_vma, eh_sz, eh_sz, 4);
    }
    if let Some(ref relro) = layout.relro_segment {
        push_phdr(PT_GNU_RELRO, PF_R, relro.file_offset, relro.vaddr, relro.filesz, relro.memsz, 1);
    }
    push_phdr(PT_GNU_STACK, PF_R | PF_W, 0, 0, 0, 0, 0x10);
    debug_assert_eq!(
        (ph_off - ELF64_EHDR_SIZE) / ELF64_PHDR_SIZE,
        layout.phnum as usize
    );

    // 4. Zero-`unsafe` Parallel Section Copy + Dynamic Synthesis + Relocation Scatter via `split_at_mut`!
    let file_chunks: Vec<&PlacedChunk> = layout
        .placed_chunks
        .iter()
        .filter(|pc| !pc.is_nobits && pc.size > 0)
        .collect();

    scatter_chunks_parallel(
        &mut out_buf[..(layout.payload_file_end as usize)],
        &file_chunks,
        store,
        global_syms,
        gc,
        merged_strings,
        layout,
    )?;

    // 5. Write `.symtab`, `.strtab`, `.shstrtab`, and `Elf64_Shdr` table.
    out_buf[symtab_off as usize..(symtab_off + symtab_size) as usize]
        .copy_from_slice(bytes_of_slice(&out_syms));

    out_buf[strtab_off as usize..(strtab_off + strtab_size) as usize]
        .copy_from_slice(&strtab.bytes);
    out_buf[shstrtab_off as usize..(shstrtab_off + shstrtab_size) as usize]
        .copy_from_slice(&shstrtab.bytes);

    // Section Header [0] is SHT_NULL (already zeroed).
    let mut sh_cursor = (shdr_table_off as usize) + ELF64_SHDR_SIZE;
    for (i, os) in layout.output_sections.iter().enumerate() {
        let (sh_link, sh_info) = match os.name.as_str() {
            ".dynsym" => (layout.dynstr_out_shndx as u32, 1u32),
            ".gnu.hash" | ".rela.dyn" | ".gnu.version" => (layout.dynsym_out_shndx as u32, 0u32),
            ".gnu.version_d" => (
                layout.dynstr_out_shndx as u32,
                layout.dyn_plan.verdef_count,
            ),
            ".gnu.version_r" => (
                layout.dynstr_out_shndx as u32,
                layout.dyn_plan.verneed_count,
            ),
            ".rela.plt" => (
                layout.dynsym_out_shndx as u32,
                layout.got_plt_out_shndx as u32,
            ),
            ".dynamic" => (layout.dynstr_out_shndx as u32, 0u32),
            ".rela.iplt" => (0u32, layout.igot_out_shndx as u32),
            _ => (0u32, 0u32),
        };
        write_shdr(
            &mut out_buf,
            sh_cursor,
            alloc_sh_names[i],
            os.sh_type,
            os.sh_flags,
            os.vma,
            os.file_offset,
            os.size,
            sh_link,
            sh_info,
            os.addralign,
            os.entsize,
        );
        sh_cursor += ELF64_SHDR_SIZE;
    }

    let symtab_shndx = (1 + layout.output_sections.len()) as u32;
    let strtab_shndx = symtab_shndx + 1;
    write_shdr(&mut out_buf, sh_cursor, symtab_sh_name, SHT_SYMTAB, 0, 0, symtab_off, symtab_size, strtab_shndx, symtab_first_global, 8, ELF64_SYM_SIZE as u64);
    sh_cursor += ELF64_SHDR_SIZE;
    write_shdr(&mut out_buf, sh_cursor, strtab_sh_name, SHT_STRTAB, 0, 0, strtab_off, strtab_size, 0, 0, 1, 0);
    sh_cursor += ELF64_SHDR_SIZE;
    write_shdr(&mut out_buf, sh_cursor, shstrtab_sh_name, SHT_STRTAB, 0, 0, shstrtab_off, shstrtab_size, 0, 0, 1, 0);

    // 6. Finalize deterministic `.note.gnu.build-id` content digest over the complete output image.
    if let Some(note_foff) = layout.build_id_file_offset {
        layout
            .build_id
            .fill_image_build_id(&mut out_buf, note_foff as usize);
    }

    Ok(out_buf)
}

fn scatter_chunks_parallel(
    payload_buf: &mut [u8],
    file_chunks: &[&PlacedChunk],
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    gc: &GcResult,
    merged_strings: &MergedStringPool,
    layout: &LinkLayout,
) -> Result<(), LinkError> {
    if file_chunks.is_empty() {
        return Ok(());
    }

    let n = file_chunks.len();
    let n_threads = worker_count(n);
    if n_threads <= 1 {
        for pc in file_chunks {
            let start = pc.file_offset as usize;
            let end = start + (pc.size as usize);
            scatter_one_chunk(
                &mut payload_buf[start..end],
                pc,
                store,
                global_syms,
                gc,
                merged_strings,
                layout,
            )?;
        }
        return Ok(());
    }

    // Partition `payload_buf` into `T` disjoint mutable byte slices along chunk boundaries
    // using `split_at_mut` — 100% safe Rust, zero locks, zero `unsafe`!
    let chunks_per_worker = n.div_ceil(n_threads);
    let mut worker_tasks: Vec<(&mut [u8], usize, &[&PlacedChunk])> = Vec::new();
    let mut rem_buf = payload_buf;
    let mut cur_buf_base = 0usize;

    let mut idx = 0usize;
    while idx < n {
        let end_idx = (idx + chunks_per_worker).min(n);
        let group = &file_chunks[idx..end_idx];
        let byte_end = if end_idx == n {
            cur_buf_base + rem_buf.len()
        } else {
            file_chunks[end_idx].file_offset as usize
        };
        let split_len = byte_end - cur_buf_base;
        let (head, tail) = rem_buf.split_at_mut(split_len);
        worker_tasks.push((head, cur_buf_base, group));
        rem_buf = tail;
        cur_buf_base = byte_end;
        idx = end_idx;
    }

    worker_tasks
        .into_par_iter()
        .try_for_each(|(sub_buf, base_off, group)| {
            for pc in group {
                let rel_start = (pc.file_offset as usize) - base_off;
                let rel_end = rel_start + (pc.size as usize);
                scatter_one_chunk(
                    &mut sub_buf[rel_start..rel_end],
                    pc,
                    store,
                    global_syms,
                    gc,
                    merged_strings,
                    layout,
                )?;
            }
            Ok(())
        })
}

fn compute_got_slot_static_value(
    key: &GotKey,
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    merged_strings: &MergedStringPool,
    layout: &LinkLayout,
) -> Result<u64, LinkError> {
    match *key {
        GotKey::Global { gsym_idx, addend } => {
            let gi = gsym_idx as usize;
            let entry = &global_syms.entries[gi];
            // A preemptible symbol's slot is filled at load time by its `GLOB_DAT` relocation.
            if layout
                .dyn_plan
                .gsym_data_preemptible
                .get(gi)
                .copied()
                .unwrap_or(false)
            {
                return Ok(0);
            }
            if let SymResolution::StrongDef(def) | SymResolution::WeakDef(def) = entry.resolution
                && let Some(tsec) = def.sec_id
                && merged_strings.is_merged_sec[tsec as usize]
            {
                let raw_off = (def.value as i64).wrapping_add(addend).max(0) as u64;
                return Ok(
                    layout.merged_str_vma + merged_strings.lookup_sec_offset(tsec, raw_off)
                );
            }
            let base = layout.global_sym_vma[gi];
            Ok(if base == 0 {
                0
            } else {
                (base as i64).wrapping_add(addend) as u64
            })
        }
        GotKey::LocalSym { sym_id, addend, .. } => {
            let si = sym_id as usize;
            if let Some(tsec) = store.syms.sec_id[si]
                && merged_strings.is_merged_sec[tsec as usize]
            {
                let raw_off = (store.syms.st_value[si] as i64).wrapping_add(addend).max(0) as u64;
                return Ok(
                    layout.merged_str_vma + merged_strings.lookup_sec_offset(tsec, raw_off)
                );
            }
            Ok((layout.input_sym_vma[si] as i64).wrapping_add(addend) as u64)
        }
        GotKey::TlsGotTpRelLocal { sym_id, addend, .. } => {
            if layout.output_kind.is_dynamic() {
                return Ok(0);
            }
            let tls = layout.tls_segment.as_ref().ok_or_else(|| LinkError::UnsupportedTls {
                object: store.objs.name[store.syms.obj_id[sym_id as usize] as usize].clone(),
                section: ".got".to_string(),
            })?;
            let sym_off = layout.input_sym_tls_offset[sym_id as usize].unwrap_or(0);
            Ok(compute_static_tls_tprel(layout.arch, tls.memsz, tls.align, sym_off, addend) as u64)
        }
        GotKey::TlsGotTpRelGlobal { gsym_idx, addend } => {
            if layout.output_kind.is_dynamic() {
                return Ok(0);
            }
            let gi = gsym_idx as usize;
            if let Some(sym_off) = layout.global_sym_tls_offset[gi] {
                let tls =
                    layout
                        .tls_segment
                        .as_ref()
                        .ok_or_else(|| LinkError::UnsupportedTls {
                            object: "<global-tls>".to_string(),
                            section: ".got".to_string(),
                        })?;
                Ok(
                    compute_static_tls_tprel(layout.arch, tls.memsz, tls.align, sym_off, addend)
                        as u64,
                )
            } else if matches!(
                global_syms.entries[gi].resolution,
                SymResolution::WeakUndefined { .. }
                    | SymResolution::Undefined { .. }
                    | SymResolution::LazyArchiveMember { .. }
            ) {
                Ok(compute_weak_undef_static_tls_tprel(
                    layout.arch,
                    layout.tls_segment.as_ref(),
                    addend,
                ) as u64)
            } else {
                Err(LinkError::UndefinedSymbol {
                    symbol: global_syms.entries[gi].name.clone(),
                    referenced_by: "<static-tls-got>".to_string(),
                })
            }
        }
        // TLS descriptors are written entirely by `ld.so` (`R_*_TLSDESC`, RELA addend).
        GotKey::TlsDescGlobal { .. } | GotKey::TlsDescLocal { .. } => Ok(0),
        // `tls_index.ti_module`: an executable is always TLS module 1; a shared library's ID
        // is assigned at load time (`DTPMOD64`).
        GotKey::TlsGdGlobal { .. } | GotKey::TlsGdLocal { .. } | GotKey::TlsLdModule => {
            Ok(if layout.output_kind == OutputKind::SharedLib {
                0
            } else {
                1
            })
        }
        // `tls_index.ti_offset`: the symbol's offset inside its module's TLS block when this
        // output defines it (a `DTPOFF64` relocation overwrites it for an imported symbol).
        GotKey::PairTail { head_slot } => match layout.got_entries[head_slot as usize] {
            GotKey::TlsGdGlobal { gsym_idx, addend } => Ok(layout.global_sym_tls_offset
                [gsym_idx as usize]
                .map(|off| (off as i64).wrapping_add(addend) as u64)
                .unwrap_or(0)),
            GotKey::TlsGdLocal { sym_id, addend, .. } => Ok(layout.input_sym_tls_offset
                [sym_id as usize]
                .map(|off| (off as i64).wrapping_add(addend) as u64)
                .unwrap_or(0)),
            _ => Ok(0),
        },
    }
}

/// How the scatter pass must patch a General-Dynamic / Local-Dynamic / TLS-descriptor
/// relocation.
enum TlsDynPatch {
    /// Address the 16-byte `.got` pair at this VMA.
    GotPair(u64),
    /// Rewrite the AArch64 descriptor sequence to Local-Exec with this TP-relative offset.
    RelaxToLocalExec(i64),
    /// `R_X86_64_DTPOFF32`: this offset inside the module's TLS block.
    ModuleOffset(u64),
}

/// Decide how to patch the dynamic-TLS relocation `rel_id` (which the layout pass classified
/// as `kind`): it addresses a `.got` pair exactly when the layout pass allocated one.
#[allow(clippy::too_many_arguments)]
fn resolve_tls_dyn_patch(
    kind: TlsDynKind,
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    layout: &LinkLayout,
    sec_id: usize,
    sym_id: usize,
    r_offset: u64,
    r_type: u32,
    got_target_addend: i64,
) -> Result<TlsDynPatch, LinkError> {
    let is_local = store.syms.st_bind[sym_id] == STB_LOCAL;
    let gsym_idx = if is_local {
        None
    } else {
        global_syms
            .by_name
            .get(store.syms.name[sym_id].as_str())
            .copied()
    };
    let sym_tls_off = if is_local {
        layout.input_sym_tls_offset[sym_id]
    } else {
        gsym_idx.and_then(|gi| layout.global_sym_tls_offset[gi])
    };
    let no_local_tls_err = |what: &str| LinkError::RelocOverflow {
        object: store.objs.name[store.secs.obj_id[sec_id] as usize].clone(),
        section: store.secs.name[sec_id].clone(),
        offset: r_offset,
        r_type,
        detail: format!(
            "{what} requires a thread-local symbol defined by this output, but '{}' is not",
            store.syms.name[sym_id]
        ),
    };

    let is_unresolved_static_tls = !is_local
        && !layout.output_kind.is_dynamic()
        && gsym_idx.is_some_and(|gi| {
            matches!(
                global_syms.entries[gi].resolution,
                SymResolution::WeakUndefined { .. }
                    | SymResolution::Undefined { .. }
                    | SymResolution::LazyArchiveMember { .. }
            )
        });

    let key = match kind {
        TlsDynKind::DtpOff => {
            if let Some(off) = sym_tls_off {
                return Ok(TlsDynPatch::ModuleOffset(off));
            } else if is_unresolved_static_tls {
                return Ok(TlsDynPatch::ModuleOffset(0));
            } else {
                return Err(no_local_tls_err("a Local-Dynamic TLS offset"));
            }
        }
        TlsDynKind::Ld => Some(GotKey::TlsLdModule),
        TlsDynKind::Desc | TlsDynKind::Gd => match (is_local, gsym_idx, kind) {
            (true, _, TlsDynKind::Desc) => Some(GotKey::TlsDescLocal {
                obj_id: store.syms.obj_id[sym_id],
                sym_id: sym_id as u32,
                addend: got_target_addend,
            }),
            (true, _, _) => Some(GotKey::TlsGdLocal {
                obj_id: store.syms.obj_id[sym_id],
                sym_id: sym_id as u32,
                addend: got_target_addend,
            }),
            (false, Some(gi), TlsDynKind::Desc) => Some(GotKey::TlsDescGlobal {
                gsym_idx: gi as u32,
                addend: got_target_addend,
            }),
            (false, Some(gi), _) => Some(GotKey::TlsGdGlobal {
                gsym_idx: gi as u32,
                addend: got_target_addend,
            }),
            (false, None, _) => None,
        },
    };
    if let Some(&slot) = key.as_ref().and_then(|k| layout.got_map.get(k)) {
        return Ok(TlsDynPatch::GotPair(layout.got_vma + (slot as u64) * 8));
    }
    if kind != TlsDynKind::Desc {
        return Err(no_local_tls_err("a General-Dynamic TLS reference without a .got pair"));
    }
    if layout.arch != Arch::AArch64 {
        // (x86-64 descriptor relaxations are planned up front: `LinkLayout::tls_relax`.)
        return Err(no_local_tls_err("TLS descriptor relaxation"));
    }
    // No descriptor was allocated: an executable accessing its own TLS (Local-Exec), or a
    // static executable relaxing an unsatisfied weak undefined TLS descriptor to Local-Exec.
    if let Some(sym_off) = sym_tls_off {
        let tls = layout
            .tls_segment
            .as_ref()
            .ok_or_else(|| no_local_tls_err("TLS descriptor relaxation to Local-Exec"))?;
        Ok(TlsDynPatch::RelaxToLocalExec(compute_static_tls_tprel(
            layout.arch,
            tls.memsz,
            tls.align,
            sym_off,
            got_target_addend,
        )))
    } else if is_unresolved_static_tls {
        Ok(TlsDynPatch::RelaxToLocalExec(
            compute_weak_undef_static_tls_le_tprel(
                layout.arch,
                layout.tls_segment.as_ref(),
                got_target_addend,
            ),
        ))
    } else {
        Err(no_local_tls_err("TLS descriptor relaxation to Local-Exec"))
    }
}

/// Rewrite the instruction(s) of the TLS relocation `rel_id`, which the layout pass decided
/// to relax as `relax` (see `plan_tls_relaxations`).
#[allow(clippy::too_many_arguments)]
fn apply_tls_relaxation(
    dst: &mut [u8],
    relax: TlsRelax,
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    layout: &LinkLayout,
    sec_id: usize,
    rel_id: u32,
    place_vma: u64,
) -> Result<(), LinkError> {
    let ri = rel_id as usize;
    let r_offset = store.relocs.r_offset[ri];
    let r_type = store.relocs.r_type[ri];
    let sym_id = store.relocs.sym_id[ri] as usize;
    let obj_name = store.objs.name[store.secs.obj_id[sec_id] as usize].as_str();
    let sec_name = store.secs.name[sec_id].as_str();
    let caller_is_exec = (store.secs.sh_flags[sec_id] & SHF_EXECINSTR) != 0;
    let (target_addend, _) = decompose_got_addend(
        layout.arch,
        caller_is_exec,
        &store.secs.data[sec_id],
        r_offset,
        r_type,
        store.relocs.r_addend[ri],
    );
    let gsym_idx = if store.syms.st_bind[sym_id] == STB_LOCAL {
        None
    } else {
        global_syms
            .by_name
            .get(store.syms.name[sym_id].as_str())
            .copied()
    };
    let fail = |what: &str| LinkError::RelocOverflow {
        object: obj_name.to_string(),
        section: sec_name.to_string(),
        offset: r_offset,
        r_type,
        detail: format!(
            "TLS transition {relax:?} against '{}': {what}",
            store.syms.name[sym_id]
        ),
    };

    let (mut tp_offset, mut ie_slot) = (0u64, None);
    match relax {
        // `movq %fs:0, %rax` names no symbol.
        TlsRelax::LdToLe | TlsRelax::SkipCall => {}
        TlsRelax::GdToLe | TlsRelax::DescToLe => {
            let sym_off_opt = match gsym_idx {
                Some(gi) => layout.global_sym_tls_offset[gi],
                None => layout.input_sym_tls_offset[sym_id],
            };
            if let Some(sym_off) = sym_off_opt {
                let tls = layout
                    .tls_segment
                    .as_ref()
                    .ok_or_else(|| fail("the output has no TLS segment"))?;
                tp_offset = compute_static_tls_tprel(
                    layout.arch,
                    tls.memsz,
                    tls.align,
                    sym_off,
                    target_addend,
                ) as u64;
            } else if !layout.output_kind.is_dynamic()
                && gsym_idx.is_some_and(|gi| {
                    matches!(
                        global_syms.entries[gi].resolution,
                        SymResolution::WeakUndefined { .. }
                            | SymResolution::Undefined { .. }
                            | SymResolution::LazyArchiveMember { .. }
                    )
                })
            {
                tp_offset = compute_weak_undef_static_tls_le_tprel(
                    layout.arch,
                    layout.tls_segment.as_ref(),
                    target_addend,
                ) as u64;
            } else {
                return Err(fail("not a thread-local symbol defined by this output"));
            }
        }
        TlsRelax::GdToIe | TlsRelax::DescToIe => {
            // `R_X86_64_TLSDESC_CALL` only turns into a `nop`; the slot belongs to the `lea`.
            if r_type != R_X86_64_TLSDESC_CALL {
                let slot = gsym_idx
                    .and_then(|gi| {
                        layout.got_map.get(&GotKey::TlsGotTpRelGlobal {
                            gsym_idx: gi as u32,
                            addend: target_addend,
                        })
                    })
                    .ok_or_else(|| fail("missing Initial-Exec .got slot"))?;
                ie_slot = Some(layout.got_vma + (*slot as u64) * 8);
            }
        }
    }

    let ctx = RelocContext {
        arch: layout.arch,
        obj_name,
        sec_name,
        r_offset,
        r_type,
        s: tp_offset,
        a: 0,
        p: place_vma,
        g: ie_slot,
        got_base: layout.got_base_vma,
    };
    match layout.arch {
        Arch::X86_64 => relax_x86_64_tls(dst, relax, &ctx),
        Arch::AArch64 => relax_aarch64_tlsgd(dst, relax, &ctx),
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_nonpreempt_data_target_vma(
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    merged_strings: &MergedStringPool,
    layout: &LinkLayout,
    caller_sec_id: u32,
    r_offset: u64,
    r_type: u32,
    sym_id: u32,
    r_addend: i64,
) -> u64 {
    let si = sym_id as usize;
    let caller_bytes = &store.secs.data[caller_sec_id as usize];
    let caller_is_exec = (store.secs.sh_flags[caller_sec_id as usize] & SHF_EXECINSTR) != 0;
    let mut s_vma = layout.input_sym_vma[si];
    let mut eff_addend = r_addend;

    if store.syms.st_bind[si] == STB_LOCAL {
        if let Some(tsec) = store.syms.sec_id[si]
            && let Some((pool_off, res_add)) = merged_strings.resolve_reloc_target(
                layout.arch,
                caller_is_exec,
                caller_bytes,
                r_offset,
                tsec,
                store.syms.st_type[si],
                store.syms.st_value[si],
                r_type,
                r_addend,
            )
        {
            s_vma = layout.merged_str_vma + pool_off;
            eff_addend = res_add;
        }
    } else if let Some(&g_idx) = global_syms.by_name.get(store.syms.name[si].as_str())
        && let SymResolution::StrongDef(def) | SymResolution::WeakDef(def) =
            global_syms.entries[g_idx].resolution
        && let Some(tsec) = def.sec_id
        && let Some((pool_off, res_add)) = merged_strings.resolve_reloc_target(
            layout.arch,
            caller_is_exec,
            caller_bytes,
            r_offset,
            tsec,
            def.st_type,
            def.value,
            r_type,
            r_addend,
        )
    {
        s_vma = layout.merged_str_vma + pool_off;
        eff_addend = res_add;
    }

    (s_vma as i64).wrapping_add(eff_addend) as u64
}

fn scatter_one_chunk(
    dst: &mut [u8],
    pc: &PlacedChunk,
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    gc: &GcResult,
    merged_strings: &MergedStringPool,
    layout: &LinkLayout,
) -> Result<(), LinkError> {
    match pc.payload {
        ChunkPayload::Interp => {
            dst.copy_from_slice(&layout.dyn_plan.interp_bytes);
            Ok(())
        }
        ChunkPayload::BuildIdNote => {
            layout.build_id.write_placeholder(dst);
            Ok(())
        }
        ChunkPayload::EhFrameHdr => {
            dst.copy_from_slice(&layout.eh_frame_hdr_bytes);
            Ok(())
        }
        ChunkPayload::EhFrame => {
            dst.copy_from_slice(&layout.eh_frame_bytes);
            Ok(())
        }
        ChunkPayload::GnuHash => {
            if let Some(ref gh) = layout.dyn_plan.gnu_hash {
                dst.copy_from_slice(&gh.bytes);
            }
            Ok(())
        }
        ChunkPayload::DynStr => {
            dst.copy_from_slice(&layout.dyn_plan.dynstr_bytes);
            Ok(())
        }
        ChunkPayload::VerSym => {
            for (i, &ndx) in layout.dyn_plan.versym.iter().enumerate() {
                write_u16_le(dst, i * 2, ndx);
            }
            Ok(())
        }
        ChunkPayload::VerDef => {
            dst.copy_from_slice(&layout.dyn_plan.verdef_bytes);
            Ok(())
        }
        ChunkPayload::VerNeed => {
            dst.copy_from_slice(&layout.dyn_plan.verneed_bytes);
            Ok(())
        }
        ChunkPayload::DynSym => {
            // [0] STN_UNDEF is already zeroed; write [1..]
            for (i, dsym) in layout.dyn_plan.dynsym_entries.iter().enumerate() {
                let off = (1 + i) * ELF64_SYM_SIZE;
                let gi = dsym.gsym_idx as usize;
                let (st_shndx, st_value) = if let Some(slot_idx) = dsym.copy_slot {
                    // COPY-relocated DSO object (or one of its aliases): defined in `.bss`.
                    (
                        layout.copy_slot_shndx[slot_idx as usize],
                        layout.copy_slot_vma[slot_idx as usize],
                    )
                } else if dsym.is_defined {
                    let shndx = layout.global_sym_shndx[gi];
                    let val = if dsym.st_type == STT_TLS {
                        layout.global_sym_tls_offset[gi].unwrap_or(0)
                    } else if dsym.st_type == STT_GNU_IFUNC
                        && let Some((idx, _)) = layout.ifunc.global(gi)
                    {
                        // Still exported as an IFUNC: `ld.so` calls the resolver itself.
                        layout.ifunc_resolver_vma[idx as usize]
                    } else {
                        layout.global_sym_vma[gi]
                    };
                    (shndx, val)
                } else if let Some(plt_idx) = dsym.canonical_plt {
                    // Canonical PLT import: `SHN_UNDEF` with the PLT slot as the function's
                    // process-wide address (`ld.so` skips it only for `JUMP_SLOT` lookups).
                    (
                        SHN_UNDEF,
                        plt_slot_vma(layout.arch, layout.plt_vma, plt_idx),
                    )
                } else {
                    // Call-only / GOT-only import: `st_value = 0` per the ELF gABI.
                    (SHN_UNDEF, 0u64)
                };
                let sym = make_sym64(
                    dsym.st_name,
                    (dsym.st_bind << 4) | (dsym.st_type & 0xf),
                    dsym.st_other,
                    st_shndx,
                    st_value,
                    dsym.st_size,
                );
                dst[off..off + ELF64_SYM_SIZE].copy_from_slice(bytes_of(&sym));
            }
            Ok(())
        }
        ChunkPayload::RelaDyn => {
            let (rel_ty, glob_dat_ty, abs64_ty, tprel64_ty, copy_ty) = match layout.arch {
                Arch::AArch64 => (
                    R_AARCH64_RELATIVE,
                    R_AARCH64_GLOB_DAT,
                    R_AARCH64_ABS64,
                    R_AARCH64_TLS_TPREL64,
                    R_AARCH64_COPY,
                ),
                Arch::X86_64 => (
                    R_X86_64_RELATIVE,
                    R_X86_64_GLOB_DAT,
                    R_X86_64_64,
                    R_X86_64_TPOFF64,
                    R_X86_64_COPY,
                ),
            };
            let (dtpmod_ty, dtpoff_ty, tlsdesc_ty) = match layout.arch {
                Arch::AArch64 => (R_AARCH64_TLS_DTPMOD, R_AARCH64_TLS_DTPREL, R_AARCH64_TLSDESC),
                Arch::X86_64 => (R_X86_64_DTPMOD64, R_X86_64_DTPOFF64, R_X86_64_TLSDESC),
            };

            for (i, plan) in layout.dyn_plan.rela_dyn_plans.iter().enumerate() {
                let off = i * ELF64_RELA_SIZE;
                let (r_offset, r_sym, r_type, r_addend) = match *plan {
                    DynRelaPlan::RelativeAtSec {
                        place_sec_id,
                        place_offset,
                        sym_id,
                        r_type,
                        addend,
                    } => {
                        let roff = layout.sec_vma[place_sec_id as usize] + place_offset;
                        let target_val = resolve_nonpreempt_data_target_vma(
                            store,
                            global_syms,
                            merged_strings,
                            layout,
                            place_sec_id,
                            place_offset,
                            r_type,
                            sym_id,
                            addend,
                        );
                        (roff, 0u32, rel_ty, target_val as i64)
                    }
                    DynRelaPlan::RelativeGotSlot { slot_idx } => {
                        let roff = layout.got_vma + (slot_idx as u64) * 8;
                        let val = compute_got_slot_static_value(
                            &layout.got_entries[slot_idx as usize],
                            store,
                            global_syms,
                            merged_strings,
                            layout,
                        )?;
                        (roff, 0u32, rel_ty, val as i64)
                    }
                    DynRelaPlan::GlobDatGotSlot {
                        slot_idx,
                        dynsym_idx,
                        addend,
                    } => {
                        let roff = layout.got_vma + (slot_idx as u64) * 8;
                        // On x86-64, non-zero addend requires `R_X86_64_64` because `R_X86_64_GLOB_DAT` ignores `r_addend`.
                        let eff_ty = if layout.arch == Arch::X86_64 && addend != 0 {
                            abs64_ty
                        } else {
                            glob_dat_ty
                        };
                        (roff, dynsym_idx, eff_ty, addend)
                    }
                    DynRelaPlan::Abs64AtSec {
                        place_sec_id,
                        place_offset,
                        dynsym_idx,
                        addend,
                    } => {
                        let roff = layout.sec_vma[place_sec_id as usize] + place_offset;
                        (roff, dynsym_idx, abs64_ty, addend)
                    }
                    DynRelaPlan::TlsTpRelGotSlot {
                        slot_idx,
                        dynsym_idx,
                        local_sym_id,
                        local_gsym_idx,
                        addend,
                    } => {
                        let roff = layout.got_vma + (slot_idx as u64) * 8;
                        let eff_add = if dynsym_idx != 0 {
                            addend
                        } else if let Some(sid) = local_sym_id {
                            (layout.input_sym_tls_offset[sid as usize].unwrap_or(0) as i64)
                                .wrapping_add(addend)
                        } else if let Some(gi) = local_gsym_idx {
                            (layout.global_sym_tls_offset[gi as usize].unwrap_or(0) as i64)
                                .wrapping_add(addend)
                        } else {
                            addend
                        };
                        (roff, dynsym_idx, tprel64_ty, eff_add)
                    }
                    DynRelaPlan::Copy {
                        slot_idx,
                        dynsym_idx,
                    } => (
                        layout.copy_slot_vma[slot_idx as usize],
                        dynsym_idx,
                        copy_ty,
                        0,
                    ),
                    DynRelaPlan::TlsDescGotSlot {
                        slot_idx,
                        dynsym_idx,
                        local_sym_id,
                        local_gsym_idx,
                        addend,
                    } => {
                        let roff = layout.got_vma + (slot_idx as u64) * 8;
                        // `r_sym = 0`: the addend is the offset inside this module's TLS block.
                        let eff_add = if dynsym_idx != 0 {
                            addend
                        } else if let Some(sid) = local_sym_id {
                            (layout.input_sym_tls_offset[sid as usize].unwrap_or(0) as i64)
                                .wrapping_add(addend)
                        } else if let Some(gi) = local_gsym_idx {
                            (layout.global_sym_tls_offset[gi as usize].unwrap_or(0) as i64)
                                .wrapping_add(addend)
                        } else {
                            addend
                        };
                        (roff, dynsym_idx, tlsdesc_ty, eff_add)
                    }
                    DynRelaPlan::TlsDtpModGotSlot {
                        slot_idx,
                        dynsym_idx,
                    } => (
                        layout.got_vma + (slot_idx as u64) * 8,
                        dynsym_idx,
                        dtpmod_ty,
                        0,
                    ),
                    DynRelaPlan::TlsDtpOffGotSlot {
                        slot_idx,
                        dynsym_idx,
                        addend,
                    } => (
                        layout.got_vma + (slot_idx as u64) * 8,
                        dynsym_idx,
                        dtpoff_ty,
                        addend,
                    ),
                    DynRelaPlan::IRelativeIgot { ifunc_idx } => (
                        layout.igot_vma + (ifunc_idx as u64) * 8,
                        0u32,
                        irelative_type(layout.arch),
                        layout.ifunc_resolver_vma[ifunc_idx as usize] as i64,
                    ),
                    DynRelaPlan::IRelativeAtSec {
                        place_sec_id,
                        place_offset,
                        ifunc_idx,
                    } => (
                        layout.sec_vma[place_sec_id as usize] + place_offset,
                        0u32,
                        irelative_type(layout.arch),
                        layout.ifunc_resolver_vma[ifunc_idx as usize] as i64,
                    ),
                };

                let rela = Elf64Rela {
                    r_offset: U64::new(LittleEndian, r_offset),
                    r_info: U64::new(LittleEndian, ((r_sym as u64) << 32) | (r_type as u64)),
                    r_addend: I64::new(LittleEndian, r_addend),
                };
                dst[off..off + ELF64_RELA_SIZE].copy_from_slice(bytes_of(&rela));
            }
            Ok(())
        }
        ChunkPayload::RelaPlt => {
            let jump_slot_ty = match layout.arch {
                Arch::AArch64 => R_AARCH64_JUMP_SLOT,
                Arch::X86_64 => R_X86_64_JUMP_SLOT,
            };
            for (i, &gsym_idx) in layout.dyn_plan.plt_gsyms.iter().enumerate() {
                let off = i * ELF64_RELA_SIZE;
                let dynsym_idx = layout.dyn_plan.gsym_to_dynsym[&gsym_idx];
                let rela = Elf64Rela {
                    r_offset: U64::new(LittleEndian, layout.got_plt_vma + 24 + (i as u64) * 8),
                    r_info: U64::new(LittleEndian, ((dynsym_idx as u64) << 32) | (jump_slot_ty as u64)),
                    r_addend: I64::new(LittleEndian, 0),
                };
                dst[off..off + ELF64_RELA_SIZE].copy_from_slice(bytes_of(&rela));
            }
            let n_plt = layout.dyn_plan.plt_gsyms.len();
            let irel_ty = irelative_type(layout.arch) as u64;
            for i in 0..layout.dyn_plan.rela_plt_irelative as usize {
                let off = (n_plt + i) * ELF64_RELA_SIZE;
                let rela = Elf64Rela {
                    r_offset: U64::new(LittleEndian, layout.igot_vma + (i as u64) * 8),
                    r_info: U64::new(LittleEndian, irel_ty),
                    r_addend: I64::new(LittleEndian, layout.ifunc_resolver_vma[i] as i64),
                };
                dst[off..off + ELF64_RELA_SIZE].copy_from_slice(bytes_of(&rela));
            }
            Ok(())
        }
        ChunkPayload::RelaIplt => {
            let irel_ty = irelative_type(layout.arch) as u64;
            for (i, &resolver_vma) in layout.ifunc_resolver_vma.iter().enumerate() {
                let off = i * ELF64_RELA_SIZE;
                let rela = Elf64Rela {
                    r_offset: U64::new(LittleEndian, layout.igot_vma + (i as u64) * 8),
                    r_info: U64::new(LittleEndian, irel_ty),
                    r_addend: I64::new(LittleEndian, resolver_vma as i64),
                };
                dst[off..off + ELF64_RELA_SIZE].copy_from_slice(bytes_of(&rela));
            }
            Ok(())
        }
        ChunkPayload::Iplt => encode_iplt_section(
            layout.arch,
            layout.iplt_vma,
            layout.igot_vma,
            layout.ifunc.entries.len(),
            dst,
        ),
        ChunkPayload::IgotPlt => {
            // Until its `IRELATIVE` relocation is applied a slot names the resolver.
            for (i, &resolver_vma) in layout.ifunc_resolver_vma.iter().enumerate() {
                write_u64_le(dst, i * 8, resolver_vma);
            }
            Ok(())
        }
        ChunkPayload::Plt => encode_plt_section(
            layout.arch,
            layout.plt_vma,
            layout.got_plt_vma,
            layout.dyn_plan.plt_gsyms.len(),
            dst,
        ),
        ChunkPayload::GotPlt => {
            encode_got_plt_section(
                layout.arch,
                layout.plt_vma,
                layout.dynamic_vma,
                layout.dyn_plan.plt_gsyms.len(),
                dst,
            );
            Ok(())
        }
        ChunkPayload::Dynamic => {
            let find_sec = |nm: &str| -> (u64, u64) {
                layout
                    .output_sections
                    .iter()
                    .find(|os| os.name == nm)
                    .map(|os| (os.vma, os.size))
                    .unwrap_or((0, 0))
            };
            let (init_arr_vma, init_arr_sz) = find_sec(".init_array");
            let (fini_arr_vma, fini_arr_sz) = find_sec(".fini_array");

            for (i, tag_plan) in layout.dyn_plan.dyn_tags.iter().enumerate() {
                let (d_tag, d_val) = match *tag_plan {
                    DynTagKind::Const(t, v) => (t, v),
                    DynTagKind::GNUHashVma => (DT_GNU_HASH, layout.gnu_hash_vma),
                    DynTagKind::StrTabVma => (DT_STRTAB, layout.dynstr_vma),
                    DynTagKind::SymTabVma => (DT_SYMTAB, layout.dynsym_vma),
                    DynTagKind::InitVma(gi) => (DT_INIT, layout.global_sym_vma[gi as usize]),
                    DynTagKind::FiniVma(gi) => (DT_FINI, layout.global_sym_vma[gi as usize]),
                    DynTagKind::InitArrayVma => (DT_INIT_ARRAY, init_arr_vma),
                    DynTagKind::InitArraySz => (DT_INIT_ARRAYSZ, init_arr_sz),
                    DynTagKind::FiniArrayVma => (DT_FINI_ARRAY, fini_arr_vma),
                    DynTagKind::FiniArraySz => (DT_FINI_ARRAYSZ, fini_arr_sz),
                    DynTagKind::PltGotVma => (DT_PLTGOT, layout.got_plt_vma),
                    DynTagKind::PltRelSz => (
                        DT_PLTRELSZ,
                        ((layout.dyn_plan.plt_gsyms.len()
                            + layout.dyn_plan.rela_plt_irelative as usize)
                            * ELF64_RELA_SIZE) as u64,
                    ),
                    DynTagKind::JmpRelVma => (DT_JMPREL, layout.rela_plt_vma),
                    DynTagKind::RelaVma => (DT_RELA, layout.rela_dyn_vma),
                    DynTagKind::RelaSz => (
                        DT_RELASZ,
                        (layout.dyn_plan.rela_dyn_plans.len() * ELF64_RELA_SIZE) as u64,
                    ),
                    DynTagKind::VerSymVma => (DT_VERSYM, layout.versym_vma),
                    DynTagKind::VerDefVma => (DT_VERDEF, layout.verdef_vma),
                    DynTagKind::VerNeedVma => (DT_VERNEED, layout.verneed_vma),
                };
                let off = i * ELF64_DYN_SIZE;
                let dyn_ent = Elf64Dyn {
                    d_tag: U64::new(LittleEndian, d_tag),
                    d_val: U64::new(LittleEndian, d_val),
                };
                dst[off..off + ELF64_DYN_SIZE].copy_from_slice(bytes_of(&dyn_ent));
            }
            Ok(())
        }
        ChunkPayload::MergedStrings => {
            dst.copy_from_slice(&merged_strings.data);
            Ok(())
        }
        ChunkPayload::Got => {
            for (slot_idx, key) in layout.got_entries.iter().enumerate() {
                let slot_val = compute_got_slot_static_value(
                    key,
                    store,
                    global_syms,
                    merged_strings,
                    layout,
                )?;
                write_u64_le(dst, slot_idx * 8, slot_val);
            }
            Ok(())
        }
        ChunkPayload::VeneerIsland { ref stubs, .. } => {
            for (i, &vtarget) in stubs.iter().enumerate() {
                let stub_vma = pc.vma + (i as u64) * 16;
                let target_vma = match vtarget {
                    VeneerTarget::Plt(plt_idx) => {
                        plt_slot_vma(layout.arch, layout.plt_vma, plt_idx)
                    }
                    VeneerTarget::GlobalSym { gsym_idx, addend } => {
                        (layout.global_sym_vma[gsym_idx as usize] as i64).wrapping_add(addend)
                            as u64
                    }
                    VeneerTarget::LocalSym { sym_id, addend } => {
                        (layout.input_sym_vma[sym_id as usize] as i64).wrapping_add(addend) as u64
                    }
                };
                encode_aarch64_veneer(stub_vma, target_vma, &mut dst[i * 16..(i + 1) * 16])?;
            }
            Ok(())
        }
        ChunkPayload::InputSec(sec_id) | ChunkPayload::TDataSec(sec_id) => {
            let si = sec_id as usize;
            let src = &store.secs.data[si];
            dst[..src.len()].copy_from_slice(src);

            let obj_id = store.secs.obj_id[si] as usize;
            let obj_name = store.objs.name[obj_id].as_str();
            let sec_name = store.secs.name[si].as_str();
            let caller_is_exec = (store.secs.sh_flags[si] & SHF_EXECINSTR) != 0;
            let is_eh_frame = is_unwind_metadata_section(sec_name, store.secs.sh_type[si]);

            let (r_start, r_end) = store.secs.reloc_range[si];
            for rel_id in r_start..r_end {
                let ri = rel_id as usize;
                let r_offset = store.relocs.r_offset[ri];
                let r_type = store.relocs.r_type[ri];
                let r_addend = store.relocs.r_addend[ri];
                let sym_id = store.relocs.sym_id[ri] as usize;
                let bind = store.syms.st_bind[sym_id];

                if is_eh_frame {
                    let target_dead = if bind == STB_LOCAL {
                        store.syms.sec_id[sym_id].is_some_and(|ts| !gc.live_secs[ts as usize])
                    } else {
                        global_syms
                            .by_name
                            .get(store.syms.name[sym_id].as_str())
                            .is_some_and(|&gi| match global_syms.entries[gi].resolution {
                                SymResolution::StrongDef(d) | SymResolution::WeakDef(d) => {
                                    d.sec_id.is_some_and(|ts| !gc.live_secs[ts as usize])
                                }
                                _ => false,
                            })
                    };
                    if target_dead {
                        continue;
                    }
                }

                let mut s_vma = layout.input_sym_vma[sym_id];
                let mut eff_addend = r_addend;
                let mut got_slot_vma: Option<u64> = None;

                // 0. A TLS sequence relaxed to Local-Exec / Initial-Exec is rewritten whole.
                if let Some(&relax) = layout.tls_relax.get(&rel_id) {
                    if relax != TlsRelax::SkipCall {
                        apply_tls_relaxation(
                            dst,
                            relax,
                            store,
                            global_syms,
                            layout,
                            si,
                            rel_id,
                            pc.vma + r_offset,
                        )?;
                    }
                    continue;
                }
                // x86-64 `call *x@tlscall(%rax)` through a real descriptor stays as written.
                if layout.arch == Arch::X86_64 && r_type == R_X86_64_TLSDESC_CALL {
                    continue;
                }

                // 1. Check AArch64 range-extension veneer redirection first!
                if let Some(&veneer_vma) = layout.reloc_veneer_vma.get(&rel_id) {
                    s_vma = veneer_vma;
                    eff_addend = 0;
                } else if let Some(kind) = reloc_tls_dyn_kind(layout.arch, r_type) {
                    // General-Dynamic / Local-Dynamic / TLS-descriptor relocation.
                    let (got_target_addend, reloc_pc_addend) = decompose_got_addend(
                        layout.arch,
                        caller_is_exec,
                        src,
                        r_offset,
                        r_type,
                        r_addend,
                    );
                    match resolve_tls_dyn_patch(
                        kind,
                        store,
                        global_syms,
                        layout,
                        si,
                        sym_id,
                        r_offset,
                        r_type,
                        got_target_addend,
                    )? {
                        TlsDynPatch::GotPair(pair_vma) => {
                            got_slot_vma = Some(pair_vma);
                            eff_addend = reloc_pc_addend;
                        }
                        // In an x86-64 executable whose Local-Dynamic bases all yield the
                        // thread pointer, a code `DTPOFF32` is the symbol's `TPOFF32`.
                        TlsDynPatch::ModuleOffset(off)
                            if layout.tls_dtpoff_as_tpoff && caller_is_exec =>
                        {
                            s_vma = if let Some(tls) = layout.tls_segment.as_ref() {
                                compute_static_tls_tprel(
                                    layout.arch,
                                    tls.memsz,
                                    tls.align,
                                    off,
                                    0,
                                ) as u64
                            } else {
                                off
                            };
                        }
                        TlsDynPatch::ModuleOffset(off) => s_vma = off,
                        TlsDynPatch::RelaxToLocalExec(tprel) => {
                            relax_aarch64_tlsdesc_to_le(
                                dst,
                                &RelocContext {
                                    arch: layout.arch,
                                    obj_name,
                                    sec_name,
                                    r_offset,
                                    r_type,
                                    s: tprel as u64,
                                    a: 0,
                                    p: pc.vma + r_offset,
                                    g: None,
                                    got_base: layout.got_base_vma,
                                },
                            )?;
                            continue;
                        }
                    }
                } else if reloc_is_tls_le(layout.arch, r_type) {
                    // 2. Local-Exec TLS relocation (`R_AARCH64_TLSLE_*` / `R_X86_64_TPOFF32`)
                    let g_idx_opt = if bind == STB_LOCAL {
                        None
                    } else {
                        global_syms
                            .by_name
                            .get(store.syms.name[sym_id].as_str())
                            .copied()
                    };
                    let sym_tls_off_opt = if bind == STB_LOCAL {
                        layout.input_sym_tls_offset[sym_id]
                    } else {
                        g_idx_opt.and_then(|gi| layout.global_sym_tls_offset[gi])
                    };
                    if let Some(sym_tls_off) = sym_tls_off_opt {
                        let tls = layout.tls_segment.as_ref().ok_or_else(|| {
                            LinkError::UnsupportedTls {
                                object: obj_name.to_string(),
                                section: sec_name.to_string(),
                            }
                        })?;
                        s_vma = compute_static_tls_tprel(
                            layout.arch,
                            tls.memsz,
                            tls.align,
                            sym_tls_off,
                            0,
                        ) as u64;
                    } else if layout.output_kind.is_executable()
                        && g_idx_opt.is_some_and(|gi| {
                            matches!(
                                global_syms.entries[gi].resolution,
                                SymResolution::WeakUndefined { .. }
                                    | SymResolution::Undefined { .. }
                                    | SymResolution::LazyArchiveMember { .. }
                            )
                        })
                    {
                        s_vma = compute_weak_undef_static_tls_le_tprel(
                            layout.arch,
                            layout.tls_segment.as_ref(),
                            eff_addend,
                        ) as u64;
                        eff_addend = 0;
                    } else {
                        return Err(LinkError::RelocOverflow {
                            object: obj_name.to_string(),
                            section: sec_name.to_string(),
                            offset: r_offset,
                            r_type,
                            detail: format!(
                                "Local-Exec TLS relocation requires locally defined STT_TLS symbol '{}'",
                                store.syms.name[sym_id]
                            ),
                        });
                    }
                } else if reloc_is_tls_got_ie(layout.arch, r_type) {
                    // 3. Initial-Exec TLS GOT relocation (`R_AARCH64_TLSIE_*` / `R_X86_64_GOTTPOFF`)
                    let (got_target_addend, reloc_pc_addend) = decompose_got_addend(
                        layout.arch,
                        caller_is_exec,
                        src,
                        r_offset,
                        r_type,
                        r_addend,
                    );
                    eff_addend = reloc_pc_addend;
                    let key = if bind == STB_LOCAL {
                        GotKey::TlsGotTpRelLocal {
                            obj_id: store.syms.obj_id[sym_id],
                            sym_id: sym_id as u32,
                            addend: got_target_addend,
                        }
                    } else {
                        let g_idx = global_syms.by_name[store.syms.name[sym_id].as_str()];
                        GotKey::TlsGotTpRelGlobal {
                            gsym_idx: g_idx as u32,
                            addend: got_target_addend,
                        }
                    };
                    if let Some(&slot) = layout.got_map.get(&key) {
                        got_slot_vma = Some(layout.got_vma + (slot as u64) * 8);
                    }
                } else if bind == STB_LOCAL {
                    if reloc_needs_got_slot(layout.arch, r_type) {
                        let (got_target_addend, reloc_pc_addend) = decompose_got_addend(
                            layout.arch,
                            caller_is_exec,
                            src,
                            r_offset,
                            r_type,
                            r_addend,
                        );
                        eff_addend = reloc_pc_addend;
                        let key = GotKey::LocalSym {
                            obj_id: store.syms.obj_id[sym_id],
                            sym_id: sym_id as u32,
                            addend: got_target_addend,
                        };
                        if let Some((idx, ie)) = layout.ifunc.local(sym_id)
                            && !ie.canonical
                        {
                            // The resolved address lives in the IFUNC's `.igot.plt` slot.
                            got_slot_vma = Some(layout.igot_vma + (idx as u64) * 8);
                        } else if let Some(&slot) = layout.got_map.get(&key) {
                            got_slot_vma = Some(layout.got_vma + (slot as u64) * 8);
                        }
                    } else if let Some(tsec) = store.syms.sec_id[sym_id]
                        && let Some((pool_off, res_add)) = merged_strings.resolve_reloc_target(
                            layout.arch,
                            caller_is_exec,
                            src,
                            r_offset,
                            tsec,
                            store.syms.st_type[sym_id],
                            store.syms.st_value[sym_id],
                            r_type,
                            r_addend,
                        )
                    {
                        s_vma = layout.merged_str_vma + pool_off;
                        eff_addend = res_add;
                    }
                } else if let Some(&g_idx) =
                    global_syms.by_name.get(store.syms.name[sym_id].as_str())
                {
                    if layout.output_kind.is_dynamic()
                        && reloc_is_plt_branch(layout.arch, r_type, caller_is_exec)
                        && let Some(&plt_idx) = layout.dyn_plan.gsym_to_plt.get(&(g_idx as u32))
                    {
                        s_vma = plt_slot_vma(layout.arch, layout.plt_vma, plt_idx);
                    } else if caller_is_exec
                        && matches!(
                            global_syms.entries[g_idx].resolution,
                            SymResolution::WeakUndefined { .. }
                        )
                        && !is_linker_defined_symbol(&global_syms.entries[g_idx].name)
                        && matches!(
                            (layout.arch, r_type),
                            (
                                Arch::AArch64,
                                R_AARCH64_CALL26 | R_AARCH64_JUMP26 | R_AARCH64_CONDBR19
                            ) | (Arch::X86_64, R_X86_64_PLT32 | R_X86_64_PC32)
                        )
                    {
                        // Locally-bound unresolved weak branch (`StaticExec`, or `STV_HIDDEN`
                        // `WeakUndefined` in `-pie` / `-shared`):
                        // - AAELF64 §5.7.6: rewrite `CALL26` / `JUMP26` / `CONDBR19` to `NOP`.
                        // - x86-64 psABI: write zero displacement (`S + A - P = 0`) in PIC or
                        //   when `0` is out of signed 32-bit PC-relative range.
                        if layout.arch == Arch::AArch64 {
                            let off = r_offset as usize;
                            if off.checked_add(4).is_some_and(|end| end <= dst.len()) {
                                write_u32_le(dst, off, 0xd503_201f);
                                continue;
                            }
                        } else {
                            let p = (pc.vma + r_offset) as i128;
                            let disp = (s_vma as i128) + (eff_addend as i128) - p;
                            if layout.output_kind.is_pic_or_dso()
                                || disp < i32::MIN as i128
                                || disp > i32::MAX as i128
                            {
                                s_vma = ((pc.vma + r_offset) as i64)
                                    .wrapping_sub(eff_addend)
                                    as u64;
                            }
                        }
                    } else if reloc_needs_got_slot(layout.arch, r_type) {
                        let (got_target_addend, reloc_pc_addend) = decompose_got_addend(
                            layout.arch,
                            caller_is_exec,
                            src,
                            r_offset,
                            r_type,
                            r_addend,
                        );
                        eff_addend = reloc_pc_addend;
                        let key = GotKey::Global {
                            gsym_idx: g_idx as u32,
                            addend: got_target_addend,
                        };
                        if let Some((idx, ie)) = layout.ifunc.global(g_idx)
                            && !ie.canonical
                        {
                            got_slot_vma = Some(layout.igot_vma + (idx as u64) * 8);
                        } else if let Some(&slot) = layout.got_map.get(&key) {
                            got_slot_vma = Some(layout.got_vma + (slot as u64) * 8);
                        }
                    } else if let SymResolution::StrongDef(def) | SymResolution::WeakDef(def) =
                        global_syms.entries[g_idx].resolution
                        && let Some(tsec) = def.sec_id
                        && let Some((pool_off, res_add)) = merged_strings.resolve_reloc_target(
                            layout.arch,
                            caller_is_exec,
                            src,
                            r_offset,
                            tsec,
                            def.st_type,
                            def.value,
                            r_type,
                            r_addend,
                        )
                    {
                        s_vma = layout.merged_str_vma + pool_off;
                        eff_addend = res_add;
                    }
                }

                let reloc_ctx = RelocContext {
                    arch: layout.arch,
                    obj_name,
                    sec_name,
                    r_offset,
                    r_type,
                    s: s_vma,
                    a: eff_addend,
                    p: pc.vma + r_offset,
                    g: got_slot_vma,
                    got_base: layout.got_base_vma,
                };
                apply_relocation(dst, &reloc_ctx)?;
            }
            Ok(())
        }
        ChunkPayload::BssSec(_) | ChunkPayload::CommonSym(_) | ChunkPayload::CopyRel(_) => Ok(()),
    }
}

const fn irelative_type(arch: Arch) -> u32 {
    match arch {
        Arch::AArch64 => R_AARCH64_IRELATIVE,
        Arch::X86_64 => R_X86_64_IRELATIVE,
    }
}

#[allow(clippy::too_many_arguments)]
fn write_phdr(
    buf: &mut [u8],
    off: usize,
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_paddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
) {
    let phdr = Elf64Phdr {
        p_type: U32::new(LittleEndian, p_type),
        p_flags: U32::new(LittleEndian, p_flags),
        p_offset: U64::new(LittleEndian, p_offset),
        p_vaddr: U64::new(LittleEndian, p_vaddr),
        p_paddr: U64::new(LittleEndian, p_paddr),
        p_filesz: U64::new(LittleEndian, p_filesz),
        p_memsz: U64::new(LittleEndian, p_memsz),
        p_align: U64::new(LittleEndian, p_align),
    };
    buf[off..off + ELF64_PHDR_SIZE].copy_from_slice(bytes_of(&phdr));
}

#[allow(clippy::too_many_arguments)]
fn write_shdr(
    buf: &mut [u8],
    off: usize,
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
    let shdr = Elf64Shdr {
        sh_name: U32::new(LittleEndian, sh_name),
        sh_type: U32::new(LittleEndian, sh_type),
        sh_flags: U64::new(LittleEndian, sh_flags),
        sh_addr: U64::new(LittleEndian, sh_addr),
        sh_offset: U64::new(LittleEndian, sh_offset),
        sh_size: U64::new(LittleEndian, sh_size),
        sh_link: U32::new(LittleEndian, sh_link),
        sh_info: U32::new(LittleEndian, sh_info),
        sh_addralign: U64::new(LittleEndian, sh_addralign),
        sh_entsize: U64::new(LittleEndian, sh_entsize),
    };
    buf[off..off + ELF64_SHDR_SIZE].copy_from_slice(bytes_of(&shdr));
}
