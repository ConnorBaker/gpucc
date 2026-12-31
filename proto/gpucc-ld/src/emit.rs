//! Static ELF64 (`ET_EXEC`) binary emitter & zero-`unsafe` parallel relocation scatter.

use std::thread;

use crate::elf::*;
use crate::gc_icf::{is_unwind_metadata_section, GcResult, MergedStringPool};
use crate::ingest::{worker_count, ColumnarStore};
use crate::layout::{decompose_got_addend, ChunkPayload, GotKey, LinkLayout, PlacedChunk};
use crate::reloc::{apply_relocation, reloc_needs_got_slot, RelocContext};
use crate::sym_resolve::{GlobalSymTable, SymResolution};

struct StringTableBuilder {
    bytes: Vec<u8>,
}

impl StringTableBuilder {
    fn new() -> Self {
        Self { bytes: vec![0] }
    }

    fn push(&mut self, s: &str) -> u32 {
        if s.is_empty() {
            return 0;
        }
        let off = self.bytes.len() as u32;
        self.bytes.extend_from_slice(s.as_bytes());
        self.bytes.push(0);
        off
    }
}

struct OutSym {
    st_name: u32,
    st_info: u8,
    st_other: u8,
    st_shndx: u16,
    st_value: u64,
    st_size: u64,
}

pub fn emit_executable(
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    gc: &GcResult,
    merged_strings: &MergedStringPool,
    layout: &LinkLayout,
) -> Result<Vec<u8>, LinkError> {
    // 1. Build `.symtab`, `.strtab`, and `.shstrtab` non-alloc metadata tables.
    let mut strtab = StringTableBuilder::new();
    let mut out_syms: Vec<OutSym> = Vec::new();
    // ELF symbol 0 is always STN_UNDEF
    out_syms.push(OutSym {
        st_name: 0,
        st_info: 0,
        st_other: 0,
        st_shndx: SHN_UNDEF,
        st_value: 0,
        st_size: 0,
    });

    // Emit live `STB_LOCAL` symbols first (required by ELF `sh_info` partitioning).
    for obj_id in 0..store.objs.len() {
        if !store.objs.active[obj_id] {
            continue;
        }
        let (s_start, s_end) = store.objs.sym_range[obj_id];
        for sym_id in s_start..s_end {
            let si = sym_id as usize;
            if store.syms.st_bind[si] != STB_LOCAL {
                continue;
            }
            let st_type = store.syms.st_type[si];
            if st_type == STT_SECTION || st_type == STT_FILE {
                continue;
            }
            let name = store.syms.name[si].as_str();
            if name.is_empty() || name.starts_with("$x") || name.starts_with("$d") {
                continue;
            }
            if let Some(sid) = store.syms.sec_id[si] {
                let seci = sid as usize;
                if !gc.live_secs[seci] {
                    continue;
                }
                let shndx = layout.sec_out_shndx[seci];
                if shndx == SHN_UNDEF {
                    continue;
                }
                let st_name = strtab.push(name);
                out_syms.push(OutSym {
                    st_name,
                    st_info: (STB_LOCAL << 4) | (st_type & 0xf),
                    st_other: store.syms.st_other[si],
                    st_shndx: shndx,
                    st_value: layout.input_sym_vma[si],
                    st_size: store.syms.st_size[si],
                });
            }
        }
    }
    let symtab_first_global = out_syms.len() as u32;

    // Emit live `STB_GLOBAL` / `STB_WEAK` symbols.
    for (g_idx, entry) in global_syms.entries.iter().enumerate() {
        let shndx = layout.global_sym_shndx[g_idx];
        if shndx == SHN_UNDEF {
            continue;
        }
        let (bind, st_type, st_other, st_size) = match entry.resolution {
            SymResolution::StrongDef(def) => (STB_GLOBAL, def.st_type, def.st_other, def.size),
            SymResolution::WeakDef(def) => (STB_WEAK, def.st_type, def.st_other, def.size),
            SymResolution::CommonDef { max_size, .. } => (STB_GLOBAL, STT_OBJECT, 0, max_size),
            _ => (STB_GLOBAL, STT_NOTYPE, 0, 0),
        };
        let st_name = strtab.push(&entry.name);
        out_syms.push(OutSym {
            st_name,
            st_info: (bind << 4) | (st_type & 0xf),
            st_other,
            st_shndx: shndx,
            st_value: layout.global_sym_vma[g_idx],
            st_size,
        });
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

    // Compute exact file offsets for `.symtab`, `.strtab`, `.shstrtab`, and the section header table.
    let symtab_off = align_up(layout.payload_file_end, 8);
    let symtab_size = (out_syms.len() * ELF64_SYM_SIZE) as u64;
    let strtab_off = symtab_off + symtab_size;
    let strtab_size = strtab.bytes.len() as u64;
    let shstrtab_off = strtab_off + strtab_size;
    let shstrtab_size = shstrtab.bytes.len() as u64;
    let shdr_table_off = align_up(shstrtab_off + shstrtab_size, 8);

    // Total section headers: 1 (`SHT_NULL`) + `output_sections.len()` + 3 (`.symtab`, `.strtab`, `.shstrtab`)
    let total_shnum = 1 + layout.output_sections.len() + 3;
    let total_file_size = (shdr_table_off as usize) + total_shnum * ELF64_SHDR_SIZE;
    let mut out_buf = vec![0u8; total_file_size];

    // 2. Write `Elf64_Ehdr` (64 bytes at offset 0).
    let shstrndx = (total_shnum - 1) as u16;
    out_buf[0..4].copy_from_slice(&ELFMAG);
    out_buf[4] = ELFCLASS64;
    out_buf[5] = ELFDATA2LSB;
    out_buf[6] = EV_CURRENT;
    out_buf[7] = ELFOSABI_NONE;
    write_u16_le(&mut out_buf, 16, ET_EXEC);
    write_u16_le(&mut out_buf, 18, layout.arch.e_machine());
    write_u32_le(&mut out_buf, 20, EV_CURRENT as u32);
    write_u64_le(&mut out_buf, 24, layout.entry_vma);
    write_u64_le(&mut out_buf, 32, ELF64_EHDR_SIZE as u64); // e_phoff
    write_u64_le(&mut out_buf, 40, shdr_table_off); // e_shoff
    write_u32_le(&mut out_buf, 48, 0); // e_flags
    write_u16_le(&mut out_buf, 52, ELF64_EHDR_SIZE as u16);
    write_u16_le(&mut out_buf, 54, ELF64_PHDR_SIZE as u16);
    write_u16_le(&mut out_buf, 56, layout.phnum);
    write_u16_le(&mut out_buf, 58, ELF64_SHDR_SIZE as u16);
    write_u16_le(&mut out_buf, 60, total_shnum as u16);
    write_u16_le(&mut out_buf, 62, shstrndx);

    // 3. Write `Elf64_Phdr` table (`PT_LOAD` segments + non-executable `PT_GNU_STACK`).
    let mut ph_off = ELF64_EHDR_SIZE;
    for seg in &layout.segments {
        write_phdr(
            &mut out_buf,
            ph_off,
            PT_LOAD,
            seg.p_flags,
            seg.file_offset,
            seg.vaddr,
            seg.vaddr,
            seg.filesz,
            seg.memsz,
            seg.align,
        );
        ph_off += ELF64_PHDR_SIZE;
    }
    // Always emit `PT_GNU_STACK` with `PF_R | PF_W` (NEVER `PF_X` — required by glibc 2.41+ & Linux security).
    write_phdr(
        &mut out_buf,
        ph_off,
        PT_GNU_STACK,
        PF_R | PF_W,
        0,
        0,
        0,
        0,
        0,
        0x10,
    );

    // 4. Zero-`unsafe` Parallel Section Copy + Relocation Scatter via `split_at_mut`!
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
    let mut sym_cursor = symtab_off as usize;
    for sym in &out_syms {
        write_u32_le(&mut out_buf, sym_cursor, sym.st_name);
        out_buf[sym_cursor + 4] = sym.st_info;
        out_buf[sym_cursor + 5] = sym.st_other;
        write_u16_le(&mut out_buf, sym_cursor + 6, sym.st_shndx);
        write_u64_le(&mut out_buf, sym_cursor + 8, sym.st_value);
        write_u64_le(&mut out_buf, sym_cursor + 16, sym.st_size);
        sym_cursor += ELF64_SYM_SIZE;
    }

    out_buf[strtab_off as usize..(strtab_off + strtab_size) as usize]
        .copy_from_slice(&strtab.bytes);
    out_buf[shstrtab_off as usize..(shstrtab_off + shstrtab_size) as usize]
        .copy_from_slice(&shstrtab.bytes);

    // Section Header [0] is SHT_NULL (already zeroed).
    let mut sh_cursor = (shdr_table_off as usize) + ELF64_SHDR_SIZE;
    for (i, os) in layout.output_sections.iter().enumerate() {
        write_shdr(
            &mut out_buf,
            sh_cursor,
            alloc_sh_names[i],
            os.sh_type,
            os.sh_flags,
            os.vma,
            os.file_offset,
            os.size,
            0,
            0,
            os.addralign,
            os.entsize,
        );
        sh_cursor += ELF64_SHDR_SIZE;
    }

    let symtab_shndx = (1 + layout.output_sections.len()) as u32;
    let strtab_shndx = symtab_shndx + 1;
    write_shdr(
        &mut out_buf,
        sh_cursor,
        symtab_sh_name,
        SHT_SYMTAB,
        0,
        0,
        symtab_off,
        symtab_size,
        strtab_shndx,
        symtab_first_global,
        8,
        ELF64_SYM_SIZE as u64,
    );
    sh_cursor += ELF64_SHDR_SIZE;

    write_shdr(
        &mut out_buf,
        sh_cursor,
        strtab_sh_name,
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
    sh_cursor += ELF64_SHDR_SIZE;

    write_shdr(
        &mut out_buf,
        sh_cursor,
        shstrtab_sh_name,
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

    let mut results: Vec<Result<(), LinkError>> = (0..worker_tasks.len()).map(|_| Ok(())).collect();
    thread::scope(|s| {
        for ((sub_buf, base_off, group), res_slot) in worker_tasks.into_iter().zip(results.iter_mut())
        {
            s.spawn(move || {
                for pc in group {
                    let rel_start = (pc.file_offset as usize) - base_off;
                    let rel_end = rel_start + (pc.size as usize);
                    if let Err(e) = scatter_one_chunk(
                        &mut sub_buf[rel_start..rel_end],
                        pc,
                        store,
                        global_syms,
                        gc,
                        merged_strings,
                        layout,
                    ) {
                        *res_slot = Err(e);
                        return;
                    }
                }
            });
        }
    });

    for res in results {
        res?;
    }
    Ok(())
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
        ChunkPayload::MergedStrings => {
            dst.copy_from_slice(&merged_strings.data);
            Ok(())
        }
        ChunkPayload::Got => {
            for (slot_idx, key) in layout.got_entries.iter().enumerate() {
                let slot_val = match *key {
                    GotKey::Global { gsym_idx, addend } => {
                        let gi = gsym_idx as usize;
                        let base = match global_syms.entries[gi].resolution {
                            SymResolution::StrongDef(def) | SymResolution::WeakDef(def) => {
                                if let Some(tsec) = def.sec_id {
                                    if merged_strings.is_merged_sec[tsec as usize] {
                                        let raw_off =
                                            (def.value as i64).wrapping_add(addend).max(0) as u64;
                                        write_u64_le(
                                            dst,
                                            slot_idx * 8,
                                            layout.merged_str_vma
                                                + merged_strings.lookup_sec_offset(tsec, raw_off),
                                        );
                                        continue;
                                    }
                                }
                                layout.global_sym_vma[gi]
                            }
                            _ => layout.global_sym_vma[gi],
                        };
                        if base == 0 {
                            0
                        } else {
                            (base as i64).wrapping_add(addend) as u64
                        }
                    }
                    GotKey::LocalSym {
                        sym_id, addend, ..
                    } => {
                        let si = sym_id as usize;
                        if let Some(tsec) = store.syms.sec_id[si] {
                            if merged_strings.is_merged_sec[tsec as usize] {
                                let raw_off = (store.syms.st_value[si] as i64)
                                    .wrapping_add(addend)
                                    .max(0) as u64;
                                write_u64_le(
                                    dst,
                                    slot_idx * 8,
                                    layout.merged_str_vma
                                        + merged_strings.lookup_sec_offset(tsec, raw_off),
                                );
                                continue;
                            }
                        }
                        (layout.input_sym_vma[si] as i64).wrapping_add(addend) as u64
                    }
                };
                write_u64_le(dst, slot_idx * 8, slot_val);
            }
            Ok(())
        }
        ChunkPayload::InputSec(sec_id) => {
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

                // Skip patching relocations inside `.eh_frame` pointing to GC-stripped dead sections.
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

                // Compute `(S, A, got_slot_vma)` handling `SHF_MERGE | SHF_STRINGS` string pools
                // and `G(GDAT(S + A))` GOT slot entries.
                let mut s_vma = layout.input_sym_vma[sym_id];
                let mut eff_addend = r_addend;
                let mut got_slot_vma: Option<u64> = None;

                if bind == STB_LOCAL {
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
                        if let Some(&slot) = layout.got_map.get(&key) {
                            got_slot_vma = Some(layout.got_vma + (slot as u64) * 8);
                        }
                    } else if let Some(tsec) = store.syms.sec_id[sym_id] {
                        if let Some((pool_off, res_add)) = merged_strings.resolve_reloc_target(
                            layout.arch,
                            caller_is_exec,
                            src,
                            r_offset,
                            tsec,
                            store.syms.st_type[sym_id],
                            store.syms.st_value[sym_id],
                            r_type,
                            r_addend,
                        ) {
                            s_vma = layout.merged_str_vma + pool_off;
                            eff_addend = res_add;
                        }
                    }
                } else if let Some(&g_idx) = global_syms.by_name.get(store.syms.name[sym_id].as_str())
                {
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
                        let key = GotKey::Global {
                            gsym_idx: g_idx as u32,
                            addend: got_target_addend,
                        };
                        if let Some(&slot) = layout.got_map.get(&key) {
                            got_slot_vma = Some(layout.got_vma + (slot as u64) * 8);
                        }
                    } else if let SymResolution::StrongDef(def) | SymResolution::WeakDef(def) =
                        global_syms.entries[g_idx].resolution
                    {
                        if let Some(tsec) = def.sec_id {
                            if let Some((pool_off, res_add)) = merged_strings.resolve_reloc_target(
                                layout.arch,
                                caller_is_exec,
                                src,
                                r_offset,
                                tsec,
                                def.st_type,
                                def.value,
                                r_type,
                                r_addend,
                            ) {
                                s_vma = layout.merged_str_vma + pool_off;
                                eff_addend = res_add;
                            }
                        }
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
                    got_base: layout.got_vma,
                };
                apply_relocation(dst, &reloc_ctx)?;
            }
            Ok(())
        }
        ChunkPayload::BssSec(_) | ChunkPayload::CommonSym(_) => Ok(()),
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
    write_u32_le(buf, off, p_type);
    write_u32_le(buf, off + 4, p_flags);
    write_u64_le(buf, off + 8, p_offset);
    write_u64_le(buf, off + 16, p_vaddr);
    write_u64_le(buf, off + 24, p_paddr);
    write_u64_le(buf, off + 32, p_filesz);
    write_u64_le(buf, off + 40, p_memsz);
    write_u64_le(buf, off + 48, p_align);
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
    write_u32_le(buf, off, sh_name);
    write_u32_le(buf, off + 4, sh_type);
    write_u64_le(buf, off + 8, sh_flags);
    write_u64_le(buf, off + 16, sh_addr);
    write_u64_le(buf, off + 24, sh_offset);
    write_u64_le(buf, off + 32, sh_size);
    write_u32_le(buf, off + 40, sh_link);
    write_u32_le(buf, off + 44, sh_info);
    write_u64_le(buf, off + 48, sh_addralign);
    write_u64_le(buf, off + 56, sh_entsize);
}
