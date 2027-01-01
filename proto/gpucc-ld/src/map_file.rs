//! `-Map=<path>`: a deterministic link map in the `lld` column format
//! (`VMA LMA Size Align Out In Symbol`): every allocated output section, the input sections
//! and synthesized chunks placed in it, and the symbols each input section defines.
//!
//! The text depends only on the link result, never on hash iteration order, thread count or
//! time, so two links of the same inputs produce byte-identical maps.

use std::fmt::Write as _;

use crate::elf::*;
use crate::gc_icf::GcResult;
use crate::ingest::ColumnarStore;
use crate::layout::{ChunkPayload, LinkLayout};
use crate::sym_resolve::{GlobalSymTable, SymResolution};

struct MapSym<'a> {
    vma: u64,
    size: u64,
    name: &'a str,
}

fn push_row(out: &mut String, vma: u64, size: u64, align: u64, indent: usize, text: &str) {
    // (A static or dynamic ELF image is loaded where it is linked: LMA == VMA.)
    let _ = writeln!(
        out,
        "{vma:16x} {vma:16x} {size:8x} {align:5} {:indent$}{text}",
        ""
    );
}

/// Render the link map of a finished layout.
pub fn render_link_map(
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    gc: &GcResult,
    layout: &LinkLayout,
) -> String {
    // Symbols per placed input section: locals, and the globals whose winning definition
    // lives there.
    let n_secs = store.secs.len();
    let mut sec_syms: Vec<Vec<MapSym<'_>>> = (0..n_secs).map(|_| Vec::new()).collect();
    for obj_id in 0..store.objs.len() {
        if !store.objs.active[obj_id] {
            continue;
        }
        let (s_start, s_end) = store.objs.sym_range[obj_id];
        for sym_id in s_start..s_end {
            let si = sym_id as usize;
            let Some(sid) = store.syms.sec_id[si] else {
                continue;
            };
            let sid = sid as usize;
            let st_type = store.syms.st_type[si];
            let name = store.syms.name[si].as_str();
            if !gc.live_secs[sid]
                || matches!(st_type, STT_SECTION | STT_FILE)
                || name.is_empty()
                || name.starts_with("$x")
                || name.starts_with("$d")
            {
                continue;
            }
            let (vma, size) = if store.syms.st_bind[si] == STB_LOCAL {
                (layout.input_sym_vma[si], store.syms.st_size[si])
            } else {
                let Some(&g_idx) = global_syms.by_name.get(name) else {
                    continue;
                };
                match global_syms.entries[g_idx].resolution {
                    SymResolution::StrongDef(def) | SymResolution::WeakDef(def)
                        if def.sec_id == Some(sid as u32) =>
                    {
                        (layout.global_sym_vma[g_idx], def.size)
                    }
                    _ => continue,
                }
            };
            sec_syms[sid].push(MapSym { vma, size, name });
        }
    }
    for syms in &mut sec_syms {
        syms.sort_by(|a, b| (a.vma, a.name, a.size).cmp(&(b.vma, b.name, b.size)));
        syms.dedup_by(|a, b| a.vma == b.vma && a.name == b.name);
    }

    let mut out = String::new();
    out.push_str("             VMA              LMA     Size Align Out     In      Symbol\n");

    let push_input_sec = |out: &mut String, sid: usize, vma: u64, size: u64, align: u64| {
        let obj_name = store.objs.name[store.secs.obj_id[sid] as usize].as_str();
        push_row(
            out,
            vma,
            size,
            align,
            8,
            &format!("{obj_name}:({})", store.secs.name[sid]),
        );
        for sym in &sec_syms[sid] {
            // (A symbol relocated elsewhere, e.g. an IFUNC at its `.iplt` stub, is skipped.)
            if sym.vma >= vma && sym.vma <= vma + size {
                push_row(out, sym.vma, sym.size, 1, 16, sym.name);
            }
        }
    };

    // Output sections in address order (`.tbss` overlays the start of what follows `.tdata`).
    let mut order: Vec<usize> = (0..layout.output_sections.len()).collect();
    order.sort_by_key(|&i| (layout.output_sections[i].vma, i));

    for os_idx in order {
        let os = &layout.output_sections[os_idx];
        push_row(&mut out, os.vma, os.size, os.addralign, 0, &os.name);

        for pc in layout
            .placed_chunks
            .iter()
            .filter(|pc| pc.out_sec_idx == os_idx)
        {
            match pc.payload {
                ChunkPayload::InputSec(sid)
                | ChunkPayload::BssSec(sid)
                | ChunkPayload::TDataSec(sid) => {
                    push_input_sec(&mut out, sid as usize, pc.vma, pc.size, pc.align);
                }
                ChunkPayload::CommonSym(g_idx) => {
                    push_row(&mut out, pc.vma, pc.size, pc.align, 8, "<internal>:(COMMON)");
                    push_row(
                        &mut out,
                        pc.vma,
                        pc.size,
                        1,
                        16,
                        &global_syms.entries[g_idx as usize].name,
                    );
                }
                ChunkPayload::VeneerIsland { .. } => {
                    push_row(&mut out, pc.vma, pc.size, pc.align, 8, "<internal>:(veneers)");
                }
                ChunkPayload::CopyRel(_) => {
                    push_row(&mut out, pc.vma, pc.size, pc.align, 8, "<internal>:(.bss.copy)");
                }
                _ => {
                    push_row(
                        &mut out,
                        pc.vma,
                        pc.size,
                        pc.align,
                        8,
                        &format!("<internal>:({})", os.name),
                    );
                }
            }
        }

        // `.tbss` inputs are laid out inside `PT_TLS` only, not as file/VMA chunks.
        if os.sh_type == SHT_NOBITS && (os.sh_flags & SHF_TLS) != 0 {
            let mut tbss: Vec<usize> = (0..n_secs)
                .filter(|&sid| {
                    gc.live_secs[sid]
                        && store.secs.sh_type[sid] == SHT_NOBITS
                        && (store.secs.sh_flags[sid] & SHF_TLS) != 0
                        && layout.sec_out_shndx[sid] as usize == os_idx + 1
                })
                .collect();
            tbss.sort_by_key(|&sid| (layout.sec_vma[sid], sid));
            tbss.dedup_by_key(|sid| layout.sec_vma[*sid]);
            for sid in tbss {
                push_input_sec(
                    &mut out,
                    sid,
                    layout.sec_vma[sid],
                    store.secs.sh_size[sid],
                    store.secs.sh_addralign[sid].max(1),
                );
            }
        }
    }
    out
}
