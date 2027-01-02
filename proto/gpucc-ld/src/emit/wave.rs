//! Split converged PT_LOADs at VMA discontinuities and bounded slab
//! boundaries. Each run has one upload, resident affine layout + scatter +
//! RELA patching, and one final readback. No allocation for NOBITS gaps.

use gpucc_hal::{HybridBackend, LinkInput, LinkRank, LinkReloc, LinkRow, LinkSection, LinkSymbol};
use rustc_hash::FxHashMap;

use super::{Patch, apply_tls_relaxation, plan_relocations, synthesize};
use crate::elf::*;
use crate::gc_icf::{GcResult, MergedStringPool};
use crate::ingest::ColumnarStore;
use crate::layout::{ChunkPayload, LinkLayout, PlacedChunk};
use crate::reloc::{RelocContext, apply_image_relocation, relax_aarch64_tlsdesc_to_le};
use crate::sym_resolve::GlobalSymTable;

impl Patch<'_> {
    fn span(&self, store: &ColumnarStore) -> (u64, u64) {
        let (start, len) = match self {
            Self::Rela { ctx, .. } | Self::Desc(ctx) => (ctx.r_offset, ctx.width()),
            Self::Tls(_, id) => {
                let off = store.relocs.r_offset[*id as usize];
                match (store.arch, store.relocs.r_type[*id as usize]) {
                    (Some(Arch::X86_64), R_X86_64_TLSGD) => (off.saturating_sub(4), 16),
                    (Some(Arch::X86_64), R_X86_64_TLSLD) => {
                        // Direct and indirect calls have different sizes.
                        let data = &store.secs.data[store.relocs.sec_id[*id as usize] as usize];
                        let len = crate::reloc::x86_64_tlsld_sequence(data, off)
                            .map_or(13, |(_, call)| call - off + 7);
                        (off.saturating_sub(3), len)
                    }
                    (Some(Arch::X86_64), R_X86_64_GOTPC32_TLSDESC) => (off.saturating_sub(3), 7),
                    (Some(Arch::X86_64), R_X86_64_TLSDESC_CALL) => (off, 2),
                    (Some(Arch::AArch64), R_AARCH64_TLSGD_ADD_LO12_NC) => (off, 12),
                    _ => (off, 4),
                }
            }
        };
        (start, start.saturating_add(len))
    }
}

/// Preserve input RELA order for composed/overlapping sites without moving
/// unrelated patches off the GPU. Sorted, disjoint input needs no scratch.
fn overlapping_sites(patches: &[Patch<'_>], store: &ColumnarStore) -> Vec<bool> {
    let spans = || patches.iter().map(|patch| patch.span(store));
    let mut end = 0;
    for (start, next) in spans() {
        if start < end {
            let mut intervals: Vec<_> = spans().enumerate().collect();
            intervals.sort_unstable_by_key(|&(_, (start, _))| start);
            let mut composed = vec![false; patches.len()];
            let (mut owner, (_, mut high)) = intervals[0];
            for &(i, (lo, hi)) in &intervals[1..] {
                if lo < high {
                    composed[owner] = true;
                    composed[i] = true;
                }
                if hi > high {
                    high = hi;
                    owner = i;
                }
            }
            return composed;
        }
        end = next;
    }
    Vec::new()
}

// Bound image/payload transfers independently of the size of a DSO.
const SLAB: u64 = 64 << 20;

struct Fragment {
    vma: u64,
    input: Option<usize>,
    // Offset within the original ELF64 section, for split sections.
    start: u64,
}

/// A run with a single VMA-to-file translation. Cross-run targets (including
/// GOT/PLT, COPY, IFUNC and veneers) already have final ELF64 VMAs. Intern
/// these absolute addresses, not original names: the same name can denote
/// different destinations depending on the relocation and binding policy.
#[derive(Default)]
struct ImageRun {
    file_offset: usize,
    fragments: Vec<Fragment>,
    sections: Vec<LinkSection>,
    payload: Vec<u8>,
    targets: FxHashMap<u64, u32>,
    weak: Option<u32>,
    names: Vec<u8>,
    symbols: Vec<LinkSymbol>,
    relocs: Vec<LinkReloc>,
}

impl ImageRun {
    fn end(&self) -> u64 {
        self.fragments.last().unwrap().vma + self.sections.last().unwrap().size as u64
    }

    fn fits(&self, pc: &PlacedChunk) -> bool {
        let base = self.fragments[0].vma;
        let end = self.end();
        pc.vma + pc.size - base <= SLAB
            && pc.vma - base == pc.file_offset - self.file_offset as u64
            && pc.align <= u32::MAX as u64
            && align_up(end, pc.align) == pc.vma
    }

    fn push_rela(&mut self, ctx: &RelocContext<'_>, weak: bool, start: u64) {
        // Empty name for the unique unbound weak, disjoint even from an
        // absolute symbol at zero (whose binary name has eight zero bytes).
        let symbol = if weak {
            *self.weak.get_or_insert_with(|| {
                let idx = self.symbols.len() as u32;
                self.symbols.push(LinkSymbol {
                    rank: LinkRank::WeakUndefined,
                    ..Default::default()
                });
                idx
            })
        } else {
            *self.targets.entry(ctx.s).or_insert_with(|| {
                let idx = self.symbols.len() as u32;
                self.symbols.push(LinkSymbol {
                    name_offset: self.names.len() as u32,
                    name_len: 8,
                    rank: LinkRank::StrongDef,
                    value: ctx.s,
                    ..Default::default()
                });
                self.names.extend_from_slice(&ctx.s.to_le_bytes());
                idx
            })
        };
        self.relocs.push(LinkReloc {
            section: self.sections.len() as u32 - 1,
            offset: (ctx.r_offset - start) as u32,
            symbol,
            kind: ctx.r_type,
            addend: ctx.a,
            got_vma: ctx.g.unwrap_or_default(),
        });
    }

    fn submit(
        &self,
        out: &mut [u8],
        store: &ColumnarStore,
        layout: &LinkLayout,
        backend: &HybridBackend,
    ) -> Result<usize, LinkError> {
        let base_vma = self.fragments[0].vma;
        let end = self.end();
        let output_size = (end - base_vma) as u32;
        let wave = backend
            .gpu_link_elf64_wave(&LinkInput {
                machine: layout.arch.e_machine(),
                base_vma,
                output_size,
                sections: &self.sections,
                payload: &self.payload,
                symbols: &self.symbols,
                strtab: &self.names,
                relocs: &self.relocs,
            })
            .map_err(LinkError::Wave)?;
        if let Some(d) = wave.status {
            if d.row == LinkRow::Relocation {
                // Reproduce the detailed object/section/offset diagnostic for
                // this one rejected field. Never retry or accept a failed wave.
                let r = self.relocs[d.index as usize];
                let fragment = &self.fragments[r.section as usize];
                let si = fragment.input.expect("only input sections have RELAs");
                let r_offset = fragment.start + r.offset as u64;
                let ctx = RelocContext {
                    arch: layout.arch,
                    obj_name: &store.objs.name[store.secs.obj_id[si] as usize],
                    sec_name: &store.secs.name[si],
                    r_offset,
                    r_type: r.kind,
                    s: self.symbols[r.symbol as usize].value,
                    a: r.addend,
                    p: fragment.vma + r.offset as u64,
                    g: Some(r.got_vma),
                    got_base: layout.got_base_vma,
                };
                let pos =
                    self.file_offset + (fragment.vma - base_vma) as usize - fragment.start as usize;
                let weak = self.symbols[r.symbol as usize].rank == LinkRank::WeakUndefined;
                apply_image_relocation(&mut out[pos..][..store.secs.data[si].len()], ctx, weak)?;
            }
            return Err(LinkError::Wave(format!(
                "unexpected image diagnostic: {d:?}"
            )));
        }
        if wave.report.used_bytes != output_size
            || self
                .fragments
                .iter()
                .zip(wave.sections.iter())
                .any(|(fragment, s)| fragment.vma != s.vma)
        {
            return Err(LinkError::Wave(
                "section layout differs from converged VMAs".into(),
            ));
        }
        out[self.file_offset..][..wave.output.len()].copy_from_slice(&wave.output);
        Ok(self.relocs.len())
    }
}

fn input_section(pc: &PlacedChunk) -> Option<usize> {
    match pc.payload {
        ChunkPayload::InputSec(id) | ChunkPayload::TDataSec(id) => Some(id as usize),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn scatter_chunks(
    out: &mut [u8],
    header_len: usize,
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    gc: &GcResult,
    merged_strings: &MergedStringPool,
    layout: &LinkLayout,
    backend: &HybridBackend,
) -> Result<usize, LinkError> {
    // The file-backed part of the first PT_LOAD always starts with EHDR
    // and PHDRs, even in an image with only zero-fill input sections.
    let mut run = ImageRun {
        fragments: vec![Fragment {
            vma: layout.base_addr,
            input: None,
            start: 0,
        }],
        sections: vec![LinkSection::new(0, header_len as u32, 1)],
        payload: out[..header_len].to_vec(),
        ..Default::default()
    };
    let mut count = 0;
    let mut fixups = Vec::new();
    let mut patches = Vec::new();
    let mut eligible = Vec::new();
    for pc in layout
        .placed_chunks
        .iter()
        .filter(|pc| !pc.is_nobits && pc.size > 0)
    {
        let input = input_section(pc);
        let mut synthesized;
        let data = if let Some(si) = input {
            plan_relocations(
                &mut patches,
                si,
                pc,
                store,
                global_syms,
                gc,
                merged_strings,
                layout,
            )?;
            let composed = overlapping_sites(&patches, store);
            for (i, patch) in patches.drain(..).enumerate() {
                match patch {
                    Patch::Rela { ctx, weak }
                        if !composed.get(i).copied().unwrap_or(false)
                            && ctx.wave_supported()
                            && ctx
                                .r_offset
                                .checked_add(ctx.width())
                                .is_some_and(|end| end <= pc.size) =>
                    {
                        eligible.push((ctx, weak));
                    }
                    _ => fixups.push((si, pc, patch)),
                }
            }
            Some(&store.secs.data[si][..])
        } else if matches!(pc.payload, ChunkPayload::MergedStrings) {
            Some(&merged_strings.data[..])
        } else if pc.size > SLAB {
            // Serializers address the entire section (potentially a large
            // .dynstr, .eh_frame or .rela.dyn); split only after synthesis.
            synthesized = vec![0; pc.size as usize];
            synthesize(
                &mut synthesized,
                pc,
                store,
                global_syms,
                merged_strings,
                layout,
            )?;
            Some(&synthesized[..])
        } else {
            None
        };
        if pc.size > SLAB {
            eligible.sort_unstable_by_key(|(ctx, _)| ctx.r_offset);
        }
        let mut relas = &eligible[..];
        let mut start = 0;
        while start < pc.size {
            if start != 0 || !run.fits(pc) {
                count += run.submit(out, store, layout, backend)?;
                run = ImageRun {
                    file_offset: (pc.file_offset + start) as usize,
                    ..Default::default()
                };
            }
            // If a slab edge splits a patch, shorten the slab by up to 7
            // bytes. All eligible sites are disjoint so one adjustment suffices.
            let mut end = (start + SLAB).min(pc.size);
            let n = if end == pc.size {
                relas.len()
            } else {
                let n = relas.partition_point(|(ctx, _)| ctx.r_offset + ctx.width() <= end);
                if let Some((next, _)) = relas.get(n) {
                    end = end.min(next.r_offset);
                }
                n
            };
            let len = end - start;
            let src = run.payload.len();
            run.fragments.push(Fragment {
                vma: pc.vma + start,
                input,
                start,
            });
            // Split continuations are byte-aligned. An initial sh_addralign
            // above u32::MAX also starts a new run (fits), already rebased.
            run.sections.push(LinkSection::new(
                src as u32,
                len as u32,
                if start == 0 {
                    u32::try_from(pc.align).unwrap_or(1)
                } else {
                    1
                },
            ));
            if let Some(data) = data {
                run.payload
                    .extend_from_slice(&data[start as usize..][..len as usize]);
            } else {
                run.payload.resize(src + len as usize, 0);
                synthesize(
                    &mut run.payload[src..],
                    pc,
                    store,
                    global_syms,
                    merged_strings,
                    layout,
                )?;
            }
            for (ctx, weak) in &relas[..n] {
                run.push_rela(ctx, *weak, start);
            }
            relas = &relas[n..];
            start = end;
        }
        eligible.clear();
    }
    count += run.submit(out, store, layout, backend)?;
    // All fences have completed. No GPU patch overlaps a fixup; composed
    // sites and whole TLS sequences retain their original ELF order.
    for (si, pc, patch) in fixups {
        let dst = &mut out[pc.file_offset as usize..][..pc.size as usize];
        match patch {
            Patch::Rela { ctx, weak } => apply_image_relocation(dst, ctx, weak)?,
            Patch::Desc(ctx) => relax_aarch64_tlsdesc_to_le(dst, &ctx)?,
            Patch::Tls(relax, id) => apply_tls_relaxation(
                dst,
                relax,
                store,
                global_syms,
                layout,
                si,
                id,
                pc.vma + store.relocs.r_offset[id as usize],
            )?,
        }
    }
    Ok(count)
}
