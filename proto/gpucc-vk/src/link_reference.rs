//! Independent byte-oriented CPU oracle and GPU-less fallback. No probing,
//! packed keys, word-level patch merging, or affine scan required here.
use crate::engine::link::*;
use crate::{WaveBackend, WaveBuffer};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::time::Instant;

fn hashes(name: &[u8]) -> (u32, u32) {
    name.iter().fold((5381u32, 5381u32), |(h, g), &b| {
        (
            h.wrapping_mul(33).wrapping_add(b as u32),
            g.wrapping_mul(33) ^ b as u32,
        )
    })
}

#[derive(Clone, Copy)]
struct Join {
    first: u32,
    second: u32,
    size: u64,
    align: u32,
}

fn resolve(input: &LinkInput<'_>, sections: &[SectionLayout]) -> Vec<ResolvedSymbol> {
    use LinkRank::*;
    let name = |s: &LinkSymbol| &input.strtab[s.name_offset as usize..][..s.name_len as usize];
    let sym = |i: u32| &input.symbols[i as usize];
    let key = |i| (std::cmp::Reverse(sym(i).rank), sym(i).obj_id, i);
    let mut groups = FxHashMap::default();
    for (i, s) in input.symbols.iter().enumerate() {
        let i = i as u32;
        let g = groups.entry(name(s)).or_insert(Join {
            first: i,
            second: LINK_NONE,
            size: 0,
            align: 0,
        });
        if s.rank == CommonDef {
            g.size = g.size.max(s.size);
            g.align = g.align.max(s.align);
        }
        if key(i) < key(g.first) {
            if sym(g.first).rank == StrongDef {
                g.second = g.first;
            }
            g.first = i;
        } else if i != g.first
            && s.rank == StrongDef
            && (g.second == LINK_NONE || key(i) < key(g.second))
        {
            g.second = i;
        }
    }
    input
        .symbols
        .par_iter()
        .with_min_len(1024)
        .map(|s| {
            let bytes = name(s);
            let (gnu_hash, secondary_hash) = hashes(bytes);
            let g = groups[bytes];
            let w = sym(g.first);
            let (rank, min2_obj_id) = if g.second == LINK_NONE {
                (w.rank, LINK_NONE)
            } else {
                (DuplicateError, sym(g.second).obj_id)
            };
            let base = if w.section == LINK_NONE {
                0
            } else {
                sections[w.section as usize].vma
            };
            ResolvedSymbol {
                gnu_hash,
                secondary_hash,
                rank_bits: rank as u32,
                winner: g.first,
                obj_id: w.obj_id,
                second_strong: g.second,
                min2_obj_id,
                align: if rank == CommonDef { g.align } else { w.align },
                size: if rank == CommonDef { g.size } else { w.size },
                value: if rank < SharedDef {
                    0
                } else {
                    base.wrapping_add(w.value)
                },
            }
        })
        .collect()
}

/// Return the replacement bits and their mask. Signed ELF expressions are
/// evaluated modulo 2^64, then checked for representability before truncation.
fn patch(machine: u16, r: LinkReloc, sym: ResolvedSymbol, p: u64) -> Result<(u64, u64), LinkError> {
    use LinkError::*;
    let weak = sym.rank() == LinkRank::WeakUndefined;
    let abs = sym.value.wrapping_add_signed(r.addend);
    let pc = abs.wrapping_sub(p);
    let word = u32::MAX as u64;
    let signed = |v: u64| {
        i32::try_from(v as i64)
            .map(|_| (v, word))
            .map_err(|_| RelocOverflow)
    };
    if machine == EM_X86_64 {
        return match r.kind {
            1 => Ok((abs, !0)),
            2 | 4 => signed(pc),
            9 | 41 | 42 => signed(r.got_vma.wrapping_add_signed(r.addend).wrapping_sub(p)),
            10 if abs <= word => Ok((abs, word)),
            10 => Err(RelocOverflow),
            11 => signed(abs),
            24 => Ok((pc, !0)),
            _ => Err(UnsupportedReloc),
        };
    }
    let pc = if weak { r.addend as u64 } else { pc };
    match r.kind {
        257 => Ok((abs, !0)),
        258 if abs <= word || i32::try_from(abs as i64).is_ok() => Ok((abs, word)),
        258 => Err(RelocOverflow),
        260 => Ok((pc, !0)),
        261 => signed(pc),
        _ if p & 3 != 0 => Err(AlignmentFault),
        275 | 311 => {
            let target = if r.kind == 311 { r.got_vma } else { abs };
            let here = if weak && r.kind == 275 { 0 } else { p & !4095 };
            let pages = ((target & !4095).wrapping_sub(here) as i64) >> 12;
            if !(-(1 << 20)..1 << 20).contains(&pages) {
                return Err(RelocOverflow);
            }
            let imm = pages as u64;
            Ok((
                ((imm & 3) << 29) | (((imm >> 2) & 0x7ffff) << 5),
                0x60ff_ffe0,
            ))
        }
        282 | 283 if weak => Ok((0xd503_201f, word)),
        282 | 283 => {
            if pc & 3 != 0 {
                return Err(AlignmentFault);
            }
            if !(-(1 << 27)..1 << 27).contains(&(pc as i64)) {
                return Err(RelocOverflow);
            }
            Ok((pc >> 2, 0x03ff_ffff))
        }
        277 | 278 | 284..=286 | 299 | 312 => {
            let target = if r.kind == 312 { r.got_vma } else { abs };
            let scale = match r.kind {
                284 => 1,
                285 => 2,
                286 | 312 => 3,
                299 => 4,
                _ => 0,
            };
            if target & ((1 << scale) - 1) != 0 {
                return Err(AlignmentFault);
            }
            Ok((((target & 4095) >> scale) << 10, 0x003f_fc00))
        }
        _ => Err(UnsupportedReloc),
    }
}

/// Link normalized ELF64 descriptors without Vulkan. The same malformed
/// input and [`LinkDiagnostic`] contract applies to the GPU and CPU paths.
pub fn cpu_link_elf64_wave(input: &LinkInput<'_>) -> Result<LinkWave, String> {
    use LinkError::*;
    let start = Instant::now();
    input.validate()?;
    let mut output = vec![0u8; input.output_size as usize];
    let mut cursor = input.base_vma;
    let mut sections = Vec::with_capacity(input.sections.len());
    for s in input.sections {
        if s.live != 0 {
            cursor = cursor
                .checked_next_multiple_of(s.align as u64)
                .ok_or("ELF64 layout overflow")?;
        }
        let offset = cursor - input.base_vma;
        sections.push(SectionLayout {
            offset,
            vma: cursor,
        });
        if s.live == 0 {
            continue;
        }
        if offset + s.size as u64 > input.output_size as u64 {
            return Err("ELF64 output too small".into());
        }
        if s.input_offset != LINK_NONE {
            output[offset as usize..][..s.size as usize]
                .copy_from_slice(&input.payload[s.input_offset as usize..][..s.size as usize]);
        }
        cursor += s.size as u64;
    }
    let symbols = resolve(input, &sections);
    let mut status = None;
    let mut diagnose = |row, i: usize, error| {
        let next = LinkDiagnostic {
            index: i as u32,
            error,
            row,
        };
        status = Some(status.map_or(next, |d| next.min(d)));
    };
    for (i, s) in symbols.iter().enumerate() {
        match s.rank() {
            LinkRank::DuplicateError if input.symbols[i].rank == LinkRank::StrongDef => {
                diagnose(LinkRow::Symbol, i, DuplicateStrong)
            }
            LinkRank::Undefined if input.symbols[i].rank == LinkRank::Undefined => {
                diagnose(LinkRow::Symbol, i, UnresolvedSymbol)
            }
            _ => (),
        }
    }
    let mut occupied = vec![
        false;
        if input.relocs.is_empty() {
            0
        } else {
            output.len()
        }
    ];
    for (i, &r) in input.relocs.iter().enumerate() {
        if input.is_none(r.kind) || input.sections[r.section as usize].live == 0 {
            continue;
        }
        let Some(width) = input.width(r.kind) else {
            diagnose(LinkRow::Relocation, i, UnsupportedReloc);
            continue;
        };
        let section = sections[r.section as usize];
        let off = section.offset as usize + r.offset as usize;
        let span = &mut occupied[off..][..width as usize];
        if span.iter().any(|&used| used) {
            return Err("overlapping ELF64 RELA patches".into());
        }
        span.fill(true);
        let sym = symbols[r.symbol as usize];
        match sym.rank() {
            LinkRank::Bottom | LinkRank::Undefined | LinkRank::LazyArchiveMember => {
                diagnose(LinkRow::Relocation, i, UnresolvedSymbol);
                continue;
            }
            LinkRank::DuplicateError => continue,
            _ => (),
        }
        match patch(input.machine, r, sym, section.vma + r.offset as u64) {
            Ok((v, mask)) => {
                for j in 0..width as usize {
                    let byte = &mut output[off + j];
                    *byte = (*byte & !(mask >> (8 * j)) as u8) | ((v & mask) >> (8 * j)) as u8;
                }
            }
            Err(e) => diagnose(LinkRow::Relocation, i, e),
        }
    }
    let wall_time = start.elapsed();
    Ok(LinkWave {
        symbols: WaveBuffer::Host(symbols),
        sections: WaveBuffer::Host(sections),
        output: WaveBuffer::Host(output),
        status,
        report: LinkReport {
            backend: WaveBackend::Cpu,
            queue_submits: 0,
            gpu_dispatches: 0,
            used_bytes: (cursor - input.base_vma) as u32,
            compute_time: wall_time,
            wall_time,
        },
    })
}
