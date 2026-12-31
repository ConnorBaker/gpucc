//! Exclusive Prefix-Sum Layout via the Power-of-Two Affine Alignment Monoid (`AlignAffine`),
//! `.got` slot allocation (`G(GDAT(S + A))`), `PT_LOAD` / `PT_GNU_STACK` segment construction,
//! and symbol VMA assignment.

use std::collections::HashMap;

use crate::elf::*;
use crate::gc_icf::{
    is_gpu_payload_section, is_unwind_metadata_section, x86_64_rip_rel_bias, GcResult, IcfResult,
    MergedStringPool,
};
use crate::ingest::ColumnarStore;
use crate::reloc::reloc_needs_got_slot;
use crate::sym_resolve::{GlobalSymTable, SymResolution};

// ============================================================
// Power-of-Two Affine Alignment Monoid (`AlignAffine`)
// ============================================================
/// Canonical representation of any composition of power-of-two aligned section placements:
///
/// $$F(x) = \text{align\_up}(x + \text{bias},\ \text{align}) + \text{tail}$$
///
/// where `align` is a power of two (`>= 1`) and `0 <= bias < align`.
/// Fields are encapsulated and normalized by [`AlignAffine::new`] so `(align, bias, tail)`
/// uniquely determines $F : \mathbb{N} \to \mathbb{N}$ and left/right identity + associativity
/// hold strictly for every constructible `AlignAffine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AlignAffine {
    align: u64,
    bias: u64,
    tail: u64,
}

impl AlignAffine {
    /// Construct a normalized `AlignAffine`, normalizing `align` to a power of two (`>= 1`)
    /// and folding `bias / align` multiples into `tail` so `0 <= bias < align`.
    #[inline]
    pub const fn new(align: u64, bias: u64, tail: u64) -> Self {
        let a = normalize_pow2_align(align);
        let b = bias & (a - 1);
        let t = tail + (bias - b);
        Self {
            align: a,
            bias: b,
            tail: t,
        }
    }

    #[inline]
    pub const fn identity() -> Self {
        Self {
            align: 1,
            bias: 0,
            tail: 0,
        }
    }

    #[inline]
    pub const fn from_section(align: u64, size: u64) -> Self {
        Self::new(align, 0, size)
    }

    #[inline]
    pub const fn align(self) -> u64 {
        self.align
    }

    #[inline]
    pub const fn bias(self) -> u64 {
        self.bias
    }

    #[inline]
    pub const fn tail(self) -> u64 {
        self.tail
    }

    /// Evaluate $F(x) = \text{align\_up}(x + \text{bias}, \text{align}) + \text{tail}$.
    #[inline]
    pub const fn apply(self, x: u64) -> u64 {
        align_up(x + self.bias, self.align) + self.tail
    }

    /// Associative monoid operator `self ⊕ next`, representing `next.apply(self.apply(x))`.
    #[inline]
    pub const fn combine(self, next: Self) -> Self {
        if self.align >= next.align {
            Self {
                align: self.align,
                bias: self.bias,
                tail: align_up(self.tail + next.bias, next.align) + next.tail,
            }
        } else {
            let s = self.bias + align_up(self.tail + next.bias, self.align);
            let b = s & (next.align - 1);
            Self {
                align: next.align,
                bias: b,
                tail: (s - b) + next.tail,
            }
        }
    }
}

/// Parallel-ready Blelloch exclusive scan over `AlignAffine` elements.
/// Returns `(exclusive_prefixes, total_reduction)`.
pub fn exclusive_scan_align(items: &[AlignAffine]) -> (Vec<AlignAffine>, AlignAffine) {
    let n = items.len();
    if n == 0 {
        return (Vec::new(), AlignAffine::identity());
    }
    if n == 1 {
        return (vec![AlignAffine::identity()], items[0]);
    }

    const TILE: usize = 64;
    let n_tiles = n.div_ceil(TILE);
    let mut tile_totals = vec![AlignAffine::identity(); n_tiles];
    for (t, chunk) in items.chunks(TILE).enumerate() {
        let mut acc = AlignAffine::identity();
        for &m in chunk {
            acc = acc.combine(m);
        }
        tile_totals[t] = acc;
    }

    let mut tile_prefixes = vec![AlignAffine::identity(); n_tiles];
    let mut grand_total = AlignAffine::identity();
    for t in 0..n_tiles {
        tile_prefixes[t] = grand_total;
        grand_total = grand_total.combine(tile_totals[t]);
    }

    let mut prefixes = vec![AlignAffine::identity(); n];
    for (t, chunk) in items.chunks(TILE).enumerate() {
        let base = t * TILE;
        let mut acc = tile_prefixes[t];
        for (i, &m) in chunk.iter().enumerate() {
            prefixes[base + i] = acc;
            acc = acc.combine(m);
        }
    }

    (prefixes, grand_total)
}

// ============================================================
// Segment, GOT Key & Output Section Structures
// ============================================================
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SegmentKind {
    RxCode,
    RoData,
    RwData,
}

impl SegmentKind {
    pub const fn p_flags(self) -> u32 {
        match self {
            SegmentKind::RxCode => PF_R | PF_X,
            SegmentKind::RoData => PF_R,
            SegmentKind::RwData => PF_R | PF_W,
        }
    }
}

/// Key identifying a unique 8-byte `.got` entry holding `S + addend` (`GDAT(S + A)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum GotKey {
    Global {
        gsym_idx: u32,
        addend: i64,
    },
    LocalSym {
        obj_id: u32,
        sym_id: u32,
        addend: i64,
    },
}

/// Split a GOT relocation's `r_addend` into `(got_slot_target_addend, instruction_reloc_addend)`.
///
/// - On `EM_AARCH64` (`ADR_GOT_PAGE`, `LD64_GOT_LO12_NC`): `G(GDAT(S + A))` puts the entire
///   `r_addend` into the 8-byte GOT entry (`S + r_addend`), while the instruction addresses `G + 0`.
/// - On `EM_X86_64` (`GOTPCREL`, `GOTPCRELX`, `REX_GOTPCRELX`): `r_addend` carries `pc_bias`
///   (`-4` for `mov`, `-5`/`-6`/`-8` if trailing immediate) plus any target offset `r_addend - pc_bias`.
#[inline]
pub fn decompose_got_addend(
    arch: Arch,
    caller_is_exec: bool,
    caller_data: &[u8],
    r_offset: u64,
    r_type: u32,
    r_addend: i64,
) -> (i64, i64) {
    match arch {
        Arch::AArch64 => (r_addend, 0),
        Arch::X86_64 => match r_type {
            R_X86_64_GOTPCREL | R_X86_64_GOTPCRELX | R_X86_64_REX_GOTPCRELX => {
                let pc_bias = if caller_is_exec {
                    x86_64_rip_rel_bias(caller_data, r_offset)
                } else {
                    0
                };
                (r_addend - pc_bias, pc_bias)
            }
            _ => (r_addend, 0),
        },
    }
}

#[derive(Debug, Clone)]
pub enum ChunkPayload {
    InputSec(u32),
    MergedStrings,
    Got,
    BssSec(u32),
    CommonSym(u32), // index into `GlobalSymTable.entries`
}

#[derive(Debug, Clone)]
pub struct PlacedChunk {
    pub payload: ChunkPayload,
    pub out_sec_idx: usize,
    pub vma: u64,
    pub file_offset: u64,
    pub size: u64,
    pub align: u64,
    pub is_nobits: bool,
}

#[derive(Debug, Clone)]
pub struct OutputSection {
    pub name: String,
    pub sh_type: u32,
    pub sh_flags: u64,
    pub vma: u64,
    pub file_offset: u64,
    pub size: u64,
    pub addralign: u64,
    pub entsize: u64,
    pub seg_kind: SegmentKind,
}

#[derive(Debug, Clone)]
pub struct LoadSegment {
    pub kind: SegmentKind,
    pub p_flags: u32,
    pub file_offset: u64,
    pub vaddr: u64,
    pub filesz: u64,
    pub memsz: u64,
    pub align: u64,
}

#[derive(Debug)]
pub struct LinkLayout {
    pub arch: Arch,
    pub base_addr: u64,
    pub entry_vma: u64,
    pub phnum: u16,
    pub segments: Vec<LoadSegment>,
    pub output_sections: Vec<OutputSection>,
    pub placed_chunks: Vec<PlacedChunk>,
    /// VMA of every input section (including ICF-folded sections redirected to canonical VMA).
    pub sec_vma: Vec<u64>,
    /// ELF output section index (1-based; 0 = SHN_UNDEF) for every live/folded input section.
    pub sec_out_shndx: Vec<u16>,
    pub merged_str_vma: u64,
    pub merged_str_out_shndx: u16,
    pub got_vma: u64,
    pub got_out_shndx: u16,
    pub got_entries: Vec<GotKey>,
    pub got_map: HashMap<GotKey, u32>,
    /// Final resolved VMA for every `GlobalSymTable.entries` entry.
    pub global_sym_vma: Vec<u64>,
    pub global_sym_shndx: Vec<u16>,
    /// Final resolved VMA for every `InputSymbolTable` row in active objects.
    pub input_sym_vma: Vec<u64>,
    pub payload_file_end: u64,
}

// ============================================================
// Section Classification & Layout Construction
// ============================================================
fn classify_input_section(name: &str, sh_type: u32, sh_flags: u64) -> (SegmentKind, String, u32) {
    if sh_type == SHT_NOTE {
        let out_name = if name.is_empty() {
            ".note".to_string()
        } else {
            name.to_string()
        };
        return (SegmentKind::RoData, out_name, 2);
    }
    if (sh_flags & SHF_EXECINSTR) != 0 {
        if name == ".init" || name.starts_with(".init.") {
            (SegmentKind::RxCode, ".init".to_string(), 0)
        } else if name == ".fini" || name.starts_with(".fini.") {
            (SegmentKind::RxCode, ".fini".to_string(), 2)
        } else {
            (SegmentKind::RxCode, ".text".to_string(), 1)
        }
    } else if sh_type == SHT_PREINIT_ARRAY
        || name == ".preinit_array"
        || name.starts_with(".preinit_array.")
    {
        (SegmentKind::RwData, ".preinit_array".to_string(), 10)
    } else if sh_type == SHT_INIT_ARRAY
        || name == ".init_array"
        || name.starts_with(".init_array.")
        || name == ".ctors"
        || name.starts_with(".ctors.")
    {
        (SegmentKind::RwData, ".init_array".to_string(), 11)
    } else if sh_type == SHT_FINI_ARRAY
        || name == ".fini_array"
        || name.starts_with(".fini_array.")
        || name == ".dtors"
        || name.starts_with(".dtors.")
    {
        (SegmentKind::RwData, ".fini_array".to_string(), 12)
    } else if name == ".nvFatBinSegment" || name.starts_with(".nvFatBinSegment.") {
        // NVCC marks `.nvFatBinSegment` `SHF_ALLOC | SHF_WRITE | SHF_GNU_RETAIN` so its 64-bit
        // fatbin wrapper pointer relocation resides in `RW-` without `DT_TEXTREL`, while keeping
        // the exact `.nvFatBinSegment` output section name!
        let seg = if (sh_flags & SHF_WRITE) != 0 {
            SegmentKind::RwData
        } else {
            SegmentKind::RoData
        };
        (seg, ".nvFatBinSegment".to_string(), 12)
    } else if name == "__nv_module_id" || name.starts_with("__nv_module_id.") {
        let seg = if (sh_flags & SHF_WRITE) != 0 {
            SegmentKind::RwData
        } else {
            SegmentKind::RoData
        };
        (seg, "__nv_module_id".to_string(), 12)
    } else if (sh_flags & SHF_WRITE) != 0 {
        if sh_type == SHT_NOBITS {
            (SegmentKind::RwData, ".bss".to_string(), 15)
        } else {
            (SegmentKind::RwData, ".data".to_string(), 13)
        }
    } else if name == ".nv_fatbin" || name.starts_with(".nv_fatbin.") {
        (SegmentKind::RoData, ".nv_fatbin".to_string(), 6)
    } else if name == "__nv_relfatbin" {
        (SegmentKind::RoData, "__nv_relfatbin".to_string(), 8)
    } else if name == ".gpu_ptx" || name.starts_with(".gpu_ptx.") {
        (SegmentKind::RoData, ".gpu_ptx".to_string(), 9)
    } else if is_gpu_payload_section(name) {
        (SegmentKind::RoData, ".gpu_fatbin".to_string(), 9)
    } else if is_unwind_metadata_section(name, sh_type) {
        (SegmentKind::RoData, ".eh_frame".to_string(), 5)
    } else {
        (SegmentKind::RoData, ".rodata".to_string(), 4)
    }
}

struct PendingChunk {
    seg_kind: SegmentKind,
    order_rank: u32,
    out_sec_name: String,
    sh_type: u32,
    sh_flags: u64,
    entsize: u64,
    align: u64,
    size: u64,
    is_nobits: bool,
    sort_key: (u32, u32),
    payload: ChunkPayload,
}

pub fn build_layout(
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    gc: &GcResult,
    merged_strings: &MergedStringPool,
    icf: &IcfResult,
    base_addr: u64,
    entry_symbol: &str,
) -> Result<LinkLayout, LinkError> {
    let arch = store.arch.ok_or(LinkError::NoInputs)?;

    // Reject unsupported `SHF_TLS` sections explicitly rather than misplacing them into `.data`/`.bss`.
    for sec_id in 0..store.secs.len() {
        let obj_id = store.secs.obj_id[sec_id] as usize;
        if !store.objs.active[obj_id] || store.secs.discarded[sec_id] {
            continue;
        }
        if (store.secs.sh_flags[sec_id] & SHF_TLS) != 0 {
            return Err(LinkError::UnsupportedTls {
                object: store.objs.name[obj_id].clone(),
                section: store.secs.name[sec_id].clone(),
            });
        }
    }

    // 1. Discover GOT-referencing relocations (`GDAT(S + A)`) across all surviving canonical sections
    //    AND verify no live section references an unresolved strong undefined symbol!
    let mut got_entries: Vec<GotKey> = Vec::new();
    let mut got_map: HashMap<GotKey, u32> = HashMap::new();

    for (sec_id, &is_live) in gc.live_secs.iter().enumerate() {
        if !is_live
            || merged_strings.is_merged_sec[sec_id]
            || icf.canonical_sec[sec_id] != sec_id as u32
        {
            continue;
        }
        let caller_bytes = &store.secs.data[sec_id];
        let caller_is_exec = (store.secs.sh_flags[sec_id] & SHF_EXECINSTR) != 0;
        let is_eh_frame =
            is_unwind_metadata_section(&store.secs.name[sec_id], store.secs.sh_type[sec_id]);
        let (r_start, r_end) = store.secs.reloc_range[sec_id];

        for rel_id in r_start..r_end {
            let ri = rel_id as usize;
            let r_offset = store.relocs.r_offset[ri];
            let r_type = store.relocs.r_type[ri];
            let r_addend = store.relocs.r_addend[ri];
            let sym_id = store.relocs.sym_id[ri] as usize;
            let bind = store.syms.st_bind[sym_id];

            if store.syms.st_type[sym_id] == STT_TLS {
                let obj_id = store.secs.obj_id[sec_id] as usize;
                return Err(LinkError::UnsupportedTls {
                    object: store.objs.name[obj_id].clone(),
                    section: store.secs.name[sec_id].clone(),
                });
            }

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

            let (got_target_addend, _) = decompose_got_addend(
                arch,
                caller_is_exec,
                caller_bytes,
                r_offset,
                r_type,
                r_addend,
            );

            let got_key = if bind == STB_LOCAL {
                GotKey::LocalSym {
                    obj_id: store.syms.obj_id[sym_id],
                    sym_id: sym_id as u32,
                    addend: got_target_addend,
                }
            } else {
                let sname = store.syms.name[sym_id].as_str();
                if let Some(&g_idx) = global_syms.by_name.get(sname) {
                    if let SymResolution::Undefined { ref_obj }
                    | SymResolution::LazyArchiveMember {
                        demanded_by: Some(ref_obj),
                        ..
                    } = global_syms.entries[g_idx].resolution
                    {
                        if !is_linker_defined_symbol(sname) {
                            return Err(LinkError::UndefinedSymbol {
                                symbol: sname.to_string(),
                                referenced_by: store.objs.name[ref_obj as usize].clone(),
                            });
                        }
                    }
                    GotKey::Global {
                        gsym_idx: g_idx as u32,
                        addend: got_target_addend,
                    }
                } else {
                    continue;
                }
            };

            if reloc_needs_got_slot(arch, r_type) && !got_map.contains_key(&got_key) {
                let idx = got_entries.len() as u32;
                got_entries.push(got_key);
                got_map.insert(got_key, idx);
            }
        }
    }

    // Verify entry point symbol is defined (unless empty).
    if !entry_symbol.is_empty() {
        match global_syms.by_name.get(entry_symbol) {
            Some(&idx) => match global_syms.entries[idx].resolution {
                SymResolution::StrongDef(_)
                | SymResolution::WeakDef(_)
                | SymResolution::CommonDef { .. } => {}
                _ => {
                    let ref_name = store
                        .objs
                        .name
                        .first()
                        .cloned()
                        .unwrap_or_else(|| "<entry>".to_string());
                    return Err(LinkError::UndefinedSymbol {
                        symbol: entry_symbol.to_string(),
                        referenced_by: ref_name,
                    });
                }
            },
            None => {
                return Err(LinkError::UndefinedSymbol {
                    symbol: entry_symbol.to_string(),
                    referenced_by: "<command-line -e>".to_string(),
                });
            }
        }
    }

    // 2. Collect all surviving canonical chunks to lay out.
    let mut pending: Vec<PendingChunk> = Vec::new();
    for (sec_id, &is_live) in gc.live_secs.iter().enumerate() {
        if !is_live
            || merged_strings.is_merged_sec[sec_id]
            || icf.canonical_sec[sec_id] != sec_id as u32
        {
            continue;
        }
        let name = store.secs.name[sec_id].as_str();
        let sh_type = store.secs.sh_type[sec_id];
        let sh_flags = store.secs.sh_flags[sec_id];
        let size = store.secs.sh_size[sec_id];
        let (seg_kind, out_name, rank) = classify_input_section(name, sh_type, sh_flags);
        let is_nobits = sh_type == SHT_NOBITS;
        let norm_flags = match seg_kind {
            SegmentKind::RxCode => SHF_ALLOC | SHF_EXECINSTR,
            SegmentKind::RoData => SHF_ALLOC,
            SegmentKind::RwData => SHF_ALLOC | SHF_WRITE,
        };
        let norm_type = if is_nobits {
            SHT_NOBITS
        } else if matches!(
            sh_type,
            SHT_NOTE | SHT_INIT_ARRAY | SHT_FINI_ARRAY | SHT_PREINIT_ARRAY
        ) {
            sh_type
        } else {
            SHT_PROGBITS
        };

        pending.push(PendingChunk {
            seg_kind,
            order_rank: rank,
            out_sec_name: out_name,
            sh_type: norm_type,
            sh_flags: norm_flags,
            entsize: 0,
            align: icf.effective_align[sec_id].max(1),
            size,
            is_nobits,
            sort_key: (store.secs.obj_id[sec_id], store.secs.orig_shndx[sec_id]),
            payload: if is_nobits {
                ChunkPayload::BssSec(sec_id as u32)
            } else {
                ChunkPayload::InputSec(sec_id as u32)
            },
        });
    }

    if !merged_strings.data.is_empty() {
        // Place `.rodata.str` at `order_rank = 3` (near start of `RoData` segment) so 4 KiB
        // page alignment for non-page-straddling string records incurs minimal padding!
        pending.push(PendingChunk {
            seg_kind: SegmentKind::RoData,
            order_rank: 3,
            out_sec_name: ".rodata.str".to_string(),
            sh_type: SHT_PROGBITS,
            sh_flags: SHF_ALLOC | SHF_MERGE | SHF_STRINGS,
            entsize: 1,
            align: normalize_pow2_align(merged_strings.align),
            size: merged_strings.data.len() as u64,
            is_nobits: false,
            sort_key: (0, 0),
            payload: ChunkPayload::MergedStrings,
        });
    }

    if !got_entries.is_empty() {
        pending.push(PendingChunk {
            seg_kind: SegmentKind::RwData,
            order_rank: 14,
            out_sec_name: ".got".to_string(),
            sh_type: SHT_PROGBITS,
            sh_flags: SHF_ALLOC | SHF_WRITE,
            entsize: 8,
            align: 8,
            size: (got_entries.len() as u64) * 8,
            is_nobits: false,
            sort_key: (0, 0),
            payload: ChunkPayload::Got,
        });
    }

    for (g_idx, entry) in global_syms.entries.iter().enumerate() {
        if !gc.live_commons[g_idx] {
            continue;
        }
        if let SymResolution::CommonDef {
            max_size,
            max_align,
            min_obj,
        } = entry.resolution
        {
            if max_size > 0 {
                pending.push(PendingChunk {
                    seg_kind: SegmentKind::RwData,
                    order_rank: 16,
                    out_sec_name: ".bss".to_string(),
                    sh_type: SHT_NOBITS,
                    sh_flags: SHF_ALLOC | SHF_WRITE,
                    entsize: 0,
                    align: normalize_pow2_align(max_align),
                    size: max_size,
                    is_nobits: true,
                    sort_key: (min_obj, g_idx as u32),
                    payload: ChunkPayload::CommonSym(g_idx as u32),
                });
            }
        }
    }

    // Sort deterministically by `(seg_kind, is_nobits, order_rank, out_sec_name, sort_key)`.
    pending.sort_unstable_by(|a, b| {
        (a.seg_kind, a.is_nobits, a.order_rank)
            .cmp(&(b.seg_kind, b.is_nobits, b.order_rank))
            .then_with(|| a.out_sec_name.cmp(&b.out_sec_name))
            .then_with(|| a.sort_key.cmp(&b.sort_key))
    });

    // Pre-compute each coalesced `OutputSection`'s maximum `sh_addralign` and promote its
    // FIRST chunk's alignment so `sh_addr % sh_addralign == 0` ALWAYS holds!
    let mut max_out_align: HashMap<(SegmentKind, String), u64> = HashMap::new();
    for c in &pending {
        let entry = max_out_align
            .entry((c.seg_kind, c.out_sec_name.clone()))
            .or_insert(1);
        *entry = (*entry).max(c.align);
    }
    let mut seen_out_sec: HashMap<(SegmentKind, String), bool> = HashMap::new();
    for c in &mut pending {
        let key = (c.seg_kind, c.out_sec_name.clone());
        if !seen_out_sec.contains_key(&key) {
            seen_out_sec.insert(key.clone(), true);
            c.align = max_out_align[&key];
        }
    }

    let has_ro = pending
        .iter()
        .any(|c| c.seg_kind == SegmentKind::RoData && c.size > 0);
    let has_rw = pending
        .iter()
        .any(|c| c.seg_kind == SegmentKind::RwData && c.size > 0);

    let num_pt_load = 1 + usize::from(has_ro) + usize::from(has_rw);
    let phnum = (num_pt_load + 1) as u16;
    let headers_size = (ELF64_EHDR_SIZE + (phnum as usize) * ELF64_PHDR_SIZE) as u64;

    // 3. Lay out each `PT_LOAD` segment using `exclusive_scan_align` (`AlignAffine` monoid)!
    let mut segments: Vec<LoadSegment> = Vec::with_capacity(num_pt_load);
    let mut output_sections: Vec<OutputSection> = Vec::new();
    let mut placed_chunks: Vec<PlacedChunk> = Vec::with_capacity(pending.len());

    let mut cur_file_end: u64 = headers_size;
    let mut cur_vma_end: u64 = base_addr + headers_size;

    for &seg_kind in &[SegmentKind::RxCode, SegmentKind::RoData, SegmentKind::RwData] {
        let seg_items: Vec<&PendingChunk> = pending
            .iter()
            .filter(|c| c.seg_kind == seg_kind)
            .collect();
        let has_nonzero = seg_items.iter().any(|c| c.size > 0);
        if seg_kind != SegmentKind::RxCode && !has_nonzero {
            continue;
        }

        let (seg_file_start, seg_vma_start, scan_vma_start) = if seg_kind == SegmentKind::RxCode {
            (0u64, base_addr, base_addr + headers_size)
        } else {
            let f_off = align_up(cur_file_end, arch.file_page_align());
            let max_page = arch.max_page_align();
            let v_page = align_up(cur_vma_end, max_page);
            let v_start = v_page + (f_off & (max_page - 1));
            (f_off, v_start, v_start)
        };

        let file_backed_count = seg_items.iter().take_while(|c| !c.is_nobits).count();
        let affines: Vec<AlignAffine> = seg_items
            .iter()
            .map(|c| AlignAffine::from_section(c.align, c.size))
            .collect();
        let (prefixes, total_affine) = exclusive_scan_align(&affines);

        let mut seg_file_end = if seg_kind == SegmentKind::RxCode {
            headers_size
        } else {
            seg_file_start
        };

        for (idx, chunk) in seg_items.iter().enumerate() {
            let prev_end_vma = prefixes[idx].apply(scan_vma_start);
            let chunk_vma = align_up(prev_end_vma, chunk.align);
            let chunk_file_off = seg_file_start + (chunk_vma - seg_vma_start);

            if !chunk.is_nobits {
                seg_file_end = chunk_file_off + chunk.size;
            }

            let out_sec_idx = if let Some(pos) = output_sections
                .iter()
                .position(|os| os.seg_kind == seg_kind && os.name == chunk.out_sec_name)
            {
                let os = &mut output_sections[pos];
                os.addralign = os.addralign.max(chunk.align);
                let new_end = chunk_vma + chunk.size;
                os.size = new_end.saturating_sub(os.vma);
                pos
            } else {
                let pos = output_sections.len();
                output_sections.push(OutputSection {
                    name: chunk.out_sec_name.clone(),
                    sh_type: chunk.sh_type,
                    sh_flags: chunk.sh_flags,
                    vma: chunk_vma,
                    file_offset: if chunk.is_nobits {
                        seg_file_end
                    } else {
                        chunk_file_off
                    },
                    size: chunk.size,
                    addralign: chunk.align,
                    entsize: chunk.entsize,
                    seg_kind,
                });
                pos
            };

            placed_chunks.push(PlacedChunk {
                payload: chunk.payload.clone(),
                out_sec_idx,
                vma: chunk_vma,
                file_offset: if chunk.is_nobits {
                    seg_file_end
                } else {
                    chunk_file_off
                },
                size: chunk.size,
                align: chunk.align,
                is_nobits: chunk.is_nobits,
            });
        }

        let seg_vma_end = if seg_items.is_empty() {
            scan_vma_start
        } else {
            total_affine.apply(scan_vma_start)
        };
        if file_backed_count == 0 && seg_kind != SegmentKind::RxCode {
            seg_file_end = seg_file_start;
        }

        let filesz = seg_file_end - seg_file_start;
        let memsz = seg_vma_end - seg_vma_start;
        cur_file_end = seg_file_end;
        cur_vma_end = seg_vma_end;

        segments.push(LoadSegment {
            kind: seg_kind,
            p_flags: seg_kind.p_flags(),
            file_offset: seg_file_start,
            vaddr: seg_vma_start,
            filesz,
            memsz,
            align: arch.max_page_align(),
        });
    }

    // 4. Populate VMA lookup tables for sections, merged string pool, `.got`, and `CommonDef`s.
    let n_secs = store.secs.len();
    let mut sec_vma = vec![0u64; n_secs];
    let mut sec_out_shndx = vec![0u16; n_secs];
    let mut merged_str_vma = 0u64;
    let mut merged_str_out_shndx = 0u16;
    let mut got_vma = 0u64;
    let mut got_out_shndx = 0u16;
    let mut common_vma: HashMap<u32, (u64, u16)> = HashMap::new();

    for pc in &placed_chunks {
        let elf_shndx = (pc.out_sec_idx + 1) as u16;
        match pc.payload {
            ChunkPayload::InputSec(sid) | ChunkPayload::BssSec(sid) => {
                sec_vma[sid as usize] = pc.vma;
                sec_out_shndx[sid as usize] = elf_shndx;
            }
            ChunkPayload::MergedStrings => {
                merged_str_vma = pc.vma;
                merged_str_out_shndx = elf_shndx;
            }
            ChunkPayload::Got => {
                got_vma = pc.vma;
                got_out_shndx = elf_shndx;
            }
            ChunkPayload::CommonSym(g_idx) => {
                common_vma.insert(g_idx, (pc.vma, elf_shndx));
            }
        }
    }

    for sec_id in 0..n_secs {
        if !gc.live_secs[sec_id] {
            continue;
        }
        if merged_strings.is_merged_sec[sec_id] {
            sec_vma[sec_id] = merged_str_vma;
            sec_out_shndx[sec_id] = merged_str_out_shndx;
        } else {
            let canon = icf.canonical_sec[sec_id] as usize;
            if canon != sec_id {
                sec_vma[sec_id] = sec_vma[canon];
                sec_out_shndx[sec_id] = sec_out_shndx[canon];
            }
        }
    }

    let find_sec_bounds = |target_name: &str| -> Option<(u64, u64, u16)> {
        output_sections
            .iter()
            .enumerate()
            .find(|(_, os)| os.name == target_name)
            .map(|(i, os)| (os.vma, os.vma + os.size, (i + 1) as u16))
    };

    let rw_file_end_vma = segments
        .iter()
        .find(|s| s.kind == SegmentKind::RwData)
        .map(|s| s.vaddr + s.filesz)
        .unwrap_or(cur_vma_end);
    let bss_bounds = find_sec_bounds(".bss");
    let init_arr_bounds = find_sec_bounds(".init_array");
    let fini_arr_bounds = find_sec_bounds(".fini_array");
    let fatbin_bounds = find_sec_bounds(".nv_fatbin");

    // 5. Assign final VMAs for all global symbols.
    let n_gsyms = global_syms.entries.len();
    let mut global_sym_vma = vec![0u64; n_gsyms];
    let mut global_sym_shndx = vec![SHN_UNDEF; n_gsyms];

    for (g_idx, entry) in global_syms.entries.iter().enumerate() {
        match entry.resolution {
            SymResolution::StrongDef(def) | SymResolution::WeakDef(def) => {
                if let Some(sid) = def.sec_id {
                    let si = sid as usize;
                    if merged_strings.is_merged_sec[si] {
                        let poff = merged_strings.lookup_sec_offset(sid, def.value);
                        global_sym_vma[g_idx] = merged_str_vma + poff;
                        global_sym_shndx[g_idx] = merged_str_out_shndx;
                    } else if gc.live_secs[si] {
                        global_sym_vma[g_idx] = sec_vma[si] + def.value;
                        global_sym_shndx[g_idx] = sec_out_shndx[si];
                    }
                } else {
                    global_sym_vma[g_idx] = def.value;
                    global_sym_shndx[g_idx] = SHN_ABS;
                }
            }
            SymResolution::CommonDef { .. } => {
                if let Some(&(vma, shndx)) = common_vma.get(&(g_idx as u32)) {
                    global_sym_vma[g_idx] = vma;
                    global_sym_shndx[g_idx] = shndx;
                }
            }
            _ => {
                if let Some(synth_vma) = resolve_linker_defined_symbol(
                    &entry.name,
                    got_vma,
                    rw_file_end_vma,
                    cur_vma_end,
                    bss_bounds,
                    init_arr_bounds,
                    fini_arr_bounds,
                    fatbin_bounds,
                ) {
                    global_sym_vma[g_idx] = synth_vma;
                    global_sym_shndx[g_idx] = SHN_ABS;
                } else {
                    global_sym_vma[g_idx] = 0;
                    global_sym_shndx[g_idx] = SHN_UNDEF;
                }
            }
        }
    }

    // 6. Precompute final VMA for every `InputSymbolTable` entry across active objects.
    let n_isyms = store.syms.len();
    let mut input_sym_vma = vec![0u64; n_isyms];
    for obj_id in 0..store.objs.len() {
        if !store.objs.active[obj_id] {
            continue;
        }
        let (s_start, s_end) = store.objs.sym_range[obj_id];
        for sym_id in s_start..s_end {
            let si = sym_id as usize;
            if store.syms.st_bind[si] == STB_LOCAL {
                if let Some(sid) = store.syms.sec_id[si] {
                    let seci = sid as usize;
                    if merged_strings.is_merged_sec[seci] {
                        let poff = if store.syms.st_type[si] == STT_SECTION {
                            0
                        } else {
                            merged_strings.lookup_sec_offset(sid, store.syms.st_value[si])
                        };
                        input_sym_vma[si] = merged_str_vma + poff;
                    } else if gc.live_secs[seci] {
                        input_sym_vma[si] = sec_vma[seci] + store.syms.st_value[si];
                    }
                } else if store.syms.st_shndx[si] == SHN_ABS {
                    input_sym_vma[si] = store.syms.st_value[si];
                }
            } else {
                let sname = store.syms.name[si].as_str();
                if let Some(&g_idx) = global_syms.by_name.get(sname) {
                    input_sym_vma[si] = global_sym_vma[g_idx];
                }
            }
        }
    }

    let entry_vma = if entry_symbol.is_empty() {
        output_sections
            .iter()
            .find(|os| os.name == ".text")
            .map(|os| os.vma)
            .unwrap_or(base_addr + headers_size)
    } else {
        let g_idx = global_syms.by_name[entry_symbol];
        global_sym_vma[g_idx]
    };

    Ok(LinkLayout {
        arch,
        base_addr,
        entry_vma,
        phnum,
        segments,
        output_sections,
        placed_chunks,
        sec_vma,
        sec_out_shndx,
        merged_str_vma,
        merged_str_out_shndx,
        got_vma,
        got_out_shndx,
        got_entries,
        got_map,
        global_sym_vma,
        global_sym_shndx,
        input_sym_vma,
        payload_file_end: cur_file_end,
    })
}

fn is_linker_defined_symbol(name: &str) -> bool {
    matches!(
        name,
        "_GLOBAL_OFFSET_TABLE_"
            | "__bss_start"
            | "_edata"
            | "_end"
            | "end"
            | "__init_array_start"
            | "__init_array_end"
            | "__fini_array_start"
            | "__fini_array_end"
            | "__nv_fatbin_start"
            | "__nv_fatbin_end"
    )
}

#[allow(clippy::too_many_arguments)]
fn resolve_linker_defined_symbol(
    name: &str,
    got_vma: u64,
    rw_file_end_vma: u64,
    end_vma: u64,
    bss: Option<(u64, u64, u16)>,
    init_arr: Option<(u64, u64, u16)>,
    fini_arr: Option<(u64, u64, u16)>,
    fatbin: Option<(u64, u64, u16)>,
) -> Option<u64> {
    match name {
        "_GLOBAL_OFFSET_TABLE_" => Some(got_vma),
        "__bss_start" => Some(bss.map(|b| b.0).unwrap_or(rw_file_end_vma)),
        "_edata" => Some(rw_file_end_vma),
        "_end" | "end" => Some(bss.map(|b| b.1).unwrap_or(end_vma)),
        "__init_array_start" => Some(init_arr.map(|b| b.0).unwrap_or(rw_file_end_vma)),
        "__init_array_end" => Some(init_arr.map(|b| b.1).unwrap_or(rw_file_end_vma)),
        "__fini_array_start" => Some(fini_arr.map(|b| b.0).unwrap_or(rw_file_end_vma)),
        "__fini_array_end" => Some(fini_arr.map(|b| b.1).unwrap_or(rw_file_end_vma)),
        "__nv_fatbin_start" => Some(fatbin.map(|b| b.0).unwrap_or(0)),
        "__nv_fatbin_end" => Some(fatbin.map(|b| b.1).unwrap_or(0)),
        _ => None,
    }
}
