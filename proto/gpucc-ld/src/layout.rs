//! Exclusive Prefix-Sum Layout via the Power-of-Two Affine Alignment Monoid (`AlignAffine`),
//! Dynamic ELF64 Synthesis (`.interp`, `.gnu.hash`, `.dynsym`, `.dynstr`, `.rela.dyn`, `.rela.plt`,
//! `.plt`, `.dynamic`, `.got`, `.got.plt`, `PT_PHDR`, `PT_INTERP`, `PT_DYNAMIC`, `PT_GNU_RELRO`),
//! ELF Thread-Local Storage (`PT_TLS`: `.tdata` + `.tbss`), Post-`.bss` `.nv_fatbin` High-VMA Segment,
//! and Prefix-Scanned AArch64 `> 128 MiB` Range-Extension Veneers.

use std::collections::HashMap;

use crate::dynlink::{
    build_gnu_hash_section, plt_slot_vma, plt_total_size, BuiltGnuHash,
};
use crate::elf::*;
use crate::gc_icf::{
    is_gpu_payload_section, is_unwind_metadata_section, x86_64_rip_rel_bias, GcResult, IcfResult,
    MergedStringPool,
};
use crate::ingest::ColumnarStore;
use crate::reloc::{
    reloc_is_any_tls, reloc_is_plt_branch, reloc_is_tls_got_ie, reloc_needs_got_slot,
};
use crate::sym_resolve::{GlobalSymTable, SymResolution};

// ============================================================
// Power-of-Two Affine Alignment Monoid (`AlignAffine`)
// ============================================================
/// Canonical representation of any composition of power-of-two aligned section placements:
///
/// $$F(x) = \text{align\_up}(x + \text{bias},\ \text{align}) + \text{tail}$$
///
/// where `align` is a power of two (`>= 1`) and `0 <= bias < align`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AlignAffine {
    align: u64,
    bias: u64,
    tail: u64,
}

impl AlignAffine {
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

    #[inline]
    pub const fn apply(self, x: u64) -> u64 {
        align_up(x + self.bias, self.align) + self.tail
    }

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
// Layout Configuration, Segment Kinds, GOT/PLT/Dynamic & Veneer Descriptors
// ============================================================
#[derive(Debug, Clone)]
pub struct LayoutOptions {
    pub output_kind: OutputKind,
    pub base_addr: u64,
    pub entry_symbol: String,
    pub soname: Option<String>,
    pub rpaths: Vec<String>,
    pub dynamic_linker: Option<String>,
    pub veneer_range_bytes: u64,
    pub fatbin_after_bss: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SegmentKind {
    /// Dynamic outputs (`DynamicExec`, `PieExec`, `SharedLib`): `PF_R` `PT_LOAD[0]` at file offset 0.
    RoHeaderData,
    /// `PF_R | PF_X` executable code (`PT_LOAD[0]` in `StaticExec`, `PT_LOAD[1]` in dynamic outputs).
    RxCode,
    /// `PF_R` read-only data in `StaticExec`.
    RoData,
    /// `PF_R | PF_W` writable data (with RELRO prefix + 4 KiB page split in dynamic outputs).
    RwData,
    /// `PF_R` trailing high-VMA post-`.bss` segment for `.nv_fatbin` & `__nv_relfatbin`!
    RoFatbin,
}

impl SegmentKind {
    pub const fn p_flags(self) -> u32 {
        match self {
            SegmentKind::RxCode => PF_R | PF_X,
            SegmentKind::RoHeaderData | SegmentKind::RoData | SegmentKind::RoFatbin => PF_R,
            SegmentKind::RwData => PF_R | PF_W,
        }
    }
}

/// Key identifying a unique 8-byte `.got` entry (`GDAT(S + A)` or `GOTTPREL(S + A)`).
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
    TlsGotTpRelGlobal {
        gsym_idx: u32,
        addend: i64,
    },
    TlsGotTpRelLocal {
        obj_id: u32,
        sym_id: u32,
        addend: i64,
    },
}

/// Split a GOT / Initial-Exec TLS GOT relocation's `r_addend` into
/// `(got_slot_target_addend, instruction_reloc_addend)`.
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
            R_X86_64_GOTPCREL
            | R_X86_64_GOTPCRELX
            | R_X86_64_REX_GOTPCRELX
            | R_X86_64_GOTTPOFF => {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum VeneerTarget {
    Plt(u32),
    GlobalSym { gsym_idx: u32, addend: i64 },
    LocalSym { sym_id: u32, addend: i64 },
}

#[derive(Debug, Clone)]
pub enum DynRelaPlan {
    RelativeAtSec {
        place_sec_id: u32,
        place_offset: u64,
        sym_id: u32,
        r_type: u32,
        addend: i64,
    },
    RelativeGotSlot {
        slot_idx: u32,
    },
    GlobDatGotSlot {
        slot_idx: u32,
        dynsym_idx: u32,
        addend: i64,
    },
    Abs64AtSec {
        place_sec_id: u32,
        place_offset: u64,
        dynsym_idx: u32,
        addend: i64,
    },
    TlsTpRelGotSlot {
        slot_idx: u32,
        dynsym_idx: u32,
        local_sym_id: Option<u32>,
        local_gsym_idx: Option<u32>,
        addend: i64,
    },
}

#[derive(Debug, Clone)]
pub struct DynSymEntryPlan {
    pub gsym_idx: u32,
    pub st_name: u32,
    pub st_bind: u8,
    pub st_type: u8,
    pub st_other: u8,
    pub is_defined: bool,
    pub st_size: u64,
}

#[derive(Debug, Clone)]
pub enum DynTagKind {
    Const(u64, u64),
    GNUHashVma,
    StrTabVma,
    SymTabVma,
    InitVma(u32),
    FiniVma(u32),
    InitArrayVma,
    InitArraySz,
    FiniArrayVma,
    FiniArraySz,
    PltGotVma,
    PltRelSz,
    JmpRelVma,
    RelaVma,
    RelaSz,
}

#[derive(Debug, Clone, Default)]
pub struct DynamicLinkPlan {
    pub interp_bytes: Vec<u8>,
    pub dynstr_bytes: Vec<u8>,
    pub dynsym_entries: Vec<DynSymEntryPlan>, // excludes [0] STN_UNDEF (so index in `.dynsym` is `1 + idx`)
    pub gsym_to_dynsym: HashMap<u32, u32>,
    pub gnu_hash: Option<BuiltGnuHash>,
    pub plt_gsyms: Vec<u32>,
    pub gsym_to_plt: HashMap<u32, u32>,
    pub rela_dyn_plans: Vec<DynRelaPlan>,
    pub relacount: usize,
    pub dyn_tags: Vec<DynTagKind>,
    pub needed_sonames: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct TlsSegmentPlan {
    pub file_offset: u64,
    pub vaddr: u64,
    pub filesz: u64,
    pub memsz: u64,
    pub align: u64,
}

#[derive(Debug, Clone)]
pub struct RelroSegmentPlan {
    pub file_offset: u64,
    pub vaddr: u64,
    pub filesz: u64,
    pub memsz: u64,
}

#[derive(Debug, Clone)]
pub enum ChunkPayload {
    Interp,
    GnuHash,
    DynSym,
    DynStr,
    RelaDyn,
    RelaPlt,
    Plt,
    Dynamic,
    Got,
    GotPlt,
    TDataSec(u32),
    InputSec(u32),
    VeneerIsland {
        caller_sec_id: u32,
        stubs: Vec<VeneerTarget>,
    },
    MergedStrings,
    BssSec(u32),
    CommonSym(u32),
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
    pub output_kind: OutputKind,
    pub base_addr: u64,
    pub entry_vma: u64,
    pub phnum: u16,
    pub segments: Vec<LoadSegment>,
    pub tls_segment: Option<TlsSegmentPlan>,
    pub relro_segment: Option<RelroSegmentPlan>,
    pub interp_bounds: Option<(u64, u64, u64)>, // (file_off, vma, size)
    pub dynamic_bounds: Option<(u64, u64, u64)>,
    pub output_sections: Vec<OutputSection>,
    pub placed_chunks: Vec<PlacedChunk>,
    pub sec_vma: Vec<u64>,
    pub sec_out_shndx: Vec<u16>,
    pub sec_tls_offset: Vec<u64>,
    pub merged_str_vma: u64,
    pub merged_str_out_shndx: u16,
    pub got_vma: u64,
    pub got_out_shndx: u16,
    pub got_plt_vma: u64,
    pub got_plt_out_shndx: u16,
    pub plt_vma: u64,
    pub plt_out_shndx: u16,
    pub dynamic_vma: u64,
    pub gnu_hash_vma: u64,
    pub dynsym_vma: u64,
    pub dynsym_out_shndx: u16,
    pub dynstr_vma: u64,
    pub dynstr_out_shndx: u16,
    pub rela_dyn_vma: u64,
    pub rela_plt_vma: u64,
    pub got_entries: Vec<GotKey>,
    pub got_map: HashMap<GotKey, u32>,
    pub dyn_plan: DynamicLinkPlan,
    pub reloc_veneer_vma: HashMap<u32, u64>,
    pub veneers_inserted: usize,
    pub global_sym_vma: Vec<u64>,
    pub global_sym_shndx: Vec<u16>,
    pub global_sym_tls_offset: Vec<Option<u64>>,
    pub input_sym_vma: Vec<u64>,
    pub input_sym_tls_offset: Vec<Option<u64>>,
    pub payload_file_end: u64,
}

// ============================================================
// String Pool Helper for `.dynstr`
// ============================================================
struct DynStrTable {
    bytes: Vec<u8>,
    interned: HashMap<String, u32>,
}

impl DynStrTable {
    fn new() -> Self {
        Self {
            bytes: vec![0],
            interned: HashMap::new(),
        }
    }

    fn intern(&mut self, s: &str) -> u32 {
        if s.is_empty() {
            return 0;
        }
        if let Some(&off) = self.interned.get(s) {
            return off;
        }
        let off = self.bytes.len() as u32;
        self.bytes.extend_from_slice(s.as_bytes());
        self.bytes.push(0);
        self.interned.insert(s.to_string(), off);
        off
    }
}

// ============================================================
// Section Classification & Layout Construction
// ============================================================
fn is_fatbin_high_section(name: &str) -> bool {
    name == ".nv_fatbin" || name.starts_with(".nv_fatbin.") || name == "__nv_relfatbin"
}

fn classify_input_section(
    name: &str,
    sh_type: u32,
    sh_flags: u64,
    is_dynamic: bool,
    use_post_bss_fatbin: bool,
) -> (SegmentKind, String, u32) {
    let ro_seg = if is_dynamic {
        SegmentKind::RoHeaderData
    } else {
        SegmentKind::RoData
    };

    if (sh_flags & SHF_TLS) != 0 {
        if sh_type == SHT_NOBITS {
            return (SegmentKind::RwData, ".tbss".to_string(), 10);
        } else {
            return (SegmentKind::RwData, ".tdata".to_string(), 10);
        }
    }
    if sh_type == SHT_NOTE {
        let out_name = if name.is_empty() {
            ".note".to_string()
        } else {
            name.to_string()
        };
        return (ro_seg, out_name, 2);
    }
    if (sh_flags & SHF_EXECINSTR) != 0 {
        if name == ".init" || name.starts_with(".init.") {
            (SegmentKind::RxCode, ".init".to_string(), 0)
        } else if name == ".fini" || name.starts_with(".fini.") {
            (SegmentKind::RxCode, ".fini".to_string(), 3)
        } else {
            (SegmentKind::RxCode, ".text".to_string(), 2)
        }
    } else if sh_type == SHT_PREINIT_ARRAY
        || name == ".preinit_array"
        || name.starts_with(".preinit_array.")
    {
        (SegmentKind::RwData, ".preinit_array".to_string(), 11)
    } else if sh_type == SHT_INIT_ARRAY
        || name == ".init_array"
        || name.starts_with(".init_array.")
        || name == ".ctors"
        || name.starts_with(".ctors.")
    {
        (SegmentKind::RwData, ".init_array".to_string(), 12)
    } else if sh_type == SHT_FINI_ARRAY
        || name == ".fini_array"
        || name.starts_with(".fini_array.")
        || name == ".dtors"
        || name.starts_with(".dtors.")
    {
        (SegmentKind::RwData, ".fini_array".to_string(), 13)
    } else if name == ".nvFatBinSegment" || name.starts_with(".nvFatBinSegment.") {
        let seg = if (sh_flags & SHF_WRITE) != 0 {
            SegmentKind::RwData
        } else {
            ro_seg
        };
        (seg, ".nvFatBinSegment".to_string(), 21)
    } else if name == "__nv_module_id" || name.starts_with("__nv_module_id.") {
        let seg = if (sh_flags & SHF_WRITE) != 0 {
            SegmentKind::RwData
        } else {
            ro_seg
        };
        (seg, "__nv_module_id".to_string(), 21)
    } else if (sh_flags & SHF_WRITE) != 0 {
        if sh_type == SHT_NOBITS {
            (SegmentKind::RwData, ".bss".to_string(), 25)
        } else if is_dynamic && (name == ".data.rel.ro" || name.starts_with(".data.rel.ro.")) {
            (SegmentKind::RwData, ".data.rel.ro".to_string(), 14)
        } else {
            (SegmentKind::RwData, ".data".to_string(), 22)
        }
    } else if name == ".nv_fatbin" || name.starts_with(".nv_fatbin.") {
        let fseg = if use_post_bss_fatbin {
            SegmentKind::RoFatbin
        } else {
            ro_seg
        };
        (fseg, ".nv_fatbin".to_string(), 30)
    } else if name == "__nv_relfatbin" {
        let fseg = if use_post_bss_fatbin {
            SegmentKind::RoFatbin
        } else {
            ro_seg
        };
        (fseg, "__nv_relfatbin".to_string(), 31)
    } else if name == ".gpu_ptx" || name.starts_with(".gpu_ptx.") {
        (ro_seg, ".gpu_ptx".to_string(), 18)
    } else if is_gpu_payload_section(name) {
        (ro_seg, ".gpu_fatbin".to_string(), 18)
    } else if is_unwind_metadata_section(name, sh_type) {
        (ro_seg, ".eh_frame".to_string(), 17)
    } else {
        (ro_seg, ".rodata".to_string(), 16)
    }
}

#[derive(Clone)]
struct PendingChunk {
    seg_kind: SegmentKind,
    order_rank: u32, // In `RwData` when dynamic: `< 20` is RELRO prefix, `>= 20` is mutable post-RELRO!
    out_sec_name: String,
    sh_type: u32,
    sh_flags: u64,
    entsize: u64,
    align: u64,
    size: u64,
    is_nobits: bool,
    sort_key: (u32, u32, u8),
    payload: ChunkPayload,
}

#[inline]
pub fn compute_static_tls_tprel(
    arch: Arch,
    tls_memsz: u64,
    tls_align: u64,
    sym_tls_off: u64,
    addend: i64,
) -> i64 {
    match arch {
        // AArch64 Variant I: 16-byte TCB header precedes static TLS block aligned to `max(16, tls_align)`.
        Arch::AArch64 => (align_up(16, tls_align) as i64)
            .wrapping_add(sym_tls_off as i64)
            .wrapping_add(addend),
        // x86-64 Variant II: static TLS block sits at negative offsets below `%fs:0`!
        Arch::X86_64 => (sym_tls_off as i64)
            .wrapping_add(addend)
            .wrapping_sub(align_up(tls_memsz, tls_align) as i64),
    }
}

fn is_global_sym_preemptible(
    output_kind: OutputKind,
    res: &SymResolution,
    sym_name: &str,
    for_call: bool,
) -> bool {
    if !output_kind.is_dynamic() || is_linker_defined_symbol(sym_name) {
        return false;
    }
    match *res {
        SymResolution::SharedDef(_)
        | SymResolution::WeakUndefined { .. }
        | SymResolution::Undefined { .. }
        | SymResolution::LazyArchiveMember { .. } => true,
        SymResolution::StrongDef(def) | SymResolution::WeakDef(def) => {
            if output_kind != OutputKind::SharedLib {
                return false;
            }
            let vis = def.st_other & 0x3;
            if vis != STV_DEFAULT {
                return false;
            }
            if for_call {
                def.st_type == STT_FUNC
            } else {
                true
            }
        }
        SymResolution::CommonDef { .. } => output_kind == OutputKind::SharedLib,
        SymResolution::Bottom | SymResolution::DuplicateError { .. } => false,
    }
}

pub fn build_layout(
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    gc: &GcResult,
    merged_strings: &MergedStringPool,
    icf: &IcfResult,
    opts: &LayoutOptions,
) -> Result<LinkLayout, LinkError> {
    let arch = store.arch.ok_or(LinkError::NoInputs)?;
    let output_kind = opts.output_kind;
    let is_dynamic = output_kind.is_dynamic();
    let base_addr = if output_kind.is_pic_or_dso() {
        0
    } else {
        opts.base_addr
    };

    // Check TLS presence: reject malformed orphan `SHF_TLS` sections in `StaticExec` that lack
    // any `STT_TLS` symbol or TLS relocation (preserving Red-Team regression [MEDIUM-2c]),
    // while enabling full `PT_TLS` layout for all valid TLS programs and all dynamic modes!
    let mut has_tls_sym_or_reloc = false;
    for obj_id in 0..store.objs.len() {
        if !store.objs.active[obj_id] {
            continue;
        }
        let (s_start, s_end) = store.objs.sym_range[obj_id];
        for sym_id in s_start..s_end {
            if store.syms.st_type[sym_id as usize] == STT_TLS {
                has_tls_sym_or_reloc = true;
                break;
            }
        }
    }
    if !has_tls_sym_or_reloc {
        for (sec_id, &is_live) in gc.live_secs.iter().enumerate() {
            if !is_live {
                continue;
            }
            let (r_start, r_end) = store.secs.reloc_range[sec_id];
            for rel_id in r_start..r_end {
                if reloc_is_any_tls(arch, store.relocs.r_type[rel_id as usize]) {
                    has_tls_sym_or_reloc = true;
                    break;
                }
            }
        }
    }
    if !is_dynamic && !has_tls_sym_or_reloc {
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
    }

    // 1. Scan all live canonical sections' relocations to:
    //    - Verify no unresolved strong undefined symbols exist in executables,
    //    - Track live DSO usage for `--as-needed` (`DT_NEEDED`),
    //    - Allocate `.got` slots (`GotKey`), `.plt` stubs, and `.rela.dyn` relocation plans!
    let mut got_entries: Vec<GotKey> = Vec::new();
    let mut got_map: HashMap<GotKey, u32> = HashMap::new();
    let mut plt_gsyms: Vec<u32> = Vec::new();
    let mut gsym_to_plt: HashMap<u32, u32> = HashMap::new();

    let mut dso_used_live = vec![false; store.shared_libs.len()];
    let mut imported_gsym_has_strong_ref = vec![false; global_syms.entries.len()];
    let mut imported_dynsym_gsyms: Vec<u32> = Vec::new();
    let mut imported_dynsym_seen: HashMap<u32, bool> = HashMap::new();
    let mut has_static_tls_reloc = false;

    // Raw dynamic relocation intents collected before final `.dynsym` indices are assigned.
    enum RawDynRela {
        RelativeAtSec {
            place_sec_id: u32,
            place_offset: u64,
            sym_id: u32,
            r_type: u32,
            addend: i64,
        },
        RelativeGotSlot {
            slot_idx: u32,
        },
        GlobDatGotSlot {
            slot_idx: u32,
            gsym_idx: u32,
            addend: i64,
        },
        Abs64AtSec {
            place_sec_id: u32,
            place_offset: u64,
            gsym_idx: u32,
            addend: i64,
        },
        TlsTpRelLocal {
            slot_idx: u32,
            sym_id: u32,
            addend: i64,
        },
        TlsTpRelGlobal {
            slot_idx: u32,
            gsym_idx: u32,
            addend: i64,
        },
    }
    let mut raw_relas_relative: Vec<RawDynRela> = Vec::new();
    let mut raw_relas_other: Vec<RawDynRela> = Vec::new();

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

            let is_tls_got = reloc_is_tls_got_ie(arch, r_type);
            let is_reg_got = reloc_needs_got_slot(arch, r_type);
            if reloc_is_any_tls(arch, r_type) {
                has_static_tls_reloc = true;
            }

            let (got_target_addend, _) = decompose_got_addend(
                arch,
                caller_is_exec,
                caller_bytes,
                r_offset,
                r_type,
                r_addend,
            );

            if bind == STB_LOCAL {
                if is_reg_got {
                    let key = GotKey::LocalSym {
                        obj_id: store.syms.obj_id[sym_id],
                        sym_id: sym_id as u32,
                        addend: got_target_addend,
                    };
                    if !got_map.contains_key(&key) {
                        let slot_idx = got_entries.len() as u32;
                        got_entries.push(key);
                        got_map.insert(key, slot_idx);
                        if output_kind.is_pic_or_dso() && store.syms.st_shndx[sym_id] != SHN_ABS {
                            raw_relas_relative.push(RawDynRela::RelativeGotSlot { slot_idx });
                        }
                    }
                } else if is_tls_got {
                    let key = GotKey::TlsGotTpRelLocal {
                        obj_id: store.syms.obj_id[sym_id],
                        sym_id: sym_id as u32,
                        addend: got_target_addend,
                    };
                    if !got_map.contains_key(&key) {
                        let slot_idx = got_entries.len() as u32;
                        got_entries.push(key);
                        got_map.insert(key, slot_idx);
                        if is_dynamic {
                            raw_relas_other.push(RawDynRela::TlsTpRelLocal {
                                slot_idx,
                                sym_id: sym_id as u32,
                                addend: got_target_addend,
                            });
                        }
                    }
                } else if output_kind.is_pic_or_dso()
                    && !is_eh_frame
                    && matches!(
                        (arch, r_type),
                        (Arch::AArch64, R_AARCH64_ABS64) | (Arch::X86_64, R_X86_64_64)
                    )
                    && store.syms.st_shndx[sym_id] != SHN_ABS
                {
                    raw_relas_relative.push(RawDynRela::RelativeAtSec {
                        place_sec_id: sec_id as u32,
                        place_offset: r_offset,
                        sym_id: sym_id as u32,
                        r_type,
                        addend: r_addend,
                    });
                }
            } else {
                let sname = store.syms.name[sym_id].as_str();
                let Some(&g_idx) = global_syms.by_name.get(sname) else {
                    continue;
                };
                let res = &global_syms.entries[g_idx].resolution;

                if bind == STB_GLOBAL && store.syms.st_shndx[sym_id] == SHN_UNDEF {
                    imported_gsym_has_strong_ref[g_idx] = true;
                }

                // Check undefined symbol errors in executables & mark `--as-needed` DSO usage!
                match *res {
                    SymResolution::Undefined { ref_obj }
                    | SymResolution::LazyArchiveMember {
                        demanded_by: Some(ref_obj),
                        ..
                    } => {
                        if !is_linker_defined_symbol(sname) {
                            if output_kind != OutputKind::SharedLib {
                                return Err(LinkError::UndefinedSymbol {
                                    symbol: sname.to_string(),
                                    referenced_by: store.objs.name[ref_obj as usize].clone(),
                                });
                            } else if !imported_dynsym_seen.contains_key(&(g_idx as u32)) {
                                imported_dynsym_seen.insert(g_idx as u32, true);
                                imported_dynsym_gsyms.push(g_idx as u32);
                            }
                        }
                    }
                    SymResolution::SharedDef(sdef) => {
                        if (sdef.dso_id as usize) < dso_used_live.len() {
                            dso_used_live[sdef.dso_id as usize] = true;
                        }
                        if is_dynamic && !imported_dynsym_seen.contains_key(&(g_idx as u32)) {
                            imported_dynsym_seen.insert(g_idx as u32, true);
                            imported_dynsym_gsyms.push(g_idx as u32);
                        }
                    }
                    SymResolution::WeakUndefined { .. } => {
                        if is_dynamic
                            && !is_linker_defined_symbol(sname)
                            && !imported_dynsym_seen.contains_key(&(g_idx as u32))
                        {
                            imported_dynsym_seen.insert(g_idx as u32, true);
                            imported_dynsym_gsyms.push(g_idx as u32);
                        }
                    }
                    _ => {}
                }

                if is_dynamic
                    && reloc_is_plt_branch(arch, r_type, caller_is_exec)
                    && is_global_sym_preemptible(output_kind, res, sname, true)
                {
                    if let std::collections::hash_map::Entry::Vacant(e) =
                        gsym_to_plt.entry(g_idx as u32)
                    {
                        let plt_idx = plt_gsyms.len() as u32;
                        plt_gsyms.push(g_idx as u32);
                        e.insert(plt_idx);
                    }
                } else if is_reg_got {
                    let key = GotKey::Global {
                        gsym_idx: g_idx as u32,
                        addend: got_target_addend,
                    };
                    if !got_map.contains_key(&key) {
                        let slot_idx = got_entries.len() as u32;
                        got_entries.push(key);
                        got_map.insert(key, slot_idx);
                        if is_dynamic {
                            if is_global_sym_preemptible(output_kind, res, sname, false) {
                                raw_relas_other.push(RawDynRela::GlobDatGotSlot {
                                    slot_idx,
                                    gsym_idx: g_idx as u32,
                                    addend: got_target_addend,
                                });
                            } else if output_kind.is_pic_or_dso() {
                                let is_abs = matches!(
                                    *res,
                                    SymResolution::StrongDef(d) | SymResolution::WeakDef(d)
                                    if d.sec_id.is_none()
                                );
                                if !is_abs {
                                    raw_relas_relative
                                        .push(RawDynRela::RelativeGotSlot { slot_idx });
                                }
                            }
                        }
                    }
                } else if is_tls_got {
                    let key = GotKey::TlsGotTpRelGlobal {
                        gsym_idx: g_idx as u32,
                        addend: got_target_addend,
                    };
                    if !got_map.contains_key(&key) {
                        let slot_idx = got_entries.len() as u32;
                        got_entries.push(key);
                        got_map.insert(key, slot_idx);
                        if is_dynamic {
                            raw_relas_other.push(RawDynRela::TlsTpRelGlobal {
                                slot_idx,
                                gsym_idx: g_idx as u32,
                                addend: got_target_addend,
                            });
                        }
                    }
                } else if is_dynamic
                    && !is_eh_frame
                    && matches!(
                        (arch, r_type),
                        (Arch::AArch64, R_AARCH64_ABS64) | (Arch::X86_64, R_X86_64_64)
                    )
                {
                    if is_global_sym_preemptible(output_kind, res, sname, false) {
                        raw_relas_other.push(RawDynRela::Abs64AtSec {
                            place_sec_id: sec_id as u32,
                            place_offset: r_offset,
                            gsym_idx: g_idx as u32,
                            addend: r_addend,
                        });
                    } else if output_kind.is_pic_or_dso() {
                        let is_abs = matches!(
                            *res,
                            SymResolution::StrongDef(d) | SymResolution::WeakDef(d)
                            if d.sec_id.is_none()
                        );
                        if !is_abs {
                            raw_relas_relative.push(RawDynRela::RelativeAtSec {
                                place_sec_id: sec_id as u32,
                                place_offset: r_offset,
                                sym_id: sym_id as u32,
                                r_type,
                                addend: r_addend,
                            });
                        }
                    }
                }
            }
        }
    }

    // Verify entry point symbol is defined in executable modes (unless empty).
    if output_kind.is_executable() && !opts.entry_symbol.is_empty() {
        match global_syms.by_name.get(opts.entry_symbol.as_str()) {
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
                        symbol: opts.entry_symbol.clone(),
                        referenced_by: ref_name,
                    });
                }
            },
            None => {
                return Err(LinkError::UndefinedSymbol {
                    symbol: opts.entry_symbol.clone(),
                    referenced_by: "<command-line -e>".to_string(),
                });
            }
        }
    }

    // 2. Determine whether post-`.bss` high-VMA `.nv_fatbin` / `__nv_relfatbin` `PT_LOAD` is active!
    let mut total_fatbin_bytes = 0u64;
    for (sec_id, &is_live) in gc.live_secs.iter().enumerate() {
        if is_live
            && icf.canonical_sec[sec_id] == sec_id as u32
            && is_fatbin_high_section(&store.secs.name[sec_id])
        {
            total_fatbin_bytes = total_fatbin_bytes.saturating_add(store.secs.sh_size[sec_id]);
        }
    }
    let use_post_bss_fatbin = is_dynamic || opts.fatbin_after_bss || total_fatbin_bytes >= 4096;

    // 3. Build complete `DynamicLinkPlan` (`.interp`, `.dynstr`, `.dynsym`, `.gnu.hash`, `.rela.dyn`, `.rela.plt`, `.dynamic`)
    //    so all synthesized sections have exact fixed byte sizes BEFORE running `AlignAffine` prefix scan!
    let mut dyn_plan = DynamicLinkPlan::default();
    if is_dynamic {
        if output_kind.needs_interp() {
            let interp_str = opts
                .dynamic_linker
                .as_deref()
                .unwrap_or_else(|| arch.default_dynamic_linker());
            let mut ib = interp_str.as_bytes().to_vec();
            ib.push(0);
            dyn_plan.interp_bytes = ib;
        }

        let mut dynstr = DynStrTable::new();

        // Record `DT_NEEDED` libraries (honoring per-DSO `--as-needed` against live relocations!).
        let mut needed_offsets: Vec<u32> = Vec::new();
        for dso in &store.shared_libs {
            if !dso.as_needed || dso_used_live[dso.dso_id as usize] {
                let off = dynstr.intern(&dso.soname);
                needed_offsets.push(off);
                dyn_plan.needed_sonames.push(dso.soname.clone());
            }
        }
        let soname_off = opts.soname.as_deref().map(|s| dynstr.intern(s));
        let runpath_off = if !opts.rpaths.is_empty() {
            Some(dynstr.intern(&opts.rpaths.join(":")))
        } else {
            None
        };

        // Partition `.dynsym` into:
        //   [0] STN_UNDEF
        //   [1 .. symoffset) imported `SHN_UNDEF` symbols
        //   [symoffset .. 1 + dynsym_entries.len()) exported defined symbols ordered by `gnu_hash % nbuckets`!
        let mut dynsym_entries: Vec<DynSymEntryPlan> = Vec::new();
        let mut gsym_to_dynsym: HashMap<u32, u32> = HashMap::new();

        for &g_idx in &imported_dynsym_gsyms {
            let entry = &global_syms.entries[g_idx as usize];
            let (st_bind, st_type, st_size) = match entry.resolution {
                SymResolution::SharedDef(sdef) => {
                    let b = if imported_gsym_has_strong_ref[g_idx as usize] {
                        STB_GLOBAL
                    } else {
                        STB_WEAK
                    };
                    (b, sdef.st_type, 0)
                }
                SymResolution::WeakUndefined { .. } => (STB_WEAK, STT_NOTYPE, 0),
                _ => (STB_GLOBAL, STT_NOTYPE, 0),
            };
            let st_name = dynstr.intern(&entry.name);
            let dynsym_idx = (1 + dynsym_entries.len()) as u32;
            dynsym_entries.push(DynSymEntryPlan {
                gsym_idx: g_idx,
                st_name,
                st_bind,
                st_type,
                st_other: STV_DEFAULT,
                is_defined: false,
                st_size,
            });
            gsym_to_dynsym.insert(g_idx, dynsym_idx);
        }

        let symoffset = (1 + dynsym_entries.len()) as u32;

        // Collect all live defined default/protected global symbols for export in `.dynsym` & `.gnu.hash`.
        let mut export_candidates: Vec<(u32, &str)> = Vec::new();
        for (g_idx, entry) in global_syms.entries.iter().enumerate() {
            if is_linker_defined_symbol(&entry.name) {
                continue;
            }
            let is_live_export = match entry.resolution {
                SymResolution::StrongDef(def) | SymResolution::WeakDef(def) => {
                    let vis = def.st_other & 0x3;
                    let sec_live = def.sec_id.is_none_or(|sid| gc.live_secs[sid as usize]);
                    sec_live && !matches!(vis, STV_HIDDEN | STV_INTERNAL)
                }
                SymResolution::CommonDef { max_size, .. } => {
                    gc.live_commons[g_idx] && max_size > 0
                }
                _ => false,
            };
            if is_live_export {
                export_candidates.push((g_idx as u32, entry.name.as_str()));
            }
        }

        let gnu_hash = build_gnu_hash_section(&export_candidates, symoffset);
        for &g_idx in &gnu_hash.ordered_exported_gsyms {
            let entry = &global_syms.entries[g_idx as usize];
            let (st_bind, st_type, st_other, st_size) = match entry.resolution {
                SymResolution::StrongDef(def) => (STB_GLOBAL, def.st_type, def.st_other, def.size),
                SymResolution::WeakDef(def) => (STB_WEAK, def.st_type, def.st_other, def.size),
                SymResolution::CommonDef { max_size, .. } => {
                    (STB_GLOBAL, STT_OBJECT, STV_DEFAULT, max_size)
                }
                _ => (STB_GLOBAL, STT_NOTYPE, STV_DEFAULT, 0),
            };
            let st_name = dynstr.intern(&entry.name);
            let dynsym_idx = (1 + dynsym_entries.len()) as u32;
            dynsym_entries.push(DynSymEntryPlan {
                gsym_idx: g_idx,
                st_name,
                st_bind,
                st_type,
                st_other,
                is_defined: true,
                st_size,
            });
            gsym_to_dynsym.insert(g_idx, dynsym_idx);
        }

        // Convert `RawDynRela`s into concrete `DynRelaPlan`s (`RELATIVE` entries always first!).
        let relacount = raw_relas_relative.len();
        let mut rela_dyn_plans = Vec::with_capacity(relacount + raw_relas_other.len());
        for raw in raw_relas_relative {
            match raw {
                RawDynRela::RelativeAtSec {
                    place_sec_id,
                    place_offset,
                    sym_id,
                    r_type,
                    addend,
                } => rela_dyn_plans.push(DynRelaPlan::RelativeAtSec {
                    place_sec_id,
                    place_offset,
                    sym_id,
                    r_type,
                    addend,
                }),
                RawDynRela::RelativeGotSlot { slot_idx } => {
                    rela_dyn_plans.push(DynRelaPlan::RelativeGotSlot { slot_idx })
                }
                _ => {}
            }
        }
        for raw in raw_relas_other {
            match raw {
                RawDynRela::GlobDatGotSlot {
                    slot_idx,
                    gsym_idx,
                    addend,
                } => {
                    if let Some(&dynsym_idx) = gsym_to_dynsym.get(&gsym_idx) {
                        rela_dyn_plans.push(DynRelaPlan::GlobDatGotSlot {
                            slot_idx,
                            dynsym_idx,
                            addend,
                        });
                    }
                }
                RawDynRela::Abs64AtSec {
                    place_sec_id,
                    place_offset,
                    gsym_idx,
                    addend,
                } => {
                    if let Some(&dynsym_idx) = gsym_to_dynsym.get(&gsym_idx) {
                        rela_dyn_plans.push(DynRelaPlan::Abs64AtSec {
                            place_sec_id,
                            place_offset,
                            dynsym_idx,
                            addend,
                        });
                    }
                }
                RawDynRela::TlsTpRelLocal {
                    slot_idx,
                    sym_id,
                    addend,
                } => {
                    rela_dyn_plans.push(DynRelaPlan::TlsTpRelGotSlot {
                        slot_idx,
                        dynsym_idx: 0,
                        local_sym_id: Some(sym_id),
                        local_gsym_idx: None,
                        addend,
                    });
                }
                RawDynRela::TlsTpRelGlobal {
                    slot_idx,
                    gsym_idx,
                    addend,
                } => {
                    if let Some(&dynsym_idx) = gsym_to_dynsym.get(&gsym_idx) {
                        rela_dyn_plans.push(DynRelaPlan::TlsTpRelGotSlot {
                            slot_idx,
                            dynsym_idx,
                            local_sym_id: None,
                            local_gsym_idx: None,
                            addend,
                        });
                    } else {
                        rela_dyn_plans.push(DynRelaPlan::TlsTpRelGotSlot {
                            slot_idx,
                            dynsym_idx: 0,
                            local_sym_id: None,
                            local_gsym_idx: Some(gsym_idx),
                            addend,
                        });
                    }
                }
                _ => {}
            }
        }

        // Check whether `.init_array`, `.fini_array`, `_init`, `_fini` exist for `.dynamic` tags.
        let mut has_init_array = false;
        let mut has_fini_array = false;
        let mut has_init_sec = false;
        let mut has_fini_sec = false;
        for (sec_id, &is_live) in gc.live_secs.iter().enumerate() {
            if !is_live || store.secs.sh_size[sec_id] == 0 {
                continue;
            }
            let (_, out_nm, _) = classify_input_section(
                &store.secs.name[sec_id],
                store.secs.sh_type[sec_id],
                store.secs.sh_flags[sec_id],
                is_dynamic,
                use_post_bss_fatbin,
            );
            match out_nm.as_str() {
                ".init_array" => has_init_array = true,
                ".fini_array" => has_fini_array = true,
                ".init" => has_init_sec = true,
                ".fini" => has_fini_sec = true,
                _ => {}
            }
        }

        let live_def_gsym = |sym_name: &str| -> Option<u32> {
            global_syms.by_name.get(sym_name).and_then(|&gi| {
                match global_syms.entries[gi].resolution {
                    SymResolution::StrongDef(d) | SymResolution::WeakDef(d)
                        if d.sec_id.is_some_and(|s| gc.live_secs[s as usize]) =>
                    {
                        Some(gi as u32)
                    }
                    _ => None,
                }
            })
        };

        let mut dyn_tags: Vec<DynTagKind> = Vec::new();
        for off in needed_offsets {
            dyn_tags.push(DynTagKind::Const(DT_NEEDED, off as u64));
        }
        if let Some(soff) = soname_off {
            dyn_tags.push(DynTagKind::Const(DT_SONAME, soff as u64));
        }
        if let Some(roff) = runpath_off {
            dyn_tags.push(DynTagKind::Const(DT_RUNPATH, roff as u64));
        }
        if has_init_sec && let Some(gi) = live_def_gsym("_init") {
            dyn_tags.push(DynTagKind::InitVma(gi));
        }
        if has_fini_sec && let Some(gi) = live_def_gsym("_fini") {
            dyn_tags.push(DynTagKind::FiniVma(gi));
        }
        if has_init_array {
            dyn_tags.push(DynTagKind::InitArrayVma);
            dyn_tags.push(DynTagKind::InitArraySz);
        }
        if has_fini_array {
            dyn_tags.push(DynTagKind::FiniArrayVma);
            dyn_tags.push(DynTagKind::FiniArraySz);
        }
        dyn_tags.push(DynTagKind::GNUHashVma);
        dyn_tags.push(DynTagKind::StrTabVma);
        dyn_tags.push(DynTagKind::SymTabVma);
        dyn_tags.push(DynTagKind::Const(DT_STRSZ, dynstr.bytes.len() as u64));
        dyn_tags.push(DynTagKind::Const(DT_SYMENT, ELF64_SYM_SIZE as u64));
        if output_kind.is_executable() {
            dyn_tags.push(DynTagKind::Const(DT_DEBUG, 0));
        }
        if !plt_gsyms.is_empty() {
            dyn_tags.push(DynTagKind::PltGotVma);
            dyn_tags.push(DynTagKind::PltRelSz);
            dyn_tags.push(DynTagKind::Const(DT_PLTREL, DT_RELA));
            dyn_tags.push(DynTagKind::JmpRelVma);
        }
        if !rela_dyn_plans.is_empty() {
            dyn_tags.push(DynTagKind::RelaVma);
            dyn_tags.push(DynTagKind::RelaSz);
            dyn_tags.push(DynTagKind::Const(DT_RELAENT, ELF64_RELA_SIZE as u64));
            if relacount > 0 {
                dyn_tags.push(DynTagKind::Const(DT_RELACOUNT, relacount as u64));
            }
        }
        if output_kind == OutputKind::SharedLib && has_static_tls_reloc {
            dyn_tags.push(DynTagKind::Const(DT_FLAGS, DF_STATIC_TLS));
        }
        if output_kind == OutputKind::PieExec {
            dyn_tags.push(DynTagKind::Const(DT_FLAGS_1, DF_1_PIE));
        }
        dyn_tags.push(DynTagKind::Const(DT_NULL, 0));

        dyn_plan.dynstr_bytes = dynstr.bytes;
        dyn_plan.dynsym_entries = dynsym_entries;
        dyn_plan.gsym_to_dynsym = gsym_to_dynsym;
        dyn_plan.gnu_hash = Some(gnu_hash);
        dyn_plan.plt_gsyms = plt_gsyms;
        dyn_plan.gsym_to_plt = gsym_to_plt;
        dyn_plan.rela_dyn_plans = rela_dyn_plans;
        dyn_plan.relacount = relacount;
        dyn_plan.dyn_tags = dyn_tags;
    }

    // 4. Collect base `PendingChunk`s (plus separate `.tbss` list so `.tbss` overlays in `PT_TLS`
    //    without breaking `RwData` `PT_LOAD` VMA/file-offset congruence!).
    let mut base_pending: Vec<PendingChunk> = Vec::new();
    let mut tbss_sec_ids: Vec<u32> = Vec::new();
    let mut max_tls_align = 1u64;
    let mut has_tls = false;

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
        let eff_align = icf.effective_align[sec_id].max(1);

        if (sh_flags & SHF_TLS) != 0 {
            has_tls = true;
            max_tls_align = max_tls_align.max(eff_align);
            if sh_type == SHT_NOBITS {
                tbss_sec_ids.push(sec_id as u32);
                continue;
            }
            base_pending.push(PendingChunk {
                seg_kind: SegmentKind::RwData,
                order_rank: 10,
                out_sec_name: ".tdata".to_string(),
                sh_type: SHT_PROGBITS,
                sh_flags: SHF_ALLOC | SHF_WRITE | SHF_TLS,
                entsize: 0,
                align: eff_align,
                size,
                is_nobits: false,
                sort_key: (store.secs.obj_id[sec_id], store.secs.orig_shndx[sec_id], 0),
                payload: ChunkPayload::TDataSec(sec_id as u32),
            });
            continue;
        }

        let (seg_kind, out_name, rank) =
            classify_input_section(name, sh_type, sh_flags, is_dynamic, use_post_bss_fatbin);
        let is_nobits = sh_type == SHT_NOBITS;
        let norm_flags = match seg_kind {
            SegmentKind::RxCode => SHF_ALLOC | SHF_EXECINSTR,
            SegmentKind::RoHeaderData | SegmentKind::RoData | SegmentKind::RoFatbin => SHF_ALLOC,
            SegmentKind::RwData => SHF_ALLOC | SHF_WRITE,
        };
        let norm_type = if is_nobits {
            SHT_NOBITS
        } else if matches!(
            sh_type,
            SHT_NOTE | SHT_INIT_ARRAY | SHT_FINI_ARRAY | SHT_PREINIT_ARRAY
        ) || out_name == ".init_array"
            || out_name == ".fini_array"
            || out_name == ".preinit_array"
        {
            match out_name.as_str() {
                ".init_array" => SHT_INIT_ARRAY,
                ".fini_array" => SHT_FINI_ARRAY,
                ".preinit_array" => SHT_PREINIT_ARRAY,
                _ => sh_type,
            }
        } else {
            SHT_PROGBITS
        };
        let entsize = if matches!(norm_type, SHT_INIT_ARRAY | SHT_FINI_ARRAY | SHT_PREINIT_ARRAY) {
            8
        } else {
            0
        };

        base_pending.push(PendingChunk {
            seg_kind,
            order_rank: rank,
            out_sec_name: out_name,
            sh_type: norm_type,
            sh_flags: norm_flags,
            entsize,
            align: eff_align,
            size,
            is_nobits,
            sort_key: (store.secs.obj_id[sec_id], store.secs.orig_shndx[sec_id], 0),
            payload: if is_nobits {
                ChunkPayload::BssSec(sec_id as u32)
            } else {
                ChunkPayload::InputSec(sec_id as u32)
            },
        });
    }

    // Add synthesized dynamic sections when `is_dynamic == true`.
    if is_dynamic {
        if !dyn_plan.interp_bytes.is_empty() {
            base_pending.push(PendingChunk {
                seg_kind: SegmentKind::RoHeaderData,
                order_rank: 1,
                out_sec_name: ".interp".to_string(),
                sh_type: SHT_PROGBITS,
                sh_flags: SHF_ALLOC,
                entsize: 0,
                align: 1,
                size: dyn_plan.interp_bytes.len() as u64,
                is_nobits: false,
                sort_key: (0, 0, 0),
                payload: ChunkPayload::Interp,
            });
        }
        if let Some(ref gh) = dyn_plan.gnu_hash {
            base_pending.push(PendingChunk {
                seg_kind: SegmentKind::RoHeaderData,
                order_rank: 3,
                out_sec_name: ".gnu.hash".to_string(),
                sh_type: SHT_GNU_HASH,
                sh_flags: SHF_ALLOC,
                entsize: 0,
                align: 8,
                size: gh.bytes.len() as u64,
                is_nobits: false,
                sort_key: (0, 0, 0),
                payload: ChunkPayload::GnuHash,
            });
        }
        let dynsym_count = 1 + dyn_plan.dynsym_entries.len();
        base_pending.push(PendingChunk {
            seg_kind: SegmentKind::RoHeaderData,
            order_rank: 4,
            out_sec_name: ".dynsym".to_string(),
            sh_type: SHT_DYNSYM,
            sh_flags: SHF_ALLOC,
            entsize: ELF64_SYM_SIZE as u64,
            align: 8,
            size: (dynsym_count * ELF64_SYM_SIZE) as u64,
            is_nobits: false,
            sort_key: (0, 0, 0),
            payload: ChunkPayload::DynSym,
        });
        base_pending.push(PendingChunk {
            seg_kind: SegmentKind::RoHeaderData,
            order_rank: 5,
            out_sec_name: ".dynstr".to_string(),
            sh_type: SHT_STRTAB,
            sh_flags: SHF_ALLOC,
            entsize: 0,
            align: 1,
            size: dyn_plan.dynstr_bytes.len() as u64,
            is_nobits: false,
            sort_key: (0, 0, 0),
            payload: ChunkPayload::DynStr,
        });
        if !dyn_plan.rela_dyn_plans.is_empty() {
            base_pending.push(PendingChunk {
                seg_kind: SegmentKind::RoHeaderData,
                order_rank: 6,
                out_sec_name: ".rela.dyn".to_string(),
                sh_type: SHT_RELA,
                sh_flags: SHF_ALLOC,
                entsize: ELF64_RELA_SIZE as u64,
                align: 8,
                size: (dyn_plan.rela_dyn_plans.len() * ELF64_RELA_SIZE) as u64,
                is_nobits: false,
                sort_key: (0, 0, 0),
                payload: ChunkPayload::RelaDyn,
            });
        }
        let n_plt = dyn_plan.plt_gsyms.len();
        if n_plt > 0 {
            base_pending.push(PendingChunk {
                seg_kind: SegmentKind::RoHeaderData,
                order_rank: 7,
                out_sec_name: ".rela.plt".to_string(),
                sh_type: SHT_RELA,
                sh_flags: SHF_ALLOC | SHF_INFO_LINK,
                entsize: ELF64_RELA_SIZE as u64,
                align: 8,
                size: (n_plt * ELF64_RELA_SIZE) as u64,
                is_nobits: false,
                sort_key: (0, 0, 0),
                payload: ChunkPayload::RelaPlt,
            });
            base_pending.push(PendingChunk {
                seg_kind: SegmentKind::RxCode,
                order_rank: 1,
                out_sec_name: ".plt".to_string(),
                sh_type: SHT_PROGBITS,
                sh_flags: SHF_ALLOC | SHF_EXECINSTR,
                entsize: 16,
                align: 16,
                size: plt_total_size(arch, n_plt),
                is_nobits: false,
                sort_key: (0, 0, 0),
                payload: ChunkPayload::Plt,
            });
            base_pending.push(PendingChunk {
                seg_kind: SegmentKind::RwData,
                order_rank: 20, // First post-RELRO mutable section!
                out_sec_name: ".got.plt".to_string(),
                sh_type: SHT_PROGBITS,
                sh_flags: SHF_ALLOC | SHF_WRITE,
                entsize: 8,
                align: 8,
                size: ((3 + n_plt) * 8) as u64,
                is_nobits: false,
                sort_key: (0, 0, 0),
                payload: ChunkPayload::GotPlt,
            });
        }
        base_pending.push(PendingChunk {
            seg_kind: SegmentKind::RwData,
            order_rank: 15, // Inside RELRO prefix!
            out_sec_name: ".dynamic".to_string(),
            sh_type: SHT_DYNAMIC,
            sh_flags: SHF_ALLOC | SHF_WRITE,
            entsize: ELF64_DYN_SIZE as u64,
            align: 8,
            size: (dyn_plan.dyn_tags.len() * ELF64_DYN_SIZE) as u64,
            is_nobits: false,
            sort_key: (0, 0, 0),
            payload: ChunkPayload::Dynamic,
        });
    }

    if !merged_strings.data.is_empty() {
        let ro_seg = if is_dynamic {
            SegmentKind::RoHeaderData
        } else {
            SegmentKind::RoData
        };
        base_pending.push(PendingChunk {
            seg_kind: ro_seg,
            order_rank: 15,
            out_sec_name: ".rodata.str".to_string(),
            sh_type: SHT_PROGBITS,
            sh_flags: SHF_ALLOC | SHF_MERGE | SHF_STRINGS,
            entsize: 1,
            align: normalize_pow2_align(merged_strings.align),
            size: merged_strings.data.len() as u64,
            is_nobits: false,
            sort_key: (0, 0, 0),
            payload: ChunkPayload::MergedStrings,
        });
    }

    if !got_entries.is_empty() {
        base_pending.push(PendingChunk {
            seg_kind: SegmentKind::RwData,
            order_rank: 16, // Inside RELRO prefix!
            out_sec_name: ".got".to_string(),
            sh_type: SHT_PROGBITS,
            sh_flags: SHF_ALLOC | SHF_WRITE,
            entsize: 8,
            align: 8,
            size: (got_entries.len() as u64) * 8,
            is_nobits: false,
            sort_key: (0, 0, 0),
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
            && max_size > 0
        {
            base_pending.push(PendingChunk {
                seg_kind: SegmentKind::RwData,
                order_rank: 26,
                out_sec_name: ".bss".to_string(),
                sh_type: SHT_NOBITS,
                sh_flags: SHF_ALLOC | SHF_WRITE,
                entsize: 0,
                align: normalize_pow2_align(max_align),
                size: max_size,
                is_nobits: true,
                sort_key: (min_obj, g_idx as u32, 0),
                payload: ChunkPayload::CommonSym(g_idx as u32),
            });
        }
    }

    // 5. Iteratively run `AlignAffine` exclusive prefix-sum layout + AArch64 `CALL26`/`JUMP26`
    //    range-extension veneer synthesis (`<= 3` deterministic rounds!).
    let mut veneers_by_sec: HashMap<u32, Vec<VeneerTarget>> = HashMap::new();
    let mut reloc_to_veneer: HashMap<u32, (u32, u32)> = HashMap::new();
    let veneer_limit = opts.veneer_range_bytes.max(64).min(0x0800_0000) as i128;

    let mut final_trial = None;
    for _veneer_round in 0..4 {
        let mut pending = base_pending.clone();
        for (&caller_sec_id, stubs) in &veneers_by_sec {
            if stubs.is_empty() {
                continue;
            }
            let si = caller_sec_id as usize;
            let (_, out_nm, rank) = classify_input_section(
                &store.secs.name[si],
                store.secs.sh_type[si],
                store.secs.sh_flags[si],
                is_dynamic,
                use_post_bss_fatbin,
            );
            pending.push(PendingChunk {
                seg_kind: SegmentKind::RxCode,
                order_rank: rank,
                out_sec_name: out_nm,
                sh_type: SHT_PROGBITS,
                sh_flags: SHF_ALLOC | SHF_EXECINSTR,
                entsize: 0,
                align: 16,
                size: (stubs.len() as u64) * 16,
                is_nobits: false,
                sort_key: (store.secs.obj_id[si], store.secs.orig_shndx[si], 1),
                payload: ChunkPayload::VeneerIsland {
                    caller_sec_id,
                    stubs: stubs.clone(),
                },
            });
        }

        let trial = run_single_layout_pass(
            arch,
            output_kind,
            base_addr,
            &opts.entry_symbol,
            store,
            global_syms,
            gc,
            merged_strings,
            icf,
            &got_entries,
            &got_map,
            &dyn_plan,
            has_tls,
            max_tls_align,
            &tbss_sec_ids,
            pending,
        )?;

        if arch != Arch::AArch64 {
            final_trial = Some(trial);
            break;
        }

        // Check all live canonical executable `R_AARCH64_CALL26` / `R_AARCH64_JUMP26` relocations
        // against `veneer_limit` (`veneer_range_bytes`).
        let mut added_any = false;
        for (sec_id, &is_live) in gc.live_secs.iter().enumerate() {
            if !is_live
                || merged_strings.is_merged_sec[sec_id]
                || icf.canonical_sec[sec_id] != sec_id as u32
                || (store.secs.sh_flags[sec_id] & SHF_EXECINSTR) == 0
            {
                continue;
            }
            let caller_vma = trial.sec_vma[sec_id];
            let (r_start, r_end) = store.secs.reloc_range[sec_id];
            for rel_id in r_start..r_end {
                let ri = rel_id as usize;
                let r_type = store.relocs.r_type[ri];
                if !matches!(r_type, R_AARCH64_CALL26 | R_AARCH64_JUMP26) {
                    continue;
                }
                if reloc_to_veneer.contains_key(&rel_id) {
                    continue;
                }
                let r_offset = store.relocs.r_offset[ri];
                let r_addend = store.relocs.r_addend[ri];
                let sym_id = store.relocs.sym_id[ri] as usize;
                let bind = store.syms.st_bind[sym_id];

                let (vtarget, target_vma) = if bind == STB_LOCAL {
                    let tv = (trial.input_sym_vma[sym_id] as i64).wrapping_add(r_addend) as u64;
                    (
                        VeneerTarget::LocalSym {
                            sym_id: sym_id as u32,
                            addend: r_addend,
                        },
                        tv,
                    )
                } else {
                    let sname = store.syms.name[sym_id].as_str();
                    let Some(&g_idx) = global_syms.by_name.get(sname) else {
                        continue;
                    };
                    if let Some(&plt_idx) = trial.dyn_plan.gsym_to_plt.get(&(g_idx as u32)) {
                        let tv = plt_slot_vma(arch, trial.plt_vma, plt_idx);
                        (VeneerTarget::Plt(plt_idx), tv)
                    } else {
                        // Skip unresolved static `WeakUndefined` (`0`).
                        if !is_dynamic
                            && matches!(
                                global_syms.entries[g_idx].resolution,
                                SymResolution::WeakUndefined { .. }
                            )
                        {
                            continue;
                        }
                        let tv =
                            (trial.global_sym_vma[g_idx] as i64).wrapping_add(r_addend) as u64;
                        (
                            VeneerTarget::GlobalSym {
                                gsym_idx: g_idx as u32,
                                addend: r_addend,
                            },
                            tv,
                        )
                    }
                };

                let pc = caller_vma + r_offset;
                let diff = (target_vma as i128) - (pc as i128);
                if diff < -veneer_limit || diff >= veneer_limit {
                    let list = veneers_by_sec.entry(sec_id as u32).or_default();
                    let stub_idx = if let Some(pos) = list.iter().position(|&t| t == vtarget) {
                        pos as u32
                    } else {
                        let idx = list.len() as u32;
                        list.push(vtarget);
                        idx
                    };
                    reloc_to_veneer.insert(rel_id, (sec_id as u32, stub_idx));
                    added_any = true;
                }
            }
        }

        if !added_any {
            final_trial = Some(trial);
            break;
        }
        final_trial = Some(trial);
    }

    let mut layout = final_trial.expect("layout completed");
    if !reloc_to_veneer.is_empty() {
        let mut island_vmas: HashMap<u32, u64> = HashMap::new();
        for pc in &layout.placed_chunks {
            if let ChunkPayload::VeneerIsland { caller_sec_id, .. } = pc.payload {
                island_vmas.insert(caller_sec_id, pc.vma);
            }
        }
        for (rel_id, (caller_sec_id, stub_idx)) in reloc_to_veneer {
            if let Some(&ivma) = island_vmas.get(&caller_sec_id) {
                layout
                    .reloc_veneer_vma
                    .insert(rel_id, ivma + (stub_idx as u64) * 16);
            }
        }
        layout.veneers_inserted = veneers_by_sec.values().map(|v| v.len()).sum();
    }

    Ok(layout)
}

#[allow(clippy::too_many_arguments)]
fn run_single_layout_pass(
    arch: Arch,
    output_kind: OutputKind,
    base_addr: u64,
    entry_symbol: &str,
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    gc: &GcResult,
    merged_strings: &MergedStringPool,
    icf: &IcfResult,
    got_entries: &[GotKey],
    got_map: &HashMap<GotKey, u32>,
    dyn_plan: &DynamicLinkPlan,
    has_tls: bool,
    max_tls_align: u64,
    tbss_sec_ids: &[u32],
    mut pending: Vec<PendingChunk>,
) -> Result<LinkLayout, LinkError> {
    let is_dynamic = output_kind.is_dynamic();

    // Sort deterministically by `(seg_kind, is_nobits, order_rank, out_sec_name, sort_key)`.
    pending.sort_unstable_by(|a, b| {
        (a.seg_kind, a.is_nobits, a.order_rank)
            .cmp(&(b.seg_kind, b.is_nobits, b.order_rank))
            .then_with(|| a.out_sec_name.cmp(&b.out_sec_name))
            .then_with(|| a.sort_key.cmp(&b.sort_key))
    });

    // Promote first chunk of each coalesced `OutputSection` to max `sh_addralign`!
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

    // Ensure `.tdata` (or first `RwData` chunk when only `.tbss` exists) respects `max_tls_align`,
    // and in dynamic outputs align the first post-RELRO chunk (`order_rank >= 20`) to 4 KiB (`0x1000`)
    // so `PT_GNU_RELRO` `mprotect(..., PROT_READ)` NEVER overlaps `.got.plt`, `.data`, or `.bss`!
    let has_relro_chunks =
        is_dynamic && pending.iter().any(|c| c.seg_kind == SegmentKind::RwData && c.order_rank < 20);
    let mut promoted_first_rw = false;
    let mut promoted_post_relro = false;
    for c in &mut pending {
        if c.seg_kind == SegmentKind::RwData {
            if has_tls && !promoted_first_rw {
                c.align = c.align.max(max_tls_align);
                promoted_first_rw = true;
            }
            if has_relro_chunks && !promoted_post_relro && c.order_rank >= 20 {
                c.align = c.align.max(0x1000);
                promoted_post_relro = true;
            }
        }
    }

    let seg_order: &[SegmentKind] = if is_dynamic {
        &[
            SegmentKind::RoHeaderData,
            SegmentKind::RxCode,
            SegmentKind::RwData,
            SegmentKind::RoFatbin,
        ]
    } else {
        &[
            SegmentKind::RxCode,
            SegmentKind::RoData,
            SegmentKind::RwData,
            SegmentKind::RoFatbin,
        ]
    };

    let first_mandatory_seg = seg_order[0];
    let mut active_seg_kinds: Vec<SegmentKind> = Vec::new();
    for &sk in seg_order {
        let has_nonzero = pending.iter().any(|c| c.seg_kind == sk && c.size > 0);
        let force_keep = sk == first_mandatory_seg
            || (sk == SegmentKind::RwData && (has_tls || is_dynamic))
            || (sk == SegmentKind::RxCode && !is_dynamic);
        if force_keep || has_nonzero {
            active_seg_kinds.push(sk);
        }
    }

    // Exact program header count:
    // - StaticExec: `active_seg_kinds.len()` (`PT_LOAD`s) + `[PT_TLS?]` + `PT_GNU_STACK`
    // - Dynamic: `PT_PHDR` + `[PT_INTERP?]` + `active_seg_kinds.len()` (`PT_LOAD`s) + `PT_DYNAMIC` + `[PT_TLS?]` + `[PT_GNU_RELRO?]` + `PT_GNU_STACK`
    let mut phnum_usize = active_seg_kinds.len() + 1; // PT_LOADs + PT_GNU_STACK
    if has_tls {
        phnum_usize += 1; // PT_TLS
    }
    if is_dynamic {
        phnum_usize += 2; // PT_PHDR + PT_DYNAMIC
        if output_kind.needs_interp() {
            phnum_usize += 1; // PT_INTERP
        }
        if has_relro_chunks {
            phnum_usize += 1; // PT_GNU_RELRO
        }
    }
    let phnum = phnum_usize as u16;
    let headers_size = (ELF64_EHDR_SIZE + phnum_usize * ELF64_PHDR_SIZE) as u64;

    let mut segments: Vec<LoadSegment> = Vec::with_capacity(active_seg_kinds.len());
    let mut output_sections: Vec<OutputSection> = Vec::new();
    let mut placed_chunks: Vec<PlacedChunk> = Vec::with_capacity(pending.len());

    let mut cur_file_end: u64 = headers_size;
    let mut cur_vma_end: u64 = base_addr + headers_size;
    let mut is_first_seg = true;

    let mut rw_seg_bounds: Option<(u64, u64)> = None; // (file_start, vma_start)
    let mut last_relro_end_vma: u64 = 0;
    let mut first_post_relro_vma: Option<u64> = None;

    for &seg_kind in &active_seg_kinds {
        let seg_items: Vec<&PendingChunk> = pending
            .iter()
            .filter(|c| c.seg_kind == seg_kind)
            .collect();

        let (seg_file_start, seg_vma_start, scan_vma_start) = if is_first_seg {
            is_first_seg = false;
            (0u64, base_addr, base_addr + headers_size)
        } else {
            let f_off = align_up(cur_file_end, arch.file_page_align());
            let max_page = arch.max_page_align();
            let v_page = align_up(cur_vma_end, max_page);
            let v_start = v_page + (f_off & (max_page - 1));
            (f_off, v_start, v_start)
        };

        if seg_kind == SegmentKind::RwData {
            rw_seg_bounds = Some((seg_file_start, seg_vma_start));
        }

        let file_backed_count = seg_items.iter().take_while(|c| !c.is_nobits).count();
        let affines: Vec<AlignAffine> = seg_items
            .iter()
            .map(|c| AlignAffine::from_section(c.align, c.size))
            .collect();
        let (prefixes, total_affine) = exclusive_scan_align(&affines);

        let mut seg_file_end = if seg_file_start == 0 {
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
            if seg_kind == SegmentKind::RwData && is_dynamic {
                if chunk.order_rank < 20 {
                    last_relro_end_vma = chunk_vma + chunk.size;
                } else if first_post_relro_vma.is_none() {
                    first_post_relro_vma = Some(chunk_vma);
                }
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

        let mut seg_vma_end = if seg_items.is_empty() {
            scan_vma_start
        } else {
            total_affine.apply(scan_vma_start)
        };
        if file_backed_count == 0 && seg_file_start != 0 {
            seg_file_end = seg_file_start;
        }
        // If RELRO chunks exist in `RwData` with zero post-RELRO chunks, pad `RwData` `memsz`/`filesz`
        // to the 4 KiB RELRO boundary so `PT_GNU_RELRO` covers the full page!
        if seg_kind == SegmentKind::RwData && has_relro_chunks && first_post_relro_vma.is_none() {
            let aligned_relro_end = align_up(last_relro_end_vma, 0x1000);
            seg_vma_end = seg_vma_end.max(aligned_relro_end);
            seg_file_end = seg_file_end.max(seg_file_start + (aligned_relro_end - seg_vma_start));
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

    // Populate `PT_GNU_RELRO` bounds if active.
    let relro_segment = if has_relro_chunks && let Some((rw_foff, rw_vma)) = rw_seg_bounds {
        let relro_end_vma = first_post_relro_vma.unwrap_or_else(|| align_up(last_relro_end_vma, 0x1000));
        let relro_sz = relro_end_vma.saturating_sub(rw_vma);
        let rw_filesz = segments
            .iter()
            .find(|s| s.kind == SegmentKind::RwData)
            .map(|s| s.filesz)
            .unwrap_or(relro_sz);
        Some(RelroSegmentPlan {
            file_offset: rw_foff,
            vaddr: rw_vma,
            filesz: relro_sz.min(rw_filesz),
            memsz: relro_sz,
        })
    } else {
        None
    };

    // Lay out `.tdata` + contiguous `.tbss` (`PT_TLS`) via `exclusive_scan_align`!
    let n_secs = store.secs.len();
    let mut sec_vma = vec![0u64; n_secs];
    let mut sec_out_shndx = vec![0u16; n_secs];
    let mut sec_tls_offset = vec![0u64; n_secs];

    let tls_segment = if has_tls {
        let (rw_foff, rw_vma) = rw_seg_bounds.unwrap_or((cur_file_end, cur_vma_end));
        let tdata_os_pos = output_sections.iter().position(|os| os.name == ".tdata");
        let (tls_file_off, tls_vaddr, tdata_filesz) = if let Some(pos) = tdata_os_pos {
            let os = &output_sections[pos];
            (os.file_offset, os.vma, os.size)
        } else {
            let tv = align_up(rw_vma, max_tls_align);
            let tf = rw_foff + (tv - rw_vma);
            (tf, tv, 0u64)
        };

        let mut tls_memsz = tdata_filesz;
        if !tbss_sec_ids.is_empty() {
            let tbss_affines: Vec<AlignAffine> = tbss_sec_ids
                .iter()
                .map(|&sid| {
                    AlignAffine::from_section(
                        icf.effective_align[sid as usize].max(1),
                        store.secs.sh_size[sid as usize],
                    )
                })
                .collect();
            let (tbss_prefixes, tbss_total) = exclusive_scan_align(&tbss_affines);
            tls_memsz = tbss_total.apply(tdata_filesz);

            let first_sid = tbss_sec_ids[0] as usize;
            let first_off = align_up(
                tbss_prefixes[0].apply(tdata_filesz),
                icf.effective_align[first_sid].max(1),
            );
            let max_tbss_align = tbss_sec_ids
                .iter()
                .map(|&sid| icf.effective_align[sid as usize].max(1))
                .max()
                .unwrap_or(1);

            // Insert `.tbss` `OutputSection` right after `.tdata` (or at front of `RwData` metadata).
            let tbss_out_idx = output_sections.len();
            output_sections.push(OutputSection {
                name: ".tbss".to_string(),
                sh_type: SHT_NOBITS,
                sh_flags: SHF_ALLOC | SHF_WRITE | SHF_TLS,
                vma: tls_vaddr + first_off,
                file_offset: tls_file_off + tdata_filesz,
                size: tls_memsz.saturating_sub(first_off),
                addralign: max_tbss_align,
                entsize: 0,
                seg_kind: SegmentKind::RwData,
            });
            let tbss_elf_shndx = (tbss_out_idx + 1) as u16;

            for (i, &sid) in tbss_sec_ids.iter().enumerate() {
                let si = sid as usize;
                let al = icf.effective_align[si].max(1);
                let toff = align_up(tbss_prefixes[i].apply(tdata_filesz), al);
                sec_tls_offset[si] = toff;
                sec_vma[si] = tls_vaddr + toff;
                sec_out_shndx[si] = tbss_elf_shndx;
            }
        }

        Some(TlsSegmentPlan {
            file_offset: tls_file_off,
            vaddr: tls_vaddr,
            filesz: tdata_filesz,
            memsz: tls_memsz,
            align: max_tls_align,
        })
    } else {
        None
    };

    // Populate VMA & section index tables from `placed_chunks`.
    let mut merged_str_vma = 0u64;
    let mut merged_str_out_shndx = 0u16;
    let mut got_vma = 0u64;
    let mut got_out_shndx = 0u16;
    let mut got_plt_vma = 0u64;
    let mut got_plt_out_shndx = 0u16;
    let mut plt_vma = 0u64;
    let mut plt_out_shndx = 0u16;
    let mut dynamic_vma = 0u64;
    let mut gnu_hash_vma = 0u64;
    let mut dynsym_vma = 0u64;
    let mut dynsym_out_shndx = 0u16;
    let mut dynstr_vma = 0u64;
    let mut dynstr_out_shndx = 0u16;
    let mut rela_dyn_vma = 0u64;
    let mut rela_plt_vma = 0u64;
    let mut interp_bounds = None;
    let mut dynamic_bounds = None;
    let mut common_vma: HashMap<u32, (u64, u16)> = HashMap::new();
    let tls_base_vma = tls_segment.as_ref().map(|t| t.vaddr).unwrap_or(0);

    for pc in &placed_chunks {
        let elf_shndx = (pc.out_sec_idx + 1) as u16;
        match pc.payload {
            ChunkPayload::InputSec(sid) | ChunkPayload::BssSec(sid) => {
                sec_vma[sid as usize] = pc.vma;
                sec_out_shndx[sid as usize] = elf_shndx;
            }
            ChunkPayload::TDataSec(sid) => {
                sec_vma[sid as usize] = pc.vma;
                sec_out_shndx[sid as usize] = elf_shndx;
                sec_tls_offset[sid as usize] = pc.vma.saturating_sub(tls_base_vma);
            }
            ChunkPayload::VeneerIsland { .. } => {}
            ChunkPayload::MergedStrings => {
                merged_str_vma = pc.vma;
                merged_str_out_shndx = elf_shndx;
            }
            ChunkPayload::Got => {
                got_vma = pc.vma;
                got_out_shndx = elf_shndx;
            }
            ChunkPayload::GotPlt => {
                got_plt_vma = pc.vma;
                got_plt_out_shndx = elf_shndx;
            }
            ChunkPayload::Plt => {
                plt_vma = pc.vma;
                plt_out_shndx = elf_shndx;
            }
            ChunkPayload::Dynamic => {
                dynamic_vma = pc.vma;
                dynamic_bounds = Some((pc.file_offset, pc.vma, pc.size));
            }
            ChunkPayload::Interp => {
                interp_bounds = Some((pc.file_offset, pc.vma, pc.size));
            }
            ChunkPayload::GnuHash => gnu_hash_vma = pc.vma,
            ChunkPayload::DynSym => {
                dynsym_vma = pc.vma;
                dynsym_out_shndx = elf_shndx;
            }
            ChunkPayload::DynStr => {
                dynstr_vma = pc.vma;
                dynstr_out_shndx = elf_shndx;
            }
            ChunkPayload::RelaDyn => rela_dyn_vma = pc.vma,
            ChunkPayload::RelaPlt => rela_plt_vma = pc.vma,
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
    let data_bounds = find_sec_bounds(".data");
    let bss_bounds = find_sec_bounds(".bss");
    let preinit_arr_bounds = find_sec_bounds(".preinit_array");
    let init_arr_bounds = find_sec_bounds(".init_array");
    let fini_arr_bounds = find_sec_bounds(".fini_array");
    let fatbin_bounds = find_sec_bounds(".nv_fatbin");
    let eff_got_sym_vma = if got_plt_vma != 0 {
        got_plt_vma
    } else {
        got_vma
    };

    // Assign final VMAs & TLS offsets for all global symbols.
    let n_gsyms = global_syms.entries.len();
    let mut global_sym_vma = vec![0u64; n_gsyms];
    let mut global_sym_shndx = vec![SHN_UNDEF; n_gsyms];
    let mut global_sym_tls_offset = vec![None; n_gsyms];

    for (g_idx, entry) in global_syms.entries.iter().enumerate() {
        match entry.resolution {
            SymResolution::StrongDef(def) | SymResolution::WeakDef(def) => {
                if let Some(sid) = def.sec_id {
                    let si = sid as usize;
                    if (store.secs.sh_flags[si] & SHF_TLS) != 0 || def.st_type == STT_TLS {
                        if gc.live_secs[si] {
                            let toff = sec_tls_offset[si] + def.value;
                            global_sym_tls_offset[g_idx] = Some(toff);
                            global_sym_vma[g_idx] = sec_vma[si] + def.value;
                            global_sym_shndx[g_idx] = sec_out_shndx[si];
                        }
                    } else if merged_strings.is_merged_sec[si] {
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
            SymResolution::SharedDef(_) => {
                // Canonical PLT VMA if an external function has a PLT stub in non-PIC `DynamicExec`!
                if output_kind == OutputKind::DynamicExec
                    && let Some(&plt_idx) = dyn_plan.gsym_to_plt.get(&(g_idx as u32))
                {
                    global_sym_vma[g_idx] = plt_slot_vma(arch, plt_vma, plt_idx);
                }
                global_sym_shndx[g_idx] = SHN_UNDEF;
            }
            _ => {
                if let Some(synth_vma) = resolve_linker_defined_symbol(
                    &entry.name,
                    base_addr,
                    eff_got_sym_vma,
                    dynamic_vma,
                    rw_file_end_vma,
                    cur_vma_end,
                    data_bounds,
                    bss_bounds,
                    preinit_arr_bounds,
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

    // Precompute final VMA & TLS offset for every `InputSymbolTable` entry across active objects.
    let n_isyms = store.syms.len();
    let mut input_sym_vma = vec![0u64; n_isyms];
    let mut input_sym_tls_offset = vec![None; n_isyms];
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
                    if (store.secs.sh_flags[seci] & SHF_TLS) != 0
                        || store.syms.st_type[si] == STT_TLS
                    {
                        if gc.live_secs[seci] {
                            let off_in_sec = if store.syms.st_type[si] == STT_SECTION {
                                0
                            } else {
                                store.syms.st_value[si]
                            };
                            input_sym_tls_offset[si] = Some(sec_tls_offset[seci] + off_in_sec);
                            input_sym_vma[si] = sec_vma[seci] + off_in_sec;
                        }
                    } else if merged_strings.is_merged_sec[seci] {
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
                    input_sym_tls_offset[si] = global_sym_tls_offset[g_idx];
                }
            }
        }
    }

    let entry_vma = if output_kind == OutputKind::SharedLib {
        if !entry_symbol.is_empty()
            && entry_symbol != "_start"
            && let Some(&g_idx) = global_syms.by_name.get(entry_symbol)
        {
            global_sym_vma[g_idx]
        } else {
            0
        }
    } else if entry_symbol.is_empty() {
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
        output_kind,
        base_addr,
        entry_vma,
        phnum,
        segments,
        tls_segment,
        relro_segment,
        interp_bounds,
        dynamic_bounds,
        output_sections,
        placed_chunks,
        sec_vma,
        sec_out_shndx,
        sec_tls_offset,
        merged_str_vma,
        merged_str_out_shndx,
        got_vma,
        got_out_shndx,
        got_plt_vma,
        got_plt_out_shndx,
        plt_vma,
        plt_out_shndx,
        dynamic_vma,
        gnu_hash_vma,
        dynsym_vma,
        dynsym_out_shndx,
        dynstr_vma,
        dynstr_out_shndx,
        rela_dyn_vma,
        rela_plt_vma,
        got_entries: got_entries.to_vec(),
        got_map: got_map.clone(),
        dyn_plan: dyn_plan.clone(),
        reloc_veneer_vma: HashMap::new(),
        veneers_inserted: 0,
        global_sym_vma,
        global_sym_shndx,
        global_sym_tls_offset,
        input_sym_vma,
        input_sym_tls_offset,
        payload_file_end: cur_file_end,
    })
}

pub fn is_linker_defined_symbol(name: &str) -> bool {
    matches!(
        name,
        "_GLOBAL_OFFSET_TABLE_"
            | "_DYNAMIC"
            | "__dso_handle"
            | "__ehdr_start"
            | "__executable_start"
            | "__data_start"
            | "data_start"
            | "__TMC_END__"
            | "__bss_start"
            | "_edata"
            | "_end"
            | "end"
            | "__preinit_array_start"
            | "__preinit_array_end"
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
    base_addr: u64,
    got_vma: u64,
    dynamic_vma: u64,
    rw_file_end_vma: u64,
    end_vma: u64,
    data: Option<(u64, u64, u16)>,
    bss: Option<(u64, u64, u16)>,
    preinit_arr: Option<(u64, u64, u16)>,
    init_arr: Option<(u64, u64, u16)>,
    fini_arr: Option<(u64, u64, u16)>,
    fatbin: Option<(u64, u64, u16)>,
) -> Option<u64> {
    match name {
        "_GLOBAL_OFFSET_TABLE_" => Some(got_vma),
        "_DYNAMIC" => Some(dynamic_vma),
        "__dso_handle" => Some(
            data.map(|d| d.0)
                .or_else(|| (dynamic_vma != 0).then_some(dynamic_vma))
                .unwrap_or(base_addr),
        ),
        "__ehdr_start" | "__executable_start" => Some(base_addr),
        "__data_start" | "data_start" => Some(data.map(|d| d.0).unwrap_or(rw_file_end_vma)),
        "__TMC_END__" | "_edata" => Some(rw_file_end_vma),
        "__bss_start" => Some(bss.map(|b| b.0).unwrap_or(rw_file_end_vma)),
        "_end" | "end" => Some(bss.map(|b| b.1).unwrap_or(end_vma)),
        "__preinit_array_start" => Some(preinit_arr.map(|b| b.0).unwrap_or(rw_file_end_vma)),
        "__preinit_array_end" => Some(preinit_arr.map(|b| b.1).unwrap_or(rw_file_end_vma)),
        "__init_array_start" => Some(init_arr.map(|b| b.0).unwrap_or(rw_file_end_vma)),
        "__init_array_end" => Some(init_arr.map(|b| b.1).unwrap_or(rw_file_end_vma)),
        "__fini_array_start" => Some(fini_arr.map(|b| b.0).unwrap_or(rw_file_end_vma)),
        "__fini_array_end" => Some(fini_arr.map(|b| b.1).unwrap_or(rw_file_end_vma)),
        "__nv_fatbin_start" => Some(fatbin.map(|b| b.0).unwrap_or(0)),
        "__nv_fatbin_end" => Some(fatbin.map(|b| b.1).unwrap_or(0)),
        _ => None,
    }
}
