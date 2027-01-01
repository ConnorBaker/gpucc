//! Exclusive Prefix-Sum Layout via the Power-of-Two Affine Alignment Monoid (`AlignAffine`),
//! Dynamic ELF64 Synthesis (`.interp`, `.gnu.hash`, `.dynsym`, `.dynstr`, `.rela.dyn`, `.rela.plt`,
//! `.plt`, `.dynamic`, `.got`, `.got.plt`, `PT_PHDR`, `PT_INTERP`, `PT_DYNAMIC`, `PT_GNU_RELRO`),
//! ELF Thread-Local Storage (`PT_TLS`: `.tdata` + `.tbss`), Post-`.bss` `.nv_fatbin` High-VMA Segment,
//! and Prefix-Scanned AArch64 `> 128 MiB` Range-Extension Veneers.

use std::ops::Range;

use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::build_id::BuildIdStyle;
use crate::dynlink::{
    build_gnu_hash_section, iplt_entry_vma, plt_slot_vma, plt_total_size, BuiltGnuHash,
    IPLT_ENTRY_SIZE,
};
use crate::elf::*;
use crate::gc_icf::{
    is_gpu_payload_section, is_unwind_metadata_section, x86_64_rip_rel_bias, GcResult, IcfResult,
    MergedStringPool,
};
use crate::ingest::ColumnarStore;
use crate::reloc::{
    aarch64_tlsgd_sequence, reloc_is_any_tls, reloc_is_explicit_branch, reloc_is_none,
    reloc_is_plt_branch, reloc_is_static_tls, reloc_is_tls_got_ie, reloc_needs_got_slot,
    reloc_tls_dyn_kind, x86_64_tlsgd_sequence, x86_64_tlsld_sequence, TlsDynKind, TlsRelax,
    X86TlsCallForm,
};
use crate::sym_resolve::{GlobalSymTable, SymResolution};
use crate::version_script::{
    build_verdef_section, build_verneed_section, versioned_base_name, DynamicList, SymExportPlan,
    VerNeedFile, VerNeedVersion, VersionScript, VersionVerdict, VER_NDX_GLOBAL, VER_NDX_LOCAL,
};

/// The symbol the x86-64 `gnu2` TLS dialect uses for Local-Dynamic accesses: the base of this
/// module's TLS block, defined by the linker.
pub const TLS_MODULE_BASE_SYMBOL: &str = "_TLS_MODULE_BASE_";
const TLS_GET_ADDR_SYMBOL: &str = "__tls_get_addr";
/// Hidden linker-defined bounds of `.rela.iplt` (the `IRELATIVE` relocations a static
/// executable applies to itself at startup).
pub const RELA_IPLT_START_SYMBOL: &str = "__rela_iplt_start";
pub const RELA_IPLT_END_SYMBOL: &str = "__rela_iplt_end";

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
    let fold_tile = |chunk: &[AlignAffine]| -> AlignAffine {
        chunk
            .iter()
            .copied()
            .fold(AlignAffine::identity(), AlignAffine::combine)
    };
    let n_tiles = n.div_ceil(TILE);
    let tile_totals: Vec<AlignAffine> = if n_tiles < 8 {
        items.chunks(TILE).map(fold_tile).collect()
    } else {
        items.par_chunks(TILE).map(fold_tile).collect()
    };

    let mut tile_prefixes = vec![AlignAffine::identity(); n_tiles];
    let mut grand_total = AlignAffine::identity();
    for t in 0..n_tiles {
        tile_prefixes[t] = grand_total;
        grand_total = grand_total.combine(tile_totals[t]);
    }

    let mut prefixes = vec![AlignAffine::identity(); n];
    if n_tiles < 8 {
        for (t, chunk) in items.chunks(TILE).enumerate() {
            let mut acc = tile_prefixes[t];
            for (dst, &m) in prefixes[t * TILE..t * TILE + chunk.len()].iter_mut().zip(chunk) {
                *dst = acc;
                acc = acc.combine(m);
            }
        }
    } else {
        prefixes
            .par_chunks_mut(TILE)
            .zip(items.par_chunks(TILE))
            .zip(tile_prefixes.par_iter())
            .for_each(|((out_chunk, in_chunk), &init)| {
                let mut acc = init;
                for (dst, &m) in out_chunk.iter_mut().zip(in_chunk) {
                    *dst = acc;
                    acc = acc.combine(m);
                }
            });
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
    pub init_symbol: Option<String>,
    pub fini_symbol: Option<String>,
    pub soname: Option<String>,
    pub rpaths: Vec<String>,
    pub dynamic_linker: Option<String>,
    pub veneer_range_bytes: u64,
    pub fatbin_after_bss: bool,
    /// `-z now`: emit `DT_BIND_NOW` / `DF_BIND_NOW` / `DF_1_NOW` and keep `.got.plt` inside RELRO.
    pub bind_now: bool,
    /// `--eh-frame-hdr`: construct `.eh_frame_hdr` and emit `PT_GNU_EH_FRAME`.
    pub eh_frame_hdr: bool,
    /// `--export-dynamic` / `-E`: export all defined non-hidden global/weak symbols of a dynamic
    /// executable / PIE into `.dynsym` + `.gnu.hash`.
    pub export_dynamic: bool,
    /// `-Bsymbolic` / `-Bsymbolic-functions` mode for `-shared` links.
    pub symbolic: SymbolicMode,
    /// `--build-id` style for `.note.gnu.build-id` + `PT_NOTE` synthesis.
    pub build_id: BuildIdStyle,
    /// `--version-script` / `--dynamic-list` / `--exclude-libs` / `-Bsymbolic` decisions per global symbol.
    pub sym_export: SymExportPlan,
    pub version_script: Option<VersionScript>,
    pub dynamic_list: Option<DynamicList>,
    /// Name of the `VER_FLG_BASE` version definition when no `-soname` is given (the output
    /// file name).
    pub base_version_name: String,
    /// `--retain-symbols-file`: the only symbol names kept in `.symtab`.
    pub retain_symbols: Option<FxHashSet<String>>,
    /// Relax General-Dynamic / Local-Dynamic `__tls_get_addr` sequences in executables
    /// (`--no-tls-optimize` keeps their `.got` `tls_index` pairs).
    pub tls_optimize: bool,
    /// `--symbol-ordering-file`: symbol names in priority order. The input sections defining
    /// them are placed first inside their output section, in this order.
    pub symbol_ordering: Vec<String>,
    /// An unresolved strong reference from an input object is an error (the default for
    /// executables; `-z defs` / `--no-undefined` for `-shared`; `--unresolved-symbols=...`).
    /// When `false` it becomes a dynamic import (dynamic outputs) or resolves to 0 (static).
    pub report_unresolved_in_objects: bool,
    /// `--no-allow-shlib-undefined`: an undefined strong symbol of a linked shared library
    /// that no input defines is an error (only for libraries whose `DT_NEEDED` are all linked).
    pub report_unresolved_in_shlibs: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SegmentKind {
    /// Dynamic outputs (`DynamicExec`, `PieExec`, `SharedLib`): `PF_R` `PT_LOAD[0]` at file offset 0.
    RoHeaderData,
    /// `PF_R | PF_X` executable code (`PT_LOAD[0]` in `StaticExec`, `PT_LOAD[1]` in dynamic outputs).
    RxCode,
    /// `PF_R` read-only data in `StaticExec`.
    RoData,
    /// `PF_R | PF_W` writable data (with RELRO prefix + max-page-size split in dynamic outputs).
    RwData,
    /// `PF_R` trailing high-VMA post-`.bss` segment for `.nv_fatbin` & `__nv_relfatbin`, and
    /// for x86-64 `SHF_X86_64_LARGE` read-only data (`.lrodata`).
    RoFatbin,
    /// `PF_R | PF_W` last high-VMA segment for x86-64 `SHF_X86_64_LARGE` writable data
    /// (`.ldata` + `.lbss`), reached only through 64-bit relocations.
    RwLarge,
}

impl SegmentKind {
    pub const fn p_flags(self) -> u32 {
        match self {
            SegmentKind::RxCode => PF_R | PF_X,
            SegmentKind::RoHeaderData | SegmentKind::RoData | SegmentKind::RoFatbin => PF_R,
            SegmentKind::RwData | SegmentKind::RwLarge => PF_R | PF_W,
        }
    }
}

/// Identity of a non-preemptible `STT_GNU_IFUNC` definition of the output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum IfuncKey {
    /// Global symbol index.
    Global(u32),
    /// Input symbol ID of an `STB_LOCAL` IFUNC.
    Local(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IfuncEntry {
    pub key: IfuncKey,
    /// The symbol's address is taken by a relocation that can be satisfied neither through a
    /// `.got` slot nor by an `IRELATIVE` relocation at the place (`adrp`/`add`, `lea`, any
    /// absolute word of a non-PIC output, ...). Its `.iplt` stub then *is* the function's
    /// address for the whole process: the symbol becomes an `STT_FUNC` located at the stub,
    /// so `&f` compares equal everywhere.
    pub canonical: bool,
}

/// Every non-preemptible IFUNC some live relocation references. Entry `i` owns `.iplt` stub
/// `i`, `.igot.plt` slot `i` and one `IRELATIVE` relocation on that slot.
#[derive(Debug, Clone, Default)]
pub struct IfuncPlan {
    pub entries: Vec<IfuncEntry>,
    pub by_key: FxHashMap<IfuncKey, u32>,
}

impl IfuncPlan {
    #[inline]
    pub fn global(&self, gsym_idx: usize) -> Option<(u32, IfuncEntry)> {
        self.lookup(IfuncKey::Global(gsym_idx as u32))
    }

    #[inline]
    pub fn local(&self, sym_id: usize) -> Option<(u32, IfuncEntry)> {
        self.lookup(IfuncKey::Local(sym_id as u32))
    }

    #[inline]
    fn lookup(&self, key: IfuncKey) -> Option<(u32, IfuncEntry)> {
        if self.entries.is_empty() {
            return None;
        }
        self.by_key
            .get(&key)
            .map(|&idx| (idx, self.entries[idx as usize]))
    }
}

/// How a relocation against a non-preemptible IFUNC is satisfied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IfuncRefKind {
    /// `R_*_NONE`: nothing to do.
    None,
    /// Call / jump: branches to the `.iplt` stub.
    Branch,
    /// `.got`-generating with a zero slot addend: reads the `.igot.plt` slot (the resolved
    /// address) unless the symbol is canonical, in which case a regular `.got` slot holds
    /// the `.iplt` stub address.
    Got,
    /// 64-bit absolute word with a zero addend in a writable section of a
    /// position-independent output: an `IRELATIVE` relocation at the place unless the symbol
    /// is canonical.
    AbsWord,
    /// Anything else: forces the symbol canonical.
    Direct,
}

/// Classify the relocation `r_type` (with `.got` slot addend `got_target_addend` and
/// relocation addend `r_addend`) against a non-preemptible IFUNC symbol.
///
/// `&ifunc + addend` with a non-zero addend cannot be an `IRELATIVE` relocation: its
/// `r_addend` is the address `ld.so` *calls*, so the offset would move the resolver's entry
/// point instead of the result. Such a word forces the canonical `.iplt` address.
pub fn classify_ifunc_ref(
    arch: Arch,
    output_kind: OutputKind,
    r_type: u32,
    got_target_addend: i64,
    r_addend: i64,
    sec_is_writable: bool,
) -> IfuncRefKind {
    if reloc_is_none(arch, r_type) {
        IfuncRefKind::None
    } else if reloc_is_explicit_branch(arch, r_type) {
        IfuncRefKind::Branch
    } else if reloc_needs_got_slot(arch, r_type) {
        if got_target_addend == 0 {
            IfuncRefKind::Got
        } else {
            IfuncRefKind::Direct
        }
    } else if output_kind.is_pic_or_dso()
        && sec_is_writable
        && r_addend == 0
        && matches!(
            (arch, r_type),
            (Arch::AArch64, R_AARCH64_ABS64) | (Arch::X86_64, R_X86_64_64)
        )
    {
        IfuncRefKind::AbsWord
    } else {
        IfuncRefKind::Direct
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
    /// AArch64 TLS descriptor (`R_AARCH64_TLSDESC`): this slot is the resolver entry point and
    /// the following `PairTail` slot its argument.
    TlsDescGlobal {
        gsym_idx: u32,
        addend: i64,
    },
    TlsDescLocal {
        obj_id: u32,
        sym_id: u32,
        addend: i64,
    },
    /// General-Dynamic `tls_index`: this slot is the TLS module ID (`DTPMOD64`) and the
    /// following `PairTail` slot the offset inside that module's TLS block (`DTPOFF64`).
    TlsGdGlobal {
        gsym_idx: u32,
        addend: i64,
    },
    TlsGdLocal {
        obj_id: u32,
        sym_id: u32,
        addend: i64,
    },
    /// Local-Dynamic `tls_index` of the output itself: `(module ID, 0)`.
    TlsLdModule,
    /// Second qword of the 16-byte pair that starts at `.got` slot `head_slot`.
    PairTail {
        head_slot: u32,
    },
}

/// Allocate (or reuse) the 16-byte `.got` pair of `key`; `Some(head_slot)` if newly allocated.
fn alloc_got_pair(
    got_entries: &mut Vec<GotKey>,
    got_map: &mut FxHashMap<GotKey, u32>,
    key: GotKey,
) -> Option<u32> {
    if got_map.contains_key(&key) {
        return None;
    }
    let head_slot = got_entries.len() as u32;
    got_entries.push(key);
    got_entries.push(GotKey::PairTail { head_slot });
    got_map.insert(key, head_slot);
    Some(head_slot)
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
            | R_X86_64_GOTTPOFF
            | R_X86_64_TLSGD
            | R_X86_64_TLSLD
            | R_X86_64_GOTPC32_TLSDESC => {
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
    /// `R_AARCH64_COPY` / `R_X86_64_COPY` at the `.bss` slot `copy_slots[slot_idx]`.
    Copy {
        slot_idx: u32,
        dynsym_idx: u32,
    },
    /// `R_AARCH64_TLSDESC` / `R_X86_64_TLSDESC` at the 16-byte `.got` descriptor starting at `slot_idx`:
    /// `dynsym_idx != 0` names the symbol; otherwise `r_addend` is the offset of a
    /// local / hidden symbol inside this module's TLS block.
    TlsDescGotSlot {
        slot_idx: u32,
        dynsym_idx: u32,
        local_sym_id: Option<u32>,
        local_gsym_idx: Option<u32>,
        addend: i64,
    },
    /// `R_X86_64_DTPMOD64` / `R_AARCH64_TLS_DTPMOD` at `.got` slot `slot_idx`
    /// (`dynsym_idx == 0`: this module).
    TlsDtpModGotSlot {
        slot_idx: u32,
        dynsym_idx: u32,
    },
    /// `R_X86_64_DTPOFF64` / `R_AARCH64_TLS_DTPREL` at `.got` slot `slot_idx` (the second
    /// qword of a `tls_index`).
    TlsDtpOffGotSlot {
        slot_idx: u32,
        dynsym_idx: u32,
        addend: i64,
    },
    /// `R_*_IRELATIVE` at `.igot.plt` slot `ifunc_idx` (`r_addend` = the resolver's address).
    IRelativeIgot {
        ifunc_idx: u32,
    },
    /// `R_*_IRELATIVE` at a 64-bit word of a writable section that holds `&ifunc`.
    IRelativeAtSec {
        place_sec_id: u32,
        place_offset: u64,
        ifunc_idx: u32,
    },
}

#[derive(Debug, Clone)]
pub struct DynSymEntryPlan {
    /// Global symbol index (`u32::MAX` for a COPY-relocation alias no input object references).
    pub gsym_idx: u32,
    pub st_name: u32,
    pub st_bind: u8,
    pub st_type: u8,
    pub st_other: u8,
    pub is_defined: bool,
    pub st_size: u64,
    /// `Some(slot)`: the symbol is defined at the `.bss` COPY slot `copy_slots[slot]`.
    pub copy_slot: Option<u32>,
    /// `Some(plt_idx)`: canonical PLT import (`SHN_UNDEF` with `st_value = PLT slot VMA`) whose
    /// address the non-PIC executable took, so `&fn` compares equal in every module.
    pub canonical_plt: Option<u32>,
}

/// A `.bss` slot receiving a `COPY` relocation for a DSO data object referenced directly
/// (non-GOT) by a non-PIC `DynamicExec`.
#[derive(Debug, Clone)]
pub struct CopySlotPlan {
    pub dso_id: u32,
    /// Address of the object inside its DSO (`None` if the export record was not found).
    pub dso_st_value: Option<u64>,
    pub size: u64,
    pub align: u64,
    /// `.dynsym` index named by the `COPY` relocation (the largest symbol at this address).
    pub reloc_dynsym_idx: u32,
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
    VerSymVma,
    VerDefVma,
    VerNeedVma,
}

#[derive(Debug, Clone, Default)]
pub struct DynamicLinkPlan {
    pub interp_bytes: Vec<u8>,
    pub dynstr_bytes: Vec<u8>,
    pub dynsym_entries: Vec<DynSymEntryPlan>, // excludes [0] STN_UNDEF (so index in `.dynsym` is `1 + idx`)
    pub gsym_to_dynsym: FxHashMap<u32, u32>,
    pub gnu_hash: Option<BuiltGnuHash>,
    pub plt_gsyms: Vec<u32>,
    pub gsym_to_plt: FxHashMap<u32, u32>,
    /// Imports whose PLT slot is the canonical function address (`DynamicExec` only).
    pub canonical_plt_gsyms: FxHashSet<u32>,
    pub copy_slots: Vec<CopySlotPlan>,
    pub gsym_to_copy_slot: FxHashMap<u32, u32>,
    pub rela_dyn_plans: Vec<DynRelaPlan>,
    pub relacount: usize,
    pub dyn_tags: Vec<DynTagKind>,
    pub needed_sonames: Vec<String>,
    /// `.gnu.version`: one `u16` per `.dynsym` entry (empty without named version nodes).
    pub versym: Vec<u16>,
    /// Serialized `.gnu.version_d` (`Elf64_Verdef` + `Elf64_Verdaux` records).
    pub verdef_bytes: Vec<u8>,
    /// Number of `Elf64_Verdef` records (`DT_VERDEFNUM`, `.gnu.version_d` `sh_info`).
    pub verdef_count: u32,
    /// Serialized `.gnu.version_r` (`Elf64_Verneed` + `Elf64_Vernaux` records).
    pub verneed_bytes: Vec<u8>,
    /// Number of `Elf64_Verneed` records (`DT_VERNEEDNUM`, `.gnu.version_r` `sh_info`).
    pub verneed_count: u32,
    /// Per global symbol: a data reference from inside the output may be bound by `ld.so` to
    /// another module's definition (so its `.got` slot is filled by a dynamic relocation).
    pub gsym_data_preemptible: Vec<bool>,
    /// Number of `.igot.plt` `IRELATIVE` relocations that end `.rela.plt` (`DT_JMPREL`),
    /// after every `JUMP_SLOT`: all of them when the output has a `.plt`, else 0 (they then
    /// end `.rela.dyn`).
    pub rela_plt_irelative: u32,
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
pub struct NoteSegmentPlan {
    pub file_offset: u64,
    pub vaddr: u64,
    pub size: u64,
    pub align: u64,
}

#[derive(Debug, Clone)]
pub enum ChunkPayload {
    Interp,
    BuildIdNote,
    GnuHash,
    DynSym,
    DynStr,
    VerSym,
    VerDef,
    VerNeed,
    RelaDyn,
    RelaPlt,
    /// Static executables: `.rela.iplt`, the `IRELATIVE` relocations the startup code applies
    /// (`__rela_iplt_start` .. `__rela_iplt_end`).
    RelaIplt,
    Plt,
    /// `.iplt`: one stub per non-preemptible IFUNC.
    Iplt,
    /// `.igot.plt`: one slot per non-preemptible IFUNC (the resolved address).
    IgotPlt,
    Dynamic,
    Got,
    GotPlt,
    EhFrameHdr,
    EhFrame,
    TDataSec(u32),
    InputSec(u32),
    VeneerIsland {
        caller_sec_id: u32,
        /// `true`: placed immediately before `caller_sec_id`; `false`: immediately after it.
        is_pre: bool,
        stubs: Vec<VeneerTarget>,
    },
    MergedStrings,
    BssSec(u32),
    CommonSym(u32),
    /// `.bss` COPY-relocation slot `dyn_plan.copy_slots[idx]`.
    CopyRel(u32),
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
    pub note_segments: Vec<NoteSegmentPlan>,
    pub tls_segment: Option<TlsSegmentPlan>,
    pub relro_segment: Option<RelroSegmentPlan>,
    pub interp_bounds: Option<(u64, u64, u64)>, // (file_off, vma, size)
    pub dynamic_bounds: Option<(u64, u64, u64)>,
    pub eh_frame_hdr_bounds: Option<(u64, u64, u64)>,
    pub eh_frame_vma: u64,
    pub eh_frame_hdr_vma: u64,
    pub eh_frame_bytes: Vec<u8>,
    pub eh_frame_hdr_bytes: Vec<u8>,
    pub build_id: BuildIdStyle,
    pub build_id_file_offset: Option<u64>,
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
    /// Non-preemptible `STT_GNU_IFUNC` symbols and their `.iplt` / `.igot.plt` entries.
    pub ifunc: IfuncPlan,
    pub iplt_vma: u64,
    pub iplt_out_shndx: u16,
    pub igot_vma: u64,
    pub igot_out_shndx: u16,
    /// VMA of the resolver function of each IFUNC entry (the `IRELATIVE` addend). The symbol
    /// itself (`global_sym_vma` / `input_sym_vma`) is located at its `.iplt` stub.
    pub ifunc_resolver_vma: Vec<u64>,
    /// The output contains an `STT_GNU_IFUNC` symbol or an `IRELATIVE` relocation, which only
    /// a GNU-compatible loader understands (`EI_OSABI = ELFOSABI_GNU`).
    pub has_gnu_ifunc: bool,
    /// `GOT` of the x86-64 `GOTOFF64` / `GOTPC32` / `GOTPC64` / `GOT64` / `PLTOFF64`
    /// relocations: the value of `_GLOBAL_OFFSET_TABLE_`.
    pub got_base_vma: u64,
    pub dynamic_vma: u64,
    pub gnu_hash_vma: u64,
    pub dynsym_vma: u64,
    pub dynsym_out_shndx: u16,
    pub dynstr_vma: u64,
    pub dynstr_out_shndx: u16,
    pub rela_dyn_vma: u64,
    pub rela_plt_vma: u64,
    pub versym_vma: u64,
    pub verdef_vma: u64,
    pub verneed_vma: u64,
    /// `--retain-symbols-file`: the only symbol names kept in `.symtab` (`None`: keep all).
    pub retain_symbols: Option<FxHashSet<String>>,
    /// Per global symbol: hidden by a `--version-script` `local:` pattern, so `.symtab` lists
    /// it as `STB_LOCAL` (empty: none).
    pub symtab_force_local: Vec<bool>,
    /// Global symbols defined as `name@@VERSION` (`.symver`): the version `.symtab` appends.
    pub symtab_default_version: FxHashMap<u32, String>,
    /// TLS relocations rewritten to a cheaper access model, keyed by relocation ID.
    pub tls_relax: FxHashMap<u32, TlsRelax>,
    /// x86-64 executables: `R_X86_64_DTPOFF32` in code is a thread-pointer offset, because
    /// every Local-Dynamic base (`__tls_get_addr` call or `_TLS_MODULE_BASE_` descriptor) was
    /// relaxed to yield the thread pointer itself.
    pub tls_dtpoff_as_tpoff: bool,
    pub got_entries: Vec<GotKey>,
    pub got_map: FxHashMap<GotKey, u32>,
    pub dyn_plan: DynamicLinkPlan,
    pub copy_slot_vma: Vec<u64>,
    pub copy_slot_shndx: Vec<u16>,
    pub reloc_veneer_vma: FxHashMap<u32, u64>,
    pub veneers_inserted: usize,
    pub global_sym_vma: Vec<u64>,
    pub global_sym_shndx: Vec<u16>,
    pub global_sym_tls_offset: Vec<Option<u64>>,
    pub input_sym_vma: Vec<u64>,
    pub input_sym_tls_offset: Vec<Option<u64>>,
    pub payload_file_end: u64,
}

type DynStrTable = ElfStrtab;

// ============================================================
// Section Classification & Layout Construction
// ============================================================
fn is_fatbin_high_section(name: &str) -> bool {
    name == ".nv_fatbin" || name.starts_with(".nv_fatbin.") || name == "__nv_relfatbin"
}

/// `true` for an x86-64 large-model data section (`-mcmodel=medium` / `large`: `.lrodata`,
/// `.ldata`, `.lbss`), which lives in a far post-`.bss` segment. Large *code* and large TLS
/// stay with their small-model counterparts (any placement is valid for 64-bit addressing).
#[inline]
pub fn is_x86_64_large_data_section(arch: Arch, sh_flags: u64) -> bool {
    arch == Arch::X86_64
        && (sh_flags & SHF_X86_64_LARGE) != 0
        && (sh_flags & (SHF_EXECINSTR | SHF_TLS)) == 0
}

fn classify_input_section(
    arch: Arch,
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

    if is_x86_64_large_data_section(arch, sh_flags) && sh_type != SHT_NOTE {
        return if sh_type == SHT_NOBITS {
            (SegmentKind::RwLarge, ".lbss".to_string(), 25)
        } else if (sh_flags & SHF_WRITE) != 0 {
            (SegmentKind::RwLarge, ".ldata".to_string(), 22)
        } else {
            // Ahead of `.nv_fatbin` (rank 30) in the read-only post-`.bss` segment.
            (SegmentKind::RoFatbin, ".lrodata".to_string(), 29)
        };
    }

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
        (ro_seg, ".gpu_ptx".to_string(), 20)
    } else if is_gpu_payload_section(name) {
        (ro_seg, ".gpu_fatbin".to_string(), 20)
    } else if name == ".gcc_except_table" || name.starts_with(".gcc_except_table.") {
        (ro_seg, ".gcc_except_table".to_string(), 19)
    } else if is_unwind_metadata_section(name, sh_type) {
        (ro_seg, ".eh_frame".to_string(), 18)
    } else {
        (ro_seg, ".rodata".to_string(), 16)
    }
}

/// `ld.so` can only apply a load-time relocation to memory mapped `PF_W` (the `RwData` and
/// `RwLarge` segments, including the RELRO prefix, which is write-protected only after
/// relocation).
fn section_is_load_time_writable(
    arch: Arch,
    is_dynamic: bool,
    name: &str,
    sh_type: u32,
    sh_flags: u64,
) -> bool {
    matches!(
        classify_input_section(arch, name, sh_type, sh_flags, is_dynamic, false).0,
        SegmentKind::RwData | SegmentKind::RwLarge
    )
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
    /// `--symbol-ordering-file` priority (`u32::MAX`: unranked). Ranked chunks precede the
    /// unranked ones of the same output section.
    order_prio: u32,
    sort_key: (u32, u32, u8),
    payload: ChunkPayload,
}

const UNRANKED: u32 = u32::MAX;

/// GNU `ld` `SORT_BY_INIT_PRIORITY` key for `.init_array*`, `.fini_array*`, `.preinit_array*`,
/// `.ctors*`, and `.dtors*` input sections:
/// - `.init_array.<N>` / `.fini_array.<N>` / `.preinit_array.<N>` -> ascending `0..=65535`
/// - `.ctors.<M>` / `.dtors.<M>` -> `65535 - M` (`0..=65535`)
/// - Unprioritized `.init_array` / `.fini_array` / `.preinit_array` / `.ctors` / `.dtors` -> `UNRANKED` (`u32::MAX`)
#[inline]
fn init_fini_priority_key(name: &str) -> u32 {
    if let Some(rest) = name
        .strip_prefix(".init_array.")
        .or_else(|| name.strip_prefix(".fini_array."))
        .or_else(|| name.strip_prefix(".preinit_array."))
    {
        return rest
            .trim()
            .parse::<u16>()
            .map(u32::from)
            .unwrap_or(u32::from(u16::MAX));
    }
    if let Some(rest) = name
        .strip_prefix(".ctors.")
        .or_else(|| name.strip_prefix(".dtors."))
    {
        return rest
            .trim()
            .parse::<u16>()
            .map(|m| u32::from(u16::MAX - m))
            .unwrap_or(u32::from(u16::MAX));
    }
    UNRANKED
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

/// 64-bit TP-relative offset GNU `ld.bfd` writes into an Initial-Exec `.got` slot (`GOTTPREL` /
/// `GOTTPOFF`) for an unsatisfied weak undefined TLS symbol in a static executable:
/// - With `PT_TLS`: BFD evaluates `tpoff(S = 0)`:
///   * AArch64 (Variant I): `align_up(16, tls.align) - tls.vaddr + addend`
///   * x86-64 (Variant II): `-(tls.vaddr + align_up(tls.memsz, tls.align)) + addend`
/// - Without `PT_TLS`: `0 + addend` (avoiding GNU `ld.bfd`'s null-`tls_sec` crash on AArch64).
#[inline]
pub fn compute_weak_undef_static_tls_tprel(
    arch: Arch,
    tls: Option<&TlsSegmentPlan>,
    addend: i64,
) -> i64 {
    match (arch, tls) {
        (Arch::AArch64, Some(t)) => (align_up(16, t.align) as i64)
            .wrapping_sub(t.vaddr as i64)
            .wrapping_add(addend),
        (Arch::X86_64, Some(t)) => {
            addend.wrapping_sub((t.vaddr + align_up(t.memsz, t.align)) as i64)
        }
        (_, None) => addend,
    }
}

/// Immediate TP-relative offset for Local-Exec (`TLSLE` / `TPOFF32`) and relaxed Local-Exec
/// (`GdToLe` / `DescToLe`) relocations against an unsatisfied weak undefined TLS symbol in a
/// static executable:
/// - AArch64: `0 + addend` (clamped non-negative for unsigned 24/32-bit `ADD`/`MOVZ`, matching GNU `ld.bfd`).
/// - x86-64: `compute_weak_undef_static_tls_tprel` when it fits in signed 32 bits (matching GNU `ld.bfd`),
///   else `addend`.
#[inline]
pub fn compute_weak_undef_static_tls_le_tprel(
    arch: Arch,
    tls: Option<&TlsSegmentPlan>,
    addend: i64,
) -> i64 {
    match arch {
        Arch::AArch64 => addend.max(0),
        Arch::X86_64 => {
            let v = compute_weak_undef_static_tls_tprel(arch, tls, addend);
            if i32::try_from(v).is_ok() {
                v
            } else {
                addend
            }
        }
    }
}

fn is_global_sym_preemptible(
    output_kind: OutputKind,
    res: &SymResolution,
    sym_name: &str,
    for_call: bool,
) -> bool {
    if !output_kind.is_dynamic() || is_synthesized_linker_symbol(sym_name, res) {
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
                matches!(def.st_type, STT_FUNC | STT_GNU_IFUNC)
            } else {
                true
            }
        }
        SymResolution::CommonDef { .. } => output_kind == OutputKind::SharedLib,
        SymResolution::Bottom | SymResolution::DuplicateError { .. } => false,
    }
}

/// Find every non-preemptible `STT_GNU_IFUNC` definition a live relocation references and
/// decide which of them need a canonical address (see [`IfuncEntry::canonical`]).
#[allow(clippy::too_many_arguments)]
fn plan_ifuncs(
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    gc: &GcResult,
    merged_strings: &MergedStringPool,
    icf: &IcfResult,
    arch: Arch,
    output_kind: OutputKind,
    sym_export: &SymExportPlan,
) -> IfuncPlan {
    let mut plan = IfuncPlan::default();
    // Fast exit: no IFUNC symbol anywhere (the overwhelmingly common link).
    let any_ifunc = (0..store.objs.len()).any(|obj_id| {
        store.objs.active[obj_id] && {
            let (s_start, s_end) = store.objs.sym_range[obj_id];
            (s_start..s_end).any(|s| store.syms.st_type[s as usize] == STT_GNU_IFUNC)
        }
    });
    if !any_ifunc {
        return plan;
    }
    let is_dynamic = output_kind.is_dynamic();

    for (sec_id, &is_live) in gc.live_secs.iter().enumerate() {
        if !is_live
            || merged_strings.is_merged_sec[sec_id]
            || icf.canonical_sec[sec_id] != sec_id as u32
            || is_unwind_metadata_section(&store.secs.name[sec_id], store.secs.sh_type[sec_id])
        {
            continue;
        }
        let caller_bytes = &store.secs.data[sec_id];
        let caller_is_exec = (store.secs.sh_flags[sec_id] & SHF_EXECINSTR) != 0;
        let sec_is_writable = section_is_load_time_writable(
            arch,
            is_dynamic,
            &store.secs.name[sec_id],
            store.secs.sh_type[sec_id],
            store.secs.sh_flags[sec_id],
        );
        let (r_start, r_end) = store.secs.reloc_range[sec_id];
        for rel_id in r_start..r_end {
            let ri = rel_id as usize;
            let sym_id = store.relocs.sym_id[ri] as usize;
            let key = if store.syms.st_bind[sym_id] == STB_LOCAL {
                if store.syms.st_type[sym_id] != STT_GNU_IFUNC
                    || store.syms.sec_id[sym_id].is_none()
                {
                    continue;
                }
                IfuncKey::Local(sym_id as u32)
            } else {
                let sname = store.syms.name[sym_id].as_str();
                let Some(&g_idx) = global_syms.by_name.get(sname) else {
                    continue;
                };
                let res = &global_syms.entries[g_idx].resolution;
                let (SymResolution::StrongDef(def) | SymResolution::WeakDef(def)) = *res else {
                    continue;
                };
                if def.st_type != STT_GNU_IFUNC
                    || def.sec_id.is_none()
                    || (!sym_export.binds_locally(g_idx)
                        && is_global_sym_preemptible(output_kind, res, sname, true))
                {
                    continue;
                }
                IfuncKey::Global(g_idx as u32)
            };
            let r_type = store.relocs.r_type[ri];
            let (got_target_addend, _) = decompose_got_addend(
                arch,
                caller_is_exec,
                caller_bytes,
                store.relocs.r_offset[ri],
                r_type,
                store.relocs.r_addend[ri],
            );
            let kind = classify_ifunc_ref(
                arch,
                output_kind,
                r_type,
                got_target_addend,
                store.relocs.r_addend[ri],
                sec_is_writable,
            );
            if kind == IfuncRefKind::None {
                continue;
            }
            let idx = *plan.by_key.entry(key).or_insert_with(|| {
                plan.entries.push(IfuncEntry {
                    key,
                    canonical: false,
                });
                (plan.entries.len() - 1) as u32
            });
            if kind == IfuncRefKind::Direct {
                plan.entries[idx as usize].canonical = true;
            }
        }
    }
    plan
}

/// Allocate (or reuse) the `.plt` stub of `g_idx`, returning its PLT index.
fn alloc_plt_slot(
    plt_gsyms: &mut Vec<u32>,
    gsym_to_plt: &mut FxHashMap<u32, u32>,
    g_idx: u32,
) -> u32 {
    *gsym_to_plt.entry(g_idx).or_insert_with(|| {
        let plt_idx = plt_gsyms.len() as u32;
        plt_gsyms.push(g_idx);
        plt_idx
    })
}

/// Alignment of the `.bss` COPY slot for a DSO object at `st_value` (inside a DSO section aligned
/// to `sec_align`, `0` if unknown). The object's true alignment always divides `st_value`, so the
/// lowest set bit of `st_value` is sufficient; the section alignment caps the over-estimate.
fn copy_slot_align(st_value: Option<u64>, sec_align: u64, size: u64) -> u64 {
    let known_sec_align = sec_align.is_power_of_two().then_some(sec_align);
    match st_value {
        Some(v) if v != 0 => {
            let natural = 1u64 << v.trailing_zeros();
            natural.min(known_sec_align.unwrap_or(0x1_0000))
        }
        _ => known_sec_align.unwrap_or_else(|| normalize_pow2_align(size).min(16)),
    }
}

/// Which TLS relocations of an executable are rewritten to Local-Exec / Initial-Exec.
#[derive(Debug, Clone, Default)]
pub struct TlsRelaxPlan {
    pub by_reloc: FxHashMap<u32, TlsRelax>,
    /// See [`LinkLayout::tls_dtpoff_as_tpoff`].
    pub dtpoff_as_tpoff: bool,
}

/// Where the thread-local symbol of a relocation lives, as far as relaxation is concerned.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TlsBinding {
    /// Defined by this (executable) output: its thread-pointer offset is a link-time constant.
    ThisOutput,
    /// Imported through `.dynsym`: its thread-pointer offset is a `TPOFF64` `.got` slot.
    Import,
    Unknown,
}

/// Decide, before any `.got` / PLT allocation, which TLS access sequences of an executable are
/// relaxed (GNU `ld`'s TLS transitions). A shared library relaxes nothing: its TLS block may
/// be allocated dynamically.
///
/// - x86-64 `gnu2` descriptors are always relaxed (Local-Exec for the executable's own TLS,
///   Initial-Exec for an imported symbol), like GNU `ld`.
/// - A General-Dynamic sequence is relaxed when it has the canonical compiler-generated shape
///   and `tls_optimize` is on; any other shape keeps its `tls_index` `.got` pair and its call.
/// - x86-64 Local-Dynamic is relaxed only if *every* `R_X86_64_TLSLD` site is canonical,
///   because the meaning of each `R_X86_64_DTPOFF32` depends on what the base sequences yield.
#[allow(clippy::too_many_arguments)]
fn plan_tls_relaxations(
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    gc: &GcResult,
    merged_strings: &MergedStringPool,
    icf: &IcfResult,
    arch: Arch,
    output_kind: OutputKind,
    tls_optimize: bool,
) -> TlsRelaxPlan {
    let mut plan = TlsRelaxPlan::default();
    if !output_kind.is_executable() {
        return plan;
    }
    let is_dynamic = output_kind.is_dynamic();
    let binding = |sym_id: usize| -> TlsBinding {
        if store.syms.st_bind[sym_id] == STB_LOCAL {
            return if store.syms.sec_id[sym_id].is_some() {
                TlsBinding::ThisOutput
            } else {
                TlsBinding::Unknown
            };
        }
        let sname = store.syms.name[sym_id].as_str();
        let Some(&g_idx) = global_syms.by_name.get(sname) else {
            return TlsBinding::Unknown;
        };
        match global_syms.entries[g_idx].resolution {
            SymResolution::StrongDef(_) | SymResolution::WeakDef(_) => TlsBinding::ThisOutput,
            _ if sname == TLS_MODULE_BASE_SYMBOL => TlsBinding::ThisOutput,
            SymResolution::WeakUndefined { .. } if !is_dynamic => TlsBinding::ThisOutput,
            SymResolution::SharedDef(_) | SymResolution::WeakUndefined { .. } if is_dynamic => {
                TlsBinding::Import
            }
            _ => TlsBinding::Unknown,
        }
    };
    // Is `rel_id` (inside `..r_end`) the `__tls_get_addr` call relocation at `want_off`?
    let is_tls_get_addr_call = |rel_id: u32, r_end: u32, want_off: u64, form: X86TlsCallForm| {
        rel_id < r_end && {
            let ri = rel_id as usize;
            store.relocs.r_offset[ri] == want_off
                && form.accepts_reloc(store.relocs.r_type[ri])
                && store.syms.name[store.relocs.sym_id[ri] as usize] == TLS_GET_ADDR_SYMBOL
        }
    };

    let mut ld_sites: Vec<u32> = Vec::new();
    let mut all_ld_canonical = true;
    for (sec_id, &is_live) in gc.live_secs.iter().enumerate() {
        if !is_live
            || merged_strings.is_merged_sec[sec_id]
            || icf.canonical_sec[sec_id] != sec_id as u32
        {
            continue;
        }
        let data = &store.secs.data[sec_id];
        let is_code = (store.secs.sh_flags[sec_id] & SHF_EXECINSTR) != 0;
        let (r_start, r_end) = store.secs.reloc_range[sec_id];
        for rel_id in r_start..r_end {
            let ri = rel_id as usize;
            let r_type = store.relocs.r_type[ri];
            let r_offset = store.relocs.r_offset[ri];
            let sym_id = store.relocs.sym_id[ri] as usize;
            match (arch, r_type) {
                (Arch::X86_64, R_X86_64_GOTPC32_TLSDESC | R_X86_64_TLSDESC_CALL) => {
                    match binding(sym_id) {
                        TlsBinding::ThisOutput => {
                            plan.by_reloc.insert(rel_id, TlsRelax::DescToLe);
                        }
                        TlsBinding::Import => {
                            plan.by_reloc.insert(rel_id, TlsRelax::DescToIe);
                        }
                        TlsBinding::Unknown => {}
                    }
                }
                (Arch::X86_64, R_X86_64_TLSGD) if tls_optimize && is_code => {
                    let Some((form, call_off)) = x86_64_tlsgd_sequence(data, r_offset) else {
                        continue;
                    };
                    if !is_tls_get_addr_call(rel_id + 1, r_end, call_off, form) {
                        continue;
                    }
                    let relax = match binding(sym_id) {
                        TlsBinding::ThisOutput => TlsRelax::GdToLe,
                        TlsBinding::Import => TlsRelax::GdToIe,
                        TlsBinding::Unknown => continue,
                    };
                    plan.by_reloc.insert(rel_id, relax);
                    plan.by_reloc.insert(rel_id + 1, TlsRelax::SkipCall);
                }
                (Arch::X86_64, R_X86_64_TLSLD) => {
                    let canonical = tls_optimize
                        && is_code
                        && x86_64_tlsld_sequence(data, r_offset).is_some_and(|(form, off)| {
                            is_tls_get_addr_call(rel_id + 1, r_end, off, form)
                        });
                    if canonical {
                        ld_sites.push(rel_id);
                    } else {
                        all_ld_canonical = false;
                    }
                }
                (Arch::AArch64, R_AARCH64_TLSGD_ADR_PAGE21) if tls_optimize && is_code => {
                    // `adrp` + `add` + `bl __tls_get_addr` as three consecutive relocations.
                    if rel_id + 2 >= r_end {
                        continue;
                    }
                    let relax = match binding(sym_id) {
                        TlsBinding::ThisOutput => TlsRelax::GdToLe,
                        TlsBinding::Import => TlsRelax::GdToIe,
                        TlsBinding::Unknown => continue,
                    };
                    let (add_ri, call_ri) = (ri + 1, ri + 2);
                    let is_gd_sequence = store.relocs.r_type[add_ri] == R_AARCH64_TLSGD_ADD_LO12_NC
                        && store.relocs.r_offset[add_ri] == r_offset + 4
                        && store.relocs.sym_id[add_ri] as usize == sym_id
                        && store.relocs.r_addend[add_ri] == store.relocs.r_addend[ri]
                        && store.relocs.r_type[call_ri] == R_AARCH64_CALL26
                        && store.relocs.r_offset[call_ri] == r_offset + 8
                        && store.syms.name[store.relocs.sym_id[call_ri] as usize]
                            == TLS_GET_ADDR_SYMBOL
                        && aarch64_tlsgd_sequence(data, r_offset);
                    if is_gd_sequence {
                        plan.by_reloc.insert(rel_id, relax);
                        plan.by_reloc.insert(rel_id + 1, relax);
                        plan.by_reloc.insert(rel_id + 2, TlsRelax::SkipCall);
                    }
                }
                _ => {}
            }
        }
    }
    if arch == Arch::X86_64 && tls_optimize && all_ld_canonical {
        for rel_id in ld_sites {
            plan.by_reloc.insert(rel_id, TlsRelax::LdToLe);
            plan.by_reloc.insert(rel_id + 1, TlsRelax::SkipCall);
        }
        plan.dtpoff_as_tpoff = true;
    }
    plan
}

fn is_eh_abs32_reloc(arch: Arch, r_type: u32) -> bool {
    matches!(
        (arch, r_type),
        (Arch::X86_64, R_X86_64_32 | R_X86_64_32S) | (Arch::AArch64, R_AARCH64_ABS32)
    )
}

fn eh_reloc_kind_from_elf(arch: Arch, r_type: u32) -> Option<gpucc_ehframe::EhRelocKind> {
    match (arch, r_type) {
        (Arch::AArch64, R_AARCH64_PREL32 | R_AARCH64_ABS32)
        | (Arch::X86_64, R_X86_64_PC32 | R_X86_64_PLT32 | R_X86_64_32 | R_X86_64_32S) => {
            Some(gpucc_ehframe::EhRelocKind::Pc32)
        }
        (Arch::AArch64, R_AARCH64_PREL64) | (Arch::X86_64, R_X86_64_PC64) => {
            Some(gpucc_ehframe::EhRelocKind::Pc64)
        }
        (Arch::AArch64, R_AARCH64_ABS64) | (Arch::X86_64, R_X86_64_64) => {
            Some(gpucc_ehframe::EhRelocKind::Abs64)
        }
        _ => None,
    }
}

/// Upgrade 4-byte absolute `DW_EH_PE_udata4` (`0x03`) / `DW_EH_PE_sdata4` (`0x0b`) CIE pointer
/// encodings (emitted by `g++ -fno-pie` on x86-64 with `R_X86_64_32` / `R_X86_64_32S`) to
/// `DW_EH_PE_pcrel | DW_EH_PE_sdata4` (`0x1b`, preserving `DW_EH_PE_indirect`), matching the
/// `EhRelocKind::Pc32` relocation rewrite with identical 4-byte field widths.
fn normalize_eh_frame_abs32_section<'a>(
    arch: Arch,
    store: &'a ColumnarStore,
    sid: u32,
    parsed_opt: Option<&gpucc_ehframe::ParsedEhFrame>,
) -> std::borrow::Cow<'a, [u8]> {
    let si = sid as usize;
    let data = store.secs.data[si].as_slice();
    let (r_start, r_end) = store.secs.reloc_range[si];
    let has_abs32 = (r_start..r_end)
        .any(|rel_id| is_eh_abs32_reloc(arch, store.relocs.r_type[rel_id as usize]));
    if !has_abs32 {
        return std::borrow::Cow::Borrowed(data);
    }
    let owned_parsed;
    let parsed = match parsed_opt {
        Some(p) => p,
        None => {
            let Ok(p) = gpucc_ehframe::parse_eh_frame(data, 0, 1) else {
                return std::borrow::Cow::Borrowed(data);
            };
            owned_parsed = p;
            &owned_parsed
        }
    };
    let abs32_offsets: FxHashSet<u64> = (r_start..r_end)
        .filter_map(|rel_id| {
            let ri = rel_id as usize;
            is_eh_abs32_reloc(arch, store.relocs.r_type[ri]).then_some(store.relocs.r_offset[ri])
        })
        .collect();

    let mut patched = data.to_vec();
    for (cie_idx, cie) in parsed.cies.iter().enumerate() {
        if !cie.has_augmentation_data {
            continue;
        }
        let id_off = if read_u32_le(data, cie.offset).ok() == Some(u32::MAX) {
            cie.offset + 12
        } else {
            cie.offset + 4
        };
        let mut pos = id_off + 4;
        let Some(&version) = data.get(pos) else {
            continue;
        };
        pos += 1 + cie.augmentation.len() + 1;
        if version == 4 {
            pos += 2;
        }
        if cie.augmentation.as_bytes().starts_with(b"eh") {
            pos += 8;
        }
        if gpucc_ehframe::leb128::read_uleb128(data, &mut pos).is_err()
            || gpucc_ehframe::leb128::read_sleb128(data, &mut pos).is_err()
        {
            continue;
        }
        if version == 1 {
            pos += 1;
        } else if gpucc_ehframe::leb128::read_uleb128(data, &mut pos).is_err() {
            continue;
        }
        let Ok(aug_len) = gpucc_ehframe::leb128::read_uleb128(data, &mut pos) else {
            continue;
        };
        let aug_end = pos.saturating_add(aug_len as usize).min(cie.offset + cie.size);

        for &ch in &cie.augmentation.as_bytes()[1..] {
            if pos >= aug_end {
                break;
            }
            match ch {
                b'R' => {
                    let enc = patched[pos];
                    if (enc & 0x70) == 0x00
                        && matches!(enc & 0x0f, 0x03 | 0x0b)
                        && parsed
                            .fdes
                            .iter()
                            .filter(|f| f.cie_index == cie_idx)
                            .all(|f| abs32_offsets.contains(&(f.pc_begin_offset as u64)))
                    {
                        patched[pos] = (enc & 0x80) | 0x1b;
                    }
                    pos += 1;
                }
                b'L' => {
                    let enc = patched[pos];
                    if (enc & 0x70) == 0x00
                        && matches!(enc & 0x0f, 0x03 | 0x0b)
                        && parsed
                            .fdes
                            .iter()
                            .filter(|f| f.cie_index == cie_idx)
                            .all(|f| {
                                f.lsda_offset.is_none_or(|lo| {
                                    abs32_offsets.contains(&(lo as u64))
                                        || data.get(lo..lo + 4) == Some(&[0, 0, 0, 0])
                                })
                            })
                    {
                        patched[pos] = (enc & 0x80) | 0x1b;
                    }
                    pos += 1;
                }
                b'P' => {
                    let enc = patched[pos];
                    let Ok(Some(ptr_sz)) = gpucc_ehframe::leb128::encoded_pointer_size(enc) else {
                        break;
                    };
                    let field = pos + 1;
                    if field + ptr_sz > aug_end {
                        break;
                    }
                    if (enc & 0x70) == 0x00
                        && matches!(enc & 0x0f, 0x03 | 0x0b)
                        && (abs32_offsets.contains(&(field as u64))
                            || data.get(field..field + 4) == Some(&[0, 0, 0, 0]))
                    {
                        patched[pos] = (enc & 0x80) | 0x1b;
                    }
                    pos = field + ptr_sz;
                }
                b'S' | b'B' | b'G' => {}
                _ => break,
            }
        }
    }
    std::borrow::Cow::Owned(patched)
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum PreEhTargetKey {
    SectionOffset { canon_sec: u32, offset: i64 },
    Common { gsym_idx: u32, addend: i64 },
    ExternalOrSynth { gsym_idx: u32, addend: i64 },
    Abs(u64),
}

struct CoalescedEhPrePlan {
    /// Live input `.eh_frame` sections `(sec_id, is_terminator_only)` in link-line order.
    eh_sec_info: Vec<(u32, bool)>,
    /// Per-`sec_id` sorted record byte ranges `(cie/fde)` that survive GC/ICF filtering.
    kept_ranges_by_sec: FxHashMap<u32, Vec<Range<u64>>>,
    eh_frame_sh_type: u32,
    eh_frame_size: u64,
    eh_hdr_size: u64,
}

#[allow(clippy::too_many_arguments)]
fn classify_pre_eh_reloc_target(
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    gc: &GcResult,
    merged_strings: &MergedStringPool,
    icf: &IcfResult,
    sym_id: usize,
    r_addend: i64,
) -> Result<PreEhTargetKey, gpucc_ehframe::RelocTarget> {
    if store.syms.st_bind[sym_id] == STB_LOCAL {
        if let Some(tsec) = store.syms.sec_id[sym_id] {
            let ti = tsec as usize;
            if !gc.live_secs[ti] || store.secs.discarded[ti] {
                Err(gpucc_ehframe::RelocTarget::GcDiscarded)
            } else if (store.secs.sh_flags[ti] & SHF_EXECINSTR) != 0 && icf.canonical_sec[ti] != tsec
            {
                Err(gpucc_ehframe::RelocTarget::IcfFolded)
            } else if merged_strings.is_merged_sec[ti] {
                let off =
                    merged_strings.lookup_sec_offset(tsec, store.syms.st_value[sym_id]) as i64;
                Ok(PreEhTargetKey::SectionOffset {
                    canon_sec: u32::MAX,
                    offset: off.wrapping_add(r_addend),
                })
            } else {
                Ok(PreEhTargetKey::SectionOffset {
                    canon_sec: icf.canonical_sec[ti],
                    offset: (store.syms.st_value[sym_id] as i64).wrapping_add(r_addend),
                })
            }
        } else if store.syms.st_shndx[sym_id] == SHN_ABS {
            Ok(PreEhTargetKey::Abs(
                (store.syms.st_value[sym_id] as i64).wrapping_add(r_addend) as u64,
            ))
        } else {
            Err(gpucc_ehframe::RelocTarget::GcDiscarded)
        }
    } else {
        let sname = store.syms.name[sym_id].as_str();
        let Some(&g_idx) = global_syms.by_name.get(sname) else {
            return Err(gpucc_ehframe::RelocTarget::GcDiscarded);
        };
        match global_syms.entries[g_idx].resolution {
            SymResolution::StrongDef(def) | SymResolution::WeakDef(def) => {
                if let Some(tsec) = def.sec_id {
                    let ti = tsec as usize;
                    if !gc.live_secs[ti] || store.secs.discarded[ti] {
                        Err(gpucc_ehframe::RelocTarget::GcDiscarded)
                    } else if (store.secs.sh_flags[ti] & SHF_EXECINSTR) != 0
                        && icf.canonical_sec[ti] != tsec
                    {
                        Err(gpucc_ehframe::RelocTarget::IcfFolded)
                    } else if merged_strings.is_merged_sec[ti] {
                        let off = merged_strings.lookup_sec_offset(tsec, def.value) as i64;
                        Ok(PreEhTargetKey::SectionOffset {
                            canon_sec: u32::MAX,
                            offset: off.wrapping_add(r_addend),
                        })
                    } else {
                        Ok(PreEhTargetKey::SectionOffset {
                            canon_sec: icf.canonical_sec[ti],
                            offset: (def.value as i64).wrapping_add(r_addend),
                        })
                    }
                } else {
                    Ok(PreEhTargetKey::Abs(
                        (def.value as i64).wrapping_add(r_addend) as u64,
                    ))
                }
            }
            SymResolution::CommonDef { .. } => {
                if gc.live_commons[g_idx] {
                    Ok(PreEhTargetKey::Common {
                        gsym_idx: g_idx as u32,
                        addend: r_addend,
                    })
                } else {
                    Err(gpucc_ehframe::RelocTarget::GcDiscarded)
                }
            }
            SymResolution::WeakUndefined { .. } | SymResolution::Bottom
                if !is_linker_defined_symbol(sname) =>
            {
                Err(gpucc_ehframe::RelocTarget::GcDiscarded)
            }
            _ => Ok(PreEhTargetKey::ExternalOrSynth {
                gsym_idx: g_idx as u32,
                addend: r_addend,
            }),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn try_plan_coalesced_eh_frame(
    arch: Arch,
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    gc: &GcResult,
    merged_strings: &MergedStringPool,
    icf: &IcfResult,
    want_eh_frame_hdr: bool,
) -> Result<Option<CoalescedEhPrePlan>, LinkError> {
    let mut eh_sec_ids: Vec<u32> = (0..store.secs.len() as u32)
        .filter(|&sid| {
            let si = sid as usize;
            gc.live_secs[si]
                && is_unwind_metadata_section(&store.secs.name[si], store.secs.sh_type[si])
        })
        .collect();
    if eh_sec_ids.is_empty() {
        return Ok(None);
    }
    eh_sec_ids.sort_unstable_by_key(|&sid| {
        (
            store.secs.obj_id[sid as usize],
            store.secs.orig_shndx[sid as usize],
        )
    });

    let mut eh_frame_sh_type = SHT_PROGBITS;
    let mut any_input_terminator = false;
    let mut eh_sec_info: Vec<(u32, bool)> = Vec::with_capacity(eh_sec_ids.len());
    let mut key_to_synth_addr: FxHashMap<PreEhTargetKey, u64> = FxHashMap::default();
    let mut next_synth_addr: u64 = 0x0010_0000;
    let mut per_sec_relocs: Vec<Vec<gpucc_ehframe::EhInputReloc>> =
        Vec::with_capacity(eh_sec_ids.len());
    let mut per_sec_bytes: Vec<std::borrow::Cow<'_, [u8]>> =
        Vec::with_capacity(eh_sec_ids.len());
    let mut kept_ranges_by_sec: FxHashMap<u32, Vec<Range<u64>>> = FxHashMap::default();

    for &sid in &eh_sec_ids {
        let si = sid as usize;
        if store.secs.sh_type[si] == SHT_X86_64_UNWIND {
            eh_frame_sh_type = SHT_X86_64_UNWIND;
        }
        let Ok(parsed) = gpucc_ehframe::parse_eh_frame(&store.secs.data[si], 0, 1) else {
            // Fallback to raw section emission if an input contains non-DWARF synthetic bytes.
            return Ok(None);
        };
        if parsed.terminator.is_some() {
            any_input_terminator = true;
        }
        let is_term_only =
            parsed.fdes.is_empty() && parsed.cies.is_empty() && parsed.terminator.is_some();
        eh_sec_info.push((sid, is_term_only));
        per_sec_bytes.push(normalize_eh_frame_abs32_section(
            arch,
            store,
            sid,
            Some(&parsed),
        ));

        let (r_start, r_end) = store.secs.reloc_range[si];
        let mut rels = Vec::with_capacity((r_end - r_start) as usize);
        for rel_id in r_start..r_end {
            let ri = rel_id as usize;
            let r_type = store.relocs.r_type[ri];
            if reloc_is_none(arch, r_type) {
                continue;
            }
            let Some(kind) = eh_reloc_kind_from_elf(arch, r_type) else {
                return Err(LinkError::UnsupportedReloc {
                    arch,
                    object: store.objs.name[store.secs.obj_id[si] as usize].clone(),
                    section: store.secs.name[si].clone(),
                    r_type,
                });
            };
            let sym_id = store.relocs.sym_id[ri] as usize;
            let r_addend = store.relocs.r_addend[ri];
            let target = match classify_pre_eh_reloc_target(
                store,
                global_syms,
                gc,
                merged_strings,
                icf,
                sym_id,
                r_addend,
            ) {
                Ok(key) => {
                    let addr = *key_to_synth_addr.entry(key).or_insert_with(|| {
                        let a = next_synth_addr;
                        next_synth_addr += 16;
                        a
                    });
                    gpucc_ehframe::RelocTarget::Address(addr)
                }
                Err(discarded) => discarded,
            };
            rels.push(gpucc_ehframe::EhInputReloc {
                offset: store.relocs.r_offset[ri],
                kind,
                target,
            });
        }

        // Identify surviving FDEs and their referenced CIEs so relocation scanning ignores
        // personalities/LSDAs of dead or ICF-folded functions.
        let mut cie_used = vec![false; parsed.cies.len()];
        let mut ranges = Vec::new();
        for fde in &parsed.fdes {
            let pc_off = fde.pc_begin_offset as u64;
            let fde_alive = rels
                .iter()
                .find(|r| r.offset == pc_off)
                .is_some_and(|r| matches!(r.target, gpucc_ehframe::RelocTarget::Address(_)));
            if fde_alive {
                cie_used[fde.cie_index] = true;
                ranges.push(fde.offset as u64..(fde.offset + fde.size) as u64);
            }
        }
        for (c_idx, cie) in parsed.cies.iter().enumerate() {
            if cie_used[c_idx] {
                ranges.push(cie.offset as u64..(cie.offset + cie.size) as u64);
            }
        }
        ranges.sort_unstable_by_key(|r| r.start);
        kept_ranges_by_sec.insert(sid, ranges);
        per_sec_relocs.push(rels);
    }

    let eh_inputs: Vec<gpucc_ehframe::EhFrameInput<'_>> = per_sec_bytes
        .iter()
        .zip(per_sec_relocs.iter())
        .map(|(data, rels)| gpucc_ehframe::EhFrameInput {
            data: data.as_ref(),
            relocs: rels,
        })
        .collect();

    let Ok(pre_linked) = gpucc_ehframe::link_eh_frames(&eh_inputs, 0x1000, 0, true) else {
        return Ok(None);
    };

    if pre_linked.stats.output_fdes == 0 && !any_input_terminator {
        return Ok(Some(CoalescedEhPrePlan {
            eh_sec_info,
            kept_ranges_by_sec,
            eh_frame_sh_type,
            eh_frame_size: 0,
            eh_hdr_size: 0,
        }));
    }

    let eh_frame_size = pre_linked.bytes.len() as u64;
    let eh_hdr_size = if want_eh_frame_hdr {
        (gpucc_ehframe::eh_frame_hdr::EH_FRAME_HDR_FIXED_SIZE + 8 * pre_linked.entries.len())
            as u64
    } else {
        0
    };

    Ok(Some(CoalescedEhPrePlan {
        eh_sec_info,
        kept_ranges_by_sec,
        eh_frame_sh_type,
        eh_frame_size,
        eh_hdr_size,
    }))
}

fn link_final_eh_frame_sections(
    arch: Arch,
    eh_sec_info: &[(u32, bool)],
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    gc: &GcResult,
    icf: &IcfResult,
    layout: &LinkLayout,
    want_eh_frame_hdr: bool,
) -> Result<(Vec<u8>, Vec<u8>), LinkError> {
    let mut per_sec_relocs: Vec<Vec<gpucc_ehframe::EhInputReloc>> =
        Vec::with_capacity(eh_sec_info.len());

    for &(sid, _) in eh_sec_info {
        let si = sid as usize;
        let (r_start, r_end) = store.secs.reloc_range[si];
        let mut rels = Vec::with_capacity((r_end - r_start) as usize);
        for rel_id in r_start..r_end {
            let ri = rel_id as usize;
            let r_type = store.relocs.r_type[ri];
            if reloc_is_none(arch, r_type) {
                continue;
            }
            let kind = eh_reloc_kind_from_elf(arch, r_type).ok_or_else(|| {
                LinkError::UnsupportedReloc {
                    arch,
                    object: store.objs.name[store.secs.obj_id[si] as usize].clone(),
                    section: store.secs.name[si].clone(),
                    r_type,
                }
            })?;
            let sym_id = store.relocs.sym_id[ri] as usize;
            let r_addend = store.relocs.r_addend[ri];

            let target = if store.syms.st_bind[sym_id] == STB_LOCAL {
                if let Some(tsec) = store.syms.sec_id[sym_id] {
                    let ti = tsec as usize;
                    if !gc.live_secs[ti] || store.secs.discarded[ti] {
                        gpucc_ehframe::RelocTarget::GcDiscarded
                    } else if (store.secs.sh_flags[ti] & SHF_EXECINSTR) != 0
                        && icf.canonical_sec[ti] != tsec
                    {
                        gpucc_ehframe::RelocTarget::IcfFolded
                    } else {
                        gpucc_ehframe::RelocTarget::Address(
                            (layout.input_sym_vma[sym_id] as i64).wrapping_add(r_addend) as u64,
                        )
                    }
                } else if store.syms.st_shndx[sym_id] == SHN_ABS {
                    gpucc_ehframe::RelocTarget::Address(
                        (layout.input_sym_vma[sym_id] as i64).wrapping_add(r_addend) as u64,
                    )
                } else {
                    gpucc_ehframe::RelocTarget::GcDiscarded
                }
            } else {
                let sname = store.syms.name[sym_id].as_str();
                match global_syms.by_name.get(sname) {
                    Some(&g_idx) => match global_syms.entries[g_idx].resolution {
                        SymResolution::StrongDef(def) | SymResolution::WeakDef(def) => {
                            if let Some(tsec) = def.sec_id {
                                let ti = tsec as usize;
                                if !gc.live_secs[ti] || store.secs.discarded[ti] {
                                    gpucc_ehframe::RelocTarget::GcDiscarded
                                } else if (store.secs.sh_flags[ti] & SHF_EXECINSTR) != 0
                                    && icf.canonical_sec[ti] != tsec
                                {
                                    gpucc_ehframe::RelocTarget::IcfFolded
                                } else {
                                    gpucc_ehframe::RelocTarget::Address(
                                        (layout.global_sym_vma[g_idx] as i64)
                                            .wrapping_add(r_addend)
                                            as u64,
                                    )
                                }
                            } else {
                                gpucc_ehframe::RelocTarget::Address(
                                    (layout.global_sym_vma[g_idx] as i64).wrapping_add(r_addend)
                                        as u64,
                                )
                            }
                        }
                        SymResolution::CommonDef { .. } => {
                            if gc.live_commons[g_idx] {
                                gpucc_ehframe::RelocTarget::Address(
                                    (layout.global_sym_vma[g_idx] as i64).wrapping_add(r_addend)
                                        as u64,
                                )
                            } else {
                                gpucc_ehframe::RelocTarget::GcDiscarded
                            }
                        }
                        SymResolution::SharedDef(_) => {
                            let base = if let Some(&plt_idx) =
                                layout.dyn_plan.gsym_to_plt.get(&(g_idx as u32))
                            {
                                plt_slot_vma(arch, layout.plt_vma, plt_idx)
                            } else {
                                layout.global_sym_vma[g_idx]
                            };
                            gpucc_ehframe::RelocTarget::Address(
                                (base as i64).wrapping_add(r_addend) as u64,
                            )
                        }
                        SymResolution::WeakUndefined { .. }
                        | SymResolution::Undefined { .. }
                        | SymResolution::Bottom
                            if !is_linker_defined_symbol(sname) =>
                        {
                            if let Some(&plt_idx) =
                                layout.dyn_plan.gsym_to_plt.get(&(g_idx as u32))
                            {
                                gpucc_ehframe::RelocTarget::Address(
                                    (plt_slot_vma(arch, layout.plt_vma, plt_idx) as i64)
                                        .wrapping_add(r_addend)
                                        as u64,
                                )
                            } else {
                                gpucc_ehframe::RelocTarget::GcDiscarded
                            }
                        }
                        _ => gpucc_ehframe::RelocTarget::Address(
                            (layout.global_sym_vma[g_idx] as i64).wrapping_add(r_addend) as u64,
                        ),
                    },
                    None => gpucc_ehframe::RelocTarget::GcDiscarded,
                }
            };

            rels.push(gpucc_ehframe::EhInputReloc {
                offset: store.relocs.r_offset[ri],
                kind,
                target,
            });
        }
        per_sec_relocs.push(rels);
    }

    let per_sec_bytes: Vec<std::borrow::Cow<'_, [u8]>> = eh_sec_info
        .iter()
        .map(|&(sid, _)| normalize_eh_frame_abs32_section(arch, store, sid, None))
        .collect();
    let eh_inputs: Vec<gpucc_ehframe::EhFrameInput<'_>> = per_sec_bytes
        .iter()
        .zip(per_sec_relocs.iter())
        .map(|(data, rels)| gpucc_ehframe::EhFrameInput {
            data: data.as_ref(),
            relocs: rels,
        })
        .collect();

    let linked = gpucc_ehframe::link_eh_frames(&eh_inputs, layout.eh_frame_vma, 0, true)
        .map_err(|e| LinkError::Parse(format!(".eh_frame link failure: {e}")))?;

    let hdr_bytes = if want_eh_frame_hdr {
        linked
            .eh_frame_hdr(layout.eh_frame_hdr_vma)
            .map_err(|e| LinkError::Parse(format!(".eh_frame_hdr build failure: {e}")))?
    } else {
        Vec::new()
    };

    Ok((linked.bytes, hdr_bytes))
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

    // 0. Decide which TLS access sequences an executable relaxes to Local-Exec / Initial-Exec,
    //    so the scan below allocates no `.got` pair, PLT stub or import for a rewritten one.
    let tls_relax = plan_tls_relaxations(
        store,
        global_syms,
        gc,
        merged_strings,
        icf,
        arch,
        output_kind,
        opts.tls_optimize,
    );

    // 0b. Pre-analyze live `.eh_frame` inputs via `gpucc-ehframe` to deduplicate CIEs, drop
    //     dead/ICF-folded FDEs, and compute exact `.eh_frame` and `.eh_frame_hdr` byte sizes.
    let mut eh_pre_plan = try_plan_coalesced_eh_frame(
        arch,
        store,
        global_syms,
        gc,
        merged_strings,
        icf,
        opts.eh_frame_hdr,
    )?;
    let coalesced_eh_secs: FxHashSet<u32> = eh_pre_plan
        .as_ref()
        .map(|p| p.eh_sec_info.iter().map(|&(sid, _)| sid).collect())
        .unwrap_or_default();

    // 1. Scan all live canonical sections' relocations to:
    //    - Verify no unresolved strong undefined symbols exist in executables,
    //    - Track live DSO usage for `--as-needed` (`DT_NEEDED`),
    //    - Allocate `.got` slots (`GotKey`), `.plt` stubs, and `.rela.dyn` relocation plans!
    let mut got_entries: Vec<GotKey> = Vec::new();
    let mut got_map: FxHashMap<GotKey, u32> = FxHashMap::default();
    let mut plt_gsyms: Vec<u32> = Vec::new();
    let mut gsym_to_plt: FxHashMap<u32, u32> = FxHashMap::default();

    let mut dso_used_live = vec![false; store.shared_libs.len()];
    let mut imported_gsym_has_strong_ref = vec![false; global_syms.entries.len()];
    let mut imported_dynsym_gsyms: Vec<u32> = Vec::new();
    let mut imported_dynsym_seen: FxHashMap<u32, bool> = FxHashMap::default();
    let mut has_static_tls_reloc = false;
    // Imports referenced by a TLS relocation are `STT_TLS` in `.dynsym`.
    let mut imported_gsym_is_tls = vec![false; global_syms.entries.len()];

    // `--version-script` `local:` and `--dynamic-list` remove symbols from interposition.
    let sym_export = &opts.sym_export;
    let preemptible = |g_idx: usize, res: &SymResolution, sname: &str, for_call: bool| -> bool {
        !sym_export.binds_locally(g_idx)
            && is_global_sym_preemptible(output_kind, res, sname, for_call)
    };

    // Non-PIC `DynamicExec` direct (non-GOT) references to DSO symbols:
    // - `STT_FUNC`: canonical PLT stub (the PLT slot VMA *is* the function's address everywhere),
    // - `STT_OBJECT`: `.bss` COPY slot (the executable's copy *is* the object everywhere).
    let mut canonical_plt_gsyms: FxHashSet<u32> = FxHashSet::default();
    let mut copy_slots: Vec<CopySlotPlan> = Vec::new();
    let mut gsym_to_copy_slot: FxHashMap<u32, u32> = FxHashMap::default();
    let mut copy_slot_by_addr: FxHashMap<(u32, u64), u32> = FxHashMap::default();
    let mut shared_sym_index: Option<FxHashMap<(u32, &str), usize>> = None;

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
        TlsDescLocal {
            slot_idx: u32,
            sym_id: u32,
            addend: i64,
        },
        /// `bind_sym`: name the symbol (it may be defined by another module at run time).
        TlsDescGlobal {
            slot_idx: u32,
            gsym_idx: u32,
            addend: i64,
            bind_sym: bool,
        },
        /// `DTPMOD64` naming this module (`r_sym = 0`); the offset qword is filled statically.
        TlsModuleSelf {
            slot_idx: u32,
        },
        /// `DTPMOD64` + `DTPOFF64` naming a symbol another module may define.
        TlsGdGlobal {
            slot_idx: u32,
            gsym_idx: u32,
            addend: i64,
        },
    }
    let mut raw_relas_relative: Vec<RawDynRela> = Vec::new();
    let mut raw_relas_other: Vec<RawDynRela> = Vec::new();

    // Non-preemptible IFUNCs: `.iplt` stub + `.igot.plt` slot + `IRELATIVE` per symbol.
    let ifunc = plan_ifuncs(
        store,
        global_syms,
        gc,
        merged_strings,
        icf,
        arch,
        output_kind,
        sym_export,
    );
    // `IRELATIVE` relocations at data words (position-independent outputs only).
    let mut ifunc_data_relas: Vec<DynRelaPlan> = Vec::new();
    // `Some(idx)`: this reference to non-canonical IFUNC `idx` is satisfied by its
    // `.igot.plt` slot or an `IRELATIVE` at the place, so the regular paths are skipped.
    let mut claim_ifunc_ref = |found: Option<(u32, IfuncEntry)>,
                               r_type: u32,
                               got_target_addend: i64,
                               sec_is_writable: bool,
                               sec_id: usize,
                               r_offset: u64,
                               r_addend: i64|
     -> bool {
        let Some((ifunc_idx, entry)) = found else {
            return false;
        };
        if entry.canonical {
            return false;
        }
        match classify_ifunc_ref(
            arch,
            output_kind,
            r_type,
            got_target_addend,
            r_addend,
            sec_is_writable,
        ) {
            IfuncRefKind::Got => true,
            IfuncRefKind::AbsWord => {
                ifunc_data_relas.push(DynRelaPlan::IRelativeAtSec {
                    place_sec_id: sec_id as u32,
                    place_offset: r_offset,
                    ifunc_idx,
                });
                true
            }
            IfuncRefKind::None | IfuncRefKind::Branch | IfuncRefKind::Direct => false,
        }
    };

    let has_live_nv_fatbin = gc.live_secs.iter().enumerate().any(|(sec_id, &is_live)| {
        is_live
            && icf.canonical_sec[sec_id] == sec_id as u32
            && (store.secs.name[sec_id] == ".nv_fatbin"
                || store.secs.name[sec_id].starts_with(".nv_fatbin."))
    });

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
        // `ld.so` can only apply a load-time relocation to memory mapped `PF_W` (the `RwData`
        // segment, including its RELRO prefix, which is write-protected only after relocation).
        let sec_is_writable = section_is_load_time_writable(
            arch,
            is_dynamic,
            &store.secs.name[sec_id],
            store.secs.sh_type[sec_id],
            store.secs.sh_flags[sec_id],
        );
        let (r_start, r_end) = store.secs.reloc_range[sec_id];

        for rel_id in r_start..r_end {
            let ri = rel_id as usize;
            let r_offset = store.relocs.r_offset[ri];
            let r_type = store.relocs.r_type[ri];
            let r_addend = store.relocs.r_addend[ri];
            let sym_id = store.relocs.sym_id[ri] as usize;
            let bind = store.syms.st_bind[sym_id];
            let is_abs64 = matches!(
                (arch, r_type),
                (Arch::AArch64, R_AARCH64_ABS64) | (Arch::X86_64, R_X86_64_64)
            );
            let ro_dyn_reloc_err = |symbol: &str| LinkError::ReadOnlyDynReloc {
                object: store.objs.name[store.secs.obj_id[sec_id] as usize].clone(),
                section: store.secs.name[sec_id].clone(),
                offset: r_offset,
                r_type,
                symbol: if symbol.is_empty() {
                    "<local>".to_string()
                } else {
                    symbol.to_string()
                },
            };

            if is_eh_frame {
                if let Some(ref eh_plan) = eh_pre_plan
                    && let Some(ranges) = eh_plan.kept_ranges_by_sec.get(&(sec_id as u32))
                    && !ranges.iter().any(|rng| rng.contains(&r_offset))
                {
                    continue;
                }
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

            let relax = tls_relax.by_reloc.get(&rel_id).copied();
            // Rewritten to Local-Exec, or the `__tls_get_addr` call of a rewritten sequence:
            // nothing to allocate, and `__tls_get_addr` itself may stay undefined.
            if matches!(
                relax,
                Some(
                    TlsRelax::SkipCall
                        | TlsRelax::GdToLe
                        | TlsRelax::LdToLe
                        | TlsRelax::DescToLe
                )
            ) {
                continue;
            }
            // x86-64 `call *x@tlscall(%rax)` only marks the call; `R_X86_64_GOTPC32_TLSDESC`
            // owns the descriptor (or the Initial-Exec slot it is relaxed to).
            if arch == Arch::X86_64 && r_type == R_X86_64_TLSDESC_CALL {
                continue;
            }
            // Relaxed to Initial-Exec: handled exactly like a `GOTTPOFF` reference.
            let relax_to_ie = matches!(relax, Some(TlsRelax::GdToIe | TlsRelax::DescToIe));
            let is_tls_got = reloc_is_tls_got_ie(arch, r_type) || relax_to_ie;
            let is_reg_got = reloc_needs_got_slot(arch, r_type);
            let tls_dyn_kind = if relax_to_ie {
                None
            } else {
                reloc_tls_dyn_kind(arch, r_type)
            };
            if reloc_is_static_tls(arch, r_type) {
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
                if !is_eh_frame
                    && claim_ifunc_ref(
                        ifunc.local(sym_id),
                        r_type,
                        got_target_addend,
                        sec_is_writable,
                        sec_id,
                        r_offset,
                        r_addend,
                    )
                {
                    continue;
                }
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
                } else if let Some(kind) = tls_dyn_kind {
                    let obj_id = store.syms.obj_id[sym_id];
                    let is_shared = output_kind == OutputKind::SharedLib;
                    match kind {
                        // An executable relaxes the descriptor sequence to Local-Exec.
                        TlsDynKind::Desc if !is_shared => {}
                        TlsDynKind::Desc => {
                            let key = GotKey::TlsDescLocal {
                                obj_id,
                                sym_id: sym_id as u32,
                                addend: got_target_addend,
                            };
                            if let Some(slot_idx) =
                                alloc_got_pair(&mut got_entries, &mut got_map, key)
                            {
                                raw_relas_other.push(RawDynRela::TlsDescLocal {
                                    slot_idx,
                                    sym_id: sym_id as u32,
                                    addend: got_target_addend,
                                });
                            }
                        }
                        TlsDynKind::Gd | TlsDynKind::Ld => {
                            let key = if kind == TlsDynKind::Gd {
                                GotKey::TlsGdLocal {
                                    obj_id,
                                    sym_id: sym_id as u32,
                                    addend: got_target_addend,
                                }
                            } else {
                                GotKey::TlsLdModule
                            };
                            // In an executable the module ID is the constant 1.
                            if let Some(slot_idx) =
                                alloc_got_pair(&mut got_entries, &mut got_map, key)
                                && is_shared
                            {
                                raw_relas_other.push(RawDynRela::TlsModuleSelf { slot_idx });
                            }
                        }
                        TlsDynKind::DtpOff => {}
                    }
                } else if output_kind.is_pic_or_dso()
                    && !is_eh_frame
                    && is_abs64
                    && store.syms.st_shndx[sym_id] != SHN_ABS
                {
                    if !sec_is_writable {
                        return Err(ro_dyn_reloc_err(&store.syms.name[sym_id]));
                    }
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

                if !is_eh_frame
                    && claim_ifunc_ref(
                        ifunc.global(g_idx),
                        r_type,
                        got_target_addend,
                        sec_is_writable,
                        sec_id,
                        r_offset,
                        r_addend,
                    )
                {
                    continue;
                }
                // An interposable IFUNC of a `-shared` output is bound by `ld.so` (which runs
                // the resolver): only a call, a `.got` load or a data pointer can name it.
                if let SymResolution::StrongDef(def) | SymResolution::WeakDef(def) = *res
                    && def.st_type == STT_GNU_IFUNC
                    && def.sec_id.is_some()
                    && !is_eh_frame
                    && preemptible(g_idx, res, sname, true)
                    && !reloc_is_none(arch, r_type)
                    && !reloc_is_plt_branch(arch, r_type, caller_is_exec)
                    && !is_reg_got
                    && !is_abs64
                {
                    return Err(LinkError::NonPicSharedRef {
                        object: store.objs.name[store.secs.obj_id[sec_id] as usize].clone(),
                        section: store.secs.name[sec_id].clone(),
                        offset: r_offset,
                        r_type,
                        symbol: sname.to_string(),
                        detail: "direct address of an interposable STT_GNU_IFUNC symbol"
                            .to_string(),
                    });
                }

                if bind == STB_GLOBAL && store.syms.st_shndx[sym_id] == SHN_UNDEF {
                    imported_gsym_has_strong_ref[g_idx] = true;
                }
                if reloc_is_any_tls(arch, r_type) {
                    imported_gsym_is_tls[g_idx] = true;
                }

                // Check undefined symbol errors in executables & mark `--as-needed` DSO usage!
                match *res {
                    SymResolution::Undefined { ref_obj }
                    | SymResolution::LazyArchiveMember {
                        demanded_by: Some(ref_obj),
                        ..
                    } => {
                        if !is_synthesized_linker_symbol(sname, res) {
                            if opts.report_unresolved_in_objects {
                                return Err(LinkError::UndefinedSymbol {
                                    symbol: sname.to_string(),
                                    referenced_by: store.objs.name[ref_obj as usize].clone(),
                                });
                            } else if is_dynamic
                                && !imported_dynsym_seen.contains_key(&(g_idx as u32))
                            {
                                // Left for `ld.so` to bind (`-shared` without `-z defs`,
                                // `--unresolved-symbols=ignore-*`).
                                imported_dynsym_seen.insert(g_idx as u32, true);
                                imported_dynsym_gsyms.push(g_idx as u32);
                            }
                            // A static executable resolves an ignored reference to 0.
                        }
                    }
                    SymResolution::SharedDef(sdef) => {
                        if !is_synthesized_linker_symbol(sname, res) {
                            if (sdef.dso_id as usize) < dso_used_live.len() {
                                dso_used_live[sdef.dso_id as usize] = true;
                            }
                            if is_dynamic && !imported_dynsym_seen.contains_key(&(g_idx as u32)) {
                                imported_dynsym_seen.insert(g_idx as u32, true);
                                imported_dynsym_gsyms.push(g_idx as u32);
                            }
                        }
                    }
                    SymResolution::WeakUndefined { .. } => {
                        if is_dynamic
                            && !sym_export.binds_locally(g_idx)
                            && !is_synthesized_linker_symbol(sname, res)
                            && !imported_dynsym_seen.contains_key(&(g_idx as u32))
                        {
                            imported_dynsym_seen.insert(g_idx as u32, true);
                            imported_dynsym_gsyms.push(g_idx as u32);
                        }
                    }
                    _ => {}
                }

                // Every non-GOT, non-TLS relocation against a symbol defined by a DSO: classify by
                // the DSO symbol's type, NEVER treating data (`STT_OBJECT` / `STT_TLS`) as callable.
                if is_dynamic
                    && let SymResolution::SharedDef(sdef) = *res
                    && !is_synthesized_linker_symbol(sname, res)
                    && !is_reg_got
                    && !is_tls_got
                    && !reloc_is_any_tls(arch, r_type)
                    && !reloc_is_none(arch, r_type)
                {
                    let is_data_ty = matches!(sdef.st_type, STT_OBJECT | STT_TLS | STT_COMMON);
                    let is_func_ty = matches!(sdef.st_type, STT_FUNC | STT_GNU_IFUNC);
                    let non_pic_err = |detail: &str| LinkError::NonPicSharedRef {
                        object: store.objs.name[store.secs.obj_id[sec_id] as usize].clone(),
                        section: store.secs.name[sec_id].clone(),
                        offset: r_offset,
                        r_type,
                        symbol: sname.to_string(),
                        detail: detail.to_string(),
                    };

                    if reloc_is_explicit_branch(arch, r_type) {
                        if is_data_ty {
                            return Err(non_pic_err(
                                "call/jump relocation against a data (non-function) symbol",
                            ));
                        }
                        // Call-only import: plain lazy PLT stub (`.dynsym` `st_value` stays 0).
                        alloc_plt_slot(&mut plt_gsyms, &mut gsym_to_plt, g_idx as u32);
                    } else if is_abs64 && sec_is_writable {
                        // A 64-bit pointer in writable data: `ld.so` fills in the address.
                        raw_relas_other.push(RawDynRela::Abs64AtSec {
                            place_sec_id: sec_id as u32,
                            place_offset: r_offset,
                            gsym_idx: g_idx as u32,
                            addend: r_addend,
                        });
                    } else if output_kind == OutputKind::DynamicExec {
                        if is_func_ty {
                            // The address is baked into non-PIC code / read-only data: the PLT
                            // stub becomes the function's canonical address for the whole process.
                            alloc_plt_slot(&mut plt_gsyms, &mut gsym_to_plt, g_idx as u32);
                            canonical_plt_gsyms.insert(g_idx as u32);
                        } else if sdef.st_type == STT_OBJECT {
                            if sdef.size == 0 {
                                return Err(non_pic_err(
                                    "cannot COPY-relocate a data symbol of size 0",
                                ));
                            }
                            if !gsym_to_copy_slot.contains_key(&(g_idx as u32)) {
                                let index = shared_sym_index.get_or_insert_with(|| {
                                    store
                                        .shared_syms
                                        .iter()
                                        .enumerate()
                                        .map(|(i, ss)| ((ss.dso_id, ss.name.as_str()), i))
                                        .collect()
                                });
                                let rec = index
                                    .get(&(sdef.dso_id, sname))
                                    .map(|&i| &store.shared_syms[i]);
                                let dso_st_value = rec.map(|r| r.st_value);
                                let existing = dso_st_value
                                    .and_then(|v| copy_slot_by_addr.get(&(sdef.dso_id, v)))
                                    .copied();
                                let slot_idx = if let Some(slot_idx) = existing {
                                    let slot = &mut copy_slots[slot_idx as usize];
                                    slot.size = slot.size.max(sdef.size);
                                    slot_idx
                                } else {
                                    let slot_idx = copy_slots.len() as u32;
                                    copy_slots.push(CopySlotPlan {
                                        dso_id: sdef.dso_id,
                                        dso_st_value,
                                        size: sdef.size,
                                        align: copy_slot_align(
                                            dso_st_value,
                                            rec.map(|r| r.sec_align).unwrap_or(0),
                                            sdef.size,
                                        ),
                                        reloc_dynsym_idx: 0,
                                    });
                                    if let Some(v) = dso_st_value {
                                        copy_slot_by_addr.insert((sdef.dso_id, v), slot_idx);
                                    }
                                    slot_idx
                                };
                                gsym_to_copy_slot.insert(g_idx as u32, slot_idx);
                            }
                        } else if sdef.st_type == STT_NOTYPE
                            && reloc_is_plt_branch(arch, r_type, caller_is_exec)
                        {
                            // Untyped symbol reached by an x86-64 `PC32` in code: an old-style call.
                            alloc_plt_slot(&mut plt_gsyms, &mut gsym_to_plt, g_idx as u32);
                        } else {
                            return Err(non_pic_err(if sdef.st_type == STT_TLS {
                                "direct non-TLS reference to a thread-local symbol"
                            } else {
                                "symbol is neither a function (canonical PLT) nor a sized data \
                                 object (COPY relocation)"
                            }));
                        }
                    } else if !is_data_ty && reloc_is_plt_branch(arch, r_type, caller_is_exec) {
                        // PIC x86-64 `call sym` assembled as `PC32`.
                        alloc_plt_slot(&mut plt_gsyms, &mut gsym_to_plt, g_idx as u32);
                    } else {
                        return Err(non_pic_err(
                            "a position-independent output (-pie / -shared) cannot use a COPY \
                             relocation or canonical PLT address for a direct (non-GOT) reference",
                        ));
                    }
                    continue;
                }

                if let Some(kind) = tls_dyn_kind {
                    let is_shared = output_kind == OutputKind::SharedLib;
                    let defined_here = matches!(
                        *res,
                        SymResolution::StrongDef(_) | SymResolution::WeakDef(_)
                    ) || sname == TLS_MODULE_BASE_SYMBOL;
                    match kind {
                        // An executable relaxes a descriptor for its own TLS to Local-Exec
                        // (a static executable has no other kind of TLS symbol).
                        TlsDynKind::Desc if !is_dynamic || (!is_shared && defined_here) => {}
                        TlsDynKind::Desc => {
                            let key = GotKey::TlsDescGlobal {
                                gsym_idx: g_idx as u32,
                                addend: got_target_addend,
                            };
                            if let Some(slot_idx) =
                                alloc_got_pair(&mut got_entries, &mut got_map, key)
                            {
                                raw_relas_other.push(RawDynRela::TlsDescGlobal {
                                    slot_idx,
                                    gsym_idx: g_idx as u32,
                                    addend: got_target_addend,
                                    bind_sym: preemptible(g_idx, res, sname, false),
                                });
                            }
                        }
                        TlsDynKind::Gd => {
                            let key = GotKey::TlsGdGlobal {
                                gsym_idx: g_idx as u32,
                                addend: got_target_addend,
                            };
                            if let Some(slot_idx) =
                                alloc_got_pair(&mut got_entries, &mut got_map, key)
                                && is_dynamic
                            {
                                if preemptible(g_idx, res, sname, false) {
                                    raw_relas_other.push(RawDynRela::TlsGdGlobal {
                                        slot_idx,
                                        gsym_idx: g_idx as u32,
                                        addend: got_target_addend,
                                    });
                                } else if is_shared {
                                    raw_relas_other.push(RawDynRela::TlsModuleSelf { slot_idx });
                                }
                                // An executable's own TLS: module ID 1, offset known now.
                            }
                        }
                        TlsDynKind::Ld => {
                            if let Some(slot_idx) = alloc_got_pair(
                                &mut got_entries,
                                &mut got_map,
                                GotKey::TlsLdModule,
                            ) && is_shared
                            {
                                raw_relas_other.push(RawDynRela::TlsModuleSelf { slot_idx });
                            }
                        }
                        TlsDynKind::DtpOff => {}
                    }
                } else if is_dynamic
                    && reloc_is_plt_branch(arch, r_type, caller_is_exec)
                    && preemptible(g_idx, res, sname, true)
                {
                    alloc_plt_slot(&mut plt_gsyms, &mut gsym_to_plt, g_idx as u32);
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
                            if preemptible(g_idx, res, sname, false) {
                                raw_relas_other.push(RawDynRela::GlobDatGotSlot {
                                    slot_idx,
                                    gsym_idx: g_idx as u32,
                                    addend: got_target_addend,
                                });
                            } else if output_kind.is_pic_or_dso() {
                                let is_unplaced_linker_sym = matches!(
                                    sname,
                                    "__nv_fatbin_start"
                                        | "__nv_fatbin_end"
                                        | RELA_IPLT_START_SYMBOL
                                        | RELA_IPLT_END_SYMBOL
                                ) && (sname.starts_with("__rela_iplt_")
                                    || !has_live_nv_fatbin);
                                let is_abs = (matches!(*res, SymResolution::WeakUndefined { .. })
                                    && (!is_linker_defined_symbol(sname) || is_unplaced_linker_sym))
                                    || matches!(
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
                } else if is_dynamic && !is_eh_frame && is_abs64 {
                    if preemptible(g_idx, res, sname, false) {
                        if sec_is_writable {
                            raw_relas_other.push(RawDynRela::Abs64AtSec {
                                place_sec_id: sec_id as u32,
                                place_offset: r_offset,
                                gsym_idx: g_idx as u32,
                                addend: r_addend,
                            });
                        } else if output_kind.is_pic_or_dso() {
                            return Err(ro_dyn_reloc_err(sname));
                        }
                        // Non-PIC `DynamicExec`: an unresolved weak reference from a read-only
                        // section binds statically to `0` (no dynamic relocation is created).
                    } else if output_kind.is_pic_or_dso() {
                        let is_unplaced_linker_sym = matches!(
                            sname,
                            "__nv_fatbin_start"
                                | "__nv_fatbin_end"
                                | RELA_IPLT_START_SYMBOL
                                | RELA_IPLT_END_SYMBOL
                        ) && (sname.starts_with("__rela_iplt_") || !has_live_nv_fatbin);
                        let is_abs = (matches!(*res, SymResolution::WeakUndefined { .. })
                            && (!is_linker_defined_symbol(sname) || is_unplaced_linker_sym))
                            || matches!(
                                *res,
                                SymResolution::StrongDef(d) | SymResolution::WeakDef(d)
                                if d.sec_id.is_none()
                            );
                        if !is_abs {
                            if !sec_is_writable {
                                return Err(ro_dyn_reloc_err(sname));
                            }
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

    // Explicit `-u <sym>` / `EXTERN(<sym>)` resolving to a needed shared library enters `.dynsym`
    // as an undefined dynamic symbol (matching GNU `ld`), without forcing `--as-needed` DSOs live.
    if is_dynamic {
        for ext_sym in &store.extern_syms {
            if let Some(&g_idx) = global_syms.by_name.get(ext_sym.as_str())
                && let SymResolution::SharedDef(sdef) = global_syms.entries[g_idx].resolution
                && !is_synthesized_linker_symbol(ext_sym, &global_syms.entries[g_idx].resolution)
            {
                let dso_needed = store
                    .shared_libs
                    .get(sdef.dso_id as usize)
                    .is_some_and(|dso| !dso.as_needed || dso_used_live[sdef.dso_id as usize]);
                if dso_needed && !imported_dynsym_seen.contains_key(&(g_idx as u32)) {
                    imported_gsym_has_strong_ref[g_idx] = true;
                    imported_dynsym_seen.insert(g_idx as u32, true);
                    imported_dynsym_gsyms.push(g_idx as u32);
                }
            }
        }
    }

    // `--no-allow-shlib-undefined`: a linked shared library must find each of its undefined
    // strong symbols in some input. A library whose own `DT_NEEDED` are not all on the
    // command line is skipped: its missing symbols may live in those dependencies.
    if opts.report_unresolved_in_shlibs && !store.shared_libs.is_empty() {
        let linked_sonames: FxHashSet<&str> = store
            .shared_libs
            .iter()
            .map(|dso| dso.soname.as_str())
            .collect();
        let dso_exports: FxHashSet<&str> = store
            .shared_syms
            .iter()
            .map(|ss| ss.name.as_str())
            .collect();
        for dso in &store.shared_libs {
            if !dso
                .needed
                .iter()
                .all(|n| linked_sonames.contains(n.as_str()))
            {
                continue;
            }
            for name in &dso.strong_undefined_syms {
                let defined_by_object =
                    global_syms.by_name.get(name.as_str()).is_some_and(|&gi| {
                        matches!(
                            global_syms.entries[gi].resolution,
                            SymResolution::StrongDef(_)
                                | SymResolution::WeakDef(_)
                                | SymResolution::CommonDef { .. }
                                | SymResolution::SharedDef(_)
                        )
                    });
                if !defined_by_object
                    && !dso_exports.contains(name.as_str())
                    && !is_linker_defined_symbol(name)
                {
                    return Err(LinkError::UndefinedSymbol {
                        symbol: name.clone(),
                        referenced_by: dso.path_name.clone(),
                    });
                }
            }
        }
    }

    // Every other name the DSO gives a COPY-relocated object (`environ` / `__environ` / `_environ`)
    // must bind to the same `.bss` slot, or the DSO and the executable would each keep updating
    // their own copy. Aliases referenced by an input object share the slot; aliases nobody
    // references are still exported from `.dynsym` so the DSO's own references reach the slot.
    let mut copy_alias_only: Vec<(usize, u32)> = Vec::new();
    if !copy_slots.is_empty() {
        let mut alias_names_seen: FxHashSet<(u32, &str)> = FxHashSet::default();
        for (ss_idx, ssym) in store.shared_syms.iter().enumerate() {
            // (`name@VERSION` duplicates exist only to resolve explicitly versioned references.)
            if ssym.st_type != STT_OBJECT || ssym.is_qualified {
                continue;
            }
            let Some(&slot_idx) = copy_slot_by_addr.get(&(ssym.dso_id, ssym.st_value)) else {
                continue;
            };
            let gsym = global_syms.by_name.get(ssym.name.as_str()).copied();
            let is_alias = match gsym.map(|g| global_syms.entries[g].resolution) {
                // The name binds to this very DSO definition.
                Some(SymResolution::SharedDef(sd)) => sd.dso_id == ssym.dso_id,
                // The name is defined by the executable itself (or is an error): not an alias.
                Some(
                    SymResolution::StrongDef(_)
                    | SymResolution::WeakDef(_)
                    | SymResolution::CommonDef { .. }
                    | SymResolution::DuplicateError { .. },
                ) => false,
                _ => true,
            };
            if !is_alias {
                continue;
            }
            let slot = &mut copy_slots[slot_idx as usize];
            slot.size = slot.size.max(ssym.st_size);
            match gsym {
                Some(g)
                    if matches!(
                        global_syms.entries[g].resolution,
                        SymResolution::SharedDef(_)
                    ) =>
                {
                    gsym_to_copy_slot.entry(g as u32).or_insert(slot_idx);
                }
                _ => {
                    if alias_names_seen.insert((ssym.dso_id, ssym.name.as_str())) {
                        copy_alias_only.push((ss_idx, slot_idx));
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
        let mut gsym_to_dynsym: FxHashMap<u32, u32> = FxHashMap::default();

        for &g_idx in &imported_dynsym_gsyms {
            // COPY-relocated objects and canonical PLT functions must be findable by `ld.so`
            // symbol lookup, so they live in the `.gnu.hash`-covered part of `.dynsym` (below).
            if gsym_to_copy_slot.contains_key(&g_idx) || canonical_plt_gsyms.contains(&g_idx) {
                continue;
            }
            let entry = &global_syms.entries[g_idx as usize];
            let (st_bind, st_type, st_size) = match entry.resolution {
                SymResolution::SharedDef(sdef) => {
                    let b = if imported_gsym_has_strong_ref[g_idx as usize] {
                        STB_GLOBAL
                    } else {
                        STB_WEAK
                    };
                    let t = if sdef.st_type == STT_GNU_IFUNC {
                        STT_FUNC
                    } else {
                        sdef.st_type
                    };
                    (b, t, 0)
                }
                SymResolution::WeakUndefined { .. } => (STB_WEAK, STT_NOTYPE, 0),
                _ => (STB_GLOBAL, STT_NOTYPE, 0),
            };
            let st_type = if st_type == STT_NOTYPE && imported_gsym_is_tls[g_idx as usize] {
                STT_TLS
            } else {
                st_type
            };
            // `foo@VER` is `foo` in `.dynsym`; the version goes to `.gnu.version`.
            let st_name = dynstr.intern(versioned_base_name(&entry.name));
            let dynsym_idx = (1 + dynsym_entries.len()) as u32;
            dynsym_entries.push(DynSymEntryPlan {
                gsym_idx: g_idx,
                st_name,
                st_bind,
                st_type,
                st_other: STV_DEFAULT,
                is_defined: false,
                st_size,
                copy_slot: None,
                canonical_plt: None,
            });
            gsym_to_dynsym.insert(g_idx, dynsym_idx);
        }

        let symoffset = (1 + dynsym_entries.len()) as u32;

        // Collect live defined default/protected global symbols for export in `.dynsym` & `.gnu.hash`.
        // In `-shared` or under `--export-dynamic` (`-E`), export all non-hidden globals.
        // In dynamic executables / PIEs without `--export-dynamic`, export COPY-relocated objects,
        // canonical PLTs, symbols matching `--dynamic-list` / `--version-script` / `.symver`, and
        // symbols appearing in linked `.so` libraries (standard ELF interposition / callbacks).
        let export_all = output_kind == OutputKind::SharedLib || opts.export_dynamic;
        let mut export_descs: Vec<Result<u32, usize>> = Vec::new();
        let mut export_candidates: Vec<(u32, &str)> = Vec::new();
        for (g_idx, entry) in global_syms.entries.iter().enumerate() {
            if is_synthesized_linker_symbol(&entry.name, &entry.resolution) {
                continue;
            }
            let explicit_dyn_export = export_all
                || store.dso_sym_names.contains(&entry.name)
                || opts
                    .dynamic_list
                    .as_ref()
                    .is_some_and(|dl| dl.matches(&entry.name))
                || opts.version_script.as_ref().is_some_and(|vs| {
                    matches!(vs.classify(&entry.name), VersionVerdict::Global { .. })
                })
                || sym_export
                    .object_versions
                    .iter()
                    .any(|ov| ov.gsym_idx == g_idx as u32);
            let is_live_export = match entry.resolution {
                SymResolution::SharedDef(_) => {
                    gsym_to_copy_slot.contains_key(&(g_idx as u32))
                        || canonical_plt_gsyms.contains(&(g_idx as u32))
                }
                SymResolution::StrongDef(def) | SymResolution::WeakDef(def) => {
                    let vis = def.st_other & 0x3;
                    let sec_live = def.sec_id.is_none_or(|sid| gc.live_secs[sid as usize]);
                    explicit_dyn_export && sec_live && !matches!(vis, STV_HIDDEN | STV_INTERNAL)
                }
                SymResolution::CommonDef { max_size, .. } => {
                    explicit_dyn_export && gc.live_commons[g_idx] && max_size > 0
                }
                _ => false,
            };
            // `--version-script` `local:` (covers `CommonDef`, which has no visibility bits).
            if is_live_export && !sym_export.is_force_local(g_idx) {
                export_candidates
                    .push((export_descs.len() as u32, versioned_base_name(&entry.name)));
                export_descs.push(Ok(g_idx as u32));
            }
        }
        for (alias_idx, &(ss_idx, _)) in copy_alias_only.iter().enumerate() {
            export_candidates.push((
                export_descs.len() as u32,
                store.shared_syms[ss_idx].name.as_str(),
            ));
            export_descs.push(Err(alias_idx));
        }

        let mut gnu_hash = build_gnu_hash_section(&export_candidates, symoffset);
        // The symbol each COPY relocation names: the largest `.dynsym` entry at that slot.
        let mut copy_reloc_sym: Vec<Option<(u64, u32)>> = vec![None; copy_slots.len()];
        // `.dynsym` position (0-based) -> `shared_syms` index of a COPY alias no object names.
        let mut alias_shared_sym: FxHashMap<usize, usize> = FxHashMap::default();
        for ordered in &mut gnu_hash.ordered_exported_gsyms {
            let desc = export_descs[*ordered as usize];
            let dynsym_idx = (1 + dynsym_entries.len()) as u32;
            let plan = match desc {
                Ok(g_idx) => {
                    let entry = &global_syms.entries[g_idx as usize];
                    let mut copy_slot = None;
                    let mut canonical_plt = None;
                    let mut is_defined = true;
                    let (st_bind, st_type, st_other, st_size) = match entry.resolution {
                        SymResolution::StrongDef(def) => {
                            (STB_GLOBAL, def.st_type, def.st_other, def.size)
                        }
                        SymResolution::WeakDef(def) => {
                            (STB_WEAK, def.st_type, def.st_other, def.size)
                        }
                        SymResolution::CommonDef { max_size, .. } => {
                            (STB_GLOBAL, STT_OBJECT, STV_DEFAULT, max_size)
                        }
                        SymResolution::SharedDef(sdef) => {
                            if let Some(&slot_idx) = gsym_to_copy_slot.get(&g_idx) {
                                copy_slot = Some(slot_idx);
                                (sdef.st_bind, STT_OBJECT, STV_DEFAULT, sdef.size)
                            } else {
                                // Canonical PLT: `SHN_UNDEF` + `st_value = PLT slot VMA`.
                                is_defined = false;
                                canonical_plt = gsym_to_plt.get(&g_idx).copied();
                                let st_bind = if imported_gsym_has_strong_ref[g_idx as usize] {
                                    STB_GLOBAL
                                } else {
                                    STB_WEAK
                                };
                                (st_bind, STT_FUNC, STV_DEFAULT, 0)
                            }
                        }
                        _ => (STB_GLOBAL, STT_NOTYPE, STV_DEFAULT, 0),
                    };
                    // A canonical IFUNC is exported as the plain function its `.iplt` stub is,
                    // so every module agrees on its address.
                    let (st_type, st_size) = match ifunc.global(g_idx as usize) {
                        Some((_, ie)) if ie.canonical => (STT_FUNC, 0),
                        _ => (st_type, st_size),
                    };
                    gsym_to_dynsym.insert(g_idx, dynsym_idx);
                    DynSymEntryPlan {
                        gsym_idx: g_idx,
                        st_name: dynstr.intern(versioned_base_name(&entry.name)),
                        st_bind,
                        st_type,
                        st_other,
                        is_defined,
                        st_size,
                        copy_slot,
                        canonical_plt,
                    }
                }
                Err(alias_idx) => {
                    let (ss_idx, slot_idx) = copy_alias_only[alias_idx];
                    let ssym = &store.shared_syms[ss_idx];
                    alias_shared_sym.insert(dynsym_entries.len(), ss_idx);
                    DynSymEntryPlan {
                        gsym_idx: u32::MAX,
                        st_name: dynstr.intern(&ssym.name),
                        st_bind: ssym.st_bind,
                        st_type: STT_OBJECT,
                        st_other: STV_DEFAULT,
                        is_defined: true,
                        st_size: ssym.st_size,
                        copy_slot: Some(slot_idx),
                        canonical_plt: None,
                    }
                }
            };
            if let Some(slot_idx) = plan.copy_slot {
                let best = &mut copy_reloc_sym[slot_idx as usize];
                if best.is_none_or(|(best_size, _)| plan.st_size > best_size) {
                    *best = Some((plan.st_size, dynsym_idx));
                }
            }
            // Keep `ordered_exported_gsyms` meaning "global symbol index" for consumers.
            *ordered = plan.gsym_idx;
            dynsym_entries.push(plan);
        }
        for (slot, best) in copy_slots.iter_mut().zip(&copy_reloc_sym) {
            slot.reloc_dynsym_idx = best.map(|(_, dynsym_idx)| dynsym_idx).unwrap_or(0);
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
                RawDynRela::TlsDescLocal {
                    slot_idx,
                    sym_id,
                    addend,
                } => rela_dyn_plans.push(DynRelaPlan::TlsDescGotSlot {
                    slot_idx,
                    dynsym_idx: 0,
                    local_sym_id: Some(sym_id),
                    local_gsym_idx: None,
                    addend,
                }),
                RawDynRela::TlsDescGlobal {
                    slot_idx,
                    gsym_idx,
                    addend,
                    bind_sym,
                } => {
                    let dynsym_idx = gsym_to_dynsym
                        .get(&gsym_idx)
                        .copied()
                        .filter(|_| bind_sym)
                        .unwrap_or(0);
                    rela_dyn_plans.push(DynRelaPlan::TlsDescGotSlot {
                        slot_idx,
                        dynsym_idx,
                        local_sym_id: None,
                        local_gsym_idx: (dynsym_idx == 0).then_some(gsym_idx),
                        addend,
                    });
                }
                RawDynRela::TlsModuleSelf { slot_idx } => {
                    rela_dyn_plans.push(DynRelaPlan::TlsDtpModGotSlot {
                        slot_idx,
                        dynsym_idx: 0,
                    });
                }
                RawDynRela::TlsGdGlobal {
                    slot_idx,
                    gsym_idx,
                    addend,
                } => {
                    if let Some(&dynsym_idx) = gsym_to_dynsym.get(&gsym_idx) {
                        rela_dyn_plans.push(DynRelaPlan::TlsDtpModGotSlot {
                            slot_idx,
                            dynsym_idx,
                        });
                        rela_dyn_plans.push(DynRelaPlan::TlsDtpOffGotSlot {
                            slot_idx: slot_idx + 1,
                            dynsym_idx,
                            addend,
                        });
                    } else {
                        // Not in `.dynsym`, so it can only be this module's own symbol.
                        rela_dyn_plans.push(DynRelaPlan::TlsDtpModGotSlot {
                            slot_idx,
                            dynsym_idx: 0,
                        });
                    }
                }
                _ => {}
            }
        }

        // `.gnu.version_r`: the version every `.dynsym` entry bound to a shared-library
        // symbol was linked against (`memcpy@GLIBC_2.17`), so `ld.so` binds it to that exact
        // version and reports a too-old library up front.
        let mut dynsym_need: Vec<Option<(u32, u32)>> = vec![None; dynsym_entries.len()];
        if store.shared_libs.iter().any(|dso| !dso.version_names.is_empty()) {
            let index = shared_sym_index.get_or_insert_with(|| {
                store
                    .shared_syms
                    .iter()
                    .enumerate()
                    .map(|(i, ss)| ((ss.dso_id, ss.name.as_str()), i))
                    .collect()
            });
            for (pos, dsym) in dynsym_entries.iter().enumerate() {
                let ss_idx = if dsym.gsym_idx == u32::MAX {
                    alias_shared_sym.get(&pos).copied()
                } else {
                    let entry = &global_syms.entries[dsym.gsym_idx as usize];
                    match entry.resolution {
                        SymResolution::SharedDef(sdef)
                            if !is_linker_defined_symbol(&entry.name) =>
                        {
                            index.get(&(sdef.dso_id, entry.name.as_str())).copied()
                        }
                        _ => None,
                    }
                };
                if let Some(ssym) = ss_idx.map(|i| &store.shared_syms[i])
                    && let Some(ver_idx) = ssym.ver_idx
                {
                    dynsym_need[pos] = Some((ssym.dso_id, ver_idx));
                }
            }
        }
        // Version indices: 1 is the base definition, `2..` the output's own definitions, then
        // one per required `(library, version)` in library order.
        let mut need_files: Vec<VerNeedFile> = Vec::new();
        let mut need_ndx: FxHashMap<(u32, u32), u16> = FxHashMap::default();
        let mut next_need_ndx = 2 + sym_export.verdefs.len();
        for dso in &store.shared_libs {
            let mut versions: Vec<VerNeedVersion> = Vec::new();
            for &(dso_id, ver_idx) in dynsym_need.iter().flatten() {
                if dso_id != dso.dso_id || need_ndx.contains_key(&(dso_id, ver_idx)) {
                    continue;
                }
                if next_need_ndx >= 0x7fff {
                    return Err(LinkError::Parse(
                        "too many symbol versions for .gnu.version".to_string(),
                    ));
                }
                need_ndx.insert((dso_id, ver_idx), next_need_ndx as u16);
                versions.push(VerNeedVersion {
                    name: dso.version_names[ver_idx as usize].clone(),
                    ndx: next_need_ndx as u16,
                });
                next_need_ndx += 1;
            }
            if !versions.is_empty() {
                need_files.push(VerNeedFile {
                    file: dso.soname.clone(),
                    versions,
                });
            }
        }

        // `.gnu.version` (one index per `.dynsym` entry) + `.gnu.version_d` for the output's
        // own version definitions: index 1 is the `VER_FLG_BASE` definition named after the
        // output, `2..` the `--version-script` nodes and `.symver` versions.
        if !sym_export.verdefs.is_empty() || !need_files.is_empty() {
            let mut versym = Vec::with_capacity(1 + dynsym_entries.len());
            versym.push(VER_NDX_LOCAL);
            for (pos, dsym) in dynsym_entries.iter().enumerate() {
                let defined_here =
                    dsym.is_defined && dsym.copy_slot.is_none() && dsym.gsym_idx != u32::MAX;
                versym.push(if let Some(need) = dynsym_need[pos] {
                    need_ndx[&need]
                } else if defined_here {
                    sym_export.versym_of(dsym.gsym_idx as usize)
                } else {
                    VER_NDX_GLOBAL
                });
            }
            dyn_plan.versym = versym;
        }
        if !sym_export.verdefs.is_empty() {
            let base_name = opts
                .soname
                .as_deref()
                .filter(|s| !s.is_empty())
                .unwrap_or(opts.base_version_name.as_str());
            dyn_plan.verdef_bytes =
                build_verdef_section(base_name, &sym_export.verdefs, |s| dynstr.intern(s));
            dyn_plan.verdef_count = 1 + sym_export.verdefs.len() as u32;
        }
        if !need_files.is_empty() {
            dyn_plan.verneed_bytes = build_verneed_section(&need_files, |s| dynstr.intern(s));
            dyn_plan.verneed_count = need_files.len() as u32;
        }

        for (slot_idx, slot) in copy_slots.iter().enumerate() {
            rela_dyn_plans.push(DynRelaPlan::Copy {
                slot_idx: slot_idx as u32,
                dynsym_idx: slot.reloc_dynsym_idx,
            });
        }
        // `IRELATIVE` last: a resolver may rely on every other relocation of the output.
        // With a `.plt`, the `.igot.plt` ones go behind the `JUMP_SLOT`s of `.rela.plt` (as
        // GNU ld places them): `ld.so` relocates `DT_RELA` before `DT_JMPREL`, so a resolver
        // run from `.rela.dyn` that calls an imported function would go through a `.got.plt`
        // slot that is not rebased (PIE / `-shared`) or not bound (`-z now`) yet.
        let rela_plt_irelative = if plt_gsyms.is_empty() {
            for ifunc_idx in 0..ifunc.entries.len() as u32 {
                rela_dyn_plans.push(DynRelaPlan::IRelativeIgot { ifunc_idx });
            }
            0
        } else {
            ifunc.entries.len() as u32
        };
        rela_dyn_plans.append(&mut ifunc_data_relas);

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
                arch,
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
                        if d.sec_id.is_none_or(|s| gc.live_secs[s as usize]) =>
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
        if let Some(ref init_sym) = opts.init_symbol {
            if let Some(gi) = live_def_gsym(init_sym) {
                dyn_tags.push(DynTagKind::InitVma(gi));
            }
        } else if has_init_sec && let Some(gi) = live_def_gsym("_init") {
            dyn_tags.push(DynTagKind::InitVma(gi));
        }
        if let Some(ref fini_sym) = opts.fini_symbol {
            if let Some(gi) = live_def_gsym(fini_sym) {
                dyn_tags.push(DynTagKind::FiniVma(gi));
            }
        } else if has_fini_sec && let Some(gi) = live_def_gsym("_fini") {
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
        if !dyn_plan.versym.is_empty() {
            dyn_tags.push(DynTagKind::VerSymVma);
        }
        if dyn_plan.verdef_count != 0 {
            dyn_tags.push(DynTagKind::VerDefVma);
            dyn_tags.push(DynTagKind::Const(
                DT_VERDEFNUM,
                dyn_plan.verdef_count as u64,
            ));
        }
        if dyn_plan.verneed_count != 0 {
            dyn_tags.push(DynTagKind::VerNeedVma);
            dyn_tags.push(DynTagKind::Const(
                DT_VERNEEDNUM,
                dyn_plan.verneed_count as u64,
            ));
        }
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
        let mut dt_flags = 0u64;
        let mut dt_flags_1 = 0u64;
        if output_kind == OutputKind::SharedLib && has_static_tls_reloc {
            dt_flags |= DF_STATIC_TLS;
        }
        if output_kind == OutputKind::SharedLib
            && opts.symbolic == SymbolicMode::All
            && opts.dynamic_list.is_none()
        {
            dyn_tags.push(DynTagKind::Const(DT_SYMBOLIC, 0));
            dt_flags |= DF_SYMBOLIC;
        }
        if output_kind == OutputKind::PieExec {
            dt_flags_1 |= DF_1_PIE;
        }
        if opts.bind_now {
            // `-z now`: resolve every `JUMP_SLOT` at load time (lets `.got.plt` join RELRO).
            dyn_tags.push(DynTagKind::Const(DT_BIND_NOW, 0));
            dt_flags |= DF_BIND_NOW;
            dt_flags_1 |= DF_1_NOW;
        }
        if dt_flags != 0 {
            dyn_tags.push(DynTagKind::Const(DT_FLAGS, dt_flags));
        }
        if dt_flags_1 != 0 {
            dyn_tags.push(DynTagKind::Const(DT_FLAGS_1, dt_flags_1));
        }
        dyn_tags.push(DynTagKind::Const(DT_NULL, 0));

        dyn_plan.dynstr_bytes = dynstr.bytes;
        dyn_plan.dynsym_entries = dynsym_entries;
        dyn_plan.gsym_to_dynsym = gsym_to_dynsym;
        dyn_plan.gnu_hash = Some(gnu_hash);
        dyn_plan.plt_gsyms = plt_gsyms;
        dyn_plan.rela_plt_irelative = rela_plt_irelative;
        dyn_plan.gsym_to_plt = gsym_to_plt;
        dyn_plan.canonical_plt_gsyms = canonical_plt_gsyms;
        dyn_plan.copy_slots = copy_slots;
        dyn_plan.gsym_to_copy_slot = gsym_to_copy_slot;
        dyn_plan.rela_dyn_plans = rela_dyn_plans;
        dyn_plan.relacount = relacount;
        dyn_plan.dyn_tags = dyn_tags;
        dyn_plan.gsym_data_preemptible = global_syms
            .entries
            .iter()
            .enumerate()
            .map(|(g_idx, entry)| preemptible(g_idx, &entry.resolution, &entry.name, false))
            .collect();
    }

    // `--symbol-ordering-file`: priority of each input section = the smallest file position of
    // a symbol it defines (an ICF-folded section passes its symbols on to the kept copy).
    let n_secs_total = store.secs.len();
    let mut sec_order_prio: Vec<u32> = Vec::new();
    let mut common_order_prio: FxHashMap<u32, u32> = FxHashMap::default();
    if !opts.symbol_ordering.is_empty() {
        sec_order_prio = vec![UNRANKED; n_secs_total];
        let mut order_of: FxHashMap<&str, u32> = FxHashMap::default();
        for (pos, name) in opts.symbol_ordering.iter().enumerate() {
            order_of.entry(name.as_str()).or_insert(pos as u32);
        }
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
                let name = store.syms.name[si].as_str();
                let Some(&pos) = order_of.get(name) else {
                    continue;
                };
                // Only the definition that won symbol resolution places its section.
                if store.syms.st_bind[si] != STB_LOCAL {
                    let wins = global_syms.by_name.get(name).is_some_and(|&gi| {
                        matches!(
                            global_syms.entries[gi].resolution,
                            SymResolution::StrongDef(d) | SymResolution::WeakDef(d)
                                if d.sec_id == Some(sid)
                        )
                    });
                    if !wins {
                        continue;
                    }
                }
                let canon = icf.canonical_sec[sid as usize] as usize;
                sec_order_prio[canon] = sec_order_prio[canon].min(pos);
            }
        }
        for (g_idx, entry) in global_syms.entries.iter().enumerate() {
            if matches!(entry.resolution, SymResolution::CommonDef { .. })
                && let Some(&pos) = order_of.get(entry.name.as_str())
            {
                common_order_prio.insert(g_idx as u32, pos);
            }
        }
    }
    let order_prio_of =
        |sec_id: usize| -> u32 { sec_order_prio.get(sec_id).copied().unwrap_or(UNRANKED) };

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
            || coalesced_eh_secs.contains(&(sec_id as u32))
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
                order_prio: order_prio_of(sec_id),
                sort_key: (store.secs.obj_id[sec_id], store.secs.orig_shndx[sec_id], 0),
                payload: ChunkPayload::TDataSec(sec_id as u32),
            });
            continue;
        }

        let (seg_kind, out_name, rank) =
            classify_input_section(arch, name, sh_type, sh_flags, is_dynamic, use_post_bss_fatbin);
        let is_nobits = sh_type == SHT_NOBITS;
        let large_flag = if is_x86_64_large_data_section(arch, sh_flags) && sh_type != SHT_NOTE {
            SHF_X86_64_LARGE
        } else {
            0
        };
        let norm_flags = large_flag
            | match seg_kind {
                SegmentKind::RxCode => SHF_ALLOC | SHF_EXECINSTR,
                SegmentKind::RoHeaderData | SegmentKind::RoData | SegmentKind::RoFatbin => {
                    SHF_ALLOC
                }
                SegmentKind::RwData | SegmentKind::RwLarge => SHF_ALLOC | SHF_WRITE,
            };
        // Startup / teardown code and `.eh_frame` keep link order, while `.init_array.*` /
        // `.fini_array.*` / `.preinit_array.*` / `.ctors.*` / `.dtors.*` implement GNU ld's
        // `SORT_BY_INIT_PRIORITY` (ascending priority `0..=65535` ahead of unprioritized `UNRANKED`,
        // preserving `(obj_id, orig_shndx)` link order within each priority bucket).
        let order_prio = if matches!(
            out_name.as_str(),
            ".init_array" | ".fini_array" | ".preinit_array"
        ) {
            init_fini_priority_key(name)
        } else if sh_type == SHT_NOTE || matches!(out_name.as_str(), ".init" | ".fini" | ".eh_frame")
        {
            UNRANKED
        } else {
            order_prio_of(sec_id)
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
            order_prio,
            // Sub-order 1: a pre-section veneer island sorts at 0, a post-section island at 2.
            sort_key: (store.secs.obj_id[sec_id], store.secs.orig_shndx[sec_id], 1),
            payload: if is_nobits {
                ChunkPayload::BssSec(sec_id as u32)
            } else {
                ChunkPayload::InputSec(sec_id as u32)
            },
        });
    }

    if !sec_order_prio.is_empty() {
        // Stable: unranked `.tbss` inputs keep their link order behind the ranked ones.
        tbss_sec_ids.sort_by_key(|&sid| sec_order_prio[sid as usize]);
    }

    let ro_seg_for_synth = if is_dynamic {
        SegmentKind::RoHeaderData
    } else {
        SegmentKind::RoData
    };
    // IFUNC machinery: `.iplt` stubs, their `.igot.plt` slots and, in a static executable,
    // the `.rela.iplt` table the startup code walks (`__rela_iplt_start` .. `__rela_iplt_end`).
    let n_ifunc = ifunc.entries.len() as u64;
    if n_ifunc > 0 {
        base_pending.push(PendingChunk {
            seg_kind: SegmentKind::RxCode,
            order_rank: 1,
            out_sec_name: ".iplt".to_string(),
            sh_type: SHT_PROGBITS,
            sh_flags: SHF_ALLOC | SHF_EXECINSTR,
            entsize: IPLT_ENTRY_SIZE,
            align: 16,
            size: n_ifunc * IPLT_ENTRY_SIZE,
            is_nobits: false,
            order_prio: UNRANKED,
            sort_key: (0, 0, 0),
            payload: ChunkPayload::Iplt,
        });
        base_pending.push(PendingChunk {
            seg_kind: SegmentKind::RwData,
            order_rank: 16, // Inside the RELRO prefix: final once the resolvers have run.
            out_sec_name: ".igot.plt".to_string(),
            sh_type: SHT_PROGBITS,
            sh_flags: SHF_ALLOC | SHF_WRITE,
            entsize: 8,
            align: 8,
            size: n_ifunc * 8,
            is_nobits: false,
            order_prio: UNRANKED,
            sort_key: (0, 0, 0),
            payload: ChunkPayload::IgotPlt,
        });
        if !is_dynamic {
            base_pending.push(PendingChunk {
                seg_kind: SegmentKind::RoData,
                order_rank: 7,
                out_sec_name: ".rela.iplt".to_string(),
                sh_type: SHT_RELA,
                sh_flags: SHF_ALLOC | SHF_INFO_LINK,
                entsize: ELF64_RELA_SIZE as u64,
                align: 8,
                size: n_ifunc * (ELF64_RELA_SIZE as u64),
                is_nobits: false,
                order_prio: UNRANKED,
                sort_key: (0, 0, 0),
                payload: ChunkPayload::RelaIplt,
            });
        }
    }
    if let Some(note_sz) = opts.build_id.note_section_size() {
        base_pending.push(PendingChunk {
            seg_kind: ro_seg_for_synth,
            order_rank: 2,
            out_sec_name: ".note.gnu.build-id".to_string(),
            sh_type: SHT_NOTE,
            sh_flags: SHF_ALLOC,
            entsize: 0,
            align: 4,
            size: note_sz,
            is_nobits: false,
            order_prio: UNRANKED,
            sort_key: (0, 0, 0),
            payload: ChunkPayload::BuildIdNote,
        });
    }
    if let Some(ref eh_plan) = eh_pre_plan
        && eh_plan.eh_frame_size > 0
    {
        if eh_plan.eh_hdr_size > 0 {
            base_pending.push(PendingChunk {
                seg_kind: ro_seg_for_synth,
                order_rank: 17,
                out_sec_name: ".eh_frame_hdr".to_string(),
                sh_type: SHT_PROGBITS,
                sh_flags: SHF_ALLOC,
                entsize: 0,
                align: 4,
                size: eh_plan.eh_hdr_size,
                is_nobits: false,
                order_prio: UNRANKED,
                sort_key: (0, 0, 0),
                payload: ChunkPayload::EhFrameHdr,
            });
        }
        base_pending.push(PendingChunk {
            seg_kind: ro_seg_for_synth,
            order_rank: 18,
            out_sec_name: ".eh_frame".to_string(),
            sh_type: eh_plan.eh_frame_sh_type,
            sh_flags: SHF_ALLOC,
            entsize: 0,
            align: 8,
            size: eh_plan.eh_frame_size,
            is_nobits: false,
            order_prio: UNRANKED,
            sort_key: (0, 0, 0),
            payload: ChunkPayload::EhFrame,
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
                order_prio: UNRANKED,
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
                order_prio: UNRANKED,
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
            order_prio: UNRANKED,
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
            order_prio: UNRANKED,
            sort_key: (0, 0, 0),
            payload: ChunkPayload::DynStr,
        });
        // Same rank as `.dynstr`: the name tie-break orders `.dynstr`, `.gnu.version`,
        // `.gnu.version_d`, `.gnu.version_r`.
        if !dyn_plan.versym.is_empty() {
            base_pending.push(PendingChunk {
                seg_kind: SegmentKind::RoHeaderData,
                order_rank: 5,
                out_sec_name: ".gnu.version".to_string(),
                sh_type: SHT_GNU_VERSYM,
                sh_flags: SHF_ALLOC,
                entsize: 2,
                align: 2,
                size: (dyn_plan.versym.len() * 2) as u64,
                is_nobits: false,
                order_prio: UNRANKED,
                sort_key: (0, 0, 0),
                payload: ChunkPayload::VerSym,
            });
        }
        if dyn_plan.verdef_count != 0 {
            base_pending.push(PendingChunk {
                seg_kind: SegmentKind::RoHeaderData,
                order_rank: 5,
                out_sec_name: ".gnu.version_d".to_string(),
                sh_type: SHT_GNU_VERDEF,
                sh_flags: SHF_ALLOC,
                entsize: 0,
                align: 8,
                size: dyn_plan.verdef_bytes.len() as u64,
                is_nobits: false,
                order_prio: UNRANKED,
                sort_key: (0, 0, 0),
                payload: ChunkPayload::VerDef,
            });
        }
        if dyn_plan.verneed_count != 0 {
            base_pending.push(PendingChunk {
                seg_kind: SegmentKind::RoHeaderData,
                order_rank: 5,
                out_sec_name: ".gnu.version_r".to_string(),
                sh_type: SHT_GNU_VERNEED,
                sh_flags: SHF_ALLOC,
                entsize: 0,
                align: 8,
                size: dyn_plan.verneed_bytes.len() as u64,
                is_nobits: false,
                order_prio: UNRANKED,
                sort_key: (0, 0, 0),
                payload: ChunkPayload::VerNeed,
            });
        }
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
                order_prio: UNRANKED,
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
                size: ((n_plt + dyn_plan.rela_plt_irelative as usize) * ELF64_RELA_SIZE) as u64,
                is_nobits: false,
                order_prio: UNRANKED,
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
                order_prio: UNRANKED,
                sort_key: (0, 0, 0),
                payload: ChunkPayload::Plt,
            });
            base_pending.push(PendingChunk {
                seg_kind: SegmentKind::RwData,
                // Lazy binding rewrites `.got.plt` at run time, so it is the first post-RELRO
                // mutable section; under `-z now` it is final after load and joins RELRO.
                order_rank: if opts.bind_now { 17 } else { 20 },
                out_sec_name: ".got.plt".to_string(),
                sh_type: SHT_PROGBITS,
                sh_flags: SHF_ALLOC | SHF_WRITE,
                entsize: 8,
                align: 8,
                size: ((3 + n_plt) * 8) as u64,
                is_nobits: false,
                order_prio: UNRANKED,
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
            order_prio: UNRANKED,
            sort_key: (0, 0, 0),
            payload: ChunkPayload::Dynamic,
        });
    }

    for (slot_idx, slot) in dyn_plan.copy_slots.iter().enumerate() {
        base_pending.push(PendingChunk {
            seg_kind: SegmentKind::RwData,
            order_rank: 27,
            out_sec_name: ".bss".to_string(),
            sh_type: SHT_NOBITS,
            sh_flags: SHF_ALLOC | SHF_WRITE,
            entsize: 0,
            align: slot.align,
            size: slot.size,
            is_nobits: true,
            order_prio: UNRANKED,
            sort_key: (0, slot_idx as u32, 0),
            payload: ChunkPayload::CopyRel(slot_idx as u32),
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
            order_prio: UNRANKED,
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
            order_prio: UNRANKED,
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
                order_prio: common_order_prio
                    .get(&(g_idx as u32))
                    .copied()
                    .unwrap_or(UNRANKED),
                sort_key: (min_obj, g_idx as u32, 0),
                payload: ChunkPayload::CommonSym(g_idx as u32),
            });
        }
    }

    // 5. Fixed-point iteration of the `AlignAffine` exclusive prefix-sum layout + AArch64
    //    `CALL26`/`JUMP26` range-extension veneer synthesis. Inserting a veneer island moves every
    //    later chunk, which can push further branches out of range, so a round that adds veneers
    //    is ALWAYS followed by a fresh layout pass; the loop ends only on a round that adds none.
    //
    //    Each caller section owns up to two islands: one immediately before it and one immediately
    //    after it. A branch uses whichever is closer, so a section larger than the branch range
    //    still reaches a veneer from both of its ends.
    const MAX_VENEER_ROUNDS: usize = 64;
    let mut veneers_by_island: FxHashMap<(u32, bool), Vec<VeneerTarget>> = FxHashMap::default();
    let mut reloc_to_veneer: FxHashMap<u32, (u32, bool, u32)> = FxHashMap::default();
    let veneer_limit = opts.veneer_range_bytes.clamp(64, 0x0800_0000) as i128;

    let eh_sec_info_vec: Vec<(u32, bool)> = eh_pre_plan
        .as_ref()
        .map(|p| p.eh_sec_info.clone())
        .unwrap_or_default();

    let mut converged_trial = None;
    let mut final_eh_bytes = Vec::new();
    let mut final_eh_hdr_bytes = Vec::new();

    'eh_size_loop: for _eh_pass in 0..2 {
        let eh_sec_info_slice: &[(u32, bool)] = &eh_sec_info_vec;
        converged_trial = None;
        for _veneer_round in 0..MAX_VENEER_ROUNDS {
            let mut pending = base_pending.clone();
            for (&(caller_sec_id, is_pre), stubs) in &veneers_by_island {
                if stubs.is_empty() {
                    continue;
                }
                let si = caller_sec_id as usize;
                let (_, out_nm, rank) = classify_input_section(
                    arch,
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
                    // Stays glued to its caller section wherever that is ranked.
                    order_prio: order_prio_of(si),
                    sort_key: (
                        store.secs.obj_id[si],
                        store.secs.orig_shndx[si],
                        if is_pre { 0 } else { 2 },
                    ),
                    payload: ChunkPayload::VeneerIsland {
                        caller_sec_id,
                        is_pre,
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
                &ifunc,
                has_tls,
                max_tls_align,
                &tbss_sec_ids,
                eh_sec_info_slice,
                tls_relax.dtpoff_as_tpoff,
                pending,
            )?;

            if arch != Arch::AArch64 {
                converged_trial = Some(trial);
                break;
            }

            // Check all live canonical executable `R_AARCH64_CALL26` / `R_AARCH64_JUMP26` relocations
            // that do not have a veneer yet against `veneer_limit` (`veneer_range_bytes`).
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
                let caller_size = store.secs.sh_size[sec_id];
                let (r_start, r_end) = store.secs.reloc_range[sec_id];
                for rel_id in r_start..r_end {
                    let ri = rel_id as usize;
                    let r_type = store.relocs.r_type[ri];
                    if !matches!(r_type, R_AARCH64_CALL26 | R_AARCH64_JUMP26) {
                        continue;
                    }
                    if reloc_to_veneer.contains_key(&rel_id)
                        || tls_relax.by_reloc.get(&rel_id) == Some(&TlsRelax::SkipCall)
                    {
                        continue;
                    }
                    let r_offset = store.relocs.r_offset[ri];
                    let r_addend = store.relocs.r_addend[ri];
                    let sym_id = store.relocs.sym_id[ri] as usize;
                    let bind = store.syms.st_bind[sym_id];

                    let (vtarget, target_vma) = if bind == STB_LOCAL {
                        let tv =
                            (trial.input_sym_vma[sym_id] as i64).wrapping_add(r_addend) as u64;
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
                            // Skip unresolved locally-bound `WeakUndefined` (`0`): AAELF64 rewrites
                            // the branch to `NOP` instead of synthesizing a veneer to VMA 0.
                            if !is_linker_defined_symbol(sname)
                                && matches!(
                                    global_syms.entries[g_idx].resolution,
                                    SymResolution::WeakUndefined { .. }
                                )
                            {
                                continue;
                            }
                            let tv = (trial.global_sym_vma[g_idx] as i64).wrapping_add(r_addend)
                                as u64;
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
                        // The pre-island ends at the section start, the post-island begins at its end:
                        // use whichever is closer to this branch (ties go to the post-island).
                        let is_pre = r_offset < caller_size.saturating_sub(r_offset);
                        let list = veneers_by_island.entry((sec_id as u32, is_pre)).or_default();
                        let stub_idx = if let Some(pos) = list.iter().position(|&t| t == vtarget) {
                            pos as u32
                        } else {
                            let idx = list.len() as u32;
                            list.push(vtarget);
                            idx
                        };
                        reloc_to_veneer.insert(rel_id, (sec_id as u32, is_pre, stub_idx));
                        added_any = true;
                    }
                }
            }

            if !added_any {
                // `trial` was laid out with exactly the islands recorded in `veneers_by_island`.
                converged_trial = Some(trial);
                break;
            }
        }

        if let (Some(eh_plan), Some(trial_ref)) = (&mut eh_pre_plan, &converged_trial)
            && eh_plan.eh_frame_size > 0
        {
            let want_hdr = eh_plan.eh_hdr_size > 0;
            let (eh_bytes, hdr_bytes) = link_final_eh_frame_sections(
                arch,
                &eh_plan.eh_sec_info,
                store,
                global_syms,
                gc,
                icf,
                trial_ref,
                want_hdr,
            )?;
            if eh_bytes.len() as u64 != eh_plan.eh_frame_size
                || hdr_bytes.len() as u64 != eh_plan.eh_hdr_size
            {
                eh_plan.eh_frame_size = eh_bytes.len() as u64;
                eh_plan.eh_hdr_size = hdr_bytes.len() as u64;
                for chunk in &mut base_pending {
                    match chunk.payload {
                        ChunkPayload::EhFrame => chunk.size = eh_plan.eh_frame_size,
                        ChunkPayload::EhFrameHdr => chunk.size = eh_plan.eh_hdr_size,
                        _ => {}
                    }
                }
                continue 'eh_size_loop;
            }
            final_eh_bytes = eh_bytes;
            final_eh_hdr_bytes = hdr_bytes;
        }
        break;
    }

    let veneer_overflow_err = |rel_id: u32, caller_sec_id: u32, detail: String| {
        let si = caller_sec_id as usize;
        LinkError::RelocOverflow {
            object: store.objs.name[store.secs.obj_id[si] as usize].clone(),
            section: store.secs.name[si].clone(),
            offset: store.relocs.r_offset[rel_id as usize],
            r_type: store.relocs.r_type[rel_id as usize],
            detail,
        }
    };

    let Some(mut layout) = converged_trial else {
        // Still adding veneers after `MAX_VENEER_ROUNDS` layouts: refuse to emit a binary whose
        // island contents and branch redirections disagree.
        let (rel_id, caller_sec_id) = reloc_to_veneer
            .iter()
            .map(|(&rel_id, &(caller_sec_id, _, _))| (rel_id, caller_sec_id))
            .min()
            .unwrap_or((0, 0));
        return Err(veneer_overflow_err(
            rel_id,
            caller_sec_id,
            format!(
                "AArch64 range-extension veneer layout did not converge after \
                 {MAX_VENEER_ROUNDS} rounds ({} veneered branches)",
                reloc_to_veneer.len()
            ),
        ));
    };

    if !reloc_to_veneer.is_empty() {
        let mut island_vmas: FxHashMap<(u32, bool), u64> = FxHashMap::default();
        for pc in &layout.placed_chunks {
            if let ChunkPayload::VeneerIsland {
                caller_sec_id,
                is_pre,
                ..
            } = pc.payload
            {
                island_vmas.insert((caller_sec_id, is_pre), pc.vma);
            }
        }
        // Deterministic order so the reported relocation does not depend on hash iteration.
        let mut veneered: Vec<(u32, (u32, bool, u32))> = reloc_to_veneer.into_iter().collect();
        veneered.sort_unstable();
        for (rel_id, (caller_sec_id, is_pre, stub_idx)) in veneered {
            let Some(&ivma) = island_vmas.get(&(caller_sec_id, is_pre)) else {
                return Err(veneer_overflow_err(
                    rel_id,
                    caller_sec_id,
                    "internal error: veneer island missing from the converged layout".to_string(),
                ));
            };
            let veneer_vma = ivma + (stub_idx as u64) * 16;
            let branch_pc =
                layout.sec_vma[caller_sec_id as usize] + store.relocs.r_offset[rel_id as usize];
            let diff = (veneer_vma as i128) - (branch_pc as i128);
            // A branch deep inside a section larger than twice the range reaches neither island.
            if diff < -veneer_limit || diff >= veneer_limit {
                return Err(veneer_overflow_err(
                    rel_id,
                    caller_sec_id,
                    format!(
                        "branch at {branch_pc:#x} cannot reach its range-extension veneer at \
                         {veneer_vma:#x} ({} bytes away, limit {veneer_limit:#x}): the \
                         containing section is too large; split it (-ffunction-sections)",
                        diff.unsigned_abs()
                    ),
                ));
            }
            layout.reloc_veneer_vma.insert(rel_id, veneer_vma);
        }
        layout.veneers_inserted = veneers_by_island.values().map(|v| v.len()).sum();
    }
    layout.eh_frame_bytes = final_eh_bytes;
    layout.eh_frame_hdr_bytes = final_eh_hdr_bytes;
    layout.build_id = opts.build_id.clone();
    layout.retain_symbols = opts.retain_symbols.clone();
    layout.symtab_force_local = opts.sym_export.force_local.clone();
    layout.symtab_default_version = opts
        .sym_export
        .object_versions
        .iter()
        .filter(|v| v.is_default)
        .map(|v| (v.gsym_idx, v.version.clone()))
        .collect();
    layout.tls_dtpoff_as_tpoff = tls_relax.dtpoff_as_tpoff;
    layout.tls_relax = tls_relax.by_reloc;
    // An `STT_GNU_IFUNC` symbol of the output (even one nothing references) needs a loader
    // that knows the GNU extension.
    layout.has_gnu_ifunc = layout.has_gnu_ifunc
        || (0..store.objs.len()).any(|obj_id| {
            store.objs.active[obj_id] && {
                let (s_start, s_end) = store.objs.sym_range[obj_id];
                (s_start..s_end).any(|s| {
                    store.syms.st_type[s as usize] == STT_GNU_IFUNC
                        && store.syms.sec_id[s as usize]
                            .is_some_and(|sid| gc.live_secs[sid as usize])
                })
            }
        });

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
    got_map: &FxHashMap<GotKey, u32>,
    dyn_plan: &DynamicLinkPlan,
    ifunc: &IfuncPlan,
    has_tls: bool,
    max_tls_align: u64,
    tbss_sec_ids: &[u32],
    eh_sec_info: &[(u32, bool)],
    tls_module_base_at_tp: bool,
    mut pending: Vec<PendingChunk>,
) -> Result<LinkLayout, LinkError> {
    let is_dynamic = output_kind.is_dynamic();

    // Precompute max `sh_addralign` per `(SegmentKind, out_sec_name, [note_align])` so `SHT_NOTE`
    // sections of equal alignment group contiguously into minimal `PT_NOTE` program headers
    // without ever mixing 4-byte-aligned and 8-byte-aligned notes in one section or `PT_NOTE`!
    let out_sec_key = |c: &PendingChunk| -> (SegmentKind, String, u64) {
        let note_al = if c.sh_type == SHT_NOTE {
            c.align.max(1)
        } else {
            0
        };
        (c.seg_kind, c.out_sec_name.clone(), note_al)
    };
    let mut max_out_align: FxHashMap<(SegmentKind, String, u64), u64> = FxHashMap::default();
    for c in &pending {
        let entry = max_out_align.entry(out_sec_key(c)).or_insert(1);
        *entry = (*entry).max(c.align);
    }

    // Sort deterministically by `(seg_kind, is_nobits, order_rank, [note_align], out_sec_name, sort_key)`.
    pending.sort_unstable_by(|a, b| {
        let note_al_a = if a.sh_type == SHT_NOTE {
            max_out_align[&out_sec_key(a)]
        } else {
            0
        };
        let note_al_b = if b.sh_type == SHT_NOTE {
            max_out_align[&out_sec_key(b)]
        } else {
            0
        };
        (a.seg_kind, a.is_nobits, a.order_rank, note_al_a)
            .cmp(&(b.seg_kind, b.is_nobits, b.order_rank, note_al_b))
            .then_with(|| a.out_sec_name.cmp(&b.out_sec_name))
            .then_with(|| a.order_prio.cmp(&b.order_prio))
            .then_with(|| a.sort_key.cmp(&b.sort_key))
    });

    // Promote first chunk of each coalesced `OutputSection` to max `sh_addralign`!
    let mut seen_out_sec: FxHashMap<(SegmentKind, String, u64), bool> = FxHashMap::default();
    for c in &mut pending {
        let key = out_sec_key(c);
        if !seen_out_sec.contains_key(&key) {
            seen_out_sec.insert(key.clone(), true);
            c.align = max_out_align[&key];
        }
    }

    // Ensure `.tdata` (or first `RwData` chunk when only `.tbss` exists) respects `max_tls_align`,
    // and in dynamic outputs align the first post-RELRO chunk (`order_rank >= 20`) to the largest
    // page size the target may run with (`arch.max_page_align()`: 64 KiB on AArch64, 4 KiB on
    // x86-64) so `PT_GNU_RELRO` `mprotect(..., PROT_READ)` covers the whole RELRO prefix and NEVER
    // overlaps `.got.plt`, `.data`, or `.bss`, whatever page size the kernel uses!
    let relro_align = arch.max_page_align();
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
                c.align = c.align.max(relro_align);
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
            SegmentKind::RwLarge,
        ]
    } else {
        &[
            SegmentKind::RxCode,
            SegmentKind::RoData,
            SegmentKind::RwData,
            SegmentKind::RoFatbin,
            SegmentKind::RwLarge,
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

    // Group `SHT_NOTE` output sections into contiguous same-alignment `PT_NOTE` segments.
    // Because each output section's first chunk is promoted to `os_align` (a power of two >= every
    // chunk's `align`), intra-section offsets and zero-gap adjacency (`prev_size % os_align == 0`)
    // are strictly invariant to `headers_size`!
    let mut note_sec_specs: Vec<(SegmentKind, String, u64, u64)> = Vec::new();
    {
        let mut i = 0usize;
        while i < pending.len() {
            if pending[i].sh_type != SHT_NOTE || pending[i].is_nobits {
                i += 1;
                continue;
            }
            let key = out_sec_key(&pending[i]);
            let os_align = pending[i].align.max(1);
            let mut rel_off = 0u64;
            while i < pending.len()
                && pending[i].sh_type == SHT_NOTE
                && !pending[i].is_nobits
                && out_sec_key(&pending[i]) == key
            {
                rel_off = align_up(rel_off, pending[i].align) + pending[i].size;
                i += 1;
            }
            if rel_off > 0 {
                note_sec_specs.push((key.0, key.1, os_align, rel_off));
            }
        }
    }
    let mut note_sec_groups: Vec<Vec<(SegmentKind, String, u64)>> = Vec::new();
    let mut prev_note_meta: Option<(SegmentKind, u64, u64)> = None;
    for (sk, nm, os_align, os_size) in note_sec_specs {
        let can_coalesce = prev_note_meta.is_some_and(|(psk, pal, psz)| {
            psk == sk && pal == os_align && (psz % os_align == 0)
        });
        if can_coalesce && let Some(last_grp) = note_sec_groups.last_mut() {
            last_grp.push((sk, nm, os_align));
        } else {
            note_sec_groups.push(vec![(sk, nm, os_align)]);
        }
        prev_note_meta = Some((sk, os_align, os_size));
    }

    let has_eh_frame_hdr = pending
        .iter()
        .any(|c| matches!(c.payload, ChunkPayload::EhFrameHdr) && c.size > 0);

    // Exact program header count:
    // - StaticExec: `active_seg_kinds.len()` (`PT_LOAD`s) + `PT_NOTE`s + `[PT_TLS?]` + `[PT_GNU_EH_FRAME?]` + `PT_GNU_STACK`
    // - Dynamic: `PT_PHDR` + `[PT_INTERP?]` + `active_seg_kinds.len()` (`PT_LOAD`s) + `PT_DYNAMIC` + `PT_NOTE`s + `[PT_TLS?]` + `[PT_GNU_EH_FRAME?]` + `[PT_GNU_RELRO?]` + `PT_GNU_STACK`
    let mut phnum_usize = active_seg_kinds.len() + 1 + note_sec_groups.len(); // PT_LOADs + PT_GNU_STACK + PT_NOTEs
    if has_tls {
        phnum_usize += 1; // PT_TLS
    }
    if has_eh_frame_hdr {
        phnum_usize += 1; // PT_GNU_EH_FRAME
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

            let out_sec_idx = if let Some(pos) = output_sections.iter().position(|os| {
                os.seg_kind == seg_kind
                    && os.name == chunk.out_sec_name
                    && (chunk.sh_type != SHT_NOTE
                        || (os.sh_type == SHT_NOTE && os.addralign == chunk.align.max(1)))
            }) {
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
        // to the max-page RELRO boundary so `PT_GNU_RELRO` covers the full page!
        if seg_kind == SegmentKind::RwData && has_relro_chunks && first_post_relro_vma.is_none() {
            let aligned_relro_end = align_up(last_relro_end_vma, relro_align);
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
        let relro_end_vma =
            first_post_relro_vma.unwrap_or_else(|| align_up(last_relro_end_vma, relro_align));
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
    let mut iplt_vma = 0u64;
    let mut iplt_out_shndx = 0u16;
    let mut igot_vma = 0u64;
    let mut igot_out_shndx = 0u16;
    let mut rela_iplt_bounds = (0u64, 0u64);
    let mut dynamic_vma = 0u64;
    let mut gnu_hash_vma = 0u64;
    let mut dynsym_vma = 0u64;
    let mut dynsym_out_shndx = 0u16;
    let mut dynstr_vma = 0u64;
    let mut dynstr_out_shndx = 0u16;
    let mut rela_dyn_vma = 0u64;
    let mut rela_plt_vma = 0u64;
    let mut versym_vma = 0u64;
    let mut verdef_vma = 0u64;
    let mut verneed_vma = 0u64;
    let mut eh_frame_vma = 0u64;
    let mut eh_frame_hdr_vma = 0u64;
    let mut eh_frame_hdr_bounds = None;
    let mut build_id_file_offset = None;
    let mut interp_bounds = None;
    let mut dynamic_bounds = None;
    let mut common_vma: FxHashMap<u32, (u64, u16)> = FxHashMap::default();
    let mut copy_slot_vma = vec![0u64; dyn_plan.copy_slots.len()];
    let mut copy_slot_shndx = vec![SHN_UNDEF; dyn_plan.copy_slots.len()];
    let tls_base_vma = tls_segment.as_ref().map(|t| t.vaddr).unwrap_or(0);

    let note_segments: Vec<NoteSegmentPlan> = note_sec_groups
        .iter()
        .map(|grp| {
            let first_key = &grp[0];
            let last_key = grp.last().expect("non-empty note group");
            let first_os = output_sections
                .iter()
                .find(|os| {
                    os.seg_kind == first_key.0
                        && os.name == first_key.1
                        && os.sh_type == SHT_NOTE
                        && os.addralign == first_key.2
                })
                .expect("placed first SHT_NOTE section");
            let last_os = output_sections
                .iter()
                .find(|os| {
                    os.seg_kind == last_key.0
                        && os.name == last_key.1
                        && os.sh_type == SHT_NOTE
                        && os.addralign == last_key.2
                })
                .expect("placed last SHT_NOTE section");
            NoteSegmentPlan {
                file_offset: first_os.file_offset,
                vaddr: first_os.vma,
                size: (last_os.vma + last_os.size).saturating_sub(first_os.vma),
                align: first_os.addralign,
            }
        })
        .collect();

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
            ChunkPayload::BuildIdNote => {
                build_id_file_offset = Some(pc.file_offset);
            }
            ChunkPayload::EhFrameHdr => {
                eh_frame_hdr_vma = pc.vma;
                if pc.size > 0 {
                    eh_frame_hdr_bounds = Some((pc.file_offset, pc.vma, pc.size));
                }
            }
            ChunkPayload::EhFrame => {
                eh_frame_vma = pc.vma;
                for &(eh_sid, is_term_only) in eh_sec_info {
                    sec_out_shndx[eh_sid as usize] = elf_shndx;
                    sec_vma[eh_sid as usize] = if is_term_only && pc.size >= 4 {
                        pc.vma + pc.size - 4
                    } else {
                        pc.vma
                    };
                }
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
            ChunkPayload::RelaIplt => rela_iplt_bounds = (pc.vma, pc.vma + pc.size),
            ChunkPayload::Iplt => {
                iplt_vma = pc.vma;
                iplt_out_shndx = elf_shndx;
            }
            ChunkPayload::IgotPlt => {
                igot_vma = pc.vma;
                igot_out_shndx = elf_shndx;
            }
            ChunkPayload::VerSym => versym_vma = pc.vma,
            ChunkPayload::VerDef => verdef_vma = pc.vma,
            ChunkPayload::VerNeed => verneed_vma = pc.vma,
            ChunkPayload::CommonSym(g_idx) => {
                common_vma.insert(g_idx, (pc.vma, elf_shndx));
            }
            ChunkPayload::CopyRel(slot_idx) => {
                copy_slot_vma[slot_idx as usize] = pc.vma;
                copy_slot_shndx[slot_idx as usize] = elf_shndx;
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

    let rx_end_vma = segments
        .iter()
        .find(|s| s.kind == SegmentKind::RxCode)
        .or_else(|| segments.first())
        .map(|s| s.vaddr + s.filesz)
        .unwrap_or(base_addr);
    let pre_large_file_end_vma = segments
        .iter()
        .rev()
        .find(|s| {
            matches!(
                s.kind,
                SegmentKind::RwData
                    | SegmentKind::RoData
                    | SegmentKind::RoHeaderData
                    | SegmentKind::RxCode
            )
        })
        .map(|s| s.vaddr + s.filesz)
        .unwrap_or(cur_vma_end);
    let rw_file_end_vma = segments
        .iter()
        .find(|s| s.kind == SegmentKind::RwData)
        .map(|s| s.vaddr + s.filesz)
        .unwrap_or(pre_large_file_end_vma);
    let small_image_end_vma = segments
        .iter()
        .rev()
        .find(|s| {
            matches!(
                s.kind,
                SegmentKind::RwData
                    | SegmentKind::RoData
                    | SegmentKind::RoHeaderData
                    | SegmentKind::RxCode
            )
        })
        .map(|s| s.vaddr + s.memsz)
        .unwrap_or(cur_vma_end);
    let data_bounds = find_sec_bounds(".data");
    let bss_bounds = find_sec_bounds(".bss");
    let preinit_arr_bounds = find_sec_bounds(".preinit_array");
    let init_arr_bounds = find_sec_bounds(".init_array");
    let fini_arr_bounds = find_sec_bounds(".fini_array");
    let fatbin_bounds = find_sec_bounds(".nv_fatbin");
    // End of the x86-64 large data (`.lrodata` / `.ldata` / `.lbss`), 0 without any: `_end`
    // lies behind it, as in GNU ld's layout (`_end` users take everything below it as the
    // program's data and everything above it as free).
    let large_data_end = output_sections
        .iter()
        .filter(|os| (os.sh_flags & (SHF_ALLOC | SHF_X86_64_LARGE)) == (SHF_ALLOC | SHF_X86_64_LARGE))
        .map(|os| os.vma + os.size)
        .max()
        .unwrap_or(0);
    // `_GLOBAL_OFFSET_TABLE_`: `.got.plt`, else `.got`. Without either it is still the anchor
    // of the x86-64 `GOTOFF64` / `GOTPC*` relocations, so it stays inside the image (the
    // start of the writable segment), within 32-bit PC-relative reach of the code.
    let eff_got_sym_vma = if got_plt_vma != 0 {
        got_plt_vma
    } else if got_vma != 0 {
        got_vma
    } else if arch == Arch::X86_64 {
        rw_seg_bounds.map(|(_, vma)| vma).unwrap_or(base_addr)
    } else {
        0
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
            // (A linker-defined name such as `_end` keeps its synthesized value below even when
            // some DSO happens to export the same name.)
            SymResolution::SharedDef(_) if !is_linker_defined_symbol(&entry.name) => {
                if let Some(&slot_idx) = dyn_plan.gsym_to_copy_slot.get(&(g_idx as u32)) {
                    // COPY-relocated data object: the executable's `.bss` slot is its address.
                    global_sym_vma[g_idx] = copy_slot_vma[slot_idx as usize];
                    global_sym_shndx[g_idx] = copy_slot_shndx[slot_idx as usize];
                } else {
                    // PLT slot VMA of an imported function in non-PIC `DynamicExec`: what every
                    // direct (non-GOT) reference resolves to (see `canonical_plt_gsyms`).
                    if output_kind == OutputKind::DynamicExec
                        && let Some(&plt_idx) = dyn_plan.gsym_to_plt.get(&(g_idx as u32))
                    {
                        global_sym_vma[g_idx] = plt_slot_vma(arch, plt_vma, plt_idx);
                    }
                    global_sym_shndx[g_idx] = SHN_UNDEF;
                }
            }
            // Bounds of the `IRELATIVE` table a static executable's startup code applies
            // (equal, i.e. an empty table, when `ld.so` relocates the output).
            _ if entry.name == RELA_IPLT_START_SYMBOL || entry.name == RELA_IPLT_END_SYMBOL => {
                global_sym_vma[g_idx] = if entry.name == RELA_IPLT_START_SYMBOL {
                    rela_iplt_bounds.0
                } else {
                    rela_iplt_bounds.1
                };
                global_sym_shndx[g_idx] = SHN_ABS;
            }
            // `_TLS_MODULE_BASE_`: offset 0 of this module's TLS block. Where Local-Dynamic is
            // relaxed (x86-64 executables) it is instead the end of the static TLS block,
            // whose thread-pointer offset is 0, and every `DTPOFF32` becomes a `TPOFF32`.
            _ if entry.name == TLS_MODULE_BASE_SYMBOL => {
                if let Some(tls) = tls_segment.as_ref() {
                    let off = if tls_module_base_at_tp {
                        align_up(tls.memsz, tls.align)
                    } else {
                        0
                    };
                    global_sym_tls_offset[g_idx] = Some(off);
                    global_sym_vma[g_idx] = tls.vaddr + off;
                }
            }
            _ => {
                if let Some(synth_vma) = resolve_linker_defined_symbol(
                    &entry.name,
                    base_addr,
                    rx_end_vma,
                    eff_got_sym_vma,
                    dynamic_vma,
                    rw_file_end_vma,
                    small_image_end_vma,
                    large_data_end,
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

    // A referenced non-preemptible IFUNC is located at its `.iplt` stub (what calls and
    // canonical address references use); the resolver's own address feeds `IRELATIVE`.
    let mut ifunc_resolver_vma = vec![0u64; ifunc.entries.len()];
    for (idx, ie) in ifunc.entries.iter().enumerate() {
        if let IfuncKey::Global(g) = ie.key {
            let gi = g as usize;
            ifunc_resolver_vma[idx] = global_sym_vma[gi];
            global_sym_vma[gi] = iplt_entry_vma(iplt_vma, idx as u32);
            if ie.canonical {
                global_sym_shndx[gi] = iplt_out_shndx;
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

    for (idx, ie) in ifunc.entries.iter().enumerate() {
        if let IfuncKey::Local(sym_id) = ie.key {
            let si = sym_id as usize;
            ifunc_resolver_vma[idx] = input_sym_vma[si];
            input_sym_vma[si] = iplt_entry_vma(iplt_vma, idx as u32);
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
        note_segments,
        tls_segment,
        relro_segment,
        interp_bounds,
        dynamic_bounds,
        eh_frame_hdr_bounds,
        eh_frame_vma,
        eh_frame_hdr_vma,
        eh_frame_bytes: Vec::new(),
        eh_frame_hdr_bytes: Vec::new(),
        build_id: BuildIdStyle::None,
        build_id_file_offset,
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
        ifunc: ifunc.clone(),
        iplt_vma,
        iplt_out_shndx,
        igot_vma,
        igot_out_shndx,
        ifunc_resolver_vma,
        has_gnu_ifunc: !ifunc.entries.is_empty(),
        got_base_vma: eff_got_sym_vma,
        dynamic_vma,
        gnu_hash_vma,
        dynsym_vma,
        dynsym_out_shndx,
        dynstr_vma,
        dynstr_out_shndx,
        rela_dyn_vma,
        rela_plt_vma,
        versym_vma,
        verdef_vma,
        verneed_vma,
        retain_symbols: None,
        symtab_force_local: Vec::new(),
        symtab_default_version: FxHashMap::default(),
        tls_relax: FxHashMap::default(),
        tls_dtpoff_as_tpoff: false,
        got_entries: got_entries.to_vec(),
        got_map: got_map.clone(),
        dyn_plan: dyn_plan.clone(),
        copy_slot_vma,
        copy_slot_shndx,
        reloc_veneer_vma: FxHashMap::default(),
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
            | TLS_MODULE_BASE_SYMBOL
            | "__dso_handle"
            | "__ehdr_start"
            | "__executable_start"
            | "etext"
            | "_etext"
            | "__etext"
            | "__data_start"
            | "data_start"
            | "__TMC_END__"
            | "edata"
            | "_edata"
            | "__bss_start"
            | "__bss_start__"
            | "_bss_end__"
            | "__bss_end__"
            | "__end__"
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
            | RELA_IPLT_START_SYMBOL
            | RELA_IPLT_END_SYMBOL
    )
}

/// `true` when `name` is synthesized by the linker (`_GLOBAL_OFFSET_TABLE_`, `_DYNAMIC`,
/// `_TLS_MODULE_BASE_`, or a `PROVIDE(...)` boundary symbol that was NOT overridden by an
/// explicit user/object definition).
#[inline]
pub fn is_synthesized_linker_symbol(name: &str, res: &SymResolution) -> bool {
    is_linker_defined_symbol(name)
        && (matches!(
            name,
            "_GLOBAL_OFFSET_TABLE_" | "_DYNAMIC" | TLS_MODULE_BASE_SYMBOL
        ) || !matches!(
            res,
            SymResolution::StrongDef(_)
                | SymResolution::WeakDef(_)
                | SymResolution::CommonDef { .. }
        ))
}

#[allow(clippy::too_many_arguments)]
fn resolve_linker_defined_symbol(
    name: &str,
    base_addr: u64,
    rx_end_vma: u64,
    got_vma: u64,
    dynamic_vma: u64,
    rw_file_end_vma: u64,
    end_vma: u64,
    large_data_end: u64,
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
        "etext" | "_etext" | "__etext" => Some(rx_end_vma),
        "__data_start" | "data_start" => Some(data.map(|d| d.0).unwrap_or(rw_file_end_vma)),
        "__TMC_END__" | "edata" | "_edata" => Some(rw_file_end_vma),
        "__bss_start" | "__bss_start__" => Some(bss.map(|b| b.0).unwrap_or(rw_file_end_vma)),
        "_end" | "end" | "_bss_end__" | "__bss_end__" | "__end__" => {
            Some(bss.map(|b| b.1).unwrap_or(0).max(end_vma).max(large_data_end))
        }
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
