//! Algebraic Semilattice Global Symbol Resolution & Bulk-Synchronous `.a` Archive Extraction.
//!
//! Models ELF64 global symbol binding explicitly as a **Bounded Join-Semilattice**
//! `(SymResolution, join, Bottom)`. Because `join` is strictly associative, commutative,
//! and idempotent (ordinal sum of product/min/top-2 semilattices), parallel hash-sharded
//! reduction produces bit-identical symbol tables regardless of thread count or scheduling.

use gpucc_hal::{HybridBackend, LinkInput, LinkRank, LinkSymbol, WaveBuffer};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::elf::*;
use crate::ingest::ColumnarStore;
use crate::version_script::split_versioned_name;

/// Deterministic total-ordered definition descriptor (`obj_id` leads for tie-breaking).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DefInfo {
    pub obj_id: u32,
    pub orig_shndx: u32,
    pub sec_id: Option<u32>, // None for SHN_ABS
    pub value: u64,
    pub size: u64,
    pub st_type: u8,
    pub st_other: u8,
}

/// Deterministic total-ordered dynamic `.so` definition descriptor (`cli_order` leads for tie-breaking).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SharedDefInfo {
    pub cli_order: u32,
    pub dso_id: u32,
    pub st_type: u8,
    pub st_bind: u8,
    pub size: u64,
}

/// Bounded Join-Semilattice for ELF64 global symbol resolution:
///
/// `DuplicateError > StrongDef > CommonDef > WeakDef > SharedDef > LazyArchiveMember > Undefined > WeakUndefined > Bottom`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SymResolution {
    /// Identity element ($\bot$): `Bottom.join(x) == x`.
    Bottom,
    /// Weak undefined reference (`STB_WEAK` + `SHN_UNDEF`); resolves to VMA `0` if unsatisfied
    /// and does NOT trigger lazy `.a` archive extraction.
    WeakUndefined { ref_obj: u32 },
    /// Strong undefined reference (`STB_GLOBAL` + `SHN_UNDEF`).
    Undefined { ref_obj: u32 },
    /// Candidate `.a` static archive member offering a global/weak definition.
    /// `demanded_by` becomes `Some(min_ref_obj)` when joined with `Undefined`.
    LazyArchiveMember {
        archive_id: u32,
        member_id: u32,
        demanded_by: Option<u32>,
    },
    /// Exported dynamic definition from an ingested `ET_DYN` shared library (`.so`);
    /// ties broken deterministically by minimum `SharedDefInfo` (`cli_order`, `dso_id`).
    SharedDef(SharedDefInfo),
    /// Weak definition (`STB_WEAK`); ties broken deterministically by minimum `DefInfo` (`obj_id`).
    WeakDef(DefInfo),
    /// Common tentative definition (`SHN_COMMON`); joins via `(max_size, max_align, min_obj)`.
    CommonDef {
        max_size: u64,
        max_align: u64,
        min_obj: u32,
    },
    /// Strong global definition (`STB_GLOBAL`).
    StrongDef(DefInfo),
    /// Multiple distinct strong definitions (`first < second` under `DefInfo::cmp`).
    DuplicateError { first: DefInfo, second: DefInfo },
}

#[inline]
fn opt_min(a: Option<u32>, b: Option<u32>) -> Option<u32> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

/// Merge up to 4 `DefInfo` values and return either `StrongDef` (1 unique) or
/// `DuplicateError` with the 2 smallest distinct `DefInfo` elements.
#[inline]
fn join_strong_set(items: &[DefInfo]) -> SymResolution {
    let mut min1: Option<DefInfo> = None;
    let mut min2: Option<DefInfo> = None;
    for &d in items {
        match min1 {
            None => min1 = Some(d),
            Some(m1) => {
                if d < m1 {
                    min2 = Some(m1);
                    min1 = Some(d);
                } else if d > m1 {
                    match min2 {
                        None => min2 = Some(d),
                        Some(m2) if d < m2 => min2 = Some(d),
                        _ => {}
                    }
                }
            }
        }
    }
    match (min1, min2) {
        (Some(d1), None) => SymResolution::StrongDef(d1),
        (Some(d1), Some(d2)) => SymResolution::DuplicateError {
            first: d1,
            second: d2,
        },
        _ => SymResolution::Bottom,
    }
}

impl SymResolution {
    /// Construct a normalized `DuplicateError` (or `StrongDef` if `a == b`).
    pub fn duplicate(a: DefInfo, b: DefInfo) -> Self {
        join_strong_set(&[a, b])
    }

    /// Semilattice join operator ($\sqcup$): associative, commutative, and idempotent.
    pub fn join(&self, other: &Self) -> Self {
        use SymResolution::*;
        match (*self, *other) {
            // Rank 0: Bottom identity
            (Bottom, x) | (x, Bottom) => x,

            // Rank 6: StrongDef & DuplicateError absorb Ranks 0..5 and take top-2 min distinct DefInfos
            (DuplicateError { first: a1, second: a2 }, DuplicateError { first: b1, second: b2 }) => {
                join_strong_set(&[a1, a2, b1, b2])
            }
            (DuplicateError { first: a1, second: a2 }, StrongDef(b))
            | (StrongDef(b), DuplicateError { first: a1, second: a2 }) => {
                join_strong_set(&[a1, a2, b])
            }
            (DuplicateError { first: a1, second: a2 }, _)
            | (_, DuplicateError { first: a1, second: a2 }) => join_strong_set(&[a1, a2]),
            (StrongDef(a), StrongDef(b)) => join_strong_set(&[a, b]),
            (StrongDef(a), _) | (_, StrongDef(a)) => StrongDef(a),

            // Rank 5: CommonDef absorbs Ranks 0..4
            (
                CommonDef {
                    max_size: s1,
                    max_align: al1,
                    min_obj: o1,
                },
                CommonDef {
                    max_size: s2,
                    max_align: al2,
                    min_obj: o2,
                },
            ) => CommonDef {
                max_size: s1.max(s2),
                max_align: al1.max(al2),
                min_obj: o1.min(o2),
            },
            (c @ CommonDef { .. }, _) | (_, c @ CommonDef { .. }) => c,

            // Rank 4: WeakDef absorbs Ranks 0..3.5
            (WeakDef(a), WeakDef(b)) => WeakDef(a.min(b)),
            (WeakDef(a), _) | (_, WeakDef(a)) => WeakDef(a),

            // Rank 3.5: SharedDef (.so exported symbol) absorbs Ranks 0..3
            (SharedDef(a), SharedDef(b)) => SharedDef(a.min(b)),
            (SharedDef(a), _) | (_, SharedDef(a)) => SharedDef(a),

            // Ranks 2 & 3: Product semilattice of LazyArchiveMember x Undefined
            (
                LazyArchiveMember {
                    archive_id: a1,
                    member_id: m1,
                    demanded_by: d1,
                },
                LazyArchiveMember {
                    archive_id: a2,
                    member_id: m2,
                    demanded_by: d2,
                },
            ) => {
                let (archive_id, member_id) = (a1, m1).min((a2, m2));
                LazyArchiveMember {
                    archive_id,
                    member_id,
                    demanded_by: opt_min(d1, d2),
                }
            }
            (
                LazyArchiveMember {
                    archive_id,
                    member_id,
                    demanded_by,
                },
                Undefined { ref_obj },
            )
            | (
                Undefined { ref_obj },
                LazyArchiveMember {
                    archive_id,
                    member_id,
                    demanded_by,
                },
            ) => LazyArchiveMember {
                archive_id,
                member_id,
                demanded_by: opt_min(demanded_by, Some(ref_obj)),
            },
            (l @ LazyArchiveMember { .. }, WeakUndefined { .. })
            | (WeakUndefined { .. }, l @ LazyArchiveMember { .. }) => l,

            (Undefined { ref_obj: r1 }, Undefined { ref_obj: r2 }) => Undefined {
                ref_obj: r1.min(r2),
            },
            (u @ Undefined { .. }, WeakUndefined { .. })
            | (WeakUndefined { .. }, u @ Undefined { .. }) => u,

            // Rank 1: WeakUndefined
            (WeakUndefined { ref_obj: r1 }, WeakUndefined { ref_obj: r2 }) => WeakUndefined {
                ref_obj: r1.min(r2),
            },
        }
    }
}

// ============================================================
// Resolved Global Symbol Table & Bulk-Synchronous `.a` Extraction
// ============================================================
#[derive(Debug, Clone)]
pub struct ResolvedSymbol {
    pub name: String,
    pub name_hash_128: u128,
    pub resolution: SymResolution,
}

#[derive(Debug)]
pub struct GlobalSymTable {
    pub entries: Vec<ResolvedSymbol>,
    pub by_name: FxHashMap<String, usize>,
    pub archive_rounds: usize,
    pub extracted_archive_members: usize,
    pub discarded_comdat_groups: usize,
}

/// Deduplicate `SHT_GROUP` (`GRP_COMDAT`) groups across currently active objects,
/// keeping the group from the lowest `(obj_id, group_orig_shndx)` and marking
/// duplicate member sections `discarded = true`.
pub fn deduplicate_active_comdats(store: &mut ColumnarStore) -> usize {
    store.secs.discarded.fill(false);
    let mut groups = Comdats::default();
    groups.index(store);
    for obj in 0..store.objs.len() {
        if store.objs.active[obj] {
            groups.activate(store, obj, |_| {});
        }
    }
    groups.discarded_groups
}

/// Candidate row for `(name_hash_128, sym_name, candidate)` segmented reduction.
#[derive(Clone)]
pub struct SymCandidate<'a> {
    pub name_hash_128: u128,
    pub name: &'a str,
    pub candidate: SymResolution,
}

const SHARDS: usize = 64;

#[inline]
fn shard(hash: u128) -> usize {
    (hash as usize) & (SHARDS - 1)
}

fn sort_symbols(entries: &mut [ResolvedSymbol]) {
    // Only the distinct keys are sorted, once. Never use the hash alone for equality.
    entries.par_sort_unstable_by(|a, b| {
        a.name_hash_128
            .cmp(&b.name_hash_128)
            .then_with(|| a.name.cmp(&b.name))
    });
}

/// Reduce arbitrary candidate streams with the same sharding and final order as the linker.
pub fn segmented_reduce_candidates(candidates: Vec<SymCandidate<'_>>) -> Vec<ResolvedSymbol> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let groups: Vec<[Vec<_>; SHARDS]> = candidates
        .par_chunks(4096)
        .map(|chunk| {
            let mut parts = std::array::from_fn(|_| Vec::new());
            for c in chunk {
                parts[shard(c.name_hash_128)].push(c);
            }
            parts
        })
        .collect();
    let mut entries: Vec<_> = (0..SHARDS)
        .into_par_iter()
        .flat_map_iter(|bucket| {
            let mut map = FxHashMap::default();
            for c in groups.iter().flat_map(|part| &part[bucket]) {
                let acc = map
                    .entry((c.name_hash_128, c.name))
                    .or_insert(SymResolution::Bottom);
                *acc = acc.join(&c.candidate);
            }
            map.into_iter()
                .map(|((name_hash_128, name), resolution)| ResolvedSymbol {
                    name_hash_128,
                    name: name.to_owned(),
                    resolution,
                })
        })
        .collect();
    sort_symbols(&mut entries);
    entries
}

/// The ordinary object contribution is monotone. Only definitions in COMDAT groups
/// and weak references from discardable sections can disappear. Keep those
/// rows by ID, not by a borrow across `.a` appends.
struct Folded {
    permanent: SymResolution,
    conditional: Vec<u32>,
}

impl Folded {
    fn new() -> Self {
        Self {
            permanent: SymResolution::Bottom,
            conditional: Vec::new(),
        }
    }

    fn resolution(&self, store: &ColumnarStore, active: &ActiveInputs) -> SymResolution {
        let mut result = self.permanent;
        for &id in &self.conditional {
            let si = id as usize;
            if active.visible(store, si) {
                result = result.join(&object_candidate(store, si));
            }
        }
        result
    }
}

type SymbolShards = [FxHashMap<String, Folded>; SHARDS];

fn object_candidate(store: &ColumnarStore, si: usize) -> SymResolution {
    let syms = &store.syms;
    let obj_id = syms.obj_id[si];
    let bind = syms.st_bind[si];
    let shndx = syms.st_shndx[si];
    if shndx == SHN_UNDEF {
        if bind == STB_WEAK {
            SymResolution::WeakUndefined { ref_obj: obj_id }
        } else {
            SymResolution::Undefined { ref_obj: obj_id }
        }
    } else if shndx == SHN_COMMON || syms.st_type[si] == STT_COMMON {
        SymResolution::CommonDef {
            max_size: syms.st_size[si],
            max_align: normalize_pow2_align(syms.st_value[si].max(1)),
            min_obj: obj_id,
        }
    } else {
        let def = DefInfo {
            obj_id,
            orig_shndx: syms.sec_id[si]
                .map(|sid| store.secs.orig_shndx[sid as usize])
                .unwrap_or(shndx as u32),
            sec_id: syms.sec_id[si],
            value: syms.st_value[si],
            size: syms.st_size[si],
            st_type: syms.st_type[si],
            st_other: syms.st_other[si],
        };
        if bind == STB_WEAK {
            SymResolution::WeakDef(def)
        } else {
            SymResolution::StrongDef(def)
        }
    }
}

/// A group can only move from live to discarded. New groups can have *lower*
/// object IDs, e.g. extracting an earlier archive member in a --start-group.
#[derive(Default)]
struct Comdats {
    groups_by_obj: FxHashMap<u32, Vec<usize>>,
    indexed_groups: usize,
    winners: FxHashMap<String, usize>,
    discarded_groups: usize,
    displaced: bool,
    grouped: Vec<bool>,
}

impl Comdats {
    fn index(&mut self, store: &ColumnarStore) {
        // Eager groups already exist at ingestion; lazy groups are appended in batches.
        for idx in self.indexed_groups..store.comdat_groups.len() {
            let obj = store.comdat_groups[idx].obj_id;
            self.groups_by_obj.entry(obj).or_default().push(idx);
        }
        self.indexed_groups = store.comdat_groups.len();
        self.grouped.resize(store.secs.len(), false);
    }

    fn activate(&mut self, store: &mut ColumnarStore, obj: usize, mut discard: impl FnMut(usize)) {
        let Some(groups) = self.groups_by_obj.remove(&(obj as u32)) else {
            return;
        };
        for idx in groups {
            let group = &store.comdat_groups[idx];
            for &sec in &group.member_sec_ids {
                self.grouped[sec as usize] = true;
            }
            let Some(winner) = self.winners.get_mut(&group.signature) else {
                self.winners.insert(group.signature.clone(), idx);
                continue;
            };
            let old = &store.comdat_groups[*winner];
            let loser =
                if (group.obj_id, group.group_orig_shndx) < (old.obj_id, old.group_orig_shndx) {
                    self.displaced = true;
                    *winner = idx;
                    old
                } else {
                    group
                };
            self.discarded_groups += 1;
            for &sec in &loser.member_sec_ids {
                let sec = sec as usize;
                if !std::mem::replace(&mut store.secs.discarded[sec], true) {
                    discard(sec);
                }
            }
        }
    }
}

#[derive(Default)]
struct ActiveInputs {
    comdats: Comdats,
    new_demands: Vec<u32>,
    // Multiple live sections can refer to the same weak undefined. A lower-ID
    // COMDAT winner can remove one or all of these references.
    sym_referenced: Vec<u32>,
    defaults: FxHashMap<String, Vec<u32>>,
    qualified: Vec<u32>,
}

impl ActiveInputs {
    fn visible(&self, store: &ColumnarStore, si: usize) -> bool {
        if let Some(sec) = store.syms.sec_id[si] {
            return !store.secs.discarded[sec as usize];
        }
        store.syms.st_shndx[si] != SHN_UNDEF
            || store.syms.st_bind[si] != STB_WEAK
            || self.sym_referenced[si] != 0
    }

    fn activate(&mut self, store: &mut ColumnarStore, objects: &[usize]) {
        self.comdats.index(store);
        self.sym_referenced.resize(store.syms.len(), 0);
        let mut discarded = Vec::new();
        for &obj in objects {
            // Only allocatable sections make weak references live. Strong undefined
            // `.symtab` entries demand archive extraction even without a relocation.
            let (start, end) = store.objs.sec_range[obj];
            for sec in start as usize..end as usize {
                if store.secs.sh_flags[sec] & SHF_ALLOC != 0 {
                    let (start, end) = store.secs.reloc_range[sec];
                    for &sym in &store.relocs.sym_id[start as usize..end as usize] {
                        self.sym_referenced[sym as usize] += 1;
                    }
                }
            }
            self.comdats.activate(store, obj, |sec| discarded.push(sec));
        }
        for sec in discarded {
            if store.secs.sh_flags[sec] & SHF_ALLOC != 0 {
                let (start, end) = store.secs.reloc_range[sec];
                for &sym in &store.relocs.sym_id[start as usize..end as usize] {
                    self.sym_referenced[sym as usize] -= 1;
                }
            }
        }
    }

    // COMDAT displacement can revoke a default even after it satisfied a reference.
    // Keep the reference in its original shard until all extractions are final.
    fn live_default(&self, store: &ColumnarStore, name: &str) -> Option<usize> {
        self.defaults
            .get(name)?
            .iter()
            .map(|&id| id as usize)
            .find(|&si| self.visible(store, si))
    }

    // Only after the fixed point: foo@@V defines both foo and foo@V. A
    // second definition of foo@V competes in that same lattice (including
    // duplicate-strong detection); foo@OTHER retains its own namespace.
    fn bind_versions(&self, store: &mut ColumnarStore) {
        for &id in &self.qualified {
            let si = id as usize;
            if let Some(di) = self.live_default(store, &store.syms.name[si]) {
                store.syms.name[si] = store.syms.name[di].clone();
                store.syms.name_hash_128[si] = store.syms.name_hash_128[di];
                if let Some(version) = store.sym_versions.get_mut(&id) {
                    version.is_default = true;
                }
            }
        }
    }

    fn join_delta(
        &mut self,
        store: &mut ColumnarStore,
        objects: &[usize],
        shards: Option<&mut SymbolShards>,
    ) {
        self.comdats.displaced = false;
        self.new_demands.clear();
        if objects.is_empty() {
            return;
        }
        self.activate(store, objects);
        // Only archive stages need demand shards. With no versions the
        // trailing objects go straight to the resident final reduction.
        if shards.is_none() && store.sym_versions.is_empty() {
            return;
        }
        // Each worker partitions compact symbol IDs, not full `SymResolution` copies.
        let chunk = objects.len().div_ceil(rayon::current_num_threads() * 2);
        let mut parts: Vec<_> = objects
            .par_chunks(chunk)
            .map(|objs| Partition::scan(store, objs, shards.is_some()))
            .collect();

        for part in &mut parts {
            self.new_demands.append(&mut part.strong_refs);
            self.qualified.append(&mut part.qualified);
            for &id in &part.defaults {
                if !self.visible(store, id as usize) {
                    continue;
                }
                let ver = &store.sym_versions[&id].version;
                let key = format!("{}@{ver}", store.syms.name[id as usize]);
                self.defaults.entry(key).or_default().push(id);
            }
        }

        let Some(shards) = shards else {
            return;
        };
        let fold = |(bucket, symbols): (usize, &mut FxHashMap<String, Folded>)| {
            let count: usize = parts.iter().map(|part| part.rows[bucket].len()).sum();
            // A conservative initial reservation avoids repeated full-map growth
            // without sizing long-lived tables for every duplicate occurrence.
            if symbols.is_empty() {
                symbols.reserve(count.min(512));
            }
            for &id in parts.iter().flat_map(|part| &part.rows[bucket]) {
                let si = id as usize;
                if !self.visible(store, si) {
                    continue;
                }
                let name = &store.syms.name[si];
                let value = match symbols.get_mut(name) {
                    Some(v) => v,
                    None => symbols
                        .entry(name.clone())
                        .or_insert_with(Folded::new),
                };
                if store.syms.sec_id[si].is_some_and(|s| self.comdats.grouped[s as usize])
                    || (store.syms.st_shndx[si] == SHN_UNDEF
                        && store.syms.st_bind[si] == STB_WEAK
                        && !self.comdats.winners.is_empty())
                {
                    value.conditional.push(id);
                } else {
                    value.permanent = value.permanent.join(&object_candidate(store, si));
                }
            }
        };
        // Do not wake the entire pool on each single-symbol link in an archive chain.
        if parts
            .iter()
            .flat_map(|part| &part.rows)
            .map(Vec::len)
            .sum::<usize>()
            < 512
        {
            shards.iter_mut().enumerate().for_each(fold);
        } else {
            shards.par_iter_mut().enumerate().for_each(fold);
        }
    }
}

struct Partition {
    rows: [Vec<u32>; SHARDS],
    defaults: Vec<u32>,
    qualified: Vec<u32>,
    strong_refs: Vec<u32>,
}

impl Partition {
    fn scan(store: &ColumnarStore, objects: &[usize], archive_stage: bool) -> Self {
        let mut part = Self {
            rows: std::array::from_fn(|_| Vec::new()),
            defaults: Vec::new(),
            qualified: Vec::new(),
            strong_refs: Vec::new(),
        };
        for &obj in objects {
            let (start, end) = store.objs.sym_range[obj];
            for id in start..end {
                let si = id as usize;
                if store.syms.st_bind[si] == STB_LOCAL || store.syms.name[si].is_empty() {
                    continue;
                }
                if archive_stage
                    && store.syms.st_shndx[si] == SHN_UNDEF
                    && store.syms.st_bind[si] != STB_WEAK
                {
                    part.strong_refs.push(id);
                }
                if split_versioned_name(&store.syms.name[si]).is_some() {
                    part.qualified.push(id);
                }
                if !store.sym_versions.is_empty()
                    && store.sym_versions.get(&id).is_some_and(|v| v.is_default)
                {
                    part.defaults.push(id);
                }
                if archive_stage {
                    part.rows[shard(store.syms.name_hash_128[si])].push(id);
                }
            }
        }
        part
    }
}

/// Archive and DSO offers are positional, not permanent lattice elements. Only consult
/// them for names not already satisfied by the join of active object definitions.
fn demanded_member(
    store: &ColumnarStore,
    active: &ActiveInputs,
    shards: &SymbolShards,
    shared: &FxHashMap<String, SharedDefInfo>,
    init_fini: &FxHashSet<String>,
    stage: u32,
    offers: &[usize],
) -> Option<(u32, u32)> {
    let first = &store.lazy_archive_syms[offers[0]];
    let name = &first.name;
    // Also covers -e, -u / EXTERN and -init / -fini: unlike input .symtab
    // references these roots have no row ID in the shard. Recheck after
    // every COMDAT displacement, never permanently erase the demand.
    if active.live_default(store, name).is_some() {
        return None;
    }
    let resolution = shards[shard(first.name_hash_128)]
        .get(name)
        .map_or(SymResolution::Bottom, |v| v.resolution(store, active));
    match resolution {
        SymResolution::Undefined { .. } => (),
        SymResolution::Bottom | SymResolution::WeakUndefined { .. } if init_fini.contains(name) => {
            ()
        }
        _ => return None,
    }
    let mut earliest_lazy_order = u32::MAX;
    let mut member = None;
    for &idx in offers {
        let lazy = &store.lazy_archive_syms[idx];
        if !store.objs.active[lazy.obj_id as usize] {
            earliest_lazy_order = earliest_lazy_order.min(lazy.cli_order);
            let key = (lazy.archive_id, lazy.member_id);
            member = Some(member.map_or(key, |prev| key.min(prev)));
        }
    }
    // -init/-fini alone do not constitute a reference for DSO binding.
    if resolution != SymResolution::Bottom
        && let Some(def) = shared.get(name)
        && store
            .dso_stages
            .get(def.dso_id as usize)
            .is_none_or(|&ds| ds <= stage)
        && def.cli_order <= earliest_lazy_order
    {
        return None;
    }
    member
}

/// Hash and intern the caller's normalized namespace. A wave diagnostic here is
/// *not* a final link decision: unresolved references can bind to DSOs, linker
/// symbols or dead code, and duplicate definitions are subject to -z muldefs.
pub(crate) fn symbol_wave<'a>(
    backend: &HybridBackend,
    arch: Arch,
    rows: impl Iterator<Item = (&'a str, LinkSymbol)>,
) -> Result<WaveBuffer<gpucc_hal::ResolvedSymbol>, LinkError> {
    let mut strtab = Vec::new();
    let mut symbols = Vec::with_capacity(rows.size_hint().0);
    for (name, mut symbol) in rows {
        symbol.name_offset = u32::try_from(strtab.len())
            .map_err(|_| LinkError::Wave("symbol string table too large".into()))?;
        symbol.name_len = u32::try_from(name.len())
            .map_err(|_| LinkError::Wave("symbol name too long".into()))?;
        strtab.extend_from_slice(name.as_bytes());
        symbols.push(symbol);
    }
    let wave = backend
        .gpu_link_elf64_wave(&LinkInput {
            machine: arch.e_machine(),
            strtab: &strtab,
            symbols: &symbols,
            ..Default::default()
        })
        .map_err(LinkError::Wave)?;
    if let Some(d) = wave.status
        && (d.row != gpucc_hal::LinkRow::Symbol
            || !matches!(
                d.error,
                gpucc_hal::LinkError::DuplicateStrong | gpucc_hal::LinkError::UnresolvedSymbol
            ))
    {
        return Err(LinkError::Wave(format!(
            "unexpected symbol diagnostic: {d:?}"
        )));
    }
    Ok(wave.symbols)
}

/// Independent of archive *offers*: only the live, extracted object rows and
/// explicit roots participate. The two outputs of interest are the interned
/// name (winner row) and its lattice payload. Keep the 128-bit ordering key
/// from ingestion, never use it as a substitute for full name equality.
fn resolve_active<'a>(
    backend: &HybridBackend,
    store: &'a ColumnarStore,
    active: &ActiveInputs,
    roots: impl Iterator<Item = &'a str>,
    shared: &FxHashMap<String, SharedDefInfo>,
) -> Result<Vec<ResolvedSymbol>, LinkError> {
    use SymResolution::*;
    let arch = store.arch.ok_or(LinkError::NoInputs)?;
    let syms = &store.syms;
    let mut rows = Vec::new();
    for si in 0..syms.len() {
        let name = syms.name[si].as_str();
        if syms.st_bind[si] == STB_LOCAL
            || name.is_empty()
            || !store.objs.active[syms.obj_id[si] as usize]
            || !active.visible(store, si)
        {
            continue;
        }
        rows.push((name, syms.name_hash_128[si], object_candidate(store, si)));
    }
    rows.extend(roots.map(|name| {
        (
            name,
            hash128_bytes(name.as_bytes()),
            Undefined { ref_obj: 0 },
        )
    }));
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let resolved = symbol_wave(
        backend,
        arch,
        rows.iter().map(|&(name, _, candidate)| {
            let mut symbol = LinkSymbol::default();
            (symbol.rank, symbol.obj_id) = match candidate {
                WeakUndefined { ref_obj } => (LinkRank::WeakUndefined, ref_obj),
                Undefined { ref_obj } => (LinkRank::Undefined, ref_obj),
                WeakDef(d) => (LinkRank::WeakDef, d.obj_id),
                StrongDef(d) => (LinkRank::StrongDef, d.obj_id),
                CommonDef {
                    max_size,
                    max_align,
                    min_obj,
                } => {
                    symbol.size = max_size;
                    // Only max() is used. Encode the exponent so even an ELF64
                    // NOBITS alignment greater than 2^31 fits in the u32 column.
                    symbol.align = max_align.ilog2();
                    (LinkRank::CommonDef, min_obj)
                }
                _ => unreachable!("not an object symbol"),
            };
            (name, symbol)
        }),
    )?;

    // The wave uses (obj_id, row) as its total order. For two definitions
    // in the *same* object ELF uses the full DefInfo order; identical strong
    // descriptors are also idempotent. Reconcile just these exceptional keys.
    let mut ties = FxHashMap::default();
    for (i, r) in resolved.iter().enumerate() {
        let w = r.winner as usize;
        if (r.rank() == LinkRank::DuplicateError && matches!(rows[i].2, StrongDef(_)))
            || (i != w
                && r.rank() == LinkRank::WeakDef
                && matches!(rows[i].2, WeakDef(d) if d.obj_id == r.obj_id))
        {
            let t = ties.entry(w).or_insert(rows[w].2);
            *t = t.join(&rows[i].2);
        }
    }
    let mut entries = Vec::new();
    for (i, r) in resolved.iter().enumerate() {
        if i != r.winner as usize {
            continue;
        }
        let (name, name_hash_128, winner) = rows[i];
        let resolution = match winner {
            CommonDef { .. } => CommonDef {
                max_size: r.size,
                max_align: 1u64 << r.align,
                min_obj: r.obj_id,
            },
            Undefined { .. } | WeakUndefined { .. } => {
                shared.get(name).copied().map_or(winner, SharedDef)
            }
            _ => ties.remove(&i).unwrap_or(winner),
        };
        entries.push(ResolvedSymbol {
            name: name.to_owned(),
            name_hash_128,
            resolution,
        });
    }
    Ok(entries)
}

/// Run bulk-synchronous iterative `.a` archive extraction + semilattice global symbol resolution
/// until fixed point, then check for duplicate strong definitions.
pub fn resolve_symbols_to_fixed_point(
    store: &mut ColumnarStore,
    entry_symbol: &str,
) -> Result<GlobalSymTable, LinkError> {
    resolve_symbols_with_options(store, entry_symbol, true)
}

pub fn resolve_symbols_with_options(
    store: &mut ColumnarStore,
    entry_symbol: &str,
    demand_entry_symbol: bool,
) -> Result<GlobalSymTable, LinkError> {
    resolve_symbols_with_policy(store, entry_symbol, demand_entry_symbol, false)
}

/// [`resolve_symbols_with_options`] with `-z muldefs` / `--allow-multiple-definition`: when
/// `allow_multiple_definition` is set, several strong definitions of one symbol are not an
/// error; the first one in link order (the smallest `DefInfo`, i.e. lowest `obj_id`) is used.
pub fn resolve_symbols_with_policy(
    store: &mut ColumnarStore,
    entry_symbol: &str,
    demand_entry_symbol: bool,
    allow_multiple_definition: bool,
) -> Result<GlobalSymTable, LinkError> {
    resolve_symbols_with_backend(
        store,
        entry_symbol,
        demand_entry_symbol,
        allow_multiple_definition,
        crate::default_backend(),
    )
}

pub(crate) fn resolve_symbols_with_backend(
    store: &mut ColumnarStore,
    entry_symbol: &str,
    demand_entry_symbol: bool,
    allow_multiple_definition: bool,
    backend: &HybridBackend,
) -> Result<GlobalSymTable, LinkError> {
    let mut shards: SymbolShards = std::array::from_fn(|_| FxHashMap::default());
    let mut active = ActiveInputs::default();
    store.secs.discarded.fill(false);
    let mut archive_rounds = 0;
    let mut extracted_archive_members = 0;
    // The entry point and -u / EXTERN roots demand extraction even without relocations.
    let roots = store
        .extern_syms
        .iter()
        .map(String::as_str)
        .chain(demand_entry_symbol.then_some(entry_symbol))
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect::<Vec<_>>();
    for name in &roots {
        let hash = hash128_bytes(name.as_bytes());
        let root = shards[shard(hash)]
            .entry(name.to_owned())
            .or_insert_with(Folded::new);
        root.permanent = SymResolution::Undefined { ref_obj: 0 };
    }
    let init_fini: FxHashSet<_> = store
        .init_fini_syms
        .iter()
        .filter(|s| !s.is_empty())
        .cloned()
        .collect();

    // The lowest CLI order also has the earliest stage. If it yields to a lazy offer,
    // all later DSOs must yield as well (including inside --start-group).
    let mut shared = FxHashMap::default();
    for sym in &store.shared_syms {
        let def = SharedDefInfo {
            cli_order: sym.cli_order,
            dso_id: sym.dso_id,
            st_type: sym.st_type,
            st_bind: sym.st_bind,
            size: sym.st_size,
        };
        let entry = shared.entry(sym.name.clone()).or_insert(def);
        *entry = (*entry).min(def);
    }

    // Group lazy offers by positional stage and full name. A single stage can
    // contain multiple archives and DSOs inside --start-group / GROUP(...).
    let mut stages = std::collections::BTreeMap::<u32, FxHashMap<String, Vec<usize>>>::new();
    if !store.lazy_archive_syms.is_empty() {
        for &stage in store.archive_stages.iter().flatten() {
            stages.entry(stage).or_default();
        }
        for (idx, lazy) in store.lazy_archive_syms.iter().enumerate() {
            if let Some(&Some(stage)) = store.archive_stages.get(lazy.archive_id as usize) {
                stages
                    .entry(stage)
                    .or_default()
                    .entry(lazy.name.clone())
                    .or_default()
                    .push(idx);
            }
        }
    }

    // Eager IDs are already in positional order. Introduce each one exactly once,
    // just before the first stage that may see it (or at the end for trailing input).
    let mut delta = Vec::new();
    let mut eager = Vec::new();
    for obj in 0..store.objs.len() {
        if !stages.is_empty() && store.objs.eager.get(obj).copied().unwrap_or(false) {
            store.objs.active[obj] = false;
            eager.push(obj);
        } else if store.objs.active[obj] {
            delta.push(obj);
        }
    }
    let mut eager = eager.into_iter().peekable();
    let mut last_stage = None;
    let mut stale = false;
    for (stage, offers) in stages {
        last_stage = Some(stage);
        while let Some(obj) =
            eager.next_if(|&obj| store.objs.stage.get(obj).copied().unwrap_or(0) <= stage)
        {
            store.objs.active[obj] = true;
            delta.push(obj);
        }
        active.join_delta(store, &delta, Some(&mut shards));
        delta.clear();
        // Probe the archive index once on entry. Thereafter, retry selected names
        // (e.g. stale archive indices) and only names that can have become unresolved.
        let mut pending: Vec<_> = offers.values().collect();
        loop {
            archive_rounds += 1;
            let mut demanded = Vec::new();
            pending.retain(|indices| {
                if let Some(key) =
                    demanded_member(store, &active, &shards, &shared, &init_fini, stage, indices)
                {
                    demanded.push(key);
                    true
                } else {
                    false
                }
            });
            stale = false;
            if demanded.is_empty() {
                break;
            }
            demanded.sort_unstable();
            demanded.dedup();
            let count = store.activate_archive_members_into(&demanded, &mut delta)?;
            extracted_archive_members += count;
            active.join_delta(store, &delta, Some(&mut shards));
            delta.clear();
            if count == 0 {
                stale = true;
                break;
            }
            if active.comdats.displaced {
                // A lower-ID COMDAT winner may have removed an unrelated definition.
                // Re-probe this stage's index, never the already scanned object tables.
                pending.clear();
                pending.extend(offers.values());
            } else {
                let names = active
                    .new_demands
                    .iter()
                    .map(|&id| &store.syms.name[id as usize]);
                pending.extend(names.chain(&init_fini).filter_map(|s| offers.get(s)));
                // Many new members can demand the same name. Key each nonempty list
                // by its first index; do not walk a stage-sized hash table every round.
                if pending.len() > 1 {
                    let mut seen = FxHashSet::default();
                    pending.retain(|indices| seen.insert(indices[0]));
                }
            }
        }
    }
    for obj in eager {
        store.objs.active[obj] = true;
        delta.push(obj);
    }
    if !delta.is_empty()
        || stale
        || last_stage.is_none_or(|last| store.dso_stages.iter().any(|&ds| ds > last))
    {
        archive_rounds += 1;
        active.join_delta(store, &delta, None);
    }

    drop(shards);
    active.bind_versions(store);
    let mut entries = resolve_active(
        backend,
        store,
        &active,
        roots
            .iter()
            .map(String::as_str)
            .filter(|name| active.live_default(store, name).is_none()),
        &shared,
    )?;
    sort_symbols(&mut entries);
    let discarded_comdat_groups = active.comdats.discarded_groups;

    // Verify no duplicate strong symbol errors exist.
    let mut by_name = FxHashMap::with_capacity_and_hasher(entries.len(), Default::default());
    for (idx, sym) in entries.iter_mut().enumerate() {
        if let SymResolution::DuplicateError { first, second } = sym.resolution {
            if allow_multiple_definition {
                sym.resolution = SymResolution::StrongDef(first);
                by_name.insert(sym.name.clone(), idx);
                continue;
            }
            return Err(LinkError::DuplicateSymbol {
                symbol: sym.name.clone(),
                first_obj: store.objs.name[first.obj_id as usize].clone(),
                second_obj: store.objs.name[second.obj_id as usize].clone(),
            });
        }
        by_name.insert(sym.name.clone(), idx);
    }

    // Named roots are still looked up by their original spelling during GC
    // and layout. Alias their lookup, not the output symbol or .dynsym row.
    for name in roots.iter().chain(&init_fini) {
        if let Some(di) = active.live_default(store, name) {
            let idx = by_name[&store.syms.name[di]];
            by_name.insert(name.clone(), idx);
        }
    }
    Ok(GlobalSymTable {
        entries,
        by_name,
        archive_rounds,
        extracted_archive_members,
        discarded_comdat_groups,
    })
}
