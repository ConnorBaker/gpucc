//! Algebraic Semilattice Global Symbol Resolution & Bulk-Synchronous `.a` Archive Extraction.
//!
//! Models ELF64 global symbol binding explicitly as a **Bounded Join-Semilattice**
//! `(SymResolution, join, Bottom)`. Because `join` is strictly associative, commutative,
//! and idempotent (ordinal sum of product/min/top-2 semilattices), parallel segmented
//! reduction produces bit-identical symbol tables regardless of thread count or scheduling.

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
    for d in &mut store.secs.discarded {
        *d = false;
    }
    let mut winners: FxHashMap<&str, (u32, u32, usize)> = FxHashMap::default();
    for (idx, cg) in store.comdat_groups.iter().enumerate() {
        if !store.objs.active[cg.obj_id as usize] {
            continue;
        }
        let key = (cg.obj_id, cg.group_orig_shndx);
        match winners.get(cg.signature.as_str()) {
            None => {
                winners.insert(cg.signature.as_str(), (key.0, key.1, idx));
            }
            Some(&(w_obj, w_sh, _)) => {
                if key < (w_obj, w_sh) {
                    winners.insert(cg.signature.as_str(), (key.0, key.1, idx));
                }
            }
        }
    }

    let mut discarded_groups = 0usize;
    for (idx, cg) in store.comdat_groups.iter().enumerate() {
        if !store.objs.active[cg.obj_id as usize] {
            continue;
        }
        if let Some(&(_, _, winner_idx)) = winners.get(cg.signature.as_str()) {
            if idx != winner_idx {
                discarded_groups += 1;
                for &sec_id in &cg.member_sec_ids {
                    store.secs.discarded[sec_id as usize] = true;
                }
            }
        }
    }
    discarded_groups
}

/// Bind explicitly versioned references to this link's own default-version definitions: once
/// an active object defines `foo@@VER` (stored under the name `foo`), an undefined `foo@VER`
/// in any active object means that very definition, so the reference is renamed to `foo`.
/// (A reference to a non-default `foo@VER` definition, or to a shared library's `foo@VER`,
/// already matches by its qualified name.)
fn bind_refs_to_default_versions(store: &mut ColumnarStore) {
    let defaults: FxHashSet<(String, String)> = store
        .sym_versions
        .iter()
        .filter(|&(&sym_id, ver)| {
            ver.is_default && store.objs.active[store.syms.obj_id[sym_id as usize] as usize]
        })
        .map(|(&sym_id, ver)| (store.syms.name[sym_id as usize].clone(), ver.version.clone()))
        .collect();
    if defaults.is_empty() {
        return;
    }
    for obj_id in 0..store.objs.len() {
        if !store.objs.active[obj_id] {
            continue;
        }
        let (sym_start, sym_end) = store.objs.sym_range[obj_id];
        for sym_id in sym_start..sym_end {
            let si = sym_id as usize;
            if store.syms.st_shndx[si] != SHN_UNDEF || store.syms.st_bind[si] == STB_LOCAL {
                continue;
            }
            let Some((base, version, _)) = split_versioned_name(&store.syms.name[si]) else {
                continue;
            };
            if defaults.contains(&(base.to_string(), version.to_string())) {
                let base = base.to_string();
                store.syms.name_hash_128[si] = hash128_bytes(base.as_bytes());
                store.syms.name[si] = base;
            }
        }
    }
}

/// Candidate row for `(name_hash_128, sym_name, candidate)` segmented reduction.
#[derive(Clone)]
pub struct SymCandidate<'a> {
    pub name_hash_128: u128,
    pub name: &'a str,
    pub candidate: SymResolution,
}

/// Perform parallel segmented sort + semilattice reduction over a stream of `SymCandidate`s.
pub fn segmented_reduce_candidates(mut candidates: Vec<SymCandidate<'_>>) -> Vec<ResolvedSymbol> {
    if candidates.is_empty() {
        return Vec::new();
    }

    // Sort purely by `(name_hash_128, name)` — candidate ordering within a segment is irrelevant
    // because `SymResolution::join` is associative and commutative!
    candidates.sort_unstable_by(|a, b| {
        a.name_hash_128
            .cmp(&b.name_hash_128)
            .then_with(|| a.name.cmp(b.name))
    });

    let n = candidates.len();
    let n_threads = rayon::current_num_threads().clamp(1, 16);
    if n_threads <= 1 || n < 512 {
        return reduce_segment_slice(&candidates);
    }

    let mut boundaries = Vec::with_capacity(n_threads + 1);
    boundaries.push(0usize);
    let target_step = n.div_ceil(n_threads);
    let mut cur = target_step;
    while cur < n {
        while cur < n
            && candidates[cur - 1].name_hash_128 == candidates[cur].name_hash_128
            && candidates[cur - 1].name == candidates[cur].name
        {
            cur += 1;
        }
        if cur < n {
            boundaries.push(cur);
            cur = (cur + target_step).min(n);
        }
    }
    boundaries.push(n);

    let part_outputs: Vec<Vec<ResolvedSymbol>> = boundaries
        .par_windows(2)
        .map(|w| reduce_segment_slice(&candidates[w[0]..w[1]]))
        .collect();

    let total_syms: usize = part_outputs.iter().map(|v| v.len()).sum();
    let mut merged = Vec::with_capacity(total_syms);
    for part in part_outputs {
        merged.extend(part);
    }
    merged
}

fn reduce_segment_slice(slice: &[SymCandidate<'_>]) -> Vec<ResolvedSymbol> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < slice.len() {
        let h = slice[i].name_hash_128;
        let name = slice[i].name;
        let mut acc = slice[i].candidate;
        i += 1;
        while i < slice.len() && slice[i].name_hash_128 == h && slice[i].name == name {
            acc = acc.join(&slice[i].candidate);
            i += 1;
        }
        out.push(ResolvedSymbol {
            name: name.to_string(),
            name_hash_128: h,
            resolution: acc,
        });
    }
    out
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
    let entry_hash = hash128_bytes(entry_symbol.as_bytes());
    let extern_roots: Vec<(String, u128)> = store
        .extern_syms
        .iter()
        .filter(|s| !s.is_empty())
        .map(|s| (s.clone(), hash128_bytes(s.as_bytes())))
        .collect();
    let init_fini_roots: Vec<(String, u128)> = store
        .init_fini_syms
        .iter()
        .filter(|s| !s.is_empty())
        .map(|s| (s.clone(), hash128_bytes(s.as_bytes())))
        .collect();
    let mut archive_rounds = 0usize;
    let mut extracted_archive_members = 0usize;

    let run_one_round = |store: &mut ColumnarStore,
                         active_lazy_stage: Option<u32>,
                         max_dso_stage: u32|
     -> (Vec<ResolvedSymbol>, usize) {
        let discarded_comdats = deduplicate_active_comdats(store);
        bind_refs_to_default_versions(store);

        // Mark which `sym_id`s are actually referenced by at least one relocation in an active,
        // non-COMDAT-discarded, allocatable (`SHF_ALLOC`) section (`kklemon/gpucc` Issue #11 +
        // ignore relocations from non-alloc `.debug_*` sections!).
        let mut sym_referenced = vec![false; store.syms.len()];
        for sec_id in 0..store.secs.len() {
            let obj_id = store.secs.obj_id[sec_id] as usize;
            if !store.objs.active[obj_id] || store.secs.discarded[sec_id] {
                continue;
            }
            if (store.secs.sh_flags[sec_id] & SHF_ALLOC) == 0 {
                continue;
            }
            let (r_start, r_end) = store.secs.reloc_range[sec_id];
            for rel_id in r_start..r_end {
                let target_sym = store.relocs.sym_id[rel_id as usize] as usize;
                sym_referenced[target_sym] = true;
            }
        }

        let reduced = {
            let mut candidates: Vec<SymCandidate<'_>> = Vec::with_capacity(
                store.syms.len() / 2 + store.lazy_archive_syms.len() / 4 + 4,
            );
            let mut referenced_undef_names: FxHashSet<&str> = FxHashSet::default();
            let mut strong_undef_names: FxHashSet<&str> = FxHashSet::default();

            // Seed entry symbol (`_start` / `-e <sym>`) and `-u` / `EXTERN(...)` roots so
            // archives providing them are automatically extracted when visited.
            if demand_entry_symbol && !entry_symbol.is_empty() {
                referenced_undef_names.insert(entry_symbol);
                strong_undef_names.insert(entry_symbol);
                candidates.push(SymCandidate {
                    name_hash_128: entry_hash,
                    name: entry_symbol,
                    candidate: SymResolution::Undefined { ref_obj: 0 },
                });
            }
            for (ext_sym, ext_hash) in &extern_roots {
                referenced_undef_names.insert(ext_sym.as_str());
                strong_undef_names.insert(ext_sym.as_str());
                candidates.push(SymCandidate {
                    name_hash_128: *ext_hash,
                    name: ext_sym.as_str(),
                    candidate: SymResolution::Undefined { ref_obj: 0 },
                });
            }
            for (if_sym, if_hash) in &init_fini_roots {
                strong_undef_names.insert(if_sym.as_str());
                candidates.push(SymCandidate {
                    name_hash_128: *if_hash,
                    name: if_sym.as_str(),
                    candidate: SymResolution::Undefined { ref_obj: 0 },
                });
            }

            // Gather non-local symbols from all active objects (skipping COMDAT-discarded sections
            // and unreferenced `STB_WEAK` `SHN_UNDEF` symbols, while every strong `STB_GLOBAL`
            // `SHN_UNDEF` `.symtab` entry triggers matching `.a` archive extraction as in GNU `ld`).
            for obj_id in 0..store.objs.len() {
                if !store.objs.active[obj_id] {
                    continue;
                }
                let (sym_start, sym_end) = store.objs.sym_range[obj_id];
                for sym_id in sym_start..sym_end {
                    let si = sym_id as usize;
                    let bind = store.syms.st_bind[si];
                    if bind == STB_LOCAL {
                        continue;
                    }
                    let name = store.syms.name[si].as_str();
                    if name.is_empty() {
                        continue;
                    }
                    if let Some(sec_id) = store.syms.sec_id[si] {
                        if store.secs.discarded[sec_id as usize] {
                            continue;
                        }
                    }

                    let shndx = store.syms.st_shndx[si];
                    let cand = if shndx == SHN_UNDEF {
                        if bind == STB_WEAK {
                            if !sym_referenced[si] {
                                continue;
                            }
                            referenced_undef_names.insert(name);
                            SymResolution::WeakUndefined {
                                ref_obj: obj_id as u32,
                            }
                        } else {
                            referenced_undef_names.insert(name);
                            strong_undef_names.insert(name);
                            SymResolution::Undefined {
                                ref_obj: obj_id as u32,
                            }
                        }
                    } else if shndx == SHN_COMMON || store.syms.st_type[si] == STT_COMMON {
                        SymResolution::CommonDef {
                            max_size: store.syms.st_size[si],
                            max_align: normalize_pow2_align(store.syms.st_value[si].max(1)),
                            min_obj: obj_id as u32,
                        }
                    } else {
                        let orig_shndx = store.syms.sec_id[si]
                            .map(|sid| store.secs.orig_shndx[sid as usize])
                            .unwrap_or(shndx as u32);
                        let def = DefInfo {
                            obj_id: obj_id as u32,
                            orig_shndx,
                            sec_id: store.syms.sec_id[si],
                            value: store.syms.st_value[si],
                            size: store.syms.st_size[si],
                            st_type: store.syms.st_type[si],
                            st_other: store.syms.st_other[si],
                        };
                        if bind == STB_WEAK {
                            SymResolution::WeakDef(def)
                        } else {
                            SymResolution::StrongDef(def)
                        }
                    };

                    candidates.push(SymCandidate {
                        name_hash_128: store.syms.name_hash_128[si],
                        name,
                        candidate: cand,
                    });
                }
            }

            // Gather lazy archive candidates for NOT-yet-active archive members belonging to the
            // current positional stage / `--start-group` (`active_lazy_stage`) that match an
            // active strong `Undefined` symbol, so `WeakUndefined` never extracts an archive
            // member and never loses its `WeakUndefined` resolution.
            let mut earliest_lazy_order: FxHashMap<&str, u32> = FxHashMap::default();
            if let Some(stage) = active_lazy_stage {
                for lazy in &store.lazy_archive_syms {
                    if store
                        .archive_stages
                        .get(lazy.archive_id as usize)
                        .copied()
                        .flatten()
                        != Some(stage)
                        || store.objs.active[lazy.obj_id as usize]
                    {
                        continue;
                    }
                    let s = lazy.name.as_str();
                    if !strong_undef_names.contains(s) {
                        continue;
                    }
                    if !store.shared_syms.is_empty() {
                        earliest_lazy_order
                            .entry(s)
                            .and_modify(|ord| *ord = (*ord).min(lazy.cli_order))
                            .or_insert(lazy.cli_order);
                    }
                    candidates.push(SymCandidate {
                        name_hash_128: lazy.name_hash_128,
                        name: s,
                        candidate: SymResolution::LazyArchiveMember {
                            archive_id: lazy.archive_id,
                            member_id: lazy.member_id,
                            demanded_by: None,
                        },
                    });
                }
            }

            // Gather exported `ET_DYN` `.so` definitions (`SharedDef`) seen up to `max_dso_stage`
            // for referenced symbols, yielding to any static `.a` archive in this stage that
            // preceded the `.so` on the CLI link line.
            if !store.shared_syms.is_empty() && !referenced_undef_names.is_empty() {
                for ssym in &store.shared_syms {
                    if store
                        .dso_stages
                        .get(ssym.dso_id as usize)
                        .is_some_and(|&ds| ds > max_dso_stage)
                    {
                        continue;
                    }
                    let s = ssym.name.as_str();
                    if !referenced_undef_names.contains(s) {
                        continue;
                    }
                    if earliest_lazy_order
                        .get(s)
                        .is_some_and(|&ar_ord| ar_ord < ssym.cli_order)
                    {
                        continue;
                    }
                    candidates.push(SymCandidate {
                        name_hash_128: ssym.name_hash_128,
                        name: s,
                        candidate: SymResolution::SharedDef(SharedDefInfo {
                            cli_order: ssym.cli_order,
                            dso_id: ssym.dso_id,
                            st_type: ssym.st_type,
                            st_bind: ssym.st_bind,
                            size: ssym.st_size,
                        }),
                    });
                }
            }

            segmented_reduce_candidates(candidates)
        };

        (reduced, discarded_comdats)
    };

    let mut lazy_stages: Vec<u32> = store.archive_stages.iter().flatten().copied().collect();
    lazy_stages.sort_unstable();
    lazy_stages.dedup();

    let (mut entries, discarded_comdat_groups) = if lazy_stages.is_empty()
        || store.lazy_archive_syms.is_empty()
    {
        archive_rounds += 1;
        run_one_round(store, None, u32::MAX)
    } else {
        // Temporarily deactivate eager objects placed after earlier lazy archives so positional
        // single-pass `.a` scanning matches GNU `ld` while `--start-group` / `GROUP(...)` shares a stage.
        for obj_id in 0..store.objs.len() {
            if store.objs.eager.get(obj_id).copied().unwrap_or(false) {
                store.objs.active[obj_id] = false;
            }
        }

        let mut last_reduced = Vec::new();
        let mut last_discarded = 0usize;
        let mut had_stale_lazy = false;

        for &stage in &lazy_stages {
            for obj_id in 0..store.objs.len() {
                if store.objs.eager.get(obj_id).copied().unwrap_or(false)
                    && store.objs.stage.get(obj_id).copied().unwrap_or(0) <= stage
                {
                    store.objs.active[obj_id] = true;
                }
            }
            loop {
                archive_rounds += 1;
                let (reduced, discarded_comdats) = run_one_round(store, Some(stage), stage);
                let mut demanded: Vec<(u32, u32)> = Vec::new();
                for entry in &reduced {
                    if let SymResolution::LazyArchiveMember {
                        archive_id,
                        member_id,
                        demanded_by: Some(_),
                    } = entry.resolution
                    {
                        demanded.push((archive_id, member_id));
                    }
                }
                last_reduced = reduced;
                last_discarded = discarded_comdats;
                if demanded.is_empty() {
                    had_stale_lazy = false;
                    break;
                }
                demanded.sort_unstable();
                demanded.dedup();
                let newly_activated = store.activate_archive_members(&demanded)?;
                extracted_archive_members += newly_activated;
                if newly_activated == 0 {
                    had_stale_lazy = true;
                    break;
                }
            }
        }

        let last_stage = *lazy_stages.last().unwrap();
        let mut any_trailing_input = false;
        for obj_id in 0..store.objs.len() {
            if store.objs.eager.get(obj_id).copied().unwrap_or(false) && !store.objs.active[obj_id]
            {
                store.objs.active[obj_id] = true;
                any_trailing_input = true;
            }
        }
        if store.dso_stages.iter().any(|&ds| ds > last_stage) {
            any_trailing_input = true;
        }
        if any_trailing_input || had_stale_lazy {
            archive_rounds += 1;
            run_one_round(store, None, u32::MAX)
        } else {
            (last_reduced, last_discarded)
        }
    };

    if store.arch.is_none() {
        return Err(LinkError::NoInputs);
    }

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

    Ok(GlobalSymTable {
        entries,
        by_name,
        archive_rounds,
        extracted_archive_members,
        discarded_comdat_groups,
    })
}
