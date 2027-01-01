//! Parallel Frontier BFS `--gc-sections`, `SHF_MERGE | SHF_STRINGS` whole-record deduplication,
//! and 128-Bit Iterative Merkle Identical Code/Readonly Folding (`--icf=safe` / `--icf=all`).

use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use crate::elf::*;
use crate::ingest::{worker_count, ColumnarStore};
use crate::sym_resolve::{GlobalSymTable, SymResolution};
use crate::version_script::{DynamicList, SymExportPlan, VersionScript, VersionVerdict};

/// Identical Code Folding mode (`--no-icf`, `--icf=safe`, `--icf` / `--icf=all`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IcfMode {
    #[default]
    None,
    /// Safe ICF: only fold `SHF_EXECINSTR` code sections whose addresses are never taken
    /// (i.e. only referenced by direct call/branch relocations or `.eh_frame`), preserving
    /// C/C++ pointer inequality for distinct functions (`&f != &g`) and `.rodata` constants.
    Safe,
    /// Aggressive ICF: fold all identical `SHF_EXECINSTR` and readonly `SHT_PROGBITS` sections.
    All,
}

// ============================================================
// Parallel Frontier BFS (`--gc-sections`)
// ============================================================
#[derive(Debug)]
pub struct GcResult {
    pub live_secs: Vec<bool>,
    pub live_commons: Vec<bool>, // indexed by `GlobalSymTable.entries` index
    pub dead_sections_removed: usize,
    pub bfs_rounds: usize,
}

#[inline]
pub fn is_gpu_payload_section(name: &str) -> bool {
    name == ".nv_fatbin"
        || name.starts_with(".nv_fatbin.")
        || name == ".nvFatBinSegment"
        || name.starts_with(".nvFatBinSegment.")
        || name == "__nv_module_id"
        || name.starts_with("__nv_module_id.")
        || name == "__nv_relfatbin"
        || name == ".gpu_ptx"
        || name.starts_with(".gpu_ptx.")
        || name == ".gpu_fatbin"
        || name.starts_with(".cuda_fatbin")
}

#[inline]
pub fn is_gc_root_section(name: &str, sh_type: u32, sh_flags: u64) -> bool {
    if (sh_flags & SHF_GNU_RETAIN) != 0 {
        return true;
    }
    if sh_type == SHT_NOTE {
        return true;
    }
    if matches!(
        sh_type,
        SHT_INIT_ARRAY | SHT_FINI_ARRAY | SHT_PREINIT_ARRAY
    ) {
        return true;
    }
    if matches!(
        name,
        ".init" | ".fini" | ".init_array" | ".fini_array" | ".preinit_array" | ".ctors" | ".dtors"
    ) || name.starts_with(".init_array.")
        || name.starts_with(".fini_array.")
        || name.starts_with(".ctors.")
        || name.starts_with(".dtors.")
    {
        return true;
    }
    is_gpu_payload_section(name)
}

#[inline]
pub fn is_unwind_metadata_section(name: &str, sh_type: u32) -> bool {
    name == ".eh_frame" || name.starts_with(".eh_frame.") || sh_type == SHT_X86_64_UNWIND
}

#[inline]
pub fn is_merge_string_section(store: &ColumnarStore, sec_id: u32) -> bool {
    let si = sec_id as usize;
    let flags = store.secs.sh_flags[si];
    store.secs.sh_type[si] == SHT_PROGBITS
        && (flags & SHF_ALLOC) != 0
        && (flags & (SHF_MERGE | SHF_STRINGS)) == (SHF_MERGE | SHF_STRINGS)
        && store.secs.sh_entsize[si] <= 1
        && store.secs.reloc_range[si].0 == store.secs.reloc_range[si].1
}

struct EhFdeGcDep {
    eh_sec_id: u32,
    dep_secs: Vec<u32>,
    dep_commons: Vec<usize>,
}

fn resolve_gc_reloc_target(
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    sym_id: usize,
) -> (Option<u32>, Option<usize>) {
    if store.syms.st_bind[sym_id] == STB_LOCAL {
        (store.syms.sec_id[sym_id], None)
    } else {
        let sym_name = store.syms.name[sym_id].as_str();
        match global_syms.by_name.get(sym_name) {
            Some(&g_idx) => match global_syms.entries[g_idx].resolution {
                SymResolution::StrongDef(def) | SymResolution::WeakDef(def) => (def.sec_id, None),
                SymResolution::CommonDef { .. } => (None, Some(g_idx)),
                _ => (None, None),
            },
            None => (None, None),
        }
    }
}

pub fn run_gc_sections(
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    entry_symbol: &str,
    enable_gc: bool,
) -> GcResult {
    run_gc_sections_ext(store, global_syms, entry_symbol, enable_gc, false)
}

pub fn run_gc_sections_ext(
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    entry_symbol: &str,
    enable_gc: bool,
    export_all_globals: bool,
) -> GcResult {
    let kind = if export_all_globals {
        OutputKind::SharedLib
    } else {
        OutputKind::StaticExec
    };
    run_gc_sections_with_exports(
        store,
        global_syms,
        entry_symbol,
        enable_gc,
        kind,
        export_all_globals,
        &SymExportPlan::default(),
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_gc_sections_with_exports(
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    entry_symbol: &str,
    enable_gc: bool,
    output_kind: OutputKind,
    export_dynamic: bool,
    sym_export: &SymExportPlan,
    version_script: Option<&VersionScript>,
    dynamic_list: Option<&DynamicList>,
) -> GcResult {
    let n_secs = store.secs.len();
    let n_gsyms = global_syms.entries.len();

    if !enable_gc {
        let mut live_secs = vec![false; n_secs];
        for sec_id in 0..n_secs {
            let obj_id = store.secs.obj_id[sec_id] as usize;
            if store.objs.active[obj_id]
                && !store.secs.discarded[sec_id]
                && (store.secs.sh_flags[sec_id] & SHF_ALLOC) != 0
            {
                live_secs[sec_id] = true;
            }
        }
        let live_commons = global_syms
            .entries
            .iter()
            .map(|e| matches!(e.resolution, SymResolution::CommonDef { .. }))
            .collect();
        return GcResult {
            live_secs,
            live_commons,
            dead_sections_removed: 0,
            bfs_rounds: 0,
        };
    }

    // Pre-parse active `.eh_frame` sections so each FDE's LSDA (`.gcc_except_table.*`) and its
    // CIE's personality slot (`DW.ref.*`) become live iff the FDE's target function section is live!
    let mut eh_deps_by_code_sec: Vec<Vec<EhFdeGcDep>> = (0..n_secs).map(|_| Vec::new()).collect();
    let mut terminator_only_eh_secs: Vec<u32> = Vec::new();
    let mut unparsed_eh_secs: Vec<u32> = Vec::new();

    for sec_id in 0..n_secs {
        let obj_id = store.secs.obj_id[sec_id] as usize;
        if !store.objs.active[obj_id]
            || store.secs.discarded[sec_id]
            || (store.secs.sh_flags[sec_id] & SHF_ALLOC) == 0
            || !is_unwind_metadata_section(&store.secs.name[sec_id], store.secs.sh_type[sec_id])
        {
            continue;
        }

        match gpucc_ehframe::parse_eh_frame(&store.secs.data[sec_id], 0, 1) {
            Ok(parsed) => {
                if parsed.fdes.is_empty() {
                    terminator_only_eh_secs.push(sec_id as u32);
                    continue;
                }
                let (r_start, r_end) = store.secs.reloc_range[sec_id];
                let mut cie_deps: Vec<(Vec<u32>, Vec<usize>)> =
                    Vec::with_capacity(parsed.cies.len());
                for cie in &parsed.cies {
                    let c_lo = cie.offset as u64;
                    let c_hi = (cie.offset + cie.size) as u64;
                    let mut d_secs = Vec::new();
                    let mut d_coms = Vec::new();
                    for rel_id in r_start..r_end {
                        let ri = rel_id as usize;
                        let roff = store.relocs.r_offset[ri];
                        if roff >= c_lo && roff < c_hi {
                            let (tsec, tcom) = resolve_gc_reloc_target(
                                store,
                                global_syms,
                                store.relocs.sym_id[ri] as usize,
                            );
                            if let Some(s) = tsec {
                                d_secs.push(s);
                            }
                            if let Some(c) = tcom {
                                d_coms.push(c);
                            }
                        }
                    }
                    cie_deps.push((d_secs, d_coms));
                }

                for fde in &parsed.fdes {
                    let f_lo = fde.offset as u64;
                    let f_hi = (fde.offset + fde.size) as u64;
                    let pc_off = fde.pc_begin_offset as u64;
                    let mut code_sec_opt: Option<u32> = None;
                    let (mut d_secs, mut d_coms) = cie_deps[fde.cie_index].clone();

                    for rel_id in r_start..r_end {
                        let ri = rel_id as usize;
                        let roff = store.relocs.r_offset[ri];
                        if roff < f_lo || roff >= f_hi {
                            continue;
                        }
                        let (tsec, tcom) = resolve_gc_reloc_target(
                            store,
                            global_syms,
                            store.relocs.sym_id[ri] as usize,
                        );
                        if roff == pc_off {
                            code_sec_opt = tsec;
                        } else {
                            if let Some(s) = tsec {
                                d_secs.push(s);
                            }
                            if let Some(c) = tcom {
                                d_coms.push(c);
                            }
                        }
                    }

                    if let Some(code_sec) = code_sec_opt
                        && (code_sec as usize) < n_secs
                    {
                        d_secs.sort_unstable();
                        d_secs.dedup();
                        d_coms.sort_unstable();
                        d_coms.dedup();
                        eh_deps_by_code_sec[code_sec as usize].push(EhFdeGcDep {
                            eh_sec_id: sec_id as u32,
                            dep_secs: d_secs,
                            dep_commons: d_coms,
                        });
                    }
                }
            }
            Err(_) => {
                unparsed_eh_secs.push(sec_id as u32);
            }
        }
    }

    let live_atomic: Vec<AtomicBool> = (0..n_secs).map(|_| AtomicBool::new(false)).collect();
    let common_atomic: Vec<AtomicBool> = (0..n_gsyms).map(|_| AtomicBool::new(false)).collect();
    let mut frontier: Vec<u32> = Vec::new();
    let mut total_alloc_candidates = 0usize;

    // 1. Seed root sections: entry symbol section + explicit `-u` / `EXTERN(...)` roots (+ exported
    //    dynamic symbols in `-shared`, `--export-dynamic`, `--dynamic-list`, `--version-script`, or
    //    DSO-interposing symbols) + `.init_array` / `.fini_array` + `SHT_NOTE` + `.nv_fatbin`/`.gpu_ptx`.
    let mut seed_named_root = |sym_name: &str| {
        if !sym_name.is_empty()
            && let Some(&sym_idx) = global_syms.by_name.get(sym_name)
        {
            match global_syms.entries[sym_idx].resolution {
                SymResolution::StrongDef(def) | SymResolution::WeakDef(def) => {
                    if let Some(sec_id) = def.sec_id {
                        let si = sec_id as usize;
                        if !store.secs.discarded[si]
                            && (store.secs.sh_flags[si] & SHF_ALLOC) != 0
                            && !live_atomic[si].swap(true, Ordering::Relaxed)
                        {
                            frontier.push(sec_id);
                        }
                    }
                }
                SymResolution::CommonDef { .. } => {
                    common_atomic[sym_idx].store(true, Ordering::Relaxed);
                }
                _ => {}
            }
        }
    };
    seed_named_root(entry_symbol);
    for ext_sym in &store.extern_syms {
        seed_named_root(ext_sym);
    }

    if output_kind.is_dynamic() {
        let export_all = output_kind == OutputKind::SharedLib || export_dynamic;
        for (g_idx, entry) in global_syms.entries.iter().enumerate() {
            if sym_export.is_force_local(g_idx) {
                continue;
            }
            let exported_root = export_all
                || store.dso_sym_names.contains(&entry.name)
                || dynamic_list.is_some_and(|dl| dl.matches(&entry.name))
                || version_script.is_some_and(|vs| {
                    matches!(vs.classify(&entry.name), VersionVerdict::Global { .. })
                })
                || sym_export
                    .object_versions
                    .iter()
                    .any(|ov| ov.gsym_idx == g_idx as u32);
            if !exported_root {
                continue;
            }
            match entry.resolution {
                SymResolution::StrongDef(def) | SymResolution::WeakDef(def) => {
                    let vis = def.st_other & 0x3;
                    if !matches!(vis, STV_HIDDEN | STV_INTERNAL)
                        && let Some(sec_id) = def.sec_id
                    {
                        let si = sec_id as usize;
                        if !store.secs.discarded[si]
                            && (store.secs.sh_flags[si] & SHF_ALLOC) != 0
                            && !live_atomic[si].swap(true, Ordering::Relaxed)
                        {
                            frontier.push(sec_id);
                        }
                    }
                }
                SymResolution::CommonDef { .. } => {
                    common_atomic[g_idx].store(true, Ordering::Relaxed);
                }
                _ => {}
            }
        }
    }

    for sec_id in 0..n_secs {
        let obj_id = store.secs.obj_id[sec_id] as usize;
        if !store.objs.active[obj_id] || store.secs.discarded[sec_id] {
            continue;
        }
        let flags = store.secs.sh_flags[sec_id];
        if (flags & SHF_ALLOC) == 0 {
            continue;
        }
        if !is_unwind_metadata_section(&store.secs.name[sec_id], store.secs.sh_type[sec_id]) {
            total_alloc_candidates += 1;
        }
        if is_gc_root_section(
            &store.secs.name[sec_id],
            store.secs.sh_type[sec_id],
            flags,
        ) && !live_atomic[sec_id].swap(true, Ordering::Relaxed)
        {
            frontier.push(sec_id as u32);
        }
    }

    // 2. Bulk-synchronous parallel frontier expansion along `(Section -> Reloc -> Sym -> Section)`,
    //    activating FDE LSDAs (`.gcc_except_table.*`) and CIE personalities (`DW.ref.*`) whenever
    //    a function section becomes live!
    let mut bfs_rounds = 0usize;
    while !frontier.is_empty() {
        bfs_rounds += 1;
        let n_threads = worker_count(frontier.len() / 16 + 1);
        let expand_one = |sec_id: u32, next_out: &mut Vec<u32>| {
            let si = sec_id as usize;
            // `.eh_frame` points backward to functions; never allow unwind tables to keep dead code alive.
            if is_unwind_metadata_section(&store.secs.name[si], store.secs.sh_type[si]) {
                return;
            }
            for fde_dep in &eh_deps_by_code_sec[si] {
                live_atomic[fde_dep.eh_sec_id as usize].store(true, Ordering::Relaxed);
                for &c_idx in &fde_dep.dep_commons {
                    common_atomic[c_idx].store(true, Ordering::Relaxed);
                }
                for &target_sec in &fde_dep.dep_secs {
                    let tsi = target_sec as usize;
                    if !store.secs.discarded[tsi]
                        && (store.secs.sh_flags[tsi] & SHF_ALLOC) != 0
                        && !live_atomic[tsi].swap(true, Ordering::Relaxed)
                    {
                        next_out.push(target_sec);
                    }
                }
            }
            let (rel_start, rel_end) = store.secs.reloc_range[si];
            for rel_id in rel_start..rel_end {
                let sym_id = store.relocs.sym_id[rel_id as usize] as usize;
                let (tsec_opt, tcom_opt) = resolve_gc_reloc_target(store, global_syms, sym_id);
                if let Some(target_sec) = tsec_opt {
                    let tsi = target_sec as usize;
                    if !store.secs.discarded[tsi]
                        && (store.secs.sh_flags[tsi] & SHF_ALLOC) != 0
                        && !live_atomic[tsi].swap(true, Ordering::Relaxed)
                    {
                        next_out.push(target_sec);
                    }
                }
                if let Some(g_idx) = tcom_opt {
                    common_atomic[g_idx].store(true, Ordering::Relaxed);
                }
            }
        };

        if n_threads <= 1 {
            let mut next_frontier = Vec::new();
            for &sec_id in &frontier {
                expand_one(sec_id, &mut next_frontier);
            }
            next_frontier.sort_unstable();
            frontier = next_frontier;
        } else {
            let chunk_size = frontier.len().div_ceil(n_threads);
            let mut locals: Vec<Vec<u32>> =
                (0..frontier.chunks(chunk_size).len()).map(|_| Vec::new()).collect();
            thread::scope(|s| {
                for (f_chunk, local_next) in frontier.chunks(chunk_size).zip(locals.iter_mut()) {
                    s.spawn(move || {
                        for &sec_id in f_chunk {
                            expand_one(sec_id, local_next);
                        }
                    });
                }
            });
            let mut next_frontier: Vec<u32> = locals.into_iter().flatten().collect();
            next_frontier.sort_unstable();
            frontier = next_frontier;
        }
    }

    let mut live_secs: Vec<bool> = live_atomic
        .into_iter()
        .map(|b| b.into_inner())
        .collect();
    let live_commons: Vec<bool> = common_atomic
        .into_iter()
        .map(|b| b.into_inner())
        .collect();

    // 3. Retain terminator-only `.eh_frame` sections (`crtend.o` / `crtendS.o`) whenever any
    //    unwind table or executable code is live, and fallback-retain any unparsed unwind section
    //    for objects with live code.
    let mut obj_has_live_code = vec![false; store.objs.len()];
    let mut any_live_code_or_eh = false;
    for (sec_id, &is_live) in live_secs.iter().enumerate() {
        if is_live {
            if (store.secs.sh_flags[sec_id] & SHF_EXECINSTR) != 0 {
                obj_has_live_code[store.secs.obj_id[sec_id] as usize] = true;
                any_live_code_or_eh = true;
            } else if is_unwind_metadata_section(
                &store.secs.name[sec_id],
                store.secs.sh_type[sec_id],
            ) {
                any_live_code_or_eh = true;
            }
        }
    }
    if any_live_code_or_eh {
        for eh_sec in terminator_only_eh_secs {
            live_secs[eh_sec as usize] = true;
        }
    }
    for eh_sec in unparsed_eh_secs {
        let obj_id = store.secs.obj_id[eh_sec as usize] as usize;
        if obj_has_live_code[obj_id] {
            live_secs[eh_sec as usize] = true;
        }
    }

    let mut live_non_unwind = 0usize;
    for (sec_id, &is_live) in live_secs.iter().enumerate() {
        if is_live && !is_unwind_metadata_section(&store.secs.name[sec_id], store.secs.sh_type[sec_id])
        {
            live_non_unwind += 1;
        }
    }
    let dead_sections_removed = total_alloc_candidates.saturating_sub(live_non_unwind);

    GcResult {
        live_secs,
        live_commons,
        dead_sections_removed,
        bfs_rounds,
    }
}

// ============================================================
// x86-64 RIP-Relative Immediate-Operand Bias Decoder
// ============================================================
/// For an x86-64 RIP-relative relocation at `r_offset` in `caller_data`, returns the signed
/// distance `-(4 + trailing_imm_bytes)` from the relocation site `P` to `next_RIP`.
///
/// Standard instructions (`lea`, `mov reg, mem`, `call`) end right after `disp32` (`-4`), whereas
/// memory-immediate instructions (`cmp $imm32, mem(%rip)` = `81 3d disp32 imm32`, `movb $imm8, mem(%rip)`
/// = `c6 05 disp32 imm8`, `test`, `imul`, `0f ba`, `0f 3a`, etc.) have 1, 2, or 4 trailing
/// immediate bytes (`-5`, `-6`, or `-8`).
pub fn x86_64_rip_rel_bias(caller_data: &[u8], r_offset: u64) -> i64 {
    let off = r_offset as usize;
    if off < 2 || off.saturating_add(4) > caller_data.len() {
        return -4;
    }
    let modrm = caller_data[off - 1];
    // Every RIP-relative ModRM byte has `mod = 0b00` and `r/m = 0b101` (`(modrm & 0xc7) == 0x05`).
    if (modrm & 0xc7) != 0x05 {
        return -4;
    }
    let reg_op = (modrm >> 3) & 0x7;
    let op = caller_data[off - 2];
    let rem_after_disp = caller_data.len() - (off + 4);

    // Check 3-byte `0F 3A XX` escape (all `0F 3A` SSE4/AVX instructions take `imm8`)
    if off >= 4 && caller_data[off - 4] == 0x0f && caller_data[off - 3] == 0x3a {
        return if rem_after_disp >= 1 { -5 } else { -4 };
    }
    // Check 2-byte `0F XX` escape with `imm8`
    if off >= 3 && caller_data[off - 3] == 0x0f {
        if matches!(
            op,
            0x70..=0x73 | 0xa4 | 0xac | 0xba | 0xc2 | 0xc4..=0xc6
        ) && rem_after_disp >= 1
        {
            return -5;
        }
        return -4;
    }

    // Scan up to 4 legacy / REX prefix bytes preceding `op` at `off - 2`
    let mut has_66 = false;
    let mut has_rex_w = false;
    let mut p = off - 2;
    let mut steps = 0usize;
    while p > 0 && steps < 4 {
        let b = caller_data[p - 1];
        if (0x40..=0x4f).contains(&b) {
            if (b & 0x08) != 0 {
                has_rex_w = true;
            }
            p -= 1;
            steps += 1;
        } else if b == 0x66 {
            has_66 = true;
            p -= 1;
            steps += 1;
        } else if matches!(
            b,
            0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 | 0x67 | 0xf0 | 0xf2 | 0xf3
        ) {
            p -= 1;
            steps += 1;
        } else {
            break;
        }
    }

    let imm16_or_32_bias = if has_66 && !has_rex_w {
        if rem_after_disp >= 2 {
            -6
        } else {
            -4
        }
    } else if rem_after_disp >= 4 {
        -8
    } else {
        -4
    };

    match op {
        0x80 | 0x82 | 0x83 | 0x6b | 0xc0 | 0xc1 if rem_after_disp >= 1 => -5,
        0xc6 if reg_op == 0 && rem_after_disp >= 1 => -5,
        0xf6 if reg_op <= 1 && rem_after_disp >= 1 => -5,
        0x81 | 0x69 => imm16_or_32_bias,
        0xc7 if reg_op == 0 => imm16_or_32_bias,
        0xf7 if reg_op <= 1 => imm16_or_32_bias,
        _ => -4,
    }
}

// ============================================================
// `SHF_MERGE | SHF_STRINGS` Whole-Record String Literal Deduplication
// ============================================================
#[derive(Debug, Clone, Copy)]
pub struct StringRecord {
    pub start: u64,
    pub end_inclusive: u64,
    pub pool_off: u64,
}

#[derive(Debug, Default)]
pub struct MergedStringPool {
    pub data: Vec<u8>,
    pub align: u64,
    /// Per-section sorted table of placed NUL-terminated whole string records.
    pub sec_records: HashMap<u32, Vec<StringRecord>>,
    pub is_merged_sec: Vec<bool>,
    pub strings_deduplicated: usize,
}

impl MergedStringPool {
    /// Map any base or interior byte offset `sec_off` inside a merged string section `sec_id`
    /// to its exact byte offset inside `self.data` via binary search over whole string records.
    #[inline]
    pub fn lookup_sec_offset(&self, sec_id: u32, sec_off: u64) -> u64 {
        let Some(records) = self.sec_records.get(&sec_id) else {
            return 0;
        };
        if records.is_empty() {
            return 0;
        }
        // Binary search for the record `r` with `r.start <= sec_off <= r.end_inclusive`.
        let idx = records.partition_point(|r| r.end_inclusive < sec_off);
        if let Some(rec) = records.get(idx) {
            if sec_off >= rec.start {
                return rec.pool_off + (sec_off - rec.start);
            }
        }
        if let Some(last) = records.last() {
            if sec_off >= last.start {
                return last.pool_off + (sec_off - last.start);
            }
        }
        0
    }

    /// Resolve a relocation pointing into a `SHF_MERGE | SHF_STRINGS` section.
    /// Returns `Some((pool_offset, residual_addend))` when `target_sec_id` was merged into the pool.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_reloc_target(
        &self,
        arch: Arch,
        caller_is_exec: bool,
        caller_sec_data: &[u8],
        r_offset: u64,
        target_sec_id: u32,
        sym_st_type: u8,
        sym_st_value: u64,
        r_type: u32,
        r_addend: i64,
    ) -> Option<(u64, i64)> {
        if !self
            .is_merged_sec
            .get(target_sec_id as usize)
            .copied()
            .unwrap_or(false)
        {
            return None;
        }
        let (sec_str_off, residual_addend) = compute_merge_str_offset(
            arch,
            caller_is_exec,
            caller_sec_data,
            r_offset,
            sym_st_type,
            sym_st_value,
            r_type,
            r_addend,
        );
        let pool_off = self.lookup_sec_offset(target_sec_id, sec_str_off);
        Some((pool_off, residual_addend))
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn compute_merge_str_offset(
    arch: Arch,
    caller_is_exec: bool,
    caller_sec_data: &[u8],
    r_offset: u64,
    sym_st_type: u8,
    sym_st_value: u64,
    r_type: u32,
    r_addend: i64,
) -> (u64, i64) {
    if sym_st_type != STT_SECTION {
        (sym_st_value, r_addend)
    } else {
        // Non-executable sections (e.g. Clang `-fPIC` `.rodata` relative lookup tables
        // `.long (.rodata.str1.1 + 4) - .`) use `pc_bias = 0` relative to `P`, NOT an x86-64
        // instruction `next_RIP` bias!
        let pc_bias: i64 = if arch == Arch::X86_64 && caller_is_exec {
            match r_type {
                R_X86_64_PC32 => x86_64_rip_rel_bias(caller_sec_data, r_offset),
                R_X86_64_PLT32 => -4,
                _ => 0,
            }
        } else {
            0
        };
        let raw = r_addend - pc_bias;
        let off = if raw < 0 { 0 } else { raw as u64 };
        (off, pc_bias)
    }
}

#[derive(Clone)]
struct RawRecord {
    start: u64,
    end_inclusive: u64,
    align: u64,
    demanded: bool,
}

fn partition_nul_records(sec_bytes: &[u8], sec_align: u64) -> Vec<RawRecord> {
    let mut records = Vec::new();
    if sec_bytes.is_empty() {
        records.push(RawRecord {
            start: 0,
            end_inclusive: 0,
            align: sec_align,
            demanded: false,
        });
        return records;
    }
    let max_tz = sec_align.trailing_zeros();
    let mut pos = 0usize;
    while pos < sec_bytes.len() {
        let start = pos as u64;
        let rel_nul = sec_bytes[pos..].iter().position(|&b| b == 0);
        let end_inclusive = match rel_nul {
            Some(d) => (pos + d) as u64,
            None => (sec_bytes.len() - 1) as u64,
        };
        let rec_align = if start == 0 {
            sec_align
        } else {
            1u64 << start.trailing_zeros().min(max_tz)
        };
        records.push(RawRecord {
            start,
            end_inclusive,
            align: rec_align,
            demanded: false,
        });
        pos = (end_inclusive as usize) + 1;
    }
    records
}

fn mark_demanded_record(records: &mut [RawRecord], off: u64) {
    if records.is_empty() {
        return;
    }
    let idx = records.partition_point(|r| r.end_inclusive < off);
    if let Some(rec) = records.get_mut(idx) {
        rec.demanded = true;
    } else if let Some(last) = records.last_mut() {
        last.demanded = true;
    }
}

pub fn build_merged_string_pool(
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    live_secs: &[bool],
    enable_merge: bool,
) -> MergedStringPool {
    let n_secs = store.secs.len();
    let mut pool = MergedStringPool {
        data: Vec::new(),
        align: 1,
        sec_records: HashMap::new(),
        is_merged_sec: vec![false; n_secs],
        strings_deduplicated: 0,
    };
    if !enable_merge {
        return pool;
    }

    let arch = store.arch.unwrap_or(Arch::X86_64);
    let mut raw_by_sec: HashMap<u32, Vec<RawRecord>> = HashMap::new();
    for sec_id in 0..n_secs {
        if live_secs[sec_id] && is_merge_string_section(store, sec_id as u32) {
            pool.is_merged_sec[sec_id] = true;
            let sec_align = normalize_pow2_align(store.secs.sh_addralign[sec_id]).min(64);
            raw_by_sec.insert(
                sec_id as u32,
                partition_nul_records(&store.secs.data[sec_id], sec_align),
            );
        }
    }
    if raw_by_sec.is_empty() {
        return pool;
    }

    // 1. Mark whole NUL-terminated records demanded by live relocations (including interior offsets!).
    for (sec_id, &is_live) in live_secs.iter().enumerate() {
        if !is_live || pool.is_merged_sec[sec_id] {
            continue;
        }
        let caller_bytes = &store.secs.data[sec_id];
        let caller_is_exec = (store.secs.sh_flags[sec_id] & SHF_EXECINSTR) != 0;
        let (rel_start, rel_end) = store.secs.reloc_range[sec_id];
        for rel_id in rel_start..rel_end {
            let ri = rel_id as usize;
            let r_offset = store.relocs.r_offset[ri];
            let sym_id = store.relocs.sym_id[ri] as usize;
            let r_type = store.relocs.r_type[ri];
            let r_addend = store.relocs.r_addend[ri];
            let bind = store.syms.st_bind[sym_id];

            if bind == STB_LOCAL {
                if let Some(tsec) = store.syms.sec_id[sym_id] {
                    if let Some(recs) = raw_by_sec.get_mut(&tsec) {
                        let (off, _) = compute_merge_str_offset(
                            arch,
                            caller_is_exec,
                            caller_bytes,
                            r_offset,
                            store.syms.st_type[sym_id],
                            store.syms.st_value[sym_id],
                            r_type,
                            r_addend,
                        );
                        mark_demanded_record(recs, off);
                    }
                }
            } else {
                let sname = store.syms.name[sym_id].as_str();
                if let Some(&g_idx) = global_syms.by_name.get(sname) {
                    if let SymResolution::StrongDef(def) | SymResolution::WeakDef(def) =
                        global_syms.entries[g_idx].resolution
                    {
                        if let Some(tsec) = def.sec_id {
                            if let Some(recs) = raw_by_sec.get_mut(&tsec) {
                                let off = (def.value as i64 + r_addend.max(0)) as u64;
                                mark_demanded_record(recs, def.value);
                                mark_demanded_record(recs, off);
                            }
                        }
                    }
                }
            }
        }
    }

    // Also mark records containing defined non-section symbols in live merged string sections.
    for obj_id in 0..store.objs.len() {
        if !store.objs.active[obj_id] {
            continue;
        }
        let (sym_start, sym_end) = store.objs.sym_range[obj_id];
        for sym_id in sym_start..sym_end {
            let si = sym_id as usize;
            if store.syms.st_type[si] == STT_SECTION {
                continue;
            }
            if let Some(tsec) = store.syms.sec_id[si] {
                if let Some(recs) = raw_by_sec.get_mut(&tsec) {
                    mark_demanded_record(recs, store.syms.st_value[si]);
                }
            }
        }
    }

    // 2. Collect demanded whole records and sort by DESCENDING alignment first, then `(obj_id, orig_shndx, start)`
    //    so stricter-aligned duplicates are always placed first and reused by looser-aligned duplicates.
    let mut demanded_recs: Vec<(u32, usize, u64)> = Vec::new(); // (sec_id, rec_idx, align)
    for (&sec_id, recs) in &raw_by_sec {
        for (r_idx, rec) in recs.iter().enumerate() {
            if rec.demanded {
                demanded_recs.push((sec_id, r_idx, rec.align));
            }
        }
    }
    demanded_recs.sort_unstable_by_key(|&(sec_id, r_idx, al)| {
        (
            Reverse(al),
            store.secs.obj_id[sec_id as usize],
            store.secs.orig_shndx[sec_id as usize],
            raw_by_sec[&sec_id][r_idx].start,
        )
    });

    // 3. Intern whole NUL-terminated records once, preserving alignment AND preventing any
    //    `<= 4096`-byte record from straddling a 4 KiB virtual page boundary (vital for paired
    //    AArch64 `ADRP (.rodata.str + start)` + `:lo12:(.rodata.str + start + k)`!).
    let mut interned: HashMap<Vec<u8>, u64> = HashMap::new(); // whole_record_bytes -> pool_off
    let mut placed_by_sec: HashMap<u32, Vec<StringRecord>> = HashMap::new();
    let mut page_padded = false;

    for (sec_id, r_idx, req_align) in demanded_recs {
        let rec = &raw_by_sec[&sec_id][r_idx];
        let sec_bytes = &store.secs.data[sec_id as usize];
        pool.align = pool.align.max(req_align);

        let slice: Vec<u8> = if sec_bytes.is_empty() {
            vec![0]
        } else {
            let s = rec.start as usize;
            let e = (rec.end_inclusive as usize).min(sec_bytes.len() - 1);
            let mut v = sec_bytes[s..=e].to_vec();
            if !v.ends_with(&[0]) {
                v.push(0);
            }
            v
        };

        let placed_off = if let Some(&existing_off) = interned.get(&slice) {
            if existing_off % req_align == 0 {
                pool.strings_deduplicated += 1;
                existing_off
            } else {
                place_record_in_pool(&mut pool.data, &slice, req_align, &mut page_padded)
            }
        } else {
            let off = place_record_in_pool(&mut pool.data, &slice, req_align, &mut page_padded);
            interned.insert(slice, off);
            off
        };

        placed_by_sec
            .entry(sec_id)
            .or_default()
            .push(StringRecord {
                start: rec.start,
                end_inclusive: rec.end_inclusive,
                pool_off: placed_off,
            });
    }

    if page_padded || (arch == Arch::AArch64 && pool.data.len() > 64) {
        pool.align = pool.align.max(4096);
    }

    for recs in placed_by_sec.values_mut() {
        recs.sort_unstable_by_key(|r| r.start);
    }
    pool.sec_records = placed_by_sec;

    pool
}

fn place_record_in_pool(
    pool_data: &mut Vec<u8>,
    slice: &[u8],
    req_align: u64,
    page_padded: &mut bool,
) -> u64 {
    let mut aligned_pos = align_up(pool_data.len() as u64, req_align) as usize;
    // Never let a `<= 4096`-byte string record straddle a 4 KiB boundary!
    if !slice.is_empty() && slice.len() <= 4096 {
        let first_page = aligned_pos / 4096;
        let last_page = (aligned_pos + slice.len() - 1) / 4096;
        if first_page != last_page {
            aligned_pos = (first_page + 1) * 4096;
            *page_padded = true;
        }
    }
    if aligned_pos > pool_data.len() {
        pool_data.resize(aligned_pos, 0);
    }
    let placed_off = pool_data.len() as u64;
    pool_data.extend_from_slice(slice);
    placed_off
}

// ============================================================
// 128-Bit Iterative Merkle Identical Code & Readonly Folding (`--icf`)
// ============================================================
#[derive(Debug)]
pub struct IcfResult {
    /// Maps every `sec_id` to its canonical `sec_id` (`canonical_sec[s] == s` if unfolded).
    pub canonical_sec: Vec<u32>,
    /// Adjusted alignments (`max` over all sections folded into each canonical section).
    pub effective_align: Vec<u64>,
    pub folded_sections: usize,
    pub merkle_rounds: usize,
}

/// Section flags two sections must share to fold. `SHF_X86_64_LARGE` is included so a
/// large-model section (placed in the far post-`.bss` segment, reached only by 64-bit
/// relocations) never becomes the canonical copy of a small-model one.
const ICF_IDENTITY_FLAGS: u64 = SHF_ALLOC | SHF_EXECINSTR | SHF_X86_64_LARGE;

#[derive(Clone, Copy, PartialEq, Eq)]
enum NormRelocTarget {
    SelfSection(i64),
    IcfCandidate { target_sec: u32, intra_off: i64 },
    FixedSection { target_sec: u32, intra_off: i64 },
    MergedStr { pool_off: u64, residual_addend: i64 },
    GlobalCommon { gsym_idx: u32, addend: i64 },
    Unresolved { gsym_idx: u32, addend: i64 },
    Absolute { val: u64, addend: i64 },
}

#[derive(Clone, Copy)]
struct NormReloc {
    r_offset: u64,
    r_type: u32,
    target: NormRelocTarget,
}

#[inline]
fn is_direct_call_or_jump_reloc(arch: Arch, r_type: u32) -> bool {
    match arch {
        Arch::X86_64 => r_type == R_X86_64_PLT32,
        Arch::AArch64 => matches!(
            r_type,
            R_AARCH64_CALL26 | R_AARCH64_JUMP26 | R_AARCH64_CONDBR19
        ),
    }
}

pub fn run_merkle_icf(
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    live_secs: &[bool],
    merged_strings: &MergedStringPool,
    entry_symbol: &str,
    icf_mode: IcfMode,
    output_kind: OutputKind,
) -> IcfResult {
    run_merkle_icf_with_exports(
        store,
        global_syms,
        live_secs,
        merged_strings,
        entry_symbol,
        icf_mode,
        output_kind,
        &SymExportPlan::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_merkle_icf_with_exports(
    store: &ColumnarStore,
    global_syms: &GlobalSymTable,
    live_secs: &[bool],
    merged_strings: &MergedStringPool,
    entry_symbol: &str,
    icf_mode: IcfMode,
    output_kind: OutputKind,
    sym_export: &SymExportPlan,
) -> IcfResult {
    let n_secs = store.secs.len();
    let mut canonical_sec: Vec<u32> = (0..n_secs as u32).collect();
    let mut effective_align: Vec<u64> = store
        .secs
        .sh_addralign
        .iter()
        .map(|&a| normalize_pow2_align(a))
        .collect();

    if icf_mode == IcfMode::None || n_secs == 0 {
        return IcfResult {
            canonical_sec,
            effective_align,
            folded_sections: 0,
            merkle_rounds: 0,
        };
    }

    let arch = store.arch.unwrap_or(Arch::X86_64);
    let entry_sec_id: Option<u32> = global_syms.by_name.get(entry_symbol).and_then(|&idx| {
        match global_syms.entries[idx].resolution {
            SymResolution::StrongDef(d) | SymResolution::WeakDef(d) => d.sec_id,
            _ => None,
        }
    });

    // Under `IcfMode::Safe`, identify sections whose address is taken by any non-call/branch
    // relocation across live non-unwind sections.
    let mut address_taken = vec![false; n_secs];
    if icf_mode == IcfMode::Safe {
        for (caller_sec, &is_live) in live_secs.iter().enumerate() {
            if !is_live
                || is_unwind_metadata_section(
                    &store.secs.name[caller_sec],
                    store.secs.sh_type[caller_sec],
                )
            {
                continue;
            }
            let (r_start, r_end) = store.secs.reloc_range[caller_sec];
            for rel_id in r_start..r_end {
                let ri = rel_id as usize;
                let r_type = store.relocs.r_type[ri];
                if is_direct_call_or_jump_reloc(arch, r_type) {
                    continue;
                }
                let sym_id = store.relocs.sym_id[ri] as usize;
                let target_sec = if store.syms.st_bind[sym_id] == STB_LOCAL {
                    store.syms.sec_id[sym_id]
                } else {
                    global_syms
                        .by_name
                        .get(store.syms.name[sym_id].as_str())
                        .and_then(|&gi| match global_syms.entries[gi].resolution {
                            SymResolution::StrongDef(d) | SymResolution::WeakDef(d) => d.sec_id,
                            _ => None,
                        })
                };
                if let Some(tsec) = target_sec {
                    address_taken[tsec as usize] = true;
                }
            }
        }
    }

    // A section defining an `STT_GNU_IFUNC` symbol holds a resolver whose identity matters
    // (its `.iplt` stub, `IRELATIVE` relocation and `.dynsym` entry name exactly it): never fold.
    let mut defines_ifunc = vec![false; n_secs];
    for obj_id in 0..store.objs.len() {
        if !store.objs.active[obj_id] {
            continue;
        }
        let (s_start, s_end) = store.objs.sym_range[obj_id];
        for sym_id in s_start..s_end {
            let si = sym_id as usize;
            if store.syms.st_type[si] == STT_GNU_IFUNC
                && let Some(sec) = store.syms.sec_id[si]
            {
                defines_ifunc[sec as usize] = true;
            }
        }
    }

    // Identify ICF-eligible sections:
    // - `IcfMode::All`: live, allocatable, non-writable `SHT_PROGBITS` (both `.text.*` and `.rodata.*`).
    // - `IcfMode::Safe`: ONLY `SHF_EXECINSTR` code sections with `!address_taken[sec_id]`.
    let mut eligible = vec![false; n_secs];
    let mut candidates: Vec<u32> = Vec::new();
    for sec_id in 0..n_secs {
        if !live_secs[sec_id] || merged_strings.is_merged_sec[sec_id] {
            continue;
        }
        if Some(sec_id as u32) == entry_sec_id {
            continue;
        }
        let flags = store.secs.sh_flags[sec_id];
        let stype = store.secs.sh_type[sec_id];
        let name = store.secs.name[sec_id].as_str();
        let mode_ok = match icf_mode {
            IcfMode::None => false,
            IcfMode::Safe => (flags & SHF_EXECINSTR) != 0 && !address_taken[sec_id],
            IcfMode::All => true,
        };
        if mode_ok
            && stype == SHT_PROGBITS
            && (flags & SHF_ALLOC) != 0
            && (flags & (SHF_WRITE | SHF_TLS)) == 0
            && !store.secs.data[sec_id].is_empty()
            && !defines_ifunc[sec_id]
            && !is_gc_root_section(name, stype, flags)
            && !is_unwind_metadata_section(name, stype)
        {
            eligible[sec_id] = true;
            candidates.push(sec_id as u32);
        }
    }

    if candidates.len() < 2 {
        return IcfResult {
            canonical_sec,
            effective_align,
            folded_sections: 0,
            merkle_rounds: 0,
        };
    }

    candidates.sort_unstable_by_key(|&sid| {
        (
            store.secs.obj_id[sid as usize],
            store.secs.orig_shndx[sid as usize],
        )
    });

    // Pre-normalize relocations and record single-callee `IcfCandidate` links for 8-hop chain lookahead.
    let mut norm_relocs: HashMap<u32, Vec<NormReloc>> = HashMap::with_capacity(candidates.len());
    let mut single_icf_callee: Vec<Option<(u32, i64)>> = vec![None; n_secs];

    for &sec_id in &candidates {
        let caller_bytes = &store.secs.data[sec_id as usize];
        let caller_is_exec = (store.secs.sh_flags[sec_id as usize] & SHF_EXECINSTR) != 0;
        let (r_start, r_end) = store.secs.reloc_range[sec_id as usize];
        let mut list = Vec::with_capacity((r_end - r_start) as usize);
        let mut icf_callee_count = 0usize;
        let mut sole_callee: Option<(u32, i64)> = None;

        for rel_id in r_start..r_end {
            let ri = rel_id as usize;
            let r_offset = store.relocs.r_offset[ri];
            let r_type = store.relocs.r_type[ri];
            let r_addend = store.relocs.r_addend[ri];
            let sym_id = store.relocs.sym_id[ri] as usize;
            let bind = store.syms.st_bind[sym_id];

            let target = if bind == STB_LOCAL && store.syms.st_type[sym_id] == STT_GNU_IFUNC {
                // A reference to an IFUNC means "whatever its resolver returns" (reached
                // through its own `.iplt` stub), never "the bytes at the resolver's address":
                // key it by symbol identity so it never compares equal to a plain reference
                // to the resolver function or to another IFUNC sharing that resolver.
                NormRelocTarget::Unresolved {
                    gsym_idx: u32::MAX - (sym_id as u32),
                    addend: r_addend,
                }
            } else if bind == STB_LOCAL {
                if let Some(tsec) = store.syms.sec_id[sym_id] {
                    if let Some((pool_off, res_add)) = merged_strings.resolve_reloc_target(
                        arch,
                        caller_is_exec,
                        caller_bytes,
                        r_offset,
                        tsec,
                        store.syms.st_type[sym_id],
                        store.syms.st_value[sym_id],
                        r_type,
                        r_addend,
                    ) {
                        NormRelocTarget::MergedStr {
                            pool_off,
                            residual_addend: res_add,
                        }
                    } else {
                        let intra = (store.syms.st_value[sym_id] as i64).wrapping_add(r_addend);
                        if tsec == sec_id {
                            NormRelocTarget::SelfSection(intra)
                        } else if eligible[tsec as usize] {
                            icf_callee_count += 1;
                            sole_callee = Some((tsec, intra));
                            NormRelocTarget::IcfCandidate {
                                target_sec: tsec,
                                intra_off: intra,
                            }
                        } else {
                            NormRelocTarget::FixedSection {
                                target_sec: tsec,
                                intra_off: intra,
                            }
                        }
                    }
                } else {
                    NormRelocTarget::Absolute {
                        val: store.syms.st_value[sym_id],
                        addend: r_addend,
                    }
                }
            } else {
                let sname = store.syms.name[sym_id].as_str();
                if let Some(&g_idx) = global_syms.by_name.get(sname) {
                    match global_syms.entries[g_idx].resolution {
                        // In a `-shared` library a default-visibility global may be interposed
                        // at run time by another module's definition, so a reference to it means
                        // "whatever `ld.so` binds this NAME to", never "these bytes". Key it by
                        // symbol identity: two sections referencing distinct preemptible symbols
                        // must never fold, even when the symbols' own definitions are identical.
                        SymResolution::StrongDef(def) | SymResolution::WeakDef(def)
                            if def.st_type == STT_GNU_IFUNC
                                || (output_kind == OutputKind::SharedLib
                                    && (def.st_other & 0x3) == STV_DEFAULT
                                    && !sym_export.binds_locally(g_idx)) =>
                        {
                            NormRelocTarget::Unresolved {
                                gsym_idx: g_idx as u32,
                                addend: r_addend,
                            }
                        }
                        SymResolution::StrongDef(def) | SymResolution::WeakDef(def) => {
                            if let Some(tsec) = def.sec_id {
                                if let Some((pool_off, res_add)) = merged_strings
                                    .resolve_reloc_target(
                                        arch,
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
                                    NormRelocTarget::MergedStr {
                                        pool_off,
                                        residual_addend: res_add,
                                    }
                                } else {
                                    let intra = (def.value as i64).wrapping_add(r_addend);
                                    if tsec == sec_id {
                                        NormRelocTarget::SelfSection(intra)
                                    } else if eligible[tsec as usize] {
                                        icf_callee_count += 1;
                                        sole_callee = Some((tsec, intra));
                                        NormRelocTarget::IcfCandidate {
                                            target_sec: tsec,
                                            intra_off: intra,
                                        }
                                    } else {
                                        NormRelocTarget::FixedSection {
                                            target_sec: tsec,
                                            intra_off: intra,
                                        }
                                    }
                                }
                            } else {
                                NormRelocTarget::Absolute {
                                    val: def.value,
                                    addend: r_addend,
                                }
                            }
                        }
                        SymResolution::CommonDef { .. } => NormRelocTarget::GlobalCommon {
                            gsym_idx: g_idx as u32,
                            addend: r_addend,
                        },
                        _ => NormRelocTarget::Unresolved {
                            gsym_idx: g_idx as u32,
                            addend: r_addend,
                        },
                    }
                } else {
                    NormRelocTarget::Unresolved {
                        gsym_idx: u32::MAX - (sym_id as u32),
                        addend: r_addend,
                    }
                }
            };
            list.push(NormReloc {
                r_offset,
                r_type,
                target,
            });
        }
        if icf_callee_count == 1 {
            single_icf_callee[sec_id as usize] = sole_callee;
        }
        norm_relocs.insert(sec_id, list);
    }

    // Round 0: compute leaf/intrinsic 128-bit digest of every eligible section.
    let mut digests = vec![0u128; n_secs];
    for &sec_id in &candidates {
        let si = sec_id as usize;
        let mut h = Hasher128::new(0x4943_465f_4c45_4146); // "ICF_LEAF"
        h.write_u64(store.secs.sh_flags[si] & ICF_IDENTITY_FLAGS);
        h.write_bytes(&store.secs.data[si]);
        h.write_u64(norm_relocs[&sec_id].len() as u64);
        digests[si] = h.finish();
    }

    // Iterative bulk-synchronous 128-bit Merkle propagation with 8-hop single-callee chain
    // lookahead (propagates 8 call levels per round!) and strict convergence verification.
    let max_rounds = candidates.len() + 2;
    let mut prev_class_count = 0usize;
    let mut merkle_rounds = 0usize;
    let mut converged = false;

    for round in 0..max_rounds {
        merkle_rounds += 1;
        let next_digests: Vec<(u32, u128)> = {
            let compute_digest = |sec_id: u32| -> (u32, u128) {
                let si = sec_id as usize;
                let mut h = Hasher128::new(0x4943_465f_4d52_4b4c); // "ICF_MRKL"
                // Mix previous round's digest to guarantee strict partition refinement!
                h.write_u128(digests[si]);
                h.write_u64(store.secs.sh_flags[si] & ICF_IDENTITY_FLAGS);
                h.write_bytes(&store.secs.data[si]);
                let rels = &norm_relocs[&sec_id];
                h.write_u64(rels.len() as u64);
                for nr in rels {
                    h.write_u64(nr.r_offset);
                    h.write_u32(nr.r_type);
                    match nr.target {
                        NormRelocTarget::SelfSection(off) => {
                            h.write_u8(1);
                            h.write_u64(off as u64);
                        }
                        NormRelocTarget::IcfCandidate {
                            target_sec,
                            intra_off,
                        } => {
                            h.write_u8(2);
                            h.write_u128(digests[target_sec as usize]);
                            h.write_u64(intra_off as u64);
                            // 8-hop single-callee chain lookahead (`mold`-style fast convergence)
                            let mut cur = target_sec;
                            for _hop in 0..8 {
                                if let Some((next_sec, next_off)) = single_icf_callee[cur as usize]
                                {
                                    h.write_u8(0x2a);
                                    h.write_u128(digests[next_sec as usize]);
                                    h.write_u64(next_off as u64);
                                    cur = next_sec;
                                } else {
                                    break;
                                }
                            }
                        }
                        NormRelocTarget::FixedSection {
                            target_sec,
                            intra_off,
                        } => {
                            h.write_u8(3);
                            h.write_u32(target_sec);
                            h.write_u64(intra_off as u64);
                        }
                        NormRelocTarget::MergedStr {
                            pool_off,
                            residual_addend,
                        } => {
                            h.write_u8(4);
                            h.write_u64(pool_off);
                            h.write_u64(residual_addend as u64);
                        }
                        NormRelocTarget::GlobalCommon { gsym_idx, addend } => {
                            h.write_u8(5);
                            h.write_u32(gsym_idx);
                            h.write_u64(addend as u64);
                        }
                        NormRelocTarget::Unresolved { gsym_idx, addend } => {
                            h.write_u8(6);
                            h.write_u32(gsym_idx);
                            h.write_u64(addend as u64);
                        }
                        NormRelocTarget::Absolute { val, addend } => {
                            h.write_u8(7);
                            h.write_u64(val);
                            h.write_u64(addend as u64);
                        }
                    }
                }
                (sec_id, h.finish())
            };

            let n_threads = worker_count(candidates.len() / 64 + 1);
            if n_threads <= 1 {
                candidates.iter().map(|&sid| compute_digest(sid)).collect()
            } else {
                let chunk_size = candidates.len().div_ceil(n_threads);
                let mut parts: Vec<Vec<(u32, u128)>> =
                    (0..candidates.chunks(chunk_size).len()).map(|_| Vec::new()).collect();
                thread::scope(|s| {
                    for (c_chunk, out_part) in candidates.chunks(chunk_size).zip(parts.iter_mut()) {
                        s.spawn(move || {
                            *out_part = c_chunk.iter().map(|&sid| compute_digest(sid)).collect();
                        });
                    }
                });
                parts.into_iter().flatten().collect()
            }
        };

        let mut unique_hashes = Vec::with_capacity(next_digests.len());
        for &(sid, d) in &next_digests {
            digests[sid as usize] = d;
            unique_hashes.push(d);
        }
        unique_hashes.sort_unstable();
        unique_hashes.dedup();
        let class_count = unique_hashes.len();
        if round >= 1 && class_count == prev_class_count {
            converged = true;
            break;
        }
        prev_class_count = class_count;
    }

    // NEVER fold if Merkle partition refinement did not reach exact fixed-point convergence!
    if !converged {
        return IcfResult {
            canonical_sec,
            effective_align,
            folded_sections: 0,
            merkle_rounds,
        };
    }

    // Group candidates by converged 128-bit Merkle digest, then verify exact structural equality.
    let mut buckets: HashMap<u128, Vec<u32>> = HashMap::new();
    for &sec_id in &candidates {
        buckets
            .entry(digests[sec_id as usize])
            .or_default()
            .push(sec_id);
    }

    let mut folded_sections = 0usize;
    for (_hash, group) in buckets {
        if group.len() < 2 {
            continue;
        }
        let mut assigned = vec![false; group.len()];
        for i in 0..group.len() {
            if assigned[i] {
                continue;
            }
            let canon = group[i];
            assigned[i] = true;
            for j in (i + 1)..group.len() {
                if assigned[j] {
                    continue;
                }
                let other = group[j];
                if sections_structurally_equal(store, &norm_relocs, &digests, canon, other) {
                    assigned[j] = true;
                    canonical_sec[other as usize] = canon;
                    effective_align[canon as usize] =
                        effective_align[canon as usize].max(effective_align[other as usize]);
                    folded_sections += 1;
                }
            }
        }
    }

    IcfResult {
        canonical_sec,
        effective_align,
        folded_sections,
        merkle_rounds,
    }
}

fn sections_structurally_equal(
    store: &ColumnarStore,
    norm_relocs: &HashMap<u32, Vec<NormReloc>>,
    digests: &[u128],
    a: u32,
    b: u32,
) -> bool {
    let ai = a as usize;
    let bi = b as usize;
    if (store.secs.sh_flags[ai] & ICF_IDENTITY_FLAGS) != (store.secs.sh_flags[bi] & ICF_IDENTITY_FLAGS)
    {
        return false;
    }
    if store.secs.data[ai] != store.secs.data[bi] {
        return false;
    }
    let ra = &norm_relocs[&a];
    let rb = &norm_relocs[&b];
    if ra.len() != rb.len() {
        return false;
    }
    for (x, y) in ra.iter().zip(rb.iter()) {
        if x.r_offset != y.r_offset || x.r_type != y.r_type {
            return false;
        }
        let eq_target = match (x.target, y.target) {
            (
                NormRelocTarget::IcfCandidate {
                    target_sec: ta,
                    intra_off: oa,
                },
                NormRelocTarget::IcfCandidate {
                    target_sec: tb,
                    intra_off: ob,
                },
            ) => oa == ob && digests[ta as usize] == digests[tb as usize],
            (tx, ty) => tx == ty,
        };
        if !eq_target {
            return false;
        }
    }
    true
}
