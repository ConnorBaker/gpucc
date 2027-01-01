//! Data-parallel columnar ingestion of ELF64 relocatable `.o` objects and GNU `.a` archives.
//!
//! Parses inputs across Rayon worker threads into flat Structure-of-Arrays (SoA)
//! tables (`InputObjTable`, `InputSectionTable`, `InputSymbolTable`, `InputRelocTable`), with full
//! support for GNU `.a` archives (`!<arch>\n`, `/` 32-bit BE & `/SYM64/` 64-bit BE symbol indices,
//! multiple `//` extended filename tables as emitted by `gpucc --emit-archive`, and fallback
//! parallel ELF `.symtab` indexing for symbol-table-less archives).

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use object::read::StringTable;
use object::read::elf::{FileHeader as _, SectionHeader as _, SectionTable, Sym as _};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::dynlink::{
    looks_like_gnu_linker_script, parse_elf64_shared_object, parse_gnu_linker_script,
};
use crate::elf::*;
use crate::mmap_io::{MappedBytes, SealedMemfd};
use crate::version_script::split_versioned_name;

pub const GNU_AR_MAGIC: &[u8; 8] = b"!<arch>\n";

/// Raw owned input buffer supplied by in-memory tests or callers.
#[derive(Debug, Clone)]
pub struct RawInput {
    pub name: String,
    pub bytes: Vec<u8>,
}

/// Zero-copy input backed by `MappedBytes` (read-only `mmap`, `SealedMemfd`, or small `Vec<u8>`).
#[derive(Debug, Clone)]
pub struct MappedInput {
    pub name: String,
    pub bytes: Arc<MappedBytes>,
}

impl MappedInput {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, LinkError> {
        let p = path.as_ref();
        let mapped = MappedBytes::open_file(p)?;
        Ok(Self {
            name: p.to_string_lossy().into_owned(),
            bytes: Arc::new(mapped),
        })
    }

    pub fn from_sealed_memfd(name: impl Into<String>, memfd: &SealedMemfd) -> Self {
        Self {
            name: name.into(),
            bytes: memfd.mapped_bytes(),
        }
    }

    pub fn from_vec(name: impl Into<String>, bytes: Vec<u8>) -> Self {
        Self {
            name: name.into(),
            bytes: Arc::new(MappedBytes::from_vec(bytes)),
        }
    }
}

/// Input accompanied by optional positional `--as-needed` and `--whole-archive` overrides.
#[derive(Debug, Clone)]
pub struct InputSpec {
    pub input: MappedInput,
    pub as_needed: Option<bool>,
    pub whole_archive: bool,
}

/// Options controlling linker script resolution, `-L` paths, `--start-group` / `--end-group`
/// archive groups, and shared library ingestion.
#[derive(Debug, Clone)]
pub struct IngestOptions {
    pub default_as_needed: bool,
    pub allow_shared: bool,
    pub search_dirs: Vec<PathBuf>,
    pub sysroot: Option<PathBuf>,
    /// Optional per-`InputSpec` group identifier (`Some(gid)` inside `--start-group ... --end-group`).
    pub input_groups: Vec<Option<u32>>,
}

impl Default for IngestOptions {
    fn default() -> Self {
        Self {
            default_as_needed: false,
            allow_shared: true,
            search_dirs: Vec::new(),
            sysroot: None,
            input_groups: Vec::new(),
        }
    }
}

// ============================================================
// Structure-of-Arrays (SoA) Columnar Linker Tables
// ============================================================
#[derive(Debug, Default)]
pub struct InputObjTable {
    pub name: Vec<String>,
    pub arch: Vec<Option<Arch>>,
    pub sec_range: Vec<(u32, u32)>,
    pub sym_range: Vec<(u32, u32)>,
    pub active: Vec<bool>,
    pub eager: Vec<bool>,
    pub stage: Vec<u32>,
    pub parsed: Vec<bool>,
    pub archive_ref: Vec<Option<(u32, u32)>>,
}

impl InputObjTable {
    pub fn len(&self) -> usize {
        self.name.len()
    }

    pub fn is_empty(&self) -> bool {
        self.name.is_empty()
    }
}

#[derive(Debug, Default)]
pub struct InputSectionTable {
    pub obj_id: Vec<u32>,
    pub orig_shndx: Vec<u32>,
    pub name: Vec<String>,
    pub sh_type: Vec<u32>,
    pub sh_flags: Vec<u64>,
    pub sh_size: Vec<u64>,
    pub sh_addralign: Vec<u64>,
    pub sh_entsize: Vec<u64>,
    pub data: Vec<Vec<u8>>,
    pub reloc_range: Vec<(u32, u32)>,
    pub discarded: Vec<bool>,
}

impl InputSectionTable {
    pub fn len(&self) -> usize {
        self.name.len()
    }

    pub fn is_empty(&self) -> bool {
        self.name.is_empty()
    }
}

#[derive(Debug, Default)]
pub struct InputSymbolTable {
    pub obj_id: Vec<u32>,
    pub orig_sym_idx: Vec<u32>,
    pub name: Vec<String>,
    pub name_hash_128: Vec<u128>,
    pub st_bind: Vec<u8>,
    pub st_type: Vec<u8>,
    pub st_other: Vec<u8>,
    pub st_shndx: Vec<u16>,
    pub sec_id: Vec<Option<u32>>,
    pub st_value: Vec<u64>,
    pub st_size: Vec<u64>,
}

impl InputSymbolTable {
    pub fn len(&self) -> usize {
        self.name.len()
    }

    pub fn is_empty(&self) -> bool {
        self.name.is_empty()
    }
}

#[derive(Debug, Default)]
pub struct InputRelocTable {
    pub sec_id: Vec<u32>,
    pub r_offset: Vec<u64>,
    pub r_type: Vec<u32>,
    pub sym_id: Vec<u32>,
    pub r_addend: Vec<i64>,
}

impl InputRelocTable {
    pub fn len(&self) -> usize {
        self.sec_id.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sec_id.is_empty()
    }
}

#[derive(Debug, Clone)]
pub struct ComdatGroup {
    pub obj_id: u32,
    pub group_orig_shndx: u32,
    pub signature: String,
    pub member_sec_ids: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct ArchiveMemberSlot {
    pub obj_id: u32,
    pub archive_id: u32,
    pub member_id: u32,
    pub display_name: String,
    pub backing: Arc<MappedBytes>,
    pub byte_range: Range<usize>,
}

impl ArchiveMemberSlot {
    #[inline]
    pub fn bytes(&self) -> &[u8] {
        &self.backing[self.byte_range.clone()]
    }
}

#[derive(Debug, Clone)]
pub struct LazyArchiveCandidate {
    pub name: String,
    pub name_hash_128: u128,
    pub archive_id: u32,
    pub member_id: u32,
    pub obj_id: u32,
    pub cli_order: u32,
}

#[derive(Debug, Clone)]
pub struct SharedLibRecord {
    pub dso_id: u32,
    pub cli_order: u32,
    pub path_name: String,
    pub soname: String,
    pub arch: Arch,
    pub as_needed: bool,
    /// Names of the library's version definitions (`.gnu.version_d`), indexed by
    /// [`SharedSymCandidate::ver_idx`].
    pub version_names: Vec<String>,
    /// The library's own `DT_NEEDED` sonames.
    pub needed: Vec<String>,
    /// `STB_GLOBAL` `SHN_UNDEF` names of the library's `.dynsym`
    /// (checked by `--no-allow-shlib-undefined`).
    pub strong_undefined_syms: Vec<String>,
}

/// The explicit version of a symbol an input object defines as `foo@VER` / `foo@@VER`
/// (`.symver`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObjSymVersion {
    pub version: String,
    /// `foo@@VER`: the definition unversioned references to `foo` bind to (the symbol is
    /// stored under the name `foo`). `foo@VER` keeps its qualified name.
    pub is_default: bool,
}

#[derive(Debug, Clone)]
pub struct SharedSymCandidate {
    pub name: String,
    pub name_hash_128: u128,
    pub dso_id: u32,
    pub cli_order: u32,
    pub st_bind: u8,
    pub st_type: u8,
    pub st_size: u64,
    pub st_value: u64,
    pub sec_align: u64,
    /// The version the library defines this symbol with (`None`: unversioned).
    pub ver_idx: Option<u32>,
    /// `name` is spelled `symbol@VERSION` (binds explicitly versioned references only).
    pub is_qualified: bool,
}

#[derive(Debug)]
pub struct ColumnarStore {
    pub arch: Option<Arch>,
    pub objs: InputObjTable,
    pub secs: InputSectionTable,
    pub syms: InputSymbolTable,
    pub relocs: InputRelocTable,
    pub comdat_groups: Vec<ComdatGroup>,
    /// Archive path / display names indexed by `archive_id` (used by `--exclude-libs`).
    pub archive_names: Vec<String>,
    /// Positional resolution stage indexed by `archive_id` (`Some(stage)` for lazy `.a` archives,
    /// `None` for `--whole-archive` archives).
    pub archive_stages: Vec<Option<u32>>,
    pub archive_members: Vec<ArchiveMemberSlot>,
    pub archive_lookup: FxHashMap<(u32, u32), usize>,
    pub lazy_archive_syms: Vec<LazyArchiveCandidate>,
    pub shared_libs: Vec<SharedLibRecord>,
    /// Positional resolution stage indexed by `dso_id`.
    pub dso_stages: Vec<u32>,
    pub shared_syms: Vec<SharedSymCandidate>,
    /// Names of all symbols exported or referenced (`SHN_UNDEF`) by ingested `.so` libraries,
    /// used in dynamic executables (without `--export-dynamic`) to export interposing/callback symbols.
    pub dso_sym_names: FxHashSet<String>,
    pub extern_syms: Vec<String>,
    /// `-init <sym>` / `-fini <sym>` symbols: trigger `.a` archive extraction and `--gc-sections`
    /// root retention without emitting `SHN_UNDEF` into `.symtab`/`.dynsym` or failing `-z defs`.
    pub init_fini_syms: Vec<String>,
    /// Explicit versions of defined non-local input symbols, keyed by symbol ID.
    pub sym_versions: FxHashMap<u32, ObjSymVersion>,
}

// ============================================================
// Thread-Local Parsed Object Intermediate Representation
// ============================================================
struct LocalSection {
    orig_shndx: u32,
    name: String,
    sh_type: u32,
    sh_flags: u64,
    sh_size: u64,
    sh_addralign: u64,
    sh_entsize: u64,
    data: Vec<u8>,
    relocs: Vec<LocalReloc>,
}

struct LocalSymbol {
    orig_sym_idx: u32,
    name: String,
    name_hash_128: u128,
    st_bind: u8,
    st_type: u8,
    st_other: u8,
    st_shndx: u16,
    local_sec_idx: Option<u32>,
    st_value: u64,
    st_size: u64,
    version: Option<ObjSymVersion>,
}

struct LocalReloc {
    r_offset: u64,
    r_type: u32,
    local_sym_idx: u32,
    r_addend: i64,
}

struct LocalComdat {
    group_orig_shndx: u32,
    signature: String,
    member_local_secs: Vec<u32>,
}

struct ParsedObject {
    obj_id: u32,
    name: String,
    arch: Arch,
    sections: Vec<LocalSection>,
    symbols: Vec<LocalSymbol>,
    comdats: Vec<LocalComdat>,
}

// ============================================================
// Parallel Zero-Copy `mmap` File Opening & Columnar Ingestion Entrypoints
// ============================================================
pub fn map_inputs_parallel(paths: &[impl AsRef<Path>]) -> Result<Vec<MappedInput>, LinkError> {
    let path_strs: Vec<String> = paths
        .iter()
        .map(|p| p.as_ref().to_string_lossy().into_owned())
        .collect();
    if path_strs.is_empty() {
        return Err(LinkError::NoInputs);
    }
    path_strs
        .into_par_iter()
        .map(|p| {
            let mapped = MappedBytes::open_file(&p)?;
            Ok(MappedInput {
                name: p,
                bytes: Arc::new(mapped),
            })
        })
        .collect()
}

pub fn ingest_inputs(inputs: &[RawInput]) -> Result<ColumnarStore, LinkError> {
    let mapped: Vec<MappedInput> = inputs
        .iter()
        .map(|inp| MappedInput::from_vec(inp.name.clone(), inp.bytes.clone()))
        .collect();
    ingest_mapped_inputs(&mapped)
}

pub fn ingest_mapped_inputs(inputs: &[MappedInput]) -> Result<ColumnarStore, LinkError> {
    let specs: Vec<InputSpec> = inputs
        .iter()
        .cloned()
        .map(|input| InputSpec {
            input,
            as_needed: None,
            whole_archive: false,
        })
        .collect();
    ingest_input_specs(&specs, &IngestOptions::default())
}

const MAX_LINKER_SCRIPT_DEPTH: usize = 8;

fn expand_inputs_with_scripts(
    specs: &[InputSpec],
    opts: &IngestOptions,
) -> Result<(Vec<(MappedInput, bool, bool, Option<u32>)>, Vec<String>), LinkError> {
    let mut flat: Vec<(MappedInput, bool, bool, Option<u32>)> = Vec::with_capacity(specs.len());
    let mut extern_syms: Vec<String> = Vec::new();
    let mut cur_search_dirs = opts.search_dirs.clone();
    let mut next_group_id: u32 = opts
        .input_groups
        .iter()
        .flatten()
        .copied()
        .max()
        .map_or(0, |m| m + 1);

    #[allow(clippy::too_many_arguments)]
    fn visit_one(
        inp: MappedInput,
        eff_as_needed: bool,
        whole_archive: bool,
        cur_group: Option<u32>,
        depth: usize,
        next_group_id: &mut u32,
        search_dirs: &mut Vec<PathBuf>,
        sysroot: Option<&Path>,
        allow_shared: bool,
        flat: &mut Vec<(MappedInput, bool, bool, Option<u32>)>,
        extern_syms: &mut Vec<String>,
    ) -> Result<(), LinkError> {
        let slice = inp.bytes.as_slice();
        if looks_like_gnu_linker_script(slice) {
            if depth >= MAX_LINKER_SCRIPT_DEPTH {
                return Err(LinkError::Parse(format!(
                    "{}: exceeded maximum GNU linker script nesting depth ({MAX_LINKER_SCRIPT_DEPTH})",
                    inp.name
                )));
            }
            let parsed = parse_gnu_linker_script(
                &inp.name,
                slice,
                eff_as_needed,
                search_dirs,
                sysroot,
                allow_shared,
            )?;
            search_dirs.extend(parsed.extra_search_dirs);
            extern_syms.extend(parsed.extern_syms);
            let mut local_group_map: FxHashMap<u32, u32> = FxHashMap::default();
            for item in parsed.items {
                let child_group = cur_group.or_else(|| {
                    item.script_group.map(|sg| {
                        *local_group_map.entry(sg).or_insert_with(|| {
                            let g = *next_group_id;
                            *next_group_id += 1;
                            g
                        })
                    })
                });
                let child = MappedInput::from_file(&item.path)?;
                visit_one(
                    child,
                    item.as_needed,
                    whole_archive,
                    child_group,
                    depth + 1,
                    next_group_id,
                    search_dirs,
                    sysroot,
                    allow_shared,
                    flat,
                    extern_syms,
                )?;
            }
        } else {
            flat.push((inp, eff_as_needed, whole_archive, cur_group));
        }
        Ok(())
    }

    for (idx, spec) in specs.iter().enumerate() {
        let eff_as_needed = spec.as_needed.unwrap_or(opts.default_as_needed);
        let cur_group = opts.input_groups.get(idx).copied().flatten();
        visit_one(
            spec.input.clone(),
            eff_as_needed,
            spec.whole_archive,
            cur_group,
            0,
            &mut next_group_id,
            &mut cur_search_dirs,
            opts.sysroot.as_deref(),
            opts.allow_shared,
            &mut flat,
            &mut extern_syms,
        )?;
    }

    Ok((flat, extern_syms))
}

pub fn ingest_input_specs(
    specs: &[InputSpec],
    opts: &IngestOptions,
) -> Result<ColumnarStore, LinkError> {
    if specs.is_empty() {
        return Err(LinkError::NoInputs);
    }

    let (expanded_inputs, extern_syms) = expand_inputs_with_scripts(specs, opts)?;
    if expanded_inputs.is_empty() {
        return Err(LinkError::NoInputs);
    }

    let mut objs = InputObjTable::default();
    let mut direct_jobs: Vec<(u32, String, Arc<MappedBytes>, Option<Range<usize>>)> = Vec::new();
    let mut archive_names: Vec<String> = Vec::new();
    let mut archive_stages: Vec<Option<u32>> = Vec::new();
    let mut archive_members: Vec<ArchiveMemberSlot> = Vec::new();
    let mut archive_lookup: FxHashMap<(u32, u32), usize> = FxHashMap::default();
    let mut lazy_archive_syms: Vec<LazyArchiveCandidate> = Vec::new();
    let mut dso_jobs: Vec<(u32, u32, String, bool, Arc<MappedBytes>)> = Vec::new();
    let mut dso_stages: Vec<u32> = Vec::new();
    let mut next_archive_id: u32 = 0;
    let mut next_dso_id: u32 = 0;
    let mut cur_stage: u32 = 0;
    let mut prev_group: Option<u32> = None;

    // 1. Deterministically assign global `cli_order`, `stage`, `obj_id`, and `dso_id`s in link-line order.
    for (cli_idx, (input, eff_as_needed, whole_archive, group_id)) in
        expanded_inputs.into_iter().enumerate()
    {
        if cli_idx > 0 && !(group_id.is_some() && group_id == prev_group) {
            cur_stage += 1;
        }
        prev_group = group_id;
        let stage = cur_stage;
        let cli_order = cli_idx as u32;
        let input_slice: &[u8] = input.bytes.as_slice();
        if input_slice.starts_with(GNU_AR_MAGIC) {
            let archive_id = next_archive_id;
            next_archive_id += 1;
            archive_names.push(input.name.clone());
            archive_stages.push((!whole_archive).then_some(stage));
            let parsed_ar = parse_gnu_archive(&input.name, archive_id, input_slice)?;

            if whole_archive {
                // `--whole-archive`: eagerly include and parse ALL archive object members in parallel,
                // while retaining `archive_ref` so `--exclude-libs` still identifies their origin `.a`!
                for (m_idx, mem) in parsed_ar.members.into_iter().enumerate() {
                    let member_id = m_idx as u32;
                    let obj_id = objs.len() as u32;
                    let display_name = format!("{}({})", input.name, mem.name);
                    objs.name.push(display_name.clone());
                    objs.arch.push(None);
                    objs.sec_range.push((0, 0));
                    objs.sym_range.push((0, 0));
                    objs.active.push(true);
                    objs.eager.push(true);
                    objs.stage.push(stage);
                    objs.parsed.push(false);
                    objs.archive_ref.push(Some((archive_id, member_id)));
                    direct_jobs.push((
                        obj_id,
                        display_name,
                        Arc::clone(&input.bytes),
                        Some(mem.byte_range),
                    ));
                }
            } else {
                let mut offset_to_member: FxHashMap<u64, (u32, u32)> = FxHashMap::default();
                let first_slot_idx = archive_members.len();

                for (m_idx, mem) in parsed_ar.members.into_iter().enumerate() {
                    let member_id = m_idx as u32;
                    let obj_id = objs.len() as u32;
                    let display_name = format!("{}({})", input.name, mem.name);
                    objs.name.push(display_name.clone());
                    objs.arch.push(None);
                    objs.sec_range.push((0, 0));
                    objs.sym_range.push((0, 0));
                    objs.active.push(false);
                    objs.eager.push(false);
                    objs.stage.push(stage);
                    objs.parsed.push(false);
                    objs.archive_ref.push(Some((archive_id, member_id)));

                    offset_to_member.insert(mem.header_offset, (member_id, obj_id));
                    let slot_idx = archive_members.len();
                    archive_lookup.insert((archive_id, member_id), slot_idx);
                    archive_members.push(ArchiveMemberSlot {
                        obj_id,
                        archive_id,
                        member_id,
                        display_name,
                        backing: Arc::clone(&input.bytes),
                        byte_range: mem.byte_range,
                    });
                }

                if parsed_ar.has_symtab {
                    for (sym_name, hdr_off) in parsed_ar.sym_entries {
                        if let Some(&(member_id, obj_id)) = offset_to_member.get(&hdr_off) {
                            for name in lazy_candidate_names(&sym_name) {
                                lazy_archive_syms.push(LazyArchiveCandidate {
                                    name_hash_128: hash128_bytes(name.as_bytes()),
                                    name,
                                    archive_id,
                                    member_id,
                                    obj_id,
                                    cli_order,
                                });
                            }
                        }
                    }
                } else {
                    // Compatible with `gpucc --emit-archive`: scan ELF `.symtab` across archive members in parallel!
                    let slice = &archive_members[first_slot_idx..];
                    let scanned = scan_archive_syms_parallel(slice, cli_order)?;
                    lazy_archive_syms.extend(scanned);
                }
            }
        } else if input_slice.len() >= ELF64_EHDR_SIZE
            && input_slice.starts_with(&ELFMAG)
            && read_u16_le(input_slice, 16).unwrap_or(0) == ET_DYN
        {
            if !opts.allow_shared {
                return Err(LinkError::Parse(format!(
                    "{}: shared library ET_DYN input not permitted under -static",
                    input.name
                )));
            }
            let dso_id = next_dso_id;
            next_dso_id += 1;
            dso_stages.push(stage);
            dso_jobs.push((
                dso_id,
                cli_order,
                input.name.clone(),
                eff_as_needed,
                Arc::clone(&input.bytes),
            ));
        } else {
            let obj_id = objs.len() as u32;
            objs.name.push(input.name.clone());
            objs.arch.push(None);
            objs.sec_range.push((0, 0));
            objs.sym_range.push((0, 0));
            objs.active.push(true);
            objs.eager.push(true);
            objs.stage.push(stage);
            objs.parsed.push(false);
            objs.archive_ref.push(None);
            direct_jobs.push((obj_id, input.name.clone(), Arc::clone(&input.bytes), None));
        }
    }

    let mut store = ColumnarStore {
        arch: None,
        objs,
        secs: InputSectionTable::default(),
        syms: InputSymbolTable::default(),
        relocs: InputRelocTable::default(),
        comdat_groups: Vec::new(),
        archive_names,
        archive_stages,
        archive_members,
        archive_lookup,
        lazy_archive_syms,
        shared_libs: Vec::new(),
        dso_stages,
        shared_syms: Vec::new(),
        dso_sym_names: FxHashSet::default(),
        extern_syms,
        init_fini_syms: Vec::new(),
        sym_versions: FxHashMap::default(),
    };

    // 2. Parse all direct `.o` objects (and `--whole-archive` members) in parallel across worker threads.
    let direct_slices: Vec<(u32, String, &[u8])> = direct_jobs
        .iter()
        .map(|(oid, nm, b, range)| {
            let slice = match range {
                Some(r) => &b.as_slice()[r.clone()],
                None => b.as_slice(),
            };
            (*oid, nm.clone(), slice)
        })
        .collect();
    let parsed_direct = parse_objects_parallel(&direct_slices)?;
    store.append_parsed_objects(parsed_direct)?;

    // 3. Parse all `ET_DYN` `.so` shared libraries in parallel from zero-copy `MappedBytes`.
    let parsed_dsos = parse_dsos_parallel(&dso_jobs)?;
    for dso in parsed_dsos {
        if let Some(expected) = store.arch {
            if dso.arch != expected {
                return Err(LinkError::ArchMismatch {
                    expected,
                    found: dso.arch,
                    object: dso.path_name,
                });
            }
        } else {
            store.arch = Some(dso.arch);
        }
        store.shared_libs.push(SharedLibRecord {
            dso_id: dso.dso_id,
            cli_order: dso.cli_order,
            path_name: dso.path_name,
            soname: dso.soname,
            arch: dso.arch,
            as_needed: dso.as_needed,
            version_names: dso.version_names,
            needed: dso.needed,
            strong_undefined_syms: dso.strong_undefined_syms,
        });
        for undef in dso.undefined_syms {
            store.dso_sym_names.insert(undef);
        }
        for exp in dso.exports {
            if !exp.is_qualified {
                store.dso_sym_names.insert(exp.name.clone());
            }
            store.shared_syms.push(SharedSymCandidate {
                name: exp.name,
                name_hash_128: exp.name_hash_128,
                dso_id: dso.dso_id,
                cli_order: dso.cli_order,
                st_bind: exp.st_bind,
                st_type: exp.st_type,
                st_size: exp.st_size,
                st_value: exp.st_value,
                sec_align: exp.sec_align,
                ver_idx: exp.ver_idx,
                is_qualified: exp.is_qualified,
            });
        }
    }

    Ok(store)
}

fn parse_dsos_parallel(
    jobs: &[(u32, u32, String, bool, Arc<MappedBytes>)],
) -> Result<Vec<crate::dynlink::ParsedSharedObject>, LinkError> {
    if jobs.is_empty() {
        return Ok(Vec::new());
    }
    let mut out: Vec<crate::dynlink::ParsedSharedObject> = jobs
        .par_iter()
        .map(|(dso_id, cli_order, name, as_needed, bytes)| {
            parse_elf64_shared_object(*dso_id, *cli_order, name, *as_needed, bytes.as_slice())
        })
        .collect::<Result<Vec<_>, _>>()?;
    out.sort_unstable_by_key(|d| d.dso_id);
    Ok(out)
}

impl ColumnarStore {
    /// Parse and activate a batch of demanded `(archive_id, member_id)` archive members in parallel.
    pub fn activate_archive_members(
        &mut self,
        demanded: &[(u32, u32)],
    ) -> Result<usize, LinkError> {
        let mut to_parse_indices: Vec<usize> = Vec::new();
        for &key in demanded {
            if let Some(&slot_idx) = self.archive_lookup.get(&key) {
                let obj_id = self.archive_members[slot_idx].obj_id as usize;
                if !self.objs.active[obj_id] {
                    self.objs.active[obj_id] = true;
                    if !self.objs.parsed[obj_id] {
                        to_parse_indices.push(slot_idx);
                    }
                }
            }
        }
        to_parse_indices.sort_unstable_by_key(|&idx| self.archive_members[idx].obj_id);
        to_parse_indices.dedup();

        if to_parse_indices.is_empty() {
            return Ok(0);
        }

        let jobs: Vec<(u32, String, &[u8])> = to_parse_indices
            .iter()
            .map(|&idx| {
                let slot = &self.archive_members[idx];
                (slot.obj_id, slot.display_name.clone(), slot.bytes())
            })
            .collect();

        let count = jobs.len();
        let parsed = parse_objects_parallel(&jobs)?;
        self.append_parsed_objects(parsed)?;
        Ok(count)
    }

    fn append_parsed_objects(&mut self, mut parsed_objs: Vec<ParsedObject>) -> Result<(), LinkError> {
        // Sort by deterministic `obj_id` so SoA row IDs are completely invariant to thread scheduling.
        parsed_objs.sort_unstable_by_key(|o| o.obj_id);

        for obj in parsed_objs {
            if let Some(expected) = self.arch {
                if obj.arch != expected {
                    return Err(LinkError::ArchMismatch {
                        expected,
                        found: obj.arch,
                        object: obj.name,
                    });
                }
            } else {
                self.arch = Some(obj.arch);
            }

            let obj_idx = obj.obj_id as usize;
            let sec_base = self.secs.len() as u32;
            let sym_base = self.syms.len() as u32;

            for sec in obj.sections {
                let global_sec_id = self.secs.len() as u32;
                let rel_start = self.relocs.len() as u32;
                for rel in sec.relocs {
                    self.relocs.sec_id.push(global_sec_id);
                    self.relocs.r_offset.push(rel.r_offset);
                    self.relocs.r_type.push(rel.r_type);
                    self.relocs.sym_id.push(sym_base + rel.local_sym_idx);
                    self.relocs.r_addend.push(rel.r_addend);
                }
                let rel_end = self.relocs.len() as u32;

                self.secs.obj_id.push(obj.obj_id);
                self.secs.orig_shndx.push(sec.orig_shndx);
                self.secs.name.push(sec.name);
                self.secs.sh_type.push(sec.sh_type);
                self.secs.sh_flags.push(sec.sh_flags);
                self.secs.sh_size.push(sec.sh_size);
                self.secs.sh_addralign.push(sec.sh_addralign);
                self.secs.sh_entsize.push(sec.sh_entsize);
                self.secs.data.push(sec.data);
                self.secs.reloc_range.push((rel_start, rel_end));
                self.secs.discarded.push(false);
            }
            let sec_end = self.secs.len() as u32;

            for sym in obj.symbols {
                if let Some(version) = sym.version {
                    self.sym_versions.insert(self.syms.len() as u32, version);
                }
                self.syms.obj_id.push(obj.obj_id);
                self.syms.orig_sym_idx.push(sym.orig_sym_idx);
                self.syms.name.push(sym.name);
                self.syms.name_hash_128.push(sym.name_hash_128);
                self.syms.st_bind.push(sym.st_bind);
                self.syms.st_type.push(sym.st_type);
                self.syms.st_other.push(sym.st_other);
                self.syms.st_shndx.push(sym.st_shndx);
                self.syms
                    .sec_id
                    .push(sym.local_sec_idx.map(|ls| sec_base + ls));
                self.syms.st_value.push(sym.st_value);
                self.syms.st_size.push(sym.st_size);
            }
            let sym_end = self.syms.len() as u32;

            for cg in obj.comdats {
                self.comdat_groups.push(ComdatGroup {
                    obj_id: obj.obj_id,
                    group_orig_shndx: cg.group_orig_shndx,
                    signature: cg.signature,
                    member_sec_ids: cg
                        .member_local_secs
                        .into_iter()
                        .map(|ls| sec_base + ls)
                        .collect(),
                });
            }

            self.objs.arch[obj_idx] = Some(obj.arch);
            self.objs.sec_range[obj_idx] = (sec_base, sec_end);
            self.objs.sym_range[obj_idx] = (sym_base, sym_end);
            self.objs.parsed[obj_idx] = true;
        }

        Ok(())
    }
}

// ============================================================
// GNU `.a` Archive Parser (`!<arch>\n`, `/`, `/SYM64/`, `//`)
// ============================================================
struct RawArchiveMember {
    header_offset: u64,
    name: String,
    byte_range: Range<usize>,
}

struct ParsedArchive {
    has_symtab: bool,
    sym_entries: Vec<(String, u64)>,
    members: Vec<RawArchiveMember>,
}

fn parse_gnu_archive(
    archive_name: &str,
    _archive_id: u32,
    buf: &[u8],
) -> Result<ParsedArchive, LinkError> {
    if !buf.starts_with(GNU_AR_MAGIC) {
        return Err(LinkError::Parse(format!(
            "{archive_name}: invalid GNU ar magic"
        )));
    }

    let mut pos = 8usize;
    let mut ext_strtab: &[u8] = &[];
    let mut has_symtab = false;
    let mut sym_entries = Vec::new();
    let mut members = Vec::new();

    while pos < buf.len() {
        if pos & 1 == 1 {
            pos += 1;
            if pos >= buf.len() {
                break;
            }
        }
        // Tolerate trailing newline padding at EOF
        if buf[pos..].iter().all(|&b| b == b'\n' || b == 0) {
            break;
        }
        if pos + 60 > buf.len() {
            return Err(LinkError::Parse(format!(
                "{archive_name}: truncated 60-byte ar member header at 0x{pos:x}"
            )));
        }

        let header_offset = pos as u64;
        let hdr = &buf[pos..pos + 60];
        if &hdr[58..60] != b"`\n" {
            return Err(LinkError::Parse(format!(
                "{archive_name}: invalid ar header terminator at 0x{pos:x}"
            )));
        }

        let raw_name = std::str::from_utf8(&hdr[0..16])
            .map_err(|_| LinkError::Parse(format!("{archive_name}: non-UTF8 ar member name")))?
            .trim_end_matches(' ');
        let size_str = std::str::from_utf8(&hdr[48..58])
            .map_err(|_| LinkError::Parse(format!("{archive_name}: non-UTF8 ar member size")))?
            .trim();
        let size: usize = size_str.parse().map_err(|_| {
            LinkError::Parse(format!(
                "{archive_name}: invalid ar member size '{size_str}' at 0x{pos:x}"
            ))
        })?;

        let data_start = pos + 60;
        let data_end = data_start.checked_add(size).ok_or_else(|| {
            LinkError::Parse(format!("{archive_name}: ar member size overflow"))
        })?;
        if data_end > buf.len() {
            return Err(LinkError::Parse(format!(
                "{archive_name}: ar member at 0x{pos:x} extends past EOF"
            )));
        }
        let body = &buf[data_start..data_end];
        pos = data_end;

        if raw_name == "/" {
            has_symtab = true;
            parse_gnu_symtab_32(archive_name, body, &mut sym_entries)?;
        } else if raw_name == "/SYM64/" {
            has_symtab = true;
            parse_gnu_symtab_64(archive_name, body, &mut sym_entries)?;
        } else if raw_name == "//" {
            // Extended filename string table; Note: `gpucc --emit-archive` can emit multiple `//`
            // blocks across appended compilation waves, so updating `ext_strtab` handles both!
            ext_strtab = body;
        } else if let Some(bsd_len_str) = raw_name.strip_prefix("#1/") {
            let name_len: usize = bsd_len_str.parse().map_err(|_| {
                LinkError::Parse(format!("{archive_name}: invalid BSD #1/ length"))
            })?;
            if name_len > body.len() {
                return Err(LinkError::Parse(format!(
                    "{archive_name}: BSD extended name exceeds member size"
                )));
            }
            let mname = std::str::from_utf8(&body[..name_len])
                .unwrap_or("<member>")
                .trim_end_matches('\0')
                .to_string();
            let payload = &body[name_len..];
            if payload.starts_with(&ELFMAG) {
                members.push(RawArchiveMember {
                    header_offset,
                    name: mname,
                    byte_range: (data_start + name_len)..data_end,
                });
            }
        } else {
            let resolved_name = if let Some(off_str) = raw_name.strip_prefix('/') {
                let off: usize = off_str.parse().map_err(|_| {
                    LinkError::Parse(format!(
                        "{archive_name}: invalid extended name offset '/{off_str}'"
                    ))
                })?;
                resolve_gnu_ext_name(ext_strtab, off)?
            } else {
                raw_name.trim_end_matches('/').to_string()
            };

            if body.starts_with(&ELFMAG) {
                members.push(RawArchiveMember {
                    header_offset,
                    name: resolved_name,
                    byte_range: data_start..data_end,
                });
            }
        }
    }

    Ok(ParsedArchive {
        has_symtab,
        sym_entries,
        members,
    })
}

fn resolve_gnu_ext_name(ext_strtab: &[u8], off: usize) -> Result<String, LinkError> {
    if off >= ext_strtab.len() {
        return Err(LinkError::Parse(format!(
            "extended ar filename offset {off} out of range ({})",
            ext_strtab.len()
        )));
    }
    let tail = &ext_strtab[off..];
    let end = tail
        .iter()
        .position(|&b| b == b'\n' || b == 0)
        .unwrap_or(tail.len());
    let s = std::str::from_utf8(&tail[..end])
        .map_err(|e| LinkError::Parse(format!("invalid UTF-8 in ar // table: {e}")))?;
    Ok(s.trim_end_matches('\r').trim_end_matches('/').to_string())
}

fn parse_gnu_symtab_32(
    archive_name: &str,
    body: &[u8],
    out: &mut Vec<(String, u64)>,
) -> Result<(), LinkError> {
    if body.is_empty() {
        return Ok(());
    }
    if body.len() < 4 {
        return Err(LinkError::Parse(format!(
            "{archive_name}: truncated GNU ar `/` symbol table header"
        )));
    }
    let count = read_u32_be(body, 0)? as usize;
    let offsets_end = 4usize
        .checked_add(count.checked_mul(4).ok_or_else(|| {
            LinkError::Parse(format!("{archive_name}: ar symtab count overflow"))
        })?)
        .ok_or_else(|| LinkError::Parse(format!("{archive_name}: ar symtab size overflow")))?;
    if offsets_end > body.len() {
        return Err(LinkError::Parse(format!(
            "{archive_name}: truncated GNU ar `/` symbol table"
        )));
    }
    let mut str_pos = offsets_end;
    for i in 0..count {
        let member_off = read_u32_be(body, 4 + i * 4)? as u64;
        let sym_name = read_cstr(body, str_pos)?.to_string();
        if body.get(str_pos + sym_name.len()) != Some(&0) {
            return Err(LinkError::Parse(format!(
                "{archive_name}: unterminated symbol name in GNU ar `/` symbol table"
            )));
        }
        str_pos += sym_name.len() + 1;
        out.push((sym_name, member_off));
    }
    Ok(())
}

fn parse_gnu_symtab_64(
    archive_name: &str,
    body: &[u8],
    out: &mut Vec<(String, u64)>,
) -> Result<(), LinkError> {
    if body.is_empty() {
        return Ok(());
    }
    if body.len() < 8 {
        return Err(LinkError::Parse(format!(
            "{archive_name}: truncated GNU ar `/SYM64/` symbol table header"
        )));
    }
    let count = read_u64_be(body, 0)? as usize;
    let offsets_end = 8usize
        .checked_add(count.checked_mul(8).ok_or_else(|| {
            LinkError::Parse(format!("{archive_name}: ar SYM64 count overflow"))
        })?)
        .ok_or_else(|| LinkError::Parse(format!("{archive_name}: ar SYM64 size overflow")))?;
    if offsets_end > body.len() {
        return Err(LinkError::Parse(format!(
            "{archive_name}: truncated GNU ar `/SYM64/` symbol table"
        )));
    }
    let mut str_pos = offsets_end;
    for i in 0..count {
        let member_off = read_u64_be(body, 8 + i * 8)?;
        let sym_name = read_cstr(body, str_pos)?.to_string();
        if body.get(str_pos + sym_name.len()) != Some(&0) {
            return Err(LinkError::Parse(format!(
                "{archive_name}: unterminated symbol name in GNU ar `/SYM64/` symbol table"
            )));
        }
        str_pos += sym_name.len() + 1;
        out.push((sym_name, member_off));
    }
    Ok(())
}

fn scan_archive_syms_parallel(
    slots: &[ArchiveMemberSlot],
    cli_order: u32,
) -> Result<Vec<LazyArchiveCandidate>, LinkError> {
    if slots.is_empty() {
        return Ok(Vec::new());
    }
    let per_member: Vec<Vec<LazyArchiveCandidate>> = slots
        .par_iter()
        .map(|member| {
            let mut local = Vec::new();
            scan_one_member_defined_syms(member, cli_order, &mut local)?;
            Ok(local)
        })
        .collect::<Result<Vec<_>, LinkError>>()?;
    Ok(per_member.into_iter().flatten().collect())
}

fn scan_one_member_defined_syms(
    slot: &ArchiveMemberSlot,
    cli_order: u32,
    out: &mut Vec<LazyArchiveCandidate>,
) -> Result<(), LinkError> {
    let buf = slot.bytes();
    let ehdr = Elf64Ehdr::parse(buf)
        .map_err(|e| LinkError::Parse(format!("{}: {e}", slot.display_name)))?;
    if !ehdr.is_little_endian() {
        return Err(LinkError::Parse(format!(
            "{}: expected 64-bit little-endian ELF64",
            slot.display_name
        )));
    }
    let raw_shdrs = ehdr
        .section_headers(LittleEndian, buf)
        .map_err(|e| LinkError::Parse(format!("{}: {e}", slot.display_name)))?;
    if raw_shdrs.is_empty() {
        return Err(LinkError::Parse(format!(
            "{}: missing section header table",
            slot.display_name
        )));
    }
    let sections = SectionTable::<Elf64Ehdr>::new(raw_shdrs, StringTable::default());
    let symtab = sections
        .symbols(LittleEndian, buf, SHT_SYMTAB)
        .map_err(|e| LinkError::Parse(format!("{}: {e}", slot.display_name)))?;
    if symtab.is_empty() {
        return Ok(());
    }
    if symtab.string_section().0 != 0 {
        let str_sh = sections
            .section(symtab.string_section())
            .map_err(|e| LinkError::Parse(format!("{}: {e}", slot.display_name)))?;
        let _ = str_sh
            .data(LittleEndian, buf)
            .map_err(|e| LinkError::Parse(format!("{}: .strtab: {e}", slot.display_name)))?;
    }
    let sh_info = sections
        .section(symtab.section())
        .map(|s| s.sh_info(LittleEndian) as usize)
        .unwrap_or(0);
    let strings = symtab.strings();
    for sym in symtab.symbols().iter().skip(sh_info) {
        let st_bind = sym.st_bind();
        if (st_bind == STB_GLOBAL || st_bind == STB_WEAK) && sym.st_shndx(LittleEndian) != SHN_UNDEF
        {
            let raw_name = if sym.st_name(LittleEndian) == 0 {
                ""
            } else {
                std::str::from_utf8(
                    sym.name(LittleEndian, strings)
                        .map_err(|e| LinkError::Parse(format!("{}: {e}", slot.display_name)))?,
                )
                .map_err(|e| LinkError::Parse(format!("{}: {e}", slot.display_name)))?
            };
            for name in lazy_candidate_names(raw_name) {
                out.push(LazyArchiveCandidate {
                    name_hash_128: hash128_bytes(name.as_bytes()),
                    name,
                    archive_id: slot.archive_id,
                    member_id: slot.member_id,
                    obj_id: slot.obj_id,
                    cli_order,
                });
            }
        }
    }
    Ok(())
}

/// The names under which a defined archive-member symbol can be demanded: itself, except
/// that a default-version definition `foo@@VER` answers references to `foo` and `foo@VER`.
fn lazy_candidate_names(raw_name: &str) -> Vec<String> {
    match split_versioned_name(raw_name) {
        _ if raw_name.is_empty() => Vec::new(),
        Some((base, version, true)) => vec![base.to_string(), format!("{base}@{version}")],
        _ => vec![raw_name.to_string()],
    }
}

// ============================================================
// Parallel ELF64 Relocatable `.o` Parser
// ============================================================
fn parse_objects_parallel(jobs: &[(u32, String, &[u8])]) -> Result<Vec<ParsedObject>, LinkError> {
    jobs.par_iter()
        .map(|(obj_id, name, bytes)| parse_elf64_relocatable(*obj_id, name, bytes))
        .collect()
}

fn parse_elf64_relocatable(
    obj_id: u32,
    obj_name: &str,
    buf: &[u8],
) -> Result<ParsedObject, LinkError> {
    let ehdr = Elf64Ehdr::parse(buf).map_err(|e| LinkError::Parse(format!("{obj_name}: {e}")))?;
    if !ehdr.is_little_endian() {
        return Err(LinkError::Parse(format!(
            "{obj_name}: expected 64-bit little-endian ELF64"
        )));
    }
    let e_type = ehdr.e_type(LittleEndian);
    if e_type != ET_REL {
        return Err(LinkError::Parse(format!(
            "{obj_name}: expected ET_REL (1), found e_type={e_type}"
        )));
    }
    let e_machine = ehdr.e_machine(LittleEndian);
    let arch = Arch::from_e_machine(e_machine).ok_or_else(|| {
        LinkError::Parse(format!(
            "{obj_name}: unsupported e_machine={e_machine} (expected EM_X86_64 or EM_AARCH64)"
        ))
    })?;

    let raw_shdrs = ehdr
        .section_headers(LittleEndian, buf)
        .map_err(|e| LinkError::Parse(format!("{obj_name}: {e}")))?;
    if raw_shdrs.is_empty() {
        return Err(LinkError::Parse(format!(
            "{obj_name}: missing section header table"
        )));
    }
    let has_shstrtab = ehdr.e_shstrndx(LittleEndian) != 0;
    let shstrtab = if !has_shstrtab {
        StringTable::default()
    } else {
        let shstr_idx = ehdr
            .section_strings_index(LittleEndian, buf)
            .map_err(|e| LinkError::Parse(format!("{obj_name}: {e}")))?;
        let shstr_sh = raw_shdrs.get(shstr_idx.0).ok_or_else(|| {
            LinkError::Parse(format!("{obj_name}: invalid e_shstrndx {}", shstr_idx.0))
        })?;
        let _ = shstr_sh
            .data(LittleEndian, buf)
            .map_err(|e| LinkError::Parse(format!("{obj_name}: .shstrtab: {e}")))?;
        ehdr.section_strings(LittleEndian, buf, raw_shdrs)
            .map_err(|e| LinkError::Parse(format!("{obj_name}: {e}")))?
    };
    let sections_tab = SectionTable::<Elf64Ehdr>::new(raw_shdrs, shstrtab);

    let mut shndx_to_local: Vec<Option<u32>> = vec![None; raw_shdrs.len()];
    let mut sections: Vec<LocalSection> = Vec::new();

    for (i, sh) in raw_shdrs.iter().enumerate() {
        let sh_type = sh.sh_type(LittleEndian);
        match sh_type {
            SHT_NULL | SHT_SYMTAB | SHT_SYMTAB_SHNDX | SHT_STRTAB | SHT_RELA | SHT_REL
            | SHT_GROUP => {}
            _ => {
                let sec_name = if !has_shstrtab && sh.sh_name(LittleEndian) == 0 {
                    String::new()
                } else {
                    std::str::from_utf8(
                        sections_tab
                            .section_name(LittleEndian, sh)
                            .map_err(|e| LinkError::Parse(format!("{obj_name}: {e}")))?,
                    )
                    .map_err(|e| LinkError::Parse(format!("{obj_name}: {e}")))?
                    .to_string()
                };
                let sh_size = sh.sh_size(LittleEndian);
                let data = if sh_type == SHT_NOBITS || sh_size == 0 {
                    Vec::new()
                } else {
                    sh.data(LittleEndian, buf)
                        .map_err(|e| {
                            LinkError::Parse(format!("{obj_name}: section '{sec_name}': {e}"))
                        })?
                        .to_vec()
                };
                let local_idx = sections.len() as u32;
                shndx_to_local[i] = Some(local_idx);
                sections.push(LocalSection {
                    orig_shndx: i as u32,
                    name: sec_name,
                    sh_type,
                    sh_flags: sh.sh_flags(LittleEndian),
                    sh_size,
                    sh_addralign: normalize_pow2_align(sh.sh_addralign(LittleEndian)),
                    sh_entsize: sh.sh_entsize(LittleEndian),
                    data,
                    relocs: Vec::new(),
                });
            }
        }
    }

    let symtab = sections_tab
        .symbols(LittleEndian, buf, SHT_SYMTAB)
        .map_err(|e| LinkError::Parse(format!("{obj_name}: {e}")))?;
    if symtab.string_section().0 != 0 {
        let str_sh = sections_tab
            .section(symtab.string_section())
            .map_err(|e| LinkError::Parse(format!("{obj_name}: {e}")))?;
        let _ = str_sh
            .data(LittleEndian, buf)
            .map_err(|e| LinkError::Parse(format!("{obj_name}: .strtab: {e}")))?;
    }
    let mut symbols: Vec<LocalSymbol> = Vec::with_capacity(symtab.len());
    let sym_strings = symtab.strings();
    for (sym_idx, sym) in symtab.enumerate() {
        let st_bind = sym.st_bind();
        let st_type = sym.st_type();
        let st_other = sym.st_other();
        let st_shndx = sym.st_shndx(LittleEndian);
        let st_value = sym.st_value(LittleEndian);
        let st_size = sym.st_size(LittleEndian);

        let resolved_shndx = if st_shndx == SHN_XINDEX {
            let x = symtab.shndx(LittleEndian, sym_idx).ok_or_else(|| {
                LinkError::Parse(format!(
                    "{obj_name}: symbol {} uses SHN_XINDEX without SHT_SYMTAB_SHNDX entry",
                    sym_idx.0
                ))
            })? as usize;
            if x >= raw_shdrs.len() {
                return Err(LinkError::Parse(format!(
                    "{obj_name}: symbol {} extended section index {x} out of bounds ({})",
                    sym_idx.0,
                    raw_shdrs.len()
                )));
            }
            Some(x)
        } else if st_shndx != SHN_UNDEF && st_shndx < SHN_LORESERVE {
            let idx = st_shndx as usize;
            if idx >= raw_shdrs.len() {
                return Err(LinkError::Parse(format!(
                    "{obj_name}: symbol {} section index {idx} out of bounds ({})",
                    sym_idx.0,
                    raw_shdrs.len()
                )));
            }
            Some(idx)
        } else {
            None
        };
        let local_sec_idx = resolved_shndx.and_then(|idx| shndx_to_local.get(idx).copied().flatten());

        let raw_sym_name = if sym.st_name(LittleEndian) == 0 {
            ""
        } else {
            std::str::from_utf8(
                sym.name(LittleEndian, sym_strings)
                    .map_err(|e| LinkError::Parse(format!("{obj_name}: {e}")))?,
            )
            .map_err(|e| LinkError::Parse(format!("{obj_name}: {e}")))?
        };
        let mut version: Option<ObjSymVersion> = None;
        let name = if raw_sym_name.is_empty() && st_type == STT_SECTION {
            if let Some(ls) = local_sec_idx {
                sections[ls as usize].name.clone()
            } else {
                String::new()
            }
        } else if st_bind != STB_LOCAL
            && let Some((base, ver, is_default)) = split_versioned_name(raw_sym_name)
        {
            if st_shndx != SHN_UNDEF {
                version = Some(ObjSymVersion {
                    version: ver.to_string(),
                    is_default,
                });
            }
            if is_default && st_shndx != SHN_UNDEF {
                base.to_string()
            } else {
                format!("{base}@{ver}")
            }
        } else {
            raw_sym_name.to_string()
        };

        let name_hash_128 = if name.is_empty() || st_bind == STB_LOCAL {
            0
        } else {
            hash128_bytes(name.as_bytes())
        };

        symbols.push(LocalSymbol {
            orig_sym_idx: sym_idx.0 as u32,
            name,
            name_hash_128,
            st_bind,
            st_type,
            st_other,
            st_shndx,
            local_sec_idx,
            st_value,
            st_size,
            version,
        });
    }

    for (i, sh) in raw_shdrs.iter().enumerate() {
        let sh_type = sh.sh_type(LittleEndian);
        if sh_type == SHT_REL {
            let rname = sections_tab
                .section_name(LittleEndian, sh)
                .ok()
                .and_then(|b| std::str::from_utf8(b).ok())
                .unwrap_or("<rel>");
            return Err(LinkError::Parse(format!(
                "{obj_name}: SHT_REL '{rname}' unsupported on ELF64 (expected SHT_RELA)"
            )));
        }
        if sh_type != SHT_RELA {
            continue;
        }
        let relas: &[Elf64Rela] = sh.data_as_array(LittleEndian, buf).map_err(|e| {
            LinkError::Parse(format!("{obj_name}: SHT_RELA section {i}: {e}"))
        })?;
        let target_shndx = sh.sh_info(LittleEndian) as usize;
        let target_slot = shndx_to_local.get(target_shndx).ok_or_else(|| {
            LinkError::Parse(format!(
                "{obj_name}: SHT_RELA section {i} sh_info {target_shndx} out of bounds ({})",
                raw_shdrs.len()
            ))
        })?;
        let Some(local_sec) = *target_slot else {
            continue;
        };
        let dst_relocs = &mut sections[local_sec as usize].relocs;
        dst_relocs.reserve(relas.len());
        for rela in relas {
            let r_info = rela.r_info.get(LittleEndian);
            let local_sym_idx = (r_info >> 32) as u32;
            let r_type = (r_info & 0xffff_ffff) as u32;
            if (local_sym_idx as usize) >= symbols.len() {
                return Err(LinkError::Parse(format!(
                    "{obj_name}: relocation in section '{}' references out-of-bounds symbol {}",
                    sections[local_sec as usize].name, local_sym_idx
                )));
            }
            dst_relocs.push(LocalReloc {
                r_offset: rela.r_offset.get(LittleEndian),
                r_type,
                local_sym_idx,
                r_addend: rela.r_addend.get(LittleEndian),
            });
        }
    }

    let mut comdats: Vec<LocalComdat> = Vec::new();
    for (i, sh) in raw_shdrs.iter().enumerate() {
        if sh.sh_type(LittleEndian) != SHT_GROUP || sh.sh_size(LittleEndian) < 4 {
            continue;
        }
        let words: &[U32<LittleEndian>] = sh
            .data_as_array(LittleEndian, buf)
            .map_err(|e| LinkError::Parse(format!("{obj_name}: SHT_GROUP: {e}")))?;
        if words.is_empty() || (words[0].get(LittleEndian) & GRP_COMDAT) == 0 {
            continue;
        }
        let sig_sym_idx = sh.sh_info(LittleEndian) as usize;
        let signature = symbols
            .get(sig_sym_idx)
            .map(|s| s.name.clone())
            .unwrap_or_default();
        if signature.is_empty() {
            continue;
        }
        let member_local_secs: Vec<u32> = words[1..]
            .iter()
            .filter_map(|w| shndx_to_local.get(w.get(LittleEndian) as usize).copied().flatten())
            .collect();
        comdats.push(LocalComdat {
            group_orig_shndx: i as u32,
            signature,
            member_local_secs,
        });
    }

    Ok(ParsedObject {
        obj_id,
        name: obj_name.to_string(),
        arch,
        sections,
        symbols,
        comdats,
    })
}

pub fn worker_count(n_items: usize) -> usize {
    if n_items <= 1 {
        return 1;
    }
    rayon::current_num_threads().min(n_items).clamp(1, 16)
}
