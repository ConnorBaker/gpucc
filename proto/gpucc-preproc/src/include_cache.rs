//! GCC/Clang-Compatible 5-Tier Include Resolver, `#include_next`, & Thread-Safe 128-Bit
//! Content-Hashed `HeaderCache` (`include_cache.rs`).
//!
//! Features:
//! - **Exact GCC/Clang Search Order**:
//!   - `#include "file"`: current file's parent dir -> `-iquote` -> `-I` -> `-isystem` -> builtin -> `-idirafter`.
//!   - `#include <file>`: `-I` -> `-isystem` -> builtin -> `-idirafter`.
//!   - `#include_next <file>` / `#include_next "file"`: resumes search strictly after the search
//!     directory entry from which the current header was resolved (enabling multi-hop GCC -> glibc
//!     `<stdint.h>` and `<limits.h>` wrapper header chains).
//!   - `-include <path>` pre-included headers, `-DNAME` (`=1`), `-DNAME=VAL`, `-UNAME`, `-nostdinc`.
//! - **Cross-TU 128-Bit Content-Hashed `HeaderCache`**:
//!   - `Arc`-shareable across 64+ concurrent translation units with read-lock-only hot path and
//!     lock-free atomic telemetry counters.
//!   - Keyed strictly by 128-bit content digest (`ContentDigest128`), immune to `/nix/store`
//!     `mtime == 1` normalization and sub-millisecond `conftest.c` in-place overwrites.
//!   - Caches pre-sliced Phase 2+3 `LogicalItem`s, `CondMaskMonoid` validation, `O(1)` dead-branch
//!     jump tables, `#pragma once` detection (applied per TU by file identity *and* content, so
//!     distinct files with identical bytes are each included), and GCC `libcpp`-style
//!     Multiple-Include Optimization (MIOPT)
//!     include-guard detection (`#ifndef GUARD / #define GUARD ... #endif` and
//!     `#if !defined(GUARD) / #define GUARD ... #endif`), enabling `$O(1)$` skip on guarded
//!     header re-inclusions!
//! - **Safety & Dependency Generation**:
//!   - Enforces `MAX_INCLUDE_DEPTH = 200` against `#include` cycles.
//!   - Records ordered deduplicated `IncludedHeader { path, is_system, digest }` entries for exact
//!     `-MD` (all headers) vs `-MMD` (non-system headers only) Makefile dependency generation.

use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use gpucc_driver::{
    ContentDigest128, ContentHashedVfs, DepInclude, IncludeTier, MacroDirective, ParsedCommand,
    VfsBlob,
};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::cond_dyck::{CondError, CondMaskMonoid, build_cond_jump_table};
use crate::expr_eval::{IfEvalEnv, eval_if_tokens};
use crate::macro_expand::{
    DirectiveKind, ExpandContext, FileId, IncludeHeaderSpec, LiteralSplices, LogicalItem, MacroDef,
    MacroExpander, MacroKind, MacroTable, PpToken, PpTokenKind, PreprocError, PreprocWarning,
    TokenLocation, dump_macros_dm, extract_header_spec_from_expanded, parse_cli_define,
    render_tokens_to_text, slice_with_splices,
};
use crate::predefs::{
    DEFAULT_CUDA_VERSION, LangMode, PredefOptions, PreprocTarget, build_predefined_macros_with,
};

/// Hard include stack depth cap protecting against direct and mutual `#include` cycles.
pub const MAX_INCLUDE_DEPTH: usize = 200;

/// Search path tier matching GCC `libcpp` precedence and system-header classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SearchDirKind {
    /// `-iquote <dir>` (searched only for `#include "..."`, `is_system = false`).
    Quote,
    /// `-I <dir>` (`is_system = false`).
    Angled,
    /// `-isystem <dir>` (`is_system = true`).
    System,
    /// Clean-room compiler builtin resource headers (`/__gpucc_builtin__/include`: `<stddef.h>`,
    /// `<stdint.h>`, `<stdbool.h>`, `<stdarg.h>`, `<limits.h>`, `<float.h>`, `<arm_neon.h>`,
    /// `<xmmintrin.h>`, `<emmintrin.h>`, `<smmintrin.h>`, `<immintrin.h>`), omitted under
    /// `-nostdinc` or `-nobuiltininc` (`is_system = true`). Kept active under `.with_nostdlibinc()`
    /// and `--freestanding` / `-ffreestanding`.
    BuiltinResource,
    /// Default standard system directories (see [`default_builtin_system_dirs`]), omitted under
    /// `-nostdinc` (`is_system = true`).
    BuiltinSystem,
    /// `-idirafter <dir>` (`is_system = true`).
    After,
}

impl SearchDirKind {
    #[inline]
    pub const fn is_system(self) -> bool {
        matches!(
            self,
            Self::System | Self::BuiltinResource | Self::BuiltinSystem | Self::After
        )
    }
}

/// Flattened search directory entry with tier metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchDirEntry {
    pub kind: SearchDirKind,
    pub dir: PathBuf,
}

/// Ordered CLI `-D` / `-U` macro mutation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliMacroOp {
    /// `-DNAME` (`=1`), `-DNAME=VAL`, or `-DFOO(x)=(x+1)`.
    Define(String),
    /// Structured `(name_or_sig, replacement_value)` pair.
    DefineKeyVal { name: String, value: String },
    /// `-UNAME`.
    Undef(String),
}

/// Preprocessor invocation configuration for a translation unit.
#[derive(Debug, Clone)]
pub struct PreprocConfig {
    pub target: PreprocTarget,
    pub lang: LangMode,
    pub quote_dirs: Vec<PathBuf>,
    pub include_dirs: Vec<PathBuf>,
    pub system_dirs: Vec<PathBuf>,
    pub builtin_system_dirs: Vec<PathBuf>,
    pub after_dirs: Vec<PathBuf>,
    pub nostdinc: bool,
    pub nobuiltininc: bool,
    pub pre_includes: Vec<PathBuf>,
    pub cli_macros: Vec<CliMacroOp>,
    /// CUDA toolkit version `(major, minor, build)` predefined as `__CUDACC_VER_MAJOR__` /
    /// `__CUDACC_VER_MINOR__` / `__CUDACC_VER_BUILD__` in CUDA modes. Defaults to CUDA 13.5
    /// ([`DEFAULT_CUDA_VERSION`]); it must match the toolkit headers being included.
    pub cuda_version: (u32, u32, u32),
    /// GNU dialect (`-std=gnu*`, the GCC / Clang default) when `true`; strict ISO when `false`,
    /// which predefines `__STRICT_ANSI__ = 1`.
    pub gnu_extensions: bool,
    /// Optional explicit UTC Unix timestamp (in seconds) overriding `SOURCE_DATE_EPOCH` for
    /// `__DATE__`, `__TIME__`, and `__TIMESTAMP__`.
    pub source_date_epoch: Option<u64>,
}

/// Compare GCC version directory names (`13`, `13.2.0`, `9`) numerically, component-wise.
fn gcc_version_key(name: &str) -> Option<Vec<u32>> {
    let parts: Option<Vec<u32>> = name.split('.').map(|p| p.parse::<u32>().ok()).collect();
    parts.filter(|v| !v.is_empty())
}

/// Default system include directories for `target` / `lang`, probed on the host in GCC's order:
///
/// 1. C++ modes: `/usr/include/c++/<ver>`, `/usr/include/<arch>-linux-gnu/c++/<ver>`, and
///    `/usr/include/c++/<ver>/backward`, for the newest installed GCC `<ver>` (if present).
/// 2. The newest `/usr/lib/gcc/<arch>-linux-gnu/<ver>/include` (compiler-provided `<stddef.h>`,
///    `<stdarg.h>`, `<limits.h>` wrapper, ...), if present.
/// 3. `/usr/local/include`.
/// 4. Multiarch `/usr/include/<arch>-linux-gnu`, if present.
/// 5. `/usr/include`.
///
/// Only directories that exist are added for the probed entries; `/usr/local/include` and
/// `/usr/include` are always listed, so hosts without a system toolchain (e.g. a pure Nix
/// sandbox) get exactly those two. The whole list is skipped under `-nostdinc`.
pub fn default_builtin_system_dirs(target: PreprocTarget, lang: LangMode) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::with_capacity(7);

    if cfg!(target_os = "linux") {
        let triple = format!("{}-linux-gnu", target.linux_multiarch_cpu());
        let gcc_root = Path::new("/usr/lib/gcc").join(&triple);
        let mut newest: Option<(Vec<u32>, String)> = None;
        if let Ok(entries) = std::fs::read_dir(&gcc_root) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                let Some(key) = gcc_version_key(&name) else {
                    continue;
                };
                if !entry.path().join("include").is_dir() {
                    continue;
                }
                if newest.as_ref().is_none_or(|(best, _)| key > *best) {
                    newest = Some((key, name));
                }
            }
        }

        if let Some((_, ver)) = &newest {
            if lang.is_cxx() {
                let cxx_root = Path::new("/usr/include/c++").join(ver);
                if cxx_root.is_dir() {
                    dirs.push(cxx_root.clone());
                    let cxx_arch = Path::new("/usr/include").join(&triple).join("c++").join(ver);
                    if cxx_arch.is_dir() {
                        dirs.push(cxx_arch);
                    }
                    let backward = cxx_root.join("backward");
                    if backward.is_dir() {
                        dirs.push(backward);
                    }
                }
            }
            dirs.push(gcc_root.join(ver).join("include"));
        }

        dirs.push(PathBuf::from("/usr/local/include"));
        let multiarch = Path::new("/usr/include").join(&triple);
        if multiarch.is_dir() {
            dirs.push(multiarch);
        }
        dirs.push(PathBuf::from("/usr/include"));
    } else {
        dirs.push(PathBuf::from("/usr/local/include"));
        dirs.push(PathBuf::from("/usr/include"));
    }

    dirs
}

impl Default for PreprocConfig {
    fn default() -> Self {
        Self::new(PreprocTarget::host_linux(), LangMode::C11)
    }
}

impl PreprocConfig {
    pub fn new(target: PreprocTarget, lang: LangMode) -> Self {
        Self {
            target,
            lang,
            quote_dirs: Vec::new(),
            include_dirs: Vec::new(),
            system_dirs: Vec::new(),
            builtin_system_dirs: default_builtin_system_dirs(target, lang),
            after_dirs: Vec::new(),
            nostdinc: false,
            nobuiltininc: false,
            pre_includes: Vec::new(),
            cli_macros: Vec::new(),
            cuda_version: DEFAULT_CUDA_VERSION,
            gnu_extensions: true,
            source_date_epoch: None,
        }
    }

    /// Build a [`PreprocConfig`] directly from a [`gpucc_driver::ParsedCommand`].
    pub fn from_driver_command(
        cmd: &ParsedCommand,
        target: PreprocTarget,
        lang: LangMode,
    ) -> Self {
        let mut cfg = Self::new(target, lang);
        if cmd.freestanding {
            cfg = cfg.with_nostdlibinc();
        }
        for inc in &cmd.include_dirs {
            match inc.tier {
                IncludeTier::Iquote => cfg.quote_dirs.push(inc.path.clone()),
                IncludeTier::Include => cfg.include_dirs.push(inc.path.clone()),
                IncludeTier::Isystem => cfg.system_dirs.push(inc.path.clone()),
                IncludeTier::Idirafter => cfg.after_dirs.push(inc.path.clone()),
            }
        }
        for m in &cmd.macros {
            match m {
                MacroDirective::Define { name, value } => {
                    cfg.cli_macros.push(CliMacroOp::DefineKeyVal {
                        name: name.clone(),
                        value: value.clone(),
                    });
                }
                MacroDirective::Undef { name } => {
                    cfg.cli_macros.push(CliMacroOp::Undef(name.clone()));
                }
            }
        }
        cfg
    }

    pub fn with_nostdinc(mut self, nostdinc: bool) -> Self {
        self.nostdinc = nostdinc;
        self
    }

    /// Omit the clean-room compiler builtin resource-header tier (`-nobuiltininc`).
    pub fn with_nobuiltininc(mut self, nobuiltininc: bool) -> Self {
        self.nobuiltininc = nobuiltininc;
        self
    }

    /// Omit host standard C/C++ library directories (`-nostdlibinc`) while keeping the compiler's
    /// clean-room builtin resource headers (`<stddef.h>`, `<stdint.h>`, `<arm_neon.h>`, `<immintrin.h>`, ...).
    pub fn with_nostdlibinc(mut self) -> Self {
        self.builtin_system_dirs.clear();
        self
    }

    /// Set the CUDA toolkit version reported through `__CUDACC_VER_*__` in CUDA modes.
    pub fn with_cuda_version(mut self, major: u32, minor: u32, build: u32) -> Self {
        self.cuda_version = (major, minor, build);
        self
    }

    /// Select the GNU dialect (`true`, default) or strict ISO (`false`, predefines
    /// `__STRICT_ANSI__`).
    pub fn with_gnu_extensions(mut self, gnu_extensions: bool) -> Self {
        self.gnu_extensions = gnu_extensions;
        self
    }

    /// Override the UTC Unix timestamp (in seconds) used for `__DATE__`, `__TIME__`, and
    /// `__TIMESTAMP__` (instead of reading `SOURCE_DATE_EPOCH` / `SystemTime::now()`).
    pub fn with_source_date_epoch(mut self, epoch_secs: u64) -> Self {
        self.source_date_epoch = Some(epoch_secs);
        self
    }

    /// Options forwarded to [`build_predefined_macros_with`].
    pub fn predef_options(&self) -> PredefOptions {
        PredefOptions {
            cuda_version: self.cuda_version,
            gnu_extensions: self.gnu_extensions,
        }
    }

    pub fn add_iquote<P: Into<PathBuf>>(mut self, dir: P) -> Self {
        self.quote_dirs.push(dir.into());
        self
    }

    pub fn add_include_dir<P: Into<PathBuf>>(mut self, dir: P) -> Self {
        self.include_dirs.push(dir.into());
        self
    }

    pub fn add_isystem<P: Into<PathBuf>>(mut self, dir: P) -> Self {
        self.system_dirs.push(dir.into());
        self
    }

    pub fn add_idirafter<P: Into<PathBuf>>(mut self, dir: P) -> Self {
        self.after_dirs.push(dir.into());
        self
    }

    pub fn add_pre_include<P: Into<PathBuf>>(mut self, path: P) -> Self {
        self.pre_includes.push(path.into());
        self
    }

    pub fn define<S: Into<String>>(mut self, spec: S) -> Self {
        self.cli_macros.push(CliMacroOp::Define(spec.into()));
        self
    }

    pub fn define_kv<K: Into<String>, V: Into<String>>(mut self, name: K, value: V) -> Self {
        self.cli_macros.push(CliMacroOp::DefineKeyVal {
            name: name.into(),
            value: value.into(),
        });
        self
    }

    pub fn undef<S: Into<String>>(mut self, name: S) -> Self {
        self.cli_macros.push(CliMacroOp::Undef(name.into()));
        self
    }

    /// Assemble the canonical ordered search path table:
    /// `-iquote` -> `-I` -> `-isystem` -> C++ stdlib (if any) -> compiler builtin resource headers
    /// (unless `-nostdinc` or `-nobuiltininc`) -> builtin C system dirs (unless `-nostdinc`) -> `-idirafter`.
    pub fn build_search_table(&self) -> Vec<SearchDirEntry> {
        let mut out = Vec::with_capacity(
            self.quote_dirs.len()
                + self.include_dirs.len()
                + self.system_dirs.len()
                + self.builtin_system_dirs.len()
                + self.after_dirs.len()
                + 1,
        );
        for d in &self.quote_dirs {
            out.push(SearchDirEntry {
                kind: SearchDirKind::Quote,
                dir: d.clone(),
            });
        }
        for d in &self.include_dirs {
            out.push(SearchDirEntry {
                kind: SearchDirKind::Angled,
                dir: d.clone(),
            });
        }
        for d in &self.system_dirs {
            out.push(SearchDirEntry {
                kind: SearchDirKind::System,
                dir: d.clone(),
            });
        }
        if !self.nostdinc {
            let mut inserted_resource = self.nobuiltininc;
            for d in &self.builtin_system_dirs {
                let is_cxx_dir = d.to_string_lossy().contains("/c++/");
                if !inserted_resource && !is_cxx_dir {
                    out.push(SearchDirEntry {
                        kind: SearchDirKind::BuiltinResource,
                        dir: PathBuf::from(crate::builtin_headers::BUILTIN_RESOURCE_DIR),
                    });
                    inserted_resource = true;
                }
                out.push(SearchDirEntry {
                    kind: SearchDirKind::BuiltinSystem,
                    dir: d.clone(),
                });
            }
            if !inserted_resource {
                out.push(SearchDirEntry {
                    kind: SearchDirKind::BuiltinResource,
                    dir: PathBuf::from(crate::builtin_headers::BUILTIN_RESOURCE_DIR),
                });
            }
        }
        for d in &self.after_dirs {
            out.push(SearchDirEntry {
                kind: SearchDirKind::After,
                dir: d.clone(),
            });
        }
        out
    }
}

/// Pre-parsed, content-addressed cached header unit shared across concurrent TUs.
#[derive(Debug)]
pub struct CachedHeaderUnit {
    pub digest: ContentDigest128,
    pub items: Vec<LogicalItem>,
    literal_splices: LiteralSplices,
    pub cond_monoid: CondMaskMonoid,
    pub cond_validation: Result<(), CondError>,
    pub cond_jump_table: Vec<Option<usize>>,
    /// True if `#pragma once` appears unconditionally at conditional depth 0.
    pub has_top_level_pragma_once: bool,
    /// Detected MIOPT include-guard macro name (`#ifndef GUARD / #define GUARD ... #endif`).
    pub detected_include_guard: Option<String>,
}

/// Snapshot of `HeaderCache` performance & $O(1)$ guard-skip telemetry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HeaderCacheStats {
    pub cached_units: usize,
    pub unit_cache_hits: u64,
    pub unit_cache_misses: u64,
    pub pragma_once_skips: u64,
    pub include_guard_skips: u64,
}

type PredefCacheKey = (PreprocTarget, LangMode, PredefOptions);

/// Thread-safe 128-bit content-hashed header index & MIOPT cache (`Arc`-shareable across 64+ TUs).
pub struct HeaderCache {
    vfs: ContentHashedVfs,
    units_by_digest: RwLock<FxHashMap<ContentDigest128, Arc<CachedHeaderUnit>>>,
    virtual_files: RwLock<FxHashMap<PathBuf, Arc<VfsBlob>>>,
    predef_macros: RwLock<FxHashMap<PredefCacheKey, Arc<Vec<MacroDef>>>>,
    unit_cache_hits: AtomicU64,
    unit_cache_misses: AtomicU64,
    pragma_once_skips: AtomicU64,
    include_guard_skips: AtomicU64,
}

impl Default for HeaderCache {
    fn default() -> Self {
        Self::new()
    }
}

impl HeaderCache {
    pub fn new() -> Self {
        Self::with_vfs(ContentHashedVfs::new())
    }

    pub fn with_vfs(vfs: ContentHashedVfs) -> Self {
        Self {
            vfs,
            units_by_digest: RwLock::new(FxHashMap::default()),
            virtual_files: RwLock::new(FxHashMap::default()),
            predef_macros: RwLock::new(FxHashMap::default()),
            unit_cache_hits: AtomicU64::new(0),
            unit_cache_misses: AtomicU64::new(0),
            pragma_once_skips: AtomicU64::new(0),
            include_guard_skips: AtomicU64::new(0),
        }
    }

    /// Retrieve or build the pre-lexed target & language predefined [`MacroDef`] list.
    pub(crate) fn get_or_build_predefined_macros(
        &self,
        target: PreprocTarget,
        lang: LangMode,
        options: PredefOptions,
    ) -> Result<Arc<Vec<MacroDef>>, PreprocError> {
        let key = (target, lang, options);
        {
            let rguard = self
                .predef_macros
                .read()
                .expect("HeaderCache predef_macros lock poisoned");
            if let Some(existing) = rguard.get(&key).cloned() {
                return Ok(existing);
            }
        }

        let raw_pairs = build_predefined_macros_with(target, lang, options);
        let mut parsed_defs = Vec::with_capacity(raw_pairs.len());
        for (sig, val) in raw_pairs {
            let spec = format!("{sig}={val}");
            parsed_defs.push(parse_cli_define(&spec)?);
        }
        let arc_defs = Arc::new(parsed_defs);

        let mut wguard = self
            .predef_macros
            .write()
            .expect("HeaderCache predef_macros lock poisoned");
        let entry = wguard.entry(key).or_insert_with(|| Arc::clone(&arc_defs));
        Ok(Arc::clone(entry))
    }

    /// Underlying 128-bit content-addressed VFS blob store.
    pub fn vfs(&self) -> &ContentHashedVfs {
        &self.vfs
    }

    /// Register or overwrite an in-memory virtual file (ideal for daemon overlays & unit tests).
    pub fn insert_virtual_file<P: Into<PathBuf>>(&self, path: P, contents: &[u8]) -> ContentDigest128 {
        let blob = self.vfs.ingest_bytes(contents);
        let digest = blob.digest;
        self.virtual_files
            .write()
            .expect("virtual_files lock poisoned")
            .insert(path.into(), blob);
        digest
    }

    /// Check whether `path` exists in the virtual overlay, the clean-room builtin resource tier,
    /// or as a regular file on disk.
    pub fn file_exists(&self, path: &Path) -> bool {
        {
            let vguard = self
                .virtual_files
                .read()
                .expect("virtual_files lock poisoned");
            if vguard.contains_key(path) {
                return true;
            }
        }
        if crate::builtin_headers::lookup_builtin_virtual_path(path).is_some() {
            return true;
        }
        path.is_file()
    }

    /// Identity of the file at `path` for `#pragma once`: the canonical (symlink-resolved)
    /// path for a file on disk, so one file reached through two spellings is one file, and the
    /// lexically normalized path (`.` / `..` folded) for virtual-overlay or unreadable files.
    pub fn file_identity_path(&self, path: &Path) -> PathBuf {
        let is_virtual = self
            .virtual_files
            .read()
            .expect("virtual_files lock poisoned")
            .contains_key(path)
            || crate::builtin_headers::lookup_builtin_virtual_path(path).is_some();
        if !is_virtual && let Ok(canonical) = std::fs::canonicalize(path) {
            return canonical;
        }
        normalize_path_lexically(path)
    }

    /// Read live bytes from virtual overlay, builtin resource tier, or disk and intern by 128-bit content digest.
    pub fn read_blob(&self, path: &Path) -> Result<Arc<VfsBlob>, PreprocError> {
        {
            let vguard = self
                .virtual_files
                .read()
                .expect("virtual_files lock poisoned");
            if let Some(blob) = vguard.get(path).cloned() {
                return Ok(blob);
            }
        }
        if let Some(static_bytes) = crate::builtin_headers::lookup_builtin_virtual_path(path) {
            return Ok(self.vfs.ingest_bytes(static_bytes));
        }
        self.vfs
            .ingest_file(path)
            .map_err(|e| PreprocError::IoError {
                path: path.to_path_buf(),
                message: e.to_string(),
            })
    }

    /// Retrieve or build the pre-parsed [`CachedHeaderUnit`] for `(digest, bytes)`.
    pub fn get_or_parse_unit(
        &self,
        blob: &VfsBlob,
        file_label: &str,
    ) -> Result<Arc<CachedHeaderUnit>, PreprocError> {
        // Fast path: concurrent read lock with zero write contention across threads!
        {
            let rguard = self
                .units_by_digest
                .read()
                .expect("HeaderCache lock poisoned");
            if let Some(existing) = rguard.get(&blob.digest).cloned() {
                self.unit_cache_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(existing);
            }
        }

        // Parse outside the lock so concurrent worker threads on other headers never stall!
        let parsed_unit = Arc::new(build_cached_header_unit(
            blob.digest,
            &blob.bytes,
            file_label,
        )?);

        let mut wguard = self
            .units_by_digest
            .write()
            .expect("HeaderCache lock poisoned");
        if let Some(raced) = wguard.get(&blob.digest).cloned() {
            self.unit_cache_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(raced);
        }
        self.unit_cache_misses.fetch_add(1, Ordering::Relaxed);
        wguard.insert(blob.digest, Arc::clone(&parsed_unit));
        Ok(parsed_unit)
    }

    /// Inspect cached unit metadata for a content digest if already present in the cache.
    pub fn peek_unit(&self, digest: ContentDigest128) -> Option<Arc<CachedHeaderUnit>> {
        self.units_by_digest
            .read()
            .expect("HeaderCache lock poisoned")
            .get(&digest)
            .cloned()
    }

    #[inline]
    pub(crate) fn record_pragma_once_skip(&self) {
        self.pragma_once_skips.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn record_include_guard_skip(&self) {
        self.include_guard_skips.fetch_add(1, Ordering::Relaxed);
    }

    pub fn stats(&self) -> HeaderCacheStats {
        let count = self
            .units_by_digest
            .read()
            .expect("HeaderCache lock poisoned")
            .len();
        HeaderCacheStats {
            cached_units: count,
            unit_cache_hits: self.unit_cache_hits.load(Ordering::Relaxed),
            unit_cache_misses: self.unit_cache_misses.load(Ordering::Relaxed),
            pragma_once_skips: self.pragma_once_skips.load(Ordering::Relaxed),
            include_guard_skips: self.include_guard_skips.load(Ordering::Relaxed),
        }
    }
}

/// Fold `.` and `..` components without touching the filesystem.
fn normalize_path_lexically(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                let can_pop = matches!(out.components().next_back(), Some(Component::Normal(_)));
                if can_pop {
                    out.pop();
                } else if !out.has_root() {
                    out.push("..");
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn build_cached_header_unit(
    digest: ContentDigest128,
    bytes: &[u8],
    file_label: &str,
) -> Result<CachedHeaderUnit, PreprocError> {
    let mut literal_splices = LiteralSplices::default();
    let (items, cond_dirs) = slice_with_splices(bytes, file_label, &mut literal_splices)?;

    let (cond_monoid, cond_validation, cond_jump_table) =
        match build_cond_jump_table(items.len(), &cond_dirs) {
            Ok((m, jt)) => (m, Ok(()), jt),
            Err(err) => {
                // Reconstruct total monoid so callers can still inspect it.
                let mut m = CondMaskMonoid::identity();
                for &(_, d) in &cond_dirs {
                    m = m.combine(&CondMaskMonoid::from_directive(d));
                }
                (m, Err(err), vec![None; items.len()])
            }
        };

    let has_top_level_pragma_once = detect_top_level_pragma_once(&items);
    let detected_include_guard = if cond_validation.is_ok() {
        detect_miopt_include_guard(&items, &cond_jump_table)
    } else {
        None
    };

    Ok(CachedHeaderUnit {
        digest,
        items,
        literal_splices,
        cond_monoid,
        cond_validation,
        cond_jump_table,
        has_top_level_pragma_once,
        detected_include_guard,
    })
}

fn detect_top_level_pragma_once(items: &[LogicalItem]) -> bool {
    let mut depth = 0usize;
    for item in items {
        if let LogicalItem::Directive { kind, .. } = item {
            if let Some(ck) = kind.as_cond_kind() {
                if ck.is_opener() {
                    depth += 1;
                } else if matches!(ck, crate::cond_dyck::CondDirectiveKind::Endif) {
                    depth = depth.saturating_sub(1);
                }
            } else if depth == 0 && matches!(kind, DirectiveKind::PragmaOnce) {
                return true;
            }
        }
    }
    false
}

/// Detect classic `#ifndef GUARD / #define GUARD ... #endif` and
/// `#if !defined(GUARD) / #define GUARD ... #endif` include-guard idioms (GCC `libcpp` MIOPT).
fn detect_miopt_include_guard(
    items: &[LogicalItem],
    jump_table: &[Option<usize>],
) -> Option<String> {
    let is_ignorable = |item: &LogicalItem| {
        matches!(
            item,
            LogicalItem::Directive {
                kind: DirectiveKind::Null,
                ..
            }
        )
    };

    let first_idx = items.iter().position(|it| !is_ignorable(it))?;
    let last_idx = items.iter().rposition(|it| !is_ignorable(it))?;
    if first_idx >= last_idx {
        return None;
    }

    // Outer conditional must jump directly to `last_idx` (`#endif`), proving zero `#else`/`#elif`
    // branches exist at the outer level and zero non-null tokens follow `#endif`.
    if jump_table.get(first_idx).copied().flatten() != Some(last_idx) {
        return None;
    }
    if !matches!(
        items.get(last_idx),
        Some(LogicalItem::Directive {
            kind: DirectiveKind::Endif,
            ..
        })
    ) {
        return None;
    }

    let guard_name: String = match &items[first_idx] {
        LogicalItem::Directive {
            kind: DirectiveKind::Ifndef(name),
            deferred_err: None,
            ..
        } if !name.is_empty() => name.clone(),
        LogicalItem::Directive {
            kind: DirectiveKind::If(if_toks),
            deferred_err: None,
            ..
        } => match_negated_defined_expr(if_toks)?.to_string(),
        _ => return None,
    };

    // Confirm `#define <guard_name>` occurs at top level inside the guard without a subsequent
    // `#undef <guard_name>`.
    let mut inner_depth = 0usize;
    let mut defined_at_top = false;
    for item in &items[first_idx + 1..last_idx] {
        if let LogicalItem::Directive {
            kind,
            deferred_err: None,
            ..
        } = item
        {
            if let Some(ck) = kind.as_cond_kind() {
                if ck.is_opener() {
                    inner_depth += 1;
                } else if matches!(ck, crate::cond_dyck::CondDirectiveKind::Endif) {
                    inner_depth = inner_depth.saturating_sub(1);
                }
            } else if inner_depth == 0 {
                match kind {
                    DirectiveKind::Define(def) if def.name == guard_name => {
                        defined_at_top = true;
                    }
                    DirectiveKind::Undef(u) if u == &guard_name => {
                        defined_at_top = false;
                    }
                    _ => {}
                }
            }
        }
    }

    if defined_at_top {
        Some(guard_name)
    } else {
        None
    }
}

fn match_negated_defined_expr(toks: &[PpToken]) -> Option<&str> {
    // Strip optional enclosing parentheses `(!defined(GUARD))`.
    let mut slice = toks;
    while slice.len() >= 2
        && slice.first().is_some_and(|t| t.is_punct("("))
        && slice.last().is_some_and(|t| t.is_punct(")"))
    {
        // Only strip if outer `(` matches the final `)`!
        let mut depth = 0usize;
        let mut balanced_outer = true;
        for (idx, t) in slice.iter().enumerate() {
            if t.is_punct("(") {
                depth += 1;
            } else if t.is_punct(")") {
                depth -= 1;
                if depth == 0 && idx + 1 < slice.len() {
                    balanced_outer = false;
                    break;
                }
            }
        }
        if balanced_outer {
            slice = &slice[1..slice.len() - 1];
        } else {
            break;
        }
    }

    if !slice.first().is_some_and(|t| t.is_punct("!")) {
        return None;
    }
    let rest = &slice[1..];
    if rest.len() == 2 && rest[0].as_ident() == Some("defined") {
        return rest[1].as_ident();
    }
    if rest.len() == 4
        && rest[0].as_ident() == Some("defined")
        && rest[1].is_punct("(")
        && rest[3].is_punct(")")
    {
        return rest[2].as_ident();
    }
    None
}

/// Recorded header dependency from a preprocessed translation unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IncludedHeader {
    pub path: PathBuf,
    /// `true` for `-isystem`, builtin system dirs, and `-idirafter` (plus relative `"..."`
    /// includes originating inside a system header); `false` for user headers.
    pub is_system: bool,
    pub digest: ContentDigest128,
}

/// Metadata for a source file or `#line`-remapped logical file referenced by [`PpToken::file_id`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceFileEntry {
    pub id: FileId,
    /// Logical file spelling active when tokens were emitted (equals `physical_path` unless
    /// overridden by `#line N "logical_name"`).
    pub logical_name: String,
    /// Underlying physical or virtual VFS path of the translation unit or header, if any.
    pub physical_path: Option<PathBuf>,
    /// True if entered via a system header tier (`-isystem`, builtin resource, builtin system,
    /// `-idirafter`, or relative `"..."` include from a system header).
    pub is_system_header: bool,
    /// 128-bit VFS content digest of the underlying file, if backed by a VFS blob.
    pub digest: Option<ContentDigest128>,
}

/// Per-TU table mapping [`FileId`] handles on [`PpToken`]s to [`SourceFileEntry`] provenance.
///
/// Index `0` is permanently reserved for [`FileId::SYNTHETIC`] (`"<synthetic>"`), so tokens
/// constructed via [`PpToken::new`] always resolve cleanly without bounds panics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceFileTable {
    entries: Vec<SourceFileEntry>,
    /// Token-relative offsets of physical line continuations removed by phase two.
    pub(crate) literal_splices: FxHashMap<TokenLocation, Vec<u32>>,
    index_by_key: FxHashMap<(String, Option<PathBuf>, bool), FileId>,
}

impl Default for SourceFileTable {
    fn default() -> Self {
        Self::new()
    }
}

impl SourceFileTable {
    pub fn new() -> Self {
        let synthetic = SourceFileEntry {
            id: FileId::SYNTHETIC,
            logical_name: "<synthetic>".to_string(),
            physical_path: None,
            is_system_header: false,
            digest: None,
        };
        let mut index_by_key = FxHashMap::default();
        index_by_key.insert(
            ("<synthetic>".to_string(), None, false),
            FileId::SYNTHETIC,
        );
        Self {
            entries: vec![synthetic],
            literal_splices: FxHashMap::default(),
            index_by_key,
        }
    }

    /// Intern a `(logical_name, physical_path, is_system_header)` file provenance tuple and
    /// return its compact [`FileId`].
    pub fn intern(
        &mut self,
        logical_name: &str,
        physical_path: Option<&Path>,
        is_system_header: bool,
        digest: Option<ContentDigest128>,
    ) -> FileId {
        let key = (
            logical_name.to_string(),
            physical_path.map(Path::to_path_buf),
            is_system_header,
        );
        if let Some(&existing_id) = self.index_by_key.get(&key) {
            if digest.is_some() && self.entries[existing_id.index()].digest.is_none() {
                self.entries[existing_id.index()].digest = digest;
            }
            return existing_id;
        }
        let id = FileId(self.entries.len() as u32);
        self.entries.push(SourceFileEntry {
            id,
            logical_name: key.0.clone(),
            physical_path: key.1.clone(),
            is_system_header,
            digest,
        });
        self.index_by_key.insert(key, id);
        id
    }

    #[inline]
    pub fn get(&self, id: FileId) -> Option<&SourceFileEntry> {
        self.entries.get(id.index())
    }

    /// Look up `id`, falling back to [`FileId::SYNTHETIC`] if `id` is out of range.
    #[inline]
    pub fn entry(&self, id: FileId) -> &SourceFileEntry {
        self.entries.get(id.index()).unwrap_or(&self.entries[0])
    }

    #[inline]
    pub fn logical_name(&self, id: FileId) -> &str {
        &self.entry(id).logical_name
    }

    #[inline]
    pub fn physical_path(&self, id: FileId) -> Option<&Path> {
        self.entry(id).physical_path.as_deref()
    }

    #[inline]
    pub fn is_system_header(&self, id: FileId) -> bool {
        self.entry(id).is_system_header
    }

    #[inline]
    pub fn entries(&self) -> &[SourceFileEntry] {
        &self.entries
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Zero-text-serialization preprocessed token stream for direct C/C++/CUDA frontend ingestion.
///
/// Avoids allocating and serializing a multi-megabyte C/C++ text buffer (`-E` string) when
/// compiling directly to `gpucc-ir`, while retaining exact `(FileId, line, col, is_system_header,
/// leading_space, starts_line, kind)` provenance for every token alongside [`SourceFileTable`].
#[derive(Debug, Clone)]
pub struct PreprocTokenStream {
    /// Expanded preprocessing token stream in translation order.
    pub tokens: Vec<PpToken>,
    /// Per-TU file provenance table indexed by [`PpToken::file_id`].
    pub files: SourceFileTable,
    /// Ordered, deduplicated list of included headers (`-MD` / `-MMD`).
    pub includes: Vec<IncludedHeader>,
    /// Collected `#warning` and preprocessor warnings.
    pub warnings: Vec<PreprocWarning>,
    /// Final macro symbol table after preprocessing (`FxHashMap<String, MacroDef>`).
    pub macros: MacroTable,
}

impl PreprocTokenStream {
    #[inline]
    pub fn as_slice(&self) -> &[PpToken] {
        &self.tokens
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Resolve a [`FileId`] to its [`SourceFileEntry`].
    #[inline]
    pub fn file_entry(&self, id: FileId) -> &SourceFileEntry {
        self.files.entry(id)
    }

    /// Resolve a token's [`PpToken::file_id`] to its [`SourceFileEntry`].
    #[inline]
    pub fn token_file(&self, tok: &PpToken) -> &SourceFileEntry {
        self.files.entry(tok.file_id)
    }

    /// Lazily render this token stream into token-fusion-safe C/C++/CUDA text (`-E` format).
    pub fn render_text(&self) -> String {
        render_tokens_to_text(&self.tokens)
    }

    /// Materialize a full [`PreprocOutput`] by rendering `text` once without cloning `tokens`,
    /// `files`, `includes`, `warnings`, or `macros`.
    pub fn into_output(self) -> PreprocOutput {
        let text = render_tokens_to_text(&self.tokens);
        PreprocOutput {
            text,
            tokens: self.tokens,
            files: self.files,
            includes: self.includes,
            warnings: self.warnings,
            macros: self.macros,
        }
    }

    /// All included header paths (`-MD` / `-M`), in deterministic discovery order.
    pub fn md_dependencies(&self) -> Vec<PathBuf> {
        self.includes.iter().map(|i| i.path.clone()).collect()
    }

    /// Non-system included header paths only (`-MMD` / `-MM`), in deterministic discovery order.
    pub fn mmd_dependencies(&self) -> Vec<PathBuf> {
        self.includes
            .iter()
            .filter(|i| !i.is_system)
            .map(|i| i.path.clone())
            .collect()
    }

    /// Convert recorded headers into [`gpucc_driver::DepInclude`] entries for `format_depfile`.
    pub fn to_driver_dep_includes(&self) -> Vec<DepInclude> {
        self.includes
            .iter()
            .map(|inc| DepInclude {
                path: inc.path.to_string_lossy().into_owned(),
                is_system: inc.is_system,
            })
            .collect()
    }

    /// Return all active [`MacroDef`]s sorted lexicographically by macro name.
    pub fn sorted_macros(&self) -> Vec<&MacroDef> {
        let mut defs: Vec<&MacroDef> = self.macros.values().collect();
        defs.sort_unstable_by(|a, b| a.name.cmp(&b.name));
        defs
    }

    /// Render a deterministic, lexicographically sorted `-dM` `#define` dump.
    pub fn dump_macros_dm(&self) -> String {
        dump_macros_dm(&self.macros)
    }
}

/// Complete output of preprocessing a translation unit (including rendered `-E` text).
///
/// When text serialization is not needed (e.g. direct `PpToken` ingestion into `gpucc-ir`), use
/// [`Preprocessor::preprocess_tokens`] / [`Preprocessor::preprocess_tokens_str`] returning
/// [`PreprocTokenStream`].
#[derive(Debug, Clone)]
pub struct PreprocOutput {
    /// Comment-stripped, macro-expanded C/C++/CUDA source text.
    pub text: String,
    /// Expanded preprocessing token stream with `(FileId, line, col, is_system_header)` provenance.
    pub tokens: Vec<PpToken>,
    /// Per-TU file provenance table indexed by [`PpToken::file_id`].
    pub files: SourceFileTable,
    /// Ordered, deduplicated list of included headers (`-MD` / `-MMD`).
    pub includes: Vec<IncludedHeader>,
    /// Collected `#warning` and preprocessor warnings.
    pub warnings: Vec<PreprocWarning>,
    /// Final macro symbol table after preprocessing (`FxHashMap<String, MacroDef>`).
    pub macros: MacroTable,
}

impl PreprocOutput {
    /// Resolve a [`FileId`] to its [`SourceFileEntry`].
    #[inline]
    pub fn file_entry(&self, id: FileId) -> &SourceFileEntry {
        self.files.entry(id)
    }

    /// Resolve a token's [`PpToken::file_id`] to its [`SourceFileEntry`].
    #[inline]
    pub fn token_file(&self, tok: &PpToken) -> &SourceFileEntry {
        self.files.entry(tok.file_id)
    }

    /// Drop the rendered `text` string and convert into a [`PreprocTokenStream`] without cloning
    /// `tokens`, `files`, `includes`, `warnings`, or `macros`.
    pub fn into_token_stream(self) -> PreprocTokenStream {
        PreprocTokenStream {
            tokens: self.tokens,
            files: self.files,
            includes: self.includes,
            warnings: self.warnings,
            macros: self.macros,
        }
    }

    /// All included header paths (`-MD` / `-M`).
    pub fn md_dependencies(&self) -> Vec<PathBuf> {
        self.includes.iter().map(|i| i.path.clone()).collect()
    }

    /// Non-system included header paths only (`-MMD` / `-MM`).
    pub fn mmd_dependencies(&self) -> Vec<PathBuf> {
        self.includes
            .iter()
            .filter(|i| !i.is_system)
            .map(|i| i.path.clone())
            .collect()
    }

    /// Convert recorded headers into [`gpucc_driver::DepInclude`] entries for `format_depfile`.
    pub fn to_driver_dep_includes(&self) -> Vec<DepInclude> {
        self.includes
            .iter()
            .map(|inc| DepInclude {
                path: inc.path.to_string_lossy().into_owned(),
                is_system: inc.is_system,
            })
            .collect()
    }

    /// Return all active [`MacroDef`]s sorted lexicographically by macro name.
    pub fn sorted_macros(&self) -> Vec<&MacroDef> {
        let mut defs: Vec<&MacroDef> = self.macros.values().collect();
        defs.sort_unstable_by(|a, b| a.name.cmp(&b.name));
        defs
    }

    /// Render a deterministic, lexicographically sorted `-dM` `#define` dump.
    pub fn dump_macros_dm(&self) -> String {
        dump_macros_dm(&self.macros)
    }
}

/// Source payload for a single translation unit in [`preprocess_batch`] / [`preprocess_tokens_batch`].
#[derive(Debug, Clone, Copy)]
pub enum BatchTuSource<'a> {
    /// Read source from [`HeaderCache`] virtual overlay, builtin tier, or filesystem path.
    File(&'a Path),
    /// Preprocess in-memory source string as if located at `virtual_path`.
    InMemory {
        source: &'a str,
        virtual_path: &'a Path,
    },
}

/// Per-TU preprocessing job pairing a [`PreprocConfig`] with a [`BatchTuSource`].
#[derive(Debug, Clone)]
pub struct BatchTuJob<'a> {
    pub config: PreprocConfig,
    pub source: BatchTuSource<'a>,
}

/// Preprocess multiple heterogeneous translation units in parallel on Rayon's work-stealing pool
/// sharing one `Arc<HeaderCache>`, returning [`PreprocTokenStream`]s (zero text serialization)
/// in deterministic `0..jobs.len()` index order.
pub fn preprocess_tokens_batch(
    cache: &Arc<HeaderCache>,
    jobs: &[BatchTuJob<'_>],
) -> Vec<Result<PreprocTokenStream, PreprocError>> {
    jobs.par_iter()
        .map(|job| {
            let pp = Preprocessor::new(job.config.clone(), Arc::clone(cache));
            match job.source {
                BatchTuSource::File(path) => pp.preprocess_tokens_file(path),
                BatchTuSource::InMemory {
                    source,
                    virtual_path,
                } => pp.preprocess_tokens_str(source, virtual_path),
            }
        })
        .collect()
}

/// Preprocess multiple heterogeneous translation units in parallel on Rayon's work-stealing pool
/// sharing one `Arc<HeaderCache>`, returning full [`PreprocOutput`]s in deterministic
/// `0..jobs.len()` index order.
pub fn preprocess_batch(
    cache: &Arc<HeaderCache>,
    jobs: &[BatchTuJob<'_>],
) -> Vec<Result<PreprocOutput, PreprocError>> {
    jobs.par_iter()
        .map(|job| {
            let pp = Preprocessor::new(job.config.clone(), Arc::clone(cache));
            match job.source {
                BatchTuSource::File(path) => pp.preprocess_file(path),
                BatchTuSource::InMemory {
                    source,
                    virtual_path,
                } => pp.preprocess_str(source, virtual_path),
            }
        })
        .collect()
}

#[derive(Debug, Clone)]
struct ResolvedInclude {
    path: PathBuf,
    is_system: bool,
    search_idx: Option<usize>,
}

struct ActiveUnitFrame {
    // Translation phase one may give `unit` a different digest.
    physical_digest: ContentDigest128,
    columns: TrigraphColumns,
    unit: Arc<CachedHeaderUnit>,
    physical_path: PathBuf,
    logical_file: String,
    file_id: FileId,
    is_system: bool,
    search_idx: Option<usize>,
    depth: usize,
    line_delta: i64,
    active_cond_depth: usize,
    idx: usize,
}

/// Stateless/shareable preprocessor engine bound to a [`PreprocConfig`] and `Arc<HeaderCache>`.
#[derive(Clone)]
pub struct Preprocessor {
    config: PreprocConfig,
    cache: Arc<HeaderCache>,
}

impl Preprocessor {
    pub fn new(config: PreprocConfig, cache: Arc<HeaderCache>) -> Self {
        Self { config, cache }
    }

    pub fn with_new_cache(config: PreprocConfig) -> Self {
        Self::new(config, Arc::new(HeaderCache::new()))
    }

    pub fn config(&self) -> &PreprocConfig {
        &self.config
    }

    pub fn cache(&self) -> &Arc<HeaderCache> {
        &self.cache
    }

    /// Preprocess a source file into a direct [`PreprocTokenStream`] without text serialization.
    pub fn preprocess_tokens(&self, root_path: &Path) -> Result<PreprocTokenStream, PreprocError> {
        self.preprocess_tokens_file(root_path)
    }

    /// Preprocess a source file on disk (or in [`HeaderCache::insert_virtual_file`]) directly into
    /// a [`PreprocTokenStream`] with zero `-E` text serialization.
    pub fn preprocess_tokens_file(
        &self,
        root_path: &Path,
    ) -> Result<PreprocTokenStream, PreprocError> {
        let blob = self.cache.read_blob(root_path)?;
        self.run_tu_tokens(root_path, blob)
    }

    /// Preprocess an in-memory source string as if located at `virtual_path` directly into a
    /// [`PreprocTokenStream`] with zero `-E` text serialization.
    pub fn preprocess_tokens_str(
        &self,
        source: &str,
        virtual_path: &Path,
    ) -> Result<PreprocTokenStream, PreprocError> {
        let blob = self.cache.vfs().ingest_bytes(source.as_bytes());
        self.run_tu_tokens(virtual_path, blob)
    }

    /// Preprocess a source file on disk (or registered in [`HeaderCache::insert_virtual_file`]).
    pub fn preprocess_file(&self, root_path: &Path) -> Result<PreprocOutput, PreprocError> {
        self.preprocess_tokens_file(root_path)
            .map(PreprocTokenStream::into_output)
    }

    /// Preprocess an in-memory source string as if located at `virtual_path` (resolving relative
    /// `#include "..."` directives from `virtual_path.parent()`).
    pub fn preprocess_str(
        &self,
        source: &str,
        virtual_path: &Path,
    ) -> Result<PreprocOutput, PreprocError> {
        self.preprocess_tokens_str(source, virtual_path)
            .map(PreprocTokenStream::into_output)
    }

    /// Preprocess a batch of source file paths in parallel via Rayon using the shared
    /// `Arc<HeaderCache>`, preserving deterministic `0..paths.len()` TU ordering.
    pub fn preprocess_files_batch<P: AsRef<Path> + Sync>(
        &self,
        paths: &[P],
    ) -> Vec<Result<PreprocOutput, PreprocError>> {
        paths
            .par_iter()
            .map(|p| self.preprocess_file(p.as_ref()))
            .collect()
    }

    /// Preprocess a batch of source file paths in parallel via Rayon directly into
    /// [`PreprocTokenStream`]s (zero text serialization), preserving deterministic TU ordering.
    pub fn preprocess_tokens_files_batch<P: AsRef<Path> + Sync>(
        &self,
        paths: &[P],
    ) -> Vec<Result<PreprocTokenStream, PreprocError>> {
        paths
            .par_iter()
            .map(|p| self.preprocess_tokens_file(p.as_ref()))
            .collect()
    }

    /// Preprocess a batch of `(source, virtual_path)` pairs in parallel via Rayon, preserving
    /// deterministic `0..inputs.len()` TU ordering.
    pub fn preprocess_strs_batch(
        &self,
        inputs: &[(&str, &Path)],
    ) -> Vec<Result<PreprocOutput, PreprocError>> {
        inputs
            .par_iter()
            .map(|(src, vpath)| self.preprocess_str(src, vpath))
            .collect()
    }

    /// Preprocess a batch of `(source, virtual_path)` pairs in parallel via Rayon directly into
    /// [`PreprocTokenStream`]s (zero text serialization), preserving deterministic TU ordering.
    pub fn preprocess_tokens_strs_batch(
        &self,
        inputs: &[(&str, &Path)],
    ) -> Vec<Result<PreprocTokenStream, PreprocError>> {
        inputs
            .par_iter()
            .map(|(src, vpath)| self.preprocess_tokens_str(src, vpath))
            .collect()
    }

    fn run_tu_tokens(
        &self,
        root_path: &Path,
        root_blob: Arc<VfsBlob>,
    ) -> Result<PreprocTokenStream, PreprocError> {
        let mut session = TuSession::new(&self.config, Arc::clone(&self.cache))?;
        let root_label = root_path.to_string_lossy().into_owned();
        session.expander.set_base_file(root_label.clone());
        let root_file_id =
            session
                .file_table
                .intern(&root_label, Some(root_path), false, Some(root_blob.digest));
        let root_dir = root_path.parent();

        // 1. Process `-include <path>` pre-included files in CLI order before the main TU.
        for pre_inc in &self.config.pre_includes {
            let spec = IncludeHeaderSpec::Quoted(pre_inc.to_string_lossy().into_owned());
            let resolved = session
                .resolve_include(&spec, false, root_dir, false, None)
                .ok_or_else(|| PreprocError::IncludeNotFound {
                    file: root_label.clone(),
                    line: 1,
                    header: pre_inc.to_string_lossy().into_owned(),
                    angled: false,
                    is_next: false,
                })?;
            let mut stack = Vec::new();
            session.push_resolved_header(&mut stack, &resolved, "<command-line>", 1, 1)?;
            session.drain_frame_stack(&mut stack)?;
        }

        // 2. Execute root translation unit iteratively on an explicit heap frame stack.
        let (root_unit, columns) = session.parse_unit(&root_blob, &root_label)?;
        if let Err(ref cond_err) = root_unit.cond_validation {
            return Err(PreprocError::ConditionalNesting {
                file: root_label,
                error: cond_err.clone(),
            });
        }
        let mut frame_stack = vec![ActiveUnitFrame {
            physical_digest: root_blob.digest,
            columns,
            unit: root_unit,
            physical_path: root_path.to_path_buf(),
            logical_file: root_label,
            file_id: root_file_id,
            is_system: false,
            search_idx: None,
            depth: 0,
            line_delta: 0,
            active_cond_depth: 0,
            idx: 0,
        }];
        session.drain_frame_stack(&mut frame_stack)?;

        Ok(PreprocTokenStream {
            tokens: session.output_tokens,
            files: session.file_table,
            includes: session.recorded_includes,
            warnings: session.expander.warnings,
            macros: session.expander.macros,
        })
    }
}

struct TuSession {
    trigraphs: bool,
    cache: Arc<HeaderCache>,
    search_dirs: Vec<SearchDirEntry>,
    expander: MacroExpander,
    /// Files that executed `#pragma once`, identified by `(identity path, content digest)`.
    ///
    /// The path is part of the key because two distinct files with byte-identical contents
    /// (`mod_a/init.h` and `mod_b/init.h`, each `#pragma once` + `#include "local_defs.h"`) are
    /// different files and must each be included once; the digest keeps a file that was
    /// rewritten in place from being skipped on the strength of its old contents.
    pragma_once_files: FxHashSet<(PathBuf, ContentDigest128)>,
    identity_paths: FxHashMap<PathBuf, PathBuf>,
    if_env: IfEvalEnv,
    per_tu_blobs: FxHashMap<PathBuf, Arc<VfsBlob>>,
    recorded_includes: Vec<IncludedHeader>,
    seen_include_paths: FxHashSet<PathBuf>,
    file_table: SourceFileTable,
    output_tokens: Vec<PpToken>,
}

/// Sparse phase-one edits in *translated* coordinates. Keep them in
/// the physical include frame, not the cached unit: `??<` and `{` may
/// share a parsed unit but must never share diagnostic columns.
#[derive(Default)]
pub(crate) struct TrigraphColumns(Vec<(u32, u32)>);

impl TrigraphColumns {
    pub(crate) fn physical(&self, line: u32, col: u32) -> u32 {
        if self.0.is_empty() {
            return col;
        }
        let start = self.0.partition_point(|&(l, _)| l < line);
        let n = self.0[start..].partition_point(|&(l, c)| l == line && c < col);
        col.saturating_add((n as u32).saturating_mul(2))
    }
}

/// ISO C through C17 translates trigraphs *before* splicing, directive
/// recognition and comment removal. Do not reinterpret macro expansions.
pub(crate) fn replace_trigraphs(src: &[u8]) -> Option<(Vec<u8>, TrigraphColumns)> {
    if !src.windows(2).any(|w| w == b"??") {
        return None;
    }
    let mut columns = TrigraphColumns::default();
    let mut out = Vec::with_capacity(src.len());
    let (mut line, mut col) = (1, 1);
    let mut i = if src.starts_with(&[0xef, 0xbb, 0xbf]) {
        3
    } else {
        0
    };
    out.extend_from_slice(&src[..i]);
    while i < src.len() {
        if let [b'?', b'?', third, ..] = &src[i..]
            && let Some(idx) = b"=/'()!<>-".iter().position(|c| c == third)
        {
            columns.0.push((line, col));
            out.push(b"#\\^[]|{}~"[idx]);
            i += 3;
        } else {
            out.push(src[i]);
            i += 1;
        }
        match out.last() {
            Some(b'\n') => {
                line += 1;
                col = 1;
            }
            Some(b'\r') => (),
            _ => col += 1,
        }
    }
    Some((out, columns))
}

impl TuSession {
    fn parse_unit(
        &self,
        blob: &VfsBlob,
        label: &str,
    ) -> Result<(Arc<CachedHeaderUnit>, TrigraphColumns), PreprocError> {
        // Cache the translated spelling separately, while dependency digests
        // and pragma-once identities continue to use the physical contents.
        if self.trigraphs
            && let Some((bytes, columns)) = replace_trigraphs(&blob.bytes)
        {
            let unit = self
                .cache
                .get_or_parse_unit(&self.cache.vfs.ingest_bytes(&bytes), label)?;
            return Ok((unit, columns));
        }
        Ok((
            self.cache.get_or_parse_unit(blob, label)?,
            TrigraphColumns::default(),
        ))
    }

    fn new(config: &PreprocConfig, cache: Arc<HeaderCache>) -> Result<Self, PreprocError> {
        let mut expander = match config.source_date_epoch {
            Some(epoch) => MacroExpander::with_source_date_epoch(epoch),
            None => MacroExpander::new(),
        };

        // 1. Populate target & language predefined macros from `HeaderCache` pre-parsed table.
        let predefs = cache.get_or_build_predefined_macros(
            config.target,
            config.lang,
            config.predef_options(),
        )?;
        expander.macros.reserve(predefs.len() + config.cli_macros.len());
        for def in predefs.iter() {
            expander.macros.insert(def.name.clone(), def.clone());
        }

        // 2. Apply CLI `-D` and `-U` directives in exact left-to-right order.
        for op in &config.cli_macros {
            match op {
                CliMacroOp::Define(spec) => {
                    let def = parse_cli_define(spec)?;
                    expander.macros.insert(def.name.clone(), def);
                }
                CliMacroOp::DefineKeyVal { name, value } => {
                    let spec = format!("{name}={value}");
                    let def = parse_cli_define(&spec)?;
                    expander.macros.insert(def.name.clone(), def);
                }
                CliMacroOp::Undef(name) => {
                    expander.undef_macro(name);
                }
            }
        }

        // Also honor clients selecting C23 with an initial __STDC_VERSION__
        // override on LangMode::C11. Never infer the dialect from a header.
        expander.lang = config.lang;
        expander.strict_c23 = !config.gnu_extensions
            && (config.lang == LangMode::C23
                || (config.lang == LangMode::C11
                    && expander.active_stdc_version().is_some_and(|v| v >= 202311)));

        Ok(Self {
            cache,
            trigraphs: config.lang == LangMode::C11
                && !config.gnu_extensions
                && !expander.strict_c23,
            search_dirs: config.build_search_table(),
            expander,
            pragma_once_files: FxHashSet::default(),
            identity_paths: FxHashMap::default(),
            if_env: IfEvalEnv::new(config.target, config.lang),
            per_tu_blobs: FxHashMap::default(),
            recorded_includes: Vec::new(),
            seen_include_paths: FxHashSet::default(),
            file_table: SourceFileTable::new(),
            output_tokens: Vec::new(),
        })
    }

    /// `#pragma once` key for the file at `path` with contents `digest` (memoized per TU).
    fn pragma_once_key(
        &mut self,
        path: &Path,
        digest: ContentDigest128,
    ) -> (PathBuf, ContentDigest128) {
        if let Some(identity) = self.identity_paths.get(path) {
            return (identity.clone(), digest);
        }
        let identity = self.cache.file_identity_path(path);
        self.identity_paths
            .insert(path.to_path_buf(), identity.clone());
        (identity, digest)
    }

    fn get_tu_blob(&mut self, path: &Path) -> Result<Arc<VfsBlob>, PreprocError> {
        if let Some(existing) = self.per_tu_blobs.get(path).cloned() {
            return Ok(existing);
        }
        let blob = self.cache.read_blob(path)?;
        self.per_tu_blobs
            .insert(path.to_path_buf(), Arc::clone(&blob));
        Ok(blob)
    }

    fn resolve_include(
        &self,
        spec: &IncludeHeaderSpec,
        is_next: bool,
        current_dir: Option<&Path>,
        current_is_system: bool,
        current_search_idx: Option<usize>,
    ) -> Option<ResolvedInclude> {
        let (header, angled) = match spec {
            IncludeHeaderSpec::Quoted(h) => (h.as_str(), false),
            IncludeHeaderSpec::Angled(h) => (h.as_str(), true),
            IncludeHeaderSpec::Computed(_) => return None,
        };
        if header.is_empty() {
            return None;
        }

        let hdr_path = Path::new(header);
        if hdr_path.is_absolute() {
            if self.cache.file_exists(hdr_path) {
                return Some(ResolvedInclude {
                    path: hdr_path.to_path_buf(),
                    is_system: current_is_system,
                    search_idx: None,
                });
            }
            return None;
        }

        if !is_next {
            // For `#include "file"`, check current file's parent directory first!
            if !angled
                && let Some(parent) = current_dir
            {
                let candidate = parent.join(header);
                if self.cache.file_exists(&candidate) {
                    return Some(ResolvedInclude {
                        path: candidate,
                        is_system: current_is_system,
                        search_idx: None,
                    });
                }
            }

            for (idx, entry) in self.search_dirs.iter().enumerate() {
                if angled && entry.kind == SearchDirKind::Quote {
                    continue;
                }
                let candidate = entry.dir.join(header);
                if self.cache.file_exists(&candidate) {
                    return Some(ResolvedInclude {
                        path: candidate,
                        is_system: entry.kind.is_system(),
                        search_idx: Some(idx),
                    });
                }
            }
            None
        } else {
            // `#include_next`: start strictly after the search entry that yielded the current file!
            let start_idx = if let Some(curr_idx) = current_search_idx {
                curr_idx + 1
            } else if let Some(parent) = current_dir {
                self.search_dirs
                    .iter()
                    .position(|e| e.dir == parent)
                    .map_or(0, |k| k + 1)
            } else {
                0
            };

            for (idx, entry) in self.search_dirs.iter().enumerate().skip(start_idx) {
                if angled && entry.kind == SearchDirKind::Quote {
                    continue;
                }
                let candidate = entry.dir.join(header);
                if self.cache.file_exists(&candidate) {
                    return Some(ResolvedInclude {
                        path: candidate,
                        is_system: entry.kind.is_system(),
                        search_idx: Some(idx),
                    });
                }
            }
            None
        }
    }

    fn push_resolved_header(
        &mut self,
        frame_stack: &mut Vec<ActiveUnitFrame>,
        resolved: &ResolvedInclude,
        caller_file: &str,
        caller_line: u32,
        next_depth: usize,
    ) -> Result<(), PreprocError> {
        if next_depth > MAX_INCLUDE_DEPTH {
            return Err(PreprocError::IncludeDepthExceeded {
                file: caller_file.to_string(),
                line: caller_line,
                max: MAX_INCLUDE_DEPTH,
                header: resolved.path.to_string_lossy().into_owned(),
            });
        }

        let blob = self.get_tu_blob(&resolved.path)?;
        let digest = blob.digest;

        // Record dependency for `-MD` / `-MMD` (deduplicated in discovery order).
        if self.seen_include_paths.insert(resolved.path.clone()) {
            self.recorded_includes.push(IncludedHeader {
                path: resolved.path.clone(),
                is_system: resolved.is_system,
                digest,
            });
        }

        // $O(1)$ `#pragma once` skip (same file AND same contents)!
        let once_key = self.pragma_once_key(&resolved.path, digest);
        if self.pragma_once_files.contains(&once_key) {
            self.cache.record_pragma_once_skip();
            return Ok(());
        }

        let label = resolved.path.to_string_lossy().into_owned();
        let (unit, columns) = self.parse_unit(&blob, &label)?;

        // $O(1)$ classic `#ifndef GUARD_H / #define GUARD_H ... #endif` MIOPT skip!
        if let Some(ref guard_macro) = unit.detected_include_guard
            && self.expander.is_defined(guard_macro)
        {
            self.cache.record_include_guard_skip();
            return Ok(());
        }

        if let Err(ref cond_err) = unit.cond_validation {
            return Err(PreprocError::ConditionalNesting {
                file: label,
                error: cond_err.clone(),
            });
        }

        let file_id = self.file_table.intern(
            &label,
            Some(&resolved.path),
            resolved.is_system,
            Some(digest),
        );

        frame_stack.push(ActiveUnitFrame {
            physical_digest: digest,
            columns,
            unit,
            physical_path: resolved.path.clone(),
            logical_file: label,
            file_id,
            is_system: resolved.is_system,
            search_idx: resolved.search_idx,
            depth: next_depth,
            line_delta: 0,
            active_cond_depth: 0,
            idx: 0,
        });
        Ok(())
    }

    fn expand_code(
        &mut self,
        frame: &ActiveUnitFrame,
        raw_code: &[PpToken],
    ) -> Result<(), PreprocError> {
        let mut saw_pragma_once = false;
        let search_dirs = &self.search_dirs;
        let cache = &self.cache;
        let current_dir = frame.physical_path.parent();
        let mut on_once = || {
            saw_pragma_once = true;
        };
        let mut probe_inc = |spec: &IncludeHeaderSpec, is_next: bool| {
            probe_include_stateless(
                cache,
                search_dirs,
                spec,
                is_next,
                current_dir,
                frame.is_system,
                frame.search_idx,
            )
        };
        let mut exp_ctx = ExpandContext {
            logical_file: &frame.logical_file,
            line_delta: frame.line_delta,
            in_if_expr: false,
            on_pragma_once: &mut on_once,
            has_include: &mut probe_inc,
        };

        // Reserve in the TU buffer itself. Only the final emission applies #line and
        // provenance; nested argument expansions still operate on physical locations.
        self.output_tokens.reserve(raw_code.len());
        let mut force_newline = !self.output_tokens.is_empty();
        self.expander
            .expand_tokens_into(raw_code, &mut exp_ctx, |mut tok| {
                let physical = (tok.line, tok.col);
                tok.col = frame.columns.physical(tok.line, tok.col);
                tok.file_id = frame.file_id;
                tok.line =
                    ((tok.line as i64) + frame.line_delta).clamp(1, i64::from(u32::MAX)) as u32;
                tok.is_system_header = frame.is_system;
                if matches!(
                    tok.kind,
                    PpTokenKind::StringLit(_) | PpTokenKind::CharLit(_)
                ) && let Some(splices) = frame.unit.literal_splices.get(&physical)
                {
                    self.file_table
                        .literal_splices
                        .insert(tok.location(), splices.clone());
                }
                tok.starts_line |= std::mem::take(&mut force_newline);
                self.output_tokens.push(tok);
            })?;
        if saw_pragma_once {
            let once_key = self.pragma_once_key(&frame.physical_path, frame.physical_digest);
            self.pragma_once_files.insert(once_key);
        }
        Ok(())
    }

    fn eval_if_condition(
        &mut self,
        raw_expr: &[PpToken],
        logical_file: &str,
        dir_phys_line: u32,
        line_delta: i64,
        current_dir: Option<&Path>,
        current_is_system: bool,
        current_search_idx: Option<usize>,
    ) -> Result<bool, PreprocError> {
        let eff_line = ((dir_phys_line as i64) + line_delta).max(1) as u32;
        let search_dirs = &self.search_dirs;
        let cache = &self.cache;

        let mut noop_once = || {};
        let mut probe_inc = |spec: &IncludeHeaderSpec, is_next: bool| {
            probe_include_stateless(
                cache,
                search_dirs,
                spec,
                is_next,
                current_dir,
                current_is_system,
                current_search_idx,
            )
        };
        let mut exp_ctx = ExpandContext {
            logical_file,
            line_delta,
            in_if_expr: true,
            on_pragma_once: &mut noop_once,
            has_include: &mut probe_inc,
        };

        let expanded = self.expander.expand_tokens(raw_expr, &mut exp_ctx)?;
        let mut if_env = self.if_env;
        if !if_env.bool_keywords
            && self
                .expander
                .active_stdc_version()
                .is_some_and(|v| v >= 202311)
        {
            if_env.bool_keywords = true;
            if_env.char8_is_unsigned = true;
        }
        let val = eval_if_tokens(&expanded, if_env).map_err(|error| {
            PreprocError::InvalidExpr {
                file: logical_file.to_string(),
                line: eff_line,
                error,
            }
        })?;
        Ok(val.is_truthy())
    }

    /// Iteratively execute `frame_stack` using zero Rust call-stack recursion across `#include`s.
    fn drain_frame_stack(
        &mut self,
        frame_stack: &mut Vec<ActiveUnitFrame>,
    ) -> Result<(), PreprocError> {
        // Only a function-like invocation split by conditional directives needs
        // buffering. Non-conditional directives (including #include) always flush it,
        // so a single, initially unallocated scratch buffer suffices for the stack.
        let mut pending = Vec::new();
        while let Some(top) = frame_stack.last_mut() {
            if top.idx >= top.unit.items.len() {
                if !pending.is_empty() {
                    self.expand_code(top, &pending)?;
                    pending.clear();
                }
                debug_assert_eq!(top.active_cond_depth, 0);
                frame_stack.pop();
                continue;
            }

            let idx = top.idx;
            let unit = Arc::clone(&top.unit);
            match &unit.items[idx] {
                LogicalItem::CodeTokens(toks) => {
                    top.idx += 1;
                    // slice_logical_items coalesces all code up to the next directive.
                    // Expand complete blocks directly from the shared cache.
                    let before_cond = matches!(
                        unit.items.get(top.idx),
                        Some(LogicalItem::Directive { kind, .. }) if kind.as_cond_kind().is_some()
                    );
                    let code = if pending.is_empty() {
                        toks.as_slice()
                    } else {
                        let start = pending.len();
                        pending.extend_from_slice(toks);
                        pending[start].starts_line = true;
                        pending[start].leading_space = true;
                        &pending
                    };
                    if before_cond && has_incomplete_fn_macro_call(code, &self.expander.macros) {
                        if pending.is_empty() {
                            pending.extend_from_slice(toks);
                        }
                    } else {
                        self.expand_code(top, code)?;
                        pending.clear();
                    }
                }
                LogicalItem::Directive {
                    line: dir_phys_line,
                    end_line: dir_end_line,
                    kind,
                    deferred_err,
                } => {
                    let dir_phys_line = *dir_phys_line;
                    let dir_end_line = *dir_end_line;
                    let eff_line = ((dir_phys_line as i64) + top.line_delta).max(1) as u32;
                    // A conditional may skip straight to another directive, without
                    // visiting a code block to complete the buffered invocation.
                    if !pending.is_empty() && kind.as_cond_kind().is_none() {
                        self.expand_code(top, &pending)?;
                        pending.clear();
                    }

                    if let Some(err_msg) = deferred_err {
                        let file_err = top.logical_file.clone();
                        return Err(if matches!(kind, DirectiveKind::Define(_)) {
                            PreprocError::InvalidMacroDef {
                                file: file_err,
                                line: eff_line,
                                message: err_msg.clone(),
                            }
                        } else {
                            PreprocError::InvalidDirective {
                                file: file_err,
                                line: eff_line,
                                message: err_msg.clone(),
                            }
                        });
                    }

                    match kind {
                        DirectiveKind::If(expr) => {
                            let logical_file = top.logical_file.clone();
                            let line_delta = top.line_delta;
                            let parent_dir = top.physical_path.parent().map(Path::to_path_buf);
                            let is_sys = top.is_system;
                            let s_idx = top.search_idx;
                            let taken = self.eval_if_condition(
                                expr,
                                &logical_file,
                                dir_phys_line,
                                line_delta,
                                parent_dir.as_deref(),
                                is_sys,
                                s_idx,
                            )?;
                            if taken {
                                let top = frame_stack.last_mut().unwrap();
                                top.active_cond_depth += 1;
                                top.idx += 1;
                            } else {
                                let mut depth_copy = frame_stack.last().unwrap().active_cond_depth;
                                let next_i = self.advance_untaken_conditional(
                                    &unit,
                                    idx,
                                    &mut depth_copy,
                                    &logical_file,
                                    line_delta,
                                    parent_dir.as_deref(),
                                    is_sys,
                                    s_idx,
                                )?;
                                let top = frame_stack.last_mut().unwrap();
                                top.active_cond_depth = depth_copy;
                                top.idx = next_i;
                            }
                        }
                        DirectiveKind::Ifdef(id) => {
                            if self.expander.is_defined(id) {
                                top.active_cond_depth += 1;
                                top.idx += 1;
                            } else {
                                let logical_file = top.logical_file.clone();
                                let line_delta = top.line_delta;
                                let parent_dir = top.physical_path.parent().map(Path::to_path_buf);
                                let is_sys = top.is_system;
                                let s_idx = top.search_idx;
                                let mut depth_copy = top.active_cond_depth;
                                let next_i = self.advance_untaken_conditional(
                                    &unit,
                                    idx,
                                    &mut depth_copy,
                                    &logical_file,
                                    line_delta,
                                    parent_dir.as_deref(),
                                    is_sys,
                                    s_idx,
                                )?;
                                let top = frame_stack.last_mut().unwrap();
                                top.active_cond_depth = depth_copy;
                                top.idx = next_i;
                            }
                        }
                        DirectiveKind::Ifndef(id) => {
                            if !self.expander.is_defined(id) {
                                top.active_cond_depth += 1;
                                top.idx += 1;
                            } else {
                                let logical_file = top.logical_file.clone();
                                let line_delta = top.line_delta;
                                let parent_dir = top.physical_path.parent().map(Path::to_path_buf);
                                let is_sys = top.is_system;
                                let s_idx = top.search_idx;
                                let mut depth_copy = top.active_cond_depth;
                                let next_i = self.advance_untaken_conditional(
                                    &unit,
                                    idx,
                                    &mut depth_copy,
                                    &logical_file,
                                    line_delta,
                                    parent_dir.as_deref(),
                                    is_sys,
                                    s_idx,
                                )?;
                                let top = frame_stack.last_mut().unwrap();
                                top.active_cond_depth = depth_copy;
                                top.idx = next_i;
                            }
                        }
                        DirectiveKind::Elif(_)
                        | DirectiveKind::Elifdef(_)
                        | DirectiveKind::Elifndef(_)
                        | DirectiveKind::Else => {
                            top.active_cond_depth = top.active_cond_depth.saturating_sub(1);
                            let mut end_idx =
                                unit.cond_jump_table[idx].expect("validated conditional jump");
                            while !matches!(
                                unit.items[end_idx],
                                LogicalItem::Directive {
                                    kind: DirectiveKind::Endif,
                                    ..
                                }
                            ) {
                                end_idx = unit.cond_jump_table[end_idx]
                                    .expect("validated conditional jump");
                            }
                            top.idx = end_idx + 1;
                        }
                        DirectiveKind::Endif => {
                            top.active_cond_depth = top.active_cond_depth.saturating_sub(1);
                            top.idx += 1;
                        }
                        // C23 §6.10.10.1p2. Check only active directives so a
                        // guarded fallback for older implementations is fine.
                        DirectiveKind::Define(MacroDef { name, .. }) | DirectiveKind::Undef(name)
                            if self.expander.strict_c23 && name == "__has_c_attribute" =>
                        {
                            return Err(PreprocError::InvalidDirective {
                                file: top.logical_file.clone(),
                                line: eff_line,
                                message: "cannot define or undefine `__has_c_attribute`".to_string(),
                            });
                        }
                        DirectiveKind::Define(def) => {
                            let logical_file = top.logical_file.clone();
                            top.idx += 1;
                            let mut def_cloned = def.clone();
                            def_cloned.def_file = Arc::from(logical_file.as_str());
                            def_cloned.def_line = eff_line;
                            self.expander
                                .define_macro(def_cloned, &logical_file, eff_line);
                        }
                        DirectiveKind::Undef(name) => {
                            top.idx += 1;
                            self.expander.undef_macro(name);
                        }
                        DirectiveKind::Include { spec, is_next } => {
                            let logical_file = top.logical_file.clone();
                            let line_delta = top.line_delta;
                            let parent_dir = top.physical_path.parent().map(Path::to_path_buf);
                            let is_sys = top.is_system;
                            let s_idx = top.search_idx;
                            let next_depth = top.depth + 1;
                            // Advance caller frame PAST `#include` before pushing child frame!
                            top.idx += 1;

                            let effective_spec = match spec {
                                IncludeHeaderSpec::Computed(raw_toks) => {
                                    let search_dirs = &self.search_dirs;
                                    let cache = &self.cache;
                                    let mut noop = || {};
                                    let mut probe = |s: &IncludeHeaderSpec, n: bool| {
                                        probe_include_stateless(
                                            cache,
                                            search_dirs,
                                            s,
                                            n,
                                            parent_dir.as_deref(),
                                            is_sys,
                                            s_idx,
                                        )
                                    };
                                    let mut exp_ctx = ExpandContext {
                                        logical_file: &logical_file,
                                        line_delta,
                                        in_if_expr: false,
                                        on_pragma_once: &mut noop,
                                        has_include: &mut probe,
                                    };
                                    let expanded =
                                        self.expander.expand_tokens(raw_toks, &mut exp_ctx)?;
                                    extract_header_spec_from_expanded(
                                        &expanded,
                                        &logical_file,
                                        eff_line,
                                    )?
                                }
                                direct => direct.clone(),
                            };

                            let (hdr_name, angled) = match &effective_spec {
                                IncludeHeaderSpec::Quoted(s) => (s.clone(), false),
                                IncludeHeaderSpec::Angled(s) => (s.clone(), true),
                                IncludeHeaderSpec::Computed(_) => unreachable!(),
                            };

                            let resolved = self
                                .resolve_include(
                                    &effective_spec,
                                    *is_next,
                                    parent_dir.as_deref(),
                                    is_sys,
                                    s_idx,
                                )
                                .ok_or_else(|| PreprocError::IncludeNotFound {
                                    file: logical_file.clone(),
                                    line: eff_line,
                                    header: hdr_name,
                                    angled,
                                    is_next: *is_next,
                                })?;

                            self.push_resolved_header(
                                frame_stack,
                                &resolved,
                                &logical_file,
                                eff_line,
                                next_depth,
                            )?;
                        }
                        DirectiveKind::Error(msg) => {
                            return Err(PreprocError::ErrorDirective {
                                file: top.logical_file.clone(),
                                line: eff_line,
                                message: msg.clone(),
                            });
                        }
                        DirectiveKind::Warning(msg) => {
                            let logical_file = top.logical_file.clone();
                            top.idx += 1;
                            self.expander.warnings.push(PreprocWarning {
                                file: logical_file,
                                line: eff_line,
                                kind: crate::macro_expand::WarningKind::WarningDirective,
                                message: msg.clone(),
                            });
                        }
                        DirectiveKind::Line(line_toks) | DirectiveKind::LineMarker(line_toks) => {
                            let standard = matches!(kind, DirectiveKind::Line(_));
                            let logical_file_snapshot = top.logical_file.clone();
                            let line_delta_snapshot = top.line_delta;
                            let parent_dir = top.physical_path.parent().map(Path::to_path_buf);
                            let is_sys = top.is_system;
                            let s_idx = top.search_idx;

                            let expanded = if !standard {
                                line_toks.clone()
                            } else {
                                let search_dirs = &self.search_dirs;
                                let cache = &self.cache;
                                let mut noop = || {};
                                let mut probe = |s: &IncludeHeaderSpec, n: bool| {
                                    probe_include_stateless(
                                        cache,
                                        search_dirs,
                                        s,
                                        n,
                                        parent_dir.as_deref(),
                                        is_sys,
                                        s_idx,
                                    )
                                };
                                let mut exp_ctx = ExpandContext {
                                    logical_file: &logical_file_snapshot,
                                    line_delta: line_delta_snapshot,
                                    in_if_expr: false,
                                    on_pragma_once: &mut noop,
                                    has_include: &mut probe,
                                };
                                self.expander.expand_tokens(line_toks, &mut exp_ctx)?
                            };

                            let (new_line, name, system) = crate::norm::line_control(
                                &expanded, standard, is_sys,
                            )
                            .map_err(|message| PreprocError::InvalidDirective {
                                file: logical_file_snapshot,
                                line: eff_line,
                                message,
                            })?;
                            if let Some(unquoted) = name {
                                top.is_system = system;
                                top.logical_file = unquoted;
                                top.file_id = self.file_table.intern(
                                    &top.logical_file,
                                    Some(&top.physical_path),
                                    top.is_system,
                                    Some(top.physical_digest),
                                );
                            }
                            top.line_delta = (new_line as i64) - ((dir_end_line as i64) + 1);
                            top.idx += 1;
                        }
                        DirectiveKind::PragmaOnce => {
                            top.idx += 1;
                            let physical_path = top.physical_path.clone();
                            let once_key =
                                self.pragma_once_key(&physical_path, top.physical_digest);
                            self.pragma_once_files.insert(once_key);
                        }
                        DirectiveKind::PragmaOther(pragma_toks) => {
                            let pragma_file_id = top.file_id;
                            let pragma_is_sys = top.is_system;
                            top.idx += 1;
                            if !pragma_toks.is_empty() {
                                let mut hash_tok = PpToken::with_provenance(
                                    PpTokenKind::Punct("#".to_string()),
                                    false,
                                    !self.output_tokens.is_empty(),
                                    pragma_file_id,
                                    eff_line,
                                    1,
                                    pragma_is_sys,
                                );
                                hash_tok.pragma_line = true;
                                self.output_tokens.push(hash_tok);
                                let mut kw_tok = PpToken::with_provenance(
                                    PpTokenKind::Ident("pragma".to_string()),
                                    false,
                                    false,
                                    pragma_file_id,
                                    eff_line,
                                    2,
                                    pragma_is_sys,
                                );
                                kw_tok.pragma_line = true;
                                self.output_tokens.push(kw_tok);
                                for (p_idx, mut pt) in pragma_toks.iter().cloned().enumerate() {
                                    if p_idx == 0 {
                                        pt.leading_space = true;
                                    }
                                    pt.starts_line = false;
                                    pt.file_id = pragma_file_id;
                                    pt.line = eff_line;
                                    pt.is_system_header = pragma_is_sys;
                                    pt.pragma_line = true;
                                    self.output_tokens.push(pt);
                                }
                            }
                        }
                        DirectiveKind::Null => {
                            top.idx += 1;
                        }
                        DirectiveKind::Unknown { name } => {
                            return Err(PreprocError::InvalidDirective {
                                file: top.logical_file.clone(),
                                line: eff_line,
                                message: format!("unknown preprocessing directive `#{name}`"),
                            });
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Jump across false `#if*` / `#elif*` branches using `unit.cond_jump_table` until either a
    /// sibling branch evaluates to `true` (entering it and incrementing `active_cond_depth`) or
    /// the closing `#endif` is reached.
    #[allow(clippy::too_many_arguments)]
    fn advance_untaken_conditional(
        &mut self,
        unit: &CachedHeaderUnit,
        opener_idx: usize,
        active_cond_depth: &mut usize,
        logical_file: &str,
        line_delta: i64,
        current_dir: Option<&Path>,
        current_is_system: bool,
        current_search_idx: Option<usize>,
    ) -> Result<usize, PreprocError> {
        let mut next_idx = unit.cond_jump_table[opener_idx].expect("validated conditional jump");
        loop {
            let LogicalItem::Directive {
                line: branch_phys_line,
                ref kind,
                ref deferred_err,
                ..
            } = unit.items[next_idx]
            else {
                unreachable!("jump_table always targets conditional directives");
            };
            let eff_line = ((branch_phys_line as i64) + line_delta).max(1) as u32;

            if let Some(err_msg) = deferred_err {
                return Err(PreprocError::InvalidDirective {
                    file: logical_file.to_string(),
                    line: eff_line,
                    message: err_msg.clone(),
                });
            }

            match kind {
                DirectiveKind::Endif => {
                    return Ok(next_idx + 1);
                }
                DirectiveKind::Else => {
                    *active_cond_depth += 1;
                    return Ok(next_idx + 1);
                }
                DirectiveKind::Elif(expr) => {
                    let taken = self.eval_if_condition(
                        expr,
                        logical_file,
                        branch_phys_line,
                        line_delta,
                        current_dir,
                        current_is_system,
                        current_search_idx,
                    )?;
                    if taken {
                        *active_cond_depth += 1;
                        return Ok(next_idx + 1);
                    }
                    next_idx = unit.cond_jump_table[next_idx].expect("validated conditional jump");
                }
                DirectiveKind::Elifdef(id) => {
                    if self.expander.is_defined(id) {
                        *active_cond_depth += 1;
                        return Ok(next_idx + 1);
                    }
                    next_idx = unit.cond_jump_table[next_idx].expect("validated conditional jump");
                }
                DirectiveKind::Elifndef(id) => {
                    if !self.expander.is_defined(id) {
                        *active_cond_depth += 1;
                        return Ok(next_idx + 1);
                    }
                    next_idx = unit.cond_jump_table[next_idx].expect("validated conditional jump");
                }
                _ => unreachable!("unexpected directive in conditional jump chain"),
            }
        }
    }
}

fn probe_include_stateless(
    cache: &HeaderCache,
    search_dirs: &[SearchDirEntry],
    spec: &IncludeHeaderSpec,
    is_next: bool,
    current_dir: Option<&Path>,
    _current_is_system: bool,
    current_search_idx: Option<usize>,
) -> bool {
    let (header, angled) = match spec {
        IncludeHeaderSpec::Quoted(h) => (h.as_str(), false),
        IncludeHeaderSpec::Angled(h) => (h.as_str(), true),
        IncludeHeaderSpec::Computed(_) => return false,
    };
    if header.is_empty() {
        return false;
    }
    let hdr_path = Path::new(header);
    if hdr_path.is_absolute() {
        return cache.file_exists(hdr_path);
    }

    if !is_next {
        if !angled
            && let Some(parent) = current_dir
            && cache.file_exists(&parent.join(header))
        {
            return true;
        }
        for entry in search_dirs {
            if angled && entry.kind == SearchDirKind::Quote {
                continue;
            }
            if cache.file_exists(&entry.dir.join(header)) {
                return true;
            }
        }
        false
    } else {
        let start_idx = if let Some(curr_idx) = current_search_idx {
            curr_idx + 1
        } else if let Some(parent) = current_dir {
            search_dirs
                .iter()
                .position(|e| e.dir == parent)
                .map_or(0, |k| k + 1)
        } else {
            0
        };
        for entry in search_dirs.iter().skip(start_idx) {
            if angled && entry.kind == SearchDirKind::Quote {
                continue;
            }
            if cache.file_exists(&entry.dir.join(header)) {
                return true;
            }
        }
        false
    }
}

fn has_incomplete_fn_macro_call(pending: &[PpToken], macros: &MacroTable) -> bool {
    if pending.is_empty() {
        return false;
    }
    // Check if trailing identifier is a function-like macro waiting for `(` on a subsequent line.
    if let Some(last_id) = pending.last().and_then(PpToken::as_ident)
        && matches!(
            macros.get(last_id).map(|m| &m.kind),
            Some(MacroKind::FunctionLike { .. })
        )
    {
        return true;
    }
    // Check if a function-like macro invocation currently has unclosed `(`.
    let mut i = 0;
    while i < pending.len() {
        if let Some(id) = pending[i].as_ident()
            && matches!(
                macros.get(id).map(|m| &m.kind),
                Some(MacroKind::FunctionLike { .. })
            )
            && pending.get(i + 1).is_some_and(|t| t.is_punct("("))
        {
            let mut depth = 0usize;
            for tok in &pending[i + 1..] {
                if tok.is_punct("(") {
                    depth += 1;
                } else if tok.is_punct(")") {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        break;
                    }
                }
            }
            if depth > 0 {
                return true;
            }
        }
        i += 1;
    }
    false
}
