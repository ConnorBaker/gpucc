//! `gpucc-preproc` — Parallel Algebraic C11 / C++20 / GNU / CUDA Preprocessor & 128-Bit
//! Content-Hashed VFS Header Cache.
//!
//! Modules:
//! 1. [`cond_dyck`]: Explicitly associative Conditional Directive Monoid ([`CondMaskMonoid`]) with
//!    multi-threaded parallel prefix scan ([`parallel_cond_prefix_scan`]) and `O(1)` dead-branch
//!    jump-table construction.
//! 2. [`expr_eval`]: Full 64-bit C11 / C++20 `#if` / `#elif` constant-expression parser and
//!    short-circuiting evaluator (`defined`, `__has_include`, `__has_builtin`,
//!    `__has_c_attribute`, `__has_cpp_attribute`, `__has_attribute`, `&&`, `||`, `?:`, target-typed
//!    character literals ([`IfEvalEnv`]), digit separators `1'000`, hex/binary/octal/unsigned literals).
//! 3. [`macro_expand`]: Phase 2+3 line-splicing/comment-stripping/raw-string lexer and C11
//!    §6.10.3.4 blue-paint macro expander with GCC / Clang active-expansion-stack rescanning,
//!    supporting variadics, GNU `args...`, C++20 `__VA_OPT__`, GNU `, ## __VA_ARGS__` comma
//!    elision, `#param` stringification, `lhs ## rhs` placemarker pasting, digraphs `%:` /
//!    `%:%:`, `__FILE__`, `__LINE__`, `__COUNTER__`, and `_Pragma` (operand macro-expanded,
//!    emitted as an own-line `#pragma`).
//! 4. [`include_cache`]: 5-tier GCC/Clang include search (`""`, `-iquote`, `-I`, `-isystem`,
//!    `-idirafter`), `#include_next`, `-include`, `-D`/`-U`, `-nostdinc`, `-MD`/`-MMD` dependency
//!    tracking, and thread-safe 128-bit content-hashed [`HeaderCache`] with `$O(1)$` `#pragma once`
//!    (keyed per TU by file identity and content) and `#ifndef GUARD_H` Multiple-Include
//!    Optimization (MIOPT). Default system include directories are probed on the host
//!    ([`default_builtin_system_dirs`]).
//! 5. [`predefs`]: Configurable [`PreprocTarget`] (`AArch64Linux`, `X86_64Linux`, `Nvptx64`) and
//!    [`LangMode`] (`C11`, `C23`, `Cxx17`, `Cxx20`, `CudaHost`, `CudaDevice`) predefined LP64 &
//!    CUDA macros, with the CUDA toolkit version and GNU / strict-ISO dialect set through
//!    [`PredefOptions`].
//! 6. [`norm`]: Direct GNU token normalization into padded [`NormalizedSourceBuffer`]s and
//!    byte-offset source maps for GPU parse waves.

#![forbid(unsafe_code)]

pub mod builtin_headers;
pub mod cond_dyck;
pub mod expr_eval;
pub mod include_cache;
pub mod macro_expand;
pub mod norm;
pub mod predefs;

pub use norm::{
    ByteSourceMap, NormalizedSourceBuffer, normalize_preprocessed_text, normalize_token_stream,
    normalize_tokens,
};

pub use builtin_headers::{
    BUILTIN_HEADER_NAMES, BUILTIN_RESOURCE_DIR, lookup_builtin_header, lookup_builtin_virtual_path,
};

pub use cond_dyck::{
    BranchKind, CondDirective, CondDirectiveKind, CondError, CondMaskMonoid, PopReq, PushFrame,
    build_cond_jump_table, parallel_cond_prefix_scan, parallel_cond_reduce,
    sequential_cond_prefix_scan,
};
pub use expr_eval::{
    ExprError, IfEvalEnv, IntVal, eval_if_tokens, has_c_attribute_value, has_cpp_attribute_value,
    has_gnu_attribute_value, is_known_builtin, is_known_gnu_attribute, parse_char_literal,
    parse_int_literal,
};
pub use gpucc_driver::{ContentDigest128, ContentHashedVfs};
pub use include_cache::{
    BatchTuJob, BatchTuSource, CachedHeaderUnit, CliMacroOp, HeaderCache, HeaderCacheStats,
    IncludedHeader, MAX_INCLUDE_DEPTH, PreprocConfig, PreprocOutput, PreprocTokenStream,
    Preprocessor, SearchDirEntry, SearchDirKind, SourceFileEntry, SourceFileTable,
    default_builtin_system_dirs, preprocess_batch, preprocess_tokens_batch,
};
pub use macro_expand::{
    DirectiveKind, ExpandContext, FileId, HideSet, IncludeHeaderSpec, LogicalItem,
    MAX_EXPANSION_TOKENS, MacroDef, MacroExpander, MacroKind, MacroTable, PpToken, PpTokenKind,
    PreprocError, PreprocWarning, TokenLocation, WarningKind, dump_macros_dm, format_macro_def_dm,
    lex_tokens_from_str, make_c_string_literal, parse_cli_define, render_tokens_to_text,
    slice_logical_items, stringify_tokens, tokens_would_fuse,
};
pub use predefs::{
    DEFAULT_CUDA_VERSION, LangMode, PredefOptions, PreprocTarget, UtcCivilTimestamp,
    build_predefined_macros, build_predefined_macros_with, normalize_cuda_arch_value,
    resolve_source_date_epoch,
};
pub use rustc_hash::{FxHashMap, FxHashSet};
