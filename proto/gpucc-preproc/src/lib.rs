//! `gpucc-preproc` — Parallel Algebraic C11 / C++20 / GNU / CUDA Preprocessor & 128-Bit
//! Content-Hashed VFS Header Cache.
//!
//! Modules:
//! 1. [`cond_dyck`]: Explicitly associative Conditional Directive Monoid ([`CondMaskMonoid`]) with
//!    multi-threaded parallel prefix scan ([`parallel_cond_prefix_scan`]) and `O(1)` dead-branch
//!    jump-table construction.
//! 2. [`expr_eval`]: Full 64-bit C11 / C++20 `#if` / `#elif` constant-expression parser and
//!    short-circuiting evaluator (`defined`, `__has_include`, `__has_builtin`, `&&`, `||`, `?:`,
//!    character literals, digit separators `1'000`, hex/binary/octal/unsigned literals).
//! 3. [`macro_expand`]: Phase 2+3 line-splicing/comment-stripping/raw-string lexer and C11
//!    §6.10.3.4 blue-paint (hide-set) macro expander supporting variadics, GNU `args...`,
//!    C++20 `__VA_OPT__`, GNU `, ## __VA_ARGS__` comma elision, `#param` stringification,
//!    `lhs ## rhs` placemarker pasting, `__FILE__`, `__LINE__`, `__COUNTER__`, and `_Pragma`.
//! 4. [`include_cache`]: 5-tier GCC/Clang include search (`""`, `-iquote`, `-I`, `-isystem`,
//!    `-idirafter`), `#include_next`, `-include`, `-D`/`-U`, `-nostdinc`, `-MD`/`-MMD` dependency
//!    tracking, and thread-safe 128-bit content-hashed [`HeaderCache`] with `$O(1)$` `#pragma once`
//!    and `#ifndef GUARD_H` Multiple-Include Optimization (MIOPT).
//! 5. [`predefs`]: Configurable [`PreprocTarget`] (`AArch64Linux`, `X86_64Linux`, `Nvptx64`) and
//!    [`LangMode`] (`C11`, `Cxx17`, `Cxx20`, `CudaHost`, `CudaDevice`) predefined LP64 & CUDA macros.

#![forbid(unsafe_code)]

pub mod cond_dyck;
pub mod expr_eval;
pub mod include_cache;
pub mod macro_expand;
pub mod predefs;

pub use cond_dyck::{
    BranchKind, CondDirective, CondDirectiveKind, CondError, CondMaskMonoid, PopReq, PushFrame,
    build_cond_jump_table, parallel_cond_prefix_scan, parallel_cond_reduce,
    sequential_cond_prefix_scan,
};
pub use expr_eval::{
    ExprError, IntVal, eval_if_tokens, is_known_builtin, parse_char_literal, parse_int_literal,
};
pub use include_cache::{
    CachedHeaderUnit, CliMacroOp, HeaderCache, HeaderCacheStats, IncludedHeader,
    MAX_INCLUDE_DEPTH, PreprocConfig, PreprocOutput, Preprocessor, SearchDirEntry, SearchDirKind,
};
pub use macro_expand::{
    DirectiveKind, ExpandContext, HideSet, IncludeHeaderSpec, LogicalItem, MAX_EXPANSION_TOKENS,
    MacroDef, MacroExpander, MacroKind, PpToken, PpTokenKind, PreprocError, PreprocWarning,
    WarningKind, lex_tokens_from_str, make_c_string_literal, parse_cli_define,
    render_tokens_to_text, slice_logical_items, stringify_tokens,
};
pub use predefs::{
    LangMode, PreprocTarget, build_predefined_macros, normalize_cuda_arch_value,
};
pub use gpucc_driver::{ContentDigest128, ContentHashedVfs};
