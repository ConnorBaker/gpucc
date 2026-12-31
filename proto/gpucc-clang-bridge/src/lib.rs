//! `gpucc-clang-bridge` — Zero-Dependency Parallel Clang C11/C++20/CUDA AST-to-MIR Bridge.
//!
//! Bridges unwrapped `clang++ -Xclang -ast-dump=json -fsyntax-only` directly into `gpucc-ir`'s
//! 16-byte columnar `MirModule` optimizer, Pass 5 liveness register allocator, and native
//! `EM_AARCH64` / `EM_X86_64` / `PTX 8.0` backends, plus `gpucc-driver`'s `.nv_fatbin` packager:
//! - **`json_arena`**: Explicit-stack zero-copy/arena JSON parser safe for multi-megabyte,
//!   deeply nested C++20 template AST dumps.
//! - **`clang_invoke`**: Automatic unwrapped `clang++` & Nix `-isystem` header discovery with
//!   C11, C++20, and zero-SDK synthetic-prelude single-source CUDA `.cu` support.
//! - **`ast_to_mir`**: Full C++20 template specialization, `if constexpr`, `constexpr`, classes,
//!   constructors, operator overloads, references, lambdas, CUDA kernels, and parallel cross-TU
//!   `STB_WEAK` template deduplication.

#![forbid(unsafe_code)]

pub mod ast_to_mir;
pub mod clang_invoke;
pub mod json_arena;

pub use ast_to_mir::{
    BatchDeduplicationStats, BatchMirResult, ClangType, CtorInfo, FieldInfo, RecordId, RecordInfo,
    compile_batch_to_artifacts, emit_mir_for_target, lower_batch_to_per_tu_mir, lower_file_to_mir,
    parse_clang_qual_type,
};
pub use clang_invoke::{
    ClangAstConfig, NIX_CACHED_CLANGXX, SYNTHETIC_CUDA_PRELUDE, SourceDialect,
    build_clang_ast_args, collect_header_dependencies, discover_clang_binary,
    invoke_clang_ast_json,
    is_system_or_synthetic_header,
};
pub use json_arena::{
    DEFAULT_MAX_JSON_DEPTH, JsonArena, JsonNode, JsonNodeId, JsonParseError, StrRef,
};
