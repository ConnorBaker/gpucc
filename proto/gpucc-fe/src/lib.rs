//! Prepare GNU C, C++ and CUDA translation units for `gpucc-ir`.
//!
//! [`normalize_token_stream`] borrows the expanded preprocessing tokens directly. Only the
//! normalized source consumed by the IR frontend is rendered; `-E` is a separate driver action.

#![forbid(unsafe_code)]

pub mod gnu_norm;

use std::path::Path;

use gpucc_ir::TargetArch;
use gpucc_preproc::{PpToken, PreprocTokenStream};

pub use gnu_norm::{NormalizedIrSource, normalize_gnu_c_source};

/// The resolved source language, independent of the file extension (e.g. `-x c++ foo.c`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Language {
    C,
    Cxx,
    Cuda,
}

/// Language and target ABI of one translation unit.
#[derive(Debug, Clone, Copy)]
pub struct NormalizeOptions {
    pub language: Language,
    pub target: TargetArch,
}

impl NormalizeOptions {
    /// Use a suffix understood by the IR frontend even for stdin, `-x`, `.i`, `.ii` and `.cui`.
    pub fn ir_filename(self, path: &Path) -> String {
        let stem = path
            .file_stem()
            .unwrap_or_else(|| "tu".as_ref())
            .to_string_lossy();
        let extension = match self.language {
            Language::C => "c",
            Language::Cxx => "cpp",
            Language::Cuda => "cu",
        };
        format!("{stem}.{extension}")
    }

    /// Normalize expanded tokens when only the token slice is available.
    pub fn normalize_tokens(self, tokens: &[PpToken]) -> Result<NormalizedIrSource, String> {
        gnu_norm::normalize_tokens_for_ir_with_arch(
            tokens,
            self.language != Language::C,
            self.target == TargetArch::AArch64,
        )
    }

    /// Lex already-preprocessed *text* once (for input files such as `.i` and `.ii`).
    pub fn normalize_text(self, text: &str, label: &str) -> Result<NormalizedIrSource, String> {
        let tokens = gnu_norm::lex_preprocessed_text(text, label, self.language == Language::Cuda)?;
        self.normalize_tokens(&tokens)
    }
}

/// Prepare a preprocessed translation unit without serializing or re-lexing it. The stream
/// (including its file table, token locations, pragma markers and spacing) stays intact.
pub fn normalize_token_stream(
    stream: &PreprocTokenStream,
    opts: NormalizeOptions,
) -> Result<NormalizedIrSource, String> {
    opts.normalize_tokens(stream.as_slice())
}
