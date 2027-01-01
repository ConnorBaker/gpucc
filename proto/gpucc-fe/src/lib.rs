//! Prepare GNU C, C++ and CUDA translation units for `gpucc-ir`.
//!
//! [`normalize_token_stream`] borrows the expanded preprocessing tokens directly. Only the
//! normalized source consumed by the IR frontend is rendered; `-E` is a separate driver action.

#![forbid(unsafe_code)]

pub mod gnu_norm;
mod locations;

use std::borrow::Cow;
use std::path::Path;

use gpucc_ir::TargetArch;
use gpucc_preproc::{PpToken, PreprocTokenStream, SourceFileTable};

pub use gnu_norm::{NormalizedIrSource, normalize_gnu_c_source};
pub use locations::SourceMap;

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
        gnu_norm::normalize(
            tokens,
            self.language,
            self.target == TargetArch::AArch64,
            false,
            None,
        )
    }

    /// Lex already-preprocessed *text* once (for input files such as `.i` and `.ii`).
    pub fn normalize_text(self, text: &str, label: &str) -> Result<NormalizedIrSource, String> {
        let (tokens, _) = gnu_norm::lex_preprocessed_text(text, label)?;
        gnu_norm::normalize(
            &tokens,
            self.language,
            self.target == TargetArch::AArch64,
            true,
            None,
        )
    }

    /// Like [`Self::normalize_text`], retaining locations for compiler diagnostics, including
    /// `#line` directives and GCC-style linemarkers in `.i` / `.ii` / `.cui` inputs.
    pub fn normalize_text_with_map(
        self,
        text: &str,
        label: &str,
    ) -> Result<(NormalizedIrSource, SourceMap<'static>), String> {
        let (tokens, files) = gnu_norm::lex_preprocessed_text(text, label)?;
        self.normalize_with_map(&tokens, Cow::Owned(files), true)
    }

    /// Like [`normalize_token_stream`], retaining locations for compiler diagnostics.
    pub fn normalize_stream_with_map(
        self,
        stream: &PreprocTokenStream,
    ) -> Result<(NormalizedIrSource, SourceMap<'_>), String> {
        self.normalize_with_map(stream.as_slice(), Cow::Borrowed(&stream.files), false)
    }

    fn normalize_with_map<'a>(
        self,
        tokens: &[PpToken],
        files: Cow<'a, SourceFileTable>,
        from_text: bool,
    ) -> Result<(NormalizedIrSource, SourceMap<'a>), String> {
        let mut map = SourceMap::new(files);
        let norm = gnu_norm::normalize(
            tokens,
            self.language,
            self.target == TargetArch::AArch64,
            from_text,
            Some(&mut map),
        )?;
        Ok((norm, map))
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
