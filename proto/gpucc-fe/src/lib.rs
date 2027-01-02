//! GNU C, C++ and CUDA frontend, from expanded tokens or source to optimized MIR.
//!
//! [`normalize_token_stream`] borrows expanded preprocessing tokens. The [`compile_pipeline`]
//! entry points parse normalized source, monomorphize HIR and lower it to MIR.

#![forbid(unsafe_code)]

pub mod c99_ext;
pub mod cir_fe;
pub mod cuda_abi;
#[path = "cxx/mod.rs"]
pub mod cxx_frontend;
pub mod dyck;
pub mod expr_ansv;
pub mod gnu_norm;
pub mod hir;
pub mod itanium_mangle;
pub mod layout_euler;
pub mod lexer;
pub mod locations;
pub mod lower_mir;
pub mod simd;

use gpucc_algebra::ComputeBackend;
use gpucc_ir::mir::{MirModule, SplitMirModules, split_host_device};
use gpucc_ir::{FrontendOptions, MirPipeline, TargetArch};
use gpucc_preproc::{PpToken, PreprocTokenStream, SourceFileTable};
use std::borrow::Cow;
use std::path::Path;

use gnu_norm::NormalizedIrSource;
use hir::HirModule;
use locations::SourceMap;
use lower_mir::lower_hir_to_mir;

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
    /// Use a suffix understood by the frontend even for stdin, `-x`, `.i`, `.ii` and `.cui`.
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

/// Complete lowered IR bundle across HIR, unified MIR, and Host/Device split MIR.
#[derive(Clone, Debug)]
pub struct CompiledPipeline {
    pub hir: HirModule,
    pub mir: MirModule,
    pub split: SplitMirModules,
}

impl CompiledPipeline {
    /// Discard the frontend's type tables and HIR without cloning either MIR representation.
    pub fn into_mir_pipeline(self) -> MirPipeline {
        MirPipeline {
            mir: self.mir,
            split: self.split,
        }
    }
}

/// Run the full 5-pass algebraic frontend + HIR monomorphizer + MIR SSA optimizer + Host/Device split.
///
/// This target-neutral entry point uses the default language options (signed plain `char`). Use
/// [`compile_pipeline_for_target`] when the IR will be emitted for one specific target so that
/// ABI-dependent C semantics (plain `char` signedness) match that target's system compiler.
pub fn compile_pipeline<B: ComputeBackend>(
    sources: &[(&str, &str)],
    backend: &B,
) -> Result<CompiledPipeline, String> {
    compile_pipeline_with_options(sources, backend, &FrontendOptions::default())
}

/// [`compile_pipeline`] specialised to `target`'s C ABI (e.g. unsigned plain `char` on AArch64).
pub fn compile_pipeline_for_target<B: ComputeBackend>(
    sources: &[(&str, &str)],
    target: TargetArch,
    backend: &B,
) -> Result<CompiledPipeline, String> {
    compile_pipeline_with_options(sources, backend, &target.frontend_options())
}

/// [`compile_pipeline`] with explicit target-ABI language options.
pub fn compile_pipeline_with_options<B: ComputeBackend>(
    sources: &[(&str, &str)],
    backend: &B,
    options: &FrontendOptions,
) -> Result<CompiledPipeline, String> {
    let (use_cxx, prelexed) = cxx_frontend::classify_and_prelex(sources, backend);
    let hir = if use_cxx {
        cxx_frontend::lower_cxx_sources_to_hir_prelexed_with_options(
            sources,
            prelexed.as_deref(),
            backend,
            options,
        )?
    } else {
        hir::lower_sources_to_hir_prelexed(sources, prelexed.as_deref(), backend, options)?
    };
    let mir = lower_hir_to_mir(&hir, backend);
    let split = split_host_device(&mir);
    Ok(CompiledPipeline { hir, mir, split })
}
