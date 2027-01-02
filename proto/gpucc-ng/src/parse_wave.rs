//! One normalized source per wave lane. Only the source map and original
//! spellings are owned here; token, delimiter and expression columns stay in
//! `ParseWave` through the last parallel Stage 3 borrower.
use super::*;
use gpucc_algebra::ParseTuView;
use gpucc_driver::LanguageStandard;
use gpucc_fe::cir_fe::{FrontendLangOpts, Standard, parse_tu_with_backend};
use gpucc_fe::gnu_norm::{normalize_parse_stream, normalize_parse_text};
use gpucc_hal::ParseWave;

/// Translation phase 1 precedes splicing, directives, comments and even
/// quoted literals. Do this at ingestion, never in the dialect-neutral
/// physical ParseWave oracle (C23 and GNU modes leave trigraphs alone).
pub(crate) fn phase_one(bytes: &[u8], standard: Standard) -> Result<Option<String>, String> {
    if !matches!(
        standard,
        Standard::C89 | Standard::C95 | Standard::C99 | Standard::C11 | Standard::C17
    ) || !bytes.windows(2).any(|w| w == b"??")
    {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if let [b'?', b'?', third, ..] = &bytes[i..]
            && let Some(idx) = b"=/'()!<>-".iter().position(|c| c == third)
        {
            out.push(b"#\\^[]|{}~"[idx]);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map(Some).map_err(|e| e.to_string())
}

pub(crate) struct WaveInput {
    pub source: String,
    map: Option<SourceMap<'static>>,
}

#[derive(Clone, Copy)]
pub(crate) struct WaveTu<'a> {
    pub view: ParseTuView<'a>,
    input: &'a WaveInput,
}

impl WaveInput {
    pub fn prepare(tu: &PreprocessedTuEntry, clock: &PhaseClock) -> Result<Self, String> {
        if tu.kind.is_assembly() || tu.is_cxx {
            return Ok(Self {
                source: String::new(),
                map: None,
            });
        }
        let _phase = clock.start(Phase::TokenNorm);
        let (source, map) = match &tu.preproc_tokens {
            Some(stream) => normalize_parse_stream(stream)?,
            None => normalize_parse_text(&tu.raw_preproc_text, &tu.path.to_string_lossy())?,
        };
        // Reject an oversized source in the per-request panic/error boundary,
        // before it can poison an otherwise valid batch at the HAL boundary.
        if source.len() > gpucc_vk::VulkanComputeEngine::MAX_PARSE_TU_BYTES {
            return Err(format!("parse TU too large: {}", tu.path.display()));
        }
        Ok(Self {
            source,
            map: Some(map),
        })
    }
    pub fn lane<'a>(&'a self, wave: &'a ParseWave, idx: usize) -> Result<WaveTu<'a>, String> {
        let cols = wave.tu(idx).ok_or("missing TU in parse wave")?;
        Ok(WaveTu {
            input: self,
            view: ParseTuView {
                source: self.source.as_bytes(),
                tokens: cols.tokens,
                depth: cols.depth,
                match_idx: cols.match_idx,
                parent_open: cols.parent_open,
                nodes: cols.nodes,
            },
        })
    }
}
impl WaveTu<'_> {
    // Explicit migration boundary, shared by local and resident -c. The HIR
    // frontend still owns inline assembly, dynamic allocation, target-specific
    // header intrinsics and the following builtins. Never retry a CIR error.
    pub fn uses_cir(self, tu: &PreprocessedTuEntry) -> bool {
        if tu.is_cxx || tu.kind.is_assembly() {
            return false;
        }
        use gpucc_algebra::token_kind as k;
        let tokens = self.view.tokens;
        let spelling = |i: usize| {
            let t = tokens[i];
            let start = t.offset as usize;
            let s = &self.view.source[start..start + t.len as usize];
            let word = String::from_utf8_lossy(s);
            if s.contains(&b'\\') {
                std::borrow::Cow::Owned(word.replace("\\\n", "").replace("\\\r\n", ""))
            } else {
                word
            }
        };
        let declaration_prefix = |mut i: usize| {
            while i > 0
                && matches!(
                    spelling(i - 1).as_ref(),
                    "*" | "const" | "volatile" | "restrict"
                )
            {
                i -= 1;
            }
            if i > 0 && tokens[i - 1].kind == 44 {
                // Subsequent declarator, as in `int i=1, buf[n];`. Skip
                // nested groups via the wave parent rather than scanning
                // back through the contents of calls and subscripts.
                let parent = self.view.parent_open[i - 1];
                if parent == gpucc_algebra::frontend::NONE
                    || tokens[parent as usize].kind != k::LBRACE
                {
                    return false;
                }
                let mut j = i - 1;
                while j > 0 && self.view.parent_open[j - 1] == parent && tokens[j - 1].kind != 59 {
                    j = match tokens[j - 1].kind {
                        k::RPAREN | k::RBRACKET => (self.view.match_idx[j - 1] as usize).min(j - 1),
                        k::RBRACE => break,
                        _ => j - 1,
                    };
                }
                i = j + 1;
            }
            i > 0
                && (tokens[i - 1].kind == k::IDENT
                    || matches!(
                        spelling(i - 1).as_ref(),
                        "int"
                            | "long"
                            | "short"
                            | "float"
                            | "double"
                            | "char"
                            | "unsigned"
                            | "signed"
                            | "_Bool"
                            | "bool"
                    ))
        };
        for (i, token) in tokens.iter().enumerate() {
            if token.kind == k::LBRACKET && i >= 2 && tokens[i - 1].kind == k::IDENT {
                let end = self.view.match_idx[i] as usize;
                // A non-literal one-dimensional bound in a block declaration
                // may be a VLA. Never retry a failed constant evaluation.
                if end < tokens.len()
                    && end > i + 1
                    && self.view.parent_open[i] != gpucc_algebra::frontend::NONE
                    && matches!(
                        tokens.get(end + 1).map(|t| t.kind),
                        Some(59 | 44 | k::RPAREN)
                    )
                    && tokens[i + 1..end].iter().any(|t| t.kind == k::IDENT)
                    && declaration_prefix(i - 1)
                {
                    return false;
                }
            }
            if token.kind != k::IDENT && token.flags & gpucc_algebra::GpuToken::KEYWORD == 0 {
                continue;
            }
            let word = spelling(i);
            let w = word.as_ref();
            if matches!(
                w,
                "goto"
                    | "asm"
                    | "__asm__"
                    | "__asm"
                    | "__arm_data512_t"
                    | "__Float32x4_t"
                    | "__Float64x2_t"
                    | "__SVFloat32_t"
                    | "__SVFloat64_t"
                    | "__SVBool_t"
            ) || w.starts_with("__gpucc_v128_")
                || w.starts_with("__builtin_aarch64_")
                || w.strip_prefix("__builtin_").is_some_and(|b| {
                    matches!(
                        b,
                        "alloca"
                            | "alloca_with_align"
                            | "frame_address"
                            | "return_address"
                            | "tgmath"
                            | "memcmp"
                            | "strlen"
                            | "strcmp"
                            | "strncmp"
                            | "strcpy"
                            | "strncpy"
                            | "strchr"
                            | "strrchr"
                            | "malloc"
                            | "calloc"
                            | "realloc"
                            | "free"
                            | "exit"
                            | "fpclassify"
                            | "isnormal"
                            | "isinf_sign"
                            | "inff128"
                            | "isinf"
                            | "isinff"
                            | "isinfl"
                    ) || matches!(
                        b.trim_end_matches(['f', 'l']),
                        "isnan" | "isfinite" | "finite" | "signbit"
                    )
                })
            {
                return false;
            }
        }
        true
    }
    pub fn compile<B: ComputeBackend>(
        self,
        tu: &PreprocessedTuEntry,
        target: IrTargetArch,
        fe_opts: &FrontendOptions,
        backend: &B,
        clock: &PhaseClock,
    ) -> Result<MirPipeline, String> {
        let _frontend = clock.start(Phase::FrontendMir);
        let mut opts = FrontendLangOpts::c(target, tu.standard);
        opts.char_is_unsigned = fe_opts.char_is_unsigned;
        let parsed =
            parse_tu_with_backend(self.view, opts, backend).map_err(|e| match &self.input.map {
                Some(map) => map.annotate_ir_error(&self.input.source, e),
                None => e,
            })?;
        parsed.lower(backend)
    }
}

pub(crate) fn standard(dialect: Option<LanguageStandard>) -> Standard {
    use LanguageStandard as L;
    match dialect {
        Some(L::C89) => Standard::C89,
        Some(L::Gnu89) => Standard::Gnu89,
        Some(L::C95) => Standard::C95,
        Some(L::C99) => Standard::C99,
        Some(L::Gnu99) => Standard::Gnu99,
        Some(L::C11) => Standard::C11,
        Some(L::Gnu11) => Standard::Gnu11,
        Some(L::C17) => Standard::C17,
        Some(L::C23) => Standard::C23,
        Some(L::Gnu23) => Standard::Gnu23,
        _ => Standard::Gnu17,
    }
}
