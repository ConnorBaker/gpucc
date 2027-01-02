//! One normalized source per wave lane. Only the source map and original
//! spellings are owned here; token, delimiter and expression columns stay in
//! `ParseWave` through the last parallel Stage 3 borrower.
use super::*;
use gpucc_algebra::ParseTuView;
use gpucc_driver::LanguageStandard;
use gpucc_fe::cir_fe::{FrontendLangOpts, Standard, parse_tu_with_backend};
use gpucc_fe::gnu_norm::{normalize_parse_stream, normalize_parse_text};
use gpucc_hal::ParseWave;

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
        if tu.kind.is_assembly() {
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
    // C++ and CUDA, as well as C containing goto or asm, migrate in W-06c.
    // Never retry a rejected CIR translation with the old parser.
    pub fn uses_cir(self, tu: &PreprocessedTuEntry) -> bool {
        if tu.is_cxx || tu.kind.is_assembly() {
            return false;
        }
        !self.view.tokens.iter().any(|t| {
            let offset = t.offset as usize;
            let s = &self.view.source[offset..offset + t.len as usize];
            if matches!(s, b"goto" | b"asm" | b"__asm__" | b"__asm") {
                return true;
            }
            if !s.contains(&b'\\') {
                return false;
            }
            let w = String::from_utf8_lossy(s)
                .replace("\\\n", "")
                .replace("\\\r\n", "");
            matches!(w.as_str(), "goto" | "asm" | "__asm__" | "__asm")
        })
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
