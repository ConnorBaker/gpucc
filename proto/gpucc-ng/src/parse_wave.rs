//! One normalized source per wave lane. Only the source map and original
//! spellings are owned here; token, delimiter and expression columns stay in
//! `ParseWave` through the last parallel Stage 3 borrower.
use super::*;
use gpucc_algebra::ParseTuView;
use gpucc_driver::LanguageStandard;
use gpucc_fe::cir_fe::{FrontendLangOpts, Standard, parse_normalized_tu};
use gpucc_hal::ParseWave;
use gpucc_preproc::{
    LangMode, PreprocTarget,
    norm::{ByteSourceMap, NormalizedSourceBuffer, normalize_preprocessed_text},
};

pub(crate) struct WaveInput(Option<NormalizedSourceBuffer>);

#[derive(Clone, Copy)]
pub(crate) struct WaveTu<'a> {
    view: ParseTuView<'a>,
    input: &'a WaveInput,
}

impl WaveInput {
    pub fn prepare(tu: &mut PreprocessedTuEntry, clock: &PhaseClock) -> Result<Self, String> {
        if tu.kind.is_assembly() || tu.is_cxx {
            return Ok(Self(None));
        }
        let _phase = clock.start(Phase::TokenNorm);
        let lang = if matches!(tu.standard, Standard::C23 | Standard::Gnu23) {
            LangMode::C23
        } else {
            LangMode::C11
        };
        let target = tu.preproc_target;
        let buf = if let Some(stream) = tu.preproc_tokens.take() {
            stream.into_normalized_buffer(lang, target)?
        } else {
            let raw = std::mem::take(&mut tu.raw_preproc_text);
            let translated = matches!(
                tu.standard,
                Standard::C89 | Standard::C95 | Standard::C99 | Standard::C11 | Standard::C17
            )
            .then(|| gpucc_preproc::include_cache::replace_trigraphs(raw.as_bytes()))
            .flatten();
            let text = std::str::from_utf8(translated.as_deref().unwrap_or(raw.as_bytes()))
                .map_err(|e| e.to_string())?;
            normalize_preprocessed_text(text, &tu.path.to_string_lossy(), lang, target)?
        };
        if buf.as_bytes().len() > gpucc_vk::VulkanComputeEngine::MAX_PARSE_TU_BYTES {
            return Err(format!("parse TU too large: {}", tu.path.display()));
        }
        Ok(Self(Some(buf)))
    }
    pub fn as_bytes(&self) -> &[u8] {
        self.0
            .as_ref()
            .map_or(&[], NormalizedSourceBuffer::as_bytes)
    }
    pub fn lane<'a>(&'a self, wave: &'a ParseWave, idx: usize) -> Result<WaveTu<'a>, String> {
        let cols = wave.tu(idx).ok_or("missing TU in parse wave")?;
        Ok(WaveTu {
            input: self,
            view: ParseTuView {
                source: self.as_bytes(),
                tokens: cols.tokens,
                depth: cols.depth,
                match_idx: cols.match_idx,
                parent_open: cols.parent_open,
                nodes: cols.nodes,
            },
        })
    }
}

fn diagnostic(map: &ByteSourceMap, len: usize, error: String) -> String {
    if let Some((msg, byte)) = error.rsplit_once(" at byte ")
        && let Ok(off) = byte.parse::<usize>()
        && off <= len
        && let Some((_, file, line, col)) = map.lookup(off.min(len.saturating_sub(1)) as u32, 1)
    {
        return format!("{file}:{line}:{col}: {msg}");
    }
    error
}

impl WaveTu<'_> {
    pub fn uses_cir(self, tu: &PreprocessedTuEntry) -> bool {
        !tu.is_cxx && !tu.kind.is_assembly()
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
        let buf = self.input.0.as_ref().ok_or("missing normalized C source")?;
        let annotate = |e| diagnostic(&buf.source_map, self.view.source.len(), e);
        let parsed = parse_normalized_tu(self.view, opts, backend, buf).map_err(annotate)?;
        parsed.lower(backend).map_err(annotate)
    }
}

/// One submission for all local inputs, including syntax-only and compile+link.
/// Empty non-C placeholders keep lane indices identical to TU indices.
pub(crate) struct LocalWave {
    inputs: Vec<WaveInput>,
    wave: Option<ParseWave>,
}
impl LocalWave {
    pub fn new(
        tus: &mut [PreprocessedTuEntry],
        backend: &gpucc_hal::HybridBackend,
        clock: &PhaseClock,
    ) -> Result<Self, String> {
        let inputs = tus
            .iter_mut()
            .map(|tu| WaveInput::prepare(tu, clock))
            .collect::<Result<Vec<_>, _>>()?;
        let wave = if inputs.iter().any(|i| i.0.is_some()) {
            let _parse = clock.start(Phase::FrontendMir);
            let sources = inputs.iter().map(WaveInput::as_bytes).collect::<Vec<_>>();
            Some(backend.gpu_parse_frontend_wave(&sources)?)
        } else {
            None
        };
        Ok(Self { inputs, wave })
    }
    pub fn lane(&self, idx: usize, tu: &PreprocessedTuEntry) -> Result<Option<WaveTu<'_>>, String> {
        let Some(wave) = &self.wave else {
            return Ok(None);
        };
        let lane = self.inputs[idx].lane(wave, idx)?;
        Ok(lane.uses_cir(tu).then_some(lane))
    }
}

pub(crate) fn preproc_target(target: IrTargetArch, sm_arch: u32) -> PreprocTarget {
    match target {
        IrTargetArch::AArch64 => PreprocTarget::AArch64Linux,
        IrTargetArch::X86_64 => PreprocTarget::X86_64Linux,
        IrTargetArch::Ptx => PreprocTarget::Nvptx64 { sm_arch },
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
