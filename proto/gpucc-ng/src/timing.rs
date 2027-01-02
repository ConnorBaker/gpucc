//! Wall-clock measurements shared by local and resident compilation.

use std::fmt::{self, Write};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use gpucc_preproc::HeaderCacheStats;

/// Elapsed wall time in microseconds, including zeroes for phases not run. Within a
/// phase, parallel TUs count only once. Different phases can overlap during a parallel
/// compile-and-link, so percentages are relative to wall time, not additive CPU time.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PhaseTimings {
    pub preproc_us: u64,
    pub token_norm_us: u64,
    pub frontend_mir_us: u64,
    pub inline_asm_us: u64,
    pub codegen_elf_us: u64,
    pub link_us: u64,
    pub total_wall_us: u64,
    pub expanded_tokens: u64,
    /// Counters for this invocation (the whole preprocessing wave on the daemon).
    pub header_cache: HeaderCacheStats,
    pub memo_hit: bool,
    /// Digest construction after preprocessing, separate from the Stage 3 lookup.
    pub memo_key_us: u64,
    /// Includes materializing the output bytes for the reply on a hit.
    pub memo_lookup_us: u64,
}

impl PhaseTimings {
    pub fn million_tokens_per_second(&self) -> f64 {
        if self.preproc_us == 0 {
            return 0.0;
        }
        self.expanded_tokens as f64 / self.preproc_us as f64
    }

    // The driver wire schema has no optional extensions. Only an opted-in gpucc-ng
    // client gets this versioned machine record, never a raw RPC user. Keep it out
    // of artifacts, user diagnostics and the human-readable table.
    const RECORD: &str = "\x1egpucc-ng-time-v1";

    pub(crate) fn append_record(&self, diagnostics: &mut String, images: usize) {
        let hc = self.header_cache;
        diagnostics.push_str(Self::RECORD);
        for value in [
            self.preproc_us,
            self.token_norm_us,
            self.frontend_mir_us,
            self.inline_asm_us,
            self.codegen_elf_us,
            self.link_us,
            self.total_wall_us,
            self.expanded_tokens,
            hc.cached_units as u64,
            hc.unit_cache_hits,
            hc.unit_cache_misses,
            hc.pragma_once_skips,
            hc.include_guard_skips,
            self.memo_hit as u64,
            self.memo_key_us,
            self.memo_lookup_us,
            images as u64,
        ] {
            write!(diagnostics, " {value}").unwrap();
        }
    }

    pub(crate) fn take_record(diagnostics: &mut String) -> Option<(Self, usize)> {
        let (prefix, record) = diagnostics.rsplit_once(Self::RECORD)?;
        let mut values = record.split_ascii_whitespace();
        let mut next = || values.next()?.parse::<u64>().ok();
        let timings = Self {
            preproc_us: next()?,
            token_norm_us: next()?,
            frontend_mir_us: next()?,
            inline_asm_us: next()?,
            codegen_elf_us: next()?,
            link_us: next()?,
            total_wall_us: next()?,
            expanded_tokens: next()?,
            header_cache: HeaderCacheStats {
                cached_units: next()?.try_into().ok()?,
                unit_cache_hits: next()?,
                unit_cache_misses: next()?,
                pragma_once_skips: next()?,
                include_guard_skips: next()?,
            },
            memo_hit: next()? != 0,
            memo_key_us: next()?,
            memo_lookup_us: next()?,
        };
        let images = next()?.try_into().ok()?;
        if values.next().is_some() {
            return None;
        }
        diagnostics.truncate(prefix.len());
        Some((timings, images))
    }
}

impl fmt::Display for PhaseTimings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "=== gpucc-ng phase timing report (wall time) ===")?;
        for (label, us) in [
            ("1. Preproc", self.preproc_us),
            ("2. TokenNorm", self.token_norm_us),
            ("3. Frontend+MIR", self.frontend_mir_us),
            ("4. InlineAsm", self.inline_asm_us),
            ("5. Codegen+ELF", self.codegen_elf_us),
            ("6. Link", self.link_us),
        ] {
            let percent = 100.0 * us as f64 / self.total_wall_us.max(1) as f64;
            writeln!(f, "{label:<18} {us:>12} µs {percent:>7.2}%")?;
        }
        writeln!(
            f,
            "{:<18} {:>12} µs  100.00%",
            "Total wall", self.total_wall_us
        )?;
        let hc = self.header_cache;
        writeln!(
            f,
            "  HeaderCache: unit hits={} misses={}, #pragma once skips={}, MIOPT guard skips={}",
            hc.unit_cache_hits, hc.unit_cache_misses, hc.pragma_once_skips, hc.include_guard_skips
        )?;
        writeln!(
            f,
            "  Preproc: {} expanded tokens ({:.3} M tokens/sec)",
            self.expanded_tokens,
            self.million_tokens_per_second()
        )?;
        if self.memo_hit || self.memo_key_us != 0 || self.memo_lookup_us != 0 {
            writeln!(
                f,
                "  Artifact memo: {} (key={} µs, lookup={} µs)",
                if self.memo_hit { "hit" } else { "miss" },
                self.memo_key_us,
                self.memo_lookup_us
            )?;
        }
        Ok(())
    }
}

/// Measure the union of active intervals for a phase. Lock only at the two
/// boundaries, never while doing work (including nested Rayon work).
#[derive(Default)]
pub(crate) struct WallPhase(Mutex<Intervals>);

#[derive(Default)]
struct Intervals {
    active: usize,
    start: Option<Instant>,
    elapsed: Duration,
}

impl WallPhase {
    pub fn start(&self) -> impl Drop + '_ {
        struct Guard<'a>(&'a Mutex<Intervals>);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                let mut phase = self.0.lock().unwrap();
                phase.active -= 1;
                if phase.active == 0 {
                    let interval = phase.start.take().unwrap().elapsed();
                    phase.elapsed += interval;
                }
            }
        }
        let mut phase = self.0.lock().unwrap();
        phase.start.get_or_insert_with(Instant::now);
        phase.active += 1;
        Guard(&self.0)
    }

    fn micros(&self) -> u64 {
        let phase = self.0.lock().unwrap();
        debug_assert_eq!(phase.active, 0);
        phase.elapsed.as_micros() as u64
    }
}

pub(crate) struct PhaseClock {
    start: Instant,
    pub preproc: WallPhase,
    pub token_norm: WallPhase,
    pub frontend_mir: WallPhase,
    pub inline_asm: WallPhase,
    pub codegen_elf: WallPhase,
    pub link: WallPhase,
    pub stats: PhaseTimings,
}

impl PhaseClock {
    pub fn new() -> Self {
        Self {
            start: Instant::now(),
            preproc: WallPhase::default(),
            token_norm: WallPhase::default(),
            frontend_mir: WallPhase::default(),
            inline_asm: WallPhase::default(),
            codegen_elf: WallPhase::default(),
            link: WallPhase::default(),
            stats: PhaseTimings::default(),
        }
    }

    pub fn finish(self) -> PhaseTimings {
        PhaseTimings {
            total_wall_us: self.start.elapsed().as_micros() as u64,
            preproc_us: self.preproc.micros(),
            token_norm_us: self.token_norm.micros(),
            frontend_mir_us: self.frontend_mir.micros(),
            inline_asm_us: self.inline_asm.micros(),
            codegen_elf_us: self.codegen_elf.micros(),
            link_us: self.link.micros(),
            ..self.stats
        }
    }
}
