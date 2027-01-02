//! Wall-clock measurements shared by local and resident compilation.

use std::fmt::{self, Write};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use gpucc_preproc::HeaderCacheStats;

/// Wall time in microseconds, including zeroes for phases not run. Concurrent
/// TUs in the same phase count once. Intervals shared by different phases are
/// divided equally among those phases, so the six timings never exceed elapsed
/// wall time. Uninstrumented work (I/O, queueing, etc.) remains unattributed.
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
    /// Digest construction after preprocessing, separate from the pre-wave lookup.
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
            // Round down at display precision so the rows cannot add up to >100%.
            let hundredths = 10_000 * u128::from(us) / u128::from(self.total_wall_us.max(1));
            let percent = hundredths as f64 / 100.0;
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

#[derive(Clone, Copy)]
pub(crate) enum Phase {
    Preproc,
    TokenNorm,
    FrontendMir,
    InlineAsm,
    CodegenElf,
    Link,
}

const PHASES: usize = 6;

// All workers for one invocation share a single timeline. Account the interval
// since the last boundary before changing the set of active phases. Never hold
// the lock across actual compiler work (including nested Rayon work).
struct Intervals {
    last: Instant,
    active: [usize; PHASES],
    elapsed: [Duration; PHASES],
}

impl Intervals {
    fn new(start: Instant) -> Self {
        Self {
            last: start,
            active: [0; PHASES],
            elapsed: [Duration::ZERO; PHASES],
        }
    }

    fn account_until(&mut self, now: Instant) {
        let count = self.active.iter().filter(|&&n| n != 0).count();
        if count != 0 {
            let share = (now - self.last) / count as u32;
            for (elapsed, &workers) in self.elapsed.iter_mut().zip(&self.active) {
                if workers != 0 {
                    *elapsed += share;
                }
            }
        }
        self.last = now;
    }

    fn micros(&self, phase: Phase) -> u64 {
        self.elapsed[phase as usize].as_micros() as u64
    }
}

pub(crate) struct PhaseClock {
    start: Instant,
    intervals: Mutex<Intervals>,
    pub stats: PhaseTimings,
}

impl PhaseClock {
    pub fn new() -> Self {
        let start = Instant::now();
        Self {
            start,
            intervals: Mutex::new(Intervals::new(start)),
            stats: PhaseTimings::default(),
        }
    }

    pub fn start(&self, phase: Phase) -> impl Drop + '_ {
        struct Guard<'a>(&'a Mutex<Intervals>, Phase);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                let mut intervals = self.0.lock().unwrap();
                intervals.account_until(Instant::now());
                intervals.active[self.1 as usize] -= 1;
            }
        }
        let mut intervals = self.intervals.lock().unwrap();
        intervals.account_until(Instant::now());
        intervals.active[phase as usize] += 1;
        Guard(&self.intervals, phase)
    }

    pub fn finish(self) -> PhaseTimings {
        let phases = self.intervals.into_inner().unwrap();
        debug_assert_eq!(phases.active, [0; PHASES]);
        PhaseTimings {
            total_wall_us: self.start.elapsed().as_micros() as u64,
            preproc_us: phases.micros(Phase::Preproc),
            token_norm_us: phases.micros(Phase::TokenNorm),
            frontend_mir_us: phases.micros(Phase::FrontendMir),
            inline_asm_us: phases.micros(Phase::InlineAsm),
            codegen_elf_us: phases.micros(Phase::CodegenElf),
            link_us: phases.micros(Phase::Link),
            ..self.stats
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_phases_share_wall_time_independently_of_worker_count() {
        let start = Instant::now();
        let mut timeline = Intervals::new(start);
        timeline.account_until(start + Duration::from_micros(10)); // idle
        timeline.active[Phase::FrontendMir as usize] = 3;
        timeline.account_until(start + Duration::from_micros(30));
        timeline.active[Phase::CodegenElf as usize] = 1;
        timeline.account_until(start + Duration::from_micros(60));
        timeline.active[Phase::FrontendMir as usize] = 0;
        timeline.account_until(start + Duration::from_micros(70));
        assert_eq!(timeline.micros(Phase::FrontendMir), 20 + 15);
        assert_eq!(timeline.micros(Phase::CodegenElf), 15 + 10);
        assert_eq!(timeline.micros(Phase::Link), 0);
    }
}
