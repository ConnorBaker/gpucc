//! Measure the CPU / Vulkan crossover length of every mapped monoid.
//!
//! ```text
//! cargo run --release -p gpucc-hal --example crossover            # best device (GB10 first)
//! cargo run --release -p gpucc-hal --example crossover lavapipe   # Mesa lavapipe
//! cargo run --release -p gpucc-hal --example crossover nvidia 24  # sizes up to 2^24
//! cargo run --release -p gpucc-hal --example crossover nvidia 22 65536  # codec_par_grain
//! ```
//!
//! For each monoid and length it times one exclusive scan with total, best of several runs, on
//! `SequentialBackend`, on `ParallelCpuBackend::default()` and on the typed Vulkan path
//! (encode into a pooled `UnifiedBuffer` + one in-place scan + decode), and checks that all three
//! agree. Two crossovers are printed per monoid, each the smallest measured length from which the
//! Vulkan path is faster at that and every larger measured length:
//!
//! - **vs any CPU**: faster than both CPU backends (what `GrainTable::MEASURED_GB10` records);
//! - **vs ParallelCpuBackend**: faster than the backend's own CPU fallback.

use gpucc_hal::{DeviceKind, HalConfig, HybridBackend, WaveDevicePreference};
use gpucc_ir::algebra::{ComputeBackend, Monoid, ParallelCpuBackend, SequentialBackend};
use gpucc_ir::dyck::{Bicyclic, ProductBicyclic};
use gpucc_ir::layout_euler::{AffineAlign, EulerMonoid};
use gpucc_ir::lexer::DfaEndo;
use std::time::{Duration, Instant};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }
}

/// C-like source text, so the `DfaEndo` scan sees comments, strings and code.
fn source_bytes(len: usize) -> Vec<u8> {
    const SNIPPET: &[u8] = b"int f_0(int x, int y) { /* mix */ int acc = x * 3 + y; // tail\n  \
        const char* s = \"a\\\"b\"; while (acc < 16) { acc = acc + (x - 'c'); } return acc; }\n";
    SNIPPET.iter().copied().cycle().take(len).collect()
}

fn dfa_items(len: usize, _rng: &mut Rng) -> Vec<DfaEndo> {
    let src = source_bytes(len);
    (0..len).map(|i| DfaEndo::from_window(&src, i)).collect()
}

fn affine_items(len: usize, rng: &mut Rng) -> Vec<AffineAlign> {
    // Sizes stay small enough that 2^24 fields still lay out below 4 GiB.
    (0..len)
        .map(|_| AffineAlign::field(1 << rng.below(4), rng.below(64) as u32))
        .collect()
}

fn bicyclic_items(len: usize, rng: &mut Rng) -> Vec<Bicyclic> {
    (0..len)
        .map(|_| match rng.below(4) {
            0 => Bicyclic { closes: 0, opens: 1 },
            1 => Bicyclic { closes: 1, opens: 0 },
            _ => Bicyclic::identity(),
        })
        .collect()
}

fn product_items(len: usize, rng: &mut Rng) -> Vec<ProductBicyclic> {
    (0..len)
        .map(|_| {
            let mut lanes = [Bicyclic::identity(); 3];
            let roll = rng.below(12) as usize;
            if roll < 3 {
                lanes[roll].opens = 1;
            } else if roll < 6 {
                lanes[roll - 3].closes = 1;
            }
            ProductBicyclic(lanes)
        })
        .collect()
}

fn euler_items(len: usize, rng: &mut Rng) -> Vec<EulerMonoid> {
    (0..len)
        .map(|_| {
            if rng.below(2) == 0 {
                EulerMonoid::enter()
            } else {
                EulerMonoid::exit()
            }
        })
        .collect()
}

fn best_of<R>(runs: usize, mut f: impl FnMut() -> R) -> (R, Duration) {
    let mut best = Duration::MAX;
    let mut last = None;
    for _ in 0..runs {
        let started = Instant::now();
        let out = f();
        best = best.min(started.elapsed());
        last = Some(out);
    }
    (last.expect("at least one run"), best)
}

fn millis(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// Returns the measured crossover lengths, where the Vulkan path stays ahead at all.
fn measure<M>(
    name: &str,
    hal: &HybridBackend,
    max_log2: u32,
    make: impl Fn(usize, &mut Rng) -> Vec<M>,
) -> Crossover
where
    M: Monoid + PartialEq + core::fmt::Debug + 'static,
{
    let par = ParallelCpuBackend::default();
    println!("\n{name} ({} bytes/element)", std::mem::size_of::<M>());
    println!(
        "{:>10} {:>12} {:>12} {:>12} | {:>9} {:>9} {:>9} | {:>7} {:>7}",
        "n", "seq ms", "par-cpu ms", "vulkan ms", "encode~", "scan~", "decode~", "vk/seq", "vk/par"
    );
    let mut rows: Vec<(usize, bool, bool)> = Vec::new();
    for log2 in (10..=max_log2).step_by(1) {
        let n = 1usize << log2;
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ (n as u64));
        let items = make(n, &mut rng);
        let runs = if log2 <= 18 { 15 } else if log2 <= 22 { 7 } else { 3 };

        // Warm the pooled UnifiedBuffer and the page cache of the output allocation.
        let _ = hal.exclusive_scan_with_total_static(&items);
        hal.reset_stats();
        let (vk_out, vk_time) = best_of(runs, || hal.exclusive_scan_with_total_static(&items));
        let stats = hal.stats();
        assert_eq!(
            stats.gpu_scans(),
            runs as u64,
            "every timed run must have used Vulkan:\n{stats}"
        );

        let (seq_out, seq_time) = best_of(runs.min(5), || {
            SequentialBackend.exclusive_scan_with_total(&items)
        });
        let (par_out, par_time) = best_of(runs, || par.exclusive_scan_with_total(&items));
        assert_eq!(vk_out, seq_out, "{name} n={n}: Vulkan != sequential");
        assert_eq!(par_out, seq_out, "{name} n={n}: parallel CPU != sequential");

        let per_run = runs as f64;
        println!(
            "{:>10} {:>12.4} {:>12.4} {:>12.4} | {:>9.4} {:>9.4} {:>9.4} | {:>7.2} {:>7.2}",
            n,
            millis(seq_time),
            millis(par_time),
            millis(vk_time),
            millis(stats.gpu_encode_time) / per_run,
            millis(stats.gpu_scan_time) / per_run,
            millis(stats.gpu_decode_time) / per_run,
            vk_time.as_secs_f64() / seq_time.as_secs_f64(),
            vk_time.as_secs_f64() / par_time.as_secs_f64(),
        );
        rows.push((n, vk_time < par_time && vk_time < seq_time, vk_time < par_time));
    }
    let stays_ahead_from = |wins: &dyn Fn(&(usize, bool, bool)) -> bool| {
        let mut crossover = None;
        for row in rows.iter().rev() {
            if !wins(row) {
                break;
            }
            crossover = Some(row.0);
        }
        crossover
    };
    let vs_any_cpu = stays_ahead_from(&|row| row.1);
    let vs_parallel = stays_ahead_from(&|row| row.2);
    let show = |crossover: Option<usize>| match crossover {
        Some(n) => format!("from n = {n}"),
        None => format!("none up to n = 2^{max_log2}"),
    };
    println!("  crossover vs any CPU backend:      {}", show(vs_any_cpu));
    println!("  crossover vs ParallelCpuBackend:   {}", show(vs_parallel));
    println!(
        "  Vulkan faster than ParallelCpuBackend at n in {:?}",
        rows.iter().filter(|row| row.2).map(|row| row.0).collect::<Vec<_>>()
    );
    Crossover {
        vs_any_cpu,
        vs_parallel,
    }
}

#[derive(Copy, Clone)]
struct Crossover {
    vs_any_cpu: Option<usize>,
    vs_parallel: Option<usize>,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let device = match args.first().map(String::as_str) {
        None | Some("auto") => WaveDevicePreference::Auto,
        Some("lavapipe") => WaveDevicePreference::Kind(DeviceKind::Cpu),
        Some(name) => WaveDevicePreference::NameContains(name.to_string()),
    };
    let max_log2: u32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(22);

    let mut config = HalConfig::for_device(device).with_uniform_grain(1);
    if let Some(grain) = args.get(2).and_then(|s| s.parse().ok()) {
        config.codec_par_grain = grain;
    }
    println!("codec_par_grain: {}", config.codec_par_grain);
    let hal = HybridBackend::new(config);
    println!("backend: {}", hal.describe());
    if !hal.is_vulkan() {
        eprintln!("no Vulkan device: nothing to measure");
        std::process::exit(1);
    }
    let par = ParallelCpuBackend::default();
    println!(
        "CPU reference: ParallelCpuBackend {{ num_threads: {}, min_grain: {} }}; seq/par-cpu/vulkan \
         are the best of several runs of one exclusive_scan_with_total, encode~/scan~/decode~ are \
         the mean per Vulkan run",
        par.num_threads, par.min_grain
    );

    let results = [
        ("dfa_endo", measure("lexer::DfaEndo -> LexEndo16", &hal, max_log2, dfa_items)),
        (
            "affine_align",
            measure("layout_euler::AffineAlign -> AffineAlign", &hal, max_log2, affine_items),
        ),
        ("bicyclic", measure("dyck::Bicyclic -> BicyclicDyck", &hal, max_log2, bicyclic_items)),
        (
            "product_bicyclic",
            measure("dyck::ProductBicyclic -> 3 x BicyclicDyck", &hal, max_log2, product_items),
        ),
        (
            "euler",
            measure("layout_euler::EulerMonoid -> PolyHashEndo64", &hal, max_log2, euler_items),
        ),
    ];

    println!("\nsummary ({}):", hal.describe());
    println!("  {:<18} {:>14} {:>22}", "GrainTable field", "vs any CPU", "vs ParallelCpuBackend");
    let show = |crossover: Option<usize>| crossover.map_or("none".to_string(), |n| n.to_string());
    for (field, crossover) in results {
        println!(
            "  {field:<18} {:>14} {:>22}",
            show(crossover.vs_any_cpu),
            show(crossover.vs_parallel)
        );
    }
}
