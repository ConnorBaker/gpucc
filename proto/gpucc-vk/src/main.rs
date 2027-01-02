//! CLI entry point for `gpucc-vk`:
//!   - `gpucc-vk probe`: Enumerate all Vulkan 1.4 ICDs & print exact hardware feature matrix.
//!   - `gpucc-vk bench-scan`: Validate active SPIR-V 1.6 kernels (`21` monoid scan kernels
//!     + `6` fused-tile frontend kernels + parse stages) with `spirv-val --target-env vulkan1.4` and benchmark
//!     slice (`&[M] -> Vec<M>`) and mapped (`UnifiedBuffer<M>`) prefix scans using the selected
//!     `GPUCC_VK_TRANSPORT` across all 4
//!     algebraic monoids (`LexEndo16`, `AffineAlign`, `BicyclicDyck`, `PolyHashEndo64`) on all
//!     Vulkan 1.4 BDA devices, verifying 100% bit-exact equality against pure-Rust CPU scans.

use gpucc_vk::FusedFrontendOptions;
use gpucc_vk::device::{VulkanInstance, format_probe_report};
use gpucc_vk::engine::{GpuMonoid, VulkanComputeEngine};
use gpucc_vk::monoid::{
    AffineAlign, BicyclicDyck, LexEndo16, PolyHashEndo64, cpu_exclusive_scan, cpu_inclusive_scan,
};
use gpucc_vk::spirv_emit::{
    MonoidKind, ScanKernelStage, emit_monoid_kernel_spirv, validate_spirv_vulkan14,
};
use gpucc_vk::spirv_fused_tile::{FusedTileStage, emit_fused_tile_spirv};
use std::time::{Duration, Instant};

const SYNTHETIC_SNIPPET: &[u8] = br#"/* header comment */
int main_kernel(const char* p) {
    unsigned long long big = 1'000'000ULL + 0xFF'00p+3; // C++20 digit separator!
    const char* s = u8"hello \"/* not a comment */\" world";
    if ((big & 3ULL) != 0ULL) { return (int)(big & 0xFF); }
    return 0;
}
"#;

fn make_lex_input(n: usize) -> Vec<LexEndo16> {
    (0..n)
        .map(|i| LexEndo16::from_source_byte(SYNTHETIC_SNIPPET[i % SYNTHETIC_SNIPPET.len()]))
        .collect()
}

fn make_affine_input(n: usize) -> Vec<AffineAlign> {
    let aligns = [1u32, 2, 4, 8, 16, 32, 64, 2, 8, 1, 16, 4];
    let sizes = [1u64, 2, 3, 4, 5, 8, 12, 16, 7, 24, 32, 9];
    (0..n)
        .map(|i| {
            AffineAlign::field_u64(
                aligns[(i * 7 + 3) % aligns.len()],
                sizes[(i * 5 + 1) % sizes.len()],
            )
        })
        .collect()
}

fn make_dyck_input(n: usize) -> Vec<BicyclicDyck> {
    (0..n)
        .map(|i| BicyclicDyck::from_ascii_delimiter(SYNTHETIC_SNIPPET[i % SYNTHETIC_SNIPPET.len()]))
        .collect()
}

fn make_poly_hash_input(n: usize) -> Vec<PolyHashEndo64> {
    (0..n)
        .map(|i| PolyHashEndo64::from_byte(SYNTHETIC_SNIPPET[i % SYNTHETIC_SNIPPET.len()]))
        .collect()
}

#[inline]
fn throughput_melems(n: usize, dt: Duration) -> f64 {
    if n == 0 || dt.is_zero() {
        0.0
    } else {
        (n as f64) / dt.as_secs_f64() / 1e6
    }
}

#[inline]
fn bandwidth_gbps(n: usize, elem_bytes: usize, dt: Duration) -> f64 {
    if n == 0 || dt.is_zero() {
        0.0
    } else {
        (2.0 * (n as f64) * (elem_bytes as f64)) / dt.as_secs_f64() / 1e9
    }
}

fn bench_single_monoid<M: GpuMonoid>(
    eng: &VulkanComputeEngine,
    label: &str,
    input: &[M],
    cpu_inc: &[M],
    cpu_exc: &[M],
    repeats: usize,
) -> Result<(), String> {
    let n = input.len();
    let mut slice_best = Duration::MAX;
    let mut vk_inc = Vec::new();
    for _ in 0..repeats {
        let t0 = Instant::now();
        let (res, _) = eng.scan_staged(input, false, 1)?;
        slice_best = slice_best.min(t0.elapsed());
        vk_inc = res;
    }
    let (vk_exc, _) = eng.scan_staged(input, true, 1)?;
    if vk_inc != cpu_inc || vk_exc != cpu_exc {
        return Err(format!(
            "MISMATCH on '{}' slice {label} scan (N={n})",
            eng.probe.device_name
        ));
    }

    let mut u_in = eng.alloc_unified_buffer::<M>(n)?;
    let mut u_out = eng.alloc_unified_buffer::<M>(n)?;
    u_in.copy_from_slice(input);
    let _ = eng.scan_inclusive_zero_copy(&u_in, &mut u_out)?;
    // Compare one-shot latency on both transports. A repeated command buffer
    // batch would amortize the upload and readback across multiple scans.
    let mut mapped_best = Duration::MAX;
    for _ in 0..repeats {
        mapped_best = mapped_best.min(eng.scan_inclusive_zero_copy(&u_in, &mut u_out)?);
    }
    if u_out.as_slice() != cpu_inc {
        return Err(format!(
            "MISMATCH on '{}' mapped {label} scan (N={n})",
            eng.probe.device_name
        ));
    }
    let _ = eng.scan_exclusive_in_place_zero_copy(&mut u_in, n)?;
    if u_in.as_slice() != cpu_exc {
        return Err(format!(
            "MISMATCH on '{}' in-place mapped {label} scan (N={n})",
            eng.probe.device_name
        ));
    }

    let elem_b = std::mem::size_of::<M>();
    println!(
        "    {:<15} ({:>2}B) : Slice (wall) {:>7.3} ms ({:>7.2} M/s) | Mapped (submit-fence) {:>7.3} ms ({:>7.2} M/s, {:>6.2} GB/s) | BIT-EXACT PASS",
        label,
        elem_b,
        slice_best.as_secs_f64() * 1e3,
        throughput_melems(n, slice_best),
        mapped_best.as_secs_f64() * 1e3,
        throughput_melems(n, mapped_best),
        bandwidth_gbps(n, elem_b, mapped_best),
    );
    Ok(())
}

fn run_probe() -> Result<(), String> {
    let inst = VulkanInstance::new()?;
    let devices = inst.probe_devices()?;
    print!("{}", format_probe_report(&inst, &devices));
    Ok(())
}

fn run_bench_scan(sizes: &[usize]) -> Result<(), String> {
    println!(
        "=== 1. Validating Active Pure-Rust Direct Binary SPIR-V 1.6 Kernels (`spirv-val --target-env vulkan1.4`) ==="
    );
    for kind in MonoidKind::ALL {
        for stage in ScanKernelStage::ALL {
            let spv = emit_monoid_kernel_spirv(kind, stage);
            let msg = validate_spirv_vulkan14(&spv)?;
            println!("  [{kind:?}::{stage:?}] {msg}");
        }
    }
    for stage in gpucc_vk::spirv_parse::ParseStage::ALL {
        let words = gpucc_vk::spirv_parse::emit_parse_spirv(stage);
        println!("  [Parse::{stage:?}] {}", validate_spirv_vulkan14(&words)?);
    }
    for options in [FusedFrontendOptions::FULL, FusedFrontendOptions::LEX_DYCK] {
        let cfg = options.tile_config();
        for stage in FusedTileStage::ALL {
            let spv = emit_fused_tile_spirv(stage, cfg);
            let msg = validate_spirv_vulkan14(&spv)?;
            println!(
                "  [FusedTileStage::{stage:?}, {} B/thread, hash={}] {msg}",
                cfg.bytes_per_thread(),
                cfg.compute_hash_index
            );
        }
    }
    println!();

    let inst = VulkanInstance::new()?;
    let devices = inst.probe_devices()?;
    let engines: Vec<VulkanComputeEngine> = devices
        .iter()
        .filter(|d| d.supports_gpucc_bda_compute())
        .map(|d| VulkanComputeEngine::new(&inst, d))
        .collect::<Result<_, _>>()?;
    if engines.is_empty() {
        return Err("No Vulkan 1.4+ BDA compute devices detected".to_string());
    }

    println!(
        "=== 2. Live Vulkan 1.4 `PhysicalStorageBuffer64` + `UnifiedBuffer<T>` Benchmarks ({} ICDs) ===",
        engines.len()
    );

    for &n in sizes {
        let lex_in = make_lex_input(n);
        let aff_in = make_affine_input(n);
        let dyck_in = make_dyck_input(n);
        let hash_in = make_poly_hash_input(n);

        let (lex_inc, (lex_exc, _)) = (cpu_inclusive_scan(&lex_in), cpu_exclusive_scan(&lex_in));
        let (aff_inc, (aff_exc, _)) = (cpu_inclusive_scan(&aff_in), cpu_exclusive_scan(&aff_in));
        let (dyck_inc, (dyck_exc, _)) =
            (cpu_inclusive_scan(&dyck_in), cpu_exclusive_scan(&dyck_in));
        let (hash_inc, (hash_exc, _)) =
            (cpu_inclusive_scan(&hash_in), cpu_exclusive_scan(&hash_in));

        println!("\n--- Problem Size N = {n} ---");
        let repeats = if n >= 65_536 { 8 } else { 5 };
        for eng in &engines {
            println!(
                "  [Device #{} {} | Vulkan {} | unifiedCached={} | {:?}]",
                eng.probe.index,
                eng.probe.device_name,
                eng.probe.api_version_string(),
                eng.probe.has_coherent_cached_unified_memory(),
                eng.transport(),
            );
            bench_single_monoid(eng, "LexEndo16", &lex_in, &lex_inc, &lex_exc, repeats)?;
            bench_single_monoid(eng, "AffineAlign", &aff_in, &aff_inc, &aff_exc, repeats)?;
            bench_single_monoid(eng, "BicyclicDyck", &dyck_in, &dyck_inc, &dyck_exc, repeats)?;
            bench_single_monoid(
                eng,
                "PolyHashEndo64",
                &hash_in,
                &hash_inc,
                &hash_exc,
                repeats,
            )?;
        }
    }

    println!("\nALL BENCHMARKED VULKAN 1.4 SCANS PASSED BIT-EXACT!");
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("probe");

    let res = match cmd {
        "probe" => run_probe(),
        "bench-scan" => {
            let custom_sizes: Vec<usize> = args
                .iter()
                .skip(1)
                .filter_map(|s| s.parse::<usize>().ok())
                .collect();
            let sizes = if custom_sizes.is_empty() {
                vec![1, 37, 256, 65_536, 262_144]
            } else {
                custom_sizes
            };
            run_bench_scan(&sizes)
        }
        other => Err(format!(
            "Unknown subcommand '{other}'. Usage: gpucc-vk [probe | bench-scan [N...]]"
        )),
    };

    if let Err(e) = res {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}
