//! CLI entry point for `gpucc-vk`:
//!   - `gpucc-vk probe`: Enumerate all Vulkan 1.4 ICDs & print exact hardware feature matrix.
//!   - `gpucc-vk bench-scan`: Validate SPIR-V with `spirv-val` and benchmark BOTH Staged (`&[T] -> Vec<T>`)
//!     and Zero-Copy Unified Memory (`UnifiedBuffer<T>`) `PhysicalStorageBuffer64` prefix scans on all
//!     BDA-capable Vulkan devices (NVIDIA GB10 Blackwell + Mesa `lavapipe` CPU Vulkan), verifying 100%
//!     bit-exact equality against pure-Rust CPU scans.

use gpucc_vk::device::{VulkanInstance, format_probe_report};
use gpucc_vk::engine::VulkanComputeEngine;
use gpucc_vk::monoid::{AffineAlign, LexEndo16, cpu_exclusive_scan, cpu_inclusive_scan};
use gpucc_vk::spirv_emit::{
    MonoidKind, ScanKernelStage, emit_monoid_kernel_spirv, validate_spirv_with_spirv_val,
};
use std::time::{Duration, Instant};

fn make_synthetic_c_source(n: usize) -> Vec<LexEndo16> {
    let snippet = br#"/* header comment */
int main_kernel(const char* p) {
    unsigned long long big = 1'000'000ULL + 0xFF'00p+3; // C++20 digit separator!
    const char* s = u8"hello \"/* not a comment */\" world";
    char c = '\'';
    return (int)(big & 0xFF);
}
"#;
    (0..n)
        .map(|i| LexEndo16::from_source_byte(snippet[i % snippet.len()]))
        .collect()
}

fn make_synthetic_struct_fields(n: usize) -> Vec<AffineAlign> {
    let aligns = [1u32, 2, 4, 8, 16, 32, 64, 2, 8, 1, 16, 4];
    let sizes = [1u64, 2, 3, 4, 5, 8, 12, 16, 7, 24, 32, 9];
    (0..n)
        .map(|i| {
            let a = aligns[(i * 7 + 3) % aligns.len()];
            let s = sizes[(i * 5 + 1) % sizes.len()];
            AffineAlign::field(a, s)
        })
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
        // Effective logical read + write bytes (`2 * N * sizeof(T)`)
        (2.0 * (n as f64) * (elem_bytes as f64)) / dt.as_secs_f64() / 1e9
    }
}

fn run_probe() -> Result<(), String> {
    let inst = VulkanInstance::new()?;
    let devices = inst.probe_devices()?;
    print!("{}", format_probe_report(&inst, &devices));
    Ok(())
}

fn run_bench_scan(sizes: &[usize]) -> Result<(), String> {
    println!("=== 1. Validating Pure-Rust Direct Binary SPIR-V 1.6 Kernels via `spirv-val` ===");
    for kind in [MonoidKind::LexEndo16, MonoidKind::AffineAlign] {
        for stage in [
            ScanKernelStage::ScanBlock,
            ScanKernelStage::ExtractSpine,
            ScanKernelStage::PropagateSpine,
        ] {
            let spv = emit_monoid_kernel_spirv(kind, stage);
            let msg13 = validate_spirv_with_spirv_val(&spv, "vulkan1.3")?;
            let _msg14 = validate_spirv_with_spirv_val(&spv, "vulkan1.4")?;
            println!("  [{kind:?}::{stage:?}] {msg13} | vulkan1.4: PASS");
        }
    }
    println!();

    let inst = VulkanInstance::new()?;
    let devices = inst.probe_devices()?;
    if devices.is_empty() {
        return Err("No Vulkan physical devices detected".to_string());
    }

    let mut engines = Vec::new();
    for d in &devices {
        if d.supports_gpucc_bda_compute() {
            engines.push(VulkanComputeEngine::new(&inst, d)?);
        } else {
            println!(
                "Skipping device #{} '{}' (supports_gpucc_bda_compute = false)",
                d.index, d.device_name
            );
        }
    }
    if engines.is_empty() {
        return Err(
            "No Vulkan 1.3+ physical devices with PhysicalStorageBuffer64 + Int64 support"
                .to_string(),
        );
    }

    println!(
        "=== 2. Live `PhysicalStorageBuffer64` + `PushConstant` Scan Benchmarks ({} Vulkan ICDs) ===",
        engines.len()
    );

    let warmup_lex = make_synthetic_c_source(256);
    let warmup_aff = make_synthetic_struct_fields(256);
    for eng in &engines {
        let _ = eng.scan_lex_endo16(&warmup_lex, false, 2)?;
        let _ = eng.scan_affine_align(&warmup_aff, true, 2)?;
    }

    for &n in sizes {
        let lex_in = make_synthetic_c_source(n);
        let t_cpu0 = Instant::now();
        let lex_cpu_inc = cpu_inclusive_scan(&lex_in);
        let lex_cpu_dt = t_cpu0.elapsed();
        let (lex_cpu_exc, _) = cpu_exclusive_scan(&lex_in);

        let aff_in = make_synthetic_struct_fields(n);
        let t_cpu1 = Instant::now();
        let (aff_cpu_exc, aff_total) = cpu_exclusive_scan(&aff_in);
        let aff_cpu_dt = t_cpu1.elapsed();
        let aff_cpu_inc = cpu_inclusive_scan(&aff_in);

        println!(
            "\n--- Problem Size N = {n} (CPU Ref: LexEndo16={:.3} ms, AffineAlign={:.3} ms, total_layout_end={} B) ---",
            lex_cpu_dt.as_secs_f64() * 1e3,
            aff_cpu_dt.as_secs_f64() * 1e3,
            aff_total.apply(0),
        );

        let repeats = if n >= 65_536 { 8 } else { 5 };
        let mut prev_lex_inc: Option<(String, Vec<LexEndo16>)> = None;
        let mut prev_aff_exc: Option<(String, Vec<AffineAlign>)> = None;

        for eng in &engines {
            // 1. Staged (`&[T] -> Vec<T>`, measuring full wall time including upload + readback memcpy + Vec alloc)
            let mut staged_lex_wall = Duration::MAX;
            let mut vk_lex_inc = Vec::new();
            for _ in 0..repeats {
                let t0 = Instant::now();
                let (res, _) = eng.scan_lex_endo16(&lex_in, false, 1)?;
                let wall = t0.elapsed();
                if wall < staged_lex_wall {
                    staged_lex_wall = wall;
                }
                vk_lex_inc = res;
            }
            let (vk_lex_exc, _) = eng.scan_lex_endo16(&lex_in, true, 1)?;
            if vk_lex_inc != lex_cpu_inc || vk_lex_exc != lex_cpu_exc {
                return Err(format!(
                    "MISMATCH on '{}' staged LexEndo16 scan (N={n})",
                    eng.probe.device_name
                ));
            }

            let mut staged_aff_wall = Duration::MAX;
            let mut vk_aff_exc = Vec::new();
            for _ in 0..repeats {
                let t0 = Instant::now();
                let (res, _) = eng.scan_affine_align(&aff_in, true, 1)?;
                let wall = t0.elapsed();
                if wall < staged_aff_wall {
                    staged_aff_wall = wall;
                }
                vk_aff_exc = res;
            }
            let (vk_aff_inc, _) = eng.scan_affine_align(&aff_in, false, 1)?;
            if vk_aff_exc != aff_cpu_exc || vk_aff_inc != aff_cpu_inc {
                return Err(format!(
                    "MISMATCH on '{}' staged AffineAlign scan (N={n})",
                    eng.probe.device_name
                ));
            }

            // 2. Zero-Copy Unified Memory (`UnifiedBuffer<T>`, 0 upload memcpy & 0 readback memcpy!)
            let mut u_lex_in = eng.alloc_unified_buffer::<LexEndo16>(n)?;
            let mut u_lex_out = eng.alloc_unified_buffer::<LexEndo16>(n)?;
            u_lex_in.as_mut_slice().copy_from_slice(&lex_in);
            let _ = eng.scan_inclusive_zero_copy(&u_lex_in, &mut u_lex_out)?; // warm SMMU/GPU page tables
            let zc_lex_dt = eng.bench_zero_copy(&u_lex_in, &mut u_lex_out, false, repeats)?;
            if u_lex_out.as_slice() != lex_cpu_inc.as_slice() {
                return Err(format!(
                    "MISMATCH on '{}' zero-copy LexEndo16 scan (N={n})",
                    eng.probe.device_name
                ));
            }

            let mut u_aff_in = eng.alloc_unified_buffer::<AffineAlign>(n)?;
            let mut u_aff_out = eng.alloc_unified_buffer::<AffineAlign>(n)?;
            u_aff_in.as_mut_slice().copy_from_slice(&aff_in);
            let _ = eng.scan_exclusive_zero_copy(&u_aff_in, &mut u_aff_out)?; // warm SMMU/GPU page tables
            let zc_aff_dt = eng.bench_zero_copy(&u_aff_in, &mut u_aff_out, true, repeats)?;
            if u_aff_out.as_slice() != aff_cpu_exc.as_slice() {
                return Err(format!(
                    "MISMATCH on '{}' zero-copy AffineAlign scan (N={n})",
                    eng.probe.device_name
                ));
            }

            // Also verify in-place zero-copy on `u_aff_in` directly!
            let _ = eng.scan_exclusive_in_place_zero_copy(&mut u_aff_in, n)?;
            if u_aff_in.as_slice() != aff_cpu_exc.as_slice() {
                return Err(format!(
                    "MISMATCH on '{}' in-place zero-copy AffineAlign scan (N={n})",
                    eng.probe.device_name
                ));
            }

            if let Some((ref other_dev, ref other_vec)) = prev_lex_inc {
                assert_eq!(
                    &vk_lex_inc, other_vec,
                    "Cross-ICD bit-exactness violation between '{}' and '{}'",
                    other_dev, eng.probe.device_name
                );
            } else {
                prev_lex_inc = Some((eng.probe.device_name.clone(), vk_lex_inc));
            }

            if let Some((ref other_dev, ref other_vec)) = prev_aff_exc {
                assert_eq!(
                    &vk_aff_exc, other_vec,
                    "Cross-ICD bit-exactness violation between '{}' and '{}'",
                    other_dev, eng.probe.device_name
                );
            } else {
                prev_aff_exc = Some((eng.probe.device_name.clone(), vk_aff_exc));
            }

            println!(
                "  [Device #{} {:<28} | unifiedCached={}]",
                eng.probe.index,
                eng.probe.device_name,
                u_aff_out.is_zero_copy_coherent_cached()
            );
            println!(
                "    Staged (&[T]->Vec<T>) : LexEndo16 {:>7.3} ms ({:>7.2} M/s) | AffineAlign {:>7.3} ms ({:>7.2} M/s, {:>6.2} GB/s)",
                staged_lex_wall.as_secs_f64() * 1e3,
                throughput_melems(n, staged_lex_wall),
                staged_aff_wall.as_secs_f64() * 1e3,
                throughput_melems(n, staged_aff_wall),
                bandwidth_gbps(n, std::mem::size_of::<AffineAlign>(), staged_aff_wall),
            );
            println!(
                "    Zero-Copy UnifiedBuf  : LexEndo16 {:>7.3} ms ({:>7.2} M/s, {:>6.2} GB/s) | AffineAlign {:>7.3} ms ({:>7.2} M/s, {:>6.2} GB/s) | BIT-EXACT PASS",
                zc_lex_dt.as_secs_f64() * 1e3,
                throughput_melems(n, zc_lex_dt),
                bandwidth_gbps(n, std::mem::size_of::<LexEndo16>(), zc_lex_dt),
                zc_aff_dt.as_secs_f64() * 1e3,
                throughput_melems(n, zc_aff_dt),
                bandwidth_gbps(n, std::mem::size_of::<AffineAlign>(), zc_aff_dt),
            );
        }
    }

    println!("\nALL VULKAN 1.4 STAGED & ZERO-COPY UNIFIED MEMORY KERNELS PASSED BIT-EXACT!");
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
