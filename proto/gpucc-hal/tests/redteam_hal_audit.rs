//! Adversarial Red-Team Audit Suite for `gpucc-hal` (`HybridBackend`, `'static` `TypeId`
//! `ComputeBackend` dispatch, `GrainPolicy::all_zero()` / `1` edge sizes across all 7 monoids,
//! and 8-thread concurrent `ComputeBackend` + `fused_frontend_multi_tu_wave` execution under
//! `VK_LAYER_KHRONOS_validation` + `VK_LAYER_VALIDATE_SYNC=1`).

use gpucc_hal::{
    DeviceKind, GrainPolicy, GrainTable, HalConfig, HybridBackend, MonoidClass, Route,
    SelectionEnv, WaveBackend, WaveDevicePreference,
};
use gpucc_ir::algebra::{ComputeBackend, Monoid, Opposite, ParallelCpuBackend, SequentialBackend};
use gpucc_ir::dyck::{Bicyclic, DyckMonoid, ProductBicyclic};
use gpucc_ir::layout_euler::{AffineAlign, EulerMonoid};
use gpucc_ir::lexer::{DfaEndo, TokKind};
use gpucc_ir::liveness::{LivenessTransfer, VRegBitSet};
use gpucc_vk::monoid::{cpu_lex_cpp20_source_states, lex_state};
use gpucc_vk::wave_batch::{AdaptiveWaveEngine, cpu_code_only_dyck_summaries};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

/// Process-local lock serializing `VkInstance` operations across test entrypoints.
static VK_TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_vk_test() -> MutexGuard<'static, ()> {
    VK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

const VALIDATION_CHILD_ENV: &str = "GPUCC_REDTEAM_HAL_VALIDATION_CHILD";
const EDGE_MATRIX_TEST: &str =
    "trap5_grain_zero_and_one_edge_lengths_across_all_seven_monoids_and_fused_waves";
const CONCURRENT_8T_TEST: &str =
    "trap5_eight_threads_sharing_one_hybrid_backend_scans_and_fused_waves";

fn expect_dual_default_icds() -> bool {
    std::path::Path::new("/dev/nvidia0").exists()
        && SelectionEnv::from_process_env().forbids_vulkan().is_none()
        && std::env::var_os("VK_DRIVER_FILES").is_none()
        && std::env::var_os("VK_ICD_FILENAMES").is_none()
}

fn shared_device_engines() -> &'static [(String, Arc<AdaptiveWaveEngine>)] {
    static ENGINES: OnceLock<Vec<(String, Arc<AdaptiveWaveEngine>)>> = OnceLock::new();
    ENGINES.get_or_init(|| {
        if SelectionEnv::from_process_env().forbids_vulkan().is_some() {
            return Vec::new();
        }
        let mut engines = Vec::new();
        for (label, preference) in [
            (
                "NVIDIA GPU",
                WaveDevicePreference::NameContains("nvidia".to_string()),
            ),
            ("Mesa lavapipe", WaveDevicePreference::Kind(DeviceKind::Cpu)),
        ] {
            let hal = HybridBackend::new(HalConfig::for_device(preference));
            match (hal.vulkan_device(), hal.wave_engine()) {
                (Some(probe), Some(engine)) => {
                    let name = format!(
                        "{} (Vulkan {})",
                        probe.device_name,
                        probe.api_version_string()
                    );
                    engines.push((name, Arc::clone(engine)));
                }
                _ => {
                    assert!(
                        !expect_dual_default_icds(),
                        "expected live {label} Vulkan 1.4 device: {:?}",
                        hal.cpu_reason()
                    );
                }
            }
        }
        engines
    })
}

fn build_backends(grain: GrainPolicy, codec_par_grain: usize) -> Vec<(String, HybridBackend)> {
    let mut out: Vec<(String, HybridBackend)> = shared_device_engines()
        .iter()
        .map(|(name, engine)| {
            let cfg = HalConfig {
                grain,
                codec_par_grain,
                ..HalConfig::default()
            };
            (
                name.clone(),
                HybridBackend::with_wave_engine(Arc::clone(engine), cfg),
            )
        })
        .collect();
    let cpu_cfg = HalConfig {
        device: WaveDevicePreference::ForceCpu,
        grain,
        codec_par_grain,
        cpu: ParallelCpuBackend::with_threads(4),
        ..HalConfig::default()
    };
    out.push(("ForceCpu".to_string(), HybridBackend::new(cpu_cfg)));
    out
}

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

fn sample_dfa(rng: &mut Rng) -> DfaEndo {
    const B: &[u8] = b"/*\"'\\\nR(x)01{}+-";
    let p = |r: &mut Rng| B[r.below(B.len() as u64) as usize];
    DfaEndo::from_bytes(p(rng), Some(p(rng)), Some(p(rng)))
}

fn sample_affine(rng: &mut Rng) -> AffineAlign {
    AffineAlign::field(1 << rng.below(6), (rng.below(64) + 1) as u32)
}

fn sample_bicyclic(rng: &mut Rng) -> Bicyclic {
    Bicyclic {
        closes: rng.below(3) as u32,
        opens: rng.below(3) as u32,
    }
}

fn sample_product(rng: &mut Rng) -> ProductBicyclic {
    ProductBicyclic([
        sample_bicyclic(rng),
        sample_bicyclic(rng),
        sample_bicyclic(rng),
    ])
}

fn sample_euler(rng: &mut Rng) -> EulerMonoid {
    EulerMonoid {
        delta_depth: rng.below(5) as i32 - 2,
        enter_count: rng.below(3) as u32,
    }
}

fn sample_dyck_monoid(rng: &mut Rng) -> DyckMonoid {
    const TOKS: &[TokKind] = &[
        TokKind::LBrace,
        TokKind::RBrace,
        TokKind::LParen,
        TokKind::RParen,
        TokKind::LBracket,
        TokKind::RBracket,
        TokKind::Ident,
    ];
    DyckMonoid::from_tok_kind(TOKS[rng.below(TOKS.len() as u64) as usize])
}

fn sample_liveness(rng: &mut Rng) -> LivenessTransfer {
    let gen_bits = rng.next();
    let kill_bits = rng.next() & !gen_bits;
    LivenessTransfer {
        gen_use: VRegBitSet::from_u64(gen_bits),
        kill_def: VRegBitSet::from_u64(kill_bits),
    }
}

fn verify_compute_backend_methods<M: Monoid>(
    label: &str,
    hal: &HybridBackend,
    len: usize,
    mut sample: impl FnMut(&mut Rng) -> M,
) {
    let mut rng = Rng(0x5150_2026_0001 ^ (len as u64).wrapping_mul(0x9E37_79B9));
    let items: Vec<M> = (0..len).map(|_| sample(&mut rng)).collect();
    let seq = SequentialBackend;

    // Dispatch strictly via `ComputeBackend` trait methods (`TypeId` dispatch)!
    let inc = ComputeBackend::inclusive_scan(hal, &items);
    let exc = ComputeBackend::exclusive_scan(hal, &items);
    let (exc_tot, tot) = ComputeBackend::exclusive_scan_with_total(hal, &items);

    let ref_inc = seq.inclusive_scan(&items);
    let (ref_exc, ref_tot) = seq.exclusive_scan_with_total(&items);

    assert_eq!(
        inc,
        ref_inc,
        "{label}: inclusive_scan mismatch at len={len} for {}",
        std::any::type_name::<M>()
    );
    assert_eq!(
        exc,
        ref_exc,
        "{label}: exclusive_scan mismatch at len={len} for {}",
        std::any::type_name::<M>()
    );
    assert_eq!(
        exc_tot,
        ref_exc,
        "{label}: exclusive_scan_with_total prefixes mismatch at len={len} for {}",
        std::any::type_name::<M>()
    );
    assert_eq!(
        tot,
        ref_tot,
        "{label}: exclusive_scan_with_total total mismatch at len={len} for {}",
        std::any::type_name::<M>()
    );
}

#[test]
fn trap5_grain_zero_and_one_edge_lengths_across_all_seven_monoids_and_fused_waves() {
    let _vk_guard = lock_vk_test();

    const EDGE_LENS: &[usize] = &[0, 1, 2, 255, 256, 257, 65_536];
    // Test BOTH `GrainPolicy::all_zero()` and `GrainPolicy::Fixed(GrainTable::uniform(1))` across
    // all 7 lengths (0..=65_536), plus an extra `codec_par_grain = 1` pass on `[0..=257]`.
    for (policy_name, policy, codec_grain) in [
        ("GrainPolicy::all_zero()", GrainPolicy::all_zero(), 1024usize),
        (
            "GrainPolicy::Fixed(uniform(1))",
            GrainPolicy::Fixed(GrainTable::uniform(1)),
            1024usize,
        ),
        (
            "GrainPolicy::all_zero() [codec_par_grain=1]",
            GrainPolicy::all_zero(),
            1usize,
        ),
    ] {
        for (dev_name, hal) in build_backends(policy, codec_grain) {
            let label = format!("{dev_name} [{policy_name}, codec_grain={codec_grain}]");
            hal.reset_stats();

            for &len in EDGE_LENS {
                // Avoid 65,536 x `codec_grain = 1` spawning excessive scoped batches on slow runs;
                // `GrainPolicy::all_zero()` already covers `len = 65_536` on every monoid!
                if codec_grain == 1 && len > 257 {
                    continue;
                }
                verify_compute_backend_methods(&label, &hal, len, sample_dfa);
                verify_compute_backend_methods(&label, &hal, len, sample_affine);
                verify_compute_backend_methods(&label, &hal, len, sample_bicyclic);
                verify_compute_backend_methods(&label, &hal, len, sample_product);
                verify_compute_backend_methods(&label, &hal, len, sample_euler);
                // CPU-fallback monoids (no GPU kernel) must also work seamlessly at all edge lengths:
                let cap_len = len.min(4_096);
                verify_compute_backend_methods(&label, &hal, cap_len, sample_dyck_monoid);
                verify_compute_backend_methods(&label, &hal, cap_len, sample_liveness);
                verify_compute_backend_methods(&label, &hal, cap_len, |r| {
                    Opposite(sample_liveness(r))
                });
            }

            let stats = hal.stats();
            assert_eq!(stats.cpu_opaque_type_scans(), 0, "{label}:\n{stats}");
            assert!(stats.last_gpu_error.is_none(), "{label}:\n{stats}");
            if hal.is_vulkan() {
                for gpu_class in [
                    MonoidClass::DfaEndo,
                    MonoidClass::AffineAlign,
                    MonoidClass::Bicyclic,
                    MonoidClass::ProductBicyclic,
                    MonoidClass::EulerMonoid,
                ] {
                    // `len == 0` (3 scan calls) takes CpuBelowGrain; every non-empty length runs on Gpu!
                    assert_eq!(
                        stats.class(gpu_class).calls(Route::CpuBelowGrain),
                        3,
                        "{label} {gpu_class:?}:\n{stats}"
                    );
                    assert!(
                        stats.class(gpu_class).calls(Route::Gpu) >= 15,
                        "{label} {gpu_class:?}:\n{stats}"
                    );
                }
                for cpu_class in [
                    MonoidClass::DyckMonoid,
                    MonoidClass::LivenessTransfer,
                    MonoidClass::OppositeLivenessTransfer,
                ] {
                    assert_eq!(stats.class(cpu_class).calls(Route::Gpu), 0, "{label}");
                    assert!(stats.class(cpu_class).calls(Route::CpuNoKernel) >= 18, "{label}");
                }
            }

            // Also verify `hal.fused_frontend_multi_tu_wave` across edge sizes 0, 1, 2, 255, 256, 257, 65_536!
            for &len in EDGE_LENS {
                if codec_grain == 1 && len > 257 {
                    continue;
                }
                let mut tu = Vec::with_capacity(len);
                for i in 0..len {
                    tu.push(b"{}()[]a1 "[i % 9]);
                }
                let tus: Vec<&[u8]> = if len == 0 {
                    vec![]
                } else {
                    vec![tu.as_slice(), b"", b"auto r = R\"({)\";"]
                };
                let wave = hal
                    .fused_frontend_multi_tu_wave(&tus)
                    .unwrap_or_else(|e| panic!("{label} fused wave len={len}: {e}"));
                if hal.is_vulkan() && !tus.is_empty() {
                    assert_eq!(wave.report.backend, WaveBackend::Vulkan, "{label} len={len}");
                    assert_eq!(wave.report.queue_submits, 1, "{label} len={len}");
                }
                for (ti, &t) in tus.iter().enumerate() {
                    let st = cpu_lex_cpp20_source_states(t);
                    assert_eq!(wave.tu_states(ti).unwrap(), st.as_slice(), "{label}");
                    assert_eq!(
                        wave.tu_dyck(ti),
                        Some(&cpu_code_only_dyck_summaries(t, &st)),
                        "{label}"
                    );
                }
            }
        }
    }
}

#[test]
fn trap5_eight_threads_sharing_one_hybrid_backend_scans_and_fused_waves() {
    let _vk_guard = lock_vk_test();

    for (dev_name, hal) in build_backends(GrainPolicy::all_zero(), 256) {
        hal.reset_stats();
        const THREADS: usize = 8;
        const ROUNDS: usize = 5;

        std::thread::scope(|scope| {
            for t in 0..THREADS {
                let hal = hal.clone();
                let dev_name = &dev_name;
                scope.spawn(move || {
                    for r in 0..ROUNDS {
                        let edge_lens = [0usize, 1, 2, 255, 256, 257, 4099];
                        let len = edge_lens[(t * 3 + r) % edge_lens.len()];
                        let tag = format!("{dev_name} [T{t} R{r} len={len}]");

                        verify_compute_backend_methods(&tag, &hal, len, sample_dfa);
                        verify_compute_backend_methods(&tag, &hal, len, sample_affine);
                        verify_compute_backend_methods(&tag, &hal, len, sample_bicyclic);
                        verify_compute_backend_methods(&tag, &hal, len, sample_product);
                        verify_compute_backend_methods(&tag, &hal, len, sample_euler);
                        verify_compute_backend_methods(&tag, &hal, len.min(512), sample_dyck_monoid);
                        verify_compute_backend_methods(&tag, &hal, len.min(512), sample_liveness);

                        // Interleave concurrent `fused_frontend_multi_tu_wave` calls (alternating
                        // raw-string waves with empty/tiny waves to stress concurrent pool reuse!):
                        let tu_a = format!(
                            "/* {{{{ */ auto r = u8\\\nR\"xy({{{{ (((( [[[[)xy\"; \
                             int f_{t}_{r}(int x) {{ int a[2] = {{x, (x / 2)}}; return a[0]; }}\n"
                        )
                        .into_bytes();
                        let tus: Vec<&[u8]> = match (t + r) % 4 {
                            0 => vec![tu_a.as_slice(), b"", b"int clean = { ( [ 1 ] ) };"],
                            1 => vec![b"", b"", b""],
                            2 => vec![b"{", b"", b"}"],
                            _ => vec![],
                        };
                        let wave = hal
                            .fused_frontend_multi_tu_wave(&tus)
                            .unwrap_or_else(|e| panic!("{tag} concurrent fused wave failed: {e}"));
                        for (i, &tu) in tus.iter().enumerate() {
                            let st = cpu_lex_cpp20_source_states(tu);
                            assert_eq!(wave.tu_states(i).unwrap(), st.as_slice(), "{tag}");
                            assert_eq!(
                                wave.tu_dyck(i),
                                Some(&cpu_code_only_dyck_summaries(tu, &st)),
                                "{tag}"
                            );
                            assert_eq!(
                                wave.tu_end_state(i),
                                Some(st.last().copied().unwrap_or(lex_state::CODE)),
                                "{tag}"
                            );
                        }
                    }
                });
            }
        });

        let stats = hal.stats();
        assert!(stats.last_gpu_error.is_none(), "{dev_name}:\n{stats}");
        assert_eq!(
            stats.fused_waves,
            (THREADS * ROUNDS) as u64,
            "{dev_name}:\n{stats}"
        );
        if hal.is_vulkan() {
            assert!(stats.gpu_scans() > 0, "{dev_name}:\n{stats}");
            assert!(stats.fused_gpu_waves > 0, "{dev_name}:\n{stats}");
            assert!(stats.unified_buffer_reuses > 0, "{dev_name}:\n{stats}");
        }
    }
}

#[test]
fn trap5_concurrent_and_edge_hal_is_clean_under_khronos_sync_validation() {
    let _vk_guard = lock_vk_test();
    if std::env::var_os(VALIDATION_CHILD_ENV).is_some() {
        return;
    }
    if let Some(var) = SelectionEnv::from_process_env().forbids_vulkan() {
        eprintln!("SKIP validation child: {var} is set");
        return;
    }
    if shared_device_engines().is_empty() {
        eprintln!("SKIP validation child: no Vulkan device");
        return;
    }

    let exe = std::env::current_exe().expect("current_exe");
    let output = std::process::Command::new(exe)
        .args([
            EDGE_MATRIX_TEST,
            CONCURRENT_8T_TEST,
            "--exact",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(VALIDATION_CHILD_ENV, "1")
        .env("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation")
        .env("VK_LAYER_VALIDATE_SYNC", "1")
        .env("VK_LAYER_REPORT_FLAGS", "info,warn,perf,error")
        .output()
        .expect("spawn HAL validation child");
    let text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    if !text.contains("Current Validation Enabled") {
        assert!(
            std::env::var_os("VK_LAYER_PATH").is_none(),
            "VK_LAYER_PATH is set but VK_LAYER_KHRONOS_validation did not load:\n{text}"
        );
        eprintln!("SKIP: VK_LAYER_KHRONOS_validation is not installed (set VK_LAYER_PATH)");
        return;
    }
    assert!(
        text.contains("- Synchronization"),
        "synchronization validation was not enabled:\n{text}"
    );

    let findings: Vec<&str> = text
        .lines()
        .filter(|line| {
            line.contains("Validation Error")
                || line.contains("Validation Warning")
                || line.contains("Validation Performance Warning")
                || line.contains("VUID-")
                || line.contains("SYNC-HAZARD")
        })
        .collect();
    assert!(
        findings.is_empty(),
        "Khronos validation layer reported {} finding(s):\n{}\n--- full child output ---\n{text}",
        findings.len(),
        findings.join("\n")
    );
    assert!(
        output.status.success() && text.contains("test result: ok. 2 passed"),
        "HAL validation child failed:\n{text}"
    );
}
