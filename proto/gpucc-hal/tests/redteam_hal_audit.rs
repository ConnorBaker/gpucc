//! Adversarial Red-Team Audit Suite for `gpucc-hal` (`HybridBackend`, `'static` `TypeId`
//! `ComputeBackend` dispatch, `GrainPolicy::all_zero()` / `1` edge sizes across all 7 monoids,
//! and 8-thread concurrent `ComputeBackend` + `fused_frontend_multi_tu_wave` execution under
//! `VK_LAYER_KHRONOS_validation` + `VK_LAYER_VALIDATE_SYNC=1`).

use gpucc_hal::{
    DeviceKind, GrainPolicy, GrainTable, HalConfig, HybridBackend, MonoidClass, Route,
    SelectionEnv, WaveBackend, WaveDevicePreference,
};
use gpucc_ir::algebra::{
    ComputeBackend, LexEndo16, Monoid, Opposite, ParallelCpuBackend, PolyHashEndo64,
    SequentialBackend,
};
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
        && std::env::var_os("VULKAN_LIB").is_none()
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

fn sample_lex_endo16(rng: &mut Rng) -> LexEndo16 {
    const B: &[u8] = b"/*\"'\\\nR(x)01{}+-";
    LexEndo16::from_source_byte(B[rng.below(B.len() as u64) as usize])
}

fn sample_poly_hash(rng: &mut Rng) -> PolyHashEndo64 {
    PolyHashEndo64::from_byte(rng.below(256) as u8)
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
                verify_compute_backend_methods(&label, &hal, len, sample_lex_endo16);
                verify_compute_backend_methods(&label, &hal, len, sample_dfa);
                verify_compute_backend_methods(&label, &hal, len, sample_affine);
                verify_compute_backend_methods(&label, &hal, len, sample_bicyclic);
                verify_compute_backend_methods(&label, &hal, len, sample_product);
                verify_compute_backend_methods(&label, &hal, len, sample_poly_hash);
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
                    MonoidClass::LexEndo16,
                    MonoidClass::DfaEndo,
                    MonoidClass::AffineAlign,
                    MonoidClass::Bicyclic,
                    MonoidClass::ProductBicyclic,
                    MonoidClass::PolyHashEndo64,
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

const HAL_TRAP3_CHILD_ENV: &str = "GPUCC_REDTEAM_HAL_TRAP3_CHILD";

fn run_hal_trap3_fallback_assertions() {
    let hal = HybridBackend::new(HalConfig {
        grain: GrainPolicy::all_zero(),
        cpu: ParallelCpuBackend::with_threads(4),
        ..HalConfig::default()
    });
    assert!(!hal.is_vulkan(), "expected CPU fallback when loader/ICD is broken");
    assert!(hal.cpu_reason().is_some());

    // 1. Verify `ComputeBackend::inclusive_scan` and `exclusive_scan_with_total` route cleanly to
    // the multi-core CPU backend across all mapped + unmapped monoids at multi-core size (`33,333`).
    let n = 33_333usize;
    verify_compute_backend_methods("trap3_fallback", &hal, n, sample_dfa);
    verify_compute_backend_methods("trap3_fallback", &hal, n, sample_affine);
    verify_compute_backend_methods("trap3_fallback", &hal, n, sample_bicyclic);
    verify_compute_backend_methods("trap3_fallback", &hal, n, sample_product);
    verify_compute_backend_methods("trap3_fallback", &hal, n, sample_euler);
    verify_compute_backend_methods("trap3_fallback", &hal, 2_049, sample_dyck_monoid);
    verify_compute_backend_methods("trap3_fallback", &hal, 2_049, sample_liveness);

    // 2. Verify BOTH `FULL` and `LEX_DYCK` fused frontend batches route seamlessly to the `rayon`
    // multi-core CPU backend with 100% bit-exact results across non-multiple-of-4/8 and 1-byte TUs!
    let mut big_tu = Vec::with_capacity(9_999);
    for i in 0..175usize {
        big_tu.extend_from_slice(
            format!("/* {{ [ ( */ int fn_{i}(int a) {{ int v[2] = {{a, (a + {i})}}; return v[0]; }}\n")
                .as_bytes(),
        );
    }
    big_tu.extend_from_slice(b"int tail = 7;"); // non-multiple of 4 & 8
    let tus: [&[u8]; 6] = [
        b"{",
        b"",
        b"}",
        b"auto raw = u8\\\nR\"d({([ )d\"; int ok = (1);",
        big_tu.as_slice(),
        b"// trailing comment without newline",
    ];

    let full_wave = hal
        .fused_frontend_multi_tu_wave(&tus)
        .expect("trap3 CPU fallback FULL fused wave");
    let fast_wave = hal
        .fused_lex_dyck_multi_tu_wave(&tus)
        .expect("trap3 CPU fallback LEX_DYCK fused wave");
    assert_eq!(full_wave.report.backend, WaveBackend::Cpu);
    assert_eq!(fast_wave.report.backend, WaveBackend::Cpu);
    assert_eq!(full_wave.report.queue_submits, 0);
    assert_eq!(fast_wave.report.queue_submits, 0);
    assert!(full_wave.has_hash_index());
    assert!(!fast_wave.has_hash_index());
    assert_eq!(fast_wave.hash_tu(0), None);

    for (i, &tu) in tus.iter().enumerate() {
        let exp_states = cpu_lex_cpp20_source_states(tu);
        let exp_dyck = cpu_code_only_dyck_summaries(tu, &exp_states);
        assert_eq!(full_wave.tu_states(i).unwrap(), exp_states.as_slice());
        assert_eq!(fast_wave.tu_states(i).unwrap(), exp_states.as_slice());
        assert_eq!(full_wave.tu_dyck(i), Some(&exp_dyck));
        assert_eq!(fast_wave.tu_dyck(i), Some(&exp_dyck));
        assert!(full_wave.hash_tu(i).is_some());
    }

    let stats = hal.stats();
    assert_eq!(stats.gpu_scans(), 0);
    assert_eq!(stats.fused_waves, 2);
    assert_eq!(stats.fused_gpu_waves, 0);
    assert_eq!(stats.fused_lex_dyck_waves, 1);
}

#[test]
fn trap3_missing_loader_and_broken_icd_seamlessly_fallback_to_rayon_cpu_in_hal() {
    if std::env::var_os(HAL_TRAP3_CHILD_ENV).is_some() {
        run_hal_trap3_fallback_assertions();
        return;
    }

    let exe = std::env::current_exe().expect("current_exe");
    for (scenario, envs) in [
        (
            "missing_loader",
            vec![
                ("LD_LIBRARY_PATH", ""),
                ("VULKAN_LIB", "/nonexistent/gpucc_hal_missing_libvulkan.so.1"),
            ],
        ),
        (
            "broken_icd",
            vec![
                ("VK_ICD_FILENAMES", "/nonexistent/gpucc_hal_missing_icd.json"),
                ("VK_DRIVER_FILES", "/nonexistent/gpucc_hal_missing_icd.json"),
            ],
        ),
    ] {
        let mut cmd = std::process::Command::new(&exe);
        cmd.args([
            "trap3_missing_loader_and_broken_icd_seamlessly_fallback_to_rayon_cpu_in_hal",
            "--exact",
            "--nocapture",
        ])
        .env(HAL_TRAP3_CHILD_ENV, scenario)
        .env_remove("GPUCC_PURE_SANDBOX")
        .env_remove("GPUCC_FORCE_CPU");
        if scenario == "broken_icd" {
            cmd.env_remove("VULKAN_LIB");
        }
        for (k, v) in envs {
            cmd.env(k, v);
        }
        let out = cmd.output().expect("spawn HAL Trap 3 child");
        assert!(
            out.status.success(),
            "HAL Trap 3 scenario `{scenario}` failed:\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn trap4_dfa_endo_nibble_codec_preserves_0_to_9_and_0_to_14_and_rejects_out_of_domain() {
    let _vk_guard = lock_vk_test();
    use gpucc_hal::codec::KernelMonoid;
    use gpucc_ir::lexer::N_STATES;
    use gpucc_vk::LexEndo16;

    assert!(N_STATES >= 9 && N_STATES <= 16);

    // 1. Every state in `0..9` (and `0..N_STATES` = `0..14`) placed at every single table slot
    // round-trips bit-identically through `LexEndo16` and composes identically to `DfaEndo::combine`.
    let mut nine_state_endos = Vec::with_capacity(64);
    for s in 0u8..9 {
        let mut tbl = [0u8; N_STATES];
        for (q, slot) in tbl.iter_mut().enumerate() {
            *slot = ((q as u8) + s) % 9;
        }
        let dfa = DfaEndo { table: tbl };
        let wire = dfa.to_wire().expect("0..9 DfaEndo must encode");
        for q in 0..9 {
            assert_eq!(wire.eval(q as u8), dfa.table[q]);
        }
        assert_eq!(DfaEndo::decode(wire), Some(dfa));
        nine_state_endos.push(dfa);
    }

    let mut full_state_endos = Vec::with_capacity(64);
    for s in 0..(N_STATES as u8) {
        let mut tbl = [0u8; N_STATES];
        for (q, slot) in tbl.iter_mut().enumerate() {
            *slot = ((q as u8).wrapping_mul(3).wrapping_add(s)) % (N_STATES as u8);
        }
        let dfa = DfaEndo { table: tbl };
        let wire = dfa.to_wire().expect("0..N_STATES DfaEndo must encode");
        for q in 0..N_STATES {
            assert_eq!(wire.eval(q as u8), dfa.table[q]);
        }
        for q in N_STATES..16 {
            assert_eq!(wire.eval(q as u8), q as u8);
        }
        assert_eq!(DfaEndo::decode(wire), Some(dfa));
        full_state_endos.push(dfa);
    }

    // 2. Exhaustive out-of-domain state validation (`N_STATES..=255` at every table slot) rejects
    // safely (`None`) with zero UB, shift overflow, or out-of-bounds indexing!
    for pos in 0..N_STATES {
        for bad_state in (N_STATES as u8)..=255 {
            let mut bad = DfaEndo::identity();
            bad.table[pos] = bad_state;
            assert_eq!(
                bad.to_wire(),
                None,
                "DfaEndo with out-of-range state {bad_state} at slot {pos} must return None"
            );
        }
        for bad_nibble in (N_STATES as u64)..16 {
            let cleared = LexEndo16::IDENTITY.0 & !(0xFu64 << (pos * 4));
            let wire = LexEndo16(cleared | (bad_nibble << (pos * 4)));
            assert_eq!(
                DfaEndo::decode(wire),
                None,
                "LexEndo16 with out-of-range nibble {bad_nibble} at slot {pos} must decode to None"
            );
        }
    }

    // 3. Scan both `0..9`-only and `0..N_STATES` `DfaEndo` streams at unaligned tail lengths
    // (`1`, `3`, `7`, `257`, `1,029`) across NVIDIA GB10, Mesa `lavapipe`, and `ForceCpu`!
    for (dev_name, hal) in build_backends(GrainPolicy::all_zero(), 64) {
        for &len in &[1usize, 3, 7, 257, 1_029] {
            let seq9: Vec<DfaEndo> = (0..len)
                .map(|i| nine_state_endos[(i * 5 + 1) % nine_state_endos.len()])
                .collect();
            assert_eq!(
                ComputeBackend::inclusive_scan(&hal, &seq9),
                SequentialBackend.inclusive_scan(&seq9),
                "{dev_name} 9-state DfaEndo scan len={len}"
            );
            let seq14: Vec<DfaEndo> = (0..len)
                .map(|i| full_state_endos[(i * 7 + 3) % full_state_endos.len()])
                .collect();
            assert_eq!(
                ComputeBackend::inclusive_scan(&hal, &seq14),
                SequentialBackend.inclusive_scan(&seq14),
                "{dev_name} 14-state DfaEndo scan len={len}"
            );
        }
    }
}

#[test]
fn trap1_direct_pod_cpu_vs_spirv_bit_exactness_64bit_affine_dyck_field_order_and_poly_hash() {
    let _vk_guard = lock_vk_test();
    use gpucc_algebra::{
        CondMaskMonoid, DfaEndo as AlgebraDfaEndo, LivenessGenKill,
    };

    let aligns = [1u32, 2, 4, 8, 16, 64, 4096, 1u32 << 31];
    let big_sizes = [
        0u64,
        1,
        7,
        u64::from(u32::MAX),
        u64::from(u32::MAX) + 1,
        (1u64 << 40) + 19,
        u64::MAX - 4097,
        u64::MAX,
    ];

    for (dev_name, hal) in build_backends(GrainPolicy::all_zero(), 128) {
        hal.reset_stats();

        // 1A. AffineAlign with `post_size > u32::MAX` (and wrapping `u64::MAX`), `pre_pad > 0`,
        // `align` in `{1, 2, 4, 8, 16, 64, 4096, 2^31}`, and `IDENTITY (0, 1, 0)` across single-tile
        // and multi-tile lengths (`257` and `1025`).
        let mut rng = Rng(0xA116_6400_2027);
        for &len in &[1usize, 3, 257, 1025] {
            let aff: Vec<AffineAlign> = (0..len)
                .map(|i| {
                    if i % 11 == 0 {
                        AffineAlign::IDENTITY
                    } else {
                        let al = aligns[(rng.next() as usize) % aligns.len()];
                        let pad = if al == 1 {
                            0
                        } else {
                            (rng.next() as u32) % al
                        };
                        let sz = big_sizes[(rng.next() as usize) % big_sizes.len()];
                        AffineAlign::new(pad, al, sz)
                    }
                })
                .collect();
            assert_eq!(
                ComputeBackend::inclusive_scan(&hal, &aff),
                SequentialBackend.inclusive_scan(&aff),
                "{dev_name} 64-bit AffineAlign inclusive_scan mismatch at len={len}"
            );
            assert_eq!(
                ComputeBackend::exclusive_scan_with_total(&hal, &aff),
                SequentialBackend.exclusive_scan_with_total(&aff),
                "{dev_name} 64-bit AffineAlign exclusive_scan_with_total mismatch at len={len}"
            );
        }

        // Verify out-of-domain AffineAlign (`align = 3` or `pre_pad >= align`) routes cleanly to
        // `Route::CpuOutsideDomain` on Vulkan devices without panicking in debug mode!
        let out_of_domain_aff = vec![
            AffineAlign::field(8, 4),
            AffineAlign {
                pre_pad: 0,
                align: 3,
                post_size: 9,
            },
            AffineAlign {
                pre_pad: 4,
                align: 4,
                post_size: 1,
            },
        ];
        assert_eq!(
            ComputeBackend::inclusive_scan(&hal, &out_of_domain_aff),
            SequentialBackend.inclusive_scan(&out_of_domain_aff),
            "{dev_name} out-of-domain AffineAlign CPU fallback mismatch"
        );
        if hal.is_vulkan() {
            assert_eq!(
                hal.stats()
                    .class(MonoidClass::AffineAlign)
                    .calls(Route::CpuOutsideDomain),
                1,
                "{dev_name} expected CpuOutsideDomain on invalid AffineAlign"
            );
        }

        // 1B. BicyclicDyck `(closes, opens)` field-0 vs field-1 non-commutative asymmetry:
        // `CLOSE * OPEN = (1, 1)` whereas `OPEN * CLOSE = (0, 0)`. Any `(closes, opens)` swap
        // in SPIR-V struct layout or `emit_combine_val` immediately breaks this!
        let asym_dyck: Vec<Bicyclic> = (0..1025)
            .map(|i| match i % 5 {
                0 => Bicyclic::CLOSE,
                1 => Bicyclic::OPEN,
                2 => Bicyclic::new(3, 5),
                3 => Bicyclic::new(2, 1),
                _ => Bicyclic::IDENTITY,
            })
            .collect();
        assert_eq!(asym_dyck[0].combine(&asym_dyck[1]), Bicyclic::new(1, 1));
        assert_eq!(asym_dyck[1].combine(&asym_dyck[0]), Bicyclic::IDENTITY);
        assert_eq!(
            ComputeBackend::inclusive_scan(&hal, &asym_dyck),
            SequentialBackend.inclusive_scan(&asym_dyck),
            "{dev_name} BicyclicDyck (closes, opens) field-order check failed"
        );
        assert_eq!(
            ComputeBackend::exclusive_scan_with_total(&hal, &asym_dyck),
            SequentialBackend.exclusive_scan_with_total(&asym_dyck),
            "{dev_name} BicyclicDyck exclusive_scan_with_total failed"
        );

        // 1C. PolyHashEndo64 left-to-right `(m1, h1) * (m2, h2) = (m1*m2, h1*m2 + h2)` composition
        // across arbitrary 128-bit values (odd, even, zero, and wrapping u64::MAX multipliers):
        let poly_hard: Vec<PolyHashEndo64> = (0..1025)
            .map(|i| match i % 4 {
                0 => PolyHashEndo64::new(rng.next(), rng.next()),
                1 => PolyHashEndo64::new(0, rng.next()),
                2 => PolyHashEndo64::new(u64::MAX, u64::MAX - (i as u64)),
                _ => PolyHashEndo64::IDENTITY,
            })
            .collect();
        assert_eq!(
            ComputeBackend::inclusive_scan(&hal, &poly_hard),
            SequentialBackend.inclusive_scan(&poly_hard),
            "{dev_name} PolyHashEndo64 full-domain 128-bit scan mismatch"
        );
        assert_eq!(
            ComputeBackend::exclusive_scan_with_total(&hal, &poly_hard),
            SequentialBackend.exclusive_scan_with_total(&poly_hard),
            "{dev_name} PolyHashEndo64 exclusive_scan_with_total mismatch"
        );

        // 1D. Arbitrary 64-bit `LexEndo16` & `gpucc_algebra::DfaEndo` plus CPU-routed
        // `CondMaskMonoid` & `LivenessGenKill`:
        let raw_lex: Vec<LexEndo16> = (0..1025).map(|_| LexEndo16(rng.next())).collect();
        let raw_alg_dfa: Vec<AlgebraDfaEndo> =
            raw_lex.iter().copied().map(AlgebraDfaEndo).collect();
        assert_eq!(
            ComputeBackend::inclusive_scan(&hal, &raw_lex),
            SequentialBackend.inclusive_scan(&raw_lex),
            "{dev_name} raw 64-bit LexEndo16 mismatch"
        );
        assert_eq!(
            ComputeBackend::exclusive_scan_with_total(&hal, &raw_alg_dfa),
            SequentialBackend.exclusive_scan_with_total(&raw_alg_dfa),
            "{dev_name} gpucc_algebra::DfaEndo mismatch"
        );

        let cond_vec: Vec<CondMaskMonoid> = (0..257)
            .map(|_| CondMaskMonoid::new(rng.next(), rng.next()))
            .collect();
        let gk_vec: Vec<LivenessGenKill> = (0..257)
            .map(|_| LivenessGenKill::new(rng.next(), rng.next()))
            .collect();
        assert_eq!(
            ComputeBackend::inclusive_scan(&hal, &cond_vec),
            SequentialBackend.inclusive_scan(&cond_vec)
        );
        assert_eq!(
            ComputeBackend::exclusive_scan_with_total(&hal, &gk_vec),
            SequentialBackend.exclusive_scan_with_total(&gk_vec)
        );
    }
}

#[test]
fn trap3_heterogeneous_pooled_unified_buffer_reuse_across_monoid_sizes_and_edge_lengths() {
    let _vk_guard = lock_vk_test();
    use gpucc_algebra::DfaEndo as AlgebraDfaEndo;

    // Exercise back-to-back scans alternating 8B -> 16B -> 8B -> 16B -> 14B -> 24B -> 8B monoids
    // across all edge lengths (first descending from 65_537 so large pooled UnifiedBuffers and
    // multi-level GPU spine arenas carry stale tail words into smaller unaligned scans, then ascending!).
    const LENS_DESC_ASC: &[usize] = &[
        65_537, 1_025, 1_024, 257, 256, 255, 3, 2, 1, 0, 1, 2, 3, 255, 256, 257, 1_024, 1_025,
        65_537,
    ];

    for (dev_name, hal) in build_backends(GrainPolicy::all_zero(), 2_048) {
        hal.reset_stats();
        for &len in LENS_DESC_ASC {
            let tag = format!("{dev_name} [heterogeneous pool len={len}]");
            verify_compute_backend_methods(&tag, &hal, len, sample_lex_endo16); // 8 B direct
            verify_compute_backend_methods(&tag, &hal, len, sample_affine); // 16 B direct
            verify_compute_backend_methods(&tag, &hal, len, sample_bicyclic); // 8 B direct
            verify_compute_backend_methods(&tag, &hal, len, sample_poly_hash); // 16 B direct
            verify_compute_backend_methods(&tag, &hal, len, sample_dfa); // 14 B -> 8 B
            verify_compute_backend_methods(&tag, &hal, len, |r| {
                AlgebraDfaEndo(sample_lex_endo16(r))
            }); // 8 B transparent
            verify_compute_backend_methods(&tag, &hal, len, sample_product); // 24 B -> 3x8 B
            verify_compute_backend_methods(&tag, &hal, len, sample_euler); // 8 B -> 16 B
        }

        let stats = hal.stats();
        assert!(stats.last_gpu_error.is_none(), "{dev_name}:\n{stats}");
        if hal.is_vulkan() {
            // 4 wire pools exist (`LexEndo16`, `AffineAlign`, `BicyclicDyck`, `PolyHashEndo64`):
            // at `len = 65_537`, the 4 direct monoids allocate `131_072` each (4 allocs) and
            // `ProductBicyclic` (`wire_len = 3 * 65_537 + 2 = 196_613 > 131_072`) allocates a
            // second `262_144` slab in the `BicyclicDyck` pool (5 allocs total), after which all
            // remaining 427 GPU scans reuse those 5 pooled `UnifiedBuffer`s via `take_best_fit`!
            assert_eq!(
                stats.unified_buffer_allocations, 5,
                "{dev_name} expected exactly 5 initial UnifiedBuffer allocations:\n{stats}"
            );
            assert_eq!(
                stats.unified_buffer_reuses, 427,
                "{dev_name} expected 427 pooled UnifiedBuffer reuses:\n{stats}"
            );
        }
    }
}
