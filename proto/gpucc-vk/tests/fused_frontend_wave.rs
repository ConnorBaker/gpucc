//! Verification & Throughput Benchmark for the Fused Single-Submit Zero-Copy Unified-Memory
//! Multi-TU Frontend Pipeline (`AdaptiveWaveEngine::fused_frontend_multi_tu_wave`).
//!
//! Validates:
//!   1. Exhaustive `0u8..=255` byte-transition parity: proves the branchless SPIR-V 1.6 ALU
//!      `LexEndo16::from_source_byte` emitter matches `monoid.rs` across every byte and incoming
//!      state on NVIDIA GB10, Mesa `lavapipe`, and the multi-threaded CPU fallback.
//!   2. Adversarial multi-TU C++20 waves containing unmatched `{ ( [` and `} ) ]` inside `//`
//!      comments, `/\\\n/` spliced comments, `/* */` block comments, `"..."` strings, `"\\\n..."`
//!      spliced strings, `'{'` char literals, C++20 `R"raw({([)raw"` raw strings, spliced-prefix
//!      `u8\\\nR"xy({([)xy"` raw strings, `"hello "R"({([)"` & `"hello "\\\nR"({([)"` post-literal
//!      `ud-suffix`es, and TU boundary leaks (unterminated comments/strings/raw-strings/slashes in
//!      TU `i` followed by live code in TU `i + 1`).
//!   3. Algebraic Pass 1 -> Pass 2 fusion proof: unfused raw `dyck_multi_tu_wave` is fooled by
//!      comment/string delimiters, whereas fused GPU `fused_frontend_multi_tu_wave` filters them
//!      on-device from Pass-1 lexical states inside `1` single `vkQueueSubmit` with zero CPU
//!      round-trip!
//!   4. Zero errors, zero warnings, and zero `SYNC-HAZARD`s under `VK_LAYER_KHRONOS_validation`
//!      with `VK_LAYER_VALIDATE_SYNC=1`.
//!   5. Honest reproducible throughput comparison across 64, 128, and 256 TUs (`~1–8 MiB`) on
//!      Grace-Blackwell unified memory: unfused multi-submit host-expanded passes vs fused
//!      single-submit zero-copy `UnifiedBuffer` multi-pass wave (`1` `vkQueueSubmit`, `0`
//!      `UnifiedBuffer` allocations after warmup).

use gpucc_vk::device::DeviceKind;
use gpucc_vk::monoid::{
    BicyclicDyck, Monoid, PolyHashEndo64, cpu_inclusive_scan, cpu_lex_cpp20_source_states,
    lex_state,
};
use gpucc_vk::wave_batch::{
    AdaptiveWaveEngine, DEFAULT_GPU_MIN_GRAIN, FusedMultiTuFrontendWave, TuCodeDyckSummaries,
    TuDyckSummary, WaveBackend, WaveDevicePreference, WaveEngineConfig,
    cpu_code_only_dyck_summaries,
};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Process-local lock serializing independent `VkInstance` lifecycles in this test binary.
static VK_TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_vk_test() -> MutexGuard<'static, ()> {
    VK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

const VALIDATION_CHILD_ENV: &str = "GPUCC_FUSED_WAVE_VALIDATION_CHILD";
const EXHAUSTIVE_BYTES_TEST: &str =
    "exhaustive_256_byte_transitions_and_edge_cases_match_across_gb10_lavapipe_and_cpu";
const ADVERSARIAL_FUSED_TEST: &str =
    "adversarial_multi_tu_fused_frontend_parity_across_gb10_lavapipe_and_cpu";

fn expect_dual_default_icds() -> bool {
    std::path::Path::new("/dev/nvidia0").exists()
        && std::env::var_os("GPUCC_PURE_SANDBOX").is_none()
        && std::env::var_os("VK_DRIVER_FILES").is_none()
        && std::env::var_os("VK_ICD_FILENAMES").is_none()
}

fn engine_with(device: WaveDevicePreference, gpu_min_grain: usize) -> AdaptiveWaveEngine {
    AdaptiveWaveEngine::new(WaveEngineConfig {
        device,
        gpu_min_grain,
        ..WaveEngineConfig::default()
    })
}

fn parity_engines() -> Vec<(String, AdaptiveWaveEngine)> {
    let mut engines = Vec::new();
    for (label, preference) in [
        (
            "NVIDIA GPU",
            WaveDevicePreference::NameContains("nvidia".to_string()),
        ),
        ("Mesa lavapipe", WaveDevicePreference::Kind(DeviceKind::Cpu)),
    ] {
        let engine = engine_with(preference, 1);
        match engine.vulkan_device() {
            Some(probe) => {
                let name = format!(
                    "{} (Vulkan {})",
                    probe.device_name,
                    probe.api_version_string()
                );
                engines.push((name, engine));
            }
            None => {
                assert!(
                    !expect_dual_default_icds(),
                    "expected a live {label} Vulkan 1.4 device: {}",
                    engine.vulkan_unavailable_reason().unwrap_or("no reason")
                );
                eprintln!(
                    "SKIP {label}: {}",
                    engine.vulkan_unavailable_reason().unwrap_or("no reason")
                );
            }
        }
    }
    engines.push((
        "CPU fallback (ForceCpu)".to_string(),
        engine_with(WaveDevicePreference::ForceCpu, 1),
    ));
    engines
}

struct XorShift(u64);

impl XorShift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % (bound as u64)) as usize
    }
}

fn as_slices<T>(owned: &[Vec<T>]) -> Vec<&[T]> {
    owned.iter().map(Vec::as_slice).collect()
}

fn reference_hash_prefixes(tus: &[&[u8]]) -> Vec<PolyHashEndo64> {
    let mut prefixes = vec![PolyHashEndo64::IDENTITY];
    let mut acc = PolyHashEndo64::IDENTITY;
    for tu in tus {
        for &b in *tu {
            acc = acc.combine(PolyHashEndo64::from_byte(b));
            prefixes.push(acc);
        }
    }
    prefixes
}

fn reference_span_hash(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(PolyHashEndo64::IDENTITY, |acc, &b| {
            acc.combine(PolyHashEndo64::from_byte(b))
        })
        .hash
}

struct FusedReference {
    states: Vec<Vec<u8>>,
    dyck: Vec<TuCodeDyckSummaries>,
    hash_prefixes: Vec<PolyHashEndo64>,
}

fn build_fused_reference(tus: &[&[u8]]) -> FusedReference {
    let states: Vec<Vec<u8>> = tus.iter().map(|tu| cpu_lex_cpp20_source_states(tu)).collect();
    let dyck: Vec<TuCodeDyckSummaries> = tus
        .iter()
        .zip(&states)
        .map(|(tu, st)| cpu_code_only_dyck_summaries(tu, st))
        .collect();
    let hash_prefixes = reference_hash_prefixes(tus);
    FusedReference {
        states,
        dyck,
        hash_prefixes,
    }
}

fn assert_fused_matches_reference(
    label: &str,
    tus: &[&[u8]],
    wave: &FusedMultiTuFrontendWave,
    reference: &FusedReference,
) {
    assert_eq!(wave.tu_count(), tus.len(), "{label}: tu_count");
    for (i, tu) in tus.iter().enumerate() {
        assert_eq!(wave.tu_len(i), Some(tu.len()), "{label}: TU #{i} len");
        assert_eq!(
            wave.tu_states(i).unwrap(),
            reference.states[i].as_slice(),
            "{label}: Pass-1 lexical states mismatch on TU #{i}"
        );
        assert_eq!(
            wave.tu_end_state(i),
            Some(
                reference.states[i]
                    .last()
                    .copied()
                    .unwrap_or(lex_state::CODE)
            ),
            "{label}: TU #{i} end state"
        );
        assert_eq!(
            wave.tu_dyck(i),
            Some(&reference.dyck[i]),
            "{label}: Pass-2 code-only Dyck summary mismatch on TU #{i}"
        );
        assert_eq!(
            wave.hash_tu(i),
            Some(reference_span_hash(tu)),
            "{label}: whole-TU PolyHashEndo64 mismatch on TU #{i}"
        );
    }
    assert_eq!(
        wave.hash_index().prefixes(),
        reference.hash_prefixes.as_slice(),
        "{label}: PolyHashEndo64 prefix table mismatch"
    );
}

// ============================================================================
// 1. Exhaustive 0..=255 byte & incoming-state coverage + edge cases
// ============================================================================

#[test]
fn exhaustive_256_byte_transitions_and_edge_cases_match_across_gb10_lavapipe_and_cpu() {
    let _vk_guard = lock_vk_test();

    // Feed every byte 0u8..=255 preceded by deterministic prefixes driving all 16 incoming states
    // (`CODE`, `IDENT`, `PREFIX_U`, `PREFIX_L_U_U8`, `RAW_PREFIX_R`, `PP_NUM`, `PP_NUM_SEP`,
    // `PP_NUM_EXP`, `SLASH`, `LINE_COM`, `BLOCK_COM`, `BLOCK_STAR`, `STR`, `STR_ESC`, `CHR`, `CHR_ESC`).
    let state_drivers: &[&[u8]] = &[
        b" ",       // 0: CODE
        b"abc",     // 1: IDENT
        b" u",      // 2: PREFIX_U
        b" u8",     // 3: PREFIX_L_U_U8
        b" R",      // 4: RAW_PREFIX_R
        b" 12",     // 5: PP_NUM
        b" 1'",     // 6: PP_NUM_SEP
        b" 1e",     // 7: PP_NUM_EXP
        b" /",      // 8: SLASH
        b"//c",     // 9: LINE_COM
        b"/*c",     // 10: BLOCK_COM
        b"/**",     // 11: BLOCK_STAR
        b"\"s",     // 12: STR
        b"\"\\",    // 13: STR_ESC
        b"'c",      // 14: CHR
        b"'\\",     // 15: CHR_ESC
    ];

    let mut tus_owned: Vec<Vec<u8>> = Vec::with_capacity(16 + 8);
    for &driver in state_drivers {
        let mut tu = Vec::with_capacity(256 * (driver.len() + 4));
        for byte in 0u8..=255 {
            tu.extend_from_slice(driver);
            tu.push(byte);
            // Reset back to CODE inside the TU using a newline + block closer + quotes safe reset
            tu.extend_from_slice(b"\n*/\"'\n");
        }
        tus_owned.push(tu);
    }
    // Edge-case TUs: empty, splice-only, 1-byte delimiters, 255/256/257 tile boundary TUs.
    tus_owned.push(Vec::new());
    tus_owned.push(b"\\\n\\\r\n\\\n".to_vec());
    tus_owned.push(b"{".to_vec());
    tus_owned.push(b"]".to_vec());
    tus_owned.push(vec![b'('; 255]);
    tus_owned.push(vec![b')'; 256]);
    tus_owned.push(vec![b'{'; 257]);
    tus_owned.push(Vec::new());

    let tus = as_slices(&tus_owned);
    let reference = build_fused_reference(&tus);

    let engines = parity_engines();
    for (label, engine) in &engines {
        let wave = engine
            .fused_frontend_multi_tu_wave(&tus)
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        assert_fused_matches_reference(label, &tus, &wave, &reference);
        if engine.vulkan_device().is_some() {
            assert_eq!(wave.report.backend, WaveBackend::Vulkan, "{label}");
            assert_eq!(wave.report.queue_submits, 1, "{label}");
            assert!(wave.is_unified_buffer_backed(), "{label}");
            assert!(wave.is_zero_copy_coherent_cached(), "{label}");
        } else {
            assert_eq!(wave.report.backend, WaveBackend::Cpu, "{label}");
            assert_eq!(wave.report.queue_submits, 0, "{label}");
        }
    }

    // Empty and all-empty waves
    let empty_shapes: &[Vec<&[u8]>] = &[vec![], vec![b""], vec![b"", b"", b""]];
    for shape in empty_shapes {
        let ref_empty = build_fused_reference(shape);
        for (label, engine) in &engines {
            let wave = engine.fused_frontend_multi_tu_wave(shape).unwrap();
            assert_fused_matches_reference(label, shape, &wave, &ref_empty);
        }
    }

    // Huge wave beyond BicyclicDyck 3-lane u32 associativity domain is rejected cleanly up front.
    let huge_tu = vec![0u8; 1 << 25];
    let huge_wave = vec![huge_tu.as_slice(); 20]; // 640 MiB > 512 MiB 3-lane u32 domain
    for (label, engine) in &engines {
        let before = engine.stats();
        let err = engine
            .fused_frontend_multi_tu_wave(&huge_wave)
            .unwrap_err();
        assert!(err.contains("associativity domain"), "{label}: {err}");
        assert_eq!(engine.stats(), before, "{label}: refused wave must not touch stats");
    }
}

// ============================================================================
// 2. Adversarial C++20 multi-TU wave & Pass 1 -> Pass 2 GPU fusion proof
// ============================================================================

const ADVERSARIAL_SNIPPETS: &[&[u8]] = &[
    // Balanced live code mixed with unmatched `{ ( [` and `} ) ]` inside comments & literals:
    b"// unmatched openers in line comment: {{{ ((( [[[\n",
    b"// unmatched closers in line comment: }}} ))) ]]]\n",
    b"/\\\n/ spliced line comment hiding unmatched {{{ ((( [[[ \" and /*\n",
    b"/\\\r\n/ CRLF-spliced line comment hiding }}} ))) ]]]\n",
    b"/* block comment hiding {{{ ((( [[[ *{ *( *[ *\\\n/ int live_after_spliced_block = (1 + {2});\n",
    b"const char* s1 = \"string hiding {{{ ((( [[[ \\\" \\{ and // not comment\";\n",
    b"const char* s2 = \"spliced string \\\n still inside string {{{ ((( [[[\";\n",
    b"const char* s3 = \"CRLF spliced string \\\r\n still inside }}} ))) ]]]\";\n",
    b"char c1 = '{'; char c2 = '}'; char c3 = '('; char c4 = ')'; char c5 = '['; char c6 = ']';\n",
    b"auto raw1 = R\"raw({{{ ((( [[[ \" /* // )raw\"; int after_raw1[2] = {1, (2)};\n",
    b"auto raw2 = u8R\"xy( }}} ))) ]]] \\\n \" )xy\";\n",
    b"auto raw3 = u8\\\nR\"delim(spliced prefix raw string {{{ ((( [[[)delim\";\n",
    b"auto ud1 = \"hello \"R; int ud_arr[1] = {(1)};\n",
    b"auto ud2 = \"hello \"\\\n\\\r\nR\"({{{ not a raw string because R is ud-suffix }})\";\n",
    b"template<typename T> int calc(T* p, int n) { int s = 0; for (int i = 0; i < n; ++i) { s += (int)p[i]; } return s; }\n",
    b"int div_expr(int a, int b) { return a / (b + 1) + (a / {2}); }\n",
];

const SHARED_SPAN: &[u8] =
    b"static constexpr const char* kFusedToken = \"gpucc::fused::zero_copy_gb10\";\n";

fn build_adversarial_corpus(tu_count: usize, seed: u64) -> Vec<Vec<u8>> {
    let mut rng = XorShift(seed | 1);
    (0..tu_count)
        .map(|i| {
            if i == 15 {
                return Vec::new();
            }
            if i == 16 {
                return b"\\\n\\\r\n".to_vec();
            }
            let mut tu = Vec::with_capacity(2048);
            // TUs right after a boundary-leak TU begin immediately with live delimiters & division!
            tu.extend_from_slice(
                format!("int tu_entry_{i}(int x) {{ int v[2] = {{ (x / (2 + 1)), [x]() {{ return 1; }}() }}; return v[0]; }}\n")
                    .as_bytes(),
            );
            tu.extend_from_slice(SHARED_SPAN);
            for _ in 0..(18 + rng.below(18)) {
                tu.extend_from_slice(
                    ADVERSARIAL_SNIPPETS[rng.below(ADVERSARIAL_SNIPPETS.len())],
                );
            }
            // Inject deliberate TU-end leaks & deliberate live imbalances on specific TUs:
            match i {
                3 => tu.extend_from_slice(b"// unterminated line comment at EOF with {{{ ((("),
                5 => tu.extend_from_slice(b"/* unterminated block comment at EOF with {{{ ((( [[["),
                7 => tu.extend_from_slice(b"const char* leak_str = \"unterminated string {{{ ((("),
                9 => tu.extend_from_slice(b"char leak_chr = '{' ; char d = '"),
                11 => tu.extend_from_slice(b"auto leak_raw = R\"unclosed(never closed \" {{{ ((("),
                13 => tu.extend_from_slice(b"int trailing_slash = 42 /"),
                14 => tu.extend_from_slice(b"int trailing_backslash = 1; \\"),
                20 => {
                    // Deliberate LIVE code unmatched closers + openers to test non-zero counters!
                    let mut pre = b"}} ) ] ".to_vec();
                    pre.extend_from_slice(&tu);
                    pre.extend_from_slice(b" {{{ ( [[[\n");
                    tu = pre;
                }
                _ => {}
            }
            tu
        })
        .collect()
}

#[test]
fn adversarial_multi_tu_fused_frontend_parity_across_gb10_lavapipe_and_cpu() {
    let _vk_guard = lock_vk_test();
    let corpus = build_adversarial_corpus(64, 0xF05E_D000_2026_0001);
    let tus = as_slices(&corpus);
    let total_bytes: usize = tus.iter().map(|tu| tu.len()).sum();
    assert!(
        total_bytes > 256 * 256,
        "wave must exercise multi-level GPU scan spines ({total_bytes} B)"
    );

    let reference = build_fused_reference(&tus);

    // Algebraic proof that Pass 1 -> Pass 2 fusion matters:
    // TU #0 has ONLY balanced live code, while its comments/strings/raw-strings are packed with
    // unmatched `{`, `(`, `[`!
    assert!(
        reference.dyck[0].is_all_balanced(),
        "TU #0 live code delimiters must be completely balanced: {:?}",
        reference.dyck[0]
    );
    // TU #3, #5, #7 end inside unterminated comments/strings containing `{{{ (((`, yet their
    // LIVE code delimiters are 100% balanced, AND TU #4, #6, #8 right after them start cleanly in CODE!
    for clean_tu in [0usize, 1, 2, 3, 4, 5, 6, 7, 8] {
        assert!(
            reference.dyck[clean_tu].is_all_balanced(),
            "TU #{clean_tu} live code must be balanced despite comment/string traps: {:?}",
            reference.dyck[clean_tu]
        );
    }
    // Conversely, TU #20 has deliberate LIVE code unmatched delimiters (`}} ) ]` and `{{{ ( [[[`):
    assert_eq!(reference.dyck[20].braces.unmatched_closes, 2);
    assert_eq!(reference.dyck[20].braces.unmatched_opens, 3);
    assert_eq!(reference.dyck[20].parens.unmatched_closes, 1);
    assert_eq!(reference.dyck[20].parens.unmatched_opens, 1);
    assert_eq!(reference.dyck[20].brackets.unmatched_closes, 1);
    assert_eq!(reference.dyck[20].brackets.unmatched_opens, 3);

    let engines = parity_engines();
    for (label, engine) in &engines {
        // Unfused raw `dyck_multi_tu_wave` counts raw ASCII `{` inside comments/strings and FAILS balance on TU #0!
        let unfused_raw_braces = engine.dyck_multi_tu_wave(&tus, b'{', b'}').unwrap();
        assert!(
            !unfused_raw_braces[0].is_balanced,
            "{label}: unfused raw dyck scan must see fake '{{' inside comments/strings"
        );

        let before = engine.stats();
        // Warmup run (1 submit on Vulkan)
        let warm = engine
            .fused_frontend_multi_tu_wave(&tus)
            .unwrap_or_else(|e| panic!("{label} warmup failed: {e}"));
        assert_fused_matches_reference(label, &tus, &warm, &reference);
        assert!(warm.report.raw_string_spans > 0);
        // Fused Pass 1 -> Pass 2 filtered out every fake delimiter on the GPU!
        assert!(warm.tu_dyck(0).unwrap().is_all_balanced(), "{label}");
        drop(warm);

        let after_warm = engine.stats();
        assert_eq!(after_warm.waves - before.waves, 1, "{label}: 1 wave");

        // Second run: 100% UnifiedBuffer pool reuse (`0` new allocations!) + `1` vkQueueSubmit!
        let wave = engine
            .fused_frontend_multi_tu_wave(&tus)
            .unwrap_or_else(|e| panic!("{label} second wave failed: {e}"));
        assert_fused_matches_reference(label, &tus, &wave, &reference);

        if engine.vulkan_device().is_some() {
            assert_eq!(wave.report.backend, WaveBackend::Vulkan, "{label}");
            assert_eq!(wave.report.queue_submits, 1, "{label}");
            assert_eq!(
                wave.report.unified_buffer_allocations, 0,
                "{label}: expected 0 UnifiedBuffer allocations after warmup"
            );
            assert_eq!(
                wave.report.unified_buffer_reuses, 5,
                "{label}: all 5 UnifiedBuffers must be served from the pool"
            );
            assert!(wave.is_unified_buffer_backed(), "{label}");
            assert!(wave.is_zero_copy_coherent_cached(), "{label}");
        } else {
            assert_eq!(wave.report.backend, WaveBackend::Cpu, "{label}");
            assert_eq!(wave.report.queue_submits, 0, "{label}");
        }

        // Verify O(1) span hashes of SHARED_SPAN across TU #0 and TU #63 match!
        let pos0 = corpus[0]
            .windows(SHARED_SPAN.len())
            .position(|w| w == SHARED_SPAN)
            .unwrap();
        let pos63 = corpus[63]
            .windows(SHARED_SPAN.len())
            .position(|w| w == SHARED_SPAN)
            .unwrap();
        let h0 = wave
            .hash_tu_span(0, pos0, pos0 + SHARED_SPAN.len())
            .unwrap();
        let h63 = wave
            .hash_tu_span(63, pos63, pos63 + SHARED_SPAN.len())
            .unwrap();
        assert_eq!(h0, h63, "{label}");
        assert_eq!(h0, reference_span_hash(SHARED_SPAN), "{label}");
    }
}

// ============================================================================
// 3. Khronos Validation Layer + Synchronization Validation (`SYNC-HAZARD` = 0)
// ============================================================================

#[test]
fn fused_frontend_pipeline_is_clean_under_khronos_sync_validation() {
    let _vk_guard = lock_vk_test();
    if std::env::var_os(VALIDATION_CHILD_ENV).is_some() {
        return;
    }
    if std::env::var_os("GPUCC_PURE_SANDBOX").is_some() {
        eprintln!("SKIP validation child: GPUCC_PURE_SANDBOX is set");
        return;
    }
    if gpucc_vk::device::VulkanInstance::new().is_err() {
        eprintln!("SKIP: no Vulkan 1.4 loader");
        return;
    }

    let exe = std::env::current_exe().expect("current_exe");
    let output = std::process::Command::new(exe)
        .args([
            EXHAUSTIVE_BYTES_TEST,
            ADVERSARIAL_FUSED_TEST,
            "--exact",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(VALIDATION_CHILD_ENV, "1")
        .env("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation")
        .env("VK_LAYER_VALIDATE_SYNC", "1")
        .env("VK_LAYER_REPORT_FLAGS", "info,warn,perf,error")
        .output()
        .expect("spawn validation child");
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
        "validation layer reported {} finding(s):\n{}\n--- full child output ---\n{text}",
        findings.len(),
        findings.join("\n")
    );
    assert!(
        output.status.success() && text.contains("test result: ok. 2 passed"),
        "validation child failed:\n{text}"
    );
    println!(
        "Khronos validation (core + synchronization) active on {} Vulkan instance(s): \
         0 errors, 0 warnings, 0 SYNC-HAZARDs across exhaustive-256 and adversarial fused multi-TU tests",
        text.matches("Current Validation Enabled").count()
    );
}

// ============================================================================
// 4. Honest Throughput Benchmark: Unfused Multi-Submit vs Fused Single-Submit
//    across 64–256 TUs (~1–8 MiB) on Grace-Blackwell Unified Memory
// ============================================================================

fn build_benchmark_corpus(tu_count: usize, target_bytes_per_tu: usize) -> Vec<Vec<u8>> {
    let mut rng = XorShift(0xBEEF_CAFE_2026_1400 ^ (tu_count as u64));
    // Realistic C++/CUDA TU body (~32 KiB per TU -> 64 TUs = 2 MiB, 128 TUs = 4 MiB, 256 TUs = 8 MiB)
    // without raw strings on 95% of TUs and with raw strings/comments/strings on 5% of TUs.
    const NORMAL_LINES: &[&[u8]] = &[
        b"// device helper kernel comment with unmatched { ( [ delimiters\n",
        b"/* block comment with { ( [ */ static inline int mix_step(int a, int b) { return ((a * 33) ^ (b + 17)); }\n",
        b"const char* kTag = \"shader_kernel_{([_literal\"; char kSep = '{';\n",
        b"template <int N> struct VecTile { float data[N]; float get(int i) const { return data[(i & (N - 1))]; } };\n",
        b"int reduce_tile(const int* xs, int n) { int acc = 0; for (int i = 0; i < n; ++i) { acc += (xs[i] * (i + 1)); } return acc; }\n",
    ];
    (0..tu_count)
        .map(|i| {
            let mut tu = Vec::with_capacity(target_bytes_per_tu + 256);
            tu.extend_from_slice(format!("// TU #{i}\n").as_bytes());
            if i % 20 == 7 {
                tu.extend_from_slice(
                    b"auto kRawDoc = R\"doc(embedded PTX { .reg .u32 %r<4>; ( [ )doc\";\n",
                );
            }
            while tu.len() < target_bytes_per_tu {
                tu.extend_from_slice(NORMAL_LINES[rng.below(NORMAL_LINES.len())]);
            }
            tu
        })
        .collect()
}

/// Unfused 5-submit baseline producing the EXACT same code-only semantic outputs:
/// 1. `lex_multi_tu_wave` (Submit #1 + CPU prepass/postpass),
/// 2. CPU-filtered code-only source buffers for `{}` / `()` / `[]` + 3 `dyck_multi_tu_wave` scans
///    (Submits #2, #3, #4 — required because raw `dyck_multi_tu_wave` otherwise miscounts comments/strings!),
/// 3. `hash_multi_tu_wave` (Submit #5).
fn run_unfused_five_submit_baseline(
    engine: &AdaptiveWaveEngine,
    tus: &[&[u8]],
) -> (Vec<Vec<u8>>, Vec<TuCodeDyckSummaries>, Vec<PolyHashEndo64>, u32) {
    let before = engine.stats();
    let lex = engine.lex_multi_tu_wave(tus).expect("unfused lex");
    let states = lex.into_tu_states();

    // Filter non-CODE bytes to space `' '` so `dyck_multi_tu_wave` counts only live-code delimiters.
    let filtered_owned: Vec<Vec<u8>> = tus
        .iter()
        .zip(&states)
        .map(|(tu, st)| {
            tu.iter()
                .zip(st)
                .map(|(&b, &s)| if s == lex_state::CODE { b } else { b' ' })
                .collect()
        })
        .collect();
    let filtered_slices = as_slices(&filtered_owned);

    let braces = engine
        .dyck_multi_tu_wave(&filtered_slices, b'{', b'}')
        .expect("unfused braces");
    let parens = engine
        .dyck_multi_tu_wave(&filtered_slices, b'(', b')')
        .expect("unfused parens");
    let brackets = engine
        .dyck_multi_tu_wave(&filtered_slices, b'[', b']')
        .expect("unfused brackets");
    let hashes = engine.hash_multi_tu_wave(tus).expect("unfused hash");

    let dyck: Vec<TuCodeDyckSummaries> = (0..tus.len())
        .map(|i| TuCodeDyckSummaries {
            braces: braces[i],
            parens: parens[i],
            brackets: brackets[i],
        })
        .collect();
    let prefixes = hashes.prefixes().to_vec();
    drop(hashes);

    let after = engine.stats();
    let submits = (after.vulkan_waves - before.vulkan_waves) as u32;
    (states, dyck, prefixes, submits)
}

fn mb_per_sec(bytes: usize, dt: Duration) -> f64 {
    if dt.is_zero() {
        0.0
    } else {
        (bytes as f64) / 1e6 / dt.as_secs_f64()
    }
}

#[test]
fn fused_vs_unfused_multi_tu_throughput_benchmark_64_to_256_tus() {
    let _vk_guard = lock_vk_test();
    let engine = AdaptiveWaveEngine::auto();
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    println!(
        "\n=== Grace-Blackwell Zero-Copy Fused vs Unfused Multi-TU Frontend Benchmark ({profile}) ==="
    );
    println!("  Engine: {}", engine.describe());

    let cpu_engine = engine_with(WaveDevicePreference::ForceCpu, DEFAULT_GPU_MIN_GRAIN);

    for (tu_count, per_tu_bytes) in [(64usize, 16_384usize), (128, 32_768), (256, 32_768)] {
        let corpus = build_benchmark_corpus(tu_count, per_tu_bytes);
        let tus = as_slices(&corpus);
        let total_bytes: usize = tus.iter().map(|tu| tu.len()).sum();
        assert!(total_bytes >= 1_000_000);

        // Warmup both unfused and fused pools on `engine` so timed runs measure steady-state reuse.
        let (unf_states, unf_dyck, unf_hashes, unf_submits_warm) =
            run_unfused_five_submit_baseline(&engine, &tus);
        let fused_warm = engine
            .fused_frontend_multi_tu_wave(&tus)
            .expect("fused warmup");
        assert_eq!(fused_warm.to_all_tu_states(), unf_states);
        assert_eq!(fused_warm.all_tu_dyck(), unf_dyck.as_slice());
        assert_eq!(fused_warm.hash_index().prefixes(), unf_hashes.as_slice());
        drop(fused_warm);

        // Also check bit-exact parity against multi-threaded ForceCpu on the 64-TU 1 MiB wave!
        if tu_count == 64 {
            let cpu_fused = cpu_engine
                .fused_frontend_multi_tu_wave(&tus)
                .expect("cpu fused");
            assert_eq!(cpu_fused.report.backend, WaveBackend::Cpu);
            assert_eq!(cpu_fused.report.queue_submits, 0);
            assert_eq!(cpu_fused.to_all_tu_states(), unf_states);
            assert_eq!(cpu_fused.all_tu_dyck(), unf_dyck.as_slice());
            assert_eq!(cpu_fused.hash_index().prefixes(), unf_hashes.as_slice());
        }

        let runs = 3usize;
        let mut unfused_best = Duration::MAX;
        let mut unfused_submits = unf_submits_warm;
        for _ in 0..runs {
            let before_allocs = engine.stats().unified_buffer_allocations;
            let t0 = Instant::now();
            let (_, _, _, subs) = run_unfused_five_submit_baseline(&engine, &tus);
            unfused_best = unfused_best.min(t0.elapsed());
            unfused_submits = subs;
            assert_eq!(
                engine.stats().unified_buffer_allocations,
                before_allocs,
                "unfused pool must not reallocate after warmup"
            );
        }

        let mut fused_best_wall = Duration::MAX;
        let mut fused_best_gpu = Duration::MAX;
        let mut fused_submits = 0u32;
        let mut fused_allocs = 0u32;
        let mut fused_reuses = 0u32;
        for _ in 0..runs {
            let before_allocs = engine.stats().unified_buffer_allocations;
            let t0 = Instant::now();
            let wave = engine
                .fused_frontend_multi_tu_wave(&tus)
                .expect("fused timed");
            let wall = t0.elapsed();
            fused_best_wall = fused_best_wall.min(wall);
            fused_best_gpu = fused_best_gpu.min(wave.report.compute_time);
            fused_submits = wave.report.queue_submits;
            fused_allocs = wave.report.unified_buffer_allocations;
            fused_reuses = wave.report.unified_buffer_reuses;
            drop(wave);
            assert_eq!(
                engine.stats().unified_buffer_allocations,
                before_allocs,
                "fused pool must have 0 allocations after warmup"
            );
        }

        let mut cpu_best = Duration::MAX;
        for _ in 0..runs {
            let t0 = Instant::now();
            let wave = cpu_engine
                .fused_frontend_multi_tu_wave(&tus)
                .expect("cpu timed");
            cpu_best = cpu_best.min(t0.elapsed());
            drop(wave);
        }

        if engine.vulkan_device().is_some() {
            assert_eq!(unfused_submits, 5);
            assert_eq!(fused_submits, 1);
            assert_eq!(fused_allocs, 0);
            assert_eq!(fused_reuses, 5);
        }

        println!(
            "  [{tu_count:>3} TUs | {:>6.2} MiB ({total_bytes} B)]",
            (total_bytes as f64) / (1024.0 * 1024.0)
        );
        println!(
            "      Unfused 5-Pass Host-Expanded : {:>8.3} ms ({:>8.2} MB/s) | vkQueueSubmit={} | allocs_after_warmup=0",
            unfused_best.as_secs_f64() * 1e3,
            mb_per_sec(total_bytes, unfused_best),
            unfused_submits,
        );
        println!(
            "      Fused 1-Submit Zero-Copy     : {:>8.3} ms ({:>8.2} MB/s) [GPU fence {:>7.3} ms] | vkQueueSubmit={} | allocs_after_warmup={} (pool_reuses={}) | speedup {:.2}x",
            fused_best_wall.as_secs_f64() * 1e3,
            mb_per_sec(total_bytes, fused_best_wall),
            fused_best_gpu.as_secs_f64() * 1e3,
            fused_submits,
            fused_allocs,
            fused_reuses,
            unfused_best.as_secs_f64() / fused_best_wall.as_secs_f64().max(1e-9),
        );
        println!(
            "      Multi-Threaded CPU Fallback  : {:>8.3} ms ({:>8.2} MB/s) [{} threads]",
            cpu_best.as_secs_f64() * 1e3,
            mb_per_sec(total_bytes, cpu_best),
            cpu_engine.cpu_threads(),
        );
    }

    // Extra standalone pure-Rust unit check on `cpu_inclusive_scan` vs `cpu_code_only_dyck_summaries`
    let sample = b"int f() { /* {{{ */ return (1 + [2]); }";
    let st = cpu_lex_cpp20_source_states(sample);
    let summary = cpu_code_only_dyck_summaries(sample, &st);
    let manual_braces: Vec<BicyclicDyck> = sample
        .iter()
        .zip(&st)
        .map(|(&b, &s)| match (s == lex_state::CODE, b) {
            (true, b'{') => BicyclicDyck::OPEN,
            (true, b'}') => BicyclicDyck::CLOSE,
            _ => BicyclicDyck::NEUTRAL,
        })
        .collect();
    let scanned = cpu_inclusive_scan(&manual_braces);
    assert_eq!(
        summary.braces,
        TuDyckSummary {
            unmatched_closes: scanned.last().unwrap().closes,
            unmatched_opens: scanned.last().unwrap().opens,
            max_depth: scanned.iter().map(|p| p.opens).max().unwrap(),
            is_balanced: scanned.last().unwrap().is_balanced(),
        }
    );
}
