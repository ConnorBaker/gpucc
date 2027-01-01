//! Verification & throughput benchmark for the register-coarsened, tile-summary fused multi-TU
//! frontend (`FusedTileStage::{TileReduce, TilePropagate, Finalize}`).
//!
//! The fused wave no longer stores any per-byte monoid element in DRAM: every thread maps `K`
//! source bytes in registers (`K = 8` for lex+dyck waves, `K = 4` for waves that also write the
//! hash table), every 256-thread workgroup scans its tile in shared memory, and only one
//! `LexEndo16` / `PolyHashEndo64` / 3-lane `BicyclicDyck` summary per tile reaches the spine scans.
//! This file checks exactly the places that design can go wrong, in both output modes
//! (`FusedFrontendOptions::FULL` and `::LEX_DYCK`):
//!
//!   1. TU boundaries, empty-TU runs, line splices, `ud-suffix` chains, raw strings, comments and
//!      delimiter nests placed on / around every thread (`K`-byte) and tile (`256 * K`-byte) edge,
//!      plus a seeded fuzzer — bit-exact on NVIDIA GB10, Mesa `lavapipe` and the CPU fallback.
//!   2. `spirv-val --target-env vulkan1.4` + a structural audit of all 18 emitted kernel variants.
//!   3. Zero errors, warnings and `SYNC-HAZARD`s under `VK_LAYER_KHRONOS_validation` with
//!      `VK_LAYER_VALIDATE_SYNC=1`.
//!   4. A reproducible throughput comparison over 64 TUs (1 MiB), 128 TUs (4 MiB) and 256 TUs
//!      (8 MiB): unfused 5-submit baseline, 20-thread CPU fallback, fused full, fused lex+dyck.
//!      Run it with `cargo test --release -p gpucc-vk --test fused_tile_frontend -- --nocapture`.

use gpucc_vk::device::{DeviceKind, VulkanInstance};
use gpucc_vk::monoid::{
    Monoid, PolyHashEndo64, cpu_lex_cpp20_source_states, extract_cpp20_raw_string_spans, lex_state,
};
use gpucc_vk::spirv_emit::validate_spirv_vulkan14;
use gpucc_vk::spirv_fused_tile::{
    FusedTileConfig, FusedTilePushConstants, FusedTileStage, emit_fused_tile_spirv,
};
use gpucc_vk::wave_batch::{
    AdaptiveWaveEngine, DEFAULT_GPU_MIN_GRAIN, FusedMultiTuFrontendWave, TuCodeDyckSummaries,
    WaveBackend, WaveDevicePreference, WaveEngineConfig, cpu_code_only_dyck_summaries,
    rank_wave_devices,
};
use gpucc_vk::{
    FUSED_TILE_WORDS_PER_THREAD, FUSED_TILE_WORDS_PER_THREAD_WITH_HASH, FusedFrontendOptions,
    VulkanComputeEngine,
};
use std::collections::BTreeSet;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Process-local lock serializing independent `VkInstance` lifecycles in this test binary.
static VK_TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_vk_test() -> MutexGuard<'static, ()> {
    VK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

const VALIDATION_CHILD_ENV: &str = "GPUCC_FUSED_TILE_VALIDATION_CHILD";
const TILE_EDGE_TEST: &str =
    "tile_and_thread_edge_adversarial_parity_in_both_modes_on_gb10_lavapipe_and_cpu";
const DIRECT_SUBMIT_TEST: &str = "direct_submit_with_options_honours_the_hash_output_contract";
const HOSTILE_SENTINEL_TEST: &str =
    "direct_submit_ignores_hostile_boundary_sentinel_bytes_on_every_device";

fn pure_sandbox() -> bool {
    std::env::var_os("GPUCC_PURE_SANDBOX").is_some()
}

fn expect_dual_default_icds() -> bool {
    std::path::Path::new("/dev/nvidia0").exists()
        && !pure_sandbox()
        && std::env::var_os("VULKAN_LIB").is_none()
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
    if pure_sandbox() {
        eprintln!("[SKIP] Vulkan engines: GPUCC_PURE_SANDBOX is set (CPU fallback only)");
    } else {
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
                        "[SKIP] {label}: {}",
                        engine.vulkan_unavailable_reason().unwrap_or("no reason")
                    );
                }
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

const MODES: [FusedFrontendOptions; 2] =
    [FusedFrontendOptions::FULL, FusedFrontendOptions::LEX_DYCK];

/// `(K, 256 * K)`: source bytes one thread / one workgroup tile covers in `options` mode.
fn geometry(options: FusedFrontendOptions) -> (usize, usize) {
    let cfg = options.tile_config();
    (cfg.bytes_per_thread() as usize, cfg.tile_bytes() as usize)
}

/// The largest thread / tile of the two modes (every edge of the smaller one is an edge, or a
/// half-way point, of the larger one).
fn max_geometry() -> (usize, usize) {
    let (a, b) = (geometry(MODES[0]), geometry(MODES[1]));
    (a.0.max(b.0), a.1.max(b.1))
}

// ============================================================================
// Independent per-TU reference (standalone CPU lexer, one TU at a time)
// ============================================================================

struct Reference {
    states: Vec<Vec<u8>>,
    dyck: Vec<TuCodeDyckSummaries>,
    hash_prefixes: Vec<PolyHashEndo64>,
    tu_hashes: Vec<u64>,
}

fn build_reference(tus: &[&[u8]]) -> Reference {
    let states: Vec<Vec<u8>> = tus.iter().map(|tu| cpu_lex_cpp20_source_states(tu)).collect();
    let dyck = tus
        .iter()
        .zip(&states)
        .map(|(tu, st)| cpu_code_only_dyck_summaries(tu, st))
        .collect();
    let mut hash_prefixes = vec![PolyHashEndo64::IDENTITY];
    let mut acc = PolyHashEndo64::IDENTITY;
    let mut tu_hashes = Vec::with_capacity(tus.len());
    for tu in tus {
        let mut own = PolyHashEndo64::IDENTITY;
        for &b in *tu {
            acc = acc.combine(&PolyHashEndo64::from_byte(b));
            own = own.combine(&PolyHashEndo64::from_byte(b));
            hash_prefixes.push(acc);
        }
        tu_hashes.push(own.hash);
    }
    Reference {
        states,
        dyck,
        hash_prefixes,
        tu_hashes,
    }
}

fn assert_wave_matches(
    label: &str,
    tus: &[&[u8]],
    wave: &FusedMultiTuFrontendWave,
    reference: &Reference,
    options: FusedFrontendOptions,
) {
    assert_eq!(wave.tu_count(), tus.len(), "{label}: tu_count");
    for (i, tu) in tus.iter().enumerate() {
        assert_eq!(wave.tu_len(i), Some(tu.len()), "{label}: TU #{i} len");
        let got = wave.tu_states(i).unwrap();
        let want = reference.states[i].as_slice();
        if got != want {
            let at = got.iter().zip(want).position(|(a, b)| a != b).unwrap_or(0);
            let lo = at.saturating_sub(24);
            let hi = (at + 24).min(tu.len());
            panic!(
                "{label}: lexical states diverged on TU #{i} (len {}) at byte {at}: got {}, \
                 expected {}; source around it: {:?}",
                tu.len(),
                got[at],
                want[at],
                String::from_utf8_lossy(&tu[lo..hi])
            );
        }
        assert_eq!(
            wave.tu_end_state(i),
            Some(want.last().copied().unwrap_or(lex_state::CODE)),
            "{label}: TU #{i} end state"
        );
        assert_eq!(
            wave.tu_dyck(i),
            Some(&reference.dyck[i]),
            "{label}: code-only Dyck summary mismatch on TU #{i} (len {})",
            tu.len()
        );
        if options.compute_hash_index {
            assert_eq!(
                wave.hash_tu(i),
                Some(reference.tu_hashes[i]),
                "{label}: whole-TU PolyHashEndo64 mismatch on TU #{i}"
            );
        } else {
            assert_eq!(wave.hash_tu(i), None, "{label}: lex+dyck wave must have no hashes");
            assert_eq!(wave.hash_tu_span(i, 0, 0), None, "{label}");
        }
    }
    assert_eq!(wave.has_hash_index(), options.compute_hash_index, "{label}");
    if options.compute_hash_index {
        let got = wave.hash_index().prefixes();
        let want = reference.hash_prefixes.as_slice();
        if got != want {
            let at = got.iter().zip(want).position(|(a, b)| a != b);
            panic!(
                "{label}: PolyHashEndo64 prefix table mismatch (len {} vs {}), first diff at {at:?}",
                got.len(),
                want.len()
            );
        }
    } else {
        assert!(wave.hash_index().prefixes().is_empty(), "{label}");
        assert!(!wave.hash_index().has_prefixes(), "{label}");
    }
}

/// Run `tus` through `engine` in both modes (twice each: cold pool, then dirty reused pool).
fn check_wave_in_both_modes(label: &str, engine: &AdaptiveWaveEngine, tus: &[&[u8]]) {
    let reference = build_reference(tus);
    let n_flat: usize = tus.iter().map(|tu| tu.len()).sum::<usize>() + tus.len().saturating_sub(1);
    for options in MODES {
        let tag = format!("{label} [{options:?}]");
        for round in 0..2 {
            let wave = engine
                .fused_frontend_multi_tu_wave_with_options(tus, options)
                .unwrap_or_else(|e| panic!("{tag} round {round} failed: {e}"));
            assert_wave_matches(&tag, tus, &wave, &reference, options);
            if engine.vulkan_device().is_some() && n_flat > 0 {
                assert_eq!(wave.report.backend, WaveBackend::Vulkan, "{tag}");
                assert_eq!(wave.report.queue_submits, 1, "{tag}");
                assert!(wave.is_unified_buffer_backed(), "{tag}");
                if round == 1 {
                    assert_eq!(wave.report.unified_buffer_allocations, 0, "{tag}");
                    assert_eq!(
                        wave.report.unified_buffer_reuses,
                        if options.compute_hash_index { 5 } else { 4 },
                        "{tag}: the lex+dyck wave must not even acquire a hash slab"
                    );
                }
            } else {
                assert_eq!(wave.report.backend, WaveBackend::Cpu, "{tag}");
                assert_eq!(wave.report.queue_submits, 0, "{tag}");
            }
        }
    }
    // The dedicated entry point is the LEX_DYCK mode.
    let fast = engine
        .fused_lex_dyck_multi_tu_wave(tus)
        .unwrap_or_else(|e| panic!("{label}: fused_lex_dyck_multi_tu_wave failed: {e}"));
    assert_wave_matches(label, tus, &fast, &reference, FusedFrontendOptions::LEX_DYCK);
}

// ============================================================================
// 1. Thread / tile edge adversarial corpora
// ============================================================================

/// Live code whose three delimiter lanes are nested `depth` deep and stay open for `hold` bytes.
fn nest(depth: usize, hold: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(6 * depth + hold);
    for d in 0..depth {
        out.push([b'{', b'(', b'['][d % 3]);
    }
    out.extend(std::iter::repeat_n(b' ', hold));
    for d in (0..depth).rev() {
        out.push([b'}', b')', b']'][d % 3]);
    }
    out
}

/// TUs whose boundaries land exactly on, one before and one after thread and tile edges.
fn edge_aligned_corpus(k: usize, tile: usize) -> Vec<Vec<u8>> {
    let fillers: [&[u8]; 6] = [
        b"int f(int a) { return (a + v[a]); }\n",
        b"// comment with unmatched { ( [ delimiters\n",
        b"const char* s = \"str with } ) ] inside\"; char c = '{';\n",
        b"/* block { ( [ */ x = y / (z + 1);\n",
        b"auto r = R\"d(raw { ( [ )d\"; auto u = \"lit\"_suffix;\n",
        b"#define M(a) \\\n  { (a) } \\\r\n  [0]\n",
    ];
    let mut tus = Vec::new();
    let mut flat = 0usize;
    let mut pick = 0usize;
    // Every `target` is a flat index the next TU boundary must land on.
    let mut targets: Vec<usize> = Vec::new();
    for edge in [k, 2 * k, tile - k, tile, tile + k, 2 * tile, 3 * tile, 5 * tile] {
        for delta in [-1isize, 0, 1] {
            targets.push((edge as isize + delta) as usize);
        }
    }
    targets.sort_unstable();
    targets.dedup();
    let mut base = 0usize;
    for round in 0..3 {
        for &t in &targets {
            let boundary_at = base + t;
            if boundary_at < flat {
                continue;
            }
            // Fill the TU so its boundary sentinel sits at `boundary_at`.
            let len = boundary_at - flat;
            let mut tu = Vec::with_capacity(len);
            while tu.len() < len {
                let f = fillers[(pick + round) % fillers.len()];
                pick += 1;
                let room = len - tu.len();
                tu.extend_from_slice(&f[..f.len().min(room)]);
            }
            flat += tu.len() + 1;
            tus.push(tu);
        }
        base = flat.next_multiple_of(tile) + round * k;
    }
    // Runs of empty TUs (several boundaries inside one thread's `K` bytes), then 1..K-byte TUs.
    tus.extend(std::iter::repeat_n(Vec::new(), 2 * k + 3));
    for len in 0..(2 * k + 2) {
        tus.push(b"{([x])};".iter().cycle().take(len).copied().collect());
    }
    tus.extend(std::iter::repeat_n(Vec::new(), 3));
    tus
}

/// Long-range carries: nests, literals, comments, raw strings and splice chains spanning tiles.
fn long_range_corpus() -> Vec<Vec<u8>> {
    let (k, tile) = max_geometry();
    let mut tus: Vec<Vec<u8>> = Vec::new();

    // Peak depth reached several tiles after the TU start, then fully unwound.
    tus.push(nest(3 * tile + 17, 2 * tile + 5));
    // Unmatched closers first (in the TU's first tile), then a peak in a later tile.
    let mut v = b"}}} )) ] ".to_vec();
    v.extend(nest(tile + k + 1, 7));
    v.extend_from_slice(b" {{ ( [[[[");
    tus.push(v);
    // A TU that starts mid-tile and whose peak is in its first (partial) tile.
    tus.push(nest(40, 3));
    tus.push(nest(tile / 2, tile));
    // Delimiters hidden by a comment / string / raw string that spans > 2 tiles.
    for (open, close) in [
        (&b"/* "[..], &b" */"[..]),
        (b"\"", b"\""),
        (b"R\"xy(", b")xy\""),
        (b"// ", b"\n"),
    ] {
        let mut tu = b"int before = (1 + [2]); ".to_vec();
        tu.extend_from_slice(open);
        for i in 0..(2 * tile + 3 * k + 5) {
            tu.push([b'{', b'(', b'[', b'}', b' ', b'x'][i % 6]);
        }
        tu.extend_from_slice(close);
        tu.extend_from_slice(b" int after[2] = {(3), [4]};\n");
        tus.push(tu);
    }
    // Unterminated literals bleeding to the TU end, followed by live code in the next TU.
    tus.push(b"char* leak = \"never closed {{{ (((".to_vec());
    tus.push(b"{ int live_after_leak = (1); }".to_vec());
    tus.push(b"/* never closed [[[".to_vec());
    tus.push(b"[ ( { } ) ]".to_vec());

    // Splice chains of every phase, so `\` LF / `\` CR LF straddle thread and tile edges, each
    // ending in a post-literal `ud-suffix` (the backward walk must cross threads and tiles).
    for phase in 0..(k + 3) {
        let mut tu = vec![b' '; phase];
        tu.extend_from_slice(b"auto a = \"lit\"");
        for i in 0..(tile / 2 + 5 * k) {
            tu.extend_from_slice(if i % 3 == 2 { b"\\\r\n" } else { b"\\\n" });
        }
        tu.extend_from_slice(b"_ud; int z = {(1)}; auto b = 'c'\\\n\\\n_x; R\\\n\"q({[)q\";\n");
        tus.push(tu);
    }
    // Back-to-back raw strings: one thread's `K` bytes hold the closer of one span and the opener
    // (or all) of the next, at every phase; the last one is left unterminated.
    for phase in 0..(k + 1) {
        let mut tu = vec![b';'; phase];
        for i in 0..(3 * k + 2) {
            tu.extend_from_slice(match i % 4 {
                0 => &b"R\"({)\" "[..],
                1 => b"R\"()\" ",
                2 => b"R\"a(])a\"[",
                _ => b"R\"(\")\"}",
            });
        }
        tu.extend_from_slice(b" ( R\"z(never closed {{{");
        tus.push(tu);
    }
    // A splice chain that is the whole TU, and chains cut off by the TU end.
    tus.push(b"\\\n".repeat(tile));
    tus.push(b"x = \"s\"\\".to_vec());
    tus.push(b"\n_not_a_suffix = 1; \\\r".to_vec());
    tus.push(b"\n{ }".to_vec());
    tus
}

fn fuzz_corpus(seed: u64, tu_count: usize) -> Vec<Vec<u8>> {
    const ALPHABET: &[u8] = b"{}()[]\"'/*\\\n\rR_ax0 ;=";
    const SNIPPETS: &[&[u8]] = &[
        b"\\\n",
        b"\\\r\n",
        b"R\"(",
        b")\"",
        b"R\"ab(",
        b")ab\"",
        b"/*",
        b"*/",
        b"//",
        b"\"_s",
        b"'a'",
        b"{{{",
        b"}}}",
        b"(([[",
        b"]]))",
    ];
    let (k, tile) = max_geometry();
    let mut rng = XorShift(seed | 1);
    (0..tu_count)
        .map(|_| {
            let len = match rng.below(10) {
                0 => 0,
                1 => rng.below(k + 2),
                2 => tile - 2 + rng.below(5),
                3 => rng.below(3 * tile),
                _ => rng.below(400),
            };
            let mut tu = Vec::with_capacity(len + 8);
            while tu.len() < len {
                if rng.below(4) == 0 {
                    tu.extend_from_slice(SNIPPETS[rng.below(SNIPPETS.len())]);
                } else {
                    tu.push(ALPHABET[rng.below(ALPHABET.len())]);
                }
            }
            tu.truncate(len);
            tu
        })
        .collect()
}

/// Exhaustive `16` incoming C++20 DFA state drivers x all `256` byte values `0u8..=255`.
fn exhaustive_16x256_byte_corpus() -> Vec<Vec<u8>> {
    const STATE_DRIVERS: &[&[u8]] = &[
        b" ",    // 0: CODE
        b"abc",  // 1: IDENT
        b" u",   // 2: PREFIX_U
        b" u8",  // 3: PREFIX_L_U_U8
        b" R",   // 4: RAW_PREFIX_R
        b" 12",  // 5: PP_NUM
        b" 1'",  // 6: PP_NUM_SEP
        b" 1e",  // 7: PP_NUM_EXP
        b" /",   // 8: SLASH
        b"//c",  // 9: LINE_COM
        b"/*c",  // 10: BLOCK_COM
        b"/**",  // 11: BLOCK_STAR
        b"\"s",  // 12: STR
        b"\"\\", // 13: STR_ESC
        b"'c",   // 14: CHR
        b"'\\",  // 15: CHR_ESC
    ];
    let mut tus = Vec::with_capacity(STATE_DRIVERS.len());
    for &driver in STATE_DRIVERS {
        let mut tu = Vec::with_capacity(256 * (driver.len() + 8));
        for byte in 0u8..=255 {
            tu.extend_from_slice(driver);
            tu.push(byte);
            tu.extend_from_slice(b"\n*/\"'\n");
        }
        tus.push(tu);
    }
    tus
}

#[test]
fn tile_and_thread_edge_adversarial_parity_in_both_modes_on_gb10_lavapipe_and_cpu() {
    let _vk_guard = lock_vk_test();
    let (k, tile) = max_geometry();
    let mut edge = Vec::new();
    for options in MODES {
        let (mode_k, mode_tile) = geometry(options);
        assert_eq!(mode_tile, 256 * mode_k);
        edge.extend(edge_aligned_corpus(mode_k, mode_tile));
    }
    let long = long_range_corpus();
    let mut mixed = long.clone();
    mixed.extend(edge.iter().cloned());
    mixed.extend(fuzz_corpus(0x71CE_0001, 200));
    let corpora: Vec<(&str, Vec<Vec<u8>>)> = vec![
        ("exhaustive 16-state x 256-byte transitions", exhaustive_16x256_byte_corpus()),
        ("edge-aligned TU boundaries", edge),
        ("long-range carries", long),
        ("fuzz #1", fuzz_corpus(0x71CE_F00D, 600)),
        ("fuzz #2", fuzz_corpus(0xBADC_0FFE, 350)),
        ("mixed", mixed),
        ("single byte", vec![b"{".to_vec()]),
        ("exactly one thread", vec![b"{([x])};".iter().cycle().take(k).copied().collect()]),
        ("exactly one tile", vec![nest(tile / 2, 0)]),
        ("one tile + 1", vec![nest(tile / 2, 1)]),
        ("empty wave", vec![]),
        ("two empty TUs", vec![Vec::new(), Vec::new()]),
    ];
    // The multi-tile corpora must reach a 2-level Dyck spine scan (`3 * n_tiles + 2 > 256`).
    let mixed_bytes: usize = corpora[5].1.iter().map(Vec::len).sum();
    assert!(mixed_bytes > 86 * tile, "mixed corpus too small: {mixed_bytes} B");

    let engines = parity_engines();
    for (name, corpus) in &corpora {
        let tus = as_slices(corpus);
        for (engine_label, engine) in &engines {
            check_wave_in_both_modes(&format!("{engine_label} / {name}"), engine, &tus);
        }
    }

    // Algebraic Pass 1 -> Pass 2 fusion proof + O(1) cross-TU SHARED_SPAN hash parity + 640 MiB domain guard.
    const SHARED_SPAN: &[u8] =
        b"static constexpr const char* kFusedToken = \"gpucc::fused::zero_copy_gb10\";\n";
    let fusion_tu_a = [
        b"int entry_a(int x) { return (x + [x]{ return 1; }()); }\n".as_slice(),
        b"/* block {{{ ((( [[[ */ // line {{{ ((( [[[\n",
        b"const char* s = \"{{{ ((( [[[\"; auto r = R\"raw({{{ ((( [[[)raw\";\n",
        SHARED_SPAN,
    ]
    .concat();
    let fusion_tu_b = [
        SHARED_SPAN,
        b"int entry_b(int y) { int v[1] = {(y + 2)}; return v[0]; }\n",
    ]
    .concat();
    let fusion_tus = [fusion_tu_a.as_slice(), fusion_tu_b.as_slice()];
    let huge_tu = vec![0u8; 1 << 25];
    let huge_wave = vec![huge_tu.as_slice(); 20]; // 640 MiB > 512 MiB 3-lane u32 domain

    for (engine_label, engine) in &engines {
        let unfused_braces = engine.dyck_multi_tu_wave(&fusion_tus, b'{', b'}').unwrap();
        assert!(
            !unfused_braces[0].is_balanced,
            "{engine_label}: unfused raw dyck scan must see fake '{{' inside comments/strings"
        );
        check_wave_in_both_modes(&format!("{engine_label} / fusion-proof"), engine, &fusion_tus);
        let full_wave = engine.fused_frontend_multi_tu_wave(&fusion_tus).unwrap();
        assert!(full_wave.tu_dyck(0).unwrap().is_all_balanced(), "{engine_label}");
        let pos_a = fusion_tu_a
            .windows(SHARED_SPAN.len())
            .position(|w| w == SHARED_SPAN)
            .unwrap();
        assert_eq!(
            full_wave.hash_tu_span(0, pos_a, pos_a + SHARED_SPAN.len()),
            full_wave.hash_tu_span(1, 0, SHARED_SPAN.len()),
            "{engine_label}: cross-TU O(1) span hash mismatch"
        );

        let before = engine.stats();
        for options in MODES {
            let err = engine
                .fused_frontend_multi_tu_wave_with_options(&huge_wave, options)
                .unwrap_err();
            assert!(err.contains("associativity domain"), "{engine_label}: {err}");
        }
        assert_eq!(engine.stats(), before, "{engine_label}: refused wave must not touch stats");
    }

    println!(
        "fused tile frontend: {} corpora x {} engine(s) x 2 modes bit-exact (full: K = {} B/thread, \
         lex+dyck: K = {} B/thread)",
        corpora.len(),
        engines.len(),
        geometry(FusedFrontendOptions::FULL).0,
        geometry(FusedFrontendOptions::LEX_DYCK).0,
    );
}

// ============================================================================
// 2. Direct engine contract for the optional hash output
// ============================================================================

#[test]
fn direct_submit_with_options_honours_the_hash_output_contract() {
    let _vk_guard = lock_vk_test();
    if pure_sandbox() {
        eprintln!("[SKIP] direct Vulkan submit: GPUCC_PURE_SANDBOX is set");
        return;
    }
    let Ok(inst) = VulkanInstance::new() else {
        eprintln!("[SKIP] direct Vulkan submit: no Vulkan 1.4 loader");
        return;
    };
    let Ok(probes) = inst.probe_devices() else {
        eprintln!("[SKIP] direct Vulkan submit: device enumeration failed");
        return;
    };
    let ranked = rank_wave_devices(&probes);
    if ranked.is_empty() {
        eprintln!("[SKIP] direct Vulkan submit: no Vulkan 1.4 BDA compute device");
        return;
    }
    for idx in ranked {
        let engine = VulkanComputeEngine::new(&inst, &probes[idx]).unwrap();
        for options in MODES {
            assert_eq!(
                engine.fused_tile_bytes(options) as usize,
                geometry(options).1,
                "{}",
                probes[idx].device_name
            );
        }
        // TU 0 = "{(}" , sentinel, TU 1 = "", sentinel, TU 2 = "]["
        let flat = b"{(}\0\0][";
        let (n_flat, tu_count, total_bytes) = (7u32, 3u32, 5u32);
        let mut raw_buf = engine.alloc_unified_buffer::<u8>(8).unwrap();
        let mut meta_buf = engine.alloc_unified_buffer::<u32>(8).unwrap();
        let mut states = engine.alloc_unified_buffer::<u8>(8).unwrap();
        let mut sums = engine.alloc_unified_buffer::<u32>(36).unwrap();
        let mut hashes = engine.alloc_unified_buffer::<PolyHashEndo64>(6).unwrap();
        raw_buf.as_mut_slice()[..7].copy_from_slice(flat);
        meta_buf.as_mut_slice()[..5].copy_from_slice(&[0, 4, 5, 7, 0]);

        let mut want_sums = Vec::with_capacity(36);
        for tu in [&flat[0..3], &flat[4..4], &flat[5..7]] {
            let d = cpu_code_only_dyck_summaries(tu, &cpu_lex_cpp20_source_states(tu));
            for lane in [d.braces, d.parens, d.brackets] {
                want_sums.extend([lane.unmatched_closes, lane.unmatched_opens, lane.max_depth, 0]);
            }
        }
        assert_eq!(&want_sums[..12], &[0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0]);
        assert_eq!(&want_sums[32..], &[1, 1, 1, 0]);

        // LEX_DYCK with no hash output: states + summaries only.
        sums.as_mut_slice().fill(0xDEAD_BEEF);
        states.as_mut_slice().fill(0xEE);
        engine
            .submit_fused_multi_tu_frontend_zero_copy_with_options(
                &raw_buf,
                &meta_buf,
                &mut states,
                &mut sums,
                None,
                n_flat,
                tu_count,
                total_bytes,
                FusedFrontendOptions::LEX_DYCK,
            )
            .expect("lex+dyck direct submit");
        assert_eq!(sums.as_slice(), want_sums.as_slice());
        for (range, tu) in [(0..3, &flat[0..3]), (5..7, &flat[5..7])] {
            assert_eq!(&states.as_slice()[range], cpu_lex_cpp20_source_states(tu).as_slice());
        }

        // FULL: identical states / summaries plus every prefix, slot 0 = identity.
        sums.as_mut_slice().fill(0xDEAD_BEEF);
        hashes.as_mut_slice().fill(PolyHashEndo64 { mul: 7, hash: 7 });
        engine
            .submit_fused_multi_tu_frontend_zero_copy_with_options(
                &raw_buf,
                &meta_buf,
                &mut states,
                &mut sums,
                Some(&mut hashes),
                n_flat,
                tu_count,
                total_bytes,
                FusedFrontendOptions::FULL,
            )
            .expect("full direct submit");
        assert_eq!(sums.as_slice(), want_sums.as_slice());
        let mut acc = PolyHashEndo64::IDENTITY;
        let mut want_hashes = vec![acc];
        for &b in b"{(}][" {
            acc = acc.combine(&PolyHashEndo64::from_byte(b));
            want_hashes.push(acc);
        }
        assert_eq!(hashes.as_slice(), want_hashes.as_slice());

        // The option and the buffer must agree.
        for (hash_out, options) in [
            (None, FusedFrontendOptions::FULL),
            (Some(&mut hashes), FusedFrontendOptions::LEX_DYCK),
        ] {
            let err = engine
                .submit_fused_multi_tu_frontend_zero_copy_with_options(
                    &raw_buf,
                    &meta_buf,
                    &mut states,
                    &mut sums,
                    hash_out,
                    n_flat,
                    tu_count,
                    total_bytes,
                    options,
                )
                .expect_err("mismatched hash output must be rejected");
            assert!(err.contains("compute_hash_index"), "{err}");
        }
    }
}

/// TUs that only lex correctly if every look-behind / look-ahead stops at the TU edge instead of
/// reading the (caller-chosen, here hostile) sentinel byte or the neighbouring TU.
fn hostile_sentinel_corpus() -> Vec<Vec<u8>> {
    let mut tus: Vec<Vec<u8>> = [
        &b"x"[..],
        b"R",
        b"R\"(",
        b"\\",
        b"{",
        b"\\\n\\\nR",
        b"_s",
        b"\n_s",
        b"\r\n{",
        b"a\\",
        b"\\\r",
        b"/",
        b"*/ (",
        b"'",
        b"u8",
        b"\"",
        b"R\"x(y)x\"R\"(z)\"",
        b"[",
        b"",
        b"",
        b"L",
        b"\\\n",
        b"\\\r\n",
        b"n",
    ]
    .iter()
    .map(|tu| tu.to_vec())
    .collect();
    // The same tiny TUs again in reverse order, then fuzz, so every TU start / end phase inside a
    // thread and every (sentinel, first byte) pair shows up.
    let reversed: Vec<Vec<u8>> = tus.iter().rev().cloned().collect();
    tus.extend(reversed);
    tus.extend(fuzz_corpus(0x5E17_1E55, 160));
    tus
}

#[test]
fn direct_submit_ignores_hostile_boundary_sentinel_bytes_on_every_device() {
    let _vk_guard = lock_vk_test();
    if pure_sandbox() {
        eprintln!("[SKIP] direct Vulkan submit: GPUCC_PURE_SANDBOX is set");
        return;
    }
    let Ok(inst) = VulkanInstance::new() else {
        eprintln!("[SKIP] direct Vulkan submit: no Vulkan 1.4 loader");
        return;
    };
    let Ok(probes) = inst.probe_devices() else {
        eprintln!("[SKIP] direct Vulkan submit: device enumeration failed");
        return;
    };
    let ranked = rank_wave_devices(&probes);
    if ranked.is_empty() {
        eprintln!("[SKIP] direct Vulkan submit: no Vulkan 1.4 BDA compute device");
        return;
    }

    let corpus = hostile_sentinel_corpus();
    let tus = as_slices(&corpus);
    let reference = build_reference(&tus);
    let total_bytes: usize = tus.iter().map(|tu| tu.len()).sum();
    let n_flat = total_bytes + tus.len() - 1;

    // Flat layout + metadata exactly as `AdaptiveWaveEngine` builds them, except the sentinel.
    let mut starts = Vec::with_capacity(tus.len() + 1);
    let mut spans: Vec<u32> = Vec::new();
    let mut cursor = 0usize;
    for (i, tu) in tus.iter().enumerate() {
        starts.push(cursor as u32);
        for (open, close) in extract_cpp20_raw_string_spans(tu) {
            spans.extend([cursor as u32 + open, cursor as u32 + close]);
        }
        cursor += tu.len() + usize::from(i + 1 < tus.len());
    }
    starts.push(n_flat as u32);
    assert_eq!(cursor, n_flat);
    assert!(spans.len() >= 4, "corpus must contain raw strings");
    let mut meta = starts.clone();
    meta.push((spans.len() / 2) as u32);
    meta.extend(&spans);

    let mut want_sums = Vec::with_capacity(tus.len() * 12);
    for d in &reference.dyck {
        for lane in [d.braces, d.parens, d.brackets] {
            want_sums.extend([lane.unmatched_closes, lane.unmatched_opens, lane.max_depth, 0]);
        }
    }

    const SENTINELS: &[u8] = b"\0\"'\\\n\r{}()[]R/*_u ";
    // Rounds past the sentinel sweep re-run the mixed-sentinel wave on a device whose 1D dispatch
    // limit is tiny, which forces every multi-workgroup dispatch onto a 2D grid (with padding
    // workgroups past the last tile) exactly like a > 65,535-tile wave does.
    const NARROW_GRIDS: [u32; 3] = [5, 3, 1];
    let mut submits = 0usize;
    for idx in ranked {
        let name = &probes[idx].device_name;
        let mut engine = VulkanComputeEngine::new(&inst, &probes[idx]).unwrap();
        let native_grid = engine.probe.max_compute_work_group_count;
        assert!(
            n_flat.div_ceil(geometry(FusedFrontendOptions::LEX_DYCK).1) > 2 * 5,
            "wave must span several rows of the narrowest grids"
        );
        let padded = n_flat.next_multiple_of(4);
        let mut raw_buf = engine.alloc_unified_buffer::<u8>(padded).unwrap();
        let mut meta_buf = engine.alloc_unified_buffer::<u32>(meta.len()).unwrap();
        let mut states = engine.alloc_unified_buffer::<u8>(padded).unwrap();
        let mut sums = engine.alloc_unified_buffer::<u32>(want_sums.len()).unwrap();
        let mut hashes = engine.alloc_unified_buffer::<PolyHashEndo64>(total_bytes + 1).unwrap();
        meta_buf.as_mut_slice().copy_from_slice(&meta);

        // Every sentinel byte alone, then a different one at every boundary.
        for round in 0..=(SENTINELS.len() + NARROW_GRIDS.len()) {
            engine.probe.max_compute_work_group_count = native_grid;
            if round > SENTINELS.len() {
                engine.probe.max_compute_work_group_count[0] =
                    NARROW_GRIDS[round - SENTINELS.len() - 1];
            }
            {
                let raw = raw_buf.as_mut_slice();
                raw.fill(b'"');
                for (i, tu) in tus.iter().enumerate() {
                    let at = starts[i] as usize;
                    raw[at..at + tu.len()].copy_from_slice(tu);
                    if i + 1 < tus.len() {
                        raw[at + tu.len()] = if round < SENTINELS.len() {
                            SENTINELS[round]
                        } else {
                            SENTINELS[(i * 7 + 3) % SENTINELS.len()]
                        };
                    }
                }
            }
            for options in MODES {
                let tag = format!(
                    "{name} / sentinel round {round} / grid x <= {} [{options:?}]",
                    engine.probe.max_compute_work_group_count[0]
                );
                states.as_mut_slice().fill(0xEE);
                sums.as_mut_slice().fill(0xDEAD_BEEF);
                engine
                    .submit_fused_multi_tu_frontend_zero_copy_with_options(
                        &raw_buf,
                        &meta_buf,
                        &mut states,
                        &mut sums,
                        options.compute_hash_index.then_some(&mut hashes),
                        n_flat as u32,
                        tus.len() as u32,
                        total_bytes as u32,
                        options,
                    )
                    .unwrap_or_else(|e| panic!("{tag}: {e}"));
                submits += 1;
                for (i, tu) in tus.iter().enumerate() {
                    let at = starts[i] as usize;
                    assert_eq!(
                        &states.as_slice()[at..at + tu.len()],
                        reference.states[i].as_slice(),
                        "{tag}: lexical states of TU #{i} {:?}",
                        String::from_utf8_lossy(tu)
                    );
                    assert_eq!(
                        &sums.as_slice()[i * 12..i * 12 + 12],
                        &want_sums[i * 12..i * 12 + 12],
                        "{tag}: Dyck summary words of TU #{i} {:?}",
                        String::from_utf8_lossy(tu)
                    );
                }
                if options.compute_hash_index {
                    assert_eq!(
                        hashes.as_slice(),
                        reference.hash_prefixes.as_slice(),
                        "{tag}: sentinel bytes must never enter the hash table"
                    );
                }
            }
        }
    }
    println!(
        "hostile sentinels: {submits} direct submits bit-exact over {} TUs ({n_flat} flat bytes), \
         incl. forced 2D dispatch grids {NARROW_GRIDS:?}",
        tus.len()
    );
}

// ============================================================================
// 3. SPIR-V 1.6: spirv-val (vulkan1.4) + structural audit of all 18 kernel variants
// ============================================================================

/// Same invariants the red-team suite enforces on the other kernels: SPIR-V 1.6,
/// PhysicalStorageBuffer64, every PSB load/store `Aligned` 4/8/16, no signed compare or
/// arithmetic shift. Returns the number of PSB accesses checked.
fn audit_spirv16_module_invariants(label: &str, words: &[u32]) -> usize {
    assert!(words.len() > 5, "{label}: truncated SPIR-V header");
    assert_eq!(words[0], 0x0723_0203, "{label}: magic");
    assert_eq!(words[1], 0x0001_0600, "{label}: must target SPIR-V 1.6");

    const OP_MEMORY_MODEL: u16 = 14;
    const OP_TYPE_POINTER: u16 = 32;
    const OP_LOAD: u16 = 61;
    const OP_STORE: u16 = 62;
    const OP_ACCESS_CHAIN: u16 = 65;
    const OP_CONVERT_U_TO_PTR: u16 = 120;
    const OP_SLESS_THAN: u16 = 177;
    const OP_SGREATER_THAN: u16 = 173;
    const OP_SGREATER_THAN_EQUAL: u16 = 175;
    const OP_SLESS_THAN_EQUAL: u16 = 179;
    const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
    const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;
    const MEM_ACCESS_ALIGNED: u32 = 0x0000_0002;

    let mut psb_ptr_types = BTreeSet::new();
    let mut psb_ptr_ids = BTreeSet::new();
    let mut saw_psb64_mem_model = false;
    let mut psb_accesses = 0usize;

    let mut pc = 5usize;
    while pc < words.len() {
        let header = words[pc];
        let wc = (header >> 16) as usize;
        let opcode = (header & 0xFFFF) as u16;
        assert!(wc >= 1 && pc + wc <= words.len(), "{label}: malformed instruction at {pc}");
        let ops = &words[(pc + 1)..(pc + wc)];
        match opcode {
            OP_MEMORY_MODEL => {
                assert_eq!(ops, &[5348, 1], "{label}: expected PhysicalStorageBuffer64 GLSL450");
                saw_psb64_mem_model = true;
            }
            OP_SHIFT_RIGHT_ARITHMETIC
            | OP_SLESS_THAN
            | OP_SGREATER_THAN
            | OP_SLESS_THAN_EQUAL
            | OP_SGREATER_THAN_EQUAL => {
                panic!("{label}: forbidden signed comparison/arithmetic-shift opcode {opcode}");
            }
            OP_TYPE_POINTER => {
                if ops[1] == SC_PHYSICAL_STORAGE_BUFFER {
                    psb_ptr_types.insert(ops[0]);
                }
            }
            OP_CONVERT_U_TO_PTR | OP_ACCESS_CHAIN => {
                if psb_ptr_types.contains(&ops[0]) {
                    psb_ptr_ids.insert(ops[1]);
                }
            }
            OP_LOAD => {
                if psb_ptr_ids.contains(&ops[2]) {
                    assert!(
                        ops.len() >= 5 && (ops[3] & MEM_ACCESS_ALIGNED) != 0,
                        "{label}: PSB OpLoad missing Aligned mask: {ops:?}"
                    );
                    assert!(matches!(ops[4], 4 | 8 | 16), "{label}: PSB OpLoad align {}", ops[4]);
                    psb_accesses += 1;
                }
            }
            OP_STORE => {
                if psb_ptr_ids.contains(&ops[0]) {
                    assert!(
                        ops.len() >= 4 && (ops[2] & MEM_ACCESS_ALIGNED) != 0,
                        "{label}: PSB OpStore missing Aligned mask: {ops:?}"
                    );
                    assert!(matches!(ops[3], 4 | 8 | 16), "{label}: PSB OpStore align {}", ops[3]);
                    psb_accesses += 1;
                }
            }
            _ => {}
        }
        pc += wc;
    }
    assert!(saw_psb64_mem_model, "{label}: missing PhysicalStorageBuffer64 memory model");
    psb_accesses
}

#[test]
fn all_18_fused_tile_kernel_variants_pass_spirv_val_vulkan14_and_the_structural_audit() {
    assert_eq!(std::mem::size_of::<FusedTilePushConstants>(), 120);
    let have_spirv_val = std::process::Command::new("spirv-val")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if !have_spirv_val {
        eprintln!("[SKIP] spirv-val not on PATH: structural audit only");
    }

    let mut modules = 0usize;
    let mut validated = 0usize;
    for words_per_thread in [1u32, 2, 4] {
        for compute_hash_index in [false, true] {
            let cfg = FusedTileConfig::new(words_per_thread, compute_hash_index);
            assert!(cfg.is_valid());
            for stage in FusedTileStage::ALL {
                let label = format!("FusedTileStage::{stage:?} {cfg:?}");
                let words = emit_fused_tile_spirv(stage, cfg);
                let psb_accesses = audit_spirv16_module_invariants(&label, &words);
                assert!(psb_accesses > 0, "{label}: no PhysicalStorageBuffer access at all");
                assert_eq!(
                    words,
                    emit_fused_tile_spirv(stage, cfg),
                    "{label}: emission must be deterministic"
                );
                modules += 1;
                if have_spirv_val {
                    validate_spirv_vulkan14(&words)
                        .unwrap_or_else(|e| panic!("{label} failed spirv-val: {e}"));
                    validated += 1;
                }
            }
        }
    }
    assert_eq!(modules, 18);
    println!(
        "fused tile kernels: {modules} SPIR-V 1.6 modules structurally audited, {validated} accepted \
         by spirv-val --target-env vulkan1.4 (engine runs {FUSED_TILE_WORDS_PER_THREAD_WITH_HASH} \
         word/thread with the hash table, {FUSED_TILE_WORDS_PER_THREAD} without)"
    );
}

// ============================================================================
// 4. Khronos validation layer + synchronization validation
// ============================================================================

#[test]
fn fused_tile_pipeline_is_clean_under_khronos_sync_validation() {
    let _vk_guard = lock_vk_test();
    if std::env::var_os(VALIDATION_CHILD_ENV).is_some() {
        return;
    }
    if pure_sandbox() {
        eprintln!("[SKIP] validation child: GPUCC_PURE_SANDBOX is set");
        return;
    }
    if VulkanInstance::new().is_err() {
        eprintln!("[SKIP] validation child: no Vulkan 1.4 loader");
        return;
    }

    let exe = std::env::current_exe().expect("current_exe");
    let output = std::process::Command::new(exe)
        .args([
            TILE_EDGE_TEST,
            DIRECT_SUBMIT_TEST,
            HOSTILE_SENTINEL_TEST,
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
        eprintln!("[SKIP] VK_LAYER_KHRONOS_validation is not installed (set VK_LAYER_PATH)");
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
        output.status.success() && text.contains("test result: ok. 3 passed"),
        "validation child failed:\n{text}"
    );
    println!(
        "Khronos validation (core + synchronization) active on {} Vulkan instance(s): \
         0 errors, 0 warnings, 0 SYNC-HAZARDs across the fused tile frontend in both modes",
        text.matches("Current Validation Enabled").count()
    );
}

// ============================================================================
// 5. Throughput + parity benchmark: 64 TUs (1 MiB), 128 TUs (4 MiB), 256 TUs (8 MiB)
// ============================================================================

fn build_benchmark_corpus(tu_count: usize, target_bytes_per_tu: usize) -> Vec<Vec<u8>> {
    let mut rng = XorShift(0xBEEF_CAFE_2026_1400 ^ (tu_count as u64));
    // Realistic C++/CUDA TU bodies; 5% of the TUs carry a raw string.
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

/// Unfused baseline producing the same outputs in 5 submits: `lex_multi_tu_wave`, three
/// `dyck_multi_tu_wave` scans over CPU-filtered code-only bytes, `hash_multi_tu_wave`.
fn run_unfused_five_submit_baseline(
    engine: &AdaptiveWaveEngine,
    tus: &[&[u8]],
) -> (Vec<Vec<u8>>, Vec<TuCodeDyckSummaries>, Vec<PolyHashEndo64>) {
    let states = engine.lex_multi_tu_wave(tus).expect("unfused lex").into_tu_states();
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
    let filtered = as_slices(&filtered_owned);
    let braces = engine.dyck_multi_tu_wave(&filtered, b'{', b'}').expect("unfused braces");
    let parens = engine.dyck_multi_tu_wave(&filtered, b'(', b')').expect("unfused parens");
    let brackets = engine.dyck_multi_tu_wave(&filtered, b'[', b']').expect("unfused brackets");
    let hashes = engine.hash_multi_tu_wave(tus).expect("unfused hash");
    let dyck = (0..tus.len())
        .map(|i| TuCodeDyckSummaries {
            braces: braces[i],
            parens: parens[i],
            brackets: brackets[i],
        })
        .collect();
    let prefixes = hashes.prefixes().to_vec();
    (states, dyck, prefixes)
}

fn gb_per_sec(bytes: usize, dt: Duration) -> f64 {
    if dt.is_zero() {
        0.0
    } else {
        (bytes as f64) / 1e9 / dt.as_secs_f64()
    }
}

struct FusedTiming {
    wall: Duration,
    gpu: Duration,
    submits: u32,
    allocs: u32,
    reuses: u32,
}

fn time_fused(
    engine: &AdaptiveWaveEngine,
    tus: &[&[u8]],
    options: FusedFrontendOptions,
    runs: usize,
) -> FusedTiming {
    let mut best = FusedTiming {
        wall: Duration::MAX,
        gpu: Duration::MAX,
        submits: 0,
        allocs: 0,
        reuses: 0,
    };
    for _ in 0..runs {
        let t0 = Instant::now();
        let wave = engine
            .fused_frontend_multi_tu_wave_with_options(tus, options)
            .expect("fused timed run");
        best.wall = best.wall.min(t0.elapsed());
        best.gpu = best.gpu.min(wave.report.compute_time);
        best.submits = wave.report.queue_submits;
        best.allocs = wave.report.unified_buffer_allocations;
        best.reuses = wave.report.unified_buffer_reuses;
    }
    best
}

/// Waves big enough that the 3-lane `BicyclicDyck` tile spine (`3 * n_tiles + 2` elements) needs
/// three scan levels (`> 256 * 256` elements) and the `LexEndo16` / `PolyHashEndo64` spines two.
#[test]
fn large_waves_with_three_level_tile_spines_match_the_cpu_fallback() {
    let _vk_guard = lock_vk_test();
    if pure_sandbox() {
        eprintln!("[SKIP] large-wave GPU parity: GPUCC_PURE_SANDBOX is set");
        return;
    }
    let engine = AdaptiveWaveEngine::auto();
    if engine.vulkan_device().is_none() {
        eprintln!(
            "[SKIP] large-wave GPU parity: {}",
            engine.vulkan_unavailable_reason().unwrap_or("no Vulkan 1.4 device")
        );
        return;
    }
    let cpu_engine = engine_with(WaveDevicePreference::ForceCpu, DEFAULT_GPU_MIN_GRAIN);

    for options in MODES {
        let tile = geometry(options).1;
        // Smallest TU count whose flat size needs `3 * n_tiles + 2 > 65,536` spine elements.
        let per_tu = 32_768usize;
        let tu_count = (21_900 * tile).div_ceil(per_tu);
        let mut corpus = build_benchmark_corpus(tu_count, per_tu);
        // Delimiter state that has to be carried across thousands of tiles and TUs.
        corpus[tu_count / 2] = nest(40 * tile + 3, 9 * tile + 1);
        corpus[tu_count / 2 + 1] = b"}}} ) ]] (((( [ {{".to_vec();
        corpus[tu_count - 1].extend_from_slice(b"/* unterminated { ( [");
        let tus = as_slices(&corpus);
        let total_bytes: usize = tus.iter().map(|tu| tu.len()).sum();
        let n_tiles = (total_bytes + tus.len() - 1).div_ceil(tile);
        assert!(3 * n_tiles + 2 > 256 * 256, "{n_tiles} tiles");

        let want = cpu_engine
            .fused_frontend_multi_tu_wave_with_options(&tus, options)
            .expect("cpu reference wave");
        assert_eq!(want.report.backend, WaveBackend::Cpu);
        let got = engine
            .fused_frontend_multi_tu_wave_with_options(&tus, options)
            .expect("large fused wave");
        assert_eq!(got.report.backend, WaveBackend::Vulkan);
        assert_eq!(got.report.queue_submits, 1);
        for i in 0..tus.len() {
            assert!(
                got.tu_states(i) == want.tu_states(i),
                "{options:?}: lexical states of TU #{i} diverged"
            );
            assert_eq!(got.tu_dyck(i), want.tu_dyck(i), "{options:?}: Dyck summary of TU #{i}");
        }
        let deep = got.tu_dyck(tu_count / 2).unwrap();
        assert_eq!(deep.braces.max_depth as usize, (40 * tile + 3).div_ceil(3));
        assert!(deep.is_all_balanced());
        assert_eq!(got.tu_dyck(tu_count / 2 + 1).unwrap().braces.unmatched_closes, 3);
        assert_eq!(got.has_hash_index(), options.compute_hash_index);
        assert!(
            got.hash_index().prefixes() == want.hash_index().prefixes(),
            "{options:?}: PolyHashEndo64 prefix table diverged"
        );
        println!(
            "large wave [{options:?}]: {tu_count} TUs, {:.1} MiB, {n_tiles} tiles, Dyck spine of {} \
             elements (3 scan levels) bit-exact vs CPU fallback; GPU fence {:.3} ms ({:.2} GB/s)",
            (total_bytes as f64) / (1024.0 * 1024.0),
            3 * n_tiles + 2,
            got.report.compute_time.as_secs_f64() * 1e3,
            gb_per_sec(total_bytes, got.report.compute_time),
        );
    }
}

#[test]
fn fused_tile_throughput_and_parity_benchmark_64_128_256_tus() {
    let _vk_guard = lock_vk_test();
    let release = !cfg!(debug_assertions);
    let profile = if release { "release" } else { "debug" };
    let engine = if pure_sandbox() {
        engine_with(WaveDevicePreference::ForceCpu, DEFAULT_GPU_MIN_GRAIN)
    } else {
        AdaptiveWaveEngine::auto()
    };
    let cpu_engine = engine_with(WaveDevicePreference::ForceCpu, DEFAULT_GPU_MIN_GRAIN);
    let on_gpu = engine.vulkan_device().is_some();
    if !on_gpu {
        eprintln!(
            "[SKIP] GPU throughput columns: no Vulkan 1.4 device ({}); checking CPU parity only",
            if pure_sandbox() {
                "GPUCC_PURE_SANDBOX is set"
            } else {
                engine.vulkan_unavailable_reason().unwrap_or("no reason")
            }
        );
    }
    println!(
        "\n=== Fused tile frontend: full K = {} B/thread, lex+dyck K = {} B/thread ({profile}) ===",
        geometry(FusedFrontendOptions::FULL).0,
        geometry(FusedFrontendOptions::LEX_DYCK).0,
    );
    println!("  Engine: {}", engine.describe());
    if !release {
        println!("  NOTE: debug build - host-side times are not representative; use --release");
    }
    let runs = if release { 7 } else { 2 };

    for (tu_count, per_tu_bytes) in [(64usize, 16_384usize), (128, 32_768), (256, 32_768)] {
        let corpus = build_benchmark_corpus(tu_count, per_tu_bytes);
        let tus = as_slices(&corpus);
        let total_bytes: usize = tus.iter().map(|tu| tu.len()).sum();
        assert!(total_bytes >= 1_000_000);

        // Parity first (this also warms every pool): CPU fallback == fused full == fused
        // lex+dyck == unfused 5-submit baseline, bit for bit.
        let cpu_full = cpu_engine.fused_frontend_multi_tu_wave(&tus).expect("cpu fused full");
        assert_eq!(cpu_full.report.backend, WaveBackend::Cpu);
        let cpu_states = cpu_full.to_all_tu_states();
        let cpu_fast = cpu_engine.fused_lex_dyck_multi_tu_wave(&tus).expect("cpu lex+dyck");
        assert!(!cpu_fast.has_hash_index());
        assert_eq!(cpu_fast.to_all_tu_states(), cpu_states);
        assert_eq!(cpu_fast.all_tu_dyck(), cpu_full.all_tu_dyck());
        drop(cpu_fast);

        if !on_gpu {
            if tu_count == 64 {
                let (unf_states, unf_dyck, unf_hashes) =
                    run_unfused_five_submit_baseline(&cpu_engine, &tus);
                assert_eq!(cpu_states, unf_states);
                assert_eq!(cpu_full.all_tu_dyck(), unf_dyck.as_slice());
                assert_eq!(cpu_full.hash_index().prefixes(), unf_hashes.as_slice());
            }
            continue;
        }

        let (unf_states, unf_dyck, unf_hashes) = run_unfused_five_submit_baseline(&engine, &tus);
        assert_eq!(cpu_states, unf_states, "CPU fallback vs unfused states");
        assert_eq!(cpu_full.all_tu_dyck(), unf_dyck.as_slice());
        assert_eq!(cpu_full.hash_index().prefixes(), unf_hashes.as_slice());
        drop(cpu_full);

        let full = engine.fused_frontend_multi_tu_wave(&tus).expect("fused full");
        assert_eq!(full.report.backend, WaveBackend::Vulkan);
        assert!(full.has_hash_index());
        assert_eq!(full.to_all_tu_states(), unf_states, "fused full states");
        assert_eq!(full.all_tu_dyck(), unf_dyck.as_slice(), "fused full dyck");
        assert_eq!(full.hash_index().prefixes(), unf_hashes.as_slice(), "fused full hashes");
        drop(full);
        let fast = engine.fused_lex_dyck_multi_tu_wave(&tus).expect("fused lex+dyck");
        assert_eq!(fast.report.backend, WaveBackend::Vulkan);
        assert!(!fast.has_hash_index());
        assert_eq!(fast.to_all_tu_states(), unf_states, "fused lex+dyck states");
        assert_eq!(fast.all_tu_dyck(), unf_dyck.as_slice(), "fused lex+dyck dyck");
        drop(fast);

        let mut unfused_best = Duration::MAX;
        for _ in 0..runs.min(3) {
            let t0 = Instant::now();
            let out = run_unfused_five_submit_baseline(&engine, &tus);
            unfused_best = unfused_best.min(t0.elapsed());
            drop(out);
        }
        let mut cpu_best = Duration::MAX;
        for _ in 0..runs.min(3) {
            let t0 = Instant::now();
            let wave = cpu_engine.fused_frontend_multi_tu_wave(&tus).expect("cpu timed");
            cpu_best = cpu_best.min(t0.elapsed());
            drop(wave);
        }
        let allocs_before = engine.stats().unified_buffer_allocations;
        let full_t = time_fused(&engine, &tus, FusedFrontendOptions::FULL, runs);
        let fast_t = time_fused(&engine, &tus, FusedFrontendOptions::LEX_DYCK, runs);
        assert_eq!(
            engine.stats().unified_buffer_allocations,
            allocs_before,
            "fused waves must not allocate after warmup"
        );
        assert_eq!((full_t.submits, full_t.allocs, full_t.reuses), (1, 0, 5));
        assert_eq!((fast_t.submits, fast_t.allocs, fast_t.reuses), (1, 0, 4));

        println!(
            "  [{tu_count:>3} TUs | {:>5.2} MiB ({total_bytes} B)]",
            (total_bytes as f64) / (1024.0 * 1024.0)
        );
        println!(
            "      Unfused 5-submit host-expanded : {:>8.3} ms wall  {:>6.3} GB/s",
            unfused_best.as_secs_f64() * 1e3,
            gb_per_sec(total_bytes, unfused_best),
        );
        println!(
            "      CPU fallback x{:<2} (ForceCpu)     : {:>8.3} ms wall  {:>6.3} GB/s",
            cpu_engine.cpu_threads(),
            cpu_best.as_secs_f64() * 1e3,
            gb_per_sec(total_bytes, cpu_best),
        );
        for (name, t) in [
            ("Fused full (lex+dyck+hash)    ", &full_t),
            ("Fused lex+dyck (no hash table)", &fast_t),
        ] {
            println!(
                "      {name} : {:>8.3} ms wall  {:>6.3} GB/s | GPU fence {:>7.3} ms  {:>6.3} GB/s | \
                 vkQueueSubmit={} allocs={} pool_reuses={} | {:.1}x unfused, {:.1}x CPU",
                t.wall.as_secs_f64() * 1e3,
                gb_per_sec(total_bytes, t.wall),
                t.gpu.as_secs_f64() * 1e3,
                gb_per_sec(total_bytes, t.gpu),
                t.submits,
                t.allocs,
                t.reuses,
                unfused_best.as_secs_f64() / t.wall.as_secs_f64().max(1e-12),
                cpu_best.as_secs_f64() / t.wall.as_secs_f64().max(1e-12),
            );
        }
        if release {
            // Loose sanity floor only (the host is shared): one fused submit must beat five.
            assert!(
                full_t.wall < unfused_best && fast_t.wall < unfused_best,
                "fused waves slower than the unfused 5-submit baseline"
            );
        }
    }
}
