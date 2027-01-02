//! Wave-3 Track C verification: multi-TU wave batches on NVIDIA GB10, Mesa `lavapipe` and the
//! multi-threaded CPU fallback must agree bit for bit with per-unit CPU reference scans.
//!
//! Covers:
//!   1. The boundary-element laws that turn one unsegmented scan into an exact segmented scan.
//!   2. A 64-TU wave with adversarial TU endings (unterminated `//` comment, unterminated string,
//!      unterminated block comment / char / raw string, trailing `/`, trailing splice, empty TU),
//!      checked on every backend against per-TU references and with exactly one Vulkan scan
//!      submission per operation.
//!   3. Adaptive dispatch: `gpu_min_grain`, `ForceCpu`, missing-device fallback, device ranking.
//!   4. Back-to-back 32..128-TU waves reusing pooled `UnifiedBuffer`s on one resident engine.
//!   5. The same parity runs under `VK_LAYER_KHRONOS_validation` with synchronization validation.

use gpucc_vk::device::{DeviceKind, VulkanInstance};
use gpucc_vk::engine::VulkanComputeEngine;
use gpucc_vk::monoid::{
    AffineAlign, BicyclicDyck, LexEndo16, Monoid, PolyHashEndo64, align_up_u64,
    cpu_exclusive_scan, cpu_inclusive_scan, cpu_lex_cpp20_source_states, lex_state,
};
use gpucc_vk::wave_batch::{
    AdaptiveWaveEngine, DEFAULT_GPU_MIN_GRAIN, GroupLayout, MultiTuHashIndex, TuDyckSummary,
    WaveBackend, WaveDevicePreference, WaveEngineConfig, cpu_par_inclusive_scan_in_place,
    rank_wave_devices,
};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

static VK_TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_vk_test() -> MutexGuard<'static, ()> {
    VK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

const VALIDATION_CHILD_ENV: &str = "GPUCC_WAVE_VALIDATION_CHILD";
const PARITY_TEST_NAME: &str = "wave_64_tus_bit_exact_parity_across_gb10_lavapipe_and_cpu";
const DAEMON_TEST_NAME: &str = "resident_engine_runs_back_to_back_32_to_128_tu_waves_from_pooled_buffers";

// ============================================================================
// Deterministic corpus
// ============================================================================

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

const SNIPPETS: &[&[u8]] = &[
    b"#include <vector>\n",
    b"// line comment with \"a quote\" and /* a fake block opener\n",
    b"/* block comment with // a fake line comment and \"a quote\" */\n",
    b"const char* s = \"string with \\\" escaped quote and // not a comment\";\n",
    b"auto r = R\"xy(raw \" string with )\" and // inside)xy\"; int after_raw = 1;\n",
    b"auto c = '\\''; auto d = '\"'; auto e = '/';\n",
    b"unsigned long long big = 1'000'000ULL + 0xFF'00p+3; // digit separators\n",
    b"#define WAVE_MACRO(a, b) \\\n    ((a) + (b)) /* spliced */\n",
    b"template <typename T> struct Box { T v[4]; T get(int i) { return v[(i & 3)]; } };\n",
    b"int f(int x) { if ((x & 3) != 0) { return (x * (x + 1)); } return x; }\n",
    b"auto w = L\"wide\"; auto u = u8\"utf8\"sv; auto h = 0xCAFE\"/* not a comment */\";\n",
    b"auto t = \"hello \"R\"(not_a_raw_string)\"; auto q = 'x'R;\n",
    b"const char* spliced = \"hello \\\n/* not a comment */\"; int ok = 1;\n",
    b"/\\\n/ spliced line comment with a hidden \"quote\n",
    b"namespace wave { inline constexpr int depth[] = {1, (2), {3}[0]}; }\n",
    b"}\n",
    b"((\n",
    b"auto lr = LR\"( ' \" )\"; auto u8r = u8R\"(odd \" quote)\";\n",
];

const SHARED_DECL: &[u8] = b"static const char* kWaveBanner = \"gpucc::wave::shared_literal\";\n\
int shared_wave_identifier_0xC0FFEE(int);\n";
const SHARED_LITERAL: &[u8] = b"\"gpucc::wave::shared_literal\"";
const SHARED_IDENT: &[u8] = b"shared_wave_identifier_0xC0FFEE";

fn build_tu(i: usize, rng: &mut XorShift) -> Vec<u8> {
    match i {
        25 => return Vec::new(),
        26 => return b"\\\n\\\r\n\\\n".to_vec(),
        _ => {}
    }
    // TUs right after an adversarial ending open with live code, so a leaked state would show.
    let mut tu = match i {
        18 | 19 | 21 | 22 | 23 => {
            format!("int head{i} = {i}; const char* s{i} = \"closed\"; /* block */ char q{i} = '\"';\n")
                .into_bytes()
        }
        28 => b"/ this line would become a comment if SLASH leaked across the boundary\n".to_vec(),
        _ => format!("// translation unit #{i}\n").into_bytes(),
    };
    for _ in 0..(3 + rng.below(9)) {
        tu.extend_from_slice(SNIPPETS[rng.below(SNIPPETS.len())]);
    }
    tu.extend_from_slice(SHARED_DECL);
    for _ in 0..(20 + rng.below(40)) {
        tu.extend_from_slice(SNIPPETS[rng.below(SNIPPETS.len())]);
    }
    match i {
        5 => {
            let mut closes = b"}}} ) ] /* unmatched closers first */\n".to_vec();
            closes.extend_from_slice(&tu);
            tu = closes;
        }
        6 => tu.extend_from_slice(b"{{{{ (( /* unmatched openers last */\n"),
        17 => tu.extend_from_slice(b"int tail17 = 17; // line comment without trailing newline"),
        18 => tu.extend_from_slice(b"const char* dangling = \"unclosed string"),
        20 => tu.extend_from_slice(b"int tail20 = 20; /* unterminated block comment"),
        21 => tu.extend_from_slice(b"char dangling_char = '"),
        22 => tu.extend_from_slice(b"auto dangling_raw = R\"wave(never closed \" ) "),
        24 => tu.extend_from_slice(b"int tail24 = 24; \\\n"),
        27 => tu.extend_from_slice(b"int half = total /"),
        _ => {}
    }
    tu
}

fn build_corpus(tu_count: usize, seed: u64) -> Vec<Vec<u8>> {
    let mut rng = XorShift(seed | 1);
    (0..tu_count).map(|i| build_tu(i, &mut rng)).collect()
}

fn as_slices<T>(owned: &[Vec<T>]) -> Vec<&[T]> {
    owned.iter().map(Vec::as_slice).collect()
}

fn build_layout_groups(group_count: usize, seed: u64) -> Vec<Vec<AffineAlign>> {
    let mut rng = XorShift(seed | 1);
    (0..group_count)
        .map(|g| {
            let len = if g % 37 == 0 { 0 } else { 1 + rng.below(70) };
            (0..len)
                .map(|f| {
                    let align = match rng.below(40) {
                        0 => 1u32 << 12,
                        1 => 1u32 << 20,
                        2 => 1u32 << 31,
                        _ => 1u32 << rng.below(7),
                    };
                    let size = rng.next() % 129;
                    match g {
                        // Elements with a non-zero pre-pad (already-composed sub-layouts).
                        5 => AffineAlign::new((rng.next() % u64::from(align)) as u32, align, size),
                        // Sizes that wrap the 64-bit offset.
                        7 if f % 3 == 0 => {
                            AffineAlign::field_u64(align, u64::MAX - (rng.next() % 4096))
                        }
                        7 => AffineAlign::field_u64(align, 1u64 << 63),
                        _ => AffineAlign::field_u64(align, size),
                    }
                })
                .collect()
        })
        .collect()
}

// ============================================================================
// Per-unit CPU references
// ============================================================================

fn reference_layout(group: &[AffineAlign]) -> GroupLayout {
    let (exclusive, total) = cpu_exclusive_scan(group);
    let mut cursor = 0u64;
    let offsets = group
        .iter()
        .zip(&exclusive)
        .map(|(elem, prefix)| {
            let before = prefix.apply_u64(0);
            let offset = elem.apply_u64(before).wrapping_sub(elem.post_size());
            // Second oracle: a plain sequential layout cursor.
            assert_eq!(before, cursor);
            let placed = align_up_u64(
                cursor.wrapping_add(u64::from(elem.pre_pad())),
                u64::from(elem.align()),
            );
            assert_eq!(offset, placed);
            if elem.pre_pad() == 0 {
                assert_eq!(offset, AffineAlign::offset_after_prefix(*prefix, elem.align()));
            }
            cursor = placed.wrapping_add(elem.post_size());
            offset
        })
        .collect();
    assert_eq!(total.apply_u64(0), cursor);
    GroupLayout {
        offsets,
        end_offset: total.apply_u64(0),
    }
}

fn reference_dyck(tu: &[u8], open_b: u8, close_b: u8) -> TuDyckSummary {
    let tokens: Vec<BicyclicDyck> = tu
        .iter()
        .map(|&b| {
            if b == open_b {
                BicyclicDyck::OPEN
            } else if b == close_b {
                BicyclicDyck::CLOSE
            } else {
                BicyclicDyck::NEUTRAL
            }
        })
        .collect();
    let prefixes = cpu_inclusive_scan(&tokens);
    let total = prefixes.last().copied().unwrap_or(BicyclicDyck::IDENTITY);
    TuDyckSummary {
        unmatched_closes: total.closes,
        unmatched_opens: total.opens,
        max_depth: prefixes.iter().map(|p| p.opens).max().unwrap_or(0),
        is_balanced: total.is_balanced(),
    }
}

fn reference_span_hash(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(PolyHashEndo64::IDENTITY, |acc, &b| {
            acc.combine(&PolyHashEndo64::from_byte(b))
        })
        .hash
}

fn reference_hash_prefixes(tus: &[&[u8]]) -> Vec<PolyHashEndo64> {
    let mut prefixes = vec![PolyHashEndo64::IDENTITY];
    let mut acc = PolyHashEndo64::IDENTITY;
    for tu in tus {
        for &b in *tu {
            acc = acc.combine(&PolyHashEndo64::from_byte(b));
            prefixes.push(acc);
        }
    }
    prefixes
}

struct Reference {
    lex: Vec<Vec<u8>>,
    layout: Vec<GroupLayout>,
    dyck_braces: Vec<TuDyckSummary>,
    dyck_parens: Vec<TuDyckSummary>,
    hash_prefixes: Vec<PolyHashEndo64>,
}

fn build_reference(tus: &[&[u8]], groups: &[&[AffineAlign]]) -> Reference {
    Reference {
        lex: tus.iter().map(|tu| cpu_lex_cpp20_source_states(tu)).collect(),
        layout: groups.iter().map(|group| reference_layout(group)).collect(),
        dyck_braces: tus.iter().map(|tu| reference_dyck(tu, b'{', b'}')).collect(),
        dyck_parens: tus.iter().map(|tu| reference_dyck(tu, b'(', b')')).collect(),
        hash_prefixes: reference_hash_prefixes(tus),
    }
}

// ============================================================================
// Backends under test
// ============================================================================

fn pure_sandbox() -> bool {
    std::env::var_os("GPUCC_PURE_SANDBOX").is_some()
}

/// Same convention as `vulkan_validate.rs`: on a machine with an NVIDIA device node and no ICD
/// overrides, both the NVIDIA GPU and Mesa `lavapipe` must be present.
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

/// (1) NVIDIA GB10, (2) Mesa `lavapipe`, (3) forced CPU fallback; Vulkan backends take every
/// non-empty wave (`gpu_min_grain = 1`).
fn parity_engines() -> Vec<(String, AdaptiveWaveEngine)> {
    let mut engines = Vec::new();
    if pure_sandbox() {
        eprintln!("SKIP Vulkan engines: GPUCC_PURE_SANDBOX is set (CPU fallback only)");
    } else {
        for (label, preference) in [
            ("NVIDIA GPU", WaveDevicePreference::NameContains("nvidia".to_string())),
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
                    assert_eq!(engine.backend_for(1), WaveBackend::Vulkan);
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
    }
    let cpu = engine_with(WaveDevicePreference::ForceCpu, 1);
    assert!(cpu.vulkan_device().is_none());
    engines.push(("CPU fallback (ForceCpu)".to_string(), cpu));
    engines
}

fn megabytes_per_second(bytes: usize, elapsed: Duration) -> f64 {
    if elapsed.is_zero() {
        0.0
    } else {
        (bytes as f64) / 1e6 / elapsed.as_secs_f64()
    }
}

fn find_span(haystack: &[u8], needle: &[u8]) -> (usize, usize) {
    let start = haystack
        .windows(needle.len())
        .position(|window| window == needle)
        .expect("needle present");
    (start, start + needle.len())
}

/// Run all four wave operations on `engine`, compare against `reference`, and check that each
/// operation cost exactly one scan on the expected backend. Returns the hash index for extra checks.
fn run_and_check_wave(
    label: &str,
    engine: &AdaptiveWaveEngine,
    tus: &[&[u8]],
    groups: &[&[AffineAlign]],
    reference: &Reference,
    print_throughput: bool,
) -> MultiTuHashIndex {
    let total_bytes: usize = tus.iter().map(|tu| tu.len()).sum();
    let total_fields: usize = groups.iter().map(|group| group.len()).sum();
    let on_vulkan = engine.vulkan_device().is_some();
    let expected_backend = |elements: usize| engine.backend_for(elements);
    let before = engine.stats();

    let t0 = Instant::now();
    let lex = engine.lex_multi_tu_wave(tus).expect("lex_multi_tu_wave");
    let lex_wall = t0.elapsed();
    assert_eq!(lex.tu_count(), tus.len());
    for (i, expected) in reference.lex.iter().enumerate() {
        assert_eq!(
            lex.tu_states(i).unwrap(),
            expected.as_slice(),
            "{label}: lexical states of TU #{i} differ from the standalone CPU lex"
        );
    }
    assert_eq!(lex.report.backend, expected_backend(lex.report.flat_elements));
    assert_eq!(lex.report.flat_elements, total_bytes + tus.len().saturating_sub(1));

    let t0 = Instant::now();
    let layout = engine
        .layout_multi_group_wave_detailed(groups)
        .expect("layout_multi_group_wave_detailed");
    let layout_wall = t0.elapsed();
    assert_eq!(layout, reference.layout, "{label}: layout differs");
    let offsets_only = engine
        .layout_multi_group_wave(groups)
        .expect("layout_multi_group_wave");
    for (g, offsets) in offsets_only.iter().enumerate() {
        assert_eq!(offsets, &reference.layout[g].offsets, "{label}: group #{g}");
    }

    let t0 = Instant::now();
    let braces = engine
        .dyck_multi_tu_wave(tus, b'{', b'}')
        .expect("dyck_multi_tu_wave braces");
    let dyck_wall = t0.elapsed();
    assert_eq!(braces, reference.dyck_braces, "{label}: brace balance differs");
    let parens = engine
        .dyck_multi_tu_wave(tus, b'(', b')')
        .expect("dyck_multi_tu_wave parens");
    assert_eq!(parens, reference.dyck_parens, "{label}: paren balance differs");

    let t0 = Instant::now();
    let hashes = engine.hash_multi_tu_wave(tus).expect("hash_multi_tu_wave");
    let hash_wall = t0.elapsed();
    assert_eq!(
        hashes.prefixes(),
        reference.hash_prefixes.as_slice(),
        "{label}: hash prefixes differ"
    );
    assert_eq!(hashes.tu_count(), tus.len());
    assert_eq!(hashes.is_unified_buffer_backed(), hashes.report.backend == WaveBackend::Vulkan);

    // Six operations ran (layout twice, dyck twice); each must have been exactly one scan.
    let after = engine.stats();
    assert_eq!(after.waves - before.waves, 6);
    assert_eq!(after.vulkan_fallbacks, 0, "{label}: {:?}", after.last_vulkan_error);
    let vulkan_scans = after.vulkan_waves - before.vulkan_waves;
    let cpu_scans = after.cpu_waves - before.cpu_waves;
    assert_eq!(vulkan_scans + cpu_scans, 6);
    if on_vulkan && total_bytes > 0 && total_fields > 0 && engine.config().gpu_min_grain <= 1 {
        assert_eq!(vulkan_scans, 6, "{label}: every wave must be one Vulkan submission");
        assert_eq!(lex.report.scan_dispatches, 1);
        assert_eq!(hashes.report.scan_dispatches, 1);
    }
    if !on_vulkan {
        assert_eq!(cpu_scans, 6);
        assert_eq!(lex.report.scan_dispatches, 0);
    }

    if print_throughput {
        println!(
            "  [{label}] {} TUs, {total_bytes} B, {} groups / {total_fields} fields",
            tus.len(),
            groups.len()
        );
        println!(
            "      lex    : {:>8.3} ms wall ({:>8.2} MB/s) | scan {:>7.3} ms | {:?}, {} dispatch(es)",
            lex_wall.as_secs_f64() * 1e3,
            megabytes_per_second(total_bytes, lex_wall),
            lex.report.scan_time.as_secs_f64() * 1e3,
            lex.report.backend,
            lex.report.scan_dispatches,
        );
        println!(
            "      layout : {:>8.3} ms wall ({:>8.2} M fields/s)",
            layout_wall.as_secs_f64() * 1e3,
            megabytes_per_second(total_fields, layout_wall),
        );
        println!(
            "      dyck   : {:>8.3} ms wall ({:>8.2} MB/s)",
            dyck_wall.as_secs_f64() * 1e3,
            megabytes_per_second(total_bytes, dyck_wall),
        );
        println!(
            "      hash   : {:>8.3} ms wall ({:>8.2} MB/s) | scan {:>7.3} ms | {:?}, {} dispatch(es)",
            hash_wall.as_secs_f64() * 1e3,
            megabytes_per_second(total_bytes, hash_wall),
            hashes.report.scan_time.as_secs_f64() * 1e3,
            hashes.report.backend,
            hashes.report.scan_dispatches,
        );
    }
    hashes
}

// ============================================================================
// 1. Boundary-element laws
// ============================================================================

#[test]
fn tu_boundary_reset_is_the_constant_code_endomorphism_and_other_boundary_laws() {
    let reset = LexEndo16::tu_boundary_reset();
    assert_eq!(reset, LexEndo16(0));
    assert_eq!(reset, LexEndo16::constant(lex_state::CODE));
    for s in 0u8..16 {
        assert_eq!(reset.eval(s), lex_state::CODE);
    }

    let assert_reset_law = |endo: LexEndo16| {
        // any_endo.combine(&LexEndo16(0)).eval(s) == 0 for all s
        let after = endo.combine(&reset);
        for s in 0u8..16 {
            assert_eq!(after.eval(s), lex_state::CODE, "{endo:?} state {s}");
        }
        assert_eq!(after, reset);
        assert!(endo.is_reset_by_tu_boundary());
        // What follows the boundary sees only CODE, whatever came before it.
        let resumed = reset.combine(&endo);
        for s in 0u8..16 {
            assert_eq!(resumed.eval(s), endo.eval(lex_state::CODE));
        }
    };

    // Every single-byte endomorphism, every constant endomorphism, the identity.
    for b in 0u8..=255 {
        assert_reset_law(LexEndo16::from_source_byte(b));
    }
    for s in 0u8..16 {
        assert_reset_law(LexEndo16::constant(s));
    }
    assert_reset_law(LexEndo16::IDENTITY);

    let mut rng = XorShift(0x5EED_CAFE_F00D_0001);
    let mut running = LexEndo16::IDENTITY;
    for _ in 0..20_000 {
        // Arbitrary 64-bit nibble tables, and long prefix products of real source bytes.
        assert_reset_law(LexEndo16(rng.next()));
        running = running.combine(&LexEndo16::from_source_byte(rng.next() as u8));
        assert_reset_law(running);
    }

    // AffineAlign: after the rebase element a group lays out as from 0, shifted by a 2^31 multiple.
    let rebase = AffineAlign::group_boundary_rebase();
    assert_eq!(rebase.align(), 1u32 << 31);
    assert_eq!((rebase.pre_pad(), rebase.post_size()), (0, 0));
    for _ in 0..5_000 {
        let random_elem = |rng: &mut XorShift| {
            let align = 1u32 << rng.below(32);
            AffineAlign::new((rng.next() % u64::from(align)) as u32, align, rng.next())
        };
        let before = random_elem(&mut rng).combine(&random_elem(&mut rng));
        let group = random_elem(&mut rng)
            .combine(&random_elem(&mut rng))
            .combine(&random_elem(&mut rng));
        let base = before.combine(&rebase).apply_u64(0);
        assert_eq!(base & ((1u64 << 31) - 1), 0);
        assert_eq!(
            before
                .combine(&rebase)
                .combine(&group)
                .apply_u64(0)
                .wrapping_sub(base),
            group.apply_u64(0)
        );
    }

    // BicyclicDyck: draining at least the open count leaves nothing open for the next TU.
    for _ in 0..5_000 {
        let len = (rng.next() % 100_000) as u32;
        let opens = (rng.next() % (u64::from(len) + 1)) as u32;
        let before = BicyclicDyck::new((rng.next() % 100_000) as u32, opens);
        let drained = before.combine(&BicyclicDyck::tu_boundary_drain(len));
        assert_eq!(drained.opens, 0);
        let next_tu = BicyclicDyck::new((rng.next() % 1_000) as u32, (rng.next() % 1_000) as u32);
        let after = drained.combine(&next_tu);
        assert_eq!(after.closes - drained.closes, next_tu.closes);
        assert_eq!(after.opens, next_tu.opens);
    }
}

// ============================================================================
// 2. 64-TU bit-exact parity on GB10, lavapipe and the CPU fallback
// ============================================================================

#[test]
fn wave_64_tus_bit_exact_parity_across_gb10_lavapipe_and_cpu() {
    let _vk_guard = lock_vk_test();
    let corpus = build_corpus(64, 0x00C0_FFEE_1234_5678);
    let tus = as_slices(&corpus);
    let group_storage = build_layout_groups(2_000, 0xA11C_E5ED_0000_0001);
    let groups = as_slices(&group_storage);
    let reference = build_reference(&tus, &groups);

    let total_bytes: usize = tus.iter().map(|tu| tu.len()).sum();
    assert!(
        total_bytes > 256 * 256,
        "the wave must span more than two spine levels ({total_bytes} B)"
    );

    // The adversarial TUs really do end mid-token when lexed alone ...
    assert!(corpus[17].ends_with(b"// line comment without trailing newline"));
    assert!(corpus[18].ends_with(b"\"unclosed string"));
    assert_eq!(*reference.lex[17].last().unwrap(), lex_state::LINE_COM);
    assert_eq!(*reference.lex[18].last().unwrap(), lex_state::STR);
    assert_eq!(*reference.lex[20].last().unwrap(), lex_state::BLOCK_COM);
    assert_eq!(*reference.lex[21].last().unwrap(), lex_state::CHR);
    assert_eq!(*reference.lex[27].last().unwrap(), lex_state::SLASH);
    assert!(corpus[25].is_empty());
    // ... and that state would corrupt the next TU if the scan were not segmented: lexing the
    // plain concatenation gives the following TU different states than lexing it alone.
    for (a, b) in [(17usize, 18usize), (18, 19), (20, 21), (21, 22), (27, 28)] {
        let mut glued = corpus[a].clone();
        glued.extend_from_slice(&corpus[b]);
        let glued_states = cpu_lex_cpp20_source_states(&glued);
        assert_ne!(
            &glued_states[corpus[a].len()..],
            reference.lex[b].as_slice(),
            "TU #{a} must be able to leak lexical state into TU #{b} without a boundary reset"
        );
    }

    println!("=== 64-TU wave parity ({total_bytes} source bytes) ===");
    let engines = parity_engines();
    for (label, engine) in &engines {
        let hashes = run_and_check_wave(label, engine, &tus, &groups, &reference, true);

        let lex = engine.lex_multi_tu_wave(&tus).unwrap();
        assert_eq!(lex.tu_end_state(17), Some(lex_state::LINE_COM));
        assert_eq!(lex.tu_end_state(18), Some(lex_state::STR));
        assert_eq!(lex.tu_end_state(25), Some(lex_state::CODE));
        // TU #18 and #19 open with `int head.. = ..;`: live code, not comment or string.
        for tu_idx in [18usize, 19] {
            let states = lex.tu_states(tu_idx).unwrap();
            assert_eq!(&states[..3], &[lex_state::IDENT; 3], "{label}: TU #{tu_idx}");
            assert_eq!(states, reference.lex[tu_idx].as_slice());
        }
        assert_eq!(lex.tu_states(64), None);

        // Identical identifier / string-literal spans in TU #0 and TU #63 hash identically.
        for needle in [SHARED_LITERAL, SHARED_IDENT, SHARED_DECL] {
            let (s0, e0) = find_span(&corpus[0], needle);
            let (s63, e63) = find_span(&corpus[63], needle);
            assert_ne!(s0, s63, "the shared span must sit at different offsets");
            let h0 = hashes.hash_tu_span(0, s0, e0).unwrap();
            let h63 = hashes.hash_tu_span(63, s63, e63).unwrap();
            assert_eq!(h0, h63, "{label}: equal spans must hash equally");
            assert_eq!(h0, reference_span_hash(needle));
            assert_eq!(
                hashes.tu_span_monoid(0, s0, e0),
                hashes.tu_span_monoid(63, s63, e63)
            );
            // A span shifted by one byte is a different string and a different hash.
            assert_ne!(hashes.hash_tu_span(0, s0 + 1, e0 + 1).unwrap(), h0);
        }
        let mut rng = XorShift(0xDEAD_BEEF_0BAD_F00D);
        for _ in 0..3_000 {
            let tu_idx = rng.below(tus.len());
            let len = tus[tu_idx].len();
            let start = rng.below(len + 1);
            let end = start + rng.below(len - start + 1);
            assert_eq!(
                hashes.hash_tu_span(tu_idx, start, end),
                Some(reference_span_hash(&tus[tu_idx][start..end])),
                "{label}: TU #{tu_idx} span {start}..{end}"
            );
        }
        for (tu_idx, tu) in tus.iter().enumerate() {
            assert_eq!(hashes.tu_len(tu_idx), Some(tu.len()));
            assert_eq!(hashes.hash_tu(tu_idx), Some(reference_span_hash(tu)));
            assert_eq!(hashes.hash_tu_span(tu_idx, 0, tu.len() + 1), None);
            assert_eq!(hashes.hash_tu_span(tu_idx, tu.len() + 1, tu.len() + 1), None);
        }
        assert_eq!(hashes.hash_tu_span(0, 5, 4), None);
        assert_eq!(hashes.hash_tu_span(64, 0, 0), None);
        assert_eq!(hashes.hash_tu_span(25, 0, 0), Some(0));
    }

    // Unbalanced TUs are reported relative to themselves, not to their neighbours.
    assert!(reference.dyck_braces[5].unmatched_closes >= 3);
    assert!(reference.dyck_braces[6].unmatched_opens >= 4);
    assert_eq!(reference.dyck_braces[25], TuDyckSummary { is_balanced: true, ..Default::default() });

    // A hash index keeps its (pooled) prefix buffer alive after its engine is gone.
    let (label, engine) = engines.into_iter().next().unwrap();
    let survivor = engine.hash_multi_tu_wave(&tus).unwrap();
    drop(engine);
    let (s0, e0) = find_span(&corpus[0], SHARED_IDENT);
    assert_eq!(
        survivor.hash_tu_span(0, s0, e0),
        Some(reference_span_hash(SHARED_IDENT)),
        "{label}: index must outlive its engine"
    );
    drop(survivor);
}

// ============================================================================
// 3. Adaptive dispatch, fallback and edge-case waves
// ============================================================================

#[test]
fn adaptive_dispatch_honours_gpu_min_grain_and_falls_back_to_cpu() {
    let _vk_guard = lock_vk_test();
    assert_eq!(DEFAULT_GPU_MIN_GRAIN, 16_384);
    assert_eq!(WaveEngineConfig::default().gpu_min_grain, 16_384);
    assert_eq!(WaveEngineConfig::default().device, WaveDevicePreference::Auto);

    let corpus = build_corpus(64, 0x0BAD_5EED_0000_0003);
    let tus = as_slices(&corpus);
    let small: Vec<&[u8]> = vec![&b"int f() { return (1); } // tiny wave"[..], &b"{ ( } )"[..]];
    let small_bytes: usize = small.iter().map(|tu| tu.len()).sum();
    assert!(small_bytes + 1 < DEFAULT_GPU_MIN_GRAIN);

    let auto = if pure_sandbox() {
        engine_with(WaveDevicePreference::ForceCpu, DEFAULT_GPU_MIN_GRAIN)
    } else {
        AdaptiveWaveEngine::auto()
    };
    println!("Auto engine: {}", auto.describe());

    // Auto must pick the top-ranked device, and a unified-memory GPU must outrank software ICDs.
    if !pure_sandbox()
        && let Ok(instance) = VulkanInstance::new()
    {
        let probes = instance.probe_devices().expect("probe_devices");
        let ranked = rank_wave_devices(&probes);
        match (ranked.first(), auto.vulkan_device()) {
            (Some(&best), Some(chosen)) => {
                assert_eq!(chosen.device_name, probes[best].device_name);
                assert!(chosen.supports_gpucc_bda_compute());
            }
            (None, None) => {}
            (best, chosen) => panic!(
                "ranking and Auto disagree: best={best:?}, chosen={:?}",
                chosen.map(|p| p.device_name.clone())
            ),
        }
        let first_software = ranked
            .iter()
            .position(|&i| probes[i].device_kind == DeviceKind::Cpu);
        let last_unified_gpu = ranked.iter().rposition(|&i| {
            probes[i].device_kind.is_gpu() && probes[i].has_coherent_cached_unified_memory()
        });
        if let (Some(software), Some(gpu)) = (first_software, last_unified_gpu) {
            assert!(gpu < software, "unified-memory GPUs must rank before software ICDs");
        }
        if expect_dual_default_icds() {
            let chosen = auto.vulkan_device().expect("Auto must find the NVIDIA GPU");
            assert!(chosen.device_kind.is_gpu());
            if auto.memory_transport() == Some(gpucc_vk::MemoryTransport::ZeroCopyUma) {
                assert!(chosen.has_coherent_cached_unified_memory());
            }
            assert!(chosen.device_name.to_ascii_lowercase().contains("nvidia"));
        }
    } else {
        assert!(auto.vulkan_device().is_none());
        assert!(auto.vulkan_unavailable_reason().is_some());
    }

    // Below the grain: CPU. At or above it: Vulkan when a device exists.
    assert_eq!(auto.backend_for(0), WaveBackend::Cpu);
    assert_eq!(auto.backend_for(DEFAULT_GPU_MIN_GRAIN - 1), WaveBackend::Cpu);
    let small_lex = auto.lex_multi_tu_wave(&small).unwrap();
    assert_eq!(small_lex.report.backend, WaveBackend::Cpu);
    assert_eq!(small_lex.report.scan_dispatches, 0);
    let big_lex = auto.lex_multi_tu_wave(&tus).unwrap();
    assert!(big_lex.report.flat_elements >= DEFAULT_GPU_MIN_GRAIN);
    if auto.vulkan_device().is_some() {
        assert_eq!(auto.backend_for(DEFAULT_GPU_MIN_GRAIN), WaveBackend::Vulkan);
        assert_eq!(big_lex.report.backend, WaveBackend::Vulkan);
        assert_eq!(big_lex.report.scan_dispatches, 1);
        let stats = auto.stats();
        assert_eq!((stats.cpu_waves, stats.vulkan_waves, stats.vulkan_fallbacks), (1, 1, 0));
    } else {
        assert_eq!(big_lex.report.backend, WaveBackend::Cpu);
    }

    // ForceCpu and an unmatched device name never touch Vulkan and say why.
    let forced = engine_with(WaveDevicePreference::ForceCpu, 1);
    let missing = engine_with(
        WaveDevicePreference::NameContains("no-such-vulkan-device".to_string()),
        1,
    );
    for cpu_engine in [&forced, &missing] {
        assert!(cpu_engine.vulkan_device().is_none());
        assert!(cpu_engine.vulkan_engine().is_none());
        assert!(cpu_engine.vulkan_unavailable_reason().is_some());
        assert_eq!(cpu_engine.backend_for(1 << 24), WaveBackend::Cpu);
        assert!(cpu_engine.describe().starts_with("CPU only"));
        let lex = cpu_engine.lex_multi_tu_wave(&tus).unwrap();
        assert_eq!(lex.report.backend, WaveBackend::Cpu);
        assert_eq!(lex.all_tu_states(), big_lex.all_tu_states());
        assert_eq!(
            cpu_engine.lex_multi_tu_wave(&small).unwrap().all_tu_states(),
            small_lex.all_tu_states()
        );
        let stats = cpu_engine.stats();
        assert_eq!((stats.vulkan_waves, stats.unified_buffer_allocations), (0, 0));
    }
    assert!(
        forced
            .vulkan_unavailable_reason()
            .unwrap()
            .contains("ForceCpu")
    );
    let missing_reason = missing.vulkan_unavailable_reason().unwrap();
    if !pure_sandbox()
        && VulkanInstance::new()
            .and_then(|inst| inst.probe_devices())
            .is_ok()
    {
        assert!(
            missing_reason.contains("no-such-vulkan-device"),
            "unexpected missing-device reason: {missing_reason}"
        );
    } else {
        assert!(!missing_reason.is_empty());
    }

    // A caller-built VulkanComputeEngine can be wrapped directly.
    if !pure_sandbox()
        && let Ok(instance) = VulkanInstance::new()
    {
        let probes = instance.probe_devices().unwrap();
        if let Some(&worst) = rank_wave_devices(&probes).last() {
            let raw = VulkanComputeEngine::new(&instance, &probes[worst]).unwrap();
            let wrapped = AdaptiveWaveEngine::with_vulkan_engine(
                raw,
                WaveEngineConfig {
                    gpu_min_grain: 1,
                    ..WaveEngineConfig::default()
                },
            );
            assert_eq!(
                wrapped.vulkan_device().unwrap().device_name,
                probes[worst].device_name
            );
            let lex = wrapped.lex_multi_tu_wave(&small).unwrap();
            assert_eq!(lex.report.backend, WaveBackend::Vulkan);
            assert_eq!(lex.all_tu_states(), small_lex.all_tu_states());
        }
    }
}

#[test]
fn edge_case_waves_agree_on_every_backend() {
    let _vk_guard = lock_vk_test();
    let lone_comment = b"// only a comment".to_vec();
    let lone_string = b"\"only an unclosed string".to_vec();
    let code = b"int x = (1 + {2}[0]); /* c */ auto s = R\"d(raw)d\";\n".to_vec();
    let splices = b"\\\n\\\n".to_vec();
    let shapes: Vec<Vec<Vec<u8>>> = vec![
        vec![],
        vec![vec![]],
        vec![vec![], vec![], vec![], vec![], vec![]],
        vec![code.clone()],
        vec![lone_comment.clone()],
        vec![lone_comment.clone(), code.clone()],
        vec![lone_string.clone(), code.clone(), lone_comment.clone(), code.clone()],
        vec![vec![], lone_string.clone(), vec![], vec![], code.clone(), vec![]],
        vec![splices.clone(), lone_comment.clone(), splices.clone(), code.clone()],
        vec![b"(".to_vec(), b")".to_vec(), b")(".to_vec(), b"(((".to_vec(), b")))".to_vec()],
        vec![vec![b'x'; 255], vec![b'('; 256], vec![b')'; 257], vec![b'"'; 513]],
    ];
    let group_shapes: Vec<Vec<Vec<AffineAlign>>> = vec![
        vec![],
        vec![vec![]],
        vec![vec![], vec![], vec![]],
        vec![vec![AffineAlign::field(8, 3)]],
        vec![
            vec![AffineAlign::field(1, 1), AffineAlign::field(8, 8), AffineAlign::field(2, 2)],
            vec![],
            vec![AffineAlign::field(1 << 31, 1), AffineAlign::field(1, 0), AffineAlign::field(4, 4)],
            vec![AffineAlign::new(3, 4, 1), AffineAlign::new(15, 16, u64::MAX)],
        ],
    ];

    let engines = parity_engines();
    for (shape_idx, shape) in shapes.iter().enumerate() {
        let tus = as_slices(shape);
        let groups = as_slices(&group_shapes[shape_idx % group_shapes.len()]);
        let reference = build_reference(&tus, &groups);
        for (label, engine) in &engines {
            let label = format!("{label}, shape #{shape_idx}");
            let before = engine.stats();
            let lex = engine.lex_multi_tu_wave(&tus).unwrap();
            assert_eq!(lex.all_tu_states(), reference.lex.as_slice(), "{label}");
            assert_eq!(
                engine.layout_multi_group_wave_detailed(&groups).unwrap(),
                reference.layout,
                "{label}"
            );
            assert_eq!(
                engine.dyck_multi_tu_wave(&tus, b'(', b')').unwrap(),
                reference.dyck_parens,
                "{label}"
            );
            assert_eq!(
                engine.dyck_multi_tu_wave(&tus, b'{', b'}').unwrap(),
                reference.dyck_braces,
                "{label}"
            );
            let hashes = engine.hash_multi_tu_wave(&tus).unwrap();
            assert_eq!(hashes.prefixes(), reference.hash_prefixes.as_slice(), "{label}");
            assert_eq!(hashes.tu_count(), tus.len());
            for (i, tu) in tus.iter().enumerate() {
                assert_eq!(hashes.hash_tu(i), Some(reference_span_hash(tu)), "{label}");
            }
            let after = engine.stats();
            assert_eq!(after.waves - before.waves, 5);
            assert_eq!(after.vulkan_fallbacks, 0, "{label}: {:?}", after.last_vulkan_error);
        }
    }

    // Invalid requests are rejected identically everywhere.
    for (label, engine) in &engines {
        let err = engine.dyck_multi_tu_wave(&[&b"()"[..]], b'|', b'|').unwrap_err();
        assert!(err.contains("open and close"), "{label}: {err}");
    }

    // A wave that could leave BicyclicDyck's u32 associativity domain is refused up front. The
    // 40 "TUs" alias one 64 MiB slice, so nothing close to 5 GiB is ever touched.
    let huge_tu = vec![0u8; 1 << 26];
    let huge_wave = vec![huge_tu.as_slice(); 40];
    for (label, engine) in &engines {
        let before = engine.stats();
        let err = engine.dyck_multi_tu_wave(&huge_wave, b'(', b')').unwrap_err();
        assert!(err.contains("associativity domain"), "{label}: {err}");
        assert_eq!(engine.stats(), before, "{label}: a refused wave must not scan anything");
    }
}

#[test]
fn one_shared_engine_serves_concurrent_waves_from_many_threads() {
    let _vk_guard = lock_vk_test();
    let group_storage = build_layout_groups(400, 0x0F0F_F0F0_0000_0011);
    let groups = as_slices(&group_storage);
    let corpora: Vec<Vec<Vec<u8>>> = (0..8u64)
        .map(|t| build_corpus(24 + (t as usize) * 5, 0xC0DE_0000_0000_0000 + t))
        .collect();
    let references: Vec<Reference> = corpora
        .iter()
        .map(|corpus| build_reference(&as_slices(corpus), &groups))
        .collect();

    for (label, engine) in &parity_engines() {
        std::thread::scope(|scope| {
            for (corpus, reference) in corpora.iter().zip(&references) {
                let groups = &groups;
                scope.spawn(move || {
                    let tus = as_slices(corpus);
                    for _ in 0..3 {
                        let lex = engine.lex_multi_tu_wave(&tus).unwrap();
                        assert_eq!(lex.all_tu_states(), reference.lex.as_slice(), "{label}");
                        assert_eq!(
                            engine.layout_multi_group_wave_detailed(groups).unwrap(),
                            reference.layout,
                            "{label}"
                        );
                        assert_eq!(
                            engine.dyck_multi_tu_wave(&tus, b'{', b'}').unwrap(),
                            reference.dyck_braces,
                            "{label}"
                        );
                        // Two live indexes at once: each holds its own pooled prefix buffer.
                        let first = engine.hash_multi_tu_wave(&tus).unwrap();
                        let second = engine.hash_multi_tu_wave(&tus).unwrap();
                        assert_eq!(first.prefixes(), reference.hash_prefixes.as_slice(), "{label}");
                        assert_eq!(second.prefixes(), first.prefixes(), "{label}");
                    }
                });
            }
        });
        let stats = engine.stats();
        assert_eq!(stats.waves, 8 * 3 * 5, "{label}");
        assert_eq!(stats.vulkan_fallbacks, 0, "{label}: {:?}", stats.last_vulkan_error);
        if engine.vulkan_device().is_some() {
            assert_eq!(stats.vulkan_waves, stats.waves, "{label}");
        }
    }
}

#[test]
fn cpu_fallback_is_deterministic_for_every_thread_count() {
    // The parallel scan itself, against the sequential reference, for all four monoids.
    let text: Vec<u8> = build_corpus(8, 0x7777_0000_1111_0005).concat();
    let lex_in: Vec<LexEndo16> = text.iter().map(|&b| LexEndo16::from_source_byte(b)).collect();
    let dyck_in: Vec<BicyclicDyck> = text
        .iter()
        .map(|&b| BicyclicDyck::from_ascii_delimiter(b))
        .collect();
    let hash_in: Vec<PolyHashEndo64> = text.iter().map(|&b| PolyHashEndo64::from_byte(b)).collect();
    let affine_in: Vec<AffineAlign> = build_layout_groups(200, 0x9999_0000_2222_0007).concat();

    fn check<M: Monoid + Copy>(input: &[M]) {
        for n in [0usize, 1, 2, 3, 7, 64, 1_000, input.len()] {
            let n = n.min(input.len());
            let expected = cpu_inclusive_scan(&input[..n]);
            for threads in [0usize, 1, 2, 3, 5, 8, 20, 64, 1_000] {
                let mut data = input[..n].to_vec();
                cpu_par_inclusive_scan_in_place(&mut data, threads);
                assert_eq!(data, expected, "n={n}, threads={threads}");
            }
        }
    }
    check(&lex_in);
    check(&dyck_in);
    check(&hash_in);
    check(&affine_in);

    // Whole waves through CPU-only engines with different thread counts, forced parallel.
    let corpus = build_corpus(40, 0x4242_4242_0000_0009);
    let tus = as_slices(&corpus);
    let group_storage = build_layout_groups(300, 0x1357_9BDF_0000_000B);
    let groups = as_slices(&group_storage);
    let reference = build_reference(&tus, &groups);
    for cpu_threads in [1usize, 2, 3, 7, 20] {
        let engine = AdaptiveWaveEngine::new(WaveEngineConfig {
            device: WaveDevicePreference::ForceCpu,
            cpu_threads,
            cpu_par_min_grain: 1,
            ..WaveEngineConfig::default()
        });
        assert_eq!(engine.cpu_threads(), cpu_threads);
        let label = format!("CPU x{cpu_threads}");
        drop(run_and_check_wave(&label, &engine, &tus, &groups, &reference, false));
    }
}

// ============================================================================
// 4. Resident engine: back-to-back waves from pooled buffers
// ============================================================================

#[test]
fn resident_engine_runs_back_to_back_32_to_128_tu_waves_from_pooled_buffers() {
    let _vk_guard = lock_vk_test();
    let wave_sizes = [32usize, 64, 128, 96];
    let corpora: Vec<Vec<Vec<u8>>> = wave_sizes
        .iter()
        .map(|&k| build_corpus(k, 0xFACE_0000_0000_0000 + k as u64))
        .collect();
    let group_storage = build_layout_groups(1_500, 0x2468_ACE0_0000_000D);
    let groups = as_slices(&group_storage);
    let references: Vec<Reference> = corpora
        .iter()
        .map(|corpus| build_reference(&as_slices(corpus), &groups))
        .collect();

    // One engine per backend for the whole test, default `gpu_min_grain`.
    let mut engines = vec![("Auto".to_string(), AdaptiveWaveEngine::auto())];
    let lavapipe = engine_with(WaveDevicePreference::Kind(DeviceKind::Cpu), DEFAULT_GPU_MIN_GRAIN);
    if lavapipe.vulkan_device().is_some() {
        engines.push(("lavapipe".to_string(), lavapipe));
    }
    engines.push((
        "ForceCpu".to_string(),
        engine_with(WaveDevicePreference::ForceCpu, DEFAULT_GPU_MIN_GRAIN),
    ));

    println!("=== Resident engine, back-to-back waves of {wave_sizes:?} TUs ===");
    for (label, engine) in &engines {
        println!("  [{label}] {}", engine.describe());
        let on_vulkan = engine.vulkan_device().is_some();
        let mut allocations_after_warmup = 0;
        let mut wave_walls: Vec<(usize, usize, Duration)> = Vec::new();
        for round in 0..4 {
            for (corpus, reference) in corpora.iter().zip(&references) {
                let tus = as_slices(corpus);
                let bytes: usize = tus.iter().map(|tu| tu.len()).sum();
                assert!(bytes >= DEFAULT_GPU_MIN_GRAIN);
                let t0 = Instant::now();
                let hashes = run_and_check_wave(label, engine, &tus, &groups, reference, false);
                drop(hashes);
                if round > 0 {
                    wave_walls.push((tus.len(), bytes, t0.elapsed()));
                }
            }
            let stats = engine.stats();
            assert_eq!(stats.vulkan_fallbacks, 0, "{label}: {:?}", stats.last_vulkan_error);
            if round == 0 {
                allocations_after_warmup = stats.unified_buffer_allocations;
            } else {
                assert_eq!(
                    stats.unified_buffer_allocations, allocations_after_warmup,
                    "{label}: round {round} allocated a UnifiedBuffer after the pool was warm"
                );
            }
        }

        let stats = engine.stats();
        let total_waves = (4 * wave_sizes.len() * 6) as u64;
        assert_eq!(stats.waves, total_waves);
        if on_vulkan {
            // Every wave here is above the grain: all of them ran as single Vulkan submissions on
            // the one engine, and all but the warm-up allocations came from the pool.
            assert_eq!(stats.vulkan_waves, total_waves);
            assert_eq!(stats.cpu_waves, 0);
            assert!(allocations_after_warmup > 0);
            assert!(allocations_after_warmup <= (4 * wave_sizes.len()) as u64);
            assert_eq!(
                stats.unified_buffer_reuses + stats.unified_buffer_allocations,
                total_waves
            );
        } else {
            assert_eq!(stats.cpu_waves, total_waves);
            assert_eq!(stats.unified_buffer_allocations, 0);
        }

        for &k in &wave_sizes {
            let mut walls: Vec<Duration> = wave_walls
                .iter()
                .filter(|(tu_count, _, _)| *tu_count == k)
                .map(|(_, _, wall)| *wall)
                .collect();
            walls.sort();
            let bytes = wave_walls.iter().find(|(c, _, _)| *c == k).unwrap().1;
            let best = walls[0];
            println!(
                "      {k:>3} TUs ({bytes:>7} B): all 6 wave ops + verification best {:>8.3} ms, \
                 median {:>8.3} ms",
                best.as_secs_f64() * 1e3,
                walls[walls.len() / 2].as_secs_f64() * 1e3,
            );
        }
        println!(
            "      waves={} vulkan={} cpu={} | UnifiedBuffer allocations={} reuses={} | \
             scan time vulkan {:.3} ms, cpu {:.3} ms",
            stats.waves,
            stats.vulkan_waves,
            stats.cpu_waves,
            stats.unified_buffer_allocations,
            stats.unified_buffer_reuses,
            stats.vulkan_scan_time.as_secs_f64() * 1e3,
            stats.cpu_scan_time.as_secs_f64() * 1e3,
        );
    }
}

// ============================================================================
// 5. Parity under VK_LAYER_KHRONOS_validation with synchronization validation
// ============================================================================

#[test]
fn wave_parity_holds_under_khronos_validation_with_sync_validation() {
    let _vk_guard = lock_vk_test();
    if std::env::var_os(VALIDATION_CHILD_ENV).is_some() {
        return;
    }
    if pure_sandbox() {
        eprintln!("SKIP: GPUCC_PURE_SANDBOX is set");
        return;
    }
    if VulkanInstance::new().is_err() {
        eprintln!("SKIP: no Vulkan 1.4 loader, nothing to validate");
        return;
    }

    let exe = std::env::current_exe().expect("current_exe");
    let output = std::process::Command::new(exe)
        .args([PARITY_TEST_NAME, DAEMON_TEST_NAME, "--exact", "--nocapture", "--test-threads=1"])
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

    // The layer announces itself and what it checks when the instance is created.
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
    let instances = text.matches("Current Validation Enabled").count();
    println!(
        "Khronos validation (core + synchronization) active on {instances} Vulkan instance(s): \
         0 errors, 0 warnings across the 64-TU parity and back-to-back wave tests"
    );
}
