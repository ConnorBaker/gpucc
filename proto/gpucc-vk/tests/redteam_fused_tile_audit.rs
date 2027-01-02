//! Independent red-team audit of the register-coarsened tile-summary fused frontend
//! (`gpucc_vk::spirv_fused_tile`, `FusedFrontendOptions`, SWAR raw-string prefilter).
//!
//! Nothing here reuses the corpora or oracles of `fused_tile_frontend.rs`:
//!
//!   1. A **per-flat-byte reference model** written from the per-byte `FusedFrontendStage`
//!      specification (one generator per flat index, one fold, one Dyck walk per TU) is compared
//!      with the tile kernels through the raw engine entry point, on every Vulkan 1.4 device,
//!      under *hostile but valid* metadata: arbitrary sorted raw-string spans (crossing TU
//!      boundaries, adjacent, ending on the last byte), random sentinel bytes, the whole `0..=255`
//!      byte range, storms of thousands of empty TUs, all-empty waves, and forced 2D grids.
//!   2. Code-only delimiter random walks (no literal or comment ever hides a delimiter), so the
//!      `max(A, prefix.opens + B)` tile reduction is exercised on every byte of multi-tile TUs.
//!   3. Concurrent mixed-mode waves on one shared engine (one scratch arena, two kernel families).
//!   4. The SWAR `has_cpp20_raw_string_candidate` against the byte-at-a-time loop it replaced.
//!   5. The lex+dyck contract on the CPU fallback (runs under `GPUCC_PURE_SANDBOX=1`).
//!   6. Unaligned / non-multiple-of-4 (`N % 4 != 0`, `N = 1, 2, 3, 4, 5, 7, 255, 256, 257, 1023,
//!      1024, 1025, 2047, 2048, 2049, ...`) tail-word reads & writes with poisoned `raw_buf` tails
//!      and `states_out` canary tails, sub-word/sub-thread multi-TU packing (`5+` tiny TUs in one
//!      `K`-byte window), tile-edge splice/`ud-suffix`/raw-string straddles, and `85,000+`-byte
//!      multi-tile Dyck walks.
//!   7. Dirty `SlabPool` mode-switching reuse (`FULL -> LEX_DYCK -> FULL`), `u32` domain overflow
//!      guards, 2D workgroup grid overflow protection, SPIR-V 1.6 `OpControlBarrier` uniformity &
//!      memory-semantics verification, and `VK_LAYER_KHRONOS_validation` + `VK_LAYER_VALIDATE_SYNC=1`.

use gpucc_vk::device::{DeviceKind, VulkanInstance};
use gpucc_vk::engine::compute_dispatch_grid_2d;
use gpucc_vk::monoid::{
    LexEndo16, Monoid, PolyHashEndo64, cpu_lex_cpp20_source_states, extract_cpp20_raw_string_spans,
    has_cpp20_raw_string_candidate, lex_state,
};
use gpucc_vk::spirv_emit::{
    MonoidKind, ScanKernelStage, emit_monoid_kernel_spirv, validate_spirv_vulkan14,
};
use gpucc_vk::spirv_fused_tile::{FusedTileConfig, FusedTileStage, emit_fused_tile_spirv};
use gpucc_vk::spirv_parse::{ParseStage, emit_parse_spirv};
use gpucc_vk::wave_batch::{
    AdaptiveWaveEngine, FusedMultiTuFrontendWave, TuCodeDyckSummaries, WaveBackend,
    WaveDevicePreference, WaveEngineConfig, cpu_code_only_dyck_summaries, rank_wave_devices,
};
use gpucc_vk::{FusedFrontendOptions, VulkanComputeEngine};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, MutexGuard};

const REDTEAM_VALIDATION_CHILD_ENV: &str = "GPUCC_REDTEAM_FUSED_TILE_VALIDATION_CHILD";

/// Process-local lock serializing independent `VkInstance` lifecycles in this test binary.
static VK_TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_vk_test() -> MutexGuard<'static, ()> {
    VK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn pure_sandbox() -> bool {
    std::env::var_os("GPUCC_PURE_SANDBOX").is_some()
}

const MODES: [FusedFrontendOptions; 2] =
    [FusedFrontendOptions::FULL, FusedFrontendOptions::LEX_DYCK];

struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % (bound.max(1) as u64)) as usize
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }
}

fn as_slices(owned: &[Vec<u8>]) -> Vec<&[u8]> {
    owned.iter().map(Vec::as_slice).collect()
}

// ============================================================================
// Per-flat-byte reference model
// ============================================================================

/// One flat wave exactly as the engine entry point takes it.
struct FlatWave {
    /// `n_flat` bytes: TU bodies separated by one (arbitrary) sentinel byte each.
    raw: Vec<u8>,
    /// `tu_count + 1` flat segment starts (`starts[tu_count] == n_flat`).
    starts: Vec<u32>,
    /// Sorted, pairwise-disjoint `(open, close)` flat spans.
    spans: Vec<(u32, u32)>,
}

impl FlatWave {
    fn tu_count(&self) -> usize {
        self.starts.len() - 1
    }

    fn n_flat(&self) -> usize {
        self.raw.len()
    }

    fn total_bytes(&self) -> usize {
        self.n_flat() - (self.tu_count() - 1)
    }

    /// `[tu_start, tu_end)` of TU `i` (`tu_end` is the sentinel slot, or `n_flat` for the last).
    fn tu_range(&self, i: usize) -> (usize, usize) {
        let start = self.starts[i] as usize;
        let end = if i + 1 < self.tu_count() {
            self.starts[i + 1] as usize - 1
        } else {
            self.n_flat()
        };
        (start, end)
    }

    fn meta(&self) -> Vec<u32> {
        let mut meta = self.starts.clone();
        meta.push(self.spans.len() as u32);
        for &(open, close) in &self.spans {
            meta.extend([open, close]);
        }
        meta
    }
}

struct Expected {
    /// `n_flat` states; sentinel slots hold `CODE`.
    states: Vec<u8>,
    /// `tu_count * 12` summary words.
    sums: Vec<u32>,
    /// `total_bytes + 1` prefixes.
    hashes: Vec<PolyHashEndo64>,
}

/// The `LexEndo16` generator of flat slot `g` inside its TU `[tu_start, tu_end)`.
fn model_generator(wave: &FlatWave, g: usize, tu_start: usize, tu_end: usize) -> LexEndo16 {
    let raw = &wave.raw;
    if let Some(&(_, close)) = wave
        .spans
        .iter()
        .find(|&&(open, close)| (open as usize) <= g && g <= (close as usize))
    {
        return LexEndo16::constant(if g == close as usize {
            lex_state::CODE
        } else {
            lex_state::STR
        });
    }
    let at = |i: usize| raw[i];
    let (has_p1, has_p2) = (g > tu_start, g >= tu_start + 2);
    let (has_n1, has_n2) = (g + 1 < tu_end, g + 2 < tu_end);
    let cur = at(g);
    let spliced = (cur == b'\\' && has_n1 && at(g + 1) == b'\n')
        || (cur == b'\\' && has_n2 && at(g + 1) == b'\r' && at(g + 2) == b'\n')
        || (has_p1 && at(g - 1) == b'\\' && cur == b'\n')
        || (has_p1 && has_n1 && at(g - 1) == b'\\' && cur == b'\r' && at(g + 1) == b'\n')
        || (has_p2 && at(g - 2) == b'\\' && at(g - 1) == b'\r' && cur == b'\n');
    if spliced {
        return LexEndo16::IDENTITY;
    }
    let base = LexEndo16::from_source_byte(cur);
    let ident_start = cur.is_ascii_alphabetic() || cur == b'_' || cur == b'$';
    if !(ident_start && has_p1) {
        return base;
    }
    // Post-literal `ud-suffix`: the nearest byte before `g` that is not part of a line splice.
    let mut c = g;
    while c > tu_start {
        let b1 = at(c - 1);
        let room = c - tu_start;
        if b1 == b'\n' && room >= 3 && at(c - 3) == b'\\' && at(c - 2) == b'\r' {
            c -= 3;
        } else if b1 == b'\n' && room >= 2 && at(c - 2) == b'\\' {
            c -= 2;
        } else {
            return if b1 == b'"' || b1 == b'\'' {
                base.with_override(lex_state::CODE, lex_state::IDENT)
            } else {
                base
            };
        }
    }
    base
}

fn model_wave(wave: &FlatWave) -> Expected {
    let n_flat = wave.n_flat();
    let mut states = vec![lex_state::CODE; n_flat];
    let mut sums = Vec::with_capacity(wave.tu_count() * 12);
    let mut hashes = vec![PolyHashEndo64::IDENTITY];
    let mut acc = PolyHashEndo64::IDENTITY;
    for i in 0..wave.tu_count() {
        let (tu_start, tu_end) = wave.tu_range(i);
        // Every TU starts in CODE: the sentinel before it is a constant reset.
        let mut st = lex_state::CODE;
        let mut lanes = [(0u32, 0u32, 0u32); 3];
        for g in tu_start..tu_end {
            st = model_generator(wave, g, tu_start, tu_end).eval(st);
            states[g] = st;
            acc = acc.combine(&PolyHashEndo64::from_byte(wave.raw[g]));
            hashes.push(acc);
            if st != lex_state::CODE {
                continue;
            }
            for (lane, (open, close)) in [(b'{', b'}'), (b'(', b')'), (b'[', b']')]
                .into_iter()
                .enumerate()
            {
                let (closes, opens, max_depth) = &mut lanes[lane];
                if wave.raw[g] == open {
                    *opens += 1;
                    *max_depth = (*max_depth).max(*opens);
                } else if wave.raw[g] == close {
                    if *opens > 0 {
                        *opens -= 1;
                    } else {
                        *closes += 1;
                    }
                }
            }
        }
        for (closes, opens, max_depth) in lanes {
            sums.extend([closes, opens, max_depth, 0]);
        }
    }
    Expected {
        states,
        sums,
        hashes,
    }
}

// ============================================================================
// Hostile flat-wave generators
// ============================================================================

const CODE_DELIMS: &[u8] = b"{{{}}}((()))[[[]]] ;x";
const SPLICY: &[u8] = b"\\\\\\\n\n\r\r\"'aR_ {(";
const LEXY: &[u8] = b"{}()[]\"'/*\\\n\rRuL8_ax0.e+ ;=$";

fn random_body(rng: &mut SplitMix, len: usize, flavour: usize) -> Vec<u8> {
    const SNIPPETS: &[&[u8]] = &[
        b"\\\n",
        b"\\\r\n",
        b"\"x\"\\\n\\\r\n_ud",
        b"'c'\\\n_s",
        b"R\"(",
        b")\"",
        b"R\"d-(",
        b")d-\"",
        b"u8R\"(a)\"",
        b"/*",
        b"*/",
        b"//",
        b"1'000e+5",
        b"0x1p-3",
    ];
    let mut body = Vec::with_capacity(len + 16);
    while body.len() < len {
        match flavour {
            0 => body.push(rng.next() as u8),
            1 => body.push(*rng.pick(CODE_DELIMS)),
            2 => body.push(*rng.pick(SPLICY)),
            _ => {
                if rng.below(5) == 0 {
                    body.extend_from_slice(rng.pick(SNIPPETS));
                } else {
                    body.push(*rng.pick(LEXY));
                }
            }
        }
    }
    body.truncate(len);
    body
}

/// TU lengths for one wave; `shape` selects the layout family.
fn random_tu_lens(rng: &mut SplitMix, shape: usize) -> Vec<usize> {
    const EDGES: [usize; 9] = [4, 8, 16, 1024, 2048, 4096, 3072, 5120, 6144];
    match shape {
        // Storm: thousands of TUs, almost all empty (whole threads and tiles of sentinels).
        0 => (0..(2500 + rng.below(3000)))
            .map(|_| if rng.below(40) == 0 { rng.below(70) } else { 0 })
            .collect(),
        // A few TUs spanning many tiles each.
        1 => (0..(2 + rng.below(4))).map(|_| 3000 + rng.below(9000)).collect(),
        // Boundaries on / next to thread and tile edges.
        2 => {
            let mut lens = Vec::new();
            let mut flat = 0usize;
            for _ in 0..(6 + rng.below(20)) {
                let edge = flat.next_multiple_of(*rng.pick(&EDGES)) + *rng.pick(&EDGES);
                let target = (edge + rng.below(3)).saturating_sub(1);
                let len = target.saturating_sub(flat);
                lens.push(len);
                flat += len + 1;
            }
            lens
        }
        // Nothing but sentinels: `total_bytes == 0`, `n_flat == tu_count - 1`.
        3 => vec![0; 2 + rng.below(4000)],
        // Small mixed TUs, first and/or last empty.
        _ => {
            let mut lens: Vec<usize> = (0..(20 + rng.below(300)))
                .map(|_| match rng.below(6) {
                    0 => 0,
                    1 => rng.below(20),
                    _ => rng.below(260),
                })
                .collect();
            if rng.below(2) == 0 {
                lens[0] = 0;
            }
            if rng.below(2) == 0 {
                *lens.last_mut().unwrap() = 0;
            }
            lens
        }
    }
}

/// Build a flat wave with TU bodies of `flavour`, random sentinel bytes and either the honest
/// raw-string spans of each TU or hostile arbitrary ones.
fn random_flat_wave(rng: &mut SplitMix, shape: usize, flavour: usize, hostile_spans: bool) -> FlatWave {
    const SENTINELS: &[u8] = b"\0\"'\\\n\r{}()[]R/*_a ";
    let lens = random_tu_lens(rng, shape);
    let mut raw = Vec::new();
    let mut starts = Vec::with_capacity(lens.len() + 1);
    let mut spans = Vec::new();
    for (i, &len) in lens.iter().enumerate() {
        starts.push(raw.len() as u32);
        let body = random_body(rng, len, flavour);
        if !hostile_spans {
            for (open, close) in extract_cpp20_raw_string_spans(&body) {
                spans.push((raw.len() as u32 + open, raw.len() as u32 + close));
            }
        }
        raw.extend_from_slice(&body);
        if i + 1 < lens.len() {
            raw.push(*rng.pick(SENTINELS));
        }
    }
    starts.push(raw.len() as u32);
    if hostile_spans && raw.len() >= 2 {
        // Arbitrary sorted, disjoint `(open < close < n_flat)` spans: any length, any phase,
        // across TU boundaries, back to back, and (sometimes) closing on the very last byte.
        let n = raw.len();
        let mut cursor = rng.below(6);
        while cursor + 1 < n && spans.len() < 400 {
            let span_len = match rng.below(4) {
                0 => 1,
                1 => 1 + rng.below(9),
                2 => 1 + rng.below(40),
                _ => 1 + rng.below(3000),
            };
            let close = (cursor + span_len).min(n - 1);
            spans.push((cursor as u32, close as u32));
            cursor = close + 1 + if rng.below(3) == 0 { 0 } else { rng.below(600) };
        }
        if rng.below(2) == 0
            && let Some(last) = spans.last_mut()
            && (last.1 as usize) < n - 1
            && rng.below(2) == 0
        {
            last.1 = (n - 1) as u32;
        }
    }
    FlatWave { raw, starts, spans }
}

// ============================================================================
// Direct engine harness
// ============================================================================

struct DeviceUnderTest {
    name: String,
    engine: VulkanComputeEngine,
    native_grid: [u32; 3],
}

/// Every Vulkan 1.4 BDA compute device, or `None` (after printing `[SKIP]`) when there is none.
fn open_devices(what: &str) -> Option<(Arc<VulkanInstance>, Vec<DeviceUnderTest>)> {
    if pure_sandbox() {
        eprintln!("[SKIP] {what}: GPUCC_PURE_SANDBOX is set");
        return None;
    }
    let Ok(inst) = VulkanInstance::new() else {
        eprintln!("[SKIP] {what}: no Vulkan 1.4 loader");
        return None;
    };
    let Ok(probes) = inst.probe_devices() else {
        eprintln!("[SKIP] {what}: device enumeration failed");
        return None;
    };
    let mut devices = Vec::new();
    for idx in rank_wave_devices(&probes) {
        match VulkanComputeEngine::new(&inst, &probes[idx]) {
            Ok(engine) => devices.push(DeviceUnderTest {
                name: probes[idx].device_name.clone(),
                native_grid: engine.probe.max_compute_work_group_count,
                engine,
            }),
            Err(e) => eprintln!("[SKIP] {what}: {}: {e}", probes[idx].device_name),
        }
    }
    if devices.is_empty() {
        eprintln!("[SKIP] {what}: no Vulkan 1.4 BDA compute device");
        return None;
    }
    Some((inst, devices))
}

/// Submit `wave` through the raw engine entry point in `options` mode and compare every output
/// word with `want`. Input tail bytes past `n_flat` are poisoned with hostile lookahead characters,
/// and output buffers carry non-zero canary tails to verify zero OOB reads/writes and zero
/// clobbering of bytes past `n_flat`.
fn submit_and_compare(
    dev: &DeviceUnderTest,
    tag: &str,
    wave: &FlatWave,
    want: &Expected,
    options: FusedFrontendOptions,
) {
    const RAW_POISON: &[u8] = b"\n\r\"'})]/*R_ud0\xFF\\";
    const TAIL_BYTES: usize = 32;
    const TAIL_WORDS: usize = 16;
    const TAIL_HASHES: usize = 8;

    let engine = &dev.engine;
    let n_flat = wave.n_flat();
    let meta = wave.meta();
    let mut raw_buf = engine
        .alloc_unified_buffer::<u8>(n_flat + TAIL_BYTES)
        .unwrap();
    let mut meta_buf = engine.alloc_unified_buffer::<u32>(meta.len()).unwrap();
    let mut states = engine
        .alloc_unified_buffer::<u8>(n_flat + TAIL_BYTES)
        .unwrap();
    let mut sums = engine
        .alloc_unified_buffer::<u32>(want.sums.len() + TAIL_WORDS)
        .unwrap();
    let mut hashes = engine
        .alloc_unified_buffer::<PolyHashEndo64>(want.hashes.len() + TAIL_HASHES)
        .unwrap();

    for (i, slot) in raw_buf.as_mut_slice().iter_mut().enumerate() {
        *slot = RAW_POISON[i % RAW_POISON.len()];
    }
    raw_buf.as_mut_slice()[..n_flat].copy_from_slice(&wave.raw);
    meta_buf.as_mut_slice().copy_from_slice(&meta);

    let state_canary = |idx: usize| -> u8 { 0xA5u8.wrapping_add((idx as u8).wrapping_mul(37)) | 0x80 };
    for (i, slot) in states.as_mut_slice().iter_mut().enumerate() {
        *slot = state_canary(i);
    }
    sums.as_mut_slice().fill(0xDEAD_BEEF);
    let hash_canary = PolyHashEndo64 {
        mul: 7,
        hash: 0xCAFE_BABE_DEAD_BEEF,
    };
    hashes.as_mut_slice().fill(hash_canary);

    engine
        .submit_fused_multi_tu_frontend_zero_copy_with_options(
            &raw_buf,
            &meta_buf,
            &mut states,
            &mut sums,
            options.compute_hash_index.then_some(&mut hashes),
            n_flat as u32,
            wave.tu_count() as u32,
            wave.total_bytes() as u32,
            options,
        )
        .unwrap_or_else(|e| panic!("{tag}: submit failed: {e}"));

    let got_states = &states.as_slice()[..n_flat];
    if got_states != want.states.as_slice() {
        let at = got_states
            .iter()
            .zip(&want.states)
            .position(|(a, b)| a != b)
            .unwrap();
        let tu = wave.starts.partition_point(|&s| (s as usize) <= at) - 1;
        let lo = at.saturating_sub(20);
        panic!(
            "{tag}: lexical state diverged at flat byte {at} (TU #{tu} {:?}): got {}, expected \
             {}; bytes {lo}..={at}: {:?}; spans near: {:?}",
            wave.tu_range(tu),
            got_states[at],
            want.states[at],
            &wave.raw[lo..=at],
            wave.spans
                .iter()
                .filter(|s| (s.1 as usize) + 64 >= at && (s.0 as usize) <= at + 64)
                .collect::<Vec<_>>()
        );
    }
    for (off, &byte) in states.as_slice()[n_flat..].iter().enumerate() {
        let idx = n_flat + off;
        let want_canary = state_canary(idx);
        assert_eq!(
            byte, want_canary,
            "{tag}: states_out tail byte {idx} (n_flat={n_flat}, n_flat%4={}) clobbered: \
             got 0x{byte:02x}, expected canary 0x{want_canary:02x}",
            n_flat % 4
        );
    }

    let got_sums = &sums.as_slice()[..want.sums.len()];
    if got_sums != want.sums.as_slice() {
        let at = got_sums
            .iter()
            .zip(&want.sums)
            .position(|(a, b)| a != b)
            .unwrap();
        let (tu, lane, field) = (at / 12, (at % 12) / 4, at % 4);
        panic!(
            "{tag}: Dyck summary of TU #{tu} {:?} lane {lane} field {field} \
             (0=closes 1=opens 2=max_depth 3=base): got {}, expected {}",
            wave.tu_range(tu),
            got_sums[at],
            want.sums[at]
        );
    }
    assert!(
        sums.as_slice()[want.sums.len()..]
            .iter()
            .all(|&w| w == 0xDEAD_BEEF),
        "{tag}: summaries_out tail words past tu_count * 12 were clobbered"
    );

    if options.compute_hash_index {
        let got = &hashes.as_slice()[..want.hashes.len()];
        if got != want.hashes.as_slice() {
            let at = got.iter().zip(&want.hashes).position(|(a, b)| a != b);
            panic!("{tag}: PolyHashEndo64 prefix table diverged, first at slot {at:?}");
        }
        assert!(
            hashes.as_slice()[want.hashes.len()..]
                .iter()
                .all(|&h| h == hash_canary),
            "{tag}: hash_out tail slots past total_bytes + 1 were clobbered"
        );
    } else {
        assert!(
            hashes.as_slice().iter().all(|&h| h == hash_canary),
            "{tag}: a lex+dyck wave must never touch a hash table"
        );
    }
}

/// The model itself must agree with the standalone per-TU CPU lexer whenever the spans are the
/// honest ones (this is what keeps the model an independent oracle rather than a second guess).
fn assert_model_matches_cpu_lexer(tag: &str, wave: &FlatWave, want: &Expected) {
    for i in 0..wave.tu_count() {
        let (start, end) = wave.tu_range(i);
        let tu = &wave.raw[start..end];
        let cpu_states = cpu_lex_cpp20_source_states(tu);
        assert_eq!(
            &want.states[start..end],
            cpu_states.as_slice(),
            "{tag}: model vs CPU lexer states on TU #{i} {:?}",
            String::from_utf8_lossy(tu)
        );
        let d = cpu_code_only_dyck_summaries(tu, &cpu_states);
        let words: Vec<u32> = d
            .as_array()
            .iter()
            .flat_map(|l| [l.unmatched_closes, l.unmatched_opens, l.max_depth, 0])
            .collect();
        assert_eq!(&want.sums[i * 12..i * 12 + 12], words.as_slice(), "{tag}: TU #{i}");
    }
}

#[test]
fn tile_kernels_match_the_per_byte_model_under_hostile_meta_on_every_device() {
    let _vk_guard = lock_vk_test();
    let Some((_inst, mut devices)) = open_devices("hostile-meta model parity") else {
        return;
    };
    let mut rng = SplitMix(0x5EED_71E5_0000_0001);
    let mut waves: Vec<(String, FlatWave, Expected)> = Vec::new();
    for round in 0..3 {
        for shape in 0..5 {
            for flavour in 0..4 {
                for hostile in [false, true] {
                    // Shape 3 has no body bytes: one flavour is enough.
                    if shape == 3 && (flavour != 0 || round != 0) {
                        continue;
                    }
                    let wave = random_flat_wave(&mut rng, shape, flavour, hostile);
                    if wave.n_flat() == 0 {
                        continue;
                    }
                    let want = model_wave(&wave);
                    let tag = format!(
                        "round {round} shape {shape} flavour {flavour} hostile_spans={hostile} \
                         ({} TUs, {} flat B, {} spans)",
                        wave.tu_count(),
                        wave.n_flat(),
                        wave.spans.len()
                    );
                    if !hostile {
                        assert_model_matches_cpu_lexer(&tag, &wave, &want);
                    }
                    waves.push((tag, wave, want));
                }
            }
        }
    }
    assert!(waves.iter().any(|(_, w, _)| w.tu_count() > 256 * 8 && w.spans.len() > 8));
    assert!(waves.iter().any(|(_, w, _)| w.total_bytes() == 0 && w.tu_count() > 2));

    let mut submits = 0usize;
    for dev in &mut devices {
        // Software rasterizers get every third wave: 256 barrier-synchronised invocations per
        // tile are slow there, and the kernels are the same SPIR-V.
        let stride = if dev.name.to_ascii_lowercase().contains("llvmpipe") { 3 } else { 1 };
        for (w, (tag, wave, want)) in waves.iter().enumerate().filter(|(w, _)| w % stride == 0) {
            // Every fourth wave runs on a tiny 1D dispatch limit: 2D grids + padding workgroups.
            dev.engine.probe.max_compute_work_group_count = dev.native_grid;
            if w % 4 == 3 {
                dev.engine.probe.max_compute_work_group_count[0] = [1, 2, 7][(w / 4) % 3];
            }
            for options in MODES {
                let tag = format!(
                    "{} / {tag} / grid x <= {} [{options:?}]",
                    dev.name, dev.engine.probe.max_compute_work_group_count[0]
                );
                submit_and_compare(dev, &tag, wave, want, options);
                submits += 1;
            }
        }
        dev.engine.probe.max_compute_work_group_count = dev.native_grid;
    }
    println!(
        "red-team per-byte model: {} hostile waves, {submits} direct submits bit-exact on {} \
         device(s)",
        waves.len(),
        devices.len()
    );
}

// ============================================================================
// Code-only delimiter random walks through the wave API (GPU, lavapipe, CPU)
// ============================================================================

struct TuReference {
    states: Vec<Vec<u8>>,
    dyck: Vec<TuCodeDyckSummaries>,
    hash_prefixes: Vec<PolyHashEndo64>,
}

fn per_tu_reference(tus: &[&[u8]]) -> TuReference {
    let states: Vec<Vec<u8>> = tus.iter().map(|tu| cpu_lex_cpp20_source_states(tu)).collect();
    let dyck = tus
        .iter()
        .zip(&states)
        .map(|(tu, st)| cpu_code_only_dyck_summaries(tu, st))
        .collect();
    let mut acc = PolyHashEndo64::IDENTITY;
    let mut hash_prefixes = vec![acc];
    for &b in tus.iter().flat_map(|tu| tu.iter()) {
        acc = acc.combine(&PolyHashEndo64::from_byte(b));
        hash_prefixes.push(acc);
    }
    TuReference {
        states,
        dyck,
        hash_prefixes,
    }
}

fn assert_wave_equals_reference(
    tag: &str,
    tus: &[&[u8]],
    wave: &FusedMultiTuFrontendWave,
    want: &TuReference,
    options: FusedFrontendOptions,
) {
    assert_eq!(wave.tu_count(), tus.len(), "{tag}");
    for i in 0..tus.len() {
        assert!(
            wave.tu_states(i) == Some(want.states[i].as_slice()),
            "{tag}: lexical states of TU #{i} (len {})",
            tus[i].len()
        );
        assert_eq!(
            wave.tu_dyck(i),
            Some(&want.dyck[i]),
            "{tag}: Dyck summary of TU #{i} (len {})",
            tus[i].len()
        );
    }
    assert_eq!(wave.has_hash_index(), options.compute_hash_index, "{tag}");
    if options.compute_hash_index {
        assert!(
            wave.hash_index().prefixes() == want.hash_prefixes.as_slice(),
            "{tag}: hash prefix table"
        );
    } else {
        assert!(wave.hash_index().prefixes().is_empty(), "{tag}");
        assert!((0..tus.len()).all(|i| wave.hash_tu(i).is_none()), "{tag}");
    }
}

/// A random delimiter walk in live code: `bias` steers it deeper (`> 50`) or shallower, and it is
/// cut into TUs at arbitrary points so TUs start with unmatched closers and end with open nests.
fn delimiter_walk_corpus(rng: &mut SplitMix, total: usize, tu_count: usize) -> Vec<Vec<u8>> {
    let mut stream = Vec::with_capacity(total);
    let mut bias = 70usize;
    while stream.len() < total {
        if rng.below(700) == 0 {
            bias = *rng.pick(&[5, 30, 50, 70, 95]);
        }
        let lane = rng.below(3);
        let byte = match rng.below(100) {
            r if r < bias / 2 => b"{(["[lane],
            r if r < 50 => b"})]"[lane],
            r if r < 50 + bias / 2 => b"{(["[rng.below(3)],
            r if r < 97 => b"})]"[rng.below(3)],
            _ => b' ',
        };
        stream.push(byte);
    }
    let mut cuts: Vec<usize> = (0..tu_count.saturating_sub(1))
        .map(|_| rng.below(total + 1))
        .collect();
    cuts.sort_unstable();
    let mut tus = Vec::with_capacity(tu_count);
    let mut prev = 0usize;
    for cut in cuts.into_iter().chain([total]) {
        tus.push(stream[prev..cut].to_vec());
        prev = cut;
    }
    tus
}

fn wave_engines() -> Vec<(String, AdaptiveWaveEngine)> {
    let make = |device| {
        AdaptiveWaveEngine::new(WaveEngineConfig {
            device,
            gpu_min_grain: 1,
            ..WaveEngineConfig::default()
        })
    };
    let mut engines = Vec::new();
    if pure_sandbox() {
        eprintln!("[SKIP] Vulkan wave engines: GPUCC_PURE_SANDBOX is set (CPU fallback only)");
    } else {
        for (label, preference) in [
            ("NVIDIA GPU", WaveDevicePreference::NameContains("nvidia".to_string())),
            ("software Vulkan", WaveDevicePreference::Kind(DeviceKind::Cpu)),
        ] {
            let engine = make(preference);
            match engine.vulkan_device() {
                Some(probe) => engines.push((probe.device_name.clone(), engine)),
                None => eprintln!(
                    "[SKIP] {label}: {}",
                    engine.vulkan_unavailable_reason().unwrap_or("no reason")
                ),
            }
        }
    }
    engines.push(("CPU fallback".to_string(), make(WaveDevicePreference::ForceCpu)));
    engines
}

#[test]
fn code_only_delimiter_walks_and_empty_tu_storms_match_the_per_tu_cpu_reference() {
    let _vk_guard = lock_vk_test();
    let mut rng = SplitMix(0xD1C7_0000_BEEF_0002);
    let mut corpora: Vec<(String, Vec<Vec<u8>>)> = Vec::new();
    for (total, tu_count) in [(40_000, 3), (40_000, 37), (25_000, 900), (9_000, 6_000), (70_000, 11)] {
        corpora.push((
            format!("delimiter walk {total} B / {tu_count} TUs"),
            delimiter_walk_corpus(&mut rng, total, tu_count),
        ));
    }
    // One deep nest per lane whose peak sits in a different tile than its TU start and end, with
    // closers outnumbering openers inside most tiles (the signed `B` term goes far negative).
    let mut sawtooth = Vec::new();
    for tooth in 0..40usize {
        let lane = tooth % 3;
        sawtooth.extend(std::iter::repeat_n(b"{(["[lane], 700 + 37 * tooth));
        sawtooth.extend(std::iter::repeat_n(b"})]"[lane], 650 + 41 * tooth));
    }
    corpora.push(("sawtooth single TU".to_string(), vec![sawtooth.clone()]));
    corpora.push((
        "sawtooth behind 3000 empty TUs".to_string(),
        std::iter::repeat_n(Vec::new(), 3000)
            .chain([sawtooth.clone(), Vec::new(), sawtooth])
            .chain(std::iter::repeat_n(Vec::new(), 1500))
            .collect(),
    ));
    corpora.push(("5000 empty TUs".to_string(), vec![Vec::new(); 5000]));

    let engines = wave_engines();
    let mut checked = 0usize;
    for (name, corpus) in &corpora {
        let tus = as_slices(corpus);
        let want = per_tu_reference(&tus);
        let n_flat = tus.iter().map(|t| t.len()).sum::<usize>() + tus.len() - 1;
        for (engine_name, engine) in &engines {
            for options in MODES {
                // Twice: cold pools, then dirty reused slabs.
                for round in 0..2 {
                    let tag = format!("{engine_name} / {name} [{options:?}] round {round}");
                    let wave = engine
                        .fused_frontend_multi_tu_wave_with_options(&tus, options)
                        .unwrap_or_else(|e| panic!("{tag}: {e}"));
                    let want_backend = if engine.vulkan_device().is_some() && n_flat > 0 {
                        WaveBackend::Vulkan
                    } else {
                        WaveBackend::Cpu
                    };
                    assert_eq!(wave.report.backend, want_backend, "{tag}: silent fallback");
                    assert_wave_equals_reference(&tag, &tus, &wave, &want, options);
                    checked += 1;
                }
            }
        }
    }
    println!(
        "red-team delimiter walks: {checked} waves bit-exact across {} engine(s)",
        engines.len()
    );
}

// ============================================================================
// Concurrent mixed-mode waves on one engine
// ============================================================================

#[test]
fn concurrent_mixed_mode_waves_share_one_engine_without_cross_talk() {
    let _vk_guard = lock_vk_test();
    let engine = if pure_sandbox() {
        eprintln!("[SKIP] concurrent Vulkan waves: GPUCC_PURE_SANDBOX is set (CPU fallback only)");
        AdaptiveWaveEngine::new(WaveEngineConfig {
            device: WaveDevicePreference::ForceCpu,
            gpu_min_grain: 1,
            ..WaveEngineConfig::default()
        })
    } else {
        AdaptiveWaveEngine::new(WaveEngineConfig {
            gpu_min_grain: 1,
            ..WaveEngineConfig::default()
        })
    };
    let on_gpu = engine.vulkan_device().is_some();

    // Four corpora of very different size, so every submit resizes / reuses the shared scratch
    // arena another thread's wave just used in the other mode.
    let mut rng = SplitMix(0xC0C0_0000_0000_0003);
    let corpora: Vec<Vec<Vec<u8>>> = vec![
        delimiter_walk_corpus(&mut rng, 300_000, 19),
        delimiter_walk_corpus(&mut rng, 900, 4),
        (0..600).map(|_| random_body(&mut rng, 150, 3)).collect(),
        (0..40).map(|_| random_body(&mut rng, 5000, 3)).collect(),
    ];
    let references: Vec<TuReference> = corpora
        .iter()
        .map(|c| per_tu_reference(&as_slices(c)))
        .collect();

    let waves_done = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..corpora.len())
            .map(|t| {
                let (engine, corpora, references) = (&engine, &corpora, &references);
                scope.spawn(move || {
                    let mut done = 0usize;
                    for iter in 0..12 {
                        let c = (t + iter) % corpora.len();
                        let options = MODES[(t + iter / 2) % 2];
                        let tus = as_slices(&corpora[c]);
                        let tag = format!("thread {t} iter {iter} corpus {c} [{options:?}]");
                        let wave = engine
                            .fused_frontend_multi_tu_wave_with_options(&tus, options)
                            .unwrap_or_else(|e| panic!("{tag}: {e}"));
                        if on_gpu {
                            assert_eq!(wave.report.backend, WaveBackend::Vulkan, "{tag}");
                        }
                        assert_wave_equals_reference(&tag, &tus, &wave, &references[c], options);
                        done += 1;
                    }
                    done
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("wave thread panicked"))
            .sum::<usize>()
    });
    assert_eq!(waves_done, corpora.len() * 12);
    if on_gpu {
        let stats = engine.stats();
        assert_eq!(stats.vulkan_fallbacks, 0, "{:?}", stats.last_vulkan_error);
    }
    println!("red-team concurrency: {waves_done} interleaved mixed-mode waves bit-exact");
}

// ============================================================================
// SWAR raw-string prefilter vs the byte loop it replaced
// ============================================================================

/// The byte-at-a-time equivalent of `has_cpp20_raw_string_candidate`.
/// A NUL is not a d-char (the GPU also treats it as the end sentinel).
fn bytewise_raw_string_candidate(raw: &[u8]) -> bool {
    fn is_dchar(b: u8) -> bool {
        !matches!(
            b,
            0 | b' ' | b'(' | b')' | b'\\' | b'\t' | 0x0B | 0x0C | b'\n' | b'\r'
        )
    }
    fn has_open_prefix(raw: &[u8], quote: usize) -> bool {
        let mut lparen = quote + 1;
        while lparen < raw.len() && raw[lparen] != b'(' {
            if (lparen - (quote + 1)) >= 16 || !is_dchar(raw[lparen]) {
                return false;
            }
            lparen += 1;
        }
        lparen < raw.len()
    }
    (1..raw.len()).any(|i| {
        raw[i] == b'"' && (raw[i - 1] == b'R' || raw[i - 1] == b'\n') && has_open_prefix(raw, i)
    })
}

#[test]
fn swar_raw_string_prefilter_never_disagrees_with_the_bytewise_loop() {
    // Exhaustive placement: one `R"(` / `\n"(` / near-miss at every offset of buffers of every
    // length mod 32, padded with bytes that defeat sloppy zero-byte tricks (`"` ^ 0x80, 0x21,
    // 0x23, 0xFF, 0x00) and with bare quotes that are *not* candidates.
    const PADS: [u8; 8] = [b' ', 0xA2, 0x21, 0x23, 0xFF, 0x00, b'R', b'\n'];
    const NEEDLES: [&[u8]; 9] = [
        b"R\"d\0(",
        b"R\"(",
        b"\n\"(",
        b"R\"abc(",
        b"R\"0123456789abcdef(",
        b"R\"0123456789abcdefg(",
        b"R\" (",
        b"r\"(",
        b"R\"",
    ];
    let mut cases = 0usize;
    let mut positives = 0usize;
    for len in 0..=100usize {
        for (p, &pad) in PADS.iter().enumerate() {
            for needle in NEEDLES {
                for at in 0..=len {
                    let mut buf = vec![pad; len];
                    // A lone quote far from the needle must not mask or fake a hit.
                    if len > 40 {
                        buf[(at + 37) % len] = b'"';
                    }
                    let end = (at + needle.len()).min(len);
                    buf[at..end].copy_from_slice(&needle[..end - at]);
                    let want = bytewise_raw_string_candidate(&buf);
                    assert_eq!(
                        has_cpp20_raw_string_candidate(&buf),
                        want,
                        "len {len} pad #{p} needle {:?} at {at}: {:?}",
                        String::from_utf8_lossy(needle),
                        buf
                    );
                    cases += 1;
                    positives += usize::from(want);
                }
            }
        }
    }
    // Random soup, biased towards the bytes the prefilter keys on.
    let mut rng = SplitMix(0x5A4A_0000_0000_0004);
    for _ in 0..40_000 {
        let len = rng.below(140);
        let buf: Vec<u8> = (0..len)
            .map(|_| match rng.below(8) {
                0 => b'"',
                1 => b'R',
                2 => b'\n',
                3 => b'(',
                4 => 0xA2,
                _ => rng.next() as u8,
            })
            .collect();
        let want = bytewise_raw_string_candidate(&buf);
        assert_eq!(has_cpp20_raw_string_candidate(&buf), want, "{buf:?}");
        cases += 1;
        positives += usize::from(want);
    }
    assert!(positives > 10_000 && cases - positives > 10_000, "{positives} / {cases}");

    // Linear O(N) prefilter proof on 25,000 unclosed `// R"(\n` lines (~175 KiB):
    let unclosed_comments: Vec<u8> = b"// R\"(\n".repeat(25_000);
    let t0 = std::time::Instant::now();
    assert!(has_cpp20_raw_string_candidate(&unclosed_comments));
    assert!(extract_cpp20_raw_string_spans(&unclosed_comments).is_empty());
    let elapsed = t0.elapsed();
    assert!(
        elapsed.as_millis() < 250,
        "extract_cpp20_raw_string_spans took {elapsed:?} on 25k commented R\"( lines (must be O(N))"
    );
    println!("red-team SWAR prefilter: {cases} buffers agree ({positives} candidates), 25k-line O(N)={elapsed:?}");
}

// ============================================================================
// Lex+dyck contract on the CPU fallback (always runs)
// ============================================================================

#[test]
fn cpu_fallback_lex_dyck_wave_has_no_hash_index_and_identical_states_and_summaries() {
    let engine = AdaptiveWaveEngine::new(WaveEngineConfig {
        device: WaveDevicePreference::ForceCpu,
        ..WaveEngineConfig::default()
    });
    let mut rng = SplitMix(0xCF0B_0000_0000_0005);
    let mut corpus: Vec<Vec<u8>> = (0..300)
        .map(|i| random_body(&mut rng, [0, 1, 7, 90, 700][i % 5], 3))
        .collect();
    corpus.extend(delimiter_walk_corpus(&mut rng, 200_000, 9));
    for tus in [as_slices(&corpus), Vec::new(), vec![&b""[..]], vec![&b""[..]; 3]] {
        let want = per_tu_reference(&tus);
        for options in MODES {
            for round in 0..2 {
                let tag = format!("CPU fallback {} TUs [{options:?}] round {round}", tus.len());
                let wave = engine
                    .fused_frontend_multi_tu_wave_with_options(&tus, options)
                    .unwrap_or_else(|e| panic!("{tag}: {e}"));
                assert_eq!(wave.report.backend, WaveBackend::Cpu, "{tag}");
                assert_eq!(wave.report.queue_submits, 0, "{tag}");
                assert_wave_equals_reference(&tag, &tus, &wave, &want, options);
                assert!(!wave.hash_index().is_unified_buffer_backed(), "{tag}");
            }
        }
        let fast = engine.fused_lex_dyck_multi_tu_wave(&tus).expect("lex+dyck entry point");
        assert_wave_equals_reference("entry point", &tus, &fast, &want, FusedFrontendOptions::LEX_DYCK);
        assert!(!fast.has_hash_index());
        assert!(!fast.hash_index().has_prefixes());
        assert_eq!(fast.hash_index().tu_count(), tus.len());
    }
}

// ============================================================================
// Unaligned tail-word RMW, sub-word/sub-thread multi-TU boundaries, tile-edge
// splice/ud-suffix/raw-string straddles, and 85 KB vs 5-TU-per-window Dyck
// ============================================================================

/// Assemble an honest `FlatWave` from per-TU slices with a hostile non-zero sentinel stream.
fn flat_wave_from_tus(tus: &[&[u8]]) -> FlatWave {
    const SENTINELS: &[u8] = b"\"'\\\n\r{}()[]R/*_u\xFF";
    assert!(!tus.is_empty());
    let mut raw = Vec::new();
    let mut starts = Vec::with_capacity(tus.len() + 1);
    let mut spans = Vec::new();
    for (i, &tu) in tus.iter().enumerate() {
        starts.push(raw.len() as u32);
        for (open, close) in extract_cpp20_raw_string_spans(tu) {
            spans.push((raw.len() as u32 + open, raw.len() as u32 + close));
        }
        raw.extend_from_slice(tu);
        if i + 1 < tus.len() {
            raw.push(SENTINELS[i % SENTINELS.len()]);
        }
    }
    starts.push(raw.len() as u32);
    FlatWave { raw, starts, spans }
}

#[test]
fn unaligned_tail_words_subword_multi_tu_and_tile_boundary_straddles() {
    let _vk_guard = lock_vk_test();
    let Some((_inst, devices)) = open_devices("tail-word & sub-word multi-TU audit") else {
        return;
    };

    let mut waves: Vec<(String, FlatWave)> = Vec::new();

    // 1. Exact non-multiple-of-4 & tile-boundary flat lengths N = 1, 2, 3, 4, 5, 7, 8, 9, 15, 16,
    //    17, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096, 4097 ending with
    //    incomplete splice/quote/comment/raw-string prefixes while raw_buf[N..] holds `\n\r"...`.
    const EXACT_LENGTHS: &[usize] = &[
        1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049,
        4095, 4096, 4097,
    ];
    const TRAILING_TRAPS: &[&[u8]] = &[
        b"\\",
        b"\\\r",
        b"\"",
        b"'",
        b"/",
        b"/*",
        b"R",
        b"R\"",
        b"{([",
    ];
    for (li, &n) in EXACT_LENGTHS.iter().enumerate() {
        let trap = TRAILING_TRAPS[li % TRAILING_TRAPS.len()];
        let take_trap = trap.len().min(n);
        let prefix_len = n - take_trap;
        let mut body: Vec<u8> = b"int x={(1+[2])}; "
            .iter()
            .cycle()
            .take(prefix_len)
            .copied()
            .collect();
        body.extend_from_slice(&trap[..take_trap]);
        assert_eq!(body.len(), n);
        waves.push((
            format!("single-TU exact N={n} (N%4={})", n % 4),
            flat_wave_from_tus(&[body.as_slice()]),
        ));

        // Also reach exact flat length `n` via multiple tiny TUs whose boundaries land mid-word!
        // Since `n_flat = sum(tu.len() + 1) - 1`, partitioning `budget = n + 1` into `tu.len() + 1`
        // chunks hits `n_flat == n` identically for every `n >= 1`.
        if n >= 2 {
            let mut tus_owned: Vec<Vec<u8>> = Vec::new();
            let mut budget = n + 1;
            let atoms: &[&[u8]] = &[b"", b"{", b"}", b"(", b"", b"]", b"\\", b"\""];
            let mut a = li;
            while budget > 0 {
                let pick = atoms[a % atoms.len()];
                a += 1;
                if pick.len() + 1 <= budget {
                    budget -= pick.len() + 1;
                    tus_owned.push(pick.to_vec());
                } else {
                    tus_owned.push(vec![b'('; budget - 1]);
                    budget = 0;
                }
            }
            let refs = as_slices(&tus_owned);
            let fw = flat_wave_from_tus(&refs);
            assert_eq!(fw.n_flat(), n);
            waves.push((
                format!("multi-TU packed exact N={n} ({} TUs)", tus_owned.len()),
                fw,
            ));
        }
    }

    // 2. 5+ tiny TUs (0-byte and 1-byte TUs back-to-back) packed inside ONE 4-byte u32 word and
    //    ONE 8-byte thread window, swept across every byte offset 0..16 and across tile boundaries
    //    1024 (FULL) and 2048 (LEX_DYCK), paired with an 85,000-byte multi-tile TU!
    for lead in [0usize, 1, 2, 3, 5, 7, 1020, 1021, 1023, 2043, 2045, 2047] {
        let mut tus_owned: Vec<Vec<u8>> = Vec::new();
        if lead > 0 {
            tus_owned.push(b"{([x])};".iter().cycle().take(lead).copied().collect());
        }
        // 7 tiny TUs occupying <= 11 flat bytes (multiple boundaries inside one u32 / K-window):
        for tiny in [&b""[..], b"{", b"", b")", b"[", b"", b"}"] {
            tus_owned.push(tiny.to_vec());
        }
        let refs = as_slices(&tus_owned);
        waves.push((
            format!("sub-word 7-tiny-TU cluster at lead={lead}"),
            flat_wave_from_tus(&refs),
        ));
    }

    // 3. C++20 line splices (`\\\n`, `\\\r\n`), multi-tile chained splices + `ud-suffix`, and
    //    raw-string spans crossing tile edges `1023 -> 1024` and `2047 -> 2048` at every phase.
    for tile_edge in [1024usize, 2048] {
        for delta in 0..6usize {
            // 3a. Splice + ud-suffix crossing `tile_edge`: `"x"` before edge, chained splices across
            //     `tile_edge`, `_ud` after `tile_edge` followed by `R"(not_raw {)"` vs real raw!
            let quote_prefix = b"auto a = \"x\"";
            let pad_len = (tile_edge - delta).saturating_sub(quote_prefix.len() + 2);
            let mut tu_sp = vec![b' '; pad_len];
            tu_sp.extend_from_slice(quote_prefix);
            for s in 0..12 {
                tu_sp.extend_from_slice(if s % 2 == 0 { b"\\\n" } else { b"\\\r\n" });
            }
            tu_sp.extend_from_slice(b"R\"(not_a_raw_string {)\"; int ok = { ( [ 1 ] ) };");
            waves.push((
                format!("chained-splice ud-suffix straddling tile {tile_edge} delta={delta}"),
                flat_wave_from_tus(&[tu_sp.as_slice()]),
            ));

            // 3b. Active raw-string span opening just before `tile_edge` and closing in the next tile.
            let raw_open = b"auto r = R\"delim(";
            let pre_len = (tile_edge - delta).saturating_sub(raw_open.len());
            let mut tu_raw = vec![b' '; pre_len];
            tu_raw.extend_from_slice(raw_open);
            tu_raw.extend(std::iter::repeat_n(b'{', tile_edge + 19));
            tu_raw.extend_from_slice(b")delim\"; int after = {(1)};");
            waves.push((
                format!("raw-string span straddling tile {tile_edge} delta={delta}"),
                flat_wave_from_tus(&[tu_raw.as_slice()]),
            ));
        }
    }

    // 4. Single 85,000+-byte TU spanning >83 tiles (FULL) / >41 tiles (LEX_DYCK) combined in the
    //    SAME wave with 6 tiny TUs sharing one thread's K-byte window before AND after it!
    let mut mega_tu = Vec::with_capacity(86_000);
    mega_tu.extend_from_slice(b"}} ))) ]]]] ");
    while mega_tu.len() < 30_000 {
        mega_tu.extend_from_slice(b"/* hidden {{{ ((( [[[ */ const char* s = \")))]}\"; (1 + {2});\n");
    }
    mega_tu.extend(std::iter::repeat_n(b'{', 4_200));
    mega_tu.extend(std::iter::repeat_n(b'(', 3_100));
    mega_tu.extend(std::iter::repeat_n(b'[', 2_700));
    mega_tu.extend_from_slice(b"auto raw_mid = R\"m({{{ ((( [[[ }}} ))) ]]])m\";");
    mega_tu.extend(std::iter::repeat_n(b']', 2_700 - 3));
    mega_tu.extend(std::iter::repeat_n(b')', 3_100 - 5));
    mega_tu.extend(std::iter::repeat_n(b'}', 4_200 - 9));
    while mega_tu.len() < 85_003 {
        mega_tu.extend_from_slice(b"int tail_fn(int v) { return (v + [v]{ return 1; }()); }\n");
    }
    // Truncate to an unaligned odd length so total flat bytes is also N % 4 != 0!
    mega_tu.truncate(85_003);
    let combined_tus: Vec<&[u8]> = vec![
        b"{",
        b"",
        b")",
        b"[",
        b"",
        b"]",
        mega_tu.as_slice(),
        b"",
        b"(",
        b"}",
        b"",
        b"{}",
    ];
    waves.push((
        "85KB multi-tile TU sandwiched between 5+ tiny sub-window TUs".to_string(),
        flat_wave_from_tus(&combined_tus),
    ));

    // 5. Hand-crafted multi-splice, double/triple-backslash, lone-`\r`, cross-TU bleed pairs,
    //    150 dense raw strings, 16-vs-17-byte `d-char` delimiter, and lexical state-gating corpus.
    let mut dense_150 = Vec::new();
    for k in 0..150usize {
        dense_150.extend_from_slice(
            format!(
                "auto rs_{k} = R\"d{}(unmatched {{{{ (((( [[[[ \" )d_fake )d{}\";\n",
                k % 17,
                k % 17
            )
            .as_bytes(),
        );
    }
    dense_150.extend_from_slice(b"int after_150 = { ( [ 42 ] ) };\n");
    assert_eq!(extract_cpp20_raw_string_spans(&dense_150).len(), 150);

    let crafted_splice_and_raw_tus: Vec<&[u8]> = vec![
        b"const char* s = \"hello \\\n\\\r\n\\\n/* still in string { */\"; int ok = {1};",
        b"/\\\n\\\n\\\n/ hidden { ( [ \"unclosed\nint live_lcom = (1 + [2]);",
        b"/\\\n\\\r\n\\\n\\\r\n\\\n* hidden {{{ *\\\r\n\\\n\\\n\\\r\n\\\n/ int live_bcom = {1};",
        b"auto r1 = u8\\\n\\\r\nR\"xy({)xy\"; auto r2 = u\\\n8\\\r\n\\\nR\\\n\\\r\n\\\n\"ab(((({{{)ab\";",
        b"auto u1 = \"lit\"\\\n\\\r\n\\\n\\\r\n\\\nR\"(not raw {)\"; auto u2 = 'c'\\\n\\\nR\"(not raw [)\";",
        b"const char* esc_q = \"\\\\\n\" still_in_str { \"; int live1 = (1);",
        b"const char* closed_bs = \"\\\\\\\n\"; int live2 = {2};",
        b"auto real_raw_after_bs = \"hello\"\\\\\nR\"({{{)\";",
        b"const char* lone_cr = \"\\\r\"R\"({)\";",
        // Cross-TU boundary lookahead/lookbehind bleed pairs:
        b"const char* bleed_bs = \"unterminated_str \\",
        b"\nint must_be_live_code_1 = { ( [ 1 ] ) };",
        b"const char* bleed_cr = \"unterminated_crlf \\\r",
        b"\nint must_be_live_code_2 = { ( [ 2 ] ) };",
        b"const char* end_with_closed_str = \"closed\"",
        b"R\"({{{ ((( [[[)\";",
        b"char end_with_closed_chr = 'x'",
        b"R\"delim( }}} ))) ]]] )delim\";",
        b"int dummy; u8R",
        b"\"({{{)\";",
        b"int a = 10 /",
        b"/ {1};",
        // Raw-string boundary & d-char cases:
        b"R\"({([)\"",
        b"",
        b"",
        b"auto adj_ud = R\"a({([)a\"R\"b(])])b\";",
        b"auto adj_two = R\"a({([)a\" R\"b(])])b\"+R\"c({{{)c\";",
        b"auto near_miss = R\"xy( )xy_not_yet \" )x\" )xy_still_no )\" )xy\"; int ok = (1);",
        b"auto d16 = R\"0123456789abcdef({{{)0123456789abcdef\";",
        b"auto d17 = R\"0123456789abcdefg({{{)0123456789abcdefg\";",
        b"int gate = foo(bar(0)[1]{2}) + u(1) + u8(2) + L(3) + U(4) + R(5) + a[0xCAFE] + f(1'000ULL) + g(0x1p+3);",
        dense_150.as_slice(),
    ];
    waves.push((
        "crafted multi-splice, cross-TU bleed, 150-raw-string & d16/d17 corpus".to_string(),
        flat_wave_from_tus(&crafted_splice_and_raw_tus),
    ));

    let mut submits = 0usize;
    for (label, wave) in &waves {
        let want = model_wave(wave);
        assert_model_matches_cpu_lexer(label, wave, &want);
        for dev in &devices {
            for options in MODES {
                let tag = format!("{} / {label} [{options:?}]", dev.name);
                submit_and_compare(dev, &tag, wave, &want, options);
                submits += 1;
            }
        }
    }
    println!(
        "red-team tail-word & tile-straddle torture: {} waves, {submits} canary-guarded submits \
         bit-exact across {} device(s)",
        waves.len(),
        devices.len()
    );
}

// ============================================================================
// Dirty SlabPool mode-switching reuse, u32 domain overflow guards & 2D grid bounds
// ============================================================================

#[test]
fn dirty_slab_pool_mode_switching_domain_overflow_and_2d_grid_guards() {
    let _vk_guard = lock_vk_test();

    // 1. 2D grid dispatch overflow protection (`flat_wgid = wgid_y * stride_x + wgid_x` must never
    //    wrap `u32::MAX`, while keeping `(65_535, 2)` compatibility for normal 65,535 limits).
    assert_eq!(
        compute_dispatch_grid_2d(0, [65_535, 65_535, 65_535]).unwrap(),
        (0, 0)
    );
    assert_eq!(
        compute_dispatch_grid_2d(65_536, [65_535, 65_535, 65_535]).unwrap(),
        (65_535, 2)
    );
    let (gx, gy) =
        compute_dispatch_grid_2d(0x9000_0001, [0x9000_0000, 65_535, 65_535]).expect("tightened 2D");
    assert!(gx <= 0x9000_0000 && gy == 2);
    assert!(gx.checked_mul(gy).is_some_and(|prod| prod >= 0x9000_0001));
    assert!(
        compute_dispatch_grid_2d(u32::MAX, [u32::MAX - 1, 65_535, 65_535]).is_err(),
        "unrepresentable 2D product > u32::MAX must return Err instead of wrapping flat_wgid"
    );

    // 2. Dirty SlabPool reuse across FULL -> LEX_DYCK -> FULL transitions and large -> empty/1-byte
    //    waves on GPU, lavapipe, and CPU fallback.
    let dirty_large: Vec<Vec<u8>> = (0..64usize)
        .map(|i| {
            format!(
                "}}}} )) ]]] auto r_{i} = R\"d{i}({{{{ (((( [[[[)d{i}\"; {{{{{{ (((( [[[[[ /* {i} */\n"
            )
            .into_bytes()
        })
        .collect();
    let tiny_steps: &[(&str, FusedFrontendOptions, &[&[u8]])] = &[
        ("0 TUs [LEX_DYCK]", FusedFrontendOptions::LEX_DYCK, &[]),
        ("0 TUs [FULL]", FusedFrontendOptions::FULL, &[]),
        ("1 empty TU [LEX_DYCK]", FusedFrontendOptions::LEX_DYCK, &[b""]),
        ("1 empty TU [FULL]", FusedFrontendOptions::FULL, &[b""]),
        ("3 empty TUs [LEX_DYCK]", FusedFrontendOptions::LEX_DYCK, &[b"", b"", b""]),
        ("3 empty TUs [FULL]", FusedFrontendOptions::FULL, &[b"", b"", b""]),
        ("1-byte open [LEX_DYCK]", FusedFrontendOptions::LEX_DYCK, &[b"{"]),
        ("1-byte close [FULL]", FusedFrontendOptions::FULL, &[b"}"]),
        (
            "6 sub-word TUs [LEX_DYCK]",
            FusedFrontendOptions::LEX_DYCK,
            &[b"", b"{", b"", b"}", b"(", b""],
        ),
        (
            "6 sub-word TUs [FULL]",
            FusedFrontendOptions::FULL,
            &[b"", b"[", b"]", b"", b")", b"("],
        ),
    ];

    for (engine_name, engine) in &wave_engines() {
        let on_gpu = engine.vulkan_device().is_some();
        let dirty_refs = as_slices(&dirty_large);
        let dirty_want = per_tu_reference(&dirty_refs);

        // Warm & poison every pool in FULL mode (allocates raw, states, meta, sum, hash).
        let w_full = engine
            .fused_frontend_multi_tu_wave_with_options(&dirty_refs, FusedFrontendOptions::FULL)
            .unwrap();
        assert_wave_equals_reference(engine_name, &dirty_refs, &w_full, &dirty_want, FusedFrontendOptions::FULL);
        drop(w_full);

        // Alternate LEX_DYCK and FULL across empty, 1-byte, and sub-word waves reusing dirty slabs!
        for &(step_label, options, tus) in tiny_steps {
            let tag = format!("{engine_name} -> {step_label}");
            let want = per_tu_reference(tus);
            let n_flat = tus.iter().map(|t| t.len()).sum::<usize>() + tus.len().saturating_sub(1);
            let wave = engine
                .fused_frontend_multi_tu_wave_with_options(tus, options)
                .unwrap_or_else(|e| panic!("{tag}: {e}"));
            assert_eq!(wave.report.raw_string_spans, 0, "{tag}: stale raw-string span count");
            assert_wave_equals_reference(&tag, tus, &wave, &want, options);
            if on_gpu && n_flat > 0 {
                assert_eq!(wave.report.backend, WaveBackend::Vulkan, "{tag}");
                assert_eq!(wave.report.unified_buffer_allocations, 0, "{tag}");
                assert_eq!(
                    wave.report.unified_buffer_reuses,
                    if options.compute_hash_index { 5 } else { 4 },
                    "{tag}"
                );
            }
        }

        // Re-run the large 64-TU wave in LEX_DYCK then FULL on the same engine.
        for options in [FusedFrontendOptions::LEX_DYCK, FusedFrontendOptions::FULL] {
            let wave = engine
                .fused_frontend_multi_tu_wave_with_options(&dirty_refs, options)
                .unwrap();
            assert_wave_equals_reference(engine_name, &dirty_refs, &wave, &dirty_want, options);
            if on_gpu {
                assert_eq!(wave.report.unified_buffer_allocations, 0, "{engine_name} [{options:?}]");
            }
        }
    }

    // 3. Direct engine u32 domain & metadata boundary guards in both FULL and LEX_DYCK modes.
    if let Some((_inst, devices)) = open_devices("u32 domain overflow guards") {
        for dev in &devices {
            let e = &dev.engine;
            let raw = e.alloc_unified_buffer::<u8>(16).unwrap();
            let mut meta = e.alloc_unified_buffer::<u32>(16).unwrap();
            let mut states = e.alloc_unified_buffer::<u8>(16).unwrap();
            let mut sums = e.alloc_unified_buffer::<u32>(24).unwrap();
            let mut hashes = e.alloc_unified_buffer::<PolyHashEndo64>(16).unwrap();
            meta.as_mut_slice()[..4].copy_from_slice(&[0, 2, 3, 0]);

            for options in MODES {
                // Exceeding MAX_FUSED_FRONTEND_SOURCE_BYTES (`u32::MAX / 8`).
                let over = VulkanComputeEngine::MAX_FUSED_FRONTEND_SOURCE_BYTES + 1;
                assert!(
                    e.submit_fused_multi_tu_frontend_zero_copy_with_options(
                        &raw,
                        &meta,
                        &mut states,
                        &mut sums,
                        options.compute_hash_index.then_some(&mut hashes),
                        over,
                        1,
                        over,
                        options,
                    )
                    .is_err()
                );
                // `tu_count * 12` overflow.
                assert!(
                    e.submit_fused_multi_tu_frontend_zero_copy_with_options(
                        &raw,
                        &meta,
                        &mut states,
                        &mut sums,
                        options.compute_hash_index.then_some(&mut hashes),
                        1,
                        (u32::MAX / 12) + 1,
                        0,
                        options,
                    )
                    .is_err()
                );
                // `total_bytes + (tu_count - 1)` != `n_flat`.
                assert!(
                    e.submit_fused_multi_tu_frontend_zero_copy_with_options(
                        &raw,
                        &meta,
                        &mut states,
                        &mut sums,
                        options.compute_hash_index.then_some(&mut hashes),
                        4,
                        2,
                        2,
                        options,
                    )
                    .is_err()
                );
                // Out-of-bounds raw span in `meta_buf` (`r_close >= n_flat`).
                let mut bad_meta = e.alloc_unified_buffer::<u32>(8).unwrap();
                bad_meta.as_mut_slice()[..6].copy_from_slice(&[0, 2, 3, 1, 0, 99]);
                assert!(
                    e.submit_fused_multi_tu_frontend_zero_copy_with_options(
                        &raw,
                        &bad_meta,
                        &mut states,
                        &mut sums,
                        options.compute_hash_index.then_some(&mut hashes),
                        3,
                        2,
                        2,
                        options,
                    )
                    .is_err()
                );
            }
        }
    }
}

// ============================================================================
// SPIR-V 1.6 OpControlBarrier uniformity / memory-semantics audit + Khronos sync validation
// ============================================================================

/// Audit a SPIR-V 1.6 module for:
///   - `PhysicalStorageBuffer64` + `GLSL450` memory model and SPIR-V 1.6 version (`0x0001_0600`).
///   - Zero signed compare / arithmetic-shift opcodes.
///   - Explicit `Aligned` (`4`, `8`, or `16`) on every `PhysicalStorageBuffer` `OpLoad` / `OpStore`.
///   - Every `OpControlBarrier` executing in top-level uniform control flow of `main` (merge stack
///     depth `0`, never nested inside any `OpSelectionMerge` or `OpLoopMerge`) with
///     `(Execution = Workgroup, Memory = Workgroup, Semantics = AcquireRelease | WorkgroupMemory)`.
///   - Every `OpAtomicUMax` on `Workgroup` pointers using `Scope::Workgroup (2)` and every
///     `OpAtomicUMax` on `PhysicalStorageBuffer` pointers using `Scope::Device (1)`.
fn audit_spirv16_barriers_atomics_and_psb(label: &str, words: &[u32]) -> (usize, usize) {
    assert!(words.len() > 5, "{label}: truncated SPIR-V header");
    assert_eq!(words[0], 0x0723_0203, "{label}: magic");
    assert_eq!(words[1], 0x0001_0600, "{label}: must target SPIR-V 1.6");

    const OP_MEMORY_MODEL: u16 = 14;
    const OP_TYPE_INT: u16 = 21;
    const OP_TYPE_POINTER: u16 = 32;
    const OP_CONSTANT: u16 = 43;
    const OP_FUNCTION_END: u16 = 56;
    const OP_VARIABLE: u16 = 59;
    const OP_LOAD: u16 = 61;
    const OP_STORE: u16 = 62;
    const OP_ACCESS_CHAIN: u16 = 65;
    const OP_CONVERT_U_TO_PTR: u16 = 120;
    const OP_SGREATER_THAN: u16 = 173;
    const OP_SGREATER_THAN_EQUAL: u16 = 175;
    const OP_SLESS_THAN: u16 = 177;
    const OP_SLESS_THAN_EQUAL: u16 = 179;
    const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
    const OP_CONTROL_BARRIER: u16 = 224;
    const OP_ATOMIC_UMAX: u16 = 239;
    const OP_LOOP_MERGE: u16 = 246;
    const OP_SELECTION_MERGE: u16 = 247;
    const OP_LABEL: u16 = 248;

    const SC_WORKGROUP: u32 = 4;
    const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;
    const SCOPE_DEVICE: u32 = 1;
    const SCOPE_WORKGROUP: u32 = 2;
    const SEM_ACQ_REL_WORKGROUP: u32 = 0x0000_0008 | 0x0000_0100;
    const MEM_ACCESS_ALIGNED: u32 = 0x0000_0002;

    let mut u32_ty = None;
    let mut const_u32 = BTreeMap::<u32, u32>::new();
    let mut wg_ptr_types = BTreeSet::new();
    let mut psb_ptr_types = BTreeSet::new();
    let mut wg_ptr_ids = BTreeSet::new();
    let mut psb_ptr_ids = BTreeSet::new();
    let mut merge_stack: Vec<u32> = Vec::new();
    let mut saw_mem_model = false;
    let mut barriers = 0usize;
    let mut atomics = 0usize;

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
                saw_mem_model = true;
            }
            OP_TYPE_INT if ops[1] == 32 && ops[2] == 0 => {
                u32_ty = Some(ops[0]);
            }
            OP_CONSTANT if Some(ops[0]) == u32_ty && ops.len() == 3 => {
                const_u32.insert(ops[1], ops[2]);
            }
            OP_SHIFT_RIGHT_ARITHMETIC
            | OP_SLESS_THAN
            | OP_SGREATER_THAN
            | OP_SLESS_THAN_EQUAL
            | OP_SGREATER_THAN_EQUAL => {
                panic!("{label}: forbidden signed opcode {opcode}");
            }
            OP_TYPE_POINTER => {
                if ops[1] == SC_WORKGROUP {
                    wg_ptr_types.insert(ops[0]);
                } else if ops[1] == SC_PHYSICAL_STORAGE_BUFFER {
                    psb_ptr_types.insert(ops[0]);
                }
            }
            OP_VARIABLE | OP_CONVERT_U_TO_PTR | OP_ACCESS_CHAIN => {
                if wg_ptr_types.contains(&ops[0]) {
                    wg_ptr_ids.insert(ops[1]);
                } else if psb_ptr_types.contains(&ops[0]) {
                    psb_ptr_ids.insert(ops[1]);
                }
            }
            OP_LOAD if psb_ptr_ids.contains(&ops[2]) => {
                assert!(
                    ops.len() >= 5 && (ops[3] & MEM_ACCESS_ALIGNED) != 0,
                    "{label}: PSB OpLoad missing Aligned"
                );
                assert!(matches!(ops[4], 4 | 8 | 16), "{label}: PSB OpLoad align {}", ops[4]);
            }
            OP_STORE if psb_ptr_ids.contains(&ops[0]) => {
                assert!(
                    ops.len() >= 4 && (ops[2] & MEM_ACCESS_ALIGNED) != 0,
                    "{label}: PSB OpStore missing Aligned"
                );
                assert!(matches!(ops[3], 4 | 8 | 16), "{label}: PSB OpStore align {}", ops[3]);
            }
            OP_SELECTION_MERGE | OP_LOOP_MERGE => {
                merge_stack.push(ops[0]);
            }
            OP_LABEL => {
                if merge_stack.last().copied() == Some(ops[0]) {
                    merge_stack.pop();
                }
            }
            OP_FUNCTION_END => {
                assert!(
                    merge_stack.is_empty(),
                    "{label}: unclosed structured merge stack at function end: {merge_stack:?}"
                );
            }
            OP_CONTROL_BARRIER => {
                assert!(
                    merge_stack.is_empty(),
                    "{label}: non-uniform OpControlBarrier inside structured merge {merge_stack:?}"
                );
                assert_eq!(
                    const_u32.get(&ops[0]).copied(),
                    Some(SCOPE_WORKGROUP),
                    "{label}: OpControlBarrier execution scope must be Workgroup"
                );
                assert_eq!(
                    const_u32.get(&ops[1]).copied(),
                    Some(SCOPE_WORKGROUP),
                    "{label}: OpControlBarrier memory scope must be Workgroup"
                );
                assert_eq!(
                    const_u32.get(&ops[2]).copied(),
                    Some(SEM_ACQ_REL_WORKGROUP),
                    "{label}: OpControlBarrier semantics must be AcquireRelease | WorkgroupMemory"
                );
                barriers += 1;
            }
            OP_ATOMIC_UMAX => {
                let (ptr_id, scope_id) = (ops[2], ops[3]);
                let scope = const_u32.get(&scope_id).copied();
                if wg_ptr_ids.contains(&ptr_id) {
                    assert_eq!(
                        scope,
                        Some(SCOPE_WORKGROUP),
                        "{label}: Workgroup OpAtomicUMax must use Scope::Workgroup"
                    );
                } else if psb_ptr_ids.contains(&ptr_id) {
                    assert_eq!(
                        scope,
                        Some(SCOPE_DEVICE),
                        "{label}: PSB OpAtomicUMax must use Scope::Device"
                    );
                } else {
                    panic!("{label}: OpAtomicUMax on unknown pointer storage class {ptr_id}");
                }
                atomics += 1;
            }
            _ => {}
        }
        pc += wc;
    }
    assert!(saw_mem_model, "{label}: missing OpMemoryModel");
    (barriers, atomics)
}

#[test]
fn spirv16_barrier_uniformity_semantics_and_khronos_sync_validation() {
    let _vk_guard = lock_vk_test();
    let have_spirv_val = std::process::Command::new("spirv-val")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());

    for words_per_thread in [1u32, 2, 4] {
        for compute_hash_index in [false, true] {
            let cfg = FusedTileConfig::new(words_per_thread, compute_hash_index);
            for stage in FusedTileStage::ALL {
                let label = format!("FusedTileStage::{stage:?}({cfg:?})");
                let spv = emit_fused_tile_spirv(stage, cfg);
                let (barriers, atomics) = audit_spirv16_barriers_atomics_and_psb(&label, &spv);
                match stage {
                    FusedTileStage::TileReduce => assert_eq!((barriers, atomics), (16, 0), "{label}"),
                    FusedTileStage::TilePropagate => {
                        assert_eq!(barriers, 17, "{label}");
                        assert!(atomics >= 9, "{label}: expected wg + device atomics");
                    }
                    FusedTileStage::Finalize => assert_eq!((barriers, atomics), (0, 3), "{label}"),
                }
                if have_spirv_val {
                    validate_spirv_vulkan14(&spv)
                        .unwrap_or_else(|e| panic!("{label} failed spirv-val: {e}"));
                }
            }
        }
    }
    // Core sync validation cannot infer individual physical pointer accesses.
    // Check the actual barrier/atomic instructions in the resident parse chain,
    // including the recursive LexEndo16 and WordAdd scan pipelines below.
    for stage in ParseStage::ALL {
        let label = format!("ParseStage::{stage:?}");
        let spv = emit_parse_spirv(stage);
        let expected = match stage {
            ParseStage::Map => (0, 1),
            ParseStage::Count => (17, 0),
            ParseStage::Keys => (8, 0),
            _ => (0, 0),
        };
        assert_eq!(audit_spirv16_barriers_atomics_and_psb(&label, &spv), expected, "{label}");
    }
    for kind in MonoidKind::ALL {
        for stage in ScanKernelStage::ALL {
            let label = format!("{kind:?}::{stage:?}");
            let spv = emit_monoid_kernel_spirv(kind, stage);
            let expected = match stage {
                ScanKernelStage::ScanBlock => (17, 0),
                ScanKernelStage::ExtractSpine => (0, 0),
                ScanKernelStage::PropagateSpine => (1, 0),
            };
            assert_eq!(audit_spirv16_barriers_atomics_and_psb(&label, &spv), expected, "{label}");
            if have_spirv_val {
                validate_spirv_vulkan14(&spv)
                    .unwrap_or_else(|e| panic!("{label} failed spirv-val: {e}"));
            }
        }
    }

    if std::env::var_os(REDTEAM_VALIDATION_CHILD_ENV).is_some() {
        return;
    }
    if pure_sandbox() {
        eprintln!("[SKIP] Khronos sync validation child: GPUCC_PURE_SANDBOX is set");
        return;
    }
    if VulkanInstance::new().is_err() {
        eprintln!("[SKIP] Khronos sync validation child: no Vulkan 1.4 loader");
        return;
    }

    let exe = std::env::current_exe().expect("current_exe");
    let output = std::process::Command::new(exe)
        .args([
            "unaligned_tail_words_subword_multi_tu_and_tile_boundary_straddles",
            "dirty_slab_pool_mode_switching_domain_overflow_and_2d_grid_guards",
            "--exact",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(REDTEAM_VALIDATION_CHILD_ENV, "1")
        .env("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation")
        .env("VK_LAYER_VALIDATE_SYNC", "1")
        .env("VK_LAYER_REPORT_FLAGS", "info,warn,perf,error")
        .output()
        .expect("spawn Khronos sync validation child");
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
        "Khronos validation layer reported {} finding(s):\n{}\n--- full child output ---\n{text}",
        findings.len(),
        findings.join("\n")
    );
    assert!(
        output.status.success() && text.contains("test result: ok. 2 passed"),
        "Khronos sync validation child failed:\n{text}"
    );
    println!(
        "red-team Khronos validation (core + synchronization) active on {} Vulkan instance(s): \
         0 errors, 0 warnings, 0 SYNC-HAZARDs across tail-word RMW, sub-word multi-TU, and mode-switching slabs",
        text.matches("Current Validation Enabled").count()
    );
}
