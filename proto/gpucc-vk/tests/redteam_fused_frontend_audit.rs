//! Adversarial Red-Team Audit Suite for the Fused Single-Submit Zero-Copy Multi-TU Frontend
//! Pipeline (`FusedFrontendStage::{LexGenerate, BridgeStatesDyckHash, SummarizeDyck}`,
//! `VulkanComputeEngine::submit_fused_multi_tu_frontend_zero_copy`, and `AdaptiveWaveEngine`).
//!
//! Covers Traps 1, 2, 3, 4, and 6 across NVIDIA GB10, Mesa `lavapipe`, and multi-threaded CPU,
//! plus `spirv-val --target-env vulkan1.4` and `VK_LAYER_KHRONOS_validation` (`VK_LAYER_VALIDATE_SYNC=1`).

use gpucc_vk::VulkanComputeEngine;
use gpucc_vk::device::{DeviceKind, VulkanInstance};
use gpucc_vk::monoid::{
    Monoid, PolyHashEndo64, cpu_lex_cpp20_source_states, extract_cpp20_raw_string_spans,
    has_cpp20_raw_string_candidate, lex_state,
};
use gpucc_vk::spirv_emit::{
    FusedFrontendStage, MonoidKind, ScanKernelStage, emit_fused_frontend_spirv,
    emit_monoid_kernel_spirv, validate_spirv_vulkan14,
};
use gpucc_vk::wave_batch::{
    AdaptiveWaveEngine, FusedMultiTuFrontendWave, TuCodeDyckSummaries, TuDyckSummary, WaveBackend,
    WaveDevicePreference, WaveEngineConfig, cpu_code_only_dyck_summaries, rank_wave_devices,
};
use std::collections::BTreeSet;
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

/// Process-local lock serializing independent `VkInstance` lifecycles in this test binary.
static VK_TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_vk_test() -> MutexGuard<'static, ()> {
    VK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

const VALIDATION_CHILD_ENV: &str = "GPUCC_REDTEAM_FUSED_VALIDATION_CHILD";
const TRAP1_TEST: &str =
    "trap1_chained_splices_cross_tu_bleed_and_differential_fuzzer_gb10_lavapipe_cpu";
const TRAP2_TEST: &str =
    "trap2_raw_string_spans_empty_tus_dense_150_raw_strings_and_linear_prefilter";
const TRAP3_TEST: &str =
    "trap3_code_only_dyck_state_gating_80kb_multi_workgroup_peak_depth_and_overflow_bounds";
const TRAP4_TEST: &str = "trap4_slab_pool_stale_data_poisoning_and_zero_length_wave_reuse";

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
    if std::env::var_os("GPUCC_PURE_SANDBOX").is_none() {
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
    }
    engines.push((
        "CPU fallback (ForceCpu)".to_string(),
        engine_with(WaveDevicePreference::ForceCpu, 1),
    ));
    engines
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % (bound as u64)) as usize
    }
}

fn reference_hash_prefixes(tus: &[&[u8]]) -> Vec<PolyHashEndo64> {
    let mut prefixes = vec![PolyHashEndo64::IDENTITY];
    let mut acc = PolyHashEndo64::IDENTITY;
    for &tu in tus {
        for &b in tu {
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

fn verify_wave_against_standalone_cpu(
    label: &str,
    tus: &[&[u8]],
    wave: &FusedMultiTuFrontendWave,
) {
    assert_eq!(wave.tu_count(), tus.len(), "{label}: tu_count mismatch");
    for (i, &tu) in tus.iter().enumerate() {
        let ref_states = cpu_lex_cpp20_source_states(tu);
        let ref_dyck = cpu_code_only_dyck_summaries(tu, &ref_states);
        let got_states = wave
            .tu_states(i)
            .unwrap_or_else(|| panic!("{label}: missing tu_states({i})"));
        if got_states != ref_states.as_slice() {
            let first_diff = got_states
                .iter()
                .zip(&ref_states)
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            panic!(
                "{label}: Pass-1 lexical states diverged on TU #{i} (len={}) at byte {first_diff}: \
                 got={}, expected={}, tu_bytes={:?}",
                tu.len(),
                got_states.get(first_diff).copied().unwrap_or(255),
                ref_states.get(first_diff).copied().unwrap_or(255),
                String::from_utf8_lossy(tu)
            );
        }
        assert_eq!(
            wave.tu_end_state(i),
            Some(ref_states.last().copied().unwrap_or(lex_state::CODE)),
            "{label}: TU #{i} end state mismatch"
        );
        assert_eq!(
            wave.tu_dyck(i),
            Some(&ref_dyck),
            "{label}: Pass-2 code-only Dyck summary mismatch on TU #{i} ({:?})",
            String::from_utf8_lossy(tu)
        );
        assert_eq!(
            wave.hash_tu(i),
            Some(reference_span_hash(tu)),
            "{label}: whole-TU PolyHashEndo64 mismatch on TU #{i}"
        );
        assert_eq!(
            wave.hash_tu_span(i, 0, 0),
            Some(0),
            "{label}: empty span hash on TU #{i}"
        );
        if tu.len() >= 4 {
            let mid = tu.len() / 2;
            assert_eq!(
                wave.hash_tu_span(i, 1, mid),
                Some(reference_span_hash(&tu[1..mid])),
                "{label}: interior span hash mismatch on TU #{i}"
            );
        }
    }
    let ref_prefixes = reference_hash_prefixes(tus);
    assert_eq!(
        wave.hash_index().prefixes(),
        ref_prefixes.as_slice(),
        "{label}: PolyHashEndo64 prefix slab mismatch"
    );
}

// ============================================================================
// TRAP 1: Chained Multi-Line Splices (2, 3, 5, 12 splices), Cross-TU Boundary
//         Lookbehind/Lookahead Bleed, and 2,000-TU Differential Grammar Fuzzer
// ============================================================================

#[test]
fn trap1_chained_splices_cross_tu_bleed_and_differential_fuzzer_gb10_lavapipe_cpu() {
    let _vk_guard = lock_vk_test();
    let engines = parity_engines();

    // 1A. Hand-crafted multi-splice & cross-TU boundary bleed torture cases.
    let crafted_tus: Vec<&[u8]> = vec![
        // 3 consecutive mixed LF/CRLF splices inside string literal hiding comment & braces:
        b"const char* s = \"hello \\\n\\\r\n\\\n/* still in string { */\"; int ok = {1};",
        // 3 consecutive LF splices splitting `//` line comment:
        b"/\\\n\\\n\\\n/ hidden { ( [ \"unclosed\nint live_after_3_splice_lcom = (1 + [2]);",
        // 5 consecutive mixed LF/CRLF splices splitting `/*` and `*/`:
        b"/* comment *\\\n\\\n/ int live = {1};",
        b"/\\\n\\\r\n\\\n\\\r\n\\\n* hidden {{{ *\\\r\n\\\n\\\n\\\r\n\\\n/ int live_bcom = {1};",
        // Chained splices inside raw-string prefix `u8` and between `R` and `"`:
        b"auto r1 = u8\\\n\\\r\nR\"xy({)xy\"; auto r2 = u\\\n8\\\r\n\\\nR\\\n\\\r\n\\\n\"ab(((({{{)ab\";",
        // 2, 5, and 8 consecutive splices between closing quote and `ud-suffix` `R`:
        b"auto u1 = \"lit\"\\\n\\\nR\"(not raw {)\";",
        b"auto u2 = \"lit\"\\\n\\\r\n\\\n\\\r\n\\\nR\"(not raw {)\";",
        b"auto u3 = 'c'\\\n\\\r\n\\\n\\\n\\\r\n\\\n\\\n\\\r\nR\"(not raw [)\";",
        b"auto u4 = R\"raw({)raw\"\\\n\\\r\n\\\n\\\r\n\\\nR\"(not raw ( )\";",
        // Double vs triple backslashes before newline (`\\` + `\n` vs `\\\` + `\n`):
        b"const char* esc_q = \"\\\\\n\" still_in_str { \"; int live1 = (1);",
        b"const char* closed_bs = \"\\\\\\\n\"; int live2 = {2};",
        b"auto real_raw_after_bs = \"hello\"\\\\\nR\"({{{)\";",
        // Lone `\r` (not followed by `\n`) after backslash inside string + `R"({)"`:
        b"const char* lone_cr = \"\\\r\"R\"({)\";",
        // --- Cross-TU boundary lookahead/lookbehind bleed pairs ---
        // Pair 1: TU ends with lone `\`, next TU starts with `\n`!
        b"const char* bleed_bs = \"unterminated_str \\",
        b"\nint must_be_live_code_1 = { ( [ 1 ] ) };",
        // Pair 2: TU ends with `\\\r`, next TU starts with `\n`!
        b"const char* bleed_cr = \"unterminated_crlf \\\r",
        b"\nint must_be_live_code_2 = { ( [ 2 ] ) };",
        // Pair 3: TU ends with `"closed_quote"`, next TU starts immediately with `R"({{{)"`!
        // Byte 0 of next TU MUST NOT look back across the TU boundary and mistake `R` for a ud-suffix!
        b"const char* end_with_closed_str = \"closed\"",
        b"R\"({{{ ((( [[[)\";",
        // Pair 4: TU ends with `'x'`, next TU starts immediately with `R"({{{)"`!
        b"char end_with_closed_chr = 'x'",
        b"R\"delim( }}} ))) ]]] )delim\";",
        // Pair 5: TU ends with `u8R` (in state RAW_PREFIX_R), next TU starts with `"({{{)"`!
        b"int dummy; u8R",
        b"\"({{{)\";",
        // Pair 6: TU ends with `/`, next TU starts with `/ {1}` (division/operator, NOT `//` comment)!
        b"int a = 10 /",
        b"/ {1};",
        // Pair 7: TU ends with `\\\n` inside string/comment, next TU starts with `\n`, `/`, or `R"(`!
        b"const char* end_with_spliced_str = \"still open \\\n",
        b"/ int not_a_comment_div = (4 / 2);",
        b"\\\n\\\r\n\\\n\\\n\\\r\n",
        b"R\"({([)\";",
    ];

    // Confirm specific tricky semantics on the CPU reference first:
    // In Pair 3, `crafted_tus[18]` (`R"({{{ ((( [[[)";`) MUST be balanced because it IS a real raw string!
    let pair3_next_st = cpu_lex_cpp20_source_states(crafted_tus[18]);
    assert!(
        cpu_code_only_dyck_summaries(crafted_tus[18], &pair3_next_st).is_all_balanced(),
        "TU starting with R\"(...)\" after previous TU's closing quote must be a real raw string"
    );

    for (label, engine) in &engines {
        let wave = engine
            .fused_frontend_multi_tu_wave(&crafted_tus)
            .unwrap_or_else(|e| panic!("{label} Trap 1 crafted wave failed: {e}"));
        verify_wave_against_standalone_cpu(label, &crafted_tus, &wave);
    }

    // 1B. 2,000-TU Randomized Adversarial C++20 Grammar Fuzzer across 8 multi-TU waves!
    const ATOMS: &[&[u8]] = &[
        b"\\",
        b"\n",
        b"\r",
        b"\\\n",
        b"\\\r\n",
        b"\\\n\\\r\n\\\n",
        b"\"",
        b"'",
        b"R",
        b"u",
        b"8",
        b"u8",
        b"L",
        b"U",
        b"R\"(",
        b")\"",
        b"R\"xy(",
        b")xy\"",
        b"/",
        b"*",
        b"//",
        b"/*",
        b"*/",
        b"0",
        b"0x1p+3",
        b"1'000",
        b"0xCAFE",
        b"_id",
        b"$x",
        b"{",
        b"}",
        b"(",
        b")",
        b"[",
        b"]",
        b" ",
        b"\0",
        b"\xFF",
    ];

    let mut rng = Rng(0xAD7E_25A2_2026_0001);
    for batch in 0..8usize {
        let mut owned_tus = Vec::with_capacity(250);
        for _ in 0..250usize {
            let atom_count = rng.below(40);
            let mut tu = Vec::with_capacity(atom_count * 4);
            for _ in 0..atom_count {
                tu.extend_from_slice(ATOMS[rng.below(ATOMS.len())]);
            }
            owned_tus.push(tu);
        }
        let slices: Vec<&[u8]> = owned_tus.iter().map(Vec::as_slice).collect();
        for (label, engine) in &engines {
            let wave = engine
                .fused_frontend_multi_tu_wave(&slices)
                .unwrap_or_else(|e| panic!("{label} fuzz batch #{batch} failed: {e}"));
            verify_wave_against_standalone_cpu(
                &format!("{label} [fuzz batch #{batch}]"),
                &slices,
                &wave,
            );
        }
    }
}

// ============================================================================
// TRAP 2: C++20 Raw-String Spans, Adjacent Raw Strings, Empty TUs, 150+ Dense
//         Raw Strings in One TU, Near-Miss Closers, and O(N) Prefilter Proof
// ============================================================================

#[test]
fn trap2_raw_string_spans_empty_tus_dense_150_raw_strings_and_linear_prefilter() {
    let _vk_guard = lock_vk_test();
    let engines = parity_engines();

    // Case A: 0 raw strings across wave.
    let no_raw: Vec<&[u8]> = vec![
        b"int f(int a) { return (a + 1) * [a]{ return 2; }(); }",
        b"/* comment { */ const char* s = \"normal string [ (\";",
    ];
    for (label, engine) in &engines {
        let wave = engine.fused_frontend_multi_tu_wave(&no_raw).unwrap();
        assert_eq!(wave.report.raw_string_spans, 0, "{label}");
        verify_wave_against_standalone_cpu(label, &no_raw, &wave);
    }

    // Case B: 1 raw string at byte 0 of TU 0, plus raw strings in TU `k` immediately after multiple empty TUs!
    let mut dense_150 = Vec::new();
    for k in 0..150usize {
        dense_150.extend_from_slice(
            format!("auto rs_{k} = R\"d{}(unmatched {{{{ (((( [[[[ \" )d_fake )d{}\";\n", k % 17, k % 17)
                .as_bytes(),
        );
    }
    dense_150.extend_from_slice(b"int after_150 = { ( [ 42 ] ) };\n");
    assert_eq!(extract_cpp20_raw_string_spans(&dense_150).len(), 150);

    let raw_cases: Vec<&[u8]> = vec![
        // Raw string starting at exact byte 0 of TU 0 and ending at exact last byte of TU 0:
        b"R\"({([)\"",
        // Multiple consecutive empty TUs right before a raw-string TU:
        b"",
        b"",
        b"",
        b"auto after_empties = R\"({)\";",
        // Back-to-back raw strings WITHOUT space (`R` after first closing `"` is a ud-suffix!)
        // vs WITH space / operator (two distinct raw strings):
        b"auto adj_ud = R\"a({([)a\"R\"b(])])b\";",
        b"auto adj_two = R\"a({([)a\" R\"b(])])b\"+R\"c({{{)c\";",
        // Raw string containing `)` and `"` that almost match the closing delimiter:
        b"auto near_miss = R\"xy( )xy_not_yet \" )x\" )xy_still_no )\" )xy\"; int ok = (1);",
        // Max legal 16-byte d-char delimiter vs illegal 17-byte delimiter (falls back to normal string):
        b"auto d16 = R\"0123456789abcdef({{{)0123456789abcdef\";",
        b"auto d17 = R\"0123456789abcdefg({{{)0123456789abcdefg\";",
        // Fake raw strings inside block comment, line comment, after normal string, after char, after number:
        b"/* R\"({{{ */ // R\"([[[\n auto f1 = \"str\"R\"({)\"; auto f2 = 'c'R\"({)\"; int ok2 = {1};",
        // 150 raw strings inside a single TU:
        dense_150.as_slice(),
        b"",
        b"R\"end(final byte raw string {{{)end\"",
    ];

    for (label, engine) in &engines {
        let wave = engine
            .fused_frontend_multi_tu_wave(&raw_cases)
            .unwrap_or_else(|e| panic!("{label} Trap 2 wave failed: {e}"));
        assert!(wave.report.raw_string_spans >= 158, "{label}");
        verify_wave_against_standalone_cpu(label, &raw_cases, &wave);
        // Verify `d16` is balanced (raw string hid `{{{`), whereas `d17` fell back to normal string
        // `"0123456789abcdefg({{{)0123456789abcdefg"` which STILL hid `{{{` inside normal STR!
        assert!(wave.tu_dyck(8).unwrap().is_all_balanced(), "{label}");
        assert!(wave.tu_dyck(9).unwrap().is_all_balanced(), "{label}");
        assert!(wave.tu_dyck(11).unwrap().is_all_balanced(), "{label}: 150-raw-string TU");
    }

    // Case C: Linear O(N) prefilter proof on 25,000 unclosed `// R"(\n` lines (~175 KiB):
    let mut unclosed_comments = Vec::with_capacity(25_000 * 7);
    for _ in 0..25_000 {
        unclosed_comments.extend_from_slice(b"// R\"(\n");
    }
    let t0 = Instant::now();
    assert!(has_cpp20_raw_string_candidate(&unclosed_comments));
    let spans = extract_cpp20_raw_string_spans(&unclosed_comments);
    let elapsed = t0.elapsed();
    assert!(spans.is_empty());
    assert!(
        elapsed.as_millis() < 250,
        "extract_cpp20_raw_string_spans took {elapsed:?} on 25k commented R\"( lines (must be O(N))"
    );
}

// ============================================================================
// TRAP 3: Code-Only 3-Lane BicyclicDyck State Gating, 80,000-Byte Multi-WG TU
//         Peak Depth, Tile-Boundary TUs, and Direct Safe-API Overflow Guards
// ============================================================================

#[test]
fn trap3_code_only_dyck_state_gating_80kb_multi_workgroup_peak_depth_and_overflow_bounds() {
    let _vk_guard = lock_vk_test();
    let engines = parity_engines();

    // 3A. Every lexical transition immediately preceding `{`, `}`, `(`, `)`, `[`, `]`:
    let gating_tu: &[u8] = br#"
        int id_gate = foo(bar(0)[1]{2}) + u(1) + u8(2) + L(3) + U(4) + R(5);
        int num_gate = a[0xCAFE] + f(1'000ULL) + g(0x1p+3) + h(1e-2) + m[0b1'0];
        int op_gate = (a / b) + [x / 2] + (a/{1});
        int lit_gate = f('a') + f2('\'') + g("hello") + g2("\"") + h(R"x({([)x");
        int com_gate = /* block comment {{{ */{ 1 } + // line comment [[[
        { 2 };
        // Excluded fake delimiters: {{{ ((( [[[
        /\
/ Excluded spliced comment: }}} ))) ]]]
        /* Excluded block comment: *{ *( *[ }}} */
        const char* ex_s = "Excluded string: {{{ ((( [[[ \{ \(";
        char ex_c1 = '{'; char ex_c2 = ')'; char ex_c3 = '[';
        auto ex_r = R"delim(Excluded raw: {{{ ((( [[[ }}} ))) ]]])delim";
    "#;
    let gating_st = cpu_lex_cpp20_source_states(gating_tu);
    let gating_dyck = cpu_code_only_dyck_summaries(gating_tu, &gating_st);
    assert!(
        gating_dyck.is_all_balanced(),
        "all real delimiters in gating_tu are balanced: {gating_dyck:?}"
    );
    assert_eq!(gating_dyck.braces.max_depth, 1);
    assert_eq!(gating_dyck.parens.max_depth, 2);
    assert_eq!(gating_dyck.brackets.max_depth, 1);

    // 3B. Single 80,000-byte TU spanning >312 workgroups (256 threads/WG) with peak depth at
    // byte ~52,000, plus 30 mixed TUs of exact tile-boundary lengths (0, 1, 254, 255, 256, 257, 511, 512, 513).
    let mut big_80k = Vec::with_capacity(82_000);
    // Start with 3 unmatched `}`, 2 unmatched `)`, 4 unmatched `]`
    big_80k.extend_from_slice(b"}}} )) ]]]] ");
    // Pad with comments containing fake deep `{` up to byte ~45,000
    while big_80k.len() < 45_000 {
        big_80k.extend_from_slice(b"/* {{{{{{{{ (((((((( [[[[[[[[ */ int x = (1 + {2});\n");
    }
    // Climb across 25+ workgroups to peak depth at byte ~52,000:
    // braces peak = 3_500, parens peak = 2_400, brackets peak = 1_900!
    big_80k.extend(std::iter::repeat_n(b'{', 3_500));
    big_80k.extend(std::iter::repeat_n(b'(', 2_400));
    big_80k.extend(std::iter::repeat_n(b'[', 1_900));
    // Close most of them, leaving 5 unmatched `{`, 7 unmatched `(`, 2 unmatched `[` at EOF:
    big_80k.extend(std::iter::repeat_n(b']', 1_900 - 2));
    big_80k.extend(std::iter::repeat_n(b')', 2_400 - 7));
    big_80k.extend(std::iter::repeat_n(b'}', 3_500 - 5));
    while big_80k.len() < 80_000 {
        big_80k.extend_from_slice(b"// filler ))) }}}\nint tail = [0]{ return (1); }();\n");
    }

    let mut wave_owned: Vec<Vec<u8>> = vec![
        gating_tu.to_vec(),
        Vec::new(),
        b"{".to_vec(),
        b"}".to_vec(),
        b"(".to_vec(),
        b")".to_vec(),
        b"[".to_vec(),
        b"]".to_vec(),
        big_80k,
    ];
    for len in [
        0usize, 1, 2, 3, 4, 253, 254, 255, 256, 257, 258, 510, 511, 512, 513, 1023, 1024, 1025,
        0, 1, 256, 0,
    ] {
        let mut tu = Vec::with_capacity(len);
        for k in 0..len {
            tu.push(match k % 6 {
                0 => b'{',
                1 => b'(',
                2 => b'[',
                3 => b']',
                4 => b')',
                _ => b'}',
            });
        }
        wave_owned.push(tu);
    }

    let slices: Vec<&[u8]> = wave_owned.iter().map(Vec::as_slice).collect();
    for (label, engine) in &engines {
        let wave = engine
            .fused_frontend_multi_tu_wave(&slices)
            .unwrap_or_else(|e| panic!("{label} Trap 3 80KB wave failed: {e}"));
        verify_wave_against_standalone_cpu(label, &slices, &wave);
        assert_eq!(
            wave.tu_dyck(8),
            Some(&TuCodeDyckSummaries {
                braces: TuDyckSummary {
                    unmatched_closes: 3,
                    unmatched_opens: 5,
                    max_depth: 3_500,
                    is_balanced: false,
                },
                parens: TuDyckSummary {
                    unmatched_closes: 2,
                    unmatched_opens: 7,
                    max_depth: 2_400,
                    is_balanced: false,
                },
                brackets: TuDyckSummary {
                    unmatched_closes: 4,
                    unmatched_opens: 2,
                    max_depth: 1_900,
                    is_balanced: false,
                },
            }),
            "{label}: 80KB multi-workgroup peak depth mismatch"
        );
    }

    // 3C. Direct `VulkanComputeEngine::submit_fused_multi_tu_frontend_zero_copy` dirty-summaries
    //     auto-zeroing and u32 overflow / malformed metadata safety validation!
    if std::env::var_os("GPUCC_PURE_SANDBOX").is_none()
        && let Ok(inst) = VulkanInstance::new()
        && let Ok(probes) = inst.probe_devices()
    {
        for idx in rank_wave_devices(&probes) {
            let vk_engine = VulkanComputeEngine::new(&inst, &probes[idx]).unwrap();
            let mut raw_buf = vk_engine.alloc_unified_buffer::<u8>(16).unwrap();
            let mut meta_buf = vk_engine.alloc_unified_buffer::<u32>(16).unwrap();
            let mut states_out = vk_engine.alloc_unified_buffer::<u8>(16).unwrap();
            let mut summaries_out = vk_engine.alloc_unified_buffer::<u32>(36).unwrap();
            let mut hash_out = vk_engine.alloc_unified_buffer::<PolyHashEndo64>(16).unwrap();

            // TU 0 = "{}" (2 B), sentinel (1 B), TU 1 = "" (0 B) -> n_flat = 3, tu_count = 2, total_bytes = 2
            raw_buf.as_mut_slice()[..3].copy_from_slice(b"{}\0");
            meta_buf.as_mut_slice()[..4].copy_from_slice(&[0, 3, 3, 0]);
            // Pre-poison `summaries_out` with 0xDEAD_BEEF to verify automatic zeroing before OpAtomicUMax!
            summaries_out.as_mut_slice().fill(0xDEAD_BEEF);

            vk_engine
                .submit_fused_multi_tu_frontend_zero_copy(
                    &raw_buf,
                    &meta_buf,
                    &mut states_out,
                    &mut summaries_out,
                    &mut hash_out,
                    3,
                    2,
                    2,
                )
                .expect("valid direct zero-copy submit");
            // TU 0 braces: unmatched_closes=0, unmatched_opens=0, max_depth=1 (NOT 0xDEAD_BEEF!), base_opens=0
            assert_eq!(&summaries_out.as_slice()[0..4], &[0, 0, 1, 0]);
            // TU 0 parens & brackets: all 0
            assert_eq!(&summaries_out.as_slice()[4..12], &[0; 8]);
            // TU 1 (empty!): all 12 words MUST be 0 (NOT 0xDEAD_BEEF!)
            assert_eq!(&summaries_out.as_slice()[12..24], &[0; 12]);

            // Overflow & malformed metadata rejections on safe pub fn:
            // 1. total_bytes > u32::MAX / 8
            assert!(
                vk_engine
                    .submit_fused_multi_tu_frontend_zero_copy(
                        &raw_buf,
                        &meta_buf,
                        &mut states_out,
                        &mut summaries_out,
                        &mut hash_out,
                        VulkanComputeEngine::MAX_FUSED_FRONTEND_SOURCE_BYTES + 1,
                        1,
                        VulkanComputeEngine::MAX_FUSED_FRONTEND_SOURCE_BYTES + 1,
                    )
                    .is_err()
            );
            // 2. tu_count * 12 > u32::MAX
            assert!(
                vk_engine
                    .submit_fused_multi_tu_frontend_zero_copy(
                        &raw_buf,
                        &meta_buf,
                        &mut states_out,
                        &mut summaries_out,
                        &mut hash_out,
                        1,
                        (u32::MAX / 12) + 1,
                        0,
                    )
                    .is_err()
            );
            // 3. n_flat == 0 with tu_count == 2 or total_bytes == 1
            assert!(
                vk_engine
                    .submit_fused_multi_tu_frontend_zero_copy(
                        &raw_buf,
                        &meta_buf,
                        &mut states_out,
                        &mut summaries_out,
                        &mut hash_out,
                        0,
                        2,
                        0,
                    )
                    .is_err()
            );
            // 4. Mismatched n_flat != total_bytes + tu_count - 1
            assert!(
                vk_engine
                    .submit_fused_multi_tu_frontend_zero_copy(
                        &raw_buf,
                        &meta_buf,
                        &mut states_out,
                        &mut summaries_out,
                        &mut hash_out,
                        3,
                        2,
                        1,
                    )
                    .is_err()
            );
            // 5. Out-of-bounds raw span in meta_buf (`r_close >= n_flat`)
            meta_buf.as_mut_slice()[..6].copy_from_slice(&[0, 3, 3, 1, 0, 99]);
            assert!(
                vk_engine
                    .submit_fused_multi_tu_frontend_zero_copy(
                        &raw_buf,
                        &meta_buf,
                        &mut states_out,
                        &mut summaries_out,
                        &mut hash_out,
                        3,
                        2,
                        2,
                    )
                    .is_err()
            );
        }
    }
}

// ============================================================================
// TRAP 4: SlabPool Stale-Data Reuse Poisoning & Zero-Length Wave Edge Cases
// ============================================================================

#[test]
fn trap4_slab_pool_stale_data_poisoning_and_zero_length_wave_reuse() {
    let _vk_guard = lock_vk_test();
    let engines = parity_engines();

    // Build a dirty 64-TU wave with 64+ raw strings, deep nesting, and heavily unbalanced delimiters
    let dirty_owned: Vec<Vec<u8>> = (0..64usize)
        .map(|i| {
            format!(
                "}}}} )) ]]] auto r_{i} = R\"tag{i}({{{{ (((( [[[[)tag{i}\"; \
                 auto r2_{i} = R\"z({{)z\"; {{{{{{ (((( [[[[[\n"
            )
            .into_bytes()
        })
        .collect();
    let dirty_slices: Vec<&[u8]> = dirty_owned.iter().map(Vec::as_slice).collect();

    for (label, engine) in &engines {
        // Step 1: Populate & poison all pooled UnifiedBuffers (`raw`, `states`, `meta`, `sum`, `hash`)
        let dirty_wave = engine
            .fused_frontend_multi_tu_wave(&dirty_slices)
            .unwrap_or_else(|e| panic!("{label} dirty wave failed: {e}"));
        assert_eq!(dirty_wave.report.raw_string_spans, 128, "{label}");
        verify_wave_against_standalone_cpu(label, &dirty_slices, &dirty_wave);
        drop(dirty_wave);

        // Step 2: Immediately run tiny & empty waves on the SAME engine reusing those dirty slabs!
        let follow_ups: &[(&str, Vec<&[u8]>)] = &[
            ("0 TUs (&[])", vec![]),
            ("1 empty TU (&[b\"\"])", vec![b""]),
            ("3 empty TUs (&[b\"\", b\"\", b\"\"])", vec![b"", b"", b""]),
            (
                "tiny 0-raw-string wave (&[b\"{\", b\"\", b\"}\"])",
                vec![b"{", b"", b"}"],
            ),
            (
                "mixed empty + 1-byte wave",
                vec![b"", b"(", b"", b"", b"]", b""],
            ),
            ("0 TUs again after Vulkan reuse", vec![]),
            ("1 empty TU again", vec![b""]),
        ];

        for (case_name, tus) in follow_ups {
            let tag = format!("{label} -> {case_name}");
            let wave = engine
                .fused_frontend_multi_tu_wave(tus)
                .unwrap_or_else(|e| panic!("{tag} failed: {e}"));
            assert_eq!(wave.report.raw_string_spans, 0, "{tag}: stale raw_spans leaked");
            verify_wave_against_standalone_cpu(&tag, tus, &wave);

            // When n_flat > 0 on a Vulkan engine with gpu_min_grain=1, verify it actually ran on
            // Vulkan and reused 100% of its UnifiedBuffers from the dirty pool!
            let has_flat_elems = tus.len() > 1 || tus.iter().any(|t| !t.is_empty());
            if engine.vulkan_device().is_some() && has_flat_elems {
                assert_eq!(wave.report.backend, WaveBackend::Vulkan, "{tag}");
                assert_eq!(wave.report.queue_submits, 1, "{tag}");
                assert_eq!(wave.report.unified_buffer_allocations, 0, "{tag}");
                assert_eq!(wave.report.unified_buffer_reuses, 5, "{tag}");
            }
        }
    }
}

// ============================================================================
// TRAP 6: SPIR-V 1.6 Bytecode Undefined-Behavior / Alignment / Shift Audit
//         + Khronos Validation Layer (`VK_LAYER_VALIDATE_SYNC=1`) Verification
// ============================================================================

fn audit_spirv16_module_invariants(label: &str, words: &[u32]) {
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
                panic!("{label}: forbidden signed comparison/arithmetic-shift opcode {opcode} emitted");
            }
            OP_TYPE_POINTER => {
                let (res_id, storage_class) = (ops[0], ops[1]);
                if storage_class == SC_PHYSICAL_STORAGE_BUFFER {
                    psb_ptr_types.insert(res_id);
                }
            }
            OP_CONVERT_U_TO_PTR | OP_ACCESS_CHAIN => {
                let (res_ty, res_id) = (ops[0], ops[1]);
                if psb_ptr_types.contains(&res_ty) {
                    psb_ptr_ids.insert(res_id);
                }
            }
            OP_LOAD => {
                let ptr_id = ops[2];
                if psb_ptr_ids.contains(&ptr_id) {
                    assert!(
                        ops.len() >= 5 && (ops[3] & MEM_ACCESS_ALIGNED) != 0,
                        "{label}: PSB OpLoad missing Aligned mask: {ops:?}"
                    );
                    let align = ops[4];
                    assert!(
                        matches!(align, 4 | 8 | 16),
                        "{label}: unexpected PSB OpLoad alignment {align}"
                    );
                }
            }
            OP_STORE => {
                let ptr_id = ops[0];
                if psb_ptr_ids.contains(&ptr_id) {
                    assert!(
                        ops.len() >= 4 && (ops[2] & MEM_ACCESS_ALIGNED) != 0,
                        "{label}: PSB OpStore missing Aligned mask: {ops:?}"
                    );
                    let align = ops[3];
                    assert!(
                        matches!(align, 4 | 8 | 16),
                        "{label}: unexpected PSB OpStore alignment {align}"
                    );
                }
            }
            _ => {}
        }
        pc += wc;
    }
    assert!(saw_psb64_mem_model, "{label}: missing PhysicalStorageBuffer64 memory model");
}

#[test]
fn trap6_spirv16_structural_alignment_unsigned_shift_and_khronos_sync_validation() {
    let _vk_guard = lock_vk_test();

    let have_spirv_val = std::process::Command::new("spirv-val")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());

    for kind in MonoidKind::ALL {
        for stage in ScanKernelStage::ALL {
            let label = format!("{kind:?}::{stage:?}");
            let words = emit_monoid_kernel_spirv(kind, stage);
            audit_spirv16_module_invariants(&label, &words);
            if have_spirv_val {
                validate_spirv_vulkan14(&words)
                    .unwrap_or_else(|e| panic!("{label} failed spirv-val: {e}"));
            }
        }
    }
    for stage in FusedFrontendStage::ALL {
        let label = format!("FusedFrontendStage::{stage:?}");
        let words = emit_fused_frontend_spirv(stage);
        audit_spirv16_module_invariants(&label, &words);
        if have_spirv_val {
            validate_spirv_vulkan14(&words)
                .unwrap_or_else(|e| panic!("{label} failed spirv-val: {e}"));
        }
    }

    if std::env::var_os(VALIDATION_CHILD_ENV).is_some() {
        return;
    }
    if std::env::var_os("GPUCC_PURE_SANDBOX").is_some() {
        eprintln!("SKIP validation child: GPUCC_PURE_SANDBOX is set");
        return;
    }
    if VulkanInstance::new().is_err() {
        eprintln!("SKIP: no Vulkan 1.4 loader");
        return;
    }

    let exe = std::env::current_exe().expect("current_exe");
    let output = std::process::Command::new(exe)
        .args([
            TRAP1_TEST,
            TRAP2_TEST,
            TRAP3_TEST,
            TRAP4_TEST,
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
        "Khronos validation layer reported {} finding(s):\n{}\n--- full child output ---\n{text}",
        findings.len(),
        findings.join("\n")
    );
    assert!(
        output.status.success() && text.contains("test result: ok. 4 passed"),
        "validation child failed:\n{text}"
    );
}
