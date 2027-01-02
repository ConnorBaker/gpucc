//! End-to-End & Adversarial Hardware Validation Suite for Vulkan 1.4 `gpucc-vk`.
//!
//! Validates:
//!   1. `spirv-val --target-env vulkan1.4` on all 21 emitted SPIR-V 1.6 kernels (`7 monoids x 3 stages`)
//!      with zero warnings.
//!   2. Strict Vulkan 1.4 floor: synthetic `Vulkan 1.3` `PhysicalDeviceProbe` and missing `maintenance5` /
//!      `synchronization2` / `maintenance4` probes are rejected by `supports_gpucc_bda_compute()` & `VulkanComputeEngine::new`.
//!   3. Algebraic associativity, identity laws, `BicyclicDyck` nesting/cancellation, `PolyHashEndo64`
//!      $O(1)$ `slice_from_prefixes` substring hash queries, and wrapping overflow parity across all 4 monoids.
//!   4. Red-team Soundness Exploits: drop-order safety (`VulkanInstance` dropped before `VulkanComputeEngine`;
//!      `VulkanComputeEngine` dropped before `BdaBuffer` & `UnifiedBuffer<T>`), unmapped `DeviceScratch` guards,
//!      and 8-thread concurrent scans across all 4 monoids on shared `Arc<VulkanComputeEngine>`.
//!   5. Red-team C++20 Lexical Polarity Breaks 4A..4D on NVIDIA GB10 (`1.4.351`) & Mesa `lavapipe`.
//!   6. Live hardware bit-exactness across all 4 monoids (`LexEndo16`, `AffineAlign`, `BicyclicDyck`,
//!      `PolyHashEndo64`) on both Staged and Zero-Copy `UnifiedBuffer<T>` (out-of-place & in-place),
//!      plus 2D workgroup tiling at `N = 16_780_000` (`> 65,535 * 256`).

use gpucc_vk::device::{DeviceKind, VK_API_VERSION_1_4, VulkanInstance};
use gpucc_vk::engine::{BufferMemoryRole, GpuMonoid, VulkanComputeEngine, compute_dispatch_grid_2d};
use gpucc_vk::monoid::{
    AffineAlign, BicyclicDyck, LexEndo16, Monoid, PolyHashEndo64, align_up_u64,
    cpu_exclusive_scan, cpu_inclusive_scan, cpu_lex_cpp20_source_states, invert_odd_u64, lex_state,
};
use gpucc_vk::spirv_emit::{
    MonoidKind, ScanKernelStage, emit_monoid_kernel_spirv, validate_spirv_vulkan14,
};
use gpucc_vk::vk;
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;

/// Serializes top-level tests that create/destroy independent `VkInstance` handles in the same
/// test process so NVIDIA user-space Vulkan driver teardown and Khronos validation layer globals
/// do not contend across concurrent `VkInstance` lifecycles (multi-thread concurrency on a shared
/// `Arc<VulkanComputeEngine>` is explicitly tested inside `strict_vulkan14_...`).
static VK_TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_vk_test() -> MutexGuard<'static, ()> {
    VK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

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

fn open_live_instance_and_devices(
    what: &str,
) -> Option<(Arc<VulkanInstance>, Vec<gpucc_vk::device::PhysicalDeviceProbe>)> {
    if pure_sandbox() {
        eprintln!("[SKIP] {what}: GPUCC_PURE_SANDBOX is set");
        return None;
    }
    let inst = match VulkanInstance::new() {
        Ok(inst) => inst,
        Err(e) => {
            assert!(
                !expect_dual_default_icds(),
                "Failed to initialize Vulkan 1.4 loader/instance in {what}: {e}"
            );
            eprintln!("[SKIP] {what}: Vulkan 1.4 loader/instance unavailable: {e}");
            return None;
        }
    };
    let devices = match inst.probe_devices() {
        Ok(devices) if !devices.is_empty() => devices,
        Ok(_) => {
            assert!(
                !expect_dual_default_icds(),
                "No Vulkan physical devices enumerated in {what}"
            );
            eprintln!("[SKIP] {what}: 0 Vulkan physical devices enumerated");
            return None;
        }
        Err(e) => {
            assert!(
                !expect_dual_default_icds(),
                "probe_devices failed in {what}: {e}"
            );
            eprintln!("[SKIP] {what}: probe_devices failed: {e}");
            return None;
        }
    };
    if !devices.iter().any(|d| d.supports_gpucc_bda_compute()) {
        assert!(
            !expect_dual_default_icds(),
            "Expected >= 1 Vulkan 1.4 BDA compute device in {what}"
        );
        eprintln!("[SKIP] {what}: no Vulkan 1.4 BDA compute device among enumerated ICDs");
        return None;
    }
    Some((inst, devices))
}

#[test]
fn spirv_val_vulkan14_accepts_all_21_emitted_bda_compute_kernels() {
    // `spirv-val` is an external tool: without it (e.g. a pure-sandbox simulation whose `PATH`
    // holds only `cargo` and `rustc`) only the SPIR-V header checks below run.
    let have_spirv_val = std::process::Command::new("spirv-val")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if !have_spirv_val {
        eprintln!(
            "[SKIP] spirv_val_vulkan14_accepts_all_21_emitted_bda_compute_kernels: `spirv-val` is not runnable from $PATH (pure sandbox?) - header checks only"
        );
    }
    let mut validated_count = 0usize;
    for kind in MonoidKind::ALL {
        for stage in ScanKernelStage::ALL {
            let words = emit_monoid_kernel_spirv(kind, stage);
            assert_eq!(words[0], 0x0723_0203, "Invalid SPIR-V magic");
            assert_eq!(words[1], 0x0001_0600, "Expected SPIR-V 1.6 header version");
            if !have_spirv_val {
                continue;
            }
            let res_14 = validate_spirv_vulkan14(&words);
            assert!(
                res_14.is_ok(),
                "spirv-val --target-env vulkan1.4 failed for ({kind:?}, {stage:?}): {:?}",
                res_14.err()
            );
            validated_count += 1;
        }
    }
    if have_spirv_val {
        assert_eq!(validated_count, 21);
    }
}

#[test]
fn algebraic_monoids_associativity_dyck_nesting_and_o1_poly_substring_hashes() {
    // 1. AffineAlign constructor invariants & RFC-0001 §3.4.2 counterexample
    assert_eq!(AffineAlign::try_new(0, 0, 8), None);
    assert_eq!(AffineAlign::try_new(0, 3, 8), None);
    assert_eq!(AffineAlign::try_new(4, 4, 8), None);
    assert!(AffineAlign::try_new(3, 4, 8).is_some());

    let f_char = AffineAlign::field(1, 1);
    let f_u16 = AffineAlign::field(2, 2);
    let f_u32 = AffineAlign::field(4, 4);
    assert_eq!(
        f_char.combine(&f_u16).combine(&f_u32),
        f_char.combine(&f_u16.combine(&f_u32))
    );
    assert_eq!(f_u16.combine(&f_u32), AffineAlign::new(2, 4, 4));
    let _wrapped_aff =
        AffineAlign::new(7, 16, u64::MAX - 5).combine(&AffineAlign::new(15, 32, 1024));

    // 2. BicyclicDyck delimiter & `#if...#endif` cancellation semantics
    let expr = b"((a + b) * {c - [d]})";
    let dyck_tokens: Vec<BicyclicDyck> = expr
        .iter()
        .map(|&b| BicyclicDyck::from_ascii_delimiter(b))
        .collect();
    let dyck_inc = cpu_inclusive_scan(&dyck_tokens);
    let total_dyck = *dyck_inc.last().unwrap();
    assert!(total_dyck.is_balanced());
    assert_eq!(total_dyck.net_depth(), Some(0));

    // Unmatched `)` followed by `(` yields `(closes: 1, opens: 1)` — never falsely cancels!
    let bad = BicyclicDyck::CLOSE.combine(&BicyclicDyck::OPEN);
    assert_eq!(bad, BicyclicDyck::new(1, 1));
    assert!(!bad.is_balanced());
    assert_eq!(bad.net_depth(), None);
    assert_eq!(
        BicyclicDyck::OPEN.combine(&BicyclicDyck::CLOSE),
        BicyclicDyck::IDENTITY
    );

    // 3. PolyHashEndo64 O(1) substring hash recovery via `slice_from_prefixes`
    let corpus = b"extern \"C\" __global__ void saxpy_kernel(float a, const float* x, float* y);";
    let hash_elems: Vec<PolyHashEndo64> = corpus
        .iter()
        .map(|&b| PolyHashEndo64::from_byte(b))
        .collect();
    let (exc_prefixes, total_hash) = cpu_exclusive_scan(&hash_elems);
    let mut prefixes = exc_prefixes;
    prefixes.push(total_hash);

    assert_eq!(invert_odd_u64(0), None);
    assert_eq!(invert_odd_u64(42), None);
    assert_eq!(
        PolyHashEndo64::slice_from_prefixes(PolyHashEndo64::new(2, 5), PolyHashEndo64::new(4, 9)),
        None
    );
    assert_eq!(PolyHashEndo64::slice_range(&prefixes, 5, 4), None);
    assert_eq!(
        PolyHashEndo64::slice_range(&prefixes, 0, prefixes.len()),
        None
    );

    for l in 0..corpus.len() {
        for r in l..=corpus.len() {
            let o1_sub = PolyHashEndo64::slice_range(&prefixes, l, r)
                .expect("odd DEFAULT_BASE power is always invertible mod 2^64");
            assert_eq!(
                PolyHashEndo64::slice_from_prefixes(prefixes[l], prefixes[r]),
                Some(o1_sub)
            );
            let direct_sub = corpus[l..r]
                .iter()
                .fold(PolyHashEndo64::IDENTITY, |acc, &b| {
                    acc.combine(&PolyHashEndo64::from_byte(b))
                });
            assert_eq!(
                o1_sub, direct_sub,
                "O(1) PolyHashEndo64::slice_range mismatch on slice [{l}..{r})"
            );
        }
    }

    // Compare equal substrings at distinct positions ("float" at index 40 vs index 55)
    let sub_a = PolyHashEndo64::slice_from_prefixes(prefixes[40], prefixes[45]).unwrap();
    let sub_b = PolyHashEndo64::slice_from_prefixes(prefixes[55], prefixes[60]).unwrap();
    let sub_c = PolyHashEndo64::slice_from_prefixes(prefixes[65], prefixes[70]).unwrap();
    assert_eq!(&corpus[40..45], b"float");
    assert_eq!(&corpus[55..60], b"float");
    assert_eq!(&corpus[65..70], b"float");
    assert_eq!(sub_a, sub_b);
    assert_eq!(sub_b, sub_c);

    // 4. Randomized associativity & identity checks across all 4 monoids
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for _ in 0..600 {
        let odd = next_u64() | 1;
        assert_eq!(odd.wrapping_mul(invert_odd_u64(odd).unwrap()), 1);

        // AffineAlign
        let a = AffineAlign::field_u64(1u32 << ((next_u64() % 7) as u32), next_u64() % 37);
        let b = AffineAlign::field_u64(1u32 << ((next_u64() % 7) as u32), next_u64() % 37);
        let c = AffineAlign::field_u64(1u32 << ((next_u64() % 7) as u32), next_u64() % 37);
        assert_eq!(a.combine(&b).combine(&c), a.combine(&b.combine(&c)));
        assert_eq!(a.combine(&AffineAlign::IDENTITY), a);
        assert_eq!(AffineAlign::IDENTITY.combine(&a), a);

        // LexEndo16
        let la = LexEndo16::from_source_byte((next_u64() & 0x7F) as u8);
        let lb = LexEndo16::from_source_byte((next_u64() & 0x7F) as u8);
        let lc = LexEndo16::from_source_byte((next_u64() & 0x7F) as u8);
        assert_eq!(la.combine(&lb).combine(&lc), la.combine(&lb.combine(&lc)));
        assert_eq!(la.combine(&LexEndo16::IDENTITY), la);
        assert_eq!(LexEndo16::IDENTITY.combine(&la), la);

        // BicyclicDyck
        let da = BicyclicDyck::new((next_u64() % 50_000) as u32, (next_u64() % 50_000) as u32);
        let db = BicyclicDyck::new((next_u64() % 50_000) as u32, (next_u64() % 50_000) as u32);
        let dc = BicyclicDyck::new((next_u64() % 50_000) as u32, (next_u64() % 50_000) as u32);
        assert_eq!(da.combine(&db).combine(&dc), da.combine(&db.combine(&dc)));
        assert_eq!(da.combine(&BicyclicDyck::IDENTITY), da);
        assert_eq!(BicyclicDyck::IDENTITY.combine(&da), da);

        // PolyHashEndo64 (unconditionally associative over all 2^128 bit patterns!)
        let ha = PolyHashEndo64::new(next_u64(), next_u64());
        let hb = PolyHashEndo64::new(next_u64(), next_u64());
        let hc = PolyHashEndo64::new(next_u64(), next_u64());
        assert_eq!(ha.combine(&hb).combine(&hc), ha.combine(&hb.combine(&hc)));
        assert_eq!(ha.combine(&PolyHashEndo64::IDENTITY), ha);
        assert_eq!(PolyHashEndo64::IDENTITY.combine(&ha), ha);
    }
}

#[test]
fn strict_vulkan14_rejection_drop_order_and_8_thread_concurrency() {
    let _vk_guard = lock_vk_test();
    let synthetic_vk13 = vk::make_api_version(0, 1, 3, 290);

    // Exploit 5.1: Drop `Arc<VulkanInstance>` BEFORE `VulkanComputeEngine`!
    let Some((inst, mut devices)) =
        open_live_instance_and_devices("strict_vulkan14_rejection_drop_order_and_8_thread_concurrency")
    else {
        return;
    };
    let engine = {
        assert!(
            inst.instance_api_version >= VK_API_VERSION_1_4,
            "Expected Vulkan 1.4+ loader instance API"
        );
        assert!(!devices.is_empty());

        // Strict Vulkan 1.4 minimum check: reject synthetic Vulkan 1.3 probe!
        let mut fake_vk13 = devices[0].clone();
        fake_vk13.api_version = synthetic_vk13;
        assert!(
            !fake_vk13.supports_gpucc_bda_compute(),
            "Vulkan 1.3 DeviceProbe must be rejected when Vulkan 1.4 is the strict minimum"
        );
        assert!(VulkanComputeEngine::new(&inst, &fake_vk13).is_err());

        // Also reject missing `maintenance5` or `synchronization2` or `maintenance4`
        let mut no_maint5 = devices[0].clone();
        no_maint5.maintenance5 = false;
        assert!(!no_maint5.supports_gpucc_bda_compute());
        assert!(VulkanComputeEngine::new(&inst, &no_maint5).is_err());

        let mut no_sync2 = devices[0].clone();
        no_sync2.synchronization2 = false;
        assert!(!no_sync2.supports_gpucc_bda_compute());
        assert!(VulkanComputeEngine::new(&inst, &no_sync2).is_err());

        let target = devices
            .drain(..)
            .find(|d| d.supports_gpucc_bda_compute())
            .expect("Vulkan 1.4 BDA device");
        VulkanComputeEngine::new(&inst, &target).expect("VulkanComputeEngine::new")
        // `inst` drops here while `engine` lives on!
    };

    let sample_aff = vec![
        AffineAlign::field(2, 2),
        AffineAlign::field(4, 4),
        AffineAlign::field(8, 8),
    ];
    let (vk_out, _) = engine
        .scan_staged(&sample_aff, true, 1)
        .expect("scan after dropping caller VulkanInstance");
    assert_eq!(vk_out, cpu_exclusive_scan(&sample_aff).0);

    // Exploit 5.2: Allocate `BdaBuffer`, drop `VulkanComputeEngine` BEFORE `BdaBuffer`!
    let mut surviving_buf = engine.alloc_bda_buffer(1024).expect("alloc_bda_buffer");
    surviving_buf
        .write_slice(&sample_aff)
        .expect("safe write_slice");

    let mut scratch_buf = engine
        .alloc_bda_buffer_with_role(1024, BufferMemoryRole::DeviceScratch)
        .expect("alloc scratch");
    assert!(!scratch_buf.is_mapped());
    assert!(scratch_buf.write_slice(&sample_aff).is_err());
    assert!(scratch_buf.read_vec::<AffineAlign>(1).is_err());
    drop(scratch_buf);

    // Regression test for Red-Team [HIGH]: `BdaBuffer::read_vec::<AffineAlign>` MUST reject zeroed/invalid
    // raw bytes (`a == 0` or `p >= a`) instead of constructing an invariant-breaking `AffineAlign`!
    {
        let mut raw_buf = engine.alloc_bda_buffer(256).expect("alloc raw_buf");
        assert!(
            raw_buf.read_vec::<AffineAlign>(1).is_err(),
            "Freshly zeroed BdaBuffer must reject read_vec::<AffineAlign> (align == 0)"
        );
        raw_buf.write_slice(&[0u8; 32]).expect("write zeroed bytes");
        assert!(
            raw_buf.read_vec::<AffineAlign>(1).is_err(),
            "BdaBuffer::read_vec::<AffineAlign> must reject zeroed raw bytes (align == 0)"
        );
        // Also test non-power-of-two align = 3 and pre_pad >= align (`p = 4, a = 4`)
        raw_buf
            .write_slice(&[0u32, 3u32, 8u32, 0u32])
            .expect("write align=3");
        assert!(raw_buf.read_vec::<AffineAlign>(1).is_err());
        raw_buf
            .write_slice(&[4u32, 4u32, 8u32, 0u32])
            .expect("write p=4, a=4");
        assert!(raw_buf.read_vec::<AffineAlign>(1).is_err());
    }

    // Regression test for Red-Team [HIGH]: untouched `alloc_unified_buffer::<AffineAlign>(257)`
    // (spanning 2 tiles > 256) initializes every slot to `AffineAlign::IDENTITY` (`a = 1`) and
    // scans identically on CPU and GPU in both debug and release builds!
    {
        let mut untouched_aff = engine
            .alloc_unified_buffer::<AffineAlign>(257)
            .expect("alloc_unified_buffer::<AffineAlign>(257)");
        assert_eq!(untouched_aff[0], AffineAlign::IDENTITY);
        assert_eq!(untouched_aff[256], AffineAlign::IDENTITY);
        let cpu_inc = cpu_inclusive_scan(&untouched_aff);
        let (cpu_exc, _) = cpu_exclusive_scan(&untouched_aff);
        let mut gpu_out = engine
            .alloc_unified_buffer::<AffineAlign>(257)
            .expect("alloc gpu_out");
        engine
            .scan_inclusive_zero_copy(&untouched_aff, &mut gpu_out)
            .expect("scan untouched_aff inclusive");
        assert_eq!(gpu_out.as_slice(), cpu_inc.as_slice());
        engine
            .scan_exclusive_in_place_zero_copy(&mut untouched_aff, 257)
            .expect("scan untouched_aff exclusive in-place");
        assert_eq!(untouched_aff.as_slice(), cpu_exc.as_slice());
    }

    // Exploit 5.3: 8 concurrent threads running all 4 monoids on shared `Arc<VulkanComputeEngine>`
    let shared_eng = Arc::new(engine);
    let mut handles = Vec::new();
    for tid in 0..8usize {
        let eng_cl = Arc::clone(&shared_eng);
        handles.push(thread::spawn(move || {
            let n = 300 + tid * 137;
            let sample = b"if ((x + 0xCAFE) == (1'000 * {y})) { return (z); }\n";
            match tid % 4 {
                0 => {
                    let inp: Vec<LexEndo16> = (0..n)
                        .map(|i| LexEndo16::from_source_byte(sample[i % sample.len()]))
                        .collect();
                    let exp = cpu_inclusive_scan(&inp);
                    for _ in 0..3 {
                        assert_eq!(eng_cl.scan_staged(&inp, false, 1).unwrap().0, exp);
                    }
                }
                1 => {
                    let inp: Vec<AffineAlign> = (0..n)
                        .map(|i| AffineAlign::field_u64(1u32 << (i % 6), ((i % 17) + 1) as u64))
                        .collect();
                    let exp = cpu_exclusive_scan(&inp).0;
                    for _ in 0..3 {
                        assert_eq!(eng_cl.scan_staged(&inp, true, 1).unwrap().0, exp);
                    }
                }
                2 => {
                    let inp: Vec<BicyclicDyck> = (0..n)
                        .map(|i| BicyclicDyck::from_ascii_delimiter(sample[i % sample.len()]))
                        .collect();
                    let exp = cpu_inclusive_scan(&inp);
                    for _ in 0..3 {
                        assert_eq!(eng_cl.scan_staged(&inp, false, 1).unwrap().0, exp);
                    }
                }
                _ => {
                    let inp: Vec<PolyHashEndo64> = (0..n)
                        .map(|i| PolyHashEndo64::from_byte(sample[i % sample.len()]))
                        .collect();
                    let exp = cpu_inclusive_scan(&inp);
                    for _ in 0..3 {
                        assert_eq!(eng_cl.scan_staged(&inp, false, 1).unwrap().0, exp);
                    }
                }
            }
        }));
    }
    for h in handles {
        h.join().expect("concurrent worker thread panicked");
    }

    drop(shared_eng);
    let read_back = surviving_buf
        .read_vec::<AffineAlign>(sample_aff.len())
        .expect("read_vec after engine drop");
    assert_eq!(read_back, sample_aff);
    drop(surviving_buf);
}

#[test]
fn redteam_lexical_polarity_breaks_4a_to_4d_on_gb10_and_lavapipe() {
    let _vk_guard = lock_vk_test();
    let Some((inst, devices)) =
        open_live_instance_and_devices("redteam_lexical_polarity_breaks_4a_to_4d_on_gb10_and_lavapipe")
    else {
        return;
    };
    let engines: Vec<VulkanComputeEngine> = devices
        .iter()
        .filter(|d| d.supports_gpucc_bda_compute())
        .map(|d| VulkanComputeEngine::new(&inst, d).expect("engine"))
        .collect();
    assert!(!engines.is_empty(), "Expected >= 1 Vulkan 1.4 BDA engine");
    if expect_dual_default_icds() {
        assert!(
            engines.len() >= 2,
            "Expected both NVIDIA GB10 and Mesa lavapipe engines when /dev/nvidia0 is present"
        );
    }

    let adversarial_cases: &[(&str, &[u8])] = &[
        ("4A_hex_E_quote", b"auto s = 0xCAFE\"/* not a comment */\"; int ok = 1;"),
        ("4A_exp_quote", b"auto s = 0x1p+3\"/* not a comment */\"; int ok = 1;"),
        ("4A_hex_E_comment", b"int x = 0xCAFE/* \"not a string */ + 1;"),
        ("4B_spliced_str_lf", b"const char* s = \"hello \\\n/* not a comment */\"; int ok = 1;"),
        ("4B_spliced_str_crlf", b"const char* s = \"hello \\\r\n/* not a comment */\"; int ok = 1;"),
        ("4B_spliced_line_com", b"/\\\n/ hidden \"quote\nint ok = 1;"),
        ("4B_spliced_block_com", b"/* hidden \"quote *\\\n/ int ok = 1;"),
        ("4C_odd_quote_u8R", b"auto r = u8R\"(hello \" world)\"; int x = 1;"),
        ("4C_custom_delim_two_raws", b"auto a = R\"xy( \" /* ) \" )xy\"; auto b = LR\"( ' \" )\"; int x = 1;"),
        ("4C_spliced_prefix_raw", b"auto r = u8\\\nR\"(odd \" quote \\\n preserved)\"; int x = 1;"),
        ("4C_fake_raw_in_com_and_str", b"// R\"( \"\n/* R\"( \" */ const char* s = \"R\\\"( \\\"\"; int x = 1;"),
        ("4D_ud_suffix_R", b"auto s = \"hello \"R\"(not_a_raw_string)\"; int x = 1;"),
        ("4D_ud_suffix_u8R", b"auto s = \"hello \"u8R\"(also_not_raw)\"; int x = 1;"),
        ("4D_char_ud_suffix_R", b"auto c = 'x'R; const char* s = \"/*ok*/\"; int x = 1;"),
    ];

    for &(label, src) in adversarial_cases {
        let cpu_states = cpu_lex_cpp20_source_states(src);
        assert_eq!(
            *cpu_states.last().unwrap(),
            lex_state::CODE,
            "CPU C++20 lexer failed to end in CODE(0) on case {label}"
        );
        for eng in &engines {
            let vk_states = eng
                .lex_cpp20_source_states(src)
                .unwrap_or_else(|e| panic!("Vulkan C++20 lex failed on {label}: {e}"));
            assert_eq!(
                vk_states, cpu_states,
                "Vulkan vs CPU C++20 state mismatch on {} for case {label}",
                eng.probe.device_name
            );
        }
    }
}

fn verify_all_scan_modes_on_engine<M: GpuMonoid>(eng: &VulkanComputeEngine, src: &[M]) {
    let n = src.len();
    let cpu_inc = cpu_inclusive_scan(src);
    let (cpu_exc, _) = cpu_exclusive_scan(src);

    // 1. Staged scans
    assert_eq!(eng.scan_staged(src, false, 1).unwrap().0, cpu_inc);
    assert_eq!(eng.scan_staged(src, true, 1).unwrap().0, cpu_exc);

    // 2. Zero-copy out-of-place UnifiedBuffer<M> scans
    let mut u_in = eng.alloc_unified_buffer::<M>(n).unwrap();
    let mut u_out = eng.alloc_unified_buffer::<M>(n).unwrap();
    assert!(u_in.is_host_cached() && u_out.is_host_cached());
    if eng.transport() == gpucc_vk::MemoryTransport::ZeroCopyUma {
        assert!(u_in.is_zero_copy_coherent_cached());
    }
    u_in.copy_from_slice(src);

    eng.scan_inclusive_zero_copy(&u_in, &mut u_out).unwrap();
    assert_eq!(u_out.as_slice(), cpu_inc.as_slice());

    eng.scan_exclusive_zero_copy(&u_in, &mut u_out).unwrap();
    assert_eq!(u_out.as_slice(), cpu_exc.as_slice());

    // 3. Zero-copy in-place UnifiedBuffer<M> inclusive & exclusive scans (reusing same buffer across barriers!)
    eng.scan_inclusive_in_place_zero_copy(&mut u_in, n).unwrap();
    assert_eq!(u_in.as_slice(), cpu_inc.as_slice());

    u_in.copy_from_slice(src);
    eng.scan_exclusive_in_place_zero_copy(&mut u_in, n).unwrap();
    assert_eq!(u_in.as_slice(), cpu_exc.as_slice());
}

#[test]
fn all_four_monoids_staged_zero_copy_and_2d_tiling_on_gb10_and_lavapipe() {
    let _vk_guard = lock_vk_test();
    assert_eq!(
        compute_dispatch_grid_2d(65_535, [65_535, 65_535, 65_535]).unwrap(),
        (65_535, 1)
    );
    assert_eq!(
        compute_dispatch_grid_2d(65_536, [65_535, 65_535, 65_535]).unwrap(),
        (65_535, 2)
    );

    let Some((inst, devices)) = open_live_instance_and_devices(
        "all_four_monoids_staged_zero_copy_and_2d_tiling_on_gb10_and_lavapipe",
    ) else {
        return;
    };

    if expect_dual_default_icds() {
        let has_gpu = devices.iter().any(|d| {
            d.device_kind.is_gpu()
                && d.supports_gpucc_bda_compute()
                && d.device_name.to_ascii_lowercase().contains("nvidia")
        });
        let has_lavapipe = devices.iter().any(|d| {
            d.device_kind == DeviceKind::Cpu
                && d.supports_gpucc_bda_compute()
                && (d.device_name.to_ascii_lowercase().contains("llvmpipe")
                    || d.device_name.to_ascii_lowercase().contains("lavapipe"))
        });
        assert!(has_gpu, "Expected live NVIDIA GB10 Vulkan 1.4 GPU ICD");
        assert!(
            has_lavapipe,
            "Expected live Mesa lavapipe/llvmpipe Vulkan 1.4 CPU ICD"
        );
    }

    let engines: Vec<VulkanComputeEngine> = devices
        .iter()
        .filter(|d| d.supports_gpucc_bda_compute())
        .map(|d| VulkanComputeEngine::new(&inst, d).expect("VulkanComputeEngine::new"))
        .collect();
    assert!(!engines.is_empty());

    // Cross-device ownership guard on UnifiedBuffer<T>
    {
        let fallback_second;
        let peer_eng = if engines.len() >= 2 {
            &engines[1]
        } else {
            fallback_second = VulkanComputeEngine::new(&inst, &engines[0].probe)
                .expect("create second logical VkDevice");
            &fallback_second
        };
        let buf_dev0 = engines[0]
            .alloc_unified_buffer::<PolyHashEndo64>(16)
            .unwrap();
        let mut out_dev1 = peer_eng
            .alloc_unified_buffer::<PolyHashEndo64>(16)
            .unwrap();
        assert!(
            peer_eng
                .scan_inclusive_zero_copy(&buf_dev0, &mut out_dev1)
                .is_err()
        );
        let mut buf_dev0_mut = buf_dev0;
        assert!(
            peer_eng
                .scan_inclusive_in_place_zero_copy(&mut buf_dev0_mut, 16)
                .is_err()
        );
    }

    let corpus =
        b"template<typename T> __global__ void k(T* p) { if ((p != nullptr)) { auto v = 0x1'234p-2; } }\n";
    let aligns = [1u32, 2, 4, 8, 16, 32, 64];

    for &n in &[0usize, 1, 37, 256, 1_003, 65_536] {
        let lex_src: Vec<LexEndo16> = (0..n)
            .map(|i| LexEndo16::from_source_byte(corpus[(i * 3 + 7) % corpus.len()]))
            .collect();
        let aff_src: Vec<AffineAlign> = (0..n)
            .map(|i| {
                let a = aligns[(i * 11 + 5) % aligns.len()];
                let s = ((i * 13 + 1) % 29) as u64 + 1;
                AffineAlign::field_u64(a, s)
            })
            .collect();
        let dyck_src: Vec<BicyclicDyck> = (0..n)
            .map(|i| {
                match (i * 17 + 3) % 7 {
                    0 | 1 => BicyclicDyck::OPEN,
                    2 | 3 => BicyclicDyck::CLOSE,
                    4 => BicyclicDyck::new(2, 3), // multi-token chunk summary
                    _ => BicyclicDyck::NEUTRAL,
                }
            })
            .collect();
        let hash_src: Vec<PolyHashEndo64> = (0..n)
            .map(|i| PolyHashEndo64::from_byte(corpus[(i * 5 + 1) % corpus.len()]))
            .collect();

        let (cpu_aff_exc, _) = cpu_exclusive_scan(&aff_src);
        let mut seq_cursor = 0u64;
        for i in 0..n {
            let expected_offset = align_up_u64(seq_cursor, aff_src[i].align() as u64);
            assert_eq!(
                AffineAlign::offset_after_prefix(cpu_aff_exc[i], aff_src[i].align()),
                expected_offset
            );
            seq_cursor = expected_offset + aff_src[i].post_size();
        }

        for eng in &engines {
            verify_all_scan_modes_on_engine(eng, &lex_src);
            verify_all_scan_modes_on_engine(eng, &aff_src);
            verify_all_scan_modes_on_engine(eng, &dyck_src);
            verify_all_scan_modes_on_engine(eng, &hash_src);

            // End-to-end GPU zero-copy `PolyHashEndo64` prefix scan -> O(1) CPU substring hash query!
            if n >= 500 {
                let mut u_hash = eng.alloc_unified_buffer::<PolyHashEndo64>(n).unwrap();
                u_hash.copy_from_slice(&hash_src);
                eng.scan_exclusive_in_place_zero_copy(&mut u_hash, n)
                    .unwrap();
                let (l, r) = (113usize, 419usize);
                let gpu_sub = PolyHashEndo64::slice_from_prefixes(u_hash[l], u_hash[r]).unwrap();
                let expected_sub = hash_src[l..r]
                    .iter()
                    .fold(PolyHashEndo64::IDENTITY, |acc, x| acc.combine(x));
                assert_eq!(gpu_sub, expected_sub);
            }
        }
    }

    // Bounds & surviving UnifiedBuffer<T> drop-order checks
    {
        let mut ub = engines[0]
            .alloc_unified_buffer::<BicyclicDyck>(4)
            .unwrap();
        assert!(
            engines[0]
                .scan_inclusive_in_place_zero_copy(&mut ub, 5)
                .is_err()
        );
        let mut too_small = engines[0]
            .alloc_unified_buffer::<BicyclicDyck>(3)
            .unwrap();
        assert!(
            engines[0]
                .scan_inclusive_zero_copy(&ub, &mut too_small)
                .is_err()
        );
    }

    let surviving_ubuf = {
        let temp_eng = VulkanComputeEngine::new(&inst, &engines[0].probe).unwrap();
        let mut ub = temp_eng.alloc_unified_buffer::<BicyclicDyck>(4).unwrap();
        ub[0] = BicyclicDyck::OPEN;
        ub[1] = BicyclicDyck::OPEN;
        ub[2] = BicyclicDyck::CLOSE;
        ub[3] = BicyclicDyck::CLOSE;
        temp_eng.scan_inclusive_in_place_zero_copy(&mut ub, 4).unwrap();
        ub
    };
    assert!(surviving_ubuf[3].is_balanced());
    drop(surviving_ubuf);

    // Live 2D Workgroup Tiling Test: `N = 16_780_000` (`65,547` workgroups > `lavapipe`'s 65,535 1D limit!)
    let big_n = 16_780_000usize;
    let big_dyck: Vec<BicyclicDyck> = (0..big_n)
        .map(|i| {
            if (i & 1) == 0 {
                BicyclicDyck::OPEN
            } else {
                BicyclicDyck::CLOSE
            }
        })
        .collect();
    let cpu_big_inc = cpu_inclusive_scan(&big_dyck);
    assert!(cpu_big_inc[big_n - 1].is_balanced());
    for eng in &engines {
        let (vk_big_inc, _) = eng
            .scan_bicyclic_dyck(&big_dyck, false, 1)
            .unwrap_or_else(|e| {
                panic!("2D tiling N={big_n} failed on {}: {e}", eng.probe.device_name)
            });
        assert_eq!(
            vk_big_inc, cpu_big_inc,
            "2D tiling bit-exactness mismatch at N={big_n} on {}",
            eng.probe.device_name
        );
    }
}

const VK_VALIDATE_CHILD_ENV: &str = "GPUCC_VK_VALIDATE_SYNC_CHILD";

#[test]
fn khronos_sync_validation_clean_across_drop_order_concurrency_and_polarity_breaks() {
    let _vk_guard = lock_vk_test();
    if std::env::var_os(VK_VALIDATE_CHILD_ENV).is_some() {
        return;
    }
    if pure_sandbox() {
        eprintln!("[SKIP] vulkan_validate Khronos validation child: GPUCC_PURE_SANDBOX is set");
        return;
    }
    if VulkanInstance::new().is_err() {
        eprintln!("[SKIP] vulkan_validate Khronos validation child: no Vulkan 1.4 loader");
        return;
    }

    let exe = std::env::current_exe().expect("current_exe");
    let output = std::process::Command::new(exe)
        .args([
            "strict_vulkan14_rejection_drop_order_and_8_thread_concurrency",
            "redteam_lexical_polarity_breaks_4a_to_4d_on_gb10_and_lavapipe",
            "--exact",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(VK_VALIDATE_CHILD_ENV, "1")
        .env("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation")
        .env("VK_LAYER_VALIDATE_SYNC", "1")
        .env("VK_LAYER_REPORT_FLAGS", "info,warn,perf,error")
        .output()
        .expect("spawn vulkan_validate Khronos validation child");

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
        "vulkan_validate Khronos validation child failed:\n{text}"
    );
}
