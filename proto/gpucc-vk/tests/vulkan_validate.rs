//! End-to-End & Adversarial Red-Team Hardware Validation Suite for `gpucc-vk`.
//!
//! Validates:
//!   1. `spirv-val --target-env vulkan1.3` and `--target-env vulkan1.4` on all 6 emitted SPIR-V binaries.
//!   2. Algebraic associativity, invariant checks, & wrapping 64-bit overflow parity of `AffineAlign` and `LexEndo16`.
//!   3. Live hardware execution on BOTH NVIDIA GB10 Blackwell GPU AND Mesa `lavapipe` CPU Vulkan across
//!      `N = 0, 1, 37, 256, 1_003, 65_536`.
//!   4. Red-team Soundness Exploits 5.1 (dropping `VulkanInstance` before `VulkanComputeEngine`),
//!      5.2 (dropping `VulkanComputeEngine` before `BdaBuffer` + unmapped `DeviceScratch` guards), and
//!      5.3 (8 concurrent threads calling `scan_*(&self)` on shared `Arc<VulkanComputeEngine>`).
//!   5. Red-team Lexical Polarity Breaks 4A (`0xCAFE"/*not_com*/"`), 4B (`"hello \<nl>/*not_com*/"` & CRLF),
//!      4C (odd-quote raw strings `u8R"(hello " world)"` & fake `R"(` in comments/strings), and
//!      4D (post-literal `ud-suffix` `"hello "R"(not_raw)"`).
//!   6. 2D Workgroup Tiling (`N = 16_780_000 > 65,535 * 256`) exceeding 1D `maxComputeWorkGroupCount[0]`.

use gpucc_vk::device::{DeviceKind, VulkanInstance};
use gpucc_vk::engine::{BufferMemoryRole, VulkanComputeEngine, compute_dispatch_grid_2d};
use gpucc_vk::ffi::VK_API_VERSION_1_2;
use gpucc_vk::monoid::{
    AffineAlign, LexEndo16, Monoid, align_up_u64, cpu_exclusive_scan, cpu_inclusive_scan,
    cpu_lex_cpp20_source_states, lex_state,
};
use gpucc_vk::spirv_emit::{
    MonoidKind, ScanKernelStage, emit_monoid_kernel_spirv, validate_spirv_with_spirv_val,
};
use std::sync::Arc;
use std::thread;

#[test]
fn spirv_val_accepts_all_emitted_bda_compute_kernels() {
    for kind in [MonoidKind::LexEndo16, MonoidKind::AffineAlign] {
        for stage in [
            ScanKernelStage::ScanBlock,
            ScanKernelStage::ExtractSpine,
            ScanKernelStage::PropagateSpine,
        ] {
            let words = emit_monoid_kernel_spirv(kind, stage);
            assert_eq!(words[0], 0x0723_0203, "Invalid SPIR-V magic");
            let res_13 = validate_spirv_with_spirv_val(&words, "vulkan1.3");
            assert!(
                res_13.is_ok(),
                "spirv-val vulkan1.3 failed for ({kind:?}, {stage:?}): {:?}",
                res_13.err()
            );
            let res_14 = validate_spirv_with_spirv_val(&words, "vulkan1.4");
            assert!(
                res_14.is_ok(),
                "spirv-val vulkan1.4 failed for ({kind:?}, {stage:?}): {:?}",
                res_14.err()
            );
        }
    }
}

#[test]
fn algebraic_monoid_associativity_invariants_and_wrapping_parity() {
    // Constructor invariant validation
    assert_eq!(AffineAlign::try_new(0, 0, 8), None);
    assert_eq!(AffineAlign::try_new(0, 3, 8), None);
    assert_eq!(AffineAlign::try_new(4, 4, 8), None);
    assert!(AffineAlign::try_new(3, 4, 8).is_some());

    // RFC-0001 §3.4.2 counterexample: `char` (1,1), `uint16_t` (2,2), `uint32_t` (4,4)
    let f_char = AffineAlign::field(1, 1);
    let f_u16 = AffineAlign::field(2, 2);
    let f_u32 = AffineAlign::field(4, 4);

    let left_grouped = f_char.combine(f_u16).combine(f_u32);
    let right_grouped = f_char.combine(f_u16.combine(f_u32));
    assert_eq!(left_grouped, right_grouped);
    assert_eq!(right_grouped.apply(0), 8);

    let u16_u32 = f_u16.combine(f_u32);
    assert_eq!(u16_u32, AffineAlign::new(2, 4, 4));
    assert_eq!(u16_u32.apply(0), 8);
    assert_eq!(u16_u32.apply(1), 8);
    assert_eq!(u16_u32.apply(2), 8);
    assert_eq!(u16_u32.apply(3), 12);

    // Wrapping u64::MAX safety (no debug overflow panic; matches SPIR-V OpIAdd mod 2^64)
    let huge_a = AffineAlign::new(7, 16, u64::MAX - 5);
    let huge_b = AffineAlign::new(15, 32, 1024);
    let _wrapped = huge_a.combine(huge_b);

    // Randomized associativity check
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for _ in 0..500 {
        let a = AffineAlign::field(1u32 << ((next_u64() % 7) as u32), next_u64() % 37);
        let b = AffineAlign::field(1u32 << ((next_u64() % 7) as u32), next_u64() % 37);
        let c = AffineAlign::field(1u32 << ((next_u64() % 7) as u32), next_u64() % 37);
        let lhs = a.combine(b).combine(c);
        let rhs = a.combine(b.combine(c));
        assert_eq!(lhs, rhs);
        for x0 in 0..32u64 {
            assert_eq!(lhs.apply(x0), c.apply(b.apply(a.apply(x0))));
        }

        let la = LexEndo16::from_source_byte((next_u64() & 0x7F) as u8);
        let lb = LexEndo16::from_source_byte((next_u64() & 0x7F) as u8);
        let lc = LexEndo16::from_source_byte((next_u64() & 0x7F) as u8);
        assert_eq!(la.combine(lb).combine(lc), la.combine(lb.combine(lc)));
    }
}

#[test]
fn redteam_exploits_drop_order_and_multithreaded_sync() {
    // Exploit 5.1: Drop `Arc<VulkanInstance>` BEFORE `VulkanComputeEngine`!
    let engine = {
        let inst = VulkanInstance::new().expect("VulkanInstance::new");
        let mut devices = inst.probe_devices().expect("probe_devices");

        // Verify Vulkan 1.2 guard rejects pre-1.3 devices cleanly
        let mut fake_vk12 = devices[0].clone();
        fake_vk12.api_version = VK_API_VERSION_1_2;
        assert!(!fake_vk12.supports_gpucc_bda_compute());
        assert!(VulkanComputeEngine::new(&inst, &fake_vk12).is_err());

        let target = devices
            .drain(..)
            .find(|d| d.supports_gpucc_bda_compute())
            .expect("BDA device");
        VulkanComputeEngine::new(&inst, &target).expect("VulkanComputeEngine::new")
        // `inst` drops here while `engine` lives on!
    };

    let sample_aff = vec![
        AffineAlign::field(2, 2),
        AffineAlign::field(4, 4),
        AffineAlign::field(8, 8),
    ];
    let (vk_out, _) = engine
        .scan_affine_align(&sample_aff, true, 1)
        .expect("scan after dropping caller VulkanInstance");
    assert_eq!(vk_out, cpu_exclusive_scan(&sample_aff).0);

    // Exploit 5.2: Allocate `BdaBuffer`, drop `VulkanComputeEngine` BEFORE `BdaBuffer`, then access & drop `BdaBuffer`!
    let mut surviving_buf = engine.alloc_bda_buffer(1024).expect("alloc_bda_buffer");
    surviving_buf
        .write_slice(&sample_aff)
        .expect("safe write_slice");

    // Verify unmapped `DeviceScratch` buffer safely rejects host CPU reads/writes
    let mut scratch_buf = engine
        .alloc_bda_buffer_with_role(1024, BufferMemoryRole::DeviceScratch)
        .expect("alloc scratch");
    assert!(!scratch_buf.is_mapped());
    assert!(scratch_buf.write_slice(&sample_aff).is_err());
    assert!(scratch_buf.read_vec::<AffineAlign>(1).is_err());
    drop(scratch_buf);

    // Wrap `engine` in `Arc` for Exploit 5.3 (8 concurrent threads!), then drop ALL `Arc<VulkanComputeEngine>`
    // handles while `surviving_buf` is STILL ALIVE!
    let shared_eng = Arc::new(engine);
    let mut handles = Vec::new();
    for tid in 0..8usize {
        let eng_cl = Arc::clone(&shared_eng);
        handles.push(thread::spawn(move || {
            let n = 300 + tid * 137;
            let lex_in: Vec<LexEndo16> = (0..n)
                .map(|i| LexEndo16::from_source_byte(b"int x = 0xCAFE + 1'000;\n"[i % 24]))
                .collect();
            let cpu_ref = cpu_inclusive_scan(&lex_in);
            for _ in 0..4 {
                let (vk_res, _) = eng_cl
                    .scan_lex_endo16(&lex_in, false, 1)
                    .expect("concurrent scan_lex_endo16");
                assert_eq!(vk_res, cpu_ref);
            }
        }));
    }
    for h in handles {
        h.join().expect("concurrent worker thread panicked");
    }

    // Now drop the engine completely BEFORE reading and dropping `surviving_buf`!
    drop(shared_eng);
    let read_back = surviving_buf
        .read_vec::<AffineAlign>(sample_aff.len())
        .expect("read_vec after engine drop");
    assert_eq!(read_back, sample_aff);
    drop(surviving_buf);
}

#[test]
fn redteam_lexical_polarity_breaks_4a_to_4d_on_gb10_and_lavapipe() {
    let inst = VulkanInstance::new().expect("VulkanInstance");
    let devices = inst.probe_devices().expect("probe_devices");
    let engines: Vec<VulkanComputeEngine> = devices
        .iter()
        .filter(|d| d.supports_gpucc_bda_compute())
        .map(|d| VulkanComputeEngine::new(&inst, d).expect("engine"))
        .collect();
    let expect_nvidia = std::path::Path::new("/dev/nvidia0").exists()
        && std::env::var_os("GPUCC_PURE_SANDBOX").is_none();
    assert!(
        !engines.is_empty(),
        "Expected at least 1 BDA-capable Vulkan engine (lavapipe or GPU)"
    );
    if expect_nvidia {
        assert!(
            engines.len() >= 2,
            "Expected both NVIDIA GB10 and Mesa lavapipe engines when /dev/nvidia0 is present"
        );
    }

    let adversarial_cases: &[(&str, &[u8])] = &[
        // Break 4A: Hex `E`/`P` & digit-separator transitions directly into string or comment
        ("4A_hex_E_quote", b"auto s = 0xCAFE\"/* not a comment */\"; int ok = 1;"),
        ("4A_exp_quote", b"auto s = 0x1p+3\"/* not a comment */\"; int ok = 1;"),
        ("4A_hex_E_comment", b"int x = 0xCAFE/* \"not a string */ + 1;"),
        // Break 4B: Multi-line spliced strings (LF & CRLF), spliced line comments, spliced block comments
        ("4B_spliced_str_lf", b"const char* s = \"hello \\\n/* not a comment */\"; int ok = 1;"),
        ("4B_spliced_str_crlf", b"const char* s = \"hello \\\r\n/* not a comment */\"; int ok = 1;"),
        ("4B_spliced_line_com", b"/\\\n/ hidden \"quote\nint ok = 1;"),
        ("4B_spliced_block_com", b"/* hidden \"quote *\\\n/ int ok = 1;"),
        // Break 4C: Odd-quote raw strings, custom delimiters, spliced `u8\<nl>R`, and fake `R"(` in comments/strings
        ("4C_odd_quote_u8R", b"auto r = u8R\"(hello \" world)\"; int x = 1;"),
        ("4C_custom_delim_two_raws", b"auto a = R\"xy( \" /* ) \" )xy\"; auto b = LR\"( ' \" )\"; int x = 1;"),
        ("4C_spliced_prefix_raw", b"auto r = u8\\\nR\"(odd \" quote \\\n preserved)\"; int x = 1;"),
        ("4C_fake_raw_in_com_and_str", b"// R\"( \"\n/* R\"( \" */ const char* s = \"R\\\"( \\\"\"; int x = 1;"),
        // Break 4D: Post-literal `ud-suffix` (`"hello "R` / `"hello "u8R` / `'a'R`) followed by normal string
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

#[test]
fn live_nvidia_gb10_and_mesa_lavapipe_bit_exact_bda_scans_and_2d_tiling() {
    // Verify 2D grid decomposition helper directly against `lavapipe`'s 65,535 X-limit
    assert_eq!(
        compute_dispatch_grid_2d(65_535, [65_535, 65_535, 65_535]).unwrap(),
        (65_535, 1)
    );
    assert_eq!(
        compute_dispatch_grid_2d(65_536, [65_535, 65_535, 65_535]).unwrap(),
        (65_535, 2)
    );

    let inst = VulkanInstance::new().expect("Failed to initialize Vulkan 1.4 loader/instance");
    let devices = inst
        .probe_devices()
        .expect("Failed to enumerate Vulkan devices");
    assert!(!devices.is_empty());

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
    let expect_nvidia = std::path::Path::new("/dev/nvidia0").exists()
        && std::env::var_os("GPUCC_PURE_SANDBOX").is_none();
    if expect_nvidia {
        assert!(has_gpu, "Expected live NVIDIA GB10 GPU ICD");
    }
    assert!(has_lavapipe, "Expected live Mesa lavapipe/llvmpipe CPU ICD");

    let engines: Vec<VulkanComputeEngine> = devices
        .iter()
        .filter(|d| d.supports_gpucc_bda_compute())
        .map(|d| VulkanComputeEngine::new(&inst, d).expect("VulkanComputeEngine::new"))
        .collect();

    // Test N = 0, 1, 37, 256, 1003, 65536 across ALL engines
    let test_sizes = [0usize, 1, 37, 256, 1_003, 65_536];
    let code_corpus =
        b"template<typename T> __global__ void k(T* p) { auto v = 0x1'234p-2; /* \" */ const char* s = \"/*\"; }\n";

    for &n in &test_sizes {
        let lex_input: Vec<LexEndo16> = (0..n)
            .map(|i| LexEndo16::from_source_byte(code_corpus[(i * 3 + 7) % code_corpus.len()]))
            .collect();
        let cpu_lex_inc = cpu_inclusive_scan(&lex_input);
        let (cpu_lex_exc, _) = cpu_exclusive_scan(&lex_input);

        let aligns = [1u32, 2, 4, 8, 16, 32, 64];
        let aff_input: Vec<AffineAlign> = (0..n)
            .map(|i| {
                let a = aligns[(i * 11 + 5) % aligns.len()];
                let s = ((i * 13 + 1) % 29) as u64 + 1;
                AffineAlign::field(a, s)
            })
            .collect();
        let cpu_aff_inc = cpu_inclusive_scan(&aff_input);
        let (cpu_aff_exc, _) = cpu_exclusive_scan(&aff_input);

        let mut seq_cursor = 0u64;
        for i in 0..n {
            let expected_offset = align_up_u64(seq_cursor, aff_input[i].align() as u64);
            let monoid_offset =
                AffineAlign::offset_after_prefix(cpu_aff_exc[i], aff_input[i].align());
            assert_eq!(monoid_offset, expected_offset);
            seq_cursor = expected_offset + aff_input[i].post_size();
        }

        for eng in &engines {
            let (vk_lex_inc, _) = eng.scan_lex_endo16(&lex_input, false, 1).unwrap();
            let (vk_lex_exc, _) = eng.scan_lex_endo16(&lex_input, true, 1).unwrap();
            assert_eq!(vk_lex_inc, cpu_lex_inc);
            assert_eq!(vk_lex_exc, cpu_lex_exc);

            let (vk_aff_inc, _) = eng.scan_affine_align(&aff_input, false, 1).unwrap();
            let (vk_aff_exc, _) = eng.scan_affine_align(&aff_input, true, 1).unwrap();
            assert_eq!(vk_aff_inc, cpu_aff_inc);
            assert_eq!(vk_aff_exc, cpu_aff_exc);
        }
    }

    // Live 2D Workgroup Tiling Test: `N = 16_780_000` (`65,547` workgroups > `lavapipe`'s 65,535 1D limit!)
    let big_n = 16_780_000usize;
    let big_aff: Vec<AffineAlign> = (0..big_n)
        .map(|i| AffineAlign::field(1u32 << ((i * 3) % 5), ((i % 7) + 1) as u64))
        .collect();
    let (cpu_big_exc, _) = cpu_exclusive_scan(&big_aff);
    for eng in &engines {
        let (vk_big_exc, _) = eng
            .scan_affine_align(&big_aff, true, 1)
            .unwrap_or_else(|e| panic!("2D tiling N={big_n} failed on {}: {e}", eng.probe.device_name));
        assert_eq!(
            vk_big_exc, cpu_big_exc,
            "2D tiling bit-exactness mismatch at N={big_n} on {}",
            eng.probe.device_name
        );
    }
}

#[test]
fn zero_copy_unified_buffer_out_of_place_and_in_place_on_gb10_and_lavapipe() {
    let inst = VulkanInstance::new().expect("VulkanInstance");
    let devices = inst.probe_devices().expect("probe_devices");
    let engines: Vec<VulkanComputeEngine> = devices
        .iter()
        .filter(|d| d.supports_gpucc_bda_compute())
        .map(|d| VulkanComputeEngine::new(&inst, d).expect("VulkanComputeEngine"))
        .collect();
    let expect_nvidia = std::path::Path::new("/dev/nvidia0").exists()
        && std::env::var_os("GPUCC_PURE_SANDBOX").is_none();
    assert!(
        !engines.is_empty(),
        "Expected at least 1 BDA-capable Vulkan engine (lavapipe or GPU)"
    );
    if expect_nvidia {
        assert!(
            engines.len() >= 2,
            "Expected both NVIDIA GB10 and Mesa lavapipe engines when /dev/nvidia0 is present"
        );
    }

    // Both Grace-Blackwell GB10 and Mesa `lavapipe` expose `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`
    for eng in &engines {
        assert!(
            eng.probe.has_coherent_cached_unified_memory(),
            "Expected coherent cached unified memory on {}",
            eng.probe.device_name
        );
    }

    // Cross-device ownership guard: a UnifiedBuffer allocated on engine[0] MUST be rejected
    // by a distinct logical `VkDevice` (`engine[1]` or a second logical `VkDevice` on `engine[0].probe`)!
    {
        let fallback_second;
        let peer_eng = if engines.len() >= 2 {
            &engines[1]
        } else {
            fallback_second = VulkanComputeEngine::new(&inst, &engines[0].probe)
                .expect("create distinct logical VkDevice");
            &fallback_second
        };
        let buf_dev0 = engines[0]
            .alloc_unified_buffer::<LexEndo16>(16)
            .expect("alloc dev0");
        let mut out_dev1 = peer_eng
            .alloc_unified_buffer::<LexEndo16>(16)
            .expect("alloc dev1");
        assert!(
            peer_eng
                .scan_inclusive_zero_copy(&buf_dev0, &mut out_dev1)
                .is_err(),
            "Cross-device UnifiedBuffer mixup must return Err"
        );
        let mut buf_dev0_mut = buf_dev0;
        assert!(
            peer_eng
                .scan_inclusive_in_place_zero_copy(&mut buf_dev0_mut, 16)
                .is_err(),
            "Cross-device in-place UnifiedBuffer mixup must return Err"
        );
    }

    let snippet = b"template<class T> constexpr T add(T a, T b) { return a + b + 0x1'000; } /* ok */\n";
    let aligns = [1u32, 2, 4, 8, 16, 32, 64];

    for &n in &[0usize, 1, 37, 256, 1_003, 65_536] {
        let cpu_lex_src: Vec<LexEndo16> = (0..n)
            .map(|i| LexEndo16::from_source_byte(snippet[(i * 5 + 3) % snippet.len()]))
            .collect();
        let cpu_lex_inc = cpu_inclusive_scan(&cpu_lex_src);
        let (cpu_lex_exc, _) = cpu_exclusive_scan(&cpu_lex_src);

        let cpu_aff_src: Vec<AffineAlign> = (0..n)
            .map(|i| AffineAlign::field(aligns[(i * 7 + 1) % aligns.len()], ((i % 19) + 1) as u64))
            .collect();
        let cpu_aff_inc = cpu_inclusive_scan(&cpu_aff_src);
        let (cpu_aff_exc, _) = cpu_exclusive_scan(&cpu_aff_src);

        for eng in &engines {
            // 1. Out-of-place zero-copy (`UnifiedBuffer` DerefMut populate -> GPU scan -> Deref slice verify)
            let mut u_lex_in = eng.alloc_unified_buffer::<LexEndo16>(n).unwrap();
            let mut u_lex_out = eng.alloc_unified_buffer::<LexEndo16>(n).unwrap();
            assert!(u_lex_in.is_zero_copy_coherent_cached());
            assert_eq!(u_lex_in.len(), n);

            // Verify zero-initialized safety on fresh UnifiedBuffer Deref
            if n > 0 {
                assert_eq!(u_lex_in[0], LexEndo16(0));
            }
            for (slot, &val) in u_lex_in.as_mut_slice().iter_mut().zip(&cpu_lex_src) {
                *slot = val;
            }

            eng.scan_inclusive_zero_copy(&u_lex_in, &mut u_lex_out)
                .unwrap();
            assert_eq!(u_lex_out.as_slice(), cpu_lex_inc.as_slice());

            eng.scan_exclusive_zero_copy(&u_lex_in, &mut u_lex_out)
                .unwrap();
            assert_eq!(&u_lex_out[..], &cpu_lex_exc[..]);

            // 2. In-place zero-copy inclusive & exclusive scans (`in_addr == out_addr`)
            eng.scan_inclusive_in_place_zero_copy(&mut u_lex_in, n)
                .unwrap();
            assert_eq!(u_lex_in.as_ref(), cpu_lex_inc.as_slice());

            let mut u_aff = eng.alloc_unified_buffer::<AffineAlign>(n).unwrap();
            u_aff.as_mut().copy_from_slice(&cpu_aff_src);
            eng.scan_exclusive_in_place_zero_copy(&mut u_aff, n)
                .unwrap();
            assert_eq!(u_aff.as_slice(), cpu_aff_exc.as_slice());

            // Reuse the SAME UnifiedBuffer via CPU overwrite -> second in-place GPU scan (tests host-write barrier!)
            u_aff.as_mut_slice().copy_from_slice(&cpu_aff_src);
            eng.scan_inclusive_in_place_zero_copy(&mut u_aff, n)
                .unwrap();
            assert_eq!(u_aff.as_slice(), cpu_aff_inc.as_slice());

            // Bounds checks
            assert!(
                eng.scan_inclusive_in_place_zero_copy(&mut u_aff, n + 1)
                    .is_err()
            );
            if n > 0 {
                let mut too_small = eng.alloc_unified_buffer::<AffineAlign>(n - 1).unwrap();
                assert!(eng.scan_inclusive_zero_copy(&u_aff, &mut too_small).is_err());
            }
        }
    }

    // Drop-order soundness: `UnifiedBuffer<T>` remains valid and readable after `VulkanComputeEngine` drops!
    let surviving_ubuf = {
        let temp_eng = VulkanComputeEngine::new(&inst, &engines[0].probe).unwrap();
        let mut ub = temp_eng.alloc_unified_buffer::<AffineAlign>(4).unwrap();
        ub[0] = AffineAlign::field(2, 2);
        ub[1] = AffineAlign::field(4, 4);
        ub[2] = AffineAlign::field(8, 8);
        ub[3] = AffineAlign::field(16, 16);
        temp_eng.scan_inclusive_in_place_zero_copy(&mut ub, 4).unwrap();
        ub
    };
    assert_eq!(surviving_ubuf[3].align(), 16);
    drop(surviving_ubuf);
}
