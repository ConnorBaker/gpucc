//! Adversarial Red-Team Audit Suite for Vulkan 1.4 `ash` Migration & Tile-Scan Simplification.
//!
//! Covers all 5 High-Risk Adversarial Traps:
//!   - Trap 1: `PhysicalDeviceVulkan14Features` `#[repr(C)]` exact `sizeof` (`104`), `alignof` (`8`),
//!     every field `offset_of!` (`maintenance5 == 76`) vs `vulkan_core.h` `1.4.363.0`, plus a live
//!     stack-canary sandwich test over `vkGetPhysicalDeviceFeatures2`.
//!   - Trap 2: Use-after-`dlclose` & out-of-order `Drop` torture test across `ash::Entry`,
//!     `VulkanInstance`, `VulkanComputeEngine`, `AdaptiveWaveEngine`, `FusedMultiTuFrontendWave`,
//!     `MultiTuHashIndex`, `UnifiedBuffer<T>`, and `BdaBuffer` (including repeated `dlopen`/`dlclose`
//!     cycles and early-error `VulkanComputeEngine::new` paths).
//!   - Trap 3: Missing-loader (`LD_LIBRARY_PATH=""` + `VULKAN_LIB="/nonexistent/libvulkan.so.1"` +
//!     non-UTF-8 `VULKAN_LIB`) and broken-ICD (`VK_ICD_FILENAMES="/nonexistent/icd.json"`) clean
//!     `Err(...)` & bit-exact `rayon` multi-core CPU fallback.
//!   - Trap 4: 16-thread racing access + panic-poison immunity on `FxHashMap` static SPIR-V caches,
//!     `LexEndo16::eval`/`with_override` total safety over `0..=255`, and non-multiple-of-4 /
//!     non-multiple-of-8 tail bytes, `n_flat == 0`, `1`-byte TUs, multi-workgroup (`> 1,024` / `> 2,048` B),
//!     and `> 65,535`-workgroup 2D-grid scans across NVIDIA GB10, Mesa `lavapipe`, and `rayon` CPU.
//!   - Trap 5: Process-local `VK_TEST_LOCK` serialization + `VK_LAYER_KHRONOS_validation` with
//!     `VK_LAYER_VALIDATE_SYNC=1` confirming zero VUID errors, warnings, or `SYNC-HAZARD`s.

use gpucc_vk::device::{
    DeviceKind, PhysicalDeviceVulkan14Features,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES, VulkanInstance,
};
use gpucc_vk::engine::{BufferMemoryRole, FusedFrontendOptions, VulkanComputeEngine};
use gpucc_vk::monoid::{
    AffineAlign, BicyclicDyck, LexEndo16, Monoid, PolyHashEndo64, cpu_inclusive_scan,
    cpu_lex_cpp20_source_states,
};
use gpucc_vk::spirv_emit::{
    MonoidKind, ScanKernelStage, cached_monoid_kernel_spirv, emit_monoid_kernel_spirv,
    validate_spirv_vulkan14,
};
use gpucc_vk::spirv_fused_tile::{
    FusedTileConfig, FusedTileStage, cached_fused_tile_spirv, emit_fused_tile_spirv,
};
use gpucc_vk::vk;
use gpucc_vk::wave_batch::{
    AdaptiveWaveEngine, WaveBackend, WaveDevicePreference, WaveEngineConfig,
    cpu_code_only_dyck_summaries, rank_wave_devices,
};
use std::mem::{align_of, offset_of, size_of};
use std::sync::{Arc, Barrier, Mutex, MutexGuard};

/// Process-local lock serializing independent `VkInstance` lifecycles in this test binary.
static VK_TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_vk_test() -> MutexGuard<'static, ()> {
    VK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

const CHILD_MODE_ENV: &str = "GPUCC_RT_ASH_CHILD_MODE";
const VALIDATION_CHILD_ENV: &str = "GPUCC_RT_ASH_VALIDATION_CHILD";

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

const STACK_CANARY: u64 = 0xDEAD_BEEF_CAFE_BABE;

#[repr(C)]
struct Vulkan14FeaturesCanarySandwich {
    pre_guard: [u64; 8],
    feats: PhysicalDeviceVulkan14Features,
    post_guard: [u64; 8],
}

#[test]
fn trap1_vulkan14_features_exact_c_abi_layout_and_stack_canary_probe() {
    let _vk_guard = lock_vk_test();

    // Compile-time & runtime verification of every single field in `VkPhysicalDeviceVulkan14Features`
    // (`vulkan_core.h` 1.4.363.0 lines 8383-8407).
    assert_eq!(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES.as_raw(),
        55
    );
    assert_eq!(size_of::<PhysicalDeviceVulkan14Features>(), 104);
    assert_eq!(align_of::<PhysicalDeviceVulkan14Features>(), 8);

    let field_offsets = [
        ("sType", offset_of!(PhysicalDeviceVulkan14Features, s_type), 0usize),
        ("pNext", offset_of!(PhysicalDeviceVulkan14Features, p_next), 8),
        (
            "globalPriorityQuery",
            offset_of!(PhysicalDeviceVulkan14Features, global_priority_query),
            16,
        ),
        (
            "shaderSubgroupRotate",
            offset_of!(PhysicalDeviceVulkan14Features, shader_subgroup_rotate),
            20,
        ),
        (
            "shaderSubgroupRotateClustered",
            offset_of!(
                PhysicalDeviceVulkan14Features,
                shader_subgroup_rotate_clustered
            ),
            24,
        ),
        (
            "shaderFloatControls2",
            offset_of!(PhysicalDeviceVulkan14Features, shader_float_controls2),
            28,
        ),
        (
            "shaderExpectAssume",
            offset_of!(PhysicalDeviceVulkan14Features, shader_expect_assume),
            32,
        ),
        (
            "rectangularLines",
            offset_of!(PhysicalDeviceVulkan14Features, rectangular_lines),
            36,
        ),
        (
            "bresenhamLines",
            offset_of!(PhysicalDeviceVulkan14Features, bresenham_lines),
            40,
        ),
        (
            "smoothLines",
            offset_of!(PhysicalDeviceVulkan14Features, smooth_lines),
            44,
        ),
        (
            "stippledRectangularLines",
            offset_of!(PhysicalDeviceVulkan14Features, stippled_rectangular_lines),
            48,
        ),
        (
            "stippledBresenhamLines",
            offset_of!(PhysicalDeviceVulkan14Features, stippled_bresenham_lines),
            52,
        ),
        (
            "stippledSmoothLines",
            offset_of!(PhysicalDeviceVulkan14Features, stippled_smooth_lines),
            56,
        ),
        (
            "vertexAttributeInstanceRateDivisor",
            offset_of!(
                PhysicalDeviceVulkan14Features,
                vertex_attribute_instance_rate_divisor
            ),
            60,
        ),
        (
            "vertexAttributeInstanceRateZeroDivisor",
            offset_of!(
                PhysicalDeviceVulkan14Features,
                vertex_attribute_instance_rate_zero_divisor
            ),
            64,
        ),
        (
            "indexTypeUint8",
            offset_of!(PhysicalDeviceVulkan14Features, index_type_uint8),
            68,
        ),
        (
            "dynamicRenderingLocalRead",
            offset_of!(PhysicalDeviceVulkan14Features, dynamic_rendering_local_read),
            72,
        ),
        (
            "maintenance5",
            offset_of!(PhysicalDeviceVulkan14Features, maintenance5),
            76,
        ),
        (
            "maintenance6",
            offset_of!(PhysicalDeviceVulkan14Features, maintenance6),
            80,
        ),
        (
            "pipelineProtectedAccess",
            offset_of!(PhysicalDeviceVulkan14Features, pipeline_protected_access),
            84,
        ),
        (
            "pipelineRobustness",
            offset_of!(PhysicalDeviceVulkan14Features, pipeline_robustness),
            88,
        ),
        (
            "hostImageCopy",
            offset_of!(PhysicalDeviceVulkan14Features, host_image_copy),
            92,
        ),
        (
            "pushDescriptor",
            offset_of!(PhysicalDeviceVulkan14Features, push_descriptor),
            96,
        ),
    ];
    assert_eq!(field_offsets.len(), 23);
    for (name, actual, expected) in field_offsets {
        assert_eq!(
            actual, expected,
            "VkPhysicalDeviceVulkan14Features::{name} offset mismatch"
        );
    }

    let def = PhysicalDeviceVulkan14Features::default();
    assert_eq!(def.s_type.as_raw(), 55);
    assert!(def.p_next.is_null());
    assert_eq!(def.maintenance5, vk::FALSE);

    if pure_sandbox() {
        eprintln!("[SKIP] live Trap 1 stack-canary probe: GPUCC_PURE_SANDBOX is set");
        return;
    }
    let inst = match VulkanInstance::new() {
        Ok(i) => i,
        Err(e) => {
            assert!(!expect_dual_default_icds(), "VulkanInstance::new failed: {e}");
            eprintln!("[SKIP] live Trap 1 stack-canary probe: {e}");
            return;
        }
    };
    let probes = match inst.probe_devices() {
        Ok(p) if !p.is_empty() => p,
        other => {
            assert!(
                !expect_dual_default_icds(),
                "probe_devices returned empty/err: {other:?}"
            );
            return;
        }
    };

    for probe in &probes {
        let mut sandwich = Vulkan14FeaturesCanarySandwich {
            pre_guard: [STACK_CANARY; 8],
            feats: PhysicalDeviceVulkan14Features::default(),
            post_guard: [STACK_CANARY; 8],
        };
        unsafe {
            let mut feats2 =
                vk::PhysicalDeviceFeatures2::default().push_next(&mut sandwich.feats);
            inst.instance
                .get_physical_device_features2(probe.handle, &mut feats2);
        }
        assert_eq!(
            sandwich.pre_guard,
            [STACK_CANARY; 8],
            "pre-guard stack canary corrupted by vkGetPhysicalDeviceFeatures2 on {}",
            probe.device_name
        );
        assert_eq!(
            sandwich.post_guard,
            [STACK_CANARY; 8],
            "post-guard stack canary corrupted by vkGetPhysicalDeviceFeatures2 on {}",
            probe.device_name
        );
        assert_eq!(sandwich.feats.s_type.as_raw(), 55);
        assert!(sandwich.feats.p_next.is_null());
        if probe.supports_gpucc_bda_compute() {
            assert_eq!(
                sandwich.feats.maintenance5,
                vk::TRUE,
                "expected maintenance5 == VK_TRUE on Vulkan 1.4 BDA device {}",
                probe.device_name
            );
        }
    }
}

#[test]
fn trap2_use_after_dlclose_and_reverse_drop_order_torture() {
    let _vk_guard = lock_vk_test();
    if pure_sandbox() {
        eprintln!("[SKIP] Trap 2 drop-order torture: GPUCC_PURE_SANDBOX is set");
        return;
    }
    let probe_check = match VulkanInstance::new() {
        Ok(i) => i,
        Err(e) => {
            assert!(!expect_dual_default_icds(), "VulkanInstance::new failed: {e}");
            eprintln!("[SKIP] Trap 2 drop-order torture: {e}");
            return;
        }
    };
    if probe_check
        .probe_devices()
        .map(|d| rank_wave_devices(&d).is_empty())
        .unwrap_or(true)
    {
        assert!(!expect_dual_default_icds(), "no Vulkan 1.4 BDA devices");
        return;
    }
    drop(probe_check);

    // Run 3 complete independent `dlopen` -> reverse-order drop -> `dlclose` cycles!
    for cycle in 0..3usize {
        let inst = VulkanInstance::new().expect("cycle VulkanInstance::new");
        let probes = inst.probe_devices().expect("cycle probe_devices");
        let ranked = rank_wave_devices(&probes);
        assert!(!ranked.is_empty());
        let target = probes[ranked[cycle % ranked.len()]].clone();

        // Exercise early-return error paths in `VulkanComputeEngine::new` to verify zero leaks
        // and safe `Entry`/`Instance` survival.
        {
            let mut no_qf = target.clone();
            no_qf.compute_queue_family = None;
            assert!(VulkanComputeEngine::new(&inst, &no_qf).is_err());

            let mut no_int64 = target.clone();
            no_int64.shader_int64 = false;
            assert!(VulkanComputeEngine::new(&inst, &no_int64).is_err());

            let mut no_bda = target.clone();
            no_bda.buffer_device_address = false;
            assert!(VulkanComputeEngine::new(&inst, &no_bda).is_err());

            let mut no_maint4 = target.clone();
            no_maint4.maintenance4 = false;
            assert!(VulkanComputeEngine::new(&inst, &no_maint4).is_err());

            let mut small_pc = target.clone();
            small_pc.max_push_constants_size = 64;
            assert!(VulkanComputeEngine::new(&inst, &small_pc).is_err());
        }

        let raw_engine = VulkanComputeEngine::new(&inst, &target).expect("VulkanComputeEngine::new");
        // Drop caller's `Arc<VulkanInstance>` FIRST while `raw_engine` is still alive!
        drop(inst);

        // Allocate raw `BdaBuffer` (mapped + unmapped scratch) and `UnifiedBuffer` on `raw_engine`.
        let mut surviving_bda = raw_engine.alloc_bda_buffer(512).expect("alloc_bda_buffer");
        let scratch_bda = raw_engine
            .alloc_bda_buffer_with_role(512, BufferMemoryRole::DeviceScratch)
            .expect("alloc scratch");
        let aff_sample = [AffineAlign::field(4, 4), AffineAlign::field(8, 8)];
        surviving_bda.write_slice(&aff_sample).unwrap();

        let mut surviving_ubuf = raw_engine
            .alloc_unified_buffer::<PolyHashEndo64>(8)
            .expect("alloc_unified_buffer");
        for (i, slot) in surviving_ubuf.iter_mut().enumerate() {
            *slot = PolyHashEndo64::from_byte(b'A' + (i as u8));
        }
        raw_engine
            .scan_inclusive_in_place_zero_copy(&mut surviving_ubuf, 8)
            .expect("in-place scan");

        // Wrap `raw_engine` into `AdaptiveWaveEngine`, issue fused waves (`FULL` and `LEX_DYCK`) +
        // `hash_multi_tu_wave`, keep the returned zero-copy results alive, and drop the engine BEFORE them!
        let wave_eng = AdaptiveWaveEngine::with_vulkan_engine(
            raw_engine,
            WaveEngineConfig {
                gpu_min_grain: 1,
                ..WaveEngineConfig::default()
            },
        );
        let tus: [&[u8]; 3] = [
            b"/* comment { */ int f(int x) { return (x + 1); }\n",
            b"",
            b"auto r = R\"({([)\"; int a[2] = {1, 2};",
        ];
        let surviving_full = wave_eng
            .fused_frontend_multi_tu_wave_with_options(&tus, FusedFrontendOptions::FULL)
            .expect("fused FULL");
        let surviving_fast = wave_eng
            .fused_frontend_multi_tu_wave_with_options(&tus, FusedFrontendOptions::LEX_DYCK)
            .expect("fused LEX_DYCK");
        let surviving_hash = wave_eng.hash_multi_tu_wave(&tus).expect("hash wave");
        assert_eq!(surviving_full.report.backend, WaveBackend::Vulkan);
        assert_eq!(surviving_fast.report.backend, WaveBackend::Vulkan);

        // Drop `AdaptiveWaveEngine` (and its inner `VulkanComputeEngine`, `VkPipeline`s,
        // `VkPipelineLayout`s, `VkCommandPool`, `VkFence`, and internal arenas) BEFORE all
        // surviving zero-copy waves and buffers!
        drop(wave_eng);
        drop(scratch_bda);

        // Read every surviving zero-copy allocation AFTER the engine has been destroyed!
        assert_eq!(surviving_bda.read_vec::<AffineAlign>(2).unwrap(), aff_sample);
        let expected_hash: Vec<PolyHashEndo64> = (0..8u8)
            .map(|i| PolyHashEndo64::from_byte(b'A' + i))
            .collect();
        assert_eq!(surviving_ubuf.as_slice(), cpu_inclusive_scan(&expected_hash));
        for (i, &tu) in tus.iter().enumerate() {
            let exp_st = cpu_lex_cpp20_source_states(tu);
            assert_eq!(surviving_full.tu_states(i).unwrap(), exp_st.as_slice());
            assert_eq!(surviving_fast.tu_states(i).unwrap(), exp_st.as_slice());
            assert_eq!(surviving_full.hash_tu(i), surviving_hash.hash_tu(i));
        }

        // Finally drop the surviving handles; the very last one triggers `DeviceCore::drop`
        // (`vkDestroyDevice`) -> `VulkanInstance::drop` (`vkDestroyInstance`) -> `ash::Entry::drop` (`dlclose`).
        drop(surviving_full);
        drop(surviving_fast);
        drop(surviving_hash);
        drop(surviving_ubuf);
        drop(surviving_bda);
    }
}

fn verify_trap3_cpu_fallback_child(mode: &str) {
    // Must return a clean `Err(...)` without panicking!
    let vk_res = VulkanInstance::new();
    match mode {
        "missing_loader" | "non_utf8_loader" => {
            let err = vk_res.err().expect("expected VulkanInstance::new() Err on missing loader");
            assert!(
                err.contains("VULKAN_LIB") || err.contains("Failed to load"),
                "unexpected missing-loader error: {err}"
            );
        }
        "broken_icd" => {
            // Depending on loader version, `vkCreateInstance` fails with `ERROR_INCOMPATIBLE_DRIVER`
            // or `probe_devices()` yields 0 usable devices.
            if let Ok(inst) = vk_res {
                let usable = inst
                    .probe_devices()
                    .map(|p| rank_wave_devices(&p).len())
                    .unwrap_or(0);
                assert_eq!(usable, 0, "broken ICD must expose 0 usable devices");
            }
        }
        other => panic!("unknown child mode: {other}"),
    }

    // `AdaptiveWaveEngine::new` with `Auto` must never panic and must seamlessly run on `rayon` CPU!
    let engine = AdaptiveWaveEngine::new(WaveEngineConfig {
        device: WaveDevicePreference::Auto,
        gpu_min_grain: 1,
        cpu_threads: 4,
        cpu_par_min_grain: 64,
        ..WaveEngineConfig::default()
    });
    assert!(engine.vulkan_device().is_none());
    assert!(engine.vulkan_unavailable_reason().is_some());

    let mut big_tu = Vec::with_capacity(4_096);
    for i in 0..90usize {
        big_tu.extend_from_slice(
            format!("/* {{ ( [ */ int f_{i}(int x) {{ return ((x + {i}) * 2); }}\n").as_bytes(),
        );
    }
    let tus: [&[u8]; 5] = [
        b"{",
        b"",
        b"auto r = u8\\\nR\"xy({([ )xy\"; int ok = { ( [ 1 ] ) };",
        big_tu.as_slice(),
        b"// trailing unterminated comment with \"quote",
    ];

    for opts in [FusedFrontendOptions::FULL, FusedFrontendOptions::LEX_DYCK] {
        let wave = engine
            .fused_frontend_multi_tu_wave_with_options(&tus, opts)
            .expect("CPU fallback fused_frontend_multi_tu_wave");
        assert_eq!(wave.report.backend, WaveBackend::Cpu);
        assert_eq!(wave.report.queue_submits, 0);
        assert_eq!(wave.has_hash_index(), opts.compute_hash_index);
        for (i, &tu) in tus.iter().enumerate() {
            let st = cpu_lex_cpp20_source_states(tu);
            assert_eq!(wave.tu_states(i).unwrap(), st.as_slice());
            assert_eq!(wave.tu_dyck(i), Some(&cpu_code_only_dyck_summaries(tu, &st)));
        }
    }

    let lex = engine.lex_multi_tu_wave(&tus).expect("CPU fallback lex wave");
    assert_eq!(lex.report.backend, WaveBackend::Cpu);
    for (i, &tu) in tus.iter().enumerate() {
        assert_eq!(lex.tu_states(i).unwrap(), cpu_lex_cpp20_source_states(tu).as_slice());
    }
}

#[test]
fn trap3_missing_loader_and_broken_icd_clean_err_and_rayon_cpu_fallback() {
    if let Ok(mode) = std::env::var(CHILD_MODE_ENV) {
        verify_trap3_cpu_fallback_child(&mode);
        return;
    }

    let exe = std::env::current_exe().expect("current_exe");

    // 1. Missing loader (`LD_LIBRARY_PATH=""` + `VULKAN_LIB="/nonexistent/libvulkan.so.1"`).
    let out_missing = std::process::Command::new(&exe)
        .args([
            "trap3_missing_loader_and_broken_icd_clean_err_and_rayon_cpu_fallback",
            "--exact",
            "--nocapture",
        ])
        .env(CHILD_MODE_ENV, "missing_loader")
        .env("LD_LIBRARY_PATH", "")
        .env("VULKAN_LIB", "/nonexistent/gpucc_missing_libvulkan.so.1")
        .env_remove("GPUCC_PURE_SANDBOX")
        .output()
        .expect("spawn missing_loader child");
    assert!(
        out_missing.status.success(),
        "missing_loader child failed:\n{}\n{}",
        String::from_utf8_lossy(&out_missing.stdout),
        String::from_utf8_lossy(&out_missing.stderr)
    );

    // 2. Non-UTF-8 `VULKAN_LIB` path on Unix (`OsString` with raw `0xFF` byte) must NOT silently
    // fall through to `Entry::load()`.
    #[cfg(unix)]
    {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;
        let bad_os = OsString::from_vec(b"/nonexistent/libvulkan_\xFF.so.1".to_vec());
        let out_non_utf8 = std::process::Command::new(&exe)
            .args([
                "trap3_missing_loader_and_broken_icd_clean_err_and_rayon_cpu_fallback",
                "--exact",
                "--nocapture",
            ])
            .env(CHILD_MODE_ENV, "non_utf8_loader")
            .env("LD_LIBRARY_PATH", "")
            .env("VULKAN_LIB", bad_os)
            .env_remove("GPUCC_PURE_SANDBOX")
            .output()
            .expect("spawn non_utf8_loader child");
        assert!(
            out_non_utf8.status.success(),
            "non_utf8_loader child failed:\n{}\n{}",
            String::from_utf8_lossy(&out_non_utf8.stdout),
            String::from_utf8_lossy(&out_non_utf8.stderr)
        );
    }

    // 3. Broken ICD (`VK_ICD_FILENAMES="/nonexistent/icd.json"` + `VK_DRIVER_FILES="/nonexistent/icd.json"`).
    let out_broken_icd = std::process::Command::new(&exe)
        .args([
            "trap3_missing_loader_and_broken_icd_clean_err_and_rayon_cpu_fallback",
            "--exact",
            "--nocapture",
        ])
        .env(CHILD_MODE_ENV, "broken_icd")
        .env("VK_ICD_FILENAMES", "/nonexistent/gpucc_missing_icd.json")
        .env("VK_DRIVER_FILES", "/nonexistent/gpucc_missing_icd.json")
        .env_remove("VULKAN_LIB")
        .env_remove("GPUCC_PURE_SANDBOX")
        .output()
        .expect("spawn broken_icd child");
    assert!(
        out_broken_icd.status.success(),
        "broken_icd child failed:\n{}\n{}",
        String::from_utf8_lossy(&out_broken_icd.stdout),
        String::from_utf8_lossy(&out_broken_icd.stderr)
    );
}

#[test]
fn trap4_spirv_fxhashmap_cache_concurrency_lexendo16_total_eval_and_spirv_val() {
    // 1. `LexEndo16::eval` and `LexEndo16::with_override` must never panic on any `u8` (`0..=255`).
    for q in 0u8..=255 {
        let got = LexEndo16::IDENTITY.eval(q);
        assert_eq!(got, q & 0xF);
        let ov = LexEndo16::IDENTITY.with_override(q, 0xAB);
        assert_eq!(ov.eval(q), 0xB);
    }

    // 2. Invalid `FusedTileConfig` must panic BEFORE locking the static `FxHashMap` cache so the
    // mutex is never poisoned.
    let invalid_panic = std::panic::catch_unwind(|| {
        let _ = cached_fused_tile_spirv(FusedTileStage::TileReduce, FusedTileConfig::new(3, false));
    });
    assert!(invalid_panic.is_err());

    // 3. 16 racing threads hammering `cached_monoid_kernel_spirv` (12 kernels) and
    // `cached_fused_tile_spirv` (18 kernels) simultaneously.
    const THREADS: usize = 16;
    let barrier = Arc::new(Barrier::new(THREADS));
    std::thread::scope(|scope| {
        for t in 0..THREADS {
            let bar = Arc::clone(&barrier);
            scope.spawn(move || {
                bar.wait();
                for round in 0..8usize {
                    let kind = MonoidKind::ALL[(t + round) % 4];
                    let stage = ScanKernelStage::ALL[(t * 3 + round) % 3];
                    let cached = cached_monoid_kernel_spirv(kind, stage);
                    let cached_again = cached_monoid_kernel_spirv(kind, stage);
                    assert!(Arc::ptr_eq(&cached, &cached_again));
                    if round == 0 {
                        assert_eq!(&*cached, emit_monoid_kernel_spirv(kind, stage).as_slice());
                    }

                    let wpt = [1u32, 2, 4][(t + round) % 3];
                    let with_hash = ((t + round) & 1) != 0;
                    let cfg = FusedTileConfig::new(wpt, with_hash);
                    let fstage = FusedTileStage::ALL[(t + round * 2) % 3];
                    let f_cached = cached_fused_tile_spirv(fstage, cfg);
                    let f_again = cached_fused_tile_spirv(fstage, cfg);
                    assert!(Arc::ptr_eq(&f_cached, &f_again));
                    if round == 0 {
                        assert_eq!(&*f_cached, emit_fused_tile_spirv(fstage, cfg).as_slice());
                    }
                }
            });
        }
    });

    // 4. If `spirv-val` is on PATH, validate every cached kernel against `vulkan1.4`.
    let have_spirv_val = std::process::Command::new("spirv-val")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if have_spirv_val {
        for kind in MonoidKind::ALL {
            for stage in ScanKernelStage::ALL {
                validate_spirv_vulkan14(&cached_monoid_kernel_spirv(kind, stage)).unwrap();
            }
        }
        for wpt in [1u32, 2, 4] {
            for with_hash in [false, true] {
                let cfg = FusedTileConfig::new(wpt, with_hash);
                for stage in FusedTileStage::ALL {
                    validate_spirv_vulkan14(&cached_fused_tile_spirv(stage, cfg)).unwrap();
                }
            }
        }
    }
}

#[test]
fn trap4_tail_remainders_zero_1byte_multi_tile_and_over_65535_workgroups_parity() {
    let _vk_guard = lock_vk_test();

    let mut engines: Vec<(String, AdaptiveWaveEngine)> = Vec::new();
    if !pure_sandbox() {
        for (label, pref) in [
            (
                "NVIDIA GPU",
                WaveDevicePreference::NameContains("nvidia".to_string()),
            ),
            ("Mesa lavapipe", WaveDevicePreference::Kind(DeviceKind::Cpu)),
        ] {
            let eng = AdaptiveWaveEngine::new(WaveEngineConfig {
                device: pref,
                gpu_min_grain: 1,
                ..WaveEngineConfig::default()
            });
            if let Some(p) = eng.vulkan_device() {
                engines.push((format!("{} ({})", p.device_name, p.api_version_string()), eng));
            } else {
                assert!(
                    !expect_dual_default_icds(),
                    "expected live {label}: {:?}",
                    eng.vulkan_unavailable_reason()
                );
            }
        }
    }
    engines.push((
        "rayon CPU".to_string(),
        AdaptiveWaveEngine::new(WaveEngineConfig {
            device: WaveDevicePreference::ForceCpu,
            cpu_threads: 4,
            cpu_par_min_grain: 32,
            ..WaveEngineConfig::default()
        }),
    ));

    // 1. Exhaustive tail remainders (`n_flat == 0`, `n_flat % 8 in 0..8`, `1`-byte TUs, and
    // multi-workgroup tile crossings around `1,024` and `2,048` bytes) in BOTH `FULL` & `LEX_DYCK`.
    let pattern = b"/* c { */ int x = { ( [ 1 ] ) }; auto s = \"a\\\"b\"; auto r = R\"({)\";\n";
    let mut wave_cases: Vec<Vec<Vec<u8>>> = vec![
        vec![],
        vec![vec![]],
        vec![vec![], vec![], vec![]],
        // 1-byte TUs across every interesting delimiter / quote / slash / backslash token:
        vec![
            b"{".to_vec(),
            b"}".to_vec(),
            b"(".to_vec(),
            b")".to_vec(),
            b"[".to_vec(),
            b"]".to_vec(),
            b"\"".to_vec(),
            b"'".to_vec(),
            b"/".to_vec(),
            b"\\".to_vec(),
            b"a".to_vec(),
        ],
    ];
    // Every `n_flat` mod 8 (`1..=25`) plus multi-tile boundaries `1021..=1029` and `2045..=2053`:
    for target_len in (1usize..=25)
        .chain(1021..=1029)
        .chain(2045..=2053)
        .chain([4095, 4096, 4097, 16_387])
    {
        let single: Vec<u8> = (0..target_len)
            .map(|i| pattern[i % pattern.len()])
            .collect();
        wave_cases.push(vec![single.clone()]);
        // Split into 3 TUs so `n_flat = target_len + 2` ALSO hits shifted `% 4` and `% 8` remainders
        // AND places TU boundary sentinels directly on `1024` / `2048` tile edges!
        let a = target_len / 3;
        let b = (target_len - a) / 2;
        wave_cases.push(vec![
            single[..a].to_vec(),
            single[a..a + b].to_vec(),
            single[a + b..].to_vec(),
        ]);
    }

    for (case_idx, owned_tus) in wave_cases.iter().enumerate() {
        let tus: Vec<&[u8]> = owned_tus.iter().map(Vec::as_slice).collect();
        let ref_states: Vec<Vec<u8>> = tus.iter().map(|t| cpu_lex_cpp20_source_states(t)).collect();
        let ref_dyck: Vec<_> = tus
            .iter()
            .zip(&ref_states)
            .map(|(t, st)| cpu_code_only_dyck_summaries(t, st))
            .collect();
        let mut ref_hashes = vec![PolyHashEndo64::IDENTITY];
        let mut h_acc = PolyHashEndo64::IDENTITY;
        for &tu in &tus {
            for &b in tu {
                h_acc = h_acc.combine(&PolyHashEndo64::from_byte(b));
                ref_hashes.push(h_acc);
            }
        }

        for opts in [FusedFrontendOptions::FULL, FusedFrontendOptions::LEX_DYCK] {
            for (eng_name, eng) in &engines {
                let wave = eng
                    .fused_frontend_multi_tu_wave_with_options(&tus, opts)
                    .unwrap_or_else(|e| panic!("{eng_name} case #{case_idx} {opts:?}: {e}"));
                assert_eq!(wave.tu_count(), tus.len());
                for i in 0..tus.len() {
                    assert_eq!(
                        wave.tu_states(i).unwrap(),
                        ref_states[i].as_slice(),
                        "{eng_name} case #{case_idx} {opts:?} TU #{i} states"
                    );
                    assert_eq!(
                        wave.tu_dyck(i),
                        Some(&ref_dyck[i]),
                        "{eng_name} case #{case_idx} {opts:?} TU #{i} dyck"
                    );
                }
                if opts.compute_hash_index {
                    assert_eq!(
                        wave.hash_index().prefixes(),
                        ref_hashes.as_slice(),
                        "{eng_name} case #{case_idx} hashes"
                    );
                } else {
                    assert!(!wave.has_hash_index());
                    assert!(wave.hash_index().prefixes().is_empty());
                }
            }
        }
    }

    // 2. Multi-workgroup `> 65,535` workgroups (`N = 16,780,003`, `65,547` workgroups, AND
    // `N % 4 == 3`, `N % 8 == 3` unaligned tail!) across NVIDIA GB10, Mesa `lavapipe`, and `rayon` CPU!
    // Skip only inside the Khronos sync-validation child subprocess to keep layer-instrumented runs fast.
    if std::env::var_os(VALIDATION_CHILD_ENV).is_none() {
        let big_n = 16_780_003usize; // > 65,535 * 256 AND non-multiple of 4 and 8!
        let big_dyck: Vec<BicyclicDyck> = (0..big_n)
            .map(|i| match i % 3 {
                0 => BicyclicDyck::OPEN,
                1 => BicyclicDyck::CLOSE,
                _ => BicyclicDyck::OPEN,
            })
            .collect();
        let mut cpu_ref = big_dyck.clone();
        gpucc_vk::wave_batch::cpu_par_inclusive_scan_in_place(&mut cpu_ref, 4);
        assert_eq!(cpu_ref[big_n - 1], BicyclicDyck::new(0, 5_593_335));

        for (eng_name, eng) in &engines {
            if let Some(vk_eng) = eng.vulkan_engine() {
                let (vk_out, _) = vk_eng
                    .scan_bicyclic_dyck(&big_dyck, false, 1)
                    .unwrap_or_else(|e| panic!("{eng_name} >65535-wg scan failed: {e}"));
                assert_eq!(
                    vk_out, cpu_ref,
                    "{eng_name} mismatch on >65535-workgroup unaligned N={big_n}"
                );
            }
        }
    }
}

#[test]
fn trap5_khronos_validation_and_sync_hazard_clean_across_all_traps() {
    let _vk_guard = lock_vk_test();
    if std::env::var_os(VALIDATION_CHILD_ENV).is_some() {
        return;
    }
    if pure_sandbox() {
        eprintln!("[SKIP] Trap 5 Khronos validation child: GPUCC_PURE_SANDBOX is set");
        return;
    }
    if VulkanInstance::new().is_err() {
        eprintln!("[SKIP] Trap 5 Khronos validation child: no Vulkan 1.4 loader");
        return;
    }

    let exe = std::env::current_exe().expect("current_exe");
    let output = std::process::Command::new(exe)
        .args([
            "trap1_vulkan14_features_exact_c_abi_layout_and_stack_canary_probe",
            "trap2_use_after_dlclose_and_reverse_drop_order_torture",
            "trap4_tail_remainders_zero_1byte_multi_tile_and_over_65535_workgroups_parity",
            "--exact",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(VALIDATION_CHILD_ENV, "1")
        .env("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation")
        .env("VK_LAYER_VALIDATE_SYNC", "1")
        .env("VK_LAYER_REPORT_FLAGS", "info,warn,perf,error")
        .output()
        .expect("spawn Trap 5 Khronos validation child");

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
        output.status.success() && text.contains("test result: ok. 3 passed"),
        "Trap 5 Khronos validation child failed:\n{text}"
    );
}
