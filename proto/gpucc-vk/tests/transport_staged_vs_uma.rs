//! Exercise both transports on the same hardware. Transfer counts and sizes
//! matter: numerical parity alone can't distinguish a PCIe BDA scan from VRAM.
use gpucc_vk::device::VulkanInstance;
use gpucc_vk::monoid::{cpu_exclusive_scan, cpu_inclusive_scan, cpu_lex_cpp20_source_states};
use gpucc_vk::wave_batch::{AdaptiveWaveEngine, WaveEngineConfig, cpu_code_only_dyck_summaries};
use gpucc_vk::{
    BicyclicDyck as Dyck, BufferMemoryRole::*, FusedFrontendOptions, MemoryTransport::*,
    MemoryTransportPolicy as Policy, Monoid, PolyHashEndo64, TransportStats, VulkanComputeEngine,
    WaveBackend, cpu_parse_frontend_wave, vk,
};
use std::process::Command;
use vk::MemoryPropertyFlags as F;

#[test]
fn environment_aliases_and_invalid_policy() {
    // Never mutate the environment of a multithreaded test process.
    const EXPECT: &str = "GPUCC_TEST_TRANSPORT_POLICY";
    if let Ok(want) = std::env::var(EXPECT) {
        let result = Policy::from_env();
        if want == "error" {
            let message = result.unwrap_err();
            for key in [Policy::ENV_VAR, "auto", "uma", "staged"] {
                assert!(message.contains(key), "{message}");
            }
        } else {
            assert_eq!(format!("{:?}", result.unwrap()), want);
        }
        return;
    }
    for (value, expected) in [
        (None, "Auto"),
        (Some(""), "Auto"),
        (Some("AuTo"), "Auto"),
        (Some("UMA"), "ForceZeroCopyUma"),
        (Some("zero_copy"), "ForceZeroCopyUma"),
        (Some("ZeroCopy"), "ForceZeroCopyUma"),
        (Some("STAGED"), "ForceStagedDeviceLocal"),
        (Some("discrete"), "ForceStagedDeviceLocal"),
        (Some("Device_Local"), "ForceStagedDeviceLocal"),
        (Some("bar"), "error"),
    ] {
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", "environment_aliases_and_invalid_policy"])
            .env(EXPECT, expected)
            .env_remove(Policy::ENV_VAR);
        if let Some(value) = value {
            cmd.env(Policy::ENV_VAR, value);
        }
        let out = cmd.output().unwrap();
        assert!(
            out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
            "{value:?}: {out:?}"
        );
    }
}

#[test]
fn pure_sandbox_precedes_transport_and_driver_discovery() {
    // Gate B also runs on live hardware. A forced policy or bad environment
    // must not trigger driver discovery, even via the direct wave API.
    if std::env::var_os("GPUCC_PURE_SANDBOX").is_none() {
        let out = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "pure_sandbox_precedes_transport_and_driver_discovery",
            ])
            .env("GPUCC_PURE_SANDBOX", "1")
            .env(Policy::ENV_VAR, "invalid")
            .env("VULKAN_LIB", "/nonexistent/gpucc-libvulkan.so")
            .output()
            .unwrap();
        assert!(
            out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
            "{out:?}"
        );
        return;
    }
    for transport in [Policy::Auto, Policy::ForceStagedDeviceLocal] {
        let wave = AdaptiveWaveEngine::new(WaveEngineConfig {
            transport,
            ..WaveEngineConfig::default()
        });
        assert_eq!(wave.memory_transport(), None);
        assert!(
            wave.vulkan_unavailable_reason()
                .unwrap()
                .contains("GPUCC_PURE_SANDBOX")
        );
    }
}

fn memory_layout(types: &[(u32, F)]) -> vk::PhysicalDeviceMemoryProperties {
    let mut props = vk::PhysicalDeviceMemoryProperties {
        memory_type_count: types.len() as u32,
        ..Default::default()
    };
    for (ty, &(heap, flags)) in props.memory_types.iter_mut().zip(types) {
        ty.heap_index = heap;
        ty.property_flags = flags;
        props.memory_heap_count = props.memory_heap_count.max(heap + 1);
        if flags.contains(F::DEVICE_LOCAL) {
            props.memory_heaps[heap as usize].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
        }
    }
    props
}

#[test]
fn uncached_rebar_is_not_a_host_tier_and_ram_is_not_a_scratch_tier() {
    let dl = F::DEVICE_LOCAL;
    let host = F::HOST_VISIBLE | F::HOST_COHERENT;
    let ram = host | F::HOST_CACHED;
    let props = memory_layout(&[
        (0, dl | host),
        (0, dl),
        (1, ram),
        (1, host),
        (0, dl | F::PROTECTED),
        (0, dl | F::LAZILY_ALLOCATED),
        (0, dl | ram | F::DEVICE_COHERENT_AMD),
    ]);
    for role in [HostUpload, HostReadback] {
        assert_eq!(
            role.ranked_memory_candidates(&props, !0, StagedDeviceLocal),
            [2]
        );
        assert!(
            role.ranked_memory_candidates(&props, !4, StagedDeviceLocal)
                .is_empty()
        );
        assert!(
            role.ranked_memory_candidates(&props, !0, ZeroCopyUma)
                .is_empty()
        );
    }
    assert_eq!(
        DeviceScratch.ranked_memory_candidates(&props, !0, StagedDeviceLocal),
        [1, 0]
    );
    assert!(
        DeviceScratch
            .ranked_memory_candidates(&props, 0b1100, StagedDeviceLocal)
            .is_empty()
    );
}

#[test]
fn cached_bar_is_never_a_staging_retry_after_system_ram() {
    let ram = F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED;
    let props = memory_layout(&[(0, F::DEVICE_LOCAL), (0, ram | F::DEVICE_LOCAL), (1, ram)]);
    for role in [HostUpload, HostReadback] {
        assert_eq!(
            role.ranked_memory_candidates(&props, !0, StagedDeviceLocal),
            [2]
        );
        // Excluding system RAM via memoryTypeBits doesn't change the topology.
        assert!(
            role.ranked_memory_candidates(&props, 0b010, StagedDeviceLocal)
                .is_empty()
        );
        assert_eq!(role.ranked_memory_candidates(&props, !0, ZeroCopyUma), [1]);
    }
}

#[test]
fn forced_staging_on_uma_with_or_without_a_separate_carveout() {
    let dl = F::DEVICE_LOCAL;
    let unified = dl | F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED;
    for props in [
        memory_layout(&[(0, unified)]),
        memory_layout(&[(0, unified), (1, dl)]),
    ] {
        for role in [HostUpload, HostReadback] {
            assert_eq!(
                role.ranked_memory_candidates(&props, !0, StagedDeviceLocal),
                [0]
            );
            assert_eq!(role.ranked_memory_candidates(&props, !0, ZeroCopyUma), [0]);
            assert!(
                role.ranked_memory_candidates(&props, 0, StagedDeviceLocal)
                    .is_empty()
            );
        }
        let scratch = DeviceScratch.ranked_memory_candidates(&props, !0, StagedDeviceLocal);
        if props.memory_heap_count == 1 {
            assert_eq!(scratch, [0]);
        } else {
            assert_eq!(scratch, [1, 0]);
        }
        assert!(
            DeviceScratch
                .ranked_memory_candidates(&props, 0, StagedDeviceLocal)
                .is_empty()
        );
    }
}

fn transfers(
    e: &VulkanComputeEngine,
    before: TransportStats,
    upload: &[usize],
    readback: &[usize],
) {
    let after = e.transport_stats();
    let (up, down) = match e.transport() {
        ZeroCopyUma => (&[][..], &[][..]),
        StagedDeviceLocal => (upload, readback),
    };
    assert_eq!(after.queue_submits - before.queue_submits, 1);
    assert_eq!(after.upload_copies - before.upload_copies, up.len() as u64);
    assert_eq!(
        after.readback_copies - before.readback_copies,
        down.len() as u64
    );
    assert_eq!(
        after.upload_bytes - before.upload_bytes,
        up.iter().sum::<usize>() as u64
    );
    assert_eq!(
        after.readback_bytes - before.readback_bytes,
        down.iter().sum::<usize>() as u64
    );
}

fn scans(e: &VulkanComputeEngine) {
    // This fits usize, but not a device buffer or any available heap. Do
    // not rely on an invalid vkCreateBuffer/vkAllocateMemory returning OOM.
    let oversized = (isize::MAX as usize) & !255;
    assert!(
        e.alloc_bda_buffer_with_role(oversized, DeviceScratch)
            .is_err()
    );
    let scratch = e.alloc_bda_buffer_with_role(17, DeviceScratch).unwrap();
    assert!(!scratch.is_mapped());
    assert!(scratch.read_vec::<u32>(1).is_err());
    for role in [HostUpload, HostReadback] {
        let buf = e.alloc_bda_buffer_with_role(17, role).unwrap();
        assert!(buf.is_mapped() && buf.is_host_cached);
    }
    let n = 65_537;
    let data: Vec<_> = (0..n)
        .map(|i| if i % 3 == 0 { Dyck::CLOSE } else { Dyck::OPEN })
        .collect();
    let bytes = size_of_val(data.as_slice());
    let mut src = e.alloc_unified_buffer::<Dyck>(n).unwrap();
    let mut dst = e.alloc_unified_buffer::<Dyck>(n + 1).unwrap();
    src.copy_from_slice(&data);
    dst[n] = Dyck::CLOSE;
    let before = e.transport_stats();
    let repeats = if e.transport() == StagedDeviceLocal {
        3
    } else {
        1
    };
    let (actual, _) = e.scan_staged(&data, true, repeats).unwrap();
    assert_eq!(actual, cpu_exclusive_scan(&data).0);
    transfers(e, before, &[bytes], &[bytes]);
    let warm = e.transport_stats();
    e.scan_inclusive_zero_copy(&src, &mut dst).unwrap();
    assert_eq!(src.as_slice(), data);
    assert_eq!(&dst[..n], cpu_inclusive_scan(&data));
    assert_eq!(dst[n], Dyck::CLOSE);
    transfers(e, warm, &[bytes], &[bytes]);
    let before = e.transport_stats();
    e.scan_exclusive_in_place_zero_copy(&mut src, n - 2)
        .unwrap();
    assert_eq!(&src[..n - 2], &actual[..n - 2]);
    assert_eq!(&src[n - 2..], &data[n - 2..]);
    let prefix = (n - 2) * size_of::<Dyck>();
    transfers(e, before, &[prefix], &[prefix]);
    let done = e.transport_stats();
    assert_eq!(warm.device_arena_allocations, done.device_arena_allocations);
    assert!(e.scan_inclusive_zero_copy(&dst, &mut src).is_err());
    let empty = e.alloc_unified_buffer::<Dyck>(0).unwrap();
    e.scan_inclusive_zero_copy(&empty, &mut dst).unwrap();
    e.scan_inclusive_in_place_zero_copy(&mut src, 0).unwrap();
    assert_eq!(dst[n], Dyck::CLOSE);
    assert_eq!(&src[n - 2..], &data[n - 2..]);
    assert_eq!(e.transport_stats(), done);
}

fn fused(e: &VulkanComputeEngine, text: &[u8]) {
    let n = text.len();
    let padded = n.next_multiple_of(4);
    let mut raw = e.alloc_unified_buffer::<u8>(n).unwrap();
    let mut meta = e.alloc_unified_buffer::<u32>(5).unwrap();
    let mut sums = e.alloc_unified_buffer::<u32>(14).unwrap();
    let mut states = e.alloc_unified_buffer::<u8>(n + 7).unwrap();
    let mut hashes = e.alloc_unified_buffer::<PolyHashEndo64>(n + 2).unwrap();
    raw.copy_from_slice(text);
    meta[1] = n as u32;
    let expected = cpu_lex_cpp20_source_states(text);
    let d = cpu_code_only_dyck_summaries(text, &expected);
    let sentinel = PolyHashEndo64 { mul: 3, hash: 7 };
    for options in [FusedFrontendOptions::FULL, FusedFrontendOptions::LEX_DYCK] {
        hashes.fill(sentinel);
        states.fill(0xba);
        sums.fill(42);
        let before = e.transport_stats();
        let with_hash = options.compute_hash_index;
        e.submit_fused_multi_tu_frontend_zero_copy_with_options(
            &raw,
            &meta,
            &mut states,
            &mut sums,
            with_hash.then_some(&mut hashes),
            n as u32,
            1,
            n as u32,
            options,
        )
        .unwrap();
        let mut up = vec![padded, 12, 48];
        if n != padded {
            up.push(4); // RMW of the final state word
        }
        let mut down = vec![n, 48];
        if with_hash {
            up.push(16);
            down.push(16 * (n + 1));
            let mut h = PolyHashEndo64::IDENTITY;
            assert_eq!(hashes[0], h);
            for (i, &b) in text.iter().enumerate() {
                h = h.combine(&PolyHashEndo64::from_byte(b));
                assert_eq!(hashes[i + 1], h);
            }
        } else {
            assert!(hashes.iter().all(|&x| x == sentinel));
        }
        if n == 0 {
            assert_eq!(e.transport_stats(), before);
        } else {
            transfers(e, before, &up, &down);
        }
        assert_eq!(hashes[n + 1], sentinel);
        assert_eq!(&states[..n], expected);
        assert_eq!(&states[n..], &[0xba; 7]);
        for (lane, expected) in sums.chunks_exact(4).zip([d.braces, d.parens, d.brackets]) {
            assert_eq!(
                lane,
                [
                    expected.unmatched_closes,
                    expected.unmatched_opens,
                    expected.max_depth,
                    0
                ]
            );
        }
        assert_eq!(&sums[12..], &[42; 2]);
    }
}

fn parse(e: &VulkanComputeEngine, tus: &[&[u8]]) {
    let expected = cpu_parse_frontend_wave(tus).unwrap();
    let raw: Vec<_> = tus
        .iter()
        .map(|tu| {
            let mut buf = e.alloc_unified_buffer::<u8>(tu.len()).unwrap();
            buf.copy_from_slice(tu);
            buf
        })
        .collect();
    let n = expected.report.source_bytes;
    let counts = 32 * (tus.len() + 1);
    let down = [counts, 16 * n, 4 * n, 4 * n, 4 * n, 16 * n];
    for separate in [true, false] {
        let before = e.transport_stats();
        let mut up = vec![counts];
        let actual = if separate {
            up.extend(
                tus.iter()
                    .filter(|tu| !tu.is_empty())
                    .map(|tu| tu.len().next_multiple_of(4)),
            );
            e.gpu_parse_frontend_wave_zero_copy(&raw.iter().collect::<Vec<_>>())
                .unwrap()
        } else {
            up.push(tus.iter().map(|tu| tu.len().next_multiple_of(16)).sum());
            e.gpu_parse_frontend_wave(tus).unwrap()
        };
        assert_eq!(actual.report.backend, WaveBackend::Vulkan);
        assert_eq!(actual.tu_count(), tus.len());
        assert_eq!(actual.report.token_count, expected.report.token_count);
        if n == 0 {
            assert_eq!(actual.report.queue_submits, 0);
            assert_eq!(actual.report.gpu_dispatches, 0);
            assert_eq!(e.transport_stats(), before);
        } else {
            transfers(e, before, &up, &down);
            assert_eq!(actual.report.queue_submits, 1);
            assert!(actual.report.gpu_dispatches > 14);
        }
        assert!(actual.tokens.unified().unwrap().is_host_cached());
        for i in 0..tus.len() {
            assert_eq!(actual.tu_range(i), expected.tu_range(i));
            assert_eq!(actual.tu(i), expected.tu(i));
            assert_eq!(raw[i].as_slice(), tus[i]);
        }
        if !separate {
            assert_eq!(
                before.device_arena_allocations,
                e.transport_stats().device_arena_allocations
            );
        }
    }
}

#[test]
fn one_submit_edge_copies_only_under_sync_validation() {
    if std::env::var_os("GPUCC_PURE_SANDBOX").is_some() {
        return;
    }
    const CHILD: &str = "GPUCC_VK_TRANSPORT_VALIDATION_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let out = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "one_submit_edge_copies_only_under_sync_validation",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation")
            .env("VK_LAYER_VALIDATE_SYNC", "1")
            .env("VK_LAYER_REPORT_FLAGS", "info,warn,perf,error")
            .output()
            .unwrap();
        let text = format!(
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(out.status.success() && text.contains("1 passed"), "{text}");
        if std::path::Path::new("/dev/nvidia0").exists()
            && ["VULKAN_LIB", "VK_DRIVER_FILES", "VK_ICD_FILENAMES"]
                .iter()
                .all(|key| std::env::var_os(key).is_none())
        {
            assert!(text.contains("transport tested: NVIDIA"), "{text}");
            assert!(text.contains("transport tested: llvmpipe"), "{text}");
        }
        if text.contains("transport tested:") {
            for finding in [
                "Validation Error",
                "Validation Warning",
                "Validation Performance Warning",
                "VUID-",
                "SYNC-HAZARD",
            ] {
                assert!(!text.contains(finding), "{text}");
            }
            if std::env::var_os("VK_LAYER_PATH").is_some()
                || text.contains("Current Validation Enabled")
            {
                assert!(text.contains("- Synchronization"), "{text}");
                println!("Khronos core + sync validation: 0 findings");
            }
            for line in text
                .lines()
                .filter(|line| line.contains("transport tested:"))
            {
                println!("{line}");
            }
        }
        return;
    }
    let Ok(inst) = VulkanInstance::new() else {
        return;
    };
    let mut seen = std::collections::HashSet::new();
    for probe in inst.probe_devices().unwrap() {
        if !probe.supports_gpucc_bda_compute() || !seen.insert((probe.vendor_id, probe.device_id)) {
            continue;
        }
        let mut discrete = probe.clone();
        discrete.has_coherent_cached_unified_memory = false;
        assert_eq!(Policy::Auto.resolve(&discrete).unwrap(), StagedDeviceLocal);
        assert!(
            VulkanComputeEngine::new_with_transport(&inst, &discrete, Policy::ForceZeroCopyUma)
                .is_err()
        );
        // Keep the real physical-device handle, but hide the UMA capability:
        // Auto must take the same staged route without a force flag.
        let fallback =
            VulkanComputeEngine::new_with_transport(&inst, &discrete, Policy::Auto).unwrap();
        assert_eq!(fallback.transport(), StagedDeviceLocal);
        let one = [Dyck::OPEN];
        assert_eq!(fallback.scan_staged(&one, false, 1).unwrap().0, one);
        transfers(
            &fallback,
            TransportStats::default(),
            &[size_of::<Dyck>()],
            &[size_of::<Dyck>()],
        );
        drop(fallback);
        let mut policies = vec![(Policy::ForceStagedDeviceLocal, StagedDeviceLocal)];
        if probe.has_coherent_cached_unified_memory() {
            assert_eq!(Policy::Auto.resolve(&probe).unwrap(), ZeroCopyUma);
            policies.push((Policy::ForceZeroCopyUma, ZeroCopyUma));
        }
        for (policy, transport) in policies {
            let e = VulkanComputeEngine::new_with_transport(&inst, &probe, policy).unwrap();
            assert_eq!(e.transport(), transport);
            scans(&e);
            let text = b"int f(){return x[2];}";
            for n in [text.len(), 4, 3, 2, 1, 0] {
                fused(&e, &text[..n]);
            }
            // Seed the input arena's first words with nonzero bytes, then
            // reuse it for 1-, 15- and 17-byte mapped sources with empty gaps.
            let long = b"foo<A<B>>(x + y * z); ".repeat(40);
            parse(&e, &[&long, b"", b"a\\\nb;", b"f<<<x,y>>>(z);"]);
            let warm = e.transport_stats().device_arena_allocations;
            parse(
                &e,
                &[
                    b"",
                    b"x",
                    b"",
                    b"int y = m[n+1];",
                    b"f(g(a + 1), b+c);",
                    b"",
                ],
            );
            parse(&e, &[]);
            parse(&e, &[b"", b""]);
            parse(&e, &[b"", b"int x;", b""]);
            assert_eq!(e.transport_stats().device_arena_allocations, warm);
            println!(
                "transport tested: {} Vulkan {} {:?} {:?}",
                probe.device_name,
                probe.api_version_string(),
                transport,
                e.transport_stats()
            );
        }
    }
}
