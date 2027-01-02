//! Selection, transport-specific scan grains, and coverage through the HAL.
use gpucc_algebra::{
    BicyclicDyck as Dyck, ComputeBackend, ProductBicyclic, cpu_exclusive_scan, cpu_inclusive_scan,
};
use gpucc_hal::{
    DeviceKind, GrainPolicy, GrainTable, HalConfig, HybridBackend, MemoryTransport::*,
    MemoryTransportPolicy as Policy, Route, SelectionEnv, WaveBackend, select_backend,
    select_backend_with,
};

#[test]
fn default_discovery_accepts_discrete_and_uses_resolved_grains() {
    let config = HalConfig::default();
    assert!(!config.require_coherent_unified_memory);
    assert_eq!(config.transport, Policy::Auto);
    assert_eq!(config.grain, GrainPolicy::MeasuredForDevice);
    assert_eq!(GrainTable::MEASURED_GB10, GrainTable::MEASURED_UMA_GB10);
    let staged = GrainTable {
        lex_endo16: 32_768,
        affine_align: 262_144,
        bicyclic: 524_288,
        product_bicyclic: 131_072,
        poly_hash: 131_072,
        euler: 262_144,
    };
    assert_eq!(GrainTable::MEASURED_DISCRETE_STAGED, staged);
    for kind in [DeviceKind::IntegratedGpu, DeviceKind::DiscreteGpu] {
        assert_eq!(
            GrainTable::measured_for_transport(kind, StagedDeviceLocal),
            staged
        );
        assert_eq!(
            GrainTable::measured_for_transport(kind, ZeroCopyUma),
            GrainTable::MEASURED_UMA_GB10
        );
    }
    for mode in [ZeroCopyUma, StagedDeviceLocal] {
        assert_eq!(
            GrainTable::measured_for_transport(DeviceKind::Cpu, mode),
            GrainTable::MEASURED_SOFTWARE_ICD
        );
    }
}

#[test]
fn sandbox_and_force_cpu_override_forced_staging() {
    for pure_sandbox in [false, true] {
        let env = SelectionEnv {
            pure_sandbox,
            force_cpu: !pure_sandbox,
            transport: Policy::ForceStagedDeviceLocal,
        };
        let hal = select_backend_with(HalConfig::default(), env);
        assert!(
            hal.cpu_reason()
                .unwrap()
                .contains(env.forbids_vulkan().unwrap())
        );
        assert_eq!(hal.memory_transport(), None);
        let wave = hal.gpu_parse_frontend(b"f(a+b);").unwrap();
        assert_eq!(wave.report.backend, WaveBackend::Cpu);
        assert_eq!(wave.report.queue_submits, 0);
        assert_eq!(hal.stats().gpu_dispatches, 0);
    }
}

#[test]
fn process_policy_explicit_overrides_and_warm_dispatch() {
    let env = SelectionEnv::from_process_env();
    let auto = select_backend();
    if env.forbids_vulkan().is_some() {
        assert_eq!(auto.memory_transport(), None);
        if env.pure_sandbox {
            let staged = HybridBackend::new(HalConfig {
                transport: Policy::ForceStagedDeviceLocal,
                ..HalConfig::default()
            });
            assert_eq!(staged.memory_transport(), None);
            assert!(
                staged
                    .cpu_reason()
                    .unwrap()
                    .contains(SelectionEnv::PURE_SANDBOX_VAR)
            );
        }
        return;
    }
    assert_eq!(env.transport, Policy::from_env().unwrap());
    let Some(probe) = auto.vulkan_device() else {
        // Also exercised in genuinely GPU-less builds without a sandbox flag.
        assert!(auto.cpu_reason().is_some());
        return;
    };
    let expected = env.transport.resolve(probe).unwrap();
    let direct = HybridBackend::new(HalConfig::default());
    assert_eq!(direct.memory_transport(), Some(expected));
    assert_eq!(auto.memory_transport(), Some(expected));
    assert_eq!(
        auto.wave_engine().unwrap().memory_transport(),
        Some(expected)
    );
    assert_eq!(
        *auto.grain(),
        GrainTable::measured_for_transport(probe.device_kind, expected)
    );

    let staged = select_backend_with(
        HalConfig::default(),
        SelectionEnv {
            transport: Policy::ForceStagedDeviceLocal,
            ..env
        },
    );
    assert_eq!(staged.memory_transport(), Some(StagedDeviceLocal));
    let engine = staged.vulkan_engine().unwrap();
    assert_eq!(engine.transport(), StagedDeviceLocal);
    if probe.has_coherent_cached_unified_memory() {
        let explicit = select_backend_with(
            HalConfig {
                transport: Policy::ForceZeroCopyUma,
                require_coherent_unified_memory: true,
                ..HalConfig::default()
            },
            SelectionEnv {
                transport: Policy::ForceStagedDeviceLocal,
                ..env
            },
        );
        assert_eq!(explicit.memory_transport(), Some(ZeroCopyUma));
        assert_eq!(
            explicit.wave_engine().unwrap().memory_transport(),
            Some(ZeroCopyUma)
        );
    }
    let n = GrainTable::MEASURED_DISCRETE_STAGED.product_bicyclic;
    if probe.device_kind.is_gpu() {
        assert_eq!(
            staged.planned_route::<ProductBicyclic>(n - 1),
            Route::CpuBelowGrain
        );
        assert_eq!(staged.planned_route::<ProductBicyclic>(n), Route::Gpu);
        let data = vec![ProductBicyclic([Dyck::OPEN, Dyck::CLOSE, Dyck::IDENTITY]); n];
        assert_eq!(staged.inclusive_scan(&data), cpu_inclusive_scan(&data));
        assert_eq!(staged.stats().gpu_scans(), 1);
    }
    // A wrapped engine retains its actual transport and fixed grain even when
    // the config and process would otherwise have selected a different tier.
    let hal = HybridBackend::with_wave_engine(
        staged.wave_engine().unwrap().clone(),
        HalConfig {
            transport: Policy::ForceZeroCopyUma,
            grain: GrainPolicy::all_zero(),
            ..HalConfig::default()
        },
    );
    assert_eq!(hal.memory_transport(), Some(StagedDeviceLocal));
    assert_eq!(*hal.grain(), GrainTable::ALL_ZERO);
    let src = b"kernel<T><<<g,b>>>(x + a*b);";
    let mut raw = engine.alloc_unified_buffer::<u8>(src.len()).unwrap();
    raw.copy_from_slice(src);
    let mut input = engine.alloc_unified_buffer::<Dyck>(257).unwrap();
    input.fill(Dyck::OPEN);
    let mut result = engine.alloc_unified_buffer::<Dyck>(258).unwrap();
    for round in 0..2 {
        result[257] = Dyck::CLOSE;
        let before = engine.transport_stats();
        assert_eq!(
            hal.scan_unified(&input, &mut result, false).unwrap(),
            WaveBackend::Vulkan
        );
        assert_eq!(&result[..257], cpu_inclusive_scan(&input));
        assert_eq!(result[257], Dyck::CLOSE);
        let tail = [result[256], result[257]];
        let expected = cpu_exclusive_scan(&result[..256]).0;
        assert_eq!(
            hal.scan_unified_in_place(&mut result, 256, true).unwrap(),
            WaveBackend::Vulkan
        );
        assert_eq!(&result[256..], &tail);
        assert_eq!(&result[..256], expected);
        let fused = hal.fused_frontend_multi_tu_wave(&[src]).unwrap();
        let parsed = hal.gpu_parse_frontend_zero_copy(&raw).unwrap();
        assert_eq!(fused.report.queue_submits, 1);
        assert_eq!(parsed.report.queue_submits, 1);
        assert_eq!(
            parsed.tu(0),
            gpucc_vk::cpu_parse_frontend_wave(&[src]).unwrap().tu(0)
        );
        let after = engine.transport_stats();
        assert_eq!(after.queue_submits - before.queue_submits, 4);
        if round == 1 {
            assert_eq!(
                before.device_arena_allocations,
                after.device_arena_allocations
            );
            assert_eq!(fused.report.unified_buffer_allocations, 0);
        }
    }
    assert!(hal.stats().gpu_dispatches > 0);
    assert_eq!(hal.stats().fused_gpu_waves, 2);
    assert!(hal.stats().last_gpu_error.is_none());
}

#[test]
fn empty_and_mixed_tus_keep_ranges_and_only_submit_live_work() {
    let env = SelectionEnv::from_process_env();
    let hal = select_backend_with(
        HalConfig {
            transport: Policy::ForceStagedDeviceLocal,
            grain: GrainPolicy::all_zero(),
            ..HalConfig::default()
        },
        env,
    );
    let cpu = HybridBackend::cpu_only(Default::default());
    let gpu = hal.is_vulkan();
    if env.forbids_vulkan().is_some() {
        assert!(!gpu);
    } else if select_backend().is_vulkan() {
        assert_eq!(hal.memory_transport(), Some(StagedDeviceLocal));
    }
    let cases: &[&[&[u8]]] = &[&[], &[b""], &[b"", b""], &[b"", b"int x;", b""]];
    for &tus in cases {
        let parsed = hal.gpu_parse_frontend_wave(tus).unwrap();
        let reference = cpu.gpu_parse_frontend_wave(tus).unwrap();
        let parse_live = gpu && tus.iter().any(|tu| !tu.is_empty());
        assert_eq!(parsed.report.queue_submits, u32::from(parse_live));
        assert_eq!(parsed.report.gpu_dispatches != 0, parse_live);
        assert_eq!(parsed.tu_count(), tus.len());
        for i in 0..tus.len() {
            assert_eq!(parsed.tu_range(i), reference.tu_range(i));
            assert_eq!(parsed.tu(i), reference.tu(i));
        }

        // Unlike parsing, fused lexing has a boundary slot between adjacent
        // TUs, even if neither contains a byte of source.
        let fused = hal.fused_frontend_multi_tu_wave(tus).unwrap();
        let reference = cpu.fused_frontend_multi_tu_wave(tus).unwrap();
        let flat = tus.iter().map(|tu| tu.len()).sum::<usize>() + tus.len().saturating_sub(1);
        assert_eq!(fused.report.flat_elements, flat);
        assert_eq!(fused.report.queue_submits, u32::from(gpu && flat != 0));
        assert_eq!(fused.to_all_tu_states(), reference.to_all_tu_states());
        assert_eq!(fused.all_tu_dyck(), reference.all_tu_dyck());
        assert_eq!(
            fused.hash_index().prefixes(),
            reference.hash_index().prefixes()
        );
    }
    assert_eq!(hal.stats().gpu_dispatches > 0, gpu);
    assert!(hal.stats().last_gpu_error.is_none());
}

#[test]
fn invalid_environment_has_an_actionable_cpu_reason() {
    const CHILD: &str = "GPUCC_HAL_INVALID_TRANSPORT_TEST";
    if SelectionEnv::from_process_env().forbids_vulkan().is_some() {
        return;
    }
    if std::env::var_os(CHILD).is_some() {
        let hal = select_backend();
        assert_eq!(hal.memory_transport(), None);
        assert!(
            hal.cpu_reason()
                .unwrap()
                .contains(SelectionEnv::TRANSPORT_VAR)
        );
        let explicit = HybridBackend::new(HalConfig {
            transport: Policy::ForceStagedDeviceLocal,
            ..HalConfig::default()
        });
        if let Some(reason) = explicit.cpu_reason() {
            assert!(!reason.contains(SelectionEnv::TRANSPORT_VAR), "{reason}");
        } else {
            assert_eq!(explicit.memory_transport(), Some(StagedDeviceLocal));
        }
        return;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "invalid_environment_has_an_actionable_cpu_reason",
        ])
        .env(CHILD, "1")
        .env(SelectionEnv::TRANSPORT_VAR, "bad-transport")
        .output()
        .unwrap();
    assert!(
        out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
        "{out:?}"
    );
}
