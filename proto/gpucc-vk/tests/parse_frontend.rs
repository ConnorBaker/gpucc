use gpucc_algebra::{AnsvKey, MinAnsvKey, Monoid};
use gpucc_vk::{
    GpuExprNode, GpuMinAnsvKey, GpuToken, WaveBackend, cpu_parse_frontend_wave,
    wave_batch::AdaptiveWaveEngine,
};

#[test]
fn wire_abi_and_total_key_identity() {
    fn pod<T: gpucc_vk::BdaPod>() {
        assert_eq!(size_of::<T>(), 16);
    }
    pod::<GpuToken>();
    pod::<GpuExprNode>();
    pod::<gpucc_vk::MinAnsvKey>();
    pod::<gpucc_algebra::frontend::MinAnsvKey>();
    let max = MinAnsvKey(Some(AnsvKey {
        depth: u32::MAX,
        prec: u8::MAX,
        tie: u32::MAX,
        index: u32::MAX,
    }));
    let gpu = GpuMinAnsvKey::from(max);
    assert_eq!(MinAnsvKey::from(gpu), max);
    let id = GpuMinAnsvKey::identity();
    assert_ne!(gpu, id);
    assert_eq!(id.combine(&gpu), gpu);
    assert_eq!(MinAnsvKey::from(id), MinAnsvKey(None));
}

#[test]
fn parse_zero_copy() {
    if std::env::var_os("GPUCC_PURE_SANDBOX").is_some() {
        return;
    }
    let wave = AdaptiveWaveEngine::auto();
    let Some(e) = wave.vulkan_engine() else {
        return;
    };
    let src = b"kernel<T><<<grid, block>>>(a, b + c * d); A<B<C<(1 > 0)>>> e; static_cast<T>(x)";
    let mut raw = e.alloc_unified_buffer::<u8>(src.len()).unwrap();
    raw.copy_from_slice(src);
    let empty = e.alloc_unified_buffer::<u8>(0).unwrap();
    let other = AdaptiveWaveEngine::auto();
    assert!(
        other
            .vulkan_engine()
            .unwrap()
            .gpu_parse_frontend_zero_copy(&raw)
            .is_err()
    );
    let parsed = e
        .gpu_parse_frontend_wave_zero_copy(&[&raw, &empty, &raw])
        .unwrap();
    println!("{} {:?}", e.probe.device_name, parsed.report);
    assert_eq!(parsed.report.backend, WaveBackend::Vulkan);
    assert!(parsed.report.gpu_dispatches > 0);
    assert_eq!(parsed.report.queue_submits, 1);
    let cpu = cpu_parse_frontend_wave(&[src, b"", src]).unwrap();
    drop((raw, empty, wave));
    for i in 0..3 {
        assert_eq!(parsed.tu(i), cpu.tu(i));
    }
    assert_eq!(parsed.tu(0).unwrap().match_idx[1], 3);
}
