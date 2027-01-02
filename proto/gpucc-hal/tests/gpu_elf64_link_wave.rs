use gpucc_algebra::ParallelCpuBackend;
use gpucc_hal::{
    EM_AARCH64, EM_X86_64, HybridBackend, LinkInput, LinkRank, LinkReloc, LinkSection, LinkSymbol,
    MemoryTransport, SelectionEnv, WaveBackend, cpu_link_elf64_wave, select_backend,
};

#[test]
fn single_submit_and_cpu_routes() {
    let hal = select_backend();
    let gpu = hal.vulkan_engine().is_some_and(|e| e.supports_elf64_link());
    if SelectionEnv::from_process_env().forbids_vulkan().is_some() {
        assert!(!hal.is_vulkan());
    } else if std::path::Path::new("/dev/nvidia0").exists()
        && ["VULKAN_LIB", "VK_DRIVER_FILES", "VK_ICD_FILENAMES"]
            .iter()
            .all(|k| std::env::var_os(k).is_none())
    {
        assert!(gpu, "hardware GPU expected: {:?}", hal.cpu_reason());
        assert!(hal.vulkan_device().unwrap().device_name.contains("NVIDIA"));
    }
    if gpu && std::env::var("GPUCC_VK_TRANSPORT").as_deref() == Ok("staged") {
        assert_eq!(
            hal.memory_transport(),
            Some(MemoryTransport::StagedDeviceLocal)
        );
    }
    let cpu = HybridBackend::cpu_only(ParallelCpuBackend::default());
    for (machine, kind) in [(EM_AARCH64, 283), (EM_X86_64, 2)] {
        let input = LinkInput {
            machine,
            base_vma: 0x1234_0000,
            output_size: 16,
            strtab: b"callme\0callme",
            payload: &[0, 0, 0, 0x94, 0x90, 0xc3, 0, 0],
            sections: &[LinkSection::new(0, 5, 4), LinkSection::new(5, 3, 8)],
            symbols: &[
                LinkSymbol {
                    name_len: 6,
                    rank: LinkRank::Undefined,
                    ..Default::default()
                },
                LinkSymbol {
                    name_offset: 7,
                    name_len: 6,
                    section: 1,
                    rank: LinkRank::StrongDef,
                    ..Default::default()
                },
            ],
            relocs: &[LinkReloc {
                kind,
                ..Default::default()
            }],
        };
        let want = cpu_link_elf64_wave(&input).unwrap();
        assert_eq!(want.status, None);
        assert_eq!(want.symbols[0].value, 0x1234_0008);
        assert_eq!(
            &want.output[..4],
            &if machine == EM_AARCH64 {
                0x9400_0002u32
            } else {
                8
            }
            .to_le_bytes()
        );
        for (backend, use_gpu) in [(&cpu, false), (&hal, gpu)] {
            let before = backend.stats();
            let got = backend.gpu_link_elf64_wave(&input).unwrap();
            let after = backend.stats();
            assert_eq!(&*got.output, &*want.output);
            assert_eq!(&*got.symbols, &*want.symbols);
            assert_eq!(&*got.sections, &*want.sections);
            assert_eq!(got.status, want.status);
            assert_eq!(got.report.used_bytes, 11);
            assert_eq!(
                got.report.backend,
                if use_gpu {
                    WaveBackend::Vulkan
                } else {
                    WaveBackend::Cpu
                }
            );
            assert_eq!(got.report.queue_submits, u32::from(use_gpu));
            assert_eq!(got.report.gpu_dispatches, if use_gpu { 10 } else { 0 });
            assert_eq!(
                after.gpu_dispatches - before.gpu_dispatches,
                got.report.gpu_dispatches
            );
            println!(
                "ELF64 HAL {:?} {:?}",
                backend.memory_transport(),
                got.report
            );
        }
    }
}

/// Release-mode calibration. Time complete resident waves (queue submit to
/// fence, including edge DMA), and separately report end-to-end API time.
#[test]
#[ignore = "hardware throughput measurement"]
fn linker_throughput() {
    let backend = select_backend();
    let probe = backend.vulkan_device().expect("live Vulkan device");
    const COUNT: u32 = 65536;
    const BYTES: u32 = 256;
    let mut strtab = Vec::new();
    let mut symbols = Vec::new();
    let mut sections = Vec::new();
    let mut relocs = Vec::new();
    for i in 0..COUNT {
        let name = format!("symbol_{i:08x}");
        let sym = LinkSymbol {
            name_offset: strtab.len() as u32,
            name_len: name.len() as u32,
            obj_id: i,
            rank: LinkRank::Undefined,
            ..Default::default()
        };
        strtab.extend_from_slice(name.as_bytes());
        symbols.push(sym);
        symbols.push(LinkSymbol {
            rank: LinkRank::StrongDef,
            section: i,
            ..sym
        });
        sections.push(LinkSection::new(i * BYTES, BYTES, 16));
        for offset in [1, 6] {
            relocs.push(LinkReloc {
                section: i,
                offset,
                symbol: 2 * ((i + 1) % COUNT),
                kind: 2,
                addend: -4,
                ..Default::default()
            });
        }
    }
    let payload = [0xe8; BYTES as usize].repeat(COUNT as usize);
    let input = LinkInput {
        machine: EM_X86_64,
        base_vma: 0x1_0000_0000,
        output_size: COUNT * BYTES,
        strtab: &strtab,
        symbols: &symbols,
        sections: &sections,
        payload: &payload,
        relocs: &relocs,
    };
    let mut timings = Vec::new();
    let mut wall = Vec::new();
    let before = backend.stats();
    for i in 0..14 {
        let wave = backend.gpu_link_elf64_wave(&input).unwrap();
        assert_eq!(wave.status, None);
        assert_eq!(wave.report.queue_submits, 1);
        assert_eq!(wave.report.used_bytes, input.output_size);
        assert_eq!(wave.symbols[1].value, input.base_vma);
        assert_eq!(wave.output[1], 251);
        if i == 0 {
            let reference = cpu_link_elf64_wave(&input).unwrap();
            assert!(*wave.output == *reference.output);
            assert!(*wave.symbols == *reference.symbols);
            assert!(*wave.sections == *reference.sections);
        }
        if i >= 3 {
            timings.push(wave.report.compute_time);
            wall.push(wave.report.wall_time);
        }
    }
    timings.sort();
    wall.sort();
    let median = timings[5].as_secs_f64();
    let rate = |units: usize| units as f64 / median / 1e6;
    let dispatches = (backend.stats().gpu_dispatches - before.gpu_dispatches) / 14;
    assert!(dispatches > 0);
    println!(
        "{} {:?}: {dispatches} dispatches, 1 submit, median of 11 queue-fence {:?} = {:.1} payload MB/s, {:.2} M sym/s, {:.2} M reloc/s; wall {:?} = {:.1} MB/s",
        probe.device_name,
        backend.memory_transport(),
        timings[5],
        rate(payload.len()),
        rate(symbols.len()),
        rate(relocs.len()),
        wall[5],
        payload.len() as f64 / wall[5].as_secs_f64() / 1e6
    );
}
