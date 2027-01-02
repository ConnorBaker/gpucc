use gpucc_vk::{
    spirv_emit::validate_spirv_vulkan14,
    spirv_link::{LinkStage, emit_link_spirv},
};
#[test]
fn validate_link_modules() {
    for stage in LinkStage::ALL {
        let words = emit_link_spirv(stage);
        assert_eq!(words[1], 0x00010600);
        let mut insts = &words[5..];
        let (mut bda_vulkan, mut local_size) = (false, false);
        while !insts.is_empty() {
            let (op, rest) = insts.split_at((insts[0] >> 16) as usize);
            match op[0] as u16 {
                14 => bda_vulkan = op[1..] == [5348, 3], // PhysicalStorageBuffer64 Vulkan
                16 if op[2] == 17 => local_size = op[3..] == [256, 1, 1],
                _ => (),
            }
            insts = rest;
        }
        assert!(bda_vulkan && local_size, "{stage:?}");
        if std::env::var_os("GPUCC_PURE_SANDBOX").is_none() {
            println!(
                "{stage:?}: {}",
                validate_spirv_vulkan14(&words).unwrap_or_else(|e| panic!("{stage:?}: {e}"))
            );
        }
    }
}

use LinkError::*;
use LinkRank::*;
use gpucc_vk::{device::VulkanInstance, *};

fn symbol(name_offset: u32, rank: LinkRank, obj_id: u32, value: u64) -> LinkSymbol {
    LinkSymbol {
        name_offset,
        name_len: 2,
        rank,
        obj_id,
        value,
        ..Default::default()
    }
}
fn reloc(kind: u32, offset: u32, symbol: u32) -> LinkReloc {
    LinkReloc {
        kind,
        offset,
        symbol,
        ..Default::default()
    }
}
fn check(engine: Option<&VulkanComputeEngine>, input: LinkInput<'_>) -> LinkWave {
    let cpu = cpu_link_elf64_wave(&input).unwrap();
    let Some(engine) = engine else {
        return cpu;
    };
    let before = engine.transport_stats();
    let gpu = engine.gpu_link_elf64_wave(&input).unwrap();
    let after = engine.transport_stats();
    assert_eq!(gpu.report.backend, WaveBackend::Vulkan);
    assert_eq!(gpu.report.queue_submits, 1);
    assert_eq!(after.queue_submits - before.queue_submits, 1);
    assert!(gpu.report.gpu_dispatches > 0);
    assert_eq!(gpu.status, cpu.status);
    assert_eq!(gpu.report.used_bytes, cpu.report.used_bytes);
    let in_bytes = [
        size_of_val(input.symbols),
        input.strtab.len(),
        size_of_val(input.sections),
        input.payload.len(),
        size_of_val(input.relocs),
    ]
    .map(|len| len.next_multiple_of(16))
    .into_iter()
    .sum::<usize>() as u64;
    let out = [
        size_of_val(&*gpu.symbols),
        size_of_val(&*gpu.sections),
        gpu.output.len(),
        16,
    ];
    let staged = u64::from(engine.transport() == MemoryTransport::StagedDeviceLocal);
    assert_eq!(
        after.upload_copies - before.upload_copies,
        staged * u64::from(in_bytes != 0)
    );
    assert_eq!(after.upload_bytes - before.upload_bytes, staged * in_bytes);
    assert_eq!(
        after.readback_copies - before.readback_copies,
        staged * out.iter().filter(|&&x| x != 0).count() as u64
    );
    assert_eq!(
        after.readback_bytes - before.readback_bytes,
        staged * out.into_iter().sum::<usize>() as u64
    );
    assert!(gpu.output.unified().unwrap().is_host_cached());
    if staged == 0 {
        assert!(gpu.output.unified().unwrap().is_zero_copy_coherent_cached());
    }
    fn same<T: std::fmt::Debug + PartialEq>(name: &str, want: &[T], got: &[T]) {
        assert_eq!(want.len(), got.len());
        if let Some(i) = want.iter().zip(got).position(|(a, b)| a != b) {
            panic!("{name}[{i}]: wanted {:?}, got {:?}", want[i], got[i]);
        }
    }
    same("layout", &cpu.sections, &gpu.sections);
    same("resolved", &cpu.symbols, &gpu.symbols);
    same("image", &cpu.output, &gpu.output);
    gpu
}
fn collisions(engine: Option<&VulkanComputeEngine>) {
    let names = b"_bccBxyuvbc";
    // Both hashes collide, not just the table index. Descriptor 4 uses
    // different storage for the same bytes as descriptor 0.
    let mut symbols = vec![
        symbol(1, Undefined, 9, 0),
        symbol(3, StrongDef, 88, 200),
        symbol(5, StrongDef, 77, 100),
        symbol(5, StrongDef, 3, 101),
        symbol(9, StrongDef, u32::MAX, 42),
        symbol(5, StrongDef, 3, 102),
        symbol(5, StrongDef, 4, 103),
        symbol(7, CommonDef, u32::MAX, 99),
        symbol(7, CommonDef, 5, 17),
        symbol(7, WeakDef, 0, 1),
    ];
    symbols[7].size = 1 << 50;
    symbols[8].size = 1 << 31;
    symbols[8].align = 8192;
    symbols[9].size = u64::MAX;
    for i in 0..2048 {
        symbols.push(symbol(5, StrongDef, u32::MAX - i, 0));
        symbols.push(symbol(3, WeakDef, i, 0));
    }
    let input = LinkInput {
        machine: EM_X86_64,
        strtab: names,
        symbols: &symbols,
        ..Default::default()
    };
    for _ in 0..3 {
        let got = check(engine, input);
        let s = &got.symbols;
        assert_eq!(s[0].gnu_hash, 5863242);
        assert_eq!(s[0].secondary_hash, 5861060);
        assert_eq!(
            (s[0].gnu_hash, s[0].secondary_hash),
            (s[1].gnu_hash, s[1].secondary_hash)
        );
        assert_eq!(
            (s[0].winner, s[0].value, s[1].winner, s[1].value),
            (4, 42, 1, 200)
        );
        assert_eq!(
            (
                s[2].rank(),
                s[2].winner,
                s[2].second_strong,
                s[2].min2_obj_id
            ),
            (DuplicateError, 3, 5, 3)
        );
        assert_eq!(
            (s[7].rank(), s[7].winner, s[7].obj_id, s[7].size, s[7].align),
            (CommonDef, 8, 5, 1 << 50, 8192)
        );
        assert_eq!(
            got.status,
            Some(LinkDiagnostic {
                index: 2,
                row: LinkRow::Symbol,
                error: DuplicateStrong
            })
        );
    }
}
fn calls(engine: Option<&VulkanComputeEngine>) {
    let count = 8195;
    let data = [0xe8, 0xff, 0x54, 0xff, 0xff].repeat(count);
    let refs: Vec<_> = (0..count)
        .map(|i| LinkReloc {
            addend: -4,
            ..reloc(2, (5 * i + 1) as u32, 0)
        })
        .collect();
    let symbols = [
        symbol(0, Undefined, 1, 0),
        LinkSymbol {
            section: 0,
            ..symbol(2, StrongDef, 2, 0)
        },
    ];
    let input = LinkInput {
        machine: EM_X86_64,
        strtab: b"aaaa",
        base_vma: 0x1_0000_0000,
        symbols: &symbols,
        sections: &[LinkSection::new(0, data.len() as u32, 1)],
        payload: &data,
        output_size: data.len() as u32,
        relocs: &refs,
    };
    for _ in 0..4 {
        let got = check(engine, input);
        assert_eq!(got.status, None);
        for (i, call) in got.output.chunks_exact(5).enumerate() {
            assert_eq!(call[0], 0xe8);
            assert_eq!(&call[1..], &(-5 * (i as i32 + 1)).to_le_bytes());
        }
    }
}
fn exercise(engine: Option<&VulkanComputeEngine>) {
    check(
        engine,
        LinkInput {
            machine: EM_AARCH64,
            ..Default::default()
        },
    );
    collisions(engine);
    calls(engine);
    mixed_layout(engine);
    arm(engine);
    arm_wrap_and_weak(engine);
    weak_addends(engine);
    tiny_columns(engine);
    x86(engine);
    diagnostics(engine);
    ranks(engine);
    long_names(engine);
}
#[test]
fn link_reference() {
    exercise(None);
}

#[test]
fn live_waves() {
    if std::env::var_os("GPUCC_PURE_SANDBOX").is_some() {
        return;
    }
    const CHILD: &str = "GPUCC_ELF64_VALIDATION_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "live_waves", "--nocapture"])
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
            assert!(text.contains("ELF64 wave: NVIDIA"), "{text}");
            assert!(text.contains("ELF64 wave: llvmpipe"), "{text}");
        }
        for finding in [
            "Validation Error",
            "Validation Warning",
            "Validation Performance Warning",
            "VUID-",
            "SYNC-HAZARD",
        ] {
            assert!(!text.contains(finding), "{text}");
        }
        if text.contains("ELF64 wave:")
            && (std::env::var_os("VK_LAYER_PATH").is_some()
                || text.contains("Current Validation Enabled"))
        {
            assert!(text.contains("- Synchronization"), "{text}");
            println!("ELF64: Khronos core + synchronization validation active, 0 findings");
        }
        for line in text.lines().filter(|s| s.contains("ELF64 wave:")) {
            println!("{line}");
        }
        return;
    }
    let Ok(inst) = VulkanInstance::new() else {
        return;
    };
    let mut seen = std::collections::HashSet::new();
    for mut probe in inst.probe_devices().unwrap() {
        if !probe.supports_gpucc_bda_compute() || !seen.insert((probe.vendor_id, probe.device_id)) {
            continue;
        }
        // Exercise padded 2D workgroup grids without allocating 16M records.
        probe.max_compute_work_group_count[0] = 7;
        let engine = VulkanComputeEngine::new(&inst, &probe).unwrap();
        if engine.supports_elf64_link() {
            println!(
                "ELF64 wave: {} Vulkan {} {:?}",
                probe.device_name,
                probe.api_version_string(),
                engine.transport()
            );
            exercise(Some(&engine));
        }
    }
}

fn mixed_layout(engine: Option<&VulkanComputeEngine>) {
    let payload: Vec<u8> = (0..128).map(|i| (23 * i + 7) as u8).collect();
    // More than 256^2 rows: two spine levels, 2D grids, odd input and output
    // addresses, a nonaligned base above 4 GiB, zero-size, dead and NOBITS.
    let rows: Vec<_> = (0..65_549u32)
        .map(|i| {
            let mut s = LinkSection::new(
                if i % 19 == 1 { LINK_NONE } else { i % 17 },
                i % 23,
                1 << ((i % 11) % 5),
            );
            if i % 13 == 2 {
                s.live = 0;
                s.align = 0;
                s.input_offset = !7;
            }
            s
        })
        .collect();
    let symbols = [LinkSymbol {
        section: 65_547,
        ..symbol(0, StrongDef, 9, 2)
    }];
    let input = LinkInput {
        machine: EM_X86_64,
        strtab: b"xy",
        symbols: &symbols,
        sections: &rows,
        base_vma: 0x1_affe_fffb,
        output_size: 1 << 20,
        payload: &payload,
        ..Default::default()
    };
    let got = check(engine, input);
    assert_eq!(got.status, None);
    assert_eq!(got.symbols[0].value, got.sections[65_547].vma + 2);
    assert!(
        got.output[got.report.used_bytes as usize..]
            .iter()
            .all(|&b| b == 0)
    );
    if engine.is_some() {
        assert_eq!(got.report.gpu_dispatches, 15);
    }
    for n in [1, 3, 4, 5, 6, 7, 8, 9, 257, 259, 511, 512, 513, 1025] {
        let rows: Vec<_> = (0..n).map(|i| LinkSection::new(i % 16, 1, 1)).collect();
        let got = check(
            engine,
            LinkInput {
                symbols: &[],
                sections: &rows,
                output_size: n,
                ..input
            },
        );
        assert_eq!(got.report.used_bytes, n);
    }
}

fn arm(engine: Option<&VulkanComputeEngine>) {
    let base = 0x1_0012_1000;
    let target = base + 0x32f0;
    let kinds = [
        257, 258, 260, 261, 275, 277, 278, 282, 283, 284, 285, 286, 299, 311, 312,
    ];
    let payload = [0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff].repeat(kinds.len());
    let symbols = [
        symbol(0, StrongDef, 0, target),
        symbol(2, StrongDef, 1, 0xffff_ffff),
    ];
    let rels: Vec<_> = kinds
        .iter()
        .enumerate()
        .map(|(i, &k)| LinkReloc {
            got_vma: base - 0x7000 + 0x578,
            addend: if matches!(k, 311 | 312) { 0x1003 } else { 0 },
            ..reloc(k, i as u32 * 8, u32::from(k == 258))
        })
        .collect();
    let input = LinkInput {
        machine: EM_AARCH64,
        base_vma: base,
        sections: &[LinkSection::new(0, payload.len() as u32, 4)],
        payload: &payload,
        strtab: b"aabb",
        symbols: &symbols,
        output_size: payload.len() as u32,
        relocs: &rels,
    };
    let got = check(engine, input);
    assert_eq!(got.status, None);
    let word = |i: usize| u32::from_le_bytes(got.output[8 * i..][..4].try_into().unwrap());
    assert_eq!(&got.output[..8], &target.to_le_bytes());
    assert_eq!(word(1), u32::MAX);
    assert_eq!(word(3), 0x32f0 - 24);
    assert_eq!(word(4), 0xff00_001f); // ADRP +3 pages: immlo=3, immhi=0
    assert_eq!(word(7), 0xfc00_0000 | ((0x32f0 - 56) >> 2));
    assert_eq!(word(8), 0xfc00_0000 | ((0x32f0 - 64) >> 2));
    for (i, scale) in [(5, 0), (6, 0), (9, 1), (10, 2), (11, 3), (12, 4)] {
        assert_eq!(word(i), 0xffc0_03ff | ((0x2f0 >> scale) << 10));
    }
    assert_eq!(word(13), 0xbfff_ffdf); // ADR_GOT_PAGE -7 pages
    assert_eq!(word(14), 0xffc0_03ff | ((0x578 >> 3) << 10));
    let payload = [0u32, 0x9400_0000, 0x9000_0001, 0x1400_0000, 0x9100_0021]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
    let got = check(
        engine,
        LinkInput {
            payload: &payload,
            sections: &[LinkSection::new(0, 20, 4)],
            output_size: 20,
            relocs: &[
                reloc(283, 4, 0),
                reloc(275, 8, 0),
                reloc(282, 12, 0),
                reloc(277, 16, 0),
            ],
            ..input
        },
    );
    let words = got
        .output
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect::<Vec<_>>();
    assert_eq!(
        words,
        [0, 0x9400_0cbb, 0xf000_0001, 0x1400_0cb9, 0x910b_c021]
    );
    // P is 4-byte aligned even though the image word index is not.
    let got = check(
        engine,
        LinkInput {
            base_vma: base - 1,
            output_size: 21,
            payload: &payload,
            sections: &[LinkSection::new(0, 20, 4)],
            relocs: &[
                reloc(283, 4, 0),
                reloc(275, 8, 0),
                reloc(282, 12, 0),
                reloc(277, 16, 0),
            ],
            ..input
        },
    );
    assert_eq!(got.status, None);
    assert_eq!(got.sections[0].offset, 1);
    for (k, value, expected) in [
        (283, base + (1 << 27) - 4, None),
        (283, base - (1 << 27), None),
        (282, base + (1 << 27), Some(RelocOverflow)),
        (283, base - (1 << 27) - 4, Some(RelocOverflow)),
        (283, base + 2, Some(AlignmentFault)),
        (285, base + 2, Some(AlignmentFault)),
        (312, base + 4, Some(AlignmentFault)),
        (299, base + 8, Some(AlignmentFault)),
        (275, base + (1 << 32) - 1, None),
        (275, base - (1 << 32), None),
        (275, base + (1 << 32), Some(RelocOverflow)),
        (311, base - (1 << 32) - 1, Some(RelocOverflow)),
        (258, 1 << 32, Some(RelocOverflow)),
        (258, i32::MIN as u64, None),
        (261, base + (1 << 31) - 1, None),
        (261, base + (1 << 31), Some(RelocOverflow)),
        (261, base - (1 << 31), None),
        (261, base - (1 << 31) - 1, Some(RelocOverflow)),
    ] {
        let got = check(
            engine,
            LinkInput {
                symbols: &[symbol(0, StrongDef, 1, value)],
                relocs: &[LinkReloc {
                    got_vma: value,
                    ..reloc(k, 0, 0)
                }],
                ..input
            },
        );
        assert_eq!(
            got.status.map(|d| d.error),
            expected,
            "kind {k}, value {value:#x}"
        );
        if expected.is_some() {
            assert_eq!(&*got.output, &*input.payload);
        }
    }
    let got = check(
        engine,
        LinkInput {
            relocs: &[reloc(283, 1, 0)],
            ..input
        },
    );
    assert_eq!(got.status.unwrap().error, AlignmentFault);
}
fn x86(engine: Option<&VulkanComputeEngine>) {
    let base = 0x10000;
    let kinds = [1, 2, 4, 9, 10, 11, 24, 41, 42];
    let symbols = [symbol(0, StrongDef, 0, base + 512)];
    let rels: Vec<_> = kinds
        .iter()
        .enumerate()
        .map(|(i, &k)| LinkReloc {
            got_vma: base - 4096,
            addend: -4,
            ..reloc(k, 1 + i as u32 * 9, 0)
        })
        .collect();
    let input = LinkInput {
        machine: EM_X86_64,
        base_vma: base,
        sections: &[LinkSection::new(0, 81, 1)],
        payload: &[0xfe; 81],
        strtab: b"xy",
        symbols: &symbols,
        output_size: 81,
        relocs: &rels,
    };
    let got = check(engine, input);
    assert_eq!(got.status, None);
    for r in &rels {
        let off = r.offset as usize;
        let pc = off as i64;
        let expected = match r.kind {
            1 | 10 | 11 => base as i64 + 508,
            2 | 4 | 24 => 508 - pc,
            9 | 41 | 42 => -4100 - pc,
            _ => unreachable!(),
        };
        let n = if matches!(r.kind, 1 | 24) { 8 } else { 4 };
        assert_eq!(&got.output[off..][..n], &expected.to_le_bytes()[..n]);
        assert_eq!(got.output[off - 1], 0xfe);
    }
    for (kind, value, error) in [
        (10, u32::MAX as u64, None),
        (10, 1 << 32, Some(RelocOverflow)),
        (11, i32::MIN as u64, None),
        (11, 1 << 31, Some(RelocOverflow)),
        (11, i32::MAX as u64, None),
        (9, base + (1 << 31), Some(RelocOverflow)),
        (4, base + (1 << 31), Some(RelocOverflow)),
    ] {
        let got = check(
            engine,
            LinkInput {
                symbols: &[symbol(0, StrongDef, 1, value)],
                relocs: &[LinkReloc {
                    got_vma: value,
                    ..reloc(kind, 0, 0)
                }],
                ..input
            },
        );
        assert_eq!(got.status.map(|d| d.error), error);
    }
    let wide = [symbol(0, StrongDef, 0, 0x1234_5678_feed_cafe)];
    let got = check(
        engine,
        LinkInput {
            symbols: &wide,
            relocs: &[
                reloc(1, 1, 0),
                reloc(24, 9, 0),
                reloc(1, 17, 0),
                reloc(1, 25, 0),
            ],
            ..input
        },
    );
    assert_eq!(got.status, None);
    assert_eq!(&got.output[1..9], &wide[0].value.to_le_bytes());
    assert_eq!(
        &got.output[9..17],
        &(wide[0].value - base - 9).to_le_bytes()
    );
}

fn diagnostics(engine: Option<&VulkanComputeEngine>) {
    let symbols = [
        symbol(0, WeakUndefined, 0, 1234),
        symbol(2, WeakDef, 1, 3),
        symbol(4, Undefined, 2, 0),
        symbol(6, StrongDef, 1, 7),
        symbol(6, StrongDef, 2, 7),
    ];
    let input = LinkInput {
        machine: EM_X86_64,
        symbols: &symbols,
        strtab: b"aabbccdd",
        sections: &[LinkSection::new(LINK_NONE, 64, 1)],
        output_size: 64,
        ..Default::default()
    };
    assert_eq!(
        check(engine, input).status,
        Some(LinkDiagnostic {
            index: 2,
            row: LinkRow::Symbol,
            error: UnresolvedSymbol
        })
    );
    let got = check(
        engine,
        LinkInput {
            relocs: &[reloc(0, !0, !0), reloc(0x123456, 0, 0), reloc(1, 2, 2)],
            ..input
        },
    );
    assert_eq!(
        got.status,
        Some(LinkDiagnostic {
            index: 1,
            row: LinkRow::Relocation,
            error: UnsupportedReloc
        })
    );
    let got = check(
        engine,
        LinkInput {
            relocs: &[reloc(2, 4, 2)],
            ..input
        },
    );
    assert_eq!(
        got.status,
        Some(LinkDiagnostic {
            index: 0,
            row: LinkRow::Relocation,
            error: UnresolvedSymbol
        })
    );
    let got = check(
        engine,
        LinkInput {
            symbols: &symbols[..2],
            relocs: &[LinkReloc {
                addend: 33,
                ..reloc(1, 0, 0)
            }],
            ..input
        },
    );
    assert_eq!(got.status, None);
    assert_eq!(got.output[0], 33);
    for bad in [
        LinkInput {
            output_size: 63,
            ..input
        },
        LinkInput {
            relocs: &[reloc(1, 58, 0)],
            ..input
        },
        LinkInput {
            relocs: &[reloc(1, 30, 0), reloc(10, 37, 1)],
            ..input
        },
        LinkInput {
            relocs: &[reloc(1, 0, 90)],
            ..input
        },
        LinkInput {
            strtab: b"aa",
            ..input
        },
        LinkInput {
            sections: &[LinkSection::new(0, 1, 1)],
            ..input
        },
        LinkInput {
            sections: &[LinkSection::new(LINK_NONE, 1, 3)],
            ..input
        },
    ] {
        assert!(cpu_link_elf64_wave(&bad).is_err());
        if let Some(e) = engine {
            assert!(e.gpu_link_elf64_wave(&bad).is_err());
        }
    }
    let got = check(
        engine,
        LinkInput {
            sections: &[LinkSection {
                live: 0,
                ..LinkSection::new(0, 8, 1)
            }],
            symbols: &[],
            relocs: &[reloc(1, 99, 1)],
            ..input
        },
    );
    assert_eq!(got.status, None);
    assert_eq!(got.report.used_bytes, 0);
}

fn ranks(engine: Option<&VulkanComputeEngine>) {
    // Full precedence matrix with every equal-rank tie broken by object, then
    // descriptor index, including a legitimate UINT32_MAX object id.
    let ranks = [
        Bottom,
        WeakUndefined,
        Undefined,
        LazyArchiveMember,
        SharedDef,
        WeakDef,
        CommonDef,
        StrongDef,
    ];
    let mut names = vec![];
    let mut symbols = vec![];
    for a in ranks {
        for b in ranks {
            let off = names.len() as u32;
            names.extend([a as u8 + 200, b as u8 + 200]);
            symbols.push(symbol(off, a, u32::MAX, 123));
            symbols.push(symbol(off, b, 0, 987));
        }
    }
    let input = LinkInput {
        machine: EM_AARCH64,
        strtab: &names,
        symbols: &symbols,
        ..Default::default()
    };
    let got = check(engine, input);
    for (j, pair) in symbols.chunks_exact(2).enumerate() {
        let (a, b) = (pair[0].rank, pair[1].rank);
        let row = &got.symbols[j * 2];
        assert_eq!(row.winner, (j * 2) as u32 + u32::from(b >= a));
        assert_eq!(
            row.rank(),
            if a == StrongDef && b == a {
                DuplicateError
            } else {
                a.max(b)
            }
        );
        assert_eq!(row, &got.symbols[j * 2 + 1]);
    }
}
fn long_names(engine: Option<&VulkanComputeEngine>) {
    let len = 100_003;
    let mut strtab = vec![b'x'; len * 2];
    strtab[len - 1] = b'y';
    let symbols = [0, len, 0].map(|off| LinkSymbol {
        name_len: len as u32,
        ..symbol(off as u32, WeakDef, 1, 77)
    });
    let got = check(
        engine,
        LinkInput {
            machine: EM_X86_64,
            strtab: &strtab,
            symbols: &symbols,
            ..Default::default()
        },
    );
    assert_eq!(got.symbols[2].winner, 0);
    assert_eq!(got.symbols[1].winner, 1);
}

fn arm_wrap_and_weak(engine: Option<&VulkanComputeEngine>) {
    // GNU as/ld 2.46.1 -Ttext=0x1000 --defsym=neg=0xfffffffffffff000:
    // adrp x0,neg; .weak w; bl w; b w; adrp x1,w-13; add x1,x1,:lo12:w+500;
    // .word w-.-40; .xword w-.+80. The final ADRP uses the same negative
    // target via GOT. A shift before modular subtraction would overflow here.
    let input = [
        0x9000_0000u32,
        0x9400_0000,
        0x1400_0000,
        0x9000_0001,
        0x9100_0021,
        0,
        0,
        0,
        0x9000_0000,
    ];
    let payload = input
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>();
    let neg = 0xffff_ffff_ffff_f000;
    let symbols = [symbol(0, StrongDef, 1, neg), symbol(2, WeakUndefined, 2, 0)];
    let relocs = [
        reloc(275, 0, 0),
        reloc(283, 4, 1),
        reloc(282, 8, 1),
        LinkReloc {
            addend: -13,
            ..reloc(275, 12, 1)
        },
        LinkReloc {
            addend: 500,
            ..reloc(277, 16, 1)
        },
        LinkReloc {
            addend: -40,
            ..reloc(261, 20, 1)
        },
        LinkReloc {
            addend: 80,
            ..reloc(260, 24, 1)
        },
        LinkReloc {
            got_vma: neg,
            ..reloc(311, 32, 0)
        },
    ];
    let got = check(
        engine,
        LinkInput {
            machine: EM_AARCH64,
            base_vma: 0x1000,
            output_size: 36,
            strtab: b"aaww",
            symbols: &symbols,
            sections: &[LinkSection::new(0, 36, 4)],
            payload: &payload,
            relocs: &relocs,
        },
    );
    assert_eq!(got.status, None);
    let words = got
        .output
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect::<Vec<_>>();
    assert_eq!(
        words,
        [
            0xd0ff_ffe0,
            0xd503_201f,
            0xd503_201f,
            0xf0ff_ffe1,
            0x9107_d021,
            0xffff_ffd8,
            80,
            0,
            0xd0ff_ffe0
        ]
    );
}

fn weak_addends(engine: Option<&VulkanComputeEngine>) {
    // GNU as/ld 2.46.1, .weak w, -Ttext=0x1fc0 / 0x100001fc0. Deliberately
    // place ADRP away from a page boundary: S is Page(P), not P or zero.
    let weak = [symbol(0, WeakUndefined, 0, 1234)];
    let words = [
        0x9000_0000u32,
        0x9000_0001,
        0x9000_0002,
        0x9000_0003,
        0,
        0,
        0,
        0,
        0,
        0,
        0x9400_0000,
        0x9400_0000,
        0x1400_0000,
        0x1400_0000,
    ];
    let payload: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let relocs = [
        (275, 0, -13),
        (275, 4, 4095),
        (275, 8, -4097),
        (275, 12, 8192),
        (261, 16, -40),
        (261, 20, 40),
        (260, 24, -80),
        (260, 32, 80),
        (283, 40, 4),
        (283, 44, -8),
        (282, 48, -8),
        (282, 52, 4),
    ]
    .map(|(kind, offset, addend)| LinkReloc {
        addend,
        ..reloc(kind, offset, 0)
    });
    for base_vma in [0x1fc0, 0x1_0000_1fc0] {
        let input = LinkInput {
            machine: EM_AARCH64,
            base_vma,
            output_size: 56,
            sections: &[LinkSection::new(0, 56, 4)],
            payload: &payload,
            strtab: b"ww",
            symbols: &weak,
            relocs: &relocs,
        };
        let got = check(engine, input);
        assert_eq!(got.status, None);
        let words: Vec<_> = got
            .output
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(
            words,
            [
                0xf0ff_ffe0,
                0x9000_0001,
                0xd0ff_ffe2,
                0xd000_0003,
                0xffff_ffd8,
                40,
                0xffff_ffb0,
                0xffff_ffff,
                80,
                0,
                0xd503_201f,
                0xd503_201f,
                0xd503_201f,
                0xd503_201f,
            ]
        );
        for (kind, addend) in [
            (261, 1 << 31),
            (261, -(1 << 31) - 1),
            (275, 1 << 32),
            (275, -(1 << 32) - 1),
        ] {
            let bad = check(
                engine,
                LinkInput {
                    relocs: &[LinkReloc {
                        addend,
                        ..reloc(kind, 0, 0)
                    }],
                    ..input
                },
            );
            assert_eq!(bad.status.unwrap().error, RelocOverflow);
            assert_eq!(&*bad.output, &payload);
        }
        // .long w-.-13; .long w-.+4095; call w@PLT+8; call w@PLT-8.
        let relocs =
            [(2, 0, -13), (2, 4, 4095), (4, 9, 4), (4, 14, -12)].map(|(kind, offset, addend)| {
                LinkReloc {
                    addend,
                    ..reloc(kind, offset, 0)
                }
            });
        let got = check(
            engine,
            LinkInput {
                machine: EM_X86_64,
                output_size: 19,
                sections: &[LinkSection::new(LINK_NONE, 19, 1)],
                relocs: &relocs,
                ..input
            },
        );
        assert_eq!(
            got.status.map(|d| d.error),
            (base_vma > u32::MAX.into()).then_some(RelocOverflow)
        );
        for r in relocs {
            let off = r.offset as usize;
            let disp = i32::try_from(r.addend - (base_vma as i64 + off as i64)).unwrap_or(0);
            assert_eq!(&got.output[off..off + 4], &disp.to_le_bytes());
        }
    }
}

fn tiny_columns(engine: Option<&VulkanComputeEngine>) {
    // Tiny inputs exercise all four residues of the slot/occupancy workspace
    // preceding JOINS and odd image sizes immediately before STATUS on staged.
    for len in [0, 1, 2, 3, 4, 5, 6, 7, 33, 65, 97] {
        for n in 0..=2 {
            let syms = [symbol(0, StrongDef, 1, 7), symbol(0, StrongDef, 0, 8)];
            let got = check(
                engine,
                LinkInput {
                    machine: EM_AARCH64,
                    strtab: b"xy",
                    symbols: &syms[..n],
                    sections: &[LinkSection::new(1, len, 1)],
                    payload: &[0xab; 98],
                    output_size: len,
                    ..Default::default()
                },
            );
            assert!(got.output.iter().all(|&b| b == 0xab));
            assert_eq!(
                got.status.map(|d| d.error),
                (n == 2).then_some(DuplicateStrong)
            );
        }
    }
    let got = check(
        engine,
        LinkInput {
            machine: EM_AARCH64,
            relocs: &[reloc(256, !0, !0)], // R_AARCH64_NONE (i.e. no patch or symbol dereference)
            ..Default::default()
        },
    );
    assert_eq!(got.status, None);
}
