//! Cross-driver differential tests of the full resident wave, including DMA
//! accounting and the bounded solver's failure mode.
use gpucc_vk::{
    device::VulkanInstance,
    spirv_emit::validate_spirv_vulkan14,
    spirv_mir::{MirStage, emit_mir_spirv},
    *,
};
use std::process::Command;

#[test]
fn validate_mir_modules_and_wire_abi() {
    assert_eq!(size_of::<MirWaveInst>(), 16);
    assert_eq!(size_of::<MirWaveBlock>(), 32);
    assert_eq!(size_of::<MirKnownBits>(), 16);
    assert_eq!(size_of::<MirLive64>(), 32);
    assert_eq!(align_of::<MirWaveInst>(), 16);
    assert_eq!(align_of::<MirWaveBlock>(), 16);
    assert_eq!(align_of::<MirKnownBits>(), 16);
    assert_eq!(align_of::<MirLive64>(), 16);
    for stage in MirStage::ALL {
        let words = emit_mir_spirv(stage);
        assert_eq!(words[..2], [0x07230203, 0x00010600]);
        let mut ops = &words[5..];
        let mut bda = false;
        while !ops.is_empty() {
            let (op, tail) = ops.split_at((ops[0] >> 16) as usize);
            if op[0] as u16 == 14 {
                bda = op[1] == 5348;
            }
            ops = tail;
        }
        assert!(bda);
        if std::env::var_os("GPUCC_PURE_SANDBOX").is_none() {
            println!(
                "{stage:?}: {}",
                validate_spirv_vulkan14(&words).unwrap_or_else(|e| panic!("{stage:?}: {e}"))
            );
        }
    }
}

const NONE: u32 = MIR_NONE;
fn inst(op: u8, dst: u32, src0: u32, src1: u32) -> MirWaveInst {
    MirWaveInst {
        op,
        ty: 4,
        aux: 0,
        dst,
        src0,
        src1,
    }
}
fn imm(dst: u32, val: u64) -> MirWaveInst {
    MirWaveInst::const_int(dst, 4, val)
}
fn block(start_inst: u32, inst_len: u32, succ0: u32, succ1: u32) -> MirWaveBlock {
    MirWaveBlock {
        start_inst,
        inst_len,
        succ0,
        succ1,
        ..Default::default()
    }
}
fn same<T: std::fmt::Debug + Eq>(col: &str, a: &[T], b: &[T]) {
    assert_eq!(a.len(), b.len());
    if let Some(i) = a.iter().zip(b).position(|(a, b)| a != b) {
        panic!("{col}[{i}] expected {:?}, got {:?}", a[i], b[i]);
    }
}
fn check(
    e: Option<&VulkanComputeEngine>,
    insts: &[MirWaveInst],
    blocks: &[MirWaveBlock],
    max_rounds: u32,
) -> MirDataflowWave {
    let input = MirWaveInput {
        insts,
        blocks,
        max_rounds,
    };
    let cpu = cpu_mir_dataflow_wave(&input).unwrap();
    assert_eq!(cpu.report.backend, WaveBackend::Cpu);
    assert_eq!(cpu.report.queue_submits, 0);
    assert_eq!(cpu.report.gpu_dispatches, 0);
    let Some(e) = e else { return cpu };
    let before = e.transport_stats();
    let gpu = e.gpu_mir_dataflow_wave(&input).unwrap();
    let after = e.transport_stats();
    assert_eq!(gpu.report.backend, WaveBackend::Vulkan);
    assert_eq!(gpu.report.queue_submits, 1);
    assert!(gpu.report.gpu_dispatches > 0);
    assert_eq!(after.queue_submits - before.queue_submits, 1);
    let dma = u64::from(e.transport() == MemoryTransport::StagedDeviceLocal);
    let upload = size_of_val(insts) + size_of_val(blocks);
    let readback = [
        16 * insts.len(),
        16 * insts.len(),
        32 * blocks.len(),
        4 * insts.len(),
        8,
    ];
    assert_eq!(
        after.upload_copies - before.upload_copies,
        dma * u64::from(upload != 0)
    );
    assert_eq!(
        after.upload_bytes - before.upload_bytes,
        dma * upload as u64
    );
    assert_eq!(
        after.readback_copies - before.readback_copies,
        dma * readback.iter().filter(|&&x| x > 0).count() as u64
    );
    assert_eq!(
        after.readback_bytes - before.readback_bytes,
        dma * readback.iter().sum::<usize>() as u64
    );
    assert!(gpu.folded.unified().unwrap().is_host_cached());
    if dma == 0 {
        assert!(
            gpu.known_bits
                .unified()
                .unwrap()
                .is_zero_copy_coherent_cached()
        );
    }
    assert_eq!(gpu.report.rounds, cpu.report.rounds);
    assert_eq!(gpu.report.converged, cpu.report.converged);
    same("live", &cpu.liveness, &gpu.liveness);
    same("bits", &cpu.known_bits, &gpu.known_bits);
    same("folded", &cpu.folded, &gpu.folded);
    same("dead", &cpu.dead, &gpu.dead);
    gpu
}

fn diamond(e: Option<&VulkanComputeEngine>) {
    let insts = [
        inst(4, 63, 0, 0),
        imm(0, 7),
        MirWaveInst {
            aux: 2,
            ..inst(81, NONE, 63, 1)
        },
        imm(1, 0xa8),
        inst(80, NONE, 3, 0),
        imm(1, 0xac),
        inst(80, NONE, 3, 0),
        inst(10, 2, 1, 0),
        imm(3, !4),
        inst(17, 4, 1, 3),
        inst(19, 5, 4, 0),
        inst(20, 6, 5, 0),
        inst(22, 7, 6, 0),
        inst(18, 7, 7, 1),
        inst(19, 8, 63, 63),
        inst(10, 9, 63, 8),
        inst(82, NONE, 7, 0),
    ];
    let blocks = [
        block(0, 3, 1, 2),
        block(3, 2, 3, NONE),
        block(5, 2, 3, NONE),
        block(7, 10, NONE, NONE),
    ];
    let w = check(e, &insts, &blocks, 0);
    assert!(w.report.converged);
    assert_eq!(w.report.rounds, 3);
    assert_eq!(
        w.liveness[0],
        MirLive64 {
            gen_use: 0,
            kill_def: (1 << 63) | 1,
            live_in: 0,
            live_out: (1 << 63) | 1
        }
    );
    assert_eq!(w.liveness[3].gen_use, (1 << 63) | 3);
    // 0xa8 + 7 = 0xaf and 0xac + 7 = 0xb3. Only common bits survive.
    assert_eq!(
        w.known_bits[7],
        MirKnownBits {
            known_zero: !(0xaf | 0xb3),
            known_one: 0xaf & 0xb3
        }
    );
    assert_eq!(w.folded[9], imm(4, 0xa8));
    assert_eq!(w.folded[10], imm(5, 0xaf));
    assert_eq!(w.folded[11], imm(6, 0xaf << 7));
    assert_eq!(w.folded[12], imm(7, 0xaf));
    assert_eq!(w.folded[13], imm(7, 0xaf));
    assert_eq!(w.folded[14], imm(8, 0));
    assert_eq!(w.folded[15], inst(6, 9, 63, 0));
    assert_eq!(
        &*w.dead,
        &[0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0]
    );
    let early = check(e, &insts, &blocks, 1);
    assert!(!early.report.converged);
    assert_eq!(&*early.folded, &insts);
    assert!(
        early
            .known_bits
            .iter()
            .all(|v| *v == MirKnownBits::default())
    );
    assert!(early.dead.iter().all(|&v| v == 0));
    assert!(early.liveness.iter().all(|l| l.live_out == !0));
}

fn loops(e: Option<&VulkanComputeEngine>) {
    // The first visit to the header sees only a constant. Successive visits
    // lose one bit per round, so using an intermediate fact would miscompile.
    let insts = [
        imm(1, 0),
        imm(2, 2),
        inst(10, 1, 1, 2),
        inst(6, 3, 1, 0),
        inst(82, NONE, 3, 0),
        imm(1, 42),
        inst(6, 2, 1, 0),
        inst(82, NONE, 2, 0),
        imm(1, 999),
        inst(19, 2, 2, 2),
    ];
    let mut blocks = [
        block(0, 2, 1, NONE),
        block(2, 1, 1, 2),
        block(3, 2, NONE, NONE),
        block(5, 1, 4, NONE),
        block(6, 2, NONE, NONE),
        block(8, 2, 5, 4),
    ];
    for b in &mut blocks[3..] {
        b.func_id = 9;
    }
    let w = check(e, &insts, &blocks, 0);
    assert!(w.report.converged && w.report.rounds >= 64);
    assert_eq!(
        w.known_bits[3],
        MirKnownBits {
            known_zero: 1,
            known_one: 0
        }
    );
    assert_eq!(w.liveness[1].live_in, 6);
    assert_eq!(w.liveness[1].live_out, 6);
    assert_eq!(w.folded[6], imm(2, 42)); // unreachable predecessor does not pollute
    assert_eq!(w.folded[9], insts[9]); // never fold bottom into a constant
    blocks[4].flags = MIR_ENTRY;
    let w = check(e, &insts, &blocks, 0);
    assert_eq!(w.folded[6], insts[6]);

    // Rotate a carry through three registers. This takes more than one
    // round per bit per block, even with just two blocks.
    let insts = [
        imm(0, 0),
        imm(1, 0),
        imm(2, 0),
        imm(3, 1),
        inst(6, 4, 0, 0),
        inst(6, 0, 1, 0),
        inst(6, 1, 2, 0),
        inst(10, 2, 4, 3),
    ];
    let blocks = [block(0, 4, 1, NONE), block(4, 4, 1, NONE)];
    let rotating = check(e, &insts, &blocks, 0);
    assert!(rotating.report.converged && rotating.report.rounds > 190);
    assert_eq!(rotating.known_bits[7], MirKnownBits::default());
    assert!(!check(e, &insts, &blocks, 129).report.converged);
}

fn edge_cases(e: Option<&VulkanComputeEngine>) {
    let w = check(e, &[], &[], 0);
    assert!(w.report.converged && w.report.rounds == 0);
    let w = check(e, &[], &[block(0, 0, 0, 0)], 3);
    assert_eq!(w.liveness[0], MirLive64::default());
    let insts = [
        imm(63, 1 << 63),
        imm(3, 63),
        inst(22, 4, 63, 3),
        inst(17, 3, 3, 3),
        inst(50, 0, 4, NONE),
        MirWaveInst {
            aux: 1,
            ..inst(50, 0, 4, NONE)
        },
        inst(13, 0, 2, 4),
        inst(71, 0, 999, 0),
        inst(53, 0, 4, 0),
        inst(51, NONE, 1, 4),
        MirWaveInst {
            aux: 7,
            ..inst(55, 60, 2, 4)
        },
        inst(97, 59, 2, 4),
        inst(6, 0, 4, 0),
        inst(6, 0, 63, 0),
        inst(82, NONE, 0, 0),
    ];
    let w = check(e, &insts, &[block(0, insts.len() as u32, NONE, NONE)], 0);
    assert_eq!(w.known_bits[2].as_constant(), Some(1));
    assert_eq!(w.liveness[0].gen_use, 6 | (1 << 60) | (1 << 59));
    assert_eq!(&w.dead[4..11], &[1, 0, 0, 0, 0, 0, 0]);
    assert_eq!(&w.dead[11..], &[1, 1, 0, 0]);

    let narrow = [
        MirWaveInst {
            ty: 2,
            ..inst(4, 0, 0, 0)
        },
        MirWaveInst {
            ty: 2,
            ..inst(18, 0, 0, 0)
        },
        MirWaveInst::const_int(1, 2, u64::MAX),
        inst(10, 2, 0, 1),
        inst(82, NONE, 2, 0),
    ];
    let w = check(e, &narrow, &[block(0, 5, NONE, NONE)], 0);
    assert_eq!(w.folded[1], narrow[1]);
    assert_eq!(w.folded[2], narrow[2]);
    assert_eq!(w.known_bits[2].as_constant(), Some(u32::MAX.into()));
    assert_eq!(w.known_bits[1].known_zero, 0xffff_ffff_0000_0000);
}

// MIR literals are signed i64 payloads, unlike the zero-extended W-register
// facts. I8/I16 still use bit 31 (not bit 7/15) until an explicit extension.
fn folded_integer_words(e: Option<&VulkanComputeEngine>) {
    let mut insts = Vec::new();
    let mut expected = Vec::new();
    for ty in [1, 2, 8, 10, 3, 4, 6, 7, 9] {
        for word in [0x80u32, 0x8000, 0x7fff_ffff, 0x8000_0000, 0xffff_f001, !0] {
            if (ty == 7 && word > u8::MAX.into()) || (ty == 9 && word > u16::MAX.into()) {
                continue;
            }
            let wide = matches!(ty, 3 | 4 | 6);
            let high = if wide { 0x1234_5678 } else { 0 };
            let value = (high << 32) | u64::from(word);
            let literal_high = if matches!(ty, 1 | 2 | 8) && (word as i32) < 0 {
                u32::MAX
            } else {
                high as u32
            };
            insts.extend([
                MirWaveInst::const_int(0, ty, value - 1),
                MirWaveInst::const_int(1, ty, 1),
                MirWaveInst {
                    ty,
                    ..inst(10, 2, 0, 1)
                },
                MirWaveInst {
                    ty,
                    ..inst(6, 3, 2, NONE)
                },
            ]);
            expected.push((value, literal_high));
        }
    }
    let w = check(e, &insts, &[block(0, insts.len() as u32, NONE, NONE)], 0);
    for (case, (value, high)) in expected.into_iter().enumerate() {
        for j in [4 * case + 2, 4 * case + 3] {
            let i = insts[j];
            assert_eq!(w.known_bits[j].as_constant(), Some(value), "{i:?}");
            assert_eq!(
                w.folded[j],
                MirWaveInst {
                    op: 1,
                    aux: 0,
                    src0: value as u32,
                    src1: high,
                    ..i
                },
                "{i:?}"
            );
        }
    }
}

fn word_transfers(e: Option<&VulkanComputeEngine>) {
    // An out-of-range shift must not fold using masked host or saturated
    // device semantics. Unsupported Sub and AShr must overwrite old facts.
    let mut insts = vec![];
    let mut blocks = vec![];
    for count in 0..=64 {
        let start = insts.len() as u32;
        let word = |op, dst, x, y| MirWaveInst {
            ty: 2,
            ..inst(op, dst, x, y)
        };
        insts.extend([
            imm(0, 0xfeed_cafe_8000_0001),
            imm(1, count),
            word(20, 2, 0, 1),
            word(22, 3, 0, 1),
            word(11, 0, 0, 1),
            word(21, 1, 1, 1),
            inst(6, 4, 0, 0),
            inst(6, 5, 1, 0),
            imm(6, 0),
            word(10, 7, 7, 6),
            word(18, 8, 8, 8),
            word(22, 9, 9, 6),
        ]);
        blocks.push(MirWaveBlock {
            func_id: count as u32,
            ..block(start, 12, NONE, NONE)
        });
    }
    let w = check(e, &insts, &blocks, 0);
    for (shift, bits) in w.known_bits.chunks_exact(12).enumerate() {
        let x = 0x8000_0001u32;
        assert_eq!(
            bits[2].as_constant(),
            x.checked_shl(shift as u32).map(u64::from)
        );
        assert_eq!(
            bits[3].as_constant(),
            x.checked_shr(shift as u32).map(u64::from)
        );
        assert_eq!(&bits[4..8], &[MirKnownBits::default(); 4]);
        let tail = (shift * 12 + 4)..(shift * 12 + 12);
        assert_eq!(w.folded[tail.clone()], insts[tail]);
    }
}

fn unwind_edges(e: Option<&VulkanComputeEngine>) {
    // Both calls can unwind to block 2. The pad needs r63 as it stood
    // *before* each call and r4 even though a later write kills it.
    let insts = [
        imm(63, 1),
        inst(71, 63, 70, 0),
        imm(63, 2),
        inst(72, 63, 5, 0),
        imm(4, 42),
        inst(80, NONE, 1, 0),
        inst(82, NONE, NONE, 0),
        inst(100, NONE, 101, 102),
        inst(101, NONE, NONE, 0),
        inst(6, 6, 4, 0),
        inst(10, 6, 6, 63),
        inst(82, NONE, 6, 0),
    ];
    let blocks = [
        block(0, 6, 1, 2),
        block(6, 1, NONE, NONE),
        block(7, 5, NONE, NONE),
    ];
    let w = check(e, &insts, &blocks, 0);
    assert_eq!(w.liveness[0].live_in, (1 << 4) | (1 << 5));
    assert_eq!(w.liveness[0].live_out, (1 << 4) | (1 << 63));
    assert_eq!(w.known_bits[9], MirKnownBits::default());
    assert_eq!(w.known_bits[4].as_constant(), Some(42));
    assert!(w.dead.iter().all(|&d| d == 0));
    let early = check(e, &insts, &blocks, 1);
    assert!(!early.report.converged);
    assert_eq!(early.liveness[0].live_in, !(1 << 63));
    assert_eq!(&*early.folded, &insts);
}

fn cross_workgroup_fan_in(e: Option<&VulkanComputeEngine>) {
    // All lanes publish two edges to the same list. The first and last
    // producers disagree with the middle on different bits. Dropping either
    // workgroup would incorrectly make one of these bits a constant.
    let sink = 513;
    let mut insts = vec![];
    let mut blocks = vec![];
    for b in 0..sink {
        let x = if b == 0 {
            1
        } else if b + 1 == sink {
            2
        } else {
            0
        };
        insts.push(imm(0, x));
        blocks.push(MirWaveBlock {
            flags: MIR_ENTRY,
            ..block(b, 1, sink, sink)
        });
    }
    insts.push(inst(6, 1, 0, 0));
    blocks.push(block(sink, 1, NONE, NONE));
    for budget in 1..=5 {
        let w = check(e, &insts, &blocks, budget);
        assert_eq!(w.report.rounds, budget.min(2));
        assert_eq!(w.report.converged, budget >= 2);
        if budget == 1 {
            assert!(w.dead.iter().all(|&d| d == 0));
            assert!(w.liveness.iter().all(|l| l.live_out == !0));
        } else {
            assert_eq!(
                w.known_bits[sink as usize],
                MirKnownBits {
                    known_zero: !3,
                    known_one: 0
                }
            );
            assert_eq!(w.dead[sink as usize], 1);
        }
    }
}

#[test]
fn hand_checked_reference() {
    diamond(None);
    loops(None);
    differential(None);
    all_shifts_and_carries(None);
    folded_integer_words(None);
    word_transfers(None);
    unwind_edges(None);
    cross_workgroup_fan_in(None);
    edge_cases(None);
}

#[test]
fn bad_input() {
    assert!(
        cpu_mir_dataflow_wave(&MirWaveInput {
            insts: &[inst(80, NONE, 0, 0), imm(1, 0)],
            blocks: &[block(0, 2, 0, NONE)],
            max_rounds: 0
        })
        .is_err()
    );
    assert!(
        cpu_mir_dataflow_wave(&MirWaveInput {
            max_rounds: 4097,
            ..Default::default()
        })
        .is_err()
    );
    for (i, b) in [
        (imm(64, 0), block(0, 1, NONE, NONE)),
        (inst(17, 0, 0, 65), block(0, 1, NONE, NONE)),
        (inst(100, NONE, 0, 1), block(0, 1, NONE, NONE)),
        (inst(101, NONE, 0, 1), block(0, 1, NONE, NONE)),
        (inst(99, NONE, 0, 1), block(0, 1, NONE, NONE)),
        (inst(97, NONE, 0, 1), block(0, 1, NONE, NONE)),
        (
            MirWaveInst {
                aux: 7,
                ..inst(55, NONE, 0, 1)
            },
            block(0, 1, NONE, NONE),
        ),
        (
            MirWaveInst {
                ty: 13,
                ..imm(0, 1)
            },
            block(0, 1, NONE, NONE),
        ),
        (inst(80, NONE, 0, 0), block(0, 1, NONE, NONE)),
        (inst(81, NONE, 5, 1), block(0, 1, 0, NONE)),
        (imm(0, 1), block(0, 2, NONE, NONE)),
        (imm(0, 1), block(0, 1, 2, NONE)),
        (imm(0, 1), block(1, 1, NONE, NONE)),
        (imm(0, 1), block(0, 0, NONE, NONE)),
    ] {
        assert!(
            cpu_mir_dataflow_wave(&MirWaveInput {
                insts: &[i],
                blocks: &[b],
                max_rounds: 0
            })
            .is_err()
        );
    }
    assert!(
        cpu_mir_dataflow_wave(&MirWaveInput {
            insts: &[],
            blocks: &[
                block(0, 0, 1, NONE),
                MirWaveBlock {
                    func_id: 1,
                    ..Default::default()
                }
            ],
            max_rounds: 0
        })
        .is_err()
    );
}

#[test]
fn live_waves() {
    if std::env::var_os("GPUCC_PURE_SANDBOX").is_some()
        || std::env::var_os("GPUCC_FORCE_CPU").is_some()
    {
        return;
    }
    const CHILD: &str = "GPUCC_MIR_VALIDATION_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let out = Command::new(std::env::current_exe().unwrap())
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
        if ["VULKAN_LIB", "VK_DRIVER_FILES", "VK_ICD_FILENAMES"]
            .iter()
            .all(|key| std::env::var_os(key).is_none())
        {
            if std::path::Path::new("/dev/nvidia0").exists() {
                assert!(text.contains("MIR wave: NVIDIA"), "{text}");
            }
            if std::env::var_os("GPUCC_LAVAPIPE_ICD").is_some() {
                assert!(text.contains("MIR wave: llvmpipe"), "{text}");
            }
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
        if text.contains("MIR wave:")
            && (std::env::var_os("VK_LAYER_PATH").is_some()
                || text.contains("Current Validation Enabled"))
        {
            assert!(
                text.contains("- Core Checks") && text.contains("- Synchronization"),
                "{text}"
            );
            println!("MIR: Khronos core + synchronization validation active, 0 findings");
        }
        for line in text.lines().filter(|s| s.contains("MIR wave:")) {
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
        probe.max_compute_work_group_count[0] = 7; // Force a 2D grid with a padded final row.
        let engine = VulkanComputeEngine::new(&inst, &probe).unwrap();
        match std::env::var("GPUCC_VK_TRANSPORT").as_deref() {
            Ok("staged") => assert_eq!(engine.transport(), MemoryTransport::StagedDeviceLocal),
            Ok("auto") if probe.has_coherent_cached_unified_memory() => {
                assert_eq!(engine.transport(), MemoryTransport::ZeroCopyUma)
            }
            _ => {}
        }
        println!(
            "MIR wave: {} Vulkan {} {:?}",
            probe.device_name,
            probe.api_version_string(),
            engine.transport()
        );
        folded_integer_words(Some(&engine));
        word_transfers(Some(&engine));
        unwind_edges(Some(&engine));
        cross_workgroup_fan_in(Some(&engine));
        edge_cases(Some(&engine));
        diamond(Some(&engine));
        loops(Some(&engine));
        differential(Some(&engine));
        all_shifts_and_carries(Some(&engine));
        throughput(&engine);
    }
}

fn differential(e: Option<&VulkanComputeEngine>) {
    // Many independent CFGs. Include fan-in >2, duplicated edges, empty
    // blocks, non-SSA definitions, loops, and all 64 bit positions. The 2D
    // grid crosses workgroup boundaries both within and between functions.
    let mut seed = 0x243f_6a88_85a3_08d3u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut insts = vec![];
    let mut blocks = vec![];
    for func in 0..257 {
        let first = blocks.len() as u32;
        let size = 4 + rnd() as u32 % 12;
        for b in 0..size {
            let start = insts.len() as u32;
            if b == 0 {
                for d in 0..8 {
                    insts.push(imm(d, rnd()));
                }
                insts.push(imm(8, rnd() % 65));
                insts.push(imm(9, 0));
            }
            for _ in 0..rnd() % 16 {
                let reg = |x: u64| (x % 64) as u32;
                let dst = reg(rnd());
                let mut i = match rnd() % 16 {
                    0..=2 => imm(dst, rnd()),
                    3 => inst(6, dst, reg(rnd()), NONE),
                    4 => inst(50, dst, reg(rnd()), u32::MAX),
                    5 => inst(51, NONE, reg(rnd()), reg(rnd())),
                    6 => inst(4, dst, rnd() as u32, 0),
                    _ => {
                        let op = [10, 17, 18, 19, 20, 22][rnd() as usize % 6];
                        let x = reg(rnd());
                        let y = match rnd() % 6 {
                            0 => x,
                            1 => 8,
                            2 => 9,
                            _ => reg(rnd()),
                        };
                        inst(op, dst, x, y)
                    }
                };
                if rnd() % 4 == 0 {
                    i.ty = 10;
                }
                insts.push(i);
            }
            let next = if b + 1 == size { NONE } else { first + b + 1 };
            let target = if b + 1 == size {
                NONE
            } else if b % 3 == 0 {
                first + size - 1
            } else if func % 3 == 0 {
                first + rnd() as u32 % size
            } else {
                next
            };
            blocks.push(MirWaveBlock {
                func_id: func,
                ..block(start, insts.len() as u32 - start, next, target)
            });
        }
    }
    let w = check(e, &insts, &blocks, 96);
    assert!(w.report.converged);
    assert!(w.dead.iter().any(|&f| f != 0));
    assert!(
        w.folded
            .iter()
            .zip(&insts)
            .any(|(f, i)| f.op == 1 && i.op != 1)
    );
    assert!(
        w.folded
            .iter()
            .zip(&insts)
            .any(|(f, i)| f.op == 6 && i.op != 6)
    );
    let early = check(e, &insts, &blocks, 2);
    assert!(!early.report.converged);
    assert_eq!(&*early.folded, &insts);
}

fn all_shifts_and_carries(e: Option<&VulkanComputeEngine>) {
    let mut insts = vec![];
    let mut blocks = vec![];
    for shift in 0..=64 {
        let start = insts.len() as u32;
        insts.extend([
            imm(1, shift),
            imm(2, 0x8000_ffff_ffff_ffff),
            inst(20, 3, 2, 1),
            inst(22, 4, 2, 1),
            inst(10, 5, 2, 2),
            inst(20, 6, 0, 1),
            inst(22, 7, 0, 1),
            inst(17, 8, 2, 6),
            inst(18, 9, 8, 7),
            inst(10, 10, 6, 7),
        ]);
        blocks.push(MirWaveBlock {
            func_id: shift as u32,
            ..block(start, 10, NONE, NONE)
        });
    }
    let w = check(e, &insts, &blocks, 0);
    for (shift, out) in w.known_bits.chunks_exact(10).enumerate() {
        let val = 0x8000_ffff_ffff_ffffu64;
        assert_eq!(out[2].as_constant(), val.checked_shl(shift as u32));
        assert_eq!(out[3].as_constant(), val.checked_shr(shift as u32));
        assert_eq!(out[4].as_constant(), Some(val.wrapping_add(val)));
        if shift == 64 {
            continue;
        }
        assert_eq!(out[5].known_zero, !(u64::MAX << shift));
        assert_eq!(out[6].known_zero, !(u64::MAX >> shift));
        for x in [0, u64::MAX, 0x5555_aaaa_3333_1111, 0xf123_4567_89ab_cdef] {
            let l = x << shift;
            let r = x >> shift;
            for (actual, facts) in [l, r, val & l, (val & l) | r, l.wrapping_add(r)]
                .into_iter()
                .zip(&out[5..])
            {
                assert_eq!(actual & facts.known_zero, 0);
                assert_eq!(actual & facts.known_one, facts.known_one);
            }
        }
    }
}

fn throughput(engine: &VulkanComputeEngine) {
    // A wave of diamonds. Neither the use of a constant register nor the
    // identity-fold path can hide a missing predecessor intersection.
    let count = if engine.probe.device_kind == gpucc_vk::device::DeviceKind::Cpu {
        512
    } else {
        16384
    };
    let mut insts = Vec::with_capacity(count * 16);
    let mut blocks = Vec::with_capacity(count * 4);
    for f in 0..count as u32 {
        let i = f * 16;
        let b = f * 4;
        let x = u64::from(f) << 32 | 0xa8;
        insts.extend([
            inst(4, 0, 0, 0),
            imm(1, 7),
            imm(2, !4),
            MirWaveInst {
                aux: 2,
                ..inst(81, NONE, 0, 1)
            },
            imm(3, x),
            inst(10, 4, 3, 1),
            inst(17, 5, 3, 2),
            inst(80, NONE, 3, 0),
            imm(3, x | 4),
            inst(10, 4, 3, 1),
            inst(17, 5, 3, 2),
            inst(80, NONE, 3, 0),
            inst(17, 6, 3, 2),
            inst(19, 7, 6, 1),
            inst(18, 7, 7, 5),
            inst(82, NONE, 7, 0),
        ]);
        blocks.extend(
            [
                block(i, 4, b + 1, b + 2),
                block(i + 4, 4, b + 3, NONE),
                block(i + 8, 4, b + 3, NONE),
                block(i + 12, 4, NONE, NONE),
            ]
            .map(|b| MirWaveBlock { func_id: f, ..b }),
        );
    }
    let input = MirWaveInput {
        insts: &insts,
        blocks: &blocks,
        max_rounds: 0,
    };
    let oracle = check(Some(engine), &insts, &blocks, 0);
    assert_eq!(oracle.report.rounds, 3);
    let mut samples = Vec::new();
    for _ in 0..5 {
        let w = engine.gpu_mir_dataflow_wave(&input).unwrap();
        assert!(w.report.converged);
        assert_eq!(w.report.gpu_dispatches, 8);
        assert_eq!(w.report.queue_submits, 1);
        same("repeat folded", &oracle.folded, &w.folded);
        same("repeat bits", &oracle.known_bits, &w.known_bits);
        same("repeat live", &oracle.liveness, &w.liveness);
        same("repeat dead", &oracle.dead, &w.dead);
        samples.push((w.report.compute_time, w.report.wall_time));
    }
    samples.sort_unstable();
    let (compute, wall) = samples[2];
    println!(
        "MIR wave: {} {:?}, {} functions {} blocks {} instructions, median of 5 submit-to-fence {:.3} ms ({:.2} M inst/s, {:.2} GB/s MIR), same-run wall {:.3} ms",
        engine.probe.device_name,
        engine.transport(),
        count,
        blocks.len(),
        insts.len(),
        compute.as_secs_f64() * 1e3,
        insts.len() as f64 / compute.as_secs_f64() / 1e6,
        size_of_val(&*insts) as f64 / compute.as_secs_f64() / 1e9,
        wall.as_secs_f64() * 1e3
    );
}
