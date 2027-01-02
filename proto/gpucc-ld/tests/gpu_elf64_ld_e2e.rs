//! Full ELF images, not kernel snapshots. Each transport/ICD has its own
//! process: no mutating the environment of another test or a cached device.
#![cfg(target_os = "linux")]

mod common;

use common::elfkit::{Elf, ObjBuilder, RawSymSpec, serialize_et_rel};
use gpucc_ehframe::{Arch as EhArch, EhFrameBuilder, EhFrameHdr, FrameUnwindPlan};
use gpucc_hal::{HybridBackend, MemoryTransport, SelectionEnv};
use gpucc_ld::elf::*;
use gpucc_ld::{
    BuildIdStyle, IcfMode, LinkOutput, LinkerConfig, MappedInput, SealedMemfd, default_backend,
    link_mapped_inputs_with_backend, link_sealed_memfds_with_backend,
};
use std::env;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

const RX: u64 = SHF_ALLOC | SHF_EXECINSTR;
const RW: u64 = SHF_ALLOC | SHF_WRITE;

fn instructions(arch: Arch, arm: &[u32], x86: &[u8]) -> Vec<u8> {
    match arch {
        Arch::AArch64 => arm.iter().flat_map(|v| v.to_le_bytes()).collect(),
        Arch::X86_64 => x86.to_vec(),
    }
}

fn entry(arch: Arch) -> Vec<u8> {
    let mut obj = ObjBuilder::new(arch.e_machine());
    // call init; call answer; exit(result). On x86 the two rel32 fields
    // start at +1 and +6: disjoint bytes but a *shared* aligned u32.
    let code = instructions(
        arch,
        &[0x9400_0000, 0x9400_0000, 0xd280_0ba8, 0xd400_0001],
        &[
            0xe8, 0, 0, 0, 0, 0xe8, 0, 0, 0, 0, 0x89, 0xc7, 0xb8, 60, 0, 0, 0, 0x0f, 0x05,
        ],
    );
    let text = obj.sec(".text.start", RX, 16, &code);
    obj.def("_start", STB_GLOBAL, STT_FUNC, text, 0, code.len() as u64);
    for (n, name) in ["init", "answer"].into_iter().enumerate() {
        let sym = obj.undef(name, STB_GLOBAL);
        match arch {
            Arch::AArch64 => obj.reloc(text, n as u64 * 4, sym, R_AARCH64_CALL26, 0),
            Arch::X86_64 => obj.reloc(text, n as u64 * 5 + 1, sym, R_X86_64_PLT32, -4),
        }
    }
    obj.build()
}

fn definitions(arch: Arch) -> [Vec<u8>; 2] {
    let mut obj = ObjBuilder::new(arch.e_machine());
    // add 33 to the return value of init(). Include a discardable FDE.
    let code = instructions(arch, &[0x1100_8400, 0xd65f_03c0], &[0x83, 0xc0, 33, 0xc3]);
    let eh_arch = if arch == Arch::AArch64 {
        EhArch::Aarch64
    } else {
        EhArch::X86_64
    };
    let mut eh = EhFrameBuilder::new(eh_arch);
    for (name, bind) in [("answer", STB_GLOBAL), ("dead", STB_LOCAL)] {
        let sec = obj.sec(&format!(".text.{name}"), RX, 256, &code);
        obj.def(name, bind, STT_FUNC, sec, 0, code.len() as u64);
        let label = format!(".L{name}");
        obj.def(&label, STB_LOCAL, STT_FUNC, sec, 0, code.len() as u64);
        eh.add_function(&FrameUnwindPlan::new(eh_arch, label, code.len() as u32))
            .unwrap();
    }
    let frame = eh.finish(false);
    let sec = obj.sec(".eh_frame", SHF_ALLOC, 8, &frame.bytes);
    obj.secs[sec].sh_type = eh_arch.eh_frame_section_type();
    for r in frame.relocs {
        let sym = obj.syms.iter().position(|s| s.name == r.symbol).unwrap();
        obj.reloc(sec, r.offset, sym, r.r_type, r.addend);
    }
    let answer = obj.build();

    let mut obj = ObjBuilder::new(arch.e_machine());
    // Load state through a real (unrelaxed) GOT slot, including a
    // REX_GOTPCRELX displacement whose PC bias is -4.
    let code = instructions(
        arch,
        &[0x9000_0000, 0xf940_0000, 0xb940_0000, 0xd65f_03c0],
        &[0x48, 0x8b, 0x05, 0, 0, 0, 0, 0x8b, 0, 0xc3],
    );
    let text = obj.sec(".text.init", RX, 4, &code);
    obj.def("init", STB_GLOBAL, STT_FUNC, text, 0, code.len() as u64);
    obj.def("answer", STB_WEAK, STT_FUNC, text, 0, code.len() as u64);
    let data = obj.sec(".data", RW | SHF_GNU_RETAIN, 8, &[0; 24]);
    obj.def("refs", STB_GLOBAL, STT_OBJECT, data, 0, 16);
    let cache = obj.def("cache", STB_WEAK, STT_OBJECT, data, 16, 8);
    let state = obj.def("state", STB_GLOBAL, STT_OBJECT, data, 16, 8);
    obj.secs[data].data[16] = 9;
    match arch {
        Arch::X86_64 => obj.reloc(text, 3, state, R_X86_64_REX_GOTPCRELX, -4),
        Arch::AArch64 => {
            obj.reloc(text, 0, state, R_AARCH64_ADR_GOT_PAGE, 0);
            obj.reloc(text, 4, state, R_AARCH64_LD64_GOT_LO12_NC, 0);
        }
    }
    let abs = if arch == Arch::AArch64 {
        R_AARCH64_ABS64
    } else {
        R_X86_64_64
    };
    obj.reloc(data, 0, cache, abs, 0);
    obj.reloc(data, 8, state, abs, 0);
    [answer, obj.build()]
}

fn commons(arch: Arch, align: u64, size: u64) -> Vec<u8> {
    let syms = ["cache", "state"].map(|name| RawSymSpec {
        name,
        bind: STB_GLOBAL,
        st_type: STT_OBJECT,
        st_other: STV_DEFAULT,
        shndx: SHN_COMMON,
        value: align,
        size,
    });
    serialize_et_rel(arch.e_machine(), &[], &syms, &[])
}

fn archive(members: &[Vec<u8>]) -> Vec<u8> {
    let mut ar = b"!<arch>\n".to_vec();
    for (i, member) in members.iter().enumerate() {
        let name = format!("{i}.o/");
        ar.extend_from_slice(
            format!(
                "{name:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
                0,
                0,
                0,
                "100644",
                member.len()
            )
            .as_bytes(),
        );
        ar.extend_from_slice(member);
        if ar.len() % 2 != 0 {
            ar.push(b'\n');
        }
    }
    ar
}

fn loader(arch: Arch) -> Option<String> {
    let (cc, name) = match arch {
        Arch::AArch64 => ("gcc", "ld-linux-aarch64.so.1"),
        Arch::X86_64 => (
            if cfg!(target_arch = "x86_64") {
                "gcc"
            } else {
                "x86_64-unknown-linux-gnu-gcc"
            },
            "ld-linux-x86-64.so.2",
        ),
    };
    let out = Command::new(cc)
        .arg(format!("--print-file-name={name}"))
        .output()
        .ok()?;
    let path = String::from_utf8(out.stdout).ok()?.trim().to_owned();
    (out.status.success() && Path::new(&path).is_file()).then_some(path)
}

fn run(dir: &Path, exe: &Path, arch: Arch) {
    let mut cmd = match arch {
        Arch::AArch64 if cfg!(target_arch = "aarch64") => Command::new(exe),
        Arch::X86_64 if cfg!(target_arch = "x86_64") => Command::new(exe),
        _ => {
            let tool = if arch == Arch::X86_64 {
                "qemu-x86_64"
            } else {
                "qemu-aarch64"
            };
            if !common::require_host_tools("ELF64 execution", &[tool]) {
                return;
            }
            let mut cmd = Command::new(tool);
            cmd.arg(exe);
            cmd
        }
    };
    let out = cmd.env("LD_LIBRARY_PATH", dir).output().unwrap();
    assert_eq!(out.status.code(), Some(42), "{cmd:?} {out:?}");
    println!(
        "{arch:?} {} exit 42 via {:?}",
        exe.display(),
        cmd.get_program()
    );
}

fn check_image(
    backend: &HybridBackend,
    before: u64,
    dir: &Path,
    reference: bool,
    name: &str,
    image: &LinkOutput,
) -> PathBuf {
    let stats = backend.stats();
    let dispatches = stats.gpu_dispatches - before;
    assert_eq!(stats.last_gpu_error, None);
    assert_eq!(
        dispatches > 0,
        backend.is_vulkan(),
        "{name}: {}",
        backend.describe()
    );
    assert!(image.stats.wave_relocs >= 2, "{name}: {:?}", image.stats);
    let path = dir.join(name);
    let expected = dir.join(format!("{name}.ref"));
    if reference {
        fs::write(expected, &image.bytes).unwrap();
    } else {
        let cpu = fs::read(expected).unwrap();
        assert!(
            image.bytes == cpu,
            "{name} first different byte: {:?}",
            image.bytes.iter().zip(&cpu).position(|(a, b)| a != b)
        );
    }
    fs::write(&path, &image.bytes).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
    println!(
        "{name}: {} bytes {} wave patches {dispatches} GPU dispatches",
        image.bytes.len(),
        image.stats.wave_relocs
    );
    path
}

fn suite(backend: &HybridBackend, root: &Path, reference: bool) {
    for arch in [Arch::AArch64, Arch::X86_64] {
        let dir = root.join(arch.name());
        fs::create_dir_all(&dir).unwrap();
        let start = entry(arch);
        let defs = definitions(arch);
        let ar = archive(&defs);
        let c1 = commons(arch, 8, 64);
        let c2 = commons(arch, 32, 16);
        let config = LinkerConfig {
            gc_sections: true,
            icf: IcfMode::Safe,
            // Force an AArch64 veneer without a 128 MiB allocation per test.
            veneer_range_bytes: 64,
            eh_frame_hdr: true,
            build_id: BuildIdStyle::Fast,
            ..Default::default()
        };
        let memfds = [
            ("start.o", &start),
            ("c1.o", &c1),
            ("c2.o", &c2),
            ("libflow.a", &ar),
        ]
        .map(|(name, bytes)| (name, SealedMemfd::create_from_bytes(name, bytes).unwrap()));
        let inputs = memfds.each_ref().map(|(name, fd)| (*name, fd));
        let before = backend.stats().gpu_dispatches;
        let exe = link_sealed_memfds_with_backend(&inputs, &config, backend).unwrap();
        let got_patches = if arch == Arch::AArch64 { 2 } else { 1 };
        assert_eq!(exe.stats.wave_relocs, 4 + got_patches);
        if arch == Arch::AArch64 {
            assert!(exe.stats.veneers_inserted > 0);
        }
        assert_eq!(exe.stats.extracted_archive_members, 2);
        assert!(exe.stats.gc_dead_sections_removed > 0);
        let path = check_image(backend, before, &dir, reference, "static", &exe);
        run(&dir, &path, arch);

        let [answer, init] = defs;
        let inputs = [
            ("init.o", init),
            ("answer.o", answer),
            ("c1.o", c1),
            ("c2.o", c2),
        ]
        .map(|(name, data)| MappedInput::from_vec(name, data));
        let before = backend.stats().gpu_dispatches;
        let dso = link_mapped_inputs_with_backend(
            &inputs,
            &LinkerConfig {
                output_kind: OutputKind::SharedLib,
                soname: Some("libflow.so".into()),
                ..config.clone()
            },
            backend,
        )
        .unwrap();
        assert_eq!(dso.stats.wave_relocs, 2 + got_patches);
        check_image(backend, before, &dir, reference, "libflow.so", &dso);
        for image in [&exe, &dso] {
            let elf = Elf::parse(&image.bytes);
            assert_eq!(elf.sym("cache").size, 64);
            assert_eq!(elf.sym("cache").value % 32, 0);
            assert_eq!(elf.sym("state").size, 8);
            assert_eq!(elf.sym("answer").bind(), STB_GLOBAL);
            assert!(elf.try_sym("dead").is_none());
            let hdr = elf.sec(".eh_frame_hdr").unwrap();
            let hdr = EhFrameHdr::parse(
                &image.bytes[hdr.offset as usize..][..hdr.size as usize],
                hdr.addr,
            )
            .unwrap();
            assert_eq!(hdr.entries.len(), 1);
            assert_eq!(hdr.entries[0].initial_pc, elf.sym("answer").value);
            assert!(elf.sec(".note.gnu.build-id").is_some());
            if elf.e_type() == ET_DYN {
                assert!(elf.sec(".gnu.hash").is_some());
                assert!(elf.relas(".rela.dyn").len() >= 2);
            } else {
                assert_eq!(elf.u64_at(elf.sym("refs").value), elf.sym("cache").value);
            }
        }
        let ld = loader(arch);
        let inputs = [
            MappedInput::from_vec("start.o", start),
            MappedInput::from_vec("libflow.so", dso.bytes),
        ];
        let before = backend.stats().gpu_dispatches;
        let pie = link_mapped_inputs_with_backend(
            &inputs,
            &LinkerConfig {
                output_kind: OutputKind::PieExec,
                dynamic_linker: ld.clone(),
                bind_now: true,
                ..config
            },
            backend,
        )
        .unwrap();
        assert_eq!(pie.stats.plt_entries, 2);
        let path = check_image(backend, before, &dir, reference, "pie", &pie);
        if ld.is_some() {
            run(&dir, &path, arch);
        }
    }
}

#[test]
fn elf64_images_and_execution() {
    let backend = default_backend();
    assert!(std::ptr::eq(backend, default_backend()));
    if let Some(root) = env::var_os("GPUCC_LD_E2E_DIR") {
        let cpu = SelectionEnv::from_process_env().forbids_vulkan().is_some();
        println!("{}", backend.describe());
        assert_eq!(backend.is_vulkan(), !cpu, "{}", backend.describe());
        if let Some(probe) = backend.vulkan_device() {
            let expected = if env::var("GPUCC_VK_TRANSPORT").as_deref() == Ok("staged")
                || !probe.has_coherent_cached_unified_memory()
            {
                MemoryTransport::StagedDeviceLocal
            } else {
                MemoryTransport::ZeroCopyUma
            };
            assert_eq!(backend.memory_transport(), Some(expected));
            assert!(backend.vulkan_engine().unwrap().supports_elf64_link());
            if env::var_os("GPUCC_LD_E2E_LVP").is_some() {
                assert!(probe.device_name.contains("llvmpipe"));
            }
        }
        suite(
            backend,
            Path::new(&root),
            env::var_os("GPUCC_LD_E2E_REFERENCE").is_some(),
        );
        return;
    }
    let root = env::temp_dir().join(format!("gpucc-ld-e2e-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let forced_cpu = SelectionEnv::from_process_env().forbids_vulkan().is_some();
    let child = || {
        let mut cmd = Command::new(env::current_exe().unwrap());
        cmd.args(["--exact", "elf64_images_and_execution", "--nocapture"])
            .env("GPUCC_LD_E2E_DIR", &root);
        cmd
    };
    let run_child = |cmd: &mut Command, validation| {
        let out = cmd.output().unwrap();
        let text = format!(
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            out.status.success() && text.contains("test result: ok. 1 passed"),
            "{text}"
        );
        if validation {
            assert!(
                text.contains("- Synchronization"),
                "validation unavailable: {text}"
            );
            for finding in [
                "Validation Error",
                "Validation Warning",
                "Validation Performance Warning",
                "VUID-",
                "SYNC-HAZARD",
            ] {
                assert!(!text.contains(finding), "{text}");
            }
        }
        println!("{text}");
    };
    if forced_cpu {
        assert!(!backend.is_vulkan());
        suite(backend, &root, true);
    } else {
        // Make the reference in a fresh, truly GPU-less process, not with
        // a tiny input/grain threshold or a second link on the same device.
        run_child(
            child()
                .env("GPUCC_PURE_SANDBOX", "1")
                .env("GPUCC_LD_E2E_REFERENCE", "1"),
            false,
        );
        run_child(child().env("GPUCC_FORCE_CPU", "1"), false);
        if Path::new("/dev/nvidia0").exists()
            && env::var_os("VK_DRIVER_FILES").is_none()
            && env::var_os("VK_ICD_FILENAMES").is_none()
            && env::var_os("VULKAN_LIB").is_none()
        {
            assert!(
                backend
                    .vulkan_device()
                    .is_some_and(|p| p.device_name.contains("NVIDIA")),
                "{}",
                backend.describe()
            );
        }
        let available = backend
            .vulkan_engine()
            .is_some_and(|e| e.supports_elf64_link());
        if env::var_os("GPUCC_LAVAPIPE_ICD").is_some() {
            assert!(
                available,
                "expected Vulkan ELF64 support: {}",
                backend.describe()
            );
        }
        if available {
            for staged in [false, true] {
                for lvp in [false, true] {
                    let mut cmd = child();
                    if lvp {
                        let Some(icd) = env::var_os("GPUCC_LAVAPIPE_ICD") else {
                            continue;
                        };
                        cmd.env("VK_DRIVER_FILES", icd).env("GPUCC_LD_E2E_LVP", "1");
                    }
                    let validation = env::var_os("VK_LAYER_PATH").is_some();
                    if validation {
                        cmd.env("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation")
                            .env("VK_LAYER_VALIDATE_SYNC", "1")
                            .env("VK_LAYER_REPORT_FLAGS", "info,warn,perf,error");
                    }
                    run_child(
                        cmd.env("GPUCC_VK_TRANSPORT", if staged { "staged" } else { "auto" }),
                        validation,
                    );
                }
            }
        }
    }
    fs::remove_dir_all(root).unwrap();
}

/// Warm end-to-end linker API time, from mapped ET_REL inputs (including
/// ingestion) through final ELF headers and build ID. Not queue/fence time.
#[test]
#[ignore = "release throughput calibration"]
fn elf64_link_throughput() {
    const UNITS: usize = 128;
    const SECTIONS: usize = 512;
    const BYTES: usize = 256;
    let backend = default_backend();
    let cpu = HybridBackend::cpu_only(Default::default());
    let mut inputs = Vec::new();
    for unit in 0..UNITS {
        let mut obj = ObjBuilder::x86_64();
        let name = |i| format!("target_{i:08x}");
        let target = obj.undef(&name((unit + 1) % UNITS), STB_GLOBAL);
        for sec in 0..SECTIONS {
            let mut code = [0x90; BYTES];
            code[..11].copy_from_slice(&[0xe8, 0, 0, 0, 0, 0xe8, 0, 0, 0, 0, 0xc3]);
            let text = obj.sec(&format!(".text.{sec}"), RX, 16, &code);
            if sec == 0 {
                obj.def(&name(unit), STB_GLOBAL, STT_FUNC, text, 0, 11);
                if unit == 0 {
                    obj.def("_start", STB_GLOBAL, STT_FUNC, text, 0, 11);
                }
            }
            let other = obj.def(
                &format!("leaf_{unit}_{sec}"),
                STB_GLOBAL,
                STT_FUNC,
                text,
                10,
                1,
            );
            obj.reloc(text, 1, target, R_X86_64_PLT32, -4);
            obj.reloc(text, 6, other, R_X86_64_PC32, -4);
        }
        inputs.push(MappedInput::from_vec(format!("tu{unit}.o"), obj.build()));
    }
    let config = LinkerConfig {
        build_id: BuildIdStyle::Fast,
        ..Default::default()
    };
    let reference = link_mapped_inputs_with_backend(&inputs, &config, &cpu).unwrap();
    let input_bytes = inputs.iter().map(|i| i.bytes.len()).sum::<usize>();
    let expected = UNITS * SECTIONS * 2;
    for device in [&cpu, backend] {
        let mut times = Vec::new();
        let mut dispatches = 0;
        for rep in 0..10 {
            let before = device.stats().gpu_dispatches;
            let start = std::time::Instant::now();
            let result = link_mapped_inputs_with_backend(&inputs, &config, device).unwrap();
            let elapsed = start.elapsed();
            dispatches = device.stats().gpu_dispatches - before;
            assert_eq!(dispatches > 0, device.is_vulkan());
            assert_eq!(result.stats.wave_relocs, expected);
            assert!(result.bytes == reference.bytes);
            if rep >= 3 {
                times.push(elapsed);
            }
        }
        times.sort_unstable();
        let median = times[3];
        let rate = |n| n as f64 / median.as_secs_f64() / 1e6;
        println!(
            "{}: {dispatches} dispatches, {UNITS} objects, {input_bytes} input bytes, {} output bytes, {expected} RELAs; median of 7 {median:?} = {:.2} input MB/s, {:.2} output MB/s, {:.2} M RELA/s",
            device.describe(),
            reference.bytes.len(),
            rate(input_bytes),
            rate(reference.bytes.len()),
            rate(expected)
        );
    }
}

#[test]
fn ordered_overlaps_and_wide_prel32_do_not_exclude_neighboring_wave_sites() {
    let mut obj = ObjBuilder::aarch64();
    let sec = obj.sec(".text", RX, 16, &[0xff; 32]);
    let sym = obj.def("_start", STB_GLOBAL, STT_FUNC, sec, 0, 32);
    // Unsorted: two overlapping sites need ordered writes, then a PREL32
    // outside the wave's signed-only domain, then two ordinary wave sites.
    obj.reloc(sec, 8, sym, R_AARCH64_ABS64, 0);
    obj.reloc(sec, 12, sym, R_AARCH64_ABS32, 1);
    obj.reloc(sec, 4, sym, R_AARCH64_PREL32, 0x8000_0004);
    obj.reloc(sec, 20, sym, R_AARCH64_PREL64, -16);
    obj.reloc(sec, 0, sym, R_AARCH64_ABS32, 8);
    let inputs = [MappedInput::from_vec("composed.o", obj.build())];
    let config = LinkerConfig::default();
    let cpu = HybridBackend::cpu_only(Default::default());
    let got = link_mapped_inputs_with_backend(&inputs, &config, default_backend()).unwrap();
    assert_eq!(got.stats.wave_relocs, 2);
    let expected = link_mapped_inputs_with_backend(&inputs, &config, &cpu).unwrap();
    assert_eq!(got.bytes, expected.bytes);
    let elf = Elf::parse(&got.bytes);
    let p = elf.entry();
    assert_eq!(elf.u32_at(p), (p + 8) as u32);
    assert_eq!(elf.u32_at(p + 4), 0x8000_0000);
    assert_eq!(elf.u32_at(p + 8), p as u32);
    assert_eq!(elf.u32_at(p + 12), (p + 1) as u32);
    assert_eq!(elf.u64_at(p + 20), (-36_i64) as u64);
}

#[test]
fn zero_fill_above_four_gib_and_relocation_diagnostics() {
    let mut obj = ObjBuilder::x86_64();
    let text = obj.sec(".text", RX, 16, &[0; 16]);
    obj.def("_start", STB_GLOBAL, STT_FUNC, text, 0, 16);
    let bss = obj.nobits(".bss", RW, 1 << 32, 1 << 33);
    let sym = obj.def("data", STB_GLOBAL, STT_OBJECT, bss, 0, 8);
    obj.reloc(text, 1, sym, R_X86_64_64, 3);
    let link = |obj: &ObjBuilder| {
        let inputs = [MappedInput::from_vec("large.o", obj.build())];
        link_mapped_inputs_with_backend(&inputs, &LinkerConfig::default(), default_backend())
    };
    let output = link(&obj).unwrap();
    assert!(output.bytes.len() < 65536);
    assert_eq!(output.stats.wave_relocs, 1);
    let elf = Elf::parse(&output.bytes);
    assert_eq!(elf.sym("data").value, 1 << 32);
    assert_eq!(elf.u64_at(elf.entry() + 1), (1 << 32) + 3);
    obj.reloc(text, 10, sym, R_X86_64_PC32, -4);
    assert!(matches!(
        link(&obj),
        Err(LinkError::RelocOverflow {
            offset: 10,
            r_type: R_X86_64_PC32,
            ..
        })
    ));
}
