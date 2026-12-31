#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use gpucc_driver::fatbin::{
    EM_AARCH64, EM_X86_64, FATBIN_HEADER_SIZE, FATBIN_INNER_HEADER_SIZE, FATBIN_MAGIC,
    FATBINC_MAGIC, FatbinImage, FatbinImageKind, FatbinPackOptions, HostElfArch,
    R_AARCH64_ABS64, R_X86_64_64, SHF_ALLOC, SHF_GNU_RETAIN, SHF_WRITE, build_fatbin_container,
    pack_fatbin_elf_object, parse_fatbin_container,
};

const NIX_PTXAS_FALLBACK: &str =
    "/nix/store/2gg9bplwmbxjpd7fzy1bsrw9p29di8g1-cuda13.5-cuda_nvcc-13.5.37/bin/ptxas";
const NIX_CUOBJDUMP_FALLBACK: &str =
    "/nix/store/4qwl75nxmrgv1kqihmzpk1rj9sxw1m11-cuda13.5-cuda_cuobjdump-13.5.76/bin/cuobjdump";

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempTestDir(PathBuf);

impl TempTestDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "gpucc-driver-fatbin-{tag}-{}-{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn try_resolve_tool(bin_name: &str, nix_fallback: &str) -> Option<PathBuf> {
    if let Ok(status) = Command::new(bin_name).arg("--version").output()
        && status.status.success()
    {
        return Some(PathBuf::from(bin_name));
    }
    let fb = PathBuf::from(nix_fallback);
    fb.exists().then_some(fb)
}

fn sample_ptx(ptx_ver: &str, sm_target: &str, kernel_name: &str) -> String {
    format!(
        r#".version {ptx_ver}
.target {sm_target}
.address_size 64

.visible .entry {kernel_name}(
    .param .f32 param_alpha,
    .param .u64 param_x,
    .param .u64 param_y,
    .param .u32 param_n
)
{{
    .reg .pred %p<2>;
    .reg .f32 %f<4>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<7>;

    ld.param.f32 %f1, [param_alpha];
    ld.param.u64 %rd1, [param_x];
    ld.param.u64 %rd2, [param_y];
    ld.param.u32 %r1, [param_n];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r2, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra DONE;

    mul.wide.u32 %rd3, %r2, 4;
    add.s64 %rd4, %rd1, %rd3;
    add.s64 %rd5, %rd2, %rd3;
    ld.global.f32 %f2, [%rd4];
    ld.global.f32 %f3, [%rd5];
    fma.rn.f32 %f3, %f1, %f2, %f3;
    st.global.f32 [%rd5], %f3;

DONE:
    ret;
}}
"#
    )
}

fn assemble_ptx_to_cubin_or_stub(dir: &Path, sm_arch: &str, ptx_src: &str) -> (Vec<u8>, bool) {
    let Some(ptxas) = try_resolve_tool("ptxas", NIX_PTXAS_FALLBACK) else {
        // Pure-FOSS sandbox fallback (`allowUnfree = false`): valid 64-byte ELF64 header stub
        let mut stub = vec![0u8; 64];
        stub[0..8].copy_from_slice(b"\x7fELF\x02\x01\x01\x33");
        return (stub, false);
    };
    let ptx_path = dir.join(format!("kernel_{sm_arch}.ptx"));
    let cubin_path = dir.join(format!("kernel_{sm_arch}.cubin"));
    fs::write(&ptx_path, ptx_src).expect("write ptx file");

    let out = Command::new(&ptxas)
        .arg(format!("-arch={sm_arch}"))
        .arg(&ptx_path)
        .arg("-o")
        .arg(&cubin_path)
        .output()
        .expect("invoke ptxas");
    assert!(
        out.status.success(),
        "ptxas failed for {sm_arch}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    (fs::read(&cubin_path).expect("read assembled cubin"), true)
}

#[derive(Debug)]
struct ParsedElfSection {
    name: String,
    sh_type: u32,
    sh_flags: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u64,
}

fn inspect_elf64_sections(elf: &[u8]) -> (u16, Vec<ParsedElfSection>) {
    assert_eq!(&elf[0..4], b"\x7fELF");
    assert_eq!(elf[4], 2); // ELFCLASS64
    assert_eq!(elf[5], 1); // ELFDATA2LSB
    let e_type = u16::from_le_bytes([elf[16], elf[17]]);
    assert_eq!(e_type, 1); // ET_REL
    let e_machine = u16::from_le_bytes([elf[18], elf[19]]);
    let e_shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
    let e_shentsize = u16::from_le_bytes([elf[58], elf[59]]) as usize;
    let e_shnum = u16::from_le_bytes([elf[60], elf[61]]) as usize;
    let e_shstrndx = u16::from_le_bytes([elf[62], elf[63]]) as usize;
    assert_eq!(e_shentsize, 64);

    let shstr_hdr_off = e_shoff + e_shstrndx * 64;
    let shstr_off =
        u64::from_le_bytes(elf[shstr_hdr_off + 24..shstr_hdr_off + 32].try_into().unwrap())
            as usize;
    let shstr_sz =
        u64::from_le_bytes(elf[shstr_hdr_off + 32..shstr_hdr_off + 40].try_into().unwrap())
            as usize;
    let shstr = &elf[shstr_off..shstr_off + shstr_sz];

    let mut secs = Vec::with_capacity(e_shnum);
    for idx in 0..e_shnum {
        let base = e_shoff + idx * 64;
        let sh_name = u32::from_le_bytes(elf[base..base + 4].try_into().unwrap()) as usize;
        let end = shstr[sh_name..]
            .iter()
            .position(|&b| b == 0)
            .map(|p| sh_name + p)
            .unwrap_or(shstr.len());
        let name = String::from_utf8_lossy(&shstr[sh_name..end]).into_owned();
        let sh_type = u32::from_le_bytes(elf[base + 4..base + 8].try_into().unwrap());
        let sh_flags = u64::from_le_bytes(elf[base + 8..base + 16].try_into().unwrap());
        let sh_offset = u64::from_le_bytes(elf[base + 24..base + 32].try_into().unwrap());
        let sh_size = u64::from_le_bytes(elf[base + 32..base + 40].try_into().unwrap());
        let sh_link = u32::from_le_bytes(elf[base + 40..base + 44].try_into().unwrap());
        let sh_info = u32::from_le_bytes(elf[base + 44..base + 48].try_into().unwrap());
        let sh_addralign = u64::from_le_bytes(elf[base + 48..base + 56].try_into().unwrap());
        secs.push(ParsedElfSection {
            name,
            sh_type,
            sh_flags,
            sh_offset,
            sh_size,
            sh_link,
            sh_info,
            sh_addralign,
        });
    }
    (e_machine, secs)
}

#[test]
fn real_ptxas_sm90_cubin_and_ptx_fatbin_verified_by_nvidia_cuobjdump() {
    let tmp = TempTestDir::new("sm90");
    let cuobjdump = try_resolve_tool("cuobjdump", NIX_CUOBJDUMP_FALLBACK);

    // 1. Assemble real PTX 8.0 kernel to an sm_90 ELF cubin using NVIDIA `ptxas` (or ELF stub in pure-FOSS sandbox).
    let ptx_text = sample_ptx("8.0", "sm_90", "vec_fma_sm90");
    let (cubin_sm90, has_real_cubin) = assemble_ptx_to_cubin_or_stub(tmp.path(), "sm_90", &ptx_text);

    // 2. Pack BOTH `sm_90` cubin (`Kind = 2`) and `compute_90` PTX (`Kind = 1`) into fatbin `.o`
    //    across both `EM_AARCH64` and `EM_X86_64`.
    let images = vec![
        FatbinImage::cubin(90, cubin_sm90),
        FatbinImage::ptx(90, 8, 0, ptx_text.as_bytes()),
    ];

    // Verify raw container header invariants (16B outer + 72B `0x48` inner + `reserved2c == 0`).
    let raw_fatbin = build_fatbin_container(&images, true).expect("build fatbin container");
    assert_eq!(
        u32::from_le_bytes(raw_fatbin[0..4].try_into().unwrap()),
        FATBIN_MAGIC
    );
    assert_eq!(
        u16::from_le_bytes(raw_fatbin[6..8].try_into().unwrap()),
        FATBIN_HEADER_SIZE
    );
    let parsed_entries = parse_fatbin_container(&raw_fatbin).expect("parse fatbin");
    assert_eq!(parsed_entries.len(), 2);
    assert_eq!(parsed_entries[0].kind, FatbinImageKind::ElfCubin);
    assert_eq!(parsed_entries[0].header.header_size, FATBIN_INNER_HEADER_SIZE);
    assert_eq!(parsed_entries[0].header.reserved2c, 0);
    assert_eq!(parsed_entries[0].header.padded_payload_sz % 8, 0);
    assert_eq!(parsed_entries[1].kind, FatbinImageKind::Ptx);
    assert_eq!(parsed_entries[1].header.header_size, FATBIN_INNER_HEADER_SIZE);
    assert_eq!(parsed_entries[1].header.reserved2c, 0);
    assert_eq!(parsed_entries[1].header.padded_payload_sz % 8, 0);

    for (arch, expected_em, expected_reloc) in [
        (HostElfArch::AArch64, EM_AARCH64, R_AARCH64_ABS64),
        (HostElfArch::X86_64, EM_X86_64, R_X86_64_64),
    ] {
        let obj_bytes = pack_fatbin_elf_object(
            &images,
            &FatbinPackOptions {
                host_arch: arch,
                rdc: false,
                module_id: None,
                global_wrapper_symbol: Some("__cuda_fatbin_wrapper".to_string()),
                scrub_nix_store_paths: true,
            },
        )
        .expect("pack fatbin .o");

        // Structural ELF64 ABI verification.
        let (em, secs) = inspect_elf64_sections(&obj_bytes);
        assert_eq!(em, expected_em);

        let fat_sec = secs.iter().find(|s| s.name == ".nv_fatbin").expect(".nv_fatbin");
        assert_eq!(fat_sec.sh_flags, SHF_ALLOC | SHF_GNU_RETAIN);
        assert_eq!(fat_sec.sh_addralign, 8);
        assert_eq!(fat_sec.sh_offset % 8, 0);

        let seg_idx = secs
            .iter()
            .position(|s| s.name == ".nvFatBinSegment")
            .expect(".nvFatBinSegment");
        let seg_sec = &secs[seg_idx];
        assert_eq!(seg_sec.sh_flags, SHF_ALLOC | SHF_WRITE | SHF_GNU_RETAIN);
        assert_eq!(seg_sec.sh_size, 24);
        let wrap_off = seg_sec.sh_offset as usize;
        let wrap_magic = u32::from_le_bytes(obj_bytes[wrap_off..wrap_off + 4].try_into().unwrap());
        let wrap_ver =
            u32::from_le_bytes(obj_bytes[wrap_off + 4..wrap_off + 8].try_into().unwrap());
        let wrap_data =
            u64::from_le_bytes(obj_bytes[wrap_off + 8..wrap_off + 16].try_into().unwrap());
        let wrap_fn =
            u64::from_le_bytes(obj_bytes[wrap_off + 16..wrap_off + 24].try_into().unwrap());
        assert_eq!(wrap_magic, FATBINC_MAGIC);
        assert_eq!(wrap_ver, 1);
        assert_eq!(wrap_data, 0);
        assert_eq!(wrap_fn, 0);

        let rela_sec = secs
            .iter()
            .find(|s| s.name == ".rela.nvFatBinSegment")
            .expect(".rela.nvFatBinSegment");
        let symtab_idx = secs
            .iter()
            .position(|s| s.name == ".symtab")
            .expect(".symtab");
        assert_eq!(rela_sec.sh_type, 4); // SHT_RELA
        assert_eq!(rela_sec.sh_link, symtab_idx as u32);
        assert_eq!(rela_sec.sh_info, seg_idx as u32);
        assert_eq!(rela_sec.sh_size, 24);
        let r_off = rela_sec.sh_offset as usize;
        let r_offset = u64::from_le_bytes(obj_bytes[r_off..r_off + 8].try_into().unwrap());
        let r_info = u64::from_le_bytes(obj_bytes[r_off + 8..r_off + 16].try_into().unwrap());
        let r_addend = i64::from_le_bytes(obj_bytes[r_off + 16..r_off + 24].try_into().unwrap());
        assert_eq!(r_offset, 8);
        assert_eq!((r_info & 0xffff_ffff) as u32, expected_reloc);
        assert_eq!(r_info >> 32, 1); // symbol 1 = STT_SECTION(.nv_fatbin)
        assert_eq!(r_addend, 0);

        let gnu_stack = secs
            .iter()
            .find(|s| s.name == ".note.GNU-stack")
            .expect(".note.GNU-stack");
        assert_eq!(gnu_stack.sh_flags, 0, ".note.GNU-stack must be non-executable");

        // 3. Official NVIDIA `cuobjdump -elf` and `cuobjdump -ptx` verification (when present)!
        if let Some(cuobjdump) = &cuobjdump
            && has_real_cubin
        {
            let obj_path = tmp.path().join(format!("fatbin_{expected_em}.o"));
            fs::write(&obj_path, &obj_bytes).expect("write .o");

            let elf_dump = Command::new(cuobjdump)
                .arg("-elf")
                .arg(&obj_path)
                .output()
                .expect("invoke cuobjdump -elf");
            assert!(
                elf_dump.status.success(),
                "cuobjdump -elf failed: {}",
                String::from_utf8_lossy(&elf_dump.stderr)
            );
            let elf_stdout = String::from_utf8_lossy(&elf_dump.stdout);
            assert!(elf_stdout.contains("Fatbin elf code:"), "{elf_stdout}");
            assert!(elf_stdout.contains("arch = sm_90"), "{elf_stdout}");
            assert!(elf_stdout.contains("compile_size = 64bit"), "{elf_stdout}");
            assert!(elf_stdout.contains(".text.vec_fma_sm90"), "{elf_stdout}");

            let ptx_dump = Command::new(cuobjdump)
                .arg("-ptx")
                .arg(&obj_path)
                .output()
                .expect("invoke cuobjdump -ptx");
            assert!(
                ptx_dump.status.success(),
                "cuobjdump -ptx failed: {}",
                String::from_utf8_lossy(&ptx_dump.stderr)
            );
            let ptx_stdout = String::from_utf8_lossy(&ptx_dump.stdout);
            assert!(ptx_stdout.contains("Fatbin ptx code:"), "{ptx_stdout}");
            assert!(ptx_stdout.contains("arch = sm_90"), "{ptx_stdout}");
            assert!(ptx_stdout.contains("code version = [8,0]"), "{ptx_stdout}");
            assert!(
                ptx_stdout.contains(".visible .entry vec_fma_sm90"),
                "{ptx_stdout}"
            );
            if expected_em == EM_AARCH64 {
                println!("=== cuobjdump -elf (EM_AARCH64 .o) ===\n{elf_stdout}");
                println!("=== cuobjdump -ptx (EM_AARCH64 .o) ===\n{ptx_stdout}");
            }
        }
    }
}

#[test]
fn multi_arch_sm89_sm90_sm120_and_rdc_relfatbin_verified_by_cuobjdump() {
    let tmp = TempTestDir::new("multi_rdc");
    let cuobjdump = try_resolve_tool("cuobjdump", NIX_CUOBJDUMP_FALLBACK);

    let ptx89 = sample_ptx("8.0", "sm_89", "kern_multi");
    let ptx90 = sample_ptx("8.0", "sm_90", "kern_multi");
    let ptx120 = sample_ptx("8.7", "sm_120", "kern_multi");

    let (cubin89, c89_real) = assemble_ptx_to_cubin_or_stub(tmp.path(), "sm_89", &ptx89);
    let (cubin90, c90_real) = assemble_ptx_to_cubin_or_stub(tmp.path(), "sm_90", &ptx90);
    let (cubin120, c120_real) = assemble_ptx_to_cubin_or_stub(tmp.path(), "sm_120", &ptx120);

    let images = vec![
        FatbinImage::cubin(89, cubin89),
        FatbinImage::cubin(90, cubin90),
        FatbinImage::cubin(120, cubin120),
        FatbinImage::ptx(120, 8, 7, ptx120.into_bytes()),
    ];

    let rdc_obj = pack_fatbin_elf_object(
        &images,
        &FatbinPackOptions {
            host_arch: HostElfArch::AArch64,
            rdc: true,
            module_id: None,
            global_wrapper_symbol: None,
            scrub_nix_store_paths: true,
        },
    )
    .expect("pack multi-arch RDC fatbin .o");

    let (_, secs) = inspect_elf64_sections(&rdc_obj);
    assert!(secs.iter().all(|s| s.name != ".nv_fatbin"));
    assert!(secs.iter().any(|s| s.name == "__nv_relfatbin"));

    let mod_sec = secs
        .iter()
        .find(|s| s.name == "__nv_module_id")
        .expect("__nv_module_id present when rdc == true");
    assert_eq!(mod_sec.sh_flags, SHF_ALLOC | SHF_GNU_RETAIN);
    assert_eq!(mod_sec.sh_addralign, 32);
    assert_eq!(mod_sec.sh_offset % 32, 0);
    let mod_slice =
        &rdc_obj[mod_sec.sh_offset as usize..(mod_sec.sh_offset + mod_sec.sh_size) as usize];
    assert!(mod_slice.starts_with(b"_"));
    assert!(mod_slice.ends_with(&[0]));

    if let Some(cuobjdump) = &cuobjdump
        && c89_real
        && c90_real
        && c120_real
    {
        let obj_path = tmp.path().join("multi_rdc.o");
        fs::write(&obj_path, &rdc_obj).expect("write multi_rdc.o");

        let dump = Command::new(cuobjdump)
            .arg("-elf")
            .arg("-ptx")
            .arg(&obj_path)
            .output()
            .expect("run cuobjdump on multi-arch RDC .o");
        assert!(
            dump.status.success(),
            "cuobjdump failed on multi-arch RDC .o: {}",
            String::from_utf8_lossy(&dump.stderr)
        );
        let stdout = String::from_utf8_lossy(&dump.stdout);
        assert!(stdout.contains("arch = sm_89"), "{stdout}");
        assert!(stdout.contains("arch = sm_90"), "{stdout}");
        assert!(stdout.contains("arch = sm_120"), "{stdout}");
        assert!(stdout.contains("Fatbin ptx code:"), "{stdout}");
        assert!(stdout.contains(".visible .entry kern_multi"), "{stdout}");
    }
}
