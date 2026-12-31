//! Zero-copy `MappedBytes` (`mmap` >= 4 KiB vs `Owned` < 4 KiB / 0-byte) & kernel-enforced
//! `SealedMemfd` immutability, adversarial fd rejection, and live ARM64 execution tests.

#![deny(unsafe_code)]
#![cfg(target_os = "linux")]

mod common;

use std::fs::{self, File};
use std::io::{self, Write};
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::process::Command;

use gpucc_ld::mmap_io::{F_SEAL_GROW, F_SEAL_SEAL, F_SEAL_SHRINK, F_SEAL_WRITE};
use gpucc_ld::{
    link_files, link_mapped_inputs, link_raw_inputs, link_sealed_memfds, IcfMode, LinkerConfig,
    MappedBytes, MappedInput, RawInput, SealedMemfd, REQUIRED_IMMUTABLE_SEALS,
};

fn test_dir(sub: &str) -> PathBuf {
    let dir = PathBuf::from("/tmp/gpucc-ld-test").join(sub);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn test_sealed_memfd_kernel_eperm_and_regular_fd_rejection() {
    let payload = b"immutable_elf_object_payload_1234567890";
    let memfd = SealedMemfd::create_from_bytes("test_obj.o", payload).unwrap();
    assert_eq!(memfd.as_bytes(), payload);
    assert!(memfd.mapped_bytes().is_mmap_backed());

    let seals = memfd.seals().unwrap();
    let expected_all = F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE;
    assert_eq!(seals & expected_all, expected_all);
    assert_eq!(seals & REQUIRED_IMMUTABLE_SEALS, REQUIRED_IMMUTABLE_SEALS);

    // 1. Duplicate the underlying fd and attempt kernel `write(2)` and `ftruncate(2)`:
    //    BOTH MUST fail at the Linux kernel level with `EPERM` (`PermissionDenied`)!
    let dup_fd_write = memfd.as_fd().try_clone_to_owned().unwrap();
    let mut dup_file_write = File::from(dup_fd_write);
    let write_err = dup_file_write.write_all(b"MUTATE").unwrap_err();
    assert_eq!(
        write_err.kind(),
        io::ErrorKind::PermissionDenied,
        "kernel F_SEAL_WRITE must reject write() with EPERM, got {write_err:?}"
    );

    let dup_fd_trunc = memfd.as_fd().try_clone_to_owned().unwrap();
    let dup_file_trunc = File::from(dup_fd_trunc);
    let trunc_err = dup_file_trunc.set_len(4).unwrap_err();
    assert_eq!(
        trunc_err.kind(),
        io::ErrorKind::PermissionDenied,
        "kernel F_SEAL_SHRINK must reject ftruncate() with EPERM, got {trunc_err:?}"
    );

    let grow_err = dup_file_trunc.set_len(8192).unwrap_err();
    assert_eq!(
        grow_err.kind(),
        io::ErrorKind::PermissionDenied,
        "kernel F_SEAL_GROW must reject ftruncate() grow with EPERM, got {grow_err:?}"
    );

    // Verify original zero-copy mapped slice is 100% intact
    assert_eq!(memfd.as_bytes(), payload);

    // 2. Verify `SealedMemfd::from_sealed_fd` accepts a valid duplicated sealed fd
    let valid_dup = memfd.as_fd().try_clone_to_owned().unwrap();
    let reimported = SealedMemfd::from_sealed_fd(valid_dup).unwrap();
    assert_eq!(reimported.as_bytes(), payload);

    // 3. Verify `SealedMemfd::from_sealed_fd` REJECTS a regular unsealable disk file `OwnedFd`!
    let dir = test_dir("memfd_reject_regular");
    let regular_path = dir.join("mutable_regular.bin");
    fs::write(&regular_path, b"mutable disk file").unwrap();
    let regular_fd = OwnedFd::from(File::open(&regular_path).unwrap());
    assert!(
        SealedMemfd::from_sealed_fd(regular_fd).is_err(),
        "from_sealed_fd must reject regular non-memfd files"
    );

    // 4. Verify 0-byte `SealedMemfd` and 0-byte / <4KiB / >=4KiB `MappedBytes::open_file`!
    let empty_memfd = SealedMemfd::create_from_bytes("empty.o", &[]).unwrap();
    assert!(empty_memfd.is_empty());

    let empty_path = dir.join("empty.bin");
    fs::write(&empty_path, b"").unwrap();
    let mb_empty = MappedBytes::open_file(&empty_path).unwrap();
    assert!(mb_empty.is_empty());
    assert!(!mb_empty.is_mmap_backed());

    let small_path = dir.join("small.bin");
    fs::write(&small_path, vec![0x42u8; 512]).unwrap();
    let mb_small = MappedBytes::open_file(&small_path).unwrap();
    assert_eq!(mb_small.len(), 512);
    assert!(!mb_small.is_mmap_backed());

    let large_path = dir.join("large_8k.bin");
    let large_data: Vec<u8> = (0..8192u32).map(|i| (i & 0xff) as u8).collect();
    fs::write(&large_path, &large_data).unwrap();
    let mb_large = MappedBytes::open_file(&large_path).unwrap();
    assert_eq!(mb_large.as_slice(), large_data.as_slice());
    assert!(
        mb_large.is_mmap_backed(),
        ">= 4096-byte regular file must use zero-copy mmap!"
    );
}

#[cfg(target_arch = "aarch64")]
#[test]
fn test_live_aarch64_zero_copy_mmap_and_sealed_memfd_bit_identical_execution() {
    if !common::require_host_tools("test_live_aarch64_zero_copy_mmap_and_sealed_memfd_bit_identical_execution", &["gcc", "ar"]) {
        return;
    }
    let dir = test_dir("mmap_memfd_arm64_e2e");

    let compile_c = |src_path: &Path, obj_path: &Path| {
        let st = Command::new("gcc")
            .args([
                "-O2",
                "-c",
                "-ffreestanding",
                "-nostdlib",
                "-fno-pie",
                "-fno-stack-protector",
                "-ffunction-sections",
                "-fdata-sections",
            ])
            .arg(src_path)
            .arg("-o")
            .arg(obj_path)
            .status()
            .unwrap();
        assert!(st.success());
    };

    // TU 1 (`>= 4096` bytes via a 5 KiB `.rodata` table so `MappedBytes::open_file` takes the `mmap` path!)
    let c1 = dir.join("big_start.c");
    let mut table_vals = String::new();
    for i in 0..1280u32 {
        if i > 0 {
            table_vals.push(',');
        }
        table_vals.push_str(&(i % 7).to_string());
    }
    fs::write(
        &c1,
        format!(
            r#"
extern int archive_compute_sum(int base);
const int g_big_rodata_5kb[1280] = {{ {table_vals} }};

__attribute__((noreturn)) void _start(void) {{
    // g_big_rodata_5kb[10] = 3, g_big_rodata_5kb[1279] = 5 => 3 + 5 = 8
    // archive_compute_sum(8) = 8 + 34 = 42!
    int seed = g_big_rodata_5kb[10] + g_big_rodata_5kb[1279];
    int code = archive_compute_sum(seed);
    register long x0 __asm__("x0") = code;
    register long x8 __asm__("x8") = 93;
    __asm__ volatile("svc #0" : : "r"(x0), "r"(x8) : "memory");
    __builtin_unreachable();
}}
"#
        ),
    )
    .unwrap();

    // Archive Member (`>= 4096` bytes `.a` archive so BOTH `.o` AND `.a` exceed 4096 bytes!)
    let c2 = dir.join("ar_big_lib.c");
    fs::write(
        &c2,
        format!(
            r#"
const int g_ar_table_5kb[1280] = {{ {table_vals} }};
int archive_compute_sum(int base) {{
    // g_ar_table_5kb[6] = 6, + 28 = 34
    return base + g_ar_table_5kb[6] + 28;
}}
"#
        ),
    )
    .unwrap();

    let o1 = dir.join("big_start.o");
    let o2 = dir.join("ar_big_lib.o");
    compile_c(&c1, &o1);
    compile_c(&c2, &o2);

    let ar_path = dir.join("libbig.a");
    let ar_st = Command::new("ar")
        .arg("rcs")
        .arg(&ar_path)
        .arg(&o2)
        .status()
        .unwrap();
    assert!(ar_st.success());

    // Confirm both disk files are >= 4096 bytes and take the `mmap` path!
    let mi_o1 = MappedInput::from_file(&o1).unwrap();
    let mi_ar = MappedInput::from_file(&ar_path).unwrap();
    assert!(mi_o1.bytes.len() >= 4096 && mi_o1.bytes.is_mmap_backed());
    assert!(mi_ar.bytes.len() >= 4096 && mi_ar.bytes.is_mmap_backed());

    let cfg = LinkerConfig {
        gc_sections: true,
        icf: IcfMode::Safe,
        ..LinkerConfig::default()
    };

    // Path A: Link via `link_files` (parallel `mmap` file ingestion)
    let out_mmap_bin = dir.join("linked_from_mmap");
    link_files(&[&o1, &ar_path], &out_mmap_bin, &cfg).unwrap();
    let bytes_from_mmap = fs::read(&out_mmap_bin).unwrap();

    // Path B: Link via `SealedMemfd` (`PROT_READ, MAP_SHARED` over kernel-sealed memfds)
    let memfd_o1 = SealedMemfd::create_from_bytes("big_start.o", &fs::read(&o1).unwrap()).unwrap();
    let memfd_ar =
        SealedMemfd::create_from_bytes("libbig.a", &fs::read(&ar_path).unwrap()).unwrap();
    let linked_from_memfd = link_sealed_memfds(
        &[("big_start.o", &memfd_o1), ("libbig.a", &memfd_ar)],
        &cfg,
    )
    .unwrap();

    // Path C: Mixed `MappedInput` (`SealedMemfd` `.o` + disk-`mmap` `.a`) and `RawInput` (`Vec<u8>`)
    let linked_mixed = link_mapped_inputs(
        &[
            MappedInput::from_sealed_memfd("big_start.o", &memfd_o1),
            mi_ar,
        ],
        &cfg,
    )
    .unwrap();
    let linked_from_vec = link_raw_inputs(
        &[
            RawInput {
                name: o1.to_string_lossy().into_owned(),
                bytes: fs::read(&o1).unwrap(),
            },
            RawInput {
                name: ar_path.to_string_lossy().into_owned(),
                bytes: fs::read(&ar_path).unwrap(),
            },
        ],
        &cfg,
    )
    .unwrap();

    // Note: symbol/object names in `.o` error strings don't enter `.symtab`, so compare binaries
    // linked with matching display names (`memfd` vs `mixed`, `mmap` vs `vec`) -> 100% BIT-IDENTICAL!
    assert_eq!(bytes_from_mmap, linked_from_vec.bytes);
    assert_eq!(linked_from_memfd.bytes, linked_mixed.bytes);
    assert_eq!(bytes_from_mmap, linked_from_memfd.bytes);

    // Execute the `SealedMemfd`-linked binary directly on the ARM64 Linux kernel!
    let out_memfd_bin = dir.join("linked_from_memfd");
    fs::write(&out_memfd_bin, &linked_from_memfd.bytes).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(&out_memfd_bin).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&out_memfd_bin, perms).unwrap();
    }

    let st_mmap = Command::new(&out_mmap_bin).status().unwrap();
    let st_memfd = Command::new(&out_memfd_bin).status().unwrap();
    assert_eq!(st_mmap.code(), Some(42));
    assert_eq!(st_memfd.code(), Some(42));
}
