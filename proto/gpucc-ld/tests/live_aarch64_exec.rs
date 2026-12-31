//! End-to-End Live Hardware Execution & Adversarial Verification on `EM_AARCH64` (Linux ARM64).
//!
//! Compiles multi-TU C sources with `/usr/bin/gcc -c -ffreestanding -nostdlib -fno-pie`,
//! packages static `.a` archives both via `/usr/bin/ar rcs` and symbol-table-less `gpucc --emit-archive`
//! format, links them with `gpucc-ld --gc-sections --icf`, executes the linked static ELF64 binary
//! directly on the host Linux kernel, and verifies stdout, exit code, `PT_GNU_STACK` (`RW`, no `X`),
//! dead-section stripping, backward `.a` extraction, adversarial ICF safety, and cross-page `ADRP`.

#![cfg(target_arch = "aarch64")]

mod common;

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use gpucc_ld::elf::*;
use gpucc_ld::reloc::{apply_relocation, RelocContext};
use gpucc_ld::{link_files, link_raw_inputs, IcfMode, LinkerConfig, RawInput};

fn test_dir(sub: &str) -> PathBuf {
    let dir = PathBuf::from("/tmp/gpucc-ld-test").join(sub);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create /tmp/gpucc-ld-test subdir");
    dir
}

fn compile_c(src_path: &Path, obj_path: &Path) {
    let status = Command::new("gcc")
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
        .expect("invoke /usr/bin/gcc");
    assert!(status.success(), "gcc failed on {}", src_path.display());
}

/// Parse `.symtab` `(name -> st_value)` and `PT_GNU_STACK` `p_flags` from an emitted ELF64 binary.
fn inspect_emitted_elf(bytes: &[u8]) -> (HashMap<String, u64>, Option<u32>, Vec<String>) {
    assert_eq!(&bytes[0..4], &ELFMAG);
    assert_eq!(read_u16_le(bytes, 16).unwrap(), ET_EXEC);
    assert_eq!(read_u16_le(bytes, 18).unwrap(), EM_AARCH64);

    let phoff = read_u64_le(bytes, 32).unwrap() as usize;
    let phentsize = read_u16_le(bytes, 54).unwrap() as usize;
    let phnum = read_u16_le(bytes, 56).unwrap() as usize;

    let mut gnu_stack_flags = None;
    for i in 0..phnum {
        let off = phoff + i * phentsize;
        let p_type = read_u32_le(bytes, off).unwrap();
        let p_flags = read_u32_le(bytes, off + 4).unwrap();
        if p_type == PT_GNU_STACK {
            gnu_stack_flags = Some(p_flags);
        } else if p_type == PT_LOAD {
            let p_offset = read_u64_le(bytes, off + 8).unwrap();
            let p_vaddr = read_u64_le(bytes, off + 16).unwrap();
            let p_align = read_u64_le(bytes, off + 48).unwrap();
            assert_eq!(
                p_vaddr % p_align,
                p_offset % p_align,
                "PT_LOAD congruence violated"
            );
        }
    }

    let shoff = read_u64_le(bytes, 40).unwrap() as usize;
    let shentsize = read_u16_le(bytes, 58).unwrap() as usize;
    let shnum = read_u16_le(bytes, 60).unwrap() as usize;
    let shstrndx = read_u16_le(bytes, 62).unwrap() as usize;

    let shstr_off = read_u64_le(bytes, shoff + shstrndx * shentsize + 24).unwrap() as usize;
    let shstr_sz = read_u64_le(bytes, shoff + shstrndx * shentsize + 32).unwrap() as usize;
    let shstrtab = &bytes[shstr_off..shstr_off + shstr_sz];

    let mut sec_names = Vec::new();
    let mut syms = HashMap::new();

    for i in 0..shnum {
        let off = shoff + i * shentsize;
        let sh_name = read_u32_le(bytes, off).unwrap() as usize;
        let sh_type = read_u32_le(bytes, off + 4).unwrap();
        sec_names.push(read_cstr(shstrtab, sh_name).unwrap().to_string());

        if sh_type == SHT_SYMTAB {
            let sym_off = read_u64_le(bytes, off + 24).unwrap() as usize;
            let sym_sz = read_u64_le(bytes, off + 32).unwrap() as usize;
            let str_idx = read_u32_le(bytes, off + 40).unwrap() as usize;
            let str_off = read_u64_le(bytes, shoff + str_idx * shentsize + 24).unwrap() as usize;
            let str_sz = read_u64_le(bytes, shoff + str_idx * shentsize + 32).unwrap() as usize;
            let strtab = &bytes[str_off..str_off + str_sz];

            let n = sym_sz / ELF64_SYM_SIZE;
            for s in 1..n {
                let so = sym_off + s * ELF64_SYM_SIZE;
                let st_name = read_u32_le(bytes, so).unwrap() as usize;
                let st_val = read_u64_le(bytes, so + 8).unwrap();
                let nm = read_cstr(strtab, st_name).unwrap();
                if !nm.is_empty() {
                    syms.insert(nm.to_string(), st_val);
                }
            }
        }
    }

    (syms, gnu_stack_flags, sec_names)
}

#[test]
fn test_live_aarch64_multi_tu_archive_gc_icf_execution() {
    if !common::require_host_tools("test_live_aarch64_multi_tu_archive_gc_icf_execution", &["gcc", "ar"]) {
        return;
    }
    let dir = test_dir("live_arm64_e2e");

    // TU 1: Freestanding Linux ARM64 `_start` (exit #93) & `sys_write` (write #64)
    let tu_start = dir.join("tu_start.c");
    fs::write(
        &tu_start,
        r#"
extern int app_main(void);
extern int unreferenced_stdio_ghost(const char* fmt);

long sys_write(int fd, const void* buf, unsigned long count) {
    register long x0 __asm__("x0") = fd;
    register const void* x1 __asm__("x1") = buf;
    register unsigned long x2 __asm__("x2") = count;
    register long x8 __asm__("x8") = 64;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x1), "r"(x2), "r"(x8) : "memory");
    return x0;
}

__attribute__((noreturn)) void _start(void) {
    int code = app_main();
    register long x0 __asm__("x0") = code;
    register long x8 __asm__("x8") = 93;
    __asm__ volatile("svc #0" : : "r"(x0), "r"(x8) : "memory");
    __builtin_unreachable();
}
"#,
    )
    .unwrap();

    // TU 2: `.data`, `.rodata`, `.bss`, cross-TU calls, duplicate string literal, AND dead bloat function
    let tu_app = dir.join("tu_app.c");
    fs::write(
        &tu_app,
        r#"
extern long sys_write(int fd, const void* buf, unsigned long count);
extern const char* get_banner_from_tu3(void);
extern int archive_api_m2(int x);
extern int icf_twin_a(int x);
extern int icf_twin_b(int x);
extern int distinct_caller_f(void);
extern int distinct_caller_h(void);
extern int missing_symbol_only_called_by_dead_fn(void);

int g_mutable_data = 10;
const int g_ro_weights[4] = { 2, 3, 5, 7 };
int g_bss_scratch[4];

int dead_unused_bloat_fn(int x) {
    return x * 99 + missing_symbol_only_called_by_dead_fn();
}

int app_main(void) {
    const char* s1 = "GPUCC-LD ARM64 LIVE OK!\n";
    const char* s2 = get_banner_from_tu3();
    // Verify SHF_MERGE | SHF_STRINGS deduplicated the string literal across TUs to the SAME address!
    if (s1 != s2) {
        return 111;
    }

    // Verify `.bss` starts zeroed
    if (g_bss_scratch[0] != 0 || g_bss_scratch[3] != 0) {
        return 112;
    }

    // Exercise `.data` + `.rodata` + `.bss`
    g_bss_scratch[1] = g_mutable_data + g_ro_weights[0] + g_ro_weights[1] + g_ro_weights[2] + g_ro_weights[3];
    // g_bss_scratch[1] = 10 + 17 = 27

    // Exercise backward `.a` archive chain: `archive_api_m2(5)` -> `archive_helper_m1(5)` = (5 + 4) + 1 = 10
    int ar_val = archive_api_m2(5);
    if (ar_val != 10) {
        return 113;
    }

    // Exercise ICF-folded twins: both compute `(3 * 2) - 1 = 5`
    if (icf_twin_a(3) != 5 || icf_twin_b(3) != 5) {
        return 114;
    }

    // Exercise adversarial ICF trap: `distinct_caller_f` -> `target_g1` (100), `distinct_caller_h` -> `target_g2` (105)
    int diff = distinct_caller_h() - distinct_caller_f();
    if (diff != 5) {
        return 115;
    }

    long written = sys_write(1, s1, 24);
    if (written != 24) {
        return 116;
    }

    // 27 + 10 + 5 = 42!
    return g_bss_scratch[1] + ar_val + diff;
}
"#,
    )
    .unwrap();

    // TU 3: Duplicate string literal, ICF identical twins, and adversarial non-foldable callers
    let tu_icf = dir.join("tu_icf.c");
    fs::write(
        &tu_icf,
        r#"
const char* get_banner_from_tu3(void) {
    return "GPUCC-LD ARM64 LIVE OK!\n";
}

__attribute__((noinline)) int target_g1(void) { return 100; }
__attribute__((noinline)) int target_g2(void) { return 105; }

// Identical machine code bytes BEFORE relocation (`b 0`), but DIFFERENT relocation targets!
// A sound Merkle ICF pass MUST NOT fold `distinct_caller_f` and `distinct_caller_h`!
__attribute__((noinline)) int distinct_caller_f(void) { return target_g1(); }
__attribute__((noinline)) int distinct_caller_h(void) { return target_g2(); }

// Truly identical pure functions -> MUST fold under `--icf`!
__attribute__((noinline)) int icf_twin_a(int x) { return (x << 1) - 1; }
__attribute__((noinline)) int icf_twin_b(int x) { return (x << 1) - 1; }
"#,
    )
    .unwrap();

    // Archive Member 1 (placed FIRST in `libback.a` — only referenced backward by Member 2!)
    let ar_m1 = dir.join("ar_member1.c");
    fs::write(
        &ar_m1,
        r#"
int archive_helper_m1(int x) {
    return x + 4;
}
"#,
    )
    .unwrap();

    // Archive Member 2 (placed SECOND in `libback.a` — demanded by `tu_app.o`, demands `ar_member1.o`!)
    let ar_m2 = dir.join("ar_member2.c");
    fs::write(
        &ar_m2,
        r#"
extern int archive_helper_m1(int x);
int archive_api_m2(int x) {
    return archive_helper_m1(x) + 1;
}
"#,
    )
    .unwrap();

    // Archive Member 3 (unreferenced member in `libback.a` — must NEVER be extracted!)
    let ar_m3 = dir.join("ar_unused.c");
    fs::write(
        &ar_m3,
        r#"
int archive_never_extracted_fn(void) {
    return 9999;
}
"#,
    )
    .unwrap();

    let o_start = dir.join("tu_start.o");
    let o_app = dir.join("tu_app.o");
    let o_icf = dir.join("tu_icf.o");
    let o_m1 = dir.join("ar_member1.o");
    let o_m2 = dir.join("ar_member2.o");
    let o_m3 = dir.join("ar_unused.o");

    for (src, obj) in [
        (&tu_start, &o_start),
        (&tu_app, &o_app),
        (&tu_icf, &o_icf),
        (&ar_m1, &o_m1),
        (&ar_m2, &o_m2),
        (&ar_m3, &o_m3),
    ] {
        compile_c(src, obj);
    }

    // Create GNU `.a` archive with `ar_member1.o` BEFORE `ar_member2.o` to test backward extraction!
    let archive_path = dir.join("libback.a");
    let ar_status = Command::new("ar")
        .arg("rcs")
        .arg(&archive_path)
        .args([&o_m1, &o_m2, &o_m3])
        .status()
        .expect("invoke /usr/bin/ar");
    assert!(ar_status.success(), "ar rcs failed");

    // Link via the compiled `gpucc-ld` CLI binary with `--gc-sections --icf --stats`!
    let out_bin = dir.join("live_test_bin");
    let cli_bin = env!("CARGO_BIN_EXE_gpucc-ld");
    let link_out = Command::new(cli_bin)
        .args([
            o_start.to_str().unwrap(),
            o_app.to_str().unwrap(),
            o_icf.to_str().unwrap(),
            archive_path.to_str().unwrap(),
            "-o",
            out_bin.to_str().unwrap(),
            "--gc-sections",
            "--icf",
            "--stats",
        ])
        .output()
        .expect("run gpucc-ld CLI");
    assert!(
        link_out.status.success(),
        "gpucc-ld CLI failed: {}",
        String::from_utf8_lossy(&link_out.stderr)
    );

    // 1. Inspect emitted ELF64 binary structure, `PT_GNU_STACK`, `--gc-sections`, and `--icf`!
    let bin_bytes = fs::read(&out_bin).unwrap();
    let (syms, gnu_stack_flags, sec_names) = inspect_emitted_elf(&bin_bytes);

    assert_eq!(
        gnu_stack_flags,
        Some(PF_R | PF_W),
        "PT_GNU_STACK must be PF_R | PF_W (non-executable stack!)"
    );
    assert!(sec_names.contains(&".rodata.str".to_string()));
    assert!(
        !syms.contains_key("dead_unused_bloat_fn"),
        "dead function must be stripped by --gc-sections"
    );
    assert!(
        !syms.contains_key("archive_never_extracted_fn"),
        "unused archive member must not be extracted"
    );
    assert!(syms.contains_key("archive_helper_m1"));
    assert!(syms.contains_key("archive_api_m2"));

    // Verify 128-bit Merkle ICF folded `icf_twin_a` & `icf_twin_b` to the SAME VMA,
    // while keeping adversarial `distinct_caller_f` & `distinct_caller_h` at DISTINCT VMAs!
    assert_eq!(
        syms["icf_twin_a"], syms["icf_twin_b"],
        "icf_twin_a and icf_twin_b must fold to identical VMA"
    );
    assert_ne!(
        syms["distinct_caller_f"], syms["distinct_caller_h"],
        "adversarial callers with different relocation targets must NEVER false-fold"
    );

    // 2. Determinism check: re-linking produces bit-for-bit identical output bytes!
    let out_bin_2 = dir.join("live_test_bin_repeat");
    let stats2 = link_files(
        &[&o_start, &o_app, &o_icf, &archive_path],
        &out_bin_2,
        &LinkerConfig {
            gc_sections: true,
            icf: IcfMode::All,
            ..LinkerConfig::default()
        },
    )
    .unwrap();
    assert_eq!(stats2.extracted_archive_members, 2);
    assert!(stats2.archive_rounds >= 3); // Round 1 -> m2, Round 2 -> m1, Round 3 -> fixed point
    assert!(stats2.gc_dead_sections_removed >= 1);
    assert!(stats2.strings_deduplicated >= 1);
    assert_eq!(bin_bytes, fs::read(&out_bin_2).unwrap());

    // 3. EXECUTE THE LINKED BINARY DIRECTLY ON THIS LINUX ARM64 KERNEL!
    let exec_out = Command::new(&out_bin)
        .output()
        .expect("execute gpucc-ld output binary directly on Linux kernel");
    assert_eq!(
        String::from_utf8_lossy(&exec_out.stdout),
        "GPUCC-LD ARM64 LIVE OK!\n"
    );
    assert_eq!(
        exec_out.status.code(),
        Some(42),
        "expected exact exit code 42 from live ARM64 execution"
    );
}

/// Build a `gpucc --emit-archive`-style GNU `.a` archive WITHOUT a `/` `ranlib` symbol table
/// (and with multiple `//` extended filename tables across waves!), link & execute on Linux,
/// AND test duplicate-symbol CLI non-zero failure!
#[test]
fn test_gpucc_emit_archive_without_symtab_and_duplicate_symbol_error() {
    if !common::require_host_tools("test_gpucc_emit_archive_without_symtab_and_duplicate_symbol_error", &["gcc"]) {
        return;
    }
    let dir = test_dir("gpucc_emit_archive_compat");

    let c_main = dir.join("main.c");
    fs::write(
        &c_main,
        r#"
extern int wave1_compute_value(void);
extern int wave2_compute_value(void);
__attribute__((noreturn)) void _start(void) {
    int code = wave1_compute_value() + wave2_compute_value();
    register long x0 __asm__("x0") = code;
    register long x8 __asm__("x8") = 93;
    __asm__ volatile("svc #0" : : "r"(x0), "r"(x8) : "memory");
    __builtin_unreachable();
}
"#,
    )
    .unwrap();

    let c_w1 = dir.join("wave1.c");
    fs::write(&c_w1, "int wave1_compute_value(void) { return 19; }\n").unwrap();
    let c_w2 = dir.join("wave2.c");
    fs::write(&c_w2, "int wave2_compute_value(void) { return 23; }\n").unwrap();

    let o_main = dir.join("main.o");
    let o_w1 = dir.join("wave1.o");
    let o_w2 = dir.join("wave2.o");
    compile_c(&c_main, &o_main);
    compile_c(&c_w1, &o_w1);
    compile_c(&c_w2, &o_w2);

    // Manually synthesize a multi-wave `gpucc --emit-archive` `.a` buffer:
    // NO `/` symbol index, two separate `//` extended filename tables (>15 chars)!
    let mut ar_buf: Vec<u8> = Vec::new();
    ar_buf.extend_from_slice(b"!<arch>\n");
    let push_ar_member = |buf: &mut Vec<u8>, name_field: &str, payload: &[u8]| {
        let hdr = format!(
            "{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
            name_field, "0", "0", "0", "100644", payload.len()
        );
        assert_eq!(hdr.len(), 60);
        buf.extend_from_slice(hdr.as_bytes());
        buf.extend_from_slice(payload);
        if payload.len() & 1 == 1 {
            buf.push(b'\n');
        }
    };

    let ext1 = b"very_long_gpucc_wave1_object_member.o/\n";
    push_ar_member(&mut ar_buf, "//", ext1);
    push_ar_member(&mut ar_buf, "/0", &fs::read(&o_w1).unwrap());

    let ext2 = b"very_long_gpucc_wave2_object_member.o/\n";
    push_ar_member(&mut ar_buf, "//", ext2);
    push_ar_member(&mut ar_buf, "/0", &fs::read(&o_w2).unwrap());

    let ar_path = dir.join("libgpucc_waves.a");
    fs::write(&ar_path, &ar_buf).unwrap();

    let out_bin = dir.join("waves_exec");
    link_files(&[&o_main, &ar_path], &out_bin, &LinkerConfig::default()).unwrap();

    let status = Command::new(&out_bin).status().unwrap();
    assert_eq!(status.code(), Some(42));

    // Verify duplicate strong definition triggers a deterministic `DuplicateSymbol` error & non-zero CLI exit!
    let c_dup = dir.join("dup.c");
    fs::write(&c_dup, "int wave1_compute_value(void) { return 77; }\n").unwrap();
    let o_dup = dir.join("dup.o");
    compile_c(&c_dup, &o_dup);

    let err = link_raw_inputs(
        &[
            RawInput {
                name: "main.o".to_string(),
                bytes: fs::read(&o_main).unwrap(),
            },
            RawInput {
                name: "wave1_a.o".to_string(),
                bytes: fs::read(&o_w1).unwrap(),
            },
            RawInput {
                name: "wave1_b.o".to_string(),
                bytes: fs::read(&o_dup).unwrap(),
            },
        ],
        &LinkerConfig::default(),
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("duplicate symbol 'wave1_compute_value'"),
        "unexpected error: {err}"
    );

    let cli_bin = env!("CARGO_BIN_EXE_gpucc-ld");
    let dup_cli = Command::new(cli_bin)
        .args([
            o_main.to_str().unwrap(),
            o_w1.to_str().unwrap(),
            o_dup.to_str().unwrap(),
            "-o",
            dir.join("should_fail").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!dup_cli.status.success());
    assert!(String::from_utf8_lossy(&dup_cli.stderr).contains("duplicate symbol"));
}

#[test]
fn test_adversarial_aarch64_adrp_page_boundary() {
    // Adversarial trap: `P = 0x400ffc`, `S = 0x402008`
    // Byte delta `S - P = 0x100c` (1 page + 12 bytes -> naive `(S - P) >> 12` gives 1, WRONG!),
    // True 4 KiB page delta `(0x402008 & !0xfff) - (0x400ffc & !0xfff) = 0x402000 - 0x400000 = +2` pages!
    let base_adrp_x0: u32 = 0x9000_0000; // ADRP X0, #0
    let mut buf = base_adrp_x0.to_le_bytes();
    apply_relocation(
        &mut buf,
        &RelocContext {
            arch: Arch::AArch64,
            obj_name: "adv.o",
            sec_name: ".text",
            r_offset: 0,
            r_type: R_AARCH64_ADR_PREL_PG_HI21,
            s: 0x402008,
            a: 0,
            p: 0x400ffc,
            g: None,
            got_base: 0,
        },
    )
    .unwrap();
    let patched = u32::from_le_bytes(buf);
    let immlo = (patched >> 29) & 0x3;
    let immhi = (patched >> 5) & 0x7_ffff;
    let imm21 = (immhi << 2) | immlo;
    assert_eq!(imm21, 2, "expected +2 4KiB pages across boundary");
    assert_eq!(patched & 0x1f, 0); // Rd = X0 preserved

    // Reverse negative cross-page boundary: `P = 0x402004`, `S = 0x400ffc` -> `-2` pages!
    let mut buf_neg = (0x9000_0005u32).to_le_bytes(); // ADRP X5, #0
    apply_relocation(
        &mut buf_neg,
        &RelocContext {
            arch: Arch::AArch64,
            obj_name: "adv.o",
            sec_name: ".text",
            r_offset: 0,
            r_type: R_AARCH64_ADR_PREL_PG_HI21,
            s: 0x400ffc,
            a: 0,
            p: 0x402004,
            g: None,
            got_base: 0,
        },
    )
    .unwrap();
    let patched_neg = u32::from_le_bytes(buf_neg);
    let immlo_n = (patched_neg >> 29) & 0x3;
    let immhi_n = (patched_neg >> 5) & 0x7_ffff;
    let raw21 = (immhi_n << 2) | immlo_n;
    // Sign-extend 21-bit signed integer
    let signed_pages = ((raw21 << 11) as i32) >> 11;
    assert_eq!(signed_pages, -2, "expected -2 4KiB pages backward");
    assert_eq!(patched_neg & 0x1f, 5); // Rd = X5 preserved
}
