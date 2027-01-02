#![forbid(unsafe_code)]
//! Independent Adversarial Red-Team Audit Suite (`redteam_init_fini_and_ctk_audit.rs`) for:
//! 1. **TRAP 1 (`libnuma.so` Trap)**: `-Wl,-init,<sym> -Wl,-fini,<sym>` combined with
//!    `--version-script` (`local: *;`), `.symver` (`@` + `@@`), `-fvisibility=hidden` /
//!    `__attribute__((visibility("hidden")))`, `--gc-sections`, `--icf=all`, and `crti.o` `.init`
//!    / `.fini` — verifying `DT_INIT`/`DT_FINI` VMAs, `.dynsym` non-export, zero `.dynamic`
//!    double-relocation, and live ARM64 execution before/after `main()`.
//! 2. **TRAP 2 (Positional Single-Pass `.a` Extraction & `-pie` `ET_DYN` Execution)**:
//!    Positional `.a` archive extraction without `--start-group` (`libinit.a` passed positionally)
//!    and live `-pie` + `-shared` `DT_INIT`/`DT_FINI` execution under ASLR load bias `l_addr`.
//! 3. **TRAP 3 (`CUDART_VERSION` / `CUDA_VERSION` Scanner Hardening & Precedence)**:
//!    UTF-8 BOM, non-UTF-8 Latin-1 (`0xa9` `©`, `0xff`) copyright banners, single-line &
//!    multi-line `/* #define CUDART_VERSION 99999 */`, `// #define CUDART_VERSION 99999`,
//!    `\`-continued `//` comments, `#define CUDART_VERSION_EXTRA 99999`, trailing garbage
//!    rejection (`13040 + 1`), inline comments + `\`-spliced `#define`, early exit, `-I` vs
//!    `-isystem` vs `-iquote` precedence, `-nostdinc -isystem ...`, `-DCUDART_VERSION=12090` /
//!    `-UCUDART_VERSION` overrides, and `nvcc` persona on `.cpp` host TUs including CCCL!
//! 4. **TRAP 4 (Warm `gpucc-ng --daemon` Coalesced Wave Per-Client Isolation)**:
//!    Concurrent Client A (`-isystem .../ctk_13_4`, `13040`) and Client B (`-isystem .../ctk_13_5`,
//!    `13050`) coalesced into the SAME wave on a warm `ResidentDaemonHandle`, verifying
//!    `wave_id` equality, `wave_size == 2`, exact `(13, 4, 13040)` vs `(13, 5, 13050)` isolation,
//!    and zero cross-client `HeaderCache` bleed across repeated waves.

#[path = "../../gpucc-codegen/tests/common/mod.rs"]
mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Barrier};

use gpucc_driver::{
    CoalescerClient, CompileRequest, ContentDigest128, DaemonCliOptions, DriverEnv, SourceInputKind,
};
use gpucc_ng::daemon::{compute_invocation_wave_digest, start_resident_daemon};
use gpucc_ng::run_driver_argv;
use gpucc_ng::toolchain::{build_tu_preproc_config_in_cwd, parse_driver_argv_with_env_and_cwd};
use gpucc_preproc::{HeaderCache, Preprocessor};

const DT_INIT_TAG: u64 = 12;
const DT_FINI_TAG: u64 = 13;
const SHT_DYNSYM_TYPE: u32 = 11;
const SHT_DYNAMIC_TYPE: u32 = 6;
const SHT_RELA_TYPE: u32 = 4;
const ET_DYN_TYPE: u16 = 3;

fn ng_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_gpucc-ng"))
}

fn scratch(tag: &str) -> PathBuf {
    // Keep path short so Unix domain sockets stay well below 108-byte `sun_path` limit.
    let dir = PathBuf::from(format!("/tmp/gng_rt_ifctk_{}_{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create red-team scratch dir");
    dir
}

fn exec_output_retry(bin: &Path) -> std::process::Output {
    for attempt in 0..200 {
        match Command::new(bin).output() {
            Ok(out) => return out,
            Err(e) if e.raw_os_error() == Some(26) && attempt < 199 => {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            Err(e) => panic!("failed executing `{}`: {e}", bin.display()),
        }
    }
    unreachable!()
}

/// Build a GNU `.a` archive from `(member_name, elf_bytes)` pairs.
fn build_plain_gnu_archive(members: &[(&str, &[u8])]) -> Vec<u8> {
    let mut ar = b"!<arch>\n".to_vec();
    for &(name, data) in members {
        if ar.len() % 2 != 0 {
            ar.push(b'\n');
        }
        let ident = format!("{name}/");
        let hdr = format!(
            "{ident:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
            "0",
            "0",
            "0",
            "100644",
            data.len()
        );
        assert_eq!(hdr.len(), 60);
        ar.extend_from_slice(hdr.as_bytes());
        ar.extend_from_slice(data);
    }
    ar
}

fn rd_u16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn rd_u64(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn c_str(b: &[u8], o: usize) -> String {
    let end = b[o..].iter().position(|&c| c == 0).map_or(b.len(), |n| o + n);
    String::from_utf8_lossy(&b[o..end]).into_owned()
}

/// Extract `(d_tag, d_val)` pairs and `(.dynamic sh_addr, sh_size)` from an ELF64 image.
fn parse_dynamic_tags_and_bounds(bytes: &[u8]) -> (Vec<(u64, u64)>, Option<(u64, u64)>) {
    let shoff = rd_u64(bytes, 40) as usize;
    let shentsize = rd_u16(bytes, 58) as usize;
    let shnum = rd_u16(bytes, 60) as usize;
    for idx in 0..shnum {
        let sh = shoff + idx * shentsize;
        if rd_u32(bytes, sh + 4) == SHT_DYNAMIC_TYPE {
            let addr = rd_u64(bytes, sh + 16);
            let off = rd_u64(bytes, sh + 24) as usize;
            let sz = rd_u64(bytes, sh + 32) as usize;
            let mut tags = Vec::new();
            let mut cur = off;
            while cur + 16 <= off + sz {
                let tag = rd_u64(bytes, cur);
                let val = rd_u64(bytes, cur + 8);
                if tag == 0 {
                    break;
                }
                tags.push((tag, val));
                cur += 16;
            }
            return (tags, Some((addr, sz as u64)));
        }
    }
    (Vec::new(), None)
}

/// Extract all `.dynsym` symbol names (`(name, st_bind, st_shndx, st_value)`).
fn parse_dynsym_entries(bytes: &[u8]) -> Vec<(String, u8, u16, u64)> {
    let shoff = rd_u64(bytes, 40) as usize;
    let shentsize = rd_u16(bytes, 58) as usize;
    let shnum = rd_u16(bytes, 60) as usize;
    for idx in 0..shnum {
        let sh = shoff + idx * shentsize;
        if rd_u32(bytes, sh + 4) == SHT_DYNSYM_TYPE {
            let off = rd_u64(bytes, sh + 24) as usize;
            let sz = rd_u64(bytes, sh + 32) as usize;
            let link = rd_u32(bytes, sh + 40) as usize;
            let str_sh = shoff + link * shentsize;
            let str_off = rd_u64(bytes, str_sh + 24) as usize;
            let mut out = Vec::new();
            for k in 0..(sz / 24) {
                let e = off + k * 24;
                let name = c_str(bytes, str_off + rd_u32(bytes, e) as usize);
                let info = bytes[e + 4];
                let shndx = rd_u16(bytes, e + 6);
                let val = rd_u64(bytes, e + 8);
                out.push((name, info >> 4, shndx, val));
            }
            return out;
        }
    }
    Vec::new()
}

/// Assert no `SHT_RELA` relocation targets any address inside `[range_start, range_start + range_size)`.
fn assert_no_relocs_in_vma_range(bytes: &[u8], range_start: u64, range_size: u64) {
    let shoff = rd_u64(bytes, 40) as usize;
    let shentsize = rd_u16(bytes, 58) as usize;
    let shnum = rd_u16(bytes, 60) as usize;
    for idx in 0..shnum {
        let sh = shoff + idx * shentsize;
        if rd_u32(bytes, sh + 4) == SHT_RELA_TYPE {
            let flags = rd_u64(bytes, sh + 8);
            // Only allocatable dynamic relocation sections (SHF_ALLOC == 0x2).
            if (flags & 0x2) == 0 {
                continue;
            }
            let off = rd_u64(bytes, sh + 24) as usize;
            let sz = rd_u64(bytes, sh + 32) as usize;
            for k in 0..(sz / 24) {
                let r_offset = rd_u64(bytes, off + k * 24);
                assert!(
                    r_offset < range_start || r_offset >= range_start + range_size,
                    "dynamic relocation at {r_offset:#x} overlaps .dynamic [{range_start:#x}, {:#x})",
                    range_start + range_size
                );
            }
        }
    }
}

struct HostNixToolchain {
    gcc_inc: PathBuf,
    gcc_crt_dir: PathBuf,
    gcc_lib_dir: PathBuf,
    glibc_lib_dir: PathBuf,
    glibc_inc: PathBuf,
    dynamic_linker: PathBuf,
}

fn discover_host_nix_toolchain() -> Option<HostNixToolchain> {
    if common::pure_sandbox() {
        return None;
    }
    let triple = if cfg!(target_arch = "aarch64") {
        "aarch64-unknown-linux-gnu"
    } else {
        "x86_64-unknown-linux-gnu"
    };
    let interp_name = if cfg!(target_arch = "aarch64") {
        "ld-linux-aarch64.so.1"
    } else {
        "ld-linux-x86-64.so.2"
    };
    let arch_stub = if cfg!(target_arch = "aarch64") {
        "gnu/stubs-lp64.h"
    } else {
        "gnu/stubs-64.h"
    };

    let entries = fs::read_dir("/nix/store").ok()?;
    for ent in entries.flatten() {
        let ns = ent.file_name().to_string_lossy().into_owned();
        if !ns.contains("-gcc-wrapper-") || ns.ends_with(".drv") || ns.contains("musl") {
            continue;
        }
        let sup = ent.path().join("nix-support");
        let Ok(orig_cc) = fs::read_to_string(sup.join("orig-cc")) else {
            continue;
        };
        let Ok(orig_libc) = fs::read_to_string(sup.join("orig-libc")) else {
            continue;
        };
        let Ok(orig_libc_dev) = fs::read_to_string(sup.join("orig-libc-dev")) else {
            continue;
        };
        let Ok(dyn_ld) = fs::read_to_string(sup.join("dynamic-linker")) else {
            continue;
        };
        let cc_root = PathBuf::from(orig_cc.trim());
        let libc_root = PathBuf::from(orig_libc.trim());
        let libc_dev_root = PathBuf::from(orig_libc_dev.trim());
        let dynamic_linker = PathBuf::from(dyn_ld.trim());
        if !dynamic_linker.is_file()
            || dynamic_linker.file_name().and_then(|s| s.to_str()) != Some(interp_name)
        {
            continue;
        }
        let glibc_inc = libc_dev_root.join("include");
        let glibc_lib_dir = libc_root.join("lib");
        if !glibc_inc.join(arch_stub).is_file() || !glibc_lib_dir.join("Scrt1.o").is_file() {
            continue;
        }
        let lib_gcc_triple = cc_root.join("lib/gcc").join(triple);
        let mut found_crt: Option<PathBuf> = None;
        if let Ok(vers) = fs::read_dir(&lib_gcc_triple) {
            for v in vers.flatten() {
                if v.path().join("crtbeginS.o").is_file()
                    && v.path().join("include/stddef.h").is_file()
                {
                    found_crt = Some(v.path());
                    break;
                }
            }
        }
        let Some(gcc_crt_dir) = found_crt else {
            continue;
        };
        let gcc_inc = gcc_crt_dir.join("include");
        let mut gcc_lib_dir = gcc_crt_dir.clone();
        if let Ok(ldflags) = fs::read_to_string(sup.join("cc-ldflags")) {
            for tok in ldflags.split_whitespace() {
                if let Some(d) = tok.strip_prefix("-L") {
                    let p = PathBuf::from(d);
                    if p.join("libgcc_s.so").exists() {
                        gcc_lib_dir = p;
                        break;
                    }
                }
            }
        }
        return Some(HostNixToolchain {
            gcc_inc,
            gcc_crt_dir,
            gcc_lib_dir,
            glibc_lib_dir,
            glibc_inc,
            dynamic_linker,
        });
    }
    None
}

// ============================================================================
// TRAP 1 & TRAP 2: `libnuma.so` (`--version-script` `local: *;` + `.symver` +
// `-fvisibility=hidden` + `--gc-sections` + `--icf=all` + `crti.o`) AND
// Positional Single-Pass `.a` Extraction + Live ARM64 `-shared` & `-pie` Exec
// ============================================================================

#[test]
fn trap1_and_trap2_libnuma_dso_and_positional_archive_pie_live_arm64() {
    let dir = scratch("trap1_trap2");

    let ver_script = dir.join("libnuma_audit.ldscript");
    fs::write(
        &ver_script,
        "LIBNUMA_1.1 {\n\
           global:\n\
             numa_audit_read;\n\
             numa_audit_affinity;\n\
           local:\n\
             *;\n\
         };\n\
         LIBNUMA_1.2 {\n\
           global:\n\
             numa_audit_affinity;\n\
         } LIBNUMA_1.1;\n",
    )
    .unwrap();

    // API TU with real `.symver` symbol names (`@LIBNUMA_1.1` and `@@LIBNUMA_1.2`).
    let api_c = dir.join("numa_api.c");
    fs::write(
        &api_c,
        r#"
int g_numa_state = 7;

int numa_audit_read(void) {
    return g_numa_state;
}

int numa_audit_affinity_v1(void) __asm__("numa_audit_affinity@LIBNUMA_1.1");
int numa_audit_affinity_v2(void) __asm__("numa_audit_affinity@@LIBNUMA_1.2");

int numa_audit_affinity_v1(void) {
    return 110;
}

int numa_audit_affinity_v2(void) {
    return 120 + g_numa_state;
}
"#,
    )
    .unwrap();

    // Init/Fini TU compiled with `-fvisibility=hidden` + explicit hidden attribute + dead helper!
    let init_pure_c = dir.join("numa_init_pure.c");
    fs::write(
        &init_pure_c,
        r#"
extern int g_numa_state;

__attribute__((visibility("hidden"))) void my_dso_init(void) {
    g_numa_state = g_numa_state * 5 + 7; /* 7 * 5 + 7 == 42 */
}

void my_dso_fini(void) {
    g_numa_state = -1;
}

int dead_hidden_helper(int x) {
    return x * 1337;
}
"#,
    )
    .unwrap();

    // 1A. Pure-sandbox verification across BOTH `aarch64` and `x86_64` with `--gc-sections` +
    //     `--icf=all` + `--version-script` (`local: *;`) + `-fvisibility=hidden` + `crti` `.init`!
    for (arch, ret_insn) in [("aarch64", "ret"), ("x86_64", "retq")] {
        let crti_s = dir.join(format!("crti_{arch}.s"));
        fs::write(
            &crti_s,
            format!(
                ".section .init,\"ax\",@progbits\n.globl _init\n.type _init, @function\n_init:\n  {ret_insn}\n\
                 .section .fini,\"ax\",@progbits\n.globl _fini\n.type _fini, @function\n_fini:\n  {ret_insn}\n"
            ),
        )
        .unwrap();

        let init_o = dir.join(format!("numa_init_{arch}.o"));
        run_driver_argv(&[
            "gcc".to_string(),
            format!("--target={arch}"),
            "-fPIC".to_string(),
            "-fvisibility=hidden".to_string(),
            "-ffunction-sections".to_string(),
            "-c".to_string(),
            init_pure_c.to_string_lossy().into_owned(),
            "-o".to_string(),
            init_o.to_string_lossy().into_owned(),
        ])
        .expect("compile hidden init TU");

        let pure_so = dir.join(format!("libnuma_pure_{arch}.so"));
        run_driver_argv(&[
            "gcc".to_string(),
            format!("--target={arch}"),
            "-nostdlib".to_string(),
            "-shared".to_string(),
            "-fPIC".to_string(),
            "-ffunction-sections".to_string(),
            "-Wl,--gc-sections".to_string(),
            "-Wl,--icf=all".to_string(),
            format!("-Wl,--version-script={}", ver_script.display()),
            "-Wl,-init,my_dso_init".to_string(),
            "-Wl,-fini,my_dso_fini".to_string(),
            crti_s.to_string_lossy().into_owned(),
            api_c.to_string_lossy().into_owned(),
            init_o.to_string_lossy().into_owned(),
            "-o".to_string(),
            pure_so.to_string_lossy().into_owned(),
        ])
        .expect("link pure libnuma-style DSO");

        let so_bytes = fs::read(&pure_so).unwrap();
        let elf = common::parse_elf64(&so_bytes);
        let dynsyms = parse_dynsym_entries(&so_bytes);
        let (tags, dyn_bounds) = parse_dynamic_tags_and_bounds(&so_bytes);
        let (dyn_vma, dyn_sz) = dyn_bounds.expect(".dynamic section");
        assert_no_relocs_in_vma_range(&so_bytes, dyn_vma, dyn_sz);

        // `my_dso_init` and `my_dso_fini` MUST NOT appear in `.dynsym`!
        assert!(
            !dynsyms.iter().any(|(n, _, _, _)| n == "my_dso_init" || n == "my_dso_fini"),
            "{arch}: my_dso_init/my_dso_fini leaked into .dynsym: {dynsyms:?}"
        );
        assert!(dynsyms.iter().any(|(n, _, _, _)| n == "numa_audit_read"));
        assert_eq!(
            dynsyms.iter().filter(|(n, _, _, _)| n == "numa_audit_affinity").count(),
            2,
            "{arch}: both @LIBNUMA_1.1 and @@LIBNUMA_1.2 .symver exports must exist in .dynsym"
        );

        let sym_init = elf.defined_symbol("my_dso_init").expect("my_dso_init in .symtab");
        let sym_fini = elf.defined_symbol("my_dso_fini").expect("my_dso_fini in .symtab");
        let sym_crti_init = elf.defined_symbol("_init").expect("_init in .symtab");
        assert!(elf.defined_symbol("dead_hidden_helper").is_none());
        assert_ne!(sym_init.value, sym_crti_init.value);
        assert_eq!(
            tags.iter().find(|&&(t, _)| t == DT_INIT_TAG).map(|&(_, v)| v),
            Some(sym_init.value)
        );
        assert_eq!(
            tags.iter().find(|&&(t, _)| t == DT_FINI_TAG).map(|&(_, v)| v),
            Some(sym_fini.value)
        );
    }

    // 1B & 2. Live hosted execution on Linux ARM64 / x86-64 for BOTH:
    //   - `-shared` DSO with `--version-script` (`local: *;`), `.symver`, `-fvisibility=hidden`,
    //     `--gc-sections`, `--icf=all`, `-Wl,-init,my_dso_init`, `-Wl,-fini,my_dso_fini`, AND
    //   - `-pie` executable extracting `my_pie_init` & `my_pie_fini` from a positional single-pass
    //     `.a` archive (`libpieinit.a`, NO `--start-group`!) with `-Wl,-init,my_pie_init`!
    let Some(tc) = discover_host_nix_toolchain() else {
        common::skip_note(
            "trap1_and_trap2_libnuma_dso_and_positional_archive_pie_live_arm64",
            "pure sandbox or no host Nix glibc/gcc CRT discovered (skipping live hosted exec)",
        );
        let _ = fs::remove_dir_all(&dir);
        return;
    };

    let sys_inc = format!("{}:{}", tc.gcc_inc.display(), tc.glibc_inc.display());
    let crt_dirs = format!("{}:{}", tc.glibc_lib_dir.display(), tc.gcc_crt_dir.display());
    let lib_dirs = format!(
        "{}:{}:{}",
        tc.gcc_crt_dir.display(),
        tc.gcc_lib_dir.display(),
        tc.glibc_lib_dir.display()
    );

    let hosted_init_c = dir.join("hosted_numa_init.c");
    fs::write(
        &hosted_init_c,
        r#"
#include <stdio.h>

extern int g_numa_state;

__attribute__((visibility("hidden"))) void my_dso_init(void) {
    g_numa_state = g_numa_state * 5 + 7; /* 42 */
    puts("1_DSO_INIT");
    fflush(stdout);
}

void my_dso_fini(void) {
    puts("4_DSO_FINI");
    fflush(stdout);
}

int dead_hosted_helper(void) { return 9999; }
"#,
    )
    .unwrap();

    let hosted_init_o = dir.join("hosted_numa_init.o");
    let comp_init = Command::new(ng_bin())
        .env("GPUCC_SYSTEM_INCLUDES", &sys_inc)
        .args([
            "-std=c11",
            "-fPIC",
            "-fvisibility=hidden",
            "-ffunction-sections",
            "-c",
            hosted_init_c.to_str().unwrap(),
            "-o",
            hosted_init_o.to_str().unwrap(),
        ])
        .output()
        .expect("compile hosted_numa_init.o");
    assert!(
        comp_init.status.success(),
        "{}",
        String::from_utf8_lossy(&comp_init.stderr)
    );

    let hosted_so = dir.join("libnuma_audit.so");
    let link_so = Command::new(ng_bin())
        .env("GPUCC_SYSTEM_INCLUDES", &sys_inc)
        .env("GPUCC_CRT_DIR", &crt_dirs)
        .env("GPUCC_LIB_DIRS", &lib_dirs)
        .env("GPUCC_DYNAMIC_LINKER", &tc.dynamic_linker)
        .args([
            "-std=c11",
            "-shared",
            "-fPIC",
            "-ffunction-sections",
            "-Wl,-soname,libnuma_audit.so",
            "-Wl,--gc-sections",
            "-Wl,--icf=all",
            &format!("-Wl,--version-script={}", ver_script.display()),
            "-Wl,-init,my_dso_init",
            "-Wl,-fini,my_dso_fini",
            api_c.to_str().unwrap(),
            hosted_init_o.to_str().unwrap(),
            "-o",
            hosted_so.to_str().unwrap(),
        ])
        .output()
        .expect("link hosted libnuma_audit.so");
    assert!(
        link_so.status.success(),
        "hosted libnuma_audit.so link failed:\n{}",
        String::from_utf8_lossy(&link_so.stderr)
    );

    let h_so_bytes = fs::read(&hosted_so).unwrap();
    let h_dynsyms = parse_dynsym_entries(&h_so_bytes);
    assert!(
        !h_dynsyms
            .iter()
            .any(|(n, _, _, _)| n == "my_dso_init" || n == "my_dso_fini"),
        "hosted libnuma_audit.so must NOT export my_dso_init or my_dso_fini in .dynsym"
    );
    let h_elf = common::parse_elf64(&h_so_bytes);
    let (h_tags, h_dyn_bounds) = parse_dynamic_tags_and_bounds(&h_so_bytes);
    let (hd_vma, hd_sz) = h_dyn_bounds.unwrap();
    assert_no_relocs_in_vma_range(&h_so_bytes, hd_vma, hd_sz);
    assert_eq!(
        h_tags.iter().find(|&&(t, _)| t == DT_INIT_TAG).map(|&(_, v)| v),
        Some(h_elf.defined_symbol("my_dso_init").unwrap().value)
    );
    assert_eq!(
        h_tags.iter().find(|&&(t, _)| t == DT_FINI_TAG).map(|&(_, v)| v),
        Some(h_elf.defined_symbol("my_dso_fini").unwrap().value)
    );

    // Build positional `.a` archive `libpieinit.a` providing `my_pie_init`, `my_pie_fini`, and
    // unreferenced `pie_archive_unused`.
    let pie_init_c = dir.join("pie_arch_init.c");
    let pie_unused_c = dir.join("pie_arch_unused.c");
    fs::write(
        &pie_init_c,
        r#"
#include <stdio.h>

int g_pie_init_state = 100;

__attribute__((visibility("hidden"))) void my_pie_init(void) {
    g_pie_init_state += 23; /* 123 */
    puts("2_PIE_INIT");
    fflush(stdout);
}

__attribute__((visibility("hidden"))) void my_pie_fini(void) {
    puts("3_PIE_FINI");
    fflush(stdout);
}
"#,
    )
    .unwrap();
    fs::write(&pie_unused_c, "int pie_archive_unused(void) { return 777; }\n").unwrap();

    let pie_init_o = dir.join("pie_arch_init.o");
    let pie_unused_o = dir.join("pie_arch_unused.o");
    for (src, dst) in [(&pie_init_c, &pie_init_o), (&pie_unused_c, &pie_unused_o)] {
        let out = Command::new(ng_bin())
            .env("GPUCC_SYSTEM_INCLUDES", &sys_inc)
            .args([
                "-std=c11",
                "-fPIE",
                "-ffunction-sections",
                "-c",
                src.to_str().unwrap(),
                "-o",
                dst.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    }
    let pie_ar_path = dir.join("libpieinit.a");
    let ar_bytes = build_plain_gnu_archive(&[
        ("p_init.o", &fs::read(&pie_init_o).unwrap()),
        ("p_unused.o", &fs::read(&pie_unused_o).unwrap()),
    ]);
    fs::write(&pie_ar_path, ar_bytes).unwrap();

    // Note: `pie_app.c` does NOT call `my_pie_init` or `my_pie_fini`; `my_pie_init` is demanded
    // SOLELY by `-Wl,-init,my_pie_init` from positional `libpieinit.a` (placed BEFORE `pie_app.c`
    // without `--start-group`!), and `pie_app.c` reads `g_pie_init_state` after `my_pie_init` ran!
    let pie_app_c = dir.join("pie_app.c");
    fs::write(
        &pie_app_c,
        r#"
#include <stdio.h>

extern int numa_audit_read(void);
extern int numa_audit_affinity(void);
extern int g_pie_init_state;

int main(void) {
    int dso_val = numa_audit_read();
    int aff_val = numa_audit_affinity();
    printf("MAIN dso=%d aff=%d pie=%d\n", dso_val, aff_val, g_pie_init_state);
    fflush(stdout);
    return (dso_val == 42 && aff_val == 162 && g_pie_init_state == 123) ? 0 : 1;
}
"#,
    )
    .unwrap();

    let pie_exe = dir.join("pie_app");
    let link_pie = Command::new(ng_bin())
        .env("GPUCC_SYSTEM_INCLUDES", &sys_inc)
        .env("GPUCC_CRT_DIR", &crt_dirs)
        .env("GPUCC_LIB_DIRS", &lib_dirs)
        .env("GPUCC_DYNAMIC_LINKER", &tc.dynamic_linker)
        .args([
            "-std=c11",
            "-pie",
            "-fPIE",
            "-Wl,--gc-sections",
            "-Wl,-init,my_pie_init",
            "-Wl,-fini,my_pie_fini",
            // Positional `.a` archive BEFORE `pie_app.c` with NO `--start-group`!
            pie_ar_path.to_str().unwrap(),
            pie_app_c.to_str().unwrap(),
            &format!("-L{}", dir.display()),
            "-lnuma_audit",
            &format!("-Wl,-rpath,{}", dir.display()),
            "-o",
            pie_exe.to_str().unwrap(),
        ])
        .output()
        .expect("link hosted -pie executable");
    assert!(
        link_pie.status.success(),
        "hosted -pie link failed:\n{}",
        String::from_utf8_lossy(&link_pie.stderr)
    );

    let pie_bytes = fs::read(&pie_exe).unwrap();
    let pie_elf = common::parse_elf64(&pie_bytes);
    assert_eq!(pie_elf.e_type, ET_DYN_TYPE, "-pie must emit ET_DYN");
    assert!(
        pie_elf.defined_symbol("pie_archive_unused").is_none(),
        "unused member in positional .a must NOT be extracted"
    );
    let pie_init_sym = pie_elf
        .defined_symbol("my_pie_init")
        .expect("my_pie_init must be extracted from positional libpieinit.a");
    let pie_fini_sym = pie_elf
        .defined_symbol("my_pie_fini")
        .expect("my_pie_fini must survive --gc-sections");
    let (pie_tags, pie_dyn_bounds) = parse_dynamic_tags_and_bounds(&pie_bytes);
    let (pd_vma, pd_sz) = pie_dyn_bounds.expect("PIE .dynamic");
    assert_no_relocs_in_vma_range(&pie_bytes, pd_vma, pd_sz);
    assert_eq!(
        pie_tags.iter().find(|&&(t, _)| t == DT_INIT_TAG).map(|&(_, v)| v),
        Some(pie_init_sym.value)
    );
    assert_eq!(
        pie_tags.iter().find(|&&(t, _)| t == DT_FINI_TAG).map(|&(_, v)| v),
        Some(pie_fini_sym.value)
    );

    let run = exec_output_retry(&pie_exe);
    assert_eq!(
        run.status.code(),
        Some(0),
        "live -pie + -shared DT_INIT/DT_FINI run failed: stdout={} stderr={}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "1_DSO_INIT\n2_PIE_INIT\nMAIN dso=42 aff=162 pie=123\n3_PIE_FINI\n4_DSO_FINI\n"
    );

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// TRAP 3: `CUDART_VERSION` / `CUDA_VERSION` Scanner Hardening (Comments,
// Non-UTF-8 Latin-1 Bytes, Line Splicing, Precedence, `-nostdinc`, `-D`/`-U`,
// and `nvcc` Persona `.cpp` Host TU With CCCL)
// ============================================================================

#[test]
fn trap3_cuda_version_scanner_comments_latin1_precedence_overrides_and_nvcc_cpp_cccl() {
    let dir = scratch("trap3_scanner");

    let custom_ctk = dir.join("custom_ctk_13_4/include");
    let system_ctk = dir.join("system_ctk_13_5/include");
    let quote_ctk = dir.join("quote_trap_12_1/include");
    let spliced_ctk = dir.join("spliced_ctk_13_6/include");
    let empty_sys = dir.join("empty_sys");
    for d in [
        &custom_ctk.join("cuda/std/__cccl"),
        &system_ctk,
        &quote_ctk,
        &spliced_ctk,
        &empty_sys,
    ] {
        fs::create_dir_all(d).unwrap();
    }

    // Craft adversarial `cuda_runtime_api.h` with:
    // - UTF-8 BOM `\xEF\xBB\xBF`
    // - Raw non-UTF-8 Latin-1 `0xa9` (`©`) and `0xff` bytes in copyright banner
    // - Single-line `/* #define CUDART_VERSION 99999 */`
    // - Multi-line `/* \n #define CUDART_VERSION 88888 \n * #define CUDART_VERSION 77777 \n */`
    // - Single-line `// #define CUDART_VERSION 66666`
    // - Backslash-spliced `//` comment hiding `#define CUDART_VERSION 55555` on the next line!
    // - Prefix & function-like traps `#define CUDART_VERSION_EXTRA 99999` & `#define CUDART_VERSION(x) 99999`
    // - Trailing non-comment expression trap `#define CUDART_VERSION 44444 + 1` (inside `#if 0` so C preproc ignores it too)
    // - Inline comments around `# /* c */ define /* c */ CUDART_VERSION /* c */ 13040 /* trailing */`
    // - Trailing `#if 0` with `#define CUDART_VERSION 11111` (proving early exit on `13040`!)
    let mut adv_hdr: Vec<u8> = Vec::new();
    adv_hdr.extend_from_slice(b"\xEF\xBB\xBF/* Copyright (c) \xa9 1993-2026 NVIDIA Corp \xff\xfe */\n");
    adv_hdr.extend_from_slice(b"#ifndef __ADV_CUDA_RUNTIME_API_H__\n#define __ADV_CUDA_RUNTIME_API_H__\n");
    adv_hdr.extend_from_slice(b"/* #define CUDART_VERSION 99999 */\n");
    adv_hdr.extend_from_slice(
        b"/* Multi-line doc comment:\n\
          #define CUDART_VERSION 88888\n\
           * #define CUDART_VERSION 77777\n\
          */\n",
    );
    adv_hdr.extend_from_slice(b"// #define CUDART_VERSION 66666\n");
    adv_hdr.extend_from_slice(b"// tricky line-continued comment \\\n#define CUDART_VERSION 55555\n");
    adv_hdr.extend_from_slice(b"#define CUDART_VERSION_EXTRA 99999\n");
    adv_hdr.extend_from_slice(b"#if 0\n#define CUDART_VERSION(x) 99999\n#define CUDART_VERSION 44444 + 1\n#endif\n");
    adv_hdr.extend_from_slice(
        b"/* lead */ # /* c1 */ define /* c2 */ CUDART_VERSION /* c3 */ 13040 /* real 13.4 (\xa9) */\n",
    );
    adv_hdr.extend_from_slice(b"#if 0\n#define CUDART_VERSION 11111\n#endif\n#endif\n");
    fs::write(custom_ctk.join("cuda_runtime_api.h"), &adv_hdr).unwrap();

    // Real CCCL `<cuda/std/__cccl/cuda_toolkit.h>` pattern.
    fs::write(
        custom_ctk.join("cuda/std/__cccl/cuda_toolkit.h"),
        "#ifndef __CCCL_CUDA_TOOLKIT_H\n\
         #define __CCCL_CUDA_TOOLKIT_H\n\
         #if !defined(__CUDACC__)\n\
         #  include <cuda_runtime_api.h>\n\
         #endif\n\
         #if defined(__CUDACC__)\n\
         #  if (__CUDACC_VER_MAJOR__ != (CUDART_VERSION / 1000)) || (__CUDACC_VER_MINOR__ != ((CUDART_VERSION % 1000) / 10))\n\
         #    error \"CUDA compiler and CUDA toolkit headers are incompatible\"\n\
         #  endif\n\
         #endif\n\
         #endif\n",
    )
    .unwrap();

    // Competing `-isystem` (13.5 = 13050) and `-iquote` (12.1 = 12010) headers.
    fs::write(
        system_ctk.join("cuda_runtime_api.h"),
        "#define CUDART_VERSION 13050\n",
    )
    .unwrap();
    fs::write(
        quote_ctk.join("cuda_runtime_api.h"),
        "#define CUDART_VERSION 12010\n",
    )
    .unwrap();
    // Line-spliced `#define CUDART_VERSION \\\n 13060 /* multi-line open...\n ...close */`
    fs::write(
        spliced_ctk.join("cuda_runtime_api.h"),
        b"/* Copyright \xa9 NVIDIA */\n#define CUDART_VERSION \\\n  13060 /* trailing block\n   closed next line */\n",
    )
    .unwrap();

    let hermetic_env = DriverEnv {
        gpucc_system_includes: Some(empty_sys.to_string_lossy().into_owned()),
        ..DriverEnv::default()
    };

    // 1. `-I custom_ctk` (13040) MUST beat `-isystem system_ctk` (13050), while `-iquote quote_ctk`
    //    (12010) MUST NOT hijack angled `<cuda_runtime_api.h>`, and non-UTF-8 `\xa9` bytes + all
    //    comment/prefix traps MUST NOT derail detection!
    let cu_prec = dir.join("prec.cu");
    fs::write(
        &cu_prec,
        "#include <cuda/std/__cccl/cuda_toolkit.h>\n\
         #include <cuda_runtime_api.h>\n\
         #if __CUDACC_VER_MAJOR__ != 13 || __CUDACC_VER_MINOR__ != 4 || CUDART_VERSION != 13040\n\
         #  error \"expected 13.4 (13040) from -I custom_ctk\"\n\
         #endif\n\
         int ok(void) { return 42; }\n",
    )
    .unwrap();
    let inv_prec = parse_driver_argv_with_env_and_cwd(
        &[
            "nvcc".to_string(),
            "-c".to_string(),
            format!("-iquote{}", quote_ctk.display()),
            format!("-I{}", custom_ctk.display()),
            "-isystem".to_string(),
            system_ctk.to_string_lossy().into_owned(),
            cu_prec.to_string_lossy().into_owned(),
        ],
        &hermetic_env,
        None,
    )
    .unwrap()
    .unwrap();
    let (cfg_prec, _) = build_tu_preproc_config_in_cwd(
        &inv_prec,
        &hermetic_env,
        None,
        &cu_prec,
        SourceInputKind::Cuda,
        None,
        90,
        false,
    );
    let out_prec = Preprocessor::new(cfg_prec, Arc::new(HeaderCache::new()))
        .preprocess_file(&cu_prec)
        .expect("scanner hardening + -I > -isystem precedence");
    assert!(
        out_prec.warnings.is_empty(),
        "expected 0 redefinition warnings, got {:?}",
        out_prec.warnings
    );

    // 2. `-nostdinc` combined with explicit `-isystem` + line-spliced `#define CUDART_VERSION \\\n 13060`!
    let cu_nostdinc = dir.join("nostdinc_spliced.cu");
    fs::write(
        &cu_nostdinc,
        "#if __CUDACC_VER_MAJOR__ != 13 || __CUDACC_VER_MINOR__ != 6 || CUDART_VERSION != 13060\n\
         #  error \"expected 13.6 (13060) under -nostdinc -isystem\"\n\
         #endif\n\
         int ok_ns(void) { return 1; }\n",
    )
    .unwrap();
    let inv_ns = parse_driver_argv_with_env_and_cwd(
        &[
            "nvcc".to_string(),
            "-c".to_string(),
            "-nostdinc".to_string(),
            "-isystem".to_string(),
            spliced_ctk.to_string_lossy().into_owned(),
            cu_nostdinc.to_string_lossy().into_owned(),
        ],
        &hermetic_env,
        None,
    )
    .unwrap()
    .unwrap();
    let (cfg_ns, _) = build_tu_preproc_config_in_cwd(
        &inv_ns,
        &hermetic_env,
        None,
        &cu_nostdinc,
        SourceInputKind::Cuda,
        None,
        90,
        false,
    );
    Preprocessor::new(cfg_ns, Arc::new(HeaderCache::new()))
        .preprocess_file(&cu_nostdinc)
        .expect("-nostdinc with explicit -isystem must still auto-detect toolkit version");

    // 3. Explicit user `-DCUDART_VERSION=12090` AND explicit user `-UCUDART_VERSION` overrides!
    let cu_d_ovr = dir.join("d_ovr.cu");
    fs::write(
        &cu_d_ovr,
        "#if CUDART_VERSION != 12090\n#error \"user -DCUDART_VERSION=12090 must win\"\n#endif\nint d(void){return 0;}\n",
    )
    .unwrap();
    let inv_d = parse_driver_argv_with_env_and_cwd(
        &[
            "nvcc".to_string(),
            "-c".to_string(),
            format!("-I{}", custom_ctk.display()),
            "-DCUDART_VERSION=12090".to_string(),
            cu_d_ovr.to_string_lossy().into_owned(),
        ],
        &hermetic_env,
        None,
    )
    .unwrap()
    .unwrap();
    let (cfg_d, _) = build_tu_preproc_config_in_cwd(
        &inv_d,
        &hermetic_env,
        None,
        &cu_d_ovr,
        SourceInputKind::Cuda,
        None,
        90,
        false,
    );
    Preprocessor::new(cfg_d, Arc::new(HeaderCache::new()))
        .preprocess_file(&cu_d_ovr)
        .expect("-DCUDART_VERSION=12090 override");

    let cu_u_ovr = dir.join("u_ovr.cu");
    fs::write(
        &cu_u_ovr,
        "#ifdef CUDART_VERSION\n#error \"user -UCUDART_VERSION must undefine auto-detected CUDART_VERSION\"\n#endif\nint u(void){return 0;}\n",
    )
    .unwrap();
    let inv_u = parse_driver_argv_with_env_and_cwd(
        &[
            "nvcc".to_string(),
            "-c".to_string(),
            format!("-I{}", custom_ctk.display()),
            "-UCUDART_VERSION".to_string(),
            cu_u_ovr.to_string_lossy().into_owned(),
        ],
        &hermetic_env,
        None,
    )
    .unwrap()
    .unwrap();
    let (cfg_u, _) = build_tu_preproc_config_in_cwd(
        &inv_u,
        &hermetic_env,
        None,
        &cu_u_ovr,
        SourceInputKind::Cuda,
        None,
        90,
        false,
    );
    Preprocessor::new(cfg_u, Arc::new(HeaderCache::new()))
        .preprocess_file(&cu_u_ovr)
        .expect("-UCUDART_VERSION override");

    // 4. Bug #2 Regression: `nvcc` persona on a `.cpp` host file that includes CCCL
    //    `<cuda/std/__cccl/cuda_toolkit.h>` BEFORE `<cuda_runtime_api.h>`!
    let host_cccl_cpp = dir.join("host_cccl.cpp");
    fs::write(
        &host_cccl_cpp,
        "#include <cuda/std/__cccl/cuda_toolkit.h>\n\
         #if __CUDACC_VER_MAJOR__ != 13 || __CUDACC_VER_MINOR__ != 4 || CUDART_VERSION != 13040\n\
         #  error \"nvcc .cpp host TU with CCCL must see (13, 4, 13040)\"\n\
         #endif\n\
         int host_cccl_ok(void) { return 1; }\n",
    )
    .unwrap();
    let inv_hcpp = parse_driver_argv_with_env_and_cwd(
        &[
            "nvcc".to_string(),
            "-c".to_string(),
            format!("-I{}", custom_ctk.display()),
            host_cccl_cpp.to_string_lossy().into_owned(),
        ],
        &hermetic_env,
        None,
    )
    .unwrap()
    .unwrap();
    let (cfg_hcpp, _) = build_tu_preproc_config_in_cwd(
        &inv_hcpp,
        &hermetic_env,
        None,
        &host_cccl_cpp,
        SourceInputKind::Cxx,
        None,
        90,
        false,
    );
    Preprocessor::new(cfg_hcpp, Arc::new(HeaderCache::new()))
        .preprocess_file(&host_cccl_cpp)
        .expect("nvcc .cpp host TU including CCCL cuda_toolkit.h must succeed");

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// TRAP 4: Warm `gpucc-ng --daemon` Per-Client CUDA Toolkit Version Isolation
// Inside the SAME Coalesced Wave (`13.4` vs `13.5`, Zero Cache Bleed)
// ============================================================================

#[test]
fn trap4_daemon_coalesced_wave_per_client_cuda_toolkit_version_isolation() {
    let dir = scratch("trap4_daemon");

    let ctk_13_4 = dir.join("ctk_13_4");
    let ctk_13_5 = dir.join("ctk_13_5");
    let empty_sys = dir.join("empty_sys");
    fs::create_dir_all(ctk_13_4.join("cuda/std/__cccl")).unwrap();
    fs::create_dir_all(ctk_13_5.join("cuda/std/__cccl")).unwrap();
    fs::create_dir_all(&empty_sys).unwrap();

    let cccl_hdr = "#ifndef __CCCL_CUDA_TOOLKIT_H\n\
                    #define __CCCL_CUDA_TOOLKIT_H\n\
                    #if !defined(__CUDACC__)\n\
                    #  include <cuda_runtime_api.h>\n\
                    #endif\n\
                    #if defined(__CUDACC__)\n\
                    #  if (__CUDACC_VER_MAJOR__ != (CUDART_VERSION / 1000)) || (__CUDACC_VER_MINOR__ != ((CUDART_VERSION % 1000) / 10))\n\
                    #    error \"CUDA compiler and CUDA toolkit headers are incompatible\"\n\
                    #  endif\n\
                    #endif\n\
                    #endif\n";
    // Notice BOTH toolkits have byte-identical `cuda_toolkit.h` (so `HeaderCache` shares the
    // exact same `CachedHeaderUnit` by 128-bit content digest across Client A and Client B!)
    // while `cuda_runtime_api.h` differs (`13040` vs `13050`)!
    fs::write(ctk_13_4.join("cuda/std/__cccl/cuda_toolkit.h"), cccl_hdr).unwrap();
    fs::write(ctk_13_5.join("cuda/std/__cccl/cuda_toolkit.h"), cccl_hdr).unwrap();
    fs::write(
        ctk_13_4.join("cuda_runtime_api.h"),
        b"/* Copyright \xa9 NVIDIA */\n#ifndef __CUDART_H__\n#define __CUDART_H__\n#define CUDART_VERSION  13040\n#endif\n",
    )
    .unwrap();
    fs::write(
        ctk_13_5.join("cuda_runtime_api.h"),
        b"/* Copyright \xa9 NVIDIA */\n#ifndef __CUDART_H__\n#define __CUDART_H__\n#define CUDART_VERSION  13050\n#endif\n",
    )
    .unwrap();

    let a_cu = dir.join("a.cu");
    let b_cu = dir.join("b.cu");
    fs::write(
        &a_cu,
        r#"
#include <cuda/std/__cccl/cuda_toolkit.h>
#include <cuda_runtime_api.h>

#if __CUDACC_VER_MAJOR__ != 13 || __CUDACC_VER_MINOR__ != 4 || CUDART_VERSION != 13040
#  error "Client A expected (13, 4, 13040)"
#endif

extern "C" int query_client_a(void) {
    return __CUDACC_VER_MAJOR__ * 10000 + __CUDACC_VER_MINOR__ * 100 + (CUDART_VERSION - 13000);
}
"#,
    )
    .unwrap();
    fs::write(
        &b_cu,
        r#"
#include <cuda/std/__cccl/cuda_toolkit.h>
#include <cuda_runtime_api.h>

#if __CUDACC_VER_MAJOR__ != 13 || __CUDACC_VER_MINOR__ != 5 || __CUDACC_VER_BUILD__ != 37 || CUDART_VERSION != 13050
#  error "Client B expected (13, 5, 37, 13050)"
#endif

extern "C" int query_client_b(void) {
    return __CUDACC_VER_MAJOR__ * 10000 + __CUDACC_VER_MINOR__ * 100 + (CUDART_VERSION - 13000);
}
"#,
    )
    .unwrap();

    let sock = dir.join("ctk_wave.sock");
    let daemon = start_resident_daemon(&DaemonCliOptions {
        socket_path: Some(sock.clone()),
        window_ms: Some(40),
        max_batch: Some(16),
    })
    .expect("start warm resident daemon");

    // Run 2 consecutive coalesced waves (Wave 1 cold->warm, Wave 2 100% warm `HeaderCache`)!
    for round in 0..2 {
        let barrier = Arc::new(Barrier::new(2));
        let (resp_a, resp_b) = std::thread::scope(|s| {
            let spawn_client = |src_name: &'static str, out_name: &'static str, inc_dir: PathBuf| {
                let bar = Arc::clone(&barrier);
                let sock_p = sock.clone();
                let cwd_s = dir.to_string_lossy().into_owned();
                let empty_s = empty_sys.to_string_lossy().into_owned();
                s.spawn(move || {
                    let mut env = DriverEnv {
                        gpucc_system_includes: Some(empty_s),
                        nix_cc_wrapper_active: true,
                        args_preexpanded: true,
                        ..DriverEnv::default()
                    };
                    let cli_tail = vec![
                        "--freestanding".to_string(),
                        "-c".to_string(),
                        "-isystem".to_string(),
                        inc_dir.to_string_lossy().into_owned(),
                        src_name.to_string(),
                        "-o".to_string(),
                        out_name.to_string(),
                    ];
                    let mut clean = vec!["nvcc".to_string()];
                    clean.extend(cli_tail.iter().cloned());
                    let inv = parse_driver_argv_with_env_and_cwd(
                        &clean,
                        &env,
                        Some(Path::new(&cwd_s)),
                    )
                    .unwrap()
                    .unwrap();
                    let (target_arch, abi_digest) = compute_invocation_wave_digest(&inv);

                    env.args_preexpanded = true;
                    let mut wire_argv = vec!["nvcc".to_string()];
                    wire_argv.extend(env.encode_to_synthetic_args());
                    wire_argv.extend(cli_tail);

                    let req = CompileRequest {
                        cwd: cwd_s,
                        source_path: src_name.to_string(),
                        output_path: out_name.to_string(),
                        target_arch,
                        codegen_abi_flags_digest: abi_digest,
                        tu_closure_digest: ContentDigest128::ZERO,
                        argv: wire_argv,
                    };
                    bar.wait();
                    CoalescerClient::compile(&sock_p, &req).expect("daemon compile RPC")
                })
            };

            let ha = spawn_client("a.cu", "a.o", ctk_13_4.clone());
            let hb = spawn_client("b.cu", "b.o", ctk_13_5.clone());
            (ha.join().unwrap(), hb.join().unwrap())
        });

        assert_eq!(
            resp_a.exit_code, 0,
            "round {round} Client A (13.4) failed: {}",
            resp_a.diagnostics
        );
        assert_eq!(
            resp_b.exit_code, 0,
            "round {round} Client B (13.5) failed: {}",
            resp_b.diagnostics
        );
        assert_eq!(
            resp_a.wave_id, resp_b.wave_id,
            "round {round}: Client A and Client B must share the SAME coalesced wave"
        );
        assert_eq!(resp_a.wave_size, 2);
        assert_eq!(resp_b.wave_size, 2);

        let a_o = dir.join("a.o");
        let b_o = dir.join("b.o");
        fs::write(&a_o, &resp_a.output_bytes).unwrap();
        fs::write(&b_o, &resp_b.output_bytes).unwrap();

        // Link `a.o` + `b.o` + freestanding `main.c` and execute on ARM64 to verify runtime values!
        if cfg!(target_arch = "aarch64") {
            let main_c = dir.join("check_wave.c");
            fs::write(
                &main_c,
                r#"
extern int query_client_a(void);
extern int query_client_b(void);

int main(void) {
    /* Client A: 13*10000 + 4*100 + 40 == 130440
       Client B: 13*10000 + 5*100 + 50 == 130550 */
    if (query_client_a() != 130440) return 11;
    if (query_client_b() != 130550) return 22;
    return 0;
}
"#,
            )
            .unwrap();
            let exe = dir.join("check_wave_exe");
            run_driver_argv(&[
                "gcc".to_string(),
                "--target=aarch64".to_string(),
                "--freestanding".to_string(),
                main_c.to_string_lossy().into_owned(),
                a_o.to_string_lossy().into_owned(),
                b_o.to_string_lossy().into_owned(),
                "-o".to_string(),
                exe.to_string_lossy().into_owned(),
            ])
            .expect("link freestanding daemon wave check");
            assert_eq!(exec_output_retry(&exe).status.code(), Some(0));
        }
    }

    let metrics = daemon.metrics();
    assert!(
        metrics.header_cache.unit_cache_hits >= 2,
        "expected warm HeaderCache hits across shared CCCL header and waves, got {:?}",
        metrics.header_cache
    );
    daemon.shutdown();
    let _ = fs::remove_dir_all(&dir);
}
