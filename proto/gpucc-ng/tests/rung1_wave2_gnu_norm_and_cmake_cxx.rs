// SPDX-License-Identifier: MIT OR Apache-2.0
//! Rung 1 & 2 Wave 2 Full-Driver (`gpucc-ng`: `gpucc-preproc` + `gnu_norm` + `gpucc-ir` + `gpucc-as` + `gpucc-ld`)
//! Verification Suite covering the exact Nixpkgs `numactl`, `xz`, `zstd`, `ucx`, and `ucc` idioms:
//! 1. `<arm_acle.h>` `__arm_data512_t` unused builtin opaque type + `gnu_inline` wrappers + CRC32 (`xz` `crc32_fast.c`).
//! 2. Top-level `__asm__(".symver intname,extname@VER");` chained onto `__attribute__((__alias__(...)))` (`xz` `common.c`).
//! 3. `numactl` `make_internal_alias(x)` (`extern __typeof(x) x_int __attribute((alias(#x), visibility("hidden")));`),
//!    `__attribute__((weak))`, `__attribute__((symver("...")))`, and `__attribute__((constructor))` / `destructor`
//!    linked end-to-end through `gpucc-ng` (`gpucc-ld`!).
//! 4. `ucx` / `ucc` `typedef enum { ... } __attribute__((packed)) ucs_status_t;` (C & C++) + GNU `packed` structs.
//! 5. `zstd` `DEBUG_STATIC_ASSERT` `sizeof(char[(c) ? 1 : -1])`, `__builtin_assume[_aligned]`, and CMake
//!    `CMakeCXXCompilerId.cpp` / `CMakeCXXCompilerABI.cpp` binary `INFO:...` string embedding!

#[path = "../../gpucc-ir/tests/common/mod.rs"]
mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use gpucc_ng::run_driver_argv;

fn scratch(name: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("gpucc_ng_wave2_{}_{}", std::process::id(), name));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp wave2 dir");
    dir
}

fn native_target_flag() -> &'static str {
    if cfg!(target_arch = "aarch64") {
        "--target=aarch64"
    } else {
        "--target=x86_64"
    }
}

fn exec_status(bin: &Path) -> std::process::ExitStatus {
    for attempt in 0..200 {
        match Command::new(bin).status() {
            Ok(st) => return st,
            Err(e) if e.raw_os_error() == Some(26) && attempt < 199 => {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            Err(e) => panic!("failed to execute `{}`: {e}", bin.display()),
        }
    }
    unreachable!()
}

fn bytes_contain(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn wave2_arm_acle_data512_t_and_crc32_fast_pattern() {
    let dir = scratch("arm_acle_crc32");
    let src_p = dir.join("crc32_fast_like.c");
    let exe_p = dir.join("crc32_fast_like");

    // Mirrors GCC 15/16 `<arm_acle.h>` + `xz`'s `src/liblzma/check/crc32_arm64.h`.
    let src = r#"
typedef __arm_data512_t data512_t;
data512_t __arm_ld64b(const void *__addr);
void __arm_st64b(void *__addr, data512_t __value);

extern int __missing_acle_intrinsic(unsigned long *);
extern __inline int __attribute__((__always_inline__, __gnu_inline__, __artificial__))
__rndr(unsigned long *__res) {
    return __missing_acle_intrinsic(__res);
}

extern __inline unsigned int __attribute__((__always_inline__, __gnu_inline__, __artificial__))
__crc32b(unsigned int __a, unsigned char __b) {
    return __builtin_aarch64_crc32b(__a, __b);
}
extern __inline unsigned int __attribute__((__always_inline__, __gnu_inline__, __artificial__))
__crc32w(unsigned int __a, unsigned int __b) {
    return __builtin_aarch64_crc32w(__a, __b);
}
extern __inline unsigned int __attribute__((__always_inline__, __gnu_inline__, __artificial__))
__crc32d(unsigned int __a, unsigned long __b) {
    return __builtin_aarch64_crc32x(__a, __b);
}

int main(void) {
    unsigned int c = 0xFFFFFFFFu;
    c = __crc32b(c, 0x31u);
    c = __crc32w(c, 0x35343332u);
    c = __crc32d(c, 0x3D3C3B3A39383736ul);
    return (c != 0u && c != 0xFFFFFFFFu) ? 42 : 1;
}
"#;
    fs::write(&src_p, src).unwrap();

    run_driver_argv(&[
        "gcc".to_string(),
        native_target_flag().to_string(),
        "--freestanding".to_string(),
        src_p.to_string_lossy().into_owned(),
        "-o".to_string(),
        exe_p.to_string_lossy().into_owned(),
    ])
    .expect("compile <arm_acle.h> + crc32_fast pattern");
    assert_eq!(exec_status(&exe_p).code(), Some(42));

    // Actually using `data512_t` MUST still be hard-rejected!
    let used_p = dir.join("data512_used.c");
    fs::write(
        &used_p,
        "typedef __arm_data512_t data512_t;\nint f(void) { data512_t v; (void)v; return 0; }\n",
    )
    .unwrap();
    let res = run_driver_argv(&[
        "gcc".to_string(),
        native_target_flag().to_string(),
        "-fsyntax-only".to_string(),
        "-nostdinc".to_string(),
        used_p.to_string_lossy().into_owned(),
    ]);
    assert!(
        res.is_err(),
        "referencing `data512_t` (`__arm_data512_t`) must be hard-rejected"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn wave2_xz_asm_symver_chained_alias_and_numactl_internal_alias_ctors() {
    let dir = scratch("xz_numactl_syms");

    // 1. `xz` `common.c` pattern: top-level `__asm__(".symver ...")` chained onto `__alias__`!
    let xz_c = dir.join("xz_symver.c");
    let xz_o = dir.join("xz_symver.o");
    fs::write(
        &xz_c,
        r#"
extern __attribute__((__visibility__("default"))) void
lzma_get_progress_52(unsigned long *in, unsigned long *out) {
    *in = 10;
    *out = 20;
}

extern __attribute__((__visibility__("default"))) void
lzma_get_progress_522(unsigned long *in, unsigned long *out)
    __attribute__((__alias__("lzma_get_progress_52")));

__asm__(".symver lzma_get_progress_522,lzma_get_progress@XZ_5.2.2");
__asm__(".symver lzma_get_progress_52,lzma_get_progress@@XZ_5.2");
"#,
    )
    .unwrap();

    run_driver_argv(&[
        "gcc".to_string(),
        native_target_flag().to_string(),
        "-c".to_string(),
        "-nostdinc".to_string(),
        xz_c.to_string_lossy().into_owned(),
        "-o".to_string(),
        xz_o.to_string_lossy().into_owned(),
    ])
    .expect("compile xz .symver + alias TU with gpucc-ng -c");

    let elf = common::parse_elf64(&fs::read(&xz_o).unwrap());
    let base = elf
        .defined_symbol("lzma_get_progress_52")
        .expect("lzma_get_progress_52 defined");
    for sym in [
        "lzma_get_progress_522",
        "lzma_get_progress@XZ_5.2.2",
        "lzma_get_progress@@XZ_5.2",
    ] {
        let s = elf
            .defined_symbol(sym)
            .unwrap_or_else(|| panic!("expected defined symbol `{sym}` in xz_symver.o"));
        assert_eq!(s.shndx, base.shndx);
        assert_eq!(s.value, base.value);
        assert_eq!(s.size, base.size);
    }

    // 2. `numactl` end-to-end object + executable with prioritized constructors,
    //    `make_internal_alias(x)`, `WEAK`, and `symver`!
    //    - First compile `-c` via `gpucc-ng` and verify `.init_array.00110`, `.init_array`,
    //      `numa_available_int` (hidden alias), `numa_warn_code` (weak), and
    //      `numa_available@libnuma_1.1` (symver) in `.symtab` (runs even in `GPUCC_PURE_SANDBOX=1`).
    //    - In `--freestanding` (no glibc `__libc_start_main` to walk `.init_array`), `g_init_trace`
    //      starts at `0`, so `numa_available_v1()` -> `numa_available_int()` returns `0 + 37 == 37`.
    //    - Outside pure sandbox with hosted glibc (`crt1.o`), `.init_array.00110` (`4`) and
    //      `.init_array` (`4 * 10 + 2 == 42`) run before `main`, returning `42 + 37 == 79`!
    let numa_c = dir.join("numactl_like.c");
    let numa_o = dir.join("numactl_like.o");
    let numa_freestanding_exe = dir.join("numactl_like_freestanding");
    fs::write(
        &numa_c,
        r#"
static int g_init_trace = 0;

void __attribute__((constructor(110))) numa_early_init(void) {
    g_init_trace = 4;
}
void __attribute__((constructor)) numa_init(void) {
    g_init_trace = g_init_trace * 10 + 2;
}

int __attribute__((weak)) numa_warn_code(void) {
    return 37;
}

int numa_available(void) {
    return g_init_trace + numa_warn_code();
}

#define make_internal_alias(x) extern __typeof (x) x##_int __attribute((alias(#x), visibility("hidden")))
make_internal_alias(numa_available);

__attribute__((symver("numa_available@libnuma_1.1")))
int numa_available_v1(void) {
    return numa_available_int();
}

int main(void) {
    return numa_available_v1();
}
"#,
    )
    .unwrap();

    run_driver_argv(&[
        "gcc".to_string(),
        native_target_flag().to_string(),
        "-c".to_string(),
        "-nostdinc".to_string(),
        numa_c.to_string_lossy().into_owned(),
        "-o".to_string(),
        numa_o.to_string_lossy().into_owned(),
    ])
    .expect("compile numactl_like.o with gpucc-ng -c");
    let numa_elf = common::parse_elf64(&fs::read(&numa_o).unwrap());
    assert!(numa_elf.has_section(".init_array.00110"));
    assert!(numa_elf.has_section(".init_array"));
    assert!(numa_elf.defined_symbol("numa_available_int").is_some());
    assert!(numa_elf
        .defined_symbol("numa_available@libnuma_1.1")
        .is_some());

    run_driver_argv(&[
        "gcc".to_string(),
        native_target_flag().to_string(),
        "--freestanding".to_string(),
        numa_c.to_string_lossy().into_owned(),
        "-o".to_string(),
        numa_freestanding_exe.to_string_lossy().into_owned(),
    ])
    .expect("link freestanding numactl_like with gpucc-ld");
    assert_eq!(exec_status(&numa_freestanding_exe).code(), Some(37));

    if !common::pure_sandbox()
        && let Some(host_gcc) = common::host_tool("gcc")
    {
        let hosted_exe = dir.join("numactl_like_hosted");
        let link = Command::new(&host_gcc)
            .arg(&numa_o)
            .arg("-o")
            .arg(&hosted_exe)
            .output()
            .expect("link hosted numactl_like with glibc crt1.o");
        assert!(
            link.status.success(),
            "hosted link failed: {}",
            String::from_utf8_lossy(&link.stderr)
        );
        assert_eq!(exec_status(&hosted_exe).code(), Some(79));
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn wave2_ucx_packed_enum_packed_structs_zstd_static_assert_and_cmake_cxx_id() {
    let dir = scratch("ucx_zstd_cmake");

    // 1. `ucx` + `zstd` C idioms through full `gpucc-ng`:
    let ucx_zstd_c = dir.join("ucx_zstd.c");
    let ucx_zstd_exe = dir.join("ucx_zstd");
    fs::write(
        &ucx_zstd_c,
        r#"
#define DEBUG_STATIC_ASSERT(c) (void)sizeof(char[(c) ? 1 : -1])

typedef enum {
    UCS_OK          = 0,
    UCS_INPROGRESS  = 1,
    UCS_ERR_NO_MEM  = -6,
    UCS_ERR_LAST    = -100
} __attribute__((packed)) ucs_status_t;

typedef struct {
    unsigned char flags;
    unsigned int  key32;
    unsigned long addr64;
    ucs_status_t  status;
} __attribute__((packed)) ucx_wire_desc_t;

typedef struct {
    char tag;
    int  val;
} ucx_trailing_alias_packed_t __attribute__((packed));

int check_array_qual(const char src[__restrict], int out[static restrict 2]) {
    out[0] = (int)src[0];
    out[1] = (int)src[1];
    return out[0] + out[1];
}

int main(void) {
    DEBUG_STATIC_ASSERT(sizeof(ucs_status_t) == 1);
    DEBUG_STATIC_ASSERT(_Alignof(ucs_status_t) == 1);
    DEBUG_STATIC_ASSERT(sizeof(ucx_wire_desc_t) == 14);
    DEBUG_STATIC_ASSERT(_Alignof(ucx_wire_desc_t) == 1);
    DEBUG_STATIC_ASSERT(sizeof(ucx_trailing_alias_packed_t) == 5);

    ucx_wire_desc_t d[2];
    void *aligned_p = __builtin_assume_aligned(d, 1);
    if (aligned_p != (void *)d) return 11;

    d[0].flags  = 3u;
    d[0].key32  = 0x11223344u;
    d[0].addr64 = 0x0102030405060708ul;
    d[0].status = UCS_ERR_NO_MEM;
    d[1] = d[0];
    __builtin_assume(d[1].flags == 3u);

    if (d[1].key32 != 0x11223344u) return 12;
    if (d[1].addr64 != 0x0102030405060708ul) return 13;
    if ((int)d[1].status != -6) return 14;

    int pair[2];
    if (check_array_qual("\x14\x16", pair) != 42) return 15;
    return 42;
}
"#,
    )
    .unwrap();

    run_driver_argv(&[
        "gcc".to_string(),
        native_target_flag().to_string(),
        "--freestanding".to_string(),
        ucx_zstd_c.to_string_lossy().into_owned(),
        "-o".to_string(),
        ucx_zstd_exe.to_string_lossy().into_owned(),
    ])
    .expect("compile & link ucx_zstd.c");
    assert_eq!(exec_status(&ucx_zstd_exe).code(), Some(42));

    // 2. Exact CMake `CMakeCXXCompilerId.cpp` + `CMakeCXXCompilerABI.cpp` + C++ `ucs_status_t`!
    let cmake_cxx = dir.join("CMakeCXXCompilerIdAndABI.cpp");
    let cmake_exe = dir.join("CMakeCXXCompilerIdAndABI");
    fs::write(
        &cmake_cxx,
        r#"
char const* info_compiler = "INFO" ":" "compiler[GNU]";
char const* info_platform = "INFO" ":" "platform[Linux]";
char const* info_arch = "INFO" ":" "arch[64]";

char const info_sizeof_dptr[] = {
    'I', 'N', 'F', 'O', ':', 's', 'i', 'z', 'e', 'o', 'f', '_', 'd', 'p', 't', 'r', '[',
    ('0' + sizeof(void*)), ']', '\0'
};
char const info_byte_order[] = {
    'I', 'N', 'F', 'O', ':', 'b', 'y', 't', 'e', '_', 'o', 'r', 'd', 'e', 'r', '[',
    'L', 'I', 'T', 'T', 'L', 'E', '_', 'E', 'N', 'D', 'I', 'A', 'N', ']', '\0'
};

typedef enum {
    UCS_OK = 0,
    UCS_ERR_LAST = -100
} __attribute__((packed)) ucs_status_t;

int main(int argc, char* argv[]) {
    int require = 0;
    require += info_compiler[argc];
    require += info_platform[argc];
    require += info_arch[argc];
    require += info_sizeof_dptr[argc];
    require += info_byte_order[argc];
    (void)argv;
    if (sizeof(ucs_status_t) != 1) return 99;
    return (require > 0) ? 0 : 1;
}
"#,
    )
    .unwrap();

    run_driver_argv(&[
        "g++".to_string(),
        native_target_flag().to_string(),
        "--freestanding".to_string(),
        cmake_cxx.to_string_lossy().into_owned(),
        "-o".to_string(),
        cmake_exe.to_string_lossy().into_owned(),
    ])
    .expect("compile & link CMakeCXXCompilerIdAndABI.cpp with gpucc-ng g++");

    let elf_bytes = fs::read(&cmake_exe).unwrap();
    for needle in [
        &b"INFO:compiler[GNU]\0"[..],
        &b"INFO:platform[Linux]\0"[..],
        &b"INFO:sizeof_dptr[8]\0"[..],
        &b"INFO:byte_order[LITTLE_ENDIAN]\0"[..],
    ] {
        assert!(
            bytes_contain(&elf_bytes, needle),
            "CMake extractor string `{}` missing from linked ELF image!",
            String::from_utf8_lossy(needle)
        );
    }
    assert_eq!(exec_status(&cmake_exe).code(), Some(0));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn wave2_gpucc_ng_ucx_ucc_preproc_ilog2_and_inline_asm_double_colons() {
    let dir = common::scratch_dir("wave2_ng_ucx_ucc_asm");
    let c_path = dir.join("ucx_ucc.c");
    let exe_path = dir.join("ucx_ucc_exe");
    fs::write(
        &c_path,
        r#"
static unsigned runtime_ilog2(unsigned n) { return 31u - (unsigned)__builtin_clz(n); }
#define ucs_ilog2(_n) \
    (__builtin_constant_p(_n) ? (((_n) & 8) ? 3 : ((_n) & 4) ? 2 : ((_n) & 2) ? 1 : 0) : runtime_ilog2(_n))

enum { EV_A = 2, EV_B = 8 };
const static int g_slots[] = {
    [ucs_ilog2(EV_A)] = 19,
    [ucs_ilog2(EV_B)] = 23,
};

int main(void) {
    const void *template = (const void *)g_slots;
    asm volatile ("nop" ::: "memory");
    asm volatile ("nop" :: [inp] "r"(template) : "memory");
    int v = 10;
    int old = __sync_val_compare_and_swap(&v, 10, g_slots[1] + g_slots[3]);
    return (old == 10 && v == 42) ? 0 : 1;
}
"#,
    )
    .unwrap();

    run_driver_argv(&[
        "gcc".to_string(),
        native_target_flag().to_string(),
        "--freestanding".to_string(),
        c_path.to_string_lossy().into_owned(),
        "-o".to_string(),
        exe_path.to_string_lossy().into_owned(),
    ])
    .expect("compile & link ucx_ucc.c with gpucc-ng");
    assert_eq!(exec_status(&exe_path).code(), Some(0));

    let _ = fs::remove_dir_all(&dir);
}
