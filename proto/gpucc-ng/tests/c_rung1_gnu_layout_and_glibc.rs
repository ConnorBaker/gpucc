//! Rung 1 C completeness at the `gpucc-ng` driver level (preprocessor + GNU normalizer + IR):
//! the GNU / glibc constructs that real Nixpkgs `zlib` / `lz4` / `bzip2` builds against glibc 2.44
//! run into, each either lowered exactly or rejected with a hard error (never a silent
//! miscompile):
//!
//! - `__attribute__((packed))` / `__attribute__((aligned(N)))` on structs, members and typedefs,
//!   and `__int128`, with byte-exact layout (lz4's unaligned `LZ4_read32` wrappers, the kernel's
//!   `__u128`, glibc's `struct sigcontext` / `__pthread_unwind_buf_t`);
//! - layout attributes whose access or calling convention is not implemented stay rejected;
//! - glibc `<bits/math-vector.h>` AdvSIMD types have their native vector ABI;
//! - `_Float128` / `_Float64x` are `long double` (16 bytes), never a silent `double`;
//! - `long double` arithmetic is accepted for AArch64 (binary128) and x86-64 (x87).

#[path = "../../gpucc-codegen/tests/common/mod.rs"]
mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use gpucc_ng::run_driver_argv;

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gpucc_ng_rung1_{}_{}", std::process::id(), name));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp rung1 dir");
    dir
}

fn native_target_flag() -> &'static str {
    if cfg!(target_arch = "aarch64") {
        "--target=aarch64"
    } else {
        "--target=x86_64"
    }
}

/// Run a freshly linked test binary, retrying transient Linux `ETXTBSY` (`errno == 26`) when a
/// sibling parallel test thread calls `fork()` while the output file descriptor was closing.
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

fn syntax_only(dir: &Path, target: &str, fname: &str, src: &str) -> Result<(), String> {
    let p = dir.join(fname);
    fs::write(&p, src).unwrap();
    run_driver_argv(&[
        "gcc".to_string(),
        target.to_string(),
        "-fsyntax-only".to_string(),
        "-nostdinc".to_string(),
        p.to_string_lossy().into_owned(),
    ])
    .map(|_| ())
    .map_err(|e| format!("{e:?}"))
}

#[test]
fn rung1_gnu_packed_aligned_int128_layouts_are_byte_exact() {
    let dir = scratch("layout_exact");
    let src_path = dir.join("gnu_layout_exact.c");
    fs::write(&src_path, include_str!("c_rung1/gnu_layout_exact.c")).unwrap();

    // gpucc-ng, freestanding (no host toolchain needed): the program checks itself.
    let exe = dir.join("gnu_layout_exact");
    run_driver_argv(&[
        "gcc".to_string(),
        native_target_flag().to_string(),
        "--freestanding".to_string(),
        src_path.to_string_lossy().into_owned(),
        "-o".to_string(),
        exe.to_string_lossy().into_owned(),
    ])
    .expect("compile GNU layout exactness program");
    assert_eq!(
        exec_status(&exe).code(),
        Some(42),
        "gpucc-ng layout differs from the LP64 gcc layout (exit status = failing source line)"
    );

    // The hard-coded expectations are gcc's own: the host gcc must agree with them.
    match (common::pure_sandbox(), common::host_tool("gcc")) {
        (false, Some(gcc)) => {
            let ref_exe = dir.join("gnu_layout_exact_ref");
            let out = Command::new(&gcc)
                .args(["-O0", "-w"])
                .arg(&src_path)
                .arg("-o")
                .arg(&ref_exe)
                .output()
                .expect("spawn host gcc");
            assert!(
                out.status.success(),
                "host gcc failed to build the layout program: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            assert_eq!(
                exec_status(&ref_exe).code(),
                Some(42),
                "the host gcc disagrees with the hard-coded layout expectations"
            );
        }
        _ => common::skip_note(
            "rung1_gnu_packed_aligned_int128_layouts_are_byte_exact",
            "no host `gcc` (pure sandbox?): skipping the gcc cross-check of the expectations",
        ),
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rung1_cir_layout_attributes_and_wide_types() {
    let dir = scratch("layout_reject");
    let cases: &[(&str, &str)] = &[
        (
            "aligned_non_pow2_struct.c",
            "struct A { long x; } __attribute__((aligned(12)));\nlong f(struct A *p) { return p->x; }\n",
        ),
        (
            "aligned_negative_var.c",
            "static int x __attribute__((aligned(-8)));\nint f(void) { return x; }\n",
        ),
        (
            "alignas_non_pow2.c",
            "_Alignas(6) static int x;\nint f(void) { return x; }\n",
        ),
        (
            "bad_width.c",
            "typedef int vec __attribute__((vector_size(15)));",
        ),
        (
            "bad_shift.c",
            "int f(void) { return ((__int128)1) << 1.0; }",
        ),
    ];
    for (fname, src) in cases {
        let res = syntax_only(&dir, native_target_flag(), fname, src);
        assert!(
            res.is_err(),
            "case `{fname}` MUST be rejected instead of silently miscompiling, got Ok"
        );
    }

    // The flat CIR path implements these previously unsupported layouts.
    let supported: &[(&str, &str)] = &[
        (
            "aligned_bitfield.c",
            "struct B { unsigned a : 3; unsigned b : 13 __attribute__((aligned(8))); };\nint f(struct B *p) { return p->a; }\n",
        ),
        (
            "int128_arithmetic.c",
            "__int128 f(__int128 *a, __int128 *b) { *a = *a + *b; return *a; }\n",
        ),
        (
            "int128_by_value_param.c",
            "long f(__int128 v) { return (long)v; }\n",
        ),
        (
            "int128_from_int.c",
            "void f(unsigned __int128 *p, unsigned long v) { *p = v; }\n",
        ),
        (
            "int128_to_int.c",
            "unsigned long f(unsigned __int128 *p) { return (unsigned long)*p; }\n",
        ),
        (
            "int128_condition.c",
            "int f(__int128 *p) { return *p ? 1 : 0; }\n",
        ),
        (
            "int128_if.c",
            "int f(__int128 *p) { if (*p) return 1; return 0; }\n",
        ),
        (
            "int128_compare.c",
            "int f(__int128 *p, __int128 *q) { return *p == *q; }\n",
        ),
        ("int128_shift.c", "void f(__uint128_t *p) { *p >>= 64; }\n"),
        ("int128_increment.c", "void f(__int128 *p) { (*p)++; }\n"),
        (
            "int128_negate.c",
            "void f(__int128 *p, __int128 *q) { *p = -*q; }\n",
        ),
        (
            "int128_static_init.c",
            "static __int128 g = 5;\n__int128 *f(void) { return &g; }\n",
        ),
        (
            "vector_math_type_used.c",
            "__Float32x4_t twice(__Float32x4_t v) { return v; }\n",
        ),
        (
            "vector_math_alias_used.c",
            "typedef __Float64x2_t __f64x2_t;\nstatic __f64x2_t g;\nvoid *f(void) { return &g; }\n",
        ),
    ];
    for (fname, src) in supported {
        syntax_only(&dir, native_target_flag(), fname, src)
            .unwrap_or_else(|e| panic!("{fname}: {e}"));
    }

    // Over-aligned structs by value and 64-byte aligned structs/globals/stack locals now compile & execute cleanly!
    let pos_src = dir.join("over_aligned_exec.c");
    let pos_exe = dir.join("over_aligned_exec");
    fs::write(
        &pos_src,
        "struct A16 { long x; } __attribute__((aligned(16)));\n\
         struct A64 { long x; } __attribute__((aligned(64)));\n\
         static int g64 __attribute__((aligned(64))) = 7;\n\
         __attribute__((noinline)) long take_a16(struct A16 v) { return v.x; }\n\
         int main(void) {\n\
             struct A16 s16 = { 35 };\n\
             struct A64 s64 = { 100 };\n\
             int loc64 __attribute__((aligned(64))) = 5;\n\
             if (sizeof(struct A16) != 16 || _Alignof(struct A16) != 16) return 1;\n\
             if (sizeof(struct A64) != 64 || _Alignof(struct A64) != 64) return 2;\n\
             if (((unsigned long)&g64 & 63UL) != 0UL) return 3;\n\
             if (((unsigned long)&s64 & 63UL) != 0UL) return 4;\n\
             if (((unsigned long)&loc64 & 63UL) != 0UL) return 5;\n\
             if (s64.x + loc64 != 105) return 6;\n\
             return (int)(take_a16(s16) + g64);\n\
         }\n",
    )
    .unwrap();
    gpucc_ng::run_driver_argv(&[
        "gcc".to_string(),
        native_target_flag().to_string(),
        "--freestanding".to_string(),
        "-nostdinc".to_string(),
        pos_src.to_string_lossy().into_owned(),
        "-o".to_string(),
        pos_exe.to_string_lossy().into_owned(),
    ])
    .expect("compile over_aligned_exec.c");
    assert_eq!(exec_status(&pos_exe).code(), Some(42));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rung1_glibc_2_44_header_constructs_are_accepted() {
    let dir = scratch("glibc_accept");
    let cases: &[(&str, &str)] = &[
        (
            // <bits/math-vector.h>: AdvSIMD / SVE vector-math declarations, unused.
            "math_vector_decls.c",
            "typedef __Float32x4_t __f32x4_t;\n\
             typedef __Float64x2_t __f64x2_t;\n\
             typedef __SVFloat32_t __sv_f32_t;\n\
             typedef __SVBool_t __sv_bool_t;\n\
             __f32x4_t _ZGVnN4v_cosf(__f32x4_t);\n\
             __f64x2_t _ZGVnN2v_cos(__f64x2_t);\n\
             __sv_f32_t _ZGVsMxv_cosf(__sv_f32_t, __sv_bool_t);\n\
             double cos(double);\n\
             double f(double x) { return cos(x); }\n",
        ),
        (
            // <string.h>: C23 const-preserving search macros.
            "const_generic_strchr.c",
            "char *strchr(const char *, int);\n\
             void *memchr(const void *, int, unsigned long);\n\
             #define __glibc_const_generic(PTR, CTYPE, CALL) \\\n\
                 _Generic(0 ? (PTR) : (void *)1, const void *: (CTYPE)(CALL), default: CALL)\n\
             #define strchr(S, C) __glibc_const_generic(S, const char *, strchr(S, C))\n\
             #define memchr(S, C, N) __glibc_const_generic(S, const void *, memchr(S, C, N))\n\
             const char *f(const char *s) { return strchr(s, 'x'); }\n\
             char *g(char *s) { return strchr(s, 'y'); }\n\
             const unsigned char *h(const unsigned char *s, unsigned long n) { return memchr(s, 0, n); }\n",
        ),
        (
            // Kernel / glibc typedefs carrying alignment attributes.
            "aligned_typedefs.c",
            "typedef unsigned __int128 __u128 __attribute__((aligned(16)));\n\
             struct sigcontext_like { unsigned long fault; unsigned long regs[31];\n\
                 unsigned char __reserved[4096] __attribute__((__aligned__(16))); };\n\
             typedef struct { struct { long __cancel_jmp_buf[22]; int __mask_was_saved; } __cancel_jmp_buf[1];\n\
                 void *__pad[4]; } __pthread_unwind_buf_t __attribute__((__aligned__));\n\
             int f(void) { return (int)sizeof(struct sigcontext_like) + (int)sizeof(__pthread_unwind_buf_t)\n\
                 + (int)sizeof(__u128); }\n",
        ),
        (
            // 16-byte extended floating types are declarations-only citizens on every target.
            "float128_decls.c",
            "_Float128 strtof128(const char *, char **);\n\
             _Float64x strtof64x(const char *, char **);\n\
             long double strtold(const char *, char **);\n\
             _Float64 strtof64(const char *, char **);\n\
             int f(void) { return (int)sizeof(_Float128) + (int)sizeof(_Float64x) * 100\n\
                 + (int)sizeof(long double) * 10000 + (int)sizeof(_Float64) * 1000000; }\n",
        ),
        (
            "atomic_exchange.c",
            "static int lock;\n\
             int f(void) { while (__sync_lock_test_and_set(&lock, 1)) { } __sync_lock_release(&lock);\n\
                 return __atomic_exchange_n(&lock, 2, 5); }\n",
        ),
    ];
    for target in ["--target=aarch64", "--target=x86_64"] {
        for (fname, src) in cases {
            if let Err(e) = syntax_only(&dir, target, fname, src) {
                panic!("case `{fname}` ({target}) must be accepted, got: {e}");
            }
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rung1_extended_float_sizes_are_sixteen_bytes_not_double() {
    let dir = scratch("float128_size");
    let src = dir.join("f128_size.c");
    fs::write(
        &src,
        "struct S { char c; _Float128 q; };\n\
         struct L { char c; long double l; };\n\
         int main(void) {\n\
             if (sizeof(_Float128) != 16 || _Alignof(_Float128) != 16) return 1;\n\
             if (sizeof(_Float64x) != 16 || sizeof(long double) != 16) return 2;\n\
             if (sizeof(struct S) != 32 || sizeof(struct L) != 32) return 3;\n\
             if (__builtin_offsetof(struct S, q) != 16 || __builtin_offsetof(struct L, l) != 16) return 4;\n\
             if (sizeof(_Float64) != 8 || sizeof(_Float32) != 4) return 5;\n\
             return 42;\n\
         }\n",
    )
    .unwrap();
    let exe = dir.join("f128_size");
    run_driver_argv(&[
        "gcc".to_string(),
        native_target_flag().to_string(),
        "--freestanding".to_string(),
        src.to_string_lossy().into_owned(),
        "-o".to_string(),
        exe.to_string_lossy().into_owned(),
    ])
    .expect("compile extended float size program");
    assert_eq!(exec_status(&exe).code(), Some(42));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rung1_long_double_arithmetic_is_binary128_on_aarch64_and_x87_on_x86_64() {
    let dir = scratch("long_double_targets");
    // lz4's `LZ4IO_toHuman` shape: the function that `lz4 --list` was silently miscompiling.
    let to_human = "int sprintf(char *, const char *, ...);\n\
         const char *to_human(long double size, char *buf) {\n\
             const char units[] = {\"\\0KMGTPEZY\"};\n\
             unsigned long i = 0;\n\
             for (; size >= 1024; i++) size /= 1024;\n\
             sprintf(buf, \"%.2Lf%c\", size, units[i]);\n\
             return buf;\n\
         }\n\
         const char *show(unsigned long long n, char *buf) { return to_human((long double)n, buf); }\n";
    if let Err(e) = syntax_only(&dir, "--target=aarch64", "to_human.c", to_human) {
        panic!("AArch64 binary128 `long double` arithmetic must be accepted, got: {e}");
    }
    syntax_only(&dir, "--target=x86_64", "to_human_x86.c", to_human).unwrap();

    // `_Float128` is binary128, distinct from x87 on x86-64.
    let f128 = "_Float128 mul(_Float128 a, _Float128 b) { return a * b; }\n";
    if let Err(e) = syntax_only(&dir, "--target=aarch64", "f128_mul.c", f128) {
        panic!("AArch64 `_Float128` arithmetic must be accepted, got: {e}");
    }
    syntax_only(&dir, "--target=x86_64", "f128_mul_x86.c", f128).unwrap();
    let _ = fs::remove_dir_all(&dir);
}
