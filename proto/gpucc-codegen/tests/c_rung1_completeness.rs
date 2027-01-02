//! Rung 1 C completeness: the C gaps found by the shadow census of real Nixpkgs `zlib` / `lz4`
//! builds, each verified differentially against `gcc` (`-O0` reference unit, see
//! `c99_abi_and_pic.rs` for why not `-O2`) on live AArch64 and, when a cross `gcc` plus
//! `qemu-x86_64` are on `$PATH`, on live x86-64:
//!
//! 1. forward incomplete `typedef struct Tag Alias;` used as `Alias *` before the definition;
//! 2. casts applied to `sizeof` / `_Alignof` (`(int)sizeof(z_stream)`, chained casts);
//! 3. multi-keyword, qualified and function-pointer prefix casts;
//! 4. LP64 variadic callee definitions (`va_start` / `va_arg` / `va_end` / `va_copy`) and C struct
//!    returns by value (register classes and sret), in both call directions across the ABI;
//! 5. `sizeof(expr)` / `sizeof("str")` / `offsetof` / casts in static initializers, enumerator
//!    values and array bounds;
//! 6. bit-field read / write / compound assignment / `++` / `--` and initializers with exact layout;
//!
//! plus the blockers those builds uncovered afterwards: C11 `_Generic` (glibc 2.44's
//! const-preserving `strchr` family), atomic exchange builtins, function-local anonymous
//! aggregates aliasing file-scope ones (a silent `lz4hc` miscompile), and a real AArch64 binary128
//! `long double` (previously silently lowered as `double`, which broke `lz4 --list`).
//!
//! Every test first compiles with `gpucc-ir` for both targets (pure Rust, always runs); the
//! external `gcc` / `qemu` steps print `[SKIP]` and return when the tools are absent or
//! `GPUCC_PURE_SANDBOX` is set.

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

use crate::common::compile_to_target;
use gpucc_algebra::ParallelCpuBackend;
use gpucc_fe::cir_fe::{FrontendLangOpts, Standard, parse_tu};
use gpucc_ir::TargetArch;

const GENERIC_DRIVER: &str = "int unit_main(void);\nint main(void) { return unit_main(); }\n";

/// Which targets a unit is valid C for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Arches {
    Both,
    /// The unit depends on the AArch64 `long double` format.
    AArch64Only,
}

fn run_checked(cmd: &mut Command, what: &str) -> Output {
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn {what}: {e}"));
    assert!(
        out.status.success(),
        "{what} failed ({:?})\n--- stdout ---\n{}\n--- stderr ---\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

fn tool_runs(tool: &str) -> bool {
    Command::new(tool)
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// An x86-64 cross C compiler plus a user-mode emulator able to run what it links.
struct X86LiveToolchain {
    cc: String,
    qemu: String,
}

/// Locate (once) an x86-64 cross `gcc` and `qemu-x86_64` on `$PATH` (or via `GPUCC_X86_64_CC` /
/// `GPUCC_QEMU_X86_64`) and prove the pair really executes a hello-world before trusting it.
fn x86_live_toolchain() -> Option<&'static X86LiveToolchain> {
    static TOOLCHAIN: OnceLock<Option<X86LiveToolchain>> = OnceLock::new();
    TOOLCHAIN
        .get_or_init(|| {
            if common::pure_sandbox() {
                return None;
            }
            let mut cc_candidates: Vec<String> =
                std::env::var("GPUCC_X86_64_CC").into_iter().collect();
            cc_candidates
                .extend(["x86_64-unknown-linux-gnu-gcc", "x86_64-linux-gnu-gcc"].map(String::from));
            let mut qemu_candidates: Vec<String> =
                std::env::var("GPUCC_QEMU_X86_64").into_iter().collect();
            qemu_candidates.extend(["qemu-x86_64", "qemu-x86_64-static"].map(String::from));
            let cc = cc_candidates.into_iter().find(|c| tool_runs(c))?;
            let qemu = qemu_candidates.into_iter().find(|q| tool_runs(q))?;

            let dir = common::scratch_dir("rung1-x86-probe");
            let probe_c = dir.join("probe.c");
            let probe_exe = dir.join("probe");
            fs::write(
                &probe_c,
                "#include <stdio.h>\nint main(void) { puts(\"gpucc-x86-probe-ok\"); return 0; }\n",
            )
            .ok()?;
            let built = Command::new(&cc)
                .arg(&probe_c)
                .arg("-o")
                .arg(&probe_exe)
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
            let ran = built
                && Command::new(&qemu)
                    .arg(&probe_exe)
                    .output()
                    .map(|o| o.status.success() && o.stdout.starts_with(b"gpucc-x86-probe-ok"))
                    .unwrap_or(false);
            let _ = fs::remove_dir_all(&dir);
            ran.then_some(X86LiveToolchain { cc, qemu })
        })
        .as_ref()
}

fn link_driver(cc: &Path, opt: &str, dir: &Path, driver_c: &Path, obj: &Path, exe: &str) -> PathBuf {
    let exe_path = dir.join(exe);
    run_checked(
        Command::new(cc)
            .args([opt, "-w"])
            .arg(driver_c)
            .arg(obj)
            .arg("-o")
            .arg(&exe_path)
            .arg("-lm"),
        &format!("{} link of {exe}", cc.display()),
    );
    exe_path
}

fn assert_same_output(what: &str, reference: &str, ours: &str) {
    if reference == ours {
        return;
    }
    let first_diff = reference
        .lines()
        .zip(ours.lines())
        .enumerate()
        .find(|(_, (r, o))| r != o)
        .map(|(n, (r, o))| format!("line {}:\n  gcc     : {r}\n  gpucc-ir: {o}", n + 1))
        .unwrap_or_else(|| {
            format!(
                "line counts differ: gcc {} vs gpucc-ir {}",
                reference.lines().count(),
                ours.lines().count()
            )
        });
    panic!("{what}: gpucc-ir output differs from the gcc reference at {first_diff}");
}

/// One live differential run: `unit_c` compiled by gpucc-ir (`gp_obj`) and by `cc -O0`, each
/// linked under the `cc`-built `driver_c`, executed (through `runner` when given), outputs
/// compared byte-for-byte and checked against the hard-coded `expect` lines.
#[allow(clippy::too_many_arguments)]
fn run_live(
    what: &str,
    cc: &Path,
    runner: Option<&str>,
    dir: &Path,
    unit_path: &Path,
    drv_path: &Path,
    gp_obj_bytes: &[u8],
    tag: &str,
    expect: &[&str],
) {
    let gp_obj = dir.join(format!("unit.{tag}.gp.o"));
    fs::write(&gp_obj, gp_obj_bytes).unwrap();
    let ref_obj = dir.join(format!("unit.{tag}.ref.o"));
    run_checked(
        Command::new(cc)
            .args(["-O0", "-w", "-c"])
            .arg(unit_path)
            .arg("-o")
            .arg(&ref_obj),
        &format!("{what}: gcc -O0 reference compile"),
    );
    let ref_exe = link_driver(cc, "-O0", dir, drv_path, &ref_obj, &format!("run_{tag}_ref"));
    let gp_exe = link_driver(cc, "-O0", dir, drv_path, &gp_obj, &format!("run_{tag}_gp"));
    let run = |exe: &Path, label: &str| -> String {
        let mut cmd = match runner {
            Some(r) => {
                let mut c = Command::new(r);
                c.arg(exe);
                c
            }
            None => Command::new(exe),
        };
        String::from_utf8_lossy(&run_checked(&mut cmd, &format!("{what}: {label}")).stdout)
            .into_owned()
    };
    let ref_out = run(&ref_exe, "gcc reference binary");
    let gp_out = run(&gp_exe, "gpucc-ir binary");
    assert!(!ref_out.is_empty(), "{what}: reference binary printed nothing");
    assert_same_output(what, &ref_out, &gp_out);
    for line in expect {
        assert!(
            gp_out.lines().any(|l| l == *line),
            "{what}: expected output line `{line}` missing from:\n{gp_out}"
        );
    }
}

/// Differential execution of `unit_c` (gpucc-ir vs `gcc`) under `driver_c`.
fn differential(name: &str, unit_c: &str, driver_c: &str, arches: Arches, expect: &[&str]) {
    let backend = ParallelCpuBackend::with_threads(4);

    // --- Pure Rust: the unit must compile for every applicable target ---
    let arm_o = compile_to_target(&[("unit.c", unit_c)], TargetArch::AArch64, &backend)
        .unwrap_or_else(|e| panic!("{name}: gpucc-ir AArch64 compile failed: {e}"));
    assert_eq!(&arm_o[..4], b"\x7fELF");
    assert_eq!(u16::from_le_bytes([arm_o[18], arm_o[19]]), 183, "e_machine != EM_AARCH64");
    let x86_o = if arches == Arches::Both {
        let o = compile_to_target(&[("unit.c", unit_c)], TargetArch::X86_64, &backend)
            .unwrap_or_else(|e| panic!("{name}: gpucc-ir x86-64 compile failed: {e}"));
        assert_eq!(&o[..4], b"\x7fELF");
        assert_eq!(u16::from_le_bytes([o[18], o[19]]), 62, "e_machine != EM_X86_64");
        Some(o)
    } else {
        None
    };

    if common::pure_sandbox() {
        common::skip_note(name, "pure sandbox: no gcc / qemu differential execution");
        return;
    }
    let dir = common::scratch_dir(&format!("rung1-{name}"));
    let unit_path = dir.join("unit.c");
    let drv_path = dir.join("drv.c");
    fs::write(&unit_path, unit_c).unwrap();
    fs::write(&drv_path, driver_c).unwrap();

    match common::native_aarch64_gcc() {
        Some(gcc) => run_live(
            &format!("{name} [aarch64]"),
            &gcc,
            None,
            &dir,
            &unit_path,
            &drv_path,
            &arm_o,
            "a64",
            expect,
        ),
        None => common::skip_note(name, "no native AArch64 `gcc`: skipping live AArch64 execution"),
    }

    if let Some(x86_o) = x86_o {
        match x86_live_toolchain() {
            Some(tc) => run_live(
                &format!("{name} [x86_64/qemu]"),
                Path::new(&tc.cc),
                Some(&tc.qemu),
                &dir,
                &unit_path,
                &drv_path,
                &x86_o,
                "x64",
                expect,
            ),
            None => common::skip_note(
                name,
                "no x86-64 cross gcc + qemu-x86_64 on $PATH: skipping live x86-64 execution",
            ),
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

/// `src` must be rejected for `arch` with an error mentioning `needle` (never miscompiled).
fn must_reject(what: &str, src: &str, arch: TargetArch, needle: &str) {
    let backend = ParallelCpuBackend::with_threads(2);
    match compile_to_target(&[("unit.c", src)], arch, &backend) {
        Ok(_) => panic!("{what}: MUST be rejected instead of silently miscompiling, got Ok"),
        Err(e) => assert!(
            e.contains(needle),
            "{what}: rejected, but the diagnostic does not mention `{needle}`: {e}"
        ),
    }
}

fn must_compile(what: &str, src: &str, arch: TargetArch) {
    let backend = ParallelCpuBackend::with_threads(2);
    if let Err(e) = compile_to_target(&[("unit.c", src)], arch, &backend) {
        panic!("{what}: must compile, got: {e}");
    }
}

// ================================================================================================
// Gap 1: forward incomplete struct typedefs
// ================================================================================================

#[test]
fn rung1_forward_incomplete_struct_typedef_completed_in_place() {
    differential(
        "fwd_struct",
        include_str!("c_rung1/fwd_struct.c"),
        GENERIC_DRIVER,
        Arches::Both,
        &[
            "sizes 32 128 40 24",
            "stride 96 3",
            "list 5 3948 26 1",
            "bind 10 42 7",
            "nested 77 200 64",
        ],
    );
}

// ================================================================================================
// Gaps 2 + 3: casts on sizeof / _Alignof, multi-keyword / qualified / function-pointer casts
// ================================================================================================

#[test]
fn rung1_casts_on_sizeof_multi_keyword_qualified_and_function_pointer() {
    differential(
        "casts",
        include_str!("c_rung1/casts.c"),
        GENERIC_DRIVER,
        Arches::Both,
        &["sizeof 24 45 74 -6 0", "qual 627", "fn 3094 1001"],
    );
}

// ================================================================================================
// Gap 4: variadic callee definitions + struct returns
// ================================================================================================

#[test]
fn rung1_variadic_callee_definitions_and_struct_returns_both_directions() {
    differential(
        "variadic_sret",
        include_str!("c_rung1/variadic_sret.c"),
        include_str!("c_rung1/variadic_sret_drv.c"),
        Arches::Both,
        &[
            "ints 0 18 398574",
            "twice 294045 54925750217",
            "fmt 42 -5|str|3.142|Z|34359738368|ff|  9.9|8|9|10",
            "drvva 4097",
            "small A 21 8 144 5 6 10 1099511627776 -1099511627776",
            "big 11 22 33 3 102 33",
            "D ints 580 44281",
            "D big -3 -6 -9 20 119 220",
        ],
    );
}

// ================================================================================================
// Gap 5: constant expressions in static initializers, enumerators and array bounds
// ================================================================================================

#[test]
fn rung1_sizeof_offsetof_and_casts_in_static_initializers_enums_and_bounds() {
    differential(
        "const_exprs",
        include_str!("c_rung1/const_exprs.c"),
        GENERIC_DRIVER,
        Arches::Both,
        &[
            "enum 8 4 17 44 -8 5 60 80 9 10",
            "k 32 32 8 10 7 65 3 65535 68 32 64 32 11 254 -32767 8 10",
            "bounds 25 56 14 7 20 12 16",
            "loc 8 8 80 60",
            "switch 1 2 3 4 0",
        ],
    );
}

// ================================================================================================
// Gap 6: bit-fields
// ================================================================================================

#[test]
fn rung1_bitfield_layout_extraction_compound_assign_incdec_and_initializers() {
    differential(
        "bitfields",
        include_str!("c_rung1/bitfields.c"),
        GENERIC_DRIVER,
        Arches::Both,
        &[
            "size 4 16 8 16 8 4 16",
            "g_b1[4] 8d 1a 00 00",
            "trunc 1 19 -3 1",
            "assign 5 5 7",
            "union fffff123 291 1048575",
            "promote 1 4 1",
        ],
    );
}

// ================================================================================================
// `_Generic`, atomic exchange, local anonymous aggregates
// ================================================================================================

#[test]
fn rung1_generic_selection_atomic_exchange_and_local_anonymous_aggregates() {
    differential(
        "generic_atomics_anon",
        include_str!("c_rung1/generic_atomics_anon.c"),
        GENERIC_DRIVER,
        Arches::Both,
        &[
            "generic 987657657 186942 hellO world",
            "spin 3 1",
            "anon 5040408 1121632 4 32 8 15",
        ],
    );
}

#[test]
fn rung1_generic_selections_that_depend_on_erased_types_are_rejected() {
    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        // `long` and `long long` are one type inside gpucc-ir.
        must_reject(
            "_Generic long vs default",
            "int f(long x) { return _Generic(x, long: 1, default: 2); }\n",
            arch,
            "unsupported `_Generic`",
        );
        // An `int` controlling expression may be an enumerated type (`unsigned int` for gcc).
        must_reject(
            "_Generic int vs unsigned",
            "int f(int x) { return _Generic(x, int: 1, unsigned: 2); }\n",
            arch,
            "unsupported `_Generic`",
        );
        must_reject(
            "_Generic without match or default",
            "int f(double x) { return _Generic(x, int: 1, float: 2); }\n",
            arch,
            "matches no association",
        );
        must_compile(
            "_Generic exact selections",
            "struct P { int x; };\n\
             int f(float a, struct P p, short s, unsigned u) {\n\
                 return _Generic(a, float: 1, double: 2) + _Generic(p, struct P: 10, default: 20)\n\
                      + _Generic(s, short: 100, int: 200) + _Generic(u, int: 1000, unsigned: 2000);\n\
             }\n",
            arch,
        );
    }
}

#[test]
fn rung1_atomic_exchange_rejects_non_scalar_pointees() {
    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        must_reject(
            "atomic exchange of a struct",
            "struct S { long a, b; };\n\
             void f(struct S *p, struct S v) { __atomic_exchange_n(p, v, 5); }\n",
            arch,
            "",
        );
    }
}

// ================================================================================================
// Flexible / zero-length array members (glibc `struct file_handle` under `_GNU_SOURCE`: bzip2)
// ================================================================================================

#[test]
fn rung1_flexible_and_zero_length_array_members_are_zero_sized_arrays() {
    differential(
        "flex_array",
        include_str!("c_rung1/flex_array.c"),
        GENERIC_DRIVER,
        Arches::Both,
        &[
            "size 8 8 8 1 8 8 16",
            "off 8 8 4 1 8 8 8",
            "use 15000045 3000009 flexible T 9 90 0 2.5 7 e 24 26",
        ],
    );
    // Initializing the flexible elements (a GNU extension that grows the object) is rejected.
    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        must_reject(
            "static flexible array member initializer",
            "struct flex { int n; long tail[]; };\n\
             static struct flex g = { 2, { 1, 2 } };\n\
             long f(void) { return g.tail[1]; }\n",
            arch,
            "flexible",
        );
        must_reject(
            "automatic zero-length array member initializer",
            "struct s { int n; char z[0]; };\n\
             int f(void) { struct s l = { 2, \"ab\" }; return l.n; }\n",
            arch,
            "flexible",
        );
        must_reject(
            "negative array bound",
            "struct s { int n; char z[-1]; };\nint f(struct s *p) { return p->n; }\n",
            arch,
            "negative",
        );
    }
}

// ================================================================================================
// `long double`
// ================================================================================================

#[test]
fn rung1_aarch64_long_double_is_binary128_bit_exact_vs_gcc() {
    differential(
        "long_double",
        include_str!("c_rung1/long_double_aarch64.c"),
        GENERIC_DRIVER,
        Arches::AArch64Only,
        &[
            "16 16 48 16",
            "141.27K 5.00M 12.00",
            "g2         bffb999999999999999999999999999a -0.1 -0x1.999999999999999999999999999ap-4",
            "gden       00000000000000000000000000000001 6.47517511943802511092443895823e-4966 0x0.0000000000000000000000000001p-16382",
            "div        3ffa1111111111111111111111111111 0.0333333333333333333333333333333 0x1.1111111111111111111111111111p-5",
        ],
    );
}

/// `long double` literals folded into `double` / `float` / integer constants, on both targets
/// (x86-64 keeps this much of `long double`: a literal never needs an x87 register).
#[test]
fn rung1_long_double_literals_fold_exactly_into_other_arithmetic_types() {
    differential(
        "long_double_literal_fold",
        include_str!("c_rung1/long_double_literal_fold.c"),
        GENERIC_DRIVER,
        Arches::Both,
        &["123456789012345678 -7 4294967295 18446744073709551615 9007199254740993 -9223372036854775808 -128 65535 1 0"],
    );
}

#[test]
fn rung1_long_double_unsupported_uses_are_rejected_never_lowered_as_double() {
    const DECLS_ONLY: &str = "long double strtold(const char *, char **);\n\
         typedef long double ld_t;\n\
         struct S { char c; long double v; };\n\
         extern long double g_ext;\n\
         int sizes(void) { return (int)sizeof(long double) * 100 + (int)_Alignof(ld_t) + (int)sizeof(struct S) * 10000; }\n\
         void copy(long double *dst, const long double *src) { *dst = *src; }\n";
    // Declarations, layout and plain copies are fine on both targets (16 bytes, 16-aligned).
    must_compile("long double declarations [aarch64]", DECLS_ONLY, TargetArch::AArch64);
    must_compile("long double declarations [x86-64]", DECLS_ONLY, TargetArch::X86_64);

    // x86-64: the x87 80-bit format is not implemented; every value use is a hard error.
    let x87_cases: &[(&str, &str)] = &[
        ("arithmetic", "long double f(long double *p) { *p = *p + 1; return *p; }\n"),
        ("literal", "void f(long double *p) { *p = 1.5L; }\n"),
        ("to double", "double f(long double *p) { return (double)*p; }\n"),
        ("from int", "void f(long double *p, int x) { *p = x; }\n"),
        ("compare", "int f(long double *a, long double *b) { return *a < *b; }\n"),
        ("condition", "int f(long double *a) { if (*a) return 1; return 0; }\n"),
        ("by-value parameter", "int f(long double a) { return 1; }\n"),
        ("by-value return", "long double g(void); void f(long double *p) { *p = g(); }\n"),
        ("variadic argument", "int printf(const char *, ...); void f(long double *p) { printf(\"%Lf\", *p); }\n"),
        ("static initializer", "static long double g = 1.5L;\nlong double *f(void) { return &g; }\n"),
        ("negation", "void f(long double *p) { *p = -*p; }\n"),
    ];
    for (what, src) in x87_cases {
        must_reject(
            &format!("x86-64 long double {what}"),
            src,
            TargetArch::X86_64,
            "long double",
        );
    }

    // Both targets: shapes without an implemented lowering.
    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        must_reject(
            "struct carrying long double by value",
            "struct W { long double v; };\nstruct W f(struct W w) { return w; }\n",
            arch,
            "long double",
        );
        must_reject(
            "va_arg long double",
            "typedef __builtin_va_list va_list;\n\
             void f(long double *out, int n, ...) { va_list ap; __builtin_va_start(ap, n);\n\
             *out = __builtin_va_arg(ap, long double); __builtin_va_end(ap); }\n",
            arch,
            "long double",
        );
        must_reject(
            "long double ++",
            "void f(long double *p) { (*p)++; }\n",
            arch,
            "long double",
        );
        must_reject(
            "long double %",
            "void f(long double *p, long double *q) { *p = *p % *q; }\n",
            arch,
            "long double",
        );
        must_reject(
            "long double constant arithmetic in a static initializer",
            "static double d = 1.0L / 3.0L;\ndouble f(void) { return d; }\n",
            arch,
            "long double",
        );
    }
}

/// Decimal / hexadecimal literal to binary128 conversion against bit patterns produced by
/// `gcc` 16 on AArch64 (hard-coded: runs inside the pure sandbox too).
#[test]
fn rung1_binary128_literal_conversion_is_correctly_rounded() {
    let cases: &[(&str, u128)] = &[
        ("0.0", 0),
        ("1.5", 0x3fff_8000_0000_0000_0000_0000_0000_0000),
        ("0.1", 0x3ffb_9999_9999_9999_9999_9999_9999_999a),
        ("3.141592653589793238462643383279502884", 0x4000_921f_b544_42d1_8469_898c_c517_01b8),
        ("1e4000", 0x73e6_a375_0647_fcab_18c2_1ab9_0545_0cc3),
        ("1.0e-4000", 0x0c17_387a_e70c_9e70_0b80_4973_2d11_a23d),
        ("0x1.fffffffffffffffffffffffffffp+16383", 0x7ffe_ffff_ffff_ffff_ffff_ffff_ffff_fff0),
        (
            "123456789012345678901234567890.123456789012345678901234567890",
            0x405f_8ee9_0ff6_c373_e0ee_4e3f_0ad2_1f9b,
        ),
        (".5", 0x3ffe_0000_0000_0000_0000_0000_0000_0000),
        ("5.", 0x4001_4000_0000_0000_0000_0000_0000_0000),
        ("0x.8p1", 0x3fff_0000_0000_0000_0000_0000_0000_0000),
        // Largest finite, smallest normal, epsilon.
        ("1.18973149535723176508575932662800702e+4932", 0x7ffe_ffff_ffff_ffff_ffff_ffff_ffff_ffff),
        ("3.36210314311209350626267781732175260e-4932", 0x0001_0000_0000_0000_0000_0000_0000_0000),
        ("1.92592994438723585305597794258492732e-34", 0x3f8f_0000_0000_0000_0000_0000_0000_0000),
        // Subnormals: smallest, a mid-range one, and values that round to zero.
        ("6.47517511943802511092443895822764655e-4966", 1),
        ("1e-4940", 0x0000_0000_000c_c64f_1cc4_376f_7da0_8f39),
        ("1e-4966", 0),
        ("3e-4966", 0),
        ("2.2250738585072014e-308", 0x3c01_0000_0000_0000_008c_304c_cf86_7de0),
        ("9007199254740993.0", 0x4034_0000_0000_0000_0800_0000_0000_0000),
        // Overflow saturates to +inf.
        ("1e5000", 0x7fff_0000_0000_0000_0000_0000_0000_0000),
        ("1e999999999", 0x7fff_0000_0000_0000_0000_0000_0000_0000),
        ("1e-999999999", 0),
    ];
    // Exercise literal parsing AND CirConstEval via an AArch64 static
    // initializer. Inspect all 16 target bytes, not a host float conversion.
    let bits = |expr: &str| -> Result<u128, String> {
        let src = format!("long double value = {expr};");
        let parsed = gpucc_algebra::cpu_parse_tu(src.as_bytes());
        let opts = FrontendLangOpts::c(TargetArch::AArch64, Standard::Gnu11);
        let cir = parse_tu(parsed.as_view(src.as_bytes()), opts)?;
        let mir = cir.lower(&gpucc_algebra::SequentialBackend)?.mir;
        let data = &mir
            .globals
            .iter()
            .find(|g| g.name == "value")
            .unwrap()
            .init_bytes;
        Ok(u128::from_le_bytes(data.as_slice().try_into().unwrap()))
    };
    for (lit, want) in cases {
        let got = bits(&format!("{lit}L")).unwrap_or_else(|e| panic!("`{lit}`: {e}"));
        assert_eq!(got, *want, "`{lit}L`: got {got:#034x}, want {want:#034x}");
    }
    assert!(bits("0x1.8L").is_err(), "hex float without exponent");
    assert!(bits("1.2.3L").is_err());

    // Widen binary64 and signed/unsigned 64-bit integer expressions exactly.
    for (expr, want) in [
        ("0.1", 0x3ffb_9999_9999_9999_a000_0000_0000_0000),
        ("-1e300", 0xc3e3_7e43_c880_0759_c000_0000_0000_0000),
        ("-0.0", 1u128 << 127),
        ("1e9999", 0x7fff_0000_0000_0000_0000_0000_0000_0000),
        (
            "4.9406564584124654e-324",
            0x3bcd_0000_0000_0000_0000_0000_0000_0000,
        ),
        ("-7L", 0xc001_c000_0000_0000_0000_0000_0000_0000),
        (
            "0xffffffffffffffffUL",
            0x403e_ffff_ffff_ffff_fffe_0000_0000_0000,
        ),
        (
            "(-9223372036854775807L - 1L)",
            0xc03e_0000_0000_0000_0000_0000_0000_0000,
        ),
        ("0L", 0),
    ] {
        assert_eq!(bits(expr).unwrap(), want, "widen {expr}");
    }
}

// ================================================================================================
// Layout attribute markers (emitted by gpucc-ng's GNU normalizer for `packed` / `aligned`)
// ================================================================================================

#[test]
fn rung1_layout_markers_keep_exact_layout_or_are_rejected() {
    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        // Byte-aligned members only: `packed` changes nothing that needs unaligned access.
        must_compile(
            "packed byte wrapper",
            "struct U16 { __gpucc_struct_packed__; unsigned char b[2]; };\n\
             struct Al { __gpucc_struct_aligned__(16); long a; char c; };\n\
             struct Fa { char c; __gpucc_field_aligned__(8); char d; };\n\
             int f(struct U16 *p, struct Al *q, struct Fa *r) {\n\
                 return p->b[1] + (int)sizeof(struct U16) + (int)sizeof(struct Al) + (int)sizeof(struct Fa)\n\
                      + (int)q->a + r->d;\n\
             }\n",
            arch,
        );
        // Unaligned packed scalar members compile natively on host AArch64 and x86-64,
        // while remaining rejected inside GPU device kernels.
        must_compile(
            "packed struct with misaligned int on host",
            "struct Pkt { __gpucc_struct_packed__; char a; int b; };\n\
             int f(struct Pkt *p) { return p->b + (int)sizeof(struct Pkt); }\n",
            arch,
        );
        must_reject(
            "packed struct with misaligned int in GPU kernel",
            "struct Pkt { __gpucc_struct_packed__; char a; int b; };\n\
             __global__ void k(struct Pkt *p, int *out) { *out = p->b; }\n",
            arch,
            "packed",
        );
        must_compile(
            "packed struct with bit-fields and by-value ABI on host",
            "struct Pb { __gpucc_struct_packed__; unsigned a : 3; unsigned b : 9; };\n\
             struct Pb f(struct Pb v) { v.b += v.a; return v; }\n",
            arch,
        );
        must_reject(
            "packed struct with bit-fields in GPU kernel",
            "struct Pb { __gpucc_struct_packed__; unsigned a : 3; unsigned b : 9; };\n\
             __global__ void k(struct Pb *p, int *out) { *out = (int)p->b; }\n",
            arch,
            "packed",
        );
        // Over-aligned structs now pass and return by value across LP64 host and PTX!
        must_compile(
            "over-aligned 16B struct by value",
            "struct Al { __gpucc_struct_aligned__(16); long a; };\n\
             long f(struct Al v) { return v.a + (long)sizeof(struct Al); }\n",
            arch,
        );
        must_compile(
            "over-aligned 64B struct by value and stack local",
            "struct Al64 { __gpucc_struct_aligned__(64); long a; };\n\
             struct Al64 f(struct Al64 v) { struct Al64 loc = v; loc.a += 1; return loc; }\n",
            arch,
        );
        must_reject(
            "non-power-of-two struct alignment rejected",
            "struct BadAl { __gpucc_struct_aligned__(12); long a; };\n\
             int f(struct BadAl *p) { return (int)p->a; }\n",
            arch,
            "power of two",
        );
    }
}
