// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independent Adversarial Red-Team C ABI, Variadic, Bit-Field, Incomplete-Typedef & Enum/Cast
//! Differential Audit Suite (`redteam_c_rung1_audit.rs`).
//!
//! Differentially verifies all 5 classic C ABI & frontend miscompile traps against `gcc -O2` on
//! BOTH live ARM64 hardware (`gcc -O2`) AND x86-64 under `qemu-x86_64`
//! (`x86_64-unknown-linux-gnu-gcc -O2`), skipping ONLY external process execution when
//! `GPUCC_PURE_SANDBOX=1` is set:
//! 1. TRAP 1 — Bidirectional by-value struct call arguments AND struct returns across C <-> `gcc -O2`
//!    FFI boundaries (`Float1`, `Float2`, `Float3`, `Float4`, `Double2`, `Mixed8`, `Mixed16`,
//!    `Mixed16Rev`, `HetFp16`, unnamed-bitfield aggregates, `Big24`), register-to-stack overflow
//!    saturation (`AAPCS64` HFA `NSRN = 8` vs `SysV AMD64` joint GPR+XMM all-or-nothing fallback),
//!    and narrow (`signed char`/`unsigned char`/`short`/`_Bool`) `gcc -O2` return upper-bit masking.
//! 2. TRAP 2 — Variadic callee `va_list` / `va_start` / `va_arg` / `va_copy` across 10-GPR + 10-FPR
//!    interleaved register-to-stack boundaries, `va_copy` mid-traversal, `va_list` passed to helper
//!    functions (direct, indirect via function pointer, and cross-FFI), and `va_arg` on HFA / SSE /
//!    mixed / `>16B` structs in both call directions.
//! 3. TRAP 3 — Bit-field signedness (`int bf : 3` `-4..3` vs `unsigned ubf : 3` `0..7` vs `_Bool : 1`),
//!    straddle-unit padding, zero-width `: 0` alignment, neighbor-field clobber immunity, single
//!    evaluation of side-effecting bases (`p++->bf += 3`, `++(p++->bf)`, `fn()->bf ^= 5`), and
//!    byte-for-byte `memcmp` initializer parity against `gcc -O2`.
//! 4. TRAP 4 — Forward incomplete `typedef struct Tag Alias;`, mutually recursive and self-referential
//!    structs, C11 duplicate `typedef` redeclarations, `sizeof(expr)` / `sizeof((Type){ expr })`
//!    without side-effect evaluation, and bit-field `&s.bf` / `sizeof(s.bf)` constraint rejection.
//! 5. TRAP 5 — C `enum` underlying signedness (`enum E { A = 0, B = 1 }` `unsigned int` vs
//!    `enum ENeg { X = -1, Y = 1 }` `int` vs `>32`-bit enumerators, including enum bit-fields) and
//!    multi-keyword / chained sign- vs zero-extending casts (both constant-folded and runtime).

mod common;

use std::fs;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

use crate::common::compile_to_target;
use gpucc_algebra::{ParallelCpuBackend, SequentialBackend};
use gpucc_ir::TargetArch;
use gpucc_ir::mir::MirInst;
use gpucc_preproc::{BUILTIN_RESOURCE_DIR, LangMode, PreprocConfig, PreprocTarget, Preprocessor};

const NIX_X86_64_GCC_FALLBACKS: &[&str] = &[
    "/nix/store/cmkz5gp9m4980iml79w9r7ny0bkgz2yr-x86_64-unknown-linux-gnu-gcc-wrapper-16.2.0/bin/x86_64-unknown-linux-gnu-gcc",
];
const NIX_QEMU_X86_64_FALLBACKS: &[&str] = &[
    "/nix/store/hr97iapfja70q1pfyla353zbg9wli46l-qemu-user-11.1.2/bin/qemu-x86_64",
    "/nix/store/jw0rvjfhssxd0dwhzvvgfpd6arp5p1a0-qemu-for-vm-tests-11.1.2/bin/qemu-x86_64",
    "/nix/store/dnd50y1z3ca27j5h5yzb4hdy2z1ilgl1-qemu-for-vm-tests-11.1.2/bin/qemu-x86_64",
];

#[derive(Clone)]
struct X86Runner {
    cc: PathBuf,
    qemu: Option<PathBuf>,
}

fn find_exec(env_key: &str, names: &[&str], fallbacks: &[&str]) -> Option<PathBuf> {
    if common::pure_sandbox() {
        return None;
    }
    if let Some(val) = std::env::var_os(env_key) {
        let p = PathBuf::from(val);
        if p.is_file() {
            return Some(p);
        }
    }
    for &n in names {
        if let Some(p) = common::tool_on_path(n) {
            return Some(p);
        }
    }
    for &fb in fallbacks {
        let p = PathBuf::from(fb);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn detect_x86_64_runner() -> Option<X86Runner> {
    if common::pure_sandbox() {
        return None;
    }
    static RUNNER: OnceLock<Option<X86Runner>> = OnceLock::new();
    RUNNER
        .get_or_init(|| {
            if cfg!(target_arch = "x86_64") {
                let cc = common::host_tool("gcc")?;
                return Some(X86Runner { cc, qemu: None });
            }
            let cc = find_exec(
                "GPUCC_X86_64_CC",
                &["x86_64-unknown-linux-gnu-gcc", "x86_64-linux-gnu-gcc"],
                NIX_X86_64_GCC_FALLBACKS,
            )?;
            let qemu = find_exec(
                "GPUCC_QEMU_X86_64",
                &["qemu-x86_64", "qemu-x86_64-static"],
                NIX_QEMU_X86_64_FALLBACKS,
            )?;

            let dir = common::scratch_dir("redteam_c_rung1_x86_probe");
            let probe_c = dir.join("probe.c");
            let probe_exe = dir.join("probe");
            fs::write(&probe_c, "int main(void) { return 0; }\n").ok()?;
            let ok_build = Command::new(&cc)
                .arg("-O2")
                .arg(&probe_c)
                .arg("-o")
                .arg(&probe_exe)
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
            let ok_run = ok_build
                && Command::new(&qemu)
                    .arg(&probe_exe)
                    .output()
                    .map(|o| o.status.success())
                    .unwrap_or(false);
            let _ = fs::remove_dir_all(&dir);
            ok_run.then_some(X86Runner {
                cc,
                qemu: Some(qemu),
            })
        })
        .clone()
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

fn assert_same_output(what: &str, reference: &str, ours: &str) {
    if reference == ours {
        return;
    }
    let first_diff = reference
        .lines()
        .zip(ours.lines())
        .enumerate()
        .find(|(_, (r, o))| r != o)
        .map(|(n, (r, o))| format!("line {}:\n  gcc -O2 : {r}\n  gpucc-ir: {o}", n + 1))
        .unwrap_or_else(|| {
            format!(
                "line counts differ: gcc -O2 {} vs gpucc-ir {}\n--- gcc -O2 ---\n{reference}\n--- gpucc-ir ---\n{ours}",
                reference.lines().count(),
                ours.lines().count()
            )
        });
    panic!("{what}: gpucc-ir output differs from `gcc -O2` reference at {first_diff}");
}

/// Compile `unit_c` with `gpucc-ir` for BOTH `AArch64` and `X86_64` (verifying `MirInst` == 16 B
/// and ELF machine headers even inside the pure sandbox), then outside the pure sandbox compile
/// BOTH `unit_c` (reference) and `driver_c` (FFI peer) with **`gcc -O2`**, link each pair, execute
/// on live ARM64 and `qemu-x86_64`, and assert byte-for-byte stdout equality + `expect` lines!
fn differential_vs_gcc_o2(name: &str, unit_c: &str, driver_c: &str, expect: &[&str]) {
    assert_eq!(size_of::<MirInst>(), 16, "MirInst must remain 16 bytes");
    let backend = ParallelCpuBackend::with_threads(4);

    let arm_o = compile_to_target(&[("unit.c", unit_c)], TargetArch::AArch64, &backend)
        .unwrap_or_else(|e| panic!("{name}: gpucc-ir AArch64 compile failed: {e}"));
    let arm_elf = common::parse_elf64(&arm_o);
    assert_eq!(arm_elf.e_type, common::ET_REL);
    assert_eq!(arm_elf.e_machine, common::EM_AARCH64);

    let x86_o = compile_to_target(&[("unit.c", unit_c)], TargetArch::X86_64, &backend)
        .unwrap_or_else(|e| panic!("{name}: gpucc-ir X86_64 compile failed: {e}"));
    let x86_elf = common::parse_elf64(&x86_o);
    assert_eq!(x86_elf.e_type, common::ET_REL);
    assert_eq!(x86_elf.e_machine, common::EM_X86_64);

    // Sequential backend determinism check:
    let seq_arm = compile_to_target(&[("unit.c", unit_c)], TargetArch::AArch64, &SequentialBackend)
        .expect("sequential AArch64 compile");
    let seq_x86 = compile_to_target(&[("unit.c", unit_c)], TargetArch::X86_64, &SequentialBackend)
        .expect("sequential X86_64 compile");
    assert_eq!(arm_o, seq_arm, "{name}: parallel vs sequential AArch64 ELF mismatch");
    assert_eq!(x86_o, seq_x86, "{name}: parallel vs sequential X86_64 ELF mismatch");

    if common::pure_sandbox() {
        common::skip_note(name, "GPUCC_PURE_SANDBOX=1: skipping live gcc -O2 / qemu execution");
        return;
    }

    let dir = common::scratch_dir(&format!("rt_c_rung1_{name}"));
    let unit_path = dir.join("unit.c");
    let drv_path = dir.join("drv.c");
    fs::write(&unit_path, unit_c).unwrap();
    fs::write(&drv_path, driver_c).unwrap();

    let run_arch = |tag: &str, cc: &Path, qemu: Option<&Path>, gp_bytes: &[u8]| {
        let what = format!("{name} [{tag}]");
        let gp_obj = dir.join(format!("unit.{tag}.gp.o"));
        let ref_obj = dir.join(format!("unit.{tag}.ref.o"));
        let drv_obj = dir.join(format!("drv.{tag}.o"));
        fs::write(&gp_obj, gp_bytes).unwrap();

        run_checked(
            Command::new(cc)
                .args(["-O2", "-fno-strict-aliasing", "-w", "-c"])
                .arg(&unit_path)
                .arg("-o")
                .arg(&ref_obj),
            &format!("{what}: gcc -O2 reference unit compile"),
        );
        run_checked(
            Command::new(cc)
                .args(["-O2", "-fno-strict-aliasing", "-w", "-c"])
                .arg(&drv_path)
                .arg("-o")
                .arg(&drv_obj),
            &format!("{what}: gcc -O2 FFI driver compile"),
        );

        let ref_exe = dir.join(format!("run_{tag}_ref"));
        let gp_exe = dir.join(format!("run_{tag}_gp"));
        run_checked(
            Command::new(cc)
                .arg(&drv_obj)
                .arg(&ref_obj)
                .arg("-o")
                .arg(&ref_exe)
                .arg("-lm"),
            &format!("{what}: link reference"),
        );
        run_checked(
            Command::new(cc)
                .arg(&drv_obj)
                .arg(&gp_obj)
                .arg("-o")
                .arg(&gp_exe)
                .arg("-lm"),
            &format!("{what}: link gpucc-ir"),
        );

        let exec = |exe: &Path, label: &str| -> String {
            let mut cmd = match qemu {
                Some(q) => {
                    let mut c = Command::new(q);
                    c.arg(exe);
                    c
                }
                None => Command::new(exe),
            };
            String::from_utf8_lossy(&run_checked(&mut cmd, &format!("{what}: {label}")).stdout)
                .into_owned()
        };

        let ref_out = exec(&ref_exe, "gcc -O2 reference");
        let gp_out = exec(&gp_exe, "gpucc-ir vs gcc -O2");
        assert!(!ref_out.is_empty(), "{what}: empty stdout");
        assert_same_output(&what, &ref_out, &gp_out);
        for line in expect {
            assert!(
                gp_out.lines().any(|l| l == *line),
                "{what}: expected line `{line}` missing from stdout:\n{gp_out}"
            );
        }
    };

    if let Some(gcc) = common::native_aarch64_gcc() {
        run_arch("aarch64", &gcc, None, &arm_o);
    } else {
        common::skip_note(name, "no native AArch64 `gcc` found");
    }

    if let Some(x86) = detect_x86_64_runner() {
        run_arch("x86_64", &x86.cc, x86.qemu.as_deref(), &x86_o);
    } else {
        common::skip_note(name, "no x86_64 gcc + qemu-x86_64 found");
    }

    let _ = fs::remove_dir_all(&dir);
}

fn preprocess_hermetic_c11(target: PreprocTarget, src: &str) -> String {
    let cfg = PreprocConfig::new(target, LangMode::C11)
        .with_nostdinc(true)
        .add_isystem(BUILTIN_RESOURCE_DIR);
    let pp = Preprocessor::with_new_cache(cfg);
    pp.preprocess_str(src, Path::new("unit.c"))
        .expect("hermetic C11 preprocess")
        .text
}

fn must_reject(what: &str, src: &str, arch: TargetArch) {
    let backend = ParallelCpuBackend::with_threads(2);
    if compile_to_target(&[("bad.c", src)], arch, &backend).is_ok() {
        panic!("{what} ({arch:?}): MUST be rejected, got Ok");
    }
}

// ============================================================================
// TRAP 1: By-Value Struct Call Arguments, Struct Returns, Register-Overflow
//         Boundaries & Narrow Return Masking Across C <-> `gcc -O2` FFI
// ============================================================================

const TRAP1_SHARED_TYPES: &str = r#"
struct Float1     { float a; };
struct Float2     { float a, b; };
struct Float3     { float a, b, c; };
struct Float4     { float a, b, c, d; };
struct ArrF2      { float v[2]; };
struct NestedF3   { struct Float2 xy; float z; };
struct Double2    { double a, b; };
struct Mixed8     { int a; float b; };
struct Mixed16    { long a; double b; };
struct Mixed16Rev { double a; long b; };
struct HetFp16    { float a; double b; };
union  UAnonBf    { float a; int : 17; };
struct SAnonBf12  { float a; int : 16; float b; };
struct Big24      { long a, b, c; };
"#;

#[test]
fn trap1_bidirectional_struct_args_returns_and_overflow_vs_gcc_o2() {
    let unit_c = format!(
        r#"{TRAP1_SHARED_TYPES}
int printf(const char *, ...);

/* --- GCC-compiled FFI peers (`drv.c` compiled with `gcc -O2`) --- */
double gcc_consume_f1(int tag, struct Float1 s, float tail);
double gcc_consume_f2(struct Float2 p, struct Float2 q, int k);
double gcc_consume_f3_f4(struct Float3 a, struct Float4 b, double tail);
double gcc_consume_nested_arr(struct ArrF2 ar, struct NestedF3 nf, int tag);
double gcc_consume_d2(int a, struct Double2 d, struct Double2 e, long z);
double gcc_consume_m8(double pre, struct Mixed8 m, int post);
double gcc_consume_m16(int tag, struct Mixed16 m, struct Mixed16Rev r, double end);
double gcc_consume_het16(struct HetFp16 h, int k, double d);
double gcc_consume_anonbf(union UAnonBf u, struct SAnonBf12 s, int tag);
long   gcc_consume_big24_mutate(int pre, struct Big24 b, long post, double fp);

/* Simultaneous `sret` (`> 16B` return: `x8` on AAPCS64 vs `%rdi` GPR #0 on SysV!) + 5 GPRs +
 * by-value `Mixed16` (spills on SysV because `%rdi` was consumed by `sret` leaving only 5 GPRs,
 * whereas on AAPCS64 `sret` is in `x8` so 5 GPRs + 2 GPRs = 7 GPRs fits in `x0..x6`!) + `Float2` + `Big24`! */
struct Big24 gcc_sret_plus_struct_args(long a0, long a1, long a2, long a3, long a4,
                                       struct Mixed16 m, struct Float2 f2, struct Big24 in_big);

/* Register-exhaustion boundary peers in `gcc -O2`: */
double gcc_overflow_hfa(float f0, float f1, float f2, float f3, float f4, float f5, float f6,
                        struct Float2 p, struct Double2 d, float tail_f, int tail_i);
double gcc_overflow_gpr_mixed16(long a0, long a1, long a2, long a3, long a4, long a5,
                                struct Mixed16 m, double after_fp, long after_int);
double gcc_overflow_fpr_mixed16(double d0, double d1, double d2, double d3,
                                double d4, double d5, double d6, double d7,
                                struct Mixed16 m, long after_int, double after_fp);

struct Float1     gcc_make_f1(float x);
struct Float2     gcc_make_f2(float x, float y);
struct Float3     gcc_make_f3(float x, float y, float z);
struct Float4     gcc_make_f4(float a, float b, float c, float d);
struct ArrF2      gcc_make_arrf2(float x, float y);
struct NestedF3   gcc_make_nestedf3(float x, float y, float z);
struct Double2    gcc_make_d2(double x, double y);
struct Mixed8     gcc_make_m8(int a, float b);
struct Mixed16    gcc_make_m16(long a, double b);
struct Mixed16Rev gcc_make_m16r(double a, long b);
struct HetFp16    gcc_make_het16(float a, double b);
struct SAnonBf12  gcc_make_sab12(float a, float b);
struct Big24      gcc_make_big24(long a, long b, long c);

/* Narrow return `gcc -O2` functions leaving arbitrary upper bits in `%eax` / `w0`: */
signed char    gcc_narrow_schar(int raw);
unsigned char  gcc_narrow_uchar(int raw);
short          gcc_narrow_short(int raw);
unsigned short gcc_narrow_ushort(int raw);
_Bool          gcc_narrow_bool(int raw);

/* --- Our C callees called by `gcc -O2` (`drv.c`) --- */
double gp_consume_f1(int tag, struct Float1 s, float tail) {{
    return (double)tag * 10.0 + (double)s.a * 4.0 + (double)tail;
}}
double gp_consume_f2(struct Float2 p, struct Float2 q, int k) {{
    return ((double)p.a * 2.0 + (double)p.b * 3.0) + ((double)q.a * 5.0 + (double)q.b * 7.0) + (double)k;
}}
double gp_consume_f3_f4(struct Float3 a, struct Float4 b, double tail) {{
    return (double)(a.a + a.b * 2.0f + a.c * 3.0f)
         + (double)(b.a * 4.0f + b.b * 5.0f + b.c * 6.0f + b.d * 7.0f) + tail;
}}
double gp_consume_nested_arr(struct ArrF2 ar, struct NestedF3 nf, int tag) {{
    return (double)(ar.v[0] * 2.0f + ar.v[1] * 3.0f)
         + (double)(nf.xy.a * 5.0f + nf.xy.b * 7.0f + nf.z * 11.0f) + (double)tag;
}}
double gp_consume_d2(int a, struct Double2 d, struct Double2 e, long z) {{
    return (double)a + d.a * 2.0 + d.b * 3.0 + e.a * 5.0 + e.b * 7.0 + (double)z;
}}
double gp_consume_m8(double pre, struct Mixed8 m, int post) {{
    return pre * 2.0 + (double)m.a * 3.0 + (double)m.b * 4.0 + (double)post;
}}
double gp_consume_m16(int tag, struct Mixed16 m, struct Mixed16Rev r, double end) {{
    return (double)tag + (double)m.a * 2.0 + m.b * 3.0 + r.a * 5.0 + (double)r.b * 7.0 + end * 11.0;
}}
double gp_consume_het16(struct HetFp16 h, int k, double d) {{
    return (double)h.a * 3.0 + h.b * 5.0 + (double)k * 7.0 + d;
}}
double gp_consume_anonbf(union UAnonBf u, struct SAnonBf12 s, int tag) {{
    return (double)u.a * 2.0 + (double)s.a * 3.0 + (double)s.b * 5.0 + (double)tag;
}}
long gp_consume_big24_mutate(int pre, struct Big24 b, long post, double fp) {{
    long orig = (long)pre + b.a * 2 + b.b * 3 + b.c * 5 + post * 7 + (long)(fp * 10.0);
    /* Mutate our by-value parameter copy to prove caller's `Big24` is never aliased! */
    b.a = -999999;
    b.b = -888888;
    b.c = -777777;
    return orig + (b.a == -999999 ? 1 : 0);
}}
struct Big24 gp_sret_plus_struct_args(long a0, long a1, long a2, long a3, long a4,
                                      struct Mixed16 m, struct Float2 f2, struct Big24 in_big) {{
    struct Big24 out;
    out.a = a0 + a1 * 2 + a2 * 3 + a3 * 4 + a4 * 5 + m.a;
    out.b = in_big.a + in_big.b * 2 + (long)(m.b * 4.0);
    out.c = in_big.c + (long)(f2.a * 8.0f - f2.b * 4.0f);
    return out;
}}

double gp_overflow_hfa(float f0, float f1, float f2, float f3, float f4, float f5, float f6,
                       struct Float2 p, struct Double2 d, float tail_f, int tail_i) {{
    return (double)(f0 + f1 * 2.0f + f2 * 3.0f + f3 * 4.0f + f4 * 5.0f + f5 * 6.0f + f6 * 7.0f)
         + (double)(p.a * 11.0f + p.b * 13.0f)
         + (d.a * 17.0 + d.b * 19.0)
         + (double)tail_f * 23.0 + (double)tail_i * 29.0;
}}
double gp_overflow_gpr_mixed16(long a0, long a1, long a2, long a3, long a4, long a5,
                               struct Mixed16 m, double after_fp, long after_int) {{
    return (double)(a0 + a1 * 2 + a2 * 3 + a3 * 4 + a4 * 5 + a5 * 6)
         + (double)m.a * 7.0 + m.b * 11.0 + after_fp * 13.0 + (double)after_int * 17.0;
}}
double gp_overflow_fpr_mixed16(double d0, double d1, double d2, double d3,
                               double d4, double d5, double d6, double d7,
                               struct Mixed16 m, long after_int, double after_fp) {{
    return (d0 + d1 * 2.0 + d2 * 3.0 + d3 * 4.0 + d4 * 5.0 + d5 * 6.0 + d6 * 7.0 + d7 * 8.0)
         + (double)m.a * 11.0 + m.b * 13.0 + (double)after_int * 17.0 + after_fp * 19.0;
}}

struct Float1     gp_make_f1(float x) {{ struct Float1 s = {{ x }}; return s; }}
struct Float2     gp_make_f2(float x, float y) {{ struct Float2 s = {{ x, y }}; return s; }}
struct Float3     gp_make_f3(float x, float y, float z) {{ struct Float3 s = {{ x, y, z }}; return s; }}
struct Float4     gp_make_f4(float a, float b, float c, float d) {{ struct Float4 s = {{ a, b, c, d }}; return s; }}
struct ArrF2      gp_make_arrf2(float x, float y) {{ struct ArrF2 s = {{ {{ x, y }} }}; return s; }}
struct NestedF3   gp_make_nestedf3(float x, float y, float z) {{ struct NestedF3 s = {{ {{ x, y }}, z }}; return s; }}
struct Double2    gp_make_d2(double x, double y) {{ struct Double2 s = {{ x, y }}; return s; }}
struct Mixed8     gp_make_m8(int a, float b) {{ struct Mixed8 s = {{ a, b }}; return s; }}
struct Mixed16    gp_make_m16(long a, double b) {{ struct Mixed16 s = {{ a, b }}; return s; }}
struct Mixed16Rev gp_make_m16r(double a, long b) {{ struct Mixed16Rev s = {{ a, b }}; return s; }}
struct HetFp16    gp_make_het16(float a, double b) {{ struct HetFp16 s = {{ a, b }}; return s; }}
struct SAnonBf12  gp_make_sab12(float a, float b) {{ struct SAnonBf12 s; s.a = a; s.b = b; return s; }}
struct Big24      gp_make_big24(long a, long b, long c) {{ struct Big24 s = {{ a, b, c }}; return s; }}

int unit_run_calls_into_gcc(void) {{
    struct Float1 f1 = gcc_make_f1(1.25f);
    struct Float2 p = gcc_make_f2(2.5f, -1.5f);
    struct Float2 q = {{ 4.0f, 0.5f }};
    struct Float3 f3 = gcc_make_f3(1.0f, 2.0f, 3.5f);
    struct Float4 f4 = gcc_make_f4(-1.0f, 0.5f, 2.0f, 4.0f);
    struct ArrF2 ar2 = gcc_make_arrf2(1.5f, -2.5f);
    struct NestedF3 nf3 = gcc_make_nestedf3(0.5f, 1.25f, -3.0f);
    struct Double2 d1 = gcc_make_d2(3.25, -2.5);
    struct Double2 d2 = {{ 1.125, 4.5 }};
    struct Mixed8 m8 = gcc_make_m8(-17, 3.75f);
    struct Mixed16 m16 = gcc_make_m16(100000000000L, 2.5);
    struct Mixed16Rev m16r = gcc_make_m16r(-6.25, -30000000000L);
    struct HetFp16 het = gcc_make_het16(2.25f, -4.5);
    union UAnonBf uab;
    uab.a = 3.5f;
    struct SAnonBf12 sab = gcc_make_sab12(1.5f, -2.25f);
    struct Big24 big = gcc_make_big24(101, 202, 303);

    /* Also call through an indirect function pointer taking HFA + Mixed16 by value! */
    double (*fp_m16)(int, struct Mixed16, struct Mixed16Rev, double) = gcc_consume_m16;
    double (*fp_f2)(struct Float2, struct Float2, int) = gcc_consume_f2;

    printf("U2G_basic %.3f %.3f %.3f %.3f %.3f\n",
           gcc_consume_f1(3, f1, 0.5f),
           fp_f2(p, q, -9),
           gcc_consume_f3_f4(f3, f4, 0.25),
           gcc_consume_d2(7, d1, d2, -100L),
           gcc_consume_nested_arr(ar2, nf3, 4));
    printf("U2G_mixed %.3f %.1f %.3f %.3f\n",
           gcc_consume_m8(1.5, m8, 12),
           fp_m16(5, m16, m16r, 1.25),
           gcc_consume_het16(het, 4, 0.75),
           gcc_consume_anonbf(uab, sab, 9));

    long bres = gcc_consume_big24_mutate(8, big, -50L, 2.5);
    struct Big24 sret_b = gcc_sret_plus_struct_args(1, 2, 3, 4, 5, m16, p, big);
    printf("U2G_big %ld %ld %ld %ld | %ld %ld %ld\n",
           bres, big.a, big.b, big.c, sret_b.a, sret_b.b, sret_b.c);

    printf("U2G_ovf %.3f %.1f %.1f\n",
           gcc_overflow_hfa(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, p, d1, 1.5f, 42),
           gcc_overflow_gpr_mixed16(10, 20, 30, 40, 50, 60, m16, 2.25, -77L),
           gcc_overflow_fpr_mixed16(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, m16, -99L, 3.5));

    /* Narrow return upper-bits garbage check against `gcc -O2`: */
    int nb0 = gcc_narrow_schar(0x12345600) ? 100 : 0;
    int nb1 = (int)gcc_narrow_schar(0x123456FE); /* -2 */
    int nb2 = (int)gcc_narrow_uchar(0x7FFF00FE); /* 254 */
    int nb3 = gcc_narrow_short(0x55AA0000) ? 100 : 0;
    int nb4 = (int)gcc_narrow_short(0x55AAFFFD); /* -3 */
    int nb5 = (int)gcc_narrow_ushort(0x7777FFFD); /* 65533 */
    int nb6 = gcc_narrow_bool(0x12340000) ? 1 : 0;
    int nb7 = !gcc_narrow_bool(0) ? 1 : 0;
    printf("U2G_narrow %d %d %d %d %d %d %d %d\n", nb0, nb1, nb2, nb3, nb4, nb5, nb6, nb7);
    return 0;
}}
"#
    );

    let driver_c = format!(
        r#"#include <stdio.h>
{TRAP1_SHARED_TYPES}

/* Prototypes of functions defined in `unit.c` */
double gp_consume_f1(int tag, struct Float1 s, float tail);
double gp_consume_f2(struct Float2 p, struct Float2 q, int k);
double gp_consume_f3_f4(struct Float3 a, struct Float4 b, double tail);
double gp_consume_nested_arr(struct ArrF2 ar, struct NestedF3 nf, int tag);
double gp_consume_d2(int a, struct Double2 d, struct Double2 e, long z);
double gp_consume_m8(double pre, struct Mixed8 m, int post);
double gp_consume_m16(int tag, struct Mixed16 m, struct Mixed16Rev r, double end);
double gp_consume_het16(struct HetFp16 h, int k, double d);
double gp_consume_anonbf(union UAnonBf u, struct SAnonBf12 s, int tag);
long   gp_consume_big24_mutate(int pre, struct Big24 b, long post, double fp);
struct Big24 gp_sret_plus_struct_args(long a0, long a1, long a2, long a3, long a4,
                                      struct Mixed16 m, struct Float2 f2, struct Big24 in_big);
double gp_overflow_hfa(float f0, float f1, float f2, float f3, float f4, float f5, float f6,
                       struct Float2 p, struct Double2 d, float tail_f, int tail_i);
double gp_overflow_gpr_mixed16(long a0, long a1, long a2, long a3, long a4, long a5,
                               struct Mixed16 m, double after_fp, long after_int);
double gp_overflow_fpr_mixed16(double d0, double d1, double d2, double d3,
                               double d4, double d5, double d6, double d7,
                               struct Mixed16 m, long after_int, double after_fp);
struct Float1     gp_make_f1(float x);
struct Float2     gp_make_f2(float x, float y);
struct Float3     gp_make_f3(float x, float y, float z);
struct Float4     gp_make_f4(float a, float b, float c, float d);
struct ArrF2      gp_make_arrf2(float x, float y);
struct NestedF3   gp_make_nestedf3(float x, float y, float z);
struct Double2    gp_make_d2(double x, double y);
struct Mixed8     gp_make_m8(int a, float b);
struct Mixed16    gp_make_m16(long a, double b);
struct Mixed16Rev gp_make_m16r(double a, long b);
struct HetFp16    gp_make_het16(float a, double b);
struct SAnonBf12  gp_make_sab12(float a, float b);
struct Big24      gp_make_big24(long a, long b, long c);
int unit_run_calls_into_gcc(void);

/* `gcc -O2` implementations called by `unit.c` */
double gcc_consume_f1(int tag, struct Float1 s, float tail) {{
    return (double)tag * 10.0 + (double)s.a * 4.0 + (double)tail;
}}
double gcc_consume_f2(struct Float2 p, struct Float2 q, int k) {{
    return ((double)p.a * 2.0 + (double)p.b * 3.0) + ((double)q.a * 5.0 + (double)q.b * 7.0) + (double)k;
}}
double gcc_consume_f3_f4(struct Float3 a, struct Float4 b, double tail) {{
    return (double)(a.a + a.b * 2.0f + a.c * 3.0f)
         + (double)(b.a * 4.0f + b.b * 5.0f + b.c * 6.0f + b.d * 7.0f) + tail;
}}
double gcc_consume_nested_arr(struct ArrF2 ar, struct NestedF3 nf, int tag) {{
    return (double)(ar.v[0] * 2.0f + ar.v[1] * 3.0f)
         + (double)(nf.xy.a * 5.0f + nf.xy.b * 7.0f + nf.z * 11.0f) + (double)tag;
}}
double gcc_consume_d2(int a, struct Double2 d, struct Double2 e, long z) {{
    return (double)a + d.a * 2.0 + d.b * 3.0 + e.a * 5.0 + e.b * 7.0 + (double)z;
}}
double gcc_consume_m8(double pre, struct Mixed8 m, int post) {{
    return pre * 2.0 + (double)m.a * 3.0 + (double)m.b * 4.0 + (double)post;
}}
double gcc_consume_m16(int tag, struct Mixed16 m, struct Mixed16Rev r, double end) {{
    return (double)tag + (double)m.a * 2.0 + m.b * 3.0 + r.a * 5.0 + (double)r.b * 7.0 + end * 11.0;
}}
double gcc_consume_het16(struct HetFp16 h, int k, double d) {{
    return (double)h.a * 3.0 + h.b * 5.0 + (double)k * 7.0 + d;
}}
double gcc_consume_anonbf(union UAnonBf u, struct SAnonBf12 s, int tag) {{
    return (double)u.a * 2.0 + (double)s.a * 3.0 + (double)s.b * 5.0 + (double)tag;
}}
long gcc_consume_big24_mutate(int pre, struct Big24 b, long post, double fp) {{
    long orig = (long)pre + b.a * 2 + b.b * 3 + b.c * 5 + post * 7 + (long)(fp * 10.0);
    b.a = -111111;
    b.b = -222222;
    b.c = -333333;
    return orig + (b.a == -111111 ? 1 : 0);
}}
struct Big24 gcc_sret_plus_struct_args(long a0, long a1, long a2, long a3, long a4,
                                       struct Mixed16 m, struct Float2 f2, struct Big24 in_big) {{
    struct Big24 out;
    out.a = a0 + a1 * 2 + a2 * 3 + a3 * 4 + a4 * 5 + m.a;
    out.b = in_big.a + in_big.b * 2 + (long)(m.b * 4.0);
    out.c = in_big.c + (long)(f2.a * 8.0f - f2.b * 4.0f);
    return out;
}}
double gcc_overflow_hfa(float f0, float f1, float f2, float f3, float f4, float f5, float f6,
                        struct Float2 p, struct Double2 d, float tail_f, int tail_i) {{
    return (double)(f0 + f1 * 2.0f + f2 * 3.0f + f3 * 4.0f + f4 * 5.0f + f5 * 6.0f + f6 * 7.0f)
         + (double)(p.a * 11.0f + p.b * 13.0f)
         + (d.a * 17.0 + d.b * 19.0)
         + (double)tail_f * 23.0 + (double)tail_i * 29.0;
}}
double gcc_overflow_gpr_mixed16(long a0, long a1, long a2, long a3, long a4, long a5,
                                struct Mixed16 m, double after_fp, long after_int) {{
    return (double)(a0 + a1 * 2 + a2 * 3 + a3 * 4 + a4 * 5 + a5 * 6)
         + (double)m.a * 7.0 + m.b * 11.0 + after_fp * 13.0 + (double)after_int * 17.0;
}}
double gcc_overflow_fpr_mixed16(double d0, double d1, double d2, double d3,
                                double d4, double d5, double d6, double d7,
                                struct Mixed16 m, long after_int, double after_fp) {{
    return (d0 + d1 * 2.0 + d2 * 3.0 + d3 * 4.0 + d4 * 5.0 + d5 * 6.0 + d6 * 7.0 + d7 * 8.0)
         + (double)m.a * 11.0 + m.b * 13.0 + (double)after_int * 17.0 + after_fp * 19.0;
}}
struct Float1     gcc_make_f1(float x) {{ return (struct Float1){{ x }}; }}
struct Float2     gcc_make_f2(float x, float y) {{ return (struct Float2){{ x, y }}; }}
struct Float3     gcc_make_f3(float x, float y, float z) {{ return (struct Float3){{ x, y, z }}; }}
struct Float4     gcc_make_f4(float a, float b, float c, float d) {{ return (struct Float4){{ a, b, c, d }}; }}
struct ArrF2      gcc_make_arrf2(float x, float y) {{ return (struct ArrF2){{ {{ x, y }} }}; }}
struct NestedF3   gcc_make_nestedf3(float x, float y, float z) {{ return (struct NestedF3){{ {{ x, y }}, z }}; }}
struct Double2    gcc_make_d2(double x, double y) {{ return (struct Double2){{ x, y }}; }}
struct Mixed8     gcc_make_m8(int a, float b) {{ return (struct Mixed8){{ a, b }}; }}
struct Mixed16    gcc_make_m16(long a, double b) {{ return (struct Mixed16){{ a, b }}; }}
struct Mixed16Rev gcc_make_m16r(double a, long b) {{ return (struct Mixed16Rev){{ a, b }}; }}
struct HetFp16    gcc_make_het16(float a, double b) {{ return (struct HetFp16){{ a, b }}; }}
struct SAnonBf12  gcc_make_sab12(float a, float b) {{ return (struct SAnonBf12){{ .a = a, .b = b }}; }}
struct Big24      gcc_make_big24(long a, long b, long c) {{ return (struct Big24){{ a, b, c }}; }}

signed char    gcc_narrow_schar(int raw)  {{ return (signed char)raw; }}
unsigned char  gcc_narrow_uchar(int raw)  {{ return (unsigned char)raw; }}
short          gcc_narrow_short(int raw)  {{ return (short)raw; }}
unsigned short gcc_narrow_ushort(int raw) {{ return (unsigned short)raw; }}
_Bool          gcc_narrow_bool(int raw)   {{ return (_Bool)(raw & 0xFF); }}

int main(void) {{
    unit_run_calls_into_gcc();

    /* Now reverse direction: `gcc -O2` calling `gpucc-ir` with by-value struct args & returns! */
    struct Float1 f1 = gp_make_f1(-2.5f);
    struct Float2 p = gp_make_f2(3.5f, 1.25f);
    struct Float2 q = {{ -1.0f, 2.0f }};
    struct Float3 f3 = gp_make_f3(0.5f, -1.5f, 2.5f);
    struct Float4 f4 = gp_make_f4(1.0f, 2.0f, 3.0f, 4.0f);
    struct ArrF2 ar2 = gp_make_arrf2(-1.25f, 3.5f);
    struct NestedF3 nf3 = gp_make_nestedf3(2.0f, -0.5f, 1.5f);
    struct Double2 d1 = gp_make_d2(-1.5, 4.25);
    struct Double2 d2 = {{ 2.0, -0.5 }};
    struct Mixed8 m8 = gp_make_m8(23, -1.5f);
    struct Mixed16 m16 = gp_make_m16(-50000000000L, 7.5);
    struct Mixed16Rev m16r = gp_make_m16r(3.25, 40000000000L);
    struct HetFp16 het = gp_make_het16(-1.25f, 6.5);
    union UAnonBf uab = {{ .a = -4.5f }};
    struct SAnonBf12 sab = gp_make_sab12(2.5f, 1.75f);
    struct Big24 big = gp_make_big24(11, 22, 33);

    printf("G2U_basic %.3f %.3f %.3f %.3f %.3f\n",
           gp_consume_f1(-2, f1, 1.5f),
           gp_consume_f2(p, q, 14),
           gp_consume_f3_f4(f3, f4, -3.0),
           gp_consume_d2(10, d1, d2, 55L),
           gp_consume_nested_arr(ar2, nf3, -6));
    printf("G2U_mixed %.3f %.1f %.3f %.3f\n",
           gp_consume_m8(-2.5, m8, 9),
           gp_consume_m16(-3, m16, m16r, 2.0),
           gp_consume_het16(het, -5, 1.25),
           gp_consume_anonbf(uab, sab, 6));
    long bres = gp_consume_big24_mutate(4, big, 10L, 1.5);
    struct Big24 sret_b = gp_sret_plus_struct_args(2, 3, 4, 5, 6, m16, p, big);
    printf("G2U_big %ld %ld %ld %ld | %ld %ld %ld\n",
           bres, big.a, big.b, big.c, sret_b.a, sret_b.b, sret_b.c);
    printf("G2U_ovf %.3f %.1f %.1f\n",
           gp_overflow_hfa(0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, p, d1, -2.0f, 19),
           gp_overflow_gpr_mixed16(1, 2, 3, 4, 5, 6, m16, -3.5, 88L),
           gp_overflow_fpr_mixed16(0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, m16, 77L, -4.5));
    return 0;
}}
"#
    );

    differential_vs_gcc_o2(
        "trap1_struct_abi",
        &unit_c,
        &driver_c,
        &[
            "U2G_narrow 0 -2 254 0 -3 65533 0 1",
            "U2G_big 2007 101 202 303 | 100000000055 515 329",
            "G2U_big 343 11 22 33 | -49999999930 85 56",
        ],
    );

    // A one-Q wrapper uses one SIMD register on both ABIs (SSE + SSEUP on SysV).
    let wrap = "typedef float v4sf __attribute__((vector_size(16))); struct WrapVec { v4sf v; };";
    differential_vs_gcc_o2(
        "trap1_wrap_vec",
        &format!(r#"{wrap}
            float f(struct WrapVec w) {{ return w.v[0]; }}
            struct WrapVec add(struct WrapVec a, struct WrapVec b) {{ a.v = a.v + b.v; return a; }}
        "#),
        &format!(r#"{wrap}
            int printf(const char *, ...);
            float f(struct WrapVec);
            struct WrapVec add(struct WrapVec, struct WrapVec);
            int main(void) {{
                struct WrapVec a = {{ {{1, 2, 3, 4}} }}, b = {{ {{-5, 6, -7, 8}} }};
                struct WrapVec s = add(a, b);
                printf("wrap %.1f %.1f %.1f %.1f\n", f(s), s.v[1], s.v[2], s.v[3]);
                return 0;
            }}
        "#),
        &["wrap -4.0 8.0 -4.0 12.0"],
    );

    // Non-homogeneous vector records and over-aligned non-HVA va_arg remain unsupported.
    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        must_reject(
            "mixed scalar and SIMD vector struct by value",
            "typedef float v4sf __attribute__((vector_size(16)));\n\
             struct MixedVec { int tag; v4sf v; };\n\
             float f(struct MixedVec w) { return w.v[0]; }\n",
            arch,
        );
        must_reject(
            "over-aligned struct in `__builtin_va_arg`",
            "struct __attribute__((aligned(16))) Over16 { long a, b; };\n\
             long f(int n, ...) {\n\
                 __builtin_va_list ap;\n\
                 __builtin_va_start(ap, n);\n\
                 struct Over16 s = __builtin_va_arg(ap, struct Over16);\n\
                 __builtin_va_end(ap);\n\
                 return s.a + s.b;\n\
             }\n",
            arch,
        );
    }
}

// ============================================================================
// TRAP 2: Variadic `va_list` / `va_start` / `va_arg` / `va_copy` Register-to-Stack
//         Overflow (10 Ints Interleaved with 10 Doubles), Helper `va_list`
//         Decay/Copy, Function-Pointer `va_list`, & `va_arg` Structs vs `gcc -O2`
// ============================================================================

#[test]
fn trap2_variadic_interleaved_overflow_va_copy_and_struct_va_arg_vs_gcc_o2() {
    let raw_unit_c = format!(
        r#"#include <stdarg.h>
{TRAP1_SHARED_TYPES}
int printf(const char *, ...);

/* Cross-FFI variadic & `va_list`-consuming peers in `gcc -O2` (`drv.c`): */
double gcc_sum_interleaved_10x10(int tag, ...);
double gcc_vconsume_pairs(int pairs, va_list ap);
double gcc_va_structs(struct Float2 seed, ...);

/* Helper receiving `va_list` by parameter (`__va_list_tag *` on SysV, 32B `struct __va_list` on AAPCS64): */
double gp_vconsume_pairs(int pairs, va_list ap) {{
    double acc = 0.0;
    for (int i = 0; i < pairs; i++) {{
        long iv = va_arg(ap, long);
        double dv = va_arg(ap, double);
        acc = acc * 1.25 + (double)iv + dv * 2.0;
    }}
    return acc;
}}

/* 10 `long`s (crossing 6-GPR SysV & 8-GPR AAPCS64!) INTERLEAVED with 10 `double`s
 * (crossing 8-FPR `d0..d7` / `%xmm0..%xmm7`!), with `va_copy` mid-way after 5 pairs,
 * plus passing `va_list` through BOTH a direct call, a cross-FFI `gcc -O2` helper, AND
 * an indirect function pointer `double (*)(int, va_list)`! */
double gp_sum_interleaved_10x10(int tag, ...) {{
    va_list ap, ap_mid_gp, ap_mid_gcc, ap_mid_fp;
    va_start(ap, tag);
    double head = (double)tag;
    for (int i = 0; i < 5; i++) {{
        long iv = va_arg(ap, long);
        double dv = va_arg(ap, double);
        head = head * 1.5 + (double)iv + dv;
    }}
    va_copy(ap_mid_gp, ap);
    va_copy(ap_mid_gcc, ap);
    va_copy(ap_mid_fp, ap);

    /* Consume remaining 5 `(long, double)` pairs 4 independent ways! */
    double tail_inline = 0.0;
    for (int i = 0; i < 5; i++) {{
        long iv = va_arg(ap, long);
        double dv = va_arg(ap, double);
        tail_inline = tail_inline * 1.25 + (double)iv + dv * 2.0;
    }}
    double tail_gp_helper = gp_vconsume_pairs(5, ap_mid_gp);
    double tail_gcc_helper = gcc_vconsume_pairs(5, ap_mid_gcc);
    double (*vfn)(int, va_list) = gp_vconsume_pairs;
    double tail_fnptr = vfn(5, ap_mid_fp);

    va_end(ap_mid_fp);
    va_end(ap_mid_gcc);
    va_end(ap_mid_gp);
    va_end(ap);

    if (tail_inline != tail_gp_helper || tail_inline != tail_gcc_helper || tail_inline != tail_fnptr) {{
        return -999999.0;
    }}
    return head + tail_inline;
}}

/* Named HFA parameter before `...` + `va_arg` on `Float2`, `Double2`, `Mixed16`, and `Big24`
 * across register-to-stack overflow! */
double gp_va_structs(struct Float2 seed, ...) {{
    va_list ap;
    va_start(ap, seed);
    double acc = (double)seed.a * 2.0 + (double)seed.b * 3.0;
    /* Consume 4 `Double2`s (8 FP regs -> overflows after 3rd `Double2` since `seed` took 2 FP regs on ARM64 / 1 XMM on SysV!) */
    for (int i = 0; i < 4; i++) {{
        struct Double2 d = va_arg(ap, struct Double2);
        acc += (d.a - d.b) * (double)(i + 1);
    }}
    /* Consume 4 `Mixed16`s (crosses GPR + FPR limits onto stack!) */
    for (int i = 0; i < 4; i++) {{
        struct Mixed16 m = va_arg(ap, struct Mixed16);
        acc += (double)m.a * 0.5 + m.b * 4.0;
    }}
    struct Float2 tail_f2 = va_arg(ap, struct Float2);
    struct Big24 big = va_arg(ap, struct Big24);
    va_end(ap);
    return acc + (double)(tail_f2.a + tail_f2.b) + (double)(big.a + big.b * 2 + big.c * 3);
}}

int unit_va_main(void) {{
    double r_self = gp_sum_interleaved_10x10(
        7,
        10L, 1.5,  20L, 2.5,  30L, 3.5,  40L, 4.5,  50L, 5.5,
        60L, 6.5,  70L, 7.5,  80L, 8.5,  90L, 9.5, 100L, 10.5
    );
    double r_gcc = gcc_sum_interleaved_10x10(
        7,
        10L, 1.5,  20L, 2.5,  30L, 3.5,  40L, 4.5,  50L, 5.5,
        60L, 6.5,  70L, 7.5,  80L, 8.5,  90L, 9.5, 100L, 10.5
    );
    struct Float2 seed = {{ 1.5f, -0.5f }};
    struct Double2 d0 = {{ 2.0, 0.5 }}, d1 = {{ 4.0, 1.0 }}, d2 = {{ 6.0, 1.5 }}, d3 = {{ 8.0, 2.0 }};
    struct Mixed16 m0 = {{ 10, 1.25 }}, m1 = {{ 20, 2.25 }}, m2 = {{ 30, 3.25 }}, m3 = {{ 40, 4.25 }};
    struct Float2 tf2 = {{ 9.0f, -2.0f }};
    struct Big24 big = {{ 100, 200, 300 }};
    double s_self = gp_va_structs(seed, d0, d1, d2, d3, m0, m1, m2, m3, tf2, big);
    double s_gcc  = gcc_va_structs(seed, d0, d1, d2, d3, m0, m1, m2, m3, tf2, big);
    printf("U_va %.6f %.6f\n", r_self, r_gcc);
    printf("U_vas %.4f %.4f\n", s_self, s_gcc);
    return 0;
}}
"#
    );

    let driver_c = format!(
        r#"#include <stdarg.h>
#include <stdio.h>
{TRAP1_SHARED_TYPES}

double gp_vconsume_pairs(int pairs, va_list ap);
double gp_sum_interleaved_10x10(int tag, ...);
double gp_va_structs(struct Float2 seed, ...);
int unit_va_main(void);

double gcc_vconsume_pairs(int pairs, va_list ap) {{
    double acc = 0.0;
    for (int i = 0; i < pairs; i++) {{
        long iv = va_arg(ap, long);
        double dv = va_arg(ap, double);
        acc = acc * 1.25 + (double)iv + dv * 2.0;
    }}
    return acc;
}}

double gcc_sum_interleaved_10x10(int tag, ...) {{
    va_list ap, ap_gp;
    va_start(ap, tag);
    double head = (double)tag;
    for (int i = 0; i < 5; i++) {{
        long iv = va_arg(ap, long);
        double dv = va_arg(ap, double);
        head = head * 1.5 + (double)iv + dv;
    }}
    va_copy(ap_gp, ap);
    double tail = gp_vconsume_pairs(5, ap_gp);
    va_end(ap_gp);
    va_end(ap);
    return head + tail;
}}

double gcc_va_structs(struct Float2 seed, ...) {{
    va_list ap;
    va_start(ap, seed);
    double acc = (double)seed.a * 2.0 + (double)seed.b * 3.0;
    for (int i = 0; i < 4; i++) {{
        struct Double2 d = va_arg(ap, struct Double2);
        acc += (d.a - d.b) * (double)(i + 1);
    }}
    for (int i = 0; i < 4; i++) {{
        struct Mixed16 m = va_arg(ap, struct Mixed16);
        acc += (double)m.a * 0.5 + m.b * 4.0;
    }}
    struct Float2 tail_f2 = va_arg(ap, struct Float2);
    struct Big24 big = va_arg(ap, struct Big24);
    va_end(ap);
    return acc + (double)(tail_f2.a + tail_f2.b) + (double)(big.a + big.b * 2 + big.c * 3);
}}

int main(void) {{
    unit_va_main();
    /* `gcc -O2` calling `gpucc-ir` variadic functions directly: */
    double g2u = gp_sum_interleaved_10x10(
        -3,
        -1L, 0.5,  2L, -1.5,  -3L, 2.5,  4L, -3.5,  -5L, 4.5,
         6L, -5.5, -7L, 6.5,   8L, -7.5, -9L, 8.5,  10L, -9.5
    );
    struct Float2 seed = {{ -2.0f, 3.0f }};
    struct Double2 d0 = {{ 1.5, -0.5 }}, d1 = {{ -2.5, 1.0 }}, d2 = {{ 3.5, -1.5 }}, d3 = {{ -4.5, 2.0 }};
    struct Mixed16 m0 = {{ -10, 0.5 }}, m1 = {{ 12, -1.5 }}, m2 = {{ -14, 2.5 }}, m3 = {{ 16, -3.5 }};
    struct Float2 tf2 = {{ -1.25f, 4.75f }};
    struct Big24 big = {{ -5, 15, -25 }};
    double g2u_s = gp_va_structs(seed, d0, d1, d2, d3, m0, m1, m2, m3, tf2, big);
    printf("G2U_va %.6f %.4f\n", g2u, g2u_s);
    return 0;
}}
"#
    );

    // Preprocess through `gpucc-preproc`'s clean-room `<stdarg.h>`!
    let pp_arm = preprocess_hermetic_c11(PreprocTarget::AArch64Linux, &raw_unit_c);
    let pp_x86 = preprocess_hermetic_c11(PreprocTarget::X86_64Linux, &raw_unit_c);
    assert_eq!(
        pp_arm, pp_x86,
        "clean-room <stdarg.h> expansion is target-neutral `__builtin_va_*`"
    );

    differential_vs_gcc_o2("trap2_variadic_overflow", &pp_arm, &driver_c, &[]);
}

// ============================================================================
// TRAP 3: Bit-Field Signedness, Straddle Padding, Zero-Width `: 0` Alignment,
//         Neighbor Clobber Immunity, Single Side-Effect Evaluation & `memcmp`
// ============================================================================

#[test]
fn trap3_bitfields_signedness_clobber_single_eval_and_memcmp_vs_gcc_o2() {
    let shared_bf = r#"
struct BfSigned3 {
    unsigned char guard_lo;
    int sbf : 3;
    unsigned int ubf : 3;
    _Bool bbf : 1;
    int sbf2 : 5;
    unsigned char guard_hi;
};

struct BfStraddle {
    unsigned int a : 20;
    unsigned int b : 20; /* straddles 32-bit unit -> pushed to offset 4! */
    int c : 11;
    unsigned int : 0;    /* forces next 32-bit storage unit! */
    unsigned int d : 7;
};

struct BfCharZero {
    char c;
    char : 0;
    char d;
};

struct BfWide64 {
    unsigned long pre_canary : 13;
    signed long   mid_signed : 37;
    unsigned long post_canary : 14;
};
"#;

    let unit_c = format!(
        r#"{shared_bf}
int printf(const char *, ...);
int memcmp(const void *, const void *, unsigned long);
void *memset(void *, int, unsigned long);

const void *gcc_static_bf_signed3(unsigned long *sz_out);
const void *gcc_static_bf_straddle(unsigned long *sz_out);
const void *gcc_static_bf_wide64(unsigned long *sz_out);

static struct BfSigned3 g_s3 = {{ .guard_lo = 0xA5, .sbf = -1, .ubf = 5, .bbf = 99, .sbf2 = -13, .guard_hi = 0x5A }};
static struct BfStraddle g_strad = {{ .a = 0xABCDE, .b = 0x54321, .c = -900, .d = 109 }};
static struct BfWide64 g_w64 = {{ .pre_canary = 0x1555, .mid_signed = -(1L << 35) + 777, .post_canary = 0x2AAA }};

static int g_ptr_calls;
static struct BfSigned3 *next_bf_ptr(struct BfSigned3 *base) {{
    g_ptr_calls++;
    return base + 1;
}}

int unit_bf_main(void) {{
    unsigned long gsz1 = 0, gsz2 = 0, gsz3 = 0;
    const void *gp1 = gcc_static_bf_signed3(&gsz1);
    const void *gp2 = gcc_static_bf_straddle(&gsz2);
    const void *gp3 = gcc_static_bf_wide64(&gsz3);

    int cmp_s3 = (sizeof(g_s3) == gsz1) && (memcmp(&g_s3, gp1, sizeof(g_s3)) == 0);
    int cmp_st = (sizeof(g_strad) == gsz2) && (memcmp(&g_strad, gp2, sizeof(g_strad)) == 0);
    int cmp_w6 = (sizeof(g_w64) == gsz3) && (memcmp(&g_w64, gp3, sizeof(g_w64)) == 0);
    printf("bf_memcmp_static %d %d %d | sizes %lu %lu %lu %lu\n",
           cmp_s3, cmp_st, cmp_w6,
           (unsigned long)sizeof(struct BfSigned3),
           (unsigned long)sizeof(struct BfStraddle),
           (unsigned long)sizeof(struct BfCharZero),
           (unsigned long)sizeof(struct BfWide64));

    /* Local brace initializer byte-for-byte parity (automatic BraceInit zeroes all padding/unused bits in gpucc-ir;
     * compare against zeroed + designated local in `gcc -O2`): */
    struct BfSigned3 loc = {{ .guard_lo = 0xA5, .sbf = -1, .ubf = 5, .bbf = 1, .sbf2 = -13, .guard_hi = 0x5A }};
    printf("bf_signed_vals %d %u %d %d | %x %x\n",
           loc.sbf, loc.ubf, (int)loc.bbf, loc.sbf2, loc.guard_lo, loc.guard_hi);

    /* Sweep all 3-bit signed `-4..3` vs unsigned `0..7` values: */
    for (int v = -4; v <= 3; v++) {{
        loc.sbf = v;
        if (loc.sbf != v) return 10;
    }}
    loc.sbf = -1;
    loc.ubf = -1;
    printf("bf_neg1 %d %u\n", loc.sbf, loc.ubf); /* MUST print `-1 7`, NEVER `7 7`! */

    /* Write clobber test on shared 64-bit word & neighboring bytes: */
    struct BfWide64 w;
    memset(&w, 0xFF, sizeof(w));
    w.pre_canary = 0x1ABC;
    w.mid_signed = -12345678901L;
    w.post_canary = 0x3DEF;
    /* Now overwrite ONLY `mid_signed = 0` and verify neither canary bit was touched! */
    w.mid_signed = 0;
    printf("bf_clobber0 %lu %ld %lu\n",
           (unsigned long)w.pre_canary, (long)w.mid_signed, (unsigned long)w.post_canary);
    w.mid_signed = -1;
    w.pre_canary = 0;
    printf("bf_clobber1 %lu %ld %lu\n",
           (unsigned long)w.pre_canary, (long)w.mid_signed, (unsigned long)w.post_canary);

    /* Side-effect SINGLE evaluation on `p++->sbf += 3`, `++(p++->ubf)`, `(p++->sbf2)--`, `fn()->sbf ^= -2`: */
    struct BfSigned3 arr[4];
    memset(arr, 0, sizeof(arr));
    for (int i = 0; i < 4; i++) {{
        arr[i].guard_lo = (unsigned char)(0x10 + i);
        arr[i].sbf = -3;
        arr[i].ubf = 2;
        arr[i].sbf2 = 4;
        arr[i].guard_hi = (unsigned char)(0x90 + i);
    }}
    struct BfSigned3 *p = &arr[0];
    int r_add = (p++->sbf += 2);   /* arr[0].sbf: -3 + 2 = -1; p -> &arr[1] */
    int r_pre = ++(p++->ubf);      /* arr[1].ubf: 2 + 1 = 3;   p -> &arr[2] */
    int r_pst = (p++->sbf2)--;     /* arr[2].sbf2: 4 -> 3 (yields 4); p -> &arr[3] */
    g_ptr_calls = 0;
    int r_fn  = (next_bf_ptr(&arr[2])->sbf ^= -2); /* arr[3].sbf: -3 ^ -2 = 3 -> -1? (-3 = 0b101, -2 = 0b110 -> xor = 0b011 = +3!); g_ptr_calls == 1 */

    printf("bf_single_eval %ld %d %d %d %d calls=%d\n",
           (long)(p - arr), r_add, r_pre, r_pst, r_fn, g_ptr_calls);
    printf("bf_arr_after %d:%x:%x %u:%x:%x %d:%x:%x %d:%x:%x\n",
           arr[0].sbf, arr[0].guard_lo, arr[0].guard_hi,
           arr[1].ubf, arr[1].guard_lo, arr[1].guard_hi,
           arr[2].sbf2, arr[2].guard_lo, arr[2].guard_hi,
           arr[3].sbf, arr[3].guard_lo, arr[3].guard_hi);
    return 0;
}}
"#
    );

    let driver_c = format!(
        r#"{shared_bf}
static const struct BfSigned3 k_s3 = {{ .guard_lo = 0xA5, .sbf = -1, .ubf = 5, .bbf = 99, .sbf2 = -13, .guard_hi = 0x5A }};
static const struct BfStraddle k_strad = {{ .a = 0xABCDE, .b = 0x54321, .c = -900, .d = 109 }};
static const struct BfWide64 k_w64 = {{ .pre_canary = 0x1555, .mid_signed = -(1L << 35) + 777, .post_canary = 0x2AAA }};

const void *gcc_static_bf_signed3(unsigned long *sz_out) {{ *sz_out = sizeof(k_s3); return &k_s3; }}
const void *gcc_static_bf_straddle(unsigned long *sz_out) {{ *sz_out = sizeof(k_strad); return &k_strad; }}
const void *gcc_static_bf_wide64(unsigned long *sz_out) {{ *sz_out = sizeof(k_w64); return &k_w64; }}

int unit_bf_main(void);
int main(void) {{ return unit_bf_main(); }}
"#
    );

    differential_vs_gcc_o2(
        "trap3_bitfields",
        &unit_c,
        &driver_c,
        &[
            "bf_neg1 -1 7",
            "bf_clobber0 6844 0 15855",
            "bf_clobber1 0 -1 15855",
            "bf_single_eval 3 -1 3 4 3 calls=1",
        ],
    );

    // Taking the address of a bit-field (`&s.bf`) or `sizeof(s.bf)` MUST be rejected!
    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        must_reject(
            "address-of bit-field `&s.bf`",
            "struct S { int bf : 3; };\nvoid *f(struct S *p) { return &p->bf; }\n",
            arch,
        );
        must_reject(
            "`sizeof` applied to bit-field `sizeof(s.bf)`",
            "struct S { int bf : 3; };\nint f(struct S s) { return (int)sizeof(s.bf); }\n",
            arch,
        );
    }
}

// ============================================================================
// TRAP 4: Forward Incomplete `typedef struct Tag Alias;`, Mutually Recursive &
//         Self-Referential Structs, C11 Duplicate `typedef`s, & Unevaluated `sizeof`
// ============================================================================

#[test]
fn trap4_forward_typedefs_mutual_recursion_retypedef_and_sizeof_no_side_effects_vs_gcc_o2() {
    let unit_c = r#"
int printf(const char *, ...);

/* Forward incomplete typedefs + C11 duplicate re-typedefs before AND after struct completion! */
typedef struct A A;
typedef struct B B;
typedef struct A A;
typedef int my_i32;
typedef int my_i32;

typedef struct SelfNode SelfNode;
struct SelfNode {
    SelfNode *next;
    SelfNode *prev;
    long payload;
};
typedef struct SelfNode SelfNode;

struct A {
    B *b;
    SelfNode *head;
    long x;
};
struct B {
    A *a;
    int y;
};
typedef struct A A;
typedef struct B B;

/* Forward typedef completed inline by a later `typedef struct C { ... } C;`! */
typedef struct C C;
static long read_c_through_ptr(const C *p);
typedef struct C {
    A *a;
    C *self;
    int z;
} C;
typedef C C;

static long read_c_through_ptr(const C *p) {
    return p->a->x + p->a->b->y + p->self->z;
}

static int g_never_called_count;
static double side_effect_fn(int *p) {
    g_never_called_count++;
    (*p) += 100;
    return 3.14;
}

int unit_fwd_sizeof_main(void) {
    int i = 5;
    int j = 10;
    unsigned long s1 = sizeof(i++);
    int s2 = (int)sizeof(++i);
    int s3 = (int)sizeof(side_effect_fn(&i));
    int s4 = (int)sizeof((struct A){ 0, 0, i++ });
    char local_arr[sizeof(j++) + sizeof(i++)];
    int s5 = (int)sizeof(local_arr);
    printf("sizeof_uneval i=%d j=%d calls=%d sizes=%lu %d %d %d %d\n",
           i, j, g_never_called_count, s1, s2, s3, s4, s5);

    SelfNode n0 = { 0, 0, 100 };
    SelfNode n1 = { 0, 0, 250 };
    n0.next = &n1;
    n1.prev = &n0;

    A a;
    B b;
    a.b = &b;
    a.head = &n0;
    a.x = 1000;
    b.a = &a;
    b.y = 42;

    C c;
    c.a = &a;
    c.self = &c;
    c.z = -7;

    my_i32 check = (b.a->b == &b) + (a.head->next->prev == &n0) * 10;
    printf("mutual %ld %ld %d\n",
           read_c_through_ptr(&c),
           b.a->head->next->payload + a.b->a->x,
           check);
    return 0;
}
"#;

    let driver_c = "int unit_fwd_sizeof_main(void);\nint main(void) { return unit_fwd_sizeof_main(); }\n";

    differential_vs_gcc_o2(
        "trap4_fwd_and_sizeof",
        unit_c,
        driver_c,
        &[
            "sizeof_uneval i=5 j=10 calls=0 sizes=4 4 8 24 8",
            "mutual 1035 1250 11",
        ],
    );
}

// ============================================================================
// TRAP 5: Enum Underlying Signedness (`unsigned int` vs `int` vs 64-Bit) &
//         Multi-Keyword / Chained Sign- vs Zero-Extending Cast Precedence
// ============================================================================

#[test]
fn trap5_enum_signedness_and_multi_keyword_chained_casts_vs_gcc_o2() {
    let unit_c = r#"
int printf(const char *, ...);

/* Opaque values from `gcc -O2` driver so MIR constant-folding cannot bypass runtime codegen! */
int  gcc_id_int(int x);
long gcc_id_long(long x);

enum EPos   { EP_A = 0, EP_B = 1, EP_C = 2 };
enum ENeg   { EN_X = -1, EN_Y = 0, EN_Z = 1 };
enum EU32   { EU_HI = 0x80000000U, EU_ONE = 1 };
enum E64Pos { E64_BIG = (1L << 40), E64_SMALL = 7 };
enum E64Neg { E64_NEG = -5, E64_HI = (1L << 40) };

typedef enum { TD_POS0 = 0, TD_POS1 = 3 } TdPosEnum;
typedef enum { TD_NEG0 = -2, TD_NEG1 = 1 } TdNegEnum;

struct EnumBitfields {
    enum EPos ep : 2;
    enum ENeg en : 2;
    TdPosEnum tp : 2;
    TdNegEnum tn : 2;
};

int unit_enum_cast_main(void) {
    /* 1. Compile-time AND runtime chained casts: */
    int rt_ff = gcc_id_int(0x1FF);
    int rt_neg5 = gcc_id_int(-5);
    int rt_ffff = gcc_id_int(0x1FFFF);

    int c_u_gt0     = ((unsigned int)-1 > 0) + ((unsigned int)gcc_id_int(-1) > 0) * 10;
    int c_uchar_255 = (int)(unsigned char)0xFF + (int)(unsigned char)rt_ff * 1000;
    int c_schar_m1  = (int)(signed char)0xFF + (int)(signed char)rt_ff * 10;
    long c_sext_m5  = (long)(int)-5 + (long)(int)rt_neg5 * 100L;
    long c_zext_m5  = (long)(unsigned int)-5 - (long)(unsigned int)rt_neg5;
    unsigned long ul_sext = (unsigned long)(int)rt_neg5;
    unsigned long ul_zext = (unsigned long)(unsigned int)rt_neg5;
    int c_ushrt     = (int)(unsigned short)0xFFFF + (int)(short unsigned int)rt_ffff;
    int c_sshrt     = (int)(short)0xFFFF + (int)(signed short int)rt_ffff * 10;

    /* Multi-keyword cast permutations + prefix unary precedence `(Type)-x` vs `-(Type)x`: */
    int unsigned kw1 = (int unsigned)rt_neg5;
    char signed kw2 = (char signed)rt_ff;
    long long unsigned int kw3 = (const volatile long long unsigned int)(int)rt_neg5;
    long neg_sizeof = -(long)(int)sizeof(long[3]);

    printf("casts1 %d %d %d %ld %ld\n", c_u_gt0, c_uchar_255, c_schar_m1, c_sext_m5, c_zext_m5);
    printf("casts2 %lx %lx %d %d\n", ul_sext, ul_zext, c_ushrt, c_sshrt);
    printf("casts3 %u %d %llx %ld\n", kw1, (int)kw2, kw3, neg_sizeof);

    /* 2. Enum underlying signedness vs enumerator `int` type: */
    enum EPos ep = (enum EPos)gcc_id_int(EP_A);
    enum ENeg en = (enum ENeg)gcc_id_int(EN_Z);
    TdPosEnum tp = TD_POS0;
    TdNegEnum tn = TD_NEG1;

    /* ISO C11 + GCC LP64:
     * - Enumerator `EP_A` itself has type `int` -> `(EP_A < -1) == 0`!
     * - `enum EPos` variable `ep` has compatible type `unsigned int` -> `(ep < -1) == 1`, `((ep - 1) > 0) == 1`!
     * - `enum ENeg` variable `en` has compatible type `int` -> `(en < -1) == 0`, `(en > -1) == 1`! */
    printf("enum_pos const_lt=%d var_lt=%d sub1_gt0=%d cast_long=%ld td_lt=%d\n",
           (EP_A < -1), (ep < -1), ((ep - 1) > 0), (long)(enum EPos)gcc_id_int(-1), (tp < -1));
    printf("enum_neg const_lt=%d var_lt=%d var_gt=%d cast_long=%ld td_lt=%d\n",
           (EN_Z < -1), (en < -1), (en > -1), (long)(enum ENeg)gcc_id_int(-1), (tn < -1));
    printf("enum_wide u32_gt0=%d u32_small_lt=%d sz64=%d,%d v64=%ld,%ld\n",
           (EU_HI > 0), (EU_ONE < -1),
           (int)sizeof(enum E64Pos), (int)sizeof(enum E64Neg),
           (long)(E64_BIG >> 32), (long)E64_NEG);

    struct EnumBitfields ebf = { 3, 3, 3, 3 };
    printf("enum_bf %d %d %d %d\n", (int)ebf.ep, (int)ebf.en, (int)ebf.tp, (int)ebf.tn);
    return 0;
}
"#;

    let driver_c = r#"
int  gcc_id_int(int x)   { return x; }
long gcc_id_long(long x) { return x; }
int unit_enum_cast_main(void);
int main(void) { return unit_enum_cast_main(); }
"#;

    differential_vs_gcc_o2(
        "trap5_enums_and_casts",
        unit_c,
        driver_c,
        &[
            "casts1 11 255255 -11 -505 0",
            "casts2 fffffffffffffffb fffffffb 131070 -11",
            "casts3 4294967291 -1 fffffffffffffffb -24",
            "enum_pos const_lt=0 var_lt=1 sub1_gt0=1 cast_long=4294967295 td_lt=1",
            "enum_neg const_lt=0 var_lt=0 var_gt=1 cast_long=-1 td_lt=0",
            "enum_wide u32_gt0=1 u32_small_lt=1 sz64=8,8 v64=256,-5",
            "enum_bf 3 -1 3 -1",
        ],
    );
}
