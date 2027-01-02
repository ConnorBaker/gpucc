//! Deliverable 2 Verification Suite:
//! 1. Bidirectional `<= 16`-byte register struct returns (`AAPCS64` `x0`+`x1` / HFA `s0..s1` / `d0..d1`,
//!    `SysV AMD64` `%rax`+`%rdx` / `%xmm0`+`%xmm1`), `> 16`-byte `sret` trivial structs, and
//!    non-trivial RAII / copy-ctor structs ALWAYS using hidden `sret` regardless of size — tested
//!    in BOTH directions (`gpucc-ir` caller <-> `g++ -O2` callee) for 4B, 8B, 12B, 16B, 24B trivial
//!    structs AND 8B non-trivial RAII structs.
//! 2. NRVO (`Widget make() { Widget w(7); return w; }`) and non-NRVO `return local;` move/copy
//!    before local destructor execution — differentially verified event-for-event against `g++ -O2`.
//! 3. Full-expression temporary destruction (`[class.temporary]`) in reverse construction order
//!    prior to subsequent statements in the same block, plus `const T&` / `T&&` / `const auto&`
//!    reference lifetime extension — differentially verified event-for-event against `g++ -O2`.

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::common::compile_to_target;
use gpucc_algebra::SequentialBackend;
use gpucc_fe::compile_pipeline;
use gpucc_ir::TargetArch;
use gpucc_ir::mir::MirInst;

fn host_target_arch() -> TargetArch {
    if cfg!(target_arch = "x86_64") {
        TargetArch::X86_64
    } else {
        TargetArch::AArch64
    }
}

fn host_gxx_or_skip(test: &str) -> Option<PathBuf> {
    if !cfg!(any(target_arch = "aarch64", target_arch = "x86_64")) {
        common::skip_note(test, "host architecture is neither aarch64 nor x86_64");
        return None;
    }
    let Some(gxx) = common::host_tool("g++") else {
        common::skip_note(test, "host `g++` unavailable (or GPUCC_PURE_SANDBOX=1)");
        return None;
    };
    Some(gxx)
}

fn gxx_compile_obj(gxx: &Path, dir: &Path, stem: &str, src: &str, flags: &[&str]) -> PathBuf {
    let cpp = dir.join(format!("{stem}.cpp"));
    let obj = dir.join(format!("{stem}.o"));
    fs::write(&cpp, src).unwrap();
    let out = Command::new(gxx)
        .arg("-std=c++17")
        .args(flags)
        .arg("-c")
        .arg(&cpp)
        .arg("-o")
        .arg(&obj)
        .output()
        .expect("invoke g++ -c");
    assert!(
        out.status.success(),
        "g++ -c {stem}.cpp failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    obj
}

fn gxx_link_and_run(gxx: &Path, dir: &Path, exe_name: &str, objs: &[&Path]) -> String {
    let exe = dir.join(exe_name);
    let link = Command::new(gxx)
        .args(objs)
        .arg("-o")
        .arg(&exe)
        .output()
        .expect("invoke g++ link");
    assert!(
        link.status.success(),
        "g++ link {exe_name} failed:\n{}",
        String::from_utf8_lossy(&link.stderr)
    );
    let run = Command::new(&exe).output().expect("execute binary");
    assert!(
        run.status.success(),
        "{exe_name} failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
        run.status.code(),
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    String::from_utf8_lossy(&run.stdout).into_owned()
}

#[test]
fn bidirectional_trivial_register_returns_and_nontrivial_sret_across_gxx_o2() {
    let test = "bidirectional_trivial_register_returns_and_nontrivial_sret_across_gxx_o2";
    assert_eq!(std::mem::size_of::<MirInst>(), 16);

    let shared_types = r#"
extern "C" void ev_abi(int code);

struct Triv4 {
    int a;
};
struct Triv8 {
    int a;
    int b;
};
struct Triv12 {
    int a;
    int b;
    int c;
};
struct Triv16 {
    long a;
    long b;
};
struct FloatPair8 {
    float x;
    float y;
};
struct DoublePair16 {
    double x;
    double y;
};
struct Triv24 {
    long a;
    long b;
    long c;
};
struct NonTriv8 {
    long v;
    NonTriv8(long x);
    ~NonTriv8();
};
struct CopyNonTriv8 {
    long v;
    CopyNonTriv8(long x);
    CopyNonTriv8(const CopyNonTriv8& o);
};
namespace cute {
    template<typename A, typename B>
    struct Pair {
        A first;
        B second;
    };
}
"#;

    let gpucc_src = format!(
        r#"{shared_types}
NonTriv8::NonTriv8(long x) : v(x) {{ ev_abi(1000 + (int)x); }}
NonTriv8::~NonTriv8() {{ ev_abi(2000 + (int)v); }}
CopyNonTriv8::CopyNonTriv8(long x) : v(x) {{ ev_abi(3000 + (int)x); }}
CopyNonTriv8::CopyNonTriv8(const CopyNonTriv8& o) : v(o.v + 100) {{ ev_abi(4000 + (int)v); }}

// External g++ -O2 callees returning structs across all ABI classes:
Triv4 gxx_make_triv4(int x);
Triv8 gxx_make_triv8(int x);
Triv12 gxx_make_triv12(int x);
Triv16 gxx_make_triv16(long x);
FloatPair8 gxx_make_fp8(float x);
DoublePair16 gxx_make_dp16(double x);
Triv24 gxx_make_triv24(long x);
NonTriv8 gxx_make_nontriv8(long x);
CopyNonTriv8 gxx_make_copynontriv8(long x);
cute::Pair<int, int> gxx_make_cute_pair(int a, int b);

// 1. gpucc-ir callees called by g++ -O2:
Triv4 gpucc_make_triv4(int x) {{ return Triv4{{x * 3 + 1}}; }}
Triv8 gpucc_make_triv8(int x) {{ return Triv8{{x + 10, x + 20}}; }}
Triv12 gpucc_make_triv12(int x) {{ return Triv12{{x + 1, x + 2, x + 3}}; }}
Triv16 gpucc_make_triv16(long x) {{ return Triv16{{x * 10, x * 20 + 5}}; }}
FloatPair8 gpucc_make_fp8(float x) {{ return FloatPair8{{x * 1.5f, x + 2.25f}}; }}
DoublePair16 gpucc_make_dp16(double x) {{ return DoublePair16{{x * 2.5, x - 0.75}}; }}
Triv24 gpucc_make_triv24(long x) {{ return Triv24{{x + 100, x + 200, x + 300}}; }}
NonTriv8 gpucc_make_nontriv8(long x) {{ return NonTriv8(x + 4); }}
CopyNonTriv8 gpucc_make_copynontriv8(long x) {{ return CopyNonTriv8(x + 6); }}
cute::Pair<int, int> gpucc_make_cute_pair(int a, int b) {{ return cute::Pair<int, int>{{a * 2, b * 3}}; }}

// 2. gpucc-ir callers invoking g++ -O2 callees:
int gpucc_consume_gxx_triv4(int x) {{
    Triv4 t = gxx_make_triv4(x);
    return t.a;
}}
int gpucc_consume_gxx_triv8(int x) {{
    Triv8 t = gxx_make_triv8(x);
    return t.a * 100 + t.b;
}}
int gpucc_consume_gxx_triv12(int x) {{
    Triv12 t = gxx_make_triv12(x);
    return t.a + t.b * 10 + t.c * 100;
}}
long gpucc_consume_gxx_triv16(long x) {{
    Triv16 t = gxx_make_triv16(x);
    return t.a + t.b;
}}
float gpucc_consume_gxx_fp8(float x) {{
    FloatPair8 p = gxx_make_fp8(x);
    return p.x + p.y;
}}
double gpucc_consume_gxx_dp16(double x) {{
    DoublePair16 p = gxx_make_dp16(x);
    return p.x + p.y;
}}
long gpucc_consume_gxx_triv24(long x) {{
    Triv24 t = gxx_make_triv24(x);
    return t.a + t.b + t.c;
}}
long gpucc_consume_gxx_nontriv8(long x) {{
    NonTriv8 n = gxx_make_nontriv8(x);
    return n.v;
}}
long gpucc_consume_gxx_copynontriv8(long x) {{
    CopyNonTriv8 c = gxx_make_copynontriv8(x);
    return c.v;
}}
int gpucc_consume_gxx_cute_pair(int a, int b) {{
    auto p = gxx_make_cute_pair(a, b);
    return p.first + p.second;
}}
"#
    );

    // Pure-Rust MIR & dual-architecture codegen verification (always runs, even in pure sandbox!):
    let pipeline = compile_pipeline(&[("abi_reg_ret.cpp", gpucc_src.as_str())], &SequentialBackend)
        .expect("compile abi_reg_ret.cpp").into_mir_pipeline();
    let find_fn = |sym: &str| {
        pipeline
            .split
            .host
            .funcs
            .iter()
            .find(|f| f.name == sym)
            .unwrap_or_else(|| panic!("missing MIR function `{sym}`"))
    };

    // Trivially-copyable structs <= 16B MUST return in registers (`!has_sret`, `ret_struct_desc.is_some()`):
    for (sym, expected_bytes) in [
        ("_Z16gpucc_make_triv4i", 4u8),
        ("_Z16gpucc_make_triv8i", 8u8),
        ("_Z17gpucc_make_triv12i", 12u8),
        ("_Z17gpucc_make_triv16l", 16u8),
        ("_Z14gpucc_make_fp8f", 8u8),
        ("_Z15gpucc_make_dp16d", 16u8),
        ("_Z20gpucc_make_cute_pairii", 8u8),
    ] {
        let mf = find_fn(sym);
        assert!(!mf.has_sret, "`{sym}` must NOT use sret");
        assert_eq!(
            mf.ret_struct_desc.map(|d| d.byte_size),
            Some(expected_bytes),
            "`{sym}` must carry {expected_bytes}-byte register return descriptor"
        );
    }

    // 24B trivial struct (> 16B) AND 8B non-trivial C++ classes MUST use hidden `sret`!
    for sym in [
        "_Z17gpucc_make_triv24l",
        "_Z19gpucc_make_nontriv8l",
        "_Z23gpucc_make_copynontriv8l",
    ] {
        let mf = find_fn(sym);
        assert!(mf.has_sret, "`{sym}` MUST use hidden sret");
        assert!(mf.ret_struct_desc.is_none());
    }

    // Emit BOTH AArch64 and x86-64 ELF64 objects to verify both backend encoders!
    let arm_elf = compile_to_target(
        &[("abi_reg_ret.cpp", gpucc_src.as_str())],
        TargetArch::AArch64,
        &SequentialBackend,
    )
    .expect("emit AArch64 ELF");
    let x86_elf = compile_to_target(
        &[("abi_reg_ret.cpp", gpucc_src.as_str())],
        TargetArch::X86_64,
        &SequentialBackend,
    )
    .expect("emit x86-64 ELF");
    assert_eq!(common::parse_elf64(&arm_elf).e_machine, common::EM_AARCH64);
    assert_eq!(common::parse_elf64(&x86_elf).e_machine, common::EM_X86_64);

    // Live host bidirectional cross-linking against `g++ -O2`:
    let Some(gxx) = host_gxx_or_skip(test) else {
        return;
    };
    let dir = common::scratch_dir("cxx17_abi_reg_ret");
    let gpucc_obj = dir.join("gpucc_abi.o");
    let host_bytes = if host_target_arch() == TargetArch::X86_64 {
        &x86_elf
    } else {
        &arm_elf
    };
    fs::write(&gpucc_obj, host_bytes).unwrap();

    let gxx_driver = format!(
        r#"
#include <cmath>
#include <cstdio>
#include <vector>
{shared_types}

static std::vector<int> g_events;
extern "C" void ev_abi(int code) {{ g_events.push_back(code); }}

Triv4 gxx_make_triv4(int x) {{ return Triv4{{x + 77}}; }}
Triv8 gxx_make_triv8(int x) {{ return Triv8{{x + 1, x + 2}}; }}
Triv12 gxx_make_triv12(int x) {{ return Triv12{{x + 3, x + 4, x + 5}}; }}
Triv16 gxx_make_triv16(long x) {{ return Triv16{{x * 100, x * 200}}; }}
FloatPair8 gxx_make_fp8(float x) {{ return FloatPair8{{x + 0.5f, x * 2.0f}}; }}
DoublePair16 gxx_make_dp16(double x) {{ return DoublePair16{{x + 1.25, x * 3.0}}; }}
Triv24 gxx_make_triv24(long x) {{ return Triv24{{x * 2, x * 3, x * 5}}; }}
NonTriv8 gxx_make_nontriv8(long x) {{ return NonTriv8(x + 9); }}
CopyNonTriv8 gxx_make_copynontriv8(long x) {{ return CopyNonTriv8(x + 11); }}
cute::Pair<int, int> gxx_make_cute_pair(int a, int b) {{ return {{a + 10, b + 20}}; }}

Triv4 gpucc_make_triv4(int x);
Triv8 gpucc_make_triv8(int x);
Triv12 gpucc_make_triv12(int x);
Triv16 gpucc_make_triv16(long x);
FloatPair8 gpucc_make_fp8(float x);
DoublePair16 gpucc_make_dp16(double x);
Triv24 gpucc_make_triv24(long x);
NonTriv8 gpucc_make_nontriv8(long x);
CopyNonTriv8 gpucc_make_copynontriv8(long x);
cute::Pair<int, int> gpucc_make_cute_pair(int a, int b);

int gpucc_consume_gxx_triv4(int x);
int gpucc_consume_gxx_triv8(int x);
int gpucc_consume_gxx_triv12(int x);
long gpucc_consume_gxx_triv16(long x);
float gpucc_consume_gxx_fp8(float x);
double gpucc_consume_gxx_dp16(double x);
long gpucc_consume_gxx_triv24(long x);
long gpucc_consume_gxx_nontriv8(long x);
long gpucc_consume_gxx_copynontriv8(long x);
int gpucc_consume_gxx_cute_pair(int a, int b);

int main() {{
    // Direction A: g++ -O2 caller -> gpucc-ir callee
    Triv4 t4 = gpucc_make_triv4(10);
    if (t4.a != 31) return 1;

    Triv8 t8 = gpucc_make_triv8(5);
    if (t8.a != 15 || t8.b != 25) return 2;

    Triv12 t12 = gpucc_make_triv12(10);
    if (t12.a != 11 || t12.b != 12 || t12.c != 13) return 3;

    Triv16 t16 = gpucc_make_triv16(7);
    if (t16.a != 70 || t16.b != 145) return 4;

    FloatPair8 fp = gpucc_make_fp8(4.0f);
    if (std::fabs(fp.x - 6.0f) > 1e-5f || std::fabs(fp.y - 6.25f) > 1e-5f) return 5;

    DoublePair16 dp = gpucc_make_dp16(3.0);
    if (std::fabs(dp.x - 7.5) > 1e-9 || std::fabs(dp.y - 2.25) > 1e-9) return 6;

    Triv24 t24 = gpucc_make_triv24(9);
    if (t24.a != 109 || t24.b != 209 || t24.c != 309) return 7;

    auto cp = gpucc_make_cute_pair(6, 7);
    if (cp.first != 12 || cp.second != 21) return 8;

    g_events.clear();
    {{
        NonTriv8 nt = gpucc_make_nontriv8(15);
        if (nt.v != 19) return 9;
    }}
    if (g_events != std::vector<int>{{1019, 2019}}) return 10;

    g_events.clear();
    {{
        CopyNonTriv8 cnt = gpucc_make_copynontriv8(20);
        if (cnt.v != 26) return 11;
    }}
    if (g_events != std::vector<int>{{3026}}) return 12;

    // Direction B: gpucc-ir caller -> g++ -O2 callee
    if (gpucc_consume_gxx_triv4(5) != 82) return 21;
    if (gpucc_consume_gxx_triv8(4) != 506) return 22;
    if (gpucc_consume_gxx_triv12(2) != 765) return 23;
    if (gpucc_consume_gxx_triv16(3) != 900) return 24;
    if (std::fabs(gpucc_consume_gxx_fp8(2.0f) - 6.5f) > 1e-5f) return 25;
    if (std::fabs(gpucc_consume_gxx_dp16(2.0) - 9.25) > 1e-9) return 26;
    if (gpucc_consume_gxx_triv24(4) != 40) return 27;
    if (gpucc_consume_gxx_cute_pair(3, 4) != 37) return 28;

    g_events.clear();
    if (gpucc_consume_gxx_nontriv8(12) != 21) return 29;
    if (g_events != std::vector<int>{{1021, 2021}}) return 30;

    g_events.clear();
    if (gpucc_consume_gxx_copynontriv8(8) != 19) return 31;
    if (g_events != std::vector<int>{{3019}}) return 32;

    std::printf("BIDIRECTIONAL_REG_AND_SRET_ABI_OK\n");
    return 0;
}}
"#
    );

    let gxx_obj = gxx_compile_obj(&gxx, &dir, "gxx_driver", &gxx_driver, &["-O2", "-Wall"]);
    let stdout = gxx_link_and_run(&gxx, &dir, "abi_reg_ret_bin", &[&gxx_obj, &gpucc_obj]);
    assert!(stdout.contains("BIDIRECTIONAL_REG_AND_SRET_ABI_OK"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn nrvo_and_non_nrvo_return_local_lifetime_matches_gxx_o2() {
    let test = "nrvo_and_non_nrvo_return_local_lifetime_matches_gxx_o2";

    let scenario_cpp = r#"
extern "C" void ev_trace(int code);

struct Widget {
    int v;
    int live;
    Widget(int x) : v(x), live(1) { ev_trace(1000 + v); }
    Widget(const Widget& o) : v(o.v + 10), live(o.live) {
        // Must copy from a LIVE object (never after o.~Widget() ran)!
        ev_trace(o.live ? (2000 + v) : 9999);
    }
    Widget(Widget&& o) : v(o.v + 20), live(o.live) {
        ev_trace(o.live ? (3000 + v) : 9999);
        o.v += 500;
    }
    ~Widget() {
        ev_trace(live ? (4000 + v) : 8888);
        live = 0;
    }
};

// 1. NRVO candidate: single top-level local returned on all paths -> constructed in-place in sret!
Widget make_nrvo_single(int x) {
    Widget w(x);
    w.v += 3;
    return w;
}

// 2. NRVO candidate with multiple return branches returning the same local `w`, plus inner RAII guard!
Widget make_nrvo_branching(int x, bool fast) {
    Widget w(x);
    if (fast) {
        Widget guard(90);
        w.v += 1;
        return w;
    }
    w.v += 2;
    return w;
}

// 3. Non-NRVO (`return a;` vs `return b;`): must move-construct into `sret` BEFORE `~b()` and `~a()` run!
Widget pick_non_nrvo_move(bool first) {
    Widget a(5);
    Widget b(6);
    if (first) {
        return a;
    }
    return b;
}

// 4. Copy-only class (no move ctor): `return a;` vs `return b;` copy-constructs into `sret` BEFORE `~b()` and `~a()`!
struct CopyOnly {
    int v;
    int live;
    CopyOnly(int x) : v(x), live(1) { ev_trace(5000 + v); }
    CopyOnly(const CopyOnly& o) : v(o.v + 100), live(o.live) {
        ev_trace(o.live ? (6000 + v) : 9999);
    }
    ~CopyOnly() {
        ev_trace(live ? (7000 + v) : 8888);
        live = 0;
    }
};

CopyOnly pick_non_nrvo_copy(bool first) {
    CopyOnly a(1);
    CopyOnly b(2);
    if (first) {
        return a;
    }
    return b;
}

int run_nrvo_case(int which) {
    if (which == 0) {
        Widget r = make_nrvo_single(7);
        ev_trace(100 + r.v + r.live);
        return r.v;
    }
    if (which == 1) {
        Widget r = make_nrvo_branching(10, true);
        ev_trace(100 + r.v + r.live);
        return r.v;
    }
    if (which == 2) {
        Widget r = make_nrvo_branching(10, false);
        ev_trace(100 + r.v + r.live);
        return r.v;
    }
    if (which == 3) {
        Widget r = pick_non_nrvo_move(true);
        ev_trace(100 + r.v + r.live);
        return r.v;
    }
    if (which == 4) {
        Widget r = pick_non_nrvo_move(false);
        ev_trace(100 + r.v + r.live);
        return r.v;
    }
    if (which == 5) {
        CopyOnly r = pick_non_nrvo_copy(true);
        ev_trace(100 + r.v + r.live);
        return r.v;
    }
    CopyOnly r = pick_non_nrvo_copy(false);
    ev_trace(100 + r.v + r.live);
    return r.v;
}
"#;

    let gpucc_bytes = compile_to_target(
        &[("nrvo.cpp", scenario_cpp)],
        host_target_arch(),
        &SequentialBackend,
    )
    .expect("gpucc-ir compile nrvo.cpp");
    assert!(!gpucc_bytes.is_empty());

    let Some(gxx) = host_gxx_or_skip(test) else {
        return;
    };
    let dir = common::scratch_dir("cxx17_nrvo_diff");
    let gpucc_obj = dir.join("nrvo_gpucc.o");
    fs::write(&gpucc_obj, &gpucc_bytes).unwrap();
    let gxx_ref_obj = gxx_compile_obj(&gxx, &dir, "nrvo_gxx", scenario_cpp, &["-O2"]);

    let driver_cpp = r#"
#include <cstdio>
#include <vector>
static std::vector<int> g_log;
extern "C" void ev_trace(int code) { g_log.push_back(code); }
int run_nrvo_case(int which);
int main() {
    for (int i = 0; i <= 6; ++i) {
        g_log.clear();
        int v = run_nrvo_case(i);
        std::printf("case %d => %d:", i, v);
        for (int e : g_log) std::printf(" %d", e);
        std::printf("\n");
    }
    return 0;
}
"#;
    let drv_obj = gxx_compile_obj(&gxx, &dir, "nrvo_drv", driver_cpp, &["-O2"]);

    let gpucc_out = gxx_link_and_run(&gxx, &dir, "nrvo_gpucc_bin", &[&drv_obj, &gpucc_obj]);
    let gxx_out = gxx_link_and_run(&gxx, &dir, "nrvo_gxx_bin", &[&drv_obj, &gxx_ref_obj]);
    assert_eq!(
        gpucc_out, gxx_out,
        "NRVO / return-local trace mismatch vs g++ -O2!\ngpucc:\n{gpucc_out}\ng++:\n{gxx_out}"
    );
    assert!(!gpucc_out.contains("9999") && !gpucc_out.contains("8888"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn full_expression_temporary_destruction_and_reference_lifetime_extension_matches_gxx_o2() {
    let test =
        "full_expression_temporary_destruction_and_reference_lifetime_extension_matches_gxx_o2";

    let temp_cpp = r#"
extern "C" void ev_tmp(int code);

struct Temp {
    int val;
    Temp(int v) : val(v) { ev_tmp(1000 + val); }
    ~Temp() { ev_tmp(2000 + val); }
};

int sink(int x) {
    ev_tmp(3000 + x);
    return x;
}

int consume_by_val(Temp t) {
    ev_tmp(4000 + t.val);
    return t.val;
}

int consume_by_cref(const Temp& t) {
    ev_tmp(5000 + t.val);
    return t.val;
}

Temp make_temp(int v) {
    return Temp(v);
}

int run_temp_case(int which) {
    if (which == 0) {
        // Two temporaries in one full-expression statement BEFORE later statements in the block:
        // must destroy ~Temp(2), ~Temp(1) before ev_tmp(901)!
        Temp block_guard(50);
        sink(Temp(1).val + Temp(2).val);
        ev_tmp(901);
        sink(Temp(3).val * 10 + Temp(4).val);
        ev_tmp(902);
        return block_guard.val;
    }
    if (which == 1) {
        // Temporaries in VarDecl initializers (scalar & by-value argument): destroyed at `;`!
        int a = Temp(10).val + Temp(11).val;
        ev_tmp(910);
        int b = consume_by_val(Temp(12)) + consume_by_cref(Temp(13));
        ev_tmp(911);
        return a + b;
    }
    if (which == 2) {
        // Lifetime extension via `const Temp&`, `Temp&&`, and `const auto&`:
        // extended temporaries survive across `ev_tmp(920)` until block exit (reverse order)!
        const Temp& r1 = Temp(21);
        Temp&& r2 = make_temp(22);
        const auto& r3 = Temp(23);
        ev_tmp(920);
        return r1.val + r2.val + r3.val;
    }
    if (which == 3) {
        // Sub-expression temporary `Temp(31)` bound to scalar `const int&` is NOT lifetime-extended:
        // `~Temp(31)` runs at `;`, while `ir` stays valid across `ev_tmp(930)`!
        const int& ir = Temp(31).val + 5;
        ev_tmp(930);
        return ir;
    }
    // `if` condition temporary destroyed before entering branch body, `for` step temporary destroyed each step!
    int acc = 0;
    if (Temp(41).val > 0) {
        ev_tmp(941);
        acc += 10;
    }
    for (int i = 0; i < 2; i += Temp(60 + i).val - (59 + i)) {
        ev_tmp(950 + i);
        acc += 1;
    }
    return acc;
}
"#;

    let gpucc_bytes = compile_to_target(
        &[("temporaries.cpp", temp_cpp)],
        host_target_arch(),
        &SequentialBackend,
    )
    .expect("gpucc-ir compile temporaries.cpp");
    assert!(!gpucc_bytes.is_empty());

    let Some(gxx) = host_gxx_or_skip(test) else {
        return;
    };
    let dir = common::scratch_dir("cxx17_temporaries_diff");
    let gpucc_obj = dir.join("temp_gpucc.o");
    fs::write(&gpucc_obj, &gpucc_bytes).unwrap();
    let gxx_ref_obj = gxx_compile_obj(&gxx, &dir, "temp_gxx", temp_cpp, &["-O2"]);

    let driver_cpp = r#"
#include <cstdio>
#include <vector>
static std::vector<int> g_log;
extern "C" void ev_tmp(int code) { g_log.push_back(code); }
int run_temp_case(int which);
int main() {
    for (int i = 0; i <= 4; ++i) {
        g_log.clear();
        int v = run_temp_case(i);
        std::printf("case %d => %d:", i, v);
        for (int e : g_log) std::printf(" %d", e);
        std::printf("\n");
    }
    return 0;
}
"#;
    let drv_obj = gxx_compile_obj(&gxx, &dir, "temp_drv", driver_cpp, &["-O2"]);

    let gpucc_out = gxx_link_and_run(&gxx, &dir, "temp_gpucc_bin", &[&drv_obj, &gpucc_obj]);
    let gxx_out = gxx_link_and_run(&gxx, &dir, "temp_gxx_bin", &[&drv_obj, &gxx_ref_obj]);
    assert_eq!(
        gpucc_out, gxx_out,
        "Full-expression temporary / lifetime-extension trace mismatch vs g++ -O2!\ngpucc:\n{gpucc_out}\ng++:\n{gxx_out}"
    );
    let _ = fs::remove_dir_all(&dir);
}
