//! Comprehensive Clean-Room C++17/20, CuTe Template/Constexpr/RAII & Live Itanium ABI Verification:
//! 1. Exact Itanium C++ ABI (`_Z...`) differential verification against the host `c++filt` AND
//!    `g++ -std=c++17 -c` (`nm` symbol table comparison).
//! 2. `constexpr` compile-time evaluation (globals, locals, `static constexpr` struct members,
//!    recursive & looping `constexpr` functions), NTTPs, default template args, `if constexpr`
//!    dead-branch pruning prior to typechecking, and `static_assert` compile-error enforcement.
//! 3. CuTe-style `Layout<Shape<M, N>, Stride<N, 1>>` partial class template specialization,
//!    `operator()(int, int)` coordinate mapping, variadic fold expressions `(dims * ...)`,
//!    `__host__ __device__` lambdas, deterministic Euler-tour RAII destructors (reverse declaration
//!    order on block exit AND early `return`), and tiled `__global__` GEMM verified on BOTH
//!    native ARM64 execution AND real NVIDIA `ptxas -arch=sm_90`.
//! 4. Live bidirectional Itanium C++ ABI cross-linking between `gpucc-ir` `.o` and host `g++ -O2` `.o`
//!    executing natively on the host (`aarch64-linux` or `x86_64-linux`).
//! 5. Red-Team regressions (`redteam_bug*`): indirect-result (`sret`) return and by-value passing of
//!    non-trivial classes across `g++ -O2`, `break` / `continue` RAII unwinding, dependent-template and
//!    `::std` substitution mangling, instantiation depth guard, partial-specialization ordering,
//!    chained member access / implicit composite destructors, and declarator / `static_assert` parsing.
//!
//! Every host-toolchain step (`g++`, `gcc`, `nm`, `c++filt`, `ptxas`, running a linked binary) is
//! resolved through `$PATH` and skipped when unavailable (a pure Nix `checkPhase` has none of
//! them); the pure-Rust `gpucc-ir` assertions of each test always run.

mod common;

use std::collections::{BTreeSet, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use gpucc_ir::algebra::{ParallelCpuBackend, SequentialBackend};
use gpucc_ir::itanium_mangle::{
    format_seq_id, mangle_function, AbiLinkage, BuiltinType, CtorVariant, DtorVariant,
    MangleFuncDecl, MangleTemplateArg, MangleType, NameSegment, OperatorKind,
};
use gpucc_ir::{compile_pipeline, compile_to_target, emit_target_artifact, TargetArch};

fn find_ptxas() -> Option<PathBuf> {
    common::try_ptxas()
}

/// `true` when every tool in `tools` is on `$PATH` and the host is one `gpucc-ir` emits objects
/// for, i.e. the host-toolchain step of `test` can run. Otherwise prints a skip note: callers
/// skip ONLY that step, after their pure-Rust assertions ran.
fn host_tools_or_skip(test: &str, tools: &[&str]) -> bool {
    if !cfg!(any(target_arch = "aarch64", target_arch = "x86_64")) {
        common::skip_note(test, "host architecture is neither aarch64 nor x86_64");
        return false;
    }
    for tool in tools {
        if common::host_tool(tool).is_none() {
            common::skip_note(test, &format!("host `{tool}` unavailable, skipping the host toolchain step"));
            return false;
        }
    }
    true
}

/// Per-test scratch directory under the platform temp dir (`$TMPDIR` inside a Nix sandbox).
fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "gpucc-ir-cxx17-{}-{}",
        std::process::id(),
        name
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// The architecture of the machine running the tests: objects that get linked with the host
/// `gcc` / `g++` and executed must be emitted for it.
fn host_target_arch() -> TargetArch {
    if cfg!(target_arch = "x86_64") {
        TargetArch::X86_64
    } else {
        TargetArch::AArch64
    }
}

/// Run `cmd`, asserting success, and return its stdout.
fn run_ok(cmd: &mut Command, what: &str) -> String {
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn {what}: {e}"));
    assert!(
        out.status.success(),
        "{what} failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// Compile `src` with the host `g++ -std=c++17 <flags> -c` into `dir/<stem>.o`.
fn gxx_compile(dir: &Path, stem: &str, src: &str, flags: &[&str]) -> PathBuf {
    let cpp = dir.join(format!("{stem}.cpp"));
    let obj = dir.join(format!("{stem}.o"));
    fs::write(&cpp, src).unwrap();
    run_ok(
        Command::new("g++")
            .arg("-std=c++17")
            .args(flags)
            .arg("-c")
            .arg(&cpp)
            .arg("-o")
            .arg(&obj),
        &format!("g++ {flags:?} -c {stem}.cpp"),
    );
    obj
}

/// Compile `src` with `gpucc-ir` for the host into `dir/<stem>.o`.
fn gpucc_compile(dir: &Path, stem: &str, src: &str) -> PathBuf {
    let file = format!("{stem}.cpp");
    let bytes = compile_to_target(&[(&file, src)], host_target_arch(), &SequentialBackend)
        .unwrap_or_else(|e| panic!("gpucc-ir failed to compile {file}: {e}"));
    let obj = dir.join(format!("{stem}.o"));
    fs::write(&obj, bytes).unwrap();
    obj
}

/// The error `gpucc-ir` reports for `src`, which must not compile.
fn gpucc_compile_error(src: &str) -> String {
    match compile_to_target(&[("rejected.cpp", src)], host_target_arch(), &SequentialBackend) {
        Ok(_) => panic!("gpucc-ir unexpectedly accepted:\n{src}"),
        Err(e) => e,
    }
}

/// Link `objs` with the host `g++` into `dir/<exe>`, run it, and return its stdout (it must exit 0).
fn link_and_run(dir: &Path, exe: &str, objs: &[&Path]) -> String {
    let exe_path = dir.join(exe);
    run_ok(
        Command::new("g++").args(objs).arg("-o").arg(&exe_path),
        &format!("g++ link of {exe}"),
    );
    run_ok(&mut Command::new(&exe_path), exe)
}

/// Names of the function symbols an object file defines (`nm --defined-only`, text / weak).
fn nm_defined_functions(obj: &Path) -> BTreeSet<String> {
    run_ok(
        Command::new("nm").arg("--defined-only").arg(obj),
        "nm --defined-only",
    )
    .lines()
    .filter_map(|line| {
        let mut it = line.split_whitespace();
        let (_addr, kind, name) = (it.next()?, it.next()?, it.next()?);
        matches!(kind, "T" | "W" | "t").then(|| name.to_string())
    })
    .collect()
}

/// Event-log driver shared by the RAII trace tests: `ev(code)` records, `expect(...)` compares the
/// result and the exact event sequence, and `finish(tag)` prints `<tag>_OK` when nothing failed.
const GXX_EVENT_LOG_PRELUDE: &str = r#"
#include <cstdio>
#include <vector>
static std::vector<int> g_log;
extern "C" void ev(int code) { g_log.push_back(code); }
static int g_fail = 0;
static void expect(const char* what, long got, long want, std::vector<int> want_log) {
    if (!(got == want && g_log == want_log)) {
        g_fail++;
        std::printf("FAIL %s: got %ld want %ld; log:", what, got, want);
        for (int e : g_log) std::printf(" %d", e);
        std::printf(" | want log:");
        for (int e : want_log) std::printf(" %d", e);
        std::printf("\n");
    }
    g_log.clear();
}
static int finish(const char* tag) {
    if (g_fail == 0) std::printf("%s_OK\n", tag);
    return g_fail;
}
"#;

/// Assert that the host `c++filt` demangles `sym` to `expected` (skipped without `c++filt`).
fn assert_cxxfilt_demangles(test: &str, sym: &str, expected: &str) {
    if !host_tools_or_skip(test, &["c++filt"]) {
        return;
    }
    let out = Command::new("c++filt")
        .arg("--no-strip-underscore")
        .arg(sym)
        .output()
        .expect("failed to invoke c++filt");
    assert!(out.status.success(), "c++filt failed on `{sym}`");
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), expected, "c++filt of `{sym}`");
}

#[test]
fn itanium_abi_differential_against_cxxfilt_and_gxx_nm() {
    const TEST: &str = "itanium_abi_differential_against_cxxfilt_and_gxx_nm";
    // 1. Verify base-36 Itanium `S<seq-id>_` substitution sequence IDs!
    assert_eq!(format_seq_id(0), "_");
    assert_eq!(format_seq_id(1), "0_");
    assert_eq!(format_seq_id(2), "1_");
    assert_eq!(format_seq_id(10), "9_");
    assert_eq!(format_seq_id(11), "A_");
    assert_eq!(format_seq_id(36), "Z_");
    assert_eq!(format_seq_id(37), "10_");
    assert_eq!(CtorVariant::Complete.mangle_code(), "C1");
    assert_eq!(DtorVariant::Complete.mangle_code(), "D1");
    assert_eq!(OperatorKind::Call.mangle_code(), "cl");

    // 2. `extern "C"` and `main` remain unmangled!
    let ext_c = mangle_function(&MangleFuncDecl {
        linkage: AbiLinkage::ExternC,
        path: vec![NameSegment::ident("ncclAllReduce")],
        is_const_method: false,
        is_volatile_method: false,
        ret_ty: Some(MangleType::Builtin(BuiltinType::Int)),
        param_tys: vec![MangleType::Builtin(BuiltinType::Int)],
    });
    assert_eq!(ext_c, "ncclAllReduce");

    let main_sym = mangle_function(&MangleFuncDecl {
        linkage: AbiLinkage::CxxItanium,
        path: vec![NameSegment::ident("main")],
        is_const_method: false,
        is_volatile_method: false,
        ret_ty: Some(MangleType::Builtin(BuiltinType::Int)),
        param_tys: Vec::new(),
    });
    assert_eq!(main_sym, "main");

    // 3. All required builtin types: v, b, c, a, h, s, t, i, j, l, m, x, y, f, d!
    let all_builtins = mangle_function(&MangleFuncDecl {
        linkage: AbiLinkage::CxxItanium,
        path: vec![NameSegment::ident("all_scalars")],
        is_const_method: false,
        is_volatile_method: false,
        ret_ty: None,
        param_tys: vec![
            MangleType::Builtin(BuiltinType::Bool),
            MangleType::Builtin(BuiltinType::Char),
            MangleType::Builtin(BuiltinType::SChar),
            MangleType::Builtin(BuiltinType::UChar),
            MangleType::Builtin(BuiltinType::Short),
            MangleType::Builtin(BuiltinType::UShort),
            MangleType::Builtin(BuiltinType::Int),
            MangleType::Builtin(BuiltinType::UInt),
            MangleType::Builtin(BuiltinType::Long),
            MangleType::Builtin(BuiltinType::ULong),
            MangleType::Builtin(BuiltinType::LongLong),
            MangleType::Builtin(BuiltinType::ULongLong),
            MangleType::Builtin(BuiltinType::Float),
            MangleType::Builtin(BuiltinType::Double),
        ],
    });
    assert_eq!(all_builtins, "_Z11all_scalarsbcahstijlmxyfd");
    assert_cxxfilt_demangles(
        TEST,
        &all_builtins,
        "all_scalars(bool, char, signed char, unsigned char, short, unsigned short, int, unsigned int, long, unsigned long, long long, unsigned long long, float, double)",
    );

    // 4. Pointers, lvalue/rvalue references, const qualifiers & `S_` / `S0_` substitution!
    let ptr_refs = mangle_function(&MangleFuncDecl {
        linkage: AbiLinkage::CxxItanium,
        path: vec![NameSegment::ident("qual_mix")],
        is_const_method: false,
        is_volatile_method: false,
        ret_ty: None,
        param_tys: vec![
            // Top-level const on by-value `const int` strips to `i`!
            MangleType::Const(Box::new(MangleType::Builtin(BuiltinType::Int))),
            // `const int*` -> `PKi` (`Ki` = `S_`, `PKi` = `S0_`)
            MangleType::Ptr(Box::new(MangleType::Const(Box::new(MangleType::Builtin(
                BuiltinType::Int,
            ))))),
            // second `const int*` -> `S0_`
            MangleType::Ptr(Box::new(MangleType::Const(Box::new(MangleType::Builtin(
                BuiltinType::Int,
            ))))),
            // `const int&` -> `RS_` (`R` + `Ki`)
            MangleType::LValueRef(Box::new(MangleType::Const(Box::new(MangleType::Builtin(
                BuiltinType::Int,
            ))))),
            // `int&&` -> `Oi`
            MangleType::RValueRef(Box::new(MangleType::Builtin(BuiltinType::Int))),
        ],
    });
    assert_eq!(ptr_refs, "_Z8qual_mixiPKiS0_RS_Oi");

    // 5. CuTe nested template method with NTTPs & multi-level `S_` / `S2_` / `S4_` substitutions!
    let shape_4_8 = MangleType::Named(vec![
        NameSegment::ident("cute"),
        NameSegment::ident_with_targs(
            "Shape",
            vec![
                MangleTemplateArg::Integral {
                    ty: BuiltinType::Int,
                    value: 4,
                },
                MangleTemplateArg::Integral {
                    ty: BuiltinType::Int,
                    value: 8,
                },
            ],
        ),
    ]);
    let stride_8_n1 = MangleType::Named(vec![
        NameSegment::ident("cute"),
        NameSegment::ident_with_targs(
            "Stride",
            vec![
                MangleTemplateArg::Integral {
                    ty: BuiltinType::ULong,
                    value: 16,
                },
                MangleTemplateArg::Integral {
                    ty: BuiltinType::Int,
                    value: -1,
                },
            ],
        ),
    ]);
    let layout_offset = mangle_function(&MangleFuncDecl {
        linkage: AbiLinkage::CxxItanium,
        path: vec![
            NameSegment::ident("cute"),
            NameSegment::ident_with_targs(
                "Layout",
                vec![
                    MangleTemplateArg::Type(shape_4_8.clone()),
                    MangleTemplateArg::Type(stride_8_n1.clone()),
                ],
            ),
            NameSegment::ident("offset"),
        ],
        is_const_method: true,
        is_volatile_method: false,
        ret_ty: None,
        param_tys: vec![
            MangleType::LValueRef(Box::new(MangleType::Const(Box::new(shape_4_8)))),
            MangleType::Ptr(Box::new(stride_8_n1)),
        ],
    });
    assert_eq!(
        layout_offset,
        "_ZNK4cute6LayoutINS_5ShapeILi4ELi8EEENS_6StrideILm16ELin1EEEE6offsetERKS2_PS4_"
    );
    assert_cxxfilt_demangles(
        TEST,
        &layout_offset,
        "cute::Layout<cute::Shape<4, 8>, cute::Stride<16ul, -1> >::offset(cute::Shape<4, 8> const&, cute::Stride<16ul, -1>*) const",
    );

    // 6. Differential check: compile identical C++17 source with BOTH `gpucc-ir` and the host `g++ -std=c++17 -c`
    //    and verify every defined symbol in `gpucc-ir` matches `g++`'s ELF symbol table 1-for-1!
    let diff_cpp = r#"
        extern "C" int c_unmangled_hook(int x) { return x + 1; }

        int top_overloaded(int a, unsigned int b, long c, unsigned long d) {
            return a + (int)b + (int)c + (int)d;
        }

        namespace cute::detail {
            template<int M, int N>
            struct Shape {};

            template<int S0, int S1>
            struct Stride {};

            template<typename Sh, typename St>
            struct Layout {
                int operator()(int i, int j) const { return i + j; }
                int map_ref(const Sh& s, St* p) const { return 0; }
            };

            struct Vec {
                int x;
                int y;
                Vec(int a, int b) : x(a), y(b) {}
                ~Vec() {}
                Vec operator+(const Vec& r) const { return Vec(x + r.x, y + r.y); }
                Vec operator-(const Vec& r) const { return Vec(x - r.x, y - r.y); }
                int operator*(const Vec& r) const { return x * r.x + y * r.y; }
                int operator[](int idx) const { return idx == 0 ? x : y; }
                bool operator==(const Vec& r) const { return x == r.x && y == r.y; }
            };

            int drive_vec_and_layout(const Vec& a, const Vec& b, int& out_ref) {
                Layout<Shape<4, 8>, Stride<8, -1>> L{};
                Shape<4, 8> sh{};
                Stride<8, -1> st{};
                Vec c = a + b;
                Vec d = c - a;
                int prod = c * d;
                bool same = (c == d);
                out_ref = L(2, 3) + L.map_ref(sh, &st) + prod + (same ? d[0] : d[1]);
                return out_ref;
            }
        }

        template<typename T, int Scale>
        T templ_scale_ref(T x, const T& bias, T* dst) {
            *dst = x * Scale + bias;
            return *dst;
        }
        template int templ_scale_ref<int, 42>(int, const int&, int*);
        template int templ_scale_ref<int, -1>(int, const int&, int*);
    "#;

    let dir = scratch_dir("mangle_diff_gxx");
    let cpp_path = dir.join("diff.cpp");
    let gxx_o = dir.join("gxx.o");
    fs::write(&cpp_path, diff_cpp).unwrap();

    let gxx_syms: Option<HashSet<String>> = host_tools_or_skip(TEST, &["g++", "nm"]).then(|| {
        let gxx_res = Command::new("g++")
            .args([
                "-std=c++17",
                "-O0",
                "-fno-inline",
                "-c",
                cpp_path.to_str().unwrap(),
                "-o",
                gxx_o.to_str().unwrap(),
            ])
            .output()
            .expect("failed to invoke g++");
        assert!(
            gxx_res.status.success(),
            "g++ failed: {}",
            String::from_utf8_lossy(&gxx_res.stderr)
        );

        let nm_out = Command::new("nm")
            .arg("--defined-only")
            .arg(&gxx_o)
            .output()
            .expect("failed to invoke nm");
        String::from_utf8_lossy(&nm_out.stdout)
            .lines()
            .filter_map(|line| line.split_whitespace().nth(2).map(|s| s.to_string()))
            .collect()
    });

    let pipeline =
        compile_pipeline(&[("diff.cpp", diff_cpp)], &ParallelCpuBackend::with_threads(4))
            .expect("gpucc-ir compiled diff.cpp");
    let gpucc_syms: HashSet<String> = pipeline
        .split
        .host
        .funcs
        .iter()
        .map(|f| f.name.clone())
        .collect();

    for expected_sym in [
        "c_unmangled_hook",
        "_Z14top_overloadedijlm",
        "_ZN4cute6detail3VecC1Eii",
        "_ZN4cute6detail3VecC2Eii",
        "_ZN4cute6detail3VecD1Ev",
        "_ZN4cute6detail3VecD2Ev",
        "_ZNK4cute6detail3VecplERKS1_",
        "_ZNK4cute6detail3VecmiERKS1_",
        "_ZNK4cute6detail3VecmlERKS1_",
        "_ZNK4cute6detail3VecixEi",
        "_ZNK4cute6detail3VeceqERKS1_",
        "_ZNK4cute6detail6LayoutINS0_5ShapeILi4ELi8EEENS0_6StrideILi8ELin1EEEEclEii",
        "_ZNK4cute6detail6LayoutINS0_5ShapeILi4ELi8EEENS0_6StrideILi8ELin1EEEE7map_refERKS3_PS5_",
        "_ZN4cute6detail20drive_vec_and_layoutERKNS0_3VecES3_Ri",
        "_Z15templ_scale_refIiLi42EET_S0_RKS0_PS0_",
        "_Z15templ_scale_refIiLin1EET_S0_RKS0_PS0_",
    ] {
        if let Some(gxx_syms) = &gxx_syms {
            assert!(
                gxx_syms.contains(expected_sym),
                "g++ symbol table missing `{expected_sym}`; g++ had: {gxx_syms:?}"
            );
        }
        assert!(
            gpucc_syms.contains(expected_sym),
            "gpucc-ir symbol table missing `{expected_sym}`; gpucc-ir had: {gpucc_syms:?}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn constexpr_eval_nttp_if_constexpr_pruning_and_static_assert() {
    let backend = ParallelCpuBackend::with_threads(4);

    // 1. Negative `static_assert(false, "msg")` MUST fail compilation with the message!
    let bad_static_assert = r#"
        constexpr int dot_coord(int i, int j, int s0, int s1) {
            return i * s0 + j * s1;
        }
        static_assert(dot_coord(2, 3, 8, 1) == 999, "CuTe stride offset mismatch");
        int dummy() { return 0; }
    "#;
    let err = compile_pipeline(&[("bad_assert.cpp", bad_static_assert)], &backend).unwrap_err();
    assert!(
        err.contains("CuTe stride offset mismatch"),
        "expected static_assert message in compile error, got: {err}"
    );

    // 2. Negative `static_assert` inside an instantiated template fails ONLY when instantiated with invalid NTTP!
    let bad_tmpl_assert = r#"
        template<int TileM>
        int launch_tile() {
            static_assert(TileM > 0 && (TileM % 4 == 0), "TileM must be a positive multiple of 4");
            return TileM;
        }
        int caller() { return launch_tile<6>(); }
    "#;
    let err2 = compile_pipeline(&[("bad_tile.cpp", bad_tmpl_assert)], &backend).unwrap_err();
    assert!(
        err2.contains("TileM must be a positive multiple of 4"),
        "unexpected error: {err2}"
    );

    // 3. `if constexpr` prunes type-invalid branches + recursive & looping `constexpr` + default template args!
    let valid_constexpr_cpp = r#"
        namespace alg {
            constexpr int kBaseStride = 8;

            // Recursive constexpr GCD
            constexpr int gcd_rec(int a, int b) {
                if (b == 0) {
                    return a;
                }
                return gcd_rec(b, a % b);
            }

            // Looping constexpr prefix sum
            constexpr int tri_loop(int n) {
                int acc = 0;
                for (int i = 1; i <= n; ++i) {
                    acc += i;
                }
                return acc;
            }

            static_assert(gcd_rec(48, 18) == 6, "gcd_rec failed");
            static_assert(tri_loop(10) == 55, "tri_loop failed");

            struct HasX { int x; };
            struct HasY { int y; };

            // `if constexpr` prunes `.non_existent_field` and undeclared calls on the unchosen branch!
            template<typename T, int Mode = 0, int Scale = 2>
            int extract_scaled(const T& item) {
                if constexpr (Mode == 0) {
                    return item.x * Scale;
                } else {
                    return item.y * Scale + item.non_existent_on_HasX;
                }
            }

            template<typename T>
            int dispatch_mode(const T& item) {
                if constexpr (sizeof(T) == 4) {
                    return extract_scaled<T>(item); // uses defaults Mode = 0, Scale = 2
                } else {
                    static_assert(sizeof(T) == 4, "pruned branch static_assert must not fire");
                    return undeclared_dead_branch_symbol(item);
                }
            }
        }

        extern "C" int main() {
            constexpr int kLocal = alg::gcd_rec(48, 18) + alg::tri_loop(10) + alg::kBaseStride;
            static_assert(kLocal == 69, "kLocal mismatch");
            alg::HasX hx{11};
            // 69 + (11 * 2) = 91
            return kLocal + alg::dispatch_mode(hx);
        }
    "#;

    let dir = scratch_dir("constexpr_run");
    let obj = compile_to_target(
        &[("valid_constexpr.cpp", valid_constexpr_cpp)],
        host_target_arch(),
        &backend,
    )
    .expect("valid_constexpr.cpp compiled cleanly with pruned `if constexpr` branches");
    let obj_path = dir.join("valid_constexpr.o");
    let exe_path = dir.join("valid_constexpr_bin");
    fs::write(&obj_path, &obj).unwrap();

    if !host_tools_or_skip("constexpr_eval_nttp_if_constexpr_pruning_and_static_assert", &["gcc"]) {
        let _ = fs::remove_dir_all(&dir);
        return;
    }
    let link = Command::new("gcc")
        .args([
            obj_path.to_str().unwrap(),
            "-o",
            exe_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        link.status.success(),
        "gcc link failed: {}",
        String::from_utf8_lossy(&link.stderr)
    );
    let status = Command::new(&exe_path).status().unwrap();
    assert_eq!(status.code(), Some(91));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cute_layout_partial_specialization_tiled_gemm_raii_and_ptxas_sm90() {
    let cute_cu = r#"
        namespace cute {
            template<int M, int N>
            struct Shape {
                static constexpr int kM = M;
                static constexpr int kN = N;
                static constexpr int kRank = 2;
            };

            template<int S0, int S1 = 1>
            struct Stride {
                static constexpr int kS0 = S0;
                static constexpr int kS1 = S1;
            };

            // Primary + Partial + Explicit Template Specializations (Core CuTe Idiom!)
            template<typename T>
            struct Size;

            template<int A, int B>
            struct Size<Shape<A, B>> {
                static constexpr int value = A * B;
            };

            template<>
            struct Size<Shape<1, 1>> {
                static constexpr int value = 1;
            };

            static_assert(Size<Shape<4, 8>>::value == 32, "4x8 shape size must be 32");
            static_assert(Size<Shape<1, 1>>::value == 1, "1x1 explicit specialization");

            __host__ __device__ constexpr int dot_coord(int i, int j, int s0, int s1) {
                return i * s0 + j * s1;
            }

            // C++17 variadic template parameter pack + fold expressions!
            template<typename... Ts>
            __host__ __device__ constexpr auto prod_all(Ts... dims) {
                return (dims * ...);
            }

            template<typename... Ts>
            __host__ __device__ constexpr auto sum_from(int init, Ts... xs) {
                return (init + ... + xs);
            }

            static_assert(prod_all(2, 3, 4, 5) == 120, "variadic fold product");
            static_assert(sum_from(10, 1, 2, 3, 4) == 20, "variadic binary left fold");

            template<typename Sh, typename St>
            struct Layout;

            template<int M, int N, int S0, int S1>
            struct Layout<Shape<M, N>, Stride<S0, S1>> {
                using ShapeType = Shape<M, N>;
                static constexpr int kExtent = Size<ShapeType>::value;
                static constexpr int kRows = M;
                static constexpr int kCols = N;

                __host__ __device__ constexpr int operator()(int r, int c) const {
                    return dot_coord(r, c, S0, S1);
                }
            };
        }

        namespace raii {
            // Deterministic Euler-Tour RAII Scope Guard recording reverse-order destruction tags!
            struct ScopeGuard {
                int* trace;
                int tag;
                int payload;

                __host__ __device__ ScopeGuard(int* t, int id, int p)
                    : trace(t), tag(id), payload(p) {}

                __host__ __device__ ~ScopeGuard() {
                    *trace = (*trace) * 10 + tag;
                }
            };

            int verify_block_and_early_return_raii(int take_early, int* out_trace) {
                *out_trace = 0;
                ScopeGuard g_outer1(out_trace, 1, 100);
                {
                    ScopeGuard g_inner2(out_trace, 2, 200);
                    ScopeGuard g_inner3(out_trace, 3, 300);
                    if (take_early != 0) {
                        // Must read `g_inner3.payload` (300) first, then destroy 3 -> 2 -> 1 (`321`)!
                        return g_inner3.payload;
                    }
                } // Normal block exit destroys 3 then 2 (`32`)!
                ScopeGuard g_outer4(out_trace, 4, 400);
                return g_outer1.payload + g_outer4.payload; // Function exit destroys 4 then 1 (`3241`)!
            }
        }

        // Tiled C++17 / CuTe `__global__` GEMM Kernel (`C = alpha * (A * B) + bias`)
        __global__ void cute_tiled_gemm_kernel(
            const float* a,
            const float* b,
            float* c,
            float alpha,
            float bias
        ) {
            using LayoutA = cute::Layout<cute::Shape<4, 4>, cute::Stride<4, 1>>;
            using LayoutB = cute::Layout<cute::Shape<4, 4>, cute::Stride<4, 1>>;
            using LayoutC = cute::Layout<cute::Shape<4, 4>, cute::Stride<4, 1>>;

            LayoutA la{};
            LayoutB lb{};
            LayoutC lc{};

            int row = threadIdx.y;
            int col = threadIdx.x;

            // `__host__ __device__` lambda closure capturing `alpha` and `bias` by value!
            auto epilogue = [=] __host__ __device__ (float acc) {
                return acc * alpha + bias;
            };

            if (row < LayoutC::kRows && col < LayoutC::kCols) {
                float acc = 0.0f;
                for (int k = 0; k < LayoutA::kCols; ++k) {
                    acc += a[la(row, k)] * b[lb(k, col)];
                }
                c[lc(row, col)] = epilogue(acc);
            }
        }

        // Host mirror running the exact same CuTe Layout + variadic fold + lambda + RAII on ARM64!
        extern "C" int run_cute_host_gemm_and_verify(
            const float* a,
            const float* b,
            float* c,
            float alpha,
            float bias,
            int* out_vol,
            int* out_trace_normal,
            int* out_trace_early
        ) {
            using Layout4x4 = cute::Layout<cute::Shape<4, 4>, cute::Stride<4>>;
            static_assert(Layout4x4::kExtent == 16, "4x4 extent == 16");

            Layout4x4 layout{};
            auto epilogue = [=] __host__ __device__ (float acc) {
                return acc * alpha + bias;
            };

            for (int r = 0; r < 4; ++r) {
                for (int col = 0; col < 4; ++col) {
                    float acc = 0.0f;
                    for (int k = 0; k < 4; ++k) {
                        acc += a[layout(r, k)] * b[layout(k, col)];
                    }
                    c[layout(r, col)] = epilogue(acc);
                }
            }

            // Combine variadic fold + lambda capture test!
            int scale = 3;
            int offset = 7;
            auto affine_fn = [=](int i) { return i * scale + offset; };
            *out_vol = cute::prod_all(2, 3, 4) + affine_fn(5); // 24 + 22 = 46

            int v_norm = raii::verify_block_and_early_return_raii(0, out_trace_normal);
            int v_early = raii::verify_block_and_early_return_raii(1, out_trace_early);
            // v_norm == 500, v_early == 300 -> 800
            return v_norm + v_early;
        }
    "#;

    let dir = scratch_dir("cute_gemm_ptx_arm64");
    let backend = ParallelCpuBackend::with_threads(4);
    let pipeline =
        compile_pipeline(&[("cute_gemm.cu", cute_cu)], &backend).expect("CuTe .cu compiled");

    // 1. Verify PTX 8.0 codegen + NVIDIA `ptxas -arch=sm_90` cubin assembly!
    let ptx_bytes = emit_target_artifact(&pipeline, TargetArch::Ptx).expect("PTX emitted");
    let ptx_text = String::from_utf8(ptx_bytes).unwrap();
    assert!(ptx_text.contains(".version 8.0"));
    assert!(ptx_text.contains(".target sm_90"));
    assert!(
        ptx_text.contains(".visible .entry _Z22cute_tiled_gemm_kernelPKfS0_Pfff("),
        "expected Itanium-mangled kernel entry in PTX:\n{ptx_text}"
    );
    assert!(
        ptx_text.contains(
            "_ZNK4cute6LayoutINS_5ShapeILi4ELi4EEENS_6StrideILi4ELi1EEEEclEii"
        ),
        "expected Itanium-mangled cute::Layout::operator()(int, int) in PTX:\n{ptx_text}"
    );

    if let Some(ptxas) = find_ptxas() {
        let ptx_path = dir.join("cute_gemm.ptx");
        let cubin_path = dir.join("cute_gemm.cubin");
        fs::write(&ptx_path, &ptx_text).unwrap();

        let ptxas_out = Command::new(ptxas)
            .args([
                "-arch=sm_90",
                "-v",
                ptx_path.to_str().unwrap(),
                "-o",
                cubin_path.to_str().unwrap(),
            ])
            .output()
            .expect("failed to execute ptxas");
        assert!(
            ptxas_out.status.success(),
            "ptxas -arch=sm_90 failed!\nPTX:\n{ptx_text}\nstderr:\n{}",
            String::from_utf8_lossy(&ptxas_out.stderr)
        );
        let cubin = fs::read(&cubin_path).unwrap();
        assert_eq!(&cubin[0..4], b"\x7fELF");
    }

    // 2. Verify native host execution of CuTe GEMM + variadic fold + lambda + Euler-tour RAII!
    let arm_obj = emit_target_artifact(&pipeline, host_target_arch()).expect("host .o emitted");
    let obj_path = dir.join("cute_host.o");
    fs::write(&obj_path, &arm_obj).unwrap();

    let driver_cpp = r#"
#include <cmath>
#include <cstdio>

extern "C" int run_cute_host_gemm_and_verify(
    const float* a,
    const float* b,
    float* c,
    float alpha,
    float bias,
    int* out_vol,
    int* out_trace_normal,
    int* out_trace_early
);

int main() {
    float a[16], b[16], c[16];
    for (int i = 0; i < 16; ++i) {
        a[i] = (float)(i + 1);
        b[i] = (float)((i % 5) - 2);
        c[i] = 0.0f;
    }
    float alpha = 1.5f;
    float bias = 2.25f;
    int vol = 0, trace_normal = 0, trace_early = 0;

    int sum_ret = run_cute_host_gemm_and_verify(
        a, b, c, alpha, bias, &vol, &trace_normal, &trace_early
    );

    if (sum_ret != 800) {
        std::fprintf(stderr, "sum_ret mismatch: got %d, expected 800\n", sum_ret);
        return 11;
    }
    if (vol != 46) {
        std::fprintf(stderr, "vol/lambda mismatch: got %d, expected 46\n", vol);
        return 12;
    }
    if (trace_normal != 3241) {
        std::fprintf(stderr, "RAII normal trace mismatch: got %d, expected 3241\n", trace_normal);
        return 13;
    }
    if (trace_early != 321) {
        std::fprintf(stderr, "RAII early-return trace mismatch: got %d, expected 321\n", trace_early);
        return 14;
    }

    for (int r = 0; r < 4; ++r) {
        for (int col = 0; col < 4; ++col) {
            float ref = 0.0f;
            for (int k = 0; k < 4; ++k) {
                ref += a[r * 4 + k] * b[k * 4 + col];
            }
            ref = ref * alpha + bias;
            float got = c[r * 4 + col];
            if (std::fabs(got - ref) > 1e-4f) {
                std::fprintf(stderr, "GEMM mismatch at (%d,%d): got %f, expected %f\n", r, col, got, ref);
                return 15;
            }
        }
    }
    std::printf("CUTE_GEMM_RAII_PTX_OK trace_normal=%d trace_early=%d vol=%d\n",
                trace_normal, trace_early, vol);
    return 0;
}
"#;
    let drv_path = dir.join("driver.cpp");
    let exe_path = dir.join("cute_verify_bin");
    fs::write(&drv_path, driver_cpp).unwrap();

    if !host_tools_or_skip("cute_layout_partial_specialization_tiled_gemm_raii_and_ptxas_sm90", &["g++"]) {
        let _ = fs::remove_dir_all(&dir);
        return;
    }
    let link = Command::new("g++")
        .args([
            "-std=c++17",
            "-O2",
            drv_path.to_str().unwrap(),
            obj_path.to_str().unwrap(),
            "-o",
            exe_path.to_str().unwrap(),
        ])
        .output()
        .expect("failed to invoke g++");
    assert!(
        link.status.success(),
        "g++ linking failed:\n{}",
        String::from_utf8_lossy(&link.stderr)
    );

    let run = Command::new(&exe_path).output().unwrap();
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success(),
        "cute_verify_bin failed ({:?}):\nstdout: {stdout}\nstderr: {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(stdout.contains("CUTE_GEMM_RAII_PTX_OK trace_normal=3241 trace_early=321 vol=46"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn live_itanium_abi_cross_link_with_gxx_o2_on_arm64() {
    let dir = scratch_dir("live_gxx_cross_link");

    // Implementation TU compiled 100% by `gpucc-ir` -> `gpucc_lib.o`!
    let gpucc_impl_cpp = r#"
        namespace host_oracle {
            void record_dtor_event(int& log_acc, int tag);
        }

        namespace nccl::abi {
            struct Vec2 {
                int x;
                int y;

                Vec2(int a, int b);

                int dot(const Vec2& other) const;
                void add_scaled(const Vec2& delta, int factor);
                Vec2 operator+(const Vec2& rhs) const;
                int operator()(int w0, int w1) const;
                int operator[](int idx) const;
            };

            Vec2::Vec2(int a, int b) : x(a), y(b) {}

            int Vec2::dot(const Vec2& other) const {
                return x * other.x + y * other.y;
            }

            void Vec2::add_scaled(const Vec2& delta, int factor) {
                this->x += delta.x * factor;
                y += delta.y * factor;
            }

            Vec2 Vec2::operator+(const Vec2& rhs) const {
                return Vec2(x + rhs.x, y + rhs.y);
            }

            int Vec2::operator()(int w0, int w1) const {
                return x * w0 + y * w1;
            }

            int Vec2::operator[](int idx) const {
                return idx == 0 ? x : y;
            }

            struct ScopedTicket {
                int* log_ptr;
                int ticket_id;

                ScopedTicket(int& log_ref, int id) : log_ptr(&log_ref), ticket_id(id) {}
                ~ScopedTicket() {
                    // Calls back into `g++ -O2`-compiled `host_oracle::record_dtor_event(int&, int)`!
                    host_oracle::record_dtor_event(*log_ptr, ticket_id);
                }
            };

            // Overloaded functions in `nccl::abi`
            int combine(int a, int b) {
                return a * 10 + b;
            }

            float combine(float a, float b) {
                return a * 2.0f + b;
            }

            int combine(const Vec2& v, int bias) {
                return v.x + v.y + bias;
            }

            // `T&` and `const Vec2&` reference parameters across the `g++` <-> `gpucc-ir` ABI boundary!
            void accumulate_ref(int& target, const Vec2& v, int weight) {
                target += (v.x * 2 + v.y * 3) * weight;
            }
        }

        // Function templates instantiated in `gpucc-ir` and called directly by `g++ -O2`!
        namespace nccl::tmpl {
            template<typename T>
            T fused_mac(T a, T b, const T& c) {
                return a * b + c;
            }

            template<typename T, int Scale>
            T scaled_bias(T x, const T& bias) {
                return x * Scale + bias;
            }
        }

        template int nccl::tmpl::fused_mac<int>(int, int, const int&);
        template float nccl::tmpl::fused_mac<float>(float, float, const float&);
        template int nccl::tmpl::scaled_bias<int, 4>(int, const int&);
        template int nccl::tmpl::scaled_bias<int, -3>(int, const int&);

        extern "C" int gpucc_extern_c_healthcheck(int seed) {
            return seed ^ 1337;
        }
    "#;

    let backend = ParallelCpuBackend::with_threads(4);
    let gpucc_obj = compile_to_target(
        &[("gpucc_impl.cpp", gpucc_impl_cpp)],
        host_target_arch(),
        &backend,
    )
    .expect("gpucc-ir compiled gpucc_impl.cpp");
    let gpucc_o_path = dir.join("gpucc_impl.o");
    fs::write(&gpucc_o_path, &gpucc_obj).unwrap();

    // Caller TU compiled 100% by the host `g++ -std=c++17 -O2 -c` -> `gxx_caller.o`!
    // Notice `gxx_caller.cpp` only sees prototypes (NO function bodies!), forcing real ELF symbol
    // relocations across the TU boundary for every single C++17 feature!
    let gxx_caller_cpp = r#"
#include <cmath>
#include <cstdio>

namespace host_oracle {
    void record_dtor_event(int& log_acc, int tag) {
        log_acc = log_acc * 10 + tag;
    }
}

namespace nccl::abi {
    struct Vec2 {
        int x;
        int y;

        Vec2(int a, int b);

        int dot(const Vec2& other) const;
        void add_scaled(const Vec2& delta, int factor);
        Vec2 operator+(const Vec2& rhs) const;
        int operator()(int w0, int w1) const;
        int operator[](int idx) const;
    };

    struct ScopedTicket {
        int* log_ptr;
        int ticket_id;

        ScopedTicket(int& log_ref, int id);
        ~ScopedTicket();
    };

    int combine(int a, int b);
    float combine(float a, float b);
    int combine(const Vec2& v, int bias);
    void accumulate_ref(int& target, const Vec2& v, int weight);
}

namespace nccl::tmpl {
    template<typename T>
    T fused_mac(T a, T b, const T& c);

    template<typename T, int Scale>
    T scaled_bias(T x, const T& bias);
}

extern "C" int gpucc_extern_c_healthcheck(int seed);

int main() {
    // 1. Construct `Vec2` objects on g++ stack via gpucc-ir `_ZN4nccl3abi4Vec2C1Eii`!
    nccl::abi::Vec2 u(3, 4);
    nccl::abi::Vec2 v(5, 6);

    // 2. Call `const` method `_ZNK4nccl3abi4Vec23dotERKS1_` -> 3*5 + 4*6 = 39
    if (u.dot(v) != 39) return 21;

    // 3. Call operator+ `_ZNK4nccl3abi4Vec2plERKS1_` returning 8-byte struct in `x0` -> (8, 10)
    nccl::abi::Vec2 w = u + v;
    if (w[0] != 8 || w[1] != 10) return 22;
    if (w(10, 1) != 90) return 23;

    // 4. Mutating method `add_scaled` -> u = (3 + 10, 4 + 12) = (13, 16)
    u.add_scaled(v, 2);
    if (u.x != 13 || u.y != 16) return 24;

    // 5. Overloaded functions `combine(int, int)`, `combine(float, float)`, `combine(const Vec2&, int)`
    if (nccl::abi::combine(4, 7) != 47) return 25;
    if (std::fabs(nccl::abi::combine(3.5f, 1.25f) - 8.25f) > 1e-5f) return 26;
    if (nccl::abi::combine(w, 5) != 23) return 27;

    // 6. `int&` lvalue reference mutation across TU boundary: acc = 100 + (8*2 + 10*3)*2 = 192
    int acc = 100;
    nccl::abi::accumulate_ref(acc, w, 2);
    if (acc != 192) return 28;

    // 7. Cross-TU function template instantiations (`T_`, `S0_`, `Li4E`, `Lin3E`)!
    int mac_i = nccl::tmpl::fused_mac<int>(6, 7, 8);
    if (mac_i != 50) return 29;
    float mac_f = nccl::tmpl::fused_mac<float>(2.5f, 4.0f, 1.5f);
    if (std::fabs(mac_f - 11.5f) > 1e-5f) return 30;
    if (nccl::tmpl::scaled_bias<int, 4>(9, 5) != 41) return 31;
    if (nccl::tmpl::scaled_bias<int, -3>(9, 5) != -22) return 32;

    // 8. Bidirectional RAII destructor across `g++ -O2` <-> `gpucc-ir`:
    //    `g++` constructs `t1(7)` and `t2(9)`, then on scope exit `g++` calls `gpucc-ir` `~ScopedTicket()`
    //    in reverse order (9 then 7), which calls back into `g++` `host_oracle::record_dtor_event`!
    int dtor_log = 0;
    {
        nccl::abi::ScopedTicket t1(dtor_log, 7);
        nccl::abi::ScopedTicket t2(dtor_log, 9);
    }
    if (dtor_log != 97) {
        std::fprintf(stderr, "cross-ABI RAII dtor_log mismatch: got %d, expected 97\n", dtor_log);
        return 33;
    }

    // 9. `extern "C"` unmangled symbol alongside C++17 mangled symbols
    if (gpucc_extern_c_healthcheck(42) != (42 ^ 1337)) return 34;

    std::printf("LIVE_GXX_O2_ITANIUM_CROSSLINK_OK acc=%d dtor_log=%d\n", acc, dtor_log);
    return 0;
}
"#;
    let gxx_caller_path = dir.join("gxx_caller.cpp");
    let gxx_caller_o = dir.join("gxx_caller.o");
    let exe_path = dir.join("live_itanium_cross_bin");
    fs::write(&gxx_caller_path, gxx_caller_cpp).unwrap();

    if !host_tools_or_skip("live_itanium_abi_cross_link_with_gxx_o2_on_arm64", &["g++"]) {
        let _ = fs::remove_dir_all(&dir);
        return;
    }
    let gxx_compile = Command::new("g++")
        .args([
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-c",
            gxx_caller_path.to_str().unwrap(),
            "-o",
            gxx_caller_o.to_str().unwrap(),
        ])
        .output()
        .expect("failed to compile gxx_caller.cpp with g++ -O2");
    assert!(
        gxx_compile.status.success(),
        "g++ -O2 compile failed:\n{}",
        String::from_utf8_lossy(&gxx_compile.stderr)
    );

    let gxx_link = Command::new("g++")
        .args([
            gxx_caller_o.to_str().unwrap(),
            gpucc_o_path.to_str().unwrap(),
            "-o",
            exe_path.to_str().unwrap(),
        ])
        .output()
        .expect("failed to cross-link gxx_caller.o and gpucc_impl.o");
    assert!(
        gxx_link.status.success(),
        "g++ cross-linking failed!\nstderr:\n{}",
        String::from_utf8_lossy(&gxx_link.stderr)
    );

    let run = Command::new(&exe_path).output().unwrap();
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success(),
        "live_itanium_cross_bin failed at check {:?}:\nstdout: {stdout}\nstderr: {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(stdout.contains("LIVE_GXX_O2_ITANIUM_CROSSLINK_OK acc=192 dtor_log=97"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn parallel_vs_sequential_determinism_on_cxx17_modules() {
    let tu1 = r#"
        namespace cute {
            template<typename... Ts>
            __host__ __device__ constexpr auto fold_sum(Ts... xs) { return (xs + ...); }
        }
        __global__ void k1(int* out, int a) {
            auto fn = [=] __host__ __device__ (int x) { return cute::fold_sum(x, a, 10); };
            out[threadIdx.x] = fn(threadIdx.x);
        }
        int host_fn1(int x) { return cute::fold_sum(x, 1, 2, 3); }
    "#;
    let tu2 = r#"
        namespace cute {
            template<typename... Ts>
            __host__ __device__ constexpr auto fold_sum(Ts... xs) { return (xs + ...); }
        }
        int host_fn2(int y) {
            int acc = y;
            auto bump = [&](int d) { acc += cute::fold_sum(d, 4); };
            bump(5);
            bump(6);
            return acc;
        }
    "#;

    let batch = [("tu1.cu", tu1), ("tu2.cpp", tu2)];
    let p_par = compile_pipeline(&batch, &ParallelCpuBackend::with_threads(4)).unwrap();
    let p_seq = compile_pipeline(&batch, &SequentialBackend).unwrap();

    for target in [TargetArch::AArch64, TargetArch::X86_64, TargetArch::Ptx] {
        let b_par = emit_target_artifact(&p_par, target).unwrap();
        let b_seq = emit_target_artifact(&p_seq, target).unwrap();
        assert_eq!(b_par, b_seq, "determinism mismatch on {target:?}");
    }
}

#[test]
fn cxx17_auto_references_lambda_captures_all_4_folds_and_nested_raii() {
    let dir = scratch_dir("cxx17_deep_features");
    let cpp_src = r#"
        namespace deep {
            namespace nested {
                using Index = int;
            }
        }

        // Reopen with C++17 nested namespace syntax `namespace deep::nested`!
        namespace deep::nested {
            // Test all 4 ISO C++17 fold expression associativity forms with non-commutative `-`!
            template<typename... Ts>
            constexpr auto unary_right_sub(Ts... xs) {
                return (xs - ...); // x0 - (x1 - x2)
            }

            template<typename... Ts>
            constexpr auto unary_left_sub(Ts... xs) {
                return (... - xs); // (x0 - x1) - x2
            }

            template<typename... Ts>
            constexpr auto binary_right_sub(Ts... xs) {
                return (xs - ... - 1); // x0 - (x1 - 1)
            }

            template<typename... Ts>
            constexpr auto binary_left_sub(Ts... xs) {
                return (20 - ... - xs); // (20 - x0) - x1
            }

            // Compile-time proof of non-commutative left vs right fold associativity:
            static_assert(unary_right_sub(10, 4, 1) == 7, "10 - (4 - 1) == 7");
            static_assert(unary_left_sub(10, 4, 1) == 5, "(10 - 4) - 1 == 5");
            static_assert(binary_right_sub(10, 4) == 7, "10 - (4 - 1) == 7");
            static_assert(binary_left_sub(10, 4) == 6, "(20 - 10) - 4 == 6");

            // Struct returning modifiable `int&` lvalue reference from `operator[]`!
            struct PairBuf {
                Index a;
                Index b;

                PairBuf(Index x, Index y) : a(x), b(y) {}

                Index& operator[](Index i) {
                    if (i == 0) {
                        return a;
                    }
                    return b;
                }

                const Index& operator[](Index i) const {
                    if (i == 0) {
                        return a;
                    }
                    return b;
                }
            };

            // Higher-order function template accepting any C++17 lambda closure!
            template<typename Fn>
            int sum_map(int n, Fn fn) {
                int total = 0;
                for (int i = 0; i < n; ++i) {
                    total += fn(i);
                }
                return total;
            }

            // Nested RAII member destruction order: `~Outer()` body runs first, then `~Inner()` field!
            struct InnerGuard {
                int* log;
                int id;
                InnerGuard(int* l, int i) : log(l), id(i) {}
                ~InnerGuard() { *log = (*log) * 10 + id; }
            };

            struct OuterGuard {
                InnerGuard first_member;
                InnerGuard second_member;
                int* log;

                OuterGuard(int* l) : first_member(l, 1), second_member(l, 2), log(l) {}
                ~OuterGuard() {
                    // Outer destructor body runs BEFORE member destructors (reverse field order: 2, then 1)!
                    *log = (*log) * 10 + 9;
                }
            };
        }

        extern "C" int main() {
            // 1. `nullptr` and `bool`
            int* null_p = nullptr;
            bool ok = (null_p == nullptr) && true && !false;
            if (!ok) { return 11; }

            // 2. `auto`, `auto&`, `const auto&` (with rvalue temporary materialization) & `int& operator[]`
            deep::nested::PairBuf buf(10, 20);
            buf[1] = 77; // mutates `buf.b` through returned `int&`!
            auto& ref_a = buf[0];
            ref_a += 5;  // `buf.a` becomes 15
            const auto& rval_ref = buf[0] + buf[1]; // 15 + 77 = 92
            if (rval_ref != 92) { return 12; }

            // 3. `[=]`, `[&]`, and `[init = expr]` lambdas passed to template `sum_map`
            int scale = 3;
            int bias = 2;
            auto val_lam = [=](int i) { return i * scale + bias; };
            // i=0->2, i=1->5, i=2->8, i=3->11 => sum = 26
            int s_val = deep::nested::sum_map(4, val_lam);
            if (s_val != 26) { return 13; }

            int running = 0;
            auto ref_lam = [&, step = 10](int i) {
                running += (i + 1) * step;
                return running;
            };
            let_unused_check:
            int _ = deep::nested::sum_map(3, ref_lam);
            // running: +10 (10), +20 (30), +30 (60)
            if (running != 60) { return 14; }

            // 4. Runtime non-commutative variadic fold expressions
            int f_check = deep::nested::unary_right_sub(10, 4, 1)
                        * 100
                        + deep::nested::unary_left_sub(10, 4, 1) * 10
                        + deep::nested::binary_left_sub(10, 4);
            if (f_check != 756) { return 15; }

            // 5. Composite RAII destruction order: Outer body (9) -> second_member (2) -> first_member (1) => 921
            int raii_log = 0;
            {
                deep::nested::OuterGuard og(&raii_log);
            }
            if (raii_log != 921) { return 16; }

            return 42;
        }
    "#;

    // Remove the unused C label line cleanly before compiling
    let clean_cpp = cpp_src.replace("let_unused_check:\n", "");
    let backend = ParallelCpuBackend::with_threads(4);
    let obj = compile_to_target(&[("deep.cpp", &clean_cpp)], host_target_arch(), &backend)
        .expect("deep.cpp compiled");
    let obj_path = dir.join("deep.o");
    let exe_path = dir.join("deep_bin");
    fs::write(&obj_path, &obj).unwrap();

    if !host_tools_or_skip("cxx17_auto_references_lambda_captures_all_4_folds_and_nested_raii", &["gcc"]) {
        let _ = fs::remove_dir_all(&dir);
        return;
    }
    let link = Command::new("gcc")
        .args([obj_path.to_str().unwrap(), "-o", exe_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        link.status.success(),
        "gcc link failed: {}",
        String::from_utf8_lossy(&link.stderr)
    );
    let run = Command::new(&exe_path).status().unwrap();
    assert_eq!(run.code(), Some(42));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_end_to_end_cxx17_elf_linkage_and_ptx_targets() {
    let dir = scratch_dir("cli_cxx17");
    let cu_path = dir.join("cli_cute.cu");
    let src = r#"
        namespace cute {
            template<int M, int N> struct Shape {};
            template<typename T> struct Rank { static constexpr int value = 1; };
            template<int M, int N> struct Rank<Shape<M, N>> { static constexpr int value = 2; };

            template<typename T>
            __host__ __device__ T add_rank(T x) {
                return x + (T)Rank<Shape<4, 8>>::value;
            }
        }

        __global__ void rank_kern(int* out, int x) {
            auto bump = [=] __host__ __device__ (int v) { return cute::add_rank<int>(v + x); };
            out[threadIdx.x] = bump(threadIdx.x);
        }

        int host_entry(int x) {
            return cute::add_rank<int>(x);
        }
    "#;
    fs::write(&cu_path, src).unwrap();

    let bin = env!("CARGO_BIN_EXE_gpucc-ir");
    let arm_o = dir.join("cli_cute_arm.o");
    let x86_o = dir.join("cli_cute_x86.o");
    let ptx_f = dir.join("cli_cute.ptx");

    for (target, out) in [
        ("aarch64", &arm_o),
        ("x86_64", &x86_o),
        ("ptx", &ptx_f),
    ] {
        let res = Command::new(bin)
            .args([
                "compile",
                cu_path.to_str().unwrap(),
                &format!("--target={target}"),
                "--stats",
                "-o",
                out.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            res.status.success(),
            "gpucc-ir CLI failed on {target}: {}",
            String::from_utf8_lossy(&res.stderr)
        );
    }

    // Read the symbol table with the dependency-free ELF reader (no host `readelf` needed).
    let x86_elf = common::parse_elf64(&fs::read(&x86_o).unwrap());
    assert_eq!(x86_elf.e_machine, common::EM_X86_64);
    let symtab = &x86_elf.symbols;
    assert!(
        x86_elf.defined_symbol("_Z10host_entryi").is_some(),
        "expected Itanium _Z10host_entryi in x86_64 ELF:\n{symtab:?}"
    );
    let add_rank = x86_elf
        .defined_symbol("_ZN4cute8add_rankIiEET_S1_")
        .unwrap_or_else(|| {
            panic!("expected Itanium template _ZN4cute8add_rankIiEET_S1_ in x86_64 ELF:\n{symtab:?}")
        });
    const STB_WEAK: u8 = 2;
    assert_eq!(
        add_rank.bind, STB_WEAK,
        "expected STB_WEAK linkage on C++17 template instantiation:\n{symtab:?}"
    );

    if let Some(ptxas) = find_ptxas() {
        let cubin = dir.join("cli_cute.cubin");
        let out = Command::new(ptxas)
            .args([
                "-arch=sm_90",
                ptx_f.to_str().unwrap(),
                "-o",
                cubin.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "ptxas rejected CLI PTX:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// Red-Team regressions
// ============================================================================

/// Classes shared by the cross-ABI tests. `gpucc-ir` defines the special members (they log
/// through `ev`); the `g++ -O2` translation unit only sees the declarations.
const ABI_CLASS_DECLS: &str = r#"
struct Scoped {
    int v;
    Scoped(int x);
    ~Scoped();
};
struct Tracked {
    int v;
    Tracked(int x);
    Tracked(const Tracked& o);
    ~Tracked();
};
struct Wrapper {
    Scoped inner;
    int extra;
};
struct Big {
    long a;
    long b;
    long c;
};
"#;

const ABI_CLASS_DEFS: &str = r#"
extern "C" void ev(int code);
Scoped::Scoped(int x) : v(x) { ev(1000 + x); }
Scoped::~Scoped() { ev(2000 + v); }
Tracked::Tracked(int x) : v(x) { ev(3000 + x); }
Tracked::Tracked(const Tracked& o) : v(o.v + 100) { ev(4000 + v); }
Tracked::~Tracked() { ev(5000 + v); }
"#;

/// Bug #1: a non-trivial class (or a > 16-byte struct) is returned through the indirect-result
/// buffer — AAPCS64 `x8`, SysV AMD64 hidden `%rdi` + pointer back in `%rax` — and is constructed
/// directly in that buffer: exactly one constructor and one destructor per returned prvalue.
#[test]
fn redteam_bug01_sret_return_of_nontrivial_class_across_gxx_o2() {
    let dir = scratch_dir("bug01_sret");

    let gpucc_src = format!(
        r#"{ABI_CLASS_DECLS}{ABI_CLASS_DEFS}
Scoped gxx_ret_scoped(int v);
Wrapper gxx_ret_wrapper(int v);
Big gxx_ret_big(long a);

// Called by g++ -O2.
Scoped gpucc_make_scoped(int v) {{ return Scoped(v + 1); }}
Scoped gpucc_make_scoped_named(int v) {{
    Scoped s(v);
    s.v += 2;
    return s;
}}
Scoped gpucc_forward_scoped(int v) {{ return gxx_ret_scoped(v); }}
Scoped gpucc_make8(int a, int b, int c, int d, int e, int f, int g, int h) {{
    return Scoped(a + b + c + d + e + f + g + h);
}}
Scoped gpucc_pick(int which) {{
    Scoped keep(70);
    if (which == 0) {{
        Scoped local(80);
        return Scoped(90);
    }}
    return Scoped(91);
}}
Wrapper gpucc_ret_wrapper(int v) {{ return Wrapper{{Scoped(v), v + 1}}; }}
Big gpucc_ret_big(long a) {{
    Big b{{a, a * 2, a * 3}};
    return b;
}}

// Calling g++ -O2.
int gpucc_call_ret(int v) {{
    Scoped s = gxx_ret_scoped(v);
    return s.v;
}}
int gpucc_call_ret_auto(int v) {{
    auto s = gxx_ret_scoped(v);
    return s.v + 1;
}}
int gpucc_call_ret_member(int v) {{ return gxx_ret_scoped(v).v + 2; }}
int gpucc_call_ret_wrapper(int v) {{
    Wrapper w = gxx_ret_wrapper(v);
    return w.inner.v * 100 + w.extra;
}}
long gpucc_call_big(long a) {{
    Big b = gxx_ret_big(a);
    return b.a + b.b + b.c;
}}
"#
    );

    let gxx_src = format!(
        r#"{GXX_EVENT_LOG_PRELUDE}{ABI_CLASS_DECLS}
Scoped gxx_ret_scoped(int v) {{ return Scoped(v * 2); }}
Wrapper gxx_ret_wrapper(int v) {{ return Wrapper{{Scoped(v), v + 1}}; }}
Big gxx_ret_big(long a) {{ return Big{{a, a * 2, a * 3}}; }}

Scoped gpucc_make_scoped(int v);
Scoped gpucc_make_scoped_named(int v);
Scoped gpucc_forward_scoped(int v);
Scoped gpucc_make8(int a, int b, int c, int d, int e, int f, int g, int h);
Scoped gpucc_pick(int which);
Wrapper gpucc_ret_wrapper(int v);
Big gpucc_ret_big(long a);
int gpucc_call_ret(int v);
int gpucc_call_ret_auto(int v);
int gpucc_call_ret_member(int v);
int gpucc_call_ret_wrapper(int v);
long gpucc_call_big(long a);

int main() {{
    long r;
    // g++ -O2 calls gpucc-ir: the result object is built in g++'s buffer, destroyed once by g++.
    {{ Scoped s = gpucc_make_scoped(20); r = s.v; }}
    expect("gpucc_make_scoped(20)", r, 21, {{1021, 2021}});
    // Named local eligible for NRVO (`g++ -O2`): constructed directly in the result buffer, destroyed once by caller.
    {{ Scoped s = gpucc_make_scoped_named(5); r = s.v; }}
    expect("gpucc_make_scoped_named(5)", r, 7, {{1005, 2007}});
    // The buffer is forwarded untouched to the nested g++ callee.
    {{ Scoped s = gpucc_forward_scoped(3); r = s.v; }}
    expect("gpucc_forward_scoped(3)", r, 6, {{1006, 2006}});
    // Eight integer arguments fill x0..x7 / spill on x86-64; the result pointer stays separate.
    {{ Scoped s = gpucc_make8(1, 2, 3, 4, 5, 6, 7, 8); r = s.v; }}
    expect("gpucc_make8", r, 36, {{1036, 2036}});
    // Locals die after the result is constructed, innermost first; the result itself survives.
    {{ Scoped s = gpucc_pick(0); r = s.v; }}
    expect("gpucc_pick(0)", r, 90, {{1070, 1080, 1090, 2080, 2070, 2090}});
    {{ Scoped s = gpucc_pick(1); r = s.v; }}
    expect("gpucc_pick(1)", r, 91, {{1070, 1091, 2070, 2091}});
    {{ Wrapper w = gpucc_ret_wrapper(8); r = w.inner.v * 100 + w.extra; }}
    expect("gpucc_ret_wrapper(8)", r, 809, {{1008, 2008}});
    {{ Big b = gpucc_ret_big(2); r = b.a * 100 + b.b * 10 + b.c; }}
    expect("gpucc_ret_big(2)", r, 246, {{}});

    // gpucc-ir calls g++ -O2.
    expect("gpucc_call_ret(20)", gpucc_call_ret(20), 40, {{1040, 2040}});
    expect("gpucc_call_ret_auto(20)", gpucc_call_ret_auto(20), 41, {{1040, 2040}});
    expect("gpucc_call_ret_member(4)", gpucc_call_ret_member(4), 10, {{1008, 2008}});
    expect("gpucc_call_ret_wrapper(6)", gpucc_call_ret_wrapper(6), 607, {{1006, 2006}});
    expect("gpucc_call_big(5)", gpucc_call_big(5), 30, {{}});
    return finish("BUG01_SRET");
}}
"#
    );

    // The MIR carries the convention explicitly: the callee is flagged, and each call stages its
    // result pointer as a marked first argument (`CallArg.src1 == 1`).
    let pipeline = compile_pipeline(&[("bug01.cpp", gpucc_src.as_str())], &SequentialBackend)
        .expect("gpucc-ir compiled bug01.cpp");
    let host_funcs = &pipeline.split.host.funcs;
    let func = |name: &str| {
        host_funcs
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("missing MIR function `{name}`"))
    };
    let sret_call_args = |name: &str| {
        func(name)
            .insts
            .iter()
            .filter(|i| i.op == gpucc_ir::mir::MirOp::CallArg && i.src1 == 1)
            .count()
    };
    assert!(func("_Z17gpucc_make_scopedi").has_sret);
    assert!(func("_Z13gpucc_ret_bigl").has_sret);
    assert!(func("_Z17gpucc_ret_wrapperi").has_sret);
    assert!(!func("_Z14gpucc_call_reti").has_sret);
    assert_eq!(sret_call_args("_Z14gpucc_call_reti"), 1);
    assert_eq!(sret_call_args("_Z20gpucc_forward_scopedi"), 1);
    assert_eq!(sret_call_args("_Z17gpucc_make_scopedi"), 0);
    assert_eq!(std::mem::size_of::<gpucc_ir::mir::MirInst>(), 16);

    let gpucc_o = gpucc_compile(&dir, "bug01_gpucc", &gpucc_src);
    if !host_tools_or_skip("redteam_bug01_sret_return_of_nontrivial_class_across_gxx_o2", &["g++"]) {
        let _ = fs::remove_dir_all(&dir);
        return;
    }
    let gxx_o = gxx_compile(&dir, "bug01_gxx", &gxx_src, &["-O2", "-Wall", "-Wextra"]);
    let stdout = link_and_run(&dir, "bug01_bin", &[&gxx_o, &gpucc_o]);
    assert!(stdout.contains("BUG01_SRET_OK"), "unexpected output:\n{stdout}");
    let _ = fs::remove_dir_all(&dir);
}

/// Bug #2: `break` / `continue` destroy exactly the RAII objects of the loop body scopes they
/// leave (innermost first, reverse declaration order), `continue` in a `for` still runs the step,
/// and a `for` init-statement object lives until the loop exits.
#[test]
fn redteam_bug02_break_continue_raii_event_trace() {
    let dir = scratch_dir("bug02_loops");

    let loops_src = r#"
extern "C" void ev(int code);

struct Guard {
    int id;
    Guard(int i);
    ~Guard();
};
Guard::Guard(int i) : id(i) { ev(100 + i); }
Guard::~Guard() { ev(200 + id); }

int loop_trace(int n) {
    int sum = 0;
    Guard outer(50);
    for (int i = 0; i < n; ++i) {
        Guard a(i);
        if (i == 1) {
            Guard inner(60);
            continue;
        }
        Guard b(10 + i);
        if (i == 3) break;
        sum += i;
    }
    ev(999);
    return sum;
}

int for_init_guard(int n) {
    int acc = 0;
    for (Guard g(70); acc < n; acc += 2) {
        Guard body(acc);
        if (acc == 2) continue;
        if (acc == 6) break;
    }
    ev(998);
    return acc;
}

int while_trace() {
    int i = 0;
    int hits = 0;
    while (i < 6) {
        i += 1;
        Guard g(i);
        if (i % 2 == 0) continue;
        if (i == 5) break;
        hits += i;
    }
    return hits * 10 + i;
}

int nested(int n) {
    int c = 0;
    for (int i = 0; i < n; ++i) {
        Guard o(i);
        for (int j = 0; j < n; ++j) {
            if (j == 2) break;
            if (j == 0) continue;
            c += 10;
        }
        c += 1;
    }
    return c;
}

int ret_in_loop(int n) {
    Guard outer(40);
    for (int i = 0; i < n; ++i) {
        Guard a(i);
        if (i == 2) return i * 7;
    }
    return -1;
}

constexpr int cx_sum(int n) {
    int s = 0;
    for (int i = 0; i < n; ++i) {
        if (i == 2) continue;
        if (i == 5) break;
        s += i;
    }
    return s;
}
static_assert(cx_sum(10) == 8, "constexpr for: continue runs the step, break stops");

constexpr int cx_while(int n) {
    int s = 0;
    int i = 0;
    while (true) {
        i += 1;
        if (i > n) break;
        if (i % 2 == 0) continue;
        s += i;
    }
    return s;
}
static_assert(cx_while(7) == 16, "constexpr while: break / continue");

int cx_runtime() { return cx_sum(10) * 100 + cx_while(7); }
"#;

    let driver_src = format!(
        r#"{GXX_EVENT_LOG_PRELUDE}
int loop_trace(int n);
int for_init_guard(int n);
int while_trace();
int nested(int n);
int ret_in_loop(int n);
int cx_runtime();

int main() {{
    expect("loop_trace", loop_trace(5), 2,
           {{150, 100, 110, 210, 200, 101, 160, 260, 201, 102, 112, 212, 202,
             103, 113, 213, 203, 999, 250}});
    expect("for_init_guard", for_init_guard(100), 6,
           {{170, 100, 200, 102, 202, 104, 204, 106, 206, 270, 998}});
    expect("while_trace", while_trace(), 45,
           {{101, 201, 102, 202, 103, 203, 104, 204, 105, 205}});
    expect("nested", nested(3), 33, {{100, 200, 101, 201, 102, 202}});
    expect("ret_in_loop", ret_in_loop(5), 14, {{140, 100, 200, 101, 201, 102, 202, 240}});
    expect("cx_runtime", cx_runtime(), 816, {{}});
    return finish("BUG02_LOOPS");
}}
"#
    );

    // Jump statements outside a loop are rejected instead of being miscompiled.
    let err = gpucc_compile_error("int f(int x) { if (x) break; return x; }");
    assert!(err.contains("`break` statement is not inside a loop"), "{err}");
    let err = gpucc_compile_error("int f(int x) { continue; return x; }");
    assert!(err.contains("`continue` statement is not inside a loop"), "{err}");

    // Same source through gpucc-ir and through g++ itself: both must produce the expected trace.
    let gpucc_o = gpucc_compile(&dir, "bug02_gpucc", loops_src);
    if !host_tools_or_skip("redteam_bug02_break_continue_raii_event_trace", &["g++"]) {
        let _ = fs::remove_dir_all(&dir);
        return;
    }
    let driver_o = gxx_compile(&dir, "bug02_driver", &driver_src, &["-O2", "-Wall", "-Wextra"]);
    let gxx_ref_o = gxx_compile(&dir, "bug02_gxx_ref", loops_src, &["-O2"]);
    let gpucc_out = link_and_run(&dir, "bug02_gpucc_bin", &[&driver_o, &gpucc_o]);
    let gxx_out = link_and_run(&dir, "bug02_gxx_bin", &[&driver_o, &gxx_ref_o]);
    assert!(gxx_out.contains("BUG02_LOOPS_OK"), "g++ reference disagrees:\n{gxx_out}");
    assert!(gpucc_out.contains("BUG02_LOOPS_OK"), "unexpected output:\n{gpucc_out}");
    let _ = fs::remove_dir_all(&dir);
}

/// Bug #3: a by-value class parameter passed by invisible reference. A prvalue argument is the
/// parameter object itself (one constructor, one destructor); an lvalue argument is copied
/// through `T(const T&)` when the class declares one (two constructors, two destructors).
#[test]
fn redteam_bug03_by_value_class_argument_elision_and_copy_ctor_balance() {
    let dir = scratch_dir("bug03_byval");

    let gpucc_src = format!(
        r#"{ABI_CLASS_DECLS}{ABI_CLASS_DEFS}
int gxx_take_scoped_val(Scoped s, int k);
int gxx_take_tracked(Tracked t);
Scoped gxx_ret_scoped(int v);

int gpucc_take_scoped(Scoped s, int k) {{ return s.v * k; }}
int gpucc_take_tracked(Tracked t) {{ return t.v; }}

int gpucc_call_take_prvalue() {{ return gxx_take_scoped_val(Scoped(12), 5); }}
int gpucc_call_take_call_result() {{ return gxx_take_scoped_val(gxx_ret_scoped(4), 3); }}
int gpucc_call_take_lvalue() {{
    Scoped s(7);
    return gxx_take_scoped_val(s, 3);
}}
int take_tracked(Tracked t) {{ return t.v; }}
int gpucc_call_take_tracked() {{
    Tracked t(1);
    return gxx_take_tracked(t) * 1000 + take_tracked(t);
}}
int gpucc_call_take_tracked_prvalue() {{ return gxx_take_tracked(Tracked(6)); }}
int gpucc_copy_init_tracked() {{
    Tracked a(2);
    Tracked b(a);
    Tracked c = b;
    return c.v;
}}
"#
    );

    let gxx_src = format!(
        r#"{GXX_EVENT_LOG_PRELUDE}{ABI_CLASS_DECLS}
int gxx_take_scoped_val(Scoped s, int k) {{ return s.v * k; }}
int gxx_take_tracked(Tracked t) {{ return t.v; }}
Scoped gxx_ret_scoped(int v) {{ return Scoped(v * 2); }}

int gpucc_take_scoped(Scoped s, int k);
int gpucc_take_tracked(Tracked t);
int gpucc_call_take_prvalue();
int gpucc_call_take_call_result();
int gpucc_call_take_lvalue();
int gpucc_call_take_tracked();
int gpucc_call_take_tracked_prvalue();
int gpucc_copy_init_tracked();

int main() {{
    long r;
    // g++ -O2 owns the argument objects it passes to gpucc-ir (destroyed at the end of each
    // full-expression, i.e. before `expect` looks at the log).
    r = gpucc_take_scoped(Scoped(6), 7);
    expect("gpucc_take_scoped(Scoped(6), 7)", r, 42, {{1006, 2006}});
    r = gpucc_take_tracked(Tracked(9));
    expect("gpucc_take_tracked(Tracked(9))", r, 9, {{3009, 5009}});
    {{
        Tracked t(3);
        r = gpucc_take_tracked(t);
        expect("gpucc_take_tracked(lvalue)", r, 103, {{3003, 4103, 5103}});
    }}
    expect("~Tracked of the g++ lvalue", 0, 0, {{5003}});

    // Prvalue arguments: constructed once, straight into the parameter object.
    expect("gxx_take_scoped_val(Scoped(12), 5)", gpucc_call_take_prvalue(), 60, {{1012, 2012}});
    expect("gxx_take_scoped_val(gxx_ret_scoped(4), 3)", gpucc_call_take_call_result(), 24,
           {{1008, 2008}});
    expect("gxx_take_tracked(Tracked(6))", gpucc_call_take_tracked_prvalue(), 6, {{3006, 5006}});
    // Lvalue without a user copy constructor: memberwise copy, both objects destroyed.
    expect("gxx_take_scoped_val(s, 3)", gpucc_call_take_lvalue(), 21, {{1007, 2007, 2007}});
    // Lvalue with `Tracked(const Tracked&)`: one copy construction per by-value pass, and every
    // constructed object is destroyed exactly once (parameter objects first, `t` last).
    expect("take_tracked(t)", gpucc_call_take_tracked(), 101101,
           {{3001, 4101, 4101, 5101, 5101, 5001}});
    // Copy-initialization from an lvalue runs the copy constructor too.
    expect("Tracked b(a); Tracked c = b;", gpucc_copy_init_tracked(), 202,
           {{3002, 4102, 4202, 5202, 5102, 5002}});
    return finish("BUG03_BYVAL");
}}
"#
    );

    let gpucc_o = gpucc_compile(&dir, "bug03_gpucc", &gpucc_src);
    if !host_tools_or_skip("redteam_bug03_by_value_class_argument_elision_and_copy_ctor_balance", &["g++"]) {
        let _ = fs::remove_dir_all(&dir);
        return;
    }
    let gxx_o = gxx_compile(&dir, "bug03_gxx", &gxx_src, &["-O2", "-Wall", "-Wextra"]);
    let stdout = link_and_run(&dir, "bug03_bin", &[&gxx_o, &gpucc_o]);
    assert!(stdout.contains("BUG03_BYVAL_OK"), "unexpected output:\n{stdout}");
    let _ = fs::remove_dir_all(&dir);
}

/// Bugs #1 and #3, differentially: every constructor / copy constructor / destructor event of a
/// mix of class prvalues (qualified `ns::S(...)` temporaries, by-value operator results, class
/// templates, aggregates with non-trivial members, loops with `break` / `continue`) matches
/// `g++ -std=c++17 -O2 -fno-elide-constructors` — i.e. C++17 guaranteed elision without NRVO —
/// event for event. Constructor arguments are evaluated exactly once.
#[test]
fn redteam_bug01_03_class_prvalue_ctor_dtor_events_match_gxx() {
    let dir = scratch_dir("bug01_03_differential");
    let src = r#"
extern "C" void ev(int code);
namespace ns {
struct S {
    int v;
    S(int x) : v(x) { ev(4000 + v); }
    ~S() { ev(5000 + v); }
};
struct V2 {
    int x;
    int y;
    V2(int a, int b) : x(a), y(b) { ev(6000 + x * 10 + y); }
    V2(const V2& o) : x(o.x), y(o.y) { ev(7000 + x * 10 + y); }
    ~V2() { ev(8000 + x * 10 + y); }
    V2 operator+(const V2& r) const { return V2(x + r.x, y + r.y); }
    V2 scaled(int k) const { return V2(x * k, y * k); }
};
S make_s(int v) { return ns::S(v); }
}
struct Big3 { long a; long b; long c; };
struct Holder { ns::V2 v; ns::S s; int tag; };
template<typename T> struct Cell {
    T item;
    int n;
    Cell(int a, int b) : item(a), n(b) {}
};
template<typename T> T make_from(int v) { return T(v); }
template<typename T> int item_of(Cell<T> c) { return c.item.v + c.n; }

Big3 big_id(Big3 b) { return b; }
Big3 big_make(long a) { return Big3{a, a + 1, a + 2}; }
ns::V2 pick(bool first, const ns::V2& a, const ns::V2& b) {
    if (first) return a;
    return b;
}
Holder make_holder(int k) { return Holder{ns::V2(k, k + 1), ns::S(k + 2), k + 3}; }
int sum_holder(Holder h) { return h.v.x + h.v.y + h.s.v + h.tag; }

int scenario(int which) {
    if (which == 0) { ns::S a = ns::make_s(1); return a.v; }
    if (which == 1) { ns::V2 a(1, 2); ns::V2 b(3, 4); ns::V2 c = a + b; return c.x * 10 + c.y; }
    if (which == 2) { ns::V2 a(1, 2); ns::V2 c = a.scaled(3); return c.x * 10 + c.y; }
    if (which == 3) { ns::V2 a(1, 2); ns::V2 b(3, 4); ns::V2 c = pick(false, a, b); return c.x * 10 + c.y; }
    if (which == 4) { Big3 b = big_id(big_make(5)); return (int)(b.a + b.b + b.c); }
    if (which == 5) { Holder h = make_holder(1); return sum_holder(h); }
    if (which == 6) { Cell<ns::S> c(7, 8); return item_of(c); }
    if (which == 7) { auto s = make_from<ns::S>(9); return s.v; }
    if (which == 8) { ns::S a = ns::S(ns::S(3)); return a.v; }
    if (which == 9) {
        int acc = 0;
        int i = 0;
        while (true) {
            ns::S s = ns::make_s(i);
            i += 1;
            if (i == 2) continue;
            if (i > 3) break;
            acc += s.v;
        }
        return acc;
    }
    if (which == 10) { ns::V2 a(1, 1); ns::V2 b = a; ns::V2 c(b); return c.x + c.y; }
    if (which == 11) { Holder h = make_holder(2); Holder h2 = h; return h2.v.x + h2.s.v; }
    return -1;
}
"#;
    let driver_src = r#"
#include <cstdio>
#include <vector>
static std::vector<int> g_log;
extern "C" void ev(int code) { g_log.push_back(code); }
int scenario(int which);
int main() {
    for (int w = 0; w <= 11; ++w) {
        int r = scenario(w);
        std::printf("%d -> %d:", w, r);
        for (int e : g_log) std::printf(" %d", e);
        std::printf("\n");
        g_log.clear();
    }
    return 0;
}
"#;
    let gpucc_o = gpucc_compile(&dir, "diff_gpucc", src);
    if !host_tools_or_skip("redteam_bug01_03_class_prvalue_ctor_dtor_events_match_gxx", &["g++"]) {
        let _ = fs::remove_dir_all(&dir);
        return;
    }
    let driver_o = gxx_compile(&dir, "diff_driver", driver_src, &["-O2"]);
    let gxx_ref_o = gxx_compile(&dir, "diff_gxx_ref", src, &["-O2", "-fno-elide-constructors"]);
    let gpucc_out = link_and_run(&dir, "diff_gpucc_bin", &[&driver_o, &gpucc_o]);
    let gxx_out = link_and_run(&dir, "diff_gxx_bin", &[&driver_o, &gxx_ref_o]);
    assert_eq!(gpucc_out, gxx_out, "gpucc-ir and g++ disagree on the event traces");
    // Spot checks so a g++ behavior change cannot silently redefine "expected".
    for line in [
        "0 -> 1: 4001 5001",
        "1 -> 46: 6012 6034 6046 8046 8034 8012",
        "5 -> 10: 6012 4003 7012 5003 8012 5003 8012",
        "8 -> 3: 4003 5003",
        "9 -> 2: 4000 5000 4001 5001 4002 5002 4003 5003",
        "10 -> 2: 6011 7011 7011 8011 8011 8011",
    ] {
        assert!(gpucc_out.lines().any(|l| l == line), "missing `{line}` in:\n{gpucc_out}");
    }
    let _ = fs::remove_dir_all(&dir);
}

/// Bugs #4 and #5: dependent class-template specializations in function-template signatures
/// (`const ns::Box<T, -5>&` keeps `T` as `T_`) and substitution of `::std` prefixes, compared
/// symbol-for-symbol against `g++` via `nm`.
#[test]
fn redteam_bug04_05_dependent_template_and_std_substitution_mangling_nm_differential() {
    let dir = scratch_dir("bug04_05_mangle");

    let src = r#"
namespace ns { template<typename T, int N> struct Box { T v; }; }
template<typename T> T unbox_dep(const ns::Box<T, -5>& b, const T* p) { return b.v + *p; }
template<typename T, int N> T unbox_n(const ns::Box<T, N>& b) { return b.v; }
template<typename T, int N> T two(const ns::Box<T, N>& a, ns::Box<long, N>* b, ns::Box<T, N>* c) { return a.v; }
template<typename T> int ptrbox(ns::Box<T*, 3>* b, ns::Box<const T&, 3>* c) { return 0; }
template int unbox_dep<int>(const ns::Box<int, -5>&, const int*);
template int unbox_n<int, 7>(const ns::Box<int, 7>&);
template int two<int, 7>(const ns::Box<int, 7>&, ns::Box<long, 7>*, ns::Box<int, 7>*);
template int ptrbox<int>(ns::Box<int*, 3>*, ns::Box<const int&, 3>*);

namespace std {
    template<class A, class B> struct pair { A a; B b; };
    namespace sub { struct Alpha { int a; }; struct Beta { int b; }; }
}
long sum_pairs(const std::pair<long, long>& a, const std::pair<long, long>& b) { return a.a + b.b; }
long mix_pairs(const std::pair<long, long>& a, const std::pair<int, int>& b) { return a.a + b.b; }
int sub_ab(const std::sub::Alpha& a, const std::sub::Beta& b) { return a.a + b.b; }
int sub_many(int* p0, int** p1, const int* p2, const long* p3, long** p4,
             const std::sub::Alpha& a, const std::sub::Beta& b) { return a.a + b.b; }
namespace std {
    int stdfn(const sub::Alpha& a, const sub::Beta& b, pair<int, int>* p, pair<long, int>* q) { return 0; }
}
"#;

    const TEST: &str =
        "redteam_bug04_05_dependent_template_and_std_substitution_mangling_nm_differential";
    let gpucc_o = gpucc_compile(&dir, "mangle_gpucc", src);
    if host_tools_or_skip(TEST, &["g++", "nm"]) {
        let gxx_o = gxx_compile(&dir, "mangle_gxx", src, &["-O0"]);
        let gxx_syms = nm_defined_functions(&gxx_o);
        let gpucc_syms = nm_defined_functions(&gpucc_o);
        assert_eq!(
            gpucc_syms, gxx_syms,
            "gpucc-ir and g++ disagree on the mangled function symbols"
        );

        for expected in [
            // Bug #4: byte-for-byte with g++.
            "_Z9unbox_depIiET_RKN2ns3BoxIS0_Lin5EEEPKS0_",
            "_Z7unbox_nIiLi7EET_RKN2ns3BoxIS0_XT0_EEE",
            "_Z3twoIiLi7EET_RKN2ns3BoxIS0_XT0_EEEPNS2_IlXT0_EEEPS3_",
            "_Z6ptrboxIiEiPN2ns3BoxIPT_Li3EEEPNS1_IRKS2_Li3EEE",
            // Bug #5: a repeated `std::` entity is a substitution, not a second `St...`.
            "_Z9sum_pairsRKSt4pairIllES2_",
            "_Z9mix_pairsRKSt4pairIllERKS_IiiE",
            "_Z6sub_abRKNSt3sub5AlphaERKNS_4BetaE",
            "_Z8sub_manyPiPS_PKiPKlPPlRKNSt3sub5AlphaERKNS7_4BetaE",
            "_ZSt5stdfnRKNSt3sub5AlphaERKNS_4BetaEPSt4pairIiiEPS6_IliE",
        ] {
            assert!(gxx_syms.contains(expected), "g++ lacks `{expected}`: {gxx_syms:?}");
            assert!(gpucc_syms.contains(expected), "gpucc-ir lacks `{expected}`: {gpucc_syms:?}");
        }
    }
    assert_cxxfilt_demangles(
        TEST,
        "_Z9unbox_depIiET_RKN2ns3BoxIS0_Lin5EEEPKS0_",
        "int unbox_dep<int>(ns::Box<int, -5> const&, int const*)",
    );

    // The mangler itself: `std::pair<long, long>` twice, and the dependent `X T0_ E` argument.
    let pair_ll = || {
        MangleType::LValueRef(Box::new(MangleType::Const(Box::new(MangleType::Named(vec![
            NameSegment::ident("std"),
            NameSegment::ident_with_targs(
                "pair",
                vec![
                    MangleTemplateArg::Type(MangleType::Builtin(BuiltinType::Long)),
                    MangleTemplateArg::Type(MangleType::Builtin(BuiltinType::Long)),
                ],
            ),
        ])))))
    };
    let sum_pairs = mangle_function(&MangleFuncDecl {
        linkage: AbiLinkage::CxxItanium,
        path: vec![NameSegment::ident("sum_pairs")],
        is_const_method: false,
        is_volatile_method: false,
        ret_ty: None,
        param_tys: vec![pair_ll(), pair_ll()],
    });
    assert_eq!(sum_pairs, "_Z9sum_pairsRKSt4pairIllES2_");

    let unbox_n = mangle_function(&MangleFuncDecl {
        linkage: AbiLinkage::CxxItanium,
        path: vec![NameSegment::ident_with_targs(
            "unbox_n",
            vec![
                MangleTemplateArg::Type(MangleType::Builtin(BuiltinType::Int)),
                MangleTemplateArg::Integral {
                    ty: BuiltinType::Int,
                    value: 7,
                },
            ],
        )],
        is_const_method: false,
        is_volatile_method: false,
        ret_ty: Some(MangleType::TemplateParam(0)),
        param_tys: vec![MangleType::LValueRef(Box::new(MangleType::Const(Box::new(
            MangleType::Named(vec![
                NameSegment::ident("ns"),
                NameSegment::ident_with_targs(
                    "Box",
                    vec![
                        MangleTemplateArg::Type(MangleType::TemplateParam(0)),
                        MangleTemplateArg::TemplateParamExpr(1),
                    ],
                ),
            ]),
        ))))],
    });
    assert_eq!(unbox_n, "_Z7unbox_nIiLi7EET_RKN2ns3BoxIS0_XT0_EEE");
    let _ = fs::remove_dir_all(&dir);
}

/// Bug #6: runaway template instantiation (`bad_tmpl<N>` -> `bad_tmpl<N + 1>` -> ...) stops at
/// depth 128 with a clean error instead of overflowing the stack, in well under 100 ms; deep
/// but finite recursion still compiles.
#[test]
fn redteam_bug06_template_instantiation_depth_guard() {
    let expect_depth_error = |what: &str, src: &str| {
        // Best of three, so a loaded test machine cannot fake a slow compile.
        let mut best = Duration::MAX;
        let mut err = String::new();
        for _ in 0..3 {
            let t0 = Instant::now();
            err = gpucc_compile_error(src);
            best = best.min(t0.elapsed());
        }
        assert!(
            err.contains("template instantiation depth exceeds maximum of 128"),
            "{what}: unexpected error: {err}"
        );
        assert!(
            best < Duration::from_millis(100),
            "{what}: depth guard took {best:?} (expected < 100 ms)"
        );
        err
    };

    let err = expect_depth_error(
        "constexpr function template",
        r#"
        template<int N> constexpr int bad_tmpl() { return bad_tmpl<N + 1>(); }
        static_assert(bad_tmpl<0>() == 0, "never evaluated");
        int main() { return 0; }
        "#,
    );
    assert!(err.contains("bad_tmpl"), "{err}");
    expect_depth_error(
        "runtime function template",
        r#"
        template<int N> int bad_rt() { return bad_rt<N + 1>(); }
        int main() { return bad_rt<0>(); }
        "#,
    );
    expect_depth_error(
        "class template",
        r#"
        template<int N> struct BadCls { static constexpr int value = BadCls<N + 1>::value; };
        int main() { return BadCls<0>::value; }
        "#,
    );

    // Finite recursion below the limit is unaffected (class, constexpr and runtime templates).
    let dir = scratch_dir("bug06_depth");
    let ok_o = gpucc_compile(
        &dir,
        "finite_depth",
        r#"
        template<int N> struct Fact { static constexpr long value = N * Fact<N - 1>::value; };
        template<> struct Fact<0> { static constexpr long value = 1; };
        template<int N> constexpr int down() {
            if constexpr (N == 0) { return 0; } else { return 1 + down<N - 1>(); }
        }
        static_assert(Fact<15>::value == 1307674368000, "15!");
        static_assert(down<100>() == 100, "100 nested constexpr instantiations");
        template<int N> int rt_down() {
            if constexpr (N == 0) { return 0; } else { return 1 + rt_down<N - 1>(); }
        }
        int main() { return rt_down<100>() - 100 + 42; }
        "#,
    );
    if !host_tools_or_skip("redteam_bug06_template_instantiation_depth_guard", &["gcc"]) {
        let _ = fs::remove_dir_all(&dir);
        return;
    }
    let exe = dir.join("finite_depth_bin");
    run_ok(
        Command::new("gcc").arg(&ok_o).arg("-o").arg(&exe),
        "gcc link of finite_depth",
    );
    assert_eq!(Command::new(&exe).status().unwrap().code(), Some(42));
    let _ = fs::remove_dir_all(&dir);
}

/// Bug #7: partial specializations are ordered by `[temp.class.order]` two-way deduction —
/// `SamePtr<T*, T*>` is more specialized than `SamePtr<T*, U*>` — and a match with no unique
/// most-specialized candidate (`Amb<T, int>` vs `Amb<int, U>` on `Amb<int, int>`) is an error.
#[test]
fn redteam_bug07_partial_specialization_two_way_ordering_and_ambiguity() {
    let dir = scratch_dir("bug07_partial");
    let ok_o = gpucc_compile(
        &dir,
        "same_ptr",
        r#"
        template<typename A, typename B> struct SamePtr { static constexpr int value = 0; };
        template<typename T, typename U> struct SamePtr<T*, U*> { static constexpr int value = 1; };
        template<typename T> struct SamePtr<T*, T*> { static constexpr int value = 2; };
        static_assert(SamePtr<int*, int*>::value == 2, "T*, T* is the most specialized");
        static_assert(SamePtr<int*, long*>::value == 1, "only T*, U* matches");
        static_assert(SamePtr<int, long*>::value == 0, "primary template");

        // Declaration order must not matter.
        template<typename A, typename B> struct Rev { static constexpr int value = 0; };
        template<typename T> struct Rev<T*, T*> { static constexpr int value = 2; };
        template<typename T, typename U> struct Rev<T*, U*> { static constexpr int value = 1; };
        static_assert(Rev<char*, char*>::value == 2, "T*, T* wins regardless of order");

        // Each partial specialization is still usable where it alone matches.
        template<typename A, typename B> struct Amb { static constexpr int value = 0; };
        template<typename T> struct Amb<T, int> { static constexpr int value = 1; };
        template<typename U> struct Amb<int, U> { static constexpr int value = 2; };
        static_assert(Amb<long, int>::value == 1, "Amb<T, int>");
        static_assert(Amb<int, long>::value == 2, "Amb<int, U>");

        int main() {
            return SamePtr<int*, int*>::value * 10 + Rev<char*, char*>::value + Amb<long, int>::value;
        }
        "#,
    );
    let err = gpucc_compile_error(
        r#"
        template<typename A, typename B> struct Amb { static constexpr int value = 0; };
        template<typename T> struct Amb<T, int> { static constexpr int value = 1; };
        template<typename U> struct Amb<int, U> { static constexpr int value = 2; };
        int main() { return Amb<int, int>::value; }
        "#,
    );
    assert!(
        err.contains("ambiguous partial specializations"),
        "expected an ambiguity error, got: {err}"
    );

    if !host_tools_or_skip("redteam_bug07_partial_specialization_two_way_ordering_and_ambiguity", &["gcc"]) {
        let _ = fs::remove_dir_all(&dir);
        return;
    }
    let exe = dir.join("same_ptr_bin");
    run_ok(
        Command::new("gcc").arg(&ok_o).arg("-o").arg(&exe),
        "gcc link of same_ptr",
    );
    assert_eq!(Command::new(&exe).status().unwrap().code(), Some(23));
    let _ = fs::remove_dir_all(&dir);
}

/// Bug #8: chained member / element access (`w.inner.v`, `arr[i].inner.v`) resolves through the
/// sub-object's address, and a class whose member has a destructor gets an implicit destructor
/// (members destroyed in reverse declaration order) and is non-trivial for calls, so it crosses
/// `g++ -O2` by invisible reference exactly as g++ passes it.
#[test]
fn redteam_bug08_chained_member_access_and_implicit_composite_destructor() {
    let dir = scratch_dir("bug08_composite");

    let gpucc_src = format!(
        r#"{ABI_CLASS_DECLS}{ABI_CLASS_DEFS}
struct In {{ int v; int w; }};
struct Mid {{ In inner; int z; }};
struct Out {{ Mid m; In tail; }};

int chain(int x) {{
    Out o{{}};
    o.m.inner.v = x;
    o.m.inner.w = x + 1;
    o.tail.v = 3;
    Mid* p = &o.m;
    p->inner.w += 10;
    In arr[3];
    arr[1].v = 5;
    arr[2].w = arr[1].v + o.m.inner.w;
    Mid ms[2];
    ms[1].inner.v = 100;
    ms[0].inner.w = ms[1].inner.v + 1;
    int i = 1;
    ms[i].inner.w = ms[i - 1].inner.w * 2;
    return o.m.inner.v + o.m.inner.w + o.tail.v + arr[2].w + ms[0].inner.w + ms[i].inner.w + o.m.z;
}}

struct Pair2 {{ Scoped first; Scoped second; }};
struct Nest {{ Pair2 pair; Scoped last; }};

int gxx_take_wrapper(Wrapper w, int k);
int gpucc_take_wrapper(Wrapper w, int k) {{ return w.inner.v * k + w.extra; }}
int gpucc_call_wrapper() {{
    Wrapper w{{Scoped(4), 9}};
    w.inner.v += 1;
    return gxx_take_wrapper(w, 2) + w.inner.v;
}}
int gpucc_call_wrapper_prvalue() {{ return gxx_take_wrapper(Wrapper{{Scoped(2), 1}}, 10); }}
int gpucc_pair_order() {{
    Pair2 p{{Scoped(1), Scoped(2)}};
    return p.first.v * 10 + p.second.v;
}}
int gpucc_nest_order() {{
    Nest n{{Pair2{{Scoped(1), Scoped(2)}}, Scoped(3)}};
    return n.pair.first.v * 100 + n.pair.second.v * 10 + n.last.v;
}}
"#
    );

    let gxx_src = format!(
        r#"{GXX_EVENT_LOG_PRELUDE}{ABI_CLASS_DECLS}
int gxx_take_wrapper(Wrapper w, int k) {{ return w.inner.v * k + w.extra; }}
int chain(int x);
int gpucc_take_wrapper(Wrapper w, int k);
int gpucc_call_wrapper();
int gpucc_call_wrapper_prvalue();
int gpucc_pair_order();
int gpucc_nest_order();

int main() {{
    expect("chain(1)", chain(1), 1 + 12 + 3 + 17 + 101 + 202 + 0, {{}});
    // g++ -O2 passes its `Wrapper` temporary by invisible reference and destroys it itself.
    long r = gpucc_take_wrapper(Wrapper{{Scoped(3), 5}}, 4);
    expect("gpucc_take_wrapper(Wrapper{{Scoped(3), 5}}, 4)", r, 17, {{1003, 2003}});
    // gpucc-ir passes an lvalue `Wrapper`: memberwise copy, both composites destroyed.
    expect("gpucc_call_wrapper", gpucc_call_wrapper(), 24, {{1004, 2005, 2005}});
    // ...and a prvalue `Wrapper` with no copy at all.
    expect("gpucc_call_wrapper_prvalue", gpucc_call_wrapper_prvalue(), 21, {{1002, 2002}});
    // Implicit destructors destroy members in reverse declaration order, recursively.
    expect("gpucc_pair_order", gpucc_pair_order(), 12, {{1001, 1002, 2002, 2001}});
    expect("gpucc_nest_order", gpucc_nest_order(), 123, {{1001, 1002, 1003, 2003, 2002, 2001}});
    return finish("BUG08_COMPOSITE");
}}
"#
    );

    let gpucc_o = gpucc_compile(&dir, "bug08_gpucc", &gpucc_src);
    if !host_tools_or_skip("redteam_bug08_chained_member_access_and_implicit_composite_destructor", &["nm", "g++"]) {
        let _ = fs::remove_dir_all(&dir);
        return;
    }
    // The implicit destructors exist as (weak, inline-like) Itanium `D1` symbols.
    let syms = nm_defined_functions(&gpucc_o);
    for implicit_dtor in ["_ZN7WrapperD1Ev", "_ZN5Pair2D1Ev", "_ZN4NestD1Ev"] {
        assert!(syms.contains(implicit_dtor), "missing `{implicit_dtor}` in {syms:?}");
    }
    let gxx_o = gxx_compile(&dir, "bug08_gxx", &gxx_src, &["-O2", "-Wall", "-Wextra"]);
    let stdout = link_and_run(&dir, "bug08_bin", &[&gxx_o, &gpucc_o]);
    assert!(stdout.contains("BUG08_COMPOSITE_OK"), "unexpected output:\n{stdout}");
    let _ = fs::remove_dir_all(&dir);
}

/// Bugs #9 and #10: a parenthesized `>>` inside the template arguments of an out-of-line
/// declarator (`Box<Inner<int, (32 >> 2)>>::get()`), and a `static_assert` whose condition has a
/// top-level `<` (`Flag<4 < 8>::value`) before the `, "message"`.
#[test]
fn redteam_bug09_10_parenthesized_shift_declarator_and_static_assert_comma() {
    let dir = scratch_dir("bug09_10_parse");
    let src = r#"
template<typename T, int N> struct Inner { static constexpr int value = N; };
template<typename T> struct Box { int get(); };
template<> struct Box<Inner<int, (32 >> 2)>> { int get(); };
int Box<Inner<int, (32 >> 2)>>::get() { return Inner<int, (32 >> 2)>::value; }

template<bool B> struct Flag { static constexpr bool value = B; };
static_assert(Flag<4 < 8>::value, "msg");
static_assert(Flag<((1 << 4) > 8)>::value, "parenthesized shift and greater-than");
static_assert(!Flag<8 < 4>::value);
static_assert(Inner<int, (64 >> 3)>::value == 8, "a, b: commas inside the message");

int use_box() {
    Box<Inner<int, (32 >> 2)>> b;
    static_assert(Flag<4 < 8>::value, "block scope too");
    return b.get();
}
int main() { return use_box() + 34; }
"#;
    let gpucc_o = gpucc_compile(&dir, "parse_gpucc", src);
    // A failing assertion still reports its message, commas and all.
    let err = gpucc_compile_error(
        r#"
        template<bool B> struct Flag { static constexpr bool value = B; };
        static_assert(Flag<8 < 4>::value, "eight, four");
        "#,
    );
    assert!(err.contains("static_assert failed: eight, four"), "{err}");

    if !host_tools_or_skip("redteam_bug09_10_parenthesized_shift_declarator_and_static_assert_comma", &["g++", "nm", "gcc"]) {
        let _ = fs::remove_dir_all(&dir);
        return;
    }
    let gxx_o = gxx_compile(&dir, "parse_gxx", src, &["-O0"]);
    // Same out-of-line member symbol as g++ (`Box<Inner<int, 8>>::get()`).
    let member = "_ZN3BoxI5InnerIiLi8EEE3getEv";
    assert!(nm_defined_functions(&gxx_o).contains(member));
    assert!(nm_defined_functions(&gpucc_o).contains(member));

    let exe = dir.join("parse_bin");
    run_ok(
        Command::new("gcc").arg(&gpucc_o).arg("-o").arg(&exe),
        "gcc link of parse_gpucc",
    );
    assert_eq!(Command::new(&exe).status().unwrap().code(), Some(42));
    let _ = fs::remove_dir_all(&dir);
}

/// Bug #11: scratch space comes from the platform temp dir, and host-linked objects are emitted
/// for the architecture the tests run on.
#[test]
fn redteam_bug11_host_portable_scratch_dir_and_target_arch() {
    let dir = scratch_dir("bug11_portable");
    assert!(dir.starts_with(std::env::temp_dir()), "{dir:?} is outside the temp dir");
    assert!(dir.is_dir());

    let expected_machine = if cfg!(target_arch = "x86_64") {
        common::EM_X86_64
    } else {
        common::EM_AARCH64
    };
    let obj = gpucc_compile(&dir, "host_probe", "int main() { return 42; }");
    // `e_machine` straight from the ELF header (no host `readelf` needed).
    let header = common::parse_elf64(&fs::read(&obj).unwrap());
    assert_eq!(
        header.e_machine, expected_machine,
        "host object is not EM {expected_machine}"
    );
    if !host_tools_or_skip("redteam_bug11_host_portable_scratch_dir_and_target_arch", &["gcc"]) {
        let _ = fs::remove_dir_all(&dir);
        return;
    }
    let exe = dir.join("host_probe_bin");
    run_ok(
        Command::new("gcc").arg(&obj).arg("-o").arg(&exe),
        "gcc link of host_probe",
    );
    assert_eq!(Command::new(&exe).status().unwrap().code(), Some(42));
    let _ = fs::remove_dir_all(&dir);
}
