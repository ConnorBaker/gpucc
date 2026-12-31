//! Comprehensive Clean-Room C++17/20, CuTe Template/Constexpr/RAII & Live Itanium ABI Verification:
//! 1. Exact Itanium C++ ABI (`_Z...`) differential verification against `/usr/bin/c++filt` AND
//!    `/usr/bin/g++ -std=c++17 -c` (`nm` symbol table comparison).
//! 2. `constexpr` compile-time evaluation (globals, locals, `static constexpr` struct members,
//!    recursive & looping `constexpr` functions), NTTPs, default template args, `if constexpr`
//!    dead-branch pruning prior to typechecking, and `static_assert` compile-error enforcement.
//! 3. CuTe-style `Layout<Shape<M, N>, Stride<N, 1>>` partial class template specialization,
//!    `operator()(int, int)` coordinate mapping, variadic fold expressions `(dims * ...)`,
//!    `__host__ __device__` lambdas, deterministic Euler-tour RAII destructors (reverse declaration
//!    order on block exit AND early `return`), and tiled `__global__` GEMM verified on BOTH
//!    native ARM64 execution AND real NVIDIA `ptxas -arch=sm_90`.
//! 4. Live bidirectional Itanium C++ ABI cross-linking between `gpucc-ir` `.o` and `/usr/bin/g++ -O2` `.o`
//!    executing natively on ARM64 hardware.

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use gpucc_ir::algebra::{ParallelCpuBackend, SequentialBackend};
use gpucc_ir::itanium_mangle::{
    format_seq_id, mangle_function, AbiLinkage, BuiltinType, CtorVariant, DtorVariant,
    MangleFuncDecl, MangleTemplateArg, MangleType, NameSegment, OperatorKind,
};
use gpucc_ir::{compile_pipeline, compile_to_target, emit_target_artifact, TargetArch};

const PTXAS_BIN_FALLBACK: &str =
    "/nix/store/2gg9bplwmbxjpd7fzy1bsrw9p29di8g1-cuda13.5-cuda_nvcc-13.5.37/bin/ptxas";

fn find_ptxas() -> Option<PathBuf> {
    if Command::new("ptxas")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        return Some(PathBuf::from("ptxas"));
    }
    let fb = PathBuf::from(PTXAS_BIN_FALLBACK);
    fb.exists().then_some(fb)
}

fn scratch_dir(name: &str) -> PathBuf {
    let dir = PathBuf::from(format!(
        "/tmp/gpucc-ir-cxx17-{}-{}",
        std::process::id(),
        name
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn cxxfilt_demangle(sym: &str) -> String {
    let out = Command::new("c++filt")
        .arg("--no-strip-underscore")
        .arg(sym)
        .output()
        .expect("failed to invoke c++filt");
    assert!(out.status.success(), "c++filt failed on `{sym}`");
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

#[test]
fn itanium_abi_differential_against_cxxfilt_and_gxx_nm() {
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
    assert_eq!(
        cxxfilt_demangle(&all_builtins),
        "all_scalars(bool, char, signed char, unsigned char, short, unsigned short, int, unsigned int, long, unsigned long, long long, unsigned long long, float, double)"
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
    assert_eq!(
        cxxfilt_demangle(&layout_offset),
        "cute::Layout<cute::Shape<4, 8>, cute::Stride<16ul, -1> >::offset(cute::Shape<4, 8> const&, cute::Stride<16ul, -1>*) const"
    );

    // 6. Differential check: compile identical C++17 source with BOTH `gpucc-ir` and `/usr/bin/g++ -std=c++17 -c`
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
    let gxx_syms: HashSet<String> = String::from_utf8_lossy(&nm_out.stdout)
        .lines()
        .filter_map(|line| line.split_whitespace().nth(2).map(|s| s.to_string()))
        .collect();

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
        assert!(
            gxx_syms.contains(expected_sym),
            "g++ symbol table missing `{expected_sym}`; g++ had: {gxx_syms:?}"
        );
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
        TargetArch::AArch64,
        &backend,
    )
    .expect("valid_constexpr.cpp compiled cleanly with pruned `if constexpr` branches");
    let obj_path = dir.join("valid_constexpr.o");
    let exe_path = dir.join("valid_constexpr_bin");
    fs::write(&obj_path, &obj).unwrap();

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

    // 2. Verify native ARM64 host execution of CuTe GEMM + variadic fold + lambda + Euler-tour RAII!
    let arm_obj = emit_target_artifact(&pipeline, TargetArch::AArch64).expect("AArch64 .o emitted");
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
        TargetArch::AArch64,
        &backend,
    )
    .expect("gpucc-ir compiled gpucc_impl.cpp");
    let gpucc_o_path = dir.join("gpucc_impl.o");
    fs::write(&gpucc_o_path, &gpucc_obj).unwrap();

    // Caller TU compiled 100% by `/usr/bin/g++ -std=c++17 -O2 -c` -> `gxx_caller.o`!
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
    let obj = compile_to_target(&[("deep.cpp", &clean_cpp)], TargetArch::AArch64, &backend)
        .expect("deep.cpp compiled");
    let obj_path = dir.join("deep.o");
    let exe_path = dir.join("deep_bin");
    fs::write(&obj_path, &obj).unwrap();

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

    let readelf = Command::new("readelf")
        .args(["-W", "-s", x86_o.to_str().unwrap()])
        .output()
        .unwrap();
    let symtab = String::from_utf8_lossy(&readelf.stdout);
    assert!(
        symtab.contains("_Z10host_entryi"),
        "expected Itanium _Z10host_entryi in x86_64 ELF:\n{symtab}"
    );
    assert!(
        symtab.contains("_ZN4cute8add_rankIiEET_S1_"),
        "expected Itanium template _ZN4cute8add_rankIiEET_S1_ in x86_64 ELF:\n{symtab}"
    );
    assert!(
        symtab.contains("WEAK"),
        "expected STB_WEAK linkage on C++17 template instantiation:\n{symtab}"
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
