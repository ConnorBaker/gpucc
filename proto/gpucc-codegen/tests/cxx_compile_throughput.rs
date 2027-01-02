//! C++17 wall-clock benchmarks. Run with `-- --test-threads=1 --nocapture` on
//! each revision; compare the same workload, not the cost of the control TU.
//! Use a fresh Cargo target per revision so the two builds cannot reuse artifacts.
//! Set `GPUCC_CXX_BENCH_DIR` to an existing directory on each run to also
//! compare the actual objects across revisions with `cmp`.
//! Don't assert on timing: the byte comparisons are the regression tests.
mod common;
mod cxx_support;

use std::fmt::Write;
use std::path::PathBuf;
use std::time::Instant;

use cxx_support::{Std, gpucc_compile, gpucc_compile_with_headers, host_toolchain};
use gpucc_ir::TargetArch;

fn source(with_probes: bool) -> String {
    let mut src = String::from(
        r#"
        template<int N> struct Record {
            int data;
            static constexpr int value = N;
            using type = int;
            int get() const { return data; }
        };
        template<bool B, class T> struct enable_if {};
        template<class T> struct enable_if<true, T> { using type = T; };
        template<class T> struct Argument { using type = T; };
        struct Gate {
            template<class T, class = typename Argument<T>::type> Gate(T);
        };
        static_assert(__is_constructible(Gate, int));
        template<int N> struct Probe {
            enum Kind { kind = N };
            static constexpr int value = N;
            struct Nested { int field; };
            friend int lookup(Probe) { return N; }
            virtual int read() { return N; }
        };
    "#,
    );
    // Force completion of 200 specializations before the first overload call.
    for i in 0..200 {
        writeln!(src, "static_assert(Record<{i}>::value == {i});").unwrap();
    }
    let mut body = String::from("extern \"C\" int dispatch(int n) {\n");
    for group in 0..20 {
        writeln!(src, "int select{group}(int n) {{ return n + {group}; }}").unwrap();
        if with_probes {
            // Complete Probe<N> (including its virtuals and nested declarations),
            // then reject the overload. The constructor deduction inside the
            // trait succeeds but must not leak Argument<int> either.
            for j in 0..25 {
                let i = group * 25 + j;
                writeln!(
                    src,
                    "template<class T> auto select{group}(T n, Probe<{i}>* = nullptr)
                    -> typename enable_if<!__is_constructible(Gate, T), decltype(n + 1)>::type;"
                )
                .unwrap();
            }
        }
        writeln!(body, "n = select{group}(n);").unwrap();
    }
    src.push_str(&body);
    src.push_str("return n; }\n");
    src
}

fn timed(label: &str, compile: impl FnOnce() -> Vec<u8>) -> Vec<u8> {
    let start = Instant::now();
    let obj = compile();
    eprintln!(
        "{label}: {:.2} ms ({} bytes)",
        start.elapsed().as_secs_f64() * 1000.0,
        obj.len()
    );
    assert_eq!(common::parse_elf64(&obj).e_type, common::ET_REL);
    if let Some(dir) = std::env::var_os("GPUCC_CXX_BENCH_DIR") {
        std::fs::write(PathBuf::from(dir).join(format!("{label}.o")), &obj).unwrap();
    }
    obj
}

#[test]
fn sfinae_rollback_preserves_elf64() {
    let compile = |src: &str| gpucc_compile("sfinae.cpp", src, TargetArch::AArch64);
    let control = source(false);
    let full = source(true);
    let expected = timed("control", || compile(&control));
    let obj = timed("sfinae", || compile(&full));
    assert!(
        common::parse_elf64(&obj)
            .defined_symbol("dispatch")
            .is_some()
    );
    assert!(
        obj == expected,
        "rejected candidates changed the emitted object"
    );
}

#[test]
fn vector_and_tuple() {
    let Some(tc) = host_toolchain() else {
        cxx_support::skip("vector_and_tuple", "no live host toolchain");
        return;
    };
    if !cxx_support::system_include_dirs(tc, Std::Cxx17)
        .iter()
        .any(|dir| {
            dir.join("vector").is_file()
                && dir
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.split('.').next() == Some("16"))
        })
    {
        cxx_support::skip("vector_and_tuple", "requires GCC 16 libstdc++");
        return;
    }
    let src = r#"
        #include <vector>
        #include <tuple>
        int example(int x) {
            std::vector<int> v;
            v.push_back(x);
            std::tuple<int, double> t(4, 2.5);
            return v[0] + std::get<0>(t);
        }
    "#;
    let compile = || gpucc_compile_with_headers("containers.cpp", src, Std::Cxx17, tc);
    let first = timed("containers", compile);
    assert!(
        first == timed("repeat", compile),
        "nondeterministic container object"
    );
}

#[test]
fn constexpr_local_insertion_order_preserves_elf64() {
    let compile = |locals: &str| {
        // Aggregates are stored in the local constexpr map, not the integral
        // template environment. The cached body of step must bind its own
        // parameter on both calls, not the caller's local of the same name.
        let src = r#"
            struct Pair { int z; int a = 9; };
            constexpr int step(int left) { return left + 1; }
            extern "C" int answer() {
                LOCALS
                constexpr Pair combined{step(left.a), step(right.z)};
                constexpr int result = combined.z * 10 + combined.a;
                static_assert(result == 105);
                return result;
            }
        "#
        .replace("LOCALS", locals);
        gpucc_compile("locals.cpp", &src, TargetArch::AArch64)
    };
    let forward = compile("constexpr Pair left{2}; constexpr Pair right{4, 6};");
    let reverse = compile("constexpr Pair right{4, 6}; constexpr Pair left{2};");
    assert!(
        common::parse_elf64(&forward)
            .defined_symbol("answer")
            .is_some()
    );
    assert!(forward == reverse, "constexpr map order changed the object");
}
