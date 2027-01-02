//! C++ frontend regressions: host differential runs against `g++ -O2` (also x86-64 under
//! `qemu-x86_64` when available), negative controls, ELF and CUDA PTX checks. Header-free
//! fixtures still exercise the compiler in the pure sandbox.

mod common;
mod cxx_support;

use cxx_support::{
    BOTH_ARCHES, Std, arch_tag, assert_same_run, differential, gpucc_compile, link_objects_and_run,
    live_toolchain, reference_run_srcs, scratch_dir,
};

const STB_LOCAL: u8 = 0;
const STB_GLOBAL: u8 = 1;
const STB_WEAK: u8 = 2;

/// `(*fp)(x)`, `&Class::static_fn`, calls through local function-pointer variables.
#[test]
fn function_pointers_match_gxx() {
    let src = include_str!("cxx_fixtures/function_pointers.cpp");
    differential("function_pointers_match_gxx", "function_pointers", src, Std::Cxx17);
}

/// Implicit conversions through non-explicit converting constructors, including binding the
/// converted temporary to `const T&`, and `explicit` constructors staying out of overload sets.
#[test]
fn converting_constructors_match_gxx() {
    let src = include_str!("cxx_fixtures/converting_constructors.cpp");
    differential("converting_constructors_match_gxx", "converting_constructors", src, Std::Cxx17);
}

/// `T&&` / `const T&` bound to a scalar xvalue must alias the original object: a copy would
/// dangle when returned (`std::move`-style helpers) and lose writes made through the reference.
#[test]
fn references_bind_to_scalar_xvalues_without_copying() {
    let src = include_str!("cxx_fixtures/xvalue_reference_binding.cpp");
    differential(
        "references_bind_to_scalar_xvalues_without_copying",
        "xvalue_reference_binding",
        src,
        Std::Cxx17,
    );
}

/// `int a = 1, *p = &a, arr[2] = {3, 4};` declares every name in the enclosing scope.
#[test]
fn multi_declarator_declarations_share_the_enclosing_scope() {
    let src = include_str!("cxx_fixtures/multi_declarators.cpp");
    differential(
        "multi_declarator_declarations_share_the_enclosing_scope",
        "multi_declarators",
        src,
        Std::Cxx17,
    );
}

/// `switch`: fallthrough, `default` in the middle, labels on enums / scoped enums / `char` /
/// 64-bit and unsigned values, `break` vs `continue` inside loops, destructors on every exit.
#[test]
fn switch_statements_match_gxx() {
    let src = include_str!("cxx_fixtures/switch_statements.cpp");
    differential("switch_statements_match_gxx", "switch_statements", src, Std::Cxx17);
    differential("switch_statements_match_gxx", "switch_statements", src, Std::Cxx20);
}

/// An unscoped enumerator is a prvalue of its enumeration: `f(Red)` selects `f(Color)`.
#[test]
fn unscoped_enumerators_keep_their_enumeration_type() {
    let src = include_str!("cxx_fixtures/unscoped_enums.cpp");
    differential(
        "unscoped_enumerators_keep_their_enumeration_type",
        "unscoped_enums",
        src,
        Std::Cxx17,
    );
}

fn odr_tu(body: &str) -> String {
    body.replace("@SHARED@", include_str!("cxx_fixtures/odr_shared.h"))
}

/// Two translation units sharing one "header": inline functions must be mergeable (weak), an
/// out-of-class member definition must stay a strong definition, and anything instantiated over
/// a lambda must be TU-local (each TU has a different closure type under the same internal
/// name; merging them silently calls the wrong lambda).
#[test]
fn inline_functions_and_lambda_instantiations_link_across_translation_units() {
    let test = "inline_functions_and_lambda_instantiations_link_across_translation_units";
    let tu_a = odr_tu(include_str!("cxx_fixtures/odr_tu_a.cpp"));
    let tu_b = odr_tu(include_str!("cxx_fixtures/odr_tu_b.cpp"));
    for arch in BOTH_ARCHES {
        let obj_a = gpucc_compile("odr_tu_a.cpp", &tu_a, arch);
        let obj_b = gpucc_compile("odr_tu_b.cpp", &tu_b, arch);

        // Pure symbol-binding checks (no external tools).
        let elf_a = common::parse_elf64(&obj_a);
        let elf_b = common::parse_elf64(&obj_b);
        let bind = |elf: &common::ElfInfo, name: &str| {
            elf.defined_symbol(name)
                .unwrap_or_else(|| panic!("{}: `{name}` is not defined", arch_tag(arch)))
                .bind
        };
        for elf in [&elf_a, &elf_b] {
            for inline_fn in ["_Z6helperi", "_ZNK1K3getEv", "_ZN1K5twiceEi", "_ZNK1K12later_inlineEv"] {
                assert_eq!(bind(elf, inline_fn), STB_WEAK, "{inline_fn} must be weak");
            }
            assert_eq!(bind(elf, "_Z8tu_locali"), STB_LOCAL, "static function must be local");
            let lambda_inst = elf
                .symbols
                .iter()
                .find(|s| s.shndx != 0 && s.name.starts_with("_Z5applyI"))
                .expect("apply<lambda> instance");
            assert_eq!(
                lambda_inst.bind, STB_LOCAL,
                "`{}` is instantiated over a closure type and must be TU-local",
                lambda_inst.name
            );
        }
        assert_eq!(bind(&elf_a, "_ZN1K7outsideEi"), STB_GLOBAL, "out-of-class definition");
        assert_eq!(bind(&elf_a, "_ZNK1K5laterEv"), STB_GLOBAL, "out-of-class definition");
        assert!(elf_b.defined_symbol("_ZN1K7outsideEi").is_none());

        let Some(tc) = live_toolchain(test, arch) else {
            continue;
        };
        let tag = format!("odr-{}", arch_tag(arch));
        let dir = scratch_dir(&tag);
        let srcs = [("tu_a.cpp", tu_a.as_str()), ("tu_b.cpp", tu_b.as_str())];
        let reference = reference_run_srcs(tc, Std::Cxx17, &dir, "odr", &srcs);
        // gpucc + gpucc, then each mixed pairing with a g++-compiled TU.
        let both = link_objects_and_run(tc, Std::Cxx17, &dir, "both", &[&obj_a, &obj_b], &[]);
        assert_same_run(&format!("{tag} gpucc+gpucc"), &reference, &both);
        let mix_a = link_objects_and_run(tc, Std::Cxx17, &dir, "mix_a", &[&obj_a], &srcs[1..]);
        assert_same_run(&format!("{tag} gpucc a + g++ b"), &reference, &mix_a);
        let mix_b = link_objects_and_run(tc, Std::Cxx17, &dir, "mix_b", &[&obj_b], &srcs[..1]);
        assert_same_run(&format!("{tag} g++ a + gpucc b"), &reference, &mix_b);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// UCX perf puts `inline` between the return type and the method name. The same
/// decl-specifier-seq grammar applies to namespace, member and block declarations.
#[test]
fn unordered_decl_specifiers_match_gxx() {
    let src = r#"
        extern "C" int printf(const char*, ...);
        unsigned long typedef ulong_t;
        int static const x = 7;
        unsigned int const static other = 17;
        static_assert(other == 17);
        int constexpr twice_x = x * 2;
        static_assert(twice_x == 14);
        unsigned const static long int mask = 19;
        struct Foo { int value; };
        Foo extern global_foo;
        Foo global_foo = {13};
        struct Types { int typedef Type; };
        Types::Type static increment(int n) { return n + 1; }
        namespace perf {
            template<int TYPE> struct ucp_perf_test {
                unsigned long typedef Count;
                Count calls;
                int static constexpr flag = TYPE;
                void inline __attribute__((always_inline)) blocking_progress() { ++calls; }
                int static constexpr flag_value() { return TYPE; }
            };
            template<class T> int inline read() {
                typename T::Type static const a = 5;
                return a;
            }
        }
        int main() {
            unsigned long typedef Local;
            int const static delta = 2;
            unsigned long const static n = 3;
            perf::ucp_perf_test<11> p{n};
            p.blocking_progress();
            ulong_t value = p.calls + x + mask;
            Local result = value + delta + perf::read<Types>();
            printf("%lu %d %d %d\n", result, p.flag_value(), perf::ucp_perf_test<11>::flag,
                   increment(global_foo.value));
            return 0;
        }
    "#;
    differential(
        "unordered_decl_specifiers",
        "unordered_decl_specifiers",
        src,
        Std::Cxx17,
    );
}

#[test]
fn east_specifiers_stop_at_the_declarator() {
    let src = r#"
        struct uint3 { unsigned x, y, z; };
        const uint3 extern *left;
        uint3 extern const *right;
        uint3 extern *const fixed;
        uint3 const extern &ref;
        static_assert(__is_same(decltype(left), const uint3*));
        static_assert(__is_same(decltype(right), const uint3*));
        static_assert(__is_same(decltype(fixed), uint3* const));
        static_assert(__is_same(decltype(ref), const uint3&));
        extern "C" int printf(const char*, ...);
        int main() {
            printf("%d\n", __is_same(decltype(left), decltype(right)));
            return 0;
        }
    "#;
    differential("east_cv", "east_cv", src, Std::Cxx17);
}

#[test]
fn east_specifiers_in_templates_match_gxx() {
    let src = r#"
        extern "C" int printf(const char*, ...);
        template<class T> struct Foo { T n; };
        template<class T> struct Traits { using type = T; };
        Foo<int> static constexpr global = Foo<int>{42};
        static_assert(global.n == 42);
        static_assert(__is_same(decltype(global), const Foo<int>));
        template<class T> struct Holder {
            Foo<int> static constexpr value = Foo<int>{42};
            typename Traits<T>::type inline static get() { return value.n; }
            static const Foo<int>* address() { return &value; }
        };
        static_assert(Holder<int>::value.n == 42);
        template<class T> typename Traits<T>::type inline static get() {
            Foo<int> static constexpr value = Foo<int>{42};
            static_assert(value.n == 42);
            return value.n;
        }
        int main() {
            printf("%d %ld %d %d %d\n", global.n, Holder<long>::get(), get<int>(),
                   Holder<long>::address() == &Holder<long>::value,
                   Holder<long>::address() != Holder<int>::address());
            return 0;
        }
    "#;
    differential("east_templates", "east_templates", src, Std::Cxx17);
}

#[test]
fn east_storage_and_function_specifiers_match_gxx() {
    let src = r#"
        extern "C" int printf(const char*, ...);
        int thread_local g_tls = 9;
        int static const x = 14;
        const int* address() { return &x; }
        long long extern extern_number;
        long long extern_number = 33;
        struct Foo { int value; };
        Foo obj = {18};
        int __inline__ get() {
            Foo extern obj;
            int static calls = 1;
            int static thread_local local = 3;
            ++calls; ++g_tls; ++local;
            return obj.value + g_tls + calls + local;
        }
        struct Test {
            int mutable field;
            int friend helper(Test t) { return t.field + 2; }
            int __inline read() const { return field; }
        };
        int main() {
            int obj = 1;
            int result = get() + *address();
            { Foo extern obj; result += obj.value; }
            Test t{7};
            printf("%d %d %d %d %lld\n", result, get(), obj, helper(t) + t.read(), extern_number);
            return 0;
        }
    "#;
    differential("east_storage", "east_storage", src, Std::Cxx17);
}

#[test]
fn east_declaration_extensions_and_cuda_attributes() {
    let src = r#"
        int __thread static per_thread;
        int thread_local initialized = 9;
        int extern _Thread_local external;
        int constinit total = 3;
        int consteval constant() { return 5; }
        int __forceinline__ add(int register x) { return x + per_thread; }
        int [[maybe_unused]] static volatile v;
        int __restrict__ * __restrict ptr;
        struct Base { int virtual value() const { return 1; } };
        struct Derived : Base { int value() const override { return 2; } };
        int get() { int register local = add(total); return local + external; }
    "#;
    use gpucc_ir::mir::GlobalSectionKind;
    let pipeline = gpucc_fe::compile_pipeline(
        &[("extensions.cpp", src)],
        &gpucc_algebra::SequentialBackend,
    )
    .unwrap();
    for (name, section) in [
        ("per_thread", GlobalSectionKind::Tbss),
        ("initialized", GlobalSectionKind::Tdata),
        ("external", GlobalSectionKind::TlsExtern),
    ] {
        assert_eq!(
            pipeline
                .mir
                .globals
                .iter()
                .find(|g| g.name == name)
                .unwrap()
                .section,
            section
        );
    }
    for arch in BOTH_ARCHES {
        gpucc_compile("extensions.cpp", src, arch);
    }
    let src = r#"
        namespace cuda {
            int __device_builtin__ extern const warpSize;
            int __constant__ bias[2];
            template<class T> __attribute__((global)) void templated(T* p) { p[0] = 1; }
            template void templated<int>(int*);
            int __device__ __host__ inline value(int x) { return x + 3; }
            void __global__ __launch_bounds__(32) kernel(int* dst) {
                int __shared__ local[8];
                int __shared__ extern dynamic[];
                local[0] = bias[0];
                dynamic[0] = local[0];
                dst[0] = value(dynamic[0]);
            }
        }
    "#;
    let pipeline =
        gpucc_fe::compile_pipeline(&[("extensions.cu", src)], &gpucc_algebra::SequentialBackend)
            .expect("compile east CUDA attributes");
    let ptx =
        gpucc_codegen::codegen_ptx::emit_ptx_module_with_arch(&pipeline.split.device, "sm_121")
            .unwrap();
    assert_eq!(ptx.matches(".entry ").count(), 2, "{ptx}");
    for pattern in [
        ".maxntid 32",
        ".const ",
        ".extern .shared",
        "dynamic[]",
        "local[32]",
    ] {
        assert!(ptx.contains(pattern), "missing {pattern}:\n{ptx}");
    }
}

#[test]
fn conflicting_specifiers_and_second_user_type_are_rejected() {
    for decl in [
        "struct uint3 {}; uint3 * const extern ptr;",
        "struct uint3 {}; struct dim3 {}; uint3 dim3 x;",
        "int float x;",
        "int int x;",
        "int static char x;",
        "double unsigned x;",
        "long long long x;",
        "short long x;",
        "unsigned signed x;",
        "int const const x = 0;",
        "void f(int float x);",
        "void f(int double);",
        "void f(bool bool);",
        "struct Foo { unsigned short long field; };",
        "void f() { int static int x; }",
        "struct uint3 {}; struct dim3 {}; void f(uint3 dim3 x);",
        "static extern int x;",
        "extern static int x;",
        "typedef static int T;",
        "static int thread_local register x;",
        "int static extern x;",
        "void f() { extern int static x; }",
        "struct X { int mutable static x; };",
        "struct Foo {}; struct Bar {}; Foo Bar x;",
    ] {
        assert!(
            gpucc_fe::compile_pipeline(&[("bad.cpp", decl)], &gpucc_algebra::SequentialBackend)
                .is_err(),
            "accepted invalid {decl}"
        );
    }
}

/// OpenCV types.hpp: `operator` consumes its punctuation before any template arguments.
#[test]
fn qualified_comparison_operators_match_gxx() {
    let src = r#"
        extern "C" int printf(const char*, ...);
        // <iterator> registers this unrelated template before OpenCV defines DMatch.
        namespace std { template<class It> long distance(It, It); }
        namespace cv {
            struct DMatch {
                float distance;
                bool operator < (const DMatch&) const;
                bool operator <= (const DMatch&) const;
                bool operator > (const DMatch&) const;
                bool operator >= (const DMatch&) const;
                int operator << (int) const;
                int operator >> (int) const;
                int operator <<= (int) const;
                int operator >>= (int) const;
                int operator () (int) const;
                int operator [] (int) const;
                const DMatch* operator -> () const;
                int operator ->* (int) const;
                operator bool() const;
            };
            inline
            bool DMatch::operator < (const DMatch &m) const
            {
                return distance < m.distance;
            }
        }
        bool cv::DMatch::operator <= (const DMatch& m) const { return distance <= m.distance; }
        bool cv::DMatch::operator > (const DMatch& m) const { return distance > m.distance; }
        bool cv::DMatch::operator >= (const DMatch& m) const { return distance >= m.distance; }
        int cv::DMatch::operator << (int v) const { return v << 1; }
        int cv::DMatch::operator >> (int v) const { return v >> 1; }
        int cv::DMatch::operator <<= (int v) const { return v << 2; }
        int cv::DMatch::operator >>= (int v) const { return v >> 2; }
        int cv::DMatch::operator () (int v) const { return v + 1; }
        int cv::DMatch::operator [] (int v) const { return v + 2; }
        const cv::DMatch* cv::DMatch::operator -> () const { return this; }
        int cv::DMatch::operator ->* (int v) const { return v + 3; }
        cv::DMatch::operator bool() const { return distance > 0; }
        int main() {
            cv::DMatch a{1.0f}, b{2.0f};
            bool ok = a;
            static_assert(__is_same(decltype(a.DMatch::operator<(b)), bool));
            printf("%d %d %d %d %d\n", a < b, a <= b, a > b, a >= b, ok);
            printf("%d %d %d %d %d %d\n", a << 4, b >> 8, a(4), b[7],
                   a.operator ->*(3), a->distance < b.distance);
            printf("%d %d %d %d %d %d %d %d %d %d\n",
                   a.DMatch::operator<(b), a.DMatch::operator<=(b),
                   b.DMatch::operator>(a), b.DMatch::operator>=(a),
                   a.DMatch::operator<<(5), b.DMatch::operator>>(6),
                   a.DMatch::operator<<=(3), b.DMatch::operator>>=(8),
                   a.DMatch::operator->() == &a, a.DMatch::operator->*(7));
            return 0;
        }
    "#;
    differential(
        "qualified_comparison",
        "qualified_comparison",
        src,
        Std::Cxx17,
    );
}

#[test]
fn qualified_operator_templates_and_specializations_match_gxx() {
    let src = r#"
        extern "C" int printf(const char*, ...);
        template<class T> struct Box {
            T value;
            bool operator < (const Box&) const;
        };
        template<class T> bool Box<T>::operator < (const Box<T>& rhs) const {
            return value < rhs.value;
        }
        template<> bool Box<int>::operator < (const Box<int>& rhs) const {
            return value > rhs.value;
        }
        struct DMatch {
            int distance;
            template<class T> bool operator < (const T&) const;
        };
        template<class U> bool DMatch::operator < (const U& rhs) const {
            return distance < rhs;
        }
        template<> bool DMatch::operator< <int>(const int& rhs) const {
            return distance == rhs;
        }
        int main() {
            Box<int> a{1}, b{2}; Box<long> c{1}, d{2}; DMatch m{5};
            printf("%d %d %d %d %d %d %d\n", a < b, c < d, m < 5, m < 6L,
                   m.operator< <int>(5), m.operator< <long>(5L), m.DMatch::operator< <int>(5));
            return 0;
        }
    "#;
    differential("operator_templates", "operator_templates", src, Std::Cxx17);
}

#[test]
fn qualified_operators_in_class_templates_match_gxx() {
    let src = r#"
        extern "C" int printf(const char*, ...);
        namespace math {
            template<typename T> struct Vec {
                T n;
                bool operator < (const Vec&) const;
                operator bool() const { return n != 0; }
                template<typename U> operator Vec<U>() const;
            };
            template<typename T> bool Vec<T>::operator < (const Vec<T>& rhs) const {
                return n < rhs.n;
            }
            template<typename T> template<typename U>
            Vec<T>::operator Vec<U>() const { return Vec<U>{(U)(n + 2)}; }
        }
        int main() {
            math::Vec<int> a{3}, b{4};
            math::Vec<long> c = b;
            math::Vec<long> d = a.Vec<int>::operator Vec<long>();
            static_assert(__is_same(decltype(a.operator math::Vec<long>()), math::Vec<long>));
            printf("%d %d %ld %ld %d\n", a < b, b.Vec<int>::operator<(a), c.n, d.n,
                   a.Vec::operator bool());
            return 0;
        }
    "#;
    differential("vec_operators", "vec_operators", src, Std::Cxx17);
}

#[test]
fn qualified_operator_ids_must_match_the_class_and_conversion_type() {
    for src in [
        "struct A { operator int() const; }; long f(A a) { return a.A::operator long(); }",
        "template<class T> struct Vec { bool operator<(int) const; };
         bool f(Vec<int> v) { return v.Vec<long>::operator<(0); }",
    ] {
        assert!(
            gpucc_fe::compile_pipeline(&[("bad.cpp", src)], &gpucc_algebra::SequentialBackend)
                .is_err(),
            "accepted invalid {src}"
        );
    }
}

/// Explicit definitions must be usable from another TU, not just a local call.
#[test]
fn operator_specializations_export_the_itanium_symbols() {
    let src = r#"
        template<class T> struct Box {
            T value;
            bool operator < (const Box<T>&) const;
        };
        template<> bool Box<int>::operator < (const Box<int>& rhs) const {
            return value < rhs.value;
        }
        struct DMatch {
            int distance;
            template<class U> bool operator < (const U&) const;
        };
        template<> bool DMatch::operator< <int>(const int& rhs) const {
            return distance < rhs;
        }
    "#;
    for arch in BOTH_ARCHES {
        let obj = gpucc_compile("operator_specializations.cpp", src, arch);
        let elf = common::parse_elf64(&obj);
        for name in ["_ZNK3BoxIiEltERKS0_", "_ZNK6DMatchltIiEEbRKT_"] {
            let sym = elf
                .defined_symbol(name)
                .unwrap_or_else(|| panic!("missing {name}"));
            assert_eq!(sym.bind, STB_GLOBAL);
        }
    }
}

#[test]
fn qualified_spaceship_and_conversion_templates_match_gxx() {
    let src = r#"
        extern "C" int printf(const char*, ...);
        struct Key { int value; int operator <=> (const Key&) const; };
        int Key::operator <=> (const Key& b) const { return value - b.value; }
        template<class T, int m, int n> struct Matx {
            T x;
            template<class T2> operator Matx<T2, m, n>() const;
        };
        template<class T, int m, int n> template<class T2>
        Matx<T, m, n>::operator Matx<T2, m, n>() const { return Matx<T2, m, n>{(T2)x}; }
        int main() {
            Key a{9}, b{4};
            Matx<int, 2, 3> c{3}; Matx<long, 2, 3> d = c;
            printf("%d %ld\n", a.operator<=>(b), d.x);
            return 0;
        }
    "#;
    differential(
        "qualified_spaceship",
        "qualified_spaceship",
        src,
        Std::Cxx20,
    );
}

#[test]
fn statement_labels_and_goto_match_gxx() {
    let src = r#"
        extern "C" int printf(const char*, ...);
        namespace ns { int twice(int n) { return n * 2; } }
        typedef int line_type;
        template<bool L2gradient> inline int ColFilter3x3Canny(int n) {
            int sum = 0;
            for (int i = 0; i < n; ++i) {
                ColFilter3x3CannyL1Loop:
                line_type line0x = ns::twice(i);
                sum += line0x;
            }
            while (n > 0) decrement: --n;
            if (L2gradient) positive: sum += 1;
            for (int j = 0; j < 2; ++j) more: sum += 2;
            return sum + n;
        }
        int jump(int n) {
            int sum = 0;
            if (!n) return 0;
            line_type: sum:
            int x = n;
            sum += x;
            if (--n) goto line_type;
            goto done;
            return -100;
            done: return sum;
        }
        int jump_into_body(int n) {
            if (n) goto inner;
            return -1;
            while (n > 0) {
                inner: int v = 1;
                n -= v;
            }
            return n;
        }
        int select(int n) {
            if (n == 1) goto done;
            return -1;
            done: int x = 9; return x;
        }
        int cases(int n) {
            switch (n) {
                case 0: goto other;
                other: case 1: return 3;
                default: return 4;
            }
        }
        struct Guard { int id; ~Guard() { printf("drop %d\n", id); } };
        void cleanup(int n) {
            Guard outer{10};
            again: Guard inner{n};
            if (--n > 0) goto again;
            { Guard nested{20}; if (!n) goto end; }
            printf("bad\n");
            end: ;
        }
        int main() {
            cleanup(3);
            printf("%d %d %d\n", cases(0), cases(1), cases(2));
            printf("%d %d\n", jump_into_body(4), jump_into_body(0));
            printf("%d %d %d %d %d\n", ColFilter3x3Canny<true>(4), jump(4), jump(0), select(0), select(1));
            return 0;
        }
    "#;
    differential("statement_labels", "statement_labels", src, Std::Cxx17);
}

#[test]
fn goto_observes_automatic_lifetimes() {
    let src = r#"
        extern "C" int printf(const char*, ...);
        struct Guard {
            int* count;
            Guard(int* p) : count(p) {}
            ~Guard() { ++*count; }
        };
        int main() {
            int dtor_count = 0;
            {
                int n = 0;
                again:
                Guard g(&dtor_count);
                if (++n < 3) goto again;
            }
            printf("%d\n", dtor_count);
            goto skip;
            { int x = 5; Guard skipped(&x); }
            int uninitialized;
            skip: uninitialized = dtor_count;
            return uninitialized != 3;
        }
    "#;
    differential("goto_lifetimes", "goto_lifetimes", src, Std::Cxx17);
    // The pure sandbox can't run the object. Verify that the backward edge
    // itself, rather than just normal block exit, has a Guard cleanup.
    use gpucc_ir::mir::MirOp;
    let mir = gpucc_fe::compile_pipeline(&[("goto.cpp", src)], &gpucc_algebra::SequentialBackend)
        .unwrap()
        .mir;
    let main = mir.funcs.iter().find(|f| f.name == "main").unwrap();
    let block = |b: usize| {
        let bb = &main.blocks[b];
        &main.insts[bb.start_inst as usize..(bb.start_inst + bb.inst_len) as usize]
    };
    let calls = |i: &gpucc_ir::mir::MirInst, name: &str| {
        i.op == MirOp::Call && main.call_symbols[i.src0 as usize] == name
    };
    // EH splitting may put an unconditional branch-only block between the
    // destructor call's normal continuation and the loop header.
    assert!(
        (0..main.blocks.len()).any(|b| {
            let [.., call, br] = block(b) else {
                return false;
            };
            if !calls(call, "_ZN5GuardD1Ev") || br.op != MirOp::Br {
                return false;
            }
            let mut to = br.src0 as usize;
            for _ in 0..main.blocks.len() {
                match block(to) {
                    [next] if next.op == MirOp::Br => to = next.src0 as usize,
                    insts => return to < b && insts.iter().any(|i| calls(i, "_ZN5GuardC1EPi")),
                }
            }
            false
        }),
        "missing Guard cleanup before the backedge: {main:?}"
    );
    for bad in [
        "int f() { goto skip; int x = 5; skip: return x; }",
        "struct G { G() {} }; void f() { goto skip; G g; skip: ; }",
        "struct G { ~G() {} }; void f() { goto skip; G g; skip: ; }",
    ] {
        let error =
            gpucc_fe::compile_pipeline(&[("bad.cpp", bad)], &gpucc_algebra::SequentialBackend)
                .err()
                .expect("goto must not bypass non-vacuous initialization");
        assert!(
            error.contains("goto `skip` crosses initialization"),
            "{error}"
        );
    }
}

#[test]
fn canny_label_before_neon_declaration() {
    let src = r#"
        template<bool L2gradient>
        inline void ColFilter3x3Canny(int16x8_t* p, int n) {
            for (int i = 0; i < n; ++i) {
                ColFilter3x3CannyL1Loop:
                int16x8_t line0x = p[i];
                p[i] = line0x;
            }
        }
        void filter(int16x8_t* p, int n) { ColFilter3x3Canny<false>(p, n); }
    "#;
    gpucc_compile("canny.cpp", src, gpucc_ir::TargetArch::AArch64);
}

#[test]
fn label_names_are_function_scoped() {
    for src in [
        "void f() { repeat: ; { repeat: ; } }",
        "void f() { goto missing; } void g() { missing: ; }",
        "void f() { goto next; int x = 1; next: x++; }",
        "void f() { default: ; }",
    ] {
        assert!(
            gpucc_fe::compile_pipeline(&[("bad.cpp", src)], &gpucc_algebra::SequentialBackend)
                .is_err(),
            "accepted invalid {src}"
        );
    }
}

const LAUNCH_NAMES: [&str; 5] = ["threadIdx", "blockIdx", "blockDim", "gridDim", "warpSize"];

// Force lazy imports with host address and field references. These functions
// are compiled but not linked; device code must never load these globals.
const LAUNCH_HOST: &str = r#"
    const uint3* tid_address() { return &threadIdx; }
    const uint3* bid_address() { return &blockIdx; }
    const dim3* bdim_address() { return &blockDim; }
    const dim3* gdim_address() { return &gridDim; }
    const int* warp_address() { return &warpSize; }
    unsigned host_x() { return threadIdx.x; }
"#;

const LAUNCH_BODY: &str = r#"
    out[0] = threadIdx.x; out[1] = threadIdx.y; out[2] = threadIdx.z;
    out[3] = blockIdx.x;  out[4] = blockIdx.y;  out[5] = blockIdx.z;
    out[6] = blockDim.x;  out[7] = blockDim.y;  out[8] = blockDim.z;
    out[9] = gridDim.x;   out[10] = gridDim.y;  out[11] = gridDim.z;
    out[12] = warpSize;
"#;

fn check_launch_elf(src: &str, host_references: bool) {
    for arch in BOTH_ARCHES {
        let obj = gpucc_compile("launch.cu", src, arch);
        let elf = common::parse_elf64(&obj);
        for name in LAUNCH_NAMES {
            assert!(elf.defined_symbol(name).is_none(), "defined {name}");
            if host_references {
                assert!(elf.has_reloc_against(name), "no host reference to {name}");
            } else {
                assert!(!elf.has_symbol(name), "spurious import {name}");
            }
        }
    }
}

fn check_launch_parameters(
    test: &str,
    header: &str,
    preprocessor: Option<&gpucc_preproc::Preprocessor>,
) {
    use gpucc_algebra::SequentialBackend;
    use gpucc_codegen::codegen_ptx::emit_ptx_module_with_arch;
    use gpucc_ir::mir::GlobalSectionKind;

    let source = |body: &str| {
        let src = format!("{header}\n{body}");
        match preprocessor {
            None => src,
            Some(pp) => {
                pp.preprocess_str(&src, std::path::Path::new("launch.cu"))
                    .expect("preprocess CUDA header")
                    .text
            }
        }
    };
    let declarations = source("");
    let compact: String = declarations.split_whitespace().collect();
    assert!(compact.contains("uint3__attribute__((device_builtin))externconstthreadIdx;"));
    let device = format!(
        r#"extern "C" __device__ void read_coords(unsigned* out) {{ {LAUNCH_BODY} }}
           extern "C" __global__ void coords(unsigned* out) {{ {LAUNCH_BODY} read_coords(out + 13); }}"#
    );
    check_launch_elf(&declarations, false);
    check_launch_elf(&source(LAUNCH_HOST), true);
    check_launch_elf(&source(&device), false);
    let src = source(&format!("{device}\n{LAUNCH_HOST}"));
    check_launch_elf(&src, true);
    let pipeline = gpucc_fe::compile_pipeline(&[("launch.cu", &src)], &SequentialBackend)
        .expect("compile device_launch_parameters.h and kernel");
    for name in LAUNCH_NAMES {
        let mut globals = pipeline.mir.globals.iter().filter(|g| g.name == name);
        let import = globals
            .next()
            .unwrap_or_else(|| panic!("missing import {name}"));
        assert_eq!(
            import.section,
            GlobalSectionKind::Extern,
            "unexpected definition for {name}"
        );
        assert_eq!(import.size, 0);
        assert!(globals.next().is_none(), "duplicate global: {name}");
    }
    let ptx = emit_ptx_module_with_arch(&pipeline.split.device, "sm_121").expect("emit sm_121");
    for kind in [".entry coords(", ".func read_coords("] {
        let body = ptx
            .split_once(kind)
            .and_then(|(_, s)| s.split_once('}'))
            .unwrap_or_else(|| panic!("missing {kind}:\n{ptx}"))
            .0;
        for reg in ["tid", "ctaid", "ntid", "nctaid"] {
            for axis in ["x", "y", "z"] {
                let pattern = format!("%{reg}.{axis}");
                assert!(
                    body.contains(&pattern),
                    "missing {pattern} in {kind}:\n{ptx}"
                );
            }
        }
        // PTX WARP_SZ is the constant 32, not a coordinate register.
        assert!(
            body.lines()
                .any(|line| line.contains("mov.b32 ") && line.ends_with(", 32;")),
            "missing warp width in {kind}:\n{ptx}"
        );
    }
    for name in LAUNCH_NAMES {
        assert!(!ptx.contains(name), "must not load {name}:\n{ptx}");
    }
    if let Some(tool) = common::try_ptxas() {
        let dir = scratch_dir(test);
        common::assemble_ptx_with(&tool, &dir, "coords", &ptx, "sm_121", false);
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[test]
fn cuda_builtin_declarations_do_not_define_or_hide_launch_parameters() {
    let header = r#"
        struct uint3 { unsigned int x, y, z; };
        struct dim3 { unsigned int x, y, z; };
        extern "C" {
            uint3 __attribute__((device_builtin)) extern const threadIdx;
            uint3 __attribute__((device_builtin)) extern const blockIdx;
            dim3  __attribute__((device_builtin)) extern const blockDim;
            dim3  __attribute__((device_builtin)) extern const gridDim;
            int   __attribute__((device_builtin)) extern const warpSize;
        }
    "#;
    check_launch_parameters("launch-params", header, None);
}

#[test]
fn real_cuda_13_5_device_launch_parameters() {
    use gpucc_preproc::{LangMode, PreprocConfig, PreprocTarget, Preprocessor};
    use std::path::Path;

    let test = "real_cuda_13_5_device_launch_parameters";
    if common::pure_sandbox() {
        common::skip_note(test, "GPUCC_PURE_SANDBOX=1");
        return;
    }
    let cudart = Path::new(common::NIX_CUDART_LIBDIR).with_file_name("include");
    let crt =
        Path::new("/nix/store/yigdg5858mhs9imdqp6qwc7sb2gbvwcb-cuda13.5-cuda_crt-13.5.79/include");
    if !cudart.join("device_launch_parameters.h").is_file()
        || !crt.join("crt/host_defines.h").is_file()
    {
        common::skip_note(test, "CUDA 13.5 cudart / crt headers not installed");
        return;
    }
    let mut cfg = PreprocConfig::new(
        PreprocTarget::host_linux(),
        LangMode::CudaDevice { sm_arch: 121 },
    );
    cfg.include_dirs = vec![cudart.clone(), crt.to_owned()];
    if let Some(tc) = cxx_support::host_toolchain() {
        cfg.builtin_system_dirs = cxx_support::system_include_dirs(tc, Std::Cxx17);
    }
    let pre = Preprocessor::with_new_cache(cfg);
    eprintln!(
        "[LIVE] {test}: {}",
        cudart.join("device_launch_parameters.h").display()
    );
    check_launch_parameters(test, "#include <device_launch_parameters.h>", Some(&pre));
}

#[test]
fn real_opencv_414_dmatch() {
    use gpucc_algebra::SequentialBackend;
    use gpucc_preproc::{LangMode, PreprocConfig, PreprocTarget, Preprocessor};
    use std::path::Path;

    let test = "real_opencv_414_dmatch";
    let Some(tc) = cxx_support::host_toolchain() else {
        common::skip_note(test, "sandbox or no host g++");
        return;
    };
    let headers =
        Path::new("/nix/store/7pvb0pxvg6rxpzyw1wpdklaskdxl8q4l-opencv-4.14.0/include/opencv4");
    if !headers.join("opencv2/core/types.hpp").is_file() {
        common::skip_note(test, "OpenCV 4.14 headers not installed");
        return;
    }
    let mut cfg = PreprocConfig::new(PreprocTarget::host_linux(), LangMode::Cxx17);
    cfg.include_dirs.push(headers.to_owned());
    cfg.builtin_system_dirs = cxx_support::system_include_dirs(tc, Std::Cxx17);
    let src = r#"
        #include <opencv2/core/types.hpp>
        int main() {
            cv::DMatch a(1, 2, 1.f), b(2, 1, 2.f);
            cv::Matx<int, 1, 2> x(7, 11);
            cv::Matx<float, 1, 2> y = x;
            cv::Matx<double, 1, 2> z = x.Matx::operator cv::Matx<double, 1, 2>();
            return (a < b && !(b < a) && a.DMatch::operator<(b)
                    && y.val[0] == 7.f && y.val[1] == 11.f && z.val[1] == 11.) ? 0 : 1;
        }
    "#;
    let pre = Preprocessor::with_new_cache(cfg)
        .preprocess_str(src, Path::new("dmatch.cpp"))
        .expect("preprocess OpenCV 4.14");
    let obj = common::compile_to_target(&[("dmatch.cpp", &pre.text)], tc.arch, &SequentialBackend)
        .expect("compile OpenCV 4.14");
    let dir = scratch_dir(test);
    let run = cxx_support::link_and_run(tc, Std::Cxx17, &dir, test, &obj, &[]);
    assert_eq!(run.code, Some(0));
    let _ = std::fs::remove_dir_all(dir);
    eprintln!(
        "[LIVE] {test}: compiled and ran DMatch and Matx from {}",
        headers.display()
    );
}
