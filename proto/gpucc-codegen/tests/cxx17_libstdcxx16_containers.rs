//! GCC 16 C++17 container regressions. The reduced, header-free examples also
//! exercise both object writers in a sandbox without a system toolchain.
mod common;
mod cxx_support;

use crate::common::compile_to_target;
use cxx_support::{BOTH_ARCHES, Std, differential, gpucc_compile};
use gpucc_algebra::SequentialBackend;

#[test]
fn explicit_instantiation_and_condition_declarations() {
    let src = r#"
        extern "C" int printf(const char*, ...);
        template<class T> struct Alloc { T value; };
        extern template class Alloc<char>;
        template<class T> int test(const T&) noexcept;
        extern template int test<int>(const int&) noexcept;
        template<class T> Alloc<T>& operator<<(Alloc<T>&, int);
        extern template Alloc<char>& operator<<(Alloc<char>&, int);
        int choose(int n) {
            int len = 8;
            int sum = 0;
            if (const unsigned len = n + 1) sum = len;
            else sum = len + 4;
            if (int x = sum + len; x > 10) return x;
            return -1;
        }
        int main() { printf("%d %d %d\n", choose(-1), choose(0), choose(3)); return 0; }
    "#;
    differential(
        "condition_declarations",
        "condition_declarations",
        src,
        Std::Cxx17,
    );
}

#[test]
fn nested_allocator_and_out_of_class_member_template() {
    let src = r#"
        extern "C" int printf(const char*, ...);
        namespace library {
          template<typename T> struct Alloc { using value_type = T; };
          template<class A> struct traits {
            using source_type = typename A::value_type;
            template<class T> struct rebind { using other = Alloc<T>; using source = source_type; };
          };
          inline namespace abi {
            template<class Elem, class A = Alloc<Elem>> struct Box;
            template<class T, class A> struct Box {
              using rebound = typename traits<A>::template rebind<T>;
              using pointer = typename rebound::other::value_type*;
              static_assert(__is_same(typename rebound::source, T));
              static const int slots = 2;
              mutable int hits;
              T data[slots];
              static const char* const names[];
              template<class Input> int copy(Input);
              friend bool operator==(const Box& a, const Box& b) { return a.data[0] == b.data[0]; }
            };
          }
          template<class T, class A> template<class It>
          int Box<T,A>::copy(It input) {
              static_assert(sizeof(T) != 0);
              pointer p(data);
              *p = *input;
              return *p;
          }
        }
        int main() {
            library::Box<int> a, b;
            library::Box<short> c;
            int v = 27;
            a.copy(&v); b.copy(&v); c.copy(&v);
            printf("%d %d %d %lu\n", a.data[0], c.data[0], a == b, sizeof(a));
            return 0;
        }
    "#;
    differential("nested_allocator", "nested_allocator", src, Std::Cxx17);
}

#[test]
fn empty_and_nonempty_base_offsets_and_deduction() {
    let src = r#"
        extern "C" int printf(const char*, ...);
        template<int I, class T> struct Element {
            T value;
            Element(T x) : value(x) { }
        };
        template<class T> struct Empty {};
        struct Pair : Empty<int>, Element<1,double>, Element<0,int> {
            using Tail = Element<1,double>;
            using Head = Element<0,int>;
            Pair(int i, double d) : Tail(d), Head(i) { }
        };
        static_assert(sizeof(Pair) == 16);
        static_assert(__is_base_of(Element<0,int>, Pair));
        template<int I, class T> T& get(Element<I,T>& v) { return v.value; }
        int main() {
            Pair p(14, 2.5);
            get<0>(p) = 21;
            printf("%d %.2f\n", get<0>(p), get<1>(p));
            return 0;
        }
    "#;
    differential("multiple_bases", "multiple_bases", src, Std::Cxx17);
}

#[test]
fn anonymous_union_and_relocation() {
    let src = r#"
        extern "C" int printf(const char*, ...);
        template<typename T> struct Buffer {
            unsigned long len;
            enum { capacity = 16 / sizeof(T) };
            union { T local[capacity]; unsigned long allocated; };
            void set(const T* p, unsigned long n) {
                len = n;
                if (const unsigned bytes = n * sizeof(T))
                    __builtin_memcpy(local, p, bytes);
            }
        };
        static_assert(sizeof(Buffer<int>) == 24);
        int main() {
            int x[3] = {7,8,9};
            Buffer<int> b;
            b.set(x, 3);
            printf("%lu: %d %d %d\n", b.len, b.local[0], b.local[1], b.local[2]);
            return 0;
        }
    "#;
    differential("anonymous_union", "anonymous_union", src, Std::Cxx17);
}

#[test]
fn templates_and_inline_definitions_are_checked_on_use() {
    let definitions = r#"
        struct A { };
        template<class T> class Derived : virtual public A { T field; };
        template<class T> struct Checked { static_assert(sizeof(T) > 1, "too narrow"); };
        extern Checked<char> object;
        inline int read() { return sizeof(object); }
    "#;
    for arch in BOTH_ARCHES {
        let _ = gpucc_compile("declarations.cpp", definitions, arch);
        let src = format!("{definitions}\nint use() {{ return read(); }}");
        let err = compile_to_target(&[("bad.cpp", &src)], arch, &SequentialBackend).unwrap_err();
        assert!(err.contains("too narrow"), "{err}");
        let src = "template<class T> struct X {}; extern template class X<int>; static_assert(false, \"after declaration\");";
        let err = compile_to_target(&[("bad.cpp", src)], arch, &SequentialBackend).unwrap_err();
        assert!(err.contains("after declaration"), "{err}");
    }
    assert_eq!(std::mem::size_of::<gpucc_ir::mir::MirInst>(), 16);
}

fn gcc16_available(dirs: &[std::path::PathBuf]) -> bool {
    dirs.iter().any(|p| {
        p.join("vector").is_file()
            && p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.split('.').next() == Some("16"))
    })
}

fn compare_headers(
    name: &str,
    src: &str,
    requirement: &str,
    available: fn(&[std::path::PathBuf]) -> bool,
) {
    use cxx_support::{
        arch_tag, assert_same_run, gpucc_compile_with_headers, link_and_run, live_toolchain,
        reference_run, scratch_dir, skip, system_include_dirs,
    };
    for arch in BOTH_ARCHES {
        let Some(tc) = live_toolchain(name, arch) else {
            continue;
        };
        let tag = format!("{name}-{}", arch_tag(arch));
        if !available(&system_include_dirs(tc, Std::Cxx17)) {
            skip(&tag, requirement);
            continue;
        }
        let obj = gpucc_compile_with_headers(&format!("{name}.cpp"), src, Std::Cxx17, tc);
        let dir = scratch_dir(&tag);
        let reference = reference_run(tc, Std::Cxx17, &dir, name, src);
        let ours = link_and_run(tc, Std::Cxx17, &dir, name, &obj, &[]);
        assert_same_run(&tag, &reference, &ours);
        eprintln!("[LIVE] {tag}: {}", ours.stdout.trim_end());
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// Run with a GCC 16 toolchain on PATH to exercise the unmodified libstdc++
/// headers. No hard-coded paths to Nix store objects or host sysroots.
#[test]
fn real_gcc16_headers_and_containers() {
    let name = "real_gcc16_headers_and_containers";
    let src = r#"
        #include <string>
        #include <iostream>
        #include <fstream>
        #include <sstream>
        #include <vector>
        #include <tuple>
        #include <algorithm>
        #include <memory>
        #include <cmath>
        #include <cstdio>
        int main() {
            std::vector<int> v;
            v.push_back(11);
            v.push_back(20);
            std::tuple<int,double> t(4, 2.5);
            std::string s("hello");
            std::string heap("this string needs more than fifteen bytes");
            std::string marker("*******/");
            std::printf("find=%lu\n", marker.find("*/"));
            auto p = std::make_unique<int>(37);
            std::vector<int> values{5, 8, 3};
            std::sort(values.begin(), values.end());
            std::stringstream out;
            out << "order: " << values[0] << values[1] << values[2] << std::endl;
            std::string text = out.str();
            std::printf("ptr=%d %s", *p, text.c_str());
            std::printf("%lu %lu %lu | %lu %d %d | %s %lu %c | %d %.2f\n",
                sizeof(v), sizeof(s), sizeof(t), v.size(), v[0], v[1],
                s.c_str(), heap.size(), heap[5], std::get<0>(t), std::get<1>(t));
            return 0;
        }
    "#;
    compare_headers(
        name,
        src,
        "compiler does not use GCC 16 libstdc++",
        gcc16_available,
    );
}

#[test]
fn default_arguments_prefix_increment_and_member_callables() {
    let src = r#"
        extern "C" int printf(const char*, ...);
        template<class T> struct Cursor {
            T* p;
            T& operator*() const { return *p; }
            Cursor& operator++() { ++p; return *this; }
            T* operator->() const { return p; }
        };
        struct Fun { int operator()(int a = 6) { return a + 7; } };
        struct Item { Fun fn; int value; };
        template<class T> int distance(T* first, T* last, int bias = 5) {
            return bias + (last - ++first);
        }
        int main() {
            Item items[2];
            Cursor<Item> c{items};
            c->value = 3;
            (++c)->value = 8;
            int i = 3;
            int k = 6 - ++i;
            printf("%d %d %d %d %d %d\n", distance(items,items+2), k,
                   i, items[0].value, (*c).value, c->fn());
            return 0;
        }
    "#;
    differential("member_callables", "member_callables", src, Std::Cxx17);
}

#[test]
fn declarations_guides_and_specialized_functions() {
    let src = r#"
        extern "C" int printf(const char*, ...);
        template<class T> struct Item { T n; };
        template<class T> Item(T) -> Item<T>;
        template<class T> T twice(T n) { return n+n; }
        template<> int twice<int>(int n) { return n+12; }
        template<class T> struct Derived : Item<T> {
            constexpr const T& get() const & noexcept { return this->n; }
        };
        int main() {
            Derived<int> d;
            d.n = 8;
            printf("%d %d %d\n", d.get(), twice(3), twice<int>(5));
            return 0;
        }
    "#;
    differential(
        "explicit_specialization",
        "explicit_specialization",
        src,
        Std::Cxx17,
    );
}

#[test]
fn anonymous_records_preserve_subobject_paths() {
    let src = r#"
        extern "C" int printf(const char*, ...);
        struct U { int tag; union { unsigned a; unsigned long b; }; int end; };
        struct S { int tag; struct { unsigned a; unsigned long b; }; int end; };
        union PackedTogether { struct { int i; long j; }; double d; };
        struct Outer {
            int tag;
            union { struct { int x; long y; }; double z; };
            long sum() const { return x + y; }
        };
        struct Init {
            int tag;
            union { struct { int x; long y; }; long z; };
            Init(int a) : tag(33), x(7), y(a) {}
        };
        struct Other { long n; };
        struct Derived : Other, Outer { };
        static_assert(sizeof(U) == 24 && alignof(U) == 8);
        static_assert(__builtin_offsetof(U, a) == 8 && __builtin_offsetof(U, b) == 8);
        static_assert(__builtin_offsetof(U, end) == 16);
        static_assert(sizeof(S) == 32 && alignof(S) == 8);
        static_assert(__builtin_offsetof(S, a) == 8 && __builtin_offsetof(S, b) == 16);
        static_assert(__builtin_offsetof(S, end) == 24);
        static_assert(sizeof(PackedTogether) == 16 && alignof(PackedTogether) == 8);
        static_assert(__builtin_offsetof(PackedTogether, j) == 8);
        static_assert(sizeof(Outer) == 24 && alignof(Outer) == 8);
        static_assert(__builtin_offsetof(Outer, x) == 8 && __builtin_offsetof(Outer, y) == 16);
        static_assert(__builtin_offsetof(Outer, z) == 8);
        int main() {
            U u{1, {27}, 4}; S s{2, {3, 44}, 5};
            PackedTogether t; t.i = 12; t.j = 18;
            Derived d; d.n = 97; d.tag = 8; d.x = 7;
            Outer* p = &d; p->y = 123;
            Init init(41);
            printf("%d %d %ld\n", init.tag, init.x, init.y);
            long Outer::*mp = &Outer::y;
            printf("%u %d %u %lu %d %d %ld %ld %ld %d %ld\n", u.a, u.end, s.a, s.b,
                   s.end, t.i, t.j, d.n, d.sum(), p->tag, p->*mp);
            return 0;
        }
    "#;
    differential("anonymous_records", "anonymous_records", src, Std::Cxx17);
}

#[test]
fn secondary_base_adjustments_and_null_conversions() {
    let src = r#"
        extern "C" int printf(const char*, ...);
        struct A { int a; };
        struct B { long b; long twice() const { return b * 2; } };
        struct Empty {};
        struct D : A, Empty, B { long via_this() { return twice(); } };
        B* implicit_cast(D* q) { return q; }
        B* explicit_cast(D* q) { return static_cast<B*>(q); }
        int is_null(B* p) { return p == nullptr; }
        int calls;
        D* once(D* q) { ++calls; return q; }
        static_assert(sizeof(D) == 16 && alignof(D) == 8);
        static_assert(__builtin_offsetof(D, b) == 8);
        int main() {
            D d{{55}, {}, {41}};
            D* dp = &d; D* empty = nullptr;
            B* bp = once(dp); B* bn = once(empty);
            B& br = d;
            printf("%d %d %d\n", static_cast<D*>(bp) == dp, static_cast<D*>(bn) == nullptr,
                   (void*)reinterpret_cast<B*>(dp) == (void*)dp);
            printf("%d %ld %ld %ld %ld %ld %d %d %d %d %d %d\n", d.a, d.twice(), d.via_this(),
                   br.b, bp->b, (char*)explicit_cast(dp) - (char*)dp, bp == dp,
                   is_null(empty), bn == nullptr, implicit_cast(empty) == nullptr,
                   explicit_cast(empty) == nullptr, calls);
            return 0;
        }
    "#;
    differential("secondary_base", "secondary_base", src, Std::Cxx17);
    let invalid = r#"
        struct V { int x; };
        template<class T> struct Via : virtual V { T y; };
        extern template class Via<int>;
        Via<int>* invalid(V* v) { return static_cast<Via<int>*>(v); }
    "#;
    for arch in BOTH_ARCHES {
        let err =
            compile_to_target(&[("downcast.cpp", invalid)], arch, &SequentialBackend).unwrap_err();
        assert!(err.contains("virtual base"), "{err}");
    }
}

#[test]
fn default_temporary_lifetimes_and_prefix_lvalues() {
    let src = r#"
        extern "C" int printf(const char*, ...);
        int made, destroyed, live, calls;
        int seed = 7;
        struct Guard {
            int id;
            Guard(int x) : id(x) { ++made; ++live; }
            ~Guard() { ++destroyed; --live; }
        };
        const Guard* grab(const Guard& g = Guard(seed)) { return &g; }
        int read(Guard g = Guard(seed));
        int read(Guard g) { return g.id + live; }
        int braced(const Guard& g = {seed}) { return g.id + live; }
        struct It {
            int n;
            It& operator++() { ++n; return *this; }
        };
        It& next(It& it) { ++calls; return it; }
        int main() {
            int seed = 93;
            int distinct = grab() != grab();
            int v = read();
            v += braced();
            It it{2}; It& ref = ++next(it);
            ++ref.n;
            int a[] = {1, 2, 3}; int i = 0;
            int& elem = ++a[i++];
            elem = 12;
            if (false && read()) return 1;
            printf("%d %d %d %d %d %d %d %d %d %d %d\n", distinct, made, destroyed,
                   live, v, seed, calls, it.n, i, a[0], a[1]);
            return 0;
        }
    "#;
    differential("default_lifetime", "default_lifetime", src, Std::Cxx17);
}

#[test]
fn rejected_substitutions_do_not_emit_declarations() {
    let src = r#"
        extern "C" int printf(const char*, ...);
        template<class T> struct Probe {
            struct Nested { int n; };
            Nested value;
            virtual ~Probe() { }
        };
        struct Item {
            template<class T, class = typename Probe<T>::missing> Item(T);
            Item(double) {}
        };
        static_assert(__is_constructible(Item, int));
        template<class...> using void_t = void;
        template<class T, class = void> struct Detect { static const int value = 8; };
        template<class T> struct Detect<T, void_t<typename Probe<T>::missing>> {
            static const int value = 2;
        };
        template<class T, class = typename Probe<T>::missing> int pick(T) { return 1; }
        int pick(...) { return 9; }
        template<class T> typename Probe<T>::missing ret(T) { return 3; }
        int ret(...) { return 4; }
        template<class T> int dual(T,T) { return 5; }
        int dual(...) { return 6; }
        int main() {
            printf("%d %d %d %d %d %d %d\n", pick(1), pick(2), ret(2L), Detect<char>::value,
                   dual(1,2), dual(1,2.5), dual<int>(1,2.5));
            return 0;
        }
    "#;
    let mir = gpucc_fe::compile_pipeline(&[("discard.cpp", src)], &SequentialBackend)
        .unwrap()
        .mir;
    // No rejected class, nested type, destructor, vtable, RTTI or reference
    // to a discarded declaration may escape substitution into the output.
    let names = mir
        .globals
        .iter()
        .map(|g| &g.name)
        .chain(
            mir.globals
                .iter()
                .flat_map(|g| g.relocs.iter().map(|r| &r.symbol)),
        )
        .chain(mir.funcs.iter().map(|f| &f.name))
        .chain(mir.externs.iter().map(|f| &f.name))
        .chain(mir.funcs.iter().flat_map(|f| &f.call_symbols))
        .chain(&mir.rodata_strings);
    for name in names {
        assert!(
            !name.contains("Probe") && !name.contains("Nested"),
            "{name}"
        );
    }
    differential(
        "discarded_candidate",
        "discarded_candidate",
        src,
        Std::Cxx17,
    );

    // A later real use of the same specialization must create a fresh and
    // complete declaration, including its nested types and vtable.
    let used = src.replace(
        "return 0;",
        "Probe<int> p; p.value.n = 7; printf(\"%d\\n\", p.value.n); return 0;",
    );
    let used_mir = gpucc_fe::compile_pipeline(&[("used.cpp", &used)], &SequentialBackend)
        .unwrap()
        .mir;
    assert!(used_mir.globals.iter().any(|g| g.name == "_ZTV5ProbeIiE"));
    assert!(used_mir.funcs.iter().any(|f| f.name == "_ZN5ProbeIiED1Ev"));
    differential("reused_candidate", "reused_candidate", &used, Std::Cxx17);
}

#[test]
fn out_of_line_conversion_operator_template() {
    let src = r#"
        extern "C" int printf(const char*, ...);
        template<typename T> struct Foo {
            T n;
            template<typename U> operator Foo<U>() const;
            operator int() const;
        };
        template<typename T> template<typename V>
        Foo<T>::operator Foo<V>() const { return Foo<V>{static_cast<V>(n + 5)}; }
        template<typename T> Foo<T>::operator int() const { return n + 19; }
        template<class T, int R, int C> struct Mat {
            T data[R*C];
            Mat(T v) { data[0] = v; }
            template<class U> operator Mat<U,R,C>() const;
        };
        template<class T, int R, int C> template<class U>
        Mat<T,R,C>::operator Mat<U,R,C>() const { return Mat<U,R,C>(data[0] + 2); }
        long first(Mat<long,1,1> m) { return m.data[0]; }
        int main() {
            Foo<int> a{7}; Foo<long> b = a;
            int k = a;
            Mat<int,1,1> m(8); Mat<long,1,1> n = m;
            printf("%ld %d %ld %ld\n", b.n, k, n.data[0], first(m));
            return 0;
        }
    "#;
    let mir = gpucc_fe::compile_pipeline(&[("conv.cpp", src)], &SequentialBackend)
        .unwrap()
        .mir;
    assert!(
        mir.funcs
            .iter()
            .any(|f| f.name == "_ZNK3FooIiEcvS_IT_EIlEEv")
    );
    assert!(
        mir.funcs
            .iter()
            .any(|f| f.name == "_ZNK3MatIiLi1ELi1EEcvS_IT_Li1ELi1EEIlEEv")
    );
    differential("conversion_op", "conversion_op", src, Std::Cxx17);
}

#[test]
fn empty_base_conflicts_and_secondary_rtti() {
    let src = r#"
        extern "C" int printf(const char*, ...);
        struct E {};
        struct L : E {};
        struct R : E {};
        struct Two : L, R { char n; };
        struct Own : E { E member; int n; };
        struct alignas(16) Tag {};
        struct Aligned : Tag { int n; };
        struct First { int a; };
        struct Mid {
            int i; long j;
            Mid(int x) : i(x), j(2*x) {}
            int read() const { return i; }
        };
        struct Both : First, Mid { Both() : Mid(13), First{9} {} };
        struct Hidden : First, private Mid { Hidden() : Mid(14), First{8} {} };
        static_assert(sizeof(Two) == 2 && __builtin_offsetof(Two, n) == 0);
        static_assert(__builtin_offsetof(Own, member) == 1);
        static_assert(sizeof(Aligned) == 16 && alignof(Aligned) == 16);
        static_assert(sizeof(Both) == 24 && __builtin_offsetof(Both, i) == 8);
        static_assert(!__is_standard_layout(Both) && !__is_standard_layout(Two));
        struct Raised { char c; alignas(16) int y; Raised() : c(1), y(2) {} };
        struct __attribute__((packed)) Packed : First, Raised { int t; };
        static_assert(sizeof(Packed) == 48 && __builtin_offsetof(Packed, t) == 36);
        int main() {
            Two t; L* l = &t; R* r = &t; Both b;
            int (Both::*pm)() const = &Both::read;
            printf("%d %d %d %ld\n", (E*)l == (E*)r, b.a, (b.*pm)(), b.j);
            try { throw b; } catch (const Mid& m) { printf("%d\n", m.read()); }
            catch (...) { printf("oops\n"); }
            try { throw Hidden(); } catch (const Mid&) { printf("private\n"); }
            catch (...) { printf("hidden\n"); }
            return 0;
        }
    "#;
    differential("empty_base_rtti", "empty_base_rtti", src, Std::Cxx17);
}

/// Supply the CUDA 13.5 cudart and crt include directories on CPLUS_INCLUDE_PATH.
/// This uses only the host ABI, not the CUDA driver, device or runtime library.
#[test]
fn real_cuda_13_5_anonymous_unions() {
    let name = "cuda_13_5_anonymous_unions";
    let src = r#"
        #include <cuda_runtime_api.h>
        #include <cuda.h>
        extern "C" int printf(const char*, ...);
        static_assert(sizeof(cudaPointerAttributes) == 88 && alignof(cudaPointerAttributes) == 8);
        static_assert(__builtin_offsetof(cudaPointerAttributes, localityDomainOrdinal) == 24);
        static_assert(__builtin_offsetof(cudaPointerAttributes, unused) == 24);
        static_assert(__builtin_offsetof(cudaPointerAttributes, reserved) == 32);
        using Wait = CUstreamBatchMemOpParams::CUstreamMemOpWaitValueParams_st;
        static_assert(sizeof(Wait) == 40 && alignof(Wait) == 8);
        static_assert(__builtin_offsetof(Wait, value64) == __builtin_offsetof(Wait, value));
        static_assert(sizeof(CUstreamBatchMemOpParams) == 48);
        static_assert(__builtin_offsetof(CUstreamBatchMemOpParams, waitValue.value) == 16);
        static_assert(__builtin_offsetof(CUstreamBatchMemOpParams, waitValue.value64) == 16);
        static_assert(__builtin_offsetof(CUstreamBatchMemOpParams, waitValue.flags) == 24);
        int main() {
            cudaPointerAttributes a; a.localityDomainOrdinal = 27; a.reserved[0] = 71;
            CUstreamBatchMemOpParams op; op.waitValue.flags = 8; op.waitValue.value64 = 12345678901ULL;
            printf("%d %ld %u %llu\n", a.localityDomainOrdinal, a.reserved[0], op.waitValue.flags,
                   (unsigned long long)op.waitValue.value64);
            return 0;
        }
    "#;
    compare_headers(
        name,
        src,
        "CUDA 13.5 headers not on the compiler's search path",
        |dirs| {
            dirs.iter().any(|dir| {
                std::fs::read_to_string(dir.join("cuda_runtime_api.h")).is_ok_and(|text| {
                    text.lines().any(|line| {
                        line.split_whitespace()
                            .eq(["#define", "CUDART_VERSION", "13050"])
                    })
                })
            })
        },
    );
}

#[test]
fn real_gcc16_stream_virtual_bases() {
    let name = "stream_virtual_bases";
    let src = r#"
        #include <iostream>
        #include <fstream>
        #include <sstream>
        #include <cstdio>
        std::ios* out_base(std::ostream* p) { return p; }
        std::ios* in_base(std::istream* p) { return p; }
        std::ios_base* parent(std::ostream* p) { return p; }
        int main() {
            std::stringstream ss;
            std::iostream& both = ss;
            std::ostringstream out;
            std::ifstream in;
            both << 37;
            out << 12;
            std::printf("%lu %lu %lu %ld %ld %ld %d %d %d %d %d %d\n",
                sizeof(std::iostream), sizeof(out), sizeof(in),
                (char*)out_base(&both) - (char*)&both, (char*)out_base(&out) - (char*)&out,
                (char*)in_base(&in) - (char*)&in, out_base(&both) == in_base(&both),
                out_base(nullptr) == nullptr, in_base(nullptr) == nullptr,
                (void*)parent(&both) == (void*)out_base(&both), out.good(), in.good());
            return 0;
        }
    "#;
    compare_headers(
        name,
        src,
        "compiler does not use GCC 16 libstdc++",
        gcc16_available,
    );
}

#[test]
fn pointer_qualification_conversions_and_partial_explicit_nttp_call_deduction() {
    let src = r#"
        extern "C" int printf(const char*, ...);
        namespace cute {
          template <int M, int N> struct Shape {};
          template <int S0, int S1> struct Stride {};
          template <typename Sh, typename St> struct Layout;
          template <int M, int N, int S0, int S1>
          struct Layout<Shape<M, N>, Stride<S0, S1>> {
            int base;
            constexpr Layout(int b = 0) : base(b) {}
            constexpr int operator()(int r, int c) const { return base + r * S0 + c * S1; }
          };
          template <int M, int N, int K, typename T>
          void gemm_tile(
              const T* A,
              const T* B,
              T* C,
              const Layout<Shape<M, K>, Stride<K, 1>>& layA,
              const Layout<Shape<K, N>, Stride<1, K>>& layB,
              const Layout<Shape<M, N>, Stride<N, 1>>& layC
          ) {
            for (int i = 0; i < M; ++i)
              for (int j = 0; j < N; ++j)
                for (int p = 0; p < K; ++p)
                  C[layC(i, j)] += A[layA(i, p)] * B[layB(p, j)];
          }
        }
        template <class T> int multi_ptr_ok(const T * const * p) { return **p; }
        template <class T> int multi_ptr_probe(const T **, int) { return 1; }
        int multi_ptr_probe(void *, long) { return 2; }
        int main() {
          int A[8] = {1,2,3,4, 2,1,0,3};
          int B[12] = {1,2,0,1, 3,0,1,2, 1,1,2,1};
          int C[6] = {0,0,0,0,0,0};
          cute::Layout<cute::Shape<2,4>, cute::Stride<4,1>> layA(0);
          cute::Layout<cute::Shape<4,3>, cute::Stride<1,4>> layB(0);
          cute::Layout<cute::Shape<2,3>, cute::Stride<3,1>> layC(0);
          cute::gemm_tile<2, 3, 4>(A, B, C, layA, layB, layC);
          int v = 9;
          int *pv = &v;
          int **ppv = &pv;
          printf("%d %d %d %d\n", C[0], C[5], multi_ptr_ok(ppv), multi_ptr_probe(ppv, 0));
          return 0;
        }
    "#;
    differential(
        "ptr_qual_conv_deduction",
        "ptr_qual_conv_deduction",
        src,
        Std::Cxx17,
    );
}
