//! GCC 16 C++17 container regressions. The reduced, header-free examples also
//! exercise both object writers in a sandbox without a system toolchain.
mod cxx_support;

use cxx_support::{BOTH_ARCHES, Std, differential, gpucc_compile};
use gpucc_ir::{algebra::SequentialBackend, compile_to_target};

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

/// Run with a GCC 16 toolchain on PATH to exercise the unmodified libstdc++
/// headers. No hard-coded paths to Nix store objects or host sysroots.
#[test]
fn real_gcc16_headers_and_containers() {
    use cxx_support::{
        assert_same_run, gpucc_compile_with_headers, host_toolchain, link_and_run, reference_run,
        scratch_dir, skip, system_include_dirs,
    };
    let name = "real_gcc16_headers_and_containers";
    let Some(tc) = host_toolchain() else {
        skip(name, "no native C++ compiler");
        return;
    };
    if !system_include_dirs(tc, Std::Cxx17).iter().any(|p| {
        p.join("vector").is_file()
            && p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.split('.').next() == Some("16"))
    }) {
        skip(name, "native compiler does not use GCC 16 libstdc++");
        return;
    }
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
    let obj = gpucc_compile_with_headers("containers.cpp", src, Std::Cxx17, tc);
    let dir = scratch_dir(name);
    let reference = reference_run(tc, Std::Cxx17, &dir, name, src);
    let ours = link_and_run(tc, Std::Cxx17, &dir, name, &obj, &[]);
    assert_same_run(name, &reference, &ours);
    eprintln!("[LIVE] {name}: {}", ours.stdout.trim_end());
    std::fs::remove_dir_all(dir).unwrap();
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
