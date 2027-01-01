// C++20 concepts, requires-clauses, requires-expressions, abbreviated function templates.
extern "C" int printf(const char*, ...);
namespace tt {
template <class T, class U> struct is_same { static constexpr bool value = false; };
template <class T> struct is_same<T, T> { static constexpr bool value = true; };
template <class T> T&& declval() noexcept;
template <class T> struct is_integral { static constexpr bool value = false; };
template <> struct is_integral<char> { static constexpr bool value = true; };
template <> struct is_integral<int> { static constexpr bool value = true; };
template <> struct is_integral<long> { static constexpr bool value = true; };
template <class T> struct is_floating { static constexpr bool value = false; };
template <> struct is_floating<float> { static constexpr bool value = true; };
template <> struct is_floating<double> { static constexpr bool value = true; };
}
template <class T, class U> concept SameAs = tt::is_same<T, U>::value && tt::is_same<U, T>::value;
template <class T> concept Integral = tt::is_integral<T>::value;
template <class T> concept Floating = tt::is_floating<T>::value;
template <class T> concept Arithmetic = Integral<T> || Floating<T>;
template <class T> concept Sized = requires(const T& t) { { t.size() } -> SameAs<int>; };
template <class T> concept Addable = requires(T a, T b) { a + b; };
template <class T> concept HasValueType = requires { typename T::value_type; };
template <class T> concept Incrementable = requires(T t) { ++t; t++; requires Integral<T>; };
template <class T> concept NothrowSized = requires(const T& t) { { t.size() } noexcept; };
template <class T> concept SmallSized = Sized<T> && sizeof(T) <= 4;
template <class F, class A> concept CallableWith = requires(F f, A a) { f(a); };

struct Box { int n; using value_type = int; int size() const { return n; } };
struct Big { int n; int pad[4]; int size() const noexcept { return n * 2; } };
struct NoSize { int n; };
struct V2 { int x, y; V2 operator+(const V2& o) const { return V2{x + o.x, y + o.y}; } };
struct LongSize { long size() const { return 1; } };

static_assert(Integral<int> && !Integral<double> && Floating<float> && Arithmetic<long> && !Arithmetic<Box>, "");
static_assert(Sized<Box> && Sized<Big> && !Sized<NoSize> && !Sized<int> && !Sized<LongSize>, "");
static_assert(Addable<int> && Addable<V2> && !Addable<Box>, "");
static_assert(HasValueType<Box> && !HasValueType<Big>, "");
static_assert(Incrementable<int> && !Incrementable<double> && !Incrementable<Box>, "");
static_assert(NothrowSized<Big> && !NothrowSized<Box>, "");
static_assert(SmallSized<Box> && !SmallSized<Big>, "");
static_assert(SameAs<int, int> && !SameAs<int, long>, "");

// requires-clause on templates (leading and trailing), overloads ordered by constraints.
template <class T> requires Integral<T> int kind(T) { return 1; }
template <class T> requires Floating<T> int kind(T) { return 2; }
template <class T> int kind(T) requires Sized<T> { return 3; }
template <class T> requires (!Arithmetic<T> && !Sized<T>) int kind(T) { return 4; }

// constrained template parameters and abbreviated function templates.
template <Integral T> T twice(T v) { return v + v; }
template <Floating T> T twice(T v) { return v * 2 + 0.5; }
int measure(const Sized auto& s) { return s.size(); }
int measure(const auto& s) { return -1; }
auto sum2(Arithmetic auto a, Arithmetic auto b) { return a + b; }
auto first(auto a, auto...) { return a; }
template <class T> int rank(T) { return 0; }
template <Sized T> int rank(T) { return 1; }
template <SmallSized T> int rank(T) { return 2; }

// constrained class templates and member functions.
template <class T> struct Wrap {
    T v;
    int describe() const requires Sized<T> { return v.size() + 100; }
    int describe() const requires (!Sized<T>) { return 7; }
    template <Integral U> int plus(U u) const { return (int)u + 1; }
};
template <class T> struct Holder { static constexpr int tag = 0; };
template <Integral T> struct Holder<T> { static constexpr int tag = 1; };
template <Sized T> struct Holder<T> { static constexpr int tag = 2; };
static_assert(Holder<double>::tag == 0 && Holder<int>::tag == 1 && Holder<Box>::tag == 2, "");

// requires-expression used directly as a bool, and `if constexpr`.
template <class T> int probe(const T& t) {
    if constexpr (requires { t.size(); }) return t.size() + 10;
    else if constexpr (Arithmetic<T>) return (int)t;
    else return -5;
}
template <class F, class A> requires CallableWith<F, A> auto call(F f, A a) { return f(a); }
template <class T> constexpr bool can_add = requires(T t) { t + t; };

int main() {
    Box b{3}; Big g{4}; NoSize n{5}; V2 v{1, 2};
    printf("kind %d %d %d %d %d\n", kind(1), kind(2.5), kind(b), kind(n), kind('c'));
    printf("twice %d %g %ld\n", twice(21), twice(1.25), twice(5L));
    printf("measure %d %d %d %d\n", measure(b), measure(g), measure(n), measure(7));
    printf("sum2 %d %g %g\n", sum2(1, 2), sum2(1, 2.5), sum2(1.5f, 2));
    printf("first %d %g\n", first(9, 8, 7.5), first(2.5));
    printf("rank %d %d %d %d\n", rank(1), rank(g), rank(b), rank(n));
    Wrap<Box> wb{b}; Wrap<int> wi{4};
    printf("wrap %d %d %d %d\n", wb.describe(), wi.describe(), wb.plus(3), wi.plus('a'));
    printf("probe %d %d %d %d\n", probe(b), probe(2.9), probe(n), probe(v));
    printf("call %d %g\n", call([](int x) { return x * 3; }, 4), call([](double d) { return d / 2; }, 5.0));
    printf("req %d %d %d\n", (int)can_add<Box>, (int)can_add<V2>, (int)can_add<int>);
    return 0;
}
