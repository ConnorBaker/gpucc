// SFINAE, decltype, declval, ADL, initializer_list -- C++17 subset.
extern "C" int printf(const char*, ...);
namespace std {
typedef unsigned long size_t;
template <class E> class initializer_list {
    const E* _M_array; size_t _M_len;
    constexpr initializer_list(const E* a, size_t l) : _M_array(a), _M_len(l) {}
public:
    constexpr initializer_list() noexcept : _M_array(0), _M_len(0) {}
    constexpr size_t size() const noexcept { return _M_len; }
    constexpr const E* begin() const noexcept { return _M_array; }
    constexpr const E* end() const noexcept { return _M_array + _M_len; }
};
}
namespace tt {
template <class...> using void_t = void;
template <bool B, class T = void> struct enable_if {};
template <class T> struct enable_if<true, T> { using type = T; };
template <bool B, class T = void> using enable_if_t = typename enable_if<B, T>::type;
template <class T, class U> struct is_same { static constexpr bool value = false; };
template <class T> struct is_same<T, T> { static constexpr bool value = true; };
template <class T> T&& declval() noexcept;
template <class T> struct is_int { static constexpr bool value = false; };
template <> struct is_int<int> { static constexpr bool value = true; };
template <> struct is_int<long> { static constexpr bool value = true; };
}

struct HasSize { int n; int size() const { return n; } };
struct HasLen { int n; int length() const { return n * 10; } };
struct Plain { int n; };
struct Vec2 { int x, y; Vec2 operator+(const Vec2& o) const { return Vec2{x + o.x, y + o.y}; } };

// 1. SFINAE in partial specialization matching (void_t detection idiom, expression SFINAE).
template <class T, class = void> struct has_size { static constexpr bool value = false; };
template <class T> struct has_size<T, tt::void_t<decltype(tt::declval<const T&>().size())>> { static constexpr bool value = true; };
template <class T, class = void> struct has_nested_type { static constexpr int value = 0; };
template <class T> struct has_nested_type<T, tt::void_t<typename T::type>> { static constexpr int value = 1; };
template <class T, class U, class = void> struct addable { static constexpr bool value = false; };
template <class T, class U> struct addable<T, U, tt::void_t<decltype(tt::declval<T>() + tt::declval<U>())>> { static constexpr bool value = true; };
template <class T, class = void> struct kind { static constexpr int value = 0; };
template <class T> struct kind<T, tt::enable_if_t<tt::is_int<T>::value>> { static constexpr int value = 1; };
template <class T> struct kind<T*, void> { static constexpr int value = 2; };

static_assert(has_size<HasSize>::value && !has_size<HasLen>::value && !has_size<int>::value, "");
static_assert(has_nested_type<tt::enable_if<true, int>>::value == 1 && has_nested_type<tt::enable_if<false, int>>::value == 0, "");
static_assert(addable<int, long>::value && addable<Vec2, Vec2>::value && !addable<Vec2, int>::value && !addable<Plain, Plain>::value, "");
static_assert(kind<int>::value == 1 && kind<long>::value == 1 && kind<double>::value == 0 && kind<int*>::value == 2, "");

// 2. SFINAE on function template candidates: return type, default template argument, trailing decltype.
template <class T> tt::enable_if_t<tt::is_int<T>::value, int> classify(T) { return 1; }
template <class T> tt::enable_if_t<!tt::is_int<T>::value, int> classify(T) { return 2; }
template <class T, class = tt::enable_if_t<has_size<T>::value>> int measure(const T& t) { return t.size(); }
template <class T, tt::enable_if_t<!has_size<T>::value, int> = 0> int measure(const T& t) { return -t.n; }
template <class T> auto describe(const T& t, int) -> decltype(t.size()) { return t.size() + 1000; }
template <class T> auto describe(const T& t, long) -> decltype(t.length()) { return t.length() + 2000; }
template <class T> int describe(const T&, ...) { return 3000; }
template <class T> auto first_of(const T& t) -> decltype(*t.begin()) { return *t.begin(); }

// 3. decltype / decltype(auto) / declval.
int g_val(int v) { return v; }
static_assert(tt::is_same<decltype(g_val(1)), int>::value, "");
static_assert(tt::is_same<decltype(tt::declval<Vec2>() + tt::declval<Vec2>()), Vec2>::value, "");
static_assert(tt::is_same<decltype(tt::declval<HasSize&>().n), int>::value, "");
static_assert(tt::is_same<decltype((tt::declval<HasSize&>().n)), int&>::value, "");
static_assert(tt::is_same<decltype(tt::declval<const HasSize&>().size()), int>::value, "");
int& pick_ref(int& a, int&) { return a; }
decltype(auto) forward_ref(int& a, int& b) { return pick_ref(a, b); }
decltype(auto) forward_val(int a) { return a + 1; }
auto plain_auto(int& a) { return a; }
template <class T, class U> auto add(T a, U b) -> decltype(a + b) { return a + b; }
static_assert(tt::is_same<decltype(forward_ref(tt::declval<int&>(), tt::declval<int&>())), int&>::value, "");
static_assert(tt::is_same<decltype(forward_val(1)), int>::value, "");
static_assert(tt::is_same<decltype(add(1, 2L)), long>::value && tt::is_same<decltype(add(1, 2.5)), double>::value, "");

// 4. ADL.
namespace geo {
struct Pt { int x, y; };
int area(const Pt& p) { return p.x * p.y; }
Pt operator+(const Pt& a, const Pt& b) { return Pt{a.x + b.x, a.y + b.y}; }
bool operator==(const Pt& a, const Pt& b) { return a.x == b.x && a.y == b.y; }
template <class T> int scale(const T& p, int k) { return (p.x + p.y) * k; }
void swap(Pt& a, Pt& b) { Pt t = a; a = b; b = t; a.x += 100; }
namespace inner { struct Cell { int v; }; int weigh(Cell c) { return c.v * 3; } }
}
namespace other { int area(int) { return -1; } template <class T> int via_adl(const T& t) { return area(t) + scale(t, 2); } }

// 5. std::initializer_list<T>.
int sum(std::initializer_list<int> il) { int s = 0; for (int v : il) s += v; return s; }
template <class T> T maxof(std::initializer_list<T> il) { T m = *il.begin(); for (const T* p = il.begin(); p != il.end(); ++p) if (*p > m) m = *p; return m; }
struct Bag { int total; int count; Bag(std::initializer_list<int> il) : total(0), count((int)il.size()) { for (int v : il) total += v; } Bag(int a, int b) : total(a * b), count(-1) {} };
long sum_sizes(std::initializer_list<long> a, std::initializer_list<long> b) { long s = 0; for (long v : a) s += v; for (long v : b) s -= v; return s + (long)(a.size() * 100 + b.size()); }

int main() {
    HasSize hs{4}; HasLen hl{5}; Plain pl{6};
    printf("classify %d %d %d\n", classify(1), classify(2.5), classify(3L));
    printf("measure %d %d\n", measure(hs), measure(pl));
    printf("describe %d %d %d\n", describe(hs, 0), describe(hl, 0), describe(pl, 0));
    int a = 1, b = 2;
    forward_ref(a, b) = 40; int c = plain_auto(a);
    printf("decltype %d %d %d %ld %g\n", a, forward_val(5), c, add(1, 2L), add(1, 2.5));
    geo::Pt p{3, 4}, q{1, 1};
    geo::Pt r = p + q;
    printf("adl %d %d %d %d %d\n", area(p), area(r), (int)(r == geo::Pt{4, 5}), scale(p, 10), other::via_adl(q));
    swap(p, q);
    printf("adl swap %d %d %d %d\n", p.x, p.y, q.x, q.y);
    geo::inner::Cell cell{7};
    printf("adl nested %d\n", weigh(cell));
    printf("il %d %d %d %g\n", sum({1, 2, 3}), sum({}), maxof({3, 9, 4}), maxof({1.5, 0.5}));
    Bag b1{1, 2, 3}; Bag b2(3, 4); Bag b3 = {5, 6}; Bag b4{7, 8};
    printf("bag %d/%d %d/%d %d/%d %d/%d\n", b1.total, b1.count, b2.total, b2.count, b3.total, b3.count, b4.total, b4.count);
    std::initializer_list<int> il = {4, 5, 6};
    printf("il2 %d %d %ld\n", (int)il.size(), first_of(il), sum_sizes({1, 2, 3}, {10}));
    return 0;
}
