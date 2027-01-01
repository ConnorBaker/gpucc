#include <type_traits>
#include <utility>
#include <initializer_list>
#include <limits>
extern "C" int printf(const char*, ...);

struct Tracker {
    int v; int moved;
    Tracker(int x) : v(x), moved(0) {}
    Tracker(const Tracker& o) : v(o.v), moved(0) {}
    Tracker(Tracker&& o) noexcept : v(o.v), moved(1) { o.v = -1; }
};

static_assert(std::is_same_v<int, int>, "");
static_assert(!std::is_same_v<int, const int>, "");
static_assert(std::is_same_v<std::conditional_t<true, int, long>, int>, "");
static_assert(std::is_same_v<std::conditional_t<false, int, long>, long>, "");
static_assert(std::is_same_v<std::decay_t<const int&>, int>, "");
static_assert(std::is_same_v<std::decay_t<int[3]>, int*>, "");
static_assert(std::is_same_v<std::decay_t<int(int)>, int(*)(int)>, "");
static_assert(std::is_same_v<std::enable_if_t<true, char>, char>, "");
static_assert(std::is_same_v<std::void_t<int, long>, void>, "");
static_assert(std::is_same_v<std::remove_reference_t<int&&>, int>, "");
static_assert(std::is_same_v<std::add_const_t<int>, const int>, "");
static_assert(std::is_same_v<std::make_unsigned_t<int>, unsigned>, "");
static_assert(std::is_integral_v<long> && !std::is_integral_v<float> && std::is_floating_point_v<double>, "");
static_assert(std::is_pointer_v<int*> && !std::is_pointer_v<int>, "");
static_assert(std::is_member_object_pointer_v<int Tracker::*>, "");
static_assert(std::is_member_function_pointer_v<int (Tracker::*)()>, "");
static_assert(std::is_nothrow_move_constructible_v<Tracker>, "");
static_assert(std::is_copy_constructible_v<Tracker> && !std::is_default_constructible_v<Tracker>, "");
static_assert(std::is_convertible_v<int, long> && !std::is_convertible_v<Tracker, int>, "");
static_assert(std::is_base_of_v<std::true_type, std::is_same<int, int>>, "");
static_assert(std::integer_sequence<int, 1, 2, 3>::size() == 3, "");
static_assert(std::make_index_sequence<4>::size() == 4, "");
static_assert(std::numeric_limits<int>::max() == 2147483647, "");
static_assert(std::numeric_limits<unsigned char>::max() == 255, "");
static_assert(std::numeric_limits<long>::min() < 0 && std::numeric_limits<int>::is_signed && std::numeric_limits<int>::digits == 31, "");

template <class T, class = void> struct has_type : std::false_type {};
template <class T> struct has_type<T, std::void_t<typename T::type>> : std::true_type {};
static_assert(has_type<std::enable_if<true, int>>::value && !has_type<std::enable_if<false, int>>::value, "");

template <class T> std::enable_if_t<std::is_integral_v<T>, int> classify(T) { return 1; }
template <class T> std::enable_if_t<std::is_floating_point_v<T>, int> classify(T) { return 2; }
template <class T> std::enable_if_t<std::is_pointer_v<T>, int> classify(T) { return 3; }

template <class T> Tracker relay(T&& t) { return Tracker(std::forward<T>(t)); }

template <std::size_t... I> constexpr int sum_sq(std::index_sequence<I...>) { return ((int(I) * int(I)) + ... + 0); }
template <class T, T... V> constexpr T sum_seq(std::integer_sequence<T, V...>) { return (V + ... + T(0)); }

int sum_il(std::initializer_list<int> il) { int s = 0; for (const int* p = il.begin(); p != il.end(); ++p) s += *p; return s + (int)il.size() * 1000; }
int sum_range(std::initializer_list<int> il) { int s = 0; for (int v : il) s += v; return s; }

int main() {
    int x = 0; double d = 0; int* p = &x;
    printf("classify %d %d %d\n", classify(x), classify(d), classify(p));
    Tracker a(5);
    Tracker b = relay(a);
    Tracker c = relay(std::move(a));
    Tracker e = std::move(b);
    printf("fwd %d/%d %d/%d %d/%d a=%d b=%d\n", b.v, b.moved, c.v, c.moved, e.v, e.moved, a.v, b.v);
    printf("seq %d %d\n", sum_sq(std::make_index_sequence<5>{}), sum_seq(std::integer_sequence<int, 3, 4, 5>{}));
    printf("il %d %d\n", sum_il({1, 2, 3, 4}), sum_range({10, 20, 30}));
    std::initializer_list<int> il = {7, 8, 9};
    printf("il2 %d %d\n", (int)il.size(), *il.begin() + *(il.end() - 1));
    printf("lim %d %d %ld %u %d\n", std::numeric_limits<int>::max(), std::numeric_limits<int>::min(), std::numeric_limits<long>::max(), std::numeric_limits<unsigned>::max(), (int)std::numeric_limits<char>::is_signed);
    printf("lim2 %d %d %d\n", (int)std::numeric_limits<short>::max(), std::numeric_limits<double>::digits, std::numeric_limits<float>::max_exponent);
    std::pair<int, long> pr(3, 4L);
    std::pair<int, long> pr2 = std::make_pair(5, 6L);
    int s1 = 1, s2 = 2; std::swap(s1, s2);
    printf("pair %d %ld %d %ld swap %d %d\n", pr.first, pr.second, pr2.first, pr2.second, s1, s2);
    int old_s1 = std::exchange(s1, 9);
    printf("exch %d %d\n", old_s1, s1);
    return 0;
}
