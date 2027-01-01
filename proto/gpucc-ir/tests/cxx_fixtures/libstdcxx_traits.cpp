// Every assertion below is evaluated by gpucc-ir against the REAL, unmodified libstdc++ headers.
#include <type_traits>
#include <utility>
#include <initializer_list>
#include <limits>
struct Tracker { int v; int moved; Tracker(int x) : v(x), moved(0) {} Tracker(const Tracker& o) : v(o.v), moved(0) {} Tracker(Tracker&& o) noexcept : v(o.v), moved(1) { o.v = -1; } };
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
static_assert(std::is_same_v<std::decay<int[3]>::type, int*>, "");
static_assert(std::is_same_v<std::decay_t<int[]>, int*>, "");
static_assert(std::is_same_v<std::remove_extent_t<int[3]>, int>, "");
static_assert(std::extent_v<int[3]> == 3 && std::rank_v<int[3][4]> == 2, "");
static_assert(std::is_convertible_v<int, long>, "");
static_assert(!std::is_convertible_v<Tracker, int>, "");
static_assert(std::is_convertible_v<int, Tracker>, "");
static_assert(!std::is_convertible_v<int*, int>, "");
static_assert(std::is_convertible<Tracker&, const Tracker&>::value, "");
static_assert(std::is_same_v<decltype(std::declval<int>()), int&&>, "");
static_assert(std::__or_<std::is_void<int>, std::is_function<long>, std::is_array<long>>::value == false, "");
static_assert(!std::is_void<int>::value && !std::is_function<long>::value && !std::is_array<long>::value, "");
static_assert(std::is_convertible<int, long>::value, "");
static_assert(std::extent<int[3]>::value == 3, "");
static_assert(std::rank<int[3][4]>::value == 2, "");
static_assert(std::rank<int[3]>::value == 1, "");
static_assert(std::extent<int[3][4], 1>::value == 4, "");
static_assert(std::is_move_constructible<int>::value, "");
static_assert(std::is_move_assignable<int>::value, "");
static_assert(std::is_nothrow_move_constructible<int>::value, "");
static_assert(std::is_nothrow_move_assignable<int>::value, "");
static_assert(std::__and_<std::is_nothrow_move_constructible<int>, std::is_nothrow_move_assignable<int>>::value, "");
static_assert(std::is_swappable_v<int>, "");
static_assert(std::is_nothrow_swappable_v<int>, "");
extern "C" int printf(const char*, ...);
int main() { printf("traits ok\n"); return 0; }
