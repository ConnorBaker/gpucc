// Deduction, partial specialization, traits, mangling of member pointers.
extern "C" int printf(const char*, ...);
namespace ns { struct W { int a; float f; int get() const { return a; } int inc(int d) { a += d; return a; } void nx() noexcept {} int lv() & { return 1; } int rv() && { return 2; } }; }
using ns::W;

template <class T> struct is_mp { static constexpr bool value = false; };
template <class T, class C> struct is_mp<T C::*> { static constexpr bool value = true; };
template <class T> struct is_mfp { static constexpr int value = 0; };
template <class R, class C, class... A> struct is_mfp<R (C::*)(A...)> { static constexpr int value = 1 + sizeof...(A); };
template <class R, class C, class... A> struct is_mfp<R (C::*)(A...) const> { static constexpr int value = 10 + sizeof...(A); };
template <class T> struct mp_class;
template <class T, class C> struct mp_class<T C::*> { using type = C; using member = T; };

template <class C, class T> T fetch(const C& c, T C::* p) { return c.*p; }
template <class C, class R, class... A> R invoke_pm(C& c, R (C::*f)(A...), A... a) { return (c.*f)(a...); }
template <class C, class R> R invoke_pmc(const C& c, R (C::*f)() const) { return (c.*f)(); }
template <class PM> int kind(PM) { return is_mfp<PM>::value * 100 + is_mp<PM>::value; }

// Non-inline functions whose mangled names embed member-pointer types (linked against g++-compiled callers).
int mangled_data(int W::* p, W* w) { return w->*p; }
int mangled_fn(int (W::*f)(int), W* w) { return (w->*f)(5); }
int mangled_cfn(int (W::*f)() const, const W& w) { return (w.*f)(); }
void mangled_nx(void (W::*f)() noexcept, W& w) { (w.*f)(); }
int mangled_ref(int (W::*f)() &, int (W::*g)() &&, W& w) { return (w.*f)() + (static_cast<W&&>(w).*g)(); }
int mangled_two(int W::* a, int W::* b, float W::* c) { return a == b; }
int mangled_rep(int (W::*f)(int), int (W::*g)(int), int (*h)(int (W::*)(int))) { return f == g && h != nullptr; }

static_assert(is_mp<int W::*>::value, "data mp");
static_assert(is_mp<int (W::*)(int)>::value, "fn mp is mp");
static_assert(!is_mp<int*>::value, "ptr is not mp");
static_assert(is_mfp<int (W::*)(int)>::value == 2, "");
static_assert(is_mfp<int (W::*)() const>::value == 10, "");
static_assert(is_mfp<int W::*>::value == 0, "");
static_assert(__is_same(mp_class<float W::*>::type, W), "");
static_assert(__is_same(mp_class<float W::*>::member, float), "");
static_assert(sizeof(int W::*) == 8 && sizeof(int (W::*)(int)) == 16 && alignof(int (W::*)(int)) == 8, "");

int main() {
    W w{41, 2.5f};
    printf("%d %f\n", fetch(w, &W::a), (double)fetch(w, &W::f));
    int r1 = invoke_pm(w, &W::inc, 1); int r2 = invoke_pmc(w, &W::get);
    printf("%d %d\n", r1, r2);
    printf("%d %d %d\n", kind(&W::a), kind(&W::inc), kind(&W::get));
    int r3 = mangled_data(&W::a, &w); int r4 = mangled_fn(&W::inc, &w); int r5 = mangled_cfn(&W::get, w);
    printf("%d %d %d\n", r3, r4, r5);
    mangled_nx(&W::nx, w);
    printf("%d %d %d\n", mangled_ref(&W::lv, &W::rv, w), mangled_two(&W::a, &W::a, &W::f), 3);
    printf("%d\n", mangled_rep(&W::inc, &W::inc, nullptr));
    return 0;
}
