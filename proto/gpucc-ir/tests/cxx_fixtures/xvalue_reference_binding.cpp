extern "C" int printf(const char*, ...);
template <class T> struct rr { typedef T type; };
template <class T> struct rr<T&> { typedef T type; };
template <class T> struct rr<T&&> { typedef T type; };
template <class T> constexpr T&& fwd(typename rr<T>::type& t) noexcept { return static_cast<T&&>(t); }
template <class T> constexpr typename rr<T>::type&& mv(T&& t) noexcept { return static_cast<typename rr<T>::type&&>(t); }
void bump(int&& r) { r += 10; }
void bumpc(const int& r, int* p) { *p += 1; printf("alias %d\n", r); }
template <class T> void relay(T&& t) { bump(fwd<T>(t)); }
int&& pass(int&& r) { return static_cast<int&&>(r); }
struct S { int a; double d; };
double&& member(S&& s) { return static_cast<double&&>(s.d); }
int main() {
    int i = 5; long l = 6;
    int&& r = mv(i); r = 7;
    printf("i %d\n", i);
    bump(mv(i)); printf("i %d\n", i);
    relay(mv(i)); printf("i %d\n", i);
    bump(static_cast<int&&>(i)); printf("i %d\n", i);
    bumpc(mv(i), &i);
    int&& pr = pass(mv(i)); pr = 100; printf("i %d\n", i);
    const long& cl = mv(l); l = 9; printf("cl %ld\n", cl);
    S s{1, 2.5};
    double&& mr = member(mv(s)); mr = 4.5; printf("s.d %g\n", s.d);
    double&& rd = mv(s).d; rd = 8.0; printf("s.d %g\n", s.d);
    const int& lit = 42; int&& lit2 = 43; lit2++;
    printf("lit %d %d\n", lit, lit2);
    const long& conv = i; i = 0; printf("conv %ld\n", conv);
    return 0;
}
