extern "C" int printf(const char*, ...);
struct K {
    int v;
    K(int x) : v(x) {}
    int get() const { return v; }
    virtual int vf() { return v + 1; }
    static int twice(int x) { return 2 * x; }
    static int outside(int x);
    int later() const;
    inline int later_inline() const;
};
inline int K::later_inline() const { return v * 7; }
inline int helper(int x) { return x * 2; }
constexpr int sq(int x) { return x * x; }
static int tu_local(int x) { return x + 1000; }
template <class F> int apply(F f, int x) { return f(x); }
int use_a(K& k);
int use_b(K& k);
