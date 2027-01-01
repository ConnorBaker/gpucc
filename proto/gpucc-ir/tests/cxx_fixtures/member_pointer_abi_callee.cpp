// Compiled by gpucc-ir; called from a g++-compiled translation unit (member_pointer_abi_caller.cpp).
// Every function's mangled name embeds a member-pointer type, and member pointers cross the
// ABI boundary by value in both directions.
namespace ns {
struct Base { long pad; int base_fn(int v) { return v + (int)pad; } };
struct W : Base {
    int a; float f;
    int get() const { return a; }
    int inc(int d) { a += d; return a; }
    void nx() noexcept { a = -a; }
    int lv() & { return 1; }
    int rv() && { return 2; }
    virtual int vf(int v) { return a * v; }
    virtual int vg(int v) { return a - v; }
};
}
using ns::W;
typedef int (W::*WFn)(int);

int mangled_data(int W::* p, W* w) { return w->*p; }
int mangled_fn(int (W::*f)(int), W* w) { return (w->*f)(5); }
int mangled_cfn(int (W::*f)() const, const W& w) { return (w.*f)(); }
void mangled_nx(void (W::*f)() noexcept, W& w) { (w.*f)(); }
int mangled_ref(int (W::*f)() &, int (W::*g)() &&, W& w) { return (w.*f)() + (static_cast<W&&>(w).*g)(); }
int mangled_two(int W::* a, int W::* b, float W::* c) { return (a == b) + 2 * (c != nullptr); }
int mangled_rep(int (W::*f)(int), int (W::*g)(int), int (*h)(int (W::*)(int))) { return (f == g) + (h ? h(g) : 0); }

// Member pointers produced by gpucc-ir and consumed by g++.
int W::* give_data(int k) { return k == 0 ? &W::a : nullptr; }
float W::* give_float() { return &W::f; }
WFn give_fn(int k) {
    switch (k) {
        case 0: return &W::inc;
        case 1: return &W::vf;
        case 2: return &W::vg;
        case 3: return &W::base_fn;
        default: return nullptr;
    }
}
bool same_fn(WFn a, WFn b) { return a == b; }
bool is_null_fn(WFn f) { return f == nullptr; }
bool is_null_data(int W::* p) { return p == nullptr; }
