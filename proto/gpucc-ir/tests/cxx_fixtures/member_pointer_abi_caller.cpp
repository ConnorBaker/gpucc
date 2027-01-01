// Compiled by g++ -O2 and linked against the gpucc-ir object of member_pointer_abi_callee.cpp.
#include <cstdio>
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

int mangled_data(int W::* p, W* w);
int mangled_fn(int (W::*f)(int), W* w);
int mangled_cfn(int (W::*f)() const, const W& w);
void mangled_nx(void (W::*f)() noexcept, W& w);
int mangled_ref(int (W::*f)() &, int (W::*g)() &&, W& w);
int mangled_two(int W::* a, int W::* b, float W::* c);
int mangled_rep(int (W::*f)(int), int (W::*g)(int), int (*h)(int (W::*)(int)));
int W::* give_data(int k);
float W::* give_float();
WFn give_fn(int k);
bool same_fn(WFn a, WFn b);
bool is_null_fn(WFn f);
bool is_null_data(int W::* p);

static W* g_w;
static int through(int (W::*f)(int)) { return (g_w->*f)(3); }

int main() {
    W w; w.pad = 1000; w.a = 7; w.f = 1.5f; g_w = &w;
    // g++-made member pointers consumed by gpucc-ir code.
    std::printf("data %d\n", mangled_data(&W::a, &w));
    std::printf("fn %d %d %d\n", mangled_fn(&W::inc, &w), mangled_fn(&W::vf, &w), mangled_fn(&W::vg, &w));
    std::printf("base_fn %d\n", mangled_fn(&W::base_fn, &w));
    std::printf("cfn %d\n", mangled_cfn(&W::get, w));
    mangled_nx(&W::nx, w); std::printf("nx %d\n", w.a); mangled_nx(&W::nx, w);
    std::printf("ref %d\n", mangled_ref(&W::lv, &W::rv, w));
    std::printf("two %d %d\n", mangled_two(&W::a, &W::a, &W::f), mangled_two(&W::a, nullptr, nullptr));
    std::printf("rep %d %d\n", mangled_rep(&W::inc, &W::inc, through), mangled_rep(&W::inc, &W::vf, nullptr));
    // gpucc-ir-made member pointers consumed by g++ code.
    int W::* pd = give_data(0);
    std::printf("give_data %d null=%d/%d\n", w.*pd, (int)(give_data(1) == nullptr), (int)is_null_data(give_data(1)));
    std::printf("give_float %.1f\n", (double)(w.*give_float()));
    for (int k = 0; k < 4; ++k) {
        WFn f = give_fn(k);
        std::printf("give_fn[%d] %d\n", k, (w.*f)(2));
    }
    std::printf("null_fn %d %d %d\n", (int)(give_fn(9) == nullptr), (int)is_null_fn(nullptr), (int)is_null_fn(&W::vf));
    // Equality must agree no matter which compiler produced each operand.
    std::printf("same %d %d %d %d\n", (int)same_fn(give_fn(0), &W::inc), (int)same_fn(give_fn(1), &W::vf),
                (int)same_fn(give_fn(1), &W::vg), (int)(give_fn(3) == static_cast<WFn>(&W::base_fn)));
    return 0;
}
