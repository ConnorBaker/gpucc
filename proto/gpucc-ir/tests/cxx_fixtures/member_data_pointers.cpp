extern "C" int printf(const char*, ...);
extern "C" void* memcpy(void*, const void*, unsigned long);
struct Mid { char pad[3]; int m; };
struct S : Mid { int x; double y; int z; virtual void poly() {} };
struct Node { int v; Node* next; int S::* sel; };


int read(const S& s, int S::* p) { return s.*p; }
int readp(const S* s, int S::* p) { return s->*p; }
void write(S& s, int S::* p, int v) { s.*p = v; }
int S::* pick(int k) { return k == 0 ? &S::x : k == 1 ? &S::z : nullptr; }
bool isnull(int S::* p) { return p == nullptr; }
bool eq(int S::* a, int S::* b) { return a == b; }
long raw(int S::* p) { long r; memcpy(&r, &p, sizeof r); return r; }
long rawd(double S::* p) { long r; memcpy(&r, &p, sizeof r); return r; }

int main() {
    S s{};
    int S::* g_pz = &S::z;
    int S::* g_null = nullptr;
    int S::* g_zero_init{};
    const double S::* g_py = &S::y;
    s.m = 3; s.x = 4; s.y = 5.5; s.z = 6;
    int S::* px = &S::x;
    int S::* pb0_as_s = &S::x;
    int Mid::* pm = &Mid::m;
    int S::* pm_as_s = pm;           // non-zero base offset adjustment
    int S::* pm_direct = &S::m;      // type is int Mid::*, converted
    printf("sizes %d %d\n", (int)sizeof(px), (int)sizeof(int S::*));
    printf("read %d %d %d %d\n", read(s, px), read(s, g_pz), read(s, pb0_as_s), read(s, pm_as_s));
    printf("readp %d %d\n", readp(&s, pick(0)), readp(&s, pick(1)));
    write(s, pick(1), 66); write(s, pm_direct, 33);
    printf("after %d %d\n", s.z, s.m);
    printf("null %d %d %d %d\n", isnull(pick(2)), isnull(px), isnull(g_null), isnull(g_zero_init));
    printf("eq %d %d %d\n", eq(px, pick(0)), eq(px, g_pz), eq(pm_as_s, pm_direct));
    printf("raw %ld %ld %ld %ld %ld %ld\n", raw(px), raw(g_pz), raw(pb0_as_s), raw(pm_as_s), raw(nullptr), rawd(&S::y));
    printf("y %f\n", s.*g_py);
    int S::* arr[3] = { &S::x, &S::z, nullptr };
    int sum = 0;
    for (int i = 0; i < 3; ++i) if (arr[i]) sum += s.*arr[i];
    printf("sum %d\n", sum);
    Node n{7, nullptr, &S::x};
    printf("node %d\n", s.*(n.sel));
    int Node::* pv = &Node::v;
    Node* Node::* pn = &Node::next;
    Node n2{9, &n, nullptr};
    printf("chain %d %d\n", (n2.*pn)->*pv, n2.*pv);
    bool b = px ? true : false;
    printf("bool %d %d\n", b, !g_null);
    px = nullptr;
    printf("reassign %d %ld\n", px == nullptr, raw(px));
    return 0;
}
