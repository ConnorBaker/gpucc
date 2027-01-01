extern "C" int printf(const char*, ...);
extern "C" void* memcpy(void*, const void*, unsigned long);
struct A {
    int k;
    int add(int v) { return k + v; }
    int addc(int v) const { return k + v + 100; }
    virtual int vf(int v) { return k * v; }
    virtual int vg(int v) const { return k * v + 1; }
    virtual ~A() {}
    static int sf(int v) { return v + 1; }
};
struct B : A {
    int j;
    int vf(int v) override { return k * v + 1000 + j; }
    int bonly(int v) { return j - v; }
};
struct NP { long q; int nv2(int a) { return a + (int)q; } };
struct MI : NP { int w; virtual int one() { return 1 + w; } virtual int two() { return 20 + w; } int mine() { return w; } };

typedef int (A::*PMF)(int);
typedef int (A::*PMFC)(int) const;

int call(A& a, PMF f, int v) { return (a.*f)(v); }
int callp(A* a, PMF f, int v) { return (a->*f)(v); }
int callc(const A& a, PMFC f, int v) { return (a.*f)(v); }
PMF pick(int k) { return k == 0 ? &A::add : k == 1 ? &A::vf : nullptr; }
bool isnull(PMF f) { return f == nullptr; }
bool eq(PMF a, PMF b) { return a == b; }
void raw(const char* tag, PMF f) { long r[2]; memcpy(r, &f, sizeof r); printf("%s ptr_is_small=%d ptr=%ld adj=%ld\n", tag, r[0] >= 0 && r[0] < 4096, (r[0] >= 0 && r[0] < 4096) ? r[0] : 0, r[1]); }
template <class PM> void rawt(const char* tag, PM f) { long r[2]; memcpy(r, &f, sizeof r); printf("%s small=%d ptr=%ld adj=%ld\n", tag, r[0] >= 0 && r[0] < 4096, (r[0] >= 0 && r[0] < 4096) ? r[0] : 0, r[1]); }


int main() {
    A a; a.k = 3;
    PMF g_pmf = &A::add;
    PMF g_vpmf = &A::vf;
    PMF g_null{};
    B b; b.k = 5; b.j = 7;
    printf("sizeof %d\n", (int)sizeof(PMF));
    printf("nv %d %d\n", call(a, &A::add, 10), callp(&b, &A::add, 10));
    printf("v %d %d\n", call(a, &A::vf, 10), call(b, &A::vf, 10));
    printf("c %d %d\n", callc(a, &A::addc, 1), callc(b, &A::vg, 2));
    printf("pick %d %d %d\n", call(a, pick(0), 1), call(b, pick(1), 2), isnull(pick(2)));
    printf("glob %d %d %d\n", call(b, g_pmf, 1), call(b, g_vpmf, 2), isnull(g_null));
    printf("eq %d %d %d %d\n", eq(&A::add, pick(0)), eq(&A::vf, pick(1)), eq(&A::add, &A::vf), eq(nullptr, g_null));
    raw("add", &A::add); raw("vf", &A::vf); raw("null", nullptr);
    int (A::*vg)(int) const = &A::vg;
    rawt("vg", vg);
    int (B::*bo)(int) = &B::bonly;
    int (B::*bfromA)(int) = &A::add;
    printf("b %d %d\n", (b.*bo)(1), (b.*bfromA)(2));
    MI m; m.q = 200; m.w = 5;
    int (MI::*m1)() = &MI::one;
    int (MI::*m2)() = &MI::two;
    int (NP::*npnv)(int) = &NP::nv2;
    int (MI::*m2b)(int) = npnv;
    int (MI::*nv2)(int) = &MI::nv2;
    int (MI::*mine)() = &MI::mine;
    printf("mi %d %d %d %d %d\n", (m.*m1)(), (m.*m2)(), (m.*m2b)(3), (m.*nv2)(1), (m.*mine)());
    rawt("m1", m1); rawt("m2", m2); rawt("m2b", m2b); rawt("nv2", nv2); rawt("mine", mine);
    NP* pnp = &m;
    printf("np %d\n", (pnp->*npnv)(9));
    PMF tab[2] = { &A::add, &A::vf };
    int acc = 0;
    for (int i = 0; i < 2; ++i) acc += (b.*tab[i])(i + 1);
    printf("tab %d\n", acc);
    PMF f = nullptr;
    if (!f) f = &A::vf;
    printf("late %d %d\n", (a.*f)(4), f != nullptr);
    int (*sfp)(int) = &A::sf;
    printf("static %d\n", sfp(4));
    return 0;
}
