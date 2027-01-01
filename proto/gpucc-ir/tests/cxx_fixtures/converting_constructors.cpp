extern "C" int printf(const char*, ...);
struct Tr { int v; Tr(int x) : v(x * 2) {} };
struct Ex { int v; explicit Ex(int x) : v(x) {} };
struct Wrap { int v; Wrap(const Tr& t) : v(t.v + 1) {} };
int take(Tr t) { return t.v; }
int take_ref(const Tr& t) { return t.v + 100; }
int pick(Tr) { return 1; }
int pick(long) { return 2; }
int pick2(Ex) { return 1; }
int pick2(double) { return 2; }
Tr make(int x) { return x; }
int main() {
    Tr a = 5;
    printf("%d %d %d %d %d %d\n", a.v, take(3), take_ref(4), pick(7), pick2(7), make(9).v);
    Wrap w = a;
    printf("%d\n", w.v);
    return 0;
}
