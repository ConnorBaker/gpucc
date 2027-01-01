extern "C" int printf(const char*, ...);
int twice(int v) { return 2 * v; }
struct A { static int sf(int v) { return v + 1; } };
int apply(int (*f)(int), int v) { return f(v); }
int main() {
    int (*p)(int) = twice;
    int (*q)(int) = &twice;
    int (*sfp)(int) = &A::sf;
    int (*sfq)(int) = A::sf;
    printf("%d %d %d %d %d %d\n", p(3), (*q)(4), sfp(4), sfq(5), apply(twice, 6), apply(&A::sf, 7));
    return 0;
}
