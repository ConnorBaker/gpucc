extern "C" int printf(const char*, ...);
struct P { int a; P(int x) : a(x) {} };
int main() {
    int s1 = 1, s2 = 2;
    int *p = &s1, q = 5, arr[2] = {3, 4};
    int u, v = 7, &r = v;
    u = 3;
    r += 1;
    P a(1), b{2}, c = 3;
    int tot = 0;
    for (int i = 0, n = 4; i < n; ++i) tot += i;
    printf("%d %d %d %d %d\n", s1, s2, *p, q, arr[1]);
    printf("%d %d %d %d %d %d %d\n", u, v, r, a.a, b.a, c.a, tot);
    return 0;
}
