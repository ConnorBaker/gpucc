/* AArch64 `long double` is IEEE 754 binary128 (AAPCS64): 16 bytes, passed in `v0..v7`, with
 * arithmetic / conversions / comparisons through libgcc's soft-float routines. Every value is
 * compared bit-for-bit (and through glibc's `%La` / `%Lg`) against gcc. AArch64 only: on x86-64
 * `long double` is the x87 80-bit format, which gpucc-ir rejects instead of miscompiling. */
int printf(const char *, ...);
int sprintf(char *, const char *, ...);
void *memcpy(void *, const void *, unsigned long);
int puts(const char *);
long double strtold(const char *, char **);
long double sqrtl(long double);
long double fabsl(long double);
typedef unsigned long size_t;
typedef long double ld_t;
struct S { char c; long double v; int t; };
static long double g1 = 1.5L;
static long double g2 = -0.1L;
static const long double garr[4] = { 1.0L, -2.5e300L, 3, 0.1 };
long double g3;
static struct S gs = { 'x', 3.141592653589793238462643383279502884L, 42 };
static long double gneg = -(0x1.8p+3L);
static long double gint = -7;
static long double gbig = 1.18973149535723176508575932662800702e+4932L;
static long double gden = 6.47517511943802511092443895822764655e-4966L;
static long double gsub = 1e-4940L;

static void show(const char *tag, long double x) {
    unsigned long w[2];
    memcpy(w, &x, 16);
    printf("%-10s %016lx%016lx %.30Lg %La\n", tag, w[1], w[0], x, x);
}
static const char* toHuman(long double size, char* buf) {
    const char units[] = {"\0KMGTPEZY"};
    size_t i = 0;
    for (; size >= 1024; i++) size /= 1024;
    sprintf(buf, "%.2Lf%c", size, units[i]);
    return buf;
}
static long double add3(long double a, double b, int c) { return a + b + c; }
static long double poly(long double x) { return ((2.0L * x - 3) * x + 0.25f) * x - 1 / x; }
static ld_t sel(int c, ld_t a, int b) { return c ? a : b; }
static int cmpall(long double a, long double b) {
    return (a == b) | (a != b) << 1 | (a < b) << 2 | (a <= b) << 3 | (a > b) << 4 | (a >= b) << 5;
}
static long double many(long double a, long double b, long double c, long double d, long double e,
                        long double f, long double g, long double h, long double i, long double j, int k) {
    return a - b + c - d + e - f + g - h + i - j + k;
}
int unit_main(void) {
    char b1[64], b2[64];
    printf("%d %d %d %d\n", (int)sizeof(long double), (int)_Alignof(long double), (int)sizeof(struct S), (int)__builtin_offsetof(struct S, v));
    printf("%s %s %s\n", toHuman((long double)144661ULL, b1), toHuman((long double)5242880, b2), toHuman(12.0L, b1 + 32));
    show("g1", g1); show("g2", g2); show("gneg", gneg); show("gint", gint); show("gbig", gbig); show("gden", gden); show("gsub", gsub);
    for (int i = 0; i < 4; i++) show("garr", garr[i]);
    show("gs.v", gs.v); printf("%c %d\n", gs.c, gs.t);
    show("g3", g3);
    long double a = 0.1L, b = 3.0L, c;
    c = a * b; show("mul", c);
    c = a / b; show("div", c);
    c = a - b; show("sub", c);
    c = -c; show("neg", c);
    c = add3(a, 2.5, -7); show("add3", c);
    c = poly(1.75L); show("poly", c);
    c = sel(1, a, 5); show("sel1", c); c = sel(0, a, 5); show("sel0", c);
    show("lit1", 1e4000L); show("lit2", 1.0e-4000L); show("lit3", 0x1.fffffffffffffffffffffffffffp+16383L);
    show("lit4", 123456789012345678901234567890.123456789012345678901234567890L);
    show("lit5", .5L); show("lit6", 5.L); show("lit7", 0x.8p1L); show("lit8", 1e-4966L); show("lit9", 3e-4966L);
    show("lit10", 2.2250738585072014e-308L); show("lit11", 9007199254740993.0L);
    show("ldmax", 1.18973149535723176508575932662800702e+4932L); show("ldmin", 3.36210314311209350626267781732175260e-4932L); show("ldeps", 1.92592994438723585305597794258492732e-34L);
    /* conversions */
    signed char sc = -5; unsigned char uc = 250; short sh = -30000; unsigned short us = 65000;
    int in = -2000000000; unsigned un = 4000000000u; long lo = -9000000000000000000L; unsigned long ul = 18000000000000000000UL;
    float fl = 1.25f; double db = -1e300; _Bool bo = 1;
    show("sc", sc); show("uc", uc); show("sh", sh); show("us", us); show("in", in); show("un", un);
    show("lo", lo); show("ul", ul); show("fl", fl); show("db", db); show("bo", bo);
    long double big = 1.8e19L, mid = -123456.789L, tiny = 0.4L;
    printf("%d %u %d %u %d %u %ld %lu\n", (int)(signed char)mid, (unsigned)(unsigned char)(long double)200.9L, (int)(short)mid, (unsigned)(unsigned short)(long double)60000.5L,
           (int)mid, (unsigned)(long double)4e9L, (long)mid, (unsigned long)big);
    printf("%a %a %d %d %d\n", (double)(0.1L), (double)(float)(0.1L), (int)(_Bool)tiny, (int)(_Bool)0.0L, (int)tiny);
    /* comparisons */
    long double zz = 0.0L; long double nan = zz / zz;
    printf("%d %d %d %d %d\n", cmpall(1.0L, 2.0L), cmpall(2.0L, 1.0L), cmpall(a, a), cmpall(nan, 1.0L), cmpall(nan, nan));
    printf("%d %d %d %d\n", a > 0, a < 1, 3 >= b, 2.5 == (long double)2.5);
    /* conditions */
    long double z = 0.0L, nz = -0.0L;
    printf("%d %d %d %d %d %d\n", a ? 1 : 0, z ? 1 : 0, !a, !z, (a && z), (z || nz || a));
    if (a) puts("if-a"); if (z) puts("if-z"); else puts("else-z");
    int n = 0; long double w = 3.0L; while (w) { w -= 1; n++; } printf("n=%d\n", n);
    n = 0; for (long double q = 0; q < 2.5L; q += 0.5L) n++; printf("for=%d\n", n);
    /* compound */
    long double acc = 1; acc += 2; acc *= 1.5; acc -= 0.25f; acc /= 3; show("acc", acc);
    int iv = 10; iv += 2.75L; double dv = 1; dv /= 3.0L; printf("%d %a\n", iv, dv);
    struct S s; s.v = acc; s.v *= 2; struct S *ps = &s; ps->v += 1; show("s.v", s.v);
    long double arr[3] = { 1.0L, 2, 3.5 }; long double *p = arr; p[1] = p[0] + p[2]; show("arr1", arr[1]); show("deref", *(p + 2));
    show("many", many(1, 2, 3, 4, 5, 6, 7, 8, 9.5L, 10, 100));
    printf("%.3Lf %d %.3Lf %.1f %.3Lf %.3Lf %.3Lf %.3Lf %.3Lf %.3Lf %.3Lf %.3Lf\n", a, 7, b, 2.5, acc, a, b, acc, a, b, acc, a);
    show("strtold", strtold("2.718281828459045235360287471352662498", 0));
    show("sqrtl", sqrtl(2.0L)); show("fabsl", fabsl(-a));
    g3 = g1 + g2; show("g3b", g3);
    static long double sl = 2.5L; sl += 1; show("sl", sl);
    return 0;
}
