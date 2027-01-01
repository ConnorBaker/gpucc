/* Rung 1 gap 4: LP64 variadic callee definitions (`__builtin_va_list`, `va_start`, `va_arg`,
 * `va_end`, `va_copy`) and C struct returns by value (register classes and sret). */
typedef __builtin_va_list va_list;
int printf(const char *, ...);
int vsnprintf(char *, unsigned long, const char *, va_list);

/* ---- variadic callees (called from this unit AND from the gcc-built driver) ---- */
int va_sum_ints(int n, ...) {
    va_list ap;
    int s = 0;
    __builtin_va_start(ap, n);
    for (int i = 0; i < n; i++) s = s * 3 + __builtin_va_arg(ap, int);
    __builtin_va_end(ap);
    return s;
}

double va_sum_doubles(int n, ...) {
    va_list ap;
    double s = 0;
    __builtin_va_start(ap, n);
    for (int i = 0; i < n; i++) s = s * 0.5 + __builtin_va_arg(ap, double);
    __builtin_va_end(ap);
    return s;
}

/* Named FP + integer parameters before the `...` shift the register save area cursors. */
double va_after_named(double a, int b, double c, long d, const char *kinds, ...) {
    va_list ap;
    double acc = a * 2 + b + c * 4 + (double)d;
    __builtin_va_start(ap, kinds);
    for (const char *k = kinds; *k; k++) {
        switch (*k) {
        case 'i': acc = acc * 1.5 + __builtin_va_arg(ap, int); break;
        case 'u': acc = acc * 1.5 + __builtin_va_arg(ap, unsigned); break;
        case 'l': acc = acc * 1.5 + (double)__builtin_va_arg(ap, long); break;
        case 'd': acc = acc * 1.5 + __builtin_va_arg(ap, double); break;
        case 's': acc = acc * 1.5 + __builtin_va_arg(ap, const char *)[1]; break;
        case 'p': acc = acc * 1.5 + *__builtin_va_arg(ap, int *); break;
        default: acc = -1; break;
        }
    }
    __builtin_va_end(ap);
    return acc;
}

static long va_consume(int n, va_list ap) {
    long s = 0;
    for (int i = 0; i < n; i++) s = s * 7 + __builtin_va_arg(ap, long);
    return s;
}

/* `va_copy` + passing a `va_list` to another function + a second independent traversal. */
long va_twice(int n, ...) {
    va_list ap, ap2;
    __builtin_va_start(ap, n);
    __builtin_va_copy(ap2, ap);
    long first = va_consume(n, ap);
    long second = 0;
    for (int i = 0; i < n; i++) second += __builtin_va_arg(ap2, long) << i;
    __builtin_va_end(ap2);
    __builtin_va_end(ap);
    return first * 1000 + second;
}

/* The platform `va_list` must be bit-compatible with libc's. */
int va_format(char *buf, unsigned long cap, const char *fmt, ...) {
    va_list ap;
    __builtin_va_start(ap, fmt);
    int n = vsnprintf(buf, cap, fmt, ap);
    __builtin_va_end(ap);
    return n;
}

/* ---- struct returns ---- */
struct S1 { char c; };
struct S3 { short a; char b; };
struct S8 { long x; };
struct S12 { int a, b, c; };
struct S16 { long a; long b; };
struct SF2 { float x, y; };
struct SD2 { double x, y; };
struct SFD { float f; double d; };
struct SDL { double d; long l; };
struct SLD { long l; double d; };
struct S24 { long a, b, c; };
struct S100 { char buf[100]; int n; };

struct S1 ret_s1(int v) { struct S1 s; s.c = (char)v; return s; }
struct S3 ret_s3(int v) { struct S3 s = { (short)(v * 3), (char)(v + 1) }; return s; }
struct S8 ret_s8(long v) { struct S8 s = { v * v }; return s; }
struct S12 ret_s12(int v) { struct S12 s = { v, v + 1, v * 2 }; return s; }
struct S16 ret_s16(long v) { struct S16 s = { v, -v }; return s; }
struct SF2 ret_sf2(float v) { struct SF2 s = { v, v * 0.5f }; return s; }
struct SD2 ret_sd2(double v) { struct SD2 s = { v, v / 3 }; return s; }
struct SFD ret_sfd(float v) { struct SFD s = { v, (double)v * 1e10 }; return s; }
struct SDL ret_sdl(double v) { struct SDL s = { v, (long)(v * 100) }; return s; }
struct SLD ret_sld(long v) { struct SLD s = { v, (double)v / 7 }; return s; }
struct S24 ret_s24(long v) { struct S24 s = { v, v * 2, v * 3 }; return s; }
struct S100 ret_s100(int v) {
    struct S100 s;
    for (int i = 0; i < 100; i++) s.buf[i] = (char)(v + i);
    s.n = v * 11;
    return s;
}

/* Defined by the gcc-built driver: the caller side of each return convention. */
struct S3 drv_s3(int);
struct S12 drv_s12(int);
struct S16 drv_s16(long);
struct SF2 drv_sf2(float);
struct SD2 drv_sd2(double);
struct SFD drv_sfd(float);
struct SDL drv_sdl(double);
struct SLD drv_sld(long);
struct S24 drv_s24(long);
struct S100 drv_s100(int);
int drv_sum_ints(int n, ...);

int unit_main(void) {
    char buf[96];
    printf("ints %d %d %d\n", va_sum_ints(0), va_sum_ints(3, 1, 2, 3),
           va_sum_ints(12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12));
    printf("dbls %.6f %.6f\n", va_sum_doubles(2, 1.5, 2.25),
           va_sum_doubles(11, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.5));
    int pv = 31;
    printf("named %.4f\n", va_after_named(1.5, 2, 0.25, 40L, "idlsupdididlddddddiiiiii", 7, 2.5, 1L << 40, "xyz",
                                          4000000000u, &pv, 1.0, 2, 3.0, 4, 5.0, -6L, 7.0, 8.0, 9.0, 10.0,
                                          11.0, 12.0, 13, 14, 15, 16, 17, 18));
    printf("twice %ld %ld\n", va_twice(3, 5L, 6L, 7L), va_twice(10, 1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L, 9L, 10L));
    int n = va_format(buf, sizeof buf, "%d|%s|%.3f|%c|%ld|%x|%5.1f|%d|%d|%d", -5, "str", 3.14159, 'Z',
                      1L << 35, 255, 9.87, 8, 9, 10);
    printf("fmt %d %s\n", n, buf);
    printf("drvva %d\n", drv_sum_ints(9, 9, 8, 7, 6, 5, 4, 3, 2, 1));

    struct S1 a = ret_s1(65);
    struct S3 b = ret_s3(7), b2 = drv_s3(9);
    struct S8 c = ret_s8(-12);
    struct S12 d = ret_s12(5), d2 = drv_s12(6);
    struct S16 e = ret_s16(1L << 40), e2 = drv_s16(77);
    struct SF2 f = ret_sf2(2.5f), f2 = drv_sf2(8.0f);
    struct SD2 g = ret_sd2(9.0), g2 = drv_sd2(1.25);
    struct SFD h = ret_sfd(1.5f), h2 = drv_sfd(2.5f);
    struct SDL i = ret_sdl(2.75), i2 = drv_sdl(-3.5);
    struct SLD j = ret_sld(21), j2 = drv_sld(-49);
    struct S24 k = ret_s24(11), k2 = drv_s24(13);
    struct S100 m = ret_s100(3), m2 = drv_s100(4);
    printf("small %c %d %d %ld %d %d %d %ld %ld\n", a.c, b.a, b.b, c.x, d.a, d.b, d.c, e.a, e.b);
    printf("fp %.3f %.3f %.6f %.6f %.3f %.1f %.3f %ld %ld %.6f\n", f.x, f.y, g.x, g.y, h.f, h.d, i.d, i.l,
           j.l, j.d);
    printf("big %ld %ld %ld %d %d %d\n", k.a, k.b, k.c, m.buf[0], m.buf[99], m.n);
    printf("drv %d %d %d %d %d %ld %ld %.3f %.3f %.3f %.3f %.3f %.3f %.3f %ld %ld %.3f\n", b2.a, b2.b, d2.a,
           d2.b, d2.c, e2.a, e2.b, f2.x, f2.y, g2.x, g2.y, h2.f, h2.d, i2.d, i2.l, j2.l, j2.d);
    printf("drvbig %ld %ld %ld %d %d %d\n", k2.a, k2.b, k2.c, m2.buf[1], m2.buf[98], m2.n);
    /* Struct return used directly as an operand / nested argument. */
    printf("direct %ld %d %.3f\n", ret_s16(5).b + ret_s24(2).c, ret_s100(9).buf[50], ret_sd2(3.0).y + ret_sf2(4.0f).y);
    return 0;
}
