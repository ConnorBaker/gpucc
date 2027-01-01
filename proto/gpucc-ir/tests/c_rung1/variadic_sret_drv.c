#include <stdarg.h>
#include <stdio.h>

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

int va_sum_ints(int n, ...);
double va_sum_doubles(int n, ...);
double va_after_named(double a, int b, double c, long d, const char *kinds, ...);
long va_twice(int n, ...);
int va_format(char *buf, unsigned long cap, const char *fmt, ...);
struct S1 ret_s1(int);
struct S3 ret_s3(int);
struct S8 ret_s8(long);
struct S12 ret_s12(int);
struct S16 ret_s16(long);
struct SF2 ret_sf2(float);
struct SD2 ret_sd2(double);
struct SFD ret_sfd(float);
struct SDL ret_sdl(double);
struct SLD ret_sld(long);
struct S24 ret_s24(long);
struct S100 ret_s100(int);
int unit_main(void);

struct S3 drv_s3(int v) { struct S3 s = { (short)(v * 100), (char)-v }; return s; }
struct S12 drv_s12(int v) { struct S12 s = { v * 2, v * 3, v * 5 }; return s; }
struct S16 drv_s16(long v) { struct S16 s = { v << 33, v ^ 0x5555 }; return s; }
struct SF2 drv_sf2(float v) { struct SF2 s = { v / 4, v * 3 }; return s; }
struct SD2 drv_sd2(double v) { struct SD2 s = { v * v, -v }; return s; }
struct SFD drv_sfd(float v) { struct SFD s = { v + 1, v * 1e-3 }; return s; }
struct SDL drv_sdl(double v) { struct SDL s = { v * 2, (long)(v * 1000) }; return s; }
struct SLD drv_sld(long v) { struct SLD s = { v * v, (double)v / 2 }; return s; }
struct S24 drv_s24(long v) { struct S24 s = { v, v << 20, v << 40 }; return s; }
struct S100 drv_s100(int v) {
    struct S100 s;
    for (int i = 0; i < 100; i++) s.buf[i] = (char)(v * 2 - i);
    s.n = v + 1000;
    return s;
}
int drv_sum_ints(int n, ...) {
    va_list ap;
    int s = 0;
    va_start(ap, n);
    for (int i = 0; i < n; i++) s = s * 2 + va_arg(ap, int);
    va_end(ap);
    return s;
}

int main(void) {
    char buf[96];
    int pv = 5;
    int rc = unit_main();
    /* gcc-built callers of the gpucc-built callees. */
    printf("D ints %d %d\n", va_sum_ints(4, 10, 20, 30, 40), va_sum_ints(10, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10));
    printf("D dbls %.6f\n", va_sum_doubles(10, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5));
    printf("D named %.4f\n", va_after_named(0.5, -3, 8.0, 1L << 33, "pdsiluddddddddiiiiiiiil", &pv, 2.5, "abc", -9,
                                            1L << 50, 3000000000u, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
                                            1, 2, 3, 4, 5, 6, 7, 8, 9L));
    printf("D twice %ld\n", va_twice(9, 9L, 8L, 7L, 6L, 5L, 4L, 3L, 2L, 1L));
    int n = va_format(buf, sizeof buf, "%s-%d-%.2f-%lu-%d-%d-%d-%d-%d-%.1f", "drv", 42, 2.5, 1UL << 63, 1, 2, 3,
                      4, 5, 6.5);
    printf("D fmt %d %s\n", n, buf);
    struct S1 a = ret_s1(97);
    struct S3 b = ret_s3(-4);
    struct S8 c = ret_s8(1L << 20);
    struct S12 d = ret_s12(-8);
    struct S16 e = ret_s16(-5);
    struct SF2 f = ret_sf2(1.25f);
    struct SD2 g = ret_sd2(-6.0);
    struct SFD h = ret_sfd(0.75f);
    struct SDL i = ret_sdl(1.125);
    struct SLD j = ret_sld(14);
    struct S24 k = ret_s24(-3);
    struct S100 m = ret_s100(20);
    printf("D small %c %d %d %ld %d %d %d %ld %ld\n", a.c, b.a, b.b, c.x, d.a, d.b, d.c, e.a, e.b);
    printf("D fp %.3f %.3f %.6f %.6f %.3f %.1f %.3f %ld %ld %.6f\n", f.x, f.y, g.x, g.y, h.f, h.d, i.d, i.l, j.l,
           j.d);
    printf("D big %ld %ld %ld %d %d %d\n", k.a, k.b, k.c, m.buf[0], m.buf[99], m.n);
    return rc;
}
