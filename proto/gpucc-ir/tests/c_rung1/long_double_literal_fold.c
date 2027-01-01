/* `long double` literals converted straight to `double` / `float` / integers. Valid on both
 * targets: AArch64 rounds the literal to binary128 first, x86-64 to the x87 64-bit significand
 * (so e.g. `d5` is a double-rounding case there); each target is compared with its own gcc. */
int printf(const char *, ...);

double d0(void) { return 1.5L; }
double d1(void) { return 0x1.1p0L; }
double d2(void) { return 0.1L; }
double d3(void) { return -3.14159265358979323846264338327950288L; }
double d4(void) { return 1.00000000000000011102230246251565404236316680908203125L; }
double d5(void) { return 1.0000000000000001110223024625156540423631668090820313L; }
double d6(void) { return 1e4000L; }
double d7(void) { return 1e-400L; }
double d8(void) { return 4.9406564584124654e-324L; }
double d9(void) { return 2.2250738585072011e-308L; }
double d10(void) { return -0.0L; }
double d11(void) { return 0x1.fffffffffffff7ffp1023L; }
double d12(void) { return 0x1.fffffffffffff8p1023L; }
double d13(void) { return 9007199254740993.0L; }
double d14(void) { return 0x1.00000000000008000000000000001p0L; }
float f0(void) { return 0.1L; }
float f1(void) { return 16777217.0L; }
float f2(void) { return 1e39L; }
float f3(void) { return 1.000000059604644775390625L; }
float f4(void) { return 1.00000005960464477539062500000000001L; }
float f5(void) { return -1e-46L; }
long i0(void) { return (long)123456789012345678.9L; }
int i1(void) { return (int)-7.99L; }
unsigned u0(void) { return (unsigned)4294967295.5L; }
unsigned long u1(void) { return (unsigned long)18446744073709551615.0L; }
long i2(void) { return (long)9007199254740993.0L; }
long i3(void) { return (long)-9223372036854775808.0L; }
signed char i4(void) { return (signed char)-128.9L; }
unsigned short u2(void) { return (unsigned short)65535.99L; }
_Bool b0(void) { return (_Bool)0.25L; }
_Bool b1(void) { return (_Bool)0.0L; }
int cmp(double x) { return (x < (double)0.1L) + (x == (double)0.1L) * 2; }
double mix(double x) { return x * (double)2.5L + (float)0.5L - (int)3.9L; }
double pick(int c) { double t[3] = { 1.25L, -2.5L, 1e300L }; return t[c]; }

int unit_main(void) {
    printf("%a %a %a %a %a\n", d0(), d1(), d2(), d3(), d4());
    printf("%a %a %a %a %a\n", d5(), d6(), d7(), d8(), d9());
    printf("%a %a %a %a %a\n", d10(), d11(), d12(), d13(), d14());
    printf("%a %a %a %a %a %a\n", (double)f0(), (double)f1(), (double)f2(), (double)f3(), (double)f4(), (double)f5());
    printf("%ld %d %u %lu %ld %ld %d %d %d %d\n", i0(), i1(), u0(), u1(), i2(), i3(), i4(), u2(), b0(), b1());
    printf("%d %d %a %a %a %a\n", cmp(0.1), cmp(0.09), mix(2.0), pick(0), pick(1), pick(2));
    return 0;
}
