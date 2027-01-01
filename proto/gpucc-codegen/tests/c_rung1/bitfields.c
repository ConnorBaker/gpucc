/* Rung 1 gap 6: bit-field read / write / compound assignment / increment with exact LP64 layout
 * and signed vs unsigned extraction, plus designated and positional initializers. */
int printf(const char *, ...);
void *memset(void *, int, unsigned long);
void *memcpy(void *, const void *, unsigned long);

struct B1 { unsigned a : 3; unsigned b : 5; int s : 4; _Bool flag : 1; };
struct B2 { unsigned char x : 4; unsigned char y : 4; unsigned short w : 9; int big : 31; long long wide : 40; };
struct B3 { char c; int i : 7; int : 0; unsigned j : 2; char d; };
struct B4 { unsigned long lo : 33; unsigned long hi : 31; signed long neg : 50; unsigned tail : 14; };
struct B5 { int a : 1; int b : 2; unsigned : 5; signed char c : 8; unsigned d : 16; short e : 3; };
union BU { struct { unsigned lo : 12; unsigned hi : 20; } f; unsigned raw; };
struct B6 { long pre; struct B1 in; unsigned post : 24; unsigned char end; };

static struct B1 g_b1 = { 5, 17, -6, 1 };
static struct B2 g_b2 = { .w = 300, .x = 9, .wide = -123456789012LL, .big = -1000000 };
static struct B4 g_b4 = { 0x1ffffffffUL, 0x12345678, -(1L << 40), 9999 };
static struct B6 g_b6 = { -1, { 1, 2, 3, 0 }, 0xabcdef, 200 };
static struct B5 g_arr[3] = { { -1, 1, 100, 60000, -4 }, { .d = 7, .b = -2 }, { 0 } };

static void dump(const char *tag, const void *p, unsigned long n) {
    unsigned char raw[64];
    memcpy(raw, p, n);
    printf("%s[%lu]", tag, n);
    for (unsigned long i = 0; i < n; i++) printf(" %02x", raw[i]);
    printf("\n");
}

int bf_read_b(const struct B1 *p) { return (int)p->b; }
int bf_sum(struct B1 v) { return (int)v.a + (int)v.b * 10 + v.s * 100 + v.flag * 1000; }
struct B1 bf_make(unsigned a, unsigned b, int s) {
    struct B1 r;
    memset(&r, 0, sizeof r);
    r.a = a;
    r.b = b;
    r.s = s;
    r.flag = (a ^ b) & 4;
    return r;
}
long bf_roundtrip(struct B4 *p, unsigned long lo, long neg) {
    p->lo = lo;
    p->neg = neg;
    p->hi += 3;
    p->tail -= 1;
    return (long)p->lo + p->neg + (long)p->hi + p->tail;
}

int unit_main(void) {
    printf("size %d %d %d %d %d %d %d\n", (int)sizeof(struct B1), (int)sizeof(struct B2), (int)sizeof(struct B3),
           (int)sizeof(struct B4), (int)sizeof(struct B5), (int)sizeof(union BU), (int)sizeof(struct B6));
    printf("align %d %d %d %d %d\n", (int)_Alignof(struct B1), (int)_Alignof(struct B2), (int)_Alignof(struct B3),
           (int)_Alignof(struct B4), (int)_Alignof(struct B6));
    dump("g_b1", &g_b1, sizeof g_b1);
    dump("g_b2", &g_b2, sizeof g_b2);
    dump("g_b4", &g_b4, sizeof g_b4);
    dump("g_b6", &g_b6, sizeof g_b6);
    dump("g_arr", g_arr, sizeof g_arr);
    printf("init %u %u %d %d | %u %u %u %d %lld | %lu %lu %ld %u\n", g_b1.a, g_b1.b, g_b1.s, g_b1.flag, g_b2.x,
           g_b2.y, g_b2.w, g_b2.big, (long long)g_b2.wide, (unsigned long)g_b4.lo, (unsigned long)g_b4.hi,
           (long)g_b4.neg, g_b4.tail);
    printf("arr %d %d %d %u %d | %d %d %d %u %d\n", g_arr[0].a, g_arr[0].b, g_arr[0].c, g_arr[0].d, g_arr[0].e,
           g_arr[1].a, g_arr[1].b, g_arr[1].c, g_arr[1].d, g_arr[1].e);

    struct B1 x = { 9, 19, -3, 7 };
    printf("trunc %u %d %d %d\n", x.a, bf_read_b(&x), x.s, x.flag);
    int assigned = (x.a = 13);
    x.s -= 6;
    printf("assign %d %u %d\n", assigned, x.a, x.s);
    x.b += 30; x.a <<= 1; x.s *= 3; x.b ^= 0x15; x.a |= 1; x.s >>= 1; x.b %= 7;
    printf("compound %u %u %d\n", x.a, x.b, x.s);
    int pre = ++x.a, post = x.b++, pd = --x.s, postd = x.s--;
    x.a++; x.a++; x.a++; x.a++; x.a++; x.a++;
    printf("incdec %d %d %d %d %u %u %d\n", pre, post, pd, postd, x.a, x.b, x.s);
    x.s = 7; x.s++;
    x.flag = 0; x.flag = 256;
    printf("wrap %d %d %d\n", x.s, x.flag, bf_sum(x));
    /* (No raw dump of `x`: the unused bits of a brace-initialized automatic are indeterminate.) */

    struct B3 b3;
    memset(&b3, 0, sizeof b3);
    b3.c = 'q'; b3.i = -64; b3.j = 3; b3.d = 'z';
    dump("b3", &b3, sizeof b3);
    printf("b3 %d %u %d\n", b3.i, b3.j, (int)((char *)&b3.d - (char *)&b3));

    struct B4 b4;
    memset(&b4, 0xff, sizeof b4);
    long rt = bf_roundtrip(&b4, 0x1abcdef01UL, -(1L << 49));
    dump("b4", &b4, sizeof b4);
    printf("b4 %ld %lu %lu %ld %u\n", rt, (unsigned long)b4.lo, (unsigned long)b4.hi, (long)b4.neg, b4.tail);

    union BU u;
    u.raw = 0;
    u.f.hi = 0xfffff; u.f.lo = 0x123;
    printf("union %x %u %u\n", u.raw, u.f.lo, u.f.hi);
    u.f.hi += 2;
    printf("union2 %x\n", u.raw);

    struct B1 m = bf_make(6, 29, -8);
    struct B6 loc6 = { .in = { .b = 31, .s = 7 }, .post = 0x123456, .pre = 5 };
    struct B2 d2 = { 15, 1, 511, 0x3fffffff, (1LL << 39) - 1 };
    d2.big += 1; d2.wide += 1; d2.w += 1; d2.x += d2.y;
    printf("make %u %u %d %d | %u %d %u %d | %u %u %u %d %lld\n", m.a, m.b, m.s, m.flag, loc6.in.b, loc6.in.s,
           loc6.post, loc6.end, d2.x, d2.y, d2.w, d2.big, (long long)d2.wide);
    /* Integer promotion: unsigned fields narrower than int promote to int. */
    struct B1 z = { 0, 0, 0, 0 };
    printf("promote %d %d %d\n", z.a - 1 < 0, (int)sizeof(z.a + 0), g_arr[0].d - 60001 < 0);
    return 0;
}
