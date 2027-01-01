/* C11 `_Generic` (glibc 2.44 const-preserving `strchr` / `memchr` macro expansions), atomic
 * exchange builtins, and function-local anonymous aggregates that must not alias file-scope
 * ones. The `_Generic` expressions are the literal expansions of
 *   #define const_generic(PTR, CTYPE, CALL) \
 *       _Generic(0 ? (PTR) : (void *)1, const void *: (CTYPE)(CALL), default: CALL)
 * because the unit is compiled without a preprocessor. */
int printf(const char *, ...);
char *strchr(const char *, int);
char *strrchr(const char *, int);
void *memchr(const void *, int, unsigned long);
char *strstr(const char *, const char *);
struct P { int x, y; };
static int g_side;
static int side(void) { return ++g_side; }
int generic_select(void) {
    int i = 0; unsigned u = 0; float f = 0; double d = 0; char *s = 0; void *v = 0; struct P p = { 1, 2 };
    short sh = 0; int *ip = 0;
    long l = 0; unsigned long ul = 0;
    int r = _Generic((i), int: 1, float: 3, double: 4, char *: 5, void *: 6, struct P: 7, short: 8, int *: 9) + _Generic((u), unsigned: 2, int: 12, long: 10, unsigned long: 11) * 10 + _Generic((f), int: 1, float: 3, double: 4, char *: 5, void *: 6, struct P: 7, short: 8, int *: 9) * 100 + _Generic((d), int: 1, float: 3, double: 4, char *: 5, void *: 6, struct P: 7, short: 8, int *: 9) * 1000 + _Generic((s), int: 1, float: 3, double: 4, char *: 5, void *: 6, struct P: 7, short: 8, int *: 9) * 10000
          + _Generic((v), int: 1, float: 3, double: 4, char *: 5, void *: 6, struct P: 7, short: 8, int *: 9) * 100000 + _Generic((p), int: 1, float: 3, double: 4, char *: 5, void *: 6, struct P: 7, short: 8, int *: 9) * 1000000 + _Generic((sh), int: 1, float: 3, double: 4, char *: 5, void *: 6, struct P: 7, short: 8, int *: 9) * 10000000;
    r += (_Generic((l), unsigned: 2, int: 12, long: 10, unsigned long: 11) + _Generic((ul), unsigned: 2, int: 12, long: 10, unsigned long: 11) * 100 + _Generic((u + 1u), unsigned: 2, int: 12, long: 10, unsigned long: 11)) * 3;
    r += _Generic(side(), int: 0, char *: 500000000);
    return r + _Generic((ip), int: 1, float: 3, double: 4, char *: 5, void *: 6, struct P: 7, short: 8, int *: 9) * 100000000 + (p.x - 1) + g_side;
}
long generic_strings(const char *cs, char *ms) {
    const char *a = _Generic(0 ? (cs) : (void *)1, const void *: (const char *)(strchr(cs, 'l')), default: strchr(cs, 'l'));
    char *b = _Generic(0 ? (ms) : (void *)1, const void *: (const char *)(strchr(ms, 'o')), default: strchr(ms, 'o'));
    const char *c = _Generic(0 ? (cs) : (void *)1, const void *: (const char *)(strrchr(cs, 'l')), default: strrchr(cs, 'l'));
    const void *d = _Generic(0 ? (cs) : (void *)1, const void *: (const void *)(memchr(cs, 'w', 12)), default: memchr(cs, 'w', 12));
    char *e = _Generic(0 ? (ms) : (void *)1, const void *: (const char *)(strstr(ms, "rl")), default: strstr(ms, "rl"));
    *b = 'O';
    return (a - cs) + (b - ms) * 10 + (c - cs) * 100 + ((const char *)d - cs) * 1000 + (e - ms) * 10000
         + (_Generic(0 ? (cs) : (void *)1, const void *: (const char *)(strchr(cs, 'Z')), default: strchr(cs, 'Z')) == 0) * 100000;
}
static signed char g_c = -3;
static short g_s = -300;
static int g_lock;
static long g_l = 1L << 40;
static unsigned char g_uc = 250;
static unsigned short g_us = 65000;
static int g_target, g_other;
static int *g_p = &g_target;
long atomic_exchange_all(void) {
    long acc = 0;
    acc += __sync_lock_test_and_set(&g_c, 77);
    acc = acc * 3 + __sync_lock_test_and_set(&g_s, 12345);
    acc = acc * 3 + __sync_lock_test_and_set(&g_lock, 1);
    acc = acc * 3 + __sync_lock_test_and_set(&g_lock, 1);
    acc = acc * 3 + __atomic_exchange_n(&g_l, -9L, 5);
    acc = acc * 3 + __atomic_exchange_n(&g_uc, 300, 5);
    acc = acc * 3 + __atomic_exchange_n(&g_us, 70000, 0);
    int *old = __atomic_exchange_n(&g_p, &g_other, 5);
    acc = acc * 3 + (old == &g_target) + (g_p == &g_other) * 2;
    __sync_lock_release(&g_lock);
    acc = acc * 3 + g_lock + __sync_lock_test_and_set(&g_c, -128) + g_c;
    return acc + g_s + g_l + g_uc + g_us;
}
int spin_try(int *lock) {
    int spins = 0;
    while (__sync_lock_test_and_set(lock, 1)) {
        if (++spins == 3) __sync_lock_release(lock);
    }
    return spins;
}
typedef struct { int a; } G0;
typedef struct { long x[4]; } G1;
typedef union { char c; double d; } G2;
struct Big { char table[4096]; long n; };
static G0 g0 = { 11 };
static G1 g1 = { { 1, 2, 3, 4 } };
static G2 g2;
unsigned long anon_align_of_big(void) {
    typedef struct { char c; struct Big t; } t_a;
    typedef struct { char c; short s; } t_b;
    typedef union { char c[3]; struct { int q; } in; } t_c;
    t_a probe;
    probe.t.n = 5;
    return sizeof(t_a) - sizeof(struct Big) + sizeof(t_b) * 100 + sizeof(t_c) * 10000 + (unsigned long)probe.t.n * 1000000;
}
unsigned long anon_second_fn(void) {
    typedef struct { double d[3]; char tail; } t_a;
    struct { int k; char name[9]; } local = { 7, "abcdefgh" };
    t_a v;
    v.tail = 1;
    return sizeof(t_a) + sizeof(local) * 100 + (unsigned long)(local.name[7] + local.k + v.tail) * 10000;
}
int unit_main(void) {
    char ms[] = "hello world";
    g2.d = 0;
    int sel = generic_select();
    long strs = generic_strings("hello world", ms);
    printf("generic %d %ld %s\n", sel, strs, ms);
    long xchg = atomic_exchange_all();
    printf("atomic %ld %d %d %d %ld %d %d\n", xchg, g_c, g_s, g_lock, g_l, g_uc, g_us);
    int lock = 1;
    int spins = spin_try(&lock);
    printf("spin %d %d\n", spins, lock);
    printf("anon %lu %lu %d %d %d %d\n", anon_align_of_big(), anon_second_fn(), (int)sizeof(G0), (int)sizeof(G1),
           (int)sizeof(G2), g0.a + (int)g1.x[3]);
    return 0;
}
