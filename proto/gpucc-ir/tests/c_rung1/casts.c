/* Rung 1 gaps 2 + 3: casts applied to `sizeof` / `_Alignof`, multi-keyword and qualified prefix
 * casts, and function-pointer casts. */
int printf(const char *, ...);

typedef struct z { long a; char b[13]; } z_stream;
struct T { int k; unsigned char raw[6]; };
typedef int (*cmp_fn)(const void *, const void *);

static int cmp_int(const int *a, const int *b) { return (*a > *b) - (*a < *b); }
static void bump(int *p) { *p += 1000; }
static long widen(int x) { return (long)x * 3; }

int cast_sizeof_int(void) { return (int)sizeof(z_stream); }
unsigned long cast_sizeof_deref(z_stream *p) {
    return (unsigned long)sizeof(*p) + (unsigned)_Alignof(z_stream) + (unsigned long)sizeof p->b;
}
long cast_chain(void) {
    return (long)(int)(unsigned char)sizeof(z_stream) + (short)(unsigned short)_Alignof(long)
         + (int)sizeof(int) * (int)sizeof(struct T) - (long)sizeof(char[300]) % 7;
}
int cast_version_check(const char *version, int stream_size) {
    /* zlib: `stream_size != (int)sizeof(z_stream)` */
    if (version == 0 || version[0] != '1' || stream_size != (int)sizeof(z_stream)) return -6;
    return 0;
}

unsigned cast_multi_kw(long v) {
    unsigned int a = (unsigned int)v;
    unsigned b = (unsigned)(v >> 3);
    long long c = (long long)a * (long long)b;
    unsigned long long d = (unsigned long long)-1 / (unsigned long long)(a | 1u);
    signed char e = (signed char)v;
    unsigned short int f = (short unsigned int)(v * 7);
    long unsigned int g = (long unsigned int)e;
    unsigned char h = (unsigned char)(v >> 8);
    long int i = (long int)(short int)f;
    return (unsigned)(c ^ (long long)d ^ (long long)g) + (unsigned)h + (unsigned)(int)i + (unsigned char)e;
}

long cast_qualified(struct T *t, const char *s) {
    const void *cv = (const void *)t;
    const unsigned char *const cu = (const unsigned char * const)cv;
    volatile int vi = (volatile int)cu[4];
    struct T *back = (struct T *)(void *)cu;
    const struct T *cb = (const struct T *)cv;
    unsigned char const *alt = (unsigned char const *)s;
    char *const *pp = (char *const *)0;
    return (long)cu[4] + vi + back->k + cb->raw[1] + alt[1] + (long)(pp == 0)
         + (long)((const char *)cv == (char *)back);
}

int cast_fn_ptr(int *arr) {
    int r = ((int (*)(const void *, const void *))cmp_int)(&arr[0], &arr[1]);
    cmp_fn f = (cmp_fn)cmp_int;
    r = r * 10 + f(&arr[1], &arr[0]);
    void *vp = (void *)bump;
    ((void (*)(int *))vp)(&arr[2]);
    long (*w)(int) = (long (*)(int))widen;
    unsigned long bits = (unsigned long)w;
    r = r * 10 + (int)((long (*)(int))bits)(arr[2]);
    return r + (int)(*(int (*)(const int *, const int *))f)(&arr[2], &arr[0]);
}

int unit_main(void) {
    z_stream zs;
    struct T t = { 500, { 1, 2, 3, 4, 5, 6 } };
    int arr[3] = { 9, 4, 1 };
    printf("sizeof %d %lu %ld %d %d\n", cast_sizeof_int(), cast_sizeof_deref(&zs), cast_chain(),
           cast_version_check("1.4", 32), cast_version_check("1.4", 24));
    printf("kw %u %u %u\n", cast_multi_kw(0x123456789abcL), cast_multi_kw(-77), cast_multi_kw(0));
    printf("qual %ld\n", cast_qualified(&t, "xyz"));
    int fn_res = cast_fn_ptr(arr);
    printf("fn %d %d\n", fn_res, arr[2]);
    return 0;
}
