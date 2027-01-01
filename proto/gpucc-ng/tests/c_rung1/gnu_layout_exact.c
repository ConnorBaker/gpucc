/* `__attribute__((packed))` / `__attribute__((aligned(N)))` / `__int128` layouts that gpucc-ng
 * accepts must be byte-exact (the values below are what gcc computes on LP64 AArch64 and x86-64;
 * the test also builds this file with the host gcc and expects the same exit status).
 * Freestanding: no libc. Returns 42 on success, else the failing source line. */
typedef unsigned short U16;
typedef unsigned int U32;
typedef unsigned long long U64;

typedef struct { U16 u16; } __attribute__((__packed__)) un16;
typedef struct { U32 u32; } __attribute__((__packed__)) un32;
typedef struct { U64 u64; } __attribute__((packed)) un64;
typedef union { U32 a; U64 b; } __attribute__((packed)) unU;
struct __attribute__((packed)) P1 { int a; char b; };
struct P2 { int a; char b; } __attribute__((packed));
struct A16 { char c; int x __attribute__((aligned(16))); char d; };
struct B16 { char c; } __attribute__((aligned(16)));
struct __attribute__((aligned(8))) C8 { char c; short s; };
typedef struct { long a; char pad[3]; } __attribute__((aligned)) DMax;
typedef struct { void *p[3]; } EMax __attribute__((__aligned__));
struct Outer { char c; struct B16 b; char e; EMax m; un32 u; char f; un64 w; };
struct I128 { char c; __int128 v; unsigned __int128 w; __uint128_t z[2]; char t; };
typedef int aint4 __attribute__((aligned(4)));
struct UA { char c; aint4 x; };
struct F128 { char c; _Float128 q; long double l; };

static un32 g32 = { 0xdeadbeef };
static struct A16 ga = { 'a', 77, 'd' };
static struct Outer go = { 'c', { 'b' }, 'e', { { 0, 0, 0 } }, { 5 }, 'f', { 6 } };

static U32 rd32(const void *p) { return ((const un32 *)p)->u32; }
static U16 rd16(const void *p) { return ((const un16 *)p)->u16; }
static U64 rd64(const void *p) { return ((const un64 *)p)->u64; }
static void wr32(void *p, U32 v) { ((un32 *)p)->u32 = v; }
static void wr64(void *p, U64 v) { ((un64 *)p)->u64 = v; }
static void wr16(void *p, U16 v) { ((un16 *)p)->u16 = v; }

#define SZ(T, size, align) \
    if (sizeof(T) != (size) || _Alignof(T) != (align)) return __LINE__
#define OFF(T, m, off) \
    if (__builtin_offsetof(T, m) != (off)) return __LINE__
#define CHK(cond) \
    if (!(cond)) return __LINE__

int main(void) {
    unsigned char buf[64];
    for (int i = 0; i < 64; i++) buf[i] = (unsigned char)(i * 7 + 1);

    SZ(un16, 2, 1);
    SZ(un32, 4, 1);
    SZ(un64, 8, 1);
    SZ(unU, 8, 1);
    SZ(struct P1, 5, 1);
    SZ(struct P2, 5, 1);
    SZ(struct A16, 32, 16);
    SZ(struct B16, 16, 16);
    SZ(struct C8, 8, 8);
    SZ(DMax, 16, 16);
    SZ(EMax, 24, 16);
    SZ(struct Outer, 96, 16);
    SZ(struct I128, 96, 16);
    SZ(__int128, 16, 16);
    SZ(struct UA, 8, 4);
    SZ(struct F128, 48, 16);
    OFF(struct A16, x, 16);
    OFF(struct A16, d, 20);
    OFF(struct Outer, b, 16);
    OFF(struct Outer, e, 32);
    OFF(struct Outer, m, 48);
    OFF(struct Outer, u, 72);
    OFF(struct Outer, f, 76);
    OFF(struct Outer, w, 77);
    OFF(struct I128, v, 16);
    OFF(struct I128, w, 32);
    OFF(struct I128, z, 48);
    OFF(struct I128, t, 80);
    OFF(struct UA, x, 4);
    OFF(struct F128, q, 16);
    OFF(struct F128, l, 32);

    /* Unaligned loads / stores through packed single-member wrappers (lz4's `LZ4_read32`). */
    for (int o = 0; o < 9; o++) {
        U16 e16 = (U16)(buf[o] | (buf[o + 1] << 8));
        U32 e32 = (U32)buf[o] | ((U32)buf[o + 1] << 8) | ((U32)buf[o + 2] << 16) | ((U32)buf[o + 3] << 24);
        U64 e64 = 0;
        for (int k = 7; k >= 0; k--) e64 = (e64 << 8) | buf[o + k];
        CHK(rd16(buf + o) == e16);
        CHK(rd32(buf + o) == e32);
        CHK(rd64(buf + o) == e64);
    }
    wr32(buf + 3, 0x11223344u);
    wr64(buf + 9, 0x0102030405060708ull);
    wr16(buf + 21, 0xabcd);
    CHK(buf[2] == 15 && buf[3] == 0x44 && buf[6] == 0x11 && buf[7] == 50);
    CHK(buf[8] == 57 && buf[9] == 0x08 && buf[16] == 0x01 && buf[17] == 120);
    CHK(buf[20] == 141 && buf[21] == 0xcd && buf[22] == 0xab && buf[23] == 162);

    CHK(g32.u32 == 0xdeadbeef && ga.c == 'a' && ga.x == 77 && ga.d == 'd');
    CHK(go.c == 'c' && go.b.c == 'b' && go.e == 'e' && go.u.u32 == 5 && go.f == 'f' && go.w.u64 == 6);
    struct A16 la = { 'x', -5, 'y' };
    struct Outer lo = go;
    lo.u.u32 += 10;
    lo.w.u64 *= 7;
    la.x -= 1;
    CHK(la.c == 'x' && la.x == -6 && la.d == 'y' && lo.u.u32 == 15 && lo.w.u64 == 42);
    CHK(((unsigned long)&la) % 16 == 0 && ((unsigned long)&lo) % 16 == 0);
    struct P1 p1 = { -7, 'q' };
    struct P1 parr[3];
    parr[1] = p1;
    parr[2].a = parr[1].a * 3;
    CHK(parr[1].b == 'q' && parr[2].a == -21 && (char *)&parr[2] - (char *)&parr[0] == 10);
    return 42;
}
