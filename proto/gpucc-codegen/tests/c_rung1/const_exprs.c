/* Rung 1 gap 5: `sizeof(expr)` / `sizeof("str")` / `offsetof` / casts inside file-scope and
 * static initializers, enumerator values, and array bounds. */
int printf(const char *, ...);

struct T { char a; long b; short c[5]; };
typedef struct { unsigned char hdr[3]; struct T body[2]; double tail; } Rec;

static const int tbl0[] = { 3, 1, 4, 1, 5, 9, 2 };
static struct T g_t;
static Rec g_rec;

enum {
    E_TWICE_INT = sizeof(int) * 2,
    E_STR = (int)sizeof("abc"),
    E_OFF = __builtin_offsetof(struct T, c) + 1,
    E_TRUNC = (unsigned char)300,
    E_NEG = -(int)sizeof(long),
    E_EXPR = sizeof g_t.c / sizeof g_t.c[0],
    E_NEST = __builtin_offsetof(Rec, body[1].c[2]),
    E_COND = sizeof(long) == 8 ? 80 : 40,
    E_ALIGN = _Alignof(double) + _Alignof(char),
    E_NEXT
};

static const unsigned long k_size = sizeof(struct T);
static const int k_tbl[] = {
    (int)sizeof(struct T),
    (int)__builtin_offsetof(struct T, b),
    (int)sizeof(((struct T *)0)->c),
    (int)(sizeof(tbl0) / sizeof(tbl0[0])),
    (char)0x141,
    (int)3.99,
    (unsigned short)-1,
    E_OFF << 2,
    (int)sizeof(int[2 * 4]),
    (int)sizeof(g_rec.body),
    (int)sizeof(*g_rec.body),
    (int)sizeof("hello" "world"),
    (int)(unsigned char)-2,
    (int)(long)(short)0x18001,
    (int)sizeof(Rec) - (int)__builtin_offsetof(Rec, tail),
    E_NEXT,
};
static char g_buf[E_TWICE_INT + E_OFF];
static int g_arr[sizeof(struct T) / 4 + (int)sizeof("hello")];
static unsigned char g_mat[sizeof(short)][(int)sizeof(tbl0) / 4];
static const char *g_names[] = { "alpha", "be", "gam" };
static const int g_nnames = sizeof(g_names) / sizeof(g_names[0]);
static const double g_dk = (double)sizeof(int) / 3;
static const float g_fk = (float)(int)sizeof(Rec) * 0.5f;
static const long g_lk = (long)sizeof(g_buf) * (long)sizeof(g_arr) - (long)sizeof g_mat;
static const unsigned long g_ptrk = (unsigned long)(sizeof(void *) * 3) | (unsigned long)(unsigned char)0x1ff;
static struct { int n; char pad[sizeof(long) - 1]; unsigned long off; } g_desc = {
    (int)sizeof(Rec), { (char)E_STR }, __builtin_offsetof(Rec, body) + sizeof(struct T)
};

static int classify(unsigned long v) {
    switch (v) {
    case sizeof(int): return 1;
    case sizeof(struct T): return 2;
    case E_OFF: return 3;
    case (int)sizeof("0123456789"): return 4;
    default: return 0;
    }
}

int unit_main(void) {
    static const int loc[] = { sizeof(long), _Alignof(double), (int)sizeof(Rec), E_NEST };
    static unsigned char sbuf[sizeof(loc) + (unsigned)E_STR];
    char stack_buf[sizeof(loc) / sizeof(loc[0]) * 3];
    printf("enum %d %d %d %d %d %d %d %d %d %d\n", E_TWICE_INT, E_STR, E_OFF, E_TRUNC, E_NEG, E_EXPR, E_NEST,
           E_COND, E_ALIGN, E_NEXT);
    printf("k %lu", k_size);
    for (unsigned i = 0; i < sizeof(k_tbl) / sizeof(k_tbl[0]); i++) printf(" %d", k_tbl[i]);
    printf("\n");
    printf("bounds %d %d %d %d %d %d %d\n", (int)sizeof(g_buf), (int)sizeof(g_arr), (int)sizeof(g_mat),
           (int)sizeof(g_mat[0]), (int)sizeof(sbuf), (int)sizeof(stack_buf), (int)sizeof(loc));
    printf("vals %d %.9f %.3f %ld %lu %d %d %lu\n", g_nnames, g_dk, (double)g_fk, g_lk, g_ptrk, g_desc.n,
           g_desc.pad[0], g_desc.off);
    printf("loc %d %d %d %d\n", loc[0], loc[1], loc[2], loc[3]);
    printf("switch %d %d %d %d %d\n", classify(4), classify(sizeof(struct T)), classify(E_OFF), classify(11),
           classify(5));
    return 0;
}
