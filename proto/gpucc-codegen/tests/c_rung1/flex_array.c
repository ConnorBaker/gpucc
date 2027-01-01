/* C99 flexible array members (`T tail[];`) and GNU zero-length arrays (`T tail[0];`, glibc's
 * `struct file_handle`): zero-sized members that keep their alignment and index like arrays. */
int printf(const char *, ...);
void *malloc(unsigned long);
void free(void *);
void *memset(void *, int, unsigned long);
char *strcpy(char *, const char *);

struct file_handle_like { unsigned int handle_bytes; int handle_type; unsigned char f_handle[0]; };
struct flex { int n; long tail[]; };
struct inner0 { int a; char pad[0]; int b; };
struct cflex { char tag; char name[]; };
struct dflex { char tag; double vals[]; };
struct multi { short k, arr[3], rest[]; };
struct nest { int id; struct flex f; };
static struct flex gz = { 7 };
static struct cflex ge = { 'e', { } };

long flex_sum(const struct flex *x) {
    long s = 0;
    for (int i = 0; i < x->n; i++) s += x->tail[i];
    return s;
}

int unit_main(void) {
    printf("size %d %d %d %d %d %d %d\n", (int)sizeof(struct file_handle_like), (int)sizeof(struct flex),
           (int)sizeof(struct inner0), (int)sizeof(struct cflex), (int)sizeof(struct dflex), (int)sizeof(struct multi),
           (int)sizeof(struct nest));
    printf("off %d %d %d %d %d %d %d\n", (int)__builtin_offsetof(struct file_handle_like, f_handle),
           (int)__builtin_offsetof(struct flex, tail), (int)__builtin_offsetof(struct inner0, b),
           (int)__builtin_offsetof(struct cflex, name), (int)__builtin_offsetof(struct dflex, vals),
           (int)__builtin_offsetof(struct multi, rest), (int)_Alignof(struct dflex));
    struct flex *p = malloc(sizeof(struct flex) + 5 * sizeof(long));
    p->n = 5;
    for (int i = 0; i < 5; i++) p->tail[i] = (i + 1) * 1000003L;
    long *t = p->tail;
    struct cflex *c = malloc(sizeof(struct cflex) + 16);
    c->tag = 'T';
    strcpy(c->name, "flexible");
    struct file_handle_like *h = malloc(sizeof *h + 8);
    h->handle_bytes = 8;
    memset(h->f_handle, 0x5a, 8);
    h->f_handle[3] = 9;
    struct dflex *d = malloc(sizeof *d + 2 * sizeof(double));
    d->vals[1] = 2.5;
    d->tag = 1;
    struct multi *m = malloc(sizeof *m + 4 * sizeof(short));
    m->arr[2] = 30;
    m->rest[3] = -4;
    printf("use %ld %ld %s %c %d %d %d %.1f %d %c %d %d\n", flex_sum(p), t[4] - *(p->tail + 1), c->name, c->tag,
           h->f_handle[3], h->f_handle[7], (int)sizeof(h->f_handle), d->vals[1], gz.n, ge.tag,
           (int)((char *)&p->tail[2] - (char *)p), m->arr[2] + m->rest[3]);
    free(p);
    free(c);
    free(h);
    free(d);
    free(m);
    return 0;
}
