/* Rung 1 gap 1: `typedef struct Tag Alias;` used as `Alias *` before `struct Tag { ... }`,
 * completed in place later (zlib's `struct internal_state` / `z_stream` shape). */
int printf(const char *, ...);

typedef struct Node Node;
typedef struct List List;
typedef struct internal_state deflate_state;
struct Opaque;
typedef struct Opaque *OpaqueRef;

struct List { Node *head; Node *tail; int n; };

typedef struct z_stream_s {
    const unsigned char *next_in;
    unsigned avail_in;
    struct internal_state *state;
    void *(*zalloc)(void *, unsigned, unsigned);
    int data_type;
} z_stream;
typedef z_stream *z_streamp;

/* Prototypes and inline uses while `Node` / `internal_state` are still incomplete. */
static Node *node_at(Node *pool, int i);
int node_val(const Node *p);
static int state_level(const deflate_state *s);
static unsigned long ptr_bits(OpaqueRef r) { return (unsigned long)r; }
static Node *g_first;
static deflate_state *g_state;

struct Node { int v; Node *next; List *owner; short tag[3]; };

struct internal_state {
    z_streamp strm;
    int status;
    unsigned char window[37];
    long level;
    Node free_list[2];
};

static Node *node_at(Node *pool, int i) { return pool + i; }
int node_val(const Node *p) { return p->v; }
static int state_level(const deflate_state *s) { return (int)s->level; }

static void push(List *l, Node *n, int v) {
    n->v = v;
    n->next = 0;
    n->owner = l;
    n->tag[0] = (short)(v * 3);
    n->tag[2] = (short)-v;
    if (l->tail) l->tail->next = n; else l->head = n;
    l->tail = n;
    l->n++;
}

long fwd_struct_bind(z_streamp strm, deflate_state *s, long level) {
    strm->state = s;
    s->strm = strm;
    s->level = level;
    s->status = 42;
    g_state = s;
    return (long)(strm->state->strm == strm) + state_level(g_state);
}

int unit_main(void) {
    Node pool[5];
    List l = { 0, 0, 0 };
    for (int i = 0; i < 5; i++) push(&l, node_at(pool, i), 10 + i * i);
    g_first = l.head;
    long sum = 0;
    for (Node *p = g_first; p; p = p->next) sum = sum * 3 + node_val(p) + p->tag[0] + p->tag[2];
    printf("sizes %d %d %d %d\n", (int)sizeof(Node), (int)sizeof(struct internal_state),
           (int)sizeof(z_stream), (int)sizeof(List));
    printf("stride %d %d\n", (int)((char *)node_at(pool, 3) - (char *)pool),
           (int)(&pool[4] - node_at(pool, 1)));
    printf("list %d %ld %d %d\n", l.n, sum, l.tail->v, l.head->next->owner == &l);
    struct internal_state st;
    z_stream zs;
    zs.avail_in = 7;
    long bound = fwd_struct_bind(&zs, &st, 9);
    printf("bind %ld %d %d\n", bound, st.status, (int)st.strm->avail_in);
    st.free_list[1].v = 77;
    st.window[36] = 200;
    deflate_state *sp = &st;
    printf("nested %d %d %d\n", sp->free_list[1].v, sp->window[36], (int)ptr_bits((OpaqueRef)64));
    return 0;
}
