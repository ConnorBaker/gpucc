extern "C" int printf(const char*, ...);
inline void* operator new(unsigned long, void* p) noexcept { return p; }
inline void operator delete(void*, void*) noexcept {}
struct P { int a; P() : a(7) { printf("P() %d\n", a); } P(int x) : a(x) { printf("P(int) %d\n", a); } ~P() { printf("~P %d\n", a); } };
struct Agg { int x; double y; };
struct Shape { int id; Shape(int i) : id(i) {} virtual int area() const { return 0; } virtual ~Shape() { printf("~Shape %d\n", id); } };
struct Rect : Shape { int w, h; long extra[4]; Rect(int i, int a, int b) : Shape(i), w(a), h(b) {} int area() const override { return w * h; } ~Rect() override { printf("~Rect %d\n", w * h); } };
struct Node { int v; Node* next; };
template <class T, class... A> T* make(A... a) { return new T(a...); }
Shape* make_shape(int k) { if (k == 0) return new Shape(1); return new Rect(2, 3, 4); }
int main() {
    int x = 3;
    (void)x;
    P* p = new P(5); P* q = ::new P; P* r = new P{6}; int* i = new int(9); int* z = new int(); long* u = new long;
    *u = 44;
    printf("%d %d %d %d %d %ld\n", p->a, q->a, r->a, *i, *z, *u);
    delete p; ::delete q; delete r; delete i; delete z; delete u;
    Agg* a = new Agg{1, 2.5}; Agg* b = new Agg();
    printf("%d %g %d %g\n", a->x, a->y, b->x, b->y);
    delete a; delete b;
    Shape* s0 = make_shape(0); Shape* s1 = make_shape(1);
    printf("area %d %d\n", s0->area(), s1->area());
    delete s0; delete s1;
    Shape* null_shape = nullptr; delete null_shape; int* null_int = nullptr; delete null_int;
    int n = 5; int* arr = new int[n]; for (int k = 0; k < n; ++k) arr[k] = k * k;
    long* zs = new long[4]();
    printf("arr %d %d %ld %ld\n", arr[2], arr[4], zs[0], zs[3]);
    delete[] arr; delete[] zs;
    Node* head = nullptr;
    for (int k = 0; k < 4; ++k) { Node* nn = new Node{k, head}; head = nn; }
    int sum = 0; while (head) { Node* nx = head->next; sum = sum * 10 + head->v; delete head; head = nx; }
    printf("list %d\n", sum);
    char buf[64]; P* placed = new (buf) P(77); printf("placed %d %d\n", placed->a, (int)((void*)placed == (void*)buf)); placed->~P();
    P* made = make<P>(12); Rect* mr = make<Rect>(9, 2, 5);
    printf("made %d %d\n", made->a, mr->area());
    delete made; delete mr;
    int** pp = new int*(nullptr); printf("pp %d\n", (int)(*pp == nullptr)); delete pp;
    return 0;
}
