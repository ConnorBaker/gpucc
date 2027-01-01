#include <new>
extern "C" int printf(const char*, ...);
extern "C" void* malloc(unsigned long);
extern "C" void free(void*);
static int g_allocs() { return 0; }
struct Agg { int x; double y; int z[3]; };
struct Counter { int* slot; Counter(int* s) : slot(s) { *slot += 1; } ~Counter() { *slot += 100; } };
void* operator new(std::size_t n) { printf("new %d\n", (int)n); return malloc(n); }
void operator delete(void* p) noexcept { printf("delete\n"); free(p); }
void operator delete(void* p, std::size_t n) noexcept { printf("delete sized %d\n", (int)n); free(p); }
__attribute__((noinline)) void dirty() { volatile int junk[32]; for (int i = 0; i < 32; ++i) junk[i] = 0x5a5a5a5a; }
__attribute__((noinline)) int probe() { Agg t = Agg(); Agg u{}; Agg v = {}; return t.x + t.z[2] + u.x + u.z[1] + v.z[0] + (int)t.y + (int)u.y; }
int main() {
    (void)g_allocs;
    dirty();
    printf("probe %d\n", probe());
    int count = 0;
    Counter* volatile c = new Counter(&count);
    printf("count %d\n", count);
    delete c;
    printf("count %d\n", count);
    alignas(Agg) unsigned char storage[sizeof(Agg)];
    Agg* a = ::new (static_cast<void*>(storage)) Agg{4, 1.5, {1, 2, 3}};
    printf("%d %g %d\n", a->x, a->y, a->z[2]);
    long* volatile l = new long(5);
    printf("%ld\n", *l);
    delete l;
    return 0;
}
