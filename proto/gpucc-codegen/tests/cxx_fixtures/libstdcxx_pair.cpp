#include <utility>
extern "C" int printf(const char*, ...);
int main() {
    std::pair<int, long> a(3, 4L);
    printf("a %d %ld\n", a.first, a.second);
    int i = 5; long l = 6;
    std::pair<int, long> b(i, l);
    printf("b %d %ld\n", b.first, b.second);
    std::pair<int, long> c(std::move(i), std::move(l));
    printf("c %d %ld\n", c.first, c.second);
    std::pair<int, long> d = std::pair<int, long>(7, 8L);
    printf("d %d %ld\n", d.first, d.second);
    auto e = std::make_pair(9, 10L);
    printf("e %d %ld\n", e.first, e.second);
    std::pair<int, long> f = std::make_pair(i, l);
    printf("f %d %ld\n", f.first, f.second);
    std::pair<long, long> g = std::make_pair(11, 12);
    printf("g %ld %ld\n", g.first, g.second);
    return 0;
}
