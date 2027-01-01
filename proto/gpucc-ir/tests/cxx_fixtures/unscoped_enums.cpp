extern "C" int printf(const char*, ...);
enum Color { Red, Green = 5, Blue };
namespace n { enum Mode : short { Off = -1, On = 3 }; int m(Mode x) { return x * 2; } }
struct S { enum Kind { A = 2, B }; Kind k; int f(Kind q) { return q + k; } };
int color(Color c) { return c + 1; }
int pick(int) { return 1; }
int pick(Color) { return 2; }
int pick(long) { return 3; }
int main() {
    Color c = Blue;
    S s; s.k = S::B;
    int i = Green;
    printf("%d %d %d %d\n", color(Red), color(Green), color(c), i);
    printf("%d %d %d\n", pick(Red), pick(1), pick(c));
    printf("%d %d %d\n", n::m(n::On), n::m(n::Off), s.f(S::A));
    printf("%d %d\n", (int)sizeof(Color), (int)sizeof(n::Mode));
    Color d = (Color)1; Color e = static_cast<Color>(6);
    printf("%d %d %d\n", d, e == Blue, c != Red);
    return 0;
}
