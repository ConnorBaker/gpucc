extern "C" int printf(const char*, ...);
struct G { int id; G(int i) : id(i) { printf("ctor %d\n", id); } ~G() { printf("dtor %d\n", id); } int get() const { return id; } };
enum Color { Red, Green = 5, Blue };
enum class Op : unsigned char { Add = 200, Sub, Mul };
int classify(int k) {
    switch (k) {
        case 0: return 10;
        case 1:
        case 2: return 20;
        case -3: return 30;
        default: return 99;
        case 7: return 70;
    }
}
int fall(int k) {
    int r = 0;
    switch (k) {
        case 1: r += 1; [[fallthrough]];
        case 2: r += 2;
        case 3: r += 4; break;
        case 4: { G g(k); r += g.get() * 100; break; }
        default: r = -1;
    }
    return r;
}
int color(Color c) { switch (c) { case Red: return 1; case Green: return 2; case Blue: return 3; } return 0; }
int op(Op o, int a, int b) { switch (o) { case Op::Add: return a + b; case Op::Sub: return a - b; case Op::Mul: return a * b; default: break; } return -1; }
int loop_mix(int n) {
    int s = 0;
    for (int i = 0; i < n; ++i) {
        G g(i);
        switch (i % 4) {
            case 0: continue;
            case 1: s += 1; break;
            case 2: { G inner(100 + i); if (i > 4) break; s += 10; }
            // fallthrough
            default: s += 100;
        }
        s += 1000;
    }
    return s;
}
long wide(unsigned long v) { switch (v) { case 0xFFFFFFFFFFUL: return 1; case 5: return 2; } return 3; }
int uns(unsigned u) { switch (u) { case 0xFFFFFFFFu: return 1; case 0x80000000u: return 2; default: return 0; } }
int chr(char c) { switch (c) { case 'a': return 1; case '\n': return 2; case 'z' - 1: return 3; } return 0; }
int tmp_cond() { switch (G(3).get()) { case 3: printf("in switch\n"); return 1; } return 0; }
int empty(int k) { switch (k) { } switch (k) { default: ; } switch (k) { case 1: ; } return k; }
int nested(int a, int b) {
    switch (a) {
        case 1:
            switch (b) { case 1: return 11; case 2: break; default: return 19; }
            return 12;
        case 2: while (b > 0) { if (b == 3) break; --b; } return 20 + b;
    }
    return 0;
}
int main() {
    for (int k = -4; k < 9; ++k) printf("%d ", classify(k));
    printf("\n");
    for (int k = 0; k < 6; ++k) printf("%d ", fall(k));
    printf("\n%d %d %d\n", color(Red), color(Green), color(Blue));
    printf("%d %d %d %d\n", op(Op::Add, 6, 3), op(Op::Sub, 6, 3), op(Op::Mul, 6, 3), op((Op)1, 6, 3));
    printf("loop %d\n", loop_mix(9));
    printf("%ld %ld %ld\n", wide(0xFFFFFFFFFFUL), wide(5), wide(0xFFUL));
    printf("%d %d %d\n", uns(0xFFFFFFFFu), uns(0x80000000u), uns(1));
    printf("%d %d %d %d\n", chr('a'), chr('\n'), chr('y'), chr('q'));
    printf("%d\n", tmp_cond());
    printf("%d\n", empty(4));
    printf("%d %d %d %d %d %d\n", nested(1, 1), nested(1, 2), nested(1, 3), nested(2, 5), nested(2, 2), nested(3, 0));
    return 0;
}
