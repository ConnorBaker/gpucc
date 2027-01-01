extern "C" int printf(const char*, ...);
struct Agg { int x; double y; int z[3]; };
struct Inner { int a; int b; };
struct Grid { int rows[2][3]; Inner cells[2]; long tail[4]; };
__attribute__((noinline)) void dirty() { volatile int junk[64]; for (int i = 0; i < 64; ++i) junk[i] = 0x5a5a5a5a; }
__attribute__((noinline)) int value_init_sum() {
    Agg t = Agg(); Agg u{}; Agg v = {};
    return t.x + t.z[2] + u.x + u.z[1] + v.z[0] + (int)t.y + (int)u.y;
}
__attribute__((noinline)) int grid_sum() {
    Grid g{{{1, 2, 3}, {4}}, {{5, 6}}, {7, 8}};
    int s = 0;
    for (int r = 0; r < 2; ++r) for (int c = 0; c < 3; ++c) s = s * 3 + g.rows[r][c];
    return s * 100 + g.cells[0].a + g.cells[0].b + g.cells[1].a + g.cells[1].b + (int)(g.tail[0] + g.tail[1] + g.tail[2] + g.tail[3]);
}
int main() {
    Agg a{4, 1.5, {1, 2, 3}};
    printf("%d %g %d\n", a.x, a.y, a.z[2]);
    Agg b = Agg{5, 2.5, {4, 5, 6}};
    printf("%d %g %d\n", b.x, b.y, b.z[1]);
    Agg c{6, 3.5, {9}};
    printf("%d %g %d %d %d\n", c.x, c.y, c.z[0], c.z[1], c.z[2]);
    dirty();
    printf("value-init %d\n", value_init_sum());
    dirty();
    printf("grid %d\n", grid_sum());
    return 0;
}
