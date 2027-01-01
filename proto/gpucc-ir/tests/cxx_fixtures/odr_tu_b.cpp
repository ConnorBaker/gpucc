@SHARED@
int use_b(K& k) { int n = 50; return k.get() + helper(2) + K::twice(3) + K::outside(9) + k.later() + sq(4) + tu_local(2) + k.later_inline() + apply([n](int q) { return q * n; }, 2); }
int main() { K k(4); printf("%d %d\n", use_a(k), use_b(k)); return 0; }
