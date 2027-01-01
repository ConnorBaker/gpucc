@SHARED@
int K::outside(int x) { return x - 1; }
int K::later() const { return v * 3; }
int use_a(K& k) { int n = 5; return k.get() + k.vf() + helper(1) + K::twice(2) + sq(3) + tu_local(1) + k.later_inline() + apply([n](int q) { return q + n; }, 1); }
