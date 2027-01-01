extern "C" int printf(const char*, ...);

static void log_ev(const char* tag, int id) {
    printf("%s(%d)\n", tag, id);
}

struct RaiiGuard {
    int id;
    explicit RaiiGuard(int i) : id(i) {
        log_ev("+Guard", id);
    }
    RaiiGuard(const RaiiGuard& o) : id(o.id + 100) {
        log_ev("+GuardCopy", id);
    }
    ~RaiiGuard() {
        log_ev("~Guard", id);
    }
};

// 3-level polymorphic exception hierarchy (`__class_type_info` + `__si_class_type_info`).
struct BaseError {
    int err_code;
    explicit BaseError(int c) : err_code(c) {
        log_ev("+BaseError", err_code);
    }
    BaseError(const BaseError& o) : err_code(o.err_code) {
        log_ev("+BaseErrorCopy", err_code);
    }
    virtual ~BaseError() {
        log_ev("~BaseError", err_code);
    }
    virtual const char* what() const {
        return "BaseError";
    }
    virtual int severity() const {
        return err_code;
    }
};

struct MidError : BaseError {
    int layer;
    MidError(int c, int l) : BaseError(c), layer(l) {
        log_ev("+MidError", layer);
    }
    MidError(const MidError& o) : BaseError(o.err_code), layer(o.layer) {
        log_ev("+MidErrorCopy", layer);
    }
    ~MidError() override {
        log_ev("~MidError", layer);
    }
    const char* what() const override {
        return "MidError";
    }
    int severity() const override {
        return err_code + layer * 10;
    }
};

struct DerivedError : MidError {
    int detail;
    DerivedError(int c, int l, int d) : MidError(c, l), detail(d) {
        log_ev("+DerivedError", detail);
    }
    DerivedError(const DerivedError& o) : MidError(o.err_code, o.layer), detail(o.detail) {
        log_ev("+DerivedErrorCopy", detail);
    }
    ~DerivedError() override {
        log_ev("~DerivedError", detail);
    }
    const char* what() const override {
        return "DerivedError";
    }
    int severity() const override {
        return err_code + layer * 10 + detail * 100;
    }
};

// Non-polymorphic base + polymorphic derived (`base_byte_offset == 8`, `__vmi_class_type_info` upcast!).
struct PlainPayloadBase {
    int magic;
    int extra;
    PlainPayloadBase(int m, int e) : magic(m), extra(e) {}
};

struct PolyOverPlainErr : PlainPayloadBase {
    int tag;
    PolyOverPlainErr(int m, int e, int t) : PlainPayloadBase(m, e), tag(t) {}
    virtual ~PolyOverPlainErr() {
        log_ev("~PolyOverPlainErr", tag);
    }
    virtual int tag_val() const {
        return tag;
    }
};

// Partially-constructed class (`[except.ctor]/2`): `m1` and `Base` must unwind when `m2` throws!
static int maybe_fail_init(int v, bool fail) {
    if (fail) {
        throw -77;
    }
    return v;
}

struct PartialCtorObj : RaiiGuard {
    RaiiGuard m1;
    RaiiGuard m2;
    PartialCtorObj(bool fail)
        : RaiiGuard(901), m1(902), m2(maybe_fail_init(903, fail)) {
        log_ev("+PartialBody", 904);
    }
    ~PartialCtorObj() {
        log_ev("~PartialBody", 904);
    }
};

// ---------------------------------------------------------------------------
// 4-frame call chain testing both non-throwing (`mode == 0`) and throwing paths:
//   `frame0_entry` -> `frame1_outer` -> `frame2_middle` -> `frame3_leaf`
// Every frame constructs multiple RAII locals (plus block-scoped & loop-scoped RAII locals)
// and uses callee-saved values across the call sites to stress unwind CFI restoration!
// ---------------------------------------------------------------------------

int frame3_leaf(int mode, int seed) {
    RaiiGuard g3a(31);
    int computed = seed * 3 + 1;
    RaiiGuard g3b(32);
    if (mode == 1) {
        RaiiGuard g3c(33);
        throw DerivedError(7, 4, 2);
    }
    if (mode == 2) {
        throw 4242;
    }
    if (mode == 3) {
        throw "cstr-payload-ok";
    }
    if (mode == 4) {
        throw PolyOverPlainErr(1234, 5678, 99);
    }
    log_ev("leaf-ok", computed);
    return computed;
}

int frame2_middle(int mode, int seed) {
    RaiiGuard g2a(21);
    int keep_across_call = seed + 100;
    {
        RaiiGuard g2_inner(22);
        int r = frame3_leaf(mode, seed + 1);
        keep_across_call = keep_across_call + r;
    }
    RaiiGuard g2_after(23);
    return keep_across_call;
}

int frame1_outer(int mode, int seed) {
    RaiiGuard g1a(11);
    int saved_a = seed + 500;
    int saved_b = seed + 600;
    // Inner `try` whose `catch (double)` does NOT match `DerivedError`, `int`, or `const char*`,
    // forcing clean fallthrough unwinding out of `frame1_outer` after destroying `g1b` and `g1a`!
    try {
        RaiiGuard g1b(12);
        int v = frame2_middle(mode, seed + 2);
        return v + saved_a + saved_b;
    } catch (double never_hit) {
        log_ev("wrong-double", (int)never_hit);
        return -1;
    }
}

int frame0_entry(int mode) {
    int preserved = 7000 + mode;
    RaiiGuard g0(1);
    try {
        int res = frame1_outer(mode, 10);
        printf("normal-res=%d preserved=%d\n", res, preserved);
        return res;
    } catch (int xi) {
        RaiiGuard gh(51);
        printf("caught-int=%d preserved=%d\n", xi, preserved);
        return xi + preserved;
    } catch (const char* xs) {
        RaiiGuard gh(52);
        printf("caught-cstr=%s preserved=%d\n", xs, preserved);
        return preserved;
    } catch (const BaseError& e) {
        RaiiGuard gh(53);
        printf("caught-base what=%s sev=%d code=%d preserved=%d\n",
               e.what(), e.severity(), e.err_code, preserved);
        // Test early `return` from inside a `catch` block (must destroy `gh` AND run
        // `__cxa_end_catch()` -> `~DerivedError` -> `~MidError` -> `~BaseError`!).
        return e.severity() + preserved;
    } catch (const PlainPayloadBase& pb) {
        printf("caught-plain-upcast magic=%d extra=%d preserved=%d\n",
               pb.magic, pb.extra, preserved);
        return pb.magic + pb.extra;
    }
}

// ---------------------------------------------------------------------------
// `catch (...)` + bare `throw;` rethrow (both cross-function and intra-function nested `try`)
// + mutation through non-const `catch (BaseError&)` before `throw;`!
// ---------------------------------------------------------------------------

void rethrow_filter_middle(int which) {
    RaiiGuard gm(61);
    try {
        RaiiGuard gt(62);
        frame3_leaf(which, 5);
    } catch (...) {
        RaiiGuard gc(63);
        log_ev("catch-all-rethrow", which);
        throw;
    }
}

void test_catch_all_and_rethrow() {
    printf("=== catch_all_and_rethrow ===\n");
    try {
        RaiiGuard go(60);
        rethrow_filter_middle(1);
    } catch (const MidError& me) {
        printf("outer-caught-mid what=%s sev=%d layer=%d\n",
               me.what(), me.severity(), me.layer);
    }

    // Intra-function nested `try` + non-const reference mutation before `throw;`:
    try {
        RaiiGuard g_out(70);
        try {
            RaiiGuard g_in(71);
            throw DerivedError(3, 5, 1);
        } catch (BaseError& mut_ref) {
            RaiiGuard g_mut(72);
            mut_ref.err_code = 99;
            throw;
        }
    } catch (const BaseError& final_ref) {
        printf("mutated-rethrow what=%s sev=%d code=%d\n",
               final_ref.what(), final_ref.severity(), final_ref.err_code);
    }
}

// Ternary throw expression `[expr.cond]/2` + partially-constructed object unwinding `[except.ctor]/2`.
int checked_reciprocal_scaled(int x) {
    return x != 0 ? (1000 / x) : throw "division-by-zero";
}

void test_ternary_and_partial_ctor() {
    printf("=== ternary_and_partial_ctor ===\n");
    try {
        int a = checked_reciprocal_scaled(25);
        printf("recip-ok=%d\n", a);
        int b = checked_reciprocal_scaled(0);
        printf("recip-unreachable=%d\n", b);
    } catch (const char* const& msg_ref) {
        printf("recip-err=%s\n", msg_ref);
    }

    try {
        PartialCtorObj ok_obj(false);
        log_ev("partial-alive", ok_obj.id);
    } catch (int e) {
        printf("unexpected-ok=%d\n", e);
    }

    try {
        PartialCtorObj bad_obj(true);
        log_ev("unreachable-bad", bad_obj.id);
    } catch (int e) {
        printf("partial-ctor-caught=%d\n", e);
    }
}

// NRVO candidate returning >16-byte non-trivial class (passed via hidden `__sret` pointer):
// when `fail == true`, `*__sret` was already constructed and MUST be destroyed on unwind, whereas
// when `fail == false`, `*__sret` is returned alive to the caller!
struct BigNrvoBox {
    long a;
    long b;
    long c;
    explicit BigNrvoBox(long v) : a(v), b(v + 1), c(v + 2) {
        log_ev("+BigNrvo", (int)v);
    }
    BigNrvoBox(const BigNrvoBox& o) : a(o.a), b(o.b), c(o.c) {
        log_ev("+BigNrvoCopy", (int)a);
    }
    ~BigNrvoBox() {
        log_ev("~BigNrvo", (int)a);
    }
};

BigNrvoBox make_nrvo_or_throw(bool fail) {
    BigNrvoBox box(810);
    RaiiGuard local_g(811);
    if (fail) {
        throw 812;
    }
    return box;
}

int takes_guard_by_val_and_throws(RaiiGuard by_val, bool fail) {
    log_ev("in-byval-fn", by_val.id);
    if (fail) {
        throw 851;
    }
    return by_val.id;
}

void test_nrvo_byval_catch_and_loop_exits() {
    printf("=== nrvo_byval_catch_and_loop_exits ===\n");
    {
        BigNrvoBox ok_box = make_nrvo_or_throw(false);
        printf("nrvo-ok=%ld\n", ok_box.a + ok_box.b + ok_box.c);
    }
    try {
        BigNrvoBox bad_box = make_nrvo_or_throw(true);
        printf("nrvo-unreach=%ld\n", bad_box.a);
    } catch (int code) {
        printf("nrvo-caught=%d\n", code);
    }

    // Catching polymorphic DerivedError BY VALUE (`BaseError sliced`): copy-constructs `sliced`
    // via `__cxa_get_exception_ptr`, slices vptr to `BaseError`, and destroys `sliced` BEFORE
    // `__cxa_end_catch()` destroys the in-flight `DerivedError`!
    try {
        throw DerivedError(9, 3, 1);
    } catch (BaseError sliced) {
        printf("caught-by-value what=%s sev=%d\n", sliced.what(), sliced.severity());
    }

    // Temporary by-value non-trivial argument destroyed when callee throws:
    try {
        int v = takes_guard_by_val_and_throws(RaiiGuard(850), true);
        printf("byval-unreach=%d\n", v);
    } catch (int code) {
        printf("byval-caught=%d\n", code);
    }

    // `for`-init RAII unwinding AND `continue` / `break` exiting a `catch` handler (must run
    // `__cxa_end_catch()` on every `continue` and `break`!):
    for (int iter = 0; iter < 3; ++iter) {
        try {
            RaiiGuard g_loop(870 + iter);
            throw DerivedError(10 + iter, 1, 1);
        } catch (const BaseError& e) {
            printf("loop-catch iter=%d code=%d\n", iter, e.err_code);
            if (iter == 0) {
                continue;
            }
            if (iter == 1) {
                break;
            }
        }
    }

    try {
        for (RaiiGuard g_for_init(890); g_for_init.id > 0;) {
            RaiiGuard g_for_body(891);
            throw 892;
        }
    } catch (int code) {
        printf("for-unwind-caught=%d\n", code);
    }
}

int main() {
    printf("=== mode 0 (non-throwing) ===\n");
    int r0 = frame0_entry(0);
    printf("r0=%d\n", r0);

    printf("=== mode 1 (DerivedError -> const BaseError& across 4 frames) ===\n");
    int r1 = frame0_entry(1);
    printf("r1=%d\n", r1);

    printf("=== mode 2 (int) ===\n");
    int r2 = frame0_entry(2);
    printf("r2=%d\n", r2);

    printf("=== mode 3 (const char*) ===\n");
    int r3 = frame0_entry(3);
    printf("r3=%d\n", r3);

    printf("=== mode 4 (non-zero offset PlainPayloadBase upcast) ===\n");
    int r4 = frame0_entry(4);
    printf("r4=%d\n", r4);

    test_catch_all_and_rethrow();
    test_ternary_and_partial_ctor();
    test_nrvo_byval_catch_and_loop_exits();
    printf("=== done ===\n");
    return 0;
}
