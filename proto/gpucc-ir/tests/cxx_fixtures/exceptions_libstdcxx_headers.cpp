#include <type_traits>
#include <utility>

extern "C" int printf(const char*, ...);

struct ErrRoot {
    int code;
    explicit ErrRoot(int c) : code(c) {}
    virtual ~ErrRoot() {
        printf("~ErrRoot(%d)\n", code);
    }
    virtual const char* kind() const {
        return "ErrRoot";
    }
};

struct ErrLeaf : ErrRoot {
    int sub;
    ErrLeaf(int c, int s) : ErrRoot(c), sub(s) {}
    ~ErrLeaf() override {
        printf("~ErrLeaf(%d)\n", sub);
    }
    const char* kind() const override {
        return "ErrLeaf";
    }
};

static_assert(std::is_base_of_v<ErrRoot, ErrLeaf>, "ErrLeaf must derive from ErrRoot");
static_assert(std::has_virtual_destructor_v<ErrLeaf>, "ErrLeaf must have virtual dtor");

template <typename E, typename = std::enable_if_t<std::is_base_of_v<ErrRoot, std::decay_t<E>>>>
void raise_derived_exception(E&& err) {
    throw std::forward<E>(err);
}

struct ScopeNote {
    int tag;
    explicit ScopeNote(int t) : tag(t) {
        printf("+ScopeNote(%d)\n", tag);
    }
    ScopeNote(ScopeNote&& o) noexcept : tag(o.tag) {
        o.tag = -1;
    }
    ~ScopeNote() {
        if (tag >= 0) {
            printf("~ScopeNote(%d)\n", tag);
        }
    }
};

int run_header_exception_flow(bool should_throw) {
    ScopeNote n1(10);
    ScopeNote n2 = std::move(n1);
    ScopeNote n3(30);
    if (should_throw) {
        raise_derived_exception(ErrLeaf(404, 17));
    }
    return 99;
}

int main() {
    printf("ok=%d\n", run_header_exception_flow(false));
    try {
        int r = run_header_exception_flow(true);
        printf("unreachable=%d\n", r);
    } catch (const ErrRoot& e) {
        printf("caught kind=%s code=%d\n", e.kind(), e.code);
    }
    return 0;
}
