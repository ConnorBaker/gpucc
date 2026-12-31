//! Regression tests for the ten red-team findings against `gpucc-clang-bridge`.
//!
//! Every runtime check links bridge-compiled objects against a `g++ -O2`-compiled `main` and
//! executes the result natively, so the expected values come from the reference compiler's ABI
//! rather than from the bridge itself.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use gpucc_clang_bridge::{
    BatchDeduplicationStats, ClangAstConfig, SourceDialect, build_clang_ast_args,
    compile_batch_to_artifacts,
};
use gpucc_ir::TargetArch;

const WIDE_FLOAT_ERR: &str = "64-bit double is not yet lowered in MirType without F64";

const STB_LOCAL: u8 = 0;
const STB_GLOBAL: u8 = 1;
const STB_WEAK: u8 = 2;
const SHN_UNDEF: u16 = 0;

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TEST_SEQ.fetch_add(1, Ordering::SeqCst);
        let p = std::env::temp_dir().join(format!(
            "gpucc_bridge_redteam_{tag}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).expect("create temp test dir");
        Self(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn write(&self, name: &str, content: &str) -> PathBuf {
        let p = self.0.join(name);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).expect("create parent dir");
        }
        fs::write(&p, content).expect("write test source");
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bridge_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_gpucc-clang-bridge"))
}

fn find_gxx() -> PathBuf {
    if let Ok(out) = Command::new("g++").arg("--version").output()
        && out.status.success()
    {
        return PathBuf::from("g++");
    }
    let fallback = PathBuf::from("/usr/bin/g++");
    assert!(
        fallback.is_file(),
        "g++ is required for the ABI cross-link tests"
    );
    fallback
}

/// `true` when the host C/C++ toolchain can really produce an executable: the `gcc` driver the
/// bridge CLI links through runs from `$PATH`, and `g++` compiles, assembles and links a trivial
/// program (it shells out to `as` / `ld`, which a pure-sandbox simulation with only `cargo` and
/// `rustc` on `$PATH` lacks even when a bare `g++` binary is reachable by absolute path).
/// Otherwise prints a `[SKIP]` note so the caller skips ONLY its external link + run step.
fn host_link_toolchain_works(test: &str) -> bool {
    static WORKS: OnceLock<bool> = OnceLock::new();
    let works = *WORKS.get_or_init(|| {
        let runs = |tool: &str| {
            Command::new(tool)
                .arg("--version")
                .output()
                .is_ok_and(|o| o.status.success())
        };
        let gxx = if runs("g++") {
            PathBuf::from("g++")
        } else if Path::new("/usr/bin/g++").is_file() {
            PathBuf::from("/usr/bin/g++")
        } else {
            return false;
        };
        let dir = TempDir::new("host_toolchain_probe");
        let src = dir.write("probe.cpp", "int main() { return 0; }\n");
        runs("gcc")
            && Command::new(gxx)
                .arg(&src)
                .arg("-o")
                .arg(dir.path().join("probe"))
                .output()
                .is_ok_and(|o| o.status.success())
    });
    if !works {
        eprintln!("[SKIP] {test}: no working host gcc/g++ toolchain (pure sandbox?) - skipped link + run");
    }
    works
}

fn host_target() -> TargetArch {
    if cfg!(target_arch = "aarch64") {
        TargetArch::AArch64
    } else {
        TargetArch::X86_64
    }
}

fn cpp20_cfg(include_dir: &Path) -> ClangAstConfig {
    ClangAstConfig {
        std_flag: Some("-std=c++20".to_string()),
        extra_frontend_args: vec!["-I".to_string(), include_dir.to_string_lossy().into_owned()],
        ..ClangAstConfig::default()
    }
}

/// Compile `sources` as one whole-program batch and write `<stem>.o` next to each source.
fn compile_batch(
    dir: &TempDir,
    sources: &[PathBuf],
) -> Result<(Vec<PathBuf>, BatchDeduplicationStats), String> {
    let (artifacts, stats) =
        compile_batch_to_artifacts(sources, host_target(), false, &cpp20_cfg(dir.path()))?;
    let mut objs = Vec::with_capacity(artifacts.len());
    for (src, bytes) in &artifacts {
        assert_eq!(&bytes[0..4], b"\x7fELF", "bridge must emit ELF objects");
        let obj = src.with_extension("o");
        fs::write(&obj, bytes).expect("write object");
        objs.push(obj);
    }
    Ok((objs, stats))
}

/// Compile one source and return the bridge's error message; panics if it compiled.
fn expect_compile_error(dir: &TempDir, name: &str, source: &str) -> String {
    let src = dir.write(name, source);
    match compile_batch(dir, &[src]) {
        Ok(_) => panic!("`{name}` must be rejected, but the bridge compiled it:\n{source}"),
        Err(e) => e,
    }
}

fn assert_success(what: &str, out: &Output) {
    assert!(
        out.status.success(),
        "{what} failed ({:?}):\nstdout: {}\nstderr: {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Link `g++ -O2 <main_src> <objs...>` and run it; the program must exit 0.
fn link_with_gxx_o2_and_run(dir: &TempDir, exe_name: &str, main_src: &Path, objs: &[PathBuf]) {
    if !host_link_toolchain_works(exe_name) {
        return;
    }
    let exe = dir.path().join(exe_name);
    let mut link = Command::new(find_gxx());
    link.args(["-O2", "-std=c++20", "-I"])
        .arg(dir.path())
        .arg(main_src);
    for o in objs {
        link.arg(o);
    }
    link.arg("-o").arg(&exe);
    let link_out = link.output().expect("invoke g++");
    assert_success("g++ -O2 link against bridge objects", &link_out);

    let run = Command::new(&exe).output().expect("execute linked binary");
    assert!(
        run.status.success(),
        "`{exe_name}` exited {:?} (non-zero = index of the first failed check):\nstdout: {}\nstderr: {}",
        run.status.code(),
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
}

fn extract_elf_section<'a>(elf: &'a [u8], target_name: &str) -> Option<&'a [u8]> {
    if elf.len() < 64 || &elf[0..4] != b"\x7fELF" {
        return None;
    }
    let e_shoff = u64::from_le_bytes(elf[40..48].try_into().ok()?) as usize;
    let e_shentsize = u16::from_le_bytes(elf[58..60].try_into().ok()?) as usize;
    let e_shnum = u16::from_le_bytes(elf[60..62].try_into().ok()?) as usize;
    let e_shstrndx = u16::from_le_bytes(elf[62..64].try_into().ok()?) as usize;
    if e_shnum == 0 || e_shstrndx >= e_shnum {
        return None;
    }
    let shstr_hdr = e_shoff + e_shstrndx * e_shentsize;
    let shstr_off =
        u64::from_le_bytes(elf[shstr_hdr + 24..shstr_hdr + 32].try_into().ok()?) as usize;
    let shstr_sz =
        u64::from_le_bytes(elf[shstr_hdr + 32..shstr_hdr + 40].try_into().ok()?) as usize;
    let shstr = &elf[shstr_off..shstr_off + shstr_sz];

    for idx in 0..e_shnum {
        let sh = e_shoff + idx * e_shentsize;
        let st_name = u32::from_le_bytes(elf[sh..sh + 4].try_into().ok()?) as usize;
        if st_name < shstr.len() {
            let nul = shstr[st_name..].iter().position(|&b| b == 0).unwrap_or(0);
            let name = std::str::from_utf8(&shstr[st_name..st_name + nul]).unwrap_or("");
            if name == target_name {
                let off = u64::from_le_bytes(elf[sh + 24..sh + 32].try_into().ok()?) as usize;
                let sz = u64::from_le_bytes(elf[sh + 32..sh + 40].try_into().ok()?) as usize;
                return Some(&elf[off..off + sz]);
            }
        }
    }
    None
}

#[derive(Debug)]
struct ElfSym {
    name: String,
    bind: u8,
    shndx: u16,
}

/// Named symbols of an ELF64 relocatable object (`.symtab` + `.strtab`).
fn elf_symbols(obj_path: &Path) -> Vec<ElfSym> {
    let elf = fs::read(obj_path).expect("read object");
    let symtab = extract_elf_section(&elf, ".symtab").expect(".symtab");
    let strtab = extract_elf_section(&elf, ".strtab").expect(".strtab");
    symtab
        .chunks_exact(24)
        .filter_map(|ent| {
            let st_name = u32::from_le_bytes(ent[0..4].try_into().ok()?) as usize;
            let nul = strtab.get(st_name..)?.iter().position(|&b| b == 0)?;
            let name = std::str::from_utf8(&strtab[st_name..st_name + nul]).ok()?;
            (!name.is_empty()).then(|| ElfSym {
                name: name.to_string(),
                bind: ent[4] >> 4,
                shndx: u16::from_le_bytes([ent[6], ent[7]]),
            })
        })
        .collect()
}

/// Binding of the *definition* of `name` in `obj_path`, if the object defines it.
fn defined_binding(obj_path: &Path, name: &str) -> Option<u8> {
    elf_symbols(obj_path)
        .into_iter()
        .find(|s| s.name == name && s.shndx != SHN_UNDEF)
        .map(|s| s.bind)
}

// ---------------------------------------------------------------------------------------------
// Bug 1: by-value struct returns > 8 bytes (sret) and AAPCS64 HFA float structs
// ---------------------------------------------------------------------------------------------

#[test]
fn redteam_01_sret_struct_returns_and_hfa_float_structs_are_rejected_cleanly() {
    let dir = TempDir::new("sret_hfa");

    // Calling an *external* function returning a 16-byte struct: used to read x0 as a pointer.
    let err = expect_compile_error(
        &dir,
        "call_pair16.cpp",
        r#"
struct Pair16 { long a; long b; };
Pair16 make_pair16(long x);
long use_pair16(long x) { Pair16 p = make_pair16(x); return p.a + p.b; }
"#,
    );
    assert!(
        err.contains("sret") && err.contains("Pair16") && err.contains("make_pair16"),
        "expected a descriptive sret error for the Pair16 call, got: {err}"
    );

    // 24-byte padded struct, returned by a function *defined* in the same TU.
    let err = expect_compile_error(
        &dir,
        "call_padded.cpp",
        r#"
struct Padded { char tag; long wide; int tail; };
Padded make_padded(long x);
long use_padded(long x) { return make_padded(x).wide; }
"#,
    );
    assert!(
        err.contains("sret") && err.contains("Padded"),
        "expected a descriptive sret error for the Padded call, got: {err}"
    );

    let err = expect_compile_error(
        &dir,
        "define_pair16.cpp",
        r#"
struct Pair16 { long a; long b; };
Pair16 define_pair16(long x) { Pair16 p = { x, x + 1 }; return p; }
"#,
    );
    assert!(
        err.contains("sret") && err.contains("Pair16"),
        "expected a descriptive sret error for the Pair16 definition, got: {err}"
    );

    // AAPCS64 HFA: `struct { float x, y; }` travels in v0/v1, never in x0.
    for (name, source) in [
        (
            "hfa_arg.cpp",
            r#"
struct Float2 { float x, y; };
float take_float2(Float2 v);
float pass_float2(float a) { Float2 v = { a, a }; return take_float2(v); }
"#,
        ),
        (
            "hfa_ret.cpp",
            r#"
struct Float2 { float x, y; };
Float2 make_float2(float a);
float read_float2(float a) { return make_float2(a).x; }
"#,
        ),
        (
            "hfa_param_def.cpp",
            r#"
struct Float2 { float x, y; };
float sum_float2(Float2 v) { return v.x + v.y; }
"#,
        ),
        (
            "hfa_ret_def.cpp",
            r#"
struct Float2 { float x, y; };
Float2 build_float2(float a) { Float2 v = { a, a }; return v; }
"#,
        ),
    ] {
        let err = expect_compile_error(&dir, name, source);
        assert!(
            err.contains("HFA") && err.contains("Float2"),
            "`{name}`: expected a descriptive HFA error, got: {err}"
        );
    }

    // Control: a mixed `{ float; int; }` struct is *not* an HFA, is passed in a general-purpose
    // register on both AAPCS64 and SysV x86-64, and must keep working end to end.
    let bridge_src = dir.write(
        "mixed_ok.cpp",
        r#"
struct Mixed { float f; int i; };
int gxx_take_mixed(Mixed m);
int bridge_pass_mixed(int i) { Mixed m = { 1.5f, i }; return gxx_take_mixed(m); }
"#,
    );
    let main_src = dir.write(
        "mixed_main.cpp",
        r#"
struct Mixed { float f; int i; };
int bridge_pass_mixed(int i);
int gxx_take_mixed(Mixed m) { return (m.f == 1.5f && m.i == 7) ? 1 : 0; }
int main() { return bridge_pass_mixed(7) == 1 ? 0 : 1; }
"#,
    );
    let (objs, _) = compile_batch(&dir, &[bridge_src]).expect("non-HFA struct must compile");
    link_with_gxx_o2_and_run(&dir, "mixed_ok", &main_src, &objs);
}

// ---------------------------------------------------------------------------------------------
// Bug 2: typedef / alias return types (`std::uint64_t ()` has no `desugaredQualType`)
// ---------------------------------------------------------------------------------------------

#[test]
fn redteam_02_typedef_and_cstdint_return_types_keep_full_64_bit_width() {
    let dir = TempDir::new("typedef_ret");
    let bridge_src = dir.write(
        "typedef_ret.cpp",
        r#"
#include <cstddef>
#include <cstdint>

typedef unsigned long long my_u64;
using my_i16 = short;
namespace app { typedef std::int64_t wide_t; }

std::uint64_t rt_u64_max() { return 0xffffffffffffffffULL; }
std::int64_t rt_i64_min() { return -9223372036854775807LL - 1; }
std::size_t rt_size(std::size_t n) { return n + 0x100000000ULL; }
std::uintptr_t rt_uintptr(std::uintptr_t v) { return v | 0x8000000000000000ULL; }
std::intptr_t rt_intptr(std::intptr_t v) { return v - 0x100000000LL; }
my_u64 rt_my_u64(my_u64 v) { return v * 2; }
app::wide_t rt_ns_typedef(app::wide_t v) { return v - 1; }
my_i16 rt_my_i16(my_i16 v) { return v; }
std::uint16_t rt_u16(std::uint16_t v) { return v; }
std::int8_t rt_i8(std::int8_t v) { return v; }

// `const std::uint64_t *` is a `PointerType`: no `desugaredQualType` there either, so the
// pointee width (stride 8, not 4) depends on the same typedef resolution.
std::uint64_t rt_index(const std::uint64_t* p, int i) { return p[i]; }
std::ptrdiff_t rt_distance(const std::uint64_t* a, const std::uint64_t* b) { return b - a; }
"#,
    );
    let main_src = dir.write(
        "typedef_main.cpp",
        r#"
#include <cstddef>
#include <cstdint>
#include <cstdio>

typedef unsigned long long my_u64;
using my_i16 = short;
namespace app { typedef std::int64_t wide_t; }

std::uint64_t rt_u64_max();
std::int64_t rt_i64_min();
std::size_t rt_size(std::size_t n);
std::uintptr_t rt_uintptr(std::uintptr_t v);
std::intptr_t rt_intptr(std::intptr_t v);
my_u64 rt_my_u64(my_u64 v);
app::wide_t rt_ns_typedef(app::wide_t v);
my_i16 rt_my_i16(my_i16 v);
std::uint16_t rt_u16(std::uint16_t v);
std::int8_t rt_i8(std::int8_t v);
std::uint64_t rt_index(const std::uint64_t* p, int i);
std::ptrdiff_t rt_distance(const std::uint64_t* a, const std::uint64_t* b);

int main() {
    const std::uint64_t arr[3] = { 0x1111111111111111ULL, 0x2222222222222222ULL, 0x3333333333333333ULL };
    if (rt_u64_max() != UINT64_MAX) { std::printf("u64 max = %llx\n", (unsigned long long)rt_u64_max()); return 1; }
    if (rt_i64_min() != INT64_MIN) return 2;
    if (rt_size(5) != 0x100000005ULL) return 3;
    if (rt_uintptr(1) != 0x8000000000000001ULL) return 4;
    if (rt_intptr(0) != -0x100000000LL) return 5;
    if (rt_my_u64(0x8000000000000001ULL) != 2) return 6;
    if (rt_my_u64(0x4000000000000000ULL) != 0x8000000000000000ULL) return 7;
    if (rt_ns_typedef(-0x7fffffffffffLL) != -0x800000000000LL) return 8;
    if (rt_my_i16(-3) != -3) return 9;
    if (rt_u16(0xBEEF) != 0xBEEF) return 10;
    if (rt_i8(-5) != -5) return 11;
    if (rt_index(arr, 2) != 0x3333333333333333ULL) return 12;
    if (rt_distance(arr, arr + 2) != 2) return 13;
    return 0;
}
"#,
    );
    let (objs, _) = compile_batch(&dir, &[bridge_src]).expect("compile typedef_ret.cpp");
    link_with_gxx_o2_and_run(&dir, "typedef_ret", &main_src, &objs);
}

// ---------------------------------------------------------------------------------------------
// Bug 3: anonymous-namespace definitions are `STB_LOCAL` and never deduplicated across TUs
// ---------------------------------------------------------------------------------------------

#[test]
fn redteam_03_anonymous_namespace_symbols_are_local_and_not_deduplicated_across_tus() {
    let dir = TempDir::new("anon_ns");
    let make_tu = |entry: &str, add: i32, mul: i32, bias: i32, extra: &str| {
        format!(
            r#"
namespace {{
int helper(int x) {{ return x + {add}; }}
inline int scaled(int x) {{ return x * {mul}; }}
struct Box {{
    int v;
    int get() const {{ return v + {bias}; }}
}};
template <typename T>
T fold(T v) {{ return v + v{extra}; }}
}} // namespace

int {entry}() {{
    Box b{{1}};
    return helper(1) + scaled(2) + b.get() + fold<int>(4);
}}
"#
        )
    };
    // Same names and same mangled symbols in both TUs, deliberately different bodies.
    let tu_a = dir.write("anon_a.cpp", &make_tu("anon_tu_a", 1, 2, 5, ""));
    let tu_b = dir.write("anon_b.cpp", &make_tu("anon_tu_b", 100, 3, 50, " + v"));
    let main_src = dir.write(
        "anon_main.cpp",
        r#"
int anon_tu_a();
int anon_tu_b();
int main() {
    if (anon_tu_a() != 2 + 4 + 6 + 8) return 1;      // 20
    if (anon_tu_b() != 101 + 6 + 51 + 12) return 2;  // 170
    return 0;
}
"#,
    );

    let (objs, stats) = compile_batch(&dir, &[tu_a, tu_b]).expect("compile anonymous-namespace TUs");
    assert_eq!(
        stats.deduplicated_weak_instances_skipped, 0,
        "anonymous-namespace definitions must never be deduplicated across TUs: {stats:?}"
    );
    assert_eq!(
        stats.total_weak_instances_seen, 0,
        "nothing in these TUs has vague linkage: {stats:?}"
    );

    for obj in &objs {
        let anon: Vec<ElfSym> = elf_symbols(obj)
            .into_iter()
            .filter(|s| s.name.contains("_GLOBAL__N_1") && s.shndx != SHN_UNDEF)
            .collect();
        assert_eq!(
            anon.len(),
            4,
            "`{}` must define helper, scaled, Box::get and fold<int> itself: {anon:?}",
            obj.display()
        );
        for sym in &anon {
            assert_eq!(
                sym.bind, STB_LOCAL,
                "`{}` in `{}` must be STB_LOCAL",
                sym.name,
                obj.display()
            );
        }
    }
    link_with_gxx_o2_and_run(&dir, "anon_ns", &main_src, &objs);
}

// ---------------------------------------------------------------------------------------------
// Bug 4: string literal bytes (UTF-8 octal escapes, embedded NULs, non-UTF-8 bytes)
// ---------------------------------------------------------------------------------------------

#[test]
fn redteam_04_string_literals_keep_exact_bytes_for_utf8_embedded_nul_and_binary() {
    let dir = TempDir::new("strings");
    let bridge_src = dir.write(
        "strings.cpp",
        r#"
extern "C" int gxx_check_bytes(const char* p, int which);

const char* rt_lambda() { return "λ"; }
const char* rt_crab() { return "🦀"; }
const char* rt_mixed() { return "aλb🦀c\n"; }

int rt_embedded_nul() { return gxx_check_bytes("ab\0cd", 0); }
int rt_embedded_nul_array() {
    const char buf[] = "ab\0cd";
    return gxx_check_bytes(buf, 0);
}
int rt_binary() { return gxx_check_bytes("\xff\xfe\x01", 1); }
int rt_utf8_array() {
    char buf[8] = "λ!";
    return gxx_check_bytes(buf, 2);
}
int rt_long_nul() { return gxx_check_bytes("0123456789\0ABCDEFGHIJ", 3); }
unsigned long rt_sizeof_nul() { return sizeof("ab\0cd"); }
"#,
    );
    let main_src = dir.write(
        "strings_main.cpp",
        r#"
#include <cstring>

const char* rt_lambda();
const char* rt_crab();
const char* rt_mixed();
int rt_embedded_nul();
int rt_embedded_nul_array();
int rt_binary();
int rt_utf8_array();
int rt_long_nul();
unsigned long rt_sizeof_nul();

extern "C" int gxx_check_bytes(const char* p, int which) {
    static const unsigned char nul[6] = { 'a', 'b', 0, 'c', 'd', 0 };
    static const unsigned char bin[4] = { 0xff, 0xfe, 0x01, 0 };
    static const unsigned char arr[8] = { 0xce, 0xbb, '!', 0, 0, 0, 0, 0 };
    static const unsigned char lng[22] = {
        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 0,
        'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 0
    };
    switch (which) {
        case 0: return std::memcmp(p, nul, sizeof nul) == 0;
        case 1: return std::memcmp(p, bin, sizeof bin) == 0;
        case 2: return std::memcmp(p, arr, sizeof arr) == 0;
        case 3: return std::memcmp(p, lng, sizeof lng) == 0;
        default: return 0;
    }
}

int main() {
    static const unsigned char lambda[3] = { 0xce, 0xbb, 0 };
    static const unsigned char crab[5] = { 0xf0, 0x9f, 0xa6, 0x80, 0 };
    static const unsigned char mixed[11] = { 'a', 0xce, 0xbb, 'b', 0xf0, 0x9f, 0xa6, 0x80, 'c', '\n', 0 };
    if (std::memcmp(rt_lambda(), lambda, sizeof lambda) != 0) return 1;
    if (std::memcmp(rt_crab(), crab, sizeof crab) != 0) return 2;
    if (std::memcmp(rt_mixed(), mixed, sizeof mixed) != 0) return 3;
    if (rt_embedded_nul() != 1) return 4;
    if (rt_embedded_nul_array() != 1) return 5;
    if (rt_binary() != 1) return 6;
    if (rt_utf8_array() != 1) return 7;
    if (rt_long_nul() != 1) return 8;
    if (rt_sizeof_nul() != 6) return 9;
    return 0;
}
"#,
    );
    let (objs, _) = compile_batch(&dir, &[bridge_src]).expect("compile strings.cpp");

    // "λ" and "🦀" are valid UTF-8 without NULs: they must sit in `.rodata.str1.1` as their real
    // UTF-8 bytes, not as Latin-1 code points re-encoded to `C3 8E C2 BB`.
    let obj_bytes = fs::read(&objs[0]).unwrap();
    let rodata = extract_elf_section(&obj_bytes, ".rodata.str1.1").expect(".rodata.str1.1");
    let contains = |needle: &[u8]| rodata.windows(needle.len()).any(|w| w == needle);
    assert!(contains(b"\xce\xbb\0"), "λ must be stored as CE BB 00");
    assert!(contains(b"\xf0\x9f\xa6\x80\0"), "🦀 must be stored as F0 9F A6 80 00");
    assert!(
        !contains(b"\xc3\x8e\xc2\xbb"),
        "λ was double-encoded as Latin-1 (C3 8E C2 BB)"
    );
    // A literal with an interior NUL must not be placed in the SHF_MERGE|SHF_STRINGS section at
    // all: the linker may split and re-merge that section at every NUL.
    assert!(
        !contains(b"ab\0cd\0") && !contains(b"0123456789\0ABCDEFGHIJ\0"),
        "embedded-NUL literals must not be emitted into .rodata.str1.1"
    );

    link_with_gxx_o2_and_run(&dir, "strings", &main_src, &objs);

    // Such a literal lives in the stack frame, so handing out its address past the frame is a
    // compile error rather than a dangling pointer.
    let err = expect_compile_error(
        &dir,
        "dangling.cpp",
        r#"const char* rt_dangling() { return "ab\0cd"; }"#,
    );
    assert!(
        err.contains("embedded NUL") && err.contains("rt_dangling"),
        "expected a descriptive error for returning an embedded-NUL literal, got: {err}"
    );
}

// ---------------------------------------------------------------------------------------------
// Bug 5a: `double` / `long double` are rejected instead of being lowered as 32-bit floats
// ---------------------------------------------------------------------------------------------

#[test]
fn redteam_05a_double_and_long_double_are_rejected_instead_of_miscompiled_as_f32() {
    let dir = TempDir::new("double");
    for (name, source) in [
        ("dbl_sig.cpp", "double half(double x) { return x * 0.5; }\n"),
        // `float * double-literal` is double arithmetic.
        ("dbl_arith.cpp", "float scale(float x) { return x * 0.5; }\n"),
        ("dbl_local.cpp", "int trunc_local(int v) { double d = v; return (int)d; }\n"),
        (
            "dbl_call.cpp",
            "double ext_sqrt(double);\nfloat call_ext(float x) { return (float)ext_sqrt(x); }\n",
        ),
        (
            "dbl_typedef.cpp",
            "typedef double real_t;\nreal_t typedef_ret(int v) { return v; }\n",
        ),
        ("dbl_long.cpp", "long double widen(long double x) { return x; }\n"),
        (
            "dbl_deref.cpp",
            "float load_narrow(const double* p) { return (float)*p; }\n",
        ),
    ] {
        let err = expect_compile_error(&dir, name, source);
        assert!(
            err.contains(WIDE_FLOAT_ERR),
            "`{name}`: expected `{WIDE_FLOAT_ERR}`, got: {err}"
        );
    }

    // What does not *compute* with a double still works: `sizeof(double)` is 8 (it used to be 4),
    // a struct with a double field has its real layout, pointers to double have stride 8, and a
    // double literal converted straight to `float` is the exactly rounded constant.
    let bridge_src = dir.write(
        "dbl_ok.cpp",
        r#"
struct HasDouble { int tag; double payload; int tail; };
unsigned long rt_sizeof_double() { return sizeof(double); }
unsigned long rt_sizeof_long_double() { return sizeof(long double); }
unsigned long rt_sizeof_struct() { return sizeof(HasDouble); }
int rt_read_tail(const HasDouble* h) { return h->tail; }
const double* rt_advance(const double* p) { return p + 3; }
float rt_literals() { float a = 1.5; float b = -0.25; return a + b; }
"#,
    );
    let main_src = dir.write(
        "dbl_main.cpp",
        r#"
struct HasDouble { int tag; double payload; int tail; };
unsigned long rt_sizeof_double();
unsigned long rt_sizeof_long_double();
unsigned long rt_sizeof_struct();
int rt_read_tail(const HasDouble* h);
const double* rt_advance(const double* p);
float rt_literals();

int main() {
    HasDouble h = { 1, 2.5, 77 };
    double arr[4] = { 0.0, 1.0, 2.0, 3.0 };
    if (rt_sizeof_double() != sizeof(double)) return 1;
    if (rt_sizeof_long_double() != sizeof(long double)) return 2;
    if (rt_sizeof_struct() != sizeof(HasDouble)) return 3;
    if (rt_read_tail(&h) != 77) return 4;
    if (rt_advance(arr) != arr + 3) return 5;
    if (rt_literals() != 1.25f) return 6;
    return 0;
}
"#,
    );
    let (objs, _) = compile_batch(&dir, &[bridge_src]).expect("double-free code must compile");
    link_with_gxx_o2_and_run(&dir, "dbl_ok", &main_src, &objs);
}

// ---------------------------------------------------------------------------------------------
// Bug 5b: 16-bit loads and stores touch exactly two bytes
// ---------------------------------------------------------------------------------------------

#[test]
fn redteam_05b_uint16_loads_and_stores_touch_exactly_two_bytes() {
    let dir = TempDir::new("u16");
    let bridge_src = dir.write(
        "u16.cpp",
        r#"
#include <cstdint>

struct S16 { std::uint16_t a; std::uint16_t b; std::uint16_t c; };

void rt_store_one(std::uint16_t* a) { a[1] = 0xBEEF; }
std::uint32_t rt_load_u16(const std::uint16_t* a) { return a[1]; }
std::int32_t rt_load_i16(const std::int16_t* a) { return a[0]; }
void rt_fill(std::uint16_t* a, int n) {
    for (int i = 0; i < n; ++i) { a[i] = static_cast<std::uint16_t>(0x1000 + i); }
}
void rt_struct(S16* s) { s->b = 7; ++s->a; s->c--; }
std::uint16_t rt_wrap_inc(std::uint16_t v) { v += 1; return v; }
std::int16_t rt_wrap_signed(std::int16_t v) { ++v; return v; }
std::int32_t rt_local_array() {
    std::uint16_t arr[4] = { 1, 2, 3, 4 };
    arr[0] = 0xFFFF;
    arr[2] = 0x1234;
    arr[1] += 0xFFFF; // wraps: 2 + 65535 = 65537 -> 1
    return arr[0] + arr[1] + arr[2] + arr[3];
}
std::int32_t rt_short_sum(const short* p, int n) {
    std::int32_t acc = 0;
    for (int i = 0; i < n; ++i) { acc += p[i]; }
    return acc;
}
"#,
    );
    let main_src = dir.write(
        "u16_main.cpp",
        r#"
#include <cstdint>

struct S16 { std::uint16_t a; std::uint16_t b; std::uint16_t c; };

void rt_store_one(std::uint16_t* a);
std::uint32_t rt_load_u16(const std::uint16_t* a);
std::int32_t rt_load_i16(const std::int16_t* a);
void rt_fill(std::uint16_t* a, int n);
void rt_struct(S16* s);
std::uint16_t rt_wrap_inc(std::uint16_t v);
std::int16_t rt_wrap_signed(std::int16_t v);
std::int32_t rt_local_array();
std::int32_t rt_short_sum(const short* p, int n);

int main() {
    std::uint16_t arr[4] = { 0x1111, 0x2222, 0x3333, 0x4444 };
    rt_store_one(arr);
    // A 4-byte store at arr[1] would have turned arr[2] into 0x0000.
    if (arr[0] != 0x1111 || arr[1] != 0xBEEF || arr[2] != 0x3333 || arr[3] != 0x4444) return 1;

    const std::uint16_t src[4] = { 0x1111, 0x2222, 0x3333, 0x4444 };
    // A 4-byte load at src[1] would have returned 0x33332222.
    if (rt_load_u16(src) != 0x2222) return 2;

    const std::int16_t neg[2] = { -2, 0x7FFF };
    if (rt_load_i16(neg) != -2) return 3;

    std::uint16_t guarded[6] = { 0xAAAA, 0xAAAA, 0xAAAA, 0xAAAA, 0xAAAA, 0xAAAA };
    rt_fill(guarded + 1, 4);
    if (guarded[0] != 0xAAAA || guarded[5] != 0xAAAA) return 4;
    for (int i = 0; i < 4; ++i) {
        if (guarded[1 + i] != 0x1000 + i) return 5;
    }

    S16 s = { 0xFFFF, 0x5555, 0 };
    rt_struct(&s);
    if (s.a != 0 || s.b != 7 || s.c != 0xFFFF) return 6;

    if (rt_wrap_inc(0xFFFF) != 0) return 7;
    if (rt_wrap_signed(0x7FFF) != -32768) return 8;
    if (rt_local_array() != 0xFFFF + 1 + 0x1234 + 4) return 9;

    const short shorts[3] = { -1, -32768, 5 };
    if (rt_short_sum(shorts, 3) != -32764) return 10;
    return 0;
}
"#,
    );
    let (objs, _) = compile_batch(&dir, &[bridge_src]).expect("compile u16.cpp");
    link_with_gxx_o2_and_run(&dir, "u16", &main_src, &objs);
}

// ---------------------------------------------------------------------------------------------
// Bug 6: C++ lvalue `++x`, `--x`, `a = b`, `a += k` read through `LValueToRValue`
// ---------------------------------------------------------------------------------------------

#[test]
fn redteam_06_cpp_lvalue_increment_and_assignment_results_can_be_read() {
    let dir = TempDir::new("lvalue_ops");
    let bridge_src = dir.write(
        "lvalue_ops.cpp",
        r#"
int rt_pre_inc(int x) { return ++x; }
int rt_pre_dec(int x) { return --x; }
int rt_deref_pre_inc(int* p) { return *(++p); }
int rt_compound(int a) { return (a += 2); }
int rt_assign(int a, int b) { int r = (a = b); return r + a; }
int rt_nested_inc(int x) { ++(++x); return x; }
int rt_chained_compound(int a) { (a += 2) *= 3; return a; }
int rt_assign_then_inc(int a) { ++(a = 40); return a; }
int rt_bound_reference(int x) { int& r = ++x; r += 10; return x; }
int rt_loop_condition(int n) { int c = 0; while (--n) { ++c; } return c; }
int rt_index(const int* arr, int i) { int v = arr[++i]; return v + i; }
long rt_wide(long v) { return (v -= 5) * 2; }
int rt_through_memory(int* p) { int a = ++*p; int b = (*p += 3); return a + b; }
"#,
    );
    let main_src = dir.write(
        "lvalue_main.cpp",
        r#"
int rt_pre_inc(int x);
int rt_pre_dec(int x);
int rt_deref_pre_inc(int* p);
int rt_compound(int a);
int rt_assign(int a, int b);
int rt_nested_inc(int x);
int rt_chained_compound(int a);
int rt_assign_then_inc(int a);
int rt_bound_reference(int x);
int rt_loop_condition(int n);
int rt_index(const int* arr, int i);
long rt_wide(long v);
int rt_through_memory(int* p);

int main() {
    int arr[3] = { 10, 20, 30 };
    if (rt_pre_inc(4) != 5) return 1;
    if (rt_pre_dec(4) != 3) return 2;
    if (rt_deref_pre_inc(arr) != 20) return 3;
    if (rt_compound(5) != 7) return 4;
    if (rt_assign(1, 9) != 18) return 5;
    if (rt_nested_inc(1) != 3) return 6;
    if (rt_chained_compound(1) != 9) return 7;
    if (rt_assign_then_inc(0) != 41) return 8;
    if (rt_bound_reference(1) != 12) return 9;
    if (rt_loop_condition(5) != 4) return 10;
    if (rt_index(arr, 1) != 30 + 2) return 11;
    if (rt_wide(105) != 200) return 12;
    int cell = 1;
    // ++*p -> 2, then (*p += 3) -> 5.
    if (rt_through_memory(&cell) != 7 || cell != 5) return 13;
    return 0;
}
"#,
    );
    let (objs, _) = compile_batch(&dir, &[bridge_src])
        .expect("value-producing ++x / --x / a = b / a += k must lower without an address");
    link_with_gxx_o2_and_run(&dir, "lvalue_ops", &main_src, &objs);
}

// ---------------------------------------------------------------------------------------------
// Bug 7: unsigned constant evaluation and canonical 32-bit constants
// ---------------------------------------------------------------------------------------------

#[test]
fn redteam_07_unsigned_constexpr_and_canonical_i32_constant_folding() {
    let dir = TempDir::new("constexpr");
    let bridge_src = dir.write(
        "constexpr_unsigned.cpp",
        r#"
#include <cstdint>

const std::uint64_t K = 0xF000000000000000ULL;
const std::uint64_t K_SHR = K >> 60;   // 15 (an arithmetic shift gives 0xFFFFFFFFFFFFFFFF)
const std::uint64_t K_DIV = K / 3;     // 0x5000000000000000 (signed: negative)
const std::uint64_t K_REM = K % 7;
const bool K_GT = K > 1;               // true (signed: false)
const bool K_LE = K <= 1;              // false
const std::uint32_t U32 = 0U - 2U;     // 4294967294
const std::uint32_t U32_SHR = U32 >> 1;
const std::uint32_t U32_DIV = U32 / 2;
const std::uint64_t U32_WIDE = U32;    // zero-extended, not sign-extended
const std::int32_t S32 = -16;
const std::int32_t S32_SHR = S32 >> 2; // -4: signed shifts stay arithmetic
const std::int32_t S32_DIV = S32 / 3;  // -5

std::uint64_t rt_k_shr() { return K_SHR; }
std::uint64_t rt_k_div() { return K_DIV; }
std::uint64_t rt_k_rem() { return K_REM; }
int rt_k_gt() { return K_GT ? 1 : 0; }
int rt_k_le() { return K_LE ? 1 : 0; }
std::uint32_t rt_u32() { return U32; }
std::uint32_t rt_u32_shr() { return U32_SHR; }
std::uint32_t rt_u32_div() { return U32_DIV; }
std::uint64_t rt_u32_wide() { return U32_WIDE; }
std::int32_t rt_s32_shr() { return S32_SHR; }
std::int32_t rt_s32_div() { return S32_DIV; }

// Folded by the MIR optimizer: both operands must be in the same canonical 32-bit form.
int rt_fold_ugt() { return (0U - 2U) > 0xFFFFFFFFU; }
int rt_fold_ult() { return (0U - 2U) < 0xFFFFFFFFU; }
int rt_fold_slt() { return (std::int32_t)0xFFFFFFFFU < 0; }
int rt_fold_ueq() { return (0U - 1U) == 0xFFFFFFFFU; }
std::uint64_t rt_fold_widen() { return (std::uint64_t)0xFFFFFFFFU + 1; }
"#,
    );
    let main_src = dir.write(
        "constexpr_main.cpp",
        r#"
#include <cstdint>

std::uint64_t rt_k_shr();
std::uint64_t rt_k_div();
std::uint64_t rt_k_rem();
int rt_k_gt();
int rt_k_le();
std::uint32_t rt_u32();
std::uint32_t rt_u32_shr();
std::uint32_t rt_u32_div();
std::uint64_t rt_u32_wide();
std::int32_t rt_s32_shr();
std::int32_t rt_s32_div();
int rt_fold_ugt();
int rt_fold_ult();
int rt_fold_slt();
int rt_fold_ueq();
std::uint64_t rt_fold_widen();

int main() {
    const std::uint64_t k = 0xF000000000000000ULL;
    if (rt_k_shr() != 15) return 1;
    if (rt_k_div() != k / 3) return 2;
    if (rt_k_rem() != k % 7) return 3;
    if (rt_k_gt() != 1) return 4;
    if (rt_k_le() != 0) return 5;
    if (rt_u32() != 4294967294U) return 6;
    if (rt_u32_shr() != 0x7FFFFFFFU) return 7;
    if (rt_u32_div() != 0x7FFFFFFFU) return 8;
    if (rt_u32_wide() != 4294967294ULL) return 9;
    if (rt_s32_shr() != -4) return 10;
    if (rt_s32_div() != -5) return 11;
    if (rt_fold_ugt() != 0) return 12;
    if (rt_fold_ult() != 1) return 13;
    if (rt_fold_slt() != 1) return 14;
    if (rt_fold_ueq() != 1) return 15;
    if (rt_fold_widen() != 0x100000000ULL) return 16;
    return 0;
}
"#,
    );
    let (objs, _) = compile_batch(&dir, &[bridge_src]).expect("compile constexpr_unsigned.cpp");
    link_with_gxx_o2_and_run(&dir, "constexpr_unsigned", &main_src, &objs);
}

// ---------------------------------------------------------------------------------------------
// Bug 8: `-c` objects stay self-contained; whole-program dedup is keyed on the AST body too
// ---------------------------------------------------------------------------------------------

#[test]
fn redteam_08_weak_definitions_survive_dash_c_and_odr_divergent_bodies_are_not_collapsed() {
    let dir = TempDir::new("weak_dedup");
    dir.write(
        "shared.hpp",
        r#"#pragma once
inline int shared_inline(int x) { return x * 7 + 1; }
template <int N>
int add_n(int v) { return v + N; }
"#,
    );
    let tu_a = dir.write(
        "weak_a.cpp",
        "#include \"shared.hpp\"\nint weak_tu_a(int v) { return shared_inline(v) + add_n<3>(v); }\n",
    );
    let tu_b = dir.write(
        "weak_b.cpp",
        "#include \"shared.hpp\"\nint weak_tu_b(int v) { return shared_inline(v) - add_n<3>(v); }\n",
    );
    const SHARED_INLINE: &str = "_Z13shared_inlinei";
    const ADD_3: &str = "_Z5add_nILi3EEii";

    // 1. `-c a.cpp b.cpp`: two relocatable objects, each usable on its own.
    let out = Command::new(bridge_bin())
        .current_dir(dir.path())
        .args(["-std=c++20", "-c"])
        .arg(&tu_a)
        .arg(&tu_b)
        .output()
        .expect("run gpucc-clang-bridge -c");
    assert_success("gpucc-clang-bridge -c weak_a.cpp weak_b.cpp", &out);
    let obj_a = dir.path().join("weak_a.o");
    let obj_b = dir.path().join("weak_b.o");
    for obj in [&obj_a, &obj_b] {
        for sym in [SHARED_INLINE, ADD_3] {
            assert_eq!(
                defined_binding(obj, sym),
                Some(STB_WEAK),
                "`{}` must carry its own STB_WEAK definition of `{sym}` under -c; symbols: {:?}",
                obj.display(),
                elf_symbols(obj)
            );
        }
    }
    // Each object links and runs *without* the other one.
    let main_a = dir.write(
        "weak_main_a.cpp",
        "int weak_tu_a(int v);\nint main() { return weak_tu_a(2) == (2 * 7 + 1) + (2 + 3) ? 0 : 1; }\n",
    );
    let main_b = dir.write(
        "weak_main_b.cpp",
        "int weak_tu_b(int v);\nint main() { return weak_tu_b(2) == (2 * 7 + 1) - (2 + 3) ? 0 : 1; }\n",
    );
    link_with_gxx_o2_and_run(&dir, "weak_only_a", &main_a, std::slice::from_ref(&obj_a));
    link_with_gxx_o2_and_run(&dir, "weak_only_b", &main_b, std::slice::from_ref(&obj_b));

    // 2. Whole-program mode: identical bodies are still compiled once...
    let (objs, stats) =
        compile_batch(&dir, &[tu_a.clone(), tu_b.clone()]).expect("whole-program batch");
    assert!(
        stats.deduplicated_symbols.iter().any(|s| s == SHARED_INLINE)
            && stats.deduplicated_symbols.iter().any(|s| s == ADD_3),
        "identical inline/template bodies must still deduplicate in whole-program mode: {stats:?}"
    );
    assert_eq!(defined_binding(&objs[0], SHARED_INLINE), Some(STB_WEAK));
    assert_eq!(defined_binding(&objs[1], SHARED_INLINE), None);
    let main_both = dir.write(
        "weak_main_both.cpp",
        "int weak_tu_a(int v);\nint weak_tu_b(int v);\nint main() { return weak_tu_a(2) + weak_tu_b(2) == 30 ? 0 : 1; }\n",
    );
    link_with_gxx_o2_and_run(&dir, "weak_both", &main_both, &objs);

    // 3. ...but two *different* bodies behind one mangled name (an ODR violation, or the same
    //    header seen under different macros) are not blindly collapsed into the first one.
    let odr_a = dir.write(
        "odr_a.cpp",
        "inline int odr_fn(int x) { return x + 1; }\nint odr_tu_a(int v) { return odr_fn(v); }\n",
    );
    let odr_b = dir.write(
        "odr_b.cpp",
        "inline int odr_fn(int x) { return x + 2; }\nint odr_tu_b(int v) { return odr_fn(v); }\n",
    );
    let (odr_objs, odr_stats) = compile_batch(&dir, &[odr_a, odr_b]).expect("ODR batch");
    assert_eq!(
        odr_stats.deduplicated_weak_instances_skipped, 0,
        "bodies with different AST fingerprints must not be deduplicated: {odr_stats:?}"
    );
    for obj in &odr_objs {
        assert_eq!(
            defined_binding(obj, "_Z6odr_fni"),
            Some(STB_WEAK),
            "`{}` must keep its own divergent `odr_fn` body",
            obj.display()
        );
    }
    assert_eq!(defined_binding(&odr_objs[0], "_Z8odr_tu_ai"), Some(STB_GLOBAL));
}

// ---------------------------------------------------------------------------------------------
// Bug 9: `.c` inputs are parsed as C11 even when the driver is invoked as a C++ compiler
// ---------------------------------------------------------------------------------------------

#[test]
fn redteam_09_c_sources_compile_as_gnu11_under_cxx_driver_names() {
    let dir = TempDir::new("c_under_cxx");
    // Valid C, invalid C++: implicit `void*` conversion and `class` / `new` as identifiers.
    let probe = dir.write(
        "probe.c",
        r#"
static int pick(void* opaque) { int* class = opaque; return *class; }
int main(void) { int new = 42; return pick(&new) == 42 ? 0 : 1; }
"#,
    );

    // The frontend arguments themselves: a C++ `-std=` must never be paired with `-x c`.
    let cxx_std_cfg = ClangAstConfig {
        std_flag: Some("-std=c++20".to_string()),
        ..ClangAstConfig::default()
    };
    let args = build_clang_ast_args(&probe, SourceDialect::C11, &cxx_std_cfg).unwrap();
    assert!(
        args.iter().any(|a| a == "-std=gnu11") && !args.iter().any(|a| a.contains("c++")),
        "C11 input with an inherited C++ standard must fall back to -std=gnu11: {args:?}"
    );
    let c_std_cfg = ClangAstConfig {
        std_flag: Some("-std=c99".to_string()),
        ..ClangAstConfig::default()
    };
    let args = build_clang_ast_args(&probe, SourceDialect::C11, &c_std_cfg).unwrap();
    assert!(
        args.iter().any(|a| a == "-std=c99"),
        "an explicit C standard must be honoured for C input: {args:?}"
    );
    let args = build_clang_ast_args(&probe, SourceDialect::Cpp20, &c_std_cfg).unwrap();
    assert!(
        args.iter().any(|a| a == "-std=c++20") && !args.iter().any(|a| a == "-std=c99"),
        "C++ input with a C standard must fall back to -std=c++20: {args:?}"
    );

    if !host_link_toolchain_works("redteam_09_c_sources_compile_as_gnu11_under_cxx_driver_names") {
        return;
    }

    // The driver, under every name the Nix wrapper installs it as.
    let bin_dir = dir.path().join("bin");
    fs::create_dir_all(&bin_dir).unwrap();
    for driver_name in ["gpucc-clang-bridge", "gpucc-ng-c++", "g++", "c++", "clang++"] {
        let driver = bin_dir.join(driver_name);
        std::os::unix::fs::symlink(bridge_bin(), &driver).expect("symlink driver name");

        let exe = dir.path().join(format!("probe_via_{}", driver_name.replace('+', "x")));
        let out = Command::new(&driver)
            .arg(&probe)
            .arg("-o")
            .arg(&exe)
            .output()
            .expect("run driver on probe.c");
        assert_success(&format!("`{driver_name} probe.c`"), &out);
        let run = Command::new(&exe).status().expect("run probe");
        assert!(run.success(), "`{driver_name} probe.c` produced a failing binary");
    }

    // An explicit C++ standard on a mixed C / C++ command line applies to the C++ input only.
    let mixed_cpp = dir.write(
        "mixed_main.cpp",
        r#"
extern "C" int c_side_value(void);
template <int N> constexpr int plus(int v) { return v + N; }
int main() { return plus<2>(c_side_value()) == 42 ? 0 : 1; }
"#,
    );
    let mixed_c = dir.write(
        "mixed_side.c",
        "int c_side_value(void) { int class = 40; return class; }\n",
    );
    let mixed_exe = dir.path().join("mixed_exe");
    let out = Command::new(bin_dir.join("gpucc-ng-c++"))
        .arg("-std=c++20")
        .arg(&mixed_cpp)
        .arg(&mixed_c)
        .arg("-o")
        .arg(&mixed_exe)
        .output()
        .expect("run mixed C/C++ build");
    assert_success("`gpucc-ng-c++ -std=c++20 mixed_main.cpp mixed_side.c`", &out);
    assert!(Command::new(&mixed_exe).status().unwrap().success());

    // `-x c` forces C even for a C++-looking file name.
    let forced = dir.write(
        "forced_c.cpp",
        "int forced_c_value(void) { int class = 7; return class; }\n",
    );
    let forced_obj = dir.path().join("forced_c.o");
    let out = Command::new(bin_dir.join("gpucc-ng-c++"))
        .args(["-x", "c", "-c"])
        .arg(&forced)
        .arg("-o")
        .arg(&forced_obj)
        .output()
        .expect("run -x c build");
    assert_success("`gpucc-ng-c++ -x c -c forced_c.cpp`", &out);
    assert_eq!(
        defined_binding(&forced_obj, "forced_c_value"),
        Some(STB_GLOBAL),
        "`-x c` must produce an unmangled C symbol"
    );
}

// ---------------------------------------------------------------------------------------------
// Bug 10: `-MD` / `-MMD` depfiles list the real header dependencies
// ---------------------------------------------------------------------------------------------

/// Prerequisites of a Makefile rule, with line continuations joined.
fn depfile_prerequisites(depfile: &Path) -> (String, Vec<String>) {
    let text = fs::read_to_string(depfile).expect("read depfile");
    let joined = text.replace("\\\n", " ");
    let rule = joined.lines().next().unwrap_or("").to_string();
    let (target, deps) = rule.split_once(':').expect("depfile rule has a target");
    (
        target.trim().to_string(),
        deps.split_whitespace().map(ToString::to_string).collect(),
    )
}

#[test]
fn redteam_10_depfiles_list_real_header_dependencies_and_mmd_excludes_system_headers() {
    let dir = TempDir::new("depfile");
    dir.write(
        "inc/dep_outer.h",
        "#pragma once\n#include \"dep_inner.h\"\n#define DEP_OUTER (DEP_INNER + 1)\n",
    );
    dir.write("inc/dep_inner.h", "#pragma once\n#define DEP_INNER 41\n");
    let src = dir.write(
        "dep_main.cpp",
        "#include <cstdint>\n#include \"dep_outer.h\"\nstd::int32_t dep_value() { return DEP_OUTER; }\n",
    );
    let inc_flag = format!("-I{}", dir.path().join("inc").display());
    let obj = dir.path().join("dep_main.o");

    let run = |mode: &str, depfile: &Path, extra: &[&str]| {
        let out = Command::new(bridge_bin())
            .args(["-std=c++20", &inc_flag, mode, "-MF"])
            .arg(depfile)
            .args(extra)
            .arg("-c")
            .arg(&src)
            .arg("-o")
            .arg(&obj)
            .output()
            .expect("run bridge with depfile flags");
        assert_success(&format!("gpucc-clang-bridge {mode}"), &out);
    };
    let has = |deps: &[String], suffix: &str| deps.iter().any(|d| d.ends_with(suffix));

    // -MMD: the user headers (including the transitively included one), no system headers.
    let mmd = dir.path().join("mmd.d");
    run("-MMD", &mmd, &[]);
    let (target, deps) = depfile_prerequisites(&mmd);
    assert_eq!(target, obj.to_string_lossy(), "depfile target must be the object");
    assert_eq!(
        deps.first().map(String::as_str),
        Some(src.to_string_lossy().as_ref()),
        "the primary source comes first: {deps:?}"
    );
    assert!(
        has(&deps, "inc/dep_outer.h") && has(&deps, "inc/dep_inner.h"),
        "-MMD must list the real user header dependencies: {deps:?}"
    );
    assert!(
        !deps.iter().any(|d| d.contains("cstdint") || d.contains("stdint")),
        "-MMD must leave out system headers: {deps:?}"
    );

    // -MD: everything, system headers included.
    let md = dir.path().join("md.d");
    run("-MD", &md, &[]);
    let (_, deps) = depfile_prerequisites(&md);
    assert!(
        has(&deps, "inc/dep_outer.h") && has(&deps, "inc/dep_inner.h"),
        "-MD must list the user headers: {deps:?}"
    );
    assert!(
        deps.iter().any(|d| d.ends_with("/cstdint")),
        "-MD must also list system headers such as <cstdint>: {deps:?}"
    );

    // -MP adds a phony target per header, so deleting a header does not break the build.
    let mp = dir.path().join("mp.d");
    run("-MMD", &mp, &["-MP"]);
    let mp_text = fs::read_to_string(&mp).unwrap();
    assert!(
        mp_text
            .lines()
            .any(|l| l.ends_with("inc/dep_inner.h:") && !l.contains(' ')),
        "-MP must emit a phony rule for dep_inner.h:\n{mp_text}"
    );

    // The object is still produced alongside the depfile.
    assert_eq!(defined_binding(&obj, "_Z9dep_valuev"), Some(STB_GLOBAL));

    // C input: same behaviour through the C frontend.
    let c_src = dir.write(
        "dep_c.c",
        "#include <stddef.h>\n#include \"dep_outer.h\"\nsize_t dep_c_value(void) { return DEP_OUTER; }\n",
    );
    let c_dep = dir.path().join("dep_c.d");
    let out = Command::new(bridge_bin())
        .args([&inc_flag, "-MMD", "-MF"])
        .arg(&c_dep)
        .arg("-c")
        .arg(&c_src)
        .arg("-o")
        .arg(dir.path().join("dep_c.o"))
        .output()
        .expect("run bridge on C input with -MMD");
    assert_success("gpucc-clang-bridge -MMD dep_c.c", &out);
    let (_, deps) = depfile_prerequisites(&c_dep);
    assert!(
        has(&deps, "inc/dep_outer.h") && has(&deps, "inc/dep_inner.h"),
        "-MMD on C input must list the user headers: {deps:?}"
    );
    assert!(
        !deps.iter().any(|d| d.ends_with("stddef.h")),
        "-MMD on C input must leave out <stddef.h>: {deps:?}"
    );
}
