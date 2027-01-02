// SPDX-License-Identifier: MIT OR Apache-2.0
//! Rung 1 & 2 Wave 2 `gpucc-ir` Differential & ELF64 Verification Suite:
//! 1. `__builtin_assume_aligned(ptr, align[, misalign])` & `__builtin_assume(cond)` (C & C++).
//! 2. Abstract array type-ids `sizeof(char[(c) ? 1 : -1])`, `sizeof(int[ENUM_CONST])`,
//!    `_Alignof(Type[N])`, multi-dim / pointer-array declarators, and `< 0` compile-error static assertions.
//! 3. C99 §6.7.5.3p7 array-parameter qualifiers (`T a[__restrict]`, `T a[const]`, `T a[static N]`, `T a[*]`).
//! 4. `__attribute__((alias("target")))`, `weak` aliases, `visibility("hidden")`, `extern __typeof(fn)`
//!    aliases (`numactl` `make_internal_alias`), `.symver` / `__attribute__((symver("...")))` transitive
//!    symbol versioning, and undefined-target diagnostic rejection.
//! 5. `__builtin_aarch64_crc32{b,h,w,x,cb,ch,cw,cx}` bit-exactness + GNU `extern inline __attribute__((__gnu_inline__))`
//!    pruning vs local emission.
//! 6. `__attribute__((constructor[(prio)]))` & `__attribute__((destructor[(prio)]))` (`.init_array[.<prio>]` /
//!    `.fini_array[.<prio>]` in C & C++), `__attribute__((packed))` `enum` (`1`/`2`/`4`/`8`-byte signed/unsigned
//!    fit, e.g. `ucx` `ucs_status_t`), and unaligned `packed` `struct` scalar accesses on AArch64 & x86-64.
//! 7. C++ file-scope / namespace-scope global variable definitions & adjacent string literal concatenation.

mod common;

use std::fs;
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

use crate::common::compile_to_target;
use gpucc_algebra::{ParallelCpuBackend, SequentialBackend};
use gpucc_ir::TargetArch;
use gpucc_ir::mir::MirInst;

const SHT_FINI_ARRAY: u32 = 15;
const STB_WEAK: u8 = 2;
const STT_OBJECT: u8 = 1;
const STT_FUNC: u8 = 2;
const STV_DEFAULT: u8 = 0;
const STV_HIDDEN: u8 = 2;

const NIX_X86_64_GCC_FALLBACKS: &[&str] = &[
    "/nix/store/cmkz5gp9m4980iml79w9r7ny0bkgz2yr-x86_64-unknown-linux-gnu-gcc-wrapper-16.2.0/bin/x86_64-unknown-linux-gnu-gcc",
];
const NIX_X86_64_GXX_FALLBACKS: &[&str] = &[
    "/nix/store/cmkz5gp9m4980iml79w9r7ny0bkgz2yr-x86_64-unknown-linux-gnu-gcc-wrapper-16.2.0/bin/x86_64-unknown-linux-gnu-g++",
];
const NIX_QEMU_X86_64_FALLBACKS: &[&str] = &[
    "/nix/store/hr97iapfja70q1pfyla353zbg9wli46l-qemu-user-11.1.2/bin/qemu-x86_64",
    "/nix/store/jw0rvjfhssxd0dwhzvvgfpd6arp5p1a0-qemu-for-vm-tests-11.1.2/bin/qemu-x86_64",
    "/nix/store/dnd50y1z3ca27j5h5yzb4hdy2z1ilgl1-qemu-for-vm-tests-11.1.2/bin/qemu-x86_64",
];

#[derive(Clone)]
struct X86Runner {
    cc: PathBuf,
    cxx: Option<PathBuf>,
    qemu: Option<PathBuf>,
}

fn find_exec(env_key: &str, names: &[&str], fallbacks: &[&str]) -> Option<PathBuf> {
    if common::pure_sandbox() {
        return None;
    }
    if let Some(val) = std::env::var_os(env_key) {
        let p = PathBuf::from(val);
        if p.is_file() {
            return Some(p);
        }
    }
    for &n in names {
        if let Some(p) = common::tool_on_path(n) {
            return Some(p);
        }
    }
    for &fb in fallbacks {
        let p = PathBuf::from(fb);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn detect_x86_64_runner() -> Option<X86Runner> {
    if common::pure_sandbox() {
        return None;
    }
    static RUNNER: OnceLock<Option<X86Runner>> = OnceLock::new();
    RUNNER
        .get_or_init(|| {
            if cfg!(target_arch = "x86_64") {
                let cc = common::host_tool("gcc")?;
                let cxx = common::host_tool("g++");
                return Some(X86Runner {
                    cc,
                    cxx,
                    qemu: None,
                });
            }
            let cc = find_exec(
                "GPUCC_X86_64_CC",
                &["x86_64-unknown-linux-gnu-gcc", "x86_64-linux-gnu-gcc"],
                NIX_X86_64_GCC_FALLBACKS,
            )?;
            let cxx = find_exec(
                "GPUCC_X86_64_CXX",
                &["x86_64-unknown-linux-gnu-g++", "x86_64-linux-gnu-g++"],
                NIX_X86_64_GXX_FALLBACKS,
            );
            let qemu = find_exec(
                "GPUCC_QEMU_X86_64",
                &["qemu-x86_64", "qemu-x86_64-static"],
                NIX_QEMU_X86_64_FALLBACKS,
            )?;

            let dir = common::scratch_dir("wave2_x86_probe");
            let probe_c = dir.join("probe.c");
            let probe_exe = dir.join("probe");
            fs::write(&probe_c, "int main(void) { return 0; }\n").ok()?;
            let ok_build = Command::new(&cc)
                .arg("-O2")
                .arg(&probe_c)
                .arg("-o")
                .arg(&probe_exe)
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
            let ok_run = ok_build
                && Command::new(&qemu)
                    .arg(&probe_exe)
                    .output()
                    .map(|o| o.status.success())
                    .unwrap_or(false);
            let _ = fs::remove_dir_all(&dir);
            ok_run.then_some(X86Runner {
                cc,
                cxx,
                qemu: Some(qemu),
            })
        })
        .clone()
}

fn run_checked(cmd: &mut Command, what: &str) -> Output {
    let out = cmd
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn {what}: {e}"));
    assert!(
        out.status.success(),
        "{what} failed ({:?})\n--- stdout ---\n{}\n--- stderr ---\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

fn exec_bin(exe: &Path, qemu: Option<&Path>) -> Output {
    for attempt in 0..200 {
        let res = if let Some(q) = qemu {
            Command::new(q).arg(exe).output()
        } else {
            Command::new(exe).output()
        };
        match res {
            Ok(out) => return out,
            Err(e) if e.raw_os_error() == Some(26) && attempt < 199 => {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            Err(e) => panic!("failed to execute `{}`: {e}", exe.display()),
        }
    }
    unreachable!()
}

/// Read symbol `(name, bind, sym_type, visibility, shndx, value, size)` directly from an ELF64 `.symtab`.
fn read_symtab_visibility(elf_bytes: &[u8], sym_name: &str) -> Option<u8> {
    let shoff = u64::from_le_bytes(elf_bytes[40..48].try_into().unwrap()) as usize;
    let shentsize = u16::from_le_bytes([elf_bytes[58], elf_bytes[59]]) as usize;
    let shnum = u16::from_le_bytes([elf_bytes[60], elf_bytes[61]]) as usize;
    for i in 0..shnum {
        let o = shoff + i * shentsize;
        let sh_type = u32::from_le_bytes(elf_bytes[o + 4..o + 8].try_into().unwrap());
        if sh_type != common::SHT_SYMTAB {
            continue;
        }
        let off = u64::from_le_bytes(elf_bytes[o + 24..o + 32].try_into().unwrap()) as usize;
        let sz = u64::from_le_bytes(elf_bytes[o + 32..o + 40].try_into().unwrap()) as usize;
        let link = u32::from_le_bytes(elf_bytes[o + 40..o + 44].try_into().unwrap()) as usize;
        let ent = {
            let e = u64::from_le_bytes(elf_bytes[o + 56..o + 64].try_into().unwrap()) as usize;
            if e == 0 { 24 } else { e }
        };
        let str_sh = shoff + link * shentsize;
        let str_off =
            u64::from_le_bytes(elf_bytes[str_sh + 24..str_sh + 32].try_into().unwrap()) as usize;
        for k in 0..sz / ent {
            let so = off + k * ent;
            let name_idx = u32::from_le_bytes(elf_bytes[so..so + 4].try_into().unwrap()) as usize;
            let st_other = elf_bytes[so + 5];
            let s_start = str_off + name_idx;
            let s_end = elf_bytes[s_start..]
                .iter()
                .position(|&b| b == 0)
                .map_or(elf_bytes.len(), |n| s_start + n);
            if &elf_bytes[s_start..s_end] == sym_name.as_bytes() {
                return Some(st_other & 0x3);
            }
        }
    }
    None
}

fn differential_c_standalone(name: &str, gp_src_c: &str, gcc_src_c: &str, expected_stdout: &str) {
    assert_eq!(size_of::<MirInst>(), 16, "MirInst must remain 16 bytes");
    let backend = ParallelCpuBackend::with_threads(4);

    let arm_o = compile_to_target(&[("unit.c", gp_src_c)], TargetArch::AArch64, &backend)
        .unwrap_or_else(|e| panic!("{name}: gpucc-ir AArch64 compile failed: {e}"));
    let arm_elf = common::parse_elf64(&arm_o);
    assert_eq!(arm_elf.e_type, common::ET_REL);
    assert_eq!(arm_elf.e_machine, common::EM_AARCH64);

    let x86_o = compile_to_target(&[("unit.c", gp_src_c)], TargetArch::X86_64, &backend)
        .unwrap_or_else(|e| panic!("{name}: gpucc-ir X86_64 compile failed: {e}"));
    let x86_elf = common::parse_elf64(&x86_o);
    assert_eq!(x86_elf.e_type, common::ET_REL);
    assert_eq!(x86_elf.e_machine, common::EM_X86_64);

    let seq_arm =
        compile_to_target(&[("unit.c", gp_src_c)], TargetArch::AArch64, &SequentialBackend)
            .expect("sequential AArch64 compile");
    let seq_x86 =
        compile_to_target(&[("unit.c", gp_src_c)], TargetArch::X86_64, &SequentialBackend)
            .expect("sequential X86_64 compile");
    assert_eq!(arm_o, seq_arm, "{name}: parallel vs sequential AArch64 mismatch");
    assert_eq!(x86_o, seq_x86, "{name}: parallel vs sequential X86_64 mismatch");

    if common::pure_sandbox() {
        common::skip_note(name, "GPUCC_PURE_SANDBOX=1: skipping live gcc -O2 / qemu execution");
        return;
    }

    let dir = common::scratch_dir(&format!("wave2_c_{name}"));
    let src_path = dir.join("unit.c");
    fs::write(&src_path, gcc_src_c).unwrap();

    let run_one = |tag: &str, cc: &Path, qemu: Option<&Path>, gp_bytes: &[u8]| {
        let gp_obj = dir.join(format!("unit.{tag}.gp.o"));
        let gp_exe = dir.join(format!("unit.{tag}.gp"));
        let ref_exe = dir.join(format!("unit.{tag}.ref"));
        fs::write(&gp_obj, gp_bytes).unwrap();

        // GCC's frontend spells no-op assumption as `(void)0` when `__builtin_assume` is Clang-only;
        // provide a GCC compatibility macro ONLY to `gcc -O2` when `__has_builtin(__builtin_assume)` is 0.
        run_checked(
            Command::new(cc)
                .args([
                    "-O2",
                    "-fno-strict-aliasing",
                    "-w",
                    "-D__GPUCC_REF_BUILD__=1",
                ])
                .arg(&src_path)
                .arg("-o")
                .arg(&ref_exe),
            &format!("{name} [{tag}]: gcc -O2 build"),
        );
        run_checked(
            Command::new(cc).arg(&gp_obj).arg("-o").arg(&gp_exe),
            &format!("{name} [{tag}]: link gpucc-ir object"),
        );

        let ref_out = exec_bin(&ref_exe, qemu);
        let gp_out = exec_bin(&gp_exe, qemu);
        assert_eq!(
            ref_out.status.code(),
            Some(0),
            "{name} [{tag}]: gcc -O2 exited {:?}: {}",
            ref_out.status.code(),
            String::from_utf8_lossy(&ref_out.stderr)
        );
        assert_eq!(
            gp_out.status.code(),
            Some(0),
            "{name} [{tag}]: gpucc-ir exited {:?}: {}",
            gp_out.status.code(),
            String::from_utf8_lossy(&gp_out.stderr)
        );
        let ref_s = String::from_utf8_lossy(&ref_out.stdout);
        let gp_s = String::from_utf8_lossy(&gp_out.stdout);
        assert_eq!(ref_s, gp_s, "{name} [{tag}]: stdout differs from gcc -O2");
        assert_eq!(gp_s, expected_stdout, "{name} [{tag}]: unexpected stdout");
    };

    if let Some(arm_cc) = common::native_aarch64_gcc() {
        run_one("aarch64", &arm_cc, None, &arm_o);
    }
    if let Some(x86) = detect_x86_64_runner() {
        run_one("x86_64", &x86.cc, x86.qemu.as_deref(), &x86_o);
    }

    let _ = fs::remove_dir_all(&dir);
}

// ================================================================================================
// 1, 2 & 3. `__builtin_assume[_aligned]`, `sizeof(Type[expr])` & C99 `T param[__restrict/static]`
// ================================================================================================

#[test]
fn wave2_builtins_sizeof_abstract_arrays_and_c99_array_param_qualifiers() {
    let src = r#"
extern int printf(const char *, ...);

static int g_side_effects = 0;

static void *bump_ptr(void *p) {
    g_side_effects += 10;
    return p;
}
static unsigned long bump_align(unsigned long a) {
    g_side_effects += 1;
    return a;
}
static int forbidden_assume_side_effect(void) {
    g_side_effects += 9999;
    return 1;
}

enum Limits {
    LIM_THREE = 3,
    LIM_FIVE  = 5
};

typedef struct {
    int rm_so;
    int rm_eo;
} my_regmatch_t;

/* C99 §6.7.5.3p7 array-parameter qualifiers: prototype (unnamed + named) AND definition! */
int regex_like_exec(
    const char buf[__restrict],
    unsigned long nmatch,
    my_regmatch_t pmatch[__restrict],
    const int weights[const static 4],
    int scratch[volatile restrict]);

int unnamed_proto_check(
    const char [__restrict],
    my_regmatch_t [restrict],
    const int [static const 4],
    int [*]);

int regex_like_exec(
    const char buf[__restrict],
    unsigned long nmatch,
    my_regmatch_t pmatch[__restrict],
    const int weights[const static 4],
    int scratch[volatile restrict])
{
    /* Inside the body, every array parameter decays to a pointer (8 bytes on LP64). */
    int ptr_sizes_ok = (sizeof(buf) == sizeof(void *))
                    && (sizeof(pmatch) == sizeof(void *))
                    && (sizeof(weights) == sizeof(void *))
                    && (sizeof(scratch) == sizeof(void *));
    if (!ptr_sizes_ok || nmatch == 0) return -1;
    pmatch[0].rm_so = (int)buf[0] + weights[0];
    pmatch[0].rm_eo = (int)buf[1] + weights[3];
    scratch[0] = pmatch[0].rm_so + pmatch[0].rm_eo;
    return scratch[0];
}

int main(void) {
    /* zstd DEBUG_STATIC_ASSERT(c) pattern: `(void)sizeof(char[(c) ? 1 : -1])` */
    (void)sizeof(char[(1) ? 1 : -1]);
    (void)sizeof(char[(LIM_FIVE > LIM_THREE) ? 1 : -1]);
    (void)sizeof(char[(sizeof(long) == 8) ? 7 : -1]);

    int sz_1d = (int)sizeof(int[LIM_FIVE]);
    int sz_2d = (int)sizeof(short[LIM_THREE][LIM_FIVE + 1]);
    int sz_parr = (int)sizeof(const char *[LIM_THREE + (1 ? 1 : 0)]);
    int sz_p2arr = (int)sizeof(int (*)[LIM_FIVE]);
    int al_arr = (int)_Alignof(long[LIM_THREE]);
    int sz_zero = (int)sizeof(char[0]);

    unsigned char raw[32];
    raw[0] = 10;
    raw[1] = 20;
    void *p2 = __builtin_assume_aligned(bump_ptr(raw), 16);
    void *p3 = __builtin_assume_aligned(bump_ptr(raw + 4), bump_align(8), bump_align(4));
    int ptr_ok = (p2 == (void *)raw) && (p3 == (void *)(raw + 4));

    int x = 42;
    __builtin_assume(x == 42 && forbidden_assume_side_effect());

    my_regmatch_t m[1];
    int w[4] = { 1, 2, 3, 4 };
    int sc[1] = { 0 };
    int r = regex_like_exec("AB", 1, m, w, sc);

    printf("sz=%d,%d,%d,%d,%d,%d ptr=%d se=%d rx=%d,%d,%d\n",
           sz_1d, sz_2d, sz_parr, sz_p2arr, al_arr, sz_zero,
           ptr_ok, g_side_effects, m[0].rm_so, m[0].rm_eo, r);
    return 0;
}
"#;
    let gcc_src = src.replace(
        "__builtin_assume(x == 42 && forbidden_assume_side_effect());",
        "(void)0;",
    );
    differential_c_standalone(
        "builtins_sizeof_arr_c99_param",
        src,
        &gcc_src,
        "sz=20,36,32,8,8,0 ptr=1 se=22 rx=66,70,136\n",
    );

    // Negative array bound inside `sizeof(char[(0) ? 1 : -1])` MUST fail compilation (true static assert)!
    let backend = SequentialBackend;
    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        let neg_src = "int f(void) { return (int)sizeof(char[(0) ? 1 : -1]); }\n";
        let err = compile_to_target(&[("neg_static_assert.c", neg_src)], arch, &backend)
            .expect_err("DEBUG_STATIC_ASSERT(0) negative array size must fail compilation");
        assert!(
            err.contains("negative"),
            "expected negative array size diagnostic on {arch:?}, got: {err}"
        );
    }
}

// ================================================================================================
// 4. `__attribute__((alias("target")))`, `weak`, `visibility("hidden")`, `__typeof`, `.symver`
// ================================================================================================

#[test]
fn wave2_elf_aliases_weak_visibility_typeof_and_symver_match_gcc() {
    let unit_c = r#"
int numa_core_impl(int a, int b) {
    return a * 10 + b;
}

/* numactl `make_internal_alias(x)` idiom: extern __typeof(x) x_int __attribute((alias(#x), visibility("hidden"))); */
extern __typeof(numa_core_impl) numa_core_impl_int
    __attribute__((alias("numa_core_impl"), visibility("hidden")));

/* Weak public alias (`numactl` / `xz` API alias pattern). */
int numa_public_weak(int a, int b)
    __attribute__((weak, alias("numa_core_impl")));

/* Chained alias + `.symver` (`xz` `common.c` pattern: `sym@VER` -> `alias_fn` -> `real_fn`). */
int lzma_progress_522(int a, int b)
    __attribute__((alias("numa_core_impl")));
__attribute__((__symver_pair__("lzma_progress_522", "lzma_progress@XZ_5.2.2")));

/* Direct `__attribute__((symver("...")))` (`numactl` configure probe & `SYMVER` macro). */
__attribute__((symver("numa_core_impl@libnuma_1.1")))
int numa_direct_ver(int x) {
    /* Also call the hidden internal alias intra-TU just like `libnuma.c`! */
    return numa_core_impl_int(x, 7);
}

/* Global variable + weak variable alias. */
const int g_real_magic = 1337;
extern const int g_weak_magic __attribute__((weak, alias("g_real_magic")));
"#;

    let backend = SequentialBackend;
    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        let obj = compile_to_target(&[("alias_unit.c", unit_c)], arch, &backend)
            .unwrap_or_else(|e| panic!("alias unit failed on {arch:?}: {e}"));
        let elf = common::parse_elf64(&obj);

        let core = elf
            .defined_symbol("numa_core_impl")
            .expect("numa_core_impl defined");
        assert_eq!(core.bind, common::STB_GLOBAL);
        assert_eq!(core.sym_type, STT_FUNC);

        // Hidden internal alias must share exact `shndx`, `value`, `size`, `sym_type` and carry `STV_HIDDEN`!
        let hidden_alias = elf
            .defined_symbol("numa_core_impl_int")
            .expect("numa_core_impl_int defined in .symtab");
        assert_eq!(hidden_alias.shndx, core.shndx);
        assert_eq!(hidden_alias.value, core.value);
        assert_eq!(hidden_alias.size, core.size);
        assert_eq!(hidden_alias.sym_type, STT_FUNC);
        assert_eq!(hidden_alias.bind, common::STB_GLOBAL);
        assert_eq!(
            read_symtab_visibility(&obj, "numa_core_impl_int"),
            Some(STV_HIDDEN)
        );
        assert_eq!(
            read_symtab_visibility(&obj, "numa_core_impl"),
            Some(STV_DEFAULT)
        );

        // Weak alias must carry `STB_WEAK` and exact `shndx`/`value`/`size`/`STT_FUNC`!
        let weak_alias = elf
            .defined_symbol("numa_public_weak")
            .expect("numa_public_weak defined");
        assert_eq!(weak_alias.bind, STB_WEAK);
        assert_eq!(weak_alias.shndx, core.shndx);
        assert_eq!(weak_alias.value, core.value);
        assert_eq!(weak_alias.size, core.size);
        assert_eq!(weak_alias.sym_type, STT_FUNC);

        // Transitive `.symver` on an alias (`lzma_progress@XZ_5.2.2` -> `lzma_progress_522` -> `numa_core_impl`)!
        let chained_ver = elf
            .defined_symbol("lzma_progress@XZ_5.2.2")
            .expect("transitive symver lzma_progress@XZ_5.2.2 defined");
        assert_eq!(chained_ver.shndx, core.shndx);
        assert_eq!(chained_ver.value, core.value);
        assert_eq!(chained_ver.size, core.size);
        assert_eq!(chained_ver.sym_type, STT_FUNC);

        // Direct `symver` on `numa_direct_ver`:
        let dver_base = elf
            .defined_symbol("numa_direct_ver")
            .expect("numa_direct_ver defined");
        let dver_sym = elf
            .defined_symbol("numa_core_impl@libnuma_1.1")
            .expect("numa_core_impl@libnuma_1.1 defined");
        assert_eq!(dver_sym.shndx, dver_base.shndx);
        assert_eq!(dver_sym.value, dver_base.value);
        assert_eq!(dver_sym.size, dver_base.size);

        // Variable weak alias:
        let g_real = elf
            .defined_symbol("g_real_magic")
            .expect("g_real_magic defined");
        let g_weak = elf
            .defined_symbol("g_weak_magic")
            .expect("g_weak_magic defined");
        assert_eq!(g_weak.bind, STB_WEAK);
        assert_eq!(g_weak.sym_type, STT_OBJECT);
        assert_eq!(g_weak.shndx, g_real.shndx);
        assert_eq!(g_weak.value, g_real.value);
        assert_eq!(g_weak.size, g_real.size);

        // Undefined alias target MUST fail compilation with a diagnostic!
        let bad_alias = "void ghost_alias(void) __attribute__((alias(\"does_not_exist\")));\n";
        let err = compile_to_target(&[("bad_alias.c", bad_alias)], arch, &backend)
            .expect_err("alias to undefined target must fail");
        assert!(
            err.contains("undefined symbol") && err.contains("does_not_exist"),
            "unexpected bad alias error: {err}"
        );
    }

    // Live link + override test: link `alias_unit.o` against a `driver.c` that calls `numa_public_weak`,
    // `numa_direct_ver`, and reads `g_weak_magic` on BOTH ARM64 and `qemu-x86_64`!
    if common::pure_sandbox() {
        return;
    }
    let driver_c = r#"
extern int printf(const char *, ...);
extern int numa_public_weak(int a, int b);
extern int numa_direct_ver(int x);
extern const int g_weak_magic;

int main(void) {
    printf("weak=%d ver=%d g=%d\n",
           numa_public_weak(4, 2),
           numa_direct_ver(5),
           g_weak_magic);
    return 0;
}
"#;
    let dir = common::scratch_dir("wave2_alias_live");
    let drv_path = dir.join("drv.c");
    fs::write(&drv_path, driver_c).unwrap();

    if let Some(arm_cc) = common::native_aarch64_gcc() {
        let obj = compile_to_target(&[("alias_unit.c", unit_c)], TargetArch::AArch64, &backend)
            .unwrap();
        let obj_p = dir.join("alias.arm.o");
        let exe_p = dir.join("alias.arm");
        fs::write(&obj_p, &obj).unwrap();
        run_checked(
            Command::new(&arm_cc).arg(&obj_p).arg(&drv_path).arg("-o").arg(&exe_p),
            "link arm64 alias binary",
        );
        let out = exec_bin(&exe_p, None);
        assert_eq!(out.status.code(), Some(0));
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            "weak=42 ver=57 g=1337\n"
        );
    }
    if let Some(x86) = detect_x86_64_runner() {
        let obj = compile_to_target(&[("alias_unit.c", unit_c)], TargetArch::X86_64, &backend)
            .unwrap();
        let obj_p = dir.join("alias.x86.o");
        let exe_p = dir.join("alias.x86");
        fs::write(&obj_p, &obj).unwrap();
        run_checked(
            Command::new(&x86.cc).arg(&obj_p).arg(&drv_path).arg("-o").arg(&exe_p),
            "link x86_64 alias binary",
        );
        let out = exec_bin(&exe_p, x86.qemu.as_deref());
        assert_eq!(out.status.code(), Some(0));
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            "weak=42 ver=57 g=1337\n"
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

// ================================================================================================
// 5. `<arm_acle.h>` `gnu_inline` Pruning & `__builtin_aarch64_crc32{b,h,w,x,cb,ch,cw,cx}`
// ================================================================================================

fn sw_crc32(mut crc: u32, mut data: u64, bits: u32, poly: u32) -> u32 {
    for _ in 0..bits {
        let bit = ((crc ^ (data as u32)) & 1) != 0;
        crc >>= 1;
        data >>= 1;
        if bit {
            crc ^= poly;
        }
    }
    crc
}

#[test]
fn wave2_aarch64_crc32_builtins_and_gnu_inline_pruning_are_bit_exact() {
    let expected = format!(
        "ieee={:08x},{:08x},{:08x},{:08x} cast={:08x},{:08x},{:08x},{:08x}\n",
        sw_crc32(0x1234_5678, 0xAB, 8, 0xEDB8_8320),
        sw_crc32(0x1234_5678, 0xBEEF, 16, 0xEDB8_8320),
        sw_crc32(0x1234_5678, 0xDEAD_BEEF, 32, 0xEDB8_8320),
        sw_crc32(0x1234_5678, 0x0123_4567_89AB_CDEF, 64, 0xEDB8_8320),
        sw_crc32(0x8765_4321, 0xCD, 8, 0x82F6_3B78),
        sw_crc32(0x8765_4321, 0xCAFE, 16, 0x82F6_3B78),
        sw_crc32(0x8765_4321, 0xCAFE_BABE, 32, 0x82F6_3B78),
        sw_crc32(0x8765_4321, 0xFEDC_BA98_7654_3210, 64, 0x82F6_3B78),
    );

    let src = r#"
extern int printf(const char *, ...);

/* Unreferenced GNU `extern inline __attribute__((__gnu_inline__))` wrapper calling a symbol
 * that does NOT exist anywhere at link time — just like unused `<arm_acle.h>` intrinsics!
 * Must be completely pruned without emitting an out-of-line definition or unresolved relocation. */
extern int __nonexistent_acle_helper(int);
extern inline __attribute__((__gnu_inline__)) int unused_acle_wrapper(int x) {
    return __nonexistent_acle_helper(x);
}

/* Referenced GNU `extern inline __attribute__((__gnu_inline__))` wrappers (`<arm_acle.h>` `__crc32*`). */
extern inline __attribute__((__gnu_inline__)) unsigned int my_crc32d(unsigned int c, unsigned long v) {
    return __builtin_aarch64_crc32x(c, v);
}
extern inline __attribute__((__gnu_inline__)) unsigned int my_crc32cd(unsigned int c, unsigned long v) {
    return __builtin_aarch64_crc32cx(c, v);
}

int main(void) {
    unsigned int b  = __builtin_aarch64_crc32b(0x12345678u, 0xABu);
    unsigned int h  = __builtin_aarch64_crc32h(0x12345678u, 0xBEEFu);
    unsigned int w  = __builtin_aarch64_crc32w(0x12345678u, 0xDEADBEEFu);
    unsigned int x  = my_crc32d(0x12345678u, 0x0123456789ABCDEFul);

    unsigned int cb = __builtin_aarch64_crc32cb(0x87654321u, 0xCDu);
    unsigned int ch = __builtin_aarch64_crc32ch(0x87654321u, 0xCAFEu);
    unsigned int cw = __builtin_aarch64_crc32cw(0x87654321u, 0xCAFEBABEu);
    unsigned int cx = my_crc32cd(0x87654321u, 0xFEDCBA9876543210ul);

    printf("ieee=%08x,%08x,%08x,%08x cast=%08x,%08x,%08x,%08x\n",
           b, h, w, x, cb, ch, cw, cx);
    return 0;
}
"#;

    let backend = ParallelCpuBackend::with_threads(4);
    for (arch, tag) in [
        (TargetArch::AArch64, "aarch64"),
        (TargetArch::X86_64, "x86_64"),
    ] {
        let obj = compile_to_target(&[("crc.c", src)], arch, &backend)
            .unwrap_or_else(|e| panic!("crc compile failed on {tag}: {e}"));
        let elf = common::parse_elf64(&obj);
        assert!(
            !elf.has_symbol("unused_acle_wrapper"),
            "unreferenced gnu_inline wrapper must be pruned on {tag}"
        );
        assert!(
            !elf.has_reloc_against("__nonexistent_acle_helper"),
            "pruned gnu_inline wrapper must not leave relocation against __nonexistent_acle_helper"
        );
        // Referenced `gnu_inline` wrappers must be emitted `STB_LOCAL` so multiple TUs including
        // `<arm_acle.h>` never collide with duplicate global symbols!
        let sym_d = elf.symbol("my_crc32d").expect("my_crc32d local symbol");
        assert_eq!(sym_d.bind, common::STB_LOCAL);

        if !common::pure_sandbox() {
            let dir = common::scratch_dir(&format!("wave2_crc_{tag}"));
            let obj_p = dir.join("crc.o");
            let exe_p = dir.join("crc");
            fs::write(&obj_p, &obj).unwrap();
            match arch {
                TargetArch::AArch64 => {
                    if let Some(cc) = common::native_aarch64_gcc() {
                        run_checked(
                            Command::new(&cc).arg(&obj_p).arg("-o").arg(&exe_p),
                            "link arm64 crc",
                        );
                        let out = exec_bin(&exe_p, None);
                        assert_eq!(out.status.code(), Some(0));
                        assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
                    }
                }
                TargetArch::X86_64 => {
                    if let Some(x86) = detect_x86_64_runner() {
                        run_checked(
                            Command::new(&x86.cc).arg(&obj_p).arg("-o").arg(&exe_p),
                            "link x86_64 crc",
                        );
                        let out = exec_bin(&exe_p, x86.qemu.as_deref());
                        assert_eq!(out.status.code(), Some(0));
                        assert_eq!(String::from_utf8_lossy(&out.stdout), expected);
                    }
                }
                _ => unreachable!(),
            }
            let _ = fs::remove_dir_all(&dir);
        }
    }
}

// ================================================================================================
// 6A. `__attribute__((constructor[(prio)]))` & `__attribute__((destructor[(prio)]))` (C & C++)
// ================================================================================================

#[test]
fn wave2_constructors_destructors_with_priorities_match_gcc_and_gxx() {
    let c_src = r#"
extern int printf(const char *, ...);

static void __attribute__((constructor(200))) ctor_200(void) {
    printf("ctor200 ");
}
static void __attribute__((constructor(101))) ctor_101(void) {
    printf("ctor101 ");
}
static void __attribute__((constructor)) ctor_default(void) {
    printf("ctor_def ");
}
static void __attribute__((destructor(150))) dtor_150(void) {
    printf("dtor150\n");
}
static void __attribute__((destructor)) dtor_default(void) {
    printf("dtor_def ");
}

int main(void) {
    printf("main ");
    return 0;
}
"#;
    // Verify ELF64 section headers & relocations on both architectures (even in pure sandbox!):
    let backend = SequentialBackend;
    for (arch, rel_ty) in [
        (TargetArch::AArch64, common::R_AARCH64_ABS64),
        (TargetArch::X86_64, common::R_X86_64_64),
    ] {
        let obj = compile_to_target(&[("ctors.c", c_src)], arch, &backend).unwrap();
        let elf = common::parse_elf64(&obj);
        for sname in [".init_array.00101", ".init_array.00200", ".init_array"] {
            let sec = elf
                .section(sname)
                .unwrap_or_else(|| panic!("missing {sname} on {arch:?}"));
            assert_eq!(sec.sh_type, common::SHT_INIT_ARRAY);
            assert_eq!(sec.size, 8);
            assert!(elf.has_reloc_in(&format!(".rela{sname}"), rel_ty));
        }
        for sname in [".fini_array.00150", ".fini_array"] {
            let sec = elf
                .section(sname)
                .unwrap_or_else(|| panic!("missing {sname} on {arch:?}"));
            assert_eq!(sec.sh_type, SHT_FINI_ARRAY);
            assert_eq!(sec.size, 8);
            assert!(elf.has_reloc_in(&format!(".rela{sname}"), rel_ty));
        }
    }

    // Differential runtime execution order check against `gcc -O2`:
    // `.init_array` runs ascending: 101 -> 200 -> default -> main
    // `.fini_array` runs descending: default -> 150!
    differential_c_standalone(
        "ctors_dtors_priority_order",
        c_src,
        c_src,
        "ctor101 ctor200 ctor_def main dtor_def dtor150\n",
    );

    // Also test C++ `__attribute__((constructor[(prio)]))` + dynamic file-scope global initializer!
    let cxx_src = r#"
extern "C" int printf(const char*, ...);

static int compute_seed() {
    printf("dyn_global ");
    return 40;
}

int g_seed = compute_seed();
char const* g_cmake_id = "INFO" ":" "compiler[GNU]";
char const g_dptr_abi[] = { 'A', 'B', 'I', ':', ('0' + (int)sizeof(void*)), '\0' };

__attribute__((constructor(105))) void cxx_early_ctor() {
    printf("cxx_ctor105 ");
}
__attribute__((destructor)) void cxx_dtor() {
    printf("cxx_dtor\n");
}

int main() {
    printf("main(%d,%s,%s) ", g_seed + 2, g_cmake_id, g_dptr_abi);
    return 0;
}
"#;
    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        let obj = compile_to_target(&[("ctors.cpp", cxx_src)], arch, &backend)
            .unwrap_or_else(|e| panic!("C++ ctors/globals compile failed on {arch:?}: {e}"));
        let elf = common::parse_elf64(&obj);
        assert!(elf.has_section(".init_array.00105"));
        assert!(elf.has_section(".init_array"));
        assert!(elf.has_section(".fini_array"));

        if !common::pure_sandbox() {
            let dir = common::scratch_dir(&format!("wave2_cxx_ctors_{arch:?}"));
            let obj_p = dir.join("ctors.o");
            let exe_p = dir.join("ctors");
            fs::write(&obj_p, &obj).unwrap();
            match arch {
                TargetArch::AArch64 => {
                    if let Some(cc) = common::native_aarch64_gcc() {
                        run_checked(
                            Command::new(&cc).arg(&obj_p).arg("-o").arg(&exe_p),
                            "link arm64 cxx ctors",
                        );
                        let out = exec_bin(&exe_p, None);
                        assert_eq!(out.status.code(), Some(0));
                        assert_eq!(
                            String::from_utf8_lossy(&out.stdout),
                            "cxx_ctor105 dyn_global main(42,INFO:compiler[GNU],ABI:8) cxx_dtor\n"
                        );
                    }
                }
                TargetArch::X86_64 => {
                    if let Some(x86) = detect_x86_64_runner() {
                        let linker = x86.cxx.as_ref().unwrap_or(&x86.cc);
                        run_checked(
                            Command::new(linker).arg(&obj_p).arg("-o").arg(&exe_p),
                            "link x86_64 cxx ctors",
                        );
                        let out = exec_bin(&exe_p, x86.qemu.as_deref());
                        assert_eq!(out.status.code(), Some(0));
                        assert_eq!(
                            String::from_utf8_lossy(&out.stdout),
                            "cxx_ctor105 dyn_global main(42,INFO:compiler[GNU],ABI:8) cxx_dtor\n"
                        );
                    }
                }
                _ => unreachable!(),
            }
            let _ = fs::remove_dir_all(&dir);
        }
    }
}

// ================================================================================================
// 6B & 6C. `__attribute__((packed))` on `enum` (`ucx` `ucs_status_t`) & Unaligned `packed` Structs
// ================================================================================================

#[test]
fn wave2_packed_enums_and_unaligned_packed_structs_match_gcc_o2() {
    let src = r#"
extern int printf(const char *, ...);

/* Exact `ucx` `<ucs/type/status.h>` pattern: `0 .. -100` -> 1-byte signed `I8`! */
typedef enum {
    UCS_OK          = 0,
    UCS_INPROGRESS  = 1,
    UCS_ERR_NO_MEM  = -6,
    UCS_ERR_LAST    = -100
} __attribute__((packed)) ucs_status_t;

/* 0 .. 200 -> 1-byte unsigned `U8`! */
enum __attribute__((packed)) PackedU8 {
    PU8_ZERO = 0,
    PU8_HIGH = 200
};

/* -200 .. 100 -> 2-byte signed `I16`! */
typedef enum __attribute__((packed)) {
    PI16_LOW = -200,
    PI16_HI  = 100
} packed_i16_t;

/* 0 .. 300 -> 2-byte unsigned `U16`! */
enum PackedU16 {
    PU16_ZERO = 0,
    PU16_HI   = 300
} __attribute__((packed));

/* 0 .. 100000 -> 4-byte unsigned `U32`! */
typedef enum {
    PU32_ZERO = 0,
    PU32_HI   = 100000
} packed_u32_t __attribute__((packed));

/* 0 .. 5000000000ULL -> 8-byte unsigned `U64`! */
enum __attribute__((packed)) PackedU64 {
    PU64_ZERO = 0,
    PU64_HI   = 5000000000ULL
};

/* Unaligned `packed` struct (normalized markers `__gpucc_struct_packed__;`) with mixed scalars! */
struct WireHdr {
    __gpucc_struct_packed__;
    unsigned char tag;       /* off 0, size 1 */
    unsigned short len16;    /* off 1, size 2 (unaligned!) */
    unsigned int seq32;      /* off 3, size 4 (unaligned!) */
    long payload64;          /* off 7, size 8 (unaligned!) */
    double ratio;            /* off 15, size 8 (unaligned!) */
    ucs_status_t status;     /* off 23, size 1 */
};                           /* total sizeof == 24, alignof == 1! */

/* Packed struct with explicit `aligned(4)` -> fields packed at byte offsets, total size padded to 4! */
struct PackedAlign4 {
    __gpucc_struct_packed__;
    __gpucc_struct_aligned__(4);
    char a;                  /* off 0 */
    int b;                   /* off 1..5 */
};                           /* total sizeof == 8, alignof == 4! */

int main(void) {
    ucs_status_t st = UCS_ERR_LAST;
    enum PackedU8 u8v = PU8_HIGH;
    packed_i16_t i16v = PI16_LOW;
    enum PackedU16 u16v = PU16_HI;

    int enum_signed_ok = ((ucs_status_t)-1 < (ucs_status_t)0)
                      && ((enum PackedU8)-1 > (enum PackedU8)0)
                      && ((packed_i16_t)-1 < (packed_i16_t)0)
                      && ((enum PackedU16)-1 > (enum PackedU16)0);

    printf("esz=%d,%d,%d,%d,%d,%d eal=%d,%d esign=%d val=%d,%u,%d,%u\n",
           (int)sizeof(ucs_status_t),
           (int)sizeof(enum PackedU8),
           (int)sizeof(packed_i16_t),
           (int)sizeof(enum PackedU16),
           (int)sizeof(packed_u32_t),
           (int)sizeof(enum PackedU64),
           (int)_Alignof(ucs_status_t),
           (int)_Alignof(packed_i16_t),
           enum_signed_ok,
           (int)st, (unsigned)u8v, (int)i16v, (unsigned)u16v);

    /* Array of 2 packed structs verifies stride == 24 (second element itself sits at odd offsets!). */
    struct WireHdr pkts[2];
    pkts[0].tag = 0x5Au;
    pkts[0].len16 = 0x1234u;
    pkts[0].seq32 = 0x89ABCDEFu;
    pkts[0].payload64 = -123456789012345L;
    pkts[0].ratio = 3.5;
    pkts[0].status = UCS_ERR_NO_MEM;

    /* Aggregate copy between unaligned packed structs + compound assignment on unaligned field! */
    pkts[1] = pkts[0];
    pkts[1].len16 += 6u;
    pkts[1].seq32 ^= 0x11111111u;
    pkts[1].payload64 += 45L;

    printf("wsz=%d,%d off=%d,%d,%d,%d,%d p1=%u,%u,%x,%ld,%.1f,%d pa4=%d,%d,%d\n",
           (int)sizeof(struct WireHdr),
           (int)_Alignof(struct WireHdr),
           (int)__builtin_offsetof(struct WireHdr, len16),
           (int)__builtin_offsetof(struct WireHdr, seq32),
           (int)__builtin_offsetof(struct WireHdr, payload64),
           (int)__builtin_offsetof(struct WireHdr, ratio),
           (int)__builtin_offsetof(struct WireHdr, status),
           (unsigned)pkts[1].tag,
           (unsigned)pkts[1].len16,
           pkts[1].seq32,
           pkts[1].payload64,
           pkts[1].ratio,
           (int)pkts[1].status,
           (int)sizeof(struct PackedAlign4),
           (int)_Alignof(struct PackedAlign4),
           (int)__builtin_offsetof(struct PackedAlign4, b));
    return 0;
}
"#;

    let gcc_src = src
        .replace(
            "struct WireHdr {\n    __gpucc_struct_packed__;",
            "struct __attribute__((packed)) WireHdr {",
        )
        .replace(
            "struct PackedAlign4 {\n    __gpucc_struct_packed__;\n    __gpucc_struct_aligned__(4);",
            "struct __attribute__((packed, aligned(4))) PackedAlign4 {",
        );

    differential_c_standalone(
        "packed_enums_and_structs",
        src,
        &gcc_src,
        "esz=1,1,2,2,4,8 eal=1,2 esign=1 val=-100,200,-200,300\n\
         wsz=24,1 off=1,3,7,15,23 p1=90,4666,98badcfe,-123456789012300,3.5,-6 pa4=8,4,1\n",
    );

    // Also verify C++ `packed` enum (`ucx` `<ucs/type/status.h>` included from a `.cpp` TU)!
    let cxx_enum_src = r#"
typedef enum {
    UCS_OK = 0,
    UCS_INPROGRESS = 1,
    UCS_ERR_LAST = -100
} __attribute__((packed)) ucs_status_t;

enum __attribute__((packed)) CxxPackedU16 {
    CPU16_A = 0,
    CPU16_B = 400
};

static_assert(sizeof(ucs_status_t) == 1, "C++ ucs_status_t must be 1 byte");
static_assert(alignof(ucs_status_t) == 1, "C++ ucs_status_t alignof must be 1");
static_assert(sizeof(CxxPackedU16) == 2, "C++ CxxPackedU16 must be 2 bytes");

int check_status(ucs_status_t s) {
    return (int)s + (int)sizeof(ucs_status_t) + (int)sizeof(CxxPackedU16);
}
"#;
    let backend = SequentialBackend;
    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        compile_to_target(&[("ucx_status.cpp", cxx_enum_src)], arch, &backend)
            .unwrap_or_else(|e| panic!("C++ packed enum failed on {arch:?}: {e}"));
    }
}

// ================================================================================================
// 7. Wide/UTF String Literals, `_Static_assert`, Local `static` Sibling Refs, Full Atomics & VLAs
// ================================================================================================

#[test]
fn wave2_wide_strings_static_assert_local_static_refs_atomics_and_vlas_match_gcc_o2() {
    let src = r#"
extern int printf(const char *, ...);

_Static_assert(sizeof(long) == 8, "LP64");
_Static_assert(1 + 1 == 2);

struct CheckSa {
    int a;
    _Static_assert(sizeof(int) == 4, "int32");
    long b;
};

struct WideInit {
    int num;
    const int *wname;
    const char *u8name;
};

static struct WideInit g_wi = {
    .num = 34,
    .wname = L"Test wide",
    .u8name = u8"UTF8" " ok"
};

/* C99 §6.7.5.3p7 outermost VLA array parameter (`<regex.h>` `regexec`) */
int regexec_vla_param(unsigned long nmatch, int pmatch[const nmatch]) {
    if (nmatch > 0) pmatch[0] = 77;
    return (int)sizeof(pmatch);
}

/* `xz` `src/xz/options.c` pattern: local `static` array referenced inside sibling local `static`! */
struct NameId { const char *name; int id; };
struct OptMap { const char *opt; const struct NameId *map; };

static int lookup_xz_opt(void) {
    static const struct NameId modes[] = {
        { "fast", 1 },
        { "normal", 2 },
        { 0, 0 }
    };
    static const struct OptMap opts[] = {
        { "mode", modes },
        { 0, 0 }
    };
    return opts[0].map[1].id;
}

static int run_vla_test(int n) {
    /* Tests both inline stack SBO (`n == 8`, 32 B <= 1024 B) and heap fallback (`n == 1000`, 4000 B > 1024 B),
     * comma-separated multi-VLA declaration, `sizeof(vla)` single evaluation, and `return vla[k]`! */
    int side = 0;
    unsigned int a[n + (side += 1, 0)], b[n];
    int sz_a = (int)sizeof(a);
    int sz_b = (int)sizeof(b);
    for (int i = 0; i < n; i++) {
        a[i] = (unsigned int)(i * 3 + 1);
        b[i] = a[i] + 2u;
    }
    return (int)(a[n - 1] + b[0]) + sz_a + sz_b + side * 1000;
}

int main(void) {
    _Static_assert(sizeof(struct CheckSa) == 16, "CheckSa layout");

    const int *local_w = L"Abc";
    const unsigned short *local_u16 = u"Hi";
    int w_ok = (g_wi.wname[0] == (int)'T')
            && (g_wi.wname[4] == (int)' ')
            && (g_wi.wname[9] == 0)
            && (local_w[2] == (int)L'c')
            && (sizeof(L"Abc") == 16)
            && (local_u16[1] == (unsigned short)u'i')
            && (sizeof(u"Hi") == 6)
            && (g_wi.u8name[5] == 'o');

    int pm[2] = { 0, 0 };
    int r_pm = regexec_vla_param(2, pm);
    int xz_id = lookup_xz_opt();

    /* Full `__atomic_*` family (`libnuma.c` uses `__atomic_and_fetch`, `__atomic_fetch_and`, `__ATOMIC_RELAXED`) */
    unsigned int au = 0xFF0Fu;
    unsigned int r1 = __atomic_and_fetch(&au, 0x0FFFu, __ATOMIC_RELAXED);
    unsigned int r2 = __atomic_fetch_and(&au, 0x00FFu, __ATOMIC_ACQUIRE);
    unsigned int r3 = __atomic_or_fetch(&au, 0x1000u, __ATOMIC_RELEASE);
    unsigned int r4 = __atomic_fetch_xor(&au, 0x100Fu, __ATOMIC_SEQ_CST);
    int as_i = 50;
    int r5 = __atomic_sub_fetch(&as_i, 8, __ATOMIC_ACQ_REL);

    int vla_small = run_vla_test(8);
    int vla_large = run_vla_test(1000);

    printf("w=%d pm=%d,%d xz=%d at=%x,%x,%x,%x,%x,%d vla=%d,%d\n",
           w_ok, r_pm, pm[0], xz_id,
           r1, r2, r3, r4, au, r5,
           vla_small, vla_large);
    return 0;
}
"#;
    let gcc_src = src.replace("int pmatch[const nmatch]", "int pmatch[const nmatch]");
    differential_c_standalone(
        "wide_static_assert_lstat_atomics_vla",
        src,
        &gcc_src,
        "w=1 pm=8,77 xz=2 at=f0f,f0f,100f,100f,0,42 vla=1089,12001\n",
    );
}

// ================================================================================================
// 7. UCX / UCC Wave-2 Blockers: Lazy `ucs_ilog2` Const-Expr (`?:`, `&&`, `||`, `__builtin_choose_expr`),
//    `asm` `::` / `:::`, IEEE-754 Classification, `__builtin_alloca`, CAS Atomics, `const static` & C `template`
// ================================================================================================

#[test]
fn wave2_ucx_ucc_lazy_const_cas_fpclassify_alloca_and_asm_colons_match_gcc() {
    let src = r#"
extern int printf(const char *, ...);

static unsigned runtime_ilog2_u32(unsigned n) {
    return 31u - (unsigned)__builtin_clz(n);
}

enum UccEvent {
    EV_MMAP   = (1 << 1),
    EV_MUNMAP = (1 << 3),
    EV_BRK    = (1 << 5)
};

/* `const static` qualifier ordering (`ucx/src/ucs/datastruct/conn_match.c`) + post-CPP `ucs_ilog2(...)`
   whose untaken ternary else-arm calls `runtime_ilog2_u32(...)`! */
const static char *g_ev_names[] = {
    [(__builtin_constant_p(EV_MMAP) ? ((EV_MMAP & (1ULL << 5)) ? 5 : (EV_MMAP & (1ULL << 3)) ? 3 : (EV_MMAP & (1ULL << 1)) ? 1 : 0) : runtime_ilog2_u32((unsigned)EV_MMAP))] = "MMAP",
    [(__builtin_constant_p(EV_MUNMAP) ? ((EV_MUNMAP & (1ULL << 5)) ? 5 : (EV_MUNMAP & (1ULL << 3)) ? 3 : (EV_MUNMAP & (1ULL << 1)) ? 1 : 0) : runtime_ilog2_u32((unsigned)EV_MUNMAP))] = "MUNMAP",
    [(__builtin_constant_p(EV_BRK) ? ((EV_BRK & (1ULL << 5)) ? 5 : (EV_BRK & (1ULL << 3)) ? 3 : (EV_BRK & (1ULL << 1)) ? 1 : 0) : runtime_ilog2_u32((unsigned)EV_BRK))] = "BRK"
};

enum LazyShortCircuit {
    LAZY_AND = (0 && (1 / 0)),
    LAZY_OR  = (1 || runtime_ilog2_u32(8u)),
    CHOOSE_A = __builtin_choose_expr(1, 17, runtime_ilog2_u32(4u)),
    FFS_ZERO = __builtin_ffs(0),
    FFS_BIT4 = __builtin_ffs(1 << 4)
};

static int g_fp_side = 0;
static double next_nan(void) {
    g_fp_side += 1;
    return __builtin_nan("");
}

static int test_alloca_loop_and_heap(int small_iters, unsigned big_len) {
    unsigned char *ptrs[8];
    for (int i = 0; i < small_iters; ++i) {
        /* C identifier named `template` (`ucc_sys.c`)! */
        unsigned char *template = (unsigned char *)__builtin_alloca(32);
        template[0] = (unsigned char)(10 + i);
        template[31] = (unsigned char)(100 + i);
        ptrs[i] = template;
    }
    unsigned char *big = (unsigned char *)__builtin_alloca(big_len);
    big[0] = 77;
    big[big_len - 1] = 88;
    int sum = (int)big[0] + (int)big[big_len - 1];
    for (int i = 0; i < small_iters; ++i) {
        sum += (int)ptrs[i][0] + (int)ptrs[i][31];
    }
    return sum;
}

int main(void) {
    const static int local_cs[2] = { 11, 22 };
    int class = local_cs[0];
    int typename = local_cs[1];

    /* IEEE-754 float classification + single evaluation of side-effecting operand */
    double pos_inf = __builtin_inf();
    double neg_inf = -__builtin_huge_val();
    double neg_zero = -0.0;
    double nan_v = next_nan();
    int fp_nan = __builtin_isnan(next_nan());
    int fp_ok = fp_nan
             && !__builtin_isnan(pos_inf)
             && (__builtin_isinf(pos_inf) == 1)
             && (__builtin_isinf_sign(pos_inf) == 1)
             && (__builtin_isinf_sign(neg_inf) == -1)
             && (__builtin_isinf_sign(3.5) == 0)
             && __builtin_isfinite(neg_zero)
             && !__builtin_isfinite(pos_inf)
             && !__builtin_isfinite(nan_v)
             && __builtin_isnormal(1.25)
             && !__builtin_isnormal(0.0)
             && (__builtin_signbit(neg_zero) != 0)
             && (__builtin_signbit(0.0) == 0)
             && (__builtin_fabs(-4.5) == 4.5)
             && (__builtin_fpclassify(10, 20, 30, 40, 50, nan_v) == 10)
             && (__builtin_fpclassify(10, 20, 30, 40, 50, neg_inf) == 20)
             && (__builtin_fpclassify(10, 20, 30, 40, 50, 2.0) == 30)
             && (__builtin_fpclassify(10, 20, 30, 40, 50, neg_zero) == 50);

    /* CAS atomics (`__sync_val_compare_and_swap`, `__sync_bool_compare_and_swap`, `__atomic_compare_exchange_n`) */
    int cas32 = 100;
    int old1 = __sync_val_compare_and_swap(&cas32, 99, 200);
    int old2 = __sync_val_compare_and_swap(&cas32, 100, 200);
    int b1 = (int)__sync_bool_compare_and_swap(&cas32, 100, 300);
    int b2 = (int)__sync_bool_compare_and_swap(&cas32, 200, 300);

    long cas64 = 300;
    long exp64 = 999;
    int ce1 = (int)__atomic_compare_exchange_n(&cas64, &exp64, 400L, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED);
    int ce2 = (int)__atomic_compare_exchange_n(&cas64, &exp64, 400L, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED);

    signed char cas8 = -5;
    signed char old8 = __sync_val_compare_and_swap(&cas8, -5, 12);

    int choose_rt = __builtin_choose_expr(sizeof(int) == 4, 91, "not_an_int");
    int alloca_sum = test_alloca_loop_and_heap(4, 2048u);

    printf("ev=%s,%s,%s lazy=%d,%d,%d,%d,%d cs=%d fp=%d,%d cas=%d,%d,%d,%d,%d,%ld,%d,%ld,%d,%d ch=%d al=%d\n",
           g_ev_names[1], g_ev_names[3], g_ev_names[5],
           LAZY_AND, LAZY_OR, CHOOSE_A, FFS_ZERO, FFS_BIT4,
           class + typename,
           fp_ok, g_fp_side,
           old1, old2, b1, b2, cas32,
           exp64, ce1, cas64, ce2, (int)old8 + (int)cas8,
           choose_rt, alloca_sum);
    return 0;
}
"#;
    differential_c_standalone(
        "ucx_ucc_lazy_const_cas_fpclassify_alloca_asm_colons",
        src,
        src,
        "ev=MMAP,MUNMAP,BRK lazy=0,1,17,0,5 cs=33 fp=1,2 cas=100,100,0,1,300,300,0,400,1,7 ch=91 al=617\n",
    );

    // Also verify `asm volatile ("dmb ish" ::: "memory")` and `asm volatile ("dc cvau, %0" :: "r"(p) : "memory")`
    // parse cleanly with adjacent `::` / `:::` colons into HIR inline-asm nodes!
    let asm_src = r#"
void ucx_cpu_barriers(void *ptr) {
    asm volatile ("dmb ish" ::: "memory");
    asm volatile ("dc cvau, %0" :: "r"(ptr) : "memory");
    asm volatile ("mrs %0, cntvct_el0" : "=r"(ptr) :: "memory");
}
"#;
    let hir = gpucc_fe::hir::lower_sources_to_hir(&[("ucx_asm.c", asm_src)], &SequentialBackend)
        .expect("adjacent `::` and `:::` colons in inline asm must parse cleanly");
    assert_eq!(hir.funcs.len(), 1);
    assert_eq!(hir.funcs[0].inline_asms.len(), 3);
    assert_eq!(hir.funcs[0].inline_asms[0].outputs.len(), 0);
    assert_eq!(hir.funcs[0].inline_asms[0].inputs.len(), 0);
    assert_eq!(hir.funcs[0].inline_asms[0].clobbers, vec!["memory"]);
    assert_eq!(hir.funcs[0].inline_asms[1].outputs.len(), 0);
    assert_eq!(hir.funcs[0].inline_asms[1].inputs.len(), 1);
    assert_eq!(hir.funcs[0].inline_asms[1].clobbers, vec!["memory"]);
    assert_eq!(hir.funcs[0].inline_asms[2].outputs.len(), 1);
    assert_eq!(hir.funcs[0].inline_asms[2].inputs.len(), 0);
    assert_eq!(hir.funcs[0].inline_asms[2].clobbers, vec!["memory"]);
}


