// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independent Red-Team Adversarial Audit Suite for Wave-2 Direct `gpucc-as` Inline-Asm
//! & `object::elf` `.o` Unification (`c625e37..3438895`):
//! - TRAP 1: C Phase-5/6 concatenated string-literal unescaping vs escaped `\"` assembly directive
//!   strings (`.asciz "hello" "world"`, `.ascii "ab" "cd"`, `.section ".my_sec", "a"`,
//!   `.asciz "foo"\n.asciz "bar"`, escaped `\"` immediately before closing C quote, labels with
//!   spaces before `.asciz ""`, multi-line + `/* comment "with quotes" */` + empty `""` splices)
//!   end-to-end through `gpucc-ng` in both C (`gcc`) and C++ (`g++`).
//! - TRAP 2: AArch64 default `%0` (`xN`) width vs narrow/32-bit signed & unsigned operands
//!   (`mrs %0, ctr_el0` into `uint32_t` with `[0xDEADBEEF; 4]` stack canaries, `int32_t neg = -5`
//!   and `uint32_t pos = 0x80000000u` `"=r"` / `"+r"` / `"r"` differential parity against live
//!   `gcc -O2` on ARM64 and `qemu-x86_64` on x86-64).
//! - TRAP 3: Bidirectional C <-> top-level `asm` symbol resolution, 13-byte C `.rodata` + 8-byte
//!   aligned top-level `asm` `.rodata` padding & relocation accuracy, `static` C function/global
//!   `STB_LOCAL` binding, and multi-block numeric local labels (`1:` / `1f` / `1b`).

#[path = "../../gpucc-codegen/tests/common/mod.rs"]
mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use common::{SHT_SYMTAB, STB_LOCAL};
use gpucc_ng::run_driver_argv;

const NIX_QEMU_X86_64: &str =
    "/nix/store/hr97iapfja70q1pfyla353zbg9wli46l-qemu-user-11.1.2/bin/qemu-x86_64";

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "gpucc_ng_rt_w2_elfasm_{}_{}",
        std::process::id(),
        name
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

fn try_qemu_x86_64() -> Option<PathBuf> {
    common::try_resolve_tool("qemu-x86_64", NIX_QEMU_X86_64)
}

fn exec_code(bin: &Path) -> i32 {
    for attempt in 0..200 {
        match Command::new(bin).status() {
            Ok(st) => return st.code().unwrap_or(-1),
            Err(e) if e.raw_os_error() == Some(26) && attempt < 199 => {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            Err(e) => panic!("failed to execute `{}`: {e}", bin.display()),
        }
    }
    unreachable!()
}

fn assert_strict_symtab_local_partition(elf_bytes: &[u8]) {
    let parsed = common::parse_elf64(elf_bytes);
    let symtab_sh = parsed
        .sections
        .iter()
        .find(|s| s.sh_type == SHT_SYMTAB)
        .expect(".symtab section header");
    let first_non_local = symtab_sh.info as usize;
    for (idx, sym) in parsed.symbols.iter().enumerate() {
        if idx < first_non_local {
            assert_eq!(
                sym.bind,
                STB_LOCAL,
                "STB_LOCAL partition violated at sym #{idx} `{}` (< sh_info={first_non_local})",
                sym.name
            );
        } else {
            assert_ne!(
                sym.bind,
                STB_LOCAL,
                "non-local partition violated at sym #{idx} `{}` (>= sh_info={first_non_local})",
                sym.name
            );
        }
    }
}

fn collect_section_payloads(elf_bytes: &[u8], want_name: &str) -> Vec<Vec<u8>> {
    let parsed = common::parse_elf64(elf_bytes);
    parsed
        .sections
        .iter()
        .filter(|s| s.name == want_name)
        .map(|s| elf_bytes[s.offset..s.offset + s.size].to_vec())
        .collect()
}

#[test]
fn redteam_trap1_lexical_phase6_inline_and_toplevel_asm_escaped_quotes_and_splices() {
    let dir = scratch("trap1_phase6");

    // 1. Test ALL 4 Trap-1 patterns + adversarial escaped-quote splice traps on AArch64 (`gcc` & `g++`)!
    let arm_src = r#"
int probe_ucx_wfe_compile_only(unsigned char *p) {
    unsigned int v = 0;
    asm("ldaxrb %w0, [%1]\n" /* comment "with quotes" between literals! */ "\nwfe\n" ""
        : "=&r"(v)
        : "r"(p));
    return (int)v;
}

int main(void) {
    /* Case 1: Escaped `\"` assembly directive strings inside single AND spliced C string literals! */
    asm(".pushsection .rodata\n.asciz \"hello\" \"world\"\n.popsection");
    asm(".pushsection .rodata\n.ascii \"ab\" \"cd\"\n.popsection");
    asm(".pushsection \".my_sec\", \"a\"\n.asciz \"foo\"\n.asciz \"bar\"\n.popsection");
    /* Adversarial: escaped `\"` immediately preceding closing `"` of first C literal + empty `.asciz ""` after spaced label! */
    asm(".pushsection \".edge_sec\", \"a\"" "\n" "spaced_lbl : .asciz \"\"\n" ".asciz \"tail\"" "\n.popsection");

    /* Case 2: Adjacent C string literals on one line */
    long x = 0;
    asm("mov %0, #42\n" "add %0, %0, #1" : "=r"(x));
    if (x != 43) return 11;

    /* Case 3: Adjacent C string literals separated by newline, comment, and empty `""` (with `sevl; wfe` for non-blocking live exec!) */
    unsigned char cell = 29;
    unsigned int loaded = 0;
    asm volatile("ldaxrb %w0, [%1]\n" /* UCX comment "trap" */ "\nsevl\nwfe\n" ""
                 : "=&r"(loaded)
                 : "r"(&cell)
                 : "memory");
    if (loaded != 29u) return 12;

    /* Case 4: Leading & trailing empty C string literals */
    asm("" "nop" "");
    asm("" "" "nop" "" "");
    return 0;
}
"#;

    for (persona, ext) in [("gcc", "c"), ("g++", "cpp")] {
        let src_p = dir.join(format!("trap1_arm_{persona}.{ext}"));
        let obj_p = dir.join(format!("trap1_arm_{persona}.o"));
        let exe_p = dir.join(format!("trap1_arm_{persona}.exe"));
        fs::write(&src_p, arm_src).unwrap();

        run_driver_argv(&[
            persona.to_string(),
            "--target=aarch64".to_string(),
            "-c".to_string(),
            "-nostdinc".to_string(),
            src_p.to_string_lossy().into_owned(),
            "-o".to_string(),
            obj_p.to_string_lossy().into_owned(),
        ])
        .unwrap_or_else(|e| panic!("Trap 1 `{persona} -c` failed: {e}"));

        let obj_bytes = fs::read(&obj_p).unwrap();
        assert_strict_symtab_local_partition(&obj_bytes);

        let rodata_blobs = collect_section_payloads(&obj_bytes, ".rodata");
        assert!(
            rodata_blobs
                .iter()
                .any(|b| b.windows(15).any(|w| w == b"helloworld\0abcd")),
            "expected concatenated `.asciz \"hello\" \"world\"` + `.ascii \"ab\" \"cd\"` bytes in .rodata, got {rodata_blobs:?}"
        );
        let my_sec_blobs = collect_section_payloads(&obj_bytes, ".my_sec");
        assert_eq!(my_sec_blobs, vec![b"foo\0bar\0".to_vec()]);
        let edge_blobs = collect_section_payloads(&obj_bytes, ".edge_sec");
        assert_eq!(edge_blobs, vec![b"\0tail\0".to_vec()]);

        // Verify `wfe` (`0xd503_205f`) was assembled cleanly inside `probe_ucx_wfe_compile_only`'s stub!
        let parsed = common::parse_elf64(&obj_bytes);
        let has_wfe = parsed
            .sections
            .iter()
            .filter(|s| s.name.starts_with(".text.__gpucc_host_iasm_"))
            .any(|s| {
                obj_bytes[s.offset..s.offset + s.size]
                    .chunks_exact(4)
                    .any(|w| u32::from_le_bytes(w.try_into().unwrap()) == 0xd503_205f)
            });
        assert!(has_wfe, "expected encoded AArch64 `wfe` (0xd503205f) in inline-asm stub");

        // Link freestanding executable via `gpucc-ng` and run live on ARM64!
        run_driver_argv(&[
            persona.to_string(),
            "--target=aarch64".to_string(),
            "--freestanding".to_string(),
            "-nostdinc".to_string(),
            src_p.to_string_lossy().into_owned(),
            "-o".to_string(),
            exe_p.to_string_lossy().into_owned(),
        ])
        .unwrap_or_else(|e| panic!("Trap 1 `{persona} --freestanding` link failed: {e}"));

        if cfg!(target_arch = "aarch64") {
            assert_eq!(exec_code(&exe_p), 0);
        }
    }

    // 2. Also verify x86_64 end-to-end through `gpucc-ng` (+ `qemu-x86_64` when available)!
    let x86_src = r#"
int main(void) {
    asm(".pushsection .rodata\n.asciz \"hello\" \"world\"\n.ascii \"ab\" \"cd\"\n.popsection");
    asm(".pushsection \".my_sec\", \"a\"" "\n" ".asciz \"foo\"\n.asciz \"bar\"" "\n.popsection");
    long x = 0;
    asm("movq $42, %0\n" /* splice comment "quote" */ "addq $1, %0\n" "" : "=r"(x));
    asm("" "nop" "");
    return (x == 43) ? 0 : 19;
}
"#;
    let x86_c = dir.join("trap1_x86.c");
    let x86_o = dir.join("trap1_x86.o");
    let x86_exe = dir.join("trap1_x86.exe");
    fs::write(&x86_c, x86_src).unwrap();
    run_driver_argv(&[
        "gcc".to_string(),
        "--target=x86_64".to_string(),
        "-c".to_string(),
        "-nostdinc".to_string(),
        x86_c.to_string_lossy().into_owned(),
        "-o".to_string(),
        x86_o.to_string_lossy().into_owned(),
    ])
    .expect("x86_64 Trap 1 -c");
    let x86_obj_bytes = fs::read(&x86_o).unwrap();
    assert_eq!(
        collect_section_payloads(&x86_obj_bytes, ".my_sec"),
        vec![b"foo\0bar\0".to_vec()]
    );
    run_driver_argv(&[
        "gcc".to_string(),
        "--target=x86_64".to_string(),
        "--freestanding".to_string(),
        "-nostdinc".to_string(),
        x86_c.to_string_lossy().into_owned(),
        "-o".to_string(),
        x86_exe.to_string_lossy().into_owned(),
    ])
    .expect("x86_64 Trap 1 --freestanding");
    if let Some(qemu) = try_qemu_x86_64() {
        let st = Command::new(&qemu).arg(&x86_exe).status().unwrap();
        assert_eq!(st.code(), Some(0));
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn redteam_trap2_narrow_signed_unsigned_inline_asm_canaries_and_gcc_qemu_differential() {
    let dir = scratch("trap2_narrow_widths");

    // AArch64 probe:
    // 1. `uint32_t ctr; asm volatile("mrs %0, ctr_el0" : "=r"(ctr));` surrounded by `[0xDEADBEEF; 4]`
    //    stack canaries (plus narrow `uint8_t` / `int16_t` single & multi-output canaries!).
    // 2. `int32_t neg = -5; int64_t out; asm("mov %0, %1" : "=r"(out) : "r"(neg));`
    //    vs `uint32_t pos = 0x80000000u; uint64_t uout; asm("mov %0, %1" : "=r"(uout) : "r"(pos));`
    //    vs multi-output `"+r"(i32_var)` / `"r"(u8_var)` / `"r"(i16_var)`!
    let arm_c_src = r#"
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long int64_t;
typedef unsigned long uint64_t;

struct GuardedCtr {
    uint32_t pre[4];
    uint32_t ctr;
    uint32_t post[4];
};

struct GuardedBytes {
    uint8_t pre[4];
    uint8_t val;
    uint8_t post[4];
};

int main(void) {
    struct GuardedCtr g;
    int i;
    for (i = 0; i < 4; i = i + 1) {
        g.pre[i] = 0xDEADBEEFu;
        g.post[i] = 0xDEADBEEFu;
    }
    g.ctr = 0u;
    asm volatile("mrs %0, ctr_el0" : "=r"(g.ctr));
    if (g.ctr == 0u) return 21;
    for (i = 0; i < 4; i = i + 1) {
        if (g.pre[i] != 0xDEADBEEFu) return 22;
        if (g.post[i] != 0xDEADBEEFu) return 23;
    }

    /* Also test narrow `uint8_t` output written via full 64-bit `%0` (`mrs %0, ctr_el0`)! */
    struct GuardedBytes gb;
    for (i = 0; i < 4; i = i + 1) {
        gb.pre[i] = (uint8_t)0xA5u;
        gb.post[i] = (uint8_t)0x5Au;
    }
    gb.val = 0u;
    asm volatile("movz %0, #0x567f\nmovk %0, #0x1234, lsl #16\nmovk %0, #0x9abc, lsl #32" : "=r"(gb.val));
    if (gb.val != (uint8_t)0x7fu) return 24;
    for (i = 0; i < 4; i = i + 1) {
        if (gb.pre[i] != (uint8_t)0xA5u) return 25;
        if (gb.post[i] != (uint8_t)0x5Au) return 26;
    }

    /* Exact width & upper-32-bit zero-extension parity with `gcc -O2` on AArch64: */
    int32_t neg = -5;
    int64_t out = 0;
    asm volatile("mov %0, %1" : "=r"(out) : "r"(neg));
    if ((uint64_t)out != 0x00000000FFFFFFFBuL) return 27;

    uint32_t pos = 0x80000000u;
    uint64_t uout = 0u;
    asm volatile("mov %0, %1" : "=r"(uout) : "r"(pos));
    if (uout != 0x0000000080000000uL) return 28;

    /* Single-output `+r` and multi-output `+r` on `int32_t`: */
    int32_t rw1 = -5;
    asm volatile("add %w0, %w0, #2" : "+r"(rw1));
    if (rw1 != -3) return 29;

    int32_t rw2 = -5;
    uint64_t seen_rw2 = 0u;
    asm volatile("mov %1, %0\nadd %w0, %w0, #1" : "+r"(rw2), "=r"(seen_rw2));
    if (rw2 != -4) return 30;
    if (seen_rw2 != 0x00000000FFFFFFFBuL) return 31;

    /* Narrow `uint8_t` and `int16_t` inputs with `%w1` and `%1`: */
    uint8_t u8_in = (uint8_t)250u;
    uint64_t u8_out = 0u;
    asm volatile("mov %0, %1" : "=r"(u8_out) : "r"(u8_in));
    if ((u8_out & 0xFFuL) != 250uL || (u8_out >> 32) != 0uL) return 32;

    int16_t i16_in = (int16_t)-7;
    int32_t i16_sx = 0;
    asm volatile("sxth %w0, %w1" : "=r"(i16_sx) : "r"(i16_in));
    if (i16_sx != -7) return 33;

    return 0;
}
"#;

    let arm_c = dir.join("trap2_arm.c");
    let arm_ng_exe = dir.join("trap2_arm_ng.exe");
    fs::write(&arm_c, arm_c_src).unwrap();

    run_driver_argv(&[
        "gcc".to_string(),
        "--target=aarch64".to_string(),
        "--freestanding".to_string(),
        "-nostdinc".to_string(),
        arm_c.to_string_lossy().into_owned(),
        "-o".to_string(),
        arm_ng_exe.to_string_lossy().into_owned(),
    ])
    .expect("compile & link Trap 2 AArch64 freestanding binary");

    if cfg!(target_arch = "aarch64") {
        let ng_rc = exec_code(&arm_ng_exe);
        assert_eq!(ng_rc, 0, "gpucc-ng AArch64 Trap 2 exited with {ng_rc}");

        // Differential execution against real host `gcc -O2`!
        if let Some(gcc) = common::native_aarch64_gcc() {
            let gcc_exe = dir.join("trap2_arm_gcc_o2.exe");
            let out = common::gcc_link_and_run(&gcc, &[&arm_c], &["-O2".to_string()], &gcc_exe);
            assert_eq!(
                out.code,
                Some(ng_rc),
                "gpucc-ng and `gcc -O2` must agree 100% on AArch64 inline-asm narrow widths"
            );
        }
    }

    // x86_64 narrow signed/unsigned differential probe (+ `qemu-x86_64` live verification!):
    let x86_c_src = r#"
typedef unsigned char uint8_t;
typedef short int16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long int64_t;
typedef unsigned long uint64_t;

int main(void) {
    uint32_t pre[4] = {0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu};
    uint32_t narrow = 0u;
    uint32_t post[4] = {0xCAFEBABEu, 0xCAFEBABEu, 0xCAFEBABEu, 0xCAFEBABEu};

    asm volatile("movl $0x89ABCDEF, %0" : "=r"(narrow));
    if (narrow != 0x89ABCDEFu) return 41;
    int i;
    for (i = 0; i < 4; i = i + 1) {
        if (pre[i] != 0xDEADBEEFu || post[i] != 0xCAFEBABEu) return 42;
    }

    int32_t neg = -5;
    int64_t out_zx = 0;
    int64_t out_sx = 0;
    asm volatile("movq %q1, %0" : "=r"(out_zx) : "r"(neg));
    asm volatile("movslq %1, %0" : "=r"(out_sx) : "r"(neg));
    if ((uint64_t)out_zx != 0x00000000FFFFFFFBuL) return 43;
    if (out_sx != -5L) return 44;

    uint32_t pos = 0x80000000u;
    uint64_t uout = 0u;
    asm volatile("movq %q1, %0" : "=r"(uout) : "r"(pos));
    if (uout != 0x0000000080000000uL) return 45;

    uint8_t b = 200u;
    int16_t h = -9;
    asm volatile("addb $5, %0\naddw $2, %1" : "+r"(b), "+r"(h));
    if (b != 205u || h != -7) return 46;

    return 0;
}
"#;
    let x86_c = dir.join("trap2_x86.c");
    let x86_exe = dir.join("trap2_x86.exe");
    fs::write(&x86_c, x86_c_src).unwrap();

    run_driver_argv(&[
        "gcc".to_string(),
        "--target=x86_64".to_string(),
        "--freestanding".to_string(),
        "-nostdinc".to_string(),
        x86_c.to_string_lossy().into_owned(),
        "-o".to_string(),
        x86_exe.to_string_lossy().into_owned(),
    ])
    .expect("compile & link Trap 2 x86_64 freestanding binary");

    if let Some(qemu) = try_qemu_x86_64() {
        let st = Command::new(&qemu).arg(&x86_exe).status().unwrap();
        assert_eq!(st.code(), Some(0), "x86_64 Trap 2 failed under qemu-x86_64");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn redteam_trap3_bidirectional_c_and_toplevel_asm_static_relocs_alignment_and_local_labels() {
    let dir = scratch("trap3_bidirectional_fusion");

    // --- Case A: C calls top-level `asm`-defined function (`my_asm_add`) ---
    let case_a_arm = r#"
asm(".text\n.globl my_asm_add\n.type my_asm_add, %function\nmy_asm_add:\n add w0, w0, w1\n ret");
extern int my_asm_add(int a, int b);
int main(void) {
    return my_asm_add(19, 23) - 42;
}
"#;
    let ca_c = dir.join("case_a.c");
    let ca_o = dir.join("case_a.o");
    let ca_exe = dir.join("case_a.exe");
    fs::write(&ca_c, case_a_arm).unwrap();

    run_driver_argv(&[
        "gcc".to_string(),
        "--target=aarch64".to_string(),
        "-c".to_string(),
        "-nostdinc".to_string(),
        ca_c.to_string_lossy().into_owned(),
        "-o".to_string(),
        ca_o.to_string_lossy().into_owned(),
    ])
    .expect("Trap 3 Case A -c");

    let ca_obj_bytes = fs::read(&ca_o).unwrap();
    assert_strict_symtab_local_partition(&ca_obj_bytes);
    let ca_parsed = common::parse_elf64(&ca_obj_bytes);
    let asm_add_entries: Vec<_> = ca_parsed
        .symbols
        .iter()
        .filter(|s| s.name == "my_asm_add")
        .collect();
    assert_eq!(
        asm_add_entries.len(),
        1,
        "`.symtab` must have ONLY ONE `my_asm_add` symbol (no duplicate SHN_UNDEF): {asm_add_entries:?}"
    );
    assert_ne!(asm_add_entries[0].shndx, 0);

    run_driver_argv(&[
        "gcc".to_string(),
        "--target=aarch64".to_string(),
        "--freestanding".to_string(),
        "-nostdinc".to_string(),
        ca_c.to_string_lossy().into_owned(),
        "-o".to_string(),
        ca_exe.to_string_lossy().into_owned(),
    ])
    .expect("Trap 3 Case A --freestanding link");
    if cfg!(target_arch = "aarch64") {
        assert_eq!(exec_code(&ca_exe), 0);
    }

    // --- Case B & Case C combined:
    //     1. Non-empty C `.text` (`early_c_fn`, `secret_fn`), 13-byte C `.rodata` (`c_ro13`),
    //        and `static` C `.data` (`secret_data = 15`).
    //     2. Top-level `asm` `.rodata` with `.balign 8` (`sh_addralign = 8` after 13-byte C `.rodata`
    //        -> 3-byte alignment padding in linked `.rodata`!) containing relocated `.quad c_ro13 + 4`
    //        and `.quad 0x1122334455667788`.
    //     3. Top-level `asm` calling `static int secret_fn(int)` and reading `static int secret_data`.
    //     4. Multiple separate top-level `asm(...)` blocks AND function-level `asm(...)` blocks in
    //        the same TU all reusing numeric local labels `1:` / `1f` / `1b`!
    let case_bc_arm = r#"
static const char c_ro13[13] = "ABCD_XYZ_END";
static int secret_data = 15;

int early_c_fn(int x) {
    return x * 2;
}

static int secret_fn(int x) {
    return x + 7 + (int)c_ro13[0]; /* 'A' == 65 => x + 72 */
}

asm(".section .rodata\n"
    ".balign 8\n"
    ".globl asm_aligned_ro\n"
    "asm_aligned_ro:\n"
    ".quad c_ro13 + 5\n"
    ".quad 0x1122334455667788\n");

asm(".text\n"
    ".globl asm_block_one\n"
    ".type asm_block_one, %function\n"
    "asm_block_one:\n"
    "  stp x29, x30, [sp, #-16]!\n"
    "  1: b 1f\n"
    "  mov w0, #999\n"
    "  1: adrp x9, secret_data\n"
    "  ldr w0, [x9, :lo12:secret_data]\n"
    "  bl secret_fn\n"
    "  ldp x29, x30, [sp], #16\n"
    "  ret\n");

asm(".text\n"
    ".globl asm_block_two\n"
    ".type asm_block_two, %function\n"
    "asm_block_two:\n"
    "  mov w0, #0\n"
    "  mov w1, #3\n"
    "  1: add w0, w0, #4\n"
    "  subs w1, w1, #1\n"
    "  b.ne 1b\n"
    "  b 1f\n"
    "  mov w0, #777\n"
    "  1: ret\n");

extern const unsigned long asm_aligned_ro[2];
extern int asm_block_one(void);
extern int asm_block_two(void);

int main(void) {
    /* Verify 8-byte alignment of `asm_aligned_ro` after 13-byte `c_ro13` + 3-byte padding! */
    if (((unsigned long)&asm_aligned_ro[0] & 7UL) != 0UL) return 51;
    const char *p = (const char *)asm_aligned_ro[0];
    if (p[0] != 'X' || p[1] != 'Y' || p[2] != 'Z') return 52;
    if (asm_aligned_ro[1] != 0x1122334455667788UL) return 53;

    /* `secret_data` (15) + 7 + 'A' (65) == 87 */
    if (asm_block_one() != 87) return 54;
    /* 3 iterations * 4 == 12 */
    if (asm_block_two() != 12) return 55;

    /* Two separate function-level inline `asm` blocks also reusing `1:` / `1f`! */
    long a = 0;
    long b = 0;
    asm("1: b 1f\nmov %0, #99\n1: mov %0, #5" : "=r"(a));
    asm("1: b 1f\nmov %0, #88\n1: mov %0, #6" : "=r"(b));
    if (a + b != 11) return 56;

    return (early_c_fn(3) == 6) ? 0 : 57;
}
"#;

    let cbc_c = dir.join("case_bc.c");
    let cbc_o = dir.join("case_bc.o");
    let cbc_exe = dir.join("case_bc.exe");
    fs::write(&cbc_c, case_bc_arm).unwrap();

    run_driver_argv(&[
        "gcc".to_string(),
        "--target=aarch64".to_string(),
        "-c".to_string(),
        "-nostdinc".to_string(),
        cbc_c.to_string_lossy().into_owned(),
        "-o".to_string(),
        cbc_o.to_string_lossy().into_owned(),
    ])
    .expect("Trap 3 Case B+C -c");

    let cbc_obj_bytes = fs::read(&cbc_o).unwrap();
    assert_strict_symtab_local_partition(&cbc_obj_bytes);
    let cbc_parsed = common::parse_elf64(&cbc_obj_bytes);

    // Verify `secret_fn`, `secret_data`, and `c_ro13` each appear ONCE as defined `STB_LOCAL` symbols
    // and that relocations from top-level `asm` bind directly to them!
    for local_name in ["secret_fn", "secret_data", "c_ro13"] {
        let matches: Vec<_> = cbc_parsed
            .symbols
            .iter()
            .filter(|s| s.name == local_name)
            .collect();
        assert_eq!(matches.len(), 1, "expected 1 symbol for `{local_name}`: {matches:?}");
        assert_eq!(matches[0].bind, STB_LOCAL, "`{local_name}` must remain STB_LOCAL");
        assert_ne!(matches[0].shndx, 0, "`{local_name}` must be defined");
        assert!(
            cbc_parsed.relocs.iter().any(|r| r.symbol == local_name),
            "expected relocation targeting STB_LOCAL `{local_name}`"
        );
    }

    run_driver_argv(&[
        "gcc".to_string(),
        "--target=aarch64".to_string(),
        "--freestanding".to_string(),
        "-nostdinc".to_string(),
        cbc_c.to_string_lossy().into_owned(),
        "-o".to_string(),
        cbc_exe.to_string_lossy().into_owned(),
    ])
    .expect("Trap 3 Case B+C --freestanding link");
    if cfg!(target_arch = "aarch64") {
        let rc = exec_code(&cbc_exe);
        assert_eq!(rc, 0, "Trap 3 Case B+C binary failed with exit code {rc}");
    }

    // Also verify x86_64 Case A+B+C end-to-end (+ `qemu-x86_64` execution)!
    let case_bc_x86 = r#"
static const char c_ro13[13] = "ABCD_XYZ_END";
static int secret_data = 15;

static int secret_fn(int x) {
    return x + 7 + (int)c_ro13[0];
}

asm(".section .rodata\n"
    ".balign 8\n"
    ".globl asm_aligned_ro\n"
    "asm_aligned_ro:\n"
    ".quad c_ro13 + 5\n"
    ".quad 0x1122334455667788\n");

asm(".text\n"
    ".globl asm_block_one\n"
    ".type asm_block_one, @function\n"
    "asm_block_one:\n"
    "  1: jmp 1f\n"
    "  movl $999, %eax\n"
    "  1: movl secret_data(%rip), %edi\n"
    "  jmp secret_fn\n");

asm(".text\n"
    ".globl asm_block_two\n"
    ".type asm_block_two, @function\n"
    "asm_block_two:\n"
    "  xorl %eax, %eax\n"
    "  movl $3, %ecx\n"
    "  1: addl $4, %eax\n"
    "  decl %ecx\n"
    "  jnz 1b\n"
    "  jmp 1f\n"
    "  movl $777, %eax\n"
    "  1: ret\n");

extern const unsigned long asm_aligned_ro[2];
extern int asm_block_one(void);
extern int asm_block_two(void);

int main(void) {
    if (((unsigned long)&asm_aligned_ro[0] & 7UL) != 0UL) return 61;
    const char *p = (const char *)asm_aligned_ro[0];
    if (p[0] != 'X' || p[1] != 'Y' || p[2] != 'Z') return 62;
    if (asm_aligned_ro[1] != 0x1122334455667788UL) return 63;
    if (asm_block_one() != 87) return 64;
    if (asm_block_two() != 12) return 65;
    return 0;
}
"#;
    let x86_c = dir.join("case_bc_x86.c");
    let x86_exe = dir.join("case_bc_x86.exe");
    fs::write(&x86_c, case_bc_x86).unwrap();
    run_driver_argv(&[
        "gcc".to_string(),
        "--target=x86_64".to_string(),
        "--freestanding".to_string(),
        "-nostdinc".to_string(),
        x86_c.to_string_lossy().into_owned(),
        "-o".to_string(),
        x86_exe.to_string_lossy().into_owned(),
    ])
    .expect("x86_64 Trap 3 Case B+C --freestanding link");
    if let Some(qemu) = try_qemu_x86_64() {
        let st = Command::new(&qemu).arg(&x86_exe).status().unwrap();
        assert_eq!(st.code(), Some(0));
    }

    let _ = fs::remove_dir_all(&dir);
}
