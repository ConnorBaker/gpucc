//! Tests for AdvSIMD/NEON (AArch64), SSE..SSE4.1 + VEX AVX/AVX2/FMA3 (x86-64), and
//! DWARF `.eh_frame` generation from `.cfi_*` directives — including tool-free structural
//! verification, `readelf --debug-dump=frames` validation, live NEON execution, and live
//! C++ exception unwinding across hand-written assembly frames.

mod common;

use std::process::Command;

use common::*;
use gpucc_as::{Arch, assemble, assemble_module};
use gpucc_ehframe::{CfaInstruction, parse_eh_frame};

fn parse(src: &str, arch: Arch) -> Obj {
    let bytes = assemble(src, arch).unwrap_or_else(|e| panic!("assembly failed for `{src}`:\n{e}"));
    parse_elf(&bytes).expect("valid ELF64 ET_REL")
}

fn sec<'a>(o: &'a Obj, name: &str) -> &'a Sec {
    o.sections.iter().find(|s| s.name == name).unwrap_or_else(|| panic!("missing section `{name}`"))
}

#[test]
fn aarch64_neon_rejected_operands_and_differential_traps() {
    let invalid = [
        // Out-of-bounds lane indices.
        "dup v0.16b, v1.b[16]",
        "dup v0.8h, v1.h[8]",
        "dup v0.4s, v1.s[4]",
        "dup v0.2d, v1.d[2]",
        "fmla v0.4s, v1.4s, v2.s[4]",
        "fmla v0.2d, v1.2d, v2.d[2]",
        "umov w0, v1.s[4]",
        "ins v0.b[16], w0",
        // Arrangement mismatches & reserved .1d on vector arithmetic.
        "add v0.16b, v1.8b, v2.16b",
        "add v0.1d, v1.1d, v2.1d",
        "dup v0.1d, x0",
        "and v0.4s, v1.4s, v2.4s",
        "fmla v0.4s, v1.2s, v2.4s",
        "fmla v0.4s, v1.4s, v2.d[0]",
        "fadd v0.8h, v1.8h, v2.8h",
        // 16-bit indexed multiply restricts Rm to v0..v15.
        "mul v0.8h, v1.8h, v16.h[0]",
        "mla v0.4h, v1.4h, v20.h[2]",
        // Invalid shift amounts.
        "shl v0.8b, v1.8b, #8",
        "sshr v0.4s, v1.4s, #0",
        "ushr v0.4s, v1.4s, #33",
        "ushll v0.8h, v1.8b, #8",
        // Invalid comparisons (cmhi/cmhs have no #0 immediate form; #1 is invalid).
        "cmhi v0.16b, v1.16b, #0",
        "cmhs v0.4s, v1.4s, #0",
        "cmeq v0.16b, v1.16b, #1",
        "fcmeq v0.4s, v1.4s, #1.0",
        // Invalid movi masks / structure load-store lists and post-index byte counts.
        "movi v0.2d, #0x1234",
        "ld1 {v0.16b}, [x0], #8",
        "ld1 {v0.16b, v1.16b}, [x0], #16",
        "ld1 {v0.16b, v2.16b}, [x0]",
        "ld1 {v0.16b}, [x0], sp",
        "ld2 {v0.16b}, [x0]",
        "ld4 {v0.16b, v1.16b}, [x0]",
    ];
    for bad in invalid {
        assert!(assemble(bad, Arch::Aarch64).is_err(), "`{bad}` must be rejected");
    }

    if let Some(tool) = gnu_as(Arch::Aarch64) {
        let dir = scratch("neon-invalid");
        for (idx, bad) in invalid.iter().enumerate() {
            assert!(
                run_gnu_as(&tool, &dir, &format!("bad_{idx}"), &format!("{bad}\n")).is_err(),
                "GNU as unexpectedly accepted `{bad}`"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn x86_64_simd_vex_2byte_vs_3byte_and_rejected_operands() {
    let src = "\
        vzeroupper
        vmovaps %xmm0, %xmm1
        vmovaps %xmm8, %xmm1
        vmovaps %xmm1, %xmm8
        vmovdqa %ymm12, %ymm3
        vaddps %ymm1, %ymm8, %ymm2
        vaddps %ymm8, %ymm1, %ymm2
        pextrw $2, %xmm0, %eax
        pextrw $2, %xmm0, (%rdi)
        palignr $4, foo(%rip), %xmm9
        vpalignr $8, foo(%rip), %ymm2, %ymm10
";
    let o = parse(src, Arch::X86_64);
    let text = sec(&o, ".text");
    #[rustfmt::skip]
    let expected: &[u8] = &[
        0xc5, 0xf8, 0x77,                                           // vzeroupper (2-byte VEX)
        0xc5, 0xf8, 0x28, 0xc8,                                     // vmovaps %xmm0, %xmm1 (load op 28)
        0xc5, 0x78, 0x29, 0xc1,                                     // vmovaps %xmm8, %xmm1 (store op 29 -> 2-byte C5!)
        0xc5, 0x78, 0x28, 0xc1,                                     // vmovaps %xmm1, %xmm8 (load op 28 -> 2-byte C5!)
        0xc5, 0x7d, 0x7f, 0xe3,                                     // vmovdqa %ymm12, %ymm3 (store op 7F -> 2-byte C5!)
        0xc5, 0xbc, 0x58, 0xd1,                                     // vaddps %ymm1, %ymm8, %ymm2 (2-byte C5)
        0xc4, 0xc1, 0x74, 0x58, 0xd0,                               // vaddps %ymm8, %ymm1, %ymm2 (3-byte C4: B=1)
        0x66, 0x0f, 0xc5, 0xc0, 0x02,                               // pextrw $2, %xmm0, %eax
        0x66, 0x0f, 0x3a, 0x15, 0x07, 0x02,                         // pextrw $2, %xmm0, (%rdi)
        0x66, 0x44, 0x0f, 0x3a, 0x0f, 0x0d, 0, 0, 0, 0, 0x04,       // palignr $4, foo(%rip), %xmm9
        0xc4, 0x63, 0x6d, 0x0f, 0x15, 0, 0, 0, 0, 0x08,             // vpalignr $8, foo(%rip), %ymm2, %ymm10
    ];
    assert_eq!(text.data, expected);
    // Both RIP-relative displacements precede a 1-byte immediate, so addend is -5.
    assert_eq!(
        text.relocs,
        vec![
            (45, 2, "foo".to_string(), -5),
            (55, 2, "foo".to_string(), -5),
        ]
    );

    let invalid = [
        "vaddps %xmm0, %ymm1, %ymm2",
        "vpaddd %ymm0, %xmm1, %ymm2",
        "addps %ymm0, %ymm1",
        "movdqa %ymm0, %ymm1",
        "vmovss %xmm0, %xmm1",
        "vinserti128 $1, %ymm0, %ymm1, %ymm2",
        "vextracti128 $1, %xmm0, %xmm1",
        "vbroadcastf128 %xmm0, %ymm1",
        "vbroadcastsd (%rdi), %xmm0",
        "movhlps (%rdi), %xmm0",
        "lock paddd %xmm0, (%rdi)",
        "rep vaddps %ymm0, %ymm1, %ymm2",
        "addpsl %xmm0, %xmm1",
        "vaddpsq %ymm0, %ymm1, %ymm2",
    ];
    for bad in invalid {
        assert!(assemble(bad, Arch::X86_64).is_err(), "`{bad}` must be rejected");
    }
    // AVX-512 `%zmm` is out of scope for gpucc-as and rejected with a diagnostic.
    assert!(assemble("vaddps %zmm0, %zmm1, %zmm2", Arch::X86_64).is_err());

    if let Some(tool) = gnu_as(Arch::X86_64) {
        let dir = scratch("x86-simd-diff");
        let gnu = run_gnu_as(&tool, &dir, "ok", src).expect("GNU as valid");
        assert_eq!(signature(&o), signature(&gnu));
        for (idx, bad) in invalid.iter().enumerate() {
            assert!(
                run_gnu_as(&tool, &dir, &format!("bad_{idx}"), &format!("{bad}\n")).is_err(),
                "GNU as unexpectedly accepted `{bad}`"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn eh_frame_cfi_encoding_diagnostics_and_section_control() {
    // 1. AArch64 multi-function module with symbolic & numeric registers and state stack.
    let a64_src = "\
        .text
        .globl a64_leaf
        .type a64_leaf, %function
a64_leaf:
        .cfi_startproc
        add x0, x0, #1
        ret
        .cfi_endproc

        .globl a64_frame
        .type a64_frame, %function
a64_frame:
        .cfi_startproc
        stp x29, x30, [sp, #-32]!
        .cfi_def_cfa_offset 32
        .cfi_offset x29, -32
        .cfi_offset lr, -24
        mov x29, sp
        .cfi_def_cfa_register fp
        stp x19, x20, [sp, #16]
        .cfi_offset 19, -16
        .cfi_offset x20, -8
        .cfi_remember_state
        ldp x19, x20, [sp, #16]
        .cfi_restore x19, x20
        ldp x29, x30, [sp], #32
        .cfi_restore 30
        .cfi_restore 29
        .cfi_def_cfa sp, 0
        ret
        .cfi_restore_state
        brk #1
        .cfi_endproc
";
    let m_a64 = assemble_module(a64_src, Arch::Aarch64).expect("assemble AArch64 CFI");
    let eh_a64 = m_a64.section(".eh_frame").expect(".eh_frame emitted");
    assert_eq!(eh_a64.align, 8);
    assert_eq!(eh_a64.relocs.len(), 2);
    assert_eq!((eh_a64.relocs[0].rtype, eh_a64.relocs[0].addend), (261, 0));
    assert_eq!((eh_a64.relocs[1].rtype, eh_a64.relocs[1].addend), (261, 8));
    assert_eq!(m_a64.reloc_target_name(&eh_a64.relocs[0]), ".text");

    let parsed_a64 = parse_eh_frame(&eh_a64.data, 0, 1)
        .expect("gpucc-ehframe parses emitted AArch64 .eh_frame");
    assert_eq!(parsed_a64.cies.len(), 1);
    assert_eq!(parsed_a64.cies[0].augmentation, "zR");
    assert_eq!(parsed_a64.cies[0].fde_encoding, 0x1b);
    assert_eq!(parsed_a64.fdes.len(), 2);
    assert_eq!(
        (parsed_a64.fdes[0].pc_begin_offset as u64, parsed_a64.fdes[0].pc_range),
        (eh_a64.relocs[0].offset, 8)
    );
    assert_eq!(
        (parsed_a64.fdes[1].pc_begin_offset as u64, parsed_a64.fdes[1].pc_range),
        (eh_a64.relocs[1].offset, 28)
    );
    let decoded =
        CfaInstruction::decode_all(&eh_a64.data[parsed_a64.fdes[1].instructions.clone()], 4, -8)
            .unwrap();
    assert!(decoded.contains(&CfaInstruction::DefCfaOffset(32)));
    assert!(decoded.contains(&CfaInstruction::Offset { reg: 29, cfa_offset: -32 }));
    assert!(decoded.contains(&CfaInstruction::Offset { reg: 30, cfa_offset: -24 }));
    assert!(decoded.contains(&CfaInstruction::DefCfaRegister(29)));
    assert!(decoded.contains(&CfaInstruction::RememberState));
    assert!(decoded.contains(&CfaInstruction::RestoreState));

    // 2. x86-64 module with branch relaxation inside `.cfi_startproc ... .cfi_endproc`.
    let x64_src = "\
        .text
        .globl x64_relaxed
x64_relaxed:
        .cfi_startproc
        pushq %rbp
        .cfi_def_cfa_offset 16
        .cfi_offset %rbp, -16
        movq %rsp, %rbp
        .cfi_def_cfa_register %rbp
        pushq %rbx
        .cfi_offset %rbx, -24
        jne 1f
        .skip 200
1:      popq %rbx
        .cfi_restore %rbx
        popq %rbp
        .cfi_def_cfa %rsp, 8
        ret
        .cfi_endproc
";
    let m_x64 = assemble_module(x64_src, Arch::X86_64).expect("assemble x86-64 CFI");
    let text_len = m_x64.section(".text").unwrap().data.len() as u64;
    let eh_x64 = m_x64.section(".eh_frame").expect(".eh_frame emitted");
    assert_eq!(eh_x64.relocs.len(), 1);
    assert_eq!((eh_x64.relocs[0].rtype, eh_x64.relocs[0].addend), (2, 0));
    let parsed_x64 = parse_eh_frame(&eh_x64.data, 0, 1)
        .expect("gpucc-ehframe parses emitted x86-64 .eh_frame");
    assert_eq!(parsed_x64.fdes.len(), 1);
    assert_eq!(parsed_x64.fdes[0].pc_range, text_len, "FDE range reflects relaxed 6-byte jne");

    // 3. `.cfi_sections .debug_frame` suppresses `.eh_frame`, while `.eh_frame, .debug_frame` keeps it.
    let dbg_only = ".cfi_sections .debug_frame\n.text\n.cfi_startproc\nnop\n.cfi_endproc\n";
    assert!(assemble_module(dbg_only, Arch::Aarch64).unwrap().section(".eh_frame").is_none());
    let none_sec = ".cfi_sections\n.text\n.cfi_startproc\nnop\n.cfi_endproc\n";
    assert!(assemble_module(none_sec, Arch::X86_64).unwrap().section(".eh_frame").is_none());
    let both_sec = ".cfi_sections .debug_frame, .eh_frame\n.text\n.cfi_startproc\nnop\n.cfi_endproc\n";
    assert!(assemble_module(both_sec, Arch::Aarch64).unwrap().section(".eh_frame").is_some());

    // 4. Error diagnostics matching GNU as invariants.
    for (bad, arch) in [
        (".text\n.cfi_startproc\nnop\n", Arch::Aarch64),
        (".text\nnop\n.cfi_endproc\n", Arch::X86_64),
        (".text\n.cfi_startproc\n.cfi_startproc\nnop\n.cfi_endproc\n", Arch::Aarch64),
        (".text\n.cfi_def_cfa_offset 16\nnop\n", Arch::X86_64),
        (".text\n.cfi_offset 29, -16\nnop\n", Arch::Aarch64),
        (".text\n.cfi_startproc\n.cfi_restore_state\n.cfi_endproc\n", Arch::X86_64),
        (".text\n.cfi_startproc\nnop\n.data\n.cfi_endproc\n", Arch::Aarch64),
    ] {
        assert!(assemble(bad, arch).is_err(), "expected error for:\n{bad}");
    }
}

#[test]
fn readelf_decodes_eh_frame_with_zero_warnings() {
    if pure_sandbox() {
        eprintln!("SKIP readelf-eh-frame: GPUCC_PURE_SANDBOX=1");
        return;
    }
    let Some(readelf) = find_on_path("readelf") else {
        eprintln!("SKIP readelf-eh-frame: readelf not on PATH");
        return;
    };
    let dir = scratch("readelf-eh");
    for (arch, file) in [
        (Arch::Aarch64, "programs/gcc_o2.aarch64.s"),
        (Arch::X86_64, "programs/gcc_o2.x86_64.s"),
    ] {
        let src = std::fs::read_to_string(corpus_path(file)).expect("read corpus program");
        let obj_path = dir.join(format!("{arch:?}.o"));
        std::fs::write(&obj_path, assemble(&src, arch).expect("assemble program")).unwrap();
        let out = Command::new(&readelf)
            .args(["-W", "--debug-dump=frames"])
            .arg(&obj_path)
            .output()
            .expect("run readelf");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "readelf failed:\n{stderr}");
        assert!(stderr.trim().is_empty(), "readelf emitted warnings on stderr:\n{stderr}");
        assert!(
            !stdout.to_ascii_lowercase().contains("warning"),
            "readelf emitted warning in stdout:\n{stdout}"
        );
        assert!(stdout.contains("CIE") && stdout.contains("FDE"), "missing CIE/FDE:\n{stdout}");
        assert!(stdout.contains("\"zR\""), "expected zR augmentation:\n{stdout}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn live_aarch64_cpp_exception_unwinds_through_assembled_cfi_frame() {
    if pure_sandbox() {
        eprintln!("SKIP live-cfi-unwind: GPUCC_PURE_SANDBOX=1");
        return;
    }
    if !cfg!(all(target_arch = "aarch64", target_os = "linux")) {
        eprintln!("SKIP live-cfi-unwind: host is not aarch64 Linux");
        return;
    }
    let Some(gxx) = find_on_path("g++").or_else(|| find_on_path("c++")) else {
        eprintln!("SKIP live-cfi-unwind: no g++/c++ on PATH");
        return;
    };

    // Two nested hand-written AArch64 assembly frames that save/clobber callee-saved GPRs
    // (x19..x22) and FPRs (d8..d9), calling back into a C++ function that throws.
    let asm_src = r#"
        .text
        .p2align 2
        .globl asm_inner_bridge
        .type asm_inner_bridge, %function
asm_inner_bridge:
        .cfi_startproc
        stp     x29, x30, [sp, #-48]!
        .cfi_def_cfa_offset 48
        .cfi_offset x29, -48
        .cfi_offset x30, -40
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        .cfi_offset 19, -32
        .cfi_offset 20, -24
        stp     d8, d9, [sp, #32]
        .cfi_offset d8, -16
        .cfi_offset 73, -8
        // Deliberately clobber callee-saved registers before calling the throwing function;
        // the unwinder must restore all of them from the stack slots described by `.eh_frame`.
        mov     x19, #0x1111
        mov     x20, #0x2222
        fmov    d8, #-1.5
        fmov    d9, #-2.5
        mov     x9, x0
        mov     x0, x1
        blr     x9
        ldp     d8, d9, [sp, #32]
        .cfi_restore d8, d9
        ldp     x19, x20, [sp, #16]
        .cfi_restore x19, x20
        ldp     x29, x30, [sp], #48
        .cfi_restore x29, x30
        .cfi_def_cfa_offset 0
        ret
        .cfi_endproc
        .size asm_inner_bridge, .-asm_inner_bridge

        .globl asm_outer_bridge
        .type asm_outer_bridge, %function
asm_outer_bridge:
        .cfi_startproc
        stp     x29, x30, [sp, #-32]!
        .cfi_def_cfa_offset 32
        .cfi_offset fp, -32
        .cfi_offset lr, -24
        mov     x29, sp
        .cfi_def_cfa_register fp
        stp     x21, x22, [sp, #16]
        .cfi_offset x21, -16
        .cfi_offset x22, -8
        mov     x21, #0x3333
        mov     x22, #0x4444
        bl      asm_inner_bridge
        ldp     x21, x22, [sp, #16]
        .cfi_restore x21, x22
        ldp     x29, x30, [sp], #32
        .cfi_def_cfa sp, 0
        .cfi_restore fp, lr
        ret
        .cfi_endproc
        .size asm_outer_bridge, .-asm_outer_bridge
"#;

    let cpp_src = r#"
#include <cstdint>
#include <cstdio>

extern "C" int asm_outer_bridge(int (*fn)(int), int arg);

struct Payload {
    int value;
};

static int dtor_runs = 0;

struct Guard {
    ~Guard() { dtor_runs += 1; }
};

static int throwing_callback(int x) {
    Guard g;
    if (x > 0) {
        throw Payload{x * 3};
    }
    return x + 10;
}

int main() {
    // 1. Non-throwing return path through both assembly frames.
    if (asm_outer_bridge(throwing_callback, -5) != 5 || dtor_runs != 1) {
        std::printf("FAIL normal path\n");
        return 1;
    }

    // 2. Pin callee-saved x19..x22 and d8..d9 in the caller and verify unwinding restores them.
    register uint64_t r19 __asm__("x19") = 0xdeadbeef19191919ULL;
    register uint64_t r20 __asm__("x20") = 0xdeadbeef20202020ULL;
    register uint64_t r21 __asm__("x21") = 0xdeadbeef21212121ULL;
    register uint64_t r22 __asm__("x22") = 0xdeadbeef22222222ULL;
    register double f8 __asm__("d8") = 42.25;
    register double f9 __asm__("d9") = 99.75;
    __asm__ volatile("" : "+r"(r19), "+r"(r20), "+r"(r21), "+r"(r22), "+w"(f8), "+w"(f9));

    int caught = 0;
    try {
        Guard outer_guard;
        caught = asm_outer_bridge(throwing_callback, 14);
    } catch (const Payload& p) {
        caught = p.value;
    }

    __asm__ volatile("" : "+r"(r19), "+r"(r20), "+r"(r21), "+r"(r22), "+w"(f8), "+w"(f9));

    if (caught != 42 || dtor_runs != 3) {
        std::printf("FAIL catch %d dtors %d\n", caught, dtor_runs);
        return 1;
    }
    if (r19 != 0xdeadbeef19191919ULL || r20 != 0xdeadbeef20202020ULL ||
        r21 != 0xdeadbeef21212121ULL || r22 != 0xdeadbeef22222222ULL ||
        f8 != 42.25 || f9 != 99.75) {
        std::printf("FAIL callee-save restore %llx %llx %llx %llx %f %f\n",
            (unsigned long long)r19, (unsigned long long)r20,
            (unsigned long long)r21, (unsigned long long)r22, f8, f9);
        return 1;
    }
    std::printf("UNWIND_OK %d\n", caught);
    return 0;
}
"#;

    let dir = scratch("live-cfi-unwind");
    let obj = dir.join("bridge.o");
    let cpp = dir.join("main.cpp");
    let exe = dir.join("unwind_test");
    std::fs::write(&obj, assemble(asm_src, Arch::Aarch64).expect("assemble bridge")).unwrap();
    std::fs::write(&cpp, cpp_src).unwrap();

    let link = Command::new(&gxx)
        .args(["-O2", "-fPIE", "-pie", "-o"])
        .arg(&exe)
        .arg(&cpp)
        .arg(&obj)
        .output()
        .expect("invoke g++");
    assert!(
        link.status.success(),
        "g++ link failed:\n{}",
        String::from_utf8_lossy(&link.stderr)
    );
    let run = Command::new(&exe).output().expect("run unwind_test");
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(
        run.status.success() && stdout.trim() == "UNWIND_OK 42",
        "unwind test failed: {:?}\nstdout: {stdout}\nstderr: {}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn live_aarch64_neon_vector_kernel_execution() {
    if pure_sandbox() {
        eprintln!("SKIP live-neon: GPUCC_PURE_SANDBOX=1");
        return;
    }
    if !cfg!(all(target_arch = "aarch64", target_os = "linux")) {
        eprintln!("SKIP live-neon: host is not aarch64 Linux");
        return;
    }
    let Some(cc) = find_on_path("gcc").or_else(|| find_on_path("cc")) else {
        eprintln!("SKIP live-neon: no gcc/cc on PATH");
        return;
    };

    // Hand-written NEON kernel exercising ld1, fmla (lane-indexed + vector), fcvtzs, addv,
    // tbl, movi, and st1.
    let asm_src = r#"
        .text
        .p2align 2
        .globl neon_fma_dot4
        .type neon_fma_dot4, %function
// int32_t neon_fma_dot4(const float *a, const float *b, float scale, int32_t *out_lanes)
// Computes out_lanes[i] = int32(a[i] + b[i] * scale), returns sum(out_lanes[0..3]).
neon_fma_dot4:
        .cfi_startproc
        // s0 holds `scale` per AAPCS64; v0.s[0] is scale.
        mov     v4.16b, v0.16b
        ld1     {v1.4s}, [x0]
        ld1     {v2.4s}, [x1]
        fmla    v1.4s, v2.4s, v4.s[0]
        fcvtzs  v3.4s, v1.4s
        st1     {v3.4s}, [x2]
        addv    s5, v3.4s
        umov    w0, v5.s[0]
        ret
        .cfi_endproc
        .size neon_fma_dot4, .-neon_fma_dot4

        .globl neon_byte_permute_sum
        .type neon_byte_permute_sum, %function
// uint32_t neon_byte_permute_sum(const uint8_t *tbl16, const uint8_t *idx16, uint8_t *dst16)
neon_byte_permute_sum:
        .cfi_startproc
        ld1     {v0.16b}, [x0]
        ld1     {v1.16b}, [x1]
        tbl     v2.16b, {v0.16b}, v1.16b
        movi    v3.16b, #1
        add     v2.16b, v2.16b, v3.16b
        st1     {v2.16b}, [x2]
        uaddlv  h4, v2.16b
        umov    w0, v4.h[0]
        ret
        .cfi_endproc
        .size neon_byte_permute_sum, .-neon_byte_permute_sum
"#;

    let c_src = r#"
#include <stdint.h>
#include <stdio.h>

extern int32_t neon_fma_dot4(const float *a, const float *b, float scale, int32_t *out_lanes);
extern uint32_t neon_byte_permute_sum(const uint8_t *tbl16, const uint8_t *idx16, uint8_t *dst16);

int main(void) {
    float a[4] = {10.0f, 20.0f, 30.0f, 40.0f};
    float b[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    int32_t lanes[4] = {0};
    int32_t sum = neon_fma_dot4(a, b, 5.0f, lanes);
    // Expected lanes: 15, 30, 45, 60 -> sum = 150.
    if (lanes[0] != 15 || lanes[1] != 30 || lanes[2] != 45 || lanes[3] != 60 || sum != 150) {
        printf("FAIL fma %d %d %d %d sum=%d\n", lanes[0], lanes[1], lanes[2], lanes[3], sum);
        return 1;
    }

    uint8_t tbl[16];
    uint8_t idx[16];
    uint8_t dst[16];
    for (int i = 0; i < 16; i++) {
        tbl[i] = (uint8_t)(i * 10);
        idx[i] = (uint8_t)(15 - i);
    }
    uint32_t bsum = neon_byte_permute_sum(tbl, idx, dst);
    // dst[i] = (15 - i) * 10 + 1; sum_{i=0..15} = 10 * 120 + 16 = 1216.
    if (dst[0] != 151 || dst[15] != 1 || bsum != 1216) {
        printf("FAIL tbl dst0=%u dst15=%u bsum=%u\n", dst[0], dst[15], bsum);
        return 1;
    }
    printf("NEON_OK %d %u\n", sum, bsum);
    return 0;
}
"#;

    let dir = scratch("live-neon");
    let obj = dir.join("neon.o");
    let c = dir.join("main.c");
    let exe = dir.join("neon_test");
    std::fs::write(&obj, assemble(asm_src, Arch::Aarch64).expect("assemble neon")).unwrap();
    std::fs::write(&c, c_src).unwrap();
    let link = Command::new(&cc).args(["-O2", "-o"]).arg(&exe).arg(&c).arg(&obj).output().unwrap();
    assert!(link.status.success(), "gcc link failed:\n{}", String::from_utf8_lossy(&link.stderr));
    let run = Command::new(&exe).output().unwrap();
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(run.status.success() && stdout.trim() == "NEON_OK 150 1216", "stdout: {stdout}");
    let _ = std::fs::remove_dir_all(&dir);
}
