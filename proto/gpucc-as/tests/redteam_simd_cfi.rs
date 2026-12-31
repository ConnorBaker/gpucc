//! Adversarial red-team regression suite for x86-64 SSE..SSE4.1 + VEX AVX/AVX2/FMA3,
//! AArch64 AdvSIMD/NEON, and DWARF `.cfi_*` / `.eh_frame` generation across five traps:
//!
//! 1. x86-64 legacy SSE & VEX `%rip`-relative + trailing `imm8` relocation addends (`-5` vs `-4`).
//! 2. x86-64 AT&T 3-/4-operand VEX high-register asymmetry, SIB traps, `cmpsd`, and 2-byte VEX
//!    store-opcode swaps (`vmovq`, `vmovss`, `vmovsd`).
//! 3. AArch64 NEON 16-bit indexed 4-bit `Rm` (`v0..v15`) restriction, lane/shift/widening/narrowing
//!    bounds, register-list wrap-around vs invalid single-reg ranges, integer `#0` vs `#0.0`
//!    rejection, scalar `rev64`, `fmov Xd, vN.d[1]`, scalar `fmaxp`..`fminnmp`, and fixed-point
//!    vector `fcvtzs`..`ucvtf`.
//! 4. x86-64 branch relaxation (including cascading relaxation) inside `.cfi_startproc` with
//!    post-relaxation `DW_CFA_advance_loc*` verification against `readelf --debug-dump=frames-interp`.
//! 5. Multi-section & COMDAT `.cfi_startproc` + PIC (`0x9b`/`0x1b`) and non-PIC (`0x03`/`0x00`)
//!    `.cfi_personality` / `.cfi_lsda` + `.cfi_b_key_frame` ordering & CFI register validation.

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

fn words(data: &[u8]) -> Vec<u32> {
    data.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

#[test]
fn trap1_x86_64_simd_rip_relative_trailing_imm8_addends() {
    let src = "\
        .text
        pshufd $0x1b, foo(%rip), %xmm1
        vpshufd $0x1b, foo(%rip), %ymm9
        vshufps $0xe4, foo(%rip), %ymm10, %ymm11
        vinserti128 $1, foo(%rip), %ymm12, %ymm13
        vpalignr $4, foo(%rip), %ymm14, %ymm15
        vcmpps $1, foo(%rip), %ymm2, %ymm3
        palignr $4, foo(%rip), %xmm5
        pinsrd $2, foo(%rip), %xmm6
        cmpsd $2, foo(%rip), %xmm4
        vcmpltps foo(%rip), %ymm2, %ymm3
        vextracti128 $1, %ymm14, foo(%rip)
        vfmadd231ps foo(%rip), %ymm14, %ymm15
";
    let o = parse(src, Arch::X86_64);
    let text = sec(&o, ".text");
    #[rustfmt::skip]
    let expected_bytes: &[u8] = &[
        0x66, 0x0f, 0x70, 0x0d, 0, 0, 0, 0, 0x1b,                   // 0..9   pshufd (disp @ 4)
        0xc5, 0x7d, 0x70, 0x0d, 0, 0, 0, 0, 0x1b,                   // 9..18  vpshufd (disp @ 13)
        0xc5, 0x2c, 0xc6, 0x1d, 0, 0, 0, 0, 0xe4,                   // 18..27 vshufps (disp @ 22)
        0xc4, 0x63, 0x1d, 0x38, 0x2d, 0, 0, 0, 0, 0x01,             // 27..37 vinserti128 (disp @ 32)
        0xc4, 0x63, 0x0d, 0x0f, 0x3d, 0, 0, 0, 0, 0x04,             // 37..47 vpalignr (disp @ 42)
        0xc5, 0xec, 0xc2, 0x1d, 0, 0, 0, 0, 0x01,                   // 47..56 vcmpps (disp @ 51)
        0x66, 0x0f, 0x3a, 0x0f, 0x2d, 0, 0, 0, 0, 0x04,             // 56..66 palignr (disp @ 61)
        0x66, 0x0f, 0x3a, 0x22, 0x35, 0, 0, 0, 0, 0x02,             // 66..76 pinsrd (disp @ 71)
        0xf2, 0x0f, 0xc2, 0x25, 0, 0, 0, 0, 0x02,                   // 76..85 cmpsd (disp @ 80)
        0xc5, 0xec, 0xc2, 0x1d, 0, 0, 0, 0, 0x01,                   // 85..94 vcmpltps (disp @ 89)
        0xc4, 0x63, 0x7d, 0x39, 0x35, 0, 0, 0, 0, 0x01,             // 94..104 vextracti128 (disp @ 99)
        0xc4, 0x62, 0x0d, 0xb8, 0x3d, 0, 0, 0, 0,                   // 104..113 vfmadd231ps (disp @ 109, no imm8 -> -4!)
    ];
    assert_eq!(text.data, expected_bytes);

    let f = || "foo".to_string();
    assert_eq!(
        text.relocs,
        vec![
            (4, 2, f(), -5),
            (13, 2, f(), -5),
            (22, 2, f(), -5),
            (32, 2, f(), -5),
            (42, 2, f(), -5),
            (51, 2, f(), -5),
            (61, 2, f(), -5),
            (71, 2, f(), -5),
            (80, 2, f(), -5),
            (89, 2, f(), -5),
            (99, 2, f(), -5),
            (109, 2, f(), -4),
        ]
    );

    if let Some(tool) = gnu_as(Arch::X86_64) {
        let dir = scratch("redteam-trap1");
        let gnu = run_gnu_as(&tool, &dir, "trap1", src).expect("GNU as trap1");
        assert_eq!(signature(&o), signature(&gnu));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn trap2_x86_64_vex_high_reg_asymmetry_sib_and_2byte_swaps() {
    let src = "\
        .text
        vsubps %ymm13, %ymm11, %ymm9
        vfmadd231ps (%r13), %ymm14, %ymm15
        vfmadd213pd (%r12), %xmm9, %xmm10
        vfmadd132ps 0x40(%rbp,%r14,8), %ymm11, %ymm13
        vinserti128 $1, %xmm12, %ymm13, %ymm14
        vextracti128 $1, %ymm14, (%r13)
        vperm2i128 $0x21, %ymm9, %ymm11, %ymm13
        vpermd %ymm9, %ymm11, %ymm13
        vpermd (%r13), %ymm11, %ymm13
        vpsllvd %ymm9, %ymm11, %ymm13
        vpslld $5, %ymm11, %ymm13
        vpslld $5, %ymm3, %ymm13
        vmovq %xmm9, %xmm2
        vmovq %xmm2, %xmm9
        vmovss %xmm9, %xmm11, %xmm2
        vmovsd %xmm9, %xmm11, %xmm2
        cmpsd $5, %xmm9, %xmm2
        cmpsd
        repz cmpsd
";
    let o = parse(src, Arch::X86_64);
    let text = sec(&o, ".text");
    #[rustfmt::skip]
    let expected: &[u8] = &[
        0xc4, 0x41, 0x24, 0x5c, 0xcd,                   // vsubps %ymm13, %ymm11, %ymm9
        0xc4, 0x42, 0x0d, 0xb8, 0x7d, 0x00,             // vfmadd231ps (%r13), %ymm14, %ymm15
        0xc4, 0x42, 0xb1, 0xa8, 0x14, 0x24,             // vfmadd213pd (%r12), %xmm9, %xmm10
        0xc4, 0x22, 0x25, 0x98, 0x6c, 0xf5, 0x40,       // vfmadd132ps 0x40(%rbp,%r14,8), %ymm11, %ymm13
        0xc4, 0x43, 0x15, 0x38, 0xf4, 0x01,             // vinserti128 $1, %xmm12, %ymm13, %ymm14
        0xc4, 0x43, 0x7d, 0x39, 0x75, 0x00, 0x01,       // vextracti128 $1, %ymm14, (%r13)
        0xc4, 0x43, 0x25, 0x46, 0xe9, 0x21,             // vperm2i128 $0x21, %ymm9, %ymm11, %ymm13
        0xc4, 0x42, 0x25, 0x36, 0xe9,                   // vpermd %ymm9, %ymm11, %ymm13 (table=%ymm9, idx=%ymm11)
        0xc4, 0x42, 0x25, 0x36, 0x6d, 0x00,             // vpermd (%r13), %ymm11, %ymm13
        0xc4, 0x42, 0x25, 0x47, 0xe9,                   // vpsllvd %ymm9, %ymm11, %ymm13
        0xc4, 0xc1, 0x15, 0x72, 0xf3, 0x05,             // vpslld $5, %ymm11, %ymm13 (vvvv=dst %ymm13)
        0xc5, 0x95, 0x72, 0xf3, 0x05,                   // vpslld $5, %ymm3, %ymm13 (2-byte VEX C5!)
        0xc5, 0x79, 0xd6, 0xca,                         // vmovq %xmm9, %xmm2 (2-byte VEX store 66 0F D6!)
        0xc5, 0x7a, 0x7e, 0xca,                         // vmovq %xmm2, %xmm9 (2-byte VEX load F3 0F 7E!)
        0xc5, 0x22, 0x11, 0xca,                         // vmovss %xmm9, %xmm11, %xmm2 (2-byte VEX store F3 0F 11!)
        0xc5, 0x23, 0x11, 0xca,                         // vmovsd %xmm9, %xmm11, %xmm2 (2-byte VEX store F2 0F 11!)
        0xf2, 0x41, 0x0f, 0xc2, 0xd1, 0x05,             // cmpsd $5, %xmm9, %xmm2
        0xa7,                                           // cmpsd (0-op string compare)
        0xf3, 0xa7,                                     // repz cmpsd
    ];
    assert_eq!(text.data, expected);

    // Invalid arities and prefixes must be rejected cleanly without panicking.
    for bad in [
        "vshufps",
        "vshufps $1, %xmm0, %xmm1",
        "vshufps $1, %xmm0, %xmm1, %xmm2, %xmm3",
        "vcmpps $1, %ymm0, %ymm1",
        "vpalignr $4, %ymm0, %ymm1",
        "vperm2i128 $1, %ymm0, %ymm1",
        "rep cmpsd $2, %xmm0, %xmm1",
    ] {
        assert!(assemble(bad, Arch::X86_64).is_err(), "`{bad}` must be rejected");
    }

    if let Some(tool) = gnu_as(Arch::X86_64) {
        let dir = scratch("redteam-trap2");
        let gnu = run_gnu_as(&tool, &dir, "trap2", src).expect("GNU as trap2");
        assert_eq!(signature(&o), signature(&gnu));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn trap3_aarch64_neon_4bit_rm_bounds_ranges_and_zero_imm() {
    let valid_src = "\
        .text
        mul v0.8h, v1.8h, v15.h[7]
        mla v0.4h, v1.4h, v15.h[3]
        mls v2.8h, v3.8h, v14.h[5]
        sqdmulh v4.8h, v5.8h, v15.h[6]
        sqrdmulh v6.4h, v7.4h, v13.h[1]
        mul v0.4s, v1.4s, v31.s[3]
        fmla v0.2d, v1.2d, v31.d[1]
        ushll v0.4s, v1.4h, #0
        ushll2 v0.4s, v1.8h, #15
        xtn v0.8b, v1.8h
        xtn2 v0.16b, v1.8h
        shrn v0.8b, v1.8h, #8
        shrn2 v0.16b, v1.8h, #8
        ld1 {v31.16b, v0.16b}, [x0]
        tbl v0.16b, {v31.16b, v0.16b}, v4.16b
        cmeq v0.4s, v1.4s, #0 - 0
        fcmeq v0.4s, v1.4s, #0.0
        fcmeq v0.4s, v1.4s, #0
        rev64 x0, x1
        fmov x9, v31.d[1]
        fmov v31.d[1], x9
        fmaxp s1, v9.2s
        fminp d1, v9.2d
        fmaxnmp s1, v9.2s
        fminnmp d1, v9.2d
        fcvtzs v1.4s, v9.4s, #32
        fcvtzu v1.2d, v9.2d, #64
        scvtf v1.2s, v9.2s, #1
        ucvtf v1.4s, v9.4s, #16
";
    let o = parse(valid_src, Arch::Aarch64);
    assert_eq!(
        words(&sec(&o, ".text").data),
        [
            0x4f7f_8820, // mul v0.8h, v1.8h, v15.h[7]
            0x2f7f_0020, // mla v0.4h, v1.4h, v15.h[3]
            0x6f5e_4862, // mls v2.8h, v3.8h, v14.h[5]
            0x4f6f_c8a4, // sqdmulh v4.8h, v5.8h, v15.h[6]
            0x0f5d_d0e6, // sqrdmulh v6.4h, v7.4h, v13.h[1]
            0x4fbf_8820, // mul v0.4s, v1.4s, v31.s[3]
            0x4fdf_1820, // fmla v0.2d, v1.2d, v31.d[1]
            0x2f10_a420, // ushll v0.4s, v1.4h, #0
            0x6f1f_a420, // ushll2 v0.4s, v1.8h, #15
            0x0e21_2820, // xtn v0.8b, v1.8h
            0x4e21_2820, // xtn2 v0.16b, v1.8h
            0x0f08_8420, // shrn v0.8b, v1.8h, #8
            0x4f08_8420, // shrn2 v0.16b, v1.8h, #8
            0x4c40_a01f, // ld1 {v31.16b, v0.16b}, [x0]
            0x4e04_23e0, // tbl v0.16b, {v31.16b, v0.16b}, v4.16b
            0x4ea0_9820, // cmeq v0.4s, v1.4s, #0
            0x4ea0_d820, // fcmeq v0.4s, v1.4s, #0.0
            0x4ea0_d820, // fcmeq v0.4s, v1.4s, #0.0
            0xdac0_0c20, // rev x0, x1
            0x9eae_03e9, // fmov x9, v31.d[1]
            0x9eaf_013f, // fmov v31.d[1], x9
            0x7e30_f921, // fmaxp s1, v9.2s
            0x7ef0_f921, // fminp d1, v9.2d
            0x7e30_c921, // fmaxnmp s1, v9.2s
            0x7ef0_c921, // fminnmp d1, v9.2d
            0x4f20_fd21, // fcvtzs v1.4s, v9.4s, #32
            0x6f40_fd21, // fcvtzu v1.2d, v9.2d, #64
            0x0f3f_e521, // scvtf v1.2s, v9.2s, #1
            0x6f30_e521, // ucvtf v1.4s, v9.4s, #16
        ]
    );

    let invalid = [
        // 4-bit Rm restriction (`v0..v15`) for 16-bit halfword indexed multiply family.
        "mul v0.8h, v1.8h, v16.h[3]",
        "mla v0.8h, v1.8h, v16.h[3]",
        "mls v0.4h, v1.4h, v31.h[7]",
        "sqdmulh v0.8h, v1.8h, v16.h[1]",
        "sqrdmulh v0.4h, v1.4h, v17.h[0]",
        // Out-of-bounds lane indices.
        "dup v0.4s, v1.s[4]",
        "fmla v0.2d, v1.2d, v2.d[2]",
        "ins v0.b[16], w0",
        // Shift immediate bounds.
        "shl v0.4s, v1.4s, #32",
        "sshr v0.4s, v1.4s, #0",
        "sshr v0.4s, v1.4s, #33",
        "fcvtzs v1.4s, v9.4s, #0",
        "fcvtzs v1.4s, v9.4s, #33",
        "fcvtzs v1.2d, v9.2d, #65",
        // Widening / narrowing `2`-suffix mismatches.
        "ushll v0.4s, v1.8h, #0",
        "ushll2 v0.4s, v1.4h, #0",
        "xtn v0.16b, v1.8h",
        "xtn2 v0.8b, v1.8h",
        "shrn v0.16b, v1.8h, #1",
        "umull v0.4s, v1.8h, v2.8h",
        // Non-consecutive register lists and single-register `vA - vA` ranges.
        "ld1 {v0.16b, v2.16b}, [x0]",
        "tbl v0.16b, {v31.16b, v1.16b}, v4.16b",
        "ld1 {v0.16b - v0.16b}, [x0]",
        "st1 {v5.4s - v5.4s}, [x0]",
        "ld1r {v0.16b - v0.16b}, [x0]",
        "tbl v0.16b, {v0.16b - v0.16b}, v1.16b",
        "tbx v0.16b, {v2.16b - v2.16b}, v1.16b",
        // Integer comparisons reject `#0.0`; FP comparisons reject `#0 - 0` and `#-0.0`.
        "cmeq v0.4s, v1.4s, #0.0",
        "cmgt v0.16b, v1.16b, #0.0",
        "cmle v0.2d, v1.2d, #0.0",
        "fcmeq v0.4s, v1.4s, #0 - 0",
        "fcmeq v0.4s, v1.4s, #-0.0",
        // Scalar `rev64` and high-half `fmov` bounds.
        "rev64 w0, w1",
        "fmov x0, v1.d[0]",
        "fmov v1.d[0], x0",
        "fmov w0, v1.d[1]",
        "fmov sp, v1.d[1]",
    ];
    for bad in invalid {
        assert!(assemble(bad, Arch::Aarch64).is_err(), "`{bad}` must be rejected");
    }

    if let Some(tool) = gnu_as(Arch::Aarch64) {
        let dir = scratch("redteam-trap3");
        let gnu = run_gnu_as(&tool, &dir, "ok", valid_src).expect("GNU as valid NEON");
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
fn trap4_x86_64_branch_relaxation_inside_cfi_startproc() {
    // Cascading forward branches: `je 2f` relaxes from 2 -> 6 bytes across 200 NOPs, which
    // also pushes `je 1f` (originally 2 + 125 = 127 bytes!) to 6 + 125 = 131 bytes so both
    // branches relax to 6 bytes and shift every subsequent `.cfi_*` PC!
    let src = "\
        .text
        .globl relax_cfi_fn
        .type relax_cfi_fn, @function
relax_cfi_fn:
        .cfi_startproc
        pushq %rbp
        .cfi_def_cfa_offset 16
        .cfi_offset %rbp, -16
        je 1f
        je 2f
        .rept 125
        nop
        .endr
1:      pushq %rbx
        .cfi_adjust_cfa_offset 8
        .cfi_offset %rbx, -24
        .rept 75
        nop
        .endr
2:      popq %rbx
        .cfi_adjust_cfa_offset -8
        .cfi_restore %rbx
        popq %rbp
        .cfi_def_cfa_offset 8
        .cfi_restore %rbp
        ret
        .cfi_endproc
";
    let m = assemble_module(src, Arch::X86_64).expect("assemble relaxed CFI");
    let text = m.section(".text").unwrap();
    // Byte layout:
    // 0: pushq %rbp (1) -> PC 1
    // 1..7: je 1f (relaxed 6 bytes)
    // 7..13: je 2f (relaxed 6 bytes)
    // 13..138: 125 nops
    // 138: pushq %rbx (1) -> PC 139
    // 139..214: 75 nops
    // 214: popq %rbx (1) -> PC 215
    // 215: popq %rbp (1) -> PC 216
    // 216: ret (1) -> end 217
    assert_eq!(text.data.len(), 217);
    let eh = m.section(".eh_frame").expect(".eh_frame");
    let parsed = parse_eh_frame(&eh.data, 0, 1).expect("parse .eh_frame");
    assert_eq!(parsed.fdes.len(), 1);
    assert_eq!(parsed.fdes[0].pc_range, 217);
    let mut insns = CfaInstruction::decode_all(&eh.data[parsed.fdes[0].instructions.clone()], 1, -8)
        .expect("decode CFA stream");
    while insns.last() == Some(&CfaInstruction::Nop) {
        insns.pop();
    }
    assert_eq!(
        insns,
        vec![
            CfaInstruction::AdvanceLoc(1),
            CfaInstruction::DefCfaOffset(16),
            CfaInstruction::Offset { reg: 6, cfa_offset: -16 },
            CfaInstruction::AdvanceLoc(138),
            CfaInstruction::DefCfaOffset(24),
            CfaInstruction::Offset { reg: 3, cfa_offset: -24 },
            CfaInstruction::AdvanceLoc(76),
            CfaInstruction::DefCfaOffset(16),
            CfaInstruction::Restore(3),
            CfaInstruction::AdvanceLoc(1),
            CfaInstruction::DefCfaOffset(8),
            CfaInstruction::Restore(6),
        ]
    );

    if !pure_sandbox()
        && let (Some(gas), Some(readelf)) = (gnu_as(Arch::X86_64), find_on_path("readelf"))
    {
        let dir = scratch("redteam-trap4");
        let gas_s = dir.join("gas.s");
        let gas_o = dir.join("gas.o");
        let gpu_o = dir.join("gpu.o");
        std::fs::write(&gas_s, src).unwrap();
        assert!(Command::new(&gas).arg("-o").arg(&gas_o).arg(&gas_s).status().unwrap().success());
        std::fs::write(&gpu_o, m.to_elf()).unwrap();

        let dump = |p: &std::path::Path| -> String {
            let out = Command::new(&readelf)
                .args(["-W", "--debug-dump=frames-interp"])
                .arg(p)
                .output()
                .expect("run readelf");
            assert!(out.status.success());
            assert!(out.stderr.is_empty(), "readelf warnings: {}", String::from_utf8_lossy(&out.stderr));
            String::from_utf8_lossy(&out.stdout).into_owned()
        };
        assert_eq!(dump(&gpu_o), dump(&gas_o), "frames-interp table differs from GNU as");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn trap5_multi_section_comdat_personality_lsda_and_cfi_reg_validation() {
    let src = "\
        .text
        .globl fn_main
        .type fn_main, @function
fn_main:
        .cfi_startproc
        .cfi_personality 0x9b, DW.ref.__gxx_personality_v0
        .cfi_lsda 0x1b, .LLSDA0
        pushq %rbp
        .cfi_def_cfa_offset 16
        .cfi_offset %rbp, -16
        popq %rbp
        .cfi_def_cfa_offset 8
        ret
        .cfi_endproc

        .section .gcc_except_table,\"a\",@progbits
.LLSDA0:
        .byte 0xff

        .section .data.DW.ref.__gxx_personality_v0,\"awG\",@progbits,DW.ref.__gxx_personality_v0,comdat
        .p2align 3
        .weak DW.ref.__gxx_personality_v0
        .hidden DW.ref.__gxx_personality_v0
        .type DW.ref.__gxx_personality_v0, @object
        .size DW.ref.__gxx_personality_v0, 8
DW.ref.__gxx_personality_v0:
        .quad __gxx_personality_v0

        .section .text.hot,\"ax\",@progbits
        .globl fn_hot
        .type fn_hot, @function
fn_hot:
        .cfi_startproc
        .cfi_personality 0x03, __gxx_personality_v0
        .cfi_lsda 0x03, .LLSDA0
        subq $24, %rsp
        .cfi_def_cfa_offset 32
        addq $24, %rsp
        .cfi_def_cfa_offset 8
        ret
        .cfi_endproc

        .section .text.com,\"axG\",@progbits,com_grp,comdat
        .weak fn_com
        .type fn_com, @function
fn_com:
        .cfi_startproc
        pushq %r12
        .cfi_def_cfa_offset 16
        .cfi_offset %r12, -16
        popq %r12
        .cfi_def_cfa_offset 8
        ret
        .cfi_endproc
";
    let elf_bytes = assemble(src, Arch::X86_64).expect("assemble multi-section CFI");
    let obj = parse_elf(&elf_bytes).expect("parse ELF");
    let eh = sec(&obj, ".eh_frame");
    // 7 relocations in .rela.eh_frame:
    // - CIE 0 personality (R_X86_64_PC32 = 2 -> DW.ref.__gxx_personality_v0 + 0)
    // - FDE 0 pc_begin (R_X86_64_PC32 = 2 -> .text + 0)
    // - FDE 0 lsda (R_X86_64_PC32 = 2 -> .gcc_except_table + 0)
    // - CIE 1 personality (R_X86_64_32 = 10 -> __gxx_personality_v0 + 0)
    // - FDE 1 pc_begin (R_X86_64_PC32 = 2 -> .text.hot + 0)
    // - FDE 1 lsda (R_X86_64_32 = 10 -> .gcc_except_table + 0)
    // - FDE 2 pc_begin (R_X86_64_PC32 = 2 -> .text.com + 0)
    let targets: Vec<(u32, &str, i64)> =
        eh.relocs.iter().map(|(_, ty, sym, add)| (*ty, sym.as_str(), *add)).collect();
    assert_eq!(
        targets,
        vec![
            (2, "DW.ref.__gxx_personality_v0", 0),
            (2, ".text", 0),
            (2, ".gcc_except_table", 0),
            (10, "__gxx_personality_v0", 0),
            (2, ".text.hot", 0),
            (10, ".gcc_except_table", 0),
            (2, ".text.com", 0),
        ]
    );

    // Verify AArch64 `"zRBS"` augmentation letter ordering (`B` before `S`).
    let a64_bs = "\
        .text
        .cfi_startproc
        .cfi_signal_frame
        .cfi_b_key_frame
        nop
        ret
        .cfi_endproc
";
    let m_bs = assemble_module(a64_bs, Arch::Aarch64).expect("assemble AArch64 zRBS");
    let eh_bs = m_bs.section(".eh_frame").unwrap();
    assert!(eh_bs.data.windows(5).any(|w| w == b"zRBS\0"), "expected zRBS augmentation");

    // Verify rejected CFI register names and arch-specific directives match GNU as.
    for bad_x86 in [
        ".text\n.cfi_startproc\nnop\n.cfi_offset %r8dd, -16\n.cfi_endproc\n",
        ".text\n.cfi_startproc\nnop\n.cfi_offset %r8d, -16\n.cfi_endproc\n",
        ".text\n.cfi_startproc\nnop\n.cfi_offset %eax, -16\n.cfi_endproc\n",
        ".text\n.cfi_startproc\nnop\n.cfi_offset %eip, -16\n.cfi_endproc\n",
        ".text\n.cfi_startproc\n.cfi_b_key_frame\nnop\n.cfi_endproc\n",
    ] {
        assert!(assemble(bad_x86, Arch::X86_64).is_err(), "expected x86-64 error:\n{bad_x86}");
    }
    for bad_a64 in [
        ".text\n.cfi_startproc\nnop\n.cfi_offset xzr, -16\n.cfi_endproc\n",
        ".text\n.cfi_startproc\nnop\n.cfi_offset wzr, -16\n.cfi_endproc\n",
        ".text\n.cfi_startproc\nnop\n.cfi_offset v8, -16\n.cfi_endproc\n",
    ] {
        assert!(assemble(bad_a64, Arch::Aarch64).is_err(), "expected AArch64 error:\n{bad_a64}");
    }

    if !pure_sandbox()
        && let (Some(gas), Some(readelf)) = (gnu_as(Arch::X86_64), find_on_path("readelf"))
    {
        let dir = scratch("redteam-trap5");
        let gas_obj = run_gnu_as(&gas, &dir, "gas", src).expect("GNU as trap5");
        let gas_targets: Vec<(u32, &str, i64)> = sec(&gas_obj, ".eh_frame")
            .relocs
            .iter()
            .map(|(_, ty, sym, add)| (*ty, sym.as_str(), *add))
            .collect();
        assert_eq!(targets, gas_targets);

        let gas_o = dir.join("gas.o");
        let gpu_o = dir.join("gpu.o");
        std::fs::write(&gpu_o, &elf_bytes).unwrap();
        for flag in ["--debug-dump=frames", "--debug-dump=frames-interp"] {
            let g1 = Command::new(&readelf).args(["-W", flag]).arg(&gas_o).output().unwrap();
            let g2 = Command::new(&readelf).args(["-W", flag]).arg(&gpu_o).output().unwrap();
            assert!(g1.status.success() && g2.status.success());
            assert!(g2.stderr.is_empty(), "readelf stderr: {}", String::from_utf8_lossy(&g2.stderr));
            let s1 = String::from_utf8_lossy(&g1.stdout);
            let s2 = String::from_utf8_lossy(&g2.stdout);
            assert!(!s2.to_ascii_lowercase().contains("warning"), "readelf warning:\n{s2}");
            if flag == "--debug-dump=frames-interp" {
                // Normalize record header offsets (4-byte vs 8-byte DW_CFA_nop padding) while
                // comparing every CIE attribute, FDE `pc=..` span, and unwinding table row!
                let norm = |s: &str| -> Vec<String> {
                    s.lines()
                        .map(|l| {
                            if let Some((_, rest)) = l.split_once(" CIE ") {
                                format!("CIE {rest}")
                            } else if let Some((_, rest)) = l.split_once(" pc=") {
                                format!("FDE pc={rest}")
                            } else {
                                l.to_string()
                            }
                        })
                        .collect()
                };
                assert_eq!(norm(&s2), norm(&s1), "frames-interp rows differ from GNU as");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
