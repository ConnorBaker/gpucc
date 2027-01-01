//! Bit-exact AArch64 `sys`, `sysl`, `dc`, `ic`, `at`, `tlbi`, and `id_aa64isar0_el1` tests.

use gpucc_as::{Arch, assemble, assemble_module};

fn assemble_words(src: &str) -> Vec<u32> {
    let m = assemble_module(src, Arch::Aarch64)
        .unwrap_or_else(|e| panic!("AArch64 assembly failed:\n{e}"));
    let text = m.section(".text").expect(".text section");
    text.data
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn aarch64_sys_dc_ic_at_tlbi_and_isar0_encodings_match_gnu_as() {
    let src = "\
        sys #3, c7, c11, #1, x0
        sys #0, c7, c5, #0
        sysl x4, #3, c0, c0, #1
        dc ivac, x0
        dc isw, x1
        dc csw, x2
        dc cisw, x3
        dc zva, x4
        dc cvac, x5
        dc cvau, x6
        dc cvap, x7
        dc cvadp, x8
        dc civac, x9
        ic ialluis
        ic iallu
        ic ivau, x10
        at s1e1r, x11
        tlbi vmalle1is
        tlbi vae1is, x12
        mrs x13, id_aa64isar0_el1
";
    let got = assemble_words(src);
    let expected: &[u32] = &[
        0xd50b_7b20, // sys #3, c7, c11, #1, x0 (== dc cvau, x0)
        0xd508_751f, // sys #0, c7, c5, #0      (== ic iallu)
        0xd52b_0024, // sysl x4, #3, c0, c0, #1
        0xd508_7620, // dc ivac, x0
        0xd508_7641, // dc isw, x1
        0xd508_7a42, // dc csw, x2
        0xd508_7e43, // dc cisw, x3
        0xd50b_7424, // dc zva, x4
        0xd50b_7a25, // dc cvac, x5
        0xd50b_7b26, // dc cvau, x6
        0xd50b_7c27, // dc cvap, x7
        0xd50b_7d28, // dc cvadp, x8
        0xd50b_7e29, // dc civac, x9
        0xd508_711f, // ic ialluis
        0xd508_751f, // ic iallu
        0xd50b_752a, // ic ivau, x10
        0xd508_780b, // at s1e1r, x11
        0xd508_831f, // tlbi vmalle1is
        0xd508_832c, // tlbi vae1is, x12
        0xd538_060d, // mrs x13, id_aa64isar0_el1
    ];
    assert_eq!(got, expected);
}

#[test]
fn aarch64_dc_ic_reject_32bit_registers_and_unknown_ops() {
    for bad in [
        "dc cvau, w0\n",
        "ic ivau, w1\n",
        "dc bogus, x0\n",
        "ic bogus\n",
        "sys #3, c16, c0, #0\n",
    ] {
        assert!(
            assemble(bad, Arch::Aarch64).is_err(),
            "expected error for invalid AArch64 system instruction `{bad}`"
        );
    }
}
