//! Bit-exact AArch64 `sys`, `sysl`, `dc`, `ic`, `at`, `tlbi`, `id_aa64isar0_el1`, and
//! GNU `as` adjacent string literal (`.ascii` / `.asciz` / `.string`) differential tests.

mod common;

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
    let cases: &[(&str, u32)] = &[
        ("sys #3, c7, c11, #1, x0", 0xd50b_7b20),
        ("sys #3, c7, c11, #1, xzr", 0xd50b_7b3f),
        ("sys #0, c7, c5, #0", 0xd508_751f),
        ("sysl x4, #3, c0, c0, #1", 0xd52b_0024),
        ("sysl xzr, #3, c0, c0, #1", 0xd52b_003f),
        ("dc ivac, x0", 0xd508_7620),
        ("dc isw, x1", 0xd508_7641),
        ("dc csw, x2", 0xd508_7a42),
        ("dc cisw, x3", 0xd508_7e43),
        ("dc zva, x4", 0xd50b_7424),
        ("dc cvac, x5", 0xd50b_7a25),
        ("dc cvau, x6", 0xd50b_7b26),
        ("dc cvap, x7", 0xd50b_7c27),
        ("dc cvadp, x8", 0xd50b_7d28),
        ("dc civac, x9", 0xd50b_7e29),
        ("dc cvau, xzr", 0xd50b_7b3f),
        ("ic ialluis", 0xd508_711f),
        ("ic iallu", 0xd508_751f),
        ("ic ivau, x10", 0xd50b_752a),
        ("ic ivau, xzr", 0xd50b_753f),
        ("at s1e1r, x11", 0xd508_780b),
        ("at s1e1w, x12", 0xd508_782c),
        ("at s1e0r, x13", 0xd508_784d),
        ("at s1e0w, x14", 0xd508_786e),
        ("at s1e1rp, x15", 0xd508_790f),
        ("at s1e1wp, x16", 0xd508_7930),
        ("at s1e2r, x17", 0xd50c_7811),
        ("at s1e2w, x18", 0xd50c_7832),
        ("at s12e1r, x19", 0xd50c_7893),
        ("at s12e1w, x20", 0xd50c_78b4),
        ("at s12e0r, x21", 0xd50c_78d5),
        ("at s12e0w, x22", 0xd50c_78f6),
        ("tlbi vmalle1is", 0xd508_831f),
        ("tlbi vae1is, x0", 0xd508_8320),
        ("tlbi aside1is, x1", 0xd508_8341),
        ("tlbi vaae1is, x2", 0xd508_8362),
        ("tlbi vale1is, x3", 0xd508_83a3),
        ("tlbi vaale1is, x4", 0xd508_83e4),
        ("tlbi vmalle1", 0xd508_871f),
        ("tlbi vae1, x5", 0xd508_8725),
        ("tlbi aside1, x6", 0xd508_8746),
        ("tlbi vaae1, x7", 0xd508_8767),
        ("tlbi vale1, x8", 0xd508_87a8),
        ("tlbi vaale1, x9", 0xd508_87e9),
        ("tlbi alle2is", 0xd50c_831f),
        ("tlbi vae2is, x10", 0xd50c_832a),
        ("tlbi alle1is", 0xd50c_839f),
        ("tlbi vale2is, x11", 0xd50c_83ab),
        ("tlbi alle2", 0xd50c_871f),
        ("tlbi vae2, x12", 0xd50c_872c),
        ("tlbi alle1", 0xd50c_879f),
        ("tlbi vale2, x13", 0xd50c_87ad),
        ("mrs x14, id_aa64isar0_el1", 0xd538_060e),
    ];

    let mut src = String::from(".arch armv8.5-a\n.text\n");
    let mut expected = Vec::with_capacity(cases.len());
    for &(line, word) in cases {
        src.push_str(line);
        src.push('\n');
        expected.push(word);
    }

    let got = assemble_words(&src);
    assert_eq!(got, expected);

    // Byte-for-byte differential verification against host GNU `as` when available!
    if let Some(gas) = common::gnu_as(Arch::Aarch64) {
        let dir = common::scratch("sys_cache_diff_gas");
        let gnu_obj = common::run_gnu_as(&gas, &dir, "sys_ops", &src)
            .expect("GNU as must assemble armv8.5-a system/cache instructions");
        let gnu_text = gnu_obj
            .sections
            .iter()
            .find(|s| s.name == ".text")
            .expect("GNU as .text section");
        let our_bytes = assemble_module(&src, Arch::Aarch64)
            .unwrap()
            .section(".text")
            .unwrap()
            .data
            .clone();
        assert_eq!(
            our_bytes, gnu_text.data,
            "gpucc-as .text bytes must match GNU as byte-for-byte across all 53 system/cache ops"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn aarch64_dc_ic_tlbi_at_sys_reject_invalid_operands_matching_gnu_as() {
    let invalid = [
        "ic iallu, x0\n",
        "ic ialluis, x0\n",
        "ic ivau\n",
        "tlbi vmalle1is, x0\n",
        "tlbi vaae1is\n",
        "dc cvau, sp\n",
        "ic ivau, sp\n",
        "at s1e1r, sp\n",
        "tlbi vae1is, sp\n",
        "sys #3, c7, c11, #1, sp\n",
        "sysl sp, #3, c0, c0, #1\n",
        "dc cvau, w0\n",
        "ic ivau, w1\n",
        "dc bogus, x0\n",
        "ic bogus\n",
        "sys #3, c16, c0, #0\n",
    ];
    let gas = common::gnu_as(Arch::Aarch64);
    let dir = gas.as_ref().map(|_| common::scratch("sys_cache_neg_gas"));

    for (idx, bad) in invalid.iter().enumerate() {
        assert!(
            assemble(bad, Arch::Aarch64).is_err(),
            "expected gpucc-as error for invalid AArch64 system instruction `{bad}`"
        );
        if let (Some(tool), Some(d)) = (&gas, &dir) {
            let full = format!(".arch armv8.5-a\n.text\n{bad}");
            assert!(
                common::run_gnu_as(tool, d, &format!("neg_{idx}"), &full).is_err(),
                "expected GNU as to also reject `{bad}`"
            );
        }
    }
    if let Some(d) = dir {
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[test]
fn gnu_as_adjacent_string_literals_in_ascii_asciz_and_string_match_byte_for_byte() {
    let src = "\
.section .rodata
.asciz \"hello\" \"world\"
.ascii \"ab\" \"cd\"
.asciz \"foo\", \"bar\"
.string \"x\" \"y\", \"z\"
.asciz \"\"
";
    let expected: &[u8] = b"helloworld\0abcdfoo\0bar\0xy\0z\0\0";

    for arch in [Arch::Aarch64, Arch::X86_64] {
        let m = assemble_module(src, arch).expect("assemble adjacent directive strings");
        let rodata = m.section(".rodata").expect(".rodata section");
        assert_eq!(rodata.data.as_slice(), expected);

        if let Some(gas) = common::gnu_as(arch) {
            let dir = common::scratch(&format!("str_concat_{arch:?}"));
            let gnu_obj =
                common::run_gnu_as(&gas, &dir, "strings", src).expect("GNU as adjacent strings");
            let gnu_ro = gnu_obj
                .sections
                .iter()
                .find(|s| s.name == ".rodata")
                .expect("GNU as .rodata");
            assert_eq!(rodata.data, gnu_ro.data);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
