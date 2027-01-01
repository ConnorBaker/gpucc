//! AArch64 64-byte atomics: recorded GNU as words in the sandbox and live comparisons outside it.

mod common;

use gpucc_as::{Arch, assemble_module};

fn check_text(tag: &str, src: &str, words: &[u32]) {
    let module = assemble_module(src, Arch::Aarch64).unwrap_or_else(|e| panic!("{src}\n{e}"));
    let text = module.section(".text").expect(".text section");
    let expected: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(text.data, expected, "{tag}: recorded GNU as words");

    if let Some(gas) = common::gnu_as(Arch::Aarch64) {
        let dir = common::scratch(tag);
        let obj = common::run_gnu_as(&gas, &dir, tag, src).expect("GNU as assembly");
        let reference = obj
            .sections
            .iter()
            .find(|s| s.name == ".text")
            .expect("GNU as .text");
        assert_eq!(text.data, reference.data, "{tag}: live GNU as comparison");
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[test]
fn ls64_encodings_match_gnu_as() {
    // Xs can overlap Xt, another transferred register, or Xn, and can be XZR.
    let mut src = String::from(".arch armv8.7-a+ls64\n");
    let mut words = Vec::new();
    for (insn, word) in [
        ("ld64b x0, [x1]", 0xf83f_d020),
        ("ld64b x2, [x3, 0]", 0xf83f_d062),
        ("LD64B X8, [X1]", 0xf83f_d028),
        ("ld64b x8, [sp]", 0xf83f_d3e8),
        ("ld64b x16, [x24, #0]", 0xf83f_d310),
        ("ld64b x22, [x22]", 0xf83f_d2d6),
        ("st64b x0, [x1]", 0xf83f_9020),
        ("st64b x2, [x3, 0]", 0xf83f_9062),
        ("ST64B X8, [X1]", 0xf83f_9028),
        ("st64b x8, [sp]", 0xf83f_93e8),
        ("st64b x8, [sp, #0]", 0xf83f_93e8),
        ("st64b x16, [x24, #0]", 0xf83f_9310),
        ("st64b x22, [x22]", 0xf83f_92d6),
        ("st64bv x0, x0, [x1]", 0xf820_b020),
        ("ST64BV XZR, X0, [X1]", 0xf83f_b020),
        ("st64bv x30, x2, [x3, 0]", 0xf83e_b062),
        ("st64bv x9, x8, [sp]", 0xf829_b3e8),
        ("st64bv x24, x16, [x24, #0]", 0xf838_b310),
        ("st64bv xzr, x22, [x22]", 0xf83f_b2d6),
        ("st64bv0 x0, x0, [x1]", 0xf820_a020),
        ("ST64BV0 XZR, X0, [X1]", 0xf83f_a020),
        ("st64bv0 x30, x2, [x3, 0]", 0xf83e_a062),
        ("st64bv0 x9, x8, [sp]", 0xf829_a3e8),
        ("st64bv0 x24, x16, [x24, #0]", 0xf838_a310),
        ("st64bv0 xzr, x22, [x22]", 0xf83f_a2d6),
    ] {
        src.push_str(insn);
        src.push('\n');
        words.push(word);
    }
    check_text("ls64", &src, &words);
}

#[test]
fn ucx_uct_ib_mlx5_bf_copy_bb_st64b() {
    let src = "\
.arch_extension ls64
ldp x8, x9, [x0, #0]
ldp x10, x11, [x0, #16]
ldp x12, x13, [x0, #32]
ldp x14, x15, [x0, #48]
st64b x8, [x1]
";
    let words = [
        0xa940_2408,
        0xa941_2c0a,
        0xa942_340c,
        0xa943_3c0e,
        0xf83f_9028,
    ];
    check_text("ucx_ls64", src, &words);
}

#[test]
fn arch_extension_directives_emit_no_bytes() {
    let src = "\
.arch_extension crc
.arch_extension lse
.arch_extension ls64
.arch_extension sve
.arch_extension dotprod
.arch_extension fp16
.arch_extension bf16
.arch_extension i8mm
.arch_extension rng
nop
";
    check_text("arch_extensions", src, &[0xd503_201f]);
}

#[test]
fn ls64_rejects_invalid_registers_and_addresses() {
    let gas = common::gnu_as(Arch::Aarch64);
    let dir = gas.as_ref().map(|_| common::scratch("ls64_invalid"));
    let reject = |insn: &str| {
        let src = format!(".arch_extension ls64\n{insn}\n");
        assert!(
            assemble_module(&src, Arch::Aarch64).is_err(),
            "gpucc-as accepted `{insn}`"
        );
        if let (Some(tool), Some(d)) = (&gas, &dir) {
            assert!(
                common::run_gnu_as(tool, d, "bad", &src).is_err(),
                "GNU as accepted `{insn}`"
            );
        }
    };
    for prefix in ["ld64b", "st64b", "st64bv x0,", "st64bv0 x0,"] {
        // Xt must be even; x24 would include XZR in the eight-register transfer.
        for rt in [
            "w8", "sp", "xzr", "x1", "x9", "x23", "x24", "x25", "x26", "x28", "x30",
        ] {
            reject(&format!("{prefix} {rt}, [x1]"));
        }
        for addr in [
            "[w1]",
            "[xzr]",
            "[x1, #8]",
            "[x1, #64]",
            "[x1, x2]",
            "[x1, #0]!",
            "[x1], #0",
        ] {
            reject(&format!("{prefix} x8, {addr}"));
        }
    }
    for op in ["st64bv", "st64bv0"] {
        // Register 31 is XZR for Xs, not SP as it is for the address base.
        for rs in ["w0", "wzr", "sp", "x31"] {
            reject(&format!("{op} {rs}, x0, [x1]"));
        }
        reject(&format!("{op} x8, [x1]"));
    }
    if let Some(dir) = dir {
        let _ = std::fs::remove_dir_all(dir);
    }
}
