//! Adversarial red-team regression tests covering AArch64 and x86-64 encoding traps,
//! relocation addends, section/COMDAT group isolation, numeric local labels, and
//! byte-for-byte differential parity with GNU `as` (skipping cleanly when GNU `as` is
//! unavailable or `GPUCC_PURE_SANDBOX=1`).

mod common;

use common::*;
use gpucc_as::inline::{InlineOperand, expand_inline_template};
use gpucc_as::{Arch, assemble};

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

fn assert_differential(arch: Arch, tag: &str, valid: &[&str], invalid: &[&str]) {
    let Some(tool) = gnu_as(arch) else {
        eprintln!("SKIP {tag}: GNU as for {arch:?} not available (or GPUCC_PURE_SANDBOX=1)");
        return;
    };
    let dir = scratch(tag);
    for (idx, &src) in valid.iter().enumerate() {
        let full = format!("{src}\n");
        let gnu = run_gnu_as(&tool, &dir, &format!("ok_{idx}"), &full)
            .unwrap_or_else(|e| panic!("GNU as rejected valid case [{idx}] `{src}`: {e}"));
        let mine = parse(&full, arch);
        assert_eq!(
            signature(&mine),
            signature(&gnu),
            "signature mismatch against {} on [{idx}] `{src}`",
            tool.display()
        );
    }
    for (idx, &src) in invalid.iter().enumerate() {
        let full = format!("{src}\n");
        assert!(
            run_gnu_as(&tool, &dir, &format!("bad_{idx}"), &full).is_err(),
            "GNU as unexpectedly accepted invalid case [{idx}] `{src}`"
        );
        assert!(
            assemble(&full, arch).is_err(),
            "gpucc-as unexpectedly accepted invalid case [{idx}] `{src}`"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn aarch64_logical_bitmasks_sp_xzr_and_mov_traps() {
    let src = "\
        and sp, x0, #0xfffffffffffffff0
        orr sp, xzr, #0x10
        eor wsp, w0, #1
        ands xzr, x0, #0xf
        ands wzr, w0, #0xf
        tst x0, #0x8000000000000001
        and xzr, x0, x1
        bic w0, w1, #-16
        bic w0, w1, #-0x80000001
        mov sp, x0
        mov x0, sp
        mov sp, sp
        mov wsp, wsp
        mov x0, xzr
        mov sp, #0x5555555555555555
        mov x0, #0x0000ffffffffffff
        mov w0, #0x8000ffff
        bfc x0, #4, #8
        bfc w0, #4, #8
";
    let o = parse(src, Arch::Aarch64);
    assert_eq!(
        words(&sec(&o, ".text").data),
        [
            0x927c_ec1f, // and sp, x0, #0xfffffffffffffff0
            0xb27c_03ff, // orr sp, xzr, #0x10
            0x5200_001f, // eor wsp, w0, #0x1
            0xf240_0c1f, // ands xzr, x0, #0xf
            0x7200_0c1f, // ands wzr, w0, #0xf
            0xf241_041f, // tst x0, #0x8000000000000001
            0x8a01_001f, // and xzr, x0, x1
            0x1200_0c20, // and w0, w1, #0xf
            0x1201_0020, // and w0, w1, #0x80000000
            0x9100_001f, // add sp, x0, #0
            0x9100_03e0, // add x0, sp, #0
            0x9100_03ff, // add sp, sp, #0
            0x1100_03ff, // add wsp, wsp, #0
            0xaa1f_03e0, // orr x0, xzr, xzr
            0xb200_f3ff, // orr sp, xzr, #0x5555555555555555
            0x92ff_ffe0, // movn x0, #0xffff, lsl #48
            0x12af_ffe0, // movn w0, #0x7fff, lsl #16
            0xb37c_1fe0, // bfm x0, xzr, #60, #7
            0x331c_1fe0, // bfm w0, wzr, #28, #7
        ]
    );

    let rejected = [
        "and xzr, x0, #0xf",
        "orr wzr, w0, #0xf",
        "eor xzr, x0, #1",
        "ands sp, x0, #0xf",
        "ands wsp, w0, #0xf",
        "tst sp, #1",
        "tst wsp, #1",
        "and x0, sp, #0xf",
        "and sp, x0, x1",
        "and x0, x1, #0",
        "and x0, x1, #-1",
        "and w0, w1, #0",
        "and w0, w1, #0xffffffff",
        "and w0, w1, #0x10000000f",
        "bic w0, w1, #0x10000000f",
        "bic w0, w1, #0",
        "bic w0, w1, #0xffffffff",
        "mov sp, xzr",
        "mov xzr, sp",
        "mov sp, #0",
        "mov wsp, #0",
        "mov xzr, #0x5555555555555555",
        "bfc sp, #4, #8",
        "bfc x0, #60, #8",
    ];
    for bad in rejected {
        assert!(assemble(bad, Arch::Aarch64).is_err(), "`{bad}` must be rejected");
    }
    assert_differential(Arch::Aarch64, "rt-a64-logic", &[src], &rejected);
}

#[test]
fn aarch64_load_store_addressing_and_tls_relocations() {
    let valid = [
        "ldr x0, [x1, #-16]!; ldr x2, [x3], #16",
        "ldur x0, [x1, #-256]; stur x2, [x3, #255]; ldur x4, [x5, #8]",
        "ldr x0, [x1, #32760]; ldr w2, [x1, #16380]; ldr q0, [x1, #65520]",
        "ldr x0, [x1, #-8]; ldr x2, [x1, #3]",
        "ldp x0, x1, [sp, #-512]; ldp x2, x3, [sp, #504]",
        "stp w0, w1, [sp, #-256]; stp w2, w3, [sp, #252]",
        "stp d8, d9, [sp, #-16]!; ldr d0, [x0]",
        "adrp x0, sym; add x0, x0, :lo12:sym",
        "adrp x0, :got:sym; ldr x0, [x0, :got_lo12:sym]",
        "adrp x0, :gottprel:sym; ldr x0, [x0, :gottprel_lo12:sym]",
        "mrs x0, tpidr_el0; add x0, x0, :tprel_hi12:sym; add x0, x0, :tprel_lo12_nc:sym",
        "mrs x0, tpidr_el0; add x0, x0, :tprel_hi12:sym, lsl #12; ldr x0, [x0, :tprel_lo12_nc:sym]",
        "ldrb w0, [x0, :tprel_lo12:sym]; ldrh w1, [x0, :tprel_lo12_nc:sym]; ldr w2, [x0, :tprel_lo12:sym]",
        "adrp x0, :tlsdesc:sym; ldr x1, [x0, :tlsdesc_lo12:sym]; add x0, x0, :tlsdesc_lo12:sym; .tlsdesccall sym; blr x1",
        "adrp x0, :tlsldm:sym; add x0, x0, :tlsldm_lo12_nc:sym",
        "add x0, x0, :dtprel_hi12:sym; add x0, x0, :dtprel_hi12:sym, lsl #12; ldr x0, [x0, :dtprel_lo12_nc:sym]",
        "movz x0, :dtprel_g2:sym; movk x0, :dtprel_g1_nc:sym; movk x0, :dtprel_g0_nc:sym",
        "movz x0, :gottprel_g1:sym; movk x0, :gottprel_g0_nc:sym",
        "ldaxr x0, [x1]; stlxr w2, x0, [x1]; dmb ish; isb; mrs x3, cntvct_el0",
        "fadd d0, d1, d2; fmul s0, s1, s2; fcvt s0, d0; fcvt d1, s1",
    ];
    let invalid = [
        "ldr x0, [x1, #256]!",
        "ldr x0, [x1, #-257]!",
        "ldr x0, [x1], #256",
        "ldur x0, [x1, #256]",
        "ldur x0, [x1, #-257]",
        "ldr x0, [x1, #32768]",
        "ldr x0, [x1, #257]",
        "ldp x0, x1, [sp, #-520]",
        "ldp x0, x1, [sp, #512]",
        "ldp x0, x1, [sp, #4]",
        "stp w0, w1, [sp, #-260]",
        "stp w0, w1, [sp, #256]",
        "ldr q0, [x0, :tprel_lo12_nc:sym]",
    ];

    let tls = parse(
        "add x0, x0, :tprel_hi12:sym\nldr x0, [x0, :tprel_lo12_nc:sym]\n\
         add x0, x0, :dtprel_hi12:sym\nadd x0, x0, :dtprel_hi12:sym, lsl #12\n\
         ldr w0, [x0, :dtprel_lo12_nc:sym]\n",
        Arch::Aarch64,
    );
    let text = sec(&tls, ".text");
    assert_eq!(words(&text.data), [0x9140_0000, 0xf940_0000, 0x9100_0000, 0x9140_0000, 0xb940_0000]);
    assert_eq!(
        text.relocs,
        vec![
            (0, 549, "sym".to_string(), 0),  // R_AARCH64_TLSLE_ADD_TPREL_HI12
            (4, 559, "sym".to_string(), 0),  // R_AARCH64_TLSLE_LDST64_TPREL_LO12_NC
            (8, 528, "sym".to_string(), 0),  // R_AARCH64_TLSLD_ADD_DTPREL_HI12
            (12, 528, "sym".to_string(), 0), // R_AARCH64_TLSLD_ADD_DTPREL_HI12
            (16, 536, "sym".to_string(), 0), // R_AARCH64_TLSLD_LDST32_DTPREL_LO12_NC
        ]
    );
    for bad in invalid {
        assert!(assemble(bad, Arch::Aarch64).is_err(), "`{bad}` must be rejected");
    }
    assert_differential(Arch::Aarch64, "rt-a64-ldst-tls", &valid, &invalid);

    // LSE atomics require `.arch armv8.2-a` for GNU as when the host baseline is armv8-a.
    let lse = ".arch armv8.2-a\ncasal x0, x1, [x2]\nldaddal x3, x4, [x5]\nswpal w0, w1, [x2]";
    let o = parse(lse, Arch::Aarch64);
    assert_eq!(words(&sec(&o, ".text").data), [0xc8e0_fc41, 0xf8e3_00a4, 0xb8e0_8041]);
    assert_differential(Arch::Aarch64, "rt-a64-lse", &[lse], &[]);
}

#[test]
fn x86_64_rex_sib_modrm_and_rip_trailing_immediate_addends() {
    let rex_sib = "\
        movb %sil, (%rdi)
        movb %dil, %al
        movb %bpl, %cl
        movb %spl, %dl
        movb %ah, %al
        movb %ch, (%rsp)
        movb %dh, (%rbp)
        setneb %sil
        movzb (%rdi), %eax
        movzw (%rdi), %rax
        movsb (%rdi), %rax
        movsw (%rdi), %eax
        movsb
        movsw
        movl (%rsp), %eax
        movl (%r12), %eax
        movl (%rbp), %eax
        movl (%r13), %eax
        movl 0x1234(,1), %eax
        movl sym(,1), %eax
        movl (%rax,1), %eax
        movl (%rax,%rcx,), %eax
";
    let o = parse(rex_sib, Arch::X86_64);
    assert_eq!(
        sec(&o, ".text").data,
        [
            0x40, 0x88, 0x37, // movb %sil, (%rdi)
            0x40, 0x88, 0xf8, // movb %dil, %al
            0x40, 0x88, 0xe9, // movb %bpl, %cl
            0x40, 0x88, 0xe2, // movb %spl, %dl
            0x88, 0xe0, // movb %ah, %al
            0x88, 0x2c, 0x24, // movb %ch, (%rsp)
            0x88, 0x75, 0x00, // movb %dh, 0(%rbp)
            0x40, 0x0f, 0x95, 0xc6, // setneb %sil
            0x0f, 0xb6, 0x07, // movzb (%rdi), %eax
            0x48, 0x0f, 0xb7, 0x07, // movzw (%rdi), %rax
            0x48, 0x0f, 0xbe, 0x07, // movsb (%rdi), %rax
            0x0f, 0xbf, 0x07, // movsw (%rdi), %eax
            0xa4, // movsb
            0x66, 0xa5, // movsw
            0x8b, 0x04, 0x24, // movl (%rsp), %eax
            0x41, 0x8b, 0x04, 0x24, // movl (%r12), %eax
            0x8b, 0x45, 0x00, // movl 0(%rbp), %eax
            0x41, 0x8b, 0x45, 0x00, // movl 0(%r13), %eax
            0x8b, 0x04, 0x25, 0x34, 0x12, 0x00, 0x00, // movl 0x1234(,1), %eax
            0x8b, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00, // movl sym(,1), %eax
            0x8b, 0x00, // movl (%rax,1), %eax
            0x8b, 0x04, 0x08, // movl (%rax,%rcx,), %eax
        ]
    );
    assert_eq!(sec(&o, ".text").relocs, vec![(65, 11, "sym".to_string(), 0)]);

    // RIP-relative memory operands followed by 1-, 2-, and 4-byte immediates, plus
    // GOTPCREL/GOTPCRELX/REX_GOTPCRELX relaxation and modulo expressions.
    let rip_src = "\
        leaq foo(%rip), %rax
        cmpb $1, foo(%rip)
        cmpw $0x1234, foo(%rip)
        cmpl $1, foo(%rip)
        cmpl $0x12345678, foo(%rip)
        cmpq $0x12345678, foo(%rip)
        movq $bar, foo(%rip)
        imulq $1000, foo(%rip), %rax
        shldq $3, %rax, foo(%rip)
        btq $7, foo(%rip)
        movq foo@GOTPCREL(%rip), %rax
        movl foo@GOTPCREL(%rip), %eax
        movl foo@GOTPCREL(%rip), %r8d
        call *foo@GOTPCREL(%rip)
        pushq foo@GOTPCREL(%rip)
        pushw foo@GOTPCREL(%rip)
        cmpl $1, foo@GOTPCREL(%rip)
        movq (foo+4)@GOTPCREL(%rip), %rax
        call (foo+4)@PLT
        movl $(10 % 3), %eax
        .data
        .long 10 % 3
        .quad foo + 8
        .long foo - .
";
    let o = parse(rip_src, Arch::X86_64);
    assert_eq!(
        sec(&o, ".text").relocs,
        vec![
            (3, 2, "foo".to_string(), -4),   // leaq foo(%rip), %rax
            (9, 2, "foo".to_string(), -5),   // cmpb $1, foo(%rip)
            (17, 2, "foo".to_string(), -6),  // cmpw $0x1234, foo(%rip)
            (25, 2, "foo".to_string(), -5),  // cmpl $1, foo(%rip)
            (32, 2, "foo".to_string(), -8),  // cmpl $0x12345678, foo(%rip)
            (43, 2, "foo".to_string(), -8),  // cmpq $0x12345678, foo(%rip)
            (54, 2, "foo".to_string(), -8),  // movq $bar, foo(%rip) [disp32]
            (58, 11, "bar".to_string(), 0),  // movq $bar, foo(%rip) [imm32S]
            (65, 2, "foo".to_string(), -8),  // imulq $1000, foo(%rip), %rax
            (77, 2, "foo".to_string(), -5),  // shldq $3, %rax, foo(%rip)
            (86, 2, "foo".to_string(), -5),  // btq $7, foo(%rip)
            (94, 42, "foo".to_string(), -4), // REX_GOTPCRELX
            (100, 41, "foo".to_string(), -4), // GOTPCRELX
            (107, 42, "foo".to_string(), -4), // REX_GOTPCRELX (%r8d)
            (113, 41, "foo".to_string(), -4), // GOTPCRELX (call *)
            (119, 41, "foo".to_string(), -4), // GOTPCRELX (pushq)
            (126, 9, "foo".to_string(), -4), // GOTPCREL (16-bit pushw is not relaxable)
            (132, 9, "foo".to_string(), -5), // GOTPCREL with trailing imm8
            (140, 42, "foo".to_string(), 0), // (foo+4)@GOTPCREL => +4 - 4 = 0
            (145, 4, "foo".to_string(), 0),  // (foo+4)@PLT => PLT32, +4 - 4 = 0
        ]
    );
    assert_eq!(&sec(&o, ".data").data[..4], &[1, 0, 0, 0], "10 % 3 == 1");
    assert_eq!(
        sec(&o, ".data").relocs,
        vec![(4, 1, "foo".to_string(), 8), (12, 2, "foo".to_string(), 0)]
    );

    let rejected = [
        "movb %ah, %sil",
        "movb %bh, %r8b",
        "movb %ch, (%r8)",
        "movb %dh, (%r12)",
        "movb %ah, (%rdi,%r8)",
        "movzbq %ah, %rax",
        "movzbl %ah, %r8d",
        "xchgb %ah, %sil",
        "movl (%rax,), %eax",
        "movl 0x1234(,,1), %eax",
        "setel %al",
        "setew %ax",
        "rep movsb (%rdi), %eax",
        "movq (foo+bar)@GOTPCREL(%rip), %rax",
        "movq (1+2)@GOTPCREL(%rip), %rax",
    ];
    for bad in rejected {
        assert!(assemble(bad, Arch::X86_64).is_err(), "`{bad}` must be rejected");
    }
    assert_differential(Arch::X86_64, "rt-x64-rex-rip", &[rex_sib, rip_src], &rejected);
}

#[test]
fn multi_numeric_local_labels_dangling_1f_comdat_groups_and_equiv() {
    let a64_multi = "\
1:      nop
        b       1b
        b       1f
1:      nop
        b       1b
        b       1f
1:      ret
";
    let o = parse(a64_multi, Arch::Aarch64);
    assert_eq!(
        words(&sec(&o, ".text").data),
        [0xd503_201f, 0x17ff_ffff, 0x1400_0001, 0xd503_201f, 0x17ff_ffff, 0x1400_0001, 0xd65f_03c0]
    );

    let x64_multi = "\
        .section .rodata.str1.1,\"aMS\",@progbits,1
1:      .asciz \"ok\"
        .text
1:      nop
        jmp     1b
        jmp     1f
1:      leaq    1b(%rip), %rax
        jmp     1f
1:      ret
";
    let _ = parse(x64_multi, Arch::X86_64);

    // Dangling `1f` forward references and `.equiv` redefinitions must fail on both targets.
    for arch in [Arch::Aarch64, Arch::X86_64] {
        let br = if arch == Arch::Aarch64 { "1: nop\nb 1f\n" } else { "1: nop\njmp 1f\n" };
        let err = assemble(br, arch).expect_err("dangling 1f must fail");
        assert_eq!(err.line(), 2);
        assert!(err.to_string().contains("undefined local label `1`"), "{err}");

        let set_dangling = if arch == Arch::Aarch64 {
            ".set target, 1f\nb target\n"
        } else {
            ".set target, 1f\njmp target\n"
        };
        assert!(assemble(set_dangling, arch).is_err(), "dangling `.set target, 1f` must fail");

        assert!(assemble(".equiv x, 1\n.equiv x, 2\n", arch).is_err(), "duplicate `.equiv`");
        assert!(assemble("x: nop\n.equiv x, 1\n", arch).is_err(), "`.equiv` after label");
    }

    // COMDAT groups sharing `.text` as section name must stay isolated in distinct sections
    // and their synthesized group signature symbols must point to their `SHT_GROUP` sections.
    let comdat = "\
        .section .text,\"axG\",@progbits,g1,comdat
        nop
        .section .text,\"axG\",@progbits,g2,comdat
        nop
        .text
        nop
";
    for arch in [Arch::Aarch64, Arch::X86_64] {
        let o = parse(comdat, arch);
        let groups: Vec<&Sec> = o.sections.iter().filter(|s| s.ty == 17).collect();
        assert_eq!(groups.len(), 2, "two distinct SHT_GROUP sections");
        let texts: Vec<&Sec> = o.sections.iter().filter(|s| s.name == ".text").collect();
        assert_eq!(texts.len(), 3, "default .text plus two COMDAT .text sections");
        let g1 = o.symbols.iter().find(|s| s.name == "g1").expect("g1 group symbol");
        let g2 = o.symbols.iter().find(|s| s.name == "g2").expect("g2 group symbol");
        assert_eq!((g1.section.as_str(), g2.section.as_str()), (".group", ".group"));
    }

    assert_differential(
        Arch::Aarch64,
        "rt-a64-labels-comdat",
        &[a64_multi, comdat],
        &["1: nop\nb 1f", ".set t, 1f\nb t", ".equiv x, 1\n.equiv x, 2"],
    );
    assert_differential(
        Arch::X86_64,
        "rt-x64-labels-comdat",
        &[x64_multi, comdat],
        &["1: nop\njmp 1f", ".set t, 1f\njmp t", ".equiv x, 1\n.equiv x, 2"],
    );

    // Inline-asm `%w` / `%x` modifiers on AArch64 architectural aliases (`sp`, `fp`, `lr`).
    let ops = [InlineOperand::new("sp"), InlineOperand::new("fp"), InlineOperand::new("lr")];
    assert_eq!(
        expand_inline_template("mov %w0, %w1; mov %x1, %x2", Arch::Aarch64, &ops).unwrap(),
        "mov wsp, w29; mov x29, x30"
    );
}

#[test]
fn elf64_extended_section_numbering_shn_xindex_above_65280_sections() {
    use object::LittleEndian;
    use object::elf::{FileHeader64, SHN_ABS, SHN_COMMON, SHN_LORESERVE, SHN_XINDEX, SHT_SYMTAB};
    use object::read::elf::{FileHeader as _, SectionTable, Sym as _};

    // Generate 65,530 sections (`> SHN_LORESERVE = 0xff00`, crossing `0xfff1 = SHN_ABS` and
    // `0xfff2 = SHN_COMMON` and `0xffff = SHN_XINDEX`) plus symbols at `0xfff1`, `0xfff2`, and
    // `65299` to prove `gpucc-as` emits `e_shnum = 0` (`shdr[0].sh_size`), `e_shstrndx = SHN_XINDEX`
    // (`shdr[0].sh_link`), and `SHT_SYMTAB_SHNDX` without colliding with `SHN_ABS`/`SHN_COMMON`!
    let total_user_secs = 65_530usize;
    let mut src = String::with_capacity(total_user_secs * 36);
    src.push_str(".equiv k_abs_const, 0x42\n.globl k_abs_const\n.comm g_common_sym, 16, 8\n");
    for i in 0..total_user_secs {
        use std::fmt::Write as _;
        let _ = writeln!(src, ".section .rodata.s{i},\"a\",@progbits");
        if matches!(i, 0xfff1 | 0xfff2 | 65_299) {
            let _ = writeln!(src, ".globl sym_at_{i}\nsym_at_{i}: .byte {}", (i & 0xff));
        }
    }

    let elf_bytes = assemble(&src, Arch::Aarch64).expect("assemble > 65,280 sections");
    let ehdr = FileHeader64::<LittleEndian>::parse(elf_bytes.as_slice()).expect("valid ELF64");
    assert_eq!(ehdr.e_shnum(LittleEndian), 0, "extended e_shnum must use shdr[0].sh_size");
    assert_eq!(
        ehdr.e_shstrndx(LittleEndian),
        SHN_XINDEX,
        "extended e_shstrndx must use SHN_XINDEX + shdr[0].sh_link"
    );

    let raw_shdrs = ehdr
        .section_headers(LittleEndian, elf_bytes.as_slice())
        .expect("read > 65,280 section headers");
    assert!(raw_shdrs.len() > SHN_LORESERVE as usize);
    let shstr = ehdr
        .section_strings(LittleEndian, elf_bytes.as_slice(), raw_shdrs)
        .expect("extended .shstrtab");
    let sec_tab = SectionTable::<FileHeader64<LittleEndian>>::new(raw_shdrs, shstr);
    let symtab = sec_tab
        .symbols(LittleEndian, elf_bytes.as_slice(), SHT_SYMTAB)
        .expect("read .symtab + .symtab_shndx");
    assert_ne!(symtab.shndx_section().0, 0, "must emit SHT_SYMTAB_SHNDX");

    let mut saw_abs = false;
    let mut saw_com = false;
    let mut saw_high = [false; 3];
    for (idx, sym) in symtab.enumerate() {
        let nm = std::str::from_utf8(sym.name(LittleEndian, symtab.strings()).unwrap()).unwrap();
        match nm {
            "k_abs_const" => {
                assert_eq!(sym.st_shndx(LittleEndian), SHN_ABS);
                saw_abs = true;
            }
            "g_common_sym" => {
                assert_eq!(sym.st_shndx(LittleEndian), SHN_COMMON);
                saw_com = true;
            }
            "sym_at_65521" | "sym_at_65522" | "sym_at_65299" => {
                assert_eq!(sym.st_shndx(LittleEndian), SHN_XINDEX);
                let ext = symtab.shndx(LittleEndian, idx).expect("extended shndx") as usize;
                let sec_nm = std::str::from_utf8(
                    sec_tab.section_name(LittleEndian, &raw_shdrs[ext]).unwrap(),
                )
                .unwrap();
                let suffix = &nm["sym_at_".len()..];
                assert_eq!(sec_nm, format!(".rodata.s{suffix}"));
                match suffix {
                    "65521" => saw_high[0] = true,
                    "65522" => saw_high[1] = true,
                    "65299" => saw_high[2] = true,
                    _ => {}
                }
            }
            _ => {}
        }
    }
    assert!(saw_abs && saw_com && saw_high.into_iter().all(|b| b));
}

#[cfg(unix)]
#[test]
fn cli_output_to_dev_null_and_symlink_to_dev_null_preserves_symlink() {
    use std::os::unix::fs::{FileTypeExt as _, symlink};
    use std::process::Command;

    let bin = env!("CARGO_BIN_EXE_gpucc-as");
    let dir = scratch("rt-as-devnull");
    let src_p = dir.join("nop.s");
    std::fs::write(&src_p, "nop\n").unwrap();
    let sym_p = dir.join("sym_to_devnull.o");
    let _ = std::fs::remove_file(&sym_p);
    symlink("/dev/null", &sym_p).unwrap();

    for out_p in [std::path::Path::new("/dev/null"), sym_p.as_path()] {
        let st = Command::new(bin)
            .args(["--target=aarch64", "-o"])
            .arg(out_p)
            .arg(&src_p)
            .output()
            .unwrap();
        assert!(st.status.success(), "{}", String::from_utf8_lossy(&st.stderr));
    }
    assert!(std::fs::metadata("/dev/null").unwrap().file_type().is_char_device());
    assert!(std::fs::symlink_metadata(&sym_p).unwrap().file_type().is_symlink());
    assert_eq!(std::fs::read_link(&sym_p).unwrap(), std::path::Path::new("/dev/null"));
    let _ = std::fs::remove_dir_all(&dir);
}
