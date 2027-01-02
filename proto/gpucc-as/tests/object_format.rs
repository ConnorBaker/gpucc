//! Tool-free tests of the object writer, directives, diagnostics, the inline-asm
//! template API and the command-line driver.

mod common;

use std::process::Command;

use common::*;
use gpucc_as::inline::{InlineOperand, assemble_inline, expand_inline_template};
use gpucc_as::{Arch, Binding, SymbolSection, assemble, assemble_module};

const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_NOBITS: u32 = 8;
const SHF_WRITE: u64 = 1;
const SHF_ALLOC: u64 = 2;
const SHF_EXECINSTR: u64 = 4;
const SHF_MERGE: u64 = 0x10;
const SHF_STRINGS: u64 = 0x20;
const SHF_INFO_LINK: u64 = 0x40;

fn obj(src: &str, arch: Arch) -> Obj {
    let bytes = assemble(src, arch).unwrap_or_else(|e| panic!("assembly failed:\n{e}"));
    parse_elf(&bytes).expect("valid ELF")
}

fn sec<'a>(o: &'a Obj, name: &str) -> &'a Sec {
    o.sections.iter().find(|s| s.name == name).unwrap_or_else(|| panic!("no section {name}"))
}

fn sec_index(o: &Obj, name: &str) -> usize {
    o.sections.iter().position(|s| s.name == name).unwrap_or_else(|| panic!("no section {name}"))
}

fn sym<'a>(o: &'a Obj, name: &str) -> &'a SymEnt {
    o.symbols.iter().find(|s| s.name == name).unwrap_or_else(|| panic!("no symbol {name}"))
}

fn words(data: &[u8]) -> Vec<u32> {
    data.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

const MIXED: &str = "
        .text
        .globl  entry
        .type   entry, %function
entry:
        bl      helper
        adrp    x0, counter
        add     x0, x0, :lo12:counter
        b       .Ldone
.Ldone:
        ret
        .size   entry, .-entry
local_fn:
        ret
        .data
counter:
        .quad   local_fn
        .bss
        .lcomm  scratch, 32
";

#[test]
fn elf_header_identifies_a_relocatable_object() {
    for (arch, machine) in [(Arch::Aarch64, 183u16), (Arch::X86_64, 62u16)] {
        let bytes = assemble("nop\n", arch).unwrap();
        assert_eq!(&bytes[..4], b"\x7fELF");
        assert_eq!(bytes[4], 2, "ELFCLASS64");
        assert_eq!(bytes[5], 1, "little endian");
        assert_eq!(bytes[6], 1, "EV_CURRENT");
        assert_eq!(u16::from_le_bytes([bytes[16], bytes[17]]), 1, "ET_REL");
        assert_eq!(u16::from_le_bytes([bytes[18], bytes[19]]), machine);
        assert_eq!(u64::from_le_bytes(bytes[24..32].try_into().unwrap()), 0, "no entry point");
        assert_eq!(u64::from_le_bytes(bytes[32..40].try_into().unwrap()), 0, "no program headers");
        assert_eq!(u16::from_le_bytes([bytes[52], bytes[53]]), 64, "e_ehsize");
        let o = parse_elf(&bytes).unwrap();
        assert_eq!((o.etype, o.machine), (1, machine));
        assert_eq!(o.sections[0].ty, 0, "section 0 is the null section");
    }
}

#[test]
fn symtab_lists_locals_first_and_sh_info_is_the_first_global() {
    let o = obj(MIXED, Arch::Aarch64);
    let symtab = sec(&o, ".symtab");
    assert_eq!(symtab.ty, SHT_SYMTAB);
    assert_eq!(symtab.entsize, 24);
    assert_eq!(sec(&o, ".strtab").ty, SHT_STRTAB);
    assert_eq!(symtab.link as usize, sec_index(&o, ".strtab"));
    assert_eq!(sec(&o, ".shstrtab").ty, SHT_STRTAB);

    let first_global = o.symtab_info as usize;
    assert!(first_global > 1 && first_global < o.symbols.len());
    assert_eq!(o.symbols[0].name, "", "null symbol comes first");
    assert!(o.symbols[..first_global].iter().all(|s| s.bind == 0), "locals precede sh_info");
    assert!(o.symbols[first_global..].iter().all(|s| s.bind != 0), "globals follow sh_info");

    let entry = sym(&o, "entry");
    assert_eq!((entry.bind, entry.ty, entry.section.as_str()), (1, 2, ".text"));
    assert_eq!((entry.value, entry.size), (0, 20));
    let local = sym(&o, "local_fn");
    assert_eq!((local.bind, local.section.as_str(), local.value), (0, ".text", 20));
    let helper = sym(&o, "helper");
    assert_eq!((helper.bind, helper.section.as_str()), (1, "*UND*"));
    let scratch = sym(&o, "scratch");
    assert_eq!((scratch.bind, scratch.ty, scratch.section.as_str(), scratch.size), (0, 1, ".bss", 32));
    assert!(o.symbols.iter().all(|s| s.name != ".Ldone"), "`.L` labels stay out of the symbol table");
}

#[test]
fn rela_sections_link_to_symtab_and_their_target() {
    let o = obj(MIXED, Arch::Aarch64);
    for (rela, target) in [(".rela.text", ".text"), (".rela.data", ".data")] {
        let r = sec(&o, rela);
        assert_eq!(r.ty, SHT_RELA);
        assert_eq!(r.entsize, 24);
        assert_eq!(r.link as usize, sec_index(&o, ".symtab"), "{rela} sh_link");
        assert_eq!(r.info as usize, sec_index(&o, target), "{rela} sh_info");
        assert_ne!(r.flags & SHF_INFO_LINK, 0, "{rela} has SHF_INFO_LINK");
        assert_eq!(sec_index(&o, rela), sec_index(&o, target) + 1, "{rela} follows {target}");
    }
    // R_AARCH64_CALL26, ADR_PREL_PG_HI21, ADD_ABS_LO12_NC; the local branch is resolved.
    assert_eq!(
        sec(&o, ".text").relocs,
        vec![
            (0, 283, "helper".to_string(), 0),
            (4, 275, ".data".to_string(), 0),
            (8, 277, ".data".to_string(), 0),
        ]
    );
    assert_eq!(words(&sec(&o, ".text").data)[3], 0x1400_0001, "b .Ldone resolved in place");
    // R_AARCH64_ABS64 against the section symbol plus the offset of `local_fn`.
    assert_eq!(sec(&o, ".data").relocs, vec![(0, 257, ".text".to_string(), 20)]);
}

#[test]
fn standard_sections_have_the_expected_types_and_flags() {
    let o = obj(MIXED, Arch::Aarch64);
    let text = sec(&o, ".text");
    assert_eq!((text.ty, text.flags, text.align), (SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 4));
    let data = sec(&o, ".data");
    assert_eq!((data.ty, data.flags, data.size), (SHT_PROGBITS, SHF_ALLOC | SHF_WRITE, 8));
    let bss = sec(&o, ".bss");
    assert_eq!((bss.ty, bss.flags, bss.size), (SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 32));
    assert_eq!(bss.align, 8);
}

#[test]
fn gnu_stack_note_marks_the_stack_non_executable() {
    for arch in [Arch::Aarch64, Arch::X86_64] {
        let o = obj("nop\n", arch);
        let note = sec(&o, ".note.GNU-stack");
        assert_eq!(note.ty, SHT_PROGBITS);
        assert_eq!(note.flags & SHF_EXECINSTR, 0, "stack must not be executable");
        assert_eq!(note.size, 0);
        // An explicit declaration is honoured rather than duplicated.
        let o = obj(".section .note.GNU-stack,\"\",@progbits\n.text\nnop\n", arch);
        assert_eq!(o.sections.iter().filter(|s| s.name == ".note.GNU-stack").count(), 1);
    }
}

#[test]
fn section_directive_flags_types_and_stack() {
    let src = "
        .section .rodata.str1.1,\"aMS\",@progbits,1
.LC0:   .string \"hi\"
        .section .init_array,\"aw\",%init_array
        .quad   0
        .section .mytext,\"ax\",@progbits
        ret
        .pushsection .data
        .byte   1
        .popsection
        ret
        .text
        .previous
        ret
        .section .tbss,\"awT\",@nobits
        .zero   16
";
    let o = obj(src, Arch::X86_64);
    let strs = sec(&o, ".rodata.str1.1");
    assert_eq!(strs.flags, SHF_ALLOC | SHF_MERGE | SHF_STRINGS);
    assert_eq!((strs.entsize, strs.data.as_slice()), (1, b"hi\0".as_slice()));
    assert_eq!(sec(&o, ".init_array").ty, 14, "SHT_INIT_ARRAY");
    assert_eq!(sec(&o, ".mytext").data, [0xc3, 0xc3, 0xc3], "pushsection/popsection/previous");
    assert_eq!(sec(&o, ".data").data, [1]);
    let tbss = sec(&o, ".tbss");
    assert_eq!((tbss.ty, tbss.size), (SHT_NOBITS, 16));
    assert_ne!(tbss.flags & 0x400, 0, "SHF_TLS");
}

#[test]
fn data_directives_emit_the_expected_bytes() {
    let src = "
        .data
        .byte   1, 0x7f, -1, 'A'
        .short  0x1234
        .hword  0x5678
        .long   0xdeadbeef
        .quad   0x0102030405060708
        .ascii  \"ab\\n\"
        .asciz  \"c\"
        .string \"d\\0e\"
        .zero   3
        .skip   2, 0xee
        .balign 8
        .p2align 4, 0xcc
tail:   .fill   2, 2, 0xabcd
";
    let o = obj(src, Arch::Aarch64);
    let mut want: Vec<u8> = vec![1, 0x7f, 0xff, b'A', 0x34, 0x12, 0x78, 0x56];
    want.extend_from_slice(&0xdead_beef_u32.to_le_bytes());
    want.extend_from_slice(&0x0102_0304_0506_0708_u64.to_le_bytes());
    want.extend_from_slice(b"ab\nc\0d\0e\0");
    want.extend_from_slice(&[0, 0, 0, 0xee, 0xee]);
    while want.len() % 8 != 0 {
        want.push(0);
    }
    while want.len() % 16 != 0 {
        want.push(0xcc);
    }
    let tail = want.len() as u64;
    want.extend_from_slice(&[0xcd, 0xab, 0xcd, 0xab]);
    assert_eq!(sec(&o, ".data").data, want);
    assert_eq!(sec(&o, ".data").align, 16);
    assert_eq!(sym(&o, "tail").value, tail);
    // `.word` is 4 bytes on AArch64 and 2 bytes on x86-64, as in GNU as.
    assert_eq!(sec(&obj(".data\n.word 1\n", Arch::Aarch64), ".data").size, 4);
    assert_eq!(sec(&obj(".data\n.word 1\n", Arch::X86_64), ".data").size, 2);
}

#[test]
fn symbol_attribute_directives() {
    let src = "
        .globl  g
        .weak   w
        .hidden h
        .globl  h
        .local  l
        .type   g, @function
        .type   obj, @object
g:      ret
w:      ret
h:      ret
l:      ret
        .size   g, 1
        .data
obj:    .long   7
        .size   obj, 4
        .comm   shared, 64, 16
        .set    answer, 42
        .equ    twice, answer * 2
        .globl  answer
";
    let o = obj(src, Arch::X86_64);
    assert_eq!((sym(&o, "g").bind, sym(&o, "g").ty, sym(&o, "g").size), (1, 2, 1));
    assert_eq!(sym(&o, "w").bind, 2, "STB_WEAK");
    assert_eq!((sym(&o, "h").bind, sym(&o, "h").vis), (1, 2), "global, STV_HIDDEN");
    assert_eq!(sym(&o, "l").bind, 0);
    assert_eq!((sym(&o, "obj").ty, sym(&o, "obj").size), (1, 4));
    let shared = sym(&o, "shared");
    assert_eq!((shared.section.as_str(), shared.size, shared.value, shared.bind), ("*COM*", 64, 16, 1));
    let answer = sym(&o, "answer");
    assert_eq!((answer.section.as_str(), answer.value, answer.bind), ("*ABS*", 42, 1));
    assert_eq!(sym(&o, "twice").value, 84);
}

#[test]
fn numeric_local_labels_and_symbol_arithmetic() {
    let src = "
1:      nop
        b       1b
        b       1f
1:      ret
        b       2f
        b       1b
2:      ret
        .data
table:  .long   1, 2, 3
        .set    count, (. - table) / 4
        .long   count
        .long   . - table
        .quad   table + 4
        .long   table_end - table
table_end:
";
    let o = obj(src, Arch::Aarch64);
    assert_eq!(
        words(&sec(&o, ".text").data),
        [0xd503_201f, 0x17ff_ffff, 0x1400_0001, 0xd65f_03c0, 0x1400_0002, 0x17ff_fffe, 0xd65f_03c0]
    );
    let data = &sec(&o, ".data").data;
    assert_eq!(words(&data[..20]), [1, 2, 3, 3, 16]);
    assert_eq!(words(&data[28..32]), [32], "forward difference of two labels");
    assert_eq!(sec(&o, ".data").relocs, vec![(20, 257, ".data".to_string(), 4)]);
    assert!(o.symbols.iter().all(|s| s.name != "1" && s.name != "2"));
}

#[test]
fn numeric_local_labels_in_replayed_statements() {
    let src = "\
        .data; .rept 2; .rept 2
        1: .long 1f - 1b, 4294967295f - 1b
        4294967295: .long 4294967295b - 1b
        1:; .endr; .endr";
    for arch in [Arch::Aarch64, Arch::X86_64] {
        let o = obj(src, arch);
        let data = sec(&o, ".data");
        assert_eq!(words(&data.data), [12, 8, 8].repeat(4));
        assert!(data.relocs.is_empty());
        // Earlier iterations are defined; the last forward references on the
        // same source line stay distinct, ordered and free of duplicates.
        let err = assemble(".rept 4\n1: 3: .long 3f, 1f, 3f\n.endr", arch).unwrap_err();
        let msgs: Vec<_> = err.diagnostics.iter().map(|d| (d.line, d.message.as_str())).collect();
        assert_eq!(
            msgs,
            [
                (2, "forward reference to undefined local label `3`"),
                (2, "forward reference to undefined local label `1`"),
            ]
        );
        // A definition must not wrap to a smaller number, even before the u32 check.
        for bad in ["4294967296", "9999999999", "18446744073709551617"] {
            for stmt in [format!("{bad} : nop"), format!(".long {bad}f"), format!(".long {bad}b")] {
                let err = assemble(&format!("nop\n{stmt}"), arch).expect_err(&stmt);
                assert_eq!(err.line(), 2);
                assert_eq!(err.diagnostics[0].message, "local label number out of range", "{stmt}");
            }
        }
        for bad in ["0x10000000000000001", "02000000000000000000001", &format!("0b1{}1", "0".repeat(63))] {
            let err = assemble(&format!("{bad}: nop"), arch).expect_err(bad);
            assert_eq!(err.diagnostics[0].message, "local label number out of range");
        }
        // Ordinary data constants still use the low 64 bits.
        let data = obj(".data; .quad 18446744073709551617", arch);
        assert_eq!(sec(&data, ".data").data, 1u64.to_le_bytes());
    }
}

#[test]
fn utf8_names_and_quoted_sections() {
    let src = r#"
        # 🧭
        .section ".data\055中","aw",@progbits
        .globl É_中$1
        É_中$1: .ascii "á中🧭\n" // 🧭
        .pushsection .data-中 /* "á" */
        .quad É_中$1, é_中$1
        .popsection
        .section "name\377"
        .ascii "\377"
    "#;
    for arch in [Arch::Aarch64, Arch::X86_64] {
        let o = obj(src, arch);
        // Escaped non-UTF-8 bytes are decoded lossily for names, not for data.
        assert_eq!(sec(&o, "name\u{fffd}").data, [0xff]);
        let data = sec(&o, ".data-中");
        let bytes = "á中🧭\n".as_bytes();
        assert_eq!(&data.data[..bytes.len()], bytes);
        assert_eq!(data.relocs.len(), 2);
        for (i, name) in ["É_中$1", "é_中$1"].iter().enumerate() {
            assert_eq!(data.relocs[i].0, (bytes.len() + 8 * i) as u64);
            assert_eq!(&data.relocs[i].2, name);
        }
        // String escapes are for strings/section names, not symbol identifiers.
        for bad in [r#""quoted": nop"#, r#".globl "quoted""#, r#".quad "quoted""#, r"a\055b: nop"] {
            assert!(assemble(bad, arch).is_err(), "{bad}");
        }
    }
}

#[test]
fn comments_and_statement_separators() {
    let a64 = "
// line comment
# hash comment at line start
        nop     // trailing comment
        nop     /* block
                   comment spanning lines */ ; nop
";
    assert_eq!(sec(&obj(a64, Arch::Aarch64), ".text").size, 12);
    let x86 = "
# hash comment
        nop     # trailing comment
        nop; nop /* block */ ; ret
";
    assert_eq!(sec(&obj(x86, Arch::X86_64), ".text").data, [0x90, 0x90, 0x90, 0xc3]);
}

#[test]
fn cfi_and_bookkeeping_directives_are_accepted() {
    let src = "
        .file   \"x.c\"
        .ident  \"GCC\"
        .text
        .cfi_startproc
        .cfi_def_cfa_offset 16
        .cfi_offset 29, -16
        .loc    1 2 3
        ret
        .cfi_endproc
";
    for arch in [Arch::Aarch64, Arch::X86_64] {
        let o = obj(src, arch);
        assert_eq!(sec(&o, ".text").size, if arch == Arch::Aarch64 { 4 } else { 1 });
        let file = o.symbols.iter().find(|s| s.ty == 4).expect("STT_FILE symbol");
        assert_eq!((file.name.as_str(), file.section.as_str()), ("x.c", "*ABS*"));
    }
}

#[test]
fn aarch64_relocation_types() {
    let src = "
        bl      f
        b       f
        b.eq    f
        cbz     x0, f
        tbz     x0, #3, f
        adr     x0, f
        adrp    x0, f
        add     x0, x0, :lo12:f
        ldrb    w1, [x0, :lo12:f]
        ldrh    w1, [x0, :lo12:f]
        ldr     w1, [x0, :lo12:f]
        ldr     x1, [x0, :lo12:f]
        adrp    x0, :got:f
        ldr     x0, [x0, :got_lo12:f]
        .data
        .quad   f + 8
        .long   f - .
        .long   f
";
    let o = obj(src, Arch::Aarch64);
    let types: Vec<(u64, u32)> = sec(&o, ".text").relocs.iter().map(|r| (r.0, r.1)).collect();
    assert_eq!(
        types,
        [
            (0, 283),  // CALL26
            (4, 282),  // JUMP26
            (8, 280),  // CONDBR19
            (12, 280), // CONDBR19
            (16, 279), // TSTBR14
            (20, 274), // ADR_PREL_LO21
            (24, 275), // ADR_PREL_PG_HI21
            (28, 277), // ADD_ABS_LO12_NC
            (32, 278), // LDST8_ABS_LO12_NC
            (36, 284), // LDST16_ABS_LO12_NC
            (40, 285), // LDST32_ABS_LO12_NC
            (44, 286), // LDST64_ABS_LO12_NC
            (48, 311), // ADR_GOT_PAGE
            (52, 312), // LD64_GOT_LO12_NC
        ]
    );
    assert!(sec(&o, ".text").relocs.iter().all(|r| r.2 == "f" && r.3 == 0));
    assert_eq!(
        sec(&o, ".data").relocs,
        vec![
            (0, 257, "f".to_string(), 8),  // ABS64
            (8, 261, "f".to_string(), 0),  // PREL32
            (12, 258, "f".to_string(), 0), // ABS32
        ]
    );
}

#[test]
fn x86_64_relocation_types() {
    let src = "
        call    f
        jmp     f
        leaq    f(%rip), %rax
        movq    f@GOTPCREL(%rip), %rax
        call    *f@GOTPCREL(%rip)
        movq    $f, %rax
        movl    $f, %eax
        movabsq $f, %rax
        call    f@PLT
        cmpl    $1, f(%rip)
        .data
        .quad   f
        .long   f - .
";
    let o = obj(src, Arch::X86_64);
    assert_eq!(
        sec(&o, ".text").relocs,
        vec![
            (1, 4, "f".to_string(), -4),   // PLT32
            (6, 4, "f".to_string(), -4),   // PLT32
            (13, 2, "f".to_string(), -4),  // PC32
            (20, 42, "f".to_string(), -4), // REX_GOTPCRELX
            (26, 41, "f".to_string(), -4), // GOTPCRELX
            (33, 11, "f".to_string(), 0),  // 32S
            (38, 10, "f".to_string(), 0),  // 32
            (44, 1, "f".to_string(), 0),   // 64
            (53, 4, "f".to_string(), -4),  // PLT32
            (59, 2, "f".to_string(), -5),  // PC32, one immediate byte after the field
        ]
    );
    assert_eq!(
        sec(&o, ".data").relocs,
        vec![(0, 1, "f".to_string(), 0), (8, 2, "f".to_string(), 0)]
    );
}

#[test]
fn x86_64_branches_relax_between_rel8_and_rel32() {
    let size = |src: &str| sec(&obj(src, Arch::X86_64), ".text").data.clone();
    let near = size("jmp 1f\n.skip 127\n1: ret\n");
    assert_eq!(&near[..2], [0xeb, 0x7f]);
    let far = size("jmp 1f\n.skip 128\n1: ret\n");
    assert_eq!(&far[..5], [0xe9, 0x80, 0, 0, 0]);
    let jcc = size("jne 1f\n.skip 128\n1: ret\n");
    assert_eq!(&jcc[..6], [0x0f, 0x85, 0x80, 0, 0, 0]);
    let back = size("1: .skip 126\njmp 1b\n");
    assert_eq!(&back[126..], [0xeb, 0x80]);
    let back_far = size("1: .skip 127\njmp 1b\n");
    assert_eq!(&back_far[127..], [0xe9, 0x7c, 0xff, 0xff, 0xff]);
    // Both branches fit in rel8 ...
    let chain = size("jmp 1f\njmp 2f\n.skip 124\n1: .skip 3\n2: ret\n");
    assert_eq!(&chain[..4], [0xeb, 0x7e, 0xeb, 0x7f]);
    // ... until the second one has to grow, which pushes the first out of range too.
    let chain = size("jmp 1f\njmp 2f\n.skip 124\n1: .skip 4\n2: ret\n");
    assert_eq!(&chain[..10], [0xe9, 0x81, 0, 0, 0, 0xe9, 0x80, 0, 0, 0]);
}

#[test]
fn diagnostics_carry_line_numbers_for_every_error() {
    let src = "nop\nfrobnicate x0\n  add x0, x1\n.quad 1\nmov x0, #0x123456789\nret\n";
    let err = assemble(src, Arch::Aarch64).expect_err("three bad lines");
    let lines: Vec<usize> = err.diagnostics.iter().map(|d| d.line).collect();
    assert_eq!(lines, [2, 3, 5]);
    assert_eq!(err.line(), 2);
    assert!(err.diagnostics[0].message.contains("frobnicate"), "{}", err.diagnostics[0].message);
    let text = err.to_string();
    assert!(text.starts_with("line 2: "), "{text}");
    assert!(text.contains("\nline 5: "), "{text}");

    let err = assemble("ret\nmovq %rax\nbogus\n", Arch::X86_64).expect_err("two bad lines");
    assert_eq!(err.diagnostics.iter().map(|d| d.line).collect::<Vec<_>>(), [2, 3]);

    // Errors that are only detectable after layout still point at their statement.
    let err = assemble("nop\nb.eq far\n.skip 0x200000\nfar: ret\n", Arch::Aarch64).expect_err("range");
    assert_eq!(err.line(), 2);
    let err = assemble("nop\n.long undefined_a - undefined_b\n", Arch::X86_64).expect_err("difference");
    assert_eq!(err.line(), 2);
    let err = assemble("foo: nop\nfoo: nop\n", Arch::Aarch64).expect_err("redefinition");
    assert_eq!(err.line(), 2);
    let err = assemble("nop\n.if 1\nnop\n", Arch::Aarch64).expect_err("unterminated .if");
    assert!(!err.diagnostics.is_empty());
}

#[test]
fn unsupported_constructs_are_rejected_not_miscompiled() {
    for (src, arch) in [
        (".macro m\nnop\n.endm\n", Arch::Aarch64),
        ("ldr x0, =0x1234\n", Arch::Aarch64),
        (".intel_syntax noprefix\nmov rax, rbx\n", Arch::X86_64),
        ("ldur x0, [x1, #8]!\n", Arch::Aarch64),
        ("cset w0, al\n", Arch::Aarch64),
        ("add x0, x1, #0x5000, lsl #0\n", Arch::Aarch64),
        ("lock addl %eax, %ebx\n", Arch::X86_64),
        ("movb $0x100, %al\n", Arch::X86_64),
        ("addq $0x80000000, %rax\n", Arch::X86_64),
        ("movl (%rax,%rsp), %eax\n", Arch::X86_64),
        ("movb %ah, %r8b\n", Arch::X86_64),
        ("vaddps %zmm0, %zmm1, %zmm2\n", Arch::X86_64),
    ] {
        assert!(assemble(src, arch).is_err(), "`{}` must be rejected", src.trim());
    }
}

#[test]
fn module_api_exposes_sections_symbols_and_relocations() {
    let m = assemble_module(MIXED, Arch::Aarch64).unwrap();
    let text = m.section(".text").expect(".text");
    assert_eq!(text.data.len(), 24);
    assert_eq!(text.relocs.len(), 3);
    assert_eq!(m.reloc_target_name(&text.relocs[0]), "helper");
    assert_eq!(m.reloc_target_name(&text.relocs[1]), ".data");
    let entry = m.symbols.iter().find(|s| s.name == "entry").unwrap();
    assert_eq!(entry.binding, Binding::Global);
    assert!(matches!(entry.section, SymbolSection::Section(_)));
    let helper = m.symbols.iter().find(|s| s.name == "helper").unwrap();
    assert_eq!(helper.section, SymbolSection::Undefined);
    assert_eq!(m.to_elf(), assemble(MIXED, Arch::Aarch64).unwrap());
    assert_eq!(Arch::parse("arm64"), Some(Arch::Aarch64));
    assert_eq!(Arch::parse("x86-64"), Some(Arch::X86_64));
    assert_eq!(Arch::parse("riscv64"), None);
}

#[test]
fn inline_templates_expand_gnu_operand_references() {
    let ops = [InlineOperand::new("x3"), InlineOperand::named("ptr", "[x9]"), InlineOperand::new("#4")];
    let template = "1: ldaxr %w0, %[ptr]\n add %0, %0, %2\n stlxr w16, %x0, %1";
    let text = expand_inline_template(template, Arch::Aarch64, &ops).unwrap();
    assert_eq!(text, "1: ldaxr w3, [x9]\n add x3, x3, #4\n stlxr w16, x3, [x9]");

    let ops = [InlineOperand::new("%rax"), InlineOperand::named("mem", "8(%rdi)"), InlineOperand::new("$5")];
    let text = expand_inline_template(
        "lock; xaddl %k0, %[mem]\n movb %b0, %%cl\n {addq|add} %2, %q0\n movw %w0, %%dx",
        Arch::X86_64,
        &ops,
    )
    .unwrap();
    assert_eq!(text, "lock; xaddl %eax, 8(%rdi)\n movb %al, %cl\n addq $5, %rax\n movw %ax, %dx");

    let bad_templates =
        ["mov %3, %0", "mov %[nope], %0", "mov %[mem, %0", "mov %99999999999999999999999, %0", "{a|b"];
    for bad in bad_templates {
        assert!(expand_inline_template(bad, Arch::X86_64, &ops).is_err(), "`{bad}`");
    }
    // A single `%` that is not an operand reference names a register on x86-64 (basic
    // asm bodies are passed through unchanged) but is an error on AArch64.
    assert_eq!(expand_inline_template("mov %rax, %0", Arch::X86_64, &ops).unwrap(), "mov %rax, %rax");
    assert!(expand_inline_template("mov x0, %", Arch::Aarch64, &ops).is_err());
}

#[test]
fn inline_bodies_assemble_to_the_expected_encodings() {
    // Timer read and a full barrier, as used by UCX on AArch64.
    let m = assemble_inline("mrs %0, cntvct_el0\n dmb ish\n isb", Arch::Aarch64, &[InlineOperand::new("x3")])
        .unwrap();
    assert_eq!(words(&m.section(".text").unwrap().data), [0xd53b_e043, 0xd503_3bbf, 0xd503_3fdf]);

    // Atomic fetch-and-add on x86-64.
    let ops = [InlineOperand::new("%esi"), InlineOperand::new("(%rdi)")];
    let m = assemble_inline("lock; xaddl %0, %1", Arch::X86_64, &ops).unwrap();
    assert_eq!(m.section(".text").unwrap().data, [0xf0, 0x0f, 0xc1, 0x37]);

    // rdtsc into edx:eax followed by the usual combine.
    let m = assemble_inline("rdtsc\n shlq $32, %%rdx\n orq %%rdx, %%rax", Arch::X86_64, &[]).unwrap();
    assert_eq!(m.section(".text").unwrap().data, [0x0f, 0x31, 0x48, 0xc1, 0xe2, 0x20, 0x48, 0x09, 0xd0]);

    let err = assemble_inline("nop\n bogus %0", Arch::Aarch64, &[InlineOperand::new("x1")]).unwrap_err();
    assert_eq!(err.line(), 2);
}

#[test]
fn command_line_driver_writes_objects_and_reports_errors() {
    let exe = env!("CARGO_BIN_EXE_gpucc-as");
    let dir = scratch("cli");
    let good = dir.join("good.s");
    let bad = dir.join("bad.s");
    let out = dir.join("good.o");
    std::fs::write(&good, "\t.globl f\nf:\tmovl $1, %eax\n\tret\n").unwrap();
    std::fs::write(&bad, "\tret\n\tbogus %eax\n").unwrap();

    let run = Command::new(exe).arg("-o").arg(&out).arg("--target=x86_64").arg(&good).output().unwrap();
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    let o = parse_elf(&std::fs::read(&out).unwrap()).unwrap();
    assert_eq!(o.machine, 62);
    assert_eq!(sec(&o, ".text").data, [0xb8, 1, 0, 0, 0, 0xc3]);

    // `--target ARCH` as two arguments, and the same source for the other architecture.
    let out_a64 = dir.join("a64.o");
    let src_a64 = dir.join("a64.s");
    std::fs::write(&src_a64, "f:\tmov w0, #1\n\tret\n").unwrap();
    let run =
        Command::new(exe).args(["--target", "aarch64", "-o"]).arg(&out_a64).arg(&src_a64).output().unwrap();
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    assert_eq!(parse_elf(&std::fs::read(&out_a64).unwrap()).unwrap().machine, 183);

    let bad_out = dir.join("bad.o");
    let run = Command::new(exe).arg("-o").arg(&bad_out).arg("--target=x86_64").arg(&bad).output().unwrap();
    assert_eq!(run.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(stderr.contains("bad.s:2: Error:"), "{stderr}");
    assert!(!bad_out.exists(), "no object is written when assembly fails");

    let run = Command::new(exe).arg("--target=sparc").arg(&good).output().unwrap();
    assert_eq!(run.status.code(), Some(2));
    let run = Command::new(exe).output().unwrap();
    assert_eq!(run.status.code(), Some(2), "missing input file");
    let run = Command::new(exe).arg("--help").output().unwrap();
    assert!(run.status.success());
    assert!(String::from_utf8_lossy(&run.stdout).contains("--target"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Small deterministic generator (xorshift) so the robustness test needs no crates.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

/// Mutated corpus lines must produce an object or diagnostics, never a panic, and
/// whatever is accepted must still be a well-formed ELF file.
#[test]
fn malformed_input_never_panics() {
    const JUNK: &[&str] = &[
        ",", "#", "$", "%", "(", ")", "[", "]", "!", ":", ";", "-", "+", "*", "/", "<<", "\"", "'", ".",
        "@", "0x", "99999999999999999999", "-9223372036854775808", " ", "\n", "lsl", "%rax", "x31", "sp",
        "1b", "9f", ".align", ".section", ".rept", ".if", ".endif", ".set", "=", "{", "}", "\\", "\t", "é",
    ];
    let targets = [
        ("aarch64.txt", Arch::Aarch64, 0x9e37_79b9_7f4a_7c15u64),
        ("x86_64.txt", Arch::X86_64, 0x2545_f491_4f6c_dd1d),
    ];
    for (file, arch, seed) in targets {
        let corpus = load_corpus(file);
        let mut rng = Rng(seed);
        let mut accepted = 0usize;
        for round in 0..20_000 {
            let pick = rng.below(corpus.len());
            let mut text: Vec<char> = snippet_source(&corpus[pick].text).chars().collect();
            for _ in 0..1 + rng.below(3) {
                let at = rng.below(text.len() + 1).min(text.len());
                match rng.below(6) {
                    0 if !text.is_empty() => {
                        let i = at.min(text.len() - 1);
                        text.remove(i);
                    }
                    1 => text.truncate(at),
                    2 => {
                        let junk: Vec<char> = JUNK[rng.below(JUNK.len())].chars().collect();
                        text.splice(at..at, junk);
                    }
                    3 if text.len() > 1 => {
                        let (i, other) = (at.min(text.len() - 1), rng.below(text.len()));
                        text.swap(i, other);
                    }
                    4 => {
                        let pick = rng.below(corpus.len());
                        let other: Vec<char> = snippet_source(&corpus[pick].text).chars().collect();
                        let cut = rng.below(other.len() + 1);
                        text.splice(at..at, other[cut..].iter().copied());
                    }
                    _ => {
                        let end = (at + rng.below(8)).min(text.len());
                        text.drain(at..end);
                    }
                }
            }
            let src: String = text.into_iter().collect();
            let result = std::panic::catch_unwind(|| assemble(&src, arch));
            match result {
                Ok(Ok(bytes)) => {
                    accepted += 1;
                    parse_elf(&bytes)
                        .unwrap_or_else(|e| panic!("round {round}: invalid ELF ({e}) for {src:?}"));
                }
                Ok(Err(err)) => assert!(!err.diagnostics.is_empty(), "round {round}: empty error for {src:?}"),
                Err(_) => panic!("round {round}: assembler panicked on {src:?}"),
            }
        }
        assert!(accepted > 100, "{file}: mutations should still leave many valid inputs ({accepted})");
    }
}

/// Insert two-, three- and four-byte characters at every byte boundary of ASCII
/// statements, including both sides of the fixed-width SIMD mnemonic suffix.
#[test]
fn utf8_boundary_mutations_never_panic() {
    for arch in [Arch::Aarch64, Arch::X86_64] {
        for ch in ['é', '中', '🧭'] {
            for literal in [format!("'{ch}"), format!("'\\{ch}")] {
                let err = assemble(&format!("nop\n.byte {literal}"), arch).unwrap_err();
                assert_eq!(err.line(), 2);
                assert_eq!(err.diagnostics[0].message, "invalid multibyte character constant");
            }
            for seed in [
                "cmp", "vCmPEqPS", "cmpl", "vCmP1234567890123456789012345678", "prfm PLDL1KEEP, [x0]",
                "mov x0, x1", "movq %rax,%rbx",
                ".cfi_startproc; .cfi_def_cfa x0, 8; .cfi_endproc", "ABC: .quad ABC+1",
                "/* ... */ .ascii \"a\\nb\" // ...", "# ...\n.byte 'a'", ".byte '\\x41'", "1: .long 1b",
            ] {
                for pos in 0..=seed.len() {
                    let mut src = seed.to_owned();
                    src.insert(pos, ch);
                    match assemble(&src, arch) {
                        Ok(bytes) => {
                            parse_elf(&bytes).expect(&src);
                        }
                        Err(err) => assert!(!err.diagnostics.is_empty(), "{arch:?}: {src:?}"),
                    }
                }
            }
        }
    }
}

#[test]
fn nested_rept_budget_and_stack_depth() {
    // Each individual charge fits; the combined expansion is far too large.
    let src = ".rept 1000000\n.rept 1000000\nnop\n.endr\n.endr\nbogus";
    for arch in [Arch::Aarch64, Arch::X86_64] {
        let err = assemble(src, arch).unwrap_err();
        assert_eq!(err.diagnostics.len(), 2);
        assert_eq!(err.line(), 2);
        assert_eq!(err.diagnostics[0].message, "`.rept` expands to too many statements");
        assert_eq!(err.diagnostics[1].line, 6);
    }
    // The budget includes one unit per visit even for an empty body.
    // 32 * (3 + 524285) == 2^24: no false overflow at the exact bound.
    let exact = ".rept 32; .rept 524285; .endr; .endr; nop";
    assert_eq!(sec(&obj(exact, Arch::X86_64), ".text").data, [0x90]);
    // Unlike a fixed literal in an unconditional body, these inner counts
    // cannot be multiplied by the outer count. Only the first visit is large.
    for body in [
        ".rept n; .endr; .set n, 0",
        ".if n; .rept 1000000; .endr; .endif; .set n, 0",
    ] {
        let src = format!(".set n, 1000000; .rept 20; {body}; .byte 1; .endr");
        assert_eq!(sec(&obj(&src, Arch::X86_64), ".text").data, [1; 20]);
    }
    // A deeply nested, budget-compliant input must not exhaust the thread stack.
    let src = format!("{}nop\n{}ret", ".rept 1\n".repeat(2048), ".endr\n".repeat(2048));
    assert_eq!(assemble(&src, Arch::X86_64).unwrap(), assemble("nop;ret", Arch::X86_64).unwrap());
}

/// Inputs that would need absurd amounts of memory or time are diagnosed instead.
#[test]
fn resource_limits_are_reported_as_errors() {
    for (src, arch) in [
        (".skip 0x7fffffffffff\n", Arch::X86_64),
        (".data\n.fill 0x40000000, 8, 1\n", Arch::Aarch64),
        ("nop\n.p2align 31\nnop\n", Arch::Aarch64),
        (
            ".rept 1000000\n.rept 1000000\nnop;nop;nop;nop;nop;nop;nop;nop\nnop;nop;nop;nop;nop;nop;nop;nop\n\
             .endr\n.endr\n",
            Arch::X86_64,
        ),
        (".rept 100000\nbogus\n.endr\n", Arch::Aarch64),
        (".bss\n.zero 0x7fffffffffffffff\n.zero 0x7fffffffffffffff\n", Arch::X86_64),
        (".lcomm a, 0x7fffffffffffffff\n.lcomm b, 0x7fffffffffffffff\n", Arch::Aarch64),
    ] {
        let err = assemble(src, arch).expect_err(src);
        assert!(!err.diagnostics.is_empty() && err.diagnostics.len() <= 1000, "{src}");
    }
    let err = assemble(".rept 100000\nbogus\n.endr\nalso_bogus\n", Arch::X86_64).unwrap_err();
    assert_eq!(err.diagnostics.len(), 1001, "repeated errors are capped, later ones still reported");
    assert_eq!(err.diagnostics.last().map(|d| d.line), Some(4));
    // Ordinary uses of the same directives are unaffected, and every error of a large
    // input is still reported.
    let o = obj(".rept 1000\nnop\n.endr\n.bss\n.zero 0x10000000\n", Arch::X86_64);
    assert_eq!((sec(&o, ".text").size, sec(&o, ".bss").size), (1000, 0x1000_0000));
    let many = "bogus\n".repeat(5000);
    assert_eq!(assemble(&many, Arch::Aarch64).unwrap_err().diagnostics.len(), 5000);
}
