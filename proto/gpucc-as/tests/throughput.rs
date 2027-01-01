//! Run with `cargo test --release -p gpucc-as --test throughput -- --nocapture`.
//! Time only assembly through ELF serialization, not source generation or validation.

mod common;

use std::time::Instant;

use gpucc_as::{Arch, assemble};

#[test]
fn deterministic_50k_instructions() {
    const BLOCKS: usize = 10_000;
    const INSTRUCTIONS: usize = 5 * BLOCKS;
    // Each block assembles to exactly 20 bytes and one relocation (checked with GNU as).
    for (arch, machine, block, code, rtype, addend) in [
        (
            Arch::Aarch64,
            object::elf::EM_AARCH64,
            "add x0, x1, x2\nsub x3, x4, #1\nldr x5, [x6, #8]\neor x7, x7, x8\nbl external\n",
            [
                0x20, 0x00, 0x02, 0x8b, 0x83, 0x04, 0x00, 0xd1, 0xc5, 0x04, 0x40, 0xf9,
                0xe7, 0x00, 0x08, 0xca, 0x00, 0x00, 0x00, 0x94,
            ],
            object::elf::R_AARCH64_CALL26,
            0,
        ),
        (
            Arch::X86_64,
            object::elf::EM_X86_64,
            "movq %rax, %rbx\naddq $1, %rax\nmovq 8(%rsp), %rdi\nxorq %rcx, %rdx\ncall external\n",
            [
                0x48, 0x89, 0xc3, 0x48, 0x83, 0xc0, 0x01, 0x48, 0x8b, 0x7c, 0x24, 0x08,
                0x48, 0x31, 0xca, 0xe8, 0x00, 0x00, 0x00, 0x00,
            ],
            object::elf::R_X86_64_PLT32,
            -4,
        ),
    ] {
        // Lex every line of the timed input, including repeated symbol references.
        let src = block.repeat(BLOCKS);
        let start = Instant::now();
        let bytes = assemble(&src, arch).unwrap();
        let elapsed = start.elapsed().as_secs_f64();
        let rate = INSTRUCTIONS as f64 / elapsed;
        eprintln!(
            "{arch:?}: {INSTRUCTIONS} instructions in {:.3} ms ({rate:.0} insts/s, {:.3} M insts/s)",
            elapsed * 1e3,
            rate / 1e6,
        );

        let obj = common::parse_elf(&bytes).unwrap();
        assert_eq!((obj.machine, obj.etype), (machine, object::elf::ET_REL));
        let text = obj.sections.iter().find(|s| s.name == ".text").unwrap();
        assert_eq!(text.data.len(), code.len() * BLOCKS);
        assert_eq!(text.relocs.len(), BLOCKS);
        for (i, (off, ty, target, a)) in text.relocs.iter().enumerate() {
            let start = i * code.len();
            assert_eq!(text.data[start..start + code.len()], code);
            assert_eq!(*off, (start + 16) as u64);
            assert_eq!((*ty, target.as_str(), *a), (rtype, "external", addend));
        }
        assert!(bytes == assemble(&src, arch).unwrap(), "{arch:?}: non-deterministic ELF");

        // Replaying the same five statements must produce the same complete object.
        let replay = format!(".rept {BLOCKS}\n{block}.endr\n");
        assert!(bytes == assemble(&replay, arch).unwrap(), "{arch:?}: different ELF with .rept");
    }
}

#[test]
fn nested_replay_preserves_names_and_source_lines() {
    let src = r#"
        .set i, 0
        .REPT 2; .rept 3
        .pushsection .data.α,"aw",@progbits
        .set i, i+1
        .if i == 4
        .ascii "x\n"
        .else
        .byte i
        .endif
        .popsection
        .endr; .ENDR
        .section ".data.α"
        .quad Sym, sym, Sym"#;
    let flat = ".set i, 6\n.section .data.α,\"aw\",@progbits\n.byte 1,2,3,120,10,5,6\n.quad Sym,sym,Sym";
    for arch in [Arch::Aarch64, Arch::X86_64] {
        assert_eq!(assemble(src, arch).unwrap(), assemble(flat, arch).unwrap());
        let err = assemble(".rept 2\n; .rept 2; bogus\n.endr; .endr\nalso_bogus", arch).unwrap_err();
        let lines: Vec<_> = err.diagnostics.iter().map(|e| e.line).collect();
        assert_eq!(lines, [2, 2, 2, 2, 4]);
    }
}
