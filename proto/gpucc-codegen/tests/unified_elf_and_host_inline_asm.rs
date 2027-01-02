//! Regression tests for unified `object::elf` single-pass `.o` emission, direct
//! `gpucc_as::Module` fusion (zero post-hoc ELF64 binary surgery), `STB_LOCAL`
//! `__gpucc_host_iasm_*` internalization, `SHN_XINDEX` (`>= 0xff00` sections),
//! COMDAT `SHT_GROUP`, and Nixpkgs `ucx` AArch64 inline-asm patterns.

mod common;

use std::fs;
use std::process::Command;

use crate::common::compile_to_target;
use gpucc_algebra::SequentialBackend;
use gpucc_as::{Arch as AsArch, assemble_module};
use gpucc_codegen::elf_obj::{Elf64ObjectBuilder, FuncSection};
use gpucc_codegen::host_inline_asm::lower_tu_host_asm_module;
use gpucc_codegen::{EmitOptions, emit_target_artifact_with_asm_and_backend};
use gpucc_fe::compile_pipeline_for_target;
use gpucc_ir::TargetArch;
use gpucc_ir::mir::{HOST_INLINE_ASM_STUB_PREFIX, SymLinkage};
use gpucc_ld::{InputSpec, LinkerConfig, MappedInput, link_input_specs};
use object::LittleEndian as LE;
use object::elf::{EM_AARCH64, EM_X86_64};
use object::elf::{
    FileHeader64, GRP_COMDAT, SHN_LORESERVE, SHN_XINDEX, SHT_GROUP, SHT_SYMTAB, SHT_SYMTAB_SHNDX,
    STB_LOCAL, Sym64,
};
use object::read::elf::{FileHeader, SectionHeader, Sym};

#[test]
fn single_pass_host_inline_asm_and_top_level_asm_fusion_internalizes_helpers_and_is_deterministic()
{
    let c_src = r#"
extern int top_asm_fn(int x);
__attribute__((__symver_pair__("top_asm_fn", "top_asm_fn@@VER_1")));

int c_callback(int v) {
    return v + 5;
}

int compute_both(int a, int b) {
    int sum = 0;
    asm volatile("nop" ::: "memory");
    sum = a + b;
    return top_asm_fn(sum);
}
"#;

    let arm_top = "\
.section .text.comdat_demo,\"axG\",@progbits,comdat_demo,comdat
.weak comdat_demo
.type comdat_demo, @function
comdat_demo:
  mov w0, #1
  ret
.text
.globl top_asm_fn
.type top_asm_fn, @function
top_asm_fn:
  stp x29, x30, [sp, #-16]!
  add w0, w0, #10
  bl c_callback
  ldp x29, x30, [sp], #16
  ret
";
    let x86_top = "\
.section .text.comdat_demo,\"axG\",@progbits,comdat_demo,comdat
.weak comdat_demo
.type comdat_demo, @function
comdat_demo:
  movl $1, %eax
  ret
.text
.globl top_asm_fn
.type top_asm_fn, @function
top_asm_fn:
  addl $10, %edi
  jmp c_callback
";

    let backend = SequentialBackend;
    for (target, top_asm) in [
        (TargetArch::AArch64, arm_top),
        (TargetArch::X86_64, x86_top),
    ] {
        let mut pipe1 =
            compile_pipeline_for_target(&[("fused.c", c_src)], target, &backend).expect("pipeline")
            .into_mir_pipeline();
        let asm_mod1 = lower_tu_host_asm_module(
            &mut pipe1.split.host,
            &[top_asm.to_string()],
            target,
            "fused.c#0",
        )
        .expect("lower_tu_host_asm_module")
        .expect("some asm module");
        let bytes1 = emit_target_artifact_with_asm_and_backend(
            &pipe1,
            target,
            &EmitOptions::default(),
            Some(&asm_mod1),
            &backend,
        )
        .expect("emit unified .o");

        // Verify 100% byte-deterministic emission across repeated runs.
        let mut pipe2 =
            compile_pipeline_for_target(&[("fused.c", c_src)], target, &backend).expect("pipeline")
            .into_mir_pipeline();
        let asm_mod2 = lower_tu_host_asm_module(
            &mut pipe2.split.host,
            &[top_asm.to_string()],
            target,
            "fused.c#0",
        )
        .unwrap()
        .unwrap();
        let bytes2 = emit_target_artifact_with_asm_and_backend(
            &pipe2,
            target,
            &EmitOptions::default(),
            Some(&asm_mod2),
            &backend,
        )
        .unwrap();
        assert_eq!(bytes1, bytes2, "unified ELF64 emission must be 100% byte-deterministic");

        let parsed = common::parse_elf64(&bytes1);
        // 1. Every `__gpucc_host_iasm_*` symbol must be internalized as `STB_LOCAL` (`< sh_info`)
        //    in its own `.text.__gpucc_host_iasm_*` section!
        let iasm_syms: Vec<_> = parsed
            .symbols
            .iter()
            .filter(|s| s.name.starts_with(HOST_INLINE_ASM_STUB_PREFIX))
            .collect();
        assert_eq!(iasm_syms.len(), 1, "expected 1 inline-asm helper stub");
        assert_eq!(iasm_syms[0].bind, STB_LOCAL, "inline-asm helper must be STB_LOCAL");
        assert!(iasm_syms[0].shndx != 0, "inline-asm helper must be defined in this .o");
        assert!(
            parsed
                .sections
                .iter()
                .any(|s| s.name == format!(".text.{}", iasm_syms[0].name)),
            "inline-asm helper must reside in its own per-stub .text section for --gc-sections"
        );

        // 2. `.symver` (`top_asm_fn@@VER_1`) resolved directly against top-level `asm` definition,
        //    and bidirectional C <-> asm calls leave zero spurious `SHN_UNDEF` entries!
        let top_sym = parsed.defined_symbol("top_asm_fn").expect("top_asm_fn defined");
        let ver_sym = parsed
            .defined_symbol("top_asm_fn@@VER_1")
            .expect("top_asm_fn@@VER_1 resolved against top_asm_fn");
        assert_eq!(ver_sym.shndx, top_sym.shndx);
        assert_eq!(ver_sym.value, top_sym.value);
        assert!(
            !parsed
                .symbols
                .iter()
                .any(|s| s.shndx == 0 && (s.name == "top_asm_fn" || s.name == "c_callback")),
            "defined C and top-level asm symbols must not appear as SHN_UNDEF"
        );

        // 3. COMDAT `SHT_GROUP` (`GRP_COMDAT`) section from fused `AssembledModule` is valid!
        let ehdr = FileHeader64::<LE>::parse(bytes1.as_slice()).expect("valid ELF64 header");
        let shdrs = ehdr.sections(LE, bytes1.as_slice()).expect("section table");
        let grp_sh = shdrs
            .iter()
            .find(|s| s.sh_type(LE) == SHT_GROUP)
            .expect("expected SHT_GROUP section for comdat_demo");
        let grp_data = grp_sh.data(LE, bytes1.as_slice()).unwrap();
        let grp_flag = u32::from_le_bytes(grp_data[0..4].try_into().unwrap());
        assert_eq!(grp_flag, GRP_COMDAT);
    }
}

#[test]
fn ucx_aarch64_adjacent_string_inline_asm_narrow_mrs_and_dc_ic_compile_and_execute() {
    // Reproduces all 4 patterns from Nixpkgs `ucx` (`<ucs/arch/aarch64/cpu.h>` & `bitops.h`):
    // 1. Multi-line adjacent string literals: `"mov %w0, %w1 \n"\n"nop \n"`
    // 2. Macro-expanded adjacent string literals: `"dsb " "ish"` and `"isb " ""`
    // 3. Narrow 32-bit C `unsigned` output with unmodified `%0` in `mrs %0, ctr_el0`
    // 4. `dc cvau, %0` and `ic ivau, %0` cache-maintenance system instructions
    let ucx_c = r#"
static int ucx_ilog2_u32(unsigned n) {
    int bit = 0;
    asm ("clz %w0, %w1" : "=r" (bit) : "r" (n));
    return 31 - bit;
}

static unsigned ucx_read_ctr_and_barriers(void *addr) {
    unsigned long tmp = 0;
    asm volatile ("ldaxrb %w0, [%1] \n"
                  "nop              \n"
                  : "=&r"(tmp)
                  : "r"(addr)
                  : "memory");
    unsigned ctr_el0 = 0;
    asm volatile ("mrs\t%0, ctr_el0" : "=r" (ctr_el0));
    asm volatile ("dc cvau, %0" :: "r" (addr) : "memory");
    asm volatile ("dsb " "ish" :: : "memory");
    asm volatile ("ic ivau, %0" :: "r" (addr) : "memory");
    asm volatile ("dsb " "ish" :: : "memory");
    asm volatile ("isb " "" :: : "memory");
    return ctr_el0;
}

int main(void) {
    unsigned char slot = 7;
    unsigned ctr = ucx_read_ctr_and_barriers(&slot);
    unsigned icache_line = 4u << (ctr & 0xfu);
    if (icache_line < 16u || icache_line > 4096u) {
        return 91;
    }
    /* ucx_ilog2_u32(1024) == 10; 10 + 7 == 17 */
    return ucx_ilog2_u32(1024u) + (int)slot;
}
"#;

    let backend = SequentialBackend;
    // Note: exercises standalone `gpucc_fe::compile_pipeline_for_target` +
    // `emit_target_artifact_with_asm_and_backend(..., None, ...)` automatic inline-asm lowering!
    let pipe = compile_pipeline_for_target(&[("ucx_probe.c", ucx_c)], TargetArch::AArch64, &backend)
        .expect("compile UCX inline-asm C probe").into_mir_pipeline();
    let obj = emit_target_artifact_with_asm_and_backend(
        &pipe,
        TargetArch::AArch64,
        &EmitOptions {
            freestanding: true,
            pic: false,
            ..EmitOptions::default()
        },
        None,
        &backend,
    )
    .expect("emit standalone AArch64 ELF64 .o with UCX inline asm");

    let parsed = common::parse_elf64(&obj);
    assert!(
        !parsed
            .symbols
            .iter()
            .any(|s| s.name.starts_with("__gpucc_inline_asm_")),
        "no unlowered __gpucc_inline_asm_* externs may remain"
    );

    // Link with `gpucc-ld` into a standalone AArch64 executable (100% pure-Rust, works in sandbox!).
    let specs = [InputSpec {
        input: MappedInput::from_vec("ucx_probe.o", obj),
        as_needed: None,
        whole_archive: false,
    }];
    let linked = link_input_specs(&specs, &LinkerConfig::default(), false)
        .expect("gpucc-ld link UCX probe");
    assert_eq!(&linked.bytes[0..4], b"\x7fELF");

    if cfg!(target_arch = "aarch64") {
        let dir = common::scratch_dir("unified_ucx_aarch64_exec");
        let exe = dir.join("ucx_probe_exe");
        fs::write(&exe, &linked.bytes).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = fs::metadata(&exe).unwrap().permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&exe, perms).unwrap();
        }
        let status = Command::new(&exe).status().expect("run ucx_probe_exe");
        assert_eq!(status.code(), Some(17));
        let _ = fs::remove_dir_all(&dir);
    }

    // Also verify standalone `common::compile_to_target` lowers x86_64 inline asm in one pass!
    let x86_obj = compile_to_target(
        &[(
            "x86_auto.c",
            "int inc_x86(int x) { asm volatile(\"incl %0\" : \"+r\"(x)); return x; }\n",
        )],
        TargetArch::X86_64,
        &backend,
    )
    .expect("standalone x86_64 compile_to_target with inline asm");
    let x86_parsed = common::parse_elf64(&x86_obj);
    assert_eq!(x86_parsed.e_machine, EM_X86_64);
    assert!(x86_parsed.defined_symbol("inc_x86").is_some());
}

#[test]
fn elf64_object_builder_supports_shn_xindex_beyond_65280_sections() {
    let mut builder = Elf64ObjectBuilder::new(EM_AARCH64);
    let count = (SHN_LORESERVE as usize) + 20; // 65,300 function sections > 0xff00
    for i in 0..count {
        let linkage = if i == count - 1 {
            SymLinkage::Global
        } else {
            SymLinkage::Local
        };
        builder.push_func(FuncSection {
            name: format!("f{i}"),
            linkage,
            code: vec![0xc0, 0x03, 0x5f, 0xd6], // ret
            relocs: Vec::new(),
        });
    }
    let asm_mod = assemble_module(
        ".text\n.globl asm_tail_fn\n.type asm_tail_fn, @function\nasm_tail_fn:\n  ret\n",
        AsArch::Aarch64,
    )
    .unwrap();
    builder.add_asm_module(asm_mod);

    let bytes = builder.emit_bytes();
    let ehdr = FileHeader64::<LE>::parse(bytes.as_slice()).expect("parse extended ELF64 header");
    assert_eq!(ehdr.e_shnum(LE), 0, "extended section count must set e_shnum = 0");
    assert_eq!(
        ehdr.e_shstrndx(LE),
        SHN_XINDEX,
        "extended shstrtab index must set e_shstrndx = SHN_XINDEX"
    );

    let shdrs = ehdr.sections(LE, bytes.as_slice()).expect("parse extended sections");
    assert!(shdrs.len() > count);
    assert!(
        shdrs.iter().any(|s| s.sh_type(LE) == SHT_SYMTAB_SHNDX),
        "expected SHT_SYMTAB_SHNDX (.symtab_shndx) section"
    );

    let syms = shdrs
        .symbols(LE, bytes.as_slice(), SHT_SYMTAB)
        .expect("parse extended .symtab + .symtab_shndx");
    assert_ne!(syms.shndx_section().0, 0, "must bind SHT_SYMTAB_SHNDX");
    let first_global = shdrs
        .iter()
        .find(|s| s.sh_type(LE) == SHT_SYMTAB)
        .unwrap()
        .sh_info(LE) as usize;
    for (idx, sym) in syms.enumerate() {
        if idx.0 < first_global {
            assert_eq!(sym.st_bind(), STB_LOCAL, "STB_LOCAL partition violated at {}", idx.0);
        } else {
            assert_ne!(sym.st_bind(), STB_LOCAL, "non-local partition violated at {}", idx.0);
        }
    }

    let find_extended_sym = |target_name: &[u8]| -> (&Sym64<LE>, usize) {
        for (i, sym) in syms.enumerate() {
            if sym.name(LE, syms.strings()).unwrap() == target_name {
                let sec_idx = syms.shndx(LE, i).expect("defined extended section index") as usize;
                return (sym, sec_idx);
            }
        }
        panic!("symbol not found");
    };

    let (last_fn_sym, last_fn_sec) = find_extended_sym(format!("f{}", count - 1).as_bytes());
    assert_eq!(last_fn_sym.st_shndx(LE), SHN_XINDEX);
    assert_eq!(last_fn_sec, count);

    let (asm_tail_sym, asm_tail_sec) = find_extended_sym(b"asm_tail_fn");
    assert_eq!(asm_tail_sym.st_shndx(LE), SHN_XINDEX);
    assert!(asm_tail_sec > count);
}

#[test]
fn trap5_comdat_sht_group_with_relocs_local_aliases_weak_upgrade_and_shn_xindex() {
    use gpucc_ir::mir::{SymbolAlias, SymVisibility};
    use object::elf::{SHN_UNDEF, SHT_RELA, STB_GLOBAL, STB_WEAK, STT_FUNC};

    let mut builder = Elf64ObjectBuilder::new(EM_AARCH64);
    let count = (SHN_LORESERVE as usize) + 12; // > 65,280 sections -> SHN_XINDEX
    for i in 0..count {
        let (name, linkage) = if i == count - 2 {
            ("weak_overridden_fn".to_string(), SymLinkage::Weak)
        } else if i == count - 1 {
            ("high_local_target".to_string(), SymLinkage::Local)
        } else {
            (format!("sec_fn_{i}"), SymLinkage::Local)
        };
        builder.push_func(FuncSection {
            name,
            linkage,
            code: vec![0xc0, 0x03, 0x5f, 0xd6], // ret
            relocs: Vec::new(),
        });
    }

    // 1. STB_LOCAL alias targeting `high_local_target` at section >= 0xff00!
    builder.symbol_aliases.push(SymbolAlias {
        alias_name: "local_high_alias".to_string(),
        target_name: "high_local_target".to_string(),
        linkage: Some(SymLinkage::Local),
        visibility: SymVisibility::Default,
        is_symver: false,
    });
    // 2. Global alias targeting `weak_overridden_fn` (which top-level asm upgrades to STB_GLOBAL)!
    builder.symbol_aliases.push(SymbolAlias {
        alias_name: "alias_to_upgraded_fn".to_string(),
        target_name: "weak_overridden_fn".to_string(),
        linkage: Some(SymLinkage::Global),
        visibility: SymVisibility::Default,
        is_symver: false,
    });

    // 3. Fused `gpucc_as::Module` containing:
    //    - A COMDAT `SHT_GROUP` section with a relocation (so `.group` lists BOTH member + `.rela`)
    //    - A strong `.globl weak_overridden_fn` overriding C's weak definition
    //    - An explicit `.local undef_local_probe` (`AsBinding::Local` + `Undefined`)
    let asm_src = "\
.local undef_local_probe
.section .text.comdat_reloc,\"axG\",@progbits,comdat_reloc,comdat
.weak comdat_reloc
.type comdat_reloc, @function
comdat_reloc:
  bl high_local_target
  bl undef_local_probe
  ret
.section .text.strong_override,\"ax\",@progbits
.globl weak_overridden_fn
.type weak_overridden_fn, @function
weak_overridden_fn:
  mov w0, #77
  ret
";
    builder.add_asm_module(assemble_module(asm_src, AsArch::Aarch64).unwrap());

    let bytes = builder.emit_bytes();
    let ehdr = FileHeader64::<LE>::parse(bytes.as_slice()).expect("valid extended ELF64");
    assert_eq!(ehdr.e_shnum(LE), 0);
    assert_eq!(ehdr.e_shstrndx(LE), SHN_XINDEX);
    let shdrs = ehdr.sections(LE, bytes.as_slice()).expect("sections");
    let syms = shdrs.symbols(LE, bytes.as_slice(), SHT_SYMTAB).expect("symtab");

    let symtab_idx = shdrs
        .iter()
        .position(|s| s.sh_type(LE) == SHT_SYMTAB)
        .expect(".symtab index");
    let first_non_local = shdrs.section(object::read::SectionIndex(symtab_idx)).unwrap().sh_info(LE) as usize;

    // Verify strict STB_LOCAL partition (`idx < sh_info` <=> `STB_LOCAL`) across ALL symbols!
    for (idx, sym) in syms.enumerate() {
        if idx.0 < first_non_local {
            assert_eq!(sym.st_bind(), STB_LOCAL, "expected STB_LOCAL at {}", idx.0);
        } else {
            assert_ne!(sym.st_bind(), STB_LOCAL, "expected non-local at {}", idx.0);
        }
    }

    let lookup_sym = |want: &[u8]| -> (usize, &Sym64<LE>, Option<u32>) {
        for (idx, sym) in syms.enumerate() {
            if sym.name(LE, syms.strings()).unwrap() == want {
                return (idx.0, sym, syms.shndx(LE, idx));
            }
        }
        panic!("missing symbol {:?}", std::str::from_utf8(want));
    };

    // Verify `local_high_alias` is STB_LOCAL (< sh_info) and uses SHN_XINDEX matching `high_local_target`.
    let (hi_idx, hi_sym, hi_sec) = lookup_sym(b"high_local_target");
    let (al_idx, al_sym, al_sec) = lookup_sym(b"local_high_alias");
    assert!(hi_idx < first_non_local && al_idx < first_non_local);
    assert_eq!(hi_sym.st_shndx(LE), SHN_XINDEX);
    assert_eq!(al_sym.st_shndx(LE), SHN_XINDEX);
    assert_eq!(al_sec, hi_sec);

    // Verify `.local undef_local_probe` stayed `STB_LOCAL` (< sh_info) with `SHN_UNDEF` and no duplicate!
    let mut undef_local_matches = 0usize;
    for (idx, sym) in syms.enumerate() {
        if sym.name(LE, syms.strings()).unwrap() == b"undef_local_probe" {
            undef_local_matches += 1;
            assert!(idx.0 < first_non_local, "undef_local_probe must stay < sh_info");
            assert_eq!(sym.st_bind(), STB_LOCAL);
            assert_eq!(sym.st_shndx(LE), SHN_UNDEF);
        }
    }
    assert_eq!(undef_local_matches, 1);

    // Verify `weak_overridden_fn` upgraded from STB_WEAK to STB_GLOBAL at the asm section,
    // AND `alias_to_upgraded_fn` points to that exact upgraded section!
    let (_, strong_sym, strong_sec) = lookup_sym(b"weak_overridden_fn");
    let (_, upg_al_sym, upg_al_sec) = lookup_sym(b"alias_to_upgraded_fn");
    assert_eq!(strong_sym.st_bind(), STB_GLOBAL);
    assert_ne!(strong_sym.st_bind(), STB_WEAK);
    assert_eq!(strong_sym.st_type(), STT_FUNC);
    assert_eq!(upg_al_sym.st_bind(), STB_GLOBAL);
    assert_eq!(upg_al_sec, strong_sec);
    assert!(strong_sec.unwrap() as usize > count);

    // Verify COMDAT `SHT_GROUP` header links to `symtab_idx`, signature `comdat_reloc`, and
    // carries `[GRP_COMDAT, member_sec_idx (> count), rela_sec_idx (> symtab_idx)]`!
    let grp_sh = shdrs
        .iter()
        .find(|s| s.sh_type(LE) == SHT_GROUP)
        .expect("SHT_GROUP present");
    assert_eq!(grp_sh.sh_link(LE) as usize, symtab_idx);
    let (comdat_sym_idx, _, comdat_sec) = lookup_sym(b"comdat_reloc");
    assert_eq!(grp_sh.sh_info(LE) as usize, comdat_sym_idx);
    let grp_bytes = grp_sh.data(LE, bytes.as_slice()).unwrap();
    assert_eq!(grp_bytes.len(), 12, "expected GRP_COMDAT + member shndx + rela shndx");
    let w0 = u32::from_le_bytes(grp_bytes[0..4].try_into().unwrap());
    let w1 = u32::from_le_bytes(grp_bytes[4..8].try_into().unwrap());
    let w2 = u32::from_le_bytes(grp_bytes[8..12].try_into().unwrap());
    assert_eq!(w0, GRP_COMDAT);
    assert_eq!(Some(w1), comdat_sec);
    let rela_sh = shdrs.section(object::read::SectionIndex(w2 as usize)).unwrap();
    assert_eq!(rela_sh.sh_type(LE), SHT_RELA);
    assert_eq!(rela_sh.sh_info(LE), w1);

    // Also verify duplicate COMDAT `SHT_GROUP` deduplication through `gpucc-ld` across two fused `.o`s!
    let dup_asm = "\
.section .text.shared_comdat,\"axG\",@progbits,shared_comdat,comdat
.weak shared_comdat
.type shared_comdat, @function
shared_comdat:
  mov w0, #19
  ret
";
    let mut b1 = Elf64ObjectBuilder::new(EM_AARCH64);
    b1.push_func(FuncSection {
        name: "_start".to_string(),
        linkage: SymLinkage::Global,
        code: vec![0xc0, 0x03, 0x5f, 0xd6],
        relocs: Vec::new(),
    });
    b1.add_asm_module(assemble_module(dup_asm, AsArch::Aarch64).unwrap());
    let mut b2 = Elf64ObjectBuilder::new(EM_AARCH64);
    b2.add_asm_module(assemble_module(dup_asm, AsArch::Aarch64).unwrap());

    let specs = [
        InputSpec {
            input: MappedInput::from_vec("comdat_a.o", b1.emit_bytes()),
            as_needed: None,
            whole_archive: false,
        },
        InputSpec {
            input: MappedInput::from_vec("comdat_b.o", b2.emit_bytes()),
            as_needed: None,
            whole_archive: false,
        },
    ];
    let linked = link_input_specs(&specs, &LinkerConfig::default(), false)
        .expect("gpucc-ld must deduplicate fused COMDAT SHT_GROUP across objects");
    assert_eq!(&linked.bytes[0..4], b"\x7fELF");
}

#[test]
fn mir_alone_preserves_inline_asm_constraints_and_clobbers() {
    for (output, input, clobber, diagnostic) in [
        ("=m", "r", "memory", "output constraint `=m`"),
        ("=r", "m", "memory", "input constraint `m`"),
        ("=r", "r", "sp", "clobber `sp`"),
    ] {
        let source = format!(
            r#"int f(int x) {{ asm volatile("" : "{output}"(x) : "{input}"(x) : "{clobber}"); return x; }}"#
        );
        let pipeline = compile_pipeline_for_target(
            &[("constraints.c", &source)],
            TargetArch::AArch64,
            &SequentialBackend,
        )
        .unwrap()
        .into_mir_pipeline();
        let host = &pipeline.split.host;
        let asm = &host.funcs[0].inline_asms[0];
        assert_eq!(asm.output_constraints, [output]);
        assert_eq!(asm.input_constraints, [input]);
        assert_eq!(asm.clobbers, [clobber]);
        for error in [
            gpucc_codegen::codegen_aarch64::emit_aarch64_elf(host).unwrap_err(),
            gpucc_codegen::codegen_x86_64::emit_x86_64_elf(host).unwrap_err(),
        ] {
            assert!(error.contains(diagnostic), "{error}");
        }
    }
}
