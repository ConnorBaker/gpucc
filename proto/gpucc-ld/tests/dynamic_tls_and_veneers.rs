//! Comprehensive End-to-End Verification for Track 2 (`gpucc-ld` Dynamic ELF64 Linker):
//! 1. Live ARM64 `-shared` `.so` + `libc.so` GNU `ld` `GROUP(... AS_NEEDED(...))` linker script +
//!    `-pie` & `ET_EXEC` dynamic executables + `.init_array`/`.fini_array` + `atexit` (`libc_nonshared.a`) +
//!    `--as-needed`/`--no-as-needed` + `.gnu.hash` `dlopen`/`dlsym` live execution!
//! 2. Live ARM64 Thread-Local Storage (`PT_TLS`: `.tdata` + `.tbss`, Local-Exec `TLSLE` & Initial-Exec
//!    `TLSIE` / `R_AARCH64_TLS_TPREL64`, verified across multi-threaded `pthread_create` execution!).
//! 3. Live ARM64 `R_AARCH64_CALL26` / `R_AARCH64_JUMP26` range-extension veneers (`veneer_range_bytes = 4096`
//!    across an 8 KiB executable padding gap, forward + backward calls & tail-jumps!).
//! 4. Post-`.bss` high-VMA `.nv_fatbin` / `__nv_relfatbin` `PT_LOAD` placement preventing 32-bit overflow.
//! 5. `EM_X86_64` `-shared` & dynamic PIE executable (`PLT0`/`PLTn`, `.got.plt`, `RELATIVE`, `GLOB_DAT`,
//!    `JUMP_SLOT`, Variant II negative `R_X86_64_TPOFF32`, `R_X86_64_GOTTPOFF` / `R_X86_64_TPOFF64`)
//!    verified via `readelf -d -l -r --dyn-syms`.
//! 6. Exhaustive `SymResolution` semilattice laws including `SharedDef`.

mod common;

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use gpucc_ld::elf::*;
use gpucc_ld::{
    gnu_hash, link_files, link_raw_inputs, DefInfo, IcfMode, LinkerConfig, OutputKind, RawInput,
    SharedDefInfo, SymResolution,
};

fn test_dir(sub: &str) -> PathBuf {
    let dir = PathBuf::from("/tmp/gpucc-ld-dyn-test").join(sub);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create /tmp/gpucc-ld-dyn-test subdir");
    dir
}

// ============================================================
// Minimal In-Memory ELF64 `ET_REL` Builder (Multi-Arch: X86_64 & AArch64)
// ============================================================
struct TestSec {
    name: String,
    sh_type: u32,
    sh_flags: u64,
    align: u64,
    entsize: u64,
    data: Vec<u8>,
}

struct TestSym {
    name: String,
    bind: u8,
    st_type: u8,
    st_other: u8,
    shndx: u16,
    value: u64,
    size: u64,
}

struct TestRela {
    target_sec_shndx: u32,
    offset: u64,
    sym_idx: u32,
    r_type: u32,
    addend: i64,
}

struct ObjBuilder {
    e_machine: u16,
    sections: Vec<TestSec>,
    symbols: Vec<TestSym>,
    relas: Vec<TestRela>,
}

impl ObjBuilder {
    fn new(e_machine: u16) -> Self {
        Self {
            e_machine,
            sections: Vec::new(),
            symbols: Vec::new(),
            relas: Vec::new(),
        }
    }

    fn add_section(
        &mut self,
        name: &str,
        sh_type: u32,
        sh_flags: u64,
        align: u64,
        entsize: u64,
        data: Vec<u8>,
    ) -> u16 {
        let idx = (self.sections.len() + 1) as u16;
        self.sections.push(TestSec {
            name: name.to_string(),
            sh_type,
            sh_flags,
            align,
            entsize,
            data,
        });
        idx
    }

    fn add_symbol(
        &mut self,
        name: &str,
        bind: u8,
        st_type: u8,
        shndx: u16,
        value: u64,
        size: u64,
    ) -> u32 {
        self.add_symbol_vis(name, bind, st_type, STV_DEFAULT, shndx, value, size)
    }

    #[allow(clippy::too_many_arguments)]
    fn add_symbol_vis(
        &mut self,
        name: &str,
        bind: u8,
        st_type: u8,
        st_other: u8,
        shndx: u16,
        value: u64,
        size: u64,
    ) -> u32 {
        let idx = (self.symbols.len() + 1) as u32;
        self.symbols.push(TestSym {
            name: name.to_string(),
            bind,
            st_type,
            st_other,
            shndx,
            value,
            size,
        });
        idx
    }

    fn add_rela(&mut self, target_sec: u16, offset: u64, sym_idx: u32, r_type: u32, addend: i64) {
        self.relas.push(TestRela {
            target_sec_shndx: target_sec as u32,
            offset,
            sym_idx,
            r_type,
            addend,
        });
    }

    fn finish(self) -> Vec<u8> {
        let mut rela_by_sec: HashMap<u32, Vec<TestRela>> = HashMap::new();
        for r in self.relas {
            rela_by_sec.entry(r.target_sec_shndx).or_default().push(r);
        }
        let mut keys: Vec<u32> = rela_by_sec.keys().copied().collect();
        keys.sort_unstable();
        let mut rela_secs = Vec::new();
        for k in keys {
            let mut bytes = Vec::new();
            for r in &rela_by_sec[&k] {
                bytes.extend_from_slice(&r.offset.to_le_bytes());
                let info = ((r.sym_idx as u64) << 32) | (r.r_type as u64);
                bytes.extend_from_slice(&info.to_le_bytes());
                bytes.extend_from_slice(&r.addend.to_le_bytes());
            }
            rela_secs.push((k, bytes));
        }

        let mut strtab = vec![0u8];
        let mut push_str = |s: &str| -> u32 {
            if s.is_empty() {
                return 0;
            }
            let off = strtab.len() as u32;
            strtab.extend_from_slice(s.as_bytes());
            strtab.push(0);
            off
        };

        let first_global = 1 + self.symbols.iter().filter(|s| s.bind == STB_LOCAL).count() as u32;
        let mut symtab = vec![0u8; ELF64_SYM_SIZE];
        for sym in &self.symbols {
            let st_name = push_str(&sym.name);
            let mut entry = [0u8; ELF64_SYM_SIZE];
            write_u32_le(&mut entry, 0, st_name);
            entry[4] = (sym.bind << 4) | (sym.st_type & 0xf);
            entry[5] = sym.st_other;
            write_u16_le(&mut entry, 6, sym.shndx);
            write_u64_le(&mut entry, 8, sym.value);
            write_u64_le(&mut entry, 16, sym.size);
            symtab.extend_from_slice(&entry);
        }

        let symtab_shndx = (1 + self.sections.len() + rela_secs.len()) as u32;
        let strtab_shndx = symtab_shndx + 1;
        let shstrtab_shndx = strtab_shndx + 1;
        let total_shnum = (shstrtab_shndx + 1) as usize;

        let mut shstrtab = vec![0u8];
        let mut push_shstr = |s: &str| -> u32 {
            if s.is_empty() {
                return 0;
            }
            let off = shstrtab.len() as u32;
            shstrtab.extend_from_slice(s.as_bytes());
            shstrtab.push(0);
            off
        };

        let mut buf = vec![0u8; ELF64_EHDR_SIZE];
        let mut shdrs: Vec<[u8; ELF64_SHDR_SIZE]> = vec![[0u8; ELF64_SHDR_SIZE]];

        for sec in &self.sections {
            let nm = push_shstr(&sec.name);
            while (buf.len() as u64) % sec.align.max(1) != 0 {
                buf.push(0);
            }
            let off = buf.len() as u64;
            let sz = sec.data.len() as u64;
            if sec.sh_type != SHT_NOBITS {
                buf.extend_from_slice(&sec.data);
            }
            let mut sh = [0u8; ELF64_SHDR_SIZE];
            write_u32_le(&mut sh, 0, nm);
            write_u32_le(&mut sh, 4, sec.sh_type);
            write_u64_le(&mut sh, 8, sec.sh_flags);
            write_u64_le(&mut sh, 24, off);
            write_u64_le(&mut sh, 32, sz);
            write_u64_le(&mut sh, 48, sec.align.max(1));
            write_u64_le(&mut sh, 56, sec.entsize);
            shdrs.push(sh);
        }

        for (target_shndx, rbytes) in &rela_secs {
            let nm = push_shstr(".rela.sec");
            while buf.len() % 8 != 0 {
                buf.push(0);
            }
            let off = buf.len() as u64;
            buf.extend_from_slice(rbytes);
            let mut sh = [0u8; ELF64_SHDR_SIZE];
            write_u32_le(&mut sh, 0, nm);
            write_u32_le(&mut sh, 4, SHT_RELA);
            write_u64_le(&mut sh, 8, SHF_INFO_LINK);
            write_u64_le(&mut sh, 24, off);
            write_u64_le(&mut sh, 32, rbytes.len() as u64);
            write_u32_le(&mut sh, 40, symtab_shndx);
            write_u32_le(&mut sh, 44, *target_shndx);
            write_u64_le(&mut sh, 48, 8);
            write_u64_le(&mut sh, 56, ELF64_RELA_SIZE as u64);
            shdrs.push(sh);
        }

        let sym_nm = push_shstr(".symtab");
        while buf.len() % 8 != 0 {
            buf.push(0);
        }
        let sym_off = buf.len() as u64;
        buf.extend_from_slice(&symtab);
        let mut sym_sh = [0u8; ELF64_SHDR_SIZE];
        write_u32_le(&mut sym_sh, 0, sym_nm);
        write_u32_le(&mut sym_sh, 4, SHT_SYMTAB);
        write_u64_le(&mut sym_sh, 24, sym_off);
        write_u64_le(&mut sym_sh, 32, symtab.len() as u64);
        write_u32_le(&mut sym_sh, 40, strtab_shndx);
        write_u32_le(&mut sym_sh, 44, first_global);
        write_u64_le(&mut sym_sh, 48, 8);
        write_u64_le(&mut sym_sh, 56, ELF64_SYM_SIZE as u64);
        shdrs.push(sym_sh);

        let str_nm = push_shstr(".strtab");
        let str_off = buf.len() as u64;
        buf.extend_from_slice(&strtab);
        let mut str_sh = [0u8; ELF64_SHDR_SIZE];
        write_u32_le(&mut str_sh, 0, str_nm);
        write_u32_le(&mut str_sh, 4, SHT_STRTAB);
        write_u64_le(&mut str_sh, 24, str_off);
        write_u64_le(&mut str_sh, 32, strtab.len() as u64);
        write_u64_le(&mut str_sh, 48, 1);
        shdrs.push(str_sh);

        let shstr_nm = push_shstr(".shstrtab");
        let shstr_off = buf.len() as u64;
        buf.extend_from_slice(&shstrtab);
        let mut shstr_sh = [0u8; ELF64_SHDR_SIZE];
        write_u32_le(&mut shstr_sh, 0, shstr_nm);
        write_u32_le(&mut shstr_sh, 4, SHT_STRTAB);
        write_u64_le(&mut shstr_sh, 24, shstr_off);
        write_u64_le(&mut shstr_sh, 32, shstrtab.len() as u64);
        write_u64_le(&mut shstr_sh, 48, 1);
        shdrs.push(shstr_sh);

        while buf.len() % 8 != 0 {
            buf.push(0);
        }
        let shoff = buf.len() as u64;
        for sh in &shdrs {
            buf.extend_from_slice(sh);
        }

        buf[0..4].copy_from_slice(&ELFMAG);
        buf[4] = ELFCLASS64;
        buf[5] = ELFDATA2LSB;
        buf[6] = EV_CURRENT;
        write_u16_le(&mut buf, 16, ET_REL);
        write_u16_le(&mut buf, 18, self.e_machine);
        write_u32_le(&mut buf, 20, EV_CURRENT as u32);
        write_u64_le(&mut buf, 40, shoff);
        write_u16_le(&mut buf, 52, ELF64_EHDR_SIZE as u16);
        write_u16_le(&mut buf, 58, ELF64_SHDR_SIZE as u16);
        write_u16_le(&mut buf, 60, total_shnum as u16);
        write_u16_le(&mut buf, 62, shstrtab_shndx as u16);
        buf
    }
}

fn parse_section_map(out: &[u8]) -> HashMap<String, (u64, usize, usize)> {
    let shoff = read_u64_le(out, 40).unwrap() as usize;
    let shnum = read_u16_le(out, 60).unwrap() as usize;
    let shstrndx = read_u16_le(out, 62).unwrap() as usize;
    let shstr_off = read_u64_le(out, shoff + shstrndx * ELF64_SHDR_SIZE + 24).unwrap() as usize;
    let shstr_sz = read_u64_le(out, shoff + shstrndx * ELF64_SHDR_SIZE + 32).unwrap() as usize;
    let shstrtab = &out[shstr_off..shstr_off + shstr_sz];

    let mut map = HashMap::new();
    for i in 1..shnum {
        let off = shoff + i * ELF64_SHDR_SIZE;
        let nm = read_cstr(shstrtab, read_u32_le(out, off).unwrap() as usize)
            .unwrap()
            .to_string();
        let vma = read_u64_le(out, off + 16).unwrap();
        let foff = read_u64_le(out, off + 24).unwrap() as usize;
        let sz = read_u64_le(out, off + 32).unwrap() as usize;
        map.insert(nm, (vma, foff, sz));
    }
    map
}

// ============================================================
// 1. Semilattice Laws with `SharedDef`
// ============================================================
#[test]
fn test_sym_resolution_semilattice_with_shared_def_laws() {
    let d0 = DefInfo {
        obj_id: 0,
        orig_shndx: 1,
        sec_id: Some(0),
        value: 0,
        size: 8,
        st_type: STT_FUNC,
        st_other: 0,
    };
    let d1 = DefInfo {
        obj_id: 2,
        orig_shndx: 1,
        sec_id: Some(1),
        value: 16,
        size: 8,
        st_type: STT_FUNC,
        st_other: 0,
    };
    let sd0 = SharedDefInfo {
        cli_order: 1,
        dso_id: 0,
        st_type: STT_FUNC,
        st_bind: STB_GLOBAL,
        size: 32,
    };
    let sd1 = SharedDefInfo {
        cli_order: 3,
        dso_id: 1,
        st_type: STT_FUNC,
        st_bind: STB_WEAK,
        size: 32,
    };

    let elems = [
        SymResolution::Bottom,
        SymResolution::WeakUndefined { ref_obj: 1 },
        SymResolution::Undefined { ref_obj: 0 },
        SymResolution::LazyArchiveMember {
            archive_id: 0,
            member_id: 2,
            demanded_by: None,
        },
        SymResolution::LazyArchiveMember {
            archive_id: 0,
            member_id: 2,
            demanded_by: Some(0),
        },
        SymResolution::SharedDef(sd0),
        SymResolution::SharedDef(sd1),
        SymResolution::WeakDef(d0),
        SymResolution::CommonDef {
            max_size: 8,
            max_align: 8,
            min_obj: 1,
        },
        SymResolution::StrongDef(d0),
        SymResolution::StrongDef(d1),
        SymResolution::duplicate(d0, d1),
    ];

    for &a in &elems {
        assert_eq!(SymResolution::Bottom.join(&a), a);
        assert_eq!(a.join(&SymResolution::Bottom), a);
        assert_eq!(a.join(&a), a);
        for &b in &elems {
            assert_eq!(a.join(&b), b.join(&a));
            for &c in &elems {
                assert_eq!(a.join(&b).join(&c), a.join(&b.join(&c)));
            }
        }
    }

    // Earliest CLI `.so` wins deterministically!
    assert_eq!(
        SymResolution::SharedDef(sd1).join(&SymResolution::SharedDef(sd0)),
        SymResolution::SharedDef(sd0)
    );
    // Known `djb2` GNU hash values: `gnu_hash("") == 5381`, `gnu_hash("printf") == 0x156b2bb8`
    assert_eq!(gnu_hash(b""), 5381);
    assert_eq!(gnu_hash(b"printf"), 0x156b_2bb8);
}

// ============================================================
// 2. Post-`.bss` High-VMA `.nv_fatbin` / `__nv_relfatbin` Layout
// ============================================================
#[test]
fn test_post_bss_nv_fatbin_high_vma_layout_prevents_reloc_overflow() {
    let mut b = ObjBuilder::new(EM_X86_64);
    let s_text = b.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        0,
        vec![0x48, 0x8d, 0x05, 0, 0, 0, 0, 0xc3], // lea g_bss_var(%rip), %rax; ret
    );
    let s_data = b.add_section(
        ".data",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE,
        8,
        0,
        vec![1, 2, 3, 4, 5, 6, 7, 8],
    );
    let s_bss = b.add_section(".bss", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 16, 0, vec![0; 128]);

    // 8 KiB `.nv_fatbin` + `__nv_relfatbin` + writable `.nvFatBinSegment` wrapper
    let mut fatbin_img = vec![0x50, 0xed, 0x55, 0xba, 0x01, 0x00, 0x10, 0x00];
    fatbin_img.resize(8192, 0xab);
    let s_fatbin = b.add_section(".nv_fatbin", SHT_PROGBITS, SHF_ALLOC, 16, 0, fatbin_img);
    let s_relfatbin = b.add_section(
        "__nv_relfatbin",
        SHT_PROGBITS,
        SHF_ALLOC,
        16,
        0,
        vec![0xcd; 256],
    );
    let mut wrapper = vec![0xb1, 0x43, 0x62, 0x46, 0x02, 0x00, 0x00, 0x00];
    wrapper.extend_from_slice(&[0u8; 16]);
    let s_fatseg = b.add_section(
        ".nvFatBinSegment",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE | SHF_GNU_RETAIN,
        8,
        0,
        wrapper,
    );

    let sym_fb = b.add_symbol("", STB_LOCAL, STT_SECTION, s_fatbin, 0, 0);
    let sym_rfb = b.add_symbol("", STB_LOCAL, STT_SECTION, s_relfatbin, 0, 0);
    let _sym_d = b.add_symbol("g_data_var", STB_GLOBAL, STT_OBJECT, s_data, 0, 8);
    let sym_bss = b.add_symbol("g_bss_var", STB_GLOBAL, STT_OBJECT, s_bss, 0, 128);
    let _sym_fn = b.add_symbol("cuda_entry", STB_GLOBAL, STT_FUNC, s_text, 0, 8);

    b.add_rela(s_text, 3, sym_bss, R_X86_64_PC32, -4);
    b.add_rela(s_fatseg, 8, sym_fb, R_X86_64_64, 0);
    b.add_rela(s_fatseg, 16, sym_rfb, R_X86_64_64, 0);

    let obj_bytes = b.finish();

    // Test under `-shared` (`OutputKind::SharedLib`): `.nv_fatbin` & `__nv_relfatbin` MUST sit strictly AFTER `.bss`!
        let linked = link_raw_inputs(
            &[RawInput {
                name: "cuda_mod.o".to_string(),
                bytes: obj_bytes,
            }],
            &LinkerConfig {
                output_kind: OutputKind::SharedLib,
                soname: Some("libcuda_mod.so".to_string()),
                gc_sections: true,
                icf: IcfMode::Safe,
                ..LinkerConfig::default()
            },
        )
        .expect("link shared CUDA fatbin module");

    let secs = parse_section_map(&linked.bytes);
    let (text_vma, _, _) = secs[".text"];
    let (bss_vma, _, bss_sz) = secs[".bss"];
    let (fatseg_vma, fatseg_foff, _) = secs[".nvFatBinSegment"];
    let (fatbin_vma, _, fatbin_sz) = secs[".nv_fatbin"];
    let (relfatbin_vma, _, _) = secs["__nv_relfatbin"];

    assert!(text_vma < fatseg_vma && fatseg_vma < bss_vma);
    assert!(
        fatbin_vma >= bss_vma + (bss_sz as u64),
        "expected .nv_fatbin VMA ({fatbin_vma:#x}) >= .bss end ({:#x})!",
        bss_vma + (bss_sz as u64)
    );
    assert!(relfatbin_vma >= fatbin_vma + (fatbin_sz as u64));
    assert_eq!(read_u64_le(&linked.bytes, fatseg_foff + 8).unwrap(), fatbin_vma);
    assert_eq!(
        read_u64_le(&linked.bytes, fatseg_foff + 16).unwrap(),
        relfatbin_vma
    );
}

// ============================================================
// 3. `EM_X86_64` `-shared` & Dynamic PIE PLT/GOT/TLS Test Verified via `readelf`
// ============================================================
#[test]
fn test_x86_64_shared_lib_and_dynamic_plt_got_tls_readelf_verified() {
    let dir = test_dir("x86_64_dyn_tls_readelf");

    // Step A: Build `libx86foo.so` (`EM_X86_64`, `-shared`, `-soname libx86foo.so.2`)
    // exporting `x86_compute` (`STT_FUNC`), `x86_shared_val` (`STT_OBJECT`),
    // `.init_array` constructor (`R_X86_64_64` -> `R_X86_64_RELATIVE`), and `PT_TLS`!
    let mut blib = ObjBuilder::new(EM_X86_64);
    let s_ltext = blib.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        0,
        vec![
            0x8d, 0x47, 0x0a, 0xc3, // x86_compute: lea 10(%rdi), %eax; ret
            0xc3, // x86_ctor: ret
        ],
    );
    let s_linit = blib.add_section(
        ".init_array",
        SHT_INIT_ARRAY,
        SHF_ALLOC | SHF_WRITE,
        8,
        8,
        vec![0u8; 8],
    );
    let s_ldata = blib.add_section(
        ".data",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE,
        8,
        0,
        42u64.to_le_bytes().to_vec(),
    );
    let s_ltdata = blib.add_section(
        ".tdata",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE | SHF_TLS,
        8,
        0,
        0x1122_3344u32.to_le_bytes().to_vec(),
    );

    let sym_ctor_local = blib.add_symbol("x86_ctor", STB_LOCAL, STT_FUNC, s_ltext, 4, 1);
    let _sym_x86_comp = blib.add_symbol("x86_compute", STB_GLOBAL, STT_FUNC, s_ltext, 0, 4);
    let _sym_x86_val = blib.add_symbol("x86_shared_val", STB_GLOBAL, STT_OBJECT, s_ldata, 0, 8);
    let _sym_x86_ext_tls = blib.add_symbol("x86_ext_tls", STB_GLOBAL, STT_TLS, s_ltdata, 0, 4);
    blib.add_rela(s_linit, 0, sym_ctor_local, R_X86_64_64, 0);

    let lib_obj_path = dir.join("x86foo.o");
    let lib_so_path = dir.join("libx86foo.so");
    fs::write(&lib_obj_path, blib.finish()).unwrap();

    link_files(
        &[&lib_obj_path],
        &lib_so_path,
        &LinkerConfig {
            output_kind: OutputKind::SharedLib,
            soname: Some("libx86foo.so.2".to_string()),
            gc_sections: true,
            ..LinkerConfig::default()
        },
    )
    .expect("link EM_X86_64 libx86foo.so");

    // Step B: Build `EM_X86_64` `-pie` dynamic executable linking against `libx86foo.so`:
    // - `_start`:
    //   [0..5]   `e8 00 00 00 00`          `call x86_compute@PLT` (`R_X86_64_PLT32`, addend -4)
    //   [5..12]  `48 8b 05 00 00 00 00`    `mov x86_shared_val@GOTPCREL(%rip), %rax` (`R_X86_64_REX_GOTPCRELX`, addend -4)
    //   [12..19] `48 8b 0d 00 00 00 00`    `mov x86_ext_tls@GOTTPOFF(%rip), %rcx` (`R_X86_64_GOTTPOFF`, addend -4)
    //   [19..28] `64 8b 14 25 00 00 00 00` `mov %fs:local_tls_b@TPOFF, %edx` (`R_X86_64_TPOFF32`, addend 0)
    //   [28]     `c3`                      `ret`
    let mut bapp = ObjBuilder::new(EM_X86_64);
    let mut app_code = Vec::new();
    app_code.extend_from_slice(&[0xe8, 0, 0, 0, 0]);
    app_code.extend_from_slice(&[0x48, 0x8b, 0x05, 0, 0, 0, 0]);
    app_code.extend_from_slice(&[0x48, 0x8b, 0x0d, 0, 0, 0, 0]);
    app_code.extend_from_slice(&[0x64, 0x8b, 0x14, 0x25, 0, 0, 0, 0]);
    app_code.push(0xc3);

    let s_atext = bapp.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        0,
        app_code,
    );
    // `.tdata` (4 bytes, align 4) + `.tbss` (8 bytes, align 8) -> total `tls_memsz = 16`, `tls_align = 8`!
    // Variant II `tls_block_size = align_up(16, 8) = 16`!
    // `local_tls_a` at offset 0 -> `TPOFF32 = 0 - 16 = -16`
    // `local_tls_b` at offset 8 (in `.tbss`) -> `TPOFF32 = 8 - 16 = -8`!
    let s_atdata = bapp.add_section(
        ".tdata",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE | SHF_TLS,
        4,
        0,
        7u32.to_le_bytes().to_vec(),
    );
    let s_atbss = bapp.add_section(
        ".tbss",
        SHT_NOBITS,
        SHF_ALLOC | SHF_WRITE | SHF_TLS,
        8,
        0,
        vec![0; 8],
    );

    let _sym_local_tls_a = bapp.add_symbol("local_tls_a", STB_LOCAL, STT_TLS, s_atdata, 0, 4);
    let sym_local_tls_b = bapp.add_symbol("local_tls_b", STB_LOCAL, STT_TLS, s_atbss, 0, 8);
    let _sym_astart = bapp.add_symbol("_start", STB_GLOBAL, STT_FUNC, s_atext, 0, 29);
    let sym_u_comp = bapp.add_symbol("x86_compute", STB_GLOBAL, STT_NOTYPE, SHN_UNDEF, 0, 0);
    let sym_u_val = bapp.add_symbol("x86_shared_val", STB_GLOBAL, STT_NOTYPE, SHN_UNDEF, 0, 0);
    let sym_u_tls = bapp.add_symbol("x86_ext_tls", STB_GLOBAL, STT_TLS, SHN_UNDEF, 0, 0);

    bapp.add_rela(s_atext, 1, sym_u_comp, R_X86_64_PLT32, -4);
    bapp.add_rela(s_atext, 8, sym_u_val, R_X86_64_REX_GOTPCRELX, -4);
    bapp.add_rela(s_atext, 15, sym_u_tls, R_X86_64_GOTTPOFF, -4);
    bapp.add_rela(s_atext, 23, sym_local_tls_b, R_X86_64_TPOFF32, 0);

    let app_obj_path = dir.join("x86app.o");
    let app_bin_path = dir.join("x86app_pie");
    fs::write(&app_obj_path, bapp.finish()).unwrap();

    let stats = link_files(
        &[&app_obj_path, &lib_so_path],
        &app_bin_path,
        &LinkerConfig {
            output_kind: OutputKind::PieExec,
            rpaths: vec!["$ORIGIN".to_string()],
            gc_sections: true,
            ..LinkerConfig::default()
        },
    )
    .expect("link EM_X86_64 PIE executable");
    assert_eq!(stats.plt_entries, 1);
    assert_eq!(stats.needed_shared_libraries, 1);

    if !common::require_host_tools("test_x86_64_shared_lib_and_dynamic_plt_got_tls_readelf_verified", &["readelf"]) {
        return;
    }
    // Verify BOTH `libx86foo.so` and `x86app_pie` via system `readelf -d -l -r --dyn-syms -W`!
    let re_so = Command::new("readelf")
        .args(["-d", "-l", "-r", "--dyn-syms", "-W"])
        .arg(&lib_so_path)
        .output()
        .expect("run readelf on libx86foo.so");
    assert!(re_so.status.success());
    assert!(
        re_so.stderr.is_empty(),
        "readelf reported warnings on libx86foo.so: {}",
        String::from_utf8_lossy(&re_so.stderr)
    );
    let so_txt = String::from_utf8_lossy(&re_so.stdout);
    assert!(so_txt.contains("(SONAME)") && so_txt.contains("[libx86foo.so.2]"));
    assert!(so_txt.contains("(INIT_ARRAY)"));
    assert!(so_txt.contains("(GNU_HASH)"));
    assert!(so_txt.contains("R_X86_64_RELATIVE"));
    assert!(so_txt.contains("x86_compute"));

    let re_app = Command::new("readelf")
        .args(["-d", "-l", "-r", "--dyn-syms", "-W"])
        .arg(&app_bin_path)
        .output()
        .expect("run readelf on x86app_pie");
    assert!(re_app.status.success());
    assert!(
        re_app.stderr.is_empty(),
        "readelf reported warnings on x86app_pie: {}",
        String::from_utf8_lossy(&re_app.stderr)
    );
    let app_txt = String::from_utf8_lossy(&re_app.stdout);
    assert!(app_txt.contains("Requesting program interpreter: /lib64/ld-linux-x86-64.so.2"));
    assert!(app_txt.contains("(NEEDED)") && app_txt.contains("[libx86foo.so.2]"));
    assert!(app_txt.contains("(RUNPATH)") && app_txt.contains("[$ORIGIN]"));
    assert!(app_txt.contains("R_X86_64_GLOB_DAT") && app_txt.contains("x86_shared_val"));
    assert!(app_txt.contains("R_X86_64_TPOFF64") && app_txt.contains("x86_ext_tls"));
    assert!(app_txt.contains("R_X86_64_JUMP_SLOT") && app_txt.contains("x86_compute"));
    assert!(app_txt.contains("TLS "));
    assert!(app_txt.contains("GNU_RELRO"));

    // Verify exact Variant II negative `R_X86_64_TPOFF32` (`-8`) and `PLT0`/`PLT1` machine bytes!
    let app_bytes = fs::read(&app_bin_path).unwrap();
    let app_secs = parse_section_map(&app_bytes);
    let (plt_vma, plt_foff, plt_sz) = app_secs[".plt"];
    assert_eq!(plt_sz, 32); // 16B PLT0 + 16B PLT1
    assert_eq!(&app_bytes[plt_foff..plt_foff + 2], &[0xff, 0x35]); // pushq got_plt+8(%rip)
    assert_eq!(&app_bytes[plt_foff + 6..plt_foff + 8], &[0xff, 0x25]); // jmpq *got_plt+16(%rip)
    assert_eq!(&app_bytes[plt_foff + 16..plt_foff + 18], &[0xff, 0x25]); // PLT1: jmpq *got_plt+24(%rip)
    assert_eq!(app_bytes[plt_foff + 22], 0x68); // pushq $0
    assert_eq!(read_u32_le(&app_bytes, plt_foff + 23).unwrap(), 0);

    let (text_vma, text_foff, _) = app_secs[".text"];
    // `call x86_compute@PLT` at `text_foff + 1` targets `plt_vma + 16` (`PLT1`)!
    let call_disp = read_u32_le(&app_bytes, text_foff + 1).unwrap() as i32;
    assert_eq!(
        (text_vma as i64) + 5 + (call_disp as i64),
        (plt_vma + 16) as i64
    );
    // `mov %fs:local_tls_b@TPOFF, %edx` at `text_foff + 23` has Variant II `TPOFF32 == -8`!
    let tpoff32 = read_u32_le(&app_bytes, text_foff + 23).unwrap() as i32;
    assert_eq!(tpoff32, -8, "expected x86_64 Variant II negative TPOFF32 = -8");
}

// ============================================================
// 4. Live ARM64 Hardware Execution Tests (`-shared`, `libc.so`, `dlopen`, TLS, Veneers)
// ============================================================
#[cfg(target_arch = "aarch64")]
mod aarch64_live {
    use super::*;

    fn gcc_print_file(name: &str) -> PathBuf {
        let out = Command::new("gcc")
            .arg(format!("--print-file-name={name}"))
            .output()
            .expect("invoke gcc --print-file-name");
        assert!(out.status.success());
        PathBuf::from(String::from_utf8_lossy(&out.stdout).trim())
    }

    fn compile_c_pic(src: &Path, obj: &Path, extra_args: &[&str]) {
        let st = Command::new("gcc")
            .args([
                "-O2",
                "-c",
                "-fPIC",
                "-fno-stack-protector",
                "-ffunction-sections",
                "-fdata-sections",
            ])
            .args(extra_args)
            .arg(src)
            .arg("-o")
            .arg(obj)
            .status()
            .expect("invoke gcc -c -fPIC");
        assert!(st.success(), "gcc failed on {}", src.display());
    }

    /// Live end-to-end `-shared` `.so` + `dlopen`/`dlsym` (`.gnu.hash`) + `libc.so` (`GROUP(...)`
    /// GNU ld script including `libc_nonshared.a` `atexit` & `AS_NEEDED(ld-linux)`) + `--as-needed` +
    /// `.init_array`/`.fini_array` + BOTH `-pie` (`ET_DYN`) and `ET_EXEC` dynamic executables on ARM64!
    #[test]
    fn test_live_aarch64_shared_lib_dlopen_gnu_script_and_dynamic_exec() {
        if !crate::common::require_host_tools("test_live_aarch64_shared_lib_dlopen_gnu_script_and_dynamic_exec", &["gcc", "readelf"]) {
            return;
        }
        let dir = test_dir("arm64_live_shared_and_exec");
        let cli_bin = env!("CARGO_BIN_EXE_gpucc-ld");

        let libc_so_script = gcc_print_file("libc.so");
        let libc_dir = libc_so_script.parent().unwrap().to_path_buf();
        let scrt1_o = gcc_print_file("Scrt1.o");
        let crt1_o = gcc_print_file("crt1.o");

        // Verify host `libc.so` is indeed a GNU `ld` ASCII `GROUP(...)` script!
        let libc_script_text = fs::read_to_string(&libc_so_script).expect("libc.so is ASCII script");
        assert!(libc_script_text.contains("GROUP"));

        // 1. Build `libfoo.so.1` via `gpucc-ld -shared -soname libfoo.so.1`:
        //    - `.init_array` constructor sets `g_foo_bias = 15`
        //    - `.fini_array` destructor prints `"LIBFOO_FINI_OK"` via `puts` (PLT inside `.so`!)
        //    - `foo_format_score` calls `libc`'s `snprintf` (PLT inside `.so`!)
        let foo_c = dir.join("foo.c");
        fs::write(
            &foo_c,
            r#"
extern int snprintf(char *str, unsigned long size, const char *format, ...);
extern int puts(const char *s);

int g_foo_bias = 10;

__attribute__((constructor))
static void foo_init_ctor(void) {
    g_foo_bias += 5; // -> 15
}

__attribute__((destructor))
static void foo_fini_dtor(void) {
    puts("LIBFOO_FINI_OK");
}

int foo_format_score(char *buf, unsigned long cap, int x) {
    int total = x + g_foo_bias;
    snprintf(buf, cap, "FOO_SCORE=%d", total);
    return total;
}
"#,
        )
        .unwrap();
        let foo_o = dir.join("foo.o");
        compile_c_pic(&foo_c, &foo_o, &[]);

        let libfoo_so1 = dir.join("libfoo.so.1");
        let st_foo = Command::new(cli_bin)
            .args([
                "-shared",
                "-soname",
                "libfoo.so.1",
                foo_o.to_str().unwrap(),
                "-L",
                libc_dir.to_str().unwrap(),
                "-lc",
                "--gc-sections",
                "-o",
                libfoo_so1.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            st_foo.status.success(),
            "gpucc-ld -shared libfoo.so.1 failed: {}",
            String::from_utf8_lossy(&st_foo.stderr)
        );
        // Symlink `libfoo.so -> libfoo.so.1` so `-lfoo` finds `libfoo.so` while `DT_NEEDED` records `libfoo.so.1`!
        #[cfg(unix)]
        std::os::unix::fs::symlink(&libfoo_so1, dir.join("libfoo.so")).unwrap();

        // Inspect `libfoo.so.1` with `readelf`
        let re_foo = Command::new("readelf")
            .args(["-d", "-l", "-r", "--dyn-syms", "-W"])
            .arg(&libfoo_so1)
            .output()
            .unwrap();
        assert!(re_foo.status.success() && re_foo.stderr.is_empty());
        let re_foo_txt = String::from_utf8_lossy(&re_foo.stdout);
        assert!(re_foo_txt.contains("[libfoo.so.1]"));
        assert!(re_foo_txt.contains("[libc.so.6]"));
        assert!(
            !re_foo_txt.contains("Shared library: [ld-linux"),
            "AS_NEEDED inside libc.so GROUP(...) must omit unused ld-linux DT_NEEDED!"
        );

        // 2. Build `libplugin.so` with 24 exported functions (forcing multi-element `.gnu.hash` bucket chains!)
        //    to be loaded at runtime via glibc `dlopen` + `dlsym`!
        let mut plugin_src = String::new();
        for k in 0..24 {
            plugin_src.push_str(&format!(
                "int plugin_sym_{k}(int v) {{ return v + {}; }}\n",
                k * 3 + 1
            ));
        }
        let plugin_c = dir.join("plugin.c");
        let plugin_o = dir.join("plugin.o");
        let libplugin_so = dir.join("libplugin.so");
        fs::write(&plugin_c, &plugin_src).unwrap();
        compile_c_pic(&plugin_c, &plugin_o, &[]);

        let st_plug = Command::new(cli_bin)
            .args([
                "-shared",
                "-soname=libplugin.so",
                plugin_o.to_str().unwrap(),
                "-o",
                libplugin_so.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(st_plug.status.success());

        // 3. Build `libunused.so` to test `--as-needed` + `--gc-sections` pruning!
        let unused_c = dir.join("unused.c");
        let unused_o = dir.join("unused.o");
        let libunused_so = dir.join("libunused.so");
        fs::write(&unused_c, "int never_called_dso_fn(void) { return 777; }\n").unwrap();
        compile_c_pic(&unused_c, &unused_o, &[]);
        let st_un = Command::new(cli_bin)
            .args([
                "-shared",
                "-soname",
                "libunused.so",
                unused_o.to_str().unwrap(),
                "-o",
                libunused_so.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(st_un.status.success());

        // 4. Compile `main.c` calling `libfoo.so`, `libc` (`puts`, `snprintf`, `atexit` from
        //    `libc_nonshared.a`!), and `dlopen`/`dlsym` on `libplugin.so`!
        let main_c = dir.join("main.c");
        fs::write(
            &main_c,
            format!(
                r#"
extern int puts(const char *s);
extern int snprintf(char *str, unsigned long size, const char *format, ...);
extern int atexit(void (*function)(void));
extern void *dlopen(const char *filename, int flags);
extern void *dlsym(void *handle, const char *symbol);
extern int dlclose(void *handle);

extern int g_foo_bias;
extern int foo_format_score(char *buf, unsigned long cap, int x);
extern int never_called_dso_fn(void);

static int g_main_ctor_ran = 0;

__attribute__((constructor))
static void main_init_ctor(void) {{
    g_main_ctor_ran = 7;
}}

static void on_atexit_cb(void) {{
    puts("ATEXIT_NONSHARED_OK");
}}

// Dead function referencing `libunused.so` — stripped by `--gc-sections`, so `--as-needed` MUST omit `libunused.so`!
int dead_caller_of_unused(void) {{
    return never_called_dso_fn();
}}

int main(void) {{
    if (g_main_ctor_ran != 7) return 91;
    if (g_foo_bias != 15) return 92;

    if (atexit(on_atexit_cb) != 0) return 93;

    char msg[64];
    int score = foo_format_score(msg, sizeof(msg), 20); // 20 + 15 = 35
    if (score != 35) return 94;
    puts(msg);

    // Dynamically `dlopen` `gpucc-ld -shared`'s `libplugin.so` and resolve symbols via `.gnu.hash`!
    void *h = dlopen("{plugin_path}", 2 /* RTLD_NOW */);
    if (!h) return 95;
    int (*fn0)(int) = (int (*)(int))dlsym(h, "plugin_sym_0");
    int (*fn19)(int) = (int (*)(int))dlsym(h, "plugin_sym_19");
    void *missing = dlsym(h, "plugin_sym_nonexistent_xyz");
    if (!fn0 || !fn19 || missing != 0) return 96;
    // fn0(10) = 11, fn19(10) = 10 + 58 = 68
    if (fn0(10) != 11 || fn19(10) != 68) return 97;
    dlclose(h);

    // 35 + 7 = 42!
    return score + g_main_ctor_ran;
}}
"#,
                plugin_path = libplugin_so.display()
            ),
        )
        .unwrap();
        let main_o = dir.join("main.o");
        compile_c_pic(&main_c, &main_o, &[]);

        // 5A. Link `-pie` (`ET_DYN` PIE executable) via `gpucc-ld` CLI!
        let main_pie = dir.join("main_pie");
        let st_pie = Command::new(cli_bin)
            .args([
                "-pie",
                "--dynamic-linker",
                "/lib/ld-linux-aarch64.so.1",
                scrt1_o.to_str().unwrap(),
                main_o.to_str().unwrap(),
                "-L",
                dir.to_str().unwrap(),
                "-L",
                libc_dir.to_str().unwrap(),
                "-lfoo",
                "--as-needed",
                "-lunused",
                "--no-as-needed",
                "-lc",
                "-rpath",
                dir.to_str().unwrap(),
                "--gc-sections",
                "--stats",
                "-o",
                main_pie.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            st_pie.status.success(),
            "gpucc-ld -pie failed: {}",
            String::from_utf8_lossy(&st_pie.stderr)
        );

        let re_pie = Command::new("readelf")
            .args(["-d", "-l", "-W"])
            .arg(&main_pie)
            .output()
            .unwrap();
        assert!(re_pie.status.success() && re_pie.stderr.is_empty());
        let pie_txt = String::from_utf8_lossy(&re_pie.stdout);
        assert!(pie_txt.contains("[libfoo.so.1]"));
        assert!(pie_txt.contains("[libc.so.6]"));
        assert!(
            !pie_txt.contains("libunused.so"),
            "--as-needed + --gc-sections must omit unused DT_NEEDED libunused.so!"
        );

        if !crate::common::require_fhs_dynamic_loader("test_live_aarch64_shared_lib_dlopen_gnu_script_and_dynamic_exec") {
            return;
        }
        // EXECUTE `main_pie` LIVE ON ARM64 LINUX!
        let run_pie = Command::new(&main_pie).output().expect("execute main_pie");
        assert_eq!(
            run_pie.status.code(),
            Some(42),
            "main_pie stderr: {}",
            String::from_utf8_lossy(&run_pie.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&run_pie.stdout),
            "FOO_SCORE=35\nATEXIT_NONSHARED_OK\nLIBFOO_FINI_OK\n"
        );

        // 5B. Link non-PIE `DynamicExec` (`ET_EXEC` at `0x400000` with `crt1.o`) and execute live!
        let main_exec = dir.join("main_dyn_exec");
        let st_exec = Command::new(cli_bin)
            .args([
                "--dynamic-linker=/lib/ld-linux-aarch64.so.1",
                crt1_o.to_str().unwrap(),
                main_o.to_str().unwrap(),
                "-L",
                dir.to_str().unwrap(),
                "-L",
                libc_dir.to_str().unwrap(),
                "-lfoo",
                "-lc",
                &format!("-rpath={}", dir.display()),
                "--gc-sections",
                "-o",
                main_exec.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            st_exec.status.success(),
            "gpucc-ld DynamicExec failed: {}",
            String::from_utf8_lossy(&st_exec.stderr)
        );
        assert_eq!(
            read_u16_le(&fs::read(&main_exec).unwrap(), 16).unwrap(),
            ET_EXEC
        );

        let run_exec = Command::new(&main_exec)
            .output()
            .expect("execute main_dyn_exec");
        assert_eq!(run_exec.status.code(), Some(42));
        assert_eq!(
            String::from_utf8_lossy(&run_exec.stdout),
            "FOO_SCORE=35\nATEXIT_NONSHARED_OK\nLIBFOO_FINI_OK\n"
        );
    }

    /// Live ARM64 TLS (`__thread`) verification covering `.tdata` + `.tbss`, 32-byte alignment
    /// (`align_up(16, 32) == 32` Variant I TCB header offset!), Local-Exec (`TLSLE`), Initial-Exec
    /// (`TLSIE` -> `R_AARCH64_TLS_TPREL64` across a `-shared` DSO!), AND `pthread_create` isolation!
    #[test]
    fn test_live_aarch64_tls_local_exec_initial_exec_and_pthreads() {
        if !crate::common::require_host_tools("test_live_aarch64_tls_local_exec_initial_exec_and_pthreads", &["gcc", "readelf"]) {
            return;
        }
        let dir = test_dir("arm64_live_tls");
        let cli_bin = env!("CARGO_BIN_EXE_gpucc-ld");
        let libc_so = gcc_print_file("libc.so");
        let libc_dir = libc_so.parent().unwrap().to_path_buf();
        let crt1_o = gcc_print_file("crt1.o");
        let scrt1_o = gcc_print_file("Scrt1.o");

        // 1. Build `libexttls.so` exporting an external `__thread` variable `g_dso_tls = 100`!
        let dso_c = dir.join("dso_tls.c");
        let dso_o = dir.join("dso_tls.o");
        let libexttls_so = dir.join("libexttls.so");
        fs::write(
            &dso_c,
            r#"
__thread int g_dso_tls = 100;
int get_dso_tls_from_lib(void) { return g_dso_tls; }
"#,
        )
        .unwrap();
        compile_c_pic(&dso_c, &dso_o, &["-ftls-model=initial-exec"]);
        let st_dso = Command::new(cli_bin)
            .args([
                "-shared",
                "-soname",
                "libexttls.so",
                dso_o.to_str().unwrap(),
                "-o",
                libexttls_so.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(st_dso.status.success());

        // 2A. Local-Exec (`-fno-pic -ftls-model=local-exec`) + 32B aligned `.tdata` + `.tbss` + `pthread_create`!
        let le_c = dir.join("tls_le_main.c");
        let le_o = dir.join("tls_le_main.o");
        let le_bin = dir.join("tls_le_bin");
        fs::write(
            &le_c,
            r#"
typedef unsigned long pthread_t;
extern int pthread_create(pthread_t *thread, const void *attr, void *(*start_routine)(void *), void *arg);
extern int pthread_join(pthread_t thread, void **retval);

__attribute__((aligned(32))) __thread int g_tls_aligned32 = 19;
__thread long g_tls_zero_tbss;
static __thread int s_tls_local = 23;

static void *worker_fn(void *arg) {
    (void)arg;
    // Worker thread MUST see fresh PT_TLS initializers (`19`, `0`, `23`), unaffected by main thread mutation!
    if (g_tls_aligned32 != 19 || g_tls_zero_tbss != 0 || s_tls_local != 23) {
        return (void *)99L;
    }
    g_tls_aligned32 = 500;
    g_tls_zero_tbss = 600;
    s_tls_local = 700;
    return (void *)(long)(g_tls_aligned32 + g_tls_zero_tbss - s_tls_local); // 400
}

int main(void) {
    if (g_tls_aligned32 != 19 || g_tls_zero_tbss != 0 || s_tls_local != 23) return 81;
    g_tls_aligned32 += 1; // 20
    g_tls_zero_tbss = 5;  // 5

    pthread_t th;
    if (pthread_create(&th, 0, worker_fn, 0) != 0) return 82;
    void *ret = 0;
    if (pthread_join(th, &ret) != 0) return 83;
    if ((long)ret != 400L) return 84;

    // Main thread's TLS values MUST remain completely untouched by worker thread!
    if (g_tls_aligned32 != 20 || g_tls_zero_tbss != 5 || s_tls_local != 23) return 85;
    return g_tls_aligned32 + (int)g_tls_zero_tbss + s_tls_local - 6; // 20 + 5 + 23 - 6 = 42!
}
"#,
        )
        .unwrap();
        let st_le_cc = Command::new("gcc")
            .args([
                "-O2",
                "-c",
                "-fno-pie",
                "-fno-pic",
                "-ftls-model=local-exec",
                "-fno-stack-protector",
            ])
            .arg(&le_c)
            .arg("-o")
            .arg(&le_o)
            .status()
            .unwrap();
        assert!(st_le_cc.success());

        let st_le_ld = Command::new(cli_bin)
            .args([
                "--dynamic-linker=/lib/ld-linux-aarch64.so.1",
                crt1_o.to_str().unwrap(),
                le_o.to_str().unwrap(),
                "-L",
                libc_dir.to_str().unwrap(),
                "-lc",
                "-o",
                le_bin.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            st_le_ld.status.success(),
            "TLSLE link failed: {}",
            String::from_utf8_lossy(&st_le_ld.stderr)
        );
        if !crate::common::require_fhs_dynamic_loader("test_live_aarch64_tls_local_exec_initial_exec_and_pthreads") {
            return;
        }
        let run_le = Command::new(&le_bin).status().unwrap();
        assert_eq!(run_le.code(), Some(42), "live ARM64 TLSLE + pthreads failed");

        // 2B. Initial-Exec (`-fPIC -ftls-model=initial-exec`) `-pie` accessing BOTH local TLS and
        //     external `g_dso_tls` from `libexttls.so` via `R_AARCH64_TLS_TPREL64`!
        let ie_c = dir.join("tls_ie_main.c");
        let ie_o = dir.join("tls_ie_main.o");
        let ie_bin = dir.join("tls_ie_pie");
        fs::write(
            &ie_c,
            r#"
extern __thread int g_dso_tls;
extern int get_dso_tls_from_lib(void);
__thread int g_exe_ie_tls = 12;
__thread int g_exe_ie_tbss;

int main(void) {
    if (g_dso_tls != 100 || g_exe_ie_tls != 12 || g_exe_ie_tbss != 0) return 71;
    g_dso_tls = 30;
    if (get_dso_tls_from_lib() != 30) return 72;
    return g_dso_tls + g_exe_ie_tls; // 30 + 12 = 42!
}
"#,
        )
        .unwrap();
        compile_c_pic(&ie_c, &ie_o, &["-ftls-model=initial-exec"]);

        let st_ie_ld = Command::new(cli_bin)
            .args([
                "-pie",
                "--dynamic-linker=/lib/ld-linux-aarch64.so.1",
                scrt1_o.to_str().unwrap(),
                ie_o.to_str().unwrap(),
                "-L",
                dir.to_str().unwrap(),
                "-L",
                libc_dir.to_str().unwrap(),
                "-lexttls",
                "-lc",
                "-rpath",
                dir.to_str().unwrap(),
                "-o",
                ie_bin.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            st_ie_ld.status.success(),
            "TLSIE link failed: {}",
            String::from_utf8_lossy(&st_ie_ld.stderr)
        );
        let run_ie = Command::new(&ie_bin).status().unwrap();
        assert_eq!(
            run_ie.code(),
            Some(42),
            "live ARM64 TLSIE cross-DSO execution failed"
        );
    }

    /// Live ARM64 AArch64 Range-Extension Veneer test (`veneer_range_bytes = 4096` across an 8 KiB
    /// executable padding gap, testing BOTH forward `BL` `CALL26` and backward `B` `JUMP26` veneers!).
    #[test]
    fn test_live_aarch64_veneers_4kb_threshold_across_8kb_gap() {
        if !crate::common::require_host_tools("test_live_aarch64_veneers_4kb_threshold_across_8kb_gap", &["gcc", "readelf"]) {
            return;
        }
        let dir = test_dir("arm64_live_veneers_8kb");

        // TU 1 (`early.o`, placed BEFORE the 8 KiB `.text.pad` gap):
        // - `_start` calls `far_callee` across the 8 KiB gap (`|far_callee - _start| > 8192 > 4096` -> forward veneer!)
        // - `early_bonus` (`return x + 12`) is tail-jumped (`B` / `R_AARCH64_JUMP26`) BACKWARD by `far_callee` across the 8 KiB gap!
        let early_s = dir.join("early.s");
        let early_o = dir.join("early.o");
        fs::write(
            &early_s,
            r#"
.section .text.early, "ax", %progbits
.globl _start
.type _start, %function
_start:
    mov w0, #30
    bl far_callee
    mov x8, #93
    svc #0

.globl early_bonus
.type early_bonus, %function
early_bonus:
    add w0, w0, #12
    ret
"#,
        )
        .unwrap();

        // TU 2 (`pad8k.o`, 8192 bytes of `nop`s in `.text.pad`)
        let pad_s = dir.join("pad8k.s");
        let pad_o = dir.join("pad8k.o");
        fs::write(
            &pad_s,
            r#"
.section .text.pad, "ax", %progbits
.globl keep_pad_8k
keep_pad_8k:
    .rept 2048
    nop
    .endr
    ret
"#,
        )
        .unwrap();

        // TU 3 (`far.o`, placed AFTER the 8 KiB gap):
        // `far_callee` tail-jumps BACKWARD across the 8 KiB gap via `b early_bonus` (`R_AARCH64_JUMP26` -> backward veneer!)
        let far_s = dir.join("far.s");
        let far_o = dir.join("far.o");
        fs::write(
            &far_s,
            r#"
.section .text.far, "ax", %progbits
.globl far_callee
.type far_callee, %function
far_callee:
    b early_bonus
"#,
        )
        .unwrap();

        for (s, o) in [(&early_s, &early_o), (&pad_s, &pad_o), (&far_s, &far_o)] {
            let st = Command::new("gcc")
                .args(["-c", s.to_str().unwrap(), "-o", o.to_str().unwrap()])
                .status()
                .unwrap();
            assert!(st.success());
        }

        let out_bin = dir.join("veneer_exec");
        let stats = link_files(
            &[&early_o, &pad_o, &far_o],
            &out_bin,
            &LinkerConfig {
                veneer_range_bytes: 4096,
                gc_sections: false,
                ..LinkerConfig::default()
            },
        )
        .expect("link with 4096-byte AArch64 veneer range across 8 KiB gap");

        assert_eq!(
            stats.veneers_inserted, 2,
            "expected 2 synthesized veneers (1 forward CALL26 + 1 backward JUMP26)"
        );

        // Verify exact 16-byte veneer instruction words (`ADRP x16; ADD x16; BR x16 = 0xd61f0200; NOP = 0xd503201f`)
        let bin_bytes = fs::read(&out_bin).unwrap();
        let secs = parse_section_map(&bin_bytes);
        let (_, text_foff, text_sz) = secs[".text"];
        let text_slice = &bin_bytes[text_foff..text_foff + text_sz];
        let mut br_x16_count = 0usize;
        for chunk in text_slice.chunks_exact(4) {
            let w = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if w == 0xd61f_0200 {
                br_x16_count += 1;
            }
        }
        assert_eq!(br_x16_count, 2, "expected two `br x16` veneer stubs in .text");

        // EXECUTE NATIVELY ON ARM64 LINUX: `30 + 12 = 42`!
        let run = Command::new(&out_bin)
            .status()
            .expect("execute live ARM64 veneer binary");
        assert_eq!(run.code(), Some(42));
    }

    /// Full GCC CRT (`Scrt1.o + crti.o + crtbeginS.o + app.o + crtendS.o + crtn.o`) + `libgcc_s.so`
    /// (`GROUP ( libgcc_s.so.1 -lgcc )` relative script!) + `DT_SONAME`-absent basename fallback +
    /// custom `--sysroot` GNU `ld` `INPUT(...)` / `GROUP(... AS_NEEDED(...))` script live on ARM64!
    #[test]
    fn test_live_aarch64_full_gcc_crt_libgcc_script_and_soname_basename_fallback() {
        if !crate::common::require_host_tools("test_live_aarch64_full_gcc_crt_libgcc_script_and_soname_basename_fallback", &["gcc", "readelf"]) {
            return;
        }
        if !crate::common::require_fhs_dynamic_loader(
            "test_live_aarch64_full_gcc_crt_libgcc_script_and_soname_basename_fallback",
        ) {
            return;
        }
        let dir = test_dir("arm64_full_crt_and_scripts");
        let cli_bin = env!("CARGO_BIN_EXE_gpucc-ld");

        let scrt1 = gcc_print_file("Scrt1.o");
        let crti = gcc_print_file("crti.o");
        let crtbegin_s = gcc_print_file("crtbeginS.o");
        let crtend_s = gcc_print_file("crtendS.o");
        let crtn = gcc_print_file("crtn.o");
        let libc_so = gcc_print_file("libc.so");
        let libgcc_s_so = gcc_print_file("libgcc_s.so");

        let libc_dir = libc_so.parent().unwrap().to_path_buf();
        let gcc_dir = libgcc_s_so.parent().unwrap().to_path_buf();

        // 1. Build `sub/libnosoname.so` WITHOUT `-soname` -> `DT_NEEDED` MUST fall back to basename `"libnosoname.so"`!
        let sub_dir = dir.join("sub");
        fs::create_dir_all(&sub_dir).unwrap();
        let noso_c = sub_dir.join("noso.c");
        let noso_o = sub_dir.join("noso.o");
        let noso_so = sub_dir.join("libnosoname.so");
        fs::write(&noso_c, "int nosoname_val(void) { return 42; }\n").unwrap();
        compile_c_pic(&noso_c, &noso_o, &[]);

        let st_noso = Command::new(cli_bin)
            .args([
                "-shared",
                noso_o.to_str().unwrap(),
                "-o",
                noso_so.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(st_noso.status.success());

        // Write a custom GNU `ld` script using `/* comments */`, `OUTPUT_FORMAT`, `INPUT`, `GROUP`,
        // `AS_NEEDED`, and `=/...` sysroot-prefixed paths!
        let fake_sysroot = dir.join("sysroot");
        let fake_usr_lib = fake_sysroot.join("usr/lib");
        fs::create_dir_all(&fake_usr_lib).unwrap();
        fs::copy(&noso_so, fake_usr_lib.join("libnosoname.so")).unwrap();

        let custom_script = dir.join("libwrapped.so");
        fs::write(
            &custom_script,
            "/* Custom GNU ld script with sysroot & comments */\n\
             OUTPUT_FORMAT(elf64-littleaarch64)\n\
             INPUT ( =/usr/lib/libnosoname.so )\n",
        )
        .unwrap();

        // 2. Compile `app.c` and link with full GCC CRT objects + `libgcc_s.so` + `libc.so` + `libwrapped.so`!
        let app_c = dir.join("app.c");
        let app_o = dir.join("app.o");
        let app_bin = dir.join("app_full_crt");
        fs::write(
            &app_c,
            r#"
extern int puts(const char *s);
extern int nosoname_val(void);
int main(void) {
    puts("FULL_CRT_OK");
    return nosoname_val();
}
"#,
        )
        .unwrap();
        compile_c_pic(&app_c, &app_o, &[]);

        let st_full = Command::new(cli_bin)
            .args([
                "-pie",
                "--dynamic-linker=/lib/ld-linux-aarch64.so.1",
                &format!("--sysroot={}", fake_sysroot.display()),
                scrt1.to_str().unwrap(),
                crti.to_str().unwrap(),
                crtbegin_s.to_str().unwrap(),
                app_o.to_str().unwrap(),
                "-L",
                dir.to_str().unwrap(),
                "-L",
                gcc_dir.to_str().unwrap(),
                "-L",
                libc_dir.to_str().unwrap(),
                "-lwrapped",
                "--as-needed",
                "-lgcc_s",
                "--no-as-needed",
                "-lc",
                crtend_s.to_str().unwrap(),
                crtn.to_str().unwrap(),
                "-rpath",
                fake_usr_lib.to_str().unwrap(),
                "-o",
                app_bin.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            st_full.status.success(),
            "full CRT link failed: {}",
            String::from_utf8_lossy(&st_full.stderr)
        );

        let re_full = Command::new("readelf")
            .args(["-d", "-W"])
            .arg(&app_bin)
            .output()
            .unwrap();
        assert!(re_full.status.success() && re_full.stderr.is_empty());
        let re_txt = String::from_utf8_lossy(&re_full.stdout);
        // Verify `DT_NEEDED` fell back cleanly to basename `[libnosoname.so]` (no `/tmp/...` prefix)!
        assert!(
            re_txt.contains("Shared library: [libnosoname.so]"),
            "expected basename fallback [libnosoname.so] in DT_NEEDED, got:\n{re_txt}"
        );

        let exec_full = Command::new(&app_bin).output().unwrap();
        assert_eq!(exec_full.status.code(), Some(42));
        assert_eq!(String::from_utf8_lossy(&exec_full.stdout), "FULL_CRT_OK\n");
    }
}
