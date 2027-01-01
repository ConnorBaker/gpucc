//! Multi-TU `EM_X86_64` ELF64 Linking, Relocation Patching, `GRP_COMDAT` Deduplication,
//! `.nv_fatbin` / `.gpu_ptx` Device Payload Preservation, and Issue #11 Unreferenced `UND` Verification.

use std::collections::HashMap;

use gpucc_ld::elf::*;
use gpucc_ld::{link_raw_inputs, IcfMode, LinkerConfig, RawInput};

// ============================================================
// Minimal Clean In-Memory ELF64 `ET_REL` (`EM_X86_64`) Builder for Tests
// ============================================================
struct TestSec {
    name: String,
    sh_type: u32,
    sh_flags: u64,
    align: u64,
    entsize: u64,
    data: Vec<u8>,
    sh_link: u32,
    sh_info: u32,
}

struct TestSym {
    name: String,
    bind: u8,
    st_type: u8,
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

#[derive(Default)]
struct Elf64ObjBuilder {
    sections: Vec<TestSec>,
    symbols: Vec<TestSym>,
    relas: Vec<TestRela>,
}

impl Elf64ObjBuilder {
    fn new() -> Self {
        Self::default()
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
        let idx = (self.sections.len() + 1) as u16; // +1 for SHT_NULL
        self.sections.push(TestSec {
            name: name.to_string(),
            sh_type,
            sh_flags,
            align,
            entsize,
            data,
            sh_link: 0,
            sh_info: 0,
        });
        idx
    }

    fn add_comdat_group(&mut self, sig_sym_idx: u32, member_shndxs: &[u16]) -> u16 {
        let mut grp_data = Vec::with_capacity((1 + member_shndxs.len()) * 4);
        grp_data.extend_from_slice(&GRP_COMDAT.to_le_bytes());
        for &m in member_shndxs {
            grp_data.extend_from_slice(&(m as u32).to_le_bytes());
        }
        let idx = (self.sections.len() + 1) as u16;
        self.sections.push(TestSec {
            name: ".group".to_string(),
            sh_type: SHT_GROUP,
            sh_flags: 0,
            align: 4,
            entsize: 4,
            data: grp_data,
            sh_link: 0, // patched to .symtab shndx during build()
            sh_info: sig_sym_idx,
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
        let idx = (self.symbols.len() + 1) as u32; // +1 for STN_UNDEF
        self.symbols.push(TestSym {
            name: name.to_string(),
            bind,
            st_type,
            shndx,
            value,
            size,
        });
        idx
    }

    fn add_rela(&mut self, target_sec_shndx: u16, offset: u64, sym_idx: u32, r_type: u32, addend: i64) {
        self.relas.push(TestRela {
            target_sec_shndx: target_sec_shndx as u32,
            offset,
            sym_idx,
            r_type,
            addend,
        });
    }

    fn finish(mut self) -> Vec<u8> {
        // Group relas by target section
        let mut rela_by_sec: HashMap<u32, Vec<TestRela>> = HashMap::new();
        for r in self.relas {
            rela_by_sec.entry(r.target_sec_shndx).or_default().push(r);
        }
        let mut rela_secs: Vec<(u32, Vec<u8>)> = Vec::new();
        let mut keys: Vec<u32> = rela_by_sec.keys().copied().collect();
        keys.sort_unstable();
        for sec_idx in keys {
            let list = &rela_by_sec[&sec_idx];
            let mut bytes = Vec::with_capacity(list.len() * ELF64_RELA_SIZE);
            for r in list {
                bytes.extend_from_slice(&r.offset.to_le_bytes());
                let info = ((r.sym_idx as u64) << 32) | (r.r_type as u64);
                bytes.extend_from_slice(&info.to_le_bytes());
                bytes.extend_from_slice(&r.addend.to_le_bytes());
            }
            rela_secs.push((sec_idx, bytes));
        }

        // Build `.strtab` & `.symtab` (locals must precede globals)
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

        let mut first_global = 1u32;
        for sym in &self.symbols {
            if sym.bind == STB_LOCAL {
                first_global += 1;
            }
        }

        let mut symtab = vec![0u8; ELF64_SYM_SIZE]; // STN_UNDEF
        for sym in &self.symbols {
            let st_name = push_str(&sym.name);
            let mut entry = [0u8; ELF64_SYM_SIZE];
            write_u32_le(&mut entry, 0, st_name);
            entry[4] = (sym.bind << 4) | (sym.st_type & 0xf);
            entry[5] = 0;
            write_u16_le(&mut entry, 6, sym.shndx);
            write_u64_le(&mut entry, 8, sym.value);
            write_u64_le(&mut entry, 16, sym.size);
            symtab.extend_from_slice(&entry);
        }

        let symtab_shndx = (1 + self.sections.len() + rela_secs.len()) as u32;
        let strtab_shndx = symtab_shndx + 1;
        let shstrtab_shndx = strtab_shndx + 1;
        let total_shnum = (shstrtab_shndx + 1) as usize;

        for sec in &mut self.sections {
            if sec.sh_type == SHT_GROUP {
                sec.sh_link = symtab_shndx;
            }
        }

        // Build `.shstrtab`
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
        let mut shdrs: Vec<[u8; ELF64_SHDR_SIZE]> = Vec::with_capacity(total_shnum);
        shdrs.push([0u8; ELF64_SHDR_SIZE]); // [0] SHT_NULL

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
            write_u32_le(&mut sh, 40, sec.sh_link);
            write_u32_le(&mut sh, 44, sec.sh_info);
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

        // .symtab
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

        // .strtab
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

        // .shstrtab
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

        // Write `Elf64_Ehdr`
        buf[0..4].copy_from_slice(&ELFMAG);
        buf[4] = ELFCLASS64;
        buf[5] = ELFDATA2LSB;
        buf[6] = EV_CURRENT;
        write_u16_le(&mut buf, 16, ET_REL);
        write_u16_le(&mut buf, 18, EM_X86_64);
        write_u32_le(&mut buf, 20, EV_CURRENT as u32);
        write_u64_le(&mut buf, 40, shoff);
        write_u16_le(&mut buf, 52, ELF64_EHDR_SIZE as u16);
        write_u16_le(&mut buf, 58, ELF64_SHDR_SIZE as u16);
        write_u16_le(&mut buf, 60, total_shnum as u16);
        write_u16_le(&mut buf, 62, shstrtab_shndx as u16);
        buf
    }
}

#[test]
fn test_x86_64_relocs_got_comdat_fatbin_and_unreferenced_undef() {
    // --------------------------------------------------------
    // TU 1 (`main_x86.o`):
    // - `.text`: `_start` using:
    //   * `call helper_fn` (`R_X86_64_PLT32`, addend -4) at offset 1 (`e8 00 00 00 00`)
    //   * `lea ro_banner(%rip), %rsi` (`R_X86_64_PC32`, addend -4) at offset 8 (`48 8d 35 00 00 00 00`)
    //   * `mov shared_counter@GOTPCREL(%rip), %rax` (`R_X86_64_REX_GOTPCRELX`, addend -4) at offset 15 (`48 8b 05 00 00 00 00`)
    //   * `mov $ro_banner, %rdi` (`R_X86_64_32S`, addend 0) at offset 22 (`48 c7 c7 00 00 00 00`)
    //   * `call comdat_tmpl` (`R_X86_64_PLT32`, addend -4) at offset 27 (`e8 00 00 00 00`)
    // - `.text.comdat`: `comdat_tmpl` inside `SHT_GROUP` (`GRP_COMDAT`, signature `"comdat_tmpl"`) returning `0x11`
    // - `.nv_fatbin`: simulated 32-byte NVIDIA CUDA fatbin header (`0xba55ed50` magic + payload)
    // - `.gpu_ptx`: simulated PTX kernel text `.version 8.5\n.target sm_90\n\0`
    // - Unreferenced `GLOBAL DEFAULT UND` symbol `unused_extern_printf` (Issue #11 test!)
    // --------------------------------------------------------
    let mut b1 = Elf64ObjBuilder::new();
    let mut text1 = Vec::new();
    text1.extend_from_slice(&[0xe8, 0, 0, 0, 0]); // [0..5] call helper_fn (r_offset = 1)
    text1.extend_from_slice(&[0x48, 0x8d, 0x35, 0, 0, 0, 0]); // [5..12] lea ro_banner(%rip), %rsi (r_offset = 8)
    text1.extend_from_slice(&[0x48, 0x8b, 0x05, 0, 0, 0, 0]); // [12..19] mov shared_counter@GOTPCREL(%rip), %rax (r_offset = 15)
    text1.extend_from_slice(&[0x48, 0xc7, 0xc7, 0, 0, 0, 0]); // [19..26] mov $ro_banner, %rdi (r_offset = 22)
    text1.extend_from_slice(&[0xe8, 0, 0, 0, 0]); // [26..31] call comdat_tmpl (r_offset = 27)
    text1.push(0xc3); // [31] ret

    let s_text1 = b1.add_section(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 16, 0, text1);
    let s_comdat1 = b1.add_section(
        ".text.comdat_tmpl",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR | SHF_GROUP,
        16,
        0,
        vec![0xb8, 0x11, 0x00, 0x00, 0x00, 0xc3], // mov $0x11, %eax; ret (MUST WIN!)
    );

    let mut fatbin_payload = vec![0x50, 0xed, 0x55, 0xba, 0x01, 0x00, 0x10, 0x00];
    fatbin_payload.extend_from_slice(b"BLACKWELL_SM100_CUBIN_PAYLOAD!!");
    let s_fatbin = b1.add_section(".nv_fatbin", SHT_PROGBITS, SHF_ALLOC, 16, 0, fatbin_payload.clone());
    // NVCC writable `.nvFatBinSegment` (`SHF_ALLOC | SHF_WRITE | SHF_GNU_RETAIN`) holding 24-byte `__fatBinC_Wrapper_t`
    // with 64-bit relocation at +8 pointing to `.nv_fatbin`, plus `__nv_module_id`!
    let mut fatbin_seg_wrapper = vec![0x66, 0x2f, 0x62, 0x46, 0x01, 0x00, 0x00, 0x00];
    fatbin_seg_wrapper.extend_from_slice(&[0u8; 16]);
    let s_fatbin_seg = b1.add_section(
        ".nvFatBinSegment",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE | SHF_GNU_RETAIN,
        8,
        0,
        fatbin_seg_wrapper,
    );
    let mod_id_payload = b"_24_gpu_kernel_cu_9a8b7c6d\0".to_vec();
    let _s_nv_mod_id = b1.add_section(
        "__nv_module_id",
        SHT_PROGBITS,
        SHF_ALLOC,
        8,
        0,
        mod_id_payload.clone(),
    );
    let ptx_payload = b".version 8.5\n.target sm_100\n.visible .entry kern() { ret; }\0".to_vec();
    let _s_ptx = b1.add_section(".gpu_ptx", SHT_PROGBITS, SHF_ALLOC, 8, 0, ptx_payload.clone());

    let sym_fatbin_local = b1.add_symbol("", STB_LOCAL, STT_SECTION, s_fatbin, 0, 0);
    let _sym_start = b1.add_symbol("_start", STB_GLOBAL, STT_FUNC, s_text1, 0, 32);
    let sym_comdat1 = b1.add_symbol("comdat_tmpl", STB_GLOBAL, STT_FUNC, s_comdat1, 0, 6);
    let sym_helper_u = b1.add_symbol("helper_fn", STB_GLOBAL, STT_NOTYPE, SHN_UNDEF, 0, 0);
    let sym_banner_u = b1.add_symbol("ro_banner", STB_GLOBAL, STT_NOTYPE, SHN_UNDEF, 0, 0);
    let sym_counter_u = b1.add_symbol("shared_counter", STB_GLOBAL, STT_NOTYPE, SHN_UNDEF, 0, 0);
    // Issue #11: unreferenced `SHN_UNDEF` prototype with ZERO relocations!
    let _sym_unused_printf =
        b1.add_symbol("unused_extern_printf", STB_GLOBAL, STT_NOTYPE, SHN_UNDEF, 0, 0);

    b1.add_comdat_group(sym_comdat1, &[s_comdat1]);
    b1.add_rela(s_fatbin_seg, 8, sym_fatbin_local, R_X86_64_64, 0);
    b1.add_rela(s_text1, 1, sym_helper_u, R_X86_64_PLT32, -4);
    b1.add_rela(s_text1, 8, sym_banner_u, R_X86_64_PC32, -4);
    b1.add_rela(s_text1, 15, sym_counter_u, R_X86_64_REX_GOTPCRELX, -4);
    b1.add_rela(s_text1, 22, sym_banner_u, R_X86_64_32S, 0);
    b1.add_rela(s_text1, 27, sym_comdat1, R_X86_64_PLT32, -4);
    let obj1 = b1.finish();

    // --------------------------------------------------------
    // TU 2 (`helper_x86.o`):
    // - `.text.helper`: `helper_fn` using `R_X86_64_GOTPCRELX` on `shared_counter`
    // - `.text.comdat_tmpl`: duplicate `GRP_COMDAT` group for `comdat_tmpl` returning `0x99` (MUST BE DISCARDED!)
    // - `.rodata`: `ro_banner` (`"GPUCC_X86\0"`)
    // - `.data`: `shared_counter` (`0x12345678`) + 64-bit pointer to `helper_fn` (`R_X86_64_64`)
    // --------------------------------------------------------
    let mut b2 = Elf64ObjBuilder::new();
    let s_text2 = b2.add_section(
        ".text.helper",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        0,
        vec![0x8b, 0x05, 0, 0, 0, 0, 0xc3], // mov shared_counter@GOTPCREL(%rip), %eax; ret (r_offset = 2)
    );
    let s_comdat2 = b2.add_section(
        ".text.comdat_tmpl",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR | SHF_GROUP,
        16,
        0,
        vec![0xb8, 0x99, 0x00, 0x00, 0x00, 0xc3], // losing duplicate COMDAT body
    );
    let s_ro2 = b2.add_section(".rodata", SHT_PROGBITS, SHF_ALLOC, 8, 0, b"GPUCC_X86\0".to_vec());
    let mut data2 = vec![0x78, 0x56, 0x34, 0x12, 0, 0, 0, 0];
    data2.extend_from_slice(&[0u8; 8]); // [8..16] 64-bit pointer patched by R_X86_64_64
    let s_data2 = b2.add_section(".data", SHT_PROGBITS, SHF_ALLOC | SHF_WRITE, 8, 0, data2);

    let sym_helper_def = b2.add_symbol("helper_fn", STB_GLOBAL, STT_FUNC, s_text2, 0, 7);
    let sym_comdat2 = b2.add_symbol("comdat_tmpl", STB_GLOBAL, STT_FUNC, s_comdat2, 0, 6);
    let _sym_banner_def = b2.add_symbol("ro_banner", STB_GLOBAL, STT_OBJECT, s_ro2, 0, 10);
    let sym_counter_def = b2.add_symbol("shared_counter", STB_GLOBAL, STT_OBJECT, s_data2, 0, 4);

    b2.add_comdat_group(sym_comdat2, &[s_comdat2]);
    b2.add_rela(s_text2, 2, sym_counter_def, R_X86_64_GOTPCRELX, -4);
    b2.add_rela(s_data2, 8, sym_helper_def, R_X86_64_64, 0);
    let obj2 = b2.finish();

    // Link with `--gc-sections --icf`!
    let linked = link_raw_inputs(
        &[
            RawInput {
                name: "main_x86.o".to_string(),
                bytes: obj1,
            },
            RawInput {
                name: "helper_x86.o".to_string(),
                bytes: obj2,
            },
        ],
        &LinkerConfig {
            gc_sections: true,
            icf: IcfMode::All,
            ..LinkerConfig::default()
        },
    )
    .expect("link x86_64 multi-TU objects");

    assert_eq!(linked.stats.arch_name, "EM_X86_64");
    assert_eq!(linked.stats.discarded_comdat_groups, 1);
    assert_eq!(linked.stats.got_entries, 1); // Both TUs share ONE deduplicated `.got` slot for `shared_counter`!

    let out = &linked.bytes;
    assert_eq!(&out[0..4], &ELFMAG);
    assert_eq!(read_u16_le(out, 16).unwrap(), ET_EXEC);
    assert_eq!(read_u16_le(out, 18).unwrap(), EM_X86_64);

    // Inspect Phdrs (`R-X`, `R--`, `RW-`, `PT_GNU_STACK`)
    let phoff = read_u64_le(out, 32).unwrap() as usize;
    let phnum = read_u16_le(out, 56).unwrap() as usize;
    let mut load_flags = Vec::new();
    let mut stack_flags = None;
    for i in 0..phnum {
        let off = phoff + i * ELF64_PHDR_SIZE;
        let p_type = read_u32_le(out, off).unwrap();
        let p_flags = read_u32_le(out, off + 4).unwrap();
        if p_type == PT_LOAD {
            load_flags.push(p_flags);
        } else if p_type == PT_GNU_STACK {
            stack_flags = Some(p_flags);
        }
    }
    assert_eq!(load_flags, vec![PF_R | PF_X, PF_R, PF_R | PF_W]);
    assert_eq!(stack_flags, Some(PF_R | PF_W));

    // Parse output section headers & `.symtab`
    let shoff = read_u64_le(out, 40).unwrap() as usize;
    let shnum = read_u16_le(out, 60).unwrap() as usize;
    let shstrndx = read_u16_le(out, 62).unwrap() as usize;
    let shstr_off = read_u64_le(out, shoff + shstrndx * ELF64_SHDR_SIZE + 24).unwrap() as usize;
    let shstr_sz = read_u64_le(out, shoff + shstrndx * ELF64_SHDR_SIZE + 32).unwrap() as usize;
    let shstrtab = &out[shstr_off..shstr_off + shstr_sz];

    let mut secs: HashMap<String, (u64, usize, usize)> = HashMap::new(); // name -> (vma, file_off, size)
    let mut syms: HashMap<String, u64> = HashMap::new();

    for i in 1..shnum {
        let off = shoff + i * ELF64_SHDR_SIZE;
        let nm_off = read_u32_le(out, off).unwrap() as usize;
        let sh_type = read_u32_le(out, off + 4).unwrap();
        let sh_addr = read_u64_le(out, off + 16).unwrap();
        let sh_offset = read_u64_le(out, off + 24).unwrap() as usize;
        let sh_size = read_u64_le(out, off + 32).unwrap() as usize;
        let name = read_cstr(shstrtab, nm_off).unwrap().to_string();

        if sh_type == SHT_SYMTAB {
            let str_idx = read_u32_le(out, off + 40).unwrap() as usize;
            let str_off =
                read_u64_le(out, shoff + str_idx * ELF64_SHDR_SIZE + 24).unwrap() as usize;
            let str_sz =
                read_u64_le(out, shoff + str_idx * ELF64_SHDR_SIZE + 32).unwrap() as usize;
            let strtab = &out[str_off..str_off + str_sz];
            for s in 1..(sh_size / ELF64_SYM_SIZE) {
                let so = sh_offset + s * ELF64_SYM_SIZE;
                let st_name = read_u32_le(out, so).unwrap() as usize;
                let st_val = read_u64_le(out, so + 8).unwrap();
                syms.insert(read_cstr(strtab, st_name).unwrap().to_string(), st_val);
            }
        } else {
            secs.insert(name, (sh_addr, sh_offset, sh_size));
        }
    }

    // 1. Verify `.nv_fatbin`, writable `.nvFatBinSegment`, `__nv_module_id`, and `.gpu_ptx` survived `--gc-sections`!
    let &(fb_vma, fb_off, fb_sz) = secs.get(".nv_fatbin").expect(".nv_fatbin preserved");
    assert_eq!(&out[fb_off..fb_off + fb_sz], fatbin_payload.as_slice());
    let &(fbs_vma, fbs_off, fbs_sz) = secs
        .get(".nvFatBinSegment")
        .expect("writable .nvFatBinSegment preserved as distinct output section");
    assert_eq!(fbs_sz, 24);
    assert_eq!(
        read_u64_le(out, fbs_off + 8).unwrap(),
        fb_vma,
        ".nvFatBinSegment wrapper +8 must relocate to .nv_fatbin VMA"
    );
    let &(got_vma_chk, _, _) = secs.get(".got").unwrap();
    // Writable `.nvFatBinSegment` must reside in the `RW-` segment (same 4 KiB page region as `.data`/`.got`)!
    assert_eq!(fbs_vma & !0xfff, got_vma_chk & !0xfff);
    let &(_mid_vma, mid_off, mid_sz) = secs
        .get("__nv_module_id")
        .expect("__nv_module_id preserved");
    assert_eq!(&out[mid_off..mid_off + mid_sz], mod_id_payload.as_slice());
    let &(_ptx_vma, ptx_off, ptx_sz) = secs.get(".gpu_ptx").expect(".gpu_ptx preserved");
    assert_eq!(&out[ptx_off..ptx_off + ptx_sz], ptx_payload.as_slice());

    // 2. Verify `.got` slot holds exact 64-bit VMA of `shared_counter`!
    let &(got_vma, got_off, got_sz) = secs.get(".got").expect(".got allocated");
    assert_eq!(got_sz, 8);
    let counter_vma = syms["shared_counter"];
    assert_eq!(read_u64_le(out, got_off).unwrap(), counter_vma);

    // 3. Verify exact patched x86-64 displacements in `.text`!
    let &(text_vma, text_off, _) = secs.get(".text").unwrap();
    let start_vma = syms["_start"];
    assert_eq!(linked.entry_vma, start_vma);
    let start_off = text_off + ((start_vma - text_vma) as usize);

    // [1..5] R_X86_64_PLT32: `helper_fn - (start_vma + 5)`
    let helper_vma = syms["helper_fn"];
    let disp_plt32 = read_u32_le(out, start_off + 1).unwrap() as i32;
    assert_eq!(
        (start_vma as i64) + 5 + (disp_plt32 as i64),
        helper_vma as i64,
        "R_X86_64_PLT32 displacement mismatch"
    );

    // [8..12] R_X86_64_PC32: `ro_banner - (start_vma + 12)`
    let banner_vma = syms["ro_banner"];
    let disp_pc32 = read_u32_le(out, start_off + 8).unwrap() as i32;
    assert_eq!(
        (start_vma as i64) + 12 + (disp_pc32 as i64),
        banner_vma as i64,
        "R_X86_64_PC32 displacement mismatch"
    );

    // [15..19] R_X86_64_REX_GOTPCRELX: `got_vma - (start_vma + 19)`
    let disp_got = read_u32_le(out, start_off + 15).unwrap() as i32;
    assert_eq!(
        (start_vma as i64) + 19 + (disp_got as i64),
        got_vma as i64,
        "R_X86_64_REX_GOTPCRELX displacement mismatch"
    );

    // [22..26] R_X86_64_32S: `ro_banner` direct 32-bit sign-extended VMA
    let imm_32s = read_u32_le(out, start_off + 22).unwrap() as i32 as i64;
    assert_eq!(imm_32s as u64, banner_vma, "R_X86_64_32S immediate mismatch");

    // [27..31] Winning `GRP_COMDAT` `comdat_tmpl` body has `0x11` (from TU 1), NOT `0x99` (from TU 2)!
    let comdat_vma = syms["comdat_tmpl"];
    let disp_comdat = read_u32_le(out, start_off + 27).unwrap() as i32;
    assert_eq!(
        (start_vma as i64) + 31 + (disp_comdat as i64),
        comdat_vma as i64
    );
    let comdat_file_off = text_off + ((comdat_vma - text_vma) as usize);
    assert_eq!(
        &out[comdat_file_off..comdat_file_off + 6],
        &[0xb8, 0x11, 0x00, 0x00, 0x00, 0xc3],
        "winning COMDAT group must come from lowest obj_id"
    );

    // 4. Verify `R_X86_64_64` 64-bit absolute pointer in `.data + 8`!
    let &(_data_vma, data_off, _) = secs.get(".data").unwrap();
    assert_eq!(read_u64_le(out, data_off + 8).unwrap(), helper_vma);
}

#[test]
fn test_x86_64_two_hop_merkle_icf_and_shf_merge_stt_section_pc32() {
    // Tests:
    // 1) `SHF_MERGE | SHF_STRINGS` with `STT_SECTION` + `R_X86_64_PC32` (`r_addend = str_off - 4`)!
    // 2) 2-hop Merkle ICF: `wrap_a -> leaf_a` and `wrap_b -> leaf_b` MUST fold,
    //    whereas `wrap_c -> leaf_other` (identical `.text` bytes in `wrap_c`!) MUST NOT fold!
    // 3) GNU `ld` archive extraction semantics: a strong (`STB_GLOBAL`) `.symtab` `UND`
    //    `ghost_in_archive` extracts `ghost.o` from `libghost.a` (and `--gc-sections` then
    //    prunes its unreferenced `.text.ghost`), whereas a weak (`STB_WEAK`) `UND`
    //    `weak_ghost_in_archive` MUST NOT pull `weak_ghost.o` from `libghost.a`!
    let mut b_main = Elf64ObjBuilder::new();

    // `.rodata.str1.1`: "alpha\0beta_shared\0" ("beta_shared\0" starts at offset 6!)
    let s_str1 = b_main.add_section(
        ".rodata.str1.1",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_MERGE | SHF_STRINGS,
        1,
        1,
        b"alpha\0beta_shared\0".to_vec(),
    );

    // `_start`:
    // [0..7]   lea 6(%rip_str), %rsi  -> R_X86_64_PC32 against STT_SECTION(s_str1) with r_addend = 6 - 4 = +2!
    // [7..12]  call wrap_a
    // [12..17] call wrap_b
    // [17..22] call wrap_c
    // [22]     ret
    let mut start_code = Vec::new();
    start_code.extend_from_slice(&[0x48, 0x8d, 0x35, 0, 0, 0, 0]);
    start_code.extend_from_slice(&[0xe8, 0, 0, 0, 0]);
    start_code.extend_from_slice(&[0xe8, 0, 0, 0, 0]);
    start_code.extend_from_slice(&[0xe8, 0, 0, 0, 0]);
    start_code.push(0xc3);
    let s_start = b_main.add_section(
        ".text._start",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        0,
        start_code,
    );

    let s_leaf_a = b_main.add_section(
        ".text.leaf_a",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        0,
        vec![0xb8, 0x2a, 0, 0, 0, 0xc3], // mov $42, %eax; ret
    );
    let s_leaf_b = b_main.add_section(
        ".text.leaf_b",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        0,
        vec![0xb8, 0x2a, 0, 0, 0, 0xc3], // identical to leaf_a!
    );
    let s_leaf_other = b_main.add_section(
        ".text.leaf_other",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        0,
        vec![0xb8, 0x63, 0, 0, 0, 0xc3], // mov $99, %eax; ret (different!)
    );

    // Three wrapper sections with IDENTICAL raw `.text` bytes (`e8 00 00 00 00 c3`):
    let s_wrap_a = b_main.add_section(
        ".text.wrap_a",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        0,
        vec![0xe8, 0, 0, 0, 0, 0xc3],
    );
    let s_wrap_b = b_main.add_section(
        ".text.wrap_b",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        0,
        vec![0xe8, 0, 0, 0, 0, 0xc3],
    );
    let s_wrap_c = b_main.add_section(
        ".text.wrap_c",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        0,
        vec![0xe8, 0, 0, 0, 0, 0xc3],
    );

    // Local section symbol FIRST (`STB_LOCAL`)
    let sym_sec_str1 = b_main.add_symbol("", STB_LOCAL, STT_SECTION, s_str1, 0, 0);

    // Globals
    let _sym_start = b_main.add_symbol("_start", STB_GLOBAL, STT_FUNC, s_start, 0, 23);
    let sym_leaf_a = b_main.add_symbol("leaf_a", STB_GLOBAL, STT_FUNC, s_leaf_a, 0, 6);
    let sym_leaf_b = b_main.add_symbol("leaf_b", STB_GLOBAL, STT_FUNC, s_leaf_b, 0, 6);
    let sym_leaf_other = b_main.add_symbol("leaf_other", STB_GLOBAL, STT_FUNC, s_leaf_other, 0, 6);
    let sym_wrap_a = b_main.add_symbol("wrap_a", STB_GLOBAL, STT_FUNC, s_wrap_a, 0, 6);
    let sym_wrap_b = b_main.add_symbol("wrap_b", STB_GLOBAL, STT_FUNC, s_wrap_b, 0, 6);
    let sym_wrap_c = b_main.add_symbol("wrap_c", STB_GLOBAL, STT_FUNC, s_wrap_c, 0, 6);
    // Strong `.symtab` `UND` extracts `ghost.o` (subsequently pruned by `--gc-sections`),
    // while weak `.symtab` `UND` MUST NOT extract `weak_ghost.o`!
    let _sym_ghost_und = b_main.add_symbol("ghost_in_archive", STB_GLOBAL, STT_NOTYPE, SHN_UNDEF, 0, 0);
    let _sym_weak_ghost_und =
        b_main.add_symbol("weak_ghost_in_archive", STB_WEAK, STT_NOTYPE, SHN_UNDEF, 0, 0);

    // `r_addend = 6 - 4 = 2` for `"beta_shared\0"` at offset 6 via `STT_SECTION` + `R_X86_64_PC32`!
    b_main.add_rela(s_start, 3, sym_sec_str1, R_X86_64_PC32, 2);
    b_main.add_rela(s_start, 8, sym_wrap_a, R_X86_64_PLT32, -4);
    b_main.add_rela(s_start, 13, sym_wrap_b, R_X86_64_PLT32, -4);
    b_main.add_rela(s_start, 18, sym_wrap_c, R_X86_64_PLT32, -4);

    b_main.add_rela(s_wrap_a, 1, sym_leaf_a, R_X86_64_PLT32, -4);
    b_main.add_rela(s_wrap_b, 1, sym_leaf_b, R_X86_64_PLT32, -4);
    b_main.add_rela(s_wrap_c, 1, sym_leaf_other, R_X86_64_PLT32, -4);

    let main_obj = b_main.finish();

    // Build `ghost.o` inside a symbol-table-less `gpucc --emit-archive` `.a` archive
    let mut b_ghost = Elf64ObjBuilder::new();
    let s_ghost = b_ghost.add_section(
        ".text.ghost",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        0,
        vec![0xc3],
    );
    b_ghost.add_symbol("ghost_in_archive", STB_GLOBAL, STT_FUNC, s_ghost, 0, 1);
    let ghost_obj = b_ghost.finish();

    let mut b_weak_ghost = Elf64ObjBuilder::new();
    let s_weak_ghost = b_weak_ghost.add_section(
        ".text.weak_ghost",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        0,
        vec![0xc3],
    );
    b_weak_ghost.add_symbol(
        "weak_ghost_in_archive",
        STB_GLOBAL,
        STT_FUNC,
        s_weak_ghost,
        0,
        1,
    );
    let weak_ghost_obj = b_weak_ghost.finish();

    let mut ar_bytes = b"!<arch>\n".to_vec();
    for (member_name, obj_bytes) in [("ghost.o/", &ghost_obj), ("weak_ghost.o/", &weak_ghost_obj)] {
        let hdr = format!(
            "{:<16}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
            member_name, "0", "0", "0", "100644", obj_bytes.len()
        );
        ar_bytes.extend_from_slice(hdr.as_bytes());
        ar_bytes.extend_from_slice(obj_bytes);
        if obj_bytes.len() & 1 == 1 {
            ar_bytes.push(b'\n');
        }
    }

    let linked = link_raw_inputs(
        &[
            RawInput {
                name: "main.o".to_string(),
                bytes: main_obj,
            },
            RawInput {
                name: "libghost.a".to_string(),
                bytes: ar_bytes,
            },
        ],
        &LinkerConfig {
            gc_sections: true,
            icf: IcfMode::All,
            ..LinkerConfig::default()
        },
    )
    .unwrap();

    // Verify strong `.symtab` `UND` extracted `ghost.o` (and `--gc-sections` removed its dead
    // section!), while weak `UND` `weak_ghost_in_archive` did NOT extract `weak_ghost.o`!
    assert_eq!(linked.stats.extracted_archive_members, 1);
    assert_eq!(linked.stats.gc_dead_sections_removed, 1);
    // Both `leaf_b -> leaf_a` AND 2nd-hop `wrap_b -> wrap_a` folded (2 sections folded)!
    assert_eq!(linked.stats.icf_folded_sections, 2);

    // Inspect `.symtab` & `.rodata.str` in emitted ELF
    let out = &linked.bytes;
    let shoff = read_u64_le(out, 40).unwrap() as usize;
    let shnum = read_u16_le(out, 60).unwrap() as usize;
    let shstrndx = read_u16_le(out, 62).unwrap() as usize;
    let shstr_off = read_u64_le(out, shoff + shstrndx * ELF64_SHDR_SIZE + 24).unwrap() as usize;
    let shstr_sz = read_u64_le(out, shoff + shstrndx * ELF64_SHDR_SIZE + 32).unwrap() as usize;
    let shstrtab = &out[shstr_off..shstr_off + shstr_sz];

    let mut syms: HashMap<String, u64> = HashMap::new();
    let mut secs: HashMap<String, (u64, usize, usize)> = HashMap::new();
    for i in 1..shnum {
        let off = shoff + i * ELF64_SHDR_SIZE;
        let nm = read_cstr(shstrtab, read_u32_le(out, off).unwrap() as usize)
            .unwrap()
            .to_string();
        let sh_type = read_u32_le(out, off + 4).unwrap();
        let sh_addr = read_u64_le(out, off + 16).unwrap();
        let sh_offset = read_u64_le(out, off + 24).unwrap() as usize;
        let sh_size = read_u64_le(out, off + 32).unwrap() as usize;
        if sh_type == SHT_SYMTAB {
            let str_idx = read_u32_le(out, off + 40).unwrap() as usize;
            let str_off =
                read_u64_le(out, shoff + str_idx * ELF64_SHDR_SIZE + 24).unwrap() as usize;
            let str_sz =
                read_u64_le(out, shoff + str_idx * ELF64_SHDR_SIZE + 32).unwrap() as usize;
            let strtab = &out[str_off..str_off + str_sz];
            for s in 1..(sh_size / ELF64_SYM_SIZE) {
                let so = sh_offset + s * ELF64_SYM_SIZE;
                let st_name = read_u32_le(out, so).unwrap() as usize;
                let st_val = read_u64_le(out, so + 8).unwrap();
                syms.insert(read_cstr(strtab, st_name).unwrap().to_string(), st_val);
            }
        } else {
            secs.insert(nm, (sh_addr, sh_offset, sh_size));
        }
    }

    assert_eq!(syms["leaf_a"], syms["leaf_b"]);
    assert_eq!(syms["wrap_a"], syms["wrap_b"]);
    assert_ne!(syms["wrap_a"], syms["wrap_c"]);
    assert!(!syms.contains_key("ghost_in_archive"));

    // Verify `.rodata.str` contains ONLY the referenced string `"beta_shared\0"` (unreferenced `"alpha\0"` pruned!)
    // and that `lea disp32(%rip)` in `_start` resolves to the exact VMA of `"beta_shared\0"`!
    let &(str_vma, str_off, str_sz) = secs.get(".rodata.str").unwrap();
    assert_eq!(&out[str_off..str_off + str_sz], b"beta_shared\0");

    let &(text_vma, text_off, _) = secs.get(".text").unwrap();
    let start_vma = syms["_start"];
    let start_file_off = text_off + ((start_vma - text_vma) as usize);
    let lea_disp = read_u32_le(out, start_file_off + 3).unwrap() as i32;
    assert_eq!((start_vma as i64) + 7 + (lea_disp as i64), str_vma as i64);
}
