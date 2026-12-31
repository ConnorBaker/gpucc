//! Red-Team Audit Regression Suite covering all 9 defects:
//! - `[CRITICAL-1]` Depth-70 ICF call-chain convergence + 8-hop lookahead (never fold unconverged!)
//! - `[CRITICAL-2]` `SHF_MERGE | SHF_STRINGS` whole-record NUL partitioning, sub-alignment & 4 KiB page safety
//! - `[CRITICAL-3]` x86-64 immediate-operand RIP-relative `R_X86_64_PC32` (`81 3d disp32 imm32`, `80 3d`, `66 81 3d`)
//! - `[CRITICAL-4]` AArch64 GOT relocations (`G(GDAT(S + A))`) with distinct non-zero addends (`.data + 0` vs `.data + 8`)
//! - `[HIGH-1]` `--icf=safe` vs `--icf=all` (`IcfMode::{None, Safe, All}`) preserving `&kDistinctA != &kDistinctB` and `&fn_a != &fn_b`
//! - `[MEDIUM-1]` First-chunk alignment promotion (`sh_addr % sh_addralign == 0` on coalesced output sections)
//! - `[MEDIUM-2]` `SHT_NOTE` preservation, `SHF_TLS` explicit `LinkError`, and non-`SHF_ALLOC` `.debug_*` relocation filtering
//! - `[MEDIUM-3]` `.eh_frame` retention under `--gc-sections` when object has live executable code

mod common;

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use gpucc_ld::elf::*;
use gpucc_ld::{link_files, link_raw_inputs, IcfMode, LinkError, LinkerConfig, RawInput};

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
        let idx = (self.symbols.len() + 1) as u32;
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

#[derive(Debug, Clone)]
struct OutSecInfo {
    sh_type: u32,
    vma: u64,
    file_off: usize,
    size: usize,
    align: u64,
}

fn parse_out_elf(out: &[u8]) -> (HashMap<String, OutSecInfo>, HashMap<String, u64>) {
    let shoff = read_u64_le(out, 40).unwrap() as usize;
    let shnum = read_u16_le(out, 60).unwrap() as usize;
    let shstrndx = read_u16_le(out, 62).unwrap() as usize;
    let shstr_off = read_u64_le(out, shoff + shstrndx * ELF64_SHDR_SIZE + 24).unwrap() as usize;
    let shstr_sz = read_u64_le(out, shoff + shstrndx * ELF64_SHDR_SIZE + 32).unwrap() as usize;
    let shstrtab = &out[shstr_off..shstr_off + shstr_sz];

    let mut secs = HashMap::new();
    let mut syms = HashMap::new();

    for i in 1..shnum {
        let off = shoff + i * ELF64_SHDR_SIZE;
        let nm = read_cstr(shstrtab, read_u32_le(out, off).unwrap() as usize)
            .unwrap()
            .to_string();
        let sh_type = read_u32_le(out, off + 4).unwrap();
        let vma = read_u64_le(out, off + 16).unwrap();
        let file_off = read_u64_le(out, off + 24).unwrap() as usize;
        let size = read_u64_le(out, off + 32).unwrap() as usize;
        let align = read_u64_le(out, off + 48).unwrap();

        if sh_type == SHT_SYMTAB {
            let str_idx = read_u32_le(out, off + 40).unwrap() as usize;
            let str_off =
                read_u64_le(out, shoff + str_idx * ELF64_SHDR_SIZE + 24).unwrap() as usize;
            let str_sz =
                read_u64_le(out, shoff + str_idx * ELF64_SHDR_SIZE + 32).unwrap() as usize;
            let strtab = &out[str_off..str_off + str_sz];
            for s in 1..(size / ELF64_SYM_SIZE) {
                let so = file_off + s * ELF64_SYM_SIZE;
                let st_name = read_u32_le(out, so).unwrap() as usize;
                let st_val = read_u64_le(out, so + 8).unwrap();
                syms.insert(read_cstr(strtab, st_name).unwrap().to_string(), st_val);
            }
        } else {
            secs.insert(
                nm,
                OutSecInfo {
                    sh_type,
                    vma,
                    file_off,
                    size,
                    align,
                },
            );
        }
    }
    (secs, syms)
}

fn test_dir(sub: &str) -> PathBuf {
    let dir = PathBuf::from("/tmp/gpucc-ld-test").join(sub);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn compile_c_with_flags(src_path: &Path, obj_path: &Path, extra_flags: &[&str]) {
    let mut cmd = Command::new("gcc");
    cmd.args([
        "-c",
        "-ffreestanding",
        "-nostdlib",
        "-fno-pie",
        "-fno-stack-protector",
        "-ffunction-sections",
        "-fdata-sections",
    ])
    .args(extra_flags)
    .arg(src_path)
    .arg("-o")
    .arg(obj_path);
    let status = cmd.status().expect("invoke /usr/bin/gcc");
    assert!(status.success(), "gcc failed on {}", src_path.display());
}

// ============================================================
// [CRITICAL-3] x86-64 Immediate-Operand RIP-Relative `SHF_STRINGS` Regression Test
// ============================================================
#[test]
fn test_redteam_critical3_x86_64_immediate_rip_relative_shf_strings() {
    let mut b = ObjBuilder::new(EM_X86_64);

    // `.rodata.str1.1`:
    //   [0..4]  "AAA\0"   (UNREFERENCED!)
    //   [4..9]  "WXYZ\0"  (referenced at +4 by `cmpl $0x5a595857, .rodata.str1.1+4(%rip)`
    //                      and at +5 by `cmpw $0x5958, .rodata.str1.1+5(%rip)`)
    //   [9..11] "Q\0"     (referenced at +9 by `cmpb $0x51, .rodata.str1.1+9(%rip)`)
    let s_str = b.add_section(
        ".rodata.str1.1",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_MERGE | SHF_STRINGS,
        1,
        1,
        b"AAA\0WXYZ\0Q\0".to_vec(),
    );

    // `_start`:
    // Insn 1 [0..10]:  `81 3d [disp32 @ 2] 57 58 59 5a` -> `cmpl $0x5a595857, str+4(%rip)`
    //                  next_RIP = P + 8 => GAS emits `r_addend = 4 - 8 = -4`!
    // Insn 2 [10..17]: `80 3d [disp32 @ 12] 51`         -> `cmpb $0x51, str+9(%rip)`
    //                  next_RIP = P + 5 => GAS emits `r_addend = 9 - 5 = +4`!
    // Insn 3 [17..26]: `66 81 3d [disp32 @ 20] 58 59`   -> `cmpw $0x5958, str+5(%rip)`
    //                  next_RIP = P + 6 => GAS emits `r_addend = 5 - 6 = -1`!
    // Insn 4 [26]:     `c3` (`ret`)
    let mut code = Vec::new();
    code.extend_from_slice(&[0x81, 0x3d, 0, 0, 0, 0, 0x57, 0x58, 0x59, 0x5a]);
    code.extend_from_slice(&[0x80, 0x3d, 0, 0, 0, 0, 0x51]);
    code.extend_from_slice(&[0x66, 0x81, 0x3d, 0, 0, 0, 0, 0x58, 0x59]);
    code.push(0xc3);

    let s_text = b.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        0,
        code,
    );

    let sym_str_sec = b.add_symbol("", STB_LOCAL, STT_SECTION, s_str, 0, 0);
    let _sym_start = b.add_symbol("_start", STB_GLOBAL, STT_FUNC, s_text, 0, 27);

    b.add_rela(s_text, 2, sym_str_sec, R_X86_64_PC32, -4);
    b.add_rela(s_text, 12, sym_str_sec, R_X86_64_PC32, 4);
    b.add_rela(s_text, 20, sym_str_sec, R_X86_64_PC32, -1);

    let linked = link_raw_inputs(
        &[RawInput {
            name: "imm_rip.o".to_string(),
            bytes: b.finish(),
        }],
        &LinkerConfig {
            gc_sections: true,
            ..LinkerConfig::default()
        },
    )
    .unwrap();

    let out = &linked.bytes;
    let (secs, syms) = parse_out_elf(out);
    let str_sec = &secs[".rodata.str"];
    let pool_bytes = &out[str_sec.file_off..str_sec.file_off + str_sec.size];
    // `"AAA\0"` MUST be pruned; `"WXYZ\0"` and `"Q\0"` MUST be present!
    assert_eq!(pool_bytes, b"WXYZ\0Q\0");

    let text_sec = &secs[".text"];
    let start_vma = syms["_start"];
    let start_off = text_sec.file_off + (start_vma - text_sec.vma) as usize;

    let wxyz_vma = str_sec.vma; // "WXYZ\0" at pool offset 0
    let q_vma = str_sec.vma + 5; // "Q\0" at pool offset 5

    // Verify Insn 1 (`81 3d disp32 imm32`, ends at `start_vma + 10`):
    let disp1 = read_u32_le(out, start_off + 2).unwrap() as i32;
    assert_eq!(
        (start_vma as i64) + 10 + (disp1 as i64),
        wxyz_vma as i64,
        "cmpl $imm32, str+4(%rip) displacement corrupted!"
    );

    // Verify Insn 2 (`80 3d disp32 imm8`, ends at `start_vma + 17`):
    let disp2 = read_u32_le(out, start_off + 12).unwrap() as i32;
    assert_eq!(
        (start_vma as i64) + 17 + (disp2 as i64),
        q_vma as i64,
        "cmpb $imm8, str+9(%rip) displacement corrupted!"
    );

    // Verify Insn 3 (`66 81 3d disp32 imm16`, ends at `start_vma + 26`, targets `'X'` at `wxyz_vma + 1`!):
    let disp3 = read_u32_le(out, start_off + 20).unwrap() as i32;
    assert_eq!(
        (start_vma as i64) + 26 + (disp3 as i64),
        (wxyz_vma + 1) as i64,
        "cmpw $imm16, str+5(%rip) interior offset displacement corrupted!"
    );
}

// ============================================================
// [MEDIUM-R2-1] Clang `-fPIC` `.rodata` Relative Lookup Table (`.long (.rodata.str1.1 + 4) - .`)
// ============================================================
#[test]
fn test_redteam_r2_medium1_clang_fpic_rodata_pc32_lookup_table() {
    let mut b = ObjBuilder::new(EM_X86_64);

    // `.rodata.str1.1`:
    //   [0..4]  "AAA\0"  (unreferenced!)
    //   [4..6]  "B\0"    (2-byte record referenced by `.long (.rodata.str1.1 + 4) - .` in `.rodata`!)
    //   [6..10] "CCC\0"  (unreferenced — previously subtracting `pc_bias = -4` landed at `4 - (-4) = 8` inside `"CCC\0"`, dropping `"B\0"`!)
    let s_str = b.add_section(
        ".rodata.str1.1",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_MERGE | SHF_STRINGS,
        1,
        1,
        b"AAA\0B\0CCC\0".to_vec(),
    );

    // Non-executable `.rodata` relative lookup table (`sh_flags = SHF_ALLOC`, NO `SHF_EXECINSTR`!),
    // even placing bytes `0x81, 0x3d` before offset 4 to ensure opcode decoder is NOT invoked on data!
    let s_ro = b.add_section(
        ".rodata.rel.lookup",
        SHT_PROGBITS,
        SHF_ALLOC,
        4,
        0,
        vec![0, 0, 0x81, 0x3d, 0, 0, 0, 0],
    );

    // `_start` references `lookup_tbl` so `.rodata.rel.lookup` is live under `--gc-sections`
    let s_text = b.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        0,
        vec![0x48, 0x8d, 0x05, 0, 0, 0, 0, 0xc3], // lea lookup_tbl(%rip), %rax; ret
    );

    let sym_str_sec = b.add_symbol("", STB_LOCAL, STT_SECTION, s_str, 0, 0);
    let sym_tbl = b.add_symbol("lookup_tbl", STB_GLOBAL, STT_OBJECT, s_ro, 4, 4);
    let _sym_start = b.add_symbol("_start", STB_GLOBAL, STT_FUNC, s_text, 0, 8);

    // `.long (.rodata.str1.1 + 4) - .` at offset 4 of `.rodata.rel.lookup` (`r_addend = +4`, `pc_bias = 0`!)
    b.add_rela(s_ro, 4, sym_str_sec, R_X86_64_PC32, 4);
    b.add_rela(s_text, 3, sym_tbl, R_X86_64_PC32, -4);

    let linked = link_raw_inputs(
        &[RawInput {
            name: "fpic_rodata_tbl.o".to_string(),
            bytes: b.finish(),
        }],
        &LinkerConfig {
            gc_sections: true,
            ..LinkerConfig::default()
        },
    )
    .unwrap();

    let out = &linked.bytes;
    let (secs, syms) = parse_out_elf(out);

    // 1. `.rodata.str` MUST contain ONLY `"B\0"` (`"AAA\0"` and `"CCC\0"` pruned, `"B\0"` NOT dropped!)
    let str_sec = &secs[".rodata.str"];
    assert_eq!(
        &out[str_sec.file_off..str_sec.file_off + str_sec.size],
        b"B\0"
    );

    // 2. `.long` at `lookup_tbl` (`P = syms["lookup_tbl"]`) must equal `VMA("B\0") - P` (`pc_bias = 0`, NOT `-4` or `-8`!)
    let ro_sec = &secs[".rodata"];
    let tbl_vma = syms["lookup_tbl"];
    let tbl_file_off = ro_sec.file_off + (tbl_vma - ro_sec.vma) as usize;
    let rel32 = read_u32_le(out, tbl_file_off).unwrap() as i32;
    assert_eq!(
        (tbl_vma as i64) + (rel32 as i64),
        str_sec.vma as i64,
        "MEDIUM-R2-1: .rodata relative lookup table entry must satisfy P + rel32 == VMA(\"B\\0\")!"
    );
}

// ============================================================
// [MEDIUM-1 & MEDIUM-2] Coalesced Alignment, `SHT_NOTE`, `.debug_*` & `SHF_TLS`
// ============================================================
#[test]
fn test_redteam_medium1_medium2_align_note_debug_and_tls() {
    let mut b1 = ObjBuilder::new(EM_X86_64);
    let s_t1 = b1.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        0,
        vec![0xc3],
    );
    // Chunk 0 of `.data`: size 4, align 4 (placed BEFORE TU 2's 64-byte-aligned `.data`!)
    let _s_d1 = b1.add_section(
        ".data",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE,
        4,
        0,
        vec![1, 2, 3, 4],
    );
    // `SHT_NOTE` section `.note.gnu.property` (as emitted by `gpucc` and GCC!)
    let note_bytes = vec![
        4, 0, 0, 0, 0x10, 0, 0, 0, 5, 0, 0, 0, b'G', b'N', b'U', 0, 2, 0, 0, 0xc0, 4, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0,
    ];
    let _s_note = b1.add_section(
        ".note.gnu.property",
        SHT_NOTE,
        SHF_ALLOC,
        8,
        0,
        note_bytes.clone(),
    );
    // Non-`SHF_ALLOC` `.debug_info` section referencing an undefined symbol `ghost_debug_sym`!
    let s_dbg = b1.add_section(".debug_info", SHT_PROGBITS, 0, 1, 0, vec![0; 8]);
    let _sym_start = b1.add_symbol("_start", STB_GLOBAL, STT_FUNC, s_t1, 0, 1);
    let sym_dbg_und = b1.add_symbol("ghost_debug_sym", STB_GLOBAL, STT_NOTYPE, SHN_UNDEF, 0, 0);
    b1.add_rela(s_dbg, 0, sym_dbg_und, R_X86_64_64, 0);

    // TU 2: Chunk 1 of `.data` with 64-byte alignment!
    let mut b2 = ObjBuilder::new(EM_X86_64);
    let _s_d2 = b2.add_section(
        ".data",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE,
        64,
        0,
        vec![0xaa; 64],
    );

    let linked = link_raw_inputs(
        &[
            RawInput {
                name: "tu1.o".to_string(),
                bytes: b1.finish(),
            },
            RawInput {
                name: "tu2.o".to_string(),
                bytes: b2.finish(),
            },
        ],
        &LinkerConfig::default(),
    )
    .expect("link with non-alloc debug reloc + SHT_NOTE + mixed-align .data");

    let (secs, _) = parse_out_elf(&linked.bytes);

    // [MEDIUM-1] Output `.data` MUST have `sh_addralign == 64` AND `sh_addr % 64 == 0`!
    let data_sec = &secs[".data"];
    assert_eq!(data_sec.align, 64);
    assert_eq!(
        data_sec.vma % 64,
        0,
        "OutputSection .data VMA {:#x} violated 64-byte alignment!",
        data_sec.vma
    );

    // [MEDIUM-2a] `.note.gnu.property` preserved with `sh_type == SHT_NOTE`!
    let note_sec = secs
        .get(".note.gnu.property")
        .expect(".note.gnu.property output section preserved");
    assert_eq!(note_sec.sh_type, SHT_NOTE);
    assert_eq!(
        &linked.bytes[note_sec.file_off..note_sec.file_off + note_sec.size],
        note_bytes.as_slice()
    );

    // [MEDIUM-2c] `SHF_TLS` must return `Err(LinkError::UnsupportedTls)` instead of silent misplacement!
    let mut b_tls = ObjBuilder::new(EM_X86_64);
    let s_t = b_tls.add_section(
        ".text",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_EXECINSTR,
        16,
        0,
        vec![0xc3],
    );
    let _s_tdata = b_tls.add_section(
        ".tdata",
        SHT_PROGBITS,
        SHF_ALLOC | SHF_WRITE | SHF_TLS,
        8,
        0,
        vec![1, 2, 3, 4],
    );
    b_tls.add_symbol("_start", STB_GLOBAL, STT_FUNC, s_t, 0, 1);

    let tls_err = link_raw_inputs(
        &[RawInput {
            name: "tls.o".to_string(),
            bytes: b_tls.finish(),
        }],
        &LinkerConfig {
            gc_sections: true,
            ..LinkerConfig::default()
        },
    )
    .unwrap_err();
    assert!(
        matches!(tls_err, LinkError::UnsupportedTls { .. }),
        "expected UnsupportedTls error, got {tls_err}"
    );
}

// ============================================================
// Live ARM64 Hardware Regression Tests ([CRITICAL-1, 2, 4], [HIGH-1], [MEDIUM-3])
// ============================================================
#[cfg(target_arch = "aarch64")]
mod arm64_live_redteam {
    use super::*;

    /// `[CRITICAL-1]` Depth-70 call chain (`f_0..f_70 -> 10`, `h_0..h_70 -> 99`, and true twin `k_0..k_70 -> 10`):
    /// Verifies `h_0` is NEVER falsely folded into `f_0` (live execution returns `10 + 99 = 109`),
    /// while true depth-70 twin `k_0` IS folded into `f_0` via 8-hop lookahead + full convergence!
    #[test]
    fn test_redteam_critical1_depth_70_icf_call_chain_live_arm64() {
        if !crate::common::require_host_tools("test_redteam_critical1_depth_70_icf_call_chain_live_arm64", &["gcc"]) {
            return;
        }
        let dir = test_dir("redteam_crit1_depth70");
        let mut src = String::new();
        writeln!(src, "__attribute__((noinline)) int f_70(int x) {{ return x + 10; }}").unwrap();
        writeln!(src, "__attribute__((noinline)) int h_70(int x) {{ return x + 99; }}").unwrap();
        writeln!(src, "__attribute__((noinline)) int k_70(int x) {{ return x + 10; }}").unwrap();

        for i in (0..70).rev() {
            let next = i + 1;
            writeln!(
                src,
                "__attribute__((noinline)) int f_{i}(int x) {{ int r = f_{next}(x); __asm__ volatile(\"\" : \"+r\"(r)); return r + 1; }}"
            )
            .unwrap();
            writeln!(
                src,
                "__attribute__((noinline)) int h_{i}(int x) {{ int r = h_{next}(x); __asm__ volatile(\"\" : \"+r\"(r)); return r + 1; }}"
            )
            .unwrap();
            writeln!(
                src,
                "__attribute__((noinline)) int k_{i}(int x) {{ int r = k_{next}(x); __asm__ volatile(\"\" : \"+r\"(r)); return r + 1; }}"
            )
            .unwrap();
        }

        writeln!(
            src,
            r#"
__attribute__((noreturn)) void _start(void) {{
    // f_0(0) = 10 + 70 = 80
    // h_0(0) = 99 + 70 = 169
    // k_0(0) = 10 + 70 = 80
    // Exit code: (h_0(0) - f_0(0)) + (k_0(0) - 70) = 89 + 10 = 99!
    // (Before fix, h_0 was falsely folded into f_0, yielding 0 + 10 = 10!)
    int code = (h_0(0) - f_0(0)) + (k_0(0) - 70);
    register long x0 __asm__("x0") = code;
    register long x8 __asm__("x8") = 93;
    __asm__ volatile("svc #0" : : "r"(x0), "r"(x8) : "memory");
    __builtin_unreachable();
}}
"#
        )
        .unwrap();

        let c_path = dir.join("chain70.c");
        let o_path = dir.join("chain70.o");
        let bin_path = dir.join("chain70_bin");
        fs::write(&c_path, &src).unwrap();
        compile_c_with_flags(&c_path, &o_path, &["-O1"]);

        let stats = link_files(
            &[&o_path],
            &bin_path,
            &LinkerConfig {
                gc_sections: true,
                icf: IcfMode::All,
                ..LinkerConfig::default()
            },
        )
        .unwrap();

        // With 8-hop lookahead, depth-70 converges in ~11 Merkle rounds!
        assert!(
            stats.icf_merkle_rounds <= 20,
            "expected fast convergence via 8-hop lookahead, took {} rounds",
            stats.icf_merkle_rounds
        );

        let (_, syms) = parse_out_elf(&fs::read(&bin_path).unwrap());
        assert_ne!(
            syms["f_0"], syms["h_0"],
            "CRITICAL-1: h_0 must NEVER false-fold into f_0!"
        );
        assert_eq!(
            syms["f_0"], syms["k_0"],
            "true depth-70 twin k_0 must fold into f_0"
        );

        // Also check `[MEDIUM-3]`: `.eh_frame` retained under `--gc-sections`!
        let (secs, _) = parse_out_elf(&fs::read(&bin_path).unwrap());
        assert!(
            secs.contains_key(".eh_frame"),
            "MEDIUM-3: .eh_frame must be retained when object has live code"
        );

        let status = Command::new(&bin_path).status().unwrap();
        assert_eq!(status.code(), Some(99));
    }

    /// `[CRITICAL-2]` `SHF_MERGE | SHF_STRINGS` interior `STT_SECTION` offsets (`+24`, `+28`, `+31`)
    /// across a 4 KiB page boundary + 4-byte `LDST32_ABS_LO12_NC` sub-alignment on live ARM64!
    #[test]
    fn test_redteam_critical2_shf_merge_interior_offsets_and_4kb_boundary_live_arm64() {
        let dir = test_dir("redteam_crit2_merge_interior");
        let mut b = ObjBuilder::new(EM_AARCH64);

        // Build `.rodata.str1.8` (`sh_addralign = 8`) with:
        // - 511 distinct 8-byte strings (`511 * 8 = 4088 = 0xff8` bytes!) so the next record at
        //   offset `4088` (`0xff8`, 8-byte aligned!) would straddle `0x1000` (4096) if not page-protected!
        // - Plus an earlier 24-byte prefix test: at offset `4088` (`0xff8`), place 16-byte record:
        //   `"0123\x0a\x14\x1eH_END!\0"`
        //   * offset `4088 + 0`: `'0','1','2','3'`
        //   * offset `4088 + 4` (`4092`, `4092 % 8 == 4` -> 4-byte sub-aligned!): 32-bit LE word `0x481e140a`
        //   * offset `4088 + 7` (`4095` / across 4KB if shifted!): `'H'` (`72`)!
        let mut str_sec_data = Vec::with_capacity(4120);
        for idx in 0..511u32 {
            // Unique 7-char string + '\0' = 8 bytes each
            let s = format!("P{idx:06}\0");
            assert_eq!(s.len(), 8);
            str_sec_data.extend_from_slice(s.as_bytes());
        }
        assert_eq!(str_sec_data.len(), 4088); // 0xff8 (right at 4 KiB boundary - 8 bytes!)
        let target_base: i64 = 4088;
        str_sec_data.extend_from_slice(b"0123\x0a\x14\x1eH_TAIL!!\0");

        let s_str = b.add_section(
            ".rodata.str1.8",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_MERGE | SHF_STRINGS,
            8,
            1,
            str_sec_data,
        );

        // Also reference all 511 filler records via a `.rodata` pointer table so all 4088 bytes
        // are genuinely live in the merged string pool right up to `0xff8`!
        let mut ptr_table = vec![0u8; 511 * 8];
        let s_ro = b.add_section(".rodata.ptrs", SHT_PROGBITS, SHF_ALLOC, 8, 0, ptr_table.clone());
        ptr_table.clear();

        // Build `_start` machine code on AArch64:
        //   [0]  adrp x1, .rodata.str1.8 + 4088          (`R_AARCH64_ADR_PREL_PG_HI21`)
        //   [4]  ldrb w2, [x1, :lo12:(.rodata.str1.8 + 4088 + 7)] (`R_AARCH64_LDST8_ABS_LO12_NC` -> `'H'` = 72)
        //   [8]  adrp x3, .rodata.str1.8 + 4088          (`R_AARCH64_ADR_PREL_PG_HI21`)
        //   [12] ldr  w4, [x3, :lo12:(.rodata.str1.8 + 4088 + 4)] (`R_AARCH64_LDST32_ABS_LO12_NC` -> `0x481e140a`, low byte = 10)
        //   [16] and  w4, w4, #0xff                      (w4 = 10)
        //   [20] add  w0, w2, w4                         (w0 = 72 + 10 = 82!)
        //   [24] adrp x5, .rodata.ptrs                   (keep `.rodata.ptrs` live under `--gc-sections`!)
        //   [28] mov  x8, #93                            (SYS_exit)
        //   [32] svc  #0
        let insns: [u32; 9] = [
            0x9000_0001, // adrp x1, #0
            0x3940_0022, // ldrb w2, [x1, #0]
            0x9000_0003, // adrp x3, #0
            0xb940_0064, // ldr  w4, [x3, #0]
            0x1200_1c84, // and  w4, w4, #0xff
            0x0b04_0040, // add  w0, w2, w4
            0x9000_0005, // adrp x5, #0
            0xd280_0ba8, // mov  x8, #93
            0xd400_0001, // svc  #0
        ];
        let mut text_bytes = Vec::with_capacity(insns.len() * 4);
        for w in insns {
            text_bytes.extend_from_slice(&w.to_le_bytes());
        }
        let s_text = b.add_section(
            ".text",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            16,
            0,
            text_bytes,
        );

        let sym_str_sec = b.add_symbol("", STB_LOCAL, STT_SECTION, s_str, 0, 0);
        let sym_ro_sec = b.add_symbol("", STB_LOCAL, STT_SECTION, s_ro, 0, 0);
        let _sym_start = b.add_symbol("_start", STB_GLOBAL, STT_FUNC, s_text, 0, 36);

        for idx in 0..511u64 {
            b.add_rela(
                s_ro,
                idx * 8,
                sym_str_sec,
                R_AARCH64_ABS64,
                (idx * 8) as i64,
            );
        }
        b.add_rela(s_text, 0, sym_str_sec, R_AARCH64_ADR_PREL_PG_HI21, target_base);
        b.add_rela(
            s_text,
            4,
            sym_str_sec,
            R_AARCH64_LDST8_ABS_LO12_NC,
            target_base + 7,
        );
        b.add_rela(s_text, 8, sym_str_sec, R_AARCH64_ADR_PREL_PG_HI21, target_base);
        b.add_rela(
            s_text,
            12,
            sym_str_sec,
            R_AARCH64_LDST32_ABS_LO12_NC,
            target_base + 4,
        );
        b.add_rela(s_text, 24, sym_ro_sec, R_AARCH64_ADR_PREL_PG_HI21, 0);

        let obj_path = dir.join("interior_str.o");
        let bin_path = dir.join("interior_str_bin");
        fs::write(&obj_path, b.finish()).unwrap();

        link_files(
            &[&obj_path],
            &bin_path,
            &LinkerConfig {
                gc_sections: true,
                ..LinkerConfig::default()
            },
        )
        .unwrap();

        let status = Command::new(&bin_path).status().unwrap();
        assert_eq!(
            status.code(),
            Some(82),
            "CRITICAL-2: expected 'H'(72) + 10 = 82 from cross-page-protected interior SHF_STRINGS record!"
        );
    }

    /// `[CRITICAL-4]` Live ARM64 GOT execution test with `.data + 0` (`17`) and `.data + 8` (`31`)
    /// via `R_AARCH64_ADR_GOT_PAGE` + `R_AARCH64_LD64_GOT_LO12_NC` followed immediately by `.bss`!
    #[test]
    fn test_redteam_critical4_aarch64_got_nonzero_addends_live_arm64() {
        let dir = test_dir("redteam_crit4_got_addend");
        let mut b = ObjBuilder::new(EM_AARCH64);

        // `.data`: two 64-bit values: `[0] = 17`, `[8] = 31`
        let mut data_bytes = Vec::new();
        data_bytes.extend_from_slice(&17u64.to_le_bytes());
        data_bytes.extend_from_slice(&31u64.to_le_bytes());
        let s_data = b.add_section(
            ".data",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_WRITE,
            8,
            0,
            data_bytes,
        );
        // Zeroed `.bss` right after `.got` (caused `SIGSEGV` exit 139 before fix!)
        let s_bss = b.add_section(".bss", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 8, 0, vec![0; 64]);

        // `_start`:
        //   [0]  adrp x1, :got:(.data + 0)
        //   [4]  ldr  x1, [x1, :got_lo12:(.data + 0)]   -> x1 = &.data[0]
        //   [8]  ldr  x2, [x1]                          -> x2 = 17
        //   [12] adrp x3, :got:(.data + 8)
        //   [16] ldr  x3, [x3, :got_lo12:(.data + 8)]   -> x3 = &.data[8] (MUST NOT read zeroed .bss!)
        //   [20] ldr  x4, [x3]                          -> x4 = 31 (would SIGSEGV if x3 == 0!)
        //   [24] add  x0, x2, x4                        -> x0 = 48
        //   [28] adrp x5, .bss                          -> keep .bss live!
        //   [32] mov  x8, #93
        //   [36] svc  #0
        let insns: [u32; 10] = [
            0x9000_0001, // adrp x1, #0
            0xf940_0021, // ldr  x1, [x1, #0]
            0xf940_0022, // ldr  x2, [x1]
            0x9000_0003, // adrp x3, #0
            0xf940_0063, // ldr  x3, [x3, #0]
            0xf940_0064, // ldr  x4, [x3]
            0x8b04_0040, // add  x0, x2, x4
            0x9000_0005, // adrp x5, #0
            0xd280_0ba8, // mov  x8, #93
            0xd400_0001, // svc  #0
        ];
        let mut text_bytes = Vec::with_capacity(insns.len() * 4);
        for w in insns {
            text_bytes.extend_from_slice(&w.to_le_bytes());
        }
        let s_text = b.add_section(
            ".text",
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            16,
            0,
            text_bytes,
        );

        let sym_data_sec = b.add_symbol("", STB_LOCAL, STT_SECTION, s_data, 0, 0);
        let sym_bss_sec = b.add_symbol("", STB_LOCAL, STT_SECTION, s_bss, 0, 0);
        let _sym_start = b.add_symbol("_start", STB_GLOBAL, STT_FUNC, s_text, 0, 40);

        b.add_rela(s_text, 0, sym_data_sec, R_AARCH64_ADR_GOT_PAGE, 0);
        b.add_rela(s_text, 4, sym_data_sec, R_AARCH64_LD64_GOT_LO12_NC, 0);
        b.add_rela(s_text, 12, sym_data_sec, R_AARCH64_ADR_GOT_PAGE, 8);
        b.add_rela(s_text, 16, sym_data_sec, R_AARCH64_LD64_GOT_LO12_NC, 8);
        b.add_rela(s_text, 28, sym_bss_sec, R_AARCH64_ADR_PREL_PG_HI21, 0);

        let obj_path = dir.join("got_addend.o");
        let bin_path = dir.join("got_addend_bin");
        fs::write(&obj_path, b.finish()).unwrap();

        let stats = link_files(
            &[&obj_path],
            &bin_path,
            &LinkerConfig {
                gc_sections: true,
                ..LinkerConfig::default()
            },
        )
        .unwrap();
        assert_eq!(
            stats.got_entries, 2,
            "CRITICAL-4: .data+0 and .data+8 must allocate 2 distinct GOT slots!"
        );

        let status = Command::new(&bin_path).status().unwrap();
        assert_eq!(
            status.code(),
            Some(48),
            "CRITICAL-4: expected exit code 17 + 31 = 48 (zero SIGSEGV!)"
        );
    }

    /// `[HIGH-1]` `--icf=safe` vs `--icf=all` on live ARM64:
    /// `--icf=safe` preserves `&kDistinctA != &kDistinctB` and `&addr_fn_a != &addr_fn_b` while
    /// still folding direct-call-only `call_only_a` and `call_only_b`; `--icf=all` folds all three!
    #[test]
    fn test_redteam_high1_icf_safe_vs_icf_all_live_arm64() {
        if !crate::common::require_host_tools("test_redteam_high1_icf_safe_vs_icf_all_live_arm64", &["gcc"]) {
            return;
        }
        let dir = test_dir("redteam_high1_icf_modes");
        let c_src = dir.join("icf_modes.c");
        fs::write(
            &c_src,
            r#"
const int kDistinctA = 55;
const int kDistinctB = 55;

__attribute__((noinline)) int addr_fn_a(int x) { return (x * 3) + 1; }
__attribute__((noinline)) int addr_fn_b(int x) { return (x * 3) + 1; }

__attribute__((noinline)) int call_only_a(int x) { return (x * 5) + 2; }
__attribute__((noinline)) int call_only_b(int x) { return (x * 5) + 2; }

int (*volatile g_fn_ptr_a)(int) = addr_fn_a;
int (*volatile g_fn_ptr_b)(int) = addr_fn_b;
const int* volatile g_ro_ptr_a = &kDistinctA;
const int* volatile g_ro_ptr_b = &kDistinctB;

__attribute__((noreturn)) void _start(void) {
    int distinct_ro = (g_ro_ptr_a != g_ro_ptr_b) ? 10 : 0;
    int distinct_fn = (g_fn_ptr_a != g_fn_ptr_b) ? 20 : 0;
    int val = (call_only_a(1) + call_only_b(1)); // 7 + 7 = 14
    int code = distinct_ro + distinct_fn + val;
    register long x0 __asm__("x0") = code;
    register long x8 __asm__("x8") = 93;
    __asm__ volatile("svc #0" : : "r"(x0), "r"(x8) : "memory");
    __builtin_unreachable();
}
"#,
        )
        .unwrap();

        let o_path = dir.join("icf_modes.o");
        compile_c_with_flags(&c_src, &o_path, &["-O2"]);

        let cli_bin = env!("CARGO_BIN_EXE_gpucc-ld");

        // 1. Link with `--icf=safe`:
        let bin_safe = dir.join("bin_safe");
        let out_safe = Command::new(cli_bin)
            .args([
                o_path.to_str().unwrap(),
                "-o",
                bin_safe.to_str().unwrap(),
                "--gc-sections",
                "--icf=safe",
            ])
            .output()
            .unwrap();
        assert!(out_safe.status.success());

        let (_, syms_safe) = parse_out_elf(&fs::read(&bin_safe).unwrap());
        assert_ne!(syms_safe["kDistinctA"], syms_safe["kDistinctB"]);
        assert_ne!(syms_safe["addr_fn_a"], syms_safe["addr_fn_b"]);
        assert_eq!(
            syms_safe["call_only_a"], syms_safe["call_only_b"],
            "--icf=safe must still fold non-address-taken call-only functions!"
        );

        // Execute `bin_safe` on Linux ARM64: `10 + 20 + 14 = 44`!
        let exec_safe = Command::new(&bin_safe).status().unwrap();
        assert_eq!(exec_safe.code(), Some(44));

        // 2. Link with `--icf=all`:
        let bin_all = dir.join("bin_all");
        let out_all = Command::new(cli_bin)
            .args([
                o_path.to_str().unwrap(),
                "-o",
                bin_all.to_str().unwrap(),
                "--gc-sections",
                "--icf=all",
            ])
            .output()
            .unwrap();
        assert!(out_all.status.success());

        let (_, syms_all) = parse_out_elf(&fs::read(&bin_all).unwrap());
        assert_eq!(syms_all["kDistinctA"], syms_all["kDistinctB"]);
        assert_eq!(syms_all["addr_fn_a"], syms_all["addr_fn_b"]);
        assert_eq!(syms_all["call_only_a"], syms_all["call_only_b"]);

        // Execute `bin_all` on Linux ARM64: `0 + 0 + 14 = 14`!
        let exec_all = Command::new(&bin_all).status().unwrap();
        assert_eq!(exec_all.code(), Some(14));
    }
}
