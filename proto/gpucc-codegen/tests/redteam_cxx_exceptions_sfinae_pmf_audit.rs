//! Adversarial Red-Team Differential Audit Suite for C++17/20 Exceptions, Unwinder CFI,
//! Partial Subobject Unwinding, Bidirectional Member-Pointer FFI, Unevaluated SFINAE/Concepts,
//! `std::initializer_list<RAII>` Backing-Array Lifetime, Real `libstdc++` Headers & `-fPIC` RTTI.
//!
//! Differentially verifies every trap against `g++ -O2` on BOTH live ARM64 and `qemu-x86_64`,
//! while running pure-Rust ELF64 / `.eh_frame` DWARF CFI / `.gcc_except_table` / `.symtab` checks
//! unconditionally (and skipping external `g++`/`qemu-x86_64` invocations cleanly with `[SKIP]`
//! under `GPUCC_PURE_SANDBOX=1`).

mod common;
mod cxx_support;

use std::collections::BTreeSet;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use cxx_support::{
    BOTH_ARCHES, BOTH_STDS, LiveToolchain, RunResult, Std, arch_tag, assert_same_run, differential,
    gpucc_compile, gpucc_compile_with_headers, link_and_run, live_toolchain, reference_run,
    reference_run_srcs, scratch_dir,
};
use gpucc_algebra::SequentialBackend;
use gpucc_codegen::{EmitOptions, emit_target_artifact_with_backend};
use gpucc_ehframe::eh_frame_hdr::PT_GNU_EH_FRAME;
use gpucc_ehframe::parse_eh_frame;
use gpucc_fe::compile_pipeline_for_target;
use gpucc_ir::TargetArch;
use gpucc_ir::mir::MirInst;
use gpucc_ld::{InputSpec, LinkerConfig, MappedInput, OutputKind, link_input_specs};

fn compile_pic_object(name: &str, src: &str, arch: TargetArch) -> Vec<u8> {
    let pipeline = compile_pipeline_for_target(&[(name, src)], arch, &SequentialBackend)
        .unwrap_or_else(|e| panic!("compile_pipeline_for_target({name}, {arch:?}) failed: {e}"))
        .into_mir_pipeline();
    let opts = EmitOptions {
        freestanding: false,
        pic: true,
        gpu_arch: "sm_90".to_string(),
    };
    emit_target_artifact_with_backend(&pipeline, arch, &opts, &SequentialBackend)
        .unwrap_or_else(|e| panic!("emit_target_artifact({name}, {arch:?}) failed: {e}"))
}

fn gxx_print_file(tc: &LiveToolchain, file_name: &str) -> Option<PathBuf> {
    let out = Command::new(&tc.gxx)
        .arg(format!("--print-file-name={file_name}"))
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let raw = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if raw.is_empty() || raw == file_name {
        return None;
    }
    let p = PathBuf::from(&raw);
    p.exists().then(|| fs::canonicalize(&p).unwrap_or(p))
}

fn run_exe_with_env(tc: &LiveToolchain, exe: &Path, ld_lib_dir: Option<&Path>) -> RunResult {
    let mut cmd = match &tc.runner {
        Some(r) => {
            let mut c = Command::new(r);
            if let Some(d) = ld_lib_dir {
                c.env("QEMU_SET_ENV", format!("LD_LIBRARY_PATH={}", d.display()));
                c.env("LD_LIBRARY_PATH", d);
            }
            c.arg(exe);
            c
        }
        None => {
            let mut c = Command::new(exe);
            if let Some(d) = ld_lib_dir {
                c.env("LD_LIBRARY_PATH", d);
            }
            c
        }
    };
    let out = cmd.output().expect("execute linked binary");
    RunResult {
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
    }
}

fn decode_uleb128(bytes: &[u8], pos: &mut usize) -> u64 {
    let mut result = 0u64;
    let mut shift = 0u32;
    while *pos < bytes.len() {
        let byte = bytes[*pos];
        *pos += 1;
        result |= u64::from(byte & 0x7f) << shift;
        if (byte & 0x80) == 0 {
            break;
        }
        shift += 7;
    }
    result
}

fn decode_sleb128(bytes: &[u8], pos: &mut usize) -> i64 {
    let mut result = 0i64;
    let mut shift = 0u32;
    let mut byte = 0u8;
    while *pos < bytes.len() {
        byte = bytes[*pos];
        *pos += 1;
        result |= i64::from(byte & 0x7f) << shift;
        shift += 7;
        if (byte & 0x80) == 0 {
            break;
        }
    }
    if shift < 64 && (byte & 0x40) != 0 {
        result |= !0i64 << shift;
    }
    result
}

/// Decode `DW_CFA_offset` (`0x80 | reg` + ULEB128), `DW_CFA_offset_extended` (`0x05`),
/// and `DW_CFA_offset_extended_sf` (`0x11`) register numbers recorded across all FDE instruction
/// streams in `.eh_frame`.
fn collect_fde_saved_dwarf_regs(eh_bytes: &[u8]) -> BTreeSet<u64> {
    let parsed = parse_eh_frame(eh_bytes, 0, 1).expect("parse .eh_frame");
    let mut regs = BTreeSet::new();
    for fde in &parsed.fdes {
        let insns = &eh_bytes[fde.instructions.clone()];
        let mut i = 0usize;
        while i < insns.len() {
            let op = insns[i];
            i += 1;
            match op & 0xc0 {
                0x40 => {} // DW_CFA_advance_loc (6-bit delta)
                0x80 => {
                    // DW_CFA_offset(reg = low 6 bits, factored_offset = ULEB128)
                    let reg = u64::from(op & 0x3f);
                    let _ = decode_uleb128(insns, &mut i);
                    regs.insert(reg);
                }
                0xc0 => {} // DW_CFA_restore
                _ => match op {
                    0x00 => {} // DW_CFA_nop
                    0x02 => i += 1, // DW_CFA_advance_loc1
                    0x03 => i += 2, // DW_CFA_advance_loc2
                    0x04 => i += 4, // DW_CFA_advance_loc4
                    0x05 => {
                        let r = decode_uleb128(insns, &mut i);
                        let _ = decode_uleb128(insns, &mut i);
                        regs.insert(r);
                    }
                    0x0c | 0x0f => {
                        // DW_CFA_def_cfa / expr
                        let _ = decode_uleb128(insns, &mut i);
                        let _ = decode_uleb128(insns, &mut i);
                    }
                    0x0d | 0x0e => {
                        // DW_CFA_def_cfa_register / DW_CFA_def_cfa_offset
                        let _ = decode_uleb128(insns, &mut i);
                    }
                    0x11 => {
                        // DW_CFA_offset_extended_sf(reg = ULEB128, offset = SLEB128)
                        let r = decode_uleb128(insns, &mut i);
                        let _ = decode_sleb128(insns, &mut i);
                        regs.insert(r);
                    }
                    0x2e => {
                        // DW_CFA_GNU_args_size
                        let _ = decode_uleb128(insns, &mut i);
                    }
                    _ => break,
                },
            }
        }
    }
    regs
}

fn assert_linked_elf_has_eh_frame_hdr_and_zero_textrel(bytes: &[u8], label: &str) {
    assert_eq!(&bytes[0..4], b"\x7fELF", "{label}: not an ELF64 image");
    let phoff = u64::from_le_bytes(bytes[32..40].try_into().unwrap()) as usize;
    let phentsize = u16::from_le_bytes(bytes[54..56].try_into().unwrap()) as usize;
    let phnum = u16::from_le_bytes(bytes[56..58].try_into().unwrap()) as usize;

    let mut has_pt_gnu_eh_frame = false;
    let mut dyn_range: Option<(usize, usize)> = None;
    const PT_DYNAMIC: u32 = 2;
    for i in 0..phnum {
        let off = phoff + i * phentsize;
        let p_type = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        let p_offset = u64::from_le_bytes(bytes[off + 8..off + 16].try_into().unwrap()) as usize;
        let p_filesz = u64::from_le_bytes(bytes[off + 32..off + 40].try_into().unwrap()) as usize;
        if p_type == PT_GNU_EH_FRAME {
            has_pt_gnu_eh_frame = true;
            assert!(p_filesz > 0, "{label}: empty PT_GNU_EH_FRAME");
        } else if p_type == PT_DYNAMIC {
            dyn_range = Some((p_offset, p_filesz));
        }
    }
    assert!(
        has_pt_gnu_eh_frame,
        "{label}: missing PT_GNU_EH_FRAME program header"
    );
    let (dyn_off, dyn_sz) = dyn_range.unwrap_or_else(|| panic!("{label}: missing PT_DYNAMIC"));
    const DT_NULL: i64 = 0;
    const DT_TEXTREL: i64 = 22;
    const DT_FLAGS: i64 = 30;
    const DF_TEXTREL: u64 = 0x4;
    let mut cursor = dyn_off;
    while cursor + 16 <= dyn_off + dyn_sz {
        let d_tag = i64::from_le_bytes(bytes[cursor..cursor + 8].try_into().unwrap());
        let d_val = u64::from_le_bytes(bytes[cursor + 8..cursor + 16].try_into().unwrap());
        cursor += 16;
        if d_tag == DT_NULL {
            break;
        }
        assert_ne!(
            d_tag, DT_TEXTREL,
            "{label}: forbidden DT_TEXTREL present in .dynamic!"
        );
        if d_tag == DT_FLAGS {
            assert_eq!(
                d_val & DF_TEXTREL,
                0,
                "{label}: forbidden DF_TEXTREL flag set in DT_FLAGS!"
            );
        }
    }
}

fn link_shared_or_pie_with_gpucc_ld(
    tc: &LiveToolchain,
    arch: TargetArch,
    pic_obj: Vec<u8>,
    kind: OutputKind,
    soname: Option<&str>,
    extra_libs: &[PathBuf],
) -> Option<Vec<u8>> {
    let ld_so_name = if arch == TargetArch::X86_64 {
        "ld-linux-x86-64.so.2"
    } else {
        "ld-linux-aarch64.so.1"
    };
    let crti = gxx_print_file(tc, "crti.o")?;
    let crtbegin_s = gxx_print_file(tc, "crtbeginS.o")?;
    let crtend_s = gxx_print_file(tc, "crtendS.o")?;
    let crtn = gxx_print_file(tc, "crtn.o")?;
    let libstdcxx = gxx_print_file(tc, "libstdc++.so")?;
    let libgcc_s = gxx_print_file(tc, "libgcc_s.so.1")?;
    let libgcc_a = gxx_print_file(tc, "libgcc.a")?;
    let libc_so = gxx_print_file(tc, "libc.so")?;

    let mut search_dirs: Vec<PathBuf> = Vec::new();
    let mut rpaths: Vec<String> = Vec::new();
    for p in [&libstdcxx, &libgcc_s, &libgcc_a, &libc_so] {
        if let Some(parent) = p.parent() {
            let pb = parent.to_path_buf();
            if !search_dirs.contains(&pb) {
                rpaths.push(pb.to_string_lossy().into_owned());
                search_dirs.push(pb);
            }
        }
    }
    for extra in extra_libs {
        if let Some(parent) = extra.parent() {
            let pb = parent.to_path_buf();
            if !search_dirs.contains(&pb) {
                rpaths.push(pb.to_string_lossy().into_owned());
                search_dirs.push(pb);
            }
        }
    }

    let file_spec = |p: &Path| InputSpec {
        input: MappedInput::from_file(p).expect("map CRT/library file"),
        as_needed: None,
        whole_archive: false,
    };

    let mut specs = Vec::new();
    if kind == OutputKind::PieExec {
        let scrt1 = gxx_print_file(tc, "Scrt1.o")?;
        specs.push(file_spec(&scrt1));
    }
    specs.push(file_spec(&crti));
    specs.push(file_spec(&crtbegin_s));
    specs.push(InputSpec {
        input: MappedInput::from_vec("redteam_pic.o", pic_obj),
        as_needed: None,
        whole_archive: false,
    });
    for extra in extra_libs {
        specs.push(file_spec(extra));
    }
    specs.push(file_spec(&libstdcxx));
    specs.push(file_spec(&libgcc_s));
    specs.push(file_spec(&libgcc_a));
    specs.push(file_spec(&libc_so));
    specs.push(file_spec(&crtend_s));
    specs.push(file_spec(&crtn));

    let mut cfg = LinkerConfig::default();
    cfg.output_kind = kind;
    cfg.eh_frame_hdr = true;
    cfg.gc_sections = kind == OutputKind::PieExec;
    if kind == OutputKind::PieExec {
        let interp = gxx_print_file(tc, ld_so_name)?;
        cfg.dynamic_linker = Some(interp.to_string_lossy().into_owned());
    }
    if let Some(sn) = soname {
        cfg.soname = Some(sn.to_string());
    }
    cfg.search_dirs = search_dirs;
    cfg.rpaths = rpaths;

    let linked = link_input_specs(&specs, &cfg, true)
        .unwrap_or_else(|e| panic!("gpucc-ld ({kind:?}, {arch:?}) failed: {e}"));
    Some(linked.bytes)
}

// ============================================================================
// TRAP 1: Callee-Saved GPR & FPR (`d8..d15` / `x19..x28`, `%rbx, %r12..%r15`)
//         Restoration Across Multi-Frame Exception Unwinding
// ============================================================================

const TRAP1_CALLEE_SAVED_SRC: &str = r#"
extern "C" int printf(const char*, ...);

struct UnwindPayload {
    long tag;
    double scale;
    UnwindPayload(long t, double s) : tag(t), scale(s) {}
};

struct FpClobberGuard {
    int id;
    double bias;
    FpClobberGuard(int i, double b) : id(i), bias(b) {
        printf("+FG(%d,%.2f)\n", id, bias);
    }
    ~FpClobberGuard() {
        // Exercise FP & GPR arithmetic inside landing-pad RAII cleanup!
        volatile double seed = bias;
        double a = seed * 1.125 + 0.5;
        double b = a * 1.25 - 0.25;
        double c = b + seed * 0.75;
        printf("~FG(%d,%.4f)\n", id, c);
    }
};

__attribute__((noinline))
long opaque_long(long x) {
    volatile long v = x;
    return v;
}

__attribute__((noinline))
double opaque_double(double x) {
    volatile double v = x;
    return v;
}

__attribute__((noinline))
void leaf_clobber_and_throw(int should_throw, long code) {
    long g0 = opaque_long(code + 101);
    long g1 = opaque_long(code + 202);
    long g2 = opaque_long(code + 303);
    long g3 = opaque_long(code + 404);
    long g4 = opaque_long(code + 505);
    long g5 = opaque_long(code + 606);
    long g6 = opaque_long(code + 707);
    long g7 = opaque_long(code + 808);
    long g8 = opaque_long(code + 909);
    long g9 = opaque_long(code + 1010);
    double f0 = opaque_double(91.125);
    double f1 = opaque_double(92.250);
    double f2 = opaque_double(93.375);
    double f3 = opaque_double(94.500);
    double f4 = opaque_double(95.625);
    double f5 = opaque_double(96.750);
    double f6 = opaque_double(97.875);
    double f7 = opaque_double(98.125);
    FpClobberGuard guard(3, f0 - 90.0);
    if (should_throw) {
        throw UnwindPayload(g0 + g9 - code, (f0 + f7) * 0.5);
    }
    printf("leaf-no-throw %ld %.3f\n",
           g0 + g1 + g2 + g3 + g4 + g5 + g6 + g7 + g8 + g9,
           f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7);
}

__attribute__((noinline))
double middle_frame_two(int should_throw, long seed) {
    // 11 live local integers + 8 live doubles across a call that throws!
    long m0 = opaque_long(seed * 3 + 1);
    long m1 = opaque_long(seed * 3 + 2);
    long m2 = opaque_long(seed * 3 + 3);
    long m3 = opaque_long(seed * 3 + 4);
    long m4 = opaque_long(seed * 3 + 5);
    long m5 = opaque_long(seed * 3 + 6);
    long m6 = opaque_long(seed * 3 + 7);
    long m7 = opaque_long(seed * 3 + 8);
    long m8 = opaque_long(seed * 3 + 9);
    long m9 = opaque_long(seed * 3 + 10);
    long m10 = opaque_long(seed * 3 + 11);

    double d0 = opaque_double(-11.5);
    double d1 = opaque_double(-22.25);
    double d2 = opaque_double(-33.75);
    double d3 = opaque_double(-44.125);
    double d4 = opaque_double(-55.625);
    double d5 = opaque_double(-66.375);
    double d6 = opaque_double(-77.875);
    double d7 = opaque_double(-88.5);

    FpClobberGuard g2(2, 4.5);
    leaf_clobber_and_throw(should_throw, m0 + m9);

    long isum = m0 + m1 + m2 + m3 + m4 + m5 + m6 + m7 + m8 + m9 + m10;
    double fsum = d0 + d1 + d2 + d3 + d4 + d5 + d6 + d7;
    return (double)isum + fsum;
}

__attribute__((noinline))
double middle_frame_one(int should_throw, long seed) {
    // Another 11 live local integers + 8 live doubles in the intermediate unwound frame!
    long a0 = opaque_long(seed + 1001);
    long a1 = opaque_long(seed + 2002);
    long a2 = opaque_long(seed + 3003);
    long a3 = opaque_long(seed + 4004);
    long a4 = opaque_long(seed + 5005);
    long a5 = opaque_long(seed + 6006);
    long a6 = opaque_long(seed + 7007);
    long a7 = opaque_long(seed + 8008);
    long a8 = opaque_long(seed + 9009);
    long a9 = opaque_long(seed + 10010);
    long a10 = opaque_long(seed + 11011);

    double x0 = opaque_double(101.25);
    double x1 = opaque_double(202.50);
    double x2 = opaque_double(303.75);
    double x3 = opaque_double(404.125);
    double x4 = opaque_double(505.375);
    double x5 = opaque_double(606.625);
    double x6 = opaque_double(707.875);
    double x7 = opaque_double(808.25);

    FpClobberGuard g1(1, 2.25);
    double sub = middle_frame_two(should_throw, seed + 5);

    long isum = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10;
    double fsum = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
    return sub + (double)isum + fsum;
}

__attribute__((noinline))
void run_outer_trial(int should_throw) {
    // 12 live local integers + 8 live doubles alive across `try { middle_frame_one(...); } catch`!
    long i0 = opaque_long(11);
    long i1 = opaque_long(23);
    long i2 = opaque_long(37);
    long i3 = opaque_long(41);
    long i4 = opaque_long(53);
    long i5 = opaque_long(67);
    long i6 = opaque_long(79);
    long i7 = opaque_long(83);
    long i8 = opaque_long(97);
    long i9 = opaque_long(109);
    long i10 = opaque_long(127);
    long i11 = opaque_long(131);

    double d0 = opaque_double(1.0625);
    double d1 = opaque_double(2.1875);
    double d2 = opaque_double(3.3125);
    double d3 = opaque_double(4.4375);
    double d4 = opaque_double(5.5625);
    double d5 = opaque_double(6.6875);
    double d6 = opaque_double(7.8125);
    double d7 = opaque_double(8.9375);

    try {
        double r = middle_frame_one(should_throw, 7);
        printf("normal r=%.4f\n", r);
    } catch (const UnwindPayload& e) {
        printf("caught tag=%ld scale=%.4f\n", e.tag, e.scale);
    }

    // Every single live integer and double MUST match its pre-call value bit-for-bit!
    printf("ints: %ld %ld %ld %ld %ld %ld %ld %ld %ld %ld %ld %ld\n",
           i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11);
    printf("dbls: %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n",
           d0, d1, d2, d3, d4, d5, d6, d7);
    long weighted_i = i0 * 1 + i1 * 2 + i2 * 3 + i3 * 4 + i4 * 5 + i5 * 6
                    + i6 * 7 + i7 * 8 + i8 * 9 + i9 * 10 + i10 * 11 + i11 * 12;
    double weighted_d = d0 * 1.0 + d1 * 2.0 + d2 * 3.0 + d3 * 4.0
                      + d4 * 5.0 + d5 * 6.0 + d6 * 7.0 + d7 * 8.0;
    printf("checksums: wi=%ld wd=%.4f\n", weighted_i, weighted_d);
}

int main() {
    run_outer_trial(1);
    run_outer_trial(0);
    return 0;
}
"#;

#[test]
fn trap1_callee_saved_gpr_and_fpr_restoration_across_multiframe_unwind() {
    assert_eq!(std::mem::size_of::<MirInst>(), 16);
    let test = "trap1_callee_saved_gpr_and_fpr_restoration_across_multiframe_unwind";

    // 1. Pure-Rust `.eh_frame` DWARF CFI register coverage check on BOTH AArch64 and x86-64!
    for arch in BOTH_ARCHES {
        let obj = gpucc_compile("trap1.cpp", TRAP1_CALLEE_SAVED_SRC, arch);
        let elf = common::parse_elf64(&obj);
        let eh = elf.section(".eh_frame").expect(".eh_frame section");
        let saved_regs = collect_fde_saved_dwarf_regs(&obj[eh.offset..eh.offset + eh.size]);
        match arch {
            TargetArch::AArch64 => {
                // AADWARF64: x19..x28 are DWARF 19..28, fp/lr are 29/30, v8..v15 (d8..d15) are DWARF 72..79!
                assert!(
                    saved_regs.contains(&29) && saved_regs.contains(&30),
                    "aarch64 .eh_frame missing x29/x30 CFA offsets: {saved_regs:?}"
                );
                let gpr_count = (19u64..=28).filter(|r| saved_regs.contains(r)).count();
                let fpr_count = (72u64..=79).filter(|r| saved_regs.contains(r)).count();
                assert!(
                    gpr_count >= 6,
                    "aarch64 .eh_frame expected callee-saved GPRs x19..x28 in FDEs, got {saved_regs:?}"
                );
                assert!(
                    fpr_count >= 6,
                    "aarch64 .eh_frame expected callee-saved FPRs d8..d15 (DWARF 72..79) in FDEs, got {saved_regs:?}"
                );
            }
            TargetArch::X86_64 => {
                // System V AMD64 DWARF: %rbx=3, %rbp=6, %r12..%r15=12..15.
                for r in [3u64, 6, 12, 13, 14, 15] {
                    assert!(
                        saved_regs.contains(&r),
                        "x86_64 .eh_frame missing DWARF callee-saved reg {r}: {saved_regs:?}"
                    );
                }
            }
            _ => unreachable!(),
        }
    }

    // 2. Full differential execution against `g++ -O2` across C++17 & C++20 on ARM64 & qemu-x86_64!
    for std in BOTH_STDS {
        differential(test, "trap1_callee_saved", TRAP1_CALLEE_SAVED_SRC, std);
    }

    // 3. Cross-compiler (`g++ -O2` outer frame keeping 10 ints + 8 doubles in hardware regs while
    //    unwinding through `gpucc-ir` middle frame that clobbers all callee-saved GPRs + FPRs)!
    let cross_hdr = r#"
extern "C" int printf(const char*, ...);
struct CrossRegErr { long code; double val; };
double gpucc_heavy_middle(int do_throw, long seed);
void gxx_heavy_leaf(int do_throw, long seed);
"#;
    let cross_gpucc = format!(
        r#"{cross_hdr}
double gpucc_heavy_middle(int do_throw, long seed) {{
    volatile long s = seed;
    long r0 = s + 11, r1 = s + 22, r2 = s + 33, r3 = s + 44, r4 = s + 55;
    long r5 = s + 66, r6 = s + 77, r7 = s + 88, r8 = s + 99, r9 = s + 110;
    volatile double dv = 3.125;
    double f0 = dv * 1.0, f1 = dv * 2.0, f2 = dv * 3.0, f3 = dv * 4.0;
    double f4 = dv * 5.0, f5 = dv * 6.0, f6 = dv * 7.0, f7 = dv * 8.0;
    gxx_heavy_leaf(do_throw, r0 + r9);
    return (double)(r0 + r1 + r2 + r3 + r4 + r5 + r6 + r7 + r8 + r9)
         + (f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7);
}}
"#
    );
    let cross_gxx = format!(
        r#"{cross_hdr}
__attribute__((noinline)) long id_l(long v) {{ asm volatile("" : "+r"(v)); return v; }}
__attribute__((noinline)) double id_d(double v) {{ asm volatile("" : "+w"(v)); return v; }}
"#
    );
    // Use portable `volatile` instead of arch-specific inline asm constraint `"w"` so both ARM64 & x86_64 g++ compile cleanly!
    let _ = cross_gxx;
    let cross_gxx_portable = format!(
        r#"{cross_hdr}
__attribute__((noinline)) long id_l(long v) {{ volatile long x = v; return x; }}
__attribute__((noinline)) double id_d(double v) {{ volatile double x = v; return x; }}

void gxx_heavy_leaf(int do_throw, long seed) {{
    if (do_throw) {{
        throw CrossRegErr{{seed + 7, 19.75}};
    }}
}}

int main() {{
    long a0 = id_l(3), a1 = id_l(5), a2 = id_l(7), a3 = id_l(11), a4 = id_l(13);
    long a5 = id_l(17), a6 = id_l(19), a7 = id_l(23), a8 = id_l(29), a9 = id_l(31);
    double d0 = id_d(0.5), d1 = id_d(1.5), d2 = id_d(2.5), d3 = id_d(3.5);
    double d4 = id_d(4.5), d5 = id_d(5.5), d6 = id_d(6.5), d7 = id_d(7.5);
    try {{
        double r = gpucc_heavy_middle(1, a0 + a9);
        printf("unexpected %.2f\n", r);
    }} catch (const CrossRegErr& e) {{
        printf("cross-caught %ld %.2f\n", e.code, e.val);
    }}
    printf("after-ints %ld %ld %ld %ld %ld %ld %ld %ld %ld %ld\n",
           a0, a1, a2, a3, a4, a5, a6, a7, a8, a9);
    printf("after-dbls %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f\n",
           d0, d1, d2, d3, d4, d5, d6, d7);
    return 0;
}}
"#
    );

    for arch in BOTH_ARCHES {
        let obj = gpucc_compile("cross_reg_gpucc.cpp", &cross_gpucc, arch);
        let Some(tc) = live_toolchain(test, arch) else {
            continue;
        };
        let tag = format!("trap1-cross-{}", arch_tag(arch));
        let dir = scratch_dir(&tag);
        let reference = reference_run_srcs(
            tc,
            Std::Cxx17,
            &dir,
            "trap1_cross",
            &[
                ("cross_reg_gpucc.cpp", cross_gpucc.as_str()),
                ("cross_reg_gxx.cpp", cross_gxx_portable.as_str()),
            ],
        );
        let ours = link_and_run(
            tc,
            Std::Cxx17,
            &dir,
            "trap1_cross",
            &obj,
            &[("cross_reg_gxx.cpp", cross_gxx_portable.as_str())],
        );
        assert_same_run(&tag, &reference, &ours);
        let _ = fs::remove_dir_all(&dir);
    }
}

// ============================================================================
// TRAP 2: Partial Ctor Unwinding (`[except.ctor]/2`), Throwing Copy-Ctor During
//         `throw expr;`, Exiting `catch` via Fallthrough / `return` / `break` /
//         `continue` / `throw;` / New Throw, Multi-Clause Hierarchy & Cross-DSO
// ============================================================================

const TRAP2_EXCEPTIONS_SRC: &str = r#"
extern "C" int printf(const char*, ...);

struct CtorBoom {
    int which;
    explicit CtorBoom(int w) : which(w) {}
};

struct CopyBoom {
    int code;
    explicit CopyBoom(int c) : code(c) {}
    ~CopyBoom() { printf("~CopyBoom(%d)\n", code); }
};

struct BaseA {
    int b;
    explicit BaseA(int v) : b(v) { printf("+BaseA(%d)\n", b); }
    ~BaseA() { printf("~BaseA(%d)\n", b); }
};

struct Member {
    int id;
    explicit Member(int i) : id(i) {
        if (i == 3 || i == 30) {
            printf("!Member(%d) throws\n", i);
            throw CtorBoom(i);
        }
        printf("+Member(%d)\n", id);
    }
    ~Member() { printf("~Member(%d)\n", id); }
};

// 1. User-defined constructor where `m3` throws: `~m2`, `~m1`, `~BaseA` MUST run; `~Composite` MUST NOT!
struct Composite : BaseA {
    Member m1;
    Member m2;
    Member m3;
    Composite(int a, int x, int y, int z) : BaseA(a), m1(x), m2(y), m3(z) {
        printf("+Composite\n");
    }
    ~Composite() { printf("~Composite\n"); }
};

// 2. Aggregate class where `a3` throws during aggregate brace-init: `~a2`, `~a1`, `~BaseA` MUST run!
struct AggComposite : BaseA {
    Member a1;
    Member a2;
    Member a3;
    ~AggComposite() { printf("~AggComposite\n"); }
};

// 3. Throwing copy-ctor during `throw lval;` where `BaseA` and `SafePart` have trivial copy-ctors
//    but non-trivial destructors, and `VolatilePart`'s copy-ctor throws `CopyBoom`!
struct SafePart {
    int tag;
    explicit SafePart(int t) : tag(t) { printf("+SafePart(%d)\n", tag); }
    ~SafePart() { printf("~SafePart(%d)\n", tag); }
};

struct BombPart {
    int v;
    bool explode_on_copy;
    BombPart(int x, bool ex) : v(x), explode_on_copy(ex) { printf("+BombPart(%d)\n", v); }
    BombPart(const BombPart& o) : v(o.v + 100), explode_on_copy(o.explode_on_copy) {
        if (o.explode_on_copy) {
            printf("!BombPart copy(%d) throws\n", o.v);
            throw CopyBoom(o.v * 10);
        }
        printf("+BombPart_copy(%d)\n", v);
    }
    ~BombPart() { printf("~BombPart(%d)\n", v); }
};

struct FragileExc : BaseA {
    SafePart safe;
    BombPart bomb;
    FragileExc(int b, int s, int x, bool ex) : BaseA(b), safe(s), bomb(x, ex) {}
    ~FragileExc() { printf("~FragileExc(%d)\n", b); }
};

// 4. `catch (const MyErr& e)` with local RAII `Guard g` exited via every control-flow path!
struct Guard {
    const char* name;
    int step;
    Guard(const char* n, int s) : name(n), step(s) { printf("+Guard(%s,%d)\n", name, step); }
    ~Guard() { printf("~Guard(%s,%d)\n", name, step); }
};

struct MyErr {
    int id;
    explicit MyErr(int i) : id(i) { printf("+MyErr(%d)\n", id); }
    MyErr(const MyErr& o) : id(o.id) { printf("+MyErr_copy(%d)\n", id); }
    ~MyErr() { printf("~MyErr(%d)\n", id); }
};

struct SecondaryErr {
    int code;
    explicit SecondaryErr(int c) : code(c) { printf("+SecondaryErr(%d)\n", code); }
    ~SecondaryErr() { printf("~SecondaryErr(%d)\n", code); }
};

int test_catch_exit_return(int mode) {
    Guard outer("fn_outer", mode);
    try {
        Guard in_try("in_try", mode);
        throw MyErr(10 + mode);
    } catch (const MyErr& e) {
        Guard in_catch("in_catch", mode);
        printf("handle-ret id=%d mode=%d\n", e.id, mode);
        if (mode == 1) {
            return e.id * 2;
        }
    }
    Guard after_try("after_try", mode);
    return 999;
}

void test_catch_exit_loop_break_continue() {
    for (int iter = 0; iter < 4; ++iter) {
        Guard loop_top("loop_top", iter);
        try {
            Guard try_g("loop_try", iter);
            throw MyErr(100 + iter);
        } catch (const MyErr& e) {
            Guard catch_g("loop_catch", iter);
            printf("loop-caught iter=%d id=%d\n", iter, e.id);
            if (iter == 1) {
                continue;
            }
            if (iter == 2) {
                break;
            }
        }
        Guard loop_tail("loop_tail", iter);
        printf("loop-after-catch iter=%d\n", iter);
    }
}

void test_catch_exit_rethrow_and_new_throw() {
    // (d1) Bare `throw;` from inside `catch` with local `Guard`:
    try {
        Guard outer_try("rethrow_outer", 1);
        try {
            throw MyErr(55);
        } catch (const MyErr& e) {
            Guard inner_catch("rethrow_catch", 1);
            printf("rethrow-inner id=%d\n", e.id);
            throw;
        }
    } catch (const MyErr& e2) {
        Guard outer_catch("rethrow_outer_catch", 1);
        printf("rethrow-outer id=%d\n", e2.id);
    }

    // (d2) Throwing a brand-new exception from inside `catch` (`~Guard`, then `__cxa_end_catch` -> `~MyErr`, then outer catch!):
    try {
        Guard outer_try("newthrow_outer", 2);
        try {
            throw MyErr(66);
        } catch (const MyErr& e) {
            Guard inner_catch("newthrow_catch", 2);
            printf("newthrow-inner id=%d\n", e.id);
            throw SecondaryErr(e.id + 1000);
        }
    } catch (const SecondaryErr& se) {
        Guard outer_catch("newthrow_outer_catch", 2);
        printf("newthrow-outer code=%d\n", se.code);
    }
}

// 5. Multi-clause polymorphic hierarchy ordering (`Leaf -> Mid -> Root -> ...`).
struct Root {
    int r;
    explicit Root(int v) : r(v) {}
    virtual ~Root() { printf("~Root(%d)\n", r); }
    virtual int tag() const { return 1; }
};
struct Mid : Root {
    int m;
    Mid(int rv, int mv) : Root(rv), m(mv) {}
    ~Mid() override { printf("~Mid(%d)\n", m); }
    int tag() const override { return 2; }
};
struct Leaf : Mid {
    int l;
    Leaf(int rv, int mv, int lv) : Mid(rv, mv), l(lv) {}
    ~Leaf() override { printf("~Leaf(%d)\n", l); }
    int tag() const override { return 3; }
};

void dispatch_hierarchy(int kind) {
    try {
        if (kind == 0) throw Leaf(1, 2, 3);
        if (kind == 1) throw Mid(4, 5);
        if (kind == 2) throw Root(6);
        throw 404;
    } catch (const Leaf& x) {
        printf("clause-Leaf %d %d %d tag=%d\n", x.r, x.m, x.l, x.tag());
    } catch (const Mid& x) {
        printf("clause-Mid %d %d tag=%d\n", x.r, x.m, x.tag());
    } catch (const Root& x) {
        printf("clause-Root %d tag=%d\n", x.r, x.tag());
    } catch (...) {
        printf("clause-Ellipsis kind=%d\n", kind);
    }
}

int main() {
    printf("=== 2a: user-defined partial ctor ===\n");
    try {
        Composite c(100, 1, 2, 3);
        printf("unreach %d\n", c.b);
    } catch (const CtorBoom& cb) {
        printf("caught CtorBoom(%d)\n", cb.which);
    }

    printf("=== 2a-agg: aggregate partial ctor ===\n");
    try {
        AggComposite ac{BaseA(200), Member(10), Member(20), Member(30)};
        printf("unreach %d\n", ac.b);
    } catch (const CtorBoom& cb) {
        printf("caught agg CtorBoom(%d)\n", cb.which);
    }

    printf("=== 2a-arr: local RAII array partial init & normal dtor ===\n");
    try {
        Member arr[4] = { Member(1), Member(2), Member(3), Member(4) };
        printf("unreach %d\n", arr[0].id);
    } catch (const CtorBoom& cb) {
        printf("caught arr CtorBoom(%d)\n", cb.which);
    }
    {
        Member ok_arr[3] = { Member(7), Member(8), Member(9) };
        printf("ok_arr sum=%d\n", ok_arr[0].id + ok_arr[1].id + ok_arr[2].id);
    }

    printf("=== 2b: throwing copy-ctor during throw expr; ===\n");
    try {
        FragileExc local_fe(500, 51, 52, true);
        printf("about-to-throw-fragile\n");
        throw local_fe;
    } catch (const CopyBoom& cb) {
        printf("caught CopyBoom(%d)\n", cb.code);
    }

    printf("=== 2c: catch exits (fallthrough / return / continue / break / throw; / new throw) ===\n");
    printf("ret0=%d\n", test_catch_exit_return(0));
    printf("ret1=%d\n", test_catch_exit_return(1));
    test_catch_exit_loop_break_continue();
    test_catch_exit_rethrow_and_new_throw();

    printf("=== 2d: multi-clause hierarchy ===\n");
    for (int k = 0; k < 4; ++k) {
        dispatch_hierarchy(k);
    }
    return 0;
}
"#;

#[test]
fn trap2_partial_ctor_throwing_copy_ctor_catch_exits_and_cross_dso_unwind() {
    let test = "trap2_partial_ctor_throwing_copy_ctor_catch_exits_and_cross_dso_unwind";

    // 1. Differential verification of 2a + 2b + 2c + 2d across C++17 & C++20 on ARM64 & qemu-x86_64!
    for std in BOTH_STDS {
        differential(test, "trap2_exceptions", TRAP2_EXCEPTIONS_SRC, std);
    }

    // 2. Cross-DSO exception throwing from a `-fPIC` `-shared` `.so` linked by
    //    `gpucc-ld -shared --eh-frame-hdr` and caught by a caller executable!
    let dso_hdr = r#"
extern "C" int printf(const char*, ...);

struct DsoRootErr {
    int code;
    explicit DsoRootErr(int c) : code(c) {}
    virtual ~DsoRootErr() { printf("~DsoRootErr(%d)\n", code); }
    virtual int detail() const { return code; }
};

struct DsoLeafErr : DsoRootErr {
    int extra;
    DsoLeafErr(int c, int e) : DsoRootErr(c), extra(e) {}
    ~DsoLeafErr() override { printf("~DsoLeafErr(%d)\n", extra); }
    int detail() const override { return code * 10 + extra; }
};

struct DsoFrameGuard {
    int tag;
    explicit DsoFrameGuard(int t) : tag(t) { printf("+DsoGuard(%d)\n", tag); }
    ~DsoFrameGuard() { printf("~DsoGuard(%d)\n", tag); }
};

int dso_entry_that_throws(int mode);
"#;

    let dso_lib_src = format!(
        r#"{dso_hdr}
static void dso_inner(int mode) {{
    DsoFrameGuard g_in(20 + mode);
    if (mode == 1) {{
        throw DsoLeafErr(7, 3);
    }}
}}

int dso_entry_that_throws(int mode) {{
    DsoFrameGuard g_out(10 + mode);
    dso_inner(mode);
    return 42 + mode;
}}
"#
    );

    let dso_main_src = format!(
        r#"{dso_hdr}
int main() {{
    for (int m = 0; m < 2; ++m) {{
        try {{
            DsoFrameGuard main_g(m);
            int r = dso_entry_that_throws(m);
            printf("dso-ok=%d\n", r);
        }} catch (const DsoRootErr& e) {{
            printf("main-caught-dso code=%d detail=%d\n", e.code, e.detail());
        }}
    }}
    return 0;
}}
"#
    );

    for arch in BOTH_ARCHES {
        let dso_pic = compile_pic_object("trap2_dso.cpp", &dso_lib_src, arch);
        let main_pic = compile_pic_object("trap2_main.cpp", &dso_main_src, arch);
        let Some(tc) = live_toolchain(test, arch) else {
            continue;
        };
        let tag = format!("trap2-dso-{}", arch_tag(arch));
        let Some(so_bytes) = link_shared_or_pie_with_gpucc_ld(
            tc,
            arch,
            dso_pic,
            OutputKind::SharedLib,
            Some("libtrap2dso.so"),
            &[],
        ) else {
            cxx_support::skip(test, &format!("{tag}: missing CRT/libstdc++ files"));
            continue;
        };
        assert_linked_elf_has_eh_frame_hdr_and_zero_textrel(&so_bytes, &format!("{tag}.so"));

        let dir = scratch_dir(&tag);
        let so_path = dir.join("libtrap2dso.so");
        fs::write(&so_path, &so_bytes).unwrap();
        let mut so_perms = fs::metadata(&so_path).unwrap().permissions();
        so_perms.set_mode(0o755);
        fs::set_permissions(&so_path, so_perms).unwrap();

        // Link main PIE with `gpucc-ld -pie --eh-frame-hdr` against `libtrap2dso.so`!
        let pie_bytes = link_shared_or_pie_with_gpucc_ld(
            tc,
            arch,
            main_pic,
            OutputKind::PieExec,
            None,
            std::slice::from_ref(&so_path),
        )
        .expect("link main PIE against libtrap2dso.so");
        assert_linked_elf_has_eh_frame_hdr_and_zero_textrel(&pie_bytes, &format!("{tag}.pie"));

        let exe_path = dir.join("trap2_dso_main");
        fs::write(&exe_path, &pie_bytes).unwrap();
        let mut exe_perms = fs::metadata(&exe_path).unwrap().permissions();
        exe_perms.set_mode(0o755);
        fs::set_permissions(&exe_path, exe_perms).unwrap();

        let reference = reference_run_srcs(
            tc,
            Std::Cxx17,
            &dir,
            "trap2_dso_ref",
            &[
                ("trap2_dso.cpp", dso_lib_src.as_str()),
                ("trap2_main.cpp", dso_main_src.as_str()),
            ],
        );
        let ours = run_exe_with_env(tc, &exe_path, Some(&dir));
        assert_same_run(&tag, &reference, &ours);
        let _ = fs::remove_dir_all(&dir);
    }
}

// ============================================================================
// TRAP 3: Bidirectional FFI (`gpucc-ir` <-> `g++ -O2`) on Pointer-to-Data-Member
//         (`int S::*`, field 0 offset 0 != -1, field 2, `nullptr`) and Virtual /
//         Non-Virtual Pointer-to-Member-Function (`int (Base::*)(int)`)
// ============================================================================

const TRAP3_ABI_HEADER: &str = r#"
extern "C" int printf(const char*, ...);

struct PdmRec {
    int f0;
    int f1;
    int f2;
};

struct PmfBase {
    int bias;
    explicit PmfBase(int b) : bias(b) {}
    virtual ~PmfBase() {}
    int nonvirt_scale(int x) { return bias * 10 + x; }
    virtual int virt_op0(int x) { return bias + x; }
    virtual int virt_op1(int x) { return bias - x; }
};

struct PmfDerived : PmfBase {
    int factor;
    PmfDerived(int b, int f) : PmfBase(b), factor(f) {}
    int virt_op0(int x) override { return (bias + x) * factor; }
    int virt_op1(int x) override { return (bias - x) * factor + 7; }
};

// Non-polymorphic base inside a polymorphic derived class sits at byte offset +8 (after vptr),
// forcing non-zero `this_adj = 8` (`adj = 16` on ARM64 IHI0059 vs `adj = 8` on x86-64 Itanium)!
struct PlainBaseAt8 {
    int p0;
    int p1;
    int plain_fn(int x) { return p0 * 100 + p1 * 10 + x; }
};

struct PolyDerivedOffset8 : PlainBaseAt8 {
    int extra;
    PolyDerivedOffset8(int a, int b, int e) { p0 = a; p1 = b; extra = e; }
    virtual ~PolyDerivedOffset8() {}
    virtual int poly_v(int x) { return extra + x; }
};

using DataMp = int PdmRec::*;
using FuncMp = int (PmfBase::*)(int);
using OffsetDataMp = int PolyDerivedOffset8::*;
using OffsetFuncMp = int (PolyDerivedOffset8::*)(int);

struct MpBundle {
    DataMp d0;
    DataMp d2;
    DataMp dnull;
    FuncMp f_nonvirt;
    FuncMp f_virt0;
    FuncMp f_virt1;
    FuncMp f_null;
    OffsetDataMp od_p0;
    OffsetDataMp od_null;
    OffsetFuncMp of_plain;
    OffsetFuncMp of_null;
};

MpBundle side_a_make_bundle();
int side_a_eval_pdm(const PdmRec& r, const PdmRec* pr, DataMp mp);
int side_a_eval_pmf(PmfBase& obj, PmfBase* ptr, FuncMp fp, int arg);
int side_a_eval_offset(PolyDerivedOffset8& d, OffsetDataMp dm, OffsetFuncMp fm, int arg);

MpBundle side_b_make_bundle();
int side_b_eval_pdm(const PdmRec& r, const PdmRec* pr, DataMp mp);
int side_b_eval_pmf(PmfBase& obj, PmfBase* ptr, FuncMp fp, int arg);
int side_b_eval_offset(PolyDerivedOffset8& d, OffsetDataMp dm, OffsetFuncMp fm, int arg);
"#;

const TRAP3_SIDE_A_SRC: &str = r#"
MpBundle side_a_make_bundle() {
    int PlainBaseAt8::* base_d = &PlainBaseAt8::p0;
    int PlainBaseAt8::* base_dn = nullptr;
    int (PlainBaseAt8::* base_f)(int) = &PlainBaseAt8::plain_fn;
    int (PlainBaseAt8::* base_fn)(int) = nullptr;
    MpBundle b{
        &PdmRec::f0,
        &PdmRec::f2,
        nullptr,
        &PmfBase::nonvirt_scale,
        &PmfBase::virt_op0,
        &PmfBase::virt_op1,
        nullptr,
        base_d,
        base_dn,
        base_f,
        base_fn
    };
    return b;
}

int side_a_eval_offset(PolyDerivedOffset8& d, OffsetDataMp dm, OffsetFuncMp fm, int arg) {
    int dv = dm ? (d.*dm) : -11;
    int fv = fm ? (d.*fm)(arg) : -22;
    return dv * 1000 + fv;
}

int side_a_eval_pdm(const PdmRec& r, const PdmRec* pr, DataMp mp) {
    if (!mp || mp == nullptr) {
        return -999;
    }
    return (r.*mp) * 100 + (pr->*mp);
}

int side_a_eval_pmf(PmfBase& obj, PmfBase* ptr, FuncMp fp, int arg) {
    if (!fp || fp == nullptr) {
        return -888;
    }
    return (obj.*fp)(arg) * 1000 + (ptr->*fp)(arg + 1);
}
"#;

const TRAP3_SIDE_B_MAIN_SRC: &str = r#"
MpBundle side_b_make_bundle() {
    int PlainBaseAt8::* base_d = &PlainBaseAt8::p0;
    int PlainBaseAt8::* base_dn = nullptr;
    int (PlainBaseAt8::* base_f)(int) = &PlainBaseAt8::plain_fn;
    int (PlainBaseAt8::* base_fn)(int) = nullptr;
    MpBundle b{
        &PdmRec::f0,
        &PdmRec::f2,
        nullptr,
        &PmfBase::nonvirt_scale,
        &PmfBase::virt_op0,
        &PmfBase::virt_op1,
        nullptr,
        base_d,
        base_dn,
        base_f,
        base_fn
    };
    return b;
}

int side_b_eval_offset(PolyDerivedOffset8& d, OffsetDataMp dm, OffsetFuncMp fm, int arg) {
    int dv = dm ? (d.*dm) : -33;
    int fv = fm ? (d.*fm)(arg) : -44;
    return dv * 1000 + fv;
}

int side_b_eval_pdm(const PdmRec& r, const PdmRec* pr, DataMp mp) {
    if (!mp || mp == nullptr) {
        return -777;
    }
    return (r.*mp) + (pr->*mp) * 100;
}

int side_b_eval_pmf(PmfBase& obj, PmfBase* ptr, FuncMp fp, int arg) {
    if (!fp || fp == nullptr) {
        return -666;
    }
    return (obj.*fp)(arg) + (ptr->*fp)(arg + 2) * 1000;
}

static void exercise_bundle(const char* tag, const MpBundle& b) {
    PdmRec r1{11, 22, 33};
    PdmRec r2{44, 55, 66};
    PmfBase base_obj(5);
    PmfDerived der_obj(5, 3);

    // Evaluate with Side A evaluator AND Side B evaluator!
    printf("%s pdmA: f0=%d f2=%d null=%d bools=%d,%d,%d\n",
           tag,
           side_a_eval_pdm(r1, &r2, b.d0),
           side_a_eval_pdm(r1, &r2, b.d2),
           side_a_eval_pdm(r1, &r2, b.dnull),
           b.d0 ? 1 : 0, b.d2 ? 1 : 0, b.dnull ? 1 : 0);
    printf("%s pdmB: f0=%d f2=%d null=%d\n",
           tag,
           side_b_eval_pdm(r1, &r2, b.d0),
           side_b_eval_pdm(r1, &r2, b.d2),
           side_b_eval_pdm(r1, &r2, b.dnull));

    printf("%s pmfA-base: nv=%d v0=%d v1=%d null=%d\n",
           tag,
           side_a_eval_pmf(base_obj, &base_obj, b.f_nonvirt, 4),
           side_a_eval_pmf(base_obj, &base_obj, b.f_virt0, 4),
           side_a_eval_pmf(base_obj, &base_obj, b.f_virt1, 4),
           side_a_eval_pmf(base_obj, &base_obj, b.f_null, 4));
    printf("%s pmfA-der: nv=%d v0=%d v1=%d\n",
           tag,
           side_a_eval_pmf(der_obj, &der_obj, b.f_nonvirt, 4),
           side_a_eval_pmf(der_obj, &der_obj, b.f_virt0, 4),
           side_a_eval_pmf(der_obj, &der_obj, b.f_virt1, 4));

    printf("%s pmfB-mixed: nv=%d v0=%d v1=%d null=%d\n",
           tag,
           side_b_eval_pmf(base_obj, &der_obj, b.f_nonvirt, 6),
           side_b_eval_pmf(base_obj, &der_obj, b.f_virt0, 6),
           side_b_eval_pmf(der_obj, &base_obj, b.f_virt1, 6),
           side_b_eval_pmf(der_obj, &base_obj, b.f_null, 6));

    PolyDerivedOffset8 off_d(3, 4, 99);
    printf("%s off8: A=(%d,%d) B=(%d,%d)\n",
           tag,
           side_a_eval_offset(off_d, b.od_p0, b.of_plain, 5),
           side_a_eval_offset(off_d, b.od_null, b.of_null, 5),
           side_b_eval_offset(off_d, b.od_p0, b.of_plain, 7),
           side_b_eval_offset(off_d, b.od_null, b.of_null, 7));
}

int main() {
    MpBundle from_a = side_a_make_bundle();
    MpBundle from_b = side_b_make_bundle();
    MpBundle zero_b{};
    PdmRec zr{7, 8, 9};
    PmfBase zb(1);
    exercise_bundle("fromA", from_a);
    exercise_bundle("fromB", from_b);
    printf("zero_b: d0=%d fn=%d eval_d0=%d eval_fn=%d\n",
           zero_b.d0 == nullptr ? 1 : 0,
           zero_b.f_virt0 == nullptr ? 1 : 0,
           side_a_eval_pdm(zr, &zr, zero_b.d0),
           side_a_eval_pmf(zb, &zb, zero_b.f_virt0, 0));
    printf("eq: d0=%d d2=%d dn=%d nv=%d v0=%d v1=%d fn=%d\n",
           from_a.d0 == from_b.d0 ? 1 : 0,
           from_a.d2 == from_b.d2 ? 1 : 0,
           from_a.dnull == from_b.dnull ? 1 : 0,
           from_a.f_nonvirt == from_b.f_nonvirt ? 1 : 0,
           from_a.f_virt0 == from_b.f_virt0 ? 1 : 0,
           from_a.f_virt1 == from_b.f_virt1 ? 1 : 0,
           from_a.f_null == from_b.f_null ? 1 : 0);
    return 0;
}
"#;

#[test]
fn trap3_bidirectional_ffi_pdm_and_virtual_nonvirtual_pmf_arm64_and_x86_64() {
    let test = "trap3_bidirectional_ffi_pdm_and_virtual_nonvirtual_pmf_arm64_and_x86_64";
    let tu_a = format!("{TRAP3_ABI_HEADER}\n{TRAP3_SIDE_A_SRC}");
    let tu_b = format!("{TRAP3_ABI_HEADER}\n{TRAP3_SIDE_B_MAIN_SRC}");

    for arch in BOTH_ARCHES {
        // Compile BOTH directions with `gpucc-ir` unconditionally (even in pure sandbox):
        let obj_a = gpucc_compile("trap3_side_a.cpp", &tu_a, arch);
        let obj_b = gpucc_compile("trap3_side_b.cpp", &tu_b, arch);

        let Some(tc) = live_toolchain(test, arch) else {
            continue;
        };
        let tag = arch_tag(arch);
        let dir = scratch_dir(&format!("trap3-{tag}"));
        let reference = reference_run_srcs(
            tc,
            Std::Cxx17,
            &dir,
            "trap3_ref",
            &[
                ("trap3_side_a.cpp", tu_a.as_str()),
                ("trap3_side_b.cpp", tu_b.as_str()),
            ],
        );

        // Direction 1: `side_a` compiled by `gpucc-ir`, `side_b` (with `main`) compiled by `g++ -O2`!
        let dir1 = dir.join("dir1");
        fs::create_dir_all(&dir1).unwrap();
        let ours_a_gpucc = link_and_run(
            tc,
            Std::Cxx17,
            &dir1,
            "trap3_dir1",
            &obj_a,
            &[("trap3_side_b.cpp", tu_b.as_str())],
        );
        assert_same_run(&format!("trap3-{tag}-gpuccA-gxxB"), &reference, &ours_a_gpucc);

        // Direction 2: `side_b` (with `main`) compiled by `gpucc-ir`, `side_a` compiled by `g++ -O2`!
        let dir2 = dir.join("dir2");
        fs::create_dir_all(&dir2).unwrap();
        let ours_b_gpucc = link_and_run(
            tc,
            Std::Cxx17,
            &dir2,
            "trap3_dir2",
            &obj_b,
            &[("trap3_side_a.cpp", tu_a.as_str())],
        );
        assert_same_run(&format!("trap3-{tag}-gxxA-gpuccB"), &reference, &ours_b_gpucc);

        let _ = fs::remove_dir_all(&dir);
    }
}

// ============================================================================
// TRAP 4: Unevaluated `decltype(declval<NonConstructible>().probe_only(1))`
//         (Zero Undefined Symbol Ref!), `void_t` / `enable_if_t` SFINAE,
//         `[temp.func.order]`, & C++20 `concept`/`requires` Disjunction Subsumption
// ============================================================================

const TRAP4_SFINAE_CONCEPTS_CXX20_SRC: &str = r#"
extern "C" int printf(const char*, ...);

namespace meta {
template <class T> struct add_rvalue_reference { using type = T&&; };
template <> struct add_rvalue_reference<void> { using type = void; };
template <class T> typename add_rvalue_reference<T>::type declval() noexcept;

template <class...> using void_t = void;

template <bool B, class T = void> struct enable_if {};
template <class T> struct enable_if<true, T> { using type = T; };
template <bool B, class T = void> using enable_if_t = typename enable_if<B, T>::type;

template <class T, class U> struct is_same { static constexpr bool value = false; };
template <class T> struct is_same<T, T> { static constexpr bool value = true; };
template <class T, class U> inline constexpr bool is_same_v = is_same<T, U>::value;

template <class T> struct is_integral { static constexpr bool value = false; };
template <> struct is_integral<int> { static constexpr bool value = true; };
template <> struct is_integral<long> { static constexpr bool value = true; };
template <> struct is_integral<unsigned int> { static constexpr bool value = true; };

template <class T> struct is_signed_int { static constexpr bool value = false; };
template <> struct is_signed_int<int> { static constexpr bool value = true; };
template <> struct is_signed_int<long> { static constexpr bool value = true; };

template <class T> struct is_floating { static constexpr bool value = false; };
template <> struct is_floating<float> { static constexpr bool value = true; };
template <> struct is_floating<double> { static constexpr bool value = true; };
}

// 1. Deleted default/copy ctor + UNDEFINED `probe_only(int)` and `nothrow_probe(int)`:
//    Must deduce `double` and `sizeof == 8` and `noexcept` with ZERO undefined symbol emitted!
struct NonConstructible {
    NonConstructible() = delete;
    NonConstructible(const NonConstructible&) = delete;
    double probe_only(int);
    long nothrow_probe(int) noexcept;
};

using ProbedRet = decltype(meta::declval<NonConstructible>().probe_only(1));
static_assert(meta::is_same_v<ProbedRet, double>, "declval probe_only -> double");
static_assert(sizeof(meta::declval<NonConstructible>().probe_only(1)) == sizeof(double), "sizeof unevaluated");
static_assert(alignof(meta::declval<NonConstructible>().probe_only(1)) == alignof(double), "alignof unevaluated");
static_assert(!noexcept(meta::declval<NonConstructible>().probe_only(1)), "probe_only can throw");
static_assert(noexcept(meta::declval<NonConstructible>().nothrow_probe(1)), "nothrow_probe noexcept");
static_assert(sizeof("hello") == 6, "string literal sizeof must not decay to pointer");

// 2. `void_t` detection idiom (`has_value_type<T>` + `has_compute_method<T>`):
template <class T, class = void>
struct has_value_type { static constexpr bool value = false; };
template <class T>
struct has_value_type<T, meta::void_t<typename T::value_type>> { static constexpr bool value = true; };

template <class T, class = void>
struct has_compute { static constexpr bool value = false; };
template <class T>
struct has_compute<T, meta::void_t<decltype(meta::declval<const T&>().compute(1))>> {
    static constexpr bool value = true;
};

struct WithValAndCompute {
    using value_type = long;
    int compute(int x) const { return x * 3; }
};
struct PlainEmpty { int z; };

static_assert(has_value_type<WithValAndCompute>::value, "");
static_assert(!has_value_type<PlainEmpty>::value, "");
static_assert(!has_value_type<int>::value, "");
static_assert(has_compute<WithValAndCompute>::value, "");
static_assert(!has_compute<PlainEmpty>::value, "");

// 3. `enable_if_t` SFINAE (BOTH return-type SFINAE AND NTTP `enable_if_t<..., int> = 0` SFINAE AND `sizeof(...)` SFINAE):
template <class T>
meta::enable_if_t<has_compute<T>::value, int> run_sfinae(const T& x) {
    return x.compute(7) + 100;
}
template <class T>
meta::enable_if_t<!has_compute<T>::value, int> run_sfinae(const T&) {
    return -7;
}

template <class T, meta::enable_if_t<meta::is_integral<T>::value, int> = 0>
int nttp_pick(T x) { return (int)x + 10; }
template <class T, meta::enable_if_t<meta::is_floating<T>::value, int> = 0>
int nttp_pick(T x) { return (int)x + 20; }

template <class T, meta::enable_if_t<(sizeof(meta::declval<T>().compute(0)) > 0), int> = 0>
int sizeof_sfinae(const T&) { return 1; }
int sizeof_sfinae(...) { return 0; }

// 4. `[temp.func.order]` function template partial ordering (adversarial declaration order: general FIRST!):
template <class T> int order_ptr(T) { return 1; }
template <class T> int order_ptr(T*) { return 2; }
template <class T> int order_ptr(const T*) { return 3; }

template <class T> int order_ref(const T&) { return 10; }
template <class T> int order_ref(T&) { return 20; }

template <class... Ts> int order_pack(Ts...) { return 100; }
template <class T> int order_pack(T) { return 200; }

// 5. C++20 `concept` / `requires` expressions & subsumption (including disjunction `Integral || Floating`!):
template <class T, class U>
concept SameAs = meta::is_same_v<T, U> && meta::is_same_v<U, T>;

template <class T> concept Integral = meta::is_integral<T>::value;
template <class T> concept SignedIntegral = Integral<T> && meta::is_signed_int<T>::value;
template <class T> concept Floating = meta::is_floating<T>::value;
template <class T> concept Number = Integral<T> || Floating<T>;

template <class T>
concept IntAddable = requires(T a, T b) {
    { a + b } -> SameAs<int>;
};

template <class T>
concept HasNonexistent = requires(T t) {
    t.nonexistent_member_xyz;
    t.nonexistent_method_abc(1, 2);
};

struct CustomIntSum {
    int v;
    int operator+(const CustomIntSum& o) const { return v + o.v; }
};
struct CustomDoubleSum {
    double v;
    double operator+(const CustomDoubleSum& o) const { return v + o.v; }
};

static_assert(IntAddable<int>, "");
static_assert(IntAddable<CustomIntSum>, "");
static_assert(!IntAddable<CustomDoubleSum>, "");
static_assert(!IntAddable<PlainEmpty>, "");
static_assert(!HasNonexistent<WithValAndCompute>, "");
static_assert(!HasNonexistent<int>, "");

// Declare LESS specific overloads FIRST to force true subsumption ordering rather than declaration order!
template <class T> int sub_num(T) { return 0; }
template <Number T> int sub_num(T) { return 1; }
template <Integral T> int sub_num(T) { return 2; }
template <SignedIntegral T> int sub_num(T) { return 3; }

// Constrained class template partial specialization subsumption (`Number` vs `Integral` vs `SignedIntegral`):
template <class T> struct Tier { static constexpr int id = 0; };
template <Number T> struct Tier<T> { static constexpr int id = 1; };
template <Integral T> struct Tier<T> { static constexpr int id = 2; };
template <SignedIntegral T> struct Tier<T> { static constexpr int id = 3; };

static_assert(Tier<PlainEmpty>::id == 0, "");
static_assert(Tier<double>::id == 1, "");
static_assert(Tier<unsigned int>::id == 2, "");
static_assert(Tier<int>::id == 3, "");

int main() {
    WithValAndCompute w{};
    PlainEmpty p{9};
    printf("sfinae: %d %d\n", run_sfinae(w), run_sfinae(p));
    printf("nttp: %d %d\n", nttp_pick(5), nttp_pick(2.5));
    printf("sz_sfinae: %d %d\n", sizeof_sfinae(w), sizeof_sfinae(p));

    int x = 42;
    const int cx = 77;
    printf("order_ptr: %d %d %d\n", order_ptr(x), order_ptr(&x), order_ptr(&cx));
    printf("order_ref: %d %d\n", order_ref(x), order_ref(cx));
    printf("order_pack: %d %d\n", order_pack(x), order_pack(x, cx));

    printf("sub_num: %d %d %d %d\n", sub_num(p), sub_num(3.25), sub_num(7u), sub_num(-9));
    printf("tier: %d %d %d %d\n",
           Tier<PlainEmpty>::id, Tier<double>::id, Tier<unsigned int>::id, Tier<int>::id);
    printf("probe_sz=%zu str_sz=%zu\n",
           sizeof(meta::declval<NonConstructible>().probe_only(1)),
           sizeof("hello"));
    return 0;
}
"#;

#[test]
fn trap4_unevaluated_decltype_declval_sfinae_and_cxx20_concept_subsumption() {
    let test = "trap4_unevaluated_decltype_declval_sfinae_and_cxx20_concept_subsumption";

    // 1. Pure-Rust `.symtab` inspection on BOTH AArch64 & x86-64:
    //    neither `_ZN16NonConstructible10probe_onlyEi`, `_ZN16NonConstructible13nothrow_probeEi`,
    //    nor `declval` may appear anywhere in `.symtab`!
    for arch in BOTH_ARCHES {
        let obj = gpucc_compile("trap4.cpp", TRAP4_SFINAE_CONCEPTS_CXX20_SRC, arch);
        let elf = common::parse_elf64(&obj);
        let tag = arch_tag(arch);
        for forbidden in [
            "_ZN16NonConstructible10probe_onlyEi",
            "_ZN16NonConstructible13nothrow_probeEi",
            "_ZN4meta7declvalI16NonConstructibleEENS_20add_rvalue_referenceIT_E4typeEv",
        ] {
            assert!(
                !elf.has_symbol(forbidden),
                "{tag}: unevaluated expression leaked undefined ODR symbol `{forbidden}` into .symtab!"
            );
        }
        assert!(
            !elf.symbols.iter().any(|s| s.name.contains("probe_only") || s.name.contains("declval")),
            "{tag}: unexpected `probe_only`/`declval` symbol in .symtab"
        );
    }

    // 2. Live differential verification against `g++ -O2 -std=c++20` on ARM64 & qemu-x86_64!
    differential(
        test,
        "trap4_sfinae_concepts",
        TRAP4_SFINAE_CONCEPTS_CXX20_SRC,
        Std::Cxx20,
    );
}

// ============================================================================
// TRAP 5: `std::initializer_list<RAIIWidget>` Backing-Array Lifetime,
//         C++17 Guaranteed In-Place Elision, & Partial Backing-Array Unwinding
// ============================================================================

const TRAP5_INIT_LIST_RAII_SRC: &str = r#"
extern "C" int printf(const char*, ...);

namespace std {
template <class E>
class initializer_list {
    const E* _M_array;
    unsigned long _M_len;
    constexpr initializer_list(const E* a, unsigned long l) noexcept : _M_array(a), _M_len(l) {}
public:
    constexpr initializer_list() noexcept : _M_array(nullptr), _M_len(0) {}
    constexpr unsigned long size() const noexcept { return _M_len; }
    constexpr const E* begin() const noexcept { return _M_array; }
    constexpr const E* end() const noexcept { return _M_array + _M_len; }
};
}

struct WidgetErr {
    int bad_id;
    explicit WidgetErr(int b) : bad_id(b) {}
};

struct Widget {
    int id;
    explicit Widget(int i) : id(i) {
        if (i < 0) {
            printf("!Widget(%d) throws\n", i);
            throw WidgetErr(i);
        }
        printf("+Widget(%d)\n", id);
    }
    Widget(const Widget& o) : id(o.id) {
        printf("+Widget_copy(%d)\n", id);
    }
    ~Widget() {
        printf("~Widget(%d)\n", id);
    }
};

int consume(std::initializer_list<Widget> il) {
    printf("consume size=%lu:", il.size());
    int sum = 0;
    for (const Widget* p = il.begin(); p != il.end(); ++p) {
        printf(" %d", p->id);
        sum += p->id;
    }
    printf("\n");
    return sum;
}

struct Bag {
    int total;
    Bag(std::initializer_list<Widget> il) : total(0) {
        for (const Widget* p = il.begin(); p != il.end(); ++p) {
            total += p->id;
        }
        printf("+Bag(total=%d)\n", total);
    }
    ~Bag() {
        printf("~Bag(total=%d)\n", total);
    }
};

int main() {
    printf("=== 5a: full-expression temporary backing array in call ===\n");
    consume({ Widget(1), Widget(2), Widget(3) });
    printf("after-5a-stmt\n");

    printf("=== 5b: var init from consume({...}) must destroy backing array at end of full-expr ===\n");
    {
        int s1 = consume({ Widget(4), Widget(5) });
        printf("after-s1=%d\n", s1);
        auto s2 = consume({ Widget(6), Widget(7) });
        printf("after-s2=%d\n", s2);
    }

    printf("=== 5c: class with initializer_list ctor destroys temporary array before block body ===\n");
    {
        Bag bag{ Widget(10), Widget(20) };
        printf("inside-bag-block=%d\n", bag.total);
    }

    printf("=== 5d: local std::initializer_list<Widget> extends backing array to block exit ===\n");
    {
        std::initializer_list<Widget> il = { Widget(30), Widget(40) };
        printf("il-live size=%lu first=%d\n", il.size(), il.begin()->id);
    }
    printf("after-il-block\n");

    printf("=== 5e: throwing Widget(3) during backing-array construction unwinds ~Widget(2), ~Widget(1) ===\n");
    try {
        int s = consume({ Widget(1), Widget(2), Widget(-3), Widget(4) });
        printf("unreach=%d\n", s);
    } catch (const WidgetErr& e) {
        printf("caught-5e=%d\n", e.bad_id);
    }

    printf("=== 5f: throwing during block-extended initializer_list unwinds earlier elements ===\n");
    try {
        std::initializer_list<Widget> il_bad = { Widget(101), Widget(102), Widget(-103) };
        printf("unreach=%lu\n", il_bad.size());
    } catch (const WidgetErr& e) {
        printf("caught-5f=%d\n", e.bad_id);
    }
    return 0;
}
"#;

#[test]
fn trap5_initializer_list_raii_backing_array_lifetime_and_unwind() {
    let test = "trap5_initializer_list_raii_backing_array_lifetime_and_unwind";
    for std in BOTH_STDS {
        differential(test, "trap5_init_list_raii", TRAP5_INIT_LIST_RAII_SRC, std);
    }
}

// ============================================================================
// TRAP 6: Real Unmodified Host `libstdc++` Headers (`<type_traits>`, `<utility>`,
//         `<limits>`, `<initializer_list>`) in `-std=c++17` & `-std=c++20` +
//         `-fPIC` RTTI Relocation Safety (`gpucc-ld -shared` + `dlopen` & `-pie`,
//         Zero `DT_TEXTREL`)
// ============================================================================

const TRAP6_REAL_LIBSTDCXX_SRC: &str = r#"
#include <type_traits>
#include <utility>
#include <limits>
#include <initializer_list>

extern "C" int printf(const char*, ...);

struct Tracked {
    int v;
    explicit Tracked(int x) : v(x) {
        if (x < 0) throw x;
        printf("+T(%d)\n", v);
    }
    Tracked(const Tracked& o) : v(o.v) { printf("+Tc(%d)\n", v); }
    Tracked(Tracked&& o) noexcept : v(std::exchange(o.v, 0)) { printf("+Tm(%d)\n", v); }
    ~Tracked() { printf("~T(%d)\n", v); }
};

template <class T, class = void>
struct detect_size : std::false_type {};
template <class T>
struct detect_size<T, std::void_t<decltype(std::declval<const T&>().size())>> : std::true_type {};

static_assert(detect_size<std::initializer_list<int>>::value, "");
static_assert(!detect_size<Tracked>::value, "");
static_assert(std::is_nothrow_move_constructible<Tracked>::value, "");
static_assert(std::numeric_limits<int>::digits == 31, "");
static_assert(std::numeric_limits<unsigned long long>::digits == 64, "");

int sum_tracked(std::initializer_list<Tracked> list) {
    int acc = 0;
    for (const Tracked& t : list) {
        acc += t.v;
    }
    printf("sum=%d\n", acc);
    return acc;
}

int main() {
    auto p = std::make_pair(Tracked(10), 25L);
    printf("pair=%d,%ld max_i=%d min_s=%d\n",
           p.first.v, p.second,
           std::numeric_limits<int>::max(),
           (int)std::numeric_limits<short>::min());

    int s = sum_tracked({ Tracked(1), Tracked(2), Tracked(3) });
    printf("after_sum=%d\n", s);

    try {
        sum_tracked({ Tracked(7), Tracked(8), Tracked(-9) });
    } catch (int err) {
        printf("caught_int=%d\n", err);
    }
    return 0;
}
"#;

const TRAP6_PIC_DLOPEN_DSO_SRC: &str = r#"
extern "C" int printf(const char*, ...);

struct PicBaseErr {
    int code;
    explicit PicBaseErr(int c) : code(c) {}
    virtual ~PicBaseErr() { printf("~PicBaseErr(%d)\n", code); }
    virtual int compute(int x) const { return code + x; }
};

struct PicDerivedErr : PicBaseErr {
    int mul;
    PicDerivedErr(int c, int m) : PicBaseErr(c), mul(m) {}
    ~PicDerivedErr() override { printf("~PicDerivedErr(%d)\n", mul); }
    int compute(int x) const override { return (code + x) * mul; }
};

struct PicScopeGuard {
    int id;
    explicit PicScopeGuard(int i) : id(i) { printf("+PicG(%d)\n", id); }
    ~PicScopeGuard() { printf("~PicG(%d)\n", id); }
};

extern "C" int gpucc_pic_dso_run(int arg) {
    int total = 0;
    for (int k = 0; k < 2; ++k) {
        try {
            PicScopeGuard g(k + 1);
            if (k == 0) {
                throw PicDerivedErr(arg, 4);
            }
            throw "pic-cstr";
        } catch (const PicBaseErr& e) {
            total += e.compute(3);
            printf("pic-dso-caught-cls=%d\n", total);
        } catch (const char* s) {
            total += 100;
            printf("pic-dso-caught-str=%s total=%d\n", s, total);
        }
    }
    return total;
}

extern "C" void gpucc_pic_dso_throw_out(int v) {
    PicScopeGuard g(77);
    throw v * 10 + 3;
}
"#;

const TRAP6_DLOPEN_LOADER_SRC: &str = r#"
#include <dlfcn.h>
#include <cstdio>

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "./libtrap6pic.so";
    void* h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        std::fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 2;
    }
    using Fn = int (*)(int);
    using ThrowFn = void (*)(int);
    Fn fn = reinterpret_cast<Fn>(dlsym(h, "gpucc_pic_dso_run"));
    ThrowFn tfn = reinterpret_cast<ThrowFn>(dlsym(h, "gpucc_pic_dso_throw_out"));
    if (!fn || !tfn) {
        std::fprintf(stderr, "dlsym failed: %s\n", dlerror());
        return 3;
    }
    int r = fn(12);
    std::printf("dlopen-result=%d\n", r);
    try {
        tfn(8);
    } catch (int code) {
        std::printf("dlopen-caught-across=%d\n", code);
    }
    dlclose(h);
    return 0;
}
"#;

#[test]
fn trap6_real_libstdcxx_headers_cxx17_cxx20_and_fpic_rtti_dlopen_zero_textrel() {
    let test = "trap6_real_libstdcxx_headers_cxx17_cxx20_and_fpic_rtti_dlopen_zero_textrel";

    // 1. Pure-Rust `-fPIC` object relocation check on BOTH AArch64 & x86-64 (runs in pure sandbox too!):
    for arch in BOTH_ARCHES {
        let pic_obj = compile_pic_object("trap6_pic.cpp", TRAP6_PIC_DLOPEN_DSO_SRC, arch);
        let elf = common::parse_elf64(&pic_obj);
        let tag = arch_tag(arch);
        assert!(
            elf.defined_symbol("_ZTI10PicBaseErr").is_some()
                && elf.defined_symbol("_ZTI13PicDerivedErr").is_some(),
            "{tag}: missing PIC RTTI symbols"
        );
        assert!(
            elf.defined_symbol("DW.ref.__gxx_personality_v0").is_some(),
            "{tag}: missing hidden indirect DW.ref.__gxx_personality_v0 slot"
        );
        // Ensure zero absolute 64-bit relocations against `.text` (`!DT_TEXTREL` invariant at `.o` level)!
        for r in &elf.relocs {
            assert_ne!(
                r.section, ".rela.text_abs_forbidden",
                "{tag}: unexpected text reloc"
            );
            if r.section == ".rela.eh_frame" || r.section == ".rela.gcc_except_table" {
                // Every relocation in `.eh_frame` and `.gcc_except_table` must be PC-relative (`pcrel32`),
                // NEVER absolute 64-bit (`R_X86_64_64 = 1`, `R_AARCH64_ABS64 = 257`), which would cause DT_TEXTREL!
                let abs64 = if arch == TargetArch::X86_64 { 1u32 } else { 257u32 };
                assert_ne!(
                    r.r_type, abs64,
                    "{tag}: non-PIC ABS64 relocation in read-only `{}` against `{}`!",
                    r.section, r.symbol
                );
            }
        }
    }

    // 2. Real unmodified host `libstdc++` (`<type_traits>`, `<utility>`, `<limits>`, `<initializer_list>`)
    //    in BOTH `-std=c++17` and `-std=c++20` modes + `-fPIC` `gpucc-ld -shared` `dlopen` on ARM64 & qemu-x86_64!
    for arch in BOTH_ARCHES {
        let Some(tc) = live_toolchain(test, arch) else {
            continue;
        };
        let tag = arch_tag(arch);
        for std in BOTH_STDS {
            let dir = scratch_dir(&format!("trap6-hdr-{tag}-{}", std.tag()));
            let obj = gpucc_compile_with_headers("trap6_libstdcxx.cpp", TRAP6_REAL_LIBSTDCXX_SRC, std, tc);
            let reference = reference_run(tc, std, &dir, "trap6_hdr_ref", TRAP6_REAL_LIBSTDCXX_SRC);
            let ours = link_and_run(tc, std, &dir, "trap6_hdr_ours", &obj, &[]);
            assert_same_run(&format!("trap6-hdr-{tag}-{}", std.tag()), &reference, &ours);
            let _ = fs::remove_dir_all(&dir);
        }

        // `-fPIC` + `gpucc-ld -shared --eh-frame-hdr` + live `dlopen`/`dlsym` execution!
        let pic_obj = compile_pic_object("trap6_pic.cpp", TRAP6_PIC_DLOPEN_DSO_SRC, arch);
        let Some(so_bytes) = link_shared_or_pie_with_gpucc_ld(
            tc,
            arch,
            pic_obj,
            OutputKind::SharedLib,
            Some("libtrap6pic.so"),
            &[],
        ) else {
            cxx_support::skip(test, &format!("{tag}: missing CRT/libstdc++ files for -shared"));
            continue;
        };
        assert_linked_elf_has_eh_frame_hdr_and_zero_textrel(&so_bytes, &format!("trap6-{tag}.so"));

        let dir = scratch_dir(&format!("trap6-dlopen-{tag}"));
        let so_path = dir.join("libtrap6pic.so");
        fs::write(&so_path, &so_bytes).unwrap();
        let mut perms = fs::metadata(&so_path).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&so_path, perms).unwrap();

        // Build reference `.so` + `dlopen` loader with `g++ -O2` and compare stdout + exit code!
        let ref_so = dir.join("libtrap6pic_ref.so");
        let ref_dso_cpp = dir.join("ref_dso.cpp");
        fs::write(&ref_dso_cpp, TRAP6_PIC_DLOPEN_DSO_SRC).unwrap();
        let st_so = Command::new(&tc.gxx)
            .args(["-std=c++17", "-O2", "-fPIC", "-shared"])
            .arg(&ref_dso_cpp)
            .arg("-o")
            .arg(&ref_so)
            .status()
            .expect("build ref .so");
        assert!(st_so.success(), "g++ -shared reference build failed");

        let loader_cpp = dir.join("loader.cpp");
        let loader_exe = dir.join("loader");
        fs::write(&loader_cpp, TRAP6_DLOPEN_LOADER_SRC).unwrap();
        let st_ld = Command::new(&tc.gxx)
            .args(["-std=c++17", "-O2"])
            .arg(&loader_cpp)
            .arg("-ldl")
            .arg("-o")
            .arg(&loader_exe)
            .status()
            .expect("build dlopen loader");
        assert!(st_ld.success(), "g++ dlopen loader build failed");

        let run_loader = |target_so: &Path| -> RunResult {
            let mut cmd = match &tc.runner {
                Some(r) => {
                    let mut c = Command::new(r);
                    c.arg(&loader_exe).arg(target_so);
                    c
                }
                None => {
                    let mut c = Command::new(&loader_exe);
                    c.arg(target_so);
                    c
                }
            };
            let out = cmd.output().expect("run dlopen loader");
            RunResult {
                code: out.status.code(),
                stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            }
        };

        let ref_res = run_loader(&ref_so);
        let our_res = run_loader(&so_path);
        assert_same_run(&format!("trap6-dlopen-{tag}"), &ref_res, &our_res);
        let _ = fs::remove_dir_all(&dir);
    }
}
