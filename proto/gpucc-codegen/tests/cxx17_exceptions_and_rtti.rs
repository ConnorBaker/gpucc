//! Clean-Room Itanium C++ ABI Exceptions (`throw`, `try`/`catch`, RAII Stack Unwinding,
//! `.eh_frame` + `.gcc_except_table` LSDA, and `_ZTS*` / `_ZTI*` RTTI) Differential Test Suite.
//!
//! Covers:
//! 1. Hard invariant `std::mem::size_of::<gpucc_ir::mir::MirInst>() == 16` + pure-Rust sandbox
//!    verification of `.eh_frame` (`CIE` `"zPLR"` + per-function `FDE`s), `.gcc_except_table`
//!    (`ParsedLsda` call sites, action records, and `DW.ref._ZTI*` slots), and Itanium RTTI
//!    (`_ZTS*`, `_ZTI*` using `__class_type_info`, `__si_class_type_info`, and
//!    `__vmi_class_type_info`, plus external `_ZTIi` and `_ZTIPKc`) for BOTH `EM_AARCH64` and
//!    `EM_X86_64`!
//! 2. Differential live execution against `g++ -O2` across BOTH C++17 and C++20 on BOTH live
//!    ARM64 and `qemu-x86_64`:
//!    - Throwing & catching `int` and `const char*` (plus `const char* const&` and `?:` throw);
//!    - Throwing `DerivedError` across 4 nested function call frames and catching
//!      `const BaseError&` (polymorphic virtual dispatch `e.what()` / `e.severity()` + exact
//!      reverse-construction-order RAII local & subobject destruction across all unwound frames);
//!    - Non-zero base-offset `PolyOverPlainErr -> const PlainPayloadBase&` upcast during catch;
//!    - `catch (...)` + bare rethrow `throw;` (and non-const `catch (BaseError&)` mutation before
//!      `throw;`) caught by an outer handler;
//!    - Non-throwing path (`0` runtime landing-pad execution, exact normal RAII order).
//! 3. Bidirectional cross-TU unwinding between `gpucc-ir` and `g++ -O2` in both directions.
//! 4. End-to-end pure-Rust `gpucc-ld` (`--eh-frame-hdr -pie`) hosted linking against `libstdc++`
//!    + `libgcc_s` + `libgcc.a` (`g++ --print-file-name=libgcc.a` parent dir in `-L` for Nixpkgs
//!    split-store!) and live execution on BOTH ARM64 and `qemu-x86_64`!
//! 5. Real unmodified host `libstdc++` `<type_traits>` + `<utility>` preprocessed via
//!    `gpucc-preproc` and compiled/unwound via `gpucc-ir`.

mod common;
mod cxx_support;

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use cxx_support::{
    BOTH_ARCHES, LiveToolchain, RunResult, Std, arch_tag, assert_same_run, differential,
    differential_with_headers, gpucc_compile, link_and_run, live_toolchain, reference_run,
    reference_run_srcs, scratch_dir,
};
use gpucc_algebra::SequentialBackend;
use gpucc_codegen::{EmitOptions, emit_target_artifact_with_backend};
use gpucc_ehframe::cie_fde::SHT_X86_64_UNWIND;
use gpucc_ehframe::eh_frame_hdr::PT_GNU_EH_FRAME;
use gpucc_ehframe::lsda::ParsedLsda;
use gpucc_ehframe::parse_eh_frame;
use gpucc_fe::{
    compile_pipeline_for_target,
    itanium_mangle::{BuiltinType, MangleType, NameSegment, mangle_typeinfo, mangle_typeinfo_name},
};
use gpucc_ir::TargetArch;
use gpucc_ir::mir::MirInst;
use gpucc_ld::{InputSpec, LinkerConfig, MappedInput, OutputKind, link_input_specs};

const FIXTURE: &str = include_str!("cxx_fixtures/exceptions_and_rtti.cpp");
const HDR_FIXTURE: &str = include_str!("cxx_fixtures/exceptions_libstdcxx_headers.cpp");

const STB_WEAK: u8 = 2;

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

fn run_linked_exe(tc: &LiveToolchain, exe: &Path) -> RunResult {
    let mut cmd = match &tc.runner {
        Some(r) => {
            let mut c = Command::new(r);
            c.arg(exe);
            c
        }
        None => Command::new(exe),
    };
    let out = cmd.output().expect("execute gpucc-ld linked binary");
    RunResult {
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
    }
}

#[test]
fn mir_inst_16_byte_invariant_and_pure_sandbox_eh_sections() {
    assert_eq!(
        std::mem::size_of::<MirInst>(),
        16,
        "MirInst hard 16-byte columnar size invariant violated"
    );

    // Verify Itanium RTTI mangler helpers directly.
    assert_eq!(mangle_typeinfo(&MangleType::Builtin(BuiltinType::Int)), "_ZTIi");
    assert_eq!(
        mangle_typeinfo(&MangleType::Ptr(Box::new(MangleType::Const(Box::new(
            MangleType::Builtin(BuiltinType::Char)
        ))))),
        "_ZTIPKc"
    );
    let base_ty = MangleType::Named(vec![NameSegment::ident("BaseError")]);
    assert_eq!(mangle_typeinfo(&base_ty), "_ZTI9BaseError");
    assert_eq!(mangle_typeinfo_name(&base_ty), "_ZTS9BaseError");

    // Pure-Rust compilation & `.eh_frame` + `.gcc_except_table` + RTTI ELF64 verification for
    // BOTH `EM_AARCH64` and `EM_X86_64` (always executes, including under `GPUCC_PURE_SANDBOX=1`!).
    for arch in BOTH_ARCHES {
        let obj = gpucc_compile("exceptions_and_rtti.cpp", FIXTURE, arch);
        let elf = common::parse_elf64(&obj);
        let tag = arch_tag(arch);

        // 1. `.eh_frame` section header & decoded CIE / FDE records.
        let eh_sec = elf
            .section(".eh_frame")
            .unwrap_or_else(|| panic!("{tag}: missing `.eh_frame` section"));
        if arch == TargetArch::X86_64 {
            assert_eq!(eh_sec.sh_type, SHT_X86_64_UNWIND, "{tag}: expected SHT_X86_64_UNWIND");
        } else {
            assert_eq!(eh_sec.sh_type, 1, "{tag}: expected SHT_PROGBITS on AArch64");
        }
        let eh_bytes = &obj[eh_sec.offset..eh_sec.offset + eh_sec.size];
        let parsed_eh = parse_eh_frame(eh_bytes, 0, 1)
            .unwrap_or_else(|e| panic!("{tag}: failed to parse `.eh_frame`: {e}"));
        assert!(
            parsed_eh
                .cies
                .iter()
                .any(|c| c.lsda_encoding.is_some() && c.personality.is_some()),
            "{tag}: expected a `zPLR` CIE with personality + LSDA"
        );
        assert!(
            parsed_eh.fdes.len() >= 8,
            "{tag}: expected FDEs for every emitted host function, got {}",
            parsed_eh.fdes.len()
        );

        // 2. `.gcc_except_table` section & decoded first LSDA.
        let lsda_sec = elf
            .section(".gcc_except_table")
            .unwrap_or_else(|| panic!("{tag}: missing `.gcc_except_table` section"));
        let lsda_bytes = &obj[lsda_sec.offset..lsda_sec.offset + lsda_sec.size];
        assert!(!lsda_bytes.is_empty(), "{tag}: empty `.gcc_except_table`");
        let first_lsda = ParsedLsda::parse(lsda_bytes)
            .unwrap_or_else(|e| panic!("{tag}: failed to decode first LSDA: {e}"));
        assert!(
            first_lsda.call_sites.iter().any(|cs| cs.landing_pad != 0),
            "{tag}: expected non-zero landing pad in decoded LSDA"
        );
        assert!(
            elf.relocs
                .iter()
                .any(|r| r.section == ".rela.gcc_except_table" && r.symbol.starts_with("DW.ref._ZTI")),
            "{tag}: expected `DW.ref._ZTI*` indirect type-table relocations in `.rela.gcc_except_table`"
        );

        // 3. Defined weak class RTTI symbols (`_ZTS*` & `_ZTI*`) vs external fundamental `_ZTIi` / `_ZTIPKc`.
        for sym in [
            "_ZTS9BaseError",
            "_ZTI9BaseError",
            "_ZTS8MidError",
            "_ZTI8MidError",
            "_ZTS12DerivedError",
            "_ZTI12DerivedError",
            "_ZTS16PlainPayloadBase",
            "_ZTI16PlainPayloadBase",
            "_ZTS16PolyOverPlainErr",
            "_ZTI16PolyOverPlainErr",
        ] {
            let def = elf
                .defined_symbol(sym)
                .unwrap_or_else(|| panic!("{tag}: missing defined RTTI symbol `{sym}`"));
            assert_eq!(def.bind, STB_WEAK, "{tag}: `{sym}` must have STB_WEAK linkage");
        }
        assert_eq!(
            elf.relocs
                .iter()
                .any(|r| r.symbol == "_ZTVN10__cxxabiv117__class_type_infoE" && r.addend == 16),
            true,
            "{tag}: root class `_ZTI` must reference `_ZTVN10__cxxabiv117__class_type_infoE + 16`"
        );
        assert_eq!(
            elf.relocs
                .iter()
                .any(|r| r.symbol == "_ZTVN10__cxxabiv120__si_class_type_infoE" && r.addend == 16),
            true,
            "{tag}: single-inheritance `_ZTI` must reference `_ZTVN10__cxxabiv120__si_class_type_infoE + 16`"
        );
        assert_eq!(
            elf.relocs
                .iter()
                .any(|r| r.symbol == "_ZTVN10__cxxabiv121__vmi_class_type_infoE" && r.addend == 16),
            true,
            "{tag}: non-zero base-offset `_ZTI` must reference `_ZTVN10__cxxabiv121__vmi_class_type_infoE + 16`"
        );
        for fundamental in ["_ZTIi", "_ZTIPKc"] {
            assert!(
                elf.defined_symbol(fundamental).is_none() && elf.has_symbol(fundamental),
                "{tag}: fundamental `{fundamental}` must be an undefined extern resolved from libstdc++"
            );
        }

        // 4. Optional binutils `readelf --debug-dump=frames` zero-warning cross-check outside pure sandbox.
        if let Some(readelf) = common::host_tool("readelf") {
            let dir = scratch_dir(&format!("readelf-eh-{tag}"));
            let obj_path = dir.join("eh.o");
            fs::write(&obj_path, &obj).unwrap();
            let out = Command::new(readelf)
                .args(["--debug-dump=frames", "-W"])
                .arg(&obj_path)
                .output()
                .unwrap();
            let stderr = String::from_utf8_lossy(&out.stderr);
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(
                out.status.success() && stderr.is_empty() && !stdout.contains("Warning:"),
                "{tag}: readelf reported frame issues:\nstderr:\n{stderr}\nstdout:\n{stdout}"
            );
            let _ = fs::remove_dir_all(&dir);
        }
    }
}

#[test]
fn exceptions_rtti_and_4frame_raii_unwinding_match_gxx_o2() {
    let test = "exceptions_rtti_and_4frame_raii_unwinding_match_gxx_o2";
    differential(test, "exceptions_and_rtti", FIXTURE, Std::Cxx17);
    differential(test, "exceptions_and_rtti", FIXTURE, Std::Cxx20);
}

#[test]
fn cross_tu_bidirectional_unwinding_between_gpucc_and_gxx_o2() {
    let test = "cross_tu_bidirectional_unwinding_between_gpucc_and_gxx_o2";

    let shared_hdr = r#"
extern "C" int printf(const char*, ...);

struct CrossGuard {
    const char* where;
    int id;
    CrossGuard(const char* w, int i) : where(w), id(i) {
        printf("+%s(%d)\n", where, id);
    }
    ~CrossGuard() {
        printf("~%s(%d)\n", where, id);
    }
};

struct CrossBase {
    int code;
    explicit CrossBase(int c) : code(c) {}
    virtual ~CrossBase() { printf("~CrossBase(%d)\n", code); }
    virtual const char* origin() const { return "CrossBase"; }
};

struct CrossDerived : CrossBase {
    int payload;
    CrossDerived(int c, int p) : CrossBase(c), payload(p) {}
    ~CrossDerived() override { printf("~CrossDerived(%d)\n", payload); }
    const char* origin() const override { return "CrossDerived"; }
};

void gxx_throws_leaf(int trigger);
int gxx_middle_unwound(int trigger);
int gpucc_middle_unwound(int trigger);
int gpucc_catches_from_gxx(int trigger);
"#;

    let gpucc_tu = format!(
        r#"{shared_hdr}
int gpucc_middle_unwound(int trigger) {{
    CrossGuard g1("gpucc_mid", 10);
    CrossGuard g2("gpucc_mid", 20);
    gxx_throws_leaf(trigger);
    return 77;
}}

void gpucc_throws_leaf(int trigger) {{
    CrossGuard gl("gpucc_leaf", 30);
    if (trigger == 1) {{
        throw CrossDerived(88, 99);
    }}
}}

extern "C" void call_gpucc_throws_leaf(int trigger) {{
    gpucc_throws_leaf(trigger);
}}

int gpucc_catches_from_gxx(int trigger) {{
    try {{
        CrossGuard gt("gpucc_try", 40);
        return gxx_middle_unwound(trigger);
    }} catch (const CrossBase& e) {{
        printf("gpucc-caught origin=%s code=%d\n", e.origin(), e.code);
        return e.code + 1000;
    }}
}}
"#
    );

    let gxx_tu = format!(
        r#"{shared_hdr}
extern "C" void call_gpucc_throws_leaf(int trigger);

void gxx_throws_leaf(int trigger) {{
    CrossGuard gl("gxx_leaf", 1);
    if (trigger == 1) {{
        throw CrossDerived(55, 66);
    }}
}}

int gxx_middle_unwound(int trigger) {{
    CrossGuard gm1("gxx_mid", 2);
    CrossGuard gm2("gxx_mid", 3);
    call_gpucc_throws_leaf(trigger);
    return 42;
}}

int main() {{
    // Direction A: g++ throws -> unwinds through gpucc-ir middle frame -> g++ catches const CrossBase&!
    try {{
        int r = gpucc_middle_unwound(1);
        printf("unreach-A=%d\n", r);
    }} catch (const CrossBase& e) {{
        printf("gxx-caught origin=%s code=%d\n", e.origin(), e.code);
    }}

    // Direction B: gpucc-ir throws -> unwinds through g++ middle frame -> gpucc-ir catches const CrossBase&!
    int rb = gpucc_catches_from_gxx(1);
    printf("rb=%d\n", rb);

    // Direction C: non-throwing round-trip through both!
    printf("rc=%d\n", gpucc_catches_from_gxx(0));
    return 0;
}}
"#
    );

    for arch in BOTH_ARCHES {
        let obj = gpucc_compile("cross_gpucc.cpp", &gpucc_tu, arch);
        let Some(tc) = live_toolchain(test, arch) else {
            continue;
        };
        let tag = format!("cross-eh-{}", arch_tag(arch));
        let dir = scratch_dir(&tag);
        let reference = reference_run_srcs(
            tc,
            Std::Cxx17,
            &dir,
            "cross_eh",
            &[
                ("cross_gpucc.cpp", gpucc_tu.as_str()),
                ("cross_gxx.cpp", gxx_tu.as_str()),
            ],
        );
        let ours = link_and_run(
            tc,
            Std::Cxx17,
            &dir,
            "cross_eh",
            &obj,
            &[("cross_gxx.cpp", gxx_tu.as_str())],
        );
        assert_same_run(&tag, &reference, &ours);
        eprintln!(
            "[LIVE] {test}: {tag} bidirectional g++ <-> gpucc-ir unwind matches ({} bytes)",
            ours.stdout.len()
        );
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn gpucc_ld_eh_frame_hdr_live_unwind_against_libstdcxx_and_libgcc_s() {
    let test = "gpucc_ld_eh_frame_hdr_live_unwind_against_libstdcxx_and_libgcc_s";
    for arch in BOTH_ARCHES {
        let obj_bytes = compile_pic_object("exceptions_and_rtti.cpp", FIXTURE, arch);
        let Some(tc) = live_toolchain(test, arch) else {
            continue;
        };
        let tag = format!("gpucc-ld-eh-{}", arch_tag(arch));
        let ld_so_name = if arch == TargetArch::X86_64 {
            "ld-linux-x86-64.so.2"
        } else {
            "ld-linux-aarch64.so.1"
        };
        let (
            Some(scrt1),
            Some(crti),
            Some(crtbegin_s),
            Some(crtend_s),
            Some(crtn),
            Some(libstdcxx),
            Some(libgcc_s),
            Some(libgcc_a),
            Some(libc_so),
            Some(interp),
        ) = (
            gxx_print_file(tc, "Scrt1.o"),
            gxx_print_file(tc, "crti.o"),
            gxx_print_file(tc, "crtbeginS.o"),
            gxx_print_file(tc, "crtendS.o"),
            gxx_print_file(tc, "crtn.o"),
            gxx_print_file(tc, "libstdc++.so"),
            gxx_print_file(tc, "libgcc_s.so.1"),
            gxx_print_file(tc, "libgcc.a"),
            gxx_print_file(tc, "libc.so"),
            gxx_print_file(tc, ld_so_name),
        )
        else {
            cxx_support::skip(test, &format!("{tag}: missing CRT/libstdc++/libgcc files"));
            continue;
        };

        let dir = scratch_dir(&tag);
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

        let file_spec = |p: &Path| InputSpec {
            input: MappedInput::from_file(p).expect("map CRT/library file"),
            as_needed: None,
            whole_archive: false,
        };
        let specs = vec![
            file_spec(&scrt1),
            file_spec(&crti),
            file_spec(&crtbegin_s),
            InputSpec {
                input: MappedInput::from_vec("exceptions_pic.o", obj_bytes),
                as_needed: None,
                whole_archive: false,
            },
            file_spec(&libstdcxx),
            file_spec(&libgcc_s),
            file_spec(&libgcc_a),
            file_spec(&libc_so),
            file_spec(&crtend_s),
            file_spec(&crtn),
        ];

        let mut cfg = LinkerConfig::default();
        cfg.output_kind = OutputKind::PieExec;
        cfg.eh_frame_hdr = true;
        cfg.gc_sections = true;
        cfg.dynamic_linker = Some(interp.to_string_lossy().into_owned());
        cfg.search_dirs = search_dirs;
        cfg.rpaths = rpaths;

        let linked = link_input_specs(&specs, &cfg, true)
            .unwrap_or_else(|e| panic!("{tag}: gpucc-ld --eh-frame-hdr link failed: {e}"));

        // Verify `PT_GNU_EH_FRAME` program header and `.eh_frame_hdr` section in the linked PIE!
        let phoff = u64::from_le_bytes(linked.bytes[32..40].try_into().unwrap()) as usize;
        let phentsize = u16::from_le_bytes(linked.bytes[54..56].try_into().unwrap()) as usize;
        let phnum = u16::from_le_bytes(linked.bytes[56..58].try_into().unwrap()) as usize;
        let has_pt_gnu_eh_frame = (0..phnum).any(|i| {
            let off = phoff + i * phentsize;
            u32::from_le_bytes(linked.bytes[off..off + 4].try_into().unwrap()) == PT_GNU_EH_FRAME
        });
        assert!(
            has_pt_gnu_eh_frame,
            "{tag}: linked PIE is missing `PT_GNU_EH_FRAME`"
        );

        let exe_path = dir.join("exceptions_gpucc_ld");
        fs::write(&exe_path, &linked.bytes).unwrap();
        let mut perms = fs::metadata(&exe_path).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&exe_path, perms).unwrap();

        let reference = reference_run(tc, Std::Cxx17, &dir, "exceptions_ref", FIXTURE);
        let ours = run_linked_exe(tc, &exe_path);
        assert_same_run(&tag, &reference, &ours);
        eprintln!(
            "[LIVE] {test}: {tag} pure-Rust gpucc-ld --eh-frame-hdr PIE matches g++ -O2 ({} bytes)",
            ours.stdout.len()
        );
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn exceptions_with_real_libstdcxx_type_traits_and_utility_headers() {
    differential_with_headers(
        "exceptions_with_real_libstdcxx_type_traits_and_utility_headers",
        "exceptions_libstdcxx_headers",
        HDR_FIXTURE,
    );
}
