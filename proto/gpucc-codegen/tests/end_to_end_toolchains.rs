//! Hardware & Toolchain End-to-End Verification for `gpucc-ir`:
//! 1. Cross-Module Radix-Deduplicated C++ Template Monomorphization across 5 TUs.
//! 2. NVIDIA `ptxas -arch=sm_90` validation producing a real `sm_90` cubin ELF from `.cu` source.
//! 3. Native `EM_AARCH64` ELF64 `.o` linking & execution on this ARM64 host via `gcc` from `$PATH`
//!    (testing structs laid out by Pass 4 `AffineAlign`, `while` loops, extern `R_AARCH64_CALL26`
//!    callbacks, `.rodata` global relocations, left-associative/unary expressions, and templates).
//! 4. `EM_X86_64` ELF64 `.o` validation via `readelf -h -s -r` from `$PATH`.
//! 5. End-to-end emission of AArch64 and x86-64 ELF64 objects and PTX.

mod common;

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use crate::common::compile_to_target;
use gpucc_algebra::{ParallelCpuBackend, SequentialBackend};
use gpucc_codegen::emit_target_artifact;
use gpucc_fe::compile_pipeline;
use gpucc_ir::TargetArch;

const PTXAS_BIN_FALLBACK: &str =
    "/nix/store/2gg9bplwmbxjpd7fzy1bsrw9p29di8g1-cuda13.5-cuda_nvcc-13.5.37/bin/ptxas";

/// NVIDIA `ptxas` from `PATH` or the pinned Nix store path; `None` inside pure Nix sandboxes
/// (`GPUCC_PURE_SANDBOX`), where only the pure-Rust PTX text assertions run.
fn find_ptxas() -> Option<PathBuf> {
    common::try_resolve_tool("ptxas", PTXAS_BIN_FALLBACK)
}

/// Per-test scratch directory under the platform temp dir (`$TMPDIR` inside a Nix sandbox).
fn scratch_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gpucc-ir-verify-{}-{}", std::process::id(), name));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Shared heterogeneous `.cu` template + device helper + `__global__` GPU kernel + host functions!
const HETEROGENEOUS_SHARED_HEADER_AND_KERNEL: &str = r#"
struct MixedRecord {
    char tag;
    int a;
    char mid;
    long b;
    int tail;
};

extern int host_callback(int x);

template<typename T>
__host__ __device__ T scale_add(T a, T x, T y) {
    return a * x + y;
}

__device__ float clamp_nonneg(float v) {
    if (v < 0.0f) {
        return 0.0f;
    }
    return v;
}

__global__ void saxpy_clamp_kernel(int n, float alpha, const float* x, const float* y, float* out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float raw = scale_add<float>(alpha, x[idx], y[idx]);
        out[idx] = clamp_nonneg(raw);
    }
}

__global__ void strided_vecadd_kernel(int n, const int* a, const int* b, int* out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int i = tid;
    while (i < n) {
        out[i] = scale_add<int>(1, a[i], b[i]);
        i += stride;
    }
}

int eval_struct_and_exprs(struct MixedRecord* rec, int a, int b, int c) {
    /* Verify Pass 4 AffineAlign offsets match GCC AAPCS64 layout AND
       Pass 3 ANSV left-associativity (`10 - 3 - 2 == 5`) + unary/binary (`-(a + b) * -c`)! */
    int left_assoc = 10 - 3 - 2;
    int unary_mix = -(a + b) * -c + (-a - -b);
    int struct_sum = (int)rec->tag + rec->a + (int)rec->mid + (int)rec->b + rec->tail;
    return left_assoc + unary_mix + struct_sum;
}

int eval_loop_and_calls(int n, int step) {
    int acc = 0;
    int i = 0;
    while (i < n) {
        int tmp = (i * 4) + 2;
        acc = acc + step + (tmp - tmp);
        i = i + 1;
    }
    /* Two consecutive external calls: first return value & `n` cross a `bl` call! */
    int cb = host_callback(acc) + host_callback(n);
    return cb;
}

int read_rodata_magic(int idx) {
    const char* banner = "GPUCC_FLAT_MLIR";
    return (int)banner[idx];
}
"#;

#[test]
fn cross_module_5_tu_template_monomorphization_deduplication() {
    let tu1 = HETEROGENEOUS_SHARED_HEADER_AND_KERNEL;
    let tu2 = r#"
        template<typename T>
        __host__ __device__ T scale_add(T a, T x, T y) { return a * x + y; }
        int tu2_fn(int x) { return scale_add<int>(2, x, 5); }
    "#;
    let tu3 = r#"
        template<typename T>
        __host__ __device__ T scale_add(T a, T x, T y) { return a * x + y; }
        int tu3_fn(int x) { return scale_add(3, x, 7); }
    "#;
    let tu4 = r#"
        template<typename T>
        __host__ __device__ T scale_add(T a, T x, T y) { return a * x + y; }
        long tu4_fn(long x) { return scale_add<long>(4, x, 9); }
    "#;
    let tu5 = r#"
        template<typename T>
        __host__ __device__ T scale_add(T a, T x, T y) { return a * x + y; }
        int tu5_fn(int x, long y) { return scale_add<int>(5, x, 1) + (int)scale_add<long>(2, y, 3); }
    "#;

    let batch = [
        ("tu1.cu", tu1),
        ("tu2.cu", tu2),
        ("tu3.cu", tu3),
        ("tu4.cu", tu4),
        ("tu5.cu", tu5),
    ];

    let par = ParallelCpuBackend::with_threads(4);
    let pipeline_par = compile_pipeline(&batch, &par).expect("5-TU batch compiled");
    let pipeline_seq = compile_pipeline(&batch, &SequentialBackend).unwrap();

    // 7 call sites across 5 TUs (`float` in saxpy, `int` in vecadd, tu2, tu3, tu5, `long` in tu4, tu5),
    // but ONLY 3 unique `(TemplateId, TypeArg)` instantiations: `i32`, `i64`, `f32`!
    let specializations = |mir: &gpucc_ir::mir::MirModule| {
        let mut calls = Vec::new();
        let mut defs = Vec::new();
        for f in &mir.funcs {
            if f.name.contains("scale_add") {
                defs.push(f.name.clone());
            }
            for inst in &f.insts {
                if inst.op == gpucc_ir::mir::MirOp::Call {
                    let callee = &f.call_symbols[inst.src0 as usize];
                    if callee.contains("scale_add") {
                        calls.push(callee.clone());
                    }
                }
            }
        }
        assert_eq!(calls.len(), 7);
        assert_eq!(defs.len(), 3);
        use gpucc_ir::mir::MirType::{F32, I32, I64};
        for (ty, count) in [(F32, 1), (I64, 2), (I32, 4)] {
            let f = mir
                .funcs
                .iter()
                .find(|f| f.name.contains("scale_add") && f.ret_ty == ty)
                .unwrap_or_else(|| panic!("missing specialization for {ty:?}"));
            assert_eq!(f.param_tys, [ty; 3]);
            assert_eq!(calls.iter().filter(|c| **c == f.name).count(), count);
        }
        (defs, calls)
    };
    assert_eq!(
        specializations(&pipeline_par.mir),
        specializations(&pipeline_seq.mir)
    );

    let pipeline_par = pipeline_par.into_mir_pipeline();
    let pipeline_seq = pipeline_seq.into_mir_pipeline();
    // Bit-for-bit identical target emissions between ParallelCpuBackend and SequentialBackend!
    for target in [TargetArch::AArch64, TargetArch::X86_64, TargetArch::Ptx] {
        let b_par = emit_target_artifact(&pipeline_par, target).unwrap();
        let b_seq = emit_target_artifact(&pipeline_seq, target).unwrap();
        assert_eq!(b_par, b_seq, "parallel vs sequential codegen mismatch on {target:?}");
    }
}

#[test]
fn verify_ptx_with_real_nvidia_ptxas_sm90() {
    let dir = scratch_dir("ptxas");
    let ptx_bytes = compile_to_target(
        &[("kernel.cu", HETEROGENEOUS_SHARED_HEADER_AND_KERNEL)],
        TargetArch::Ptx,
        &ParallelCpuBackend::with_threads(4),
    )
    .expect("PTX codegen succeeded");

    let ptx_text = String::from_utf8(ptx_bytes).unwrap();
    assert!(ptx_text.contains(".version 8.0"));
    assert!(ptx_text.contains(".target sm_90"));
    assert!(ptx_text.contains(".visible .entry saxpy_clamp_kernel("));
    assert!(ptx_text.contains(".visible .entry strided_vecadd_kernel("));
    assert!(ptx_text.contains(".visible .func (.param .f32 scale_add__f32_retval) scale_add__f32("));

    if let Some(ptxas) = find_ptxas() {
        let ptx_path = dir.join("kernel.ptx");
        let cubin_path = dir.join("kernel.cubin");
        fs::write(&ptx_path, &ptx_text).unwrap();

        let output = Command::new(ptxas)
            .arg("-arch=sm_90")
            .arg("-v")
            .arg(&ptx_path)
            .arg("-o")
            .arg(&cubin_path)
            .output()
            .expect("failed to invoke NVIDIA ptxas");

        assert!(
            output.status.success(),
            "ptxas failed!\nPTX:\n{ptx_text}\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );

        let cubin = fs::read(&cubin_path).expect("cubin file created");
        assert!(cubin.len() > 256, "cubin unexpectedly small: {} B", cubin.len());
        assert_eq!(&cubin[0..4], b"\x7fELF", "cubin must be a valid NVIDIA ELF binary");
    }
}

#[test]
fn verify_aarch64_elf_native_link_and_run_via_gcc() {
    let dir = scratch_dir("aarch64");
    let tu2 = r#"
        template<typename T>
        __host__ __device__ T scale_add(T a, T x, T y) { return a * x + y; }

        int cross_tu_entry(int x, long y, float f) {
            int r1 = scale_add<int>(3, x, 4);
            long r2 = scale_add<long>(2, y, 10);
            float rf = scale_add<float>(2.5f, f, 1.0f);
            return r1 + (int)r2 + (int)rf;
        }
    "#;

    let batch = [
        ("tu1.cu", HETEROGENEOUS_SHARED_HEADER_AND_KERNEL),
        ("tu2.cu", tu2),
    ];
    let obj_bytes = compile_to_target(&batch, TargetArch::AArch64, &ParallelCpuBackend::default())
        .expect("AArch64 ELF64 emission succeeded");

    let obj_path = dir.join("gpucc_host_aarch64.o");
    fs::write(&obj_path, &obj_bytes).unwrap();

    // Link with a real `gcc` (from `$PATH`) C harness on this ARM64 host and run it!
    let driver_c = r#"
#include <stdio.h>
#include <stdint.h>

struct MixedRecord {
    signed char tag;
    int a;
    signed char mid;
    long b;
    int tail;
};

int host_callback(int x) {
    return x * 10 + 7;
}

extern int eval_struct_and_exprs(struct MixedRecord* rec, int a, int b, int c);
extern int eval_loop_and_calls(int n, int step);
extern int read_rodata_magic(int idx);
extern int cross_tu_entry(int x, long y, float f);

int main(void) {
    struct MixedRecord r;
    r.tag = 2;
    r.a = 100;
    r.mid = 3;
    r.b = 1000L;
    r.tail = 50;
    /* struct_sum = 2 + 100 + 3 + 1000 + 50 = 1155
       left_assoc = 10 - 3 - 2 = 5
       a=3, b=4, c=5 -> unary_mix = -(7)*(-5) + (-3 - -4) = 35 + 1 = 36
       expected = 5 + 36 + 1155 = 1196 */
    int v1 = eval_struct_and_exprs(&r, 3, 4, 5);
    if (v1 != 1196) {
        fprintf(stderr, "eval_struct_and_exprs mismatch: got %d, expected 1196\n", v1);
        return 11;
    }

    /* n=6, step=4 -> acc = 24
       cb = (24 * 10 + 7) + (6 * 10 + 7) = 247 + 67 = 314 */
    int v2 = eval_loop_and_calls(6, 4);
    if (v2 != 314) {
        fprintf(stderr, "eval_loop_and_calls mismatch: got %d, expected 314\n", v2);
        return 12;
    }

    /* "GPUCC_FLAT_MLIR"[6] == 'F' (70) */
    int v3 = read_rodata_magic(6);
    if (v3 != (int)'F') {
        fprintf(stderr, "read_rodata_magic mismatch: got %d, expected %d\n", v3, (int)'F');
        return 13;
    }

    /* r1 = 3*5 + 4 = 19; r2 = 2*20 + 10 = 50; rf = 2.5*4.0 + 1.0 = 11.0 -> 19 + 50 + 11 = 80 */
    int v4 = cross_tu_entry(5, 20L, 4.0f);
    if (v4 != 80) {
        fprintf(stderr, "cross_tu_entry mismatch: got %d, expected 80\n", v4);
        return 14;
    }

    printf("AARCH64_HARDWARE_OK v1=%d v2=%d v3=%c v4=%d\n", v1, v2, v3, v4);
    return 0;
}
"#;
    let driver_path = dir.join("driver.c");
    let exe_path = dir.join("verify_aarch64_bin");
    fs::write(&driver_path, driver_c).unwrap();

    // Native link + run needs the host `gcc` (absent in pure Nix sandboxes).
    let Some(gcc) = common::native_aarch64_gcc() else {
        common::skip_note(
            "verify_aarch64_elf_native_link_and_run_via_gcc",
            "no native AArch64 gcc (pure sandbox?) - skipped link + run",
        );
        return;
    };
    let link_out = Command::new(&gcc)
        .arg("-Wall")
        .arg("-Wextra")
        .arg(&driver_path)
        .arg(&obj_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .expect("failed to run `gcc` from $PATH");

    assert!(
        link_out.status.success(),
        "gcc linking failed!\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&link_out.stdout),
        String::from_utf8_lossy(&link_out.stderr)
    );

    let run_out = Command::new(&exe_path)
        .output()
        .expect("failed to run linked AArch64 binary");
    let stdout = String::from_utf8_lossy(&run_out.stdout);
    assert!(
        run_out.status.success(),
        "AArch64 execution failed (code {:?}):\nstdout: {stdout}\nstderr: {}",
        run_out.status.code(),
        String::from_utf8_lossy(&run_out.stderr)
    );
    assert!(stdout.contains("AARCH64_HARDWARE_OK v1=1196 v2=314 v3=F v4=80"));
}

#[test]
fn verify_aarch64_register_spilling_across_loops_and_freestanding_svc() {
    use gpucc_codegen::codegen_aarch64::emit_aarch64_elf_with_options;

    let dir = scratch_dir("aarch64_spill_svc");
    // 22 simultaneously live variables (>17 available AArch64 GPRs) live across a loop AND an external call!
    let spill_src = r#"
        int step_fn(int k) {
            return k + 1;
        }

        int main(void) {
            int v0 = 1;  int v1 = 2;  int v2 = 3;  int v3 = 4;  int v4 = 5;
            int v5 = 6;  int v6 = 7;  int v7 = 8;  int v8 = 9;  int v9 = 10;
            int v10 = 1; int v11 = 1; int v12 = 1; int v13 = 1; int v14 = 1;
            int v15 = 1; int v16 = 1; int v17 = 1; int v18 = 1; int v19 = 1;

            int acc = 0;
            for (int i = 0; i < 3; i++) {
                acc += step_fn(i);
            }
            /* sum(v0..v9) = 55, sum(v10..v19) = 10, acc = 1+2+3 = 6 -> 55 + 10 + 6 = 71 */
            int total = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9
                      + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19
                      + acc;
            return total;
        }
    "#;

    let pipeline =
        compile_pipeline(&[("spill.c", spill_src)], &ParallelCpuBackend::with_threads(4)).unwrap()
        .into_mir_pipeline();
    let elf_bytes = emit_aarch64_elf_with_options(&pipeline.split.host, true).unwrap();
    let obj_path = dir.join("freestanding.o");
    let exe_path = dir.join("freestanding_bin");
    fs::write(&obj_path, &elf_bytes).unwrap();

    // Link freestanding (`-nostdlib`) using our emitted `_start` + `svc #0` syscall exit!
    // Native link + run needs the host `gcc` (absent in pure Nix sandboxes).
    let Some(gcc) = common::native_aarch64_gcc() else {
        common::skip_note(
            "verify_aarch64_register_spilling_across_loops_and_freestanding_svc",
            "no native AArch64 gcc (pure sandbox?) - skipped link + run",
        );
        return;
    };
    let link_out = Command::new(&gcc)
        .arg("-nostdlib")
        .arg(&obj_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .expect("failed to link freestanding AArch64 binary");
    assert!(
        link_out.status.success(),
        "freestanding link failed: {}",
        String::from_utf8_lossy(&link_out.stderr)
    );

    let run_out = Command::new(&exe_path)
        .output()
        .expect("failed to execute freestanding binary");
    assert_eq!(
        run_out.status.code(),
        Some(71),
        "expected freestanding exit status 71 from `svc #0`"
    );
}

#[test]
fn verify_multi_target_artifacts_and_x86_64_elf_with_readelf() {
    let dir = scratch_dir("multi_target");
    let x86_obj_path = dir.join("sample_x86_64.o");
    let sources = [("sample.cu", HETEROGENEOUS_SHARED_HEADER_AND_KERNEL)];
    let x86 = common::compile_parallel(&sources, TargetArch::X86_64).unwrap();
    let arm = common::compile_parallel(&sources, TargetArch::AArch64).unwrap();
    let ptx = common::compile_parallel(&sources, TargetArch::Ptx).unwrap();
    assert_eq!(common::parse_elf64(&arm).e_machine, common::EM_AARCH64);
    assert!(std::str::from_utf8(&ptx).unwrap().contains(".entry"));
    fs::write(&x86_obj_path, &x86).unwrap();

    const EXPECTED_SYMS: [&str; 6] = [
        "eval_struct_and_exprs",
        "eval_loop_and_calls",
        "read_rodata_magic",
        "scale_add__i32",
        "scale_add__f32",
        "host_callback",
    ];

    // Pure-Rust ELF validation (always runs, including inside pure Nix sandboxes).
    let x86_elf = common::parse_elf64(&x86);
    assert_eq!(x86_elf.e_type, common::ET_REL, "expected ET_REL");
    assert_eq!(x86_elf.e_machine, common::EM_X86_64, "expected EM_X86_64");
    assert!(
        x86_elf.has_reloc_type(common::R_X86_64_PLT32),
        "missing R_X86_64_PLT32 call relocation"
    );
    assert!(
        x86_elf.has_reloc_type(common::R_X86_64_PC32),
        "missing R_X86_64_PC32 .rodata relocation"
    );
    for sym in EXPECTED_SYMS {
        assert!(x86_elf.has_symbol(sym), "expected symbol `{sym}` in x86_64 symtab");
    }

    // Cross-check via binutils `readelf -h -s -r` when the host provides it.
    let Some(readelf) = common::host_tool("readelf") else {
        common::skip_note(
            "verify_multi_target_artifacts_and_x86_64_elf_with_readelf",
            "readelf unavailable (pure sandbox?) - binutils cross-check skipped",
        );
        return;
    };
    let readelf_out = Command::new(readelf)
        .arg("-h")
        .arg("-s")
        .arg("-r")
        .arg(&x86_obj_path)
        .output()
        .expect("failed to run readelf");

    assert!(readelf_out.status.success());
    let report = String::from_utf8_lossy(&readelf_out.stdout);
    assert!(report.contains("ELF64"), "missing ELF64 in readelf:\n{report}");
    assert!(
        report.contains("REL (Relocatable file)"),
        "missing ET_REL in readelf:\n{report}"
    );
    assert!(
        report.contains("Advanced Micro Devices X86-64"),
        "missing EM_X86_64 in readelf:\n{report}"
    );
    assert!(
        report.contains("R_X86_64_PLT32"),
        "missing R_X86_64_PLT32 call relocation:\n{report}"
    );
    assert!(
        report.contains("R_X86_64_PC32"),
        "missing R_X86_64_PC32 .rodata relocation:\n{report}"
    );
    for sym in EXPECTED_SYMS {
        assert!(
            report.contains(sym),
            "expected symbol `{sym}` in x86_64 symtab:\n{report}"
        );
    }
}
