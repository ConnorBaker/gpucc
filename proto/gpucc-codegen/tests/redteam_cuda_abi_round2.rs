//! Red-Team round 2 regressions for the CUDA runtime ABI track.
//!
//! - `[CRITICAL]-1` by-value `struct` call arguments (AAPCS64, SysV x86-64, PTX `.param .b8[]`),
//! - `[CRITICAL]-2` address-of `&arr[i]`, `&s.f`, `&p->f`, `&*p`,
//! - `[HIGH]-1` `&kernel` / `kernel` function-pointer decay + `cudaFuncGetAttributes`,
//!   `cudaLaunchKernel`, `cudaStream*` prototypes,
//! - `[HIGH]-2/3` pure-sandbox-safe external tool probing,
//! - `[MEDIUM]-1` `STB_LOCAL` non-RDC `__constant__` host shadows and module-local
//!   `static __global__` `.entry` kernels,
//! - `[MEDIUM]-2` unsigned 32-bit widening and `unsigned -> float` conversion.
//!
//! Every test runs its pure-Rust MIR / PTX / ELF assertions unconditionally; native `gcc` runs and
//! live NVIDIA GB10 executions are skipped (with a note) when `common` reports them unavailable.

mod common;

use std::fs;
use std::mem::size_of;
use std::path::Path;

use common::{
    LiveGb10, R_AARCH64_CALL26, R_X86_64_PLT32, STB_GLOBAL, STB_LOCAL, assemble_ptx_with,
    gcc_link_and_run, link_cudart_and_run, parse_elf64, scratch_dir, skip_note,
};
use gpucc_algebra::ParallelCpuBackend;
use gpucc_codegen::codegen_ptx::{emit_ptx_module_with_arch, ptx_version_for_arch};
use gpucc_codegen::{emit_cuda_host_elf, emit_target_artifact};
use gpucc_driver::{FatbinImage, HostElfArch, build_fatbin_container, device_link_rdc_elf_objects};
use gpucc_fe::compile_pipeline;
use gpucc_ir::cuda_abi::{
    CudaAbiConfig, DEFAULT_FATBIN_WRAPPER_SYMBOL, deterministic_cuda_module_id,
};
use gpucc_ir::mir::{MirFunc, MirInst, MirModule, MirOp};
use gpucc_ir::{MirPipeline, TargetArch};

fn mir_func<'a>(m: &'a MirModule, name: &str) -> &'a MirFunc {
    m.funcs
        .iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("MIR function `{name}` not found"))
}

fn count_op(f: &MirFunc, op: MirOp) -> usize {
    f.insts.iter().filter(|i| i.op == op).count()
}

fn struct_arg_layouts(f: &MirFunc) -> Vec<(u32, u32)> {
    f.insts
        .iter()
        .filter(|i| i.op == MirOp::CallArgStruct)
        .map(MirInst::call_arg_struct_layout)
        .collect()
}

/// Compile one `.cu` TU, assemble its `sm_121` cubin with `ptxas`, and emit the unified
/// `EM_AARCH64` host object embedding that fatbin (non-RDC, `.init_array` registration).
fn build_live_cuda_object(
    live: &LiveGb10,
    dir: &Path,
    tu_name: &str,
    pipeline: &MirPipeline,
    ptx: &str,
) -> std::path::PathBuf {
    let stem = tu_name.trim_end_matches(".cu");
    let cubin = assemble_ptx_with(&live.ptxas, dir, stem, ptx, "sm_121", false);
    let (_, ptx_maj, ptx_min) = ptx_version_for_arch("sm_121");
    let fatbin = build_fatbin_container(
        &[
            FatbinImage::cubin(121, cubin),
            FatbinImage::ptx(121, ptx_maj, ptx_min, ptx.as_bytes()),
        ],
        true,
    )
    .expect("build sm_121 fatbin");
    let cfg = CudaAbiConfig {
        module_id: deterministic_cuda_module_id(tu_name),
        embedded_fatbin_bytes: Some(fatbin),
        ..CudaAbiConfig::default()
    };
    let obj = emit_cuda_host_elf(
        pipeline,
        TargetArch::AArch64,
        &cfg,
        false,
        &ParallelCpuBackend::with_threads(2),
    )
    .expect("emit AArch64 CUDA host object");
    let obj_path = dir.join(format!("{stem}.o"));
    fs::write(&obj_path, obj).unwrap();
    obj_path
}

#[test]
fn mir_inst_stays_16_bytes_with_call_arg_struct() {
    assert_eq!(size_of::<MirInst>(), 16, "MirInst must remain strictly 16 bytes");
    let inst = MirInst::call_arg_struct(7, 3, 24, 8);
    assert_eq!(inst.op, MirOp::CallArgStruct);
    assert_eq!(inst.aux, 3);
    assert_eq!(inst.src0, 7);
    assert_eq!(inst.call_arg_struct_layout(), (24, 8));
    assert_eq!(MirInst::call_arg_struct(1, 0, 12, 4).call_arg_struct_layout(), (12, 4));
    assert_eq!(MirInst::call_arg_struct(1, 0, 1, 1).call_arg_struct_layout(), (1, 1));
}

#[test]
fn high2_3_pure_sandbox_probes_never_resolve_external_tools() {
    if common::pure_sandbox() {
        assert!(common::try_ptxas().is_none());
        assert!(common::try_nvlink().is_none());
        assert!(common::host_tool("gcc").is_none());
        assert!(common::host_tool("readelf").is_none());
        assert!(common::native_aarch64_gcc().is_none());
        assert!(common::live_gb10().is_none());
    } else {
        // Outside the sandbox a missing tool is still `None`, never a panic.
        assert!(common::try_resolve_tool("gpucc-no-such-tool", "/nonexistent/bin/tool").is_none());
        assert!(common::host_tool("gpucc-no-such-tool").is_none());
    }
}

// ---------------------------------------------------------------------------------------------
// [CRITICAL]-1 host: by-value struct arguments (AAPCS64 natively executed, SysV emitted).
// ---------------------------------------------------------------------------------------------

const HOST_STRUCT_ARGS_SRC: &str = r#"
struct Pair { int x; long y; };
struct Tri { int a; int b; int c; };
struct Big { long a; long b; long c; };
struct Small { char t; };

/* Defined by the gcc-compiled harness: exercises OUR caller -> SYSTEM callee. */
long gcc_take_pair(int a, struct Pair p, int b);
long gcc_take_tri(struct Tri t, long k);
long gcc_take_big(long pre, struct Big g, long post);
long gcc_take_many(long a0, long a1, long a2, long a3, long a4, long a5, long a6,
                   struct Pair p, struct Pair q, long tail);

/* Called by the gcc-compiled harness: exercises SYSTEM caller -> OUR callee. */
long take_pair(int a, struct Pair p, int b) { return a * 1000000 + p.x * 1000 + p.y * 10 + b; }
long take_tri(struct Tri t, long k) { return t.a * 10000 + t.b * 100 + t.c + k; }
long take_big(long pre, struct Big g, long post) {
    return pre + g.a * 100 + g.b * 10 + g.c + post * 1000;
}
long take_small(struct Small s, int z) { return s.t * 10 + z; }
/* 7 leading GPR args: on AAPCS64 `p` no longer fits x7 alone -> whole struct on the stack. */
long take_many(long a0, long a1, long a2, long a3, long a4, long a5, long a6,
               struct Pair p, struct Pair q, long tail) {
    return a0 + a1 + a2 + a3 + a4 + a5 + a6 + p.x * 100 + p.y * 1000 + q.x * 10000
        + q.y * 100000 + tail * 1000000;
}

long call_pair(void) {
    struct Pair p;
    p.x = 7; p.y = 12;
    return take_pair(3, p, 9) + gcc_take_pair(3, p, 9);
}
long call_tri(void) {
    struct Tri t;
    t.a = 1; t.b = 2; t.c = 3;
    return take_tri(t, 5) + gcc_take_tri(t, 5);
}
long call_big(void) {
    struct Big g;
    g.a = 4; g.b = 5; g.c = 6;
    long r = take_big(1, g, 2) + gcc_take_big(1, g, 2);
    /* By-value: a callee mutating its copy must not be visible here. */
    return r + g.a;
}
long call_small(void) {
    struct Small s;
    s.t = 4;
    return take_small(s, 2);
}
long call_many(void) {
    struct Pair p;
    struct Pair q;
    p.x = 1; p.y = 2; q.x = 3; q.y = 4;
    return take_many(1, 1, 1, 1, 1, 1, 1, p, q, 5) + gcc_take_many(1, 1, 1, 1, 1, 1, 1, p, q, 5);
}
/* Argument expressions with their own calls / division must not clobber staged ABI registers. */
long call_nested(long n) {
    struct Pair p;
    p.x = 2; p.y = n;
    return take_pair(call_small() % 10, p, (int)(n / 3));
}
"#;

const HOST_STRUCT_ARGS_HARNESS: &str = r#"
#include <stdio.h>
struct Pair { int x; long y; };
struct Tri { int a; int b; int c; };
struct Big { long a; long b; long c; };
struct Small { char t; };
long take_pair(int a, struct Pair p, int b);
long take_tri(struct Tri t, long k);
long take_big(long pre, struct Big g, long post);
long take_small(struct Small s, int z);
long take_many(long a0, long a1, long a2, long a3, long a4, long a5, long a6,
               struct Pair p, struct Pair q, long tail);
long call_pair(void); long call_tri(void); long call_big(void); long call_small(void);
long call_many(void); long call_nested(long n);

long gcc_take_pair(int a, struct Pair p, int b) { return a * 1000000L + p.x * 1000 + p.y * 10 + b; }
long gcc_take_tri(struct Tri t, long k) { return t.a * 10000 + t.b * 100 + t.c + k; }
long gcc_take_big(long pre, struct Big g, long post) {
    long r = pre + g.a * 100 + g.b * 10 + g.c + post * 1000;
    g.a = -999; /* must only touch the callee's copy */
    return r;
}
long gcc_take_many(long a0, long a1, long a2, long a3, long a4, long a5, long a6,
                   struct Pair p, struct Pair q, long tail) {
    return a0 + a1 + a2 + a3 + a4 + a5 + a6 + p.x * 100 + p.y * 1000 + q.x * 10000
        + q.y * 100000 + tail * 1000000;
}

int main(void) {
    struct Pair p = {7, 12}, p1 = {1, 2}, q = {3, 4};
    struct Tri t = {1, 2, 3};
    struct Big g = {4, 5, 6};
    struct Small s = {4};
    int bad = 0;
    bad |= (take_pair(3, p, 9) != 3007129L) << 0;
    bad |= (take_tri(t, 5) != 10208L) << 1;
    bad |= (take_big(1, g, 2) != 2457L) << 2;
    bad |= (take_small(s, 2) != 42L) << 3;
    bad |= (take_many(1, 1, 1, 1, 1, 1, 1, p1, q, 5) != 5432107L) << 4;
    bad |= (call_pair() != 2 * 3007129L) << 5;
    bad |= (call_tri() != 2 * 10208L) << 6;
    bad |= (call_big() != 2 * 2457L + 4) << 7;
    bad |= (call_small() != 42L) << 8;
    bad |= (call_many() != 2 * 5432107L) << 9;
    /* call_small() % 10 == 2, p = {2, 30}, n / 3 == 10 */
    bad |= (call_nested(30) != 2 * 1000000L + 2 * 1000 + 30 * 10 + 10) << 10;
    printf("HOST_STRUCT_ARGS bad=%d\n", bad);
    return bad != 0;
}
"#;

#[test]
fn critical1_host_by_value_struct_args_aapcs64_and_sysv() {
    let test = "critical1_host_by_value_struct_args_aapcs64_and_sysv";
    let backend = ParallelCpuBackend::with_threads(4);
    let pipeline = compile_pipeline(&[("struct_args.c", HOST_STRUCT_ARGS_SRC)], &backend)
        .expect("compile struct_args.c").into_mir_pipeline();
    let host = &pipeline.split.host;

    // MIR: every by-value struct argument is a `CallArgStruct` carrying its exact layout
    // (never a bare `CallArg` of the struct's address).
    assert_eq!(struct_arg_layouts(mir_func(host, "call_pair")), vec![(16, 8), (16, 8)]);
    assert_eq!(struct_arg_layouts(mir_func(host, "call_tri")), vec![(12, 4), (12, 4)]);
    assert_eq!(struct_arg_layouts(mir_func(host, "call_big")), vec![(24, 8), (24, 8)]);
    assert_eq!(struct_arg_layouts(mir_func(host, "call_small")), vec![(1, 1)]);
    assert_eq!(
        struct_arg_layouts(mir_func(host, "call_many")),
        vec![(16, 8), (16, 8), (16, 8), (16, 8)]
    );
    // By-value struct parameter slots hold whole 8-byte ABI words (a 12-byte `Tri` gets 16).
    let take_tri = mir_func(host, "take_tri");
    assert_eq!(take_tri.param_struct_layouts[0], Some((12, 4)));
    assert!(
        take_tri.stack_slots.iter().all(|s| s.size != 12),
        "12-byte by-value struct slot must be rounded up to 16: {:?}",
        take_tri.stack_slots
    );

    // Both host targets emit, and the calls are real relocated calls.
    let arm_obj = emit_target_artifact(&pipeline, TargetArch::AArch64).expect("emit AArch64");
    let x86_obj = emit_target_artifact(&pipeline, TargetArch::X86_64).expect("emit x86-64");
    let arm = parse_elf64(&arm_obj);
    let x86 = parse_elf64(&x86_obj);
    assert_eq!(arm.e_machine, common::EM_AARCH64);
    assert_eq!(x86.e_machine, common::EM_X86_64);
    for callee in ["gcc_take_pair", "gcc_take_tri", "gcc_take_big", "gcc_take_many"] {
        assert!(
            arm.relocs.iter().any(|r| r.symbol == callee && r.r_type == R_AARCH64_CALL26),
            "missing R_AARCH64_CALL26 against `{callee}`"
        );
        assert!(
            x86.relocs.iter().any(|r| r.symbol == callee && r.r_type == R_X86_64_PLT32),
            "missing R_X86_64_PLT32 against `{callee}`"
        );
    }

    // Native AAPCS64 differential against the system compiler, in BOTH call directions.
    let Some(gcc) = common::native_aarch64_gcc() else {
        skip_note(test, "no native AArch64 gcc (pure sandbox?) - skipped link + run");
        return;
    };
    let dir = scratch_dir("r2_host_struct_args");
    let obj_path = dir.join("struct_args.o");
    let harness_path = dir.join("harness.c");
    fs::write(&obj_path, &arm_obj).unwrap();
    fs::write(&harness_path, HOST_STRUCT_ARGS_HARNESS).unwrap();
    let run = gcc_link_and_run(&gcc, &[&harness_path, &obj_path], &[], &dir.join("struct_args"));
    assert_eq!(
        run.code,
        Some(0),
        "by-value struct ABI mismatch:\nstdout: {}\nstderr: {}",
        run.stdout,
        run.stderr
    );
    assert!(run.stdout.contains("HOST_STRUCT_ARGS bad=0"), "stdout: {}", run.stdout);
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------------------------
// [CRITICAL]-1 device: 10-argument 3D kernel with `struct Pair` mid-list, live on the GB10.
// ---------------------------------------------------------------------------------------------

const DEVICE_STRUCT_ARGS_SRC: &str = r#"
extern "C" int printf(const char* fmt, int a, int b);

struct Pair { int x; long y; };
struct Tri { int a; int b; int c; };

__device__ long mix_pair(int pre, struct Pair p, long post) {
    return pre * 1000 + p.x * 100 + p.y * 10 + post;
}

__device__ int sum_tri(struct Tri t, int k) {
    return t.a + t.b * 10 + t.c * 100 + k;
}

__global__ void abi10_kernel(
    long* d_out,
    int a1,
    long a2,
    struct Pair p3,
    float a4,
    int a5,
    unsigned int a6,
    long a7,
    int a8,
    int* d_hits
) {
    int block_lin = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    int thread_lin = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    int slot = block_lin * (blockDim.x * blockDim.y * blockDim.z) + thread_lin;

    struct Tri t;
    t.a = a1; t.b = a5; t.c = a8;

    long v = mix_pair(a1, p3, a2);
    v = v + (int)a4 + a5 + (long)a6 + a7 + a8 + sum_tri(t, slot);
    d_out[slot] = v;
    atomicAdd(d_hits, 1);
}

int main(void) {
    long h_out[288];
    int i = 0;
    while (i < 288) {
        h_out[i] = 0;
        i = i + 1;
    }

    long* d_out = 0;
    int* d_hits = 0;
    if (cudaMalloc((void**)&d_out, 288 * 8) != 0) { return 10; }
    if (cudaMalloc((void**)&d_hits, 4) != 0) { return 11; }
    if (cudaMemset(d_out, 0, 288 * 8) != 0) { return 12; }
    if (cudaMemset(d_hits, 0, 4) != 0) { return 13; }

    struct Pair p3;
    p3.x = -3;
    p3.y = 5000000000L;

    /* 3*2*2 = 12 blocks x 4*3*2 = 24 threads = 288 slots. */
    abi10_kernel<<<dim3(3, 2, 2), dim3(4, 3, 2)>>>(
        d_out, 7, 11L, p3, 2.5f, 13, 4000000000u, -17L, 19, d_hits);
    if (cudaDeviceSynchronize() != 0) { return 14; }

    int hits = 0;
    if (cudaMemcpy(h_out, d_out, 288 * 8, cudaMemcpyDeviceToHost) != 0) { return 15; }
    if (cudaMemcpy(&hits, d_hits, 4, cudaMemcpyDeviceToHost) != 0) { return 16; }

    /* mix_pair = 7*1000 + (-3)*100 + 5000000000*10 + 11
       + (int)2.5f + 13 + 4000000000 + (-17) + 19
       + sum_tri = 7 + 13*10 + 19*100 + slot */
    long base = 7000L - 300L + 50000000000L + 11L + 2L + 13L + 4000000000L - 17L + 19L
        + 7L + 130L + 1900L;
    int exact = 0;
    int s = 0;
    while (s < 288) {
        if (h_out[s] == base + s) { exact = exact + 1; }
        s = s + 1;
    }

    cudaFree(d_out);
    cudaFree(d_hits);
    printf("GB10_STRUCT_ARGS exact=%d/288 hits=%d\n", exact, hits);
    if (exact != 288) { return 20; }
    if (hits != 288) { return 21; }
    return 0;
}
"#;

#[test]
fn critical1_ptx_by_value_struct_call_params_and_live_gb10_10_arg_3d_kernel() {
    let test = "critical1_ptx_by_value_struct_call_params_and_live_gb10_10_arg_3d_kernel";
    let backend = ParallelCpuBackend::with_threads(4);
    let pipeline = compile_pipeline(&[("struct_args.cu", DEVICE_STRUCT_ARGS_SRC)], &backend)
        .expect("compile struct_args.cu").into_mir_pipeline();

    // Host `main` passes `p3` by value to the launch stub in the middle of 9 scalars.
    assert_eq!(struct_arg_layouts(mir_func(&pipeline.split.host, "main")), vec![(16, 8)]);
    let kernel = mir_func(&pipeline.split.device, "abi10_kernel");
    assert_eq!(kernel.param_tys.len(), 10);
    assert_eq!(kernel.param_struct_layouts[3], Some((16, 8)));
    assert_eq!(struct_arg_layouts(kernel), vec![(16, 8), (12, 4)]);

    let ptx = emit_ptx_module_with_arch(&pipeline.split.device, "sm_121").expect("emit PTX");
    // Callee signatures take the struct as an aligned byte array ...
    assert!(ptx.contains(".param .align 8 .b8 mix_pair_param_1[16]"), "PTX:\n{ptx}");
    assert!(ptx.contains(".param .align 4 .b8 sum_tri_param_0[12]"), "PTX:\n{ptx}");
    assert!(ptx.contains(".param .align 8 .b8 abi10_kernel_param_3[16]"), "PTX:\n{ptx}");
    // ... and every call site declares a matching `.b8` param and copies the bytes into it
    // (the old code passed the struct's ADDRESS as a `.param .u64`, which `ptxas` rejects).
    let call_param_16 = ptx
        .lines()
        .find(|l| l.trim_start().starts_with(".param .align 8 .b8 c") && l.contains("_arg1[16];"))
        .unwrap_or_else(|| panic!("no call-site `.param .align 8 .b8 cN_arg1[16];`:\n{ptx}"));
    let pname16 = call_param_16
        .trim()
        .trim_start_matches(".param .align 8 .b8 ")
        .trim_end_matches("[16];")
        .to_string();
    assert!(ptx.contains(&format!("st.param.u64 [{pname16}+0], ")), "PTX:\n{ptx}");
    assert!(ptx.contains(&format!("st.param.u64 [{pname16}+8], ")), "PTX:\n{ptx}");
    let call_param_12 = ptx
        .lines()
        .find(|l| l.trim_start().starts_with(".param .align 4 .b8 c") && l.contains("_arg0[12];"))
        .unwrap_or_else(|| panic!("no call-site `.param .align 4 .b8 cN_arg0[12];`:\n{ptx}"));
    let pname12 = call_param_12
        .trim()
        .trim_start_matches(".param .align 4 .b8 ")
        .trim_end_matches("[12];")
        .to_string();
    for off in [0, 4, 8] {
        assert!(ptx.contains(&format!("st.param.u32 [{pname12}+{off}], ")), "PTX:\n{ptx}");
    }

    // Both host targets must still emit the launch path.
    let cfg = CudaAbiConfig::default();
    emit_cuda_host_elf(&pipeline, TargetArch::X86_64, &cfg, false, &backend).expect("x86-64 host");
    emit_cuda_host_elf(&pipeline, TargetArch::AArch64, &cfg, false, &backend).expect("AArch64 host");

    let Some(live) = common::live_gb10() else {
        skip_note(test, "live NVIDIA GB10 / ptxas / gcc / libcudart.so unavailable");
        return;
    };
    let dir = scratch_dir("r2_struct_args_gb10");
    let obj = build_live_cuda_object(&live, &dir, "struct_args.cu", &pipeline, &ptx);
    let run = link_cudart_and_run(&live, &[&obj], &dir.join("struct_args_app"));
    assert_eq!(
        run.code,
        Some(0),
        "LIVE GB10 struct-arg kernel failed:\nstdout: {}\nstderr: {}",
        run.stdout,
        run.stderr
    );
    assert!(
        run.stdout.contains("GB10_STRUCT_ARGS exact=288/288 hits=288"),
        "stdout: {}",
        run.stdout
    );
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------------------------
// [CRITICAL]-2: `&arr[i]`, `&s.f`, `&p->f`, `&*p` compute addresses, never rvalue loads.
// ---------------------------------------------------------------------------------------------

const HOST_ADDRESS_OF_SRC: &str = r#"
struct Counter { int a; int b; long c; };

long addr_index(long i) {
    long arr[4];
    arr[0] = 1; arr[1] = 2; arr[2] = 3; arr[3] = 4;
    long* p = &arr[i];
    *p = 30;
    unsigned long hi = (unsigned long)&arr[2];
    unsigned long lo = (unsigned long)&arr[0];
    /* arr[i] == 30, &arr[2] - &arr[0] == 16 bytes */
    return arr[i] * 100 + (long)(hi - lo);
}

long addr_field(void) {
    struct Counter s;
    s.a = 1; s.b = 2; s.c = 3;
    long* pc = &s.c;
    *pc = 50;
    struct Counter* ps = &s;
    int* pb = &ps->b;
    *pb = 6;
    int* pd = &*pb;
    *pd = *pd + 1;
    int* pa = &(*ps).a;
    *pa = 9;
    /* field offsets: &s.b - &s.a == 4, &s.c - &s.a == 8 */
    long off_b = (long)((unsigned long)&s.b - (unsigned long)&s.a);
    long off_c = (long)((unsigned long)&ps->c - (unsigned long)&ps->a);
    return s.c * 10000 + s.b * 1000 + s.a * 100 + off_b * 10 + off_c;
}

void bump(int* p, int by) { *p = *p + by; }

long addr_as_call_arg(void) {
    int grid[6];
    int i = 0;
    while (i < 6) { grid[i] = i; i = i + 1; }
    struct Counter s;
    s.a = 10; s.b = 20; s.c = 30;
    bump(&grid[4], 100);
    bump(&s.b, 5);
    struct Counter* ps = &s;
    bump(&ps->a, 7);
    return grid[4] * 10000 + s.b * 100 + s.a;
}
"#;

const HOST_ADDRESS_OF_HARNESS: &str = r#"
#include <stdio.h>
long addr_index(long i);
long addr_field(void);
long addr_as_call_arg(void);
int main(void) {
    long a = addr_index(2), b = addr_index(3), c = addr_field(), d = addr_as_call_arg();
    printf("HOST_ADDR %ld %ld %ld %ld\n", a, b, c, d);
    return !(a == 3016 && b == 3016 && c == 507948 && d == 1042517);
}
"#;

#[test]
fn critical2_host_address_of_index_field_arrow_and_deref() {
    let test = "critical2_host_address_of_index_field_arrow_and_deref";
    let backend = ParallelCpuBackend::with_threads(4);
    let pipeline = compile_pipeline(&[("addr.c", HOST_ADDRESS_OF_SRC)], &backend)
        .expect("compile addr.c").into_mir_pipeline();
    let arm_obj = emit_target_artifact(&pipeline, TargetArch::AArch64).expect("emit AArch64");
    emit_target_artifact(&pipeline, TargetArch::X86_64).expect("emit x86-64");

    // Non-lvalues are rejected instead of silently yielding a loaded value.
    let err = compile_pipeline(
        &[("bad.c", "long f(long a, long b) { long* p = &(a + b); return *p; }")],
        &backend,
    );
    assert!(err.is_err(), "`&(a + b)` must be a compile error");

    let Some(gcc) = common::native_aarch64_gcc() else {
        skip_note(test, "no native AArch64 gcc (pure sandbox?) - skipped link + run");
        return;
    };
    let dir = scratch_dir("r2_host_addr");
    let obj_path = dir.join("addr.o");
    let harness_path = dir.join("harness.c");
    fs::write(&obj_path, &arm_obj).unwrap();
    fs::write(&harness_path, HOST_ADDRESS_OF_HARNESS).unwrap();
    let run = gcc_link_and_run(&gcc, &[&harness_path, &obj_path], &[], &dir.join("addr"));
    assert_eq!(run.code, Some(0), "stdout: {}\nstderr: {}", run.stdout, run.stderr);
    assert!(run.stdout.contains("HOST_ADDR 3016 3016 507948 1042517"), "stdout: {}", run.stdout);
    let _ = fs::remove_dir_all(&dir);
}

const DEVICE_ADDRESS_OF_SRC: &str = r#"
extern "C" int printf(const char* fmt, int a, int b, int c);

struct Counter { int a; int b; };

__global__ void addr_kernel(struct Counter* c, int* d_tile_out, unsigned long* d_addr) {
    __shared__ int tile[4];
    int tid = threadIdx.x;
    if (tid < 4) { tile[tid] = 0; }
    __syncthreads();

    atomicAdd(&tile[tid & 3], 1);
    atomicAdd(&c->b, 1);
    __syncthreads();

    if (tid < 4) { atomicAdd(&d_tile_out[tid], tile[tid]); }

    if (tid == 0 && blockIdx.x == 0) {
        long arr[4];
        arr[0] = 0; arr[1] = 0; arr[2] = 0; arr[3] = 0;
        d_addr[0] = (unsigned long)&arr[2] - (unsigned long)&arr[0];
        long* p2 = &arr[2];
        *p2 = 77;
        d_addr[1] = (unsigned long)arr[2];
        d_addr[2] = (unsigned long)&c->b - (unsigned long)&c->a;
        int* pa = &*(&c->a);
        d_addr[3] = (unsigned long)(*pa);
    }
}

int main(void) {
    struct Counter h_c;
    h_c.a = 5;
    h_c.b = 0;
    int h_tile[4];
    unsigned long h_addr[4];

    struct Counter* d_c = 0;
    int* d_tile = 0;
    unsigned long* d_addr = 0;
    if (cudaMalloc((void**)&d_c, 8) != 0) { return 10; }
    if (cudaMalloc((void**)&d_tile, 16) != 0) { return 11; }
    if (cudaMalloc((void**)&d_addr, 32) != 0) { return 12; }
    if (cudaMemcpy(d_c, &h_c, 8, cudaMemcpyHostToDevice) != 0) { return 13; }
    if (cudaMemset(d_tile, 0, 16) != 0) { return 14; }
    if (cudaMemset(d_addr, 0, 32) != 0) { return 15; }

    /* 2 blocks x 64 threads: each block's 4 shared tile slots collect 16 increments. */
    addr_kernel<<<2, 64>>>(d_c, d_tile, d_addr);
    if (cudaDeviceSynchronize() != 0) { return 16; }

    if (cudaMemcpy(&h_c, d_c, 8, cudaMemcpyDeviceToHost) != 0) { return 17; }
    if (cudaMemcpy(h_tile, d_tile, 16, cudaMemcpyDeviceToHost) != 0) { return 18; }
    if (cudaMemcpy(h_addr, d_addr, 32, cudaMemcpyDeviceToHost) != 0) { return 19; }

    int tile_ok = 0;
    int i = 0;
    while (i < 4) {
        if (h_tile[i] == 32) { tile_ok = tile_ok + 1; }
        i = i + 1;
    }
    cudaFree(d_c);
    cudaFree(d_tile);
    cudaFree(d_addr);

    printf("GB10_ADDR_OF tile_ok=%d b=%d a=%d\n", tile_ok, h_c.b, h_c.a);
    if (tile_ok != 4) { return 20; }
    if (h_c.b != 128) { return 21; }
    if (h_c.a != 5) { return 22; }
    if (h_addr[0] != 16) { return 23; }
    if (h_addr[1] != 77) { return 24; }
    if (h_addr[2] != 4) { return 25; }
    if (h_addr[3] != 5) { return 26; }
    return 0;
}
"#;

#[test]
fn critical2_device_atomics_through_address_of_live_gb10() {
    let test = "critical2_device_atomics_through_address_of_live_gb10";
    let backend = ParallelCpuBackend::with_threads(4);
    let pipeline = compile_pipeline(&[("addr_of.cu", DEVICE_ADDRESS_OF_SRC)], &backend)
        .expect("compile addr_of.cu").into_mir_pipeline();
    let ptx = emit_ptx_module_with_arch(&pipeline.split.device, "sm_121").expect("emit PTX");
    // Three atomics, each on a COMPUTED address (shared tile element, `c->b`, `d_tile_out[tid]`).
    assert_eq!(ptx.matches("atom.add.u32").count() + ptx.matches("atom.add.s32").count(), 3,
        "PTX:\n{ptx}");
    assert!(ptx.contains("cvta.shared.u64"), "PTX:\n{ptx}");

    let Some(live) = common::live_gb10() else {
        skip_note(test, "live NVIDIA GB10 / ptxas / gcc / libcudart.so unavailable");
        return;
    };
    let dir = scratch_dir("r2_addr_of_gb10");
    let obj = build_live_cuda_object(&live, &dir, "addr_of.cu", &pipeline, &ptx);
    let run = link_cudart_and_run(&live, &[&obj], &dir.join("addr_of_app"));
    assert_eq!(
        run.code,
        Some(0),
        "LIVE GB10 address-of kernel failed:\nstdout: {}\nstderr: {}",
        run.stdout,
        run.stderr
    );
    assert!(run.stdout.contains("GB10_ADDR_OF tile_ok=4 b=128 a=5"), "stdout: {}", run.stdout);
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------------------------
// [HIGH]-1: `&kernel` / `kernel` decay + cudaFuncGetAttributes / cudaLaunchKernel / cudaStream*.
// ---------------------------------------------------------------------------------------------

const FUNC_PTR_LAUNCH_SRC: &str = r#"
extern "C" int printf(const char* fmt, int a, int b, int c);

__global__ void fp_kernel(int* d_out, int k) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    d_out[gid] = k + gid;
}

long host_twice(long v) { return v * 2; }

long call_through_pointer_value(void) {
    /* Plain host function decay: both spellings name the same address. */
    unsigned long a = (unsigned long)&host_twice;
    unsigned long b = (unsigned long)host_twice;
    if (a != b) { return -1; }
    if (a == 0) { return -2; }
    return host_twice(21);
}

int main(void) {
    if (call_through_pointer_value() != 42) { return 9; }

    /* struct cudaFuncAttributes: sharedSizeBytes@0, constSizeBytes@8, localSizeBytes@16,
       int maxThreadsPerBlock@24, int numRegs@28, int ptxVersion@32, int binaryVersion@36, ... */
    long attr[40];
    int z = 0;
    while (z < 40) { attr[z] = 0; z = z + 1; }
    if (cudaFuncGetAttributes((void*)attr, (const void*)&fp_kernel) != 0) { return 10; }
    int* attr_i = (int*)attr;
    int max_threads = attr_i[6];
    int num_regs = attr_i[7];
    if (max_threads != 1024) { return 11; }
    if (num_regs <= 0) { return 12; }

    int h_out[64];
    int* d_out = 0;
    if (cudaMalloc((void**)&d_out, 64 * 4) != 0) { return 13; }
    if (cudaMemset(d_out, 0, 64 * 4) != 0) { return 14; }

    /* Direct runtime launch through the kernel's host address (`&fp_kernel`). */
    int k = 1000;
    void* args[2];
    args[0] = (void*)&d_out;
    args[1] = (void*)&k;
    dim3 grid(2, 1, 1);
    dim3 block(32, 1, 1);
    if (cudaLaunchKernel((const void*)&fp_kernel, grid, block, args, 0, 0) != 0) { return 15; }
    if (cudaDeviceSynchronize() != 0) { return 16; }
    if (cudaMemcpy(h_out, d_out, 64 * 4, cudaMemcpyDeviceToHost) != 0) { return 17; }
    int ok1 = 0;
    int i = 0;
    while (i < 64) {
        if (h_out[i] == 1000 + i) { ok1 = ok1 + 1; }
        i = i + 1;
    }

    /* Bare-identifier decay (`fp_kernel`) on an explicit stream. */
    void* stream = 0;
    if (cudaStreamCreate(&stream) != 0) { return 18; }
    k = 5000;
    if (cudaLaunchKernel((const void*)fp_kernel, grid, block, args, 0, stream) != 0) { return 19; }
    if (cudaStreamSynchronize(stream) != 0) { return 20; }
    if (cudaMemcpy(h_out, d_out, 64 * 4, cudaMemcpyDeviceToHost) != 0) { return 21; }
    if (cudaStreamDestroy(stream) != 0) { return 22; }
    int ok2 = 0;
    i = 0;
    while (i < 64) {
        if (h_out[i] == 5000 + i) { ok2 = ok2 + 1; }
        i = i + 1;
    }

    cudaFree(d_out);
    printf("GB10_FUNC_PTR direct=%d/64 stream=%d/64 max_threads=%d\n", ok1, ok2, max_threads);
    if (ok1 != 64) { return 30; }
    if (ok2 != 64) { return 31; }
    return 0;
}
"#;

#[test]
fn high1_kernel_function_pointer_decay_func_attributes_and_direct_launch_live_gb10() {
    let test = "high1_kernel_function_pointer_decay_func_attributes_and_direct_launch_live_gb10";
    let backend = ParallelCpuBackend::with_threads(4);
    let pipeline = compile_pipeline(&[("func_ptr.cu", FUNC_PTR_LAUNCH_SRC)], &backend)
        .expect("compile func_ptr.cu").into_mir_pipeline();

    // `&fp_kernel`, `fp_kernel`, `&host_twice`, `host_twice` all lower to `SymbolAddr`.
    let host = &pipeline.split.host;
    assert!(count_op(mir_func(host, "main"), MirOp::SymbolAddr) >= 2);
    assert!(count_op(mir_func(host, "call_through_pointer_value"), MirOp::SymbolAddr) >= 2);
    // Both `dim3`s of each direct `cudaLaunchKernel` call travel by value.
    assert_eq!(
        struct_arg_layouts(mir_func(host, "main")),
        vec![(12, 4), (12, 4), (12, 4), (12, 4)]
    );

    let ptx = emit_ptx_module_with_arch(&pipeline.split.device, "sm_121").expect("emit PTX");
    let cfg = CudaAbiConfig::default();
    for (target, call_reloc) in [
        (TargetArch::AArch64, R_AARCH64_CALL26),
        (TargetArch::X86_64, R_X86_64_PLT32),
    ] {
        let obj = emit_cuda_host_elf(&pipeline, target, &cfg, false, &backend).expect("host ELF");
        let elf = parse_elf64(&obj);
        for sym in [
            "cudaFuncGetAttributes",
            "cudaLaunchKernel",
            "cudaStreamCreate",
            "cudaStreamSynchronize",
            "cudaStreamDestroy",
        ] {
            assert!(
                elf.relocs.iter().any(|r| r.symbol == sym && r.r_type == call_reloc),
                "missing call relocation against `{sym}`"
            );
        }
        // The kernel's host launch stub is a defined function whose ADDRESS is taken
        // (a non-call relocation against it from `main`).
        assert!(elf.defined_symbol("fp_kernel").is_some());
        assert!(
            elf.relocs.iter().any(|r| r.symbol == "fp_kernel" && r.r_type != call_reloc),
            "missing address-of relocation against `fp_kernel`"
        );
    }

    let Some(live) = common::live_gb10() else {
        skip_note(test, "live NVIDIA GB10 / ptxas / gcc / libcudart.so unavailable");
        return;
    };
    let dir = scratch_dir("r2_func_ptr_gb10");
    let obj = build_live_cuda_object(&live, &dir, "func_ptr.cu", &pipeline, &ptx);
    let run = link_cudart_and_run(&live, &[&obj], &dir.join("func_ptr_app"));
    assert_eq!(
        run.code,
        Some(0),
        "LIVE GB10 function-pointer launch failed:\nstdout: {}\nstderr: {}",
        run.stdout,
        run.stderr
    );
    assert!(
        run.stdout.contains("GB10_FUNC_PTR direct=64/64 stream=64/64 max_threads=1024"),
        "stdout: {}",
        run.stdout
    );
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------------------------
// [MEDIUM]-1: non-RDC `__constant__` shadows are local; `static __global__` entries are local.
// ---------------------------------------------------------------------------------------------

#[test]
fn medium1_non_rdc_constant_host_shadows_are_local_and_rdc_shadows_stay_global() {
    let backend = ParallelCpuBackend::with_threads(2);
    let src = r#"
__constant__ int c_lut[4];
__global__ void lut_kernel(int* d_out) { d_out[threadIdx.x] = c_lut[threadIdx.x & 3]; }
"#;
    let pipeline = compile_pipeline(&[("lut.cu", src)], &backend).expect("compile lut.cu")
        .into_mir_pipeline();
    for target in [TargetArch::AArch64, TargetArch::X86_64] {
        let non_rdc = parse_elf64(
            &emit_cuda_host_elf(&pipeline, target, &CudaAbiConfig::default(), false, &backend)
                .unwrap(),
        );
        let shadow = non_rdc.defined_symbol("c_lut").expect("c_lut host shadow defined");
        assert_eq!(shadow.bind, STB_LOCAL, "non-RDC `__constant__` shadow must be STB_LOCAL");
        // The kernel launch stub itself stays a global function.
        assert_eq!(non_rdc.defined_symbol("lut_kernel").unwrap().bind, STB_GLOBAL);

        let rdc_cfg = CudaAbiConfig {
            rdc: true,
            ..CudaAbiConfig::default()
        };
        let rdc =
            parse_elf64(&emit_cuda_host_elf(&pipeline, target, &rdc_cfg, false, &backend).unwrap());
        assert_eq!(rdc.defined_symbol("c_lut").unwrap().bind, STB_GLOBAL);

        let export_cfg = CudaAbiConfig {
            export_constant_shadows: true,
            ..CudaAbiConfig::default()
        };
        let exported = parse_elf64(
            &emit_cuda_host_elf(&pipeline, target, &export_cfg, false, &backend).unwrap(),
        );
        assert_eq!(exported.defined_symbol("c_lut").unwrap().bind, STB_GLOBAL);
    }
}

const STATIC_KERNEL_TU_A: &str = r#"
static __global__ void fill_kernel(int* d_out, int n) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) { d_out[gid] = 1000 + gid; }
}

int run_tu_a(int* d_out, int n) {
    fill_kernel<<<1, 32>>>(d_out, n);
    return cudaDeviceSynchronize();
}
"#;

const STATIC_KERNEL_TU_B: &str = r#"
extern "C" int printf(const char* fmt, int a, int b);

int run_tu_a(int* d_out, int n);

static __global__ void fill_kernel(int* d_out, int n) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) { d_out[gid] = 2000 + gid; }
}

__global__ void visible_kernel(int* d_out, int n) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < n) { d_out[gid] = d_out[gid] + 1; }
}

int count_base(int* d_buf, int base) {
    int h[32];
    if (cudaMemcpy(h, d_buf, 32 * 4, cudaMemcpyDeviceToHost) != 0) { return -1; }
    int ok = 0;
    int i = 0;
    while (i < 32) {
        if (h[i] == base + i) { ok = ok + 1; }
        i = i + 1;
    }
    return ok;
}

int main(void) {
    int* d_a = 0;
    int* d_b = 0;
    if (cudaMalloc((void**)&d_a, 32 * 4) != 0) { return 10; }
    if (cudaMalloc((void**)&d_b, 32 * 4) != 0) { return 11; }
    if (cudaMemset(d_a, 0, 32 * 4) != 0) { return 12; }
    if (cudaMemset(d_b, 0, 32 * 4) != 0) { return 13; }

    if (run_tu_a(d_a, 32) != 0) { return 14; }
    fill_kernel<<<1, 32>>>(d_b, 32);
    if (cudaDeviceSynchronize() != 0) { return 15; }
    visible_kernel<<<1, 32>>>(d_b, 32);
    if (cudaDeviceSynchronize() != 0) { return 16; }

    int ok_a = count_base(d_a, 1000);
    int ok_b = count_base(d_b, 2001);
    cudaFree(d_a);
    cudaFree(d_b);
    printf("GB10_STATIC_KERNELS tu_a=%d/32 tu_b=%d/32\n", ok_a, ok_b);
    if (ok_a != 32) { return 20; }
    if (ok_b != 32) { return 21; }
    return 0;
}
"#;

#[test]
fn medium1_static_global_kernels_are_module_local_entries() {
    let test = "medium1_static_global_kernels_are_module_local_entries";
    let backend = ParallelCpuBackend::with_threads(4);
    let pipe_a = compile_pipeline(&[("static_a.cu", STATIC_KERNEL_TU_A)], &backend)
        .expect("compile static_a.cu").into_mir_pipeline();
    let pipe_b = compile_pipeline(&[("static_b.cu", STATIC_KERNEL_TU_B)], &backend)
        .expect("compile static_b.cu").into_mir_pipeline();
    let ptx_a = emit_ptx_module_with_arch(&pipe_a.split.device, "sm_121").unwrap();
    let ptx_b = emit_ptx_module_with_arch(&pipe_b.split.device, "sm_121").unwrap();

    // `static __global__` => `.entry` WITHOUT `.visible`, under a module-unique device symbol
    // (`__gpucc_static_<fingerprint>_fill_kernel`); ordinary kernels keep `.visible` + their name.
    let static_entry = |ptx: &str| -> String {
        let line = ptx
            .lines()
            .find(|l| l.starts_with(".entry __gpucc_static_") && l.contains("_fill_kernel("))
            .unwrap_or_else(|| panic!("no module-local `.entry` for fill_kernel:\n{ptx}"));
        line.trim_start_matches(".entry ").split('(').next().unwrap().to_string()
    };
    let entry_a = static_entry(&ptx_a);
    let entry_b = static_entry(&ptx_b);
    assert_ne!(entry_a, entry_b, "static kernels of different TUs need distinct device symbols");
    for ptx in [&ptx_a, &ptx_b] {
        assert!(!ptx.contains(".visible .entry fill_kernel("), "PTX:\n{ptx}");
        assert!(!ptx.contains(".visible .entry __gpucc_static_"), "PTX:\n{ptx}");
    }
    assert!(ptx_b.contains(".visible .entry visible_kernel("), "PTX:\n{ptx_b}");
    assert_eq!(pipe_a.split.device.device_symbols(), vec![entry_a.clone()]);

    // The host launch stubs of the two same-named static kernels are `STB_LOCAL` too.
    for pipe in [&pipe_a, &pipe_b] {
        let elf = parse_elf64(
            &emit_cuda_host_elf(pipe, TargetArch::AArch64, &CudaAbiConfig::default(), false, &backend)
                .unwrap(),
        );
        assert_eq!(elf.defined_symbol("fill_kernel").unwrap().bind, STB_LOCAL);
    }

    let Some(live) = common::live_gb10() else {
        skip_note(test, "live NVIDIA GB10 / ptxas / gcc / libcudart.so unavailable");
        return;
    };
    let dir = scratch_dir("r2_static_kernels_gb10");

    // (1) Non-RDC: each TU owns its fatbin, so both same-named static kernels launch correctly.
    let obj_a = build_live_cuda_object(&live, &dir, "static_a.cu", &pipe_a, &ptx_a);
    let obj_b = build_live_cuda_object(&live, &dir, "static_b.cu", &pipe_b, &ptx_b);
    let run = link_cudart_and_run(&live, &[&obj_a, &obj_b], &dir.join("static_kernels_app"));
    assert_eq!(
        run.code,
        Some(0),
        "LIVE GB10 static kernels failed:\nstdout: {}\nstderr: {}",
        run.stdout,
        run.stderr
    );
    assert!(
        run.stdout.contains("GB10_STATIC_KERNELS tu_a=32/32 tu_b=32/32"),
        "stdout: {}",
        run.stdout
    );

    // (2) `-fgpu-rdc`: `nvlink` must accept two TUs that both define `static fill_kernel`
    //     (with `.visible .entry` it failed with a duplicate-symbol error).
    let Some(nvlink) = common::try_nvlink() else {
        skip_note(test, "nvlink unavailable - skipped -fgpu-rdc device link");
        let _ = fs::remove_dir_all(&dir);
        return;
    };
    let mut rdc_objs = Vec::new();
    for (name, pipe, ptx) in [
        ("static_a.cu", &pipe_a, &ptx_a),
        ("static_b.cu", &pipe_b, &ptx_b),
    ] {
        let stem = format!("{}_rdc", name.trim_end_matches(".cu"));
        let cubin = assemble_ptx_with(&live.ptxas, &dir, &stem, ptx, "sm_121", true);
        let relfatbin = build_fatbin_container(&[FatbinImage::cubin(121, cubin)], true).unwrap();
        let cfg = CudaAbiConfig {
            fatbin_wrapper_symbol: DEFAULT_FATBIN_WRAPPER_SYMBOL.to_string(),
            module_id: deterministic_cuda_module_id(name),
            rdc: true,
            embedded_fatbin_bytes: Some(relfatbin),
            global_embedded_wrapper: false,
            export_constant_shadows: false,
        };
        rdc_objs.push(emit_cuda_host_elf(pipe, TargetArch::AArch64, &cfg, false, &backend).unwrap());
    }
    let refs: Vec<&[u8]> = rdc_objs.iter().map(|o| o.as_slice()).collect();
    let dlink = device_link_rdc_elf_objects(&nvlink, "sm_121", 121, HostElfArch::AArch64, &refs, true)
        .expect("nvlink must accept same-named `static __global__` kernels across RDC TUs");
    assert!(dlink.len() > 512);
    let mut paths = Vec::new();
    for (i, o) in rdc_objs.iter().enumerate() {
        let p = dir.join(format!("static_rdc_{i}.o"));
        fs::write(&p, o).unwrap();
        paths.push(p);
    }
    let dlink_path = dir.join("static_dlink.o");
    fs::write(&dlink_path, &dlink).unwrap();
    paths.push(dlink_path);
    let refs: Vec<&Path> = paths.iter().map(|p| p.as_path()).collect();
    // ... and after the device link each TU must still launch ITS OWN static kernel.
    let run = link_cudart_and_run(&live, &refs, &dir.join("static_kernels_rdc_app"));
    assert_eq!(
        run.code,
        Some(0),
        "LIVE GB10 -fgpu-rdc static kernels failed:\nstdout: {}\nstderr: {}",
        run.stdout,
        run.stderr
    );
    assert!(
        run.stdout.contains("GB10_STATIC_KERNELS tu_a=32/32 tu_b=32/32"),
        "stdout: {}",
        run.stdout
    );
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------------------------
// [MEDIUM]-2: unsigned 32-bit widening / unsigned -> float.
// ---------------------------------------------------------------------------------------------

const UNSIGNED_WIDEN_SRC: &str = r#"
long widen_u32(unsigned int u) { return (long)u; }
unsigned long widen_u32_ul(unsigned int u) { return (unsigned long)u; }
long widen_i32(int i) { return (long)i; }
float u32_to_f32(unsigned int u) { return (float)u; }
float i32_to_f32(int i) { return (float)i; }
long implicit_widen_u32(unsigned int u) { long r = u; return r + 1; }
long mixed_add(unsigned int u, long l) { return u + l; }
"#;

const UNSIGNED_WIDEN_HARNESS: &str = r#"
#include <stdio.h>
long widen_u32(unsigned int u);
unsigned long widen_u32_ul(unsigned int u);
long widen_i32(int i);
float u32_to_f32(unsigned int u);
float i32_to_f32(int i);
long implicit_widen_u32(unsigned int u);
long mixed_add(unsigned int u, long l);
int main(void) {
    int bad = 0;
    bad |= (widen_u32(0x80000000u) != 2147483648L) << 0;
    bad |= (widen_u32(0xffffffffu) != 4294967295L) << 1;
    bad |= (widen_u32_ul(0x80000000u) != 2147483648UL) << 2;
    bad |= (widen_i32(-5) != -5L) << 3;
    bad |= (u32_to_f32(0xffffffffu) != 4294967296.0f) << 4;
    bad |= (u32_to_f32(0x80000000u) != 2147483648.0f) << 5;
    bad |= (u32_to_f32(7u) != 7.0f) << 6;
    bad |= (i32_to_f32(-7) != -7.0f) << 7;
    bad |= (implicit_widen_u32(0xffffffffu) != 4294967296L) << 8;
    bad |= (mixed_add(0x80000000u, 1L) != 2147483649L) << 9;
    printf("HOST_UNSIGNED_WIDEN bad=%d\n", bad);
    return bad != 0;
}
"#;

#[test]
fn medium2_unsigned_u32_widening_and_float_conversion() {
    let test = "medium2_unsigned_u32_widening_and_float_conversion";
    let backend = ParallelCpuBackend::with_threads(4);
    let pipeline = compile_pipeline(&[("widen.c", UNSIGNED_WIDEN_SRC)], &backend)
        .expect("compile widen.c").into_mir_pipeline();
    let host = &pipeline.split.host;

    for name in ["widen_u32", "widen_u32_ul", "implicit_widen_u32", "mixed_add"] {
        let f = mir_func(host, name);
        assert!(count_op(f, MirOp::ZExt32To64) >= 1, "`{name}` must zero-extend its `unsigned`");
        assert_eq!(count_op(f, MirOp::SExt32To64), 0, "`{name}` must not sign-extend");
    }
    let signed = mir_func(host, "widen_i32");
    assert_eq!(count_op(signed, MirOp::SExt32To64), 1);
    assert_eq!(count_op(signed, MirOp::ZExt32To64), 0);
    // `unsigned -> float`: zero-extend to 64 bits, then a (never-negative) 64-bit signed convert.
    let u2f = mir_func(host, "u32_to_f32");
    assert_eq!(count_op(u2f, MirOp::ZExt32To64), 1);
    assert_eq!(count_op(u2f, MirOp::SIToF32), 1);
    assert_eq!(count_op(mir_func(host, "i32_to_f32"), MirOp::ZExt32To64), 0);

    let arm_obj = emit_target_artifact(&pipeline, TargetArch::AArch64).expect("emit AArch64");
    emit_target_artifact(&pipeline, TargetArch::X86_64).expect("emit x86-64");
    // The same casts must also lower on the device.
    let dev = compile_pipeline(
        &[(
            "widen.cu",
            "__global__ void widen_kernel(long* o, float* f, unsigned int u) { o[0] = (long)u; f[0] = (float)u; }",
        )],
        &backend,
    )
    .expect("compile widen.cu").into_mir_pipeline();
    let ptx = emit_ptx_module_with_arch(&dev.split.device, "sm_121").expect("emit PTX");
    assert!(ptx.contains("cvt.u64.u32"), "PTX:\n{ptx}");

    let Some(gcc) = common::native_aarch64_gcc() else {
        skip_note(test, "no native AArch64 gcc (pure sandbox?) - skipped link + run");
        return;
    };
    let dir = scratch_dir("r2_unsigned_widen");
    let obj_path = dir.join("widen.o");
    let harness_path = dir.join("harness.c");
    fs::write(&obj_path, &arm_obj).unwrap();
    fs::write(&harness_path, UNSIGNED_WIDEN_HARNESS).unwrap();
    let run = gcc_link_and_run(&gcc, &[&harness_path, &obj_path], &[], &dir.join("widen"));
    assert_eq!(run.code, Some(0), "stdout: {}\nstderr: {}", run.stdout, run.stderr);
    assert!(run.stdout.contains("HOST_UNSIGNED_WIDEN bad=0"), "stdout: {}", run.stdout);
    if let Some(ptxas) = common::try_ptxas() {
        assemble_ptx_with(&ptxas, &dir, "widen_kernel", &ptx, "sm_121", false);
    }
    let _ = fs::remove_dir_all(&dir);
}
