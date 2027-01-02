//! Bit-exactness of `gpucc_hal::HybridBackend` against gpucc-algebra's CPU backends.
//!
//! 1. The frontend test corpora compile to byte-identical ELF / PTX through
//!    `compile_pipeline` + `emit_target_artifact_with_backend` on `SequentialBackend`,
//!    `ParallelCpuBackend`, a CPU-only `HybridBackend`, and a `HybridBackend` on every Vulkan
//!    device present (NVIDIA GB10, Mesa lavapipe).
//! 2. The scans those passes perform, replayed through the typed Vulkan path with every scan
//!    forced onto the device, reproduce the passes' own results (lexical states, delimiter depths,
//!    struct layouts, Euler-tour depths) exactly.
//! 3. Randomised scans of every mapped monoid match `SequentialBackend` on every device.
//!
//! GPU cases are skipped when `GPUCC_PURE_SANDBOX` or `GPUCC_FORCE_CPU` is set. On a machine with
//! an NVIDIA device node and no ICD overrides, a missing NVIDIA or lavapipe device is a failure.

use gpucc_algebra::{
    AffineAlign, Bicyclic, ComputeBackend, DelimKind, DyckMonoid, EulerMonoid, FlatForest,
    GpuToken, LexEndo16, LivenessTransfer, Monoid, Opposite, ParallelCpuBackend, PolyHashEndo64,
    ProductBicyclic, SequentialBackend, align_up, cpu_parse_tu, lex_cpp20_source_states_with,
    lex_state, token_kind as k,
};
use gpucc_codegen::{EmitOptions, emit_target_artifact_with_backend};
use gpucc_fe::compile_pipeline;
use gpucc_hal::{
    DeviceKind, FusedFrontendOptions, GrainPolicy, GrainTable, HalConfig, HybridBackend,
    MemoryTransport, MonoidClass, Route, SelectionEnv, TuCodeDyckSummaries, TuDyckSummary,
    WaveBackend, WaveDevicePreference, select_backend,
};
use gpucc_ir::TargetArch;
use gpucc_vk::wave_batch::AdaptiveWaveEngine;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

/// Process-local lock serializing independent `VkInstance` lifecycles in this test binary.
static VK_TEST_LOCK: Mutex<()> = Mutex::new(());

fn lock_vk_test() -> MutexGuard<'static, ()> {
    VK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

// ============================================================================
// Corpora (copied from gpucc-codegen's tests so both crates compile the same programs)
// ============================================================================

struct Corpus {
    name: &'static str,
    tus: Vec<(String, String)>,
    targets: &'static [TargetArch],
}

impl Corpus {
    fn refs(&self) -> Vec<(&str, &str)> {
        self.tus
            .iter()
            .map(|(name, src)| (name.as_str(), src.as_str()))
            .collect()
    }

    fn total_bytes(&self) -> usize {
        self.tus.iter().map(|(_, src)| src.len()).sum()
    }
}

const HOST_TARGETS: &[TargetArch] = &[TargetArch::AArch64, TargetArch::X86_64];
const ALL_TARGETS: &[TargetArch] = &[TargetArch::AArch64, TargetArch::X86_64, TargetArch::Ptx];
const PTX_ONLY: &[TargetArch] = &[TargetArch::Ptx];

const MIX_TEMPLATE: &str =
    "template<typename T> T mix_t(T a, T b) { return (a + b) * (a - b + 3); }\n";

fn round3_function(t: usize, k: usize) -> String {
    format!(
        "int fn_{t}_{k}(int x, int y) {{\n\
            int acc = mix_t<int>(x + {k}, y + {t});\n\
            int i = 0;\n\
            while (i < 16) {{ acc = acc + (x * i) - (y + {k}); i = i + 1; }}\n\
            return acc;\n\
         }}\n"
    )
}

/// `gpucc-codegen/tests/redteam_regressions.rs::round3_parallel_64_tu_bit_exact_and_peephole_kernels`:
/// 64 TUs x 12 functions + the cross-TU `mix_t<int>` template.
fn round3_64_tu() -> Corpus {
    let tus = (0..64usize)
        .map(|t| {
            let mut src = String::from(MIX_TEMPLATE);
            for k in 0..12usize {
                src.push_str(&round3_function(t, k));
            }
            (format!("tu_{t}.c"), src)
        })
        .collect();
    Corpus {
        name: "round3 64-TU (768 functions)",
        tus,
        targets: HOST_TARGETS,
    }
}

/// The round3 program shape as one translation unit of 1024 functions.
/// At about 155 kB this corpus exceeds both hardware LexEndo16 grains.
fn round3_monolithic() -> Corpus {
    let mut src = String::from(MIX_TEMPLATE);
    for t in 0..64usize {
        for k in 0..16usize {
            src.push_str(&round3_function(t, k));
        }
    }
    Corpus {
        name: "round3 shape as 1 TU (1024 functions)",
        tus: vec![("monolith.c".to_string(), src)],
        targets: HOST_TARGETS,
    }
}

/// `gpucc-codegen/tests/end_to_end_toolchains.rs::HETEROGENEOUS_SHARED_HEADER_AND_KERNEL`.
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

fn heterogeneous_cuda() -> Corpus {
    Corpus {
        name: "heterogeneous kernel.cu (1 TU)",
        tus: vec![(
            "kernel.cu".to_string(),
            HETEROGENEOUS_SHARED_HEADER_AND_KERNEL.to_string(),
        )],
        targets: ALL_TARGETS,
    }
}

/// `end_to_end_toolchains.rs::cross_module_5_tu_template_monomorphization_deduplication`.
fn five_tu_templates() -> Corpus {
    const SCALE_ADD: &str = "template<typename T>\n\
        __host__ __device__ T scale_add(T a, T x, T y) { return a * x + y; }\n";
    let tail = [
        ("tu2.cu", "int tu2_fn(int x) { return scale_add<int>(2, x, 5); }\n"),
        ("tu3.cu", "int tu3_fn(int x) { return scale_add(3, x, 7); }\n"),
        ("tu4.cu", "long tu4_fn(long x) { return scale_add<long>(4, x, 9); }\n"),
        (
            "tu5.cu",
            "int tu5_fn(int x, long y) { return scale_add<int>(5, x, 1) + \
             (int)scale_add<long>(2, y, 3); }\n",
        ),
    ];
    let mut tus = vec![(
        "tu1.cu".to_string(),
        HETEROGENEOUS_SHARED_HEADER_AND_KERNEL.to_string(),
    )];
    for (name, body) in tail {
        tus.push((name.to_string(), format!("{SCALE_ADD}{body}")));
    }
    Corpus {
        name: "5-TU C++ template dedup (.cu)",
        tus,
        targets: ALL_TARGETS,
    }
}

/// `redteam_regressions.rs::critical2_3_6_high5_ptx_traps_and_configurable_gpu_arch`.
fn ptx_traps() -> Corpus {
    let src = r#"
        struct BigPair {
            long a;
            long b;
        };

        __device__ int dev_inc(int v) { return v + 1; }

        __global__ void byte_copy(const char* src, char* dst, int n) {
            int tid = threadIdx.x;
            if (tid < n) {
                dst[tid] = src[tid] + (char)dev_inc(0);
            }
        }

        __global__ void ptr_null_check(int* out, int val) {
            if ((out != (int*)0) && (val > 0)) {
                out[0] = val;
            }
        }

        __global__ void struct_by_val(struct BigPair p, long* out) {
            out[0] = p.a;
            out[1] = p.b;
        }
    "#;
    Corpus {
        name: "CUDA traps.cu (1 TU)",
        tus: vec![("traps.cu".to_string(), src.to_string())],
        targets: PTX_ONLY,
    }
}

/// `c99_abi_and_pic.rs::ptx_f64_double_kernel_verification`.
fn ptx_daxpy() -> Corpus {
    let src = r#"
        __global__ void daxpy_c99_kernel(
            uint32_t n,
            double alpha,
            const double* x,
            const double* y,
            double* out
        ) {
            uint32_t tid = (uint32_t)(blockIdx.x * blockDim.x + threadIdx.x);
            if (tid < n) {
                double v = alpha * x[tid] + y[tid];
                out[tid] = (v > 0.0) ? v : -v;
            }
        }
    "#;
    Corpus {
        name: "CUDA daxpy.cu f64 (1 TU)",
        tus: vec![("daxpy.cu".to_string(), src.to_string())],
        targets: PTX_ONLY,
    }
}

fn corpora() -> Vec<Corpus> {
    vec![
        round3_64_tu(),
        round3_monolithic(),
        heterogeneous_cuda(),
        five_tu_templates(),
        ptx_traps(),
        ptx_daxpy(),
    ]
}

// ============================================================================
// Backends under test
// ============================================================================

const CHILD_ENV: &str = "GPUCC_HAL_TEST_CHILD";
const COMPILE_TEST: &str = "compiled_artifacts_are_byte_identical_across_backends";
const REPLAY_TEST: &str = "pass_scans_replayed_on_vulkan_match_the_cpu_passes";
const RANDOM_TEST: &str = "randomized_typed_scans_match_sequential_on_every_backend";
const CONCURRENT_TEST: &str = "concurrent_typed_scans_share_one_engine_and_stay_exact";
const SELECT_TEST: &str = "select_backend_follows_the_environment_and_device_rules";
const FUSED_HAL_TEST: &str = "fused_multi_tu_frontend_wave_through_hal_is_bit_exact";

/// Same convention as gpucc-vk's tests: on a machine with an NVIDIA device node and no ICD
/// overrides, both the NVIDIA GPU and Mesa lavapipe must be present.
fn expect_dual_default_icds() -> bool {
    std::path::Path::new("/dev/nvidia0").exists()
        && SelectionEnv::from_process_env().forbids_vulkan().is_none()
        && std::env::var_os("VULKAN_LIB").is_none()
        && std::env::var_os("VK_DRIVER_FILES").is_none()
        && std::env::var_os("VK_ICD_FILENAMES").is_none()
}

/// One Vulkan engine per device for the whole test binary; every test builds its own
/// `HybridBackend` (own counters and buffer pools) on top of these shared engines.
fn device_engines() -> &'static [(String, Arc<AdaptiveWaveEngine>)] {
    static ENGINES: OnceLock<Vec<(String, Arc<AdaptiveWaveEngine>)>> = OnceLock::new();
    ENGINES.get_or_init(|| {
        if let Some(var) = SelectionEnv::from_process_env().forbids_vulkan() {
            eprintln!("SKIP all Vulkan cases: {var} is set");
            return Vec::new();
        }
        let mut engines = Vec::new();
        for (label, preference) in [
            ("NVIDIA GPU", WaveDevicePreference::NameContains("nvidia".to_string())),
            ("Mesa lavapipe", WaveDevicePreference::Kind(DeviceKind::Cpu)),
        ] {
            let backend = HybridBackend::new(HalConfig::for_device(preference));
            match (backend.vulkan_device(), backend.wave_engine()) {
                (Some(probe), Some(engine)) => {
                    assert!(probe.supports_gpucc_bda_compute());
                    if backend.memory_transport() == Some(MemoryTransport::ZeroCopyUma) {
                        assert!(probe.has_coherent_cached_unified_memory());
                    }
                    let name = format!(
                        "{} (Vulkan {})",
                        probe.device_name,
                        probe.api_version_string()
                    );
                    engines.push((name, Arc::clone(engine)));
                }
                _ => {
                    let reason = backend.cpu_reason().unwrap_or("no reason").to_string();
                    assert!(
                        !expect_dual_default_icds(),
                        "expected a live {label} Vulkan 1.4 device: {reason}"
                    );
                    eprintln!("SKIP {label}: {reason}");
                }
            }
        }
        engines
    })
}

/// A fresh `HybridBackend` per device, sharing that device's engine.
fn device_backends(grain: GrainPolicy) -> Vec<(String, HybridBackend)> {
    device_engines()
        .iter()
        .map(|(name, engine)| {
            let config = HalConfig {
                grain,
                ..HalConfig::default()
            };
            let backend = HybridBackend::with_wave_engine(Arc::clone(engine), config);
            assert!(backend.is_vulkan());
            (name.clone(), backend)
        })
        .collect()
}

/// Every scan of a mapped monoid goes to the device.
fn everything_on_gpu() -> GrainPolicy {
    GrainPolicy::Fixed(GrainTable::uniform(1))
}

fn cpu_only_hybrid() -> HybridBackend {
    HybridBackend::cpu_only(ParallelCpuBackend::default())
}

// ============================================================================
// 1. Whole-pipeline byte identity
// ============================================================================

fn compile_corpus<B: ComputeBackend>(corpus: &Corpus, backend: &B) -> (Vec<Vec<u8>>, Duration) {
    let started = Instant::now();
    let pipeline = compile_pipeline(&corpus.refs(), backend)
        .unwrap_or_else(|e| panic!("{}: compile_pipeline failed: {e}", corpus.name))
        .into_mir_pipeline();
    let opts = EmitOptions::default();
    let artifacts = corpus
        .targets
        .iter()
        .map(|&target| {
            emit_target_artifact_with_backend(&pipeline, target, &opts, backend)
                .unwrap_or_else(|e| panic!("{}: emit {target:?} failed: {e}", corpus.name))
        })
        .collect();
    (artifacts, started.elapsed())
}

fn assert_same_artifacts(corpus: &Corpus, label: &str, got: &[Vec<u8>], reference: &[Vec<u8>]) {
    assert_eq!(got.len(), reference.len());
    for ((target, got), reference) in corpus.targets.iter().zip(got).zip(reference) {
        assert!(!reference.is_empty(), "{}: empty {target:?} artifact", corpus.name);
        assert!(
            got == reference,
            "{}: {target:?} artifact from {label} differs from SequentialBackend \
             ({} vs {} bytes)",
            corpus.name,
            got.len(),
            reference.len()
        );
    }
}

#[test]
fn compiled_artifacts_are_byte_identical_across_backends() {
    let _vk_guard = lock_vk_test();
    let par = ParallelCpuBackend::default();
    let hybrid_cpu = cpu_only_hybrid();
    // Default grain policy: exactly what `select_backend()` would hand the compiler.
    let devices = device_backends(GrainPolicy::default());

    let mut header = vec![
        "SequentialBackend".to_string(),
        format!("ParallelCpuBackend x{}", par.num_threads),
        "Hybrid (CPU only)".to_string(),
    ];
    header.extend(devices.iter().map(|(name, _)| format!("Hybrid on {name}")));

    let mut rows = Vec::new();
    for corpus in corpora() {
        let (reference, seq_time) = compile_corpus(&corpus, &SequentialBackend);
        let mut times = vec![seq_time];

        let (artifacts, time) = compile_corpus(&corpus, &par);
        assert_same_artifacts(&corpus, "ParallelCpuBackend", &artifacts, &reference);
        times.push(time);

        let (artifacts, time) = compile_corpus(&corpus, &hybrid_cpu);
        assert_same_artifacts(&corpus, "HybridBackend (CPU only)", &artifacts, &reference);
        times.push(time);

        for (name, backend) in &devices {
            let (artifacts, time) = compile_corpus(&corpus, backend);
            assert_same_artifacts(&corpus, name, &artifacts, &reference);
            times.push(time);
        }

        let bytes: usize = reference.iter().map(Vec::len).sum();
        rows.push((corpus, bytes, times));
    }

    // Check the actual compilation, independently of the direct scan replay.
    // Only the monolithic TU crosses a hardware grain: both scans on UMA,
    // but only the lexer when staging. A software ICD must not dispatch them.
    for (name, backend) in &devices {
        let stats = backend.stats();
        let gpu = backend.vulkan_device().unwrap().device_kind != DeviceKind::Cpu;
        let lexer = u64::from(gpu);
        let product = u64::from(gpu && 67_615 >= backend.grain().product_bicyclic);
        assert_eq!(stats.class(MonoidClass::LexEndo16).calls(Route::Gpu), lexer);
        assert_eq!(
            stats.class(MonoidClass::ProductBicyclic).calls(Route::Gpu),
            product
        );
        assert_eq!(stats.gpu_scans(), lexer + product, "{name}:\n{stats}");
        assert!(
            stats.total_calls() > 0 && stats.compile_batches > 0,
            "{name}:\n{stats}"
        );
        assert_eq!(stats.cpu_opaque_type_scans(), 0, "{name}:\n{stats}");
        assert!(stats.last_gpu_error.is_none(), "{name}:\n{stats}");
    }
    assert_eq!(hybrid_cpu.stats().gpu_scans(), 0);

    let profile = if cfg!(debug_assertions) { "debug" } else { "release" };
    println!(
        "\nWall time of compile_pipeline + emit for every listed target: ONE run per cell, \
         {profile} profile, not a benchmark."
    );
    println!("All artifacts byte-identical to SequentialBackend's.");
    for (corpus, bytes, times) in &rows {
        println!(
            "  {} [{} TU, {} source bytes, targets {:?}, {} artifact bytes]",
            corpus.name,
            corpus.tus.len(),
            corpus.total_bytes(),
            corpus.targets,
            bytes
        );
        for (label, time) in header.iter().zip(times) {
            println!("    {:<52} {:>10.3} ms", label, time.as_secs_f64() * 1e3);
        }
    }
}

// ============================================================================
// 2. Pass scans replayed through the typed Vulkan path
// ============================================================================

fn product_of(kind: u16) -> ProductBicyclic {
    let mut lanes = [Bicyclic::identity(); 3];
    match kind {
        k::LBRACE => lanes[0].opens = 1,
        k::RBRACE => lanes[0].closes = 1,
        k::LPAREN => lanes[1].opens = 1,
        k::RPAREN => lanes[1].closes = 1,
        k::LBRACKET => lanes[2].opens = 1,
        k::RBRACKET => lanes[2].closes = 1,
        _ => {}
    }
    ProductBicyclic(lanes)
}

fn untagged_of(t: &GpuToken) -> Bicyclic {
    match t.kind {
        k::LBRACE | k::LPAREN | k::LBRACKET | k::LAUNCH => Bicyclic::new(0, 1),
        k::RBRACE | k::RPAREN | k::RBRACKET | k::END_LAUNCH => Bicyclic::new(1, 0),
        k::LT if t.flags & GpuToken::ANGLE != 0 => Bicyclic::new(0, 1),
        k::GT if t.flags & GpuToken::ANGLE != 0 => Bicyclic::new(1, 0),
        _ => Bicyclic::identity(),
    }
}

// The algebra lexer returns inclusive states. Pass consumers need the state
// entering each physical byte, including splices and raw-string interiors.
fn entering_states(src: &[u8], backend: &impl ComputeBackend) -> Vec<u8> {
    let mut states =
        lex_cpp20_source_states_with(src, |actions| Ok(backend.inclusive_scan(actions))).unwrap();
    if !states.is_empty() {
        states.rotate_right(1);
        states[0] = lex_state::CODE;
    }
    states
}

/// Check the complete parse wave against the CPU oracle, then replay the
/// underlying monoids through HAL's typed path. Count only typed scans.
fn replay_tu(hal: &HybridBackend, src: &str) -> u64 {
    let seq = SequentialBackend;
    let bytes = src.as_bytes();
    let mut scans = 0u64;
    let mut count = |len: usize| scans += u64::from(len > 0);
    let tree = cpu_parse_tu(bytes);
    let wave = hal.gpu_parse_frontend_wave(&[bytes]).unwrap();
    let got = wave.tu(0).unwrap();
    assert_eq!(got.tokens, tree.tokens);
    assert_eq!(got.depth, tree.depth);
    assert_eq!(got.match_idx, tree.match_idx);
    assert_eq!(got.parent_open, tree.parent_open);
    assert_eq!(got.nodes, tree.nodes);
    assert_eq!(wave.report.gpu_dispatches > 0, hal.is_vulkan());
    assert_eq!(wave.report.queue_submits, u32::from(hal.is_vulkan()));

    // For these unspliced corpora, compare the inclusive production path
    // with the exclusive prefix entering each byte, not the same rotation.
    let actions: Vec<_> = bytes
        .iter()
        .copied()
        .map(LexEndo16::from_source_byte)
        .collect();
    let entering: Vec<_> = seq
        .exclusive_scan(&actions)
        .iter()
        .map(|prefix| prefix.eval(lex_state::CODE))
        .collect();
    count(bytes.len());
    assert_eq!(entering_states(bytes, hal), entering);

    // Compare the three independent delimiter families, then project the
    // complete forest (including launch and template angles) to one depth.
    let product: Vec<_> = got.tokens.iter().map(|t| product_of(t.kind)).collect();
    count(product.len());
    let prefixes = hal.exclusive_scan_static(&product);
    let mut depth = [0u32; 3];
    for (prefix, tok) in prefixes.iter().zip(&tree.tokens) {
        assert_eq!(prefix.0.map(|p| p.opens), depth);
        match tok.kind {
            k::LBRACE => depth[0] += 1,
            k::RBRACE => depth[0] -= 1,
            k::LPAREN => depth[1] += 1,
            k::RPAREN => depth[1] -= 1,
            k::LBRACKET => depth[2] += 1,
            k::RBRACKET => depth[2] -= 1,
            _ => {}
        }
    }
    assert_eq!(depth, [0; 3]);
    let untagged: Vec<_> = got.tokens.iter().map(untagged_of).collect();
    count(untagged.len());
    let (prefixes, total) = hal.exclusive_scan_with_total_static(&untagged);
    let depth: Vec<u32> = prefixes.iter().map(|prefix| prefix.opens).collect();
    assert_eq!(depth, tree.depth, "Pass 2 nesting depths differ");
    assert_eq!(total, Bicyclic::identity(), "balanced source must reduce to the identity");

    let forest = FlatForest::from_parents(got.parent_open).unwrap();
    let weights: Vec<_> = forest
        .to_euler_brackets()
        .into_iter()
        .map(|e| e.to_euler_monoid())
        .collect();
    count(weights.len());
    let scan = hal.exclusive_scan_static(&weights);
    let mut stack = Vec::new();
    for (event, prefix) in weights.iter().zip(scan) {
        if *event == EulerMonoid::enter() {
            let v = prefix.enter_count as usize;
            assert_eq!(prefix.delta_depth as u32, forest.depth[v]);
            stack.push(v);
        } else {
            let v = stack.pop().unwrap();
            assert_eq!(prefix.enter_count - v as u32, forest.subtree_size[v]);
        }
    }
    assert!(stack.is_empty());

    // Compare AffineAlign with the scalar C layout recurrence.
    let fields: Vec<(u32, u32)> = bytes
        .iter()
        .take(20_000)
        .map(|&b| (1u32 << (b % 5), u32::from(b % 23) + 1))
        .collect();
    let elems: Vec<AffineAlign> = fields
        .iter()
        .map(|&(align, size)| AffineAlign::field(align, size))
        .collect();
    count(elems.len());
    let (prefixes, total) = hal.exclusive_scan_with_total_static(&elems);
    let (mut raw_size, mut max_align) = (0, 1);
    for (prefix, &(align, size)) in prefixes.iter().zip(&fields) {
        let offset = align_up(raw_size, align);
        assert_eq!(align_up(prefix.apply(0), align), offset);
        max_align = max_align.max(align);
        raw_size = offset + size;
    }
    assert_eq!(total.align, max_align);
    assert_eq!(total.apply(0), raw_size);
    assert_eq!(
        align_up(total.apply(0), total.align),
        align_up(raw_size, max_align)
    );
    scans
}

#[test]
fn pass_scans_replayed_on_vulkan_match_the_cpu_passes() {
    let _vk_guard = lock_vk_test();
    let devices = device_backends(everything_on_gpu());
    if devices.is_empty() {
        eprintln!("SKIP {REPLAY_TEST}: no Vulkan device under test");
    }
    let corpora = corpora();
    for (name, hal) in &devices {
        let started = Instant::now();
        let mut expected = 0u64;
        for corpus in &corpora {
            for (_, src) in &corpus.tus {
                expected += replay_tu(hal, src);
            }
        }
        let stats = hal.stats();
        assert_eq!(stats.gpu_scans(), expected, "{name}: every scan must run on Vulkan\n{stats}");
        assert_eq!(stats.cpu_calls(), 0, "{name}:\n{stats}");
        assert!(stats.last_gpu_error.is_none(), "{name}:\n{stats}");
        assert!(stats.unified_buffer_reuses > stats.unified_buffer_allocations, "{name}:\n{stats}");
        for class in [
            MonoidClass::LexEndo16,
            MonoidClass::ProductBicyclic,
            MonoidClass::Bicyclic,
            MonoidClass::EulerMonoid,
            MonoidClass::AffineAlign,
        ] {
            assert!(stats.class(class).calls(Route::Gpu) > 0, "{name}: {class:?}\n{stats}");
        }
        println!(
            "{name}: {expected} pass scans replayed on Vulkan, all bit-exact, in {:.1} ms \
             (single run)\n{stats}",
            started.elapsed().as_secs_f64() * 1e3
        );
    }

    // The same replay on a CPU-only backend exercises the fallback half of the typed path.
    let cpu = cpu_only_hybrid();
    let mut expected = 0u64;
    for corpus in corpora.iter().filter(|corpus| corpus.tus.len() < 8) {
        for (_, src) in &corpus.tus {
            expected += replay_tu(&cpu, src);
        }
    }
    let stats = cpu.stats();
    assert_eq!(stats.gpu_scans(), 0);
    assert_eq!(stats.cpu_calls(), expected);
}

// ============================================================================
// 3. Randomised scans of every mapped monoid
// ============================================================================

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }
}

fn random_lexer_window(rng: &mut Rng) -> LexEndo16 {
    const BYTES: &[u8] = b"/*\"'\\\nR(x) #";
    let pick = |rng: &mut Rng| BYTES[rng.below(BYTES.len() as u64) as usize];
    let mut action = LexEndo16::IDENTITY;
    for _ in 0..3 {
        action = action.combine(&LexEndo16::from_source_byte(pick(rng)));
    }
    action
}

fn random_affine(rng: &mut Rng) -> AffineAlign {
    AffineAlign::field(1 << rng.below(7), rng.below(257) as u32)
}

fn random_bicyclic(rng: &mut Rng) -> Bicyclic {
    Bicyclic {
        closes: rng.below(3) as u32,
        opens: rng.below(3) as u32,
    }
}

fn random_product(rng: &mut Rng) -> ProductBicyclic {
    ProductBicyclic([random_bicyclic(rng), random_bicyclic(rng), random_bicyclic(rng)])
}

fn random_euler(rng: &mut Rng) -> EulerMonoid {
    EulerMonoid {
        delta_depth: rng.below(7) as i32 - 3,
        enter_count: rng.below(3) as u32,
    }
}

fn random_lex_endo16(rng: &mut Rng) -> LexEndo16 {
    const BYTES: &[u8] = b"/*\"'\\\nR(x)01{}+-#";
    LexEndo16::from_source_byte(BYTES[rng.below(BYTES.len() as u64) as usize])
}

fn random_poly_hash(rng: &mut Rng) -> PolyHashEndo64 {
    PolyHashEndo64::from_byte(rng.below(256) as u8)
}

fn check_scans<M>(label: &str, hal: &HybridBackend, len: usize, sample: fn(&mut Rng) -> M) -> u64
where
    M: Monoid + PartialEq + core::fmt::Debug + 'static,
{
    let mut rng = Rng(0xC0FF_EE00 ^ (len as u64).wrapping_mul(0x9E37_79B9));
    let items: Vec<M> = (0..len).map(|_| sample(&mut rng)).collect();
    let what = std::any::type_name::<M>();
    assert!(
        hal.inclusive_scan_static(&items) == SequentialBackend.inclusive_scan(&items),
        "{label}: inclusive scan of {len} x {what} differs"
    );
    let (prefixes, total) = hal.exclusive_scan_with_total_static(&items);
    let (ref_prefixes, ref_total) = SequentialBackend.exclusive_scan_with_total(&items);
    assert!(prefixes == ref_prefixes, "{label}: exclusive scan of {len} x {what} differs");
    assert_eq!(total, ref_total, "{label}: total of {len} x {what} differs");
    assert!(hal.exclusive_scan_static(&items) == ref_prefixes);
    3
}

/// Lengths around the kernel workgroup, the parallel codec grain and the pool sizes.
const RANDOM_LENGTHS: [usize; 11] =
    [1, 2, 3, 255, 256, 257, 4_097, 16_385, 65_537, 131_073, 300_001];

fn check_all_monoids(label: &str, hal: &HybridBackend) -> u64 {
    let mut scans = 0;
    for len in RANDOM_LENGTHS {
        scans += check_scans(label, hal, len, random_lex_endo16);
        scans += check_scans(label, hal, len, random_lexer_window);
        scans += check_scans(label, hal, len, random_affine);
        scans += check_scans(label, hal, len, random_bicyclic);
        scans += check_scans(label, hal, len, random_product);
        scans += check_scans(label, hal, len, random_poly_hash);
        scans += check_scans(label, hal, len, random_euler);
    }
    // Empty inputs take the CPU route and must still be right.
    let empty: [LexEndo16; 0] = [];
    assert!(hal.inclusive_scan_static(&empty).is_empty());
    let (prefixes, total) = hal.exclusive_scan_with_total_static(&empty);
    assert!(prefixes.is_empty() && total == LexEndo16::identity());
    scans
}

#[test]
fn randomized_typed_scans_match_sequential_on_every_backend() {
    let _vk_guard = lock_vk_test();
    for (name, hal) in device_backends(everything_on_gpu()) {
        let scans = check_all_monoids(&name, &hal);
        let stats = hal.stats();
        assert_eq!(stats.gpu_scans(), scans, "{name}:\n{stats}");
        assert_eq!(stats.calls(Route::CpuBelowGrain), 2, "{name}: the two empty scans\n{stats}");
        assert_eq!(stats.cpu_calls(), 2, "{name}:\n{stats}");
        assert!(stats.last_gpu_error.is_none(), "{name}:\n{stats}");
        println!("{name}: {scans} randomised typed scans bit-exact on Vulkan");
    }
    let cpu = cpu_only_hybrid();
    let scans = check_all_monoids("CPU only", &cpu);
    assert_eq!(cpu.stats().gpu_scans(), 0);
    assert_eq!(cpu.stats().cpu_calls(), scans + 2);
}

// ============================================================================
// 4. Routing: fallbacks are taken, exact, and counted
// ============================================================================

#[test]
fn fallback_routes_are_exact_and_counted_per_monoid() {
    let _vk_guard = lock_vk_test();
    let grain = GrainPolicy::Fixed(GrainTable::uniform(1_000));
    let mut backends = device_backends(grain);
    let forced_cpu = HalConfig {
        grain,
        ..HalConfig::for_device(WaveDevicePreference::ForceCpu)
    };
    backends.push(("CPU only".to_string(), HybridBackend::new(forced_cpu)));
    for (name, hal) in backends {
        let on_device = hal.is_vulkan();
        let big_route = if on_device { Route::Gpu } else { Route::CpuNoDevice };

        // Below the grain.
        let few: Vec<Bicyclic> = (0..10).map(|_| Bicyclic { closes: 0, opens: 1 }).collect();
        assert_eq!(hal.inclusive_scan_static(&few), SequentialBackend.inclusive_scan(&few));
        // At the grain.
        let many: Vec<Bicyclic> = (0..1_000).map(|_| Bicyclic { closes: 0, opens: 1 }).collect();
        assert_eq!(hal.planned_route::<Bicyclic>(many.len()), big_route);
        assert_eq!(hal.inclusive_scan_static(&many), SequentialBackend.inclusive_scan(&many));

        // A monoid with no GPU kernel: the tagged Dyck monoid of Pass 2.
        let dyck: Vec<DyckMonoid> = (0..3_000)
            .map(|i| {
                if i % 2 == 0 {
                    DyckMonoid::open(DelimKind::Paren)
                } else {
                    DyckMonoid::close(DelimKind::Paren)
                }
            })
            .collect();
        assert_eq!(hal.planned_route::<DyckMonoid>(dyck.len()), Route::CpuNoKernel);
        assert_eq!(hal.inclusive_scan_static(&dyck), SequentialBackend.inclusive_scan(&dyck));

        // Outside the exact domain of the EulerMonoid embedding (sum of |delta| exceeds i32::MAX)
        // although no partial sum overflows: the native Euler kernel must handle this exactly.
        let swing: Vec<EulerMonoid> = (0..2_000)
            .map(|i| EulerMonoid {
                delta_depth: if i % 2 == 0 { i32::MAX } else { -i32::MAX },
                enter_count: 1,
            })
            .collect();
        assert_eq!(
            hal.exclusive_scan_with_total_static(&swing),
            SequentialBackend.exclusive_scan_with_total(&swing)
        );

        // The trait path: same results, counted as opaque (or no-device) when large enough.
        assert_eq!(hal.inclusive_scan(&many), SequentialBackend.inclusive_scan(&many));
        assert_eq!(hal.exclusive_scan(&few), SequentialBackend.exclusive_scan(&few));
        assert_eq!(hal.inclusive_scan(&dyck), SequentialBackend.inclusive_scan(&dyck));
        assert_eq!(hal.reduce(&many), SequentialBackend.reduce(&many));
        let heads: Vec<bool> = (0..many.len()).map(|i| i % 97 == 0).collect();
        assert_eq!(
            hal.segmented_inclusive_scan(&many, &heads),
            SequentialBackend.segmented_inclusive_scan(&many, &heads)
        );
        let reversed: Vec<Opposite<Bicyclic>> = many.iter().map(|&b| Opposite(b)).collect();
        assert_eq!(hal.inclusive_scan(&reversed), SequentialBackend.inclusive_scan(&reversed));

        let stats = hal.stats();
        let bicyclic = stats.class(MonoidClass::Bicyclic);
        if on_device {
            // Typed and trait call of `few` stay below grain; BOTH typed and trait `many` run on GPU!
            assert_eq!(bicyclic.calls(Route::CpuBelowGrain), 2, "{name}:\n{stats}");
            assert_eq!(bicyclic.calls(Route::Gpu), 2, "{name}:\n{stats}");
            assert_eq!(bicyclic.calls(Route::CpuOpaqueType), 0, "{name}:\n{stats}");
        } else {
            // Without a device the length is irrelevant: all four scans report "no device".
            assert_eq!(bicyclic.calls(Route::CpuNoDevice), 4, "{name}:\n{stats}");
        }
        assert_eq!(bicyclic.calls(Route::CpuReduce), 1, "{name}:\n{stats}");
        assert_eq!(bicyclic.total_calls(), 5, "{name}:\n{stats}");
        assert_eq!(bicyclic.max_len, 1_000);
        assert_eq!(stats.class(MonoidClass::DyckMonoid).calls(Route::CpuNoKernel), 2);
        assert_eq!(stats.class(MonoidClass::Flagged).calls(Route::CpuNoKernel), 1);
        assert_eq!(stats.class(MonoidClass::Opposite).calls(Route::CpuNoKernel), 1);
        assert_eq!(stats.cpu_no_kernel_scans(), 4, "{name}:\n{stats}");
        let euler_route = if on_device {
            Route::Gpu
        } else {
            Route::CpuNoDevice
        };
        assert_eq!(
            stats.class(MonoidClass::EulerMonoid).calls(euler_route),
            1,
            "{name}:\n{stats}"
        );
        assert_eq!(
            stats.gpu_scans(),
            3 * u64::from(on_device),
            "{name}:\n{stats}"
        );
        assert!(stats.parallel_map_calls >= 2, "segmented scan maps twice");
    }
}

#[test]
fn frontend_lexer_generators_use_the_kernel_slice_directly() {
    // The new alphabet has one generator per byte; raw-string resets and
    // the first byte of a literal suffix are the only contextual overrides.
    let mut generators: Vec<_> = (0..=255).map(LexEndo16::from_source_byte).collect();
    let mut src = b"1e+'5 R\"(abc)\"_suffix".to_vec();
    for b in b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_$" {
        src.extend([b' ', b'"', b'"', *b]);
    }
    lex_cpp20_source_states_with(&src, |actions| {
        generators.extend_from_slice(actions);
        Ok(SequentialBackend.inclusive_scan(actions))
    })
    .unwrap();
    generators.sort_unstable_by_key(|g| g.0);
    generators.dedup();
    let wire = Monoid::as_lex_endo16_slice(&generators).unwrap();
    assert!(std::ptr::eq(wire, generators.as_slice()));
    assert_eq!(size_of::<LexEndo16>(), 8);
    for a in wire {
        for b in wire {
            let ab = a.combine(b);
            for q in 0..16 {
                assert_eq!(ab.eval(q), b.eval(a.eval(q)));
            }
        }
    }
}

#[test]
fn lexical_states_describe_the_context_before_each_byte() {
    use lex_state::*;

    // Independent of both the transition builder and the prefix-scan implementation.
    let cases: &[(&[u8], &[u8])] = &[
        (b"", &[]),
        (b"{", &[CODE]),
        (b"\"a\"", &[CODE, STR, STR]),
        (
            b"/*x*/{",
            &[CODE, SLASH, BLOCK_COM, BLOCK_COM, BLOCK_STAR, CODE],
        ),
        (b"1'000", &[CODE, PP_NUM, PP_NUM_SEP, PP_NUM, PP_NUM]),
        (b"u8'a'", &[CODE, PREFIX_U, PREFIX_L_U_U8, CHR, CHR]),
    ];
    let parallel = ParallelCpuBackend::with_threads(4);
    let hal = HybridBackend::cpu_only(parallel);
    for &(src, entering) in cases {
        assert_eq!(
            entering_states(src, &SequentialBackend),
            entering,
            "sequential: {src:?}"
        );
        assert_eq!(
            entering_states(src, &parallel),
            entering,
            "parallel: {src:?}"
        );
        assert_eq!(entering_states(src, &hal), entering, "HAL: {src:?}");
    }
}

#[test]
fn lexer_scan_uses_the_direct_lex_endo16_grain_and_class() {
    let _vk_guard = lock_vk_test();
    let src = b"1e+'5 /* comment */ u8'x' R\"(raw)\"";
    let grain = GrainPolicy::Fixed(GrainTable {
        lex_endo16: src.len(),
        ..GrainTable::NEVER
    });
    let mut backends = device_backends(grain);
    backends.push((
        "CPU only".into(),
        HybridBackend::new(HalConfig {
            device: WaveDevicePreference::ForceCpu,
            grain,
            ..HalConfig::default()
        }),
    ));
    for (name, hal) in backends {
        assert_eq!(hal.fused_wave_gpu_min_grain(), src.len());
        for input in [&src[..0], &src[..1], &src[..src.len() - 1], &src[..]] {
            hal.reset_stats();
            if input.is_empty() {
                assert!(hal.inclusive_scan::<LexEndo16>(&[]).is_empty());
            }
            let states = entering_states(input, &hal);
            assert_eq!(states, entering_states(input, &SequentialBackend));
            let route = if !hal.is_vulkan() {
                Route::CpuNoDevice
            } else if input.len() < src.len() {
                Route::CpuBelowGrain
            } else {
                Route::Gpu
            };
            let stats = hal.stats();
            let lex = stats.class(MonoidClass::LexEndo16);
            assert_eq!(stats.total_calls(), 1, "{name}: {stats}");
            assert_eq!(lex.calls(route), 1, "{name}: {stats}");
            assert_eq!(lex.elements(route), input.len() as u64, "{name}: {stats}");
        }
    }
}

#[test]
fn monoid_classes_track_shared_algebra_types() {
    // All frontend monoids use the shared algebra types.
    assert_eq!(MonoidClass::of::<LexEndo16>(), MonoidClass::LexEndo16);
    assert_eq!(MonoidClass::of::<AffineAlign>(), MonoidClass::AffineAlign);
    assert_eq!(MonoidClass::of::<Bicyclic>(), MonoidClass::Bicyclic);
    assert_eq!(MonoidClass::of::<ProductBicyclic>(), MonoidClass::ProductBicyclic);
    assert_eq!(MonoidClass::of::<EulerMonoid>(), MonoidClass::EulerMonoid);
    assert_eq!(MonoidClass::of::<DyckMonoid>(), MonoidClass::DyckMonoid);
    assert_eq!(MonoidClass::of::<LivenessTransfer>(), MonoidClass::LivenessTransfer);
    assert_eq!(
        MonoidClass::of::<Opposite<LivenessTransfer>>(),
        MonoidClass::OppositeLivenessTransfer
    );
    assert_eq!(
        MonoidClass::of::<gpucc_algebra::MinAnsvKey>(),
        MonoidClass::MinAnsvKey
    );
    assert_eq!(
        MonoidClass::of::<gpucc_algebra::FlaggedMonoid<Bicyclic>>(),
        MonoidClass::Flagged
    );
    assert_eq!(MonoidClass::of::<Opposite<Bicyclic>>(), MonoidClass::Opposite);
    assert_eq!(
        MonoidClass::of::<gpucc_vk::LexEndo16>(),
        MonoidClass::LexEndo16
    );
    assert_eq!(
        MonoidClass::of::<gpucc_vk::PolyHashEndo64>(),
        MonoidClass::PolyHashEndo64
    );
    assert_eq!(
        MonoidClass::from_type_name(std::any::type_name::<LexEndo16>()),
        MonoidClass::LexEndo16
    );
    for class in MonoidClass::ALL {
        assert_eq!(
            class.kernel().is_some(),
            GrainTable::uniform(1).for_class(class).is_some(),
            "{class:?}"
        );
    }
}

/// Check the compilation's actual trait routing separately from the
/// resident parse wave and the explicit monoid replay on each corpus.
#[test]
fn trait_path_census_of_the_compile_pipeline() {
    let _vk_guard = lock_vk_test();
    let mut backends = device_backends(GrainPolicy::default());
    backends.push(("CPU only".into(), cpu_only_hybrid()));
    let corpora = corpora();
    assert!(
        corpora
            .iter()
            .any(|c| c.tus.len() == 1 && c.total_bytes() > 128 * 1024)
    );
    for (name, hal) in &backends {
        for corpus in &corpora {
            hal.reset_stats();
            let _ = compile_corpus(corpus, hal);
            let stats = hal.stats();
            println!("\n[{name}] trait-path census: {}\n{stats}", corpus.name);
            // A replay alone would still pass if the compiler stopped using
            // its backend. Count the actual calls: one set for a single TU,
            // no recursive dispatch from workers in the multi-TU path.
            let single = u64::from(corpus.tus.len() == 1);
            let lexer = stats.class(MonoidClass::LexEndo16);
            let product = stats.class(MonoidClass::ProductBicyclic);
            let dyck = stats.class(MonoidClass::DyckMonoid);
            assert_eq!(lexer.total_calls(), single, "{name}:\n{stats}");
            assert_eq!(product.total_calls(), single, "{name}:\n{stats}");
            assert_eq!(dyck.total_calls(), single, "{name}:\n{stats}");
            assert_eq!(dyck.calls(Route::CpuNoKernel), single);
            assert_eq!(lexer.max_len, single * corpus.total_bytes() as u64);
            assert_eq!(product.max_len, dyck.max_len);
            let lex_route = hal.planned_route::<LexEndo16>(lexer.max_len as usize);
            let product_route = hal.planned_route::<ProductBicyclic>(product.max_len as usize);
            assert_eq!(lexer.calls(lex_route), single);
            assert_eq!(product.calls(product_route), single);
            let gpu = u64::from(lex_route == Route::Gpu) + u64::from(product_route == Route::Gpu);
            assert_eq!(stats.gpu_scans(), single * gpu, "{name}:\n{stats}");
            assert!(stats.compile_batches >= 3, "{name}:\n{stats}");
            assert_eq!(stats.cpu_opaque_type_scans(), 0, "{name}:\n{stats}");
            assert!(stats.last_gpu_error.is_none(), "{name}:\n{stats}");

            hal.reset_stats();
            let sources: Vec<_> = corpus.tus.iter().map(|(_, src)| src.as_bytes()).collect();
            let wave = hal.gpu_parse_frontend_wave(&sources).unwrap();
            assert_eq!(wave.tu_count(), sources.len());
            assert_eq!(wave.report.queue_submits, u32::from(hal.is_vulkan()));
            assert_eq!(wave.report.gpu_dispatches > 0, hal.is_vulkan());
            // Three independent TU batches: compute CPU columns, per-byte
            // lexical actions and per-token delimiter actions in parallel.
            let parsed = hal.parallel_compile_items(&sources, |_, src| cpu_parse_tu(src));
            let lex = hal.parallel_compile_items(&sources, |_, src| {
                src.iter()
                    .copied()
                    .map(LexEndo16::from_source_byte)
                    .collect::<Vec<_>>()
            });
            let product = hal.parallel_compile_items(&parsed, |_, tree| {
                tree.tokens
                    .iter()
                    .map(|t| product_of(t.kind))
                    .collect::<Vec<_>>()
            });
            for (i, tree) in parsed.iter().enumerate() {
                assert_eq!(wave.tu(i).unwrap().tokens, tree.tokens);
            }
            // Flattening a multi-TU wave must not recursively dispatch a
            // separate typed scan from each parallel worker.
            let mut expected_gpu = 0;
            if sources.len() == 1 {
                let lex_route = hal.planned_route::<LexEndo16>(lex[0].len());
                let product_route = hal.planned_route::<ProductBicyclic>(product[0].len());
                assert_eq!(
                    hal.inclusive_scan(&lex[0]),
                    SequentialBackend.inclusive_scan(&lex[0])
                );
                assert_eq!(
                    hal.inclusive_scan(&product[0]),
                    SequentialBackend.inclusive_scan(&product[0])
                );
                let tagged: Vec<_> = product[0]
                    .iter()
                    .map(|p| {
                        for (kind, lane) in p.0.iter().enumerate() {
                            let tag = DelimKind::from_u8(kind as u8);
                            if lane.opens != 0 {
                                return DyckMonoid::open(tag);
                            }
                            if lane.closes != 0 {
                                return DyckMonoid::close(tag);
                            }
                        }
                        DyckMonoid::identity()
                    })
                    .collect();
                assert_eq!(
                    hal.inclusive_scan(&tagged).last(),
                    Some(&DyckMonoid::identity())
                );
                let stats = hal.stats();
                assert_eq!(stats.class(MonoidClass::LexEndo16).calls(lex_route), 1);
                assert_eq!(
                    stats
                        .class(MonoidClass::ProductBicyclic)
                        .calls(product_route),
                    1
                );
                assert_eq!(
                    stats
                        .class(MonoidClass::DyckMonoid)
                        .calls(Route::CpuNoKernel),
                    1
                );
                if corpus.total_bytes() > 128 * 1024 {
                    assert!(corpus.total_bytes() > GrainTable::MEASURED_DISCRETE_STAGED.lex_endo16);
                    match hal.vulkan_device().map(|d| d.device_kind) {
                        Some(DeviceKind::Cpu) => assert_eq!(lex_route, Route::CpuBelowGrain),
                        Some(_) => {
                            assert_eq!(lex_route, Route::Gpu);
                            assert_eq!(
                                product_route == Route::Gpu,
                                hal.memory_transport() == Some(MemoryTransport::ZeroCopyUma)
                            );
                        }
                        None => assert_eq!(lex_route, Route::CpuNoDevice),
                    }
                }
                expected_gpu =
                    u64::from(lex_route == Route::Gpu) + u64::from(product_route == Route::Gpu);
            }
            let stats = hal.stats();
            assert_eq!(stats.compile_batches, 3);
            assert_eq!(stats.compile_items, 3 * sources.len() as u64);
            assert_eq!(stats.gpu_scans(), expected_gpu, "{name}:\n{stats}");
            assert_eq!(stats.total_calls(), 3 * u64::from(sources.len() == 1));
            assert!(stats.last_gpu_error.is_none(), "{name}:\n{stats}");
        }
    }
}

#[test]
fn fused_multi_tu_frontend_wave_through_hal_is_bit_exact() {
    let _vk_guard = lock_vk_test();
    let mut big_tu = Vec::with_capacity(20_000);
    for i in 0..400usize {
        big_tu.extend_from_slice(
            format!(
                "/* comment {{ [ ( */ int fn_{i}(int x) {{ int arr[2] = {{x, (x + {i})}}; return arr[0]; }}\n"
            )
            .as_bytes(),
        );
    }
    let tus: [&[u8]; 6] = [
        b"// unmatched { ( [\n/* unmatched { ( [ */ int f(int x) { int a[2] = {x, (x + 1)}; return a[0]; }\n",
        b"const char* s = \"unmatched { ( [\"; char c = '{'; auto r = R\"raw({([ )raw\"; int ok = (1); // dangling {",
        b"/* unterminated block comment with { ( [",
        b"int clean_after_leak(int y) { return ((y + 1) * {2}); }\n",
        b"",
        big_tu.as_slice(),
    ];
    let total_bytes: usize = tus.iter().map(|t| t.len()).sum();

    // ForceCpu reference across both FULL and LEX_DYCK modes.
    let force_cpu_hal = HybridBackend::new(HalConfig::for_device(WaveDevicePreference::ForceCpu));
    assert!(!force_cpu_hal.is_vulkan());

    let cpu_full = force_cpu_hal
        .fused_frontend_multi_tu_wave_with_options(&tus, FusedFrontendOptions::FULL)
        .expect("ForceCpu FULL fused wave");
    assert_eq!(cpu_full.report.backend, WaveBackend::Cpu);
    assert_eq!(cpu_full.report.queue_submits, 0);
    assert!(cpu_full.has_hash_index());
    assert!(cpu_full.hash_tu(0).is_some());
    assert_eq!(
        cpu_full.tu_dyck(0),
        Some(&TuCodeDyckSummaries {
            braces: TuDyckSummary { unmatched_closes: 0, unmatched_opens: 0, max_depth: 2, is_balanced: true },
            parens: TuDyckSummary { unmatched_closes: 0, unmatched_opens: 0, max_depth: 1, is_balanced: true },
            brackets: TuDyckSummary { unmatched_closes: 0, unmatched_opens: 0, max_depth: 1, is_balanced: true },
        })
    );
    assert!(cpu_full.tu_dyck(1).unwrap().is_all_balanced());
    assert!(cpu_full.tu_dyck(2).unwrap().is_all_balanced());
    assert!(cpu_full.tu_dyck(3).unwrap().is_all_balanced());
    assert!(cpu_full.tu_dyck(4).unwrap().is_all_balanced());
    assert!(cpu_full.tu_dyck(5).unwrap().is_all_balanced());

    let cpu_fast = force_cpu_hal
        .fused_lex_dyck_multi_tu_wave(&tus)
        .expect("ForceCpu LEX_DYCK fused wave");
    assert_eq!(cpu_fast.report.backend, WaveBackend::Cpu);
    assert_eq!(cpu_fast.report.queue_submits, 0);
    assert!(!cpu_fast.has_hash_index());
    assert_eq!(cpu_fast.hash_tu(0), None);
    assert!(cpu_fast.hash_index().prefixes().is_empty());
    assert_eq!(cpu_fast.to_all_tu_states(), cpu_full.to_all_tu_states());
    assert_eq!(cpu_fast.all_tu_dyck(), cpu_full.all_tu_dyck());

    let cpu_stats = force_cpu_hal.stats();
    assert_eq!(cpu_stats.fused_waves, 2);
    assert_eq!(cpu_stats.fused_gpu_waves, 0);
    assert_eq!(cpu_stats.fused_lex_dyck_waves, 1);
    assert_eq!(cpu_stats.fused_source_bytes, (2 * total_bytes) as u64);

    // Every live Vulkan device (NVIDIA GB10 + Mesa lavapipe): verify BOTH `FULL` and `LEX_DYCK`
    // modes produce bit-identical lexical states and code-only Dyck summaries in 1 vkQueueSubmit!
    for (name, hal) in device_backends(everything_on_gpu()) {
        hal.reset_stats();

        let gpu_full = hal
            .fused_frontend_multi_tu_wave_with_options(&tus, FusedFrontendOptions::FULL)
            .expect("gpu FULL fused wave");
        assert_eq!(gpu_full.report.backend, WaveBackend::Vulkan, "{name}");
        assert_eq!(gpu_full.report.queue_submits, 1, "{name}");
        assert!(gpu_full.has_hash_index(), "{name}");
        assert!(gpu_full.is_unified_buffer_backed(), "{name}");
        if hal.memory_transport() == Some(MemoryTransport::ZeroCopyUma) {
            assert!(gpu_full.is_zero_copy_coherent_cached(), "{name}");
        }
        assert_eq!(gpu_full.to_all_tu_states(), cpu_full.to_all_tu_states(), "{name}");
        assert_eq!(gpu_full.all_tu_dyck(), cpu_full.all_tu_dyck(), "{name}");
        assert_eq!(gpu_full.hash_index().prefixes(), cpu_full.hash_index().prefixes(), "{name}");

        let gpu_fast = hal
            .fused_lex_dyck_multi_tu_wave(&tus)
            .expect("gpu LEX_DYCK fused wave");
        assert_eq!(gpu_fast.report.backend, WaveBackend::Vulkan, "{name}");
        assert_eq!(gpu_fast.report.queue_submits, 1, "{name}");
        assert!(!gpu_fast.has_hash_index(), "{name}");
        assert_eq!(gpu_fast.hash_tu(0), None, "{name}");
        assert!(gpu_fast.hash_index().prefixes().is_empty(), "{name}");
        assert!(gpu_fast.is_unified_buffer_backed(), "{name}");
        if hal.memory_transport() == Some(MemoryTransport::ZeroCopyUma) {
            assert!(gpu_fast.is_zero_copy_coherent_cached(), "{name}");
        }
        assert_eq!(gpu_fast.to_all_tu_states(), cpu_full.to_all_tu_states(), "{name}");
        assert_eq!(gpu_fast.all_tu_dyck(), cpu_full.all_tu_dyck(), "{name}");

        // Drop prior zero-copy wave handles so their UnifiedBuffer<u8> slabs return to the pool,
        // then verify a warm `LEX_DYCK` wave reuses pooled UnifiedBuffers with zero allocations!
        drop((gpu_full, gpu_fast));
        let gpu_fast_reuse = hal
            .fused_frontend_multi_tu_wave_with_options(&tus, FusedFrontendOptions::LEX_DYCK)
            .expect("gpu LEX_DYCK warm reuse wave");
        assert_eq!(gpu_fast_reuse.report.unified_buffer_allocations, 0, "{name}");
        assert!(gpu_fast_reuse.report.unified_buffer_reuses > 0, "{name}");
        assert_eq!(gpu_fast_reuse.to_all_tu_states(), cpu_full.to_all_tu_states(), "{name}");
        assert_eq!(gpu_fast_reuse.all_tu_dyck(), cpu_full.all_tu_dyck(), "{name}");

        let stats = hal.stats();
        assert_eq!(stats.fused_waves, 3, "{name}:\n{stats}");
        assert_eq!(stats.fused_gpu_waves, 3, "{name}:\n{stats}");
        assert_eq!(stats.fused_lex_dyck_waves, 2, "{name}:\n{stats}");
        assert_eq!(stats.fused_source_bytes, (3 * total_bytes) as u64, "{name}:\n{stats}");
        assert!(stats.unified_buffer_reuses > 0, "{name}:\n{stats}");
        assert!(stats.last_gpu_error.is_none(), "{name}:\n{stats}");
    }
}

// ============================================================================
// 5. Sharing: Send + Sync + Clone over one engine
// ============================================================================

#[test]
fn concurrent_typed_scans_share_one_engine_and_stay_exact() {
    let _vk_guard = lock_vk_test();
    fn assert_shareable<T: Send + Sync + Clone + ComputeBackend>() {}
    assert_shareable::<HybridBackend>();

    let mut backends = device_backends(everything_on_gpu());
    backends.push(("CPU only".to_string(), cpu_only_hybrid()));
    for (name, hal) in backends {
        const THREADS: usize = 8;
        const ROUNDS: usize = 6;
        std::thread::scope(|scope| {
            for t in 0..THREADS {
                let hal = hal.clone();
                let name = &name;
                scope.spawn(move || {
                    for round in 0..ROUNDS {
                        let len = 1_000 + 7_919 * (t + 1) + 613 * round;
                        check_scans(name, &hal, len, random_lexer_window);
                        check_scans(name, &hal, len / 2, random_product);
                        check_scans(name, &hal, len / 3, random_euler);
                    }
                });
            }
        });
        let stats = hal.stats();
        let scans = (THREADS * ROUNDS * 9) as u64;
        assert_eq!(stats.total_calls(), scans, "{name}: clones share one set of counters");
        if hal.is_vulkan() {
            assert_eq!(stats.gpu_scans(), scans, "{name}:\n{stats}");
            assert!(stats.last_gpu_error.is_none(), "{name}:\n{stats}");
            assert!(stats.unified_buffer_reuses > 0, "{name}: pool must be reused\n{stats}");
            assert_eq!(stats.unified_buffer_allocations + stats.unified_buffer_reuses, scans);
            // Every backend on this device shares the same wave engine, hence one VkInstance.
            let engine = hal.wave_engine().expect("vulkan backend has an engine");
            assert!(device_engines().iter().any(|(_, shared)| Arc::ptr_eq(shared, engine)));
        }
    }
}

// ============================================================================
// 6. Backend selection
// ============================================================================

#[test]
fn select_backend_follows_the_environment_and_device_rules() {
    let _vk_guard = lock_vk_test();
    let env = SelectionEnv::from_process_env();
    let backend = select_backend();
    println!("select_backend(): {}", backend.describe());

    // One selection per process: later calls share the same engine and counters.
    let again = select_backend();
    match (backend.wave_engine(), again.wave_engine()) {
        (Some(a), Some(b)) => assert!(Arc::ptr_eq(a, b)),
        (None, None) => {}
        _ => panic!("select_backend() must return the same backend every time"),
    }

    if let Some(var) = env.forbids_vulkan() {
        assert!(!backend.is_vulkan(), "{var} must keep select_backend() on the CPU");
        assert!(backend.cpu_reason().unwrap().contains(var));
        return;
    }
    match backend.vulkan_device() {
        Some(probe) => {
            assert!(probe.supports_gpucc_bda_compute());
            let transport = backend.memory_transport().unwrap();
            if transport == MemoryTransport::ZeroCopyUma {
                assert!(probe.has_coherent_cached_unified_memory());
            }
            assert_eq!(
                *backend.grain(),
                GrainTable::measured_for_transport(probe.device_kind, transport)
            );
            if expect_dual_default_icds() {
                assert!(probe.device_kind.is_gpu(), "a real GPU outranks lavapipe: {probe:?}");
            }
        }
        None => {
            assert!(
                !expect_dual_default_icds(),
                "expected Vulkan here: {}",
                backend.cpu_reason().unwrap_or("no reason")
            );
            assert_eq!(*backend.grain(), GrainTable::NEVER);
        }
    }

    // Results do not depend on which backend was selected.
    let items: Vec<LexEndo16> = {
        let src = round3_monolithic().tus.remove(0).1.into_bytes();
        src.into_iter().map(LexEndo16::from_source_byte).collect()
    };
    assert!(
        backend.exclusive_scan_with_total_static(&items)
            == SequentialBackend.exclusive_scan_with_total(&items)
    );
}

// ============================================================================
// 7. Child processes: lavapipe alone via VK_ICD_FILENAMES, and Khronos validation
// ============================================================================

fn run_child(tests: &[&str], envs: &[(&str, &str)]) -> (bool, String) {
    let exe = std::env::current_exe().expect("current_exe");
    let mut command = std::process::Command::new(exe);
    command
        .args(tests)
        .args(["--exact", "--nocapture", "--test-threads=1"])
        .env(CHILD_ENV, "1");
    for (key, value) in envs {
        command.env(key, value);
    }
    let output = command.output().expect("spawn test child");
    let text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    (output.status.success(), text)
}

fn find_lavapipe_icd() -> Option<String> {
    if let Some(path) = std::env::var_os("GPUCC_LAVAPIPE_ICD") {
        return Some(path.to_string_lossy().into_owned());
    }
    for dir in [
        "/run/opengl-driver/share/vulkan/icd.d",
        "/usr/share/vulkan/icd.d",
        "/etc/vulkan/icd.d",
    ] {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        let mut manifests: Vec<String> = entries
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("lvp_icd") && name.ends_with(".json"))
            })
            .map(|path| path.to_string_lossy().into_owned())
            .collect();
        manifests.sort();
        if let Some(manifest) = manifests.into_iter().next() {
            return Some(manifest);
        }
    }
    None
}

/// Case (d) in isolation: a process whose only Vulkan driver is lavapipe, selected with
/// `VK_ICD_FILENAMES`, compiles the corpora, replays the pass scans and lets `select_backend()`
/// pick lavapipe.
#[test]
fn lavapipe_only_process_via_vk_icd_filenames() {
    let _vk_guard = lock_vk_test();
    if std::env::var_os(CHILD_ENV).is_some() {
        return;
    }
    if let Some(var) = SelectionEnv::from_process_env().forbids_vulkan() {
        eprintln!("SKIP lavapipe-only child: {var} is set");
        return;
    }
    if gpucc_vk::device::VulkanInstance::new().is_err() {
        eprintln!("SKIP lavapipe-only child: Vulkan 1.4 loader unavailable");
        return;
    }
    let Some(icd) = find_lavapipe_icd() else {
        eprintln!("SKIP lavapipe-only child: no lvp_icd*.json found (set GPUCC_LAVAPIPE_ICD)");
        return;
    };
    let (ok, text) = run_child(
        &[COMPILE_TEST, REPLAY_TEST, SELECT_TEST, FUSED_HAL_TEST],
        &[("VK_ICD_FILENAMES", icd.as_str()), ("VK_DRIVER_FILES", icd.as_str())],
    );
    assert!(ok && text.contains("test result: ok. 4 passed"), "lavapipe-only child failed:\n{text}");
    assert!(
        text.contains("select_backend(): Vulkan") && text.contains("llvmpipe"),
        "the child must have selected lavapipe:\n{text}"
    );
    assert!(
        text.contains("SKIP NVIDIA GPU") && !text.contains("Hybrid on NVIDIA"),
        "the child must not have seen the NVIDIA ICD:\n{text}"
    );
    assert!(text.contains("pass scans replayed on Vulkan, all bit-exact"), "{text}");
    println!("lavapipe-only child (VK_ICD_FILENAMES={icd}): 3 tests passed on llvmpipe alone");
}

/// The typed path under `VK_LAYER_KHRONOS_validation` with synchronization validation: pooled
/// in-place scans from eight threads at once must not raise a single finding.
#[test]
fn typed_scans_are_clean_under_khronos_validation() {
    let _vk_guard = lock_vk_test();
    if std::env::var_os(CHILD_ENV).is_some() {
        return;
    }
    if let Some(var) = SelectionEnv::from_process_env().forbids_vulkan() {
        eprintln!("SKIP validation child: {var} is set");
        return;
    }
    if device_engines().is_empty() {
        eprintln!("SKIP validation child: no Vulkan device");
        return;
    }
    let (ok, text) = run_child(
        &[RANDOM_TEST, CONCURRENT_TEST, FUSED_HAL_TEST],
        &[
            ("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation"),
            ("VK_LAYER_VALIDATE_SYNC", "1"),
            ("VK_LAYER_REPORT_FLAGS", "info,warn,perf,error"),
        ],
    );
    // The layer announces itself and what it checks when the instance is created.
    if !text.contains("Current Validation Enabled") {
        assert!(
            std::env::var_os("VK_LAYER_PATH").is_none(),
            "VK_LAYER_PATH is set but VK_LAYER_KHRONOS_validation did not load:\n{text}"
        );
        eprintln!("SKIP: VK_LAYER_KHRONOS_validation is not installed (set VK_LAYER_PATH)");
        return;
    }
    assert!(text.contains("- Synchronization"), "sync validation was not enabled:\n{text}");
    let findings: Vec<&str> = text
        .lines()
        .filter(|line| {
            line.contains("Validation Error")
                || line.contains("Validation Warning")
                || line.contains("Validation Performance Warning")
                || line.contains("VUID-")
                || line.contains("SYNC-HAZARD")
        })
        .collect();
    assert!(
        findings.is_empty(),
        "validation layer reported {} finding(s):\n{}\n--- full child output ---\n{text}",
        findings.len(),
        findings.join("\n")
    );
    assert!(ok && text.contains("test result: ok. 3 passed"), "validation child failed:\n{text}");
    println!(
        "Khronos validation (core + synchronization) active on {} Vulkan instance(s): 0 errors, \
         0 warnings across the randomised and concurrent typed-scan tests",
        text.matches("Current Validation Enabled").count()
    );
}
