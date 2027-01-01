# gpucc-hal

A `gpucc_algebra::ComputeBackend` that owns one Vulkan 1.4 engine (gpucc-vk's
`AdaptiveWaveEngine`, zero-copy `UnifiedBuffer` slabs) and falls back to the shared
`gpucc_algebra::ParallelCpuBackend`. The crate forbids `unsafe` code. Only the integration
tests and examples depend on `gpucc-ir`.

```rust
let backend = gpucc_hal::select_backend();          // process-wide, cheap to clone (Arc)
let pipeline = gpucc_ir::compile_pipeline(&sources, &backend)?;
let elf = gpucc_ir::emit_target_artifact_with_backend(&pipeline, target, &opts, &backend)?;
eprintln!("{}\n{}", backend.describe(), backend.stats());   // per-monoid routing counters
```

## What runs on the GPU today

**Through `ComputeBackend` (`TypeId` dispatch): four kernels.** Because
`gpucc_algebra::Monoid` carries `'static`, `HybridBackend`'s `ComputeBackend` implementation
dispatches directly on `std::any::TypeId::of::<M>()` (`KernelDispatch::of::<M>()`) — identical to
`inclusive_scan_static`, `exclusive_scan_static`, and `exclusive_scan_with_total_static` — and runs
one zero-copy in-place Vulkan scan when the length reaches the monoid's grain.

**Pass 1 uses the wire type directly.** `gpucc_ir::lexer::lex_endo_from_window` builds an
8-byte `gpucc_algebra::LexEndo16` per byte, with the destination of `LexState` number `q` in
nibble `q`. It uses `lex_endo_from_bytes` for lookahead and handles pp-number exponent signs
with lookbehind. The IR lexer and `LexEndo16::from_source_byte` use different state numbering;
only the representation and composition operation are shared.

`scan_lexical_states` calls `inclusive_scan(&endos)`. `KernelDispatch::LexEndo16` copies the
slice into a pooled `UnifiedBuffer<LexEndo16>` by `copy_from_slice`, scans in place on unified
memory, then copies the packed prefixes to the `Vec` required by `ComputeBackend`. There is no
per-element encoding or decoding. Byte zero starts in `NormalCode`; each later byte enters the
state obtained by evaluating the previous prefix at `NormalCode`. Both GPU and CPU routes count
as `MonoidClass::LexEndo16` and use the single `GrainTable::lex_endo16` threshold.

**Through `HybridBackend::fused_frontend_multi_tu_wave`: fused multi-pass multi-TU frontend.**
Raw source bytes of `K` translation units are copied **once** at `1 byte/char` into a pooled
`UnifiedBuffer<u8>`, and a single Vulkan 1.4 `VkCommandBuffer` submission (`1` `vkQueueSubmit`)
generates `LexEndo16` endomorphisms on the GPU, runs Pass 1 (`LexEndo16`), fuses Pass 1 -> Pass 2
directly on the GPU (`state == lex_state::CODE` comment/string/raw-string-filtered `BicyclicDyck`
summaries for `{}`, `()`, `[]`), and scans `PolyHashEndo64` span-hash prefixes — with `0`
`UnifiedBuffer` allocations after warmup and a deterministic multi-threaded CPU fallback.

| gpucc-ir pass | Monoid | Default hardware GPU policy (trait and typed paths) |
|---|---|---|
| Lexer states, `lexer::scan_lexical_states` | `LexEndo16` | GPU from 16 384 bytes (`DEFAULT_GPU_MIN_GRAIN`) |
| Delimiter depth, `dyck::analyze_delimiters` | `ProductBicyclic` | `BicyclicDyck` kernel (3 lanes); off by default |
| Delimiter matching, `dyck::analyze_delimiters` | `DyckMonoid` | CPU, no kernel (carries a `Vec` stack) |
| Struct layout, `layout_euler::layout_struct` | `AffineAlign` | `AffineAlign` kernel; off by default |
| Euler tour depth and scope ids, `layout_euler::build_euler_tour` | `EulerMonoid` | `PolyHashEndo64` kernel, `mul = 1`; off by default |
| Liveness block transfer, `liveness::analyze_liveness` | `LivenessTransfer` | CPU: reduction, not a scan |
| Liveness suffix scan, `liveness::analyze_liveness` | `Opposite<LivenessTransfer>` | CPU, no kernel |
| `parallel_map` / `parallel_compile_items` (per-TU parsing, per-function lowering, emission, index-mapped construction) | not a monoid | CPU |

`dyck::Bicyclic` also has a kernel, but no gpucc-ir pass scans it on its own.
`FlaggedMonoid<_>`, other `Opposite<_>` and `expr_ansv::MinAnsvKey` have no kernel.

Two things in gpucc-ir limit this further, whatever the backend does:

- With more than one translation unit, `lower_sources_to_hir_with_options` lexes and
  delimiter-scans each TU on `SequentialBackend`. The backend sees the lexer
  and Dyck scans only for single-TU compiles.
- With more than one function, `lower_hir_to_mir` runs liveness on `SequentialBackend`.

The `trait_path_census_of_the_compile_pipeline` test reports the following scan sizes:

| Corpus | Scans and reductions the backend saw |
|---|---|
| round3, 64 TUs, 768 functions | 2 `EulerMonoid` scans (6 elements each) |
| same shape as 1 TU, 1024 functions, 155 529 bytes | 1 `LexEndo16` scan of 155 529, 1 `ProductBicyclic` and 1 `DyckMonoid` scan of 67 615, 2 `EulerMonoid` scans |
| heterogeneous `kernel.cu`, 1 TU | `LexEndo16` 1 812, `ProductBicyclic` 434, `DyckMonoid` 434, `AffineAlign` 5 |
| 5-TU C++ template dedup | `AffineAlign` 5 |
| CUDA `traps.cu`, 1 TU | `LexEndo16` 648, `ProductBicyclic` 148, `DyckMonoid` 148, `AffineAlign` 2 |
| CUDA `daxpy.cu`, 1 TU, 1 function | `LexEndo16` 419, `ProductBicyclic` 85, `DyckMonoid` 85, 2 `EulerMonoid`, 12 `LivenessTransfer` reductions, 12 `Opposite<LivenessTransfer>` scans (16 elements at most) |

So the one compile-pipeline scan that is large enough and has a kernel is the lexer scan of a
single large translation unit.

## API changes that would help

1. **gpucc-ir: let a backend lex a multi-TU batch.** The `sources.len() > 1` pin to
   `SequentialBackend` hides every multi-TU lexer scan. A backend hook such as
   `lex_batch(&[&[u8]]) -> Vec<Vec<LexState>>` could scan multiple TUs in a single slab,
   using IR byte actions and resetting at TU boundaries.
2. **gpucc-ir: let a caller consume packed prefixes in place.** A scoped accessor over the
   scanned `UnifiedBuffer` could avoid the remaining output `Vec<LexEndo16>` copy by mapping
   each prefix directly to `LexState` before returning the buffer to the pool.
3. **gpucc-vk: make `AdaptiveWaveEngine::scan_wave` public** (`wave_batch.rs:1067`, the pooled
   generic slab scan). Its public surface is the multi-TU wave operations plus `vulkan_engine()`,
   so this crate keeps its own `UnifiedBuffer` pool on the underlying `VulkanComputeEngine`, and
   its scans do not appear in `WaveEngineStats`.
4. **gpucc-vk: reduction kernels**, if `LivenessTransfer` ever gets large blocks. Not worth it at
   the sizes seen today (16 instructions).

## Monoid codecs

`src/codec.rs` selects the direct POD path for all four kernel monoids. Only `EulerMonoid`
needs the elementwise `KernelMonoid` codec; `ProductBicyclic` uses a three-lane slab instead.

| gpucc-ir | gpucc-vk kernel monoid | Encoding | Exact when |
|---|---|---|---|
| `LexEndo16` (16 states in a `u64`) | `LexEndo16` | direct slice copy | every `u64` is valid |
| `layout_euler::AffineAlign` | `AffineAlign` | direct slice copy | power-of-two `align` and `pre_pad < align` |
| `dyck::Bicyclic` | `BicyclicDyck` | direct slice copy | sums of closes and of opens each `<= u32::MAX` |
| `PolyHashEndo64` | `PolyHashEndo64` | direct slice copy | every pair of `u64`s is valid |
| `dyck::ProductBicyclic` | `BicyclicDyck` | three lanes in one slab, separated by drain elements (`ProductLayout`, `3n + 2` wire elements) | closes plus opens over all lanes `<= u32::MAX` |
| `layout_euler::EulerMonoid` | `PolyHashEndo64` | `mul = 1`, `hash = (delta as u32) << 32 \| enter_count` (the additive subgroup) | `sum(abs(delta)) <= i32::MAX` and `sum(enter_count) <= u32::MAX` |

Outside the exact domain the scan runs on the CPU and is counted as `cpu:outside-domain`. A
Vulkan error does the same under `cpu:gpu-error`, with the message kept in
`BackendStatsSnapshot::last_gpu_error`.

## Crossover measurements

Machine: NVIDIA GB10 (Vulkan 1.4.351, integrated, coherent cached unified memory), 20 CPU
cores, release build. `cargo run --release -p gpucc-hal --example crossover -- nvidia 24`.
Times are the best of several runs of one `exclusive_scan_with_total`. The
machine was shared (load average about 7) while measuring, and rows move by 5 to 10 % between
runs; one row in another run was off by a factor of two.

The following are historical baselines, **not measurements of the direct lexer path**. With
16-byte host tables the scan of 16 M elements took 2.5 ms, while unpacking the result took
50–54 ms. Those timings and the old 131 072-element crossover do not apply to the 8-byte
`LexEndo16` path. The `crossover` example now measures packed IR lexer actions; its `encode~`
and `decode~` columns for this monoid time the bulk copies and result allocation.

The four cheap monoids, Vulkan time divided by the faster CPU backend's time:

| n | `AffineAlign` | `Bicyclic` | `ProductBicyclic` | `EulerMonoid` |
|---:|---:|---:|---:|---:|
| 65 536 | 2.1 | 2.6 | 4.7 | 1.4 |
| 262 144 | 1.7 | 1.5 | 2.6 | 0.99 |
| 1 048 576 | 1.03 | 1.01 | 1.6 | 1.35 |
| 4 194 304 | 1.11 | 1.12 | 1.09 | 1.50 |
| 16 777 216 | 1.07 | 1.19 | 1.14 | 1.36 |

Vulkan never beat the faster CPU backend by more than noise, so **their default grain is
`usize::MAX` (never)**. Their `combine` is a few additions, so one CPU pass costs about what
the encode pass alone costs. Vulkan does beat `ParallelCpuBackend::default()` in a window of
roughly 8 192 to 1 048 576 elements, but only because `ParallelCpuBackend` (minimum grain
4 096) is itself slower than `SequentialBackend` there, by up to 18 times at 8 192 elements;
for example 0.52 ms against 0.07 ms for 65 536 `AffineAlign` elements. That is a gpucc-ir tuning point, not a
reason to use the GPU.

lavapipe (llvmpipe, LLVM 20.1.2, Vulkan 1.4.318), same harness up to 1 M: slower than the
faster CPU backend at every length for every monoid, by 2.3 times at best (former lexer path at
65 536) and by more than 100 times for the smallest scans. **Default grain on software ICDs: never.** lavapipe is used for
testing only, with an explicit grain.

`GrainTable::MEASURED_GB10` and `MEASURED_SOFTWARE_ICD` hold these defaults;
`GrainPolicy::MeasuredForDevice` picks between them by device kind. Override with
`HalConfig { grain: GrainPolicy::Fixed(..), .. }` or `HalConfig::with_uniform_grain(n)`. The
GB10 table is applied to every non-software device. Its lexer grain follows gpucc-vk's default.

## Backend selection

`select_backend()` builds one backend per process (`OnceLock`) and returns clones of it.
`select_backend_with(config, env)` is the uncached form.

It uses Vulkan when all of these hold, and CPU otherwise:

- `GPUCC_PURE_SANDBOX` is not set (any value counts as set, as elsewhere in gpucc);
- `GPUCC_FORCE_CPU` is not set to a value other than empty, `0`, `false`, `no` or `off`;
- the Vulkan loader finds a device with Vulkan 1.4 buffer-device-address compute support
  (gpucc-vk's `rank_wave_devices`) that also has a `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT
  | HOST_CACHED` memory heap, so `UnifiedBuffer` scans need no copies.

When either variable is set the Vulkan loader is never touched. `HybridBackend::cpu_reason()`
and `describe()` say why a backend is CPU-only. A CPU-only backend is the same type; its typed
scans report `cpu:no-device`.

`HybridBackend` is `Send + Sync + Clone`; clones share one `Arc` holding the engine, the
`UnifiedBuffer` pools and the counters. `HybridBackend::with_wave_engine` attaches to an
`AdaptiveWaveEngine` that something else already created.

## Tests

`cargo test -p gpucc-hal` runs unit tests and the `hal_bit_exact` and `redteam_hal_audit` suites:

- **Byte-identical artifacts.** Six corpora (the round3 64-TU program from
  `gpucc-ir/tests/redteam_regressions.rs`, the same shape as one 155 529-byte TU, and the
  heterogeneous, C++ template and CUDA examples) go through `compile_pipeline` and
  `emit_target_artifact_with_backend` for each corpus's targets (AArch64 ELF, x86-64 ELF, PTX)
  on `SequentialBackend`,
  `ParallelCpuBackend`, a CPU-only `HybridBackend`, a `HybridBackend` on the GB10 and one on
  lavapipe. All ELF and PTX outputs must equal `SequentialBackend`'s. The single large TU
  exercises the direct `LexEndo16` GPU path when hardware Vulkan is available.
- **GPU scans on the passes' own data.** The element sequences the lexer, delimiter, layout and
  Euler passes build for those corpora are replayed through `HybridBackend` with the grain
  forced to 1; each scan is compared with `SequentialBackend`.
- **Lexer dispatch.** Tests compare `scan_lexical_states` on `HybridBackend` to a sequential
  exclusive scan and check `MonoidClass::LexEndo16` routing at and below the configured grain.
- Randomised typed scans per device, concurrent scans on one shared engine, every fallback
  route with its counter, the selection rules, a child process that sees lavapipe alone
  (`VK_ICD_FILENAMES`; set `GPUCC_LAVAPIPE_ICD` if the manifest is not in a standard place),
  and a child process under the Khronos validation layer with synchronisation validation
  (0 errors, 0 warnings).

GPU cases print `SKIP` and pass when `GPUCC_PURE_SANDBOX` or `GPUCC_FORCE_CPU` is set or no
device is found; the Nix build (`GPUCC_PURE_SANDBOX=1`) runs them that way.

Two deliberate faults were injected to check the tests can fail: scanning one element short
(7 integration tests fail) and replacing the product-lane drains with the identity (3 fail; the
corpus replay does not catch this one, because balanced source never needs the drain).

Historical CPU-only trait path, before direct typed dispatch: wall time of `compile_pipeline`
plus emission for all listed targets, **one run per cell**. Differences under a few milliseconds
are noise:

| Corpus | Profile | Sequential | ParallelCpu x20 | Hybrid CPU-only | Hybrid GB10 | Hybrid lavapipe |
|---|---|---:|---:|---:|---:|---:|
| round3, 64 TUs | release | 24.0 ms | 11.7 ms | 9.5 ms | 11.2 ms | 9.6 ms |
| round3 shape, 1 TU | release | 33.0 ms | 21.3 ms | 19.0 ms | 18.3 ms | 17.1 ms |
| `kernel.cu` | release | 0.37 ms | 1.22 ms | 0.94 ms | 0.89 ms | 0.88 ms |
| round3, 64 TUs | debug | 181.0 ms | 34.0 ms | 36.4 ms | 31.1 ms | 29.6 ms |
| round3 shape, 1 TU | debug | 243.8 ms | 69.6 ms | 70.7 ms | 75.3 ms | 67.7 ms |

In this historical run all three Hybrid columns did the same CPU work as `ParallelCpuBackend`.

The 365 replayed pass scans (914 103 elements) took 74.6 ms on the GB10 and 218.1 ms on
lavapipe in release, single run, including the CPU reference scans they are compared with.
