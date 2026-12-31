# gpucc-hal

A `gpucc_ir::algebra::ComputeBackend` that owns one Vulkan 1.4 engine (gpucc-vk's
`AdaptiveWaveEngine`, zero-copy `UnifiedBuffer` slabs) and falls back to gpucc-ir's
`ParallelCpuBackend`. Depends only on `gpucc-ir` and `gpucc-vk`; no external crates, no `unsafe`.

```rust
let backend = gpucc_hal::select_backend();          // process-wide, cheap to clone (Arc)
let pipeline = gpucc_ir::compile_pipeline(&sources, &backend)?;
let elf = gpucc_ir::emit_target_artifact_with_backend(&pipeline, target, &opts, &backend)?;
eprintln!("{}\n{}", backend.describe(), backend.stats());   // per-monoid routing counters
```

## What runs on the GPU today

**Through the `ComputeBackend` trait: nothing.** Every scan, reduction, `parallel_map` and
`parallel_compile_items` call that gpucc-ir makes on a `HybridBackend` runs on
`ParallelCpuBackend`. The backend still classifies and counts each call, so the stats say
exactly what would move.

The reason is one missing bound. gpucc-ir declares `pub trait Monoid: Clone + Send + Sync`
(`gpucc-ir/src/algebra.rs:18`) with no `'static`, and the trait methods are generic over
`M: Monoid`. Inside `fn exclusive_scan_with_total<M: Monoid>(&self, items: &[M])` safe Rust
cannot call `TypeId::of::<M>()` or view an element as `&dyn Any` (error E0310), so the adapter
has no way to read a `DfaEndo` out of `&[M]`, and this crate forbids `unsafe`. It can name the
type (`core::any::type_name`), which is what the counters use.

**Through the typed methods: five monoids.** `HybridBackend::inclusive_scan_static`,
`exclusive_scan_static` and `exclusive_scan_with_total_static` take `M: Monoid + 'static`,
dispatch on `TypeId`, and run one in-place Vulkan scan when the length reaches the monoid's
grain. Nothing in gpucc-ir calls them yet; the tests do, on the element sequences that the
gpucc-ir passes build.

| gpucc-ir pass (call site) | Monoid | Trait path today | Typed path |
|---|---|---|---|
| Lexer states, `lexer::scan_lexical_states` (`lexer.rs:343`) | `DfaEndo` | CPU | GPU from 131 072 bytes (`LexEndo16` kernel) |
| Delimiter depth, `dyck::analyze_delimiters` (`dyck.rs:314`) | `ProductBicyclic` | CPU | GPU kernel exists (`BicyclicDyck`, 3 lanes); off by default, CPU is faster |
| Delimiter matching, `dyck::analyze_delimiters` (`dyck.rs:298`) | `DyckMonoid` | CPU | CPU, no kernel (carries a `Vec` stack) |
| Struct layout, `layout_euler::layout_struct` (`layout_euler.rs:121`) | `AffineAlign` | CPU | GPU kernel exists (`AffineAlign`); off by default |
| Euler tour depth and scope ids, `layout_euler::build_euler_tour` (`layout_euler.rs:334`, `:353`) | `EulerMonoid` | CPU | GPU kernel exists (`PolyHashEndo64`, `mul = 1`); off by default |
| Liveness block transfer, `liveness::analyze_liveness` (`liveness.rs:283`) | `LivenessTransfer` | CPU | CPU: it is a reduction, and gpucc-vk has scan kernels only |
| Liveness suffix scan, `liveness::analyze_liveness` (`liveness.rs:317`) | `Opposite<LivenessTransfer>` | CPU | CPU, no kernel |
| Everything built with `parallel_map` / `parallel_compile_items` (per-TU parsing, per-function lowering, emission, index-mapped construction inside the passes) | not a monoid | CPU | CPU |

`dyck::Bicyclic` also has a codec and a kernel, but no gpucc-ir pass scans it on its own.
`FlaggedMonoid<_>`, other `Opposite<_>` and `expr_ansv::MinAnsvKey` have no kernel.

Two things in gpucc-ir limit this further, whatever the backend does:

- With more than one translation unit, `lower_sources_to_hir_with_options` lexes and
  delimiter-scans each TU on `SequentialBackend` (`hir.rs:834-838`). The backend sees the lexer
  and Dyck scans only for single-TU compiles.
- With more than one function, `lower_hir_to_mir` runs liveness on `SequentialBackend`
  (`mir.rs:454-455`).

Measured on the test corpora (GB10, default grain; the test `trait_path_census_of_the_compile_pipeline`
prints these):

| Corpus | Scans and reductions the backend saw |
|---|---|
| round3, 64 TUs, 768 functions | 2 `EulerMonoid` scans (6 elements each) |
| same shape as 1 TU, 1024 functions, 155 529 bytes | 1 `DfaEndo` scan of 155 529 (`cpu:opaque-type`: above the grain, blocked only by the missing bound), 1 `ProductBicyclic` and 1 `DyckMonoid` scan of 67 615, 2 `EulerMonoid` scans |
| heterogeneous `kernel.cu`, 1 TU | `DfaEndo` 1 812, `ProductBicyclic` 434, `DyckMonoid` 434, `AffineAlign` 5 |
| 5-TU C++ template dedup | `AffineAlign` 5 |
| CUDA `traps.cu`, 1 TU | `DfaEndo` 648, `ProductBicyclic` 148, `DyckMonoid` 148, `AffineAlign` 2 |
| CUDA `daxpy.cu`, 1 TU, 1 function | `DfaEndo` 419, `ProductBicyclic` 85, `DyckMonoid` 85, 2 `EulerMonoid`, 12 `LivenessTransfer` reductions, 12 `Opposite<LivenessTransfer>` scans (16 elements at most) |

So the one compile-pipeline scan that is large enough and has a kernel is the lexer scan of a
single large translation unit.

## API changes that would help

In order of value:

1. **gpucc-ir: `pub trait Monoid: Clone + Send + Sync + 'static`** (one line,
   `algebra.rs:18`). Every existing implementor, including `Opposite<M>` and `FlaggedMonoid<M>`,
   already satisfies it. With it, `impl ComputeBackend for HybridBackend` can call the existing
   private `scan_static` from the three scan methods (three lines here), and the `cpu:opaque-type`
   route disappears. Checked with rustc 1.100.1: the per-element `downcast_ref` and the
   `Box<dyn Any>` downcast of the output `Vec` both compile once the bound is there.
2. **gpucc-ir: let a backend lex a multi-TU batch.** The `sources.len() > 1` pin to
   `SequentialBackend` hides every multi-TU lexer scan. A backend hook such as
   `lex_batch(&[&[u8]]) -> Vec<Vec<LexState>>` would map straight onto gpucc-vk's
   `AdaptiveWaveEngine::lex_multi_tu_wave`, which already scans many TUs in one slab.
3. **gpucc-ir: a scan that does not return `Vec<M>`.** After encode and decode were vectorised,
   the largest cost on the GPU path is building the output vector. At 16 M `DfaEndo` elements the
   Vulkan scan takes 2.5 ms and the decode into a fresh `Vec<DfaEndo>` 50 to 54 ms. Decode jumps
   from 3 ms at 2 M to 14 ms at 4 M, which points at first-touch page faults in the new vector
   (not profiled). A scan into a caller-provided `&mut [M]`, or a result the caller reads
   through an accessor (so the lexer could map `LexEndo16` straight to `LexState` without the
   intermediate `DfaEndo`), would remove that pass.
4. **gpucc-vk: make `AdaptiveWaveEngine::scan_wave` public** (`wave_batch.rs:1067`, the pooled
   generic slab scan). Its public surface is the multi-TU wave operations plus `vulkan_engine()`,
   so this crate keeps its own `UnifiedBuffer` pool on the underlying `VulkanComputeEngine`, and
   its scans do not appear in `WaveEngineStats`.
5. **gpucc-vk: reduction kernels**, if `LivenessTransfer` ever gets large blocks. Not worth it at
   the sizes seen today (16 instructions).

## Monoid codecs

`src/codec.rs` holds the converters. Each is an exact monoid embedding: round trip, identity and
`encode(a ⊗ b) = encode(a) ⊗ encode(b)` are property-tested on 20 000 random pairs per monoid,
and a decoded wire scan is compared with `SequentialBackend` on random sequences.

| gpucc-ir | gpucc-vk kernel monoid | Encoding | Exact when |
|---|---|---|---|
| `lexer::DfaEndo` (14 states, `[u8; 14]`) | `LexEndo16` (16 nibbles in a `u64`) | nibble `q` = `table[q]`; unused states 14 and 15 map to themselves | always |
| `layout_euler::AffineAlign` (`u32` x 3, overflow-checked) | `AffineAlign` (`u32, u32, u64`, wrapping) | field for field, `post_size` widened | no scanned `post_size` exceeds `u32::MAX` (checked on decode) |
| `dyck::Bicyclic` | `BicyclicDyck` | field for field | sums of closes and of opens each `<= u32::MAX` |
| `dyck::ProductBicyclic` | `BicyclicDyck` | three lanes in one slab, separated by drain elements (`ProductLayout`, `3n + 2` wire elements) | closes plus opens over all lanes `<= u32::MAX` |
| `layout_euler::EulerMonoid` | `PolyHashEndo64` | `mul = 1`, `hash = (delta as u32) << 32 \| enter_count` (the additive subgroup) | `sum(abs(delta)) <= i32::MAX` and `sum(enter_count) <= u32::MAX` |

Outside the exact domain the scan runs on the CPU and is counted as `cpu:outside-domain`. A
Vulkan error does the same under `cpu:gpu-error`, with the message kept in
`BackendStatsSnapshot::last_gpu_error`. A GPU result is never returned unless every element
decoded.

## Measured crossover

Machine: NVIDIA GB10 (Vulkan 1.4.351, integrated, coherent cached unified memory), 20 CPU
cores, release build. `cargo run --release -p gpucc-hal --example crossover -- nvidia 24`. Each
cell is the best of several runs of one `exclusive_scan_with_total`, in milliseconds. The
machine was shared (load average about 7) while measuring, and rows move by 5 to 10 % between
runs; one row in another run was off by a factor of two.

`DfaEndo` (lexer), end to end, including encode and decode:

| n | `SequentialBackend` | `ParallelCpuBackend` x20 | Vulkan | of which GPU scan |
|---:|---:|---:|---:|---:|
| 4 096 | 0.018 | 0.018 | 0.062 | 0.10 |
| 32 768 | 0.140 | 0.309 | 0.158 | 0.05 |
| 65 536 | 0.280 | 0.528 | 0.265 | 0.06 |
| 131 072 | 0.558 | 0.707 | 0.495 | 0.08 |
| 262 144 | 1.128 | 0.937 | 0.673 | 0.11 |
| 524 288 | 2.263 | 1.112 | 1.165 | 0.13 |
| 1 048 576 | 4.610 | 1.537 | 1.569 | 0.22 |
| 2 097 152 | 9.094 | 3.272 | 2.385 | 0.38 |
| 4 194 304 | 29.9 | 15.8 | 16.4 | 0.72 |
| 16 777 216 | 111.9 | 58.4 | 60.0 | 2.50 |

(The GPU-scan column is a mean over all runs, the Vulkan column the best run, which is why the
first row's scan exceeds its total.)

- Vulkan passes `SequentialBackend` between 65 536 and 131 072 elements and stays 2 to 4 times
  ahead above 1 M.
- Against `ParallelCpuBackend::default()` it is ahead from 32 768 to 262 144 (1.4 to 2 times)
  and at 2 M (1.4 times), and otherwise ties: within 5 % in this run, 10 % either way across
  runs. There is no length above which it is reliably ahead.
- From 65 536 elements up the GPU scan is 4 to 25 % of the Vulkan time. The rest is CPU encode,
  decode and output allocation (see API change 3).

**Default grain for `DfaEndo`: 131 072**, the smallest measured length where Vulkan beat both
CPU backends. Above 524 288 the default buys a tie with `ParallelCpuBackend`, not a win.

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
faster CPU backend at every length for every monoid, by 2.3 times at best (`DfaEndo` at
65 536) and by more than 100 times for the smallest scans. **Default grain on software ICDs: never.** lavapipe is used for
testing only, with an explicit grain.

`GrainTable::MEASURED_GB10` and `MEASURED_SOFTWARE_ICD` hold these defaults;
`GrainPolicy::MeasuredForDevice` picks between them by device kind. Override with
`HalConfig { grain: GrainPolicy::Fixed(..), .. }` or `HalConfig::with_uniform_grain(n)`. The
GB10 table is applied to every non-software device; it has only been measured on the GB10.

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

`cargo test -p gpucc-hal` runs 21 unit tests and 10 integration tests
(`tests/hal_bit_exact.rs`):

- **Byte-identical artifacts.** Six corpora (the round3 64-TU program from
  `gpucc-ir/tests/redteam_regressions.rs`, the same shape as one 155 529-byte TU, and the
  heterogeneous, C++ template and CUDA examples) go through `compile_pipeline` and
  `emit_target_artifact_with_backend` for each corpus's targets (AArch64 ELF, x86-64 ELF, PTX)
  on `SequentialBackend`,
  `ParallelCpuBackend`, a CPU-only `HybridBackend`, a `HybridBackend` on the GB10 and one on
  lavapipe. All ELF and PTX outputs must equal `SequentialBackend`'s. Given the section above,
  this proves the fallback and accounting are exact; it does not exercise a GPU scan.
- **GPU scans on the passes' own data.** The element sequences the lexer, delimiter, layout and
  Euler passes build for those corpora are replayed through the typed methods with the grain
  forced to 1: 365 scans per device, each compared with `SequentialBackend`.
- 165 randomised typed scans per device, concurrent scans on one shared engine, every fallback
  route with its counter, the selection rules, a child process that sees lavapipe alone
  (`VK_ICD_FILENAMES`; set `GPUCC_LAVAPIPE_ICD` if the manifest is not in a standard place),
  and a child process under the Khronos validation layer with synchronisation validation
  (0 errors, 0 warnings).

GPU cases print `SKIP` and pass when `GPUCC_PURE_SANDBOX` or `GPUCC_FORCE_CPU` is set or no
device is found; the Nix build (`GPUCC_PURE_SANDBOX=1`) runs them that way.

Two deliberate faults were injected to check the tests can fail: scanning one element short
(7 integration tests fail) and replacing the product-lane drains with the identity (3 fail; the
corpus replay does not catch this one, because balanced source never needs the drain).

Wall time of `compile_pipeline` plus emission for all listed targets, **one run per cell**, so
treat differences under a few milliseconds as noise:

| Corpus | Profile | Sequential | ParallelCpu x20 | Hybrid CPU-only | Hybrid GB10 | Hybrid lavapipe |
|---|---|---:|---:|---:|---:|---:|
| round3, 64 TUs | release | 24.0 ms | 11.7 ms | 9.5 ms | 11.2 ms | 9.6 ms |
| round3 shape, 1 TU | release | 33.0 ms | 21.3 ms | 19.0 ms | 18.3 ms | 17.1 ms |
| `kernel.cu` | release | 0.37 ms | 1.22 ms | 0.94 ms | 0.89 ms | 0.88 ms |
| round3, 64 TUs | debug | 181.0 ms | 34.0 ms | 36.4 ms | 31.1 ms | 29.6 ms |
| round3 shape, 1 TU | debug | 243.8 ms | 69.6 ms | 70.7 ms | 75.3 ms | 67.7 ms |

The three Hybrid columns do the same CPU work as `ParallelCpuBackend` (no scan reaches the
device on the trait path), so they differ from it and from each other only by noise.

The 365 replayed pass scans (914 103 elements) took 74.6 ms on the GB10 and 218.1 ms on
lavapipe in release, single run, including the CPU reference scans they are compared with.
