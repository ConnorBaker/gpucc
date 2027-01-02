# `gpucc` Architectural Invariant Ledger, Drift Post-Mortem, and Work Index

- **Branch**: `wip/next-gen-algebraic-nix` (base `master` untouched at upstream `15c7fcf`)
- **Last Verified Code Snapshot**: `f1c6d2e` (2027-01-02)
- **Purpose**: Single authoritative in-repository ledger of our enshrined target end state, non-negotiable architectural invariants, root-cause post-mortems of architectural drift, live metrics, and ordered work index. **Every contributor and delegated agent MUST read and enforce this ledger before editing any file.**

---

## 0. Canonical Enshrined End State (Confirmed Project North Star)

The end goal of the `gpucc` rewrite is to take `gpucc` v1's core breakthrough — **ultra-fast batch compilation running on the GPU** — and turn it from a `55.3K`-LOC CUDA-only / C99-only / `x86_64`-only prototype with no linker into a **concise, generic, portable, algebraic GPU compiler and linker toolchain** packaged natively for Nixpkgs:

1. **GPU-Resident Algebraic Compilation *and* Linking Across Vendor GPUs (Discrete PCIe + Unified Memory)**:
   - Push algebraic data-parallel execution on the GPU far beyond `v1`'s 9-state lexer and `{}` brace counter: run lexing (`LexEndo16`), token compaction (`GpuToken`), full `()[]{}<<<>>>` & C++/CUDA `< ... >` delimiter forests, stackless `MinAnsvKey` ANSV expression-tree construction, Euler-tour scopes, affine struct layout (`AffineAlign`), semiring CFG/known-bits dataflow, per-function machine emission, and parallel ELF64 linking (`gpucc-ld` symbol hashing, section GC/ICF, prefix-sum relocation scatter, zero-`.o` `SealedMemfd` fusion) **as chained pure-Rust binary SPIR-V 1.6 compute shaders on Vulkan 1.4 (`VK_API_VERSION_1_4`, `PhysicalStorageBuffer64` BDA)**.
   - Work out of the box on **standard discrete PCIe GPUs** (`StagedDeviceLocal`: NVIDIA RTX/datacenter, AMD RDNA, Intel Arc — uploading inputs once into `DEVICE_LOCAL` VRAM via `vkCmdCopyBuffer2`, keeping all intermediate passes in VRAM across `vkCmdPipelineBarrier2`, and copying back only compact final outputs to `HOST_CACHED` memory), while opportunistically taking **zero-copy (`ZeroCopyUma`, `UnifiedBuffer<T>`)** on coherent cached unified-memory systems (Grace-Blackwell GB10, Apple Silicon `KosmicKrisp`, APUs/iGPUs) and falling back deterministically (`rayon`, bit-identical output) only when no Vulkan 1.4 GPU exists.

2. **Concise, Non-Duplicated `$M + N$` Flat-Columnar Multi-Level Architecture (1 Frontend, 2 Flat IRs, 4 Target ISAs)**:
   - **$M = 3$ source language families in one unified `LangOpts`-parameterized flat-array frontend** (`C89..GNU23`, `C++11..GNU++23`, and single-source CUDA `.cu`) — no duplicated `cc1`/`cc1plus` parsers and no recursive heap ASTs (`Box<CxxExpr>`).
   - **Strictly 2 fixed-width unboxed flat IRs**:
     - **24-byte `CirNode` (`gpucc-cir`)**: typed nested tree IR for `CirConstEval`, LIFO RAII/`goto`/EH cleanup scopes, bitfields, `CIR -> CIR` single-source CUDA host/device outlining (`.nv_fatbin` + `-fgpu-rdc`), and `TargetAbi` aggregate dissolution.
     - **16-byte `#[repr(C)]` `MirInst` (`gpucc-ir`)**: flat basic-block CFG for semiring dataflow, fast linear-scan register allocation (eliminating `v1`'s `%rax`-accumulator `2.5×–7.25×` stack-spill slowdowns while prioritizing **compiler/linker speed** over heavy `-O3` passes), and codegen.
   - **$N = 4$ target ISAs** behind `MIR` (`aarch64`, `x86_64`, `NVPTX` through Blackwell `sm_121`, and `SPIR-V 1.6`), plus our `#![forbid(unsafe_code)]` GNU-compatible `aarch64`/`x86_64` assembler (`gpucc-as`) and DWARF unwind builder (`gpucc-ehframe`).

3. **Drop-In, 100% Clang/LLVM-Free Nixpkgs `stdenv` Alternative (`gpuccNgStdenv`) Capable of Building Real C/C++/CUDA Packages Up to PyTorch**:
   - Hermetically packaged via `flake.nix` (both in GPU-enabled Nix sandboxes via `extra-sandbox-paths` / resident `GPUCC_SOCKET` micro-batch coalescing daemon and in GPU-less fallback sandboxes), climbing the unmodified Nixpkgs graduation ladder from C systems libraries (`zlib`, `lz4`, `bzip2`, `numactl`, `xz`, `zstd`, `ucc`, `ucx`) through heavy C++/CUDA stacks (`ucc-cuda`, `cudaPackages.cutlass`, `cudaPackages.nccl`, `opencv4`, and ultimately `python3Packages.torch`).

---

## 1. Non-Negotiable Architectural Invariants (Hard Merge Gates)

No PR, worktree, or commit may merge to `wip/next-gen-algebraic-nix` if it violates any of these six invariants:

1. **GPU-First Execution (VRAM-Resident Pipeline, NOT Fine-Grained CPU `Vec` Bounce)**:
   - Like `gpucc` v1 (`src/arch_d.cu`), compilation and linking bulk passes execute **on the GPU** as pure-Rust binary **SPIR-V 1.6** compute shaders (`OpCapability PhysicalStorageBufferAddresses`, `VK_API_VERSION_1_4` minimum, validated with `spirv-val --target-env vulkan1.4` and Khronos `VK_LAYER_KHRONOS_validation` with `0` errors/warnings).
   - Intermediate pass buffers (`LexEndo16` states $\to$ `GpuToken` compaction $\to$ `()[]{}<<<>>>` & `< ... >` delimiter matching $\to$ stackless `MinAnsvKey` ANSV Cartesian expression forest $\to$ `CIR`/`MIR` passes) stay **resident on the GPU across `vkCmdPipelineBarrier2`**. Never copy per-pass results back to CPU `Vec`s only to re-upload them on the next pass.
   - CPU `rayon` exists **solely** as the deterministic bit-exact fallback when no Vulkan 1.4 GPU is available (`GPUCC_PURE_SANDBOX=1` / GPU-less Nix build sandboxes). Every GPU track must assert `stats.gpu_dispatches > 0` on live hardware.

2. **First-Class Discrete PCIe GPUs AND Unified-Memory (UMA) Systems**:
   - Hardware-coherent cached unified memory (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` on Grace-Blackwell GB10, Apple Silicon `KosmicKrisp`, AMD APUs, iGPUs) is an **opportunistic fast path (`MemoryTransport::ZeroCopyUma`)**, **NEVER a requirement**.
   - Standard discrete PCIe GPUs (RTX 30/40/50-series, A100/H100 PCIe, AMD RDNA discrete, Intel Arc discrete) where `DEVICE_LOCAL` VRAM is separate from `HOST_CACHED` system RAM (and PCIe BAR/ReBAR is write-combined non-`HOST_CACHED`) **MUST be supported natively (`MemoryTransport::StagedDeviceLocal`)**:
     - `HalConfig::default().require_coherent_unified_memory` MUST be `false`.
     - Upload raw inputs once (`HOST_VISIBLE | HOST_COHERENT` staging $\xrightarrow{\text{vkCmdCopyBuffer2}}$ pure `DEVICE_LOCAL` VRAM), keep all intermediate passes inside `DEVICE_LOCAL` VRAM, and copy back only compact final outputs ($\xrightarrow{\text{vkCmdCopyBuffer2}}$ `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` host staging — **never** performing CPU random reads over uncached write-combined PCIe BAR!).
     - Every GPU kernel test suite must pass on hardware in **both** `ZeroCopyUma` and forced `StagedDeviceLocal` (`GPUCC_VK_TRANSPORT=staged`) modes under Khronos validation layers.

3. **Strictly Two Unboxed Flat IRs (`CIR` + `MIR`) — Zero "IR Soup", Zero Compat Shims**:
   - **24-byte `CirNode` (`proto/gpucc-cir`)**: Typed flat-arena nested tree IR for language-level passes (`CirConstEval`, LIFO RAII/`goto`/EH cleanup scopes, bitfields, `transparent_union`, `CIR -> CIR` CUDA host/device outlining, `TargetAbi` aggregate dissolution).
   - **16-byte `#[repr(C)]` `MirInst` (`proto/gpucc-ir`)**: Flat basic-block CFG / closed-semiring `KnownBits` dataflow, linear-scan regalloc, and 4-target codegen (`aarch64`, `x86_64`, `NVPTX`, `SPIR-V 1.6`).
   - All redundant secondary IRs (`RewriteInst`/`RewriteBlock`, `ConstExpr`/`ConstStmt`, `Box<CxxExpr>`/`CxxStmt`, `HirModule`) are slated for **complete deletion** with zero wrapper types or compatibility bridges.

4. **One Unified Algebraic C / C++ / CUDA Frontend (`LangOpts`-Parameterized, Flat Arrays)**:
   - Never split into separate C (`cc1`) and C++ (`cc1plus`) parser crates, and never introduce a 3rd syntax-only AST crate (`gpucc-syntax -> gpucc-sema`).
   - C (`C89..GNU23`), C++ (`C++11..GNU++23`), and single-source CUDA (`.cu`) share one `LangOpts`-parameterized flat-array (`Co-dfns`-style) GPU-driven frontend lowering into `gpucc-cir::CirArena`.

5. **Preserve Upstream CUDA `v1` Reference Intact (`src/*.{cu,cuh,hpp}`)**:
   - All 21 files (`55,353` LOC) of upstream `kklemon/gpucc` v1 in `src/` and `tests/test_frontend.cu` remain untouched on `wip/next-gen-algebraic-nix` (and `master` stays clean at `15c7fcf`) as our direct architectural and performance baseline.

6. **Four Mandatory Merge Gates + Living Ledger Update on Every Merge**:
   - **Gate A**: Live hardware Vulkan 1.4 (`ZeroCopyUma` + forced `StagedDeviceLocal`) + `spirv-val --target-env vulkan1.4` + Khronos `VK_LAYER_KHRONOS_validation` + differential `gcc`/`g++`/GNU `as`/`ld` + `ptxas`/`nvlink`/`cuobjdump` + `qemu-x86_64` under `RUSTFLAGS="-D warnings"`.
   - **Gate B**: `GPUCC_PURE_SANDBOX=1` deterministic CPU fallback parity.
   - **Gate C**: `nix build --no-update-lock-file -L .#gpucc-proto` (hermetic GPU-less fallback + `lavapipe`).
   - **Gate D**: `nix build --no-update-lock-file -L .#gpucc-graduation-suite` + upstream `gcc.c-torture` / `mold/tests/elf` / Nixpkgs graduation regressions.
   - **Gate E (Nix Sandbox WITH Live Hardware GPU Passthrough)**: `nix build --no-update-lock-file -L --option extra-sandbox-paths "/dev/nvidiactl /dev/nvidia0 /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia-modeset /dev/nvidia-caps /sys/module/nvidia /usr/share/glvnd /usr/lib/aarch64-linux-gnu" .#gpucc-ng-gpu-test-pkg` — proving live hardware Vulkan 1.4 SPIR-V 1.6 execution and resident-daemon `gpuccNgStdenv` compilation **inside** the Nix sandbox (`requiredSystemFeatures = [ "cuda" ]`).
   - Update this ledger (`docs/work_ledger.md`), `AGENTS.md`, and `docs/roadmap_and_status.md` when architectural metrics or graduation milestones change.

---

## 2. Post-Mortem: How Architectural Drift Happened (and What Is Fixing It)

| Drift / Defect Discovered | Exact Root Cause in `proto/` | Remediation (Active / Queued) |
|---|---|---|
| **1. Discrete PCIe GPUs rejected by default (`gpucc-hal`) & PCIe BAR/staging flaws (`gpucc-vk`)** | `HalConfig::default()` (`proto/gpucc-hal/src/backend.rs:134,430`) set `require_coherent_unified_memory: true` to avoid staging copies on our local DGX Spark GB10 UMA outlier. Meanwhile, `gpucc-vk::scan_staged` (`engine.rs:1464`) bound host-visible arenas directly as compute BDA pointers over PCIe, and `HostReadback` (`engine.rs:748`) allowed uncached write-combined `DEVICE_LOCAL \| HOST_VISIBLE` BAR fallback. | **Track W-05 (`dc72244`, MERGED)**: Set `require_coherent_unified_memory = false`; landed `MemoryTransport::{ZeroCopyUma, StagedDeviceLocal}` (`GPUCC_VK_TRANSPORT=auto\|uma\|staged`) with `vkCmdCopyBuffer2` into pure unmapped `DEVICE_LOCAL` VRAM, zero mid-pipeline PCIe round-trips, strict `HOST_CACHED` readback staging, and `106/106` Khronos sync-validated tests (`56/56` sync checks, `0` findings) in both UMA (`488.7 MB/s`) and forced staged (`402.8 MB/s`) modes on GB10 + `lavapipe`. |
| **2. Compiler passes drifted onto CPU (`proto/gpucc-fe/src/cxx/*`, `GrainTable`, `daemon.rs:830`)** | (a) `ComputeBackend` took `&[M] -> Vec<M>`, copying in/out of `Vec` per pass (`54 ms` copy vs `2.5 ms` GPU scan), prompting a worker to set `affine_align`/`bicyclic`/`euler` grains to `usize::MAX`. (b) `daemon.rs:830` dropped the GPU `FusedFrontendWave` instead of feeding it to Stage 3. (c) Language-feature agents optimized for GPU-less Nix Gates C/D and wrote a 256 MiB-stack recursive-descent `Box<CxxExpr>` CPU parser (`78.7K` LOC in `gpucc-fe`). | **Track W-01 (`eeb84af`, MERGED)** landed 23 pure-Rust binary SPIR-V 1.6 GPU shaders for token compaction (`GpuToken`), `()[]{}<<<>>>` + `< ... >` bracket matching, and stackless `MinAnsvKey` ANSV expression forests (`486.2 MB/s`, `219.1 M tok/s` on GB10); **Track W-06** wires GPU wave outputs directly into flat-array `CIR` lowering and deletes `Box<CxxExpr>` + the 256 MiB CPU stack. |
| **3. "IR Soup" (6 IRs across `191,505` `src` LOC instead of 2 IRs)** | Incremental feature tracks added disconnected `RewriteInst` (`gpucc-codegen/src/{rewrite,dataflow}.rs`, `2,303` LOC, never called!), `ConstExpr` (`constexpr_eval.rs` + `constexpr_bridge.rs`), `Box<CxxExpr>` (`cxx/ast.rs`), and `HirModule` (`hir.rs` + `lower_mir.rs`) alongside `CirNode` and `MirInst`. | **Track W-02 (`8d2f587`, MERGED)** deleted `RewriteInst`/`dataflow.rs` (`-2,303` LOC), moved `KnownBits`/semiring CFG rewrites onto 16-byte `MirInst`, dropped `gpucc-cir` from `gpucc-codegen`, and landed direct `CirConstEval` over `CirArena`; **Track W-06** then deletes `ConstExpr`, `CxxExpr`, `HirModule`, and `lower_mir.rs` (`-67,277` LOC). |
| **4. Stale `docs/roadmap_and_status.md` & missing in-repo ledger** | `docs/roadmap_and_status.md` was left frozen at `c25eb00` (Dec 31, 9 crates, `114.9K` LOC), and the 272-file audit lived only in an external agent session directory rather than `docs/`. | **Fixed now**: `docs/work_ledger.md` committed in-repo alongside a fully updated `docs/roadmap_and_status.md`. |

---

## 3. Live Workspace Census & Scoreboards (Snapshot `3877fc0`)

### 3.1 Crate Size & Test Census (`13` workspace crates)

Curated external workspace dependencies (`proto/Cargo.toml`): `ash` (`0.38`, runtime `dlopen`, no linked loader required at build), `rayon` (`1.10`), `rustc-hash` (`2.1`, `FxHashMap`), `memmap2` (`0.9`), `bitflags` (`2.8`), `smallvec` (`1.14`), `bytemuck` (`1.21`).

| Crate | `src` files | `src` LOC | `test` files | `test` LOC | `#[test]` | Role & Deduplication Target |
|---|---:|---:|---:|---:|---:|---|
| `gpucc-algebra` | 9 | 6,342 | 3 | 2,778 | 26 | `#[repr(C)]` monoids (`LexEndo16`, `BicyclicDyck`, `AffineAlign`, `PolyHashEndo64`, `CondMaskMonoid`, `MinAnsvKey`), semiring CFG solver, CPU `rayon` backend. |
| `gpucc-vk` | 8 | 7,784 | 5 | 6,087 | 41 | Strict Vulkan 1.4 (`VK_API_VERSION_1_4`) pure-Rust binary SPIR-V 1.6 emitter, BDA arenas, `UnifiedBuffer<T>`, multi-TU `AdaptiveWaveEngine` (+ adding `StagedDeviceLocal` discrete-VRAM transport & GPU parse kernels). |
| `gpucc-hal` | 4 | 2,346 | 2 | 2,344 | 37 | Vulkan 1.4 + deterministic CPU fallback dispatcher (+ fixing `require_coherent_unified_memory = false` & transport-aware grain tables). |
| `gpucc-preproc` | 7 | 10,501 | 6 | 6,712 | 83 | `CondMaskMonoid` `#if` scan, GNU/C++20 macro engine, `HeaderCache`, clean-room builtin headers (+ absorbing GNU token normalization). |
| `gpucc-cir` | 9 | 13,779 | 9 | 5,186 | 86 | Unboxed 24-byte `CirNode` flat-arena IR, parallel `NanopassPipeline` (+ adding `CirConstEval` & shared builtins/SIMD/CUDA outlining). |
| `gpucc-fe` | 30 | **78,741** | 4 | 1,648 | 45 | **Primary bloat target (`41.1%` of `src` LOC)**: currently houses legacy `HirModule`, `lower_mir.rs`, `gnu_norm.rs`, and CPU `cxx/*` (`Box<CxxExpr>`). Target: `<18K` LOC unified GPU-driven `CIR` frontend. |
| `gpucc-ir` | 7 | 7,530 | 2 | 2,286 | 35 | 16-byte `#[repr(C)]` `MirInst`, `lower_cir.rs` (`CIR -> MIR`), backward bitset DCE (+ adding `mir_rewrite.rs` `KnownBits` semiring simplification; deleting `constexpr_eval.rs`). |
| `gpucc-codegen` | 13 | 17,410 | 44 | 35,815 | 302 | Backward-bitset liveness/fusion + linear-scan regalloc + `aarch64`, `x86_64`, `NVPTX`, `SPIR-V 1.6` emitters (+ deleting dead `2,303`-LOC `rewrite.rs`/`dataflow.rs`). |
| `gpucc-as` | 9 | 10,721 | 10 | 3,920 | 64 | `#![forbid(unsafe_code)]` AArch64 (+ NEON) & AT&T x86-64 (+ SSE..AVX2/FMA3) ELF64 assembler & `.cfi_*` `.eh_frame` synthesizer. |
| `gpucc-ehframe` | 5 | 5,380 | 1 | 1,912 | 50 | `#![forbid(unsafe_code)]` DWARF `zR`/`zPLR` `.eh_frame`, `.eh_frame_hdr`, and `.gcc_except_table` LSDA builder. |
| `gpucc-ld` | 15 | 17,865 | 20 | 25,367 | 154 | Parallel ELF64 linker (`mmap` + `SealedMemfd`), `--gc-sections`, `--icf`, `--eh-frame-hdr`, veneers, TLS, `--version-script`, `.symver` (+ adding GPU symbol/reloc kernels). |
| `gpucc-driver` | 10 | 8,136 | 8 | 5,605 | 68 | `gcc`/`g++`/`nvcc` CLI driver, `-std=` matrix, `.d` depfiles, `.nv_fatbin` packager, VFS, micro-batch coalescer protocol. |
| `gpucc-ng` | 4 | 4,970 | 12 | 10,796 | 55 | End-to-end resident daemon & multi-call compiler/assembler/linker binary backing `gpuccNgStdenv`. |
| **Total (`3877fc0`)** | **130** | **191,505** | **126** | **110,456** | **1,046** | **301,961 total Rust LOC** (+ `55,353` LOC untouched `v1` CUDA reference in `src/`). |

### 3.2 Measured Conformance, Speed & Nixpkgs Graduation Scoreboards

- **Upstream Conformance Suites (`W-03`, zero-false-positive hardened scoreboards)**:
  - `gcc.c-torture/compile` (GNU11, AArch64): **`1,285 / 1,633` (`78.69%`)** (`348` failed, `384` target/dialect excluded, `0` unexpected GCC reference failures)
  - `gcc.c-torture/execute` (GNU11, AArch64): **`1,305 / 1,582` (`82.49%`)** (`277` failed, `120` target/dialect excluded, `0` unexpected GCC reference failures)
  - `mold/tests/elf` (AArch64): **`123 / 535` (`22.99%`)** (`412` failed incl. all 32 LTO `-plugin` cases counted honestly as failures; `204` host/arch excluded)
- **Real Unmodified Nixpkgs Packages Graduated 100% Natively via `gpuccNgStdenv` (`8` graduated)**:
  1. `pkgs.zlib` (`1.4`) — PASS
  2. `pkgs.lz4` (`1.11.1`) — PASS
  3. `pkgs.bzip2` (`1.0.8`) — PASS
  4. `pkgs.numactl` (`2.0.19`) — PASS
  5. `pkgs.xz` (`5.8.4`) — PASS
  6. `zstd-c` (`1.6.0`) — PASS
  7. `pkgs.zstd` (`1.6.0`, full mixed C + multi-threaded C++17 `pzstd`, `doCheck = true`) — PASS
  8. `pkgs.ucc` (`1.9.0`, all 135 C/ASM TUs + `libucc.so` + `ucc_info`) — PASS (`/nix/store/v7znj8n3bax4wlgicsdkgcy8zh3fnzyj-ucc-1.9.0`)
- **Recent Measured Compiler-Throughput Wins Landed on `wip/next-gen-algebraic-nix`**:
  - `d038511`: `6.24×` `<arm_neon.h>` compile-time speedup via `static inline` reachability pruning (`187.18 ms -> 30.00 ms`).
  - `4065abc`: `3.44×` C++17 SFINAE speedup via $O(\Delta)$ undo trail & `FxHashMap` (`335.19 ms -> 97.47 ms`).
  - `3877fc0`: `15.53×–19.54×` faster MIR liveness+fusion and `3.98×–6.25×` faster AArch64/x86-64 ELF64 codegen via zero-per-instruction-allocation backward bitset sweeps.

---

## 4. Ordered Work Index & Active Engineering Queue

| ID | Track | Branch / Worktree | Owner / Reviewer | Status | Scope & Exit Criteria |
|---|---|---|---|---|---|
| **W-01** | SPIR-V 1.6 GPU Frontend Parse Kernels (`GpuToken` compaction, `()[]{}<<<>>>` + `< >` matching, stackless `MinAnsvKey` ANSV forest) | `fh/fh-gpu-vk-parse-kernels` (`3847713` / `eeb84af`) | `cb1e7cb1876c` + `ce3de27b8d3c` | **MERGED (`eeb84af`)** | 23 pure-Rust binary SPIR-V 1.6 shaders in `gpucc-{algebra,vk,hal}`, `spirv-val`, Khronos sync validation `0` warnings, `486.2 MB/s` (`219.1 M tok/s`) on GB10, 16B BDA alignment + line-splice `>` coalescing hardened, bit-exact CPU parity. |
| **W-02** | Collapse IR #4 (`RewriteInst`) & Land Direct `CirConstEval` Over `CirArena` | `fh/fh-collapse-irs-cir-consteval` (`433c9f2` / `8d2f587`) | `ce3de27b8d3c` + `cb1e7cb1876c` | **MERGED (`8d2f587`)** | Deleted `gpucc-codegen/src/{rewrite,dataflow}.rs` (`-2,303` LOC) & unused `gpucc-cir` dep; wired 16B `MirInst` `mir_rewrite.rs` `KnownBits` into `mir.rs`; landed `gpucc-cir/src/const_eval.rs` (`209/209` Gate A & B, `400K` `binary128` differential checks). |
| **W-03** | Upstream `gcc.c-torture` & `mold/tests/elf` Conformance Harnesses | `fh/fh-upstream-torture-mold-harnesses` (`9b06569` / `68b1bc8`) | `cb1e7cb1876c` + `ce3de27b8d3c` | **MERGED (`68b1bc8`)** | Automated smoke + full zero-false-positive scoreboard runners in `gpucc-codegen` and `gpucc-ld` (`12/12` Gate A & B). |
| **W-04** | `-ftime-report` 6-Phase Profiler & 128-Bit BLAKE3 Daemon `.o` Memoization | `fh/fh-ng-timereport-daemon-memo` (`7e2aa1f`) | `ce3de27b8d3c` + `cb1e7cb1876c` | **MERGED** | Sub-10 µs warm daemon cache hits (`38×` C++ template rebuild speedup), 6-phase `-ftime-report` / `GPUCC_TIME_REPORT` stderr profiler, hardened BLAKE3 cache key (compiler/ptxas digests, RDC module IDs, depfiles, `-o -` stdout isolation, 128 MiB LRU; `74/74` Gate A & B). |
| **W-05** | **Discrete PCIe GPU `StagedDeviceLocal` + UMA `ZeroCopyUma` Dual-Tier Vulkan 1.4 Transport** | `fh/fh-vk-discrete-staged-transport` (`d49a859` / `dc72244`) | `ce3de27b8d3c` + `cb1e7cb1876c` | **MERGED (`dc72244`)** | `HalConfig::default().require_coherent_unified_memory = false`; pure unmapped `DEVICE_LOCAL` VRAM compute arenas + `vkCmdCopyBuffer2` upload & `HOST_CACHED` readback staging; zero mid-pipeline PCIe transfers; UMA vs discrete `GrainTable`; `106/106` passed across Gate A1/A2/B (`56/56` Khronos sync validations, `0` findings). |
| **W-06a** | **`CIR -> CIR` CUDA Outlining, `goto`/Label LIFO Cleanups, Inline Asm & `gpucc-preproc` Padded Byte Normalizer** | `fh/fh-cir-cuda-outline-and-preproc-norm` (`6fb6add` / `6b6ebc0`) | `cb1e7cb1876c` + `ce3de27b8d3c` | **MERGED (`6b6ebc0`)** | `cuda_outline.rs` (`dim3` 2-GPR `TargetAbi` dissolution, TU `module_id` static kernel disambiguation), `lower_cir` `Label`/`Goto` lexical-occurrence cleanups & `InlineAsm`, `PreprocTokenStream::into_normalized_buffer` (`310/310` Gate A & B, `sizeof(CirStmt)=40`, `sizeof(CirExpr)=64`). |
| **W-06b** | **Zero-`Box` Flat-Array GPU `ParseTuView -> CirArena` C89..GNU23 Frontend & Resident Daemon `ParseWave` Wiring** | `fh/fh-fe-gpu-parse-c-cir` (`c2030a2` / `f4bc484`) | `ce3de27b8d3c` + `cb1e7cb1876c` | **MERGED (`f4bc484`)** | Stops dropping Stage-2 GPU wave in `daemon.rs`; feeds borrowed `ParseTuView` columns directly into `proto/gpucc-fe/src/cir_fe/` -> `lower_cir` (`1` `vkQueueSubmit`, `111` SPIR-V 1.6 dispatches, `174/174` Gate A & B, `70/70` sampled Nixpkgs C TUs, `4,096` AArch64/x86-64 GCC differential ABI pairs). |
| **W-06c-1** | **100% C89..GNU23 Cutover Onto `gpucc_preproc::norm -> GPU ParseWave -> cir_fe -> lower_cir` (Zero HIR Fallback)** | `fh/fh-fe-c-cir-100pct-cutover` (`f28cb7a` / `b80c94d`) | `cb1e7cb1876c` + `ce3de27b8d3c` | **MERGED (`b80c94d`)** | All C TUs (`-c`, `-fsyntax-only`, compile-and-link, `--daemon`) run through `preproc::norm -> ParseWave -> cir_fe -> lower_cir` (`0` HIR fallback); VLA/pointer-to-VLA strides & `cleanup(fn)` lifetimes, extended `asm`, NEON/SSE SIMD, `<tgmath.h>`/FP classification, `static inline` pruning (`464/464` Gate A & B, `114/114` Nixpkgs C objects GPU==CPU bit-identical). |
| **W-06c-2** | **Unify C++11..23 & Single-Source CUDA Onto `cir_fe` and Delete `75,137` LOC of Legacy CPU Parsers/IRs** | `fh/fh-unified-gpu-cir-frontend` | `cb1e7cb1876c` + `ce3de27b8d3c` | **IN PROGRESS (DISPATCHING)** | Extend `cir_fe` over GPU `ParseTuView<'_>` (`< ... >` + `<<< ... >>>`) to C++11..GNU++23 & `.cu` (`cuda_outline.rs`); delete `cxx/*` (`Box<CxxExpr>` + 256 MiB stack), `hir.rs`, `c99_ext.rs`, `lower_mir.rs`, `expr_ansv.rs`, `gnu_norm.rs`, `lexer.rs`, `dyck.rs`, `layout_euler.rs`, `cuda_abi.rs`, `constexpr_eval.rs`. |
| **W-07a/b** | **SPIR-V 1.6 GPU ELF64 Linker Shaders (`gpucc-vk`/`gpucc-hal`) & End-to-End `gpucc-ld` Wave Integration** | `fh/fh-ld-gpu-linker-wiring` (`be31518` / `bef01d8`) | `ce3de27b8d3c` + `cb1e7cb1876c` | **MERGED (`bef01d8`)** | 9 SPIR-V 1.6 linker shaders (`20.60 GB/s` / `160.98 M relocs/s` GB10 UMA, `13.59 GB/s` staged), duplicate `AlignAffine` deleted in `gpucc-ld`, `280/280` Gate A1/A2/B (`0` Khronos sync findings, `14,336` GNU `ld` weak-reloc differential matches). |
| **W-07c** | **SPIR-V 1.6 MIR `KnownBits` & Backward Liveness Dataflow Wave Shaders (`gpucc-vk`/`gpucc-hal`) & `gpucc-{hal,codegen}` Test Decoupling** | `fh/fh-vk-mir-dataflow-and-test-decouple` (`2a7ed7d` / `f1c6d2e`) | `ce3de27b8d3c` + `cb1e7cb1876c` | **MERGED (`f1c6d2e`)** | 4 SPIR-V 1.6 `MirStage` shaders chained in `1` `vkQueueSubmit` (`279.45 M insts/s` GB10 UMA, `219.73 M insts/s` staged incl. DMA, `EhPad`/`EhFilter` unwind liveness, signed narrow `ConstInt` sign-extension, all 72 `MirOp`s & 13 `MirType`s verified); `415/415` Gate A1/A2/B (`0` Khronos sync findings); `0` remaining legacy `gpucc_fe` imports in `gpucc-{hal,codegen}`. |
| **W-08** | **Nixpkgs Graduation Ladder & Upstream `gcc.c-torture` / `mold` Pass-Rate Drive** | `nix/graduation-real.nix` + subsystems | Continuous alongside `W-06`/`W-07` | **QUEUED P1** | Graduate `pkgs.ucx` (`1.23.2`) & `ucc-cuda` (`1.9.0`) (unblocked by contextual `override`/`final` + CCCL/CUDA headers), then `cudaPackages.cutlass` (`4.8.1`), `cudaPackages.nccl` (`2.32.7-1`), `pkgs.opencv4` (`4.14.0`), and `python3Packages.torch`. |

---

## 5. Explicit Legacy / Wrong-Implementation Deletion Ledger (`69,580` `src` LOC Slated for Complete Removal)

No legacy CPU parser, redundant IR, or compatibility wrapper is retained once its GPU-first / 2-IR replacement lands:

| Legacy Subsystem / Wrong Implementation | Exact Files to Delete Outright | `src` LOC | Replacement & Deletion Track |
|---|---|---:|---|
| **IR #4: Disconnected `RewriteInst`/`RewriteBlock` + unused `gpucc-cir` dep in `gpucc-codegen`** | `proto/gpucc-codegen/src/{rewrite.rs,dataflow.rs}` (+ ~1,350 LOC duplicate folding in `nanopass.rs` & `mir.rs`) | **2,303** | **DELETED in `W-02` (`272e5a5`)**; replaced by 16B `MirInst` `proto/gpucc-ir/src/mir_rewrite.rs`. |
| **Discrete-GPU rejection & disabled GPU grain workarounds** | `require_coherent_unified_memory: true` + `usize::MAX` grains in `proto/gpucc-hal/src/backend.rs`; PCIe-bound `scan_staged` in `proto/gpucc-vk/src/engine.rs` | *(in-place)* | **DELETED in `W-01` (`eeb84af`) & `W-05` (`dc72244`)** (`MemoryTransport::{ZeroCopyUma, StagedDeviceLocal}`). |
| **IR #5: Secondary `ConstExpr`/`ConstStmt` AST & bridge** | `proto/gpucc-ir/src/constexpr_eval.rs` (`1,087`), `proto/gpucc-fe/src/cxx/constexpr_bridge.rs` (`1,897`) | **2,984** | **Deleted in `W-06`**; replaced by `proto/gpucc-cir/src/const_eval.rs` (`W-02`). |
| **IR #6: `HirModule`, `HIR -> MIR` bypass, `String` GNU normalizer, CPU `Vec`-stack `dyck.rs` & `lexer.rs`** | `proto/gpucc-fe/src/{hir.rs (13,720), lower_mir.rs (5,917), gnu_norm.rs (2,417), lexer.rs (768), layout_euler.rs (272), dyck.rs (263)}` | **23,357** | **Deleted in `W-06`**; replaced by `W-01` SPIR-V 1.6 GPU parse wave + `gpucc-preproc` token norm + `gpucc-cir` lowering. |
| **IR #3: 256 MiB-stack CPU recursive-descent `Box<CxxExpr>` AST & direct `CXX -> MIR` lowering** | `proto/gpucc-fe/src/cxx/{ast.rs, cursor.rs, parser_*.rs, lower_*.rs, mod.rs, overload.rs, substitution.rs, templates.rs, traits.rs, types.rs}` | **39,431** | **Deleted in `W-06`**; replaced by one `LangOpts`-parameterized flat-array GPU-driven `CIR` frontend. |
| **Duplicate `MIR`-level manual CUDA `dim3` / `cudart` ABI lowering** | `proto/gpucc-fe/src/cuda_abi.rs` (`598`), `proto/gpucc-ir/src/cuda_abi.rs` (`907`) | **1,505** | **Deleted in `W-06`**; replaced by `CIR -> CIR` host/device outlining ahead of `TargetAbi` dissolution. |
| **Total Legacy `proto/` Code Scheduled for Deletion** | | **69,580** | Leaves strictly **1 unified GPU-driven frontend** and **2 flat IRs (`CIR` + `MIR`)**. |

