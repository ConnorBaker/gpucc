# `gpucc` Agent Instructions (`AGENTS.md` / `CLAUDE.md`)

Read [`docs/work_ledger.md`](docs/work_ledger.md) and [`docs/roadmap_and_status.md`](docs/roadmap_and_status.md) before making architectural or cross-crate edits. Every session and merge MUST advance and obey the enshrined end state and invariants below.

---

## 0. Enshrined Canonical End State (North Star)

`gpucc` rewrites upstream `v1`'s breakthrough (**ultra-fast batch compilation executing on the GPU**) from a `55.3K`-LOC CUDA-only / C99-only / `x86_64`-only prototype without a linker into a **concise, generic, portable, algebraic GPU compiler and linker toolchain** packaged natively for Nixpkgs:

1. **GPU-Resident Algebraic Compilation *and* Linking Across Vendor GPUs (Discrete PCIe + Unified Memory)**:
   - Execute lexing (`LexEndo16`), token compaction (`GpuToken`), full `()[]{}<<<>>>` & C++/CUDA `< ... >` delimiter forests, stackless `MinAnsvKey` ANSV expression-tree construction, Euler-tour scopes, affine struct layout (`AffineAlign`), semiring CFG/known-bits dataflow, per-function machine emission, and parallel ELF64 linking (`gpucc-ld` symbol hashing, section GC/ICF, prefix-sum relocation scatter, zero-`.o` `SealedMemfd` fusion) **as chained pure-Rust binary SPIR-V 1.6 compute shaders on Vulkan 1.4 (`VK_API_VERSION_1_4`, `PhysicalStorageBuffer64` BDA)**.
   - Work out of the box on **standard discrete PCIe GPUs** (`StagedDeviceLocal`: NVIDIA RTX/datacenter, AMD RDNA, Intel Arc — uploading inputs once into pure `DEVICE_LOCAL` VRAM via `vkCmdCopyBuffer2`, keeping all intermediate passes in VRAM across `vkCmdPipelineBarrier2`, and copying back only compact final outputs to `HOST_CACHED` memory), while opportunistically using **zero-copy (`ZeroCopyUma`, `UnifiedBuffer<T>`)** on coherent cached unified-memory hosts (Grace-Blackwell GB10, Apple Silicon `KosmicKrisp`, APUs/iGPUs) and falling back deterministically (`rayon`, bit-identical output) only when no Vulkan 1.4 GPU exists.

2. **Concise, Non-Duplicated `$M + N$` Flat-Columnar Multi-Level Architecture (1 Frontend, 2 Flat IRs, 4 Target ISAs)**:
   - **$M = 3$ source language families in one unified `LangOpts`-parameterized flat-array frontend** (`C89..GNU23`, `C++11..GNU++23`, and single-source CUDA `.cu`) — no duplicated `cc1`/`cc1plus` parsers and no recursive heap ASTs (`Box<CxxExpr>`).
   - **Strictly 2 fixed-width unboxed flat IRs**:
     - **24-byte `CirNode` (`gpucc-cir`)**: typed nested tree IR for `CirConstEval`, LIFO RAII/`goto`/EH cleanup scopes, bitfields, `CIR -> CIR` single-source CUDA host/device outlining (`.nv_fatbin` + `-fgpu-rdc`), and `TargetAbi` aggregate dissolution.
     - **16-byte `#[repr(C)]` `MirInst` (`gpucc-ir`)**: flat basic-block CFG for semiring dataflow, fast linear-scan register allocation (prioritizing **compiler/linker speed** while eliminating `v1`'s `%rax`-accumulator stack-spill penalty), and codegen.
   - **$N = 4$ target ISAs** behind `MIR` (`aarch64`, `x86_64`, `NVPTX` through Blackwell `sm_121`, and `SPIR-V 1.6`), paired with our `#![forbid(unsafe_code)]` GNU-compatible `aarch64`/`x86_64` assembler (`gpucc-as`) and DWARF unwind builder (`gpucc-ehframe`).

3. **Drop-In, 100% Clang/LLVM-Free Nixpkgs `stdenv` Alternative (`gpuccNgStdenv`) Up to PyTorch**:
   - Hermetically packaged via `flake.nix` (both in GPU-enabled Nix sandboxes via `extra-sandbox-paths` / resident `GPUCC_SOCKET` micro-batch coalescing daemon and in GPU-less fallback sandboxes), climbing the unmodified Nixpkgs graduation ladder from C systems libraries (`zlib`, `lz4`, `bzip2`, `numactl`, `xz`, `zstd`, `ucc`, `ucx`) through heavy C++/CUDA stacks (`ucc-cuda`, `cudaPackages.cutlass`, `cudaPackages.nccl`, `opencv4`, and ultimately `python3Packages.torch`).

---

## 1. Non-Negotiable Project Invariants

1. **GPU-First Execution (VRAM-Resident SPIR-V 1.6 Pipelines)**:
   - The core thesis of `gpucc` is executing compilation and linking passes **on the GPU** via pure-Rust binary **SPIR-V 1.6** compute shaders (`VK_API_VERSION_1_4` minimum, `PhysicalStorageBuffer64` BDA, `maintenance5` inline shader modules, `vkCmdPipelineBarrier2`).
   - Keep multi-pass intermediate buffers (`LexEndo16` states $\to$ `GpuToken` compaction $\to$ `()[]{}<<<>>>` & `< ... >` delimiter matching $\to$ stackless `MinAnsvKey` ANSV expression forest $\to$ `CIR`/`MIR`/`ld` passes) **resident on the GPU across barriers** — never bounce per-pass results in and out of CPU `Vec`s.
   - CPU `rayon` is **strictly the deterministic fallback** when no Vulkan 1.4 hardware GPU is available (`GPUCC_PURE_SANDBOX=1` / `GPUCC_FORCE_CPU=1`). Never implement a bulk pass on CPU-only when it belongs on the GPU, and never disable GPU grains (`usize::MAX`) to paper over host-copy overhead.
   - Every new SPIR-V 1.6 kernel must pass `spirv-val --target-env vulkan1.4`, run with **zero errors/warnings** under Khronos `VK_LAYER_KHRONOS_validation`, and assert `stats.gpu_dispatches > 0` on live GPU hardware.

2. **Both Discrete PCIe GPUs (`StagedDeviceLocal`) AND Coherent Unified-Memory GPUs (`ZeroCopyUma`)**:
   - Hardware-coherent cached unified memory (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` on NVIDIA Grace-Blackwell GB10, Apple Silicon `KosmicKrisp`, AMD APUs, iGPUs) is an **outlier fast path (`ZeroCopyUma`)**, **NOT** a baseline assumption.
   - Standard discrete PCIe GPUs (RTX 30/40/50, A100/H100 PCIe, AMD RDNA discrete, Intel Arc discrete) where `DEVICE_LOCAL` VRAM is separate from `HOST_CACHED` system RAM (and BAR/ReBAR is uncached write-combined) **MUST work out of the box**:
     - `HalConfig::default().require_coherent_unified_memory` MUST be `false`.
     - In `StagedDeviceLocal` mode, upload raw inputs once via `vkCmdCopyBuffer2` into pure `DEVICE_LOCAL` VRAM, run all chained compute passes in `DEVICE_LOCAL` VRAM with zero mid-pipeline PCIe transfers, and copy only compact final outputs via `vkCmdCopyBuffer2` into `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` staging memory (never CPU-reading uncached write-combined BAR memory!).
     - Test GPU pipelines in **both** `ZeroCopyUma` and forced `StagedDeviceLocal` (`GPUCC_VK_TRANSPORT=staged`) modes under Khronos validation layers.

3. **Strictly Two Unboxed Flat IRs (`CIR` + `MIR`) & One Unified Algebraic Frontend — Zero Compat Shims**:
   - **24-byte `CirNode` (`proto/gpucc-cir`)**: Typed flat-arena nested tree IR (`CirConstEval`, LIFO RAII/`goto`/EH scopes, bitfields, `transparent_union`, `CIR -> CIR` CUDA outlining, `TargetAbi` dissolution).
   - **16-byte `#[repr(C)]` `MirInst` (`proto/gpucc-ir`)**: Flat basic-block CFG (`size_of::<MirInst>() == 16`), closed-semiring `KnownBits` dataflow, linear-scan regalloc, and 4-target codegen (`aarch64`, `x86_64`, `NVPTX`, `SPIR-V 1.6`).
   - **One `LangOpts`-parameterized flat-array frontend** for C (`C89..GNU23`), C++ (`C++11..GNU++23`), and single-source CUDA (`.cu`) — never split into separate C (`cc1`) and C++ (`cc1plus`) parser crates, never add a 3rd syntax-only AST crate, and never leave compatibility shims, wrapper types, or dead IRs behind.

4. **Do Not Touch Legacy Upstream CUDA `v1` (`src/*.{cu,cuh,hpp}`, `tests/test_frontend.cu`, `nix/gpucc-cc.c`)**:
   - Leave `v1` files untouched as our clean reference baseline unless explicitly instructed otherwise. Keep `master` untouched at upstream `15c7fcf`; active development lives on `wip/next-gen-algebraic-nix`.

5. **Workspace Hygiene & Rust Quality**:
   - Rust `edition = "2024"`, uniform `MIT OR Apache-2.0` license, zero LLVM/Clang dependency, `0` warnings under `RUSTFLAGS="-D warnings"`.
   - **NEVER run `cargo generate-lockfile` or unlocked network fetches** (`proto/Cargo.lock` is consumed offline by Nix `cargoLock.lockFile`). Always pass `--offline --locked` (or `cargo check --offline` only when internal workspace member dependency edges in `Cargo.toml` intentionally change).

---

## 2. Build, Validation & Nix-Sandbox-With-GPU Commands

### Direct Offline Cargo + Live Vulkan 1.4 / Khronos Validation (Gate A) & Pure-CPU Fallback (Gate B)
Use a worktree-private `CARGO_TARGET_DIR` (in `/tmp/...`, cleaned up before finishing) and `nix develop --offline --no-write-lock-file -c ...`:

```bash
# Gate A: Live hardware GPU (Vulkan 1.4 + spirv-val + Khronos validation layers + CUDA 13.5 ptxas/nvlink/cuobjdump + qemu-x86_64)
nix develop --offline --no-write-lock-file -c env \
  RUSTFLAGS="-D warnings" \
  cargo test --offline --locked --manifest-path proto/Cargo.toml --workspace

# Gate B: Deterministic GPU-less pure-sandbox fallback parity
nix develop --offline --no-write-lock-file -c env \
  GPUCC_PURE_SANDBOX=1 \
  RUSTFLAGS="-D warnings" \
  cargo test --offline --locked --manifest-path proto/Cargo.toml --workspace
```

### Pure Nix Sandbox Gates (Gates C & D — GPU-less `lavapipe` + deterministic CPU fallback)
Never run two `nix build` commands in parallel on the same lock/daemon queue; serialize them with `&&`:

```bash
nix build --no-update-lock-file -L .#gpucc-proto && \
nix build --no-update-lock-file -L .#gpucc-graduation-suite
```

### Nix Sandbox WITH Live Hardware GPU Passthrough (Gate E — In-Sandbox Vulkan 1.4 & CUDA Execution!)
Nix's Linux build sandbox hides `/dev/nvidia*` and host driver `.so` files by default, **but `connorbaker` is in `extra-trusted-users` and `extra-system-features = cuda` is enabled in `/etc/nix/nix.custom.conf`**. Pass `--option extra-sandbox-paths` (documented in [`nix/README.md`](nix/README.md#L200-L245)) to expose the live GPU directly inside the hermetic Nix sandbox without disabling `sandbox = true`:

```bash
# Next-gen Vulkan 1.4 + gpuccNgStdenv live hardware GPU execution inside the Nix sandbox
# (substitute x86_64-linux-gnu on x86_64 Debian/Ubuntu, or /run/opengl-driver on NixOS;
#  note /sys/module/nvidia and /usr/share/glvnd are required by NVIDIA's headless EGL-backed Vulkan ICD!):
nix build --no-update-lock-file -L \
  --option extra-sandbox-paths "/dev/nvidiactl /dev/nvidia0 /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia-modeset /dev/nvidia-caps /sys/module/nvidia /usr/share/glvnd /usr/lib/aarch64-linux-gnu" \
  .#gpucc-ng-gpu-test-pkg

# Upstream CUDA v1 live hardware GPU execution inside the Nix sandbox:
nix build --no-update-lock-file -L \
  --option extra-sandbox-paths "/dev/nvidiactl /dev/nvidia0 /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia-modeset /dev/nvidia-caps /sys/module/nvidia /usr/lib/aarch64-linux-gnu" \
  .#gpucc-gpu-test-pkg
```

*(Note: `nix/gpucc-proto.nix` wraps `gpucc-ng` and `gpucc-vk` so that when `/usr/lib/*-linux-gnu` is mounted via `extra-sandbox-paths`, only `libGLX_nvidia.so*` / `libcuda.so*` / `libnvidia-*.so*` are symlinked into an isolated `0700` runtime ICD directory — never polluting `LD_LIBRARY_PATH` with the host's `libc.so.6`! Alternatively, run `gpucc-ng --daemon --daemon-sock /tmp/gpucc-ng.sock` on the host and mount `--option extra-sandbox-paths /tmp/gpucc-ng.sock` with `GPUCC_SOCKET=/tmp/gpucc-ng.sock`.)*

---

## 3. Ledger Discipline
Whenever a track merges onto `wip/next-gen-algebraic-nix`, update [`docs/work_ledger.md`](docs/work_ledger.md) (work-item status, LOC delta, conformance/graduation scoreboards) in the merge or follow-up commit and push immediately to `origin/wip/next-gen-algebraic-nix`.
