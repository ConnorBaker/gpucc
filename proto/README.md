# `proto/`: Next-Gen `gpucc` Workspace (Developer Guide)

A 13-crate Rust `edition = "2024"` workspace (`MIT OR Apache-2.0`, zero Clang/LLVM dependency) implementing our algebraic GPU-first C / C++ / CUDA compiler, assembler, and parallel ELF64 linker over **Vulkan 1.4 (`VK_API_VERSION_1_4`) SPIR-V 1.6** compute shaders.

- **Enshrined North-Star End State & Non-Negotiable Invariants**: [`../AGENTS.md`](../AGENTS.md) and [`../docs/work_ledger.md`](../docs/work_ledger.md)
- **Roadmap & Nixpkgs Graduation Status**: [`../docs/roadmap_and_status.md`](../docs/roadmap_and_status.md)
- **Nix Packaging, `gpuccNgStdenv`, & In-Sandbox GPU Execution**: [`../nix/README.md`](../nix/README.md)

---

## Crate Layout (`13` Workspace Crates)

| Crate | Kind | Role in the `$M + N$` Flat-Columnar Pipeline |
|---|---|---|
| [`gpucc-algebra`](./gpucc-algebra) | library | Zero-OS-dep `#[repr(C)]` algebraic monoids (`LexEndo16`, `BicyclicDyck`, `AffineAlign`, `PolyHashEndo64`, `CondMaskMonoid`, `MinAnsvKey`), closed-semiring CFG dataflow (`KnownBitsEndo64`), and deterministic `rayon` CPU fallback backend. |
| [`gpucc-vk`](./gpucc-vk) | library + `gpucc-vk` | Strict Vulkan 1.4 (`VK_API_VERSION_1_4`, `maintenance5` inline shader modules, `vkCmdPipelineBarrier2`) `PhysicalStorageBuffer64` BDA engine, pure-Rust binary SPIR-V 1.6 compute shader emitter, zero-copy `UnifiedBuffer<T>` (`ZeroCopyUma`) + discrete PCIe VRAM staging (`StagedDeviceLocal`), and multi-TU `AdaptiveWaveEngine`. |
| [`gpucc-hal`](./gpucc-hal) | library | Hardware abstraction dispatching chained algebraic GPU passes across Vulkan 1.4 GPUs (both discrete PCIe and coherent unified memory) with bit-exact deterministic CPU fallback. |
| [`gpucc-driver`](./gpucc-driver) | library | CLI parsing (`gcc`/`clang`/`nvcc`), `C89..GNU23` & `C++98..GNU++26` `-std=` matrix, `@response` files, `.d` depfile writer, `.nv_fatbin` packager, 128-bit VFS, Unix-socket micro-batch coalescer protocol. |
| [`gpucc-preproc`](./gpucc-preproc) | library | Algebraic C/C++/CUDA preprocessor: `CondMaskMonoid` `#if` scan, `#if` evaluator, GNU/C++20 macro engine, 5-tier `#include` / `#include_next` resolver, `HeaderCache`, target/CUDA 13.5 predefs, and clean-room builtin headers (`<stddef.h>`..`<complex.h>`, `<arm_neon.h>`, `<immintrin.h>`). |
| [`gpucc-cir`](./gpucc-cir) | library | **IR #1 (24-byte `CirNode`)**: Unboxed flat-arena typed tree IR for `CirConstEval`, LIFO RAII/`goto`/EH cleanup scopes, bitfields, `transparent_union`, `CIR -> CIR` CUDA host/device outlining, and `TargetAbi` dissolution (`NanopassPipeline`). |
| [`gpucc-fe`](./gpucc-fe) | library | Unified `LangOpts`-parameterized C (`C89..GNU23`), C++ (`C++11..GNU++23`), and single-source CUDA (`.cu`) frontend (collapsing legacy `HirModule` / CPU `Box<CxxExpr>` onto GPU-driven flat-array `CIR` lowering; see Track `W-06` in [`docs/work_ledger.md`](../docs/work_ledger.md)). |
| [`gpucc-ir`](./gpucc-ir) | library | **IR #2 (16-byte `#[repr(C)]` `MirInst`)**: Flat basic-block CFG (`size_of::<MirInst>() == 16`), `lower_cir` (`CIR -> MIR`), `KnownBits` semiring simplification, and backward-bitset DCE. |
| [`gpucc-codegen`](./gpucc-codegen) | library | Backward-bitset liveness/instruction fusion, linear-scan register allocation, and 4-target emitters (`aarch64`, `x86_64`, `NVPTX` through Blackwell `sm_121`, and `SPIR-V 1.6`). |
| [`gpucc-as`](./gpucc-as) | library + `gpucc-as` | `#![forbid(unsafe_code)]` GNU `as`-compatible AArch64 (+ NEON) & AT&T x86-64 (+ SSE..AVX2/FMA3 VEX) ELF64 assembler, `.cfi_*` $\to$ `.eh_frame` synthesizer, and inline-asm template expander. |
| [`gpucc-ehframe`](./gpucc-ehframe) | library | `#![forbid(unsafe_code)]` PIC-safe DWARF `zR`/`zPLR` `.eh_frame` CIE/FDE emitter, `.eh_frame_hdr` (`PT_GNU_EH_FRAME`) builder, and Itanium `.gcc_except_table` LSDA encoder. |
| [`gpucc-ld`](./gpucc-ld) | library + `gpucc-ld` | Parallel ELF64 linker for AArch64 and x86-64 (`mmap` + `SealedMemfd`): static, dynamic, `-pie`, `-shared`, FDE-aware `--gc-sections`, `--icf=safe\|all`, `--eh-frame-hdr`, veneers, TLS (`LE`/`IE`/`TLSDESC`/`TLSGD`/`gnu2`), `--version-script`, `.symver`, `--build-id`. |
| [`gpucc-ng`](./gpucc-ng) | library + `gpucc-ng` | End-to-end zero-`.o` multi-target compiler/assembler/linker driver (`cc`/`gcc`/`c++`/`g++`/`nvcc` personas) and resident `GPUCC_SOCKET` micro-batch coalescing daemon backing `gpuccNgStdenv`. |

---

## Build, Validation & Nix-Sandbox-With-GPU Gates

```bash
# Gate A: Live hardware GPU (Vulkan 1.4 + spirv-val + Khronos validation layers + CUDA 13.5 + qemu-x86_64)
nix develop --offline --no-write-lock-file -c env \
  RUSTFLAGS="-D warnings" \
  cargo test --offline --locked --manifest-path proto/Cargo.toml --workspace

# Gate B: Deterministic GPU-less pure-sandbox fallback parity
nix develop --offline --no-write-lock-file -c env \
  GPUCC_PURE_SANDBOX=1 \
  RUSTFLAGS="-D warnings" \
  cargo test --offline --locked --manifest-path proto/Cargo.toml --workspace

# Gates C & D: Pure Nix sandbox workspace & gpuccNgStdenv graduation suite (serialize nix builds!)
nix build --no-update-lock-file -L .#gpucc-proto && \
nix build --no-update-lock-file -L .#gpucc-graduation-suite

# Gate E: Live hardware Vulkan 1.4 GPU + gpuccNgStdenv daemon execution INSIDE the Nix sandbox
nix build --no-update-lock-file -L \
  --option extra-sandbox-paths "/dev/nvidiactl /dev/nvidia0 /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia-modeset /dev/nvidia-caps /sys/module/nvidia /usr/share/glvnd /usr/lib/aarch64-linux-gnu" \
  .#gpucc-ng-gpu-test-pkg
```

Binaries built by `gpucc-proto`: `gpucc-ng`, `gpucc-as`, `gpucc-ld`, `gpucc-vk`.

---

## Environment Variables

| Variable | Read by | Effect |
|---|---|---|
| `GPUCC_SOCKET` | `gpucc-ng` | Routes `cc`/`c++`/`nvcc` invocations over `AF_UNIX` to a resident `gpucc-ng --daemon` micro-batch wave coalescer. |
| `GPUCC_VK_TRANSPORT` | `gpucc-vk`, `gpucc-hal` | Selects Vulkan 1.4 memory transport (`auto`, `uma`, or `staged` to force discrete PCIe `DEVICE_LOCAL` + `vkCmdCopyBuffer2` staging even on UMA hardware). |
| `GPUCC_PURE_SANDBOX` / `GPUCC_FORCE_CPU` | `gpucc-hal`, tests | Forces deterministic CPU fallback / skips host-only binary probes inside GPU-less sandboxes. |
| `GPUCC_TIME_REPORT` | `gpucc-ng` | Emits per-phase wall-clock timing breakdown (`-ftime-report`). |
| `GPUCC_DRIVER_PERSONA` | `gpucc-ng` | Explicit driver persona override (`gcc`, `g++`, `nvcc`). |
| `GPUCC_SYSTEM_INCLUDES`, `GPUCC_CXX_SYSTEM_INCLUDES` | `gpucc-ng` | Colon-separated hermetic C and C++ system include directories injected by `nix/gpucc-ng-cc.nix`. |
| `GPUCC_CRT_DIR`, `GPUCC_LIB_DIRS`, `GPUCC_DYNAMIC_LINKER` | `gpucc-ng` | Hermetic glibc/libgcc CRT directories, library search paths, and ELF `PT_INTERP` path injected by `nix/gpucc-ng-cc.nix`. |
| `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_LAYER_PATH`, `VULKAN_LIB` | Vulkan loader, `gpucc-vk` | Vulkan ICD selection, Khronos validation layer path, and `libvulkan.so.1` path override. |
| `PTXAS`, `NVLINK` | `gpucc-ng`, tests | Explicit path to CUDA `ptxas` / `nvlink` for SASS cubin assembly and `-fgpu-rdc` device linking. |
| `GPUCC_X86_64_CC`, `GPUCC_X86_64_LD`, `GPUCC_QEMU_X86_64` | `gpucc-codegen`, `gpucc-ld` tests | Cross `x86_64` compiler/linker and `qemu-x86_64` user-mode emulator when running on `aarch64-linux`. |

## Workspace Rules

- **Never run `cargo generate-lockfile` or unlocked network fetches** (`proto/Cargo.lock` is consumed offline by Nix). Always use `--offline --locked`.
- Uniform `edition = "2024"` and `license = "MIT OR Apache-2.0"` across every crate, `0` warnings under `RUSTFLAGS="-D warnings"`.
- Keep `size_of::<gpucc_cir::CirNode>() == 24` and `size_of::<gpucc_ir::mir::MirInst>() == 16`.
- Every SPIR-V 1.6 kernel must pass `spirv-val --target-env vulkan1.4` and Khronos `VK_LAYER_KHRONOS_validation` with `0` warnings/errors in both `ZeroCopyUma` and `StagedDeviceLocal` modes.
