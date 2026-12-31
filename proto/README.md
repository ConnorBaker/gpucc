# `proto/`: next-gen `gpucc` workspace (developer guide)

A Cargo workspace of **nine Rust 2024 crates** (`MIT OR Apache-2.0`) with **zero external crate
dependencies** ([`Cargo.lock`](./Cargo.lock) lists only the nine workspace members; `114,985` lines
of `src/*.rs`, `49,060` lines of `tests/*.rs` = `164,045` total Rust lines, and `406` `#[test]`
cases). For what works today and what remains on the Nixpkgs graduation ladder, read
[`docs/roadmap_and_status.md`](../docs/roadmap_and_status.md). For Nix packaging and `gpuccNgStdenv`,
see [`nix/README.md`](../nix/README.md).

> [!NOTE]
> `gpucc-clang-bridge` was removed on 2026-12-31 (`7f2f4d7`, last present at `b45eaff`) so that all
> C, C++, and single-source CUDA compilation goes 100% through our clean-room native Rust pipeline
> with zero Clang or LLVM dependency.

## Layout

| Crate | Kind | What it is |
|---|---|---|
| [`gpucc-driver`](./gpucc-driver) | library | Command-line parsing (`gcc`/`clang`/`nvcc`), C89..GNU23 & C++98..GNU++26 `-std=` matrix, CMake-compatible `nvcc` persona, `@response` files, `.d` depfile writer, `.nv_fatbin` packager, 128-bit content-hashed VFS, Unix-socket micro-batch coalescer. |
| [`gpucc-preproc`](./gpucc-preproc) | library | Parallel algebraic C/C++/CUDA preprocessor: `CondMaskMonoid` `#if` scan, `#if` expression evaluator, GNU/C++20 macro expander, 5-tier `#include` / `#include_next` resolver, content-hashed `HeaderCache`, target/CUDA 13.5 predefs, and 11 clean-room builtin resource headers (`<stddef.h>`..`<arm_neon.h>`, `<immintrin.h>`). |
| [`gpucc-ir`](./gpucc-ir) | library + `gpucc-ir` | 5-pass algebraic IR; native C99/C11 + `MirType::V128` NEON/SSE4.1 SIMD, 15-module clean-room C++17/20 (`src/cxx/*`, `constexpr_eval`, `itanium_mangle`), and unified single-source C++17+CUDA (`.cu` `cudart` launch ABI) front ends; MIR SSA; AArch64, x86-64 (`-fPIC` & non-PIC), and PTX 8.x back ends. |
| [`gpucc-as`](./gpucc-as) | library + `gpucc-as` | `#![forbid(unsafe_code)]` GNU `as`-compatible AArch64 (+ NEON) & AT&T x86-64 (+ SSE..AVX2/FMA3 VEX) ELF64 assembler, `.cfi_*` -> `.eh_frame` emitter, and inline-asm template expander, differentially verified across 2,785 forms against GNU `as`. |
| [`gpucc-ehframe`](./gpucc-ehframe) | library | `#![forbid(unsafe_code)]` PIC-safe DWARF `zR`/`zPLR` `.eh_frame` CIE/FDE emitter, `.eh_frame_hdr` (`PT_GNU_EH_FRAME`) builder, and Itanium `.gcc_except_table` LSDA encoder. |
| [`gpucc-ld`](./gpucc-ld) | library + `gpucc-ld` | Parallel ELF64 linker for AArch64 and x86-64 (`mmap` + `SealedMemfd`): static, dynamic, PIE, and `-shared` outputs, FDE-aware `--gc-sections`, `--icf=safe\|all`, `--eh-frame-hdr`, veneers, TLS (`LE`/`IE`/`TLSDESC`/`TLSGD`/`gnu2`), `--version-script`, `.symver` + `.gnu.version_r`, `--whole-archive`, `--exclude-libs`, `-Bsymbolic`, `--build-id`. |
| [`gpucc-vk`](./gpucc-vk) | library + `gpucc-vk` | Strict Vulkan 1.4 `dlopen` bindings, binary SPIR-V 1.6 emitter for 12 monoid scan kernels, zero-copy `UnifiedBuffer<T>` BDA engine, and multi-TU `AdaptiveWaveEngine`. |
| [`gpucc-hal`](./gpucc-hal) | library | Hybrid CPU / Vulkan 1.4 `gpucc_ir::algebra::ComputeBackend` adapter with per-monoid grain routing and bit-exact CPU/GPU verification. |
| [`gpucc-ng`](./gpucc-ng) | library + `gpucc-ng` | End-to-end zero-`.o` multi-target C/C++/CUDA/Asm compiler & linker driver (`cc`/`gcc`/`c++`/`g++`/`nvcc` personas) running `gpucc-preproc` -> GNU normalizer -> `gpucc-ir` / `gpucc-as` -> `SealedMemfd` -> `gpucc-ld` in-process and backing `gpuccNgStdenv`. |

## Dependency graph

```text
gpucc-driver        (no dependencies)
gpucc-ehframe       (no dependencies)
gpucc-ir            (no runtime dependencies; dev: gpucc-driver, gpucc-preproc)
gpucc-vk            (no dependencies)

gpucc-as            -> gpucc-ehframe
gpucc-ld            -> gpucc-ehframe
gpucc-preproc       -> gpucc-driver
gpucc-hal           -> gpucc-ir, gpucc-vk
gpucc-ng            -> gpucc-driver, gpucc-preproc, gpucc-ir, gpucc-as, gpucc-ld, gpucc-vk
```

`#![forbid(unsafe_code)]` is enforced in `gpucc-driver`, `gpucc-preproc`, `gpucc-as`, `gpucc-ehframe`,
`gpucc-hal`, and `gpucc-ng`. `unsafe` is confined to `mmap_io.rs` in `gpucc-ld` (`mmap` + kernel
`F_GET_SEALS`-verified `SealedMemfd`) and to the `dlopen` Vulkan 1.4 FFI in `gpucc-vk`.

## Build & Nix checks

```bash
# Pure Nix sandbox build + full 9-crate test suite (uses Mesa lavapipe Vulkan 1.4, zero Clang/LLVM):
nix build -L .#gpucc-proto

# Pure Nix sandbox end-to-end gpuccNgStdenv graduation suite (C11 DSOs, .S asm, CMake probes, C++17, CUDA fatbin):
nix build -L .#gpucc-graduation-suite

# Or inside the flake dev shell:
nix develop
cd proto
RUSTFLAGS="-D warnings" cargo build --workspace --release
```

Binaries built by `gpucc-proto`: `gpucc-ng`, `gpucc-ir`, `gpucc-as`, `gpucc-ld`, `gpucc-vk`.

Quick smoke runs:

```bash
target/release/gpucc-vk probe                                 # list Vulkan 1.4 devices
target/release/gpucc-ng --freestanding a.c -o a.out           # zero-.o SealedMemfd compile + link
target/release/gpucc-as -march=aarch64 foo.s -o foo.o         # assemble AArch64 or x86-64 .s -> .o
target/release/gpucc-ir compile kernel.cu --target=ptx -o kernel.ptx
```

## Test

```bash
# Full workspace suite (fail on any compiler warning):
RUSTFLAGS="-D warnings" cargo test --workspace --no-fail-fast

# Pure-sandbox minimal-PATH simulation:
GPUCC_PURE_SANDBOX=1 PATH="$(dirname "$(command -v cargo)"):$(dirname "$(command -v rustc)")" \
  cargo test --workspace --no-fail-fast

# Optional real CMake nvcc-persona identification tests:
cargo test -p gpucc-driver --test standards_and_nvcc_cmake -- --ignored
```

### Environment variables read by tests & binaries

| Variable | Read by | Effect |
|---|---|---|
| `GPUCC_PURE_SANDBOX` | workspace tests, `gpucc-hal` | Disables mandatory hardware GPU expectations and skips external nix/host probes so tests run cleanly inside hermetic sandboxes with Mesa `lavapipe`. |
| `GPUCC_DRIVER_PERSONA` | `gpucc-ng` | Explicit driver persona override (`gcc`, `g++`, `nvcc`) when invoked via wrapper scripts. |
| `GPUCC_SYSTEM_INCLUDES`, `GPUCC_CXX_SYSTEM_INCLUDES` | `gpucc-ng` | Colon-separated hermetic C and C++ system include directories injected by `nix/gpucc-ng-cc.nix`. |
| `GPUCC_CRT_DIR`, `GPUCC_LIB_DIRS`, `GPUCC_DYNAMIC_LINKER` | `gpucc-ng` | Hermetic glibc/libgcc CRT directories, library search paths, and ELF `PT_INTERP` path injected by `nix/gpucc-ng-cc.nix`. |
| `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`, `VK_ADD_DRIVER_FILES` | Vulkan loader, `gpucc-vk`, `gpucc-hal` | Standard Vulkan ICD selection overrides. |
| `VK_LAYER_PATH` | Vulkan loader, `gpucc-vk`, `gpucc-hal` | Path to `VK_LAYER_KHRONOS_validation` explicit layer JSONs. |
| `VULKAN_LIB` | `gpucc-vk` | Override path to `libvulkan.so.1` for `dlopen`. |
| `PTXAS`, `NVLINK` | `gpucc-ng`, `gpucc-ir` tests | Explicit path to CUDA `ptxas` / `nvlink` for SASS cubin assembly and `-fgpu-rdc` device linking. |
| `GPUCC_X86_64_CC`, `GPUCC_X86_64_LD`, `GPUCC_QEMU_X86_64` | `gpucc-ir`, `gpucc-ld` x86-64 tests | Cross x86-64 compiler/linker and `qemu-x86_64` user-mode emulator when running on `aarch64-linux`. |

## Conventions

- Zero external crates: workspace dependencies must only reference sibling `proto/*` crates.
- Uniform `edition = "2024"` and `license = "MIT OR Apache-2.0"` across every crate.
- Keep `std::mem::size_of::<gpucc_ir::mir::MirInst>() == 16`.
- Every defect uncovered during adversarial review gets a permanent regression test in `tests/`.
- Every test invoking external host binaries or FHS dynamic loaders (`/lib/ld-linux-*.so.*`) must
  skip cleanly with a `[SKIP]` message when those tools/paths are absent in pure sandboxes.
