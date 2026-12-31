# Next-Gen `gpucc` Architecture Status, Crate Matrix & Nixpkgs Graduation Roadmap

This document tracks the live implementation status, architectural decisions, locked scope, and Nixpkgs `stdenv` graduation roadmap on the `wip/next-gen-algebraic-nix` branch.

Related specifications:
- [RFC-0001: Next-Generation `gpucc` Architecture (`gpucc` v2)](./next_gen_architecture_rfc.md) — Formal algebraic monoids, columnar multi-level IR ("Flat-MLIR"), single-source CUDA ABI, and parallel ELF64 linker design.
- [Empirical PyTorch & Nixpkgs Requirements](./pytorch_nixpkgs_requirements.md) — Source- and binary-verified C++20, CUDA, CMake compiler-ID, and dynamic-linker invariants for `python3Packages.torch`.
- [Nix Flake, `gpucc-cc` Driver & `gpuccStdenv` Guide](../nix/README.md) — Building and running both `gpucc` v1 and the 100% libre FOSS `proto/` toolchain in Nix sandboxes (with or without GPU passthrough).

---

## 1. Locked Architectural Decisions & Scope

1. **Four Target ISAs (Locked)**:
   - Host: **`aarch64`** (Linux AAPCS64) and **`x86_64`** (SysV AMD64 / `-mcmodel=kernel`).
   - Device / Accelerator: **`NVPTX`** (`PTX 8.x` + `ptxas`-assembled multi-SM SASS `.nv_fatbin` through `sm_121` Blackwell GB10) and **`SPIR-V 1.6`** (Vulkan 1.4 Compute).
   - *Explicitly deferred*: `riscv64`, `amdgcn`, Mach-O, COFF/PE, WebAssembly.
2. **Compiler & Linker Throughput Over Classic `-O2`/`-O3` Peephole Research**:
   - Primary engineering priority is **compile/link wall-clock throughput** and **C / C++17–20 / CUDA language & ABI coverage**, leveraging unified CPU/GPU memory, zero-copy `mmap`, kernel-verified `SealedMemfd` zero-`.o` fusion, cross-TU content-hashed header caching, and cross-TU template deduplication.
3. **Strict Vulkan 1.4 Minimum (`VK_API_VERSION_1_4`) & Zero External Crate Dependencies**:
   - All next-gen crates in [`proto/`](../proto/Cargo.toml) use **Rust `edition = "2024"`**, **`MIT OR Apache-2.0`** clean-room licensing, and **zero external crate dependencies** (`Cargo.lock` contains only workspace members; builds 100% offline in Nix with `config.allowUnfree = false`).
   - `gpucc-vk` enforces **Vulkan 1.4 (`VK_API_VERSION_1_4`) as the strict minimum** (eliminating all Vulkan 1.2/1.3 fallback paths):
     - Uses Vulkan 1.4 core **`maintenance5` inline `VkShaderModuleCreateInfo`** chained directly into `VkPipelineShaderStageCreateInfo.pNext` (`module = VK_NULL_HANDLE`), removing `vkCreateShaderModule` / `vkDestroyShaderModule` lifecycle boilerplate completely.
     - Uses Vulkan 1.4 core **`synchronization2` (`vkCmdPipelineBarrier2`)** across all Host $\leftrightarrow$ Compute and Compute $\leftrightarrow$ Compute stage transitions.
     - Emits direct binary **SPIR-V 1.6** (`PhysicalStorageBuffer64` + `PushConstant`, zero descriptor sets) verified with `spirv-val --target-env vulkan1.4` and Khronos `VK_LAYER_KHRONOS_validation` across both **NVIDIA GB10 Blackwell (`Vulkan 1.4.351`, `subgroupSize = 32`)** and **Mesa `lavapipe` (`Vulkan 1.4.363`, `subgroupSize = 4`)**.
4. **Zero-Copy `UnifiedBuffer<T>` & Kernel-Verified `SealedMemfd` Zero-`.o` Fusion**:
   - **Unified Memory (`UnifiedBuffer<T>`)**: On coherent unified-memory hardware (such as the NVIDIA DGX Spark Grace ARM64 + GB10 Blackwell `91.27 GiB` `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` heap, AMD APUs, Apple Silicon, and `lavapipe`), `UnifiedBuffer<T>` exposes safe `&[T]` / `&mut [T]` slices backed directly by the GPU's 64-bit `VkDeviceAddress` (`0.289 ms` = `116.20 GB/s` on $10^6$ `AffineAlign` elements, `14.70x` faster than staged buffers).
   - **Safe Zero-Copy Linker Ingestion (`MappedBytes` & `SealedMemfd`)**: `gpucc-ng` compiles source TUs and `.nv_fatbin` device objects directly into Linux anonymous `memfd_create(MFD_ALLOW_SEALING)` descriptors sealed with `F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE`. `gpucc-ld` verifies those kernel seals via `fcntl(F_GET_SEALS)` prior to `mmap(PROT_READ, MAP_PRIVATE)`, guaranteeing kernel-enforced immutability (`EPERM` on any write/truncate) with zero intermediate `.o` disk writes.
5. **Dual C++17 / C++20 Frontend Strategy**:
   - **Track A — Clean-Room Native Algebraic C++17/20 Frontend (`gpucc-preproc` + `gpucc-ir`)**: Native associative lexing, Dyck delimiter scans, ANSV expression parsing, Euler-tour deterministic RAII destructors, `constexpr` / `if constexpr` evaluation, class/function templates with partial specialization & variadic fold expressions, and Itanium C++ ABI (`_Z...`) mangling—targeting `CUTLASS`/CuTe and `NCCL` without external compiler invocations.
   - **Track B — Zero-Dep Parallel Clang-AST Bridge (`gpucc-clang-bridge`)**: Parallel invocation of unwrapped `clang++ -Xclang -ast-dump=json -fsyntax-only` parsed via a zero-dependency arena JSON scanner directly into `gpucc-ir`'s `MirModule` with cross-TU `STB_WEAK` template deduplication—reusing Clang's full C++20/CUDA `Sema` while bypassing LLVM's heavy middle-end and backend for complex C++20 targets like `PyTorch`.

---

## 2. Next-Gen Workspace (`proto/`) & Nix Packaging (`nix/`) Status Matrix

| Module / Path | Role | Current Verified Baseline | Active Wave-2 Expansion |
|---|---|---|---|
| [`proto/gpucc-vk`](../proto/gpucc-vk) | Vulkan 1.4 SPIR-V 1.6 BDA compute HAL & zero-copy `UnifiedBuffer<T>` | **Complete & Red-Teamed** (`LexEndo16`, `AffineAlign`, `BicyclicDyck`, $O(1)$-substring `PolyHashEndo64`; `12` SPIR-V 1.6 kernels; strict Vulkan 1.4 `maintenance5` + `sync2`) | Round-2 Vulkan 1.4 FFI & SyncVal sign-off |
| [`proto/gpucc-preproc`](../proto/Cargo.toml) | Parallel algebraic C/C++/CUDA preprocessor & content-hashed `HeaderCache` | Pass-1 `DfaEndo` directive lexing in `gpucc-ir` | **In progress**: `CondMaskMonoid` `#if...#endif` scan, C11/C++20/GNU macro engine (blue-paint, `__VA_OPT__`, `, ##__VA_ARGS__`), `#include_next`, 128-bit `HeaderCache` |
| [`proto/gpucc-ir`](../proto/gpucc-ir) | 5-pass algebraic Flat-MLIR compiler + `EM_AARCH64`, `EM_X86_64`, `PTX 8.0` codegen | **Verified & Red-Teamed** (`5,865 TUs/s` across 128 TUs; function templates, `struct` `AffineAlign`, Host/Device split) | **In progress (3 parallel branches)**:<br>1. C99/`F64`/variadics/function-ptrs/builtins/`-fPIC`<br>2. Clean-room C++17/20, CuTe `constexpr`/partial-spec, RAII & Itanium `_Z` mangling<br>3. CUDA `kernel<<<>>>` `cudart` ABI, `.init_array` registration, `__shared__`/shuffles/atomics/inline PTX & `-fgpu-rdc` `nvlink` |
| [`proto/gpucc-clang-bridge`](../proto/Cargo.toml) | Zero-dep parallel unwrapped Clang C++20/CUDA JSON-AST $\to$ `gpucc-ir` MIR bridge | Architectural spec complete | **In progress**: Streaming `JsonArena`, parallel C++20/CUDA AST $\to$ `MirModule` lowering, cross-TU `STB_WEAK` template dedup |
| [`proto/gpucc-ld`](../proto/gpucc-ld) | Parallel algebraic ELF64 linker (`EM_AARCH64` & `EM_X86_64`) | **Verified & Red-Teamed** (static `ET_EXEC`, `.a` archives, zero-copy `MappedBytes` & `SealedMemfd`, `--gc-sections` `SHF_GNU_RETAIN`, `--icf=safe\|all`, `SHF_STRINGS`) | **In progress**: Dynamic `ET_DYN` (`.so` / `-pie`), GNU `libc.so` `GROUP(...)` scripts, `PT_INTERP`/`PT_DYNAMIC`, `.gnu.hash`, `.plt`/`.got.plt`, ELF TLS (`PT_TLS`), post-`.bss` `.nv_fatbin`, AArch64 `>128 MiB` `BL` veneers |
| [`proto/gpucc-driver`](../proto/gpucc-driver) | Unified CLI, `@response`, `.d` `mkdeps`, 128-bit VFS, 3 ms `Coalescer`, `.nv_fatbin` packager | **Complete & Round-2 Red-Team `VERIFIED`** (`cuobjdump -elf -ptx` & GNU `ld --gc-sections` `ELFOSABI_GNU` clean) | `-fgpu-rdc` `nvlink` orchestration hookup |
| [`proto/gpucc-ng`](../proto/gpucc-ng) | Unified zero-`.o` multi-target C/C++/CUDA compiler & linker driver | **Verified in Pure Nix Sandbox & on GB10** (`#gpucc-proto`, `#gpucc-ng`) | Wiring `gpucc-preproc`, `gpucc-clang-bridge`, dynamic linking, and `cudart` launch pipeline |
| [`flake.nix`](../flake.nix) & [`nix/`](../nix) | Nix packages, `gpucc-cc`, `gpuccStdenv`, sandbox GPU & FOSS Vulkan wrappers | **Verified** (`#gpucc`, `#gpucc-gpu-test-pkg` on GB10 in Nix sandbox, `#gpucc-proto` with `allowUnfree = false`) | **In progress**: `gpuccNgStdenv` & automated C / CuTe-CUTLASS / CUDA graduation derivations |

---

## 3. Five-Rung Nixpkgs `stdenv` Graduation Roadmap

| Rung | Target Derivations | Key Compiler & Linker Capabilities Exercised | Status |
|---|---|---|---|
| **Rung 1: Pure C Systems** | `#gpucc-test-pkg`, `#gpucc-gpu-test-pkg` $\to$ `pkgs.ucx` (`--disable-perftest`), `pkgs.ucc` (`enableCuda = false`) | C99/C11 preprocessor (`#include_next`), `F64`, `typedef`/`enum`/`union`/arrays/`switch`/variadics, `-fPIC`, dynamic `.so` + `libc.so` `GROUP(...)` linking, `-MMD -MF` `.d` depfiles | Torture derivations **passing in Nix sandbox**; dynamic `.so` + full C99/preprocessor in Wave 2 |
| **Rung 2: C Host + Single-Source `.cu`** | `pkgs.ucc` (`enableCuda = true`: 232 `.c` + 9 `.cu`) | Single-source `.cu` Host/Device split, `kernel<<<>>>` `cudart` launch stubs, `.init_array` `__cudaRegisterFatBinary`, `.nv_fatbin` + `.nvFatBinSegment`, `__shared__`/atomics/warp shuffles | `.nv_fatbin` packaging **verified**; live `libcudart.so` `<<<>>>` execution in Wave 2 |
| **Rung 3a: Standalone C++17 + CUDA Templates (`CUTLASS` / CuTe)** | `cudaPackages.cutlass` (`v4.9.0`, `CUTLASS_UNITY_BUILD_ENABLED=OFF`: CuTe `Layout` unit tests & `00_basic_gemm`) | Minimal host dependency graph (`cuda_cudart` + CCCL/C++17), heavy `constexpr` integer-tuple recursion, partial class template specialization, variadic fold expressions, inline PTX, and massive cross-TU `MonomorphKey` template deduplication across non-unity `.cu` TUs | Active target for **both** Clean-Room C++17 (`track/cxx17-cleanroom`) and Clang-AST Bridge (`track/clang-bridge-nix`) |
| **Rung 3b: C++17 + Multi-TU CUDA RDC** | `cudaPackages.nccl` (`libnccl.so.2`: 231 `.cc`/`.cpp` + templated collective `.cu` kernels with `-rdc=true`) | Itanium C++ ABI (`libstdc++` interop), `-fgpu-rdc` (`__nv_relfatbin` + 32B-aligned `__nv_module_id` + `nvlink`), `-shared` `DT_SONAME` `.so` output | RDC fatbin packaging **verified**; `nvlink` + dynamic `.so` linking in Wave 2 |
| **Rung 4: Full C++20 + `pybind11` + Multi-GB DSOs** | `python3Packages.torch` (`libc10.so`, `libtorch_cpu.so`, `libtorch_cuda.so`, `libtorch_python.so`) | Full C++20 + `libstdc++` type-trait intrinsics (`gpucc-clang-bridge` fast-path -> native frontend convergence), `CMAKE_CUDA_COMPILER_ID="NVIDIA"` driver contract, DWARF `.eh_frame` exception unwinding, post-`.bss` `.nv_fatbin` layout, AArch64 `>128 MiB` `BL` veneers, `PT_GNU_STACK = PF_R \| PF_W` | Binary-verified spec in [`pytorch_nixpkgs_requirements.md`](./pytorch_nixpkgs_requirements.md); veneers & post-`.bss` fatbin in Wave 2 |

---

## 4. Deferred Longer-Range Research Directions

Per current project priorities, the following tracks are documented for future phases once C++/CUDA graduation targets (`UCC` $\to$ `CUTLASS` $\to$ `NCCL` $\to$ `PyTorch`) are complete:
- **GPU E-Graphs / Relational Equality Saturation (`gdlog`-style)** for high-tier `-O2`/`-O3` device-side IR optimization.
- **Fine-Grained Per-TU Nix Build Graph Scheduling (`nix-tujob` integration)** pairing content-hashed TU derivations directly with `gpucc-ng`'s zero-`.o` `SealedMemfd` linker.
- **Full DWARF v5 Debug Info (`-g`)** parallel emission.
- **Additional Target Backends** (`riscv64`, `amdgcn`, WebAssembly, Mach-O).
