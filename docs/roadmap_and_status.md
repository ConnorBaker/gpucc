# Next-Gen `gpucc` (`proto/`): Status, Known Gaps, and Nixpkgs Graduation Roadmap

This document describes what is implemented in the `proto/` workspace and `nix/` packaging, what is
not yet wired or implemented, and what passes in the pure Nix sandbox and on our `aarch64-linux`
NVIDIA GB10 (DGX Spark) host.

- **Snapshot**: `wip/next-gen-algebraic-nix` (2026-12-31, post-`c25eb00` merge on `aarch64-linux`
  Grace + NVIDIA GB10 `sm_121`).
- **Key architectural decision (2026-12-31)**: `gpucc-clang-bridge` (last present at `b45eaff`) and
  its Clang-backed Nix wrappers were **dropped completely** (`7f2f4d7`). All C, C++, and
  single-source CUDA (`.cu`) compilation now runs 100% through our clean-room native Rust 2024
  pipeline (`gpucc-driver`, `gpucc-preproc`, `gpucc-ir`, `gpucc-as`, `gpucc-ehframe`, `gpucc-ld`,
  `gpucc-vk`, `gpucc-hal`, and `gpucc-ng`) with **zero LLVM/Clang dependency** and **zero external
  Cargo crate dependencies**.
- **Pure Nix sandbox check status**: Both `nix build .#gpucc-proto` and
  `nix build .#gpucc-graduation-suite` **pass `checkPhase` (`doCheck = true`)** in the pure Nix
  sandbox with `allowUnfree = false` (exercising Mesa `lavapipe` Vulkan 1.4, `spirv-val`, live
  `libgcc_s.so.1` C++ exception unwinding across `gpucc-as` `.cfi_*` and `gpucc-ld --eh-frame-hdr`,
  128-bit NEON/SSE4.1 SIMD, clean-room C++17/20 + single-source CUDA `.nv_fatbin`, and hosted
  dynamic `glibc` / `libstdc++` linking through 100% native `gpuccNgStdenv`).

Related documents:

- [`proto/README.md`](../proto/README.md): developer guide (layout, dependency graph, build, test, environment variables).
- [`nix/README.md`](../nix/README.md): flake outputs and how to run the checks.
- [RFC-0001](./next_gen_architecture_rfc.md): the design, opening with a table of where the current implementation diverges from it.
- [PyTorch and Nixpkgs requirements](./pytorch_nixpkgs_requirements.md): the requirement inventory the graduation ladder is measured against.

---

## 1. Locked scope

1. **Four target ISAs**: `aarch64` (AAPCS64) and `x86_64` (SysV AMD64) for host code, `NVPTX` (PTX
   8.x text, optionally assembled to SASS cubins via `ptxas`) and `SPIR-V 1.6` for device code.
   Deferred: `riscv64`, `amdgcn`, Mach-O, COFF/PE, WebAssembly.
   - State today: the `aarch64`, `x86_64`, and `NVPTX` code generators and the `aarch64`/`x86_64`
     assembler (`gpucc-as`) and ELF64 linker (`gpucc-ld`) are implemented and wired into `gpucc-ng`.
     SPIR-V 1.6 is emitted for the Vulkan 1.4 algebraic compute engine in `gpucc-vk`.
2. **Vulkan 1.4 minimum**: `gpucc-vk` refuses loaders and devices below `VK_API_VERSION_1_4` and
   has no 1.2/1.3 fallback paths (`proto/gpucc-vk/src/device.rs`, `ffi.rs`), using core 1.4 inline
   shader modules, `PhysicalStorageBuffer64` + `PushConstant`, `vkCmdPipelineBarrier2`, and
   zero-copy `UnifiedBuffer<T>` on unified CPU/GPU memory.
3. **Zero external crates**: `proto/Cargo.lock` lists the nine workspace packages and nothing else.
4. **Rust edition 2024 & `MIT OR Apache-2.0`**: uniform across all nine `Cargo.toml` files.
5. **Priority**: compiler/linker throughput, zero-copy unified-memory fusion, and C/C++/CUDA
   language and ABI coverage come before heavy `-O2`/`-O3` middle-end optimization passes.

---

## 2. What runs end to end today

| Entry point | Front end / input | Code generation / assembly | Link step | Status |
|---|---|---|---|---|
| `gpucc-ng` (`cc`/`gcc`/`c++`/`g++`/`nvcc` personas) | in-process `gpucc-preproc` (with 11 builtin headers) -> native `gpucc-ir` C99/C11, clean-room C++17/20 (`src/cxx/*`), single-source CUDA `.cu`, & `.s`/`.S`/inline `asm` via `gpucc-as` | `gpucc-ir` AArch64 / x86-64 (with `V128` NEON/SSE4.1 SIMD, `-fPIC`, 1–16B struct reg returns, `sret`, vtables) + PTX 8.x + `.nv_fatbin` + `cudart` `.init_array` & `-fgpu-rdc` `nvlink` | `gpucc-ld` via zero-`.o` `SealedMemfd` (dynamic `libc`/`libstdc++`/`cudart`, `-pie`, `-shared`, `--eh-frame-hdr`, `--version-script`) | **End-to-end live**; backs 100% Clang-free `gpuccNgStdenv` (`nix build .#gpucc-graduation-suite`) |
| `gpucc-ir compile` | native C99/C11 (`MirType::V128` SIMD), modularized 15-file clean-room C++17/20 (`src/cxx/*`), and unified single-source C++17+CUDA `.cu` | `gpucc-ir` AArch64, x86-64 (`-fPIC` & non-PIC), PTX 8.x (`.maxntid`/`.minnctapersm`) | emits `.o` or `.ptx` | Differentially verified vs `gcc`/`g++ -O2` on ARM64, `qemu-x86_64`, and live NVIDIA GB10 |
| `gpucc-as` | GNU `as`-compatible AArch64 (+ NEON) & AT&T x86-64 (+ SSE..AVX2/FMA3 VEX) assembly (`.s`) + `.cfi_*` -> `.eh_frame` + inline-asm expander | ELF64 `.o` (`EM_AARCH64`, `EM_X86_64`) with real DWARF `zR` `.eh_frame` CIE/FDEs | feeds `gpucc-ld` or GNU `ld` | Differentially verified across **2,785 forms** (+ 111K-form fuzz audit) vs GNU `as` |
| `gpucc-ld` | ELF64 `.o`, `.a`, `.so`, GNU `ld` `GROUP`/`INPUT` scripts, `--version-script`, `--whole-archive`, `--start-group` | static, dynamic `ET_EXEC`, `-pie`, `-shared`, deterministic `--build-id` | parallel symbol semilattice, `--gc-sections` (FDE-aware), `--icf=safe\|all`, `--eh-frame-hdr` (`PT_GNU_EH_FRAME`), veneers, TLS (`LE`/`IE`/`TLSDESC`/`TLSGD`/`gnu2`) | Tested live on ARM64 (including cross-DSO C++ `throw`/`catch`) and `qemu-x86_64` |

### Empirical Nixpkgs Shadow Census (`graduation-real-census-{zlib,lz4}` at `71e289a`)

Before the active Rung 1 C completeness pass:
- **`pkgs.zlib` (`1.4`)**: `21/31` (`68%`) compiler invocations and `12/14` configure probes succeeded natively (**`0` missing symbols, `0` accepts-invalid**).
- **`pkgs.lz4` (`1.11.1`)**: `17/26` (`65%`) compiler invocations and **`14/14` (`100%`) CMake configure probes** succeeded natively (**`0` missing symbols, `0` accepts-invalid**).
- All remaining `zlib`/`lz4` failures reduced to 5 narrow C frontend items (forward `typedef struct Tag Alias;` incomplete pointers, `(int)sizeof(T)` cast lowering, multi-keyword/qualified prefix casts, `va_list`/`va_start` callee definitions, and `sizeof(expr)` in file-scope constant initializers) — currently being closed on an active Carbon branch.

---

## 3. Crate-by-crate status

Line counts are `wc -l` over `src/*.rs` and `tests/*.rs`; test counts are `#[test]` attributes.
**Workspace total (9 crates, 0 external dependencies)**: **114,985 source lines**, **49,060 test lines** (**164,045 total Rust lines**), **406 `#[test]` functions**.

| Crate | Status | `src` LOC | test LOC | tests | One-line summary |
|---|---|---:|---:|---:|---|
| [`gpucc-driver`](../proto/gpucc-driver) | **Done & wired in `gpucc-ng`** | 6,015 | 3,707 | 38 | CLI (`gcc`/`clang`/`nvcc`), C89..GNU23 & C++98..GNU++26 `-std=` matrix, CMake-verified `nvcc` persona, `.d` depfiles, `.nv_fatbin`, 128-bit VFS, 3 ms coalescer daemon. |
| [`gpucc-preproc`](../proto/gpucc-preproc) | **Done & wired in `gpucc-ng`** | 8,557 | 2,791 | 43 | Associative `CondMaskMonoid` `#if` scan, GNU/C++20 macro engine, `_Pragma`, `#include_next`, `HeaderCache`, and 11 clean-room builtin headers (`<stddef.h>`..`<arm_neon.h>`, `<immintrin.h>`). |
| [`gpucc-ir`](../proto/gpucc-ir) | **Active C/C++/CUDA expansion** | 50,481 | 15,134 | 91 | 5-pass algebraic IR, C99/C11 + `MirType::V128` NEON/SSE4.1 SIMD, 15-module clean-room C++17/20 (`src/cxx/*`: 1–16B reg returns, NRVO, temporaries, vtables, 27 `libstdc++` traits), unified C++17+CUDA `.cu` & PTX 8.x. |
| [`gpucc-as`](../proto/gpucc-as) | **Done (core + NEON/AVX2 + CFI)** | 10,301 | 3,181 | 46 | `#![forbid(unsafe_code)]` GNU `as`-compatible AArch64 (+ 387 NEON forms) & AT&T x86-64 (+ 352 SSE..AVX2/FMA3 VEX forms) assembler, `.cfi_*` -> `.eh_frame`, and inline-asm expander. |
| [`gpucc-ehframe`](../proto/gpucc-ehframe) | **Done & wired in `as`/`ld`** | 5,287 | 1,912 | 48 | `#![forbid(unsafe_code)]` PIC-safe DWARF `zR`/`zPLR` `.eh_frame` CIE/FDE emitter, GNU-`ld`-identical `.eh_frame_hdr` builder, Itanium `.gcc_except_table` LSDA; live ARM64 unwinding verified. |
| [`gpucc-ld`](../proto/gpucc-ld) | **Production ELF64 feature set** | 16,624 | 16,203 | 79 | Parallel ELF64 linker (`mmap` + `SealedMemfd`), FDE-aware `--gc-sections`, `--icf=safe\|all`, `--eh-frame-hdr` (`PT_GNU_EH_FRAME`), veneers, `TLSDESC`/`gnu2`, `--version-script`, `.symver`, `--whole-archive`, `--exclude-libs`, `-Bsymbolic`, `--build-id`. |
| [`gpucc-vk`](../proto/gpucc-vk) | **Done (active multi-pass fusion)** | 6,586 | 1,812 | 16 | Strict Vulkan 1.4 `dlopen` engine, 12 SPIR-V 1.6 BDA scan kernels (`LexEndo16`, `AffineAlign`, `BicyclicDyck`, `PolyHashEndo64`), zero-copy `UnifiedBuffer<T>`, multi-TU `AdaptiveWaveEngine`. |
| [`gpucc-hal`](../proto/gpucc-hal) | **Done (v1; `'static` fusion active)** | 2,483 | 1,148 | 31 | Hybrid CPU / Vulkan 1.4 `ComputeBackend` adapter with device grain table, telemetry, and bit-exact ELF/PTX verification across CPU, GB10, and `lavapipe`. |
| [`gpucc-ng`](../proto/gpucc-ng) | **End-to-end native driver live** | 8,651 | 3,172 | 14 | Full in-process `preproc` -> GNU normalizer -> `ir` / `as` (+ host inline-asm ELF merger) -> `SealedMemfd` -> `ld` driver with `gcc`/`g++`/`nvcc` personas backing `gpuccNgStdenv`. |

### 3.1 Key capabilities & remaining gaps by subsystem

- **`gpucc-ir` C99/C11, `V128` SIMD & CUDA C (`hir.rs`, `simd.rs`, `cuda_abi.rs`, `codegen_*.rs`)**:
  - *Implemented*: `_Bool`, 8/16/32/64-bit signed/unsigned integers, IEEE-754 `float` & `double`, AAPCS64 unsigned `char` vs SysV signed `char`, **128-bit SIMD vectors (`MirType::V128`, `__attribute__((vector_size(16)))` across all 10 lane layouts lowered natively to AArch64 NEON and x86-64 SSE..SSE4.1 with clean-room `<arm_neon.h>` / `<immintrin.h>`)**, pointers, arrays, `struct` by-value call arguments + LP64 bitfield storage layout (`gnu_norm.rs`), `union`, `enum`, `typedef`, `__asm__("label")` symbol redirects (`glibc` C23 `__REDIRECT`), function pointers & variadic calls, `-fPIC` GOT accesses, `switch`/`do-while`/`goto`/labels, builtins & atomics, and full CUDA `cudart` launch ABI (`a33f789`, `71e289a`).
  - *Active Carbon track (Rung 1 C completeness)*: forward incomplete-struct `typedef struct Tag Alias;` pointers before `struct Tag { ... }`, `(int)sizeof(T)` & multi-keyword/qualified prefix casts, LP64 AAPCS64/SysV `va_list`/`va_start`/`va_arg`, C struct return by value, `sizeof(expr)` in static initializers, and bitfield read/write/initializer codegen.
  - *Later C gaps*: `__thread`/`_Thread_local` codegen emission, `16B` `long double`, `__int128`.
- **`gpucc-ir` Clean-Room C++17/20 & Single-Source C++17+CUDA (`src/cxx/*`, `constexpr_eval.rs`, `itanium_mangle.rs`)**:
  - *Implemented (`c25eb00`)*: Refactored into 15 modular files under `proto/gpucc-ir/src/cxx/`; `namespace`, `struct`/`class`, single & multi-level inheritance with polymorphic Itanium `_ZTV*` vtables (including `vptr` resets during base ctor/dtor and `-fPIC` relocations), 1–16B trivially-copyable register struct returns (exact AAPCS64 GPR + HFA struct/array/union & SysV AMD64 eightbyte `INTEGER`/`SSE`/`NO_CLASS`), `>16B`/non-trivial `sret`, guaranteed C++17 prvalue copy elision (including ternary `?:` & `NonMovable`), sound NRVO, `[class.temporary]/4` conditional full-expression temporary destruction across `&&`/`||`/`?:`, CuTe two-way partial template specialization, `constexpr` + `if constexpr` + `static_assert`, variadic folds, lambdas, 27 `libstdc++` `__is_*`/`__has_*`/`__underlying_type`/`__integer_pack` intrinsics, real host `<cstddef>` & `<cstdint>` (`std::byte`) compilation, and **unified single-source C++17+CUDA** (templated `__global__`/`__device__`/`__host__ __device__`, `kernel<T, N><<<grid, block, smem, stream>>>`, `__shared__`, `__constant__`, `__launch_bounds__`, warp shuffles, atomics, inline PTX).
  - *Active Carbon track (`libstdc++` & C++ exceptions)*: pointer-to-member types (`T C::*`, `R (C::*)(Args...)`), SFINAE (`void_t`/`enable_if`), `decltype`/`declval`, C++20 `concept`/`requires`, ADL, `std::initializer_list<T>`, real unmodified `libstdc++` `<type_traits>`/`<utility>`/`<limits>`, and Itanium C++ `throw`/`try`/`catch` + `.eh_frame`/`.gcc_except_table` emission via `gpucc-ehframe`.
- **`gpucc-as` (`proto/gpucc-as`)**:
  - *Implemented (`4e98e5d`)*: Clean-room `#![forbid(unsafe_code)]` AArch64 and AT&T x86-64 assembler + inline-asm merger, verified across **2,785 instruction forms** (+387 AArch64 NEON vector forms, +352 x86-64 SSE/SSE2/SSSE3/SSE4.1/SSE4.2/AVX/AVX2/FMA3 VEX forms) and real `.cfi_startproc`..`.cfi_endproc` -> DWARF `zR` `.eh_frame` synthesis (verified unwinding live C++ exceptions through nested `.s` frames!).
- **`gpucc-ld` (`proto/gpucc-ld`)**:
  - *Implemented (`ba6ba02`, `93d102f`)*: Static/dynamic/PIE/`-shared` ELF64 linking, zero-copy `mmap` & `SealedMemfd`, FDE-aware `--gc-sections`, `--icf=safe|all`, CIE-deduplicated `.eh_frame` + binary-searchable `.eh_frame_hdr` (`PT_GNU_EH_FRAME`) verified unwinding live C++ exceptions across `-shared` DSOs and `-pie` executables, fixed-point AArch64 veneers, `--fatbin-after-bss`, `TLSDESC`/`TLSGD`/x86-64 `gnu2` `TLSDESC`, `--version-script`, `.symver` + `.gnu.version_r`, `--whole-archive`/`--no-whole-archive`, `--start-group`/`--end-group`, `--exclude-libs`, `--export-dynamic`, `-Bsymbolic`/`-Bsymbolic-functions`, and deterministic `--build-id`.

---

## 4. Active parallel Carbon engineering tracks

1. **Rung 1 C Completeness & Real Nixpkgs `zlib` / `lz4` Graduation (`proto/gpucc-ir`, `proto/gpucc-ng`, `nix/graduation-real.nix`)**:
   Closing forward incomplete-struct `typedef struct Tag Alias;` pointers, `(int)sizeof(T)` & multi-keyword/qualified prefix casts, LP64 AAPCS64/SysV `va_list`/`va_start`/`va_arg`, C by-value struct returns, `sizeof(expr)` in constant initializers, and bitfield read/write codegen to build unmodified Nixpkgs `pkgs.zlib` and `pkgs.lz4` end-to-end through `gpuccNgStdenv`.
2. **Unmodified `libstdc++` Headers, Pointer-to-Member, SFINAE/Concepts & Live C++ Exceptions (`proto/gpucc-ir/src/cxx/*`, `gpucc-ehframe`)**:
   Adding `T C::*` / `R (C::*)(Args...)` pointer-to-member ABI, SFINAE (`void_t`/`enable_if`), `decltype`/`declval`, C++20 `concept`/`requires`, ADL, `std::initializer_list`, real GCC `libstdc++` `<type_traits>`/`<utility>`/`<limits>` compilation, and `throw`/`try`/`catch` + RAII stack-unwinding landing pads via `gpucc-ehframe`.
3. **Zero-Copy Unified-Memory Multi-Pass Algebraic Scan Fusion (`proto/gpucc-ir/src/algebra.rs`, `proto/gpucc-vk`, `proto/gpucc-hal`)**:
   Adding `'static` to `gpucc_ir::algebra::Monoid` and fusing raw-byte ingestion -> Pass 1 `LexEndo16` scan -> Pass 2 code-only `BicyclicDyck` delimiter matching & `PolyHashEndo64` span hashing inside a single Vulkan 1.4 command-buffer submission over Grace-Blackwell zero-copy `UnifiedBuffer` memory.

---

## 5. Nixpkgs graduation ladder

A checked box means the capability is implemented, merged, and covered by passing automated tests on `wip/next-gen-algebraic-nix`.

### Rung 1: C systems packages (`zlib`, `lz4`, `bzip2`, `pkgs.ucx`, `pkgs.ucc` without CUDA)

- [x] CLI flag parsing, C89..GNU23 `-std=` matrix, `@response` files, GCC-compatible `.d` depfile formatter (`gpucc-driver`)
- [x] Standalone parallel C/GNU preprocessor with `#include_next`, `_Pragma`, `#pragma once`, `HeaderCache`, and 11 clean-room builtin headers (`gpucc-preproc`)
- [x] Native C99/C11 codegen for integers, `float`, `double`, `V128` NEON/SSE4.1 SIMD, pointers, arrays, `struct` by-value call args, `union`, `enum`, `typedef`, `switch`, `goto`, function pointers, variadic calls, atomics, and `-fPIC` (`gpucc-ir`)
- [x] Clean-room GNU `as`-compatible AArch64 (+ NEON) & x86-64 (+ SSE..AVX2/FMA3) assembler, `.cfi_*` `.eh_frame`, and inline-asm ELF merger (`gpucc-as`, `gpucc-ng`)
- [x] `gpucc-ld` shared libraries, PIE, PLT/GOT, `.gnu.hash`, `libc.so` `GROUP` scripts, TLS (`LE`/`IE`/`TLSDESC`/`TLSGD`/`gnu2`), `--version-script`, `.symver`, `--eh-frame-hdr`, `--whole-archive`, `--exclude-libs`, `-Bsymbolic`, `--build-id` (`gpucc-ld`)
- [x] End-to-end `gpucc-ng` pipeline + 100% Clang-free `gpuccNgStdenv` + `gpucc-graduation-suite` passing in pure Nix sandbox (`71e289a`)
- [ ] Close remaining C gaps from `zlib`/`lz4` shadow census (`typedef struct Tag Alias;` forward pointers, `(int)sizeof(T)` & qualified casts, `va_list`, C struct return, bitfield access; active Carbon track) and pass `nix build .#graduation-real-zlib` & `.#graduation-real-lz4`
- [ ] Graduate `pkgs.ucx` (`--disable-perftest`) and `pkgs.ucc` (`enableCuda = false`) (`__thread` emission, designated initializers/compound literals where used)

### Rung 2: C host plus `.cu` files (`pkgs.ucc` with `enableCuda = true`)

- [x] PTX 8.x emission for templated `__global__`/`__device__` kernels (including `.maxntid`/`.minnctapersm`), verified with `ptxas`
- [x] `.nv_fatbin` and `.nvFatBinSegment` (`SHF_ALLOC | SHF_WRITE | SHF_GNU_RETAIN`) verified with `cuobjdump`
- [x] `nvcc` multi-call binary persona exposed by `gpucc-ng` & `gpucc-ng-cc`, verified against CMake (`71e289a`)
- [x] `kernel<<<grid, block, smem, stream>>>` `cudart` launch stubs, per-TU `STB_LOCAL` `.init_array` fatbin registration, `__shared__` (static + `extern`), `__constant__`, warp shuffles, atomics, inline PTX, and live GB10 execution (`fb435c8`, `c25eb00`)
- [ ] Compile against full real `cuda_cudart` (`<cuda_runtime.h>`) / CCCL headers through `gpucc-preproc` -> `gpucc-ir`
- [ ] Build `pkgs.ucc` (`enableCuda = true`) with native `gpuccNgStdenv`

### Rung 3a: C++17 with heavy CUDA templates (`cudaPackages.cutlass`, CuTe)

- [x] Modularized 15-file clean-room C++17/20 frontend (`src/cxx/*`): CuTe two-way partial specialization, `constexpr`, `if constexpr`, variadic fold expressions, lambdas, Euler-tour RAII, and `nm`/`c++filt`-verified Itanium `_Z...` mangling (`b45eaff`, `c25eb00`)
- [x] 1–16B trivially-copyable struct return in registers (AAPCS64 GPR/HFA & SysV `INTEGER`/`SSE`), NRVO, C++17 ternary copy elision, and conditional full-expression temporary destruction (`c25eb00`)
- [x] Unified single-source C++17+CUDA (`kernel<T, N><<<...>>>`, templated `__shared__ T buf[N]`, `__constant__`, `__launch_bounds__`, inline PTX) verified live on GB10 (`c25eb00`)
- [x] 27 `libstdc++` `__is_*`/`__has_*`/`__underlying_type`/`__integer_pack` intrinsics + real `<cstddef>`/`<cstdint>` compilation (`c25eb00`)
- [ ] Pointer-to-member types, SFINAE/ADL/concepts, and compiling full unmodified `libstdc++` `<type_traits>`/`<utility>`/`<tuple>` + CUTLASS headers (active Carbon track)

### Rung 3b: C++17 with relocatable device code (`cudaPackages.nccl`)

- [x] `__nv_relfatbin` + `__nv_module_id` packaging and multi-TU `-fgpu-rdc` `nvlink` device linking verified live on GB10 (`fb435c8`)
- [x] `-shared` output with `DT_SONAME`, GNU `--version-script` (`NCCL_2.0`), and `STB_LOCAL` demotion (`gpucc-ld`)
- [x] Polymorphic inheritance & Itanium `_ZTV*` vtables (`-fPIC` verified across `-shared` & `-pie`, `c25eb00`)
- [x] `.eh_frame_hdr` (`PT_GNU_EH_FRAME`) wired into `gpucc-ld` (`ba6ba02`)
- [ ] Wire C++ `throw`/`try`/`catch` + `.eh_frame`/`.gcc_except_table` emission into `gpucc-ir` via `gpucc-ehframe` (active Carbon track)
- [ ] Everything unchecked in Rungs 1 to 3a

### Rung 3c: Large C++17 with CPU dispatch, vendored asm, and optional CUDA (`opencv4`)

Staged: CPU-only minimal (`core`, `imgproc`, `imgcodecs`; no `dnn`, CUDA, Python, FFmpeg, GStreamer, IPP),
then `dnn` (protobuf, flatbuffers), then the CUDA contrib modules (`cudaarithm`, `cudafilters`, NPP).

- [x] `--version-script`, `TLSDESC` / `gnu2` `TLSDESC`, `--whole-archive`, `--exclude-libs`, `-Bsymbolic-functions`, `--eh-frame-hdr`, and `--build-id` in `gpucc-ld` (`8d6ee07`, `ba6ba02`)
- [x] AArch64 NEON + x86-64 SSE..AVX2/FMA3 VEX assembler mnemonics & `.cfi_*` `.eh_frame` synthesis in `gpucc-as` (`4e98e5d`)
- [x] 128-bit SIMD vector IR (`MirType::V128`) and clean-room `<arm_neon.h>` / `<immintrin.h>` headers for 128-bit OpenCV universal intrinsics (`a33f789`, `71e289a`)
- [ ] Per-TU 256/512-bit CPU-dispatch ISA flags (`-mavx2`, `-mavx512*`, `-march=armv8.x+sve`) wired through C++ SIMD codegen
- [ ] Heavy C++17 templates (`cv::Mat_<T>`, `cv::Vec<T, n>`, `parallel_for_`), RTTI, exceptions, and full unmodified `libstdc++` STL headers (`<vector>`, `<string>`, `<memory>`, `<algorithm>`)
- [ ] Precompiled-header flags accepted (`-include` / `-Winvalid-pch`) or cleanly bypassed
- [ ] Templated `.cu` plus NPP/cuBLAS linking for CUDA modules

### Rung 4: C++20, `pybind11`, multi-gigabyte DSOs (`python3Packages.torch`)

- [x] `.nv_fatbin` placed after `.bss` (`--fatbin-after-bss`)
- [x] AArch64 fixed-point range-extension veneers (pre- and post-section islands)
- [x] `PT_GNU_STACK = PF_R | PF_W` (no executable stack)
- [x] `--as-needed`, `--push-state`, `--pop-state`, `-z now`, `--whole-archive`, `--exclude-libs`, `-Bsymbolic`, `--eh-frame-hdr`, `--build-id` (`gpucc-ld`)
- [x] GNU `--version-script`, `.symver` + `.gnu.version_r`, AArch64 `TLSDESC`, and x86-64 `gnu2` `TLSDESC` (`gpucc-ld`)
- [x] `nvcc` persona text for `CMAKE_CUDA_COMPILER_ID=NVIDIA` (`gpucc-driver`, `gpucc-ng`)
- [x] `__launch_bounds__` PTX `.maxntid`/`.minnctapersm` emission (`c25eb00`)
- [ ] `--symbol-ordering-file` in `gpucc-ld`
- [ ] C++ SIMD intrinsics + SVE (`<arm_sve.h>`) / AVX2 / AVX-512 & OpenMP (`-fopenmp`)
- [ ] Full C++20 (`concepts`/`requires`, `<ranges>`, `<bit>`) + unmodified `libstdc++` STL + cross-DSO RTTI/exceptions for `pybind11`
- [ ] Extended device lambdas (`--expt-extended-lambda`) & Hopper/Blackwell Tensor Core inline-PTX constraint tiers
- [ ] Everything unchecked above

---

## 6. Verification process and current test status

1. **Independent adversarial Carbon red-team audits**: Every subsystem goes through an independent
   adversarial review that writes failing differential reproducers before fixing defects — recorded
   across `gpucc-vk` (`43496e9`), `gpucc-ld` (`c70686c`, `1c16dd1`, `170e553`, `7754398`),
   `gpucc-preproc` (`d51f48a`), `gpucc-ir` C99 (`fad8603`), `gpucc-ir` CUDA ABI (`2c6a89b`),
   `gpucc-ir` C++17 (`7898a3a`, `b850572` — 9 ABI/NRVO/temporary/`cv` bugs caught & fixed),
   `gpucc-ir` `V128` SIMD (`35dfee4` — 6 traps fixed), `gpucc-as` (`2f1dc30`, `19ee865` — 17
   differential & 111K-form fuzz bugs fixed), and `gpucc-ng` (`d37a77a` — 11 GNU/inline-asm/driver
   traps fixed).
2. **Four mandatory merge gates on `wip/next-gen-algebraic-nix`**:
   - **Gate A (Host + GPU + Differential Toolchains)**: `RUSTFLAGS="-D warnings" cargo test --workspace`
     with `spirv-val`, Khronos `VK_LAYER_KHRONOS_validation` (`VK_LAYER_VALIDATE_SYNC=1`), NVIDIA
     GB10 Vulkan 1.4 + Mesa `lavapipe`, `ptxas`/`nvlink`/`cuobjdump`/`libcudart.so` 13.5,
     `gcc`/`g++`/GNU `as`/`ld`, and `qemu-x86_64` — **0 warnings, 0 failures** across all 9 crates
     (`406` `#[test]` functions).
   - **Gate B (Minimal-`PATH` Pure-Sandbox Simulation)**: `GPUCC_PURE_SANDBOX=1` with minimal `PATH`
     — **0 failures, 0 panics**.
   - **Gate C (Pure Nix Sandbox Workspace Derivation)**: `nix build --no-update-lock-file -L .#gpucc-proto`
     (`doCheck = true`, `allowUnfree = false`, Mesa `lavapipe` Vulkan 1.4 + `spirv-val`) — **passes**.
   - **Gate D (Pure Nix Sandbox `gpuccNgStdenv` Graduation Suite)**:
     `nix build --no-update-lock-file -L .#gpucc-graduation-suite` — builds and verifies multi-TU C11
     shared libraries (`--version-script`), `.S` assembly, CMake/driver probes, clean-room C++17,
     and single-source CUDA `.nv_fatbin` derivations inside the pure Nix sandbox using 100% native
     `gpuccNgStdenv` (**passes**).

---

## 7. Deferred research directions

Not scheduled ahead of the Nixpkgs graduation ladder:

- GPU e-graphs / relational equality saturation (`gdlog`-style) for device-side optimization.
- Per-TU Nix build-graph scheduling (`nix-tujob` integration) paired with zero-`.o` `SealedMemfd` linking.
- Parallel DWARF v5 debug-info (`-g`) emission.
- Additional target ISAs and object formats (`riscv64`, `amdgcn`, WebAssembly, Mach-O).
