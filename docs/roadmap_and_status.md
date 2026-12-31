# Next-Gen `gpucc` (`proto/`): Status, Known Gaps, and Nixpkgs Graduation Roadmap

This document describes what is implemented in the `proto/` workspace and `nix/` packaging, what is
not yet wired or implemented, and what passes in the pure Nix sandbox and on our `aarch64-linux`
NVIDIA GB10 (DGX Spark) host.

- **Snapshot**: `wip/next-gen-algebraic-nix` (2026-12-31, post-`gpucc-as` merge on `aarch64-linux`
  Grace + NVIDIA GB10 `sm_121`).
- **Key architectural decision (2026-12-31)**: `gpucc-clang-bridge` (last present at `b45eaff`) and
  its Clang-backed Nix wrappers (`nix/{gpucc-ng-cc,gpucc-ng-stdenv,graduation-suite}.nix`) were
  **dropped completely** (`7f2f4d7`). The JSON-AST bridge re-implemented Clang CodeGen and produced
  silent miscompiles on non-trivial C++ constructs; all C, C++, and single-source CUDA (`.cu`)
  investment now goes exclusively into the clean-room `gpucc-ir` frontend, `gpucc-preproc`,
  `gpucc-as`, `gpucc-ehframe`, and `gpucc-ld` (with **zero LLVM/Clang dependency**).
- **Pure Nix sandbox check status**: `nix build .#gpucc-proto` **passes `checkPhase` (`doCheck = true`)**
  across all nine workspace crates with `allowUnfree = false` (exercising Mesa `lavapipe` Vulkan 1.4,
  `spirv-val`, `gpucc-ehframe` live AArch64 `libgcc_s.so.1` unwinding, `gpucc-as`, `gpucc-ld`,
  `gpucc-preproc`, `gpucc-ir`, `gpucc-hal`, `gpucc-driver`, and `gpucc-ng`).

Related documents:

- [`proto/README.md`](../proto/README.md): developer guide (layout, dependency graph, build, test, environment variables).
- [`nix/README.md`](../nix/README.md): flake outputs and how to run the checks.
- [RFC-0001](./next_gen_architecture_rfc.md): the design, opening with a table of where the current implementation diverges from it.
- [PyTorch and Nixpkgs requirements](./pytorch_nixpkgs_requirements.md): the requirement inventory the graduation ladder is measured against.

---

## 1. Locked scope

1. **Four target ISAs**: `aarch64` (AAPCS64) and `x86_64` (SysV AMD64) for host code, `NVPTX` (PTX
   8.0 text, optionally assembled to SASS cubins via `ptxas`) and `SPIR-V 1.6` for device code.
   Deferred: `riscv64`, `amdgcn`, Mach-O, COFF/PE, WebAssembly.
   - State today: the `aarch64`, `x86_64`, and `NVPTX` code generators and the `aarch64`/`x86_64`
     assembler (`gpucc-as`) and ELF64 linker (`gpucc-ld`) are implemented. SPIR-V 1.6 is emitted
     only for the twelve algebraic monoid scan kernels in `gpucc-vk`.
2. **Vulkan 1.4 minimum**: `gpucc-vk` refuses loaders and devices below `VK_API_VERSION_1_4` and
   has no 1.2/1.3 fallback paths (`proto/gpucc-vk/src/device.rs`, `ffi.rs`), using core 1.4 inline
   shader modules, `PhysicalStorageBuffer64` + `PushConstant`, `vkCmdPipelineBarrier2`, and
   zero-copy `UnifiedBuffer<T>` on unified CPU/GPU memory.
3. **Zero external crates**: `proto/Cargo.lock` lists the nine workspace packages and nothing else.
4. **Rust edition 2024 & `MIT OR Apache-2.0`**: uniform across all nine `Cargo.toml` files.
5. **Priority**: compiler/linker throughput, single-pass zero-copy fusion, and C/C++/CUDA language
   and ABI coverage come before heavy `-O2`/`-O3` middle-end optimization passes.

---

## 2. What runs end to end today

| Entry point | Front end / input | Code generation / assembly | Link step | Status |
|---|---|---|---|---|
| `gpucc-ng` | native `gpucc-ir` C99, C++17, & CUDA C `.cu` front ends (not yet calling `gpucc-preproc` or `gpucc-as`) | `gpucc-ir` AArch64 / x86-64 / PTX + `.nv_fatbin` + `cudart` `.init_array` & `-fgpu-rdc` `nvlink` | `gpucc-ld` via zero-`.o` `SealedMemfd` | Static/freestanding & host-linked CUDA tested; dynamic `libc`/`libstdc++`/`cudart` & `gpucc-preproc`/`gpucc-as` driver wiring in progress |
| `gpucc-ir compile` | native C99, clean-room C++17/20, and CUDA C `.cu` front ends | `gpucc-ir` AArch64, x86-64 (`-fPIC` & non-PIC), PTX 8.0 | emits `.o` or `.ptx` | Tested standalone and linked against `gcc`/`g++`/`cudart` & `gpucc-ld` |
| `gpucc-as` | GNU `as`-compatible AArch64 & x86-64 assembly (`.s`) + inline-asm helper API | ELF64 `.o` (`EM_AARCH64`, `EM_X86_64`) | feeds `gpucc-ld` or GNU `ld` | Differentially verified across 850 AArch64 + 1,155 x86-64 forms vs GNU `as` |
| `gpucc-ld` | ELF64 `.o`, `.a`, `.so`, GNU `ld` `GROUP`/`INPUT` scripts, `--version-script` | static, dynamic `ET_EXEC`, `-pie`, `-shared` | parallel symbol semilattice, `--gc-sections`, `--icf=safe\|all`, veneers, TLS (`LE`/`IE`/`TLSDESC`/`TLSGD`/`gnu2`) | Tested standalone on live ARM64 and `qemu-x86_64` |

Key remaining integration gaps between the standalone crates:

- **`gpucc-ng` end-to-end driver plumbing**: `gpucc-preproc`, `gpucc-as` (for `.s`/`.S` and host
  inline `asm`), `gpucc-ehframe` (`.eh_frame` + `.eh_frame_hdr`), `gpucc-driver`'s `nvcc` / `gcc` /
  `g++` personas, and dynamic `gpucc-ld` linking against system CRT / `libc.so` / `libstdc++.so` /
  `libcudart.so` are all tested in their respective crates, and now need to be wired together in
  `gpucc-ng` and wrapped in a 100% native `nix/gpucc-ng-stdenv.nix`.
- **Clean-room C++ `libstdc++` readiness**: C++ rungs (`CUTLASS`, `NCCL`, `OpenCV 4`, `PyTorch`)
  remain blocked on expanding the clean-room `gpucc-ir` C++ frontend to compile real `libstdc++`
  headers (type-trait intrinsics, 1–16B trivial struct register returns, NRVO, full-expression
  temporaries, inheritance/vtables/RTTI, exceptions, SFINAE/ADL/concepts) and unifying CUDA
  `<<<...>>>` / `__shared__` into the C++17 template frontend.
- **GPU offload crossover (`gpucc-hal`)**: `gpucc-hal` adapts `gpucc-vk` to `ComputeBackend` with
  byte-identical output across CPU, GB10, and `lavapipe`, but `gpucc_ir::algebra::Monoid` lacks
  `'static` (forcing generic `ComputeBackend` calls onto CPU) and per-pass `Vec` materialization on
  CPU (`54.5 ms` decode vs `2.5 ms` GB10 GPU scan at $N = 16.7\text{M}$) dominates until passes stay
  resident in `UnifiedBuffer<T>` across stages.

---

## 3. Crate-by-crate status

Line counts are `wc -l` over `src/*.rs` and `tests/*.rs`; test counts are `#[test]` attributes.
**Workspace total (9 crates, 0 external dependencies)**: **88,569 source lines**, **35,186 test lines**, **336 tests**.

| Crate | Status | `src` LOC | test LOC | tests | One-line summary |
|---|---|---:|---:|---:|---|
| [`gpucc-driver`](../proto/gpucc-driver) | **Library done; binary wiring pending** | 6,015 | 3,707 | 38 | CLI (`gcc`/`clang`/`nvcc`), C89..GNU23 & C++98..GNU++26 `-std=` matrix, CMake-verified `nvcc` persona, `.d` depfiles, `.nv_fatbin`, 128-bit VFS, 3 ms coalescer daemon. |
| [`gpucc-preproc`](../proto/gpucc-preproc) | **Library done; driver/builtin headers in progress** | 7,366 | 2,511 | 38 | Associative `CondMaskMonoid` `#if` scan, GNU/C++20 rescanning macro engine, `_Pragma`, `#include_next`, content-hashed `HeaderCache`; verified on real glibc & CUDA 13.5 CCCL headers. |
| [`gpucc-ir`](../proto/gpucc-ir) | **Active expansion** | 38,257 | 9,932 | 68 | 5-pass algebraic IR, C99/C11 (`double`, `-fPIC`, by-value struct args, atomics), clean-room C++17/20 (CuTe partial spec, `constexpr`, RAII, `sret`, Itanium `_Z...`), CUDA `cudart` launch ABI & PTX 8.0. |
| [`gpucc-as`](../proto/gpucc-as) | **Done for core ISA; driver wiring pending** | 6,969 | 2,014 | 35 | `#![forbid(unsafe_code)]` GNU `as`-compatible AArch64 & AT&T x86-64 assembler + inline-asm expander; red-teamed & differentially verified vs GNU `as`. |
| [`gpucc-ehframe`](../proto/gpucc-ehframe) | **Library done; IR/linker wiring in progress** | 5,287 | 1,912 | 48 | `#![forbid(unsafe_code)]` PIC-safe DWARF `zR`/`zPLR` `.eh_frame` CIE/FDE emitter, GNU-`ld`-identical `.eh_frame_hdr` builder, Itanium `.gcc_except_table` LSDA; live ARM64 `libgcc_s.so.1` unwinding verified. |
| [`gpucc-ld`](../proto/gpucc-ld) | **Core static/dynamic/TLS/versioning done** | 14,763 | 11,445 | 59 | Parallel ELF64 linker (`mmap` + `SealedMemfd`), `--gc-sections`, `--icf=safe\|all`, `-shared`/`-pie`, veneers, `TLSLE`/`TLSIE`/`TLSDESC`/`TLSGD`/x86-64 `gnu2` `TLSDESC`, `--version-script`, `.symver` + `.gnu.version_r`. |
| [`gpucc-vk`](../proto/gpucc-vk) | **Done for 4-monoid scan scope** | 6,586 | 1,786 | 16 | Strict Vulkan 1.4 `dlopen` engine, 12 SPIR-V 1.6 BDA scan kernels (`LexEndo16`, `AffineAlign`, `BicyclicDyck`, `PolyHashEndo64`), zero-copy `UnifiedBuffer<T>`, multi-TU `AdaptiveWaveEngine`. |
| [`gpucc-hal`](../proto/gpucc-hal) | **Done (v1 adapter)** | 2,483 | 1,148 | 31 | Hybrid CPU / Vulkan 1.4 `ComputeBackend` adapter with device grain table, telemetry, and bit-exact ELF/PTX verification across CPU, GB10, and `lavapipe`. |
| [`gpucc-ng`](../proto/gpucc-ng) | **Partial (end-to-end wiring next)** | 843 | 731 | 3 | Unified driver linking host ELF + `.nv_fatbin` (+ `-fgpu-rdc` `nvlink` & `cudart` launches) via `SealedMemfd` into `gpucc-ld`. |

### 3.1 Key capabilities & remaining gaps by subsystem

- **`gpucc-ir` C99/C11 & CUDA C (`hir.rs`, `cuda_abi.rs`, `codegen_*.rs`)**:
  - *Implemented*: `_Bool`, 8/16/32/64-bit signed/unsigned integers, IEEE-754 `float` & `double` (`F64`, hex floats), AAPCS64 unsigned `char` vs SysV signed `char`, pointers, arrays, `struct` (including by-value struct call arguments across AAPCS64/SysV/PTX), `union`, `enum`, `typedef`, function pointers & indirect/variadic calls, `-fPIC` GOT accesses, `switch`/`do-while`/`goto`/labels, builtins & atomics, and full CUDA `kernel<<<grid, block, smem, stream>>>` `cudart` launch stubs, `.init_array` per-TU `STB_LOCAL` fatbin registration (`__cudaRegisterFatBinary`/`Function`/`Var`), `__shared__` (static + `extern`), `__constant__`, warp shuffles, atomics, inline PTX, and `-fgpu-rdc` `nvlink` orchestration (`fb435c8`).
  - *Remaining C gaps*: struct return by value on the C frontend path, bit-fields, designated initializers, compound literals, `__builtin_va_list`/`va_start`/`va_arg`, `__thread`/`_Thread_local` codegen emission, `16B` `long double`, `__int128`, SIMD `vector_size` (currently in progress on a Carbon branch).
- **`gpucc-ir` Clean-Room C++17/20 (`cxx_frontend.rs`, `constexpr_eval.rs`, `itanium_mangle.rs`)**:
  - *Implemented*: `namespace`, `struct`/`class`, constructors/destructors, deterministic Euler-tour RAII (including per-iteration `break`/`continue` loop unwinding and composite implicit destructors), references, operator/function overloading, class & function templates with two-way partial specialization ordering (CuTe `Layout<Shape, Stride>`) and depth-128 recursion guard, variadic fold expressions, `constexpr` interpreter + `if constexpr` + `static_assert`, lambdas with captures, `sret` (`x8` / `%rdi`+`%rax`), prvalue copy elision, and `nm`/`c++filt`-verified Itanium `_Z...` mangling (`b45eaff`), plus single-pass `.cu` pre-lexing (`ca00cb8`).
  - *Remaining C++ gaps (active Carbon track)*: 1–16B trivially-copyable struct return in 1–2 GPRs (`x0`+`x1` / `%rax`+`%rdx`), NRVO on `return local;`, full-expression temporary destruction order, unifying CUDA `<<<...>>>`/`__shared__`/`__constant__` into `cxx_frontend`, inheritance/vtables/RTTI, `try`/`catch`/`throw` (via `gpucc-ehframe`), `libstdc++` `__is_*` type-trait builtins, SFINAE/ADL/concepts, and compiling unmodified `libstdc++` headers.
- **`gpucc-as` (`proto/gpucc-as`)**:
  - *Implemented*: Clean-room `#![forbid(unsafe_code)]` AArch64 and AT&T x86-64 assembler + inline-asm template expander, covering general integer, bitfield, logical bitmask, load/store (`ldp`/`stp`, pre/post-index, `ldur`/`stur`), LL/SC + LSE atomics, barriers, `mrs`/`msr`, scalar FP, x86-64 REX/SIB/ModRM, branch relaxation, local `1b`/`1f` labels, COMDAT `SHT_GROUP`, and PIC/GOT/PLT/TLS relocations (`2f1dc30`).
  - *Remaining assembler gaps*: NEON/SSE/AVX SIMD vector mnemonics in `.S` files (for vendored libjpeg-turbo/kleidiai assembly) and `.cfi_*` -> `.eh_frame` binary synthesis (currently `.cfi_*` directives are parsed/validated without emitting DWARF FDE bytes).
- **`gpucc-ld` (`proto/gpucc-ld`)**:
  - *Implemented*: Static `ET_EXEC`, dynamic `ET_EXEC`, `-pie`, and `-shared` ELF64 linking for `EM_AARCH64` and `EM_X86_64`, zero-copy `mmap` & `SealedMemfd`, semilattice symbol resolution, `--gc-sections`, `SHF_MERGE | SHF_STRINGS`, `--icf=safe|all`, fixed-point pre/post-section AArch64 veneers, 64 KiB `PT_GNU_RELRO`, `-z now`, `R_*_COPY`, canonical PLT `st_value`, `--fatbin-after-bss`, GNU `--version-script` (named nodes, globs, `extern "C++"` Itanium demangler, `STB_LOCAL` demotion), `--dynamic-list`, `--retain-symbols-file`, `.symver` + `.gnu.version_r` (`DT_VERNEED`), AArch64 `TLSDESC` + `TLSGD` (with LE/IE relaxation), and x86-64 `gnu2` `TLSDESC` + `TLSGD`/`TLSLD` relaxation verified against GNU `ld` and executed live on ARM64 & `qemu-x86_64` (`8d6ee07`).
  - *Remaining linker gaps (active Carbon track)*: wiring `gpucc-ehframe` for real `--eh-frame-hdr` (`PT_GNU_EH_FRAME`) + dead-FDE GC stripping, `--whole-archive`/`--no-whole-archive`, `--start-group`/`--end-group`, `--exclude-libs`, `--export-dynamic`, `-Bsymbolic`/`-Bsymbolic-functions`, deterministic `--build-id`, and later `--symbol-ordering-file` / `IRELATIVE` IFUNCs.

---

## 4. Active parallel Carbon engineering tracks

1. **Clean-Room C++ ABI, Single-Source CUDA Unification & `libstdc++` Intrinsics (`proto/gpucc-ir`)**:
   Modularizing `cxx_frontend.rs` into `src/cxx/*`; fixing 1–16B trivial struct 2-GPR returns, NRVO, and full-expression temporary destruction; unifying CUDA `<<<...>>>`/`__shared__`/`__constant__`/inline PTX into the C++17 template frontend; adding inheritance, Itanium `_ZTV...` vtables, and `libstdc++` `__is_*` / `__integer_pack` intrinsics.
2. **128-bit SIMD Vector IR (`V128`) & Clean-Room Builtin Headers (`proto/gpucc-ir`, `proto/gpucc-preproc`)**:
   Adding `MirType::V128` (`__attribute__((vector_size(16)))`, keeping `size_of::<MirInst>() == 16`) lowered natively to AArch64 NEON and x86-64 SSE2/SSE4.1, plus clean-room compiler resource headers (`<stddef.h>`, `<stdint.h>`, `<stdbool.h>`, `<stdarg.h>`, `<limits.h>`, `<float.h>`, `<arm_neon.h>`, `<immintrin.h>`).
3. **Linker `.eh_frame_hdr` (`PT_GNU_EH_FRAME`) & Build-System Flags (`proto/gpucc-ld`)**:
   Integrating `gpucc-ehframe` into `gpucc-ld` for live C++ exception unwinding across `-shared` and `-pie` links with `--gc-sections` FDE pruning, plus `--whole-archive`, `--start-group`/`--end-group`, `--exclude-libs`, `--export-dynamic`, `-Bsymbolic`/`-Bsymbolic-functions`, and deterministic `--build-id`.
4. **End-to-End `gpucc-ng` Pipeline, Native `gpuccNgStdenv`, & Real Nixpkgs Graduation (`proto/gpucc-ng`, `nix/`)**:
   Connecting `gpucc-preproc` -> `gpucc-ir` / `gpucc-as` (+ `gpucc-ehframe`) -> `gpucc-ld` inside `gpucc-ng` with `gcc`/`g++`/`nvcc` multi-call personas, exposing a 100% Clang-free `gpuccNgStdenv`, and attempting real Nixpkgs pure-C derivations (`zlib`, `lz4`, `ucx`, `ucc`).

---

## 5. Nixpkgs graduation ladder

A checked box means the capability is implemented, merged, and covered by passing automated tests on `wip/next-gen-algebraic-nix`. No real Nixpkgs target package has been built end-to-end with the clean-room `gpucc-ng` toolchain yet.

### Rung 1: C systems packages (`zlib`, `lz4`, `pkgs.ucx`, `pkgs.ucc` without CUDA)

- [x] CLI flag parsing, C89..GNU23 `-std=` matrix, `@response` files, GCC-compatible `.d` depfile formatter (`gpucc-driver`)
- [x] Standalone parallel C/GNU preprocessor with `#include_next`, `_Pragma`, `#pragma once`, and content-hashed `HeaderCache` (`gpucc-preproc`)
- [x] Native C99/C11 codegen for integers, `float`, `double` (`F64`), pointers, arrays, `struct` by-value call args, `union`, `enum`, `typedef`, `switch`, `goto`, function pointers, variadic calls, atomics, and `-fPIC` (`gpucc-ir`)
- [x] Clean-room GNU `as`-compatible AArch64 & x86-64 assembler + inline-asm expander (`gpucc-as`)
- [x] `gpucc-ld` shared libraries, PIE, PLT/GOT, `.gnu.hash`, `libc.so` `GROUP` scripts, TLS (`LE`/`IE`/`TLSDESC`/`TLSGD`/`gnu2`), `--version-script`, `.symver` + `.gnu.version_r` (`gpucc-ld`)
- [ ] Wire `gpucc-preproc` + `gpucc-ir` + `gpucc-as` + dynamic `gpucc-ld` together in `gpucc-ng` and expose native `gpuccNgStdenv`
- [ ] Remaining C surface needed by real systems packages: bit-fields, designated initializers, compound literals, `__attribute__`, `va_list`, C struct return by value, `__thread` emission
- [ ] Build real `pkgs.zlib` / `pkgs.lz4` / `pkgs.ucx` / `pkgs.ucc` with native `gpuccNgStdenv` and pass `checkPhase`

### Rung 2: C host plus `.cu` files (`pkgs.ucc` with `enableCuda = true`)

- [x] PTX 8.0 emission for templated `__global__`/`__device__` kernels, verified with `ptxas`
- [x] `.nv_fatbin` and `.nvFatBinSegment` (`SHF_ALLOC | SHF_WRITE | SHF_GNU_RETAIN`) verified with `cuobjdump`
- [x] `nvcc` flag parsing and `nvcc --version` / `-v` persona verified against real CMake 3.28 (`gpucc-driver`)
- [x] `kernel<<<grid, block, smem, stream>>>` `cudart` launch stubs, per-TU `STB_LOCAL` `.init_array` fatbin registration (`__cudaRegisterFatBinary`/`Function`/`Var`), `__shared__` (static + `extern`), `__constant__`, warp shuffles, atomics, inline PTX, and live GB10 execution (`fb435c8`)
- [ ] Expose `nvcc` multi-call binary persona from `gpucc-ng`
- [ ] Compile against real `cuda_cudart` / CCCL headers through `gpucc-preproc` -> `gpucc-ir`
- [ ] Build `pkgs.ucc` (`enableCuda = true`) with native `gpuccNgStdenv`

### Rung 3a: C++17 with heavy CUDA templates (`cudaPackages.cutlass`, CuTe)

- [x] Clean-room C++17/20 frontend merged (`b45eaff`): CuTe-style two-way partial template specialization, `constexpr` evaluator, `if constexpr`, variadic fold expressions, lambdas, deterministic Euler-tour RAII, `sret`, and `nm`/`c++filt`-verified Itanium `_Z...` mangling
- [x] Preprocess real CUDA 13.5 CCCL `<cuda/std/cstdint>` and `<cuda/std/type_traits>` (`gpucc-preproc`)
- [ ] 1–16B trivially-copyable struct return in registers, NRVO, full-expression temporary destruction (active Carbon track)
- [ ] Unify CUDA `<<<...>>>` / `__shared__` / `__constant__` / inline PTX into the C++17 template frontend (active Carbon track)
- [ ] `libstdc++` type-trait builtins and compiling real `libstdc++` + CUTLASS headers

### Rung 3b: C++17 with relocatable device code (`cudaPackages.nccl`)

- [x] `__nv_relfatbin` + `__nv_module_id` packaging and multi-TU `-fgpu-rdc` `nvlink` device linking verified live on GB10 (`fb435c8`)
- [x] `-shared` output with `DT_SONAME`, GNU `--version-script` (`NCCL_2.0`), and `STB_LOCAL` demotion (`gpucc-ld`)
- [x] Standalone DWARF `.eh_frame`, `.eh_frame_hdr`, and Itanium LSDA unwinder tables (`gpucc-ehframe`)
- [ ] Wire `.eh_frame` + `.eh_frame_hdr` (`PT_GNU_EH_FRAME`) into `gpucc-ir` and `gpucc-ld`, plus C++ `try`/`catch`/`throw`, inheritance/vtables/RTTI
- [ ] Everything unchecked in Rungs 1 to 3a

### Rung 3c: Large C++17 with CPU dispatch, vendored asm, and optional CUDA (`opencv4`)

Staged: CPU-only minimal (`core`, `imgproc`, `imgcodecs`; no `dnn`, CUDA, Python, FFmpeg, GStreamer, IPP),
then `dnn` (protobuf, flatbuffers), then the CUDA contrib modules (`cudaarithm`, `cudafilters`, NPP).

- [x] `--version-script` and `TLSDESC` / `gnu2` `TLSDESC` on `-shared` `.so` outputs (`gpucc-ld`)
- [x] Core AArch64 / x86-64 GNU assembler (`gpucc-as`; SIMD assembly mnemonics still needed for vendored NEON/SSE `.S` files)
- [ ] SIMD vector IR (`V128`) and clean-room `<arm_neon.h>` / `<immintrin.h>` builtins for OpenCV universal intrinsics (active Carbon track)
- [ ] Per-TU CPU-dispatch ISA flags (`-mavx2`, `-mavx512*`, `-march=armv8.x+sve`) wired through codegen
- [ ] `--whole-archive`, `--exclude-libs`, `-Bsymbolic-functions`, `--eh-frame-hdr` in `gpucc-ld` (active Carbon track)
- [ ] Heavy C++17 templates (`cv::Mat_<T>`, `cv::Vec<T, n>`, `parallel_for_`), RTTI, vtables, exceptions, and real `libstdc++` headers
- [ ] Precompiled-header flags accepted (`-include` / `-Winvalid-pch`) or cleanly bypassed
- [ ] Templated `.cu` plus NPP/cuBLAS linking for CUDA modules

### Rung 4: C++20, `pybind11`, multi-gigabyte DSOs (`python3Packages.torch`)

- [x] `.nv_fatbin` placed after `.bss` (`--fatbin-after-bss`)
- [x] AArch64 fixed-point range-extension veneers (pre- and post-section islands)
- [x] `PT_GNU_STACK = PF_R | PF_W` (no executable stack)
- [x] `--as-needed`, `--push-state`, `--pop-state`, `-z now`
- [x] GNU `--version-script`, `.symver` + `.gnu.version_r`, AArch64 `TLSDESC`, and x86-64 `gnu2` `TLSDESC` (`gpucc-ld`)
- [x] `nvcc` persona text for `CMAKE_CUDA_COMPILER_ID=NVIDIA` (`gpucc-driver`)
- [ ] `--eh-frame-hdr` (`PT_GNU_EH_FRAME`), `--whole-archive`, `--exclude-libs`, `-Bsymbolic`, `--build-id` in `gpucc-ld` (active Carbon track), plus `--symbol-ordering-file`
- [ ] SIMD vector types & intrinsics (`<immintrin.h>`, `<arm_neon.h>`, `<arm_sve.h>`), OpenMP (`-fopenmp`)
- [ ] Full C++20 (`concepts`/`requires`, coroutines/ranges where used) + unmodified `libstdc++` headers + cross-DSO RTTI/exceptions for `pybind11`
- [ ] Extended device lambdas (`--expt-extended-lambda`), `__launch_bounds__` codegen, Hopper/Blackwell Tensor Core inline-PTX constraint tiers
- [ ] Everything unchecked above

---

## 6. Verification process and current test status

1. **Independent adversarial red-team audits**: Every subsystem goes through an independent adversarial
   review that writes failing reproducers before fixing defects — recorded across `gpucc-vk` (`43496e9`),
   `gpucc-ld` (`c70686c`, `1c16dd1`, `170e553`), `gpucc-preproc` (`d51f48a`), `gpucc-ir` C99 (`fad8603`),
   `gpucc-ir` CUDA runtime ABI (`2c6a89b`), `gpucc-ir` clean-room C++17 (`7898a3a`), and `gpucc-as`
   (`2f1dc30`, 8 differential assembler bugs caught and fixed before merge).
2. **Three mandatory merge gates on `wip/next-gen-algebraic-nix`**:
   - **Gate A (Host + GPU + Differential Toolchains)**: `RUSTFLAGS="-D warnings" cargo test --workspace`
     with `spirv-val`, Khronos `VK_LAYER_KHRONOS_validation`, NVIDIA GB10 Vulkan 1.4 + Mesa `lavapipe`,
     `ptxas`/`nvlink`/`cuobjdump`/`libcudart.so` 13.5, `gcc`/`g++`/GNU `as`/`ld`, and `qemu-x86_64` —
     **0 warnings, 0 failures** across all 9 crates (`336` `#[test]` functions; 2 CMake integration
     tests marked `#[ignore]` and passing under `--ignored`).
   - **Gate B (Minimal-`PATH` Pure-Sandbox Simulation)**: `GPUCC_PURE_SANDBOX=1` with `PATH` restricted
     strictly to `cargo` and `rustc` — **0 failures, 0 panics** (tests requiring absent host tools or
     FHS `/lib/ld-linux-aarch64.so.1` print `[SKIP]` after running all pure-Rust ELF/PTX/algebraic checks).
   - **Gate C (Pure Nix Sandbox Derivation)**: `nix build --no-update-lock-file -L .#gpucc-proto`
     (`doCheck = true`, `allowUnfree = false`, Mesa `lavapipe` Vulkan 1.4 + `spirv-val` + sandbox GCC/g++) —
     **builds and passes `checkPhase` cleanly**.

---

## 7. Deferred research directions

Not scheduled ahead of the Nixpkgs graduation ladder:

- GPU e-graphs / relational equality saturation (`gdlog`-style) for device-side optimization.
- Per-TU Nix build-graph scheduling (`nix-tujob` integration) paired with zero-`.o` `SealedMemfd` linking.
- Parallel DWARF v5 debug-info (`-g`) emission.
- Additional target ISAs and object formats (`riscv64`, `amdgcn`, WebAssembly, Mach-O).
