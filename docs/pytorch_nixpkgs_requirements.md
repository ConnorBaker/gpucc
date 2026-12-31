# Empirical Specification: Building & Linking `python3Packages.torch` in Nixpkgs with Next-Gen `gpucc` & `gpucc-ld`

This document records the source- and binary-verified compiler, CUDA, CMake, and dynamic-linker requirements for building PyTorch (`python3Packages.torch`) in Nixpkgs, audited directly against:
- Local Nixpkgs (`pkgs/development/python-modules/torch/source/default.nix`, `pkgs/development/cuda-modules/{backendStdenv,packages/cuda_nvcc,packages/setupCudaHook,packages/nccl.nix}`, `pkgs/by-name/{uc/ucx,uc/ucc,ma/magma}`),
- Local PyTorch source checkout (`~/Packages/pytorch-aoti-noexecstack`), and
- Built `x86_64-linux` and `aarch64-linux` `python3.14-torch-2.15.0-lib` ELF binaries in `/nix/store`.

This is a requirements inventory. It says what a toolchain must do, not what `gpucc` does. The audit inputs above were not re-checked in the 2026-12-31 documentation refresh. For how far the `proto/` implementation is from each requirement, see [§6](#6-implementation-status-against-these-requirements) and [`docs/roadmap_and_status.md`](./roadmap_and_status.md).

---

## 1. Nixpkgs Build-Graph & Graduation Ladder

| Rung | Nixpkgs Target(s) | Language & Toolchain Profile |
| :--- | :--- | :--- |
| **1. Pure C Systems/RDMA** | `zlib`, `numactl`, `hwloc`, `rdma-core`, `ucx` (`--disable-perftest`, even with `enableCuda = true`), `ucc` (`enableCuda = false`), plus PyTorch in-tree `libsleef.a` (67 `.c`), `libcpuinfo.a` (57 `.c`), `libpthreadpool.a` (7 `.c`), `libpytorch_qnnpack.a`, `libtensorpipe_uv.a`, `libmimalloc.a` (34 `.c`, `-ftls-model=initial-exec`), `libkleidiai.a` (227 `.c` + 174 `.S` on `aarch64`) | C99 / C11 / GNU17 (`-std=c17`), inline asm, `.S` assembly, Autotools / CMake / Ninja `.d` depfiles |
| **2. Pure C Host + Small `.cu` Set** | `ucc` (`enableCuda = true`: 232 `.c` + 9 `.cu`), full `ucx` (328 `.c` + 2 `.cc` + 1 `.cu` in `ucx_perftest`) | C11 host + `cccl` templated `.cu` kernels (`-rdc=false`) |
| **3a. Standalone C++17 + Heavy CUDA Templates (`CUTLASS` / CuTe)** | `cudaPackages.cutlass` (`v4.9.0`, `CUTLASS_UNITY_BUILD_ENABLED=OFF`: CuTe `cute::Layout` / `cute::Tensor` unit tests & `00_basic_gemm`) | Minimal host dependency graph (`cuda_cudart` + CCCL/C++17), intense `constexpr` integer-tuple recursion, partial class specialization, variadic fold expressions, inline PTX, and non-unity multi-TU template deduplication |
| **3b. C++17 + `cccl` + CUDA `-rdc=true`** | `cudaPackages.nccl` (`libnccl.so.2`: 0 `.c`, 231 `.cc`/`.cpp`, Python-generated templated collective specializations), `libtorch_nvshmem.so` (`libnvshmem_device.a`) | `-std=c++17`/`20`, `cccl`, multi-TU relocatable device linking (`__nv_relfatbin` + `__nv_module_id` + `nvlink`) |
| **4. Full C++20 + `pybind11` + Multi-GB DSOs** | `python3Packages.torch` (`libc10.so`, `libc10_cuda.so`, `libtorch_cpu.so`, `libtorch_cuda.so`, `libtorch_cuda_linalg.so`, `libtorch_python.so`, vendored `protobuf`, `onnx`, `oneDNN`, `fbgemm`/`asmjit`, `kineto`, `gloo`, `flash-attention`, `CUTLASS`) | `-std=c++20` (`CMAKE_CXX_STANDARD=20`, `CMAKE_CUDA_STANDARD=20`), OpenMP, x86 AVX-512 / ARM SVE, `--expt-extended-lambda`, `--expt-relaxed-constexpr`, multi-arch fatbins (`sm_75`..`sm_121a`) |

---

## 2. Nixpkgs `backendStdenv` & CMake Compiler-ID Contract

1. **Host C/C++ Identification (`CMAKE_C_COMPILER_ID` / `CMAKE_CXX_COMPILER_ID`)**:
   - Must impersonate **`"Clang"` (`>= 18`, accepting `-fclang-abi-compat=17`)** or **`"GNU"` (`>= 13`)**, and link **`libstdc++`** (`cuda_nvcc/package.nix` asserts `backendStdenv.cc.libcxx == null` on `x86_64-linux`).
   - Reporting a custom compiler ID string silently disables SIMD/optimization flags or triggers `#error` across `third_party/sleef/Configure.cmake:193`, `third_party/ideep/mkl-dnn/cmake/platform.cmake:355`, `third_party/fbgemm/external/asmjit/CMakeLists.txt:237`, and CUDA's `crt/host_config.h`.
2. **CUDA Driver Identification (`CMAKE_CUDA_COMPILER_ID = "NVIDIA"`)**:
   - **Critical Nixpkgs Split-Store Trap**: CMake's `"Clang"` CUDA compiler-ID path assumes a monolithic CUDA root (`${TOOLKIT_ROOT}/include/cuda_runtime.h`). Because Nixpkgs splits `cuda_nvcc`, `cuda_cudart`, and `cccl` across separate `/nix/store` derivations (`setup-cuda-hook.sh`), CMake's `"Clang"` CUDA path aborts immediately.
   - Therefore, the CUDA driver frontend (`gpucc-nvcc`; no such binary exists yet, see §6) must satisfy CMake's `"NVIDIA"` (`nvcc`) contract:
     - `--version` matching `"nvcc: ... Cuda compiler driver ... release X.Y, VX.Y.Z"` (`CUDA_VERSION >= 12.6`);
     - Predefining `__CUDACC__`, `__NVCC__`, `__CUDACC_VER_MAJOR__`, `__CUDACC_VER_MINOR__`, `__CUDACC_VER_BUILD__` (required by CCCL `cuda/std/__cccl/compiler.h`);
     - Accepting `-Xfatbin -compress-all`, `-Xcudafe --diag_suppress=...`, `-Xcompiler[=]flag`, `-gencode[=]arch=compute_XX,code=sm_XX` (including `sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`, `sm_121a`), `--expt-relaxed-constexpr`, `--expt-extended-lambda`, and `-rdc=true|false`.
3. **Mandatory Configure Probes**:
   - `x86_64-linux` (`FindAVX.cmake`): `<immintrin.h>` with `-mavx`, `-mavx2 -mfma -mf16c`, and `-mavx512f -mavx512dq -mavx512vl -mavx512bw -mavx512bf16 -mfma`.
   - `aarch64-linux` (`FindARM.cmake`): `<arm_neon.h>` + `<arm_sve.h>` with `-march=armv8-a+sve+bf16 -msve-vector-bits=256` (hard `FATAL_ERROR` in PyTorch if SVE probe fails without `BUILD_IGNORE_SVE_UNAVAILABLE`).
   - OpenMP (`FindOpenMP.cmake`): `-fopenmp` compatible with `libgomp` / `libomp`.

---

## 3. C++20, `libstdc++` Type-Trait, Atomic & Builtin Inventory

### 3.1 Unconditional `libstdc++` 14–16 Intrinsics (No Template Fallback)
- **Type traits**: `__is_abstract`, `__is_aggregate`, `__is_assignable`, `__is_base_of`, `__is_class`, `__is_constructible`, `__is_empty`, `__is_enum`, `__is_final`, `__is_literal_type`, `__is_nothrow_assignable`, `__is_nothrow_constructible`, `__is_pod`, `__is_polymorphic`, `__is_standard_layout`, `__is_trivial`, `__is_trivially_assignable`, `__is_trivially_constructible`, `__is_trivially_copyable`, `__is_union`, `__has_trivial_destructor`, `__has_virtual_destructor`, `__underlying_type`, `__builtin_is_virtual_base_of`.
- **Pack expansion (`bits/utility.h`)**: Either `__make_integer_seq<Seq, T, N>` or `__integer_pack(N)` (plus fast-path `__type_pack_element`, `__is_same`, `__remove_cvref`, `__decay`).

### 3.2 Language, Atomic & Builtin Surface
- **C++20**: Concepts & `requires`-expressions (including FP atomic concept checks in `bits/atomic_base.h`), `<ranges>`, `<bit>`, `<coroutine>`, `<source_location>`, `<compare>` (`<=>`), `constinit thread_local`, `[[no_unique_address]]`, structural class NTTPs.
- **Atomics**: Full `__atomic_{load,store,exchange,compare_exchange,fetch_add,fetch_sub,fetch_and,fetch_or,fetch_xor,add_fetch,...}[_n]` + fences + lock-free queries across 1/2/4/8/16B (`libatomic`).
- **High-frequency builtins**: `__builtin_assume_aligned` (172 sites in ATen vec), `__builtin_expect`, `__builtin_unreachable`, `__builtin_trap`, `__builtin_prefetch`, `__builtin_constant_p`, `__builtin_is_constant_evaluated`, `__builtin_bit_cast`, `__builtin_clz*`/`ctz*`/`popcount*`/`bswap*`, `__builtin_{add,sub,mul}_overflow`, FP classification (`__builtin_isnan`, `__builtin_isfinite`, `__builtin_signbit`, `__builtin_fabs*`, `__builtin_copysign*`), `__builtin_shufflevector`/`__builtin_convertvector`, `__COUNTER__`, namespace-level `visibility("hidden")`, and lambda `always_inline`.

---

## 4. CUDA `.cu` & Inline-PTX Requirements

1. **Extended Device Lambdas (`--expt-extended-lambda`)**: 86+ `__device__` and `__host__ __device__` lambdas across ATen (`Loops.cuh`, `GPUKernel.cuh`, `Reduce.cuh`, `Sorting*.cu`) and CUTLASS/CuTe, passing host-instantiated closure types as template arguments to `__global__` kernels with by-value struct/array captures.
2. **Relaxed `constexpr` (`--expt-relaxed-constexpr`)**: Cross-space `constexpr` calls (`std::numeric_limits`, `std::tuple`/`array`, Eigen, CuTe stride algebra).
3. **Execution & Memory**: `__launch_bounds__(max_threads, min_blocks)` (224 sites, often `__CUDA_ARCH__`-dependent expressions), `__grid_constant__` (18 sites for TMA `CUtensorMap`), `__shared__` (987 sites), `extern __shared__` unsized dynamic shared memory (199 sites), `__constant__` (14 sites, `__cudaRegisterVar`), `-rdc=false` (`libtorch_cuda.so`, `libtorch_cuda_linalg.so`) and `-rdc=true` (`libtorch_nvshmem.so`).
4. **Inline PTX (`asm volatile`)**:
   - Constraints: `"r"`, `"+r"`, `"=r"`, `"l"`, `"=l"`, `"+f"`, `"=f"`, `"f"`, `"=h"`, `"h"`, `"=d"`, `"d"`, `"n"`, `"C"`, `"memory"`, vector tuples `{%0, %1, %2, %3}`, sink `_`, predicate `@p`, `%%globaltimer` / `%laneid`.
   - Architecture tiers:
     - **Baseline (`sm_75+`)**: `lop3.b32`, `prmt.b32`, `dp4a`, `fma.rn.f16x2`, `ld.global.acquire.gpu`, `st.global.release.gpu`, `bar.sync`/`arrive`, `nanosleep.u32`.
     - **Ampere/Ada (`sm_80`/`sm_89`)**: `cp.async.{ca,cg,commit_group,wait_group,wait_all}`, `ldmatrix.sync.aligned`, `mma.sync.aligned`, FP8 `cvt.rn.*.{e4m3x2,e5m2x2}`.
     - **Hopper (`sm_90a`)**: `mbarrier.{init,arrive.expect_tx,try_wait.parity}.shared::cta.b64`, `cp.async.bulk.shared::cta.global`, `wgmma.{fence,mma_async,commit_group,wait_group}.sync.aligned`.
     - **Blackwell (`sm_100a`..`sm_121a`)**: `tcgen05.{alloc,dealloc,ld,st,mma,fence,wait,cp}.sync.aligned.*`.

---

## 5. Binary-Verified `gpucc-ld` Dynamic-Linker Requirements

Verified via `readelf -SW -d -lW -rW` on `/nix/store/*-python3.14-torch-2.15.0*-lib`:

1. **Massive DSO Scale**:
   - `libtorch_cpu.so`: **276–290 MiB**, `.text` = **147.6 MiB (`x86_64`) / 151.34 MiB (`aarch64`, `0x9757438`)**, `.eh_frame` + `.gcc_except_table` = **15–17.3 MiB** (+ `2.0 MiB` `.eh_frame_hdr`), `314K+` `RELATIVE` + `68K` `ABS64` + `20.4K` `JUMP_SLOT` + `548–698` `TLSDESC` relocations.
   - `libtorch_cuda.so`: **240 MiB** (1-arch) to **1.2–2.5+ GiB** (multi-arch), `.text` = **53–61 MiB**, `.nv_fatbin` = **63–77 MiB** (1-arch) to **0.8–2.2+ GiB** (multi-arch).
2. **Solving GNU `ld`'s `>2 GiB` `.nv_fatbin` Overflow Bug**:
   - Binary inspection confirms GNU `ld` places `[12] .nv_fatbin` (`0x04b7f400`) **between** `[9] .text` (`0x00d50400`) and `[22] .got` (`0x09f2e710`) / `[25] .bss` (`0x09fc0720`). When multi-arch `.nv_fatbin` exceeds ~1.9 GiB, `.got`, `.data`, `.bss`, and `.eh_frame` are pushed `> 2^31 - 1` bytes past `.text`, overflowing 32-bit `R_X86_64_PC32`, `GOTPCRELX`, and `.eh_frame` `sdata4` relocations.
   - **`gpucc-ld` Rule**: Always place `.nv_fatbin` and `SHF_X86_64_LARGE` (`.lrodata`, `.ldata`, `.lbss`) in a trailing high-VMA `PT_LOAD` segment **after `.bss`** (keeping `.text`..`.bss` within `<350 MiB`), and reference `.nv_fatbin` exclusively via 64-bit pointers in `.nvFatBinSegment`.
3. **Mandatory AArch64 Range-Extension Veneers**:
   - Because `libtorch_cpu.so` `.text` is **151.34 MiB > 128 MiB** (`R_AARCH64_CALL26` / `JUMP26` `±128 MiB` limit), `gpucc-ld` must insert `ADRP x16 + ADD x16 + BR x16` veneers at `<= 32 MiB` intervals (`--stub-group-size=0x2000000`).
4. **Positional COMDAT Precedence (Preventing AVX-512 `SIGILL`)**:
   - `caffe2/CMakeLists.txt:793-832` links baseline `.cpp.o` before `*AVX2.cpp.o` and `*AVX512.cpp.o`; COMDAT/weak resolution **must** deterministically select the lowest CLI positional `obj_id` so non-inlined weak helpers never resolve to an AVX-512 copy.
5. **Required Linker Semantics**:
   - Stateful `--push-state`/`--pop-state` + `--as-needed`/`--no-as-needed` (required by `libtorch.so` wrapper), `--whole-archive`/`--no-whole-archive` (required by `libcpuinfo.a` and `libonnx.a` static `.init_array` operator registration), `--exclude-libs,ALL`, `--version-script` (`libprotobuf.map`) + `.gnu.version`/`.gnu.version_r` consumption, `--symbol-ordering-file` (`CMAKE_LINKER_TYPE=LLD` on AArch64), GNU2 `TLSDESC` + Initial-Exec `TPOFF64`/`TLS_TPREL64` (`DF_STATIC_TLS` for `mimalloc`), CIE-deduplicated `.eh_frame` + binary-searchable `PT_GNU_EH_FRAME` (`.eh_frame_hdr`) + exported weak `_ZTI*`/`_ZTS*`/`_ZTV*` RTTI for cross-DSO `pybind11` exceptions, `patchelf`-clean `PT_DYNAMIC`/`DT_RUNPATH` (`$ORIGIN`), and `PT_GNU_STACK = PF_R | PF_W` (`pytorch-aoti-noexecstack` / glibc 2.41+ `dlopen`).

---

## 6. Implementation Status Against These Requirements

State of `proto/` at `5e8a91b` (2026-12-31). "Tested" means a test in `proto/*/tests` or the Nix graduation suite covers it. No rung of the ladder in §1 has been attempted against the real Nixpkgs package. The per-rung checklist is in [`docs/roadmap_and_status.md` §5](./roadmap_and_status.md#5-five-rung-nixpkgs-graduation-ladder).

| Requirement | Status | Detail |
| :--- | :--- | :--- |
| §1 rung 1: C99/C11/GNU17, inline asm, `.S`, depfiles | Partial | Depfiles are tested. The Clang bridge compiles a C subset (no `double`, no mutable globals, no function pointers, no `goto`). The native front end has no preprocessor wired in and lacks bit-fields, attributes, designated initializers, and `va_list`. No `.S` and no inline assembly. `-ftls-model=` is recorded by the CLI parser but no code generator acts on it (`__thread` is rejected by the native front end); `gpucc-ld` links TLS local-exec and initial-exec. |
| §2.1 host compiler identification | Partial | `gpucc-clang-bridge` answers `--version`, `-v`, `-dumpmachine`, and `-dumpversion` as a GCC 13.3.0-compatible driver and links `libstdc++` through the system `g++`. Tested with hand-written probes, not by running CMake against it. |
| §2.2 `CMAKE_CUDA_COMPILER_ID = "NVIDIA"` | Partial | `gpucc-driver` produces `nvcc --version` / `-v` text that real CMake modules accept (two `#[ignore]`d tests) and parses the listed `-X…`, `-gencode`, `--expt-*`, and `-rdc` flags. No binary answers as `nvcc`. `gpucc-preproc` predefines the `__CUDACC*` and `__NVCC__` macros, but no compiler uses `gpucc-preproc`. |
| §2.3 SIMD and OpenMP configure probes | Not started | No vector types, no `<immintrin.h>` / `<arm_neon.h>` / `<arm_sve.h>` support in a code-generating path, no `-fopenmp`. |
| §3.1 `libstdc++` type-trait intrinsics | Delegated | In the bridge path Clang evaluates them during parsing. The native front end has none. |
| §3.2 C++20 language, atomics, builtins | Partial | Bridge: a subset (templates, partial specialization, `if constexpr`, lambdas); concepts and the listed library headers are untested; destructors, virtual dispatch, and inheritance layout are miscompiled. Native front end: `__builtin_expect`, `clz`/`ctz`/`popcount`/`bswap`, and a few `__atomic_*` / `__sync_*` operations only. |
| §4.1, §4.2 extended lambdas, relaxed `constexpr` | Not started | Flags are parsed by `gpucc-driver` and have no effect. |
| §4.3 `__launch_bounds__`, `__shared__`, `__constant__`, RDC | Not started | Only `threadIdx`, `blockIdx`, `blockDim`, and `gridDim.x` are lowered. `-rdc=true` selects the `__nv_relfatbin` + `__nv_module_id` container layout; no device linking. Work on shared memory, atomics, and launch stubs is on an unmerged branch. |
| §4.4 inline PTX | Not started | On an unmerged branch. |
| §5.2 `.nv_fatbin` after `.bss` | Done, opt-in | `gpucc-ld --fatbin-after-bss`. It is not the default, and there is no `SHF_X86_64_LARGE` handling. |
| §5.3 AArch64 veneers | Done | Fixed-point veneer insertion, tested live on AArch64. The option is `--veneer-range`, not `--stub-group-size`. |
| §5.4 positional COMDAT / weak precedence | Done for weak symbols | Ties between weak definitions resolve to the lowest input index (`obj_id`), independent of thread count; the resolution lattice is tested for permutation invariance. Not tested against the PyTorch AVX-512 link order. |
| §5.5 `--push-state` / `--pop-state`, `--as-needed` | Done | Tested. |
| §5.5 `--whole-archive`, `--exclude-libs`, `--version-script`, `--symbol-ordering-file` | Not started | Rejected as unrecognized options. Version scripts are an in-flight track. `.gnu.version` in input shared objects is read only to skip hidden versions. |
| §5.5 `TLSDESC` | Not started | In-flight track. |
| §5.5 initial-exec TLS | Done | `TPOFF64` / `TLS_TPREL64` with `DF_STATIC_TLS` semantics are tested live on AArch64 only. |
| §5.5 `.eh_frame` CIE deduplication, `.eh_frame_hdr` | Not started | `.eh_frame` is copied through. In-flight track. |
| §5.5 RTTI export for cross-DSO exceptions | Not started | No exception or RTTI support in either front end. |
| §5.5 `DT_RUNPATH`, `PT_GNU_STACK = RW` | Done | `-rpath` writes `DT_RUNPATH`; `PT_GNU_STACK` is always `RW`. `patchelf` compatibility has not been tested. |
| §5.1 DSO scale (hundreds of MiB, multi-GiB fatbins) | Untested | No link of that size has been run. |
