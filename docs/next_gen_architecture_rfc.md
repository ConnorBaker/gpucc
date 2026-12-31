# RFC-0001: Next-Generation `gpucc` Architecture (`gpucc` v2)
## Algebraic Data-Parallel Compilation over Portable Columnar Multi-Level IR ("Flat-MLIR")

- **Status**: Draft / Proposed Architecture Baseline. This is a design document. The `proto/` workspace implements part of it and diverges from it in the ways listed under [Implementation divergences from this RFC](#implementation-divergences-from-this-rfc). For what is implemented, see [`docs/roadmap_and_status.md`](./roadmap_and_status.md).
- **Date**: December 31, 2026
- **Target Scope**: Unified C11/C23, C++17/20, and CUDA (`.cu`) Compiler, Data-Parallel Linker (`gpucc-ld`), Resident Micro-Batch Daemon, and Hermetic Nixpkgs `stdenv` Toolchain
- **Reference Hardware** (design targets; at `5e8a91b` the `proto/` implementation has been run only on the first one):
  - `aarch64-linux` + NVIDIA GB10 Blackwell (`sm_121`, NVIDIA DGX Spark, Grace ARM64 CPU + Unified LPDDR5x Memory)
  - `x86_64-linux` + NVIDIA GeForce RTX 3090 / 4090 / 5090 (`sm_86`–`sm_120`), AMD RDNA 3/4, Intel Xe2
  - `aarch64-darwin` (Apple M-series via LunarG `KosmicKrisp` Vulkan 1.4) & Deterministic GPU-less Nix Build Sandboxes

---

## Implementation divergences from this RFC

Checked against `proto/` at `5e8a91b` (2026-12-31). The rest of this RFC is kept as the design
record; where it and this list disagree about what exists today, this list is right. Sections not
mentioned here may still describe work that has not been started. The status document has the
full inventory.

| Topic | This RFC says | `proto/` at `5e8a91b` |
|---|---|---|
| Vulkan bindings | `ash` (§7.4, Phase 2) | Hand-written bindings loaded with `dlopen("libvulkan.so.1")` in `gpucc-vk/src/ffi.rs`. No external crate anywhere in the workspace. |
| GPU kernels | Rust monoids from a shared `#![no_std]` `gpucc-algebra` crate compiled to SPIR-V with `rust-gpu` / SPIR-T / CubeCL (§2.3) | A hand-written binary SPIR-V 1.6 emitter (`gpucc-vk/src/spirv_emit.rs`) for twelve scan kernels (four monoids, three stages). The CPU versions are separate Rust code. Agreement between the two is checked by tests, not guaranteed by shared source. |
| Scan algorithm | Decoupled look-back with subgroup operations (§2.1, §2.2) | Three-stage tiled scan (block scan, spine extract, spine propagate). The emitted kernels use no subgroup instructions. |
| CPU parallelism | `rayon` plus `core::simd` / AVX-512 / NEON / SVE2, bounded by `$NIX_BUILD_CORES` (§2.3, §7.1) | `std::thread::scope`, sized by `available_parallelism()`. No explicit SIMD. `NIX_BUILD_CORES` is not read. |
| Hardware abstraction | `gpucc-hal` with a `ComputeEngine` offering scans, segmented scans, radix sort, compaction, and joins on GPU or CPU (§2.3) | No `gpucc-hal` and no `gpucc-algebra` crate. `gpucc_ir::algebra::ComputeBackend` has CPU implementations only. `gpucc-vk` defines its own `Monoid` trait and implements prefix scans only. |
| Where passes run | Lexing, parsing, semantic analysis, code generation, and linking as GPU kernels over VRAM arenas (§3, §4, §6) | Every compiler and linker pass runs on CPU threads. The Vulkan engine is exercised by its own tests and by `gpucc-ng --vk-accel`, which discards the result. Bit-identical GPU and CPU *scan results* are tested; bit-identical ELF output between the two modes (§7.1) cannot be tested because there is no GPU mode. |
| IR and optimization | Columnar `tok`/`hir`/`mir`/`lir` dialects; `-O2` pipeline with `mem2reg`, GVN, SROA, SCCP, inlining (§4) | `gpucc-ir` has an HIR and a MIR as ordinary Rust data structures, liveness-driven register allocation, and a few peepholes. No optimization pipeline. |
| C and C++ front end | One native algebraic front end for C11/C23 and C++20 (§3, §4) | Two front ends. The native one handles a C subset with simple templates and does not preprocess. C++ goes through `gpucc-clang-bridge`, which runs Clang and lowers its JSON AST for a subset of the language. A clean-room C++17 front end exists only on an unmerged branch. |
| Preprocessor | GPU relational macro expansion inside the compile wave (§3.6) | `gpucc-preproc`, a CPU library with tests. No compiler calls it yet. |
| Content hashing | `XXH3_128` for the VFS, `xxh3_64` module ids, XXH3 symbol-name hashes, SipHash for ICF, BLAKE3 / SHA-256 build ids (§5.4, §6.1 to §6.3, §7.2) | `gpucc-driver`: SipHash-1-3 with 128-bit output and a fixed key, for the VFS and for `__nv_module_id`. `gpucc-ld`: its own 128-bit mixing hasher (`Hasher128`) for symbol names and ICF. No build id is written. |
| Identical code folding | Three Merkle rounds with a VRAM digest map (§6.2) | Rounds repeat on CPU until the partition stops refining, with the eight-hop single-callee lookahead. Folding is skipped if it does not converge. |
| PTX to cubin | In-process `dlopen("libnvptxcompiler.so")` selected by `GPUCC_NVPTX_PLUGIN` (§5.2) | The external `ptxas` program, run as a subprocess when `--ptxas` or `PTXAS` names it. Without it the fatbin carries PTX text only. `GPUCC_NVPTX_PLUGIN` does not exist. |
| Relocatable device code | In-VRAM cross-TU device merge; `dlopen("libnvJitLink.so")` (§5.4) | Not implemented. `-fgpu-rdc` selects the `__nv_relfatbin` container layout only. Neither `nvlink` nor nvJitLink is invoked. |
| Kernel launch | Synthesized launch stubs and `.init_array` registration (§5.3) | Not on this branch. `kernel<<<...>>>` is a no-op in the Clang bridge and a syntax error in the native front end. An implementation is on an unmerged branch. |
| Linker output | `.eh_frame_hdr`, build id, `-z execstack` opt-out (§6.3) | `.eh_frame` is copied through and no `.eh_frame_hdr` is produced. `--build-id` is accepted and ignored. `PT_GNU_STACK` is always `RW`; there is no `-z execstack`. |
| Daemon | Per-derivation daemon started on first use, a thin client, and a native `gpucc-cc-wrapper` replacing the Bash `cc-wrapper` (§7.2) | `CoalescerServer` and `CoalescerClient` exist as library types in `gpucc-driver` with tests. No binary starts a daemon. The Nix wrapper is the standard `wrapCCWith` script. |
| Nix `stdenv` | `gpuccStdenv` compiling and linking with the new toolchain (§7) | The next-gen `stdenv` is `gpuccNgStdenv`. It parses with Clang, generates code with `gpucc-ir`, and links with the system `gcc` and `ld`. `gpuccStdenv` is the v1 toolchain. |
| Licensing | All Rust code `MIT OR Apache-2.0` (§7.4) | `gpucc-driver`, `gpucc-ir`, and `gpucc-ld` declare `MIT`; the other four declare `MIT OR Apache-2.0`. |
| Performance figures | Throughput and speed-up numbers for the v2 design | None has a recorded measurement for `proto/` in a commit message or an optimized test run. Treat them as targets. Figures for v1 describe v1. |
| Code size | About 17,500 lines of Rust in total (§7.4) | 58,130 lines under `proto/*/src` and 22,104 lines of tests, with much of the design still unimplemented. |
| Code listings | `#[derive(Pod, Zeroable)]` on schema structs | Sketches. With no external crates there is no `bytemuck`; `gpucc-vk` has its own `BdaPod` marker trait. |

---

## Table of Contents

1. [Executive Summary & Technical Audit of `gpucc` v1](#1-executive-summary--technical-audit-of-gpucc-v1)
2. [Portable Implementation Stack & Hardware Abstraction](#2-portable-implementation-stack--hardware-abstraction)
3. [Algebraic Compilation Engine (Formal Monoids, Semirings & Complexity Bounds)](#3-algebraic-compilation-engine-formal-monoids-semirings--complexity-bounds)
4. [Columnar Multi-Level Dialect Schemas ("Flat-MLIR")](#4-columnar-multi-level-dialect-schemas-flat-mlir)
5. [CUDA (`.cu`) Single-Source Compilation & Device Linking](#5-cuda-cu-single-source-compilation--device-linking)
6. [Data-Parallel Algebraic Linker (`gpucc-ld`) & Zero-`.o` Fusion](#6-data-parallel-algebraic-linker-gpucc-ld--zero-o-fusion)
7. [Nix Packaging, Nixpkgs `stdenv` Integration & Staged Roadmap to PyTorch](#7-nix-packaging-nixpkgs-stdenv-integration--staged-roadmap-to-pytorch)

---

## 1. Executive Summary & Technical Audit of `gpucc` v1

`gpucc` v1 proved a landmark thesis: batch compilation of real-world systems C code—including all 1,648 translation units (1.46M LOC) of an SMP Linux 6.12.6 kernel—can execute end-to-end on a GPU in **567 ms** (514.8 ms GPU compute on an RTX 3090), achieving a **49x compile-time speedup** over 32-thread `gcc -O2`.

However, `gpucc` v1 achieved this milestone as a specialized research artifact tightly coupled to **C99/GNU-C inputs**, **CUDA-only host/device execution**, and **x86-64-only code generation**. Scaling `gpucc` into a general-purpose, maintainable production compiler capable of serving as a drop-in Nixpkgs `stdenv` alternative—and ultimately compiling modern C++20 + CUDA codebases such as **PyTorch (`python3Packages.torch`)** on heterogeneous hosts like our **NVIDIA DGX Spark (`aarch64-linux` Grace ARM64 CPU + NVIDIA GB10 `sm_121` Blackwell GPU)**—requires replacing v1's monolithic internals with an algebraic, multi-level columnar architecture.

### 1.1 Exact Root-Cause Audit of `gpucc` v1 (`55,353` LOC)

An exact line-count audit of `src/` in `gpucc` v1 (`55,353` total lines across 21 `.cu`/`.cuh`/`.hpp`/`.c` files) exposes five structural bottlenecks:

| v1 Subsystem | Source Files | Exact LOC | Share | Architectural Pathology |
|---|---|---:|---:|---|
| **GPU Preprocessor & Host VFS** | `gpu_preprocess.cuh` (12,657), `host_vfs.hpp` (2,152) | **14,809** | 26.8% | Monolithic C99 macro expander with hand-tuned Linux kernel macro fast-paths (`IS_ENABLED`, `__const_hweight64`), CUDA-specific warp intrinsics, and fixed Multi-PCH (`K <= 20`) limits. |
| **AST-less Duplicated Recursive-Descent Parsers** | `gpu_decl_pass.cuh` (10,867), `gpu_func_codegen.cuh` (8,610), `gpu_parse_lean.cuh` (1,862) | **21,339** | 38.5% | **Three separate hand-written parsers** duplicating `parse_type_specifiers`, `parse_declarator`, `parse_type_name`, `eval_const_expr`, and expression parsing (`gen_binop` + 16-frame thread-local stack `BinFrame stk[16]`) because v1 never materializes a unified syntax/HIR tree. |
| **Backend Orchestration & Experimental Modes** | `arch_d.cu` (6,758), `arch_abc.cu` (588), `main.cu` (1,360), `frontend.cu` (67), `compiler_api.hpp` (211), `gpucc_client.c` (268) | **9,252** | 16.7% | Hardcoded CUDA memory pools, pinned `cudaMemcpyAsync` wave schedulers, and silent-zero exit behavior on malformed inputs (Issue `#7`). Giant translation units trigger `cicc` compilation hangs on CUDA 13.1 / RTX 50-series (`arch_d.cu`, Issue `#10`). |
| **x86-64 Accumulator Micro-IR & Encoders** | `gpu_ir.cuh` (1,228), `gpu_x86_enc.cuh` (451), `gpu_types.cuh` (812), `gpu_elf.cuh` (1,041) | **3,532** | 6.4% | `IrOp` (16B) is not target-independent SSA; it is a virtualized x86-64 2-operand `%rax`-accumulator instruction tape (`IR_MOV_RR64`, `IR_CQO`, `IR_IDIV64`, `IR_LEA_RIP_RELOC`) fused directly to the SysV AMD64 ABI (`TY_VA_LIST` 24B struct). |
| **Host x86-64 Inline-Asm Fallback** | `host_mini_x86_asm.hpp` (2,448), `host_asm_emit.hpp` (1,208), `host_elf_merge.hpp` (721) | **4,377** | 7.9% | Dedicated host-CPU AT&T x86-64 assembler and ELF surgical patcher required for ~8% of Linux kernel functions. |
| **Algebraic Lexer & Brace Indexer** | `gpu_lexer.cuh` (1,114), `gpu_struct_index.cuh` (419), `common.cuh` (511) | **2,044** | **3.7%** | **The cleanest, fastest part of v1** (`122–141 GB/s` 9-state DFA scan; `37.35B tok/s` brace indexer)—yet algebraic scan principles stop immediately after matching `{` and `}`! |
| **Total (`gpucc` v1)** | **21 files** | **55,353** | **100.0%** | **1 language (C99/GNU-C) $\times$ 1 accelerator API (CUDA) $\times$ 1 target (`x86_64`)** |

#### Root Cause Analysis of v1's Five Critical Limitations

1. **Code Explosion via AST-less Direct Emission (21.3K LOC)**:
   To avoid pointer-chasing heap ASTs in VRAM, v1 skipped syntax trees altogether. Consequently, declaration parsing (`gpu_decl_pass.cuh`), general function codegen (`gpu_func_codegen.cuh`), and the L1I-resident fast-path parser (`gpu_parse_lean.cuh`) each re-implement C declarator, type-specifier, initializer, and constant-expression parsing via imperative `TokCursor` loops and `__noinline__` device recursion (`depth + 1`). Adding C++20 templates, overload resolution, `constexpr`, and CUDA `__global__` semantics to three imperative cursor parsers would balloon v1 past 250K LOC and overflow GPU per-thread local stack frames.
2. **Shallow Algebraic Boundary (3.7% of Codebase)**:
   In v1, data-parallel prefix scans end at `gpu_struct_index.cuh`, which tracks only curly braces (`TK_LBRACE` / `TK_RBRACE`) via integer `int32_t` depth sums (`+1`/`-1`) and `cub::DeviceRadixSort`. Parentheses `()`, brackets `[]`, operator precedence, lexical scope intervals, struct field alignment offsets, and liveness/dataflow are all computed sequentially inside per-thread imperative loops—reintroducing warp divergence (`Decl+Sort` + `ParseIR` consume `343.9 ms` of the `514.8 ms` Linux SMP GPU runtime, vs. just `28.2 ms` for `DFA+Tok+Idx`!).
3. **`-O0`-Class Generated Binary Performance (`2.50x–7.25x` Slower than `gcc -O2`)**:
   As measured in `docs/benchmarks.md`, v1's `%rax`-accumulator codegen spills local variables to `[rbp - disp]` stack slots and lacks SSA (`mem2reg`), Global Value Numbering (GVN), Scalar Replacement of Aggregates (SROA), inlining (beyond tiny `static inline` asm wrappers), and general register allocation (allocating only 5 loop-weighted callee-saved registers `RBX`, `R12–R15`):

   | Benchmark (`docs/benchmarks.md`) | `gpucc` v1 Runtime | `gcc -O2` Runtime | v1 Runtime Slowdown | `gpucc` v1 `.text` | `gcc -O2` `.text` | Code Size Bloat |
   |---|---:|---:|---:|---:|---:|---:|
   | **SQLite 3.47** (10K SQL rows) | 0.095 s | 0.038 s | **2.50x** | 2,411 KB | 1,216 KB | 1.98x |
   | **zlib 1.3.1** (4 MB compress) | 0.093 s | 0.036 s | **2.58x** | 140 KB | 80 KB | 1.75x |
   | **zstd 1.5.6** (4 MB compress) | 0.059 s | 0.019 s | **3.11x** | 792 KB | 641 KB | 1.24x |
   | **Lua 5.4.7** (`fib(32)`) | 0.908 s | 0.198 s | **4.59x** | 497 KB | 230 KB | 2.16x |
   | **mbedTLS 2.28.9** (16 MB SHA-256) | 0.674 s | 0.093 s | **7.25x** | 1,336 KB | 622 KB | 2.15x |

   In crypto/bitwise inner loops like `mbedTLS` SHA-256, lack of SSA register promotion turns 64 register-resident round updates into hundreds of redundant stack loads/stores (`7.25x` slowdown).
4. **Host & Target Hardware Lock-in (Vividly Illustrated on NVIDIA DGX Spark)**:
   Our live development host is an **NVIDIA DGX Spark** pairing an **`aarch64-linux` NVIDIA Grace ARM64 CPU** with an **NVIDIA GB10 Blackwell GPU (`sm_121`)**. On this system, `gpucc` v1 can run on the GB10 GPU *only* to cross-emit `x86_64` ELF objects—it **cannot even compile native `aarch64` host binaries for the machine it runs on**, cannot run on AMD/Intel/Apple GPUs, and cannot run at all inside a standard hermetic Nix build sandbox where `/dev/nvidia*` is unmounted!
5. **Amdahl's Law Linking & `.o` Serialization Bottleneck**:
   When compiling Linux 6.12.6 SMP takes `0.57 s` on GPU, traditional build orchestration (`make -j32` spawning 1,648 processes + serial/CPU ELF linking + `.o` disk I/O) still takes **`54.5 s`**, turning wrapper startup, `.o` serialization, and linking into >98% of wall-clock build time.

#### 1.1.2 Audit of Upstream `refactor` Branch (`1dbf6c4e6a`) & v1 Bug Taxonomy
On December 31, 2026, upstream `kklemon/gpucc` pushed a `refactor` branch (`1dbf6c4e6a`) that replaces `Makefile` with `CMakeLists.txt`, deletes `arch_abc.cu` (`--arch=A|B|C`), introduces GPU-free `test_host_modules`, and splits the 4 giant `.cu` files into 23 pure-host `.cpp` files (`g++ -O3` with zero `nvcc` overhead) plus 17 focused `.cu` files—directly mitigating **Issue `#10`** (where `cicc -O3` hung indefinitely compiling 6,758-line `arch_d.cu` on RTX 50-series `sm_120`, and `ptxas` spiked `>14 GB` RAM on monolithic `frontend.cu`).

However, splitting files across CMake translation units does *not* resolve v1's deeper semantic, ABI, and portability defects exposed across upstream Issues, PRs, and differential fuzzing:

| Defect Category | Source-Verified Upstream Issues, PRs & Fork Fixes | How `gpucc` v2 Eliminates the Root Cause Structurally |
|---|---|---|
| **Build-System & Linker Fatalities** | - **Issue `#7`**: Silent `0` exit on missing `#include`, `#error`, `_Static_assert(0)`, and syntax errors (breaks every Autoconf / CMake `stdenv` feature probe).<br>- **Issue `#11` / PR `#19` (`@rurban`)**: Unreferenced `extern` declarations from `<stdio.h>` emitted as `SHN_UNDEF` in `.symtab`, pulling unneeded `.a` archive members and breaking static links.<br>- **PR `#12` (`@pbrass`)**: `--emit-archive` (`write_gnu_ar_archive`) omits the `/` GNU `ranlib` symbol-index table, causing GNU `ld` to reject `.a` archives. | - `Co-dfns` bottom-up error bit propagation + strict non-zero exit enforcement.<br>- `hir -> mir` reachability marks `is_referenced` strictly on live SSA uses before ELF `.symtab` / `gpucc-ld` resolution.<br>- Native 32-bit `/` and 64-bit `/SYM64/` archive symbol table generation + Zero-`.o` in-VRAM linking. |
| **AST-less `%rax`-Accumulator & Type Bugs** | - **Issue `#4` / PR `#5`**: Float unary `-x` compiled as `0.0 - x` (`+0.0` instead of IEEE-754 `-0.0`).<br>- **Issue `#18`**: Unsigned `enum` bitfields sign-extended (breaks QuickJS).<br>- **PR `#12`**: `case LONG_MAX:` signed overflow (`gpu_func_codegen.cuh:7733`) & `const char *p` pointer-to-const mis-tagged `SF_CONST` into read-only `.rodata` (`gpu_decl_pass.cuh:3516`).<br>- **PR `#8`**: `char s[] = {"abc"}` braced string initializer zeroed (breaks `mbedTLS`).<br>- **`yshing/gpucc`**: `++u8_arr[i]` fails to narrow `%rax` back to 8 bits.<br>- **`maxinbjohn/gpucc`**: 64-bit inline-asm `"ri"` immediate truncated to 32 bits.<br>- **PR `#15` & PR `#17`**: Non-atomic `include/stdatomic.h` stubs & `#` macro stringification whitespace bug breaking `ZSTD_versionString()`. | - Eliminates all 3 duplicated ad-hoc `TokCursor` parsers (`21.3K LOC`): one canonical `hir` typechecker lowers typed SSA `MirOp` (`FNeg`, explicit `ZExt`/`SExt`/`Trunc` bitwidths, first-class atomic `MirOp` memory orders, and `TypeId` pointee-vs-top-level qualifier separation). |

#### 1.1.3 The 19-Fork Ecosystem Fragmentation Problem
Within days of `gpucc` v1's release, **19 independent community forks** attempted to graft single missing backends, host APIs, or language subsets onto v1's 55.3K-LOC CUDA/x86-64 monolith:
- **AMD ROCm / HIP Ports**: PR `#20` (`@rurban`), `adaster98/gpucc-hip`, and `hatake716/gpucc-ROCm-HIP` (compiling Linux 7.4 + 4,465 `.ko` modules on ROCm). *(Governance Note: `faetalize/HIPcc` relicensed its port under **GPL-3.0**; `gpucc` v2 enforces a **strict clean-room exclusion** against `faetalize/HIPcc` so `gpucc` remains 100% permissive MIT/Apache-2.0!)*
- **Intel Arc SYCL / Level Zero**: `MostlyHarmlessxyz/gpucc-arc` (Issue `#9`).
- **Apple Metal & ARM64 (`aarch64`)**: PR `#12` (`@pbrass`), `jiang1997/gpucc-metal` (booting ARM64 EL1 Linux in QEMU), `yshing/gpucc`, and `DjDeveloperr/gpucc` (AArch64 + experimental C++/Rust).
- **CPU Fallback, C++17, Vectorization & Win64/PTX**: `Foadsf/gpucc` (CPU execution + partial C++17), `ReinForce-II/gpucc` & `routhjim/gpucc-lab` (`-O2` SSE2 vectorization), and `zapabob/gpucc` & `sebvannistel/gpu2exe` (Win64 PE/COFF + PTX).

Every one of those 19 forks had to duplicate or fork tens of thousands of lines of frontend/backend glue because v1 lacked a portable compute HAL and a target-independent SSA IR. `gpucc` v2 **unifies every capability attempted across all 19 forks**—NVIDIA/AMD/Intel/Apple GPU execution, deterministic CPU SIMD fallback, C/C++20/CUDA single-source inputs, `-O2` SSA optimization, and `x86_64`/`aarch64`/`PTX`/`SPIR-V` targets—into **one modular `<18K LOC` architecture**.

---

### 1.2 The `gpucc` v2 Solution: Columnar Multi-Level IR ("Flat-MLIR")

`gpucc` v2 replaces v1's monolithic `1-to-1` CUDA/x86-64 pipeline with a concise (**target `< 18,000 LOC` of safe Rust + portable compute kernels**), algebraic, multi-level compiler and linker built around four unified design pillars:

1. **Columnar Multi-Level IR ("Flat-MLIR")**: Instead of pointer-heavy C++ heap graphs (upstream MLIR / LLVM) or AST-less direct emission (`gpucc` v1), v2 represents progressive compiler dialects (`tok` $\to$ `hir` $\to$ `mir` $\to$ `lir`) as **16-byte and 32-byte aligned Structure-of-Arrays (SoA) / Array-of-Structures (AoS) tables** indexed solely by 32-bit newtypes (`OpId`, `TypeId`, `SymId`, `RegionId`). This yields $M + N$ reuse across $M$ source languages (`C11/C23`, `C++20`, `CUDA .cu`) and $N$ targets (`x86_64`, `aarch64`, `PTX 8.x`, `SPIR-V 1.6`) while preserving 128-bit coalesced GPU memory bandwidth.
2. **Deep Algebraic Scan Pipeline**: Extends prefix-scan algebra from lexing all the way through multi-delimiter Dyck forests, stackless Cartesian-tree (ANSV) expression parsing, Euler-tour scope binding, closed-form affine struct layout, and `(Gen, Kill)` bitvector semiring SSA dataflow—isolating non-homomorphic C++ semantics (typedef ambiguity, macro recursion, templates/`constexpr`) into bounded bulk-synchronous relational join rounds.
3. **Portable Vulkan 1.4 Compute + Deterministic CPU SIMD Fallback**: Executes identical algebraic monoids on any **Vulkan 1.4 / SPIR-V 1.6** GPU (NVIDIA, AMD, Intel, Apple Silicon via `KosmicKrisp`) and falls back deterministically to multi-core **CPU SIMD** (`x86_64` AVX2/AVX-512, `aarch64` NEON/SVE2) inside unprivileged Nix build sandboxes with bit-identical ELF outputs.
4. **In-VRAM Algebraic Linking (`gpucc-ld`) & Daemon Micro-Batch Coalescing**: Resolves symbols, dead-strips sections, deduplicates C++ COMDATs/templates, embeds CUDA `.nv_fatbin` device images, and scatters relocations in parallel on GPU—with a 2–5 ms daemon coalescing window that transparently batches unmodified `ninja -j` / `make -j` Nixpkgs builds.

```mermaid
flowchart TD
    subgraph Inputs["Unified Source Languages & Build Systems"]
        C["C11 / C23 / GNU-C (.c)"]
        CXX["C++17 / C++20 (.cpp / .cc)"]
        CU["CUDA Single-Source (.cu)"]
        NINJA["Unmodified Ninja / CMake / Make (cc -c)"]
    end

    NINJA --> DAEMON["Resident Daemon (2-5 ms Micro-Batch Coalescer) or Hermetic Batch CLI"]
    C --> DAEMON
    CXX --> DAEMON
    CU --> DAEMON

    subgraph AlgebraicFrontend["Algebraic Frontend & tok / hir Dialects"]
        VFS["Deduplicated VFS + Multi-PCH DAG + Relational Blue-Paint Preprocessor"]
        TOK["tok Dialect: 16-State Lexical Monoid + Tagged Product Dyck Forest + ANSV Expr Trees"]
        HIR["hir Dialect: Euler-Tour Scopes, Cross-TU Dedup Monomorphizer, RAII Cleanups & ExecSpace"]
        VFS --> TOK --> HIR
    end

    DAEMON --> VFS

    subgraph MidBackend["Structured SSA mir & Target lir Dialects"]
        MIR["mir Dialect: Block-Arg SSA + Parallel -O2 (mem2reg, GVN, SROA, SCCP, Inlining)"]
        SPLIT["Host / Device Module Splitter (host.mir + gpu.module)"]
        LIR_H["Host lir: Table-Driven ISel + SSA Chordal RegAlloc"]
        LIR_D["Device lir: Virtual-SSA PTX 8.x & SPIR-V 1.6"]
        FATBIN["Optional external ptxas Subprocess -> .nv_fatbin + Host Stub Synthesis"]
        MIR --> SPLIT
        SPLIT --> LIR_H
        SPLIT --> LIR_D --> FATBIN --> LIR_H
    end

    HIR --> MIR

    subgraph TargetsAndLink["Multi-Target Emitters & Zero-.o Parallel Linker (gpucc-ld)"]
        X86["x86_64 Emitter (SysV / Kernel Model)"]
        ARM["aarch64 Emitter (AAPCS64 Fixed 32b Words)"]
        SPV["SPIR-V 1.6 Compute Module"]
        LD["gpucc-ld: Semilattice Symbol Resolve, BFS GC, 128b Merkle ICF, Parallel Reloc Scatter"]
        OUT["Deterministic ELF64 Executable / Shared .so / Static .a"]
        LIR_H --> X86 --> LD
        LIR_H --> ARM --> LD
        LIR_D --> SPV
        LD --> OUT
    end

    subgraph Runtime["Dual Deterministic Execution Engine"]
        VK["Vulkan 1.4 Compute (SPIR-V 1.6: NVIDIA GB10/RTX, AMD, Intel, Apple KosmicKrisp)"]
        CPU["Deterministic Multi-Core CPU Fallback (std::thread scoped workers)"]
    end
```

---

## 2. Portable Implementation Stack & Hardware Abstraction

### 2.1 Comparative Evaluation of Implementation Ecosystems

Drawing on our deep-dive architectural survey (`gpucc_research_questions_and_references.md`), Table 2.1 evaluates five candidate implementation stacks against `gpucc` v2's six requirements: (1) cross-vendor GPU portability, (2) 64-bit pointer/atomic SoA ergonomics, (3) deterministic GPU-less Nix CPU fallback, (4) systems integration (Unix sockets, `mmap`, ELF/DWARF, optional NVIDIA `ptxas` for cubins), (5) libre Nixpkgs bootstrap hermeticity, and (6) codebase conciseness.

| Stack Option | GPU Targets & Portability | 64-bit Pointers, Subgroup Scans & Atomics | Deterministic CPU Fallback | Systems CLI / Daemon / ELF / Nix Bootstrap | Verdict |
|---|---|---|---|---|---|
| **1. Rust (`edition = "2024"`, zero external crate deps) + Direct Vulkan 1.4 (`dlopen` FFI + direct SPIR-V 1.6 emitter) + CPU Multi-Thread/SIMD** | **Universal**: NVIDIA (`sm_75`–`sm_121` GB10), AMD RDNA, Intel Xe, Apple Silicon (`KosmicKrisp` Vulkan 1.4 conformant), Mesa `lavapipe`. | **First-class**: `PhysicalStorageBuffer64`, core Vulkan 1.4 `maintenance5` inline shader modules & `synchronization2` `vkCmdPipelineBarrier2`, zero-copy `UnifiedBuffer<T>`. *(Subgroup scans are part of the design; the emitted kernels do not use subgroup instructions.)* | **Native**: `#[repr(C)]` monoid types with CPU implementations run on `std::thread::scope` workers (`aarch64` / `x86_64`). | **Ideal**: Zero-copy `mmap` & kernel-verified `SealedMemfd`, Unix sockets, zero external Cargo dependencies (`Cargo.lock` lists only the seven workspace crates; builds with `allowUnfree = false`), libre `rustc` bootstrap in Nixpkgs. | **SELECTED** *(implemented in part in `proto/`; see the divergences list)* |
| **2. Futhark** (`cuda`, `hip`, `opencl`, `webgpu`) | **No mainline Vulkan**: Larsen's 2019 Vulkan backend remained an unmaintained thesis; `webgpu` (Dec 2026) suffers WGSL lack of 64-bit pointers & 64-bit atomics. | Strong functional `scan`/`segscan`, zero-atomic Euler-tour (`futhark-containers/tree/euler_tour.fut:10-108`), atomic-free `expand` (`futhark-segmented/segmented.fut:58-76`), and full flattening (July 2026), but recursion (Aug 2026) hoists control to host CPU; no mutable hash-join arenas. | Has `multicore` C backend, but separate from host systems code. | Requires Haskell (`GHC`) compiler bootstrap in Nix `stdenv` + a second systems language (C/Rust) for VFS, daemon IPC, ELF/DWARF, and PTX FFI. | **Rejected as host language** *(Adopt Futhark's `euler_tour.fut` & `segmented.fut` `expand` primitives directly in Rust kernels!)* |
| **3. Mojo 1.2** (`modular/modular`, open-sourced Aug 2026) | **Proprietary GPU Gate + No Vulkan**: Even in open-source `modular`, GPU accelerator codegen (`NVPTX`, `AMDGPU`, `Metal` under `Mojo/lib/Target/max_license/`) is gated behind `requireMaxForAcceleratorRequest()` (`"please install MAX for accelerator support"`, `Mojo/lib/Target/TargetTraits.cpp:28-47`) under proprietary `MAX_LICENSE`, and `Target/lib/` has **no Vulkan backend** (`modular#7413`). | Strong MLIR-backed `UnsafePointer`, warp intrinsics, `comptime` interpreter, and `match` (Mojo 1.2, Oct 2026); Phase 2 ADTs still evolving. | Native SIMD on CPU (`x86_64` / `aarch64`). | Disqualified as a libre Nixpkgs `stdenv` compiler by `MAX_LICENSE` accelerator gating and a 3.35M-LOC custom LLVM/MLIR fork bootstrap. | **Rejected** *(Adopt Mojo's 3-phase lazy parser `1a->1b->1c` & parametric pre-monomorphization `lit`/`kgen` IR design!)* |
| **4. Upstream C++ MLIR / `ClangIR` (`CIR`) & Rust `pliron`** | `CIR` lowers to LLVM IR, `nvvm`, `rocdl`, `spirv`, but NVCC-ABI `-fgpu-rdc` is still `NYI` (`CIRGenCUDANV.cpp:176`). | **Fails on SIMT**: Upstream MLIR and Rust's `pliron` (`pliron/src/context.rs`, `operation.rs`, `linked_list.rs`) store `SlotMap<ArenaIndex, RefCell<Operation>>` where each ~200B `Operation` owns 5 heap `Vec`/map allocations, doubly-linked `prev_op`/`next_op` pointers, and non-atomic `RefCell` borrow flags that mutate even on reads! | CPU-only compiler execution (~33% heavier build footprint than classic Clang). | `CIR` runs strictly *after* Clang `Sema` (`ClassTemplate`/`FunctionTemplate`/`Concept` are `break;` no-ops in `CIRGenModule.cpp:2906-2918`), forfeiting cross-TU GPU template deduplication. | **Rejected as runtime** *(Adopt `CIR`'s `cir.cleanup.scope` `CIROps.td:1550` as flat SoA intervals!)* |
| **5. CUDA C++17 (`gpucc` v1) / `NVlabs/cuda-oxide`** | **NVIDIA-only** (locked to `nvcc` / NVVM PTX). | Full CUDA C++ / CUB access, but susceptible to `cicc` hangs on megakernels (Issue `#10`). | **None** in v1 (cannot run inside GPU-less Nix sandboxes). | Requires proprietary CUDA toolkit to build and run the compiler itself. | **Rejected** *(Adopt `cuda-oxide`'s `Convergent`/`NoDuplicate` barrier CFG rule!)* |

---

### 2.2 Why Vulkan 1.4 Compute (SPIR-V 1.6) Is the Exact Hardware Sweet Spot

Earlier critiques of Vulkan for general-purpose compiler workloads centered on Vulkan 1.0–1.2 graphics constraints (logical addressing without real pointers, descriptor-set binding boilerplate, fragmented subgroup support, and macOS portability gaps). **Vulkan 1.4 (with SPIR-V 1.6)** eliminates every one of those barriers as **mandatory core features**:

1. **True 64-Bit Physical Pointers (`VK_KHR_buffer_device_address` / `OpTypePointer PhysicalStorageBuffer`)**:
   Promoted to core and mandatory in Vulkan 1.4 / Roadmap 2026 profiles, `bufferDeviceAddress` returns a raw 64-bit virtual VRAM address (`u64`) for every arena slab (`tok`, `hir`, `mir`, `lir`, symbol hash tables). Compute kernels perform direct 64-bit pointer arithmetic and 128-bit vector loads/stores (`uvec4`) with zero descriptor-table indirection, matching CUDA global-memory throughput byte-for-byte.
2. **Mandatory Subgroup Operations & Runtime `SubgroupSize` Hygiene (SPIR-V `GroupNonUniform*`)**:
   `SubgroupBallot`, `SubgroupShuffle`, `SubgroupShuffleXor`, `SubgroupArithmetic`, and `SubgroupClustered` enable single-cycle intra-subgroup monoid composition (`LexEndo16`, `BicyclicPair`, `AffineLayoutMonoid`) without shared-memory bank traffic. Kernels are dispatched with `VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT` + `VK_KHR_shader_subgroup_uniform_control_flow` and read runtime `SubgroupSize` (`16` on Intel Xe, `32` on NVIDIA GB10/RTX & Apple `KosmicKrisp`, `32`/`64` on AMD RDNA/CDNA), capping workgroup shared memory strictly to the portable **16 KiB** Vulkan 1.4 floor (`maxComputeSharedMemorySize`).
3. **Optional 64-Bit Atomics with 32-Bit CAS Index-Table Fallback**:
   While `VkPhysicalDeviceVulkan12Features::shaderBufferInt64Atomics` is supported on NVIDIA, AMD, and Intel desktop GPUs, it remains an *optional* feature in Vulkan 1.4 (absent on some Apple `KosmicKrisp` / mobile configurations). `gpucc-hal` probes `shaderBufferInt64Atomics` at device init: when `VK_TRUE`, hash tables use direct 64-bit `OpAtomicCompareExchange`; when `VK_FALSE`, they transparently select a **32-bit `OpAtomicCompareExchange` slot-index table** pointing into an append-only `(key128, payload)` slab—requiring only baseline 32-bit storage-buffer atomics!
4. **Zero-Descriptor PushConstant BDA Pattern (`cubecl-spirv`), Forward-Progress Safe Scans & Watchdog Chunking**:
   Following `cubecl-spirv` (`crates/cubecl-spirv/src/target.rs:74-270`), `gpucc` binds **zero Vulkan descriptor sets** on the hot path: up to 16 `PhysicalStorageBuffer64` arena base addresses pack directly into a 128-byte `PushConstant` block (`vkCmdPushConstants`). For prefix scans:
   - On desktop GPUs with independent workgroup forward progress, Merrill–Garland single-pass decoupled look-back acquires tile IDs dynamically via `tile_id = atomicAdd(work_ctr, 1)` (preventing occupancy-starvation deadlocks when `grid_tiles > resident_workgroups`).
   - On layered/mobile drivers without independent workgroup forward-progress guarantees (e.g., `KosmicKrisp` over Metal), `gpucc-hal` automatically selects a deadlock-free **3-pass reduce-then-scan** (`TileReduce` $\to$ `SpineScan` $\to$ `TileDownsweep`). Wave submissions are chunked under `< 100 ms` per `vkQueueSubmit` with `VK_KHR_timeline_semaphore` chaining to prevent OS GPU-watchdog TDR timeouts.
5. **Subgroup-Swizzled Scratch Stacks & Canonical-VA-Safe `TaggedOffset` Handles**:
   For passes requiring bounded per-lane scratch state (such as `constexpr` bytecode evaluation stacks), we adopt `Shady`'s subgroup-swizzled scratch layout (`src/shady/passes/mem/lower_physical_memory.c:125-136`): indexing words as `phys_word = word_offset * SubgroupSize + SubgroupLocalInvocationId` converts strided per-thread stack accesses into **100% 128-byte coalesced subgroup cache-line transactions**.
   *(Canonical-VA Safety Note)*: Unlike `Shady`'s `[63:61]` raw pointer bit-tagging—which faults on 48-bit/57-bit upper-half canonical GPU virtual addresses (e.g., AMD `0xFFFF_...` apertures) if sign-extension is disturbed—`gpucc` represents cross-arena references via an explicit 8-byte **`TaggedOffset { pub arena_id: u16, pub flags: u16, pub elem_idx: u32 }`**, resolving `push_constants.arena_bases[arena_id] + (elem_idx as u64) * STRIDE` cleanly without mutating canonical hardware virtual address bits!
6. **Apple Silicon & Universal Vendor Conformance (`KosmicKrisp`)**:
   With LunarG's `KosmicKrisp` layered driver achieving official **Vulkan 1.4 conformance on Apple Silicon** (October–November 2026), a single SPIR-V 1.6 kernel archive runs conformantly across Linux (`x86_64` and `aarch64` NVIDIA/AMD/Intel via RADV, ANV, NVK, and NVIDIA proprietary drivers), Windows, and macOS Apple Silicon.
7. **Deliberate Avoidance of GPU Work Graphs & Continuation Schedulers**:
   While `VK_AMDX_shader_enqueue` (GPU Work Graphs) and `Vcc`/`Shady`'s general continuation-passing software scheduler enable arbitrary recursion on Vulkan, empirical analyses (`gpucc_research_questions_and_references.md` §7) reveal ~8-level hardware node recursion limits and severe warp-divergence penalties on fine-grained pointer trees. `gpucc` v2 avoids device-side recursion entirely by expressing every pass as **flat prefix scans, segmented reductions, radix joins, and bounded bulk-synchronous wave dispatches**.

---

### 2.3 Unified Dual-Engine Hardware Abstraction (`gpucc-hal`)

> **Implementation note (`5e8a91b`)**: `gpucc-hal`, `gpucc-algebra`, and the `ComputeEngine` trait below are design, not code. In `proto/` each algebraic operator is written twice by hand: once in Rust for the CPU (`gpucc-vk/src/monoid.rs`, `gpucc-ir/src/algebra.rs`) and once as SPIR-V 1.6 produced by a hand-written binary emitter (`gpucc-vk/src/spirv_emit.rs`). `rust-gpu`, `SPIR-T`, `CubeCL`, `rayon`, and `core::simd` are not used. CPU workers are `std::thread::scope` threads. Tests check that both versions return the same results.

To guarantee **bit-identical** compilation across GPU-accelerated workstations (e.g., DGX Spark GB10) and unprivileged, GPU-less Nix build sandboxes, the design defines every algebraic operator once and runs it on two engines:
1. As **SPIR-V 1.6** compute kernels on Vulkan 1.4.
2. As **native host machine code** on a deterministic multi-threaded CPU engine.

```rust
/// Core algebraic monoid trait (design sketch) shared between SPIR-V 1.6 GPU kernels
/// and deterministic multi-threaded CPU fallback workers.
pub trait Monoid: Copy + Clone + Send + Sync + Pod + Zeroable {
    const IDENTITY: Self;
    /// Must satisfy associativity: a.combine(b).combine(c) == a.combine(b.combine(c))
    /// Note: NOT assumed commutative! Order is strictly left-to-right (a then b).
    fn combine(self, rhs: Self) -> Self;
}

/// Device-agnostic 64-bit typed buffer slice backed by either VK_KHR_buffer_device_address
/// VRAM (or Unified Grace-Blackwell LPDDR5x memory!) or 64B-aligned host mmap arenas.
#[repr(C)]
pub struct ArenaSlice<T: Pod> {
    pub dev_addr: u64,
    pub len: u32,
    pub cap: u32,
    pub _marker: core::marker::PhantomData<T>,
}

pub trait ComputeEngine: Send + Sync {
    /// Decoupled look-back single-pass associative scan (Merrill-Garland on GPU;
    /// deterministic 2-level tiled SIMD scan on CPU). O(n) work, O(log n) span.
    fn exclusive_scan<M: Monoid>(&self, input: ArenaSlice<M>, output: ArenaSlice<M>) -> M;

    /// Segmented associative scan partitioned by packed head-flag bitmask.
    fn segmented_scan<M: Monoid>(
        &self,
        input: ArenaSlice<M>,
        head_flags_bits: ArenaSlice<u64>,
        output: ArenaSlice<M>,
    );

    /// Stable key-value radix sort (Onesweep on Vulkan 1.4; parallel LSD radix sort on CPU).
    /// Stability guarantees deterministic TuId / TokId tie-breaking across GPU and CPU!
    fn radix_sort_pairs_u64(&self, keys: ArenaSlice<u64>, vals: ArenaSlice<u32>);

    /// Stream compaction via predicate -> exclusive_scan -> scatter.
    fn compact_if<T: Pod>(&self, input: ArenaSlice<T>, keep_bits: ArenaSlice<u64>, out: ArenaSlice<T>) -> u32;
}
```

> **Strict Vulkan 1.4 Minimum & Live DGX Spark `UnifiedBuffer<T>` Zero-Copy Implementation (`proto/gpucc-vk`)**:
> Our `proto/gpucc-vk` engine enforces **`VK_API_VERSION_1_4` as the strict minimum** (eliminating pre-1.4 fallbacks, chaining `VkShaderModuleCreateInfo` directly into `VkPipelineShaderStageCreateInfo.pNext` via core 1.4 `maintenance5` with zero `VkShaderModule` handles, and unifying barriers on core 1.4 `vkCmdPipelineBarrier2`). On the **NVIDIA DGX Spark (Grace ARM64 + GB10 Blackwell `91.27 GiB` coherent `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` heap)**, safe `UnifiedBuffer<T>` (`Deref<Target=[T]>` / `DerefMut`) executes all four SPIR-V 1.6 monoid families (`LexEndo16`, `AffineAlign`, `BicyclicDyck`, and $O(1)$-substring `PolyHashEndo64`) in place, without staging copies, and bit-exact with Mesa `lavapipe` (`subgroupSize = 4`) and the CPU scans (`proto/gpucc-vk/tests/`). *(Throughput figures quoted here in an earlier revision had no recorded measurement and were removed.)*

---

## 3. Algebraic Compilation Engine (Formal Monoids, Semirings & Complexity Bounds)

Let $n$ denote the byte or token count of a compilation batch across $T$ translation units. Every pure algebraic pass below reduces a sequential left-to-right recurrence $s_{i+1} = \delta(s_i, x_i)$ to a parallel homomorphic map $\phi: \Sigma \to S$ followed by an associative prefix scan over $(S, \otimes, e)$, achieving **$O(n)$ total work** and **$O(\log n)$ parallel span** ($O(n/P + \log P)$ time on $P$ GPU warps or SIMD lanes) via single-pass decoupled look-back.

---

### 3.1 Pass A1 — Phase-2 Splice Pre-Pass, Minimal Myhill–Nerode 16-State Lexical Monoid & Sparse Raw-String Jump

#### Why v1's 9-State DFA Fails on C++20, C23 & CUDA
`gpucc` v1's 9-state DFA (`src/common.cuh`) breaks on four standard C++20/C23/CUDA constructs:
1. **Digit Separators (`'`)**: In `1'000'000`, `.5'000`, or `0b1010'0101`, `'` inside a `pp-number` is a digit separator—not a character literal delimiter. v1 transitions `S_CODE -> S_CHR` on `'`, corrupting the rest of the line.
2. **Universal Translation Phase-2 Line Splicing (`\` + `\n` / `\r\n`)**: ISO C11 §5.1.1.2 / C++20 `[lex.phases]` Phase 2 deletes `\` + `[\r]\n` *everywhere* outside raw-string bodies—including mid-token `/\<nl>/` (`//`), `/* *\<nl>/` (`*/`), `"str\<crlf>ing"`, and `u8\<nl>R"(...)"`. Handling splices ad hoc inside a 1-pass byte DFA would require doubling every token/delimiter state (`SlashEsc`, `BlockStarEsc`, `StrEscCr`, ...).
3. **Myhill–Nerode Prefix Separation (`PRIdPTR"\n"` vs. `u8R"(...)"` vs. `u8"..."` vs. `L8R"..."`)**: By the Myhill–Nerode theorem, distinguishing valid C++20 raw-string prefixes `{"R", "LR", "uR", "UR", "u8R"}` from ordinary string prefixes `{"L", "u", "U", "u8"}` and macro-adjacent identifiers like `PRIdPTR"\n"` or `L8R"..."` provably requires **four distinct non-`Code` identifier/prefix equivalence classes** (`Ident`, `PrefixU`, `PrefixL_U_u8`, `RawPrefixR`).
4. **Odd-Quote Raw Strings (`R"(hello " world)"`)**: Because raw strings can contain an *odd* number of unescaped `"` bytes and `/*`, an unmasked byte scan ends `R"( " )"` in `Str` rather than `Code`, inverting string/comment polarity for the remainder of the TU!

#### Step A1.0 — Vectorized Translation Phase-2 Splice Compaction ($O(n)$ Work, $O(\log n)$ Span)
Before `LexEndo16` runs, a 1-pass SIMD stencil (`b[i] == '\\' && (b[i+1] == '\n' || (b[i+1] == '\r' && b[i+2] == '\n'))`) builds a `keep_byte` bitmask, records a sparse `(spliced_off, raw_off, line_delta)` table (so raw-string bodies can restore unspliced physical bytes per C++20 `[lex.phases]` Phase-2 reversion and `src_loc` preserves exact physical line numbers), and compacts spliced newlines out via `compact_if`. *(Notice `.5'000` also needs zero dedicated `Dot` state in `Q_{16}`: `.` stays in `Code(0)`, `'5'` transitions `Code(0) -> PpNum(5)`, and token emission merges a preceding `.` via 1-byte lookback!)*

#### Formal Algebraic Definition of the Exact 16-State Monoid `LexEndo16`
With Phase-2 splices compacted out and `.` stateless, all four Myhill–Nerode prefix classes fit cleanly into **exactly 16 states** $Q_{16} = \{0, 1, \dots, 15\}$:

| ID | State Name | Exact Myhill–Nerode Equivalence Class & Transitions |
|---:|---|---|
| `0` | `Code` | Default code context (`'u'->2`, `'L'|'U'->3`, `'R'->4`, other `[a-zA-Z_$]->1`, `[0-9]->5`, `'/'->8`, `'"'->12`, `'\''->14`) |
| `1` | `Ident` | Plain identifier (`PRIdPT`, `PRIdPTR`, `L8`, `u8x`): `[a-zA-Z0-9_$]->1` (including `'R'`!), `'"'->12` (`PRIdPTR"\n"` = `Ident` + `Str`!), `'\''->14` |
| `2` | `PrefixU` | Exact token-start `"u"`: `'8'->3`, `'R'->4` (`uR"`), other `[a-zA-Z0-9_$]->1`, `'"'->12` (`u"`), `'\''->14` (`u'`) |
| `3` | `PrefixL_U_u8` | Exact token-start `"L"`, `"U"`, or `"u8"`: `'R'->4` (`LR"`, `UR"`, `u8R"`), other `[a-zA-Z0-9_$]->1` (`L8` $\to$ `1`!), `'"'->12`, `'\''->14` |
| `4` | `RawPrefixR` | Exact token-start `"R"`, `"LR"`, `"uR"`, `"UR"`, or `"u8R"`: `[a-zA-Z0-9_$]->1` (`R1` $\to$ `1`), **`'"'` triggers Raw-String Entry**! |
| `5` | `PpNum` | Inside `pp-number`: `'e'|'E'|'p'|'P'->7`, `'\''->6` (digit separator!), other `[0-9a-zA-Z_.]->5` |
| `6` | `PpNumSep` | Saw `'` inside `PpNum`: `'e'|'E'|'p'|'P'->7` (`0x1'e2`), other `[0-9a-zA-Z_]->5` |
| `7` | `PpNumExp` | Saw `e`/`E`/`p`/`P` inside `PpNum`: `'+'|'-'->5` (`1e+5`, `0x1p-3`), `'\''->6`, `'e'|'E'|'p'|'P'->7`, other `[0-9a-zA-Z_.]->5` |
| `8` | `Slash` | Saw `/` in `Code`: `'/'->9` (`LineCom`), `'*'->10` (`BlockCom`), else re-dispatch as `Code` |
| `9` | `LineCom` | Inside `//` comment (Phase-2 already compacted): `'\n'->0`, else `9` |
| `10` | `BlockCom` | Inside `/* ... */` comment: `'*'->11`, else `10` |
| `11` | `BlockStar` | Saw `*` inside `BlockCom`: `'/'->0`, `'*'->11`, else `10` |
| `12` | `Str` | Inside `"..."`: `'"'->0`, `'\\'->13`, `'\n'->0` (unterminated recovery), else `12` |
| `13` | `StrEsc` | Saw `\` inside `Str`: `'\n'->0`, else `12` |
| `14` | `Chr` | Inside `'...'`: `'\''->0`, `'\\'->15`, `'\n'->0`, else `14` |
| `15` | `ChrEsc` | Saw `\` inside `Chr`: `'\n'->0`, else `14` |

- **Carrier Set, Identity & Composition**:
  $S_{\text{lex}} = \text{End}(Q_{16}) = Q_{16}^{Q_{16}}$ ($|S_{\text{lex}}| = 16^{16} = 2^{64}$), with identity $e_{\text{lex}}(q) = q$ (`0xFEDCBA9876543210_u64`) and diagram-order composition $(f \otimes g)(q) = g(f(q))$.
  *Proof of Associativity*: $((f \otimes g) \otimes h)(q) = h(g(f(q))) = (f \otimes (g \otimes h))(q)$ for all $q \in Q_{16}$. $\blacksquare$
- **Register `u8x16` SIMD Shuffle vs. VRAM `u64` Spine Packing**:
  Within each thread/SIMD tile, endomorphisms remain unpacked in **16-byte `u8x16` SIMD registers** (each lane holding `0..15`, bit 7 = `0`), so $(f \otimes g)$ executes in **one single hardware vector lookup instruction** (`vtbl1q_u8(g, f)` on DGX Spark Grace `aarch64` NEON; `_mm_shuffle_epi8(g, f)` on `x86_64` SSSE3/AVX2) with *zero* per-byte nibble unpacking! Only once per tile (every 256–1024 bytes) is the tile aggregate packed into an **8-byte `u64`** (`16` nibbles) across the global VRAM scan spine, cutting global memory traffic by 50%.
- **Step A1.2 — Exact Sparse Raw-String Causal Jump ($K = 0$ Fast Path on 99.95% of Files)**:
  During tile reduction, a subgroup ballot flags candidate byte positions $i_1 < \dots < i_K$ matching `'R'` followed by `'"'`.
  - When $K = 0$ (**99.95% of TUs**), the single `LexEndo16` scan is immediately exact and final!
  - When $K > 0$ (typically $K \le 20$), each candidate $i_m$ locates its lexical `)delim"` closer $j_m$ in the unspliced raw buffer in parallel. Using the already-computed `LexEndo16` segment tree $F_{[a, b)}$, a tiny $O(K \log n)$ loop evaluates $q_{\text{in}} = F_{[\text{cur}, i_m)}(q_{\text{cur}})$: if $q_{\text{in}} \neq \text{RawPrefixR}(4)$ (e.g., `// R"(` inside a comment or `"R\"("` inside a string!), candidate $i_m$ is ignored; if $q_{\text{in}} == \text{RawPrefixR}(4)$, span $[i_m .. j_m]$ is masked as `RawStrLiteral` and state at $\text{cur} = j_m + 1$ resets cleanly to `Code(0)`—eliminating odd-quote polarity inversion!

```rust
/// VRAM spine-packed representation (16 states * 4-bit nibbles = 64 bits).
/// Intra-tile CPU SIMD kernels keep `u8x16` unpacked in registers for 1-cycle vtbl1q_u8 / pshufb!
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct LexEndo16(pub u64);

impl Monoid for LexEndo16 {
    const IDENTITY: Self = Self(0xFEDC_BA98_7654_3210);

    #[inline(always)]
    fn combine(self, rhs: Self) -> Self {
        let mut out: u64 = 0;
        let mut q = 0u32;
        while q < 16 {
            let mid = ((self.0 >> (q * 4)) & 0xF) as u32;
            let dst = (rhs.0 >> (mid * 4)) & 0xF;
            out |= dst << (q * 4);
            q += 1;
        }
        Self(out)
    }
}
```

---

### 3.2 Pass A2 — Tagged Product Bicyclic / Dyck Monoid & Flat Delimiter Forest

#### Why v1's Integer Depth Sum Is Insufficient
`gpucc` v1 (`src/gpu_struct_index.cuh`) computes signed integer sums $\sum \delta_i$ (`{` $\mapsto +1$, `}` $\mapsto -1$). Signed addition $(\mathbb{Z}, +, 0)$ is an *abelian group* that loses structural ordering: `}{` sums to `0` despite being malformed, parentheses `()` and brackets `[]` are ignored, and mismatched delimiters like `([)]` or `{ ( } )` are undetected until a sequential parser stumbles across them.

#### Formal Algebraic Definition
First define the **Bicyclic Monoid** $\mathcal{B}$ modeling reduced single-kind bracket strings $)^c (^o$:
- **Carrier Set**: $\mathcal{B} = \mathbb{N} \times \mathbb{N}$, where $(c, o)$ denotes $c$ unmatched closing delimiters followed by $o$ unmatched opening delimiters.
- **Identity Element**: $e_{\mathcal{B}} = (0, 0)$.
- **Generator Mapping**: Open delimiter $\mapsto (0, 1)$; Close delimiter $\mapsto (1, 0)$; Non-delimiter $\mapsto (0, 0)$.
- **Binary Operator ($\otimes$)**:
  $$(c_1, o_1) \otimes (c_2, o_2) \;=\; \Bigl(c_1 + \max(0,\, c_2 - o_1),\;\; \max(0,\, o_1 - c_2) + o_2\Bigr).$$
- **Proof of Associativity**:
  Let $x_i = (c_i, o_i)$ for $i \in \{1, 2, 3\}$. Evaluating the first component $C_{(12)3}$ of $((x_1 \otimes x_2) \otimes x_3)$:
  $$C_{(12)3} = c_1 + \max(0, c_2 - o_1) + \max\bigl(0,\; c_3 - \max(0, o_1 - c_2) - o_2\bigr).$$
  - If $c_2 \ge o_1$, then $\max(0, o_1 - c_2) = 0$, giving $c_1 + c_2 - o_1 + \max(0, c_3 - o_2) = \max(c_1 + c_2 - o_1,\; c_1 + c_2 + c_3 - o_1 - o_2) = \max(c_1,\; c_1 + c_2 - o_1,\; c_1 + c_2 + c_3 - o_1 - o_2)$.
  - If $c_2 < o_1$, then $c_1 + c_2 - o_1 < c_1$ and $\max(0, o_1 - c_2) = o_1 - c_2$, giving $c_1 + \max(0, c_2 + c_3 - o_1 - o_2) = \max(c_1,\; c_1 + c_2 - o_1,\; c_1 + c_2 + c_3 - o_1 - o_2)$.
  Now evaluate $C_{1(23)}$ for $(x_1 \otimes (x_2 \otimes x_3))$:
  $$C_{1(23)} = c_1 + \max\bigl(0,\; c_2 + \max(0, c_3 - o_2) - o_1\bigr) = \max\bigl(c_1,\; c_1 + c_2 - o_1,\; c_1 + c_2 + c_3 - o_1 - o_2\bigr) = C_{(12)3}.$$
  By mirror duality, $O_{(12)3} = O_{1(23)} = \max(o_3,\; o_2 + o_3 - c_3,\; o_1 + o_2 + o_3 - c_2 - c_3)$. Identity holds trivially: $(0,0) \otimes (c,o) = (c,o) = (c,o) \otimes (0,0)$. $\blacksquare$

#### Staged Multi-Kind Dyck Validation ($D_3 \to \mathcal{B}_{\text{tpl}} \to \mathcal{B}_{\text{cuda}}$) & Flat Forest Construction
Because triply nested C++ template closers (`std::vector<std::pair<int, Box<float>>>`) and CUDA launch config expressions containing nested templates (`kernel<<<Grid<A<B<int>>>::x, 64>>>()`) contain `>>>` runs that belong to `< ... >` rather than `<<< ... >>>`, Pass A2 executes in **three strictly ordered algebraic sub-passes**:
1. **Pass A2a — Primary $D_3$ Structural Scan (`{}`, `()`, `[]` Only)**:
   Executes a **4-lane Product Bicyclic Scan** $\mathcal{B}_{\text{all}} \times \mathcal{B}_{\{\}} \times \mathcal{B}_{()} \times \mathcal{B}_{[]}$ over `{}`/`()`/`[]` using 32-bit `(c: u32, o: u32)` counters at block spine level (ignoring `<`, `>`, `<<<`, and `>>>` so `vector<pair<int, Box<float>>>` never triggers a false unmatched-`>>>` error!). Any closing token $i$ with $\Delta c_i = c_{\le i} - c_{<i} = 1$ is immediately reported as an unmatched `}`/`)`/`]` and filtered out *before* radix-sort pairing. On surviving tokens ($\Delta c_i = 0$), stably radix-sorting delimiters by `(tu_id, depth)` links adjacent `(open, close)` pairs in $O(1)$, verifies `kind(i) == kind(j)`, and assigns `parent_tok` for every token (`Co-dfns` `(depth[], parent[])` duality from `Co-dfns/cmp/util.apl:54-58`, `PS.apl`, `TT.apl` for branchless bottom-up error propagation and prefix-sum subtree deletion).
2. **Pass A2b — Segmented Bicyclic C++20 Template `< ... >` & Contiguous `>...>` Maximal-Munch Splitter**:
   Pass A1 emits any maximal contiguous (non-whitespace, non-comment) run of $k \ge 1$ `>` bytes (`>`, `>>`, `>>>`, `>>>>`, ...) as a single `TK_RANGLE_RUN(k)` token (preventing premature chunking of `X<Y<Z>>>> 2`). Once Round-2 scope lookup (§3.6.1) tags template names (`SymRole::Template`), Pass A2b runs **one segmented Bicyclic Monoid scan $\mathcal{B}_{\text{tpl}}$ independently inside each enclosing `()/[]/{}` delimiter's immediate child list** (`parent_tok == P`, isolating `(1 > 0)` inside `Foo<(1 > 0)>` from `Foo< ... >`!):
   - `<` immediately following `SymRole::Template` (or `::templateId<`) emits generator `(0, 1)`; `TK_RANGLE_RUN(k)` emits `(k, 0)`; all other tokens emit `(0, 0)`.
   - **Saturating Open-Template Theorem**: In $\mathcal{B}_{\text{tpl}}$, the second component $o_{<i}$ of the exclusive prefix product equals the **exact saturating C++20 open-template depth** at token $i$—intervening comparison `>` tokens when $o_{<i} = 0$ increment $c$ while clamping $o$ at `0`, never disturbing subsequent `Bar<T>` templates! Each `TK_RANGLE_RUN(k)` splits via `futhark-segmented` `expand` into **$m = \min(k, o_{<i})$ template closers `TK_TPL_CLOSE`** followed by residual $r = k - m$ (`r = 0` $\to$ none, `r = 1` $\to$ `TK_GT` `>`, `r = 2` $\to$ `TK_SHR` `>>`, `r = 3` in `.cu` mode $\to$ **`TK_CUDA_GGG` `>>>`**, else syntax diagnostic).
3. **Pass A2c — CUDA Kernel-Launch `<<< ... >>>` Scan ($\mathcal{B}_{\text{cuda}}$, `.cu` Mode)**:
   Runs *after* Pass A2b consumes template `>` closers! In `kernel<<<Grid<A<B<int>>>::x, 64>>>()`, the inner `>>>` (`k = 3, o_{<i} = 3`) is completely consumed as `3` `TK_TPL_CLOSE` tokens ($r = 0$), leaving only the outer `>>>` (`k = 3, o_{<i} = 0 \implies r = 3`, `TK_CUDA_GGG`) to pair 1-to-1 with `TK_CUDA_LLL` (`<<<`) via $\mathcal{B}_{\text{cuda}}$!

---

### 3.3 Pass A3 — Stackless Expression Parsing via Depth-Weighted Precedence & Min-Cartesian Trees (ANSV)

#### Eliminating `gen_binop` Recursive/Thread-Local Stacks
In `gpucc` v1 (`src/gpu_func_codegen.cuh`), expression parsing allocates a 16-entry thread-local stack (`BinFrame stk[16]`) per GPU lane, executing divergent `while` loops that stall warps whenever sibling lanes parse expressions of differing precedence depths.

Pass A3 turns infix operator-precedence parsing into **stackless, divergence-free parallel Min-Cartesian Tree construction** via **All-Nearest-Smaller-Values (ANSV)**.

#### Explicit Domain Preconditions & Context-Sensitive Ambiguity Resolution
To survive adversarial C/C++20 inputs, Pass A3 enforces four explicit preconditions prior to ANSV key assignment:
1. **Precondition P1 — Neighbor-Aware `( Type )` Resolution (`sizeof(T) + 1` vs. `(struct S){1}.x` vs. `(T)-x`)**:
   Local token-neighbor inspection *cannot* distinguish `(T)-x` from `(a)-x` without scope roles—and collapsing *every* `( Type )` span $[l .. r]$ into a prefix unary cast would miscompile `sizeof(double) + 1` as `sizeof((double)(+1))` and break C99 compound literals `(struct S){1}.x`! Pass A3 therefore executes *after* Round-2 Euler-tour scope binding populates `tok.sym_roles`, classifying any balanced paren span $[l .. r]$ enclosing a type-id (`SymRole::Type` or builtin type specifier) into **three exact syntactic forms** by inspecting immediate neighbors `l - 1` and `r + 1` in $O(1)$:
   - **Form 1 (`tok[r + 1] == '{'`) — C99/GNU Compound Literal `( Type ) { init }`**: Fuses `[l .. match_tok[r + 1]]` into a single primary **leaf operand `TK_COMPOUND_LIT`** ($p = 255$) at enclosing depth $d_l$! Thus `(struct S){1}.x` parses as `(. L:CompoundLit(S,{1}) R:x)` ($p(\texttt{.}) = 16$), and `sizeof (struct S){1}.x` parses as `sizeof((CompoundLit.x))`!
   - **Form 2 (`tok[r + 1] != '{'` and `tok[l - 1]` $\in \{ \texttt{sizeof}, \texttt{alignof}, \texttt{\_Alignof}, \texttt{\_\_alignof\_\_}, \texttt{typeid} \}$) — Type-Query Operand**: Collapses `[l .. r]` into a **leaf operand `TK_TYPE_OPERAND`** ($p = 255$)! Thus in `sizeof(double) + 1`, `+` immediately follows a leaf operand and classifies as **binary addition** ($p = 13$, L), producing `(+ L:(sizeof R:Type(double)) R:1)`!
   - **Form 3 (Otherwise) — C-Style Prefix Cast `( Type ) expr`**: Collapses `[l .. r]` into a **prefix unary `TK_CAST_UNARY` operator** ($p = 15$, right-associative). Thus in `(T) -x`, `-` follows a prefix unary operator and classifies as **prefix unary negation** (`(cast(T) R:(neg R:x))`), whereas in `(a) - x` (`SymRole::Value`), `-` follows operand closer `)` and classifies as **binary subtraction** (`(- L:a R:x)`).
2. **Precondition P2 — Chained Prefix Unary vs. Binary Operators (`-a - -b`, `*p * q`, `--*p`)**:
   After Form 1–3 `(Type)` classification, any ambiguous punctuator $t_i \in \{ \texttt{+}, \texttt{-}, \texttt{*}, \texttt{\&}, \texttt{++}, \texttt{--} \}$ is classified in $O(1)$ purely from its immediate non-elided predecessor $t_{i-1}$:
   - If $t_{i-1}$ is an operator (binary *or* prefix unary, including `TK_CAST_UNARY`), open delimiter `(`, `[`, `{`, `<<<`, `?`, `:`, `,`, `;`, or expression keyword (`return`, `co_return`, `sizeof`, `throw`), $t_i$ is **prefix unary** ($p = 15$, **right-associative**).
   - Otherwise ($t_{i-1}$ is an identifier, literal, `TK_TYPE_OPERAND`, `TK_COMPOUND_LIT`, `)`, `]`, or postfix `++`/`--`), $t_i$ is **binary** (e.g., $p = 13$ for `-`, $p = 14$ for `*`, **left-associative**) or **postfix** ($p = 16$ for `++`/`--`, **left-associative**).
   - *Verification on `-a - -b` & `*p * q`*: On `-a - -b`, binary `-` ($t_2, p=13$) becomes root with children `(-a)` and `(-b)`; on `*p * q`, binary `*` ($t_2, p=14$) becomes root above dereference `*` ($t_0, p=15$), yielding `(*p) * q`; on `- ~ x`, right-associative `+i` tie-break ($W(0) < W(1)$) yields `-(~x)`.
3. **Precondition P3 — Non-Associative Left vs. Right Tie-Breaking (`a - b - c` vs. `a = b = c`)**:
   - Left-associative operators (`-`, `/`, `+`, `*`, `<<`, `&&`, `.`, `->`) invert token position (`UINT32_MAX - i`), giving the *rightmost* `-` in `a - b - c` ($i=3$) key $W(3) < W(1)$ so it becomes root `(a - b) - c`.
   - Right-associative operators (`=`, `+=`, prefix unary, `?`, `:`) preserve token position (`+i`), giving the *leftmost* `=` in `a = b = c` ($i=1$) key $W(1) < W(3)$ so it becomes root `a = (b = c)`.
4. **Precondition P4 — Mixfix Ternary Conditional (`c ? t : e`) WITH Explicit Spine `:` Node**:
   A binary Cartesian tree cannot represent 3-child `c ? t : e` if `:` is elided (eliding `:` would leave `t` at $d_? + 1$ orphaned onto leaf `e`!). Instead, Pass A2 pairs `?` with its matching `:` as a nested Dyck pair, **incrementing subexpression depth $d_i$ by $+1$ strictly on tokens inside `( ? ... : )` while keeping BOTH `?` and `:` in the stream at enclosing depth $d_?$ as right-associative (`+i`) operators** ($p(?) = p(:) = 2$ in C++20 where `c ? a = 1 : b = 2` is valid; $p(?) = p(:) = 3 > p(\texttt{=}) = 2$ in ISO C11/C23):
   - Because $i_? < i_:$ at equal $(d_?, p)$, $W(?) < W(:)$, so `?` always becomes the parent of `:`, with condition `c` as `?`'s left child, isolated middle branch `t` (at depth $d_? + 1$, permitting comma expressions `c ? x, y : z`) as `:`'s **left child**, and false branch `e` as `:`'s **right child**: **`(? L:c R:(: L:t R:e))`**!
   - Both nested middle ternaries `a ? b ? c : d : e` $\to$ `(?1 L:a R:(:1 L:(?2 L:b R:(:2 L:c R:d)) R:e))` and chained else ternaries `a ? b : c ? d : e` $\to$ `(?1 L:a R:(:1 L:b R:(?2 L:c R:(:2 L:d R:e))))` fall out with 100% standard compliance!

#### 64-Bit Total-Order Precedence Key & ANSV Min-Cartesian Theorem
Within each expression span $t_0 \dots t_{m-1}$, let $d_i = d_{()}(i) + d_{[]}(i) + d_{?:}(i)$ be the subexpression bracket depth, and let $p(i) \in \{1, \dots, 18\}$ be C++20 operator precedence (`1` = `,`, `2` = `=`/`+=`/`?:`/`throw`, `4` = `||`, ..., `13` = `+`/`-`, `14` = `*`/`/`/`%`, `15` = prefix unary / `(Type)` cast, `16` = postfix `.`/`->`/call/subscript, `17` = `::`; leaf operands get $p = 255$, transparent parens are elided):
$$W(i) \;=\; \begin{cases} (d_i \ll 40) \;\mid\; (p(i) \ll 32) \;\mid\; (\text{UINT32\_MAX} - i) & \text{if } t_i \text{ is left-associative}, \\[4pt] (d_i \ll 40) \;\mid\; (p(i) \ll 32) \;\mid\; i & \text{if } t_i \text{ is right-associative or leaf}. \end{cases}$$
Every $W(i)$ in a TU is **strictly distinct** because bits `[31:0]` encode a bijection of token index $i$. By the **Gabow–Bentley–Tarjan / Berkman–Schieber–Vishkin Theorem**, let:
$$L[i] = \max \{ j < i \mid W(j) < W(i) \}, \qquad R[i] = \min \{ j > i \mid W(j) < W(i) \}$$
(with $\bot$ if empty). Then the exact AST parent of every expression node $i$ is:
$$\text{parent}[i] \;=\; \begin{cases} \bot & \text{if } L[i] = \bot \land R[i] = \bot \quad (\text{expression root}), \\ R[i] & \text{if } L[i] = \bot, \\ L[i] & \text{if } R[i] = \bot, \\ \arg\max_{j \in \{L[i],\, R[i]\}} W(j) & \text{otherwise } (\text{left child if } \text{parent}[i] = R[i],\text{ right child if } L[i]). \end{cases}$$
Computing $(L[i], R[i])$ via warp-cooperative monotonic range-minimum tournament trees runs in **$O(n)$ work and $O(\log n)$ span** with zero per-thread parser stacks.

---

### 3.4 Pass A4 — Tarjan–Vishkin Euler-Tour Tree Scans & Closed-Form Affine Struct Layout Monoid

#### Part A4.1 — Zero-Atomic Radix-Sorted Euler-Tour Scope Intervals (`futhark-containers`)
Following `futhark-containers` (`tree/euler_tour.fut:10-108`), `gpucc` v2 constructs the Tarjan–Vishkin Euler tour across `parent[v]` arrays with **zero atomic operations**: radix-sorting `(parent[v], v)` groups children contiguously to populate `first_child[v]` and `next_sibling[v]` in $O(1)$ neighbor checks. Each node $v \neq \text{root}$ induces two directed Euler-tour edges $e_{\text{down}}(v) = (\text{parent}[v] \to v)$ and $e_{\text{up}}(v) = (v \to \text{parent}[v])$, whose next-edge pointer $\text{succ}(e)$ is determined locally in **$O(1)$ parallel lookup**:
$$\text{succ}(p \to v) = \begin{cases} (v \to \text{first\_child}[v]) & \text{if } \text{first\_child}[v] \neq \bot, \\ (v \to p) & \text{otherwise}, \end{cases} \qquad \text{succ}(v \to p) = \begin{cases} (p \to \text{next\_sibling}[v]) & \text{if } \text{next\_sibling}[v] \neq \bot, \\ (p \to \text{parent}[p]) & \text{otherwise}. \end{cases}$$
Euler-tour list ranking (`O(N)` work / `O(\log N)` span) yields every scope or dominator node $v$'s half-open/closed interval $(\text{lp}[v], \text{rp}[v])$ (`tin`/`tout`), turning lexical scope containment, AST subtree ancestry, and SSA dominance checks into **$O(1)$ integer comparisons (`lp[v] <= lp[u] && lp[u] < rp[v]`)**!

#### Part A4.2 — Closed-Form 3-Tuple Affine Struct Layout Monoid & Power-of-Two Precondition
Sequential compilers compute `struct` field offsets iteratively via $x_{i+1} = \text{align}(x_i, a_i) + s_i$, where $\text{align}(x, a) = \lceil x / a \rceil \cdot a$.

- **Explicit Domain Precondition (Power-of-Two Divisibility Chain)**:
  Closed-form $O(1)$-state composition of alignment maps requires that for every pair of alignments $(a_1, a_2)$, **either $a_1 \mid a_2$ or $a_2 \mid a_1$** (which holds iff all alignments belong to the dyadic chain $\{2^k \mid k \in \mathbb{N}\}$). *Why*: if $a_1 = 2$ and $a_2 = 3$ ($a_1 \nmid a_2, a_2 \nmid a_1$), $\text{align}(\text{align}(x, 2) + s_1, 3) - x$ has minimal period $\text{lcm}(2, 3) = 6$ with two distinct step sizes, escaping any single-alignment closure!
  **ISO Standard Guarantee**: ISO C11 §6.2.8, C23 §6.2.8, and C++20 `[basic.align]` *mandate* that every fundamental alignment, `alignas(N)` / `_Alignas(N)`, GNU `__attribute__((aligned(N)))`, `#pragma pack(2^k)` (`k \in \{0..4\}`), and ELF `sh_addralign` is a **positive power of two** (`a.is_power_of_two()`). Any non-power-of-two user attribute (`alignas(3)`) is rejected as a hard semantic diagnostic prior to Pass A4.2; `#pragma pack(1)` (`__attribute__((packed))`) trivially uses $a_i = 1 = 2^0 \in S_{\text{layout}}$.

> **Critical Mathematical Subtlety (Why Naive 2-Tuples $(a, s)$ Fail Associativity!)**:
> A single field's advance map is $g_{a, s}(x) = \text{align}(x, a) + s$. It is tempting to assume $g_{a_2, s_2} \circ g_{a_1, s_1}$ has the 2-parameter form $g_{\max(a_1, a_2),\, s_{12}}(x)$. **That is false whenever $a_1 < a_2$!**
> *Counterexample*: Consider `uint16_t` ($a_1 = 2, s_1 = 2$) followed by `uint32_t` ($a_2 = 4, s_2 = 4$). Composing $g_{4,4}(g_{2,2}(x)) = \text{align}(\text{align}(x, 2) + 2, 4) + 4$ yields $8$ at $x = 0$, **$8$ at $x = 1$** (after a `char` field, `uint16_t` lands at $2..4$ and `uint32_t` lands at $4..8$), $8$ at $x = 2$, and $12$ at $x = 3$. No 2-parameter function $\text{align}(x, 4) + s$ can equal $8$ at both $x = 0$ and $x = 1$!

By introducing a **pre-alignment phase residue $p \in [0, a)$**, we obtain an **exact, injective, closed-form 3-tuple monoid**:
- **Carrier Set**:
  $$S_{\text{layout}} \;=\; \bigl\{\, (p, a, s) \in \mathbb{N} \times \mathbb{N} \times \mathbb{N} \;\big|\; a = 2^k,\; k \in \mathbb{N},\; 0 \le p < a \,\bigr\},$$
  representing the exact integer function $f_{p, a, s}: \mathbb{Z} \to \mathbb{Z}$ defined by:
  $$f_{p, a, s}(x) \;=\; \text{align}(x + p,\; a) + s.$$
- **Single-Field Embedding**: Any non-bitfield member with alignment $a_i = 2^{k_i}$ and byte size $s_i$ embeds as $(0, a_i, s_i)$.
- **Identity Element**: $e_{\text{layout}} = (0, 1, 0)$, since $f_{0, 1, 0}(x) = \text{align}(x + 0, 1) + 0 = x$.
- **Exact Binary Operator ($\otimes$)**:
  Given $(p_1, a_1, s_1)$ and $(p_2, a_2, s_2)$, let $a = \max(a_1, a_2)$ and $m = s_1 + p_2$. There are two power-of-two divisibility cases:
  1. **Case $a_1 \ge a_2$ ($a_2 \mid a_1$)**: Since $\text{align}(x + p_1, a_1)$ is a multiple of $a_1$, it is already a multiple of $a_2$, so $\text{align}(\text{align}(x + p_1, a_1) + m, a_2) = \text{align}(x + p_1, a_1) + \text{align}(m, a_2)$. Thus:
     $$a_{12} = a_1, \qquad p_{12} = p_1, \qquad s_{12} = \text{align}(s_1 + p_2,\; a_2) + s_2.$$
  2. **Case $a_1 < a_2$ ($a_1 \mid a_2$)**: Using the exact ceiling division identity $\lceil (\lceil u / a_1 \rceil a_1 + m) / a_2 \rceil = \lceil (u + \text{align}(m, a_1)) / a_2 \rceil$ for $a_1 \mid a_2$, let $P = p_1 + \text{align}(s_1 + p_2,\; a_1)$, and split $P$ modulo $a_2$ into $p_{12} = P \ \& \ (a_2 - 1) \in [0, a_2)$ and aligned quotient $Q = P \ \& \ \neg(a_2 - 1)$:
     $$a_{12} = a_2, \qquad p_{12} = P \ \& \ (a_2 - 1), \qquad s_{12} = \bigl(P \ \& \ \neg(a_2 - 1)\bigr) + s_2.$$
- **Proof of Associativity**:
  First, the map $\Phi: S_{\text{layout}} \to \mathbb{Z}^{\mathbb{Z}}$ sending $(p, a, s) \mapsto f_{p, a, s}$ is **injective**: $f_{p,a,s}(x)$ is piecewise-constant on blocks of length $a$ with jump height $+a$ (uniquely recovering $a$), jumps between $x$ and $x+1$ iff $x \equiv (-p) \bmod a$ (uniquely recovering $p \in [0, a)$), and satisfies $f_{p,a,s}(0) = \mathbf{1}_{[p > 0]} \cdot a + s$ (uniquely recovering $s$). Second, in both Case 1 and Case 2 above, $\Phi((p_1, a_1, s_1) \otimes (p_2, a_2, s_2)) = f_{p_2, a_2, s_2} \circ f_{p_1, a_1, s_1}$. Since function composition on $\mathbb{Z}^{\mathbb{Z}}$ is associative and $\Phi$ is an injective homomorphism into $(\mathbb{Z}^{\mathbb{Z}}, \circ^{\text{op}}, \text{id}_{\mathbb{Z}})$, $(S_{\text{layout}}, \otimes, (0, 1, 0))$ is strictly associative! $\blacksquare$
- **Extracting Exact Field Offsets, SysV/AAPCS64 Bitfields & C++ Itanium `dsize` / Empty-Class Rules**:
  - *Pure Non-Bitfield Structs (>98% of records)*: A segmented exclusive scan produces prefix $(p_{<i}, a_{<i}, s_{<i})$ before field $i$, yielding $\text{end}_{<i} = \mathbf{1}_{[p_{<i} > 0]} \cdot a_{<i} + s_{<i}$, exact byte offset $\text{offset}_i = \text{align}(\text{end}_{<i}, a_i)$, and record alignment $A = \max(a_{\text{explicit}}, a_{\text{all}})$.
  - *SysV AMD64 & AAPCS64 Bitfield Straddle Rule*: Bitfields cannot be pre-coalesced independently of preceding byte residues—for example, in `struct { char c; int b1:20; }`, `b1` packs at bits `[8..28)` inside the *first* 32-bit `int` unit (`sizeof == 4`), whereas `{ char c; int b1:20; int b2:10; }` straddles bit 32 and advances `b2` to bit 32 (`sizeof == 8`)! `AffineLayoutMonoid` scans all non-bitfield segments in parallel to deliver the exact incoming bit cursor `8 * end_{<run}` into each bitfield run, which then places `T b : w` at `bit_off` if `(bit_off / (8*s_T)) == ((bit_off + w - 1) / (8*s_T))` (else `align(bit_off, 8*a_T)`), handles `T : 0` zero-width alignment barriers, and excludes unnamed bitfields from updating $A$ per SysV ABI!
  - *C++ Empty Classes & Itanium Tail-Padding (`dsize` vs. `sizeof`)*: Final size is `sizeof(S) = align(end_all, A)` in GNU C (where `struct {}` has size `0`) and **`sizeof(S) = max(1, align(end_all, A))`** in ISO C++ (`sizeof(Empty) == 1`)! For C++ inheritance and `[[no_unique_address]]`, `TypePool` records both `sizeof(S)` and unpadded **`dsize(S) = end_all`** (`nvsize`), allowing derived classes to pack members into base tail-padding and apply Empty Base Optimization (`0` bytes)!

```rust
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct AffineLayoutMonoid {
    pub p: u32,     // Pre-offset residue: 0 <= p < a
    pub a: u32,     // Power-of-two alignment: 1, 2, 4, 8, 16, ...
    pub s: u64,     // Post-alignment byte advance
}

#[inline(always)]
const fn align_up(x: u64, a: u64) -> u64 {
    (x + (a - 1)) & !(a - 1)
}

impl Monoid for AffineLayoutMonoid {
    const IDENTITY: Self = Self { p: 0, a: 1, s: 0 };

    #[inline(always)]
    fn combine(self, rhs: Self) -> Self {
        let a1 = self.a as u64;
        let a2 = rhs.a as u64;
        let m  = self.s + (rhs.p as u64);
        if a1 >= a2 {
            Self {
                p: self.p,
                a: self.a,
                s: align_up(m, a2) + rhs.s,
            }
        } else {
            let big_p = (self.p as u64) + align_up(m, a1);
            Self {
                p: (big_p & (a2 - 1)) as u32,
                a: rhs.a,
                s: (big_p & !(a2 - 1)) + rhs.s,
            }
        }
    }
}
```

---

### 3.5 Pass A5 — Pre-SSA `(Gen, Kill)` Semiring Scans & Boissinot Dominance-Forest SSA Liveness

`gpucc` v2 cleanly separates **pre-SSA mutable local-variable dataflow** ($W \le 128$ `alloca` slots during `mem2reg` / dead-store elimination) from **post-SSA virtual-register liveness** ($N$ up to $10^5$ SSA values during Chordal Register Allocation)—avoiding both $\Theta(N^2 / W)$ dense bitvector blowup on mega-functions and SSA $\phi$/block-argument edge-copy anomalies!

#### Part A5.1 — Pre-SSA Local `alloca` `(Gen, Kill)` Semiring ($U = \{0, \dots, W-1\}$, `u64x2`)
Each pre-SSA instruction or region defines an affine Boolean transfer map $T_{g, k}(X) = g \cup (X \setminus k)$ over local `alloca` slots:
- **Multiplicative ($\otimes$) & Additive ($\oplus$) Semiring**:
  $$(g_1, k_1) \otimes (g_2, k_2) \;=\; \bigl(g_1 \cup (g_2 \setminus k_1),\;\; k_1 \cup k_2\bigr), \qquad (g_1, k_1) \oplus (g_2, k_2) \;=\; \bigl(g_1 \cup g_2,\;\; k_1 \cap k_2\bigr),$$
  with $e_{\otimes} = (\emptyset, \emptyset)$ and $e_{\oplus} = \bot$. *(Forward reaching definitions uses the opposite monoid $(g_1, k_1) \otimes^{\text{op}} (g_2, k_2) = (g_2 \cup (g_1 \setminus k_2),\, k_1 \cup k_2)$ via a forward prefix scan.)*
- **Proof of Associativity, Distributivity & Diagonal Idempotence**:
  Using $g_3 \setminus (k_1 \cup k_2) = (g_3 \setminus k_2) \setminus k_1$ and $(A \setminus C) \cup (B \setminus C) = (A \cup B) \setminus C$, $((g_1, k_1) \otimes (g_2, k_2)) \otimes (g_3, k_3) = (g_1, k_1) \otimes ((g_2, k_2) \otimes (g_3, k_3))$, and $T_1(X) \cup T_2(X) = T_{g_1 \cup g_2,\, k_1 \cap k_2}(X)$. Moreover, every diagonal element satisfies $L \otimes L = (g \cup (g \setminus k), k \cup k) = L$. $\blacksquare$
- **Exact Control-Flow Rules (`while` $L^*$, `do-while` $L^+$, `break`/`return` Exits, & `goto` Fallback)**:
  - *Acyclic blocks & `scf.if`*: 1-pass segmented scan + $\oplus$ branch join.
  - *`do-while` (1+ trips) vs. `while` (0+ trips) & internal `break`/`return`*: Because `do-while` always executes at least once, its entry transfer uses **Kleene-plus $L^+ = \bigoplus_{m \ge 1} L^{\otimes m} = L = (G_{\text{body}}, K_{\text{body}})$** (preserving $K_{\text{body}}$ so variables unconditionally initialized inside `do { x = 1; } while(c);` are never falsely live-in!), whereas 0-trip `while` entry uses $L^* = e_{\otimes} \oplus L = (G_{\text{body}}, \emptyset)$. Any mid-loop `break`, `continue`, or `return` statement jumps out via constant exit-transfer $(X_{\text{target}}, U)$ (killing sequential fallthrough past the jump while injecting $X_{\text{target}}$ at the exact prefix before later body kills!). Unstructured `goto` CFGs run monotone bitmask fixed-point rounds over the *condensed basic-block graph*.

#### Part A5.2 — Boissinot 2-Pass SSA Liveness Forest (Exact Block-Arg Edges & $O(N)$ Memory!)
Once `mir` is in SSA form with `MirBlock` parameters (`hdr(p_phi)` receiving `br hdr(p_next)`), edge arguments act as **parallel copies on CFG edges** rather than diagonal `(Gen, Kill)` maps: naive loop closure $L^*$ would falsely mark `p_phi` live before `hdr` and across `br hdr(p_next)` (making `p_phi` interfere with `p_next`!), and multi-parameter shift loops `(a_phi, b_phi) <- (b_phi, c_inv)` are non-idempotent ($T^2 \neq T$).

`gpucc` v2 instead implements **Boissinot, Darte, Rastello, Dinechin & Guillon's SSA Dominance-Forest Liveness Algorithm** (*CGO 2008*), requiring **zero per-SSA-value bitvectors**:
1. **Block-Level Precomputation ($B$ blocks, $B \ll N$)**: Combine Pass A4.1's dominance Euler-tour intervals `[\text{tin}[B], \text{tout}[B])` with the Tarjan–Havlak loop-nesting forest and acyclic forward-DAG reachability matrix `ReachesDAG[B_p, B_u]` ($B \le 256$ blocks $\implies$ 4 `u64` words per block).
2. **Exact Edge-Local Block-Arg Semantics**: A block parameter `p_phi` of `hdr` is defined at `ENTRY(hdr)`; an incoming branch argument `br hdr(p_next)` places its use of `p_next` strictly on the **outgoing latch edge of the predecessor block** (after the predecessor's instructions, *before* `ENTRY(hdr)`!).
3. **Exact Boissinot Theorem 1 ($O(|\text{Uses}(v)|)$ Liveness & Max-Pressure Scan)**:
   Let $v$ be defined at program point $d_v \in B_d$, and query program point $q \in B_q$ ($q \neq d_v$). Define $H_q \in \text{Loops}(B_q) \cup \{\bot\}$ as the header of the **maximal** (outermost) natural loop containing $B_q$ that is **strictly dominated** by $B_d$ ($\text{tin}[B_d] < \text{tin}[H_q]$), or $H_q = \bot$ if $B_q$ lies in no loop strictly dominated by $B_d$. By **Boissinot et al. (CGO 2008, Theorem 1)**, $v$ is live at $q$ **iff**:
   - **(i) Strict Dominance**: $d_v$ strictly dominates $q$ (`tin[B_d] <= tin[B_q] < tout[B_d]`, and `pos(d_v) < pos(q)` when $B_d = B_q$), **and**
   - **(ii) Loop-Lifted Forward-DAG Reachability** to at least one use $u \in \text{Uses}(v)$ (located in $B_u$):
     $$\begin{cases} \bigl(B_q = B_u \land \text{pos}(q) \le \text{pos}(u)\bigr) \;\lor\; \bigl(B_q \neq B_u \land \text{ReachesDAG}^+[B_q, B_u]\bigr) & \text{if } H_q = \bot, \\[4pt] \bigl(B_u = H_q\bigr) \;\lor\; \text{ReachesDAG}^+[H_q, B_u] & \text{if } H_q \neq \bot! \end{cases}$$
   *Verified across all 4,464 `(def, use, query)` triples of nested-loop reducible CFGs against instruction-level BFS*:
   - **Post-Loop Exit Uses**: If $v$ is defined in `entry`, loop is `hdr <-> body`, and $v$ is used only after the loop in `exit`, then for $q \in \text{body}$, $H_q = \text{hdr} \neq \bot$ and $\text{ReachesDAG}^+[\text{hdr}, \text{exit}] = \text{True}$, keeping $v$ live throughout `hdr` and `body`!
   - **Zero False Block-Arg Interference**: For `p_phi` defined at `ENTRY(hdr)` ($B_d = \text{hdr}$), `hdr` does *not* strictly dominate `hdr`, so $H_q = \bot$ inside `body`; `p_phi` is never live in `entry` and dies immediately after its last use in `body` *before* `br hdr(p_next)` (zero interference with `p_next`!).
   - **Multi-Stage Shift Loops**: Outer values like `c_inv` ($B_d = \text{entry}$, edge-used in `body`) have $H_q = \text{hdr} \neq \bot$ and $\text{ReachesDAG}^+[\text{hdr}, \text{body}] = \text{True}$, marking all of `L(hdr)` live in **$O(1)$ without multi-round iteration**, while per-block live-set counts $|\text{Live}(q)|$ accumulate via a 1-pass interval difference-array scan in **$O(N)$ work and $O(N)$ space**!

---

### 3.6 Boundary of Pure Scans — Bulk-Synchronous Relational Fixed-Point Rounds

A foundational theorem of formal language theory states that single-pass monoid homomorphisms recognize regular languages (and with Dyck/ANSV tree reductions, unambiguous operator-precedence/visibly-pushdown grammars). Three core C/C++20 mechanisms **provably cross this boundary** because earlier declarations dynamically alter the grammar or token stream of later code:

```mermaid
flowchart LR
    SCAN["Pure Associative Scans (Passes A1-A5): O(n) Work, O(log n) Span"]
    JOIN["GPU Relational Fixed-Point Engine: RadixSort + Hash/Merge Join + Segmented Expand"]
    AMB["1. C/C++ Type vs Value Ambiguity: T * x; and (T) -x"]
    MAC["2. Recursive Macro Expansion: Dave Prosser Blue-Paint HideSets"]
    TPL["3. C++20 Templates & constexpr: Demand-Driven Frontier Rounds"]

    SCAN --> JOIN
    JOIN --> AMB
    JOIN --> MAC
    JOIN --> TPL
    AMB -->|"1 Patch Round"| SCAN
    MAC -->|"d <= 6 Expand Rounds"| SCAN
    TPL -->|"k <= 8 Instantiation Rounds"| SCAN
```

Rather than retreating to per-thread recursive-descent parsers, `gpucc` v2 adopts Mojo's **3-phase lazy frontend staging** (`1a` top-level/member name registration $\to$ `1b` signature & type resolution $\to$ `1c` function-body lowering) powered by **Bulk-Synchronous Relational Fixed-Point Rounds** (`RadixSort` + `HashJoin` + `futhark-segmented`'s atomic-free 1-to-$k$ `expand` primitive `exscan (+) -> scatter -> scan max` from `futhark-segmented/segmented.fut:58-76`):

1. **C/C++ Context-Sensitive Grammar Ambiguities (`T * x;` vs `a * b;`, `(T) -x`, Point-of-Declaration & Reopened Namespaces)**:
   - In `T * x;`, `*` is a pointer declarator iff `T` resolves in the enclosing Euler-tour scope $[\text{tin}, \text{tout})$ to a type symbol (`TYPEDEF`, `STRUCT`/`CLASS`, `ENUM`, or `TYPE_TEMPLATE_PARAM`), and binary multiplication iff `T` resolves to a value (`VAR`, `FUNC`, `ENUM_CONST`). Similarly, `A<B, C>(x)` opens a template argument list iff `A` resolves to a `TEMPLATE` symbol!
   - **2-Round Relational Resolution with Point-of-Declaration & Namespace Merging**:
     - *Round 1*: Extract all scope-introducing declarations via Pass A2's structural Dyck skeleton, assign reopened `namespace N { ... }` blocks a shared `CanonicalNsId(u32)` (`owner_sym`) so split namespace declarations merge into one lookup partition, and build the Euler-tour scope intervals (Pass A4.1).
     - *Round 2*: Parallel relational join of every identifier token `(ident_hash, tok_tin, use_tok_id)` against enclosing scopes selects the **innermost visible binding** satisfying **point-of-declaration ordering `sym.decl_tok < use_tok_id`** in block/file/namespace scopes—while *exempting* complete C++ `class`/`struct` member scopes inside method bodies, default arguments, and in-class initializers per ISO C++20 `[basic.scope.class]`! With exact `SymRole` attached to every token, Pass A2b splits `< ... >` templates, Pass A3's neighbor-aware P1–P4 builds exact expression ASTs, and `Type * ident` vs `val * val` resolves with zero backtracking!
2. **Recursive Preprocessor Macro Expansion (Exact Interned `HideSetId(u32)` Small-Sets)**:
   - Arbitrary C/C++ macros can construct new macro invocations (`CAT(FOO, _BAR)(x)`), governed by Dave Prosser's C99/C++20 "blue-paint" `HideSet` algorithm. *(Note: Probabilistic 64-bit Bloom masks are **never** used for hide-sets, as a $1/64 \approx 1.56\%$ hash collision mod 64 would falsely suppress valid nested macros in boost/Linux headers!)*
   - Instead, each token carries an exact **interned `HideSetId(u32)`** (`HideSetId(0) = \emptyset`) indexing a hash-consed pool of sorted `MacroId(u32)` small-sets (depth typically $\le 8$). In round $r = 1 \dots d$ ($d \le 4$ for 99.8% of code), active `TK_IDENT` tokens with `macro_id ∉ HideSet(tok.hide_set_id)` join against `MacroTable`, expand via `futhark-segmented` `expand`, assign replacement tokens the exact interned set **`(HideSet(open_tok) ∩ HideSet(close_rparen_tok)) ∪ {macro_id}`** (Dave Prosser's exact intersection rule!), and apply `#` / `##` pasting until `active_expansions == 0`.
3. **C++20 Template Instantiation & `constexpr` Evaluation**:
   - Modelled as **Datalog / Relational Semi-Naive Evaluation** in VRAM:
     - Each round collects uninstantiated `(TemplateSymId, CanonicalTypeTupleHash128)` demands emitted by `hir` typechecking across **all TUs in the compilation wave**.
     - `radix_sort_pairs` + segmented compaction deduplicates identical instantiations across the entire wave.
     - Parallel `SegmentedExpand` clones the template's flat `hir` region subarray `[op_start .. op_end)` and substitutes `TypeId` parameters in parallel.
     - Non-type template arguments (`std::integral_constant`, `if constexpr`, array bounds, `static_assert`) execute on a warp-vectorized stackless `mir` bytecode `constexpr` interpreter (1 thread per independent `constexpr` query, with hard step budget for SFINAE/`requires`-clause evaluation).

---

## 4. Columnar Multi-Level Dialect Schemas ("Flat-MLIR")

### 4.1 Core Arena & Handle Invariants

All four IR levels obey strict data-oriented invariants designed for 128-bit (`uint4` / `uvec4`) and 256-bit GPU memory coalescing:
- **Zero Raw Pointers Inside IR Nodes**: Every cross-reference uses a 32-bit strongly typed index (`OpId(u32)`, `TypeId(u32)`, `SymId(u32)`, `RegionId(u32)`, `BlockId(u32)`, `StrId(u32)`, `ExtraId(u32)`), reserving `u32::MAX` (`NONE`) as the sentinel.
- **Fixed 16-Byte or 32-Byte Node Stride + Side-Band `extra_args: ArenaSlice<u32>`**: 94% of IR operations have $\le 2$ inline operands (`lhs`, `rhs`); variadic operations (function calls, aggregate initializers, template argument tuples, `switch` tables, block arguments) store `(extra_off: u32, extra_len: u16)` indexing a contiguous `u32` side-band buffer.
- **Interned Global Type & String Pools**: Types and identifiers are hash-consed across the entire multi-TU wave (`TypeId` `0..31` reserved for builtins `void`, `bool`, `i8..i128`, `u8..u128`, `f16`, `bf16`, `f32`, `f64`, `f80`), enabling $O(1)$ type equality `t1 == t2`!

```rust
#[repr(transparent)] #[derive(Copy, Clone, Eq, PartialEq, Pod, Zeroable)] pub struct OpId(pub u32);
#[repr(transparent)] #[derive(Copy, Clone, Eq, PartialEq, Pod, Zeroable)] pub struct TypeId(pub u32);
#[repr(transparent)] #[derive(Copy, Clone, Eq, PartialEq, Pod, Zeroable)] pub struct SymId(pub u32);
#[repr(transparent)] #[derive(Copy, Clone, Eq, PartialEq, Pod, Zeroable)] pub struct RegionId(pub u32);
#[repr(transparent)] #[derive(Copy, Clone, Eq, PartialEq, Pod, Zeroable)] pub struct BlockId(pub u32);
#[repr(transparent)] #[derive(Copy, Clone, Eq, PartialEq, Pod, Zeroable)] pub struct StrId(pub u32);
```

---

### 4.2 `tok` Dialect — Coalesced Token SoA & Flat Dyck Forest

Produced by Passes A1 and A2, `tok` replaces v1's single-brace `TokenStreamSoA` with a complete multi-delimiter forest and compressed 64-bit source provenance (preserving exact macro expansion chains for Clang-compatible diagnostics and DWARF `.debug_line`):

```rust
/// Pure SoA token columns for maximum bandwidth during selective scans
/// (e.g., Pass A2 reads ONLY `kinds` at 1 byte/token!). 136 bytes total, zero implicit padding.
#[repr(C)]
pub struct TokDialectArena {
    pub num_tokens:   u32,
    pub num_tus:      u32,                  // Explicit +4..+8 field (eliminates 4B implicit padding before ArenaSlice!)
    pub kinds:        ArenaSlice<u8>,       // [num_tokens] TokKind (C23 + C++20 + CUDA <<< >>>)
    pub sym_roles:    ArenaSlice<u8>,       // [num_tokens] SymRole {Unknown, Type, Template, Value, Ns}
    pub flags:        ArenaSlice<u16>,      // [num_tokens] Literal suffixes, leading-space, splice bits
    pub src_off:      ArenaSlice<u32>,      // [num_tokens] Byte offset into VFS / PP slab
    pub src_len:      ArenaSlice<u32>,      // [num_tokens] Token byte length
    pub payload:      ArenaSlice<u64>,      // [num_tokens] Interned StrId/hash, u64 int, or f64 bits
    pub src_loc:      ArenaSlice<u64>,      // [num_tokens] Packed (vfs_file_id:20 | line:24 | col:12 | macro_exp_id:8)
    pub dyck:         ArenaSlice<DyckNode>, // [num_tokens] 16B flat delimiter & ANSV parent table
}

/// 16-byte aligned structural index entry per token (Pass A2 + Pass A3).
#[repr(C, align(16))]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct DyckNode {
    pub match_tok:  u32, // Matching close/open token for {}, (), [], <<<>>>, <> (u32::MAX if non-delim)
    pub parent_tok: u32, // Enclosing open delimiter (Pass A2) or ANSV Cartesian parent (Pass A3)
    pub depth_brace: u16, // Exact {} depth within TU
    pub depth_sub:   u16, // Exact () + [] + <> subexpression depth
    pub tu_id:       u32, // Owning Translation Unit index in wave
}
```

---

### 4.3 `hir` Dialect (`ClangIR`-Inspired) — Scopes, Templates, RAII Cleanups & Cross-TU Monomorphization

`hir` is the unified high-level semantic representation shared by **C11/C23**, **C++20**, and **CUDA (`.cu`)**. Inspired by LLVM's `ClangIR` (`CIR`), `hir` preserves structured control flow, hierarchical scopes, overload sets, uninstantiated template regions, RAII lifetime boundaries, and CUDA execution spaces before any target ABI lowering occurs.

```rust
/// CUDA & Heterogeneous Execution Space bitflags attached to every HirSym and HirOp.
pub mod exec_space {
    pub const HOST:          u8 = 0b0001; // Default C/C++ or explicit __host__
    pub const DEVICE:        u8 = 0b0010; // __device__
    pub const HOST_DEVICE:   u8 = 0b0011; // __host__ __device__ (constexpr implies HOST_DEVICE under --expt-relaxed-constexpr)
    pub const GLOBAL_KERNEL: u8 = 0b0100; // __global__ kernel entry point
}

/// 32-byte aligned HIR Operation node (2x 128-bit coalesced vector loads).
#[repr(C, align(32))]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct HirOp {
    pub opcode:     u16,      // HirOpcode (DeclVar, Call, OverloadCall, KernelLaunch, CleanupScope, If, Loop, ...)
    pub flags:      u16,      // lvalue/xvalue/prvalue category, constexpr, noexcept, atomic-order
    pub ty:         TypeId,   // Canonical result TypeId (or dependent TypeId inside uninstantiated templates)
    pub lhs:        OpId,     // Child 0 / Condition / Callee / Target
    pub rhs:        OpId,     // Child 1 / Body RegionId / ExtraId offset
    pub aux:        u32,      // SymId, FieldIdx, Extra len, or inline u32 immediate
    pub scope_id:   u32,      // Enclosing HirScope index (for Euler-tour lookup & RAII unwinding!)
    pub src_loc:    u64,      // Exact source provenance
}

/// 32-byte aligned Hierarchical Scope & Euler-Tour Interval record (exact 32B, 0 implicit padding).
#[repr(C, align(32))]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct HirScope {
    pub kind:          u8,     // 0=TranslationUnit, 1=Namespace, 2=Record(struct/class), 3=Template, 4=Func, 5=Block, 6=Cleanup
    pub exec_space:    u8,     // Inherited / explicit execution space
    pub abi_lang:      u8,     // 0=C, 1=C++ (Itanium _Z mangling), 2=CUDA
    pub flags:         u8,     // Bit 0=ClassCompleteScope, Bit 1=AnonymousNs (sets is_tu_local!)
    pub parent_scope:  u32,    // Parent HirScope ID
    pub owner_sym:     SymId,  // Canonical Namespace / Class / Function SymId (merges reopened namespaces!)
    pub tin:           u32,    // Euler-tour preorder entry timestamp (Pass A4.1)
    pub tout:          u32,    // Euler-tour preorder exit timestamp  (Pass A4.1)
    pub cleanup_head:  OpId,   // Head of LIFO destructor / __attribute__((cleanup)) chain in this scope
    pub sym_range_off: u32,    // Start index in scope-sorted symbol directory
    pub sym_range_len: u32,    // Symbol count in scope directory (+28..+32: zero trailing padding!)
}

/// 32-byte aligned Unified Symbol Table record (exact 32B, 0 implicit padding).
#[repr(C, align(32))]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct HirSym {
    pub name:          StrId,    // Unqualified identifier StrId
    pub mangled_name:  StrId,    // Itanium C++ ABI mangled symbol (_Z...) or raw C / asm("...") label
    pub ty:            TypeId,   // Canonical TypeId
    pub scope_id:      u32,      // Defining HirScope
    pub body_region:   RegionId, // HIR RegionId for function body or uninstantiated template blueprint
    pub kind:          u8,       // Var, Func, OverloadSet, Record, Typedef, FunctionTemplate, ClassTemplate, Concept
    pub linkage:       u8,       // Internal, External, WeakODR, LinkOnceODR, ExplicitTemplateODR, ExternTemplateDecl, Common
    pub exec_space:    u8,       // HOST, DEVICE, HOST_DEVICE, GLOBAL_KERNEL
    pub storage:       u8,       // Auto, Static, ThreadLocal, CudaShared, CudaConstant, CudaManaged
    pub overload_next: SymId,    // Intrusive link within same-scope C++ OverloadSet (NONE if single)
    pub decl_tok:      u32,      // Point-of-declaration token index (+28..+32: enforces decl_tok < use_tok!)
}

/// 16-byte aligned Flat RAII & GNU Cleanup Interval record (exact 16B, 0 implicit padding).
#[repr(C, align(16))]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct HirCleanupScope {
    pub body_lp:        u32,      // Euler-tour entry timestamp at variable construction
    pub body_rp:        u32,      // Euler-tour exit timestamp of enclosing lexical block
    pub cleanup_region: RegionId, // Destructor / __attribute__((cleanup(fn))) call region
    pub nrvo_cond_slot: u16,      // Optional NRVO conditional destruction flag slot (u16::MAX if unconditional)
    pub kind_mask:      u8,       // Bit 0 = Normal exit, Bit 1 = Exception landingpad, 3 = All
    pub flags:          u8,       // Reserved / lifetime-extended temporary bit
}
```

#### Three High-Leverage `hir` Innovations (Contrasted Directly Against Upstream `ClangIR`)

1. **Flat 16-Byte `HirCleanupScope` Unifying GNU `__attribute__((cleanup))` & C++ RAII (`CIROps.td:1550`)**:
   In `gpucc` v1, Linux 6.12's `guard()` / `scoped_guard()` macros required bespoke hooks inside `gpu_func_codegen.cuh`. Borrowing the semantic design of upstream `ClangIR`'s `cir.cleanup.scope` (`normal | eh | all`, `clang/include/clang/CIR/Dialect/IR/CIROps.td:1550`)—but flattening its heap region tree into the 16-byte `#[repr(C, align(16))]` `HirCleanupScope` interval table above—C's `__attribute__((cleanup(fn)))` and C++'s automatic destructors (`~T()`) share **one unified lowering pass**:
   - Every variable with non-trivial destruction or `cleanup(fn)` records `[body_lp, body_rp)` spanning from its declaration `lp` to its enclosing block's `rp`.
   - Control-flow exits (`return`, `break`, `continue`, `goto`) query all enclosing `HirCleanupScope` intervals containing `lp[jump_site]` (`body_lp <= lp[jump] < body_rp`) that *do not* contain `lp[jump_target]`, emitting exact LIFO normal-exit cleanups (`kind_mask & Normal`)—and under `-fexceptions`, synthesizing landing-pad edges (`kind_mask & Eh`: `mir.landingpad` $\to$ `mir.resume`)!
2. **Parallel Itanium C++ ABI Mangling (`_Z...`)**:
   Because every `HirSym` knows its ancestor chain in `HirScope` (`namespace at::native::...`) and its interned `TypeId` DAG, mangled symbol strings (`_ZN2at6native...E`) are generated across all visible symbols in parallel by walking the bounded ancestor path + `TypeId` prefix encoding with local substitution table (`S_`, `S0_`, `St`, `Sa`, `Sb`, `Ss`, `Si`, `So`, `Sd`).
3. **ODR- & ISA-Sound Cross-TU Radix-Deduplicated Template Monomorphization (Overcoming `ClangIR`'s Post-`Sema` Limitation)**:
   In upstream `ClangIR` (`clang/lib/CIR/CodeGen/CIRGenModule.cpp:2906-2918`), `ClassTemplate`, `FunctionTemplate`, and `Concept` AST nodes are `break;` no-ops—`ClangIR` runs strictly *after* Clang's single-TU `Sema` has already duplicated template instantiation across hundreds of separate `cc -c` processes! By keeping Mojo `lit`/`kgen`-inspired **parametric pre-monomorphization template regions** directly in `hir`, `gpucc` v2 deduplicates C++ template instantiation across an entire multi-TU GPU wave while enforcing **strict ISO C++20 ODR, ISA/ABI flag isolation, and internal-linkage soundness** via a 384-bit `MonomorphKey` + structural argument tuple verification:
   $$\text{MonomorphKey} \;=\; \bigl(\text{TemplateDefHash}_{128},\;\; \text{CanonicalArgTupleHash}_{128},\;\; \text{CodegenAbiFlagsDigest}_{64},\;\; \text{PoiContextDigest}_{64}\bigr)$$
   - **Per-TU ISA & ABI Flag Isolation (`CodegenAbiFlagsDigest64`)**: Hashes target microarchitecture features (`-mavx512f` vs. `-msse4.2` / `-march=armv9-a`—critical for PyTorch `ATen/native/cpu/*.cpp.${ISA}.cpp` multi-ISA dispatch micro-batches so AVX-512 code never leaks into an SSE4.2 TU's COMDAT and triggers `SIGILL`!), `-fPIC`/`-fPIE`, `-fno-exceptions`, `-ffast-math`, `-fvisibility=*`, active `#pragma pack` / `abi_tag`, and CUDA `__CUDA_ARCH__`.
   - **Internal-Linkage, Friend-Injection & Anonymous-Namespace Quarantine**: Bottom-up bit propagation flags any template or argument referencing `namespace { ... }`, `static` internal-linkage entities, TU-local lambdas, `__FILE__`/`__COUNTER__`-tainted local types, or non-dependent `friend` function injections (`is_tu_local = 1`). When `is_tu_local == 1`, `PoiContextDigest64` mixes in `requesting_tu_id` and emits `STB_LOCAL` symbols—guaranteeing TU-private specializations never collide!
   - **Structural Argument Equality & Evaluated `constexpr` NTTPs**: Non-type template parameters are evaluated by the `constexpr` VM to canonical bit-patterns or global symbol IDs prior to 128-bit hashing, and hash-bucket matches verify exact structural `[u32]` argument-slice equality (zero hash-collision risk!).
   - **Partial/Explicit Specializations & `extern template`**: `PoiContextDigest64` hashes the visible partial/explicit specialization set for `TemplateSymId` plus POI ADL overload-set digests. TUs declaring `extern template class Foo<int>;` (`ExternTemplateDecl`) suppress local codegen while binding the resolved symbol; explicit instantiations (`template class Foo<int>;`, `ExplicitTemplateODR`) force `WeakODR` emission even if unreferenced locally.

---

### 4.4 `mir` Dialect — Structured SSA, `gpu.module` & Parallel `-O2` Optimizer

`hir` lowers to `mir`: a target- and language-independent **Static Single Assignment (SSA)** representation using **MLIR-style basic-block arguments** rather than fragile $\phi$-node predecessor lists (so parallel CFG edge splitting never invalidates $\phi$ arity).

```rust
/// 16-byte aligned MIR SSA Operation (1x 128-bit vector load/store; ValueId == OpId!).
#[repr(C, align(16))]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct MirOp {
    pub opcode: u8,     // MirOpcode: Add, Sub, Mul, Div, Fma, Icmp, Fcmp, Load, Store, Gep,
                        //            Call, Br, CondBr, Switch, ScfIf, ScfLoop, LandingPad, Ret, ...
    pub flags:  u8,     // nsw/nuw, fast-math, volatile, atomic-memorder, inbounds
    pub ty:     u16,    // Compact MirType (scalars/vectors/ptrs in 16b; >=0x8000 indexes TypePool)
    pub arg0:   u32,    // SSA ValueId 0 (OpId) or BlockId target
    pub arg1:   u32,    // SSA ValueId 1 (OpId), imm32, or ExtraId index
    pub aux:    u32,    // Offset, align, SymId, or branch ExtraId argument slice
}

/// 16-byte aligned MIR Basic Block descriptor (exact 16B, 0 implicit padding).
#[repr(C, align(16))]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct MirBlock {
    pub op_start:    u32, // First MirOp index in block
    pub op_count:    u32, // Number of MirOps in block
    pub param_count: u16, // Count of leading BlockParam MirOps at op_start..op_start+param_count (replaces Phi nodes!)
    pub loop_depth:  u16, // Natural loop nesting depth (weights spill cost by 10^loop_depth)
    pub idom_block:  u32, // Immediate dominator BlockId (computed directly from structured HIR!)
}
```

#### Parallel `-O2` Optimization Pipeline (Closing the `2.5x–7.25x` Runtime Gap)
Each `mir` function is independent, giving 30,000–150,000 parallel optimization tasks per wave (warp-cooperative execution: 1 warp per medium/large function, 1 sub-warp tile per tiny function):
1. **SROA + Structured `mem2reg` (1.5–4x Speedup on `mbedTLS` / `Lua`)**:
   Non-address-taken aggregates (`std::pair`, iterators, `span`, complex numbers, small structs $\le 64$B) are split into scalar `alloca`s (SROA). Because `hir` lowers structured `if`/`loop`/`switch` directly with known dominance frontiers, `alloca` loads/stores promote to SSA values + `MirBlock` parameters via a single segmented reaching-definition scan (Pass A5) without computing Lengauer–Tarjan dominators from scratch!
2. **Sparse Conditional Constant Propagation (SCCP) & Dead-Branch Pruning**:
   Evaluates lattice $\{\top, \text{Const}(c), \bot\}$ across SSA uses; essential for Linux kernel `BUILD_BUG_ON`, `__builtin_constant_p`, and C++20 `std::is_constant_evaluated()`.
3. **Parallel Hash-Consed Global Value Numbering (GVN)**:
   Computes 64-bit algebraic congruence hashes `(opcode, ty, norm_arg0, norm_arg1)` in dominance preorder (`tin`), eliminating redundant address arithmetic (`Gep`) and common subexpressions.
4. **Bottom-Up Call-Graph Leaf Inlining**:
   Topological levels of the call-graph DAG inline small functions (`op_count <= 48`, C++ getters/iterators, `static inline` helpers, and CUDA `__device__ __forceinline__` math functions) across simultaneous call-sites via `SegmentedExpand`.
5. **Host / Device Module Splitting (`MirModuleSplit`) & Barrier-Safe SIMT Optimization (`cuda-oxide`)**:
   Partitions `mir` functions by `ExecSpace`: `HOST` and `HOST_DEVICE` route to `host.mir`; `DEVICE`, `HOST_DEVICE`, and `GLOBAL_KERNEL` route to `gpu.module` (`device.mir`). Directly adopting the barrier-safety invariant discovered in `cuda-oxide` (`rustc-codegen-cuda/src/lib.rs:112-165`), `mir` marks all cooperative synchronization ops (`__syncthreads()`, `__syncwarp()`, SPIR-V `OpControlBarrier`, warp reductions/shuffles) with `MIR_FLAG_CONVERGENT | MIR_FLAG_NODUPLICATE`—explicitly disabling jump-threading, tail-duplication, and GVN/LICM code motion across barrier boundaries so SIMT warps can never deadlock on divergent barrier execution!

---

### 4.5 `lir` Dialect — Table-Driven ISel, Chordal SSA RegAlloc & Multi-Target Emitters

```rust
/// 16-byte aligned Low-Level Machine IR instruction (exact 16B, 0 implicit padding).
#[repr(C, align(16))]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct LirInst {
    pub target_op:  u16, // Target-specific machine opcode enum
    pub flags:      u8,  // SetFlags, MemSizeLog2, AddrMode
    pub dst_reg:    u8,  // Physical destination register ID after RegAlloc (0xFF = none)
    pub src0_reg:   u8,  // Physical source register 0
    pub src1_reg:   u8,  // Physical source register 1 / index reg
    pub src2_or_cc: u8,  // Physical source register 2 (FMA / CSEL) or condition code
    pub reloc_kind: u8,  // Target relocation kind (0 = none)
    pub aux:        u32, // SymId (when reloc_kind != 0) or ExtraId
    pub imm:        i32, // Signed 32-bit displacement / immediate / branch target offset
}

/// Parallel 16-byte 32-bit Virtual-SSA Register SoA column active only prior to RegAlloc
/// (supports mega-functions up to 2^32 SSA values without a 16-bit 65,535 vreg ceiling!).
#[repr(C, align(16))]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct LirVregs {
    pub dst:  u32,
    pub src0: u32,
    pub src1: u32,
    pub src2: u32,
}
```

#### ABI-Aware SSA Chordal Register Allocation (Zero Iterative Graph-Coloring Spill Loops!)
Traditional Chaitin–Briggs graph-coloring allocators build $O(V^2)$ interference matrices and iterate build-coalesce-spill-rebuild loops—catastrophic for GPU memory and warp divergence. `gpucc` v2 exploits **Hack, Grund & Goos's SSA Chordality Theorem** paired with **Pass A5.2's Boissinot SSA Liveness Forest**:
- **Pre-Pass (Critical-Edge Splitting & Constrained-Register Live-Range Splitting)**:
  Critical CFG edges are split so `MirBlock` edge-argument parallel copies execute safely. Fixed-register machine constraints (`x86_64` `idiv`/`cqo` on `RAX:RDX`, variable shifts on `RCX`, and ABI call argument/return registers) insert tiny 1-instruction parallel-copy splits (`v_arg -> v_rdi_precolored`) immediately around the constrained op so pre-colored lifetimes never overlap!
- **Decoupled Spill, Call-Clobber Modelling & Greedy Coloring**:
  1. *Pass RA-1 (Max-Pressure & Call-Clobber Spill Pass)*: Pass A5.2 computes exact GPR and FPR/SIMD live pressure $|\text{Live}(p)|$ in $O(N)$ space. Every `Call` instruction injects a **pre-colored caller-saved clobber clique** (`RAX, RCX, RDX, RSI, RDI, R8..R11` = `+9` GPRs and `XMM0..15` = `+16` XMMs on SysV `x86_64`; `X0..18, X30` and `V0..7, V16..31` on AAPCS64 `aarch64`), restricting values live *across* a call to callee-saved masks (`RBX, R12..15` on `x86_64`; `X19..28` on `aarch64`) and spilling/splitting excess live-through values via Belady's farthest-next-use heuristic.
  2. *Pass RA-2 (Dominance-Preorder Bitmask Coloring & Dedicated Cycle-Breaking Scratch Register)*: One caller-saved scratch register is reserved (`R11` on `x86_64`, leaving $K_{\text{GPR}} = 13$; `X16/IP0` on `aarch64`, leaving $K_{\text{GPR}} = 27$) to break parallel-copy permutation cycles (`(a, b) <- (b, a)`) in $c + 1$ moves without `xchg` stalls or late spills. Walking blocks in dominance preorder, each virtual register picks `(available_phys_mask & preferred_abi_mask).trailing_zeros()` in **3 bitwise instructions**!

#### Four First-Class Target Backends

| Target Backend | ABI & Calling Convention | Parallel Encoding Property | Primary Use Cases |
|---|---|---|---|
| **`lir::x86_64`** | SysV AMD64 (`RDI..R9`, `XMM0..7`, 16B stack, red-zone) + Linux `-mcmodel=kernel` / `-mno-sse` + `%gs`/`%fs` | Variable-length `1..15`B instructions; 2-pass exact instruction byte-length `ExclusiveScan` + branch relaxation (`rel8` vs `rel32`) + parallel byte scatter. | `x86_64-linux` Nixpkgs `stdenv`, Linux kernel, PyTorch host code. |
| **`lir::aarch64`** | AAPCS64 (`X0..X7`, `V0..V7` NEON, `X8` indirect result, `X29/X30` FP/LR, 16B SP alignment) | **Fixed 32-bit (`u32`) instruction words!** Byte offset of instruction $i$ is $4i$ **with zero length prefix-sum** and 100% aligned `u32` GPU stores! | Native **NVIDIA DGX Spark (`aarch64-linux` Grace CPU)**, ARM servers, Apple Silicon Linux VMs. |
| **`lir::ptx`** | Virtual-SSA PTX 8.x (`.version 8.7`, `.target sm_80..sm_121`, `.address_size 64`) | Skips physical register allocation (`%r0..%rN`, `%rd0..%rdN`, `%f0..%fN`, `%p0..%pN`); parallel string-chunk formatting + `ExclusiveScan` concatenation. | NVIDIA GPUs from Ampere (`sm_80`) through **GB10 Blackwell (`sm_121`)** (`python3Packages.torch` CUDA kernels). |
| **`lir::spirv`** | Vulkan 1.4 / OpenCL SPIR-V 1.6 (`PhysicalStorageBuffer64`, structured `OpSelectionMerge`/`OpLoopMerge`) | Fixed 32-bit (`u32`) word stream; parallel SSA `<id>` compaction scan + binary module header stitching. | Cross-vendor GPU offload & self-hosted `gpucc` compute kernel verification. |

---

## 5. CUDA (`.cu`) Single-Source Compilation & Device Linking

Modern ML frameworks such as PyTorch (`ATen/native/cuda/*.cu`, `c10/cuda`, NCCL, FlashAttention, CUTLASS) compile hundreds of single-source `.cu` files where C++20 host templates, `__global__` device kernels, and `<<<...>>>` launch expressions coexist in the same lexical scope and instantiate the same templated types. `gpucc` v2 compiles `.cu` natively in **one unified frontend pass**—eliminating `nvcc`'s legacy multi-process preprocessor/cicc/cudafe++/host-compiler split (which historically repeats C++ header parsing 2–4x per `.cu` file!).

```mermaid
flowchart LR
    CU["Single-Source .cu Wave (Host C++20 + __device__ + __global__)"]
    HIR["Unified hir Arena (ExecSpace Tags + Cross-TU Template Monomorphization)"]
    SPLIT["MirModuleSplit Pass"]
    HMIR["host.mir (+ Synthesized Launch Stubs & .init_array Registration)"]
    DMIR["gpu.module (device.mir; Optional In-VRAM -rdc=true Cross-TU Merge)"]
    PTX["lir::ptx (Virtual-SSA PTX 8.7: sm_80 .. sm_121 GB10)"]
    NVPTX["Optional external ptxas Subprocess -> cubin(s)"]
    FAT["In-VRAM .nv_fatbin (0xBA55ED50) + .nvFatBinSegment"]
    HELF["Host lir (x86_64 / aarch64) + gpucc-ld"]

    CU --> HIR --> SPLIT
    SPLIT --> HMIR --> HELF
    SPLIT --> DMIR --> PTX --> NVPTX --> FAT --> HELF
```

### 5.1 Single-Pass CUDA Frontend & Execution-Space Semantics

1. **Zero-Overhead Staged Lexical & Dyck Integration (Passes A2a $\to$ A2b $\to$ A2c)**:
   - Pass A1 lexes `<<<` as `TK_CUDA_LLL` in `.cu` mode while coalescing maximal contiguous `>...>` runs ($k \ge 1$) into `TK_RANGLE_RUN(k)`. Following §3.2's 3-stage delimiter pipeline, Pass A2a first matches `{}`/`()`/`[]`; Round-2 scope lookup + Pass A2b's segmented $\mathcal{B}_{\text{tpl}}$ scan then consumes $m = \min(k, o_{<i})$ template closers from every `TK_RANGLE_RUN(k)` (so in `kernel<<<Grid<A<B<int>>>::x, 64>>>()`, the inner `>>>` has $k=3, o_{<i}=3 \implies r=0$ and becomes three `TK_TPL_CLOSE` tokens, whereas the outer `>>>` has $k=3, o_{<i}=0 \implies r=3$, `TK_CUDA_GGG`!); finally, Pass A2c's $\mathcal{B}_{\text{cuda}}$ scan pairs `TK_CUDA_LLL` (`<<<`) 1-to-1 with surviving `TK_CUDA_GGG` (`>>>`) residuals!
   - CUDA attribute keywords/macros (`__host__`, `__device__`, `__global__`, `__shared__`, `__constant__`, `__managed__`, `__grid_constant__`, `__launch_bounds__(max_tpb, min_bpm)`) attach `exec_space` and `storage` bitflags directly to `HirSym` records.
2. **Execution-Space Overload Resolution & Call-Graph Validation**:
   - C++ overload sets in CUDA permit overloading solely on execution space (`__host__ float fast_rsqrt(float)` vs. `__device__ float fast_rsqrt(float)`). During `hir` overload resolution, candidate viability filters by caller `exec_space`; inside `__host__ __device__` functions, same-space matches outrank cross-space `HOST_DEVICE` fallbacks, and `constexpr` functions implicitly acquire `HOST_DEVICE` under default `--expt-relaxed-constexpr` semantics.
   - A 1-pass parallel edge check over the `hir` call graph rejects illegal `HOST -> DEVICE` or `DEVICE -> HOST` calls and verifies `__global__` return types are `void`.

### 5.2 Device `mir` Lowering, Optional External `ptxas` & `.nv_fatbin` Layout

1. **`gpu.module` $\to$ Virtual-SSA PTX 8.x (`lir::ptx`)**:
   - Builtin CUDA special-register reads (`threadIdx.{x,y,z}`, `blockIdx.{x,y,z}`, `blockDim.{x,y,z}`, `gridDim.{x,y,z}`, `warpSize`) lower directly to PTX `mov.u32 %r, %tid.x`, `%ctaid.x`, `%ntid.x`, `%nctaid.x`, and constant `32`.
   - Barrier, warp, and atomic builtins (`__syncthreads()`, `__syncwarp(mask)`, `__shfl_xor_sync`, `atomicAdd`) lower to `bar.sync 0;`, `bar.warp.sync`, `shfl.sync.bfly.b32`, and `atom.global.add.*`. Device inline PTX (`asm volatile("mma.sync.aligned..." : ...)`) passes straight through `lir::ptx` with virtual-register operand substitution—critical for CUTLASS and PyTorch Tensor Core kernels on Ampere, Hopper, and **GB10 Blackwell (`sm_121`)**.
   - Standard math intrinsics (`__sinf`, `erff`, `tanhf`, `rsqrtf`) inline from a clean-room open-source `mir` polynomial math table (or optional `libdevice.10.bc` when `cudaSupport = true`).
2. **Cubin Compilation via the Optional External `ptxas` Program (Preserving a Libre Default `stdenv`)**:
   - NVIDIA's PTX assembler is proprietary/unfree (`cudaPackages` EULA), so nothing from it is linked into the `gpucc` binaries. They emit open PTX 8.x natively. When `--ptxas <path>` or the `PTXAS` environment variable names a `ptxas` executable, `gpucc-ng` and `gpucc-clang-bridge` run it as a subprocess per device module and architecture and embed the resulting cubins; otherwise the fatbin carries PTX text only. In Nix, `gpucc-ng-cc` sets `PTXAS` only when built with `enableCudaTools = true`. *(An earlier revision of this RFC specified an in-process `dlopen("libnvptxcompiler.so")` plugin selected by `GPUCC_NVPTX_PLUGIN`. That was not implemented.)*
   - Across a wave of $M$ device modules and $A$ target architectures (e.g., `--cuda-gpu-arch=sm_86,sm_90,sm_121`), host threads compile deduplicated PTX modules concurrently, scrub Nix store paths from cubin `.note.nv.tkinfo` sections (`nvidia-tool-wrappers` reproducibility rule), and pack optional JIT-capable PTX (`kind = 1`) plus native SASS cubins (`kind = 2`) into byte-exact NVIDIA fatbin containers (`clang/lib/Driver/ToolChains/Cuda.cpp`, `DeviceOffload.cpp:170-212`, `CGCUDANV.cpp:868-1145`):

```rust
/// 16-byte Outer NVIDIA Fatbin Header emitted at 8B alignment into `.nv_fatbin`
/// (or `__nv_relfatbin` when `-fgpu-rdc` / `-rdc=true` external relocatable output is requested).
#[repr(C, align(8))]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct NvFatbinHeader {
    pub magic:       u32, // 0xBA55_ED50 (FATBIN_MAGIC)
    pub version:     u16, // 0x0001
    pub header_size: u16, // 0x0010 (16 bytes)
    pub fat_size:    u64, // Total byte size of all concatenated NvFatbinInnerHeader + payloads
}

/// 72-byte (0x48) Inner Per-Entry Header inside `.nv_fatbin` (`DeviceOffload.cpp:170-212`).
/// Zero implicit padding (verified with `gcc -Wpadded -Werror` for `bytemuck::Pod` safety!).
#[repr(C, align(8))]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct NvFatbinInnerHeader {
    pub kind:               u16, // +0x00: 1 = PTX text, 2 = ELF cubin
    pub version:            u16, // +0x02: 0x0101
    pub header_size:        u32, // +0x04: 0x0000_0048 (72 bytes)
    pub padded_payload_sz:  u64, // +0x08: 8B-padded compressed payload size following this header
    pub unknown10:          u32, // +0x10: 0
    pub payload_sz:         u32, // +0x14: Exact compressed payload size
    pub unknown18:          u32, // +0x18: 0
    pub minor:              u16, // +0x1C: Minor version / PTX ISA minor
    pub major:              u16, // +0x1E: Major version / PTX ISA major
    pub sm_arch:            u32, // +0x20: Target SM integer (e.g., 86, 90, 100, 121 for DGX Spark GB10!)
    pub obj_name_off:       u32, // +0x24: Optional identifier offset (0 if none)
    pub obj_name_len:       u32, // +0x28: Optional identifier length (0 if none)
    pub reserved2c:         u32, // +0x2C: Explicit zeroed u32 (prevents 4B implicit pad before +0x30 flags!)
    pub flags:              u64, // +0x30: Bit 0 = 64-bit, Bit 2 = Debug, 0x2000 = LZ4 compressed
    pub zero38:             u64, // +0x38: 0
    pub uncompressed_sz:    u64, // +0x40: Uncompressed byte size when LZ4 flag (0x2000) is set
}

/// 24-byte `__fatBinC_Wrapper_t` emitted into `.nvFatBinSegment` (`CGCUDANV.cpp:868-1145`).
/// `.nvFatBinSegment` carries `SHF_ALLOC | SHF_WRITE | SHF_GNU_RETAIN` (avoiding `DT_TEXTREL`
/// under `-shared -z text`), `.nv_fatbin` / `__nv_relfatbin` / `__nv_module_id` carry
/// `SHF_ALLOC | SHF_GNU_RETAIN`, and the ELF64 header sets `e_ident[EI_OSABI] = ELFOSABI_GNU (3)`
/// so both `gpucc-ld --gc-sections` and GNU `ld --gc-sections` preserve unreferenced device fatbins.
#[repr(C, align(8))]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct CudaFatBinaryWrapper {
    pub magic:   i32, // 0x4662_43B1 (__cudaFatMAGIC2)
    pub version: i32, // 1 (or 2 when pre-linked + relocatable fatbins coexist)
    pub data:    u64, // Relocated 64-bit pointer to NvFatbinHeader in `.nv_fatbin`
    pub filename_or_fatbins: u64, // 0 (or pointer to __nv_relfatbin array under -fgpu-rdc)
}
```

### 5.3 Host Launch Stub & `.init_array` Runtime Registration Synthesis

For every `__global__ void kernel(T0 a0, T1 a1, ...)` and every triple-chevron launch `kernel<<<grid, block, smem, stream>>>(e0, e1, ...)`:
1. **Triple-Chevron Lowering (`hir` $\to$ `host.mir`)**:
   Lowers `kernel<<<g, b, s, st>>>(e0, e1)` to the standard CUDA 9.2+ Runtime ABI sequence invoking the kernel's exact mangled host stub `_Z6kernel...`:
   ```c
   // Synthesized directly in host.mir (no source-to-source text re-parsing!):
   if (__cudaPushCallConfiguration(grid_dim3, block_dim3, smem_bytes, cuda_stream) == 0) {
       _Z6kernel...(e0, e1);
   }
   ```
2. **Host Kernel Stub Function** (emitted under `kernel`'s exact Itanium-mangled symbol `_Z6kernel...` so taking `&kernel` for `cudaLaunchKernel` or `cudaOccupancyMaxActiveBlocksPerMultiprocessor` yields the exact registered host address!):
   ```c
   void _Z6kernel...(T0 a0, T1 a1) {
       dim3 grid, block;
       size_t smem;
       cudaStream_t stream;
       if (__cudaPopCallConfiguration(&grid, &block, &smem, &stream) != 0) return;
       void* __args[] = { (void*)&a0, (void*)&a1 };
       cudaLaunchKernel((const void*)&_Z6kernel..., grid, block, __args, smem, stream);
   }
   ```
3. **Module Registration Constructor (`.init_array`)**:
   Synthesizes an internal `host.mir` constructor `__cuda_module_ctor_<tu>` placed in `.init_array` that calls:
   - `void** h = __cudaRegisterFatBinary(&__fatbin_wrapper);`
   - `__cudaRegisterFunction(h, (const char*)&_Z6kernel..., "_Z6kernel...", "_Z6kernel...", -1, 0, 0, 0, 0, 0);` for each `__global__` entry point;
   - `__cudaRegisterVar(h, (char*)&host_shadow_var, "dev_var", "dev_var", is_ext, size, is_const, 0);` for each `__device__` / `__constant__` variable;
   - `__cudaRegisterFatBinaryEnd(h);` and `atexit(__cuda_module_dtor_<tu>)` invoking `__cudaUnregisterFatBinary(h)`.

### 5.4 Relocatable Device Code (`-rdc=true` / `-fgpu-rdc`) via In-VRAM Merge & `__nv_module_id` ABI

PyTorch extensions, NCCL collectives, and cooperative-group kernels rely on `-rdc=true` / `-fgpu-rdc` (calling `extern __device__` functions or accessing `extern __device__` globals across `.cu` files—still `NYI` in upstream `ClangIR` `CIRGenCUDANV.cpp:176`!). Traditional `nvcc -rdc=true` emits unlinked PTX/relocatable cubins into every `.o` and runs a single-threaded host `nvlink` pass at link time—forfeiting cross-TU device inlining!
- **In-VRAM Whole-Wave RDC Fusion**: Whenever `gpucc` compiles a multi-`.cu` wave (or links IR-enriched `.o`s in `gpucc-ld`), all TUs' `device.mir` (`gpu.module`) arenas merge in VRAM *prior* to `lir::ptx` lowering! Internal-linkage `__device__` symbols are namespaced by deterministic `__nv_module_id` (derived from a content hash rather than random temp paths, ensuring Nix reproducibility; `gpucc-driver` uses its fixed-key SipHash-1-3 128-bit digest of the fatbin bytes), cross-TU `__device__` calls undergo full `-O2` inlining and GVN across `.cu` boundaries, and `gpucc` emits a **single unified `.nv_fatbin`** and `.init_array` registration constructor.
- **External Static `.a` `__nv_relfatbin` Compatibility**: When separate `-c -fgpu-rdc` `.o` emission or linking against precompiled CUDA static archives (e.g., `libcudadevrt.a` or prebuilt CUTLASS `.a` containing `__nv_relfatbin` sections) is requested, `gpucc` emits standard `__nv_relfatbin` + `__cudaRegisterLinkedBinary_<module_id>` hooks (`CGCUDANV.cpp:980-1145`) and `gpucc-ld` invokes `nvJitLink` via optional runtime `dlopen("libnvJitLink.so")` (`cudaSupport = true`) across the device object slice. *(Not implemented: at `5e8a91b` only the `__nv_relfatbin` + `__nv_module_id` container layout exists; no registration hooks are emitted and no device linker is invoked.)*

---

## 6. Data-Parallel Algebraic Linker (`gpucc-ld`) & Zero-`.o` Fusion

When 1,648 Linux kernel TUs compile in `515 ms`, writing 1,648 ELF `.o` files to disk, reading them back into `ld.bfd` or `lld`, serially walking `.a` archives, and serially applying relocations becomes an Amdahl's Law wall. `gpucc-ld` reformulates static and dynamic ELF64 linking (`ET_EXEC`, `ET_DYN` PIE / `.so`, `ET_REL` `-r`) as a **6-stage data-parallel algebraic pipeline**.

```mermaid
flowchart TD
    IN["In-VRAM Zero-.o LIR Sections OR mmap'd External .o / .a / .so Inputs"]
    S1["Stage L1: Commutative Semilattice Global Symbol Resolution + Iterative .a Activation"]
    S2["Stage L2: COMDAT Radix Dedup + Frontier BFS --gc-sections + 128-bit Merkle ICF"]
    S3["Stage L3: Parallel SHF_MERGE | SHF_STRINGS Deduplication & Suffix/Offset Map"]
    S4["Stage L4: ExclusiveScan VMA Layout + GOT / PLT / AArch64 Range-Extension Veneers"]
    S5["Stage L5: Embarrassingly Parallel Relocation Scatter (EM_X86_64 & EM_AARCH64)"]
    S6["Stage L6: Dynamic Tables (.dynsym, .gnu.hash); planned: .eh_frame_hdr Sort & Build-ID"]
    OUT["Final mmap'd ELF64 Executable or Shared Library (.so)"]

    IN --> S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> OUT
```

### 6.1 Stage L1 — Commutative Semilattice Global Symbol Resolution

Every symbol occurrence across all input objects (`TuId` $0 \dots T-1$), static `.a` archive indices (`SYMDEF` / `SYM64`), and shared `.so` dynamic symbol tables (`DT_GNU_HASH` / `.dynsym`) maps to an exact **48-byte (`3 x 16B`, zero implicit padding)** lattice element:

```rust
#[repr(u8)]
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd)]
pub enum SymRank {
    MultipleDefError  = 0, // Absorbing conflict top element (two non-COMDAT Strong defs!)
    StrongDefined     = 1, // STB_GLOBAL defined in regular section
    Common            = 2, // SHN_COMMON (size = max, align = max; pulls LazyArchiveStrong!)
    WeakDefined       = 3, // STB_WEAK or SHF_GROUP COMDAT definition (satisfies Undef without pulling .a!)
    DynamicSharedDef  = 4, // Defined in input DT_NEEDED shared library (.so)
    LazyArchiveStrong = 5, // Inactive STB_GLOBAL strong member inside static archive (.a)
    LazyArchiveWeak   = 6, // Inactive STB_WEAK / common member inside static archive (.a)
    Undefined         = 7, // SHN_UNDEF reference
}

/// Exact 48-byte (3x 128-bit uvec4) symbol semilattice record (`gcc -Wpadded` verified: 0 implicit pad).
#[repr(C, align(16))]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct LinkerSymLattice {
    pub name_hash128:      [u64; 2], // +0x00..+0x10: 128-bit hash of symbol name (+ @VERSION); gpucc-ld uses its own Hasher128
    pub value_or_sz:       u64,      // +0x10..+0x18: Section offset (Defined) or max byte size (Common)
    pub winner_tu:         u32,      // +0x18..+0x1C: Deterministic CLI link-line ordinal
    pub sec_or_ar_id:      u32,      // +0x1C..+0x20: Input SectionId or ArchiveMemberId
    pub align_or_aux:      u32,      // +0x20..+0x24: Max alignment (Common) or symtab index
    pub name_str_id:       u32,      // +0x24..+0x28: Interned StrId (verifies zero hash collision!)
    pub pending_ar_strong: u32,      // +0x28..+0x2C: Earliest CLI LazyArchiveStrong ordinal (u32::MAX if none)
    pub rank:              u8,       // +0x2C: SymRank (0..=7)
    pub visibility:        u8,       // +0x2D: STV_HIDDEN > STV_PROTECTED > STV_DEFAULT
    pub comdat_flag:       u8,       // +0x2E: 1 if SHT_GROUP / .gnu.linkonceODR
    pub ref_flags:         u8,       // +0x2F: Bit 0 = is_referenced (active SHN_UNDEF / reloc)
}
```

#### Semilattice Join Operator ($x \sqcup y$), Associativity Proof & ELF `.a` Extraction
For two occurrences $x, y$ of the same symbol (`name_hash128` + `name_str_id` check):
- **Orthogonal Semilattice Fields**: `visibility = max_restrictive(vis_x, vis_y)`, `ref_flags = ref_x | ref_y`, and `pending_ar_strong = min(x.pending_ar_strong, y.pending_ar_strong)` (where every `LazyArchiveStrong` initializes `pending_ar_strong = ar_cli_ordinal`, and all other ranks initialize `u32::MAX`). Each of `max`, `|`, and `min` is strictly commutative, associative, and idempotent!
- **Primary Winner Selection**:
  1. If either has `rank == MultipleDefError`, return `MultipleDefError`.
  2. If $x.\text{rank} = y.\text{rank} = \text{StrongDefined}$: if $x.\text{winner\_tu} == y.\text{winner\_tu}$ return $x$; if both carry `comdat_flag == 1`, pick $\min(\text{winner\_tu})$; else return **`MultipleDefError`**!
  3. If $x.\text{rank} = y.\text{rank} = \text{Common}$, merge `value_or_sz = max(sz_x, sz_y)`, `align_or_aux = max(align_x, align_y)`, and `winner_tu = min(tu_x, tu_y)`.
  4. Otherwise, select the element with **strictly smaller `mold`-inspired `(rank, winner_tu)` priority key**!

- **Why Full-Struct `RadixSort + SegmentedReduce(⊔)` Beats Lossy `u64 atomicMin`**:
  While `mold` packs `(rank << 32) | cli_file_priority` into a 64-bit integer for fast priority comparison, a raw `u64 atomicMin` alone cannot accumulate `Common` `max(size, align)`, losing-occurrence `STV_HIDDEN` visibility constraints, `comdat_flag` conflict detection, or `pending_ar_strong`! Sorting all symbol occurrences by `name_hash128` via stable `radix_sort` and running **`SegmentedReduce(⊔)`** over the 48-byte `LinkerSymLattice` executes the full exact semilattice join in **$O(S)$ work and $O(\log S)$ span** (verified exhaustively across all $10^3$ rank triples!) with 100% deterministic link-line tie-breaking.
- **Exact System V ELF Static `.a` Archive Extraction (Including `SHN_COMMON` + `LazyArchiveStrong`!)**:
  `gpucc` `.o` emitters prune unreferenced `extern` prototypes before `.symtab` emission (fixing Issue `#11` / PR `#19`). After Round $r$ of `SegmentedReduce(⊔)`, an archive member is extracted **iff**:
  1. `reduced.rank ∈ {LazyArchiveStrong, LazyArchiveWeak} && (reduced.ref_flags & 1) != 0` (`Undefined` pulls strong or weak `.a` definitions, while `WeakDefined` rank `3` satisfies `Undefined` *without* pulling `.a`!), **OR**
  2. **`reduced.rank == Common && reduced.pending_ar_strong != u32::MAX`** (tentative `SHN_COMMON` definitions extract strong `STB_GLOBAL` `.a` definitions `pending_ar_strong`, whereas `StrongDefined` rank `1` suppresses extraction!).
  Both 32-bit `/` and 64-bit `/SYM64/` `ranlib` tables are supported (fixing PR `#12`), converging in $\le 4$ rounds on Linux and PyTorch.

---

### 6.2 Stage L2 — `wild`-Fused Frontier BFS `--gc-sections` & `mold`-Style 3-Round Deterministic Merkle ICF

1. **C++ COMDAT (`SHT_GROUP`) $O(1)$ Radix Deduplication**:
   Every C++ template/inline `SHT_GROUP` carries a group signature symbol. A 1-pass lookup against Stage L1's winning `winner_tu` marks all non-winning COMDAT member sections `dead = 1` in $O(1)$ parallel time (eliminating ~60–80% of raw C++ input sections immediately when linking external `.o`s!).
2. **Fused Frontier BFS `--gc-sections` + Relocation Flag Scan (`wild/libwild/src/layout.rs`)**:
   Input sections and relocations form a Compressed Sparse Row (CSR) directed graph $G = (V_{\text{sec}}, E_{\text{reloc}})$ (augmented with reverse edges from code sections to `.eh_frame` FDEs / `.gcc_except_table` LSDAs, plus implicit edges to `__start_<sec>` / `__stop_<sec>` custom sections used by Linux `.initcall*` and PyTorch `TORCH_LIBRARY_IMPL` registries). Rather than reading million-entry relocation tables twice, `gpucc-ld` adopts **`wild`'s fused reachability + flag architecture** (`wild/libwild/src/layout.rs`): as the warp-cooperative bitmask-frontier BFS visits live section $S$'s outgoing relocations, it *simultaneously* `atomicOr`s per-symbol ABI requirement bits (`NEEDS_GOT`, `NEEDS_PLT`, `NEEDS_GOTTP`, `NEEDS_TLSDESC`, `ADDRESS_TAKEN`—the latter needed for `--icf=safe`!) in a single memory pass!
3. **3-Round Deterministic Merkle-Tree Identical Code Folding (`mold/common/icf.rs` Adapted for GPU + Nix)**:
   Grounded directly in our audit of `mold/common/icf.rs`, folding mutually recursive C++ template sections (`--icf=all` / `--icf=safe` gated on `!ADDRESS_TAKEN`) requires cyclic graph bisimulation rather than naive 1-pass hashing:
   - **Nix Reproducibility Fix over `mold`**: `mold` initializes SipHash13-128 with random bytes from OS `getrandom()`, risking subtle hash-ordering non-determinism. `gpucc-ld` uses **fixed domain-separated deterministic seeds** + deterministic `min(TuId, SecId)` leader election! *(As implemented, the hash is `gpucc-ld`'s own 128-bit mixing hasher `Hasher128` with constant domain tags, not SipHash.)*
   - **8-Hop Single-Callee Chain Fast-Forwarding**: Leaf/wrapper thunks (e.g., `unique_ptr<T>::~unique_ptr()` calling `default_delete<T>`) often form depth-4–8 linear call chains. Before cyclic iteration, each single-relocation section pointer-jumps up to **8 hops** (`mold`'s fast-forward optimization), collapsing deep C++ wrapper chains in 1 launch!
   - **3-Round Cyclic Merkle Propagation & Zero-Clear Epoch `DigestMap`**: Across rounds $r \in \{0, 1, 2\}$, each live candidate section computes $H^{(r+1)}(S) = \text{SipHash13}_{128}^{\text{det}}(H^{(0)}(S), [H^{(r)}(\text{target}_k)])$ and probes a VRAM `AtomicU64` `DigestMap` packing `[16-bit epoch_round | 16-bit hash_tag | 32-bit leader_sec_idx]`. Because `epoch_round` stamps the top 16 bits, **zero `memset` buffer clears** are required between rounds, and `atomicMin` on `(round, tag, leader_sec_idx)` guarantees the lowest-`TuId` leader always wins! *(As implemented in `proto/gpucc-ld/src/gc_icf.rs`: the rounds run on CPU threads and repeat until the partition stops refining, not for a fixed three rounds, and nothing is folded if they do not converge.)*

---

### 6.3 Stages L3–L6 — Multi-GB `libtorch_cuda.so` / AOTInductor Streaming, `PT_GNU_STACK` & Zero-`.o` Fusion

1. **Stage L3 (`SHF_MERGE | SHF_STRINGS` Deduplication)**:
   Scans `.rodata.str1.*` for `\0` byte terminators, hashes each NUL-terminated string, deduplicates via `radix_sort` + `unique`, lays out surviving strings via `ExclusiveScan`, and builds a binary-searchable `(input_sec, input_off) -> merged_rodata_off` translation map.
2. **Stage L4 (`ExclusiveScan` VMA Assignment, `SHF_X86_64_LARGE`, & AArch64 `>128 MiB` Veneers)**:
   - Groups live sections by ELF segment permissions (`PT_LOAD[R]`, `PT_LOAD[RX]`, `PT_LOAD[RW | RELRO]`, `PT_LOAD[RW]`, `PT_TLS`, plus `SHF_X86_64_LARGE` `.lrodata` placed after `bss`/32-bit-relocated sections so `>2 GiB` embedded tensors never overflow `R_X86_64_PC32` relocations in `.text`!).
   - Applies our **Pass A4.2 `AffineLayoutMonoid` scan** across 64-bit (`u64`) section sizes to assign exact `VMA` and file offsets in $O(\log N_{\text{sec}})$ span—zero 32-bit overflow and zero atomic contention!
   - Allocates `.got` / `.got.plt` / `.plt` from Stage L2's fused `wild` flags and inserts **`EM_AARCH64` Range-Extension Veneers**: because ARM64 `BL` / `B` (`R_AARCH64_CALL26` / `JUMP26`) spans only `±128 MiB`—while `libtorch_cpu.so` and `libtorch_cuda.so` `.text` routinely reach **300–600 MiB** on our DGX Spark `aarch64` host!—Stage L4 inserts 16-byte `ADRP X16, target ; ADD X16, X16, :lo12:target ; BR X16` veneer islands at 64 MiB intervals.
3. **VRAM-Bypass Streaming DMA for Multi-GB `.nv_fatbin` & PyTorch AOTInductor Weights**:
   In full CUDA builds of `libtorch_cuda.so` (`1.5–3.5 GiB` of multi-SM `.nv_fatbin` cubins) and PyTorch AOTInductor shared libraries (`.lrodata` embedding `>2 GiB` of frozen model weights), uploading gigabytes of relocation-free binary blobs into GPU VRAM and copying them back out would waste bandwidth and exhaust VRAM.
   - **Rule**: Any input payload section with `sh_size >= 256 KiB && reloc_count == 0` (specifically relocation-free `.nv_fatbin` device images and weight-only `.lrodata` blobs—*excluding* `.debug_info`/`.debug_line` sections that carry DWARF relocations!) participates in Stage L4's metadata-only `AffineLayoutMonoid` VMA/file-offset scan (`16` bytes of metadata in VRAM!), while its raw payload bytes stream **directly from source fd to output ELF fd on the host** via asynchronous `copy_file_range()` / `io_uring` DMA and feed 64 KiB host SIMD `BLAKE3` leaf digests into Stage L6's Merkle `NT_GNU_BUILD_ID` tree in parallel with Stage L5 GPU relocation scatter!
4. **Stage L5 (Embarrassingly Parallel Relocation Scatter — `EM_X86_64` & `EM_AARCH64`)**:
   With every section's final `VMA`, every symbol's resolved `S`, every addend `A`, and every relocation site `P` immutable in VRAM, 1 GPU thread per relocation patches the output image with zero locks:

   | Architecture | Core Relocations Handled in Parallel | Formula / Bit-Patching Semantics |
   |---|---|---|
   | **`EM_X86_64`** | `R_X86_64_64`, `PC32`, `PLT32`, `32`, `32S` (`-mcmodel=kernel`), `PC64` (`LARGE`), `GOTPCREL`, `GOTPCRELX`, `REX_GOTPCRELX` (relaxing `mov reg, [rip+got]` $\to$ `lea reg, [rip+sym]` when target is local!), TLS `TPOFF32`, `GOTTPOFF`, `TLSGD` | `64`: $S + A$; `PC32`/`PLT32`: $(S + A - P)_{32}$; `GOTPCREL`: $(G + \text{GOT} + A - P)_{32}$ (with signed 32-bit overflow diagnostic). |
   | **`EM_AARCH64`** | `R_AARCH64_ABS64`, `PREL32`, `CALL26`, `JUMP26` (redirected to Stage L4 veneer if $|S+A-P| \ge 2^{27}$!), `ADR_PREL_PG_HI21` (`ADRP`), `ADD_ABS_LO12_NC`, `LDST{8..128}_ABS_LO12_NC`, `ADR_GOT_PAGE`, `LD64_GOT_LO12_NC`, TLS `TLSLE_*`/`TLSIE_*`/`TLSDESC_*` | `ADR_PREL_PG_HI21`: $\text{Page}(S+A) - \text{Page}(P)$ patched into ARM64 `immlo[30:29] : immhi[23:5]`; `CALL26`: $((S+A-P) \gg 2)_{26}$ into `imm26[25:0]`. |

5. **Stage L6, Mandatory `PT_GNU_STACK` (`PF_R | PF_W` for glibc 2.41+), & Zero-`.o` Fusion**:
   - **Mandatory Non-Executable Stack (`pytorch-aoti-noexecstack` Hardening)**: Beginning in **glibc 2.41+**, the dynamic loader strictly refuses `dlopen()` (`cannot enable executable stack as shared object requires: Invalid argument`) on any Python C++/CUDA extension or AOTInductor `.so` carrying `PT_GNU_STACK` with `PF_X`—a failure historically triggered whenever raw binary/fatbin wrapper `.o`s omit `.note.GNU-stack`! `gpucc` `.o` emitters unconditionally emit empty `.note.GNU-stack` (`SHT_PROGBITS`, `flags = 0`), and `gpucc-ld` **always** emits `PT_GNU_STACK` with **`p_flags = PF_R | PF_W` (never `PF_X`)**. *(`-z execstack` is not implemented.)*
   - Builds `.gnu.hash` bloom filters. *Planned, not implemented:* a parallel sort of `.eh_frame` FDE start PCs to construct `.eh_frame_hdr` (`PT_GNU_EH_FRAME`), and an `NT_GNU_BUILD_ID` note. Today `.eh_frame` is copied through and `--eh-frame-hdr` / `--build-id` are accepted and ignored.
   - **Zero-`.o` Mode via Kernel-Verified Immutable `SealedMemfd` (`proto/gpucc-ld/src/mmap_io.rs`, `proto/gpucc-ng`)**: When invoked as `gpucc-ng src/*.cpp kernels/*.cu -o app`, per-TU ELF64 `.o` buffers and `.nv_fatbin` packages are written in RAM to anonymous `memfd_create(MFD_ALLOW_SEALING)` file descriptors sealed with `F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE`. `gpucc-ld` verifies all four seals via `fcntl(F_GET_SEALS)` before calling `mmap(PROT_READ, MAP_PRIVATE)`, eliminating both `.o` disk I/O and Rust `&[u8]` concurrent-modification UB by Linux kernel enforcement!

---

## 7. Nix Packaging, Nixpkgs `stdenv` Integration & Staged Roadmap to PyTorch

### 7.1 Hermetic Nix Sandbox Model & Optional GPU Acceleration

Nix builds execute inside unprivileged Linux namespaces (`chroot` + network/device isolation) where `/dev/dri` and `/dev/nvidia*` are absent by default, and **reproducibility** (`--check`) is paramount. `gpucc` v2 satisfies both strict Nix hermeticity and workstation/CI GPU acceleration without compromise:

| Execution Mode | Nix Configuration | Active `ComputeEngine` | Determinism & Reproducibility Contract |
|---|---|---|---|
| **1. Default Hermetic Sandbox Mode** *(Zero config required)* | Standard `nix build` (`sandbox = true`, no `/dev` passthrough) | **Multi-Core CPU Engine** (`std::thread::scope` workers sized by `available_parallelism()`; the implementation does not read `$NIX_BUILD_CORES` and has no explicit SIMD). This is the only mode in which `proto/` compiles today. | **Bit-Identical Reference**: Uses the same monoid definitions, deterministic `TuId` radix tie-breaking, zeroed timestamps (`SOURCE_DATE_EPOCH`), and `$NIX_BUILD_TOP` `-ffile-prefix-map` stripping. |
| **2. Opt-In GPU-Accelerated Nix Mode** *(10–40x speedup on large C++/CUDA derivations)* | `nix.conf`: `system-features = [ "gpu" ]`, `extra-sandbox-paths = [ "/dev/dri" "/dev/nvidia0" "/dev/nvidiactl" "/dev/nvidia-uvm" "/run/opengl-driver" ]`; derivation sets `requiredSystemFeatures = [ "gpu" ];` (or opportunistic probe) | **Vulkan 1.4 Compute Engine** (SPIR-V 1.6 on NVIDIA GB10/RTX, AMD RADV, Intel ANV, or Apple `KosmicKrisp`). *Design only: no compiler pass runs on the Vulkan engine yet.* | **Bit-Identical to Mode 1**: Because every scan/reduce operator is proven **associative** (§3) and every hash-join tie-breaker sorts stably by deterministic `(TuId, TokId)`, Vulkan GPU execution produces **byte-for-byte identical `.o` and linked ELF binaries** to CPU SIMD mode! |

---

### 7.2 Resident Daemon Adaptive Micro-Batch Coalescing (Zero Build-System Patches!)

A critical practical obstacle in Nixpkgs is that CMake, Ninja, Meson, Autotools, Kbuild, and Python `setuptools` do **not** pass 500 source files in one command—they run `ninja -j$NIX_BUILD_CORES`, spawning dozens of separate `cc -c file_i.cpp -o file_i.o` processes concurrently! Launching 32 isolated GPU contexts would serialize on driver init and forfeit cross-TU VFS caching and Cross-TU Template Monomorphization (§4.3).

`gpucc` v2 solves this transparently inside every Nix derivation build via **Sandbox-Local Adaptive Micro-Batch Coalescing**:

```mermaid
sequenceDiagram
    participant N as "Unmodified ninja -j32 (inside Nix Sandbox)"
    participant C1 as "gpucc thin client #1 (foo.cpp)"
    participant C32 as "gpucc thin client #32 (bar.cu)"
    participant D as "Sandbox-Local gpucc-daemon ($NIX_BUILD_TOP/.gpucc.sock)"
    participant GPU as "Vulkan 1.4 GPU / CPU-SIMD Wave Engine"

    N->>C1: "spawn: c++ -MMD -MF foo.o.d -O2 -c foo.cpp -o foo.o"
    N->>C32: "spawn: nvcc/c++ -O2 -c bar.cu -o bar.o"
    C1->>D: "Auto-start (flock) & send RPC(cwd, argv, env)"
    C32->>D: "Send RPC(cwd, argv, env) within 3 ms coalescing window"
    Note over D: "Coalesce window closes at dt = 3 ms OR queue_len == NIX_BUILD_CORES (32 TUs)!"
    D->>GPU: "Execute 1 Unified Wave: Shared VFS + Multi-PCH + 1x Deduped C++ Template Instantiation!"
    GPU-->>D: "Scatter 32 ELF .o files + 32 .d Make depfiles + per-TU diagnostics"
    D-->>C1: "Reply(exit_code=0, stderr='')"
    D-->>C32: "Reply(exit_code=0, stderr='')"
```

1. **100% Hermetic Per-Derivation Socket, 128-Bit Content-Hashed VFS & Bounded VRAM Pools**:
   - The ~20 KB static thin client resolves its socket to `${GPUCC_DAEMON_SOCK:-$NIX_BUILD_TOP/.gpucc_daemon.sock}`. On the first compiler invocation of `buildPhase`, an atomic `flock($NIX_BUILD_TOP/.gpucc.lock)` spawns `gpucc --daemon --idle-timeout=15s` *inside the current Nix derivation's private namespace*.
   - **Strict 128-Bit Content-Hashed VFS (Immune to Nix `mtime == 1` & CMake `try_compile` Overwrite Races!)**: In Nix sandboxes unpacked source files share normalized `mtime == 1`, and CMake `try_compile` / Autoconf `conftest.c` repeatedly overwrites the *same filename and inode* with identically sized probe files within milliseconds! The daemon VFS **never** trusts `(mtime, size, inode)` alone—every VFS file and header closure is keyed by its **128-bit content digest**. *(As implemented in `proto/gpucc-driver/src/vfs_hash.rs`: SipHash-1-3 with 128-bit output and a fixed, domain-separated key, not `XXH3_128`. No throughput has been measured.)*
   - **Multi-Derivation VRAM Quota**: Under `nix.conf` `max-jobs = N` with GPU passthrough, each daemon caps its Vulkan slab reservation to `min(2 GiB, FreeVRAM / max_jobs)` and transparently spills waves to the in-process CPU SIMD engine on `VK_ERROR_OUT_OF_DEVICE_MEMORY`.
2. **2–5 ms Adaptive Coalescing Window & Instant CPU Routing for Tiny Probes**:
   When the daemon is idle and receives request #1, it opens a **$\Delta t = 3\text{ ms}$ micro-batch window** (short-circuiting immediately to `0 ms` as soon as `in_flight_requests >= $NIX_BUILD_CORES` or when `NIX_BUILD_CORES == 1`):
   - **Zero-JIT Probe Fast-Path**: During `./configure` or CMake `try_compile` (`active_siblings == 1` and preprocessed payload `< 64 KiB`), the daemon routes the probe **directly to the in-process CPU SIMD engine** in `< 1.5 ms`—completely avoiding cold Vulkan driver/SPIR-V pipeline JIT latency on 5-line `conftest.c` checks!
   - **Full GPU Wave Coalescing**: During `ninja -j32` or `make -j64` (e.g., building PyTorch's 1,800+ C++/CUDA TUs), 32–64 concurrent `c++ -c` calls arrive within `< 1.5 ms` and coalesce automatically into a **single unified GPU compilation wave**—sharing the content-hashed VFS cache, Multi-PCH `hir` snapshots, and ODR/ISA-sound Cross-TU Template Monomorphization without changing a single line of CMake or Ninja!

3. **Eliminating 5–13 Seconds of Bash `cc-wrapper.sh` Overhead via Verified Native `tool-wrapper` & `nvidia-tool-wrappers`**:
   In standard Nixpkgs `wrapCCWith`, every `cc -c` call invokes a ~350-line `bash` script (`cc-wrapper.sh`) that parses `$NIX_CFLAGS_COMPILE`, walks `@response` files in shell loops, expands hardening flags, and `exec`s the underlying compiler. Across 1,648 Linux kernel TUs (or 2,500+ PyTorch TUs), **spawning `bash` `cc-wrapper.sh` 1,648 times burns `5–13 seconds` of pure CPU shell overhead—10–20x longer than `gpucc`'s entire `0.57 s` GPU compile!**
   - **Native Static-Musl `tool-wrapper` Integration**: `gpucc`'s Nix derivation pairs directly with our formally verified (**Verus + Kani**) static-musl Rust **`tool-wrapper`** architecture (using zero-copy GNU `libiberty` `response::walk::<Gnu, _>` and `/proc/self/fd/N` `memfd_create` staging) and **`nvidia-tool-wrappers`** (`--nvcc-backend-bin` + `.note.nv.tkinfo` store-hash scrubbing).
   - Instead of `fork`/`exec`ing bash *plus* a client binary, the native static-musl `gpucc-cc-wrapper` expands `$NIX_CFLAGS_COMPILE`, `$NIX_LDFLAGS`, hardening flags, and `@response` files in **`< 35 µs` in-process** and writes the binary `DAEMON_MAGIC` frame directly over `$NIX_BUILD_TOP/.gpucc_daemon.sock`—eliminating `execve` entirely on every warm compile call!

---

### 7.3 Nixpkgs `wrapCCWith` / `overrideCC` Contract & Source-Verified `stdenv` Requirements

To operate as a drop-in Nixpkgs `stdenv` compiler (`pkgs.gpuccStdenv = pkgs.overrideCC pkgs.stdenv pkgs.gpucc`), our audit of `nixpkgs/pkgs/build-support/cc-wrapper`, `gcc/gcc/gcc.cc`, `tool-wrapper`, and `nvidia-tool-wrappers` established **seven concrete compatibility invariants** across `x86_64-linux` and `aarch64-linux`:

```nix
# Nixpkgs stdenv composition (supports both standard cc-wrapper and native Rust tool-wrapper!)
{ lib, stdenv, wrapCCWith, glibc, gcc-unwrapped, gpucc-unwrapped }:
let
  gpucc = wrapCCWith {
    cc = gpucc-unwrapped;               # Exposes bin/{gcc,g++,cc,c++,clang,clang++,gpucc,nvcc}
    bintools = gpucc-unwrapped.bintools; # Exposes gpucc-ld as ld / ld.gpucc + ar/ranlib
    libc = glibc;
    extraPackages = [ gcc-unwrapped.lib ]; # libstdc++ headers & libgcc_s.so.1 DWARF unwinder
  };
in
  overrideCC stdenv gpucc
```

1. **Driver Binary Naming & Language-Mode Dispatch (`cc-wrapper/default.nix:559-575`)**:
   Nixpkgs `cc-wrapper/default.nix:559-575` detects `isClang` / `isGNU` and generates wrapper symlinks based on exact unwrapped binary names (`bin/gcc`, `bin/g++`, `bin/cc`, `bin/c++`, `<triple>-gcc`). `gpucc-unwrapped` installs multi-call hardlinks inspecting `argv[0]`: `g++`/`c++`/`clang++` default to C++ mode and automatically append `-lstdc++ -lm` during link invocations, while `nvcc` activates the `--nvcc-backend-bin`-compatible CUDA flag translator.
2. **GNU `libiberty` `@response` Expansion (`response::walk::<Gnu, _>`)**:
   Exact recursive `@file` tokenization matching GCC `libiberty` `expandargv` (backslash escapes, single/double quotes across whitespace, graceful passthrough of literal `@file` if non-existent)—essential when PyTorch's Nix store `-I`/`-L`/`-rpath` lists exceed Linux `MAX_ARG_STRLEN` (`128 KiB`).
3. **5-Tier Include Search-Path Ordering & `-idirafter` (`glibc` `#include_next` Survival!)**:
   The GPU VFS header resolver enforces strict GCC/Clang directory precedence:
   `[1] -iquote` $\to$ `[2] -I` $\to$ `[3] -cxx-isystem / -isystem` (GCC `libstdc++` `include/c++/14`) $\to$ `[4] gpucc builtin resource-dir` (`stddef.h`, `stdarg.h`, `stdatomic.h`, `immintrin.h`, `arm_neon.h`) $\to$ **`[5] -idirafter` (`glibc-dev/include`)**.
   *Why this is critical*: Nixpkgs passes `glibc-dev/include` via `-idirafter`! If `glibc` sits ahead of `libstdc++` or `resource-dir`, `<cstdlib>`'s `#include_next <stdlib.h>` fails with `"stdlib.h: No such file or directory"` across every C++ package in Nixpkgs! Furthermore, `#include_next` starts searching strictly at `including_file.include_dir_slot + 1`.
4. **GCC `gcc.cc:1277` Make/Ninja Depfile Semantics (`-M`, `-MM`, `-MD`, `-MMD`, `-MF`, `-MT`, `-MQ`, `-MP`)**:
   Matches GCC `gcc/gcc.cc:1277` exactly: when `-MD`/`-MMD` is given without `-MF`, the output `.d` path derives from `-o dir/sub/foo.o` as **`dir/sub/foo.d`** (preserving directory prefix!), or `./foo.d` if `-o` is omitted; `-MMD` excludes Tiers `[3]–[5]` (`-isystem`, builtin, `-idirafter`); `-MQ` escapes Makefile metacharacters (`$` $\to$ `$$`, `#` $\to$ `\#`, space $\to$ `\ `); and `-MP` emits empty phony targets for all dependency headers.
5. **Nix Store-Hash Scrubbing (`-ffile-prefix-map`, `BUILD_PATH_PREFIX_MAP`, & Cubin `.note.nv.tkinfo`)**:
   Applies `-ffile-prefix-mapOLD=NEW` (`-fmacro-prefix-map` + `-fdebug-prefix-map`) and `BUILD_PATH_PREFIX_MAP` during `__FILE__` expansion and DWARF string emission so `$NIX_BUILD_TOP` never leaks into outputs, and scrubs build-only CUDA toolkit `/nix/store/<hash>-...` strings from PTX comments and cubin `.note.nv.tkinfo` ELF sections (`nvidia-tool-wrappers`) so PyTorch runtime closures stay minimal!
6. **Strict ISO Non-Zero Exit Codes (Fixing Issue `#7`) & `libstdc++`/`libc++` Type-Trait Builtins**:
   Guarantees non-zero exit status on all preprocessor, syntax, semantic, `_Static_assert`/`static_assert`, and linker errors so Autoconf/CMake probes succeed reliably, and implements all ~65 `__is_*`/`__has_*`/`__builtin_bit_cast`/`__integer_pack`/`__atomic_*` intrinsics required by GCC 14 `libstdc++` and LLVM 19 `libc++`.
7. **DWARF v5 `.eh_frame` + Itanium C++ Exception Unwinding (`.gcc_except_table` LSDA)**:
   Emits exact `.eh_frame` CIE/FDE records and `.gcc_except_table` LSDAs (`__gxx_personality_v0` via `libgcc_s.so.1`) on both `x86_64` and `aarch64`, ensuring **`pybind11` / `nanobind`** (`torch._C`) reliably catches `c10::Error` across C++/Python FFI boundaries.

---

### 7.4 Staged 4-Phase Engineering Roadmap to `python3Packages.torch`

> [!NOTE]
> **Live Implementation Status & Dual C++17/20 Strategy (`docs/roadmap_and_status.md`)**:
> For the current crate-by-crate implementation matrix (`gpucc-vk`, `gpucc-preproc`, `gpucc-ir`, `gpucc-clang-bridge`, `gpucc-ld`, `gpucc-driver`, `gpucc-ng`), the **dual C++17/20 strategy** (the zero-dep parallel `clang++ -Xclang -ast-dump=json` $\to$ `MirModule` bridge, which is merged, alongside a clean-room algebraic C++17 front end, which is in progress on an unmerged branch), locked 4-ISA scope (`aarch64`, `x86_64`, `NVPTX`, `SPIR-V 1.6`), and the 5-rung Nixpkgs graduation ladder (`UCX`/`UCC` $\to$ `UCC` CUDA $\to$ `CUTLASS`/CuTe $\to$ `NCCL` $\to$ `PyTorch`), see [`docs/roadmap_and_status.md`](./roadmap_and_status.md).

| Phase | Scope & Estimated Code Footprint | Key Engineering Deliverables | Concrete Nixpkgs Verification Gates & Quantitative Targets |
|---|---|---|---|
| **Phase 1: Nix Packaging, `gpucc-ld` & Micro-Batch Daemon** | ~3,500 LOC Rust (`gpucc-ld`, `gpucc-daemon`, `flake.nix`) | - Hermetic `flake.nix` for `x86_64-linux` & `aarch64-linux`<br>- `gpucc-ld` parallel ELF64 linker (`EM_X86_64` + `EM_AARCH64`, Semilattice symbols, BFS `--gc-sections`, 128b Merkle ICF)<br>- `$NIX_BUILD_TOP` sandbox-local 3 ms Micro-Batch Coalescing Daemon + Issue `#7` exit-code hardening | 1. `nix flake check` green on `x86_64-linux` and DGX Spark `aarch64-linux`.<br>2. `gpucc-ld` links Linux 6.12 `vmlinux` and `clang`/`libtorch_cpu.so` precompiled `.o`s **3–8x faster than `lld`** with passing executables. |
| **Phase 2: Portable Flat-MLIR Core & C11/C23 `stdenv`** | ~5,500 LOC Rust + SPIR-V 1.6 kernels *(replaces 55.3K LOC of v1!)* | - `gpucc-hal` (Vulkan 1.4 via zero-dependency `dlopen` FFI + deterministic `std::thread` CPU fallback; not started, tracked as the unmerged `track/hal-vk-backend`)<br>- Passes A1–A5 (`LexEndo16`, `DyckNode`, ANSV Cartesian expressions, Euler-tour scopes, `AffineLayoutMonoid`, `GenKill` SSA dataflow)<br>- `tok` $\to$ `hir` (C11/C23/GNU-C) $\to$ `mir` (`-O2`: `mem2reg`, SROA, GVN, SCCP, inlining) $\to$ `lir::x86_64` & **`lir::aarch64`** | 1. **Bit-identical** ELF output between Vulkan 1.4 GB10 GPU and Grace ARM64 NEON CPU fallback.<br>2. Generated binary runtime within **`1.05x–1.25x` of `gcc -O2`** across `zlib`, `zstd`, `Lua 5.4`, `mbedTLS`, `SQLite` (eliminating v1's `2.5x–7.25x` gap!).<br>3. `gpuccStdenv` builds & passes `checkPhase` for **`pkgs.zlib`, `pkgs.zstd`, `pkgs.sqlite`, `pkgs.openssl`, `pkgs.git`, `pkgs.python3`**, and boots Linux 6.12 SMP in QEMU on **both `x86_64` and `aarch64`**. |
| **Phase 3: C++20 Frontend, Cross-TU Monomorphizer & Unwinding** | ~5,000 LOC Rust (`hir::cxx`, Itanium ABI, `.eh_frame`/LSDA) | - Hierarchical `namespace`/`class`, inheritance/vtables, overload resolution, lambdas, `constexpr` VM, C++20 concepts/`if constexpr`<br>- **Cross-TU Radix-Deduplicated Template Monomorphization**<br>- Unified RAII destructors + `.eh_frame` / `.eh_frame_hdr` / `.gcc_except_table` LSDA<br>- Full `libstdc++` (GCC 14) & `libc++` (LLVM 19) type-trait builtins | 1. `gpuccStdenv` builds & passes tests for **`pkgs.ninja`, `pkgs.cmake`, `pkgs.abseil-cpp`, `pkgs.protobuf`, `pkgs.eigen`, `pkgs.onnx`, and `python3Packages.pybind11`** (verifying C++ $\leftrightarrow$ Python exception unwinding!).<br>2. Cross-TU template deduplication cuts total instantiated `mir` functions by **$\ge 65\%$** on `abseil-cpp` + `protobuf`. |
| **Phase 4: Single-Source CUDA (`.cu`) & Full PyTorch in Nixpkgs** | ~3,500 LOC Rust (`hir::cuda`, `lir::ptx`, `fatbin`, RDC merge) | - Single-pass `.cu` (`__host__`/`__device__`/`__global__`, `<<<...>>>`, extended `__host__ __device__` lambdas, Tensor Core inline PTX)<br>- `lir::ptx` (PTX 8.x for `sm_80`..`sm_121` GB10) + optional external `ptxas` for cubins in `.nv_fatbin` (`cudaSupport = true`) + host launch/registration stubs<br>- In-VRAM `-rdc=true` `gpu.module` merge + `gpucc-nvcc` CMake driver | 1. Pass NVIDIA CUDA Samples, CUB/Thrust unit suites, and CUTLASS GEMM tests on RTX 3090/4090 and **DGX Spark GB10 (`sm_121`)**.<br>2. **`pkgs.python3Packages.torch.override { stdenv = pkgs.gpuccStdenv; cudaSupport = true; }`** builds cleanly from source in Nix and passes PyTorch `pytest test/test_torch.py test/test_nn.py test/test_cuda.py` + end-to-end Transformer training/inference parity! |

**Projected Total `gpucc` v2 Footprint** *(a projection made before implementation; `proto/` is already 58,130 source lines at `5e8a91b` with this roadmap unfinished)*: **~17,500 LOC** of safe, modular, 100% libre MIT/Apache-2.0 Rust + shared `#![no_std]` algebraic kernels (**a 3.1x reduction from v1's 55,353 LOC**), while expanding language coverage from C99 to **C23 + C++20 + CUDA**, host/accelerator coverage from CUDA-only to **Vulkan 1.4 + deterministic CPU SIMD**, target coverage from `x86_64`-only to **`x86_64` + `aarch64` + `PTX 8.x` + `SPIR-V 1.6`**, and build integration to a full **parallel-linking Nixpkgs `stdenv` toolchain**.

---

## Appendix: Mathematical & Architectural Traceability Summary

| Architectural Layer | Algebraic / Relational Primitive | Work / Span Complexity | v1 Bottleneck Eliminated |
|---|---|---|---|
| **Pass A1 (Lexing)** | Phase-2 SIMD Splice + 16-State Myhill–Nerode `LexEndo16` + Sparse Raw Jump | $O(n)$ work, $O(\log n)$ span | Fixes `PRIdPTR"\n"` vs `u8R"`, odd-quote raw strings, `1'000`, line splices |
| **Pass A2 (Delimiters)** | Staged A2a ($D_3$ $\mathcal{B}^4$) $\to$ A2b ($\mathcal{B}_{\text{tpl}}$ `min(k, o)`) $\to$ A2c ($\mathcal{B}_{\text{cuda}}$) | $O(n)$ work, $O(\log n)$ span | Matches `{}`, `()`, `[]`, `X<Y<Z>>>> 2`, `k<<<G<A<B<T>>>::x, 64>>>` |
| **Pass A3 (Expressions)** | Neighbor-Aware `(Type)` P1–P4 + Explicit `:` Ternary ANSV Cartesian Tree | $O(n)$ work, $O(\log n)$ span | Fixes `c ? t : e`, `sizeof(T)+1`, `(S){1}.x`; eliminates `BinFrame stk[16]` |
| **Pass A4.1 (Scopes)** | Zero-Atomic Radix-Sorted Euler-Tour Intervals $[\text{tin}, \text{tout})$ + `decl_tok` | $O(N)$ work, $O(\log N)$ span | Point-of-declaration C/C++ lookup, class member exemption & RAII cleanups |
| **Pass A4.2 (Layouts)** | 3-Tuple Affine Monoid $f_{p,a,s}(x) = \text{align}(x+p, a) + s$ + SysV Bitfield Cursor | $O(F)$ work, $O(\log F)$ span | Exact struct/bitfield/C++ `dsize` & 64-bit ELF section VMA layout |
| **Pass A5 (Dataflow/SSA)** | Pre-SSA `(Gen, Kill)` Semiring + Boissinot 2-Pass SSA Dominance-Forest Liveness | $O(N)$ work, $O(\log N)$ / $O(N)$ space | Exact block-arg loop liveness + ABI-aware Chordal RegAlloc (`2.5x–7.25x` $\to$ `~1.1x`) |
| **Relational Fixed-Point** | Exact `HideSetId(u32)` Macros + 384b ODR/ISA-Sound `MonomorphKey` | $O(k \cdot n)$ work, $O(k \log n)$ span | Zero false-positive macro hides; safe mixed-ISA Cross-TU C++20 templates |
| **`gpucc-ld` Linker** | 48B Semilattice `SegmentedReduce(⊔)` (`Common` $\to$ `.a`) + `wild` BFS + `mold` ICF | $O(S + R)$ work, $O(\log S)$ span | Multi-GB DMA bypass, `PT_GNU_STACK` `PF_R\|PF_W`, zero-`.o` in-VRAM linking |
