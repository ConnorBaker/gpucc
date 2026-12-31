# Next-Gen `gpucc` (`proto/`): Status, Known Gaps, and Nixpkgs Graduation Roadmap

This document describes what is implemented in the `proto/` workspace and `nix/` packaging, what is
not, and what was observed when the tests were run.

- **Snapshot**: `wip/next-gen-algebraic-nix` at `5e8a91b`, checked on 2026-12-31 on `aarch64-linux`
  (NVIDIA GB10 host). Nothing here was checked on `x86_64-linux`.
- **How it was checked**: by reading the sources and tests, running the test suite in the pure Nix
  sandbox and in the flake dev shell, and compiling small probe programs with the built binaries.
  Claims in the older revision of this file that could not be reproduced were removed.
- **Read this first**: at this commit `nix build .#gpucc-proto` **fails** in its check phase, and
  therefore so do `.#gpucc-ng-cc`, `.#gpucc-ng-stdenv`, `.#gpucc-graduation-suite`, and
  `nix flake check`. See [§6](#6-verification-process-and-results-at-this-commit).

Related documents:

- [`proto/README.md`](../proto/README.md): developer guide (layout, dependency graph, build, test, environment variables).
- [`nix/README.md`](../nix/README.md): flake outputs and how to run the checks.
- [RFC-0001](./next_gen_architecture_rfc.md): the design. It starts with a list of where the implementation diverges from it.
- [PyTorch and Nixpkgs requirements](./pytorch_nixpkgs_requirements.md): the requirement inventory the graduation ladder is measured against.

---

## 1. Locked scope

1. **Four target ISAs**: `aarch64` (AAPCS64) and `x86_64` (SysV AMD64) for host code, `NVPTX` (PTX
   text, assembled by NVIDIA's `ptxas`) and `SPIR-V 1.6` for device code. Deferred: `riscv64`,
   `amdgcn`, Mach-O, COFF/PE, WebAssembly.
   - State today: the host backends and the PTX backend exist. SPIR-V 1.6 is produced only for the
     twelve hand-written monoid scan kernels in `gpucc-vk`. There is no C/C++-to-SPIR-V code
     generator, and `gpucc-ng --target=spirv64` is rejected.
2. **Vulkan 1.4 minimum**: `gpucc-vk` refuses loaders and devices below `VK_API_VERSION_1_4` and
   has no 1.2/1.3 fallback paths (`proto/gpucc-vk/src/device.rs`, `ffi.rs`).
3. **Zero external crates**: `proto/Cargo.lock` lists the seven workspace packages and nothing else.
4. **Rust edition 2024**: set in all seven `Cargo.toml` files.
5. **Priority**: compile and link throughput and language/ABI coverage come before `-O2`/`-O3`
   optimization work.

License fields are not uniform: `gpucc-driver`, `gpucc-ir`, and `gpucc-ld` declare `MIT`; the other
four declare `MIT OR Apache-2.0`. The repository ships only the MIT [`LICENSE`](../LICENSE) text.

---

## 2. What runs end to end today

There are three ways to compile something. They share crates but not capabilities.

| Entry point | Front end | Code generation | Link step | Used by |
|---|---|---|---|---|
| `gpucc-ng` | native `gpucc-ir` front end (no preprocessing) | `gpucc-ir` AArch64 / x86-64 / PTX | `gpucc-ld`, static `ET_EXEC` only, objects passed in sealed `memfd`s | `proto/gpucc-ng` test |
| `gpucc-clang-bridge` | external `clang++ -Xclang -ast-dump=json` | `gpucc-ir` MIR and backends | the system `gcc`/`g++` (and `ld -r` for `-c` with a fatbin) | `gpucc-ng-cc`, `gpuccNgStdenv`, the graduation suite |
| `gpucc-ir compile` | native front end | `gpucc-ir` backends | none (emits one `.o` or `.ptx`) | `gpucc-ir` tests |

Consequences that the older text hid:

- The Nix `stdenv` path (`gpuccNgStdenv`) does **not** use the native front end, `gpucc-preproc`,
  or `gpucc-ld`. It uses Clang for parsing and the system linker for linking.
- `gpucc-ng` does not preprocess. `#` lines are skipped as comments, so `#include` and `#define`
  have no effect (`#define ANSWER 42` followed by `return ANSWER;` fails with
  ``undefined identifier `ANSWER` ``).
- No compiler pass runs on the GPU. The Vulkan engine executes four monoid prefix scans in its own
  tests and benchmarks. `gpucc-ng --vk-accel` runs one lexical scan and discards the result.
- The micro-batch coalescing daemon and the `nvcc` persona exist as library code with tests. No
  binary starts the daemon or answers as `nvcc`.

---

## 3. Crate-by-crate status

Line counts are `wc -l` over `src/*.rs` and `tests/*.rs`; test counts are `#[test]` attributes.
Workspace total: 58,130 source lines, 22,104 test lines, 186 tests.

| Crate | Status | `src` LOC | test LOC | tests | One-line summary |
|---|---|---:|---:|---:|---|
| [`gpucc-driver`](../proto/gpucc-driver) | **Partial** | 5,075 | 3,707 | 38 | CLI, `-std=` matrix, depfiles, fatbin packager, VFS hash: done as a library. Daemon and `nvcc` persona are not wired into any binary. |
| [`gpucc-preproc`](../proto/gpucc-preproc) | **Partial** | 7,366 | 2,511 | 38 | Preprocessor library is implemented and tested. No driver calls it. |
| [`gpucc-ir`](../proto/gpucc-ir) | **Partial** | 18,507 | 5,007 | 38 | A C subset plus function/struct templates to AArch64, x86-64, PTX. Large C gaps; by-value struct ABI is wrong. |
| [`gpucc-clang-bridge`](../proto/gpucc-clang-bridge) | **Partial** | 8,905 | 2,266 | 16 | Clang AST to MIR for an integer/`float` C and C++ subset. Several C++ features are accepted and miscompiled. |
| [`gpucc-ld`](../proto/gpucc-ld) | **Partial** | 11,050 | 6,526 | 39 | Static and dynamic ELF64 linking with GC, ICF, TLS LE/IE, veneers. No version scripts, `TLSDESC`, `.eh_frame_hdr`, `--whole-archive`. |
| [`gpucc-vk`](../proto/gpucc-vk) | **Done** for its scope; integration **not started** | 6,586 | 1,770 | 16 | Vulkan 1.4 engine for four monoid scans, plus a multi-TU wave batcher with CPU fallback. Not connected to the compiler. |
| [`gpucc-ng`](../proto/gpucc-ng) | **Partial** | 641 | 317 | 1 | Glue: native front end, fatbin packaging, sealed-`memfd` static link. |

### 3.1 `gpucc-driver`

Done (library, `#![forbid(unsafe_code)]`):

- GNU `libiberty` `@response` expansion with `(dev, ino)` cycle detection and a 262,144-argument cap.
- One CLI parser for Clang/GCC/`nvcc` spellings: `--target=aarch64|x86_64|nvptx64|spirv64`, `-c`,
  `-S`, `-E`, `-o`, five include tiers, `-D`/`-U`, `-M*` depfile flags, `-gencode`/`-arch`,
  `-fgpu-rdc`/`-rdc=`, `-optf`, `-ccbin`, `-X<tool>` lists, `-dc`/`-dw`/`-dlink`/`-fatbin`/`-ptx`/`-cubin`.
- `-std=` matrix from C89 to GNU23 and C++98 to GNU++26, with `__STDC_VERSION__`, `__cplusplus`,
  and `__STRICT_ANSI__` values. An unknown `-std=` value is an error (`90089ab`).
- `nvcc --version` and `nvcc -v` text that CMake's CUDA modules parse. Two `#[ignore]`d tests run
  real CMake against a stand-in `nvcc` script that prints this text and compiles with `g++`; both
  pass in the dev shell with `--ignored`.
- GCC-compatible `.d` formatter (`-M`, `-MM`, `-MD`, `-MMD`, `-MF`, `-MT`, `-MQ`, `-MP`).
- `.nv_fatbin` / `__nv_relfatbin` container builder and parser, and an ELF64 `.o` packager with
  `.nvFatBinSegment` for both host architectures. Tests feed the output to `cuobjdump` and to
  `ptxas`-built cubins when those tools are found.
- 128-bit content-hashed VFS (SipHash-1-3, fixed key) and a Unix-socket micro-batch coalescing
  server and client with adversarial tests (stalled sockets, oversized frames, paused readers).

Known gaps:

- No binary. `--daemon`, `--socket`, and the daemon tuning flags are parsed and then unused: no
  executable starts `CoalescerServer`.
- No executable identifies itself as `nvcc`. `DriverPersona` and `parse_argv` are used only by tests.
- `nvlink` is never invoked. `-Xnvlink` arguments are parsed and stored.
- `gpucc-ng` consumes only target, inputs, output, `-c`, `--freestanding`, RDC, `-gencode`, and
  depfile options. Parsed include directories, macros, `-std=`, and `-fPIC` are ignored there.

### 3.2 `gpucc-preproc`

Done (library, `#![forbid(unsafe_code)]`):

- Conditional-directive monoid (`#if` through `#elifndef`) with a parallel prefix scan and exact
  diagnostics for unbalanced input; property tests for associativity.
- `#if` expression evaluator with 64-bit arithmetic, short-circuiting, target-typed character
  constants, `defined`, `__has_include`, `__has_builtin`, `__has_cpp_attribute`, `__has_attribute`.
- Macro expander: object- and function-like macros, variadics, GNU named variadics, `__VA_OPT__`,
  `, ## __VA_ARGS__`, stringification, pasting, digraphs, `__COUNTER__`, `_Pragma`, and GCC-style
  rescanning (deferred-recursion idioms match `gcc -E`, `d51f48a`). Expansion is capped at
  4,194,304 tokens.
- Include resolver: five search tiers, `#include_next`, `-include`, `-nostdinc`, `-MD` versus
  `-MMD` tracking, include depth limit of 200, `#pragma once` and include-guard skipping, and a
  shared content-hashed header cache.
- Predefined macros for `aarch64-linux`, `x86_64-linux`, and `nvptx64`, in C11, C++17, C++20, and
  CUDA host/device modes. CUDA version macros default to 13.5.
- Tests preprocess real glibc/GCC headers and CUDA 13.5 CCCL headers when the host has them, and
  skip those parts otherwise.

Known gaps:

- **Not connected to any compiler.** No crate depends on `gpucc-preproc`. `gpucc-ng` and `gpucc-ir`
  do not preprocess; the Clang bridge lets Clang do it.
- No command-line tool (`-E` equivalent).
- Language modes are the five listed above, not the full `-std=` matrix of `gpucc-driver`.

### 3.3 `gpucc-ir`

Done:

- Five algebraic passes with property tests: DFA lexer, Dyck delimiter matching, ANSV expression
  parsing, affine struct layout with Euler-tour scopes, and `(Gen, Kill)` liveness.
- C front end for: `_Bool`, 8/16/32/64-bit integers, `float`, `double`, pointers, arrays, `struct`,
  `union`, `enum`, `typedef`, function pointers and indirect calls, `static inline`, globals with
  constant initializers, string literals, `if`/`while`/`for`/`do`/`switch`/`goto`, calls to variadic
  library functions, hex floats, and the builtins `__builtin_expect`, `__builtin_clz*`/`ctz*`/
  `popcount*`/`bswap*`, `__atomic_load_n`/`store_n`/`fetch_add`, `__sync_synchronize`.
- `template<typename T>` functions and structs, with cross-TU deduplicated instantiation emitted as
  `STB_WEAK`.
- CUDA execution-space split (`__global__`, `__device__`, `__host__`; `threadIdx`, `blockIdx`,
  `blockDim`, `gridDim.x`) into a host module and a device module.
- Back ends: AArch64 and x86-64 ELF64 relocatable objects (per-function sections, non-PIC and
  `-fPIC`), and PTX 8.0 text with a configurable `.target`. A register allocator driven by the
  liveness pass and a small set of peepholes.
- Differential tests compile each unit with `gpucc-ir` and with `gcc`, link both against the same
  driver, and compare output (`fad8603`). x86-64 objects are executed under `qemu-x86_64` when a
  cross `gcc` and qemu are on `PATH`, and checked structurally otherwise.

Known gaps (each observed with `gpucc-ir compile --target=aarch64` at this commit):

- **No preprocessing**: `#` lines are comments, so every program must be self-contained.
- **By-value structs are miscompiled, without a diagnostic.** A caller compiled by `gpucc-ir` passes
  a struct argument incorrectly, and functions returning a struct (8 bytes or 24 bytes) return
  garbage to a `gcc`-compiled caller. A fix for call arguments exists on the unmerged
  `track/cuda-runtime-abi` (`2c6a89b`).
- `long double` is accepted but is 8 bytes (16 under AAPCS64 and `gcc`).
- Rejected: bit-fields, variable-length arrays, `__attribute__`, `__builtin_va_list` and
  `va_start`/`va_arg` (a `...` parameter list parses, but the arguments cannot be read),
  `__thread`/`_Thread_local`, compound literals, designated initializers, statement expressions,
  `_Static_assert`, `_Alignof`, `__int128`, `_Complex`, vector types (`vector_size`), inline
  assembly.
- C++: classes with member functions and namespaces are rejected. The clean-room C++17 front end
  is on an unmerged branch ([§4](#4-in-flight-tracks-in-progress-not-merged)).
- CUDA: the `kernel<<<...>>>` launch syntax is rejected. There is no `cudart` launch or fatbin
  registration code, no `__shared__`, no warp shuffles, no inline PTX.
- No `.S` input, no SIMD intrinsics, no DWARF (`-g`), no `.eh_frame` generation.
- Compile passes run on CPU threads only (`SequentialBackend`, `ParallelCpuBackend`).

### 3.4 `gpucc-clang-bridge`

Done (`#![forbid(unsafe_code)]`):

- Runs an unwrapped `clang++` per TU in parallel, parses the JSON AST with a non-recursive arena
  parser, and lowers it straight to `gpucc-ir` MIR.
- C11 and C++17/20 subset: integers of all widths, `float`, pointers, references, arrays, structs
  and classes, constructors with member initializers, methods, operator overloads, lambdas with
  captures, function and class templates including partial specialization, `if constexpr`,
  `constexpr` folding, `switch`, loops, direct calls including calls into libc.
- CUDA `.cu`: host side and device side lowered separately, PTX 8.0 emitted, optional `ptxas`
  cubin, both packed into `.nv_fatbin`. A synthetic prelude stands in for CUDA headers by default.
- Cross-TU deduplication of identical weak template instantiations when linking in one invocation
  (keyed on symbol and AST body fingerprint); anonymous-namespace symbols stay local (`854b27e`).
- GCC-compatible driver surface: `--version`, `-v`, `-dumpmachine`, `-dumpversion` (reports GCC
  13.3.0 compatibility), `@response`, `-M*` depfiles with real header lists, `-E` and
  `-fsyntax-only` forwarded to Clang, C inputs kept as C under C++ driver names.

Known gaps. Rejected with an error:

- `double` and `long double` in any computed value, parameter, or result. `gpucc-ir` MIR has `F64`;
  the bridge does not emit it yet.
- By-value struct returns larger than 8 bytes, and AAPCS64 homogeneous float aggregates.
- Mutable global variables, in C and in C++ (only `const`/`constexpr` globals are folded).
- Function pointers and any other indirect call.
- `new`/`delete`, range-based `for`, `goto`, `throw`, `try`/`catch`.

Accepted and **miscompiled, without a diagnostic** (each confirmed by running a small program):

- Destructors are never called.
- `virtual` calls are dispatched statically; there are no vtables.
- Fields of a base class overlap the derived class's own fields.
- `static` local variables do not keep their value between calls.
- `kernel<<<...>>>` evaluates its arguments and does nothing else. No kernel is launched.

Driver gaps:

- Objects are always non-PIC. `-fPIC`, `-O*`, `-g`, and most other `-f`/`-m` flags are dropped.
- Linking is delegated to the system `gcc`/`g++`, not to `gpucc-ld`.
- Needs an unwrapped Clang. With the Nix-wrapped `clang++` the device-side compile fails because
  the wrapper adds hardening flags that Clang rejects for `nvptx64`.

### 3.5 `gpucc-ld`

Done (`unsafe` confined to `mmap_io.rs`):

- Inputs: ELF64 `.o`, GNU `.a` (including `/SYM64/` and archives without a symbol table), `.so`,
  and GNU `ld` text scripts (`GROUP`, `INPUT`, `AS_NEEDED`), read through `mmap` or kernel-sealed
  `memfd`s whose seals are checked before mapping.
- Symbol resolution as a join-semilattice with segmented reduction; COMDAT groups.
- `--gc-sections`, `SHF_MERGE | SHF_STRINGS` deduplication, and `--icf=safe|all`.
- Outputs: static `ET_EXEC`, dynamic executable, PIE, and `-shared`, with `.interp`, `.dynsym`,
  `.gnu.hash`, `.plt`/`.got.plt`, `.rela.dyn`/`.rela.plt`, `PT_GNU_RELRO`, `DT_SONAME`,
  `DT_RUNPATH`, `--as-needed`, `--push-state`/`--pop-state`, `-z now`.
- TLS local-exec and initial-exec on both architectures (`PT_TLS`).
- AArch64 range-extension veneers computed to a fixed point, with islands before and after a
  caller section (`c70686c`).
- `COPY` relocations and canonical PLT entries for non-PIC executables; errors instead of bad
  output for non-PIC code in `-pie`/`-shared` and for dynamic relocations in read-only sections
  (`c70686c`).
- `--fatbin-after-bss` places `.nv_fatbin` in a trailing segment after `.bss`.
- `PT_GNU_STACK` is `RW`.

Known gaps:

- No `--version-script`, and no symbol-version output (`.gnu.version*`). Versioned symbols in input
  `.so` files are only filtered.
- No `TLSDESC`, general-dynamic, or local-dynamic TLS relocations.
- `.eh_frame` is copied through. No `.eh_frame_hdr` / `PT_GNU_EH_FRAME` is produced; `--eh-frame-hdr`
  is accepted and ignored. No CIE deduplication.
- `--build-id` and `--hash-style=` are accepted and ignored.
- Not implemented, and rejected as `unrecognized option`: `--whole-archive`, `--start-group`,
  `--exclude-libs`, `--symbol-ordering-file`, `--export-dynamic`, `-Bsymbolic`, `-T` scripts.
- No `IRELATIVE` relocations, so `IFUNC` definitions in input objects are not supported (`IFUNC`
  symbols imported from a `.so` are treated as ordinary functions). No `DT_RELR`, no static PIE,
  no debug-section handling (non-allocated debug sections are dropped), `SHT_REL` inputs rejected.
- All "live" tests run on AArch64 only. x86-64 output is checked with `readelf`, not executed.

### 3.6 `gpucc-vk`

Done:

- `dlopen`-based Vulkan bindings written by hand against `vulkan_core.h` 1.4, with no binding crate.
- A direct binary SPIR-V 1.6 emitter for twelve compute kernels (four monoids: `LexEndo16`,
  `AffineAlign`, `BicyclicDyck`, `PolyHashEndo64`; three stages each). A test runs all twelve
  through `spirv-val --target-env vulkan1.4`.
- A compute engine using buffer device addresses and push constants (no descriptor sets), inline
  shader modules, and `vkCmdPipelineBarrier2`; `UnifiedBuffer<T>` for host-visible device memory.
- `AdaptiveWaveEngine` (`4a721f6`): flattens a wave of translation units into one scan per
  operation, picks a Vulkan device or deterministic multi-threaded CPU scans (CPU below
  16,384 elements by default), and pools buffers. Tests assert bit-identical results on NVIDIA
  GB10, Mesa lavapipe, and the CPU path, including under the Khronos validation layer with
  synchronization validation.

Known gaps:

- Not a `gpucc_ir::algebra::ComputeBackend`, and not used by any compiler or linker pass. The two
  crates define separate `Monoid` traits.
- `gpucc-ng --vk-accel` is the only caller outside the crate's own tests and CLI; its result is unused.
- No general code generation to SPIR-V.
- Known cost (`4a721f6`): the lexical wave runs its CPU pre-pass twice per translation unit.

### 3.7 `gpucc-ng`

Done (`#![forbid(unsafe_code)]`):

- Content-hashes inputs, compiles each TU on its own thread with the native front end, packs device
  code into a fatbin object (PTX, plus cubins when `--ptxas` or `PTXAS` names a `ptxas`), stages
  every object in a sealed `memfd`, and links with `gpucc-ld` (`--gc-sections` and `--icf=safe` on
  by default). `-c`, `--target=nvptx64`, depfile flags, `--vk-probe`, `--stats`.
- One end-to-end test builds a C++-template plus CUDA program this way and runs it natively.

Known gaps:

- Inherits every `gpucc-ir` front-end gap, including no preprocessing.
- Does not use `gpucc-preproc` or `gpucc-clang-bridge`.
- Static executables only: no `-shared`, `-pie`, `-l`, or `-L`; `-fPIC` is not forwarded to code generation.
- Depfiles list only the primary source, never headers.
- Uses the target-neutral pipeline, so plain `char` is signed even on AArch64.
- No daemon mode, no `nvlink`, no kernel launch.

### 3.8 Nix packaging

| Piece | State |
|---|---|
| `gpucc-proto` | Builds all seven crates and runs `cargo test` in the sandbox. **Check phase fails at this commit.** |
| `gpucc-ng`, `gpucc-ir`, `gpucc-ld`, `gpucc-vk`, `gpucc-clang-bridge` | Symlink packages over `gpucc-proto`; blocked by the same failure. |
| `gpucc-ng-cc` | `wrapCCWith` wrapper whose `cc`/`gcc`/`g++`/`clang`/`clang++` entry points all run `gpucc-clang-bridge`. Blocked by `gpucc-proto`. |
| `gpucc-ng-stdenv` (`gpuccNgStdenv`) | `overrideCC stdenv gpucc-ng-cc`. Blocked by `gpucc-proto`. |
| `gpucc-graduation-suite` | Four synthetic derivations. They pass when built against a `gpucc-proto` with `doCheck = false`; blocked otherwise. |
| v1 packages (`gpucc`, `gpucc-cc`, `gpucc-stdenv`, `gpucc-test-pkg`, `gpucc-gpu-test-pkg`) | Not re-verified in this refresh. |

---

## 4. In-flight tracks (in progress, not merged)

None of the following is part of this branch. Branch positions were read on 2026-12-31 and are
relative to `5e8a91b`. Descriptions of unmerged work come from the branches' commit messages and
file lists; that code was not built or tested for this document.

| Track | Branch | State | Content |
|---|---|---|---|
| Clean-room C++17 red-team fixes | `track/cxx17-cleanroom` | Two commits ahead (`63bce16`, `7898a3a`), 24 behind. Not merged. | Native C++17 front end in `gpucc-ir` (`cxx_frontend.rs`, `constexpr_eval.rs`, `itanium_mangle.rs`): namespaces, classes, constructors and destructors, class templates and partial specialization, fold expressions, `constexpr`, lambdas, Itanium mangling. `7898a3a` fixes 11 red-team findings (indirect struct returns, by-value class arguments, `break`/`continue`, partial ordering). The sources contain no virtual functions, inheritance, exceptions, or concepts. |
| CUDA runtime ABI red-team fixes | `track/cuda-runtime-abi` | Two commits ahead (`8599b15`, `2c6a89b`), 24 behind. Not merged. | `kernel<<<>>>` launch stubs, `.init_array` fatbin registration, `__shared__`, atomics, shuffles, inline PTX, `-fgpu-rdc` with `nvlink`; round-2 fixes including the by-value struct call ABI. |
| `gpucc-ehframe` | `track/eh-frame-unwinder` | One commit ahead (`9f3bf81`), 19 behind. Not merged. | A new standalone crate: `.eh_frame` CIE/FDE emitter, `.eh_frame_hdr` builder, LSDA encoder. The commit does not touch `gpucc-ir` or `gpucc-ld`, so neither produces unwind tables yet. |
| `gpucc-ld` version scripts and dynamic TLS | `track/ld-version-script-tlsdesc` (same commit as `track/ld-tls-gnu2`) | One commit ahead (`1c16dd1`), 15 behind. Not merged. | `--version-script`, `.gnu.version` / `.gnu.version_d` output, `--dynamic-list`, AArch64 `TLSDESC`, x86-64 `TLSGD` / `TLSLD`. |
| `gpucc-as` | `track/gpucc-as` | No commits yet. | Planned: an assembler for a GNU `as` subset (`.S` inputs, host inline assembly). |
| `gpucc-hal` | `track/hal-vk-backend` | No commits yet. | Planned: the Vulkan engine exposed as a `ComputeBackend` so compiler passes can run on it. |
| Nixpkgs graduation reality-check | `track/nixpkgs-graduation` | No commits yet. | Planned: attempting the real ladder packages and recording what breaks. |

---

## 5. Nixpkgs graduation ladder

No rung has been attempted against the real Nixpkgs package on this branch. Nothing in `nix/`
builds `ucx`, `ucc`, `cutlass`, `nccl`, or `torch` with a `gpucc` toolchain. The graduation suite
uses small synthetic sources written for it.

A checked box means the capability exists and has a passing test on this branch. It does not mean
the rung's package builds.

### Rung 1: C systems packages (`pkgs.ucx`, `pkgs.ucc` without CUDA)

- [x] `stdenv` plumbing: `gpuccNgStdenv`, compiler-identification probes, `@response` files, multi-TU C11 builds (graduation `cmakeProbes`, `c11MultiTu`; through Clang and the system linker)
- [x] Depfiles with real header prerequisites, `-MMD` excluding system headers (`854b27e`)
- [x] `gpucc-ld` shared libraries, PIE, PLT/GOT, `.gnu.hash`, `libc.so` `GROUP` scripts, TLS LE/IE (standalone tests)
- [x] Standalone C preprocessor with `#include_next` and GNU extensions (`gpucc-preproc` tests)
- [ ] Bridge: `double`, mutable globals, function pointers, `goto`, struct returns over 8 bytes
- [ ] Bridge: `-fPIC` objects, so that shared libraries can be built
- [ ] Native path: preprocessor wired in; bit-fields, `__attribute__`, designated initializers, compound literals, `va_list`, correct by-value struct ABI
- [ ] `gpucc-ld` used by the `stdenv` link step instead of the system linker
- [ ] `.S` sources and host inline assembly (`gpucc-as` track)
- [ ] A derivation that builds `pkgs.ucx` or `pkgs.ucc` and passes its checks

### Rung 2: C host plus a few `.cu` files (`pkgs.ucc` with CUDA)

- [x] PTX 8.0 for templated `__global__` kernels, accepted by `ptxas` when it is available
- [x] `.nv_fatbin` and `.nvFatBinSegment` objects, readable by `cuobjdump`
- [x] `nvcc` flag parsing and `nvcc --version` / `-v` text that real CMake accepts (library and tests only)
- [ ] Kernel launch: `kernel<<<>>>` is a no-op in the bridge and rejected by the native front end
- [ ] Fatbin registration at load time (`__cudaRegisterFatBinary` from `.init_array`)
- [ ] A driver binary that answers as `nvcc`
- [ ] `__shared__`, atomics, warp shuffles
- [ ] Compiling against real `cuda_cudart` / CCCL headers in the code-generation path
- [ ] A kernel compiled by this toolchain executing on a GPU

### Rung 3a: C++17 with heavy CUDA templates (`cudaPackages.cutlass`, CuTe)

- [x] CuTe-style layout algebra through the bridge: partial specialization, `if constexpr`, `constexpr`, lambdas (graduation `cuteCpp20Gemm`, synthetic header)
- [x] Cross-TU weak-template deduplication with `libstdc++`-compatible mangled names from Clang
- [ ] Correct destructors, inheritance layout, and virtual dispatch in the bridge
- [ ] `double`, `new`/`delete`, range-based `for`, indirect calls in the bridge
- [ ] Clean-room C++17 front end merged
- [ ] Inline PTX and everything unchecked in Rung 2
- [ ] Real CUTLASS headers compiled

### Rung 3b: C++17 with relocatable device code (`cudaPackages.nccl`)

- [x] `__nv_relfatbin` and 32-byte-aligned `__nv_module_id` packaging (`gpucc-driver` test with `cuobjdump`)
- [x] `-shared` output with `DT_SONAME` (`gpucc-ld`)
- [ ] `nvlink` orchestration for `-rdc=true`
- [ ] Exceptions: unwind tables, `.eh_frame_hdr`, LSDA
- [ ] RTTI and vtables
- [ ] Everything unchecked in Rungs 1 to 3a

### Rung 3c: Large C++17 with CPU dispatch, vendored asm, and optional CUDA (`opencv4`)

Staged: CPU-only minimal (`core`, `imgproc`, `imgcodecs`; no `dnn`, CUDA, Python, FFmpeg, GStreamer, IPP),
then `dnn` (protobuf, flatbuffers), then the CUDA contrib modules (`cudaarithm`, `cudafilters`, NPP).

- [ ] CPU-dispatch translation units: per-TU `-mavx2`/`-mavx512*`/`-march=armv8.x+sve` flags (the cache
      digest isolates them, but codegen for vector types is missing)
- [ ] SIMD vector IR and `<arm_neon.h>`/`<arm_sve.h>`/`<immintrin.h>` builtins for OpenCV universal intrinsics
- [ ] Heavy templates (`cv::Mat_<T>`, `cv::Vec<T, n>`, `parallel_for_`), RTTI, vtables, exceptions
- [ ] GNU assembler for vendored libjpeg-turbo / libpng NEON `.S`
- [ ] Precompiled-header flags accepted (`-include`/`-Winvalid-pch`) or skipped
- [ ] `--version-script` on the produced `.so`
- [ ] Templated `.cu` plus NPP/cuBLAS linking for the CUDA modules
- [ ] Everything unchecked in Rungs 1 to 3b

### Rung 4: C++20, `pybind11`, multi-gigabyte DSOs (`python3Packages.torch`)

- [x] `.nv_fatbin` placed after `.bss` (`--fatbin-after-bss`)
- [x] AArch64 veneers for branches out of `CALL26`/`JUMP26` range
- [x] `PT_GNU_STACK` without the execute bit
- [x] `--as-needed`, `--push-state`, `--pop-state`, `-z now`
- [x] `nvcc` persona text for `CMAKE_CUDA_COMPILER_ID=NVIDIA` (library only)
- [ ] `--whole-archive`, `--version-script`, `--exclude-libs`, `--symbol-ordering-file`
- [ ] `TLSDESC`, symbol versioning output, `.eh_frame_hdr`
- [ ] SIMD vector types and intrinsics (`<immintrin.h>`, `<arm_neon.h>`, SVE), OpenMP
- [ ] DWARF (`-g`)
- [ ] `libstdc++` type-trait builtins and C++20 library features in a code-generating path
- [ ] Extended device lambdas, `__launch_bounds__`, dynamic `__shared__`, the inline-PTX tiers listed in the requirements document
- [ ] Everything unchecked above

---

## 6. Verification process and results at this commit

### 6.1 Process

1. **Independent adversarial red-team audits.** After a feature lands, a separate reviewer tries to
   break it. Each confirmed bug gets a reproducer in `tests/redteam_*.rs` that fails before the fix.
   Recorded rounds on this branch: `43496e9` (`gpucc-vk`), `c70686c` (`gpucc-ld` dynamic linking,
   8 bugs), `d51f48a` (`gpucc-preproc`, 8 bugs), `854b27e` (`gpucc-clang-bridge`, 10 bugs),
   `fad8603` (`gpucc-ir` C99/IEEE-754/PIC).
2. **Round-2 sign-off.** A second audit re-checks the fixes before a track is merged. What the
   repository records of this: the message of `b9f0aa0` says the two design documents went through
   two independent red-team rounds; `gpucc-ld` has one reproducer tagged as a round-2 finding
   (`test_redteam_r2_medium1_...`); and `2c6a89b`, on the unmerged CUDA track, is a round-2 fix
   commit. Audit reports and sign-off verdicts are not stored in the repository, so this document
   does not label any crate "Round-2 verified".
3. **Pure-Nix-sandbox test runs.** `nix build .#gpucc-proto` runs `cargo test` with
   `GPUCC_PURE_SANDBOX=1`, Mesa lavapipe as the only Vulkan driver, and no NVIDIA tools.
4. **Live GB10 execution.** The same tests run on the DGX Spark host, where the Vulkan tests
   require the NVIDIA device and the CUDA tests use real `ptxas` and `cuobjdump`.

### 6.2 Results (2026-12-31, `5e8a91b`, `aarch64-linux`)

| Environment | Passed | Failed | Ignored | Notes |
|---|---:|---:|---:|---|
| Pure Nix sandbox (`nix build .#gpucc-proto`, rerun with `--no-fail-fast` to see every target) | 176 | 8 | 2 | The derivation fails. |
| Flake dev shell on the GB10 host, NVIDIA Vulkan driver visible | 181 | 3 | 2 | Vulkan tests ran on `NVIDIA GB10` and `llvmpipe`. |
| Same, NVIDIA Vulkan driver not visible to the loader | 175 | 9 | 2 | Six `gpucc-vk` tests insist on an NVIDIA device when `/dev/nvidia0` exists. |

The eight sandbox failures:

- `gpucc-ir` `c99_abi_and_pic::redteam_trap1_ieee754_nan_compare_branch_fusion_and_mixed_stack_args`:
  output differs from the `gcc` reference. It also fails in the dev shell (nixpkgs `gcc` 16.2.0)
  and passes when the reference compiler is Ubuntu `gcc` 13.3.0. Not root-caused.
- `gpucc-ld` `dynamic_tls_and_veneers` (3 tests) and `redteam_dynamic_regressions` (4 tests): the
  linked programs cannot be executed, or `libgcc` is not found. These tests pass
  `--dynamic-linker=/lib/ld-linux-aarch64.so.1` and search FHS library directories, neither of
  which exists in the sandbox. On the host, six of them pass in the dev shell and the seventh
  (the `libgcc` one) passes once the Ubuntu toolchain comes first on `PATH`.

The three dev-shell failures are the `gpucc-ir` test above, one `gpucc-ld` test that cannot find
`libgcc` through the Nix `gcc`, and the bridge's CUDA test, which fails with the wrapped `clang++`
and passes once `GPUCC_CLANG_BIN` names the unwrapped one.

Every test passed in at least one of these environments. No single environment passes all of them.

Graduation suite: all four derivations build and pass in the sandbox when given a `gpucc-proto`
built with `doCheck = false`. Through the flake outputs they cannot be built until the
`gpucc-proto` check phase passes.

Not run in this refresh: `nix flake check` as a whole, the v1 packages and `gpucc-test-pkg`, and
anything on `x86_64-linux`.

### 6.3 Numbers

No throughput or speed-up figure is quoted for `proto/`. None appears in a commit message, and the
only timings the tests print come from unoptimized `cargo test` builds. Figures in the previous
revision of this file (translation units per second, GB/s, speed-up factors) had no such source and
were removed. Counts cited from commit messages carry their SHA.

---

## 7. Deferred research directions

Not scheduled before the graduation targets:

- GPU e-graphs / equality saturation for device-side optimization.
- Per-TU Nix build-graph scheduling paired with the zero-`.o` link path.
- Parallel DWARF v5 emission.
- Additional targets (`riscv64`, `amdgcn`, WebAssembly, Mach-O).
