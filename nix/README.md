# Nix Packaging, `gpucc-cc` Compiler Driver, and `gpuccStdenv`

This directory packages [`gpucc`](../README.md) as a reproducible Nix flake supporting both **`x86_64-linux`** (native) and **`aarch64-linux`** (cross-emitting `EM_X86_64` ELF64 objects on ARM64 Grace + NVIDIA Blackwell GB10 hardware), alongside a GCC/Clang-compatible compiler driver (`gpucc-cc`) and an experimental Nixpkgs `stdenv` (`gpuccStdenv`).

## Directory Layout

| File | Purpose |
|---|---|
| [`../flake.nix`](../flake.nix) | Flake entry point exporting `packages` (`gpucc`, `gpucc-cc`, `gpucc-stdenv`, `gpucc-test-pkg`, `gpucc-gpu-test-pkg`, and the 100% libre FOSS next-gen packages `gpucc-proto`, `gpucc-ng`, `gpucc-ir`, `gpucc-ld`, `gpucc-vk`), `checks`, `overlays.default`, and `devShells` for `x86_64-linux` and `aarch64-linux`. |
| [`gpucc-proto.nix`](./gpucc-proto.nix) | Zero-external-dependency Rust 2024 derivation (`MIT OR Apache-2.0`, zero unfree dependencies) building the unified `proto/` workspace (`gpucc-ng`, `gpucc-ir`, `gpucc-ld`, `gpucc-vk`, `gpucc-driver`) and running all 64 algebraic, zero-`.o` `SealedMemfd` linker, fatbin, and Mesa `lavapipe` Vulkan 1.4 SPIR-V tests inside the pure Nix sandbox. |
| [`gpucc.nix`](./gpucc.nix) | Builds `gpucc` and `gpucc-client` with `cudaPackages_13_4` (`nvcc` pre-baking `sm_89`/`sm_90`/`sm_120`/`sm_121` SASS + `compute_90` PTX), bundles freestanding headers (`$out/include/*.h`), wires pure `x86_64` target binutils/glibc, and stages `0700` `CWE-377`-safe `libcuda.so.1` symlinks on non-NixOS hosts. |
| [`gpucc-client.nix`](./gpucc-client.nix) | Standalone zero-CUDA derivation for the `<0.5 ms` Unix-socket daemon client (`src/gpucc_client.c`). |
| [`gpucc-cc.c`](./gpucc-cc.c) | Native C11 GCC/Clang-compatible compiler driver handling cycle/bomb-safe GNU `libiberty` `@response` files, 2-token GCC flags, `-dumpmachine`/`-print-*` probes, `-MQ` `.d` dependency generation (`-M`/`-MM`/`-MD`/`-MMD`/`-MF`/`-MT`/`-MQ`/`-MP`), `GPUCC_SOCKET` routing, `--emit-archive` `ranlib` indexing, and concurrent unwrapped `-fsyntax-only -std=gnu11` validation. |
| [`cc-wrapper.nix`](./cc-wrapper.nix) | Compiles `gpucc-cc.c` (`gpucc-cc-unwrapped`, satisfying Nixpkgs' `bin/${targetPrefix}gcc` contract and `hardeningUnsupportedFlags`) and wraps it via `wrapCCWith` against target `x86_64-unknown-linux-gnu` `bintools` and `glibc`. |
| [`stdenv.nix`](./stdenv.nix) | Builds `gpuccStdenv` via `stdenvAdapters.overrideCC` + `requiredSystemFeatures = [ "cuda" ]` (with `.withoutCudaFeature` and `.withCpuFallback` adapters). |
| [`test-pkg.nix`](./test-pkg.nix) | End-to-end verification derivations (`gpucc-test-pkg` with CPU fallback, and `gpucc-gpu-test-pkg` executing real CUDA kernels on the GPU inside the Nix sandbox via `gpuccStdenv`). |

---

## Quickstart

> [!NOTE]
> If testing from a dirty working tree without staging files in Git, pass `path:$PWD` (e.g., `nix build path:$PWD#gpucc`) so Nix evaluates untracked files without touching `.git/index`.

```bash
# Build the 100% libre FOSS next-gen unified C/C++/CUDA algebraic compiler, linker & Vulkan 1.4 engine
nix build .#gpucc-proto
./result/bin/gpucc-ng --vk-probe

# Build gpucc v1 + bundled freestanding headers + x86_64 target assembler wrapper
nix build .#gpucc

# Build the Nixpkgs wrapCCWith-wrapped GCC-compatible driver (gpucc-cc)
nix build .#gpucc-cc

# Build only the zero-CUDA resident daemon client
nix build .#gpucc-client

# Enter a development shell with nvcc, cudart, cccl, and target x86_64 binutils/gcc
nix develop
```

### Direct Compilation & Linking

```bash
# Compile a C99 translation unit on GPU to an EM_X86_64 ELF64 object
./result/bin/gpucc -c tests/c99_torture.c -o /tmp/c99_torture.o
readelf -h /tmp/c99_torture.o

# Compile via gpucc-cc with Ninja/CMake Makefile dependency generation (-MMD -MF)
./result/bin/gpucc-cc -MMD -MF /tmp/c99_torture.d -c tests/c99_torture.c -o /tmp/c99_torture.o
```

### Resident Daemon Routing via `GPUCC_SOCKET`

`gpucc-cc` automatically probes `GPUCC_SOCKET` (or `GPUCC_DAEMON_SOCK`) using a fast `AF_UNIX` `connect()` check. When reachable, compilation routes through `gpucc-client` (`<0.5 ms` IPC, hot VRAM VFS + Multi-PCH cache) and falls back seamlessly to cold-start `gpucc` when unset or unreachable:

```bash
# Start resident daemon on a dedicated socket
./result/bin/gpucc --daemon --daemon-sock /tmp/gpucc.sock &

# All gpucc-cc invocations automatically route over /tmp/gpucc.sock
GPUCC_SOCKET=/tmp/gpucc.sock ./result/bin/gpucc-cc -c tests/c99_torture.c -o /tmp/c99_torture.o

# Stop the resident daemon
./result/bin/gpucc --daemon-stop --daemon-sock /tmp/gpucc.sock
```

---

## Using `gpuccStdenv` for Nix Derivations

`overlays.default` injects `gpucc`, `gpucc-client`, `gpucc-cc`, and `gpuccStdenv` (`gpucc-stdenv`) into `pkgs`. On `x86_64-linux`, `gpuccStdenv` overrides `pkgs.stdenv`; on `aarch64-linux`, `gpuccStdenv` overrides `pkgs.pkgsCross.gnu64.stdenv` because `gpucc` v1 always emits `EM_X86_64` object code:

```nix
{ pkgs }:

pkgs.gpuccStdenv.mkDerivation {
  pname = "c99-demo";
  version = "0.1.0";
  src = ./.;

  buildPhase = ''
    $CC -MMD -MF demo.d -c demo.c -o demo.o
    $CC demo.o -lm -o demo
  '';

  installPhase = ''
    install -Dm755 demo $out/bin/demo
  '';
}
```

You can also apply `overrideCC` manually to any compatible `x86_64-linux` `stdenv`:

```nix
let
  myStdenv = pkgs.stdenvAdapters.overrideCC pkgs.stdenv pkgs.gpucc-cc;
in
myStdenv.mkDerivation { ... }
```

### Variants Exposed on `gpuccStdenv.passthru`

- **`pkgs.gpuccStdenv`** (default): Attaches `requiredSystemFeatures = [ "cuda" ]` so Nix schedules derivations onto GPU-enabled builders.
- **`pkgs.gpuccStdenv.withoutCudaFeature`**: Drops the `"cuda"` system-feature requirement (useful when mounting a `GPUCC_SOCKET` Unix domain socket into the sandbox instead of raw `/dev/nvidia*` character devices).
- **`pkgs.gpuccStdenv.withCpuFallback`**: Sets `GPUCC_CPU_FALLBACK=1` so builds on GPU-less CI machines fall back cleanly to target `x86_64-unknown-linux-gnu-gcc` when `/dev/nvidia*` and `GPUCC_SOCKET` are absent.

---

## Nix Sandbox GPU Configuration (`extra-sandbox-paths`)

By default, Nix's Linux build sandbox (`sandbox = true`) hides host `/dev/nvidia*` character devices and NVIDIA user-mode driver libraries (`libcuda.so.1`, `libnvidia-ptxjitcompiler.so.1`), causing `cudaFree(0)` / `cuInit(0)` to fail with `cudaErrorNoDevice` or `cudaErrorInsufficientDriver`.

### Mode 1: Direct In-Sandbox GPU Execution

Add the NVIDIA device nodes and host driver library paths to `/etc/nix/nix.conf` (or `/etc/nix/nix.custom.conf`) and restart `nix-daemon`:

```ini
# Declare CUDA capability for derivations with requiredSystemFeatures = [ "cuda" ]
extra-system-features = cuda

# On NixOS:
extra-sandbox-paths = /dev/nvidiactl /dev/nvidia0 /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia-modeset /run/opengl-driver

# On Ubuntu / Debian / DGX OS (aarch64-linux example; substitute x86_64-linux-gnu on x86_64):
extra-sandbox-paths = /dev/nvidiactl /dev/nvidia0 /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia-modeset /dev/nvidia-caps /usr/lib/aarch64-linux-gnu
```

If your user is in `trusted-users` / `extra-trusted-users` (and `extra-system-features = cuda` is set), you can also pass `extra-sandbox-paths` per invocation without editing `nix.conf` and verify in-sandbox GPU compilation end-to-end with `#gpucc-gpu-test-pkg`:

```bash
nix build --option extra-sandbox-paths \
  "/dev/nvidiactl /dev/nvidia0 /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia-modeset /dev/nvidia-caps /usr/lib/aarch64-linux-gnu" \
  .#gpucc-gpu-test-pkg
```

> [!IMPORTANT]
> On non-NixOS distributions, bind-mount individual `libcuda.so*` / `libnvidia-*.so*` files (or let `$out/bin/gpucc` symlink them into an isolated runtime directory) rather than adding `/lib/aarch64-linux-gnu` directly to `LD_LIBRARY_PATH`, which would collide with Nix's `glibc`.

### Mode 2: Resident Host Daemon Socket Passthrough (Fastest)

To eliminate the ~150–400 ms CUDA context & PTX-JIT cold start on every derivation:

1. Run `gpucc --daemon --daemon-sock /run/gpucc/daemon.sock` as a host systemd service outside the sandbox.
2. Expose only the socket in `nix.conf`:
   ```ini
   extra-sandbox-paths = /run/gpucc/daemon.sock
   ```
3. Build derivations with `pkgs.gpuccStdenv.withoutCudaFeature` and `env.GPUCC_SOCKET = "/run/gpucc/daemon.sock";`.

---

## Portability & CUDA 13 / Blackwell Engineering Notes

1. **Environment Overrides (`src/host_asm_emit.hpp`, `src/main.cu`)**:
   - `GPUCC_AS`: Overrides the hardcoded `/usr/bin/as` fallback assembler for exotic inline assembly (wired to `x86_64-unknown-linux-gnu-as` on `aarch64-linux` and Nix `binutils` `as` on `x86_64-linux`, with automatic `/dev/shm` -> `$TMPDIR` tmpfs fallback).
   - `GPUCC_CC`: Overrides `"cc"` during automatic linking.
   - `GPUCC_INCLUDE_DIR`: Supports both a single directory and a `:`-delimited search path (`$out/include:${targetGlibc.dev}/include:${targetLinuxHeaders}/include`) while honoring `-nostdinc` for freestanding/kernel builds.
   - `parse_cli_opts` in `src/main.cu` also expands GNU libiberty `@response` files recursively and consumes 2-token GCC options (`-idirafter`, `-iquote`, `-B`, `-U`, `--param`, `-isysroot`, `-Xlinker`).
2. **CUDA 13.4 & Blackwell GB10 (`sm_121`) Multi-SASS Build Tuning (`Issue #10`)**:
   - Upstream `gpucc` Issue `#10` documents two CUDA 13 pitfalls on Blackwell: `cicc -O3` hanging on `src/arch_d.cu` when targeting `compute_120+`, and offline `ptxas` consuming >14 GB RAM on `src/frontend.cu` or >3 minutes optimizing `arch_d.ptx` into SASS. Conversely, PTX-only builds (`-arch=compute_89`) incur a ~100 s runtime PTX-JIT stall whenever `HOME=/homeless-shelter` prevents `~/.nv/ComputeCache` writes.
   - `nix/gpucc.nix` pre-bakes native SASS for **Ada (`sm_89`), Hopper (`sm_90`), Blackwell RTX 50 (`sm_120`), and DGX Spark GB10 (`sm_121`)** plus `compute_90` PTX using `nvcc --threads` with `-Xcicc -O1 --ptxas-options=-O0` on `arch_d.cu`, AND exports a `0700` writable `CUDA_CACHE_PATH` fallback whenever `HOME` is `/homeless-shelter` or unwritable. Cold runs on GB10 execute immediately (~100 ms) with zero PTX-JIT delay even under `HOME=/homeless-shelter`.
3. **Eliminating Bash `cc-wrapper.sh` Spawn Overhead (`tool-wrapper` & `nvidia-tool-wrappers`)**:
   - While `gpucc-cc` itself is a compiled C11 binary (`<0.2 ms` startup), wrapping it with Nixpkgs' standard Bash `cc-wrapper.sh` (`wrapCCWith`) still incurs ~2–6 ms of Bash startup and `expand-response-params` subshell overhead per compiler invocation. Across a 1,800-TU build invoked file-by-file by Make/Ninja, Bash `cc-wrapper.sh` alone adds **5–13 seconds** of CPU fork/exec overhead—dwarfing `gpucc`'s `0.21–0.56 s` total GPU compile time!
   - Replacing Bash `cc-wrapper.sh` with [`tool-wrapper`](/home/connorbaker/Packages/tool-wrapper) (a Verus- and Kani-verified static musl Rust shim performing zero-copy GNU `@response` walking and anonymous `/proc/self/fd/N` `memfd` staging) and wrapping `nvcc`/`ptxas`/`cicc`/`nvlink` with [`nvidia-tool-wrappers`](/home/connorbaker/Packages/nvidia-tool-wrappers) (`installNvidiaToolWrapper "$out/bin/nvcc" "--nvcc-backend-bin=$hostCompiler/bin"` + `BUILD_PATH_PREFIX_MAP` cubin/PTX store-hash scrubbing) eliminates Bash wrapper overhead while guaranteeing bit-reproducible CUDA artifacts.

---

## Empirical Audit: `gpucc` v1 Gaps for Full Nixpkgs `stdenv` & PyTorch

Replacing `gccStdenv` / `clangStdenv` across general Nixpkgs packages—and specifically building **PyTorch** (`libtorch`, ATen, c10, TorchInductor, extensions)—exposes concrete architectural gaps in `gpucc` v1:

| Requirement | `gpucc` v1 Status | Mitigation in `nix/` & Next-Gen Path |
|---|---|---|
| **Non-zero exit on invalid C (`Issue #7`)** | Raw `gpucc` v1 silently recovers from missing `#include`s, undeclared identifiers, and syntax errors, exiting `0` (which breaks every Autoconf `AC_CHECK_*` and CMake `check_c_source_compiles` probe). | **Mitigated in `gpucc-cc`**: runs `target_cc -fsyntax-only` (combined with `.d` depfile emission) and verifies non-empty ELF output, returning accurate non-zero exit codes. Needs native GPU error counters + source-span diagnostics. |
| **Dependency `.d` files (`-MD`/`-MMD`)** | `src/main.cu` ignores `-MD`/`-MMD` and skips `-MF`/`-MT`/`-MQ` arguments without writing `.d` files, breaking Ninja (`deps = gcc`) and Cargo `cc-rs`. | **Mitigated in `gpucc-cc`**: emits exact Makefile `.d` rules matching `gpucc`'s header search order. Next-gen GPU preprocessor can serialize its VFS include DAG directly to `.d` in `<0.5 ms`. |
| **Unused `extern` `SHN_UNDEF` & `.a` `ranlib` index (`Issues #11, #12`, `PR #19`)** | Upstream `gpucc` v1 emitted `SHN_UNDEF` symbol table entries for unreferenced `extern` prototypes in headers (`U tempnam`, `U gets`, `U __compiletime_assert_999`) and omitted the `/` symbol index in `--emit-archive`. | **Fixed natively in `src/` & `gpucc-cc`**: `prune_elf64_unreferenced_undef_inplace` (`src/compiler_api.hpp`, `src/host_elf_merge.hpp`, `src/main.cu`) strips unreferenced global/weak `SHN_UNDEF` entries in-place before `.o`/`.a` output, and `gpucc-cc` runs target `ranlib` after `--emit-archive`. |
| **Missing GCC Predefined Macros under `-D__GNUC__`** | Defining `-D__GNUC__=13` against `glibc` `<stdio.h>` triggers `<sys/cdefs.h>` `__REDIRECT`, which references `__USER_LABEL_PREFIX__` (un-predefined in `src/host_vfs.hpp`), producing mangled `U __USER_LABEL_PREFIX____isoc99_fscanf` symbols. | **Mitigated in `gpucc-cc`**: automatically injects `-D__USER_LABEL_PREFIX__=` when `-D__GNUC__` is active. Next-gen frontend should populate full GCC target predefs. |
| **C++17 / C++20 Frontend** | **Unsupported** (C99 / GNU-C subset only). PyTorch (`c10`, `ATen`, `torch/csrc`, `pybind11`, `CUTLASS`) is >95% template-heavy C++17/20. | `gpucc-cc` rejects C++ TUs cleanly (with opt-in `GPUCC_CXX_FALLBACK=1` hybrid delegation). Requires lowering `ClangIR` / MLIR or pre-instantiated IR onto the GPU backend rather than re-implementing C++20 templates in raw CUDA. |
| **Multi-Target Codegen (`aarch64`, RISC-V)** | **Unsupported**: hardcodes `EM_X86_64` SysV ABI lowering and `__x86_64__` predefs. On `aarch64-linux` (DGX Spark), `gpucc` cross-compiles to `x86_64`. | Packaged via `pkgsCross.gnu64` on `aarch64-linux`. Next-gen IR (`gpucc-ir`) decouples target-independent SSA IR from `x86_64` and `aarch64` machine encoders. |
| **PIC / TLS / Shared Library Relocations (`-fPIC`, `__thread`)** | Partial: designed primarily for non-PIC executables and `-mcmodel=kernel`. Lacks full TLS relocation models (`TLSGD`/`TLSLD`/`GOTTPOFF`) and full GOT/PLT PIC lowering required by complex `.so` DSOs (`libtorch_cpu.so`, Python wheels). | Requires full PIC & ELF TLS relocation lowering + GPU-accelerated linker (`gpucc-ld`). |
| **SIMD Intrinsics & `-O2`/`-O3` Codegen** | No `<immintrin.h>` / `<arm_neon.h>` intrinsic headers or auto-vectorization; runtime throughput trails `gcc -O2` by `2.5x–7.2x` on compute loops. | Critical for PyTorch CPU kernels (`oneDNN`, `XNNPACK`, `OpenBLAS`), `zstd`, and `FFmpeg` DSP kernels. |
| **DWARF Debug Info (`-g`) & Upstream CMake Refactor** | No `.debug_*` DWARF emission (`strip`/`gdb`/profilers lack line tables). Note: upstream `kklemon/gpucc` pushed a `refactor` branch (`1dbf6c4e6a`, Dec 31, 2026) migrating from `Makefile` to CMake and splitting `.cu`/`.cpp` host translation units. | `nix/gpucc.nix` scopes `src` via `lib.fileset` and can switch cleanly to `cmake` once upstream `refactor` merges. |
