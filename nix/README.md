# Nix Packaging: flake outputs, compiler wrappers, and `stdenv`s

This directory packages two generations of the compiler as one flake for `x86_64-linux` and
`aarch64-linux`:

- **`gpucc` v1** ([`../src`](../src)): the CUDA-resident C99 compiler, its GCC-compatible driver
  `gpucc-cc`, and `gpuccStdenv`. v1 always emits `EM_X86_64` objects, so on `aarch64-linux` it is
  wired to an x86-64 cross toolchain.
- **Next-gen** ([`../proto`](../proto)): the Rust workspace, a `wrapCCWith` wrapper around
  `gpucc-clang-bridge` (`gpucc-ng-cc`), `gpuccNgStdenv`, and a graduation test suite.

Status of the next-gen outputs at `5e8a91b` (checked 2026-12-31 on `aarch64-linux`):
`nix build .#gpucc-proto` **fails in its check phase**. Every other next-gen output depends on it,
so they fail too, and so does `nix flake check`. See [Running the checks](#running-the-checks).
What the code can and cannot do is in
[`docs/roadmap_and_status.md`](../docs/roadmap_and_status.md).

The v1 sections of this file (from "v1 quickstart" down) were not re-verified in this refresh.
Timings and sizes quoted there were not re-measured.

## Directory layout

| File | Purpose |
|---|---|
| [`../flake.nix`](../flake.nix) | Flake entry point: `packages`, `checks`, `overlays.default`, `devShells.default`. |
| [`gpucc-proto.nix`](./gpucc-proto.nix) | Next-gen. `buildRustPackage` over `proto/` (all seven crates, no vendored crates needed). Runs `cargo test` in the sandbox and wraps `gpucc-ng` and `gpucc-vk` so they find a Vulkan loader and drivers. Takes `doCheck ? true`. |
| [`gpucc-ng-cc.nix`](./gpucc-ng-cc.nix) | Next-gen. Launcher scripts plus `wrapCCWith`, so that `cc`, `gcc`, `clang`, `c++`, `g++`, and `clang++` all run `gpucc-clang-bridge`. |
| [`gpucc-ng-stdenv.nix`](./gpucc-ng-stdenv.nix) | Next-gen. `stdenvAdapters.overrideCC pkgs.stdenv gpucc-ng-cc`. |
| [`graduation-suite.nix`](./graduation-suite.nix) | Next-gen. Four small test derivations built with `gpuccNgStdenv`, joined with `symlinkJoin`. |
| [`gpucc.nix`](./gpucc.nix) | v1. Builds `gpucc` and `gpucc-client` with `cudaPackages_13_4`. |
| [`gpucc-client.nix`](./gpucc-client.nix) | v1. The daemon client alone, without CUDA. |
| [`gpucc-cc.c`](./gpucc-cc.c) | v1. GCC/Clang-compatible driver in C11. |
| [`cc-wrapper.nix`](./cc-wrapper.nix) | v1. Compiles `gpucc-cc.c` and wraps it with `wrapCCWith`. |
| [`stdenv.nix`](./stdenv.nix) | v1. `gpuccStdenv` with `requiredSystemFeatures = [ "cuda" ]` and the `.withoutCudaFeature` / `.withCpuFallback` variants. |
| [`test-pkg.nix`](./test-pkg.nix) | v1. `gpucc-test-pkg` (CPU fallback) and `gpucc-gpu-test-pkg` (needs a GPU in the sandbox). |

## Flake outputs

All outputs exist for both systems (`nix flake show`).

### `packages`

| Output | Generation | What it is |
|---|---|---|
| `default` | v1 | Alias of `gpucc`. |
| `gpucc` | v1 | The CUDA compiler and bundled freestanding headers. |
| `gpucc-client` | v1 | Daemon client. |
| `gpucc-cc` | v1 | Wrapped GCC-compatible driver. |
| `gpucc-cc-unwrapped` | v1 | The driver before `wrapCCWith`. |
| `gpucc-stdenv` | v1 | `gpuccStdenv`. |
| `gpucc-test-pkg` | v1 | End-to-end test package using the CPU fallback. |
| `gpucc-gpu-test-pkg` | v1 | The same, executing on a GPU inside the sandbox. |
| `gpucc-proto` | next-gen | All `proto/` binaries: `gpucc-ng`, `gpucc-ir`, `gpucc-ld`, `gpucc-vk`, `gpucc-clang-bridge`. The check phase runs the workspace tests. |
| `gpucc-ng`, `gpucc-ir`, `gpucc-ld`, `gpucc-vk`, `gpucc-clang-bridge` | next-gen | One symlink each into `gpucc-proto`, with `meta.mainProgram` set. |
| `gpucc-ng-cc` | next-gen | `cc-wrapper` around `gpucc-clang-bridge`. |
| `gpucc-ng-stdenv` | next-gen | `gpuccNgStdenv`. |
| `gpucc-graduation-suite` | next-gen | The four graduation derivations. |

### `checks`

`gpucc-proto`, `gpucc-test-pkg`, `gpucc-graduation-suite`.

### `overlays.default`

Adds every package above to `pkgs`, plus the attribute names `gpuccStdenv` (same as
`gpucc-stdenv`) and `gpuccNgStdenv` (same as `gpucc-ng-stdenv`).

### `devShells.default`

CUDA 13.4 `cuda_nvcc` (`nvcc`, `ptxas`), `cuda_cudart`, CCCL, and `cuobjdump`; the v1 target
compiler and binutils; `rustc`, `cargo`, `rustfmt`, `clippy`; Vulkan loader, headers, tools, and
validation layers; `spirv-tools`; Mesa; `qemu-user`; unwrapped `mold` and `wild`; Clang and `lld`.
The shell hook exports `GPUCC_AS` and `GPUCC_CC` (v1) and `VK_LAYER_PATH`.

## Next-gen packaging details

### `gpucc-proto`

- Source is `proto/` minus `proto/target`. `Cargo.lock` has no external crates, so nothing is fetched.
- The check phase sets `GPUCC_PURE_SANDBOX=1`, points `GPUCC_CLANG_BIN` at the unwrapped
  `clang++` (with `GPUCC_CLANG_SYSTEM_ARGS` and `GPUCC_CLANG_CXX_SYSTEM_ARGS` taken from the Clang
  wrapper's `nix-support` files), and selects Mesa lavapipe with `VK_ICD_FILENAMES`. It also sets
  `LD_LIBRARY_PATH` for the Vulkan loader and `VK_LAYER_PATH` for the validation layers. No NVIDIA
  tool or device is used.
- `gpucc-ng` and `gpucc-vk` are installed as shell wrappers; the real binaries are
  `bin/.gpucc-ng-unwrapped` and `bin/.gpucc-vk-unwrapped`. The wrapper registers lavapipe next to
  any system driver. On non-NixOS hosts with an NVIDIA driver it stages symlinks to the driver
  libraries in a private `0700` directory (under `$XDG_RUNTIME_DIR`, else `~/.cache`, else a
  temporary directory) and writes a matching driver manifest. It does nothing if
  `VK_ICD_FILENAMES` or `VK_DRIVER_FILES` is already set.

### `gpucc-ng-cc` and `gpuccNgStdenv`

- Every compiler entry point is a launcher that sets `GPUCC_CLANG_BIN`, `GPUCC_CLANG_SYSTEM_ARGS`,
  `GPUCC_CLANG_CXX_SYSTEM_ARGS`, `GPUCC_TARGET_CC`, `GPUCC_TARGET_CXX`, and `GPUCC_TARGET_LD`
  (each can be overridden from the environment) and then runs `gpucc-clang-bridge` under the
  invoked name.
- Parsing is done by Clang. Code generation is done by `gpucc-ir`. **Linking is done by the
  regular `stdenv` compiler driver and binutils `ld`**, not by `gpucc-ld`. `cpp` is the regular
  `stdenv` preprocessor.
- `hardeningUnsupportedFlags` disables `pic`, `fortify`, `stackprotector`, and the other hardening
  flags the bridge cannot honor. The bridge emits non-PIC objects only.
- `enableCudaTools = true` together with `cudaPackages` exports `PTXAS`, so `.cu` builds embed real
  cubins. The flake leaves it off; device code is then embedded as PTX text only.

```nix
{ pkgs }:
pkgs.gpuccNgStdenv.mkDerivation {
  pname = "demo";
  version = "0.1.0";
  src = ./.;
  buildPhase = "$CC -std=gnu11 -c demo.c -o demo.o && $CC demo.o -o demo";
  installPhase = "install -Dm755 demo $out/bin/demo";
}
```

Expect this to work only for sources inside the bridge's subset: no `double`, no mutable globals,
no function pointers, and several C++ features that compile but misbehave. The list is in
[`docs/roadmap_and_status.md` §3.4](../docs/roadmap_and_status.md#34-gpucc-clang-bridge).

### `gpucc-graduation-suite`

Four derivations, each with a check phase that runs what it built. All sources are written inline
in [`graduation-suite.nix`](./graduation-suite.nix). The suite does **not** build `ucx`, `ucc`,
`cutlass`, `nccl`, or `torch`.

| Attribute (`passthru`) | What it does |
|---|---|
| `cmakeProbes` | Replays by hand the probes CMake makes (`--version`, `-v`, `-dumpmachine`, `-dumpversion`, a `try_compile`-style C and C++ program, an `@response` file, `-MMD -MF -MQ`). CMake itself is not run. |
| `c11MultiTu` | Three C11 translation units and a header, compiled separately with depfiles, linked, and run. |
| `cuteCpp20Gemm` | A CuTe-style template header in three C++ translation units, built as C++17 and C++20; checks that cross-TU template deduplication happened and runs the result. |
| `cudaSingleSourceFatbin` | One templated `.cu` file: emits PTX, builds a host executable, checks for `.nv_fatbin` and `.nvFatBinSegment`, and runs the host side. No kernel is launched. |

## Running the checks

```bash
nix flake show                       # list outputs
nix build -L .#gpucc-proto           # build proto/ and run its tests in the sandbox
nix build -L .#gpucc-graduation-suite
nix flake check -L                   # all three checks for the current system
```

From a tree with uncommitted changes, untracked files are invisible to `.#…`; use
`path:$PWD#gpucc-proto` or `git add` them first.

### What happens at `5e8a91b`

`nix build .#gpucc-proto` fails: 176 tests pass, 8 fail, 2 are ignored. Cargo stops at the first
failing test binary, so the default log shows only one of them. To see all eight:

```bash
nix build -L --no-link --impure --expr '
  let f = builtins.getFlake "git+file://${toString ./.}";
  in f.packages.${builtins.currentSystem}.gpucc-proto.overrideAttrs
       (_: { cargoTestFlags = [ "--no-fail-fast" ]; })'
```

The failures are one `gpucc-ir` differential test whose output differs from the sandbox `gcc`
reference, and seven `gpucc-ld` live-execution tests that assume `/lib/ld-linux-aarch64.so.1` and
FHS library directories. Details are in
[`docs/roadmap_and_status.md` §6](../docs/roadmap_and_status.md#6-verification-process-and-results-at-this-commit).

To exercise the wrapper, the `stdenv`, and the graduation suite despite that, build them against
a `gpucc-proto` with its tests turned off. This passed on `aarch64-linux`:

```bash
nix build -L --no-link --print-out-paths --impure --expr '
  let
    f     = builtins.getFlake "git+file://${toString ./.}";
    pkgs  = import f.inputs.nixpkgs { system = builtins.currentSystem; };
    proto = pkgs.callPackage (f + "/nix/gpucc-proto.nix") { doCheck = false; };
    cc    = pkgs.callPackage (f + "/nix/gpucc-ng-cc.nix") { gpucc-proto = proto; };
    std   = pkgs.callPackage (f + "/nix/gpucc-ng-stdenv.nix") { gpucc-proto = proto; gpucc-ng-cc = cc; };
  in pkgs.callPackage (f + "/nix/graduation-suite.nix") { gpucc-ng-stdenv = std; }'
```

Not run in this refresh: `nix flake check` as a whole, `gpucc-test-pkg`, the other v1 packages,
and anything on `x86_64-linux`.

### Probing Vulkan from the Nix build

With `$proto` set to the output path of a `gpucc-proto` build (at this commit, one built with
`doCheck = false`):

```bash
$proto/bin/gpucc-vk probe      # or: $proto/bin/gpucc-ng --vk-probe
```

On the GB10 host (Ubuntu) this listed `NVIDIA GB10` and `llvmpipe`, both Vulkan 1.4.

---

## v1 quickstart

> [!NOTE]
> If testing from a dirty working tree without staging files in Git, pass `path:$PWD` (e.g., `nix build path:$PWD#gpucc`) so Nix evaluates untracked files without touching `.git/index`.

```bash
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

## Using the v1 `gpuccStdenv` for Nix Derivations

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
   - Replacing Bash `cc-wrapper.sh` with `tool-wrapper` (a Verus- and Kani-verified static musl Rust shim performing zero-copy GNU `@response` walking and anonymous `/proc/self/fd/N` `memfd` staging) and wrapping `nvcc`/`ptxas`/`cicc`/`nvlink` with `nvidia-tool-wrappers` (`installNvidiaToolWrapper "$out/bin/nvcc" "--nvcc-backend-bin=$hostCompiler/bin"` + `BUILD_PATH_PREFIX_MAP` cubin/PTX store-hash scrubbing) eliminates Bash wrapper overhead while guaranteeing bit-reproducible CUDA artifacts.

---

## Empirical Audit: `gpucc` v1 Gaps for Full Nixpkgs `stdenv` & PyTorch

The middle column describes v1 and was not re-verified. The "Next-gen" remarks in the last column were checked against `proto/` at `5e8a91b`.

Replacing `gccStdenv` / `clangStdenv` across general Nixpkgs packages—and specifically building **PyTorch** (`libtorch`, ATen, c10, TorchInductor, extensions)—exposes concrete architectural gaps in `gpucc` v1:

| Requirement | `gpucc` v1 Status | Mitigation in `nix/` & Next-Gen Path |
|---|---|---|
| **Non-zero exit on invalid C (`Issue #7`)** | Raw `gpucc` v1 silently recovers from missing `#include`s, undeclared identifiers, and syntax errors, exiting `0` (which breaks every Autoconf `AC_CHECK_*` and CMake `check_c_source_compiles` probe). | **Mitigated in `gpucc-cc`**: runs `target_cc -fsyntax-only` (combined with `.d` depfile emission) and verifies non-empty ELF output, returning accurate non-zero exit codes. Needs native GPU error counters + source-span diagnostics. |
| **Dependency `.d` files (`-MD`/`-MMD`)** | `src/main.cu` ignores `-MD`/`-MMD` and skips `-MF`/`-MT`/`-MQ` arguments without writing `.d` files, breaking Ninja (`deps = gcc`) and Cargo `cc-rs`. | **Mitigated in `gpucc-cc`**: emits exact Makefile `.d` rules matching `gpucc`'s header search order. Next-gen: `gpucc-clang-bridge` writes depfiles with real header lists; `gpucc-ng` depfiles list only the primary source. |
| **Unused `extern` `SHN_UNDEF` & `.a` `ranlib` index (`Issues #11, #12`, `PR #19`)** | Upstream `gpucc` v1 emitted `SHN_UNDEF` symbol table entries for unreferenced `extern` prototypes in headers (`U tempnam`, `U gets`, `U __compiletime_assert_999`) and omitted the `/` symbol index in `--emit-archive`. | **Fixed natively in `src/` & `gpucc-cc`**: `prune_elf64_unreferenced_undef_inplace` (`src/compiler_api.hpp`, `src/host_elf_merge.hpp`, `src/main.cu`) strips unreferenced global/weak `SHN_UNDEF` entries in-place before `.o`/`.a` output, and `gpucc-cc` runs target `ranlib` after `--emit-archive`. |
| **Missing GCC Predefined Macros under `-D__GNUC__`** | Defining `-D__GNUC__=13` against `glibc` `<stdio.h>` triggers `<sys/cdefs.h>` `__REDIRECT`, which references `__USER_LABEL_PREFIX__` (un-predefined in `src/host_vfs.hpp`), producing mangled `U __USER_LABEL_PREFIX____isoc99_fscanf` symbols. | **Mitigated in `gpucc-cc`**: automatically injects `-D__USER_LABEL_PREFIX__=` when `-D__GNUC__` is active. Next-gen frontend should populate full GCC target predefs. |
| **C++17 / C++20 Frontend** | **Unsupported** (C99 / GNU-C subset only). PyTorch (`c10`, `ATen`, `torch/csrc`, `pybind11`, `CUTLASS`) is >95% template-heavy C++17/20. | `gpucc-cc` rejects C++ TUs cleanly (with opt-in `GPUCC_CXX_FALLBACK=1` hybrid delegation). Next-gen: `gpucc-clang-bridge` lowers a C++17/20 subset from Clang's AST; a clean-room C++17 front end is on an unmerged branch. |
| **Multi-Target Codegen (`aarch64`, RISC-V)** | **Unsupported**: hardcodes `EM_X86_64` SysV ABI lowering and `__x86_64__` predefs. On `aarch64-linux` (DGX Spark), `gpucc` cross-compiles to `x86_64`. | Packaged via `pkgsCross.gnu64` on `aarch64-linux`. Next-gen: `gpucc-ir` has AArch64, x86-64, and PTX back ends behind one MIR. RISC-V is out of scope. |
| **PIC / TLS / Shared Library Relocations (`-fPIC`, `__thread`)** | Partial: designed primarily for non-PIC executables and `-mcmodel=kernel`. Lacks full TLS relocation models (`TLSGD`/`TLSLD`/`GOTTPOFF`) and full GOT/PLT PIC lowering required by complex `.so` DSOs (`libtorch_cpu.so`, Python wheels). | Next-gen: `gpucc-ir` emits `-fPIC` objects and `gpucc-ld` (a CPU linker) links shared libraries with TLS local-exec and initial-exec. `TLSGD`/`TLSLD`/`TLSDESC` are not implemented, and the Clang bridge emits non-PIC code only. |
| **SIMD Intrinsics & `-O2`/`-O3` Codegen** | No `<immintrin.h>` / `<arm_neon.h>` intrinsic headers or auto-vectorization; runtime throughput trails `gcc -O2` by `2.5x–7.2x` on compute loops. | Critical for PyTorch CPU kernels (`oneDNN`, `XNNPACK`, `OpenBLAS`), `zstd`, and `FFmpeg` DSP kernels. Not started in next-gen either. |
| **DWARF Debug Info (`-g`) & Upstream CMake Refactor** | No `.debug_*` DWARF emission (`strip`/`gdb`/profilers lack line tables). Note: upstream `kklemon/gpucc` pushed a `refactor` branch (`1dbf6c4e6a`, Dec 31, 2026) migrating from `Makefile` to CMake and splitting `.cu`/`.cpp` host translation units. | `nix/gpucc.nix` scopes `src` via `lib.fileset` and can switch cleanly to `cmake` once upstream `refactor` merges. Next-gen has no DWARF output either. |
