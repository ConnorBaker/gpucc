# `proto/`: next-gen `gpucc` workspace (developer guide)

A Cargo workspace of seven Rust 2024 crates with no external crate dependencies
([`Cargo.lock`](./Cargo.lock) lists only the workspace members). For what works and what does not,
read [`docs/roadmap_and_status.md`](../docs/roadmap_and_status.md) first. For the Nix packaging, see
[`nix/README.md`](../nix/README.md).

## Layout

| Crate | Kind | What it is |
|---|---|---|
| [`gpucc-driver`](./gpucc-driver) | library | Command-line parsing (Clang, GCC, and `nvcc` spellings), `-std=` matrix, `@response` files, `.d` depfile writer, `.nv_fatbin` packager, content-hashed VFS, Unix-socket coalescing server and client. |
| [`gpucc-preproc`](./gpucc-preproc) | library | C/C++/CUDA preprocessor: conditionals, `#if` evaluator, macro expander, include resolver, predefined macros. Not used by any other crate yet. |
| [`gpucc-ir`](./gpucc-ir) | library + `gpucc-ir` | Native front end for a C subset with templates and CUDA execution spaces; MIR; AArch64, x86-64, and PTX back ends; ELF64 object writer. |
| [`gpucc-clang-bridge`](./gpucc-clang-bridge) | library + `gpucc-clang-bridge` | Runs Clang for parsing (`-ast-dump=json`), lowers the AST to `gpucc-ir` MIR, and acts as a `cc`/`c++` driver. This is the compiler behind the Nix `gpuccNgStdenv`. |
| [`gpucc-ld`](./gpucc-ld) | library + `gpucc-ld` | ELF64 linker for AArch64 and x86-64: static, dynamic, PIE, and shared outputs. |
| [`gpucc-vk`](./gpucc-vk) | library + `gpucc-vk` | Vulkan 1.4 bindings loaded with `dlopen`, a SPIR-V 1.6 emitter for monoid scan kernels, a compute engine, and a multi-TU wave batcher with CPU fallback. |
| [`gpucc-ng`](./gpucc-ng) | library + `gpucc-ng` | Driver that glues the native front end, fatbin packager, and linker together. |

Each crate keeps its integration tests in `tests/*.rs`; red-team reproducers live in
`tests/redteam_*.rs`.

## Dependency graph

```text
gpucc-driver        (no dependencies)
gpucc-ir            (no dependencies)
gpucc-ld            (no dependencies)
gpucc-vk            (no dependencies)

gpucc-preproc       -> gpucc-driver
gpucc-clang-bridge  -> gpucc-ir, gpucc-driver        (tests also use gpucc-ld)
gpucc-ng            -> gpucc-driver, gpucc-ir, gpucc-ld, gpucc-vk
```

Things the graph makes visible:

- Nothing depends on `gpucc-preproc`. `gpucc-ng` and `gpucc-ir` do not preprocess their input.
- `gpucc-clang-bridge` does not depend on `gpucc-ld` at run time. It links by running the system
  `gcc`/`g++`.
- `gpucc-ir` and `gpucc-vk` each define their own `Monoid` trait. The Vulkan engine is not a
  `gpucc_ir::algebra::ComputeBackend`.

`unsafe` is forbidden in `gpucc-driver`, `gpucc-preproc`, `gpucc-clang-bridge`, and `gpucc-ng`. It
is confined to `mmap_io.rs` in `gpucc-ld`, and used for the Vulkan FFI in `gpucc-vk`.

## Build

The flake dev shell provides `cargo`, `rustc`, Clang, the Vulkan loader, validation layers,
`spirv-val`, Mesa lavapipe, `qemu-user`, and the CUDA 13.4 `ptxas` and `cuobjdump`:

```bash
nix develop            # from the repository root
cd proto
cargo build --workspace --release
```

Binaries land in `target/release/`: `gpucc-ng`, `gpucc-ir`, `gpucc-ld`, `gpucc-vk`,
`gpucc-clang-bridge`. `proto/target/` is in `.gitignore`. The Nix build excludes it from the source
as well.

Quick smoke runs (checked on `aarch64-linux`). `a.c` must be self-contained: the native front end
has no `#include` or `#define`. `gpucc-ng` and `gpucc-ld` produce static executables without a C
runtime, so `--freestanding` is needed to get a `_start` that calls `main`:

```bash
target/release/gpucc-vk probe                                 # list Vulkan 1.4 devices
target/release/gpucc-ng --freestanding a.c -o a.out           # compile and link in one step
target/release/gpucc-ng -c a.c -o a.o && gcc a.o -o a.out     # or link the object with gcc

target/release/gpucc-ir compile a.c --target=aarch64 --freestanding -o a.o
target/release/gpucc-ld a.o -o a.out

target/release/gpucc-clang-bridge -c a.cpp -o a.o             # needs an unwrapped clang++, see below
```

## Test

```bash
cargo test --workspace --no-fail-fast
cargo test -p gpucc-ld                               # one crate
cargo test -p gpucc-ir --test c99_abi_and_pic        # one test file
cargo test -p gpucc-driver --test standards_and_nvcc_cmake -- --ignored   # two tests that need cmake
```

Use `--no-fail-fast`. Without it Cargo stops at the first failing test binary and hides the rest.

There are 186 tests. At `5e8a91b` no single environment passes all of them; the table in
[`docs/roadmap_and_status.md` §6](../docs/roadmap_and_status.md#6-verification-process-and-results-at-this-commit)
lists what fails where. The short version:

- The `gpucc-ld` live-execution tests hard-code `/lib/ld-linux-aarch64.so.1` and FHS library
  directories. They need a conventional (non-Nix) AArch64 `gcc` and glibc on `PATH`.
- `gpucc-ir`'s `redteam_trap1_...` test passes against Ubuntu `gcc` 13.3 and fails against nixpkgs
  `gcc` 16.2 as the reference compiler.
- The bridge's CUDA test needs an unwrapped Clang (see `GPUCC_CLANG_BIN` below).

### Tools the tests look for

Tests find tools on `PATH`. The first four rows are needed; the rest are optional.

| Tool | Used by | Notes |
|---|---|---|
| `gcc`, `readelf`, `ar`, `objdump` | `gpucc-ir`, `gpucc-ld`, `gpucc-driver`, `gpucc-ng`, bridge tests | Reference compiler for differential tests, and the C runtime for live tests. |
| `clang++` (unwrapped) | `gpucc-clang-bridge` tests | See `GPUCC_CLANG_BIN` below. |
| `spirv-val` | `gpucc-vk` | Validates the twelve emitted kernels. |
| Vulkan loader and at least one 1.4 device | `gpucc-vk`, `gpucc-ng` | Mesa lavapipe is enough. |
| `ptxas`, `cuobjdump` | bridge, `gpucc-driver`, `gpucc-ng` fatbin tests | Optional in `gpucc-driver` and `gpucc-ng` (the sandbox run passes without them). The bridge CUDA test tolerates their absence only when `GPUCC_PURE_SANDBOX` is set. |
| x86-64 cross `gcc` and `qemu-x86_64` | `gpucc-ir` x86-64 tests | Optional. Without them x86-64 objects are checked structurally and not executed. |
| `cmake` | two `#[ignore]`d `gpucc-driver` tests | Run only with `--ignored`. |

### Environment variables the tests read

| Variable | Read by | Effect |
|---|---|---|
| `GPUCC_PURE_SANDBOX` | `gpucc-vk` tests, bridge CUDA test | Any value. Vulkan tests stop requiring an NVIDIA device. The bridge test uses a placeholder cubin and skips `cuobjdump` if `ptxas`/`cuobjdump` are absent. Set by the Nix build. |
| `VK_ICD_FILENAMES`, `VK_DRIVER_FILES` | Vulkan loader; `gpucc-vk` tests | Standard loader variables that pick the driver manifests. If either is set, the tests accept whatever devices the loader returns. |
| `VK_LAYER_PATH` | Vulkan loader; `gpucc-vk` validation test | Where `VK_LAYER_KHRONOS_validation` lives. If it is unset and the layer does not load, the validation test skips. If it is set and the layer does not load, the test fails. The dev shell sets it. |
| `GPUCC_X86_64_CC`, `GPUCC_QEMU_X86_64` | `gpucc-ir` tests | Explicit x86-64 cross compiler and `qemu-x86_64` for executing x86-64 output. |
| `PATH` | all | Tool lookup, as above. |

Variables read by the binaries, which therefore also affect tests that run them:

| Variable | Read by | Effect |
|---|---|---|
| `VULKAN_LIB` | `gpucc-vk` | Path of the Vulkan loader to `dlopen`. Default: `libvulkan.so.1`, then the Debian multiarch paths. |
| `PTXAS` | `gpucc-ng`, `gpucc-clang-bridge` | Path to `ptxas`. Same as `--ptxas`. |
| `GPUCC_CLANG_BIN`, then `CLANGXX`, `CLANG` | `gpucc-clang-bridge` | The Clang to run. It must be an unwrapped Clang. |
| `GPUCC_CLANG_SYSTEM_ARGS`, `GPUCC_CLANG_CXX_SYSTEM_ARGS` | `gpucc-clang-bridge` | Extra include flags for C and for C++ (needed with an unwrapped Nix Clang). `NIX_CFLAGS_COMPILE`, `CPLUS_INCLUDE_PATH`, and `C_INCLUDE_PATH` are honored too. |
| `GPUCC_TARGET_CC`, `GPUCC_TARGET_CXX` | `gpucc-clang-bridge` | The system driver used for the link step. Default `gcc` / `g++`. |
| `GPUCC_TARGET_LD`, `LD` | `gpucc-clang-bridge` | The linker used for `ld -r` when `-c` merges a fatbin object. |

### Running without a GPU

Use lavapipe and tell the tests not to expect NVIDIA tools:

```bash
export GPUCC_PURE_SANDBOX=1
export VK_ICD_FILENAMES=/path/to/lvp_icd.<arch>.json    # from Mesa: share/vulkan/icd.d/
cargo test --workspace --no-fail-fast
```

This is what `nix build .#gpucc-proto` does. On a machine without `/dev/nvidia0` the Vulkan tests
already accept any device, so only the manifest path matters.

### Running with a GPU

When `/dev/nvidia0` exists and none of `GPUCC_PURE_SANDBOX`, `VK_ICD_FILENAMES`, `VK_DRIVER_FILES`
is set, six `gpucc-vk` tests require both an NVIDIA device and lavapipe, and fail if the loader does
not return the NVIDIA one.

- NixOS was not tested in this refresh. The Nix wrapper script expects the NVIDIA manifest at
  `/run/opengl-driver/share/vulkan/icd.d/nvidia_icd.json` there.
- On Ubuntu, inside `nix develop`, the loader did not find the NVIDIA driver on the GB10 host and
  returned only `llvmpipe`. The run recorded in the status document added the NVIDIA driver
  libraries and their
  X11/DRM dependencies to `LD_LIBRARY_PATH` and passed both manifests in `VK_ADD_DRIVER_FILES`
  (which leaves `VK_ICD_FILENAMES` unset, so the tests still insist on both devices):

  ```bash
  export LD_LIBRARY_PATH=<dir with libGLX_nvidia.so.0>:<vulkan-loader>/lib:<libx11, libxext, libdrm, libglvnd lib dirs>
  export VK_ADD_DRIVER_FILES=<nvidia_icd.json>:<mesa>/share/vulkan/icd.d/lvp_icd.<arch>.json
  cargo test --workspace --no-fail-fast
  ```

  Do not put the distribution's whole library directory on `LD_LIBRARY_PATH`; it would shadow the
  Nix glibc. The Nix-built `gpucc-vk` and `gpucc-ng` wrappers solve this by staging symlinks to the
  NVIDIA libraries in a private `0700` directory (see [`nix/gpucc-proto.nix`](../nix/gpucc-proto.nix)).

For the bridge's CUDA test in `nix develop`, point it at the unwrapped Clang. The wrapped
`clang++` adds hardening flags that Clang rejects for the `nvptx64` target:

```bash
wrapper=$(dirname "$(dirname "$(readlink -f "$(command -v clang++)")")")
export GPUCC_CLANG_BIN="$(cat "$wrapper/nix-support/orig-cc")/bin/clang++"
export GPUCC_CLANG_SYSTEM_ARGS="$(cat "$wrapper"/nix-support/cc-cflags "$wrapper"/nix-support/libc-cflags | tr '\n' ' ')"
export GPUCC_CLANG_CXX_SYSTEM_ARGS="$(tr '\n' ' ' < "$wrapper/nix-support/libcxx-cxxflags")"
cargo test -p gpucc-clang-bridge
```

## Conventions

- No external crates. A new dependency must be another workspace member.
- Rust edition 2024 in every crate.
- A bug found by review gets a reproducer in `tests/redteam_*.rs` that fails before the fix.
- Do not quote performance numbers in documentation unless they come from test output or a commit
  message; cite the commit.
- License fields currently differ between crates (`MIT` for `gpucc-driver`, `gpucc-ir`, `gpucc-ld`;
  `MIT OR Apache-2.0` for the rest). The repository ships the MIT text in [`LICENSE`](../LICENSE).
