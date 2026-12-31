# GPU-Based Compilation Research Log: Questions & Consulted References

Compiled: December 31, 2026

## Questions Explored

1. **Initial Architecture & Design Review of `kklemon/gpucc`**
   > "Can you take a look at the implementation and documentation of https://github.com/kklemon/gpucc? What’s novel about it? How is it implemented? Why is it implemented in that way?"

2. **Algebraic Compilation Limits & Hardware API Portability**
   > "Why can’t more of the problem be reasoned about algebraically? Furthermore, why CUDA? Shouldn’t this be implementable in a more generic fashion? For example, with Vulcan?"

3. **Modern Vulkan Standards, MLIR, Mojo & High-Level Languages**
   > "Why Vulcan 1.3? Aren’t there newer standards? And what about writing something in MLIR? Or, what about writing the implementation in Mojo? Shouldn’t we be able to use a high level language? Why limit ourselves to C or C++?"

4. **Deep-Dive Verification Across Futhark, Mojo, MLIR, Rust & Vulkan**
   > "I need you to dig deeper into Futhark, Mojo, MLIR, Rust, and Vulkan. It seems like there’s a lot you didn’t know or think about for these projects and that makes me doubt your reasoning."

5. **Questions & Bibliography Export**
   > "Can you write a markdown file with my questions in it and the resources/references you consulted?"

## Consulted Resources & References

### 1. `kklemon/gpucc` Primary Repository & Discussions

- **[kklemon/gpucc — Official GitHub Repository (`README.md`)](https://github.com/kklemon/gpucc)** — Kristian Klemon (December 2026). Primary overview of the end-to-end CUDA C99/GNU-C compiler, benchmark summary table on RTX 3090 vs. AMD EPYC 7H12, QEMU Linux 6.12.6 SMP boot output, limitations, and roadmap.
- **[kklemon/gpucc — Architecture Documentation (`docs/architecture.md`)](https://github.com/kklemon/gpucc/blob/master/docs/architecture.md)** — Kristian Klemon (December 27, 2026). Primary breakdown of `src/host_vfs.hpp`, `src/frontend.cu` (Multi-PCH `K <= 20`, 9-state DFA monoid lexer, `cub::DeviceRadixSort` brace indexer), Backend Architectures `A`, `B`, `C`, and `D` (`D0`–`D4`), and the full `src/` file tree.
- **[kklemon/gpucc — Build & Test Configuration (`Makefile`)](https://github.com/kklemon/gpucc/blob/master/Makefile)** — Kristian Klemon (December 28, 2026). Auto-detection of `sm_XX` GPU architecture via `nvidia-smi`, `-std=c++17` `nvcc` build flags, zero-CUDA `gpucc-client` compilation, and C99/kernel/inline-asm torture test targets.
- **[kklemon/gpucc — GitHub Issues Tracker](https://github.com/kklemon/gpucc/issues)** — Community bug reports and portability proposals (December 2026), including Issue `#3` (Vulkan across AMD/Intel/Apple), Issue `#7` (silent `0` exit on invalid code/missing headers), Issue `#9` (Intel Arc SYCL/Level Zero RFC), Issue `#10` (`cicc` hang compiling `arch_d.cu` on RTX 50 series / CUDA 13.1), Issue `#11` (unused `extern` declarations), and Issue `#18` (enum bitfield sign-extension).
- **[kklemon/gpucc — Issue #4: Unary Minus on Float (`-0.0` vs `+0.0`)](https://github.com/kklemon/gpucc/issues/4)** — RollingGolem (December 29, 2026). Differential fuzzing report comparing `gpucc` (`gen_unary` in `gpu_func_codegen.cuh`) against GCC across thousands of small C programs.
- **[Show HN: gpucc – An experimental fully GPU-based C compiler](https://news.ycombinator.com/item?id=51079151)** — Hacker News thread (December 29, 2026). Community debate covering `-O0` vs. `-O2` benchmark baselines, TinyCC (`tcc`) / `TCCBOOT` comparisons, AI-agent iteration latency, VectorWare mentions, and kernel macro fast-path shortcuts (`__const_hweight64`).
- **[Experience report: Building clang and lld with ftlc](https://discourse.llvm.org/t/experience-report-building-clang-and-lld-with-ftlc/93344)** — LLVM Discourse (MaskRay comment, December 30, 2026). Contextual discussion of ultra-fast experimental C compilers alongside `kklemon/gpucc`.

### 2. Independent Technical Analyses of `gpucc` & Historical Naming Disambiguation

- **[gpucc Compiles Linux 49x Faster on RTX 3090—With a Catch](https://innovative-production.jp/en/news/gpucc-rtx3090-linux-kernel-49x-compile-vs-7x-tradeoff)** — Innovative Production (December 29, 2026). Detailed analysis of `docs/benchmarks.md` timings, the `31.125`-vCPU cgroup quota on the EPYC 7H12 baseline, per-stage throughput (`122–141 GB/s` monoid scan, `5.76B tokens/s` lexer, `37.35B tokens/s` brace indexer, `45–88 GB/s` ELF emitter), Amdahl's law linking math, runtime slowdowns (`2.5x–7.2x`), and disambiguation from Google's 2016 `gpucc`.
- **[gpucc Compiles Linux Kernel in 567 ms on RTX 3090; Linking Excluded, Binaries Run Slower](https://windowsforum.com/news/gpucc-compiles-linux-kernel-in-567-ms-on-rtx-3090-linking-excluded-binaries-run-slower.458976/)** — WindowsForum (December 29, 2026). Breakdown of generated binary execution times across `zlib`, `SQLite`, `zstd`, `Lua 5.4`, and `mbedTLS`, `.text` code-size reduction on `zstd`, full `54.5 s` Kbuild times, and cold-start vs. warm-daemon behavior.
- **[Experimental GPU compiler builds a Linux kernel in 0.57 seconds](https://mlq.ai/news/experimental-gpu-compiler-builds-a-linux-kernel-in-057-seconds-on-an-rtx-3090/)** — MLQ.ai Newsroom (December 28, 2026). Summary of warm vs. cold compile times and the 92%/8% GPU-to-host inline-assembly split.
- **[gpucc, a C compiler that runs on the GPU, builds 1.46 million lines of Linux kernel code in 0.567 seconds on an RTX 3090](https://xenospectrum.com/en/gpucc-linux-kernel-gpu-compiler/)** — Y. Kobayashi, XenoSpectrum (December 28, 2026). Reports per-stage Linux SMP breakdown (`174.8 ms` declaration pass, `169.1 ms` parsing/IR, `119.7 ms` preprocessing) and compares `gpucc` to prior GPU compilers (Pareas and Aaron Hsu's 2019 APL thesis).
- **[RTX 3090 compiles 1.46 million lines of Linux kernel code 49x faster than an AMD EPYC CPU](https://www.tomshardware.com/software/programming/gpu-accelerated-c-compiler-produces-a-linux-kernel-49x-faster-than-an-epyc-cpu-with-only-an-rtx-3090-experimental-effort-yields-impressive-results-but-currently-produces-in-slower-binaries)** — Bruno Ferreira, Tom's Hardware (December 29, 2026). Hardware coverage of `gpucc` standalone vs. resident daemon modes.
- **[gpucc: The GPU C Compiler That Builds a Linux Kernel in Under a Second](https://www.gizmoweek.com/gpu-c-compiler/)** — GizmoWeek (December 28, 2026). Overview of parallel prefix-scan lexing and developer iteration trade-offs.
- **[Compiling CUDA with clang — LLVM Documentation](https://llvm.org/docs/CompileCudaWithLLVM.html)** — LLVM Project. Documents Google's unrelated CGO 2016 paper (*gpucc: An Open-Source GPGPU Compiler* by Jingyue Wu et al.), now upstreamed into standard Clang/LLVM CUDA compilation.

### 3. Futhark: Backends, Full Flattening, Recursion & Parallel Tree Processing

- **[Comparing the performance of OpenCL, CUDA, and HIP](https://futhark-lang.org/blog/2024-07-17-opencl-cuda-hip.html)** — Troels Henriksen, Futhark Developer Blog (July 17, 2024; FProPer '24). Documents Futhark's three primary production GPU backends (`opencl`, `cuda`, `hip`), single-pass vs. two-pass OpenCL prefix scans, and early WebGPU work.
- **[WebGPU - Futhark on your GPU in your browser](https://futhark-lang.org/blog/2026-12-04-webgpu.html)** — Futhark Developer Blog (December 4, 2026). Details Futhark's fourth GPU backend (`webgpu`) and WGSL limitations around 64-bit integer emulation, 64-bit atomics, and missing first-class pointers.
- **[Data parallel pretty-printing](https://futhark-lang.org/blog/2026-06-18-data-parallel-pretty-printing.html)** — Futhark Developer Blog (June 18, 2026). Demonstrates how Futhark represents ASTs without recursive data types using flat index arrays, parent vectors, Tarjan-Vishkin Euler tours (`diku-dk/containers`), and `expand` (`diku-dk/segmented`) in $O(n)$ work and $O(\log n)$ span.
- **[Full flattening of nested data parallelism](https://futhark-lang.org/blog/2026-07-31-full-flattening.html)** — Futhark Developer Blog (July 31, 2026). Deep dive into Futhark's new nonuniform nested-parallelism flattener using 1D `(flag, value)` segmented arrays, `segscan`, Blelloch branch-packing, size-dependent uniformity exploitation, and vectorization avoidance.
- **[Finally adding recursive functions to Futhark](https://futhark-lang.org/blog/2026-08-05-recursion.html)** — Futhark Developer Blog (August 5, 2026). Explains why recursion was absent from Futhark since 2017, defunctionalization/monomorphization rules, and how flattening interchanges recursive control flow onto the host CPU rather than GPU thread stacks.
- **[Publications — The Futhark Programming Language](https://futhark-lang.org/publications.html)** — DIKU / University of Copenhagen. Lists academic papers and student theses, confirming Steffen Holst Larsen's 2019 *Futhark Vulkan Backend* was a master's thesis project rather than a maintained mainline backend.
- **[Developer Blog Index — The Futhark Programming Language](https://futhark-lang.org/blog.html)** — Chronological archive of Futhark design notes through December 22, 2026.

### 4. Mojo: 1.0–1.2 Language Evolution, MLIR Foundation & Hardware Targets

- **[Modular 2025 Year in Review](https://www.modular.com/blog/modular-2025-year-in-review)** — Modular (December 19, 2025). Covers open-sourcing the Mojo standard library and over 450,000 lines of MAX Mojo GPU kernels across NVIDIA and AMD.
- **[Modular 25.7: Faster Inference, Safer GPU Programming, and a More Unified Developer Experience](https://www.modular.com/blog/modular-25-7-faster-inference-safer-gpu-programming-and-a-more-unified-developer-experience)** — Modular (November 20, 2025). Details Apple Silicon Metal GPU support (shared memory, synchronization, and warp-to-Metal intrinsic mapping) and `UnsafePointer` lifetime updates.
- **[Mojo (programming language) — Wikipedia](https://en.wikipedia.org/wiki/Mojo_(programming_language))** — Summarizes Mojo 1.0's release (August 11, 2026), Apache 2.0 open-sourcing of the compiler (August 18, 2026), and the SC25 WACCPD Oak Ridge National Laboratory benchmark comparison against CUDA and HIP.
- **[Mojo Roadmap 2026: Mojo 1.0, Open Source and Windows Status](https://www.programming-helper.com/tech/mojo-programming-language-2026-pythonic-gpu-ai-infrastructure)** — Overview of Mojo 1.0, 1.1 (removal of `fn`, `alias`, and `@parameter` in favor of `def` and `comptime`), and 1.2 (addition of `match` pattern matching, October 22, 2026), Phase 2 algebraic data types status, and Qualcomm's July 29, 2026 acquisition of Modular.
- **[An alternative model for "lifetimes" in Mojo ("Interior Origins")](https://gist.github.com/nmsmith/cdaa94aa74e8e0611221e65db8e41f7b)** — Nick Smith (updated August 2026). Design note on the region-based aliasing and container-invalidation model adopted in Mojo 1.0.
- **[Mojo Compile-time Interpreter in MLIR](https://llvm.org/devmtg/2026-04/slides/quick_talk/quick_talk_chen.pdf)** — LLVM Developers' Meeting (April 2026). Explains Mojo's `comptime` parameter evaluation directly over MLIR.
- **[Mojo: MLIR-Based Performance-Portable HPC Science Kernels on GPUs](https://arxiv.org/html/2509.21039)** — arXiv:2509.21039 (September 2025). Empirical study of Mojo's portable GPU standard library and atomic/memory-bound performance on NVIDIA and AMD accelerators.
- **[Mojo and MAX source release: codebase & licensing breakdown](https://ai.satyajit.si/articles/mojo-max-open)** — Satyajit (October 24, 2026). Audits the 3.35M-line `modular/modular` repository, AST-free MLIR frontend, Apache 2.0 vs. MAX License boundary, and the four `Target/` plugins (`CPU`, `CUDA`, `HIP`, `Metal`).
- **[`modular/modular` Issue #7413: Add a Vulkan compute backend under `Target/lib`](https://github.com/modular/modular/issues/7413)** — GitHub Issue (October 27, 2026). Confirms Mojo does not yet have an official Vulkan backend and documents early community SPIR-V experiments.

### 5. MLIR: `ClangIR`, GPU Lowering Paths & `spirv` vs. `llvm` Dialects

- **[Composable and Modular Code Generation in MLIR](https://arxiv.org/pdf/2202.03293)** — arXiv:2202.03293. Foundational architectural overview of MLIR's `gpu`, `scf`, `memref`, `tensor`, `linalg`, `nvvm`, `rocdl`, and `spirv` dialects.
- **[ClangIR (`CIR`) Official Documentation](https://clang.llvm.org/docs/CIR/index.html)** — LLVM / Clang Project. Design documents and heterogeneous CUDA/HIP compilation talks for Clang's MLIR-based high-level IR.
- **[[ClangIR] Progress Report – Oct & Nov 2026](https://discourse.llvm.org/t/clangir-progress-report-oct-nov-2026/93084)** — Bruno Cardoso Lopes, LLVM Discourse (December 4, 2026). Confirms `ClangIR` is built by default in upstream Clang, self-hosts `check-clang`, matches classic codegen on SPEC CPU 2017/2026, and lowers AMDGPU, HIP, CUDA, and SPIR-V.
- **[RFC: Enable ClangIR Build By Default](https://discourse.llvm.org/t/rfc-enable-clangir-build-by-default/91730)** — LLVM Discourse (September 4, 2026). Discusses compile-time and build-footprint costs (~1/3 compiler build time increase) of pulling MLIR into Clang by default.
- **[[RFC] Proposal for new `XeVM` dialect](https://discourse.llvm.org/t/rfc-proposal-for-new-xevm-dialect/86955)** — LLVM Discourse (June 18, 2025). Documents why MLIR's `spirv` dialect (production-ready for Vulkan compute) sits apart from `llvm`-dialect GPU pipelines (`nvvm`, `rocdl`, `xevm`) and differs from LLVM's own OpenCL-focused SPIR-V backend.
- **[IREE & MLIR Progressive Lowering Comparison (arXiv:2604.16498)](https://arxiv.org/html/2604.16498v1)** — April 2026. Summarizes IREE's end-to-end MLIR lowering to Vulkan and CUDA targets.

### 6. Rust on GPUs: `VectorWare`, `Rust-GPU`, `cuda-oxide` & `CubeCL`

- **[VectorWare Dispatches Blog Index](https://vectorware.com/blog/)** — VectorWare (October 2025 – August 2026). Milestones announcing Rust's `std` library (January 2026), `async`/`await` (February 2026), `std::thread` (March 2026), and portable `std::simd` (August 2026) running directly on GPUs.
- **[Async/await on the GPU](https://www.vectorware.com/blog/async-await-on-gpu/)** — VectorWare (February 17, 2026). Explains compiling Rust `Future` state machines and `#![no_std]` executors onto GPU warps.
- **[Safe Rust Beats Hand-Tuned CUDASW++ 4.0 by Up to 18%](https://innovative-production.jp/en/news/vectorware-safe-rust-beats-cudasw4-18pct-faster-b200-h100-gb10-2026)** — Innovative Production (December 25, 2026). Analyzes VectorWare's `1 std::thread = 1 warp` and `Simd<T, 32> = 32 warp lanes` architecture, BLAKE3 (`103.3 GB/s`) and Smith-Waterman benchmarks, and closed-runtime caveats.
- **[Native support for Rust on the GPU (RustConf 2026)](https://lwn.net/Articles/1096293/)** — Daroc Alden, LWN.net (September 29, 2026). Covers `Rust-GPU` and `Rust-CUDA` maintainer Christian Legnitto's work toward making GPUs ordinary `rustc` targets.
- **[Introducing CUDA Rust: Two Tracks for Writing GPU Kernels](https://developer.nvidia.com/blog/introducing-cuda-rust-two-tracks-for-writing-gpu-kernels/)** — NVIDIA Developer Blog (September 8, 2026). Announces `NVlabs/cuda-oxide` (SIMT `rustc` backend lowering MIR through `pliron` and LLVM IR to PTX) and `cutile-rs` (stable Rust 1.89+ Tile track).
- **[Rust CUDA August 2025 Project Update](https://rust-gpu.github.io/blog/2025/08/11/rust-cuda-update/)** — `rust-gpu.github.io` (August 11, 2025). Documents `rustc_codegen_nvvm` reboot, `i128` emulation, running unmodified `crates.io` crates (`sha2`) on GPU, and alignment with `Rust-GPU`.
- **[Rust GPU Changelog](https://rust-gpu.github.io/changelog)** — `Rust-GPU` Project. Tracks `SPIR-T` (`spirt`) becoming the default shader IR, `eddyb`'s `qptr` pass for emulating real Rust pointers over SPIR-V logical addressing, `GL_KHR_shader_subgroup` intrinsics, and Rust 2024 (`nightly-2026-04-11`) support.
- **[`cubecl` / `cubecl-std` Crate Documentation](https://lib.rs/crates/cubecl-std)** — Tracel AI / Burn (November–December 2026). Documents `#[cube]` JIT compilation on `pliron` across CUDA, HIP, Metal, Vulkan SPIR-V, WebGPU, and CPU SIMD.
- **[`wgsl-rs` vs. Other Rust Shader & Compute Tools](https://renderling.xyz/wgsl-rs/manual/comparisons.html)** — Renderling Manual (October 2026). Side-by-side architectural trade-offs among `Rust-GPU`, `Rust CUDA`, `CubeCL`, and `wgsl-rs`.
- **[Are We Learning Yet? — Rust GPU & Accelerators Ecosystem](https://www.arewelearningyet.com/gpu/)** — Ecosystem tracker (December 2026) covering `rust-gpu`, `cuda-oxide`, `CubeCL`, `wgpu`, `ash`, and `vulkano`.

### 7. Vulkan 1.4, Roadmap 2026, `Vcc`/`Shady` & GPU Work Graphs

- **[Vulkan Official Portal — Vulkan 1.4, Roadmap 2026 & `VK_EXT_descriptor_heap`](https://vulkan.org/)** — Khronos Group. Official overview of Vulkan 1.4 core promotions, the 2026 roadmap milestone, and the new descriptor heap extension.
- **[Vulkan: Continuing to Forge Ahead (SIGGRAPH 2025 Update)](https://www.khronos.org/blog/vulkan-continuing-to-forge-ahead-siggraph-2025)** — Khronos Group (August 5, 2025). Details Vulkan 1.4 production driver conformance across major desktop and mobile GPU vendors.
- **[From Portability to Conformance: A New Chapter for Layered Vulkan on Apple](https://www.khronos.org/blog/archives/2026/11)** — Khronos Group Blog Archive (November 2026). Announces LunarG's `KosmicKrisp` achieving official Vulkan 1.4 conformance on Apple Silicon (deprecating the Vulkan Portability provisional extension) and covers `chipStar` SPIR-V portability.
- **[The State of Vulkan on Apple (October 2026)](https://www.lunarg.com/the-state-of-vulkan-on-apple-oct-2026/)** — LunarG (October 15, 2026). Technical comparison of `KosmicKrisp` (Vulkan 1.4 conformant on macOS 26+) and `MoltenVK`, plus Vulkan SDK `1.4.370.0`.
- **[No More Shading Languages: Compiling C++ to Vulkan Shaders (`Vcc` Paper PDF)](https://graphics.cg.uni-saarland.de/papers/devillers-2025-hpg-vcc.pdf)** — Hugo Devillers, Matthias Kurtenacker, Richard Membarth, Stefan Lemme, Michael Kenzel, Ömercan Yazici, Philipp Slusallek (High-Performance Graphics 2025; [publication summary page](https://pearcoding.eu/2025/06/hpg.html)). Demonstrates compiling standard C/C++ with generic pointers, function pointers, and recursion to Vulkan SPIR-V via `PhysicalStorageBuffer`, pointer-bit address-space tagging, subgroup-partitioned global stacks, and a continuation-passing software scheduler.
- **[Shady: A SPIR-V Compiler Framework](https://www.khronos.org/developers/linkto/shady-a-spir-v-compiler-framework)** — Hugo Devillers, Saarland University / Khronos Presentation (February 13, 2026). Details `Shady` IR's uniformity type system and lowering passes behind `Vcc`.
- **[Getting Started with GPU Work Graphs](https://gpuopen.com/learn/gpu-work-graphs/gpu-work-graphs-part1/)** — AMD GPUOpen. Explains device-side dynamic work creation and producer-consumer shader node graphs (exposed in Vulkan via `VK_AMDX_shader_enqueue`).
- **[Work Graph Rendering in UE5.7: Beyond Traditional Draw Calls](https://www.strayspark.studio/blog/work-graph-rendering-ue5-7-beyond-draw-calls)** — Strayspark (April 17, 2026). Practical engineering constraints of GPU Work Graphs, including ~8-level hardware node recursion limits and batching vs. scheduling overhead.
