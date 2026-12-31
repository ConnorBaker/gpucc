{
  lib,
  pkgs,
  gpucc-ng-stdenv,
  cudaPackages ? null,
  enableCudaTools ? false,
}:

let
  expectedElfMachine =
    if pkgs.stdenv.hostPlatform.isAarch64 then
      "AArch64"
    else
      "Advanced Micro Devices X86-64";

  # 1. Multi-Call Personas (`gcc`, `g++`, `nvcc`), CMake Probes, `@response`, `-E`, & `-fsyntax-only`
  cmakeAndDriverProbes = gpucc-ng-stdenv.mkDerivation {
    pname = "gpucc-grad-cmake-and-driver-probes";
    version = "0.1.0";
    dontUnpack = true;
    doCheck = true;

    buildPhase = ''
      runHook preBuild
      mkdir -p build

      # Verify C, C++, and CUDA (`nvcc`) compiler identification banners & query probes!
      $CC --version | tee build/cc_version.txt
      $CXX --version | tee build/cxx_version.txt
      nvcc --version | tee build/nvcc_version.txt
      grep -F "nvcc: NVIDIA (R) Cuda compiler driver" build/nvcc_version.txt
      grep -F "V13.5.37" build/nvcc_version.txt

      nvcc -v __cmake_determine_cuda 2> build/nvcc_v.txt
      grep -F "#$ TOP=" build/nvcc_v.txt
      grep -F "#$ NVVMIR_LIBRARY_DIR=" build/nvcc_v.txt

      $CC -v 2> build/cc_v.txt
      $CXX -v 2> build/cxx_v.txt
      grep -F "Target:" build/cc_v.txt
      grep -F "Thread model: posix" build/cxx_v.txt

      cc_triple="$($CC -dumpmachine)"
      cxx_triple="$($CXX -dumpmachine)"
      test -n "$cc_triple"
      test "$cc_triple" = "$cxx_triple"
      test "$($CC -dumpversion)" = "13.3.0"
      test "$($CC -dumpfullversion)" = "13.3.0"

      prog_ld="$($CC -print-prog-name=ld)"
      prog_as="$($CC -print-prog-name=as)"
      file_crt="$($CC -print-file-name=crt1.o)"
      test -x "$prog_ld"
      test -x "$prog_as"
      test -f "$file_crt"

      cat > build/try_c.c <<'EOF'
      #include <stdlib.h>
      #define PROBE_BASE 40
      int cmake_c_probe(int a) { return PROBE_BASE + a; }
      int main(void) {
        /* Default `-std=gnu23` redirects `strtol` -> `__isoc23_strtol` via `__asm__`! */
        long c23_bin = strtol("0b101010", 0, 0);
        return (cmake_c_probe(2) == 42 && c23_bin == 42) ? 0 : 1;
      }
      EOF

      # Exercise `-E` and `-fsyntax-only`
      $CC -E build/try_c.c -o build/try_c.i
      grep -F "return 40 + a;" build/try_c.i
      $CC -fsyntax-only build/try_c.c

      cat > build/try_cxx.cpp <<'EOF'
      template <int K>
      constexpr int probe_val(int x) { return x + K; }
      int main() { return probe_val<19>(23) == 42 ? 0 : 1; }
      EOF

      cat > build/cxx.rsp <<'EOF'
      -std=c++17
      -v
      -MMD
      -MF
      build/try_cxx.d
      -MQ
      'build/dir with space/try$cxx.o'
      build/try_cxx.cpp
      -o
      build/try-cxx
      EOF

      $CC -v build/try_c.c -o build/try-c
      $CXX @build/cxx.rsp
      grep -F 'build/dir\ with\ space/try$$cxx.o:' build/try_cxx.d
      runHook postBuild
    '';

    checkPhase = ''
      runHook preCheck
      ./build/try-c
      ./build/try-cxx
      runHook postCheck
    '';

    installPhase = ''
      runHook preInstall
      install -Dm755 build/try-c "$out/bin/grad-cmake-try-c"
      install -Dm755 build/try-cxx "$out/bin/grad-cmake-try-cxx"
      install -Dm644 build/nvcc_version.txt "$out/share/gpucc-graduation/nvcc_version.txt"
      runHook postInstall
    '';
  };

  # 2. Deliverable 3.3a: Multi-TU C11 + Real `glibc.dev` `<stdint.h>` & `<stdio.h>` + `.d` Depfiles
  #    + Hand-Written `.S` Assembly (`gpucc-as`) + `-shared` `--version-script` DSO (`gpucc-ld`)
  #    + Dynamic Executable Calling `printf` + DSO + `.S` Function!
  c11MultiTuAndAsm = gpucc-ng-stdenv.mkDerivation {
    pname = "gpucc-grad-c11-multi-tu-and-asm";
    version = "0.1.0";
    dontUnpack = true;
    doCheck = true;

    buildPhase = ''
      runHook preBuild
      mkdir -p include src build

      cat > include/math_plug.h <<'EOF'
      #ifndef GPUCC_GRAD_MATH_PLUG_H
      #define GPUCC_GRAD_MATH_PLUG_H
      #include <stdint.h>

      struct RingAcc {
        int32_t count;
        int64_t checksum;
      };

      int64_t math_plug_eval(int64_t x, int32_t scale);
      int64_t ring_fold_values(const int32_t* vals, int32_t n);
      int64_t asm_fast_step(int64_t v);
      #endif
      EOF

      # 1. `-shared` DSO (`libmath_plug.so`) with GNU `--version-script` hiding internal helper!
      cat > src/math_plug.c <<'EOF'
      #include "math_plug.h"

      int64_t math_plug_secret_bias(void) {
        return INT64_C(14);
      }

      int64_t math_plug_eval(int64_t x, int32_t scale) {
        return x * (int64_t)scale + math_plug_secret_bias();
      }
      EOF

      cat > src/math_plug.map <<'EOF'
      MATH_PLUG_1.0 {
        global:
          math_plug_eval;
        local:
          *;
      };
      EOF

      $CC -std=c11 -Iinclude -fPIC -shared \
        -Wl,-soname,libmath_plug.so \
        -Wl,--version-script=src/math_plug.map \
        -MD -MF build/math_plug.d \
        src/math_plug.c -o build/libmath_plug.so

      grep -F "math_plug.h" build/math_plug.d
      grep -F "stdint.h" build/math_plug.d

      # 2. Hand-written `.S` preprocessed assembly module assembled in-process by `gpucc-as`!
      cat > src/asm_step.S <<'EOF'
      #ifndef ASM_BONUS_CONST
      #define ASM_BONUS_CONST 20
      #endif
      .text
      .globl asm_fast_step
      .type asm_fast_step, @function
      asm_fast_step:
      #ifdef __aarch64__
        add x0, x0, #ASM_BONUS_CONST
        ret
      #else
        leaq ASM_BONUS_CONST(%rdi), %rax
        ret
      #endif
      EOF

      # 3. Second C11 TU with file-local `static` symbol isolation!
      cat > src/ring_tu.c <<'EOF'
      #include "math_plug.h"

      static int32_t local_bias(int32_t v) { return v + 5; }

      int64_t ring_fold_values(const int32_t* vals, int32_t n) {
        int64_t acc = 0;
        for (int32_t i = 0; i < n; ++i) {
          acc += (vals[i] & 1) ? (int64_t)local_bias(vals[i]) : (int64_t)(vals[i] * 2);
        }
        return acc;
      }
      EOF

      # 4. Main C11 TU including real `glibc.dev` `<stdint.h>`, `<stdio.h>`, & `<stdlib.h>`!
      cat > src/main.c <<'EOF'
      #include <stdint.h>
      #include <stdio.h>
      #include <stdlib.h>
      #include "math_plug.h"

      static int32_t local_bias(int32_t v) { return v + 100; }

      int main(void) {
        int32_t data[4] = { 1, 2, 3, 4 };
        /* 1->6, 2->4, 3->8, 4->8 => fold = 26 */
        int64_t folded = ring_fold_values(data, 4);
        /* math_plug_eval(26, 2) = 26*2 + 14 = 66 */
        int64_t plugged = math_plug_eval(folded, 2);
        /* asm_fast_step(66) with -DASM_BONUS_CONST=34 => 100; + local_bias(0) (100) => 200 */
        int64_t final_total = asm_fast_step(plugged) + (int64_t)local_bias(0);
        /* Verify `<stdlib.h>` `strtol` & exact 216-byte `sizeof(FILE)` under `-std=c11`! */
        long parsed_42 = strtol("42", 0, 10);
        if (parsed_42 != 42 || sizeof(FILE) != 216) {
          return 2;
        }
        printf("GRAD_C11_OK folded=%ld plugged=%ld total=%ld\n",
               (long)folded, (long)plugged, (long)final_total);
        return (folded == 26 && plugged == 66 && final_total == 200) ? 0 : 1;
      }
      EOF

      # Verify `-MMD` excludes `-isystem` / system `stdio.h`, whereas `-MD` records real `stdio.h` & `stdint.h`!
      $CC -std=c11 -Iinclude -MMD -MF build/main_mmd.d -c src/main.c -o build/main_check.o
      grep -F "math_plug.h" build/main_mmd.d
      ! grep -F "stdio.h" build/main_mmd.d

      # Zero-`.o` multi-TU compile + `.S` assemble + hosted `gpucc-ld` dynamic link!
      $CC -std=c11 -Iinclude -DASM_BONUS_CONST=34 \
        -MD -MF build/app_full.d \
        src/ring_tu.c src/asm_step.S src/main.c \
        -Lbuild -lmath_plug -Wl,-rpath,"$PWD/build" \
        -o build/grad-c11-multi-tu-asm

      grep -F "math_plug.h" build/app_full.d
      grep -F "stdio.h" build/app_full.d
      grep -F "stdint.h" build/app_full.d
      runHook postBuild
    '';

    checkPhase = ''
      runHook preCheck
      out_line="$(./build/grad-c11-multi-tu-asm)"
      echo "$out_line"
      test "$out_line" = "GRAD_C11_OK folded=26 plugged=66 total=200"

      $READELF -h build/grad-c11-multi-tu-asm | grep -F "${expectedElfMachine}"
      $READELF --dyn-syms -W build/libmath_plug.so | grep -F "math_plug_eval@@MATH_PLUG_1.0"
      ! $READELF --dyn-syms -W build/libmath_plug.so | grep -F "math_plug_secret_bias"
      runHook postCheck
    '';

    installPhase = ''
      runHook preInstall
      install -Dm755 build/libmath_plug.so "$out/lib/libmath_plug.so"
      install -Dm755 build/grad-c11-multi-tu-asm "$out/bin/grad-c11-multi-tu-asm"
      patchelf --set-rpath "$out/lib:$(patchelf --print-rpath "$out/bin/grad-c11-multi-tu-asm")" \
        "$out/bin/grad-c11-multi-tu-asm"
      runHook postInstall
    '';
  };

  # 3. Deliverable 3.3b: Clean-Room Multi-TU C++17 CuTe-Style Template + Deterministic LIFO RAII
  #    + Itanium C++ ABI Program Compiled Through `gpucc-preproc` -> `gpucc-ir` (`cxx_frontend`)
  #    and Linked by `gpucc-ld` Against `libc`!
  cxx17CleanRoom = gpucc-ng-stdenv.mkDerivation {
    pname = "gpucc-grad-cxx17-clean-room";
    version = "0.1.0";
    dontUnpack = true;
    doCheck = true;

    buildPhase = ''
      runHook preBuild
      mkdir -p include src build

      cat > include/cute_raii.hpp <<'EOF'
      #pragma once

      extern "C" int puts(const char* s);

      namespace cute {

      template <int M, int N>
      struct Shape {};

      template <int S0, int S1>
      struct Stride {};

      template <typename Sh, typename St>
      struct Layout;

      template <int M, int N, int S0, int S1>
      struct Layout<Shape<M, N>, Stride<S0, S1>> {
        int base;
        constexpr Layout(int b = 0) : base(b) {}

        constexpr int operator()(int r, int c) const {
          if constexpr (S1 == 1) {
            return base + r * S0 + c;
          } else if constexpr (S0 == 1) {
            return base + r + c * S1;
          } else {
            return base + r * S0 + c * S1;
          }
        }

        constexpr int size() const { return M * N; }
      };

      template <typename AccT = int>
      struct RaiiScopeGuard {
        AccT* log_acc;
        int tag;

        RaiiScopeGuard(AccT* acc, int t) : log_acc(acc), tag(t) {
          *log_acc = (*log_acc) * 10 + tag;
        }

        ~RaiiScopeGuard() {
          *log_acc = (*log_acc) * 10 + (tag + 5);
        }
      };

      template <int M, int N, int K, typename T>
      void gemm_tile(
          const T* A,
          const T* B,
          T* C,
          const Layout<Shape<M, K>, Stride<K, 1>>& layA,
          const Layout<Shape<K, N>, Stride<1, K>>& layB,
          const Layout<Shape<M, N>, Stride<N, 1>>& layC
      ) {
        for (int i = 0; i < M; ++i) {
          for (int j = 0; j < N; ++j) {
            T acc = static_cast<T>(0);
            for (int p = 0; p < K; ++p) {
              acc += A[layA(i, p)] * B[layB(p, j)];
            }
            C[layC(i, j)] += acc;
          }
        }
      }

      } // namespace cute

      long run_cute_stage_alpha(int& raii_trace);
      long run_cute_stage_beta(int& raii_trace);
      EOF

      cat > src/stage_alpha.cpp <<'EOF'
      #include "cute_raii.hpp"

      long run_cute_stage_alpha(int& raii_trace) {
        int trace = 0;
        {
          cute::RaiiScopeGuard<int> g1(&trace, 1);
          cute::RaiiScopeGuard<int> g2(&trace, 2);
          /* LIFO destruction on block exit: construct 1, 2 -> destroy 7, 6 => trace = 1276 */
        }
        raii_trace = trace;

        int A[8] = { 1, 2, 3, 4, 2, 1, 0, 3 };
        int B[12] = { 1, 2, 0, 1,  3, 0, 1, 2,  1, 1, 2, 1 };
        int C[6] = { 0, 0, 0, 0, 0, 0 };

        cute::Layout<cute::Shape<2, 4>, cute::Stride<4, 1>> layA(0);
        cute::Layout<cute::Shape<4, 3>, cute::Stride<1, 4>> layB(0);
        cute::Layout<cute::Shape<2, 3>, cute::Stride<3, 1>> layC(0);

        cute::gemm_tile<2, 3, 4>(A, B, C, layA, layB, layC);

        long sum = 0;
        const int* c_ptr = C;
        auto accumulate = [&](int r, int c) { sum += c_ptr[layC(r, c)]; };
        for (int r = 0; r < 2; ++r) {
          for (int c = 0; c < 3; ++c) {
            accumulate(r, c);
          }
        }
        /* 9 + 14 + 13 + 7 + 12 + 6 = 61 */
        return sum;
      }
      EOF

      cat > src/stage_beta.cpp <<'EOF'
      #include "cute_raii.hpp"

      long run_cute_stage_beta(int& raii_trace) {
        int A[8] = { 1, 1, 1, 1, 2, 2, 2, 2 };
        int B[12] = { 1, 1, 1, 1,  2, 2, 2, 2,  3, 3, 3, 3 };
        int C[6] = { 0, 0, 0, 0, 0, 0 };

        cute::Layout<cute::Shape<2, 4>, cute::Stride<4, 1>> layA(0);
        cute::Layout<cute::Shape<4, 3>, cute::Stride<1, 4>> layB(0);
        cute::Layout<cute::Shape<2, 3>, cute::Stride<3, 1>> layC(0);

        /* Duplicate instantiation across TUs -> Itanium STB_WEAK deduplicated by gpucc-ld! */
        cute::gemm_tile<2, 3, 4>(A, B, C, layA, layB, layC);
        raii_trace += layC.size();

        /* Row0: 4 + 8 + 12 = 24; Row1: 8 + 16 + 24 = 48 => total = 72 */
        long sum = 0;
        for (int i = 0; i < 6; ++i) sum += C[i];
        return sum;
      }
      EOF

      cat > src/main.cpp <<'EOF'
      #include "cute_raii.hpp"

      template <typename... Ts>
      constexpr int fold_pack_sum(Ts... xs) {
        return (xs + ...);
      }

      int main() {
        int trace = 0;
        long a = run_cute_stage_alpha(trace);
        long b = run_cute_stage_beta(trace);
        constexpr int pack_check = fold_pack_sum(10, 20, 12);

        if (a != 61 || b != 72 || trace != 1282 || pack_check != 42) {
          return 1;
        }
        int rc = puts("GRAD_CXX17_CLEANROOM_OK");
        return rc >= 0 ? 0 : 2;
      }
      EOF

      $CXX -std=c++17 -Iinclude --stats \
        src/stage_alpha.cpp src/stage_beta.cpp src/main.cpp \
        -o build/grad-cxx17-cleanroom 2>&1 | tee build/cxx17_stats.log
      runHook postBuild
    '';

    checkPhase = ''
      runHook preCheck
      cxx_out="$(./build/grad-cxx17-cleanroom)"
      echo "$cxx_out"
      test "$cxx_out" = "GRAD_CXX17_CLEANROOM_OK"
      $READELF -h build/grad-cxx17-cleanroom | grep -F "${expectedElfMachine}"
      $NM build/grad-cxx17-cleanroom | grep -F "_Z19run_cute_stage_betaRi"
      runHook postCheck
    '';

    installPhase = ''
      runHook preInstall
      install -Dm755 build/grad-cxx17-cleanroom "$out/bin/grad-cxx17-cleanroom"
      install -Dm644 build/cxx17_stats.log "$out/share/gpucc-graduation/cxx17_stats.log"
      runHook postInstall
    '';
  };

  # 4. Deliverable 3.3c: Single-Source `.cu` Templated CUDA Fatbin (`nvcc` Persona + `.nv_fatbin`
  #    + `.nvFatBinSegment` ELF64 Verification + Host Execution!)
  cudaSingleSourceFatbin = gpucc-ng-stdenv.mkDerivation {
    pname = "gpucc-grad-cuda-single-source-fatbin";
    version = "0.1.0";
    dontUnpack = true;
    doCheck = true;

    nativeCheckInputs =
      lib.optional (enableCudaTools && cudaPackages != null && (cudaPackages ? cuda_cuobjdump))
        cudaPackages.cuda_cuobjdump;

    buildPhase = ''
      runHook preBuild
      mkdir -p src build

      nvcc --version | tee build/nvcc_banner.txt
      grep -F "nvcc: NVIDIA (R) Cuda compiler driver" build/nvcc_banner.txt

      cat > src/templated_axpy.cu <<'EOF'
      extern "C" int puts(const char* s);

      template <int BLOCK, typename T>
      __device__ T device_affine(T x, T alpha) {
        if constexpr (BLOCK >= 64) {
          return x * alpha + static_cast<T>(1);
        } else {
          return x * alpha;
        }
      }

      template <int BLOCK>
      __global__ void grad_axpy_kernel(const float* x, float* y, float alpha, int n) {
        int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (i < n) {
          y[i] = y[i] + device_affine<BLOCK, float>(x[i], alpha);
        }
      }

      template __global__ void grad_axpy_kernel<128>(const float*, float*, float, int);

      template <int TILE>
      constexpr int host_tile_verify(int blocks) {
        return blocks * TILE;
      }

      int main() {
        if (host_tile_verify<128>(4) != 512) {
          return 1;
        }
        int rc = puts("GRAD_CUDA_FATBIN_OK");
        return rc >= 0 ? 0 : 2;
      }
      EOF

      # 1. Emit standalone PTX 8.0 via `nvcc -ptx`
      nvcc -ptx -arch=sm_90 src/templated_axpy.cu -o build/templated_axpy.ptx
      grep -F ".version 8.0" build/templated_axpy.ptx
      grep -F ".target sm_90" build/templated_axpy.ptx
      grep -F "grad_axpy_kernel" build/templated_axpy.ptx

      # 2. Emit full single-source host executable embedding `.nv_fatbin` + `.nvFatBinSegment`!
      nvcc -std=c++17 -arch=sm_90 src/templated_axpy.cu -o build/grad-cuda-fatbin
      runHook postBuild
    '';

    checkPhase = ''
      runHook preCheck
      cuda_out="$(./build/grad-cuda-fatbin)"
      echo "$cuda_out"
      test "$cuda_out" = "GRAD_CUDA_FATBIN_OK"

      $READELF -h build/grad-cuda-fatbin | grep -F "${expectedElfMachine}"
      $READELF -S -W build/grad-cuda-fatbin | grep -F ".nv_fatbin"
      $READELF -S -W build/grad-cuda-fatbin | grep -F ".nvFatBinSegment"
      ${lib.optionalString (enableCudaTools && cudaPackages != null && (cudaPackages ? cuda_cuobjdump)) ''
        cuobjdump -ptx build/grad-cuda-fatbin | grep -F "grad_axpy_kernel"
      ''}
      runHook postCheck
    '';

    installPhase = ''
      runHook preInstall
      install -Dm755 build/grad-cuda-fatbin "$out/bin/grad-cuda-fatbin"
      install -Dm644 build/templated_axpy.ptx "$out/share/gpucc-graduation/templated_axpy.ptx"
      runHook postInstall
    '';
  };
in
pkgs.symlinkJoin {
  name = "gpucc-graduation-suite-0.1.0";
  paths = [
    cmakeAndDriverProbes
    c11MultiTuAndAsm
    cxx17CleanRoom
    cudaSingleSourceFatbin
  ];
  passthru = {
    inherit
      cmakeAndDriverProbes
      c11MultiTuAndAsm
      cxx17CleanRoom
      cudaSingleSourceFatbin
      ;
  };
  meta = {
    description = "100% native Clang-free Nix graduation suite for gpuccNgStdenv (CMake/NVCC probes, C11 glibc+asm+DSO, C++17 CuTe+RAII, single-source CUDA fatbin)";
    license = with lib.licenses; [
      mit
      asl20
    ];
    platforms = [
      "x86_64-linux"
      "aarch64-linux"
    ];
  };
}
