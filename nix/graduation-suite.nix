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

  # 1. CMake Compiler Identification & ABI Probe Verification Derivation
  cmakeProbes = gpucc-ng-stdenv.mkDerivation {
    pname = "gpucc-grad-cmake-probes";
    version = "0.1.0";
    dontUnpack = true;
    doCheck = true;

    buildPhase = ''
      runHook preBuild
      mkdir -p build

      # Exercise CMAKE_C_COMPILER & CMAKE_CXX_COMPILER probes (-v, --version, -dumpmachine, -dumpversion)
      $CC --version | tee build/cc_version.txt
      $CXX --version | tee build/cxx_version.txt
      $CC -v 2> build/cc_v.txt
      $CXX -v 2> build/cxx_v.txt
      grep -F "Target:" build/cc_v.txt
      grep -F "Thread model: posix" build/cxx_v.txt

      cc_triple="$($CC -dumpmachine)"
      cxx_triple="$($CXX -dumpmachine)"
      test -n "$cc_triple"
      test "$cc_triple" = "$cxx_triple"
      test -n "$($CC -dumpversion)"

      # CMake try_compile C11 & C++20 verification with `-v` + `@response` + `-MMD -MF -MQ`
      cat > build/try_c.c <<'EOF'
      int cmake_c_probe(int a, int b) { return a * 10 + b; }
      int main(void) { return cmake_c_probe(4, 2) == 42 ? 0 : 1; }
      EOF

      cat > build/try_cxx.cpp <<'EOF'
      #include <cstdint>
      template <int K>
      constexpr std::int32_t probe_val(std::int32_t x) { return x + K; }
      int main() { return probe_val<19>(23) == 42 ? 0 : 1; }
      EOF

      cat > build/cxx.rsp <<'EOF'
      -std=c++20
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

      # A C11 source stays C11 under every driver name: neither the direct `gpucc-clang-bridge`
      # entry point nor the C++ driver (with or without an inherited C++ `-std=`) may hand
      # clang `-std=c++20` together with `-x c`.
      gpucc-clang-bridge build/try_c.c -o build/try-c-bridge
      $CXX build/try_c.c -o build/try-c-via-cxx
      $CXX -std=c++20 -c build/try_c.c -o build/try_c_cxx_std.o
      grep -F 'build/dir\ with\ space/try$$cxx.o:' build/try_cxx.d
      runHook postBuild
    '';

    checkPhase = ''
      runHook preCheck
      ./build/try-c
      ./build/try-cxx
      ./build/try-c-bridge
      ./build/try-c-via-cxx
      runHook postCheck
    '';

    installPhase = ''
      runHook preInstall
      install -Dm755 build/try-c "$out/bin/grad-cmake-try-c"
      install -Dm755 build/try-cxx "$out/bin/grad-cmake-try-cxx"
      install -Dm644 build/cc_v.txt "$out/share/gpucc-graduation/cc_v.txt"
      install -Dm644 build/cxx_v.txt "$out/share/gpucc-graduation/cxx_v.txt"
      runHook postInstall
    '';
  };

  # 2. Multi-TU C11 Systems Package Derivation
  c11MultiTu = gpucc-ng-stdenv.mkDerivation {
    pname = "gpucc-grad-c11-multi-tu";
    version = "0.1.0";
    dontUnpack = true;
    doCheck = true;

    buildPhase = ''
      runHook preBuild
      mkdir -p src build

      cat > src/ring.h <<'EOF'
      #ifndef GPUCC_GRAD_RING_H
      #define GPUCC_GRAD_RING_H
      struct RingAcc {
        int count;
        long checksum;
      };
      long ring_step_alpha(const int* vals, int n);
      long ring_step_beta(struct RingAcc acc, int scale);
      #endif
      EOF

      cat > src/tu_alpha.c <<'EOF'
      #include "ring.h"
      static int private_bias(int x) { return x + 7; }
      long ring_step_alpha(const int* vals, int n) {
        long s = 0;
        const int* p = vals;
        const int* end = vals + n;
        while (p < end) {
          int v = *p++;
          s += (v & 1) ? private_bias(v) : (v * 2);
        }
        return s;
      }
      EOF

      cat > src/tu_beta.c <<'EOF'
      #include "ring.h"
      static int private_bias(int x) { return x + 100; }
      long ring_step_beta(struct RingAcc acc, int scale) {
        return acc.checksum * scale + private_bias(acc.count);
      }
      EOF

      cat > src/main.c <<'EOF'
      #include "ring.h"
      int main(void) {
        int data[5] = { 1, 2, 3, 4, 5 };
        /* 1->8, 2->4, 3->10, 4->8, 5->12 => sum = 42 */
        long a = ring_step_alpha(data, 5);
        struct RingAcc r = { 5, a };
        /* 42 * 2 + (5 + 100) = 84 + 105 = 189 */
        long total = ring_step_beta(r, 2);
        return (a == 42 && total == 189) ? 0 : 1;
      }
      EOF

      $CC -std=gnu11 -Isrc -MMD -MF build/alpha.d -c src/tu_alpha.c -o build/tu_alpha.o
      $CC -std=gnu11 -Isrc -MMD -MF build/beta.d -c src/tu_beta.c -o build/tu_beta.o
      $CC -std=gnu11 -Isrc -MMD -MF build/main.d -c src/main.c -o build/main.o
      $CC build/tu_alpha.o build/tu_beta.o build/main.o -o build/grad-c11-multi-tu
      test -s build/alpha.d && test -s build/beta.d && test -s build/main.d
      # Depfiles carry the real header prerequisites, not just the primary source.
      grep -F 'ring.h' build/alpha.d
      grep -F 'ring.h' build/beta.d
      grep -F 'ring.h' build/main.d
      runHook postBuild
    '';

    checkPhase = ''
      runHook preCheck
      ./build/grad-c11-multi-tu
      $READELF -h build/grad-c11-multi-tu | grep -F "${expectedElfMachine}"
      runHook postCheck
    '';

    installPhase = ''
      runHook preInstall
      install -Dm755 build/grad-c11-multi-tu "$out/bin/grad-c11-multi-tu"
      runHook postInstall
    '';
  };

  # 3. CuTe / CUTLASS-Style C++17/20 Template GEMM & Layout Algebra Graduation Derivation
  cuteCpp20Gemm = gpucc-ng-stdenv.mkDerivation {
    pname = "gpucc-grad-cute-cpp20-gemm";
    version = "0.1.0";
    dontUnpack = true;
    doCheck = true;

    buildPhase = ''
      runHook preBuild
      mkdir -p include src build

      cat > include/cute_gemm.hpp <<'EOF'
      #pragma once
      #include <cstdint>

      namespace cute {

      template <int... Ns>
      struct Shape {};

      template <int... Ss>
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

      template <int M, int N, int K, typename TA, typename TB, typename TC>
      void gemm_nt(
          const TA* A,
          const TB* B,
          TC* C,
          Layout<Shape<M, K>, Stride<K, 1>> layA,
          Layout<Shape<K, N>, Stride<1, K>> layB,
          Layout<Shape<M, N>, Stride<N, 1>> layC,
          TC alpha,
          TC beta
      ) {
        for (int i = 0; i < M; ++i) {
          for (int j = 0; j < N; ++j) {
            TC acc = static_cast<TC>(0);
            for (int p = 0; p < K; ++p) {
              acc += static_cast<TC>(A[layA(i, p)]) * static_cast<TC>(B[layB(p, j)]);
            }
            int out_idx = layC(i, j);
            C[out_idx] = alpha * acc + beta * C[out_idx];
          }
        }
      }

      } // namespace cute

      std::int64_t run_tile_stage_one(std::int32_t& touches);
      std::int64_t run_tile_stage_two(std::int32_t& touches);
      EOF

      cat > src/stage_one.cpp <<'EOF'
      #include "cute_gemm.hpp"

      std::int64_t run_tile_stage_one(std::int32_t& touches) {
        int A[8] = { 1, 2, 3, 4, 2, 1, 0, 3 };
        int B[12] = { 1, 2, 0, 1,  3, 0, 1, 2,  1, 1, 2, 1 };
        int C[6] = { 10, 10, 10, 10, 10, 10 };

        cute::Layout<cute::Shape<2, 4>, cute::Stride<4, 1>> layA(0);
        cute::Layout<cute::Shape<4, 3>, cute::Stride<1, 4>> layB(0);
        cute::Layout<cute::Shape<2, 3>, cute::Stride<3, 1>> layC(0);

        cute::gemm_nt<2, 3, 4>(A, B, C, layA, layB, layC, 2, 1);
        touches += layC.size();

        std::int64_t sum = 0;
        auto visit = [&](int r, int c) { sum += C[layC(r, c)]; };
        for (int r = 0; r < 2; ++r) {
          for (int c = 0; c < 3; ++c) {
            visit(r, c);
          }
        }
        return sum;
      }
      EOF

      cat > src/stage_two.cpp <<'EOF'
      #include "cute_gemm.hpp"

      std::int64_t run_tile_stage_two(std::int32_t& touches) {
        int A[8] = { 1, 1, 1, 1, 2, 2, 2, 2 };
        int B[12] = { 1, 1, 1, 1,  2, 2, 2, 2,  3, 3, 3, 3 };
        int C[6] = { 0, 0, 0, 0, 0, 0 };

        cute::Layout<cute::Shape<2, 4>, cute::Stride<4, 1>> layA(0);
        cute::Layout<cute::Shape<4, 3>, cute::Stride<1, 4>> layB(0);
        cute::Layout<cute::Shape<2, 3>, cute::Stride<3, 1>> layC(0);

        cute::gemm_nt<2, 3, 4>(A, B, C, layA, layB, layC, 1, 0);
        touches += layC.size();

        /* Row 0 dot col j = 1*(4*1)=4, 1*(4*2)=8, 1*(4*3)=12 -> sum=24
           Row 1 dot col j = 2*(4*1)=8, 2*(4*2)=16, 2*(4*3)=24 -> sum=48
           Total = 72 */
        std::int64_t sum = 0;
        for (int idx = 0; idx < 6; ++idx) sum += C[idx];
        return sum;
      }
      EOF

      cat > src/main.cpp <<'EOF'
      #include "cute_gemm.hpp"

      int main() {
        std::int32_t touches = 0;
        std::int64_t s1 = run_tile_stage_one(touches);
        std::int64_t s2 = run_tile_stage_two(touches);

        /* Verify exact stage_one reference:
           A row0 = [1,2,3,4], A row1 = [2,1,0,3]
           B col0 = [1,2,0,1], B col1 = [3,0,1,2], B col2 = [1,1,2,1]
           A0.B0 = 1+4+0+4 = 9  -> 2*9 + 10 = 28
           A0.B1 = 3+0+3+8 = 14 -> 2*14 + 10 = 38
           A0.B2 = 1+2+6+4 = 13 -> 2*13 + 10 = 36
           A1.B0 = 2+2+0+3 = 7  -> 2*7 + 10 = 24
           A1.B1 = 6+0+0+6 = 12 -> 2*12 + 10 = 34
           A1.B2 = 2+1+0+3 = 6  -> 2*6 + 10 = 22
           s1 = 28 + 38 + 36 + 24 + 34 + 22 = 182 */
        if (s1 != 182 || s2 != 72 || touches != 12) {
          return 1;
        }
        return 0;
      }
      EOF

      # Compile all 3 C++17/20 TUs in one multi-TU wave and verify cross-TU STB_WEAK template deduplication!
      gpucc-clang-bridge -std=c++17 -Iinclude --stats \
        src/stage_one.cpp src/stage_two.cpp src/main.cpp \
        -o build/grad-cute-gemm-cpp17 2> build/dedup_cpp17.log
      grep -F "cross_tu_dedup_skipped=" build/dedup_cpp17.log
      ! grep -F "cross_tu_dedup_skipped=0" build/dedup_cpp17.log

      $CXX -std=c++20 -Iinclude --stats \
        src/stage_one.cpp src/stage_two.cpp src/main.cpp \
        -o build/grad-cute-gemm 2> build/dedup_cpp20.log
      runHook postBuild
    '';

    checkPhase = ''
      runHook preCheck
      ./build/grad-cute-gemm-cpp17
      ./build/grad-cute-gemm
      $READELF -h build/grad-cute-gemm | grep -F "${expectedElfMachine}"
      runHook postCheck
    '';

    installPhase = ''
      runHook preInstall
      install -Dm755 build/grad-cute-gemm "$out/bin/grad-cute-gemm"
      install -Dm644 build/dedup_cpp17.log "$out/share/gpucc-graduation/dedup_cpp17.log"
      install -Dm644 build/dedup_cpp20.log "$out/share/gpucc-graduation/dedup_cpp20.log"
      runHook postInstall
    '';
  };

  # 4. Single-Source `.cu` Templated CUDA Fatbin Graduation Derivation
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

      cat > src/templated_axpy.cu <<'EOF'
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
        return host_tile_verify<128>(4) == 512 ? 0 : 1;
      }
      EOF

      # Emit standalone PTX 8.0 AND full single-source host + embedded .nv_fatbin ELF64 executable!
      gpucc-clang-bridge --target=ptx --cuda-gpu-arch=sm_90 src/templated_axpy.cu -o build/templated_axpy.ptx
      grep -F ".version 8.0" build/templated_axpy.ptx
      grep -F ".target sm_90" build/templated_axpy.ptx
      grep -F "grad_axpy_kernel" build/templated_axpy.ptx

      $CXX -std=c++20 --cuda-gpu-arch=sm_90 src/templated_axpy.cu -o build/grad-cuda-fatbin
      runHook postBuild
    '';

    checkPhase = ''
      runHook preCheck
      ./build/grad-cuda-fatbin
      $READELF -h build/grad-cuda-fatbin | grep -F "${expectedElfMachine}"
      $READELF -S build/grad-cuda-fatbin | grep -F ".nv_fatbin"
      $READELF -S build/grad-cuda-fatbin | grep -F ".nvFatBinSegment"
      ${lib.optionalString (enableCudaTools && cudaPackages != null && (cudaPackages ? cuda_cuobjdump)) ''
        cuobjdump -ptx -elf build/grad-cuda-fatbin | grep -F "grad_axpy_kernel"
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
    cmakeProbes
    c11MultiTu
    cuteCpp20Gemm
    cudaSingleSourceFatbin
  ];
  passthru = {
    inherit
      cmakeProbes
      c11MultiTu
      cuteCpp20Gemm
      cudaSingleSourceFatbin
      ;
  };
  meta = {
    description = "End-to-end Nix graduation test suite for gpucc-ng-stdenv (CMake probes, multi-TU C11, CuTe C++17/20 GEMM, single-source CUDA .cu fatbin)";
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
