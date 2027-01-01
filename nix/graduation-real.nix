# Reality check & shadow-compiler census of 100% native `gpuccNgStdenv` against real Nixpkgs packages.
#
# Build an individual direct package or non-failing shadow census (never part of default `checks`):
#
#   nix build --no-update-lock-file -L --cores 8 --max-jobs 1 "path:$PWD#graduation-real-zlib"
#   nix build --no-update-lock-file -L --cores 8 --max-jobs 1 "path:$PWD#graduation-real-census-zlib"
{
  lib,
  pkgs,
  gpucc-proto,
  checkedProto ? false,
}:

let
  proto = if checkedProto then gpucc-proto else gpucc-proto.override { doCheck = false; };

  cc = pkgs.callPackage ./gpucc-ng-cc.nix { gpucc-proto = proto; };

  stdenv = pkgs.callPackage ./gpucc-ng-stdenv.nix {
    gpucc-proto = proto;
    gpucc-ng-cc = cc;
  };

  hasLinuxRdma = pkgs.stdenv.hostPlatform.isLinux;
  hasCuda = hasLinuxRdma && pkgs ? cudaPackages;
  hasCudaUcc = hasCuda && (lib.functionArgs pkgs.ucc.override) ? enableCuda;

  # Align with `gpucc-ng`'s `NVCC_PERSONA_VERSION` (`13.5.37`, `__CUDACC_VER_MAJOR__=13`,
  # `__CUDACC_VER_MINOR__=5`) so CCCL's `_CCCL_CUDACC_EQUAL(CUDART_VERSION / 1000, ...)`
  # toolkit compatibility check passes on every CUDA 13.5 translation unit.
  cudaPackages = pkgs.cudaPackages_13_5 or pkgs.cudaPackages;

  hasCudaCutlass = hasCuda && cudaPackages ? cutlass;
  hasCudaNccl = hasCuda && cudaPackages ? nccl;
  hasCudaOpencv = hasCuda && (lib.functionArgs pkgs.opencv4.override) ? enableCuda;

  ccCuda = pkgs.callPackage ./gpucc-ng-cc.nix {
    gpucc-proto = proto;
    inherit cudaPackages;
    enableCudaTools = true;
  };

  stdenvCuda = pkgs.callPackage ./gpucc-ng-stdenv.nix {
    gpucc-proto = proto;
    gpucc-ng-cc = ccCuda;
  };

  # Preserve Nixpkgs `cudaPackages.backendStdenv` capability metadata (required by `nccl.nix`
  # and `_mkMetaBadPlatforms`) when substituting `stdenvCuda` or `pkgs.stdenv`.
  mkCudaBackendStdenv =
    baseCudaStdenv:
    if hasCuda && cudaPackages ? backendStdenv then
      lib.extendDerivation true {
        inherit (cudaPackages.backendStdenv)
          cudaCapabilities
          cudaForwardCompat
          defaultCudaCapabilities
          hasArchitectureSpecificCudaCapability
          hasFamilySpecificCudaCapability
          hasJetsonCudaCapability
          hostNixSystem
          hostRedistSystem
          nvccHostCCMatchesStdenvCC
          requestedArchitectureSpecificCudaCapabilities
          requestedFamilySpecificCudaCapabilities
          requestedJetsonCudaCapabilities
          supportedCudaCapabilities
          ;
      } baseCudaStdenv
    else
      baseCudaStdenv;

  cudaToolkitIncludeDirs = lib.optionals hasCuda (
    lib.optional (cudaPackages ? cuda_nvcc) "${lib.getInclude cudaPackages.cuda_nvcc}/include"
    ++ lib.optional (cudaPackages ? cuda_crt) "${lib.getInclude cudaPackages.cuda_crt}/include"
    ++ lib.optional (cudaPackages ? cuda_cudart) "${lib.getInclude cudaPackages.cuda_cudart}/include"
    ++ lib.optional (cudaPackages ? cccl) "${lib.getInclude cudaPackages.cccl}/include"
    ++ lib.optional (
      !(cudaPackages ? cccl) && (cudaPackages ? cuda_cccl)
    ) "${lib.getInclude cudaPackages.cuda_cccl}/include"
  );

  cudaToolkitLibDirs =
    lib.optionals (hasCuda && (cudaPackages ? cuda_cudart))
      (
        [ "${lib.getLib cudaPackages.cuda_cudart}/lib" ]
        ++ lib.optional (builtins.elem "stubs" (
          cudaPackages.cuda_cudart.outputs or [ ]
        )) "${lib.getOutput "stubs" cudaPackages.cuda_cudart}/lib/stubs"
      );

  # Clean-room CUDA toolkit package for direct `gpuccNgStdenv` graduation builds (`nativeCudaTools = true`):
  # - `bin/nvcc` delegates to `${ccCuda}/bin/nvcc` (`gpucc-ng` `nvcc` persona — NEVER NVIDIA's `cuda_nvcc/bin/nvcc`!).
  # - `cudafe++`, `cicc`, and `.nvcc-wrapped` are omitted completely so no build can ever invoke
  #   NVIDIA's proprietary CUDA C++ frontend or LLVM `cicc` middle-end!
  # - Exposes standard `targets/{sbsa-linux,x86_64-linux}/{include,lib}` symlinks and `GPUCC_CUDA_ROOT=$out`
  #   so CMake `FindCUDAToolkit.cmake` resolves existing `CUDA::cudart` `INTERFACE_INCLUDE_DIRECTORIES`.
  mkNativeCudaNvcc =
    effectiveCudaBackendStdenv:
    let
      realNvccBin = lib.getBin cudaPackages.cuda_nvcc;
      nativeSetupCudaHook =
        if cudaPackages ? setupCudaHook then
          cudaPackages.setupCudaHook.override { backendStdenv = effectiveCudaBackendStdenv; }
        else
          null;
    in
    pkgs.runCommand "gpucc-ng-cuda-nvcc-${proto.version}" { } ''
      mkdir -p "$out/bin" "$out/include" "$out/lib" "$out/nix-support" \
        "$out/targets/sbsa-linux" "$out/targets/x86_64-linux"
      cat > "$out/bin/nvcc" <<EOF
      #!${pkgs.runtimeShell}
      export GPUCC_CUDA_ROOT="\''${GPUCC_CUDA_ROOT:-$out}"
      exec "${ccCuda}/bin/nvcc" "\$@"
      EOF
      chmod 0755 "$out/bin/nvcc"
      for tool in ptxas nvlink fatbinary bin2c; do
        if [ -e "${realNvccBin}/bin/$tool" ]; then
          ln -s "${realNvccBin}/bin/$tool" "$out/bin/$tool"
        fi
      done
      for inc_dir in ${lib.escapeShellArgs cudaToolkitIncludeDirs}; do
        if [ -d "$inc_dir" ]; then
          for entry in "$inc_dir"/*; do
            ename="$(basename "$entry")"
            if [ -e "$entry" ] && [ ! -e "$out/include/$ename" ]; then
              ln -s "$entry" "$out/include/$ename"
            fi
          done
        fi
      done
      for lib_dir in ${lib.escapeShellArgs cudaToolkitLibDirs}; do
        if [ -d "$lib_dir" ]; then
          for entry in "$lib_dir"/*; do
            ename="$(basename "$entry")"
            if [ -e "$entry" ] && [ ! -e "$out/lib/$ename" ]; then
              ln -s "$entry" "$out/lib/$ename"
            fi
          done
        fi
      done
      ln -s lib "$out/lib64"
      for tdir in sbsa-linux x86_64-linux; do
        ln -s ../../include "$out/targets/$tdir/include"
        ln -s ../../lib "$out/targets/$tdir/lib"
      done
      if [ -e "${realNvccBin}/nvvm/libdevice" ]; then
        mkdir -p "$out/nvvm"
        ln -s "${realNvccBin}/nvvm/libdevice" "$out/nvvm/libdevice"
      fi
      echo "cuda_nvcc-out" > "$out/nix-support/include-in-cudatoolkit-root"
      ${lib.optionalString (nativeSetupCudaHook != null) ''
        echo "${nativeSetupCudaHook}" > "$out/nix-support/propagated-build-inputs"
      ''}
    '';

  cutlassRepresentativeKernels = lib.concatStringsSep "," [
    "cutlass_simt_sgemm_128x128_8x2_nn_align1"
    "cutlass_tensorop_s16816gemm_f16_256x128_32x3_nn_align8"
    "cutlass3x_sm90_tensorop_gemm_bf16_bf16_f32_f32_f32_128x128x64_2x1x1_0_nnn_align8"
    "cutlass3x_sm90_tensorop_gemm_bf16_bf16_f32_f32_f32_128x128x64_2x1x1_0_nnn_align8_warpspecialized_cooperative_epi_tma"
  ];

  opencvCoreModules = [
    "core"
    "flann"
    "imgproc"
    "ml"
    "photo"
    "video"
    "features2d"
    "calib3d"
    "objdetect"
  ];

  opencvCudaModules = [
    "core"
    "imgproc"
    "cudev"
    "cudaarithm"
    "cudafilters"
    "cudaimgproc"
    "cudawarping"
  ];

  mkTargets =
    {
      targetStdenv,
      cudaTargetStdenv ? targetStdenv,
      nativeCudaTools ? false,
    }:
    let
      effectiveCudaBackendStdenv = mkCudaBackendStdenv cudaTargetStdenv;
      nativeCudaNvcc =
        if nativeCudaTools && hasCuda then mkNativeCudaNvcc effectiveCudaBackendStdenv else null;
      effectiveCudaPackages =
        cudaPackages
        // {
          backendStdenv = effectiveCudaBackendStdenv;
        }
        // lib.optionalAttrs (nativeCudaNvcc != null) {
          cuda_nvcc = nativeCudaNvcc;
        }
        // lib.optionalAttrs (nativeCudaTools && hasCuda && cudaPackages ? setupCudaHook) {
          setupCudaHook = cudaPackages.setupCudaHook.override {
            backendStdenv = effectiveCudaBackendStdenv;
          };
        };
    in
    {
      zlib = pkgs.zlib.override { stdenv = targetStdenv; };
      lz4 = pkgs.lz4.override { stdenv = targetStdenv; };
      bzip2 = pkgs.bzip2.override { stdenv = targetStdenv; };
      xz = pkgs.xz.override { stdenv = targetStdenv; };
      zstd = pkgs.zstd.override { stdenv = targetStdenv; };
      zstd-c = pkgs.zstd.override {
        stdenv = targetStdenv;
        buildContrib = false;
      };
      numactl = pkgs.numactl.override { stdenv = targetStdenv; };

      # Rung 3c OpenCV 4 (self-contained CPU C++17 core, universal SIMD intrinsics & multi-ISA dispatch).
      opencv4 =
        (pkgs.opencv4.override {
          stdenv = targetStdenv;
          enableContrib = false;
          enableCuda = false;
          enableLto = false;
          runAccuracyTests = false;
          runPerformanceTests = false;
          enableDocs = false;
          enablePython = false;
          enableGtk3 = false;
          enableVtk = false;
          enableFfmpeg = false;
          enableGStreamer = false;
          enableTesseract = false;
          enableTbb = false;
          enableOvis = false;
          enableGPhoto2 = false;
          enableDC1394 = false;
          enableVA = false;
          enableEXR = false;
          enableJPEG2000 = false;
          enableJpegXL = false;
          enableWebP = false;
          enableTIFF = false;
          enableJPEG = false;
          enablePNG = false;
          enableBlas = false;
          enableEigen = false;
          enableIpp = false;
          enabledModules = opencvCoreModules;
        }).overrideAttrs
          (old: {
            preConfigure = "";
            buildInputs = [ pkgs.zlib ];
            cmakeFlags =
              (builtins.filter (
                f:
                !(lib.hasPrefix "-DWITH_PROTOBUF" f)
                && !(lib.hasPrefix "-DPROTOBUF_UPDATE_FILES" f)
                && !(lib.hasPrefix "-DOPENCL_LIBRARY" f)
              ) (old.cmakeFlags or [ ]))
              ++ [
                (lib.cmakeBool "WITH_PROTOBUF" false)
                (lib.cmakeBool "WITH_OPENCL" false)
                (lib.cmakeBool "WITH_ITT" false)
              ];
          });
    }
    // lib.optionalAttrs hasLinuxRdma {
      # Rung 1 pure-C OpenUCX (`--disable-perftest` drops the 2 C++ files in `src/tools/perf`).
      ucx =
        (pkgs.ucx.override {
          stdenv = targetStdenv;
          enableCuda = false;
          enableRocm = false;
          withGdrcopy = false;
        }).overrideAttrs
          (old: {
            configureFlags = (old.configureFlags or [ ]) ++ [ "--disable-perftest" ];
          });

      # Rung 1 pure-C OpenUCC (`enableCuda = false`).
      ucc = pkgs.ucc.override {
        stdenv = targetStdenv;
        enableCuda = false;
        enableNccl = false;
      };
    }
    // lib.optionalAttrs hasCudaUcc {
      # Rung 2 OpenUCC (`enableCuda = true`, 232 `.c` + 9 `.cu`, without Rung 3b NCCL).
      # Note `pkgs.ucc` selects `cudaPackages.backendStdenv` when `enableCuda = true`.
      ucc-cuda =
        (pkgs.ucc.override {
          stdenv = effectiveCudaBackendStdenv;
          cudaPackages = effectiveCudaPackages;
          enableCuda = true;
          enableNccl = false;
        }).overrideAttrs
          (
            old:
            lib.optionalAttrs nativeCudaTools {
              dontSetupCUDAToolkitCompilers = true;
              env = (old.env or { }) // {
                NVCC = "${ccCuda}/bin/nvcc";
              };
              makeFlags = (old.makeFlags or [ ]) ++ [ "NVCC=${ccCuda}/bin/nvcc" ];
            }
          );
    }
    // lib.optionalAttrs hasCudaCutlass {
      # Rung 3a NVIDIA CUTLASS 4.x (C++17 + heavy CUTLASS 2.x & 3.x CuTe SM80/SM90a CUDA templates).
      # Upstream Nixpkgs `cutlass` disables tools/library/examples by default (header-copy-only);
      # here we enable `CUTLASS_ENABLE_TOOLS`, `CUTLASS_ENABLE_LIBRARY`, and `CUTLASS_ENABLE_PROFILER`
      # across representative CUTLASS 2.x SIMT/TensorOp and CUTLASS 3.x CuTe Hopper TMA/WGMMA kernels.
      cutlass =
        (cudaPackages.cutlass.override (
          {
            backendStdenv = effectiveCudaBackendStdenv;
            pythonSupport = false;
          }
          // lib.optionalAttrs (nativeCudaNvcc != null) {
            cuda_nvcc = nativeCudaNvcc;
          }
        )).overrideAttrs
          (
            old:
            {
              cmakeFlags =
                (builtins.filter (
                  f:
                  !(lib.hasPrefix "-DCUTLASS_NVCC_ARCHS" f)
                  && !(lib.hasPrefix "-DCUTLASS_ENABLE_TOOLS" f)
                  && !(lib.hasPrefix "-DCUTLASS_ENABLE_LIBRARY" f)
                ) (old.cmakeFlags or [ ]))
                ++ [
                  (lib.cmakeFeature "CUTLASS_NVCC_ARCHS" "80;90a")
                  (lib.cmakeBool "CUTLASS_ENABLE_TOOLS" true)
                  (lib.cmakeBool "CUTLASS_ENABLE_LIBRARY" true)
                  (lib.cmakeBool "CUTLASS_ENABLE_PROFILER" true)
                  (lib.cmakeFeature "CUTLASS_LIBRARY_OPERATIONS" "gemm")
                  (lib.cmakeFeature "CUTLASS_LIBRARY_KERNELS" cutlassRepresentativeKernels)
                ]
                ++ lib.optionals nativeCudaTools [
                  (lib.cmakeFeature "CMAKE_CUDA_COMPILER" "${ccCuda}/bin/nvcc")
                  (lib.cmakeFeature "CUDAToolkit_NVCC_EXECUTABLE" "${ccCuda}/bin/nvcc")
                  (lib.cmakeFeature "CMAKE_CUDA_HOST_COMPILER" "${ccCuda}/bin/g++")
                  (lib.cmakeFeature "CUDA_HOST_COMPILER" "${ccCuda}/bin/g++")
                ];
            }
            // lib.optionalAttrs nativeCudaTools {
              dontSetupCUDAToolkitCompilers = true;
            }
          );
    }
    // lib.optionalAttrs hasCudaNccl {
      # Rung 3b NVIDIA NCCL 2.x (C++17 host runtime + multi-TU `-dc`/`-dw` relocatable CUDA collectives).
      nccl =
        (cudaPackages.nccl.override (
          {
            backendStdenv = effectiveCudaBackendStdenv;
            withGdrcopy = false;
          }
          // lib.optionalAttrs (nativeCudaNvcc != null) {
            cuda_nvcc = nativeCudaNvcc;
          }
        )).overrideAttrs
          (
            old:
            {
              makeFlags =
                (builtins.filter (f: !(lib.hasPrefix "NVCC_GENCODE=" f)) (old.makeFlags or [ ]))
                ++ [
                  "NVCC_GENCODE=-gencode=arch=compute_80,code=sm_80 -gencode=arch=compute_90,code=sm_90"
                ]
                ++ lib.optionals nativeCudaTools [
                  "NVCC=${ccCuda}/bin/nvcc"
                ];
            }
            // lib.optionalAttrs nativeCudaTools {
              dontSetupCUDAToolkitCompilers = true;
              disallowedRequisites =
                (old.disallowedRequisites or [ ])
                ++ lib.optional (cudaPackages ? cuda_nvcc) (lib.getBin cudaPackages.cuda_nvcc);
            }
          );
    }
    // lib.optionalAttrs hasCudaOpencv {
      # Rung 3c (CUDA variant) OpenCV 4 (`core`, `imgproc`, `cudev`, `cudaarithm`, `cudafilters`,
      # `cudaimgproc`, `cudawarping` exercising C++17 + Thrust/NPP/CUDA `.cu` device kernels).
      opencv4-cuda =
        (pkgs.opencv4.override {
          stdenv = effectiveCudaBackendStdenv;
          cudaPackages = effectiveCudaPackages;
          enableContrib = true;
          enableCuda = true;
          enableCublas = false;
          enableCufft = false;
          enableCudnn = false;
          enableLto = false;
          runAccuracyTests = false;
          runPerformanceTests = false;
          enableDocs = false;
          enablePython = false;
          enableGtk3 = false;
          enableVtk = false;
          enableFfmpeg = false;
          enableGStreamer = false;
          enableTesseract = false;
          enableTbb = false;
          enableOvis = false;
          enableGPhoto2 = false;
          enableDC1394 = false;
          enableVA = false;
          enableEXR = false;
          enableJPEG2000 = false;
          enableJpegXL = false;
          enableWebP = false;
          enableTIFF = false;
          enableJPEG = false;
          enablePNG = false;
          enableBlas = false;
          enableEigen = false;
          enableIpp = false;
          enabledModules = opencvCudaModules;
        }).overrideAttrs
          (
            old:
            {
              preConfigure = ''
                cmakeFlagsArray+=("-DOPENCV_EXTRA_MODULES_PATH=$NIX_BUILD_TOP/${old.src.name}/opencv_contrib")
              '';
              buildInputs = [
                pkgs.zlib
                cudaPackages.cuda_cudart
                (cudaPackages.cccl or cudaPackages.cuda_cccl)
                cudaPackages.libnpp
                pkgs.nvidia-optical-flow-sdk
              ];
              cmakeFlags =
                (builtins.filter (
                  f:
                  !(lib.hasPrefix "-DWITH_PROTOBUF" f)
                  && !(lib.hasPrefix "-DPROTOBUF_UPDATE_FILES" f)
                  && !(lib.hasPrefix "-DOPENCL_LIBRARY" f)
                  && !(lib.hasPrefix "-DCUDA_ARCH_BIN" f)
                  && !(lib.hasPrefix "-DCUDA_ARCH_PTX" f)
                ) (old.cmakeFlags or [ ]))
                ++ [
                  (lib.cmakeBool "WITH_PROTOBUF" false)
                  (lib.cmakeBool "WITH_OPENCL" false)
                  (lib.cmakeBool "WITH_ITT" false)
                  (lib.cmakeFeature "CUDA_ARCH_BIN" "80;90")
                  (lib.cmakeFeature "CUDA_ARCH_PTX" "90")
                ]
                ++ lib.optionals (nativeCudaTools && nativeCudaNvcc != null) [
                  (lib.cmakeFeature "CUDA_TOOLKIT_ROOT_DIR" "${nativeCudaNvcc}")
                  (lib.cmakeFeature "CMAKE_CUDA_COMPILER" "${ccCuda}/bin/nvcc")
                  (lib.cmakeFeature "CUDA_NVCC_EXECUTABLE" "${ccCuda}/bin/nvcc")
                  (lib.cmakeFeature "CMAKE_CUDA_HOST_COMPILER" "${ccCuda}/bin/g++")
                  (lib.cmakeFeature "CUDA_HOST_COMPILER" "${ccCuda}/bin/g++")
                ];
            }
            // lib.optionalAttrs nativeCudaTools {
              dontSetupCUDAToolkitCompilers = true;
            }
          );
    };

  targets = mkTargets {
    targetStdenv = stdenv;
    cudaTargetStdenv = stdenvCuda;
    nativeCudaTools = true;
  };

  shadowDriverScript = pkgs.writeText "gpucc-graduation-shadow-driver.sh" ''
    real="$GPUCC_SHADOW_REAL"
    if [ "''${GPUCC_SHADOW_ACTIVE:-0}" = "1" ]; then
      exec "$real" "$@"
    fi
    log="''${GPUCC_SHADOW_LOG:-''${NIX_BUILD_TOP:-/tmp}/gpucc-shadow.tsv}"
    cu="$GPUCC_SHADOW_COREUTILS/bin"

    shadow=1
    has_c=0
    real_out=""
    sources=()
    sargs=()
    is_nvcc=0
    lang="c"
    case "$GPUCC_SHADOW_NAME" in
      nvcc | *nvcc)
        is_nvcc=1
        lang="c++"
        ;;
      *++)
        lang="c++"
        ;;
    esac

    n=$#
    i=1
    while [ "$i" -le "$n" ]; do
      a="''${!i}"
      case "$a" in
        -E | -S | -M | -MM | -fsyntax-only | @* | -) shadow=0 ;;
        -V | --version | -h | --help | -dryrun | --dryrun | __cmake_determine_cuda) shadow=0 ;;
        -dlink | --device-link | -lib | --lib | -ptx | --ptx | -cubin | --cubin | -fatbin | --fatbin | -run | --run) shadow=0 ;;
        --generate-dependencies | --generate-nonsystem-dependencies) shadow=0 ;;
        */tmpxft_*.cudafe1.* | */bin/crt/link.stub | -D__CUDA_INCLUDE_COMPILER_INTERNAL_HEADERS__)
          if [ "$is_nvcc" -eq 0 ]; then shadow=0; fi
          sargs+=("$a")
          ;;
        -c | --compile) has_c=1 ;;
        -dc | --device-c | -dw | --device-w)
          has_c=1
          sargs+=("$a")
          ;;
        -optf | --options-file | -ccbin | --compiler-bindir | -include | -imacros | -isystem | -iquote | -idirafter | --include-path | --system-include | -I | -D | -U | -B | -L | --define-macro | --undefine-macro | -isysroot | --param | -Xcompiler | --compiler-options | -Xptxas | --ptxas-options | -Xfatbin | --fatbin-options | -Xlinker | --linker-options | -Xcudafe | -Xcicc | -Xnvlink | --keep-dir | -keep-dir | -arch | --gpu-architecture | -code | --gpu-code | -gencode | --generate-code | --threads | -t | --split-compile | -split-compile | -rdc | --relocatable-device-code | --diag-suppress | -diag-suppress)
          i=$((i + 1))
          sargs+=("$a" "''${!i}")
          ;;
        -optf=* | --options-file=* | -objtemp)
          sargs+=("$a")
          ;;
        -o | --output-file)
          i=$((i + 1))
          real_out="''${!i}"
          ;;
        --output-file=*)
          real_out="''${a#*=}"
          ;;
        -o?*)
          real_out="''${a#-o}"
          ;;
        -MF | -MT | -MQ | --dependency-output) i=$((i + 1)) ;;
        --dependency-output=* | -MF* | -MT* | -MQ*) ;;
        -MD | -MMD | -MP | --generate-dependencies-with-compile | --generate-nonsystem-dependencies-with-compile) ;;
        -x)
          i=$((i + 1))
          sargs+=("$a" "''${!i}")
          case "''${!i}" in
            cu) lang="cuda" ;;
            c++*) lang="c++" ;;
            c) lang="c" ;;
            assembler*) lang="asm" ;;
            *) shadow=0 ;;
          esac
          ;;
        *.cu)
          sources+=("$a")
          sargs+=("$a")
          lang="cuda"
          ;;
        *.c)
          sources+=("$a")
          sargs+=("$a")
          if [ "$is_nvcc" -eq 0 ] && [ "$lang" != "c++" ]; then lang="c"; fi
          ;;
        *.cc | *.cpp | *.cxx | *.C | *.c++)
          sources+=("$a")
          sargs+=("$a")
          if [ "$is_nvcc" -eq 0 ]; then lang="c++"; fi
          ;;
        *.S | *.s)
          sources+=("$a")
          sargs+=("$a")
          lang="asm"
          ;;
        *) sargs+=("$a") ;;
      esac
      i=$((i + 1))
    done

    if [ "$shadow" -eq 0 ] || [ "''${#sources[@]}" -ne 1 ]; then
      GPUCC_SHADOW_ACTIVE=1 exec "$real" "$@"
    fi

    src="''${sources[0]}"
    tmp="$("$cu/mktemp" -d "''${TMPDIR:-/tmp}/gpucc-shadow.XXXXXXXX")"
    "$cu/timeout" "''${GPUCC_SHADOW_TIMEOUT_SECS:-120}" "$GPUCC_SHADOW_CC" "''${sargs[@]}" -c -o "$tmp/shadow.o" \
      > /dev/null 2> "$tmp/err"
    shadow_rc=$?

    GPUCC_SHADOW_ACTIVE=1 "$real" "$@" 2> "$tmp/real.err"
    real_rc=$?
    "$cu/cat" "$tmp/real.err" >&2

    kind="tu"
    case "$PWD/$src" in
      *conftest* | *CMakeScratch* | *CMakeTmp* | *CompilerId* | *ztest* | *TryCompile* | *CheckFunctionExists* | *CheckIncludeFile* | *cmake/checks/* | *empty.cu) kind="probe" ;;
    esac

    detail=""
    if [ "$real_rc" -eq 0 ]; then
      if [ "$shadow_rc" -eq 0 ] && [ ! -s "$tmp/shadow.o" ]; then
        verdict="no-output"
        detail="exit 0, but no object file was written"
      elif [ "$shadow_rc" -eq 0 ]; then
        verdict="ok"
        if [ "$has_c" -eq 1 ]; then
          if [ -z "$real_out" ]; then
            real_out="''${src##*/}"
            real_out="''${real_out%.*}.o"
          fi
          if [ -f "$real_out" ] && [ -f "$tmp/shadow.o" ]; then
            "$GPUCC_SHADOW_NM" -g --defined-only "$real_out" 2> /dev/null | "$cu/cut" -d' ' -f3 | "$cu/sort" -u > "$tmp/real.syms"
            "$GPUCC_SHADOW_NM" -g --defined-only "$tmp/shadow.o" 2> /dev/null | "$cu/cut" -d' ' -f3 | "$cu/sort" -u > "$tmp/shadow.syms"
            missing="$("$cu/comm" -23 "$tmp/real.syms" "$tmp/shadow.syms")"
            if [ -n "$missing" ]; then
              verdict="missing-symbols"
              count="$(printf '%s\n' "$missing" | "$cu/wc" -l)"
              detail="$count of $("$cu/wc" -l < "$tmp/real.syms") global symbols missing, e.g. $(printf '%s\n' "$missing" | "$cu/head" -n 3 | "$cu/tr" '\n' ' ')"
            fi
          fi
        fi
      elif [ "$shadow_rc" -eq 124 ]; then
        verdict="timeout"
      else
        verdict="fail"
      fi
    else
      if [ "$shadow_rc" -eq 0 ] && [ "$has_c" -eq 0 ]; then
        verdict="uncompared"
      elif [ "$shadow_rc" -eq 0 ]; then
        verdict="accepts-invalid"
        detail="stock compiler: $("$GPUCC_SHADOW_SED" -n -e '/\(error\|fatal\)/{' -e 's/^[^ ]*: \(fatal \)\?error: //' -e 's/^nvcc fatal[[:space:]]*: //' \
          -e 's|/nix/store/[a-z0-9]\{32\}-|/nix/store/…-|g' -e 'p;q' -e '}' "$tmp/real.err" | "$cu/cut" -c1-200)"
      else
        verdict="agree-fail"
      fi
    fi

    if [ "$verdict" = "fail" ]; then
      detail="$("$GPUCC_SHADOW_SED" -n -e '/error/{' \
        -e 's/^[a-z0-9+._-]*: error: //' \
        -e 's/^\([a-z -]*error\) in `[^`]*`: /\1: /' \
        -e 's|/nix/store/[a-z0-9]\{32\}-|/nix/store/…-|g' \
        -e 'p;q' -e '}' "$tmp/err" | "$cu/cut" -c1-240)"
      [ -n "$detail" ] || detail="(exit $shadow_rc, no diagnostic)"
    fi

    clean_src="$(printf '%s' "$src" | "$GPUCC_SHADOW_SED" 's|/nix/store/[a-z0-9]\{32\}-|/nix/store/…-|g')"
    clean_cwd="$(printf '%s' "''${PWD#"''${NIX_BUILD_TOP:-}"}" | "$GPUCC_SHADOW_SED" 's|/nix/store/[a-z0-9]\{32\}-|/nix/store/…-|g')"
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$verdict" "$kind" "$lang" "$clean_src" "$detail" "$clean_cwd" >> "$log"
    "$cu/rm" -rf "$tmp"
    exit "$real_rc"
  '';

  shadowSummaryAwk = pkgs.writeText "gpucc-graduation-shadow-summary.awk" ''
    BEGIN {
      FS = "\t"
      OFS = "\t"
    }

    FNR == 1 {
      pkg = FILENAME
      sub(/^.*\//, "", pkg)
      sub(/\.tsv$/, "", pkg)
      if (!(pkg in seen_pkg)) {
        seen_pkg[pkg] = 1
        pkgs[++npkgs] = pkg
      }
    }

    NF >= 4 {
      verdict = $1
      kind = $2
      lang = $3
      src = $4
      detail = $5
      cwd = $6

      if (kind == "tu") {
        key = pkg SUBSEP cwd SUBSEP src SUBSEP verdict SUBSEP (verdict == "fail" ? detail : "")
        if (key in dedup) next
        dedup[key] = 1
      }

      total[pkg, kind]++
      count[pkg, kind, verdict]++
      if (verdict != "agree-fail" && verdict != "accepts-invalid" && verdict != "uncompared") {
        bylang[pkg, lang]++
        if (verdict == "ok") oklang[pkg, lang]++
      }

      if (verdict == "fail" || verdict == "timeout" || verdict == "no-output" || verdict == "missing-symbols") {
        class = detail
        if (verdict == "timeout") class = "(gpucc timed out)"
        if (verdict == "no-output") class = "exit 0 without writing an object (" lang " input)"
        if (verdict == "missing-symbols") class = "accepted, but global symbols stock compiler defines are missing from the object"

        if (!((kind, class) in class_seen)) {
          class_seen[kind, class] = 1
          classes[kind, ++nclass[kind]] = class
        }
        hits[kind, class, pkg]++
        hits_total[kind, class]++
        if (!((kind, class, pkg) in example)) example[kind, class, pkg] = src (verdict == "missing-symbols" ? "  [" detail "]" : "")
      }
      if (verdict == "accepts-invalid") {
        invalid[pkg] = invalid[pkg] "\n      " src "  [" detail "]"
        ninvalid[pkg]++
      }
    }

    function pct(a, b) {
      return b ? sprintf("%d/%d (%.0f%%)", a, b, 100 * a / b) : "0/0"
    }

    function report_kind(kind, title,    i, j, c, p, n, order, tmp, valid) {
      printf "\n== %s ==\n", title
      for (i = 1; i <= npkgs; i++) {
        p = pkgs[i]
        if (!total[p, kind]) {
          printf "%-14s (none)\n", p
          continue
        }
        valid = total[p, kind] - count[p, kind, "agree-fail"] - count[p, kind, "accepts-invalid"] - count[p, kind, "uncompared"]
        printf "%-14s compiles=%-4d stock-accepts=%-4d ok=%-14s missing-symbols=%-3d fail=%-4d no-output=%d timeout=%d | stock-rejects: accepts-invalid=%d agree-fail=%d uncompared=%d\n", \
          p, total[p, kind], valid, pct(count[p, kind, "ok"], valid), \
          count[p, kind, "missing-symbols"], count[p, kind, "fail"], count[p, kind, "no-output"], count[p, kind, "timeout"], \
          count[p, kind, "accepts-invalid"], count[p, kind, "agree-fail"], count[p, kind, "uncompared"]
      }

      n = nclass[kind]
      for (i = 1; i <= n; i++) {
        c = classes[kind, i]
        npk[c] = 0
        for (j = 1; j <= npkgs; j++) if (hits[kind, c, pkgs[j]]) npk[c]++
        order[i] = c
      }
      for (i = 1; i <= n; i++)
        for (j = i + 1; j <= n; j++)
          if (npk[order[j]] > npk[order[i]] || (npk[order[j]] == npk[order[i]] && hits_total[kind, order[j]] > hits_total[kind, order[i]])) {
            tmp = order[i]; order[i] = order[j]; order[j] = tmp
          }

      printf "\n-- %s: gpucc-ng failure classes, ranked by packages hit (then compiles hit) --\n", title
      for (i = 1; i <= n; i++) {
        c = order[i]
        printf "%2d. [%d pkg, %d compiles] %s\n", i, npk[c], hits_total[kind, c], c
        for (j = 1; j <= npkgs; j++) {
          p = pkgs[j]
          if (hits[kind, c, p]) printf "      %-14s %4d   e.g. %s\n", p, hits[kind, c, p], example[kind, c, p]
        }
      }
    }

    END {
      printf "== stock-accepted compiles gpucc-ng also accepts with a symbol-complete object, by language ==\n"
      for (i = 1; i <= npkgs; i++) {
        p = pkgs[i]
        printf "%-14s c %-16s c++ %-16s cuda %-16s asm %s\n", \
          p, pct(oklang[p, "c"], bylang[p, "c"]), pct(oklang[p, "c++"], bylang[p, "c++"]), \
          pct(oklang[p, "cuda"], bylang[p, "cuda"]), pct(oklang[p, "asm"], bylang[p, "asm"])
      }
      report_kind("tu", "package translation units")
      report_kind("probe", "configure / CMake probes")
      any_inv = 0
      for (i = 1; i <= npkgs; i++) if (ninvalid[pkgs[i]]) any_inv = 1
      if (any_inv) {
        printf "\n== compiles gpucc-ng accepts although the stock compiler rejects them ==\n"
        for (i = 1; i <= npkgs; i++) {
          p = pkgs[i]
          if (ninvalid[p]) printf "%-14s %d%s\n", p, ninvalid[p], invalid[p]
        }
      }
    }
  '';

  mkShadowCC =
    {
      realCC,
      withCuda ? false,
    }:
    let
      shadowGpucc = if withCuda then ccCuda else cc;
      realNvccPkg =
        if withCuda && cudaPackages ? cuda_nvcc then lib.getBin cudaPackages.cuda_nvcc else null;
    in
    pkgs.runCommand "gpucc-ng-shadow-cc-${proto.version}" { } ''
            mkdir -p "$out/bin"
            for name in gcc cc g++ c++; do
              cat > "$out/bin/$name" <<EOF
      #!${pkgs.runtimeShell}
      export GPUCC_SHADOW_NAME=$name
      export GPUCC_SHADOW_REAL=${realCC}/bin/$name
      export GPUCC_SHADOW_CC=${shadowGpucc}/bin/$name
      export GPUCC_SHADOW_NM=${realCC.bintools}/bin/nm
      export GPUCC_SHADOW_COREUTILS=${pkgs.coreutils}
      export GPUCC_SHADOW_SED=${pkgs.gnused}/bin/sed
      source ${shadowDriverScript}
      EOF
              chmod 0755 "$out/bin/$name"
            done
            ${lib.optionalString (realNvccPkg != null) ''
                      mkdir -p "$out/include"
                      for inc_dir in ${lib.escapeShellArgs cudaToolkitIncludeDirs}; do
                        if [ -d "$inc_dir" ]; then
                          for entry in "$inc_dir"/*; do
                            ename="$(basename "$entry")"
                            if [ ! -e "$out/include/$ename" ]; then
                              ln -s "$entry" "$out/include/$ename"
                            fi
                          done
                        fi
                      done
                      if [ -e "${realNvccPkg}/nvvm" ]; then
                        ln -s "${realNvccPkg}/nvvm" "$out/nvvm"
                      fi
                      for tool in "${realNvccPkg}"/bin/*; do
                        tname="$(basename "$tool")"
                        case "$tname" in
                          nvcc | .nvcc-wrapped) ;;
                          *) ln -s "$tool" "$out/bin/$tname" ;;
                        esac
                      done
                      cat > "$out/bin/nvcc" <<EOF
              #!${pkgs.runtimeShell}
              export GPUCC_SHADOW_NAME=nvcc
              export GPUCC_SHADOW_REAL=${realNvccPkg}/bin/nvcc
              export GPUCC_SHADOW_CC=${ccCuda}/bin/nvcc
              export GPUCC_SHADOW_NM=${realCC.bintools}/bin/nm
              export GPUCC_SHADOW_COREUTILS=${pkgs.coreutils}
              export GPUCC_SHADOW_SED=${pkgs.gnused}/bin/sed
              source ${shadowDriverScript}
              EOF
                      chmod 0755 "$out/bin/nvcc"
            ''}
    '';

  shadowCC = mkShadowCC {
    realCC = pkgs.stdenv.cc;
    withCuda = hasCuda;
  };

  isCudaTargetName =
    name:
    builtins.elem name [
      "ucc-cuda"
      "cutlass"
      "nccl"
      "opencv4-cuda"
    ];

  isCmakeCudaTargetName =
    name:
    builtins.elem name [
      "cutlass"
      "opencv4-cuda"
    ];

  isMakeCudaTargetName =
    name:
    builtins.elem name [
      "ucc-cuda"
      "nccl"
    ];

  census =
    lib.mapAttrs
      (
        name: drv:
        let
          withCuda = hasCuda && isCudaTargetName name;
          drvShadowCC = mkShadowCC {
            realCC = drv.stdenv.cc;
            inherit withCuda;
          };
        in
        drv.overrideAttrs (
          old:
          {
            postUnpack = (old.postUnpack or "") + ''
              export PATH="${drvShadowCC}/bin:$PATH"
              ${lib.optionalString withCuda ''export CUDACXX="${drvShadowCC}/bin/nvcc"''}
              export GPUCC_SHADOW_LOG="$NIX_BUILD_TOP/gpucc-shadow.tsv"
              : > "$GPUCC_SHADOW_LOG"
            '';
            postPhases = (old.postPhases or [ ]) ++ [ "gpuccShadowCollectPhase" ];
            gpuccShadowCollectPhase = ''
              mkdir -p "$out/share/gpucc-shadow"
              ${pkgs.gnused}/bin/sed 's|/nix/store/[a-z0-9]\{32\}-|/nix/store/…-|g' \
                "$GPUCC_SHADOW_LOG" > "$out/share/gpucc-shadow/census.tsv"
              cp "$out/share/gpucc-shadow/census.tsv" "$NIX_BUILD_TOP/${name}.tsv"
              ${pkgs.gawk}/bin/gawk -f ${shadowSummaryAwk} "$NIX_BUILD_TOP/${name}.tsv" \
                | tee "$out/share/gpucc-shadow/summary.txt"
            '';
          }
          // lib.optionalAttrs (withCuda && isMakeCudaTargetName name) {
            env = (old.env or { }) // {
              NVCC = "${drvShadowCC}/bin/nvcc";
            };
            makeFlags = (old.makeFlags or [ ]) ++ [ "NVCC=${drvShadowCC}/bin/nvcc" ];
          }
          // lib.optionalAttrs (withCuda && isCmakeCudaTargetName name) {
            cmakeFlags =
              (old.cmakeFlags or [ ])
              ++ [
                (lib.cmakeFeature "CMAKE_CUDA_COMPILER" "${drvShadowCC}/bin/nvcc")
                (lib.cmakeFeature "CUDA_NVCC_EXECUTABLE" "${drvShadowCC}/bin/nvcc")
              ]
              ++ lib.optional (name == "opencv4-cuda") (
                lib.cmakeFeature "CUDA_TOOLKIT_ROOT_DIR" "${drvShadowCC}"
              );
          }
        )
      )
      (mkTargets {
        targetStdenv = pkgs.stdenv;
        cudaTargetStdenv =
          if hasCuda && cudaPackages ? backendStdenv then cudaPackages.backendStdenv else pkgs.stdenv;
        nativeCudaTools = false;
      });

  order = [
    "zlib"
    "lz4"
    "bzip2"
    "xz"
    "zstd"
    "zstd-c"
    "numactl"
  ]
  ++ lib.optionals hasLinuxRdma [
    "ucx"
    "ucc"
  ]
  ++ lib.optional hasCudaUcc "ucc-cuda"
  ++ lib.optional hasCudaCutlass "cutlass"
  ++ lib.optional hasCudaNccl "nccl"
  ++ [ "opencv4" ]
  ++ lib.optional hasCudaOpencv "opencv4-cuda";
in
assert lib.attrNames targets == lib.sort lib.lessThan order;
targets
// {
  inherit
    cc
    ccCuda
    stdenv
    stdenvCuda
    proto
    order
    shadowCC
    census
    ;
}
