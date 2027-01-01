{
  description = "gpucc — GPU-resident C99/GNU-C compiler, Nix cc-wrapper, stdenv, and next-gen multi-target C/C++/CUDA algebraic toolchain";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
  };

  outputs =
    { self, nixpkgs }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      forAllSystems = nixpkgs.lib.genAttrs systems;

      mkPkgs =
        system:
        import nixpkgs {
          inherit system;
          config.allowUnfreePredicate =
            pkg:
            builtins.elem (nixpkgs.lib.getName pkg) [
              "cuda_nvcc"
              "cuda_cudart"
              "cuda_cuobjdump"
              "cuda_crt"
              "cuda_cccl"
              "cuda_nvml_dev"
              "cuda_nvrtc"
              "cccl"
              "libnvvm"
              "libcurand"
              "libcublas"
              "libcufft"
              "libnpp"
              "nvidia-optical-flow-sdk"
            ];
          overlays = [ self.overlays.default ];
        };
    in
    {
      overlays.default = final: prev: rec {
        gpucc-client = final.callPackage ./nix/gpucc-client.nix { };

        gpucc = final.callPackage ./nix/gpucc.nix {
          cudaPackages = final.cudaPackages_13_4 or final.cudaPackages;
          inherit gpucc-client;
        };

        gpucc-cc = final.callPackage ./nix/cc-wrapper.nix {
          inherit gpucc gpucc-client;
        };

        gpuccStdenv = final.callPackage ./nix/stdenv.nix {
          inherit gpucc gpucc-cc;
        };

        gpucc-stdenv = gpuccStdenv;

        gpucc-test-pkg = final.callPackage ./nix/test-pkg.nix {
          inherit gpucc-stdenv;
          useGpu = false;
        };

        gpucc-gpu-test-pkg = final.callPackage ./nix/test-pkg.nix {
          inherit gpucc-stdenv;
          useGpu = true;
        };

        # Next-gen 100% libre FOSS (`MIT OR Apache-2.0`) Rust 2024 unified workspace (`./proto`):
        # Builds `gpucc-ng`, `gpucc-ir`, `gpucc-ld`, and `gpucc-vk` with zero external crate
        # dependencies and runs all 64 algebraic, linker, driver, and Mesa `lavapipe` Vulkan 1.4
        # SPIR-V tests inside the pure Nix sandbox.
        gpucc-proto = final.callPackage ./nix/gpucc-proto.nix { };

        gpucc-ng =
          final.runCommand "gpucc-ng-${gpucc-proto.version}"
            {
              meta = gpucc-proto.meta // {
                mainProgram = "gpucc-ng";
              };
            }
            ''
              mkdir -p $out/bin
              ln -s ${gpucc-proto}/bin/gpucc-ng $out/bin/gpucc-ng
            '';

        gpucc-ir =
          final.runCommand "gpucc-ir-${gpucc-proto.version}"
            {
              meta = gpucc-proto.meta // {
                mainProgram = "gpucc-ir";
              };
            }
            ''
              mkdir -p $out/bin
              ln -s ${gpucc-proto}/bin/gpucc-ir $out/bin/gpucc-ir
            '';

        gpucc-ld =
          final.runCommand "gpucc-ld-${gpucc-proto.version}"
            {
              meta = gpucc-proto.meta // {
                mainProgram = "gpucc-ld";
              };
            }
            ''
              mkdir -p $out/bin
              ln -s ${gpucc-proto}/bin/gpucc-ld $out/bin/gpucc-ld
            '';

        gpucc-vk =
          final.runCommand "gpucc-vk-${gpucc-proto.version}"
            {
              meta = gpucc-proto.meta // {
                mainProgram = "gpucc-vk";
              };
            }
            ''
              mkdir -p $out/bin
              ln -s ${gpucc-proto}/bin/gpucc-vk $out/bin/gpucc-vk
            '';

        gpucc-as =
          final.runCommand "gpucc-as-${gpucc-proto.version}"
            {
              meta = gpucc-proto.meta // {
                mainProgram = "gpucc-as";
              };
            }
            ''
              mkdir -p $out/bin
              ln -s ${gpucc-proto}/bin/gpucc-as $out/bin/gpucc-as
            '';

        # 100% Native Clang-Free `gpucc-ng-cc`, `gpuccNgStdenv` (`gpucc-ng-stdenv`), and
        # End-to-End Graduation Suite (driving `gpucc-preproc` + `gpucc-ir` + `gpucc-as` + `gpucc-ld`
        # directly in-process!).
        gpucc-ng-cc = final.callPackage ./nix/gpucc-ng-cc.nix {
          inherit gpucc-proto;
        };

        gpuccNgStdenv = final.callPackage ./nix/gpucc-ng-stdenv.nix {
          inherit gpucc-proto gpucc-ng-cc;
        };

        gpucc-ng-stdenv = gpuccNgStdenv;

        gpucc-graduation-suite = final.callPackage ./nix/graduation-suite.nix {
          inherit gpucc-ng-stdenv;
        };

        gpucc-graduation-real = final.callPackage ./nix/graduation-real.nix {
          inherit gpucc-proto;
        };
      };

      packages = forAllSystems (
        system:
        let
          pkgs = mkPkgs system;
        in
        {
          default = pkgs.gpucc;
          inherit (pkgs)
            gpucc
            gpucc-client
            gpucc-cc
            gpucc-stdenv
            gpucc-test-pkg
            gpucc-gpu-test-pkg
            gpucc-proto
            gpucc-ng
            gpucc-ir
            gpucc-ld
            gpucc-vk
            gpucc-as
            gpucc-ng-cc
            gpuccNgStdenv
            gpucc-ng-stdenv
            gpucc-graduation-suite
            ;
          gpucc-cc-unwrapped = pkgs.gpucc-cc.passthru.unwrapped;
          gpucc-ng-cc-unwrapped = pkgs.gpucc-ng-cc.passthru.unwrapped;
          graduation-real-zlib = pkgs.gpucc-graduation-real.zlib;
          graduation-real-lz4 = pkgs.gpucc-graduation-real.lz4;
          graduation-real-bzip2 = pkgs.gpucc-graduation-real.bzip2;
          graduation-real-xz = pkgs.gpucc-graduation-real.xz;
          graduation-real-zstd = pkgs.gpucc-graduation-real.zstd;
          graduation-real-zstd-c = pkgs.gpucc-graduation-real.zstd-c;
          graduation-real-numactl = pkgs.gpucc-graduation-real.numactl;
          graduation-real-opencv4 = pkgs.gpucc-graduation-real.opencv4;
          graduation-real-census-zlib = pkgs.gpucc-graduation-real.census.zlib;
          graduation-real-census-lz4 = pkgs.gpucc-graduation-real.census.lz4;
          graduation-real-census-bzip2 = pkgs.gpucc-graduation-real.census.bzip2;
          graduation-real-census-xz = pkgs.gpucc-graduation-real.census.xz;
          graduation-real-census-zstd = pkgs.gpucc-graduation-real.census.zstd;
          graduation-real-census-zstd-c = pkgs.gpucc-graduation-real.census.zstd-c;
          graduation-real-census-numactl = pkgs.gpucc-graduation-real.census.numactl;
          graduation-real-census-opencv4 = pkgs.gpucc-graduation-real.census.opencv4;
        }
        // nixpkgs.lib.optionalAttrs (pkgs.gpucc-graduation-real ? ucx) {
          graduation-real-ucx = pkgs.gpucc-graduation-real.ucx;
          graduation-real-census-ucx = pkgs.gpucc-graduation-real.census.ucx;
        }
        // nixpkgs.lib.optionalAttrs (pkgs.gpucc-graduation-real ? ucc) {
          graduation-real-ucc = pkgs.gpucc-graduation-real.ucc;
          graduation-real-census-ucc = pkgs.gpucc-graduation-real.census.ucc;
        }
        // nixpkgs.lib.optionalAttrs (pkgs.gpucc-graduation-real ? ucc-cuda) {
          graduation-real-ucc-cuda = pkgs.gpucc-graduation-real.ucc-cuda;
          graduation-real-census-ucc-cuda = pkgs.gpucc-graduation-real.census.ucc-cuda;
        }
        // nixpkgs.lib.optionalAttrs (pkgs.gpucc-graduation-real ? cutlass) {
          graduation-real-cutlass = pkgs.gpucc-graduation-real.cutlass;
          graduation-real-census-cutlass = pkgs.gpucc-graduation-real.census.cutlass;
        }
        // nixpkgs.lib.optionalAttrs (pkgs.gpucc-graduation-real ? nccl) {
          graduation-real-nccl = pkgs.gpucc-graduation-real.nccl;
          graduation-real-census-nccl = pkgs.gpucc-graduation-real.census.nccl;
        }
        // nixpkgs.lib.optionalAttrs (pkgs.gpucc-graduation-real ? opencv4-cuda) {
          graduation-real-opencv4-cuda = pkgs.gpucc-graduation-real.opencv4-cuda;
          graduation-real-census-opencv4-cuda = pkgs.gpucc-graduation-real.census.opencv4-cuda;
        }
      );

      checks = forAllSystems (
        system:
        let
          pkgs = mkPkgs system;
        in
        {
          inherit (pkgs)
            gpucc-proto
            gpucc-test-pkg
            gpucc-graduation-suite
            ;
        }
      );

      devShells = forAllSystems (
        system:
        let
          pkgs = mkPkgs system;
          cudaPackages = pkgs.cudaPackages_13_4 or pkgs.cudaPackages;
          isNativeX86 = pkgs.stdenv.hostPlatform.isx86_64;
          targetStdenv = if isNativeX86 then pkgs.stdenv else pkgs.pkgsCross.gnu64.stdenv;
        in
        {
          default = pkgs.mkShell {
            packages =
              [
                # CUDA 13 toolchain (`nvcc`, `ptxas`, `cuobjdump`, `cudart`, `cccl`)
                cudaPackages.cuda_nvcc
                cudaPackages.cuda_cudart
                (cudaPackages.cccl or cudaPackages.cuda_cccl)
                targetStdenv.cc
                targetStdenv.cc.bintools
                # Next-gen Rust 2024 & Vulkan 1.4 SPIR-V toolchain
                pkgs.rustc
                pkgs.cargo
                pkgs.rustfmt
                pkgs.clippy
                pkgs.vulkan-loader
                pkgs.vulkan-headers
                pkgs.vulkan-tools
                pkgs.vulkan-validation-layers
                pkgs.spirv-tools
                pkgs.mesa
                pkgs.qemu-user
                # Unwrapped SOTA parallel linkers & LLVM tools for zero-wrapper benchmarking
                pkgs.mold-unwrapped
                pkgs.wild-unwrapped
                pkgs.llvmPackages.clang
                pkgs.llvmPackages.lld
              ]
              ++ nixpkgs.lib.optional (cudaPackages ? cuda_cuobjdump) cudaPackages.cuda_cuobjdump
              ++ nixpkgs.lib.optional (cudaPackages ? cuda_crt) cudaPackages.cuda_crt;

            shellHook = ''
              export GPUCC_AS="${pkgs.gpucc.passthru.targetAs}"
              export GPUCC_CC="${pkgs.gpucc.passthru.targetCC}"
              export VK_LAYER_PATH="${pkgs.vulkan-validation-layers}/share/vulkan/explicit_layer.d"
            '';
          };
        }
      );
    };
}
