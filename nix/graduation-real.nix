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
  hasCudaUcc =
    hasLinuxRdma && pkgs ? cudaPackages && (lib.functionArgs pkgs.ucc.override) ? enableCuda;

  cudaPackages = pkgs.cudaPackages_13_4 or pkgs.cudaPackages;

  ccCuda = pkgs.callPackage ./gpucc-ng-cc.nix {
    gpucc-proto = proto;
    inherit cudaPackages;
    enableCudaTools = true;
  };

  stdenvCuda = pkgs.callPackage ./gpucc-ng-stdenv.nix {
    gpucc-proto = proto;
    gpucc-ng-cc = ccCuda;
  };

  mkTargets =
    {
      targetStdenv,
      cudaTargetStdenv ? targetStdenv,
      nativeCudaTools ? false,
    }:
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
          stdenv = cudaTargetStdenv;
          cudaPackages = cudaPackages // {
            backendStdenv = cudaTargetStdenv;
          };
          enableCuda = true;
          enableNccl = false;
        }).overrideAttrs
          (
            old:
            lib.optionalAttrs nativeCudaTools {
              makeFlags = (old.makeFlags or [ ]) ++ [ "NVCC=${ccCuda}/bin/nvcc" ];
            }
          );
    };

  targets = mkTargets {
    targetStdenv = stdenv;
    cudaTargetStdenv = stdenvCuda;
    nativeCudaTools = true;
  };

  mkShadowCC =
    realCC:
    pkgs.runCommand "gpucc-ng-shadow-cc-${proto.version}" { } ''
      mkdir -p "$out/bin"
      for name in gcc cc g++ c++; do
        cat > "$out/bin/$name" <<EOF
#!${pkgs.runtimeShell}
export GPUCC_SHADOW_NAME=$name
export GPUCC_SHADOW_REAL=${realCC}/bin/$name
export GPUCC_SHADOW_CC=${cc}/bin/$name
export GPUCC_SHADOW_NM=${realCC.bintools}/bin/nm
export GPUCC_SHADOW_COREUTILS=${pkgs.coreutils}
export GPUCC_SHADOW_SED=${pkgs.gnused}/bin/sed
source ${./graduation-shadow-cc.sh}
EOF
        chmod 0755 "$out/bin/$name"
      done
    '';

  shadowCC = mkShadowCC pkgs.stdenv.cc;

  census = lib.mapAttrs (
    name: drv:
    let
      drvShadowCC = mkShadowCC drv.stdenv.cc;
    in
    drv.overrideAttrs (old: {
      postUnpack = (old.postUnpack or "") + ''
        export PATH="${drvShadowCC}/bin:$PATH"
        export GPUCC_SHADOW_LOG="$NIX_BUILD_TOP/gpucc-shadow.tsv"
        : > "$GPUCC_SHADOW_LOG"
      '';
      postPhases = (old.postPhases or [ ]) ++ [ "gpuccShadowCollectPhase" ];
      gpuccShadowCollectPhase = ''
        mkdir -p "$out/share/gpucc-shadow"
        cp "$GPUCC_SHADOW_LOG" "$out/share/gpucc-shadow/census.tsv"
        cp "$GPUCC_SHADOW_LOG" "$NIX_BUILD_TOP/${name}.tsv"
        ${pkgs.gawk}/bin/gawk -f ${./graduation-shadow-summary.awk} "$NIX_BUILD_TOP/${name}.tsv" \
          | tee "$out/share/gpucc-shadow/summary.txt"
      '';
    })
  ) (mkTargets { targetStdenv = pkgs.stdenv; });

  order =
    [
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
    ++ lib.optional hasCudaUcc "ucc-cuda";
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
