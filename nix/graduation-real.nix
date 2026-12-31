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

  mkTargets = stdenv: {
    zlib = pkgs.zlib.override { inherit stdenv; };
    lz4 = pkgs.lz4.override { inherit stdenv; };
    bzip2 = pkgs.bzip2.override { inherit stdenv; };
    xz = pkgs.xz.override { inherit stdenv; };
    zstd = pkgs.zstd.override { inherit stdenv; };
    numactl = pkgs.numactl.override { inherit stdenv; };
  };

  targets = mkTargets stdenv;

  shadowCC = pkgs.runCommand "gpucc-ng-shadow-cc-${proto.version}" { } ''
    mkdir -p "$out/bin"
    for name in gcc cc g++ c++; do
      cat > "$out/bin/$name" <<EOF
#!${pkgs.runtimeShell}
export GPUCC_SHADOW_NAME=$name
export GPUCC_SHADOW_REAL=${pkgs.stdenv.cc}/bin/$name
export GPUCC_SHADOW_CC=${cc}/bin/$name
export GPUCC_SHADOW_NM=${pkgs.stdenv.cc.bintools}/bin/nm
export GPUCC_SHADOW_COREUTILS=${pkgs.coreutils}
export GPUCC_SHADOW_SED=${pkgs.gnused}/bin/sed
source ${./graduation-shadow-cc.sh}
EOF
      chmod 0755 "$out/bin/$name"
    done
  '';

  census = lib.mapAttrs (
    _: drv:
    drv.overrideAttrs (old: {
      postUnpack = (old.postUnpack or "") + ''
        export PATH="${shadowCC}/bin:$PATH"
        export GPUCC_SHADOW_LOG="$NIX_BUILD_TOP/gpucc-shadow.tsv"
        : > "$GPUCC_SHADOW_LOG"
      '';
      postPhases = (old.postPhases or [ ]) ++ [ "gpuccShadowCollectPhase" ];
      gpuccShadowCollectPhase = ''
        mkdir -p "$out/share/gpucc-shadow"
        cp "$GPUCC_SHADOW_LOG" "$out/share/gpucc-shadow/census.tsv"
        cp "$GPUCC_SHADOW_LOG" "$NIX_BUILD_TOP/${old.pname}.tsv"
        ${pkgs.gawk}/bin/gawk -f ${./graduation-shadow-summary.awk} "$NIX_BUILD_TOP/${old.pname}.tsv" \
          | tee "$out/share/gpucc-shadow/summary.txt"
      '';
    })
  ) (mkTargets pkgs.stdenv);

  order = [
    "zlib"
    "lz4"
    "bzip2"
    "xz"
    "zstd"
    "numactl"
  ];
in
assert lib.attrNames targets == lib.sort lib.lessThan order;
targets
// {
  inherit
    cc
    stdenv
    proto
    order
    shadowCC
    census
    ;
}
