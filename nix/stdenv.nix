{
  lib,
  pkgs,
  gpucc,
  gpucc-cc,
  # Require `system-features = cuda` on derivations built with gpuccStdenv so Nix schedules
  # them onto GPU-capable builders (disable when routing through GPUCC_SOCKET or CPU fallback).
  requireCudaFeature ? true,
  # Optional escape hatch for GPU-less evaluation/testing environments.
  enableCpuFallback ? false,
}:

let
  isNativeX86 = pkgs.stdenv.hostPlatform.isx86_64;
  baseStdenv = if isNativeX86 then pkgs.stdenv else pkgs.pkgsCross.gnu64.stdenv;
  adapters = if isNativeX86 then pkgs.stdenvAdapters else pkgs.pkgsCross.gnu64.stdenvAdapters;

  ccStdenv = adapters.overrideCC baseStdenv gpucc-cc;

  mkGpuccStdenv =
    {
      cudaFeature ? requireCudaFeature,
      cpuFallback ? enableCpuFallback,
    }:
    let
      adapted = adapters.overrideMkDerivationArgs (
        oldAttrs:
        {
          requiredSystemFeatures =
            lib.unique ((oldAttrs.requiredSystemFeatures or [ ]) ++ lib.optional cudaFeature "cuda");
        }
        // lib.optionalAttrs cpuFallback {
          env = (oldAttrs.env or { }) // {
            GPUCC_CPU_FALLBACK = "1";
          };
        }
      ) ccStdenv;

      extraPassthru = {
        inherit gpucc gpucc-cc;
        withCudaFeature = mkGpuccStdenv {
          cudaFeature = true;
          inherit cpuFallback;
        };
        withoutCudaFeature = mkGpuccStdenv {
          cudaFeature = false;
          inherit cpuFallback;
        };
        withCpuFallback = mkGpuccStdenv {
          cudaFeature = false;
          cpuFallback = true;
        };
      };
    in
    lib.extendDerivation true (
      extraPassthru
      // {
        passthru = (adapted.passthru or { }) // extraPassthru;
      }
    ) adapted;
in
mkGpuccStdenv { }
