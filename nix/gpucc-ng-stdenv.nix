{
  lib,
  pkgs,
  gpucc-proto,
  gpucc-ng-cc,
}:

let
  ccStdenv = pkgs.stdenvAdapters.overrideCC pkgs.stdenv gpucc-ng-cc;

  extraPassthru = {
    inherit gpucc-proto gpucc-ng-cc;
  };
in
lib.extendDerivation true (
  extraPassthru
  // {
    passthru = (ccStdenv.passthru or { }) // extraPassthru;
  }
) ccStdenv
