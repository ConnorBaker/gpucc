{
  lib,
  pkgs,
  stdenv,
  runtimeShell,
  gpucc-proto,
  llvmPackages ? pkgs.llvmPackages,
  cudaPackages ? null,
  enableCudaTools ? false,
}:

let
  targetCCWrapper = stdenv.cc;
  targetBintools = targetCCWrapper.bintools;
  targetLibc = targetCCWrapper.libc;

  clangWrapper = llvmPackages.clang;
  rawClangBin = "${clangWrapper.cc}/bin/clang++";

  targetCCBin = "${targetCCWrapper}/bin/cc";
  targetCXXBin = "${targetCCWrapper}/bin/c++";
  targetCppBin = "${targetCCWrapper}/bin/cpp";
  targetLdBin = "${targetBintools.bintools}/bin/ld";

  ptxasPath =
    if enableCudaTools && cudaPackages != null && (cudaPackages ? cuda_nvcc) then
      "${cudaPackages.cuda_nvcc}/bin/ptxas"
    else
      "";

  unwrapped = stdenv.mkDerivation {
    pname = "gpucc-ng-cc-unwrapped";
    version = gpucc-proto.version;

    dontUnpack = true;
    dontConfigure = true;
    dontBuild = true;

    installPhase = ''
      runHook preInstall
      mkdir -p "$out/bin"

      _c_sys_args=""
      for _f in "${clangWrapper}/nix-support/cc-cflags" "${clangWrapper}/nix-support/libc-cflags"; do
        if [ -f "$_f" ]; then
          _c_sys_args="$_c_sys_args $(tr '\n' ' ' < "$_f")"
        fi
      done

      _cxx_sys_args=""
      if [ -f "${clangWrapper}/nix-support/libcxx-cxxflags" ]; then
        _cxx_sys_args="$(tr '\n' ' ' < "${clangWrapper}/nix-support/libcxx-cxxflags")"
      fi

      # `gpucc-clang-bridge` is a launcher too (never a bare symlink to the binary): a bare
      # symlink has no `GPUCC_CLANG_*` / `GPUCC_TARGET_*` environment, and it must keep its own
      # `argv[0]` so the driver selects the language per input file (`probe.c` is C11, never
      # C++20) instead of inheriting the C++ role of `gpucc-ng-c++`.
      for _entry in gpucc-ng-cc cc gcc clang gpucc-clang-bridge; do
        cat > "$out/bin/$_entry" <<EOF
#!${runtimeShell}
export GPUCC_CLANG_BIN="\''${GPUCC_CLANG_BIN:-${rawClangBin}}"
export GPUCC_CLANG_SYSTEM_ARGS="\''${GPUCC_CLANG_SYSTEM_ARGS:-$_c_sys_args}"
export GPUCC_CLANG_CXX_SYSTEM_ARGS="\''${GPUCC_CLANG_CXX_SYSTEM_ARGS:-$_cxx_sys_args}"
export GPUCC_TARGET_CC="\''${GPUCC_TARGET_CC:-${targetCCBin}}"
export GPUCC_TARGET_CXX="\''${GPUCC_TARGET_CXX:-${targetCXXBin}}"
export GPUCC_TARGET_LD="\''${GPUCC_TARGET_LD:-${targetLdBin}}"
${lib.optionalString (ptxasPath != "") ''export PTXAS="\''${PTXAS:-${ptxasPath}}"''}
exec -a "$_entry" "${gpucc-proto}/bin/gpucc-clang-bridge" "\$@"
EOF
        chmod 0755 "$out/bin/$_entry"
      done

      for _cxx_entry in gpucc-ng-c++ c++ g++ clang++; do
        cat > "$out/bin/$_cxx_entry" <<EOF
#!${runtimeShell}
export GPUCC_CLANG_BIN="\''${GPUCC_CLANG_BIN:-${rawClangBin}}"
export GPUCC_CLANG_SYSTEM_ARGS="\''${GPUCC_CLANG_SYSTEM_ARGS:-$_c_sys_args}"
export GPUCC_CLANG_CXX_SYSTEM_ARGS="\''${GPUCC_CLANG_CXX_SYSTEM_ARGS:-$_cxx_sys_args}"
export GPUCC_TARGET_CC="\''${GPUCC_TARGET_CC:-${targetCCBin}}"
export GPUCC_TARGET_CXX="\''${GPUCC_TARGET_CXX:-${targetCXXBin}}"
export GPUCC_TARGET_LD="\''${GPUCC_TARGET_LD:-${targetLdBin}}"
${lib.optionalString (ptxasPath != "") ''export PTXAS="\''${PTXAS:-${ptxasPath}}"''}
exec -a "$_cxx_entry" "${gpucc-proto}/bin/gpucc-clang-bridge" "\$@"
EOF
        chmod 0755 "$out/bin/$_cxx_entry"
      done

      ln -s "${targetCppBin}" "$out/bin/cpp"
      ln -s "${gpucc-proto}/bin/gpucc-ng" "$out/bin/gpucc-ng"
      ln -s "${gpucc-proto}/bin/gpucc-clang-bridge" "$out/bin/expand-response-params"
      runHook postInstall
    '';

    passthru = {
      isGNU = true;
      hardeningUnsupportedFlags = [
        "fortify"
        "fortify3"
        "stackprotector"
        "stackclashprotection"
        "shadowstack"
        "pacret"
        "strictflexarrays1"
        "strictflexarrays3"
        "trivialautovarinit"
        "zerocallusedregs"
        "strictoverflow"
        "format"
        "pic"
      ];
    };

    meta = {
      description = "Next-gen C11/C++20/CUDA compiler driver wrapping gpucc-clang-bridge and gpucc-ng (unwrapped)";
      license = with lib.licenses; [
        mit
        asl20
      ];
      platforms = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      mainProgram = "gpucc-ng-cc";
    };
  };

  safeExpandResponseParams = stdenv.mkDerivation {
    pname = "gpucc-ng-expand-response-params";
    version = gpucc-proto.version;
    dontUnpack = true;
    dontConfigure = true;
    dontBuild = true;
    installPhase = ''
      mkdir -p "$out/bin"
      ln -s "${unwrapped}/bin/expand-response-params" "$out/bin/expand-response-params"
    '';
    meta.mainProgram = "expand-response-params";
  };

  wrapped = pkgs.wrapCCWith {
    cc = unwrapped;
    bintools = targetBintools;
    libc = targetLibc;
    expand-response-params = safeExpandResponseParams;
    extraBuildCommands = ''
      if [ -e "${targetCCWrapper}/nix-support/cc-ldflags" ]; then
        cat "${targetCCWrapper}/nix-support/cc-ldflags" >> "$out/nix-support/cc-ldflags"
      fi
      if [ -e "${targetCCWrapper}/nix-support/cc-cflags" ]; then
        cat "${targetCCWrapper}/nix-support/cc-cflags" >> "$out/nix-support/cc-cflags"
      fi
      if [ -e "${targetCCWrapper}/nix-support/libcxx-cxxflags" ]; then
        cat "${targetCCWrapper}/nix-support/libcxx-cxxflags" >> "$out/nix-support/libcxx-cxxflags"
      fi
      if [ -e "${targetCCWrapper}/nix-support/libcxx-ldflags" ]; then
        cat "${targetCCWrapper}/nix-support/libcxx-ldflags" >> "$out/nix-support/libcxx-ldflags"
      fi

      if [ -e "$out/bin/gcc" ] && [ ! -e "$out/bin/gpucc-ng-cc" ]; then
        ln -sf gcc "$out/bin/gpucc-ng-cc"
      fi
      if [ -e "$out/bin/g++" ] && [ ! -e "$out/bin/gpucc-ng-c++" ]; then
        ln -sf g++ "$out/bin/gpucc-ng-c++"
      fi
      if [ ! -e "$out/bin/gpucc-clang-bridge" ]; then
        ln -sf "${unwrapped}/bin/gpucc-clang-bridge" "$out/bin/gpucc-clang-bridge"
      fi
      if [ ! -e "$out/bin/gpucc-ng" ]; then
        ln -sf "${gpucc-proto}/bin/gpucc-ng" "$out/bin/gpucc-ng"
      fi
    '';
    nixSupport = {
      cc-cflags = [ ];
    };
  };
in
wrapped.overrideAttrs (old: {
  passthru = (old.passthru or { }) // {
    inherit
      gpucc-proto
      unwrapped
      clangWrapper
      targetCCWrapper
      targetBintools
      targetLibc
      ;
  };
  meta = (old.meta or { }) // {
    description = "Nix cc-wrapper around gpucc-clang-bridge & gpucc-ng supporting C11, C++17/20, and single-source CUDA .cu";
    mainProgram = "gpucc-ng-cc";
  };
})
