{
  lib,
  pkgs,
  stdenv,
  gpucc,
  gpucc-client ? gpucc.passthru.client,
}:

let
  isNativeX86 = stdenv.hostPlatform.isx86_64;
  targetTriple = "x86_64-unknown-linux-gnu";
  targetPrefix = if isNativeX86 then "" else "${targetTriple}-";

  # Target x86_64 toolchain components (native on x86_64-linux, cross gnu64 on aarch64-linux)
  targetStdenv = if isNativeX86 then pkgs.stdenv else pkgs.pkgsCross.gnu64.stdenv;
  targetCCWrapper = targetStdenv.cc;
  targetBintools = targetCCWrapper.bintools;
  targetLibc = targetCCWrapper.libc;
  targetLinuxHeaders = if isNativeX86 then pkgs.linuxHeaders else pkgs.pkgsCross.gnu64.linuxHeaders;

  # Wrapped CC for linking (carries NIX_LDFLAGS / crt1.o / -lgcc_s); unwrapped ELF gcc for zero-Bash -fsyntax-only & -M
  targetCCBin = "${targetCCWrapper}/bin/${targetPrefix}cc";
  targetRawCCBin = "${targetCCWrapper.cc}/bin/${targetPrefix}gcc";
  targetAsBin = "${targetBintools.bintools}/bin/${targetPrefix}as";
  targetArBin = "${targetBintools.bintools}/bin/${targetPrefix}ar";
  targetRanlibBin = "${targetBintools.bintools}/bin/${targetPrefix}ranlib";

  wrapCCWith =
    if isNativeX86 then pkgs.wrapCCWith else pkgs.pkgsCross.gnu64.buildPackages.wrapCCWith;

  unwrapped = stdenv.mkDerivation {
    pname = "gpucc-cc-unwrapped";
    version = gpucc.version;

    src = ./gpucc-cc.c;
    dontUnpack = true;
    dontConfigure = true;

    buildPhase = ''
      runHook preBuild
      $CC -O2 -Wall -Wextra -Werror \
        -DDEFAULT_GPUCC_BIN='"${gpucc}/bin/gpucc"' \
        -DDEFAULT_GPUCC_CLIENT_BIN='"${gpucc-client}/bin/gpucc-client"' \
        -DDEFAULT_GPUCC_INC_DIR='"${gpucc}/include"' \
        -DDEFAULT_TARGET_CC='"${targetCCBin}"' \
        -DDEFAULT_TARGET_RAW_CC='"${targetRawCCBin}"' \
        -DDEFAULT_TARGET_AS='"${targetAsBin}"' \
        -DDEFAULT_TARGET_AR='"${targetArBin}"' \
        -DDEFAULT_TARGET_RANLIB='"${targetRanlibBin}"' \
        -DDEFAULT_LIBC_INC_DIR='"${lib.getDev targetLibc}/include"' \
        -DDEFAULT_LINUX_INC_DIR='"${targetLinuxHeaders}/include"' \
        -DTARGET_TRIPLE='"${targetTriple}"' \
        -DCOMPAT_GCC_VERSION='"13.3.0"' \
        "$src" -o gpucc-cc
      runHook postBuild
    '';

    installPhase = ''
      runHook preInstall
      install -Dm755 gpucc-cc "$out/bin/gpucc-cc"
      ln -s gpucc-cc "$out/bin/expand-response-params"

      # Provide standard compiler/preprocessor entrypoints expected by Nixpkgs wrapCCWith
      ln -s gpucc-cc "$out/bin/${targetPrefix}gcc"
      ln -s gpucc-cc "$out/bin/${targetPrefix}cc"
      ln -s gpucc-cc "$out/bin/${targetPrefix}cpp"
      ${lib.optionalString (!isNativeX86) ''
        ln -s gpucc-cc "$out/bin/gcc"
        ln -s gpucc-cc "$out/bin/cc"
        ln -s gpucc-cc "$out/bin/cpp"
      ''}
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
      description = "GCC/Clang-compatible compiler driver wrapper around gpucc (unwrapped)";
      license = lib.licenses.mit;
      platforms = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      mainProgram = "gpucc-cc";
    };
  };

  safeExpandResponseParams = stdenv.mkDerivation {
    pname = "gpucc-expand-response-params";
    version = gpucc.version;
    dontUnpack = true;
    dontConfigure = true;
    dontBuild = true;
    installPhase = ''
      mkdir -p "$out/bin"
      ln -s "${unwrapped}/bin/expand-response-params" "$out/bin/expand-response-params"
    '';
    meta.mainProgram = "expand-response-params";
  };

  wrapped = wrapCCWith {
    cc = unwrapped;
    bintools = targetBintools;
    libc = targetLibc;
    expand-response-params = safeExpandResponseParams;
    extraBuildCommands = ''
      # Inherit libgcc search paths from targetCCWrapper so linking finds -lgcc_s / -lgcc_s_asneeded
      if [ -e "${targetCCWrapper}/nix-support/cc-ldflags" ]; then
        cat "${targetCCWrapper}/nix-support/cc-ldflags" >> "$out/nix-support/cc-ldflags"
      fi
      if [ -e "${targetCCWrapper}/nix-support/cc-cflags" ]; then
        cat "${targetCCWrapper}/nix-support/cc-cflags" >> "$out/nix-support/cc-cflags"
      fi

      # Expose `gpucc-cc` (and unprefixed `cc` / `gcc` on cross hosts) directly inside the wrapped CC
      if [ -e "$out/bin/${targetPrefix}gcc" ]; then
        ln -sf "${targetPrefix}gcc" "$out/bin/${targetPrefix}gpucc-cc"
        if [ ! -e "$out/bin/gpucc-cc" ]; then
          ln -sf "${targetPrefix}gcc" "$out/bin/gpucc-cc"
        fi
        if [ ! -e "$out/bin/cc" ]; then
          ln -sf "${targetPrefix}cc" "$out/bin/cc"
        fi
        if [ ! -e "$out/bin/gcc" ]; then
          ln -sf "${targetPrefix}gcc" "$out/bin/gcc"
        fi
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
      gpucc
      gpucc-client
      unwrapped
      targetCCWrapper
      targetBintools
      targetLibc
      targetLinuxHeaders
      ;
  };
  meta = (old.meta or { }) // {
    description = "Nix cc-wrapper around gpucc targeting x86_64-unknown-linux-gnu";
    mainProgram = "gpucc-cc";
  };
})
