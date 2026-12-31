{
  lib,
  pkgs,
  cudaPackages ? pkgs.cudaPackages_13_4 or pkgs.cudaPackages,
  gpucc-client ? pkgs.callPackage ./gpucc-client.nix { },
  addDriverRunpath ? pkgs.addDriverRunpath,
  coreutils ? pkgs.coreutils,
  runtimeShell ? pkgs.runtimeShell,
  # Pre-bake real SASS for Ada (sm_89), Hopper (sm_90), Blackwell RTX 50 (sm_120), and Blackwell GB10 (sm_121)
  # plus compute_90 PTX fallback so cold runs on GB10/H100/RTX40/50 have ZERO 100s PTX-JIT stall even when
  # HOME=/homeless-shelter!
  cudaArchFlags ? [
    "-gencode=arch=compute_89,code=sm_89"
    "-gencode=arch=compute_90,code=sm_90"
    "-gencode=arch=compute_120,code=sm_120"
    "-gencode=arch=compute_121,code=sm_121"
    "-gencode=arch=compute_90,code=compute_90"
  ],
}:

let
  stdenv = cudaPackages.backendStdenv;
  isNativeX86 = stdenv.hostPlatform.isx86_64;
  hostMultiarch =
    if stdenv.hostPlatform.isx86_64 then
      "x86_64-linux-gnu"
    else if stdenv.hostPlatform.isAarch64 then
      "aarch64-linux-gnu"
    else
      "${stdenv.hostPlatform.parsed.cpu.name}-linux-gnu";

  hostCxxOpt = if isNativeX86 then "-O3,-mavx2" else "-O3";
  archFlagsStr = lib.concatStringsSep " " cudaArchFlags;

  # Target x86_64-unknown-linux-gnu toolchain (gpucc always emits EM_X86_64 ELF64 objects).
  targetPrefix = if isNativeX86 then "" else "x86_64-unknown-linux-gnu-";
  targetStdenv = if isNativeX86 then pkgs.stdenv else pkgs.pkgsCross.gnu64.stdenv;
  targetBintools = targetStdenv.cc.bintools.bintools;
  targetAs = "${targetBintools}/bin/${targetPrefix}as";
  targetCC = "${targetStdenv.cc}/bin/${targetPrefix}cc";
  targetGlibcDev = lib.getDev targetStdenv.cc.libc;
  targetLinuxHeaders = if isNativeX86 then pkgs.linuxHeaders else pkgs.pkgsCross.gnu64.linuxHeaders;
  defaultIncludePath = lib.concatStringsSep ":" [
    "${placeholder "out"}/include"
    "${targetGlibcDev}/include"
    "${targetLinuxHeaders}/include"
  ];
in
stdenv.mkDerivation {
  pname = "gpucc";
  version = "0.1.0";

  src = lib.fileset.toSource {
    root = ./..;
    fileset = lib.fileset.unions [
      ../src
      ../include
      ../Makefile
      ../LICENSE
    ];
  };

  strictDeps = true;

  nativeBuildInputs = [
    cudaPackages.cuda_nvcc
    addDriverRunpath
  ];

  buildInputs =
    [
      cudaPackages.cuda_cudart
      (cudaPackages.cccl or cudaPackages.cuda_cccl)
    ]
    ++ lib.optional (cudaPackages ? cuda_crt) cudaPackages.cuda_crt;

  dontConfigure = true;

  buildPhase = ''
    runHook preBuild
    mkdir -p build

    echo "Building gpucc with nvcc (${archFlagsStr}, host=${stdenv.hostPlatform.system})..."

    # Wave 1 (--threads 4 parallelizes all 4 SASS gencode targets; --ptxas-options=-O1 avoids CUDA 13 ptxas -O2 blowup):
    $CC -O2 -Wall -Wextra src/gpucc_client.c -o build/gpucc-client &
    pid_client=$!

    nvcc --threads 4 -O2 -Xcicc -O2 --ptxas-options=-O1 ${archFlagsStr} -std=c++17 \
      -c src/frontend.cu -o build/frontend.o &
    pid_fe=$!

    nvcc --threads 4 -O2 -Xcompiler ${hostCxxOpt} --ptxas-options=-O1 ${archFlagsStr} -std=c++17 \
      -c src/main.cu -o build/main.o &
    pid_main=$!

    wait "$pid_client"
    wait "$pid_main"
    wait "$pid_fe"

    # Wave 2 (--threads 4 parallelizes all 4 SASS gencode targets; -Xcicc -O1 --ptxas-options=-O0
    # avoids CUDA 13 cicc/ptxas blowup on arch_d.cu while emitting real sm_89/90/120/121 SASS!):
    nvcc --threads 4 -O2 -Xcicc -O1 --ptxas-options=-O0 ${archFlagsStr} -std=c++17 \
      -c src/arch_abc.cu -o build/arch_abc.o &
    pid_abc=$!

    nvcc --threads 4 -O2 -Xcicc -O1 -Xcompiler ${hostCxxOpt} --ptxas-options=-O0 ${archFlagsStr} -std=c++17 \
      -c src/arch_d.cu -o build/arch_d.o &
    pid_d=$!

    wait "$pid_abc"
    wait "$pid_d"

    nvcc -O2 --ptxas-options=-O1 ${archFlagsStr} -std=c++17 \
      build/frontend.o build/arch_abc.o build/arch_d.o build/main.o \
      -o build/gpucc

    runHook postBuild
  '';

  installPhase = ''
    runHook preInstall

    install -Dm755 build/gpucc "$out/bin/.gpucc-unwrapped"
    install -Dm755 build/gpucc-client "$out/bin/gpucc-client"

    mkdir -p "$out/include"
    cp -v include/*.h "$out/include/"

    cat > "$out/bin/gpucc" <<EOF
    #!${runtimeShell}
    set -eu
    _cu="${coreutils}/bin"

    export GPUCC_AS="\''${GPUCC_AS:-${targetAs}}"
    export GPUCC_CC="\''${GPUCC_CC:-${targetCC}}"
    export GPUCC_INCLUDE_DIR="\''${GPUCC_INCLUDE_DIR:-${defaultIncludePath}}"
    export GPUCC_PURE_INCLUDES="\''${GPUCC_PURE_INCLUDES:-1}"

    # Preserve caller's original LD_LIBRARY_PATH so GPUCC_CC / GPUCC_AS subprocesses restore it cleanly
    if [ -z "\''${GPUCC_ORIG_LD_LIBRARY_PATH_SET:-}" ]; then
      export GPUCC_ORIG_LD_LIBRARY_PATH_SET=1
      if [ "\''${LD_LIBRARY_PATH+set}" = "set" ]; then
        export GPUCC_ORIG_LD_LIBRARY_PATH_PRESENT=1
        export GPUCC_ORIG_LD_LIBRARY_PATH="\$LD_LIBRARY_PATH"
      else
        export GPUCC_ORIG_LD_LIBRARY_PATH_PRESENT=0
        export GPUCC_ORIG_LD_LIBRARY_PATH=""
      fi
    fi

    _is_safe_own_dir() {
      [ -n "\$1" ] && [ -d "\$1" ] && [ ! -L "\$1" ] && [ -O "\$1" ] && [ -w "\$1" ]
    }

    _ensure_private_0700() {
      if [ ! -e "\$1" ]; then
        "\$_cu/mkdir" -m 0700 "\$1" 2>/dev/null || return 1
      fi
      _is_safe_own_dir "\$1" || return 1
      "\$_cu/chmod" 0700 "\$1" 2>/dev/null || return 1
      [ "\$("\$_cu/stat" -c '%a' "\$1" 2>/dev/null)" = "700" ]
    }

    # Select a CWE-377-safe, 0700 user-owned runtime directory (never a predictable name in world-writable /tmp!)
    _priv_base=""
    _ephem_base=""
    if [ -n "\''${XDG_RUNTIME_DIR:-}" ] && _is_safe_own_dir "\$XDG_RUNTIME_DIR"; then
      if _ensure_private_0700 "\$XDG_RUNTIME_DIR/gpucc-private"; then
        _priv_base="\$XDG_RUNTIME_DIR/gpucc-private"
      fi
    fi
    if [ -z "\$_priv_base" ] && [ -n "\''${HOME:-}" ] && [ "\$HOME" != "/homeless-shelter" ] && _is_safe_own_dir "\$HOME"; then
      "\$_cu/mkdir" -p "\$HOME/.cache" 2>/dev/null || true
      if _is_safe_own_dir "\$HOME/.cache" && _ensure_private_0700 "\$HOME/.cache/gpucc-private"; then
        _priv_base="\$HOME/.cache/gpucc-private"
      fi
    fi
    if [ -z "\$_priv_base" ] && [ -n "\''${NIX_BUILD_TOP:-}" ] && _is_safe_own_dir "\$NIX_BUILD_TOP"; then
      if _ensure_private_0700 "\$NIX_BUILD_TOP/.gpucc-private"; then
        _priv_base="\$NIX_BUILD_TOP/.gpucc-private"
      fi
    fi
    if [ -z "\$_priv_base" ]; then
      _ephem_base="\$("\$_cu/mktemp" -d "\''${TMPDIR:-/tmp}/gpucc-rt.XXXXXXXXXX")"
      _priv_base="\$_ephem_base"
    fi

    # Provide a writable 0700 CUDA_CACHE_PATH when HOME is unset, /homeless-shelter, or unwritable
    if [ -z "\''${CUDA_CACHE_PATH:-}" ]; then
      if [ -z "\''${HOME:-}" ] || [ "\$HOME" = "/homeless-shelter" ] || ! _is_safe_own_dir "\$HOME"; then
        if _ensure_private_0700 "\$_priv_base/cuda-cache"; then
          export CUDA_CACHE_PATH="\$_priv_base/cuda-cache"
        fi
      fi
    fi

    # Architecture-matched NVIDIA driver discovery (/run/opengl-driver/lib handled via DT_RUNPATH when complete)
    if [ ! -e /run/opengl-driver/lib/libcuda.so.1 ] || [ ! -e /run/opengl-driver/lib/libnvidia-ptxjitcompiler.so.1 ]; then
      for _d in \
        /run/opengl-driver/lib \
        /usr/lib/${hostMultiarch} \
        /lib/${hostMultiarch} \
        /usr/lib64 \
        /lib64 \
        /usr/local/nvidia/lib64 \
        /usr/lib/wsl/lib
      do
        if [ -e "\$_d/libcuda.so.1" ]; then
          _drv_dir="\$_priv_base/driver-libs"
          _cache_ok=0
          if _is_safe_own_dir "\$_drv_dir" && [ "\$("\$_cu/stat" -c '%a' "\$_drv_dir" 2>/dev/null)" = "700" ]; then
            if [ -L "\$_drv_dir/libcuda.so.1" ] && [ "\$("\$_cu/readlink" "\$_drv_dir/libcuda.so.1" 2>/dev/null)" = "\$_d/libcuda.so.1" ]; then
              if [ ! -e "\$_d/libnvidia-ptxjitcompiler.so.1" ] || { [ -L "\$_drv_dir/libnvidia-ptxjitcompiler.so.1" ] && [ "\$("\$_cu/readlink" "\$_drv_dir/libnvidia-ptxjitcompiler.so.1" 2>/dev/null)" = "\$_d/libnvidia-ptxjitcompiler.so.1" ]; }; then
                _cache_ok=1
              fi
            fi
          fi
          if [ "\$_cache_ok" -ne 1 ]; then
            _stage="\$("\$_cu/mktemp" -d "\$_priv_base/.drv-stage.XXXXXXXXXX")"
            "\$_cu/chmod" 0700 "\$_stage"
            for _so in "\$_d"/libcuda.so* "\$_d"/libnvidia-*.so*; do
              [ -e "\$_so" ] && "\$_cu/ln" -sf "\$_so" "\$_stage/\$("\$_cu/basename" "\$_so")"
            done
            "\$_cu/rm" -rf "\$_drv_dir"
            "\$_cu/mv" -Tf "\$_stage" "\$_drv_dir" 2>/dev/null || "\$_cu/rm" -rf "\$_stage"
          fi
          if _is_safe_own_dir "\$_drv_dir" && [ "\$("\$_cu/stat" -c '%a' "\$_drv_dir" 2>/dev/null)" = "700" ]; then
            export LD_LIBRARY_PATH="\$_drv_dir\''${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
          fi
          break
        fi
      done
    fi

    if [ -n "\$_ephem_base" ]; then
      _is_bg=0
      for _a in "\$@"; do
        case "\$_a" in
          --daemon|--client) _is_bg=1 ;;
        esac
      done
      [ "\''${GPUCC_DAEMON:-0}" != "0" ] && [ -n "\''${GPUCC_DAEMON:-}" ] && _is_bg=1
      if [ "\$_is_bg" -eq 0 ]; then
        set +e
        "$out/bin/.gpucc-unwrapped" "\$@"
        _rc=\$?
        "\$_cu/rm" -rf "\$_ephem_base" 2>/dev/null || true
        exit "\$_rc"
      fi
    fi

    exec "$out/bin/.gpucc-unwrapped" "\$@"
    EOF
    chmod 0755 "$out/bin/gpucc"

    runHook postInstall
  '';

  postFixup = ''
    addDriverRunpath "$out/bin/.gpucc-unwrapped"
  '';

  passthru = {
    client = gpucc-client;
    inherit
      cudaPackages
      targetBintools
      targetAs
      targetCC
      targetGlibcDev
      targetLinuxHeaders
      ;
  };

  meta = {
    description = "End-to-end C99 / GNU-C compiler running on NVIDIA GPUs (targeting x86_64)";
    homepage = "https://github.com/kklemon/gpucc";
    license = lib.licenses.mit;
    platforms = [
      "x86_64-linux"
      "aarch64-linux"
    ];
    mainProgram = "gpucc";
  };
}
