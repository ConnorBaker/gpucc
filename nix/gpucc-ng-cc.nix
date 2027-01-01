{
  lib,
  pkgs,
  stdenv,
  runtimeShell,
  findutils,
  coreutils,
  gpucc-proto,
  cudaPackages ? null,
  enableCudaTools ? false,
}:

let
  targetCCWrapper = stdenv.cc;
  targetBintools = targetCCWrapper.bintools;
  targetLibc = targetCCWrapper.libc;
  targetLibcDev = lib.getDev targetLibc;

  # Base unwrapped GCC package is used strictly as a passive data source for `crtbegin*.o`,
  # `crtend*.o`, `libgcc_s.so`, `libstdc++.so`, and `<stddef.h>` / `<stdarg.h>` / `<cstdint>` headers.
  # Zero Clang/LLVM dependency anywhere, and zero GCC/GNU-as/GNU-ld codegen or linking!
  baseGccPkg = targetCCWrapper.cc;
  baseGccLib = baseGccPkg.lib or baseGccPkg;

  cudaNvccBin =
    if enableCudaTools && cudaPackages != null && (cudaPackages ? cuda_nvcc) then
      lib.getBin cudaPackages.cuda_nvcc
    else
      null;

  ptxasPath = if cudaNvccBin != null then "${cudaNvccBin}/bin/ptxas" else "";

  cudaSystemIncludeDirs = lib.optionals (enableCudaTools && cudaPackages != null) (
    lib.optional (cudaPackages ? cuda_nvcc) "${lib.getInclude cudaPackages.cuda_nvcc}/include"
    ++ lib.optional (cudaPackages ? cuda_crt) "${lib.getInclude cudaPackages.cuda_crt}/include"
    ++ lib.optional (cudaPackages ? cuda_cudart) "${lib.getInclude cudaPackages.cuda_cudart}/include"
    ++ lib.optional (cudaPackages ? cccl) "${lib.getInclude cudaPackages.cccl}/include"
    ++ lib.optional (
      !(cudaPackages ? cccl) && (cudaPackages ? cuda_cccl)
    ) "${lib.getInclude cudaPackages.cuda_cccl}/include"
  );

  cudaSystemLibDirs =
    lib.optionals (enableCudaTools && cudaPackages != null && (cudaPackages ? cuda_cudart))
      (
        [ "${lib.getLib cudaPackages.cuda_cudart}/lib" ]
        ++ lib.optional (builtins.elem "stubs" (
          cudaPackages.cuda_cudart.outputs or [ ]
        )) "${lib.getOutput "stubs" cudaPackages.cuda_cudart}/lib/stubs"
      );

  unwrapped = stdenv.mkDerivation {
    pname = "gpucc-ng-cc-unwrapped";
    version = gpucc-proto.version;

    dontUnpack = true;
    dontConfigure = true;
    dontBuild = true;

    nativeBuildInputs = [
      findutils
      coreutils
    ];

    installPhase = ''
            runHook preInstall
            mkdir -p "$out/bin"

            _gcc_crt_dir="$(dirname "$(find "${baseGccPkg}/lib/gcc" -name crtbegin.o | head -n1)")"
            _dyn_linker="$(tr -d '\n' < "${targetCCWrapper}/nix-support/dynamic-linker")"

            _c_sys_inc="$_gcc_crt_dir/include"
            if [ -d "$_gcc_crt_dir/include-fixed" ]; then
              _c_sys_inc="$_c_sys_inc:$_gcc_crt_dir/include-fixed"
            fi
            _c_sys_inc="$_c_sys_inc:${targetLibcDev}/include"
            for _cuda_inc in ${lib.escapeShellArgs cudaSystemIncludeDirs}; do
              if [ -d "$_cuda_inc" ]; then
                _c_sys_inc="$_c_sys_inc:$_cuda_inc"
              fi
            done

            _cxx_sys_inc=""
            if [ -d "${baseGccPkg}/include/c++" ]; then
              _cxx_ver_dir="$(find "${baseGccPkg}/include/c++" -mindepth 1 -maxdepth 1 -type d | head -n1)"
              if [ -n "$_cxx_ver_dir" ]; then
                _cxx_sys_inc="$_cxx_ver_dir"
                _cxx_cfg="$(find "$_cxx_ver_dir" -maxdepth 3 -name 'c++config.h' | head -n1)"
                if [ -n "$_cxx_cfg" ]; then
                  _cxx_triple_dir="$(dirname "$(dirname "$_cxx_cfg")")"
                  _cxx_sys_inc="$_cxx_sys_inc:$_cxx_triple_dir"
                fi
                if [ -d "$_cxx_ver_dir/backward" ]; then
                  _cxx_sys_inc="$_cxx_sys_inc:$_cxx_ver_dir/backward"
                fi
              fi
            fi

            _crt_dirs="${targetLibc}/lib:$_gcc_crt_dir"
            _lib_dirs="$_gcc_crt_dir:${baseGccLib}/lib:${targetLibc}/lib"
            for _cuda_lib in ${lib.escapeShellArgs cudaSystemLibDirs}; do
              if [ -d "$_cuda_lib" ]; then
                _lib_dirs="$_lib_dirs:$_cuda_lib"
              fi
            done

            _cuda_root=""
            ${lib.optionalString (enableCudaTools && cudaPackages != null) ''
              _cuda_root="$out/cuda-root"
              mkdir -p "$_cuda_root/bin" "$_cuda_root/include" "$_cuda_root/lib" \
                "$_cuda_root/targets/sbsa-linux" "$_cuda_root/targets/x86_64-linux"
              ln -s "$out/bin/nvcc" "$_cuda_root/bin/nvcc"
              for _cinc in ${lib.escapeShellArgs cudaSystemIncludeDirs}; do
                if [ -d "$_cinc" ]; then
                  for _entry in "$_cinc"/*; do
                    _ename="$(basename "$_entry")"
                    if [ -e "$_entry" ] && [ ! -e "$_cuda_root/include/$_ename" ]; then
                      ln -s "$_entry" "$_cuda_root/include/$_ename"
                    fi
                  done
                fi
              done
              for _clib in ${lib.escapeShellArgs cudaSystemLibDirs}; do
                if [ -d "$_clib" ]; then
                  for _entry in "$_clib"/*; do
                    _ename="$(basename "$_entry")"
                    if [ -e "$_entry" ] && [ ! -e "$_cuda_root/lib/$_ename" ]; then
                      ln -s "$_entry" "$_cuda_root/lib/$_ename"
                    fi
                  done
                fi
              done
              ln -s lib "$_cuda_root/lib64"
              for _tdir in sbsa-linux x86_64-linux; do
                ln -s ../../include "$_cuda_root/targets/$_tdir/include"
                ln -s ../../lib "$_cuda_root/targets/$_tdir/lib"
              done
            ''}

            _write_driver_launcher() {
              local _name="$1"
              local _persona="$2"
              local _extra_flag="$3"
              cat > "$out/bin/$_name" <<EOF
      #!${runtimeShell}
      export GPUCC_DRIVER_PERSONA="\''${GPUCC_DRIVER_PERSONA:-$_persona}"
      export GPUCC_CRT_DIR="\''${GPUCC_CRT_DIR:-$_crt_dirs}"
      export GPUCC_LIB_DIRS="\''${GPUCC_LIB_DIRS:-$_lib_dirs}"
      export GPUCC_DYNAMIC_LINKER="\''${GPUCC_DYNAMIC_LINKER:-$_dyn_linker}"
      export GPUCC_SYSTEM_INCLUDES="\''${GPUCC_SYSTEM_INCLUDES:-$_c_sys_inc}"
      export GPUCC_CXX_SYSTEM_INCLUDES="\''${GPUCC_CXX_SYSTEM_INCLUDES:-$_cxx_sys_inc}"
      export GPUCC_BINTOOLS_DIR="\''${GPUCC_BINTOOLS_DIR:-$out/bin:${targetBintools.bintools}/bin}"
      ${lib.optionalString (enableCudaTools && cudaPackages != null) ''export GPUCC_CUDA_ROOT="\''${GPUCC_CUDA_ROOT:-$_cuda_root}"''}
      ${lib.optionalString (ptxasPath != "") ''export PTXAS="\''${PTXAS:-${ptxasPath}}"''}
      exec -a "$_name" "${gpucc-proto}/bin/gpucc-ng" $_extra_flag "\$@"
      EOF
              chmod 0755 "$out/bin/$_name"
            }

            for _c_entry in gpucc-ng-cc cc gcc; do
              _write_driver_launcher "$_c_entry" "gcc" ""
            done
            _write_driver_launcher "clang" "clang" ""
            _write_driver_launcher "gpucc-ng" "gpucc-ng" ""

            for _cxx_entry in gpucc-ng-c++ c++ g++; do
              _write_driver_launcher "$_cxx_entry" "g++" ""
            done
            _write_driver_launcher "clang++" "clang++" ""

            for _nvcc_entry in nvcc gpucc-nvcc; do
              _write_driver_launcher "$_nvcc_entry" "nvcc" ""
            done

            # Expose ONLY external PTX->SASS / device-link / fatbin binary assemblers when `enableCudaTools`
            # is active — NEVER NVIDIA's proprietary `nvcc`, `.nvcc-wrapped`, `cudafe++`, or `cicc`!
            ${lib.optionalString (cudaNvccBin != null) ''
              for _cuda_asm in ptxas nvlink fatbinary bin2c; do
                if [ -e "${cudaNvccBin}/bin/$_cuda_asm" ]; then
                  ln -s "${cudaNvccBin}/bin/$_cuda_asm" "$out/bin/$_cuda_asm"
                fi
              done
            ''}

            # Standalone C preprocessor entrypoint (`$CPP`) backed directly by `gpucc-ng -E` (`gpucc-preproc`).
            _write_driver_launcher "cpp" "gcc" "-E"

            # Native clean-room assembler (`gpucc-as`) and parallel ELF64 linker (`gpucc-ld`).
            ln -s "${gpucc-proto}/bin/gpucc-as" "$out/bin/gpucc-as"
            ln -s "${gpucc-proto}/bin/gpucc-as" "$out/bin/as"
            ln -s "${gpucc-proto}/bin/gpucc-ld" "$out/bin/gpucc-ld"
            cat > "$out/bin/ld" <<EOF
      #!${runtimeShell}
      for _a in "\$@"; do
        case "\$_a" in
          -v | --version)
            echo "GNU ld (gpucc-ld ${gpucc-proto.version}) 2.42"
            exit 0
            ;;
        esac
      done
      exec "${gpucc-proto}/bin/gpucc-ld" "\$@"
      EOF
            chmod 0755 "$out/bin/ld"

            # Cycle-safe NUL-delimited `@response` expander invoked by Nixpkgs `cc-wrapper`
            # (symlink directly to the ELF binary `.gpucc-ng-unwrapped` so Linux preserves `argv[0]`).
            ln -s "${gpucc-proto}/bin/.gpucc-ng-unwrapped" "$out/bin/expand-response-params"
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
      ];
    };

    meta = {
      description = "100% native Clang-free C11/C++17/CUDA compiler, assembler & linker driver (gpucc-preproc + gpucc-ir + gpucc-as + gpucc-ld)";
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

      if [ -e "$out/bin/gcc" ] && [ ! -e "$out/bin/gpucc-ng-cc" ]; then
        ln -sf gcc "$out/bin/gpucc-ng-cc"
      fi
      if [ -e "$out/bin/g++" ] && [ ! -e "$out/bin/gpucc-ng-c++" ]; then
        ln -sf g++ "$out/bin/gpucc-ng-c++"
      fi
      for _tool in gpucc-ng nvcc gpucc-nvcc gpucc-as gpucc-ld as ld; do
        ln -sf "${unwrapped}/bin/$_tool" "$out/bin/$_tool"
      done
      ${lib.optionalString (cudaNvccBin != null) ''
        for _cuda_asm in ptxas nvlink fatbinary bin2c; do
          if [ -e "${unwrapped}/bin/$_cuda_asm" ] && [ ! -e "$out/bin/$_cuda_asm" ]; then
            ln -sf "${unwrapped}/bin/$_cuda_asm" "$out/bin/$_cuda_asm"
          fi
        done
      ''}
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
      targetCCWrapper
      targetBintools
      targetLibc
      ;
  };
  meta = (old.meta or { }) // {
    description = "100% native Clang-free Nix cc-wrapper driving gpucc-preproc, gpucc-ir, gpucc-as, and gpucc-ld";
    mainProgram = "gpucc-ng-cc";
  };
})
