{
  lib,
  stdenv,
  rustPlatform,
  runtimeShell,
  coreutils,
  vulkan-loader,
  spirv-tools,
  vulkan-validation-layers,
  mesa,
  libx11,
  libxext,
  libdrm,
  libglvnd,
  llvmPackages,
  doCheck ? true,
}:

let
  hostMultiarch =
    if stdenv.hostPlatform.isx86_64 then
      "x86_64-linux-gnu"
    else if stdenv.hostPlatform.isAarch64 then
      "aarch64-linux-gnu"
    else
      "";
  vkSupportLibs = lib.makeLibraryPath [
    libx11
    libxext
    libdrm
    libglvnd
  ];
  vkRuntimeRpath = "${lib.makeLibraryPath [ vulkan-loader ]}:${vkSupportLibs}:/run/opengl-driver/lib";
in
rustPlatform.buildRustPackage {
  pname = "gpucc-proto";
  version = "0.1.0";

  src = lib.fileset.toSource {
    root = ../proto;
    fileset = lib.fileset.difference (lib.fileset.unions [
      ../proto/Cargo.toml
      ../proto/Cargo.lock
      ../proto/gpucc-driver
      ../proto/gpucc-preproc
      ../proto/gpucc-ir
      ../proto/gpucc-ld
      ../proto/gpucc-vk
      ../proto/gpucc-hal
      ../proto/gpucc-ng
      ../proto/gpucc-clang-bridge
    ]) (lib.fileset.maybeMissing ../proto/target);
  };

  cargoLock = {
    lockFile = ../proto/Cargo.lock;
  };

  inherit doCheck;

  nativeCheckInputs = [
    spirv-tools
    vulkan-loader
    vulkan-validation-layers
    mesa
    llvmPackages.clang
  ];

  preCheck = ''
    export HOME="$(mktemp -d)"
    export XDG_CACHE_HOME="$HOME/.cache"
    export GPUCC_PURE_SANDBOX=1
    export GPUCC_CLANG_BIN="${llvmPackages.clang.cc}/bin/clang++"
    _c_sys=""
    for _f in "${llvmPackages.clang}/nix-support/cc-cflags" "${llvmPackages.clang}/nix-support/libc-cflags"; do
      [ -f "$_f" ] && _c_sys="$_c_sys $(tr '\n' ' ' < "$_f")"
    done
    export GPUCC_CLANG_SYSTEM_ARGS="$_c_sys"
    if [ -f "${llvmPackages.clang}/nix-support/libcxx-cxxflags" ]; then
      export GPUCC_CLANG_CXX_SYSTEM_ARGS="$(tr '\n' ' ' < "${llvmPackages.clang}/nix-support/libcxx-cxxflags")"
    fi
    export LD_LIBRARY_PATH="${lib.makeLibraryPath [ vulkan-loader mesa ]}:${vkSupportLibs}"
    export VK_LAYER_PATH="${vulkan-validation-layers}/share/vulkan/explicit_layer.d"
    lvp_icd="$(ls ${mesa}/share/vulkan/icd.d/lvp_icd.*.json | head -n1)"
    export VK_ICD_FILENAMES="$lvp_icd"
  '';

  # `gpucc-vk` and `gpucc-ng` load `libvulkan.so.1` via zero-dependency runtime `dlopen`:
  # 1. Append `vulkan-loader` (+ `libx11`/`libxext`/`libdrm`/`libglvnd` and `/run/opengl-driver/lib`)
  #    to `DT_RUNPATH` after `fixupPhase`'s `--shrink-rpath`.
  # 2. Wrap `gpucc-ng` and `gpucc-vk` (keeping `.gpucc-ng-unwrapped` / `.gpucc-vk-unwrapped` for raw zero-wrapper
  #    benchmarks) so non-NixOS hosts stage a `0700` `CWE-377`-safe NVIDIA Vulkan ICD directory without leaking
  #    system `/usr/lib/.../libc.so.6` into `LD_LIBRARY_PATH`, and register Mesa `lavapipe` alongside any GPU ICD.
  postFixup = ''
    _lvp_icd="$(ls ${mesa}/share/vulkan/icd.d/lvp_icd.*.json | head -n1)"
    for _tool in gpucc-ng gpucc-vk; do
      _bin="$out/bin/$_tool"
      _raw="$out/bin/.$_tool-unwrapped"
      if [ -f "$_bin" ]; then
        patchelf --add-rpath "${vkRuntimeRpath}" "$_bin"
        mv "$_bin" "$_raw"
        cat > "$_bin" <<EOF
#!${runtimeShell}
set -eu
_cu="${coreutils}/bin"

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

_extra_icds="$_lvp_icd"
_ephem=""
_non_nixos_vk=0
if [ -z "\''${VK_ICD_FILENAMES:-}" ] && [ -z "\''${VK_DRIVER_FILES:-}" ] && [ ! -e /run/opengl-driver/share/vulkan/icd.d/nvidia_icd.json ]; then
  for _d in /usr/lib/${hostMultiarch} /lib/${hostMultiarch} /usr/lib64 /lib64 /usr/local/nvidia/lib64; do
    if [ -e "\$_d/libGLX_nvidia.so.0" ]; then
      _priv=""
      if [ -n "\''${XDG_RUNTIME_DIR:-}" ] && _is_safe_own_dir "\$XDG_RUNTIME_DIR" && _ensure_private_0700 "\$XDG_RUNTIME_DIR/gpucc-vk-private"; then
        _priv="\$XDG_RUNTIME_DIR/gpucc-vk-private"
      elif [ -n "\''${HOME:-}" ] && [ "\$HOME" != "/homeless-shelter" ] && _is_safe_own_dir "\$HOME"; then
        "\$_cu/mkdir" -p "\$HOME/.cache" 2>/dev/null || true
        if _is_safe_own_dir "\$HOME/.cache" && _ensure_private_0700 "\$HOME/.cache/gpucc-vk-private"; then
          _priv="\$HOME/.cache/gpucc-vk-private"
        fi
      fi
      if [ -z "\$_priv" ]; then
        _ephem="\$("\$_cu/mktemp" -d "\''${TMPDIR:-/tmp}/gpucc-vk-rt.XXXXXXXXXX")"
        _priv="\$_ephem"
      fi
      _drv_dir="\$_priv/vk-driver-v2"
      if ! { _is_safe_own_dir "\$_drv_dir" && [ -f "\$_drv_dir/nvidia_icd.json" ] && [ -L "\$_drv_dir/libGLX_nvidia.so.0" ] && [ "\$("\$_cu/readlink" "\$_drv_dir/libGLX_nvidia.so.0" 2>/dev/null)" = "\$_d/libGLX_nvidia.so.0" ]; }; then
        _stage="\$("\$_cu/mktemp" -d "\$_priv/.vk-stage.XXXXXXXXXX")"
        "\$_cu/chmod" 0700 "\$_stage"
        for _so in "\$_d"/libGLX_nvidia.so* "\$_d"/libEGL_nvidia.so* "\$_d"/libcuda.so* "\$_d"/libnvidia-*.so*; do
          [ -e "\$_so" ] && "\$_cu/ln" -sf "\$_so" "\$_stage/\$("\$_cu/basename" "\$_so")"
        done
        cat > "\$_stage/nvidia_icd.json" <<JSON
{"file_format_version":"1.0.1","ICD":{"library_path":"\$_drv_dir/libGLX_nvidia.so.0","api_version":"1.4.0"}}
JSON
        "\$_cu/rm" -rf "\$_drv_dir"
        "\$_cu/mv" -Tf "\$_stage" "\$_drv_dir" 2>/dev/null || "\$_cu/rm" -rf "\$_stage"
      fi
      if _is_safe_own_dir "\$_drv_dir" && [ -f "\$_drv_dir/nvidia_icd.json" ]; then
        export LD_LIBRARY_PATH="\$_drv_dir:${vkSupportLibs}\''${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
        _extra_icds="\$_drv_dir/nvidia_icd.json:\$_extra_icds"
        _non_nixos_vk=1
      fi
      break
    fi
  done
fi

if [ -z "\''${VK_ICD_FILENAMES:-}" ] && [ -z "\''${VK_DRIVER_FILES:-}" ]; then
  if [ "\$_non_nixos_vk" -eq 1 ]; then
    export VK_DRIVER_FILES="\$_extra_icds"
  else
    export VK_ADD_DRIVER_FILES="\$_extra_icds\''${VK_ADD_DRIVER_FILES:+:\$VK_ADD_DRIVER_FILES}"
  fi
fi

if [ -n "\$_ephem" ]; then
  trap '"\$_cu/rm" -rf "\$_ephem"' EXIT INT TERM
  "$_raw" "\$@"
  exit \$?
fi

exec "$_raw" "\$@"
EOF
        chmod 0755 "$_bin"
      fi
    done
  '';

  meta = {
    description = "Next-gen multi-target C/C++/CUDA algebraic compiler, zero-.o SealedMemfd linker, and Vulkan 1.4 SPIR-V engine";
    license = with lib.licenses; [
      mit
      asl20
    ];
    platforms = [
      "x86_64-linux"
      "aarch64-linux"
    ];
    mainProgram = "gpucc-ng";
  };
}
