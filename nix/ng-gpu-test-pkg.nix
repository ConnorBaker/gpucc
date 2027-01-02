{
  lib,
  gpucc-proto,
  gpucc-ng-stdenv,
  spirv-tools,
  vulkan-validation-layers,
}:

gpucc-ng-stdenv.mkDerivation {
  pname = "gpucc-ng-gpu-test-pkg";
  version = "0.1.0";

  requiredSystemFeatures = [ "cuda" ];

  dontUnpack = true;

  nativeBuildInputs = [
    gpucc-proto
    spirv-tools
    vulkan-validation-layers
  ];

  buildPhase = ''
    runHook preBuild
    export HOME="$(mktemp -d)"
    export XDG_CACHE_HOME="$HOME/.cache"
    export VK_LAYER_PATH="${vulkan-validation-layers}/share/vulkan/explicit_layer.d"
    mkdir -p build

    # 1. Verify live hardware Vulkan 1.4 GPU enumeration inside the Nix sandbox
    #    (must discover a real GPU ICD via extra-sandbox-paths, NOT only CPU llvmpipe/lavapipe!).
    gpucc-vk probe | tee build/vk-probe.log
    if ! grep -Eq "Discrete GPU|Integrated GPU|NVIDIA|AMD|Radeon|Intel|Apple" build/vk-probe.log; then
      echo "gpucc-ng-gpu-test-pkg: ERROR: no hardware Vulkan 1.4 GPU visible inside Nix sandbox!" >&2
      echo "hint: pass --option extra-sandbox-paths \"/dev/nvidiactl /dev/nvidia0 /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia-modeset /dev/nvidia-caps /sys/module/nvidia /usr/share/glvnd /usr/lib/aarch64-linux-gnu\" (or /run/opengl-driver on NixOS)" >&2
      exit 1
    fi

    # 2. Validate all active SPIR-V 1.6 kernels with spirv-val --target-env vulkan1.4 and execute
    #    staged + zero-copy Vulkan 1.4 BDA monoid scans on the live GPU inside the Nix sandbox.
    gpucc-vk bench-scan 65536 | tee build/vk-bench-scan.log
    if ! grep -Eq "NVIDIA|AMD|Radeon|Intel|Apple" build/vk-bench-scan.log; then
      echo "gpucc-ng-gpu-test-pkg: ERROR: gpucc-vk bench-scan did not execute on a hardware GPU!" >&2
      exit 1
    fi

    # 3. Start an in-sandbox resident gpucc-ng micro-batch daemon on the live GPU and compile,
    #    link, and execute multi-TU C11 + C++17 programs through gpuccNgStdenv over GPUCC_SOCKET.
    sock="$HOME/gpucc-ng.sock"
    gpucc-ng --daemon --daemon-sock "$sock" >build/daemon.log 2>&1 &
    daemon_pid=$!
    trap 'gpucc-ng --daemon-stop --daemon-sock "$sock" 2>/dev/null || kill "$daemon_pid" 2>/dev/null || true' EXIT
    for _ in $(seq 1 50); do
      [ -S "$sock" ] && break
      sleep 0.05
    done
    test -S "$sock"
    export GPUCC_SOCKET="$sock"

    cat > build/math_tu.c <<'EOF'
    int dot4_c11(const int *a, const int *b) {
      return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
    }
    EOF

    cat > build/main_tu.cpp <<'EOF'
    extern "C" int dot4_c11(const int *a, const int *b);
    template <typename T, int N>
    constexpr T poly_sum() {
      T acc = 0;
      for (int i = 1; i <= N; ++i) acc += static_cast<T>(i * i);
      return acc;
    }
    int main() {
      const int a[4] = {2, 3, 5, 7};
      const int b[4] = {11, 13, 17, 19};
      const int d = dot4_c11(a, b); // 22 + 39 + 85 + 133 = 279
      constexpr int p = poly_sum<int, 5>(); // 55
      return (d + p == 334) ? 0 : 1;
    }
    EOF

    $CC -c build/math_tu.c -o build/math_tu.o
    $CXX -std=c++17 -c build/main_tu.cpp -o build/main_tu.o
    $CXX build/math_tu.o build/main_tu.o -o build/ng-sandbox-gpu-smoke
    ./build/ng-sandbox-gpu-smoke

    gpucc-ng --daemon-stop --daemon-sock "$sock"
    wait "$daemon_pid" || true
    trap - EXIT
    runHook postBuild
  '';

  installPhase = ''
    runHook preInstall
    install -Dm755 build/ng-sandbox-gpu-smoke "$out/bin/ng-sandbox-gpu-smoke"
    install -Dm644 build/vk-probe.log "$out/share/gpucc-ng/vk-probe.log"
    install -Dm644 build/vk-bench-scan.log "$out/share/gpucc-ng/vk-bench-scan.log"
    install -Dm644 build/daemon.log "$out/share/gpucc-ng/daemon.log"
    runHook postInstall
  '';

  meta = {
    description = "End-to-end verification of live hardware Vulkan 1.4 SPIR-V 1.6 GPU execution and gpuccNgStdenv daemon compilation inside the Nix sandbox";
    license = with lib.licenses; [
      mit
      asl20
    ];
    platforms = [
      "x86_64-linux"
      "aarch64-linux"
    ];
  };
}
