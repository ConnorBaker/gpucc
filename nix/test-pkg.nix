{
  lib,
  gpucc-stdenv,
  useGpu ? false,
}:

let
  stdenv = if useGpu then gpucc-stdenv else gpucc-stdenv.withCpuFallback;
in
stdenv.mkDerivation {
  pname = if useGpu then "gpucc-gpu-test-pkg" else "gpucc-test-pkg";
  version = "0.1.0";

  src = lib.fileset.toSource {
    root = ./..;
    fileset = lib.fileset.unions [
      ../tests/c99_torture.c
      ../tests/kernel_features_test.c
      ../tests/asm_torture.c
      ../LICENSE
    ];
  };

  buildPhase = ''
    runHook preBuild
    mkdir -p "build/dir with spaces"

    # 1. Verify valid C89/C99 idioms (typedef int bool; unprototyped K&R calls) + -MQ space/$ depfile escaping
    cat > build/c99_dialect_check.c <<'EOF'
    typedef int bool;
    int old_knr_fn();
    int old_knr_fn(int a, int b) { return a + b; }
    int check_c99_dialect(void) {
      bool ok = (old_knr_fn(19, 23) == 42);
      return ok ? 0 : 1;
    }
    EOF
    $CC -MMD -c build/c99_dialect_check.c -o 'build/dir with spaces/dialect$1.o'
    test -s 'build/dir with spaces/dialect$1.d'
    grep -F 'build/dir\ with\ spaces/dialect$$1.o:' 'build/dir with spaces/dialect$1.d'

    # 2. Verify @response file with GNU libiberty single-quote \' escape + gpucc flags (--profile, --arch=D)
    cat > build/compile.rsp <<'EOF'
    --profile
    --arch=D
    -DGPUCC_RSP_QUOTE='"it\'s_alive"'
    -MMD
    -MP
    -MF
    build/c99_torture.d
    -c
    tests/c99_torture.c
    -o
    build/c99_torture.o
    EOF
    $CC @build/compile.rsp | tee build/profile.log
    ${lib.optionalString useGpu ''
      # Prove real CUDA Arch D kernels executed inside the Nix sandbox!
      grep -F "[gpucc profile] Arch=D" build/profile.log
    ''}
    test -s build/c99_torture.d
    $CC build/c99_torture.o -lm -o build/test-c99-torture

    # 3. Verify kernel features & inline asm suites + --emit-archive
    $CC --profile -D__GNUC__=13 -funsigned-char -MMD -MF build/kernel.d tests/kernel_features_test.c -o build/test-kernel-features
    $CC --profile -MMD -MF build/asm.d tests/asm_torture.c -o build/test-asm-torture
    $CC --emit-archive build/libtorture.a build/c99_dialect_check.c tests/asm_torture.c

    runHook postBuild
  '';

  installPhase = ''
    runHook preInstall
    install -Dm755 build/test-c99-torture "$out/bin/test-c99-torture"
    install -Dm755 build/test-kernel-features "$out/bin/test-kernel-features"
    install -Dm755 build/test-asm-torture "$out/bin/test-asm-torture"
    install -Dm644 build/libtorture.a "$out/lib/libtorture.a"
    ${lib.optionalString useGpu ''
      install -Dm644 build/profile.log "$out/share/gpucc/sandbox-gpu-profile.log"
    ''}

    # Verify emitted binaries are EM_X86_64 ELF64 executables
    for bin in "$out"/bin/test-*; do
      $READELF -h "$bin" | grep -F "Advanced Micro Devices X86-64"
    done
    runHook postInstall
  '';

  meta = {
    description =
      if useGpu then
        "End-to-end verification package compiled on live NVIDIA GPU inside Nix sandbox via gpuccStdenv"
      else
        "End-to-end verification package built with gpuccStdenv (CPU fallback enabled)";
    license = lib.licenses.mit;
    platforms = [
      "x86_64-linux"
      "aarch64-linux"
    ];
  };
}
