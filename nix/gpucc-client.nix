{
  lib,
  stdenv,
}:

stdenv.mkDerivation {
  pname = "gpucc-client";
  version = "0.1.0";

  src = lib.fileset.toSource {
    root = ./..;
    fileset = lib.fileset.unions [
      ../src/gpucc_client.c
      ../LICENSE
    ];
  };

  dontConfigure = true;

  buildPhase = ''
    runHook preBuild
    $CC -O2 -Wall -Wextra src/gpucc_client.c -o gpucc-client
    runHook postBuild
  '';

  installPhase = ''
    runHook preInstall
    install -Dm755 gpucc-client $out/bin/gpucc-client
    runHook postInstall
  '';

  meta = {
    description = "Zero-CUDA Unix-socket client for the resident gpucc GPU C compiler daemon";
    homepage = "https://github.com/kklemon/gpucc";
    license = lib.licenses.mit;
    platforms = [
      "x86_64-linux"
      "aarch64-linux"
    ];
    mainProgram = "gpucc-client";
  };
}
