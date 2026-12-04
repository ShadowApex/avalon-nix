# Avalon: the llama.cpp fork that runs Qwen3.8-Flash-Next with the experts in system RAM (Linux, ROCm).
# The model and the MTP draft head are separate packages, and the flags the launcher passes are the
# NixOS module's business.
#
#   pkgs.callPackage ./package.nix { hipArchs = [ "gfx1100" "gfx1201" ]; }
#
# The kernels are tuned on a gfx1100 (RX 7900 XT); another RDNA3 target builds with the source's own
# warning. The default set adds gfx1151 (Ryzen AI MAX / Strix Halo, RDNA3.5): upstream's install.sh
# refuses APUs, but the fork's own ROCm CI runs gfx1151. RDNA4 (gfx1201 / gfx1200) is accepted by
# install.sh and reported working, but unmeasured upstream and without the RDNA3-only chunked prompt GDN
# kernel, so it is left out of the default set. The build needs no network: the UI is
# disabled rather than downloaded, and the fork vendors its httplib.

{
  lib,
  stdenv,
  fetchFromGitHub,
  cmake,
  ninja,
  pkg-config,
  openssl,
  rocmPackages,
  hipArchs ? [
    "gfx1100"
    "gfx1101"
    "gfx1102"
    "gfx1151"
  ],
}:

let
  inherit (lib)
    cmakeBool
    cmakeFeature
    optionals
    ;

  # The repository's two tags (main-b11524, main-b11532) point at commits of October, well behind main,
  # so the pin stays a commit: the head of main on 2026-12-02, whose CMakeLists.txt reports 0.8.0-dev.
  # A bump means re-pinning the unpacked archive's hash.
  #
  # The 25 commits since dd02d7d touch two cmake files: scripts/ui-assets.cmake, which accepts the split
  # SvelteKit asset layout, and tests/CMakeLists.txt. The UI and the tests stay off here, so no cmake option
  # this package sets has changed. The one new kernel file is a header, moe-f16.cuh, taken by upstream's own
  # glob over the *.cuh of ggml-cuda.
  #
  # Upstream now recommends ROCm 10.2.0 (AMD's TheRock archive, no root) and still measures 7.2.4, which
  # is what nixpkgs ships here; the difference is the ROCm tree the engine is compiled against, not the
  # cmake call. The -isystem $ROCM_PATH/include upstream added for hosts that ship HIP's headers in
  # /usr/include/hip is moot in the sandbox.
  version = "0.8.0-dev";
in

stdenv.mkDerivation (finalAttrs: {
  pname = "avalon";
  inherit version;

  src = fetchFromGitHub {
    owner = "freriadoc";
    repo = "Avalon";
    rev = "525aff21ed2d3b41cfc895c0796a2be02c7936a2";
    hash = "sha256-dUEnTXt9p8MRv/DGl/5JWRSDJR8EM0DD3Mk94WrJ/+I=";
  };

  nativeBuildInputs = [
    cmake
    ninja
    pkg-config
  ];

  buildInputs = [
    openssl
  ]
  ++ optionals stdenv.hostPlatform.isLinux [
    rocmPackages.clr
    rocmPackages.hipblas
    rocmPackages.rocblas
  ];

  cmakeFlags = [
    (cmakeBool "LLAMA_BUILD_SERVER" true)
    (cmakeBool "LLAMA_BUILD_COMMON" true)
    # The server lives under tools/, so the tools tree has to be built; its other binaries come along
    # (llama-cli, quantize, gguf-split), and llama-server needs libllama-server-impl.so from the same tree.
    (cmakeBool "LLAMA_BUILD_TOOLS" true)
    (cmakeBool "LLAMA_BUILD_TESTS" false)
    (cmakeBool "LLAMA_BUILD_EXAMPLES" false)
    (cmakeBool "LLAMA_BUILD_APP" false)
    (cmakeBool "LLAMA_BUILD_UI" false)
    (cmakeBool "LLAMA_USE_PREBUILT_UI" false)
    (cmakeBool "LLAMA_OPENSSL" true)
    (cmakeBool "BUILD_SHARED_LIBS" true)
    (cmakeBool "CMAKE_SKIP_BUILD_RPATH" true)
    (cmakeBool "GGML_NATIVE" false)
    (cmakeBool "GGML_HIP" true)
    (cmakeFeature "CMAKE_HIP_COMPILER" "${rocmPackages.llvm.clang}/bin/clang")
    (cmakeFeature "CMAKE_HIP_ARCHITECTURES" (lib.concatStringsSep ";" hipArchs))
  ];

  # What ggml's HIP cmake reads to find the ROCm tree and the device bitcode.
  env = {
    ROCM_PATH = "${rocmPackages.clr}";
    HIP_DEVICE_LIB_PATH = "${rocmPackages.rocm-device-libs}/amdgcn/bitcode";
  };

  meta = {
    description = "Inference server for Qwen3.8-Flash-Next with the MoE experts in system RAM, on one AMD GPU (ROCm)";
    homepage = "https://github.com/freriadoc/Avalon";
    license = lib.licenses.mit;
    mainProgram = "llama-server";
    platforms = [ "x86_64-linux" ];
  };
})
