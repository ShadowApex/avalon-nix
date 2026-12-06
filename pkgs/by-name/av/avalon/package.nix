# Avalon: the llama.cpp fork that runs Qwen3.8-Flash-Next and Qwen4-35B-A3B with the experts in system RAM
# (Linux, ROCm). One build serves either model.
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
  # so the pin stays a commit: the head of main on 2026-12-05, whose CMakeLists.txt still reports 0.8.0-dev.
  # A bump means re-pinning the unpacked archive's hash.
  #
  # The 20 commits since 525aff2 touch no cmake file: Qwen4-35B-A3B support (the qwen4 model, and IQ4_K /
  # IQ5_K / IQ6_K ported from ik_llama.cpp at Avalon's own type ids) is new kernels and new sources, taken by
  # ggml-cuda's globs over *.cu, *.cuh and template-instances/mmq*.cu. No cmake option this package sets has
  # changed, and no flag install.sh hands llama-server changed for Qwen3.8.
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
    rev = "fb78456b19a0ab5f319b9a8d0ccd18b74b0b61f2";
    hash = "sha256-sLQAhUDRrubwAHsg6J6KjE0kiihoPDn/JSi7gzs5Aa0=";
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
    # GGML_NATIVE off takes every x86 ISA option off with it: they default to INS_ENB, which cmake clears
    # under SOURCE_DATE_EPOCH. The CPU backend then builds for baseline x86-64, and part of the hosted
    # MoE's experts is computed there - upstream's install.sh asks for AVX2 outright. So name the ISAs
    # (x86-64-v3) rather than turning GGML_NATIVE on, which would tie the build to the build machine.
    (cmakeBool "GGML_AVX" true)
    (cmakeBool "GGML_AVX2" true)
    (cmakeBool "GGML_BMI2" true)
    (cmakeBool "GGML_FMA" true)
    (cmakeBool "GGML_F16C" true)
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
    description = "Inference server for Qwen3.8-Flash-Next and Qwen4-35B-A3B with the MoE experts in system RAM, on one AMD GPU (ROCm)";
    homepage = "https://github.com/freriadoc/Avalon";
    license = lib.licenses.mit;
    mainProgram = "llama-server";
    platforms = [ "x86_64-linux" ];
  };
})
