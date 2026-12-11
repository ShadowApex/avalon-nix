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
  # so the pin stays a commit: the head of main on 2026-12-11, whose CMakeLists.txt still reports 0.8.0-dev.
  # A bump means re-pinning the unpacked archive's hash.
  #
  # The 40 commits since fb78456 touch no cmake file either: the DFlash2 drafter and the RDNA3 gated-delta
  # kernels of this range are new sources under ggml/src/ggml-cuda, which that cmake picks up with its globs
  # over *.cu and *.cuh, so no option this package sets has changed. What changed is what install.sh hands
  # the server at launch, which is the module's business: the MTP draft's vocabulary
  # (--spec-draft-vocab, and the headless draft heads it cuts), a vision projector for Qwen4, and
  # LPFchan's language-fix LoRA. The engine reads the draft vocabularies from the source tree, and no cmake
  # rule installs them, so postInstall takes them into $out.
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
    rev = "1e9a6d4701dfcd26fc563932b69584862d51bcfa";
    hash = "sha256-Dqz9l3anAtl8kMRHEMC5mA+wRL9tipQwSKbJkSVfIes=";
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

  # The token lists --spec-draft-vocab cuts an MTP draft's LM head to (Strata's, MIT, little-endian int32
  # ids for the 248,320-token Qwen tokenizer). Vendored in the source and installed by no cmake rule, so
  # they travel with the engine the service runs.
  postInstall = ''
    install -d $out/share/avalon/draft-vocab
    cp ${finalAttrs.src}/data/draft-vocab/*.bin $out/share/avalon/draft-vocab/
    install -Dm644 ${finalAttrs.src}/licenses/LICENSE-strata $out/share/licenses/avalon/LICENSE-strata
  '';

  meta = {
    description = "Inference server for Qwen3.8-Flash-Next and Qwen4-35B-A3B with the MoE experts in system RAM, on one AMD GPU (ROCm)";
    homepage = "https://github.com/freriadoc/Avalon";
    license = lib.licenses.mit;
    mainProgram = "llama-server";
    platforms = [ "x86_64-linux" ];
  };
})
