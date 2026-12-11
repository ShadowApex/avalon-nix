# Qwen4-35B-A3B's image encoder: the vision tower and its projector as a llama.cpp multimodal projector, in Q8_0 -
# ggml-org's file, which install.sh downloads for this model since 2026-12-08 (the Avalon quant publishes none of its
# own, as with Qwen3.8). docs/vision.md measures it as it is against the Avalon IQ4_K shards, and it wants 0.6 GB of
# RAM where Unsloth's F16 projector of the Qwen3.8 line wants 0.9. Its encoder stays on the CPU the same way
# (services.avalon.vision.offload moves it onto the card). Pinned by the file's LFS SHA-256, like the other weights.
#
# Apache 2.0 as the base model Qwen/Qwen4-35B-A3B, so this package needs no allowUnfree.

{
  lib,
  stdenvNoCC,
  fetchurl,
}:

let
  revision = "a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11"; # HF main, 2026-12-07
  file = {
    name = "mmproj-Qwen4-35B-A3B-Q8_0.gguf";
    hash = "sha256-qaep94Knhlv33wY4FNDHkU1Mcml5w5f5vK172KecxJE=";
  };
in

stdenvNoCC.mkDerivation (finalAttrs: {
  pname = "avalon-mmproj-qwen4";
  version = "q8_0";

  src = fetchurl {
    url = "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/${revision}/${file.name}";
    hash = file.hash;
  };

  dontUnpack = true;

  installPhase = ''
    runHook preInstall
    mkdir -p $out
    ln -s $src $out/${file.name}
    runHook postInstall
  '';

  meta = {
    description = "Image encoder for Qwen4-35B-A3B, as a llama.cpp multimodal projector, in Q8_0";
    homepage = "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF";
    license = lib.licenses.asl20;
    sourceProvenance = with lib.sourceTypes; [ binaryNativeCode ];
    platforms = [ "x86_64-linux" ];
  };
})
