# Avalon's image encoder: the vision tower and its projector, the file llama.cpp's mtmd library reads to turn
# a picture into the rows the model places at the image tokens. Pinned by the file's LFS SHA-256, like the
# other weights. Qwen Community License, so unfree.
#
# The engine needs nothing added to build it: tools/server links mtmd, and the Avalon tree builds the tools,
# so llama-server already takes -mm and reports vision capabilities. Pictures are this file plus that flag.
#
# Avalon publishes no projector, so it takes Unsloth's: upstream's install.sh downloads this file next to the
# model (SKIP_VISION=1 leaves it out) and its launcher loads it with --no-mmproj-offload, and docs/vision.md
# measures it on a gfx1100 and a gfx1030. The whole Qwen3.8-Flash-Next line shares the tower: it and its
# merger come from the checkpoint the quants were made from, and its projection is 2560 wide, the embedding
# length of the qwen4exp architecture the Avalon quant uses.
#
# 449M parameters at 16 bits, 904 MB. Upstream keeps the encoder on the CPU so that its ~0.9 GiB of VRAM stays
# with the expert cache; services.avalon.vision.offload = true moves it onto the card.

{
  lib,
  stdenvNoCC,
  fetchurl,
}:

let
  revision = "f5d175de2cf7f720d45d6064019a81fcf056e986"; # HF main, 2026-11-13
  file = {
    name = "mmproj-F16.gguf";
    hash = "sha256-H3t/C5hM8GXGBDYMKcgJg2LtYbKQ2w/xLG82C7GoqYA=";
  };
in

stdenvNoCC.mkDerivation (finalAttrs: {
  pname = "avalon-mmproj";
  version = "f16";

  src = fetchurl {
    url = "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/${revision}/${file.name}";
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
    description = "Image encoder for Qwen3.8-Flash-Next, as a llama.cpp multimodal projector";
    homepage = "https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF";
    license = lib.licenses.unfreeRedistributable;
    sourceProvenance = with lib.sourceTypes; [ binaryNativeCode ];
    platforms = [ "x86_64-linux" ];
    unrestricted = true;
  };
})
