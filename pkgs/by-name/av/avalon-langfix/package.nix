# LPFchan's language-fix LoRA for Qwen4-35B-A3B: 17.7 MiB on the LM head alone (output.weight, rank 37, alpha 37),
# against that model's drift into Han characters and stray English when answering in other languages. install.sh
# downloads it beside the model (SKIP_LANGFIX=1 leaves it out) and its launcher applies it only when asked:
# AVALON_LANGFIX=1 for --lora, a strength such as 0.5 for --lora-scaled. Upstream measures Han characters outside
# Japanese 7 of 18 answers down to 1 of 18, perplexity +0.9 % on Strata's quality set, generation unchanged - hence
# off by default there and here. Pinned by the file's LFS SHA-256, like the other weights.
#
# Apache 2.0 as the base model Qwen/Qwen4-35B-A3B, so this package needs no allowUnfree.

{
  lib,
  stdenvNoCC,
  fetchurl,
}:

let
  revision = "b34eb577a3a488f593a992c8f7a2f82cbf940a67"; # HF main, 2026-12-08
  file = {
    name = "qwen4-35b-a3b-multilingual-fix.gguf";
    hash = "sha256-sSb3s5zpCcqrNLqauetetdadNgu9VvU2cyb0nkiXlVQ=";
  };
in

stdenvNoCC.mkDerivation (finalAttrs: {
  pname = "avalon-langfix";
  version = "3.2";

  src = fetchurl {
    url = "https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA/resolve/${revision}/${file.name}";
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
    description = "Language-fix LoRA for Qwen4-35B-A3B, on its LM head alone";
    homepage = "https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA";
    license = lib.licenses.asl20;
    sourceProvenance = with lib.sourceTypes; [ binaryNativeCode ];
    platforms = [ "x86_64-linux" ];
  };
})
