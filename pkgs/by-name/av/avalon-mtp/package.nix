# Avalon's MTP draft head: the small draft model that the server shares the main model's expert cache with.
# It carries no LM head of its own: it takes the target's, cut to the draft vocabulary at load
# (--spec-draft-vocab, services.avalon.draftVocab), which is what install.sh downloads since 2026-12-08.
# The file beside it, with its own head cut to 65,536 French and English tokens, is for launchers that
# predate that flag. Pinned to the same Hugging Face revision as avalon-model, by the file's LFS SHA-256.
# Qwen Community License, so unfree.

{
  lib,
  stdenvNoCC,
  fetchurl,
}:

let
  revision = "b0dce3e5f9a6c9f4289a679d63359348d68f5181"; # HF main, 2026-12-08; the shards are those of 2026-10-23
  file = {
    name = "MTP/mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-nohead.gguf";
    hash = "sha256-pNUaGzbFJqJRsVYO/8Zjv059ZChL/G31hZB7cx4yp04=";
  };
in

stdenvNoCC.mkDerivation (finalAttrs: {
  pname = "avalon-mtp";
  version = "iq3k-iq4nl-nohead";

  src = fetchurl {
    url = "https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF/resolve/${revision}/${file.name}";
    hash = file.hash;
  };

  dontUnpack = true;

  installPhase = ''
    runHook preInstall
    mkdir -p $out
    ln -s $src $out/${baseNameOf file.name}
    runHook postInstall
  '';

  meta = {
    description = "MTP draft head without an LM head of its own for the Avalon IQ3_KS hybrid quantization of Qwen3.8-Flash-Next";
    homepage = "https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF";
    license = lib.licenses.unfreeRedistributable;
    sourceProvenance = with lib.sourceTypes; [ binaryNativeCode ];
    platforms = [ "x86_64-linux" ];
    unrestricted = true;
  };
})
