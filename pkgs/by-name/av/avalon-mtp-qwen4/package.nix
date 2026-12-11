# The Qwen4-35B-A3B draft head: the MTP file of the Avalon quantization in Q8_0, what install.sh takes for this
# model since 2026-12-08. Like Qwen3.8's head it carries no embeddings and no LM head of its own - it takes the
# target's, its LM head cut to the draft vocabulary at load (--spec-draft-vocab,
# services.avalon.draftVocab) - so it sits in the model's own repository, where ggml-org's full head (whose BF16
# sibling aborts at load) used to come from. Pinned by the file's LFS SHA-256, like the other weights.
#
# Apache 2.0 as the base model, so this package needs no allowUnfree.

{
  lib,
  stdenvNoCC,
  fetchurl,
}:

let
  revision = "60ea254ef35e4ef918cbcec35a08240c65facf30"; # HF main, 2026-12-09; the shards are those of 2026-12-05
  file = {
    name = "MTP/mtp-Qwen4-35B-A3B-shared-Q8_0.gguf";
    hash = "sha256-8t+z1NgrTFiJd2aNKq1mZJmgPCa5UoJgi/Zkif09eKM=";
  };
in

stdenvNoCC.mkDerivation (finalAttrs: {
  pname = "avalon-mtp-qwen4";
  version = "shared-q8_0";

  src = fetchurl {
    url = "https://huggingface.co/freriadoc/Qwen4-35B-A3B-Avalon-GGUF/resolve/${revision}/${file.name}";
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
    description = "MTP draft head without embeddings or an LM head of its own for Qwen4-35B-A3B, in Q8_0";
    homepage = "https://huggingface.co/freriadoc/Qwen4-35B-A3B-Avalon-GGUF";
    license = lib.licenses.asl20;
    sourceProvenance = with lib.sourceTypes; [ binaryNativeCode ];
    platforms = [ "x86_64-linux" ];
  };
})
