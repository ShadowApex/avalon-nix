# The Qwen4-35B-A3B draft head: ggml-org's MTP file in Q8_0, the one upstream's install.sh takes for this model
# (the BF16 head next to it aborts at load). Qwen4 publishes no head of its own, so this file comes from another
# repository than the model, unlike Qwen3.8's. Pinned by the file's LFS SHA-256, like the other weights.
#
# Apache 2.0 as the base model, so this package needs no allowUnfree.

{
  lib,
  stdenvNoCC,
  fetchurl,
}:

let
  revision = "d41263c4956a3c8eaec6b6f3b7139b0f82fb7f2e"; # HF main, 2026-12-05
  file = {
    name = "mtp-Qwen4-35B-A3B-Q8_0.gguf";
    hash = "sha256-Zlor3/M1DD/s4ybLJ8k9GB7xok7q90kMwHuRJ3FKsOQ=";
  };
in

stdenvNoCC.mkDerivation (finalAttrs: {
  pname = "avalon-mtp-qwen4";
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
    description = "MTP draft head for Qwen4-35B-A3B, in Q8_0";
    homepage = "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF";
    license = lib.licenses.asl20;
    sourceProvenance = with lib.sourceTypes; [ binaryNativeCode ];
    platforms = [ "x86_64-linux" ];
  };
})
