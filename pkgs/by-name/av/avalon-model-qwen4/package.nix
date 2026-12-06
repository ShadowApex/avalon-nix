# Qwen4-35B-A3B's model payload: the three IQ4_K shards - the third one is the per-layer n-gram embedding table
# (PLE) in Q5_1 - and the license, with ggml-org's draft head linked into MTP/. Avalon ships no expert ranking for
# this model and no vision projector (upstream's install.sh downloads neither: its mmproj is untried with Avalon),
# so there is nothing else to pin here.
#
# Pass mtpPackage (pkgs.avalon-mtp-qwen4) to get the MTP/ directory the service passes to -md.
#
# Apache 2.0, as the base model Qwen/Qwen4-35B-A3B: unlike avalon-model, this one is free and needs no allowUnfree.
#
# ~39 GiB of downloads; building it alone (nix build .#avalon-model-qwen4) is how to warm the cache before switching
# a machine over. Nothing is fetched at build time: each file is pinned to the HF revision by its LFS SHA-256, so a
# bump re-pins the hashes. The output symlinks its files into the store rather than copying them.

{
  lib,
  stdenvNoCC,
  fetchurl,
  mtpPackage ? null,
}:

let
  revision = "3746551252c0f25284614cb1c70945dd06e45ace"; # HF main, 2026-12-05
  baseUrl = "https://huggingface.co/freriadoc/Qwen4-35B-A3B-Avalon-GGUF/resolve/${revision}";
  mtpName = "mtp-Qwen4-35B-A3B-Q8_0.gguf";

  files = [
    {
      name = "Qwen4-35B-A3B-Avalon-IQ4K-00001-of-00003.gguf";
      hash = "sha256-LpZE3DzXYp2z9PzSTY+/P7UYoyj3b+Fmah5AjduCdTY=";
    }
    {
      name = "Qwen4-35B-A3B-Avalon-IQ4K-00002-of-00003.gguf";
      hash = "sha256-quwjZpKi4MwyLToIWtnLkOlvn81Vszo3IANmXQZs8RE=";
    }
    {
      name = "Qwen4-35B-A3B-Avalon-IQ4K-00003-of-00003.gguf";
      hash = "sha256-ZPBPBt0h/HWwkgSlgcECYTn4zJk2HgpOEqtCY2cVXI8=";
    }
    {
      name = "LICENSE";
      hash = "sha256-u+3D/aMwWCC5dyZfAbhhnYdXCmc53jpVgsNGSEDx5Xo=";
    }
  ];
in

stdenvNoCC.mkDerivation (finalAttrs: {
  pname = "avalon-model-qwen4";
  version = "iq4k";

  srcs = map (
    f:
    fetchurl {
      url = "${baseUrl}/${f.name}";
      hash = f.hash;
    }
  ) files;

  dontUnpack = true;

  # The store paths carry a hash prefix, so each file is linked under its own name: llama.cpp resolves
  # the split shards by exact sibling names.
  installPhase = ''
    runHook preInstall
    mkdir -p $out
  ''
  + lib.concatStringsSep "\n" (
    lib.zipListsWith (f: path: "ln -s ${path} $out/${f.name}") files finalAttrs.srcs
    ++ lib.optionals (mtpPackage != null) [
      "mkdir -p $out/MTP"
      "ln -s ${mtpPackage}/${mtpName} $out/MTP/"
    ]
  )
  + "\nrunHook postInstall\n";

  meta = {
    description = "Qwen4-35B-A3B in the Avalon IQ4_K / IQ5_K / IQ6_K quantization, with its PLE table";
    homepage = "https://huggingface.co/freriadoc/Qwen4-35B-A3B-Avalon-GGUF";
    license = lib.licenses.asl20;
    sourceProvenance = with lib.sourceTypes; [ binaryNativeCode ];
    platforms = [ "x86_64-linux" ];
  };
})
