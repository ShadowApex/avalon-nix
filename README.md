# Avalon on NixOS

[Avalon](https://github.com/freriadoc/Avalon) is a llama.cpp fork that serves a large MoE on a single AMD
card: the weights are memory-mapped from system RAM and only a subset of the experts is resident on the
GPU. This flake packages the ROCm engine, the two models Avalon supports — `qwen3.8` (Qwen3.8-Flash-Next,
the model upstream tunes on) and `qwen4` (Qwen4-35B-A3B) — with their MTP draft heads, the image encoder of
the Qwen3.8 line, and a NixOS service. Every source is pinned by commit or Hugging Face revision with its
own hash, and the build needs no network.

## Requirements

- **GPU**: RDNA3 with 20 GiB+ of VRAM — upstream measures `gfx1100` (RX 7900 XT/XTX). A `gfx1151` APU,
  RDNA4 (`gfx1201`/`gfx1200`) and RDNA2 (`gfx1030`) are reported working by users but unmeasured upstream.
  Below 20 GiB of VRAM the 256k context with MTP may not fit: set `maxContext = 65536`.
- **RAM**: `qwen3.8` — 16 GiB is upstream's floor, 32 GiB is comfortable; `qwen4` — 64 GiB, where its 20.5
  GiB of experts and 15.4 GiB embedding table live. A gfx1151 host wants 64 GiB too, since the card has no
  VRAM and maps system RAM through the GTT (~50% by default; raise it with
  `boot.kernelParams = [ "ttm.pages_limit=26214400" ]`). gfx1151 also wants kernel 6.18.4+.
- **Disk**: ~98 GiB for `qwen3.8` (89 GiB of weights plus the build), ~44 GiB for `qwen4`.

## NixOS module

```nix
{ inputs, ... }:
{
  imports = [ inputs.avalon.nixosModules.avalon ];
  nixpkgs.overlays = [ inputs.avalon.overlays.default ];
  nixpkgs.config.allowUnfree = true;   # the Qwen3.8 weights are redistributable, not free

  services.avalon = {
    enable = true;
    model = "qwen3.8";                 # or "qwen4"

    # What upstream's install.sh measures on its own machine and Nix cannot read. Declaring it
    # derives the card-appropriate defaults and turns install.sh's checks into assertions (which stop
    # the system from evaluating) and warnings; hardware.strict = false waves them through.
    hardware = {
      ramGb = 64;
      vramGb = 24;
      gpu = "gfx1100";
      avx2 = true;
    };

    openFirewall = false;              # the server binds 127.0.0.1:8080
  };
}
```

`hardware` sets, via `mkDefault`, `hipArchs` to the card's one ISA, `launchBlocking` on gfx1151,
`hipMaxHwQueues` to 5 on RDNA3/RDNA4, and `maxContext` down to 65536 under 20 GiB of VRAM; a value set
beside any of these wins. Left unset, no default is derived and the host's RAM, VRAM and card go
unchecked — an RDNA4 or RDNA2 host then asks for its own ISA in `hipArchs` explicitly.

The unit runs `llama-server` as the `avalon` user from `/var/lib/avalon`, with `/dev/kfd` and `/dev/dri`,
`LimitMEMLOCK=infinity` (ROCm pins the resident experts), `MemorySwapMax = "0"`, and no start timeout — the
first prompt loads the graph and fills the expert cache, which takes minutes on a small card. It also writes
three kernel memory sysctls host-wide. Check the server with:

```console
$ curl -s http://127.0.0.1:8080/v1/models | head
```

### Options

| Option | Default | Notes |
|---|---|---|
| `model` | `"qwen3.8"` | Which quant is served. Sets `modelPackage`, `modelFile`, `mtpFile`, `draftBatchSize`, and `GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB=256` for `qwen4`; `vision.enable` holds to `qwen3.8`. Changing it does not rebuild the engine |
| `hardware` | `{ }` | `ramGb`, `vramGb`, `gpu`, `avx2`, `strict` — see above |
| `package` | `pkgs.avalon.override { inherit (cfg) hipArchs; }` | The engine; changing `hipArchs` rebuilds it |
| `modelPackage` | per model | The quant, whose first shard is opened by name and whose `MTP/` holds the draft head |
| `hipArchs` | `gfx1100 gfx1101 gfx1102 gfx1151` | ISA(s) to compile kernels for. Any gfx9/10/11/12 is accepted; upstream measures the first three, and the chunked prompt GDN kernel is RDNA3-only |
| `launchBlocking` | `false` | `HIP_LAUNCH_BLOCKING=1`, serializing launches. gfx1151 can return wrong output from batched inference without it; it costs throughput, so it stays off on discrete cards |
| `hipMaxHwQueues` | `null` | Compute queues per device (`GPU_MAX_HW_QUEUES`). RDNA3/RDNA4 MES wedges on a process holding 9, reporting the card at 100% busy for its whole life; ROCm 7.2.4 gives a process this cap plus two, so 5 there. Set it when the wedge shows, not to tune — capping queues serializes transfers |
| `maxContext` | `262144` | `-c`. Above 262144 the IQ3_KS dequant scales overflow |
| `batchSize`, `unifiedBatchSize` | `32768` | `-b`/`-ub`: a ceiling, not a promise. Each prompt runs in the largest ubatch the expert cache can lend VRAM for |
| `draftBatchSize` | 256 / 1024 | `-ubd` for the MTP draft, per model |
| `specType`, `draftMax` | `"draft-mtp"`, `2` | Drafter and draft tokens per step. Upstream uses `"ngram-simple,draft-mtp"` at 4, which pays on repetitive traffic and loses to plain MTP on agent traffic |
| `cacheQuantK`, `cacheQuantV`, `draftCacheQuant` | `q8_0`, `q4_0`, `q8_0` | KV cache quants (`-ctk`, `-ctv`, `-ctkd`/`-ctvd`) |
| `arenaMarginMb` | `null` (4096) | RAM the engine leaves free when it sizes the experts at start |
| `kernelMemoryTuning` | `true` | Write `vm.compaction_proactiveness=0`, `vm.watermark_boost_factor=0`, `vm.watermark_scale_factor=30` through `boot.kernel.sysctl` (each `mkDefault`ed). The experts are registered with KFD unpinned, so compaction moves a page and the driver stalls every GPU queue until it is remapped |
| `disableSwap` | `true` | `MemorySwapMax = "0"` on the unit |
| `vision.*` | off | Images; see below |
| `modelFile`, `mtpFile` | per model | Files opened within the two packages |
| `host`, `port`, `stateDir`, `user`, `group`, `openFirewall` | `127.0.0.1`, `8080`, `/var/lib/avalon`, `avalon` | Unit plumbing; `stateDir` must be `/var/lib/<user>` |
| `extraArgs`, `env` | `[ ]`, `{ }` | Flags appended after the module's own (so `extraArgs = [ "--spec-type" "none" ]` overrides `specType`), and the engine's tuning switches |

### Memory

The experts that do not fit in VRAM are held in memory of the engine's own, not in the page cache: read
once with O_DIRECT into anonymous memory when they all fit, otherwise an arena of registered slots as large
as the free RAM allows (less `arenaMarginMb`), filled from the shipped ranking and kept by LRU. Free *at
start* decides, not installed size, and a cgroup's `memory.max` counts as free, so `MemoryMax=` bounds it.
Two cards of one model run as pipeline stages by default (measured on NVIDIA only) —
`env.LLAMA_STAGES = "0"` returns them to the shared-experts path.

### Images

```nix
services.avalon.vision.enable = true;   # -mm, the projector, and --no-mmproj-offload
```

Only `qwen3.8`: Avalon publishes no projector for `qwen4`, and `vision.enable` asserts against it. The
projector (`pkgs.avalon-mmproj`) is Unsloth's `mmproj-F16.gguf`, shared by the whole Flash-Next line.

- The encoder stays on the CPU by default, as upstream's launcher leaves it, so a picture costs a few
  seconds of CPU before its prompt. `vision.offload = true` puts its ~0.9 GiB on the card, on top of the
  ~19.7 GiB the 256k context already holds.
- The tower works at 768x768, so a full-resolution picture is 576 tokens. `vision.maxTokens` caps that,
  `vision.minTokens` floors it; the server warns that Qwen-VL wants 1024 for grounding and bounding boxes.
- There is no web UI (`LLAMA_BUILD_UI` is off), so pictures arrive through the OpenAI-compatible endpoint.
  webp and video are decoded by running `ffmpeg`, which the unit does not carry — png and jpeg are decoded
  in process. To accept webp: `services.avalon.env.PATH = "${pkgs.ffmpeg}/bin:/run/current-system/sw/bin";`
- If a multimodal answer comes back wrong, drop the drafter:
  `services.avalon.extraArgs = [ "--spec-type" "none" ];`

## Packages

```console
$ nix build .#avalon              # the engine: llama-server and its CLI tools, for either model
$ nix build .#avalon-mtp          # Qwen3.8's shared MTP draft head, 1.4 GiB
$ nix build .#avalon-mmproj       # Qwen3.8's image encoder, 904 MB
$ nix build .#avalon-model        # the Qwen3.8 quant, 89 GiB, with the draft head in MTP/
$ nix build .#avalon-mtp-qwen4    # Qwen4's draft head (ggml-org's Q8_0), 2.0 GB
$ nix build .#avalon-model-qwen4  # the Qwen4 quant, 39 GiB, with that head in MTP/
```

The model packages link their files under upstream's names so llama.cpp resolves the split model from the
first shard. `avalon-model` is 33 shards plus the expert ranking (`moe-cache-ranking.bin`) and the draft
head; `avalon-model-qwen4` is three shards, the third being the per-layer n-gram embedding table in Q5_1,
plus the license. The projector stays out of `avalon-model` by default — `pkgs.avalon-model.override {
mmprojPackage = pkgs.avalon-mmproj; }` links it in as `vision/` for a host that wants one path.

The three Qwen3.8 weight packages are marked `unfree`, so they need `allowUnfree`; the flake's own package
set enables it, but the overlay into your own nixpkgs does not. Qwen4's weights and head are Apache 2.0.

## Without NixOS

`nix run .#avalon -- --help` gives the server on its own. To run it the way upstream's launcher does:

```console
$ nix shell .#avalon .#avalon-model --command llama-server \
    -m $(nix build --no-link --print-out-paths .#avalon-model)/Qwen3.8-Flash-Next-Avalon-IQ3KS-00001-of-00033.gguf \
    -c 262144 -b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1 \
    -md $(nix build --no-link --print-out-paths .#avalon-model)/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-FR65k.gguf \
    --spec-type draft-mtp --spec-draft-n-max 2 \
    -ubd 256 -ctkd q8_0 -ctvd q8_0 \
    --host 127.0.0.1 --port 8080
```

`qwen4` takes the same line with its own model and head, `-ubd 1024`, and
`GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB=256` in the environment. Images add
`-mm PROJECTOR --no-mmproj-offload`.

## Development

```console
$ nix flake check                                # evaluates the outputs; builds nothing
$ nix build --impure -f tests/module.nix --no-link    # the service into a bootable system (~91 GiB)
$ nix eval --impure -f tests/hardware.nix ok     # the hardware checks and warnings, without realising weights
```

`tests/module.nix` takes `model`, `ramGb`, `vramGb`, `gpu`, `avx2` and `strict` as arguments, so a bad host
can be seen to fail: `--argstr model qwen4 --arg ramGb 8` trips the RAM assertion.

To move the engine to a newer Avalon commit, change `rev` in `pkgs/by-name/av/avalon/package.nix` and set
`version` to what that commit's `CMakeLists.txt` reports for `LLAMA_VERSION`; the first build reports the new
SRI hash. Check upstream's `install.sh` when bumping — it holds the per-model names, flags and environment
that `services.avalon.model` copies.

## License

MIT for the engine, as upstream. The Qwen3.8 quant and its draft head carry the Qwen community license
(redistributable, not free); Qwen4's quant and head are Apache 2.0; the image encoder carries the Qwen
community license its own file declares.
