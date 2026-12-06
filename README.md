# Avalon: Qwen3.8-Flash-Next and Qwen4-35B-A3B on one AMD GPU

[Avalon](https://github.com/freriadoc/Avalon) is a llama.cpp fork that serves a large MoE on a single
AMD card: the full model is memory-mapped from RAM and only a subset of its experts is resident on the
GPU. Two models load: `Qwen3.8-Flash-Next-Avalon-GGUF`, the model Avalon is tuned on, and - since the
engine's December 5 commits - `Qwen4-35B-A3B-Avalon-GGUF`. `services.avalon.model` picks one. This flake
packages it for NixOS - the HIP engine, both models with their MTP draft heads, the image encoder of the
Qwen3.8 line, and a service unit.

Everything is pinned: the engine to the commit `fb78456` of the fork, the Qwen3.8 weights to the Hugging
Face revision `372fe3a4`, the Qwen4 weights to `3746551` and its draft head to ggml-org's `d41263c`, the
image encoder to `f5d175d`, each file with its own hash. Nothing is downloaded at build time except those
pinned files, and the compile itself needs no network.

## Hardware

| | Minimum |
|---|---|
| Model | `qwen3.8`, the reference, or `qwen4` (Qwen4-35B-A3B: 256 experts and a 15.4 GB per-layer embedding table). The card and the 256k context are the same; the RAM, the disk and the draft batch are not |
| GPU | RDNA3 with 20 GB+ of VRAM, offline (upstream measures gfx1100, the RX 7900 XT/XTX), a gfx1151 APU, or RDNA4 and RDNA2 by users (an R9700; a 16 GB RX 6800 XT holding the whole 262k context), unmeasured upstream |
| RAM | `qwen3.8`: 16 GB is upstream's floor now (~49 t/s there, ~88 at 32 GB; experts the host cannot hold are read again from disk), 32 GB or more is the comfortable line, 64 GB or more on a gfx1151 APU, whose GPU memory is system memory. `qwen4`: 64 GB, which is where upstream measures it - its 20.5 GB of experts and its 15.4 GB embedding table stay in RAM - and it refuses 14 GB or less outright |
| Disk | ~98 GiB for `qwen3.8` (the 89 GiB of weights plus the build), ~44 GiB for `qwen4` (39 GiB of weights) |

`hipArchs` below decides which cards the compiled engine runs on. Upstream builds and measures
`gfx1100`/`gfx1101`/`gfx1102`; its `install.sh` also takes RDNA4 (`gfx1201`/`gfx1200`) past a warning -
a user reported 86.6 t/s on a Radeon AI PRO R9700 - and refuses APUs, while the default here adds
`gfx1151` (Ryzen AI MAX / Strix Halo, RDNA3.5), which the fork's own ROCm CI runs. Any
gfx9/gfx10/gfx11/gfx12 ISA is accepted, but anything outside the default four is measured by users rather
than by upstream, and the chunked prompt GDN kernel is RDNA3-only, so an RDNA4 host asks for its own ISA
with `services.avalon.hipArchs = [ "gfx1201" ];`. RDNA2 (`gfx1030`) now has kernels of its own: a list per
query over the prompt's attention past 8192 cells, by `dp4a` where there is no WMMA, which is what a
16 GB RX 6800 XT uses to hold the 262k context (`GGML_CUDA_QATTN_RDNA2=0` goes back to the dense slices).
Below 20 GB of VRAM the 256k context with MTP may not fit without those kernels -
`services.avalon.maxContext = 65536;` is upstream's suggestion.

`services.avalon.hardware` tells the module what the host is, which is what `install.sh` measures on the
machine it runs on: RAM and VRAM in GiB, the card's ISA, and whether the CPU has AVX2. Declaring it takes
the defaults that fit that machine - `hipArchs` to the card's one ISA, `launchBlocking` on for gfx1151,
`hipMaxHwQueues` to 5 on RDNA3 and RDNA4, `maxContext` down to 65536 under 20 GiB of VRAM - and the same
checks at the same thresholds: what the installer fails on becomes an assertion that stops the system from
evaluating, what it warns about becomes a warning, and `hardware.strict = false` plays its `FORCE=1`. Left
unset, no default is derived and the host goes unchecked - though a `hipArchs` entry that is not an ISA says
so either way. See [install.sh parity](#installsh-parity).

On the CPU side the package names the x86 ISA options it wants (AVX, AVX2, BMI2, FMA, F16C: x86-64-v3)
rather than leaving them to `GGML_NATIVE`, which is off in the sandbox. With it off they all default off,
and the CPU backend then builds for baseline x86-64 - part of the hosted MoE's experts is computed there,
and upstream's `install.sh` warns outright on a machine without AVX2.

Two things matter on a gfx1151 APU:

- batched inference can return wrong output while kernel launches are asynchronous, so set
  `services.avalon.launchBlocking = true;` (upstream's gfx1151 CI does the same). It serializes
  launches and costs throughput, which is why the module leaves it off.
- the card has no VRAM of its own: it maps system RAM through the GTT, ~50 % of RAM by default. AMD
  additionally requires kernel 6.18.4 or newer for KFD to set up its queues, and the pinned nixpkgs
  ships 6.18.59. Increase the mapped pool with
  `boot.kernelParams = [ "ttm.pages_limit=26214400" ]` (100 GiB in 4 KiB pages) if the GPU side needs
  more than that half.

RDNA3 and RDNA4 carry one more trap, upstream's #13, #45 and #67 and AMD's own MES defect
([ROCm/ROCK-Kernel-Driver#153](https://github.com/ROCm/ROCK-Kernel-Driver/issues/153)): a process holding
9 compute KFD queues wedges MES, the queue scheduler, which then cycles through the empty queues and
reports the card at 100 % busy and full shader clock for as long as the process lives - measured on a
gfx1100 at 105 W and 3115 MHz with the memory clock still idle at 96 MHz, memory activity at 0 %, the
server using no CPU, and generation unaffected. It arrives lazily at the first prompt of a few thousand
tokens, where the prefill ring's copy stream opens the ninth queue, and only a process restart clears it.
Keep the process at 8 queues or fewer with `services.avalon.hipMaxHwQueues`. The engine's own cap of 7 is
not enough on every runtime: on ROCm 7.2.4, which the pinned nixpkgs ships, the runtime gives the process
this cap plus two, so 5 there. The cap is not free: HIP runs transfers in parallel only up to the queues it
may use and serializes the rest, so a server that streams experts from host RAM pays for it in generation.
The option defaults to null - the engine's own cap - and wants setting when the wedge shows, not before.
Count the queues after a long prompt:

```console
$ for t in /sys/class/kfd/kfd/proc/$(pgrep -x llama-server)/queues/*/type; do cat $t; done | grep -c 0
```

The same MES losing its queues is what writes `MES might be in unrecoverable state, issue a GPU reset`
into the kernel log, the reset taking the server down with it.

The IQ3_KS quant holds a 262144-token context; above that its dequant scales overflow. The module drafts
with the MTP head alone, two tokens a step; upstream's launcher takes an n-gram with the MTP head and a
ceiling of four, which `services.avalon.specType` and `services.avalon.draftMax` both reach - see
[Running it without NixOS](#running-it-without-nixos) for why the two are separate.

The engine holds the experts that do not fit in VRAM in memory of its own, not in the page cache: when
they all fit the free RAM they are read once with O_DIRECT into anonymous memory and registered with
KFD, otherwise an arena of registered slots as large as the RAM allows, filled from the shipped ranking
and kept by LRU. It takes the RAM free when it starts less a margin (`GGML_CUDA_MOE_ARENA_MARGIN_MB`,
4 GiB, `services.avalon.arenaMarginMb`), and free at that moment is what decides, not the installed
size: the 49.7 GiB of experts sit in place on a 64 GB host that starts nearly empty, while the same host
with a desktop session running (~51 GiB free) gets an arena of ~46 GiB of them instead. A cgroup's
`memory.max` counts as free, so a unit's `MemoryMax=` bounds it. Two cards of one model are run as
pipeline stages by default, which upstream has measured on NVIDIA only - `env.LLAMA_STAGES = "0";` puts
them back on the shared-experts path.

Both models want that memory left alone. The experts are registered with KFD without being pinned, so when
the kernel compacts memory it moves one of their pages and the driver stops every GPU queue of the server
until it is remapped (steps of 0.5 - 2.5 s). Upstream's `install.sh` therefore checks three kernel
settings and, under `AVALON_TUNE=1`, writes `vm.compaction_proactiveness = 0`,
`vm.watermark_boost_factor = 0` and `vm.watermark_scale_factor = 30` to `/etc/sysctl.d`; the unit does the
same through `boot.kernel.sysctl` unless `services.avalon.kernelMemoryTuning = false;`. Its launcher also
starts the server in a `systemd-run --user --scope` with `MemorySwapMax=0`, which the unit gets directly
from `MemorySwapMax = "0"` unless `services.avalon.disableSwap = false;`. To do it by hand outside NixOS:

```console
$ printf 'vm.compaction_proactiveness = 0\nvm.watermark_boost_factor = 0\nvm.watermark_scale_factor = 30\n' | sudo tee /etc/sysctl.d/99-avalon-mem.conf
$ sudo sysctl -p /etc/sysctl.d/99-avalon-mem.conf
$ systemd-run --user --scope -q -p MemorySwapMax=0 llama-server ...   # the scope is optional; the settings are not
```

## Packages

```console
$ nix build .#avalon              # the engine: llama-server and its CLI tools, for either model
$ nix build .#avalon-mtp          # Qwen3.8's shared MTP draft head, 1.4 GiB
$ nix build .#avalon-mmproj       # Qwen3.8's shared image encoder, 904 MB
$ nix build .#avalon-model        # the Qwen3.8 quant, 89 GiB, with the draft head in MTP/
$ nix build .#avalon-mtp-qwen4    # Qwen4's draft head - ggml-org's Q8_0, 2.0 GB
$ nix build .#avalon-model-qwen4  # the Qwen4 quant, 39 GiB, with that head in MTP/
```

`avalon-model` is the model's 33 shards, the expert ranking (`moe-cache-ranking.bin`) and the MTP
head, linked under their upstream names so llama.cpp can resolve the split model by loading the first
shard:

```console
$ nix build .#avalon-model
$ ./result/Qwen3.8-Flash-Next-Avalon-IQ3KS-00001-of-00033.gguf   # the file passed to -m
$ ./result/MTP/                                                  # the draft head passed to -md
```

`avalon-mmproj` stays out of `avalon-model` by default - it is a separate download, and text-only hosts
have no use for it. `pkgs.avalon-model.override { mmprojPackage = pkgs.avalon-mmproj; }` links it into the
model directory as `vision/` for a host that wants one path; the service takes the projector on its own
either way.

`avalon-model-qwen4` is three shards - the third is the per-layer n-gram embedding table (PLE) in Q5_1 -
and the license, with ggml-org's draft head in `MTP/`. Its own repository carries no draft head, no expert
ranking and no projector, and `install.sh` downloads none of those for it. Its weights and its head are
Apache 2.0 like the base model, so they need no `allowUnfree`.

The three Qwen3.8 weight packages carry `meta.unfree = true`: they are redistributable, not free. Building
them needs `allowUnfree`, which the flake's own package set already enables, so `nix build .#avalon-model`
works as-is. With the overlay (`overlays.default`) into your own nixpkgs, set
`nixpkgs.config.allowUnfree = true` yourself.

## Running it without NixOS

`llama-server` needs the launch flags upstream's `install.sh` writes into its launcher; the smallest
reproduction is:

```console
$ nix run .#avalon -- --help                    # the server binary on its own
$ nix shell .#avalon .#avalon-model --command llama-server \
    -m ./result/Qwen3.8-Flash-Next-Avalon-IQ3KS-00001-of-00033.gguf \
    -c 262144 -b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1 \
    -md ./result/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-FR65k.gguf \
    --spec-type draft-mtp --spec-draft-n-max 2 \
    -ubd 256 -ctkd q8_0 -ctvd q8_0 \
    --host 127.0.0.1 --port 8080
```

Qwen4 takes the same line with its own head, a wider draft batch, and one environment variable - what
upstream's `avalon-server-qwen4` launcher runs:

```console
$ GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB=256 \
  nix shell .#avalon .#avalon-model-qwen4 --command llama-server \
    -m ./result/Qwen4-35B-A3B-Avalon-IQ4K-00001-of-00003.gguf \
    -c 262144 -b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1 \
    -md ./result/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
    --spec-type draft-mtp --spec-draft-n-max 2 \
    -ubd 1024 -ctkd q8_0 -ctvd q8_0 \
    --host 127.0.0.1 --port 8080
```

The 256 KiB floor is the expert cache's, and it is what upstream measures Qwen4 with: its experts are
0.7 MiB down projections among others. `-ubd 1024` and `--spec-draft-n-max 2` go together - Avalon's own
variable draft length, up to 4, is ~10 % slower with ggml-org's head. The engine turns the expert cache's
tail skip off for this model on its own, so every token computes all its experts
(`GGML_CUDA_MOE_TAIL_SKIP=7` puts it back), and Qwen4 has no projector, so there is no `-mm`.

`-b`/`-ub 32768` is a ceiling, not a promise: each prompt runs in the largest ubatch the expert cache can
lend VRAM for (about 20,500 tokens with 4 GiB less VRAM, 4,800 with 8 GiB), which upstream measures
11-20% faster prefill than 9536 on the RX 7900 XT.

The drafter is where this module parts from upstream. Upstream's `qwen3.8` launcher passes
`--spec-type ngram-simple,draft-mtp --spec-draft-n-max 4`: the n-gram catches repeated text, which pays
off on edits (+71% on a code edit upstream, prose unchanged), and the MTP head drafts the rest up to a
ceiling the engine shortens token by token (+5.2% against two fixed drafts). A rejected draft has still
cost its verification pass, so the pair only pays where its drafts are accepted, and on one gfx1100 host
the draft acceptance printed under agent traffic ran 0.33 - 0.54 with the pair at 4 against 0.75 - 0.90
with `draft-mtp` at 2. Those were different requests, so it is a hint and not a controlled measurement;
the module keeps `draft-mtp` at 2, and upstream's line is:

```nix
services.avalon = {
  specType = "ngram-simple,draft-mtp";
  draftMax = 4;
};
```

The first prompt loads the graph and fills the expert cache, which takes minutes on a small card -
`llama-server` prints nothing until it is ready. Server-side tools (`llama-bench`,
`llama-batched-bench`, `llama-fit-params`) are in the same output.

## Images

The engine builds llama.cpp's mtmd library already - `tools/server` links it, and this flake builds the
tools tree - so pictures are a weight and a flag rather than a rebuild: `-mm PROJECTOR`. Avalon publishes
no projector of its own, so its `install.sh` downloads Unsloth's `mmproj-F16.gguf` next to the model and
its launcher loads it with `--no-mmproj-offload`; `avalon-mmproj` pins that same file, which upstream's
`docs/vision.md` measures on a gfx1100 and on a gfx1030. The whole Qwen3.8-Flash-Next line shares this
tower - it and its merger come from the checkpoint both quants were made from - and its projection is
2560 wide, which is the embedding length of the `qwen4exp` architecture the model declares, and the
model's own chat template renders `image_url` parts into `vision_start`/`vision_end`.

Qwen4-35B-A3B is not in that story: Avalon publishes no projector for it, upstream has not tried one with
it (its `install.sh` downloads none for that model), and `services.avalon.vision.enable` asserts against
`model = "qwen4"`.

```console
$ nix build .#avalon-mmproj   # 449M-parameter vision tower, 16-bit, 904 MB
```

Without NixOS, add the flag to the line from the section above:

```console
$ MM=$(nix build --no-link --print-out-paths .#avalon-mmproj)
$ nix shell .#avalon .#avalon-model --command llama-server \
    -m ./result/Qwen3.8-Flash-Next-Avalon-IQ3KS-00001-of-00033.gguf \
    -mm "$MM/mmproj-F16.gguf" --no-mmproj-offload \
    -c 262144 -b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1 \
    -md ./result/MTP/mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-FR65k.gguf \
    --spec-type draft-mtp --spec-draft-n-max 2 \
    -ubd 256 -ctkd q8_0 -ctvd q8_0 \
    --host 127.0.0.1 --port 8080
```

```console
$ curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d "{\"messages\":[{\"role\":\"user\",\"content\":[" \
       "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,$(base64 -w0 pic.png)\"}}," \
       "{\"type\":\"text\",\"text\":\"What is in this picture?\"}]}]}"
```

On NixOS:

```nix
services.avalon.vision.enable = true;   # adds -mm, the projector, and --no-mmproj-offload
```

Options: `vision.enable`, `vision.package`, `vision.file`, `vision.maxTokens`, `vision.minTokens`,
`vision.offload`.

Four things to know:

- The unit leaves the encoder on the CPU, as upstream's launcher does, so the tower's ~0.9 GiB stays with
  the expert cache and a picture costs a few seconds of CPU before its prompt. `vision.offload = true`
  puts it on the card, on top of the 19.7 GiB the 256k context already holds with MTP and the expert
  cache - more than a 20 GB card has, where upstream's suggestion is `services.avalon.maxContext = 65536;`.
- The encoder works at 768x768 with 16-pixel patches and a 2x2 merge, so a full-resolution picture is 576
  tokens. `vision.maxTokens` caps that (`--image-max-tokens`) and `vision.minTokens` floors it
  (`--image-min-tokens`); left null, the file's own values are used. The server warns at load that
  Qwen-VL wants `--image-min-tokens 1024` for grounding, boxes and positions, which upstream does not
  need to read text or describe a picture.
- Upstream now measures pictures with MTP on: a test image inside a 19k-token prompt on a gfx1100, then
  98 - 104 t/s of generation, and an agent session over editor screenshots on a gfx1030. If a multimodal
  answer comes back wrong, drop the drafter: `services.avalon.extraArgs = [ "--spec-type"
  "none" ];`. `extraArgs` is appended, so it overrides the module's own `--spec-type`, whatever
  `services.avalon.specType` holds.
- The web UI is not built (`LLAMA_BUILD_UI` is off), so there is no drag-and-drop box; pictures arrive
  through the OpenAI-compatible endpoint.

webp pictures and video are decoded by running `ffmpeg`, which the unit does not carry: png and jpeg are
decoded in process and need nothing. To accept webp, put it on the unit's `PATH` - `env` takes precedence
over the module's own environment:

```nix
services.avalon.env.PATH = "${pkgs.ffmpeg}/bin:/run/current-system/sw/bin";
```

## NixOS

```nix
{ inputs, pkgs, ... }:
{
  nixpkgs.overlays = [ inputs.avalon.overlays.default ];
  nixpkgs.config.allowUnfree = true;

  services.avalon = {
    enable = true;
    # model = "qwen4";      # Qwen4-35B-A3B instead of the reference Qwen3.8-Flash-Next
    # The card's own ISA; the default builds the three desktop RDNA3 ISAs upstream tests plus gfx1151.
    hipArchs = [ "gfx1151" ];
    launchBlocking = true;  # correct output on gfx1151; leave off on a discrete card
    openFirewall = false;   # the server binds 127.0.0.1:8080
  };
}
```

The unit runs `llama-server` as the `avalon` user from `/var/lib/avalon`, with `render` and `video`
groups, `/dev/kfd` and `/dev/dri` allowed, `LimitMEMLOCK=infinity` (ROCm pins the resident experts),
`MemorySwapMax = "0"`, and no start timeout. It also writes the three kernel memory settings of
[Hardware](#hardware) host-wide. Those last two are `disableSwap` and `kernelMemoryTuning`, either set to
`false` to leave the unit and the host alone.

`model` picks the weights, the draft head, `-ubd`, and `GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB`; everything else
is the same for both models. Its command line is the launcher flags above; `extraArgs` appends to it and
`env` covers the engine's tuning switches, e.g.:

```nix
services.avalon = {
  extraArgs = [ "--moe-cache-cpu-overlap" "2" ];   # a share of the cached experts computed on the CPU
  env = {
    AMD_P2U_WAIT_ENABLE = "1";
    HIPBLASLT_HEURISTICS_CACHE_CAPACITY = "3000";
    LLAMA_QSA_TILES = "0";   # back to the per-slice QSA attention of the older engine
    GGML_CUDA_MOE_ARENA_MB = "16384";   # size the experts' RAM arena; auto (default) takes what is free
    GGML_CUDA_MOE_ARENA_MARGIN_MB = "8192";   # RAM to leave free at start; arenaMarginMb sets this one
    LLAMA_STAGES = "0";      # two cards share the experts instead of running as stages
    LLAMA_MTP_ADAPT = "0";   # draft draftMax tokens every step instead of choosing the length per token
  };
};
```

```nix
services.avalon.hardware = {
  ramGb = 64;      # /proc/meminfo: 14 GiB is the floor, 28 GiB for qwen3.8 and 56 for qwen4 are the line upstream measures
  vramGb = 24;     # mem_info_vram_total: under 20 GiB the 256k context with MTP may not fit
  gpu = "gfx1100"; # rocminfo: sets hipArchs, and every ISA but this one comes with a warning
  avx2 = true;     # /proc/cpuinfo: false warns that the experts computed on the CPU take generic kernels
};
```

Options: `model`, `hardware`, `package`, `modelPackage`, `hipArchs`, `launchBlocking`, `hipMaxHwQueues`, `maxContext`,
`arenaMarginMb`, `kernelMemoryTuning`, `disableSwap`, `batchSize`, `unifiedBatchSize`, `draftBatchSize`,
`specType`, `draftMax`, `cacheQuantK`, `cacheQuantV`, `draftCacheQuant`, `modelFile`, `mtpFile`, the
`vision.*` set described under [Images](#images), `host`, `port`, `stateDir`, `user`, `group`, `extraArgs`,
`env`, `openFirewall`. Changing `hipArchs` rebuilds the engine; changing `model` or turning `vision.enable`
on does not.

To check the server answers:

```console
$ curl -s http://127.0.0.1:8080/v1/models | head
```

### install.sh parity

Upstream's `install.sh` - at `fb78456`, the commit the engine is pinned to - checks the machine, downloads a
model, builds the server for the card it found, and writes a launcher. The flake replaces the build and the
launcher with a pinned derivation and a unit; what is left is the machine's checks, which the installer
measures and the module can only be told about through `services.avalon.hardware`.

Its settings:

| `install.sh` | here |
|---|---|
| `AVALON_MODEL` | `services.avalon.model` |
| `AMDGPU_TARGETS` | `services.avalon.hardware.gpu`, which sets `hipArchs` |
| `FORCE=1` | `services.avalon.hardware.strict = false` |
| `SKIP_VISION=1` | `services.avalon.vision.enable`, inverted |
| `AVALON_TUNE=1` | `services.avalon.kernelMemoryTuning`, on by default through `boot.kernel.sysctl` |
| `$ROCM`, `AVALON_DIR`, `MODEL_DIR`, `BIN_DIR` and its `PATH` notice, `JOBS`, `SKIP_MODEL` | nothing to set: the engine is built from ROCm in nixpkgs, the weights arrive as pinned store paths, and the unit replaces the launcher |

Its machine checks, at its thresholds:

| | `install.sh` measures | the module with `hardware` |
|---|---|---|
| RAM | fails under 14 GiB; warns under 28 GiB for Qwen3.8 and 56 for Qwen4 | `ramGb`: the same, as an assertion and then a warning |
| VRAM | warns under ~19 GiB that the 256k context with MTP may not fit, and suggests `-c 65536` | `vramGb`: warns under 20 GiB, and defaults `maxContext` to 65536 |
| GPU | fails unless `rocminfo` reports RDNA3 or RDNA4; warns for every ISA but gfx1100 | `gpu`: warns per ISA; a `hipArchs` holding no kernels for it fails the evaluation |
| CPU | warns when `/proc/cpuinfo` has no AVX2 | `avx2 = false` warns |
| ROCm | fails on a version outside 7.x and 10.x | warns when the ROCm nixpkgs builds the engine against leaves those lines - 7.2.4 at the pin here. The tree is nixpkgs' choice rather than the host's, so it warns instead of failing |
| OS, tools, disk | fails on anything but Linux, without `git`/`cmake`/`python3`, or without room for ~98/44 GiB | nothing to measure: NixOS is Linux, the build carries its own tools, and evaluation sees no filesystem. The disk line stays in [Hardware](#hardware) |

The unit's command line is the launcher's: `-m` the first shard, `-c 262144 -b 32768 -ub 32768 -fa on
-ctk q8_0 -ctv q4_0 --jinja --parallel 1`, the draft head at `-md` with its `-ubd` and `--spec-*`,
`-ctkd/-ctvd`, `--mmproj` with `--no-mmproj-offload` when vision is on, and `--host`/`--port`. Its
environment is the launcher's `$ENVS` - `GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB=256` for Qwen4 - its
`WorkingDirectory` is the launcher's `cd`, `MemorySwapMax=0` is its `systemd-run --user --scope`, and
`extraArgs` is its `"$@"`.

Where the two part ways, on purpose:

| `install.sh` | the module | why |
|---|---|---|
| drafts with `--spec-type ngram-simple,draft-mtp` | `specType = "draft-mtp"` | measured: the pair's acceptance fell below the MTP head alone on a gfx1100 running agent traffic - see [Running it without NixOS](#running-it-without-nixos) |
| `--spec-draft-n-max 2` for Qwen4, the engine's own ceiling of 4 for Qwen3.8 | `draftMax = 2` for both | 2 is what upstream measures; the variable draft costs ~10 % with Qwen4's Q8_0 head |
| downloads the vision projector unless `SKIP_VISION=1` | `vision.enable = false` | 904 MB of weights for a path upstream has not measured; set it to take images |
| refuses APUs | accepts `gfx1151`, and puts it in the default `hipArchs` | the fork's own ROCm CI runs that ISA, which is the only measurement of it upstream offers |
| nothing about compute queues | `hipMaxHwQueues` comes to 5 on RDNA3 and RDNA4 | upstream's #13, #45 and #67 and AMD's MES defect: a ninth queue wedges the scheduler |
| nothing about an APU's RAM | warns below 64 GiB on `gfx1151` | the card maps system RAM through the GTT instead of carrying VRAM |
| `-ctkd q8_0 -ctvd q8_0` | one `draftCacheQuant` | upstream hardcodes the same value for both caches, so one option reaches both; set the two apart and the engine still takes them |
| `GPU_MAX_HW_QUEUES`, `GGML_CUDA_MOE_ARENA_MARGIN_MB` | `hipMaxHwQueues`, `arenaMarginMb` | the module gives the engine's own switches an option each; both are null until set |

## Development

```console
$ nix flake show     # the six packages and default, nixosModules.avalon, overlays.default
$ nix flake check    # evaluates the outputs; it does not build the packages
$ nix build --impure -f tests/module.nix --no-link   # the module into a system toplevel
```

`tests/module.nix` evaluates the service into a bootable NixOS system, which is how to check the unit's
dir, groups, limits and command line; realising it fetches the pinned weights. It takes `model` as an
argument (`--argstr model qwen4`, ~39 GiB instead of ~91 GiB), and the host's hardware as `ramGb`, `vramGb`,
`gpu` and `avx2` - what `services.avalon.hardware` declares on a real system - so the checks can be seen to
stop a system: `--arg ramGb 8` with `--argstr model qwen4` fails on the RAM assertion.

`tests/hardware.nix` is the same without realising anything: eleven machines through the defaults
`services.avalon.hardware` derives and the warnings it raises, and four the assertions it raises. Each case
states what it expects, so it reports itself:

```console
$ nix eval --impure -f tests/hardware.nix ok        # true, or an error naming the case that moved
```

The engine builds with ROCm from nixpkgs (`rocmPackages.clang` and `rocmPackages.rocblas`); this tree
pins nixpkgs-unstable, which ships ROCm 7.2.4 - a version upstream still measures, though it now
recommends 10.2.0, which nixpkgs does not ship. Qwen4's published numbers are measured on 10.2. Upstream takes 10.2 from AMD's TheRock archive without
root, and gives cmake that tree's own `clang++` for HIP, a `CMAKE_PREFIX_PATH`, and
`-isystem $ROCM_PATH/include` so a distro's `/usr/include/hip` does not win; none of that is needed here,
where the build sees one ROCm tree from nixpkgs and no system headers. There is no prebuilt
cache: `nix build .#avalon` compiles HIP kernels for each of the chosen ISAs, roughly twenty minutes
for the default four on a 16-core machine.

To move the engine to a newer Avalon commit, change `rev` in `pkgs/by-name/av/avalon/package.nix` and
set `version` to what that commit's `CMakeLists.txt` reports for `LLAMA_VERSION` (`0.8.0-dev` at the
commit pinned here); the build reports the new SRI hash on the first attempt, or
`nix-prefetch-url --unpack <archive url>` gives it without a build. There is no release to follow: the
fork's two tags (`main-b11524`, `main-b11532`) point at commits of October, far behind the branch, so the
head of `main` is the version to take. Read the commits since the pin for
changes to the build and to the launcher's flags before bumping, and `install.sh` in particular: it holds
the per-model names, flags and environment that `services.avalon.model` copies. To move the weights, change
`revision` in `pkgs/by-name/av/avalon-model/package.nix` and
re-pin the files whose hashes the build reports; the same for `avalon-model-qwen4` and its head in
`avalon-mtp-qwen4`, whose files are pinned to their repositories' LFS SHA-256 too. To move the image
encoder, change `revision` in `pkgs/by-name/av/avalon-mmproj/package.nix`; a rename means changing the file
name there, in `avalon-model`'s `mmprojName`, and as the default of `services.avalon.vision.file`.

## License

MIT for the engine (as upstream). The Qwen3.8 quant and its draft head carry the Qwen community license:
redistributable but not free, so they are marked `unfree` in the package metadata. The Qwen4 quant and its
draft head are Apache 2.0, as their base model. The image encoder carries the Qwen community license its
own file declares.
