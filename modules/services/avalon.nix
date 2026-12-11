# The Avalon inference service: llama-server from the Avalon fork serving one of the two pinned GGUF quants -
# Qwen3.8-Flash-Next, the reference, or Qwen4-35B-A3B - on an AMD card, with the launch flags upstream's
# install.sh hands the server for that model.
#
#   services.avalon.enable = true;
#   services.avalon.model = "qwen4";            # Qwen4-35B-A3B: ~39 GiB of files, measured with 64 GB of RAM
#   services.avalon.hardware = {                # the host's hardware, which install.sh detects and Nix cannot
#     ramGb = 64; vramGb = 24; gpu = "gfx1100"; avx2 = true;
#   };
#   services.avalon.hipArchs = [ "gfx1151" ];   # the card's ISA, which the engine is compiled for
#   services.avalon.launchBlocking = true;      # needed for correct output on that integrated RDNA3.5
#   services.avalon.hipMaxHwQueues = 5;         # keeps the card idle: RDNA3/4 MES pegs it at 100% above 8 queues
#   services.avalon.draftVocab = "cjk";         # the tokens the MTP draft may propose; en-fr is the default
#   services.avalon.vision.enable = true;       # images as well as text, with the projector of whichever model is
#                                               # served, encoding on the CPU unless vision.offload is set
#
# Qwen3.8 is ~89 GiB of GGUF; Qwen4-35B-A3B is ~39 GiB, of which 20.5 GiB of experts and a 15.4 GiB
# embedding table stay in RAM, so upstream measures that one with 64 GB. The engine keeps the experts that
# do not fit in VRAM in memory of its own - registered in place, or in an arena, read from the file with O_DIRECT rather than through the
# page cache - and takes the RAM free when it starts less a margin (GGML_CUDA_MOE_ARENA_MARGIN_MB,
# 4 GiB; services.avalon.arenaMarginMb). A cgroup's memory.max counts as free, so a unit with
# MemoryMax= bounds it, and what matters is free at that moment rather than installed: the 49.7 GiB of
# experts sit in place on a 64 GB host that starts nearly empty, and an arena of ~46 GiB of them on the
# same host with a desktop session running. The host therefore wants 32 GB or more of RAM -
# upstream runs with 16, reading the experts that do not fit again from the disk - and the card RDNA3
# or RDNA4 with 20 GB or more of VRAM. On a gfx1151 APU that VRAM is system memory mapped through the
# GTT (about half of RAM by default), so such a host wants 64 GB of RAM or more. Two cards of one
# model are run as pipeline stages by default, which upstream has measured on NVIDIA only:
# `env.LLAMA_STAGES = "0";` puts them back on the shared-experts path.
#
# `services.avalon.hardware` is what install.sh measures on the machine it runs on: RAM, VRAM, the card's ISA and
# AVX2. Declaring it gets the card-appropriate defaults (hipArchs, launchBlocking on gfx1151, the queue cap on
# RDNA3/RDNA4, a smaller context below 20 GB of VRAM) and install.sh's checks at its thresholds - what it fails on
# becomes an assertion, what it warns about becomes a warning, and hardware.strict = false plays FORCE=1. Left
# unset, no default is derived and the host's RAM, VRAM and card go unchecked; the options keep the defaults they had.
#
# Either model wants the host's memory left alone: the experts are registered with KFD without being pinned, so a
# kernel compaction stops every GPU queue of the server until it has remapped them (steps of 0.5 - 2.5 s). Upstream's
# installer writes vm.compaction_proactiveness=0, vm.watermark_boost_factor=0 and vm.watermark_scale_factor=30 to
# /etc/sysctl.d under AVALON_TUNE=1 - services.avalon.kernelMemoryTuning does the same through boot.kernel.sysctl -
# and starts the server in a scope that never swaps, which the unit gets from MemorySwapMax=0
# (services.avalon.disableSwap).
{
  config,
  lib,
  pkgs,
  ...
}:
let
  cfg = config.services.avalon;

  # What upstream's install.sh hands the server per model: the package to open, the first shard, the draft head,
  # the draft batch, the projector, and the environment. Both models ship in Avalon's own repository, and both
  # heads there are "shared": no embeddings and no LM head of their own, those two taken from the target at load
  # (llama_model_share_mtp_io) and that head cut to the draft vocabulary. Qwen3.8 ships its expert ranking;
  # Qwen4 ships none, and takes ggml-org's projector rather than Unsloth's.
  models = {
    "qwen3.8" = {
      package = pkgs.avalon-model;
      modelFile = "Qwen3.8-Flash-Next-Avalon-IQ3KS-00001-of-00033.gguf";
      mtpFile = "mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-nohead.gguf";
      draftBatchSize = 256;
      env = { };
      visionPackage = pkgs.avalon-mmproj;
      visionFile = "mmproj-F16.gguf";
    };
    qwen4 = {
      package = pkgs.avalon-model-qwen4;
      modelFile = "Qwen4-35B-A3B-Avalon-IQ4K-00001-of-00003.gguf";
      mtpFile = "mtp-Qwen4-35B-A3B-shared-Q8_0.gguf";
      draftBatchSize = 1024;
      # the expert cache's floor, and what upstream measures with: Qwen4's experts are ~0.7 MiB down projections
      env = {
        GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB = "256";
      };
      visionPackage = pkgs.avalon-mmproj-qwen4;
      visionFile = "mmproj-Qwen4-35B-A3B-Q8_0.gguf";
    };
  };
  model = models.${cfg.model};
  hw = cfg.hardware;

  # The draft's vocabulary, and the language-fix LoRA, as install.sh's launcher hands them: a list of token ids the
  # engine cuts the draft head to at load, and --lora at strength 1 or --lora-scaled at any other strength.
  draftVocabFlags = lib.optionals (cfg.draftVocab != "full") [
    "--spec-draft-vocab"
    "${cfg.package}/share/avalon/draft-vocab/${cfg.draftVocab}.bin"
  ];
  languageFixFlags =
    let
      lora = "${cfg.languageFix.package}/${cfg.languageFix.file}";
      scaled = cfg.languageFix.strength != 1;
    in
    lib.optionals cfg.languageFix.enable [
      (if scaled then "--lora-scaled" else "--lora")
      (if scaled then "${lora}:${toString cfg.languageFix.strength}" else lora)
    ];

  isIsa = isa: lib.strings.match "gfx[0-9a-f]+" isa != null;
  hipArchsText = "[ ${lib.concatStringsSep " " cfg.hipArchs} ]";

  # install.sh's floors, in GiB.
  ramFloor = 14;
  vramFloor = 20;

  # install.sh's own verdict on a card it cannot measure: gfx1100 is the target it tunes on, RDNA4 has one
  # user's report, and everything else - gfx1101/1102 among them, as in its case statement - is "should
  # work, not measured". gfx1151 is the APU its detection refuses but its ROCm CI runs.
  gpuWarning =
    gpu:
    if gpu == null || gpu == "gfx1100" then
      ""
    else if
      lib.elem gpu [
        "gfx1200"
        "gfx1201"
      ]
    then
      "services.avalon.hardware.gpu = ${gpu}: RDNA4 is reported working by a user (a Radeon AI PRO R9700) and not measured upstream, and some prompt kernels are RDNA3-only"
    else if gpu == "gfx1151" then
      "services.avalon.hardware.gpu = ${gpu}: an APU, which upstream's install.sh refuses but its own ROCm CI runs. The card maps system RAM through the GTT rather than carrying VRAM, so a Strix Halo host wants 64 GiB of RAM, and services.avalon.launchBlocking is turned on for it here"
    else
      "services.avalon.hardware.gpu = ${gpu}: should work, not measured - upstream tunes on a gfx1100";

  # RDNA3 (gfx11xx, the gfx1151 APU with it) and RDNA4 (gfx12xx) carry the MES queue wedge: a process holding
  # nine compute queues has the scheduler report the card at 100 % for as long as it lives. The engine caps
  # itself at 7 and the ROCm 7.2.4 runtime gives it two more, so the cap wants to be 5 there.
  # The generation out of the ISA's digits: 11 for gfx1100 and for the gfx1151 APU, 12 for gfx1201, 10 for gfx1030.
  queueCap =
    gpu:
    if
      gpu != null
      && lib.elem (lib.strings.substring 3 2 gpu) [
        "11"
        "12"
      ]
    then
      5
    else
      null;

  # install.sh checks the machine it runs on before it builds. The module cannot read one, so it works off what
  # the host declares in services.avalon.hardware, at install.sh's thresholds: `fatal` marks what its fail()
  # stops on, which hardware.strict = false waves through the way FORCE=1 does, and the rest are its warn().
  # The model's name and its RAM thresholds, as install.sh puts them.
  modelLabel = if cfg.model == "qwen4" then "Qwen4-35B-A3B" else "Qwen3.8-Flash-Next";
  ramShort =
    if cfg.model == "qwen4" then
      "its 20.5 GiB of experts and its 15.4 GiB embedding table are read from RAM"
    else
      "the ~89 GiB model is memory-mapped, so what does not fit in RAM is read again from the disk";
  ramMeasured = if cfg.model == "qwen4" then 56 else 28;
  rocmVersion = pkgs.rocmPackages.clr.version;

  checks = [
    {
      condition = hw.gpu == null || isIsa hw.gpu;
      message = "services.avalon.hardware.gpu = ${toString hw.gpu}: not an AMD GPU ISA, which wants the form gfx1100";
      fatal = true;
    }
    {
      condition = lib.all isIsa cfg.hipArchs;
      message = "services.avalon.hipArchs = ${hipArchsText}: every entry wants an AMD GPU ISA, which wants the form gfx1100";
      fatal = true;
    }
    {
      condition = hw.gpu == null || lib.elem hw.gpu cfg.hipArchs;
      message = "services.avalon.hipArchs = ${hipArchsText} compiles no kernels for services.avalon.hardware.gpu = ${hw.gpu}: the engine will not run on that card";
      fatal = true;
    }
    {
      condition = hw.gpu == null || gpuWarning hw.gpu == "";
      message = gpuWarning hw.gpu;
      fatal = false;
    }
    {
      condition = hw.ramGb == null || hw.ramGb >= ramFloor;
      message = "services.avalon.hardware.ramGb = ${toString hw.ramGb}: too little RAM for ${modelLabel}, ${ramShort}";
      fatal = true;
    }
    {
      condition = hw.ramGb == null || hw.ramGb >= ramMeasured;
      message = "services.avalon.hardware.ramGb = ${toString hw.ramGb}: ${modelLabel} is measured with ${toString ramMeasured} GiB; below that ${ramShort}";
      fatal = false;
    }
    {
      condition = !(hw.gpu == "gfx1151" && hw.ramGb != null && hw.ramGb < 64);
      message = "services.avalon.hardware.ramGb = ${toString hw.ramGb} on a gfx1151: the card has no VRAM of its own, it maps system RAM through the GTT (about half of it by default), so a Strix Halo host wants 64 GiB or more";
      fatal = false;
    }
    {
      condition = hw.vramGb == null || hw.vramGb >= vramFloor;
      message = "services.avalon.hardware.vramGb = ${toString hw.vramGb}: under ${toString vramFloor} GiB the 256k context with MTP may not fit, and upstream's fallback is services.avalon.maxContext = 65536";
      fatal = false;
    }
    {
      condition = hw.avx2 == null || hw.avx2;
      message = "services.avalon.hardware.avx2 = false: the experts computed on the CPU take slower generic kernels (an AVX-only build on a Zen 2: 76 against 98 t/s, MTP)";
      fatal = false;
    }
    {
      condition = lib.elem (lib.head (lib.strings.splitString "." rocmVersion)) [
        "7"
        "10"
      ];
      # Not fatal, whatever install.sh does with a ROCm it was pointed at: nixpkgs picks this one, and a host
      # cannot answer for it.
      message = "The engine is compiled against ROCm ${rocmVersion} from nixpkgs, which upstream has not tested: it measures 10.2.0 and 7.2.4";
      fatal = false;
    }
  ];
in
{
  options.services.avalon = {
    enable = lib.mkEnableOption "Avalon, the Qwen MoE inference server on ROCm";

    model = lib.mkOption {
      type = lib.types.enum [
        "qwen3.8"
        "qwen4"
      ];
      default = "qwen3.8";
      example = "qwen4";
      description = "Which quant the server serves: `qwen3.8` is Qwen3.8-Flash-Next, the model Avalon is tuned on
        (~89 GiB of files, 512 experts, 20 GB of VRAM and 16 GB of RAM or more), and `qwen4` is Qwen4-35B-A3B
        (~39 GiB of files, 256 experts and a 15.4 GB per-layer embedding table, upstream measures it with 64 GB of
        RAM). The choice sets the defaults of {option}`services.avalon.modelPackage`,
        {option}`services.avalon.modelFile`, {option}`services.avalon.mtpFile` and
        {option}`services.avalon.draftBatchSize`, the projector of {option}`services.avalon.vision.package` and
        {option}`services.avalon.vision.file`, and the environment of
        {env}`GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB`. Both models take a draft head of their own in Avalon's own
        repository now; {option}`services.avalon.languageFix` is the one option `qwen4` alone";
    };

    hardware = lib.mkOption {
      type = lib.types.submodule {
        options = {
          ramGb = lib.mkOption {
            type = lib.types.nullOr lib.types.int;
            default = null;
            example = 64;
            description = "System RAM in GiB, as /proc/meminfo reports it. Below 14 GiB the model cannot be served
              at all and the system does not evaluate; below what upstream measures that model with
              ({option}`services.avalon.model` = `qwen3.8`: 28 GiB; `qwen4`: 56 GiB) it warns. A gfx1151 host wants
              64 GiB or more, since the card maps system RAM through the GTT rather than carrying VRAM";
          };

          vramGb = lib.mkOption {
            type = lib.types.nullOr lib.types.int;
            default = null;
            example = 24;
            description = "VRAM in GiB, as mem_info_vram_total reports it. Below 20 GiB the 256k context with MTP may
              not fit, which is upstream's warning, and {option}`services.avalon.maxContext` defaults to its fallback
              of 65536";
          };

          gpu = lib.mkOption {
            type = lib.types.nullOr lib.types.str;
            default = null;
            example = "gfx1100";
            apply = gpu: if gpu == null then null else lib.strings.toLower gpu;
            description = "The card's ISA, as rocminfo reports it: `gfx1100` is the target upstream tunes, and every
              other ISA it takes comes with that warning of its own. It sets {option}`services.avalon.hipArchs` to
              that one ISA, turns {option}`services.avalon.launchBlocking` on for gfx1151 and
              {option}`services.avalon.hipMaxHwQueues` to 5 on RDNA3 and RDNA4, and a
              {option}`services.avalon.hipArchs` holding no kernels for it fails the evaluation";
          };

          avx2 = lib.mkOption {
            type = lib.types.nullOr lib.types.bool;
            default = null;
            example = true;
            description = "Whether the CPU has AVX2, as /proc/cpuinfo reports it. The engine is built for x86-64-v3,
              and part of the hosted MoE's experts is computed on the CPU, so false warns that those experts take
              slower generic kernels (an AVX-only build on a Zen 2: 76 against 98 t/s with MTP)";
          };

          strict = lib.mkOption {
            type = lib.types.bool;
            default = true;
            example = false;
            description = "Enforce what install.sh fails on - the RAM floor, the card's ISA, and a
              {option}`services.avalon.hipArchs` holding no kernels for it - as assertions, so the system does not
              evaluate. false turns each into a warning instead, the way its FORCE=1 goes on past a failed check";
          };
        };
      };
      default = { };
      defaultText = lib.literalExpression "{ }";
      example = {
        ramGb = 64;
        vramGb = 24;
        gpu = "gfx1100";
        avx2 = true;
      };
      description = "What the host's hardware is, which install.sh measures on the machine it runs on and the module
        cannot read: RAM, VRAM, the card's ISA, and AVX2. Declaring it takes the defaults that fit that machine and
        install.sh's checks at its thresholds - what it fails on becomes an assertion and what it warns about a
        warning. Left unset, no default is derived and the host's RAM, VRAM and card go unchecked";
    };

    package = lib.mkOption {
      type = lib.types.package;
      default = pkgs.avalon.override { inherit (cfg) hipArchs; };
      defaultText = lib.literalExpression "pkgs.avalon.override { inherit (cfg) hipArchs; }";
      description = "llama-server build to run; the default is compiled for {option}`services.avalon.hipArchs`";
    };

    modelPackage = lib.mkOption {
      type = lib.types.package;
      default = model.package;
      defaultText = lib.literalMD "`pkgs.avalon-model` for `qwen3.8`, `pkgs.avalon-model-qwen4` for `qwen4`";
      description = "The quantized model, whose first shard is opened by name and whose MTP/ directory
        holds the draft head";
    };

    hipArchs = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [
        "gfx1100"
        "gfx1101"
        "gfx1102"
        "gfx1151"
      ];
      example = [
        "gfx1151"
      ];
      description = "AMD GPU targets the engine is compiled for; every gfx9/gfx10/gfx11/gfx12 ISA is
        accepted, and the card's own ISA is what runs best. The default is the three desktop RDNA3 ISAs
        upstream measures, plus gfx1151 (Ryzen AI MAX / Strix Halo, RDNA3.5), which upstream's installer
        refuses but its own CI runs. RDNA4 (gfx1201/gfx1200), accepted by upstream's installer and
        reported working by a user, is left out for the same reason: unmeasured, and without the
        RDNA3-only chunked prompt GDN kernel - an RDNA4 host asks for its own ISA. RDNA2 (gfx1030) is left
        out too, though the engine gives it a prompt attention of its own now, a list per query by dp4a
        past 8192 cells (measured by a user on a 16 GB RX 6800 XT, and off with
        {env}`GGML_CUDA_QATTN_RDNA2 = 0`)";
    };

    launchBlocking = lib.mkOption {
      type = lib.types.bool;
      default = false;
      example = true;
      description = "Set {env}`HIP_LAUNCH_BLOCKING=1`, which serializes kernel launches. Integrated
        RDNA3.5 (gfx1151) can return incorrect output from batched inference with asynchronous
        launches - upstream's gfx1151 CI runs with it for that reason - so a gfx1151 host wants it on.
        It costs throughput, so it stays off on discrete cards";
    };

    hipMaxHwQueues = lib.mkOption {
      type = lib.types.nullOr lib.types.int;
      default = null;
      example = 5;
      description = "Compute hardware queues per device for the engine's ROCm runtime ({env}`GPU_MAX_HW_QUEUES`);
        null leaves the engine's own cap, which is 7 on RDNA3 and RDNA4 and 5 on RDNA2 (since 2026-12-09 it reads
        the GPUs off KFD's topology and caps itself there, an RX 6700 XT having reached 9 queues at a cap of 7 and
        hung a runlist cycle). RDNA3 and RDNA4 MES loses track of a process that holds 9
        compute queues and then keeps the card at full utilization and max shader clock while it is idle,
        so those hosts want the process at 8 or fewer. The runtime gives the process this cap plus two on
        ROCm 7.2.4, which nixpkgs ships, so 5 there. The cap is not free: the HIP runtime runs transfers
        in parallel only up to the queues it may use, and serializes the rest, which costs a server that
        streams experts from host RAM some of its throughput. Set it to clear the wedge, not to tune";
    };

    maxContext = lib.mkOption {
      type = lib.types.int;
      default = 262144;
      description = "Context size (-c). 262144 is what upstream ships and what the IQ3_KS quant can fill;
        above that its dequant scales overflow";
    };

    arenaMarginMb = lib.mkOption {
      type = lib.types.nullOr lib.types.int;
      default = null;
      example = 8192;
      description = "RAM the engine leaves free when it sizes the experts' memory at start, in MiB
        ({env}`GGML_CUDA_MOE_ARENA_MARGIN_MB`; null leaves the engine's own 4096). It is not the installed
        RAM that decides how much the engine takes but the RAM free at that moment, so a host that runs
        other programs beside the server - or one that slows down after a long session, because what the
        engine registered is never given back - wants a larger margin";
    };

    kernelMemoryTuning = lib.mkOption {
      type = lib.types.bool;
      default = true;
      example = false;
      description = "Write the three kernel memory settings upstream measures with, host-wide through
        {option}`boot.kernel.sysctl`: {env}`vm.compaction_proactiveness = 0`, {env}`vm.watermark_boost_factor = 0`
        and {env}`vm.watermark_scale_factor = 30`. The experts fill most of the RAM and are registered with KFD
        without being pinned, so when the kernel compacts memory it moves one of their pages and the driver stops
        every GPU queue of the server until it is remapped (steps of 0.5 - 2.5 s). These are host settings, not the
        unit's, and each is {option}`lib.mkDefault`ed, so a host that tunes them its own way wins";
    };

    disableSwap = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Run the unit where it may not swap ({env}`MemorySwapMax=0`), as upstream's launcher does in the
        systemd scope it starts the server in. The kernel then takes the page cache and other programs' idle pages
        instead of the experts and the GPU's host buffers, which it cannot move without stalling the card";
    };

    batchSize = lib.mkOption {
      type = lib.types.int;
      default = 32768;
      description = "Logical batch size (-b), a ceiling like {option}`services.avalon.unifiedBatchSize`";
    };

    unifiedBatchSize = lib.mkOption {
      type = lib.types.int;
      default = 32768;
      description = "Unified batch size (-ub), the batch the unified KV cache works in. With -b it is
        what upstream runs now, and a ceiling rather than a promise: each prompt takes the largest ubatch
        the expert cache can lend VRAM for (about 20,500 tokens with 4 GiB less VRAM, 4,800 with 8 GiB),
        which upstream measures 11-20% faster prefill than 9536 on the RX 7900 XT. A card that can lend
        little VRAM gets a small ubatch on its own, so these want lowering only to cap what a prompt
        may ask for";
    };

    draftBatchSize = lib.mkOption {
      type = lib.types.int;
      default = model.draftBatchSize;
      defaultText = lib.literalMD "1024 for `qwen4`, 256 for `qwen3.8`, which is what each launcher passes";
      description = "Batch size of the MTP draft (-ubd). Qwen4's head drafts in the wider batch, and Avalon's own
        variable draft length (up to 4, {env}`LLAMA_MTP_ADAPT`) is ~10 % slower with it";
    };

    specType = lib.mkOption {
      type = lib.types.str;
      default = "draft-mtp";
      example = "ngram-simple,draft-mtp";
      description = "The drafter (--spec-type), one type or a comma-separated pair. Upstream's launcher
        asks for ngram-simple,draft-mtp: the n-gram catches repeated text (+71% on a code edit upstream,
        prose unchanged) and the MTP head drafts the rest. An n-gram draft that is not accepted still
        costs its verification pass, and acceptance of the pair fell well below that of draft-mtp alone on
        a gfx1100 host running agent traffic (see the README), so the module keeps the MTP head alone and
        leaves the pair to hosts whose traffic repeats";
    };

    draftMax = lib.mkOption {
      type = lib.types.int;
      default = 2;
      description = "Draft tokens per step (--spec-draft-n-max). Upstream's ceiling is 4, and the engine
        takes fewer: it decides the MTP draft's length token by token, keeping a draft token while its
        chance of being accepted pays for verifying it (+5.2% there against 2 fixed drafts, and
        {env}`LLAMA_MTP_ADAPT = 0` drafts the full ceiling every step). The ceiling costs what it gets
        back only where the drafts are accepted, so the module keeps 2; {option}`services.avalon.specType`
        and the README carry the acceptance numbers behind that";
    };

    draftVocab = lib.mkOption {
      type = lib.types.enum [
        "en-fr"
        "cjk"
        "latin"
        "fr"
        "cyrillic"
        "arabic"
        "en"
        "full"
      ];
      default = "en-fr";
      example = "cjk";
      description = "The tokens the MTP draft may propose (--spec-draft-vocab): one of the lists the engine ships in
        its own `share/avalon/draft-vocab`, or `full` for none of them. The draft's LM head is cut to the list at
        load, which makes every draft step faster; a token outside the list is never drafted, so the list wants the
        language of the answers. Strata's lists, as upstream's installer offers them: `en-fr` 69,948 tokens (English,
        code and French), `cjk` 106,299, `latin` 62,102, `cyrillic` 58,963, `arabic` 49,318, `fr` 46,211, `en`
        40,525. Strata measures 180 against 228 t/s for Russian on `cyrillic`, and 238 against 199 for Chinese on
        `latin`; its installer picks the list by the machine's languages, which a service has none of, and falls back
        to `en-fr`. An MTP draft only: with {option}`services.avalon.specType` on a plain n-gram the engine warns and
        ignores this";
    };

    languageFix = lib.mkOption {
      type = lib.types.submodule {
        options = {
          enable = lib.mkEnableOption "LPFchan's language-fix LoRA over the Qwen4 LM head";

          package = lib.mkOption {
            type = lib.types.package;
            default = pkgs.avalon-langfix;
            defaultText = lib.literalExpression "pkgs.avalon-langfix";
            description = "The adapter: 17.7 MB on {env}`output.weight` alone, rank 37";
          };

          file = lib.mkOption {
            type = lib.types.str;
            default = "qwen4-35b-a3b-multilingual-fix.gguf";
            description = "The adapter within {option}`services.avalon.languageFix.package`";
          };

          strength = lib.mkOption {
            type = lib.types.number;
            default = 1;
            example = 0.5;
            description = "How hard to apply it: 1 passes {option}`--lora`, any other value passes
              {option}`--lora-scaled FILE:strength`, which is what upstream's {env}`AVALON_LANGFIX` does with a
              strength in it";
          };
        };
      };
      default = { };
      defaultText = lib.literalExpression "{ }";
      example = {
        enable = true;
      };
      description = "LPFchan's language-fix LoRA for Qwen4-35B-A3B, off by default as it is upstream
        ({env}`AVALON_LANGFIX`). It works on the LM head alone against that model's drift into Han characters and
        stray English when answering in other languages, upstream measuring 7 of 18 answers with Han characters
        outside Japanese down to 1 of 18 for a perplexity +0.9 % on Strata's quality set and generation unchanged -
        which is why neither leaves it on by default. install.sh downloads it beside the model, and Qwen4 is the
        only model with one";
    };

    cacheQuantK = lib.mkOption {
      type = lib.types.str;
      default = "q8_0";
      description = "Key KV cache quantization (-ctk)";
    };

    cacheQuantV = lib.mkOption {
      type = lib.types.str;
      default = "q4_0";
      description = "Value KV cache quantization (-ctv)";
    };

    draftCacheQuant = lib.mkOption {
      type = lib.types.str;
      default = "q8_0";
      description = "The draft's KV cache quantization, applied to both cache types (-ctkd/-ctvd)";
    };

    modelFile = lib.mkOption {
      type = lib.types.str;
      default = model.modelFile;
      defaultText = lib.literalMD "the first shard of {option}`services.avalon.model`";
      description = "The file opened within {option}`services.avalon.modelPackage`; llama.cpp resolves the
        remaining shards beside it by name";
    };

    mtpFile = lib.mkOption {
      type = lib.types.str;
      default = model.mtpFile;
      defaultText = lib.literalMD "the draft head of {option}`services.avalon.model`";
      description = "The draft head within {option}`services.avalon.modelPackage`'s MTP/ directory";
    };

    vision.enable = lib.mkOption {
      type = lib.types.bool;
      default = false;
      example = true;
      description = "Accept images as well as text, by giving the server {option}`services.avalon.vision.package` with `-mm`. The engine builds llama.cpp's mtmd library either way, so this costs no rebuild - only the encoder file and the flag. Either model works with the projector defaulting here: upstream measures Unsloth's F16 file on Qwen3.8 and ggml-org's Q8_0 one on Qwen4 (its docs/vision.md), and neither Avalon quant carries a projector of its own";
    };

    vision.package = lib.mkOption {
      type = lib.types.package;
      default = model.visionPackage;
      defaultText = lib.literalMD "`pkgs.avalon-mmproj` for `qwen3.8`, `pkgs.avalon-mmproj-qwen4` for `qwen4`";
      description = "The multimodal projector: the vision tower and its projection into the model's embedding length, which neither Avalon quant publishes. `qwen3.8` takes Unsloth's `mmproj-F16.gguf`, 904 MB, shared by the whole Flash-Next line; `qwen4` takes ggml-org's `mmproj-Qwen4-35B-A3B-Q8_0.gguf`, 614 MB";
    };

    vision.file = lib.mkOption {
      type = lib.types.str;
      default = model.visionFile;
      defaultText = lib.literalMD "the projector file of {option}`services.avalon.model`";
      description = "The projector within {option}`services.avalon.vision.package`";
    };

    vision.maxTokens = lib.mkOption {
      type = lib.types.nullOr lib.types.int;
      default = null;
      example = 576;
      description = "Image tokens per picture (--image-max-tokens); the file decides when null. The projector of `qwen3.8` works at 768x768 with 16-pixel patches and a 2x2 merge, so a full-resolution picture is 576 tokens there";
    };

    vision.minTokens = lib.mkOption {
      type = lib.types.nullOr lib.types.int;
      default = null;
      example = 1024;
      description = "Floor on image tokens per picture (--image-min-tokens); the file decides when null. The server warns at load that Qwen-VL wants 1024 for grounding - boxes and positions - which upstream does not need to read text or describe a picture";
    };

    vision.offload = lib.mkOption {
      type = lib.types.bool;
      default = false;
      example = true;
      description = "Encode on the card rather than the CPU (left false, the unit passes `--no-mmproj-offload`, as upstream's launcher does). The tower wants ~0.9 GiB of VRAM, 0.6 GiB for `qwen4`'s Q8_0 file, which upstream leaves with the expert cache: a picture then costs a few seconds of CPU before its prompt, and a card with VRAM to spare can take the tower instead";
    };

    host = lib.mkOption {
      type = lib.types.str;
      default = "127.0.0.1";
      description = "Bind address (--host)";
    };

    port = lib.mkOption {
      type = lib.types.port;
      default = 8080;
      description = "Bind port (--port)";
    };

    stateDir = lib.mkOption {
      type = lib.types.str;
      default = "/var/lib/avalon";
      description = "The server's working directory, where llama.cpp writes its caches; created by
        StateDirectory when left at the default";
    };

    user = lib.mkOption {
      type = lib.types.str;
      default = "avalon";
      description = "Account the server runs as";
    };

    group = lib.mkOption {
      type = lib.types.str;
      default = "avalon";
      description = "Group the server runs as";
    };

    extraArgs = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [ ];
      example = [
        "--moe-cache-cpu-overlap"
        "2"
      ];
      description = "Appended to the command line after the upstream flags";
    };

    env = lib.mkOption {
      type = lib.types.attrsOf lib.types.str;
      default = { };
      example = {
        AMD_P2U_WAIT_ENABLE = "1";
        HIPBLASLT_HEURISTICS_CACHE_CAPACITY = "3000";
        GGML_CUDA_MOE_ARENA_MB = "16384";
        GGML_CUDA_MOE_ARENA_MARGIN_MB = "8192";
      };
      description =
        "Process environment for the unit, for the engine's tuning switches. "
        + "GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB is set to 256 for qwen4, which is what upstream measures with, "
        + "and {option}`services.avalon.env` covers it, "
        + "GGML_CUDA_MOE_ARENA_MB sizes the experts' RAM arena (auto: whatever is free at start), "
        + "GGML_CUDA_MOE_ARENA_MARGIN_MB is the free-RAM margin of that choice "
        + "({option}`services.avalon.arenaMarginMb` sets it), "
        + "LLAMA_STAGES = 0 runs two cards on the shared-experts path instead of as pipeline stages, "
        + "LLAMA_MTP_ADAPT = 0 drafts {option}`services.avalon.draftMax` tokens every step instead of "
        + "choosing the draft's length token by token";
    };

    openFirewall = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = "Open {option}`services.avalon.port` in the firewall";
    };
  };

  config = lib.mkIf cfg.enable {
    # What the declared card decides, every one a lib.mkDefault so a value set beside it still wins.
    services.avalon.hipArchs = lib.mkIf (hw.gpu != null) (lib.mkDefault [ hw.gpu ]);
    services.avalon.launchBlocking = lib.mkIf (hw.gpu == "gfx1151") (lib.mkDefault true);
    services.avalon.hipMaxHwQueues = lib.mkIf (queueCap hw.gpu != null) (
      lib.mkDefault (queueCap hw.gpu)
    );
    services.avalon.maxContext = lib.mkIf (hw.vramGb != null && hw.vramGb < vramFloor) (
      lib.mkDefault 65536
    );

    warnings = map (c: c.message) (lib.filter (c: !c.condition && (!c.fatal || !hw.strict)) checks);

    assertions = [
      {
        assertion = cfg.stateDir == "/var/lib/avalon" || cfg.stateDir == "/var/lib/${cfg.user}";
        message = "services.avalon.stateDir must be /var/lib/${cfg.user}, which StateDirectory creates";
      }
      {
        assertion = !cfg.languageFix.enable || cfg.model == "qwen4";
        message = ''
          services.avalon.languageFix.enable needs services.avalon.model = "qwen4": LPFchan's adapter is written
          against that model's LM head, and upstream downloads none for Qwen3.8-Flash-Next
        '';
      }
    ]
    ++ map (c: {
      assertion = c.condition || !c.fatal || !hw.strict;
      inherit (c) message;
    }) checks;

    boot.kernel.sysctl = lib.mkIf cfg.kernelMemoryTuning {
      "vm.compaction_proactiveness" = lib.mkDefault 0;
      "vm.watermark_boost_factor" = lib.mkDefault 0;
      "vm.watermark_scale_factor" = lib.mkDefault 30;
    };

    users.users.${cfg.user} = {
      group = cfg.group;
      isSystemUser = true;
    };
    users.groups.${cfg.group} = { };

    systemd.services.avalon = {
      description = "Avalon model server";
      after = [ "network.target" ];
      wantedBy = [ "multi-user.target" ];

      serviceConfig = {
        User = cfg.user;
        Group = cfg.group;
        StateDirectory = cfg.user;
        WorkingDirectory = cfg.stateDir;
        # The first prompt loads the graph and fills the expert cache, which takes minutes on a small
        # card: nothing may time the start out.
        TimeoutStartSec = "infinity";
        ExecStart = lib.escapeShellArgs (
          [
            "${cfg.package}/bin/llama-server"
            "-m"
            "${cfg.modelPackage}/${cfg.modelFile}"
            "-c"
            (toString cfg.maxContext)
            "-b"
            (toString cfg.batchSize)
            "-ub"
            (toString cfg.unifiedBatchSize)
            "-fa"
            "on"
            "-ctk"
            cfg.cacheQuantK
            "-ctv"
            cfg.cacheQuantV
            "--jinja"
            "--parallel"
            "1"
            "-md"
            "${cfg.modelPackage}/MTP/${cfg.mtpFile}"
            "--spec-type"
            cfg.specType
            "--spec-draft-n-max"
            (toString cfg.draftMax)
            "-ubd"
            (toString cfg.draftBatchSize)
            "-ctkd"
            cfg.draftCacheQuant
            "-ctvd"
            cfg.draftCacheQuant
            "--host"
            cfg.host
            "--port"
            (toString cfg.port)
          ]
          ++ draftVocabFlags
          ++ lib.optionals cfg.vision.enable (
            [
              "-mm"
              "${cfg.vision.package}/${cfg.vision.file}"
            ]
            ++ lib.optionals (cfg.vision.maxTokens != null) [
              "--image-max-tokens"
              (toString cfg.vision.maxTokens)
            ]
            ++ lib.optionals (cfg.vision.minTokens != null) [
              "--image-min-tokens"
              (toString cfg.vision.minTokens)
            ]
            ++ lib.optionals (!cfg.vision.offload) [
              "--no-mmproj-offload"
            ]
          )
          ++ languageFixFlags
          ++ cfg.extraArgs
        );
        # cfg.env wins, so the workaround can be overridden by hand.
        Environment = lib.mapAttrsToList (name: value: "${name}=${value}") (
          model.env
          // lib.optionalAttrs cfg.launchBlocking {
            HIP_LAUNCH_BLOCKING = "1";
          }
          // lib.optionalAttrs (cfg.arenaMarginMb != null) {
            GGML_CUDA_MOE_ARENA_MARGIN_MB = toString cfg.arenaMarginMb;
          }
          // lib.optionalAttrs (cfg.hipMaxHwQueues != null) {
            GPU_MAX_HW_QUEUES = toString cfg.hipMaxHwQueues;
          }
          // cfg.env
        );
        Restart = "on-failure";
        RestartSec = 10;
        # The card is reached through the kernel driver, so /dev/kfd and /dev/dri stay visible (no
        # PrivateDevices) and the unit needs these groups.
        SupplementaryGroups = [
          "render"
          "video"
        ];
        # ROCm pins the resident experts, and wants an unlimited memlock for that
        LimitMEMLOCK = "infinity";
        NoNewPrivileges = true;
        ProtectSystem = "strict";
        ProtectHome = true;
        PrivateTmp = true;
        ReadWritePaths = [ cfg.stateDir ];
      }
      // lib.optionalAttrs cfg.disableSwap {
        # the server in a scope that never swaps, as upstream's launcher runs it
        MemorySwapMax = "0";
      };
    };

    networking.firewall.allowedTCPPorts = lib.optionals cfg.openFirewall [ cfg.port ];
  };
}
