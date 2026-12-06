# The Avalon inference service: llama-server from the Avalon fork serving one of the two pinned GGUF quants -
# Qwen3.8-Flash-Next, the reference, or Qwen4-35B-A3B - on an AMD card, with the launch flags upstream's
# install.sh hands the server for that model.
#
#   services.avalon.enable = true;
#   services.avalon.model = "qwen4";            # Qwen4-35B-A3B: ~39 GiB of files, measured with 64 GB of RAM
#   services.avalon.hipArchs = [ "gfx1151" ];   # the card's ISA, which the engine is compiled for
#   services.avalon.launchBlocking = true;      # needed for correct output on that integrated RDNA3.5
#   services.avalon.hipMaxHwQueues = 5;         # keeps the card idle: RDNA3/4 MES pegs it at 100% above 8 queues
#   services.avalon.vision.enable = true;       # images as well as text, with the shared Flash-Next projector,
#                                               # which encodes on the CPU unless vision.offload is set (Qwen3.8)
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
  mmprojName = "mmproj-F16.gguf";

  # What upstream's install.sh hands the server per model: the package to open, the first shard, the draft head,
  # the draft batch, and the environment. Qwen3.8 ships its expert ranking and its MTP head in the model's own
  # repository; Qwen4's head is ggml-org's Q8_0 (its BF16 one aborts at load) and it ships no ranking at all.
  models = {
    "qwen3.8" = {
      package = pkgs.avalon-model;
      modelFile = "Qwen3.8-Flash-Next-Avalon-IQ3KS-00001-of-00033.gguf";
      mtpFile = "mtp-Qwen3.8-Flash-Next-shared-IQ3K-IQ4NL-FR65k.gguf";
      draftBatchSize = 256;
      env = { };
      vision = true;
    };
    qwen4 = {
      package = pkgs.avalon-model-qwen4;
      modelFile = "Qwen4-35B-A3B-Avalon-IQ4K-00001-of-00003.gguf";
      mtpFile = "mtp-Qwen4-35B-A3B-Q8_0.gguf";
      draftBatchSize = 1024;
      # the expert cache's floor, and what upstream measures with: Qwen4's experts are ~0.7 MiB down projections
      env = {
        GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB = "256";
      };
      vision = false;
    };
  };
  model = models.${cfg.model};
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
        {option}`services.avalon.draftBatchSize`, and the environment of
        {env}`GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB`; {option}`services.avalon.vision.enable` holds to `qwen3.8`,
        for which the shared projector exists";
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
        null leaves the engine's own cap of 7. RDNA3 and RDNA4 MES loses track of a process that holds 9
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
      description = "Accept images as well as text, by giving the server {option}`services.avalon.vision.package` with `-mm`. The engine builds llama.cpp's mtmd library either way, so this costs no rebuild - only the encoder file and the flag. It holds to {option}`services.avalon.model` = `qwen3.8`, the line the projector is measured with";
    };

    vision.package = lib.mkOption {
      type = lib.types.package;
      default = pkgs.avalon-mmproj;
      description = "The multimodal projector: the vision tower the Qwen3.8-Flash-Next line shares, 904 MB. It comes from Unsloth's quantization, the file upstream's installer downloads and its launcher loads, since Avalon publishes no projector";
    };

    vision.file = lib.mkOption {
      type = lib.types.str;
      default = mmprojName;
      description = "The projector within {option}`services.avalon.vision.package`";
    };

    vision.maxTokens = lib.mkOption {
      type = lib.types.nullOr lib.types.int;
      default = null;
      example = 576;
      description = "Image tokens per picture (--image-max-tokens); the file decides when null. The encoder works at 768x768 with 16-pixel patches and a 2x2 merge, so a full-resolution picture is 576 tokens";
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
      description = "Encode on the card rather than the CPU (left false, the unit passes `--no-mmproj-offload`, as upstream's launcher does). The tower wants ~0.9 GiB of VRAM, which upstream leaves with the expert cache: a picture then costs a few seconds of CPU before its prompt, and a card with VRAM to spare can take the tower instead";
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
    assertions = [
      {
        assertion = cfg.stateDir == "/var/lib/avalon" || cfg.stateDir == "/var/lib/${cfg.user}";
        message = "services.avalon.stateDir must be /var/lib/${cfg.user}, which StateDirectory creates";
      }
      {
        assertion = !cfg.vision.enable || model.vision;
        message = ''
          services.avalon.vision.enable needs services.avalon.model = "qwen3.8": Avalon publishes no projector for
          Qwen4-35B-A3B, and upstream has not tried one with it (its install.sh downloads none for that model)
        '';
      }
    ];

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
