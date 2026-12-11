# The service module, evaluated into a bootable system: the smoke test for modules/services/avalon.nix.
#
#   nix build --impure -f tests/module.nix --no-link --print-out-paths
#   nix build --impure -f tests/module.nix --argstr model qwen4 --no-link --print-out-paths
#
# Realising the toplevel fetches the pinned weights - ~91 GiB for qwen3.8, ~39 GiB for qwen4 - and starts nothing.
# This test turns on the two opt-in downloads too: the image encoder (904 MB for qwen3.8, 614 MB for qwen4) and, for
# qwen4, LPFchan's language-fix LoRA (17.7 MB). To look at the command line without fetching anything:
#
#   nix eval --impure --expr '(import ./tests/module.nix { model = "qwen4"; })'   # the toplevel, without realising it
#   nix eval --impure -f tests/module.nix --argstr model qwen4                    # ditto, the path alone
#
# The host's hardware can be declared here too, which is what services.avalon.hardware does on a real system. The
# machine this test describes is a gfx1151 with 64 GiB of RAM, so these two say what install.sh would stop on:
#
#   nix eval --impure -f tests/module.nix --argstr model qwen4 --arg ramGb 8        # too little RAM for that model
#   nix eval --impure -f tests/module.nix --argstr gpu gfx1100                      # hipArchs compiles it nothing
#
# Every value set here besides the derived ones wins over them, which is why hipArchs, launchBlocking and
# hipMaxHwQueues are set outright: they cover what a gfx1151 host would otherwise be given.
{
  model ? "qwen3.8",
  ramGb ? 64,
  vramGb ? null,
  gpu ? "gfx1151",
  avx2 ? true,
  strict ? true,
}:
let
  src = <nixpkgs>;
  pkgs = import src {
    config.allowUnfree = true;
    overlays = [ (import ../overlays/default.nix) ];
  };
in
(import (src + /nixos/lib/eval-config.nix) {
  inherit pkgs;
  system = "x86_64-linux";
  modules = [
    ../modules/services/avalon.nix
    {
      nixpkgs.hostPlatform = "x86_64-linux";
      boot.loader.grub.enable = false;
      fileSystems."/".device = "/dev/root";
      fileSystems."/".fsType = "ext4";
      users.users.root.initialPassword = "test";
      services.avalon = {
        enable = true;
        inherit model;
        hardware = {
          inherit
            ramGb
            vramGb
            gpu
            avx2
            strict
            ;
        };
        hipArchs = [ "gfx1151" ];
        launchBlocking = true;
        vision.enable = true; # each model takes the projector of its own line
        languageFix.enable = model == "qwen4"; # upstream ships an adapter for Qwen4 alone
        openFirewall = true;
        hipMaxHwQueues = 5;
        specType = "ngram-simple,draft-mtp";
        draftMax = 4;
        env.AMD_P2U_WAIT_ENABLE = "1";
        extraArgs = [
          "--moe-cache-cpu-overlap"
          "2"
        ];
      };
    }
  ];
}).config.system.build.toplevel
