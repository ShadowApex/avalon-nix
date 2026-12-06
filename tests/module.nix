# The service module, evaluated into a bootable system: the smoke test for modules/services/avalon.nix.
#
#   nix build --impure -f tests/module.nix --no-link --print-out-paths
#   nix build --impure -f tests/module.nix --argstr model qwen4 --no-link --print-out-paths
#
# Realising the toplevel fetches the pinned weights - ~91 GiB for qwen3.8, plus the 904 MB image encoder this test
# turns on, ~39 GiB for qwen4 - and starts nothing. To look at the command line without fetching anything:
#
#   nix eval --impure --expr '(import ./tests/module.nix { model = "qwen4"; })'   # the toplevel, without realising it
#   nix eval --impure -f tests/module.nix --argstr model qwen4                    # ditto, the path alone
{
  model ? "qwen3.8",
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
        hipArchs = [ "gfx1151" ];
        launchBlocking = true;
        vision.enable = model == "qwen3.8"; # no projector exists for qwen4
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
