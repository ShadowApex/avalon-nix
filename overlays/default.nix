final: prev:
let
  avalon-mtp = final.callPackage ../pkgs/by-name/av/avalon-mtp/package.nix { };
  avalon-mtp-qwen4 = final.callPackage ../pkgs/by-name/av/avalon-mtp-qwen4/package.nix { };
  avalon-mmproj = final.callPackage ../pkgs/by-name/av/avalon-mmproj/package.nix { };
  avalon-mmproj-qwen4 = final.callPackage ../pkgs/by-name/av/avalon-mmproj-qwen4/package.nix { };
  avalon-langfix = final.callPackage ../pkgs/by-name/av/avalon-langfix/package.nix { };
in
{
  inherit
    avalon-mtp
    avalon-mtp-qwen4
    avalon-mmproj
    avalon-mmproj-qwen4
    avalon-langfix
    ;

  avalon = final.callPackage ../pkgs/by-name/av/avalon/package.nix { };

  # No projector is passed in here: images are the service's choice (services.avalon.vision.enable takes
  # avalon-mmproj for qwen3.8 and avalon-mmproj-qwen4 for qwen4), and a consumer that wants one inside the model
  # directory can override that model with mmprojPackage = pkgs.avalon-mmproj. avalon-langfix is not linked in
  # either: it reaches llama-server as --lora on the service's own command line.
  avalon-model = final.callPackage ../pkgs/by-name/av/avalon-model/package.nix {
    mtpPackage = avalon-mtp;
  };
  avalon-model-qwen4 = final.callPackage ../pkgs/by-name/av/avalon-model-qwen4/package.nix {
    mtpPackage = avalon-mtp-qwen4;
  };
}
