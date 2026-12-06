# services.avalon.hardware: what a declared card derives, and install.sh's checks against what the host
# declares. Nothing here realises anything - the weights are not fetched and nothing boots.
#
#   nix eval --impure -f tests/hardware.nix ok          # true when every case holds, an error naming it otherwise
#   nix eval --impure -f tests/hardware.nix problems    # what is wrong; [] when nothing is
#   nix eval --impure -f tests/hardware.nix summary     # the derived values and warnings of every case
#
# A case states the model, the hardware it declares, the values hardware is meant to derive, and the warnings
# it expects as substrings, so the wording around them can move: every warning raised has to be one that was
# expected, and every string expected has to be raised. `fails` holds the cases install.sh stops on, which
# have to throw while services.avalon.hardware.strict = true and go past them as warnings when it is false.
{ }:
let
  src = <nixpkgs>;
  pkgs = import src {
    config.allowUnfree = true;
    overlays = [ (import ../overlays/default.nix) ];
  };
  lib = pkgs.lib;

  eval =
    extra:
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
          system.stateVersion = "26.03";
          services.avalon = {
            enable = true;
          }
          // extra;
        }
      ];
    });

  avalon = extra: (eval extra).config.services.avalon;

  # The four values services.avalon.hardware derives, and only the warnings this module raises.
  derived =
    extra:
    let
      cfg = avalon extra;
    in
    {
      inherit (cfg)
        hipArchs
        launchBlocking
        hipMaxHwQueues
        maxContext
        ;
    };

  warnings =
    extra:
    builtins.filter (w: lib.hasInfix "services.avalon" w || lib.hasInfix "ROCm" w)
      (eval extra).config.warnings;

  # The assertions the module raises and the host fails. Reading them is what nixos-rebuild does before it
  # refuses to build a system, so a failing one here is a system that will not evaluate.
  failing =
    extra: map (a: a.message) (builtins.filter (a: !a.assertion) (eval extra).config.assertions);

  withStrict =
    extra: strict:
    extra
    // {
      hardware = (extra.hardware or { }) // {
        inherit strict;
      };
    };

  cases = [
    {
      # Nothing declared: nothing derived, nothing checked, every option keeps the default it had.
      name = "nothing declared";
      config.model = "qwen3.8";
      expect = {
        hipArchs = [
          "gfx1100"
          "gfx1101"
          "gfx1102"
          "gfx1151"
        ];
        launchBlocking = false;
        hipMaxHwQueues = null;
        maxContext = 262144;
      };
      expectWarnings = [ ];
    }
    {
      # The card upstream tunes on, with the RAM it measures it with: nothing to say.
      name = "gfx1100 reference";
      config = {
        model = "qwen3.8";
        hardware = {
          ramGb = 64;
          vramGb = 24;
          gpu = "gfx1100";
          avx2 = true;
        };
      };
      expect = {
        hipArchs = [ "gfx1100" ];
        launchBlocking = false;
        hipMaxHwQueues = 5;
        maxContext = 262144;
      };
      expectWarnings = [ ];
    }
    {
      # Qwen4 with 64 GB, which is where upstream measures it: its experts and embedding table want the RAM.
      name = "qwen4 with 64 GB";
      config = {
        model = "qwen4";
        hardware = {
          ramGb = 64;
          vramGb = 24;
          gpu = "gfx1100";
        };
      };
      expect = {
        hipArchs = [ "gfx1100" ];
        launchBlocking = false;
        hipMaxHwQueues = 5;
        maxContext = 262144;
      };
      expectWarnings = [ ];
    }
    {
      # The APU upstream's installer refuses but its ROCm CI runs: launches serialized, and a queue cap.
      name = "gfx1151 on 128 GB";
      config = {
        model = "qwen3.8";
        hardware = {
          ramGb = 128;
          gpu = "gfx1151";
        };
      };
      expect = {
        hipArchs = [ "gfx1151" ];
        launchBlocking = true;
        hipMaxHwQueues = 5;
        maxContext = 262144;
      };
      expectWarnings = [ "an APU, which upstream's install.sh refuses" ];
    }
    {
      # RDNA4: unmeasured upstream, no RDNA3-only prompt kernels, and 16 GB of VRAM under a 256k context.
      name = "gfx1201 with 16 GB of VRAM";
      config = {
        model = "qwen3.8";
        hardware = {
          ramGb = 64;
          vramGb = 16;
          gpu = "gfx1201";
        };
      };
      expect = {
        hipArchs = [ "gfx1201" ];
        launchBlocking = false;
        hipMaxHwQueues = 5;
        maxContext = 65536;
      };
      expectWarnings = [
        "RDNA4 is reported working by a user"
        "the 256k context with MTP may not fit"
      ];
    }
    {
      # RDNA2 has no MES queue wedge to keep the process under, and the same 16 GB of VRAM.
      name = "gfx1030 with 16 GB of VRAM";
      config = {
        model = "qwen3.8";
        hardware = {
          ramGb = 32;
          vramGb = 16;
          gpu = "gfx1030";
        };
      };
      expect = {
        hipArchs = [ "gfx1030" ];
        launchBlocking = false;
        hipMaxHwQueues = null;
        maxContext = 65536;
      };
      expectWarnings = [
        "should work, not measured"
        "the 256k context with MTP may not fit"
      ];
    }
    {
      # Below the line upstream measures the model with: 28 GiB for Qwen3.8, 56 for Qwen4.
      name = "qwen3.8 on 20 GB of RAM";
      config = {
        model = "qwen3.8";
        hardware.ramGb = 20;
      };
      expectWarnings = [ "measured with 28 GiB" ];
    }
    {
      name = "qwen4 on 40 GB of RAM";
      config = {
        model = "qwen4";
        hardware.ramGb = 40;
      };
      expectWarnings = [ "measured with 56 GiB" ];
    }
    {
      # A Strix Halo with less than 64 GB: the card maps system RAM rather than carrying its own.
      name = "gfx1151 on 32 GB of RAM";
      config = {
        model = "qwen3.8";
        hardware = {
          ramGb = 32;
          gpu = "gfx1151";
        };
      };
      expectWarnings = [
        "an APU, which upstream's install.sh refuses"
        "a Strix Halo host wants 64 GiB or more"
      ];
    }
    {
      # The engine is built for x86-64-v3, and part of the hosted MoE's experts run on the CPU.
      name = "a CPU without AVX2";
      config = {
        model = "qwen3.8";
        hardware.avx2 = false;
      };
      expectWarnings = [ "slower generic kernels" ];
    }
    {
      # An explicit value beside each derived one, and a hipArchs holding the declared card among others.
      name = "explicit values win over the derived ones";
      config = {
        model = "qwen3.8";
        hardware = {
          ramGb = 64;
          vramGb = 16;
          gpu = "gfx1151";
        };
        hipArchs = [
          "gfx1100"
          "gfx1151"
        ];
        launchBlocking = false;
        hipMaxHwQueues = null;
        maxContext = 262144;
      };
      expect = {
        hipArchs = [
          "gfx1100"
          "gfx1151"
        ];
        launchBlocking = false;
        hipMaxHwQueues = null;
        maxContext = 262144;
      };
      expectWarnings = [
        "an APU, which upstream's install.sh refuses"
        "the 256k context with MTP may not fit"
      ];
    }
  ];

  # What install.sh fails on: the evaluation has to fail with it, and FORCE=1's counterpart goes past it.
  fails = [
    {
      name = "8 GB of RAM for Qwen4";
      config = {
        model = "qwen4";
        hardware.ramGb = 8;
      };
      fatal = [ "too little RAM for Qwen4-35B-A3B" ];
      warn = [
        "too little RAM for Qwen4-35B-A3B"
        "measured with 56 GiB"
      ];
    }
    {
      name = "8 GB of RAM for Qwen3.8";
      config = {
        model = "qwen3.8";
        hardware.ramGb = 8;
      };
      fatal = [ "too little RAM for Qwen3.8-Flash-Next" ];
      warn = [
        "too little RAM for Qwen3.8-Flash-Next"
        "measured with 28 GiB"
      ];
    }
    {
      name = "a card hipArchs compiles nothing for";
      config = {
        model = "qwen3.8";
        hardware.gpu = "gfx1100";
        hipArchs = [ "gfx1151" ];
      };
      fatal = [ "compiles no kernels for services.avalon.hardware.gpu = gfx1100" ];
      warn = [ "compiles no kernels for services.avalon.hardware.gpu = gfx1100" ];
    }
    {
      name = "something that is not an ISA";
      config = {
        model = "qwen3.8";
        hardware.gpu = "radeon-7900";
      };
      fatal = [
        "not an AMD GPU ISA"
        "every entry wants an AMD GPU ISA"
      ];
      warn = [
        "not an AMD GPU ISA"
        "every entry wants an AMD GPU ISA"
        "should work, not measured"
      ];
    }
  ];

  # Every message raised has to be one expected, and every string expected has to be raised.
  matchProblems =
    name: raisedWhat: missingWhat: expect: raised:
    (map (m: "${name}: unexpected ${raisedWhat}: ${m}") (
      builtins.filter (m: !lib.any (e: lib.hasInfix e m) expect) raised
    ))
    ++ (map (e: "${name}: ${missingWhat} ${e}") (
      builtins.filter (e: !lib.any (m: lib.hasInfix e m) raised) expect
    ));

  caseProblems =
    c:
    let
      got = derived c.config;
      expect = c.expect or { };
      wrong = builtins.filter (n: got.${n} != expect.${n}) (builtins.attrNames expect);
    in
    (map (
      n: "${c.name}: ${n} comes to ${builtins.toJSON got.${n}}, not ${builtins.toJSON expect.${n}}"
    ) wrong)
    ++ matchProblems c.name "warning" "nothing warns that" (c.expectWarnings or [ ]) (
      warnings c.config
    );

  # Strict: the host's claim fails an assertion, which is what stops a system from building. Loose: nothing
  # fails, and every message comes through as a warning.
  failProblems =
    f:
    let
      strict = failing f.config;
      loose = withStrict f.config false;
    in
    matchProblems f.name "assertion" "nothing asserts that" f.fatal strict
    ++ matchProblems f.name "assertion" "nothing fails" [ ] (failing loose)
    ++ matchProblems f.name "warning" "nothing warns that" f.warn (warnings loose);

  problems = (lib.concatMap caseProblems cases) ++ (lib.concatMap failProblems fails);

  summary = builtins.listToAttrs (
    map (c: {
      name = c.name;
      value = {
        inherit (c) config;
        derived = derived c.config;
        warnings = warnings c.config;
      };
    }) cases
  );
in
{
  inherit
    cases
    fails
    problems
    summary
    ;

  ok =
    if problems == [ ] then
      true
    else
      throw ("avalon hardware tests:\n" + lib.concatStringsSep "\n" problems);
}
