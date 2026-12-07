"""Launch the RTX 5090 runs in ../raw that are not part of scripts/final_5090.sh. Uses the repository's production
code unchanged. Every phase is resumable (finished result.json cells are skipped). Weights are not saved.

  core8_14         six-method comparison on the 9.72M model, seeds 8-14            -> runs/rebuttal_core_8_14
  climbmix         same comparison on byte-level ClimbMix (make_climbmix_bytes.py), seeds 3-7
                                                                                   -> runs/rebuttal_climbmix
  large_core_6_7   six-method comparison on the 151M model chosen by final_5090.sh, seeds 6-7
                                                                                   -> runs/rebuttal_large_w1024_core
  ceiling_cadence  probe with ceiling 0.2 (default), 0.1 and 0.05, and probe every 25 updates, 9.72M model, seeds 3-7,
                   with a reporting point every 100 update-equivalents of FLOPs   -> runs/rebuttal_extras

Run each phase in its own process (phases patch module globals), from the repository root:
  python results/rtx-5090-2026-12-07/code/launch_runs.py core8_14
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from curvature_muon import budget, data, production as prod  # noqa: E402

RUNS = REPO / "runs"
prod.save_weights = lambda trial, path: None


def production_protocol():
    return json.loads((REPO / "configs/production.json").read_text())


def core8_14():
    protocol = production_protocol()
    for seed in range(8, 15):
        prod.run_core(protocol, "cuda", [seed], RUNS / "rebuttal_core_8_14")


def climbmix():
    root = RUNS / "rebuttal_climbmix"
    root.mkdir(parents=True, exist_ok=True)
    for module in (data, budget, prod):
        module.DATA = RUNS / "data_climbmix_bytes"
    base = production_protocol()
    config, batches, costs, _ = prod.setup(base, "cuda")
    unit = costs.muon_update  # caps = 500 / 1,000 / 2,000 fixed-Muon updates on this vocabulary
    protocol = dict(base, caps=dict(low=500 * unit, middle=1000 * unit, high=2000 * unit))
    del protocol["fallback_caps"]
    protocol["dataset"] = str(prod.DATA)
    prod.write_json(root / "protocol.json", protocol)
    config, batches, costs, caps = prod.setup(protocol, "cuda")
    prod.manifest(protocol, config, costs, "cuda", root / "manifest", dict(seeds=[3, 4, 5, 6, 7]))
    for seed in (3, 4, 5, 6, 7):
        prod.run_core(protocol, "cuda", [seed], root)


def large_core_6_7():
    final = RUNS / "final_5090"
    width = json.loads((final / "selected_size.json").read_text())["width"]
    protocol = json.loads((final / f"width{width}" / "protocol.json").read_text())
    root = RUNS / f"rebuttal_large_w{width}_core"
    for seed in (6, 7):
        prod.run_core(protocol, "cuda", [seed], root)
        for state in (root / f"seed{seed}").glob("*/mechanism_state_*.pt"):
            state.unlink()


ARMS = [  # (folder, production arm, config changes)
    ("independent", "independent_muon", {}),
    ("independent_clip0.1", "independent_muon", {"lr_max": 0.1}),
    ("independent_clip0.05", "independent_muon", {"lr_max": 0.05}),
    ("independent_every25", "independent_muon", {"probe_every": 25}),
]


def ceiling_cadence():
    protocol = production_protocol()
    config, batches, costs, caps = prod.setup(protocol, "cuda")
    unit = dict(caps)["low"] // 500
    names = {500: "low", 1000: "middle", 2000: "high"}
    dense = [(names.get(u, f"u{u}"), u * unit) for u in range(100, 2001, 100)]
    assert dict(dense)["low"] == dict(caps)["low"] and dict(dense)["high"] == dict(caps)["high"]
    for seed in (3, 4, 5, 6, 7):
        for folder, arm, changes in ARMS:
            out = RUNS / "rebuttal_extras" / f"seed{seed}" / folder
            if not (out / "result.json").exists():
                prod.run_trajectory(arm, dict(config, **changes), batches, costs, dense, seed, out, "cuda")


PHASES = dict(core8_14=core8_14, climbmix=climbmix, large_core_6_7=large_core_6_7, ceiling_cadence=ceiling_cadence)

if __name__ == "__main__":
    for name in sys.argv[1:]:
        PHASES[name]()
