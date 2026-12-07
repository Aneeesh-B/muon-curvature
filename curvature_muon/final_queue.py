"""Final Tiny Shakespeare campaign. See docs/final-5090-experiments.md."""
import argparse
import json
import subprocess
import time
from pathlib import Path

from . import production as prod
from .data import ROOT
import torch


def read(path):
    return json.loads(path.read_text())


def freeze(path, value):
    """Refuse to mix different experimental settings when resuming a directory."""
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Settings changed in {path}. Pick a fresh --root.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    prod.write_json(temporary, value)
    temporary.replace(path)


def small_campaign(protocol, device, root):
    config, batches, costs, caps = prod.setup(protocol, device)
    policies = {"every50": {}, "every100": {"probe_every": 100},
                "early_stop": {"probe_stop": 500}, "late_cap": {"late_cap_start": 500}}
    seeds = protocol["seeds"] + protocol["extra_seeds"]
    freeze(root / "settings.json", dict(protocol=protocol, training=config, policies=policies, seeds=seeds))
    prod.manifest(protocol, config, costs, device, root / "manifest", dict(policies=policies, seeds=seeds))
    for seed in seeds:
        folder = root / f"seed{seed}"
        if seed == seeds[0]:
            prod.run_trajectory("fixed_muon", config, batches, costs, caps, seed, folder / "fixed_muon", device)
        for name, changes in policies.items():
            compare_branch = name in ("every50", "early_stop", "late_cap")
            prod.run_trajectory("independent_muon", dict(config, **changes), batches, costs, caps, seed,
                                folder / name, device, isolation_step=500 if compare_branch else None,
                                save_isolation_state=compare_branch)
        reference = folder / "every50"
        reference_result = read(reference / "result.json")
        for name in ("early_stop", "late_cap"):
            result = read(folder / name / "result.json")
            # Wall-clock counters vary; only scientific quantities must match.
            for key in ("step", "flops", "lr", "reporting"):
                if (reference_result["isolation"] or {}).get(key) != (result["isolation"] or {}).get(key):
                    raise RuntimeError(f"Pre-branch mismatch for {name}, seed {seed}, {key}")
            if result["isolation"]:
                compare_branch_states(reference, folder / name)
        if seed == seeds[0]:
            rows = []
            for local, arm in (("fixed_muon", "fixed_muon"), ("every50", "independent_muon")):
                archive = ROOT / "results/production/raw" / folder.name / arm / "result.json"
                for old, new in zip(read(archive)["points"], read(folder / local / "result.json")["points"]):
                    rows.append(dict(arm=arm, cap=new["cap"], archive_steps=old["selected_trajectory_steps"],
                                     new_steps=new["selected_trajectory_steps"], archive_flops=old["flops"],
                                     new_flops=new["flops"], archive_reporting=old["reporting"],
                                     new_reporting=new["reporting"]))
            prod.write_json(folder / "archive_comparison.json", rows)


def compare_branch_states(reference, variant):
    def load(folder):
        return torch.load(folder / "state_update500.pt", weights_only=False, map_location="cpu")
    original, branch = load(reference), load(variant)
    for key in ("model", "muon", "adam", "rng", "train_generator", "calibration_generator"):
        torch.testing.assert_close(original[key], branch[key], rtol=0, atol=0)


def large_protocol(base, width, device, root):
    config = read(ROOT / base["training_config"])
    config.update(n_layer=12, n_embd=width, n_head=width // 64)
    train_path = root / "training.json"
    freeze(train_path, config)
    protocol = dict(base, training_config=str(train_path.resolve()))
    _, batches, costs, _ = prod.setup(protocol, device)
    unit = costs.muon_update
    protocol["caps"] = dict(low=500*unit, middle=1000*unit, high=2000*unit)
    del protocol["fallback_caps"]
    freeze(root / "protocol.json", protocol)
    model = prod.Trial(config, batches, "fixed", 0, config["lr"]).model
    prod.manifest(protocol, config, costs, device, root / "manifest",
                  dict(parameters=sum(p.numel() for p in model.parameters()), seeds=base["seeds"]))
    return protocol


def launch(base, root, hours):
    started = time.monotonic()
    device = "cuda"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install a CUDA PyTorch build supporting your GPU.")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    freeze(root / "campaign.json", dict(protocol=base, device=device, seeds=base["seeds"], revision=revision))
    prod.verify_paths(device, root / "verify")
    small_campaign(base, device, root / "small")
    selection = root / "selected_size.json"
    if not selection.exists():
        for width in (1024, 768):
            folder = root / f"width{width}"
            try:
                protocol = large_protocol(base, width, device, folder)
                plan = prod.preflight(protocol, device, folder / "pilot", check_mechanism=True)
            except torch.cuda.OutOfMemoryError as error:
                prod.write_json(folder / "pilot_oom.json", dict(width=width, reason=str(error)))
                if width == 768:
                    raise
                print("Width 1024 exceeded CUDA memory. Piloting width 768.", flush=True)
                continue
            projected = plan["projected_core_seconds_3_seeds_with_headroom"]
            remaining = hours*3600 - (time.monotonic() - started)
            if projected <= remaining or width == 768:
                freeze(selection, dict(width=width, projected_seconds=projected,
                                       available_seconds_at_selection=remaining, fits_estimate=projected <= remaining))
                break
            print("Width 1024 exceeds the remaining time estimate. Piloting width 768.", flush=True)
    selected = read(selection)
    print(f"Frozen size and time estimate: {selected}", flush=True)
    folder = root / f"width{selected['width']}"
    prod.run_core(read(folder / "protocol.json"), device, base["seeds"], folder / "core")
    audit_core(base, folder / "core")


def audit_core(protocol, root):
    rows = []
    for seed in protocol["seeds"]:
        for arm in protocol["single_arms"] + protocol["search_arms"]:
            for cap in ("low", "middle", "high"):
                folder = arm if arm in protocol["single_arms"] else f"{arm}_{cap}"
                result = read(root / f"seed{seed}" / folder / "result.json")
                point = next((p for p in result["points"] if p["cap"] == cap), None)
                if point is None and not result.get("failed"):
                    raise ValueError(f"Missing endpoint for {seed}, {arm}, {cap}")
                rows.append(dict(seed=seed, arm=arm, cap=cap, eligible=bool(point and point["eligible"]),
                                 failure=result.get("failed") or (point and point["failed"]),
                                 flops=point and point["flops"], steps=point and point["selected_trajectory_steps"],
                                 reporting=point and point["reporting"]))
    prod.write_json(root / "endpoints.json", rows)
    print(f"Accounted for {len(rows)} endpoints; {sum(row['eligible'] for row in rows)} eligible.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "runs/final_5090")
    parser.add_argument("--hours", type=float, default=8, help="Available hours for size selection, not a kill timer.")
    args = parser.parse_args()
    if not 0 < args.hours < float("inf"):
        parser.error("--hours must be a positive finite number")
    launch(read(ROOT / "configs/production.json"), args.root.resolve(), args.hours)


if __name__ == "__main__":
    main()
