"""Replay the two CPU audit rows and check the four reported loss changes."""
import argparse
import csv
import json
from math import isclose
from pathlib import Path
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("repo", type=Path, nargs="?", default=Path(__file__).resolve().parents[1],
                    help="Checkout with the Tiny Shakespeare data prepared")
repo = parser.parse_args().repo.resolve()
sys.path.insert(0, str(repo))
import torch
from curvature_muon.audit import inspect
from curvature_muon.budget import BudgetBatches, Trial

config = json.loads((repo / "configs/tiny.json").read_text())
torch.set_num_threads(config["threads"])
torch.use_deterministic_algorithms(True)
batches = BudgetBatches(config["batch_size"], config["block_size"], "cpu")
trial = Trial(config, batches, "periodic", 0, config["lr"])
for _ in range(150):
    trial.train_step()
audit = inspect(trial, 8)
with (repo / "results/audit_verified/scans.csv").open() as f:
    reference = [r for r in csv.DictReader(f) if int(r["step"]) == 150]
tolerance = 1e-4
mismatches = []
print(f"{'method':5} {'quantity':18} {'replay':>12} {'saved':>12} {'abs diff':>10}")
for label, applied, target in (("fixed", 0.02, 0.02), ("probe", audit["accepted_lr"], 0.10175)):
    actual, = [r for r in audit["scans"] if r["lr"] == applied]
    saved, = [r for r in reference if abs(float(r["lr"]) - target) < 0.000005]
    for key in ("lr", "joint_probe_delta", "joint_fresh_delta"):
        x, y = actual[key], float(saved[key])
        print(f"{label:5} {key:18} {x:12.7f} {y:12.7f} {abs(x-y):10.3g}")
        if not isclose(x, y, rel_tol=0, abs_tol=tolerance):
            mismatches.append(f"{label} {key}")

if mismatches:
    raise SystemExit(f"Outside absolute tolerance {tolerance}: " + ", ".join(mismatches))
