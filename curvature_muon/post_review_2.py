"""Run the two fixed-rate controls and curvature-capped decay on the RTX 5090."""
import csv
import json
from statistics import mean

from . import production as prod
from .budget import Trial, schedule_multiplier

SEEDS = range(3, 8)
OUTPUT = prod.ROOT / "runs/post_review_2"
ARCHIVE = prod.ROOT / "results/production"


class CappedDecay(Trial):
    """Use the primary independent probe to limit a fixed-peak schedule."""

    def __init__(self, config, batches, seed, horizon):
        super().__init__(config, batches, "independent", seed, config["lr"])
        self.horizon = horizon
        self.ceiling = self.initial_lr

    def set_muon_lr(self, rate):
        # The independent rule calls this on probe steps, after clipping.
        # Its invalid-probe fallback is the peak, which removes the cap.
        self.ceiling = rate
        super().set_muon_lr(min(self.scheduled_lr, self.ceiling))

    def train_step(self):
        self.scheduled_lr = self.initial_lr * schedule_multiplier(self.step, self.horizon)
        super().set_muon_lr(min(self.scheduled_lr, self.ceiling))
        record = super().train_step()
        return dict(record, scheduled_lr=self.scheduled_lr, ceiling=self.ceiling)


def archived_controls(caps, costs, config):
    """Check the paired reference rows and obtain the probe-funded horizons."""
    losses = {}
    horizons = {}
    with (ARCHIVE / "comparison.csv").open() as stream:
        for row in csv.DictReader(stream):
            arm, seed, label = row["arm"], int(row["seed"]), row["cap"]
            if arm not in ("fixed_muon", "independent_muon") or seed not in SEEDS:
                continue
            budget = caps[label]
            steps = int(row["selected_trajectory_steps"])
            if int(row["cap_flops"]) != budget or row["eligible"] != "True":
                raise ValueError(f"Invalid reference for {arm} seed {seed} at {label}")
            if arm == "independent_muon":
                probes = len(range(config["probe_start"], steps, config["probe_every"]))
                spent = steps * costs.muon_update + 2 * probes * costs.probe_pass
                if spent != int(row["flops"]) or steps != horizons.setdefault(label, steps):
                    raise ValueError(f"Inconsistent probe horizon at {label}")
            elif steps * costs.muon_update != budget:
                raise ValueError(f"Fixed Muon cost mismatch at {label}")
            losses[arm, label, seed] = float(row["reporting_loss"])

    labels = {cap: label for label, cap in caps.items()}
    with (ARCHIVE / "scheduled.csv").open() as stream:
        for row in csv.DictReader(stream):
            seed = int(row["seed"])
            if row["arm"] == "scheduled_fixed_muon" and seed in SEEDS:
                label = labels[int(row["flops"])]
                if float(row["initial_lr"]) != config["lr"]:
                    raise ValueError("Schedule peak differs from the production default")
                losses["decay", label, seed] = float(row["reporting_loss"])
    if len(losses) != 3 * len(SEEDS) * len(caps):
        raise ValueError("Incomplete 5090 control records")
    return losses, horizons


def run_capped(config, batches, costs, label, budget, seed, horizon, folder):
    out = prod.prepare_folder(folder)
    if out is None:
        return json.loads((folder / "result.json").read_text())
    clock, ledger = prod.start_campaign(batches.device)
    trial = CappedDecay(config, batches, seed, horizon)
    spent = 0
    for _ in range(horizon):
        if spent + prod.step_cost(trial, costs) > budget:
            raise RuntimeError(f"Probe cost exceeds {label} cap at update {trial.step}")
        charge = prod.train_one(trial, costs, clock, out / "events.jsonl", {"flops_before": spent})
        if charge is None:
            break
        spent += charge
    chars = trial.step * config["batch_size"] * config["block_size"]
    point = prod.cap_point(trial, label, budget, spent, out, batches, clock, ledger, costs, chars)
    result = dict(arm="capped_decay", seed=seed, horizon=horizon, points=[point],
                  trial=prod.trial_summary(trial))
    return prod.finish(result, out, clock, ledger, batches.device)


def summarize(losses, caps):
    arms = ["fixed_muon", "fixed_0.01", "fixed_0.005", "independent_muon", "decay", "capped_decay"]
    with (OUTPUT / "comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["arm", "cap", "cap_flops", "seed", "reporting_loss"])
        for arm in arms:
            for label, budget in caps.items():
                for seed in SEEDS:
                    writer.writerow([arm, label, budget, seed, losses[arm, label, seed]])

    lines = ["| Method | Low | Middle | High |", "|---|---:|---:|---:|"]
    for arm in arms:
        cells = []
        for label in caps:
            values = [losses[arm, label, seed] for seed in SEEDS]
            cells.append("failed" if None in values else f"{mean(values):.4f}")
        lines.append("| " + " | ".join([arm, *cells]) + " |")
    table = "\n".join(lines)
    (OUTPUT / "summary.md").write_text(table + "\n")
    print(table)
    if None in losses.values():
        raise RuntimeError("Some runs failed. Inspect result.json before reporting.")


def main():
    if not prod.torch.cuda.is_available():
        raise RuntimeError("Run this queue on the CUDA host.")
    protocol = json.loads((prod.ROOT / "configs/production.json").read_text())
    config, batches, costs, cap_list = prod.setup(protocol, "cuda")
    caps = dict(cap_list)
    losses, horizons = archived_controls(caps, costs, config)
    manifest = OUTPUT / "manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["training_config"] != config or saved["protocol"] != protocol:
            raise ValueError("Configuration changed. Use a fresh output folder.")
    else:
        prod.manifest(protocol, config, costs, "cuda", OUTPUT,
                      dict(seeds=list(SEEDS), horizons=horizons, fixed_rates=[0.01, 0.005]))

    for rate in (0.01, 0.005):
        arm = f"fixed_{rate}"
        for seed in SEEDS:
            folder = OUTPUT / f"seed{seed}" / arm
            result = prod.run_trajectory("fixed_muon", config, batches, costs, cap_list,
                                         seed, folder, "cuda", lr=rate)
            if result is None:
                result = json.loads((folder / "result.json").read_text())
            for point in result["points"]:
                losses[arm, point["cap"], seed] = point["reporting"]["loss"] if point["eligible"] else None

    for label, budget in caps.items():
        for seed in SEEDS:
            print(f"Capped decay {label}, seed {seed}", flush=True)
            folder = OUTPUT / f"seed{seed}" / f"capped_decay_{label}"
            result = run_capped(config, batches, costs, label, budget, seed, horizons[label], folder)
            point = result["points"][0]
            losses["capped_decay", label, seed] = point["reporting"]["loss"] if point["eligible"] else None
    summarize(losses, caps)


if __name__ == "__main__":
    main()
