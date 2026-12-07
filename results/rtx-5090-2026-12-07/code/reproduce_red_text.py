"""Recompute every number in the revised (red) text of the paper from the runs in ../raw.

Seeds 3-7 of the 9.72M Tiny Shakespeare comparison come from the published results/production/comparison.csv.
Loss = reporting-validation cross-entropy. Differences are paired by seed: mean [95% t-interval] (seeds lower / n).
Run from anywhere:  python results/rtx-5090-2026-12-07/code/reproduce_red_text.py
"""
import csv
import gzip
import json
import math
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "raw"
PROD = HERE.parents[1] / "production" / "comparison.csv"
CAPS = ["low", "middle", "high"]
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201}
SIX = ["independent_muon", "fixed_muon", "same_batch_muon", "muon_search", "adamw_search", "adago_search"]


def paired(a, b, seeds):
    d = [a[s] - b[s] for s in seeds if a.get(s) is not None and b.get(s) is not None]
    m = st.mean(d)
    h = T975[len(d) - 1] * st.stdev(d) / math.sqrt(len(d))
    return f"{m:+.3f} [{m - h:+.3f}, {m + h:+.3f}] ({sum(x < 0 for x in d)}/{len(d)} lower)"


def loss_of(point):
    if point is None or point.get("failed") or not point.get("eligible", True) or point.get("reporting") is None:
        return None
    return point["reporting"]["loss"]


def run_loss(folder, cap):
    """Loss at `cap` from a trajectory folder (all caps) or a per-cap search folder (<arm>_<cap>)."""
    for f in (folder, folder.with_name(f"{folder.name}_{cap}")):
        if (f / "result.json").exists():
            r = json.loads((f / "result.json").read_text())
            return loss_of(next((p for p in r["points"] if p["cap"] == cap), None))
    return None


def table(root, arms, seeds):
    return {a: {c: {s: run_loss(root / f"seed{s}" / a, c) for s in seeds} for c in CAPS} for a in arms}


def mean(v):
    return st.mean(x for x in v.values() if x is not None)


# 1. Twelve 5090 seeds (3-14), 9.72M model, Tiny Shakespeare -------------------------------------------------------
print("## 1. Twelve RTX 5090 seeds (3-14), 9.72M model")
seeds12 = list(range(3, 15))
main = {a: {c: {} for c in CAPS} for a in ("independent_muon", "fixed_muon", "adago_search")}
for r in csv.DictReader(open(PROD)):
    if r["arm"] in main and 3 <= int(r["seed"]) <= 7:
        main[r["arm"]][r["cap"]][int(r["seed"])] = float(r["reporting_loss"]) if r["eligible"] == "True" else None
new = table(RAW / "rebuttal_core_8_14", ["independent_muon", "fixed_muon", "adago_search"], range(8, 15))
for a in main:
    for c in CAPS:
        main[a][c].update({s: v for s, v in new[a][c].items() if v is not None})
for c in CAPS:
    print(f"  {c:6s} probe - fixed Muon: {paired(main['independent_muon'][c], main['fixed_muon'][c], seeds12)}")
hi = main["adago_search"]["high"]
print(f"  high   searched AdaGO below the probe on "
      f"{sum(hi[s] < main['independent_muon']['high'][s] for s in seeds12)} of 12 seeds")

# 2. Second dataset: byte-level ClimbMix, 9.72M model, seeds 3-7 ---------------------------------------------------
print("\n## 2. ClimbMix, 9.72M model, seeds 3-7")
meta = json.loads((RAW / "data_climbmix_bytes/meta.json").read_text())
print(f"  data: {meta}")
cm = table(RAW / "rebuttal_climbmix", SIX, range(3, 8))
for c in CAPS:
    means = {a: mean(cm[a][c]) for a in SIX}
    print(f"  {c:6s} " + ", ".join(f"{a} {m:.3f}" for a, m in sorted(means.items(), key=lambda kv: kv[1])))
print(f"  low    probe - fixed Muon: {paired(cm['independent_muon']['low'], cm['fixed_muon']['low'], range(3, 8))}")

# 3. Larger model: 151M parameters (12 layers, width 1024), Tiny Shakespeare, seeds 3-7 -----------------------------
print("\n## 3. 151M model, seeds 3-7")
protocol = json.loads((RAW / "final_5090/width1024/protocol.json").read_text())
print(f"  caps (FLOPs): {protocol['caps']}")
lg = {a: {c: {} for c in CAPS} for a in SIX}
for e in json.loads((RAW / "final_5090/width1024/core/endpoints.json").read_text()):
    lg[e["arm"]][e["cap"]][e["seed"]] = e["reporting"]["loss"] if e["eligible"] else None
extra = table(RAW / "rebuttal_large_w1024_core", SIX, (6, 7))
for a in SIX:
    for c in CAPS:
        lg[a][c].update(extra[a][c])
seeds5 = range(3, 8)
for c in ("low", "middle"):
    print(f"  {c:6s} fixed Muon - probe: {paired(lg['fixed_muon'][c], lg['independent_muon'][c], seeds5)}"
          .replace("lower", "seeds where the probe is lower"))
for c in ("low", "high"):
    best = {s: min(SIX, key=lambda a: lg[a][c][s] if lg[a][c][s] is not None else math.inf) for s in seeds5}
    print(f"  {c:6s} best of six per seed: {best}")
late = {}
for s in seeds5:
    base = RAW / ("final_5090/width1024/core" if s <= 5 else "rebuttal_large_w1024_core") / f"seed{s}/independent_muon"
    steps = [json.loads(line) for line in gzip.open(base / "events.jsonl.gz", "rt")]
    picked = [(e["step"], e["lr"]) for e in steps if e.get("event") == "step" and e["step"] >= 1300]
    late[s] = max(picked, key=lambda x: x[1])
print("  largest probe-selected rate from update 1300 on (step, rate): "
      + ", ".join(f"seed {s}: ({st_}, {lr:.3g})" for s, (st_, lr) in late.items()))

# 4. Appendix: probe cadence, 9.72M model, seeds 3-7 ---------------------------------------------------------------
print("\n## 4. Probe cadence, 9.72M model, seeds 3-7")
small = RAW / "final_5090/small"
cad = table(small, ["every50", "every100", "early_stop", "late_cap"], seeds5)
cad["every25"] = table(RAW / "rebuttal_extras", ["independent_every25"], seeds5)["independent_every25"]
for name in ("every100", "every25", "early_stop", "late_cap"):
    print(f"  {name:10s} - every50: " + " | ".join(paired(cad[name][c], cad["every50"][c], seeds5) for c in CAPS))

# 5. Appendix: clip ceiling, 9.72M model, seeds 3-7 ----------------------------------------------------------------
print("\n## 5. Ceiling 0.05 / 0.1 instead of 0.2, 9.72M model, seeds 3-7")
ex = table(RAW / "rebuttal_extras", ["independent", "independent_clip0.05", "independent_clip0.1"], seeds5)
for name in ("independent_clip0.05", "independent_clip0.1"):
    same = [ex[name][c][s] == ex["independent"][c][s] for c in CAPS for s in seeds5]
    print(f"  {name}: identical loss to ceiling 0.2 in {sum(same)} of {len(same)} seed-cap cells")
