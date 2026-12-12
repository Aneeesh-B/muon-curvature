"""Build the cadence and scale tables from the December 5090 release."""
import json
from math import sqrt
from statistics import mean, stdev

CAPS = ("low", "middle", "high")
ARMS = {
    "fixed_muon": "Fixed Muon",
    "same_batch_muon": "Same-batch probe",
    "independent_muon": "Independent probe",
    "muon_search": "Searched Muon",
    "adamw_search": "Searched AdamW",
    "adago_search": "Searched AdaGO",
}


def losses(root, seed, arm):
    base = root / f"seed{seed}"
    values = []
    for cap in CAPS:
        folder = f"{arm}_{cap}" if arm.endswith("_search") else arm
        result = json.loads((base / folder / "result.json").read_text())
        point, = (p for p in result["points"] if p["cap"] == cap)
        if not point["eligible"] or result["seed"] != seed or point["flops"] > point["cap_flops"]:
            raise ValueError(f"Ineligible endpoint in {base / folder} at {cap}")
        values.append(point["reporting"]["loss"])
    return values


def build(repo, write_table):
    raw = repo / "results/rtx-5090-2026-12-07/raw"
    small = raw / "final_5090/small"
    seeds = range(3, 8)
    rows = []
    for arm, label in ARMS.items():
        large = [losses(raw / ("final_5090/width1024/core" if s <= 5 else "rebuttal_large_w1024_core"),
                        s, arm) for s in seeds]
        rows.append([label] + [f"{mean(col):.3f}" for col in zip(*large)])
    header = r"Method & $2.75\times10^{15}$ & $5.50\times10^{15}$ & $1.10\times10^{16}$"
    write_table("scale-data.tex", "lrrr", header, rows)
    base = {s: losses(small, s, "every50") for s in seeds}
    rows = []
    for arm, label in (("independent_every25", "Every 25"), ("every100", "Every 100"),
                       ("early_stop", "Stop at 500"), ("late_cap", "Cap at 500")):
        root = raw / "rebuttal_extras" if arm == "independent_every25" else small
        paired = [[x - y for x, y in zip(losses(root, s, arm), base[s])] for s in seeds]
        cells = []
        for d in zip(*paired):
            m = mean(d)
            h = 2.776445105 * stdev(d) / sqrt(len(d))
            estimate = f"{m:+.3f}" if h else "0"
            interval = f"[{m-h:+.3f}, {m+h:+.3f}]" if h else "[0, 0]"
            cells.append(r"\shortstack[c]{$" + estimate + r"$\\$" + interval + "$}")
        rows.append([label] + cells)
    write_table("cadence-data.tex", "lccc", "Policy & Low & Middle & High", rows)
