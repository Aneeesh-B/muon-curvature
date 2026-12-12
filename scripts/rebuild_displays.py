"""Rebuild the paper figures and tables from the released runs."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, FixedLocator, FixedFormatter

from appendix_tables import build as build_appendix
from followup_tables import build as build_followups

PROJECT = Path(__file__).resolve().parents[1]
SEEDS = range(6, 15)
STEPS = [100, 500, 1000]
ARMS = {
    "default_muon": ("Fixed Muon", "#494949", "s"),
    "same_batch_muon": ("Same-batch probe", "#bd4b28", "^"),
    "independent_batch_muon": ("Independent probe", "#087e78", "o"),
    "muon_search": ("Searched Muon", "#315a9b", "D"),
    "adamw_search": ("Searched AdamW", "#8b5896", "v"),
    "adago_search": ("Searched AdaGO", "#977019", "P"),
}
POLICIES = ["fixed", "same_batch", "independent_batch"]


def read_json(path):
    return json.loads(path.read_text())


def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save_plot(fig, name, *, pad_inches=0.11):
    fig.savefig(PROJECT / "figures" / name, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)


def log_budget_axis(ax, caps):
    ticks = np.array(caps) / 1e12
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, [f"{x:.2f}" for x in ticks])
    ax.set_xlim(ticks[0] / 1.17, ticks[-1] * 1.17)
    ax.xaxis.set_minor_locator(NullLocator())


def comparison_plot(campaign, records):
    cells = {(r["arm"], int(r["cap_flops"]), int(r["seed"])): r for r in records}
    caps = sorted({int(r["cap_flops"]) for r in records})
    assert len(records) == len(cells) == len(ARMS) * 3 * len(SEEDS)
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.15, 2.85),
                                      gridspec_kw={"width_ratios": [1.35, 1]})
    fig.subplots_adjust(left=.10, right=.96, top=.74, bottom=.19, wspace=.40)
    left.set_title("(a)  Six-method comparison", loc="left")
    right.set_title("(b)  Probe minus fixed", loc="left")
    handles = []
    for arm, (name, color, marker) in ARMS.items():
        searched = arm.endswith("_search")
        means = []
        for cap in caps:
            rows = [cells[arm, cap, s] for s in SEEDS]
            x = [int(r["charged_flops"]) / 1e12 for r in rows]
            y = [float(r["reporting_loss"]) for r in rows]
            left.scatter(x, y, color=color, alpha=.28, marker=marker, s=10, linewidths=0)
            means.append((mean(x), mean(y)))
        if not searched:
            checks = [read_json(campaign / cells[arm, caps[0], s]["block"] /
                                f"seed-{s}" / arm / "result.json")["common_update"] for s in SEEDS]
            assert all(c["step"] == 500 for c in checks)
            extra = (mean(c["charged_flops"] for c in checks) / 1e12,
                     mean(c["reporting"]["loss"] for c in checks))
            path = sorted(set(means + [extra]))
            left.plot(*zip(*path), color=color, lw=1.2)
            left.plot(*extra, marker=".", color=color, ms=3)
        left.scatter(*zip(*means), s=22, marker=marker, facecolors=color,
                     edgecolors="white", linewidths=.35, zorder=4)
        handles.append(Line2D([], [], color=color, marker=marker, markersize=4,
                              lw=0 if searched else 1.2, label=name))
    intervals = []
    for cap in caps:
        diffs = [float(cells["independent_batch_muon", cap, s]["reporting_loss"]) -
                 float(cells["default_muon", cap, s]["reporting_loss"]) for s in SEEDS]
        x = cap / 1e12
        right.scatter(x * 2 ** np.linspace(-.06, .06, len(diffs)), diffs,
                      color="#73a9a5", alpha=.75, s=11, linewidths=0)
        # Two-sided t interval for the pre-specified nine paired seeds (8 df).
        center = mean(diffs)
        half = 2.306004135 * stdev(diffs) / len(diffs)**.5
        right.errorbar(x, center, yerr=half, fmt="D", color="#144e4b",
                       ms=4, capsize=4, lw=1.5, zorder=4)
        intervals.append((center-half, center+half))
    right.axhline(0, color="#5c6469", lw=.8, ls="--")
    left.set_ylabel("Validation loss (nats/char)")
    right.set_ylabel("Loss difference (nats/char)")
    for ax in (left, right):
        log_budget_axis(ax, caps)
    fig.supxlabel("Cumulative matmul FLOPs (trillions, log scale)", y=.015, fontsize=9)
    fig.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(.5,1.045),
               handlelength=1.6, columnspacing=1.5, frameon=False)
    save_plot(fig, "review-compute.pdf")
    return intervals


def selected_steps(campaign, row):
    """Follow the winning trial from initialization, including its search prefix."""
    arm = row["arm"]
    folder = campaign / row["block"] / f"seed-{row['seed']}"
    trial = 0
    if arm.endswith("_search"):
        folder /= f"{arm}-{row['cap_flops']}"
        result = read_json(folder / "result.json")
        trial = result["measurements"][0]["selection"]["trial_id"]
    else:
        folder /= arm
    attempt = Path(row["checkpoint"]).parent
    with (folder / attempt / "events.jsonl").open() as f:
        events = map(json.loads, f)
        steps = [e for e in events if e["event"] == "step" and e["trial_id"] == trial]
    assert [e["step"] for e in steps] == list(range(int(row["selected_steps"])))
    return steps


def training_plot(campaign, records):
    cap = max(int(r["cap_flops"]) for r in records)
    runs = {(r["arm"], int(r["seed"])): r for r in records if int(r["cap_flops"]) == cap}
    # Panel (a) stops at the last complete window shared by the three Muon runs.
    shared = min(int(row["selected_steps"]) for (arm, _), row in runs.items()
                 if not arm.endswith("_search"))
    horizon = shared // 50 * 50
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(6.1, 3.35))
    fig.subplots_adjust(left=.12, right=.98, top=.86, bottom=.24, hspace=.48)
    legend = []
    for arm, (name, color, _) in ARMS.items():
        traces = [selected_steps(campaign, runs[arm, seed]) for seed in SEEDS]
        losses = np.array([[e["train_loss"] for e in trace] for trace in traces])
        # Center each window on its observed updates, including the last partial window.
        n = losses.shape[1]
        starts = np.arange(0, n, 50)
        ends = np.minimum(starts + 50, n)
        means = [losses[:, i:j].mean() for i, j in zip(starts, ends)]
        bottom.plot((starts + ends - 1) / 2, means, color=color, lw=1.25, label=name)

        if arm.endswith("_search"):
            continue
        traces = [trace[:horizon] for trace in traces]
        rates = np.array([[e["lr"] for e in trace] for trace in traces])
        style = "--" if arm == "default_muon" else "-"
        if arm != "default_muon":
            for trace, rate in zip(traces, rates):
                top.step(range(horizon), rate, where="post", color=color, lw=.5, alpha=.23)
                for decision, marker in [("fallback", "o"), ("clamped", "x")]:
                    at = [e["step"] for e in trace if e.get("decision") == decision]
                    if at:
                        top.plot(at, rate[at], marker=marker, ls="", color=color, mfc="none",
                                 ms=3 if marker == "o" else 5, mew=.6, alpha=.8, zorder=4)
        line, = top.step(range(horizon), np.median(rates, axis=0), where="post", lw=1.2,
                         linestyle=style, color=color, label=name)
        legend.append(line)
    legend.extend([Line2D([], [], color=".25", marker="o", mfc="none", ls="", ms=4, label="Fallback"),
                   Line2D([], [], color=".25", marker="x", ls="", ms=5, label="Clipped")])
    fig.legend(handles=legend, ncol=5, loc="upper center", bbox_to_anchor=(.53, 1.015),
               frameon=False, columnspacing=.9, handlelength=1.45, handletextpad=.5)
    top.set_title("(a)  Applied matrix learning rate", loc="left")
    bottom.set_title("(b)  Mean training loss at the largest compute cap", loc="left")
    top.set_yscale("log")
    top.set_yticks([.001, .005, .02, .2], [".001", ".005", ".02", ".2"])
    top.yaxis.set_minor_locator(NullLocator())
    top.set_ylabel("Matrix LR (log)")
    bottom.set_ylabel("Loss (nats/char)")
    bottom.set_xlabel("Selected-model update")
    bottom.set_xlim(0, 2500)
    bottom.set_xticks(range(0, 2501, 500))
    bottom.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.40), frameon=False,
                  columnspacing=1.3, handlelength=1.6)
    save_plot(fig, "review-training.pdf")


def outcomes(scan):
    deltas = {row["lr"]: row["delta"] for row in scan["candidates"]}
    return {k: deltas[scan["rates"][k]] for k in POLICIES}


def active(scan, policy):
    return scan["decisions"][policy] != "fallback"


def scan_plot(scans):
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.10, 2.95),
                                      gridspec_kw={"width_ratios": [1, 1.25]})
    fig.subplots_adjust(left=.095, right=.98, top=.82, bottom=.35, wspace=.48)
    left.set_title("(a)  Paired estimate ratios", loc="left")
    right.set_title("(b)  Fresh-batch loss change", loc="left")
    left.set_yscale("log")
    right.set_yscale("symlog", linthresh=.001)
    ticks = [-.01,-.001,0,.001,.01,.1]
    right.yaxis.set_major_locator(FixedLocator(ticks))
    right.yaxis.set_major_formatter(FixedFormatter(["−.01","−.001","0",".001",".01",".1"]))
    right.axhline(0, color=".5", lw=.7)
    left.axhline(1, color=".5", lw=.7, ls="--")
    counts = []
    colors = ["#494949", "#bd4b28", "#087e78"]
    for i, step in enumerate(STEPS):
        group = sorted([s for s in scans if s["step"] == step], key=lambda s:s["seed"])
        assert [s["seed"] for s in group] == list(SEEDS)
        good = [s for s in group if all(active(s,k) for k in POLICIES[1:])]
        counts.append(", ".join(str(n) for n in (
            sum(active(s,"same_batch") for s in group),
            sum(active(s,"independent_batch") for s in group), len(good))))
        for key, offset, col, mark in [("s",-.15,"#4167a0","o"),("q",.15,"#944b81","^")]:
            vals = [s["measurements"]["same_batch"][key] /
                    s["measurements"]["independent_batch"][key] for s in good]
            if not good and key == "s":
                left.text(i, 3.0, "No valid\npairs", ha="center", color=".32", fontsize=8)
            if vals:
                left.scatter(i+offset+np.linspace(-.06,.06,len(vals)),vals,
                             s=13, marker=mark, c=col, alpha=.46, linewidths=0)
                left.plot(i+offset,median(vals),marker="_",ms=9,mew=2,color=col)
        for j, policy in enumerate(POLICIES):
            for rank, s in enumerate(group):
                fallback = policy != "fixed" and not active(s,policy)
                x = i + (j-1)*.235 + (rank-4)*.017
                right.scatter(x,outcomes(s)[policy],marker="x" if fallback else "o",
                              color=colors[j],s=17 if fallback else 11,
                              linewidths=.9 if fallback else 0,alpha=.85)
            right.plot(i+(j-1)*.235,mean(outcomes(s)[policy] for s in group),
                       marker="_",ms=8,mew=1.6,color=colors[j])
    for ax in (left,right):
        ax.set_xlim(-.49,2.49)
    left.set_xticks(range(3), [f"{s:,}\n{c}" for s,c in zip(STEPS,counts)])
    right.set_xticks(range(3), [f"{s:,}" for s in STEPS])
    left.set_xlabel("Update and valid counts", labelpad=8)
    right.set_xlabel("Fixed-Muon checkpoint update")
    left.set_ylabel("Same / independent (log)")
    right.set_ylabel("Δ loss (nats/char, symlog)")
    left.legend(handles=[Line2D([],[],marker=m,color=c,ls="",label=l,ms=4)
                         for m,c,l in [("o","#4167a0","Slope"),("^","#944b81","Curvature")]],
                loc="lower left",bbox_to_anchor=(-.04,1.15),ncol=2,frameon=False)
    right.legend(handles=[Line2D([],[],marker="o",color=c,ls="",label=l,ms=4)
                          for c,l in zip(colors,["Fixed","Same","Independent"])],
                 loc="lower left",bbox_to_anchor=(-.07,1.15),ncol=3,
                 handletextpad=.25,columnspacing=.6,frameon=False)
    save_plot(fig, "review-scans.pdf", pad_inches=0.16)


def tabular(name, spec, header, rows):
    body = [r"\begin{tabular}{@{}"+spec+r"@{}}",r"\toprule",header+r" \\",r"\midrule"]
    body += [" & ".join(row)+r" \\" for row in rows]
    body += [r"\bottomrule",r"\end{tabular}"]
    (PROJECT/"inserts"/name).write_text("\n".join(body)+"\n")


def make_tables(repo, campaign, records, scans):
    audit = csv_rows(repo/"results/audit_verified/scans.csv")
    rows = []
    for label, rate in [("Fixed ($0.02$)",.02),("Curvature ($0.10175$)",.10175)]:
        row, = [r for r in audit if int(r["step"])==150 and abs(float(r["lr"])-rate)<.000005]
        rows.append([label]+[f"${float(row[k]):+.5f}$" for k in ("joint_probe_delta","joint_fresh_delta")])
    tabular("audit-data.tex","lrr","Candidate rate & Measurement batch & Fresh batches",rows)
    rows = []
    for cap in sorted({int(r["cap_flops"]) for r in records}):
        counts = []
        for arm in ["muon_search","independent_batch_muon","default_muon"]:
            cells = [r for r in records if int(r["cap_flops"])==cap and r["arm"]==arm]
            if arm=="muon_search":
                trials = [read_json(campaign/r["block"]/f"seed-{r['seed']}"/f"{arm}-{cap}"/
                                    "result.json")["measurements"][0]["candidates"] for r in cells]
                steps, = {c["steps"] for trial in trials for c in trial}
                counts.append(str(steps))
            n, = {int(r["selected_steps"]) for r in cells}
            counts.append(f"{n:,}")
        rows.append([f"{cap/1e12:.2f}"]+counts)
    tabular("budget-data.tex","rrrrr",r"Cap ($10^{12}$ FLOPs) & Per trial & Search winner & Indep. probe & Fixed",rows)
    rows = []
    for k,label in zip(POLICIES,["Fixed $0.02$","Same batch","Independent"]):
        vals = [outcomes(s)[k] for s in scans]
        def improved(v):
            return f"{sum(d<0 for d in v)}/{len(v)}"
        splits = ["---","---"] if k=="fixed" else [
            improved([v for v,s in zip(vals,scans) if active(s,k)==flag]) for flag in [True,False]]
        d = [v-outcomes(s)["fixed"] for v,s in zip(vals,scans)]
        direct = "---" if k=="fixed" else f"{sum(x<0 for x in d)}/{d.count(0)}/{sum(x>0 for x in d)}"
        rows.append([label,*splits,improved(vals),f"${mean(vals):+.4f}$",direct])
    tabular("scan-data.tex","lrrrrr",r"Rule & Active & Fallback & All & Mean $\Delta$ & vs.\ fixed (L/T/H)",rows)
    # The release provides aggregate HVP errors in REPORT.md.
    report = (repo/"results/production/REPORT.md").read_text().split("## Curvature fidelity")[1].split("\n## ")[0]
    fidelity = {}
    for line in report.splitlines():
        cells = [x.strip() for x in line.strip("|").split("|")]
        if len(cells)==11 and cells[0].isdigit():
            fidelity[int(cells[0]),cells[1]] = [f"{float(cells[5])*100:.3g}"+r"\%",cells[7]]
    rows = [[f"{s:,}",*fidelity[s,"same-batch"],*fidelity[s,"independent"]] for s in STEPS]
    tabular("hvp-data.tex","rrrrr",r"Update & Same error & Sign agrees & Independent error & Sign agrees",rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, nargs="?", default=PROJECT, help="Checkout containing the released results/")
    repo = parser.parse_args().repo.resolve()
    (PROJECT / "figures").mkdir(exist_ok=True)
    (PROJECT / "inserts").mkdir(exist_ok=True)
    campaign = repo/"results/rtx-4070-2026-11-24"
    records = csv_rows(campaign/"comparison.csv")
    scans = [read_json(f) for f in sorted(campaign.glob("*/frozen-direction/seed-*-step-*.json"))]
    assert len(scans)==27
    plt.rcParams.update({"font.size":8.5,"axes.titlesize":9,"axes.titleweight":"bold",
                         "axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True,
                         "axes.grid":True,"axes.grid.axis":"y","grid.color":"#d9dddf",
                         "grid.linewidth":.5,"legend.fontsize":8,"pdf.fonttype":42})
    intervals = comparison_plot(campaign,records)
    print("Paired 95% intervals:", [(round(lo,4),round(hi,4)) for lo,hi in intervals])
    training_plot(campaign,records)
    scan_plot(scans)
    make_tables(repo,campaign,records,scans)
    build_appendix(repo, records, scans, csv_rows, tabular)
    build_followups(repo, tabular)


if __name__=="__main__":
    main()
