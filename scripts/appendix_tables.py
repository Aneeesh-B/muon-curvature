"""Rebuild appendix cells from the released 4070 and 5090 endpoint and scan records."""
from statistics import mean, stdev
from math import sqrt


def build(repo, primary, scans, read_csv, write_table):
    prod = repo / "results/production"
    later = read_csv(prod / "comparison.csv")
    methods = [
        ("default_muon","fixed_muon","Fixed Muon"),
        ("same_batch_muon","same_batch_muon","Same-batch probe"),
        ("independent_batch_muon","independent_muon","Independent probe"),
        ("muon_search","muon_search","Searched Muon"),
        ("adamw_search","adamw_search","Searched AdamW"),
        ("adago_search","adago_search","Searched AdaGO"),
    ]
    caps = ["low","middle","high"]
    cap_values = sorted(set(int(r["cap_flops"]) for r in primary))
    def lookup(records, arm, capkey, capval, metric, seeds):
        cells = [(int(r["seed"]),float(r[metric])) for r in records if r["arm"]==arm and str(r[capkey])==str(capval)]
        data = dict(cells)
        if len(data)!=len(cells) or sorted(data)!=list(seeds):
            raise ValueError(f"Incomplete or duplicate rows for {arm}, {capval}, {metric}")
        return [data[s] for s in seeds]
    def a(arm,c):
        return lookup(primary,arm,"cap_flops",cap_values[c],"reporting_loss",range(6,15))
    def b(arm,c,metric="reporting_loss"):
        return lookup(later,arm,"cap",caps[c],metric,range(3,8))
    def mean_cells(groups):
        return [f"{mean(g):.4f}" for g in groups]
    def sd_cells(groups):
        return [f"$ {mean(g):.4f} \\pm {stdev(g):.4f} $" for g in groups]
    head = "Method & 112.54T & 225.08T & 450.16T"
    write_table("validation-data.tex", "lrrr", head, [
        [label] + mean_cells([a(arm, c) for c in range(3)])
        for arm, _, label in methods
    ])
    write_table("test-data.tex","lrrr",head,[[label]+sd_cells([b(barm,c,"test_loss") for c in range(3)]) for _,barm,label in methods])
    diffs = [[x-y for x,y in zip(a("independent_batch_muon",c),a("default_muon",c))] for c in range(3)]
    paired = [[str(seed)]+[f"${d[i]:+.4f}$" for d in diffs] for i,seed in enumerate(range(6,15))]
    paired.append(["Mean"]+[f"${mean(d):+.4f}$" for d in diffs])
    def ci(d):
        h=2.306004135*stdev(d)/sqrt(len(d))
        return f"$[{mean(d)-h:+.4f}, {mean(d)+h:+.4f}]$"
    paired.append([r"95\% CI"]+[ci(d) for d in diffs])
    write_table("paired-data.tex","lrrr",head.replace("Method","4070 seed"),paired)
    rows=[]
    for arm,label in [("adamw_search","AdamW"),("adago_search","AdaGO")]:
        for suffix,grid in [("","Primary"),("_followup","Shifted")]:
            rows.append([label,grid]+mean_cells([b(arm+suffix,c) for c in range(3)]))
    write_table("grid-data.tex","llrrr","Method & Grid & 112.54T & 225.08T & 450.16T",rows)
    scheduled = read_csv(prod / "scheduled.csv")
    rows=[]
    for arm,label in [("scheduled_fixed_muon","Decay, peak 0.02"),("tuned","Decay, tuned peak"),
                      ("scheduled_same_batch_muon","Scheduled same-batch probe"),
                      ("scheduled_heldout_muon","Scheduled next-batch probe"),("scheduled_replay_muon","Frozen-curve replay")]:
        rows.append([label]+mean_cells([lookup(scheduled,arm,"horizon",h,"reporting_loss",range(3,8)) for h in (500,1000,2000)]))
    write_table("schedule-data.tex","lrrr","Method & 500 updates & 1,000 updates & 2,000 updates",rows)
    rows=[]
    for arm,label in [("fixed","Fixed 0.02"),("same_batch","Same-batch probe"),("independent_batch","Independent probe")]:
        regrets=[]
        for step in (100,500,1000):
            g=[s for s in scans if s["step"]==step]
            values=[next(row["grid_regret"] for row in s["candidates"] if row["lr"]==s["rates"][arm]) for s in g]
            regrets.append(mean(values))
        rows.append([label]+[f"{v:.5f}" for v in regrets+[mean(regrets)]])
    write_table("regret-data.tex","lrrrr","Applied rule & Update 100 & Update 500 & Update 1,000 & All 27",rows)
