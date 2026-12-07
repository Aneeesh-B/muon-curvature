# RTX 5090 evidence for the revised paper (2026-12-07)

These runs back the revised text of the paper: the twelve-seed replication, the second dataset, the 151M-parameter
model, and the appendix results on probe cadence and the rate ceiling. All runs use code at commit 87eab8f on one
RTX 5090. Losses are reporting-validation cross-entropy. Every comparison is paired by seed and given as mean
[95% t-interval] (seeds where the first method is lower / n).

`code/reproduce_red_text.py` recomputes every number below from `raw/`:

```sh
python results/rtx-5090-2026-12-07/code/reproduce_red_text.py
```

## Claims and their runs

| Claim in the paper | Result | Runs |
|---|---|---|
| Twelve 5090 seeds (3–14), 9.72M model: probe − fixed Muon at the low / middle / high cap | −0.061 [−0.087, −0.034] (11/12); −0.028 [−0.063, +0.007] (9/12); +0.057 [−0.032, +0.147] (6/12) | seeds 3–7: `results/production`; seeds 8–14: `raw/rebuttal_core_8_14` |
| Searched AdaGO beats the probe at the high cap | 11 of 12 seeds | same |
| Second dataset (byte-level ClimbMix, 9.72M model, seeds 3–7): probe has the lowest mean loss at the low and middle caps | probe 1.958 / 1.900, fixed Muon 1.988 / 1.917; low-cap probe − fixed −0.030 [−0.060, +0.000] (4/5) | `raw/rebuttal_climbmix` |
| ClimbMix high cap: searched AdaGO and AdamW lowest | 1.837 and 1.844, probe 1.893 | same |
| 151M model (12 layers, width 1024, seeds 3–7): fixed Muon − probe at the low / middle cap | +0.081 [+0.024, +0.138] (5/5); +0.150 [+0.106, +0.193] (5/5) | seeds 3–5: `raw/final_5090/width1024`; seeds 6–7: `raw/rebuttal_large_w1024_core` |
| 151M model: probe best of six at the low cap, searched AdamW best at the high cap | 5 of 5 seeds each | same |
| 151M model: large late proposals | from update 1,300 on, seeds 4, 5 and 6 selected 0.064, 0.2 and 0.068 | per-update rates in `events.jsonl.gz` of the same runs |
| Cadence (9.72M, seeds 3–7): every 100 − every 50 updates | −0.031, +0.000, −0.034 (no interval excludes 0) | `raw/final_5090/small` |
| Cadence: every 25 − every 50 updates | +0.008, +0.027, +0.209 (no interval excludes 0) | `raw/rebuttal_extras` (every 25), `raw/final_5090/small` (every 50) |
| Cadence: probes stopped after update 500, or proposals capped at 0.02 from update 500 | at most 0.025 from every 50 | `raw/final_5090/small` |
| Ceiling 0.05 or 0.1 instead of 0.2 (9.72M, seeds 3–7) | identical loss in all 15 seed-cap cells | `raw/rebuttal_extras` |

## Folder contents

| Path | Contents |
|---|---|
| `raw/` | Each run's `result.json`, manifests, protocol files and per-update logs (`events.jsonl.gz`, read with `zcat`) |
| `code/reproduce_red_text.py` | Recomputes the table above |
| `code/launch_runs.py` | Launches the runs not produced by `scripts/final_5090.sh` (seeds 8–14, ClimbMix, 151M seeds 6–7, ceiling and every-25 runs) |
| `code/make_climbmix_bytes.py` | Builds the ClimbMix byte-level splits from a local shard; `raw/data_climbmix_bytes/meta.json` records the source hash, vocabulary (191 symbols) and split sizes |

The cadence block and the 151M seeds 3–5 come from `scripts/final_5090.sh` (see `docs/final-5090-experiments.md`).
ClimbMix caps are 500, 1,000 and 2,000 fixed-Muon updates on its vocabulary. The 151M caps are 2.75e15, 5.50e15 and
1.10e16 FLOPs (500, 1,000 and 2,000 fixed-Muon updates). Model weights are not included.
