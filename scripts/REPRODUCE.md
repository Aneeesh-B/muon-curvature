# Rebuild the paper figures and tables

From the repository root, with NumPy and Matplotlib installed, run

```sh
python scripts/rebuild_displays.py
```

This reads the saved runs in `results/` and writes Figures 1–3 to `figures/` and
Tables 1, 3–12 and 14 to `inserts/`. No GPU or checkpoints are needed.
Table 2 lists the settings in `configs/wide.json` and `configs/production.json`.
Table 13 reports the early CPU pilot. Its per-seed records aren't in this release.

To rerun the 150 training steps behind Table 1, install PyTorch and run

```sh
python -m curvature_muon.data
python scripts/replay_table1.py
```

The replay prints both rates and all four loss changes. It exits nonzero if any
absolute difference exceeds 0.0001. On PyTorch 2.5.1 (CPU), the probe rate was
0.10194 vs. 0.10175 in the release, and its fresh-batch loss change was +0.07603
vs. +0.07582. The other four values were within tolerance.
