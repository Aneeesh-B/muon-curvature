# Post-review 2 experiments · RTX 5090

Run **25 new trajectories** on 9.72M nanoGPT and Tiny Shakespeare. The first ten test whether a smaller constant rate explains the early gain. The remaining fifteen test whether independent curvature probes improve a conventional schedule by limiting large steps. We reuse three existing RTX 5090 controls on the same five seeds.

## Launch

Use a fresh checkout of `main` on one RTX 5090 with CUDA-enabled PyTorch. From the repository root in the activated environment, run these commands in order.

```sh
python -m pip install -e .
python -m curvature_muon.data
python -m curvature_muon.post_review_2
```

Use a single process and keep `runs/post_review_2/` on persistent storage. Allow about 3 GB free for weights and logs. After an interruption, repeat the last command in the same checkout. It skips completed trajectories and restarts an interrupted one in a fresh folder, preserving its partial logs.

## Runs

Use seeds **3, 4, 5, 6, 7**, with matching initial weights and ordinary training batches. Each column below gives the number of training updates at the indicated estimated matmul FLOP cap.

| New policy | 112.54T | 225.08T | 450.16T | Trajectories |
|---|---:|---:|---:|---:|
| Fixed Muon 0.01 | 500 | 1,000 | 2,000 | 5 |
| Fixed Muon 0.005 | 500 | 1,000 | 2,000 | 5 |
| Curvature-capped decay | 491 | 980 | 1,958 | 15 |

**A. Smaller constant rates.** Each fixed-rate trajectory supplies all three endpoints. Compare each rate separately with fixed 0.02 and the primary independent probe. The low cap is the main comparison. Report both rates even if one performs poorly.

**B. Curvature-capped decay.** Train from initialization for each seed and cap because decay depends on the horizon. Use the production schedule with a 40-update warmup to 0.02, then linear decay starting at about 35% of the horizon and ending at 5% of peak. The archived independent probe's update counts leave room for both extra gradient passes per probe. The launcher checks the charge before each update.

At zero-based updates 100, 150, 200, … measure on the separate training stream. Apply the smaller of the current scheduled rate and the latest valid clipped proposal, starting on that update. Recompute the scheduled rate every update while holding the ceiling between probes. Before the first probe and after any invalid probe, use the schedule alone until the next valid probe. The peak stays fixed throughout. This differs from the earlier next-batch experiment in Table 10, which allowed probes to set the peak.

## Comparison and handoff

The [launcher](curvature_muon/post_review_2.py) reads the [production protocol](configs/production.json) and [model settings](configs/wide.json). Use FP32 with TF32 disabled, batch size 16, context 128, zero dropout and weight decay, and companion AdamW at 0.001. Evaluate on reporting validation in nats per character. Keep the test split sealed.

The launcher reads these previously completed 5090 controls. The numbers below are reference means for checking the output.

| Archived control | Low | Middle | High |
|---|---:|---:|---:|
| [Fixed Muon 0.02](results/production/comparison.csv) | 1.6974 | 1.6035 | 1.5527 |
| [Independent probe](results/production/comparison.csv) | 1.6348 | 1.5905 | 1.5520 |
| [Warmup and decay, peak 0.02](results/production/scheduled.csv) | 1.5875 | 1.4853 | 1.4468 |

Return the following from `runs/post_review_2/` to the paper team.

- `summary.md` with six methods across three caps and `comparison.csv` with 90 seed-level rows, including the archived controls.
- `manifest.json` and the per-run `result.json` and `events.jsonl` files for all 25 runs. Keep the weights locally.
- Flag any failed run. The summary marks affected cells as failed.

For uncertainty, subtract losses within each seed and cap before averaging. Compare the primary independent probe against each smaller constant rate, and capped decay against plain decay. Report paired 95% t intervals across the five differences. Keep the nine-seed RTX 4070 results in the original main comparison.
