# Final RTX 5090 experiments

Use the NanoGPT production runner from GitHub revision `cb5d389` or a documented descendant. The two questions are whether the submitted six-method comparison reproduces at a larger model size and how often the original independent-batch rule needs to probe on the 9.72M model.

## Larger-model comparison

1. Start from `configs/wide.json`. Pilot 12 layers, width 1,024 and 16 heads through the first independent probe at update 100. Also exercise a five-candidate search, including winner continuation, to measure peak memory. Time ordinary updates, search and probes. Keep context 128, batch size 16, precision, optimizer settings, dataset and splits from the original comparison.
2. Budget for all six methods, three caps and paired seeds 3, 4 and 5. Each seed needs three uninterrupted trajectories plus nine separate search campaigns. If runtime or memory is insufficient, pilot width 768 with 12 heads and 12 layers, then choose the size before looking at reporting losses. Record the actual parameter count and timing basis.
3. Save the selected training config as `configs/final_large.json`. Copy `configs/production.json` to `configs/final_large_protocol.json`, point `training_config` at the new config, and set the three integer `caps` to 500, 1,000 and 2,000 times the new architecture's `costs.muon_update` from `curvature_muon.production.setup`. Keep the original six arms, primary grids, 8% candidate slots, mechanism anchors and validation partitions. Save the resolved configs with the results.

| Production arm | Policy |
|---|---|
| `fixed_muon` | Constant matrix LR 0.02 |
| `same_batch_muon` | Measure on the direction batch, starting at update 100 and every 50 thereafter |
| `independent_muon` | Same timing and safeguards, using a separate training draw |
| `muon_search` | Search constant matrix learning rates |
| `adamw_search` | Search the LR for AdamW on all parameters |
| `adago_search` | Search AdaGO's five matrix step-size and floor pairs |

Use a fresh output root for the chosen model. After preparing the two configs above, run:

```sh
python -m curvature_muon.data
python -m curvature_muon.production verify --device cpu
python -m curvature_muon.production core --device cuda --protocol configs/final_large_protocol.json --seeds 3 4 5 --root runs/final_large
```

Each searched method runs a fresh search at each seed and cap. Charge all candidate updates and tuning evaluations and continue the winning state. Mark edge selections and failed trials. Save the fixed-Muon frozen-direction scans at 100, 500 and 1,000. Three seeds at three caps yield 54 planned method-by-seed-by-cap endpoints. Preserve failures in that accounting. Run the optional capped variant at the larger size only after the six original arms have priority.

## Original 9.72M model

Use the published RTX 5090 six-arm results for seeds 3–7 as the baseline. Check one existing seed's fixed and independent curves for matching update counts, charged FLOPs and comparable losses under the original settings. The new runs target the independent policy:

| Arm | Single policy change |
|---|---|
| Every 100 | First probe at 100, then at 200, 300 and so on |
| Early stop | Use the original rule through update 499. Before the update at 500, switch to 0.02 and stop probing |
| Late cap | Use the original rule through update 499. From 500 onward, continue probing every 50, with a valid LR capped at 0.02 and invalid probes reset to 0.02 |

Keep the original three FLOP caps, seeds, initialization and ordinary training streams. Save validation loss and optimizer state just before update 500 for the branch comparison. The two late variants must agree with the original trajectory through that point. Every-100 uses the existing cadence setting. Early-stop and late-cap require runner changes in the reviewed revision. Verify applied rates and probe charges, including at update 500, before launching those arms. Use a distinct output directory for every policy.

## Reporting

Retain the revision, configs, per-seed reporting losses, actual FLOPs, update counts, LR traces, search selections, probe validity and clipping counts, wall times and failures. Report within-seed loss differences at the same compute cap. Use matched updates as a secondary check for the probe-policy comparison. Freeze comparisons before scoring reserved test data. If the deadline interrupts the larger-model queue, list completed cells and scope conclusions to those comparisons.
