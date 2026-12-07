# Final RTX 5090 experiments

## Launch on the GPU host

Use a fresh checkout, an activated Python environment with CUDA-enabled PyTorch that supports the RTX 5090, and a persistent results volume. Allow about 75 GiB free for weights, optimizer states, pilot outputs and logs at width 1,024. Interrupted campaigns kept for inspection can use extra space. From the checkout:

```sh
python -m pip install -e .
bash scripts/final_5090.sh --hours 8
```

Set `--hours` to the GPU time available **from launch**. It controls model-size selection. The queue keeps running until completion or an external job deadline. To use a separate volume, append `--root /path/to/final_5090`. Run one launcher per output root in a persistent terminal session or batch job. Repeating the command with the same checkout and output root skips finished training campaigns and preserves the chosen size. An interrupted campaign restarts from its beginning. The script prepares the checksum-verified data and verifies all six production paths on CUDA before starting.

## Original 9.72M model

The short block runs first so the cadence question has evidence even if the larger comparison is interrupted. Use the published RTX 5090 six-arm results at seeds 3–7 as the historical baseline. Rerun fixed Muon at seed 3 and the original independent rule at every seed for a contemporary comparison. All rows below use the same initialized model, ordinary training stream and three original FLOP caps.

| Output folder | Matrix LR policy |
|---|---|
| `every50` | Original independent probe every 50 updates starting at 100. |
| `every100` | First probe at 100, then every 100. |
| `early_stop` | Same as every50 through update 499. Reset to 0.02 before zero-based update 500 and stop probing. |
| `late_cap` | Same as every50 through update 499. From 500 onward, probe every 50 and cap valid proposals at 0.02. Invalid probes use 0.02. |

The launcher records pre-500 reporting loss, model and optimizer state, RNG streams and spent FLOPs for the three matching branches and checks their agreement. The per-update event logs contain actual LRs and charges. See `small/seed3/archive_comparison.json` for the rerun alongside the published steps, FLOPs and losses. Software or hardware differences can affect loss. Use the contemporaneous every50 control for paired policy differences. Each arm's `result.json` includes any numerical failure.

## Larger-model comparison

The launcher pilots a 12-layer NanoGPT with width 1,024 and 16 heads. It exercises the first independent probe, the fixed-arm frozen-direction measurement, and five-candidate searches with winner continuation on seed 0. It estimates the time for three production seeds using each method's measured throughput and a 30% buffer. It pilots width 768 with 12 heads if the first width exceeds CUDA memory or its estimated runtime exceeds the remaining allocation. If the smaller width also projects over time, it runs one complete paired seed at a time until the job ends. Selection uses memory and timing. The resolved training config, model-specific protocol, parameter count, pilot timings, and frozen size are under `width*/` and `selected_size.json`.

| Original arm | Larger-model run |
|---|---|
| `fixed_muon` | Constant matrix LR 0.02 |
| `same_batch_muon` | Probe on the direction batch every 50 updates starting at 100 |
| `independent_muon` | Same policy on a separate training draw |
| `muon_search` | Five constant matrix learning rates |
| `adamw_search` | Five constant AdamW rates on all parameters |
| `adago_search` | Five AdaGO matrix step-size and floor pairs |

Use the same Tiny Shakespeare splits, context 128, batch 16, FP32 and original primary grids. The three new integer caps equal 500, 1,000 and 2,000 ordinary Muon updates **at the selected architecture**. Each search has five slots of 8% each, including tuning evaluations. Continue the winning optimizer state. Record grid-edge selections and numerical failures. Fixed Muon has frozen-direction scans at updates 100, 500 and 1,000. Each seed runs three continuous trajectories and nine search campaigns, producing 18 endpoints. Seeds 3, 4 and 5 give 54 planned endpoints.

## Collecting results

Keep the entire output directory. After the larger block completes, `width*/core/endpoints.json` indexes eligible endpoints and numerical failures. If the job ends early, use completed campaign `result.json` files and list the missing cells. Compare paired reporting-validation losses at the same compute cap. Use matched updates as a secondary check on the small model. Keep device and model size explicit when combining results with the paper. Reserved test data stays sealed during this queue. A larger-model late-cap extension is optional after the six-arm comparison.
