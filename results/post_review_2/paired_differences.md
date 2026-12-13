# Paired differences, RTX 5090, seeds 3-7

Reporting validation loss (nats per character), first method minus second within each seed and cap.
Mean, 95% t interval (4 degrees of freedom, t = 2.776), and seeds where the first method is lower.

| Comparison | Low | Middle | High |
|---|---|---|---|
| independent_muon - fixed_0.01 | -0.0224 [-0.0755, +0.0307], 3/5 | +0.0592 [-0.0122, +0.1306], 1/5 | +0.0638 [+0.0199, +0.1076], 0/5 |
| independent_muon - fixed_0.005 | -0.0557 [-0.0991, -0.0123], 5/5 | +0.0564 [-0.0154, +0.1283], 1/5 | +0.0750 [+0.0338, +0.1161], 0/5 |
| fixed_0.01 - fixed_muon | -0.0403 [-0.0482, -0.0324], 5/5 | -0.0722 [-0.0854, -0.0589], 5/5 | -0.0645 [-0.0771, -0.0518], 5/5 |
| fixed_0.005 - fixed_muon | -0.0069 [-0.0200, +0.0061], 4/5 | -0.0694 [-0.0884, -0.0503], 5/5 | -0.0757 [-0.0843, -0.0671], 5/5 |
| capped_decay - decay | +0.0079 [-0.0088, +0.0246], 2/5 | -0.0040 [-0.0097, +0.0017], 4/5 | -0.0016 [-0.0090, +0.0057], 3/5 |
