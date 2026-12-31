# Qwen4 decode on AMD Strix Halo

**31 December 2026 · Source preview for Linux gfx1151.** The five changes below are in Goldcrest source. The [2026.12.5 download](https://github.com/LeoStehlik/goldcrest/releases/tag/v2026.12.5) remains the reference binary. Its packaged worker, build pins and defaults are unchanged.

## What got faster?

On a Ryzen AI Max+ 395 with 128 GB, we compared Qwen4-35B-A3B Q8_0 and BF16 per-layer embeddings with the same model and drafting settings on both sides. The target model runs every round. When drafting is active, it also checks the proposed tokens.

| Mode | Release tok/s | Five changes tok/s | Gain | Same output IDs | Same IDs and schedule |
|---|---:|---:|---:|---:|---:|
| Ordinary | 44.75 | 46.21 | 3.27% | 12/12 | 12/12 |
| MTP | 62.16 | 64.95 | 4.49% | 12/12 | 11/12 |
| DFlash-2 | 67.22 | 70.49 | 4.87% | 12/12 | 10/12 |

Six prose and code prompts, two launch orders, 128 generated tokens per answer. Rates pool the 127 intervals from first to last token. The prompts closed the thinking section. The results describe decode time on this workload. They cannot predict the duration of a long reasoning or coding session.

All 36 replies finished sooner. All 4,608 generated IDs matched the same-mode controls. A separate comparison on the two short prompts and warm-up matched 1,114 full vocabulary rows, 276,628,480 FP32 scores. Changing the drafting mode itself can change answers.

## What changed in the worker?

[First three changes](https://github.com/LeoStehlik/goldcrest/commit/65aea1edf0f9ca1bcc95dc620eed8e73a5b81272). We widened the expert gate and up projection launch while keeping the down reduction order. We changed how adjacent lanes pass values to the hyper-connection mixer and reduced register spills in the seven- and eight-row down kernels. Keeping a product in a register exposed an unwanted fused rounding step in an earlier attempt. The final code preserves the original rounding point.

[Two further changes](https://github.com/LeoStehlik/goldcrest/commit/594eb86a7c69bb4a3f2ac7a40d9fecdb0902feaa). The routed down projection keeps eligible Q8 weights in registers. The BF16 projection specialises its launch for small groups of rows. The table measures the combined effect of all five changes.

| Worker environment variable | Value | Effect on eligible paths |
|---|---|---|
| `GOLDCREST_Q4_DECODE` | `1` | Gate, up and hyper-connection changes |
| `GOLDCREST_EXPERT_DOWN` | `1` | Register-based expert down projection |
| `GOLDCREST_ROWS` | `1` | Row-specific BF16 projections |

Use all three in the worker environment for the five-change configuration. Leave them unset for the existing path. The earlier baseline used the original release executable. Shape, format and hardware guards still apply. The model weights, drafter and width controller are unchanged.

## Reproduce the comparison

The [replay guide](https://github.com/LeoStehlik/qwen-strix-halo/blob/028caafe79e044f4c4ca3546a02935c0cb5cedb9/experiments/goldcrest-qwen4-decode-2026-12-31/REPLAY.md) starts from the release engine at `5e4005bb91e3364f56bad1de4648ff3a251799d9`. Its pinned build creates a separate source tree. Apply `decode.patch` and then `next-stage.patch` there as the guide describes. A checkout containing the two commits above already has both patches. Applying them a second time will fail. The pinned release helper alone still builds its selected release revision.

The [operator measurements and per-width results](https://github.com/LeoStehlik/qwen-strix-halo/blob/028caafe79e044f4c4ca3546a02935c0cb5cedb9/experiments/goldcrest-qwen4-decode-2026-12-31/OPTIMISATION.md) show why small batches matter. In 11 MTP pairs with matching recorded paths, two- and three-row rounds accounted for 86% of the worker time saved. The [full study](https://github.com/LeoStehlik/qwen-strix-halo/tree/028caafe79e044f4c4ca3546a02935c0cb5cedb9/experiments/goldcrest-qwen4-decode-2026-12-31) includes the raw streams and independent [answer checks](https://github.com/LeoStehlik/qwen-strix-halo/blob/028caafe79e044f4c4ca3546a02935c0cb5cedb9/experiments/goldcrest-qwen4-decode-2026-12-31/QUALITY.md).

The separate shared-expert stream trial used a smaller context and an earlier embedding-ready signal on both sides. Its gains cannot be added to the table. Weight read-ahead gained less than half a percent in its short trial. Neither experiment changes the defaults.
