# Qwen4 Q8_0 cold prefill and replay on gfx1151

The new worker processed a cold 32,768-token prompt at 2,043.8 tok/s. At 131,072 tokens it saved 10.84 seconds per cold read. The measured executable is the one in [2026.12.4](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.4).

| Cold prompt | 2026.12.3 tok/s | 2026.12.4 tok/s | 2026.12.4 time | Saved |
| ---: | ---: | ---: | ---: | ---: |
| 1,031 | 1,093.8 | 1,330.0 | 0.775 s | 0.167 s |
| 4,096 | 1,520.6 | 1,963.3 | 2.086 s | 0.607 s |
| 8,192 | 1,689.4 | 1,971.6 | 4.155 s | 0.694 s |
| 32,768 | 1,760.3 | **2,043.8** | 16.033 s | 2.583 s |
| 131,072 | 1,652.5 | **1,914.2** | 68.475 s | 10.842 s |

## How to check it

Run `python3 -ISB tools/tiercel/qwen4_prefill.py` from the repository root. See [the installation guide](../../QWEN4_PREFILL.md) for a package identity check and rollback options.

* [runs.json](runs.json) identifies the old (`original`) and new (`overlap`) workers by SHA-256, with the engine settings used in the test. A and B are separate starts. Each starts with five cold source prompts, interleaved with unrelated four-token requests. B then exercises shorter requests and returns.
* [measurements.jsonl](measurements.jsonl) records the prompt hash, token counts, reuse, prefill milliseconds, completion IDs, stop reason, first FP32 score vector digest and a digest over the top-five log probability rows (compact JSON, separators comma and colon, UTF-8). The [full records and replay instructions](https://github.com/LeoStehlik/qwen-strix-halo/tree/58b4877fbe9488784ad7685a02cee2aa548b43ee/experiments/gufo-qwen4-prefill-2026-12-29) include the rows themselves, worker commands and input construction. Use the `originalA/B` and `overlapA/B` runs.
* The verifier compares prompt hashes, lengths, generation limits, options, reuse counts and outputs within each pair before computing tokens divided by mean cold seconds. Cold source calls request at most eight output tokens. All 131 calls matched on first-score hashes, 442 generated IDs and 366 log probability rows. The total includes 55 one-token spacers. Of 21 return probes, 17 reused a prefix in both builds. A match with the previous build says nothing about whether an answer is correct.

## What changed

We ran single-pass Qwen4-35B-A3B Q8_0 with BF16 PLE, INT8 KV, MTP depth 3, 4,096-token chunks and a 262,144-token context. Hardware was one Ryzen AI Max+ 395 with 128 GB, Linux, ROCm 7.14.1. We timed the native text worker with prompt warmup and conversation parking disabled, after startup. All 10,240 routed experts were resident. No experts streamed during the measured requests.

The worker processes large Q8_0 expert groups with signed WMMA tiles and retains the original per-block scaling and SwiGLU rounding. It checks BF16 gate projections against rocBLAS on first use per supported shape. A second HIP stream overlaps independent projections. With only the two kernel changes, the [separate single-stream run](https://github.com/LeoStehlik/qwen-strix-halo/tree/58b4877fbe9488784ad7685a02cee2aa548b43ee/experiments/gufo-qwen4-prefill-2026-12-29) reached 2,002.9 tok/s at 32K. Most of the gain came from the kernels.

Credit to the [Gufo authors](https://github.com/gufo-org/gufo/releases/tag/v0.45.0) for the Q8 tiling, integer conversion and scheduling ideas. Gufo v0.45.0 reached 3,468.1 tok/s at 32K and 3,301.0 at 128K on this host with the same weight files and tokenized prompts. Its own prompt timer and generation path differ. Numerical parity here covers the two Skeptikal Strata builds only.

Two reads per length give a small sample. These measurements do not establish decode speed, coding quality, vision speed or typical end-to-end response latency.
