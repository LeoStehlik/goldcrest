# Goldcrest Qwen4 2026.12.6 · Six-prompt decode and answer checks

[Install and run](https://github.com/LeoStehlik/goldcrest/blob/v2026.12.6/docs/QWEN4_DECODE.md) · [Study, launch settings and replays](https://github.com/LeoStehlik/qwen-strix-halo/tree/75ea9957faf613e93f0ab504d5c6d5c9262a75c6/experiments/goldcrest-qwen4-2026-12-31) · [Previous prefill results](../2026-12-30-goldcrest-qwen4/)

## What we measured

The optional DFlash2 configuration reached **90.17 tok/s** across six prompts and **95.78 tok/s** on the first two. Each reply reached 512 output tokens. All 3,072 generated token IDs matched ordinary 2026.12.5. We used one Ryzen AI Max+ 395 with 128 GB, one 40-CU Radeon 8060S (gfx1151), Linux 7.0.0-56-generic and ROCm 7.14.1. The target was Qwen4-35B-A3B Q8_0, BF16 PLE, INT8 KV, 262,144-token context and a single pass through the model.

We used one active request, three OpenMP threads and one OpenBLAS thread. The six [Bertens inputs](https://github.com/JohannesBertens/strix-benchmarks/tree/2b048ecd0f2e9a0936e390e605890e3b55034d17/data/speed) close the reasoning section. Goldcrest ran greedy generation through its worker pipe. Each speed run starts a fresh process, warms up with 14 input and 16 output tokens, and separates requests with a one-token generation. No measured prompt reused tokens. The launcher test disables conversation caching. The primary run also recorded the speculative schedule. No profiler or score dumps ran in that timing.

| Prompt | Input tokens | First token, s | Decode tok/s | Longest pause, ms |
|---|---:|---:|---:|---:|
| Short prose | 3,669 | 1.78 | 71.99 | 42.2 |
| Short code | 5,079 | 1.94 | 143.04 | 52.1 |
| Medium prose | 31,269 | 9.04 | 68.00 | 42.9 |
| Medium code | 43,441 | 12.71 | 121.59 | 41.1 |
| Long prose | 126,126 | 39.55 | 70.89 | 42.9 |
| Long code | 175,533 | 59.14 | 116.01 | 52.6 |

We divided the number of first-to-last intervals by the sum of their durations. The 3,066 intervals totalled 34.001046646 s. They include all stalls between tokens. Loading, prompt processing, first-token delay and HTTP overhead are outside this metric. Code reached 125.86 tok/s and prose 70.25 tok/s. A workload with a different mix can have a very different rate.

The 90.17 tok/s result is one timed pass. It recorded draft verification counts and retained all pauses, including the longest at 52.62 ms. The two default MTP runs produced the same 3,072 tokens as each other, with different continuations from ordinary decoding on all six prompts. Low-priority CPU tests were running during those two MTP checks, so the 0.47 tok/s difference tells us little about changes in speed. The MTP runs reached 62.79 tok/s and 63.26 tok/s respectively.

## Cold prompt timing

We also timed prompt processing with exact 32,768- and 131,072-token inputs. Each profile started a fresh worker and read both prompts without a cache hit. The replies stopped after four tokens and matched across all four runs for each input.

| Profile in run order | 32,768 tokens | 131,072 tokens |
|---|---:|---:|
| 2026.12.5 MTP | 10.69 s | 40.70 s |
| 2026.12.6 DFlash2, first | 9.70 s | 42.66 s |
| 2026.12.6 MTP | 10.64 s | 40.44 s |
| 2026.12.6 DFlash2, second | 12.56 s | 40.53 s |

Other CPU tests ran in the background. Treat these as functional checks. The 32K DFlash2 readings varied by 2.86 seconds on unchanged inputs.

## Why keep the ordinary reference?

The 2026.12.5 fixed DFlash2 comparison used the same draft file, a confidence threshold of 0.35 and a cap of eight. It produced different continuations on all six prompts. That comparison measures the combined effect of changes in speed and answers. The ordinary 2026.12.5 reference keeps `--spec 3` for prompt arithmetic, removes MTP and disables suffix and lookup proposals. All six continuations then agree with the new DFlash2 setting.

The new configuration uses a 66,856-ID vocabulary to propose branches. The target retains all 248,320 tokens. A separate dense diagnostic compared 476 complete FP32 rows on the branches chosen by the verifier. All 118,200,320 individual scores matched. We also compared normal greedy responses with the bounded output calculation enabled. Neither comparison proves equivalence for all prompts.

The separate grading panel matched the ordinary reference on 112 responses and 4,491 generated tokens. With thinking closed, 17/64 strict JSON and 4/20 integer maths answers passed. With high effort, 7/8 strict JSON and 19/20 integer maths answers passed. The two JSON sets are different. The maths questions are paired across settings. The evidence records grades and SHA-256 digests and keeps model reasoning out of the report.

## Conversation memory

We used the normal 8 GiB conversation cache for these checks. Each mode reproduced its own cold replies for short code, an exact 32,768-token prompt and medium prose after priming prefixes. The worker read 5, 7 and 5 fresh tokens respectively. The 32K reply ended naturally at four output tokens. The other replies reached 96. The two modes produced different continuations on the prose case.

We also sent the same two synthetic conversations through the loopback API in alternating order. The earlier default and both new profiles gave the right five digits in all 18 replies. The shared prefix on the second request accounted for 13 tokens. Both first follow-ups reread the entire prompt. Their second follow-ups reused 163,840 and 32,768 tokens. The cache and API tests ran separately from the benchmark.

## Verify the files

From the repository root, run `python3 -ISB tools/tiercel/qwen4_decode.py`. In the extracted archive add `--package .` to check the worker and both launch profiles too.

The input and output digests hash space-separated ASCII token IDs with no final newline. The score row digests cover the FP32 bytes. HTTP digests cover the serialized request body and the exact answer bytes.

- [runs.json](runs.json) · Identities, build checks and checksums
- [timing.jsonl](timing.jsonl) · Five configurations across six prompts, with all inter-token intervals
- [rounds.jsonl](rounds.jsonl) · Draft width and acceptance for each step of the measured DFlash2 pass
- [scores.jsonl](scores.jsonl) · Selected score vector digests from a separate dense diagnostic
- [quality.jsonl](quality.jsonl) · Graded requests for the ordinary, fixed and new configurations
- [reads.jsonl](reads.jsonl) · Eight cold prompt reads
- [cache.jsonl](cache.jsonl) · Cold and warm replies for both new draft modes
- [conversations.jsonl](conversations.jsonl) · Alternating conversation replay on three server configurations
