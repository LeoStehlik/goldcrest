# Reading 32,768 tokens in 9.16 seconds

We measured Qwen4-35B-A3B on a single Ryzen AI Max+ 395 with 128 GB of unified memory. We changed how the GPU reads the input. The output was short by design. These measurements tell us how fast the model can read this prompt, not how long a coding job will take.

[Download Goldcrest 2026.12.5](https://github.com/LeoStehlik/goldcrest/releases/tag/v2026.12.5) or [install and rebuild it](../../QWEN4_GOLDCREST.md).

## Upstream Strata on the same 32K prompt

Goldcrest averaged **3,577 tok/s**, roughly 3,600. Upstream Strata v0.2.45 averaged **2,135 tok/s**, roughly 2,100. Upstream took 15.3626 and 15.3381 seconds on 29 December. Goldcrest averaged 9.1599 seconds across six reads on 30 December. That gives a **6.19-second difference**, or 40.3% less prefill time. We checked identical input digests, the four returned IDs and zero reuse across all eight reads.

The [separate research study](https://github.com/LeoStehlik/qwen-strix-halo/tree/7434b8f14240a95c4eb4761903b5e0065bd248d3/experiments/goldcrest-qwen4-2026-12-30) includes an offline verifier that reads the two earlier upstream records alongside the six Goldcrest records. The verifier bundled in the v2026.12.5 archive covers the three six-read runs below. Skeptikal Strata is our earlier fork.

## Six cold reads per worker

The workers were loaded. Each started with prompts of 1,031, 4,096 and 8,192 tokens, then read the same 32,768 token IDs three times. We sent unrelated short prompts between reads and verified zero reuse for every timed prompt. All first reads are included. Rate is total tokens divided by total prefill seconds.

| Run order | Worker | Read 1, ms | Read 2, ms | Read 3, ms | Aggregate tok/s |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Goldcrest 2026.12.5 | 9,159.9 | 9,110.6 | 9,137.3 | 3,586.7 |
| 2 | Gufo 0.45.0 | 9,477.8 | 9,226.7 | 9,259.1 | 3,515.4 |
| 3 | Gufo 0.45.0 | 9,514.6 | 9,267.6 | 9,257.7 | 3,505.9 |
| 4 | Goldcrest 2026.12.5 | 9,208.2 | 9,151.1 | 9,192.5 | 3,568.0 |
| 5 | Skeptikal Strata 2026.12.4 | 16,577.4 | 16,550.7 | 16,568.8 | 1,978.1 |
| 6 | Skeptikal Strata 2026.12.4 | 16,423.9 | 16,427.8 | 16,452.6 | 1,993.8 |

**Against our previous binary**, the mean went from 16.5002 to 9.1599 seconds. That is 44.49% less time and 80.13% higher throughput. The two older runs came last. The [previous release](../2026-12-29-qwen4-prefill/) measured 16.03 seconds over two reads on this prompt. Even against that faster baseline the drop is about 6.87 seconds.

**Against Gufo**, we measured a 174 ms lead. The order was Goldcrest, Gufo, Gufo, Goldcrest. The two programs use different arithmetic and report their own times. We took the native worker’s prefill time and Gufo’s `prompt_ms`. Our workers took token IDs directly. The Gufo client sent text over HTTP. It first checked the complete list of IDs from `/tokenize` against the fixture, then checked the prompt length and zero cached tokens in the completion response. We excluded network, startup, tokenisation and generation time. The margin is small, on one machine with one repeated input. We have no basis for a general ranking. All three builds returned the same short answers to the six timed prompts.

The inputs use the [public code fixture and token generator](https://github.com/LeoStehlik/qwen-strix-halo/tree/8e84e29b24ddf333958157bb6059918b7f9c7f45/experiments/gufo-qwen4-prefill-2026-12-29). Q8_0 backbone, BF16 PLE, one request at a time, 262,144-token context. For both builds of our engine we fixed capacity at 10,240 experts, retained six prompt checkpoints and disabled conversation parking during timing. The packaged service enables parking. Both timing paths used the same non-profiled benchmark harness for our workers.

## A separate replay check

For these comparisons we used the saved 2026.12.4 worker records and repeated the same cases with 2026.12.5. The first cold read at each size appears below. Each row represents a single pair.

| Prompt tokens | 2026.12.4, ms | Goldcrest, ms |
| ---: | ---: | ---: |
| 1,031 | 782.9 | 783.3 |
| 4,096 | 2,092.9 | 1,280.4 |
| 8,192 | 4,191.7 | 2,404.4 |
| 32,768 | 16,085.9 | 9,179.3 |
| 131,072 | 68,708.2 | 40,768.4 |

* Excluding the 50 one-token separator requests, 367 generated IDs matched across 71 requests. Including separators the count is 417 across 121. The full first-token score vector changed on 17 requests. Fourteen requests also had different reported log probabilities.
* Within the new build all 21 fresh versus replayed pairs matched on output IDs, first-token score digests and reported log probabilities. Seventeen actually reused a prefix, totalling 33,720 tokens. Four reread the entire input.
* A development binary ran another 33 boundary pairs, including edits inside 65,536 tokens. All matched. Twenty-five reused a prefix. Seven case names recur. Pair each return with its preceding unused cold request. We verified all 33 pairs in order and kept the results separate from the release checks.

The wide expert path uses FP16 activations and intermediate values. The previous tiled expert path rounded those values to INT8. The new path also changes some reduction orders. On a development probe we compared individual expert outputs with a scalar FP64 computation on the same quantised weights. At 4,089 rows we sampled 2,812 routed rows across 40 layers. The FP16 comparison includes the final half rounding. Relative RMS error went from 1.22277% to 0.05200%. Each sampled row had lower squared error. That is local numerical evidence. Longer answers can diverge and we have no new coding or reasoning score.

## Reproduce the arithmetic without the model

From the repository root run `python3 -ISB tools/tiercel/qwen4_goldcrest.py`. In the unpacked download add `--package .`. The script checks IDs, digests and reuse before printing the numbers. It uses the Python standard library.

| File | Contents |
| --- | --- |
| [reads.jsonl](reads.jsonl) | All 36 timed requests with per-prompt input digests, counts, answers and prefill milliseconds |
| [replay.jsonl](replay.jsonl) | Two sequences of 121 requests, including separators. Match by sequence number, as separator names repeat |
| [boundaries.jsonl](boundaries.jsonl) | Fresh, priming and replay requests for each earlier development pair |
| [expert-error.jsonl](expert-error.jsonl) | Per-row energy, squared error and maximum absolute error. A is the earlier integer path and B the half path |
| [runs.json](runs.json) | Binary digests, pinned engine source, tests and sampled memory counters |

`scores` hashes the complete first score buffer. `lp` hashes the serialised log-probability record. Relative RMS is the square root of the total squared error divided by total reference energy. The 10 HIP tests include 2,860,872 exact FP32 injection outputs per verification mode and an independent 1,793-row Q8_0 expert test with 918,016 intermediate and 3,672,064 output values.

The two Goldcrest workers reported ready after 27.5 and 27.2 seconds. That is separate from the 9.16 seconds above. The lowest observed system memory available across their request samples was 65,915 MiB. The system swap-out counter did not advance. This short run says little about long-term memory use with other models active.
