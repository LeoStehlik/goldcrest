# Qwen4 decode evidence for Goldcrest v2027.1.1

[Guide and commands](https://github.com/LeoStehlik/goldcrest/blob/v2027.1.1/docs/QWEN4_SUSTAIN.md) · [Research notebook and lab patches](https://github.com/LeoStehlik/qwen-strix-halo/tree/64419bc8cb82864bb723cac130bade63b83c5b8b/experiments/goldcrest-qwen4-2027-01-01/lab) · [Checksums and identities](manifest.json)

We ran the same executable, launcher, benchmark client and draft table shipped in the archive. We staged them before embedding the finished evidence and final Control revision. The worker digest is `d2f56a39518d026e82213b270108e2a6c849e5ac2d2c0d43a6fec333dc9764eb`. This test ran on one AMD Radeon 8060S with 40 compute units, Ryzen AI Max+ 395, 128 GB, Linux 7.0.0-56-generic and ROCm 7.14.1. The conversation cache was disabled for timing. We used one OpenMP and one OpenBLAS thread.

**100.597 generated tokens/s** across four full runs with DFlash2, 11.56% above the v2026.12.6 checkpoint on the same six prompts. We timed 12,264 intervals between tokens over 121.912774 seconds. The two reverse runs fell below 100 tok/s. Use the pooled rate for this mix. Individual workloads vary.

## What we measured

The inputs are three prose and three code prompts ranging from 3,669 to 175,533 tokens. Each ends the thinking section. The worker starts fresh for each pass, warms up with 16 tokens, then generates 512 tokens greedily on every input. We disabled the conversation cache and separated requests with a one-token call. Each prompt contributes 511 timed intervals. We count all pauses after the first token. Loading the worker, reading the prompt, time to the first token and HTTP are outside the measurement.

| DFlash2 pass | Decode seconds | tok/s | Longest gap, ms | Sum of waits for first token, s |
|---|---:|---:|---:|---:|
| Forward 1 | 30.658027 | 100.006 | 1287.29 | 123.279 |
| Reverse 1 | 31.020988 | 98.836 | 40.88 | 124.148 |
| Reverse 2 | 30.894383 | 99.241 | 55.94 | 124.555 |
| Forward 2 | 29.339377 | 104.501 | 38.96 | 124.189 |
| **All four** | **121.912774** | **100.597** | **1287.29** | **496.171** |

The first run included a 1,287 ms gap during the short code prompt. The driver reported a 1,254 ms pause for memory movement during that request. The reverse passes had smaller individual gaps and slower verification across many steps. We have no single explanation for that variation.

| Six-prompt mix | Prose tok/s | Code tok/s | Overall tok/s | Passes |
|---|---:|---:|---:|---:|
| Ordinary v2026.12.5 | 45.10 | 44.77 | 44.93 | 1 |
| MTP v2026.12.6 | 54.52 | 75.34 | 63.26 | 1 |
| DFlash2 v2026.12.6 | 70.25 | 125.86 | 90.17 | 1 |
| MTP v2027.1.1 | 54.91 | 76.02 | 63.76 | 1 |
| DFlash2 v2027.1.1 | 79.67 | 136.43 | 100.60 | 4 |

All 12,288 DFlash2 tokens matched the corresponding ordinary v2026.12.5 output. The MTP run matched all six previous MTP replies. MTP and ordinary decoding produce different sequences here. The earlier **103.569 tok/s** result came from two runs of the [lab checkpoint](https://github.com/LeoStehlik/qwen-strix-halo/tree/64419bc8cb82864bb723cac130bade63b83c5b8b/experiments/goldcrest-qwen4-2027-01-01/measurements/checkpoint.jsonl). The four release runs use the frozen worker and packaged launcher and are reported separately.

### Results by prompt

| Prompt | Input tokens | Forward 1 | Reverse 1 | Reverse 2 | Forward 2 | Pooled tok/s |
|---|---:|---:|---:|---:|---:|---:|
| prose_4k | 3,669 | 83.930 | 79.232 | 79.533 | 84.335 | 81.688 |
| code_4k | 5,079 | 116.679 | 158.500 | 158.934 | 164.253 | 146.736 |
| prose_32k | 31,269 | 79.559 | 74.783 | 75.330 | 79.699 | 77.275 |
| code_32k | 43,441 | 139.783 | 132.428 | 134.355 | 139.871 | 136.530 |
| prose_128k | 126,126 | 82.617 | 77.651 | 78.003 | 82.752 | 80.182 |
| code_128k | 175,533 | 130.148 | 125.396 | 124.139 | 130.057 | 127.378 |

### Inspect the data

- [Timings](timing.jsonl) cover the four complete DFlash2 passes, followed by one MTP pass. `gaps_ns` is the full sequence of inter-token times from the client. `first_ns` measures the time from the request until the first emitted token. `wall_ns` ends when the client receives the completion record. The `accepted` and `proposed` fields come from the engine's per-request summaries.
- [Verification groups](rounds.jsonl) record a replay of the frozen width policy. The client observed the same group lengths in all four DFlash2 runs. Each run accepted 1,893 of 3,075 proposed tokens over 1,173 verification calls. The replay predicts 4,248 rows. The client measured time and group lengths. It did not instrument every GPU row. The 5 ms boundary in the offline checker separates token bursts only. All gaps contribute to speed.
- [Scored answers](quality.jsonl) match the [ordinary reference](../2026-12-31-goldcrest-release/quality.jsonl). We carry over grades only when the complete answer digests, lengths and finish reasons agree.
- [The score file](scores.jsonl) records SHA-256 values of the unmodified little-endian FP32 bytes on the committed path for 128 prose, 128 code, 128 tool and 92 maths decisions. The diagnostic used full score output. It does not contribute to any timing.
- [Session requests](sessions.jsonl) include matched-prefix hashes for cancellations, cache hits, full rereads, extensions, branches and two save/restore cycles. For a cancellation the prefix stops at the shorter output. `first_change` is a zero-based comparison with uninterrupted generation. The old worker had 24 cache hits when run directly with the lab environment. With the packaged launchers and the same request boundaries, both workers had 20 and the per-request counts matched.
- [Additional inputs](other.jsonl) include four separate 513-token runs. Their 2,048 intervals contribute to none of the six-prompt figures. The comparison tasks helped choose configurations earlier in development.

Token digests use decimal IDs joined by single spaces without a final newline. The [checker](https://github.com/LeoStehlik/goldcrest/blob/v2027.1.1/tools/tiercel/qwen4_sustain.py) validates every recorded hash against the manifest and compares the answer and score digests to the preceding study. From the repository root run the following command.

```bash
python3 -ISB tools/tiercel/qwen4_sustain.py
```

## Did the answers change?

Across the 112 cases below, all 4,491 generated tokens matched ordinary v2026.12.5. The comparison covers complete answers, including formatting and mistakes.

| Task | Correct on both | Identical answers |
|---|---:|---:|
| Strict JSON, direct | 17/64 | 64/64 |
| Strict JSON, high effort | 7/8 | 8/8 |
| Integer maths, direct | 4/20 | 20/20 |
| Integer maths, high effort | 19/20 | 20/20 |

A separate diagnostic used an 8,192-token context and recorded all 248,320 FP32 scores at 476 committed positions in four prompts. Every score matched bit for bit. Recording scores changes the work done by the output layer, so we excluded that diagnostic from timing. Four additional comparisons yielded the same 2,052 tokens as the lab checkpoint. We used those tasks in development.

These checks establish agreement on the recorded inputs and settings. They cannot establish exactness for every prompt, sampled decoding, vision or a different device.

The session checks compared the same request boundaries with v2026.12.6. All 26 complete calls and the shared prefixes of four cancellations matched. Both packaged versions reused exactly the same token counts on all 30 requests, with hits on 20. This includes extending replies, branching, saving to a temporary file, restoring, cancelling and retrying. Ten extended requests matched all 563 output tokens when we repeated them with the cache disabled. Six differed from leaving generation uninterrupted, as they had on v2026.12.6.
