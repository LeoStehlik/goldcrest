# Qwen4 can change its answer before the first restore

**27 December 2026 · Skeptikal Strata on AMD Strix Halo gfx1151.** Follow-up to the [Glimmer and Qwen split controls](../2026-12-27-glimmer-ordered-attention/README.md). The Qwen4 and Flash-Next code and launch defaults are unchanged. This check is separate from the Glimmer candidate package.

### What happens if Qwen4 simply saves a checkpoint on the first request?

We repeated the 4,097-token Qwen ledger in four fresh processes with multi-token prediction enabled. We removed every explicit pin. Each request started with zero reused tokens. Within each pair, the only change to the request was `ckpt=0` versus `ckpt=1`. The question still had the correct answer 86. We allowed 48 output tokens.

| Read policy | Save a checkpoint | Traced prompt segments before the last ID | First chosen token ID | Result |
| --- | --- | --- | --- | --- |
| Default | No | 4,096 batched | 1596 | Limit at 48, no integer |
| Default | Yes | 4,090 batched, 6 in short windows | 19 | 47 after three IDs |
| Short reads disabled | Yes | 4,090 batched, 6 batched | 760 | Limit at 48, no integer |
| Short reads disabled | No | 4,096 batched | 1596 | Limit at 48, no integer |

The two unsplit controls matched on all 248,320 first scores, the 48 emitted IDs and all five measured state fingerprints. Saving a checkpoint introduced a cut at the ordinary turn marker. The first decision changed even when we batched both pieces. With the default reader the first score vector and the answer 47 matched our earlier marker-only case with multi-token prediction disabled.

**Saving a checkpoint changed how the worker read a brand new prompt.** No restore happened. None of these four runs produced the correct integer. This cannot tell us whether saving checkpoints improves answer quality. It tells us to check the split before investigating restoration.

We also compared each of the five earlier Qwen4 single-cut controls against its corresponding replay. The recorded fingerprints for recurrent state, PLE, tail, pooled values and active KV agreed through completion in every pair. On Flash-Next, five reads with the same five output IDs produced **four distinct sets of fingerprints**. The second full read repeated the first. The three different splits each produced their own state, reproduced exactly by R2.2.

The fingerprints are the engine’s `STRATA_STATE_HASH` diagnostics, restricted to populated state. We omit padding, stale cells and any uncommitted draft state. Matching fingerprints provide evidence of agreement. They do not compare the underlying floating-point buffers element by element. Both Qwen workers received the same token IDs.

The [Qwen worker source at the exact engine revision](https://github.com/LeoStehlik/skeptikal-strata/blob/027fa4393a3d00d089a2e84ecd2ea1702274fc77/engine/src/program/generate.cpp#L30695-L30751) distinguishes the ordinary turn marker from an additional short-prefix checkpoint. With `ckpt=0` it clears the turn position. With the turn cut still active, the [prompt reader](https://github.com/LeoStehlik/skeptikal-strata/blob/027fa4393a3d00d089a2e84ecd2ea1702274fc77/engine/src/program/generate.cpp#L30775-L30869) can process the last few tokens in short windows. It saves the checkpoint [after it has processed the segment](https://github.com/LeoStehlik/skeptikal-strata/blob/027fa4393a3d00d089a2e84ecd2ea1702274fc77/engine/src/program/generate.cpp#L30911-L30916). The engine already warns that splitting the prompt can change a greedy result. Our measurement shows that the ordinary turn cut alone can expose the effect. The 15-row and 16-row suffixes both used the short reader in the no-header experiment. The Glimmer 16-to-17 kernel transition cannot explain those Qwen results.

## Reproduce the comparison

Run `python3 -ISB probe.py` in this directory to check the captured outcomes against the earlier evidence. Set `scratch` to an existing private directory. The script also emits the exact native commands for a new worker. It uses no service, credentials, weights or GPU.

```bash
python3 -ISB probe.py
python3 -ISB probe.py --emit 0 > "$scratch/skip.in"
python3 -ISB probe.py --emit 1 > "$scratch/save.in"
```

Use a new Qwen4 process for each file. Start from the `q4v4` configuration in the [reproduction guide](../2026-12-27-glimmer-ordered-attention/REPRODUCE.md#check-qwen-separately) including MTP. Use the same binary as R2.1 and R2.2, two prompt slots, 16,384 context, INT8 KV, 4,096 prefill rows and no conversation parking. Keep `STRATA_CACHE_MESSAGE_BOUNDARY=1` and `STRATA_CACHE_SHORT_PREFIX=1`. The latter requires at least three slots to add a cut. With two, the ordinary turn marker is the only requested checkpoint boundary on this input.

Set `STRATA_TRACE=1`, `STRATA_STATE_HASH=1` and a fresh `STRATA_DUMP_FIRST_LOGITS` prefix for each run. After `READY` send the first line. After `DONE` send `QUIT`. Run both cases with the default short reader, then both with `--short-read 0`. We ran the second pair in reverse order. Verify the input digest, zero reuse, segment sizes, checkpoint count, first vocabulary dump and final stop reason. Use the raw token digest to compare outputs. `first-read.json` names these cases by short reader (`on` or `off`) followed by the value of `ckpt`. It includes a small number of diagnostic timings that should not be used to compare throughput.

The relevant dispatch is in [generate.cpp](../../../engine/src/program/generate.cpp). The worker reserves the final input ID for the first prediction. With a checkpoint requested it can also stop at the most recent turn marker. The six remaining prefill rows go to the verify windows when `windows_ok` accepts them. Without a checkpoint request the worker clears that turn cut. The result above establishes a dependency on scheduling. The first layer or operation responsible remains unknown.
