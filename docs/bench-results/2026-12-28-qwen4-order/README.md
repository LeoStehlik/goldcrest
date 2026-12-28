# Qwen4 prompt order on gfx1151

28 December 2026. Local engineering experiment. The opt-in reference retains the default checkpoint-enabled cold calculation for the tested requests. It detects a changing prefill schedule and can reject otherwise valid cache hits. It leaves released defaults unchanged.

The tested worker is based on engine 027fa4393 from Qwen4 R2.1, with the same patch carried forward onto the local fork. The branch also has newer image-handling changes. All GPU results below were collected on the pinned engine with text input. See [the original first-read test](../2026-12-27-qwen-first-read/README.md) for the separate Qwen4 controls.

| Path | Equal ID sequences | Equal reported top-five traces | Matches released cold IDs | Repeat prefill median |
| --- | --- | --- | --- | --- |
| Stock | 10/17 | 0/17 | 17/17 | 156 ms |
| Trailing role disabled | 10/17 | 0/17 | 9/17 | 157 ms |
| Halo exact | 14/17 | 0/17 | 10/17 | 161 ms |
| Rejected 512-row + turn split | 17/17 | 17/17 | 8/17 | 435 ms |
| Strict cold plan | 17/17 | 17/17 | 17/17 | 851 ms |

The strict timing run used eb669214. The final diagnostic build 23a5366d also separates the decision to save a checkpoint from the numerical schedule. Its timing includes first-score I/O and is excluded from that comparison. Binary digests, longer checks, parking and first-read controls are in supplement.json. The 512-row exploratory worker and the earlier strict variants are local experiment binaries. Only the final reference policy is included here.

The stock worker resumed 21,123 of 21,420 prompt positions. Strict resumed 552. Three fixed-history follow-ups required complete reads. At 6,912 tokens the original follow-up took 209 ms of prompt processing and returned 60. Strict took 4,269 ms and correctly returned 109. After processing that prompt under the correct schedule, switching away and returning to the same prompt restored 6,892 tokens and took 178 ms. The latter used the 8 GiB conversation cache. A separate prompt with the same arithmetic returned 115 cold and 109 on stock reuse. Strict retained 115. Reproducing a calculation does not establish that its answer is right.

## Replay

Run the offline comparison from the repository root with Python 3. No weights are needed for this check.

```sh
python3 -ISB tools/tiercel/qwen4_order.py
python3 -ISB tools/tiercel/qwen4_order.py --emit > "$scratch/paired.in"
```

For GPU replay feed the commands to one isolated native stdio worker in order, waiting for READY and then each DONE. Use separate processes for stock and candidate. The fixtures are synthetic token IDs, including one alternative template. There are ten immediate prompts, three fixed follow-ups, three xhigh prefixes and one earlier rendering. Fourteen primers omit 16 IDs. All primers generate one token. Read caps are 12 or eight for xhigh. The short output prefixes measure agreement, not task accuracy.

Use the Qwen4 Q8_0 and BF16 PLE profile on Strix Halo, INT8 KV, MTP spec 3 with minimum p 0.5, 10,240 experts, context 8,192, fixed prefill 4,096, six prompt slots, tail role 846 and zero conversation parking or spill. Use the same profile settings for both workers. Set STRATA_HALO_Q4_ORDERED=cold only on the patched worker. Set STRATA_DUMP_FIRST_LOGITS to a private per-process file prefix for full score checks. Each group has five commands. Compare the first and fourth rows and verify zero initial reuse. Each FP32 dump contains 248,320 values. The reported LP traces are rounded to six decimals. Only four stock cold rows were captured at full precision. The other comparisons against the released cold path use IDs and reported top-five values.

All 17 fresh versus repeat first-score dumps matched byte for byte on the final diagnostic build, covering 4,221,440 FP32 values. Fourteen repeat requests restored a partial checkpoint and three restarted from zero. The same 141 generated IDs matched the original fresh worker.

The original 4,097-token test used two slots and 16,384 context, with saving enabled and disabled in separate fresh processes. Both now match the earlier checkpoint-enabled result, including the incorrect answer 47 instead of 86. Keep that failure visible. No changes were made to the attention kernels. Do not infer safety for image requests, pinning, spill, multi-slot execution or different context bands from these tests.
