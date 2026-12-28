# Qwen4 prompt order on gfx1151

**[2026.12.3 preview](../../QWEN4_ORDER.md)** · [17 release pairs](release.json) · [10 additional inputs](release-variation.json) · [RAM returns](parked.json)

The lab notes below predate the final worker. Use the preview launcher for the release. The diagnostic patch and lab variables apply only to the experiments.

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

## Latency follow-up on 28 December

The first target was a median repeat prefill of 100 ms while reproducing the released fresh calculation. No tested candidate met it. The strict arm here uses the earlier instrumented run (835.7 ms). The earlier timing-only number was 850.8 ms. All rows below except the final timing control include first-score capture.

| Worker | Median repeat | ID matches | Top-five trace matches | First score vector matches | All 17 primers and repeats |
| --- | ---: | ---: | ---: | ---: | ---: |
| Released | 157.4 ms | 10 | 0 | 0 | 20.88 s |
| Strict | 835.7 ms | 17 | 17 | 17 | 32.14 s |
| Aligned, minimum 160 rows | 251.2 ms | 17 | 17 | 17 | 27.63 s |
| Narrow, custom down projection | 156.3 ms | 17 | 17 | 17 | 25.15 s |
| Narrow, padded projection | 149.3 ms | 17 | 17 | 17 | 24.84 s |
| Padded without score file I/O | 148.9 ms | 17 | 17 | N/A | 24.92 s |

The reference is the released worker's fresh run for each of the 17 matched prompts. The new capture covers all 17 full first-token FP32 score vectors, including the three fixed follow-ups. Later steps compare the emitted top five and IDs, 141 IDs in total. The instrumented narrow custom projection bypassed the normal per-shape check in the isolated lab. That bypass is excluded from the patch. The padded worker uses the library projection on the narrow shapes.

The 14 ordinary appends replayed 24 to 39 rows from a boundary aligned to the recurrent scan's 16-row grid. When the original turn cut changed, the worker reread the entire prompt. That happened three times. Those reads took 807.6, 1205.2 and 781.0 ms. Cold prefill median rose from 980.3 to 1182.0 ms. The padded arm retains temporary FP16 copies of padded Q8 dense weights with a 6 GiB limit and a 20 GiB free memory check before allocation. The worker did not reserve the entire limit. This comparison measures worker prefill, including the extra cost of preparing a reuse point. It excludes generation and client transport.

### Reproducing the experiments

Use the earlier replay procedure. The default engine has no new behaviour. For the integrated lab schedule use STRATA_HALO_Q4_ORDERED=tile-lab, 4096-row batches and no conversation parking. The split is restricted to the first 4096 tokens. The checkpoint carries the previous turn geometry. Reject a changed cut, a narrow remainder or an unmarked state. Do not mix the resulting checkpoints with the strict arm. Matching a finite set does not prove that the two shapes give identical scores on every input.

The narrower research variant is kept separately as [narrow-lab.patch](narrow-lab.patch). It targets an isolated build of this worktree. The tests used the corresponding pinned engine with diagnostic hooks. The patch excludes the probes, the rejected small-wave variant and the unchecked custom projection. The patch has been checked for applicability. It has not been rebenchmarked as a clean rebuild. It changes short-batch arithmetic and the weight cache. Do not use it as a general worker or on unrelated models. Use the same Qwen4 profile and the following environment for the padded variant only.

```sh
export STRATA_HALO_Q4_ORDERED=tile-lab STRATA_I8_FEWROWS=1
export Q4LAB_PAD=96 Q4LAB_DPAD=1 Q4LAB_PLE=1 Q4LAB_SMALL=1
export Q4LAB_KEEP=1 Q4LAB_SCAN=1 Q4LAB_TILED=1
```

A short suffix can cross several numerical boundaries. The grouped expert path rounds its input scales to FP16 while the longer INT8 path uses FP32 scales. Below 64 rows the recurrent calculation can switch to a different scan. The lab variant also keeps the wide-batch projection order for the router, PLE and hyper-connections. Added rows are scratch for independent matrix products only. Real token counts still determine attention and recurrent state.

The padded and pilot workers both matched all ten additional first-score vectors. The released worker matched six first IDs and zero full vectors. Padded repeat median was 149.9 ms and all ten primer and repeat pairs took 12.86 seconds versus 12.01 on the release. The additional ten inputs use varied synthetic fillers with 1 to 79 appended IDs. They test one output token each. See [inputs](variation-inputs.json) and [results](variation.json). The 160-row pilot on these inputs used the exploratory split driver before integration. To check the recorded [main comparison](latency.json), run `python3 tools/tiercel/qwen4_latency.py` from the repository root.
