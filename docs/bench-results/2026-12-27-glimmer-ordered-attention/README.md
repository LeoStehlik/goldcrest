# The same ledger, two answers · Glimmer attention order on Strix Halo

[Run the release](../../GLIMMER_ORDER.md) · [Reproduce the tests](REPRODUCE.md) · [Check the evidence offline](audit.py)

**27 December 2026 · Skeptikal Strata 2026.12.2-rc.1** · Linux on AMD Strix Halo gfx1151. Development candidate. The published [2026.12.1 preview](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.1) and its trained adapter are unchanged.

**Glimmer gave two answers to the same question.** A fresh read gave 86. Reusing the first 1,601 tokens gave 62. The new `--attention-order whole` mode gave 86 both times. All 34 paired checks passed across single-pass and two-pass Glimmer. It took 104 ms to process the 17 new tokens after a 512-token generated history. The longer tests show why we originally left the mode opt-in.

**Follow-up.** The [second candidate](MEDIUM.md) kept the same answers on the regression inputs and reduced a 100K follow-up from 200 ms to 145 ms for the 17 fresh tokens. The measurements below are from the first candidate.

**v2026.12.2 release.** After the two experiments we made `whole` the default for staged Glimmer text in both workers. The hashes in this study identify the experimental builds. For the public workers see the [release checks](../../GLIMMER_ORDER.md#install) and the [four coding tasks](https://github.com/LeoStehlik/local-llm-coding-bakeoff/blob/main/docs/glimmer-2026122.md). Use `--attention-order auto` to restore the previous order.

## How to get 62 from a ledger worth 86

Three posted changes applied to the RIDGE order. Add 62, replace the quantity with 47, then add 39. Ignore two entries for another order. The prompt listed those changes out of sequence and asked for the final integer. The correct answer was 86.

We gave single-pass Glimmer all 1,617 token IDs at once, then repeated the request with only the final 16 left to process. We held the model weights, token IDs and greedy decoding fixed. The difference was where the worker split the computation.

This was an immediate-answer diagnostic. The fixed reasoning header sent generation straight to an answer. We did not reproduce a Discord failure or measure a coding improvement. The test is useful because a one-number answer makes a changed decision easy to see.

The [previous visit 25 and 41 investigation](https://github.com/LeoStehlik/skeptikal-strata/blob/b31b7f1ac9cb9926c60762b6063ae53a61493a2a/docs/bench-results/2026-12-27-glimmer-t2-tap25/README.md) had already localized an earlier discrepancy to the first newly processed row. We could reproduce the changed scores on a worker that had never restored a saved prefix by feeding it the same split. That made attention arithmetic the next thing to isolate.

## What we changed

The released engine processes a large group of queries by walking the keys in order, updating the running maximum, denominator and weighted output in 16-key steps. For up to 16 queries, it can split the keys into independent pieces and merge their partial answers. Rounding those intermediate results in a different order can move the scores enough to decide a close contest. The KV cache can then faithfully store the consequences.

The new HIP path parallelizes work on individual key tiles and on independent output dimensions. It scans maxima, forms half-precision matrix operands, keeps the denominator and unnormalized output in FP32, and visits each accumulator’s tiles in the original order. Very short inputs and insufficient scratch space fall back to the existing whole-row calculation. The switch applies during prefill, target verification and generation. It uses existing scratch space.

Both modes use Meta’s stock INT4 weights with native W4A8 projections. For two-pass we kept the FP32 adapter from update 150, separate state for both visits and the DFlash-2 tap at visit 41. We kept the normal cache policy in both modes. The harness still supplies the prompt. No history store, routing change, retraining or upstream work was involved.

## Did it fix the answer?

| Measure | Automatic dispatch | Whole order |
| --- | --- | --- |
| Single-pass pairs with identical outputs and stop reasons | 13/17 | 17/17 |
| Two-pass pairs with identical outputs and stop reasons | 16/17 | 17/17 |
| Single-pass ledger questions correct, last 16 IDs fresh | 59/72 | 60/72 |
| Two-pass ledger questions correct, last 16 IDs fresh | 69/72 | 69/72 |
| Fixed two-pass history, returns matching the fresh read | 0/6 | 6/6 |

For the first two rows, each worker handled 34 serial requests. The pairs exercise one, 16 and 17 fresh rows, 2,047 to 2,049 total IDs, 4,097 IDs, speculative versus target-only generation and one follow-up to 513 emitted tokens. The short regression command took about 111 seconds on stock and 158 seconds on two-pass, including initial load. Both candidate executables with the switch omitted also reproduced all 68 original results, including the five mismatches. That negative control guards against silently enabling the new behavior.

On the published immediate-answer seed 12252026, each new worker reproduced its 72 original cold answers, including the incorrect ones. Each arm generated 198 IDs. The stock worker recovered the lost RIDGE answer. Two-pass already got that question right. The padded controls measure consistency only. The table’s first four rows use the published binaries for automatic dispatch. The final row compares the two arithmetic modes on the same instrumented executable.

## The fixed history is the crucial control

Whole order changed what both workers generated when left to write 513 IDs. In single-pass it also changed one padded 2,049-token cold output. Consequently a comparison of the two new follow-ups alone would involve different input histories.

We therefore kept the old 513-ID answer fixed. Its first 512 tokens had entered the cache. With the original 258-token request, that gave 770 committed positions. The last prediction and 16 new IDs made 17 fresh positions in a 787-token request.

We replayed the original 73 verification batches, retaining the rejected candidates in the schedule. They proposed 973 rows including anchors and committed 512. The new path gave the same 512 score vectors when forced to take those tokens one at a time. Twelve independent fresh reads at selected positions agreed with the new scores. The original incremental scores differed from the fresh reads at all twelve positions.

At 770 committed rows the new state matched a fresh read across packed global KV, sliding KV, draft KV and all vocabulary scores. After adding the 17 fresh rows, the old warm answer differed from its own fresh answer at all eight positions. The new warm answer matched the old fresh answer at all eight positions. The new worker matched its own fresh state throughout the reply. The reference point matters. The seven score vectors **after** the reply began and the ending state differed between the old and new implementations, even with those same eight emitted IDs.

## What it cost

| Two-pass path | Process 17 new IDs or replay history | Complete eight-token follow-up | Generate history and finish follow-up |
| --- | --- | --- | --- |
| Released, cached answer differed | 104 ms | 308 ms | 8.594 s |
| Earlier repair, replay 529 IDs | 1,163 ms | 1,268 ms | 9.561 s |
| Whole order, cache 770 positions | 104 ms | 308 ms | 8.661 s |

These are medians over three separate workers per path, rotating the order. The final column takes the median of each pair’s combined wall time. It includes generating the 513 IDs. Free generation changed the trajectory, so this is a workload comparison. The new variant saved about 900 ms against replay and cost about 67 ms relative to the inconsistent result. Its history generation took 7.654 seconds of decoding versus 7.589 on the release.

In the stronger control, the two modes processed the same stored history, schedule and follow-up. Six timings per mode across two starts gave 104.278 ms on automatic and 104.263 ms on whole order. Those times are indistinguishable for practical purposes. They measure input processing. They exclude generating the reply, restoring the captured workload for the experiment and the HTTP layer.

## What happened through HTTP

We ran a seven-request tool sequence on each worker through a separate loopback server at xhigh. A synthetic print catalogue supplied the code for plate 17. Each worker called `lookup_print` with the correct integer. After receiving the result, it reused 2,076 of 2,109 prompt tokens, including 24 generated positions. It returned `DART-4617`. We changed the result in that same history to `ROCK-8517`. Both workers returned the correction after reading the entire prompt again.

We then repeated the lookup and used the corrected code as the first tool result. This time both workers reused 2,076 positions. The two visible answers, completion lengths and finish reasons agreed with fresh controls on both workers. The server check covers what a client could observe. It provides no comparison of hidden token IDs or intermediate scores. This was an isolated HTTP test with synthetic messages.

## Long context

The two-pass worker read 100,088 source tokens, left for a separate 6,144-token job, then returned with one new token. The previous cached result differed from a full read in **all 202,048 next-token scores**. Its winning token still agreed. With whole order, every FP32 score matched the original fresh read. Repeating the request from scratch on the candidate with drafting off reproduced the 17 output IDs, the 16 subsequent score vectors and the final active cache state.

A second probe added a 258-token task and generated 129 IDs. For the 100,491-token follow-up, it compared 17 fresh tokens with rereading 145 on the saved 100,346-token prompt. Both paths agreed on eight IDs, all committed scores and the ending state.

We timed separate, uninstrumented two-pass workers on the same machine. We ran automatic order first, then whole order.

| Operation | Auto | Whole |
| --- | --- | --- |
| Read 100,088 tokens from scratch, one run | 236.90 s | 237.04 s |
| Process the new token, median of three drafted requests | 111.5 ms | 118.9 ms |
| Generate the same 17 IDs with drafting, median of three | 916 ms | 1,114 ms |
| Generate the same 17 IDs without drafting, one run | 1,538 ms | 1,642 ms |

Drafted generation took 21.6% longer on this small sample. Automatic order accepted eight draft tokens per run from 42, 40 and 40 proposals. Whole order accepted seven from 52, 48 and 48. The difference therefore includes work done by the drafter. With drafting switched off, the observed increase was 6.7%. A single pair gives us a reason to investigate. It cannot establish a typical cost.

### What happens when we let the model write the history?

For a final check we used one 100,346-token input and allowed up to 513 generated tokens. This is a numerical stress input. We concatenated two already formatted sequences to exercise a long prompt with a fixed suffix. Both workers used their ordinary two-pass executables. Three runs used drafting. A fourth ran the target alone.

| Observation | Released automatic order | Candidate whole order |
| --- | --- | --- |
| Output | 408 IDs, EOS | 513 IDs, hit the cap |
| Time generating those IDs with drafting, median | 7.712 s | 11.748 s |
| Time generating those IDs without drafting, one run | 38.709 s | 52.650 s |
| Process the next 17 fresh tokens, median with drafting | 200 ms | 200 ms |
| Reprocess all emitted IDs plus 16 extra, median | 1.405 s | 1.781 s |
| Eight-ID returns identical to the rebuild | 4/4 | 4/4 |

The two generated histories first diverged after three identical IDs. Each mode reproduced its own entire history with drafting on and off, and each matched its own rebuild on this workload. Automatic dispatch can succeed on a different history even after failing six times on the fixed 512-token one.

**This is the strongest argument for leaving the switch opt-in.** Given the same allowance, the previous release reached EOS and the new mode ran out of room. The history-generation times include different amounts of work. We cannot infer a general speed ratio or say which response was better. A correct cache does not guarantee a completed answer.

On the candidate, the 100,875-token follow-up reused 100,858 positions. The other path reused the 100,346-token prompt and processed 529 tokens. The complete eight-token follow-up took a median **572 ms with live reuse versus 2,155 ms with the reread**. The sub-150 ms target held on the shorter 787-token request. It did not extend to 100K.

The two workers reported the same 1,106 MiB session allocation at 131,072 context tokens. Both had four parking slots and a 4,096 MiB cache budget. Device-wide GTT usage sampled after the requests topped out at 49,536 MiB in both runs. The highest post-request process RSS samples were 921.8 and 921.7 MiB. Those samples exclude transient peaks during a request and cannot isolate the worker’s share of device memory.

## Was DFlash-2 responsible?

On the 258-token prompt, each worker reproduced all 513 of its generated IDs with drafting disabled. To force a rejection we changed a candidate in the middle of a normally accepted proposal before verification. We tested 258 and 4,097 input IDs on each worker in fresh processes, with the drafter on, off and deliberately disturbed.

All four comparisons matched 64 output IDs, 63 intermediate vocabulary vectors and the final active state. At least eight speculative rows had been written past the accepted cursor in each forced case. They did not enter the committed result. This evidence supports retaining DFlash-2 and visit 41. It covers greedy text in these cases. There is no claim about every possible proposal, hardware platform or sampling mode.

## What carried over to the Qwen workers

Qwen4 and corrected two-pass Flash-Next received the same 4,097 Qwen token IDs. We ran the installed Qwen4 R2.1 and Flash-Next R2 binaries in isolated processes with a 16K context. The Qwen4 executable is byte-identical to the R2.2 download. Only one worker ran at a time. We deliberately constrained Flash-Next’s expert cache to 4,096 for the lab after an earlier run hit the memory guard. These are diagnostic results, with no speed comparison.

| Fresh rows left | Qwen4 with MTP | Qwen4 without MTP | Qwen4 without MTP and short reads disabled |
| --- | --- | --- | --- |
| 16 | 47 | 47 | 86 |
| 17 | 86 | 86 | 86 |
| 129 | 86 | 86 | 86 |

This was a separate prompt with the same RIDGE arithmetic. The first two controls used an eight-token allowance. Reversing the 16 and 17 cases and lifting the allowance to 48 reproduced the split without MTP. With 48 tokens and `--short-read 0` all three cached reads returned 86. Fresh Qwen4 reads hit the limit without a numeric result, so the reference answer comes from the ledger. First-token scores still differed from the fresh run. The no-MTP tests kept suffix drafting available. The first score vector and first digit already disagreed before any draft could be accepted.

Flash-Next returned the same five IDs on five reads, including two fresh controls, while the scores changed across splits. We did not grade those IDs as a correct number. No changes were made to either Qwen worker. These results justify testing the same boundary. They do not establish that the models share a cause.

### Can Qwen4 fail without restoring anything?

Yes. We started a fresh Qwen4 process per request. Each saw the same 4,097 tokens and had a 48-token allowance. No process had any earlier state to restore. The normal chat turn marker occurred at position 4,090. We left that cut active and requested an extra cut in the input, using the existing `pin` option. With no MTP and ordinary short reads, the first scores and output IDs matched the earlier cached runs byte for byte.

| Extra cut | First digit | Score for 8 minus score for 4 | Final integer | With short reads disabled |
| --- | --- | --- | --- | --- |
| 4,080 | 8 | +2.338 | 86 | No integer by token 48 |
| 4,081 | 4 | −0.433 | 47 | 86 |

This changes the diagnosis. Restoring a saved conversation is unnecessary to cause the 86 to 47 change. The same issue can arise entirely within the first request. Turning off short reads helped one case and broke another. The Qwen launch profile remains unchanged.

We then turned off both the automatic turn cut and suffix drafting. Five new processes handled five first requests. The unsplit control processed 4,096 rows in one batch, then the final input ID. It reached the 48-token cap. With the cut at 4,080 the worker processed another 16 rows through its short reader, then that last ID, and returned **86**. With the cut at 4,081 the short reader processed 15 rows, followed by the last ID, and returned **47**. Across these controls, each first-score vector and output matched its corresponding earlier run exactly. This rules out the header split, drafting and restoration as necessary causes on this input.

With `--short-read 0` and the automatic turn cut removed, both splits returned 86. They still produced different first scores. For example, the score for 8 minus the score for 4 was +1.501 at the earlier cut and +1.649 at the later one. Disabling short reads masks the visible symptom here. It cannot guarantee the same arithmetic. This isolates an execution boundary. It does not identify a particular faulty Qwen kernel.

### Does the newer Flash-Next build behave differently?

We replaced just the Flash-Next R2 executable with R2.2, keeping the corrected two-pass adapter, prompt and profile. R2.2 reproduced all five first-score vectors and all five output sequences from R2, split by split. Each build returned the same five IDs across all five reads. The scores still varied with the split on both builds.

## First candidate and reproducibility

On Linux with a Ryzen AI Max+ 395, Radeon 8060S, 128 GB unified memory and ROCm 7.14.1, the native and two-pass builds each passed all 14 Glimmer CTests. In each build, `muse.attention_order` compared 60,719,104 FP32 values across 295 splits with zero differing values. This includes a depth of 262,144, ring wrap, deliberately poisoned unused inputs and the scratch-space fallback. The end-to-end runs used a maximum context of 131,072. No 262K end-to-end result is claimed.

The clean builds reproduced both measured binaries. The engine is `27fc6ffe2666bcdbf0fe947b776d185b86ff8d6d`.

| File | SHA-256 |
| --- | --- |
| Single-pass worker | `534bd11bb405294a6536ab239982de8912ea793ed4c15b18eb1cd89164c5a0c9` |
| Two-pass worker | `34dba660fe8b8037d4fac5b4db5676c0d0bfa908e4428cdb89d0d1ae47a16f2f` |
| Existing adapter | `1e30a760d3b4937a623d75713c6cdb13f6b8e2b89d411e03d21c69abf12ea411` |

The first candidate tested greedy text on gfx1151 and required an explicit flag for whole order. The launcher rejects it with vision or prompt lookup. We made no change to Glimmer’s weights, draft tap, KV layout, or the two-pass adapter. Other hardware, other compilers, concurrent traffic, sampling and the effects on real coding tasks remain unmeasured.

## Next experiment

Profile the long-context decode cost with the same fixed IDs and draft schedule. Keep the 34 pairs of regression checks when changing the fast path. For Qwen4, isolate the short-reader arithmetic without changing MTP and verify the first new scores, including at the native 4,096-row prefill boundary.

[Public baseline and probes](https://github.com/LeoStehlik/skeptikal-strata/blob/b31b7f1ac9cb9926c60762b6063ae53a61493a2a/docs/bench-results/2026-12-27-glimmer-t2-tap25/README.md)
