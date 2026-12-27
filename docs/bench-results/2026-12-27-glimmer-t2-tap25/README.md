# Glimmer two-pass on Strix Halo · Which visit should feed the drafter?

27 December 2026 · [Skeptikal Strata v2026.12.1](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.1) · Linux HIP, gfx1151

**Keep the second visit, 41.** Moving one DFlash-2 input to visit 25 changed 116 of 300 proposed sequences. The two versions still agreed on how many tokens the target could use in 285 of the 300 comparisons. Both timings and acceptance were too close to justify a change.

The more useful finding came from the cache check. We restored a 100,088-token prefix after an unrelated request and edited the next token. The live state we inspected came back exactly. All 17 continuation IDs agreed with a cold read. Yet every one of the 202,048 next-token scores differed. [Matching the last prefill batch](#the-first-edited-token) restored exact agreement.

[Repeat the checks](REPRODUCE.md) · [Measurements](records/) · [Offline verifier](audit.py) · [Original question and Federico Marras’s reply](https://github.com/Niko1221/Strata/issues/11939#issuecomment-8121003056)

## One physical layer, two visits

Glimmer has 52 layers. [Our adapter](../../GLIMMER_T2.md#how-the-second-pass-works) runs layers 18 through 33 twice. That makes 68 visits and two different residuals at layer 25. DFlash uses five intermediate features to propose future tokens. Only the middle feature comes from a repeated layer.

All indices here start at zero. Upstream calls this [layer 26](https://github.com/Niko1221/Strata/blob/464a7bde8c67caf98a65a971fa8bc9856720941c/engine/src/glimmer/glimmer_model.hpp#L892-L896). The five pairs below show exactly which residual each build supplied.

| Build | (physical layer, visit) |
| --- | --- |
| [Released T2](https://github.com/LeoStehlik/skeptikal-strata/blob/3d17bc21294ac3104c7c3025eb6c87f2c7accb95/engine/src/muse_glimmer/main.cpp#L124-L128) | (1,1) (13,13) **(25,41)** (37,53) (49,65) |
| [First-visit experiment](first.patch) | (1,1) (13,13) **(25,25)** (37,53) (49,65) |

## What the target could use

We took the published target-only greedy outputs for three synthetic prompts. At every eighth generated anchor with 15 more tokens available, we asked the drafter for 15 candidates in sequence. The target continued independently. We counted consecutive matches up to the first wrong candidate and checked the prefix hash at each position. The windows overlap. These are three prompts sampled at 300 positions.

| Prompt | Positions | Consecutive matches summed, 25 | Consecutive matches summed, 41 |
| --- | ---: | ---: | ---: |
| Dispatch | 15 | 136 | 136 |
| Review grouping | 159 | 953 | 962 |
| Python gaps | 126 | 993 | 991 |
| **Total** | **300** | **2,082** | **2,089** |

Visit 25 won **8** positions, visit 41 won **7**, and **285** tied. The mean useful lengths were **6.940** and **6.963**. Each matched all 15 proposals at 82 positions. The first proposed token matched at 263 and 264 positions respectively. Mean first-token confidence within the draft candidate set was 0.89048 and 0.89116.

## Does changing the visit save time?

We timed workers without diagnostic hooks. Four fresh processes each saw the same warm-up and three short jobs, in build order 41, 25, 25, 41. Each produced the same 2,427 IDs and stop reasons as the [published target-only reference](../../glimmer-t2/systems.json). The review reached its 1,280-token limit in every run. Matching that incomplete result says nothing about whether the review was right.

| DFlash input | Accepted / offered per triplet | Decode times for the two repeats | Pooled decode | Mean wall time for all three jobs |
| --- | ---: | ---: | ---: | ---: |
| Released visit 41 | 1,960 / 5,287 (37.07%) | 48.2450 s, 48.5822 s | 50.13 tok/s | 52.9065 s |
| First visit 25 | 1,963 / 5,309 (36.98%) | 48.2077 s, 48.3598 s | 50.27 tok/s | 52.8039 s |

The mean wall-time difference was **0.103 s**. Each build varied more than that between its own repeats. Two runs per build on one machine cannot settle a difference this small.

The real decoder [adapts how many tokens it offers](https://github.com/LeoStehlik/skeptikal-strata/blob/3d17bc21294ac3104c7c3025eb6c87f2c7accb95/engine/src/muse_glimmer/decode.hpp#L43-L92). That makes the offer counts different from the fixed-prefix experiment. The release log also ran a 100K prompt, an unrelated task and a return before the three short jobs. Its visit 41 total was 1,960 / 5,163. We kept both arms of the new timing comparison on the same shorter history.

## The first edited token

For the released tap we saved a prefix, extended it with suffix A and ran an unrelated 6,144-token input. This filled the physical sliding ring. We then restored the saved prefix and supplied a different token B. We compared it with a new worker reading that exact edited input from scratch.

* The physical ring holds 6,144 positions. The live attention window is 2,048 rows. We read those rows in logical order straight from GPU memory, separately for keys and values at visits 25 and 41 and at draft layer 0. We also compared the entire next-token score vector.
* Before B, every measured buffer matched the saved prefix at all four lengths. A versus B changed just the final live row in each of the six KV buffers. This control would have caught an accidental reuse of A.
* The 100K case reproduced the original retrieval answer. We used its expected first token as B and checked the remaining 17 generated tokens against the published answer.

| Reused prefix | Final rows in ordinary cold read / after restore | Different FP32 scores | Largest absolute difference | Same output IDs |
| ---: | ---: | ---: | ---: | ---: |
| [6,143](records/edit-41-6143.json) | 2,048 / 1 | 202,048 | 2.42069 | 16/16 |
| [6,144](records/edit-41-6144.json) | 1 / 1 | 0 | 0 | 16/16 |
| [6,145](records/edit-41-6145.json) | 2 / 1 | 0 | 0 | 16/16 |
| [100,088](records/edit-41-100088.json) | 1,785 / 1 | 202,048 | 1.91447 | 17/17 |

At 6,143 and 100,088, just the newly computed row differed in the sampled KV buffers. In both cases we ran a third worker with **no cache** and the same split immediately before B. It reproduced every measured KV value, every score and every generated token from the restored run. At 100K the gap between the two best tokens was 12.743 in the ordinary cold read and 13.247 with the one-row tail. The winner stayed the same.

For a cache regression test we would run both controls. The matched split isolates the effect of restoring a prefix. The ordinary cold read measures the difference a client can encounter.

## Narrowing down the score difference

We held the complete token sequence constant and disabled caching. We varied the last prefill batch on the three short jobs and the 6,144-token edge input. We repeated this with [the adapter off](records/shape-stock.json) and [the adapter on](records/shape-t2.json). In the single-pass control, indices 25 and 41 denote **different physical layers**.

| Final rows | Matches against ordinary cold, all sampled KV and scores | Same 16 generated IDs |
| --- | ---: | ---: |
| 1 | 0/8 | 8/8 |
| 16 | 0/8 | 8/8 |
| 17 | 8/8 | 8/8 |

The unmodified [stock](records/release-stock.json) and [T2](records/release-t2.json) release executables also gave the same 16 IDs in each full versus live-prefix-plus-one comparison. These short continuations establish agreement on the tested IDs only.

The change at 16/17 coincides with several dispatch decisions. One clue was where the KV differences started. For the 258-token and 263-token prompts, moving 16 rows to the small-batch path changed only the last two and seven rows respectively in the target buffers. Both start at zero-based position 256. The [HIP attention code](../../../engine/src/muse_glimmer/gfx1151-stage.patch) processes up to 16 rows by combining partial results over groups of keys. Our build uses [256 keys per group](../../../engine/src/muse_glimmer/gfx1151-segments.patch). Larger batches use a single pass over keys for each query.

We built two [prefill-only controls](build_controls.py). The first computed attention output quantisation separately, keeping the small-batch attention algorithm. The second left that setting alone and also selected the existing large-batch attention algorithm for short inputs. The projection paths, weights and input sequences stayed fixed. Both controls reproduced the original ordinary read on every prompt.

| Short-tail calculation | Stock exact vs ordinary | T2 exact vs ordinary |
| --- | ---: | ---: |
| Split attention, separate quantisation | [0/8](records/separate-stock.json) | [0/8](records/separate-t2.json) |
| Whole attention, separate quantisation | [8/8](records/whole-stock.json) | [8/8](records/whole-t2.json) |

Each column covers four prompts with both 1 and 16 final rows. The first control matched the original small-batch outputs in all 16 cases. Changing the attention calculation alone between the two controls brought all 16 back to the full-read reference. The effect exists in both workers. The experiment isolates the choice of attention path, but it does not identify a particular floating-point operation or establish which grouping gives better answers.

Finally we [repeated the 100,088-token restore with whole attention](records/whole-long.json). We ran the original prefix, A, the unrelated 6,144 tokens and B in that order. On the first fresh row the number of differing scores against the ordinary cold read fell from **202,048 to zero**. Both visits’ live K and V and the first draft layer’s live K and V matched exactly too. This last control stopped after prefill. We did not change the release or measure the cost of using this path for decoding.

## What survives a forced rejection?

[Visit 41 trace](records/reject-41.json) · [Visit 25 trace](records/reject-25.json) · [Verify and commit code](https://github.com/LeoStehlik/skeptikal-strata/blob/3d17bc21294ac3104c7c3025eb6c87f2c7accb95/engine/src/muse_glimmer/decode.hpp#L89-L119)

At position 1,612 the unmodified decoder accepted 13 of 15 proposals. We changed proposal 8 to a different valid token before verification. Both visits behaved the same way.

1. Verification wrote the anchor and 15 candidates, reaching an exclusive high-water mark of 1,628.
2. The worker committed the anchor and seven good tokens. The next free position was 1,620. The target's replacement for proposal 8 was pending at that position.
3. The next step consumed the replacement once. All measured live KV rows and logits matched a separate, one-token-at-a-time target replay at position 1,620 and after verifying the next anchor. All 131 output IDs matched too.

The two-token limit control illustrates why the counters matter. The worker emitted two IDs and accepted one proposal, but the committed position advanced by just one. That last accepted token ended generation before it entered the stored prefix.

## Decision

Keep the published adapter, visit mapping and worker. These checks cover one HIP machine, greedy text generation and one forced rejection per tap. They do not measure other backends, sampling, image inputs or general answer quality. For a port, log the physical layer and visit together, preserve the prefill split in the reference run and record the pending token separately from the commit cursor.

Thanks to [Federico Marras](https://github.com/Niko1221/Strata/issues/11939#issuecomment-8121003056) for the controls. Leo Stehlik and Francis Goldfinch (Codex) collaborated on this study for Skeptikal Techie on a single Strix Halo.
