# Glimmer at 100K · 17 new tokens in 145 ms

[Operator guide](../../GLIMMER_ORDER.md) · [Original experiment](README.md) · [Verify the measurements](medium.py)

**Skeptikal Strata 2026.12.2-rc.2 · 27 December 2026** · Linux gfx1151. Both RC.2 workers started with `auto`. The [v2026.12.2 release](../../GLIMMER_ORDER.md) defaults to `whole` on staged text. This study uses `--attention-order whole` and the unchanged two-pass adapter from v2026.12.1.

## Where the extra time went

The first candidate fixed an error on a ledger question when only 16 tokens remained to read. It used the same arithmetic for larger reads, but went back to a scan optimized for much bigger batches at 17 rows. A reply’s last prediction is still pending when the next prompt arrives. Appending a 16-token suffix after that prediction gives the worker **17 new rows**, exactly where this transition hurt.

With 100,858 positions already processed, the second candidate took **145.110 ms** to read the next 17. The first took 199.677 ms. The change cut input processing time by 27.3% on this return and time for the complete eight-token continuation by 9.3%.

| Two-pass, drafted, same history | First candidate | Second candidate |
| --- | ---: | ---: |
| 17 fresh tokens | 199.677 ms | 145.110 ms |
| Complete eight-token continuation | 571.883 ms | 518.763 ms |
| Reprocess 529 tokens from the earlier saved prompt | 1,780.614 ms | 1,781.230 ms |
| Complete continuation with the reread | 2,155.394 ms | 2,154.454 ms |
| Decode the previous 513 tokens | 11,747.697 ms | 11,655.688 ms |

These are medians of three drafted runs per worker in one process per candidate. We measured the first candidate earlier on the same machine. Each started with the same 100,346-token input. Both produced identical token IDs and finish reasons and accepted the same number of proposals from the same number offered in each corresponding run. With drafting off, both again produced the same 513 IDs and the same eight reply IDs. The 17-token read took 200.642 and 145.123 ms respectively in that single pair. We did not establish a general generation speedup.

The 513-token generation **hit the cap**. Released automatic order had reached EOS after 408 tokens on the same starting input. The change between candidates preserves the first candidate’s trajectory here. It cannot restore the public worker’s old answer. See the [original long-context comparison](README.md#long-context).

## The change

An eight-wave block computes scores for eight query rows at a time. At 1,024 previous positions or more, the opt-in worker now permits a third iteration for 17–24 rows. It retains the original large-prefill order of 16-key updates. The worker caps the score array within each strip at 12 MiB. Other data in that scratch buffer includes expanded values, maxima and running sums. Where there is enough spare space after sizing the strip, it aligns tile data to 256 bytes. The buffer comes from the existing allocation. A short workspace falls back to the original unsplit calculation. The automatic path keeps its original dispatch.

One global attention layer at position 100,858 took the following times in the **same second-candidate binary**. Each row uses the median of eight HIP event measurements after four warm-up pairs. We alternate which path runs first.

| Rows | Automatic | Ordered | What the worker does |
| ---: | ---: | ---: | --- |
| 1 | 0.365 ms | 0.800 ms | Ordered carries cost more for one row |
| 16 | 1.699 ms | 2.254 ms | Only automatic can merge independently rounded segments |
| 17 | 5.534 ms | 2.318 ms | Ordered can reuse the tile across three groups of queries |
| 24 | 5.595 ms | 3.289 ms | Last width eligible for this optimization |
| 25 | 5.498 ms | 5.499 ms | Both take the original large-prefill path |

These timings are for the attention call on synthetic device buffers. The experiment keeps the automatic kernel’s usual choice of reduction order. We test numerical equality between the ordered path and its own unsplit reference. Automatic and ordered may differ on small reads. At 17 rows and above the reference uses the original large-prefill arithmetic. A [separate rebuild and repeat](records/medium-repeat.tsv) put the 17-row comparison at 5.543 and 2.295 ms. The isolated timing differences cannot be multiplied by the number of layers to predict total model time.

## Evidence and bounds

* The [single-pass](records/medium-stock-quick.json) and [two-pass](records/medium-t2-quick.json) checks each exercise 17 paired requests. We compare all 68 input and output digests, finish reasons, termination causes, draft counts and fresh and reused token counts with the respective first candidate’s records.
* The [two-pass long workload](records/medium-long.json) compares four generations, four live continuations and four rebuilds with the [first run](records/long-workload.json). The end-to-end context limit was 131,072. Device-wide GTT usage sampled between requests reached 49,536 MiB in both runs. The workers reported the same 1,159,725,056 bytes of session allocation.
* The two clean builds passed [14 GPU tests each](records/medium-build.json). Each ordered-attention test covered 609 splits and compared 86,630,400 FP32 values bit for bit with the original unsplit reference. It checks both global and windowed attention, the 1,024-position cutoff, lengths 17 through 25, ring wrap, stale values, exact capacity and one float below it. The largest kernel test reaches 262,144 positions.
* The [length sweep](records/medium-sweep.tsv) contains 5,040 timings across 15 request widths, seven starting positions, both cache formats and two dispatch choices. Each case checks the ordered output against an unsplit calculation before timing. A depth of 100K is a stress case. These are isolated greedy text runs on one Strix Halo machine.

## Reproduce

Run `python3 -ISB docs/bench-results/2026-12-27-glimmer-ordered-attention/audit.py` at the repository root or in the extracted runtime. It reads both studies and verifies the worker identities. The [full procedure](REPRODUCE.md) includes the prerequisites for running the models. Use the same compiler, sources and weights for comparisons. For the sweep alone, start at the repository root after setting the ROCm environment.

```bash
study=docs/bench-results/2026-12-27-glimmer-ordered-attention
tmp=$(mktemp -d)
bash "$study/diagnostics/lengths.sh" "$tmp/lengths"
"$tmp/lengths/build/src/muse_glimmer/muse_length_sweep" > "$tmp/sweep.tsv"
wc -l "$tmp/sweep.tsv"
```

The columns are mode, starting position, window, row count, packed flag, repetition from zero and elapsed milliseconds. No weights are required for the sweep. The [driver](diagnostics/lengths.cpp) links the same HIP implementation as the worker.

| Identity | Value |
| --- | --- |
| Engine source | `ac03d096d8387d3eee6e0e89983128936fa26ca8` |
| Single-pass worker SHA-256 | `ab1a7cc8a7588505d5d8693457eb7008febc1b59d550403ba19570c80379ceb2` |
| Two-pass worker SHA-256 | `1921458e1077fc8af36312627368fbd1b3f8d1e9cc4101d95bac3371ab112be9` |

**Decision.** Keep `whole` opt-in. The 17-row cost came down on the exact workload that motivated this change. Single-row decode still deserves attention, and the same model can generate a different answer when every step follows large-prefill arithmetic.
