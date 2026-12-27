# Reproduce the attention-order checks

**Quickest check.** In this repository or the unpacked runtime, run the following from the root with Python 3.12. This reads the archived results without a GPU, network, model or API key.

```bash
study=docs/bench-results/2026-12-27-glimmer-ordered-attention
(cd "$study" && sha256sum --strict --quiet -c SHA256SUMS)
python3 -ISB "$study/audit.py"
```

The audit compares individual prompt hashes, output hashes, stop reasons and exact reuse counts. It joins the cached questions to the existing `docs/glimmer-t2/ledger.jsonl` by seed, question and arm. It compares the committed score hashes and three active cache sections, then recalculates the timings. The captures do not include private conversations, generated reasoning, model weights or raw KV tensors. The per-element difference counts come from the original arrays. The digests tell you which buffers match. To recalculate individual floating-point differences, run the probes.

## Build the workers

We used one Ryzen AI Max+ 395 with Radeon 8060S (gfx1151), 128 GB unified memory, Ubuntu 26.04, ROCm 7.14.1 and Python 3.12.16. Use a full checkout with the v2026.12.1 tag and the older source revision `da0bdd2502ae83270b1314d207655244cebfbfae`. The 100K prompt reads that fixed source tree. The first engine revision is `27fc6ffe2666bcdbf0fe947b776d185b86ff8d6d`. The [second candidate](MEDIUM.md) uses `ac03d096d8387d3eee6e0e89983128936fa26ca8`. The instructions build the version in the current checkout. To rebuild the first candidate with its original packaging pins, use a separate checkout at `af164ead62d9a72c6838ef03aa9d82f9ee3afe8b`.

Set absolute paths. `MODELS` contains the two Meta directories, `INT4` and `INT4-assistant`. `T2` is the unpacked v2026.12.1 adapter directory. The update 150 FP32 adapter is unchanged. For the worker and sidecar setup, see [the operator guide](../../GLIMMER_ORDER.md).

```bash
set -euo pipefail
export ROCM_PATH="${ROCM_PATH:?set the ROCm root}"
export PATH="$ROCM_PATH/llvm/bin:$ROCM_PATH/bin:$PATH"
export HIP_PATH="$ROCM_PATH" OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="$ROCM_PATH/lib:$ROCM_PATH/lib/rocm_sysdeps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MODELS="${MODELS:?set the local model root}"
export ADAPTER="${T2:?set the adapter directory}/adapter.safetensors"
export MUSE_SOURCES="${MUSE_SOURCES:-$PWD/build-glimmer-sources}"
for variant in stock t2; do
    loop=OFF
    if [[ $variant == t2 ]]; then loop=ON; fi
    dir="$PWD/build-order-$variant"
    cmake -S engine -B "$dir" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" \
        -DCMAKE_HIP_FLAGS="--rocm-path=$ROCM_PATH" -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
        -DSTRATA_MUSE_GLIMMER=ON -DSTRATA_MUSE_LOOP_EXPERIMENT="$loop" \
        -DSTRATA_MUSE_GFX1151_PREFILL=ON -DSTRATA_MUSE_GFX1151_STAGE=ON \
        -DSTRATA_MUSE_GFX1151_WAVE=ON -DSTRATA_MUSE_GFX1151_TAIL=ON \
        -DSTRATA_MUSE_SOURCES="$MUSE_SOURCES" -DBUILD_TESTING=ON
    cmake --build "$dir" -j 4
    ctest --test-dir "$dir" -R '^muse\.' --no-tests=error --timeout 120 --output-on-failure
done
```

Check the CTest log for skips. `muse.attention_order` must actually run. It compares tails of 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 128, 257, 1,024 and 2,048 rows where the reference is long enough. Other cases include poisoned future values, limited scratch and a window over a ring wrap. `muse.cache_decode` uses a tiny model and saves a 280-token prefix, varies the final read and commits only 1, 7, 15 or 16 proposal rows. The large-read reference and the new small-row kernel are separate implementations.

## Run the short gate with real weights

Use a virtual environment with `terminal/requirements.txt`. Run one worker at a time. Each command needs a new report path.

```bash
check=tools/tiercel/glimmer_order_check.py
python3 -B "$check" --weights "$MODELS" --report stock.json \
    --exe build-order-stock/strata-muse-glimmer
python3 -B "$check" --weights "$MODELS" --report t2.json \
    --exe build-order-t2/strata-muse-glimmer-loop --loop-adapter "$ADAPTER"
```

With the v2026.12.2 checker, use no order switch for the new default. Add `--attention-order whole` for RC.1 or RC.2 workers. To reproduce the negative controls, use new report names and add `--default-control` for original v2026.12.1 workers or `--attention-order auto` for v2026.12.2. The exit code must be nonzero if any pair differs. Check the report for the mismatches and for all 34 completed requests. A missing executable, failed load or truncated run is an error.

The ID digest is SHA-256 over unsigned 32-bit little-endian IDs. The 1,617-token case is `changes-04` from the direct-answer seed 12252026. The four padded lengths are stress tests only. The tool-result tasks use the release generator and tokenizer. For every other ledger item we cleared state, submitted all but 16 IDs for prefill, then submitted the full sequence with the 48-token direct allowance. Only the last 16 tokens may be fresh. Correctness requires a complete exact answer including end of sequence. The prompt template has a fixed date and an immediate-answer header.

## Inspect each committed row

This optional step runs two purpose-built probes. Keep the output directory private. It contains token IDs, snapshots and answers. The test-only source changes go into disposable copies. They never enter either packaged worker.

```bash
study=docs/bench-results/2026-12-27-glimmer-ordered-attention
scratch=$(mktemp -d)
python3 -B -c 'import numpy, regex'
bash "$study/diagnostics/prepare.sh" "$scratch/proof"
(
    cd "$scratch/proof"
    unset TEST_OUT
    python3 -B verify.py history reject
    python3 -B verify.py long
)
```

`prepare.sh` reuses the visit study’s probe and fixed prompts. It adds score and KV digests plus a way to force an already captured schedule. The older engine first has to reproduce the **original 513-ID digest**. A different sequence is a failed control. The first 512 IDs have been committed. The final prediction is input to the follow-up. The experiment replays all 73 verification batches, including unaccepted proposals, and then uses 512 single-row steps. The test checks a separate fresh read after 1, 15, 16, 17, 127, 128, 129, 255, 256, 257, 511 and 512 IDs.

For the rejection check, each arm starts its own process. That prevents earlier acceptance statistics from influencing the width chosen for the next draft. The control identifies the first accepted midpoint in a non-terminal proposal of at least five tokens. We change that candidate before verification. A pass requires the expected last accepted position, pending correction, next cursor and correct handling of stale rows. The probe checks the complete score vectors after each commit and active state at completion. The two-pass run also checks selected rows at the correction and just after it.

The long case is optional because it reads more than 100,000 tokens twice. It leaves for an unrelated 6,144-token job between the 100,088-token read and the one-row edit. The second control generates 129 tokens after a 258-token addition to the 100,088-token source. It compares a 17-token follow-up with 145 fresh tokens on the same saved prompt. These are sequential operations within one worker.

## Check the user-facing result

Use the unpacked v2026.12.2 release and a new path. For RC.1 or RC.2 remove `--worker-default` so the launcher explicitly requests `whole`. This starts one server at a time on an unused loopback port, using a temporary local key. It sends a generated catalogue request, supplies one of two tool responses, then compares it to a fresh request. The script checks visible answers and counts. Keep its temporary server logs private.

```bash
python3 -B "$study/diagnostics/tool_result.py" "$CANDIDATE" "$scratch/http" --worker-default
```

For the optional longer timing check, use the unmodified executables from the unpacked candidate and the original release. This expects `MODELS` and `ADAPTER` as above. It shares the helper and ID files prepared for the row-by-row checks. To prepare them without compiling the probes first, set `PREPARE_ONLY=1` on the `prepare.sh` invocation.

```bash
(
    cd "$scratch/proof"
    python3 -B workload.py "$CANDIDATE/bin/strata-muse-glimmer-loop" \
        "$ORIGINAL/bin/strata-muse-glimmer-loop" "$scratch/workload"
)
```

The timing script submits one 100,346-token prompt to each worker. It generates up to 513 IDs four times, three with drafting and once without. After each completion it compares the live continuation against a second request started at the saved prompt. The second request rereads the generated IDs and a 16-ID suffix. Both workers receive the same input for their first generation. When that generation differs across workers, their later inputs also differ. Compare each worker to its own rebuild. Check `reused` and `fresh` as well as output hashes. Timings are local observations, with no speed assertions.

## Check Qwen separately

The Qwen comparison has a separate tokenizer and template. Use an isolated worker with the same Qwen input on all reads. `qwen_requests.py` emits the full worker protocol for one arm. It never opens a socket or starts an engine. The optional split arm requires a new process for each cut.

```bash
python3 -ISB "$study/diagnostics/qwen_requests.py" q4target2 > "$scratch/target.in"
python3 -ISB "$study/diagnostics/qwen_requests.py" split --pin 4081 > "$scratch/pin.in"
```

Use the workers named by SHA-256 in `records/qwen.json`. Keep the release settings for the pack, model, tuning and two-pass head order. The original probes used a 16,384-token maximum context, a 4,096-token prefill chunk, INT8 KV and two prompt slots. Conversation parking and spill were off. There was no vision input. Use a copy of the expert profile, set `--adapt-every 100000` and set `STRATA_DUMP_FIRST_LOGITS` to an unused private prefix. Read one command at a time through the standard input of the executable in `--serve` mode. Wait for `READY` before sending the first request and for `DONE` before sending each subsequent command. Each `REUSED` count is part of the test. Digest token IDs as unsigned 32-bit little-endian words. Hash each first-score dump as raw bytes.

| Arm | Changes to that setup |
| --- | --- |
| `q4v4` | Qwen4 with MTP, eight-token cap |
| `q4target2` | Same prompt, same cap, remove MTP and draft options, retain a verification width of three |
| `q4limitdef` | No MTP, 48 tokens, reverse the 16 and 17 row cases |
| `q4limit0` | As above and add `--short-read 0` |
| `flash2` | Two-pass Flash-Next, tiled value heads, DFlash-2 and an eight-token cap |
| `split` | Qwen4 without MTP, three prompt slots, `STRATA_CACHE_SHORT_PREFIX=0` and `pin=0`, `4080` or `4081` |

The Qwen worker holds out the final ID. To leave 16 positions to process on a 4,097-token prompt, the warm-up request has 4,082 IDs and saves 4,081. For the split check, submit all 4,097 IDs in the **first** request. Setting `pin=4081` in that request adds a cut at 4,081 without reading anything from an earlier request. A pin of zero disables the cut. For a second set of controls repeat with `--short-read 0`. The probes must report zero reused tokens. A warning that a pin was ignored or skipped invalidates the run.

For Flash-Next we set `--expert-cache 4096 --ram-experts-gb 0`, removed `--mmap-experts` and set `STRATA_IO_PREFETCH=0`, `STRATA_UNBUFFERED_LOAD=1`, `STRATA_FILE_TIER_PROBE=0` and `STRATA_ARENA_FILE_CACHE=0`. The head layout was `STRATA_LOOP_VHEAD_ORDER=tiled`. We passed `--loop-cd-think-ids 248068 248069`. This keeps the test within a smaller memory budget and has a substantial performance cost. Do not compare the inference rates of these two workers.

The initial split controls in `records/qwen-pins.json` allow suffix drafting and leave the normal turn cut active. Token 248045 occurs at positions 0 and 4,090. To isolate one cut, use the same `split` inputs on separate processes, add `--turn-token -1 --suffix-draft 0` and set `STRATA_TRACE=1`. Match the traced row counts and the first vocabulary vector to `records/qwen-onecut.json`. The 4,096 prefill rows exclude the last input token. The control with pin zero must show no prompt checkpoint. In both sets, `on` means the normal short reader and `off` means `--short-read 0`.

We repeated `flash2` with the R2.2 executable replacing R2, preserving the profile, the input commands and the corrected two-pass adapter. Compare `records/flash22.json` against the `flash2` arm of `records/qwen.json`. Each answer has 248,320 FP32 scores in the first dump. The zero-token setup commands have no score dump.

## Package the candidate

The verified package is pinned to the measured executable hashes. Other compilers and flags can produce different binaries. A local rebuild can run the numerical checks even if it is ineligible for this exact archive.

```bash
python3 -B tools/tiercel/package-glimmer-loop.py \
    --native build-order-stock --loop build-order-t2 --out "$PWD/out-order" \
    --model "$MODELS/INT4" --ordered "$T2"
```

The manifest records separate source identities for the runtime and adapter. The ordinary package command and the old release verifier keep the original worker pins. The candidate makes no changes to the old v2026.12.1 archives.
