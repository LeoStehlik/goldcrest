# Glimmer 1.5 on Strix Halo · 2026.12.2

[Linux x86-64 preview](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.2) · [Two-pass adapter](GLIMMER_T2.md) · [Measurements](bench-results/2026-12-27-glimmer-ordered-attention/README.md)

A warehouse ledger said to add 62, set the count to 47 and then add 39. Glimmer answered **86** on a fresh read. Reuse 1,601 of the same 1,617 prompt tokens and single-pass Glimmer answered **62**. Both runs were greedy.

The two Linux workers in **v2026.12.2** now use the same order of operations for large and small text reads, generation and draft verification. Start either worker normally. `whole` is the text default. `--attention-order auto` restores the earlier behaviour. Single pass is still the default model. To run two passes, use the same adapter as v2026.12.1. You can keep your existing Meta INT4 weights and assistant.

The [coding benchmark](https://github.com/LeoStehlik/local-llm-coding-bakeoff) covers SQLite bulk writes, schema changes, a blind WrenLore review and a member picker. We ran each task on the two-pass worker at the same reasoning effort as its earlier counterpart. The release checks below measure numerical consistency.

## What changes

The target keeps the original large-prefill order of 16-key softmax updates. Small batches split the work across key tiles and output dimensions. They carry the maximum, sum and unnormalized FP32 output forward through bounded strips of tiles. The working space comes from the existing attention scratch buffer. Very short reads and insufficient scratch use the original large-prefill kernel. The output is quantized in a separate step, as it is in the large read.

The weights, loop adapter, two sets of state for repeated layers, visit 41 draft tap, sampling controls and conversation cache policy stay as they were. A worker chooses the order once at startup. There is no new history store or request routing.

**Trade-off.** Whole order can change a generated answer and costs time during long-context decoding. The comparison of interest is a cached read against a fresh read of *the same token sequence*. Consistency does not tell you whether the answer is right. The [measurements and limitations](bench-results/2026-12-27-glimmer-ordered-attention/README.md) include the deliberately changed drafts and a fixed replay of the previous release’s generated history.

The [17-row follow-up study](bench-results/2026-12-27-glimmer-ordered-attention/MEDIUM.md) covers the kernel used in this release. Its two-pass worker processed 17 added tokens after 100,858 cached positions in 145 ms, down from 200 ms on the first candidate. The complete eight-token reply took 519 ms. Both reached the same output cap while writing the history. These are medians on one stress workload.

## Install

Use a fresh directory on Linux x86-64 with a Radeon 8060S (gfx1151), ROCm and Python 3.12. We tested on a Ryzen AI Max+ 395 with 128 GB. Get the [official Muse Glimmer 1.5 files](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) under their own licence. Set `MODELS` to the absolute path containing `INT4` and `INT4-assistant`. Set `ROCM_PATH` to your ROCm root. The release includes neither Meta weights nor the driver.

The following commands fetch both runtime workers. For single pass, skip the two-pass download below.

```bash
set -e
base=https://github.com/LeoStehlik/skeptikal-strata/releases/download/v2026.12.2
pkg=skeptikal-strata-2026.12.2-glimmer-1.5-t2-linux-x86_64-gfx1151
curl -fLO "$base/SHA256SUMS"
curl -fLO "$base/$pkg.tar.gz"
grep -F "  $pkg.tar.gz" SHA256SUMS | sha256sum --strict --check -
tar -xzf "$pkg.tar.gz"
```

To check the published measurements on a CPU, run the following in that same directory. This uses only Python 3.12 and the archive. It checks the SHA-256 digests of the unpacked programs, all 136 prompt and output records including the deliberate `auto` mismatches, and the two seven-call tool replays. It does not run inference or grade answer quality.

```bash
curl -fLO "$base/glimmer-order-checks.json"
grep -F "  glimmer-order-checks.json" SHA256SUMS | sha256sum --strict --check -
python3 -ISB "$pkg/docs/bench-results/2026-12-27-glimmer-ordered-attention/verify_release.py" glimmer-order-checks.json
```

For two passes you can use the unpacked v2026.12.1 adapter by setting `T2` to its absolute path. Alternatively download the same archive here.

```bash
side=glimmer-t2-2026.12.1-muse-1.5-int4-adapter
curl -fLO "$base/$side.tar.gz"
grep -F "  $side.tar.gz" SHA256SUMS | sha256sum --strict --check -
tar -xzf "$side.tar.gz"
export T2="$PWD/$side"
```

In the same shell, check the installed files and launch plans. The inspection step reads the model configuration without running inference.

```bash
cd "$pkg"
export LD_LIBRARY_PATH="${ROCM_PATH:?}/lib:$ROCM_PATH/lib/rocm_sysdeps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sha256sum --quiet --strict --check SHA256SUMS
python3 -ISB tools/tiercel/glimmer_weights.py "${MODELS:?}" --draft
python3 -ISB tools/tiercel/glimmer_loop_check.py --model "$MODELS/INT4"
python3 -m venv .venv
.venv/bin/python -m pip install -r terminal/requirements.txt
```

If using the sidecar, run `python3 -ISB tools/tiercel/glimmer_loop_check.py --model "$MODELS/INT4" --adapter "$T2"` as well. This checks both worker digests, the original training export and the printed plans with and without overrides. The first inspection of each text worker should report `attention_order=whole`. The checker deliberately tests `auto` too.

## Try a direct request

This example uses two passes and the ordinary xhigh setting. Omit `--adapter "$T2"` for single pass. The JSON result includes `attention_order` and the number of passes. Use `--mode immediate` to ask for a direct answer instead.

```bash
printf '%s\n' '{"messages":[{"role":"user","content":"Compute 47 + 39. Return the integer only."}]}' | \
    .venv/bin/python -IB tools/tiercel/glimmer_t2_answer.py \
    --weights "$MODELS" --adapter "$T2"
```

## Start a server

Inspect the following plan on an unused port. Drop `--plan` to start the server with your usual `STRATA_API_KEY` set. Omit both `--exe` and `--loop-adapter` for the single-pass model in the archive. Keep the same reasoning effort across comparisons.

```bash
.venv/bin/python tools/tiercel/glimmer.py \
    --model "$MODELS/INT4" --draft "$MODELS/INT4-assistant" \
    --exe bin/strata-muse-glimmer-loop --loop-adapter "$T2/adapter.safetensors" \
    --effort xhigh --port 18269 --plan
```

The worker resolves the default internally, so an unmodified launch plan omits the switch. Its `INFO` line reports `attention_order=whole`. The single-pass worker keeps `auto` with `--vision` or `--prompt-lookup`. Explicit `whole` rejects those combinations. Two passes support text without lookup only.

**Rollback.** Restart the worker with `--attention-order auto`. To revert the entire runtime, unpack [v2026.12.1](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.1) into a separate directory and use its original launcher without the new switch.

## Check the numerical behaviour

Run one worker at a time with the GPU otherwise idle. These commands exercise the binaries over local pipes. Each report path must be new.

```bash
.venv/bin/python tools/tiercel/glimmer_order_check.py \
    --exe bin/strata-muse-glimmer --weights "$MODELS" --report stock.json
.venv/bin/python tools/tiercel/glimmer_order_check.py \
    --exe bin/strata-muse-glimmer-loop --weights "$MODELS" \
    --loop-adapter "$T2/adapter.safetensors" --report two-pass.json
```

Each check makes 34 requests and compares 17 pairs. It requires the expected cached-token counts, identical generated token IDs and finish reasons, and the original fresh answer on the ledger. A fallback to a full reread fails the check. The fixture at 2,049 tokens exercises a one-token final prefill chunk. The 513-token generation exercises the difference between the last token sent and the last token committed to the KV cache.

To test the previous order in these binaries, add `--attention-order auto` and a fresh report filename. To test an original v2026.12.1 binary use `--default-control` instead. Both negative controls can exit nonzero. Read `failures` and check all 34 requests completed.

`glimmer_t2_report.py` and `glimmer_t2_boundary.py` retain their original v2026.12.1 data. Live replays use the installed worker default. Pass `--attention-order auto` when comparing directly with those historical hashes. See the [reproduction guide](bench-results/2026-12-27-glimmer-ordered-attention/REPRODUCE.md) for controlled draft rejection and long-context checks.
