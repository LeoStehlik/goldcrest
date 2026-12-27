# Skeptikal Strata 2026.12.2-rc.2 · Glimmer attention order

With one 1,617-token warehouse ledger, Glimmer returned **86** on a fresh read and **62** when 16 tokens remained after prefix reuse. Both runs were greedy. The correct answer was 86. This candidate lets you keep the same attention arithmetic when the worker switches from a large read to a short read, generates a token or verifies a draft.

Set **`--attention-order whole`** to try it. The default remains `auto`. The option works with native single-pass Glimmer and the [original two-pass sidecar](GLIMMER_T2.md). It requires a Linux gfx1151 staged build. Use text inputs without vision or prompt lookup. DFlash-2 is supported.

## What changes

The target keeps the original large-prefill order of 16-key softmax updates. Small batches split the work across key tiles and output dimensions. They carry the maximum, sum and unnormalized FP32 output forward through bounded strips of tiles. The working space comes from the existing attention scratch buffer. Very short reads and insufficient scratch use the original large-prefill kernel. The output is quantized in a separate step, as it is in the large read.

The weights, loop adapter, two sets of state for repeated layers, visit 41 draft tap, sampling controls and conversation cache policy stay as they were. A worker chooses the order once at startup. There is no new history store or request routing.

**Trade-off.** Whole order can change a generated answer and costs time during long-context decoding. The comparison is a cached read against a fresh read of *the same token sequence*. Consistency does not tell you whether the answer is right. The [measurements and limitations](bench-results/2026-12-27-glimmer-ordered-attention/README.md) include the deliberately changed drafts and a fixed replay of the previous release’s generated history.

The [17-row follow-up study](bench-results/2026-12-27-glimmer-ordered-attention/MEDIUM.md) covers the second candidate. Its two-pass worker processed 17 added tokens after 100,858 cached positions in 145 ms, down from 200 ms on the first candidate. The complete eight-token reply took 519 ms. Both reached the same output cap while writing the history. These are medians on one stress workload.

## Check the runtime archive

Use a fresh directory. Set `ROCM_PATH` to the ROCm root and `MODELS` to the directory containing the official `INT4` and `INT4-assistant` folders. For two passes set `T2` to the unpacked [v2026.12.1 adapter directory](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.1). The adapter and Meta weights are separate downloads. Existing users can reuse their verified files.

```bash
set -e
export LD_LIBRARY_PATH="${ROCM_PATH:?}/lib:$ROCM_PATH/lib/rocm_sysdeps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
pkg=skeptikal-strata-2026.12.2-rc.2-glimmer-1.5-t2-linux-x86_64-gfx1151
sha256sum --strict --check "$pkg.tar.gz.sha256"
tar -xzf "$pkg.tar.gz"
cd "$pkg"
sha256sum --quiet --strict --check SHA256SUMS
python3 -ISB tools/tiercel/glimmer_weights.py "$MODELS" --draft
python3 -ISB tools/tiercel/glimmer_loop_check.py --model "$MODELS/INT4" --adapter "$T2"
```

Omit `--adapter "$T2"` for single pass. The checker verifies the two new executables against their own digests. It verifies the old adapter against the original export, including its original training provenance. It inspects the default and opt-in launch plans without starting a service.

## Run the regression check

Use Python 3.12 and a compatible ROCm installation on an idle AMD Strix Halo machine. Run one worker at a time. The commands below run the actual binaries over local pipes. They need no listening port, API credentials or conversation logs. Each report path must be new.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r terminal/requirements.txt
.venv/bin/python tools/tiercel/glimmer_order_check.py \
    --exe bin/strata-muse-glimmer --weights "$MODELS" --report stock.json
.venv/bin/python tools/tiercel/glimmer_order_check.py \
    --exe bin/strata-muse-glimmer-loop --weights "$MODELS" \
    --loop-adapter "$T2/adapter.safetensors" --report two-pass.json
```

Each check makes 34 requests and compares 17 pairs. It requires the expected cached-token counts, identical generated token IDs and finish reasons, and the original fresh answer on the ledger. A fallback to a full reread fails the check. The fixture at 2,049 tokens exercises a one-token final prefill chunk. The 513-token generation exercises the difference between the last token sent and the last token committed to the KV cache.

For a negative control, add `--default-control` to a check with a new report path. That omits the switch and works with the published v2026.12.1 binaries as well. The command records every mismatched pair and exits with a failure if it finds any. On our test system, automatic dispatch reproduced four mismatches on stock and one on two-pass.

## Try a direct request

This example uses the two-pass worker for a short answer. The separate `glimmer.py` server below accepts the same switch. Drop `--adapter "$T2"` to try the single-pass worker. Without `--attention-order whole` the answer client uses automatic dispatch. The JSON result includes `attention_order` and the number of passes.

```bash
printf '%s\n' '{"messages":[{"role":"user","content":"Compute 47 + 39. Return the integer only."}]}' | \
    .venv/bin/python -IB tools/tiercel/glimmer_t2_answer.py \
    --weights "$MODELS" --adapter "$T2" --mode immediate --attention-order whole
```

The historical `glimmer_t2_report.py` and `glimmer_t2_boundary.py` replay commands keep automatic dispatch. Use `glimmer_order_check.py` for the comparison with whole order.

## Start a separate server

Use an unused port. Inspect the following plan first. Drop `--plan` to start the server with your usual `STRATA_API_KEY` set. Omit both `--exe` and `--loop-adapter` for the single-pass model in the archive.

```bash
.venv/bin/python tools/tiercel/glimmer.py \
    --model "$MODELS/INT4" --draft "$MODELS/INT4-assistant" \
    --exe bin/strata-muse-glimmer-loop --loop-adapter "$T2/adapter.safetensors" \
    --attention-order whole --port 18269 --plan
```

To switch back, restart this worker without `--attention-order whole`. The original, automatic choice is also available as `--attention-order auto`. A worker started with the new option reports `attention_order=whole` in both `--inspect` and its `INFO` line. Keep the existing application’s reasoning settings when comparing runs.
